import os
import json
import hashlib
from datetime import datetime

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash, session
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# -------------------------------------------------
# Flask config
# -------------------------------------------------
app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)
app.secret_key = "super-secret-key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
STATIC_DIR = os.path.join(BASE_DIR, "..", "static")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# -------------------------------------------------
# Demo users
# -------------------------------------------------
USERS = {
    "admin": "admin123",
    "demo": "demo123"
}

# -------------------------------------------------
# Dataset signature logic (CORE DESIGN)
# -------------------------------------------------
def dataset_signature(features):
    sig = "_".join(features)
    return hashlib.md5(sig.encode()).hexdigest()[:8]

def dataset_namespace(features, max_features=3):
    short = "_".join(features[:max_features])
    sig = dataset_signature(features)
    return f"{short}__{sig}"

# -------------------------------------------------
# Utils
# -------------------------------------------------
def validate_csv(df):
    if df.shape[1] < 2:
        return False, "CSV must contain at least 1 feature and 1 target column"
    if df.isnull().any().any():
        return False, "CSV contains missing values"
    return True, ""

def save_registry(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

# -------------------------------------------------
# Training logic
# -------------------------------------------------
def train_model(df):
    # -----------------------------
    # Split features / target
    # -----------------------------
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    features = X.columns.tolist()

    # -----------------------------
    # Dataset namespace
    # -----------------------------
    namespace = dataset_namespace(features)
    dataset_dir = os.path.join(MODELS_DIR, namespace)
    os.makedirs(dataset_dir, exist_ok=True)

    # -----------------------------
    # Train / test split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------------
    # Train model
    # -----------------------------
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train, y_train)

    # -----------------------------
    # Predictions
    # -----------------------------
    y_pred = model.predict(X_test)

    # -----------------------------
    # Metrics
    # -----------------------------
    metrics = {
        "r2": round(model.score(X_test, y_test), 4),
        "mae": round(mean_absolute_error(y_test, y_pred), 2),
        "rmse": round(mean_squared_error(y_test, y_pred) ** 0.5, 2)
    }

    # -----------------------------
    # Feature importance
    # -----------------------------
    feature_importance = dict(
        zip(features, model.feature_importances_)
    )

    feature_importance = dict(
        sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
    )

    # -----------------------------
    # Save model
    # -----------------------------
    model_path = os.path.join(dataset_dir, "model_latest.pkl")

    joblib.dump(
        {
            "model": model,
            "features": features,
            "metrics": metrics,
            "feature_importance": feature_importance
        },
        model_path
    )

    # -----------------------------
    # Save registry
    # -----------------------------
    registry = {
        "dataset_namespace": namespace,
        "features": features,
        "metrics": metrics,
        "last_trained": datetime.utcnow().isoformat()
    }

    with open(os.path.join(dataset_dir, "registry.json"), "w") as f:
        json.dump(registry, f, indent=2)

    # -----------------------------
    # Plot
    # -----------------------------
    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "plot.png"))
    plt.close()

    return namespace, metrics, feature_importance

# -------------------------------------------------
# Auth routes
# -------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = request.form["username"]
        p = request.form["password"]

        if USERS.get(u) == p:
            session["user"] = u
            return redirect(url_for("index"))

        flash("Invalid credentials")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# -------------------------------------------------
# Main routes
# -------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files.get("file")

        if not file:
            flash("No file uploaded")
            return redirect(url_for("index"))

        try:
            df = pd.read_csv(file)
        except Exception:
            flash("Invalid CSV file")
            return redirect(url_for("index"))

        valid, msg = validate_csv(df)
        if not valid:
            flash(msg)
            return redirect(url_for("index"))

        namespace, metrics, feature_importance = train_model(df)

        return render_template(
            "results.html",
            namespace=namespace,
            metrics=metrics,
            feature_importance=feature_importance
        )

    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    datasets = sorted(os.listdir(MODELS_DIR))
    prediction = None

    if not datasets:
        flash("No models available. Train a dataset first.")
        return redirect(url_for("index"))

    # -----------------------------
    # Determine selected dataset
    # -----------------------------
    if request.method == "POST":
        selected_dataset = request.form.get("dataset")
    else:
        selected_dataset = request.args.get("dataset", datasets[0])

    # Load selected model
    model_path = os.path.join(MODELS_DIR, selected_dataset, "model_latest.pkl")
    bundle = joblib.load(model_path)

    model = bundle["model"]
    features = bundle["features"]

    # -----------------------------
    # Handle prediction
    # -----------------------------
    if request.method == "POST" and "predict" in request.form:
        try:
            values = [float(request.form[f]) for f in features]
            prediction = model.predict([values])[0]
        except Exception:
            flash("Invalid input values")

    return render_template(
        "predict.html",
        datasets=datasets,
        selected_dataset=selected_dataset,
        features=features,
        prediction=prediction
    )

if __name__ == "__main__":
    app.run()