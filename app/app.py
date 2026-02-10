import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, session
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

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

# ----------------------
# Fake users (demo auth)
# ----------------------
USERS = {
    "admin": "admin123",
    "demo": "demo123"
}

# ----------------------
# Utils
# ----------------------
def validate_csv(df):
    if df.shape[1] < 2:
        return False, "CSV must contain at least 1 feature and 1 target column"
    if df.isnull().any().any():
        return False, "CSV contains missing values"
    return True, ""

def train_model(df):
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "r2": model.score(X_test, y_test),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
        "features": X.columns.tolist()
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODELS_DIR, f"model_{timestamp}.pkl")

    joblib.dump(
        {"model": model, "metrics": metrics},
        model_path
    )

    # Plot
    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "plot.png"))
    plt.close()

    return metrics, os.path.basename(model_path)

# ----------------------
# Auth routes
# ----------------------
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

# ----------------------
# Main routes
# ----------------------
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

        metrics, model_name = train_model(df)

        return render_template(
            "results.html",
            metrics=metrics,
            model_name=model_name
        )

    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    models = sorted(os.listdir(MODELS_DIR))
    prediction = None
    features = []

    if not models:
        flash("No models available. Train one first.")
        return redirect(url_for("index"))

    if request.method == "POST":
        model_name = request.form["model"]
        bundle = joblib.load(os.path.join(MODELS_DIR, model_name))

        model = bundle["model"]
        features = bundle["metrics"]["features"]

        values = [float(request.form[f]) for f in features]
        prediction = model.predict([values])[0]

    bundle = joblib.load(os.path.join(MODELS_DIR, models[-1]))
    features = bundle["metrics"]["features"]

    return render_template(
        "predict.html",
        models=models,
        features=features,
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)