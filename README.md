# 💰 Price Predictor — Dataset‑Agnostic ML Web App

Production‑ready Machine Learning web application built with **Flask** and **Scikit‑Learn** that allows users to train and serve prediction models from **any numerical dataset**, directly from a web interface.

✅ Supports multiple unrelated datasets  
✅ Automatic model lifecycle management  
✅ Dataset‑aware model isolation  
✅ No manual configuration required  

---

## 🧠 What This Application Does

This application enables users to:

1. Upload a CSV dataset
2. Automatically detect the dataset schema
3. Train a Machine Learning model
4. Evaluate model performance
5. Use the trained model to make predictions from the browser

All of this happens **without writing any code**.

---

## 🏗️ Core Design Philosophy

> **Models are organized by dataset schema, not globally.**

Each dataset generates its own **namespace**, allowing the system to support **multiple unrelated datasets** (real estate, cars, e‑commerce, logistics, etc.) without conflicts.

This mirrors how real ML products handle model isolation and lifecycle management.

---

## ⭐ Why This Project Is Different

Unlike typical ML demos that assume a fixed dataset or schema, this application is fully **dataset‑agnostic**.
Models are isolated per dataset schema, enabling multiple unrelated datasets to coexist safely within the same system.

---

## 📊 Features

### 🔹 Machine Learning
- Automatic feature detection
- RandomForestRegressor (non‑linear, robust)
- Metrics: **R², MAE, RMSE**
- Per‑dataset model isolation
- Automatic retraining overwrites previous model for the same dataset

### 🔹 Model Management
- Dataset‑aware namespaces
- Automatic folder & file creation
- Per‑dataset registry with metrics & schema
- No manual filesystem operations

### 🔹 Web Application
- Flask backend
- Bootstrap UI
- Dynamic forms based on dataset schema
- Session‑based authentication

### 🔹 DevOps‑Ready
- Dockerized
- Cloud‑deployable (Render / Railway)
- No environment‑specific assumptions

---

## 🗂️ Project Structure
price-predictor-flask/
├── app/
│ └── app.py
├── models/
│ └── <dataset_namespace>/
│ ├── model_latest.pkl
│ └── registry.json
├── templates/
├── static/
├── data/
├── requirements.txt
├── Dockerfile
└── README.md

``` text
> Model artifacts are generated automatically and intentionally excluded from version control.
```

---

## 📄 Dataset Format

The application works with **any numerical CSV** that follows this rule:

- **Last column = target variable**
- All previous columns = features

### Example

```csv
size_m2,rooms,bathrooms,location_score,price
120,3,2,8,250000
150,4,3,9,320000
90,2,1,6,180000
```

## 🧪 Metrics Explained
Metric	Meaning
R²	Model goodness of fit
MAE	Average prediction error
RMSE	Penalizes large errors

## 🔐 Authentication
The app includes simple session‑based authentication to simulate real‑world access control.

Demo users:

Username	Password
admin	admin123
demo	demo123

## ▶️ Run Locally
``` bash
git clone https://github.com/your-username/price-predictor-flask.git
cd price-predictor-flask
pip install -r requirements.txt
python app/app.py
```

Open:

👉 http://127.0.0.1:5000

## 🐳 Run with Docker
``` bash
docker build -t price-predictor .
docker run -p 5000:5000 price-predictor
```

## 🧠 How Model Storage Works
Each dataset generates a stable namespace based on its schema
Models are stored under that namespace
Retraining the same dataset replaces the previous model
Different datasets never collide
This allows the application to scale across domains without manual intervention.

## 👤 Author
Built by Juan H
Machine Learning & Backend Developer

## 📜 License
Open‑source project for educational purposes.