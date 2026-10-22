# 📊 Retail Margin Optimization & Sales Profit Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Render](https://img.shields.io/badge/Deployment-Render-black.svg)](https://render.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Data Science and Machine Learning project focused on analyzing retail transaction data, understanding the financial impact of discounts and product categories, predicting exact profit amounts, and classifying order profitability. 

The trained machine learning models are wrapped in a **Flask Web Application & REST API** and deployed on **Render**.

---

## 🚀 Live Demo & API Endpoint

* **Web UI:** [https://retail-margin-optimization.onrender.com/](https://retail-margin-optimization-modeling.onrender.com/) *(Replace with your actual Render URL)*
* **REST API Endpoint:** `POST /api/predict`

---

## 📌 Project Objectives

1. **Exploratory Data Analysis (EDA):** Identify revenue drivers, sub-category profit margins, and discount thresholds that lead to losses.
2. **Profit Amount Regression:** Build a regression model to estimate continuous `Profit` ($) values based on order parameters.
3. **Profitability Classification:** Build a binary classifier to predict whether a transaction will be **Profitable (1)** or **Loss-Making (0)**.
4. **Production Deployment:** Package preprocessed pipelines with ML models into a RESTful API and interactive user interface.

---

## 💡 Key Business & Data Insights

* **Category Performance:** **Technology** is the most profitable category with significantly higher margins, whereas **Furniture** suffers from higher discount rates and lower net margins.
* **Discount Impact:** While 63.3% of discounted sales remain profitable, heavy discounting (>20–30%) on items like *Binders* and *Appliances* frequently results in net losses.
* **Correlation:** Sales volume and Profit have a moderate positive correlation ($r = 0.48$), whereas Discount and Profit show a clear negative correlation ($r = -0.22$).

---

## 🤖 Machine Learning Pipeline & Performance

### Data Preprocessing
* **Outlier Removal:** Applied Interquartile Range (IQR) filtering ($Q_1 - 1.5 \times \text{IQR}$ to $Q_3 + 1.5 \times \text{IQR}$) on `Profit` to stabilize linear models.
* **Feature Engineering:** Used `ColumnTransformer` with `StandardScaler` for numerical features (`Sales`, `Quantity`, `Discount`) and `OneHotEncoder` for categorical variables (`Category`, `Sub-Category`).
* **Pipeline Encapsulation:** Model preprocessing and estimators are bundled using `sklearn.pipeline.Pipeline` to eliminate data leakage.

### Model Benchmarks

| Task | Model | Metric | Score |
| :--- | :--- | :--- | :--- |
| **Regression** | Linear Regression | $R^2$ Score | `0.5008` |
| **Regression** | **Random Forest Regressor** *(Selected)* | **$R^2$ Score** | **`0.8930`** |
| **Classification** | Logistic Regression | Accuracy | `0.9385` |
| **Classification** | **Decision Tree Classifier** *(Selected)* | **Accuracy** | **`0.9480`** |

---

## 🌿 Repository Branch Structure

This repository is organized into two primary branches for clean separation between exploration and production code:

```text
Retail_Margin_Optimization_Modeling/
│
├── 🔀 main (Production / Render Deployment Branch)
│   ├── app.py                      # Flask Application & REST API
│   ├── rf_regressor.joblib         # Trained Random Forest Regressor Pipeline
│   ├── dt_classifier.joblib        # Trained Decision Tree Classifier Pipeline
│   ├── requirements.txt            # Python Dependencies
│   ├── Procfile                    # Gunicorn Start Command for Render
│   └── README.md                   # Project Documentation
│
└── 🔀 notebook (Data Analysis & Experimentation Branch)
{
  "Category": "Technology",
  "Sub-Category": "Phones",
  "Sales": 450.00,
  "Quantity": 2,
  "Discount": 0.10
}
{
  "status": "success",
  "predicted_profit_amount": 54.23,
  "is_profitable": true,
  "profit_status_code": 1
}
git clone [https://github.com/anmolrawat626/Retail_Margin_Optimization_Modeling.git](https://github.com/anmolrawat626/Retail_Margin_Optimization_Modeling.git)
cd Retail_Margin_Optimization_Modeling
python -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
    ├── sales_data.csv              # Superstore Dataset
    ├── Retail_Margin_Optimization_Modeling.ipynb  # EDA & Model Training Notebook
    └── README.md
