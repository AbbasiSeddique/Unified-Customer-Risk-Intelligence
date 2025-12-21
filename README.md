# 📊 Telecom Customer Risk Intelligence System

**Multi-Output Machine Learning for Churn, Credit Default & Fraud Prediction**

---

## 🚀 Project Overview

This project builds an **end-to-end machine learning pipeline** that predicts **three critical customer risks simultaneously**:

* 📉 **Telecom Churn**
* 💳 **Credit Default**
* 🚨 **Fraud Risk**

It integrates and cleans data from **three different domains**—Telecom usage, Credit behavior, and Transactional fraud (PaySim)—and applies **Multi-Output Classification using Random Forest** to generate a unified customer risk profile.

> ✅ Achieved strong performance with **Churn AUC = 0.85** and **Credit Default AUC = 0.73**

---

## 🧠 Key Features

* ✔️ Multi-output classification using `RandomForestClassifier`
* ✔️ End-to-end **ML pipeline** (preprocessing + model)
* ✔️ Data integration from **Telco, Credit, and PaySim**
* ✔️ Robust preprocessing with scaling & one-hot encoding
* ✔️ Feature importance analysis per risk type
* ✔️ Model persistence using `joblib`
* ✔️ Individual customer risk scoring
* ✔️ Visualized **Unified Risk Profile** per customer

---

## 🏗️ Architecture Overview

```
Telco Data     Credit Data     PaySim Data
     │              │              │
     └─────── Data Cleaning & Feature Engineering ───────┐
                                                          │
                    Feature Union & Merging               │
                                                          ▼
                   ML Preprocessing Pipeline
               (Scaling + One-Hot Encoding)
                                                          ▼
                 Multi-Output Random Forest
        ┌──────────────┬───────────────┬──────────────┐
        │   Churn Risk │ Credit Default │ Fraud Risk   │
        └──────────────┴───────────────┴──────────────┘
```

---

## 📂 Datasets Used

| Dataset                    | Purpose                                  |
| -------------------------- | ---------------------------------------- |
| **Telco Customer Churn**   | Customer behavior & subscription details |
| **Credit Default Dataset** | Credit history & payment behavior        |
| **PaySim**                 | Transaction-level fraud simulation       |

> All datasets are cleaned, sampled, and aligned to a unified `customer_id`.

---

## 🧪 Target Variables

| Target         | Description                           |
| -------------- | ------------------------------------- |
| `Churn`        | Telecom customer churn (Yes/No → 1/0) |
| `default_flag` | Credit default next month             |
| `fraud_flag`   | Fraud detected in transactions        |

---

## 🔢 Feature Types

### Numeric Features

* Tenure, Monthly Charges, Total Charges
* Credit Limit, Age, Payment Status
* Transaction Amounts & Balances

### Categorical Features

* Contract Type
* Internet Type
* Education Level
* Marital Status
* Partner / Dependents

---

## 🧩 Model & Pipeline

```python
Pipeline(
  preprocessor = ColumnTransformer(
      numeric → StandardScaler
      categorical → OneHotEncoder
  ),
  classifier = MultiOutputClassifier(
      RandomForestClassifier(class_weight="balanced_subsample")
  )
)
```

* **One model per target**, trained jointly
* Handles class imbalance
* Fully deployable as a single pipeline

---

## 📈 Model Performance

### 🔹 Churn Prediction

* **AUC-ROC:** `0.85`
* Strong recall and stability

### 🔹 Credit Default Prediction

* **AUC-ROC:** `0.73`
* Payment status & billing are key drivers

### 🔹 Fraud Prediction

* Highly imbalanced (realistic fraud scenario)
* Model prioritizes precision over recall

---

## 🔍 Feature Importance (Example)

### Top Drivers for Churn

* `total_charges`
* `months_with_company`
* `monthly_charges`
* `contract_type_Month-to-month`

### Top Drivers for Credit Default

* `pay_status_sep`
* `bill_amt_sep`
* `credit_limit`
* `avg_transaction_amt`

---

## 🧑‍💼 Individual Customer Risk Scoring

```python
score_new_customer(model, customer_features)
```

**Output Example:**

```json
{
  "Churn_Prediction": 0,
  "Churn_Probability": 0.18,
  "Default_Prediction": 0,
  "Default_Probability": 0.05,
  "Fraud_Prediction": 0,
  "Fraud_Probability": 0.00
}
```

---

## 📊 Customer Risk Visualization

The project includes a **Unified Risk Profile Dashboard**:

* Bar chart showing probabilities for:

  * Churn
  * Credit Default
  * Fraud
* Color-coded risk levels
* Detailed feature breakdown per customer

This makes the model **business-ready and explainable**.

---

## 💾 Model Persistence

The entire pipeline is saved for deployment:

```bash
telecom_risk_intelligence_pipeline.joblib
```

Load anytime with:

```python
joblib.load("telecom_risk_intelligence_pipeline.joblib")
```

---

## 🛠️ Tech Stack

* **Python**
* **Pandas / NumPy**
* **Scikit-Learn**
* **Matplotlib / Seaborn**
* **Joblib**

---

## 🎯 Use Cases

* Telecom customer retention strategy
* Credit risk screening
* Fraud detection prioritization
* Customer lifetime value analysis
* Unified customer risk intelligence platforms

---

## 📌 Summary

> **Multi-Output Classification using Random Forest to predict customer risk across three targets: Telco Churn, Credit Default, and Fraud. Integrates and cleans data from Telco, Credit, and PaySim sources. Achieved Churn AUC of 0.85 and Default AUC of 0.73. Features include full ML pipeline, feature importance analysis, and customer risk visualization.**

---

If you want, I can also:

* Add **badges** (AUC, Python, sklearn)
* Rewrite this for **Kaggle / portfolio**
* Create a **project diagram image**
* Convert it into a **research-style README**
Perfect — here’s a **clean section you can add at the very end of your README** 👇
(It’s written exactly in GitHub style and looks professional for deployment.)

---

## 📥 Model Download & Deployment

The trained **end-to-end machine learning pipeline** (including preprocessing, encoding, scaling, and all three risk models) is saved as a single deployable file.

### 🔗 Download Trained Model

```
telecom_risk_intelligence_pipeline.joblib
```
https://drive.google.com/file/d/1kpgQ51vDNI1NdZIBZHfsaLEw661OGsJG/view?usp=drive_link
> This file contains:

* Feature preprocessing pipeline
* One-hot encoders & scalers
* Trained Random Forest models for:

  * Churn Prediction
  * Credit Default Prediction
  * Fraud Detection

---

### 🚀 How to Load & Use the Model

```python
import joblib
import pandas as pd

# Load the trained pipeline
model = joblib.load("telecom_risk_intelligence_pipeline.joblib")

# Predict on new customer data
predictions = model.predict(new_customer_df)
probabilities = model.predict_proba(new_customer_df)
```

✔️ Input must be a **DataFrame with the same feature columns used during training**
✔️ No additional preprocessing required — handled automatically by the pipeline

---

### 🌐 Deployment Ready

This model is production-ready and can be deployed using:

* **Flask / FastAPI** (REST API)
* **Streamlit** (Interactive dashboard)
* **Cloud services** (AWS, GCP, Azure)
* **Batch scoring pipelines**

Simply load the `.joblib` file and pass customer data for real-time risk scoring.

---

### ⚠️ Version Note

* Python ≥ 3.9
* scikit-learn ≥ 1.2
* joblib ≥ 1.2

Ensure compatible versions when deploying to production.

