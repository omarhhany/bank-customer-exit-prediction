# Bank Customer Exit Prediction

## Overview

Predicts whether a bank customer will exit using machine learning and exposes the model through an API.

---

## Problem

Banks need to identify customers likely to leave to reduce churn and improve retention.

---

## Dataset

10,000 customers with features such as:

* Credit Score
* Age
* Balance
* Number of Products
* Geography
* Activity Status
* Estimated Salary

Target:

* 0 → stayed
* 1 → exited

---

## Approach

1. Data preprocessing
2. Feature encoding
3. Feature scaling
4. Model training and comparison

Models:

* Logistic Regression (baseline)
* Random Forest (final model)

---

## Results

| Metric        | Logistic Regression | Random Forest |
| ------------- | ------------------- | ------------- |
| Accuracy      | 0.81                | 0.87          |
| Recall (exit) | 0.22                | 0.47          |
| F1 Score      | 0.32                | 0.58          |

Random Forest selected as final model.

---

## API

Run:

```bash
uvicorn app.main:app --reload
```

Endpoint:

POST `/predict`

Example request:

```json
{
  "CreditScore": 650,
  "Age": 45,
  "Tenure": 5,
  "Balance": 100000,
  "NumOfProducts": 1,
  "HasCrCard": 1,
  "IsActiveMember": 0,
  "EstimatedSalary": 70000,
  "Geography_Germany": 1,
  "Geography_Spain": 0,
  "Gender_Male": 1
}
```

Example response:

```json
{
  "prediction": 1,
  "probability": 0.79
}
```

---

## Tech Stack

* Python
* pandas
* numpy
* scikit-learn
* fastapi
* uvicorn

---

## Structure

```
data/
notebooks/
src/
models/
app/
```

---

## Author

Omar Hany
