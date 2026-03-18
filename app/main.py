from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load model and scaler
model = joblib.load("models/customer_exit_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.get("/")
def root():
    return {"message": "Customer Exit Prediction API"}


@app.post("/predict")
def predict(data: dict):

    features = np.array([
        data["CreditScore"],
        data["Age"],
        data["Tenure"],
        data["Balance"],
        data["NumOfProducts"],
        data["HasCrCard"],
        data["IsActiveMember"],
        data["EstimatedSalary"],
        data["Geography_Germany"],
        data["Geography_Spain"],
        data["Gender_Male"]
    ]).reshape(1, -1)

    scaled_features = scaler.transform(features)

    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][1]

    if prediction == 1:
        result = "Customer likely to exit"
    else:
        result = "Customer likely to stay"

    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "message": result
    }