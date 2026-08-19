from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(
    title="Loan Default Prediction API",
    description="API for predicting loan default risk",
    version="1.0"
)

model = joblib.load("../models/loan_default_model.pkl")


@app.get("/")
def home():
    return {
        "message": "Loan Default Prediction API is running"
    }


@app.post("/predict")
def predict(data: dict):

    data["LoanID"] = data.get("LoanID", "L10001")

    input_data = pd.DataFrame([data])

    probability = model.predict_proba(input_data)[0][1]

    if probability < 0.30:
        risk = "LOW"
    elif probability < 0.60:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return {
        "default_probability": round(float(probability), 4),
        "risk_level": risk
    }