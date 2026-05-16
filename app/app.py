from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel

# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("models/fraud_model.pkl")

# =========================================================
# CREATE FASTAPI APP
# =========================================================

app = FastAPI(
    title="Credit Card Fraud Detection API"
)

# =========================================================
# INPUT FORMAT
# =========================================================

class Transaction(BaseModel):

    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float

# =========================================================
# HOME ROUTE
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API Running"
    }

# =========================================================
# PREDICTION ROUTE
# =========================================================

@app.post("/predict")
def predict(transaction: Transaction):

    # Convert input into dataframe
    data = pd.DataFrame([transaction.dict()])

    # Prediction
    prediction = model.predict(data)[0]

    # Output
    if prediction == 0:
        result = "Non-Fraud"
    else:
        result = "Fraud"

    return {
        "prediction": result
    }