"""FastAPI service that serves the churn model."""
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
FEATURES = ["tenure", "monthly_charges", "support_calls", "contract_months"]

app = FastAPI(title="Churn Prediction API", version="1.0")


class Customer(BaseModel):
    tenure: int = Field(..., ge=0, le=100, description="Months with the company")
    monthly_charges: float = Field(..., ge=0, le=500)
    support_calls: int = Field(..., ge=0, le=50)
    contract_months: int = Field(..., description="1, 12 or 24")

    model_config = {
        "json_schema_extra": {
            "example": {"tenure": 3, "monthly_charges": 95.5, "support_calls": 5, "contract_months": 1}
        }
    }


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=503, detail="Model not found. Run `python -m src.train` first.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict")
def predict(customer: Customer):
    model = load_model()
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    prob = float(model.predict_proba(row)[0][1])
    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": int(prob >= 0.5),
        "risk": "high" if prob >= 0.7 else "medium" if prob >= 0.4 else "low",
    }
