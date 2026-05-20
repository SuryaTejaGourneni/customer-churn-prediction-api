import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

app = FastAPI(title="Churn Prediction Service")


try:
    MODEL = joblib.load("artifacts/churn_model.joblib")
    FEATURES = joblib.load("artifacts/feature_names.joblib")
except:
    MODEL = None

class PredictionInput(BaseModel):
    data: Dict[str, Any]

@app.get("/health")
def health():
    return {"status": "ready" if MODEL else "not ready"}

@app.post("/predict")
def predict(input_data: PredictionInput):
    if not MODEL:
        raise HTTPException(status_code=500, detail="Model artifact missing.")
    

    df = pd.DataFrame([input_data.data])


    for col in FEATURES:
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Missing feature: {col}")
    

    prob= MODEL.predict_proba(df)[0][1]
    prediction = "Churn" if prob > 0.5 else "Stay"

    return {
        "churn_probability": float(prob),
        "recommendation": prediction
    }