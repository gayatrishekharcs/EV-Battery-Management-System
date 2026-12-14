
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from xgboost import XGBRegressor
import pandas as pd
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="EV Battery Management API",
    description="API for predicting Battery State of Health and Remaining Useful Life",
    version="1.0"
)

# Load trained models
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

soh_model = XGBRegressor()
rul_model = XGBRegressor()

soh_model.load_model(str(MODEL_DIR / "SOH_XGBoost.json"))
rul_model.load_model(str(MODEL_DIR / "RUL_XGBoost.json"))

# Battery input structure
class BatteryInput(BaseModel):
    Discharge_Cycle: float
    Average_Voltage: float
    Average_Current: float
    Average_Temperature: float

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "EV Battery Management API is running!"
    }

# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "SOH_model": "loaded",
        "RUL_model": "loaded"
    }

# Prediction endpoint
@app.post("/predict")
def predict_battery(data: BatteryInput):

    try:
        input_data = pd.DataFrame([{
            "Discharge_Cycle": data.Discharge_Cycle,
            "Average_Voltage": data.Average_Voltage,
            "Average_Current": data.Average_Current,
            "Average_Temperature": data.Average_Temperature
        }])

        soh_prediction = soh_model.predict(input_data)
        rul_prediction = rul_model.predict(input_data)

        return {
            "predicted_soh": round(float(soh_prediction[0]), 2),
            "predicted_rul": round(float(rul_prediction[0]), 2)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
