from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from src.features import RAW_FEATURES

MODEL_PATH = Path("models/final_pipeline.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
app = FastAPI(title="Water Filter Early Backwash API")

class InputData(BaseModel):
    inlet_turbidity: float = Field(ge=1, le=100)
    differential_pressure: float = Field(ge=0.1, le=2.0)
    flow_rate: float = Field(ge=20, le=150)
    hours_since_backwash: float = Field(ge=1, le=72)
    filter_media_age: float = Field(ge=1, le=36)
    water_temperature: float = Field(ge=15, le=38)
    chemical_dose_efficiency: float = Field(ge=40, le=100)
    heavy_rain_alert: int = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(data: InputData):
    if model is None:
        return {"error": "Model not found. Run python src/train.py first."}
    x = pd.DataFrame([data.model_dump()])[RAW_FEATURES]
    prediction = int(model.predict(x)[0])
    return {
        "prediction": prediction,
        "result": "Early Backwash Required" if prediction == 1 else "Continue Operation"
    }
