from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import engineer_features


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "heart_pipeline.joblib"


class HeartInput(BaseModel):
    age: float = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=0, le=3)
    trestbps: float = Field(ge=50, le=260)
    chol: float = Field(ge=100, le=700)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: float = Field(ge=40, le=220)
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(ge=0, le=10)
    slope: int = Field(ge=0, le=2)
    ca: int = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=3)


app = FastAPI(
    title="Heart Disease Prediction API",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.is_file()}


@app.post("/predict")
def predict(payload: HeartInput):
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="Model artifact is not available")
    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([payload.model_dump()])
    frame = engineer_features(frame)
    prediction = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "prediction": prediction,
        "label": "Heart disease" if prediction == 1 else "No heart disease",
        "heart_disease_probability": probability,
    }
