from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartInput, InfoOut, PredictionOut

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "heart_model.joblib"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(MODEL_PATH)
    state["model"] = bundle["model"]
    state["features"] = bundle["features"]
    yield
    state.clear()


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Serves a Random Forest classifier trained on the Heart Disease dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API. See /docs for Swagger UI."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/info", response_model=InfoOut)
def info():
    return InfoOut(
        model_type=type(state["model"]).__name__,
        n_features=len(state["features"]),
        features=state["features"],
        target="heart_disease (True = disease present)",
    )


@app.post("/predict", response_model=PredictionOut)
def predict(payload: HeartInput):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([payload.model_dump()])[state["features"]]
    proba = float(state["model"].predict_proba(row)[0][1])
    return PredictionOut(heart_disease=proba >= 0.5, probability=round(proba, 4))
