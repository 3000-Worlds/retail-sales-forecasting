"""FastAPI app exposing the next-day baseline model (Step 2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from .baseline_model import BaselineNextDayModel

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "train.csv"

app = FastAPI(title="Retail Sales Baseline API", version="0.1.0")

_model: BaselineNextDayModel | None = None


class PredictionRequest(BaseModel):
    date: date
    store_nbr: int
    family: str
    onpromotion: Optional[int] = None


class PredictionResponse(BaseModel):
    predicted_sales: float


@app.on_event("startup")
def load_model() -> None:
    """Load training data once and initialize the baseline model."""
    global _model
    _model = BaselineNextDayModel(DATA_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    if _model is None:
        raise RuntimeError("Model not loaded")

    prediction = _model.predict_single(
        date=payload.date,
        store_nbr=payload.store_nbr,
        family=payload.family,
        onpromotion=payload.onpromotion,
    )
    return PredictionResponse(predicted_sales=prediction)
