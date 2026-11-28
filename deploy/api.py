"""deploy/api.py -- FastAPI service that serves delivery-time predictions.

CONTRACT.md section 6.  Uses ONLY the saved model (modeling/best_model.joblib)
and the 9 input columns -- NO feature code here (the model pipeline does it).

Run from the repo root:
    uvicorn deploy.api:app --reload

Endpoints
    GET  /health   -> {"status": "ok"}
    POST /predict  -> {"estimated_minutes": <float, 1 decimal>}
"""
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

# The model pickle needs `features.pipeline` importable, so put the repo root on the path
# (works even if uvicorn is started from another folder).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from features.pipeline import INPUT_COLUMNS  # noqa: E402  (only the column list, no feature code)

BEST_MODEL_PATH = REPO_ROOT / "modeling" / "best_model.joblib"
DUMMY_MODEL_PATH = REPO_ROOT / "deploy" / "dummy_model.joblib"
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


class PredictRequest(BaseModel):
    """The 9 input columns from CONTRACT.md section 2 (allowed values match exactly)."""

    order_timestamp: str = Field(..., examples=["2024-03-18 14:14:00"],
                                 description="Format YYYY-MM-DD HH:MM:SS")
    pickup_lat: float = Field(..., ge=-90, le=90)
    pickup_lon: float = Field(..., ge=-180, le=180)
    dropoff_lat: float = Field(..., ge=-90, le=90)
    dropoff_lon: float = Field(..., ge=-180, le=180)
    weather: Literal["clear", "cloudy", "rain", "fog", "storm"]
    traffic_level: Literal["low", "medium", "high", "jam"]
    vehicle_type: Literal["bike", "scooter", "car"]
    courier_rating: float = Field(..., ge=1.0, le=5.0)

    @field_validator("order_timestamp")
    @classmethod
    def _check_timestamp(cls, v: str) -> str:
        try:
            datetime.strptime(v, TS_FORMAT)
        except ValueError as exc:
            raise ValueError("order_timestamp must look like 'YYYY-MM-DD HH:MM:SS'") from exc
        return v


class PredictResponse(BaseModel):
    estimated_minutes: float


def load_model():
    """Load best_model.joblib; fall back to the dummy model; return (model, source_name)."""
    if BEST_MODEL_PATH.exists():
        return joblib.load(BEST_MODEL_PATH), "best_model"
    if not DUMMY_MODEL_PATH.exists():
        # Build the temporary model on the fly so a fresh clone still works.
        from deploy.dummy_model import build_and_save

        build_and_save(DUMMY_MODEL_PATH)
    return joblib.load(DUMMY_MODEL_PATH), "dummy_model"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE at startup."""
    try:
        app.state.model, app.state.model_source = load_model()
        print(f"[api] loaded model: {app.state.model_source}")
    except Exception as exc:  # keep /health alive; /predict will report the problem
        app.state.model, app.state.model_source = None, None
        app.state.load_error = str(exc)
        print(f"[api] FAILED to load model: {exc}")
    yield


app = FastAPI(title="Delivery Time Estimator", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Return the estimated delivery time in minutes (invalid input -> 422)."""
    model = getattr(app.state, "model", None)
    if model is None:
        detail = getattr(app.state, "load_error", "model not loaded")
        raise HTTPException(status_code=500, detail=f"Model is not available: {detail}")

    # One-row DataFrame with exactly the 9 input columns, in contract order.
    row = pd.DataFrame([req.model_dump()])[INPUT_COLUMNS]
    try:
        minutes = float(model.predict(row)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    return PredictResponse(estimated_minutes=round(minutes, 1))
