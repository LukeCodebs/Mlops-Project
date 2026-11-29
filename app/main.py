import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# ── JSON logging setup ────────────────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "level": record.levelname,
            "event": record.getMessage(),
            "prediction": getattr(record, "prediction", None),
        })

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("mp181")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="MP181 Power Loom Output Prediction API")

NUMERIC_FEATURES = [
    "loom_age_yr", "thread_count", "power_cuts_min",
    "weaver_exp_yr", "humidity_pct", "shift_hours",
]
CATEGORICAL_FEATURES = ["fabric", "shed"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loom_age_yr: float
    thread_count: int
    power_cuts_min: float = Field(..., le=250)
    weaver_exp_yr: float
    humidity_pct: float
    shift_hours: float = Field(..., ge=3)
    fabric: str
    shed: str


class PredictResponse(BaseModel):
    prediction: float


@lru_cache
def get_model() -> Any:
    model_path = Path(os.environ.get("MP181_MODEL_PATH", "models/model.joblib"))
    if not model_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not found at {model_path}",
        )
    return joblib.load(model_path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    data = req.model_dump()
    df = pd.DataFrame([data])
    prediction = float(model.predict(df)[0])
    if not math.isfinite(prediction):
        raise HTTPException(status_code=500, detail="Model returned a non-finite prediction")

    logger.info("prediction_complete", extra={"prediction": prediction})
    return PredictResponse(prediction=prediction)
