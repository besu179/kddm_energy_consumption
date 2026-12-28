import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MODEL_FILE = MODELS_DIR / "best_energy_model.joblib"
INFO_FILE = MODELS_DIR / "model_info.json"

BUILDING_TYPES = [
    "Education",
    "Office",
    "Entertainment/public assembly",
    "Public services",
    "Lodging/residential",
    "Healthcare",
]

# Test-set CV(RMSE) % by building type from 04models.ipynb (July - Dec 2017)
TYPE_BENCHMARKS = {
    "Healthcare": {"cv_rmse_pct": 13.95, "baseline_cv_rmse_pct": 20.38, "r2": 0.987, "level": "High reliability"},
    "Lodging/residential": {"cv_rmse_pct": 15.28, "baseline_cv_rmse_pct": 22.93, "r2": 0.970, "level": "High reliability"},
    "Public services": {"cv_rmse_pct": 19.97, "baseline_cv_rmse_pct": 27.10, "r2": 0.988, "level": "Good reliability"},
    "Education": {"cv_rmse_pct": 20.02, "baseline_cv_rmse_pct": 25.10, "r2": 0.988, "level": "Good reliability"},
    "Office": {"cv_rmse_pct": 41.88, "baseline_cv_rmse_pct": 65.02, "r2": 0.899, "level": "Moderate (plan a buffer)"},
    "Entertainment/public assembly": {"cv_rmse_pct": 45.14, "baseline_cv_rmse_pct": 59.39, "r2": 0.914, "level": "Moderate (plan a buffer)"},
}

if not MODEL_FILE.exists() or not INFO_FILE.exists():
    raise RuntimeError(
        f"Missing model files in {MODELS_DIR}. Run notebooks/04models.ipynb section 12 first."
    )

model = joblib.load(MODEL_FILE)
model_info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
feature_order = model_info["all_features"]

app = FastAPI(
    title="Building Energy Forecast API",
    description="Predict hourly building electricity use 24 hours ahead.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    building_use: Literal[
        "Education",
        "Office",
        "Entertainment/public assembly",
        "Public services",
        "Lodging/residential",
        "Healthcare",
    ]
    sqm: float = Field(..., gt=0, description="Building floor area in square meters")
    lag_24: float = Field(..., ge=0, description="Electricity use at the same hour yesterday (kWh)")
    lag_168: float = Field(..., ge=0, description="Electricity use at the same hour last week (kWh)")
    avg_week: float = Field(..., ge=0, description="Average hourly use over the past week (kWh)")
    temp: float = Field(..., ge=-50, le=60, description="Expected air temperature (°C)")
    dew: float = Field(..., ge=-60, le=45, description="Expected dew point temperature (°C)")
    wind: float = Field(..., ge=0, le=50, description="Expected wind speed (m/s)")
    hour: int = Field(..., ge=0, le=23, description="Target hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="DuckDB day of week: 0=Sunday ... 6=Saturday")
    month: int = Field(..., ge=1, le=12, description="Month number (1-12)")


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": model_info["model_name"]}


@app.get("/api/model-info")
def get_model_info():
    return {
        "model_name": model_info["model_name"],
        "train_end": model_info["train_end"],
        "test_metrics": model_info["test_metrics"],
        "baseline_cv_rmse_pct": 41.522,
        "building_types": BUILDING_TYPES,
        "type_benchmarks": TYPE_BENCHMARKS,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    is_weekend = 1 if req.day_of_week in (0, 6) else 0

    row = pd.DataFrame([{
        "log_lag_24": np.log1p(req.lag_24),
        "log_lag_168": np.log1p(req.lag_168),
        "log_avg_week": np.log1p(req.avg_week),
        "log_sqm": np.log(req.sqm),
        "temp": req.temp,
        "dew": req.dew,
        "wind": req.wind,
        "is_weekend": is_weekend,
        "building_use": req.building_use,
        "hour": req.hour,
        "day_of_week": req.day_of_week,
        "month": req.month,
    }])[feature_order]

    try:
        raw_pred = float(model.predict(row)[0])
        predicted_kwh = float(np.clip(np.expm1(raw_pred), 0, None))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    vs_yesterday = (
        round(100 * (predicted_kwh - req.lag_24) / req.lag_24, 1)
        if req.lag_24 > 0
        else None
    )
    vs_last_week = (
        round(100 * (predicted_kwh - req.lag_168) / req.lag_168, 1)
        if req.lag_168 > 0
        else None
    )
    bench = TYPE_BENCHMARKS[req.building_use]

    return {
        "predicted_kwh": round(predicted_kwh, 2),
        "intensity_kwh_per_sqm": round(predicted_kwh / req.sqm, 4),
        "vs_yesterday_pct": vs_yesterday,
        "vs_last_week_pct": vs_last_week,
        "is_weekend": bool(is_weekend),
        "model_name": model_info["model_name"],
        "reliability": bench["level"],
        "type_cv_rmse_pct": bench["cv_rmse_pct"],
        "type_baseline_cv_rmse_pct": bench["baseline_cv_rmse_pct"],
    }
