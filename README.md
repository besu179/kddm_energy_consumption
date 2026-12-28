# Building Energy Consumption Analysis and Prediction

**Group Members:** Aman Awlachew, Besufikad Yalew, Fares Abinet, Marian Jemal, Yeab Chanyalew, Yomlata Assefa

This project analyzes hourly electricity use from the **Building Data Genome Project 2 (BDG2)** dataset (January 2016 – December 2017) using **DuckDB**, **pandas**, **matplotlib**, and **scikit-learn**.

## Project Goals

1. **What affects electricity use?** (weather, time, building size, and building type)
2. **How much electricity will a building use 24 hours ahead?** (Baseline, Ridge Regression, Random Forest, and Histogram Gradient Boosting)

## Project Structure

```text
kddm_energy_consumption/
├── app/
│   ├── main.py                   # FastAPI backend serving predictions & metadata
│   └── static/                   # Stakeholder web interface (HTML/CSS/JS)
├── models/
│   ├── best_energy_model.joblib  # Saved HistGradientBoosting pipeline
│   └── model_info.json           # Feature list, settings & test metrics
├── notebooks/
│   ├── 01eda.ipynb               # Load raw CSVs into DuckDB, explore & spot data issues
│   ├── 02warehouse.ipynb         # Clean data, build & validate the dw star schema
│   ├── 03relationships.ipynb     # Analyze temperature, time, size & building-type patterns
│   ├── 04models.ipynb            # 24h-ahead forecasting models, CV, test eval & summary
│   └── energy_consumption.ipynb  # Original combined blueprint (reference)
├── src/
│   └── energy_consumption/
│       └── __init__.py
├── pyproject.toml
├── uv.lock
└── README.md
```

*(Note: `data/raw/` CSV files and `data/warehouse/energy.duckdb` are ignored by `.gitignore` because of file size. Place the 4 BDG2 CSVs — `metadata.csv`, `weather.csv`, `electricity.csv`, and `electricity_cleaned.csv` — inside `data/raw/` to re-run from scratch.)*

## How to Run

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Start Jupyter Lab:**
   ```bash
   uv run jupyter lab
   ```
3. **Run the notebooks in order:**
   1. `notebooks/01eda.ipynb`
   2. `notebooks/02warehouse.ipynb`
   3. `notebooks/03relationships.ipynb`
   4. `notebooks/04models.ipynb`

## Key Rules & Setup

- **Scope:** Electricity only, 6 building types (`Education`, `Office`, `Entertainment/public assembly`, `Public services`, `Lodging/residential`, `Healthcare`)
- **Sample:** Up to 50 random buildings per type (`SEED = 42`) → **276 buildings** (26 Healthcare)
- **Data cleaning:** `electricity_cleaned.csv` (zeros treated as missing), buildings with >50% missing in training dropped, weather gaps ≤ 3 hours interpolated, `Eagle` timestamps converted from UTC to `US/Eastern`
- **Time split:** Train Jan 2016 – Jun 2017 (400,000-row sample for modeling) | Test Jul 2017 – Dec 2017
- **No future leakage:** Past usage features (`lag_24`, `lag_168`, `avg_week`) are at least 24 hours old; recorded weather stands in for weather forecasts

## Final Test-Set Results (July – December 2017)

| Model | MAE (kWh) | RMSE (kWh) | R² | CV(RMSE) % | Median Bldg CV(RMSE) % | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`lag_168`) | 16.406 | 54.629 | 0.935 | 41.522 | 23.030 | 0.00 |
| Ridge Regression | 12.955 | 40.525 | 0.964 | 30.802 | 17.352 | 0.70 |
| Random Forest | **11.676** | 38.609 | **0.968** | 29.346 | **16.346** | 57.66 |
| **HistGradientBoosting** | 12.309 | **38.127** | **0.968** | **28.980** | 16.655 | 5.71 |

- **Selected best model (by CV(RMSE) %):** **HistGradientBoosting** — cuts error from **41.52%** (baseline) to **28.98%**, while training ~10× faster than Random Forest.
- **By building type (HistGradientBoosting CV(RMSE) % vs. baseline):**
  - Healthcare: **13.95%** (vs. 20.38%)
  - Lodging/residential: **15.28%** (vs. 22.93%)
  - Public services: **19.97%** (vs. 27.10%)
  - Education: **20.02%** (vs. 25.10%)
  - Office: **41.88%** (vs. 65.02%)
  - Entertainment/public assembly: **45.14%** (vs. 59.39%)

## Using the Saved Model

The selected **HistGradientBoosting** pipeline is exported to `models/best_energy_model.joblib` (with feature metadata in `models/model_info.json`).

### Option 1: Launch the Stakeholder Web App (FastAPI)

```bash
uv run uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser (API docs at **http://127.0.0.1:8000/docs**).

### Option 2: Load Directly in Python

```python
import joblib, numpy as np, pandas as pd

model = joblib.load("models/best_energy_model.joblib")
row = pd.DataFrame([{
    "log_lag_24": np.log1p(120.0), "log_lag_168": np.log1p(115.0),
    "log_avg_week": np.log1p(110.0), "log_sqm": np.log(5000.0),
    "temp": 24.0, "dew": 15.0, "wind": 3.2, "is_weekend": 0,
    "building_use": "Office", "hour": 14, "day_of_week": 2, "month": 7,
}])
predicted_kwh = float(np.clip(np.expm1(model.predict(row)[0]), 0, None))
```
