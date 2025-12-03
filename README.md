How si this for the Readme?

Next-day retail sales forecasting baseline, RMSLE evaluation, and a FastAPI prediction service.

This project implements Step 1 and Step 2 of the technical assignment using the provided dataset (date, store_nbr, family, sales, onpromotion).

Project Structure
roms-assignment/
  data/
    train.csv
  src/
    baseline_model.py    # Step 1 baseline: yesterday → today
    eval_baseline.py     # Step 1 evaluation (RMSLE on 2016–2017)
    api.py               # Step 2 prediction API (FastAPI)
  tests/
    test_baseline.py     # Optional baseline sanity tests
  Dockerfile
  requirements.txt
  README.md

Quickstart
1. Install dependencies
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

2. Step 1 — Evaluate the baseline model
python -m src.eval_baseline

This:
- Loads data/train.csv
- Applies the baseline next-day model
predicted sales = yesterday’s sales for the same (store_nbr, family)

- Falls back to the global mean if yesterday’s value is missing
(e.g. first day of a store/family)

- Computes RMSLE on all rows from 2016–2017

Typical output:

=== Baseline Evaluation (Next-Day = Yesterday's Sales) ===
Rows evaluated: 390720
Global mean (fallback): 341.8394
RMSLE: 0.718822

Comparison of baseline vs. improved model
python -m src.eval_xgb

- Baseline (lag-1 only): RMSLE = 0.7188
- Improved XGBoost model** (lags 1/7/14/28 + promotions + calendar features): RMSLE = 0.5578

This is a ~22% reduction in RMSLE, showing that adding simple seasonality and promotion signals greatly improves next-day forecasting accuracy while keeping the model small and production-friendly.


3. Step 2 — Run the prediction API locally
uvicorn src.api:app --reload --port 8000


Example prediction request:

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "date": "2017-08-16",
        "store_nbr": 1,
        "family": "BEVERAGES",
        "onpromotion": 5
      }'


The API loads the baseline model once at startup and returns the next-day prediction.

4. Run tests
pytest

Docker
Build:
docker build -t roms-baseline .

Run:
docker run -p 8000:8000 roms-baseline

Notes & Design Choices
Baseline Model (Step 1)

Prediction rule
sales(store_nbr, family, date) = sales(store_nbr, family, date - 1 day)

Fallback
If yesterday’s entry is missing, use the global mean of all sales in train.csv.

Reasoning
This matches the assignment’s requirement for a simple, explainable baseline.

RMSLE Metric
Used because retail sales are highly skewed and contain many zeros.
RMSLE measures proportional error, handles zero sales cleanly via log1p,
and downweights extreme outliers (holiday spikes, promotions).

API (Step 2)
/health — simple service check
/predict — accepts {date, store_nbr, family, onpromotion}
(baseline ignores onpromotion but accepts it for future upgrade compatibility)

Step 3 – Production design

This section describes how I would run the model in production, given:

- All stores operate from 09:00–22:00
- By 05:00 each morning, MySQL must contain today’s predicted sales for every (store_nbr, family)
- Historical sales (similar to train.csv) are stored in MySQL and become available from 22:00 the previous day

The goal is a nightly batch prediction pipeline that is reliable, observable, and easy to evolve as the model improves.

3.1 High-level architecture

Core components:

- MySQL (operational DB)
  - daily_sales table  
    Columns like: date, store_nbr, family, sales, onpromotion, ...  
    Ingested from store systems; complete for day D−1 by ~22:00
  - daily_sales_forecast table  
    Columns like: date, store_nbr, family, predicted_sales, model_version, generated_at
- Model training pipeline (offline)  
  Runs less frequently (e.g. weekly or monthly). Reads history from daily_sales; builds features (lags, calendar, promotions); trains/updates the model (baseline or XGBoost variant); writes model artifact + metadata to a model registry (e.g. object storage + version table).
- Nightly batch scoring job (inference)  
  Runs every night between 22:00 and 05:00 (e.g. scheduled at 23:00 with retries). Loads the latest approved model from the model registry; reads data from MySQL, builds features for today, predicts, and writes to daily_sales_forecast.
- Orchestration & infrastructure  
  A scheduler/orchestrator (e.g. Airflow, Prefect, Kubernetes CronJob, or a managed job scheduler); containerized job image (similar to the Step-2 Docker image but with batch entrypoint instead of HTTP); monitoring & alerting (job status, SLAs, prediction quality).

3.2 Daily batch prediction flow (22:00 → 05:00)

Goal: For calendar day D, have forecasts for all (store_nbr, family) in MySQL by 05:00 D.

Assume:

- Day D−1’s actuals are fully written into daily_sales by 22:00 D−1
- We schedule the batch job at 23:00 D−1, with enough retry window before 05:00

Step-by-step:

1) Trigger  
At 23:00, the scheduler starts the “Daily Sales Forecast” job for day D.

2) Load data from MySQL  
Read all rows from daily_sales up to and including D−1. This includes enough history to compute lag features (e.g. at least D−28 if we use lag-28). Optionally, cache/store a small “feature store” or daily snapshot if the dataset grows large.

3) Build features  
For each (store_nbr, family) and target date D, build:  
Lag features: lag1, lag7, lag14, lag28 (sales on D−1, D−7, D−14, D−28)  
Promotion info: onpromotion for D (or last known promotion schedule)  
Calendar features: day-of-week, month, holiday flags if available  
This uses the same feature engineering logic as during training (e.g. the logic in src/features.py generalized for day D).

4) Load model  
Fetch latest approved model version from the model registry:  
Baseline implementation: model code + parameters stored in Git/container only  
Improved implementation: deserialized XGBoost model from S3/Blob storage or a model registry (MLflow, etc.)  
Keep a configuration like current_production_model_version in MySQL or config store.

5) Batch inference  
For all (store_nbr, family) rows for date D:  
Compute predicted_sales = model(features_for_D)  
The job runs in batch (no HTTP in the hot path), to avoid network overhead and simplify scaling.

6) Write predictions back to MySQL  
Upsert into daily_sales_forecast:  
date = D; store_nbr; family; predicted_sales; model_version; generated_at timestamp  
Use an idempotent pattern such as INSERT ... ON DUPLICATE KEY UPDATE, so reruns for the same day are safe.

7) Validation & checks  
Sanity checks:  
Row count in daily_sales_forecast for date D matches the number of (store_nbr, family) combinations in daily_sales (or expected master list of stores/families).  
Basic distribution checks (e.g. min/max/mean within reasonable range, no negative predictions).  
If checks fail, either: retry with the previous production model version, or fall back to a simpler baseline (lag-1 only) rather than failing silently.

8) SLA enforcement  
The orchestrator tracks job duration and completion. If predictions are not successfully written by, say, 04:00, raise alerts so on-call can intervene before the 05:00 SLA.

3.3 Model training & lifecycle

The training pipeline is separate from the nightly scoring job:

- Runs periodically (e.g. weekly)
- Steps: Pull a longer history window from daily_sales (e.g. last N months/years); rebuild lag and calendar features (same code as used for inference); train or fine-tune the model (e.g. XGBoost with lags + promotions + calendar); evaluate on a recent holdout period (e.g. last month). If performance improves and passes validation checks: register the new model artifact as model_version = k+1; update the “current production model” pointer. The nightly job always uses the current production model so it doesn’t need to change when models are retrained. This separation keeps the daily pipeline stable and allows experimentation on the training side without risking the 05:00 SLA.

3.4 Monitoring, drift, and failure handling

Monitoring:

- Job-level: Did the job complete successfully? Runtime duration, row counts read/written.
- Data-level: Distribution of features (sales, promotions) vs. historical distributions. Distribution of predictions for day D vs recent days.
- Model-level (delayed): Once actuals for day D arrive (the next day), join daily_sales_forecast with daily_sales and compute daily RMSLE and per-store/per-family error statistics; track these over time to detect drift.

Failure handling:

- If the job fails early: alert on-call and allow manual rerun.
- If the model fails to load or predictions look clearly wrong: automatically fall back to the simpler lag-1 baseline model for that day; log that a fallback occurred (e.g. fallback_model_used = true). This ensures that downstream systems always have predictions, even if they are from a simpler model, rather than missing data.