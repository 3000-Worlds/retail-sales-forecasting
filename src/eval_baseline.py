"""Step 1: Evaluate the baseline next-day model with RMSLE."""

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from .baseline_model import BaselineNextDayModel

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"


def rmsle(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["store_nbr", "family", "date"])

    # Evaluation period: 2016–2017 inclusive
    start = datetime(2016, 1, 1)
    end = datetime(2017, 12, 31)
    mask = (df["date"] >= start) & (df["date"] <= end)
    df_eval = df.loc[mask].copy()

    model = BaselineNextDayModel(DATA_PATH)

    y_true = df_eval["sales"].values
    y_pred = model.batch_predict(df_eval, date_col="date").values

    score = rmsle(y_true, y_pred)

    print("=== Baseline Evaluation (Next-Day = Yesterday's Sales) ===")
    print(f"Data file: {DATA_PATH}")
    print(f"Evaluation period: {start.date()} to {end.date()}")
    print(f"Rows evaluated: {len(df_eval)}")
    print(f"Global mean (fallback) used by model: {model.global_mean:.4f}")
    print(f"RMSLE: {score:.6f}")


if __name__ == "__main__":
    main()
