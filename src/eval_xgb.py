"""Optional improved model: XGBoost with lag + promotion + calendar features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .features import add_lag_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["store_nbr", "family", "date"])

    df = add_lag_features(df)

    needed = ["lag1", "lag7", "lag14", "lag28"]
    df_model = df.dropna(subset=needed).copy()

    df_model["dow"] = df_model["date"].dt.dayofweek
    df_model["month"] = df_model["date"].dt.month

    cutoff = pd.Timestamp("2017-01-01")
    train_mask = df_model["date"] < cutoff
    test_mask = df_model["date"] >= cutoff

    train_df = df_model.loc[train_mask]
    test_df = df_model.loc[test_mask]

    if train_df.empty or test_df.empty:
        raise RuntimeError("Train or test split is empty; check date ranges.")

    feature_cols = ["lag1", "lag7", "lag14", "lag28", "onpromotion", "dow", "month"]

    X_train = train_df[feature_cols].values
    y_train = np.log1p(train_df["sales"].values)

    X_test = test_df[feature_cols].values
    y_test = test_df["sales"].values

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)

    score = rmsle(y_test, y_pred)

    print("=== XGBoost Lag + Promotion Model Evaluation ===")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Features: {feature_cols}")
    print(f"RMSLE: {score:.6f}")


if __name__ == "__main__":
    main()
