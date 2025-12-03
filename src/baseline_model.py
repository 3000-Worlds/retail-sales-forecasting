"""Baseline next-day sales model and utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]


class BaselineNextDayModel:
    """Predicts today's sales as yesterday's sales for each (store, family)."""

    def __init__(self, csv_path: PathLike) -> None:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = pd.read_csv(csv_path, parse_dates=["date"])
        df = df.sort_values(["store_nbr", "family", "date"])

        if not {"date", "store_nbr", "family", "sales"}.issubset(df.columns):
            raise ValueError("train.csv must contain columns: date, store_nbr, family, sales")

        self._sales_lookup = (
            df.set_index(["store_nbr", "family", "date"])["sales"].astype(float)
        )
        self._global_mean: float = float(df["sales"].mean())

    @property
    def global_mean(self) -> float:
        return self._global_mean

    def _prev_key(
        self,
        store_nbr: int,
        family: str,
        d,
    ) -> Tuple[int, str, pd.Timestamp]:
        d_ts = pd.to_datetime(d)
        prev_date = d_ts - pd.Timedelta(days=1)
        return store_nbr, family, prev_date

    def predict_single(
        self,
        date,
        store_nbr: int,
        family: str,
        onpromotion: Optional[int] = None,
    ) -> float:
        key = self._prev_key(store_nbr=store_nbr, family=family, d=date)
        try:
            val = float(self._sales_lookup.loc[key])
        except KeyError:
            val = self._global_mean
        return float(max(val, 0.0))

    def batch_predict(
        self,
        df_features: pd.DataFrame,
        date_col: str = "date",
    ) -> pd.Series:
        if date_col not in df_features.columns:
            raise ValueError(f"date column '{date_col}' not in df_features")

        required_cols = {"store_nbr", "family"}
        missing = required_cols - set(df_features.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        dates = pd.to_datetime(df_features[date_col])
        prev_dates = dates - pd.Timedelta(days=1)

        index = pd.MultiIndex.from_arrays(
            [
                df_features["store_nbr"].values,
                df_features["family"].values,
                prev_dates.values,
            ],
            names=["store_nbr", "family", "date"],
        )

        y_pred = self._sales_lookup.reindex(index)
        missing_mask = y_pred.isna()
        if missing_mask.any():
            y_pred[missing_mask] = self._global_mean

        return pd.Series(y_pred.values, index=df_features.index, name="predicted")
