"""Feature engineering helpers for the improved model."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("store_nbr", "family"),
    target_col: str = "sales",
) -> pd.DataFrame:
    """Add basic lags (1, 7, 14, 28) grouped by store/family."""
    df = df.sort_values(list(group_cols) + ["date"]).copy()
    g = df.groupby(list(group_cols), sort=False)[target_col]

    df["lag1"] = g.shift(1)
    df["lag7"] = g.shift(7)
    df["lag14"] = g.shift(14)
    df["lag28"] = g.shift(28)

    return df
