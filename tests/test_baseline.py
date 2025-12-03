"""Basic sanity tests for BaselineNextDayModel."""

import pytest
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.baseline_model import BaselineNextDayModel


def test_previous_day_prediction(tmp_path: Path) -> None:
    # Create a tiny CSV with two consecutive days
    data = [
        {"date": "2017-01-01", "store_nbr": 1, "family": "A", "sales": 10.0, "onpromotion": 0},
        {"date": "2017-01-02", "store_nbr": 1, "family": "A", "sales": 20.0, "onpromotion": 0},
    ]
    df = pd.DataFrame(data)
    csv_path = tmp_path / "train.csv"
    df.to_csv(csv_path, index=False)

    model = BaselineNextDayModel(csv_path)

    # Prediction for 2017-01-02 should equal sales on 2017-01-01
    pred = model.predict_single(date=date(2017, 1, 2), store_nbr=1, family="A")
    assert pred == 10.0


def test_global_mean_fallback(tmp_path: Path) -> None:
    # Only one day of data -> previous day will be missing
    data = [
        {"date": "2017-01-01", "store_nbr": 1, "family": "A", "sales": 30.0, "onpromotion": 0},
    ]
    df = pd.DataFrame(data)
    csv_path = tmp_path / "train.csv"
    df.to_csv(csv_path, index=False)

    model = BaselineNextDayModel(csv_path)

    pred = model.predict_single(date=date(2017, 1, 2), store_nbr=1, family="A")
    # With only one row, global mean == 30.0
    assert pred == pytest.approx(model.global_mean)
