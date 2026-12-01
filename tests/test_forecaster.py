import numpy as np
import pandas as pd
import pytest
from src.forecaster import Forecaster


def make_data(days=60):
    """Two stores with a clear pattern: store 2 sells double, promo adds 50%."""
    dates = pd.date_range("2015-01-01", periods=days)
    rows = []
    for store, base in [(1, 1000), (2, 2000)]:
        for d in dates:
            promo = int(d.dayofweek < 3)
            sales = base * (1.5 if promo else 1.0)
            rows.append((store, d.dayofweek + 1, d, sales, promo, 0, 0))
    return pd.DataFrame(
        rows,
        columns=["Store", "DayOfWeek", "Date", "Sales", "Promo",
                 "StateHoliday", "SchoolHoliday"],
    )


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        Forecaster().predict(make_data())


def test_predictions_match_input_length_and_are_positive():
    df = make_data()
    f = Forecaster(max_iter=50).fit(df)
    pred = f.predict(df)
    assert len(pred) == len(df)
    assert (pred > 0).all()


def test_learns_a_simple_pattern():
    df = make_data()
    f = Forecaster(max_iter=100).fit(df)
    assert f.evaluate(df)["WAPE_pct"] < 5


def test_handles_unseen_store():
    df = make_data()
    f = Forecaster(max_iter=50).fit(df)
    new = df.copy()
    new["Store"] = 999
    pred = f.predict(new)
    assert pred.notna().all()