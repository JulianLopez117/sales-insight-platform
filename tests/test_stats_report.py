import pandas as pd
import pytest
from src.stats_report import StatsReport


def make_sample():
    """3 stores with known lifts of 50%, 40%, 60% (mean 50%), plus one Sunday row."""
    rows = [
        # store, promo, sales, day_of_week
        (1, 0, 100, 1), (1, 1, 150, 1),
        (2, 0, 200, 1), (2, 1, 280, 1),
        (3, 0, 100, 1), (3, 1, 160, 1),
        (1, 1, 10000, 7),  # Sunday outlier, should be ignored when weekdays_only
    ]
    return pd.DataFrame(rows, columns=["Store", "Promo", "Sales", "DayOfWeek"])


def test_lift_matches_hand_calculation():
    result = StatsReport(make_sample()[:-1]).promo_lift()
    assert result["n_stores"] == 3
    assert result["lift_pct"] == pytest.approx(50.0)
    assert result["ci_low"] < 50.0 < result["ci_high"]


def test_weekdays_only_ignores_weekend_rows():
    result = StatsReport(make_sample()).promo_lift(weekdays_only=True)
    assert result["lift_pct"] == pytest.approx(50.0)


def test_too_few_stores_raises():
    one_store = make_sample()[:2]
    with pytest.raises(ValueError):
        StatsReport(one_store).promo_lift()


def test_summary_is_plain_english():
    report = StatsReport(make_sample()[:-1])
    text = StatsReport.summarize(report.promo_lift())
    assert "50.0% higher" in text
    assert "3 stores" in text