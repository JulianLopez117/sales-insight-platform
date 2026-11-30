import pandas as pd
from src.data_cleaner import DataCleaner


def make_sample():
    """A tiny hand-made dataset where we know the right answer."""
    return pd.DataFrame({
        "Store": [1, 1, 1, 2],
        "DayOfWeek": [1, 2, 3, 1],
        "Date": ["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-05"],
        "Sales": [5000, 0, 0, 4000],
        "Customers": [500, 0, 0, 400],
        "Open": [1, 0, 1, 1],      # row 2 closed, row 3 open but zero sales
        "Promo": [1, 0, 0, 1],
        "StateHoliday": ["0", "a", "0", "b"],
        "SchoolHoliday": [0, 0, 0, 1],
    })


def test_drops_closed_days():
    cleaner = DataCleaner()
    cleaner.clean(make_sample())
    assert cleaner.report["closed_days_removed"] == 1


def test_drops_open_days_with_zero_sales():
    cleaner = DataCleaner()
    cleaner.clean(make_sample())
    assert cleaner.report["zero_sales_removed"] == 1


def test_converts_dates_to_datetime():
    result = DataCleaner().clean(make_sample())
    assert pd.api.types.is_datetime64_any_dtype(result["Date"])


def test_state_holiday_becomes_zero_one_flag():
    result = DataCleaner().clean(make_sample())
    assert set(result["StateHoliday"].unique()) <= {0, 1}
    # the remaining store 2 row had holiday code "b", so it should be 1
    assert result[result["Store"] == 2]["StateHoliday"].iloc[0] == 1


def test_does_not_modify_input():
    raw = make_sample()
    DataCleaner().clean(raw)
    assert len(raw) == 4              # original still has all rows
    assert not pd.api.types.is_datetime64_any_dtype(raw["Date"])  # dates still text


def test_row_counts_add_up():
    cleaner = DataCleaner()
    result = cleaner.clean(make_sample())
    r = cleaner.report
    assert r["rows_in"] - r["closed_days_removed"] - r["zero_sales_removed"] == r["rows_out"]
    assert len(result) == 2