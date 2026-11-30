import pandas as pd


class DataCleaner:
    """Cleans raw daily store sales data (Rossmann format)."""

    def __init__(self):
        self.report = {}  # records what each step removed or changed

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        self.report = {"rows_in": len(df)}
        out = df.copy()  # never modify the caller's data

        out = self._parse_dates(out)
        out = self._drop_closed_days(out)
        out = self._drop_zero_sales(out)
        out = self._encode_state_holiday(out)
        out = out.sort_values(["Store", "Date"]).reset_index(drop=True)

        self.report["rows_out"] = len(out)
        return out

    def _parse_dates(self, df):
        df["Date"] = pd.to_datetime(df["Date"])
        return df

    def _drop_closed_days(self, df):
        before = len(df)
        df = df[df["Open"] == 1]
        self.report["closed_days_removed"] = before - len(df)
        return df

    def _drop_zero_sales(self, df):
        before = len(df)
        df = df[df["Sales"] > 0]
        self.report["zero_sales_removed"] = before - len(df)
        return df

    def _encode_state_holiday(self, df):
        df = df.copy()
        df["StateHoliday"] = (df["StateHoliday"].astype(str) != "0").astype(int)
        return df