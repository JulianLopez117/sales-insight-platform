import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
            "Month", "Day", "WeekOfYear",
            "store_mean", "store_dow_mean", "store_promo_mean"]


class Forecaster:
    """Forecasts daily store sales from cleaned data."""

    def __init__(self, max_iter: int = 300, learning_rate: float = 0.1):
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=learning_rate, random_state=42
        )
        self.is_fitted = False

    def fit(self, train: pd.DataFrame) -> "Forecaster":
        self.store_mean = train.groupby("Store")["Sales"].mean().rename("store_mean")
        self.store_dow_mean = (
            train.groupby(["Store", "DayOfWeek"])["Sales"].mean().rename("store_dow_mean")
        )
        self.store_promo_mean = (
            train.groupby(["Store", "Promo"])["Sales"].mean().rename("store_promo_mean")
        )
        X = self._features(train)
        self.model.fit(X, np.log1p(train["Sales"]))
        self.is_fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._features(df)
        return pd.Series(np.expm1(self.model.predict(X)), index=df.index, name="forecast")

    def evaluate(self, df: pd.DataFrame) -> dict:
        pred = self.predict(df)
        err = (df["Sales"] - pred).abs()
        return {
            "MAE": float(err.mean()),
            "WAPE_pct": float(err.sum() / df["Sales"].sum() * 100),
        }

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["Month"] = d["Date"].dt.month
        d["Day"] = d["Date"].dt.day
        d["WeekOfYear"] = d["Date"].dt.isocalendar().week.astype(int)
        d = d.join(self.store_mean, on="Store")
        d = d.join(self.store_dow_mean, on=["Store", "DayOfWeek"])
        d = d.join(self.store_promo_mean, on=["Store", "Promo"])
        return d[FEATURES]