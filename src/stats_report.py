import pandas as pd
from scipy import stats


class StatsReport:
    """Statistical analysis of cleaned store sales data."""

    def __init__(self, df: pd.DataFrame, confidence: float = 0.95):
        self.df = df
        self.confidence = confidence

    def promo_lift(self, weekdays_only: bool = False) -> dict:
        """Per-store paired comparison of promo vs. non-promo sales."""
        data = self.df
        if weekdays_only:
            data = data[data["DayOfWeek"] <= 5]

        means = data.groupby(["Store", "Promo"])["Sales"].mean().unstack()
        means = means.rename(columns={0: "no_promo", 1: "promo"}).dropna()

        n = len(means)
        if n < 2:
            raise ValueError("Need at least 2 stores with both promo and non-promo days.")

        lift = (means["promo"] / means["no_promo"] - 1) * 100
        mean = lift.mean()
        low, high = stats.t.interval(
            self.confidence, df=n - 1, loc=mean, scale=stats.sem(lift)
        )
        _, p_value = stats.ttest_rel(means["promo"], means["no_promo"])

        return {
            "n_stores": n,
            "lift_pct": float(mean),
            "ci_low": float(low),
            "ci_high": float(high),
            "p_value": float(p_value),
            "weekdays_only": weekdays_only,
        }

    @staticmethod
    def summarize(result: dict) -> str:
        """Turn a promo_lift result into a plain-English sentence."""
        direction = "higher" if result["lift_pct"] >= 0 else "lower"
        scope = "on weekdays" if result["weekdays_only"] else "across all days"
        certainty = (
            "This is very unlikely to be due to chance."
            if result["p_value"] < 0.001
            else "This could plausibly be due to chance."
            if result["p_value"] >= 0.05
            else "This is unlikely to be due to chance."
        )
        return (
            f"Across {result['n_stores']} stores, promotion days had about "
            f"{abs(result['lift_pct']):.1f}% {direction} sales {scope} "
            f"(95% confident the true effect is between "
            f"{result['ci_low']:.1f}% and {result['ci_high']:.1f}%). {certainty}"
        )