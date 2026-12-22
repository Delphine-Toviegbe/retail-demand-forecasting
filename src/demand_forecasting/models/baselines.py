"""Naive forecasts that any model has to beat."""

import pandas as pd

from demand_forecasting.features.build import SERIES_KEYS


def mean_last_days(history: pd.DataFrame, rows: pd.DataFrame, days: int = 14):
    """Forecast the mean of the last ``days`` known days of each series."""
    cutoff = history["date"].max()
    recent = history[history["date"] > cutoff - pd.Timedelta(days=days)]
    means = recent.groupby(SERIES_KEYS, observed=True)["sales"].mean().rename("pred")
    return rows.join(means, on=SERIES_KEYS)["pred"].fillna(0).to_numpy()


def same_weekday(history: pd.DataFrame, rows: pd.DataFrame, weeks: int = 4):
    """Forecast the mean of the same weekday over the last ``weeks`` weeks."""
    cutoff = history["date"].max()
    recent = history[history["date"] > cutoff - pd.Timedelta(weeks=weeks)]
    means = (
        recent.assign(weekday=recent["date"].dt.day_of_week)
        .groupby([*SERIES_KEYS, "weekday"], observed=True)["sales"]
        .mean()
        .rename("pred")
    )
    keyed = rows.assign(weekday=rows["date"].dt.day_of_week)
    return keyed.join(means, on=[*SERIES_KEYS, "weekday"])["pred"].fillna(0).to_numpy()
