"""Build model features from the raw tables.

Every history feature is shifted by at least ``MIN_LAG`` days, the forecast
horizon, so that a feature never uses a sale unknown at forecast time.
"""

import numpy as np
import pandas as pd

SERIES_KEYS = ["store_nbr", "family"]
MIN_LAG = 16
LAGS = [16, 21, 28, 35, 42]
ROLLING_WINDOWS = [7, 14, 28, 56]
SAME_WEEKDAY_LAGS = [21, 28, 35, 42]
MAX_DAYS_SINCE_SALE = 365

DAY_OFF_TYPES = ["Holiday", "Transfer", "Additional", "Bridge"]

CATEGORICAL_FEATURES = ["store_nbr", "family", "store_type", "cluster", "city"]
NUMERIC_FEATURES = [
    "onpromotion",
    "day_of_week",
    "day_of_month",
    "month",
    "is_payday_window",
    "days_to_christmas",
    "is_day_off",
    "is_work_day",
    "is_event",
    "oil_lag_16",
    *[f"sales_lag_{lag}" for lag in LAGS],
    *[f"sales_mean_{window}" for window in ROLLING_WINDOWS],
    "sales_same_weekday_mean",
    "days_since_last_sale",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def make_panel(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per series and calendar day.

    Missing days, such as 25 December, get a missing sales value. This keeps
    the shifts in ``add_history_features`` aligned on calendar days.
    """
    rows = rows.assign(
        store_nbr=rows["store_nbr"].astype(int),
        family=rows["family"].astype(str),
    )
    dates = pd.date_range(rows["date"].min(), rows["date"].max(), name="date")
    series = rows[SERIES_KEYS].drop_duplicates()
    grid = series.merge(pd.DataFrame({"date": dates}), how="cross")

    columns = ["date", *SERIES_KEYS, "sales", "onpromotion"]
    panel = grid.merge(
        rows.reindex(columns=columns), on=["date", *SERIES_KEYS], how="left"
    )
    panel["onpromotion"] = panel["onpromotion"].fillna(0)
    return panel.sort_values([*SERIES_KEYS, "date"], ignore_index=True)


def add_calendar_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add features derived from the date only."""
    date = panel["date"]
    christmas = pd.to_datetime(date.dt.year.astype(str) + "-12-25")

    return panel.assign(
        day_of_week=date.dt.day_of_week,
        day_of_month=date.dt.day,
        month=date.dt.month,
        is_payday_window=((date.dt.day <= 3) | date.dt.is_month_end).astype(int),
        days_to_christmas=(christmas - date).dt.days.where(date.dt.month == 12, -1),
    )


def holiday_flags(holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Return day-off, work-day and event flags for each date and store.

    A holiday applies to every store when national, to the stores of its
    province when regional, and to the stores of its city when local. A
    transferred holiday is a normal day: the day off moves to its
    ``Transfer`` row.
    """
    holidays = holidays[~holidays["transferred"]].assign(
        type=holidays["type"].astype(str), locale=holidays["locale"].astype(str)
    )
    stores = stores.assign(store_nbr=stores["store_nbr"].astype(int))[
        ["store_nbr", "city", "state"]
    ].astype({"city": str, "state": str})

    national = holidays[holidays["locale"] == "National"].merge(
        stores[["store_nbr"]], how="cross"
    )
    regional = holidays[holidays["locale"] == "Regional"].merge(
        stores, left_on="locale_name", right_on="state"
    )
    local = holidays[holidays["locale"] == "Local"].merge(
        stores, left_on="locale_name", right_on="city"
    )
    events = pd.concat([national, regional, local])[["date", "store_nbr", "type"]]

    flags = events.assign(
        is_day_off=events["type"].isin(DAY_OFF_TYPES),
        is_work_day=events["type"] == "Work Day",
        is_event=events["type"] == "Event",
    )
    return (
        flags.groupby(["date", "store_nbr"])[["is_day_off", "is_work_day", "is_event"]]
        .max()
        .astype(int)
        .reset_index()
    )


def add_store_features(
    panel: pd.DataFrame, stores: pd.DataFrame, holidays: pd.DataFrame
) -> pd.DataFrame:
    """Add store attributes and holiday flags."""
    store_attributes = stores.assign(store_nbr=stores["store_nbr"].astype(int)).rename(
        columns={"type": "store_type"}
    )[["store_nbr", "store_type", "cluster", "city"]]

    panel = panel.merge(store_attributes, on="store_nbr", how="left")
    panel = panel.merge(
        holiday_flags(holidays, stores), on=["date", "store_nbr"], how="left"
    )
    flag_columns = ["is_day_off", "is_work_day", "is_event"]
    panel[flag_columns] = panel[flag_columns].fillna(0).astype(int)
    return panel


def _to_long(wide: pd.DataFrame) -> pd.Series:
    """Turn a date x series table back into a series aligned on the panel."""
    return wide.stack(SERIES_KEYS, future_stack=True)


def add_history_features(panel: pd.DataFrame, oil: pd.DataFrame) -> pd.DataFrame:
    """Add lagged sales, rolling means, recency and the lagged oil price."""
    log_sales = np.log1p(
        panel.set_index(["date", *SERIES_KEYS])["sales"].unstack(SERIES_KEYS)
    )
    shifted = log_sales.shift(MIN_LAG)

    history = {f"sales_lag_{lag}": log_sales.shift(lag) for lag in LAGS}
    for window in ROLLING_WINDOWS:
        history[f"sales_mean_{window}"] = shifted.rolling(window, min_periods=1).mean()
    history["sales_same_weekday_mean"] = sum(
        log_sales.shift(lag) for lag in SAME_WEEKDAY_LAGS
    ) / len(SAME_WEEKDAY_LAGS)

    day_number = np.arange(len(log_sales))[:, None]
    last_sale_day = (
        pd.DataFrame(
            np.where(log_sales > 0, day_number, np.nan),
            index=log_sales.index,
            columns=log_sales.columns,
        )
        .ffill()
        .shift(MIN_LAG)
    )
    days_since = day_number - last_sale_day
    history["days_since_last_sale"] = days_since.fillna(MAX_DAYS_SINCE_SALE).clip(
        upper=MAX_DAYS_SINCE_SALE
    )

    features = pd.DataFrame({name: _to_long(wide) for name, wide in history.items()})
    panel = panel.merge(features, left_on=["date", *SERIES_KEYS], right_index=True)

    oil_price = (
        oil.set_index("date")["dcoilwtico"]
        .reindex(pd.date_range(oil["date"].min(), panel["date"].max()))
        .ffill()
        .shift(MIN_LAG)
    )
    panel["oil_lag_16"] = panel["date"].map(oil_price)
    return panel


def build_features(
    rows: pd.DataFrame,
    stores: pd.DataFrame,
    holidays: pd.DataFrame,
    oil: pd.DataFrame,
) -> pd.DataFrame:
    """Return the panel with every model feature.

    ``rows`` holds the known sales and, for the days to forecast, rows with a
    missing ``sales`` value and their ``onpromotion`` count.
    """
    panel = make_panel(rows)
    panel = add_calendar_features(panel)
    panel = add_store_features(panel, stores, holidays)
    panel = add_history_features(panel, oil)

    for column in CATEGORICAL_FEATURES:
        panel[column] = panel[column].astype(str).astype("category")
    return panel.sort_values([*SERIES_KEYS, "date"], ignore_index=True)
