import numpy as np
import pandas as pd
import pytest

from demand_forecasting.features.build import (
    FEATURES,
    MIN_LAG,
    build_features,
    holiday_flags,
    make_panel,
)

STORES = pd.DataFrame(
    {
        "store_nbr": [1, 2],
        "city": ["Quito", "Guayaquil"],
        "state": ["Pichincha", "Guayas"],
        "type": ["A", "B"],
        "cluster": [1, 2],
    }
)
OIL = pd.DataFrame(
    {"date": pd.date_range("2017-01-01", periods=120), "dcoilwtico": 50.0}
)
NO_HOLIDAYS = pd.DataFrame(
    columns=["date", "type", "locale", "locale_name", "description", "transferred"]
).astype({"date": "datetime64[ns]", "transferred": bool})


@pytest.fixture
def sales():
    dates = pd.date_range("2017-01-01", periods=100)
    rng = np.random.default_rng(0)
    rows = [
        {
            "date": date,
            "store_nbr": store,
            "family": family,
            "sales": rng.integers(0, 50),
            "onpromotion": 0,
        }
        for date in dates
        for store in (1, 2)
        for family in ("DAIRY", "PRODUCE")
    ]
    return pd.DataFrame(rows)


def test_panel_fills_missing_days(sales):
    missing_day = pd.Timestamp("2017-02-10")
    panel = make_panel(sales[sales["date"] != missing_day])

    assert len(panel) == len(sales)
    assert panel.loc[panel["date"] == missing_day, "sales"].isna().all()


def test_features_ignore_the_last_days_before_forecast(sales):
    """Changing the last MIN_LAG - 1 days must not change today's features."""
    today = sales["date"].max()
    changed = sales.copy()
    recent = changed["date"] > today - pd.Timedelta(days=MIN_LAG)
    changed.loc[recent & (changed["date"] < today), "sales"] = 1_000

    original = build_features(sales, STORES, NO_HOLIDAYS, OIL)
    modified = build_features(changed, STORES, NO_HOLIDAYS, OIL)

    pd.testing.assert_frame_equal(
        original.loc[original["date"] == today, FEATURES],
        modified.loc[modified["date"] == today, FEATURES],
    )


def test_lag_feature_uses_the_right_day(sales):
    features = build_features(sales, STORES, NO_HOLIDAYS, OIL)
    row = features.iloc[-1]
    expected = sales[
        (sales["store_nbr"] == 2)
        & (sales["family"] == "PRODUCE")
        & (sales["date"] == row["date"] - pd.Timedelta(days=16))
    ]["sales"].item()

    assert row["sales_lag_16"] == pytest.approx(np.log1p(expected))


def test_holiday_flags_follow_locale_and_transfers():
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2017-03-01", "2017-03-02", "2017-03-03", "2017-03-04"]
            ),
            "type": ["Holiday", "Holiday", "Transfer", "Holiday"],
            "locale": ["Local", "National", "National", "Regional"],
            "locale_name": ["Quito", "Ecuador", "Ecuador", "Guayas"],
            "description": ["a", "b", "Traslado b", "c"],
            "transferred": [False, True, False, False],
        }
    )

    flags = holiday_flags(holidays, STORES).set_index(["date", "store_nbr"])

    assert flags.loc[("2017-03-01", 1), "is_day_off"] == 1
    assert ("2017-03-01", 2) not in flags.index
    assert ("2017-03-02", 1) not in flags.index
    assert flags.loc[("2017-03-03", 2), "is_day_off"] == 1
    assert flags.loc[("2017-03-04", 2), "is_day_off"] == 1
    assert ("2017-03-04", 1) not in flags.index
