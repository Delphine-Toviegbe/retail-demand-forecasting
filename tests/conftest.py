"""Shared test data and fixtures."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from demand_forecasting.features.build import (
    CATEGORICAL_FEATURES,
    FEATURES,
    build_features,
)
from demand_forecasting.models.forecaster import Forecaster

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


LAST_DATE = pd.Timestamp("2017-04-10")


@pytest.fixture
def history():
    dates = pd.date_range("2017-01-01", LAST_DATE)
    rng = np.random.default_rng(0)
    rows = [
        {
            "date": date,
            "store_nbr": store,
            "family": family,
            "sales": 0.0 if family == "BOOKS" else float(rng.integers(5, 50)),
            "onpromotion": 0,
        }
        for date in dates
        for store in (1, 2)
        for family in ("BOOKS", "DAIRY", "PRODUCE")
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def forecaster(history):
    features = build_features(history, STORES, NO_HOLIDAYS, OIL).dropna(
        subset=["sales_lag_42"]
    )
    booster = lgb.train(
        {"objective": "regression", "verbose": -1, "min_data_in_leaf": 5},
        lgb.Dataset(features[FEATURES], np.log1p(features["sales"])),
        num_boost_round=5,
    )
    metadata = {
        "last_date": str(LAST_DATE.date()),
        "horizon": 16,
        "inactive_days": 28,
        "categories": {
            column: [str(value) for value in features[column].cat.categories]
            for column in CATEGORICAL_FEATURES
        },
    }
    tables = {
        "history": history,
        "stores": STORES,
        "holidays": NO_HOLIDAYS,
        "oil": OIL,
    }
    return Forecaster(booster, metadata, tables)
