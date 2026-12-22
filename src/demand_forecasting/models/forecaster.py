"""Load a trained model and forecast from its saved history."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from demand_forecasting.features.build import (
    CATEGORICAL_FEATURES,
    FEATURES,
    SERIES_KEYS,
    build_features,
)

MODEL_FILE = "model.txt"
METADATA_FILE = "metadata.json"
TABLE_FILES = ("history", "stores", "holidays", "oil")


def inactive_series(history: pd.DataFrame, days: int) -> pd.MultiIndex:
    """Return the series without any sale in the last ``days`` days."""
    cutoff = history["date"].max()
    recent = history[history["date"] > cutoff - pd.Timedelta(days=days)]
    totals = recent.groupby(SERIES_KEYS, observed=True)["sales"].sum()
    return totals[totals == 0].index


def finalize(log_predictions, rows: pd.DataFrame, inactive: pd.MultiIndex):
    """Convert log predictions to volumes, forecasting zero for inactive series."""
    predictions = np.clip(np.expm1(log_predictions), 0, None)
    keys = pd.MultiIndex.from_frame(rows[SERIES_KEYS].astype(str))
    inactive = inactive.set_levels([level.astype(str) for level in inactive.levels])
    predictions[keys.isin(inactive)] = 0
    return predictions


def with_categories(features: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Return the model inputs with the categories seen during training."""
    inputs = features[FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        inputs[column] = pd.Categorical(
            inputs[column].astype(str), categories=categories[column]
        )
    return inputs


class Forecaster:
    """Forecast daily sales for the days following the saved history."""

    def __init__(self, booster: lgb.Booster, metadata: dict, tables: dict):
        self.booster = booster
        self.metadata = metadata
        self.tables = tables
        self.last_date = pd.Timestamp(metadata["last_date"])
        self.horizon = metadata["horizon"]
        self.inactive = inactive_series(tables["history"], metadata["inactive_days"])

    @classmethod
    def load(cls, folder: Path) -> "Forecaster":
        folder = Path(folder)
        if not (folder / MODEL_FILE).is_file():
            raise FileNotFoundError(f"No model found in {folder}")
        booster = lgb.Booster(model_file=str(folder / MODEL_FILE))
        metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
        tables = {
            name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLE_FILES
        }
        return cls(booster, metadata, tables)

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / MODEL_FILE))
        (folder / METADATA_FILE).write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )
        for name, table in self.tables.items():
            table.to_parquet(folder / f"{name}.parquet", index=False)

    @property
    def first_date(self) -> pd.Timestamp:
        return self.last_date + pd.Timedelta(days=1)

    @property
    def end_date(self) -> pd.Timestamp:
        return self.last_date + pd.Timedelta(days=self.horizon)

    def validate(self, requests: pd.DataFrame) -> None:
        """Raise a ValueError if a request cannot be forecast."""
        dates = requests["date"]
        if dates.lt(self.first_date).any() or dates.gt(self.end_date).any():
            raise ValueError(
                f"Dates must be between {self.first_date.date()} "
                f"and {self.end_date.date()}."
            )

        for column in SERIES_KEYS:
            known = set(self.metadata["categories"][column])
            unknown = set(requests[column].astype(str)) - known
            if unknown:
                raise ValueError(f"Unknown {column}: {', '.join(sorted(unknown))}")

    def predict(self, requests: pd.DataFrame) -> np.ndarray:
        """Forecast sales for rows with ``date``, ``store_nbr``, ``family`` and
        ``onpromotion``, in the same order as ``requests``."""
        requests = requests.assign(date=pd.to_datetime(requests["date"]))
        self.validate(requests)

        rows = pd.concat(
            [self.tables["history"], requests.assign(sales=np.nan)],
            ignore_index=True,
        )
        features = build_features(
            rows, self.tables["stores"], self.tables["holidays"], self.tables["oil"]
        )
        keys = ["date", *SERIES_KEYS]
        wanted = requests[keys].astype({"store_nbr": str, "family": str})
        selected = wanted.merge(
            features.astype({"store_nbr": str, "family": str}), on=keys, how="left"
        )

        inputs = with_categories(selected, self.metadata["categories"])
        log_predictions = self.booster.predict(inputs)
        return finalize(log_predictions, selected, self.inactive)
