from pathlib import Path

import pandas as pd

from demand_forecasting.data.download import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
)

# Options passed to pandas.read_csv for each raw table.
READ_OPTIONS: dict[str, dict] = {
    "train": {
        "parse_dates": ["date"],
        "dtype": {
            "store_nbr": "category",
            "family": "category",
            "onpromotion": "int32",
        },
    },
    "test": {
        "parse_dates": ["date"],
        "dtype": {
            "store_nbr": "category",
            "family": "category",
            "onpromotion": "int32",
        },
    },
    "stores": {
        "dtype": {
            "store_nbr": "category",
            "city": "category",
            "state": "category",
            "type": "category",
            "cluster": "category",
        },
    },
    "oil": {"parse_dates": ["date"]},
    "holidays_events": {
        "parse_dates": ["date"],
        "dtype": {"type": "category", "locale": "category"},
    },
    "transactions": {
        "parse_dates": ["date"],
        "dtype": {"store_nbr": "category"},
    },
}


def load_raw_table(name: str, config_path: Path = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Load a raw table with parsed dates and explicit column types."""
    if name not in READ_OPTIONS:
        raise ValueError(
            f"Unknown table: {name}. Available tables: {', '.join(READ_OPTIONS)}"
        )

    config = load_config(config_path)
    file_path = PROJECT_ROOT / config["paths"]["raw_data"] / f"{name}.csv"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Raw file not found: {file_path}. Run 'uv run download-data' first."
        )

    return pd.read_csv(file_path, **READ_OPTIONS[name])
