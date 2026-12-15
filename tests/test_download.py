import sys
from types import SimpleNamespace

import pytest

from demand_forecasting.data import download

CONFIG = {
    "competition": {"name": "fake-competition"},
    "paths": {"raw_data": "data/raw"},
    "expected_files": ["train.csv", "test.csv"],
}


class UnauthenticatedApi:
    """Mimic KaggleApi when no credentials are configured."""

    def authenticate(self) -> None:
        raise SystemExit(1)


@pytest.fixture
def raw_data_path(tmp_path, monkeypatch):
    """Isolate tests from the real data folder and from Kaggle."""
    monkeypatch.setattr(download, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(download, "load_config", lambda: CONFIG)
    monkeypatch.setitem(
        sys.modules,
        "kaggle.api.kaggle_api_extended",
        SimpleNamespace(KaggleApi=UnauthenticatedApi),
    )
    monkeypatch.setitem(sys.modules, "kaggle.api", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace())

    path = tmp_path / "data" / "raw"
    path.mkdir(parents=True)
    return path


def test_config_contains_expected_keys():
    config = download.load_config()

    assert config["competition"]["name"]
    assert config["paths"]["raw_data"]
    assert "train.csv" in config["expected_files"]


def test_download_is_skipped_when_files_exist(raw_data_path):
    for filename in CONFIG["expected_files"]:
        (raw_data_path / filename).touch()

    # Would raise if Kaggle were called.
    download.download_data()


def test_force_calls_kaggle_even_when_files_exist(raw_data_path):
    for filename in CONFIG["expected_files"]:
        (raw_data_path / filename).touch()

    with pytest.raises(RuntimeError):
        download.download_data(force=True)


def test_missing_credentials_raise_helpful_error(raw_data_path):
    with pytest.raises(RuntimeError, match="Check your Kaggle API token"):
        download.download_data()
