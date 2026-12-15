import sys
import zipfile
from types import SimpleNamespace

import pytest
import yaml

from demand_forecasting.data import download

COMPETITION = "fake-competition"
EXPECTED_FILES = ["train.csv", "test.csv"]


@pytest.fixture
def raw_data_path(tmp_path):
    path = tmp_path / "raw"
    path.mkdir()
    return path


@pytest.fixture
def config_path(tmp_path, raw_data_path):
    """Create a small config that points to a temporary folder."""
    config = {
        "competition": {"name": COMPETITION},
        "paths": {"raw_data": str(raw_data_path)},
        "expected_files": EXPECTED_FILES,
    }
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def fake_kaggle(monkeypatch):
    """Replace Kaggle with a fake that has no credentials by default."""

    class FakeApi:
        archive_files: list[str] | None = None
        archive_bytes: bytes | None = None

        def authenticate(self) -> None:
            if self.archive_files is None and self.archive_bytes is None:
                raise SystemExit(1)

        def competition_download_files(self, competition, path, **kwargs) -> None:
            zip_path = f"{path}/{competition}.zip"

            if self.archive_bytes is not None:
                with open(zip_path, "wb") as file:
                    file.write(self.archive_bytes)
                return

            with zipfile.ZipFile(zip_path, "w") as archive:
                for filename in self.archive_files:
                    archive.writestr(filename, "new")

    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "kaggle.api.kaggle_api_extended",
        SimpleNamespace(KaggleApi=FakeApi),
    )
    return FakeApi


def create_files(folder, filenames):
    for filename in filenames:
        (folder / filename).write_text("old", encoding="utf-8")


def test_default_config_contains_expected_keys():
    config = download.load_config()

    assert config["competition"]["name"]
    assert config["paths"]["raw_data"]
    assert "train.csv" in config["expected_files"]


def test_only_expected_files_are_extracted(config_path, raw_data_path, fake_kaggle):
    fake_kaggle.archive_files = [*EXPECTED_FILES, "extra.csv"]

    download.download_data(config_path=config_path)

    extracted = sorted(path.name for path in raw_data_path.iterdir())
    assert extracted == sorted(EXPECTED_FILES)


def test_download_is_skipped_when_files_exist(config_path, raw_data_path):
    create_files(raw_data_path, EXPECTED_FILES)

    # Would raise if Kaggle were called.
    download.download_data(config_path=config_path)


def test_force_replaces_existing_files(config_path, raw_data_path, fake_kaggle):
    create_files(raw_data_path, EXPECTED_FILES)
    fake_kaggle.archive_files = EXPECTED_FILES

    download.download_data(force=True, config_path=config_path)

    assert (raw_data_path / "train.csv").read_text(encoding="utf-8") == "new"


def test_incomplete_dataset_raises(config_path, raw_data_path):
    create_files(raw_data_path, ["train.csv"])

    with pytest.raises(FileNotFoundError, match="test.csv.*--force"):
        download.download_data(config_path=config_path)


def test_missing_credentials_raise_helpful_error(config_path):
    with pytest.raises(RuntimeError, match="Check your Kaggle API token"):
        download.download_data(config_path=config_path)


def test_incomplete_archive_does_not_blame_the_token(config_path, fake_kaggle):
    fake_kaggle.archive_files = ["train.csv"]

    with pytest.raises(FileNotFoundError, match="Archive is missing") as error:
        download.download_data(config_path=config_path)

    assert "token" not in str(error.value)


def test_command_exits_with_code_1_on_bad_archive(
    config_path, fake_kaggle, monkeypatch
):
    fake_kaggle.archive_bytes = b"not a zip"
    monkeypatch.setattr(sys, "argv", ["download-data", "--config", str(config_path)])

    with pytest.raises(SystemExit) as error:
        download.main()

    assert error.value.code == 1
