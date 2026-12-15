import argparse
import logging
import zipfile
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the data configuration from a YAML file."""
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def find_missing_files(folder: Path, expected_files: list[str]) -> list[str]:
    """Return the expected files that are not in the folder."""
    return [name for name in expected_files if not (folder / name).is_file()]


def fetch_archive(competition: str, destination: Path) -> Path:
    """Download the competition archive from Kaggle and return its path."""
    try:
        # Import inside the function to avoid authentication at module import.
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.competition_download_files(
            competition,
            path=str(destination),
            force=True,
            quiet=False,
        )
    # Kaggle calls exit(1) when credentials are missing, hence SystemExit.
    except (Exception, SystemExit) as error:
        raise RuntimeError(
            f"Kaggle download failed: {error}. "
            "Check your Kaggle API token, competition rules acceptance "
            "and internet connection."
        ) from error

    zip_path = destination / f"{competition}.zip"

    if not zip_path.is_file():
        raise FileNotFoundError(f"Downloaded archive not found: {zip_path}")

    return zip_path


def extract_archive(zip_path: Path, expected_files: list[str]) -> None:
    """Check the archive, then extract the expected files next to it."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        corrupted_file = archive.testzip()

        if corrupted_file is not None:
            raise zipfile.BadZipFile(f"Corrupted file in archive: {corrupted_file}")

        missing_in_archive = sorted(set(expected_files) - set(archive.namelist()))

        if missing_in_archive:
            raise FileNotFoundError(
                "Archive is missing expected files: " + ", ".join(missing_in_archive)
            )

        for filename in expected_files:
            archive.extract(filename, zip_path.parent)


def download_data(force: bool = False, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Download and extract the Kaggle competition data."""
    config = load_config(config_path)

    competition = config["competition"]["name"]
    # An absolute path in the config takes precedence over PROJECT_ROOT.
    raw_data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    expected_files = config["expected_files"]

    raw_data_path.mkdir(parents=True, exist_ok=True)

    missing_files = find_missing_files(raw_data_path, expected_files)

    if not missing_files and not force:
        logger.info("All expected files already exist. Skipping download.")
        return

    if len(missing_files) < len(expected_files) and not force:
        raise FileNotFoundError(
            f"Incomplete dataset. Missing files: {', '.join(missing_files)}. "
            "Use --force to download the dataset again."
        )

    logger.info("Starting download of competition: %s", competition)

    zip_path = fetch_archive(competition, raw_data_path)
    extract_archive(zip_path, expected_files)

    missing_files = find_missing_files(raw_data_path, expected_files)

    if missing_files:
        raise FileNotFoundError(
            "Extracted files are missing: " + ", ".join(missing_files)
        )

    zip_path.unlink()

    logger.info("All expected files were downloaded successfully.")


def main() -> None:
    """Parse command-line arguments and start the download."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Download Store Sales competition data from Kaggle."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force the download even if data files already exist.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML data configuration (default: %(default)s).",
    )

    args = parser.parse_args()

    try:
        download_data(force=args.force, config_path=args.config)
    except (RuntimeError, OSError, zipfile.BadZipFile) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
