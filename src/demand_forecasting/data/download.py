import argparse
import logging
import zipfile
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"


def load_config() -> dict:
    """Load the data configuration from the YAML file."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def download_data(force: bool = False) -> None:
    """Download and extract the Kaggle competition data."""
    config = load_config()

    competition = config["competition"]["name"]
    raw_data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    expected_files = config["expected_files"]

    raw_data_path.mkdir(parents=True, exist_ok=True)

    existing_files = [
        filename for filename in expected_files if (raw_data_path / filename).is_file()
    ]

    if len(existing_files) == len(expected_files) and not force:
        logger.info("All expected files already exist. Skipping download.")
        return

    if existing_files and not force:
        missing_files = sorted(set(expected_files) - set(existing_files))
        logger.warning(
            "Incomplete dataset. Missing files: %s. "
            "Use --force to download the dataset again.",
            ", ".join(missing_files),
        )
        return

    logger.info("Starting download of competition: %s", competition)

    try:
        # Import inside the function to avoid authentication at module import.
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        zip_path = raw_data_path / f"{competition}.zip"

        api.competition_download_files(
            competition,
            path=str(raw_data_path),
            force=True,
            quiet=False,
        )

        if not zip_path.is_file():
            raise FileNotFoundError(f"Downloaded archive not found: {zip_path}")

        with zipfile.ZipFile(zip_path, "r") as archive:
            corrupted_file = archive.testzip()

            if corrupted_file is not None:
                raise zipfile.BadZipFile(f"Corrupted file in archive: {corrupted_file}")

            archive_files = set(archive.namelist())
            missing_in_archive = sorted(set(expected_files) - archive_files)

            if missing_in_archive:
                raise FileNotFoundError(
                    "Archive is missing expected files: "
                    + ", ".join(missing_in_archive)
                )

            archive.extractall(raw_data_path)

        missing_files = [
            filename
            for filename in expected_files
            if not (raw_data_path / filename).is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Extracted files are missing: " + ", ".join(missing_files)
            )

        zip_path.unlink()

        logger.info("All expected files were downloaded successfully.")

    # Kaggle calls exit(1) when credentials are missing, hence SystemExit.
    except (Exception, SystemExit) as error:
        raise RuntimeError(
            f"Data download failed: {error}. "
            "Check your Kaggle API token, competition rules acceptance "
            "and internet connection."
        ) from error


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

    args = parser.parse_args()

    try:
        download_data(force=args.force)
    except RuntimeError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
