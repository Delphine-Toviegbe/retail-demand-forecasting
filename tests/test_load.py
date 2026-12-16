import pandas as pd
import pytest
import yaml

from demand_forecasting.data.load import load_raw_table


@pytest.fixture
def config_path(tmp_path):
    """Create a config that points to a temporary folder."""
    path = tmp_path / "data.yaml"
    config = {"paths": {"raw_data": str(tmp_path)}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_train_has_expected_types(tmp_path, config_path):
    (tmp_path / "train.csv").write_text(
        "id,date,store_nbr,family,sales,onpromotion\n0,2013-01-01,1,AUTOMOTIVE,2.5,0\n",
        encoding="utf-8",
    )

    train = load_raw_table("train", config_path)

    assert pd.api.types.is_datetime64_any_dtype(train["date"])
    assert isinstance(train["store_nbr"].dtype, pd.CategoricalDtype)
    assert isinstance(train["family"].dtype, pd.CategoricalDtype)
    assert train.loc[0, "sales"] == 2.5


def test_unknown_table_raises(config_path):
    with pytest.raises(ValueError, match="Unknown table"):
        load_raw_table("unknown", config_path)


def test_missing_file_suggests_download(config_path):
    with pytest.raises(FileNotFoundError, match="download-data"):
        load_raw_table("train", config_path)
