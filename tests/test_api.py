import pandas as pd
import pytest
from fastapi.testclient import TestClient

from demand_forecasting.api import main
from tests.conftest import LAST_DATE


@pytest.fixture
def client(forecaster, tmp_path, monkeypatch):
    forecaster.save(tmp_path)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(main.app) as client:
        yield client


def item(days_ahead=1, store_nbr=1, family="DAIRY"):
    date = LAST_DATE + pd.Timedelta(days=days_ahead)
    return {"date": str(date.date()), "store_nbr": store_nbr, "family": family}


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["forecast_from"] == "2017-04-11"


def test_predict(client):
    response = client.post(
        "/predict", json={"items": [item(1), item(2, family="BOOKS")]}
    )

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["family"] for p in predictions] == ["DAIRY", "BOOKS"]
    assert predictions[0]["sales"] > 0
    assert predictions[1]["sales"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"items": []},
        {"items": [item(30)]},
        {"items": [item(store_nbr=99)]},
        {"items": [{**item(), "onpromotion": -1}]},
    ],
)
def test_invalid_requests_return_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 503
