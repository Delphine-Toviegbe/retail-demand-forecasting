import numpy as np
import pandas as pd
import pytest

from demand_forecasting.features.build import (
    build_features,
)
from demand_forecasting.models import baselines
from demand_forecasting.models.forecaster import Forecaster, inactive_series
from demand_forecasting.models.metrics import rmsle, wape
from demand_forecasting.models.train import training_mask
from tests.conftest import LAST_DATE, NO_HOLIDAYS, OIL, STORES


def requests_for(dates, store=1, family="DAIRY"):
    return pd.DataFrame(
        {"date": dates, "store_nbr": store, "family": family, "onpromotion": 0}
    )


def test_metrics():
    assert rmsle([0, 1], [0, 1]) == 0
    assert rmsle([0], [np.e - 1]) == pytest.approx(1)
    assert wape([10, 10], [5, 15]) == pytest.approx(0.5)


def test_same_weekday_baseline(history):
    row = requests_for([LAST_DATE + pd.Timedelta(days=7)])
    expected = history[
        (history["store_nbr"] == 1)
        & (history["family"] == "DAIRY")
        & (history["date"] > LAST_DATE - pd.Timedelta(weeks=4))
        & (history["date"].dt.day_of_week == LAST_DATE.day_of_week)
    ]["sales"].mean()

    assert baselines.same_weekday(history, row)[0] == pytest.approx(expected)


def test_training_mask_drops_closed_days_and_excluded_periods(history):
    closed_day = pd.Timestamp("2017-03-01")
    history.loc[
        (history["date"] == closed_day) & (history["store_nbr"] == 1), "sales"
    ] = 0
    features = build_features(history, STORES, NO_HOLIDAYS, OIL)

    mask = training_mask(
        features,
        "2017-01-01",
        LAST_DATE,
        [{"start": "2017-03-10", "end": "2017-03-12"}],
    )
    kept = features[mask]

    assert not ((kept["date"] == closed_day) & (kept["store_nbr"] == "1")).any()
    assert not kept["date"].between("2017-03-10", "2017-03-12").any()
    assert (kept["family"] != "BOOKS").all()


def test_inactive_series(history):
    inactive = inactive_series(history, days=28)

    assert set(inactive) == {(1, "BOOKS"), (2, "BOOKS")}


def test_forecaster_round_trip(forecaster, tmp_path):
    dates = pd.date_range(LAST_DATE + pd.Timedelta(days=1), periods=16)
    requests = pd.concat([requests_for(dates), requests_for(dates, 2, "BOOKS")])

    predictions = forecaster.predict(requests)
    forecaster.save(tmp_path)
    reloaded = Forecaster.load(tmp_path).predict(requests)

    assert len(predictions) == 32
    assert (predictions[:16] > 0).all()
    assert (predictions[16:] == 0).all()
    np.testing.assert_allclose(predictions, reloaded)


@pytest.mark.parametrize(
    "requests",
    [
        requests_for([LAST_DATE]),
        requests_for([LAST_DATE + pd.Timedelta(days=17)]),
        requests_for([LAST_DATE + pd.Timedelta(days=1)], store=99),
        requests_for([LAST_DATE + pd.Timedelta(days=1)], family="UNKNOWN"),
    ],
)
def test_forecaster_rejects_invalid_requests(forecaster, requests):
    with pytest.raises(ValueError):
        forecaster.predict(requests)
