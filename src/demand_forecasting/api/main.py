"""HTTP API serving the demand forecasts.

Run with: uv run uvicorn demand_forecasting.api.main:app
"""

import logging
import os
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from demand_forecasting.data.download import PROJECT_ROOT
from demand_forecasting.models.forecaster import Forecaster

logger = logging.getLogger(__name__)

MAX_ITEMS = 10_000


class ForecastItem(BaseModel):
    date: date
    store_nbr: int = Field(examples=[1])
    family: str = Field(examples=["PRODUCE"])
    onpromotion: int = Field(default=0, ge=0)


class ForecastRequest(BaseModel):
    items: list[ForecastItem] = Field(min_length=1, max_length=MAX_ITEMS)


class Forecast(ForecastItem):
    sales: float


class ForecastResponse(BaseModel):
    model_last_date: date
    predictions: list[Forecast]


def model_dir() -> Path:
    return Path(os.environ.get("MODEL_DIR", PROJECT_ROOT / "artifacts"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.forecaster = Forecaster.load(model_dir())
        logger.info("Model loaded from %s", model_dir())
    except FileNotFoundError:
        app.state.forecaster = None
        logger.warning("No model found in %s", model_dir())
    yield


app = FastAPI(
    title="Retail demand forecasting",
    description="Daily sales forecasts per store and product family.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_forecaster() -> Forecaster:
    forecaster = app.state.forecaster
    if forecaster is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return forecaster


@app.get("/health")
def health() -> dict:
    forecaster = get_forecaster()
    return {
        "status": "ok",
        "forecast_from": forecaster.first_date.date(),
        "forecast_to": forecaster.end_date.date(),
    }


@app.post("/predict")
def predict(request: ForecastRequest) -> ForecastResponse:
    forecaster = get_forecaster()
    items = pd.DataFrame([item.model_dump() for item in request.items])

    try:
        sales = forecaster.predict(items)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    predictions = [
        Forecast(**item.model_dump(), sales=round(float(value), 3))
        for item, value in zip(request.items, sales, strict=True)
    ]
    return ForecastResponse(
        model_last_date=forecaster.last_date.date(), predictions=predictions
    )
