# Retail demand forecasting

End-to-end forecasting of daily sales for 54 grocery stores and 33 product families in Ecuador (1,782 time series), from exploration to a containerised API.

**Stack:** pandas, LightGBM, XGBoost, MLflow, FastAPI, Docker, GitHub Actions, uv.

## Results

Validation on the last 16 days of data (31 July to 15 August 2017), the forecast horizon, for all 1,782 series:

| Model | RMSLE | RMSLE (fresh food) | WAPE | WAPE (fresh food) |
|---|---|---|---|---|
| Mean of the last 14 days | 0.519 | 0.324 | 20.8 % | 19.2 % |
| Same weekday, last 4 weeks | 0.531 | 0.289 | 17.6 % | 12.7 % |
| XGBoost | 0.409 | 0.259 | 14.0 % | 11.4 % |
| **LightGBM (deployed)** | **0.406** | **0.258** | **14.2 %** | **11.3 %** |

LightGBM reduces the RMSLE by 22 % compared with the best baseline. XGBoost performs the same; LightGBM is deployed because it trains twice as fast and makes a lighter image.

RMSLE is the competition metric. WAPE is the total absolute error divided by the total volume sold, which is easier to read for a business audience. Early stopping uses the validation period, so these scores are slightly optimistic.

## Key findings from the analysis

The [exploratory notebook](notebooks/01-dt-eda.ipynb) drives the modelling choices:

- **Most zeros are not zero demand.** 31 % of the rows are zeros, but only one in five is an ordinary day without sales. The others come from stores not yet open, products not yet launched, and recording gaps before mid-2015.
- **Calendar effects are strong.** Sundays are 29 % above average and the week before Christmas 40 %. Sales peak in the first three days of the month, after the end-of-month payday.
- **Promotions must be read carefully.** The naive uplift for groceries is ×7.8, but only ×1.8 when each series is compared with itself.
- **Two traps were avoided.** Store transactions are unknown on the days to forecast (data leakage), and the −0.79 correlation with the oil price disappears once the trend is removed.

## How it works

- **Features** ([features/build.py](src/demand_forecasting/features/build.py)): calendar, paydays, national, regional and local holidays with their transfers, promotions, store attributes, lagged sales and rolling means. Every history feature is shifted by at least 16 days, so the model never uses a value unknown at forecast time. A test checks this.
- **Training** ([models/train.py](src/demand_forecasting/models/train.py)): from August 2015, without the 2016 earthquake period and the days when a store was closed. Models learn log sales. Series without sales in the last 28 days are forecast at zero.
- **Serving** ([api/main.py](src/demand_forecasting/api/main.py)): the model is saved with the last 120 days of history. The API rebuilds the features with the same code as training. A test checks that a reloaded model gives the same forecasts.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run download-data      # see "Getting the data" below
uv run train-model        # about 5 minutes; saves the model in artifacts/
uv run uvicorn demand_forecasting.api.main:app
```

Then open http://localhost:8000/docs, or send a request:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"items": [{"date": "2017-08-16", "store_nbr": 44, "family": "PRODUCE", "onpromotion": 10}]}'
```

The API forecasts the 16 days after the last date of the training data.

### Experiment tracking

Each training run logs its parameters, scores and model to MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Docker

The image contains the API only. The model is mounted at run time, so it can change without rebuilding the image.

```bash
docker build -t demand-forecasting .
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" demand-forecasting
```

### Exploration notebook

```bash
uv sync --group eda
```

Then open `notebooks/01-dt-eda.ipynb` with the `.venv` kernel.

## Project structure

```text
configs/            data and training settings
notebooks/          exploratory analysis
src/demand_forecasting/
    data/           download and loading of the raw files
    features/       feature pipeline
    models/         baselines, training, metrics and forecaster
    api/            FastAPI application
tests/              unit tests, run in CI
```

## Engineering practices

- One branch and one pull request per topic, with small commits.
- Lint and format with Ruff, run by pre-commit and in CI.
- GitHub Actions runs the tests, builds the Docker image and checks that the API starts.
- Settings live in YAML files, not in the code.

## Limits and next steps

- Replace the single validation period with several rolling ones.
- Use the forecasts to simulate fresh food orders and estimate waste.
- Monitor forecast errors in production and retrain on a schedule.

## Getting the data

The data comes from the Kaggle competition
[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

### Prerequisites

1. Install [uv](https://docs.astral.sh/uv/).
2. Create a [Kaggle](https://www.kaggle.com) account and generate an API token from
   your account settings. Save it in `~/.kaggle/access_token`, or set it in the
   `KAGGLE_API_TOKEN` environment variable. Never commit it.
3. Join the competition on its Kaggle page to accept the rules.

### Download

```bash
uv run download-data
```

The files are extracted to `data/raw/`, which is not tracked by Git. If they are
already there, the download is skipped. To download them again:

```bash
uv run download-data --force
```
