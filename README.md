# retail-demand-forecasting
End-to-end demand forecasting for grocery retail: LightGBM/XGBoost, MLflow, FastAPI, Docker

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
