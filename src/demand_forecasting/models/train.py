"""Train, compare and save the demand forecasting models.

Run with: uv run --group train train-model
"""

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from demand_forecasting.data.download import PROJECT_ROOT
from demand_forecasting.data.load import load_raw_table
from demand_forecasting.features.build import (
    CATEGORICAL_FEATURES,
    FEATURES,
    SERIES_KEYS,
    build_features,
)
from demand_forecasting.models import baselines
from demand_forecasting.models.forecaster import (
    Forecaster,
    finalize,
    inactive_series,
)
from demand_forecasting.models.metrics import rmsle, wape

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"
HISTORY_COLUMNS = ["date", *SERIES_KEYS, "sales", "onpromotion"]


def load_train_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    with Path(config_path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def training_mask(
    features: pd.DataFrame,
    start: str,
    end: pd.Timestamp,
    excluded_periods: list[dict],
) -> pd.Series:
    """Select the rows a model can learn from.

    Rows are kept between ``start`` and ``end`` when sales are known, the store
    is open, the series has started, and the date is outside excluded periods.
    """
    dates = features["date"]
    has_sales = features["sales"] > 0
    store_day_sales = features.groupby(["store_nbr", "date"], observed=True)[
        "sales"
    ].transform("sum")
    first_sale = (
        dates.where(has_sales)
        .groupby([features[key] for key in SERIES_KEYS], observed=True)
        .transform("min")
    )

    mask = (
        dates.between(pd.Timestamp(start), end)
        & features["sales"].notna()
        & (store_day_sales > 0)
        & (dates >= first_sale)
    )
    for period in excluded_periods:
        mask &= ~dates.between(period["start"], period["end"])
    return mask


def evaluate(rows: pd.DataFrame, predictions, fresh_families: list[str]) -> dict:
    """Compute the metrics on every series and on the fresh families."""
    fresh = rows["family"].isin(fresh_families).to_numpy()
    actual = rows["sales"].to_numpy()
    return {
        "rmsle": rmsle(actual, predictions),
        "rmsle_fresh": rmsle(actual[fresh], predictions[fresh]),
        "wape": wape(actual, predictions),
        "wape_fresh": wape(actual[fresh], predictions[fresh]),
    }


def setup_mlflow(config: dict) -> None:
    database = (PROJECT_ROOT / config["database"]).as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database}")
    if mlflow.get_experiment_by_name(config["experiment"]) is None:
        mlflow.create_experiment(
            config["experiment"],
            artifact_location=(PROJECT_ROOT / config["artifacts"]).as_uri(),
        )
    mlflow.set_experiment(config["experiment"])


def fit_lightgbm(train, valid, settings: dict, num_boost_round=None):
    """Fit LightGBM on log sales, with early stopping when ``valid`` is given."""
    dataset = lgb.Dataset(
        train[FEATURES],
        np.log1p(train["sales"]),
        categorical_feature=CATEGORICAL_FEATURES,
    )
    kwargs = {"num_boost_round": num_boost_round or settings["num_boost_round"]}
    if valid is not None:
        kwargs["valid_sets"] = [
            lgb.Dataset(valid[FEATURES], np.log1p(valid["sales"]), reference=dataset)
        ]
        kwargs["callbacks"] = [
            lgb.early_stopping(settings["early_stopping_rounds"], verbose=False),
            lgb.log_evaluation(200),
        ]
    return lgb.train(settings["params"], dataset, **kwargs)


def fit_xgboost(train, valid, settings: dict):
    """Fit XGBoost on log sales with early stopping."""
    dtrain = xgb.DMatrix(
        train[FEATURES], np.log1p(train["sales"]), enable_categorical=True
    )
    dvalid = xgb.DMatrix(
        valid[FEATURES], np.log1p(valid["sales"]), enable_categorical=True
    )
    booster = xgb.train(
        settings["params"],
        dtrain,
        num_boost_round=settings["num_boost_round"],
        evals=[(dvalid, "valid")],
        early_stopping_rounds=settings["early_stopping_rounds"],
        verbose_eval=200,
    )
    log_predictions = booster.predict(
        dvalid, iteration_range=(0, booster.best_iteration + 1)
    )
    return booster, log_predictions


def log_run(name: str, metrics: dict, params: dict | None = None) -> None:
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params or {})
        mlflow.log_metrics(metrics)
    logger.info(
        "%s: %s", name, {key: round(value, 4) for key, value in metrics.items()}
    )


def run(config: dict) -> pd.DataFrame:
    """Compare the models on the last ``horizon`` days, then train and save the
    final model on all the data. Return the validation scores."""
    train_table = load_raw_table("train")
    test_table = load_raw_table("test")
    stores = load_raw_table("stores")
    holidays = load_raw_table("holidays_events")
    oil = load_raw_table("oil")

    horizon = pd.Timedelta(days=config["horizon"])
    last_date = train_table["date"].max()
    cutoff = last_date - horizon
    history_start = pd.Timestamp(config["train_start"]) - pd.Timedelta(days=90)

    logger.info("Building features.")
    rows = pd.concat(
        [train_table[train_table["date"] >= history_start], test_table],
        ignore_index=True,
    )
    features = build_features(rows, stores, holidays, oil)

    valid = features[features["date"].between(cutoff, last_date, inclusive="right")]
    fit_rows = features[
        training_mask(
            features, config["train_start"], cutoff, config["excluded_periods"]
        )
    ]
    known = features[features["date"] <= cutoff]
    inactive = inactive_series(known, config["inactive_after_days"])
    fresh = config["fresh_families"]
    logger.info("Training rows: %s, validation rows: %s", len(fit_rows), len(valid))

    setup_mlflow(config["mlflow"])
    scores = {}

    for name, baseline in [
        ("baseline_mean_14_days", baselines.mean_last_days),
        ("baseline_same_weekday", baselines.same_weekday),
    ]:
        scores[name] = evaluate(valid, baseline(known, valid), fresh)
        log_run(name, scores[name])

    logger.info("Training LightGBM.")
    booster = fit_lightgbm(fit_rows, valid, config["lightgbm"])
    lgb_predictions = finalize(booster.predict(valid[FEATURES]), valid, inactive)
    scores["lightgbm"] = evaluate(valid, lgb_predictions, fresh)
    best_iteration = booster.best_iteration
    log_run(
        "lightgbm",
        {**scores["lightgbm"], "best_iteration": best_iteration},
        config["lightgbm"]["params"],
    )

    logger.info("Training XGBoost.")
    _, xgb_log_predictions = fit_xgboost(fit_rows, valid, config["xgboost"])
    scores["xgboost"] = evaluate(
        valid, finalize(xgb_log_predictions, valid, inactive), fresh
    )
    log_run("xgboost", scores["xgboost"], config["xgboost"]["params"])

    logger.info("Training the final LightGBM model on all the data.")
    all_rows = features[
        training_mask(
            features, config["train_start"], last_date, config["excluded_periods"]
        )
    ]
    final_booster = fit_lightgbm(
        all_rows, None, config["lightgbm"], num_boost_round=best_iteration
    )

    history_start = last_date - pd.Timedelta(days=config["history_days"])
    history = features.loc[
        features["date"].between(history_start, last_date, inclusive="right"),
        HISTORY_COLUMNS,
    ].astype({"store_nbr": int, "family": str})
    metadata = {
        "model": "lightgbm",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "last_date": str(last_date.date()),
        "horizon": config["horizon"],
        "inactive_days": config["inactive_after_days"],
        "num_boost_round": best_iteration,
        "features": FEATURES,
        "categories": {
            column: [str(value) for value in features[column].cat.categories]
            for column in CATEGORICAL_FEATURES
        },
        "validation": scores,
    }
    forecaster = Forecaster(
        final_booster,
        metadata,
        {
            "history": history,
            "stores": stores.astype({"store_nbr": int}),
            "holidays": holidays,
            "oil": oil[oil["date"] > last_date - pd.Timedelta(days=150)],
        },
    )
    output = PROJECT_ROOT / config["paths"]["artifacts"]
    forecaster.save(output)

    submission = test_table[["id"]].assign(sales=forecaster.predict(test_table))
    submission.to_csv(output / "submission.csv", index=False)

    importance = pd.Series(
        final_booster.feature_importance("gain"), index=FEATURES, name="gain"
    ).sort_values(ascending=False)
    importance.to_csv(output / "feature_importance.csv")

    with mlflow.start_run(run_name="lightgbm_final"):
        mlflow.log_params(
            {**config["lightgbm"]["params"], "num_boost_round": best_iteration}
        )
        mlflow.log_metrics(scores["lightgbm"])
        mlflow.log_artifacts(str(output), artifact_path="model")

    logger.info("Model saved to %s", output)
    return pd.DataFrame(scores).T


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train the forecasting models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML training configuration (default: %(default)s).",
    )
    args = parser.parse_args()

    scores = run(load_train_config(args.config))
    print(scores.round(4).to_string())


if __name__ == "__main__":
    main()
