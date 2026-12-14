"""Multi-model training, time-series cross-validation, and model selection."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline

from aqi_ml.config import PipelineConfig
from aqi_ml.features.preprocessing import RAW_MODEL_FEATURES, build_preprocessor
from aqi_ml.logging_utils import get_logger


logger = get_logger(__name__)


@dataclass
class TrainingArtifacts:
    best_model_name: str
    best_pipeline: Pipeline
    benchmark_results: list[dict[str, Any]]
    best_params: dict[str, Any]
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def split_chronological(
    df: pd.DataFrame,
    cutoff_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by time to prevent temporal data leakage."""
    ordered = df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values(["date", "station_id"]).reset_index(drop=True)

    cutoff_ts = pd.Timestamp(cutoff_date)
    train_df = ordered.loc[ordered["date"] < cutoff_ts].reset_index(drop=True)
    test_df = ordered.loc[ordered["date"] >= cutoff_ts].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split at '{cutoff_date}' produced an empty partition "
            f"(train={len(train_df)}, test={len(test_df)})."
        )

    return train_df, test_df


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4)}


def train_and_select_model(
    df: pd.DataFrame,
    config: PipelineConfig,
) -> TrainingArtifacts:
    """Benchmark candidate estimators using TimeSeriesSplit CV and persist the winner."""
    train_df, test_df = split_chronological(df, config.data.train_cutoff_date)
    feature_cols = list(RAW_MODEL_FEATURES)
    target_col = config.training.target_column

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=float)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=float)

    tscv = TimeSeriesSplit(n_splits=config.training.cv_splits)

    base_candidates: dict[str, Any] = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=config.random_state,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            random_state=config.random_state,
        ),
    }

    benchmark_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict[str, Any]] = {}

    for model_name, estimator in base_candidates.items():
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=tscv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        test_preds = np.clip(pipe.predict(X_test), 0.0, 500.0)
        test_metrics = _regression_metrics(y_test, test_preds)
        elapsed = round(time.perf_counter() - t0, 2)

        row = {
            "model_name": model_name,
            "cv_rmse_mean": round(float(-cv_scores["test_rmse"].mean()), 3),
            "cv_rmse_std": round(float(cv_scores["test_rmse"].std()), 3),
            "cv_mae_mean": round(float(-cv_scores["test_mae"].mean()), 3),
            "cv_r2_mean": round(float(cv_scores["test_r2"].mean()), 4),
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
            "train_seconds": elapsed,
        }
        benchmark_results.append(row)
        fitted_pipelines[model_name] = pipe
        best_params_map[model_name] = estimator.get_params()
        logger.info(
            "Model=%s | CV RMSE=%.3f (+/- %.3f) | Test RMSE=%.3f | Test R2=%.4f",
            model_name,
            row["cv_rmse_mean"],
            row["cv_rmse_std"],
            row["test_rmse"],
            row["test_r2"],
        )

    # Tuned HistGradientBoostingRegressor via TimeSeriesSplit RandomizedSearchCV
    t0 = time.perf_counter()
    hgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    early_stopping=False,
                    random_state=config.random_state,
                ),
            ),
        ]
    )
    param_distributions = {
        "regressor__learning_rate": [0.03, 0.05, 0.07, 0.1],
        "regressor__max_iter": [200, 300, 400],
        "regressor__max_leaf_nodes": [23, 31, 45, 63],
        "regressor__min_samples_leaf": [15, 25, 40],
        "regressor__l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(
        estimator=hgb_pipe,
        param_distributions=param_distributions,
        n_iter=config.training.n_iter_search,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=config.random_state,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_hgb_pipe: Pipeline = search.best_estimator_

    # Compute full CV metrics for the tuned estimator to compare cleanly
    hgb_cv_scores = cross_validate(
        best_hgb_pipe,
        X_train,
        y_train,
        cv=tscv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )
    hgb_test_preds = np.clip(best_hgb_pipe.predict(X_test), 0.0, 500.0)
    hgb_test_metrics = _regression_metrics(y_test, hgb_test_preds)
    hgb_elapsed = round(time.perf_counter() - t0, 2)

    hgb_name = "HistGradientBoosting (Tuned)"
    hgb_row = {
        "model_name": hgb_name,
        "cv_rmse_mean": round(float(-hgb_cv_scores["test_rmse"].mean()), 3),
        "cv_rmse_std": round(float(hgb_cv_scores["test_rmse"].std()), 3),
        "cv_mae_mean": round(float(-hgb_cv_scores["test_mae"].mean()), 3),
        "cv_r2_mean": round(float(hgb_cv_scores["test_r2"].mean()), 4),
        "test_rmse": hgb_test_metrics["rmse"],
        "test_mae": hgb_test_metrics["mae"],
        "test_r2": hgb_test_metrics["r2"],
        "train_seconds": hgb_elapsed,
    }
    benchmark_results.append(hgb_row)
    fitted_pipelines[hgb_name] = best_hgb_pipe
    best_params_map[hgb_name] = {
        k.replace("regressor__", ""): v for k, v in search.best_params_.items()
    }
    logger.info(
        "Model=%s | CV RMSE=%.3f (+/- %.3f) | Test RMSE=%.3f | Test R2=%.4f",
        hgb_name,
        hgb_row["cv_rmse_mean"],
        hgb_row["cv_rmse_std"],
        hgb_row["test_rmse"],
        hgb_row["test_r2"],
    )

    # Select champion strictly by cross-validation RMSE (never peeking at test set)
    champion_row = min(benchmark_results, key=lambda r: r["cv_rmse_mean"])
    champion_name = champion_row["model_name"]
    champion_pipe = fitted_pipelines[champion_name]
    champion_params = best_params_map[champion_name]

    config.artifacts.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_pipe, config.artifacts.model_path)

    metadata = {
        "project_name": config.project_name,
        "version": config.version,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "champion_model": champion_name,
        "champion_params": {k: str(v) for k, v in champion_params.items()},
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_cutoff_date": config.data.train_cutoff_date,
        "raw_features": feature_cols,
        "target_column": target_col,
        "benchmark_results": benchmark_results,
    }
    config.artifacts.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with config.artifacts.metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Persisted champion model '%s' to %s", champion_name, config.artifacts.model_path)

    return TrainingArtifacts(
        best_model_name=champion_name,
        best_pipeline=champion_pipe,
        benchmark_results=benchmark_results,
        best_params=champion_params,
        train_df=train_df,
        test_df=test_df,
    )
