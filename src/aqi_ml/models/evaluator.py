"""Comprehensive model evaluation, permutation attribution, and trend analytics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from aqi_ml.config import PipelineConfig
from aqi_ml.data.aqi_standard import RISK_TIER_ORDER, classify_aqi_series
from aqi_ml.features.preprocessing import RAW_MODEL_FEATURES
from aqi_ml.logging_utils import get_logger


logger = get_logger(__name__)

FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "pm25_ugm3": "PM2.5 (ug/m3)",
    "pm10_ugm3": "PM10 (ug/m3)",
    "no2_ppb": "NO2 (ppb)",
    "so2_ppb": "SO2 (ppb)",
    "co_ppm": "CO (ppm)",
    "o3_ppb": "O3 (ppb)",
    "temperature_c": "Temperature (C)",
    "humidity_pct": "Relative Humidity (%)",
    "wind_speed_ms": "Wind Speed (m/s)",
    "pressure_hpa": "Pressure (hPa)",
    "precipitation_mm": "Precipitation (mm)",
    "station_id": "Station ID",
    "zone_type": "Urban Zone Type",
    "date": "Calendar Date",
}


def evaluate_champion_and_patterns(
    full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pipeline: Pipeline,
    model_name: str,
    benchmark_results: list[dict[str, Any]],
    validation_summary: dict[str, Any],
    config: PipelineConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute held-out test metrics, risk-tier accuracy, permutation importance, and domain trends."""
    feature_cols = list(RAW_MODEL_FEATURES)
    target_col = config.training.target_column

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=float)
    y_pred = np.clip(pipeline.predict(X_test), 0.0, 500.0)
    residuals = y_test - y_pred

    # Regression metrics
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    med_ae = float(median_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    valid_mape_mask = y_test >= 10.0
    mape_pct = float(
        np.mean(np.abs((y_test[valid_mape_mask] - y_pred[valid_mape_mask]) / y_test[valid_mape_mask]))
        * 100.0
    )

    # Risk-tier classification metrics derived from predicted AQI
    actual_tiers = classify_aqi_series(y_test)
    pred_tiers = classify_aqi_series(y_pred)
    tier_to_idx = {name: idx for idx, name in enumerate(RISK_TIER_ORDER)}
    actual_idx = np.array([tier_to_idx.get(t, 0) for t in actual_tiers])
    pred_idx = np.array([tier_to_idx.get(t, 0) for t in pred_tiers])

    active_labels = [
        tier for tier in RISK_TIER_ORDER if (tier in actual_tiers) or (tier in pred_tiers)
    ]
    tier_accuracy = float(accuracy_score(actual_tiers, pred_tiers))
    tier_macro_f1 = float(f1_score(actual_tiers, pred_tiers, average="macro", zero_division=0))
    tier_weighted_f1 = float(f1_score(actual_tiers, pred_tiers, average="weighted", zero_division=0))
    within_one_tier = float(np.mean(np.abs(actual_idx - pred_idx) <= 1))
    cm = confusion_matrix(actual_tiers, pred_tiers, labels=active_labels).tolist()

    # Model-agnostic permutation importance on raw input columns using held-out test set
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=config.evaluation.permutation_repeats,
        random_state=config.random_state,
        n_jobs=-1,
    )
    importance_records = []
    for idx, col in enumerate(feature_cols):
        importance_records.append(
            {
                "feature": col,
                "label": FEATURE_DISPLAY_LABELS.get(col, col),
                "rmse_increase_mean": round(float(perm.importances_mean[idx]), 4),
                "rmse_increase_std": round(float(perm.importances_std[idx]), 4),
            }
        )
    importance_records.sort(key=lambda r: r["rmse_increase_mean"], reverse=True)

    # Historical pollution & health-risk trend analysis across the full validated dataset
    ordered = full_df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered["year_month"] = ordered["date"].dt.to_period("M").astype(str)
    ordered["month"] = ordered["date"].dt.month
    ordered["is_weekend"] = ordered["date"].dt.day_of_week >= 5

    exceedance_thr = config.evaluation.exceedance_threshold
    ordered["is_exceedance"] = ordered["aqi"] > exceedance_thr

    station_summary = (
        ordered.groupby(["station_id", "station_name", "zone_type"], as_index=False)
        .agg(
            mean_aqi=("aqi", "mean"),
            median_aqi=("aqi", "median"),
            p95_aqi=("aqi", lambda s: float(np.percentile(s, 95))),
            exceedance_pct=("is_exceedance", lambda s: float(s.mean() * 100.0)),
            mean_pm25=("pm25_ugm3", "mean"),
            mean_pm10=("pm10_ugm3", "mean"),
            mean_no2=("no2_ppb", "mean"),
            mean_o3=("o3_ppb", "mean"),
        )
        .sort_values("mean_aqi", ascending=False)
    )
    for col in ["mean_aqi", "median_aqi", "p95_aqi", "exceedance_pct", "mean_pm25", "mean_pm10", "mean_no2", "mean_o3"]:
        station_summary[col] = station_summary[col].round(2)

    # Dominant pollutant share overall and during exceedance events (AQI > 100)
    exceedance_df = ordered.loc[ordered["is_exceedance"]]
    dominant_all = (
        ordered["dominant_pollutant"].value_counts(normalize=True).mul(100.0).round(2).to_dict()
        if "dominant_pollutant" in ordered.columns
        else {}
    )
    dominant_exceedance = (
        exceedance_df["dominant_pollutant"].value_counts(normalize=True).mul(100.0).round(2).to_dict()
        if ("dominant_pollutant" in ordered.columns and not exceedance_df.empty)
        else {}
    )

    risk_distribution = (
        ordered["aqi_category"].value_counts().reindex(RISK_TIER_ORDER, fill_value=0).to_dict()
        if "aqi_category" in ordered.columns
        else {}
    )

    # Meteorological correlations with AQI
    corr_cols = [
        "aqi",
        "pm25_ugm3",
        "pm10_ugm3",
        "no2_ppb",
        "so2_ppb",
        "co_ppm",
        "o3_ppb",
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "pressure_hpa",
        "precipitation_mm",
    ]
    corr_with_aqi = (
        ordered[corr_cols].corr(numeric_only=True)["aqi"].drop("aqi").round(3).to_dict()
    )

    weekday_mean_aqi = round(float(ordered.loc[~ordered["is_weekend"], "aqi"].mean()), 2)
    weekend_mean_aqi = round(float(ordered.loc[ordered["is_weekend"], "aqi"].mean()), 2)
    winter_mean_aqi = round(float(ordered.loc[ordered["month"].isin([12, 1, 2]), "aqi"].mean()), 2)
    summer_mean_aqi = round(float(ordered.loc[ordered["month"].isin([6, 7, 8]), "aqi"].mean()), 2)

    predictions_df = test_df.copy()
    predictions_df["predicted_aqi"] = np.round(y_pred, 2)
    predictions_df["residual"] = np.round(residuals, 2)
    predictions_df["actual_category"] = actual_tiers
    predictions_df["predicted_category"] = pred_tiers

    summary_payload: dict[str, Any] = {
        "champion_model": model_name,
        "validation_summary": validation_summary,
        "benchmark_results": benchmark_results,
        "test_regression_metrics": {
            "rmse": round(rmse, 3),
            "mae": round(mae, 3),
            "median_ae": round(med_ae, 3),
            "r2": round(r2, 4),
            "mape_pct": round(mape_pct, 2),
        },
        "test_risk_tier_metrics": {
            "accuracy": round(tier_accuracy, 4),
            "macro_f1": round(tier_macro_f1, 4),
            "weighted_f1": round(tier_weighted_f1, 4),
            "within_one_tier_rate": round(within_one_tier, 4),
            "active_labels": active_labels,
            "confusion_matrix": cm,
        },
        "permutation_importance": importance_records,
        "station_summary": station_summary.to_dict(orient="records"),
        "risk_distribution_counts": {k: int(v) for k, v in risk_distribution.items()},
        "dominant_pollutant_all_pct": dominant_all,
        "dominant_pollutant_exceedance_pct": dominant_exceedance,
        "exceedance_rate_overall_pct": round(float(ordered["is_exceedance"].mean() * 100.0), 2),
        "aqi_correlations": corr_with_aqi,
        "temporal_insights": {
            "weekday_mean_aqi": weekday_mean_aqi,
            "weekend_mean_aqi": weekend_mean_aqi,
            "winter_mean_aqi": winter_mean_aqi,
            "summer_mean_aqi": summer_mean_aqi,
        },
    }

    config.artifacts.evaluation_summary_path.parent.mkdir(parents=True, exist_ok=True)
    with config.artifacts.evaluation_summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    logger.info(
        "Test Evaluation | Model=%s | RMSE=%.3f | MAE=%.3f | R2=%.4f | Risk Tier Acc=%.2f%%",
        model_name,
        rmse,
        mae,
        r2,
        tier_accuracy * 100.0,
    )
    return summary_payload, predictions_df
