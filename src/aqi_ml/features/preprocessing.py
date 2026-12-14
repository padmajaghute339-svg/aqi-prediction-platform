"""Domain feature engineering and Scikit-learn preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


POLLUTANT_FEATURES: tuple[str, ...] = (
    "pm25_ugm3",
    "pm10_ugm3",
    "no2_ppb",
    "so2_ppb",
    "co_ppm",
    "o3_ppb",
)

METEOROLOGY_FEATURES: tuple[str, ...] = (
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "pressure_hpa",
    "precipitation_mm",
)

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "month_sin",
    "month_cos",
    "day_of_week",
    "is_weekend",
    "coarse_pm_ugm3",
    "pm25_to_pm10_ratio",
    "ventilation_index",
    "temp_humidity_interaction",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "station_id",
    "zone_type",
)

RAW_MODEL_FEATURES: tuple[str, ...] = (
    ("date",) + POLLUTANT_FEATURES + METEOROLOGY_FEATURES + CATEGORICAL_FEATURES
)

ALL_NUMERIC_MODEL_FEATURES: tuple[str, ...] = (
    POLLUTANT_FEATURES + METEOROLOGY_FEATURES + ENGINEERED_NUMERIC_FEATURES
)


class AtmosphericFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive temporal cyclical features and physical atmospheric interaction terms."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AtmosphericFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        dates = pd.to_datetime(df["date"], errors="coerce")
        month = dates.dt.month.fillna(6).to_numpy(dtype=float)
        day_of_week = dates.dt.day_of_week.fillna(2).to_numpy(dtype=float)

        df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
        df["day_of_week"] = day_of_week
        df["is_weekend"] = (day_of_week >= 5.0).astype(float)

        pm25 = pd.to_numeric(df["pm25_ugm3"], errors="coerce")
        pm10 = pd.to_numeric(df["pm10_ugm3"], errors="coerce")
        wind = pd.to_numeric(df["wind_speed_ms"], errors="coerce")
        temp = pd.to_numeric(df["temperature_c"], errors="coerce")
        humidity = pd.to_numeric(df["humidity_pct"], errors="coerce")

        df["coarse_pm_ugm3"] = np.maximum(0.0, pm10 - pm25)
        df["pm25_to_pm10_ratio"] = np.where(pm10 > 1.0, pm25 / pm10, np.nan)
        df["ventilation_index"] = wind * ((temp + 273.15) / 273.15)
        df["temp_humidity_interaction"] = temp * (humidity / 100.0)

        return df


def build_preprocessor() -> Pipeline:
    """Construct the end-to-end preprocessing Pipeline without target leakage."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(ALL_NUMERIC_MODEL_FEATURES)),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", AtmosphericFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )
