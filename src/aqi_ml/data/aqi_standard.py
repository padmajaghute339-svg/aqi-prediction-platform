"""US EPA Air Quality Index (AQI) breakpoint calculations and health risk mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskCategory:
    name: str
    low: int
    high: int
    color_hex: str
    advisory: str


RISK_CATEGORIES: tuple[RiskCategory, ...] = (
    RiskCategory(
        name="Good",
        low=0,
        high=50,
        color_hex="#2E7D32",
        advisory="Air quality is satisfactory; air pollution poses little or no risk.",
    ),
    RiskCategory(
        name="Moderate",
        low=51,
        high=100,
        color_hex="#D9A404",
        advisory="Acceptable air quality; unusually sensitive individuals should consider limiting prolonged outdoor exertion.",
    ),
    RiskCategory(
        name="Unhealthy for Sensitive Groups",
        low=101,
        high=150,
        color_hex="#E67E22",
        advisory="Sensitive groups (children, elderly, respiratory/heart conditions) should reduce prolonged or heavy outdoor exertion.",
    ),
    RiskCategory(
        name="Unhealthy",
        low=151,
        high=200,
        color_hex="#C0392B",
        advisory="Everyone may begin to experience health effects; sensitive groups should avoid prolonged outdoor exertion.",
    ),
    RiskCategory(
        name="Very Unhealthy",
        low=201,
        high=300,
        color_hex="#7D3C98",
        advisory="Health alert: the risk of health effects is increased for everyone; avoid outdoor physical activities.",
    ),
    RiskCategory(
        name="Hazardous",
        low=301,
        high=500,
        color_hex="#641E16",
        advisory="Health warning of emergency conditions: everyone is more likely to be affected; remain indoors with filtration.",
    ),
)

RISK_TIER_ORDER: tuple[str, ...] = tuple(cat.name for cat in RISK_CATEGORIES)

# Breakpoints structured as (bp_lo, bp_hi, i_lo, i_hi)
# Includes the 2024 US EPA revised PM2.5 primary standard (0-9.0 ug/m3 for Good).
EPA_BREAKPOINTS: dict[str, tuple[tuple[float, float, int, int], ...]] = {
    "pm25_ugm3": (
        (0.0, 9.0, 0, 50),
        (9.0, 35.4, 51, 100),
        (35.4, 55.4, 101, 150),
        (55.4, 125.4, 151, 200),
        (125.4, 225.4, 201, 300),
        (225.4, 325.4, 301, 500),
    ),
    "pm10_ugm3": (
        (0.0, 54.0, 0, 50),
        (54.0, 154.0, 51, 100),
        (154.0, 254.0, 101, 150),
        (254.0, 354.0, 151, 200),
        (354.0, 424.0, 201, 300),
        (424.0, 604.0, 301, 500),
    ),
    "no2_ppb": (
        (0.0, 53.0, 0, 50),
        (53.0, 100.0, 51, 100),
        (100.0, 360.0, 101, 150),
        (360.0, 649.0, 151, 200),
        (649.0, 1249.0, 201, 300),
        (1249.0, 2049.0, 301, 500),
    ),
    "so2_ppb": (
        (0.0, 35.0, 0, 50),
        (35.0, 75.0, 51, 100),
        (75.0, 185.0, 101, 150),
        (185.0, 304.0, 151, 200),
        (304.0, 604.0, 201, 300),
        (604.0, 1004.0, 301, 500),
    ),
    "co_ppm": (
        (0.0, 4.4, 0, 50),
        (4.4, 9.4, 51, 100),
        (9.4, 12.4, 101, 150),
        (12.4, 15.4, 151, 200),
        (15.4, 30.4, 201, 300),
        (30.4, 50.4, 301, 500),
    ),
    "o3_ppb": (
        (0.0, 54.0, 0, 50),
        (54.0, 70.0, 51, 100),
        (70.0, 85.0, 101, 150),
        (85.0, 105.0, 151, 200),
        (105.0, 200.0, 201, 300),
        (200.0, 400.0, 301, 500),
    ),
}

POLLUTANT_DISPLAY_NAMES: dict[str, str] = {
    "pm25_ugm3": "PM2.5",
    "pm10_ugm3": "PM10",
    "no2_ppb": "NO2",
    "so2_ppb": "SO2",
    "co_ppm": "CO",
    "o3_ppb": "O3",
}


def compute_subindex(pollutant: str, concentration: float) -> float:
    """Compute the EPA piecewise-linear sub-index for a single pollutant reading."""
    if pollutant not in EPA_BREAKPOINTS:
        raise KeyError(f"Unsupported pollutant '{pollutant}'.")
    if concentration is None or np.isnan(concentration):
        return float("nan")

    value = max(0.0, float(concentration))
    brackets = EPA_BREAKPOINTS[pollutant]

    for bp_lo, bp_hi, i_lo, i_hi in brackets:
        if value <= bp_hi:
            return ((i_hi - i_lo) / (bp_hi - bp_lo)) * (value - bp_lo) + i_lo

    return 500.0


def compute_aqi_from_pollutants(readings: Mapping[str, float]) -> tuple[float, str]:
    """Compute overall AQI (max sub-index) and identify the responsible pollutant."""
    subindices: dict[str, float] = {}
    for pollutant in EPA_BREAKPOINTS:
        if pollutant in readings and not pd.isna(readings[pollutant]):
            subindices[pollutant] = compute_subindex(pollutant, float(readings[pollutant]))

    if not subindices:
        return float("nan"), "Unknown"

    dominant_col = max(subindices, key=lambda col: subindices[col])
    return round(float(subindices[dominant_col]), 2), POLLUTANT_DISPLAY_NAMES[dominant_col]


def classify_aqi_risk(aqi_value: float) -> str:
    """Map numeric AQI into its EPA health risk category label."""
    if pd.isna(aqi_value):
        return "Unknown"

    rounded = int(np.clip(round(float(aqi_value)), 0, 500))
    for category in RISK_CATEGORIES:
        if category.low <= rounded <= category.high:
            return category.name
    return RISK_CATEGORIES[-1].name


def classify_aqi_series(values: Sequence[float] | pd.Series | np.ndarray) -> list[str]:
    """Vector-friendly helper returning risk labels for an array of AQI scores."""
    return [classify_aqi_risk(val) for val in values]


def get_health_advisory(category_name: str) -> str:
    """Return the standardized public health advisory for an AQI risk category."""
    for category in RISK_CATEGORIES:
        if category.name == category_name:
            return category.advisory
    return "No advisory available for uncategorized AQI."
