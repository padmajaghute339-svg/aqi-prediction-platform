"""Reproducible multi-station atmospheric monitoring dataset builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aqi_ml.data.aqi_standard import (
    POLLUTANT_DISPLAY_NAMES,
    classify_aqi_risk,
    compute_subindex,
)


@dataclass(frozen=True)
class StationProfile:
    station_id: str
    station_name: str
    zone_type: str
    pm25_base: float
    pm10_base: float
    no2_base: float
    so2_base: float
    co_base: float
    o3_base: float
    temp_offset: float
    wind_factor: float
    humidity_offset: float


STATION_PROFILES: tuple[StationProfile, ...] = (
    StationProfile(
        station_id="STN-IND-01",
        station_name="Industrial Corridor",
        zone_type="Industrial",
        pm25_base=31.0,
        pm10_base=68.0,
        no2_base=34.0,
        so2_base=24.0,
        co_base=1.35,
        o3_base=33.0,
        temp_offset=1.1,
        wind_factor=0.92,
        humidity_offset=-2.0,
    ),
    StationProfile(
        station_id="STN-TRK-02",
        station_name="Central Transit Hub",
        zone_type="Urban Traffic",
        pm25_base=28.0,
        pm10_base=58.0,
        no2_base=46.0,
        so2_base=12.0,
        co_base=1.85,
        o3_base=29.0,
        temp_offset=1.4,
        wind_factor=0.82,
        humidity_offset=-3.0,
    ),
    StationProfile(
        station_id="STN-RES-03",
        station_name="Northside Residential",
        zone_type="Residential",
        pm25_base=19.0,
        pm10_base=40.0,
        no2_base=21.0,
        so2_base=7.5,
        co_base=0.85,
        o3_base=39.0,
        temp_offset=0.0,
        wind_factor=1.00,
        humidity_offset=1.5,
    ),
    StationProfile(
        station_id="STN-COM-04",
        station_name="Downtown Commercial",
        zone_type="Commercial",
        pm25_base=24.0,
        pm10_base=50.0,
        no2_base=35.0,
        so2_base=10.5,
        co_base=1.30,
        o3_base=35.0,
        temp_offset=1.2,
        wind_factor=0.88,
        humidity_offset=-1.5,
    ),
    StationProfile(
        station_id="STN-CST-05",
        station_name="Harbor Coastal Park",
        zone_type="Coastal Background",
        pm25_base=12.5,
        pm10_base=29.0,
        no2_base=13.0,
        so2_base=5.5,
        co_base=0.55,
        o3_base=44.0,
        temp_offset=-1.3,
        wind_factor=1.32,
        humidity_offset=6.5,
    ),
)


def _ar1_series(rng: np.random.Generator, length: int, phi: float, sigma: float) -> np.ndarray:
    series = np.zeros(length, dtype=float)
    innovation_scale = sigma * np.sqrt(max(1e-6, 1.0 - phi**2))
    for idx in range(1, length):
        series[idx] = phi * series[idx - 1] + rng.normal(0.0, innovation_scale)
    return series


def generate_monitoring_dataset(
    start_date: str = "2022-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Simulate a physically grounded multi-station historical air quality dataset.

    Observed pollutant and meteorological columns include realistic sensor noise and
    sporadic channel dropouts, while reference AQI is derived from underlying ambient
    concentrations so models must denoise, impute, and capture non-linear dynamics.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(dates)

    day_of_year = dates.day_of_year.to_numpy(dtype=float)
    day_of_week = dates.day_of_week.to_numpy(dtype=int)
    is_weekday = (day_of_week < 5).astype(float)
    year_trend = (dates.year.to_numpy(dtype=float) - dates.year.min()) * (-0.015)

    # Synoptic regional weather shared across the metropolitan basin
    seasonal_phase = 2.0 * np.pi * (day_of_year - 20.0) / 365.25
    regional_temp = 19.0 - 10.5 * np.cos(seasonal_phase) + _ar1_series(rng, n_days, 0.78, 3.2)
    regional_pressure = 1013.5 + 3.5 * np.cos(seasonal_phase) + _ar1_series(rng, n_days, 0.72, 4.8)
    regional_wind = np.clip(
        2.8 + 0.6 * np.sin(seasonal_phase + 0.8) + _ar1_series(rng, n_days, 0.55, 0.95),
        0.5,
        11.0,
    )
    rain_trigger = rng.random(n_days) < (0.20 + 0.08 * np.sin(seasonal_phase))
    regional_precip = np.where(rain_trigger, rng.exponential(scale=8.5, size=n_days), 0.0)
    regional_episode = np.maximum(0.0, _ar1_series(rng, n_days, 0.80, 0.35))

    records: list[pd.DataFrame] = []
    pollutant_cols = ["pm25_ugm3", "pm10_ugm3", "no2_ppb", "so2_ppb", "co_ppm", "o3_ppb"]

    for profile in STATION_PROFILES:
        temperature = regional_temp + profile.temp_offset + rng.normal(0.0, 0.7, n_days)
        pressure = regional_pressure + rng.normal(0.0, 0.5, n_days)
        wind_speed = np.clip(
            regional_wind * profile.wind_factor + rng.normal(0.0, 0.35, n_days),
            0.35,
            14.0,
        )
        precipitation = np.where(
            regional_precip > 0.0,
            np.clip(regional_precip * rng.uniform(0.75, 1.25, n_days), 0.0, 85.0),
            0.0,
        )
        humidity = np.clip(
            64.0
            - 0.65 * (temperature - 18.0)
            + 12.0 * (precipitation > 0.5)
            + profile.humidity_offset
            + rng.normal(0.0, 6.0, n_days),
            18.0,
            98.0,
        )

        # Atmospheric dispersion and secondary chemical formation terms
        stagnation = np.clip((2.9 - wind_speed) / 2.2, -0.35, 1.45) + np.clip(
            (pressure - 1015.0) / 14.0, -0.25, 0.75
        )
        winter_inversion = np.clip((14.0 - temperature) / 16.0, 0.0, 1.2)
        rain_washout = np.exp(-0.075 * precipitation)
        traffic_factor = np.where(is_weekday > 0.5, 1.14, 0.80)
        hygroscopic_growth = 1.0 + 0.16 * np.clip((humidity - 65.0) / 35.0, 0.0, 1.0)
        photochemical_drive = np.clip((temperature - 12.0) / 22.0, 0.0, 1.35) * (
            1.0 - 0.30 * (precipitation > 1.0)
        )

        dispersion_multiplier = (
            (1.0 + 0.48 * stagnation + 0.42 * winter_inversion + 0.55 * regional_episode)
            * (1.0 + year_trend)
        )
        dispersion_multiplier = np.clip(dispersion_multiplier, 0.35, 3.6)

        true_pm25 = (
            profile.pm25_base
            * dispersion_multiplier
            * hygroscopic_growth
            * rain_washout
            * (1.0 + 0.08 * (traffic_factor - 1.0))
            * np.exp(rng.normal(0.0, 0.14, n_days))
        )
        true_pm10 = (
            np.maximum(true_pm25 * 1.42, profile.pm10_base * dispersion_multiplier * rain_washout)
            * (1.0 + 0.18 * np.clip((55.0 - humidity) / 40.0, 0.0, 1.0))
            * np.exp(rng.normal(0.0, 0.13, n_days))
        )
        true_no2 = (
            profile.no2_base
            * traffic_factor
            * np.clip(1.0 + 0.38 * stagnation + 0.25 * winter_inversion, 0.45, 2.5)
            * np.exp(rng.normal(0.0, 0.15, n_days))
        )
        true_so2 = (
            profile.so2_base
            * np.clip(1.0 + 0.35 * stagnation + 0.20 * winter_inversion, 0.45, 2.4)
            * np.exp(rng.normal(0.0, 0.17, n_days))
        )
        true_co = (
            profile.co_base
            * traffic_factor
            * np.clip(1.0 + 0.40 * stagnation + 0.22 * winter_inversion, 0.45, 2.6)
            * np.exp(rng.normal(0.0, 0.14, n_days))
        )
        # Ground-level O3 rises in warm sunny conditions and is titrated down near heavy NO2
        no_titration = np.clip(1.0 - 0.004 * np.maximum(0.0, true_no2 - 25.0), 0.65, 1.05)
        true_o3 = (
            profile.o3_base
            * (0.70 + 0.78 * photochemical_drive)
            * no_titration
            * np.exp(rng.normal(0.0, 0.12, n_days))
        )

        latent = {
            "pm25_ugm3": np.round(np.clip(true_pm25, 1.5, 320.0), 2),
            "pm10_ugm3": np.round(np.clip(true_pm10, 4.0, 520.0), 2),
            "no2_ppb": np.round(np.clip(true_no2, 2.0, 260.0), 2),
            "so2_ppb": np.round(np.clip(true_so2, 1.0, 180.0), 2),
            "co_ppm": np.round(np.clip(true_co, 0.1, 14.0), 2),
            "o3_ppb": np.round(np.clip(true_o3, 5.0, 175.0), 2),
        }

        subindex_matrix = np.column_stack(
            [
                [compute_subindex(col, val) for val in latent[col]]
                for col in pollutant_cols
            ]
        )
        dominant_idx = np.argmax(subindex_matrix, axis=1)
        dominant_names = [POLLUTANT_DISPLAY_NAMES[pollutant_cols[idx]] for idx in dominant_idx]
        reference_aqi = np.clip(
            subindex_matrix.max(axis=1) + rng.normal(0.0, 2.2, n_days),
            5.0,
            500.0,
        )

        # Field-level sensor noise + sporadic channel dropouts (~2.5%)
        station_df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "station_id": profile.station_id,
                "station_name": profile.station_name,
                "zone_type": profile.zone_type,
                "pm25_ugm3": np.round(
                    np.clip(latent["pm25_ugm3"] * rng.normal(1.0, 0.065, n_days), 1.0, 350.0), 2
                ),
                "pm10_ugm3": np.round(
                    np.clip(latent["pm10_ugm3"] * rng.normal(1.0, 0.070, n_days), 3.0, 550.0), 2
                ),
                "no2_ppb": np.round(
                    np.clip(latent["no2_ppb"] * rng.normal(1.0, 0.075, n_days), 1.0, 280.0), 2
                ),
                "so2_ppb": np.round(
                    np.clip(latent["so2_ppb"] * rng.normal(1.0, 0.080, n_days), 0.5, 200.0), 2
                ),
                "co_ppm": np.round(
                    np.clip(latent["co_ppm"] * rng.normal(1.0, 0.075, n_days), 0.05, 16.0), 2
                ),
                "o3_ppb": np.round(
                    np.clip(latent["o3_ppb"] * rng.normal(1.0, 0.065, n_days), 3.0, 190.0), 2
                ),
                "temperature_c": np.round(temperature, 2),
                "humidity_pct": np.round(humidity, 1),
                "wind_speed_ms": np.round(wind_speed, 2),
                "pressure_hpa": np.round(pressure, 1),
                "precipitation_mm": np.round(precipitation, 2),
                "aqi": np.round(reference_aqi, 1),
                "aqi_category": [classify_aqi_risk(val) for val in reference_aqi],
                "dominant_pollutant": dominant_names,
            }
        )

        # Inject realistic sensor dropouts on observed predictors (never on target AQI)
        sensor_columns = pollutant_cols + ["humidity_pct", "wind_speed_ms", "pressure_hpa"]
        for col in sensor_columns:
            dropout_mask = rng.random(n_days) < 0.025
            station_df.loc[dropout_mask, col] = np.nan

        records.append(station_df)

    full_df = pd.concat(records, ignore_index=True)
    full_df = full_df.sort_values(["date", "station_id"]).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(output_path, index=False)

    return full_df
