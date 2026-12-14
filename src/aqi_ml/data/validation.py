"""Dataset schema validation, range sanitization, and quality diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "station_id",
    "zone_type",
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
    "aqi",
)

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "pm25_ugm3": (0.0, 1000.0),
    "pm10_ugm3": (0.0, 1500.0),
    "no2_ppb": (0.0, 2500.0),
    "so2_ppb": (0.0, 1500.0),
    "co_ppm": (0.0, 60.0),
    "o3_ppb": (0.0, 600.0),
    "temperature_c": (-40.0, 58.0),
    "humidity_pct": (0.0, 100.0),
    "wind_speed_ms": (0.0, 50.0),
    "pressure_hpa": (870.0, 1085.0),
    "precipitation_mm": (0.0, 500.0),
    "aqi": (0.0, 500.0),
}


@dataclass(frozen=True)
class ValidationSummary:
    total_rows: int
    station_count: int
    date_min: str
    date_max: str
    duplicate_keys: int
    missing_rates_pct: dict[str, float]
    out_of_bounds_clipped: int


def validate_and_clean_dataset(
    raw_df: pd.DataFrame,
    processed_output_path: Path | None = None,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate schema, enforce physical bounds, deduplicate, and export cleaned CSV."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Input dataset is missing required columns: {missing_cols}")

    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.dropna(subset=["aqi", "station_id", "date"])

    duplicate_keys = int(df.duplicated(subset=["date", "station_id"]).sum())
    if duplicate_keys > 0:
        df = df.drop_duplicates(subset=["date", "station_id"], keep="last")

    clipped_count = 0
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        out_of_range = ((numeric_series < low) | (numeric_series > high)).fillna(False)
        clipped_count += int(out_of_range.sum())
        df[col] = numeric_series.clip(lower=low, upper=high)

    df = df.sort_values(["date", "station_id"]).reset_index(drop=True)

    missing_rates = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in REQUIRED_COLUMNS
        if df[col].isna().any()
    }

    if processed_output_path is not None:
        processed_output_path.parent.mkdir(parents=True, exist_ok=True)
        export_df = df.copy()
        export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d")
        export_df.to_csv(processed_output_path, index=False)

    summary = ValidationSummary(
        total_rows=int(len(df)),
        station_count=int(df["station_id"].nunique()),
        date_min=df["date"].min().strftime("%Y-%m-%d"),
        date_max=df["date"].max().strftime("%Y-%m-%d"),
        duplicate_keys=duplicate_keys,
        missing_rates_pct=missing_rates,
        out_of_bounds_clipped=clipped_count,
    )
    return df, summary
