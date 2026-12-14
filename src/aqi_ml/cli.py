"""Command-line interface for AQI data preparation, training, reporting, and inference."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
import sys
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from aqi_ml.config import PipelineConfig, load_config
from aqi_ml.data.aqi_standard import (
    classify_aqi_risk,
    compute_aqi_from_pollutants,
    get_health_advisory,
)
from aqi_ml.data.generator import STATION_PROFILES, generate_monitoring_dataset
from aqi_ml.data.validation import validate_and_clean_dataset
from aqi_ml.features.preprocessing import RAW_MODEL_FEATURES
from aqi_ml.logging_utils import get_logger
from aqi_ml.models.evaluator import evaluate_champion_and_patterns
from aqi_ml.models.trainer import train_and_select_model
from aqi_ml.reporting.pdf_report import build_technical_pdf_report
from aqi_ml.reporting.plots import generate_all_figures


logger = get_logger("aqi_ml.cli")

STATION_ZONE_MAP: dict[str, str] = {
    profile.station_id: profile.zone_type for profile in STATION_PROFILES
}


def _load_or_generate_raw(config: PipelineConfig, input_csv: Path | None = None) -> pd.DataFrame:
    if input_csv is not None:
        logger.info("Loading external dataset from %s", input_csv)
        return pd.read_csv(input_csv)

    if config.data.raw_file.exists():
        logger.info("Loading existing raw dataset from %s", config.data.raw_file)
        return pd.read_csv(config.data.raw_file)

    logger.info("Generating monitoring dataset (%s to %s)...", config.data.start_date, config.data.end_date)
    return generate_monitoring_dataset(
        start_date=config.data.start_date,
        end_date=config.data.end_date,
        seed=config.random_state,
        output_path=config.data.raw_file,
    )


def cmd_generate_data(config: PipelineConfig, force: bool = False) -> None:
    if config.data.raw_file.exists() and not force:
        logger.info("Raw dataset already exists at %s (pass --force to regenerate).", config.data.raw_file)
        return
    df = generate_monitoring_dataset(
        start_date=config.data.start_date,
        end_date=config.data.end_date,
        seed=config.random_state,
        output_path=config.data.raw_file,
    )
    logger.info("Generated %d monitoring rows at %s", len(df), config.data.raw_file)


def cmd_run_all(config: PipelineConfig, input_csv: Path | None = None) -> None:
    raw_df = _load_or_generate_raw(config, input_csv=input_csv)
    clean_df, val_summary = validate_and_clean_dataset(
        raw_df, processed_output_path=config.data.processed_file
    )
    logger.info(
        "Validated %d rows across %d stations (%s to %s).",
        val_summary.total_rows,
        val_summary.station_count,
        val_summary.date_min,
        val_summary.date_max,
    )

    artifacts = train_and_select_model(clean_df, config)
    summary, predictions_df = evaluate_champion_and_patterns(
        full_df=clean_df,
        test_df=artifacts.test_df,
        pipeline=artifacts.best_pipeline,
        model_name=artifacts.best_model_name,
        benchmark_results=artifacts.benchmark_results,
        validation_summary=asdict(val_summary),
        config=config,
    )

    figure_paths = generate_all_figures(
        full_df=clean_df,
        predictions_df=predictions_df,
        summary=summary,
        figures_dir=config.artifacts.figures_dir,
    )
    pdf_path = build_technical_pdf_report(summary=summary, figure_paths=figure_paths, config=config)
    logger.info("Generated %d figures in %s", len(figure_paths), config.artifacts.figures_dir)
    logger.info("Generated technical PDF report at %s", pdf_path)


def cmd_predict_single(args: argparse.Namespace, config: PipelineConfig) -> None:
    if not config.artifacts.model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {config.artifacts.model_path}. Run 'run-all' or 'train' first."
        )

    pipeline = joblib.load(config.artifacts.model_path)
    zone_type = args.zone or STATION_ZONE_MAP.get(args.station, "Urban Traffic")
    obs_date = args.date or date.today().isoformat()

    row = pd.DataFrame(
        [
            {
                "date": obs_date,
                "pm25_ugm3": args.pm25,
                "pm10_ugm3": args.pm10,
                "no2_ppb": args.no2,
                "so2_ppb": args.so2,
                "co_ppm": args.co,
                "o3_ppb": args.o3,
                "temperature_c": args.temp,
                "humidity_pct": args.humidity,
                "wind_speed_ms": args.wind,
                "pressure_hpa": args.pressure,
                "precipitation_mm": args.precip,
                "station_id": args.station,
                "zone_type": zone_type,
            }
        ]
    )[list(RAW_MODEL_FEATURES)]

    predicted_aqi = float(np.clip(pipeline.predict(row)[0], 0.0, 500.0))
    risk_category = classify_aqi_risk(predicted_aqi)
    _, dominant_pollutant = compute_aqi_from_pollutants(
        {
            "pm25_ugm3": args.pm25,
            "pm10_ugm3": args.pm10,
            "no2_ppb": args.no2,
            "so2_ppb": args.so2,
            "co_ppm": args.co,
            "o3_ppb": args.o3,
        }
    )

    result = {
        "station_id": args.station,
        "zone_type": zone_type,
        "date": obs_date,
        "predicted_aqi": round(predicted_aqi, 2),
        "risk_category": risk_category,
        "primary_pollutant_subindex": dominant_pollutant,
        "health_advisory": get_health_advisory(risk_category),
    }
    print(json.dumps(result, indent=2))


def cmd_predict_batch(args: argparse.Namespace, config: PipelineConfig) -> None:
    if not config.artifacts.model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {config.artifacts.model_path}. Run 'run-all' or 'train' first."
        )

    pipeline = joblib.load(config.artifacts.model_path)
    input_df = pd.read_csv(args.input)
    missing = [col for col in RAW_MODEL_FEATURES if col not in input_df.columns]
    if missing:
        raise ValueError(f"Batch input CSV missing required feature columns: {missing}")

    preds = np.clip(pipeline.predict(input_df[list(RAW_MODEL_FEATURES)]), 0.0, 500.0)
    out_df = input_df.copy()
    out_df["predicted_aqi"] = np.round(preds, 2)
    out_df["predicted_risk_category"] = [classify_aqi_risk(v) for v in preds]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    logger.info("Saved %d batch predictions to %s", len(out_df), args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aqi-ml",
        description="Urban AQI Prediction & Pollutant Attribution CLI",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to pipeline_config.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_p = subparsers.add_parser("generate-data", help="Generate raw multi-station monitoring CSV")
    gen_p.add_argument("--force", action="store_true", help="Overwrite existing raw CSV")

    run_p = subparsers.add_parser("run-all", help="Execute full validation, training, plots, and PDF pipeline")
    run_p.add_argument("--input-csv", type=Path, default=None, help="Optional external CSV adhering to schema")

    train_p = subparsers.add_parser("train", help="Validate data and train/evaluate ML pipeline")
    train_p.add_argument("--input-csv", type=Path, default=None, help="Optional external CSV adhering to schema")

    pred_p = subparsers.add_parser("predict", help="Predict AQI for a single environmental observation")
    pred_p.add_argument("--pm25", type=float, required=True, help="PM2.5 concentration (ug/m3)")
    pred_p.add_argument("--pm10", type=float, required=True, help="PM10 concentration (ug/m3)")
    pred_p.add_argument("--no2", type=float, required=True, help="NO2 concentration (ppb)")
    pred_p.add_argument("--so2", type=float, required=True, help="SO2 concentration (ppb)")
    pred_p.add_argument("--co", type=float, required=True, help="CO concentration (ppm)")
    pred_p.add_argument("--o3", type=float, required=True, help="O3 concentration (ppb)")
    pred_p.add_argument("--temp", type=float, required=True, help="Ambient temperature (C)")
    pred_p.add_argument("--humidity", type=float, required=True, help="Relative humidity (%%)")
    pred_p.add_argument("--wind", type=float, required=True, help="Wind speed (m/s)")
    pred_p.add_argument("--pressure", type=float, default=1013.2, help="Barometric pressure (hPa)")
    pred_p.add_argument("--precip", type=float, default=0.0, help="Daily precipitation (mm)")
    pred_p.add_argument("--station", type=str, default="STN-TRK-02", help="Monitoring station ID")
    pred_p.add_argument("--zone", type=str, default=None, help="Optional zone classification override")
    pred_p.add_argument("--date", type=str, default=None, help="Observation date YYYY-MM-DD")

    batch_p = subparsers.add_parser("predict-batch", help="Run batch AQI inference on a CSV file")
    batch_p.add_argument("--input", type=Path, required=True, help="Input CSV path")
    batch_p.add_argument("--output", type=Path, required=True, help="Output predictions CSV path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "generate-data":
        cmd_generate_data(config, force=args.force)
    elif args.command == "run-all":
        cmd_run_all(config, input_csv=args.input_csv)
    elif args.command == "train":
        raw_df = _load_or_generate_raw(config, input_csv=args.input_csv)
        clean_df, val_summary = validate_and_clean_dataset(raw_df, config.data.processed_file)
        artifacts = train_and_select_model(clean_df, config)
        evaluate_champion_and_patterns(
            full_df=clean_df,
            test_df=artifacts.test_df,
            pipeline=artifacts.best_pipeline,
            model_name=artifacts.best_model_name,
            benchmark_results=artifacts.benchmark_results,
            validation_summary=asdict(val_summary),
            config=config,
        )
    elif args.command == "predict":
        cmd_predict_single(args, config)
    elif args.command == "predict-batch":
        cmd_predict_batch(args, config)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
