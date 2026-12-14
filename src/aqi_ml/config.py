"""Typed configuration management for the AQI prediction pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline_config.json"


@dataclass(frozen=True)
class DataConfig:
    raw_file: Path
    processed_file: Path
    start_date: str
    end_date: str
    train_cutoff_date: str


@dataclass(frozen=True)
class TrainingConfig:
    cv_splits: int
    n_iter_search: int
    scoring_metric: str
    target_column: str


@dataclass(frozen=True)
class EvaluationConfig:
    permutation_repeats: int
    exceedance_threshold: float


@dataclass(frozen=True)
class ArtifactConfig:
    model_path: Path
    metadata_path: Path
    evaluation_summary_path: Path
    figures_dir: Path
    pdf_report_path: Path


@dataclass(frozen=True)
class PipelineConfig:
    project_name: str
    version: str
    random_state: int
    root_dir: Path
    data: DataConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    artifacts: ArtifactConfig


def _resolve_path(root_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (root_dir / path).resolve()


def load_config(config_path: Path | None = None) -> PipelineConfig:
    """Load pipeline settings from JSON into typed configuration dataclasses."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        payload: dict[str, Any] = json.load(fh)

    root_dir = PROJECT_ROOT
    data_cfg = payload["data"]
    train_cfg = payload["training"]
    eval_cfg = payload["evaluation"]
    art_cfg = payload["artifacts"]

    return PipelineConfig(
        project_name=payload["project_name"],
        version=payload["version"],
        random_state=int(payload["random_state"]),
        root_dir=root_dir,
        data=DataConfig(
            raw_file=_resolve_path(root_dir, data_cfg["raw_file"]),
            processed_file=_resolve_path(root_dir, data_cfg["processed_file"]),
            start_date=data_cfg["start_date"],
            end_date=data_cfg["end_date"],
            train_cutoff_date=data_cfg["train_cutoff_date"],
        ),
        training=TrainingConfig(
            cv_splits=int(train_cfg["cv_splits"]),
            n_iter_search=int(train_cfg["n_iter_search"]),
            scoring_metric=train_cfg["scoring_metric"],
            target_column=train_cfg["target_column"],
        ),
        evaluation=EvaluationConfig(
            permutation_repeats=int(eval_cfg["permutation_repeats"]),
            exceedance_threshold=float(eval_cfg["exceedance_threshold"]),
        ),
        artifacts=ArtifactConfig(
            model_path=_resolve_path(root_dir, art_cfg["model_path"]),
            metadata_path=_resolve_path(root_dir, art_cfg["metadata_path"]),
            evaluation_summary_path=_resolve_path(root_dir, art_cfg["evaluation_summary_path"]),
            figures_dir=_resolve_path(root_dir, art_cfg["figures_dir"]),
            pdf_report_path=_resolve_path(root_dir, art_cfg["pdf_report_path"]),
        ),
    )
