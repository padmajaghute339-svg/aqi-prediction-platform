"""Generate publication-quality Matplotlib figures for AQI analysis and model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqi_ml.data.aqi_standard import RISK_CATEGORIES, RISK_TIER_ORDER


NAVY = "#1B365D"
STEEL = "#2C7BB6"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#1E293B",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def generate_all_figures(
    full_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    summary: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate and save all analytical and diagnostic charts to disk."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    df = full_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1. AQI Distribution & Health Risk Tier Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})
    aqi_vals = df["aqi"].dropna().to_numpy()
    ax1.hist(aqi_vals, bins=42, color=STEEL, alpha=0.85, edgecolor="white", linewidth=0.5)
    for cat in RISK_CATEGORIES[:5]:
        ax1.axvline(cat.high, color=cat.color_hex, linestyle="--", linewidth=1.1, alpha=0.85)
    ax1.axvline(np.mean(aqi_vals), color=NAVY, linestyle="-", linewidth=1.6, label=f"Mean: {np.mean(aqi_vals):.1f}")
    ax1.axvline(np.median(aqi_vals), color=CORAL, linestyle=":", linewidth=1.6, label=f"Median: {np.median(aqi_vals):.1f}")
    ax1.set_title("Historical Daily AQI Distribution (2022-2025)")
    ax1.set_xlabel("Air Quality Index (AQI)")
    ax1.set_ylabel("Station-Day Observations")
    ax1.grid(axis="y", alpha=0.45)
    ax1.legend(frameon=False, fontsize=8.5)

    counts = summary["risk_distribution_counts"]
    labels = [tier for tier in RISK_TIER_ORDER if counts.get(tier, 0) > 0]
    vals = [counts[tier] for tier in labels]
    total = max(1, sum(vals))
    colors = [next(c.color_hex for c in RISK_CATEGORIES if c.name == tier) for tier in labels]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=colors, height=0.6, edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl.replace("Unhealthy for Sensitive Groups", "USG (Sensitive)") for lbl in labels], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_title("EPA Health Risk Category Share")
    ax2.set_xlabel("Observation Count")
    ax2.grid(axis="x", alpha=0.45)
    ax2.set_xlim(0, max(vals) * 1.24)
    for bar, val in zip(bars, vals):
        pct = (val / total) * 100.0
        ax2.text(val + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{val:,} ({pct:.1f}%)", va="center", fontsize=8)

    fig.tight_layout()
    p1 = figures_dir / "01_aqi_distribution_and_risk_tiers.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["distribution"] = p1

    # 2. Monthly Station Trends & Seasonal Profile
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    df["month_start"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby(["month_start", "station_name"], as_index=False)["aqi"].mean()
    palette = [NAVY, STEEL, TEAL, AMBER, CORAL]
    for color, (station_name, grp) in zip(palette, monthly.groupby("station_name")):
        ax1.plot(grp["month_start"], grp["aqi"], label=station_name, linewidth=1.6, color=color, alpha=0.92)
    ax1.axhline(100.0, color=CORAL, linestyle="--", linewidth=1.0, alpha=0.75, label="Exceedance Threshold (100)")
    ax1.set_title("Monthly Mean AQI Trajectory by Monitoring Station")
    ax1.set_xlabel("Observation Month")
    ax1.set_ylabel("Monthly Mean AQI")
    ax1.grid(True, alpha=0.4)
    ax1.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")

    df["month_num"] = df["date"].dt.month
    month_stats = df.groupby("month_num")["aqi"].agg(["mean", lambda s: np.percentile(s, 90)])
    month_stats.columns = ["mean", "p90"]
    months = np.arange(1, 13)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax2.fill_between(months, month_stats["mean"], month_stats["p90"], color=STEEL, alpha=0.18, label="Mean to 90th Percentile")
    ax2.plot(months, month_stats["mean"], marker="o", color=NAVY, linewidth=2.0, markersize=4.5, label="Monthly Mean AQI")
    ax2.plot(months, month_stats["p90"], linestyle="--", color=AMBER, linewidth=1.5, label="90th Percentile AQI")
    ax2.set_xticks(months)
    ax2.set_xticklabels(month_names, fontsize=8.2)
    ax2.set_title("Seasonal AQI Cycle Across All Stations")
    ax2.set_xlabel("Calendar Month")
    ax2.set_ylabel("AQI")
    ax2.grid(True, alpha=0.4)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    p2 = figures_dir / "02_seasonal_and_station_trends.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["trends"] = p2

    # 3. Pollutant & Meteorology Correlation Matrix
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
    pretty_names = [
        "AQI",
        "PM2.5",
        "PM10",
        "NO2",
        "SO2",
        "CO",
        "O3",
        "Temp",
        "Humidity",
        "Wind",
        "Pressure",
        "Precip",
    ]
    corr_mat = df[corr_cols].corr(numeric_only=True).to_numpy()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    masked_corr = np.ma.masked_where(mask, corr_mat)

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="white")
    im = ax.imshow(masked_corr, cmap=cmap, vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(pretty_names)))
    ax.set_yticks(np.arange(len(pretty_names)))
    ax.set_xticklabels(pretty_names, rotation=35, ha="right", fontsize=8.8)
    ax.set_yticklabels(pretty_names, fontsize=8.8)
    ax.set_title("Pearson Correlation Matrix: Pollutants, Meteorology & AQI", pad=12)

    for i in range(len(pretty_names)):
        for j in range(i + 1):
            val = corr_mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#1E293B"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.6, color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson r", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    fig.tight_layout()
    p3 = figures_dir / "03_pollutant_correlation_heatmap.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["correlation"] = p3

    # 4. Model Benchmark Comparison
    bench = pd.DataFrame(summary["benchmark_results"]).sort_values("test_rmse", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    y_idx = np.arange(len(bench))
    bar_h = 0.35

    ax1.barh(y_idx - bar_h / 2, bench["cv_rmse_mean"], height=bar_h, color=STEEL, label="5-Fold TimeSeries CV RMSE")
    ax1.barh(y_idx + bar_h / 2, bench["test_rmse"], height=bar_h, color=NAVY, label="Held-Out 2025 Test RMSE")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(bench["model_name"], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Root Mean Squared Error (AQI Units)")
    ax1.set_title("Error Comparison Across Candidate Models (Lower is Better)")
    ax1.grid(axis="x", alpha=0.45)
    ax1.set_xlim(0, bench[["cv_rmse_mean", "test_rmse"]].to_numpy().max() * 1.25)
    for idx_row, (_, r) in enumerate(bench.iterrows()):
        ax1.text(r["cv_rmse_mean"] + 0.15, idx_row - bar_h / 2, f"{r['cv_rmse_mean']:.2f}", va="center", fontsize=8)
        ax1.text(r["test_rmse"] + 0.15, idx_row + bar_h / 2, f"{r['test_rmse']:.2f}", va="center", fontsize=8)
    ax1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2)

    bars_r2 = ax2.barh(y_idx, bench["test_r2"], height=0.52, color=TEAL)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(bench["model_name"], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Coefficient of Determination (Test R2)")
    ax2.set_title("Explained Variance on Held-Out 2025 Test Set")
    ax2.set_xlim(max(0.0, bench["test_r2"].min() - 0.08), 1.02)
    ax2.grid(axis="x", alpha=0.45)
    for bar, val in zip(bars_r2, bench["test_r2"]):
        ax2.text(val + 0.004, bar.get_y() + bar.get_height() / 2.0, f"{val:.4f}", va="center", fontsize=8.3)

    fig.tight_layout()
    p4 = figures_dir / "04_model_comparison_metrics.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["benchmark"] = p4

    # 5. Actual vs Predicted & Residual Diagnostics (Held-Out 2025 Test Set)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    y_true = predictions_df["aqi"].to_numpy()
    y_pred = predictions_df["predicted_aqi"].to_numpy()
    resid = predictions_df["residual"].to_numpy()

    for cat in RISK_CATEGORIES:
        mask_cat = predictions_df["actual_category"] == cat.name
        if mask_cat.any():
            ax1.scatter(
                y_true[mask_cat],
                y_pred[mask_cat],
                s=16,
                alpha=0.68,
                color=cat.color_hex,
                edgecolors="none",
                label=cat.name.replace("Unhealthy for Sensitive Groups", "USG"),
            )
    max_val = max(float(y_true.max()), float(y_pred.max())) * 1.03
    ax1.plot([0, max_val], [0, max_val], color=NAVY, linestyle="--", linewidth=1.3, label="Ideal 1:1 Line")
    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    ax1.set_title(f"Held-Out 2025 Test Predictions ({summary['champion_model']})")
    ax1.set_xlabel("Actual Reference AQI")
    ax1.set_ylabel("Predicted AQI")
    ax1.grid(True, alpha=0.4)
    ax1.legend(frameon=False, fontsize=7.6, loc="upper left")

    reg = summary["test_regression_metrics"]
    ax1.text(
        0.97,
        0.06,
        f"R2 = {reg['r2']:.4f}\nRMSE = {reg['rmse']:.2f}\nMAE = {reg['mae']:.2f}",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": LIGHT_BG, "edgecolor": "#CBD5E1"},
    )

    ax2.hist(resid, bins=38, color=STEEL, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax2.axvline(0.0, color=NAVY, linestyle="-", linewidth=1.4, label="Zero Residual")
    ax2.axvline(np.mean(resid), color=CORAL, linestyle="--", linewidth=1.3, label=f"Mean: {np.mean(resid):.2f}")
    ax2.set_title("Test Residual Error Distribution (Actual - Predicted)")
    ax2.set_xlabel("Residual (AQI Units)")
    ax2.set_ylabel("Frequency")
    ax2.grid(axis="y", alpha=0.45)
    ax2.legend(frameon=False, fontsize=8.3)

    fig.tight_layout()
    p5 = figures_dir / "05_actual_vs_predicted_and_residuals.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["diagnostics"] = p5

    # 6. Permutation Feature Importance & Dominant Exceedance Pollutant
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    imp_df = pd.DataFrame(summary["permutation_importance"]).head(10)
    y_imp = np.arange(len(imp_df))
    ax1.barh(
        y_imp,
        imp_df["rmse_increase_mean"],
        xerr=imp_df["rmse_increase_std"],
        height=0.58,
        color=NAVY,
        alpha=0.9,
        ecolor=SLATE,
        capsize=3,
    )
    ax1.set_yticks(y_imp)
    ax1.set_yticklabels(imp_df["label"], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Increase in Test RMSE When Permuted (AQI Units)")
    ax1.set_title("Top Drivers of AQI Prediction (Permutation Importance)")
    ax1.grid(axis="x", alpha=0.45)
    max_imp = float(imp_df["rmse_increase_mean"].max())
    ax1.set_xlim(0, max_imp * 1.24 if max_imp > 0 else 1.0)
    for idx_row, (_, row) in enumerate(imp_df.iterrows()):
        ax1.text(
            row["rmse_increase_mean"] + max_imp * 0.03,
            idx_row,
            f"+{row['rmse_increase_mean']:.2f}",
            va="center",
            fontsize=8,
        )

    dom_exc = summary.get("dominant_pollutant_exceedance_pct", {})
    if dom_exc:
        dom_items = sorted(dom_exc.items(), key=lambda x: x[1], reverse=True)
        dom_labels = [k for k, _ in dom_items]
        dom_vals = [v for _, v in dom_items]
        y_dom = np.arange(len(dom_labels))
        dom_colors = [CORAL if i == 0 else (AMBER if i == 1 else STEEL) for i in range(len(dom_labels))]
        bars_dom = ax2.barh(y_dom, dom_vals, height=0.52, color=dom_colors)
        ax2.set_yticks(y_dom)
        ax2.set_yticklabels(dom_labels, fontsize=9)
        ax2.invert_yaxis()
        ax2.set_xlabel("Share of Exceedance Days (AQI > 100) (%)")
        ax2.set_title("Primary Pollutant Responsible for Unhealthy Days")
        ax2.set_xlim(0, max(dom_vals) * 1.22)
        ax2.grid(axis="x", alpha=0.45)
        for bar, val in zip(bars_dom, dom_vals):
            ax2.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.5)

    fig.tight_layout()
    p6 = figures_dir / "06_permutation_feature_importance.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["importance"] = p6

    return paths
