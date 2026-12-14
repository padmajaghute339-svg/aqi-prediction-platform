# Urban Air Quality Index (AQI) Prediction & Pollutant Attribution System

![Python](https://img.shields.io/badge/Python-3.11%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-2C7BB6?style=flat-square&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0F766E?style=flat-square)
![CI](https://github.com/padmajaghute339-svg/aqi-prediction-platform/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning engineering platform for predicting daily Air Quality Index (AQI) from multi-station environmental sensor telemetry (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`) and meteorological conditions (temperature, humidity, wind speed, barometric pressure, precipitation), attributing primary pollution drivers, and stratifying public health risk levels against US EPA standards.

**Full Technical Deliverable:** [`reports/AQI_Prediction_Technical_Report.pdf`](reports/AQI_Prediction_Technical_Report.pdf)

---

## System Architecture

```mermaid
flowchart LR
    A["Monitoring Telemetry CSV\n(5 Stations, 2022-2025)"] --> B["Schema & Bounds Validator\n(src/aqi_ml/data/validation.py)"]
    B --> C["Chronological Split\nTrain: 2022-2024 | Test: 2025"]
    C --> D["Sklearn Pipeline\nFeature Engineering + Imputation + Scaling"]
    D --> E["5-Fold TimeSeriesSplit CV\nRidge | RF | GBR | Tuned HGB"]
    E --> F["Champion Model\n(models/aqi_pipeline.joblib)"]
    F --> G["Test Evaluation & Permutation Attribution\n(reports/evaluation_summary.json)"]
    G --> H["300-DPI Figures & Corporate PDF Report\n(reports/AQI_Prediction_Technical_Report.pdf)"]
```

---

## Key Capabilities & Engineering Design

- **EPA Breakpoint Compliance:** Implements US EPA piecewise-linear sub-index interpolation across all six criteria pollutants and standardized 6-tier public health risk classification ([`aqi_standard.py`](src/aqi_ml/data/aqi_standard.py)).
- **Leakage-Free Preprocessing:** Encapsulates cyclical calendar encodings, coarse particulate matter (`PM10 - PM2.5`), fine-to-coarse ratio (`PM2.5 / PM10`), atmospheric ventilation index, median imputation, scaling, and one-hot encoding inside a single serializable Scikit-learn `Pipeline` ([`preprocessing.py`](src/aqi_ml/features/preprocessing.py)).
- **Strict Chronological Evaluation:** Uses 5-fold `TimeSeriesSplit` cross-validation on 2022–2024 observations for model selection prior to single-pass evaluation on unseen 2025 telemetry ([`trainer.py`](src/aqi_ml/models/trainer.py)).
- **Model-Agnostic Attribution:** Quantifies driver importance via held-out test permutation importance at the raw sensor schema level and tracks dominant exceedance pollutants (`AQI > 100`) ([`evaluator.py`](src/aqi_ml/models/evaluator.py)).
- **Automated Reporting & CLI:** Produces publication-grade Matplotlib figures, a multi-page ReportLab PDF technical report, and supports single-observation and batch CSV inference via [`cli.py`](src/aqi_ml/cli.py).

---

## Visual Analytics & Model Results

### 1. Historical AQI Distribution & Health Risk Breakdown

Across `7,305` validated station-days (2022–2025), overall observations averaged `80.9 AQI` (median `79.2`), with `18.8%` of days exceeding the `100 AQI` unhealthy-for-sensitive-groups threshold.

![Historical Daily AQI Distribution and EPA Risk Category Share](reports/figures/01_aqi_distribution_and_risk_tiers.png)

### 2. Multi-Station & Seasonal Pollution Patterns

Industrial (`98.3` mean AQI, `42.3%` exceedance) and Urban Traffic (`93.5` mean AQI, `33.8%` exceedance) stations record substantially higher particulate burdens than Coastal Background (`58.8` mean AQI). Winter months average `85.4 AQI` compared to `79.1 AQI` in summer due to boundary-layer stagnation.

![Monthly Station AQI Trajectory and Seasonal Cycle](reports/figures/02_seasonal_and_station_trends.png)

### 3. Pollutant & Meteorological Correlation Matrix

`PM2.5` (`r = 0.961`) and `PM10` (`r = 0.854`) correlate strongly with AQI, whereas wind speed (`r = -0.501`) and precipitation (`r = -0.431`) reduce ambient concentrations via atmospheric dispersion and wet deposition.

![Pearson Correlation Matrix of Pollutants, Meteorology, and AQI](reports/figures/03_pollutant_correlation_heatmap.png)

### 4. Multi-Model Benchmark (5-Fold TimeSeriesSplit CV vs. 2025 Holdout)

| Model Family | 5-Fold CV RMSE | CV MAE | CV $R^2$ | Test RMSE | Test MAE | Test $R^2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Champion)** | **5.737** | **3.904** | **0.9402** | **5.086** | **3.693** | **0.9538** |
| HistGradientBoosting (Tuned) | 5.888 | 4.001 | 0.9366 | 5.253 | 3.750 | 0.9508 |
| Random Forest | 5.932 | 3.960 | 0.9356 | 5.325 | 3.754 | 0.9494 |
| Ridge Regression | 6.807 | 4.512 | 0.9162 | 6.339 | 4.392 | 0.9283 |

![Candidate Model Error and Explained Variance Comparison](reports/figures/04_model_comparison_metrics.png)

### 5. Held-Out 2025 Prediction Diagnostics & Risk Tier Accuracy

The champion `Gradient Boosting` pipeline achieves `R^2 = 0.9538`, `RMSE = 5.09`, `MAE = 3.69`, `92.77%` exact EPA health-risk category accuracy (`0.9267` weighted F1), and `100.0%` within-one-tier reliability.

![Actual vs Predicted AQI and Test Residual Distribution](reports/figures/05_actual_vs_predicted_and_residuals.png)

### 6. Pollutant Attribution & Exceedance Drivers

Test-set permutation importance confirms `PM2.5` (`+23.59` RMSE when permuted) as the dominant predictor, followed by `PM10` (`+1.87` RMSE), `O3` (`+1.55` RMSE), and `NO2` (`+0.60` RMSE). `PM2.5` is the responsible pollutant on `98.2%` of exceedance days (`AQI > 100`).

![Permutation Feature Importance and Dominant Exceedance Pollutants](reports/figures/06_permutation_feature_importance.png)

---

## Repository Structure

```text
aqi-prediction-platform/
├── .github/workflows/ci.yml              # GitHub Actions CI test pipeline
├── config/pipeline_config.json           # Chronological split, CV, and artifact paths
├── data/
│   ├── raw/air_quality_monitoring.csv    # Multi-station monitoring telemetry
│   └── processed/cleaned_air_quality.csv # Validated and sanitized dataset
├── docs/methodology.md                   # Mathematical & leakage-prevention specification
├── models/
│   ├── aqi_pipeline.joblib               # Serialized end-to-end Scikit-learn Pipeline
│   └── model_metadata.json               # Training run metadata & benchmark record
├── reports/
│   ├── figures/                          # 6 publication-grade 300-DPI PNG charts
│   ├── evaluation_summary.json           # Full metrics, correlations & attribution data
│   └── AQI_Prediction_Technical_Report.pdf
├── src/aqi_ml/
│   ├── data/                             # EPA standard, dataset builder, validator
│   ├── features/                         # Domain feature engineering & ColumnTransformer
│   ├── models/                           # Training, TimeSeriesSplit CV, evaluation
│   ├── reporting/                        # Matplotlib plots & ReportLab PDF builder
│   └── cli.py                            # CLI entrypoint
├── tests/                                # Unit & integration test suite
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Process to Execute

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/padmajaghute339-svg/aqi-prediction-platform.git
cd aqi-prediction-platform

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### 3. Execute the Full End-to-End Pipeline

Runs data validation, multi-model `TimeSeriesSplit` benchmarking, test evaluation, chart generation, and builds `reports/AQI_Prediction_Technical_Report.pdf`:

```bash
python -m aqi_ml.cli run-all
```

To run the pipeline against your own CSV matching the monitoring schema:

```bash
python -m aqi_ml.cli run-all --input-csv path/to/your_air_quality.csv
```

### 4. Run Single-Observation or Batch Inference

Single environmental observation:

```bash
python -m aqi_ml.cli predict \
  --pm25 68.5 --pm10 112.0 --no2 42.0 --so2 14.0 --co 1.4 --o3 38.0 \
  --temp 16.5 --humidity 72.0 --wind 1.8 --pressure 1018.0 --precip 0.0 \
  --station STN-TRK-02
```

Batch CSV inference:

```bash
python -m aqi_ml.cli predict-batch --input data/raw/air_quality_monitoring.csv --output reports/batch_predictions.csv
```
