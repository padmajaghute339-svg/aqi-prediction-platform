# Technical Methodology: Urban AQI Prediction System

## 1. Objective & Scope

This system models daily Air Quality Index (AQI) values from multi-station environmental sensor telemetry (particulate matter, gaseous pollutants, and meteorology), identifies primary drivers of air quality degradation, and maps predicted AQI levels into actionable public health risk categories.

## 2. AQI Standard & Sub-Index Formulation

Reference AQI values follow the US EPA piecewise-linear sub-index specification:

$$
I_p = \frac{I_{\text{Hi}} - I_{\text{Lo}}}{BP_{\text{Hi}} - BP_{\text{Lo}}} (C_p - BP_{\text{Lo}}) + I_{\text{Lo}}
$$

where $C_p$ is the concentration of pollutant $p$, $[BP_{\text{Lo}}, BP_{\text{Hi}}]$ is the concentration bracket enclosing $C_p$, and $[I_{\text{Lo}}, I_{\text{Hi}}]$ is the corresponding AQI bracket. The overall AQI is the maximum sub-index across all monitored criteria pollutants (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`), and the pollutant achieving that maximum is logged as the dominant pollutant.

## 3. Telemetry Characteristics & Leakage Prevention

To mirror field monitoring deployments without trivial lookup-table leakage:

- Observed pollutant channels include sensor-level multiplicative measurement uncertainty and ~2.5% channel dropouts (`NaN`).
- All preprocessing (cyclical date extraction, atmospheric ratio engineering, median imputation, scaling, and one-hot encoding) is encapsulated inside a single Scikit-learn `Pipeline`.
- Train/test partitioning is strictly chronological (`2022-2024` training and 5-fold `TimeSeriesSplit` cross-validation; `2025` held-out test set).
- Model selection relies exclusively on cross-validation RMSE on the training window prior to single-pass evaluation on 2025 holdout observations.

## 4. Model Attribution & Risk Stratification

- **Feature Attribution:** Computed using model-agnostic `permutation_importance` on the held-out 2025 test set at the raw input schema level, avoiding split-frequency bias present in tree MDI metrics.
- **Health Risk Mapping:** Continuous predictions are mapped into the six standard EPA risk tiers (`Good`, `Moderate`, `Unhealthy for Sensitive Groups`, `Unhealthy`, `Very Unhealthy`, `Hazardous`) and evaluated via exact accuracy, macro/weighted F1, and within-one-tier tolerance.
