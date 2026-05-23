# Data Directory Documentation

This folder stores datasets and model artifacts used by the electricity forecasting workflow.

## Key Files

1. electricity_model_gb.pkl
- Primary trained artifact loaded by backend/ml/artifact_loader.py.

2. electricity_model_gb_quantiles.pkl
- Quantile pack used for uncertainty bands.

3. tepco_real_multiyear.csv
- Main training dataset. Built by parsing years of raw TEPCO demand data from 2022-2024 and joining with deterministic synthetic weather features. Model achieves ~90.5% R2 on this dataset.

## Current Runtime Notes

- The app does not rely on automated drift schedulers in the current POC path.
- Forecast requests run through electricity service + ForecastPipeline + minimal LangGraph orchestration.
- Lag feature hydration is handled at inference by backend/ml/lag_hydration.py.

