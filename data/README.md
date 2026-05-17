# Data Directory Documentation

This folder stores datasets and model artifacts used by the electricity forecasting workflow.

## Key Files

1. electricity_model_gb.pkl
- Primary trained artifact loaded by backend/ml/artifact_loader.py.

2. electricity_model_gb_quantiles.pkl
- Quantile pack used for uncertainty bands.

3. real_training_data.csv
- Main training dataset (real TEPCO demand joined with weather features).

4. Generated_* CSV files
- Synthetic fallback datasets for constrained environments and testing.

## Current Runtime Notes

- The app does not rely on automated drift schedulers in the current POC path.
- Forecast requests run through electricity service + ForecastPipeline + minimal LangGraph orchestration.
- Lag feature hydration is handled at inference by backend/ml/lag_hydration.py.

