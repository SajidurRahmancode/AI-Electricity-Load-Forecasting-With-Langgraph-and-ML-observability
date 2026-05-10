# Data Directory Documentation

This folder stores datasets and model artifacts used by the electricity forecasting workflow.

## Structure

```text
data/
+-- electricity_model_gb.pkl
+-- electricity_model_rf_quantiles.pkl
+-- real_training_data.csv
+-- diurnal_profile.json
+-- Generated_electricity_load_japan_past365days.csv
+-- Generated_electricity_load_japan_past365days_reduced.csv
+-- Generated_electricity_load_japan_past365days_much_more_reduced.csv
+-- Generated_electricity_load_japan_synthetic_multiyear.csv
+-- old_model/
+-- open_meteo_cache/
+-- tepco_raw/
```

## Key Files

1. electricity_model_gb.pkl
- Primary trained artifact loaded by backend/ml/artifact_loader.py.

2. electricity_model_rf_quantiles.pkl
- Quantile pack used for uncertainty bands.

3. real_training_data.csv
- Main training dataset (real TEPCO demand joined with weather features).

4. diurnal_profile.json
- Optional hourly shape profile used by backend/ml/diurnal_profile.py.

5. Generated_* CSV files
- Synthetic fallback datasets for constrained environments and testing.

## Current Runtime Notes

- The app does not rely on automated drift schedulers in the current POC path.
- Forecast requests run through electricity service + ForecastPipeline + minimal LangGraph orchestration.
- Lag feature hydration is handled at inference by backend/ml/lag_hydration.py.

## Artifact Refresh Workflow

```mermaid
flowchart TD
    A[Collect/prepare training data] --> B[build_features in backend/ml/feature_engineering.py]
    B --> C[Train artifact via train_electricity_model.py]
    C --> D[Write electricity_model_gb.pkl]
    D --> E[Serve via ElectricityModelService]
```

## Operational Guidance

- Keep production artifact and quantile pack in sync after retraining.
- Preserve old_model/ snapshots when replacing production artifacts.
- If forecasts degrade unexpectedly, verify artifact load status via GET /api/electricity/model-status.
