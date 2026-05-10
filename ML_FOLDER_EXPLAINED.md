# ML Folder Explained (Current)

Path: backend/ml/

This folder contains model-loading, feature construction, lag hydration, and training helpers used by electricity forecasting.

## Module Map

- artifact_loader.py
  - Loads model artifacts from disk in a thread-safe way.

- data_loader.py
  - Training-data loader utilities.

- diurnal_profile.py
  - Lightweight diurnal profile cache and multiplier helper.
  - Includes reset_cache() used by tests.

- electricity_feature_rows.py
  - Builds single-row inference feature frames.
  - Supports optional lag/rolling feature kwargs used by hydration.

- event_detector.py
  - Calendar/event feature helpers.

- feature_engineering.py
  - Training-time feature generation, including lag/rolling features.
  - Uses causal rolling windows for target-derived features.

- import_tepco_historical.py
  - TEPCO ingestion/build helpers for historical datasets.

- lag_hydration.py
  - Inference-time lag feature hydration.
  - Resolves required lag/rolling fields from recent history or deterministic fallback.

- model_registry.py
  - Region slug normalization utilities.

- synthetic_weather.py
  - Deterministic daily weather generation for forecast requests.

- training_utils.py
  - Training pipeline helpers, metrics, and optional diurnal profile generation.

## Inference Flow (Current)

```text
request payload
  -> ElectricityModelService.predict(...)
  -> lag_hydration.hydrate_load_lag_features(...)
  -> electricity_feature_rows.build_feature_row(...)
  -> artifact_loader loaded pipeline predicts MW
  -> service response with uncertainty + degraded metadata
```

## Why lag_hydration and diurnal_profile exist now

Both modules were restored/kept as compatibility anchors for:

- import path stability in tests and legacy aliases
- deterministic fallback behavior
- explicit lag/rolling feature handling during inference

## Testing References

- test_electricity_lag_hydration.py
- test_feature_engineering_lag_rolling.py
- test_electricity_fallback_contract.py
- test_forecast_pipeline.py

These tests are currently green in the full-suite run.
