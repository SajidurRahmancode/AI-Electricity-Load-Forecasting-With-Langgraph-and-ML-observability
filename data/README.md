# Data Directory Documentation

This folder stores datasets and trained model artifacts used by the application.

## Folder Structure

```text
data/
├── electricity_model_rf.pkl
├── electricity_load_model_v2.pkl
├── electricity_load_model_v2_quantiles.pkl
├── electricity_model_rf_quantiles.pkl
├── weather_model_rf.pkl
├── Generated_electricity_load_japan_past365days.csv
├── Generated_electricity_load_japan_past365days_much_more_reduced.csv
├── Generated_electricity_load_japan_past365days_reduced.csv
└── Generated_electricity_load_japan_synthetic_multiyear.csv
```

## Description of Each Folder and File

### Root Folder

- `data/`: Central storage for weather/electricity datasets, trained ML models.

### Model Artifact Files

- `electricity_model_rf.pkl`: RandomForest electricity prediction model artifact used as the primary electricity model.
- `electricity_load_model_v2.pkl`: Canary RandomForest electricity model artifact used for side-by-side evaluation.
- `electricity_load_model_v2_quantiles.pkl`: Quantile regression pack for the canary model (uncertainty bands).
- `electricity_model_rf_quantiles.pkl`: Quantile regression pack for the primary RF model (uncertainty bands).
- `weather_model_rf.pkl`: RandomForest weather model artifact used by statistical/RF weather baseline logic.

### Dataset Files

- `Generated_electricity_load_japan_past365days.csv`: Full synthetic Japan dataset for the past 365 days with weather + load fields.
- `Generated_electricity_load_japan_past365days_reduced.csv`: Reduced-size version of the 365-day dataset for lighter local/testing use.
- `Generated_electricity_load_japan_past365days_much_more_reduced.csv`: Very compact dataset used to reduce startup memory/time in constrained environments.
- `Generated_electricity_load_japan_synthetic_multiyear.csv`: Multi-year synthetic historical dataset used for broader model training experiments.

## Notes

- **Artifact pinning**: `train_electricity_model.py` includes `_check_artifact_pin()` which prevents automated retrains from overwriting a promoted artifact with a worse model (compared on MAE). Use `--force-overwrite` to bypass intentionally.
- If models are retrained, the corresponding `.pkl` files in this folder should be replaced with new artifacts.
