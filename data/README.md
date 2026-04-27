# Data Directory Documentation

This folder stores datasets and trained model artifacts used by the application.

## Folder Structure

```text
data/
├── electricity_model_rf.pkl              # Production electricity model (GradientBoosting, real TEPCO data)
├── electricity_model_rf_quantiles.pkl    # Quantile pack for uncertainty bands (P10/P50/P90)
├── weather_model_rf.pkl                  # RandomForest weather baseline model
├── real_training_data.csv                # 35,496-row real TEPCO demand + Open-Meteo weather dataset
├── diurnal_profile.json                  # Hourly demand shape used by synthetic fallback
├── Generated_electricity_load_japan_past365days.csv
├── Generated_electricity_load_japan_past365days_reduced.csv
├── Generated_electricity_load_japan_past365days_much_more_reduced.csv
├── Generated_electricity_load_japan_synthetic_multiyear.csv
├── old_model/                            # Archived previous production model
│   ├── electricity_model_rf.pkl          # Old RandomForest on synthetic data (38 MB)
│   └── electricity_model_rf_quantiles.pkl
├── jma_raw/                              # Cached JMA weather HTML pages
├── open_meteo_cache/                     # Open-Meteo historical weather cache
└── tepco_raw/                            # Raw TEPCO daily demand CSVs (YYYYMMDD_power_usage.csv)
```

## Model Artifact Files

- `electricity_model_rf.pkl`: **Production electricity model** — GradientBoosting trained on real TEPCO demand + Open-Meteo weather data (R²=0.9903, MAPE=1.53%, 21 forward features, 619 KB). Deployed 2026-04-19, replacing the earlier RandomForest synthetic model.
- `electricity_model_rf_quantiles.pkl`: Quantile regression pack (P10/P50/P90) for the production model, used for uncertainty bands in forecasts.
- `weather_model_rf.pkl`: RandomForest weather model artifact used by statistical/RF weather baseline logic.

## Dataset Files

- `real_training_data.csv`: 35,496-row dataset built from real TEPCO hourly demand (2023-04 → 2025-04) joined with Open-Meteo historical weather for Tokyo. This is the primary training dataset for the production model.
- `Generated_electricity_load_japan_past365days.csv`: Full synthetic Japan dataset for the past 365 days with weather + load fields. Used as fallback for tests when `real_training_data.csv` is unavailable.
- `Generated_electricity_load_japan_past365days_reduced.csv`: Reduced-size version of the 365-day dataset for lighter local/testing use.
- `Generated_electricity_load_japan_past365days_much_more_reduced.csv`: Very compact dataset used to reduce startup memory/time in constrained environments.
- `Generated_electricity_load_japan_synthetic_multiyear.csv`: Multi-year synthetic historical dataset used for broader model training experiments.

## Archived Model

The `old_model/` folder contains the previous production model archived on 2026-04-19:

- `old_model/electricity_model_rf.pkl`: RandomForest trained on synthetic data (R²=0.9215, MAPE=2.77%, ~1,100 MW scale, 38 MB).
- `old_model/electricity_model_rf_quantiles.pkl`: Corresponding quantile pack.

## Data Lifecycle

```mermaid
flowchart TD
    subgraph Scraping["Scheduled Scraping (APScheduler)"]
        T["TEPCO actual-load fetch (every 6h)"] --> DB1[(ActualLoadRecord)]
        J["JMA weather scrape (every 30min)"] --> DB2[(JMAScraperLog)]
    end

    subgraph ETL["ETL — build_real_training_csv()"]
        DB1 --> E[Join load + weather by date]
        DB2 --> E
        E --> CSV["real_training_data.csv"]
    end

    subgraph Training["Drift-Triggered Retrain"]
        DRIFT["Drift detection (every 60min)"] -->|Breaches + cooldown| ETL
        CSV --> TRAIN["GradientBoosting train()"]
        FALLBACK["Generated_*.csv (synthetic)"] -.->|Fallback if ETL skips| TRAIN
        TRAIN --> QG[Quality gates + backtesting]
        QG --> PIN{Artifact pin — MAE check}
        PIN -->|Pass| PKL["electricity_model_rf.pkl"]
        PIN -->|Fail| REJECT[Reject — keep current model]
    end

    PKL --> SERVE["Production inference"]
```

## Notes

- **Artifact pinning**: `train_electricity_model.py` includes `_check_artifact_pin()` which prevents automated retrains from overwriting a promoted artifact with a worse model (compared on MAE). Use `--force-overwrite` to bypass intentionally.
- **ETL-before-retrain**: When drift detection triggers a retrain, `build_real_training_csv()` rebuilds `real_training_data.csv` from the latest `ActualLoadRecord` + `JMAScraperLog` rows in the database before training begins. If the DB has fewer than 168 records (1 week), the ETL is skipped and the existing CSV is used as fallback.
- **Scale change**: The production model predicts at real Tokyo demand scale (~18,500–59,300 MW) vs the old synthetic scale (~1,100 MW). Test thresholds in `test_electricity_model.py` reflect the real-data scale.
- If models are retrained, the corresponding `.pkl` files in this folder should be replaced with new artifacts.
