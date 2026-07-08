# ML Domain

This directory contains all Machine Learning and Data Science code for the electricity load forecasting project.

## Structure

- **databricks/notebooks/** - Databricks notebooks for data ingestion, feature engineering, training
- **databricks/jobs/** - Databricks job configurations (future)
- **training/** - Training scripts and backtesting
- **feature_engineering/** - Feature engineering logic
- **models/** - Model registry, baseline models, artifact loading
- **data/** - Data loading and quality gates
- **monitoring/** - ML monitoring and drift detection
- **utils/** - ML utilities

## Usage

This code is primarily executed in Databricks environments or as training scripts.

## 🕸️ Codebase Architecture (Graphify Insights)

Based on our Graphify Knowledge Graph report:
- **`DriftMonitor`** and **`RetrainPolicy`** (in `monitoring/`) are highly central "God Nodes" across the codebase, managing ML drift and deciding when to trigger model retraining.
- **`ActualLoadRecord`** connects the ML domain back into the data infrastructure, feeding real-time truth data for the monitoring community.
