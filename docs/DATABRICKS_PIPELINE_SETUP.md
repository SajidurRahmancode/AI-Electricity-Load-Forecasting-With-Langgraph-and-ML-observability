# Databricks ETL Pipeline Setup for AI Electricity Load Forecasting

## Overview

This document describes the complete Databricks ETL pipeline for the AI Electricity Load Forecasting project with LangGraph and ML observability.

**Project Repository**: [AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability](https://dbc-a7d1fef9-bb47.cloud.databricks.com/browse/folders/3825790082282249)

## Architecture

```mermaid
flowchart TD
    A[TEPCO Data Source] -->|Raw CSVs| B[01_TEPCO_Data_Ingestion]
    C[JMA Weather API] -->|Real-time Scraping| D[02_JMA_Weather_Scraping]
    B -->|Delta Table| E[03_Feature_Engineering]
    D -->|Delta Table| E
    E -->|Feature Table| F[04_Model_Training]
    F -->|MLflow Model| G[05_Model_Serving_Setup]
    G -->|REST API| H[Model Serving Endpoint]
    F -.->|Metrics & Artifacts| I[MLflow Tracking]
    F -.->|Registered Model| J[Unity Catalog Model Registry]
```

## Pipeline Components

### 1. Data Ingestion - TEPCO Load Data
**Notebook**: `01_TEPCO_Data_Ingestion`

**Purpose**: Ingest Tokyo Electric Power Company (TEPCO) electricity load data into Unity Catalog Delta tables.

**Data Source**: 
- [TEPCO Past Load Data](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
- Historical half-hourly electricity consumption data

**Outputs**:
- **Table**: `main.electricity_forecasting.tepco_load_raw`
- **Partitioning**: By year and month
- **Features**: Datetime, Real_Used_Volume (MW), calendar features, data quality flags

**Key Features**:
- Parses shift-jis encoded CSV files
- Converts units (10k kW → MW)
- Adds calendar features (day of week, season, holidays)
- Data validation and quality checks

---

### 2. Weather Data Scraping - JMA Forecasts
**Notebook**: `02_JMA_Weather_Scraping`

**Purpose**: Scrape weather forecast data from Japan Meteorological Agency (JMA) official API.

**Data Source**: 
- [JMA Weather API](https://www.jma.go.jp/bosai/forecast/)
- Real-time weather forecasts for 10 major prefectures

**Outputs**:
- **Table**: `main.electricity_forecasting.jma_weather_forecasts`
- **Partitioning**: By prefecture and forecast_date
- **Features**: Temperature, precipitation probability, weather codes, weather categories

**Prefectures Covered**:
- Tokyo, Osaka, Hokkaido, Aichi, Fukuoka, Okinawa, Miyagi, Hiroshima, Kyoto, Kanagawa

**Key Features**:
- REST API scraping with rate limiting
- Weather code mapping (100+ codes to categories)
- Temporal features (hour, day of week)
- Data quality validation

---

### 3. Feature Engineering
**Notebook**: `03_Feature_Engineering`

**Purpose**: Combine TEPCO load data with JMA weather data and engineer features for ML model training.

**Inputs**:
- `main.electricity_forecasting.tepco_load_raw`
- `main.electricity_forecasting.jma_weather_forecasts`

**Outputs**:
- **Table**: `main.electricity_forecasting.features_for_training`
- **Partitioning**: By year and month

**Feature Categories**:

1. **Lag Features** (Causal Features)
   - `load_lag_1h`: Load 1 hour ago
   - `load_lag_24h`: Load 24 hours ago (same hour yesterday)
   - `load_lag_48h`: Load 48 hours ago
   - `load_lag_168h`: Load 1 week ago

2. **Rolling Statistics**
   - `load_rolling_mean_7d`: 7-day rolling mean
   - `load_rolling_mean_14d`: 14-day rolling mean
   - `load_rolling_mean_30d`: 30-day rolling mean
   - `load_rolling_std_7d`: 7-day rolling standard deviation
   - `load_rolling_std_14d`: 14-day rolling standard deviation

3. **Calendar Features**
   - Hour, day of week, month, season
   - Weekend indicator
   - Cyclical encoding (sin/cos transforms)

4. **Weather Features**
   - Temperature, precipitation probability
   - Weather codes and categories
   - Weather indicators (sunny, cloudy, rainy)
   - High precipitation risk flag

5. **Interaction Features**
   - Temperature × Hour
   - Temperature × Weekend

**Key Design Principles**:
- **Causal**: All lag features use past data only (no data leakage)
- **Temporal Consistency**: Features maintain time series ordering
- **Null Handling**: Remove initial periods where lag features are unavailable

---

### 4. Model Training with MLflow
**Notebook**: `04_Model_Training`

**Purpose**: Train a GradientBoosting Regressor with MLflow tracking and register to Unity Catalog Model Registry.

**Input**:
- `main.electricity_forecasting.features_for_training`

**Outputs**:
- **Registered Model**: `main.electricity_forecasting.electricity_load_model`
- **Model Alias**: `champion` (production-ready)
- **MLflow Artifacts**: Model pipeline, feature importances, metrics

**Model Configuration**:
```python
GradientBoostingRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)
```

**Pipeline Components**:
1. **Preprocessing**: StandardScaler for numeric features
2. **Model**: GradientBoosting Regressor

**Train/Test Split**:
- **Method**: Temporal split (80/20)
- **Train**: First 80% of chronological data
- **Test**: Last 20% of chronological data

**Metrics Tracked**:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

**MLflow Tracking**:
- All hyperparameters logged
- Train and test metrics logged
- Feature importance logged
- Model signature inferred
- Model registered to Unity Catalog

**Model Registry**:
- Registered to Unity Catalog Model Registry
- Version control with semantic versioning
- Alias `champion` set for production deployment

---

### 5. Model Serving Endpoint Setup
**Notebook**: `05_Model_Serving_Setup`

**Purpose**: Deploy the trained model as a real-time Model Serving endpoint.

**Endpoint Configuration**:
- **Name**: `electricity-load-forecast-endpoint`
- **Model**: `main.electricity_forecasting.electricity_load_model@champion`
- **Workload Size**: Small (with scale-to-zero)
- **Traffic**: 100% to champion model

**API Usage**:
```python
import requests

url = "https://<workspace-url>/serving-endpoints/electricity-load-forecast-endpoint/invocations"

input_data = {
    "dataframe_records": [
        {
            "load_lag_1h": 30000.0,
            "temperature": 25.0,
            "hour": 14,
            # ... other features
        }
    ]
}

response = requests.post(url, headers=headers, json=input_data)
predictions = response.json()["predictions"]
```

**Features**:
- Real-time inference (<100ms latency)
- Auto-scaling (scales to zero when idle)
- Built-in monitoring and logging
- Version control and A/B testing support

---

## Orchestration Job

**Job Name**: `Electricity Load Forecasting - ETL Pipeline`

**Schedule**: Daily at 2:00 AM (for periodic retraining with fresh data)

**Task Sequence**:

1. **ingest_tepco_data**
   - Notebook: `01_TEPCO_Data_Ingestion`
   - Duration: ~5 minutes
   - Action: Ingest latest TEPCO data

2. **scrape_jma_weather** (depends on: ingest_tepco_data)
   - Notebook: `02_JMA_Weather_Scraping`
   - Duration: ~3 minutes
   - Action: Scrape latest JMA weather forecasts

3. **feature_engineering** (depends on: scrape_jma_weather)
   - Notebook: `03_Feature_Engineering`
   - Duration: ~10 minutes
   - Action: Generate features from raw data

4. **train_model** (depends on: feature_engineering)
   - Notebook: `04_Model_Training`
   - Duration: ~15 minutes
   - Action: Train model and register to Model Registry

5. **setup_serving** (depends on: train_model)
   - Notebook: `05_Model_Serving_Setup`
   - Duration: ~10 minutes
   - Action: Update Model Serving endpoint with new model

**Total Pipeline Duration**: ~45 minutes

**Job Settings**:
- Max concurrent runs: 1 (prevent overlapping runs)
- Timeout: 2 hours
- Retry on failure: 1 retry
- Email notifications on failure
- Compute: Serverless or small job cluster

---

## Unity Catalog Schema

**Catalog**: `main`  
**Schema**: `electricity_forecasting`

### Tables

| Table Name | Type | Description | Partitioning |
|------------|------|-------------|-------------|
| `tepco_load_raw` | Delta | Raw TEPCO electricity load data | year, month |
| `jma_weather_forecasts` | Delta | JMA weather forecast data | prefecture, forecast_date |
| `features_for_training` | Delta | Engineered features for ML training | year, month |

### Models

| Model Name | Type | Version Control | Serving |
|------------|------|-----------------|----------|
| `electricity_load_model` | sklearn Pipeline | Unity Catalog | Model Serving Endpoint |

**Model Aliases**:
- `champion`: Production-ready model (latest promoted version)
- `challenger`: New model being evaluated (optional)

---

## Data Flow

### Batch Pipeline (Daily)
```
TEPCO CSVs → Delta (tepco_load_raw)
                     ↓
JMA API → Delta (jma_weather_forecasts)
                     ↓
           JOIN + Feature Engineering
                     ↓
         Delta (features_for_training)
                     ↓
              Model Training
                     ↓
         MLflow → Model Registry
                     ↓
           Model Serving Update
```

### Real-time Inference
```
Client Request → Model Serving Endpoint
                        ↓
                  Model Inference
                        ↓
                 Prediction Response
                        ↓
              (Logged to Inference Table)
```

---

## Integration with Existing FastAPI Application

Your existing FastAPI application can integrate with this Databricks pipeline:

### Option 1: Use Model Serving Endpoint
```python
# In backend/services/electricity_model_service.py
import requests

class ElectricityModelService:
    def __init__(self):
        self.endpoint_url = "https://<workspace>/serving-endpoints/electricity-load-forecast-endpoint/invocations"
        self.token = os.getenv("DATABRICKS_TOKEN")
    
    def predict(self, features: dict) -> float:
        headers = {"Authorization": f"Bearer {self.token}"}
        response = requests.post(
            self.endpoint_url,
            headers=headers,
            json={"dataframe_records": [features]}
        )
        return response.json()["predictions"][0]
```

### Option 2: Query Delta Tables Directly
```python
# In backend/ml/data_loader.py
from databricks import sql

def get_latest_features():
    with sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN")
    ) as connection:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT * FROM main.electricity_forecasting.features_for_training
            ORDER BY Datetime DESC
            LIMIT 1
        """)
        return cursor.fetchone()
```

---

## Monitoring and Observability

### MLflow Tracking
- **Experiment**: `/Users/ra660059@gmail.com/electricity-load-forecasting`
- **Metrics**: MAE, RMSE, R², MAPE
- **Artifacts**: Model pipeline, feature importances, training curves

### Model Registry
- **Location**: Unity Catalog (`main.electricity_forecasting.electricity_load_model`)
- **Versioning**: Automatic version increment on each registration
- **Aliases**: `champion`, `challenger`
- **Lineage**: Full lineage tracking from data to model

### Model Serving Metrics
- Request count and latency
- Error rates and types
- Model version served
- Input/output distributions

### Delta Table Monitoring
- Data quality metrics (null counts, value ranges)
- Partition sizes and row counts
- Table optimization metrics (file sizes, compaction)

---

## Deployment Checklist

### Initial Setup
- [ ] Run `01_TEPCO_Data_Ingestion` to populate initial data
- [ ] Run `02_JMA_Weather_Scraping` to fetch weather data
- [ ] Run `03_Feature_Engineering` to create feature table
- [ ] Run `04_Model_Training` to train first model
- [ ] Run `05_Model_Serving_Setup` to deploy endpoint
- [ ] Configure orchestration job with schedule

### Validation
- [ ] Verify Delta tables are populated and partitioned correctly
- [ ] Check MLflow experiment has successful runs
- [ ] Confirm model is registered in Unity Catalog
- [ ] Test Model Serving endpoint with sample requests
- [ ] Validate job runs successfully end-to-end

### Integration
- [ ] Update FastAPI app to use Databricks endpoint
- [ ] Set up Databricks credentials in FastAPI environment
- [ ] Test FastAPI integration with Model Serving
- [ ] Configure monitoring and alerting
- [ ] Document API usage and features

---

## Maintenance and Operations

### Daily Operations
- Monitor job run status (daily 2:00 AM)
- Check data quality metrics
- Review model performance metrics
- Monitor Model Serving endpoint health

### Weekly Review
- Review model performance trends (MAE, RMSE over time)
- Check for data drift in features
- Analyze feature importance changes
- Review endpoint latency and throughput

### Monthly Maintenance
- Optimize Delta tables (`OPTIMIZE`, `VACUUM`)
- Review and archive old MLflow runs
- Update model thresholds if needed
- Review and update feature engineering logic

### Incident Response
- **Job Failure**: Check notebook logs, verify data sources
- **Model Performance Degradation**: Investigate data drift, retrain model
- **Endpoint Downtime**: Check serving endpoint status, rollback if needed
- **Data Quality Issues**: Validate data sources, check ingestion logic

---

## Performance Optimization

### Delta Table Optimization
```sql
-- Optimize tables for query performance
OPTIMIZE main.electricity_forecasting.tepco_load_raw;
OPTIMIZE main.electricity_forecasting.jma_weather_forecasts;
OPTIMIZE main.electricity_forecasting.features_for_training;

-- Enable auto-optimization
ALTER TABLE main.electricity_forecasting.features_for_training
SET TBLPROPERTIES (
  'delta.autoOptimize.optimizeWrite' = 'true',
  'delta.autoOptimize.autoCompact' = 'true'
);

-- Clean up old files (retention: 7 days)
VACUUM main.electricity_forecasting.features_for_training RETAIN 168 HOURS;
```

### Model Serving Optimization
- Use appropriate workload size (Small for <100 req/sec)
- Enable scale-to-zero for cost optimization
- Configure traffic split for A/B testing
- Monitor and adjust based on usage patterns

---

## Cost Optimization

### Compute Costs
- Use serverless compute for notebooks (auto-scaling)
- Enable scale-to-zero for Model Serving endpoint
- Schedule jobs during off-peak hours
- Use spot instances for training workloads

### Storage Costs
- Regular `VACUUM` operations to clean up old files
- Partition pruning in queries (filter by year/month)
- Archive old data to lower-cost storage
- Use Delta table compression

### Estimated Monthly Costs
- **Compute**: ~$50-100 (serverless + small endpoint)
- **Storage**: ~$10-20 (Delta tables + MLflow artifacts)
- **Total**: ~$60-120/month

---

## Troubleshooting

### Common Issues

**Issue**: TEPCO data file not found  
**Solution**: Verify file path in notebook, check workspace file upload

**Issue**: JMA API scraping fails  
**Solution**: Check API connectivity, verify prefecture codes, respect rate limits

**Issue**: Feature engineering produces nulls  
**Solution**: Verify data coverage, check lag window sizes, ensure sufficient history

**Issue**: Model training fails with low accuracy  
**Solution**: Check feature distribution, validate train/test split, tune hyperparameters

**Issue**: Model Serving endpoint not ready  
**Solution**: Check endpoint logs, verify model registration, ensure compute resources

---

## Next Steps

1. **Enhanced Feature Engineering**
   - Add holiday indicators (Japanese national holidays)
   - Include economic indicators (stock market, industrial production)
   - Add spatial features (regional electricity sharing)

2. **Advanced Models**
   - Experiment with XGBoost, LightGBM
   - Try ensemble methods (stacking, blending)
   - Implement quantile regression for prediction intervals

3. **Real-time Enhancements**
   - Streaming data ingestion with Structured Streaming
   - Real-time feature computation
   - Online model updates

4. **Monitoring Improvements**
   - Set up drift detection (data and model drift)
   - Implement automated retraining triggers
   - Add performance alerting (email/Slack notifications)

5. **Integration Extensions**
   - Integrate with LangGraph orchestration
   - Add WebSocket support for real-time updates
   - Build Grafana dashboards for monitoring

---

## Resources

### Documentation
- [Databricks Delta Lake](https://docs.databricks.com/delta/index.html)
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
- [Databricks Model Serving](https://docs.databricks.com/machine-learning/model-serving/index.html)
- [Unity Catalog](https://docs.databricks.com/data-governance/unity-catalog/index.html)

### Data Sources
- [TEPCO Past Load Data](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
- [JMA Weather Data](https://www.jma.go.jp/bosai/forecast/)

### Repository
- [Project Repository](https://dbc-a7d1fef9-bb47.cloud.databricks.com/browse/folders/3825790082282249)

---

## Contact and Support

For questions or issues with this pipeline:
1. Check the troubleshooting section above
2. Review notebook logs for error details
3. Consult Databricks documentation
4. Contact the data engineering team

---

**Last Updated**: June 20, 2026  
**Version**: 1.0  
**Maintainer**: Data Science Team