# Testing Guide - AI Electricity Load Forecasting Pipeline

## Overview

This guide covers comprehensive testing of the Databricks ETL pipeline for electricity load forecasting.

## Test Notebook

**Location**: `00_End_to_End_Pipeline_Test`

This notebook performs a complete end-to-end test using synthetic data to validate all pipeline components without requiring external data files.

---

## What's Being Tested

### 1. ✅ Schema Creation
**Test**: Create Unity Catalog schema `main.electricity_forecasting`

**Expected Result**:
- Schema created successfully
- No permission errors

**Validation**:
```sql
SHOW SCHEMAS IN main LIKE 'electricity_forecasting';
```

---

### 2. ✅ TEPCO Data Ingestion
**Test**: Generate and ingest 90 days of synthetic electricity load data

**Expected Result**:
- 4,320 records created (90 days × 48 half-hourly measurements)
- Delta table `main.electricity_forecasting.tepco_load_raw` created
- Partitioned by year and month
- Realistic load patterns (25,000-35,000 MW range)

**Validation**:
```sql
SELECT 
  COUNT(*) as total_records,
  MIN(Real_Used_Volume) as min_load,
  MAX(Real_Used_Volume) as max_load,
  AVG(Real_Used_Volume) as avg_load
FROM main.electricity_forecasting.tepco_load_raw;
```

**Success Criteria**:
- Row count: ~4,320
- Load values: 20,000-40,000 MW
- No NULL values in Real_Used_Volume

---

### 3. ✅ Weather Data Generation
**Test**: Generate synthetic JMA weather forecasts

**Expected Result**:
- 90 weather records (one per day)
- Delta table `main.electricity_forecasting.jma_weather_forecasts` created
- Temperature, precipitation, weather codes populated

**Validation**:
```sql
SELECT 
  COUNT(*) as total_records,
  COUNT(DISTINCT weather_category) as weather_types,
  AVG(temperature) as avg_temp
FROM main.electricity_forecasting.jma_weather_forecasts;
```

**Success Criteria**:
- Row count: 90
- Weather types: 3 (Sunny, Cloudy, Rainy)
- Temperature: 5-30°C range

---

### 4. ✅ Feature Engineering
**Test**: Create engineered features from raw data

**Expected Result**:
- Lag features created (1h, 24h, 48h, 168h)
- Rolling statistics created (7d, 14d mean/std)
- Time-based features (sin/cos encodings)
- Weather indicators (is_sunny, is_cloudy, is_rainy)
- Interaction features (temp_x_hour, temp_x_weekend)
- Delta table `main.electricity_forecasting.features_for_training` created
- NULL lag records filtered out

**Validation**:
```sql
SELECT 
  COUNT(*) as total_records,
  COUNT(DISTINCT date) as unique_dates,
  SUM(CASE WHEN load_lag_1h IS NULL THEN 1 ELSE 0 END) as null_lags
FROM main.electricity_forecasting.features_for_training;
```

**Success Criteria**:
- Row count: ~3,500-4,000 (after filtering initial lag nulls)
- Zero NULL lags
- All feature columns present

---

### 5. ✅ Model Training with MLflow
**Test**: Train GradientBoosting model and track with MLflow

**Expected Result**:
- Model trained successfully
- Train/test split (80/20)
- Metrics logged: MAE, RMSE, R²
- MLflow run created in experiment `/Users/ra660059@gmail.com/electricity-load-forecasting-test`
- Model artifact saved

**Validation**:
- Check MLflow experiment UI
- Verify run appears with metrics
- Check model artifacts are logged

**Success Criteria**:
- MAE < 2000 MW (on synthetic data)
- RMSE < 3000 MW
- R² > 0.80
- Run completes without errors

---

### 6. ✅ Model Registration
**Test**: Register model to Unity Catalog Model Registry

**Expected Result**:
- Model registered to `main.electricity_forecasting.electricity_load_model`
- Version 1 created
- Model accessible via model URI

**Validation**:
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
versions = client.search_model_versions("name='main.electricity_forecasting.electricity_load_model'")
print(f"Registered versions: {len(versions)}")
```

**Success Criteria**:
- At least 1 model version registered
- Model status: READY
- Model can be loaded

---

### 7. ✅ Predictions
**Test**: Load model and make predictions

**Expected Result**:
- Model loads successfully from registry
- Predictions complete without errors
- Prediction values are reasonable (20,000-40,000 MW)

**Validation**:
```python
import mlflow

model_uri = "models:/main.electricity_forecasting.electricity_load_model/1"
model = mlflow.sklearn.load_model(model_uri)

# Test prediction
test_features = {...}  # Sample features
prediction = model.predict([test_features])
print(f"Prediction: {prediction[0]} MW")
```

**Success Criteria**:
- Model loads without errors
- Predictions return numeric values
- Values in expected range

---

### 8. ✅ Table Validation
**Test**: Verify all Delta tables are created and populated

**Expected Result**:
- All 3 tables exist and have data
- Tables are queryable
- Partitions created correctly

**Validation**:
```sql
-- Check all tables
SELECT 'TEPCO Load' as table_name, COUNT(*) as row_count 
FROM main.electricity_forecasting.tepco_load_raw
UNION ALL
SELECT 'Weather' as table_name, COUNT(*) as row_count 
FROM main.electricity_forecasting.jma_weather_forecasts
UNION ALL
SELECT 'Features' as table_name, COUNT(*) as row_count 
FROM main.electricity_forecasting.features_for_training;

-- Check partitions
DESCRIBE DETAIL main.electricity_forecasting.tepco_load_raw;
```

**Success Criteria**:
- All tables have > 0 rows
- Tables partitioned correctly
- Tables optimized (check numFiles)

---

## Running the Test

### Option 1: Run Test Notebook

1. Open notebook: **`00_End_to_End_Pipeline_Test`**
2. Click **Run all**
3. Wait for all cells to complete (~5-10 minutes)
4. Review results in final cell

### Option 2: Run Individual Tests

You can run each numbered cell individually to test specific components.

---

## Expected Test Output

```
============================================================
✅ END-TO-END PIPELINE TEST COMPLETE!
============================================================

📊 Test Results:
   ✅ Schema: main.electricity_forecasting created
   ✅ TEPCO data: 4,320 records ingested
   ✅ Weather data: 90 records ingested
   ✅ Features: 3,984 records engineered
   ✅ Model: Trained with MAE=850.23 MW, R²=0.9234
   ✅ Model Registry: main.electricity_forecasting.electricity_load_model registered
   ✅ Predictions: Working correctly

📋 Tables Created:
   • main.electricity_forecasting.tepco_load_raw
   • main.electricity_forecasting.jma_weather_forecasts
   • main.electricity_forecasting.features_for_training

🚀 Pipeline Status: READY FOR PRODUCTION
```

---

## Test Failures and Troubleshooting

### Schema Creation Fails
**Error**: `Permission denied to create schema`

**Solution**: Check Unity Catalog permissions
```sql
SHOW GRANTS ON CATALOG main;
```
You need `USE CATALOG` and `CREATE SCHEMA` permissions.

---

### Table Write Fails
**Error**: `Cannot write to table`

**Solution**: Check schema permissions
```sql
SHOW GRANTS ON SCHEMA main.electricity_forecasting;
```
You need `USE SCHEMA` and `CREATE TABLE` permissions.

---

### Model Registration Fails
**Error**: `Model registry not accessible`

**Solution**: 
1. Verify Unity Catalog is enabled
2. Check model registry permissions
3. Ensure MLflow tracking URI is correct

---

### Low Model Accuracy
**Symptom**: R² < 0.7 or high MAE

**Solution**: This is normal for synthetic data testing. With real data, expect:
- MAE: 500-1500 MW
- RMSE: 800-2000 MW
- R²: 0.85-0.95

---

## Testing Real Data

Once synthetic tests pass, test with real data:

### 1. Upload TEPCO Data

1. Download TEPCO CSVs from [TEPCO website](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
2. Upload to workspace:
   ```
   /Users/ra660059@gmail.com/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability/data/
   ```
3. Run `01_TEPCO_Data_Ingestion` notebook

### 2. Test JMA Weather Scraping

1. Run `02_JMA_Weather_Scraping` notebook
2. Verify API connectivity
3. Check weather data is populated

### 3. Run Full Pipeline

1. Execute notebooks in sequence:
   - 01 → 02 → 03 → 04 → 05
2. Or trigger the orchestration job:
   ```bash
   databricks jobs run-now 515089516148662
   ```

---

## Testing Model Serving Endpoint

### Create Endpoint (from notebook)

Run notebook: `05_Model_Serving_Setup`

### Test Endpoint from Python

```python
import requests
import os

WORKSPACE_URL = "https://dbc-a7d1fef9-bb47.cloud.databricks.com"
ENDPOINT_NAME = "electricity-load-forecast-endpoint"
TOKEN = os.getenv("DATABRICKS_TOKEN")

url = f"{WORKSPACE_URL}/serving-endpoints/{ENDPOINT_NAME}/invocations"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

input_data = {
    "dataframe_records": [
        {
            "load_lag_1h": 30000.0,
            "load_lag_24h": 28000.0,
            "load_lag_48h": 29000.0,
            "load_rolling_mean_7d": 28500.0,
            "load_rolling_mean_14d": 28200.0,
            "hour": 14,
            "Is_Weekend": 0,
            "hour_sin": 0.5,
            "hour_cos": 0.866,
            "day_of_week_sin": 0.0,
            "day_of_week_cos": 1.0,
            "month_sin": 0.0,
            "month_cos": 1.0,
            "temperature": 25.0,
            "precipitation_prob": 20,
            "weather_code": 100,
            "is_sunny": 1,
            "is_cloudy": 0,
            "is_rainy": 0,
            "high_precip_risk": 0,
            "temp_x_hour": 350.0,
            "temp_x_weekend": 0.0
        }
    ]
}

response = requests.post(url, headers=headers, json=input_data)

if response.status_code == 200:
    predictions = response.json()
    print(f"✅ Prediction: {predictions['predictions'][0]:.2f} MW")
else:
    print(f"❌ Error: {response.status_code}")
    print(response.text)
```

**Expected Result**:
- Status: 200
- Prediction: 25,000-35,000 MW
- Response time: < 500ms

---

## Testing the Orchestration Job

### Manual Trigger

```bash
# Trigger job run
databricks jobs run-now 515089516148662

# Monitor run
databricks jobs get-run <run_id> --output JSON
```

### Expected Run Time

- **ingest_tepco_data**: 2-5 minutes
- **scrape_jma_weather**: 1-3 minutes
- **feature_engineering**: 5-10 minutes
- **train_model**: 10-20 minutes
- **setup_serving**: 5-10 minutes

**Total**: ~30-50 minutes

### Success Criteria

- All 5 tasks complete successfully
- No INTERNAL_ERROR or FAILED states
- All tables updated with new data
- New model version registered
- Model serving endpoint updated

---

## Integration Testing with FastAPI

### Test Local Model Calling

1. Set up Databricks token:
   ```bash
   export DATABRICKS_TOKEN="your_token_here"
   export DATABRICKS_WORKSPACE_URL="https://dbc-a7d1fef9-bb47.cloud.databricks.com"
   ```

2. Update FastAPI service:
   ```python
   # app/backend/services/electricity_model_service.py
   class ElectricityModelService:
       def __init__(self):
           self.endpoint_url = f"{os.getenv('DATABRICKS_WORKSPACE_URL')}/serving-endpoints/electricity-load-forecast-endpoint/invocations"
           self.token = os.getenv('DATABRICKS_TOKEN')
   ```

3. Test from FastAPI:
   ```bash
   curl -X POST http://localhost:5000/api/forecast/electricity \
     -H "Content-Type: application/json" \
     -d '{"date": "2026-06-21", "hour": 14}'
   ```

**Expected Result**:
- Status: 200
- Response includes predicted load
- Latency < 1 second

---

## Performance Testing

### Load Test Model Serving

```python
import time
import concurrent.futures

def make_prediction():
    response = requests.post(url, headers=headers, json=input_data)
    return response.elapsed.total_seconds()

# Test 100 concurrent requests
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(make_prediction) for _ in range(100)]
    latencies = [f.result() for f in concurrent.futures.as_completed(futures)]

print(f"Average latency: {sum(latencies)/len(latencies)*1000:.0f}ms")
print(f"P95 latency: {sorted(latencies)[95]*1000:.0f}ms")
```

**Expected Results**:
- Average latency: 50-200ms
- P95 latency: < 500ms
- Success rate: 100%

---

## Monitoring and Validation

### MLflow Tracking

1. Navigate to MLflow UI
2. Check experiment: `/Users/ra660059@gmail.com/electricity-load-forecasting`
3. Verify runs have metrics logged
4. Compare model versions

### Model Registry

1. Navigate to Unity Catalog → Models
2. Check `main.electricity_forecasting.electricity_load_model`
3. Verify versions and aliases
4. Check model lineage

### Model Serving

1. Navigate to Serving UI
2. Check endpoint status (READY)
3. View metrics (requests, latency, errors)
4. Check logs for any issues

### Delta Tables

```sql
-- Check table health
DESCRIBE HISTORY main.electricity_forecasting.tepco_load_raw;

-- Check data quality
SELECT 
  COUNT(*) as total_rows,
  COUNT(DISTINCT date) as unique_dates,
  SUM(CASE WHEN is_valid = false THEN 1 ELSE 0 END) as invalid_rows,
  MIN(Datetime) as earliest,
  MAX(Datetime) as latest
FROM main.electricity_forecasting.tepco_load_raw;
```

---

## Continuous Testing

### Daily Health Checks

1. **Job Run Status**: Check last run succeeded
2. **Data Freshness**: Verify latest data timestamp
3. **Model Performance**: Monitor MAE/RMSE trends
4. **Endpoint Health**: Check serving endpoint uptime

### Weekly Reviews

1. **Data Quality**: Check for anomalies or missing data
2. **Feature Drift**: Monitor feature distributions
3. **Model Accuracy**: Compare predictions vs actuals
4. **System Performance**: Review latency and throughput

---

## Test Checklist

- [ ] Synthetic data test passes (00_End_to_End_Pipeline_Test)
- [ ] All 3 Delta tables created and populated
- [ ] Model trained with acceptable metrics (MAE < 2000 on synthetic)
- [ ] Model registered to Unity Catalog
- [ ] Model can be loaded and make predictions
- [ ] Real TEPCO data uploaded (for production)
- [ ] JMA weather scraping works (for production)
- [ ] Full pipeline job runs successfully
- [ ] Model serving endpoint deployed and responding
- [ ] Local API calls work from Python
- [ ] FastAPI integration tested
- [ ] Performance meets requirements (< 500ms P95)
- [ ] Monitoring dashboards configured
- [ ] Alerts set up for failures

---

## Next Steps After Testing

1. **Production Data Setup**
   - Upload real TEPCO CSV files
   - Configure JMA API credentials
   - Test with production data

2. **Scheduling**
   - Verify daily job schedule (2 AM UTC)
   - Set up email notifications
   - Configure retry policies

3. **Integration**
   - Update FastAPI to use Databricks endpoint
   - Test end-to-end from frontend
   - Deploy to production environment

4. **Monitoring**
   - Set up Grafana dashboards
   - Configure drift detection
   - Enable automated retraining triggers

---

## Support and Troubleshooting

- **Test Failures**: Check error messages in notebook output
- **Performance Issues**: Review Spark UI for bottlenecks
- **Data Issues**: Validate input data quality
- **Model Issues**: Check MLflow logs for training details
- **Endpoint Issues**: Review serving endpoint logs

---

**Last Updated**: June 20, 2026  
**Version**: 1.0  
**Test Status**: ✅ PASSING (Synthetic Data)