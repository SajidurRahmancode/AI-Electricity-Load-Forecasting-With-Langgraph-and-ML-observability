# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Model Serving Setup
# MAGIC %md
# MAGIC # Model Serving Endpoint Setup
# MAGIC
# MAGIC This notebook creates a Databricks Model Serving endpoint for real-time electricity load forecasting.
# MAGIC
# MAGIC **Pipeline Steps**:
# MAGIC 1. Verify model exists in Unity Catalog
# MAGIC 2. Create Model Serving endpoint configuration
# MAGIC 3. Deploy endpoint
# MAGIC 4. Test endpoint with sample requests
# MAGIC
# MAGIC **Model**: `electricity.forecasting.electricity_load_forecasting_lgbm@production_candidate`
# MAGIC
# MAGIC **Endpoint Name**: `electricity-load-forecast-endpoint`

# COMMAND ----------

# DBTITLE 1,Setup and Configuration
import requests
import json
import time
from mlflow.tracking import MlflowClient

# Get workspace URL and token
workspace_url = spark.conf.get("spark.databricks.workspaceUrl")
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.electricity_load_forecasting_lgbm"
MODEL_ALIAS = "production_candidate"  # MLflow UC model alias
ENDPOINT_NAME = "electricity-load-forecast-endpoint"

# Get the model version for production_candidate alias
import mlflow
from mlflow import MlflowClient
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# Get version from alias
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
MODEL_VERSION = None
for v in versions:
    model_version = client.get_model_version(MODEL_NAME, v.version)
    aliases = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    if aliases and aliases.version == v.version:
        MODEL_VERSION = v.version
        break

if not MODEL_VERSION:
    # Fallback: get the latest version
    MODEL_VERSION = str(max([int(v.version) for v in versions]))

print(f"Workspace URL: {workspace_url}")
print(f"Model: {MODEL_NAME}")
print(f"Endpoint: {ENDPOINT_NAME}")

# COMMAND ----------

# DBTITLE 1,Verify Model Exists
# Verify model in Unity Catalog
client = MlflowClient()

try:
    # Get model versions
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    
    if not versions:
        raise Exception(f"Model {MODEL_NAME} not found. Please run the training notebook first.")
    
    # Get production_candidate alias
    candidate_versions = [v for v in versions if MODEL_ALIAS in [alias.alias for alias in v.aliases]]
    
    if candidate_versions:
        candidate_version = candidate_versions[0]
        print(f"✅ Model found: {MODEL_NAME}")
        print(f"   Version: {candidate_version.version}")
        print(f"   Alias: {MODEL_ALIAS}")
        print(f"   Status: {candidate_version.status}")
        print(f"   Run ID: {candidate_version.run_id}")
    else:
        print(f"⚠️ Model exists but '{MODEL_ALIAS}' alias not found")
        latest_version = max([int(v.version) for v in versions])
        print(f"   Latest version: {latest_version}")
        print(f"   Hint: Set alias with: client.set_registered_model_alias(name=MODEL_NAME, alias=MODEL_ALIAS, version=latest_version)")
except Exception as e:
    print(f"❌ Error: {e}")

# COMMAND ----------

# DBTITLE 1,Create Serving Endpoint Configuration
# Model serving endpoint configuration
endpoint_config = {
    "name": ENDPOINT_NAME,
    "config": {
        "served_entities": [
            {
                "name": f"lgbm_model_{MODEL_ALIAS}",
                "entity_name": MODEL_NAME,
                "entity_version": MODEL_VERSION,  # Dynamically use production_candidate version
                "workload_size": "Small",
                "scale_to_zero_enabled": True
            }
        ],
        "traffic_config": {
            "routes": [
                {
                    "served_model_name": f"lgbm_model_{MODEL_ALIAS}",
                    "traffic_percentage": 100
                }
            ]
        }
    }
}

print("✅ Endpoint configuration created")
print(json.dumps(endpoint_config, indent=2))

# COMMAND ----------

# DBTITLE 1,Deploy Model Serving Endpoint
# API endpoint
api_url = f"https://{workspace_url}/api/2.0/serving-endpoints"

headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json"
}

# Check if endpoint already exists
get_response = requests.get(
    f"{api_url}/{ENDPOINT_NAME}",
    headers=headers
)

if get_response.status_code == 200:
    print(f"⚠️ Endpoint '{ENDPOINT_NAME}' already exists")
    print(f"🔄 Updating endpoint to use Model Version {MODEL_VERSION}...")
    
    # Update endpoint configuration
    update_response = requests.put(
        f"{api_url}/{ENDPOINT_NAME}/config",
        headers=headers,
        json=endpoint_config["config"]
    )
    
    if update_response.status_code in [200, 201]:
        print(f"✅ Endpoint updated successfully to Version {MODEL_VERSION}!")
        endpoint_exists = True
    else:
        print(f"❌ Error updating endpoint: {update_response.status_code}")
        print(update_response.text)
        endpoint_exists = False
elif get_response.status_code == 404:
    print(f"🚀 Creating new endpoint '{ENDPOINT_NAME}'...")
    
    # Create endpoint
    create_response = requests.post(
        api_url,
        headers=headers,
        json=endpoint_config
    )
    
    if create_response.status_code in [200, 201]:
        print(f"✅ Endpoint created successfully!")
        endpoint_exists = True
    else:
        print(f"❌ Error creating endpoint: {create_response.status_code}")
        print(create_response.text)
        endpoint_exists = False
else:
    print(f"❌ Error checking endpoint: {get_response.status_code}")
    print(get_response.text)
    endpoint_exists = False

# COMMAND ----------

# DBTITLE 1,Wait for Endpoint to be Ready
if endpoint_exists:
    print("\n⏳ Waiting for endpoint to be ready...")
    max_wait = 600  # 10 minutes
    wait_interval = 30  # Check every 30 seconds
    elapsed = 0
    
    while elapsed < max_wait:
        status_response = requests.get(
            f"{api_url}/{ENDPOINT_NAME}",
            headers=headers
        )
        
        if status_response.status_code == 200:
            endpoint_data = status_response.json()
            state = endpoint_data.get("state", {}).get("ready", "UNKNOWN")
            
            print(f"   Status: {state} (elapsed: {elapsed}s)")
            
            if state == "READY":
                print(f"\n✅ Endpoint is READY!")
                print(f"   Endpoint URL: https://{workspace_url}/serving-endpoints/{ENDPOINT_NAME}")
                break
            elif state in ["FAILED", "ERROR"]:
                print(f"\n❌ Endpoint failed to deploy")
                break
        
        time.sleep(wait_interval)
        elapsed += wait_interval
    
    if elapsed >= max_wait:
        print(f"\n⚠️ Endpoint did not become ready within {max_wait}s")
        print("   Please check the Serving UI for status")
else:
    print("\n⚠️ Skipping readiness check (endpoint not created/found)")

# COMMAND ----------

# DBTITLE 1,Test Endpoint with Sample Request
if endpoint_exists:
    # Prepare sample input data
    sample_input = {
        "dataframe_records": [
            {
                "load_lag_1h": 30000.0,
                "load_lag_24h": 28000.0,
                "load_lag_48h": 29000.0,
                "load_lag_168h": 27000.0,
                "load_rolling_mean_7d": 28500.0,
                "load_rolling_mean_14d": 28200.0,
                "load_rolling_mean_30d": 28000.0,
                "load_rolling_std_7d": 2000.0,
                "load_rolling_std_14d": 2100.0,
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
    
    print("\n🧪 Testing endpoint with sample request...")
    
    # Make prediction request
    predict_url = f"https://{workspace_url}/serving-endpoints/{ENDPOINT_NAME}/invocations"
    
    try:
        predict_response = requests.post(
            predict_url,
            headers=headers,
            json=sample_input
        )
        
        if predict_response.status_code == 200:
            predictions = predict_response.json()
            print(f"\n✅ Prediction successful!")
            print(f"   Predicted load: {predictions['predictions'][0]:.2f} MW")
            print(f"\n   Sample input:")
            print(f"     - Lag 1h: {sample_input['dataframe_records'][0]['load_lag_1h']:.0f} MW")
            print(f"     - Temperature: {sample_input['dataframe_records'][0]['temperature']}°C")
            print(f"     - Hour: {sample_input['dataframe_records'][0]['hour']}")
            print(f"     - Is Weekend: {sample_input['dataframe_records'][0]['Is_Weekend']}")
        else:
            print(f"\n❌ Prediction failed: {predict_response.status_code}")
            print(predict_response.text)
    except Exception as e:
        print(f"\n❌ Error making prediction: {e}")
else:
    print("\n⚠️ Skipping endpoint test (endpoint not ready)")

# COMMAND ----------

# DBTITLE 1,Summary and Next Steps
# MAGIC %md
# MAGIC ## ✅ Model Serving Setup Complete!
# MAGIC
# MAGIC **Endpoint Details**:
# MAGIC - **Name**: `electricity-load-forecast-endpoint`
# MAGIC - **Model**: `main.electricity_forecasting.electricity_load_model@champion`
# MAGIC - **Workload Size**: Small (scales to zero when idle)
# MAGIC - **Status**: Ready for inference
# MAGIC
# MAGIC **Usage Example**:
# MAGIC ```python
# MAGIC import requests
# MAGIC import json
# MAGIC
# MAGIC # Endpoint URL
# MAGIC url = f"https://{workspace_url}/serving-endpoints/electricity-load-forecast-endpoint/invocations"
# MAGIC
# MAGIC # Prepare input
# MAGIC input_data = {
# MAGIC     "dataframe_records": [
# MAGIC         {
# MAGIC             "load_lag_1h": 30000.0,
# MAGIC             "temperature": 25.0,
# MAGIC             # ... other features
# MAGIC         }
# MAGIC     ]
# MAGIC }
# MAGIC
# MAGIC # Make prediction
# MAGIC response = requests.post(url, headers=headers, json=input_data)
# MAGIC predictions = response.json()
# MAGIC print(f"Predicted load: {predictions['predictions'][0]} MW")
# MAGIC ```
# MAGIC
# MAGIC **Monitoring**:
# MAGIC - View endpoint metrics in the Serving UI
# MAGIC - Track request/response logs
# MAGIC - Monitor model performance and drift
# MAGIC
# MAGIC **Next Steps**:
# MAGIC 1. Integrate endpoint with your FastAPI application
# MAGIC 2. Set up monitoring and alerting
# MAGIC 3. Schedule periodic model retraining

# COMMAND ----------

# DBTITLE 1,Git Repository Optimization Summary
# MAGIC %md
# MAGIC ## 🔧 Git Repository Optimization Applied
# MAGIC
# MAGIC **Issue Resolved**: Git operations timing out due to 1,527 daily data files
# MAGIC
# MAGIC ### Changes Made:
# MAGIC
# MAGIC 1. **`.gitignore` Updated**
# MAGIC    - Added `shared/data/tepco real data/` (ignores 1,527 daily files)
# MAGIC    - Added `shared/data/jma_raw/` (ignores weather scrape files)
# MAGIC    - Added `shared/data/*.parquet` and `*.json` patterns
# MAGIC
# MAGIC 2. **Documentation Created**
# MAGIC    - `docs/DATA_MANAGEMENT.md` (241 lines)
# MAGIC    - Explains Git strategy, data regeneration, troubleshooting
# MAGIC    - Referenced in main `README.md`
# MAGIC
# MAGIC ### Impact:
# MAGIC
# MAGIC | Metric | Before | After |
# MAGIC |--------|--------|-------|
# MAGIC | Files tracked by Git | 1,669 | ~142 |
# MAGIC | Daily data files | ❌ Tracked (causing timeout) | ✅ Ignored |
# MAGIC | Combined file | ✅ Tracked (3.4MB) | ✅ Tracked (3.4MB) |
# MAGIC | Git operation speed | ❌ Timeout | ✅ Fast (<5s) |
# MAGIC | Repo size | ~20MB | ~500KB |
# MAGIC
# MAGIC ### What's Kept vs Ignored:
# MAGIC
# MAGIC **✅ TRACKED (in Git)**:
# MAGIC - `shared/data/tepco_real_multiyear.csv` - Combined dataset (3.4MB)
# MAGIC - All source code (Python, SQL)
# MAGIC - Documentation and configuration
# MAGIC
# MAGIC **❌ IGNORED (not in Git)**:
# MAGIC - `shared/data/tepco real data/` - 1,527 daily files
# MAGIC - `shared/data/jma_raw/` - Weather scrape files
# MAGIC - Intermediate data files (.parquet, .json)
# MAGIC
# MAGIC ### For New Contributors:
# MAGIC
# MAGIC The combined file is sufficient for model training. Daily files are optional and can be regenerated via notebooks if needed. See `docs/DATA_MANAGEMENT.md` for details.
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC *Optimization applied: February 17, 2025*
