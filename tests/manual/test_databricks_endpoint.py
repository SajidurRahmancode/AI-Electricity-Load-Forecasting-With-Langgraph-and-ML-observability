
# Quick Test Script - Copy this to test_databricks_endpoint.py if needed
import os
import requests
from dotenv import load_dotenv
load_dotenv()
from datetime import datetime
import numpy as np

# Load from .env or set directly
DATABRICKS_TOKEN = os.environ.get("DATABRICKS_TOKEN", "YOUR_TOKEN_HERE")
DATABRICKS_HOST = os.environ.get("DATABRICKS_HOST", "https://YOUR-WORKSPACE.cloud.databricks.com")
SERVING_ENDPOINT = os.environ.get("DATABRICKS_SERVING_ENDPOINT", "electricity-load-forecast-endpoint")
ENDPOINT = f"{DATABRICKS_HOST.rstrip('/')}/serving-endpoints/{SERVING_ENDPOINT}/invocations"

now = datetime.now()

# All 33 features in correct format
payload = {
    "dataframe_records": [{
        "year": now.year,
        "month": now.month,
        "day_of_month": now.day,
        "hour": now.hour,
        "load_lag_1h": 30000.0,
        "load_lag_2h": 29500.0,
        "load_lag_24h": 28500.0,
        "load_lag_48h": 29200.0,
        "load_lag_168h": 27800.0,
        "load_rolling_mean_7d": 28500.0,
        "load_rolling_mean_14d": 28300.0,
        "load_rolling_mean_30d": 28000.0,
        "load_rolling_std_7d": 2100.0,
        "load_rolling_std_14d": 2200.0,
        "Is_Weekend": 1 if now.weekday() >= 5 else 0,
        "hour_sin": float(np.sin(2 * np.pi * now.hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * now.hour / 24)),
        "day_of_week_sin": float(np.sin(2 * np.pi * now.weekday() / 7)),
        "day_of_week_cos": float(np.cos(2 * np.pi * now.weekday() / 7)),
        "month_sin": float(np.sin(2 * np.pi * now.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * now.month / 12)),
        "load_change_1h": 500.0,
        "load_change_24h": 1500.0,
        "is_peak_hour": 1 if now.hour in [9, 10, 11, 18, 19, 20] else 0,
        "load_lag_1h_x_peak": 30000.0 * (1 if now.hour in [9, 10, 11, 18, 19, 20] else 0),
        "load_lag_24h_x_hour": 28500.0 * now.hour,
        "load_change_1h_x_peak": 500.0 * (1 if now.hour in [9, 10, 11, 18, 19, 20] else 0),
        "load_rolling_mean_3h": 29800.0,
        "load_rolling_std_3h": 300.0,
        "load_rolling_mean_12h": 29000.0,
        "load_rolling_max_6h": 31000.0,
        "load_rolling_min_6h": 28500.0,
        "load_rolling_range_6h": 2500.0
    }]
}

response = requests.post(
    ENDPOINT,
    headers={"Authorization": f"Bearer {DATABRICKS_TOKEN}", "Content-Type": "application/json"},
    json=payload,
    timeout=60
)

print(f"Status: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    prediction = result["predictions"][0] if "predictions" in result else result[0]
    print(f"✅ SUCCESS! Predicted Load: {prediction:.2f} MW")
else:
    print(f"❌ Error: {response.text}")
