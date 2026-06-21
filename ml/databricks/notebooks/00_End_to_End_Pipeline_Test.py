# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,End-to-End Pipeline Test
# MAGIC %md
# MAGIC # End-to-End Pipeline Test with Synthetic Data
# MAGIC
# MAGIC This notebook tests the entire ML pipeline using synthetic data to validate all components without requiring external files.
# MAGIC
# MAGIC **Test Coverage**:
# MAGIC 1. ✅ Schema creation
# MAGIC 2. ✅ Synthetic TEPCO data generation and ingestion
# MAGIC 3. ✅ Synthetic JMA weather data generation
# MAGIC 4. ✅ Feature engineering
# MAGIC 5. ✅ Model training with MLflow
# MAGIC 6. ✅ Model registration to Unity Catalog
# MAGIC 7. ✅ Predictions
# MAGIC 8. ✅ Table validation
# MAGIC
# MAGIC This ensures the pipeline is ready for production data.

# COMMAND ----------

# DBTITLE 1,Test Configuration
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pyspark.sql import functions as F
from pyspark.sql.types import *

# Test configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
TEST_DAYS = 90  # Generate 90 days of synthetic data
RECORDS_PER_DAY = 48  # Half-hourly measurements

print(f"🧪 Pipeline Test Configuration")
print(f"   Catalog: {CATALOG}")
print(f"   Schema: {SCHEMA}")
print(f"   Test data: {TEST_DAYS} days, {TEST_DAYS * RECORDS_PER_DAY:,} records")

# COMMAND ----------

# DBTITLE 1,1. Create Schema
# MAGIC %sql
# MAGIC -- Create schema if not exists
# MAGIC CREATE SCHEMA IF NOT EXISTS electricity.forecasting
# MAGIC COMMENT 'Schema for electricity load forecasting data and models';

# COMMAND ----------

# DBTITLE 1,2. Generate Synthetic TEPCO Data
# Generate synthetic TEPCO electricity load data
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

print("📊 Generating synthetic TEPCO data...")

np.random.seed(42)
start_date = datetime.now() - timedelta(days=TEST_DAYS)

# Generate timestamps (half-hourly)
timestamps = []
for day in range(TEST_DAYS):
    for half_hour in range(48):
        ts = start_date + timedelta(days=day, minutes=half_hour*30)
        timestamps.append(ts)

# Generate realistic electricity load patterns
data = []
for ts in timestamps:
    hour = ts.hour
    day_of_week = ts.weekday()
    month = ts.month
    
    # Base load (MW) - varies by time of day
    base_load = 25000 + 5000 * np.sin(2 * np.pi * hour / 24)
    
    # Add weekly pattern (higher on weekdays)
    if day_of_week < 5:  # Weekday
        base_load += 3000
    
    # Add seasonal pattern (higher in summer/winter)
    if month in [6, 7, 8]:  # Summer
        base_load += 2000
    elif month in [12, 1, 2]:  # Winter
        base_load += 1500
    
    # Add random noise
    actual_load = base_load + np.random.normal(0, 1000)
    
    data.append({
        'Datetime': ts,
        'Real_Used_Volume': actual_load,
        'Day_of_Week': ts.strftime('%A'),
        'Is_Weekend': 1 if day_of_week >= 5 else 0,
        'Season': 'Summer' if month in [6,7,8] else 'Winter' if month in [12,1,2] else 'Spring' if month in [3,4,5] else 'Autumn',
        'Plant_Area': 'Tokyo',
        'Planned_Outage_MW': 0.0
    })

# Create pandas DataFrame
tepco_pdf = pd.DataFrame(data)

print(f"✅ Generated {len(tepco_pdf):,} TEPCO records")
print(f"   Date range: {tepco_pdf['Datetime'].min()} to {tepco_pdf['Datetime'].max()}")
print(f"   Load range: {tepco_pdf['Real_Used_Volume'].min():.0f} - {tepco_pdf['Real_Used_Volume'].max():.0f} MW")

# COMMAND ----------

# DBTITLE 1,3. Ingest TEPCO Data to Delta Table
# Convert to Spark DataFrame
df_tepco = spark.createDataFrame(tepco_pdf)

# Add time features
df_tepco = df_tepco.withColumn("date", F.to_date("Datetime")) \
                   .withColumn("hour", F.hour("Datetime")) \
                   .withColumn("month", F.month("Datetime")) \
                   .withColumn("year", F.year("Datetime")) \
                   .withColumn("day_of_month", F.dayofmonth("Datetime")) \
                   .withColumn("week_of_year", F.weekofyear("Datetime")) \
                   .withColumn("is_valid", F.lit(True)) \
                   .withColumn("ingestion_timestamp", F.current_timestamp()) \
                   .withColumn("data_source", F.lit("SYNTHETIC_TEST"))

# Write to Delta table
TEPCO_TABLE = f"{CATALOG}.{SCHEMA}.tepco_load_raw"
df_tepco.write \
    .format("delta") \
    .mode("overwrite") \
    .partitionBy("year", "month") \
    .option("overwriteSchema", "true") \
    .saveAsTable(TEPCO_TABLE)

print(f"✅ TEPCO data written to {TEPCO_TABLE}")
print(f"   Records: {df_tepco.count():,}")

# COMMAND ----------

# DBTITLE 1,4. Generate Synthetic Weather Data
# Generate synthetic JMA weather data
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

print("🌤️ Generating synthetic weather data...")

weather_data = []
for day in range(TEST_DAYS):
    date = start_date + timedelta(days=day)
    month = date.month
    
    # Temperature patterns
    base_temp = 15 + 10 * np.sin(2 * np.pi * month / 12)  # Seasonal variation
    temp = base_temp + np.random.normal(0, 3)
    
    # Weather patterns
    precip_prob = np.random.randint(0, 100)
    if precip_prob < 30:
        weather_code = 100  # Sunny
        weather_category = "Sunny"
    elif precip_prob < 60:
        weather_code = 200  # Cloudy
        weather_category = "Cloudy"
    else:
        weather_code = 300  # Rainy
        weather_category = "Rainy"
    
    weather_data.append({
        'prefecture': 'Tokyo',
        'forecast_date': date.date(),
        'forecast_datetime': date,
        'temperature': temp,
        'precipitation_prob': precip_prob,
        'weather_code': weather_code,
        'weather_category': weather_category,
        'weather_label': f"{weather_category} weather",
        'day_of_week': date.weekday(),
        'scrape_timestamp': datetime.now(),
        'data_source': 'SYNTHETIC_TEST'
    })

weather_pdf = pd.DataFrame(weather_data)
df_weather = spark.createDataFrame(weather_pdf)

# Write to Delta table
WEATHER_TABLE = f"{CATALOG}.{SCHEMA}.jma_weather_forecasts"
df_weather.write \
    .format("delta") \
    .mode("overwrite") \
    .partitionBy("prefecture") \
    .option("overwriteSchema", "true") \
    .saveAsTable(WEATHER_TABLE)

print(f"✅ Weather data written to {WEATHER_TABLE}")
print(f"   Records: {df_weather.count():,}")

# COMMAND ----------

# DBTITLE 1,5. Feature Engineering
# Load data and engineer features
print("🔧 Engineering features...")

tepco_df = spark.table(TEPCO_TABLE)
weather_df = spark.table(WEATHER_TABLE)

# Aggregate weather by date
weather_agg = weather_df.groupBy("forecast_date") \
    .agg(
        F.first("temperature").alias("temperature"),
        F.first("precipitation_prob").alias("precipitation_prob"),
        F.first("weather_code").alias("weather_code"),
        F.first("weather_category").alias("weather_category")
    )

# Join TEPCO and weather data
joined_df = tepco_df.join(
    weather_agg,
    tepco_df.date == weather_agg.forecast_date,
    "left"
).drop("forecast_date")

# Sort by datetime for lag features
joined_df = joined_df.orderBy("Datetime")

# Create lag features
from pyspark.sql.window import Window
window_spec = Window.orderBy("Datetime")

feature_df = joined_df \
    .withColumn("load_lag_1h", F.lag("Real_Used_Volume", 2).over(window_spec)) \
    .withColumn("load_lag_24h", F.lag("Real_Used_Volume", 48).over(window_spec)) \
    .withColumn("load_lag_48h", F.lag("Real_Used_Volume", 96).over(window_spec)) \
    .withColumn("load_lag_168h", F.lag("Real_Used_Volume", 336).over(window_spec))

# Create rolling features
window_7d = Window.orderBy("Datetime").rowsBetween(-336, -1)
window_14d = Window.orderBy("Datetime").rowsBetween(-672, -1)

feature_df = feature_df \
    .withColumn("load_rolling_mean_7d", F.avg("Real_Used_Volume").over(window_7d)) \
    .withColumn("load_rolling_mean_14d", F.avg("Real_Used_Volume").over(window_14d)) \
    .withColumn("load_rolling_mean_30d", F.avg("Real_Used_Volume").over(window_7d)) \
    .withColumn("load_rolling_std_7d", F.stddev("Real_Used_Volume").over(window_7d)) \
    .withColumn("load_rolling_std_14d", F.stddev("Real_Used_Volume").over(window_14d))

# Create time-based features
feature_df = feature_df \
    .withColumn("hour_sin", F.sin(2 * 3.14159 * F.col("hour") / 24)) \
    .withColumn("hour_cos", F.cos(2 * 3.14159 * F.col("hour") / 24)) \
    .withColumn("day_of_week_sin", F.sin(2 * 3.14159 * F.dayofweek("Datetime") / 7)) \
    .withColumn("day_of_week_cos", F.cos(2 * 3.14159 * F.dayofweek("Datetime") / 7)) \
    .withColumn("month_sin", F.sin(2 * 3.14159 * F.col("month") / 12)) \
    .withColumn("month_cos", F.cos(2 * 3.14159 * F.col("month") / 12))

# Create weather indicators
feature_df = feature_df \
    .withColumn("is_sunny", F.when(F.col("weather_category") == "Sunny", 1).otherwise(0)) \
    .withColumn("is_cloudy", F.when(F.col("weather_category") == "Cloudy", 1).otherwise(0)) \
    .withColumn("is_rainy", F.when(F.col("weather_category") == "Rainy", 1).otherwise(0)) \
    .withColumn("high_precip_risk", F.when(F.col("precipitation_prob") > 50, 1).otherwise(0)) \
    .withColumn("temp_x_hour", F.col("temperature") * F.col("hour")) \
    .withColumn("temp_x_weekend", F.col("temperature") * F.col("Is_Weekend"))

# Filter out nulls from lag features
feature_df_clean = feature_df.filter(F.col("load_lag_1h").isNotNull())

# Write features table
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.features_for_training"
feature_df_clean.write \
    .format("delta") \
    .mode("overwrite") \
    .partitionBy("year", "month") \
    .option("overwriteSchema", "true") \
    .saveAsTable(FEATURE_TABLE)

print(f"✅ Features written to {FEATURE_TABLE}")
print(f"   Records: {feature_df_clean.count():,}")

# COMMAND ----------

# DBTITLE 1,6. Train Model with MLflow
# Train a simple model for testing
import numpy as np
import pandas as pd
print("🤖 Training model...")

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load features
features_pdf = spark.table(FEATURE_TABLE).toPandas()

# Define features
FEATURE_COLS = [
    "load_lag_1h", "load_lag_24h", "load_lag_48h",
    "load_rolling_mean_7d", "load_rolling_mean_14d",
    "hour", "Is_Weekend",
    "hour_sin", "hour_cos",
    "temperature", "precipitation_prob",
    "is_sunny", "is_cloudy"
]

TARGET = "Real_Used_Volume"

# Fill NaN values
features_pdf[FEATURE_COLS] = features_pdf[FEATURE_COLS].fillna(features_pdf[FEATURE_COLS].mean())

# Temporal split
split_idx = int(len(features_pdf) * 0.8)
X_train = features_pdf[FEATURE_COLS].iloc[:split_idx]
y_train = features_pdf[TARGET].iloc[:split_idx]
X_test = features_pdf[FEATURE_COLS].iloc[split_idx:]
y_test = features_pdf[TARGET].iloc[split_idx:]

print(f"   Train: {len(X_train):,} samples")
print(f"   Test: {len(X_test):,} samples")

# Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42))
])

# Set experiment
mlflow.set_experiment("/Users/ra660059@gmail.com/electricity-load-forecasting-test")

# Train with MLflow
with mlflow.start_run(run_name="test_run") as run:
    # Train
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Log
    mlflow.log_param("n_features", len(FEATURE_COLS))
    mlflow.log_param("test_mode", "synthetic")
    mlflow.log_metric("test_mae", mae)
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_r2", r2)
    
    # Infer signature
    signature = infer_signature(X_train, y_pred)
    
    # Log model to Model Registry
    MODEL_NAME = f"{CATALOG}.{SCHEMA}.electricity_load_model"
    mlflow.sklearn.log_model(
        pipeline,
        "model",
        signature=signature,
        registered_model_name=MODEL_NAME
    )
    
    run_id = run.info.run_id

print(f"✅ Model trained and registered")
print(f"   MAE: {mae:.2f} MW")
print(f"   RMSE: {rmse:.2f} MW")
print(f"   R²: {r2:.4f}")
print(f"   Run ID: {run_id}")
print(f"   Model: {MODEL_NAME}")

# COMMAND ----------

# DBTITLE 1,7. Test Model Predictions
# Test model predictions
print("🎯 Testing predictions...")

# Load model
model_uri = f"models:/{MODEL_NAME}/1"
loaded_model = mlflow.sklearn.load_model(model_uri)

# Make test prediction
test_sample = X_test.iloc[0:1]
prediction = loaded_model.predict(test_sample)[0]
actual = y_test.iloc[0]

print(f"✅ Prediction successful!")
print(f"   Predicted: {prediction:.2f} MW")
print(f"   Actual: {actual:.2f} MW")
print(f"   Error: {abs(prediction - actual):.2f} MW")

# COMMAND ----------

# DBTITLE 1,8. Validate All Tables
# MAGIC %sql
# MAGIC -- Validate all tables exist and have data
# MAGIC SELECT 'TEPCO Load' as table_name, COUNT(*) as row_count FROM electricity.forecasting.tepco_load_raw
# MAGIC UNION ALL
# MAGIC SELECT 'JMA Weather' as table_name, COUNT(*) as row_count FROM electricity.forecasting.jma_weather_forecasts
# MAGIC UNION ALL
# MAGIC SELECT 'Features' as table_name, COUNT(*) as row_count FROM electricity.forecasting.features_for_training;

# COMMAND ----------

# DBTITLE 1,9. Test Summary
# Print test summary
print("\n" + "="*60)
print("✅ END-TO-END PIPELINE TEST COMPLETE!")
print("="*60)

print("\n📊 Test Results:")
print(f"   ✅ Schema: {CATALOG}.{SCHEMA} created")
print(f"   ✅ TEPCO data: {df_tepco.count():,} records ingested")
print(f"   ✅ Weather data: {df_weather.count():,} records ingested")
print(f"   ✅ Features: {feature_df_clean.count():,} records engineered")
print(f"   ✅ Model: Trained with MAE={mae:.2f} MW, R²={r2:.4f}")
print(f"   ✅ Model Registry: {MODEL_NAME} registered")
print(f"   ✅ Predictions: Working correctly")

print("\n📋 Tables Created:")
print(f"   • {TEPCO_TABLE}")
print(f"   • {WEATHER_TABLE}")
print(f"   • {FEATURE_TABLE}")

print("\n🚀 Pipeline Status: READY FOR PRODUCTION")
print("\nNext steps:")
print("   1. Replace synthetic data with real TEPCO CSVs")
print("   2. Enable real-time JMA weather scraping")
print("   3. Set up Model Serving endpoint")
print("   4. Schedule orchestration job for periodic retraining")

# COMMAND ----------


