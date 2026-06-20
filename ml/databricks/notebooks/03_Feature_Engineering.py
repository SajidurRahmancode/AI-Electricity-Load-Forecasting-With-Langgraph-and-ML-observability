# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Feature Engineering Pipeline
# MAGIC %md
# MAGIC # Feature Engineering for Electricity Load Forecasting
# MAGIC
# MAGIC This notebook performs feature engineering by combining TEPCO load data with JMA weather forecasts and creating lag/rolling features.
# MAGIC
# MAGIC **Pipeline Steps**:
# MAGIC 1. Load TEPCO electricity load data
# MAGIC 2. Load JMA weather forecast data
# MAGIC 3. Join datasets on datetime and location
# MAGIC 4. Create lag features (previous hours/days)
# MAGIC 5. Create rolling mean features (7-day, 14-day, 30-day)
# MAGIC 6. Create time-based features (hour, day of week, season)
# MAGIC 7. Write feature table for model training
# MAGIC
# MAGIC **Source Tables**:
# MAGIC - `electricity.forecasting.tepco_load_raw`
# MAGIC - `electricity.forecasting.jma_weather_forecasts`
# MAGIC
# MAGIC **Target Table**: `electricity.forecasting.load_features`

# COMMAND ----------

# DBTITLE 1,Setup and Configuration
from pyspark.sql import functions as F, Window
from pyspark.sql.types import *
import pandas as pd

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"

# Source tables
TEPCO_TABLE = f"{CATALOG}.{SCHEMA}.tepco_load_raw"
WEATHER_TABLE = f"{CATALOG}.{SCHEMA}.jma_weather_forecasts"

# Target table
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.load_features"

print(f"Source tables:")
print(f"  - {TEPCO_TABLE}")
print(f"  - {WEATHER_TABLE}")
print(f"\nTarget table: {FEATURE_TABLE}")

# COMMAND ----------

# DBTITLE 1,Load TEPCO Load Data
# Load TEPCO electricity load data
tepco_df = spark.table(TEPCO_TABLE)

print(f"✅ Loaded {tepco_df.count():,} TEPCO records")
print("\nTEPCO Schema:")
tepco_df.printSchema()
print("\nSample data:")
display(tepco_df.limit(5))

# COMMAND ----------

# DBTITLE 1,Load and Aggregate Weather Data
# Load JMA weather data
weather_df = spark.table(WEATHER_TABLE)

# Aggregate weather data by prefecture and date (take latest forecast)
weather_agg = weather_df \
    .filter(F.col("prefecture") == "Tokyo") \
    .groupBy("forecast_date") \
    .agg(
        F.first("temperature").alias("temperature"),
        F.first("precipitation_prob").alias("precipitation_prob"),
        F.first("weather_code").alias("weather_code"),
        F.first("weather_category").alias("weather_category")
    )

print(f"✅ Loaded {weather_agg.count():,} weather records for Tokyo")
print("\nWeather Schema:")
weather_agg.printSchema()
print("\nSample data:")
display(weather_agg.limit(5))

# COMMAND ----------

# DBTITLE 1,Join TEPCO and Weather Data
# Extract date from Datetime for joining
tepco_with_date = tepco_df.withColumn("date", F.to_date("Datetime"))

# Join TEPCO load data with weather data on date
joined_df = tepco_with_date \
    .join(
        weather_agg,
        tepco_with_date.date == weather_agg.forecast_date,
        "left"
    ) \
    .drop("forecast_date")

# Sort by datetime for lag feature creation
joined_df = joined_df.orderBy("Datetime")

print(f"✅ Joined dataset: {joined_df.count():,} records")
print("\nJoined Schema:")
joined_df.printSchema()
print("\nSample joined data:")
display(joined_df.limit(10))

# COMMAND ----------

# DBTITLE 1,Create Lag Features
# Create window spec for lag features (ordered by datetime)
window_spec = Window.orderBy("Datetime")

# Create lag features for electricity load
# Lags: 1 hour, 24 hours (1 day), 48 hours (2 days), 168 hours (1 week)
feature_df = joined_df \
    .withColumn("load_lag_1h", F.lag("Real_Used_Volume", 2).over(window_spec)) \
    .withColumn("load_lag_24h", F.lag("Real_Used_Volume", 48).over(window_spec)) \
    .withColumn("load_lag_48h", F.lag("Real_Used_Volume", 96).over(window_spec)) \
    .withColumn("load_lag_168h", F.lag("Real_Used_Volume", 336).over(window_spec))

# NOTE: TEPCO data is half-hourly, so:
# - 1 hour = 2 periods
# - 24 hours = 48 periods
# - 48 hours = 96 periods
# - 168 hours (1 week) = 336 periods

print("✅ Created lag features")

# COMMAND ----------

# DBTITLE 1,Create Rolling Mean Features
# Create rolling window specs for rolling statistics
# Window sizes in half-hourly periods: 7 days = 336, 14 days = 672, 30 days = 1440
window_7d = Window.orderBy("Datetime").rowsBetween(-336, -1)
window_14d = Window.orderBy("Datetime").rowsBetween(-672, -1)
window_30d = Window.orderBy("Datetime").rowsBetween(-1440, -1)

# Create rolling mean features
feature_df = feature_df \
    .withColumn("load_rolling_mean_7d", F.avg("Real_Used_Volume").over(window_7d)) \
    .withColumn("load_rolling_mean_14d", F.avg("Real_Used_Volume").over(window_14d)) \
    .withColumn("load_rolling_mean_30d", F.avg("Real_Used_Volume").over(window_30d))

# Create rolling standard deviation
feature_df = feature_df \
    .withColumn("load_rolling_std_7d", F.stddev("Real_Used_Volume").over(window_7d)) \
    .withColumn("load_rolling_std_14d", F.stddev("Real_Used_Volume").over(window_14d))

print("✅ Created rolling mean and std features")

# COMMAND ----------

# DBTITLE 1,Create Time-Based Features
# Extract time components if not already present
feature_df = feature_df \
    .withColumn("hour", F.hour("Datetime")) \
    .withColumn("month", F.month("Datetime")) \
    .withColumn("year", F.year("Datetime")) \
    .withColumn("day_of_month", F.dayofmonth("Datetime"))

# Additional time-based features
feature_df = feature_df \
    .withColumn("hour_sin", F.sin(2 * 3.14159 * F.col("hour") / 24)) \
    .withColumn("hour_cos", F.cos(2 * 3.14159 * F.col("hour") / 24)) \
    .withColumn("day_of_week_sin", F.sin(2 * 3.14159 * F.dayofweek("Datetime") / 7)) \
    .withColumn("day_of_week_cos", F.cos(2 * 3.14159 * F.dayofweek("Datetime") / 7)) \
    .withColumn("month_sin", F.sin(2 * 3.14159 * F.col("month") / 12)) \
    .withColumn("month_cos", F.cos(2 * 3.14159 * F.col("month") / 12))

# Create interaction features
feature_df = feature_df \
    .withColumn("temp_x_hour", F.col("temperature") * F.col("hour")) \
    .withColumn("temp_x_weekend", F.col("temperature") * F.col("Is_Weekend"))

print("✅ Created time-based and interaction features")

# COMMAND ----------

# DBTITLE 1,Create Weather Indicators
# Create weather indicator features
feature_df = feature_df \
    .withColumn("is_sunny", F.when(F.col("weather_category") == "Sunny", 1).otherwise(0)) \
    .withColumn("is_cloudy", F.when(F.col("weather_category") == "Cloudy", 1).otherwise(0)) \
    .withColumn("is_rainy", F.when(F.col("weather_category") == "Rainy", 1).otherwise(0)) \
    .withColumn("high_precip_risk", F.when(F.col("precipitation_prob") > 50, 1).otherwise(0))

print("✅ Created weather indicator features")

# COMMAND ----------

# DBTITLE 1,Filter and Clean Features
# Remove rows where lag features are null (initial period where we don't have enough history)
feature_df_clean = feature_df.filter(
    F.col("load_lag_1h").isNotNull() & 
    F.col("load_rolling_mean_7d").isNotNull()
)

# Select final feature columns
final_features = feature_df_clean.select(
    # Identifiers
    "Datetime", "date", "year", "month", "day_of_month", "hour",
    
    # Target variable
    "Real_Used_Volume",
    
    # Lag features
    "load_lag_1h", "load_lag_24h", "load_lag_48h", "load_lag_168h",
    
    # Rolling features
    "load_rolling_mean_7d", "load_rolling_mean_14d", "load_rolling_mean_30d",
    "load_rolling_std_7d", "load_rolling_std_14d",
    
    # Calendar features
    "Day_of_Week", "Is_Weekend", "Season",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "month_sin", "month_cos",
    
    # Weather features
    "temperature", "precipitation_prob", "weather_code", "weather_category",
    "is_sunny", "is_cloudy", "is_rainy", "high_precip_risk",
    
    # Interaction features
    "temp_x_hour", "temp_x_weekend"
)

print(f"✅ Final feature table: {final_features.count():,} records")
print(f"   Features: {len(final_features.columns)} columns")
print("\nFeature columns:")
for col in final_features.columns:
    print(f"  - {col}")

# COMMAND ----------

# DBTITLE 1,Write Feature Table
# Write feature table to Delta
final_features.write \
    .format("delta") \
    .mode("overwrite") \
    .partitionBy("year", "month") \
    .option("overwriteSchema", "true") \
    .saveAsTable(FEATURE_TABLE)

print(f"✅ Feature table written to {FEATURE_TABLE}")

# COMMAND ----------

# DBTITLE 1,Optimize and Configure Feature Table
# MAGIC %sql
# MAGIC -- Optimize the feature table
# MAGIC OPTIMIZE electricity.forecasting.load_features;
# MAGIC
# MAGIC -- Add table properties
# MAGIC ALTER TABLE electricity.forecasting.load_features 
# MAGIC SET TBLPROPERTIES (
# MAGIC   'delta.autoOptimize.optimizeWrite' = 'true',
# MAGIC   'delta.autoOptimize.autoCompact' = 'true'
# MAGIC );
# MAGIC
# MAGIC COMMENT ON TABLE electricity.forecasting.load_features IS 
# MAGIC 'Engineered features for electricity load forecasting model training. Includes lag features, rolling statistics, calendar features, and weather data.';
# MAGIC
# MAGIC -- Compute statistics
# MAGIC ANALYZE TABLE electricity.forecasting.load_features COMPUTE STATISTICS;

# COMMAND ----------

# DBTITLE 1,Feature Summary and Validation
# MAGIC %sql
# MAGIC -- Feature table summary
# MAGIC SELECT 
# MAGIC   COUNT(*) as total_records,
# MAGIC   COUNT(DISTINCT date) as unique_dates,
# MAGIC   MIN(Datetime) as earliest_datetime,
# MAGIC   MAX(Datetime) as latest_datetime,
# MAGIC   ROUND(AVG(Real_Used_Volume), 2) as avg_load_mw,
# MAGIC   ROUND(AVG(temperature), 2) as avg_temperature,
# MAGIC   COUNT(*) FILTER (WHERE Is_Weekend = 1) as weekend_records,
# MAGIC   COUNT(*) FILTER (WHERE Is_Weekend = 0) as weekday_records
# MAGIC FROM electricity.forecasting.load_features;

# COMMAND ----------

# DBTITLE 1,Feature Correlation Analysis
# Analyze feature correlations with target
feature_cols = [
    "load_lag_1h", "load_lag_24h", "load_rolling_mean_7d",
    "temperature", "Is_Weekend", "hour"
]

# Calculate correlations
corr_results = []
for col_name in feature_cols:
    corr = final_features.stat.corr("Real_Used_Volume", col_name)
    corr_results.append({"feature": col_name, "correlation": round(corr, 4)})

corr_df = pd.DataFrame(corr_results).sort_values("correlation", ascending=False)

print("\n📈 Feature Correlations with Target (Real_Used_Volume):")
print(corr_df.to_string(index=False))

print("\n✅ Feature Engineering Complete!")
print(f"   Feature Table: {FEATURE_TABLE}")
print(f"   Total Features: {len(final_features.columns)}")
print(f"   Ready for model training!")

# COMMAND ----------


