# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,TEPCO Data Ingestion Pipeline
# MAGIC %md
# MAGIC # TEPCO Electricity Load Data Ingestion
# MAGIC
# MAGIC This notebook ingests TEPCO (Tokyo Electric Power Company) electricity load data into Unity Catalog Delta tables.
# MAGIC
# MAGIC **Data Source**: [TEPCO Past Load Data](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
# MAGIC
# MAGIC **Pipeline Steps**:
# MAGIC 1. Read raw TEPCO CSV files from workspace
# MAGIC 2. Parse and clean the data (shift-jis encoding)
# MAGIC 3. Convert units (10k kW → MW)
# MAGIC 4. Add calendar features
# MAGIC 5. Write to Delta table with partitioning
# MAGIC
# MAGIC **Target Table**: `electricity.forecasting.tepco_load_raw`

# COMMAND ----------

# DBTITLE 1,Setup and Configuration
# Import libraries
import pandas as pd
import glob
from pyspark.sql import functions as F
from pyspark.sql.types import *
from datetime import datetime
from pathlib import Path

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
TABLE_NAME = "tepco_load_raw"
FULL_TABLE_NAME = f"{CATALOG}.{SCHEMA}.{TABLE_NAME}"

print(f"Target table: {FULL_TABLE_NAME}")

# COMMAND ----------

# DBTITLE 1,Create Schema if not exists
# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS electricity.forecasting
# MAGIC COMMENT 'Schema for electricity load forecasting data and models';

# COMMAND ----------

# DBTITLE 1,Define Helper Functions
def get_season(month: int) -> str:
    """Map month to season for Japan"""
    if month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    elif month in [9, 10, 11]:
        return "Autumn"
    else:
        return "Winter"

def parse_tepco_file(file_path: str) -> pd.DataFrame:
    """Parse a single TEPCO CSV file with shift-jis encoding"""
    try:
        with open(file_path, 'r', encoding='shift-jis') as file:
            lines = file.readlines()
        
        # Find the header line (starts with DATE,TIME)
        start_idx = -1
        for i, line in enumerate(lines):
            if line.startswith("DATE,TIME"):
                start_idx = i
                break
        
        if start_idx == -1:
            print(f"Header not found in {file_path}")
            return None
        
        # Parse data rows
        data_lines = []
        for line in lines[start_idx+1:]:
            if line.strip() == "":
                break
            data_lines.append(line.strip().split(','))
        
        df = pd.DataFrame(data_lines, columns=[
            "DATE", "TIME", "Real_Used_Volume", "Forecast_MW", 
            "Utilization_Pct", "Gen_Capacity"
        ])
        
        return df
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None

# COMMAND ----------

# DBTITLE 1,Read TEPCO Data from Workspace Files
# Read TEPCO CSV file from workspace
# Path loaded from environment configuration (no hardcoded emails!)
import os
import sys

# Add project root to path dynamically (no email hardcoded!)
project_root = os.getcwd()
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from shared.config import get_tepco_data_file
data_path = get_tepco_data_file()
print(f"📁 Loading data from: {data_path}")

try:
    # Read the merged TEPCO data
    tepco_df = pd.read_csv(data_path)
    print(f"✅ Loaded {len(tepco_df):,} records from {data_path}")
    print(f"Date range: {tepco_df['Datetime'].min()} to {tepco_df['Datetime'].max()}")
    print("\nColumns:", tepco_df.columns.tolist())
    print("\nFirst few rows:")
    display(tepco_df.head())
except Exception as e:
    print(f"❌ Error reading file: {e}")
    print("\nPlease ensure the TEPCO data file exists at the specified path.")

# COMMAND ----------

# DBTITLE 1,Data Transformation and Cleaning
# Convert to PySpark DataFrame and clean
df = spark.createDataFrame(tepco_df)

# Rename columns to remove invalid Delta characters (parentheses, special chars)
df = df.withColumnRenamed("Forecast_Temperature(°C)", "Forecast_Temperature_C") \
       .withColumnRenamed("Forecast_Humidity(%)", "Forecast_Humidity_Pct") \
       .withColumnRenamed("Forecast_Solar(kWh/m²/day)", "Forecast_Solar_kWh_m2_day") \
       .withColumnRenamed("Forecast_WindSpeed(m/s)", "Forecast_WindSpeed_ms") \
       .withColumnRenamed("Forecast_Rainfall(mm)", "Forecast_Rainfall_mm") \
       .withColumnRenamed("Forecast_CloudCover(0-10)", "Forecast_CloudCover") \
       .withColumnRenamed("Gen_Capacity(MW)", "Gen_Capacity_MW") \
       .withColumnRenamed("Planned_Outage(MW)", "Planned_Outage_MW")

# Ensure datetime is properly typed
df = df.withColumn("Datetime", F.to_timestamp("Datetime"))

# Add additional time features
df = df.withColumn("date", F.to_date("Datetime")) \
       .withColumn("hour", F.hour("Datetime")) \
       .withColumn("month", F.month("Datetime")) \
       .withColumn("year", F.year("Datetime")) \
       .withColumn("day_of_month", F.dayofmonth("Datetime")) \
       .withColumn("week_of_year", F.weekofyear("Datetime"))

# Add data quality flag
df = df.withColumn("is_valid", 
                   F.when((F.col("Real_Used_Volume").isNotNull()) & 
                          (F.col("Real_Used_Volume") > 0), True)
                   .otherwise(False))

# Add ingestion metadata
df = df.withColumn("ingestion_timestamp", F.current_timestamp()) \
       .withColumn("data_source", F.lit("TEPCO_RAW"))

print(f"✅ Transformed dataframe ready with {df.count():,} records")
df.printSchema()
display(df.limit(10))

# COMMAND ----------

# DBTITLE 1,Write to Delta Table
# Write to Delta table with partitioning by year and month for efficient querying
df.write \
  .format("delta") \
  .mode("overwrite") \
  .partitionBy("year", "month") \
  .option("overwriteSchema", "true") \
  .saveAsTable(FULL_TABLE_NAME)

print(f"✅ Data successfully written to {FULL_TABLE_NAME}")

# COMMAND ----------

# DBTITLE 1,Optimize Table and Add Constraints
# MAGIC %sql
# MAGIC -- Optimize the Delta table
# MAGIC OPTIMIZE electricity.forecasting.tepco_load_raw;
# MAGIC
# MAGIC -- Add table properties and comments
# MAGIC ALTER TABLE electricity.forecasting.tepco_load_raw 
# MAGIC SET TBLPROPERTIES (
# MAGIC   'delta.autoOptimize.optimizeWrite' = 'true',
# MAGIC   'delta.autoOptimize.autoCompact' = 'true'
# MAGIC );
# MAGIC
# MAGIC COMMENT ON TABLE electricity.forecasting.tepco_load_raw IS 
# MAGIC 'Raw TEPCO electricity load data with half-hourly measurements. Source: TEPCO Past Load Data';
# MAGIC
# MAGIC -- Create table statistics
# MAGIC ANALYZE TABLE electricity.forecasting.tepco_load_raw COMPUTE STATISTICS;

# COMMAND ----------

# DBTITLE 1,Validation and Summary Statistics
# MAGIC %sql
# MAGIC -- Summary statistics
# MAGIC SELECT 
# MAGIC   COUNT(*) as total_records,
# MAGIC   COUNT(DISTINCT date) as unique_dates,
# MAGIC   MIN(Datetime) as earliest_datetime,
# MAGIC   MAX(Datetime) as latest_datetime,
# MAGIC   ROUND(AVG(Real_Used_Volume), 2) as avg_load_mw,
# MAGIC   ROUND(MAX(Real_Used_Volume), 2) as peak_load_mw,
# MAGIC   ROUND(MIN(Real_Used_Volume), 2) as min_load_mw,
# MAGIC   SUM(CASE WHEN is_valid = true THEN 1 ELSE 0 END) as valid_records,
# MAGIC   SUM(CASE WHEN is_valid = false THEN 1 ELSE 0 END) as invalid_records
# MAGIC FROM electricity.forecasting.tepco_load_raw;

# COMMAND ----------

# DBTITLE 1,Data Quality Checks
# Data quality checks
quality_df = spark.sql(f"""
  SELECT 
    Season,
    COUNT(*) as record_count,
    ROUND(AVG(Real_Used_Volume), 2) as avg_load,
    ROUND(STDDEV(Real_Used_Volume), 2) as stddev_load,
    SUM(CASE WHEN is_valid THEN 1 ELSE 0 END) as valid_count
  FROM {FULL_TABLE_NAME}
  GROUP BY Season
  ORDER BY 
    CASE Season
      WHEN 'Winter' THEN 1
      WHEN 'Spring' THEN 2
      WHEN 'Summer' THEN 3
      WHEN 'Autumn' THEN 4
    END
""")

print("\n📊 Quality Summary by Season:")
display(quality_df)

print("\n✅ TEPCO Data Ingestion Complete!")
print(f"   Table: {FULL_TABLE_NAME}")
print(f"   Records: {df.count():,}")
print(f"   Partitioned by: year, month")

# COMMAND ----------


