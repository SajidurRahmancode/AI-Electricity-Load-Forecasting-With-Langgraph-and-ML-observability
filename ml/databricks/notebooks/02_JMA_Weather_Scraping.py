# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,JMA Weather Data Scraping
# MAGIC %md
# MAGIC # JMA (Japan Meteorological Agency) Weather Data Scraping
# MAGIC
# MAGIC This notebook scrapes weather forecast data from the JMA official API and stores it in Unity Catalog Delta tables.
# MAGIC
# MAGIC **Data Source**: [JMA Weather API](https://www.jma.go.jp/bosai/forecast/)
# MAGIC
# MAGIC **Pipeline Steps**:
# MAGIC 1. Fetch weather forecasts from JMA JSON API
# MAGIC 2. Parse weather codes, temperatures, and precipitation
# MAGIC 3. Extract features for electricity load forecasting
# MAGIC 4. Write to Delta table
# MAGIC
# MAGIC **Target Prefectures**: Tokyo, Osaka, Hokkaido, Aichi, Fukuoka, Okinawa, Miyagi, Hiroshima, Kyoto, Kanagawa
# MAGIC
# MAGIC **Target Table**: `main.electricity_forecasting.jma_weather_forecasts`

# COMMAND ----------

# DBTITLE 1,Setup and Configuration
import requests
import json
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import *
from datetime import datetime, timedelta
import time

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
TABLE_NAME = "jma_weather_forecasts"
FULL_TABLE_NAME = f"{CATALOG}.{SCHEMA}.{TABLE_NAME}"

# JMA API Configuration
JMA_FORECAST_URL = "https://www.jma.go.jp/bosai/forecast/data/forecast/{area_code}.json"
JMA_OVERVIEW_URL = "https://www.jma.go.jp/bosai/forecast/data/overview_forecast/{area_code}.json"

print(f"Target table: {FULL_TABLE_NAME}")

# COMMAND ----------

# DBTITLE 1,Prefecture Configuration
# Prefecture to JMA area code mapping
PREFECTURE_CONFIGS = {
    "Tokyo":     {"area_code": "130000", "temp_code": "44132"},
    "Osaka":     {"area_code": "270000", "temp_code": "62078"},
    "Hokkaido":  {"area_code": "014100", "temp_code": "14163"},
    "Aichi":     {"area_code": "230000", "temp_code": "51106"},
    "Fukuoka":   {"area_code": "400000", "temp_code": "82182"},
    "Okinawa":   {"area_code": "471000", "temp_code": "91197"},
    "Miyagi":    {"area_code": "040000", "temp_code": "34392"},
    "Hiroshima": {"area_code": "340000", "temp_code": "67437"},
    "Kyoto":     {"area_code": "260000", "temp_code": "61286"},
    "Kanagawa":  {"area_code": "140000", "temp_code": "46106"},
}

# Weather code mapping
WEATHER_CODE_MAP = {
    100: "Sunny", 101: "Sunny, partly cloudy", 102: "Sunny, occasional rain",
    110: "Sunny then cloudy", 111: "Sunny, later cloudy",
    200: "Cloudy", 201: "Cloudy, sometimes sunny", 202: "Cloudy with occasional rain",
    203: "Cloudy, sometimes rainy", 210: "Cloudy then sometimes sunny",
    211: "Cloudy then sunny", 214: "Cloudy then rainy",
    270: "Snow or rain", 281: "Cloudy with occasional snow or rain",
    300: "Rainy", 301: "Rainy, later cloudy", 302: "Rainy, with thunder",
    313: "Rainy then cloudy",
}

print(f"✅ Configured {len(PREFECTURE_CONFIGS)} prefectures for scraping")

# COMMAND ----------

# DBTITLE 1,JMA Scraping Functions
def fetch_jma_forecast(prefecture: str, area_code: str) -> dict:
    """Fetch weather forecast data from JMA API"""
    url = JMA_FORECAST_URL.format(area_code=area_code)
    
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; ElectricityForecastBot/1.0)",
            "Accept": "application/json,text/html,*/*",
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        return {"success": True, "data": data, "prefecture": prefecture}
    except Exception as e:
        print(f"❌ Error fetching {prefecture}: {e}")
        return {"success": False, "error": str(e), "prefecture": prefecture}

def parse_weather_data(api_response: dict) -> list:
    """Parse JMA API response into structured records"""
    if not api_response.get("success"):
        return []
    
    prefecture = api_response["prefecture"]
    data = api_response["data"]
    records = []
    
    try:
        # JMA returns forecast in nested structure
        for forecast_block in data:
            time_series = forecast_block.get("timeSeries", [])
            
            for series in time_series:
                time_defines = series.get("timeDefines", [])
                areas = series.get("areas", [])
                
                if not areas:
                    continue
                
                area = areas[0]  # Take first area
                weather_codes = area.get("weatherCodes", [])
                weathers = area.get("weathers", [])
                temps = area.get("temps", [])
                pops = area.get("pops", [])  # Precipitation probability
                
                for i, time_str in enumerate(time_defines):
                    record = {
                        "prefecture": prefecture,
                        "forecast_datetime": time_str,
                        "weather_code": int(weather_codes[i]) if i < len(weather_codes) and weather_codes[i] else None,
                        "weather_description": weathers[i] if i < len(weathers) else None,
                        "temperature": float(temps[i]) if i < len(temps) and temps[i] else None,
                        "precipitation_prob": int(pops[i]) if i < len(pops) and pops[i] else None,
                    }
                    records.append(record)
    except Exception as e:
        print(f"❌ Error parsing {prefecture}: {e}")
    
    return records

print("✅ Scraping functions defined")

# COMMAND ----------

# DBTITLE 1,Scrape Weather Data from All Prefectures
# Scrape weather data from all configured prefectures
all_weather_data = []

for prefecture, config in PREFECTURE_CONFIGS.items():
    print(f"Fetching {prefecture}...")
    api_response = fetch_jma_forecast(prefecture, config["area_code"])
    
    if api_response["success"]:
        records = parse_weather_data(api_response)
        all_weather_data.extend(records)
        print(f"  ✅ Got {len(records)} forecast records")
    else:
        print(f"  ❌ Failed: {api_response.get('error')}")
    
    # Be nice to the API
    time.sleep(0.5)

print(f"\n✅ Total records collected: {len(all_weather_data)}")

# COMMAND ----------

# DBTITLE 1,Create DataFrame and Add Features
if len(all_weather_data) == 0:
    print("❌ No data collected. Please check API connectivity.")
else:
    # Create pandas DataFrame
    weather_pdf = pd.DataFrame(all_weather_data)
    
    # Convert to PySpark DataFrame
    df = spark.createDataFrame(weather_pdf)
    
    # Parse forecast datetime and cast numeric columns to match existing schema
    df = df.withColumn("forecast_datetime", F.to_timestamp("forecast_datetime")) \
           .withColumn("weather_code", F.col("weather_code").cast("bigint")) \
           .withColumn("precipitation_prob", F.col("precipitation_prob").cast("bigint"))
    
    # Add weather description from code map
    weather_map_expr = F.create_map(
        *[F.lit(x) for pair in WEATHER_CODE_MAP.items() for x in pair]
    )
    df = df.withColumn("weather_label", weather_map_expr[F.col("weather_code")])
    
    # Derive simple weather category (Sunny, Cloudy, Rainy, Snowy)
    df = df.withColumn("weather_category",
        F.when(F.col("weather_code").between(100, 199), "Sunny")
         .when(F.col("weather_code").between(200, 299), "Cloudy")
         .when(F.col("weather_code").between(300, 399), "Rainy")
         .otherwise("Other")
    )
    
    # Add time features (cast to bigint to match existing schema)
    df = df.withColumn("forecast_date", F.to_date("forecast_datetime")) \
           .withColumn("day_of_week", F.dayofweek("forecast_datetime").cast("bigint"))
    
    # Add metadata and drop weather_description (not in existing schema)
    df = df.drop("weather_description") \
           .withColumn("scrape_timestamp", F.current_timestamp()) \
           .withColumn("data_source", F.lit("JMA_API"))
    
    print(f"✅ DataFrame created with {df.count():,} records")
    df.printSchema()
    display(df.limit(20))

# COMMAND ----------

# DBTITLE 1,Write to Delta Table
if len(all_weather_data) > 0:
    # Write to Delta table partitioned by prefecture
    df.write \
      .format("delta") \
      .mode("append") \
      .partitionBy("prefecture") \
      .option("mergeSchema", "true") \
      .saveAsTable(FULL_TABLE_NAME)
    
    print(f"✅ Data successfully written to {FULL_TABLE_NAME}")
else:
    print("⚠️ No data to write")

# COMMAND ----------

# DBTITLE 1,Optimize and Configure Table
# MAGIC %sql
# MAGIC -- Optimize the Delta table
# MAGIC OPTIMIZE electricity.forecasting.jma_weather_forecasts;
# MAGIC
# MAGIC -- Add table properties
# MAGIC ALTER TABLE electricity.forecasting.jma_weather_forecasts 
# MAGIC SET TBLPROPERTIES (
# MAGIC   'delta.autoOptimize.optimizeWrite' = 'true',
# MAGIC   'delta.autoOptimize.autoCompact' = 'true',
# MAGIC   'delta.deletedFileRetentionDuration' = 'interval 7 days'
# MAGIC );
# MAGIC
# MAGIC COMMENT ON TABLE electricity.forecasting.jma_weather_forecasts IS 
# MAGIC 'JMA (Japan Meteorological Agency) weather forecast data for electricity load forecasting. Source: JMA Official API';

# COMMAND ----------

# DBTITLE 1,Validation and Summary
# MAGIC %sql
# MAGIC -- Summary statistics
# MAGIC SELECT 
# MAGIC   prefecture,
# MAGIC   COUNT(*) as forecast_count,
# MAGIC   COUNT(DISTINCT forecast_date) as unique_dates,
# MAGIC   MIN(forecast_datetime) as earliest_forecast,
# MAGIC   MAX(forecast_datetime) as latest_forecast,
# MAGIC   ROUND(AVG(temperature), 2) as avg_temperature,
# MAGIC   ROUND(AVG(precipitation_prob), 2) as avg_precip_prob
# MAGIC FROM electricity.forecasting.jma_weather_forecasts
# MAGIC GROUP BY prefecture
# MAGIC ORDER BY prefecture;

# COMMAND ----------

# DBTITLE 1,Weather Category Distribution
# Analyze weather category distribution
category_df = spark.sql("""
  SELECT 
    prefecture,
    weather_category,
    COUNT(*) as count,
    ROUND(AVG(temperature), 1) as avg_temp
  FROM electricity.forecasting.jma_weather_forecasts
  WHERE weather_category IS NOT NULL
  GROUP BY prefecture, weather_category
  ORDER BY prefecture, count DESC
""")

print("\n🌤️ Weather Category Distribution:")
display(category_df)

print("\n✅ JMA Weather Data Scraping Complete!")
print(f"   Table: {FULL_TABLE_NAME}")
print(f"   Prefectures: {len(PREFECTURE_CONFIGS)}")
print(f"   Records: {len(all_weather_data):,}" if len(all_weather_data) > 0 else "   Records: 0")

# COMMAND ----------


