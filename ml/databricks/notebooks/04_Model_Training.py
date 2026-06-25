# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,⚠️ ARCHIVED - GradientBoosting Model (Replaced by LightGBM)
# MAGIC %md
# MAGIC # ⚠️ ARCHIVED: GradientBoosting Model Training
# MAGIC
# MAGIC ## **⛔ THIS NOTEBOOK IS DEPRECATED AND NO LONGER IN USE**
# MAGIC
# MAGIC **Replacement**: Use `04b_Model_Training_LightGBM` instead.
# MAGIC
# MAGIC **Reason**: LightGBM outperforms GradientBoosting by 45%+ on all metrics:
# MAGIC - **MAE**: 316 MW (LightGBM) vs 582 MW (GB) - 45.7% improvement
# MAGIC - **RMSE**: 463 MW (LightGBM) vs 835 MW (GB) - 44.5% improvement  
# MAGIC - **Inference Speed**: 26K predictions/sec (LightGBM) vs significantly slower (GB)
# MAGIC
# MAGIC **Migration Date**: June 2026
# MAGIC
# MAGIC **Archived Model**: This notebook trains a GradientBoosting model with MLflow tracking and registers it to Unity Catalog Model Registry.
# MAGIC
# MAGIC **Pipeline Steps**:
# MAGIC 1. Load engineered features from Delta table
# MAGIC 2. Split into train/test sets (temporal split)
# MAGIC 3. Train GradientBoosting Regressor
# MAGIC 4. Log metrics and artifacts with MLflow
# MAGIC 5. Register model to Unity Catalog Model Registry
# MAGIC 6. Set model alias for production deployment
# MAGIC
# MAGIC **Model**: GradientBoosting Regressor (sklearn)
# MAGIC
# MAGIC **Source Table**: `electricity.forecasting.load_features`
# MAGIC
# MAGIC **Target Registry**: `electricity.forecasting.electricity_load_model`

# COMMAND ----------

# DBTITLE 1,Setup and Imports
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pyspark.sql import functions as F

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.load_features"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.electricity_load_model"

print(f"Feature table: {FEATURE_TABLE}")
print(f"Model registry: {MODEL_NAME}")

# COMMAND ----------

# DBTITLE 1,Load Feature Data
# Load features from Delta table
features_df = spark.table(FEATURE_TABLE)

print(f"✅ Loaded {features_df.count():,} training records")
print(f"\nDate range: {features_df.agg(F.min('Datetime')).collect()[0][0]} to {features_df.agg(F.max('Datetime')).collect()[0][0]}")

# Convert to Pandas for sklearn
features_pdf = features_df.toPandas()
print(f"\n✅ Converted to Pandas: {len(features_pdf):,} rows, {len(features_pdf.columns)} columns")

# COMMAND ----------

# DBTITLE 1,Define Features and Target
# Define feature columns (exclude identifiers and target)
ID_COLS = ["Datetime", "date", "year", "month", "day_of_month"]
TARGET_COL = "Real_Used_Volume"
CATEGORICAL_COLS = ["Day_of_Week", "Season", "weather_category"]

# All numeric features
NUMERIC_FEATURES = [
    # Lag features
    "load_lag_1h", "load_lag_24h", "load_lag_48h", "load_lag_168h",
    # Rolling features
    "load_rolling_mean_7d", "load_rolling_mean_14d", "load_rolling_mean_30d",
    "load_rolling_std_7d", "load_rolling_std_14d",
    # Time features
    "hour", "Is_Weekend",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "month_sin", "month_cos",
    # Weather features
    "temperature", "precipitation_prob", "weather_code",
    "is_sunny", "is_cloudy", "is_rainy", "high_precip_risk",
    # Interaction features
    "temp_x_hour", "temp_x_weekend"
]

print(f"Features for training: {len(NUMERIC_FEATURES)}")
for feat in NUMERIC_FEATURES:
    print(f"  - {feat}")

# COMMAND ----------

# DBTITLE 1,Prepare Train/Test Split
# Temporal split: use last 20% of data for testing
features_pdf = features_pdf.sort_values("Datetime")

# Split point
split_idx = int(len(features_pdf) * 0.8)
split_date = features_pdf.iloc[split_idx]["Datetime"]

train_df = features_pdf.iloc[:split_idx]
test_df = features_pdf.iloc[split_idx:]

# Prepare X and y
X_train = train_df[NUMERIC_FEATURES]
y_train = train_df[TARGET_COL]

X_test = test_df[NUMERIC_FEATURES]
y_test = test_df[TARGET_COL]

print(f"✅ Train/Test split (temporal):")
print(f"   Train: {len(X_train):,} samples ({train_df['Datetime'].min()} to {train_df['Datetime'].max()})")
print(f"   Test:  {len(X_test):,} samples ({test_df['Datetime'].min()} to {test_df['Datetime'].max()})")
print(f"   Split date: {split_date}")

# COMMAND ----------

# DBTITLE 1,Build ML Pipeline
# Create preprocessing pipeline with imputation
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())
        ]), NUMERIC_FEATURES)
    ],
    remainder="drop"
)

# Create full pipeline with GradientBoosting
gb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42,
        verbose=0
    ))
])

print("✅ ML Pipeline created")
print("   Preprocessor: SimpleImputer (mean) + StandardScaler")
print("   Model: GradientBoostingRegressor")
print("   Hyperparameters:")
print(f"     - n_estimators: 200")
print(f"     - max_depth: 5")
print(f"     - learning_rate: 0.1")
print(f"     - subsample: 0.8")

# COMMAND ----------

# DBTITLE 1,Train Model with MLflow Tracking
# Set MLflow experiment
mlflow.set_experiment("/Users/ra660059@gmail.com/electricity-load-forecasting")

# Start MLflow run
with mlflow.start_run(run_name=f"electricity_load_gb_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
    
    # Log parameters
    mlflow.log_param("model_type", "GradientBoostingRegressor")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_param("subsample", 0.8)
    mlflow.log_param("n_features", len(NUMERIC_FEATURES))
    mlflow.log_param("train_samples", len(X_train))
    mlflow.log_param("test_samples", len(X_test))
    mlflow.log_param("split_date", str(split_date))
    
    # Train model
    print("\n🚀 Training model...")
    gb_pipeline.fit(X_train, y_train)
    print("✅ Training complete!")
    
    # Make predictions
    y_train_pred = gb_pipeline.predict(X_train)
    y_test_pred = gb_pipeline.predict(X_test)
    
    # Calculate metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    train_mape = np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100
    
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    test_mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
    
    # Log metrics
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("train_rmse", train_rmse)
    mlflow.log_metric("train_r2", train_r2)
    mlflow.log_metric("train_mape", train_mape)
    
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_rmse", test_rmse)
    mlflow.log_metric("test_r2", test_r2)
    mlflow.log_metric("test_mape", test_mape)
    
    # Log feature importance
    feature_importance = gb_pipeline.named_steps['regressor'].feature_importances_
    # Get feature names from the preprocessor
    feature_names = gb_pipeline.named_steps['preprocessor'].get_feature_names_out()
    # Clean up feature names (remove transformer prefixes)
    cleaned_names = [name.split('__')[-1] if '__' in name else name for name in feature_names]
    
    importance_df = pd.DataFrame({
        "feature": cleaned_names,
        "importance": feature_importance
    }).sort_values("importance", ascending=False)
    
    mlflow.log_text(importance_df.to_csv(index=False), "feature_importance.csv")
    
    # Infer signature
    signature = infer_signature(X_train, y_train_pred)
    
    # Log model
    mlflow.sklearn.log_model(
        gb_pipeline,
        "model",
        signature=signature,
        registered_model_name=MODEL_NAME
    )
    
    run_id = run.info.run_id
    print(f"\n✅ Model logged to MLflow")
    print(f"   Run ID: {run_id}")

print("\n📊 Training Metrics:")
print(f"   Train - MAE: {train_mae:.2f} MW, RMSE: {train_rmse:.2f} MW, R²: {train_r2:.4f}, MAPE: {train_mape:.2f}%")
print(f"   Test  - MAE: {test_mae:.2f} MW, RMSE: {test_rmse:.2f} MW, R²: {test_r2:.4f}, MAPE: {test_mape:.2f}%")

# COMMAND ----------

# DBTITLE 1,Feature Importance Analysis
# Display top feature importances
print("\n🔍 Top 15 Feature Importances:")
print(importance_df.head(15).to_string(index=False))

# Visualize
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.barh(importance_df.head(15)["feature"], importance_df.head(15)["importance"])
plt.xlabel("Importance")
plt.title("Top 15 Feature Importances")
plt.gca().invert_yaxis()
plt.tight_layout()
display(plt.gcf())
plt.close()

# COMMAND ----------

# DBTITLE 1,Prediction vs Actual Visualization
# Visualize predictions vs actuals (sample)
sample_size = min(500, len(test_df))
sample_test = test_df.head(sample_size)
sample_pred = y_test_pred[:sample_size]

plt.figure(figsize=(14, 6))
plt.plot(range(sample_size), sample_test[TARGET_COL].values, label="Actual", alpha=0.7, linewidth=1.5)
plt.plot(range(sample_size), sample_pred, label="Predicted", alpha=0.7, linewidth=1.5)
plt.xlabel("Sample Index")
plt.ylabel("Electricity Load (MW)")
plt.title(f"Electricity Load Prediction - Test Set (First {sample_size} samples)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
display(plt.gcf())
plt.close()

print(f"\n✅ Predictions look good with MAE of {test_mae:.2f} MW on test set")

# COMMAND ----------

# DBTITLE 1,Register Model to Unity Catalog
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Get the latest version
latest_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
if latest_versions:
    latest_version = max([int(v.version) for v in latest_versions])
    
    # Set alias for production
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=latest_version
    )
    
    print(f"\n✅ Model registered to Unity Catalog")
    print(f"   Model name: {MODEL_NAME}")
    print(f"   Version: {latest_version}")
    print(f"   Alias: champion")
    print(f"\n   Model is ready for serving!")
else:
    print("\n⚠️ No model versions found. Please check MLflow logs.")

# COMMAND ----------

# DBTITLE 1,Model Summary
# MAGIC %md
# MAGIC ## ✅ Model Training Complete!
# MAGIC
# MAGIC **Next Steps**:
# MAGIC 1. **Deploy Model**: Create a Model Serving endpoint for real-time inference
# MAGIC 2. **Monitor Performance**: Track model predictions and drift using MLflow
# MAGIC 3. **Schedule Retraining**: Set up periodic retraining with new data
# MAGIC
# MAGIC **Model Details**:
# MAGIC - **Algorithm**: GradientBoosting Regressor
# MAGIC - **Features**: Lag features, rolling statistics, calendar features, weather data
# MAGIC - **Registry**: Unity Catalog Model Registry
# MAGIC - **Alias**: champion (production-ready)
# MAGIC
# MAGIC **Usage**:
# MAGIC ```python
# MAGIC import mlflow
# MAGIC
# MAGIC # Load model
# MAGIC model_uri = f"models:/{MODEL_NAME}@champion"
# MAGIC model = mlflow.sklearn.load_model(model_uri)
# MAGIC
# MAGIC # Make predictions
# MAGIC predictions = model.predict(X_new)
# MAGIC ```

# COMMAND ----------


