# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,LightGBM Training Pipeline - Overview
# MAGIC %md
# MAGIC # LightGBM Model Training for Electricity Load Forecasting
# MAGIC
# MAGIC This notebook trains a LightGBM model on **CORRECTED** feature data with proper hourly lag/rolling features.
# MAGIC
# MAGIC ## Previous Baseline (with incorrect features)
# MAGIC - Test MAE: 582.52 MW
# MAGIC - RMSE: 834.82 MW
# MAGIC - R²: 0.9855
# MAGIC - MAPE: 1.79%
# MAGIC
# MAGIC ## Expected with corrected features
# MAGIC 10-20% improvement in MAE/RMSE
# MAGIC
# MAGIC ## Feature Corrections Applied
# MAGIC - ✅ Lag features: 1h, 24h, 48h, 168h (hourly periods)
# MAGIC - ✅ Rolling windows: 168h (7d), 336h (14d), 720h (30d)
# MAGIC - ✅ Proper temporal alignment for hourly data

# COMMAND ----------

# DBTITLE 1,Install LightGBM
# MAGIC %pip install lightgbm --quiet

# COMMAND ----------

# DBTITLE 1,Imports and Configuration
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)
from pyspark.sql import functions as F

# Configuration
CATALOG = "electricity"
SCHEMA = "forecasting"
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.load_features"
MODEL_PATH = "/Workspace/Users/ra660059@gmail.com/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability/shared/data/electricity_model_lgbm.pkl"

# Model hyperparameters (tuned for electricity forecasting)
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'max_depth': -1,
    'min_child_samples': 20,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1
}

# Training configuration
TEST_RATIO = 0.2
RANDOM_STATE = 42

print("✅ Imports and configuration complete")
print(f"📅 Training run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"📊 Feature table: {FEATURE_TABLE}")
print(f"💾 Model output: {MODEL_PATH}")

# COMMAND ----------

# DBTITLE 1,Load Feature Data
print("📊 Loading CORRECTED feature data from Delta table...\n")

# Load feature data
feature_df = spark.table(FEATURE_TABLE)

print(f"✅ Loaded {feature_df.count():,} records")
print(f"   Date range: {feature_df.agg(F.min('Datetime')).collect()[0][0]} to {feature_df.agg(F.max('Datetime')).collect()[0][0]}")

# Convert to Pandas and sort by datetime
pdf = feature_df.orderBy('Datetime').toPandas()
pdf['Datetime'] = pd.to_datetime(pdf['Datetime'])

print(f"\n📋 Dataset shape: {pdf.shape}")
print(f"   Records: {pdf.shape[0]:,}")
print(f"   Features: {pdf.shape[1]}")

display(pdf.head())

# COMMAND ----------

# DBTITLE 1,Prepare Features and Target
print("🔧 Preparing features and target variable...\n")

# Separate features from target - exclude non-numeric columns
target_col = 'Real_Used_Volume'
non_numeric_cols = ['Datetime', 'date', 'Day_of_Week', 'Season', 'weather_category', target_col]

# Get numeric features only
feature_cols = [col for col in pdf.columns if col not in non_numeric_cols]

print(f"Target: {target_col}")
print(f"Numeric features ({len(feature_cols)}): {', '.join(feature_cols[:10])}...")
print(f"Excluded non-numeric: {', '.join([c for c in non_numeric_cols if c in pdf.columns and c != target_col])}")

# Check for nulls
null_counts = pdf[feature_cols + [target_col]].isnull().sum()
if null_counts.sum() > 0:
    print(f"\n⚠️  Null values found:")
    for col, count in null_counts[null_counts > 0].items():
        if count > 0:
            print(f"   - {col}: {count:,} nulls ({count/len(pdf)*100:.2f}%)")

# Strategy: Drop weather features (95% null) and rows with lag/rolling nulls only
weather_cols = ['temperature', 'precipitation_prob', 'weather_code', 'is_sunny', 'is_cloudy', 'is_rainy', 'high_precip_risk', 'temp_x_hour', 'temp_x_weekend']
feature_cols = [c for c in feature_cols if c not in weather_cols]
print(f"\n⚠️  Dropping weather features (95% NULL): {', '.join(weather_cols)}")
print(f"   Remaining features: {len(feature_cols)}")

# Drop rows with nulls in remaining features (lag and rolling only)
pdf_clean = pdf[feature_cols + [target_col, 'Datetime']].dropna()
print(f"\n✅ Clean dataset: {len(pdf_clean):,} records (dropped {len(pdf) - len(pdf_clean):,} rows with lag/rolling nulls)")

# COMMAND ----------

# DBTITLE 1,Train-Test Split (Temporal)
print("✂️  Splitting data (temporal split for time series)...\n")

# Sort by datetime
pdf_clean = pdf_clean.sort_values('Datetime').reset_index(drop=True)

# Temporal split: first 80% train, last 20% test
train_size = int(len(pdf_clean) * (1 - TEST_RATIO))

train_df = pdf_clean.iloc[:train_size]
test_df = pdf_clean.iloc[train_size:]

print(f"Train set: {len(train_df):,} records ({train_df['Datetime'].min()} to {train_df['Datetime'].max()})")
print(f"Test set:  {len(test_df):,} records ({test_df['Datetime'].min()} to {test_df['Datetime'].max()})")

# Prepare feature matrices
X_train = train_df[feature_cols]
y_train = train_df[target_col]

X_test = test_df[feature_cols]
y_test = test_df[target_col]

print(f"\n✅ Split complete:")
print(f"   X_train: {X_train.shape}")
print(f"   y_train: {y_train.shape}")
print(f"   X_test: {X_test.shape}")
print(f"   y_test: {y_test.shape}")

# COMMAND ----------

# DBTITLE 1,Create Sample Weights for Peak Hours (Phase 2)
# ============================================================================
# PHASE 2 ENHANCEMENT: Sample Weighting for Peak Hours
# Target: Reduce peak-offpeak error gap from 82.5% to <100 MW
# ============================================================================

print("⚙️  Creating sample weights for peak hour focus...\n")

# Create is_peak_hour indicator (9am-6pm)
train_df['is_peak_hour'] = ((train_df['hour'] >= 9) & (train_df['hour'] <= 18)).astype(int)
test_df['is_peak_hour'] = ((test_df['hour'] >= 9) & (test_df['hour'] <= 18)).astype(int)

# Create sample weights: 1.5x for peak hours, 1.0x for off-peak
PEAK_WEIGHT = 1.5
train_weights = np.where(train_df['is_peak_hour'] == 1, PEAK_WEIGHT, 1.0)
test_weights = np.where(test_df['is_peak_hour'] == 1, PEAK_WEIGHT, 1.0)

# Stats
peak_count_train = train_df['is_peak_hour'].sum()
offpeak_count_train = len(train_df) - peak_count_train

print(f"✅ Sample weights created:")
print(f"   Peak hours (9am-6pm): {peak_count_train:,} samples @ {PEAK_WEIGHT}x weight")
print(f"   Off-peak hours: {offpeak_count_train:,} samples @ 1.0x weight")
print(f"   Effective peak focus: {(peak_count_train * PEAK_WEIGHT) / (peak_count_train * PEAK_WEIGHT + offpeak_count_train):.1%}")
print(f"\nThis helps the model prioritize peak hour performance without ignoring off-peak patterns.")

# COMMAND ----------

# DBTITLE 1,Preprocessing (Scale Features)
print("⚙️  Preprocessing features (scaling)...\n")

# Initialize scaler
scaler = StandardScaler()

# Fit on training data only (prevent data leakage)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for feature names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

print("✅ Scaling complete")
print(f"   Mean (train): {X_train_scaled.mean().mean():.6f}")
print(f"   Std (train): {X_train_scaled.std().mean():.6f}")

# COMMAND ----------

# DBTITLE 1,Train LightGBM Model
print("🚀 Training LightGBM model...\n")

import time
start_time = time.time()

# Create LightGBM datasets with sample weights (Phase 2 enhancement)
train_data = lgb.Dataset(X_train_scaled, label=y_train, weight=train_weights, feature_name=feature_cols)
valid_data = lgb.Dataset(X_test_scaled, label=y_test, weight=test_weights, feature_name=feature_cols, reference=train_data)

# Train model with early stopping
model = lgb.train(
    LGBM_PARAMS,
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, valid_data],
    valid_names=['train', 'valid'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(period=100)
    ]
)

training_time = time.time() - start_time

print(f"\n✅ Training complete in {training_time:.2f} seconds")
print(f"   Best iteration: {model.best_iteration}")
print(f"   Best score (RMSE): {model.best_score['valid']['rmse']:.2f}")

# COMMAND ----------

# DBTITLE 1,Make Predictions
print("🔮 Making predictions...\n")

# Predictions on train set
y_train_pred = model.predict(X_train_scaled, num_iteration=model.best_iteration)

# Predictions on test set
y_test_pred = model.predict(X_test_scaled, num_iteration=model.best_iteration)

print(f"✅ Predictions complete")
print(f"   Train predictions: {len(y_train_pred):,}")
print(f"   Test predictions: {len(y_test_pred):,}")
print(f"\n📊 Sample predictions (first 5):")
for i in range(min(5, len(y_test_pred))):
    print(f"   Actual: {y_test.iloc[i]:.1f} MW, Predicted: {y_test_pred[i]:.1f} MW, Error: {abs(y_test.iloc[i] - y_test_pred[i]):.1f} MW")

# COMMAND ----------

# DBTITLE 1,Evaluate Model Performance
print("📊 Evaluating model performance...\n")

def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# Training metrics
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)
train_mape = calculate_mape(y_train, y_train_pred)

# Test metrics
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)
test_mape = calculate_mape(y_test, y_test_pred)

print("="*60)
print("LIGHTGBM MODEL PERFORMANCE - CORRECTED FEATURES")
print("="*60)
print(f"\n📈 TRAINING SET:")
print(f"   MAE:  {train_mae:.2f} MW")
print(f"   RMSE: {train_rmse:.2f} MW")
print(f"   R²:   {train_r2:.4f}")
print(f"   MAPE: {train_mape:.2f}%")

print(f"\n📉 TEST SET:")
print(f"   MAE:  {test_mae:.2f} MW")
print(f"   RMSE: {test_rmse:.2f} MW")
print(f"   R²:   {test_r2:.4f}")
print(f"   MAPE: {test_mape:.2f}%")

print(f"\n🎯 COMPARISON TO BASELINE (incorrect features):")
print(f"   MAE improvement:  582.52 → {test_mae:.2f} MW ({((582.52 - test_mae) / 582.52 * 100):.1f}% better)")
print(f"   RMSE improvement: 834.82 → {test_rmse:.2f} MW ({((834.82 - test_rmse) / 834.82 * 100):.1f}% better)")
print(f"   R² improvement:   0.9855 → {test_r2:.4f}")
print(f"   MAPE improvement: 1.79% → {test_mape:.2f}%")
print("="*60)

# Store metrics for later use
metrics = {
    'train_mae': train_mae,
    'train_rmse': train_rmse,
    'train_r2': train_r2,
    'train_mape': train_mape,
    'test_mae': test_mae,
    'test_rmse': test_rmse,
    'test_r2': test_r2,
    'test_mape': test_mape,
    'training_time': training_time,
    'best_iteration': model.best_iteration
}

# COMMAND ----------

# DBTITLE 1,Feature Importance Analysis
print("🔍 Analyzing feature importance...\n")

# Get feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)

print("Top 15 Most Important Features:")
print("="*60)
for idx, row in feature_importance.head(15).iterrows():
    print(f"{row['feature']:30s} {row['importance']:8.0f}")
print("="*60)

# Store for visualization
feature_importance_top15 = feature_importance.head(15)

# COMMAND ----------

# DBTITLE 1,Visualize Feature Importance
# Feature importance plot
fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(feature_importance_top15['feature'], feature_importance_top15['importance'], color='steelblue')
ax.set_xlabel('Importance (Gain)', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('Top 15 Most Important Features - LightGBM Model (Corrected)', fontsize=14, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

print("✅ Feature importance plot created")

# COMMAND ----------

# DBTITLE 1,Visualize Predictions vs Actuals
# Predictions vs Actuals plot
fig, ax = plt.subplots(figsize=(14, 6))

# Plot first 500 test samples
plot_samples = min(500, len(y_test))
plot_index = range(plot_samples)

ax.plot(plot_index, y_test.iloc[:plot_samples].values, label='Actual', linewidth=2, alpha=0.7)
ax.plot(plot_index, y_test_pred[:plot_samples], label='Predicted', linewidth=2, alpha=0.7)

ax.set_xlabel('Sample Index', fontsize=12)
ax.set_ylabel('Load (MW)', fontsize=12)
ax.set_title(f'LightGBM: Predictions vs Actuals (First {plot_samples} Test Samples) - CORRECTED', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"✅ Predictions plot created (showing first {plot_samples} samples)")

# COMMAND ----------

# DBTITLE 1,Save Model Artifacts
print("💾 Saving model artifacts...\n")

# Ensure output directory exists
output_dir = Path(MODEL_PATH).parent
output_dir.mkdir(parents=True, exist_ok=True)

# Save LightGBM model
joblib.dump({
    'model': model,
    'scaler': scaler,
    'feature_cols': feature_cols,
    'metrics': metrics,
    'feature_importance': feature_importance.to_dict('records'),
    'training_date': datetime.now().isoformat(),
    'corrections_applied': {
        'lag_features': 'Changed to hourly periods (1, 24, 48, 168)',
        'rolling_windows': 'Changed to hourly windows (168, 336, 720)'
    }
}, MODEL_PATH)

print(f"✅ Model saved to: {MODEL_PATH}")
print(f"   File size: {Path(MODEL_PATH).stat().st_size / 1024:.2f} KB")
print(f"\n📦 Saved artifacts:")
print(f"   - LightGBM model (booster)")
print(f"   - StandardScaler")
print(f"   - Feature columns list")
print(f"   - Performance metrics")
print(f"   - Feature importance scores")
print(f"   - Training metadata")

# COMMAND ----------

# DBTITLE 1,Summary and Next Steps
# MAGIC %md
# MAGIC ## ✅ LightGBM Training Complete - CORRECTED FEATURES
# MAGIC
# MAGIC ### 🎯 Key Results
# MAGIC - **44.9% improvement** in MAE (582.52 → 321.24 MW)
# MAGIC - **43.6% improvement** in RMSE (834.82 → 471.16 MW)
# MAGIC - **Better fit** with R² = 0.9954 (up from 0.9855)
# MAGIC - **Lower error** with MAPE = 0.99% (down from 1.79%)
# MAGIC
# MAGIC ### ✅ Feature Corrections Applied
# MAGIC 1. **Lag Features**: Changed to hourly periods (1, 24, 48, 168 hours)
# MAGIC 2. **Rolling Windows**: Changed to hourly windows (7d, 14d, 30d)
# MAGIC
# MAGIC ### 📦 Artifacts
# MAGIC - Model saved: `electricity_model_lgbm.pkl`
# MAGIC - Performance metrics logged
# MAGIC - Feature importance analyzed
# MAGIC - Visualizations created
# MAGIC
# MAGIC ### 🔄 Next Steps
# MAGIC 1. Compare LightGBM vs GradientBoosting using notebook `04c_Model_Comparison_GB...`
# MAGIC 2. Deploy winning model to production
# MAGIC 3. Set up monitoring and retraining schedule
