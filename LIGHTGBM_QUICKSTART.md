# 🚀 LightGBM Quick Start Guide

## Step 1: Install LightGBM (1 minute)

```python
%pip install lightgbm==4.3.0
dbutils.library.restartPython()
```

## Step 2: Train LightGBM Model (5-10 minutes)

### Option A: Run Python Script
```bash
cd /Workspace/Users/ra660059@gmail.com/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability
python ml/training/train_electricity_model_lgbm.py
```

### Option B: Run Databricks Notebook
1. Navigate to: `ml/databricks/notebooks/04b_Model_Training_LightGBM`
2. Click "Run All"
3. Wait for completion

## Step 3: Compare Models (2 minutes)

1. Navigate to: `ml/databricks/notebooks/04c_Model_Comparison_GB_vs_LightGBM`
2. Click "Run All"
3. Review metrics and visualizations

## Step 4: Make Decision

**If LightGBM wins (MAE improved >10%)**:
- Proceed to Phase 3: Update job to include LightGBM training task
- Plan production rollout

**If results are close (<5% difference)**:
- Run extended backtesting
- Tune hyperparameters
- Consider ensemble approach

**If GB wins**:
- Review logs for issues
- Check feature alignment
- Try hyperparameter tuning

## Expected Timeline
- **Install**: 1 min
- **Train LightGBM**: 5-10 min
- **Compare**: 2 min
- **Total**: ~15 minutes

## Files Created
1. ✅ `ml/training/train_electricity_model_lgbm.py` - Training script
2. ✅ `ml/databricks/notebooks/04b_Model_Training_LightGBM.ipynb` - Training notebook
3. ✅ `ml/databricks/notebooks/04c_Model_Comparison_GB_vs_LightGBM.ipynb` - Comparison notebook
4. ✅ `ml/training/enhanced_features.py` - Feature engineering
5. ✅ `LIGHTGBM_PHASE1_2_COMPLETE.md` - Full documentation

## Outputs Expected
- `shared/data/electricity_model_lgbm.pkl` - Trained model
- `shared/data/electricity_model_lgbm_quantiles.pkl` - Uncertainty models
- MLflow experiment runs
- Unity Catalog model: `electricity.forecasting.electricity_load_model_lgbm`
- Comparison results table: `electricity.forecasting.model_comparison_results`

---
For full documentation, see: `LIGHTGBM_PHASE1_2_COMPLETE.md`
