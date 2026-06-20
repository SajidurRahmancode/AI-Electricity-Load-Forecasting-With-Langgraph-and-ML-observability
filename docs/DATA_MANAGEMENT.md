# Data Management Guide

This guide explains how data files are managed in this project, what's tracked in Git, and how to regenerate data locally.

---

## 📁 Data Directory Structure

```
shared/data/
├── tepco_real_multiyear.csv      # ✅ Tracked in Git (3.4MB combined file)
├── tepco real data/               # ❌ NOT tracked (1,527 daily files, regenerated)
│   ├── 20220401_power_usage.csv
│   ├── 20220402_power_usage.csv
│   └── ... (1,527 files)
├── jma_raw/                       # ❌ NOT tracked (scraped weather data)
└── *.parquet, *.json              # ❌ NOT tracked (intermediate data)
```

---

## 🎯 Git Strategy: Why This Approach?

### What's Tracked in Git:
✅ **`tepco_real_multiyear.csv`** (3.4MB)
- Combined/aggregated historical TEPCO electricity load data
- Ready-to-use for quick analysis
- Small enough for Git (< 5MB)

### What's NOT Tracked:
❌ **Daily TEPCO files** (`shared/data/tepco real data/`)
- 1,527 individual daily CSV files
- Cause Git timeouts (too many files)
- Can be regenerated from notebooks

❌ **JMA Weather Data** (`shared/data/jma_raw/`)
- Scraped from Japan Meteorological Agency
- Regenerated when needed

❌ **Intermediate Files** (`.parquet`, `.json`)
- Generated during processing
- Easily recreated

---

## 🔄 How to Regenerate Data Files

If you've cloned the repository or the data files are missing, regenerate them using the notebooks:

### 1️⃣ **TEPCO Daily Data Files**

**Source**: Combined file → Daily files

**Method**: The combined file `tepco_real_multiyear.csv` contains all the data. Daily files are NOT required for model training—they're an artifact from the original data ingestion process.

**If you need daily files for analysis**:
```python
import pandas as pd
from pathlib import Path

# Read combined file
df = pd.read_csv('shared/data/tepco_real_multiyear.csv', parse_dates=['datetime'])

# Create output directory
output_dir = Path('shared/data/tepco real data')
output_dir.mkdir(exist_ok=True)

# Split by date and save
for date, group in df.groupby(df['datetime'].dt.date):
    filename = output_dir / f"{date.strftime('%Y%m%d')}_power_usage.csv"
    group.to_csv(filename, index=False)
    
print(f"Generated {len(df['datetime'].dt.date.unique())} daily files")
```

**Notebook**: `ml/databricks/notebooks/01_TEPCO_Data_Ingestion` (if you need to re-scrape from source)

---

### 2️⃣ **JMA Weather Data**

**Source**: Japan Meteorological Agency (JMA) website

**Notebook**: `ml/databricks/notebooks/02_JMA_Weather_Scraping`

**Steps**:
1. Open the notebook
2. Configure date range (default: last 2 years)
3. Run all cells
4. Weather data saved to `shared/data/jma_raw/`

**Note**: Scraping may take time depending on date range. The notebook includes rate limiting to avoid overloading JMA servers.

---

### 3️⃣ **Feature Engineering Data**

**Source**: TEPCO + JMA data → Engineered features

**Notebook**: `ml/databricks/notebooks/03_Feature_Engineering`

**Steps**:
1. Ensure TEPCO and JMA data exist
2. Run the feature engineering notebook
3. Features saved as intermediate `.parquet` files

---

## 🚀 Quick Start (New Contributors)

If you've just cloned the repo:

### **Option A: Use Combined File Only (Recommended)**
1. The combined file `shared/data/tepco_real_multiyear.csv` is already in Git
2. Skip to training: Run `ml/databricks/notebooks/04_Model_Training`
3. No data regeneration needed!

### **Option B: Full Data Pipeline (If Updating Data)**
1. Run `01_TEPCO_Data_Ingestion` (scrape latest TEPCO data)
2. Run `02_JMA_Weather_Scraping` (scrape latest weather)
3. Run `03_Feature_Engineering` (create features)
4. Run `04_Model_Training` (train model)
5. Run `05_Model_Serving_Setup` (deploy endpoint)

---

## 📊 Data Size Reference

| Location | Size | File Count | Status |
|----------|------|------------|--------|
| `tepco_real_multiyear.csv` | 3.4 MB | 1 file | ✅ In Git |
| `tepco real data/` | ~16 MB | 1,527 files | ❌ Ignored |
| `jma_raw/` | ~1 MB | ~730 files | ❌ Ignored |
| **Total (if all generated)** | ~20 MB | ~2,260 files | - |

---

## 🔧 Troubleshooting

### Issue: "Git operations timing out"

**Cause**: Data files not properly ignored

**Solution**:
```bash
# Check .gitignore includes:
shared/data/tepco real data/
shared/data/jma_raw/
shared/data/*.parquet
shared/data/*.json

# Remove from Git tracking if already committed:
git rm -r --cached shared/data/tepco\ real\ data/
git rm -r --cached shared/data/jma_raw/
git commit -m "Remove data files from Git tracking"
```

### Issue: "Combined file missing after clone"

**Solution**:
- `tepco_real_multiyear.csv` should be in Git (tracked)
- If missing, check `.gitignore` doesn't have `*.csv` pattern
- Re-download from source or regenerate via notebook

### Issue: "Notebooks can't find data files"

**Solution**:
1. Check file paths in notebook match new monorepo structure:
   - Old: `data/tepco_real_multiyear.csv`
   - New: `shared/data/tepco_real_multiyear.csv`
2. Regenerate missing data using notebooks above

---

## 🎓 Best Practices

### ✅ DO:
- Keep the combined `tepco_real_multiyear.csv` file
- Use combined file for model training (fastest)
- Regenerate daily files only when needed for analysis
- Document any new data sources

### ❌ DON'T:
- Commit daily data files to Git
- Commit scraped weather data
- Commit intermediate `.parquet` files
- Store large binary files (use Unity Catalog tables instead)

---

## 🔗 Related Documentation

- [MONOREPO_MIGRATION_AUDIT.md](./MONOREPO_MIGRATION_AUDIT.md) - Migration details
- [DEVELOPER_SETUP_GUIDE.md](./DEVELOPER_SETUP_GUIDE.md) - Developer onboarding
- [../README.md](../README.md) - Project overview

---

## 📝 Data Update Workflow

When updating with new data:

1. **Scrape new data** (notebooks 01, 02)
2. **Update combined file**:
   ```python
   # Append new data to combined file
   new_data = pd.read_csv('shared/data/tepco real data/LATEST.csv')
   existing = pd.read_csv('shared/data/tepco_real_multiyear.csv')
   combined = pd.concat([existing, new_data]).drop_duplicates()
   combined.to_csv('shared/data/tepco_real_multiyear.csv', index=False)
   ```
3. **Commit only the combined file**:
   ```bash
   git add shared/data/tepco_real_multiyear.csv
   git commit -m "Update combined TEPCO data with [date range]"
   git push
   ```
4. **Daily files stay local** (ignored by Git)

---

## 💾 Alternative: Unity Catalog Tables

For production deployments, consider migrating to Unity Catalog tables:

```python
# Save to Unity Catalog
df.write.format("delta").mode("overwrite").saveAsTable("electricity.forecasting.tepco_data")

# Read from Unity Catalog
df = spark.table("electricity.forecasting.tepco_data")
```

**Benefits**:
- No Git size limits
- Versioned data (Delta Lake)
- Shared across team
- Better performance for large datasets

---

*Last Updated: 2025-02-17*