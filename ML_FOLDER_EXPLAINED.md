# ML Folder — Complete Code Explanation

> **Path**: `backend/ml/` | **11 files** | **Role**: Everything related to machine learning — model loading, feature building, prediction, training data, baselines, and post-processing.

---

## How the ML Folder Fits in the Full System

```
HTTP Request → Controller → Service → ML FOLDER → Response
                                        │
                    ┌───────────────────┼───────────────────────┐
                    │                   │                       │
              artifact_loader.py   electricity_feature_rows.py  diurnal_profile.py
              (load .pkl model)    (build 50+ feature columns)  (time-of-day correction)
                    │                   │
              lag_hydration.py     feature_engineering.py
              (get past load       (training-time feature
               from database)       extraction from CSV)
```

---

## File 1: `artifact_loader.py` (115 lines)

**What it does**: Loads the trained model file (`.pkl`) from disk into memory. Think of it as the "model file opener."

The trained model is saved as a Python dictionary using `joblib` (a library for saving/loading Python objects). The `.pkl` file contains:
- `pipeline` — the actual sklearn model that makes predictions
- `feature_names` — list of column names the model expects
- `model_type` — "GradientBoosting"
- `test_metrics` — R², MAE, MAPE from training evaluation
- `trained_at` — when the model was trained
- `feature_importances` — which features matter most

### Class: `ModelArtifactLoader`

#### `__init__(self, pkl_path=None)` — line 24
**What it does**: Stores the file path and prepares empty slots for the model.
```python
self.pkl_path = pkl_path or "data/electricity_model_gb.pkl"  # where to find the model file
self._artifact = None      # will hold the loaded model dict
self._lock = threading.Lock()  # prevents two threads from loading simultaneously
self._load_error = None    # stores error message if loading fails
```
**Why the lock?** If 10 users send requests at the same second, 10 threads might try to load the model at the same time. The lock ensures only one thread loads it; others wait and then use the cached result.

#### `load(self)` — line 36
**What it does**: Opens the `.pkl` file and reads the model into memory. Uses **double-checked locking**:
```
1. Is model already loaded? → return True (fast path, no lock needed)
2. Acquire lock
3. Is model already loaded? → return True (another thread loaded it while we waited)
4. Actually load the file with joblib.load()
5. Log the model metrics (R², MAE, MAPE)
```
**Why check twice?** Thread A and Thread B both see `_artifact is None`. Thread A gets the lock and loads. Thread B gets the lock next — without the second check, it would load again unnecessarily.

**Returns**: `True` if model is ready, `False` if file is missing or corrupted.

#### `artifact` (property) — line 74
**What it does**: Returns the loaded model dictionary, or `None` if not loaded yet.

#### `is_available(self)` — line 79
**What it does**: Calls `load()` and returns whether the model is usable. This is what the rest of the system calls to check "can we make predictions?"

#### `get_model_info(self)` — line 83
**What it does**: Returns a dictionary with model metadata for the `/api/electricity/model-status` endpoint. Includes:
- `available` — True/False
- `model_type` — "GradientBoosting"
- `num_features` — how many input columns the model uses
- `test_metrics` — R², MAE, MAPE
- `top_features` — the 10 most important features sorted by importance score

---

## File 2: `electricity_feature_rows.py` (232 lines)

**What it does**: Builds a single row of data (one prediction) with all 50+ features the model needs. This is used at **inference time** (when making predictions), not during training.

### Constants

#### `DEFAULTS` — line 17
**What it does**: Default values for every input when the caller doesn't provide them. These are **training-data medians** — the middle values from the training dataset.
```python
DEFAULTS = {
    "gen_capacity_mw":    200.0,    # power generation capacity in MW
    "belnder_forecast":   1076.5,   # BELNDER market forecast volume
    "forecast_temp":      16.6,     # temperature in Celsius
    "forecast_humidity":  64.5,     # humidity in %
    ...
}
```
**Why medians?** If you don't know the temperature, using the median (middle value) is safer than 0 or a random guess. It produces a "neutral" prediction.

#### `DOW_MAP` — line 35
**What it does**: Converts day names to numbers. `"monday" → 0`, `"sunday" → 6`.

#### `SEASON_FOR_MONTH` — line 41
**What it does**: Maps month number to season. `1 → "Winter"`, `6 → "Summer"`, etc.

### Function: `build_feature_row(load_lag_values, **kwargs)` — line 49

**What it does**: The most important function in this file. Takes prediction parameters (temperature, humidity, datetime, etc.) and constructs a single-row pandas DataFrame with ALL 50+ columns the model needs.

**Step by step:**
1. Parse the datetime string → extract hour, minute, month, day
2. **Cyclical encoding** — convert hour and month to sin/cos pairs:
   ```python
   hour_sin = sin(2π × hour / 24)    # hour 0 → 0.0, hour 6 → 1.0, hour 12 → 0.0
   hour_cos = cos(2π × hour / 24)    # hour 0 → 1.0, hour 6 → 0.0, hour 12 → -1.0
   ```
   **Why sin AND cos?** `sin` alone can't tell apart hour 6 (sin=1.0) from hour 18 (sin=-1.0, wait that works). Actually the real issue: `sin` alone can't distinguish hour 3 from hour 9 (both have the same `|sin|` value). With both sin AND cos, every hour maps to a unique (x,y) point on a circle.

3. **Day of week** — numeric 0-6 from the string name
4. **Grid capacity** — `net_capacity = Gen_Capacity - Planned_Outage`
5. **Weather features** — temperature, humidity, solar, wind, rain, cloud (from request or defaults)
6. **Weather lag features** — temperature 1h ago, 3h ago, 12h ago, 24h ago, 48h ago (approximated from current temp if not available)
7. **Load lag features** — actual electricity demand 1h ago, 2h ago, ... 7 days ago (from `load_lag_values` parameter)
8. **Rolling statistics** — rolling mean and standard deviation of past load values
9. **Calendar flags** — `Is_Holiday`, `Is_Weekend`, `Is_School_Break`, `Is_Major_Event`

**Returns**: `(DataFrame with one row, list of degraded reasons)`

### Function: `heuristic_fallback_estimate(**kwargs)` — line 172

**What it does**: Emergency backup prediction when the trained model is unavailable. Uses basic physics/common sense instead of ML:

```
base_load = BELNDER_Forecast (market forecast, ~1076 MW)

Adjustments:
  + diurnal: +8% at peak hours, -8% at night (sinusoidal curve)
  + temperature: +1.2% per degree above 18°C (more AC usage)
  + humidity: +0.2% per 10% above 60% (more cooling)
  - weekend: -3% (less commercial activity)
  - holiday: -5% (even less activity)

prediction = base_load × (1 + all adjustments)
```

**Returns**: `(predicted_MW, lower_bound_MW, upper_bound_MW)`

### Function: `interpolate_hourly_temp(hour, temp_min, temp_max)` — line 215

**What it does**: When you only know today's minimum and maximum temperature, this estimates the temperature at any specific hour using a sinusoidal (sine wave) curve.

```
Coldest at 5 AM, hottest at 2 PM (realistic daily temperature pattern)
```

**Formula**: `mid ± amplitude × cos(phase)` where phase shifts so minimum is at hour 5.

---

## File 3: `lag_hydration.py` (171 lines)

**What it does**: Fills in the "load lag" features — what was the actual electricity demand 1 hour ago, 2 hours ago, 24 hours ago, etc. These are the model's most important features after BELNDER.

### Constant: `LAG_SPECS` — line 15
**What it does**: Defines all 7 lag features the model needs:
```python
LAG_SPECS = [
    ("Real_Used_Volume_Lag_1H",  "real_used_volume_lag_1h",  1),    # 1 hour ago
    ("Real_Used_Volume_Lag_2H",  "real_used_volume_lag_2h",  2),    # 2 hours ago
    ("Real_Used_Volume_Lag_4H",  "real_used_volume_lag_4h",  4),    # 4 hours ago
    ("Real_Used_Volume_Lag_12H", "real_used_volume_lag_12h", 12),   # 12 hours ago
    ("Real_Used_Volume_Lag_24H", "real_used_volume_lag_24h", 24),   # 24 hours ago
    ("Real_Used_Volume_Lag_48H", "real_used_volume_lag_48h", 48),   # 2 days ago
    ("Real_Used_Volume_Lag_7D",  "real_used_volume_lag_7d",  168),  # 7 days ago
]
```

### Function: `query_recent_actual_loads(location, as_of, lookback_hours=216)` — line 26

**What it does**: Queries the database for recent forecast results to use as "surrogate actuals." Since we don't have real-time TEPCO demand data in the app, we use our own past predictions as approximations.

**Steps:**
1. Normalize location to a slug (e.g., "Tokyo, Japan" → "tokyo_japan")
2. Calculate how far back to look (default 9 days = 216 hours)
3. Query `LoadForecast` table: `WHERE location = slug AND datetime BETWEEN (now - lookback) AND now`
4. Return list of `(datetime, predicted_mw)` tuples

**Why 9 days?** The longest lag feature is 7 days (168 hours). 9 days gives a buffer.

### Function: `resolve_load_lag_values(location, dt, kwargs)` — line 75

**What it does**: The main function. Resolves ALL 7 lag features + 4 rolling statistics using a **three-tier fallback** for each value:

```
For each lag (1H, 2H, 4H, 12H, 24H, 48H, 7D):
  1. Was the value explicitly provided in the request? → use it
  2. Can we find a close-enough value from the DB history? → use it
  3. Neither available? → use BELNDER_Forecast as default (and mark as "degraded")
```

**Finding "close enough" from DB** (line 123):
```python
nearest_dt, nearest_val = min(
    series,
    key=lambda item: abs((item[0] - lag_target).total_seconds()),
)
```
This finds the DB record whose timestamp is closest to what we need. If we need "load at 2 hours ago" and we have records at 1.5h and 2.5h ago, it picks the closer one.

**Rolling statistics** (lines 136-166):
After resolving the 7 lags, it computes 4 rolling stats:
- `RollingMean_4H` — average of recent 4 hours of load
- `RollingMean_24H` — average of recent 24 hours
- `RollingStd_24H` — standard deviation of recent 24 hours (how much load fluctuates)
- `RollingMax_24H` — peak load in the last 24 hours

**Returns**: `(dict of feature_name → float_value, list of degraded reasons)`

---

## File 4: `feature_engineering.py` (178 lines)

**What it does**: Transforms raw CSV training data into model-ready features. This is the **training-time** equivalent of `electricity_feature_rows.py` (which is for inference-time).

### Constants

#### `TIER_A_FEATURES` — line 24
Features ALWAYS available at prediction time (calendar + weather):
```python
["hour", "hour_sin", "hour_cos", "month", "Is_Weekend", "Is_Holiday",
 "Forecast_Temperature(°C)", "Forecast_Humidity(%)", ...]
```

#### `TIER_B_FEATURES` — line 32
Features available from recent load history (lag features):
```python
["Real_Used_Volume_Lag_1H", "Real_Used_Volume_Lag_2H", ..., "RollingMean_24H"]
```

#### `TIER_C_FEATURES` (implicit — everything not in A or B)
Features NEVER available during forward forecasting (e.g., BELNDER_Forecast, Bidding_Volume). These are only in the training data, not available when making future predictions.

#### `DROP_COLS` — line 46
Columns to always remove (plant metadata, actual weather — things that are constant or not available at prediction time).

### Function: `build_features(df, keep_datetime=False)` — line 61

**What it does**: The main feature engineering pipeline. Takes raw training data and produces 50+ features.

**Step by step:**

1. **Parse and sort by datetime** (line 80-82):
   ```python
   df["Datetime"] = pd.to_datetime(df["Datetime"])
   df = df.sort_values("Datetime")  # chronological order is critical for lags
   ```

2. **Extract time components** (line 83-86):
   ```python
   df["hour"] = df["Datetime"].dt.hour     # 0-23
   df["minute"] = df["Datetime"].dt.minute  # 0-59
   df["month"] = df["Datetime"].dt.month    # 1-12
   ```

3. **Cyclical encoding** (line 87-90):
   ```python
   df["hour_sin"] = sin(2π × hour / 24)
   df["hour_cos"] = cos(2π × hour / 24)
   ```

4. **Day of week** (line 92-101):
   Map string "Monday" → 0, "Tuesday" → 1, etc.

5. **Net capacity** (line 103):
   ```python
   df["net_capacity"] = Gen_Capacity - Planned_Outage
   ```

6. **Temperature lag features** (line 112-122):
   ```python
   df["Forecast_Temp_Lag_1H"]  = temp.shift(2)     # 2 rows = 1 hour (data is half-hourly)
   df["Forecast_Temp_Lag_24H"] = temp.shift(48)    # 48 rows = 24 hours
   df["Forecast_Temp_Lag_3H"]  = temp.shift(6)
   df["Forecast_Temp_Lag_12H"] = temp.shift(24)
   df["Forecast_Temp_Lag_48H"] = temp.shift(96)
   ```
   **CRITICAL**: `shift(2)` means "the value 2 rows ago." Since data is recorded every 30 minutes, 2 rows = 1 hour. This is easy to confuse — `shift(48)` is NOT 48 hours, it's 48 half-hours = 24 hours.

7. **Temperature rolling statistics** (line 119-122):
   ```python
   df["Forecast_Temp_RollingMean_6H"] = temp.rolling(window=12).mean()  # 12 half-hours = 6 hours
   df["Forecast_Temp_RollingStd_24H"] = temp.rolling(window=48).std()   # 48 half-hours = 24 hours
   ```

8. **Humidity and wind lags** (line 124-134): Same pattern as temperature.

9. **Load lag features** (line 140-152):
   ```python
   lag_steps = {
       "Real_Used_Volume_Lag_1H":  2,    # 2 half-hours = 1 hour
       "Real_Used_Volume_Lag_2H":  4,    # 4 half-hours = 2 hours
       "Real_Used_Volume_Lag_4H":  8,
       "Real_Used_Volume_Lag_12H": 24,
       "Real_Used_Volume_Lag_24H": 48,
       "Real_Used_Volume_Lag_48H": 96,
       "Real_Used_Volume_Lag_7D":  336,  # 336 half-hours = 7 days
   }
   ```

10. **Load rolling statistics with LEAKAGE PREVENTION** (line 155-161):
    ```python
    target_hist = target_series.shift(1)  # CRITICAL: shift by 1 to exclude current row
    df["RollingMean_4H"]  = target_hist.rolling(8).mean()
    df["RollingMean_24H"] = target_hist.rolling(48).mean()
    df["RollingStd_24H"]  = target_hist.rolling(48).std()
    df["RollingMax_24H"]  = target_hist.rolling(48).max()
    ```
    **Why `shift(1)` before rolling?** Without it, the rolling mean for row t would INCLUDE row t's actual value. That's cheating — the model would "see the answer" in its input features. `shift(1)` ensures it only sees past values.

11. **Calendar flags** (line 163-169):
    ```python
    df["Is_School_Break"] = [is_school_break(d) for d in dates]
    df["Is_Major_Event"]  = [is_major_event(d, loc) for d, loc in zip(dates, locations)]
    ```

12. **Drop unusable columns** (line 171-175): Remove constant columns and `Day_of_Week` (replaced by numeric `day_of_week_num`).

---

## File 5: `diurnal_profile.py` (109 lines)

**What it does**: Applies a time-of-day correction curve to model predictions. Without this, the model predicts roughly the same MW for every hour because its dominant feature (BELNDER_Forecast) is constant.

### Why is This Needed?

The trained model's #1 feature (`BELNDER_Forecast_Volume`, 63-85% importance) has the same value at all hours. So the model outputs ~1100 MW whether it's 3 AM or 3 PM. In reality:
- 3 AM: ~900 MW (low demand, people sleeping)
- 3 PM: ~1200 MW (peak demand, AC running)

The diurnal profile multiplies the flat prediction by a curve to create realistic daily shape.

### Data File: `data/diurnal_profile.json`
```json
{
  "base_profile": {"0": 0.90, "1": 0.88, ..., "14": 1.12, ..., "23": 0.93},
  "seasonal_profiles": {
    "Summer": {"0": 0.87, ..., "14": 1.18, ...},
    "Winter": {"0": 0.92, ..., "14": 1.08, ...}
  }
}
```
Numbers < 1.0 reduce the prediction (nighttime). Numbers > 1.0 increase it (daytime peak).

### Function: `load_diurnal_profile(profile_path=None)` — line 33

**What it does**: Reads the JSON file from disk and caches it in memory. Only reads the file once per process.

### Function: `get_diurnal_factor(hour, season=None, profile=None)` — line 68

**What it does**: Looks up the multiplier for a given hour and season.

**Priority**: seasonal profile (e.g., Summer at 2PM → 1.18) > base profile (2PM → 1.12) > 1.0 (no correction)

### Function: `apply_diurnal_correction(prediction, hour, season=None)` — line 93

**What it does**: The function called by the prediction service.
```python
corrected = prediction × diurnal_factor
# Example: 1100 MW × 0.90 = 990 MW at midnight
# Example: 1100 MW × 1.12 = 1232 MW at 2 PM
```

### Function: `reset_cache()` — line 104

**What it does**: Clears the cached profile. Used in testing to force a fresh file read.

---

## File 6: `data_loader.py` (118 lines)

**What it does**: Loads training data from CSV files with a **real-first fallback policy**. Always prefers real TEPCO data over synthetic data.

### Class: `DataSourceMetadata` — line 20

**What it does**: A simple container recording where the training data came from:
```python
@dataclass
class DataSourceMetadata:
    source_type: str       # "real" or "synthetic_fallback"
    source_path: str       # file path that was loaded
    used_fallback: bool    # True if synthetic data was used
    row_count: int         # number of rows loaded
    column_count: int      # number of columns loaded
```
**Why track this?** If a model was trained on synthetic data, its accuracy might be different. The observability dashboard shows this metadata so you know which data was used.

### Function: `_pick_data_path(real_data_path, fallback_csv_path, allow_synthetic_fallback)` — line 40

**What it does**: Decides which file to load:
```
1. Does real data file exist? → use it
2. Is synthetic fallback allowed AND does fallback file exist? → use it
3. Neither works? → raise FileNotFoundError
```

### Function: `load_training_dataframe(fallback_csv_path, real_data_path=None, allow_synthetic_fallback=True)` — line 84

**What it does**: The public API. Calls `_pick_data_path()` to choose the file, then `pd.read_csv()` to load it.

**Returns**: `(DataFrame, DataSourceMetadata)` — always paired so callers know the data source.

---

## File 7: `model_registry.py` (25 lines)

**What it does**: Smallest file. Just one utility function for normalizing region names.

### Function: `normalize_region_slug(region)` — line 8

**What it does**: Converts free-text location names to lowercase URL-safe slugs:
```python
"Tokyo, Japan"  → "tokyo_japan"
"  OSAKA  "     → "osaka"
""              → "default"
None            → "default"
```
**Why?** Database queries need consistent keys. "Tokyo", "tokyo", "TOKYO", and "Tokyo, Japan" should all match the same model and database records.

---

## File 8: `event_detector.py` (45 lines)

**What it does**: Determines if a date is a "major event" that affects electricity demand.

### Constant: `_LOCATION_EVENT_DATES` — line 11

City-specific notable dates:
```python
_LOCATION_EVENT_DATES = {
    "tokyo": {(1, 1), (3, 31), (12, 31)},   # New Year, fiscal year-end, NYE
    "osaka": {(1, 1), (3, 31), (12, 31)},
}
```

### Function: `is_major_event(day, location=None)` — line 25

**What it does**: Two checks:
1. Is this date in a **national holiday window**? (delegates to `holiday_calendar.is_major_public_holiday_window`)
2. Is this date a **city-specific event** for the given location?

Returns `True` if either matches.

**Why does this matter for prediction?** Major events change demand patterns — New Year has reduced commercial load, fiscal year-end might have late-night office activity.

---

## File 9: `baseline_models.py` (155 lines)

**What it does**: Implements three "naive" baseline models for benchmarking. These are deliberately simple so you can compare: "is our ML model actually better than just using yesterday's values?"

### Class: `BaselinePredictions` — line 15

Container for three prediction arrays:
```python
@dataclass
class BaselinePredictions:
    last_day: np.ndarray              # predictions from yesterday's values
    last_week_same_hour: np.ndarray   # predictions from last week same hour
    seasonal_naive: np.ndarray        # predictions from average of same day+hour in training data
```

### Function: `_series_with_fallback(values, fallback_value)` — line 27

**What it does**: Replaces any NaN or infinity values in an array with a safe fallback number. Some lag values are NaN for the first rows (no history exists yet).

### Function: `last_day_baseline(full_series, test_index, step_per_day=48)` — line 36

**What it does**: Predicts each time step using the value from exactly 24 hours ago.
```python
shifted = full_series.shift(48)  # 48 half-hours = 24 hours
```
**Example**: To predict Tuesday 3PM, use Monday 3PM's actual value.

### Function: `last_week_same_hour_baseline(full_series, test_index, step_per_day=48)` — line 58

**What it does**: Predicts each time step using the value from exactly 7 days ago.
```python
shifted = full_series.shift(48 * 7)  # 336 half-hours = 7 days
```
**Example**: To predict this Tuesday 3PM, use last Tuesday 3PM's actual value.

**Why 7 days?** Electricity demand has strong weekly patterns — weekdays look similar to each other, weekends look similar to each other.

### Function: `seasonal_naive_baseline(train_df, test_df, target_col)` — line 80

**What it does**: Predicts each time step using the **average** of all same-day-of-week + same-hour values from the training set.
```python
grouped = train_df.groupby(["day_of_week_num", "hour"])[target_col].mean()
# Example: average of ALL Monday-3PMs in training data → prediction for any Monday 3PM
```

### Function: `evaluate_baselines(full_df, train_df, test_df, target_col)` — line 113

**What it does**: Runs all three baselines and returns a `BaselinePredictions` object. Used during training to measure how much better the ML model is vs. naive approaches.

---

## File 10: `import_tepco_historical.py` (502 lines)

**What it does**: Converts raw TEPCO (Tokyo Electric Power Company) CSV demand data into training-ready format. This is a one-time data pipeline run before model training.

### Constants

#### `_TOKYO_MONTHLY_WEATHER` — line 42
Monthly average weather for Tokyo (JMA 1991-2020 normals). Used when real hourly weather data is unavailable.

#### `_HOLIDAY_WINDOWS` — line 59
Japanese public holidays as date ranges. Used to flag holidays in the training data.

#### `_YEARLY_CHUNKS` — line 99
Date ranges for Open-Meteo API calls (the API limits request size, so we chunk by year).

### Function: `_is_holiday(d)` — line 78

**What it does**: Returns 1 if the date falls within any Japanese holiday window, 0 otherwise. Simple date-range check.

### Function: `_fetch_open_meteo_chunk(start, end, cache_dir)` — line 108

**What it does**: Fetches historical weather data from the Open-Meteo API for a date range. Results are cached as JSON files so you don't hit the API repeatedly.

**Example API call**: Gets hourly temperature, humidity, wind speed, precipitation, cloud cover, and solar radiation for Tokyo.

### Function: `_build_weather_lookup(cache_dir, fetch=True)` — line 148

**What it does**: Combines all weather chunks into a single lookup dictionary:
```python
lookup["2024-01-15 14:00:00"] = {
    "temp": 8.5,
    "humidity": 45.2,
    "wind": 3.1,       # converted from km/h to m/s
    "rain": 0.0,
    "cloud": 2.5,      # converted from % to 0-10 scale
    "solar": 3.2,      # converted from W/m² to kWh/m²/day
}
```

### Function: `_parse_daily_csv(raw_bytes, filename, weather_lookup)` — line 221

**What it does**: Parses a single TEPCO CSV file. These are Shift-JIS encoded Japanese files with a specific format:
```
DATE,TIME,ACTUAL(万kW),FORECAST(万kW),UTILIZATION(%),SUPPLY(万kW)
2024/01/15,14:00,2850,2900,85.2,3350
```

**Key conversions:**
- `万kW × 10 = MW` (万 means "ten thousand", so 2850万kW = 28500 kW = 28500 / 1000 × 10 = 28500 MW... actually: 2850 × 10 = 28500 MW? No: 1万kW = 10MW, so 2850万kW = 28500 MW. The code does `float(actual_str) * 10.0` which converts 万kW to MW.)

**Encoding handling**: Tries Shift-JIS first, then CP932, then UTF-8 (Japanese CSV files use various encodings).

### Function: `import_tepco_historical(input_dir, output_path, ...)` — line 334

**What it does**: The main pipeline:
1. Find all `.csv` files in `data/tepco_raw/`
2. Build weather lookup from Open-Meteo (or cache)
3. Parse each CSV file → list of row dicts
4. Sort by datetime
5. Deduplicate (some CSVs overlap)
6. Write to `data/real_training_data.csv`

**Returns**: Summary dict with row counts, date range, demand min/max/mean.

### Function: `main()` — line 449

**What it does**: CLI entry point. Parses command-line arguments:
```bash
python -m backend.ml.import_tepco_historical              # full import with weather API
python -m backend.ml.import_tepco_historical --no-weather  # skip API, use monthly averages
python -m backend.ml.import_tepco_historical --weather-cache-only  # only cached weather
```

---

## File 11: `__init__.py` (empty)

**What it does**: Makes `backend/ml/` a Python package. No code inside.

---

## How All Files Work Together

### During Training (one-time):
```
import_tepco_historical.py     → data/real_training_data.csv (35,496 rows)
         │
data_loader.py                 → loads CSV into DataFrame
         │
feature_engineering.py         → adds 50+ features (lags, cyclical, calendar)
         │
baseline_models.py             → computes naive baselines for comparison
         │
train_electricity_model.py     → trains GradientBoosting → data/electricity_model_gb.pkl
(in backend/scripts/)
```

### During Prediction (every request):
```
HTTP request with {location, temp, humidity, days}
         │
electricity_model_service.py   → coordinates everything below
         │
artifact_loader.py             → loads the .pkl model from disk (once)
         │
lag_hydration.py               → queries DB for past load values
         │
electricity_feature_rows.py    → builds 50+ feature row from request + lags
         │
model.predict(features)        → sklearn GradientBoosting returns MW number
         │
diurnal_profile.py             → multiplies by time-of-day curve
         │
→ Response: { predicted_load_mw: 1050.5, confidence_band: [920, 1180] }
```

### Shared between Training and Prediction:
- `event_detector.py` — used by both `feature_engineering.py` (training) and `electricity_feature_rows.py` (inference)
- `model_registry.py` — used by `lag_hydration.py` to normalize region names

---

## Quick Reference: What Each Function Does

| File | Function | One-line purpose |
|------|----------|-----------------|
| `artifact_loader.py` | `ModelArtifactLoader.__init__` | Store the .pkl path and create a thread lock |
| | `load()` | Read .pkl file from disk (once, thread-safe) |
| | `is_available()` | Check if model is loaded and usable |
| | `get_model_info()` | Return model metadata dict for status endpoints |
| `electricity_feature_rows.py` | `build_feature_row()` | Build one prediction row with 50+ features |
| | `heuristic_fallback_estimate()` | Emergency prediction without ML model |
| | `interpolate_hourly_temp()` | Estimate hour-specific temp from daily min/max |
| `lag_hydration.py` | `query_recent_actual_loads()` | Query DB for past forecast values as surrogate actuals |
| | `resolve_load_lag_values()` | Resolve all 7 lag features + 4 rolling stats with 3-tier fallback |
| `feature_engineering.py` | `build_features()` | Transform raw training CSV into 50+ feature columns |
| `diurnal_profile.py` | `load_diurnal_profile()` | Read time-of-day correction JSON from disk |
| | `get_diurnal_factor()` | Look up multiplier for a given hour+season |
| | `apply_diurnal_correction()` | Multiply prediction by diurnal factor |
| | `reset_cache()` | Clear cached profile (for testing) |
| `data_loader.py` | `DataSourceMetadata` | Tracks whether data is real or synthetic |
| | `_pick_data_path()` | Choose real data > synthetic fallback > error |
| | `load_training_dataframe()` | Load CSV and return (DataFrame, metadata) |
| `model_registry.py` | `normalize_region_slug()` | "Tokyo, Japan" → "tokyo_japan" |
| `event_detector.py` | `is_major_event()` | Check national holidays + city-specific event dates |
| `baseline_models.py` | `last_day_baseline()` | Predict using yesterday's same-hour value |
| | `last_week_same_hour_baseline()` | Predict using last week's same-hour value |
| | `seasonal_naive_baseline()` | Predict using training-set average for same day+hour |
| | `evaluate_baselines()` | Run all 3 baselines and return results |
| `import_tepco_historical.py` | `_fetch_open_meteo_chunk()` | Fetch weather from Open-Meteo API (with caching) |
| | `_build_weather_lookup()` | Combine all weather chunks into datetime→weather dict |
| | `_parse_daily_csv()` | Parse one TEPCO Shift-JIS demand CSV into row dicts |
| | `import_tepco_historical()` | Full pipeline: read CSVs → enrich → dedupe → write training CSV |
| | `main()` | CLI entry point with argument parsing |
