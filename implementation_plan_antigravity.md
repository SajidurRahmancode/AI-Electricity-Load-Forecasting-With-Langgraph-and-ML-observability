# Replace JMA Scraping with Synthetic Weather Generator

Remove ~1,150 lines of live-scraping infrastructure and replace with a
46-line deterministic, seasonally-aware synthetic weather module.
Predictions remain meaningful because the generator uses real Japan
climate averages per month with per-day sinusoidal variation.

---

## Summary of Net Change

| | Lines |
|---|---|
| Deleted across 6 files | ~1,150 |
| Added (`synthetic_weather.py`) | 46 |
| Modified (controller + 3 support files) | ~25 |
| **Net reduction** | **~1,080 lines** |

---

## Proposed Changes

### Step 1 — Create the synthetic weather module

#### [NEW] `backend/ml/synthetic_weather.py`
Pure function module, zero imports beyond `math` and `datetime`.  
No network, no DB, no Flask context needed.

- `_JAPAN_CLIMATE` dict: 12 months × 7 floats (temp avg, spread, humidity, solar, wind, rain, cloud)
- `generate_day_features(month, day_offset) -> dict` — one day's features with sinusoidal variation
- `generate_daily_series(days, month=None) -> list[dict]` — pipeline-ready list of dicts

**46 lines total.**

---

### Step 2 — Modify the electricity controller

#### [MODIFY] `backend/controllers/electricity_controller.py`

Replace lines 74–108 (the entire JMA resolution block + `_pick()` helper, ~35 lines) with:

```python
# Resolve weather features from synthetic generator
from backend.ml.synthetic_weather import generate_daily_series
from datetime import datetime

month = datetime.now().month
jma_daily = generate_daily_series(days=days, month=month)
day0 = jma_daily[0] if jma_daily else {}
weather_source = 'synthetic'

eff_temp     = float(data.get('forecast_temp')     or day0.get('forecast_temp',     20.0))
eff_humidity = float(data.get('forecast_humidity') or day0.get('forecast_humidity', 65.0))
eff_solar    = float(data.get('forecast_solar')    or day0.get('forecast_solar',     4.5))
eff_wind     = float(data.get('forecast_wind')     or day0.get('forecast_wind',      6.0))
eff_rain     = float(data.get('forecast_rain')     or day0.get('forecast_rain',      4.8))
eff_cloud    = float(data.get('forecast_cloud')    or day0.get('forecast_cloud',     3.3))
```

Then update `common_kwargs` (line 124) to pass `jma_daily_features=jma_daily` — identical key, so `ForecastPipeline` and `ForecastOrchestrationGraph` need **zero changes**.

**Net: ~35 lines removed, ~15 added.**

---

### Step 3 — Remove the 4 JMA files

#### [DELETE] `backend/services/jma_scraper_service.py` (~495 lines)
#### [DELETE] `backend/infrastructure/jma_weather_features.py` (~477 lines)
#### [DELETE] `backend/controllers/scraper_controller.py` (~158 lines)
#### [DELETE] `backend/models/scraper.py` (32 lines)

---

### Step 4 — Patch the 3 wiring files

#### [MODIFY] `backend/controllers/__init__.py`
Remove 2 lines:
```python
# DELETE these two lines:
from backend.controllers.scraper_controller import register_scraper_routes
register_scraper_routes(api)
```

#### [MODIFY] `backend/models/__init__.py`
Remove 2 lines:
```python
# DELETE these two lines:
from backend.models.scraper import JMAScraperLog
'JMAScraperLog',   # in __all__
```

#### [MODIFY] `backend/__init__.py`
Remove 2 lines from `_LEGACY_MODULE_ALIASES`:
```python
# DELETE these two keys:
"routes_scraper":    "backend.controllers.scraper_controller",
"jma_scraper_service": "backend.services.jma_scraper_service",
"jma_weather_features": "backend.infrastructure.jma_weather_features",
```

---

### Step 5 — Update the LangGraph orchestration graph

#### [MODIFY] `backend/services/forecast_orchestration_graph.py`

Lines 12–15 import `resolve_jma_daily_forecasts` with a try/except:
```python
try:
    from backend.infrastructure.jma_weather_features import resolve_jma_daily_forecasts
except Exception:
    resolve_jma_daily_forecasts = None
```

Replace with:
```python
from backend.ml.synthetic_weather import generate_daily_series as resolve_jma_daily_forecasts_synthetic
resolve_jma_daily_forecasts = None   # no longer used by the graph directly
```

Also in `_node_resolve_weather` (lines 298–351), the entire `resolve_jma_daily_forecasts` branch can
be replaced with a direct call to `generate_daily_series`. The `_pipeline` still receives
`jma_daily_features` via `extra_kwargs` — nothing else in the graph changes.

---

### Step 6 — Drop JMA tests, add synthetic weather test

#### [DELETE] `test_jma_weather_features.py` (206 lines)
#### [DELETE] `test_jma_scraper_service_config.py` (~30 lines)

#### [NEW] `test_synthetic_weather.py` (~40 lines)
Fast, no DB, no app context needed:
```python
from backend.ml.synthetic_weather import generate_day_features, generate_daily_series

def test_all_months_produce_valid_features():
    for month in range(1, 13):
        f = generate_day_features(month, 0)
        assert -20 <= f["forecast_temp"] <= 45
        assert 0 <= f["forecast_humidity"] <= 100
        assert f["forecast_solar"] >= 0
        assert f["_temp_min"] < f["_temp_max"]

def test_series_length_matches_days():
    series = generate_daily_series(days=7, month=7)
    assert len(series) == 7

def test_day_variation_differs():
    d0 = generate_day_features(7, 0)
    d3 = generate_day_features(7, 3)
    assert d0["forecast_temp"] != d3["forecast_temp"]

def test_summer_hotter_than_winter():
    summer = generate_day_features(8, 0)
    winter = generate_day_features(1, 0)
    assert summer["forecast_temp"] > winter["forecast_temp"]
```

---

### Step 7 — Drop `jma_scraper_log` DB table via XAMPP

> [!IMPORTANT]
> XAMPP is running, so you can drop the table directly.
> This is optional — leaving it is harmless — but dropping it keeps the schema clean.

Run in phpMyAdmin or MySQL shell:
```sql
USE electricity_load_db;
DROP TABLE IF EXISTS jma_scraper_log;
```

---

### Step 8 — Clean up `.env` / `.env.example`

#### [MODIFY] `.env` and `.env.example`
Remove JMA-specific env vars (they are now unused):
```
JMA_SCRAPER_INTERVAL_MINUTES
JMA_SCRAPER_PREFECTURES
JMA_SCRAPER_SCOPE
JMA_STALENESS_HOURS
JMA_STRICT_LOCATION_MATCH
```

---

## Verification Plan

### Run existing tests (using `.venv` in root folder)

```powershell
# Activate venv
& "o:\portfolio\Github upload\AI Electricity Load Forecasting With Langgraph and ML observability\.venv\Scripts\Activate.ps1"

# Run new synthetic weather test (pure, no DB needed)
python -m pytest test_synthetic_weather.py -v

# Run pipeline tests (use DB via XAMPP)
python -m pytest test_forecast_pipeline.py test_forecast_orchestration_graph.py test_electricity_fallback_contract.py -v

# Run full test suite (skip any remaining JMA imports gracefully)
python -m pytest --ignore=test_frontend_smoke.py -v
```

### Manual smoke test (XAMPP running)

```powershell
# Start the app
& "o:\portfolio\Github upload\AI Electricity Load Forecasting With Langgraph and ML observability\.venv\Scripts\python.exe" app.py
```

Then in a second terminal:
```powershell
# Health check
curl http://localhost:5000/health

# Orchestrated forecast (should return weather_source: "synthetic")
curl -s -X POST http://localhost:5000/api/forecast/electricity-orchestrated `
  -H "Content-Type: application/json" `
  -d '{"location":"Tokyo","days":3}'
```

**Expected in response:**
- `"weather_source": "synthetic"`
- `"success": true`
- `hourly_series` has 72 entries (3 days × 24 hours)
- No 500 errors, no import errors in logs

---

## Open Questions

> [!NOTE]
> **DB table**: Leave `jma_scraper_log` table in XAMPP or drop it? It's harmless either way.
> The plan includes the DROP TABLE SQL but it's optional.yes remove it from where db is created in python code

> [!NOTE]
> **Frontend**: Does the frontend UI display `weather_source`? If so, the label will change
> from `"jma_cached"/"jma_live"` → `"synthetic"`. No functional change.
