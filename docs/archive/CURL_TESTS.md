# curl Test Flows (username1)

This guide shows how to exercise the main features of the app using `curl` (or PowerShell) while logged in as the test user:

- **Email:** `username1@gmail.com`
- **Password:** `username1@gmail.com`

The examples assume the app is running on:

- `http://127.0.0.1:5000`

from the project root:

```powershell
cd "o:\portfolio\Github upload\AI Electricity Load Forecasting With Langgraph and ML observability"
```

---

## 1. Health Check (no auth)

```bash
curl -i http://127.0.0.1:5000/api/health
```

You should see `200 OK` and a small JSON payload like:

```json
{"status": "healthy", "message": "Flask API is running"}
```

---

## 2. Login with JSON Helper (Session Cookie)

Use the CSRF-exempt JSON login endpoint to create a Flask session and store it in `cookies.txt`.

### Bash / Git Bash / WSL

```bash
curl -i -c cookies.txt \
  -X POST http://127.0.0.1:5000/api/auth/login-json \
  -H "Content-Type: application/json" \
  -d '{"username":"username1@gmail.com","password":"username1@gmail.com"}'
```

You should see `200 OK` and a JSON body with `"message": "Login successful"`.

### Windows PowerShell

```powershell
curl.exe -i -c cookies.txt `
  -X POST http://127.0.0.1:5000/api/auth/login-json `
  -H "Content-Type: application/json" `
  -d '{"username":"username1@gmail.com","password":"username1@gmail.com"}'
```

> If you get a connection error, make sure `python app.py` is running in another terminal with the `.venv` environment activated.

---

## 3. Electricity Model Status & Prediction

### 3.1 Model Status

```bash
curl -i -b cookies.txt http://127.0.0.1:5000/api/electricity/model-status
```

If the models are trained and the numeric stack is healthy, you should see metadata for:

- `primary_source` — which model source is configured (`rf` or `canary`), read from `ELECTRICITY_PRIMARY_SOURCE` env
- `rf_model` (primary GradientBoosting model trained on real TEPCO data)
- `canary_model` (canary artifact at `ELECTRICITY_CANARY_MODEL_PATH`, if configured)
- `primary` (whichever is active based on `ELECTRICITY_PRIMARY_SOURCE`)

If the models are missing or cannot be loaded, you will see `available: false` and an error message.

### 3.2 Primary Electricity Forecast

Use the forecast-centric alias that delegates to the main electricity endpoint:

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{
    "location": "Tokyo",
    "days": 7,
    "forecast_temp": 20.0,
    "forecast_humidity": 65.0,
    "forecast_solar": 4.5,
    "forecast_wind": 6.0,
    "forecast_rain": 4.8,
    "forecast_cloud": 3.3,
    "is_holiday": 0,
    "belnder_forecast": 1076.5
  }'
```

> **Note:** `season` is auto-detected from the current month (Spring for Mar–May, Summer for Jun–Aug, etc.). You can still pass it explicitly to override.

On success you should see a JSON body with fields like:

- `success: true`
- `predicted_avg_mw`, `predicted_peak_mw`, `predicted_low_mw`
- `degraded_mode: false` (should be false when model artifact loads)
- `data_quality_notes` (informational soft notes, e.g. quantile pack status)
- `model_info` (R2, MAPE, MAE, model_type)
- `hourly_series` (per-hour predictions — rendered as a Chart.js line chart on the dashboard)

If the model is not available you will get `503` with an error explaining that the electricity model service is unavailable.

### 3.2a Horizon Comparison (24h / 48h / 72h)

Run three forecasts at different horizons for the same location to compare how prediction confidence degrades:

```bash
# 24-hour forecast
curl -s -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","horizon_hours":24}' | python -m json.tool | head -10

# 48-hour forecast
curl -s -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","horizon_hours":48}' | python -m json.tool | head -10

# 72-hour forecast
curl -s -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","horizon_hours":72}' | python -m json.tool | head -10
```

On the frontend dashboard, the **"Compare 24h / 48h / 72h"** button fires all 3 in parallel and renders:
- Side-by-side summary cards (avg/peak/low for each horizon)
- An overlaid Chart.js line chart with 3 colored lines (blue=24h, orange=48h, red=72h)

### 3.3 Forecast Health

```bash
curl -i -b cookies.txt \
  "http://127.0.0.1:5000/api/forecast/health?region=tokyo&max_age_hours=168"
```

Returns forecast quality business metrics including:

- `forecast_health` — MAPE, RMSE, bias, high-load miss rate, sample count
- `status_flags` — alert flags (`overall_status`: ok / warning / critical)
- `alert_thresholds` — configurable thresholds for each metric
- `snapshots` — recent historical health snapshots

Optional query params: `region` (default `all`), `window_size`, `high_load_quantile`, `max_age_hours` (default 168 = 7 days), `snapshot_limit`.

### 3.4 Submit Actual Load (Feedback Loop)

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/actual-load \
  -H "Content-Type: application/json" \
  -d '{
    "forecast_id": 42,
    "actual_load_mw": 1050.0,
    "region": "tokyo"
  }'
```

Or resolve by composite key instead of `forecast_id`:

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/actual-load \
  -H "Content-Type: application/json" \
  -d '{
    "region": "tokyo",
    "forecast_datetime": "2026-04-14T12:00:00",
    "horizon_hours": 24,
    "actual_load_mw": 1050.0
  }'
```

On success returns the updated health metrics and a `forecast_actual_link` record.

### 3.5 Orchestrated Electricity Forecast (LangGraph)

The orchestrated endpoint wraps the entire `ForecastPipeline` in a LangGraph `StateGraph` — adding conditional routing, JMA retry logic, and per-node tracing.

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity-orchestrated \
  -H "Content-Type: application/json" \
  -d '{
    "location": "Tokyo",
    "days": 3,
    "forecast_temp": 22.0,
    "forecast_humidity": 60.0
  }'
```

On success you should see the same prediction fields as `/api/forecast/electricity`, plus an `orchestration_trace` object:

- `trace_id` — unique trace identifier
- `route_decision` — `"full_model"` or `"degraded_path"`
- `jma_source` — where weather data came from (`"jma_live"`, `"request_or_upstream"`, `"defaults"`)
- `jma_retry_count` — number of JMA fetch retries before success
- `node_traces` — per-node timing and success/error status for all 7 graph nodes

You can also opt the standard endpoint into orchestration via env var:

```bash
# Set USE_LANGGRAPH_ORCHESTRATION=true in .env, then:
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location": "Tokyo", "days": 1}'
```

The response `method` field will show `electricity_model_rf_primary_orchestrated` when the graph path is active.

### 3.6 Drift Alert Configuration

```bash
curl -i -b cookies.txt \
  "http://127.0.0.1:5000/api/forecast/alert-config"
```

Returns drift alerting configuration and recent alert history:

- `webhook_configured` — whether `DRIFT_ALERT_WEBHOOK_URL` env var is set
- `webhook_url_masked` — masked webhook URL (last 8 chars visible)
- `last_alert_at` — ISO timestamp of the most recent critical-status alert
- `alert_count` — total alerts fired in this process
- `current_status_by_region` — last-known `overall_status` per region
- `recent_alerts` — last 20 alert payloads (newest first)

When `overall_status` transitions to `critical` (e.g. 2+ alert thresholds breached), the system:
1. Logs a `WARNING`-level message visible in the terminal
2. POSTs a JSON payload to `DRIFT_ALERT_WEBHOOK_URL` if configured

To demo the alert flow, submit several actual-load observations with large errors to trigger critical status, then check `/api/forecast/alert-config` to see the alert history.

### 3.7 Auto-Actual-Load Ingestion

The app schedules a daily background job that automatically fetches yesterday's hourly demand from TEPCO open data and ingests it via the feedback loop. This runs via APScheduler alongside the JMA scraper.

- **Env vars**: `ACTUAL_LOAD_INTERVAL_MINUTES` (default 1440 = daily), `ACTUAL_LOAD_SCHEDULER_ON_BOOT` (default `true`)
- **Data source**: TEPCO juyo CSV. Falls back to synthetic diurnal demand when the real URL is unreachable.
- **What happens**: For each of 24 hourly demand values, the job matches against existing `LoadForecast` rows and creates `ForecastActualLoadLink` records, feeding the observability health pipeline.

On boot you should see in the terminal:

```
✅ Actual-load ingestion scheduler started — interval: every 1440 minutes
```

The ingestion results are visible in the forecast health endpoint (section 3.3) as new matched actual/predicted pairs.

---

## 4. LangGraph Orchestrated Forecast

Refer to `backend/controllers/forecast_controller.py` and `backend/controllers/electricity_controller.py` for the full list of available `/api/forecast/*` and `/api/electricity/*` endpoints.

---

## 5. Health Trend Sparklines (Frontend)

The Forecast Health card on the dashboard now displays 4 trend sparklines computed from `ForecastHealthSnapshot` history:

| Sparkline | Color | Source field |
|-----------|-------|-------------|
| Miss Rate | orange `#f08c00` | `high_load_miss_rate_pct` |
| MAPE | green `#0ca678` | `mape_pct` |
| Bias % | red `#e03131` | `bias_pct` |
| RMSE MW | purple `#7048e8` | `rmse_mw` |

A date range label (e.g. "Apr 8 — Apr 15") shows the time span of the snapshot window. The default snapshot limit is now 50 (up from 20) for smoother trend lines.

Sparklines require at least 2 health snapshots. Submit actual-load observations (section 3.4) to generate snapshots, then refresh the dashboard to see trends.

---

## 6. What to Watch in the Terminal

While running these `curl` commands with the app running, the backend logs will show:

- Login attempts and successes from `/api/auth/login-json`.
- Electricity prediction requests and whether RF/GB models are available.
- Errors when models cannot be loaded or predictions fail.
- `DRIFT ALERT: region=... flipped ... -> critical` when health degrades.
- `⏰ Auto actual-load ingestion done: N/24 matched` from the scheduled job.

This makes it easy to correlate terminal output with each `curl` test while using the `username1@gmail.com` test account.
