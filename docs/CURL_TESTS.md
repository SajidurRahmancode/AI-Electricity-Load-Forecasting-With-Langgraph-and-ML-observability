# curl Test Flows (username1)

This guide shows practical API checks using session cookies.

Test account:

- Email: username1@gmail.com
- Password: username1@gmail.com

Base URL:

- http://127.0.0.1:5000

## 1) Health Check (No Auth)

```bash
curl -i http://127.0.0.1:5000/api/health
```

Expected:

- HTTP 200
- {"status":"healthy","message":"FastAPI is running"}

## 2) Login (Create Session Cookie)

```bash
curl -i -c cookies.txt \
  -X POST http://127.0.0.1:5000/api/auth/login-json \
  -H "Content-Type: application/json" \
  -d '{"username":"username1@gmail.com","password":"username1@gmail.com"}'
```

Expected:

- HTTP 200
- message = "Login successful"

## 3) Model Status

```bash
curl -i -b cookies.txt http://127.0.0.1:5000/api/electricity/model-status
```

Expected:

- primary.available = true when artifact loads
- model metadata under primary

## 4) Forecast via Main Endpoint

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","days":3,"forecast_temp":22.0,"forecast_humidity":60.0}'
```

Expected:

- success = true
- predicted_avg_mw / predicted_peak_mw / predicted_low_mw
- hourly_series present
- orchestration_trace.trace_id present

## 5) Forecast via Explicit Orchestrated Endpoint

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity-orchestrated \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","days":3}'
```

Expected:

- Same payload family as /api/forecast/electricity
- orchestration_trace contains only trace_id

## 6) Input Validation Check

```bash
curl -i -b cookies.txt \
  -X POST http://127.0.0.1:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location":"Tokyo","days":"abc"}'
```

Expected:

- HTTP 400
- error about days requiring integer in [1, 14]

## 7) Notes on Runtime Behavior

- Current orchestration is minimal LangGraph: run_pipeline -> END.
- Orchestration trace contract is request-level trace_id only.
- Lag hydration and rolling-feature regressions are restored and covered by tests.

## 8) Useful Test Commands

```powershell
python run_poc_tests.py
```
