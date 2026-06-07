# AI Electricity Load Forecasting — My ML & Infrastructure Contributions
### Internship Presentation | Spring 2026
**Sajidur Rahman | ID: 2120352**
Department of Computer Science & Engineering
Independent University, Bangladesh
Supervisor: Azwad Abid

---

## Slide 1: Title

# AI Electricity Load Forecasting
## My ML & Infrastructure Contributions

| | |
|---|---|
| **Student** | Sajidur Rahman (ID: 2120352) |
| **Degree** | B.Sc. in Computer Science |
| **Department** | CSE, Independent University, Bangladesh |
| **Supervisor** | Azwad Abid |
| **Term** | Spring 2026 |

> This presentation covers only my personal contributions — the machine learning pipeline and infrastructure modules — within a team-built FastAPI + LangGraph forecasting platform.

---

## Slide 2: What is Electricity Load Forecasting?

### Understanding the Pulse of the Power Grid

**The Concept**
- Electricity load forecasting is the process of predicting the future energy demand (load) of a specific region or grid.
- It involves analyzing historical consumption data, weather patterns, and calendar events to anticipate how much power will be needed at any given hour.

**Why is it Critical?**
- **Grid Stability:** Electricity must be generated exactly when it is consumed; grids cannot store massive amounts of energy easily.
- **Cost Efficiency:** Over-generating wastes fuel and money; under-generating causes blackouts and brownouts.
- **Renewable Integration:** Helps operators balance intermittent renewable sources (like solar and wind) by predicting baseline demand.
- **Resource Planning:** Enables utilities to schedule maintenance, dispatch reserves, and set accurate pricing tariffs.

> Accurately predicting the future load is the invisible engine that keeps the lights on and the grid financially viable.

---

## Slide 3: The Problem — Why This Needed Solving

### Grid Stability Depends on Load Forecasting — But Existing Tools Have a Cost

**The Core Challenge**
- Electricity utilities rely on accurate load forecasts for generation scheduling, reserve dispatching, and tariff setting
- Poor forecasting → over-provisioning waste **or** supply shortfall risk

**What's Wrong with Today's Stacks?**

| **Problem** | **Real-World Impact** |
|---|---|
| Proprietary weather APIs (e.g. Siemens EnergyIP, IBM Maximo) | Subscription costs; vendor lock-in; no offline use |
| Cloud-dependent inference pipelines | Sensitive load data sent to third parties; data sovereignty lost |
| No audit trail on model predictions | Cannot trace a bad forecast back to its model version or input features |
| No operational visibility | Silent failures — no latency tracking, no error logging |
| Training on features unavailable at inference | Time-travel data leakage → inflated training metrics that collapse in production |

**The Gap I Was Given to Fill**
> Small teams and utilities need a **local-first**, **zero-subscription** forecasting platform that is reproducible, auditable, and privately controlled.

---

## Slide 4: My Proposed Solution — How I Solved It

### A Local-First, Fully Traceable ML Forecasting Engine

**My Answer to Each Problem**

| **Problem** | **My Solution** |
|---|---|
| Paid weather APIs at inference time | Deterministic synthetic weather generator (JMA 1991–2020 normals) — zero external calls |
| Cloud-dependent model inference | `GradientBoostingRegressor` trained and run entirely on local hardware |
| No prediction audit trail | `LoadForecastAudit` table: `model_path`, `model_version`, `features_hash`, `request_fingerprint` |
| No operational visibility | `MLObservabilityService`: per-request JSONL traces + rolling p50/p95/p99 latency dashboard |
| Time-travel data leakage | `FORWARD_FORECAST_FEATURES` contract — explicitly blocks leakage-prone columns at train time |
| Silent model regression on retrain | Artifact quality gate (`_check_artifact_pin()`) — refuses overwrite unless MAE improves |

**The Result**
- 1–3 day structured load forecasts for Tokyo, produced **entirely offline**
- Real TEPCO dataset (36,312 hourly rows, 1,513 days) as training ground truth
- Model performance: **R² = 0.904**, **MAPE = 4.71%** on held-out test data
- Every forecast is traceable, auditable, and reproducible from the same inputs

> I didn't just build a model — I built the engineering guardrails that make a model safe to trust in production.

---

## Slide 5: My Role in the Project

### What I Built vs. What the Team Built

| **My Contributions (This Presentation)** | **Team's Contributions (Not Covered)** |
|---|---|
| GradientBoosting model training pipeline | LangGraph StateGraph orchestration graph |
| Feature engineering & forward-safe contract | Synthetic weather generator |
| Holiday/event detection calendar | FastAPI routers & Bootstrap 5 frontend |
| ML Observability service (JSONL + metrics) | MySQL schema & XAMPP infrastructure |
| Auth guard & logging infrastructure | Jinja2 UI templates & Chart.js dashboard |
| Artifact loader with thread-safe caching | User account management flows |

> My modules form the **predictive core** of the platform. The team's LangGraph pipeline calls my `backend/ml/` package to produce 1–3 day electricity load forecasts.

---

## Slide 6: Contributed Files

### My 10 Source Files — Roles at a Glance

| **File** | **Role** |
|---|---|
| `backend/ml/train_electricity_model.py` | GradientBoosting training; real-first TEPCO data policy; chronological split; artifact serialisation |
| `backend/ml/training_utils.py` | `build_pipeline()` — ColumnTransformer + GradientBoostingRegressor construction; quantile models; metrics |
| `backend/ml/feature_engineering.py` | Feature transformations and `FORWARD_FORECAST_FEATURES` forward-safe contract |
| `backend/ml/data_loader.py` | TEPCO CSV ingestion, cleaning, and provenance metadata |
| `backend/ml/artifact_loader.py` | Joblib `.pkl` artifact loading with thread-safe lazy caching and fail-fast semantics |
| `backend/ml/event_detector.py` | School-break and major-event flag detection (Tokyo/Osaka) |
| `backend/infrastructure/ml_observability.py` | `MLObservabilityService`: per-request JSONL traces, rolling p50/p95/p99 latency |
| `backend/infrastructure/auth_guard.py` | `require_auth` / `page_login_required` FastAPI dependency injection |
| `backend/infrastructure/logging_config.py` | Structured, thread-safe logging configuration (dev/prod modes) |
| `backend/infrastructure/holiday_calendar.py` | Japanese public holiday and school break lookup used in feature engineering |

---

## Slide 7: Data Pipeline

### `backend/ml/data_loader.py` — Deterministic TEPCO Ingestion

**Dataset**
- Real multi-year TEPCO electricity demand data
- **36,312 hourly rows** covering **1,513 days**
- Source type: `"real"` (primary) → falls back to `"default_csv"` if real data absent

**Real-First Data Policy**
- Explicit precedence: `real_data_path` is checked before `csv_path`
- No implicit fallbacks — file existence validated before loading
- Fails loudly if neither source is available (fail-fast)

**Provenance Tracking — `DataSourceMetadata`**
- Records: source type, file path, row count, column count
- Embedded in every trained artifact for full traceability
- Enables audit of exactly which dataset produced a given model

**Key Design Decision**
> Using real TEPCO data as the primary source ensures the model learns from genuine demand patterns rather than synthetic stand-ins, directly improving forecast accuracy.

---

## Slide 8: Calendar & Event Features

### `backend/infrastructure/holiday_calendar.py` + `backend/ml/event_detector.py`

**Why Calendar Features Matter**
- Electricity demand drops significantly during holidays and school breaks
- Demand spikes around year-end and fiscal transitions in Japan

**Japanese School Break Windows** (`holiday_calendar.py`)

| **Break** | **Period** |
|---|---|
| Summer | July 20 – August 31 |
| Winter | December 24 – January 7 (year-spanning) |
| Spring | March 20 – April 7 |

**High-Impact Public Holiday Windows**

| **Event** | **Period** | **Demand Effect** |
|---|---|---|
| New Year | Jan 1–3 | Suppressed |
| Golden Week | Apr 29 – May 5 | Suppressed |
| Obon | Aug 13–16 | Suppressed |
| Year-End | Dec 29–31 | Elevated |

**City-Specific Events** (`event_detector.py`)
- Tokyo & Osaka: fiscal year-end surge (Mar 31), New Year (Jan 1), year-end (Dec 31)
- Integrates with `is_major_public_holiday_window()` for combined flag

**Output Features:** `Is_Holiday` (binary), `Is_School_Break` (binary), `Is_Major_Event` (binary)

---

## Slide 9: Feature Engineering

### `backend/ml/feature_engineering.py` — Transformations Applied

**Cyclical Encoding** — captures periodicity without discontinuities
- Hour of day: `hour_sin = sin(2π × hour / 24)`, `hour_cos = cos(2π × hour / 24)`
- Month of year: `month_sin = sin(2π × month / 12)`, `month_cos = cos(2π × month / 12)`

**Lag Features** — temporal demand memory
- `lag_24h_load` — demand 24 hours prior (same time yesterday)
- `lag_168h_load` — demand 168 hours prior (same time last week)
- Cold-start rows dropped: first 168 rows removed where lags are unavailable

**Calendar & Weather Features**
- `day_of_week_num` (Monday=0 … Sunday=6)
- `Is_Weekend`, `Is_Holiday`, `Is_School_Break`, `Is_Major_Event`
- `Forecast_Temperature(°C)`, `Forecast_Humidity(%)`, `Forecast_CloudCover(0-10)`
- `Season` — ordinal-encoded: Spring < Summer < Autumn < Winter

**Inference Safety**
- At inference time, lag values fall back to a safe default (1,100 MW) when real load is unavailable
- All transformations are stateless — no accumulated runtime state

---

## Slide 10: Forward-Safe Feature Contract

### `FORWARD_FORECAST_FEATURES` — Preventing Data Leakage

**The Problem: Time-Travel Leakage**
- Some features (e.g. `net_capacity`, `Actual_Temperature`) are only known *after* the fact
- If used in training, the model learns patterns it cannot reproduce at live inference time
- Results in artificially inflated training metrics that collapse in production

**The Solution: Explicit Forward-Safe Subset**

| **Category** | **Features Included (34 total)** |
|---|---|
| Cyclical | `hour`, `hour_sin`, `hour_cos`, `month`, `month_sin`, `month_cos` |
| Calendar | `day_of_week_num`, `Is_Weekend`, `Is_Holiday`, `Is_School_Break` |
| Weather (forecast-only) | `Forecast_Temperature(°C)`, `Forecast_Humidity(%)`, `Forecast_CloudCover(0-10)`, `Season` |
| Lag | `lag_24h_load`, `lag_168h_load` |

**Deliberately Excluded from Inference**

| **Excluded Feature** | **Reason** |
|---|---|
| `net_capacity` | Requires actual outage data (post-event) |
| `Is_Major_Event` | Computed from real demand patterns (leakage risk) |
| `Actual_Temperature`, `Actual_*` weather | Actual readings unavailable at forecast time |
| `Plant_Area`, `Plant_Type` | Constant / all-NaN columns |

> The `FORWARD_FORECAST_FEATURES` constant is enforced by default in `train_electricity_model.py` — the training path filters columns before fitting.

---

## Slide 11: Model Architecture

### `backend/ml/training_utils.py` — Pipeline Construction

**scikit-learn Pipeline Structure**

```
Input Features (34 columns)
        │
        ▼
┌─────────────────────────────────┐
│       ColumnTransformer         │
│  ┌──────────────────────────┐   │
│  │  StandardScaler          │   │  ← All numeric features
│  └──────────────────────────┘   │
│  ┌──────────────────────────┐   │
│  │  OrdinalEncoder          │   │  ← Season column only
│  │  (Spring < Summer <      │   │
│  │   Autumn < Winter)       │   │
│  └──────────────────────────┘   │
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│   GradientBoostingRegressor     │
└─────────────────────────────────┘
        │
        ▼
  Predicted Load (MW)
```

**Hyperparameters**

| **Parameter** | **Value** | **Rationale** |
|---|---|---|
| `n_estimators` | 300 | Sufficient ensemble size for hourly patterns |
| `learning_rate` | 0.07 | Conservative; balances bias-variance |
| `max_depth` | 5 | Limits overfitting on temporal data |
| `min_samples_split` | 4 | Prevents splits on very small leaf nodes |
| `subsample` | 0.85 | Stochastic gradient boosting — reduces variance |
| `random_state` | 42 | Reproducibility |

---

## Slide 12: Training Pipeline

### `backend/ml/train_electricity_model.py` — End-to-End Flow

**7-Step Training Process**

1. **Load Data** — `data_loader.py` ingests real TEPCO CSV with provenance metadata
2. **Engineer Features** — `feature_engineering.py` applies all transformations; drops leakage-prone columns
3. **Drop Cold-Start Rows** — removes first 168 rows where lag_168h_load is unavailable
4. **Chronological 80/20 Split** — no shuffle; temporal order preserved to prevent time-travel leakage
   - Train set: **28,915 rows** | Test set: **7,229 rows**
5. **Fit Pipeline** — `ColumnTransformer → GradientBoostingRegressor` trained on training set only
6. **Train Quantile Models** — three separate regressors saved for uncertainty bands:
   - P10 (lower bound), P50 (median), P90 (upper bound)
7. **Quality Gate + Serialize** — `_check_artifact_pin()` refuses to overwrite if new model is worse on MAE; saves **456.3 KB** `.pkl` via `joblib.dump(compress=3)`

**Key Safety Decisions**
- Chronological split prevents any future data leaking into training
- Artifact quality gate protects promoted models from regression during retraining
- `--force-overwrite` flag available to bypass gate when intentional

---

## Slide 13: Model Evaluation Results

### GradientBoosting Performance on Held-Out Test Set

**Evaluation Metrics (Embedded in Artifact)**

| **Metric** | **Value** | **Interpretation** |
|---|---|---|
| **R² Score** | **0.904** | Model explains 90.4% of variance in electricity demand |
| **MAPE** | **4.71%** | Mean absolute percentage error — strong for operational use |
| **MAE** | **1,553.15 MW** | Average absolute error per hourly slot |
| **RMSE** | **2,193.86 MW** | Penalises large errors more heavily than MAE |

**Dataset & Split Summary**

| **Property** | **Value** |
|---|---|
| Raw training rows | 36,312 hourly rows (1,513 days, real TEPCO) |
| After cold-start drop | 36,144 rows |
| Training set | 28,915 rows (80%) |
| Test set | 7,229 rows (20%) |
| Artifact size | 456.3 KB (joblib, compress=3) |

**Feature Importance** (top 3 from artifact metadata)
- `lag_24h_load` — highest importance (yesterday's demand is the strongest predictor)
- `lag_168h_load` — second (weekly seasonality)
- `hour_sin` / `hour_cos` — cyclical intra-day pattern

> Metrics are embedded directly inside the serialized `.pkl` artifact and surfaced at runtime in forecast responses — no hard-coded values.

---

## Slide 14: ML Observability

### `backend/infrastructure/ml_observability.py` — Runtime Monitoring

**Per-Request Trace Flow**

1. **`start_trace(location, days, method)`** — generates a 12-character MD5 `trace_id` from `f"{location}{days}{method}{time.time()}"`, registers trace under `threading.Lock()`
2. **Execution** — application populates `model_used`, `confidence_score`, `errors`, `agent_traces` on the `PredictionTrace` object
3. **`end_trace(trace, success, result)`** — stamps `end_time`, computes `duration_ms`, extracts confidence from result
4. **Persistence** — one JSONL line appended to `logs/ml_predictions.jsonl` per request

**Rolling Dashboard Metrics** (1,000-entry window)

| **Metric** | **Description** |
|---|---|
| `p50 latency` | Median prediction duration (ms) |
| `p95 latency` | 95th percentile — catches occasional slowdowns |
| `p99 latency` | 99th percentile — worst-case tail latency |
| `success_rate` | Fraction of requests completing without error |
| `confidence_score` | Average confidence label mapped to numeric value |

**Confidence Score Mapping**

| **Label** | **Numeric Value** |
|---|---|
| VERY_HIGH | 0.95 |
| HIGH | 0.80 |
| MEDIUM | 0.60 |
| LOW | 0.40 |
| VERY_LOW | 0.20 |

**Thread Safety** — all trace registration and window updates protected by `threading.Lock()` for safe concurrent forecast requests

---

## Slide 15: Infrastructure & Challenges

### Auth Guard + Logging — `auth_guard.py` & `logging_config.py`

**`require_auth` — FastAPI Dependency Injection**
- Checks `request.session['user_id']` on every protected endpoint
- Looks up user in database via SQLAlchemy — clears orphaned sessions if user not found
- Returns `User` object for JSON API routes; raises `RequiresLoginException` for HTML page routes (triggers redirect rather than 401 JSON)

**`configure_logging()` — Structured, Thread-Safe Logging**
- Dev mode (`ENV=dev`): DEBUG level to console + `logs/app.log`
- Production mode: WARNING level to console only
- Idempotent — double-checked flag prevents duplicate handlers
- Third-party noise suppressed: `sqlalchemy`, `werkzeug`, `urllib3`, `apscheduler` → WARNING

---

### Challenges & Solutions

| **Challenge** | **Solution Implemented** |
|---|---|
| Feature-contract mismatches between training and inference | `FORWARD_FORECAST_FEATURES` hard contract enforced in training path |
| Inference-time data leakage (time-travel features) | Forward-safe subset — leakage-prone columns dropped before model fit |
| No visibility into prediction failures or latency | `MLObservabilityService` — JSONL traces + rolling p50/p95/p99 window |
| Silent model regression after retraining | `_check_artifact_pin()` quality gate — refuses to overwrite unless new MAE improves |
| No audit trail linking forecasts to model version | `LoadForecastAudit` table — stores `model_path`, `model_version`, `features_hash`, `request_fingerprint` |

---

### Future Extensions (Most Relevant to My Modules)

1. **Live Weather API** — replace synthetic weather with Open-Meteo HTTP client; my feature engineering pipeline requires only a mapping layer update
2. **LSTM / Temporal Fusion Transformer** — swap `GradientBoostingRegressor` in `training_utils.build_pipeline()` for a deep sequence model while reusing the same feature contract
3. **AMI Integration** — ingest real-time MQTT/REST load observations to close the forecast-vs-reality gap; feeds directly into `lag_24h_load` and `lag_168h_load` features

---

---

## NotebookLM Prompt

> **Instructions for NotebookLM:** Use the slides above as your **only source material**. Generate a professional PowerPoint presentation outline from this document. Follow the rules below exactly.

**Your Task:**
Convert this presentation document into a structured PowerPoint outline, ready to be built in Microsoft PowerPoint or Google Slides.

**Rules:**
1. Create **exactly one slide** for each section marked `## Slide N: Title` (15 slides total).
2. For each slide, output three clearly labelled parts:
   - **SLIDE TITLE** — the title from the `## Slide N:` heading
   - **SLIDE CONTENT** — reproduce all bullet points and tables from that section, formatted as concise slide-ready bullets. Keep all table rows verbatim. Do not convert tables into paragraphs.
   - **SPEAKER NOTES** — 3–5 sentences of spoken narration for the presenter. Draw from the context in this document. Use first-person ("I built...", "I designed...", "I solved..."). Tone: professional, academic, suitable for a university internship viva/defence.
3. Do **not** add any content not present in this document. You can add or create graphics that are related to the source or visual.
4. Do **not** merge or split slides.
5. Tables must appear as tables in the SLIDE CONTENT section — do not flatten them into bullet points.
6. Keep bullet points short — maximum one line each.
7. After all 15 slides, add a **DESIGN NOTES** section with:
   - Recommended colour theme: professional academic (navy / white / gold accent)
   - Font: Calibri or similar clean sans-serif
   - Slide size: 16:9 widescreen
   - Each slide should have a title bar, content area, and optional slide number footer

**Narrative Arc — IMPORTANT (apply to Slides 3 and 4 especially):**
- **Slide 3 (The Problem):** Speaker notes must open by establishing the *real-world pain*. Use cause-and-effect language: "The industry was doing X, which caused Y problem." Frame the gap as something urgent that needed an engineering solution, not just an academic exercise.
- **Slide 4 (My Proposed Solution):** Speaker notes must directly respond to Slide 3 using "Because of those problems, I designed/built..." language. Each solution in the table should be briefly linked back to the specific pain it eliminated. Close by previewing that the rest of the presentation proves each claim with concrete code and metrics.
- For all slides after Slide 4: where relevant, remind the audience how the component being described connects back to one of the problems stated in Slide 3. This creates a thread of "I promised to solve X — here is the proof."

**Output Format (repeat for each slide):**


---
**SLIDE [N]: [TITLE]**

SLIDE CONTENT:
[bullets and/or tables]

SPEAKER NOTES:
[3–5 sentences of spoken narration]

---

Begin now with Slide 1.
