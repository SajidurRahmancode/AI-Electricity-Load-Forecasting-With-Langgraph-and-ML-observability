# 📖 Documentation & Research Index

This directory contains deep-dive documentation, research papers, and technical methodologies used in the **AI-Powered Electricity Load Forecasting App**.

## 📑 Core Documentation
- **[AI_METHODOLOGY.docx](AI_METHODOLOGY.docx)**: The primary technical document covering:
    - **LangGraph Multi-Agent Architecture**: Detailed breakdown of the 5-agent pipeline (Collector, Analyzer, Meteorologist, Assessor, Generator).
- **ML Model Selection**: Justification for GradientBoosting electricity load forecasting (trained on real TEPCO demand data) and legacy fallback strategies.
    - **Scalability**: How the system scales from 3 to 14 day structured forecast outputs.

## 📊 Related Context (Root)
- **[PROJECT_PROPOSAL.docx](../PROJECT_PROPOSAL.docx)**: Problem statement and initial project vision.
- **[FINAL_REPORT.docx](../FINAL_REPORT.docx)**: Design decisions, results, and performance metrics (p99 latency).
- **[LangGraph_overview.md](../LangGraph_overview.md)**: High-level overview of the agentic workflow.

## 🔬 Experimental Results
- **[week4_ensemble_test_results.json](../week4_ensemble_test_results.json)**: Accuracy and latency metrics for the weighted ensemble system.
- **[test_eval_pipeline.py](../test_eval_pipeline.py)**: The code used to generate these evaluations.

## 🧪 Test Suites (28 test files)
- **[test_forecast_orchestration_graph.py](../test_forecast_orchestration_graph.py)**: 4 tests for LangGraph orchestration graph (response contract, JMA retry logic, degraded routing, service entrypoint delegation).
- **[test_forecast_orchestration_routes.py](../test_forecast_orchestration_routes.py)**: 3 tests for orchestrated endpoint routing (`/api/forecast/electricity-orchestrated`), env flag opt-in (`USE_LANGGRAPH_ORCHESTRATION`), and direct path isolation.
- **[test_forecast_pipeline.py](../test_forecast_pipeline.py)**: 31 unit tests for ForecastPipeline stage methods (JMA resolution, bootstrap lag injection, aggregation, metrics extraction, degradation classification) plus end-to-end and delegation integration.
- **[test_prediction_horizons.py](../test_prediction_horizons.py)**: 20 integration tests exercising 24h/48h/72h prediction paths, self-bootstrap lag accumulation, and hard/soft degraded tier classification.
- **[test_forecast_health_endpoints.py](../test_forecast_health_endpoints.py)**: 10 tests for forecast health metrics, actual-load ingestion, alert thresholds, and snapshot persistence.
- **[test_jma_weather_features.py](../test_jma_weather_features.py)**: 23 tests for JMA weather feature extraction (prefecture matching, weather code mapping, temp interpolation, humidity estimation).
- **[test_drift_alerter.py](../test_drift_alerter.py)**: 18 tests for drift detection alerting state machine (ok→critical transitions, webhook dispatch, per-region tracking, alert history, config masking).
- **[test_tepco_actual_load.py](../test_tepco_actual_load.py)**: 14 tests for TEPCO actual-load fetch pipeline (CSV parsing, synthetic fallback, diurnal shape, date determinism, result contract).
- **[test_electricity_fallback_contract.py](../test_electricity_fallback_contract.py)**: 3 tests for degraded fallback response contract when model artifacts are missing.
- **[test_electricity_service_routing.py](../test_electricity_service_routing.py)**: 2 tests for regional model routing and quantile pack integration.
- **[test_electricity_model.py](../test_electricity_model.py)**: 26 tests for production model artifact structure, metric thresholds (R² > 0.77, MAPE < 20%), batch/single-row predictions at real TEPCO demand scale, and feature importance validation.
- **[test_frontend_smoke.py](../test_frontend_smoke.py)**: 12 tests for frontend Chart.js container constraints, chart lifecycle (destroy-before-recreate), responsive config correctness, and template CSP hygiene.
