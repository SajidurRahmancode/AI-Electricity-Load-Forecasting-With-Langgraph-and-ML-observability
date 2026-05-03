# Advanced Codebase Reduction Plan

Based on the latest analysis of the repository, we have successfully modularized the "God" scripts (`train_electricity_model.py` and `generate_docs.py`), but there are still several files hovering around the 450–500 line mark. 

This plan addresses the top 5 largest remaining files by splitting them into smaller, focused modules.

## User Review Required

> [!WARNING]
> This plan involves moving code out of the `auth_controller.py` and `jma_scraper_service.py`. Please review the contenders below. You can approve the whole plan, or let me know if you only want to tackle a few of these candidates for now.

## Proposed Changes

### 1. Extract TEPCO Import Boilerplate
`backend/ml/import_tepco_historical.py` is 502 lines. It mixes ETL parsing with networking and hardcoded data.
- **[NEW]** `backend/ml/data_constants.py`: Move `_TOKYO_MONTHLY_WEATHER` and `_HOLIDAY_WINDOWS` here.
- **[NEW]** `backend/ml/open_meteo_client.py`: Move the Open-Meteo API logic (`_fetch_open_meteo_chunk`, `_build_weather_lookup`) here.
- **[MODIFY]** `backend/ml/import_tepco_historical.py`: Import the helpers, reducing the script to just the CSV parsing and CLI arguments.

### 2. Separate Admin Routes from Auth
`backend/controllers/auth_controller.py` is 471 lines. It mixes authentication logic (login/register) with admin CRUD operations (manage users).
- **[NEW]** `backend/controllers/admin_controller.py`: Move all routes related to listing, adding, and editing users here.
- **[MODIFY]** `backend/controllers/auth_controller.py`: Remove admin user management routes.

### 3. Modularize JMA Web Scraper
`backend/services/jma_scraper_service.py` is 473 lines. It contains an enormous ~180-line JSON parsing method.
- **[NEW]** `backend/services/jma_config.py`: Extract `PREFECTURE_CONFIGS` and `WEATHER_CODE_MAP`.
- **[NEW]** `backend/services/jma_parser.py`: Extract the `_parse_forecast` method.
- **[MODIFY]** `backend/services/jma_scraper_service.py`: Import the parser, keeping the service focused purely on HTTP requests and database saving.

### 4. Extract LangGraph Nodes
`backend/services/forecast_orchestration_graph.py` is 462 lines. It defines the DAG but also implements the logic for every single node.
- **[NEW]** `backend/services/forecast_orchestration_nodes.py`: Extract the `_node_*` functions here.
- **[MODIFY]** `backend/services/forecast_orchestration_graph.py`: Import the nodes.

### 5. Extract Weather Heuristics
`backend/infrastructure/jma_weather_features.py` is 461 lines.
- **[NEW]** `backend/infrastructure/weather_heuristics.py`: Extract the large mapping functions (`_weather_code_to_features`, `_estimate_humidity_from_weather`) here.
- **[MODIFY]** `backend/infrastructure/jma_weather_features.py`: Import the heuristics.

## Verification Plan

### Automated Tests
- Run `python -m pytest` after each extraction to ensure that:
  - Auth and Admin tests pass (verifying the auth controller split).
  - JMA Scraper tests pass (verifying the parser extraction).
  - LangGraph orchestration tests pass.

### Manual Verification
- Test `python -m backend.ml.import_tepco_historical` to ensure the ETL script still runs.
