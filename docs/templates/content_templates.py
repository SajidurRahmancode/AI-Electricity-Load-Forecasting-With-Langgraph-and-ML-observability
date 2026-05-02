TEXT_0 = 'Weather forecasting is a critical challenge with direct economic and social impact. Traditional numerical weather prediction systems require expensive infrastructure and expert meteorologists, making accurate local forecasting inaccessible to individuals and small organisations. This project addresses one core real-world problem:\n'

TEXT_1 = 'Lack of accessible, intelligent, multi-day weather forecasting for general users.'

TEXT_2 = 'Build a full-stack AI application delivering 3–14 day weather forecasts using a multi-agent LLM pipeline.'

TEXT_3 = 'Ensure reliability via circuit breakers, rate limiting, and graceful AI fallbacks.'

TEXT_4 = 'Provide a secure, authenticated, real-time web interface.'

TEXT_5 = 'IN SCOPE: Weather prediction for any user-specified location with structured day-card outputs.'

TEXT_6 = 'OUT OF SCOPE: Real-time live weather API integration (uses LLM knowledge instead).'

TEXT_7 = 'The solution is a Flask-based web application with integrated AI layers:\n'

TEXT_8 = 'LangGraph 5-Agent Pipeline: Five specialised agents (Data Collector → Pattern Analyzer → Meteorologist → Confidence Assessor → Prediction Generator) collaborate via a state machine to produce structured, day-by-day forecasts.'

TEXT_9 = 'Multi-LLM Fallback Chain: Groq Cloud with Gemini cloud fallback for deployment resilience.'

TEXT_10 = 'The system employs a multi-layer AI strategy:'

TABLE_11 = [['Multi-Agent Orchestration', 'LangGraph (state machine)', 'Coordinate 5 AI agents for maximum forecast quality'], ['Local LLM', 'Groq Cloud (Llama-3.3-70B)', 'Chain-of-thought JSON weather forecasting'], ['Cloud LLM Fallback', 'Google Gemini', 'Deployment fallback when Groq is unavailable'], ['LLM Orchestration', 'LangChain', 'Multi-step reasoning + conversation memory'], ['Electricity ML', 'scikit-learn RandomForest + canary routing', 'Load forecasting with uncertainty bands']]

TABLE_12 = [['Frontend', 'HTML5, Bootstrap 5, Jinja2, JavaScript ES6+, FontAwesome'], ['Backend', 'Python 3.11, Flask 3.1.1, Flask-SQLAlchemy, Flask-JWT-Extended, Flask-WTF (CSRF), Flask-CORS, Pydantic v2'], ['Database', 'MySQL (XAMPP)'], ['AI / ML', 'LangGraph, LangChain, Groq Cloud (Llama-3.3-70B), Google Gemini, scikit-learn, joblib'], ['Security', 'Token-bucket rate limiter, circuit breakers, prompt injection protection (18 patterns), scrypt password hashing'], ['Observability', 'JSONL per-request tracing, rolling p50/p95/p99 latency metrics'], ['Version Control', 'Git + GitHub']]

TEXT_13 = 'This project goes beyond a standard CRUD application in several ways:\n'

TEXT_14 = 'First-of-kind local multi-agent weather forecasting: LangGraph state machines coordinate specialised AI roles without cloud dependency.'

TEXT_15 = 'Cloud AI: The prediction pipeline uses Groq Cloud by default (Llama-3.3-70B), with optional Gemini fallback for deployment continuity.'

TEXT_16 = 'Production-grade reliability: Circuit breakers, rate limiting, and layered fallbacks make the system suitable for real-world deployment.'

TEXT_17 = 'Production weather intelligence: Combining multi-agent orchestration, multi-LLM fallback chain, and robust fault isolation in one system.'

TEXT_18 = 'Real-world impact: This system can serve as a decision-support tool for farmers, event planners, and grid operators in regions where expensive commercial forecasting is unavailable.'

TEXT_19 = 'The AI system is organised into four cooperating layers, each with its own fallback mechanism to guarantee a response even when upstream AI services are unavailable.'

TABLE_20 = [['Layer 1 — Orchestration', 'LangGraph 5-agent state machine', 'Falls back to Layer 2'], ['Layer 2 — Cloud LLM', 'Google Gemini / LangChain', 'Falls back to Layer 3'], ['Layer 3 — LLM Runtime', 'Groq Cloud (Llama-3.3-70B) (local) / Groq Cloud (deployment fallback)', 'Falls back to Layer 4'], ['Layer 4 — Statistical', 'NumPy seasonal model (always available)', 'Always succeeds']]

TEXT_21 = 'LangGraph is used as a state machine to coordinate five specialised AI agents. Each agent transforms the shared state and passes it to the next node.'

TABLE_22 = [['Data Collector', 'Gathers location context and historical weather data', 'Raw context dict'], ['Pattern Analyzer', 'Identifies seasonal trends in collected data', 'Pattern summary'], ['Meteorologist', 'Applies domain knowledge to generate raw forecast', 'Day-by-day predictions'], ['Confidence Assessor', "Scores each day's prediction (0–100%)", 'Confidence badges'], ['Prediction Generator', 'Formats output as structured JSON day cards', 'forecast_days[] array']]

TEXT_23 = 'Scaling strategy: Token budget and HTTP timeout scale linearly with forecast length:'

TEXT_24 = 'ML-based electricity load prediction with production observability.'

TABLE_25 = [['1. Feature Engineering', 'Holiday calendar, event detection, lag/rolling features', 'Temporal and contextual features for Japan electricity grid'], ['2. Primary Model', 'RandomForest regressor', 'Trained on multi-year synthetic Japan load data'], ['3. Canary Model', 'Second RF artifact (v2)', 'Side-by-side evaluation with env-configurable routing'], ['4. Uncertainty', 'Quantile regression packs', 'Prediction intervals (10th/90th percentile bands)'], ['5. Feedback Loop', 'Actual-load ingestion + health metrics', 'Closed-loop forecast quality monitoring']]

TEXT_26 = 'Production-grade defences are built into the AI layer:'

TABLE_27 = [['Circuit Breakers', '3 named breakers (groq, langgraph, ensemble)', 'Prevent cascade failures; open circuit returns immediately'], ['Rate Limiter', 'Token bucket — anon: 10 req/hr, auth: 60 req/hr', 'Protect AI endpoints from abuse'], ['Prompt Injection', '18 regex block patterns on location + query + output', 'Block jailbreak, role-play, system-prompt leak attacks'], ['Pydantic v2 Schemas', 'Typed request/response validation', 'Reject malformed inputs before AI layer'], ['KV Cache Clearing', 'POST /slots/{id}/action before 7+ day requests', 'Prevent LLM generation stalls']]

TEXT_28 = 'Every prediction request is traced with a unique trace_id. A JSONL file records: trace_id, timestamp, method, latency_ms, cache_hit, fallback_used, success.'

TEXT_29 = 'Live metrics available at GET /api/monitoring/dashboard:'

TEXT_30 = 'Rolling p50 / p95 / p99 latency (milliseconds)'

TEXT_31 = 'Fallback mode visibility (Groq Cloud vs Gemini vs Statistical)'

TEXT_32 = 'This project addresses one real-world AI prediction challenge:\n'

TEXT_33 = 'Weather Forecasting Gap: Individuals and organisations across resource-constrained contexts lack access to affordable, accurate, multi-day weather forecasts. Commercial services require API subscriptions and do not support offline/local deployment.'

TEXT_34 = 'The system built in this project demonstrates that this challenge can be addressed with a single, locally-running AI platform — no paid API keys required for core functionality.'

TEXT_35 = "A single LLM prompt for 14-day forecasting suffers from hallucination drift (later days become increasingly inaccurate) and provides no structured error recovery. LangGraph's state machine separates concerns: each agent is a specialised expert that can be independently tested, replaced, or upgraded. The confidence assessor node adds a self-evaluation step that a flat LLM prompt cannot provide."

TEXT_36 = 'No single LLM provider is 100% available. The system chains Groq Cloud -> Gemini ->statistical baseline so that a response is always returned regardless of which AI services are online.'

TEXT_37 = 'Production AI systems must degrade gracefully. The three circuit breakers (groq, langgraph, ensemble) prevent cascade failures: if Groq is offline, requests route to Gemini;otherwise they fall through to the statistical baseline. This guarantees a response on every request.'

TEXT_38 = 'The complete request lifecycle for a weather prediction:'

TABLE_39 = [['1', 'Auth Guard', 'Verify session token; reject unauthenticated requests'], ['2', 'Rate Limiter', 'Check token bucket; return 429 if quota exceeded'], ['3', 'Prompt Security', 'Scan location + query for 18 injection patterns'], ['4', 'Pydantic Validator', 'Validate request schema (location: str, timeframe: int 3-14)'], ['5', 'Circuit Breaker', 'Check LangGraph breaker state; skip if open'], ['6a', 'LangGraph Pipeline', '5-agent state machine → Qwen3-14B CoT JSON generation'], ['6b (fallback)', 'Google Gemini', 'Cloud LLM fallback via LangChain when Groq is unavailable'], ['6c (fallback)', 'Groq Cloud', 'OpenAI-compatible Groq model when Gemini is also unavailable'], ['6d (fallback)', 'Statistical Model', 'NumPy seasonal baseline → structured JSON'], ['7', 'ML Observability', 'Write JSONL trace record; update rolling metrics'], ['8', 'Response', 'Return forecast_days[] array; frontend renders day cards']]

TABLE_40 = [['test_eval_pipeline.py', '107 tests', 'Auth, rate limiter, circuit breaker, prompt security, validators, observability'], ['test_langgraph_week3.py', 'LangGraph agents', '5-agent pipeline, fallback chain, day card structure'], ['test_week4_ensemble.py', 'Ensemble service', 'Multi-method combination, confidence weighting']]

TEXT_41 = 'The ML Observability module captures rolling latency statistics. Typical observed values (Groq Cloud with Llama-3.3-70B):'

TABLE_42 = [['/predict-statistical', '~80ms', '~150ms', '~200ms'], ['/predict-langchain-rag', '~2.1s', '~4.5s', '~6s'], ['/predict-langgraph (3-day)', '~30s', '~65s', '~90s'], ['/predict-langgraph (14-day)', '~90s', '~180s', '~225s']]

TEXT_43 = 'Deployment note: Groq Cloud is the primary LLM backend; Gemini serves as a fallback when configured.'

TEXT_44 = 'Internal validity is strongest for the evaluated Japan-first dataset and deployment assumptions. External validity to other geographies is expected at the architecture level, but requires region-specific historical data onboarding, calibration, and re-benchmarking before operational use.'

TEXT_45 = 'This capstone project demonstrates that a production-grade, multi-model AI system can be built on a standard developer laptop without cloud API dependencies. Key conclusions:\n'

TEXT_46 = 'LangGraph multi-agent orchestration significantly improves forecast structure and reliability compared to a single LLM prompt, at the cost of higher latency.'

TEXT_47 = 'Multi-LLM fallback chain (Groq Cloud -> Gemini -> Statistical) provides deployment resilience without sacrificing prediction quality.'

TEXT_48 = 'Production reliability patterns (circuit breakers, rate limiting, prompt injection protection) are achievable in Python Flask without enterprise infrastructure.'

TEXT_49 = 'The statistical fallback ensures 100% API availability, making this system deployable in production with zero SLA risk from AI service outages.'

TEXT_50 = "Future work should focus on integrating real-time weather APIs (JMA, OpenWeatherMap) to replace the LLM's internal weather knowledge with live observations, and deploying the application to a cloud platform (Render, Railway) to make it publicly accessible."

TEXT_51 = 'The primary innovation is the combination of a LangGraph multi-agent pipeline with local-first AI components (Groq Cloud (Llama-3.3-70B)) in a single, self-contained Flask application. This architecture is reproducible on any developer machine with 16GB RAM, making it accessible for research institutions and NGOs that cannot afford commercial AI API subscriptions.\n\nPotential real-world applications:\n'

TEXT_52 = 'Agricultural advisory systems for farmers in data-scarce regions'

TEXT_53 = 'Disaster preparedness planning for local governments'
TEXT_0 = 'Weather forecasting is a critical challenge with direct economic and social impact. Traditional numerical weather prediction systems require expensive infrastructure and expert meteorologists, making accurate local forecasting inaccessible to individuals and small organisations. This project addresses one core real-world problem:\n'

TEXT_1 = 'Lack of accessible, intelligent, multi-day weather forecasting for general users.'

TEXT_2 = 'Build a full-stack AI application delivering 3–14 day weather forecasts using a multi-agent LLM pipeline.'

TEXT_3 = 'Ensure reliability via circuit breakers, rate limiting, and graceful AI fallbacks.'

TEXT_4 = 'Provide a secure, authenticated, real-time web interface.'

TEXT_5 = 'IN SCOPE: Weather prediction for any user-specified location with structured day-card outputs.'

TEXT_6 = 'OUT OF SCOPE: Real-time live weather API integration (uses LLM knowledge instead).'

TEXT_7 = 'The solution is a Flask-based web application with integrated AI layers:\n'

TEXT_8 = 'LangGraph 5-Agent Pipeline: Five specialised agents (Data Collector → Pattern Analyzer → Meteorologist → Confidence Assessor → Prediction Generator) collaborate via a state machine to produce structured, day-by-day forecasts.'

TEXT_9 = 'Multi-LLM Fallback Chain: Groq Cloud with Gemini cloud fallback for deployment resilience.'

TEXT_10 = 'The system employs a multi-layer AI strategy:'

TABLE_11 = [['Multi-Agent Orchestration', 'LangGraph (state machine)', 'Coordinate 5 AI agents for maximum forecast quality'], ['Local LLM', 'Groq Cloud (Llama-3.3-70B)', 'Chain-of-thought JSON weather forecasting'], ['Cloud LLM Fallback', 'Google Gemini', 'Deployment fallback when Groq is unavailable'], ['LLM Orchestration', 'LangChain', 'Multi-step reasoning + conversation memory'], ['Electricity ML', 'scikit-learn RandomForest + canary routing', 'Load forecasting with uncertainty bands']]

TABLE_12 = [['Frontend', 'HTML5, Bootstrap 5, Jinja2, JavaScript ES6+, FontAwesome'], ['Backend', 'Python 3.11, Flask 3.1.1, Flask-SQLAlchemy, Flask-JWT-Extended, Flask-WTF (CSRF), Flask-CORS, Pydantic v2'], ['Database', 'MySQL (XAMPP)'], ['AI / ML', 'LangGraph, LangChain, Groq Cloud (Llama-3.3-70B), Google Gemini, scikit-learn, joblib'], ['Security', 'Token-bucket rate limiter, circuit breakers, prompt injection protection (18 patterns), scrypt password hashing'], ['Observability', 'JSONL per-request tracing, rolling p50/p95/p99 latency metrics'], ['Version Control', 'Git + GitHub']]

TEXT_13 = 'This project goes beyond a standard CRUD application in several ways:\n'

TEXT_14 = 'First-of-kind local multi-agent weather forecasting: LangGraph state machines coordinate specialised AI roles without cloud dependency.'

TEXT_15 = 'Cloud AI: The prediction pipeline uses Groq Cloud by default (Llama-3.3-70B), with optional Gemini fallback for deployment continuity.'

TEXT_16 = 'Production-grade reliability: Circuit breakers, rate limiting, and layered fallbacks make the system suitable for real-world deployment.'

TEXT_17 = 'Production weather intelligence: Combining multi-agent orchestration, multi-LLM fallback chain, and robust fault isolation in one system.'

TEXT_18 = 'Real-world impact: This system can serve as a decision-support tool for farmers, event planners, and grid operators in regions where expensive commercial forecasting is unavailable.'

TEXT_19 = 'The AI system is organised into four cooperating layers, each with its own fallback mechanism to guarantee a response even when upstream AI services are unavailable.'

TABLE_20 = [['Layer 1 — Orchestration', 'LangGraph 5-agent state machine', 'Falls back to Layer 2'], ['Layer 2 — Cloud LLM', 'Google Gemini / LangChain', 'Falls back to Layer 3'], ['Layer 3 — LLM Runtime', 'Groq Cloud (Llama-3.3-70B) (local) / Groq Cloud (deployment fallback)', 'Falls back to Layer 4'], ['Layer 4 — Statistical', 'NumPy seasonal model (always available)', 'Always succeeds']]

TEXT_21 = 'LangGraph is used as a state machine to coordinate five specialised AI agents. Each agent transforms the shared state and passes it to the next node.'

TABLE_22 = [['Data Collector', 'Gathers location context and historical weather data', 'Raw context dict'], ['Pattern Analyzer', 'Identifies seasonal trends in collected data', 'Pattern summary'], ['Meteorologist', 'Applies domain knowledge to generate raw forecast', 'Day-by-day predictions'], ['Confidence Assessor', "Scores each day's prediction (0–100%)", 'Confidence badges'], ['Prediction Generator', 'Formats output as structured JSON day cards', 'forecast_days[] array']]

TEXT_23 = 'Scaling strategy: Token budget and HTTP timeout scale linearly with forecast length:'

TEXT_24 = 'ML-based electricity load prediction with production observability.'

TABLE_25 = [['1. Feature Engineering', 'Holiday calendar, event detection, lag/rolling features', 'Temporal and contextual features for Japan electricity grid'], ['2. Primary Model', 'RandomForest regressor', 'Trained on multi-year synthetic Japan load data'], ['3. Canary Model', 'Second RF artifact (v2)', 'Side-by-side evaluation with env-configurable routing'], ['4. Uncertainty', 'Quantile regression packs', 'Prediction intervals (10th/90th percentile bands)'], ['5. Feedback Loop', 'Actual-load ingestion + health metrics', 'Closed-loop forecast quality monitoring']]

TEXT_26 = 'Production-grade defences are built into the AI layer:'

TABLE_27 = [['Circuit Breakers', '3 named breakers (groq, langgraph, ensemble)', 'Prevent cascade failures; open circuit returns immediately'], ['Rate Limiter', 'Token bucket — anon: 10 req/hr, auth: 60 req/hr', 'Protect AI endpoints from abuse'], ['Prompt Injection', '18 regex block patterns on location + query + output', 'Block jailbreak, role-play, system-prompt leak attacks'], ['Pydantic v2 Schemas', 'Typed request/response validation', 'Reject malformed inputs before AI layer'], ['KV Cache Clearing', 'POST /slots/{id}/action before 7+ day requests', 'Prevent LLM generation stalls']]

TEXT_28 = 'Every prediction request is traced with a unique trace_id. A JSONL file records: trace_id, timestamp, method, latency_ms, cache_hit, fallback_used, success.'

TEXT_29 = 'Live metrics available at GET /api/monitoring/dashboard:'

TEXT_30 = 'Rolling p50 / p95 / p99 latency (milliseconds)'

TEXT_31 = 'Fallback mode visibility (Groq Cloud vs Gemini vs Statistical)'

TEXT_32 = 'This project addresses one real-world AI prediction challenge:\n'

TEXT_33 = 'Weather Forecasting Gap: Individuals and organisations across resource-constrained contexts lack access to affordable, accurate, multi-day weather forecasts. Commercial services require API subscriptions and do not support offline/local deployment.'

TEXT_34 = 'The system built in this project demonstrates that this challenge can be addressed with a single, locally-running AI platform — no paid API keys required for core functionality.'

TEXT_35 = "A single LLM prompt for 14-day forecasting suffers from hallucination drift (later days become increasingly inaccurate) and provides no structured error recovery. LangGraph's state machine separates concerns: each agent is a specialised expert that can be independently tested, replaced, or upgraded. The confidence assessor node adds a self-evaluation step that a flat LLM prompt cannot provide."

TEXT_36 = 'No single LLM provider is 100% available. The system chains Groq Cloud -> Gemini ->statistical baseline so that a response is always returned regardless of which AI services are online.'

TEXT_37 = 'Production AI systems must degrade gracefully. The three circuit breakers (groq, langgraph, ensemble) prevent cascade failures: if Groq is offline, requests route to Gemini;otherwise they fall through to the statistical baseline. This guarantees a response on every request.'

TEXT_38 = 'The complete request lifecycle for a weather prediction:'

TABLE_39 = [['1', 'Auth Guard', 'Verify session token; reject unauthenticated requests'], ['2', 'Rate Limiter', 'Check token bucket; return 429 if quota exceeded'], ['3', 'Prompt Security', 'Scan location + query for 18 injection patterns'], ['4', 'Pydantic Validator', 'Validate request schema (location: str, timeframe: int 3-14)'], ['5', 'Circuit Breaker', 'Check LangGraph breaker state; skip if open'], ['6a', 'LangGraph Pipeline', '5-agent state machine → Qwen3-14B CoT JSON generation'], ['6b (fallback)', 'Google Gemini', 'Cloud LLM fallback via LangChain when Groq is unavailable'], ['6c (fallback)', 'Groq Cloud', 'OpenAI-compatible Groq model when Gemini is also unavailable'], ['6d (fallback)', 'Statistical Model', 'NumPy seasonal baseline → structured JSON'], ['7', 'ML Observability', 'Write JSONL trace record; update rolling metrics'], ['8', 'Response', 'Return forecast_days[] array; frontend renders day cards']]

TABLE_40 = [['test_eval_pipeline.py', '107 tests', 'Auth, rate limiter, circuit breaker, prompt security, validators, observability'], ['test_langgraph_week3.py', 'LangGraph agents', '5-agent pipeline, fallback chain, day card structure'], ['test_week4_ensemble.py', 'Ensemble service', 'Multi-method combination, confidence weighting']]

TEXT_41 = 'The ML Observability module captures rolling latency statistics. Typical observed values (Groq Cloud with Llama-3.3-70B):'

TABLE_42 = [['/predict-statistical', '~80ms', '~150ms', '~200ms'], ['/predict-langchain-rag', '~2.1s', '~4.5s', '~6s'], ['/predict-langgraph (3-day)', '~30s', '~65s', '~90s'], ['/predict-langgraph (14-day)', '~90s', '~180s', '~225s']]

TEXT_43 = 'Deployment note: Groq Cloud is the primary LLM backend; Gemini serves as a fallback when configured.'

TEXT_44 = 'Internal validity is strongest for the evaluated Japan-first dataset and deployment assumptions. External validity to other geographies is expected at the architecture level, but requires region-specific historical data onboarding, calibration, and re-benchmarking before operational use.'

TEXT_45 = 'This capstone project demonstrates that a production-grade, multi-model AI system can be built on a standard developer laptop without cloud API dependencies. Key conclusions:\n'

TEXT_46 = 'LangGraph multi-agent orchestration significantly improves forecast structure and reliability compared to a single LLM prompt, at the cost of higher latency.'

TEXT_47 = 'Multi-LLM fallback chain (Groq Cloud -> Gemini -> Statistical) provides deployment resilience without sacrificing prediction quality.'

TEXT_48 = 'Production reliability patterns (circuit breakers, rate limiting, prompt injection protection) are achievable in Python Flask without enterprise infrastructure.'

TEXT_49 = 'The statistical fallback ensures 100% API availability, making this system deployable in production with zero SLA risk from AI service outages.'

TEXT_50 = "Future work should focus on integrating real-time weather APIs (JMA, OpenWeatherMap) to replace the LLM's internal weather knowledge with live observations, and deploying the application to a cloud platform (Render, Railway) to make it publicly accessible."

TEXT_51 = 'The primary innovation is the combination of a LangGraph multi-agent pipeline with local-first AI components (Groq Cloud (Llama-3.3-70B)) in a single, self-contained Flask application. This architecture is reproducible on any developer machine with 16GB RAM, making it accessible for research institutions and NGOs that cannot afford commercial AI API subscriptions.\n\nPotential real-world applications:\n'

TEXT_52 = 'Agricultural advisory systems for farmers in data-scarce regions'

TEXT_53 = 'Disaster preparedness planning for local governments'

TEXT_54 = 'Weather-aware planning support for city and infrastructure operations'

TEXT_55 = 'Indoor/outdoor event planning recommendation systems'

 
SCOPE_TITLE = 'Japan-First Scope Justification'
SCOPE_INTRO = 'This capstone is intentionally Japan-first, not Japan-only.'
SCOPE_BULLETS = ['Methodological validity: A single-geo pilot reduces confounding climate and grid-policy variance, enabling cleaner evaluation.', 'Data quality and reproducibility: Historical weather records are kept internally consistent for repeatable evaluation.', 'MVP feasibility under local-compute constraints: A bounded geography allows full-stack validation within capstone time and hardware limits.', 'Transferable architecture: LangGraph orchestration and API design are region-agnostic and can be extended through regional data onboarding.']
SCOPE_BOUNDARY = 'Scope boundary for this release: weather forecasting accepts arbitrary location input, with Groq Cloud inference and Gemini fallback when configured.'
FALLBACK_CHAIN_TEXT = 'Fallback chain for deployment resilience: Groq Cloud (when GROQ_API_KEY is configured) -> Gemini (when GEMINI_API_KEY is configured) -> Statistical JSON baseline.'
GROQ_CONFIG_TEXT = 'Enable cloud fallback with GROQ_API_KEY and optional GROQ_MODEL (default: llama-3.3-70b-versatile).'
