# 📖 Documentation & Research Index

This directory contains deep-dive documentation, research papers, and technical methodologies used in the **AI-Powered Electricity Load Forecasting App**.

## 📑 Core Documentation
- **[AI_METHODOLOGY.docx](AI_METHODOLOGY.docx)**: The primary technical document covering:
    - **LangGraph Multi-Agent Architecture**: Detailed breakdown of the 5-agent pipeline (Collector, Analyzer, Meteorologist, Assessor, Generator).
    - **RAG Implementation**: How historical Japan weather-to-load patterns are embedded and retrieved using ChromaDB.
    - **ML Model Selection**: Justification for Random Forest electricity load forecasting and legacy fallback strategies.
    - **Scalability**: How the system scales from 3 to 14 day structured forecast outputs.

## 📊 Related Context (Root)
- **[PROJECT_PROPOSAL.docx](../PROJECT_PROPOSAL.docx)**: Problem statement and initial project vision.
- **[FINAL_REPORT.docx](../FINAL_REPORT.docx)**: Design decisions, results, and performance metrics (p99 latency).
- **[LangGraph_overview.md](../LangGraph_overview.md)**: High-level overview of the agentic workflow.

## 🔬 Experimental Results
- **[langchain_test_results.json](../langchain_test_results.json)**: Raw benchmarks for RAG-based predictions.
- **[week4_ensemble_test_results.json](../week4_ensemble_test_results.json)**: Accuracy and latency metrics for the weighted ensemble system.
- **[test_eval_pipeline.py](../test_eval_pipeline.py)**: The code used to generate these evaluations.
