# Documentation Index

This folder tracks current technical docs for the Flask electricity forecasting project.

## Core References

- LangGraph overview: ../LangGraph_overview.md
- Main project README: ../README.md
- Frontend notes: ../frontend/README.md
- Data inventory: ../data/README.md

## In-Folder Documents

- model_accuracy_benchmark_2026-04-04.md
- archive/ (historical notes)
- templates/ (doc templates)
- diagrams/ (supporting architecture diagrams)
- superpowers/specs/ (design/spec notes)

## Current Architecture Summary

- Backend pattern: MVC-oriented Flask structure
- Electricity orchestration: minimal 2-node LangGraph workflow
- Forecast pipeline: ForecastPipeline service with staged processing
- Observability: request-level tracing and JSONL logs
- Regression status: full pytest suite passing in current workspace state

## Note on Historical Documents

Some files under archive/ and superpowers/specs document previous designs.
Treat those as historical context if they disagree with the root README or LangGraph_overview.
