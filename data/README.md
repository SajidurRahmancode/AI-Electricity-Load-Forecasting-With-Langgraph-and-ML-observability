# Data Directory Documentation

This folder stores datasets, trained model artifacts, and vector database files used by the application.

## Folder Structure

```text
data/
├── electricity_load_model.pkl
├── electricity_model_rf.pkl
├── Generated_electricity_load_japan_past365days.csv
├── Generated_electricity_load_japan_past365days_much_more_reduced.csv
├── Generated_electricity_load_japan_past365days_reduced.csv
├── Generated_electricity_load_japan_synthetic_multiyear.csv
├── weather_model_rf.pkl
└── vector_db/
    ├── chroma.sqlite3
    └── 3631bd78-e85f-4f0e-b2bc-b7ebab72e035/
        ├── data_level0.bin
        ├── header.bin
        ├── length.bin
        └── link_lists.bin
```

## Description of Each Folder and File

### Root Folder

- `data/`: Central storage for weather/electricity datasets, trained ML models, and RAG vector index files.

### Model Artifact Files

- `electricity_load_model.pkl`: Legacy electricity load prediction model artifact (GradientBoosting-based service fallback).
- `electricity_model_rf.pkl`: RandomForest electricity prediction model artifact used as the primary electricity model.
- `weather_model_rf.pkl`: RandomForest weather model artifact used by statistical/RF weather baseline logic.

### Dataset Files

- `Generated_electricity_load_japan_past365days.csv`: Full synthetic Japan dataset for the past 365 days with weather + load fields.
- `Generated_electricity_load_japan_past365days_reduced.csv`: Reduced-size version of the 365-day dataset for lighter local/testing use.
- `Generated_electricity_load_japan_past365days_much_more_reduced.csv`: Very compact dataset used to reduce startup memory/time in constrained environments.
- `Generated_electricity_load_japan_synthetic_multiyear.csv`: Multi-year synthetic historical dataset used for broader model training experiments.

### Vector Database Folder (RAG)

- `vector_db/`: Chroma vector store persistence directory for weather RAG retrieval.
- `vector_db/chroma.sqlite3`: SQLite metadata/index database used by Chroma.
- `vector_db/3631bd78-e85f-4f0e-b2bc-b7ebab72e035/`: Chroma internal segment directory for vector index data.
- `vector_db/3631bd78-e85f-4f0e-b2bc-b7ebab72e035/data_level0.bin`: Binary vector/index payload block.
- `vector_db/3631bd78-e85f-4f0e-b2bc-b7ebab72e035/header.bin`: Segment header metadata for the vector index.
- `vector_db/3631bd78-e85f-4f0e-b2bc-b7ebab72e035/length.bin`: Binary length/offset metadata for index records.
- `vector_db/3631bd78-e85f-4f0e-b2bc-b7ebab72e035/link_lists.bin`: Graph/link structure data used by the underlying ANN index implementation.

## Notes

- Files inside `vector_db/` are generated and managed by Chroma; do not edit them manually.
- If models are retrained, the corresponding `.pkl` files in this folder should be replaced with new artifacts.
