# We manage training data ingestion here with a lean, deterministic source policy:
# use an explicit real dataset when provided, otherwise use the configured CSV path.

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class DataSourceMetadata:
    # Tracks essential provenance details about the dataset used during model training.
  
    source_type: str
    source_path: str
    row_count: int
    column_count: int

    def to_dict(self) -> dict:
        # Packages our data source metadata into a clean dictionary for long-term artifact storage.
        return {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "row_count": self.row_count,
            "column_count": self.column_count,
        }


def _pick_data_path(
    csv_path: str,
    real_data_path: Optional[str],
)-> tuple[Path, str]:
    # Selects the training source path with explicit precedence: real_data_path, then csv_path.
    log.debug("_pick_data_path: real=%s csv=%s", real_data_path, csv_path)

    if real_data_path:
        real_path = Path(real_data_path)
        if not real_path.exists():
            log.error("Real data path does not exist: %s", real_data_path)
            raise FileNotFoundError(f"Real data path does not exist: {real_data_path}")
        log.info("Using real training data: %s", real_path)
        return real_path, "real"

    default_path = Path(csv_path)
    if default_path.exists():
        log.info("Using training CSV: %s", default_path)
        return default_path, "default_csv"

    log.error("No usable training data found at csv path: %s", csv_path)
    raise FileNotFoundError(
        f"No usable training data found: {csv_path}"
    )


def load_training_dataframe(
    csv_path: str,
    real_data_path: Optional[str] = None,
) -> tuple[pd.DataFrame, DataSourceMetadata]:
    # Ingests our training CSV and returns the populated DataFrame alongside its full provenance metadata.
    # Determine which data source to use based on availability 
    selected_path, source_type = _pick_data_path(
        csv_path=csv_path,
        real_data_path=real_data_path,
    )

    log.info("Loading training data from %s (source=%s)", selected_path, source_type)
    df = pd.read_csv(selected_path)
    log.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), selected_path)
    # metadata includes source type, path, and dataframe shape for traceability
    metadata = DataSourceMetadata(
        source_type=source_type,
        source_path=str(selected_path),
        row_count=len(df),
        column_count=len(df.columns),
    )
    return df, metadata
