"""Training data loader with real-first fallback policy.

This module keeps data-source selection explicit so training artifacts can
record where labels came from (real or synthetic fallback).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class DataSourceMetadata:
    """Metadata describing the selected training data source."""
  
    source_type: str
    source_path: str
    used_fallback: bool
    row_count: int
    column_count: int

    def to_dict(self) -> dict:
        """Serialize metadata to a plain dict for artifact storage."""
        return {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "used_fallback": self.used_fallback,
            "row_count": self.row_count,
            "column_count": self.column_count,
        }


def _pick_data_path(
    real_data_path: Optional[str],
    fallback_csv_path: str,
    allow_synthetic_fallback: bool,
) -> tuple[Path, str, bool]:
    """Resolve the path to load based on real-first policy.

    Args:
        real_data_path: Optional path to real training data.
        fallback_csv_path: Path to synthetic fallback CSV.
        allow_synthetic_fallback: Whether to permit synthetic data.

    Returns:
        Tuple of (resolved Path, source_type str, used_fallback bool).

    Raises:
        FileNotFoundError: If no usable data file can be located.
    """
    log.debug("_pick_data_path: real=%s fallback=%s allow_fallback=%s", real_data_path, fallback_csv_path, allow_synthetic_fallback)

    if real_data_path:
        real_path = Path(real_data_path)
        if real_path.exists():
            log.info("Using real training data: %s", real_path)
            return real_path, "real", False

    fallback_path = Path(fallback_csv_path)
    if allow_synthetic_fallback and fallback_path.exists():
        log.warning("Using synthetic fallback data: %s", fallback_path)
        return fallback_path, "synthetic_fallback", True

    if real_data_path and not Path(real_data_path).exists():
        log.error("Real data path does not exist: %s", real_data_path)
        raise FileNotFoundError(
            f"Real data path does not exist: {real_data_path}"
        )

    log.error("No usable training data found")
    raise FileNotFoundError(
        "No usable training data found. Provide a valid real dataset path "
        "or enable synthetic fallback with an existing fallback CSV."
    )


def load_training_dataframe(
    fallback_csv_path: str,
    real_data_path: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, DataSourceMetadata]:
    """Load training data and return it with source metadata.

    Args:
        fallback_csv_path: Path to synthetic/fallback CSV.
        real_data_path: Optional path to real TEPCO training data.
        allow_synthetic_fallback: Allow loading synthetic data when real is missing.

    Returns:
        Tuple of (loaded DataFrame, ``DataSourceMetadata`` describing the source).
    """
    # Determine which data source to use based on availability 
    selected_path, source_type, used_fallback = _pick_data_path(
        real_data_path=real_data_path,
        fallback_csv_path=fallback_csv_path,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )

    log.info("Loading training data from %s (source=%s)", selected_path, source_type)
    df = pd.read_csv(selected_path)
    log.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), selected_path)
    # metadata includes source type, path, fallback usage, and dataframe shape for traceability
    metadata = DataSourceMetadata(
        source_type=source_type,
        source_path=str(selected_path),
        used_fallback=used_fallback,
        row_count=len(df),
        column_count=len(df.columns),
    )
    return df, metadata
