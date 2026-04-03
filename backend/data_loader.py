"""Training data loader with real-first fallback policy.

This module keeps data-source selection explicit so training artifacts can
record where labels came from (real or synthetic fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class DataSourceMetadata:
    """Metadata describing the selected training data source."""

    source_type: str
    source_path: str
    used_fallback: bool
    row_count: int
    column_count: int

    def to_dict(self) -> dict:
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
    """Resolve the path to load based on real-first policy."""

    if real_data_path:
        real_path = Path(real_data_path)
        if real_path.exists():
            return real_path, "real", False

    fallback_path = Path(fallback_csv_path)
    if allow_synthetic_fallback and fallback_path.exists():
        return fallback_path, "synthetic_fallback", True

    if real_data_path and not Path(real_data_path).exists():
        raise FileNotFoundError(
            f"Real data path does not exist: {real_data_path}"
        )

    raise FileNotFoundError(
        "No usable training data found. Provide a valid real dataset path "
        "or enable synthetic fallback with an existing fallback CSV."
    )


def load_training_dataframe(
    fallback_csv_path: str,
    real_data_path: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, DataSourceMetadata]:
    """Load training data and return it with source metadata."""

    selected_path, source_type, used_fallback = _pick_data_path(
        real_data_path=real_data_path,
        fallback_csv_path=fallback_csv_path,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )

    df = pd.read_csv(selected_path)

    metadata = DataSourceMetadata(
        source_type=source_type,
        source_path=str(selected_path),
        used_fallback=used_fallback,
        row_count=len(df),
        column_count=len(df.columns),
    )
    return df, metadata
