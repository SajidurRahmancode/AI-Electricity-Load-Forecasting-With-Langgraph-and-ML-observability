from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class _TransformerSpec:
    name: str
    transformer: Any
    columns: Sequence[str]


class ColumnTransformer:
    """Minimal ColumnTransformer supporting the usage in this project.

    - transformers: list of (name, transformer, columns)
    - remainder: only "drop" is supported.
    """

    def __init__(self, transformers: List[Tuple[str, Any, Sequence[str]]], remainder: str = "drop"):
        self.transformers: List[_TransformerSpec] = [
            _TransformerSpec(name, transformer, list(columns) if columns is not None else [])
            for name, transformer, columns in transformers
        ]
        self.remainder = remainder

    def fit(self, X, y=None):
        for spec in self.transformers:
            # Support both _TransformerSpec instances and raw (name, transformer, columns) tuples,
            # since callers may mutate ``transformers`` directly as in real scikit-learn.
            if isinstance(spec, _TransformerSpec):
                transformer = spec.transformer
                columns = spec.columns
            else:
                _, transformer, columns = spec

            if not columns:
                continue
            if isinstance(X, pd.DataFrame):
                Xi = X[columns]
            else:
                Xi = X
            if hasattr(transformer, "fit"):
                transformer.fit(Xi, y)
        return self

    def transform(self, X):
        parts = []
        for spec in self.transformers:
            if isinstance(spec, _TransformerSpec):
                transformer = spec.transformer
                columns = spec.columns
            else:
                _, transformer, columns = spec

            if not columns:
                continue
            if isinstance(X, pd.DataFrame):
                Xi = X[columns]
            else:
                Xi = X
            if hasattr(transformer, "transform"):
                arr = transformer.transform(Xi)
            else:
                arr = Xi
            parts.append(np.asarray(arr, dtype=float))
        if not parts:
            return np.asarray(X, dtype=float)
        return np.concatenate(parts, axis=1)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
