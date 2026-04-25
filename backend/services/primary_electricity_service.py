"""Primary electricity load model service.

Wraps backend.electricity_model_service.ElectricityModelService with
path-fallback logic so the service locates the trained artifact regardless
of which training script produced it.  The actual model type (GradientBoosting,
RandomForest, etc.) is determined by whatever is inside the .pkl file.
"""

from __future__ import annotations

import logging
from pathlib import Path

from backend.services.electricity_model_service import ElectricityModelService

log = logging.getLogger(__name__)

_PKL_CANDIDATES = [
    "data/electricity_model_rf.pkl",
    "data/electricity_load_model_rf.pkl",
    "experiments/japan_existing_weather_electricity/electricity_model_rf.pkl",
]


class PrimaryElectricityModelService(ElectricityModelService):
    """Lazy-loading wrapper that tries several candidate pkl paths."""

    PKL_PATH = "data/electricity_model_rf.pkl"

    def __init__(self, pkl_path=None):
        resolved = pkl_path or self.PKL_PATH
        for candidate in _PKL_CANDIDATES:
            if Path(candidate).exists():
                if candidate != resolved:
                    log.info("⚡ Artifact found at alternate path: %s", candidate)
                resolved = candidate
                break
        else:
            log.warning("⚡ Artifact not found at any candidate path: %s", _PKL_CANDIDATES)
        super().__init__(pkl_path=resolved)


primary_electricity_model = PrimaryElectricityModelService()
