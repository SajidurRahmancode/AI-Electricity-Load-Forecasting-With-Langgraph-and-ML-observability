"""RandomForest-based electricity load service.

This mirrors backend.electricity_model_service.ElectricityModelService but
loads the RandomForest artifact. Includes a path fallback so it works
regardless of which training script produced the artifact.
"""

from __future__ import annotations

import logging
from pathlib import Path

from backend.electricity_model_service import ElectricityModelService

log = logging.getLogger(__name__)

# Ordered list of paths to try when looking for the RF artifact.
# The first one that exists on disk is used.
_RF_PKL_CANDIDATES = [
    "data/electricity_model_rf.pkl",
    "data/electricity_load_model_rf.pkl",
    # Experiments output path (relative to project root)
    "experiments/japan_existing_weather_electricity/electricity_model_rf.pkl",
]


class RandomForestElectricityModelService(ElectricityModelService):
    """Lazy-loading wrapper around the RandomForest experiment model.

    Tries several candidate paths for the pkl artifact so the service works
    whether the model was trained by train_electricity_model.py or by the
    experiments notebook.
    """

    PKL_PATH = "data/electricity_model_rf.pkl"

    def _load(self) -> bool:
        """Try each candidate path before delegating to the base loader."""
        if self._artifact is not None:
            return True

        # Find the first candidate that actually exists on disk
        for candidate in _RF_PKL_CANDIDATES:
            if Path(candidate).exists():
                if candidate != self.PKL_PATH:
                    log.info("⚡ RF artifact found at alternate path: %s", candidate)
                    self.PKL_PATH = candidate
                break
        else:
            # None of the candidates exist — base._load() will set _load_error
            log.warning(
                "⚡ RF artifact not found at any candidate path: %s",
                _RF_PKL_CANDIDATES,
            )

        return super()._load()


# Singleton instance used by routes
rf_electricity_model = RandomForestElectricityModelService()