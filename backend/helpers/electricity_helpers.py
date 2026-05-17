"""Electricity model helpers.

POC version: removed canary model system and PrimaryElectricityModelService
subclass. Path-search logic is now inline in get_primary_electricity_model().
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from backend.services.electricity_model_service import ElectricityModelService


logger = logging.getLogger(__name__)

# Ordered candidate paths — first existing file wins
_PKL_CANDIDATES = [
    "data/electricity_model_gb.pkl",
    "data/electricity_load_model_gb.pkl",
    "experiments/japan_existing_weather_electricity/electricity_model_gb.pkl",
]





def get_primary_electricity_model():
    """Return the primary electricity model service (searches candidate paths)."""
    try:

        resolved = _PKL_CANDIDATES[0]  # default
        for candidate in _PKL_CANDIDATES:
            if Path(candidate).exists():
                resolved = candidate
                break
        else:
            logger.warning("Electricity model artifact not found at any candidate path: %s", _PKL_CANDIDATES)

        model = ElectricityModelService(pkl_path=resolved)
        return model
    except Exception as exc:
        logger.error("Could not load electricity model service: %s", exc)
        return None