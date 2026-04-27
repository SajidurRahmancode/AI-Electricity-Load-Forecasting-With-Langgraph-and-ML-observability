"""Backend package root with backward-compatible module aliases.

The MVC refactor moved many modules from the flat ``backend/*`` layout into
layered packages (``backend.controllers``, ``backend.services``,
``backend.infrastructure``, ``backend.ml``, ``backend.helpers``, and
``backend.views``). Some legacy imports still use the old paths like
``from backend import diurnal_profile``.

This module provides lazy aliases via ``__getattr__`` so those imports keep
working without eagerly importing all submodules at startup.
"""

from importlib import import_module
from typing import Dict


_LEGACY_MODULE_ALIASES: Dict[str, str] = {
	# Legacy route-module aliases
	"routes": "backend.controllers",
	"routes_auth_user": "backend.controllers.user_controller",
	"routes_scraper": "backend.controllers.scraper_controller",
	"routes_electricity": "backend.controllers.electricity_controller",
	# Services
	"electricity_model_service": "backend.services.electricity_model_service",
	"forecast_pipeline": "backend.services.forecast_pipeline",
	"forecast_orchestration_graph": "backend.services.forecast_orchestration_graph",
	"jma_scraper_service": "backend.services.jma_scraper_service",
	# Infrastructure
	"auth_guard": "backend.infrastructure.auth_guard",
	"boot_hooks": "backend.infrastructure.boot_hooks",
	"holiday_calendar": "backend.infrastructure.holiday_calendar",
	"jma_weather_features": "backend.infrastructure.jma_weather_features",
	"logging_config": "backend.infrastructure.logging_config",
	"ml_observability": "backend.infrastructure.ml_observability",
	"prompt_security": "backend.infrastructure.prompt_security",
	"rate_limiter": "backend.infrastructure.rate_limiter",
	"validators": "backend.infrastructure.validators",
	# ML/data modules
	"baseline_models": "backend.ml.baseline_models",
	"data_loader": "backend.ml.data_loader",
	"diurnal_profile": "backend.ml.diurnal_profile",
	"event_detector": "backend.ml.event_detector",
	"feature_engineering": "backend.ml.feature_engineering",
	"import_tepco_historical": "backend.ml.import_tepco_historical",
	"model_registry": "backend.ml.model_registry",
	# Helpers/views
	"utils": "backend.helpers.utils",
	"forms": "backend.views.forms",
}


def __getattr__(name: str):
	"""Lazy-import a legacy module alias from ``_LEGACY_MODULE_ALIASES``."""
	target = _LEGACY_MODULE_ALIASES.get(name)
	if not target:
		raise AttributeError(f"module 'backend' has no attribute '{name}'")
	module = import_module(target)
	globals()[name] = module
	return module


def __dir__():
	"""Expose legacy alias names alongside real package attributes."""
	return sorted(list(globals().keys()) + list(_LEGACY_MODULE_ALIASES.keys()))