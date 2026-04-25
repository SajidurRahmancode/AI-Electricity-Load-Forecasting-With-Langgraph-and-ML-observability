from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

from backend.models.user import User
from backend.models.forecast import (
    LoadForecast,
    LoadForecastAudit,
    ForecastActualLoadLink,
    ForecastHealthSnapshot,
)
from backend.models.observability import (
    ObservabilityPredictionRecord,
    ObservabilityStateSnapshot,
)
from backend.models.scraper import JMAScraperLog
from backend.models.actual_load import ActualLoadRecord

__all__ = [
    'db',
    'User',
    'LoadForecast',
    'LoadForecastAudit',
    'ForecastActualLoadLink',
    'ForecastHealthSnapshot',
    'ObservabilityPredictionRecord',
    'ObservabilityStateSnapshot',
    'JMAScraperLog',
    'ActualLoadRecord',
]
