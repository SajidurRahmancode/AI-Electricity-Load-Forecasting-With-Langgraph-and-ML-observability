"""SQLAlchemy ``db`` instance and model re-exports for the application."""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

from backend.models.user import User
from backend.models.forecast import (
    LoadForecast,
    LoadForecastAudit,
)
from backend.models.scraper import JMAScraperLog

__all__ = [
    'db',
    'User',
    'LoadForecast',
    'LoadForecastAudit',
    'JMAScraperLog',
]
