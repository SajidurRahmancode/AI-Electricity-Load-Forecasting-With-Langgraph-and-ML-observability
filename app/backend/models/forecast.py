# We define our database models here for storing electricity load predictions and their full audit trails.

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Float, ForeignKey
from sqlalchemy.orm import validates
from app.backend.models import Base


class LoadForecast(Base):
    # Stores a single predicted electricity load value for a specific location and timeframe.
    __tablename__ = 'load_forecast'

    id = Column(Integer, primary_key=True)
    location = Column(String(100), nullable=False, index=True)
    forecast_datetime = Column(DateTime, nullable=False, index=True)
    horizon_hours = Column(Integer, nullable=False, default=24)
    method = Column(String(64), nullable=False)
    predicted_load_mw = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    @validates("predicted_load_mw")
    def validate_predicted_load_mw(self, key, value):
        if value < 0 or value > 200000:
            raise ValueError(f"Invalid predicted load: {value} MW")
        return value

    @validates("horizon_hours")
    def validate_horizon_hours(self, key, value):
        if value <= 0:
            raise ValueError(f"Invalid horizon_hours: {value}")
        return value

    def to_dict(self):
        # Packages the forecast record into a standard dictionary for our JSON API responses.
        return {
            'id': self.id,
            'location': self.location,
            'forecast_datetime': self.forecast_datetime.isoformat() if self.forecast_datetime else None,
            'horizon_hours': self.horizon_hours,
            'method': self.method,
            'predicted_load_mw': self.predicted_load_mw,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class LoadForecastAudit(Base):
    # Maintains an immutable audit log linking every forecast back to the exact model version and user that ran it.

    __tablename__ = 'load_forecast_audit'

    id = Column(Integer, primary_key=True)
    forecast_id = Column(Integer, ForeignKey('load_forecast.id'), nullable=False, unique=True, index=True)
    region = Column(String(100), nullable=False, index=True)
    model_path = Column(String(255), nullable=True)
    model_version = Column(String(64), nullable=True)
    features_hash = Column(String(64), nullable=True, index=True)
    request_fingerprint = Column(String(64), nullable=True, index=True)
    actor_type = Column(String(32), nullable=False, default='session_user')
    actor_id = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        # Packages the audit record into a clean dictionary for compliance and monitoring dashboards.
        return {
            'id': self.id,
            'forecast_id': self.forecast_id,
            'region': self.region,
            'model_path': self.model_path,
            'model_version': self.model_version,
            'features_hash': self.features_hash,
            'request_fingerprint': self.request_fingerprint,
            'actor_type': self.actor_type,
            'actor_id': self.actor_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
