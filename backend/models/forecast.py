# We define our database models here for storing electricity load predictions and their full audit trails.

from datetime import datetime
from backend.models import db


class LoadForecast(db.Model):
    # Stores a single predicted electricity load value for a specific location and timeframe.
    __tablename__ = 'load_forecast'

    id = db.Column(db.Integer, primary_key=True)
    location = db.Column(db.String(100), nullable=False, index=True)
    forecast_datetime = db.Column(db.DateTime, nullable=False, index=True)
    horizon_hours = db.Column(db.Integer, nullable=False, default=24)
    method = db.Column(db.String(64), nullable=False)
    predicted_load_mw = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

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


class LoadForecastAudit(db.Model):
    # Maintains an immutable audit log linking every forecast back to the exact model version and user that ran it.

    __tablename__ = 'load_forecast_audit'

    id = db.Column(db.Integer, primary_key=True)
    forecast_id = db.Column(db.Integer, db.ForeignKey('load_forecast.id'), nullable=False, unique=True, index=True)
    region = db.Column(db.String(100), nullable=False, index=True)
    model_path = db.Column(db.String(255), nullable=True)
    model_version = db.Column(db.String(64), nullable=True)
    features_hash = db.Column(db.String(64), nullable=True, index=True)
    request_fingerprint = db.Column(db.String(64), nullable=True, index=True)
    actor_type = db.Column(db.String(32), nullable=False, default='session_user')
    actor_id = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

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
