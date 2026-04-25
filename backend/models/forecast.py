from datetime import datetime
from backend.models import db


class LoadForecast(db.Model):
    __tablename__ = 'load_forecast'

    id = db.Column(db.Integer, primary_key=True)
    location = db.Column(db.String(100), nullable=False, index=True)
    forecast_datetime = db.Column(db.DateTime, nullable=False, index=True)
    horizon_hours = db.Column(db.Integer, nullable=False, default=24)
    method = db.Column(db.String(64), nullable=False)
    predicted_load_mw = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            'id': self.id,
            'location': self.location,
            'forecast_datetime': self.forecast_datetime.isoformat() if self.forecast_datetime else None,
            'horizon_hours': self.horizon_hours,
            'method': self.method,
            'predicted_load_mw': self.predicted_load_mw,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class ForecastHealthSnapshot(db.Model):
    __tablename__ = 'forecast_health_snapshot'

    id = db.Column(db.Integer, primary_key=True)
    region = db.Column(db.String(100), nullable=False, index=True)
    sample_count = db.Column(db.Integer, nullable=False, default=0)
    high_load_threshold_mw = db.Column(db.Float, nullable=True)
    peak_error_pct = db.Column(db.Float, nullable=True)
    bias_mw = db.Column(db.Float, nullable=True)
    bias_pct = db.Column(db.Float, nullable=True)
    high_load_miss_rate_pct = db.Column(db.Float, nullable=True)
    mape_pct = db.Column(db.Float, nullable=True)
    rmse_mw = db.Column(db.Float, nullable=True)
    captured_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            'id': self.id,
            'region': self.region,
            'sample_count': self.sample_count,
            'high_load_threshold_mw': self.high_load_threshold_mw,
            'peak_error_pct': self.peak_error_pct,
            'bias_mw': self.bias_mw,
            'bias_pct': self.bias_pct,
            'high_load_miss_rate_pct': self.high_load_miss_rate_pct,
            'mape_pct': self.mape_pct,
            'rmse_mw': self.rmse_mw,
            'captured_at': self.captured_at.isoformat() if self.captured_at else None,
        }


class LoadForecastAudit(db.Model):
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


class ForecastActualLoadLink(db.Model):
    __tablename__ = 'forecast_actual_load_link'

    id = db.Column(db.Integer, primary_key=True)
    forecast_id = db.Column(db.Integer, db.ForeignKey('load_forecast.id'), nullable=False, unique=True, index=True)
    region = db.Column(db.String(100), nullable=False, index=True)
    forecast_datetime = db.Column(db.DateTime, nullable=False, index=True)
    horizon_hours = db.Column(db.Integer, nullable=False, default=24)
    predicted_load_mw = db.Column(db.Float, nullable=False)
    actual_load_mw = db.Column(db.Float, nullable=False)
    error_pct = db.Column(db.Float, nullable=True)
    match_method = db.Column(db.String(64), nullable=False, default='forecast_id')
    matcher_inputs_json = db.Column(db.Text, nullable=True)
    ingested_by = db.Column(db.String(32), nullable=False, default='session_user')
    ingested_by_id = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            'id': self.id,
            'forecast_id': self.forecast_id,
            'region': self.region,
            'forecast_datetime': self.forecast_datetime.isoformat() if self.forecast_datetime else None,
            'horizon_hours': self.horizon_hours,
            'predicted_load_mw': self.predicted_load_mw,
            'actual_load_mw': self.actual_load_mw,
            'error_pct': self.error_pct,
            'match_method': self.match_method,
            'matcher_inputs_json': self.matcher_inputs_json,
            'ingested_by': self.ingested_by,
            'ingested_by_id': self.ingested_by_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
