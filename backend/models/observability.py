from datetime import datetime
from backend.models import db


class ObservabilityPredictionRecord(db.Model):
    __tablename__ = 'observability_prediction_record'

    id = db.Column(db.Integer, primary_key=True)
    region = db.Column(db.String(100), nullable=False, index=True)
    forecast_id = db.Column(db.Integer, nullable=True, index=True)
    forecast_datetime = db.Column(db.DateTime, nullable=True, index=True)
    horizon_hours = db.Column(db.Integer, nullable=True)
    predicted_load_mw = db.Column(db.Float, nullable=False)
    actual_load_mw = db.Column(db.Float, nullable=True)
    error_pct = db.Column(db.Float, nullable=True)
    features_json = db.Column(db.Text, nullable=True)
    degraded_mode = db.Column(db.Boolean, nullable=False, default=False)
    method = db.Column(db.String(64), nullable=False, default='unknown')
    recorded_at = db.Column(db.DateTime, nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            'id': self.id,
            'region': self.region,
            'forecast_id': self.forecast_id,
            'forecast_datetime': self.forecast_datetime.isoformat() if self.forecast_datetime else None,
            'horizon_hours': self.horizon_hours,
            'predicted_load_mw': self.predicted_load_mw,
            'actual_load_mw': self.actual_load_mw,
            'error_pct': self.error_pct,
            'features_json': self.features_json,
            'degraded_mode': self.degraded_mode,
            'method': self.method,
            'recorded_at': self.recorded_at.isoformat() if self.recorded_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class ObservabilityStateSnapshot(db.Model):
    __tablename__ = 'observability_state_snapshot'

    id = db.Column(db.Integer, primary_key=True)
    state_key = db.Column(db.String(64), nullable=False, unique=True, index=True)
    state_json = db.Column(db.Text, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            'id': self.id,
            'state_key': self.state_key,
            'state_json': self.state_json,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }
