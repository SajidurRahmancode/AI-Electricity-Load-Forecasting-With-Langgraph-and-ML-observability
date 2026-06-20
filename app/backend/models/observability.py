from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text
from app.backend.models import Base

class ObservabilityPredictionRecord(Base):
    __tablename__ = 'observability_prediction_record'

    id = Column(Integer, primary_key=True)
    region = Column(String(100), nullable=False, index=True)
    forecast_id = Column(Integer, nullable=True, index=True)
    forecast_datetime = Column(DateTime, nullable=True, index=True)
    horizon_hours = Column(Integer, nullable=True)
    predicted_load_mw = Column(Float, nullable=False)
    actual_load_mw = Column(Float, nullable=True)
    error_pct = Column(Float, nullable=True)
    features_json = Column(Text, nullable=True)
    degraded_mode = Column(Boolean, nullable=False, default=False)
    method = Column(String(64), nullable=False, default='unknown')
    recorded_at = Column(DateTime, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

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


class ObservabilityStateSnapshot(Base):
    __tablename__ = 'observability_state_snapshot'

    id = Column(Integer, primary_key=True)
    state_key = Column(String(64), nullable=False, unique=True, index=True)
    state_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            'id': self.id,
            'state_key': self.state_key,
            'state_json': self.state_json,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }
