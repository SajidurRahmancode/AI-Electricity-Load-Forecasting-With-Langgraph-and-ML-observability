from datetime import datetime
from backend.models import db


class ActualLoadRecord(db.Model):
    __tablename__ = 'actual_load_record'

    id = db.Column(db.Integer, primary_key=True)
    region = db.Column(db.String(100), nullable=False, index=True)
    record_date = db.Column(db.Date, nullable=False, index=True)
    hour = db.Column(db.Integer, nullable=False)
    actual_load_mw = db.Column(db.Float, nullable=False)
    source = db.Column(db.String(32), nullable=False, default='tepco')
    ingested_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        db.UniqueConstraint('region', 'record_date', 'hour', name='uq_actual_load_region_date_hour'),
    )

    def to_dict(self):
        return {
            'id': self.id,
            'region': self.region,
            'record_date': self.record_date.isoformat() if self.record_date else None,
            'hour': self.hour,
            'actual_load_mw': self.actual_load_mw,
            'source': self.source,
            'ingested_at': self.ingested_at.isoformat() if self.ingested_at else None,
        }
