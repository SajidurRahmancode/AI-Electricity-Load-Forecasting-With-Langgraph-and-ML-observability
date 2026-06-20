from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Date, UniqueConstraint
from sqlalchemy.orm import validates
from app.backend.models import Base

class ActualLoadRecord(Base):
    __tablename__ = 'actual_load_record'

    id = Column(Integer, primary_key=True)
    region = Column(String(100), nullable=False, index=True)
    record_date = Column(Date, nullable=False, index=True)
    hour = Column(Integer, nullable=False)
    actual_load_mw = Column(Float, nullable=False)
    source = Column(String(32), nullable=False, default='tepco')
    ingested_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint('region', 'record_date', 'hour', name='uq_actual_load_region_date_hour'),
    )

    @validates("actual_load_mw")
    def validate_actual_load_mw(self, key, value):
        if value < 0 or value > 200000:
            raise ValueError(f"Invalid actual load: {value} MW")
        return value

    @validates("hour")
    def validate_hour(self, key, value):
        if value < 0 or value > 23:
            raise ValueError(f"Invalid hour: {value}")
        return value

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
