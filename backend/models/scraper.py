"""JMA weather scrape log persistence model."""

from datetime import datetime
from backend.models import db


class JMAScraperLog(db.Model):
    """One row per prefecture scrape; stores the full forecast JSON payload."""

    __tablename__ = 'jma_scraper_log'

    id = db.Column(db.Integer, primary_key=True)
    prefecture = db.Column(db.String(64), nullable=False, index=True)
    area_code = db.Column(db.String(16), nullable=True)
    temp_code = db.Column(db.String(16), nullable=True)
    scraped_at = db.Column(db.DateTime, nullable=False, index=True)
    report_datetime = db.Column(db.String(64), nullable=True)
    forecast_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        """Serialise for API responses (excludes the large forecast_json blob)."""
        return {
            'id': self.id,
            'prefecture': self.prefecture,
            'area_code': self.area_code,
            'temp_code': self.temp_code,
            'scraped_at': self.scraped_at.isoformat() if self.scraped_at else None,
            'report_datetime': self.report_datetime,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
