from datetime import datetime
from backend.models import db


class ServiceReplayNonceGuard(db.Model):
    __tablename__ = 'service_replay_nonce_guard'

    id = db.Column(db.Integer, primary_key=True)
    service_name = db.Column(db.String(128), nullable=False, index=True)
    nonce = db.Column(db.String(128), nullable=False, index=True)
    request_hash = db.Column(db.String(64), nullable=False, index=True)
    request_timestamp = db.Column(db.DateTime, nullable=False, index=True)
    expires_at = db.Column(db.DateTime, nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        db.UniqueConstraint('service_name', 'nonce', name='uq_service_nonce_guard_service_nonce'),
    )

    def to_dict(self):
        return {
            'id': self.id,
            'service_name': self.service_name,
            'nonce': self.nonce,
            'request_hash': self.request_hash,
            'request_timestamp': self.request_timestamp.isoformat() if self.request_timestamp else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class ServicePrincipalAuditLog(db.Model):
    __tablename__ = 'service_principal_audit_log'

    id = db.Column(db.Integer, primary_key=True)
    service_name = db.Column(db.String(128), nullable=False, index=True)
    endpoint = db.Column(db.String(255), nullable=False, index=True)
    method = db.Column(db.String(16), nullable=False, default='POST')
    required_scope = db.Column(db.String(128), nullable=True)
    nonce = db.Column(db.String(128), nullable=True)
    request_timestamp = db.Column(db.DateTime, nullable=True)
    response_status = db.Column(db.Integer, nullable=False, index=True)
    outcome = db.Column(db.String(64), nullable=False, index=True)
    replay_blocked = db.Column(db.Boolean, nullable=False, default=False)
    rate_limited = db.Column(db.Boolean, nullable=False, default=False)
    latency_ms = db.Column(db.Float, nullable=True)
    details_json = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            'id': self.id,
            'service_name': self.service_name,
            'endpoint': self.endpoint,
            'method': self.method,
            'required_scope': self.required_scope,
            'nonce': self.nonce,
            'request_timestamp': self.request_timestamp.isoformat() if self.request_timestamp else None,
            'response_status': self.response_status,
            'outcome': self.outcome,
            'replay_blocked': self.replay_blocked,
            'rate_limited': self.rate_limited,
            'latency_ms': self.latency_ms,
            'details_json': self.details_json,
            'ip_address': self.ip_address,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
