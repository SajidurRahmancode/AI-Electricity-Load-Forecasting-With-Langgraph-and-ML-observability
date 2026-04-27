"""Application user model with PBKDF2 password hashing."""

from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from backend.models import db


class User(db.Model):
    """Registered application user with hashed credentials."""

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)

    def set_password(self, password):
        """Hash *password* with PBKDF2-SHA256 and store the result."""
        self.password_hash = generate_password_hash(password, method='pbkdf2:sha256')

    def check_password(self, password):
        """Return True if *password* matches the stored hash."""
        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        """Serialise to dict including timestamps and active status."""
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'is_active': self.is_active
        }

    def to_dict_safe(self):
        """Serialise to a public-safe subset (id, username, email only)."""
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email
        }
