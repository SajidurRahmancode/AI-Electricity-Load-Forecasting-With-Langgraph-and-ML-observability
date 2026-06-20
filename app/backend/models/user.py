# We define our core user database model here, utilizing secure PBKDF2 password hashing.

from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from sqlalchemy import Column, Integer, String, Boolean, DateTime
from app.backend.models import Base


class User(Base):
    # Represents an active user account complete with unique contact details and encrypted credentials.
    __tablename__ = 'user'

    id = Column(Integer, primary_key=True)
    username = Column(String(80), unique=True, nullable=False)
    email = Column(String(120), unique=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    def set_password(self, password):
        # Encrypts a plaintext password using salted PBKDF2-SHA256 before storing it.
        self.password_hash = generate_password_hash(password, method='pbkdf2:sha256')

    def check_password(self, password):
        # Verifies that an incoming password matches our stored hash securely.
        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        # Packages the user profile into a complete dictionary, including account status and creation timestamps.
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'is_active': self.is_active
        }

    def to_dict_safe(self):
        # Strips out internal metadata to return a clean, public-safe profile dictionary.
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email
        }
