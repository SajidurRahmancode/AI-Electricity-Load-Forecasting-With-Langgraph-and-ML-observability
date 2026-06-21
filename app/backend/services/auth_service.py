# We handle all our core user authentication and registration business logic here, keeping
# database queries and password hashing strictly separated from our HTTP controllers.

from __future__ import annotations

import logging
from typing import Optional, Tuple
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.backend.models.user import User

logger = logging.getLogger(__name__)


class AuthService:
    # Manages secure user signups, logins, and account status verifications against our database.

    @staticmethod
    def authenticate_user(
        db: Session, username_or_email: str, password: str
    ) -> Tuple[bool, Optional[User], Optional[str], Optional[str]]:
        # Checks if the provided username or email matches an active account and verifies the password securely.
        username_or_email = username_or_email.strip()
        if not username_or_email or not password:
            return False, None, "Username/email and password are required.", "missing_fields"

        try:
            user = db.query(User).filter(
                (User.username == username_or_email) | (User.email == username_or_email)
            ).first()

            if not user or not user.check_password(password):
                return False, None, "Invalid username/email or password.", "invalid_credentials"

            if not user.is_active:
                return False, user, "Account is deactivated.", "account_deactivated"

            return True, user, None, None
        except Exception as exc:
            logger.error("Authentication DB error: %s", exc, exc_info=True)
            return False, None, "An internal error occurred during authentication.", "internal_error"

    @staticmethod
    def register_user(
        db: Session, username: str, email: str, password: str
    ) -> Tuple[bool, Optional[User], Optional[str], Optional[str]]:
        # Validates that a new username and email are unique before hashing the password and committing the account.
        username = username.strip()
        email = email.strip()

        if not username or not email or not password:
            return False, None, "Username, email, and password are required.", "missing_fields"

        try:
            existing_user = db.query(User).filter(
                (User.username == username) | (User.email == email)
            ).first()
            if existing_user:
                if existing_user.username == username:
                    return False, None, "Username already exists.", "username_exists"
                return False, None, "Email already registered.", "email_exists"

            # Create new user
            new_user = User(username=username, email=email)
            new_user.set_password(password)

            db.add(new_user)
            db.commit()
            logger.info("New user registered successfully: user_id=%s", new_user.id)
            return True, new_user, None, None

        except IntegrityError as exc:
            db.rollback()
            logger.warning("Signup integrity error: %s", exc)
            return False, None, "Username or email already registered.", "duplicate_account"

        except Exception as exc:
            db.rollback()
            logger.error("Signup DB error: %s", exc, exc_info=True)
            return False, None, "Error creating account. Please try again.", "db_error"
