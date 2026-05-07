"""Shared auth and authorization helpers for route modules."""

from __future__ import annotations

import os

from flask import jsonify


def admin_email_set() -> set:
    """Parse the ADMIN_EMAILS env var (comma-separated) into a lowercase set."""
    raw_value = os.getenv("ADMIN_EMAILS", "")
    return {
        email.strip().lower()
        for email in raw_value.split(",")
        if email.strip()
    }


def is_admin_user(user) -> bool:
    """Return True if *user*'s email is in the ADMIN_EMAILS env var."""
    if user is None:
        return False
    admins = admin_email_set()
    if not admins:
        return False
    email = getattr(user, "email", "") or ""
    return email.lower() in admins



