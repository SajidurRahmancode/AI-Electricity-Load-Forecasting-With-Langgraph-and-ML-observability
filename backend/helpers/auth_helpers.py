"""Shared auth and authorization helpers for route modules."""

from __future__ import annotations

import os
from typing import Optional

from flask import jsonify


def coerce_user_id(value) -> Optional[int]:
    """Coerce *value* to int, returning None on failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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


def ensure_owner_or_admin(actor, target_user_id: int):
    """Return None if *actor* owns *target_user_id* or is admin; else JSON error tuple."""
    if actor is None:
        return jsonify({"message": "Authentication required"}), 401
    if actor.id == target_user_id or is_admin_user(actor):
        return None
    return jsonify({"message": "Forbidden: insufficient privileges"}), 403


def require_admin(actor):
    """Return None if *actor* is an admin; else JSON error tuple (401 or 403)."""
    if actor is None:
        return jsonify({"message": "Authentication required"}), 401
    if is_admin_user(actor):
        return None
    return jsonify({"message": "Forbidden: admin privileges required"}), 403
