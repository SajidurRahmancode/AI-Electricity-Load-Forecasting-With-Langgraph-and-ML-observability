"""Shared Flask extensions initialised before app context is available."""

from flask_wtf.csrf import CSRFProtect

# Shared CSRF extension used by app bootstrap and route decorators.
csrf = CSRFProtect()
