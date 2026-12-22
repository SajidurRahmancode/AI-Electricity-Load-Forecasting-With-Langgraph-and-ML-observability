import os
import secrets
import logging

logger = logging.getLogger(__name__)

APP_ENV = os.getenv('APP_ENV', 'development').strip().lower()
IS_PRODUCTION = APP_ENV in {'production', 'staging'}

DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
DB_PORT = os.getenv('DB_PORT', '3306').strip()
DB_NAME = os.getenv('DB_NAME', 'electricity_load_db').strip()
DB_USER = os.getenv('DB_USER', 'root').strip()
DB_PASSWORD = os.getenv('DB_PASSWORD', '').strip()

DB_URL = os.getenv('DATABASE_URL', f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db').strip()

# Local origins used when CORS_ALLOWED_ORIGINS is unset outside production.
DEV_CORS_ORIGINS = [
    'http://localhost:8000',
    'http://127.0.0.1:8000',
    'http://localhost:3000',
    'http://127.0.0.1:3000',
]


def resolve_cors_origins() -> list[str]:
    """Return the explicit CORS allow-list.

    The API authenticates with a session cookie, so credentialed requests must
    never be paired with a wildcard origin: that lets any site call /api/* as a
    logged-in victim and read the response. Origins are therefore always
    explicit, and production refuses to start without them.
    """
    raw = (os.getenv('CORS_ALLOWED_ORIGINS') or '').strip()
    if raw:
        origins = [o.strip().rstrip('/') for o in raw.split(',') if o.strip()]
        if '*' in origins:
            raise RuntimeError(
                "CORS_ALLOWED_ORIGINS must not contain '*': a wildcard origin "
                "cannot be combined with cookie credentials."
            )
        if origins:
            return origins

    if IS_PRODUCTION:
        raise RuntimeError(
            "Missing required config: CORS_ALLOWED_ORIGINS "
            "(comma-separated list of allowed frontend origins)"
        )

    logger.warning(
        "CORS_ALLOWED_ORIGINS not set; allowing local development origins only: %s",
        ', '.join(DEV_CORS_ORIGINS),
    )
    return list(DEV_CORS_ORIGINS)


def resolve_secret(env_name: str, display_name: str) -> str:
    value = (os.getenv(env_name) or '').strip()
    if value:
        return value
    if IS_PRODUCTION:
        raise RuntimeError(f"Missing required secret: {env_name}")
    # For local development, use a static default so sessions aren't invalidated on every server restart
    static_dev_secret = "dev_secret_key_do_not_use_in_prod_" + env_name
    logger.warning("%s not set; using static dev secret. DO NOT USE IN PRODUCTION.", env_name)
    return static_dev_secret
