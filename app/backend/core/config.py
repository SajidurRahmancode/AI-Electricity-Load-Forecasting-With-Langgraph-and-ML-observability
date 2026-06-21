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

def resolve_secret(env_name: str, display_name: str) -> str:
    value = (os.getenv(env_name) or '').strip()
    if value:
        return value
    if IS_PRODUCTION:
        raise RuntimeError(f"Missing required secret: {env_name}")
    generated = secrets.token_urlsafe(48)
    logger.warning("%s not set; generated ephemeral secret for this process.", env_name)
    return generated
