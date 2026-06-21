from __future__ import annotations

from logging.config import fileConfig
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL, make_url


config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.backend.models import Base  # noqa: E402
from app.backend.models.user import User
from app.backend.models.forecast import LoadForecast, LoadForecastAudit
from app.backend.models.actual_load import ActualLoadRecord
from app.backend.models.observability import ObservabilityPredictionRecord, ObservabilityStateSnapshot
from app.backend.models.scraper import JMAScraperLog


target_metadata = Base.metadata


def _build_database_url() -> str:
    explicit = (os.getenv("DATABASE_URL") or "").strip()
    if explicit:
        return explicit

    db_host = os.getenv("DB_HOST", "localhost").strip()
    db_port = os.getenv("DB_PORT", "3306").strip()
    db_name = os.getenv("DB_NAME", "electricity_load_db").strip()
    db_user = os.getenv("DB_USER", "root").strip()
    db_password = os.getenv("DB_PASSWORD", "").strip()
    try:
        port_value = int(db_port)
    except (TypeError, ValueError):
        port_value = 3306

    return URL.create(
        drivername="mysql+pymysql",
        username=db_user,
        password=db_password,
        host=db_host,
        port=port_value,
        database=db_name,
    ).render_as_string(hide_password=False)


def _is_non_local_mysql(url_text: str) -> bool:
    try:
        parsed = make_url(url_text)
    except Exception:
        return False
    if not str(parsed.drivername).startswith("mysql"):
        return False
    host = str(parsed.host or "").strip().lower()
    return host not in {"", "localhost", "127.0.0.1", "::1"}


def _build_connect_args(url_text: str) -> dict:
    ssl_required_raw = (os.getenv("DB_SSL_REQUIRED") or "").strip().lower()
    ssl_required = ssl_required_raw in {"1", "true", "yes", "on"}
    if not ssl_required:
        ssl_required = _is_non_local_mysql(url_text)
    if not ssl_required:
        return {}

    ssl_ca = (os.getenv("DB_SSL_CA") or "").strip()
    if not ssl_ca:
        try:
            import certifi

            ssl_ca = certifi.where()
        except Exception:
            ssl_ca = ""

    if ssl_ca:
        return {"ssl": {"ca": ssl_ca}}
    return {"ssl": {}}


config.set_main_option("sqlalchemy.url", _build_database_url())


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        compare_server_default=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    db_url = config.get_main_option("sqlalchemy.url")
    connectable = create_engine(
        db_url,
        poolclass=pool.NullPool,
        connect_args=_build_connect_args(db_url),
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
