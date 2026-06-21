import logging
from app.backend.core.config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD, DB_URL
from app.backend.models import init_db

logger = logging.getLogger(__name__)

def ensure_database_exists():
    try:
        import pymysql
        _conn = pymysql.connect(
            host=DB_HOST, port=int(DB_PORT),
            user=DB_USER, password=DB_PASSWORD,
            charset='utf8mb4'
        )
        with _conn.cursor() as _cur:
            _cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        _conn.commit()
        _conn.close()
        logger.info("Database '%s' ensured", DB_NAME)
    except Exception as e:
        logger.warning("Could not auto-create database '%s': %s", DB_NAME, e)

def apply_migrations():
    from alembic.config import Config
    from alembic import command
    alembic_cfg = Config("shared/config/alembic.ini")
    alembic_cfg.attributes['configure_logger'] = False
    alembic_cfg.set_main_option("sqlalchemy.url", DB_URL)
    command.upgrade(alembic_cfg, "head")
    logger.info("Database tables synchronized")

def setup_database():
    if not DB_URL.startswith("sqlite"):
        ensure_database_exists()
    from app.backend.models import init_db, engine, Base
    
    engine_opts = {}
    if DB_URL.startswith("sqlite"):
        engine_opts["connect_args"] = {"check_same_thread": False}
    else:
        engine_opts = {"pool_pre_ping": True, "pool_recycle": 280}
        
    init_db(DB_URL, engine_opts)
    from app.backend.models import engine
    Base.metadata.create_all(bind=engine)
