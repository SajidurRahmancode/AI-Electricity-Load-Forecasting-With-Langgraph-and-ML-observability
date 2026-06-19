# We set up our core SQLAlchemy database instance here, keeping our connection pool centralized.
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy import create_engine

Base = declarative_base()

engine = None
SessionLocal = None

def init_db(db_url: str, engine_options: dict = None):
    global engine, SessionLocal
    if engine_options is None:
        engine_options = {}
    engine = create_engine(db_url, **engine_options)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    if SessionLocal is None:
        raise RuntimeError("Database not initialized. Call init_db first.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

from .user import User
from .forecast import LoadForecast
from .actual_load import ActualLoadRecord
from .observability import ObservabilityPredictionRecord, ObservabilityStateSnapshot
from .scraper import JMAScraperLog
