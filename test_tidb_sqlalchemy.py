"""TiDB Cloud connectivity test using SQLAlchemy engine.

This mirrors how the Flask app will talk to TiDB when
SQLALCHEMY_DATABASE_URI / DB_* vars are set.
"""

import os

from sqlalchemy import create_engine, inspect, text
from dotenv import load_dotenv

load_dotenv()


def build_db_url() -> str:
    # Prefer explicit SQLALCHEMY_DATABASE_URI if provided (recommended for TiDB)
    explicit = os.getenv("SQLALCHEMY_DATABASE_URI") or os.getenv("DB_URL")
    if explicit:
        print("✅ Using SQLALCHEMY_DATABASE_URI / DB_URL from env")
        return explicit.strip()

    # Fallback: construct URL similar to app.py
    db_host = os.getenv("DB_HOST", "localhost").strip()
    db_port = os.getenv("DB_PORT", "3306").strip()
    db_name = os.getenv("DB_NAME", "flask_react_app").strip()
    db_user = os.getenv("DB_USER", "root").strip()
    db_password = os.getenv("DB_PASSWORD", "").strip()

    base = f"mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"

    # For TiDB Cloud, the recommended DSN from their console usually includes
    # SSL params already. If we are constructing manually, we can optionally
    # tack on ssl_ca, but for pure testing we just echo the base URL here.
    print("ℹ️ Constructed fallback DB URL (no extra SSL params):")
    print(f"  {base}")
    return base


def main() -> None:
    db_url = build_db_url()
    print("🔍 Testing SQLAlchemy engine with URL:")
    print(f"  {db_url}")

    try:
        engine = create_engine(db_url, pool_pre_ping=True, pool_recycle=280)
        with engine.connect() as conn:
            print("✅ Engine.connect() succeeded")
            result = conn.execute(text("SELECT 1 AS ok"))
            row = result.fetchone()
            print("  SELECT 1 result:", dict(row) if row is not None else None)

            insp = inspect(engine)
            tables = insp.get_table_names()
            print("  Existing tables:", tables)

        print("✅ SQLAlchemy test completed successfully")
    except Exception as exc:
        print("❌ SQLAlchemy TiDB test failed:")
        print(f"  {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
