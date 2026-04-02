"""Direct TiDB Cloud connectivity test using PyMySQL.

Run this locally in your virtualenv after setting DB_*
(or SQLALCHEMY_DATABASE_URI) env vars to the same values
used on Render.
"""

import os
import certifi
import pymysql
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = int(os.getenv("DB_PORT", "4000"))
    db_user = os.getenv("DB_USER", "root")
    db_password = os.getenv("DB_PASSWORD", "")
    db_name = os.getenv("DB_NAME", "") or None

    print("🔍 Testing direct TiDB connection with PyMySQL...")
    print(f"  Host: {db_host}:{db_port}")
    print(f"  User: {db_user}")
    print(f"  Database: {db_name or '[none specified]'}")

    try:
        conn = pymysql.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_password,
            database=db_name,
            ssl={"ca": certifi.where()},
            cursorclass=pymysql.cursors.DictCursor,
        )
        print("✅ Connected to TiDB Cloud via PyMySQL")

        with conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok")
            row = cur.fetchone()
            print("  SELECT 1 result:", row)

        conn.close()
        print("✅ Connection closed cleanly")
    except Exception as exc:
        print("❌ Direct TiDB connection failed:")
        print(f"  {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
