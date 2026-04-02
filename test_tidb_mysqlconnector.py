"""Simple TiDB connectivity test using mysql.connector.

Requires mysql-connector-python to be installed in the active environment.
"""

import mysql.connector


def main() -> None:
    conn = mysql.connector.connect(
        host="gateway01.ap-southeast-1.prod.aws.tidbcloud.com",
        port=4000,
        user="3s7moZS7a3zyNtV.root",
        password="YYVFZXh9A560K1qB",
        database="weather",
        ssl_ca=r"o:\\portfolio\\Github upload\\Flask-Application\\ca.pem",
        ssl_verify_cert=True,
    )

    try:
        print("Connected!", conn.get_server_info())
    finally:
        conn.close()


if __name__ == "__main__":
    main()
