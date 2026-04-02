import pymysql

try:
    conn = pymysql.connect(host='localhost', user='root', password='', port=3306)
    cur = conn.cursor()
    cur.execute('CREATE DATABASE IF NOT EXISTS electricity_load_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci')
    cur.execute("SHOW DATABASES LIKE 'electricity_load_db'")
    result = cur.fetchall()
    conn.close()
    print('SUCCESS - Database created:', result)
except Exception as e:
    print('ERROR:', type(e).__name__, str(e))
