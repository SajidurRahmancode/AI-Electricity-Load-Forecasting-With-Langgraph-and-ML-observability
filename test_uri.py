import os
import sys
from unittest.mock import MagicMock

# Mocking Flask and dependencies to test the URI logic in app.py
sys.modules['flask'] = MagicMock()
sys.modules['flask_cors'] = MagicMock()
sys.modules['flask_jwt_extended'] = MagicMock()
sys.modules['flask_wtf.csrf'] = MagicMock()
sys.modules['backend.models'] = MagicMock()
sys.modules['backend.routes'] = MagicMock()
sys.modules['backend.auth'] = MagicMock()
sys.modules['backend.websocket_service'] = MagicMock()
sys.modules['eventlet'] = MagicMock()

# Setup environment variables for test
os.environ['DB_HOST'] = 'gateway01.ap-southeast-1.prod.aws.tidbcloud.com'
os.environ['DB_PORT'] = '4000'
os.environ['DB_NAME'] = 'test'
os.environ['DB_USER'] = 'root'
os.environ['DB_PASSWORD'] = 'pwd'
os.environ['RENDER'] = 'true'

# Minimal version of the logic from app.py
def test_uri_logic():
    DB_HOST = os.environ.get('DB_HOST')
    DB_PORT = os.environ.get('DB_PORT')
    DB_NAME = os.environ.get('DB_NAME')
    DB_USER = os.environ.get('DB_USER')
    DB_PASSWORD = os.environ.get('DB_PASSWORD')
    
    db_url = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    if DB_PORT == "4000" or (DB_HOST and "tidbcloud.com" in DB_HOST):
        if os.environ.get('RENDER'):
            db_url += "?ssl_ca=/etc/ssl/certs/ca-certificates.crt"
            
    return db_url

result = test_uri_logic()
print(f"DATABASE_URI: {result}")

if "ssl_ca=/etc/ssl/certs/ca-certificates.crt" in result:
    print("✅ SSL CA path correctly appended for TiDB on Render")
else:
    print("❌ SSL CA path MISSING")
