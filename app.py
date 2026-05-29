import os
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from dotenv import load_dotenv

from backend.infrastructure.logging_config import configure_logging
from backend.models import init_db
from backend.controllers import api
from backend.controllers.auth_controller import router as auth_bp
from backend.infrastructure.auth_guard import RequiresLoginException

load_dotenv()
configure_logging()
logger = logging.getLogger(__name__)

IS_DB_READY = False
DB_INIT_ERROR = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global IS_DB_READY, DB_INIT_ERROR
    DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
    DB_PORT = os.getenv('DB_PORT', '3306').strip()
    DB_NAME = os.getenv('DB_NAME', 'electricity_load_db').strip()
    DB_USER = os.getenv('DB_USER', 'root').strip()
    DB_PASSWORD = os.getenv('DB_PASSWORD', '').strip()

    db_url = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    logger.info("Database: %s@%s:%s/%s", DB_USER, DB_HOST, DB_PORT, DB_NAME)

    try:
        import pymysql
        _conn = pymysql.connect(
            host=DB_HOST, port=int(DB_PORT),
            user=DB_USER, password=DB_PASSWORD,
            charset='utf8mb4',
        )
        with _conn.cursor() as _cur:
            _cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        _conn.commit()
        _conn.close()
        logger.info("Database '%s' ensured", DB_NAME)
    except Exception as _e:
        logger.warning("Could not auto-create database '%s': %s", DB_NAME, _e)

    init_db(db_url, {"pool_pre_ping": True, "pool_recycle": 280})
    
    try:
        from backend.models import engine, Base
        import backend.models.user
        import backend.models.forecast
        Base.metadata.create_all(bind=engine)
        IS_DB_READY = True
        DB_INIT_ERROR = None
        logger.info("Database tables synchronized")
    except Exception as e:
        DB_INIT_ERROR = f"{type(e).__name__}: {e}"
        logger.error("Database init failed: %s", DB_INIT_ERROR)
        
    yield
    # Shutdown

app_env = os.getenv('APP_ENV', 'development').strip().lower()
is_production = app_env in {'production', 'staging'}

def resolve_secret(env_name: str, display_name: str) -> str:
    value = (os.getenv(env_name) or '').strip()
    if value:
        return value
    if is_production:
        raise RuntimeError(f"Missing required secret: {env_name}")
    generated = secrets.token_urlsafe(48)
    logger.warning("%s not set; generated ephemeral secret for this process.", env_name)
    return generated

secret_key = resolve_secret('FASTAPI_SECRET_KEY', 'Session secret')

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    SessionMiddleware,
    secret_key=secret_key,
    max_age=7 * 24 * 60 * 60, # 7 days
)

# We check if the static directory exists before mounting to avoid errors if it's missing
if os.path.isdir("frontend/static"):
    app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

app.include_router(api, prefix="/api")
app.include_router(auth_bp, prefix="/auth")

@app.get("/")
def index(request: Request):
    if 'user_id' in request.session:
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    return RedirectResponse(url="/auth/login", status_code=303)

@app.exception_handler(RequiresLoginException)
async def requires_login_exception_handler(request: Request, exc: RequiresLoginException):
    return RedirectResponse(url="/auth/login", status_code=303)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    trace_id = uuid.uuid4().hex
    wants_json = request.url.path.startswith('/api/') or 'application/json' in (request.headers.get('accept') or '')
    
    logger.error("GLOBAL 500 trace_id=%s: %s", trace_id, str(exc), exc_info=True)
    payload = {
        "error": "Internal Server Error",
        "message": "An unexpected server error occurred.",
        "trace_id": trace_id,
    }
    if wants_json:
        return JSONResponse(status_code=500, content=payload)
    return HTMLResponse(f"<h1>500 Internal Server Error</h1><p>An unexpected server error occurred.</p><p>trace_id: {trace_id}</p>", status_code=500)

@app.middleware("http")
async def add_process_time_header_and_log(request: Request, call_next):
    start_time = time.time()
    
    # DB Readiness check for non-static routes
    if not request.url.path.startswith('/static') and request.url.path != '/health' and request.url.path != '/api/health':
        if not IS_DB_READY and (request.url.path.startswith('/api/') or request.method == 'POST'):
            return JSONResponse(
                status_code=503,
                content={
                    "error": "Service Temporarily Unavailable",
                    "message": "Database is initializing. Please try again shortly.",
                }
            )

    response = await call_next(request)
    
    if not request.url.path.startswith('/static'):
        process_time = (time.time() - start_time) * 1000
        logger.info("<<< %s %s -> %d (%.1fms)", request.method, request.url.path, response.status_code, process_time)
        
    return response

if __name__ == '__main__':
    import uvicorn
    debug_val = os.getenv('APP_DEBUG', 'true')
    debug_mode = str(debug_val).strip().lower() in {'1', 'true', 'yes', 'on'}

    logger.info("Starting AI Electricity Load Forecasting POC (FastAPI)")
    logger.info("Web:      http://localhost:5000")
    logger.info("Auth:     http://localhost:5000/auth/login")
    logger.info("Forecast: http://localhost:5000/auth/forecasts")

    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=debug_mode)