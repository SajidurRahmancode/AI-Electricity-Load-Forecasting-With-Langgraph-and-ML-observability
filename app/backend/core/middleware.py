import time
import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from app.backend.core.config import resolve_cors_origins, resolve_secret

logger = logging.getLogger(__name__)

IS_DB_READY = False

def setup_middlewares(app: FastAPI):
    secret_key = resolve_secret('FASTAPI_SECRET_KEY', 'Session secret')
    allowed_origins = resolve_cors_origins()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(
        SessionMiddleware,
        secret_key=secret_key,
        max_age=7 * 24 * 60 * 60, # 7 days
    )

    @app.middleware("http")
    async def add_process_time_header_and_log(request: Request, call_next):
        start_time = time.time()
        
        # DB Readiness check for non-static routes
        if not request.url.path.startswith('/static') and request.url.path not in ('/health', '/api/health'):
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
