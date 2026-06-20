import uuid
import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse, HTMLResponse
from app.backend.infrastructure.auth_guard import RequiresLoginException

logger = logging.getLogger(__name__)

def setup_exception_handlers(app: FastAPI):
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
