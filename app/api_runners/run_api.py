import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

load_dotenv()
from app.backend.infrastructure.logging_config import configure_logging
configure_logging()

import app.backend.core.middleware as mw
from app.backend.core.middleware import setup_middlewares
from app.backend.core.exceptions import setup_exception_handlers
from app.backend.core.database import setup_database, apply_migrations

from app.backend.controllers import api
from app.backend.controllers.auth_controller import router as auth_bp
from app.backend.controllers.websocket_controller import router as ws_router

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_database()
    # In production, migrations should happen in CI/CD, but for dev we run them here.
    try:
        apply_migrations()
        mw.IS_DB_READY = True
    except Exception as e:
        logger.error("Database init failed: %s", e)

    # Restore drift windows persisted by previous runs, otherwise the retrain
    # policy starts from an empty window on every boot.
    if mw.IS_DB_READY:
        try:
            from app.backend.infrastructure.ml_observability import get_observability

            hydration = get_observability().hydrate_state_from_db()
            if hydration.get("hydrated"):
                logger.info(
                    "Observability state hydrated: %d records across %s",
                    hydration.get("records_loaded", 0),
                    hydration.get("regions_loaded", []),
                )
            else:
                logger.info(
                    "Observability hydration skipped: %s",
                    hydration.get("reason", "unknown"),
                )
        except Exception as e:
            logger.warning("Observability hydration failed: %s", e)

    yield

app = FastAPI(lifespan=lifespan)
setup_middlewares(app)
setup_exception_handlers(app)

if os.path.isdir("app/frontend/static"):
    app.mount("/static", StaticFiles(directory="app/frontend/static"), name="static")

app.include_router(api, prefix="/api")
app.include_router(auth_bp, prefix="/auth")
app.include_router(ws_router, prefix="/api")

@app.get("/")
def index(request: Request):
    if 'user_id' in request.session:
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    return RedirectResponse(url="/auth/login", status_code=303)

if __name__ == '__main__':
    import uvicorn
    logger.info("Starting API Service")
    uvicorn.run("app.api_runners.run_api:app", host="0.0.0.0", port=5000, reload=False, log_config=None)
