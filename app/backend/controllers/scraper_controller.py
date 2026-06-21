"""JMA weather scraper route registrations.

Exposes endpoints for checking scraper status, triggering manual scrapes,
retrieving latest forecast data per prefecture, and listing configured
prefectures.  All endpoints are session-authenticated via `require_auth`.
The actual scraping logic lives in
`backend.services.jma_scraper_service`.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from app.backend.models.schemas import ScraperRunRequest

from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session

from app.backend.infrastructure.auth_guard import require_auth, enforce_rate_limit
from app.backend.models import get_db
from app.backend.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(enforce_rate_limit)])

def _get_jma_scraper():
    """Lazy accessor for JMAScraperService singleton."""
    try:
        from app.backend.services.jma_scraper_service import get_jma_scraper
        return get_jma_scraper()
    except Exception as e:
        logger.warning("JMAScraperService unavailable: %s", e)
        return None

@router.get('/scraper/status')
def scraper_status(current_user: User = Depends(require_auth)):
    """`GET /api/scraper/status` — return JMA scraper health and cache age."""
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "success": False,
                    "error": "JMA Scraper service not available",
                    "timestamp": datetime.now().isoformat(),
                }
            )

        status = scraper.get_status()
        return {"success": True, **status}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("/api/scraper/status error: %s", e)
        raise HTTPException(status_code=500, detail={"success": False, "error": str(e)})

@router.post('/scraper/run-now')
def scraper_run_now(
    payload: ScraperRunRequest = Body(default_factory=ScraperRunRequest),
    current_user: User = Depends(require_auth),
    db: Session = Depends(get_db)
):
    """`POST /api/scraper/run-now` — trigger an immediate JMA weather scrape."""
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            raise HTTPException(status_code=503, detail={"success": False, "error": "JMA Scraper not available"})

        prefecture_filter = payload.prefectures
        logger.info("Manual scrape triggered via API (prefectures=%s)", prefecture_filter)

        result = scraper.scrape_and_store(
            db_session=db,
            prefecture_names=prefecture_filter,
        )

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error("/api/scraper/run-now error: %s", e)
        raise HTTPException(status_code=500, detail={"success": False, "error": str(e)})

@router.get('/scraper/latest/{prefecture}')
def scraper_get_latest(prefecture: str, current_user: User = Depends(require_auth)):
    """`GET /api/scraper/latest/{prefecture}` — fetch latest forecast for one prefecture."""
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            raise HTTPException(status_code=503, detail={"success": False, "error": "JMA Scraper not available"})

        prefecture = prefecture.strip().title()
        logger.info("Fetching latest JMA data for: %s", prefecture)

        data = scraper.get_latest_for_prefecture(prefecture)
        if data is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "success": False,
                    "error": f"No data found for prefecture: {prefecture}",
                    "available_prefectures": list(scraper.prefectures.keys()),
                }
            )

        return {
            "success": True,
            "prefecture": prefecture,
            "forecast_days": len(data.get("forecasts", [])),
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("/api/scraper/latest/%s error: %s", prefecture, e)
        raise HTTPException(status_code=500, detail={"success": False, "error": str(e)})

@router.get('/scraper/prefectures')
def scraper_list_prefectures(current_user: User = Depends(require_auth)):
    """`GET /api/scraper/prefectures` — list configured and available prefectures."""
    try:
        from app.backend.services.jma_scraper_service import PREFECTURE_CONFIGS

        scraper = _get_jma_scraper()
        configured = list(scraper.prefectures.keys()) if scraper else []
        return {
            "success": True,
            "configured": configured,
            "available": list(PREFECTURE_CONFIGS.keys()),
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error("/api/scraper/prefectures error: %s", e)
        raise HTTPException(status_code=500, detail={"success": False, "error": str(e)})
