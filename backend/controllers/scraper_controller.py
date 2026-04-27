"""JMA weather scraper route registrations.

Exposes endpoints for checking scraper status, triggering manual scrapes,
retrieving latest forecast data per prefecture, and listing configured
prefectures.  All endpoints are session-or-JWT authenticated via
``@require_auth``.  The actual scraping logic lives in
``backend.services.jma_scraper_service``.
"""

from __future__ import annotations

import logging
from datetime import datetime

from flask import jsonify, request

from backend.extensions import csrf
from backend.models import db
from backend.infrastructure.auth_guard import require_auth

logger = logging.getLogger(__name__)


def _get_jma_scraper():
    """Lazy accessor for JMAScraperService singleton."""
    try:
        from backend.services.jma_scraper_service import get_jma_scraper

        return get_jma_scraper()
    except Exception as e:
        logger.warning("JMAScraperService unavailable: %s", e)
        return None


def register_scraper_routes(api):
    """Register JMA scraper endpoints on the API blueprint.

    Args:
        api: Flask Blueprint (``/api`` prefix) to attach routes to.
    """

    @api.route('/scraper/status', methods=['GET'])
    @require_auth
    def scraper_status():
        """``GET /api/scraper/status`` — return JMA scraper health and cache age.

        Returns 200 with scraper status dict (last run time, cache stats, etc.)
        or 503 if the scraper service failed to initialise.
        Auth: session or JWT.
        """
        try:
            scraper = _get_jma_scraper()
            if scraper is None:
                return jsonify({
                    "success": False,
                    "error": "JMA Scraper service not available",
                    "timestamp": datetime.now().isoformat(),
                }), 503

            status = scraper.get_status()
            return jsonify({"success": True, **status}), 200

        except Exception as e:
            logger.error("/api/scraper/status error: %s", e)
            return jsonify({"success": False, "error": str(e)}), 500

    @api.route('/scraper/run-now', methods=['POST'])
    @csrf.exempt
    @require_auth
    def scraper_run_now():
        """``POST /api/scraper/run-now`` — trigger an immediate JMA weather scrape.

        Request JSON (optional): ``{prefectures: ["Tokyo", "Osaka", ...]}``.
        If omitted, scrapes all configured prefectures.  Returns 200 with a
        result dict containing per-prefecture success/failure counts.
        Auth: session or JWT.  CSRF-exempt.
        """
        try:
            scraper = _get_jma_scraper()
            if scraper is None:
                return jsonify({"success": False, "error": "JMA Scraper not available"}), 503

            data = request.get_json(silent=True) or {}
            prefecture_filter = data.get("prefectures")

            logger.info("Manual scrape triggered via API (prefectures=%s)", prefecture_filter)

            result = scraper.scrape_and_store(
                db_session=db.session,
                prefecture_names=prefecture_filter,
            )

            return jsonify(result), 200

        except Exception as e:
            logger.error("/api/scraper/run-now error: %s", e)
            return jsonify({"success": False, "error": str(e)}), 500

    @api.route('/scraper/latest/<prefecture>', methods=['GET'])
    @require_auth
    def scraper_get_latest(prefecture: str):
        """``GET /api/scraper/latest/<prefecture>`` — fetch latest forecast for one prefecture.

        Path param ``prefecture`` is title-cased before lookup (e.g. "tokyo" → "Tokyo").
        Returns 200 with forecast data and day count, or 404 if no data exists
        for the requested prefecture (includes the list of available prefectures
        in the error payload).  Auth: session or JWT.
        """
        try:
            scraper = _get_jma_scraper()
            if scraper is None:
                return jsonify({"success": False, "error": "JMA Scraper not available"}), 503

            prefecture = prefecture.strip().title()
            logger.info("Fetching latest JMA data for: %s", prefecture)

            data = scraper.get_latest_for_prefecture(prefecture)
            if data is None:
                return jsonify({
                    "success": False,
                    "error": f"No data found for prefecture: {prefecture}",
                    "available_prefectures": list(scraper.prefectures.keys()),
                }), 404

            return jsonify({
                "success": True,
                "prefecture": prefecture,
                "forecast_days": len(data.get("forecasts", [])),
                "data": data,
                "timestamp": datetime.now().isoformat(),
            }), 200

        except Exception as e:
            logger.error("/api/scraper/latest/%s error: %s", prefecture, e)
            return jsonify({"success": False, "error": str(e)}), 500

    @api.route('/scraper/prefectures', methods=['GET'])
    @require_auth
    def scraper_list_prefectures():
        """``GET /api/scraper/prefectures`` — list configured and available prefectures.

        Returns 200 with ``{configured: [...], available: [...]}``.
        ``configured`` = prefectures the running scraper instance tracks.
        ``available`` = all prefectures defined in ``PREFECTURE_CONFIGS``.
        Auth: session or JWT.
        """
        try:
            from backend.services.jma_scraper_service import PREFECTURE_CONFIGS

            scraper = _get_jma_scraper()
            configured = list(scraper.prefectures.keys()) if scraper else []
            return jsonify({
                "success": True,
                "configured": configured,
                "available": list(PREFECTURE_CONFIGS.keys()),
                "timestamp": datetime.now().isoformat(),
            }), 200
        except Exception as e:
            logger.error("/api/scraper/prefectures error: %s", e)
            return jsonify({"success": False, "error": str(e)}), 500
