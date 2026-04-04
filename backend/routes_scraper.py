"""Scraper route registrations extracted from routes.py."""

from __future__ import annotations

import logging
from datetime import datetime

from flask import jsonify, request

from backend.extensions import csrf
from backend.models import db
from backend.auth_guard import require_auth

logger = logging.getLogger(__name__)


def _get_jma_scraper():
    """Lazy accessor for JMAScraperService singleton."""
    try:
        from backend.jma_scraper_service import get_jma_scraper

        return get_jma_scraper()
    except Exception as e:
        logger.warning("JMAScraperService unavailable: %s", e)
        return None


def register_scraper_routes(api):
    @api.route('/scraper/status', methods=['GET'])
    @require_auth
    def scraper_status():
        """GET /api/scraper/status"""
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
        """POST /api/scraper/run-now"""
        try:
            scraper = _get_jma_scraper()
            if scraper is None:
                return jsonify({"success": False, "error": "JMA Scraper not available"}), 503

            data = request.get_json(silent=True) or {}
            prefecture_filter = data.get("prefectures")

            logger.info("Manual scrape triggered via API (prefectures=%s)", prefecture_filter)

            result = scraper.scrape_and_store(
                db_session=db.session,
                chroma_collection=None,
                prefecture_names=prefecture_filter,
            )

            return jsonify(result), 200

        except Exception as e:
            logger.error("/api/scraper/run-now error: %s", e)
            return jsonify({"success": False, "error": str(e)}), 500

    @api.route('/scraper/latest/<prefecture>', methods=['GET'])
    @require_auth
    def scraper_get_latest(prefecture: str):
        """GET /api/scraper/latest/<prefecture>"""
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
        """GET /api/scraper/prefectures"""
        try:
            from backend.jma_scraper_service import PREFECTURE_CONFIGS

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
