"""
JMA Weather Scraper Service
===========================
Backend service that wraps the JP scraper logic into a production-ready
service class for use within the Flask application.

Data collected here is used as INPUT FEATURES for the electricity load
forecasting model — temperature, weather code, precipitation probability
are all strong predictors of electricity demand in Japan.

Schedule: Every 30 minutes (configurable via JMA_SCRAPER_INTERVAL_MINUTES).
Output  : Saved to `jma_scraper_log` DB table + ChromaDB vector store.
"""

import os
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Japan prefecture → JMA region code mapping
# (subset of main prefectures used for electricity load forecasting)
# ---------------------------------------------------------------------------
PREFECTURE_CONFIGS = {
    "Tokyo":     {"area_code": "130000", "temp_code": "44132"},
    "Osaka":     {"area_code": "270000", "temp_code": "62078"},
    "Hokkaido":  {"area_code": "016010", "temp_code": "14163"},
    "Aichi":     {"area_code": "230000", "temp_code": "51106"},
    "Fukuoka":   {"area_code": "400000", "temp_code": "82182"},
    "Okinawa":   {"area_code": "471000", "temp_code": "91197"},
    "Miyagi":    {"area_code": "040000", "temp_code": "34392"},
    "Hiroshima": {"area_code": "340000", "temp_code": "67437"},
    "Kyoto":     {"area_code": "260010", "temp_code": "61286"},
    "Kanagawa":  {"area_code": "140000", "temp_code": "46106"},
}

# JMA API base URLs
JMA_FORECAST_URL = "https://www.jma.go.jp/bosai/forecast/data/forecast/{area_code}.json"
JMA_OVERVIEW_URL = "https://www.jma.go.jp/bosai/forecast/data/overview_forecast/{area_code}.json"

# Weather code → human-readable interpretation
WEATHER_CODE_MAP = {
    100: "Sunny", 101: "Sunny, partly cloudy", 102: "Sunny, occasional rain",
    110: "Sunny then cloudy", 111: "Sunny, later cloudy",
    200: "Cloudy", 201: "Cloudy, sometimes sunny", 202: "Cloudy with occasional rain",
    203: "Cloudy, sometimes rainy", 210: "Cloudy then sometimes sunny",
    211: "Cloudy then sunny", 214: "Cloudy then rainy",
    270: "Snow or rain", 281: "Cloudy with occasional snow or rain",
    300: "Rainy", 301: "Rainy, later cloudy", 302: "Rainy, with thunder",
    313: "Rainy then cloudy",
}


class JMAScraperService:
    """
    Service that fetches JMA weather forecast data via the official JMA JSON API
    and prepares it for use as electricity load forecasting input features.

    The scraper targets up to 10 major Japanese prefectures and extracts:
      - Weather codes (sunny/cloudy/rain)
      - Min/Max temperature forecasts
      - Precipitation probability
      - 6-hourly forecasts for up to 7 days
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; ElectricityForecastBot/1.0)",
            "Accept": "application/json,text/html,*/*",
        })
        self.prefectures = self._get_configured_prefectures()
        self.output_dir = Path("data/jma_raw")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._scrape_count = 0

        logger.info(
            "✅ JMAScraperService initialized — %d prefectures configured",
            len(self.prefectures)
        )

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    def _get_configured_prefectures(self) -> dict:
        """Return only the prefectures listed in JMA_SCRAPER_PREFECTURES env var."""
        env_val = os.getenv("JMA_SCRAPER_PREFECTURES", "")
        if env_val:
            names = [n.strip() for n in env_val.split(",") if n.strip()]
            return {k: v for k, v in PREFECTURE_CONFIGS.items() if k in names}
        return PREFECTURE_CONFIGS  # default: all

    # ------------------------------------------------------------------
    # Core scraping methods
    # ------------------------------------------------------------------

    def scrape_prefecture(self, name: str, config: dict) -> Optional[dict]:
        """
        Fetch and parse JMA forecast JSON for a single prefecture.

        Returns a dict with structured forecast data, or None on failure.
        """
        area_code = config["area_code"]
        temp_code = config.get("temp_code")
        url = JMA_FORECAST_URL.format(area_code=area_code)

        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()
            raw = resp.json()
        except Exception as e:
            logger.warning("⚠️ JMA fetch failed for %s (%s): %s", name, area_code, e)
            return None

        try:
            result = self._parse_forecast(name, area_code, temp_code, raw)
            return result
        except Exception as e:
            logger.warning("⚠️ JMA parse failed for %s: %s", name, e)
            return None

    def _parse_forecast(self, prefecture: str, area_code: str, temp_code: Optional[str], raw: list) -> dict:
        """
        Parse the JMA forecast JSON structure into a flat, ML-ready record.

        JMA JSON structure (simplified):
          [
            { "timeSeries": [ {weather codes}, {precipitation}, {temps} ] },
            { "timeSeries": [ {weekly temps} ] }
          ]
        """
        scraped_at = datetime.now().isoformat()
        record = {
            "prefecture": prefecture,
            "area_code": area_code,
            "temp_code": temp_code,
            "scraped_at": scraped_at,
            "forecasts": [],   # list of day-level forecast dicts
        }

        # --- 3-day detailed forecast (index 0) ---
        if not raw:
            return record

        series_3day = raw[0].get("timeSeries", [])
        publishing_office = raw[0].get("publishingOffice", "")
        report_datetime = raw[0].get("reportDatetime", "")

        record["publishing_office"] = publishing_office
        record["report_datetime"] = report_datetime

        # Weather codes series (idx 0 within timeSeries)
        weather_series = series_3day[0] if len(series_3day) > 0 else {}
        weather_dates = weather_series.get("timeDefines", [])
        areas = weather_series.get("areas", [])

        # Find matching area (first available)
        weather_codes = []
        weather_descriptions = []
        if areas:
            first_area = areas[0]
            weather_codes = first_area.get("weatherCodes", [])
            weathers = first_area.get("weathers", [])
            weather_descriptions = [w.replace("\u3000", " ").strip() for w in weathers]
            winds = first_area.get("winds", [])
            waves = first_area.get("waves", [])
        else:
            winds = waves = []

        # Precipitation probability (idx 1)
        precip_series = series_3day[1] if len(series_3day) > 1 else {}
        precip_dates = precip_series.get("timeDefines", [])
        precip_areas = precip_series.get("areas", [])
        precip_probs = []
        if precip_areas:
            precip_probs = precip_areas[0].get("pops", [])  # precipitation probabilities %

        # Temperature (idx 2) — min/max per day
        temp_series = series_3day[2] if len(series_3day) > 2 else {}
        temp_areas = temp_series.get("areas", [])
        temp_dates = temp_series.get("timeDefines", [])
        temps_min = []
        temps_max = []
        if temp_areas:
            # Find area with matching temp_code if available
            chosen_temp_area = temp_areas[0]
            if temp_code:
                for ta in temp_areas:
                    if ta.get("area", {}).get("code") == temp_code:
                        chosen_temp_area = ta
                        break
            temps_min = chosen_temp_area.get("tempsMin", [])
            temps_max = chosen_temp_area.get("tempsMax", [])

        # --- 7-day extended forecast (index 1) ---
        weekly_temps_min = []
        weekly_temps_max = []
        weekly_weather_codes = []
        weekly_pops = []
        weekly_dates = []
        if len(raw) > 1:
            series_weekly = raw[1].get("timeSeries", [])
            if series_weekly:
                # weekly weather codes
                wc_series = series_weekly[0] if len(series_weekly) > 0 else {}
                weekly_dates = wc_series.get("timeDefines", [])
                wc_areas = wc_series.get("areas", [])
                if wc_areas:
                    weekly_weather_codes = wc_areas[0].get("weatherCodes", [])
                    weekly_pops = wc_areas[0].get("pops", [])
                # weekly temps
                wt_series = series_weekly[1] if len(series_weekly) > 1 else {}
                wt_areas = wt_series.get("areas", [])
                if wt_areas:
                    # prefer temp_code match
                    chosen_wt_area = wt_areas[0]
                    if temp_code:
                        for wta in wt_areas:
                            if wta.get("area", {}).get("code") == temp_code:
                                chosen_wt_area = wta
                                break
                    weekly_temps_min = chosen_wt_area.get("tempsMin", [])
                    weekly_temps_max = chosen_wt_area.get("tempsMax", [])

        # Build 3-day temp lookup: {date_str → (min, max)}
        temp_by_date = {}
        for i, td in enumerate(temp_dates):
            t_min = _safe_float(temps_min[i]) if i < len(temps_min) else None
            t_max = _safe_float(temps_max[i]) if i < len(temps_max) else None
            # JMA date string — normalise to date-only prefix for matching
            temp_by_date[str(td)[:10]] = (t_min, t_max)

        # Merge 3-day + weekly into unified day list
        for i, date_str in enumerate(weather_dates):
            code = weather_codes[i] if i < len(weather_codes) else None
            desc = weather_descriptions[i] if i < len(weather_descriptions) else ""
            wind = winds[i] if i < len(winds) else ""
            wave = waves[i] if i < len(waves) else ""

            # Look up temp by date-prefix
            date_key = str(date_str)[:10]
            t_min, t_max = temp_by_date.get(date_key, (None, None))

            try:
                code_int = int(code) if code else None
                interpretation = WEATHER_CODE_MAP.get(code_int, desc[:40] if desc else "Unknown")
            except (ValueError, TypeError):
                code_int = None
                interpretation = desc[:40] if desc else "Unknown"

            record["forecasts"].append({
                "date": date_str,
                "forecast_type": "3day",
                "weather_code": code_int,
                "weather_description": desc,
                "weather_interpretation": interpretation,
                "wind": wind,
                "wave": wave,
                "temp_min": t_min,
                "temp_max": t_max,
                "precipitation_prob": None,  # filled from precip series below
            })

        # Attach precip probs to matching dates (6-hourly → use date prefix)
        precip_by_date = {}
        for i, pdate in enumerate(precip_dates):
            prob = _safe_float(precip_probs[i]) if i < len(precip_probs) else None
            dk = str(pdate)[:10]
            # Use first non-None prob for each date
            if dk not in precip_by_date and prob is not None:
                precip_by_date[dk] = prob
        for f in record["forecasts"]:
            dk = str(f["date"])[:10]
            if dk in precip_by_date:
                f["precipitation_prob"] = precip_by_date[dk]

        # Append weekly days not already covered
        covered_dates = {f["date"] for f in record["forecasts"]}
        for i, date_str in enumerate(weekly_dates):
            if date_str in covered_dates:
                continue
            code = weekly_weather_codes[i] if i < len(weekly_weather_codes) else None
            pop = _safe_float(weekly_pops[i]) if i < len(weekly_pops) else None
            t_min = _safe_float(weekly_temps_min[i]) if i < len(weekly_temps_min) else None
            t_max = _safe_float(weekly_temps_max[i]) if i < len(weekly_temps_max) else None
            try:
                code_int = int(code) if code else None
                interpretation = WEATHER_CODE_MAP.get(code_int, "")
            except (ValueError, TypeError):
                code_int = None
                interpretation = ""
            record["forecasts"].append({
                "date": date_str,
                "forecast_type": "weekly",
                "weather_code": code_int,
                "weather_description": "",
                "weather_interpretation": interpretation,
                "wind": "",
                "wave": "",
                "temp_min": t_min,
                "temp_max": t_max,
                "precipitation_prob": pop,
            })

        return record

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scrape_prefectures(self, prefecture_names: Optional[list] = None) -> list:
        """
        Scrape forecast data for the given list of prefectures (or all configured).

        Returns a list of parsed forecast dicts.
        """
        targets = self.prefectures
        if prefecture_names:
            targets = {k: v for k, v in PREFECTURE_CONFIGS.items() if k in prefecture_names}

        results = []
        for idx, (name, config) in enumerate(targets.items(), 1):
            logger.info("[%d/%d] Scraping %s...", idx, len(targets), name)
            data = self.scrape_prefecture(name, config)
            if data:
                results.append(data)
                day_count = len(data.get("forecasts", []))
                logger.info("  ✅ %s — %d forecast records", name, day_count)
            else:
                logger.warning("  ❌ %s — scrape failed", name)
            time.sleep(0.5)  # polite delay between requests

        self._scrape_count += 1
        logger.info(
            "Scrape #%d complete: %d/%d prefectures successful",
            self._scrape_count, len(results), len(targets)
        )
        return results

    def save_to_json(self, results: list, tag: str = "") -> Path:
        """Save raw scrape results as a timestamped JSON file."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"jma_{ts}{('_' + tag) if tag else ''}.json"
        fpath = self.output_dir / fname
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Saved raw JMA data → %s", fpath)
        return fpath

    def get_latest_for_prefecture(self, prefecture: str) -> Optional[dict]:
        """Convenience: scrape and return the latest forecast for a single prefecture."""
        config = PREFECTURE_CONFIGS.get(prefecture)
        if not config:
            logger.warning("Unknown prefecture: %s", prefecture)
            return None
        return self.scrape_prefecture(prefecture, config)

    def get_status(self) -> dict:
        """Return scraper service status dict for the /api/scraper/status endpoint."""
        return {
            "service": "JMAScraperService",
            "available": True,
            "configured_prefectures": list(self.prefectures.keys()),
            "prefecture_count": len(self.prefectures),
            "scrape_count": self._scrape_count,
            "output_dir": str(self.output_dir.absolute()),
            "timestamp": datetime.now().isoformat(),
        }

    def scrape_and_store(self, db_session=None, chroma_collection=None, prefecture_names: Optional[list] = None) -> dict:
        """Full pipeline: scrape → optionally store to DB / ChromaDB.

        If ``db_session`` is not provided, this will use ``backend.models.db.session``
        to persist one JMAScraperLog row per prefecture. If ``chroma_collection`` is
        not provided, a dedicated persistent Chroma collection will be created at
        ``data/jma_chroma`` (or ``JMA_CHROMA_PATH`` env var).

        ``prefecture_names`` can be used to limit scraping to a subset of
        configured prefectures; when ``None``, all configured prefectures are
        scraped.
        """
        start = time.time()
        results = self.scrape_prefectures(prefecture_names=prefecture_names)
        fpath = self.save_to_json(results)

        # --- Store to DB ---
        stored_db = 0
        if results:
            try:
                # Lazy import to avoid circular dependencies at module import time
                from backend.models import db, JMAScraperLog

                session = db_session or db.session

                for rec in results:
                    try:
                        scraped_at_str = rec.get("scraped_at")
                        scraped_at_dt = (
                            datetime.fromisoformat(scraped_at_str)
                            if scraped_at_str
                            else datetime.now()
                        )
                    except Exception:
                        scraped_at_dt = datetime.now()

                    log_row = JMAScraperLog(
                        prefecture=rec.get("prefecture", ""),
                        area_code=rec.get("area_code"),
                        temp_code=rec.get("temp_code"),
                        scraped_at=scraped_at_dt,
                        report_datetime=rec.get("report_datetime"),
                        forecast_json=json.dumps(rec, ensure_ascii=False),
                    )
                    session.add(log_row)
                    stored_db += 1

                try:
                    session.commit()
                except Exception as commit_exc:
                    logger.warning("DB commit failed: %s", commit_exc)
                    session.rollback()
                    stored_db = 0

                if stored_db:
                    logger.info("Stored %d JMA prefecture records to DB", stored_db)

            except Exception as e:
                logger.warning("DB store failed: %s", e)

        # --- Ingest into ChromaDB ---
        stored_chroma = 0
        # If no collection is supplied, try to create a dedicated persistent
        # Chroma collection for JMA forecasts under data/jma_chroma.
        if results:
            if chroma_collection is None:
                try:
                    import chromadb

                    chroma_path = os.getenv("JMA_CHROMA_PATH", "data/jma_chroma")
                    os.makedirs(chroma_path, exist_ok=True)

                    try:
                        from chromadb import PersistentClient

                        client = PersistentClient(path=chroma_path)
                    except Exception:
                        # Fallback to legacy client API if PersistentClient is unavailable
                        from chromadb.config import Settings

                        client = chromadb.Client(
                            Settings(
                                chroma_db_impl="duckdb+parquet",
                                persist_directory=chroma_path,
                            )
                        )

                    chroma_collection = client.get_or_create_collection("jma_forecasts")
                    logger.info(
                        "Using ChromaDB collection 'jma_forecasts' at %s", chroma_path
                    )
                except Exception as init_err:
                    logger.warning(
                        "ChromaDB client init failed; skipping ingest: %s", init_err
                    )
                    chroma_collection = None

            if chroma_collection is not None:
                try:
                    for rec in results:
                        doc_text = _build_rag_document(rec)
                        chroma_collection.add(
                            documents=[doc_text],
                            metadatas=[
                                {
                                    "prefecture": rec["prefecture"],
                                    "scraped_at": rec["scraped_at"],
                                }
                            ],
                            ids=[f"jma_{rec['prefecture']}_{rec['scraped_at']}"],
                        )
                        stored_chroma += 1
                    logger.info("Ingested %d docs into ChromaDB", stored_chroma)
                except Exception as e:
                    logger.warning("ChromaDB ingest failed: %s", e)

        elapsed = round(time.time() - start, 2)
        return {
            "success": True,
            "prefectures_scraped": len(results),
            "json_file": str(fpath),
            "stored_db": stored_db,
            "stored_chroma": stored_chroma,
            "elapsed_seconds": elapsed,
            "timestamp": datetime.now().isoformat(),
        }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _safe_float(val) -> Optional[float]:
    """Convert a value to float, returning None if empty or invalid."""
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _build_rag_document(rec: dict) -> str:
    """Build a human-readable text representation of a JMA scrape record
    suitable for embedding into ChromaDB as a RAG document.

    The text describes weather-to-load patterns that the LLM can retrieve.
    """
    lines = [
        f"Prefecture: {rec['prefecture']}",
        f"Scraped at: {rec['scraped_at']}",
        f"Published by: {rec.get('publishing_office', 'JMA')}",
        "",
        "Electricity load forecast inputs (weather features):",
    ]
    for f in rec.get("forecasts", []):
        date_short = str(f["date"])[:10]
        t_min = f"min {f['temp_min']}°C" if f["temp_min"] is not None else "min ?°C"
        t_max = f"max {f['temp_max']}°C" if f["temp_max"] is not None else "max ?°C"
        precip = (
            f"{f['precipitation_prob']}% chance of rain"
            if f["precipitation_prob"] is not None
            else ""
        )
        weather = f["weather_interpretation"] or f["weather_description"]
        lines.append(
            f"  {date_short}: {weather} | {t_min}, {t_max} | {precip}".strip(" |")
        )
    return "\n".join(lines)
# Singleton for import by routes
# ---------------------------------------------------------------------------
_jma_scraper_instance: Optional[JMAScraperService] = None


def get_jma_scraper() -> JMAScraperService:
    """Lazy singleton accessor."""
    global _jma_scraper_instance
    if _jma_scraper_instance is None:
        _jma_scraper_instance = JMAScraperService()
    return _jma_scraper_instance
