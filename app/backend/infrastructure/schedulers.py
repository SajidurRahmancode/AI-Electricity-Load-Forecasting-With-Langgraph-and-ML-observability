"""APScheduler background jobs for JMA scraping, drift-retrain, and actual-load ingestion."""

import os
import atexit
import logging

from app.backend.helpers.utils import is_truthy_env as _is_truthy_env

logger = logging.getLogger(__name__)

# (Flask app context initialization removed)


def _create_interval_scheduler(job_func, interval_minutes, job_id, label):
    """Create and start an APScheduler BackgroundScheduler with standard config."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from datetime import datetime
        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            job_func,
            trigger="interval",
            minutes=interval_minutes,
            id=job_id,
            replace_existing=True,
            max_instances=1,
            next_run_time=datetime.now()
        )
        scheduler.start()
        atexit.register(lambda: scheduler.shutdown(wait=False))
        logger.info("✅ %s started — interval: every %d minutes", label, interval_minutes)
        return scheduler
    except ImportError:
        logger.warning(
            "⚠️ APScheduler not installed — %s disabled. Install with: pip install apscheduler",
            label,
        )
        return None
    except Exception as exc:
        logger.warning("⚠️ Failed to start %s: %s", label, exc)
        return None


# ---------------------------------------------------------------------------
# JMA scraper
# ---------------------------------------------------------------------------

def _run_jma_scrape_job():
    """APScheduler job: run a full JMA scrape."""
    try:
        from app.backend.services.jma_scraper_service import get_jma_scraper
        scraper = get_jma_scraper()
        from app.backend.models import SessionLocal
        with SessionLocal() as db_session:
            result = scraper.scrape_and_store(db_session=db_session)
            db_session.commit()
        logger.info(
            "⏰ Scheduled JMA scrape done: %d prefectures in %.1fs",
            result.get("prefectures_scraped", 0),
            result.get("elapsed_seconds", 0)
        )
    except Exception as exc:
        logger.warning("⚠️ Scheduled JMA scrape failed: %s", exc)


def start_jma_scheduler():
    """Start APScheduler for periodic JMA weather scraping."""
    interval = int(os.getenv("JMA_SCRAPER_INTERVAL_MINUTES", "30"))
    return _create_interval_scheduler(_run_jma_scrape_job, interval, "jma_scraper", "JMA scraper scheduler")


# ---------------------------------------------------------------------------
# Drift-retrain policy
# ---------------------------------------------------------------------------

def _run_drift_retrain_check_job():
    """APScheduler job: evaluate drift and trigger retraining when policy is breached."""
    try:
        from app.backend.infrastructure.ml_observability import observability
        decision = observability.evaluate_retrain_need(region="all")

        try:
            from app.backend.services.websocket_service import manager
            manager.broadcast_sync({
                "type": "DRIFT_UPDATE",
                "payload": decision
            })
        except Exception as e:
            logger.warning(f"Failed to broadcast drift update: {e}")

        if not decision.get("trigger_retrain"):
            logger.info("📉 Drift retrain check: no trigger")
            return

        try:
            from ml.training.build_real_training_data import build_real_training_csv
            etl_result = build_real_training_csv(region="tokyo")
            if etl_result.get("success"):
                logger.info(
                    "📊 Pre-retrain ETL: rebuilt CSV with %d rows, JMA coverage %.1f%%",
                    etl_result.get("row_count", 0),
                    etl_result.get("jma_coverage_pct", 0),
                )
            else:
                logger.info("📊 Pre-retrain ETL skipped: %s (will use existing CSV)", etl_result.get("reason", "unknown"))
        except (ImportError, AttributeError, NameError) as etl_exc:
            logger.error(
                "Pre-retrain ETL is misconfigured and cannot run: %s",
                etl_exc, exc_info=True,
            )
        except Exception as etl_exc:
            logger.warning("⚠️ Pre-retrain ETL failed (non-fatal, using existing CSV): %s", etl_exc)

        from ml.training.train_electricity_model import run_retrain_from_policy

        # Left unset so run_retrain_from_policy falls back to its
        # repo-root-anchored DEFAULT_CSV rather than a CWD-relative path.
        csv_path = os.getenv("RETRAIN_CSV_PATH") or None
        real_data_path = os.getenv("RETRAIN_REAL_DATA_PATH", "shared/data/real_training_data.csv") or None
        # Serving loads the LightGBM artifact; GradientBoosting was superseded.
        model_type = os.getenv("RETRAIN_MODEL_TYPE", "LightGBM")
        forward_features = _is_truthy_env("RETRAIN_FORWARD_FEATURES", "true")

        for region_key in decision.get("regions_triggered", []):
            region_name = region_key.title()
            try:
                artifact = run_retrain_from_policy(
                    region=region_name,
                    real_data_path=real_data_path,
                    csv_path=csv_path,
                    model_type=model_type,
                    forward_features_only=forward_features,
                )
                observability.register_retrain_result(
                    region=region_key,
                    success=True,
                    details={
                        "model_type": artifact.get("model_type"),
                        "trained_at": artifact.get("trained_at"),
                        "test_metrics": artifact.get("test_metrics"),
                    },
                )
                logger.info("✅ Drift-triggered retrain succeeded for region=%s", region_key)
            except Exception as retrain_exc:
                observability.register_retrain_result(
                    region=region_key,
                    success=False,
                    details={"error": str(retrain_exc)},
                )
                logger.error(
                    "❌ Drift-triggered retrain failed for region=%s: %s",
                    region_key,
                    retrain_exc,
                )
    except (ImportError, AttributeError, NameError) as exc:
        # Wiring errors (a missing module or symbol) are bugs, not transient
        # failures. Downgrading them to a warning is how a missing retrain
        # entry point stayed invisible while retraining never ran.
        logger.error(
            "Drift retrain job is misconfigured and cannot run: %s",
            exc, exc_info=True,
        )
    except Exception as exc:
        logger.warning("⚠️ Drift retrain job failed: %s", exc)


def start_retrain_scheduler():
    """Start APScheduler for periodic drift checks and optional policy retraining."""
    interval = int(os.getenv("RETRAIN_CHECK_INTERVAL_MINUTES", "60"))
    return _create_interval_scheduler(_run_drift_retrain_check_job, interval, "drift_retrain_policy", "Drift retrain scheduler")


# ---------------------------------------------------------------------------
# TEPCO actual-load ingestion
# ---------------------------------------------------------------------------

def _persist_actual_load_records(records, region, source):
    """Save every TEPCO hourly record to ActualLoadRecord for training data."""
    from app.backend.models import SessionLocal
    from app.backend.models.actual_load import ActualLoadRecord
    from datetime import date as date_type

    saved = 0
    with SessionLocal() as db:
        for rec in records:
            rec_date = rec.get("date")
            hour = rec.get("hour")
            actual_mw = rec.get("actual_load_mw")
            if rec_date is None or hour is None or actual_mw is None:
                continue
            if isinstance(rec_date, str):
                rec_date = date_type.fromisoformat(rec_date)
            try:
                existing = db.query(ActualLoadRecord).filter_by(
                    region=region, record_date=rec_date, hour=int(hour),
                ).first()
                if existing:
                    continue
                db.add(ActualLoadRecord(
                    region=region,
                    record_date=rec_date,
                    hour=int(hour),
                    actual_load_mw=float(actual_mw),
                    source=source,
                ))
                db.commit()
                saved += 1
            except Exception:
                db.rollback()
    return saved


def _run_actual_load_ingestion_job():
    """APScheduler job: fetch yesterday's actual demand and ingest into feedback loop."""
    try:
        from app.backend.infrastructure.tepco_actual_load import fetch_tepco_actual_demand, ingest_actual_demand
        from app.backend.infrastructure.ml_observability import observability

        result = fetch_tepco_actual_demand()
        if not result.get("success"):
            logger.warning("⚠️ Actual load fetch failed: %s", result)
            return

        saved = _persist_actual_load_records(
            result["records"],
            region="tokyo",
            source=result.get("source", "unknown"),
        )
        logger.info("💾 Persisted %d new actual-load records to ActualLoadRecord", saved)

        ingestion = ingest_actual_demand(
            records=result["records"],
            region="tokyo",
            observability=observability,
        )
        logger.info(
            "⏰ Auto actual-load ingestion done: %d/%d matched, source=%s, date=%s",
            ingestion.get("matched_and_ingested", 0),
            ingestion.get("total_records", 0),
            result.get("source", "unknown"),
            result.get("date", "unknown"),
        )

        try:
            from ml.training.build_real_training_data import build_real_training_csv
            etl_result = build_real_training_csv(region="tokyo")
            if etl_result.get("success"):
                logger.info(
                    "📊 ETL rebuilt real training CSV: %d rows, JMA coverage %.1f%%",
                    etl_result.get("row_count", 0),
                    etl_result.get("jma_coverage_pct", 0),
                )
            else:
                logger.info("📊 ETL skipped: %s", etl_result.get("reason", "unknown"))
        except (ImportError, AttributeError, NameError) as etl_exc:
            logger.error(
                "ETL rebuild is misconfigured and cannot run: %s",
                etl_exc, exc_info=True,
            )
        except Exception as etl_exc:
            logger.warning("⚠️ ETL rebuild failed (non-fatal): %s", etl_exc)

    except (ImportError, AttributeError, NameError) as exc:
        logger.error(
            "Actual-load ingestion job is misconfigured and cannot run: %s",
            exc, exc_info=True,
        )
    except Exception as exc:
        logger.warning("⚠️ Scheduled actual-load ingestion failed: %s", exc)


def start_actual_load_scheduler():
    """Start APScheduler for periodic actual-load ingestion from TEPCO."""
    interval = int(os.getenv("ACTUAL_LOAD_INTERVAL_MINUTES", "360"))
    return _create_interval_scheduler(_run_actual_load_ingestion_job, interval, "actual_load_ingestion", "Actual-load ingestion scheduler")
