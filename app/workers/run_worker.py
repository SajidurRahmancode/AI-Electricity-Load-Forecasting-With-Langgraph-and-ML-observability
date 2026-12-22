import logging
import time
from dotenv import load_dotenv

load_dotenv()
from app.backend.infrastructure.logging_config import configure_logging
configure_logging()

from app.backend.core.database import setup_database, apply_migrations
from app.backend.infrastructure.schedulers import (
    start_jma_scheduler,
    start_retrain_scheduler,
    start_actual_load_scheduler
)

logger = logging.getLogger(__name__)

def main():
    logger.info("Starting MLOps Worker Service")
    setup_database()

    # The drift windows live in a per-process singleton, and this is the
    # process that evaluates the retrain policy, so it has to hydrate its own
    # state; hydrating in the API process does not help here.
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
    except Exception as exc:
        logger.warning("Observability hydration failed: %s", type(exc).__name__)

    logger.info("Starting Background Schedulers...")
    start_jma_scheduler()
    start_retrain_scheduler()
    start_actual_load_scheduler()

    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        logger.info("Worker Service shut down.")

if __name__ == "__main__":
    main()
