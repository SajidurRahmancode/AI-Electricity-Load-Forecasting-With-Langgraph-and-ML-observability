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
    apply_migrations()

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
