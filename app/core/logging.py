"""Application logger configuration."""

import logging

from app.core.config import Settings


def get_logger() -> logging.Logger:
    """Return the named application logger at the configured level."""
    settings = Settings()
    logger = logging.getLogger("nabd_ai")
    logger.setLevel(settings.log_level)
    return logger
