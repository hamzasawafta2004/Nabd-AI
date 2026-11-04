import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import get_logger


@pytest.fixture
def restore_logger_level():
    logger = logging.getLogger("nabd_ai")
    original_level = logger.level
    yield logger
    logger.setLevel(original_level)


def test_get_logger_uses_application_name_and_default_level(
    monkeypatch,
    restore_logger_level,
) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    logger = get_logger()

    assert logger.name == "nabd_ai"
    assert logger.level == logging.INFO


def test_get_logger_uses_valid_log_level_override(
    monkeypatch,
    restore_logger_level,
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    logger = get_logger()

    assert logger.level == logging.DEBUG


def test_settings_reject_invalid_log_level(monkeypatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "TRACE")

    with pytest.raises(ValidationError):
        Settings()
