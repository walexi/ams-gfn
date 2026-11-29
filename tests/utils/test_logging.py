"""Tests for project logging configuration."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from ams_gfn.utils.logging import configure_logging, get_logger


@pytest.fixture
def clean_root_logger() -> Iterator[logging.Logger]:
    """Isolate root logger configuration and restore it after each test."""
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level
    root_logger.handlers.clear()
    try:
        yield root_logger
    finally:
        for handler in root_logger.handlers[:]:
            if getattr(handler, "_ams_gfn_handler", False):
                root_logger.removeHandler(handler)
                handler.close()
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)


def test_get_logger_returns_named_logger() -> None:
    """Return a logger with the requested name."""
    logger = get_logger("ams_gfn.tests.logging")

    assert isinstance(logger, logging.Logger)
    assert logger.name == "ams_gfn.tests.logging"


def test_configure_logging_adds_one_console_handler(
    clean_root_logger: logging.Logger,
) -> None:
    """Avoid adding duplicate console handlers on repeated configuration."""
    configure_logging()
    configure_logging()

    project_handlers = [
        handler
        for handler in clean_root_logger.handlers
        if getattr(handler, "_ams_gfn_handler", False)
    ]
    assert len(project_handlers) == 1
    assert isinstance(project_handlers[0], logging.StreamHandler)


def test_configure_logging_sets_root_level(
    clean_root_logger: logging.Logger,
) -> None:
    """Apply the requested logging level to the root logger."""
    configure_logging(level=logging.DEBUG)

    assert clean_root_logger.level == logging.DEBUG


def test_configure_logging_writes_to_file(
    clean_root_logger: logging.Logger,
    tmp_path: Path,
) -> None:
    """Create the requested log file and write messages to it."""
    log_path = tmp_path / "logs" / "ams_gfn.log"
    configure_logging(level=logging.INFO, log_file=log_path)

    get_logger("ams_gfn.tests.logging").info("sample log message")
    for handler in clean_root_logger.handlers:
        handler.flush()

    assert log_path.is_file()
    assert "sample log message" in log_path.read_text()
