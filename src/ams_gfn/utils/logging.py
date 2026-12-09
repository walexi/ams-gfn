"""Logging configuration for the AMS-GFN project."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from lightning.pytorch.utilities import rank_zero_only

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARKER = "_ams_gfn_handler"


def get_logger(name: str) -> logging.Logger:
    """Return a logger for a project module.

    Args:
        name: Usually ``__name__`` from the calling module.

    Returns:
        A logger configured through :func:`configure_logging` when the
        application entry point initializes logging.
    """
    return logging.getLogger(name)


def configure_logging(
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> None:
    """Configure console logging and optionally rotating file logging.

    This function should be called once by an application entry point, such
    as a training script or CLI. Library modules should call
    :func:`get_logger` instead of configuring handlers themselves.

    Args:
        level: Minimum log level emitted by the project logger hierarchy.
        log_file: Optional path for a rotating log file. The parent directory
            is created when necessary.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    formatter = logging.Formatter(
        fmt=DEFAULT_LOG_FORMAT,
        datefmt=DEFAULT_DATE_FORMAT,
    )

    if not _has_project_handler(root_logger, logging.StreamHandler):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        setattr(console_handler, _HANDLER_MARKER, True)
        root_logger.addHandler(console_handler)

    if log_file is not None and not _has_project_handler(
        root_logger, RotatingFileHandler
    ):
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=10 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARKER, True)
        root_logger.addHandler(file_handler)


def _has_project_handler(
    logger: logging.Logger,
    handler_type: type[logging.Handler],
) -> bool:
    """Return whether a project-managed handler of a type is installed."""
    return any(
        isinstance(handler, handler_type) and getattr(handler, _HANDLER_MARKER, False)
        for handler in logger.handlers
    )


@rank_zero_only
def rank_zero_info(logger, *args, **kwargs):
    """Log an informational message on rank zero."""
    logger.info(*args, **kwargs)


@rank_zero_only
def rank_zero_debug(logger, *args, **kwargs):
    """Log a debug message on rank zero."""
    logger.debug(*args, **kwargs)


@rank_zero_only
def rank_zero_warning(logger, *args, **kwargs):
    """Log a warning message on rank zero."""
    logger.warning(*args, **kwargs)


@rank_zero_only
def rank_zero_error(logger, *args, **kwargs):
    """Log an error message on rank zero."""
    logger.error(*args, **kwargs)


@rank_zero_only
def rank_zero_exception(logger, *args, **kwargs):
    """Log an exception with traceback on rank zero."""
    logger.exception(*args, **kwargs)
