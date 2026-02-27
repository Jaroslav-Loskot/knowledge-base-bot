"""Centralized logging configuration.

Call ``setup_logging()`` once at the top of each entry point to configure
both console and file-based logging.  File logs use daily rotation with
configurable retention.

Usage::

    from utils.logging_config import setup_logging
    setup_logging()
"""

from __future__ import annotations

import logging
import os
from logging.handlers import TimedRotatingFileHandler

from .settings import get_settings

# Console format: human-readable, matches the existing style used by entry points.
_CONSOLE_FORMAT = "%(asctime)s %(name)-25s %(levelname)-7s %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"

# File format: full timestamps with module and line number for debugging.
_FILE_FORMAT = (
    "%(asctime)s %(levelname)-7s %(name)s [%(module)s:%(lineno)d] %(message)s"
)
_FILE_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging() -> None:
    """Configure the root logger with console and file handlers.

    Reads configuration from environment variables via
    :class:`utils.settings.Settings`:

    - ``LOG_LEVEL`` — root log level (default ``"INFO"``)
    - ``LOG_DIR`` — directory for log files (default ``"logs"``)
    - ``LOG_RETENTION_DAYS`` — daily files to keep (default ``7``)

    Safe to call multiple times; subsequent calls are no-ops.
    """
    root = logging.getLogger()

    # Guard against duplicate setup (e.g. if two entry paths converge).
    if getattr(root, "_kb_logging_configured", False):
        return
    root._kb_logging_configured = True  # type: ignore[attr-defined]

    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root.setLevel(level)

    # --- Console handler ---------------------------------------------------
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(
        logging.Formatter(_CONSOLE_FORMAT, datefmt=_CONSOLE_DATEFMT)
    )
    root.addHandler(console)

    # --- File handler (daily rotation) -------------------------------------
    log_dir = settings.log_dir
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError as exc:
        root.warning(
            "Cannot create log directory '%s': %s — file logging disabled",
            log_dir,
            exc,
        )
        return

    log_path = os.path.join(log_dir, "kb.log")
    file_handler = TimedRotatingFileHandler(
        filename=log_path,
        when="midnight",
        interval=1,
        backupCount=settings.log_retention_days,
        encoding="utf-8",
        utc=True,
    )
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setLevel(level)
    file_handler.setFormatter(
        logging.Formatter(_FILE_FORMAT, datefmt=_FILE_DATEFMT)
    )
    root.addHandler(file_handler)
