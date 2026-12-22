"""Application logging and last-resort exception reporting.

The GUI writes a rotating log file so that errors shown to the user as short
message boxes keep their full traceback for later diagnosis.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

LOG_FILE_NAME = "pyathina.log"
LOG_DIR_ENV = "PYATHINA_LOG_DIR"
_HANDLER_NAME = "pyathina-file"

logger = logging.getLogger("pyathina")


def default_log_directory() -> Path:
    """Return the per-user log directory for this platform."""
    override = os.environ.get(LOG_DIR_ENV)
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Logs" / "pyathina"
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else home / "AppData" / "Local"
        return root / "pyathina" / "logs"
    state = os.environ.get("XDG_STATE_HOME")
    root = Path(state) if state else home / ".local" / "state"
    return root / "pyathina"


def log_file_path() -> Path | None:
    """Return the active log file, if file logging is configured."""
    for handler in logging.getLogger().handlers:
        if getattr(handler, "name", None) == _HANDLER_NAME:
            return Path(handler.baseFilename)
    return None


def configure_logging(
    directory: str | Path | None = None,
    *,
    level: int = logging.INFO,
) -> Path | None:
    """Attach a rotating file handler to the root logger (idempotent).

    Returns the log file path, or ``None`` when the directory is not
    writable; athina must still start in that case.
    """
    existing = log_file_path()
    if existing is not None:
        return existing
    target = Path(directory) if directory is not None else default_log_directory()
    try:
        target.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            target / LOG_FILE_NAME,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError:
        return None
    handler.name = _HANDLER_NAME
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"
        )
    )
    root = logging.getLogger()
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    from pyathina import __version__

    logger.info("athina %s started (Python %s)", __version__, sys.version.split()[0])
    return Path(handler.baseFilename)


def _show_error_dialog(exc_type, exc_value) -> None:
    try:
        from PyQt6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        return
    try:
        from pyathina.ui_features import keys_wait
    except Exception:  # what failed may be athina's own modules
        keys_wait = nullcontext
    app = QApplication.instance()
    if app is None or threading.current_thread() is not threading.main_thread():
        return
    path = log_file_path()
    details = f"\n\nThe full traceback was written to:\n{path}" if path else ""
    with keys_wait():  # it comes at any moment, also at the end of background work
        QMessageBox.critical(
            None,
            "Unexpected error",
            f"{exc_type.__name__}: {exc_value}{details}",
        )


def install_exception_hooks(*, show_dialog: bool = True) -> None:
    """Log uncaught exceptions instead of letting PyQt abort the process."""
    previous = sys.excepthook
    reporting = threading.local()

    def handle(exc_type, exc_value, exc_traceback) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc_value, exc_traceback)
            return
        logger.critical(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        previous(exc_type, exc_value, exc_traceback)
        if show_dialog and not getattr(reporting, "active", False):
            reporting.active = True
            try:
                _show_error_dialog(exc_type, exc_value)
            finally:
                reporting.active = False

    def handle_thread(args: threading.ExceptHookArgs) -> None:
        logger.critical(
            "Uncaught exception in thread %s",
            getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = handle
    threading.excepthook = handle_thread
