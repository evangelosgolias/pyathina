"""Application logging and last-resort exception reporting.

The GUI writes a rotating log file so that errors shown to the user as short
message boxes keep their full traceback for later diagnosis.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import re
import sys
import threading
import time
import traceback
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


def without_places(text: str) -> str:
    """``text`` without the folders and files it names: they can tell of a
    sample or a proposal. A name in quotes goes; without them it can hold
    blanks, so all of the line up to its end does."""
    from pyathina.file_formats import suffixes

    endings = "|".join(re.escape(one[1:]) for one in sorted({*suffixes(), ".csv", ".json", ".pdf", ".py", ".svg", ".txt"}))
    ending = rf"\.(?:{endings})\b"
    text = re.sub(rf"(['\"])(?=[^'\"\n]*(?:[\\/]|{ending}))[^'\"\n]*\1", "'…'", text, flags=re.IGNORECASE)
    return re.sub(
        rf"^(?=.*(?:[\\/][^\s\\/]+[\\/]|\w{ending})).*(?:[\\/]|{ending})\S*", "…", text,
        flags=re.IGNORECASE | re.MULTILINE,
    )


def _said(error) -> str:
    try:
        return str(error)[:2000]
    except Exception:  # noqa: BLE001 - an error that cannot say what it is
        return "(no text)"


class _LastError(logging.Handler):
    """Keeps the last error that was logged as a text for a report: where in
    the code it came up, and what it said."""

    MOST_PLACES = 8

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.told = ""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.told = self._told(record)
        except Exception:  # noqa: BLE001 - logging goes on
            self.handleError(record)

    def _told(self, record: logging.LogRecord) -> str:
        # (The message as it is in the code, without the names put into it.)
        lines = [f"{time.strftime('%H:%M', time.localtime(record.created))} {record.msg}"]
        if record.exc_info and record.exc_info[0] is not None:
            kind, value, trace = record.exc_info
            ours = (str(Path(__file__).parents[1]), sys.prefix, sys.base_prefix)
            for place in traceback.extract_tb(trace)[-self.MOST_PLACES:]:
                known = place.filename.startswith(ours)
                name = f"{Path(place.filename).name}, line {place.lineno}, in {place.name}" if known else "other code"
                lines.append(f"  {name}")
            said = _said(value)
            for name in (getattr(value, "filename", None), getattr(value, "filename2", None)):
                if isinstance(name, str) and name:
                    said = said.replace(repr(name), "'…'")
            lines.append(f"{kind.__name__}: {without_places(said)[:500]}")
        return "\n".join(lines)


_last_error = _LastError()


def last_error() -> str:
    """The last error since athina started, for a report; "" for none."""
    return _last_error.told


def _show_error_dialog(exc_type, exc_value) -> None:
    try:
        from PyQt6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        return
    app = QApplication.instance()
    if app is None or threading.current_thread() is not threading.main_thread():
        return
    what = f"{exc_type.__name__}: {_said(exc_value)}"
    try:
        from pyathina.problem_report import tell_of_error
    except Exception:  # what failed may be athina's own modules
        path = log_file_path()
        details = f"\n\nThe full traceback was written to:\n{path}" if path else ""
        QMessageBox.critical(None, "Unexpected error", what + details)
        return
    tell_of_error(what)


def install_exception_hooks(*, show_dialog: bool = True) -> None:
    """Log uncaught exceptions instead of letting PyQt abort the process."""
    previous = sys.excepthook
    reporting = threading.local()
    logger.addHandler(_last_error)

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
