"""Autosave: a periodic recovery copy of the open experiment.

While enabled (Preferences > Saving), pyAthina writes the experiment every
few minutes, only when it changed, to a *recovery file* in its own data
folder, never over the user's experiment and never into the project folder
(which may be synced, e.g. OneDrive). The write runs in a background thread
from an in-memory snapshot, so the interface does not freeze.

A normal Save, a deliberate discard (new/open/revert experiment) or a clean
quit deletes the recovery file. A file left behind therefore means pyAthina
did not close normally; at the next start it is offered for recovery.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QObject, QStandardPaths, QTimer, pyqtSignal

from pyAthina.project_io import save_experiment_hdf5
from pyAthina.settings import SETTINGS_FILE_ENV

LOGGER = logging.getLogger(__name__)

AUTOSAVE_DIR_ENV = "PYATHINA_AUTOSAVE_DIR"
DEFAULT_MINUTES = 10
MIN_MINUTES = 1
MAX_MINUTES = 240
# Do not snapshot more than this fraction of the free memory.
MEMORY_FRACTION = 0.5


def autosave_directory() -> Path:
    """Where recovery files live (created on demand).

    ``PYATHINA_AUTOSAVE_DIR`` overrides it; with isolated test settings it
    sits next to the temporary settings file, so tests never touch the
    user's real recovery files.
    """
    override = os.environ.get(AUTOSAVE_DIR_ENV)
    if override:
        return Path(override)
    settings_file = os.environ.get(SETTINGS_FILE_ENV)
    if settings_file:
        return Path(settings_file).parent / "autosave"
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.GenericDataLocation
    )
    return Path(base or Path.home()) / "pyAthina" / "autosave"


def _sidecar(h5_path: Path) -> Path:
    return h5_path.with_suffix(".json")


def _process_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True  # this session: its file is not left over
    if pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        # After a reboot the number may belong to an unrelated program.
        name = " ".join(psutil.Process(pid).cmdline()[:3]).casefold()
        return "python" in name or "pyathina" in name
    except Exception:
        return False


def find_recoverable() -> list[dict]:
    """Recovery files left by pyAthina sessions that did not close normally.

    Newest first. Files of another pyAthina that is still running are
    skipped. Each entry: ``path`` (recovery .h5), ``project_path`` (the
    experiment it belongs to, or None if never saved), ``name`` and
    ``saved_utc``.
    """
    directory = autosave_directory()
    if not directory.is_dir():
        return []
    entries = []
    for h5_path in directory.glob("*.h5"):
        info_path = _sidecar(h5_path)
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        if _process_alive(int(info.get("pid", 0) or 0)):
            continue
        project = info.get("project_path") or None
        entries.append(
            {
                "path": h5_path,
                "project_path": Path(project) if project else None,
                "name": str(info.get("name") or (Path(project).name if project else "Untitled experiment")),
                "saved_utc": str(info.get("saved_utc", "")),
                "mtime": h5_path.stat().st_mtime,
            }
        )
    entries.sort(key=lambda entry: entry["mtime"], reverse=True)
    return entries


def delete_recovery(h5_path: Path) -> None:
    for path in (Path(h5_path), _sidecar(Path(h5_path))):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not remove recovery file %s", path, exc_info=True)


class AutosaveManager(QObject):
    """Timer, change detection and background writing of the recovery file.

    The owner supplies callables, so this class stays independent of the
    main window:

    * ``prepare()`` — commit pending edits (notebooks, layout) into the
      experiment before a snapshot;
    * ``experiment()`` — the open :class:`Experiment`;
    * ``project_path()`` — its file, or None;
    * ``busy()`` — True while long processing runs (autosave waits);
    * ``state_key()`` — a cheap value that changes whenever the experiment
      does (dirty counter plus a light fingerprint).
    """

    saved = pyqtSignal(str)  # recovery path
    failed = pyqtSignal(str)  # message
    skipped = pyqtSignal(str)  # reason shown in the status bar

    def __init__(
        self,
        *,
        prepare: Callable[[], None],
        experiment: Callable[[], object],
        project_path: Callable[[], Path | None],
        busy: Callable[[], bool],
        state_key: Callable[[], object],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._prepare = prepare
        self._experiment = experiment
        self._project_path = project_path
        self._busy = busy
        self._state_key = state_key
        self._session = uuid.uuid4().hex[:12]
        self._last_saved_key: object = None
        self._thread: threading.Thread | None = None
        self.enabled = False
        self.minutes = DEFAULT_MINUTES
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.autosave_if_changed)
        # Results from the worker thread arrive here on the GUI thread.
        self._done.connect(self._finished)

    _done = pyqtSignal(object, object)  # (path or None, error text or None)

    # ------------------------------------------------------------ settings
    def configure(self, enabled: bool, minutes: int) -> None:
        self.enabled = bool(enabled)
        self.minutes = max(MIN_MINUTES, min(MAX_MINUTES, int(minutes)))
        if self.enabled:
            self._timer.start(self.minutes * 60_000)
        else:
            self._timer.stop()

    def recovery_path(self) -> Path:
        return autosave_directory() / f"{self._session}.h5"

    def is_writing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------- saving
    def autosave_if_changed(self) -> bool:
        """Start a background autosave if anything changed. True if started."""
        if not self.enabled or self.is_writing():
            return False
        if self._busy():
            self.skipped.emit("Autosave postponed: processing is running.")
            return False
        experiment = self._experiment()
        if experiment is None or len(experiment) == 0 and not experiment.notebooks():
            return False
        self._prepare()
        key = self._state_key()
        if key == self._last_saved_key:
            return False
        if not self._enough_memory(experiment):
            self.skipped.emit(
                "Autosave skipped: not enough free memory to copy the experiment."
            )
            return False
        snapshot = experiment.snapshot()
        path = self.recovery_path()
        info = {
            "pid": os.getpid(),
            "project_path": str(self._project_path() or "") or None,
            "name": (self._project_path().name if self._project_path() else "Untitled experiment"),
            "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._last_saved_key = key
        self._thread = threading.Thread(
            target=self._write,
            args=(snapshot, path, info),
            name="pyathina-autosave",
            daemon=True,
        )
        self._thread.start()
        return True

    def _write(self, snapshot, path: Path, info: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Info first: whenever a recovery .h5 exists, so does the note of
            # which experiment it belongs to. Both are replaced atomically.
            tmp = _sidecar(path).with_suffix(".json.tmp")
            tmp.write_text(json.dumps(info), encoding="utf-8")
            os.replace(tmp, _sidecar(path))
            save_experiment_hdf5(snapshot, path)
            self._done.emit(str(path), None)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            LOGGER.exception("Autosave failed")
            self._done.emit(None, str(exc))

    def _finished(self, path, error) -> None:
        if error:
            self._last_saved_key = None  # try again next time
            self.failed.emit(f"Autosave failed: {error}")
        else:
            self.saved.emit(str(path))

    @staticmethod
    def _enough_memory(experiment) -> bool:
        try:
            import psutil

            available = psutil.virtual_memory().available
        except Exception:
            return True
        size = 0
        for item in experiment.items():
            if item.stack is not None:
                size += item.stack.data.nbytes
            if item.profile is not None:
                size += item.profile.values.nbytes
        return size <= available * MEMORY_FRACTION

    def wait(self, timeout: float = 120.0) -> None:
        """Wait for a running background write (before quitting)."""
        if self._thread is not None:
            self._thread.join(timeout)

    # ---------------------------------------------------------- discarding
    def discard(self) -> None:
        """Delete this session's recovery file (after Save, or when the
        experiment is closed or replaced on purpose)."""
        self.wait()
        self._last_saved_key = None
        delete_recovery(self.recovery_path())

    def adopt(self, h5_path: Path) -> None:
        """Take over a recovered file, so it is cleaned up like our own."""
        target = self.recovery_path()
        if Path(h5_path) == target:
            return
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(h5_path, target)
            if _sidecar(Path(h5_path)).exists():
                os.replace(_sidecar(Path(h5_path)), _sidecar(target))
        except OSError:
            LOGGER.warning("Could not adopt recovery file %s", h5_path, exc_info=True)

    def shutdown(self) -> None:
        self._timer.stop()
        self.discard()
