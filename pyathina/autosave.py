"""Autosave: a periodic recovery copy of the open experiment.

While enabled (Preferences > Saving), athina writes the experiment every
few minutes, only when it changed, to a *recovery file* in its own data
folder, never over the user's experiment and never into the project folder
(which may be synced, e.g. OneDrive). The write runs in a background thread
from an in-memory snapshot, so the interface does not freeze.

A normal Save, a deliberate discard (new/open/revert experiment) or a clean
quit deletes the recovery file and cancels a write still running. A file
left behind therefore means athina did not close normally; at the next
start it is offered for recovery.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QObject, QStandardPaths, QSysInfo, QTimer, pyqtSignal

from pyathina.experiment import dataset_nbytes
from pyathina.experiment_versions import FileVersion, is_another_version
from pyathina.file_checks import is_folder
from pyathina.project_io import save_experiment_hdf5
from pyathina.settings import SETTINGS_FILE_ENV

LOGGER = logging.getLogger(__name__)

AUTOSAVE_DIR_ENV = "PYATHINA_AUTOSAVE_DIR"
DEFAULT_MINUTES = 10
MIN_MINUTES = 1
MAX_MINUTES = 240
# Do not snapshot more than this fraction of the free memory.
MEMORY_FRACTION = 0.5
# Keep this much disk space free beyond the recovery copy itself.
DISK_MARGIN_BYTES = 200_000_000
# A write in progress keeps touching its file; one untouched for this long
# was cut off (athina quit or crashed meanwhile) and is removed.
STALE_PARTIAL_SECONDS = 3600
# Quitting cancels a running write; wait at most this long for it to stop.
SHUTDOWN_WAIT_SECONDS = 10.0
PARTIAL_SUFFIX = ".partial"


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
    return Path(base or Path.home()) / "pyathina" / "autosave"


def _sidecar(h5_path: Path) -> Path:
    return h5_path.with_suffix(".json")


def _machine() -> str:
    """This computer, by the system's own number for it: its name changes
    with the network on a Mac."""
    number = bytes(QSysInfo.machineUniqueId()) or platform.node().encode()
    return hashlib.sha256(number).hexdigest()[:16]


def _process_started(pid: int | None = None) -> float | None:
    """Start time of a process (None: this one), or None if unknown."""
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def _process_alive(pid: int, started: float | None = None) -> bool:
    """Whether the athina that wrote a recovery file is still running.

    The start time saved with the pid tells the original process from a
    later one that got the same pid (after a crash or a reboot).
    """
    if pid <= 0:
        return False
    if started is not None:
        current = _process_started(None if pid == os.getpid() else pid)
        return current is not None and abs(current - float(started)) < 1.0
    # Files written before start times were recorded.
    if pid == os.getpid():
        return True  # this session: its file is not left over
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
    """Recovery files left by athina sessions that did not close normally.

    Newest first. Files of another athina that is still running are
    skipped. Each entry: ``path`` (recovery .h5), ``project_path`` (the
    experiment it belongs to, or None if never saved), ``project_seen`` (the
    version of it that session last saw), ``name``, ``saved_utc``, ``newer``
    (when the experiment itself was saved after that, else None) and
    ``computer`` (another one that made the copy, of two with one home
    folder: whether athina still runs there is not known).
    """
    directory = autosave_directory()
    if not is_folder(directory):
        return []
    entries = []
    for h5_path in directory.glob("*.h5"):
        info_path = _sidecar(h5_path)
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        started = info.get("process_started")
        elsewhere = info.get("machine", _machine()) != _machine()
        if not elsewhere and _process_alive(
            int(info.get("pid", 0) or 0),
            float(started) if isinstance(started, (int, float)) else None,
        ):
            continue
        try:
            mtime = h5_path.stat().st_mtime
        except OSError:
            continue  # removed meanwhile (another athina discarded it)
        project = info.get("project_path") or None
        newer = None
        try:
            made = datetime.fromisoformat(str(info.get("saved_utc"))).timestamp()
            saved = Path(project).stat().st_mtime if project else made
            seen = FileVersion.from_note(info.get("project_seen"))
            # (The note has whole seconds. The version that session saw is not
            # newer, whatever date the clock of a server gave it.)
            if saved > made + 1.0 and (seen is None or is_another_version(project, seen)):
                newer = datetime.fromtimestamp(saved)
        except (OSError, ValueError):
            pass  # no such file (now), or no date
        entries.append(
            {
                "path": h5_path,
                "project_path": Path(project) if project else None,
                "project_seen": info.get("project_seen"),
                "name": str(info.get("name") or (Path(project).name if project else "Untitled experiment")),
                "saved_utc": str(info.get("saved_utc", "")),
                "newer": newer,
                "computer": str(info.get("computer") or "?") if elsewhere else "",
                "mtime": mtime,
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


def remove_stale_partial_files(directory: Path | None = None) -> list[Path]:
    """Remove unfinished recovery files of writes that were cut off.

    A write interrupted by quitting or a crash leaves ``*.partial`` files
    and the hidden ``*.tmp`` of the HDF5 writer. A write in progress keeps
    updating its file, so only files untouched for an hour are removed.
    """
    directory = Path(directory) if directory is not None else autosave_directory()
    if not is_folder(directory):
        return []
    removed = []
    cutoff = time.time() - STALE_PARTIAL_SECONDS
    for pattern in (f"*{PARTIAL_SUFFIX}", "*.tmp"):
        for path in directory.glob(pattern):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed.append(path)
            except OSError:
                LOGGER.warning("Could not remove %s", path, exc_info=True)
    return removed


class AutosaveManager(QObject):
    """Timer, change detection and background writing of the recovery file.

    The owner supplies callables, so this class stays independent of the
    main window:

    * ``prepare()`` — commit pending edits (notebooks, layout) into the
      experiment before a snapshot;
    * ``experiment()`` — the open :class:`Experiment`;
    * ``project_path()`` — its file, or None;
    * ``project_seen()`` — the version of that file last read or saved
      (experiment_versions), or None;
    * ``busy()`` — True while long processing runs (autosave waits);
    * ``nothing_to_save()`` — True for a new experiment nothing was done in
      (the test of the question when athina closes);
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
        project_seen: Callable[[], dict | None] = lambda: None,
        nothing_to_save: Callable[[], bool] = lambda: False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._prepare = prepare
        self._experiment = experiment
        self._project_path = project_path
        self._project_seen = project_seen
        self._nothing_to_save = nothing_to_save
        self._busy = busy
        self._state_key = state_key
        self._session = uuid.uuid4().hex[:12]
        self._started = _process_started()
        self._last_saved_key: object = None
        self._thread: threading.Thread | None = None
        # discard() bumps the epoch and cancels the running write; a write
        # from an older epoch is dropped instead of being put in place.
        self._lock = threading.Lock()
        self._epoch = 0
        self._cancel = threading.Event()
        self.enabled = False
        self.minutes = DEFAULT_MINUTES
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.autosave_if_changed)
        # Results from the worker thread arrive here on the GUI thread.
        self._done.connect(self._finished)
        try:
            remove_stale_partial_files()
        except OSError:
            LOGGER.warning("Could not clean the autosave folder", exc_info=True)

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
        if experiment is None:
            return False
        self._prepare()
        # Not by the number of datasets: folders with notes and kept scan
        # notes, typed before the first image, were left out without a word.
        if self._nothing_to_save():
            return False
        key = self._state_key()
        if key == self._last_saved_key:
            return False
        size = self.snapshot_nbytes(experiment)
        if not self._enough_memory(size):
            self.skipped.emit(
                "Autosave skipped: not enough free memory to copy the experiment."
            )
            return False
        if not self._enough_disk(autosave_directory(), size):
            self.skipped.emit(
                "Autosave skipped: not enough free disk space for the recovery copy."
            )
            return False
        snapshot = experiment.snapshot()
        path = self.recovery_path()
        project = self._project_path()
        info = {
            **self._owner(),
            "project_path": str(project) if project else None,
            "project_seen": self._project_seen(),
            "name": project.name if project else "Untitled experiment",
            "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._last_saved_key = key
        cancel = threading.Event()
        self._cancel = cancel
        self._thread = threading.Thread(
            target=self._write,
            args=(snapshot, path, info, self._epoch, cancel),
            name="pyathina-autosave",
            daemon=True,
        )
        self._thread.start()
        return True

    def _write(self, snapshot, path: Path, info: dict, epoch: int, cancel) -> None:
        partial = path.with_name(path.name + PARTIAL_SUFFIX)
        partial_info = _sidecar(path).with_name(_sidecar(path).name + PARTIAL_SUFFIX)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Only athina reads this copy: without the part for other programs.
            save_experiment_hdf5(snapshot, partial, cancelled=cancel.is_set, nexus=False)
            partial.chmod(0o600)  # the experiment's folder may be private
            partial_info.write_text(json.dumps(info), encoding="utf-8")
            with self._lock:
                if cancel.is_set() or epoch != self._epoch:
                    raise InterruptedError("superseded")
                # Note first: a recovery .h5 always has its note. Both are
                # replaced atomically.
                os.replace(partial_info, _sidecar(path))
                os.replace(partial, path)
            result = (str(path), None)
        except InterruptedError:
            # Saved, replaced or quitting meanwhile: drop this copy.
            result = (None, None)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            LOGGER.exception("Autosave failed")
            result = (None, str(exc) or type(exc).__name__)
        finally:
            for leftover in (partial, partial_info):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            self._done.emit(*result)
        except RuntimeError:
            pass  # the window closed meanwhile

    def _finished(self, path, error) -> None:
        if error:
            self._last_saved_key = None  # try again next time
            self.failed.emit(f"Autosave failed: {error}")
        elif path:
            self.saved.emit(str(path))
        # Neither: a cancelled write, nothing to report.

    @staticmethod
    def snapshot_nbytes(experiment) -> int:
        """Memory a snapshot copies: each dataset with its separate original."""
        return sum(dataset_nbytes(item) for item in experiment.items())

    @staticmethod
    def _enough_memory(size: int) -> bool:
        try:
            import psutil

            available = psutil.virtual_memory().available
        except Exception:
            return True
        return size <= available * MEMORY_FRACTION

    @staticmethod
    def _enough_disk(directory: Path, size: int) -> bool:
        """Room for the new copy (written before the old one is replaced);
        ``size`` is the uncompressed size, so the check errs on the safe side."""
        try:
            directory.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(directory).free
        except OSError:
            return True
        return free >= size * 1.05 + DISK_MARGIN_BYTES

    def wait(self, timeout: float = 120.0) -> None:
        """Wait for a running background write."""
        if self._thread is not None:
            self._thread.join(timeout)

    # ---------------------------------------------------------- discarding
    def discard(self, state_key: object = None) -> None:
        """Delete this session's recovery file: the experiment was saved,
        or closed or replaced on purpose.

        Nothing waits: a write still running is cancelled and dropped. The
        current state counts as saved, so no new copy is written until the
        experiment changes again (``state_key``: that state, where the caller
        has just worked it out).
        """
        with self._lock:
            self._epoch += 1
            self._cancel.set()
            delete_recovery(self.recovery_path())
        self._last_saved_key = self._state_key() if state_key is None else state_key

    def _owner(self) -> dict:
        """Whose recovery file it is: while this athina runs, no other one
        offers it."""
        return {
            "pid": os.getpid(),
            "process_started": self._started,
            "session": self._session,
            "machine": _machine(),
            "computer": platform.node(),  # its name, to show
        }

    def adopt(self, h5_path: Path) -> None:
        """Take over a recovered file, so it is cleaned up like our own."""
        target = self.recovery_path()
        note = _sidecar(Path(h5_path))
        if Path(h5_path) == target:
            return
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                info = json.loads(note.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            # The note first, as in _write.
            _sidecar(target).write_text(
                json.dumps({**info, **self._owner()}), encoding="utf-8"
            )
            os.replace(h5_path, target)
            note.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not adopt recovery file %s", h5_path, exc_info=True)

    def shutdown(self) -> None:
        """Quitting: stop, cancel a running write, remove the recovery file.

        A cancelled write stops at its next dataset; quitting waits only
        briefly (a file left by a write that could not stop in time is
        removed at a later start).
        """
        self._timer.stop()
        self.discard()
        self.wait(SHUTDOWN_WAIT_SECONDS)
