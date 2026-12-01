"""Files a cloud drive keeps online only (OneDrive, iCloud Drive, Dropbox…).

Such a file shows its name, size and dates, but its contents are not on the
computer: macOS marks it *dataless*, Windows "recall on data access". The
first read of any byte makes the cloud drive download the whole file, and
the read waits until it has. Reading one on the GUI thread therefore froze
athina for as long as the download took; :class:`BackgroundDownload` fetches
such files on a thread first.
"""

from __future__ import annotations

import logging
import os
import stat
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

LOGGER = logging.getLogger(__name__)

# macOS (st_flags); the stat module has the name from Python 3.13.
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
# Windows (st_file_attributes): FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS and
# FILE_ATTRIBUTE_OFFLINE.
_WINDOWS_ONLINE_ONLY = 0x00400000 | 0x00001000

_PROVIDER_NAMES = {
    "OneDrive": "OneDrive",
    "GoogleDrive": "Google Drive",
    "Dropbox": "Dropbox",
    "Box": "Box",
}


def is_online_only(path: str | Path) -> bool:
    """True for a file whose contents a cloud drive still has to download.

    Only metadata is read, so this never starts a download."""
    try:
        info = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    if getattr(info, "st_flags", 0) & SF_DATALESS:
        return True
    return bool(getattr(info, "st_file_attributes", 0) & _WINDOWS_ONLINE_ONLY)


def online_only_files(paths: Iterable[str | Path]) -> list[Path]:
    """The online-only files among ``paths``, in order, without repeats."""
    found: list[Path] = []
    seen: set[str] = set()
    for value in paths:
        path = Path(value)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if is_online_only(path):
            found.append(path)
    return found


def cloud_name(path: str | Path) -> str:
    """The cloud drive that holds ``path``, for messages: ``OneDrive``,
    ``iCloud Drive``…, or ``the cloud``."""
    parts = Path(path).expanduser().parts
    if "CloudStorage" in parts:
        index = parts.index("CloudStorage")
        if index + 1 < len(parts):
            provider = parts[index + 1].split("-", 1)[0]
            return _PROVIDER_NAMES.get(provider, provider)
    if "Mobile Documents" in parts:
        return "iCloud Drive"
    if any(part.startswith("OneDrive") for part in parts):
        return "OneDrive"  # Windows: C:\Users\me\OneDrive - Company
    return "the cloud"


def total_size(paths: Iterable[str | Path]) -> int:
    """Bytes the files hold (from metadata, nothing is read)."""
    size = 0
    for path in paths:
        try:
            size += os.stat(path).st_size
        except OSError:
            pass
    return size


def download_file(path: str | Path) -> None:
    """Make the cloud drive download ``path``.

    Reading one byte is enough when the drive fetches whole files (OneDrive
    and iCloud Drive on macOS); a drive that fetches only what is read gets
    the rest read too.
    """
    with open(path, "rb") as handle:
        handle.read(1)
        if is_online_only(path):
            while handle.read(1 << 22):
                pass


def download_files(
    paths: Iterable[str | Path],
    *,
    progress: Callable[[int, int, Path | None], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    download: Callable[[Path], None] = download_file,
) -> bool:
    """Download the files one by one; False when cancelled between files.

    ``progress(done, total, path)`` is called before each file (``path`` is
    the one starting) and once at the end with ``path`` None."""
    files = [Path(path) for path in paths]
    total = len(files)
    for done, path in enumerate(files):
        if cancelled is not None and cancelled():
            return False
        if progress is not None:
            progress(done, total, path)
        download(path)
    if progress is not None:
        progress(total, total, None)
    return True


class BackgroundDownload(QObject):
    """Download online-only files on a thread, reporting in the GUI thread.

    Create it in the GUI thread. ``on_progress(done, total, name)`` and
    ``on_done(error)`` run there; ``error`` is "" when every file arrived,
    "cancelled" after :meth:`cancel`, else a message. The thread is a daemon:
    it only reads, so quitting athina may abandon it.
    """

    _progressed = pyqtSignal(int, int, str)
    _finished = pyqtSignal(str)

    def __init__(
        self,
        paths: Iterable[str | Path],
        *,
        on_progress: Callable[[int, int, str], None] | None = None,
        on_done: Callable[[str], None] | None = None,
        download: Callable[[Path], None] = download_file,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = [Path(path) for path in paths]
        self._on_progress = on_progress
        self._on_done = on_done
        self._download = download
        self._cancel = threading.Event()
        self.finished = False
        # Bound to this object, which lives in the GUI thread: emitted from
        # the download thread, they are queued to the GUI thread.
        self._progressed.connect(self._relay_progress)
        self._finished.connect(self._relay_done)
        self._thread = threading.Thread(
            target=self._run, name="pyathina-download", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        """Stop after the file being downloaded (a read cannot be cut)."""
        self._cancel.set()

    def is_running(self) -> bool:
        return self._thread.is_alive()

    # ------------------------------------------------- download thread
    def _run(self) -> None:
        current: list[Path | None] = [None]

        def report(done: int, total: int, path: Path | None) -> None:
            current[0] = path
            self._emit(self._progressed, done, total, path.name if path else "")

        try:
            completed = download_files(
                self.paths,
                progress=report,
                cancelled=self._cancel.is_set,
                download=self._download,
            )
        except Exception as exc:  # reported in the GUI thread
            LOGGER.warning(
                "Download of %s failed: %s", current[0] or "files", exc
            )
            name = current[0].name if current[0] is not None else ""
            self._emit(self._finished, f"{name}: {exc}" if name else str(exc))
            return
        self._emit(self._finished, "" if completed else "cancelled")

    @staticmethod
    def _emit(signal, *args) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            pass  # the object went away (athina is closing)

    # ------------------------------------------------------ GUI thread
    def _relay_progress(self, done: int, total: int, name: str) -> None:
        if self._on_progress is not None:
            self._on_progress(done, total, name)

    def _relay_done(self, error: str) -> None:
        self.finished = True
        if self._on_done is not None:
            self._on_done(error)
