"""Updates of athina: the newest release on PyPI and, in the standalone
app, its installation in athina's own folder.

The standalone app (``standalone/src/athina``) starts athina through a
small launcher that is never updated itself. It sets these variables:

``PYATHINA_STANDALONE``
    the version of athina the app came with;
``PYATHINA_UPDATES_DIR``
    the folder that keeps the updates (in athina's own folder);
``PYATHINA_APP_EXECUTABLE``
    the program that installs an update (``--athina-update <version>``)
    and starts athina again;
``PYATHINA_APP_BUNDLE`` (macOS)
    the app itself, which ``open`` starts again once this athina has quit;
``PYATHINA_RUNNING_UPDATE``
    the version of the update athina runs from, if it runs from one;
``PYATHINA_UPDATE_FAILED``
    why the update installed earlier did not start (athina as the app
    came with it started instead).

The launcher installs an update with pip: that release of pyathina, and
whichever of its requirements the app does not meet, go into a new folder
of their own, which the launcher puts first on the path from the next
start, as ``current.json`` says (``version`` is the update's). The app
itself is never changed, and a stopped or failed update leaves nothing
behind. Elsewhere (pip, conda, a source checkout) athina only says that a
newer release is out and how to install it.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from collections import deque
from pathlib import Path

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, QUrl, pyqtSignal
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from pyathina import __version__

PYPI_URL = "https://pypi.org/pypi/pyathina/json"
PIP_COMMAND = "pip install --upgrade pyathina"
# Which releases are offered (Preferences > General): the experimental ones are
# the pre-releases on PyPI, 1.71.0b1 say, which pip leaves out by itself, too.
STABLE, EXPERIMENTAL = "stable", "experimental"
UPDATE_ARGUMENT = "--athina-update"
STANDALONE_ENV = "PYATHINA_STANDALONE"
UPDATES_DIR_ENV = "PYATHINA_UPDATES_DIR"
EXECUTABLE_ENV = "PYATHINA_APP_EXECUTABLE"
BUNDLE_ENV = "PYATHINA_APP_BUNDLE"
RUNNING_UPDATE_ENV = "PYATHINA_RUNNING_UPDATE"
UPDATE_FAILED_ENV = "PYATHINA_UPDATE_FAILED"
# Set to skip the check at start (beamline computers without internet
# can also turn it off in Preferences > General).
NO_CHECK_ENV = "PYATHINA_NO_UPDATE_CHECK"
CURRENT_FILE = "current.json"
PARTIAL_SUFFIX = ".partial"
CHECK_TIMEOUT_MS = 15000
# After Later, the check at start does not offer the same version again
# for this long (Help > Check for Updates… always does).
LATER_SECONDS = 24 * 3600
LATER_KEY = "updates/later"

# Restart now on macOS: /bin/sh waits until the athinas that quit (their
# process ids, from $4 on) are gone, RESTART_WAIT tenths of a second ($3) at
# most, and half a second more for macOS to see that they have quit, then
# opens the app ($2) with $1. Opened once they are gone, the app starts as
# its one instance, in its own Dock icon; `open -n`, run while athina was
# still quitting, started a second instance of the app, with a second icon
# in the Dock. An athina still running after the wait would only come to
# the front with a plain open: then the app starts with `open -n`.
OPEN_COMMAND = "/usr/bin/open"
RESTART_WAIT = 600
RESTART_SCRIPT = (
    'opener=$1; app=$2; limit=$3; shift 3; i=0; '
    'for pid in "$@"; do '
    'while kill -0 "$pid" 2>/dev/null && [ "$i" -lt "$limit" ]; do '
    'sleep 0.1; i=$((i + 1)); done; done; sleep 0.5; '
    'for pid in "$@"; do '
    'if kill -0 "$pid" 2>/dev/null; then exec "$opener" -n "$app"; fi; done; '
    'exec "$opener" "$app"'
)
# athina 1.12.0 and earlier started the Mac app again (Restart now) with
# `open -n` while they were still quitting, so the athina they started is a
# second instance of the app, with an icon of its own in the Dock. Each
# athina that starts in the Mac app now notes its version here; the older
# ones do not. An athina that runs from an update with no such note was
# installed by one of them, and perhaps started so: it starts the app again
# as its one instance, once every athina of the app has quit, and quits.
STARTED_KEY = "updates/started_in_app"

# The launcher's own lines while it installs (what it does, or what went
# wrong after "error: ").
LAUNCHER_PREFIX = "athina: "

_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)$")
# The app's own notes on stderr (macOS: "date time athina[pid:thread] …"),
# which say nothing about the update.
_APP_NOTE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ \S+\[\d+:[0-9A-Fa-fx]+\] ")


# ----------------------------------------------------------- versions
def current_version() -> str:
    return __version__


def _version(text):
    from packaging.version import InvalidVersion, Version

    try:
        return Version(str(text).strip())
    except (InvalidVersion, TypeError):
        return None


def is_newer(candidate, current) -> bool:
    """Whether ``candidate`` is a later version than ``current``."""
    new, old = _version(candidate), _version(current)
    return new is not None and old is not None and new > old


def is_experimental(version) -> bool:
    known = _version(version)
    return known is not None and known.is_prerelease


def pip_command(version: str) -> str:
    """What installs this release. An experimental one by its number: with
    --pre, pip could take pre-releases of other packages, too."""
    return f"pip install pyathina=={version}" if is_experimental(version) else PIP_COMMAND


def _python_fits(requires: str | None, python: str) -> bool:
    if not requires:
        return True
    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    try:
        return SpecifierSet(str(requires)).contains(python, prereleases=True)
    except InvalidSpecifier:
        return True


def newest_release(payload: dict, python: str | None = None, *, experimental: bool = False) -> str | None:
    """The newest release in PyPI's answer (its JSON) that this Python can
    run: nothing yanked, and pre-releases only when ``experimental`` ones are
    wanted, too (never a development build). None when there is none."""
    python = python or platform.python_version()
    left_out = lambda version: version.is_devrelease or (version.is_prerelease and not experimental)
    best = None
    releases = payload.get("releases") if isinstance(payload, dict) else None
    if isinstance(releases, dict) and releases:
        for text, files in releases.items():
            version = _version(text)
            if version is None or left_out(version):
                continue
            files = [
                entry for entry in (files or [])
                if isinstance(entry, dict) and not entry.get("yanked")
            ]
            if not files or not any(_python_fits(entry.get("requires_python"), python) for entry in files):
                continue
            if best is None or version > best:
                best = version
    else:  # the latest release only
        info = payload.get("info") if isinstance(payload, dict) else None
        info = info if isinstance(info, dict) else {}
        version = _version(info.get("version"))
        if (
            version is not None
            and not left_out(version)
            and not info.get("yanked")
            and _python_fits(info.get("requires_python"), python)
        ):
            best = version
    return str(best) if best is not None else None


# ------------------------------------------------------ the standalone app
def is_standalone() -> bool:
    """Whether athina runs as the standalone app (which installs updates)."""
    return bool(os.environ.get(STANDALONE_ENV)) and bool(os.environ.get(EXECUTABLE_ENV))


def updates_directory() -> Path | None:
    path = os.environ.get(UPDATES_DIR_ENV)
    return Path(path) if path else None


def can_install() -> bool:
    """Whether athina can install an update itself (the standalone app)."""
    return is_standalone() and updates_directory() is not None


def installed_update() -> str | None:
    """The version of the update installed in athina's own folder (it starts
    with athina), or None."""
    folder = updates_directory()
    if folder is None:
        return None
    try:
        record = json.loads((folder / CURRENT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = record.get("version") if isinstance(record, dict) else None
    return str(version) if version else None


def update_failure() -> str:
    """Why the update installed earlier did not start ("" when it did, or
    there was none)."""
    return os.environ.get(UPDATE_FAILED_ENV, "").strip()


def mac_app() -> str | None:
    """The app athina runs in, in the standalone app on macOS."""
    bundle = os.environ.get(BUNDLE_ENV)
    return bundle if bundle and Path(bundle).exists() else None


def restart_command(
    pid: int | None = None, others: tuple[int, ...] | list[int] = ()
) -> tuple[str, list[str]] | None:
    """The program (and its arguments) that starts athina again once this
    athina (process ``pid``, by default this process) has quit and, in the
    Mac app, the athinas ``others`` (process ids) too."""
    bundle = mac_app()
    if bundle is not None:
        pid = os.getpid() if pid is None else pid
        return "/bin/sh", [
            "-c", RESTART_SCRIPT, "athina-restart", OPEN_COMMAND, bundle,
            str(RESTART_WAIT), str(pid), *(str(other) for other in others),
        ]
    executable = os.environ.get(EXECUTABLE_ENV)
    if executable and Path(executable).exists():
        return executable, []
    return None


def started_by_an_older_restart(settings) -> bool:
    """Whether this athina, in the Mac app, runs from an update that an
    athina older than STARTED_KEY installed (and may have started as a
    second instance of the app). Notes that this athina has started."""
    if mac_app() is None or not is_standalone():
        return False
    noted = settings.value(STARTED_KEY, "")
    settings.setValue(STARTED_KEY, current_version())
    settings.sync()
    return not noted and bool(os.environ.get(RUNNING_UPDATE_ENV))


def other_instances() -> list[int]:
    """The other processes of this user (their ids) that run this process's
    program: in the Mac app, the app's other athinas."""
    import psutil

    try:
        this = psutil.Process()
        program, user = this.exe(), this.uids().real
    except (psutil.Error, OSError):
        return []
    found = []
    for process in psutil.process_iter(["pid", "exe", "uids"]):
        info = process.info
        uids = info.get("uids")
        if info["pid"] != this.pid and info.get("exe") == program and uids and uids.real == user:
            found.append(info["pid"])
    return found


def start_again_alone() -> bool:
    """Start the Mac app again as its one instance once this athina and the
    app's other athinas have quit (this one quits at once). Whether that
    could be started."""
    if mac_app() is None:
        return False
    import subprocess

    program, arguments = restart_command(others=other_instances())
    try:
        subprocess.Popen(
            [program, *arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


def later_recently(settings, version: str, now: float | None = None) -> bool:
    """Whether Later was pressed for ``version`` within LATER_SECONDS."""
    raw = settings.value(LATER_KEY, "")
    try:
        record = json.loads(raw) if isinstance(raw, str) and raw else {}
    except ValueError:
        record = {}
    if not isinstance(record, dict) or record.get("version") != version:
        return False
    try:
        when = float(record.get("time", 0.0))
    except (TypeError, ValueError):
        return False
    now = time.time() if now is None else now
    return 0.0 <= now - when < LATER_SECONDS


def remember_later(settings, version: str, now: float | None = None) -> None:
    settings.setValue(
        LATER_KEY,
        json.dumps({"version": str(version), "time": time.time() if now is None else now}),
    )
    settings.sync()


# -------------------------------------------------------------- the check
class UpdateCheck(QObject):
    """Asks PyPI once for the newest release. ``finished`` gives it (None
    when there was no answer) and what went wrong. Only the name of the
    package is asked for: nothing about the user or their data is sent."""

    finished = pyqtSignal(object, str)

    def __init__(self, parent: QObject | None = None, *, experimental: bool = False) -> None:
        super().__init__(parent)
        self._experimental = experimental
        self._manager = QNetworkAccessManager(self)
        self._reply: QNetworkReply | None = None

    def start(self) -> None:
        request = QNetworkRequest(QUrl(PYPI_URL))
        request.setHeader(
            QNetworkRequest.KnownHeaders.UserAgentHeader, f"athina/{current_version()} (update check)"
        )
        request.setRawHeader(b"Accept", b"application/json")
        request.setTransferTimeout(CHECK_TIMEOUT_MS)
        self._reply = self._manager.get(request)
        self._reply.finished.connect(self._done)

    def _done(self) -> None:
        reply, self._reply = self._reply, None
        if reply is None:
            return
        reply.deleteLater()
        if reply.error() != QNetworkReply.NetworkError.NoError:
            self.finished.emit(None, f"PyPI did not answer: {reply.errorString()}")
            return
        try:
            payload = json.loads(bytes(reply.readAll()).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self.finished.emit(None, "PyPI's answer could not be read.")
            return
        version = newest_release(payload, experimental=self._experimental)
        self.finished.emit(version, "" if version else "PyPI lists no release of athina.")


# ----------------------------------------------------------- the install
class UpdateInstall(QObject):
    """Installs an update in the standalone app: runs its launcher
    (``<executable> --athina-update <version>``), which runs pip, and says
    what pip does. ``progress``: what it does, and how far (bytes of the
    file it downloads; total 0 when there is no telling). ``finished``:
    whether it worked, and the end of pip's output when it did not."""

    progress = pyqtSignal(str, int, int)
    finished = pyqtSignal(bool, str)

    def __init__(self, version: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.version = str(version)
        self.stopped = False
        self._buffer = b""
        self._lines: deque[str] = deque(maxlen=60)
        self._doing = ""
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)

    def start(self) -> None:
        program = os.environ.get(EXECUTABLE_ENV, "")
        if not program:
            self.finished.emit(False, "This athina cannot install updates itself.")
            return
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUNBUFFERED", "1")
        self._process.setProcessEnvironment(environment)
        self._process.start(program, [UPDATE_ARGUMENT, self.version])
        self.progress.emit(f"Looking for athina {self.version} on PyPI…", 0, 0)

    def running(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    def stop(self) -> None:
        """Stop the install: the launcher's half-made folder is removed the
        next time it installs or starts."""
        self.stopped = True
        if self.running():
            self._process.kill()

    def _read(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput())
        *lines, self._buffer = self._buffer.split(b"\n")
        for raw in lines:
            self._line(raw.decode("utf-8", "replace").strip())

    def _line(self, line: str) -> None:
        if not line or _APP_NOTE.match(line):
            return
        match = _PROGRESS.match(line)
        if match:
            done, total = int(match.group(1)), int(match.group(2))
            self.progress.emit(self._doing, done, total)
            return
        self._lines.append(line)
        if line.startswith(LAUNCHER_PREFIX):
            said = line[len(LAUNCHER_PREFIX):]
            if said.startswith("error: "):
                return  # kept for the end of the output
            self._doing = said
        elif line.startswith("Downloading "):
            self._doing = line
        elif line.startswith("Using cached "):
            self._doing = line
        elif line.startswith("Installing collected packages"):
            self._doing = "Installing…"
        elif line.startswith("Collecting "):
            self._doing = f"Looking for {line[len('Collecting '):]}…"
        else:
            return
        self.progress.emit(self._doing, 0, 0)

    def _finished(self, code: int, status) -> None:
        self._read()
        if self._buffer:
            self._line(self._buffer.decode("utf-8", "replace").strip())
            self._buffer = b""
        if self.stopped:
            self.finished.emit(False, "Stopped: nothing was changed.")
            return
        ok = status == QProcess.ExitStatus.NormalExit and code == 0
        self.finished.emit(ok, "" if ok else self.output_tail())

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.finished.emit(False, f"The update could not start: {self._process.errorString()}")

    def output_tail(self, lines: int = 8) -> str:
        """The last lines pip and the launcher wrote (what went wrong)."""
        tail = [
            line[len(LAUNCHER_PREFIX):] if line.startswith(LAUNCHER_PREFIX) else line
            for line in list(self._lines)[-lines:]
        ]
        return "\n".join(tail) or "pip stopped without saying why."
