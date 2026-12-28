"""The launcher of athina's standalone app.

The app (built with Briefcase by ``standalone/build_app.py``) runs this
package. The launcher is never updated itself. It

* starts athina: the release the app came with, or the update installed in
  athina's own folder for this very app, if there is one. An update that
  does not start is put aside, and athina as the app came with it starts
  instead and says why;
* installs an update (``--athina-update <version>``, which athina runs from
  Help > Check for Updates…). pip installs that release of pyathina, and
  whichever of its requirements the app does not meet, in a new folder of
  their own (pip's ``--user`` scheme with that folder as the user base).
  athina must import from that folder before it becomes the update that
  starts. The app itself is never changed, and an install that is stopped
  or fails leaves nothing behind.

What the launcher tells athina (environment variables) is described in
``pyathina/updates.py``. Only the standard library is imported here before
an update's folder is on the path, so that every module athina imports comes
from the update when the update has it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

PACKAGE = "pyathina"
UPDATE_ARGUMENT = "--athina-update"
# The installer checks in a new Python that athina starts from an update's
# folder: ``--athina-check <folder> <version>`` (pip, when it has run in a
# Python, warns about every module imported there after it).
CHECK_ARGUMENT = "--athina-check"
STANDALONE_ENV = "PYATHINA_STANDALONE"
UPDATES_DIR_ENV = "PYATHINA_UPDATES_DIR"
EXECUTABLE_ENV = "PYATHINA_APP_EXECUTABLE"
BUNDLE_ENV = "PYATHINA_APP_BUNDLE"
RUNNING_UPDATE_ENV = "PYATHINA_RUNNING_UPDATE"
UPDATE_FAILED_ENV = "PYATHINA_UPDATE_FAILED"
# Set before the launcher starts itself again after an update did not
# start: this time athina starts as the app came with it.
SKIP_UPDATE_ENV = "PYATHINA_SKIP_UPDATE"

CURRENT_FILE = "current.json"
PARTIAL_SUFFIX = ".partial"
LOCK_FILE = ".lock"
IN_USE_FILE = ".in-use"
# Lines for athina's update window (pyathina.updates.UpdateInstall).
SAY_PREFIX = "athina: "
# pip settings from the environment that an install keeps: where to
# download from, and how. The others could put the update elsewhere or
# stop it (PIP_TARGET, PIP_PREFIX, PIP_USER, PIP_REQUIRE_VIRTUALENV…).
PIP_KEEP = frozenset({
    "PIP_CACHE_DIR", "PIP_CERT", "PIP_CLIENT_CERT", "PIP_CONFIG_FILE",
    "PIP_DEFAULT_TIMEOUT", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS",
    "PIP_INDEX_URL", "PIP_NO_CACHE_DIR", "PIP_NO_INDEX", "PIP_PROXY",
    "PIP_RETRIES", "PIP_TIMEOUT", "PIP_TRUSTED_HOST",
})
_VERSION_TEXT = re.compile(r"[0-9][0-9A-Za-z.+!_-]*")
WINDOWS = os.name == "nt"

# The in-use marks of the update this athina runs from: open (and, outside
# Windows, locked) for as long as it runs.
_in_use: list = []


# ------------------------------------------------------------- folders
def data_directory() -> Path:
    """athina's own folder: where Qt's GenericDataLocation puts pyathina
    (its autosave folder is there too)."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif WINDOWS:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / PACKAGE


def updates_directory() -> Path:
    return data_directory() / "updates"


def app_executable() -> str:
    """The app's own program, which starts athina, installs an update
    (``UPDATE_ARGUMENT``) and checks it (``CHECK_ARGUMENT``).

    That is ``sys.executable`` on macOS and Linux, where Briefcase's app
    sets it to the app's program. Briefcase's Windows app sets it to the
    ``pythonw.exe`` beside the app's program instead (which does not know
    these arguments), and passes the app's program as ``sys.argv[0]``."""
    if WINDOWS and sys.argv and sys.argv[0]:
        program = Path(sys.argv[0])
        if program.suffix.lower() == ".exe" and program.is_absolute() and program.is_file():
            return str(program)
    return sys.executable


def app_bundle() -> Path | None:
    """The .app the launcher runs in (macOS), which ``open`` starts again
    once the athina that installed an update has quit."""
    if sys.platform != "darwin":
        return None
    executable = Path(sys.executable).resolve()
    contents = executable.parent.parent
    if (
        executable.parent.name == "MacOS"
        and contents.name == "Contents"
        and contents.parent.suffix == ".app"
    ):
        return contents.parent
    return None


@dataclass(frozen=True)
class Bundle:
    """The release of athina the app came with, and what tells this app
    from another (another release, other requirements, another Python)."""

    version: str
    fingerprint: str


def bundled() -> Bundle:
    """The app's own athina. Call before an update's folder is on the path."""
    from importlib import metadata

    distribution = metadata.distribution(PACKAGE)
    site = Path(distribution.locate_file(""))
    try:
        names = sorted(path.name for path in site.glob("*.dist-info"))
    except OSError:
        names = []
    text = "\n".join([sys.version, *names])
    return Bundle(
        str(distribution.version),
        hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )


@dataclass(frozen=True)
class Update:
    """An update installed in athina's own folder."""

    version: str
    folder: Path
    site: Path


# ------------------------------------------------- the record of updates
def read_record(updates: Path) -> dict | None:
    """What ``current.json`` says: the update that starts, or None."""
    try:
        record = json.loads((updates / CURRENT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def write_record(updates: Path, record: dict | None) -> None:
    """Make ``record`` the update that starts (None: no update starts)."""
    path = updates / CURRENT_FILE
    if record is None:
        retried(path.unlink, missing_ok=True)
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    retried(os.replace, temporary, path)


def retried(action, *args, **kwargs) -> None:
    """Rename or remove a file or folder. Windows refuses it for a moment
    while another program has a file there open (a virus scanner looking at
    a new update, an athina reading ``current.json``): there it is tried
    again for a few seconds."""
    tries = 40 if WINDOWS else 1
    for attempt in range(tries):
        try:
            action(*args, **kwargs)
            return
        except PermissionError:
            if attempt + 1 >= tries:
                raise
            time.sleep(0.1)


def usable_update(updates: Path, record: dict | None, bundle: Bundle) -> Update | None:
    """The update ``record`` names, if it can start with this app: it was
    installed for this very app, and its folder holds athina."""
    if not record or record.get("failed") or record.get("app") != bundle.fingerprint:
        return None
    version = str(record.get("version") or "")
    name = str(record.get("folder") or "")
    if not version or not name or Path(name).name != name or name in {".", ".."}:
        return None
    folder = updates / name
    site = folder / str(record.get("site") or "")
    try:
        site.resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return None
    if not (site / PACKAGE / "__init__.py").is_file():
        return None
    return Update(version, folder, site)


# ------------------------------------------------------------- locking
def _lock(handle, *, shared: bool = False) -> bool:
    """Lock an open file without waiting (shared: by as many as want it;
    Windows only locks for one)."""
    try:
        if WINDOWS:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle) -> None:
    try:
        if WINDOWS:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def updates_lock(updates: Path):
    """Gives True while this athina has the folder of updates to itself (no
    other athina installs an update or tidies the folder meanwhile). Nobody
    waits for it: it gives False when another athina has it."""
    handle = None
    locked = False
    try:
        updates.mkdir(parents=True, exist_ok=True)
        handle = open(updates / LOCK_FILE, "a+b")
        locked = _lock(handle)
    except OSError:
        locked = False
    try:
        yield locked
    finally:
        if handle is not None:
            if locked:
                _unlock(handle)
            handle.close()


def mark_in_use(folder: Path) -> None:
    """Keep ``folder`` from being removed while this athina runs from it."""
    try:
        handle = open(folder / IN_USE_FILE, "a+b")
    except OSError:
        return
    if not WINDOWS:
        _lock(handle, shared=True)
    _in_use.append(handle)


def in_use(folder: Path) -> bool:
    """Whether an athina that runs started from ``folder``."""
    if WINDOWS:
        # Such an athina keeps a file open in the folder, and Windows
        # renames no folder with a file open in it.
        trial = folder.with_name(folder.name + ".moving")
        try:
            os.rename(folder, trial)
        except OSError:
            return True
        try:
            os.rename(trial, folder)
        except OSError:
            pass  # removed under the other name by the next tidy
        return False
    marker = folder / IN_USE_FILE
    if not marker.is_file():
        return False
    try:
        handle = open(marker, "a+b")
    except OSError:
        return True  # no telling: keep it
    with handle:
        if _lock(handle):
            _unlock(handle)
            return False
    return True


def tidy(updates: Path, keep: str | None) -> None:
    """Remove what no athina needs any more: installs that were stopped, and
    updates other than ``keep`` that no athina runs from. Only with the
    folder to oneself (:func:`updates_lock`)."""
    try:
        children = list(updates.iterdir())
    except OSError:
        return
    for child in children:
        name = child.name
        if name in {CURRENT_FILE, LOCK_FILE} or name == keep:
            continue
        if child.is_dir() and not child.is_symlink():
            if name.endswith(PARTIAL_SUFFIX) or not in_use(child):
                shutil.rmtree(child, ignore_errors=True)
        elif name.endswith(".tmp"):
            try:
                child.unlink()
            except OSError:
                pass


def choose_update(updates: Path, bundle: Bundle, *, use: bool = True) -> Update | None:
    """The update athina starts from (marked as in use), if any. Tidies the
    folder of updates on the way, unless another athina is busy with it;
    an update that cannot start with this app is forgotten."""
    with updates_lock(updates) as locked:
        record = read_record(updates)
        update = usable_update(updates, record, bundle)
        if locked:
            if record is not None and update is None:
                try:
                    write_record(updates, None)
                except OSError:
                    pass  # forgotten at the next start
            tidy(updates, update.folder.name if update is not None else None)
        if update is None or not use:
            return None
        mark_in_use(update.folder)
    return update


def put_first_on_path(site: Path) -> None:
    """Put ``site`` (and what its .pth files add) before the app's own
    packages on the path."""
    import importlib
    import site as site_module

    before = [path for path in sys.path if path != str(site)]
    sys.path[:] = before
    site_module.addsitedir(str(site))
    added = [path for path in sys.path if path not in before]
    sys.path[:] = added + before
    importlib.invalidate_caches()


def describe(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}".strip().splitlines()
    line = text[0] if text else type(error).__name__
    return line if len(line) <= 300 else line[:299] + "…"


def say(text: str) -> None:
    """A line for athina's update window."""
    print(SAY_PREFIX + text, flush=True)


def keep_output_for_athina() -> None:
    """Let what the installer, pip and the check say reach the program that
    runs them (athina's update window reads it).

    Briefcase's Windows app sends stdout to a log file of its own when the
    program that started it has no console, as athina has none, and keeps
    stderr as it was given: the pipe athina reads. stdout then goes to that
    pipe too."""
    if not WINDOWS:
        return
    import stat

    def kind(fd: int) -> int | None:
        try:
            return stat.S_IFMT(os.fstat(fd).st_mode)
        except (OSError, ValueError):
            return None

    if kind(2) != stat.S_IFIFO or kind(1) == stat.S_IFIFO:
        return
    try:
        if sys.stdout is not None:
            sys.stdout.flush()
        os.dup2(2, 1)
    except (OSError, ValueError):
        return
    if sys.stdout is None:
        import io

        sys.stdout = io.TextIOWrapper(
            io.FileIO(1, "w", closefd=False), encoding="utf-8",
            errors="backslashreplace", line_buffering=True,
        )


# -------------------------------------------------------------- starting
def start(updates: Path | None = None) -> int:
    """Start athina, from the update installed for this app if any."""
    updates = updates or updates_directory()
    bundle = bundled()
    environ = os.environ
    environ[STANDALONE_ENV] = bundle.version
    environ[UPDATES_DIR_ENV] = str(updates)
    environ[EXECUTABLE_ENV] = app_executable()
    app = app_bundle()
    if app is not None:
        environ[BUNDLE_ENV] = str(app)
    environ.pop(RUNNING_UPDATE_ENV, None)
    skip = bool(environ.pop(SKIP_UPDATE_ENV, ""))
    if not skip:  # said by an athina that started this one, not about it
        environ.pop(UPDATE_FAILED_ENV, None)
    update = choose_update(updates, bundle, use=not skip)
    if update is not None:
        put_first_on_path(update.site)
        environ[RUNNING_UPDATE_ENV] = update.version
    try:
        from pyathina import __main__ as entry
        import pyathina.main  # noqa: F401  (what athina needs to start)
    except Exception as error:
        if update is None:
            raise
        put_aside(updates, update)
        environ[UPDATE_FAILED_ENV] = f"athina {update.version}: {describe(error)}"
        environ[SKIP_UPDATE_ENV] = "1"
        environ.pop(RUNNING_UPDATE_ENV, None)
        start_again()
        raise  # start_again returns only where it cannot start the app
    return entry.main() or 0


def put_aside(updates: Path, update: Update) -> None:
    """Forget ``update`` (it did not start); its folder goes at the next
    tidy: that of the athina started now, so it is no longer in use. (Left to
    the system, the lock could outlast this program by some 50 ms on the Mac.)"""
    release_in_use()
    record = read_record(updates)
    if record is not None and record.get("folder") == update.folder.name:
        try:
            write_record(updates, None)
        except OSError:
            pass


def release_in_use() -> None:
    """This athina no longer runs from the updates it marked as in use."""
    while _in_use:
        handle = _in_use.pop()
        try:
            if not WINDOWS:
                _unlock(handle)
            handle.close()
        except OSError:
            pass


def start_again() -> None:
    """Start the app again, in place of this process where the system
    allows it (with the environment as it is now)."""
    program = app_executable()
    arguments = [program, *sys.argv[1:]]
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    if WINDOWS:
        import subprocess

        # Windows replaces no program: this one waits while the new one runs.
        raise SystemExit(subprocess.call(arguments))
    os.execv(program, arguments)


# ------------------------------------------------------------ installing
def install(version: str, updates: Path | None = None, *, pip=None, check=None) -> int:
    """Install athina ``version`` as the update that starts from now on.
    Returns 0 when it is installed, otherwise what went wrong was said."""
    updates = updates or updates_directory()
    version = str(version).strip()
    if not _VERSION_TEXT.fullmatch(version):
        say(f"error: {version!r} is not a version of athina.")
        return 2
    bundle = bundled()
    try:
        updates.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        say(f"error: athina's folder of updates cannot be made: {describe(error)}")
        return 1
    with updates_lock(updates) as locked:
        if not locked:
            say("error: another athina is installing an update; try again when it has finished.")
            return 3
        for child in list(updates.iterdir()):
            if child.is_dir() and child.name.endswith(PARTIAL_SUFFIX):
                shutil.rmtree(child, ignore_errors=True)  # stopped installs
        name = f"{version}-{time.strftime('%Y%m%d-%H%M%S')}"
        partial = updates / (name + PARTIAL_SUFFIX)
        installed = False
        try:
            partial.mkdir(parents=True)
            code = (pip or run_pip)(version, partial)
            if code != 0:
                say(f"error: pip could not install athina {version}.")
                return int(code) or 1
            site = find_site(partial)
            if site is None:
                say(f"error: pip did not install athina {version} in athina's folder.")
                return 1
            say(f"Checking that athina {version} starts…")
            problem = (check or check_start)(site, version)
            if problem:
                say(f"error: {problem}")
                return 1
            retried(os.replace, partial, updates / name)
            installed = True
            write_record(updates, {
                "version": version,
                "folder": name,
                "site": site.relative_to(partial).as_posix(),
                "app": bundle.fingerprint,
                "app_version": bundle.version,
                "installed": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
        except Exception as error:
            say(f"error: {describe(error)}")
            if installed:  # the record could not be written: undo the rest
                shutil.rmtree(updates / name, ignore_errors=True)
            return 1
        finally:
            if not installed:
                shutil.rmtree(partial, ignore_errors=True)
    say(f"athina {version} is installed. It starts the next time athina starts.")
    return 0


def run_pip(version: str, userbase: Path) -> int:
    """pip installs ``pyathina==version``, and whichever of its requirements
    the app does not meet, in ``userbase`` (pip's ``--user`` scheme)."""
    environ = os.environ
    for name in [name for name in environ if name.upper().startswith("PIP_")]:
        if name.upper() not in PIP_KEEP:
            del environ[name]
    environ["PIP_REQUIRE_VIRTUALENV"] = "0"
    environ["PYTHONUSERBASE"] = str(userbase)
    environ.pop("PYTHONNOUSERSITE", None)
    # Python may have read the user base before: read it again. The app's
    # Python runs isolated, without user site-packages, which pip then
    # refuses to install in (this process only installs).
    import site
    import sysconfig

    site.USER_BASE = None
    site.USER_SITE = None
    site.ENABLE_USER_SITE = True
    variables = getattr(sysconfig, "_CONFIG_VARS", None)
    if isinstance(variables, dict):
        variables["userbase"] = str(userbase)
    arguments = [
        "install", "--user", "--no-input", "--disable-pip-version-check",
        "--no-warn-script-location", "--progress-bar", "raw",
        "--only-binary", ":all:", "--upgrade-strategy", "only-if-needed",
    ]
    try:
        managed = Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED"
        if managed.is_file():  # a system Python (Linux): the folder is athina's own
            arguments.append("--break-system-packages")
    except Exception:
        pass
    arguments.append(f"{PACKAGE}=={version}")
    try:
        from pip._internal.cli.main import main as pip_main
    except ImportError:
        say("error: this app has no pip, which installs updates.")
        return 1
    return int(pip_main(arguments) or 0)


def find_site(folder: Path) -> Path | None:
    """The folder pip installed athina in, within ``folder``."""
    for record in sorted(folder.rglob(f"{PACKAGE}-*.dist-info")):
        if (record.parent / PACKAGE / "__init__.py").is_file():
            return record.parent
    return None


def check_start(site: Path, version: str, *, command: list[str] | None = None) -> str:
    """Why athina would not start from ``site`` ("" when it would), as a
    new Python of the app finds (``command``: the program to run, which
    takes ``CHECK_ARGUMENT``)."""
    import subprocess

    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
    try:
        # stdout and stderr apart: Briefcase's Windows app closes the stdout
        # it was given (see keep_output_for_athina), which would close a
        # shared stderr too.
        result = subprocess.run(
            [*(command or [app_executable()]), CHECK_ARGUMENT, str(site), version],
            capture_output=True, encoding="utf-8", errors="replace", timeout=600,
            **options,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"athina {version} could not be checked: {describe(error)}"
    if result.returncode == 0:
        return ""
    said = [
        line[len(SAY_PREFIX):]
        for line in f"{result.stdout or ''}\n{result.stderr or ''}".splitlines()
        if line.startswith(SAY_PREFIX + "error: ")
    ]
    if said:
        return said[-1][len("error: "):]
    return f"athina {version} does not start (exit code {result.returncode})."


def check(site: Path, version: str) -> int:
    """``CHECK_ARGUMENT``: whether athina starts from ``site`` (in a new
    Python); says why not."""
    problem = import_problem(site, version)
    if problem:
        say(f"error: {problem}")
        return 1
    return 0


def import_problem(site: Path, version: str) -> str:
    """Why athina would not start from ``site`` ("" when it would)."""
    put_first_on_path(site)
    try:
        import pyathina
        import pyathina.main  # noqa: F401
    except Exception as error:
        return f"athina {version} does not start: {describe(error)}"
    where = Path(pyathina.__file__).resolve()
    if site.resolve() not in where.parents:
        return f"athina {version} was not installed where athina looks for it."
    found = str(getattr(pyathina, "__version__", ""))
    try:
        from packaging.version import Version

        same = Version(found) == Version(version)
    except Exception:
        same = found.strip() == version
    if not same:
        return f"athina {found or '(no version)'} was installed instead of {version}."
    return ""


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] in ([UPDATE_ARGUMENT], [CHECK_ARGUMENT]):
        keep_output_for_athina()
    if arguments[:1] == [UPDATE_ARGUMENT]:
        if len(arguments) != 2:
            say(f"error: {UPDATE_ARGUMENT} takes the version to install.")
            return 2
        return install(arguments[1])
    if arguments[:1] == [CHECK_ARGUMENT]:
        if len(arguments) != 3:
            say(f"error: {CHECK_ARGUMENT} takes a folder and a version.")
            return 2
        return check(Path(arguments[1]), arguments[2])
    return start()
