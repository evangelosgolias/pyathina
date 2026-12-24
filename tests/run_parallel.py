"""Run athina's tests in parallel processes (the design review's suggestion
6, 2026-12-11): ``python tests/run_parallel.py [-j N] [--timeout S]
[module ...]``.

The test modules (all of them, or those named, as ``tests.test_4d``) are
shared among the workers, the largest first, each worker taking the next
module when it is free. Every module runs in a fresh ``python -X
faulthandler`` process with Qt offscreen and its own settings file and
autosave folder, in the state athina's windows put a process in (see
:func:`run_module`). The run passes when every module does; the failing
modules' whole output is printed.

``python -m unittest discover -s tests``, which GitHub Actions runs on
Linux, stays the reference: there all modules share one process, whose state
the modules before change for the ones after. On Windows it runs this.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # no SIGKILL on Windows
TIMEOUT_S = 900  # a module that takes longer is stopped and fails
# In the child: run one module, as run_module says.
BOOTSTRAP = "import sys; from tests.run_parallel import run_module; sys.exit(run_module(sys.argv[1]))"

_APP = None  # the child's QApplication, kept until the process ends


def run_module(name: str) -> int:
    """Run one test module in this process, in the state athina's windows
    put a process in, as ``unittest discover`` runs the modules after its
    first MainWindow: garbage collected in the GUI thread only
    (:mod:`pyathina.qt_gc`) and a cast of complex values to real ones an
    error (:func:`pyathina.complex_data.install_cast_guard`), set once the
    run has started, since unittest resets the warning filters then.
    Returns the exit code."""
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from pyathina import complex_data, qt_gc

    if (seconds := float(os.environ.get("ATHINA_TEST_TIMEOUT", 0))) > 30:
        import faulthandler

        # Before it is stopped from outside: where it hangs (on Windows nothing else says it).
        faulthandler.dump_traceback_later(seconds - 15)

    _APP = QApplication.instance() or QApplication([])  # as MainWindowTestCase
    qt_gc.install()

    class Result(unittest.TextTestResult):
        def startTestRun(self) -> None:
            super().startTestRun()
            complex_data.install_cast_guard()

    class Runner(unittest.TextTestRunner):
        resultclass = Result

    program = unittest.main(
        module=None, argv=["unittest", "-q", name], testRunner=Runner, exit=False
    )
    return 0 if program.result.wasSuccessful() else 1


def modules() -> list[str]:
    """Test modules, as ``unittest discover`` finds them (``test*.py``), the
    largest first (a long module started last would leave the others
    waiting)."""
    files = sorted((ROOT / "tests").glob("test*.py"), key=lambda path: -path.stat().st_size)
    return [f"tests.{path.stem}" for path in files]


class Runs:
    """The module processes running, so that an interrupted run can stop
    them (each has a session of its own, so Ctrl-C does not reach it)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.processes: set[subprocess.Popen] = set()
        self.stopped = threading.Event()

    def stop_all(self) -> None:
        self.stopped.set()
        with self.lock:
            for process in self.processes:
                _signal_group(process, KILL)


def _signal_group(process: subprocess.Popen, number: int) -> None:
    if not hasattr(os, "killpg"):  # Windows: no groups, no signals
        process.kill()
        return
    try:
        os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        pass


def run(
    module: str, runs: Runs, timeout: float, platform: str = "offscreen"
) -> tuple[str, int | None, str, float]:
    """``(module, exit code, output, seconds)``; the exit code is None for
    a module stopped (timed out or interrupted)."""
    if runs.stopped.is_set():
        return module, None, "not run: interrupted", 0.0
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = platform
    env["ATHINA_TEST_TIMEOUT"] = str(timeout)
    if os.name == "nt":
        # Offscreen Qt has no fonts there by itself: every letter is a box.
        env.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    with tempfile.TemporaryDirectory(prefix="pyathina-test-") as folder:
        # Each module its own settings: a module that does not isolate
        # itself (in discover, another module's import did) never reaches
        # the real ones.
        env["PYATHINA_SETTINGS_FILE"] = os.path.join(folder, "settings.ini")
        env["PYATHINA_AUTOSAVE_DIR"] = os.path.join(folder, "autosave")
        started = time.perf_counter()
        process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-c", BOOTSTRAP, module],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        with runs.lock:
            runs.processes.add(process)
        note = ""
        try:
            output, _ = process.communicate(timeout=timeout)
            code: int | None = process.returncode
        except subprocess.TimeoutExpired:
            # SIGABRT first: faulthandler prints where every thread was.
            _signal_group(process, signal.SIGABRT)
            try:
                output, _ = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                _signal_group(process, KILL)
                output, _ = process.communicate()
            code, note = None, f"\nstopped after {timeout:.0f} s"
        finally:
            with runs.lock:
                runs.processes.discard(process)
        if runs.stopped.is_set() and code is not None and code < 0:
            code, note = None, "\nstopped: interrupted"
        text = output.decode("utf-8", errors="replace").replace("\r\n", "\n") + note
        return module, code, text, time.perf_counter() - started


def ran(output: str) -> int:
    for line in reversed(output.splitlines()):
        if line.startswith("Ran "):
            return int(line.split()[1])
    return 0


def passed_before_exit(output: str) -> bool:
    """Whether the tests passed ("OK" after "Ran N tests"), so that a
    crash came at the exit of the process."""
    lines = output.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("Ran "):
            return any(re.match(r"OK( \(.*\))?$", rest.strip()) for rest in lines[index + 1:])
    return False


def describe(code: int | None, output: str) -> str:
    if code is None:
        return "stopped"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        if passed_before_exit(output):
            return f"crashed at exit ({name}) after its tests passed"
        return f"crashed ({name})"
    return f"exit {code}"


def show_on_github(module: str, code: int | None, output: str) -> None:
    """On GitHub Actions: a failing module on the page of the run too (an
    annotation), which anyone can read; its log takes a sign-in."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    lines = [line for line in output.splitlines() if line.strip() and not line.startswith("This plugin does not support")]
    text = "\n".join(lines)[-3800:]  # GitHub keeps 4096 characters of it
    for character, written in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
        text = text.replace(character, written)
    print(f"::error title={module} {describe(code, output)}::{text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="test modules, as tests.test_4d (default: all)")
    parser.add_argument(
        "-j", "--jobs", type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 2)),
        help="modules run at a time",
    )
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds a module may take")
    parser.add_argument(
        "--platform", default="offscreen",
        help="Qt's platform (default: offscreen; the system's own, as windows, shows every window)",
    )
    options = parser.parse_args(argv)
    names = options.modules or modules()
    runs = Runs()
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=max(1, options.jobs))
    try:
        results = list(pool.map(lambda name: run(name, runs, options.timeout, options.platform), names))
    except KeyboardInterrupt:
        runs.stop_all()
        pool.shutdown(wait=True, cancel_futures=True)
        print("Interrupted: the modules running were stopped.")
        return 130
    pool.shutdown()
    failed = [result for result in results if result[1] != 0]
    for module, code, output, _seconds in failed:
        print(f"===== {module}: {describe(code, output)}")
        print(output.rstrip())
        show_on_github(module, code, output)
    total = sum(ran(output) for _module, _code, output, _seconds in results)
    print(
        f"Ran {total} tests in {len(names)} modules, {options.jobs} at a time, "
        f"in {time.perf_counter() - started:.0f} s: "
        + ("OK" if not failed else f"FAILED ({len(failed)} modules)")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
