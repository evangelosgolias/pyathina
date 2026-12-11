"""Run athina's tests in parallel processes (the design review's suggestion
6, 2026-12-11): ``python tests/run_parallel.py [workers]``.

The test modules are shared among the workers, the largest first, each
worker taking the next module when it is free; every worker is a fresh
``python -X faulthandler -m unittest`` with Qt offscreen, its own settings
(each process makes its own, see pyathina.settings.use_isolated_settings)
and its own autosave folder. The run passes when every module does; the
failing modules' output is printed. ``python -m unittest discover -s
tests`` still runs them one after another, as GitHub Actions does.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 900  # a module that takes longer is stopped and fails


def modules() -> list[str]:
    """Test modules, the largest first (a long module started last would
    leave the others waiting)."""
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda path: -path.stat().st_size)
    return [f"tests.{path.stem}" for path in files]


def run(module: str) -> tuple[str, int, str, float]:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("PYATHINA_SETTINGS_FILE", None)  # each process isolates itself
    with tempfile.TemporaryDirectory(prefix="pyathina-autosave-") as autosave:
        env["PYATHINA_AUTOSAVE_DIR"] = autosave
        started = time.perf_counter()
        try:
            done = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-m", "unittest", "-q", module],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT_S,
            )
            code, output = done.returncode, done.stdout + done.stderr
        except subprocess.TimeoutExpired as exc:
            code, output = -1, f"stopped after {TIMEOUT_S} s\n{exc.stdout or ''}{exc.stderr or ''}"
        return module, code, output, time.perf_counter() - started


def ran(output: str) -> int:
    for line in reversed(output.splitlines()):
        if line.startswith("Ran "):
            return int(line.split()[1])
    return 0


def main() -> int:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, min(8, (os.cpu_count() or 2) - 2))
    names = modules()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, names))
    failed = [result for result in results if result[1] != 0]
    for module, code, output, _seconds in failed:
        print(f"===== {module} (exit {code})")
        print("\n".join(output.splitlines()[-40:]))
    total = sum(ran(output) for _module, _code, output, _seconds in results)
    print(
        f"Ran {total} tests in {len(names)} modules, {workers} at a time, "
        f"in {time.perf_counter() - started:.0f} s: "
        + ("OK" if not failed else f"FAILED ({len(failed)} modules)")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
