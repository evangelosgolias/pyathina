"""Build athina's standalone app with Briefcase.

    python3.13 standalone/build_app.py [--work-dir DIR] [--identity ID [--notarize]]

Everything is built in a work folder outside the repository (by default
``~/Library/Caches/pyathina-standalone`` on macOS, ``%LOCALAPPDATA%`` on
Windows, ``~/.cache`` on Linux): a synced folder such as OneDrive adds file
attributes that code signing refuses, and would upload the whole app.

1. A build environment with Briefcase (``<work>/venv``), made with the
   Python that runs this script: the app comes with that Python.
2. A wheel of athina from this repository (``<work>/wheel``). Its
   requirements come at the versions in ``constraints.txt``: those athina's
   tests run with (``pin_requirements.py`` writes it).
3. ``briefcase create``, ``build`` and ``package`` in ``<work>/project`` (a
   copy of this folder's Briefcase project): the app in
   ``<work>/project/build/athina/<platform>/…`` and what to hand out (macOS:
   a disk image) in ``<work>/project/dist``.

On macOS the app is signed ad hoc unless ``--identity`` names a Developer
ID: such an app runs on this Mac, and on others once Gatekeeper is told to
open it (see the manual's page on the standalone app). Briefcase downloads
what it needs the first time (its app template, a Python for the app and
the app's requirements) and keeps it for later builds.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

BRIEFCASE = "briefcase==0.4.7"
PIP = "pip>=24.1"  # --progress-bar raw, which athina's update window reads
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# What the Briefcase project is made of (copied to the work folder).
PROJECT_FILES = ("pyproject.toml", "constraints.txt")
PROJECT_FOLDERS = ("src", "icons")


def athina_version() -> str:
    text = (ROOT / "pyathina" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text, re.MULTILINE)
    if match is None:
        raise SystemExit("No __version__ in pyathina/__init__.py.")
    return match.group(1)


def target() -> list[str]:
    """Briefcase's platform and output format for this computer."""
    if sys.platform == "darwin":
        return ["macOS", "app"]
    if os.name == "nt":
        return ["windows", "app"]
    return ["linux", "system"]


def default_work_directory() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "pyathina-standalone"


def build_python(work: Path) -> Path:
    """The build environment's Python, with Briefcase installed."""
    folder = work / "venv"
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        print(f"Making the build environment in {folder}…")
        venv.EnvBuilder(with_pip=True, clear=True).create(folder)
    subprocess.run(
        [python, "-m", "pip", "install", "--disable-pip-version-check", "-q", BRIEFCASE],
        check=True,
    )
    return python


def build_wheel(python: Path, work: Path) -> Path:
    """A wheel of athina, built from a clean copy of the repository's
    package (no build folders left in the repository)."""
    out = work / "wheel"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / "pyathina"
        source.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(ROOT / name, source / name)
        shutil.copytree(
            ROOT / "pyathina", source / "pyathina",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
        subprocess.run(
            [python, "-m", "pip", "wheel", "--no-deps", "--disable-pip-version-check",
             "-q", "-w", out, source],
            check=True,
        )
    wheels = sorted(out.glob("pyathina-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected one athina wheel in {out}, found {len(wheels)}.")
    return wheels[0]


def copy_project(work: Path) -> Path:
    """This folder's Briefcase project, copied fresh to the work folder
    (Briefcase's downloads and earlier builds stay)."""
    project = work / "project"
    project.mkdir(parents=True, exist_ok=True)
    for name in PROJECT_FILES:
        shutil.copy2(HERE / name, project / name)
    shutil.copy2(ROOT / "LICENSE", project / "LICENSE")
    for name in PROJECT_FOLDERS:
        shutil.rmtree(project / name, ignore_errors=True)
        shutil.copytree(
            HERE / name, project / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
    shutil.rmtree(project / "build" / "athina", ignore_errors=True)  # a fresh app
    shutil.rmtree(project / "dist", ignore_errors=True)
    return project


def main() -> int:
    parser = argparse.ArgumentParser(description="Build athina's standalone app.")
    parser.add_argument("--work-dir", type=Path, default=default_work_directory(),
                        help="where to build (default: %(default)s)")
    parser.add_argument("--identity", help="code signing identity (default on macOS: ad hoc)")
    parser.add_argument("--notarize", action="store_true",
                        help="macOS: notarize the app signed with --identity")
    options = parser.parse_args()
    work = options.work_dir.expanduser().resolve()
    if ROOT in work.parents or work == ROOT:
        raise SystemExit("Build outside the repository (see --work-dir).")
    if not (HERE / "constraints.txt").is_file():
        raise SystemExit("constraints.txt is missing: run pin_requirements.py first.")
    version = athina_version()
    platform, output = target()
    print(f"athina {version} for {platform}, with Python {sys.version.split()[0]}, in {work}")
    work.mkdir(parents=True, exist_ok=True)
    python = build_python(work)
    wheel = build_wheel(python, work)
    project = copy_project(work)
    overrides = [
        "-C", f"version='{version}'",
        "-C", f"requires=['pyathina @ {wheel.as_uri()}', '{PIP}']",
        "-C", f"requirement_installer_args=['--constraint', '{project / 'constraints.txt'}']",
    ]
    signing: list[str] = []
    if platform == "macOS":
        if options.identity:
            signing = ["--identity", options.identity]
            if not options.notarize:
                signing.append("--no-notarize")
        else:
            signing = ["--adhoc-sign"]
    elif options.identity:
        signing = ["--identity", options.identity]

    def briefcase(command: str, *extra: str) -> None:
        subprocess.run(
            [python, "-m", "briefcase", command, platform, output, "--no-input",
             *overrides, *extra],
            cwd=project, check=True,
        )

    briefcase("create")
    briefcase("build")
    briefcase("package", *signing)
    apps = sorted((project / "build" / "athina").glob("*/*/*.app"))
    print("The app:", *apps, sep="\n  ")
    print("To hand out:", *sorted((project / "dist").glob("*")), sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
