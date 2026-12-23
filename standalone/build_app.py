"""Build athina's standalone app with Briefcase.

    python3.13 standalone/build_app.py [--work-dir DIR] [--dist DIR] [--identity ID [--notarize]]

The app comes with the Python that runs this script:

* macOS and Windows: run it with Python 3.13 (Briefcase puts a Python of
  that version in the app). macOS gives the app and a disk image (.dmg),
  Windows the app and an installer (.msi).
* Linux: run it with the system Python, ``/usr/bin/python3``, which a
  system package uses. It gives a package for the distribution it runs on
  (a .deb on Debian and Ubuntu), which names the system libraries Qt needs
  (``pyproject.toml``). Briefcase wants them installed where it builds, with
  a compiler and Python's headers; on Debian and Ubuntu::

      sudo apt install git python3-dev python3-venv build-essential \\
          dpkg-dev $(python3 standalone/build_app.py --linux-requires)

Everything is built in a work folder outside the repository (by default
``~/Library/Caches/pyathina-standalone`` on macOS, ``%LOCALAPPDATA%`` on
Windows, ``~/.cache`` on Linux): a synced folder such as OneDrive adds file
attributes that code signing refuses, and would upload the whole app.

1. A build environment with Briefcase (``<work>/venv``).
2. A wheel of athina from this repository (``<work>/wheel``). Its
   requirements, and IPython for its console, come at the versions in
   ``constraints.txt``: those athina's tests run with (``pin_requirements.py``
   writes it).
3. ``briefcase create``, ``build`` and ``package`` in ``<work>/project`` (a
   copy of this folder's Briefcase project): the app in
   ``<work>/project/build/athina/…`` and what to hand out in
   ``<work>/project/dist`` (copied to ``--dist`` when it is given, which may
   be in the repository: continuous integration keeps it from there).

Without ``--identity`` nothing is signed for real: on macOS the app is
signed ad hoc (it runs on this Mac, and on others once Gatekeeper is told to
open it; see the manual's page on the standalone app), and Windows and Linux
packages are not signed. ``--identity`` is a Developer ID on macOS, a
certificate's SHA-1 thumbprint on Windows and a GPG key on Linux. Briefcase
downloads what it needs the first time (its app template, a Python for the
app on macOS and Windows, the app's requirements) and keeps it for later
builds.
"""

from __future__ import annotations

import argparse
import json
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
# A Linux system package must come with a changelog: athina's What's New.
CHANGELOG = ROOT / "docs" / "whats_new.rst"
SYSTEM_PYTHON = Path("/usr/bin/python3")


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


def check_apple_silicon(machine: str) -> None:
    """The app is made for Macs with Apple silicon only (on an Intel Mac
    Briefcase would stop at OpenCV, whose wheels there need macOS 14)."""
    if machine != "arm64":
        raise SystemExit(
            "The app is made for Macs with Apple silicon only: install athina "
            "with pip on this Mac."
        )


def app_python(platform: str) -> str:
    """The Python the app comes with: on Linux the system's, which runs this
    script; on macOS and Windows Briefcase's own release of the same 3.x."""
    if platform == "linux":
        return sys.version.split()[0]
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def linux_requires(vendor_base: str = "debian") -> list[str]:
    """The system packages the Linux app needs (pyproject.toml)."""
    import tomllib

    with open(HERE / "pyproject.toml", "rb") as file:
        settings = tomllib.load(file)
    app = settings["tool"]["briefcase"]["app"]["athina"]
    system = app.get("linux", {}).get("system", {})
    return list(system.get(vendor_base, {}).get("system_runtime_requires", []))


def console_requirements() -> list[str]:
    """What the console in IPython needs: athina's extra ``ipython``."""
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as file:
        return tomllib.load(file)["project"]["optional-dependencies"]["ipython"]


def check_linux_python() -> None:
    """A Linux system package runs on the system Python, which must run
    this script (Briefcase checks it too, less plainly)."""
    try:
        system = subprocess.run(
            [SYSTEM_PYTHON, "-c", "import sys; print(sys.version)"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit(f"{SYSTEM_PYTHON} is missing: Linux packages use the system Python.") from None
    if system != sys.version:
        raise SystemExit(
            f"Run this script with the system Python ({SYSTEM_PYTHON}, {system.split()[0]}), "
            f"not {sys.executable} ({sys.version.split()[0]}): a Linux package uses it."
        )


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
    shutil.copy2(CHANGELOG, project / "CHANGELOG.rst")
    for name in PROJECT_FOLDERS:
        shutil.rmtree(project / name, ignore_errors=True)
        shutil.copytree(
            HERE / name, project / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
    shutil.rmtree(project / "build" / "athina", ignore_errors=True)  # a fresh app
    shutil.rmtree(project / "dist", ignore_errors=True)
    return project


def toml_list(*items: str) -> str:
    """A TOML list of strings (JSON's quoting is TOML's: Windows paths keep
    their backslashes)."""
    return "[" + ", ".join(json.dumps(item) for item in items) + "]"


def signing_options(platform: str, identity: str | None, notarize: bool) -> list[str]:
    if platform == "macOS":
        if not identity:
            return ["--adhoc-sign"]
        return ["--identity", identity] + ([] if notarize else ["--no-notarize"])
    # Windows: a certificate's SHA-1 thumbprint; Linux: a GPG key. Without
    # one the package is not signed (and Briefcase does not ask).
    return ["--identity", identity] if identity else ["--adhoc-sign"]


def main() -> int:
    # Each line at once, so that in a log (CI) this script's lines come in
    # order with what Briefcase and pip print, not all at the end.
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Build athina's standalone app.")
    parser.add_argument("--work-dir", type=Path, default=default_work_directory(),
                        help="where to build (default: %(default)s)")
    parser.add_argument("--dist", type=Path,
                        help="also copy what to hand out (disk image, installer, package) here")
    parser.add_argument("--identity",
                        help="signing identity: a Developer ID (macOS), a certificate's SHA-1 "
                             "thumbprint (Windows) or a GPG key (Linux); default: not signed "
                             "(ad hoc on macOS)")
    parser.add_argument("--notarize", action="store_true",
                        help="macOS: notarize the app signed with --identity")
    parser.add_argument("--linux-requires", action="store_true",
                        help="print the system packages the Linux app needs (Debian, Ubuntu) and stop")
    options = parser.parse_args()
    if options.linux_requires:
        print(" ".join(linux_requires()))
        return 0
    work = options.work_dir.expanduser().resolve()
    if ROOT in work.parents or work == ROOT:
        raise SystemExit("Build outside the repository (see --work-dir).")
    if not (HERE / "constraints.txt").is_file():
        raise SystemExit("constraints.txt is missing: run pin_requirements.py first.")
    version = athina_version()
    platform, output = target()
    if platform == "linux":
        check_linux_python()
    if platform == "macOS":
        check_apple_silicon(os.uname().machine)
    print(f"athina {version} for {platform}, with Python {app_python(platform)}, in {work}")
    work.mkdir(parents=True, exist_ok=True)
    python = build_python(work)
    wheel = build_wheel(python, work)
    project = copy_project(work)
    overrides = [
        "-C", f"version={json.dumps(version)}",
        # The wheel as a path (Briefcase's Linux build copies local files
        # into the package's build folder before installing them); so the
        # extra by the names of its packages, not as wheel[ipython].
        "-C", f"requires={toml_list(str(wheel), PIP, *console_requirements())}",
        "-C", "requirement_installer_args=" + toml_list(
            "--constraint", str(project / "constraints.txt"), "--only-binary", ":all:",
        ),
    ]
    signing = signing_options(platform, options.identity, options.notarize)

    def briefcase(command: str, *extra: str) -> None:
        subprocess.run(
            [python, "-m", "briefcase", command, platform, output, "--no-input",
             *overrides, *extra],
            cwd=project, check=True,
        )

    briefcase("create")
    briefcase("build")
    briefcase("package", *signing)
    handed_out = sorted(path for path in (project / "dist").glob("*") if path.is_file())
    print("The app is in", project / "build" / "athina")
    print("To hand out:", *handed_out, sep="\n  ")
    if options.dist is not None:
        options.dist.mkdir(parents=True, exist_ok=True)
        for path in handed_out:
            shutil.copy2(path, options.dist / path.name)
        print("Copied to", options.dist.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
