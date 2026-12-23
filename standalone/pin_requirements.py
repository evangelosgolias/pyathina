"""Write constraints.txt: athina's requirements (with those of its console in
IPython, the extra ``ipython``), and theirs, at the versions
installed in the Python that runs this script (the one athina's tests run
in), so that the standalone app comes with what was tested.

    .venv/bin/python standalone/pin_requirements.py

build_app.py hands the file to pip when it installs the app's requirements.
Updates installed later keep these versions unless a newer athina needs
others.
"""

from __future__ import annotations

import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def closure(requirements: list[str]) -> dict[str, str]:
    """Every distribution ``requirements`` need (without extras), with the
    version installed here."""
    pins: dict[str, str] = {}
    todo: list[str | None] = [None]
    while todo:
        name = todo.pop()
        texts = requirements if name is None else metadata.distribution(name).requires
        for text in texts or []:
            requirement = Requirement(text)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            key = canonicalize_name(requirement.name)
            if key in pins:
                continue
            try:
                pins[key] = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                raise SystemExit(f"{requirement.name} is not installed here.") from None
            todo.append(requirement.name)
    return pins


def main() -> int:
    with open(ROOT / "pyproject.toml", "rb") as file:
        project = tomllib.load(file)["project"]
    pins = closure(project["dependencies"] + project["optional-dependencies"]["ipython"])
    lines = [
        "# The versions of athina's requirements the standalone app comes with:",
        "# those athina's tests ran with. Written by pin_requirements.py.",
        *(f"{name}=={version}" for name, version in sorted(pins.items())),
    ]
    (HERE / "constraints.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(pins)} requirements pinned in {HERE / 'constraints.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
