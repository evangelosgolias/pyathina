"""Looking at a folder or a file that is remembered, typed, or named in an
experiment. Such a place may be out of reach by now: a beamtime folder whose
access has ended, a server without a network. ``pathlib`` raises then (its
``is_dir``, ``is_file``, ``exists`` and, on Windows, ``resolve``), and
athina did not start over the last folder of its Import window. Here such a
place is not there, as for ``os.path``.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath


def is_folder(path: str | Path) -> bool:
    return os.path.isdir(path)


def is_file(path: str | Path) -> bool:
    return os.path.isfile(path)


def is_there(path: str | Path) -> bool:
    return os.path.exists(path)


def write_protected(path: str | Path) -> bool:
    """Whether the file is there and its owner protected it: no permission to
    write it (on Windows its read-only attribute), or Locked in the Finder.
    Replacing it by a new file, as a save does, would pass over that."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return False
    locked = getattr(info, "st_flags", 0) & (stat.UF_IMMUTABLE | stat.SF_IMMUTABLE)
    return bool(locked) or not info.st_mode & stat.S_IWUSR


def can_make(path: str | Path) -> bool:
    """Whether a file can be made at ``path``, where none is; an empty one is
    left there. Not in a folder where files may be changed but none made: tried,
    since os.access says yes to every folder on Windows."""
    try:
        with open(path, "xb"):
            return True
    except PermissionError:
        return False


def whole_path(path: str | Path) -> Path:
    """The path from the root, its links followed where they can be."""
    path = Path(os.path.expanduser(path))
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):  # out of reach; links in a circle
        return Path(os.path.abspath(path))


def is_foreign(path: str | Path) -> bool:
    """A whole path of the other kind of system, noted by an athina there:
    ``C:/data/scan.tif`` or ``//server/share/scan.tif`` on a Mac or Linux,
    ``/Users/me/scan.tif`` on Windows."""
    of_windows = PureWindowsPath(path).is_absolute()
    if os.name == "nt":
        return not of_windows and PurePosixPath(path).is_absolute()
    return of_windows


def without_quotes(text: str) -> str:
    """A path as it was typed or pasted: the Explorer copies one in quotes."""
    text = text.strip()
    return text[1:-1] if len(text) > 2 and text[0] == text[-1] == '"' else text


def _pure(path: str | Path) -> PureWindowsPath | PurePosixPath:
    kind = PureWindowsPath if (os.name == "nt") != is_foreign(path) else PurePosixPath
    return kind(path)


def name_of(path: str | Path) -> str:
    """The last part of a path, also of one from another kind of system."""
    return _pure(path).name or str(path)


def folder_name_of(path: str | Path) -> str:
    """The name of the folder that a file lies in."""
    return _pure(path).parent.name or str(_pure(path).parent)


def path_note(path: str | Path) -> str:
    """A path as a result notes it: from the root, but a foreign one as it
    stands. (It got the folder athina was started from, or a drive, before
    it: a file that never was.)"""
    return str(path) if is_foreign(path) else str(whole_path(path))


def same_file(first: str | Path, second: str | Path) -> bool:
    """Whether both paths lead to one file, which is there."""
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False
