"""Which version of an experiment file this athina last saw.

Two athinas can have one experiment open: two computers and a cloud drive, a
colleague and a share. Each save writes a new random id into the file
(project_io), so that a version another athina saved meanwhile is told from
the one read or written here, whatever a cloud drive or a copy did to the
file's dates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import h5py

from pyathina import cloud_files
from pyathina.project_io import SAVE_ID, _attr_text

# Some drives keep times to two seconds, or round those of a synced file.
_SAME_TIME_NS = 2_000_000_000


@dataclass(frozen=True)
class FileVersion:
    """``save_id`` is "" for a file without one (an older athina's), None
    when it is not known: the file could not be read, or is online only
    (reading it would download it)."""

    save_id: str | None
    size: int
    mtime_ns: int

    @classmethod
    def from_note(cls, note) -> FileVersion | None:
        """A version noted as a dictionary (beside a recovery copy)."""
        try:
            return cls(note["save_id"], int(note["size"]), int(note["mtime_ns"]))
        except (TypeError, KeyError, ValueError):
            return None


def file_version(path: str | Path) -> FileVersion | None:
    """The version that is there now; None without a file."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return None
    save_id = None
    if not cloud_files.is_online_only(path):
        try:
            with h5py.File(path, "r") as h5:
                save_id = _attr_text(h5.attrs.get(SAVE_ID, ""))
        except (OSError, ValueError, KeyError):
            pass
    return FileVersion(save_id, info.st_size, info.st_mtime_ns)


def is_another_version(path: str | Path, seen: FileVersion) -> bool:
    """Whether the file is another version than the one last seen here."""
    now = file_version(path)
    if now is None:
        return False
    same_size = now.size == seen.size
    unchanged = same_size and abs(now.mtime_ns - seen.mtime_ns) <= _SAME_TIME_NS
    if cloud_files.is_online_only(path):
        return not unchanged
    if now.save_id and seen.save_id is not None:
        return now.save_id != seen.save_id
    if now.save_id == "" and seen.save_id:  # saved by an older athina
        return not unchanged
    return not same_size  # without ids: a sync may have changed the time alone
