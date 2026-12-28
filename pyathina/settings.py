"""Single entry point for persistent user settings.

Set ``PYATHINA_SETTINGS_FILE`` to store settings in an INI file instead of
the platform's native user preferences. The test suite uses this so it never
touches a developer's real athina settings.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

from PyQt6.QtCore import QSettings

SETTINGS_FILE_ENV = "PYATHINA_SETTINGS_FILE"
ORGANIZATION = "pyathina"
APPLICATION = "pyathina"
# The name before 1.9. Where names ignore case (macOS, Windows) its
# settings and folders are the same as the new ones; on Linux they are
# moved once at start (migrate_legacy_names).
LEGACY_NAME = "pyAthina"


def app_settings() -> QSettings:
    """Return the QSettings store used by every athina component."""
    path = os.environ.get(SETTINGS_FILE_ENV)
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings(ORGANIZATION, APPLICATION)


def kept_or_usual(kept, usual):
    """What a dialog has kept in the settings, where it is of the kind of the
    usual value; else this one. (A damaged or hand-edited file can say
    anything, NaN and infinity too: no number of a dialog is so large.)"""
    if isinstance(usual, bool) or not isinstance(usual, (int, float)):
        return kept if isinstance(kept, type(usual)) else usual
    is_number = isinstance(kept, (int, float)) and not isinstance(kept, bool) and abs(kept) < 1e9
    return type(usual)(kept) if is_number else usual


def use_isolated_settings() -> str:
    """Redirect settings to a temporary INI file for this process.

    Idempotent; the temporary directory is removed at interpreter exit.
    """
    existing = os.environ.get(SETTINGS_FILE_ENV)
    if existing:
        return existing
    directory = tempfile.mkdtemp(prefix="pyathina-settings-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    path = os.path.join(directory, "settings.ini")
    os.environ[SETTINGS_FILE_ENV] = path
    return path


def migrate_legacy_settings(
    new: QSettings | None = None,
    old: QSettings | None = None,
) -> int:
    """Copy the settings saved under the old name (pyAthina) when there are
    none under pyathina yet; returns the number of keys copied.

    Only Linux tells the two names apart: elsewhere they are one store,
    which already has the keys, so nothing is copied.
    """
    if new is None:
        if os.environ.get(SETTINGS_FILE_ENV):
            return 0  # isolated settings (tests): nothing to carry over
        new = QSettings(ORGANIZATION, APPLICATION)
    if old is None:
        old = QSettings(LEGACY_NAME, LEGACY_NAME)
    keys = old.allKeys()
    if new.allKeys() or not keys:
        return 0
    for key in keys:
        new.setValue(key, old.value(key))
    new.sync()
    return len(keys)


def migrate_legacy_folder(
    path: str | Path,
    *,
    name: str = APPLICATION,
    legacy_name: str = LEGACY_NAME,
) -> bool:
    """Rename the folder left under the old name to its new one.

    ``path`` is a folder below the new name, such as
    ``~/.local/share/pyathina/autosave``: its last ``name`` component is
    the folder to look for under ``legacy_name`` beside it. Moves only when
    the new folder does not exist yet, so where names ignore case (one
    folder) nothing moves. True when it moved.
    """
    parts = Path(path).parts
    if name not in parts:
        return False
    index = len(parts) - 1 - parts[::-1].index(name)
    new_root = Path(*parts[: index + 1])
    old_root = new_root.with_name(legacy_name)
    if new_root.exists() or not old_root.is_dir():
        return False
    try:
        old_root.rename(new_root)
    except OSError:
        return False
    return True


def migrate_legacy_names() -> None:
    """At start: carry settings, autosaves and logs saved under the old
    name pyAthina over to pyathina (needed on Linux only)."""
    from pyathina.autosave import autosave_directory
    from pyathina.diagnostics import default_log_directory

    migrate_legacy_settings()
    for folder in (autosave_directory(), default_log_directory()):
        migrate_legacy_folder(folder)
