"""Single entry point for persistent user settings.

Set ``PYATHINA_SETTINGS_FILE`` to store settings in an INI file instead of
the platform's native user preferences. The test suite uses this so it never
touches a developer's real pyAthina settings.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

from PyQt6.QtCore import QSettings

SETTINGS_FILE_ENV = "PYATHINA_SETTINGS_FILE"
ORGANIZATION = "pyAthina"
APPLICATION = "pyAthina"


def app_settings() -> QSettings:
    """Return the QSettings store used by every pyAthina component."""
    path = os.environ.get(SETTINGS_FILE_ENV)
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings(ORGANIZATION, APPLICATION)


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
