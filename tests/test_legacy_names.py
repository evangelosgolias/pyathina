"""Settings and folders saved under the old name pyAthina carry over."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QSettings

from pyathina.settings import (
    migrate_legacy_folder,
    migrate_legacy_settings,
)


def _ini(path: Path) -> QSettings:
    return QSettings(str(path), QSettings.Format.IniFormat)


class LegacySettingsTests(unittest.TestCase):
    def test_settings_are_copied_only_into_an_empty_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            old = _ini(Path(directory) / "old.ini")
            old.setValue("loader/root_path", "/data")
            old.setValue("shortcuts/fft", "Shift+F")
            old.sync()
            new = _ini(Path(directory) / "new.ini")

            self.assertEqual(migrate_legacy_settings(new, old), 2)
            self.assertEqual(new.value("loader/root_path"), "/data")
            self.assertEqual(new.value("shortcuts/fft"), "Shift+F")

            # Settings already there are never overwritten.
            old.setValue("loader/root_path", "/elsewhere")
            self.assertEqual(migrate_legacy_settings(new, old), 0)
            self.assertEqual(new.value("loader/root_path"), "/data")

    def test_isolated_test_settings_are_left_alone(self) -> None:
        self.assertEqual(migrate_legacy_settings(), 0)


class LegacyFolderTests(unittest.TestCase):
    def test_folder_moves_to_the_new_name_once(self) -> None:
        # Names that differ in more than case, so it behaves the same on
        # every file system.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "legacy" / "autosave").mkdir(parents=True)
            (root / "legacy" / "autosave" / "copy.h5").write_bytes(b"1")
            target = root / "current" / "autosave"

            self.assertTrue(
                migrate_legacy_folder(target, name="current", legacy_name="legacy")
            )
            self.assertTrue((target / "copy.h5").exists())
            self.assertFalse((root / "legacy").exists())
            # Nothing left to move; an existing new folder is never replaced.
            self.assertFalse(
                migrate_legacy_folder(target, name="current", legacy_name="legacy")
            )

    def test_old_autosaves_are_found_under_the_new_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyAthina" / "autosave").mkdir(parents=True)
            (root / "pyAthina" / "autosave" / "copy.h5").write_bytes(b"1")

            migrate_legacy_folder(root / "pyathina" / "autosave")

            # Moved (Linux), or one folder already (macOS, Windows).
            self.assertTrue((root / "pyathina" / "autosave" / "copy.h5").exists())

    def test_paths_without_the_name_are_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(migrate_legacy_folder(Path(directory) / "logs"))
            self.assertFalse(migrate_legacy_folder(Path(directory) / "pyathina"))


if __name__ == "__main__":
    unittest.main()
