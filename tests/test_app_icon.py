"""athina's icon: the owl's sizes, and where it is set."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QSize
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from pyathina import app_icon


class AppIconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        self.app.setWindowIcon(QIcon())

    def test_every_size_is_there_and_square(self) -> None:
        icon = app_icon.application_icon()
        self.assertFalse(icon.isNull())
        for size in app_icon.SIZES:
            with self.subTest(size=size):
                image = icon.pixmap(QSize(size, size)).toImage()
                self.assertEqual((image.width(), image.height()), (size, size))
                # The slate square, opaque in the middle.
                self.assertEqual(image.pixelColor(size // 2, size - size // 6).alpha(), 255)
        self.assertEqual(sorted(icon.availableSizes(), key=QSize.width)[-1], QSize(512, 512))

    def test_set_on_athinas_windows(self) -> None:
        with patch("pyathina.updates.is_standalone", return_value=False):
            self.assertTrue(app_icon.install(self.app))
        self.assertFalse(self.app.windowIcon().isNull())

    def test_not_in_the_mac_app_where_the_dock_shows_its_own(self) -> None:
        with patch("pyathina.updates.is_standalone", return_value=True), patch(
            "pyathina.app_icon.sys.platform", "darwin"
        ):
            self.assertFalse(app_icon.install(self.app))
        self.assertTrue(self.app.windowIcon().isNull())
        # The Windows and Linux apps: their windows get it.
        with patch("pyathina.updates.is_standalone", return_value=True), patch(
            "pyathina.app_icon.sys.platform", "win32"
        ):
            self.assertTrue(app_icon.install(self.app))

    def test_the_standalone_apps_use_the_same_art(self) -> None:
        standalone = app_icon.ICON_DIR.parents[1] / "standalone" / "icons"
        if not standalone.is_dir():  # an installed athina
            self.skipTest("no standalone folder")
        for size in (16, 32, 64, 128, 256, 512):
            with self.subTest(size=size):
                self.assertEqual(
                    (standalone / f"athina-{size}.png").read_bytes(),
                    app_icon.icon_path(size).read_bytes(),
                )
        self.assertTrue((standalone / "athina.svg").is_file())
        # The Mac's and Windows' icon files hold these very pictures.
        ico, icns = (
            (standalone / name).read_bytes() for name in ("athina.ico", "athina.icns")
        )
        for size in app_icon.SIZES:
            with self.subTest(size=size):
                picture = app_icon.icon_path(size).read_bytes()
                self.assertTrue(picture in (icns if size == 512 else ico))


if __name__ == "__main__":
    unittest.main()
