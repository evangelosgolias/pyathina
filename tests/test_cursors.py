"""The wait, busy and four-way cursors on macOS: made from Qt's pictures
without their colour profile. With the profile, Qt 6.11 handed CoreGraphics
a colour space it had already released, and athina crashed (EXC_BREAKPOINT
in CGColorSpaceGetType) when it showed the wait cursor, as Shift+F (FFT)
does."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from unittest import mock

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColorSpace, QImage
from PyQt6.QtWidgets import QApplication

from pyathina import cursors

PACKAGE = Path(cursors.__file__).resolve().parent


def profiled_picture() -> QImage:
    """A 16 x 16 picture with a colour profile, opaque and transparent
    pixels (which a pixmap keeps exactly)."""
    image = QImage(16, 16, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    for x in range(16):
        image.setPixel(x, x, 0xFF000000)
        image.setPixel(15 - x, x, 0xFFFFFFFF)
    image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.DisplayP3))
    return image


class CursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        cursors._made.clear()
        self.addCleanup(cursors._made.clear)

    def test_a_cursor_from_a_picture_has_no_colour_profile(self) -> None:
        picture = profiled_picture()
        cursor = cursors.cursor_from_picture(picture, (8, 8))
        self.assertEqual(cursor.shape(), Qt.CursorShape.BitmapCursor)
        self.assertEqual(cursor.hotSpot(), QPoint(8, 8))
        shown = cursor.pixmap().toImage()
        self.assertFalse(shown.colorSpace().isValid())
        expected = picture.convertToFormat(QImage.Format.Format_ARGB32)
        shown = shown.convertToFormat(QImage.Format.Format_ARGB32)
        self.assertEqual(
            [shown.pixel(x, y) for y in range(16) for x in range(16)],
            [expected.pixel(x, y) for y in range(16) for x in range(16)],
        )
        # The picture itself keeps its profile.
        self.assertTrue(picture.colorSpace().isValid())

    def test_on_macos_the_three_picture_cursors_are_made_without_profile(self) -> None:
        with mock.patch.object(cursors, "_platform", return_value="cocoa"), \
                mock.patch.object(cursors, "_picture", side_effect=lambda _path: profiled_picture()):
            for shape, hot_spot in (
                (Qt.CursorShape.WaitCursor, QPoint(0, 0)),
                (Qt.CursorShape.BusyCursor, QPoint(0, 0)),
                (Qt.CursorShape.SizeAllCursor, QPoint(8, 8)),
            ):
                with self.subTest(shape=shape.name):
                    cursor = cursors.safe_cursor(shape)
                    self.assertEqual(cursor.shape(), Qt.CursorShape.BitmapCursor)
                    self.assertEqual(cursor.hotSpot(), hot_spot)
                    self.assertFalse(cursor.pixmap().toImage().colorSpace().isValid())
            self.assertEqual(cursors.wait_cursor().shape(), Qt.CursorShape.BitmapCursor)
            # The other cursors are Qt's own (native, or bitmaps without a profile).
            for shape in (Qt.CursorShape.ArrowCursor, Qt.CursorShape.CrossCursor, Qt.CursorShape.SizeVerCursor):
                self.assertEqual(cursors.safe_cursor(shape).shape(), shape)

    def test_without_the_picture_or_on_other_systems_qt_makes_the_cursor(self) -> None:
        with mock.patch.object(cursors, "_platform", return_value="cocoa"), \
                mock.patch.object(cursors, "_picture", return_value=QImage()):
            self.assertEqual(cursors.wait_cursor().shape(), Qt.CursorShape.WaitCursor)
        cursors._made.clear()
        for platform in ("windows", "xcb", "offscreen"):
            with self.subTest(platform=platform), mock.patch.object(cursors, "_platform", return_value=platform):
                self.assertEqual(cursors.wait_cursor().shape(), Qt.CursorShape.WaitCursor)
                self.assertEqual(
                    cursors.safe_cursor(Qt.CursorShape.SizeAllCursor).shape(), Qt.CursorShape.SizeAllCursor
                )

    def test_athina_shows_these_cursors_only_through_safe_cursor(self) -> None:
        # The wait cursor of the FFT (Shift+F) and six other operations,
        # and the four-way cursor over a drawn shape, were Qt's own.
        pattern = re.compile(r"CursorShape\.(WaitCursor|BusyCursor|SizeAllCursor)")
        found = []
        for path in sorted(PACKAGE.glob("*.py")):
            if path.name == "cursors.py":
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for match in pattern.finditer(line):
                    if not line[: match.start()].rstrip().endswith("safe_cursor(Qt."):
                        found.append(f"{path.name}:{number}: {line.strip()}")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
