from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QRect, QSize
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMainWindow, QWidget

from pyathina.window_placement import (
    free_rect_near,
    install_dialog_placement,
    place_beside,
    show_remembered,
)


class FreeSpotTests(unittest.TestCase):
    def test_prefers_the_right_side_of_the_anchor(self) -> None:
        available = QRect(0, 0, 1600, 1000)
        anchor = QRect(10, 10, 400, 600)
        rect = free_rect_near(anchor, QSize(300, 300), available, [])
        self.assertEqual(rect.left(), anchor.right() + 12)
        self.assertEqual(rect.top(), anchor.top())

    def test_skips_occupied_spots(self) -> None:
        available = QRect(0, 0, 1600, 1000)
        anchor = QRect(10, 10, 400, 600)
        taken = QRect(anchor.right() + 12, anchor.top(), 300, 300)
        rect = free_rect_near(anchor, QSize(300, 300), available, [taken])
        self.assertFalse(rect.intersects(taken))
        self.assertFalse(rect.intersects(anchor))
        self.assertTrue(available.contains(rect))

    def test_full_screen_stays_beside_anchor_without_covering_it(self) -> None:
        available = QRect(0, 0, 900, 700)
        anchor = QRect(0, 0, 400, 700)
        occupied = [QRect(412, 0, 488, 700)]
        rect = free_rect_near(anchor, QSize(300, 300), available, occupied)
        self.assertFalse(rect.intersects(anchor))
        self.assertTrue(available.contains(rect))


class PlacementWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        # Windows left open by other tests would fill the small test screen.
        hidden = [
            widget
            for widget in QApplication.topLevelWidgets()
            if widget.isVisible()
        ]
        for widget in hidden:
            widget.hide()
        self.addCleanup(lambda: [widget.show() for widget in hidden])
        self.parent = QMainWindow()
        self.parent.resize(320, 500)
        self.parent.move(20, 20)
        self.parent.show()
        QTest.qWait(10)
        self.addCleanup(self.parent.close)

    def test_new_window_opens_beside_parent_not_on_top(self) -> None:
        window = QWidget()
        window.resize(200, 200)
        self.addCleanup(window.close)
        place_beside(window, self.parent)
        window.show()
        QTest.qWait(10)
        self.assertFalse(window.frameGeometry().intersects(self.parent.frameGeometry()))
        self.assertGreater(window.frameGeometry().left(), self.parent.frameGeometry().left())

    def test_second_window_avoids_the_first(self) -> None:
        first = QWidget()
        first.resize(200, 200)
        second = QWidget()
        second.resize(200, 200)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        place_beside(first, self.parent)
        first.show()
        QTest.qWait(10)
        place_beside(second, self.parent)
        second.show()
        QTest.qWait(10)
        self.assertFalse(second.frameGeometry().intersects(first.frameGeometry()))
        self.assertFalse(second.frameGeometry().intersects(self.parent.frameGeometry()))

    def test_fixed_panel_reopens_where_it_was_left(self) -> None:
        panel = QWidget()
        panel.resize(180, 160)
        self.addCleanup(panel.close)
        show_remembered(panel, "test_panel", self.parent)
        QTest.qWait(10)
        panel.move(430, 300)
        QTest.qWait(10)
        moved_to = panel.frameGeometry().topLeft()
        panel.hide()

        again = QWidget()
        again.resize(180, 160)
        self.addCleanup(again.close)
        show_remembered(again, "test_panel", self.parent)
        QTest.qWait(10)
        self.assertEqual(again.frameGeometry().topLeft(), moved_to)

    def test_panel_left_zoomed_reopens_at_its_own_size(self) -> None:
        # Window > Zoom (or a double-click on the title bar) once, then
        # every start brought the Operations window back over the screen.
        panel = QWidget()
        panel.resize(180, 160)
        self.addCleanup(panel.close)
        show_remembered(panel, "zoomed_panel", self.parent)
        QTest.qWait(10)
        panel.move(300, 200)
        QTest.qWait(10)
        normal = panel.geometry()
        panel.showMaximized()
        QTest.qWait(10)
        self.assertTrue(panel.isMaximized())
        panel.hide()

        again = QWidget()
        again.resize(180, 160)
        self.addCleanup(again.close)
        show_remembered(again, "zoomed_panel", self.parent)
        QTest.qWait(10)
        self.assertFalse(again.isMaximized())
        self.assertFalse(again.isFullScreen())
        self.assertEqual(again.size(), normal.size())
        self.assertEqual(again.geometry().topLeft(), normal.topLeft())

    def test_dialog_opens_beside_its_parent(self) -> None:
        install_dialog_placement()
        dialog = QDialog(self.parent)
        dialog.resize(150, 120)
        self.addCleanup(dialog.close)
        dialog.show()
        QTest.qWait(10)
        self.assertFalse(
            dialog.frameGeometry().intersects(self.parent.frameGeometry())
        )


if __name__ == "__main__":
    unittest.main()
