"""The windows of the operations panels fit the screen they are on."""

from __future__ import annotations

import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QSize
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.panel_windows import _MonitorAwarePanelWindow
from tests.qt_cleanup import dispose


class ScreenGoneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = _MonitorAwarePanelWindow()

    def tearDown(self) -> None:
        dispose(self.window)

    def test_a_screen_gone_before_the_fit(self) -> None:
        # screenChanged names a screen and the fit runs a moment later, by
        # when the display may be disconnected and Qt has deleted its QScreen
        # (athina 1.10.0 on a Mac: "RuntimeError: wrapped C/C++ object of type
        # QScreen has been deleted").
        gone = mock.Mock()
        gone.availableGeometry.side_effect = RuntimeError(
            "wrapped C/C++ object of type QScreen has been deleted"
        )
        self.window._preferred_panel_size = QSize(420, 5000)
        self.window.fit_to_current_screen(gone)
        gone.availableGeometry.assert_not_called()
        # Fitted to the screen it is on instead, inside its margins.
        available = (self.window.screen() or QApplication.primaryScreen()).availableGeometry()
        self.assertLessEqual(self.window.height(), available.height() - 24)

    def test_a_screen_still_there(self) -> None:
        screen = QApplication.primaryScreen()
        self.window._preferred_panel_size = QSize(420, 5000)
        self.window.fit_to_current_screen(screen)
        self.assertLessEqual(self.window.height(), screen.availableGeometry().height() - 24)


class ZoomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = _MonitorAwarePanelWindow()

    def tearDown(self) -> None:
        dispose(self.window)

    def test_a_zoomed_size_is_not_the_panels_own(self) -> None:
        # Window > Zoom on the Operations window: its size while zoomed must
        # not become the size it fits to later (it filled the screen again).
        self.window.resize(300, 400)
        self.window.show()
        # The fit to the screen that follows holds the size until it is done.
        for _ in range(250):
            QTest.qWait(20)
            if self.window._fit_generation and self.window.maximumWidth() > 10000:
                break
        self.window.resize(320, 420)
        QTest.qWait(20)
        self.assertEqual(self.window._preferred_panel_size, QSize(320, 420))
        self.window.showMaximized()
        QTest.qWait(20)
        self.assertTrue(self.window.isMaximized())
        self.assertEqual(self.window._preferred_panel_size, QSize(320, 420))
        self.window.showNormal()
        QTest.qWait(20)
        self.window.fit_to_current_screen()
        self.assertEqual(self.window.size(), QSize(320, 420))


if __name__ == "__main__":
    unittest.main()
