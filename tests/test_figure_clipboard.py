import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QLineEdit,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from pyAthina.figure_clipboard import (
    MINIMUM_EXPORT_WIDTH,
    copy_window_figure,
    install_figure_copy_shortcut,
    render_view,
)


class FigureClipboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.handler = install_figure_copy_shortcut()

    def setUp(self):
        QApplication.clipboard().clear()
        self.window = QMainWindow()
        central = QWidget()
        layout = QVBoxLayout(central)
        self.top_plot = pg.PlotWidget()
        self.top_plot.plot([0, 1, 2], [1, 3, 2])
        self.top_plot.setLabel("bottom", "Energy", units="eV")
        self.bottom_plot = pg.PlotWidget()
        self.bottom_plot.plot([0, 1], [5, 6])
        self.edit = QLineEdit("selectable text")
        layout.addWidget(self.top_plot)
        layout.addWidget(self.bottom_plot)
        layout.addWidget(self.edit)
        self.window.setCentralWidget(central)
        self.window.resize(500, 600)
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    @staticmethod
    def _press_copy(widget):
        # ControlModifier is Cmd on macOS in Qt, so this is the platform's
        # standard Copy shortcut everywhere.
        QTest.keyClick(widget, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()

    def test_install_is_idempotent(self):
        self.assertIs(install_figure_copy_shortcut(), self.handler)

    def test_shortcut_copies_focused_graph_with_axes(self):
        self.bottom_plot.setFocus()
        self.app.processEvents()
        # The status bar appears on first use and resizes the plots, so
        # record the graph's shape before copying.
        expected_ratio = self.bottom_plot.width() / self.bottom_plot.height()
        self._press_copy(self.bottom_plot)
        image = QApplication.clipboard().image()
        self.assertFalse(image.isNull())
        self.assertGreaterEqual(image.width(), MINIMUM_EXPORT_WIDTH)
        # Aspect ratio of the bottom graph, not the whole window.
        self.assertAlmostEqual(
            image.width() / image.height(),
            expected_ratio,
            delta=0.01,
        )
        self.assertIn("Copied figure", self.window.statusBar().currentMessage())

    def test_text_fields_keep_normal_copy(self):
        self.edit.setFocus()
        self.edit.selectAll()
        self.app.processEvents()
        self._press_copy(self.edit)
        self.assertTrue(QApplication.clipboard().image().isNull())
        self.assertEqual(QApplication.clipboard().text(), "selectable text")

    def test_render_scales_lines_and_text_together(self):
        image = render_view(self.top_plot, scale=2.0)
        self.assertEqual(image.width(), 2 * self.top_plot.width())
        self.assertEqual(image.height(), 2 * self.top_plot.height())
        self.assertEqual(image.text("Software"), "pyAthina")

    def test_window_without_graphs_is_not_handled(self):
        empty = QMainWindow()
        try:
            self.assertFalse(copy_window_figure(empty))
            self.assertFalse(copy_window_figure(None))
        finally:
            empty.close()


class StackDisplayCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_image_display_uses_its_own_copy_rendering(self):
        from pyAthina.app import MainWindow
        from pyAthina.models import ImageStack

        window = MainWindow()
        window._suppress_close_save_prompt = True
        try:
            item_id = window.add_stack_to_experiment(
                ImageStack(np.random.default_rng(0).random((2, 32, 48)), name="img")
            )
            window.display_experiment_item(item_id)
            display = window.stack_display_windows[item_id]
            display.show()
            self.app.processEvents()
            # The Image Processing panel opens deferred; bring the display
            # back to the front as a user click would.
            display.raise_()
            display.activateWindow()
            display.viewer.setFocus()
            self.app.processEvents()
            self.assertIs(QApplication.activeWindow(), display)
            QApplication.clipboard().clear()
            QTest.keyClick(
                display.viewer,
                Qt.Key.Key_C,
                Qt.KeyboardModifier.ControlModifier,
            )
            self.app.processEvents()
            image = QApplication.clipboard().image()
            self.assertFalse(image.isNull())
            self.assertIn("Copied displayed image", display.statusBar().currentMessage())
        finally:
            for display in list(window.stack_display_windows.values()):
                display.close()
            window.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()


class CopyButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        QApplication.clipboard().clear()

    def test_corner_copy_button_sits_top_right_and_copies_its_graph(self):
        from pyAthina.figure_clipboard import add_corner_copy_button

        plot = pg.PlotWidget()
        self.addCleanup(plot.deleteLater)
        plot.plot([0, 1, 2], [1, 3, 2])
        button = add_corner_copy_button(plot)
        plot.resize(400, 300)
        plot.show()
        QTest.qWait(20)

        self.assertGreater(button.x(), 300)
        self.assertLess(button.y(), 20)
        self.assertFalse(button.icon().isNull())
        button.click()
        self.assertFalse(QApplication.clipboard().image().isNull())

    def test_profile_windows_have_a_copy_button(self):
        from pyAthina.lineprofile import LineProfileWindow
        from pyAthina.zprofile import ZProfileWindow

        for window_class in (LineProfileWindow, ZProfileWindow):
            QApplication.clipboard().clear()
            window = window_class()
            self.addCleanup(window.close)
            window.show()
            QTest.qWait(20)
            self.assertEqual(
                window.btn_copy_figure.accessibleName(),
                "Copy figure",
            )
            window.btn_copy_figure.click()
            self.assertFalse(
                QApplication.clipboard().image().isNull(),
                window_class.__name__,
            )


class ProfileStylePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_curve_stroke_is_four_pixels(self):
        from pyAthina.profile_style import ProfileCurveStyle

        self.assertEqual(ProfileCurveStyle().width, 4.0)
        self.assertEqual(ProfileCurveStyle.from_dict({}).width, 4.0)
