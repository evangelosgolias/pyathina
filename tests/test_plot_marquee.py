from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QMenu, QVBoxLayout, QWidget

from pyathina.plot_marquee import _dispatcher, install_marquee


class FakeDrag:
    """Minimal stand-in for pyqtgraph's MouseDragEvent (data coordinates)."""

    def __init__(self, view_box, start, pos, *, stage, last=None,
                 button=Qt.MouseButton.LeftButton,
                 modifiers=Qt.KeyboardModifier.NoModifier):
        self._start = view_box.mapFromView(QPointF(*start))
        self._pos = view_box.mapFromView(QPointF(*pos))
        self._last = view_box.mapFromView(QPointF(*(last or start)))
        self._stage = stage
        self._button = button
        self._modifiers = modifiers

    def button(self):
        return self._button

    def modifiers(self):
        return self._modifiers

    def buttonDownPos(self):
        return self._start

    def pos(self):
        return self._pos

    def lastPos(self):
        return self._last

    def isStart(self):
        return self._stage == "start"

    def isFinish(self):
        return self._stage == "finish"

    def accept(self):
        pass

    def ignore(self):
        pass


class FakeClick:
    def __init__(self, view_box, point, *, double=False,
                 button=Qt.MouseButton.LeftButton):
        self._pos = view_box.mapFromView(QPointF(*point))
        self._double = double
        self._button = button

    def button(self):
        return self._button

    def double(self):
        return self._double

    def pos(self):
        return self._pos

    def screenPos(self):
        return QPointF(10, 10)

    def accept(self):
        pass

    def ignore(self):
        pass


def drag(controller, start, end, **kwargs):
    vb = controller.view_box
    controller._mouse_drag(FakeDrag(vb, start, start, stage="start", **kwargs))
    controller._mouse_drag(FakeDrag(vb, start, end, stage="move", last=start, **kwargs))
    controller._mouse_drag(FakeDrag(vb, start, end, stage="finish", last=end, **kwargs))


def menu_texts(menu):
    return [action.text() for action in menu.actions() if action.text()]


def key(code):
    return QKeyEvent(QEvent.Type.KeyPress, code, Qt.KeyboardModifier.ControlModifier)


class MarqueeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = QWidget()
        layout = QVBoxLayout(self.window)
        self.plot = pg.PlotWidget()
        self.edit = QLineEdit()
        layout.addWidget(self.plot)
        layout.addWidget(self.edit)
        self.plot.plot(np.arange(100.0), np.arange(100.0) ** 0.5)
        self.window.resize(500, 400)
        self.window.show()
        QApplication.processEvents()
        self.addCleanup(self.window.close)
        self.controller = install_marquee(self.plot)
        self.vb = self.plot.getViewBox()
        self.vb.setRange(xRange=(0, 100), yRange=(0, 10), padding=0)

    def ranges(self):
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return round(x0, 6), round(x1, 6), round(y0, 6), round(y1, 6)

    def test_drag_draws_marquee_without_moving_the_view(self) -> None:
        drag(self.controller, (20, 2), (40, 6))
        rect = self.controller.marquee()
        self.assertAlmostEqual(rect.left(), 20, places=4)
        self.assertAlmostEqual(rect.right(), 40, places=4)
        self.assertAlmostEqual(rect.top(), 2, places=4)
        self.assertAlmostEqual(rect.bottom(), 6, places=4)
        self.assertEqual(self.ranges(), (0, 100, 0, 10))
        # Click outside removes it.
        self.controller._mouse_click(FakeClick(self.vb, (80, 8)))
        self.assertIsNone(self.controller.marquee())

    def test_click_inside_opens_menu_and_expand_zooms(self) -> None:
        drag(self.controller, (20, 2), (40, 6))
        shown = []
        with patch.object(QMenu, "exec", lambda menu, *_a: shown.append(menu_texts(menu))):
            self.controller._mouse_click(FakeClick(self.vb, (30, 4)))
        self.assertEqual(
            shown[0],
            [
                "Expand", "Horiz Expand", "Vert Expand",
                "Shrink", "Horiz Shrink", "Vert Shrink",
                "Autoscale", "Previous view",
            ],
        )
        self.controller.expand()
        x0, x1, y0, y1 = self.ranges()
        self.assertAlmostEqual(x0, 20, places=3)
        self.assertAlmostEqual(x1, 40, places=3)
        self.assertAlmostEqual(y0, 2, places=3)
        self.assertAlmostEqual(y1, 6, places=3)
        self.assertIsNone(self.controller.marquee())
        self.assertTrue(self.controller.previous_view())
        self.assertEqual(self.ranges(), (0, 100, 0, 10))
        self.assertFalse(self.controller.previous_view())

    def test_horizontal_expand_shrink_and_extra_actions(self) -> None:
        drag(self.controller, (20, 2), (40, 6))
        self.controller.expand(vertical=False)
        x0, _x1, _y0, y1 = self.ranges()
        self.assertAlmostEqual(x0, 20, places=3)
        self.assertAlmostEqual(y1, 10, places=3)
        self.controller.set_marquee(QRectF(25, 2.5, 10, 5))  # half the view
        self.controller.shrink()
        x0, x1, y0, y1 = self.ranges()
        self.assertAlmostEqual(x1 - x0, 40, places=3)
        self.assertAlmostEqual(y1 - y0, 20, places=3)

        received = []
        self.controller.add_action("Use region", received.append)
        self.controller.set_marquee(QRectF(1, 1, 2, 2))
        menu = self.controller.build_menu()
        next(a for a in menu.actions() if a.text() == "Use region").trigger()
        self.assertEqual(received, [QRectF(1, 1, 2, 2)])
        self.assertIsNone(self.controller.marquee())

    def test_dragging_inside_moves_the_marquee(self) -> None:
        drag(self.controller, (20, 2), (40, 6))
        drag(self.controller, (30, 4), (50, 5))
        rect = self.controller.marquee()
        self.assertAlmostEqual(rect.left(), 40, places=3)
        self.assertAlmostEqual(rect.top(), 3, places=3)

    def test_option_drag_pans_and_previous_view_undoes_it(self) -> None:
        drag(self.controller, (50, 5), (40, 5), modifiers=Qt.KeyboardModifier.AltModifier)
        x0, _x1, _y0, _y1 = self.ranges()
        self.assertAlmostEqual(x0, 10, places=3)
        self.assertIsNone(self.controller.marquee())
        self.controller.previous_view()
        self.assertEqual(self.ranges(), (0, 100, 0, 10))

    def test_double_click_autoscales_and_right_click_menu_has_view_items(self) -> None:
        self.vb.setRange(xRange=(10, 20), yRange=(1, 2), padding=0)
        self.controller._mouse_click(FakeClick(self.vb, (15, 1.5), double=True))
        x0, x1, _y0, _y1 = self.ranges()
        self.assertLess(x0, 1)
        self.assertGreater(x1, 98)
        texts = menu_texts(self.vb.menu)
        self.assertEqual(texts[:2], ["Autoscale", "Previous view"])
        self.assertIn("View All", texts)  # pyqtgraph's own items stay

    def test_menu_blocked_keeps_marquee_menu_closed(self) -> None:
        self.controller.menu_blocked = lambda: True
        drag(self.controller, (20, 2), (40, 6))
        with patch.object(QMenu, "exec") as exec_menu:
            self.controller._mouse_click(FakeClick(self.vb, (30, 4)))
        exec_menu.assert_not_called()

    def test_cmd_a_autoscales_and_cmd_z_goes_back(self) -> None:
        dispatcher = _dispatcher()
        self.vb.setRange(xRange=(10, 20), yRange=(1, 2), padding=0)
        with patch.object(QApplication, "activeWindow", return_value=self.window):
            self.assertTrue(dispatcher.eventFilter(self.plot, key(Qt.Key.Key_A)))
            x0, x1, _y0, _y1 = self.ranges()
            self.assertLess(x0, 1)
            self.assertGreater(x1, 98)
            self.assertTrue(dispatcher.eventFilter(self.plot, key(Qt.Key.Key_Z)))
            self.assertEqual(self.ranges(), (10, 20, 1, 2))
            with patch.object(QApplication, "focusWidget", return_value=self.edit):
                self.assertFalse(dispatcher.eventFilter(self.edit, key(Qt.Key.Key_A)))
        with patch.object(QApplication, "activeWindow", return_value=QWidget()):
            self.assertFalse(dispatcher.eventFilter(self.plot, key(Qt.Key.Key_A)))


class ZProfileRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_zero_width_z_axis_does_not_keep_expanding(self) -> None:
        from pyathina.zprofile import ZProfileWindow

        window = ZProfileWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show()
        for step in range(20):  # an ROI drag sends many updates
            window.set_profile(
                np.array([0.1, 0.12 + step * 0.01]),
                np.array([0.0, 0.0]),
                (5, 5, 0.3, 0.3),
                "stack",
            )
            QApplication.processEvents()
        x_range = window.plot_widget.getViewBox().viewRange()[0]
        np.testing.assert_allclose(x_range, [-0.5, 0.5])

    def test_x_axis_starts_at_the_first_value_and_ends_at_the_last(self) -> None:
        from pyathina.zprofile import ZProfileWindow

        window = ZProfileWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show()
        window.set_profile(
            np.array([0.1, 0.3, 0.2]),
            np.array([700.0, 705.0, 710.0]),
            (5, 5, 0.3, 0.3),
            "stack",
        )
        QApplication.processEvents()
        x_range = window.plot_widget.getViewBox().viewRange()[0]
        np.testing.assert_allclose(x_range, [700.0, 710.0])


class PlaneProfileRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_slice_fills_the_view_when_z_is_far_from_zero(self) -> None:
        from pyathina.lineslice import LineSliceWindow

        window = LineSliceWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show()
        energies = np.linspace(700.0, 720.0, 21)
        window.set_slice(
            np.linspace(0.0, 14.0, 30),
            energies,
            np.random.default_rng(0).normal(size=(21, 30)),
            "stack",
            ((0.0, 0.0), (14.0, 0.0)),
            1,
        )
        QApplication.processEvents()
        (x0, x1), (y0, y1) = window.plot.vb.viewRange()
        # Hidden helper items at 0 used to pull the axis down to 0 eV.
        self.assertGreater(y0, 690.0)
        self.assertLess(y1, 730.0)


class TraceCalcsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self):
        from pyathina.zprofile import ZProfileWindow

        window = ZProfileWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show()
        window.set_profile(
            np.array([1.0, 2.0, 3.0, 4.0, 10.0]),
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            (0, 0, 1, 1),
            "stack",
        )
        QApplication.processEvents()
        results = []
        window.operations_bar.result_ready.connect(
            lambda x, y, name, details: results.append((np.asarray(y), name, details))
        )
        return window, results

    @staticmethod
    def trigger(window, text, low=0.5, high=2.5):
        marquee = window.plot_widget.marquee
        marquee.set_marquee(QRectF(low, 0.0, high - low, 20.0))
        menu = marquee.build_menu()
        sub = next(a.menu() for a in menu.actions() if a.text() == "Trace calcs")
        next(a for a in sub.actions() if a.text() == text).trigger()

    def test_trace_calcs_use_the_marquee_x_range(self) -> None:
        window, results = self.make_window()
        self.trigger(window, "Pull to zero")  # mean of x in [0.5, 2.5] = 2.5
        np.testing.assert_allclose(results[-1][0], [-1.5, -0.5, 0.5, 1.5, 7.5])
        self.trigger(window, "Normalize to one")
        np.testing.assert_allclose(results[-1][0], np.array([1, 2, 3, 4, 10]) / 2.5)
        self.trigger(window, "Maximum to one")
        np.testing.assert_allclose(results[-1][0], np.array([1, 2, 3, 4, 10]) / 3.0)
        self.assertEqual(results[-1][2]["region"], [0.5, 2.5])

    def test_normalise_to_profile_needs_a_second_profile(self) -> None:
        window, _results = self.make_window()
        with patch("pyathina.profile_operations.QMessageBox.information") as info:
            self.trigger(window, "Normalise to profile…")
        info.assert_called_once()


class ImageViewerMarqueeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def make_viewer(self):
        from pyathina.signals import PEEMSignals
        from pyathina.viewer import PEEMImageView

        viewer = PEEMImageView(PEEMSignals())
        self.addCleanup(viewer.deleteLater)
        self.addCleanup(viewer.close)
        viewer.resize(400, 400)
        viewer.show()
        viewer.set_image(np.zeros((20, 30)))
        QApplication.processEvents()
        return viewer

    def test_image_expand_and_autoscale_fits_tightly(self) -> None:
        viewer = self.make_viewer()
        full = viewer.plot.vb.viewRange()
        controller = viewer.marquee
        drag(controller, (5, 5), (15, 10))
        controller.expand()
        (x0, x1), _ = viewer.plot.vb.viewRange()
        self.assertAlmostEqual(x0, 5, places=1)
        self.assertAlmostEqual(x1, 15, places=1)
        controller.autoscale()
        np.testing.assert_allclose(viewer.plot.vb.viewRange(), full, atol=1e-6)
        controller.previous_view()
        (x0, _x1), _ = viewer.plot.vb.viewRange()
        self.assertAlmostEqual(x0, 5, places=1)

    def test_real_mouse_drag_draws_marquee(self) -> None:
        viewer = self.make_viewer()
        before = viewer.plot.vb.viewRange()

        def point(x, y):
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        start, end = point(2, 2), point(12, 9)
        QTest.mousePress(viewer.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
        for step in range(1, 8):
            QTest.mouseMove(viewer.viewport(), start + (end - start) * step / 7, delay=10)
        QTest.mouseRelease(viewer.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
        QApplication.processEvents()
        rect = viewer.marquee.marquee()
        self.assertIsNotNone(rect)
        self.assertAlmostEqual(rect.left(), 2, delta=0.3)
        self.assertAlmostEqual(rect.right(), 12, delta=0.3)
        self.assertEqual(viewer.plot.vb.viewRange(), before)


if __name__ == "__main__":
    unittest.main()
