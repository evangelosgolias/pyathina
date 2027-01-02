"""A graph answers at once and stays still while one works with its curves: many
bars, a held curve, hidden ones, log axes of two graphs and of small ones."""

from __future__ import annotations

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QApplication

from pyathina import graph_dialogs
from pyathina.curve_drawing import boxes_path, lines_path, paint_boxes
from pyathina.error_bars import AxisErrors, ErrorBars
from pyathina.figure_panels import Painted
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ImageStack
from pyathina.particle_analysis import ParticleAnalysisWindow
from pyathina.profile_style import CurvePlace
from pyathina.profileviewer import SavedProfileWindow
from pyathina.xps_periodic_table import XPSPeriodicTableWindow
from tests.qt_cleanup import dispose
from tests.settled import settle
from tests.test_axis_dialog import ENERGY, FE
from tests.test_curve_drag import HoldCase
from tests.test_curves_dialog import CurvesCase, styled


def rgba(image: QImage) -> np.ndarray:
    data = image.constBits()
    data.setsize(image.sizeInBytes())
    return np.frombuffer(data, np.uint8).reshape(image.height(), image.width(), 4).astype(int)


class ShapesTests(CurvesCase):
    def painted(self, paint, turned: bool) -> np.ndarray:
        image = QImage(300, 200, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0xFFFFFFFF)
        painter = QPainter(image)
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        painter.translate(10.0, 150.0)
        painter.scale(10.0, 25.0 if turned else -25.0)
        paint(painter)
        painter.end()
        return rgba(image)

    def test_one_by_one_they_look_as_all_at_once(self) -> None:
        left = np.arange(0.0, 28.0, 2.0)
        right, low = left + 2.0, np.zeros(14)
        high = 4.0 * np.sin(left)
        high[3], high[5] = np.nan, 1e9
        for lines in (True, False):
            for name, pen, brush in (
                ("solid", QPen(QColor(20, 90, 200), 4.0), pg.mkBrush(None)), ("see-through", QPen(QColor(20, 90, 200, 120), 4.0), pg.mkBrush(None)),
                ("filled", QPen(Qt.PenStyle.NoPen), pg.mkBrush(200, 30, 30, 90)),
            ):
                if lines and name == "filled":
                    continue
                pen.setCosmetic(True)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
                for turned in (False, True):
                    with self.subTest(lines=lines, name=name, turned=turned):
                        ends = (left, left, low, high) if lines else (left, right, low, high)

                        def paint(painter, at_once: bool, ends=ends, pen=pen, brush=brush, lines=lines) -> None:
                            painter.setPen(pen)
                            painter.setBrush(brush)
                            if at_once:
                                there = np.minimum(ends[3], 20.0)
                                painter.drawPath(lines_path(ends[0], low, ends[1], there) if lines else boxes_path(ends[0], ends[1], low, there))
                            else:
                                paint_boxes(painter, *ends, lines=lines)

                        one, other = (self.painted(lambda painter, way=way: paint(painter, way), turned) for way in (True, False))
                        self.assertGreater(int((one != 255).any(axis=2).sum()), 500)
                        # (Qt places the edge of a line to a part of a pixel.)
                        self.assertLess(int((np.abs(one - other).max(axis=2) > 64).sum()), 60)

    def test_many_of_them_do_not_stop_the_program(self) -> None:
        x = np.linspace(700.0, 730.0, 20_000)
        window = self.shown(SavedProfileWindow(
            "Fe", "Fe", x, 2.0 + np.sin(x), x_label="Energy", y_label="y", profile_type="z", source_name="Fe", x_unit="eV",
        ))
        errors = ErrorBars(True, y=AxisErrors("percent", 5.0), bar_thickness=2.0)
        for parts in (
            {"mode": "sticks"}, {"mode": "bars", "fill_enabled": True}, {"mode": "bars", "opacity": 0.5},
            {"mode": "lines", "opacity": 1.0, "fill_enabled": False, "error_bars": errors},
        ):
            with self.subTest(parts=parts):
                styled(window, "main", **parts)
                began = time.monotonic()
                window.plot_widget.grab()
                self.assertLess(time.monotonic() - began, 2.5)  # (0.1; it was 6 seconds and more)

    def test_on_the_page_too(self) -> None:
        x, painted = np.linspace(0.0, 300.0, 20_000), Painted()
        painted.setPen(QPen(QColor(20, 90, 200, 120), 2.0))
        painted.boxes(x, x + 0.015, np.full(len(x), 190.0), 100.0 + 50.0 * np.sin(x), lines=False)
        image = QImage(300, 200, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0xFFFFFFFF)
        painter, began = QPainter(image), time.monotonic()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        painted.paint(painter, None)
        painter.end()
        self.assertLess(time.monotonic() - began, 2.5)
        self.assertTrue((rgba(image)[185, 5:295, :3] < 220).any(axis=1).all())


class StillTests(HoldCase):
    def test_the_plot_keeps_its_size_while_a_curve_is_held(self) -> None:
        window = self.opened()
        view = window.plot_widget.getViewBox()
        before = QRectF(view.sceneBoundingRect())
        at = self.hold(window, "main", ENERGY[40], FE[40])
        for step in (20, 40):
            self.move_to(window, at + QPoint(0, -step))
            settle(10)
            self.assertEqual(view.sceneBoundingRect(), before)
            self.assertFalse(window.place_note.isVisible())
        self.release(window, at + QPoint(0, -40))
        self.assertTrue(window.place_note.isVisible())
        self.assertIn("is drawn moved up by", window.place_note.text())

    def test_undo_takes_back_the_move_and_not_what_was_typed_since(self) -> None:
        window = self.opened()
        at = self.hold(window, "main", ENERGY[40], FE[40])
        self.move_to(window, at + QPoint(0, -40))
        self.release(window, at + QPoint(0, -40))
        styled(window, "main", place=CurvePlace(y_offset=window.place_of_curve("main").y_offset, y_multiplier=10.0))
        window.plot_widget.marquee.previous_view()
        self.assertEqual(window.place_of_curve("main"), CurvePlace(y_multiplier=10.0))

    def test_a_press_that_a_closed_window_never_let_go(self) -> None:
        """pyqtgraph kept its button and could not find it at the next release."""
        window = self.opened()
        window.plot_widget.scene().dragButtons.append(Qt.MouseButton.LeftButton)
        at = self.hold(window, "main", ENERGY[40], FE[40])
        self.move_to(window, at + QPoint(0, -40))
        self.release(window, at + QPoint(0, -40))
        self.assertEqual(window.plot_widget.scene().dragButtons, [])


class HiddenTests(CurvesCase):
    def test_the_line_under_the_graph_says_that_all_are_hidden(self) -> None:
        window = self.line()
        window.show_curves(["main"], False)
        self.assertIn("All curves of this graph are hidden", window.place_note.text())
        window.show_curves(["main"], True)
        self.assertEqual(window.place_note.text(), "")

    def test_compare_shows_its_curve_again(self) -> None:
        for window in (self.line(), self.z()):
            with self.subTest(type(window).__name__):
                window.chk_compare_profile.setChecked(True)
                window.set_comparison_profile([0.0, 1.0, 2.0], [1.0, 3.0, 2.0])
                self.assertTrue(window.comparison_curve.isVisible())
                window.show_curves(["comparison"], False)
                window.chk_compare_profile.setChecked(False)
                window.chk_compare_profile.setChecked(True)
                self.assertTrue(window.curve_shown("comparison"))
                self.assertTrue(window.comparison_curve.isVisible())


class LogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        graph_dialogs.install()

    def test_two_graphs_with_one_x_axis_are_logarithmic_together(self) -> None:
        graphs = pg.GraphicsLayoutWidget()
        self.addCleanup(dispose, graphs)
        above, below = (graphs.addPlot(row, 0, axisItems=look_axes()) for row in (0, 1))
        below.setXLink(above)
        for plot in (above, below):
            plot.plot([10.0, 100.0, 1000.0], [1.0, 2.0, 3.0])
        look = GraphLook(graphs, above)
        mate = GraphLook(graphs, below, shares_x=look)
        graphs.show()
        for one in (mate, look):
            one.set_log("bottom", True)
            settle(20)
            for plot in (above, below):
                self.assertTrue(plot.ctrl.logXCheck.isChecked())
                np.testing.assert_allclose(plot.vb.viewRange()[0], (1.0, 3.0), atol=0.3)
            one.set_log("bottom", False)
            self.assertFalse(above.ctrl.logXCheck.isChecked() or below.ctrl.logXCheck.isChecked())
        look.set_log("left", True)  # (of its own)
        self.assertFalse(below.ctrl.logYCheck.isChecked())

    def test_the_histogram_of_particles_has_ranges_and_no_log(self) -> None:
        """The bars would not go along: 10 particles stood at 10 000 000 000."""
        image = np.zeros((64, 100))
        for left, width in ((10, 12), (40, 6), (70, 18)):
            image[10:20, left:left + width] = 100
        window = ParticleAnalysisWindow("Fe", ImageStack(image[np.newaxis], name="Fe"))
        self.addCleanup(dispose, window)
        window.show()
        look = window.hist_look
        self.assertFalse(look.has_scales)
        look.set("left", "to", 50.0)
        window.update_analysis()
        self.assertAlmostEqual(window.hist_plot.vb.viewRange()[1][1], 50.0)

    def test_the_cross_sections_read_right_on_any_axis(self) -> None:
        window = XPSPeriodicTableWindow()
        self.addCleanup(dispose, window)
        window._selected.add("Fe")
        window.cross_section_check.setChecked(True)
        window._update_cross_section_plot()
        window.show()
        look, view = window.cross_section_look, window.cross_section_plot.getViewBox()
        for log in (True, False):
            with self.subTest(log=log):
                look.set_log("left", log)
                window._show_all_cross_sections()
                settle(20)
                place = view.mapViewToScene(QPointF(1000.0, 0.0 if log else 1.0))
                window._on_cross_section_mouse_moved((place,))
                self.assertEqual(window.crosshair_label.toPlainText(), "1000 eV\n1 Mbarn")
                self.assertAlmostEqual(window.crosshair_h.value(), 0.0 if log else 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
