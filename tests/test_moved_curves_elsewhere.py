"""Curves that are moved, multiplied, on the right axis or with error bars,
beside what else a graph has: Trace, the figure page, zooming."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QApplication

from pyathina.error_bars import AxisErrors, ErrorBars
from pyathina.profile_style import CurvePlace
from pyathina.xpsprofile import XPSProfileWindow
from tests.qt_cleanup import dispose
from tests.settled import settle
from tests.test_curves_dialog import styled
from tests.test_figure_window import FigureTestCase
from tests.test_right_axis import RightCase
from tests.test_saved_curve_graphs import CurveGraphCase

ENERGY = np.linspace(700.0, 730.0, 61)
COUNTS = 1000.0 * np.exp(-(((ENERGY - 707.0) / 2.0) ** 2)) + 100.0


class TraceTests(unittest.TestCase):
    def test_the_line_goes_with_a_moved_spectrum(self) -> None:
        app = QApplication.instance() or QApplication([])
        window = XPSProfileWindow(None)
        self.addCleanup(dispose, window)
        window.show()
        x = np.linspace(280.0, 290.0, 101)
        window.set_profile(x, np.exp(-(((x - 284.0) / 0.4) ** 2)), 0.0, "s", ((0.0, 0.0), (100.0, 0.0)), 1, x_label="Binding energy (eV)")
        window.btn_trace_dispersion.setChecked(True)
        window.set_trace_fraction(0.4)  # of the peak
        told: list = []
        window.trace_fraction_changed.connect(told.append)
        for place, drawn in (
            (CurvePlace(), 284.0), (CurvePlace(x_offset=3.0), 287.0), (CurvePlace(x_multiplier=-1.0, x_offset=600.0), 316.0),
        ):
            with self.subTest(place=place):
                window.place_curve("main", place)
                window.autoscale()
                app.processEvents()
                self.assertAlmostEqual(window._trace_line.value(), drawn)
                window._trace_line.setValue(drawn + 1.0)
                window._trace_line.setValue(drawn)
                self.assertAlmostEqual(told[-1], 0.4)


class ScaledLineTests(FigureTestCase):
    def test_offsets_and_errors_on_the_page_are_those_of_the_axis(self) -> None:
        columns = np.mgrid[0:40, 0:60][1]
        source = self.image("Fe", 100 + 50 * np.exp(-(((columns - 20) / 4) ** 2)))
        source.viewer._set_line_roi_points(QPointF(0.5, 1.0), QPointF(5.0, 1.0))
        source.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=source)
        live = self.window.line_profile_window
        for length in (None, 2.0):
            with self.subTest(length=length):
                if length is not None:
                    live.scale_to_line_length(length, "µm")
                scale = live.scales_of_curve("main")[0]
                styled(
                    live, "main", place=CurvePlace(x_offset=1.0 / scale, y_offset=5.0),
                    error_bars=ErrorBars(True, x=AxisErrors("constant", 0.25 / scale), y=AxisErrors("constant", 3.0)),
                )
                live.autoscale()
                panel = self.window._figure_panel_of(live)
                page = self.window._hidden_graph(panel, self.window.experiment.get(panel.item_id))
                self.addCleanup(dispose, page)
                for got, wanted, times in zip(page.curve.getData(), live.curve.getData(), (scale, 1.0)):
                    np.testing.assert_allclose(got, wanted * times)
                for got, wanted in zip(page.curve.error_ends().along_x, live.curve.error_ends().along_x):
                    np.testing.assert_allclose(got, wanted * scale)
                for got, wanted in zip(page.curve.error_ends().along_y, live.curve.error_ends().along_y):
                    np.testing.assert_allclose(got, wanted)


class ErrorNotesTests(CurveGraphCase):
    def dataset(self, name, x, values, unit):
        data = xr.DataArray(
            values, dims=("e",), name=name, attrs={"units": unit},
            coords={"e": ("e", x, {"units": "eV", "long_name": "Photon energy"})},
        )
        return self.window.experiment.add_profile(data, name=name, kind="profile")

    def test_errors_that_do_not_fit_are_told(self) -> None:
        window = self.graph(self.dataset("Fe", ENERGY, COUNTS, "counts"))
        errors = np.sqrt(COUNTS)
        for name, item, said in (
            ("fits", self.dataset("e1", ENERGY, errors, "counts"), ""),
            ("no unit", self.dataset("e2", ENERGY, errors, ""), ""),
            ("percent", self.dataset("e3", ENERGY, errors, "%"), "Error bars of Fe are drawn as they are: their dataset is in %, the curve in counts."),
            ("turned", self.dataset("e4", ENERGY[::-1].copy(), errors[::-1].copy(), "counts"),
             "Error bars of Fe go by the order of the points, and x of their dataset runs the other way."),
        ):
            with self.subTest(errors=name):
                styled(window, "main", error_bars=ErrorBars(True, y=AxisErrors("dataset", plus=item.item_id)))
                self.assertEqual(window.place_note.text(), said)
                self.assertIsNotNone(window.curve.error_ends())


class PageTests(FigureTestCase):
    def two_axes(self, all_right: bool = False):
        window = self.graph("Fe", "Co")
        styled(window, "dropped:0", axis="right", place=CurvePlace(y_multiplier=1000.0))
        if all_right:
            window.move_to_axis(["main"], "right")
        window.autoscale()
        settle(40)
        return window

    def test_the_page_tells_of_errors_that_are_gone(self) -> None:
        window = self.graph("Fe", "errors")
        styled(window, "main", error_bars=ErrorBars(True, y=AxisErrors("dataset", plus=window._dropped_profiles[0]["item_id"])))
        window.remove_dropped_profile(0)
        figure = self.figure()
        [content] = figure.contents.values()
        self.assertEqual(content.notes, [])
        errors = window._profile_graph_style_for_target("main").error_bars.y.plus
        self.window.experiment.remove(errors)
        figure.refresh(changed=False)
        [content] = figure.contents.values()
        self.assertEqual(len(content.notes), 1)
        self.assertIn("their dataset is no longer here", content.notes[0])


class ZoomTests(RightCase):
    def test_the_wheel_and_expand_with_all_curves_at_the_right(self) -> None:
        seen = {}
        for side in ("left", "right"):
            window = self.saved()
            window.remove_dropped_profile(0)
            window.move_to_axis(["main"], side)
            window.autoscale()
            settle(40)
            graph, its = window.plot_widget.getViewBox(), window.view_of_curve("main")
            viewport = window.plot_widget.viewport()
            at = QPointF(window.plot_widget.mapFromScene(graph.mapToScene(QPointF(0.5 * graph.width(), 0.5 * graph.height()))))
            QApplication.sendEvent(viewport, QWheelEvent(
                at, QPointF(viewport.mapToGlobal(at.toPoint())), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
            ))
            settle(30)
            wheel = its.viewRange()[1]
            graph.setRange(xRange=(705.0, 712.0), yRange=(1.2, 1.5), padding=0.0)  # as Expand does
            seen[side] = [*wheel, *its.viewRange()[1]]
            self.assertEqual(graph.viewRange()[1], its.viewRange()[1])
        self.assertLess(seen["right"][1] - seen["right"][0], 0.9)
        np.testing.assert_allclose(seen["right"], seen["left"], rtol=0.02)


if __name__ == "__main__":
    unittest.main()
