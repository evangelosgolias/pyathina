"""Plot Options > Transforms of a graph's right-click menu: the curves drawn,
what Measure, Scale, Trace calcs and Point trace make of them, and Export."""

from __future__ import annotations

import csv
import itertools
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication
from pyqtgraph.exporters import CSVExporter

from pyathina import graph_dialogs, plot_options
from pyathina.lineprofile import LineProfileWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class GraphCase(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        graph_dialogs.install()  # as the main window does
        self.windows: list = []

    def tearDown(self) -> None:
        for window in self.windows:
            dispose(window)

    def saved(self, x, y) -> SavedProfileWindow:
        window = SavedProfileWindow(
            "id", "Fe", x, y, x_label="distance (px)", y_label="Signal", profile_type="line profile",
            source_name="Co", x_unit="px",
        )
        self.windows.append(window)
        return window

    def line(self, x, y) -> LineProfileWindow:
        window = LineProfileWindow()
        self.windows.append(window)
        window.set_profile(x, y, 0.0, "Fe", ((0.0, 0.0), (len(x) - 1.0, 0.0)), 1, x_label="distance (px)")
        return window

    def z(self, x, y) -> ZProfileWindow:
        window = ZProfileWindow()
        self.windows.append(window)
        window.set_profile(y, x, (0, 1, 0, 1), "Fe")
        return window


def options(window):
    return window.plot_widget.getPlotItem().ctrl


def drawn(window):
    return tuple(np.asarray(values, dtype=float) for values in window.curve.getData())


class CurvesDrawnTests(GraphCase):
    def test_the_transform_of_a_falling_axis_is_that_of_the_rising_one(self) -> None:
        energy = np.unique(np.concatenate([np.arange(700, 715, 0.5), np.arange(715, 725, 0.1), np.arange(725, 740.1, 0.5)]))
        for x in (energy, np.linspace(700.0, 740.0, 161)):
            y = np.cos(2 * np.pi * x / 4.0)
            graphs = [self.saved(x, y), self.saved(x[::-1], y[::-1])]
            for graph in graphs:
                options(graph).fftCheck.setChecked(True)
            (up_x, up_y), (down_x, down_y) = map(drawn, graphs)
            np.testing.assert_allclose(down_x, up_x)
            np.testing.assert_allclose(down_y, up_y, atol=1e-9)
            self.assertAlmostEqual(down_x[1 + np.argmax(down_y[1:])], 0.25, delta=0.01)

    def test_every_combination_against_numpy(self) -> None:
        x = np.arange(64.0) / 2
        y = 3 + np.sin(2 * np.pi * x / 4)
        boxes = ("subtractMeanCheck", "fftCheck", "derivativeCheck", "phasemapCheck", "logXCheck", "logYCheck")
        graph = self.saved(x, y)
        for states in itertools.product((False, True), repeat=len(boxes)):
            for box, on in zip(boxes, states, strict=True):
                getattr(options(graph), box).setChecked(on)
            mean, fft, slope, phase, log_x, log_y = states
            right_x, right_y = x, y - (y.mean() if mean and not (slope and not fft) else 0.0)
            if phase:
                right_x, right_y = (y[:-1] + y[1:]) / 2, np.diff(y) / 0.5
            else:
                if fft:
                    right_x, right_y = np.fft.rfftfreq(64, 0.5), np.abs(np.fft.rfft(right_y)) / 64
                    right_x, right_y = right_x[log_x:], right_y[log_x:]
                if slope:
                    right_x, right_y = (right_x[:-1] + right_x[1:]) / 2, np.diff(right_y) / np.diff(right_x)
            got_x, got_y = drawn(graph)
            with np.errstate(divide="ignore", invalid="ignore"):
                right_x, right_y = (
                    np.where(values > 0, np.log10(values), np.nan) if log else values
                    for values, log in ((right_x, log_x), (right_y, log_y))
                )
            np.testing.assert_allclose(got_x, right_x, atol=1e-9, err_msg=str(states))
            if not log_y:  # (the log10 of what is 0 but for rounding is any)
                np.testing.assert_allclose(got_y, right_y, atol=1e-9, err_msg=str(states))

    def test_a_slope_is_drawn_between_its_two_points(self) -> None:
        x = np.concatenate([np.arange(700.0, 710.0, 0.5), np.arange(710.0, 720.0, 0.2)])
        for energy in (x, x[::-1]):  # a scan up and one down: the same line
            graph = self.saved(energy, (energy - 708.0) ** 2)
            options(graph).derivativeCheck.setChecked(True)
            got_x, got_y = drawn(graph)
            np.testing.assert_allclose(got_y, 2.0 * (got_x - 708.0), atol=1e-6)
            graph = self.saved(energy, 3.0 * energy)
            options(graph).phasemapCheck.setChecked(True)
            np.testing.assert_allclose(drawn(graph)[0], 1.5 * (energy[:-1] + energy[1:]))

    def test_a_curve_added_to_a_graph_of_slopes(self) -> None:
        x = np.arange(10.0)
        for box in ("derivativeCheck", "phasemapCheck"):
            window = self.line(x, 2.0 * x)
            getattr(options(window), box).setChecked(True)
            window.add_dropped_profile("w", "w2", x, 3.0 * x + 5.0, unit="px", label="distance (px)")
            np.testing.assert_allclose(window._dropped_profiles[0]["curve"].getData()[1], 3.0, err_msg=box)
            getattr(options(window), box).setChecked(False)
            np.testing.assert_allclose(window._dropped_profiles[0]["curve"].getData()[1], 3.0 * x + 5.0)

    def test_an_older_pyqtgraph(self) -> None:
        """pyqtgraph 0.13 is allowed. Its transform is a method of a curve, and
        its first releases know no Subtract Mean: no box and no mode."""
        x = np.arange(64.0) / 2
        y = 3 + np.sin(2 * np.pi * x / 4)

        def of_a_curve(_curve, x, y):
            return np.fft.rfftfreq(len(x), x[1] - x[0]), np.abs(np.fft.rfft(y)) / len(x)

        graph = self.saved(x, y)
        del graph.curve.opts["subtractMeanMode"]
        with patch.object(pg.PlotDataItem, "_fourierTransform", of_a_curve):
            options(graph).fftCheck.setChecked(True)
            got_x, got_y = drawn(graph)
        np.testing.assert_allclose(got_x, np.fft.rfftfreq(64, 0.5))
        np.testing.assert_allclose(got_y, np.abs(np.fft.rfft(y)) / 64, atol=1e-12)
        menu = options(graph)
        older = SimpleNamespace(ctrl=SimpleNamespace(
            fftCheck=menu.fftCheck, derivativeCheck=menu.derivativeCheck, phasemapCheck=menu.phasemapCheck,
        ))
        self.assertEqual(list(plot_options.boxes(older)), ["fftMode", "derivativeMode", "phasemapMode"])
        self.assertEqual(
            plot_options.modes_on(older),
            {"subtractMeanMode": False, "fftMode": True, "derivativeMode": False, "phasemapMode": False},
        )
        self.assertEqual(plot_options.drawn_scales(older, 0.5), (2.0, 1.0))
        self.assertEqual(plot_options.range_to_keep(older), [])

    def test_the_mean_of_a_curve_with_a_missing_point(self) -> None:
        y = np.arange(10.0)
        y[4] = np.nan
        graph = self.saved(np.arange(10.0), y)
        options(graph).subtractMeanCheck.setChecked(True)
        np.testing.assert_allclose(drawn(graph)[1], y - np.nanmean(y))

    def test_clip_to_view_keeps_the_points_in_view(self) -> None:
        x = np.linspace(702.0, 712.0, 101)
        y = np.exp(-((x - 707) ** 2))
        for graph in (self.saved(x, y), self.saved(x[::-1], y[::-1])):
            graph.plot_widget.setXRange(703.0, 706.0, padding=0)
            options(graph).clipToViewCheck.setChecked(True)
            got, _y = drawn(graph)
            self.assertEqual(np.sum((got > 702.99) & (got < 706.01)), 31)
        # The signal along x goes up and down.
        options(graph).phasemapCheck.setChecked(True)
        graph.plot_widget.setXRange(0.5, 0.9, padding=0)
        got, _y = drawn(graph)
        signal = y[::-1][:-1]
        self.assertEqual(np.sum((got >= 0.5) & (got <= 0.9)), np.sum((signal >= 0.5) & (signal <= 0.9)))


class MeasureTests(GraphCase):
    x = np.arange(200.0)
    y = 5 + np.sin(2 * np.pi * np.arange(200.0) / 10)

    def scaled(self, kind: str):
        """A wave of 10 points, 10 points = 5 (µm); Δy as it is."""
        window = getattr(self, kind)(self.x, self.y)
        window.btn_measure.setChecked(True)
        window._measure_points_raw = [(20.0, 4.0), (30.0, 6.0)]
        if kind == "line":
            window.calibrate_distance(5.0, "µm")
        else:
            window.calibrate_current_measurement(5.0, 2.0)
        return window

    def test_distances_of_what_the_graph_draws(self) -> None:
        for kind in ("saved", "z", "line"):
            with self.subTest(kind):
                window = self.scaled(kind)
                self.assertAlmostEqual(window._reported_distance(10.0, "x"), 5.0)
                window._measure_points_raw = [(0.0, 0.0), (0.1, 0.5)]
                options(window).fftCheck.setChecked(True)
                self.assertAlmostEqual(window._reported_distance(0.1, "x"), 0.2)
                self.assertIn("Scaled Δx = 0.2", window.measurement_label.text())  # said at once
                window.btn_reciprocal_mode.setChecked(True)
                self.assertAlmostEqual(window._reported_distance(0.1, "x"), 5.0)
                window.btn_reciprocal_mode.setChecked(False)
                # The slope of the transform: the signal per 1/µm.
                options(window).derivativeCheck.setChecked(True)
                self.assertAlmostEqual(window._reported_distance(4.0, "y"), 2.0)
                options(window).fftCheck.setChecked(False)
                self.assertAlmostEqual(window._reported_distance(10.0, "x"), 5.0)
                self.assertAlmostEqual(window._reported_distance(2.0, "y"), 4.0)
                options(window).phasemapCheck.setChecked(True)
                self.assertAlmostEqual(window._reported_distance(2.0, "x"), 2.0)
                self.assertAlmostEqual(window._reported_distance(2.0, "y"), 4.0)

    def test_scale_asks_for_the_distances(self) -> None:
        for kind, box in itertools.product(("saved", "z"), ("fftCheck", "phasemapCheck")):
            window = self.scaled(kind)
            getattr(options(window), box).setChecked(True)
            with patch("pyathina.lineprofile.DistanceCalibrationDialog") as dialog:
                window.btn_set_scale.click()
                dialog.assert_not_called()
            self.assertIn("no distances", window.measurement_label.text())
            with self.assertRaises(ValueError):
                window.calibrate_current_measurement(0.2, 0.5)
            self.assertEqual(window.x_scale(), 0.5)

    def test_scale_with_a_slope_shown(self) -> None:
        window = self.saved(self.x, self.y)
        window.btn_measure.setChecked(True)
        options(window).derivativeCheck.setChecked(True)
        window._measure_points_raw = [(20.0, 0.0), (30.0, 0.5)]
        window.calibrate_current_measurement(5.0, 3.0)  # 0.5 per point is 1 per µm: the signal thrice
        self.assertAlmostEqual(window._reported_distance(0.5, "y"), 3.0)
        options(window).derivativeCheck.setChecked(False)
        self.assertAlmostEqual(window._reported_distance(2.0, "y"), 6.0)


class RegionTests(GraphCase):
    def test_a_region_of_other_numbers_is_refused(self) -> None:
        x = np.arange(100.0)
        window = self.line(x, 20 + 40 * np.exp(-(((x - 70) / 5) ** 2)))
        bar, results = window.operations_bar, []
        bar.result_ready.connect(lambda *result: results.append(result))
        maximum = next(entry[1] for entry in window.plot_widget.marquee._actions if entry[0] == "Maximum to one")
        with patch("pyathina.profile_operations.QMessageBox.information") as said:
            for box in ("phasemapCheck", "fftCheck"):
                getattr(options(window), box).setChecked(True)
                maximum(QRectF(50.0, 0.0, 11.0, 20.0))
                bar._start_normalization("max")
                self.assertIsNone(bar._region)
                self.assertIn("Y vs. Y'", said.call_args.args[2])
                getattr(options(window), box).setChecked(False)
            self.assertEqual((said.call_count, results), (4, []))
            # Turned on after the region was there.
            bar._start_normalization("max")
            options(window).fftCheck.setChecked(True)
            bar._apply_normalization()
            self.assertEqual((said.call_count, results), (5, []))
            options(window).fftCheck.setChecked(False)
            options(window).derivativeCheck.setChecked(True)  # x as it is
            maximum(QRectF(60.0, 0.0, 20.0, 20.0))
            self.assertEqual(said.call_count, 5)
        self.assertAlmostEqual(np.max(results[-1][1]), 1.0)


class LayerAxisTests(GraphCase):
    """Autoscale of a z profile sets x from the first to the last value."""

    def test_autoscale_shows_the_curve_as_drawn(self) -> None:
        z = np.arange(40.0)
        y = 10.0 + np.sin(2.0 * np.pi * z * 0.2)
        graph = self.z(z, y)
        for box, ends in (
            (None, (0.0, 39.0)), (options(graph).fftCheck, (0.0, 0.5)),
            (options(graph).phasemapCheck, (9.2306, 10.7694)), (options(graph).derivativeCheck, (0.5, 38.5)),
        ):
            with self.subTest(ends=ends):
                if box is not None:
                    box.setChecked(True)
                graph.autoscale()
                np.testing.assert_allclose(graph.plot_widget.viewRange()[0], ends, atol=1e-3)
                if box is not None:
                    box.setChecked(False)
        # A constant one without its mean is at 0.
        graph.set_profile(np.full(40, 7.0), z, (0, 1, 0, 1), "Fe")
        graph.autoscale()
        np.testing.assert_allclose(graph.plot_widget.viewRange()[1], (6.5, 7.5))
        options(graph).subtractMeanCheck.setChecked(True)
        graph.autoscale()
        np.testing.assert_allclose(graph.plot_widget.viewRange()[1], (-0.5, 0.5))

    def test_the_marker_of_the_layer_needs_the_axis_of_the_layers(self) -> None:
        z = np.arange(40.0)
        graph = self.z(z, np.sin(z))
        graph.set_current_frame(12)
        self.assertTrue(graph.current_index_line.isVisible())
        options(graph).fftCheck.setChecked(True)
        self.assertFalse(graph.current_index_line.isVisible())
        graph.set_current_frame(13)
        self.assertFalse(graph.current_index_line.isVisible())
        options(graph).fftCheck.setChecked(False)
        self.assertTrue(graph.current_index_line.isVisible())
        self.assertEqual(graph.current_index_line.value(), 13.0)

    def test_layers_below_zero_have_no_marker_on_a_log_axis(self) -> None:
        # An error each time: pyqtgraph has "no bounds" as a pair.
        graph = self.z(np.linspace(-5.0, -1.0, 9), np.arange(9.0))
        graph.set_current_frame(2)
        options(graph).logXCheck.setChecked(True)
        graph.set_current_frame(3)
        self.assertFalse(graph.current_index_line.isVisible())
        options(graph).logXCheck.setChecked(False)
        graph.set_current_frame(3)
        self.assertEqual(graph.current_index_line.value(), -3.5)

    def test_the_trace_of_an_xps_profile_needs_its_energies(self) -> None:
        graph = XPSProfileWindow()
        self.windows.append(graph)
        graph.set_profile(np.arange(40.0), np.arange(40.0), 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)")
        graph.btn_trace_dispersion.setChecked(True)
        self.assertTrue(graph._trace_line.isVisible())
        options(graph).fftCheck.setChecked(True)
        self.assertFalse(graph._trace_line.isVisible())
        options(graph).fftCheck.setChecked(False)
        self.assertTrue(graph._trace_line.isVisible())
        self.assertEqual(graph._trace_line.value(), 19.5)


class PointTraceTests(GraphCase):
    def test_point_trace_marks_only_places_on_the_line(self) -> None:
        window = self.line(np.arange(40.0), 5 + np.sin(np.arange(40.0)))
        window.show()
        trace = window.point_trace
        trace.set_enabled(True)
        window.btn_measure.setChecked(True)
        window._measure_points_raw = [(3.0, 5.0), (8.0, 5.0)]
        trace._hover_x = 20.0
        trace.update()
        self.assertEqual([kind for _x, _y, kind in trace._last], ["hover", "cursor1", "cursor2"])
        for box in ("fftCheck", "phasemapCheck"):
            getattr(options(window), box).setChecked(True)  # at once, without a move of the mouse
            self.assertEqual(trace._last, [], box)
            self.assertFalse(trace.graph_dot.isVisible())
            getattr(options(window), box).setChecked(False)
        for box in ("derivativeCheck", "subtractMeanCheck"):
            getattr(options(window), box).setChecked(True)
            self.assertEqual(trace._last[0][:2], (20.0, 0.0))
            x, y = drawn(window)
            np.testing.assert_allclose([values[0] for values in trace.graph_dot.getData()], [x[20], y[20]])
            getattr(options(window), box).setChecked(False)


class ExportTests(GraphCase):
    def rows(self, window) -> list[list[str]]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.csv"
            CSVExporter(window.plot_widget.getPlotItem()).export(str(path))
            with open(path, encoding="utf-8", newline="") as file:
                return list(csv.reader(file))

    def test_the_distances_of_a_scaled_line_profile(self) -> None:
        window = self.line(np.arange(6.0), np.arange(6.0) ** 2)
        window.scale_to_line_length(2.5, "µm")
        for box in ("fftCheck", "derivativeCheck"):  # the curve's own numbers, as Copy values
            rows = self.rows(window)
            np.testing.assert_allclose([float(row[0]) for row in rows[1:]], np.arange(6) / 2)
            np.testing.assert_allclose([float(row[1]) for row in rows[1:]], np.arange(6) ** 2)
            getattr(options(window), box).setChecked(True)

    def test_the_curves_and_not_the_lines_of_measure(self) -> None:
        x = np.arange(4.0)
        window = self.line(x, x**2)
        window.btn_measure.setChecked(True)
        window.mark_distance()
        window.point_trace.graph_dot.setData([1.0], [1.0])
        window.point_trace.graph_dot.show()
        self.assertEqual([len(row) for row in self.rows(window)], [2] * 5)
        window.set_comparison_profile(x, x + 100, label="Co")
        window.chk_compare_profile.setChecked(True)
        window.comparison_view.show()
        rows = self.rows(window)
        self.assertEqual(rows[0][2:], ["Co_x", "Co_y"])
        self.assertEqual([row[3] for row in rows[1:]], ["100", "101", "102", "103"])

    def test_a_curve_not_shown_is_not_written(self) -> None:
        window = self.saved(np.arange(3.0), np.arange(3.0) * (1 + 1j))
        self.assertEqual(len(self.rows(window)[0]), 4)
        window.set_curve_view("magnitude")
        self.assertEqual(len(self.rows(window)[0]), 2)


class MainWindowTests(MainWindowTestCase):
    def test_an_experiment_opens_with_the_whole_curve(self) -> None:
        x = np.arange(51.0)
        profile = xr.DataArray(5 + np.sin(x), dims=("distance",), coords={"distance": x}, name="Fe")
        item = self.window.experiment.add_profile(profile, name="Fe", kind="line_profile")
        window = self.window.display_saved_profile(item)
        self.assertEqual(len(self.window._current_workspace_layout_state()["profile_windows"]), 1)

        def kept():
            (state,) = self.window._current_workspace_layout_state()["profile_windows"].values()
            return state["view_range"]

        self.assertEqual(len(kept()), 2)
        for box in ("fftCheck", "derivativeCheck", "phasemapCheck", "subtractMeanCheck"):
            getattr(options(window), box).setChecked(True)
            self.assertEqual(kept(), [], box)
            getattr(options(window), box).setChecked(False)

    def test_the_fermi_edge_is_looked_for_in_energies(self) -> None:
        energy = np.linspace(700.0, 710.0, 101)
        edge = xr.DataArray(
            1 / (1 + np.exp((energy - 705) / 0.1)), dims=("energy",), name="Fe",
            coords={"energy": ("energy", energy, {"units": "eV", "long_name": "Kinetic energy"})},
        )
        item = self.window.experiment.add_profile(edge, name="Fe", kind="xps_profile")
        window = self.window.display_saved_profile(item)
        window.plot_widget.setXRange(704.0, 706.0, padding=0)
        ranges = []
        for on in (False, True):
            options(window).fftCheck.setChecked(on)
            with patch("pyathina.app_peak_fit.CalibrateDialog") as dialog, patch(
                "pyathina.app_peak_fit.ec.fermi_edge"
            ) as fermi_edge:
                self.window.open_profile_calibration(window)
                dialog.call_args.kwargs["fermi"]()
            ranges.append(fermi_edge.call_args.kwargs["fit_range"])
        np.testing.assert_allclose(ranges, [(704.0, 706.0), (700.0, 710.0)])


class AverageTests(GraphCase):
    X = np.arange(10.0)

    def averaged(self, first, *others):
        """A line profile's window with curves added, and Average ticked."""
        window = self.line(*first)
        for number, (x, y) in enumerate(others):
            window.add_dropped_profile(str(number), f"w{number + 2}", x, y, unit="px", label="distance (px)")
        plot = window.plot_widget.getPlotItem()
        plot.ctrl.averageGroup.setChecked(True)
        return window, plot

    def average(self, plot):
        (_count, line), = plot.avgCurves.values()
        self.assertTrue(line.isVisible())
        return line.getOriginalDataset()

    def test_the_mean_at_the_same_x(self) -> None:
        x, fine = self.X, np.linspace(0.0, 9.0, 19)
        for others, expected in (
            ([(x, x + 4.0)], x + 2.0),
            ([(x[::-1], x[::-1])], x),
            ([(x + 5.0, x + 5.0)], np.where(x >= 5.0, x, np.nan)),
            ([(fine, fine + 3.0), (x, x)], x + 1.0),
        ):
            _window, plot = self.averaged((x, x), *others)
            found_x, found = self.average(plot)
            np.testing.assert_allclose(found_x, x)
            np.testing.assert_allclose(found, expected)

    def test_on_a_log_axis_and_in_the_file(self) -> None:
        x = self.X + 1.0
        window, plot = self.averaged((x, np.full(10, 10.0)), (x, np.full(10, 1000.0)))
        plot.setLogMode(False, True)
        plot.ctrl.averageGroup.setChecked(False)
        plot.ctrl.averageGroup.setChecked(True)
        np.testing.assert_allclose(self.average(plot)[1], 505.0)
        (_count, line), = plot.avgCurves.values()
        np.testing.assert_allclose(line.getData()[1], np.log10(505.0))

    def test_of_power_spectra(self) -> None:
        # Of the mean of two waves half a period apart it was 0.
        x = np.arange(128.0)
        waves = [np.cos(2.0 * np.pi * x / 16.0 + phase) for phase in (0.0, np.pi)]
        window, plot = self.averaged(*((x, one) for one in waves))
        (_count, line), = plot.avgCurves.values()
        for average_first in (True, False):
            plot.ctrl.averageGroup.setChecked(average_first)
            plot.ctrl.fftCheck.setChecked(True)
            plot.ctrl.averageGroup.setChecked(True)
            (_count, line), = plot.avgCurves.values()
            frequency, drawn = line.getData()
            np.testing.assert_allclose(frequency, window.curve.getData()[0])
            np.testing.assert_allclose(drawn, window.curve.getData()[1], atol=1e-9)
            self.assertAlmostEqual(float(drawn[8]), 0.5, 9)
            np.testing.assert_allclose(self.average(plot)[1], 0.0, atol=1e-9)  # its numbers: of the curves
            plot.ctrl.fftCheck.setChecked(False)
            np.testing.assert_allclose(line.getData()[1], 0.0, atol=1e-9)
        plot.ctrl.fftCheck.setChecked(True)
        window.remove_dropped_profile(0)
        window.add_dropped_profile("c", "w3", x, 3.0 * waves[0], unit="px", label="distance (px)")
        (_count, line), = plot.avgCurves.values()
        self.assertAlmostEqual(float(line.getData()[1][8]), 1.0, 9)

    def test_it_follows_the_curves(self) -> None:
        x = self.X
        window, plot = self.averaged((x, np.full(10, 10.0)), (x, np.full(10, 1000.0)))
        window.set_profile(x, np.full(10, 2000.0), 1.0, "Fe", ((0.0, 0.0), (9.0, 0.0)), 1, x_label="distance (px)")
        np.testing.assert_allclose(self.average(plot)[1], 1500.0)
        window.add_dropped_profile("b", "w3", x, np.zeros(10), unit="px", label="distance (px)")
        np.testing.assert_allclose(self.average(plot)[1], 1000.0)
        window.remove_dropped_profile(0)
        np.testing.assert_allclose(self.average(plot)[1], 1000.0)
        window.curve.setVisible(False)
        np.testing.assert_allclose(self.average(plot)[1], 0.0)
        plot.clear()
        self.assertEqual(plot.items, [])

    def test_of_slopes(self) -> None:
        x = self.X
        _window, plot = self.averaged((x, x + 15.0), (x, 3.0 * x + 1000.0))
        for box in ("derivativeCheck", "phasemapCheck"):
            for average_first in (True, False):
                plot.ctrl.averageGroup.setChecked(average_first)
                getattr(plot.ctrl, box).setChecked(True)
                plot.ctrl.averageGroup.setChecked(True)
                (_count, line), = plot.avgCurves.values()
                np.testing.assert_allclose(line.getData()[1], 2.0, err_msg=box)
                getattr(plot.ctrl, box).setChecked(False)
                (_count, line), = plot.avgCurves.values()
                np.testing.assert_allclose(line.getData()[1], 2.0 * x + 507.5)

    def test_of_directions(self) -> None:
        # Of 179° and -179° it was 0°, the opposite direction.
        x, metadata = self.X, {"parameters": {"angle_period": 360.0}}
        window, plot = self.averaged((x, x))
        window.set_profile(
            x, np.full(10, 179.0), 1.0, "Fe", ((0.0, 0.0), (9.0, 0.0)), 1,
            x_label="distance (px)", analysis_metadata=metadata,
        )
        place = {"unit": "px", "label": "distance (px)"}
        window.add_dropped_profile("a", "w2", x, np.full(10, -179.0), **place, angle_period=360.0)
        np.testing.assert_allclose(self.average(plot)[1], 180.0)
        # At other x, between two points on both sides of the fold.
        window.update_dropped_profile(
            "a", "w2", np.arange(11.0) - 0.5, np.resize([179.0, -179.0], 11), **place, angle_period=360.0
        )
        np.testing.assert_allclose(self.average(plot)[1], 179.5)
        # One alone stays as it is; with a curve that holds no angles, the plain mean.
        window.remove_dropped_profile(0)
        np.testing.assert_array_equal(self.average(plot)[1], 179.0)
        window.add_dropped_profile("b", "w2", x, np.full(10, -179.0), **place)
        np.testing.assert_allclose(self.average(plot)[1], 0.0)

    def test_field_loops(self) -> None:
        field = np.concatenate((np.linspace(-5.0, 5.0, 21), np.linspace(5.0, -5.0, 21)))
        _window, plot = self.averaged((field, field), (field, field + 2.0))
        np.testing.assert_allclose(self.average(plot)[1], field + 1.0)
        straight = np.linspace(-5.0, 5.0, 31)  # one value at a field
        for first, other in ((field, straight), (straight, field)):
            _window, plot = self.averaged((first, first), (other, other))
            np.testing.assert_allclose(self.average(plot)[1], field, atol=1e-12)
        # Two loops over other fields: which branches belong together?
        _window, plot = self.averaged((field, field), (0.7 * field[::2], field[::2]))
        self.assertIsNone(self.average(plot)[1])


class DownsampleTests(GraphCase):
    def drawn(self, window, method: str, count: int, log_y: bool = False):
        plot = window.plot_widget.getPlotItem()
        plot.setDownsampling(ds=count, auto=False, mode=method)
        plot.setLogMode(False, log_y)
        x, y = window.curve.getData()
        return x, 10.0**y if log_y else y

    def test_the_last_points_and_those_beside_a_missing_one(self) -> None:
        x = np.linspace(700.0, 730.5, 62)
        last, missing = np.ones(62), np.ones(62)
        last[61] = missing[30] = 100.0
        missing[32] = np.nan
        for y, mean in ((last, 50.5), (missing, 25.75)):
            drawn_x, highest = self.drawn(self.saved(x, y), "peak", 5)
            self.assertEqual((highest.max(), highest.min()), (100.0, 1.0))
            self.assertEqual(drawn_x[-1], 730.5)
            _x, means = self.drawn(self.saved(x, y), "mean", 5)
            self.assertAlmostEqual(means.max(), mean)

    def test_the_mean_on_a_log_axis(self) -> None:
        window = self.saved(np.arange(10.0), np.tile([10.0, 1000.0], 5))
        np.testing.assert_allclose(self.drawn(window, "mean", 2, log_y=True)[1], 505.0)
        # Peak: the lowest a log axis can show.
        window = self.saved(np.arange(4.0), np.array([-1.0, 10.0, 100.0, 1000.0]))
        np.testing.assert_allclose(self.drawn(window, "peak", 4, log_y=True)[1], [1000.0, 10.0])

    def test_groups_that_are_full_are_as_before(self) -> None:
        x, y = np.arange(20.0), np.random.default_rng(1).normal(size=20)
        window = self.saved(x, y)
        for method in ("mean", "peak"):
            drawn_x, drawn_y = self.drawn(window, method, 5)
            groups = y.reshape(4, 5)
            if method == "mean":
                np.testing.assert_allclose(drawn_y, groups.mean(axis=1))
                np.testing.assert_allclose(drawn_x, [2.0, 7.0, 12.0, 17.0])
            else:
                np.testing.assert_allclose(drawn_y, np.column_stack((groups.max(axis=1), groups.min(axis=1))).ravel())
        # Other values, another number of points for one, and the whole curve again.
        window.curve.setData(x, 2.0 * y)
        np.testing.assert_allclose(self.drawn(window, "mean", 10)[1], 2.0 * y.reshape(2, 10).mean(axis=1))
        np.testing.assert_allclose(self.drawn(window, "mean", 1)[1], 2.0 * y)

    def test_auto_and_clip_to_view(self) -> None:
        x = np.arange(100000.0)
        y = np.ones(x.size)
        y[99999] = 7.0
        window = self.saved(x, y)
        plot = window.plot_widget.getPlotItem()
        plot.setDownsampling(auto=True, mode="peak")
        drawn_x, drawn_y = window.curve.getData()
        self.assertLess(drawn_x.size, x.size)
        self.assertEqual(drawn_y.max(), 7.0)
        plot.setClipToView(True)
        plot.setXRange(500.0, 520.0, padding=0.0)
        drawn_x, _y = window.curve.getData()  # near enough for every point
        self.assertLess(drawn_x.size, 100)
        self.assertTrue(np.isin(np.arange(500.0, 521.0), drawn_x).all())


if __name__ == "__main__":
    unittest.main()
