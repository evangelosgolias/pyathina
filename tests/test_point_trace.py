"""Point trace: a profile graph's mouse and Measure cursors as dots on the
image its line is drawn on."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPointF

from pyathina.models import ImageStack
from pyathina.point_trace import (
    axis_fraction,
    nearest_sample,
    point_on_line,
    sample_fraction,
)
from tests.main_window_case import MainWindowTestCase


class HelperTests(unittest.TestCase):
    def test_nearest_sample_within_half_a_step(self) -> None:
        samples = np.linspace(0.0, 8.0, 9)
        self.assertEqual(nearest_sample(samples, 4.2), 4)
        self.assertEqual(nearest_sample(samples, 8.4), 8)
        self.assertIsNone(nearest_sample(samples, 8.6))
        self.assertIsNone(nearest_sample(samples, -0.6))
        self.assertIsNone(nearest_sample([], 1.0))
        self.assertEqual(nearest_sample(samples[::-1], 1.0), 7)

    def test_axis_fraction_between_samples(self) -> None:
        energy = np.linspace(100.0, 110.0, 11)
        self.assertAlmostEqual(axis_fraction(energy, 102.5), 0.25)
        # A binding-energy axis falls along the line.
        self.assertAlmostEqual(axis_fraction(energy[::-1], 102.5), 0.75)
        self.assertIsNone(axis_fraction(energy, 99.0))
        self.assertIsNone(axis_fraction(energy, np.nan))

    def test_points_on_the_line(self) -> None:
        self.assertEqual(point_on_line(((2.0, 3.0), (10.0, 7.0)), 0.25), (4.0, 4.0))
        self.assertEqual(sample_fraction(4, 9), 0.5)
        self.assertEqual(sample_fraction(0, 1), 0.0)


class PointTraceWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="trace")
        )
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.app.processEvents()

    def draw_line(self, start, end) -> None:
        viewer = self.display.viewer
        viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        viewer.set_line_profile_defined(True)
        viewer.line_roi.show()
        viewer._update_line_profile_band()

    def hover(self, graph, x: float, y: float | None = None) -> None:
        """The mouse over the graph at x (and y, else mid-height)."""
        view_box = graph.point_trace.view_box
        if y is None:
            y = float(np.mean(view_box.viewRange()[1]))
        graph.point_trace._mouse_moved(view_box.mapViewToScene(QPointF(x, y)))

    def dots(self):
        return [
            (round(x, 6), round(y, 6), kind)
            for x, y, kind in self.display.viewer.point_trace_dots()
        ]

    def test_line_profile_hover_and_measure_cursors(self) -> None:
        self.draw_line((2.0, 3.0), (10.0, 3.0))
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        profile.show()
        self.app.processEvents()
        self.assertTrue(profile.btn_point_trace.isChecked())  # on by default
        distance = profile._x
        self.assertEqual(distance[0], 0.0)
        self.assertAlmostEqual(distance[-1], 8.0)

        self.hover(profile, 4.1)
        index = int(np.argmin(abs(distance - 4.1)))
        expected_x = 2.0 + 8.0 * index / (distance.size - 1)
        self.assertEqual(self.dots(), [(round(expected_x, 6), 3.0, "hover")])
        self.assertTrue(profile.point_trace.graph_dot.isVisible())
        spot = profile.point_trace.graph_dot.points()[0].pos()
        self.assertAlmostEqual(spot.x(), distance[index])
        self.assertAlmostEqual(spot.y(), profile._y[index])

        # The mouse leaves the graph: the dot goes.
        profile.point_trace.eventFilter(
            profile.point_trace._viewport, QEvent(QEvent.Type.Leave)
        )
        self.assertEqual(self.dots(), [])
        self.assertFalse(profile.point_trace.graph_dot.isVisible())

        # Measure: the two cursors as red and blue dots.
        profile.btn_measure.setChecked(True)
        profile._move_crosshair(0, 2.0, 0.0)
        profile._move_crosshair(1, 6.0, 0.0)
        self.assertEqual(
            self.dots(), [(4.0, 3.0, "cursor1"), (8.0, 3.0, "cursor2")]
        )
        self.hover(profile, 0.0)
        self.assertEqual(
            self.dots(),
            [(2.0, 3.0, "hover"), (4.0, 3.0, "cursor1"), (8.0, 3.0, "cursor2")],
        )
        # Off: no dots on the image, none on the graph.
        profile.btn_point_trace.setChecked(False)
        self.assertEqual(self.dots(), [])
        self.hover(profile, 4.0)
        self.assertEqual(self.dots(), [])
        self.assertFalse(profile.point_trace.graph_dot.isVisible())
        profile.btn_point_trace.setChecked(True)  # clicked: no hover dot yet
        self.assertEqual(
            self.dots(), [(4.0, 3.0, "cursor1"), (8.0, 3.0, "cursor2")]
        )
        self.hover(profile, 4.0)
        self.assertEqual(len(self.dots()), 3)
        profile.btn_measure.setChecked(False)
        self.assertEqual(self.dots(), [(6.0, 3.0, "hover")])
        # Hiding the graph takes its dots away.
        profile.hide()
        self.app.processEvents()
        self.assertEqual(self.dots(), [])

    def test_as_many_samples_in_a_window_of_any_size(self) -> None:
        # The line's end points go to the screen and back: one of 8 pixels
        # had 10 samples in place of 9 in some windows (2026-12-13).
        self.draw_line((2.0, 3.0), (10.0, 3.0))
        for width in range(420, 900, 20):
            self.display.resize(width, 400 + width % 170)
            self.app.processEvents()
            self.window.plot_line_profile()
            with self.subTest(width=width):
                np.testing.assert_allclose(self.window.line_profile_window._x, np.arange(9.0))

    def test_log_axes(self) -> None:
        self.draw_line((2.0, 3.0), (10.0, 3.0))
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        profile.show()
        self.app.processEvents()
        distance, values = profile._x, profile._y
        profile.plot_widget.getPlotItem().setLogMode(x=True, y=True)
        self.app.processEvents()
        # The view holds log10 of the values: the mouse at log10(4.1) is
        # over distance 4.1, and the dot sits on the drawn curve.
        self.hover(profile, float(np.log10(4.1)))
        index = int(np.argmin(abs(distance - 4.1)))
        expected_x = 2.0 + 8.0 * index / (distance.size - 1)
        self.assertEqual(self.dots(), [(round(expected_x, 6), 3.0, "hover")])
        spot = profile.point_trace.graph_dot.points()[0].pos()
        self.assertAlmostEqual(spot.x(), np.log10(distance[index]))
        self.assertAlmostEqual(spot.y(), np.log10(values[index]))
        # The sample nearest on screen: log10(1.445) is nearer log10(2) than
        # log10(1), though 1.445 is nearer 1.
        self.hover(profile, float(np.log10(1.445)))
        self.assertEqual(self.dots(), [(4.0, 3.0, "hover")])
        # The Measure cursors sit at log10 of their distances: their dots
        # are where distances 2 and 6 lie on the line.
        profile.btn_measure.setChecked(True)
        profile._move_crosshair(0, float(np.log10(2.0)), 0.0)
        profile._move_crosshair(1, float(np.log10(6.0)), 0.0)
        self.assertEqual(
            [dot for dot in self.dots() if dot[2] != "hover"], [(4.0, 3.0, "cursor1"), (8.0, 3.0, "cursor2")]
        )

    def test_the_dots_follow_the_line(self) -> None:
        self.draw_line((2.0, 3.0), (10.0, 3.0))
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        profile.show()
        profile.btn_measure.setChecked(True)
        profile._move_crosshair(0, 2.0, 0.0)
        profile._move_crosshair(1, 6.0, 0.0)
        self.draw_line((2.0, 1.0), (2.0, 9.0))
        self.window._on_display_line_changed(self.item_id)
        self.app.processEvents()
        self.assertEqual(
            self.dots(), [(2.0, 3.0, "cursor1"), (2.0, 7.0, "cursor2")]
        )

    def test_plane_profile_and_line_profile_share_the_image(self) -> None:
        self.draw_line((2.0, 3.0), (10.0, 3.0))
        self.window.plot_line_profile()
        self.window.plot_line_slice()
        profile = self.window.line_profile_window
        plane = self.window.line_slice_window
        profile.show()
        plane.show()
        self.app.processEvents()
        self.assertTrue(plane.btn_point_trace.isChecked())
        self.hover(plane, 2.0, float(plane._z_values[1]))
        self.assertEqual(self.dots(), [(4.0, 3.0, "hover")])
        plane.start_distance_measurement()
        first, second = plane._distance_measurement.targets
        first.setPos(1.0, 0.0)
        second.setPos(7.0, 0.0)
        self.assertIn((3.0, 3.0, "cursor1"), self.dots())
        self.assertIn((9.0, 3.0, "cursor2"), self.dots())
        # The line profile's mouse adds its dot; neither hides the other's.
        self.hover(profile, 8.0)
        self.assertEqual(len(self.dots()), 4)
        self.assertIn((10.0, 3.0, "hover"), self.dots())
        plane.stop_distance_measurement()
        self.assertEqual(
            sorted(self.dots()), [(4.0, 3.0, "hover"), (10.0, 3.0, "hover")]
        )

    def test_xps_profile_runs_from_low_to_high_kinetic_energy(self) -> None:
        # The line is drawn from high to low KE: the profile turns it round.
        self.draw_line((10.0, 3.0), (2.0, 3.0))
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_window
        self.display.viewer.show_xps_scale_markers((2.0, 3.0), (10.0, 3.0))
        xps.spin_epp.setValue(0.5)
        self.window.set_xps_scale_from_markers(xps)
        xps.show()
        self.app.processEvents()
        energy = xps._x
        self.assertLess(energy[0], energy[-1])
        self.hover(xps, float(energy[0]))
        self.assertEqual(self.dots(), [(2.0, 3.0, "hover")])
        self.hover(xps, float(energy[-1]))
        self.assertEqual(self.dots(), [(10.0, 3.0, "hover")])
        xps.btn_measure.setChecked(True)
        xps._move_crosshair(0, float(energy[0]), 0.0)
        xps._move_crosshair(1, float(0.5 * (energy[0] + energy[-1])), 0.0)
        self.assertIn((2.0, 3.0, "cursor1"), self.dots())
        self.assertIn((6.0, 3.0, "cursor2"), self.dots())

    def test_xps_dots_on_the_sampled_pixels_of_an_uneven_axis(self) -> None:
        # Column c lies at x = c + c²/40 and holds the value c, so the
        # spectrum's value is the column that the dot belongs on. The dots of
        # Dispersion and Point trace stood at that share of the line's length.
        array = ImageStack(np.ones((1, 12, 41)) * np.arange(41.0), name="uneven").data_array
        for turned in (False, True):
            with self.subTest(x_backwards=turned):
                place = lambda c: (c + c**2 / 40.0) * (-1.0 if turned else 1.0)
                stack = ImageStack.from_xarray(array.assign_coords(x=place(np.arange(41.0))), name="uneven")
                item_id = self.window.add_stack_to_experiment(stack)
                self.window.display_experiment_item(item_id)
                self.display = self.window.stack_display_windows[item_id]
                self.window._set_active_window(item_id)
                self.draw_line((place(0.0), 2.0), (place(40.0), 10.0))
                self.window.launch_xps_profile()
                xps = self.window.xps_profile_windows[item_id]
                self.display.viewer.show_xps_scale_markers((place(10.0), 6.0), (place(30.0), 6.0))
                xps.spin_epp.setValue(0.5)
                self.window.set_xps_scale_from_markers(xps)
                xps.show()
                self.app.processEvents()

                def right(column):
                    # Between two columns, as far between their places.
                    return float(np.interp(column, np.arange(41.0), place(np.arange(41.0)))), 2.0 + column / 5.0

                marker = self.display.viewer
                energy_of = lambda column: float(np.interp(column, xps._y, xps._x))
                xps.btn_trace_dispersion.setChecked(True)
                np.testing.assert_allclose(marker.xps_trace_marker_position(), right(20.0))
                xps._trace_line.setPos(energy_of(10.0))
                np.testing.assert_allclose(marker.xps_trace_marker_position(), right(10.0))
                # The dot dragged on the image: the energy of its pixel.
                marker.xps_trace_marker.setPos(*right(30.0))
                self.assertAlmostEqual(xps._trace_line.value(), energy_of(30.0))
                np.testing.assert_allclose(marker.xps_trace_marker_position(), right(30.0))

                sample = xps._x.size // 4
                self.hover(xps, float(xps._x[sample]))
                xps.btn_measure.setChecked(True)
                xps._move_crosshair(0, energy_of(30.0), 0.0)
                dots = {kind: (x, y) for x, y, kind in self.dots()}
                np.testing.assert_allclose(dots["hover"], right(xps._y[sample]), atol=1e-6)
                np.testing.assert_allclose(dots["cursor1"], right(30.0), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
