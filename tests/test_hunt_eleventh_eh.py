"""The eleventh hunt, reader EH: profiles, from the image to what is saved,
measured and copied. The right answers are worked out by hand."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox

from pyathina.analysis import get_analysis_metadata
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.profile_operations import FormulaDialog, aligned_profile_values
from pyathina.profileviewer import SavedProfileWindow
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase, measured


class CopyComplexValuesTests(unittest.TestCase):
    """EH1: Copy values of a complex curve (Real + imaginary) took the
    imaginary part as it is drawn: its log10 on a log axis, and with
    Downsample on other points."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_values_whatever_the_graph_makes_of_them(self) -> None:
        window = SavedProfileWindow(
            "id", "psi", np.arange(4.0), np.array([1 + 10j, 2 + 100j, 3 + 1000j, 4 + 10j]),
            x_label="x (px)", y_label="Signal", profile_type="wave", source_name="psi",
        )
        self.addCleanup(window.deleteLater)
        plot = window.plot_widget.getPlotItem()
        for prepare in (
            lambda: None,
            lambda: plot.setLogMode(y=True),
            lambda: plot.setDownsampling(ds=2, auto=False),
        ):
            prepare()
            rows = [line.split("\t") for line in window.profile_values_text().splitlines()]
            self.assertEqual(rows[0], ["x (px)", "Signal", "Signal (imaginary)"])
            self.assertEqual([float(row[1]) for row in rows[1:]], [1.0, 2.0, 3.0, 4.0])
            self.assertEqual([float(row[2]) for row in rows[1:]], [10.0, 100.0, 1000.0, 10.0])


class LiveProfileCase(MainWindowTestCase):
    """Images in a main window, with a line or an area drawn on them."""

    def _image(self, name, data, *, z=None, z_units="", z_name="", xy=1.0, xy_units="", attrs=None):
        """An image dataset in its window: ``xy`` is the size of a pixel."""
        stack = ImageStack(np.asarray(data, dtype=float), name=name)
        array = stack.data_array
        axes = {
            "z": (array.z.values if z is None else z, z_units, z_name),
            "y": (array.y.values * xy, xy_units, ""),
            "x": (array.x.values * xy, xy_units, ""),
        }
        array = array.assign_coords({
            axis: xr.DataArray(
                np.asarray(values, dtype=float), dims=(axis,),
                attrs={**array.coords[axis].attrs, **({"units": units} if units else {}),
                       **({"long_name": long_name} if long_name else {})},
            )
            for axis, (values, units, long_name) in axes.items()
        })
        array.attrs = {**array.attrs, **(attrs or {})}
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        return item_id, self.window.stack_display_windows[item_id]

    def _area(self, display, bounds) -> None:
        self.window._set_active_window(display.item_id, display)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": bounds})

    def _line(self, display, start, end) -> None:
        self.window._set_active_window(display.item_id, display)
        display.viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        display.viewer.set_line_profile_defined(True)


class FlippedStackOnItsOwnScaleTests(LiveProfileCase):
    """EH2: a Z profile on a scale set by hand (Set scale) was mirrored on it
    by Flip Stack: the peak at 710 eV read 714."""

    def _profile(self, values, z, **axis):
        """The Z profile of a stack whose layers hold ``values``."""
        data = np.asarray(values)[:, None, None] * np.ones((len(values), 6, 6))
        _item_id, display = self._image("scan", data, z=z, **axis)
        self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        return display, self.window.z_profile_window

    def test_the_peak_keeps_its_energy(self) -> None:
        heights = 100.0 - np.abs(np.arange(21.0) - 8.0)  # the peak is layer 8
        for z, units in ((np.linspace(700.0, 720.0, 21), "eV"), (np.arange(21.0), "")):
            display, profile = self._profile(heights, z, z_units=units)
            profile.set_z_display_scale(start=702.0, step=1.0)
            self.assertEqual(profile._x[np.argmax(profile._y)], 710.0)
            self.window.flip_active_stack()  # layer 8 is layer 12 now
            self.assertEqual(int(np.argmax(profile._y)), 12)
            self.assertEqual(profile._x[12], 710.0)
            np.testing.assert_allclose(profile._x[[0, -1]], [722.0, 702.0])
            display.set_frame(12)
            self.assertEqual(profile.current_value_text.toPlainText(), "710")
            self.window.flip_active_stack()
            np.testing.assert_allclose(profile._x[[0, 8, -1]], [702.0, 710.0, 722.0])

    def test_uneven_energies(self) -> None:
        z = np.concatenate([np.arange(700.0, 708.0), np.linspace(708.0, 709.2, 13)])
        _display, profile = self._profile(np.arange(1.0, 22.0) ** 2, z, z_units="eV")
        profile.set_z_display_scale(start=702.0, step=0.46)
        energy_of = dict(zip(profile._y.tolist(), profile._x.tolist()))
        self.window.flip_active_stack()
        self.assertEqual(profile._y[0], 441.0)
        for value, energy in zip(profile._y.tolist(), profile._x.tolist()):
            self.assertAlmostEqual(energy_of[value], energy, places=9)


class ScaleOfAnotherAxisTests(LiveProfileCase):
    """EH3: Measure kept a scale set from the two cursors when the axis under
    them was counted anew: 1 µm read "Scaled Δx = 0.05"."""

    @staticmethod
    def _readout(window, first: float, second: float) -> str:
        """The distances Measure reads with its cursors at two x values."""
        window._measure_points_raw = [(first, 0.0), (second, 0.0)]
        window._redraw_measurement()
        return window.measurement_label.text().split("</span> | ")[-1]

    def test_z_profile(self) -> None:
        data = np.arange(21.0)[:, None, None] * np.ones((21, 6, 6))
        _item_id, display = self._image("scan", data)
        self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        profile.btn_measure.setChecked(True)
        self._readout(profile, 5.0, 15.0)
        profile.calibrate_current_measurement(5.0, 0.0)  # ten layers are 5 eV
        self.assertEqual(self._readout(profile, 0.0, 4.0), "Scaled Δx = 2 | Δy = 0")
        self._area(display, (0.0, 0.0, 2.0, 2.0))  # moved: the scale stays
        self.assertEqual(self._readout(profile, 0.0, 4.0), "Scaled Δx = 2 | Δy = 0")
        profile.set_z_display_scale(start=700.0, step=0.5)  # eV themselves
        self.assertEqual(self._readout(profile, 702.5, 707.5), "Δx = 5 | Δy = 0")
        self.assertIn("no manual scale set", profile.scale_status_label.text())

    def test_saved_profile(self) -> None:
        def curve(x, units):
            return xr.DataArray(
                np.sin(x), dims=("distance",),
                coords={"distance": ("distance", x, {"units": units, "long_name": "distance"})},
            )

        item = self.window.experiment.add_profile(
            curve(np.arange(101.0), "px"), name="line", kind="line profile"
        )
        profile = self.window.display_saved_profile(item)
        profile.btn_measure.setChecked(True)
        self._readout(profile, 20.0, 40.0)
        profile.calibrate_current_measurement(1.0, 0.0)  # 20 px are 1 µm
        # Other values, or all moved: 20 px are 1 µm still.
        for x in (np.arange(101.0), np.arange(101.0) + 3.0):
            item.profile = curve(x, "px") * 2.0
            item.profile.coords["distance"].attrs = {"units": "px", "long_name": "distance"}
            self.window._refresh_views_of_item(item)
            self.assertEqual(self._readout(profile, 10.0, 50.0), "Scaled Δx = 2 | Δy = 0")
        # The axis itself in µm, or in half as many px of twice the size.
        for x, units, readout in (
            (np.arange(101.0) * 0.05, "µm", "Δx = 2 | Δy = 0"), (np.arange(101.0) * 0.5, "px", "Δx = 2 | Δy = 0")
        ):
            item.profile = curve(np.arange(101.0), "px")
            self.window._refresh_views_of_item(item)
            self._readout(profile, 20.0, 40.0)
            profile.calibrate_current_measurement(1.0, 0.0)
            item.profile = curve(x, units)
            self.window._refresh_views_of_item(item)
            self.assertEqual(self._readout(profile, 1.0, 3.0), readout)


class SavedProfileInfoTests(LiveProfileCase):
    """EH4: the line above a saved profile's graph kept the number of points
    (and "complex") of when the window was opened."""

    def test_the_line_and_the_title_follow_the_data(self) -> None:
        def curve(values):
            return xr.DataArray(np.asarray(values), dims=("x",), coords={"x": np.arange(float(len(values)))})

        item = self.window.experiment.add_profile(curve([1 + 1j, 2 + 2j, 3 + 3j]), name="psi", kind="wave")
        profile = self.window.display_saved_profile(item)
        self.assertEqual(profile.info_label.text(), "Saved wave | Source: psi | Points: 3 | complex")
        item.profile = curve([1.0, 2.0])
        self.window._refresh_views_of_item(item)
        self.assertEqual(profile.info_label.text(), "Saved wave | Source: psi | Points: 2")
        self.assertEqual(profile.windowTitle(), "Saved profile - psi")


class ZoomAfterAClickTests(LiveProfileCase):
    """EH5: a click on the image took the zoom away from the graph of its t
    profile, and of its z profile on a scale set by hand."""

    def _zoom_stays(self, profile, display) -> None:
        box = profile.plot_widget.getPlotItem().getViewBox()
        box.setRange(xRange=(701.0, 702.0), yRange=(3.0, 5.0), padding=0.0)
        display.activated.emit(display.item_id)
        np.testing.assert_allclose(box.viewRange(), [[701.0, 702.0], [3.0, 5.0]], atol=1e-6)
        self._area(display, (0.0, 0.0, 2.0, 2.0))  # another area: shown whole
        self.assertGreater(np.ptp(box.viewRange()[0]), 2.0)

    def test_z_profile_on_its_own_scale(self) -> None:
        layers = np.arange(6.0)[:, None, None]
        _item_id, display = self._image("scan", layers * np.arange(1.0, 7.0) * np.ones((6, 6, 6)))
        self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        profile.set_z_display_scale(start=700.0, step=1.0)
        self._zoom_stays(profile, display)
        self.assertEqual(profile._x[0], 700.0)

    def test_t_profile(self) -> None:
        chunks = np.arange(5.0)[:, None, None, None] * np.arange(1.0, 7.0) * np.ones((5, 2, 6, 6))
        data = xr.DataArray(chunks, dims=("t", "z", "y", "x"), coords={"t": 700.0 + np.arange(5.0)})
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(data, name="four"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_t_profile()
        self._zoom_stays(self.window.t_profile_window, display)


class ScaleWhileSpacingTests(unittest.TestCase):
    """EH6: with Spacing on, Scale (and a scale that went) brought back the
    two cursors that Spacing had put away; one dragged by mistake replaced
    the spacings' average."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_cursors_stay_away(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.deleteLater)
        distance = np.arange(101.0)
        window.set_profile(distance, np.sin(distance), 0.0, "grating", ((0.0, 0.0), (100.0, 0.0)), 1)
        window.btn_measure_avg.setChecked(True)
        for x in (5.0, 25.0, 45.0):
            window._add_average_position(x)
        window.scale_to_line_length(5.0, "µm")  # 0.05 µm a pixel
        self.assertEqual(window._measure_items, [])
        self.assertIn("scaled average=1, ", window.measurement_label.text())
        window.reset_scale()
        self.assertEqual(window._measure_items, [])
        self.assertNotIn("scaled", window.measurement_label.text())
        window.btn_measure_avg.setChecked(False)
        self.assertEqual(len(window._measure_crosshairs), 2)


class LineAfterASpaceTests(LiveProfileCase):
    """EH7: the line of a profile stayed on the image after its last profile
    window was closed, when a space had hidden the line profile before."""

    def test_the_line_goes_with_its_last_profile(self) -> None:
        window = self.window
        window.show_workplace_spaces()
        pattern = np.add.outer(np.arange(20.0), np.arange(30.0))[None]
        _item, first = self._image("A", pattern)
        self._line(first, (2.0, 2.0), (25.0, 15.0))
        window.plot_line_profile()
        with patch.object(QInputDialog, "getText", return_value=("second", True)):
            window.create_workplace_space()
        self.app.processEvents()
        self.assertFalse(window.line_profile_window.isVisible())
        _item, second = self._image("B", pattern)
        self._line(second, (2.0, 2.0), (25.0, 15.0))
        window.plot_line_profile()
        window.plot_line_slice()
        self.assertTrue(window.line_profile_window.isVisible())
        window.line_profile_window.close()
        self.assertTrue(second.viewer.has_line_profile_roi())  # the plane profile's
        window.line_slice_window.close()
        self.assertFalse(second.viewer.has_line_profile_roi())


class PlaneReportOfAnotherStackTests(LiveProfileCase):
    """EH8: with Measure on over a plane profile, the report kept the scale of
    the stack before (Set scale…) when the plane of another one was drawn."""

    def test_the_report_lets_the_scale_go(self) -> None:
        window = self.window
        data = np.arange(5.0)[:, None, None] * np.ones((5, 20, 60))
        _item, first = self._image("in px", data, xy_units="px")
        self._line(first, (5.0, 10.0), (45.0, 10.0))
        window.plot_line_slice()
        plane = window.line_slice_window
        window.start_active_measurement("distance")
        for target, x in zip(plane._distance_measurement.targets, (10.0, 20.0)):
            target.setPos(x, 2.0)
        plane.set_measurement_scale(1.0)  # 10 px are 1 µm
        self.assertEqual(measured(plane.measurement_panel), {"Axes (px)": ["10", "10", "0"], "Scaled (Real)": ["1", "1", "0"]})
        _item, second = self._image("in µm", data, xy=0.1, xy_units="µm")
        self._line(second, (0.5, 1.0), (4.5, 1.0))
        window.plot_line_slice()
        self.assertEqual(plane._x_label, "distance (µm)")
        # Where the cursors are, and no scale.
        self.assertEqual(measured(plane.measurement_panel), {"Axes": ["10 µm", "10 µm", "0"]})

    def test_the_values_on_a_plane_whose_z_falls(self) -> None:
        window = self.window
        for name, z in (("rising", np.arange(700.0, 705.0)), ("falling", np.arange(704.0, 699.0, -1.0))):
            with self.subTest(name):
                data = z[:, None, None] * np.ones((5, 20, 60))
                _item, display = self._image(name, data, z=z)
                self._line(display, (5.0, 10.0), (45.0, 10.0))
                window.plot_line_slice()
                plane = window.line_slice_window
                window.start_active_measurement("distance")
                for target, energy in zip(plane._distance_measurement.targets, (701.0, 703.0)):
                    target.setPos(10.0, energy)
                panel = plane.measurement_panel
                self.assertEqual([label.text() for label in panel.lbl_pixels[:2]], ["value 701", "value 703"])
                self.assertEqual(panel.lbl_difference.text(), "2")


class ExpressionBesideOtherCurvesTests(LiveProfileCase):
    """Expression… on a line profile with other curves on its graph."""

    def setUp(self) -> None:
        super().setUp()
        _item, display = self._image("ramp", np.arange(30.0) * np.ones((1, 10, 30)))
        self._line(display, (0.0, 5.0), (20.0, 5.0))
        self.window.plot_line_profile()
        self.profile = self.window.line_profile_window

    def _add(self, name, values):
        curve = xr.DataArray(
            np.asarray(values, dtype=float), dims=("distance",),
            coords={"distance": ("distance", np.arange(float(len(values))), {"units": "px"})},
        )
        item = self.window.experiment.add_profile(curve, name=name, kind="line profile")
        self.window._add_dropped_profiles(self.profile, [item.item_id])

    def _calculate(self, expression: str):
        """The curve saved, or None, and the message shown, or None."""
        before = {item.item_id for item in self.window.experiment.items()}
        with (
            patch.object(FormulaDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(QMessageBox, "warning") as warned,
        ):
            self.profile.operations_bar._show_formula_dialog(expression=expression)
        saved = [item for item in self.window.experiment.items() if item.item_id not in before]
        return saved[0] if saved else None, warned.call_args

    def test_a_curve_without_values_does_not_matter_to_w1(self) -> None:
        """EH9: "Cannot use w2" for w1 / 2, since w2 had one point."""
        self._add("one point", [3.0])
        saved, warned = self._calculate("w1 / 2")
        self.assertIsNone(warned)
        np.testing.assert_allclose(saved.profile.values, np.arange(21.0) / 2.0, atol=1e-12)
        saved, warned = self._calculate("w1 / w2")
        self.assertIsNone(saved)
        self.assertIn("Cannot use w2", warned.args)

    def test_the_record_names_compare_only_for_its_curve(self) -> None:
        """EH10: with Compare on but without a curve, w2 is the added one;
        the record named the path in Compare's box for it."""
        self._add("flat", [2.0] * 21)
        self.profile.edit_compare_path.setText("root/no such image")
        self.profile.chk_compare_profile.setChecked(True)
        saved, _warned = self._calculate("w1 / w2")
        np.testing.assert_allclose(saved.profile.values, np.arange(21.0) / 2.0, atol=1e-12)
        record = get_analysis_metadata(saved)["parameters"]["profile_operation"]
        self.assertEqual(record["line_labels"], {"w2": "flat"})
        self.assertNotIn("comparison_path", record)
        _item, _display = self._image("ones", np.ones((1, 10, 30)))
        self.profile.edit_compare_path.setText("root/ones")
        self.profile.comparison_requested.emit()
        saved, _warned = self._calculate("w1 / w2")
        record = get_analysis_metadata(saved)["parameters"]["profile_operation"]
        self.assertEqual(record["comparison_path"], "root/ones")
        np.testing.assert_allclose(saved.profile.values, np.arange(21.0), atol=1e-12)


class CompareOfTheImageMeasuredTests(LiveProfileCase):
    """Compare on a profile window that goes from image to image."""

    def _complex(self, name, phase: float, view: str):
        item_id, display = self._image(name, np.ones((2, 8, 8)))
        stack = ImageStack(np.full((2, 8, 8), 5.0 * np.exp(1j * phase)), name=name)
        item = self.window.experiment.update_stack(item_id, stack, update_name=False, whole=True)
        self.window._refresh_views_of_item(item)
        display.set_complex_view(view)
        return item_id, display

    def _compare(self, profile, item_id) -> None:
        profile.edit_compare_path.setText(self.window.experiment.item_path(item_id))
        profile.chk_compare_profile.setChecked(True)

    def test_the_part_of_the_image_measured_now(self) -> None:
        """EH11: a click on an image shown as phase drew its z profile with
        the magnitude of Compare's image, the part of the image before."""
        _item, phases = self._complex("A", 0.5, "phase")
        other, _display = self._complex("B", 0.25, "magnitude")
        _item, real = self._image("real", np.ones((2, 8, 8)))
        for display in (phases, real):
            self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        self._compare(profile, other)
        np.testing.assert_allclose(profile._comparison_y, 5.0)  # what B's window shows
        phases.activated.emit(phases.item_id)
        np.testing.assert_allclose(profile._y, 0.5)
        np.testing.assert_allclose(profile._comparison_y, 0.25)

    def test_the_part_that_the_compared_image_shows(self) -> None:
        """EH13: on a real image's profile, Compare draws the part of a
        complex one that its window shows; Show as changed there, the curve
        stayed of the part before."""
        other, display = self._complex("B", 0.25, "magnitude")
        _item, real = self._image("real", np.ones((2, 8, 8)))
        self._area(real, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        self._line(real, (0.0, 4.0), (6.0, 4.0))
        self.window.plot_line_profile()
        for profile in (self.window.z_profile_window, self.window.line_profile_window):
            self._compare(profile, other)
            np.testing.assert_allclose(profile._comparison_y, 5.0)
        display.set_complex_view("phase")
        for profile in (self.window.z_profile_window, self.window.line_profile_window):
            np.testing.assert_allclose(profile._comparison_y, 0.25)
            self.assertIn("B_phase", profile._comparison_label)

    def test_a_line_after_one_on_a_plane_profile(self) -> None:
        """EH11: Compare had no curve on the line profile of an image when
        the one before was along a line on the plane profile."""
        item_id, display = self._image("ramp", np.arange(12.0) * np.ones((5, 10, 12)))
        self._line(display, (0.0, 5.0), (11.0, 5.0))
        self.window.plot_line_slice()
        plane = self.window.line_slice_window
        plane._set_line_roi_points(QPointF(1.0, 1.0), QPointF(8.0, 3.0))
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        profile = self.window.line_profile_window
        self._compare(profile, item_id)
        self.assertEqual(profile._comparison_y.size, 0)  # none for a plane profile
        self.window._set_active_window(item_id, display)
        self.window.launch_line_profile_shortcut()  # L
        np.testing.assert_allclose(profile._comparison_y, np.arange(12.0), atol=1e-12)


class XPSProfileInASecondWindowTests(LiveProfileCase):
    """EH12: an XPS profile whose line was moved in a second window of its
    image, on another layer, kept the start voltage of the first window's
    layer (10 eV off), and went back to that layer with the next step."""

    def test_it_is_of_the_window_with_the_line(self) -> None:
        columns = np.arange(100.0)
        peak = np.exp(-0.5 * ((columns - 50.0) / 5.0) ** 2)
        item_id, first = self._image(
            "disp", np.array([1.0, 2.0, 3.0])[:, None, None] * peak * np.ones((3, 20, 100)),
            attrs={"Start Voltage": [100.0, 110.0, 120.0], "Energy Per Pixel": 0.01},
        )
        self._line(first, (10.0, 10.0), (90.0, 10.0))
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_windows[item_id]
        first.viewer.show_xps_scale_markers((20.0, 10.0), (80.0, 10.0))  # the middle is column 50
        profile.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(profile)

        def top() -> tuple[float, float]:
            place = int(np.argmax(profile._y))
            return round(float(profile._x[place]), 6), round(float(profile._y[place]), 6)

        self.assertEqual(top(), (100.0, 1.0))
        self.window.display_experiment_item(item_id)
        (second,) = self.window.additional_stack_display_windows.values()
        second.set_frame(1)
        self._line(second, (10.0, 5.0), (90.0, 5.0))
        second.viewer._emit_line_profile_finished()
        self.assertEqual(top(), (110.0, 2.0))
        second.set_frame(2)
        self.assertEqual(top(), (120.0, 3.0))
        self.assertEqual(profile.spin_layer.value(), 2)
        # EH23: Dispersion's dot is where the line is, not in both windows.
        profile.btn_trace_dispersion.setChecked(True)
        self.assertEqual([w.viewer.xps_trace_marker.isVisible() for w in (first, second)], [False, True])
        profile.spin_stv.setValue(95.0)  # typed: for every layer and window
        self._line(first, (10.0, 6.0), (90.0, 6.0))
        self.assertEqual(top(), (95.0, 1.0))
        self.assertEqual([w.viewer.xps_trace_marker.isVisible() for w in (first, second)], [True, False])
        profile.close()  # and nothing of the scale stays on either
        for display in (first, second):
            self.assertFalse(display.viewer.xps_trace_marker.isVisible())
            self.assertEqual([item for item in display.viewer._xps_guide_items if item.isVisible()], [])

    def test_after_a_space_hid_it_while_the_layer_changed(self) -> None:
        columns = np.arange(100.0)
        peak = np.exp(-0.5 * ((columns - 50.0) / 5.0) ** 2)
        item_id, display = self._image(
            "disp", np.array([1.0, 2.0, 3.0])[:, None, None] * peak * np.ones((3, 20, 100)),
            attrs={"Start Voltage": [100.0, 110.0, 120.0], "Energy Per Pixel": 0.01},
        )
        self._line(display, (10.0, 10.0), (90.0, 10.0))
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_windows[item_id]
        display.viewer.show_xps_scale_markers((20.0, 10.0), (80.0, 10.0))
        profile.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(profile)
        profile._suppress_hidden_signal_once = True  # hidden as Spaces does it
        profile.hide()
        display.set_frame(2)
        profile.show()
        self.window._replot_live_profiles({item_id})  # as Spaces does it for those that come back
        self.assertAlmostEqual(float(profile._x[np.argmax(profile._y)]), 120.0, places=6)


class EndOfAComparedSpectrumTests(LiveProfileCase):
    """EH14: w1 / w2 of an XPS profile had no value at its first or last
    point: Compare's energy there was 1e-16 eV off. (Of the energies of a
    line at low start voltages, most lines lost one.)"""

    def _dispersive(self, name: str, size: int, per_pixel: float):
        """8 µm x 2 µm in pixels of ``size`` x 0.05 µm, the first one's outer
        edges at 0."""
        columns, rows = 160 // size, 40 // size
        x = (np.arange(columns) + 0.5) * 0.05 * size
        item_id, display = self._image(
            name, np.exp(-((x - 3.0) ** 2)) * np.ones((1, rows, columns)),
            attrs={"Start Voltage": 1.5, "Energy Per Pixel": per_pixel},
        )
        item = self.window.experiment.get(item_id)
        y = (np.arange(rows) + 0.5) * 0.05 * size
        array = item.stack.data_array.assign_coords(
            x=("x", x, {"units": "µm"}), y=("y", y, {"units": "µm"})
        )
        item = self.window.experiment.update_stack(
            item_id, ImageStack.from_xarray(array, name=name), update_name=False, whole=True
        )
        self.window._refresh_views_of_item(item)
        return item_id, display

    def test_both_ends_have_a_partner(self) -> None:
        fine, display = self._dispersive("fine", 1, 0.01)
        binned, _display = self._dispersive("binned", 2, 0.02)
        self._line(display, (1.0, 1.0), (7.0, 1.0))
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_windows[fine]
        display.viewer.show_xps_scale_markers((1.3, 1.0), (6.1, 1.2))
        profile.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(profile)
        profile.edit_compare_path.setText(self.window.experiment.item_path(binned))
        profile.chk_compare_profile.setChecked(True)
        for step in range(12):
            self._line(display, (0.5 + 0.11 * step, 0.4 + 0.07 * step), (6.0 + 0.13 * step, 1.5 - 0.09 * step))
            x, _y, ((_name, energies, values),) = profile._operation_profile_data()
            np.testing.assert_allclose(energies[[0, -1]], x[[0, -1]], rtol=0.0, atol=1e-12)
            self.assertFalse(np.isnan(aligned_profile_values(x, energies, values)).any())


class PresetOffTheImageTests(LiveProfileCase):
    """EH15: Presets > Restore saved parameters said "Restored" when the area
    of the preset lies off the image, and the graph stayed that of another."""

    def test_it_says_so_and_leaves_the_image_alone(self) -> None:
        data = np.ones((3, 20, 30))
        _item, large = self._image("large", data, xy=0.5, xy_units="µm")
        self._area(large, (8.0, 5.0, 3.0, 3.0))
        self.window.plot_z_profile()
        self.window.save_z_profile_parameters()
        item_id, small = self._image("small", data, xy=0.1, xy_units="µm")
        self.window._set_active_window(item_id, small)
        self.window.restore_z_profile_parameters()
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Saved parameters not restored on small: their area is off this image.",
        )
        self.assertIsNone(small.viewer.selection_geometry())
        self.assertEqual(self.window.z_profile_window._stack_name, "large")


class CompareOnLogAxesTests(LiveProfileCase):
    """EH16: Compare's curve stayed on linear axes when the graph's went
    logarithmic: compared with itself, a curve from 1 to 100 went on to
    10^100, and the right axis read "inf" at its last value, 1000."""

    def test_a_curve_compared_with_itself_lies_on_itself(self) -> None:
        x, y = np.arange(1.0, 101.0), 10.0 ** np.linspace(1.0, 3.0, 100)
        line = LineProfileWindow()
        line.set_profile(x, y, 0.0, "decades", ((1.0, 0.0), (100.0, 0.0)), 1)
        z = ZProfileWindow()
        z.set_profile(y, x, (0.0, 0.0, 1.0, 1.0), "decades")
        for window, compared in ((line, (x, y)), (z, (y, x))):
            self.addCleanup(window.deleteLater)
            window.chk_compare_profile.setChecked(True)
            window.set_comparison_profile(*compared)
            window.show()
            graph = window.plot_widget.getPlotItem()
            for log in ((False, True), (True, True), (True, False), (False, False)):
                graph.setLogMode(*log)
                shown = [np.log10(values) if on else values for values, on in zip((x, y), log)]
                self.assertTrue(self._wait_until(
                    lambda: np.allclose(window.comparison_curve.getData()[1], shown[1])
                    and np.allclose(window.comparison_curve.getData()[0], shown[0])
                ))
                window.grab()  # (new ranges are found when it is painted)
                for curve_view in (graph.vb, window.right_axis.view):
                    for (low, high), values in zip(curve_view.viewRange(), shown):
                        margin = 0.11 * np.ptp(values)
                        self.assertTrue(values[0] - margin <= low <= values[0] + 1e-9, (log, low, high))
                        self.assertTrue(values[-1] - 1e-9 <= high <= values[-1] + margin, (log, low, high))
                # Drawn again, by a line or area moved, it stays so.
                window.set_comparison_profile(*compared)
                np.testing.assert_allclose(window.comparison_curve.getData()[1], shown[1])


class StatisticAfterOpenTests(LiveProfileCase):
    """EH17: a z profile saved as the sum of its area came back from Open as
    the mean, which the Profilers panel starts with."""

    def test_a_sum_stays_a_sum(self) -> None:
        window = self.window
        statistic = window.processing.cmb_zprofile_stat
        item_id, display = self._image("scan", np.arange(1.0, 4.0)[:, None, None] * np.ones((3, 8, 8)))
        statistic.setCurrentIndex(statistic.findData("sum"))
        self._area(display, (0.6, 0.6, 1.8, 0.8))  # 2 x 1 pixels
        window.plot_z_profile()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sum.h5"
            self.assertTrue(window.save_experiment_file(path))
            # As in the next session: the panel is on the preferences' mean.
            window.z_profile_window.close()
            statistic.setCurrentIndex(statistic.findData("mean"))
            with patch.object(type(window), "_confirm_unsaved_experiment_changes", return_value=True):
                self.assertTrue(window.open_experiment_file(path))
            self.app.processEvents()
            profile = window.z_profile_window
            display = window.stack_display_windows[item_id]
            for _ in range(2):
                np.testing.assert_allclose(profile._y, [2.0, 4.0, 6.0])
                self.assertEqual(profile.windowTitle(), "Z profile (sum)")
                self.assertEqual(statistic.currentData(), "sum")
                display.activated.emit(item_id)  # a click on the image
            # Revert Changes, with the panel on the other one meanwhile.
            statistic.setCurrentIndex(statistic.findData("mean"))
            self.assertEqual(profile.windowTitle(), "Z profile (mean)")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Ok):
                self.assertTrue(window.revert_experiment_changes())
            self.app.processEvents()
            self.assertEqual(window.z_profile_window.windowTitle(), "Z profile (sum)")
            np.testing.assert_allclose(window.z_profile_window._y, [2.0, 4.0, 6.0])
            self.assertEqual(statistic.currentData(), "sum")


class PlaneProfileOfALoopTests(LiveProfileCase):
    """EH18: the plane profile of layers whose values turn back (a field run
    up and down) was empty, or had its rows far from their values."""

    def _plane(self, name, z):
        data = np.arange(1.0, len(z) + 1.0)[:, None, None] * np.ones((len(z), 10, 12))
        item_id, display = self._image(name, data, z=z, z_units="mT", z_name="Field")
        self._line(display, (0.0, 5.0), (11.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window._last_measurement_surface = "image"
        self.window.plot_line_slice()
        return display, self.window.line_slice_window

    def test_the_rows_are_the_layers(self) -> None:
        for name, field in (
            ("closed", [-2.0, 0.0, 2.0, 0.0, -2.0]), ("open", [-2.0, 0.0, 2.0, 1.0, 0.0]), ("one", [1.0] * 5),
        ):
            display, plane = self._plane(name, field)
            self.assertEqual((plane._image_rect.top(), plane._image_rect.height()), (-0.5, 5.0), name)
            np.testing.assert_allclose(plane._slice_image[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0])
            self.assertEqual(plane._y_label, "layer (index)")
            display.set_frame(3)
            self.assertEqual(plane.current_index_line.value(), 3.0)
            before = {item.item_id for item in self.window.experiment.items()}
            self.window.save_plane_profile()
            (saved,) = [item for item in self.window.experiment.items() if item.item_id not in before]
            np.testing.assert_allclose(saved.stack.y_coords, np.arange(5.0))
            self.assertEqual(saved.stack.axis_label("y"), "layer (index)")
            result = get_analysis_metadata(saved)["result"]
            self.assertEqual(result["layer_values"], field)
            self.assertEqual(result["layer_values_label"], "Field (mT)")

    def test_a_scan_one_way_keeps_its_values(self) -> None:
        for name, field in (("down", [4.0, 2.0, 2.0, 1.0, -3.0]), ("up", [0.0, 1.0, 2.0, 3.0, 4.0])):
            display, plane = self._plane(name, field)
            np.testing.assert_allclose(plane._z_values, field)
            self.assertEqual(plane._y_label, "Field (mT)")
            display.set_frame(3)
            self.assertEqual(plane.current_index_line.value(), field[3])
            self.assertNotIn("layer_values", plane._analysis_metadata["result"])


class CurveOfThe1DToolsTests(LiveProfileCase):
    """EH19: the 1D tools went from the curve in front to another one that
    was only drawn again: the z profile's layer marker dragged, they were on
    the line profile; the image clicked, on the z profile. A region being set
    for Region mean went away with it."""

    def setUp(self) -> None:
        super().setUp()
        layers = np.arange(1.0, 5.0)[:, None, None]
        self.item_id, self.display = self._image("scan", layers * np.arange(10.0, 40.0) * np.ones((4, 12, 30)))
        self._line(self.display, (2.0, 6.0), (27.0, 6.0))
        self.window.plot_line_profile()
        self._area(self.display, (4.0, 4.0, 5.0, 5.0))
        self.window.plot_z_profile()
        self.line, self.z = self.window.line_profile_window, self.window.z_profile_window
        self.bar = self.window.one_d_operations.operations_bar

    def test_they_stay_on_the_curve_in_front(self) -> None:
        for front in (self.z, self.line):
            self.window._maybe_set_1d_operations_target(front)  # as its window is activated
            self.bar._start_normalization("mean")
            region = self.bar._region.getRegion()
            self.z.layer_change_requested.emit((self.display.current_index + 1) % 4)
            self.assertIs(self.window._one_d_operations_target, front)
            self.display.activated.emit(self.item_id)
            self.assertIs(self.window._one_d_operations_target, front)
            self.assertEqual(self.bar._region.getRegion(), region)
            self.assertFalse(self.bar.btn_apply.isHidden())
        x, y, _extra = self.bar._profile_data()  # of the layer shown now
        np.testing.assert_allclose(y, self.line._y)
        self.assertEqual(self.line._frame_value, 2.0)

    def test_a_curve_drawn_anew_takes_them(self) -> None:
        self._area(self.display, (4.0, 4.0, 3.0, 3.0))  # moved
        self.assertIs(self.window._one_d_operations_target, self.z)
        self.window.plot_line_profile(source_display=self.display)
        self.assertIs(self.window._one_d_operations_target, self.line)
        self.line.close()  # the z profile is left: the next step gives it the tools
        self.assertIsNone(self.window._one_d_operations_target)
        self.display.activated.emit(self.item_id)
        self.assertIs(self.window._one_d_operations_target, self.z)

    def test_a_region_without_points_goes(self) -> None:
        self.window._maybe_set_1d_operations_target(self.line)
        self.bar._start_normalization("max")  # 7.5 to 17.5 px along the line
        _item, other = self._image("small", np.ones((1, 12, 30)), xy=0.1)
        self._line(other, (0.2, 0.6), (2.7, 0.6))
        self.window.plot_line_profile(source_display=other)  # 2.5 long
        self.assertIsNone(self.bar._region)


class XPSProfilesFromSettingsOnBindingEnergyTests(LiveProfileCase):
    """EH20: XPS profiles from saved settings made one on kinetic energies
    among those on binding energies without a word."""

    def test_it_names_the_one_on_the_other_scale(self) -> None:
        window, image = self.window, np.exp(-(((np.arange(100.0) - 50.0) / 5.0) ** 2)) * np.ones((1, 20, 100))
        ids = [
            self._image(name, image, attrs={
                "Start Voltage": 100.0, "Photon Energy": photon_energy, "Energy Per Pixel": 0.01,
            })[0]
            for name, photon_energy in (("A", 200.0), ("B", 50.0))
        ]
        display = window.stack_display_windows[ids[0]]
        self._line(display, (10.0, 10.0), (90.0, 10.0))
        window.launch_xps_profile()
        profile = window.xps_profile_windows[ids[0]]
        display.viewer.show_xps_scale_markers((20.0, 10.0), (80.0, 10.0))
        profile.set_scale_markers_visible(True)
        window.set_xps_scale_from_markers(profile)
        profile.cmb_energy_mode.setCurrentIndex(profile.cmb_energy_mode.findData("BE"))
        window.save_xps_profile_parameters(profile)
        made = [window.experiment.get(i).profile.distance for i in window.xps_profiles_from_saved_settings(ids)]
        # Column 50 is at 100 eV: 200 - 100 - 4.27 on binding energy; B would be at -54.27.
        self.assertEqual([axis.attrs["long_name"] for axis in made], ["binding energy", "kinetic energy"])
        np.testing.assert_allclose([axis.values[40] for axis in made], [95.73, 100.0])
        self.assertEqual(
            window.statusBar().currentMessage(),
            "Made 2 XPS profile(s) from saved settings. B: on the kinetic energy scale, "
            "since binding energies would go below -10 eV.",
        )


class PlaneProfileOfAnInteractiveResultTests(LiveProfileCase):
    """EH21: the plane profile of an Interactive XMC(L)D result stayed as it
    was first drawn, whatever became of its line or of the result."""

    def test_it_follows_the_line_and_the_result(self) -> None:
        columns = np.arange(30.0) * np.ones((20, 1))
        sources = []
        for name, values in (("plus", 100.0 + columns), ("minus", np.full((20, 30), 50.0))):
            item_id, _display = self._image(name, values[None])
            sources.append(self.window.experiment.get(item_id))
        with patch.object(self.window, "_select_xmcd_sources", return_value=tuple(sources)):
            self.window.open_interactive_xmcd()
        ((item_id, interactive),) = self.window._interactive_xmcd_windows.items()
        self.window._set_active_window(item_id, interactive)

        # EH22: Plot XPS profile opened a window that stayed empty for ever.
        self.window.processing.btn_xps_profile.click()
        self.assertEqual(self.window.xps_profile_windows, {})
        self.assertIn("save its result", self.window.statusBar().currentMessage())

        def draw(first: float, last: float) -> None:
            interactive.viewer._set_line_roi_points(QPointF(first, 5.0), QPointF(last, 5.0))
            interactive.viewer.set_line_profile_defined(True)
            interactive.viewer._emit_line_profile_finished()

        def result(first: int, last: int, factor: float) -> np.ndarray:
            plus = 100.0 + np.arange(first, last + 1.0)
            return (plus - factor * 50.0) / (plus + factor * 50.0)

        draw(2.0, 12.0)
        self.window.plot_line_slice()
        plane = self.window.line_slice_window
        np.testing.assert_allclose(plane._slice_image, [result(2, 12, 1.0)], rtol=1e-5)
        draw(4.0, 20.0)
        np.testing.assert_allclose(plane._slice_image, [result(4, 20, 1.0)], rtol=1e-5)
        interactive.spin_factor.setValue(2.0)
        np.testing.assert_allclose(plane._slice_image, [result(4, 20, 2.0)], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
