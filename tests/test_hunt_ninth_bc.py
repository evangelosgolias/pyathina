"""Ninth hunt, BC: the profile windows of the main window. What Compare, the
scales, the t profile, the saved profiles' overview and the curve styles got
wrong, each with values worked out by hand."""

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
from PyQt6.QtWidgets import QDialog

from pyathina.analysis import get_analysis_metadata
from pyathina.models import ImageStack
from pyathina.profile_style import PROFILE_CURVE_STYLE_SETTINGS_KEY
from pyathina.zprofile import ZProfileScaleDialog
from tests.main_window_case import MainWindowTestCase


class ProfileWindowCase(MainWindowTestCase):
    def _image(self, data, name: str, *, z=None, attrs=None):
        """A shown dataset: its id and its window."""
        array = ImageStack(np.asarray(data, dtype=float), name=name).data_array
        if z is not None:
            array = array.assign_coords(z=("z", np.asarray(z, dtype=float)))
        array.attrs.update(attrs or {})
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        self.window.display_experiment_item(item_id)
        return item_id, self.window.stack_display_windows[item_id]

    def _4d_image(self, name: str):
        """3 chunks (t = 0, 10, 20 s) of 4 layers: 100 t-index + layer."""
        data = 100.0 * np.arange(3)[:, None, None, None] + np.arange(4.0)[None, :, None, None]
        array = xr.DataArray(
            data * np.ones((3, 4, 12, 16)),
            dims=("t", "z", "y", "x"),
            coords={"t": [0.0, 10.0, 20.0], "z": np.arange(4.0), "y": np.arange(12.0), "x": np.arange(16.0)},
        )
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        self.window.display_experiment_item(item_id)
        return item_id, self.window.stack_display_windows[item_id]

    def _z_profile(self, item_id, display, bounds=(2.0, 2.0, 4.0, 4.0)):
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": bounds})
        self.window._set_active_window(item_id, display)
        self.window.plot_z_profile(source_display=display)
        return self.window.z_profile_window

    @staticmethod
    def _draw_line(display, start, end) -> None:
        display.viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        display.viewer.set_line_profile_defined(True)

    def _xps_profile(self, item_id, display):
        """The XPS profile of a line along x from 0 to 10, 1 eV/px, scaled
        from 0 to 10: its middle, x = 5, is at the start voltage."""
        self._draw_line(display, (0.0, 5.0), (10.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_windows[item_id]
        xps.spin_epp.setValue(1.0)
        display.viewer.show_xps_scale_markers((0.0, 5.0), (10.0, 5.0))
        xps.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(xps)
        return xps

    def _compare(self, window, item_id) -> None:
        window.edit_compare_path.setText(self.window.experiment.item_path(item_id))
        window.chk_compare_profile.setChecked(True)

    def _console(self, command: str) -> None:
        self.window._console_window().run_igor_command(command)
        self.app.processEvents()

    def _names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]


class CompareFollowsItsDatasetTests(ProfileWindowCase):
    """BC1: the Compare curve kept the values its dataset had when the
    profile was drawn, and w1/w2 was worked out with those."""

    def setUp(self) -> None:
        super().setUp()
        layers = np.arange(1.0, 4.0)[:, None, None] * np.ones((3, 12, 14))  # 1, 2, 3
        self.a, self.display = self._image(layers, "A")
        self.b, self.other = self._image(2.0 * layers, "B")

    def test_it_takes_the_values_of_now_in_every_profile_window(self) -> None:
        z_profile = self._z_profile(self.a, self.display)
        self._draw_line(self.display, (1.0, 5.0), (9.0, 5.0))
        self.window.plot_line_profile(source_display=self.display)
        line = self.window.line_profile_window
        xps = self._xps_profile(self.a, self.display)
        for window in (z_profile, line, xps):
            self._compare(window, self.b)
        np.testing.assert_allclose(z_profile._comparison_y, (2.0, 4.0, 6.0))
        self.window._console_window()  # opened, it moves the front window
        self.app.processEvents()
        self.window._set_1d_operations_target(line)

        self._console("B *= 10")
        np.testing.assert_allclose(z_profile._comparison_y, (20.0, 40.0, 60.0))
        np.testing.assert_allclose(line._comparison_y, 20.0)
        np.testing.assert_allclose(xps._comparison_y, 20.0)
        self.assertEqual(xps._comparison_y.size, 11)
        _x, w1, extra = z_profile._operation_profile_data()
        np.testing.assert_allclose(w1 / extra[0][2], 0.05)
        self.assertIs(self.window._one_d_operations_target, line)

    def test_it_goes_with_the_dataset_renamed_moved_and_removed(self) -> None:
        z_profile = self._z_profile(self.a, self.display)
        self._compare(z_profile, self.b)
        self.window.rename_experiment_item(self.b, "C")
        self.assertEqual(z_profile.comparison_path(), "root/C")
        self.assertEqual(z_profile._comparison_label, "C Comparison mean")
        folder = self.window.experiment.create_folder("sub")
        self.window.move_experiment_item(self.b, folder.folder_id)
        self._console("root:sub:C *= 10")
        np.testing.assert_allclose(z_profile._comparison_y, (20.0, 40.0, 60.0))
        self.assertEqual(z_profile.comparison_path(), "root/sub/C")
        # Another dataset of its old name is not the one compared with.
        self._image(np.zeros((3, 12, 14)), "B")
        self._z_profile(self.a, self.display, (3.0, 3.0, 4.0, 4.0))
        np.testing.assert_allclose(z_profile._comparison_y, (20.0, 40.0, 60.0))

        self.window._remove_items_now([self.window.experiment.get(self.b)])
        self.assertEqual(z_profile._comparison_y.size, 0)
        self.assertEqual(z_profile._operation_profile_data()[2], [])

    def test_mean_or_sum_is_one_choice_for_the_curve_and_compare(self) -> None:
        # The curve stayed the mean until its area moved, and Compare took
        # the sum beside it: B / A was 2 times the number of pixels.
        z_profile = self._z_profile(self.a, self.display)  # 5 x 5 pixels
        self._compare(z_profile, self.b)
        combo = self.window.processing.cmb_zprofile_stat
        self.window._set_active_window(self.b, self.other)  # whichever is in front
        combo.setCurrentIndex(combo.findData("sum"))
        np.testing.assert_allclose(z_profile._y, (25.0, 50.0, 75.0))
        np.testing.assert_allclose(z_profile._comparison_y, (50.0, 100.0, 150.0))
        self.assertEqual(z_profile._comparison_label, "B Comparison sum")
        self.assertEqual(z_profile._analysis_metadata["parameters"]["statistic"], "sum")

        # Without its area it cannot be drawn again: both stay the sum.
        self.display.viewer.clear_area_selection()
        combo.setCurrentIndex(combo.findData("mean"))
        self.window.update_z_profile_comparison()
        np.testing.assert_allclose(z_profile._comparison_y / z_profile._y, 2.0)

        z_profile.close()  # closed, it is left alone
        combo.setCurrentIndex(combo.findData("sum"))
        self.assertFalse(z_profile.isVisible())

    def test_it_takes_the_chunk_its_dataset_shows(self) -> None:
        chunks, _display = self._4d_image("Q")
        four, display = self._image(np.ones((4, 12, 16)), "D")
        z_profile = self._z_profile(four, display)
        self._compare(z_profile, chunks)
        np.testing.assert_allclose(z_profile._comparison_y, (0.0, 1.0, 2.0, 3.0))
        self.window.set_item_chunk(chunks, 2)
        np.testing.assert_allclose(z_profile._comparison_y, (200.0, 201.0, 202.0, 203.0))


class XPSEnergiesOfTheLayerTests(ProfileWindowCase):
    """BC3: once the XPS scale was set, every layer kept the start voltage
    and the photon energy of the first."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id, self.display = self._image(
            np.ones((4, 12, 14)),
            "A",
            attrs={
                "Start Voltage": {"value": [100.0, 110.0, 120.0, 130.0], "units": "V"},
                "Photon Energy": {"value": [200.0, 210.0, 220.0, 230.0], "units": "eV"},
            },
        )

    def _boxes(self, xps) -> tuple[float, float]:
        return xps.spin_stv.value(), xps.spin_hv.value()

    def test_they_follow_the_layer_and_a_typed_value_stays(self) -> None:
        self.window._set_active_window(self.item_id, self.display)
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_window
        self.display.set_frame(1)  # no scale yet
        self.assertEqual(self._boxes(xps), (110.0, 210.0))
        xps = self._xps_profile(self.item_id, self.display)
        self.assertEqual(xps._x[5], 110.0)
        self.display.set_frame(3)
        self.assertEqual(self._boxes(xps), (130.0, 230.0))
        np.testing.assert_allclose(xps._x, 125.0 + np.arange(11.0))  # 130 eV at x = 5
        scale = xps._analysis_metadata["parameters"]["xps_scale"]
        self.assertEqual((scale["start_voltage"], scale["photon_energy"]), (130.0, 230.0))

        xps.spin_stv.setValue(99.5)  # a calibration
        self.display.set_frame(2)
        self.assertEqual(self._boxes(xps), (99.5, 220.0))
        self.assertEqual(xps._x[5], 99.5)
        self.window.launch_xps_profile()  # Plot XPS profile again
        self.assertEqual(self._boxes(xps), (99.5, 220.0))

    def test_restore_on_the_same_image_keeps_what_was_typed(self) -> None:
        xps = self._xps_profile(self.item_id, self.display)
        xps.spin_stv.setValue(99.5)
        self.window.save_xps_profile_parameters(xps)
        xps.spin_stv.setValue(50.0)
        self.display.set_frame(3)
        self.window.restore_xps_profile_parameters()
        # hv was the layer's own, so it is that of the layer shown now.
        self.assertEqual(self._boxes(xps), (99.5, 230.0))
        self.assertEqual(xps._x[5], 99.5)

        # Another image takes its own.
        other, display = self._image(
            np.ones((1, 12, 14)), "B", attrs={"Start Voltage": {"value": 75.0, "units": "V"}}
        )
        self.window._set_active_window(other, display)
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self.window.xps_profile_windows[other].spin_stv.value(), 75.0)


class SmallStepsTests(ProfileWindowCase):
    """BC4: Set scale of a z-profile had nine decimals."""

    def test_set_scale_keeps_a_step_of_a_fraction_of_a_nanosecond(self) -> None:
        delays = (0.0, 2e-10, 4e-10, 6e-10, 8e-10)
        item_id, display = self._image(np.ones((5, 12, 14)), "delay", z=delays)
        z_profile = self._z_profile(item_id, display)
        offered = []

        def ok(dialog):  # OK, with nothing changed
            offered.append((dialog.spin_step.value(), dialog.spin_end.value()))
            return QDialog.DialogCode.Accepted

        with patch.object(ZProfileScaleDialog, "exec", ok):
            z_profile.btn_set_z_scale.click()
        np.testing.assert_allclose(offered, [(2e-10, 8e-10)], rtol=1e-12)
        np.testing.assert_allclose(z_profile._x, delays, rtol=1e-12)


class TProfileGraphTests(ProfileWindowCase):
    """BC5: in the t profile's window Trace calcs and a dropped profile did
    nothing, and once closed it went on as the target of the 1D operations."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id, self.display = self._4d_image("Q")
        self.display.set_frame(2)  # 2, 102, 202 for the chunks at 0, 10, 20 s
        self.display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window._set_active_window(self.item_id, self.display)
        self.window.plot_t_profile(source_display=self.display)
        self.t_profile = self.window.t_profile_window
        self.t_profile.show()

    def _item(self, name):
        return next(item for item in self.window.experiment.items() if item.name == name)

    def test_trace_calcs_save_a_profile_along_t(self) -> None:
        self.t_profile.operations_bar.normalize_in_range("mean", 0.0, 20.0)
        saved = self._item("Q_norm_mean_tprof").profile
        self.assertEqual(saved.dims, ("t",))
        np.testing.assert_allclose(saved.coords["t"], (0.0, 10.0, 20.0))
        np.testing.assert_allclose(saved, np.array([2.0, 102.0, 202.0]) / 102.0)

    def test_a_dropped_profile_joins_the_graph_and_can_go(self) -> None:
        self.window.save_t_profile()
        self.assertTrue(self.t_profile.btn_curve_menu.isHidden())
        self.t_profile.plot_widget.profile_ids_dropped.emit([self._item("Q_tprof").item_id])
        self.assertEqual([entry["name"] for entry in self.t_profile._dropped_profiles], ["Q_tprof"])
        self.assertFalse(self.t_profile.btn_curve_menu.isHidden())
        self.t_profile.remove_dropped_profile(0)
        self.assertTrue(self.t_profile.btn_curve_menu.isHidden())

    def test_mean_or_sum_changes_the_open_one(self) -> None:
        combo = self.window.processing.cmb_zprofile_stat
        combo.setCurrentIndex(combo.findData("sum"))
        np.testing.assert_allclose(self.t_profile._y, np.array([2.0, 102.0, 202.0]) * 25.0)

    def test_a_closed_one_is_no_longer_the_target(self) -> None:
        self.window._set_1d_operations_target(self.t_profile)
        self.t_profile.close()
        self.assertIsNone(self.window._one_d_operations_target)


class SavedProfilesOverviewTests(ProfileWindowCase):
    def setUp(self) -> None:
        super().setUp()
        # Layer k of A holds k + x.
        x = np.arange(14.0)
        self.item_id, self.display = self._image(
            np.arange(4.0)[:, None, None] + x * np.ones((4, 12, 14)), "A"
        )

    def _save_z(self, bounds) -> None:
        self._z_profile(self.item_id, self.display, bounds)
        self.window.save_z_profile()

    def _save_line(self) -> None:
        self._draw_line(self.display, (1.0, 5.0), (9.0, 5.0))
        self.window.plot_line_profile(source_display=self.display)
        self.window.save_line_profile()

    def _item(self, name):
        return next(item for item in self.window.experiment.items() if item.name == name)

    def _overview(self):
        self.window.show_saved_profiles_overview(self.item_id)
        return self.window.saved_profile_overview_windows[self.item_id]

    def test_a_save_leaves_the_overview_and_the_target_as_they_were(self) -> None:
        # BC6: the overview was closed and made anew: it took the 1D
        # operations from the live profile being worked on, and went back to
        # its first graph, first curve and layer 0.
        self._save_line()
        self._save_z((2.0, 2.0, 4.0, 4.0))
        self._save_z((5.0, 2.0, 4.0, 4.0))
        self.window.plot_line_slice(source_display=self.display)
        self.window.save_plane_profile()
        self._save_line()
        overview = self._overview()
        overview.tabs.setCurrentIndex(1)
        overview.operation_selectors["z_profile"].setCurrentIndex(1)
        overview.operation_selectors["line_profile"].setCurrentIndex(1)
        overview.spin_layer.setValue(3)

        z_profile = self._z_profile(self.item_id, self.display)
        self.window.save_z_profile()
        self.assertIs(self.window._one_d_operations_target, z_profile)
        self.assertIs(self.window.saved_profile_overview_windows[self.item_id], overview)
        self.assertEqual(overview.current_graph(), "z_profile")
        self.assertEqual(overview._ordered_operation_items()[0].name, "A_zprof_0")
        self.assertEqual(overview.operation_selectors["line_profile"].currentText(), "A_lprof_0")
        self.assertEqual(overview.spin_layer.value(), 3)
        self.assertEqual(len(overview.curve_items["z_profile"]), 3)
        self.assertEqual(overview.image_viewer.analysis_annotation_count(), 6)

        # Its own operations go on with the curves of now, also when a second
        # axis splits their graph, and a removed profile goes with its mark.
        self.window._set_1d_operations_target(overview)
        self.window.rename_experiment_item(self._item("A_zprof").item_id, "first")
        self.window._remove_items_now([self._item("first")])
        self.assertIs(self.window._one_d_operations_target, overview)
        self.assertIs(self.window.one_d_operations.operations_bar.plot_widget, overview.plot_widget)
        self.assertEqual(overview.image_viewer.analysis_annotation_count(), 5)
        overview.tabs.setCurrentIndex(0)
        self.window.line_profile_window.scale_to_line_length(2.0, "µm")
        self.window.save_line_profile()
        self.assertEqual(overview.current_graph(), "line_profile: distance (px)")
        self.assertEqual(overview._ordered_operation_items()[0].name, "A_lprof_0")

        overview.tabs.setCurrentIndex(overview.tabs.count() - 1)  # Plane profiles
        self.window.save_z_profile()
        self.assertEqual(overview.tabs.tabText(overview.tabs.currentIndex()), "Plane profiles")

    def test_the_overview_shows_the_values_and_names_of_now(self) -> None:
        # BC7: it drew the old values, while its operations took the new ones.
        self._save_z((2.0, 2.0, 2.0, 2.0))  # x = 2, 3, 4: layer k has k + 3
        self._save_z((5.0, 2.0, 2.0, 2.0))
        overview = self._overview()
        overview.operation_selectors["z_profile"].setCurrentIndex(1)
        overview.spin_layer.setValue(2)
        first = self._item("A_zprof").item_id

        def drawn():
            return overview.curve_items["z_profile"][first].getOriginalDataset()[1]

        np.testing.assert_allclose(drawn(), (3.0, 4.0, 5.0, 6.0))
        self._console("A_zprof *= 100")
        np.testing.assert_allclose(drawn(), (300.0, 400.0, 500.0, 600.0))
        self.window.rename_experiment_item(first, "peak1")
        legend = [label.text for _sample, label in overview.graph_looks["z_profile"].legend.items]
        self.assertEqual(legend, ["w1 · A_zprof_0", "w2 · peak1"])

        self._console("A = 7")
        np.testing.assert_allclose(overview.image_viewer.current_image, 7.0)
        self.assertEqual(overview.spin_layer.value(), 2)
        self.window.rename_experiment_item(self.item_id, "Fe")
        self.assertEqual(overview.windowTitle(), "Saved profiles - Fe")

        self._console("KillWaves peak1")
        self.assertEqual(len(overview.curve_items["z_profile"]), 1)
        self.assertEqual(overview.image_viewer.analysis_annotation_count(), 1)

    def test_the_overview_shows_the_chunk_shown(self) -> None:
        self.item_id, self.display = self._4d_image("Q")
        self._save_z((2.0, 2.0, 2.0, 2.0))
        overview = self._overview()
        overview.spin_layer.setValue(3)
        self.window.set_item_chunk(self.item_id, 2)
        np.testing.assert_allclose(overview.image_viewer.current_image, 203.0)

    def test_the_overview_has_the_t_profiles(self) -> None:
        # BC8: a window with the image and no graph at all.
        self.item_id, self.display = self._4d_image("Q")
        self.display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window.plot_t_profile(source_display=self.display)
        self.window.save_t_profile()
        overview = self._overview()
        self.assertEqual([overview.tabs.tabText(i) for i in range(overview.tabs.count())], ["t profiles"])
        np.testing.assert_allclose(overview._operation_profile_data()[1], (0.0, 100.0, 200.0))
        self.window.one_d_operations.operations_bar.normalize_in_range("mean", 0.0, 20.0)
        saved = self._item("Q_tprof_norm_mean")
        self.assertEqual((saved.kind, saved.profile.dims), ("t profile", ("t",)))
        np.testing.assert_allclose(saved.profile, (0.0, 1.0, 2.0))
        np.testing.assert_allclose(saved.profile.coords["t"], (0.0, 10.0, 20.0))
        self.assertEqual(len(overview.curve_items["t_profile"]), 2)


class AddedCurvesAreShownTests(ProfileWindowCase):
    """BC9: the view of a z-profile ran from its own first energy to its
    last, whatever else was on the graph."""

    def test_the_view_takes_every_curve_in(self) -> None:
        a, display = self._image(np.ones((3, 12, 14)), "A", z=(700.0, 710.0, 720.0))
        b, other = self._image(
            np.arange(3.0)[:, None, None] * np.ones((3, 12, 14)), "B", z=(690.0, 720.0, 750.0)
        )
        self._z_profile(b, other)
        self.window.save_z_profile()
        added = next(item.item_id for item in self.window.experiment.items() if item.name == "B_zprof")
        z_profile = self._z_profile(a, display)
        view = z_profile.plot_widget.getViewBox()
        np.testing.assert_allclose(view.viewRange(), ((700.0, 720.0), (0.5, 1.5)))

        self.window._add_dropped_profiles(z_profile, [added])
        np.testing.assert_allclose(view.viewRange()[0], (690.0, 750.0))
        low, high = view.viewRange()[1]
        self.assertTrue(low <= 0.0 and high >= 2.0, (low, high))
        self._z_profile(a, display, (3.0, 3.0, 4.0, 4.0))  # the area moved
        np.testing.assert_allclose(view.viewRange()[0], (690.0, 750.0))
        z_profile._set_dropped_profile_visible(0, False)
        z_profile.autoscale()
        np.testing.assert_allclose(view.viewRange(), ((700.0, 720.0), (0.5, 1.5)))

        self._compare(z_profile, b)
        np.testing.assert_allclose(view.viewRange(), ((690.0, 750.0), (0.5, 1.5)))


class DispersionOnALogAxisTests(ProfileWindowCase):
    def test_the_marker_is_at_its_energy_and_at_its_pixel(self) -> None:
        # BC10: it stood at 90 where the spectrum lay at log10 = 1.9 to 2.0,
        # and one put at 92 eV showed the first pixel.
        item_id, display = self._image(np.ones((1, 12, 14)), "A")
        xps = self._xps_profile(item_id, display)
        xps.spin_stv.setValue(90.0)  # 85 to 95 eV from x = 0 to 10
        xps.btn_trace_dispersion.setChecked(True)
        line, plot = xps._trace_line, xps.plot_widget.getPlotItem()
        self.assertAlmostEqual(line.value(), 90.0)
        plot.setLogMode(x=True, y=False)
        self.assertTrue(self._wait_until(lambda: abs(line.value() - np.log10(90.0)) < 1e-9))
        xps.autoscale()
        low, high = plot.vb.viewRange()[0]
        self.assertTrue(1.9 < low < np.log10(85.0) and np.log10(95.0) < high < 2.0, (low, high))
        line.setPos(np.log10(92.0))
        np.testing.assert_allclose(display.viewer.xps_trace_marker_position(), (7.0, 5.0))
        plot.setLogMode(x=False, y=False)
        self.assertTrue(self._wait_until(lambda: abs(line.value() - 92.0) < 1e-9))
        # Below 0 eV a log axis has no place for it.
        xps.spin_stv.setValue(-90.0)
        plot.setLogMode(x=True, y=False)
        self.assertTrue(self._wait_until(lambda: not line.isVisible()))


class CurveNumbersTests(ProfileWindowCase):
    def test_added_curves_have_the_numbers_of_the_formulas_everywhere(self) -> None:
        # BC11: with Compare on (w2), Curves and Style called the added curve
        # w2 too; the legend and the formulas call it w3.
        item_id, display = self._image(np.ones((3, 12, 14)), "A")
        z_profile = self._z_profile(item_id, display)
        self.window.save_z_profile()
        added = next(item.item_id for item in self.window.experiment.items() if item.name == "A_zprof")
        self.window._add_dropped_profiles(z_profile, [added])

        def numbers() -> set[str]:
            z_profile._rebuild_profile_curve_menu()
            return {
                z_profile.curve_menu.actions()[0].text(),
                z_profile._profile_graph_style_targets()[-1]["label"],
                z_profile.legend.items[-1][1].text,
            }

        self.assertEqual(numbers(), {"w2 \N{MIDDLE DOT} A_zprof"})
        self._compare(z_profile, item_id)
        self.assertEqual(z_profile._operation_profile_data()[2][1][0], "A_zprof")  # w3
        self.assertEqual(numbers(), {"w3 \N{MIDDLE DOT} A_zprof"})


class CurveStyleTests(ProfileWindowCase):
    """BC12: three small ones of the Style panel."""

    CLEAR_SETTINGS = (PROFILE_CURVE_STYLE_SETTINGS_KEY,)

    def setUp(self) -> None:
        super().setUp()
        self.item_id, self.display = self._image(np.arange(3.0)[:, None, None] * np.ones((3, 12, 14)), "A")
        self.z_profile = self._z_profile(self.item_id, self.display)

    @staticmethod
    def _pen(window) -> tuple[str, float]:
        pen = window.curve.opts["pen"]
        return pen.color().name(), pen.widthF()

    def _style_panel(self, window):
        window._show_profile_style_panel()
        self.addCleanup(window._profile_style_panel.hide)
        return window._profile_style_panel

    def test_save_default_leaves_out_the_color_a_curve_has_of_itself(self) -> None:
        self.window.save_z_profile()
        saved = next(item for item in self.window.experiment.items() if item.name == "A_zprof")
        mark = get_analysis_metadata(saved)["annotation"]["color"]
        self.assertNotEqual(mark, "#000000")
        panel = self._style_panel(self.z_profile)
        panel.spin_width.setValue(2.0)
        panel.btn_default.click()  # the black of the curve went with it
        self.assertEqual(self._pen(self.window.display_saved_profile(saved)), (mark, 2.0))
        # A color chosen in Style is the default's color.
        panel._current_style = panel._current_style.with_color("#00aa00")
        panel.btn_default.click()
        self.assertEqual(self._pen(self.window.display_saved_profile(saved)), ("#00aa00", 2.0))

    def test_reset_brings_the_color_back_after_the_panel_was_closed(self) -> None:
        self.window.save_z_profile()
        saved = next(item for item in self.window.experiment.items() if item.name == "A_zprof")
        self.window._add_dropped_profiles(self.z_profile, [saved.item_id])
        added = self.z_profile._dropped_profiles[0]
        for target, curve in (("main", self.z_profile.curve), ("dropped:0", added["curve"])):
            with self.subTest(target):
                before = curve.opts["pen"].color().name()
                self.z_profile.set_profile_curve_style_state(target, {"color": "#ff0000", "width": 9.0})
                self.assertEqual(curve.opts["pen"].color().name(), "#ff0000")
                panel = self._style_panel(self.z_profile)
                panel.cmb_target.setCurrentIndex(panel.cmb_target.findData(target))
                panel.btn_reset.click()
                self.assertEqual(curve.opts["pen"].color().name(), before)
                self.assertEqual(curve.opts["pen"].widthF(), 4.0)

    def test_open_brings_the_style_of_the_line_profile_back(self) -> None:
        self._draw_line(self.display, (1.0, 5.0), (9.0, 5.0))
        self.window.plot_line_profile(source_display=self.display)
        line = self.window.line_profile_window
        for window in (self.z_profile, line):
            window.set_profile_curve_style_state("main", {"color": "#00aa00", "width": 7.0})
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "style.h5")
            self.assertTrue(self.window.save_experiment_file(path))
            for window in (self.z_profile, line):
                window.set_profile_curve_style_state("main", {"color": "#000000", "width": 4.0})
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        self.assertEqual(self._pen(self.window.z_profile_window), ("#00aa00", 7.0))
        self.assertEqual(self._pen(self.window.line_profile_window), ("#00aa00", 7.0))


if __name__ == "__main__":
    unittest.main()
