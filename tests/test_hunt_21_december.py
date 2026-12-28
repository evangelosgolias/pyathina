"""Windows that follow their dataset, and counts in the right pixels: what the
hunt of 21 December 2026 found in the older windows."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina.drawing import saved_records
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def on_axes(values, name: str, x, y, units: str = "") -> ImageStack:
    values = np.asarray(values, dtype=np.float64)
    values = values if values.ndim == 3 else values[np.newaxis]
    stack = ImageStack(values, name=name)
    stack.data_array = stack.data_array.assign_coords(x=("x", np.asarray(x, float)), y=("y", np.asarray(y, float)))
    if units:
        stack.data_array.attrs["units"] = units
    return stack


class FollowingTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def profile(self, name: str, value: float):
        x = xr.DataArray(np.linspace(700.0, 720.0, 21), dims=("x",), attrs={"long_name": "Photon energy", "units": "eV"})
        data = xr.DataArray(np.full(21, float(value)), dims=("x",), coords={"x": x}, name=name)
        return self.window.experiment.add_profile(data, name=name, kind="Igor wave")

    def console(self, line: str) -> None:
        self.window._console_window().run_igor_command(line)
        QTest.qWait(50)

    def test_a_saved_profiles_windows_stay_and_show_the_new_values(self) -> None:
        # They were closed and one opened anew: the second window, the added
        # curves, the zoom and the place were gone.
        spec, ref = self.profile("spec", 20.0), self.profile("ref", 5.0)
        self.window.display_experiment_item(spec.item_id)
        first = self.window._saved_profile_viewers_for_item(spec.item_id)[0]
        self.window._add_dropped_profiles(first, [ref.item_id])
        first.setGeometry(300, 200, 500, 300)
        box = first.plot_widget.getPlotItem().getViewBox()
        box.setRange(xRange=(705.0, 710.0), yRange=(0.0, 50.0), padding=0.0)
        self.console("spec = 40")
        self.assertEqual(self.window._saved_profile_viewers_for_item(spec.item_id), [first])
        np.testing.assert_array_equal(first.curve.getData()[1], 40.0)
        self.assertEqual([entry["name"] for entry in first._dropped_profiles], ["ref"])
        np.testing.assert_allclose(box.viewRange()[0], (705.0, 710.0))
        self.assertEqual((first.width(), first.height()), (500, 300))

    def test_a_curve_added_to_another_graph_follows_its_dataset(self) -> None:
        # It kept the values of when it was added, and w1 / w2 divided by them.
        spec, i0 = self.profile("spec", 20.0), self.profile("i0", 5.0)
        self.window.display_experiment_item(spec.item_id)
        graph = self.window._saved_profile_viewers_for_item(spec.item_id)[0]
        self.window._add_dropped_profiles(graph, [i0.item_id])
        self.console("i0 = 10")
        entry = graph._dropped_profiles[0]
        np.testing.assert_array_equal(entry["curve"].getData()[1], 10.0)
        np.testing.assert_array_equal(entry["y"], 10.0)
        _x, y, extras = graph._operation_profile_data()
        np.testing.assert_array_equal(np.asarray(y) / np.asarray(extras[0][2] if len(extras[0]) > 2 else extras[0][1]), 2.0)

    def test_an_added_curve_takes_a_new_name_and_goes_with_its_dataset(self) -> None:
        # It kept the old name after a rename, and stayed drawn after its
        # dataset was removed (Remove and Remove folder).
        spec = self.profile("spec", 20.0)
        self.window.display_experiment_item(spec.item_id)
        graph = self.window._saved_profile_viewers_for_item(spec.item_id)[0]
        folder = self.window.experiment.create_folder("F")
        p, q = self.profile("P", 5.0), self.profile("Q", 3.0)
        self.window.experiment.move_item(q.item_id, folder.folder_id)
        self.window._add_dropped_profiles(graph, [p.item_id, q.item_id])
        names = lambda: [entry["name"] for entry in graph._dropped_profiles]
        self.assertEqual(names(), ["P", "Q"])
        self.window.rename_experiment_item(p.item_id, "P_renamed")
        self.assertEqual(names(), ["P_renamed", "Q"])
        curves = [entry["curve"] for entry in graph._dropped_profiles]
        self.window._remove_items_now([self.window.experiment.get(p.item_id)])
        self.assertEqual(names(), ["Q"])
        self.assertNotIn(curves[0], graph.plot_widget.getPlotItem().items)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_folder(folder.folder_id)
        self.assertEqual(names(), [])
        self.assertNotIn(curves[1], graph.plot_widget.getPlotItem().items)

    def test_edit_data_shows_what_changed_elsewhere(self) -> None:
        data = np.arange(24.0).reshape(2, 3, 4) + 1.0
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="img"))
        self.window.show_data_editor(item_id)
        editor = self.window._data_editors[item_id]
        self.addCleanup(editor.close)
        cell = lambda: float(editor.model.data(editor.model.index(0, 1)))
        self.assertEqual(cell(), 2.0)
        self.console("img = img * 100")
        self.assertEqual(cell(), 200.0)
        self.assertEqual(editor.lbl_changes.text(), "No changes")
        self.assertEqual(editor.signature_box[0], self.window.experiment.get(item_id).change_signature())
        # Values typed and not applied stay: Apply asks, as before.
        editor.model.setData(editor.model.index(0, 0), "7")
        self.console("img = img * 2")
        self.assertEqual((cell(), len(editor._edits)), (200.0, 1))
        editor._edits.clear()

    def test_overwriting_with_a_rotation_leaves_out_what_was_drawn_on_the_old_image(self) -> None:
        image = np.zeros((1, 40, 60))
        item_id = self.window.add_stack_to_experiment(on_axes(image, "feat", np.arange(60) * 0.1, np.arange(40) * 0.1))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._save_drawing_state(item_id, [
            {"id": "t1", "kind": "text", "pin": "image", "points": [[5.1, 0.6]], "text": "feature"},
        ])
        display.load_drawing()
        drawn = lambda: [r["kind"] for r in saved_records(self.window.experiment.get(item_id).stack.data_array.attrs)]
        self.assertIn("text", drawn())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window._overwrite_with_rotation(item_id, 90.0, False)
        self.assertNotIn("text", drawn())  # it stayed at x 5.1, y 0.6 while its feature moved


class CountedPixelsTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def show(self, stack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return item_id, display

    def settle(self) -> None:
        QTest.qWait(60)
        histogram = self.window.angle_histogram_window
        if histogram is not None:
            self.assertTrue(self._wait_until(lambda: not histogram._timer.isActive()))
        self.app.processEvents()

    def test_a_series_counts_each_dataset_in_the_windows_pixels(self) -> None:
        # A map stored from high y to low was counted in other pixels than
        # the Only where map names.
        x, y = np.arange(40) * 0.1, np.arange(30) * 0.1
        rows = np.indices((30, 40))[0]
        angles = np.where(rows < 15, 10.0, 100.0)
        first, _display = self.show(on_axes(angles, "mapA", x, y, "deg"))
        second = self.window.add_stack_to_experiment(on_axes(angles[::-1], "mapB", x, y[::-1], "deg"))
        mask = self.window.add_stack_to_experiment(on_axes((rows < 15).astype(float), "low_y", x, y))
        self.window.run_command("angle_histogram")
        self.settle()
        histogram = self.window.angle_histogram_window
        histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(360))
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(mask))
        histogram.spin_threshold.setValue(0.5)
        self.settle()
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[first, second]):
            histogram.show_dataset_series()
        self.settle()
        counted = {name: list(one.centers[one.counts > 0]) for name, one in histogram.series_windows[-1].entries}
        self.assertEqual(counted, {"mapA": [12.5], "mapB": [12.5]})

    def test_only_where_takes_a_threshold_of_a_map_of_small_numbers(self) -> None:
        x, y = np.arange(20) * 0.1, np.arange(20) * 0.1
        columns = np.indices((20, 20))[1]
        _item, _display = self.show(on_axes(np.where(columns < 10, 10.0, 100.0), "angle", x, y, "deg"))
        weak = self.window.add_stack_to_experiment(on_axes(np.where(columns < 10, 1e-6, 1e-5), "amplitude", x, y))
        self.window.run_command("angle_histogram")
        self.settle()
        histogram = self.window.angle_histogram_window
        histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(360))
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(weak))
        self.settle()
        histogram.spin_threshold.setValue(5e-6)  # four decimals made it 0
        self.settle()
        self.assertAlmostEqual(histogram.spin_threshold.value(), 5e-6)
        self.assertEqual(int(histogram.histogram.total), 200)

    def test_arrows_of_a_stack_without_units_read_the_layer_they_take(self) -> None:
        # The unit was guessed from the first layer (−3…3: radians) and the
        # arrows taken from the layer shown (120: degrees).
        first = np.random.default_rng(3).uniform(-3.0, 3.0, (32, 32))
        item_id, display = self.show(ImageStack(np.stack([first, np.full((32, 32), 120.0)]), name="spin_angle"))
        display.set_frame(1)
        item = self.window.experiment.get(item_id)
        self.assertEqual((self.window._arrow_map_unit(item.stack, 0), self.window._arrow_map_unit(item.stack, 1)), ("radians", "degrees"))
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        self.addCleanup(dialog.close)
        blocks = self.window._arrow_map_field(display, dialog.settings())
        np.testing.assert_allclose(blocks.angle, 120.0)
        self.assertEqual(self.window._arrow_map_unit_note(item, display), "No units: read as degrees.")


if __name__ == "__main__":
    unittest.main()
