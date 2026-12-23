"""Review R of the eleventh hunt: saved areas that SetScale in the console left
behind (athina until 1.42.4), and Restore from backup after SetScale."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF

from pyathina.analysis import area_mask
from pyathina.models import ImageStack
from pyathina.spectrum_sets import area_geometry
from tests.main_window_case import MainWindowTestCase


class AreasLeftBehindTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules",)
    SHAPES = (
        {"type": "rectangle", "bounds": [3.0, 2.0, 2.45, 1.7]},
        {"type": "ellipse", "bounds": [3.03, 2.05, 2.6, 1.9]},
        {"type": "polygon", "points": [[2.95, 1.94], [5.6, 2.3], [5.1, 4.4], [3.4, 3.9]]},
        {"type": "point", "point": [4.05, 2.95]},
    )
    MOVED = ((3.0, 17.75), (-2.0, 7.75), "µm")  # as many pixels in an area, another place
    SCALES = (MOVED, ((0.0, 29.5), (0.0, 19.5), "µm"), ((0.0, 14750.0), (0.0, 9750.0), "nm"))

    def stack(self, name: str):
        data = np.random.default_rng(3).normal(100.0, 1.0, (5, 40, 60)).astype(np.float32)
        stack = ImageStack(data, name=name).with_linear_axis_ranges(
            x_range=(0.0, 14.75), y_range=(0.0, 9.75), axis_units={"x": "µm", "y": "µm"}
        )
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack))

    def step(self, item, name: str, shift: int = 0):
        """A processing step in place, as the panels store it."""
        window = self.window
        window.display_experiment_item(item.item_id)
        display = window.stack_display_windows[item.item_id]
        window._set_active_window(item.item_id, display)
        data = item.stack.data_array.copy(deep=True, data=np.roll(item.stack.data, shift, axis=2))
        result = ImageStack.from_xarray(data, name=item.name)
        window._record_image_operation(result, item, name, function_name=name)
        window._replace_active_processed_stack(item, display, result)
        return window.experiment.get(item.item_id)

    def areas(self, item) -> list:
        """An area of every shape drawn on ``item``: (dataset, its pixels)."""
        window = self.window
        window.display_experiment_item(item.item_id)
        display = window.stack_display_windows[item.item_id]
        window._set_active_window(item.item_id, display)
        areas = []
        for shape in self.SHAPES:
            display.viewer.set_selection_geometry(shape)
            window.plot_z_profile()
            window.save_z_profile()
            area = list(window.experiment.items())[-1]
            areas.append((area, area_mask(area_geometry(area), item.stack.x_coords, item.stack.y_coords)))
        return areas

    def set_scale_of_then(self, item, scale):
        """SetScale of athina until 1.42.4: the image only, not its areas."""
        x_range, y_range, unit = scale
        stack = item.stack.with_linear_axis_ranges(
            x_range=x_range, y_range=y_range, axis_units={"x": unit, "y": unit}
        )
        self.window._record_image_operation(
            stack, item, "console", parameters={"command": f'SetScale/I x, {x_range[0]}, {x_range[1]}, "{unit}", {item.name}'}
        )
        self.window.experiment.update_stack(item.item_id, stack, update_name=False)
        return self.window.experiment.get(item.item_id)

    def assert_on_their_pixels(self, areas, pair) -> None:
        for area, drawn in areas:
            with self.subTest(area=area_geometry(area)["type"]):
                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], drawn)

    def clear(self) -> None:
        for item in list(self.window.experiment.items()):
            if item.stack is not None and self.window.experiment.get(item.item_id) is not None:
                self.window.experiment.remove(item.item_id)

    def test_sum_rules_find_the_pixels_by_the_spectrum_of_the_area(self) -> None:
        """Drift corrected before the area was drawn, a point, or moved by whole
        pixels: other pixels were averaged without a word."""
        for before in (None, "align_stack"):
            for scale in self.SCALES[:2]:
                w1, w2 = self.stack("w1"), self.stack("w2")
                if before:
                    w2 = self.step(w2, before)
                areas = self.areas(w2)
                w2 = self.set_scale_of_then(w2, scale)
                with self.subTest(before=before, scale=scale):
                    self.assert_on_their_pixels(areas, [w1, w2])
                self.clear()

    def test_restore_leaves_an_area_that_was_left_behind(self) -> None:
        """It has the numbers of the backup's axes already."""
        for scale in self.SCALES:
            for shift in (0, 1):
                w1, w2 = self.stack("w1"), self.stack("w2")
                self.window._create_backup(w2.item_id)
                areas = self.areas(w2)
                w2 = self.set_scale_of_then(w2, scale)
                if shift:
                    w2 = self.step(w2, "align_stack", shift)
                self.window.restore_experiment_backup(self.window.experiment.backup_for(w2.item_id).item_id)
                with self.subTest(scale=scale, shift=shift):
                    self.assert_on_their_pixels(areas, [w1, self.window.experiment.get(w2.item_id)])
                self.clear()

    def test_restore_leaves_a_line_that_was_left_behind(self) -> None:
        window = self.window
        for scale in self.SCALES:
            for shift in (0, 1):
                item = self.stack("w")
                window._create_backup(item.item_id)
                window.display_experiment_item(item.item_id)
                display = window.stack_display_windows[item.item_id]
                window._set_active_window(item.item_id, display)
                display.viewer._set_line_roi_points(QPointF(2.5, 2.0), QPointF(7.5, 5.0))
                display.viewer.set_line_profile_defined(True)
                window.plot_line_profile(source_display=display)
                window.save_line_profile()
                line = list(window.experiment.items())[-1]
                item = self.set_scale_of_then(item, scale)
                if shift:
                    item = self.step(item, "align_stack", shift)
                window.restore_experiment_backup(window.experiment.backup_for(item.item_id).item_id)
                geometry = window._stored_analysis_metadata(line)["geometry"]
                with self.subTest(scale=scale, shift=shift):
                    np.testing.assert_allclose(geometry["start_physical"], (2.5, 2.0))
                    np.testing.assert_allclose(geometry["end_physical"], (7.5, 5.0))
                self.clear()

    def test_restore_after_setscale_in_the_console_and_a_step(self) -> None:
        """As after Set scaling: the numbers of the areas go back with the axes."""
        for (x_range, y_range, unit) in self.SCALES:
            w1, w2 = self.stack("w1"), self.stack("w2")
            self.window._create_backup(w2.item_id)
            areas = self.areas(w2)
            for axis, (first, last) in (("x", x_range), ("y", y_range)):
                self.assertIsNone(self.window._run_waves_command(f'SetScale/I {axis}, {first}, {last}, "{unit}", w2'))
            w2 = self.step(self.window.experiment.get(w2.item_id), "align_stack", 1)
            self.window.restore_experiment_backup(self.window.experiment.backup_for(w2.item_id).item_id)
            with self.subTest(unit=unit, x=x_range):
                self.assert_on_their_pixels(areas, [w1, self.window.experiment.get(w2.item_id)])
            self.clear()

