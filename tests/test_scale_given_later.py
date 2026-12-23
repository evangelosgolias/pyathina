"""What was measured on an image stays with it when the image is given another
scale after: the area of a set for the sum rules, the photon energy of a line
profile."""

from __future__ import annotations

import unittest
from functools import partial

import numpy as np
from PyQt6.QtCore import QPointF

from pyathina.analysis import area_mask, stored_analysis_metadata
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, reverse_stack, select_stack_layers
from pyathina.models import ImageStack
from pyathina.spectrum_sets import area_geometry
from tests.main_window_case import MainWindowTestCase, set_scaling


def record_operation(stack: ImageStack, command: str) -> None:
    """The step of a console line in the history of ``stack``."""
    stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "console", "parameters": {"command": command}}]


class AreasOfASetTests(MainWindowTestCase):
    """Drawn on w1 or w2, which is cut, binned or given another scale after:
    the sum rules take the pixels it was drawn on."""

    SHAPES = (
        {"type": "rectangle", "bounds": [3.0, 2.0, 2.5, 1.7]},
        {"type": "ellipse", "bounds": [3.0, 2.0, 2.6, 1.9]},
        # (No corner on a pixel's centre: rounding decides whether that one is inside.)
        {"type": "polygon", "points": [[2.95, 1.94], [5.6, 2.3], [5.1, 4.4], [3.4, 3.9]]},
        {"type": "point", "point": [4.0, 3.0]},
    )
    UM = {"x": "µm", "y": "µm"}

    def _stack(self, name: str, *, y_falls: bool = False):
        stack = ImageStack(np.random.default_rng(1).normal(100.0, 1.0, (12, 40, 60)), name=name)
        z = stack.data_array.coords["z"].copy(data=np.arange(700.0, 712.0))
        z.attrs.update(long_name="Photon energy", units="eV")
        stack = ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name=name)
        stack = stack.with_linear_axis_ranges(
            x_range=(0.0, 14.75), y_range=(9.75, 0.0) if y_falls else (0.0, 9.75), axis_units=self.UM
        )
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack))

    def _areas_on(self, item) -> list:
        """An area of every shape drawn on ``item``: (dataset, its pixels)."""
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        self.window._set_active_window(item.item_id, display)
        areas = []
        for shape in self.SHAPES:
            display.viewer.set_selection_geometry(shape)
            self.window.plot_z_profile()
            self.window.save_z_profile()
            area = list(self.window.experiment.items())[-1]
            areas.append((area, area_mask(area_geometry(area), item.stack.x_coords, item.stack.y_coords)))
        return areas

    SCALES = {
        "moved": ((3.0, 17.75), (0.0, 9.75), "µm"),
        "half": ((0.0, 7.375), (0.0, 4.875), "µm"),
        "pixels": ((0.0, 59.0), (0.0, 39.0), ""),
        "the other way": ((14.75, 0.0), (9.75, 0.0), "µm"),
    }

    def _set_scale(self, item, x_range, y_range, unit: str) -> None:
        """SetScale in the console."""
        for axis, (first, last) in (("x", x_range), ("y", y_range)):
            error = self.window._run_waves_command(f'SetScale/I {axis}, {first}, {last}, "{unit}", {item.name}')
            self.assertIsNone(error)

    def test_the_pixels_are_those_it_was_drawn_on(self) -> None:
        """Set scaling and SetScale take the numbers of the areas with them."""
        for give in (partial(set_scaling, self.window), self._set_scale):
            for drawn_on in (0, 1):
                for rescaled in ((0,), (1,), (0, 1)):
                    pair = [self._stack("w1"), self._stack("w2")]
                    areas = self._areas_on(pair[drawn_on])
                    for name in ("half", "moved", "the other way", "pixels"):  # one after the other
                        for k in rescaled:
                            give(pair[k], *self.SCALES[name])
                        # w2 is laid on w1 by its axes: turned where they run the other way.
                        turned = name == "the other way" and rescaled != (0, 1)
                        for area, drawn in areas:
                            right = drawn[::-1, ::-1] if turned and drawn_on == 1 else drawn
                            with self.subTest(way=str(give)[:40], drawn_on=drawn_on, rescaled=rescaled, scale=name, area=area_geometry(area)["type"]):
                                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], right)
                    for item in pair:
                        self.window.experiment.remove(item.item_id)

    def test_areas_that_an_older_athina_left_behind(self) -> None:
        """SetScale in the console of athina until 1.42.3 gave w2 another scale
        and left the numbers of its areas: w1 has the scale of then."""
        pair = [self._stack("w1"), self._stack("w2")]
        areas = self._areas_on(pair[1])
        before = pair[1].stack
        for name in ("moved", "half"):
            x_range, y_range, _unit = self.SCALES[name]
            pair[1].stack = before.with_linear_axis_ranges(x_range=x_range, y_range=y_range)
            record_operation(pair[1].stack, f'SetScale/I x, {x_range[0]}, {x_range[1]}, "um", w2')
            for area, right in areas:
                with self.subTest(scale=name, area=area_geometry(area)["type"]):
                    np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], right)

    def test_cut_since_then_and_w1_counted_anew(self) -> None:
        """The area has other pixel numbers after the cut, by its own axes; by
        those of w1, given a scale from 0 again, just the ones it had."""
        pair = [self._stack("w1"), self._stack("w2")]
        areas = self._areas_on(pair[1])
        for item in pair:
            cut = ImageStack.from_xarray(item.stack.data_array.isel(y=slice(4, 40), x=slice(6, 60)), name=item.name)
            cut.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "crop"}]
            item.stack = cut
        set_scaling(self.window, pair[0], (0.0, 0.25 * 53), (0.0, 0.25 * 35))
        for area, drawn in areas:
            with self.subTest(area_geometry(area)["type"]):
                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], drawn[4:40, 6:60])

    def test_an_image_cut_elsewhere_since(self) -> None:
        """Of the same size, its pixels are at other places of the image: the
        ones that lay there were taken (Set Equal Lateral Dimensions, Restore
        from backup, and again from the other side)."""
        pair = [self._stack("w1"), self._stack("w2")]
        whole = [item.stack.data_array for item in pair]
        for item in pair:
            item.stack = ImageStack.from_xarray(item.stack.data_array.isel(y=slice(2, 36), x=slice(4, 56)), name=item.name)
        areas = self._areas_on(pair[0])
        for item, data in zip(pair, whole):
            item.stack = ImageStack.from_xarray(data.isel(y=slice(6, 40), x=slice(8, 60)), name=item.name)
        for area, drawn in areas:
            with self.subTest(area_geometry(area)["type"]):
                right = np.zeros((40, 60), dtype=bool)
                right[2:36, 4:56] = drawn
                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], right[6:40, 8:60])

    def test_cut_or_binned_and_then_another_scale_of_w1(self) -> None:
        """An area of w2 goes by the axes of w2, those of w1 are others: the
        area lay beside the image, or was one pixel at its edge."""
        pair = [self._stack("w1"), self._stack("w2")]
        areas = self._areas_on(pair[1])
        for item in pair:
            item.stack = ImageStack.from_xarray(item.stack.data_array.isel(y=slice(4, 36), x=slice(6, 60)), name=item.name)
        set_scaling(self.window, pair[0], (0.0, 5.3), (0.0, 3.1))
        for area, drawn in areas:
            with self.subTest(area_geometry(area)["type"]):
                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], drawn[4:36, 6:60])

    def test_rows_stored_the_other_way(self) -> None:
        # The mask is one of the rows of w1, on which w2's are laid.
        pair = [self._stack("w1"), self._stack("w2", y_falls=True)]
        for drawn_on, y_range in ((0, (0.0, 4.875)), (1, (4.875, 0.0))):
            areas = self._areas_on(pair[drawn_on])
            for rescaled in (False, True):
                if rescaled:
                    set_scaling(self.window, pair[drawn_on], (3.0, 17.75), y_range)
                for area, drawn in areas:
                    with self.subTest(drawn_on=drawn_on, rescaled=rescaled, area=area_geometry(area)["type"]):
                        got = self.window._sum_rule_area(area.item_id, pair)[0]
                        np.testing.assert_array_equal(got, drawn[::-1] if drawn_on == 1 else drawn)

    def test_a_cropped_image_goes_by_places(self) -> None:
        pair = [self._stack("w1"), self._stack("w2")]
        areas = self._areas_on(pair[0])
        for item in pair:
            item.stack = ImageStack.from_xarray(item.stack.data_array.isel(y=slice(4, 36), x=slice(6, 60)), name=item.name)
        for area, drawn in areas:
            with self.subTest(area_geometry(area)["type"]):
                np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, pair)[0], drawn[4:36, 6:60])


class PhotonEnergyOfALineProfileTests(MainWindowTestCase):
    """Peak fitting and Quantify take the photon energy of the image the
    profile was measured on: 660 eV was taken for 670 when the z axis had been
    moved by a whole step, for it lies at another image's place then."""

    def _saved_profile(self, z, label: str, units: str, recorded):
        stack = ImageStack(np.random.default_rng(1).random((5, 20, 20)), name="scan")
        stack.data_array.coords["z"] = ("z", np.asarray(z, dtype=float), {"long_name": label, "units": units})
        if recorded is not None:
            stack.data_array.attrs["Photon Energy"] = {"value": recorded, "units": "eV"}
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(2)
        self.window._set_active_window(item_id, display)
        display.viewer._set_line_roi_points(QPointF(2.0, 5.0), QPointF(12.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.window.line_profile_window.btn_save_profile.click()
        return self.window.experiment.get(item_id), list(self.window.experiment.items())[-1]

    def _photon_energy(self, saved) -> float | None:
        return self.window._photon_energy_in(stored_analysis_metadata(saved), saved.profile.attrs)

    def test_it_is_that_of_its_own_image(self) -> None:
        changes = {
            "as it was": lambda stack: stack,
            "z moved by a step": lambda stack: stack.with_linear_axis_ranges(z_range=(1.0, 5.0)),
            "turned round": lambda stack: reverse_stack(stack, source_name="s"),
            "the first removed, then counted anew": lambda stack: select_stack_layers(
                stack, [1, 2, 3, 4], source_name="s"
            ).with_linear_axis_ranges(z_range=(0.0, 3.0)),
        }
        for name, change in changes.items():
            with self.subTest(name):
                item, saved = self._saved_profile(range(5), "", "", [650.0, 660.0, 670.0, 680.0, 690.0])
                item.stack = change(item.stack)
                self.assertEqual(self._photon_energy(saved), 670.0)

    def test_an_axis_of_photon_energies_is_looked_up(self) -> None:
        # Its energy follows when the axis is calibrated.
        item, saved = self._saved_profile([700.0, 701.0, 702.0, 703.0, 704.0], "Photon energy", "eV", None)
        self.assertEqual(self._photon_energy(saved), 702.0)
        item.stack = item.stack.with_linear_axis_ranges(z_range=(700.3, 704.3))
        self.assertAlmostEqual(self._photon_energy(saved), 702.3)


if __name__ == "__main__":
    unittest.main()
