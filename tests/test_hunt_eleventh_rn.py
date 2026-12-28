"""Review N of the eleventh hunt: the areas of the sum rules after Restore from
backup, polynomials through repeated x, and the one dataset selected while the
Data Browser is closed."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
from PyQt6.QtCore import QItemSelectionModel
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d

from pyathina import baseline
from pyathina.image_operations import bin_stack
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase, set_scaling

ROWS, COLUMNS = slice(8, 15), slice(12, 22)  # of an image of 40 × 60 pixels


class AreaAfterRestoreTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules",)

    def stack(self, name: str):
        data = np.random.default_rng(3).normal(100.0, 1.0, (5, 40, 60))
        return self.window.experiment.get(
            self.window.add_stack_to_experiment(ImageStack(data, name=name))
        )

    def scaled(self, item, step: float, unit: str):
        set_scaling(self.window, item, (0.0, 59 * step), (0.0, 39 * step), unit)
        return self.window.experiment.get(item.item_id)

    def step(self, item, stack: ImageStack, name: str):
        """A processing step in place, as the panels store it."""
        window = self.window
        window.display_experiment_item(item.item_id)
        display = window.stack_display_windows[item.item_id]
        window._set_active_window(item.item_id, display)
        window._record_image_operation(stack, item, name, function_name=name)
        window._replace_active_processed_stack(item, display, stack)
        return window.experiment.get(item.item_id)

    def area(self, item, bounds):
        window = self.window
        window.display_experiment_item(item.item_id)
        display = window.stack_display_windows[item.item_id]
        window._set_active_window(item.item_id, display)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": list(bounds)})
        window.plot_z_profile()
        window.save_z_profile()
        return list(window.experiment.items())[-1]

    def restore(self, item):
        self.window.restore_experiment_backup(self.window.experiment.backup_for(item.item_id).item_id)
        return self.window.experiment.get(item.item_id)

    def assert_takes_the_pixels_drawn(self, area, w1, w2) -> None:
        mask = self.window._sum_rule_area(area.item_id, [w1, w2])[0]
        drawn = np.zeros((40, 60), dtype=bool)
        drawn[ROWS, COLUMNS] = True
        np.testing.assert_array_equal(mask, drawn)

    def test_area_in_a_unit_that_only_w1_has(self) -> None:
        """w2 was restored to a backup in pixels, its area is in µm and w1 in
        nm: the numbers of µm were taken for nm, one pixel in the corner."""
        w1, w2 = self.scaled(self.stack("w1"), 250.0, "nm"), self.stack("w2")
        self.window._create_backup(w2.item_id)
        w2 = self.scaled(w2, 0.25, "µm")
        w2 = self.step(w2, bin_stack(w2.stack, (1, 2, 2), source_name="w2"), "bin")
        area = self.area(w2, (2.9, 1.9, 2.45, 1.7))
        w2 = self.restore(w2)
        self.assertEqual(w2.stack.data.shape, w1.stack.data.shape)
        self.assert_takes_the_pixels_drawn(area, w1, w2)

    def test_restore_after_scaling_and_a_step_that_moves_pixels(self) -> None:
        """The backup is from before Set scaling: the area's numbers stayed in
        nm, and its image was in pixels again."""
        w1, w2 = self.stack("w1"), self.stack("w2")
        self.window._create_backup(w1.item_id)
        w1 = self.scaled(w1, 250.0, "nm")
        area = self.area(w1, (2900.0, 1900.0, 2450.0, 1700.0))
        moved = w1.stack.data_array.copy(deep=True, data=np.roll(w1.stack.data, 1, axis=2))
        w1 = self.step(w1, ImageStack.from_xarray(moved, name="w1"), "align_stack")
        self.assert_takes_the_pixels_drawn(area, w1, w2)
        w1 = self.restore(w1)
        self.assertNotEqual(w1.stack.axis_units("x"), "nm")
        self.assert_takes_the_pixels_drawn(area, w1, w2)

    def test_select_only_leaves_out_a_folder_selected_too(self) -> None:
        """Data Browser closed with a folder and the image in front selected:
        the folder stayed the one that the commands are about."""
        window, item = self.window, self.stack("A")
        folder = window.experiment.create_folder("F")
        window._refresh_browser()
        workspace = window.workspace
        workspace.select_datasets([item.item_id])
        row = workspace._browser_nodes[("folder", folder.folder_id)]
        row.setSelected(True)
        workspace.data_tree.setCurrentItem(row, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.assertEqual(workspace.selected_node(), ("folder", folder.folder_id))
        workspace.select_only(item.item_id)
        self.assertEqual(workspace.selected_node(), ("dataset", item.item_id))
        self.assertEqual(workspace.selected_item_ids(), [item.item_id])
        self.assertFalse(row.isSelected())


class PolynomialThroughRepeatedXTests(unittest.TestCase):
    def test_no_order_above_the_different_x(self) -> None:
        """Five points at three energies hold no polynomial of order 4: which
        of the many through them came out was a matter of the method (1.51.2:
        another one), far off between the points."""
        x = np.array([700.0, 700.0, 720.0, 740.0, 740.0])
        y = np.array([10.0, 12.0, 14.0, 30.0, 32.0])
        at = np.linspace(700.0, 740.0, 41)
        t = (at - 720.0) / 20.0
        parabola = 14.0 + 10.0 * t + 7.0 * t**2  # through 11, 14 and 31
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = baseline._polynomial(x, y, 4)
        np.testing.assert_allclose(fitted(at), parabola, rtol=1e-9)
        coefficients = baseline._coefficients(fitted)
        np.testing.assert_allclose(np.polyval(coefficients, at), parabola, rtol=1e-6)
        everywhere = np.concatenate([x, at[1:-1]])
        curve, _details = baseline._fit_model_baseline(
            everywhere, np.concatenate([y, np.zeros(39)]), kind="poly", degree=4,
            mask=np.arange(everywhere.size) < 5,
        )
        np.testing.assert_allclose(curve[5:], parabola[1:-1], rtol=1e-9)

    def test_a_spline_through_the_mean_at_each_x(self) -> None:
        # Without smoothing SciPy refused it: "x must be strictly increasing if s = 0".
        x = np.linspace(700.0, 720.0, 21)
        y = 100.0 + np.cos(x)
        once, _details = baseline._fit_model_baseline(x, y, kind="spline")
        twice = np.r_[x, 705.0, 715.0]
        values = np.r_[y, y[5] + 2.0, y[15] - 4.0]
        values[[5, 15]] -= 2.0, -4.0
        curve, _details = baseline._fit_model_baseline(twice, values, kind="spline")
        np.testing.assert_allclose(curve[:21], once, atol=1e-9)
        # With smoothing, counts came back as NaN: they differ by more than it allows.
        counts = 1e4 * values
        curve, _details = baseline._fit_model_baseline(twice, counts, kind="spline", smoothing=1.0)
        self.assertLess(np.abs(curve - counts).max(), 5e4)
        # As before where it allows more: all points count, each once.
        order = np.argsort(twice, kind="stable")
        smooth = gaussian_filter1d(values[order], 2.5, mode="nearest")
        wanted = UnivariateSpline((twice[order] - 700.0) / 20.0, smooth, s=5.0 * 23)((twice - 700.0) / 20.0)
        curve, _details = baseline._fit_model_baseline(twice, values, kind="spline", smoothing=5.0)
        np.testing.assert_allclose(curve, wanted, rtol=1e-9)
        # Three energies hold no cubic: a line, as with three points.
        curve, _details = baseline._fit_model_baseline(np.repeat([1.0, 2.0, 3.0], 2), np.repeat([2.0, 4.0, 6.0], 2), kind="spline")
        np.testing.assert_allclose(curve, np.repeat([2.0, 4.0, 6.0], 2), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
