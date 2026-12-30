"""Field loops smoothed in a set and with gaps, regions on log axes, angles at
the points of w2, and the sums of 4D data."""

from __future__ import annotations

import unittest

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import chunks
from pyathina.models import ImageStack
from pyathina.profile_operations import (
    ProfileOperationsBar,
    _along_path,
    _range_on_curve,
    aligned_profile_values,
    on_same_points,
    repeat_operation,
    smooth_profile,
)
from pyathina.spectrum_sets import find_sets
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

FIELD = 10.0 - np.abs(np.arange(-20.0, 21.0))


class LoopTests(unittest.TestCase):
    def test_a_gap_at_the_turn_keeps_the_branches_apart(self) -> None:
        # Two points on the two sides of a missing value at the turn were one point.
        x = np.concatenate((np.arange(-10.0, 11.0), np.arange(9.0, -11.0, -1.0)))
        path = np.arange(41.0) - 20.0
        for gap in (0, 1, 5):
            missing = np.abs(path) < gap / 2.0
            for passes in (0, 2):
                smooth, _details = smooth_profile(
                    x, np.where(missing, np.nan, path), algorithm="loess", span_percent=15.0, robust_iterations=passes
                )
                np.testing.assert_allclose(smooth, np.where(missing, np.nan, path), atol=1e-9)

    def test_a_missing_field_at_the_turn_keeps_them_apart_too(self) -> None:
        path = np.arange(41.0) - 20.0
        for gap in (0, 1, 3, 5):
            for both in (False, True):
                missing = np.abs(path) < gap / 2.0
                x = np.where(missing, np.nan, 10.0 - np.abs(path))
                smooth, _details = smooth_profile(
                    x, np.where(missing & both, np.nan, path), algorithm="loess", span_percent=15.0, robust_iterations=0
                )
                np.testing.assert_allclose(smooth, np.where(missing, np.nan, path), atol=1e-9)

    def test_a_missing_field_with_steps_of_two_sizes_or_two_readings(self) -> None:
        # On a branch the distance of the two fields is the path.
        up = np.r_[np.arange(-100.0, -10.0, 10.0), np.arange(-10.0, 10.0), np.arange(10.0, 101.0, 10.0)]
        field = np.r_[up, up[-2::-1]]
        for missing in range(2, up.size - 3):
            x = field.copy()
            x[missing] = np.nan
            smooth, _details = smooth_profile(x, field, algorithm="loess", span_percent=15.0, robust_iterations=0)
            np.testing.assert_allclose(smooth[1 : up.size - 6], np.where(np.isnan(x), x, field)[1 : up.size - 6], atol=1e-6)
        # Nor does a step back by chance (noise) make a turn of a gap.
        path = _along_path(np.r_[0.0, 20.0, 40.0, 60.0, 80.0, 87.396, np.nan, 87.646, 87.615, 95.0, 100.0, 80.0, 60.0, 40.0])
        self.assertAlmostEqual(path[7] - path[5], 0.25)
        # Each field read twice, those of the turn missing.
        path = np.repeat(np.arange(-10.0, 11.0), 2)
        branch = np.where(np.arange(42) < 21, -1.0, 1.0)
        x = np.where(np.abs(path) < 1.0, np.nan, 10.0 - np.abs(path))
        smooth, _details = smooth_profile(x, branch, algorithm="loess", span_percent=15.0, robust_iterations=0)
        np.testing.assert_allclose(smooth[~np.isnan(x)], branch[~np.isnan(x)], atol=1e-9)

    def test_a_gap_in_a_loop_of_angles(self) -> None:
        x = np.concatenate((np.arange(-10.0, 11.0), np.arange(9.0, -11.0, -1.0)))
        angles = 90.0 + 2.0 * (np.arange(41.0) - 20.0)
        angles[18:23] = np.nan
        smooth, _details = smooth_profile(
            x, angles, algorithm="loess", span_percent=15.0, robust_iterations=0, angle_period=360.0
        )
        np.testing.assert_allclose(smooth, angles, atol=0.1)

    def test_the_axis_of_each_spectrum_says_whether_it_is_a_loop(self) -> None:
        branches = np.clip(np.arange(-20.0, 21.0), -5.0, 5.0)
        for started_on_energies in (True, False):
            operation = {
                "kind": "smoothing", "energies": started_on_energies,
                "parameters": {"algorithm": "loess", "span_percent": 15, "robust_iterations": 0},
            }
            loop = repeat_operation(operation, FIELD, branches, "Field (mT)")[0]
            np.testing.assert_allclose(loop[[10, 30]], [-5.0, 5.0], atol=1e-9)
            scan = repeat_operation(operation, FIELD, branches, "Energy (eV)")[0]
            np.testing.assert_allclose(scan[[10, 30]], 0.0, atol=1e-9)


class LoopInSetTests(MainWindowTestCase):
    def test_apply_to_all_keeps_the_branches(self) -> None:
        experiment = self.window.experiment
        folder = experiment.create_folder("scans").folder_id
        steps = np.arange(-20.0, 21.0)
        for name, x, y, unit, kind in (
            ("A", steps, steps + 25.0, "eV", "Energy"), ("B", FIELD, np.clip(steps, -5.0, 5.0), "mT", "Field"),
        ):
            profile = xr.DataArray(y, dims="x", coords={"x": ("x", x, {"units": unit, "long_name": kind})})
            experiment.add_profile(profile, name=name, kind="x", parent_id=folder)
        self.window._refresh_browser()
        self.window._refresh_spectrum_sets()
        group = next(found for found in find_sets(experiment) if found.key == "folder:" + folder)
        panel = self.window.one_d_operations
        panel.set_bar.choose(group.key)
        for member in group.members:
            self.window._show_set_member(member)
            self.app.processEvents()
            panel.operations_bar.apply_smoothing({"algorithm": "loess", "span_percent": 15, "robust_iterations": 0})
            saved = self.window.apply_operation_to_set(group, panel.operations_bar.last_operation)
            self.assertEqual(len(saved), 2)
            np.testing.assert_allclose(saved[0].profile.values[[10, 30]], [15.0, 35.0], atol=1e-6)
            np.testing.assert_allclose(saved[1].profile.values[[10, 30]], [-5.0, 5.0], atol=1e-6)


class RegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_points_at_the_ends_count(self) -> None:
        steps = np.arange(11)
        for log_x, axis in (
            (True, 2.0**steps), (True, 9.0 * 2.0**steps), (True, 1e-15 * 2.0**steps), (True, 3e7 * 2.0**steps),
            (True, np.logspace(-6, 2, 11)), (False, 0.1 * steps), (False, 0.2 * steps - 1.0), (False, 700.0 + 0.1 * steps),
        ):
            for falling in (False, True):
                x = axis
                y = np.ones(11)
                y[3], y[7] = 30.0, 100.0
                if falling:
                    x, y = x[::-1], y[::-1]
                plot = pg.PlotWidget()
                plot.plot(x, y)
                plot.setLogMode(x=log_x, y=False)
                bar = ProfileOperationsBar(plot, lambda x=x, y=y: (x, y, []))
                saved = []
                bar.result_ready.connect(lambda _x, values, _name, details: saved.append((values, details)))
                for button, reference in ((bar.btn_normalize_max, 100.0), (bar.btn_normalize_mean, 133.0 / 5.0)):
                    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                    QTest.mouseClick(bar.btn_apply, Qt.MouseButton.LeftButton)
                    values, details = saved[-1]
                    self.assertAlmostEqual(details["reference_value"], reference)
                    np.testing.assert_allclose(values, y / reference)
                    # Made again on the same curve, from the region recorded.
                    np.testing.assert_allclose(repeat_operation(bar.last_operation, x, y)[0], y / reference)
                    # And on one whose energies are the same up to rounding.
                    for beside in (0.0, np.inf):
                        np.testing.assert_allclose(
                            repeat_operation(bar.last_operation, np.nextafter(x, beside), y)[0], y / reference
                        )
                bar.cancel_region_operation()
                dispose(bar, plot)

    def test_an_end_between_points_stays_there(self) -> None:
        x = np.array([-1.0, 0.0, np.nan, 1.0, 10.0, 100.0])
        self.assertEqual(_range_on_curve((1.0, 0.5), x, True), (10.0**0.5, 10.0))
        self.assertEqual(_range_on_curve((3.0, 0.5), x, False), (0.5, 3.0))
        self.assertEqual(_range_on_curve((0.0, 1.0), np.array([-1.0, np.nan]), True), (1.0, 10.0))
        low, _high = _range_on_curve((np.log10(10.0 + 1e-6), 2.0), x, True)
        self.assertGreater(low, 10.0)


class AnglesOfW2Tests(unittest.TestCase):
    def test_a_value_at_a_point_of_w2_is_its_own(self) -> None:
        # w1 - w2 of the same angles was a full turn at the last point.
        for period, first, last in ((360.0, 178.0, -180.0), (180.0, 88.0, -90.0), (360.0, -178.0, 180.0)):
            for x in ([0.0, 0.5, 1.0], [1.0, 0.25, 0.0], [0.0, 1.0, 2.0]):
                found = aligned_profile_values(x, [0.0, 1.0], [first, last], period=period)
                for place, value in zip(x, found):
                    if place in (0.0, 1.0):
                        self.assertEqual(value, first if place == 0.0 else last)
                    elif place > 1.0:
                        self.assertTrue(np.isnan(value))
                    else:  # between them the short way
                        way = (last - first + period / 2.0) % period - period / 2.0
                        apart = (value - first - place * way + period / 2.0) % period - period / 2.0
                        self.assertAlmostEqual(apart, 0.0)


    def test_the_same_point_up_to_rounding(self) -> None:
        # 0.7 of a text file and 7 * 0.1: at the fold, and at the last point.
        w2_x = np.arange(8) * 0.1
        for w2, period in ((np.r_[np.full(7, 178.0), -180.0], 360.0), (np.arange(8.0), None)):
            for x in (np.nextafter(w2_x, 9.0), np.nextafter(w2_x, -9.0), np.round(w2_x, 1)):
                np.testing.assert_array_equal(aligned_profile_values(x, w2_x, w2, period=period), w2)
                np.testing.assert_array_equal(aligned_profile_values(x[3:], w2_x, w2, period=period), w2[3:])


    def test_an_axis_over_many_decades_keeps_its_small_points(self) -> None:
        x = np.logspace(-12, 3, 31)  # 1 ps to 1000 s
        y = np.ones(31)
        y[1] = 100.0
        operation = {"kind": "region", "operation": "normalize", "statistic": "max", "region": [1e-12, 2.4e-12]}
        self.assertEqual(repeat_operation(operation, x, y)[2]["reference_value"], 1.0)
        found = aligned_profile_values([1.5e-12, 2e-12], x, x)
        np.testing.assert_allclose(found, [1.5e-12, 2e-12], rtol=1e-2)
        self.assertEqual(on_same_points(np.array([5.0]), np.array([5.0 + 1e-15]))[0], 5.0 + 1e-15)


class SumsOfChunksTests(unittest.TestCase):
    def test_a_map_has_the_numbers_of_the_t_profile(self) -> None:
        # 26 214 401 counts are 26 214 400 as float32.
        data = np.full((3, 2, 512, 512), 100, dtype=np.uint16)
        data[1:, :, 5, 5] += np.array([1, 2], dtype=np.uint16)[:, None]
        stack, mask = ImageStack(data, name="hs"), np.ones((512, 512), dtype=bool)
        for statistic, factor in (("sum", 1.0), ("mean", 512.0**2)):
            image = chunks.tz_map(stack, mask, statistic).data[0]
            np.testing.assert_array_equal(image[:, 1], chunks.t_profile(stack, mask, 1, statistic))
            np.testing.assert_array_equal((image[:, 0] - image[0, 0]) * factor, [0.0, 1.0, 2.0])


class MissingPixelsOfChunksTests(MainWindowTestCase):
    """The t profile and the t–z map say, as the Z profile, when a sum
    changes with the number of pixels that have a value."""

    def test_the_sum_says_what_is_missing(self) -> None:
        window = self.window
        for case, uneven in (("chunk", True), ("everywhere", False)):
            item_id = window.add_stack_to_experiment(ImageStack(np.full((3, 4, 5, 6), 10.0), name=case))
            window.display_experiment_item(item_id)
            window._set_active_window(item_id)
            display = window.stack_display_windows[item_id]
            display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
            display.show_roi(True)
            mask = display.viewer.selection_mask()
            data = window.experiment.get(item_id).full_stack.data
            half = np.where(np.arange(int(mask.sum())) % 2, 10.0, np.nan)
            for t in range(1 if uneven else 3):
                for z in range(1 if uneven else 4):
                    data[t, z][mask] = half
            for statistic in ("mean", "sum"):
                with self.subTest(case=case, statistic=statistic):
                    said = uneven and statistic == "sum"
                    window._set_active_window(item_id)
                    window._set_zprofile_statistic(statistic)
                    window.plot_t_profile(bring_to_front=False)
                    self.assertEqual("of the pixels have no value" in window.t_profile_window.info_label.text(), said)
                    window.make_active_tz_map()
                    self.assertEqual("of the pixels have no value" in window.statusBar().currentMessage(), said)


if __name__ == "__main__":
    unittest.main()
