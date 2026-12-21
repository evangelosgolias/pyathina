"""The same data stored another way must give the same result: an axis from
high to low, or values in another unit (the fourth hunt, 21 December 2026)."""

from __future__ import annotations

import math
import os
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift

from pyathina import baseline, xmcd, xmld
from pyathina import xas_edges as xe
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def make(data, x, y, z, units=("µm", "µm", "eV"), name="s") -> ImageStack:
    array = xr.DataArray(
        np.asarray(data),
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(np.asarray(z, float), dims=("z",), attrs={"units": units[2]}),
            "y": xr.DataArray(np.asarray(y, float), dims=("y",), attrs={"units": units[1]}),
            "x": xr.DataArray(np.asarray(x, float), dims=("x",), attrs={"units": units[0]}),
        },
    )
    return ImageStack.from_xarray(array, name=name)


class UnitsTests(unittest.TestCase):
    def test_a_pixel_by_pixel_xmld_fit_gives_the_same_angle_in_any_unit(self) -> None:
        # The solver stopped at once on values of 1e-9: K2 up to 11° off.
        rng = np.random.default_rng(7)
        angles = np.radians(np.arange(0.0, 180.0, 15.0))
        shape = (6, 6)
        k2 = rng.uniform(-np.pi / 2, np.pi / 2, shape)
        data = (
            20000.0
            + 3000.0 * rng.random(shape)
            + (300.0 + 500.0 * rng.random(shape)) * np.cos(2 * (angles[:, None, None] - k2))
            + rng.normal(0.0, 15.0, (angles.size, *shape))
        )
        design = np.column_stack(
            [np.ones(angles.size), np.cos(2 * angles), np.sin(2 * angles), np.cos(4 * angles)]
        )
        solved = np.linalg.lstsq(design, data.reshape(angles.size, -1), rcond=None)[0]
        expected = (0.5 * np.arctan2(solved[2], solved[1])).reshape(shape)
        for scale in (1.0, 1e-9, 1e-12, 1e6):
            with self.subTest(scale=scale):
                fitted = xmld.fit_xmld_map(
                    data * scale,
                    angles,
                    fit_function="K0 + K1*cos(2*(x - K2)) + K3*cos(4*x)",
                    constraints="K1 >= 0\nK2 > -pi/2\nK2 <= pi/2",
                )
                off = (fitted.coefficients[2] - expected + np.pi / 2) % np.pi - np.pi / 2
                self.assertLess(float(np.degrees(np.abs(off)).max()), 0.05)

    def test_a_fit_of_large_values_does_not_stop_at_its_start(self) -> None:
        # Residuals in the data's spread have a gradient 1/spread small: the
        # solver's absolute limit on it ended fits of 1e8 and more at once.
        rng = np.random.default_rng(2)
        angles = np.radians(np.arange(0.0, 180.0, 15.0))
        shape = (5, 8)
        data = (
            1.0
            + 0.2 * rng.random(shape)
            + (0.1 + 0.2 * rng.random(shape)) * np.cos(2 * angles[:, None, None])
            + rng.normal(0.0, 0.01, (angles.size, *shape))
        )
        design = np.column_stack([np.ones(angles.size), np.cos(2 * angles)])
        solved, residuals = np.linalg.lstsq(design, data.reshape(angles.size, -1), rcond=None)[:2]
        for scale in (1.0, 1e8, 1e10, 1e12, 1e-10):
            with self.subTest(scale=scale):
                fitted = xmld.fit_xmld_map(data * scale, angles, fit_function="K0 + K1*cos(2*x)", constraints="")
                np.testing.assert_allclose(
                    fitted.coefficients[1].ravel() / scale, solved[1], rtol=1e-5, atol=1e-7
                )
                np.testing.assert_allclose(fitted.chi_square.ravel() / scale**2, residuals, rtol=1e-4)

    def test_the_l23_baseline_is_the_same_fit_in_any_unit(self) -> None:
        # Counts were fitted unscaled and ended away from the least-squares
        # fit (a sum of squares of 6.8e7 for 4.5e7), differently for counts × 7.
        rng = np.random.default_rng(3)
        x = np.linspace(700.0, 730.0, 301)
        step = (
            1000.0
            + 4.0 * (x - 700.0)
            + 300.0 * (0.5 + np.arctan((x - 708.0) / 0.8) / np.pi)
            + 150.0 * (0.5 + np.arctan((x - 721.0) / 0.8) / np.pi)
        )
        y = np.rint(
            step
            + 2500.0 * np.exp(-(((x - 708.5) / 0.9) ** 2))
            + 1100.0 * np.exp(-(((x - 721.5) / 1.1) ** 2))
            + rng.normal(0.0, 12.0, x.size)
        )
        sums = []
        for factor in (1.0, 7.0, 1e6, 1e-9):
            fitted, _details = baseline._fit_model_baseline(x, y * factor, kind=baseline.XAS_L23_BASELINE_TYPE)
            sums.append(float(np.sum((fitted / factor - y) ** 2)))
        self.assertLess(max(sums), 4.53e7)  # the least-squares fit: 4.5253e7
        self.assertLess(max(sums) - min(sums), 1e-3 * min(sums))


class AngleUnitTests(unittest.TestCase):
    def test_a_radians_map_in_float32_with_a_pixel_at_two_pi(self) -> None:
        # 2π in float32 is 6.2831855: the whole map was read as degrees.
        from pyathina.angle_histogram import guess_angle_unit

        values = np.linspace(0.0, 2.0 * np.pi, 400).reshape(20, 20)
        self.assertEqual(guess_angle_unit(values), "radians")
        self.assertEqual(guess_angle_unit(values.astype(np.float32)), "radians")
        self.assertEqual(guess_angle_unit(np.linspace(0.0, 6.4, 50)), "degrees")


class EmptyAreaTests(unittest.TestCase):
    def test_smoothing_before_segmenting_does_not_mix_the_median_in(self) -> None:
        # Beside an empty (NaN) area the image's median was smoothed into the
        # domain pixels, which came out "neutral".
        rng = np.random.default_rng(4)
        image = np.where(np.arange(60)[None, :] < 30, 0.04, -0.04) + rng.normal(0.0, 0.004, (60, 60))
        image[:20, :20] = np.nan  # an empty corner inside the +0.04 domain
        stack = ImageStack(image[np.newaxis], name="xmcd")
        labels = xmcd.segment_domains(
            stack, method="otsu", mode="signed", smoothing_sigma=2.0, fill_holes=False
        ).data[0]
        beside = np.zeros((60, 60), dtype=bool)
        beside[:26, :26] = True
        beside &= np.isfinite(image)
        self.assertEqual(int(np.count_nonzero(labels[beside] == 0)), 0)
        self.assertEqual(len(set(labels[beside].tolist())), 1)


class ReversedAxisTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def test_saved_drift_correction_on_a_stack_stored_with_x_the_other_way(self) -> None:
        # The saved shifts were applied by column number: twice the drift.
        from pyathina.processing import ALIGNMENT_METHOD_CORRELATION, align_stack_to_reference

        window = self.window
        image = np.zeros((48, 56))
        for row, column in ((10, 12), (14, 40), (30, 20), (36, 44), (24, 30)):
            image[row - 2 : row + 3, column - 2 : column + 3] = 1.0
        image = gaussian_filter(image, 1.0) + 0.1
        moved = ((0.0, 0.0), (2.0, -3.0), (-3.0, 4.0))
        data = np.stack([nd_shift(image, step, order=1, mode="nearest") for step in moved])
        x, y, z = 10.0 + 0.5 * np.arange(56), 0.5 * np.arange(48), np.arange(3.0)

        def spot_x(stack: ImageStack, layer: int) -> float:
            values = stack.data[layer] - 0.1
            xs, ys = np.meshgrid(stack.x_coords, stack.y_coords)
            near = (np.abs(xs - 25.0) < 4.5) & (np.abs(ys - 12.0) < 4.5)
            return float((values * xs)[near].sum() / values[near].sum())

        source_id = window.add_stack_to_experiment(make(data, x, y, z, name="drift"))
        window.display_experiment_item(source_id)
        window._set_active_window(source_id)
        window.processing.radio_correlation.setChecked(True)
        with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
            "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
        ):
            window.run_alignment()
        window._on_alignment_finished(
            *align_stack_to_reference(window.experiment.get(source_id).stack.data, method=ALIGNMENT_METHOD_CORRELATION)
        )
        results = []
        for name, other in (
            ("same", make(data.copy(), x, y, z, name="same")),
            ("turned", make(data[:, :, ::-1].copy(), x[::-1].copy(), y, z, name="turned")),
        ):
            target_id = window.add_stack_to_experiment(other)
            window.display_experiment_item(target_id)
            window._set_active_window(target_id)
            window.workspace.reveal_node("dataset", source_id)
            QApplication.processEvents()
            with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "information"):
                window.processing.btn_apply_saved_drift.click()
            QApplication.processEvents()
            result = window.experiment.get(target_id).stack
            np.testing.assert_array_equal(result.x_coords, other.x_coords)  # stored as it was
            results.append([spot_x(result, layer) for layer in range(3)])
        for centres in results:
            self.assertLess(max(centres) - min(centres), 0.05)
        np.testing.assert_allclose(results[0], results[1], atol=1e-6)

    def test_sum_rules_pair_two_stacks_by_position(self) -> None:
        # w2 stored with y from high to low gave the area's spectrum of the
        # mirrored place, and the moment maps paired mirrored pixels.
        from pyathina import sum_rules as sr
        from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog

        window = self.window
        energy = np.round(np.arange(698.0, 738.0001, 0.5), 4)
        steps = xe.EdgeSteps(pre=700.5, edges=(707.0, 720.0), post=735.0, edge_set="l23")

        def gauss(centre: float, fwhm: float, area: float = 1.0):
            sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))
            return area * np.exp(-0.5 * ((energy - centre) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))

        def stack(sign: float, name: str, y_descending: bool) -> ImageStack:
            mean = 0.2 + xe.step_sum(energy, steps) + gauss(708.0, 2.0, 3.0) + gauss(721.0, 2.4, 1.5)
            dichroism = -0.6 * gauss(707.8, 1.8) + 0.3 * gauss(720.6, 2.2)
            y, x = 0.5 * np.arange(12.0), 0.5 * np.arange(16.0)
            magnetic = (y < 3.0)[:, None] & np.ones((12, 16), dtype=bool)
            data = np.array(
                [1000.0 + 300.0 * m + np.where(magnetic, sign * 150.0 * d, 0.0) for m, d in zip(mean, dichroism)]
            )
            if y_descending:
                data, y = data[:, ::-1, :].copy(), y[::-1].copy()
            return make(data, x, y, energy, name=name)

        plus = window.add_stack_to_experiment(stack(+1.0, "plus", False))
        found = {}
        for name, descending in (("minus", False), ("minus_turned", True)):
            minus = window.add_stack_to_experiment(stack(-1.0, name, descending))
            window.workspace.data_tree.clearSelection()
            window.open_sum_rules()
            rules = window.sum_rules_window
            window.display_experiment_item(plus)
            QApplication.processEvents()
            window.stack_display_windows[plus].viewer.set_selection_geometry(
                {"type": "rectangle", "bounds": (1.0, -0.2, 5.0, 2.6)}
            )
            QApplication.processEvents()
            (x1, y1), (_x2, y2) = window._sum_rule_spectra(plus, minus, "roi")["curves"]
            rules.cmb_region.setCurrentIndex(rules.cmb_region.findData("image"))
            rules.sources_changed.emit()
            QApplication.processEvents()
            area = sr.analyse(x1, y1, y2, rules.settings).moments
            before = {folder.folder_id for folder in window.experiment.folders("root")}
            options = MomentMapOptions(1, 0.2, ("orbital", "spin"), "maps")
            first, second = window.experiment.get(plus), window.experiment.get(minus)
            with patch.object(MomentMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted), patch.object(
                MomentMapsDialog, "options", return_value=options
            ):
                window._run_moment_maps(first, second, rules.settings, float(rules.result.split), options)
            end, new = time.monotonic() + 60.0, []
            while time.monotonic() < end and not new:
                QApplication.processEvents()
                new = [f for f in window.experiment.folders("root") if f.folder_id not in before]
                time.sleep(0.01)
            self.assertTrue(new, "the maps did not arrive")
            maps = {item.name: item for item in window.experiment.items(new[0].folder_id)}
            found[name] = (area["spin"], area["orbital"], np.nanmean(maps["m_spin_eff"].stack.data[0], axis=1))
        same, turned = found["minus"], found["minus_turned"]
        self.assertGreater(abs(same[0]), 0.5)
        np.testing.assert_allclose(turned[:2], same[:2], rtol=1e-9)
        np.testing.assert_allclose(turned[2], same[2], atol=1e-9)
        self.assertGreater(abs(float(same[2][0])), 0.5)  # the magnetic rows
        self.assertLess(abs(float(same[2][-1])), 1e-6)  # and the others


if __name__ == "__main__":
    unittest.main()
