"""Where a result is less sure than it looks, the program says so: overlap
classes of noise, components left out, the optical density of few counts,
averages that share layers, sums with pixels missing, resampling."""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtTest import QTest
from scipy.ndimage import gaussian_filter

from pyathina.analysis import ANALYSIS_METADATA_KEY, uneven_sum_note
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ResamplingDialog
from pyathina.rgb_composite import in_two_groups, otsu_threshold
from pyathina.spectral_pca import fit_spectral_pca, pca_outputs, reconstruct_pca
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.stxm import layers_of_few_counts
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def patches(rng, size: int, share: float) -> np.ndarray:
    """Patches over ``share`` of a square image."""
    smooth = gaussian_filter(rng.normal(size=(size, size)), 10)
    return smooth > np.quantile(smooth, 1.0 - share)


class OtsuGroupTests(MainWindowTestCase):
    def test_noise_is_not_two_groups(self) -> None:
        rng = np.random.default_rng(1)
        for blur in (0.0, 0.6, 2.0):  # white, the detector's, smoothed
            noise = rng.normal(size=(400, 400))
            noise = gaussian_filter(noise, blur) if blur else noise
            noise /= noise.std()
            for share, contrast, right in (
                (None, 0, False), (0.02, 3, False), (0.1, 2, False), (0.1, 10, True), (0.3, 5, True), (0.5, 5, True),
            ):
                there = patches(rng, 400, share) if share else np.zeros((400, 400), bool)
                values = there * float(contrast) + noise
                level = otsu_threshold(values)
                with self.subTest(blur=blur, share=share, contrast=contrast):
                    self.assertEqual(in_two_groups(values, level), right)
                    if right:
                        self.assertAlmostEqual((values >= level).mean(), share, delta=0.02)

    def test_a_rare_particle_and_a_hot_pixel(self) -> None:
        rng = np.random.default_rng(2)
        values = rng.normal(size=(400, 400))
        values[100:105, 100:105] += 100.0
        self.assertTrue(in_two_groups(values, otsu_threshold(values)))
        noise = rng.normal(size=(400, 400))
        noise[5, 5] = 1e4
        self.assertFalse(in_two_groups(noise, otsu_threshold(noise)))
        self.assertTrue(in_two_groups(np.ones((40, 40)), 1.0))

    def test_particles_that_thin_out(self) -> None:
        """Round particles have every thickness from nothing up: no dip, but
        far above the noise the share is right, and no word is due."""
        rng = np.random.default_rng(7)
        rows, columns = np.mgrid[:300, :300]
        density = np.zeros((300, 300))
        for radius, row, column in zip(rng.uniform(6, 25, 20), *rng.uniform(0, 300, (2, 20))):
            height = np.sqrt(np.clip(radius**2 - (rows - row) ** 2 - (columns - column) ** 2, 0, None)) / 25.0
            density = np.maximum(density, height)
        density = gaussian_filter(density, 1.0)
        for noise, right in ((1 / 100, True), (1 / 30, True), (1 / 3, False)):
            values = density + noise * rng.normal(size=density.shape)
            with self.subTest(noise=noise):
                self.assertEqual(in_two_groups(values, otsu_threshold(values)), right)

    def test_noise_of_other_kinds(self) -> None:
        rng = np.random.default_rng(8)
        noise = rng.normal(size=(300, 300))
        light = np.clip(gaussian_filter(rng.normal(size=(300, 300)), 20) * 35 - 1.3, 0, 1)
        for name, values in {
            "amounts cut at zero": np.clip(noise, 0, None),
            "counts": rng.poisson(3, (300, 300)).astype(float),
            "round numbers": np.round(noise * 1.3),
            "a falling tail": light + 0.1 * noise,  # its share: 30 % for 7 %
            "exponential": rng.exponential(size=(300, 300)),
        }.items():
            with self.subTest(name):
                self.assertFalse(in_two_groups(values, otsu_threshold(values)))
        there = patches(rng, 300, 0.3)
        for name, values in {
            "counts of two groups": rng.poisson(np.where(there, 25, 2)).astype(float),
            "yes and no": there.astype(float),
        }.items():
            with self.subTest(name):
                level = otsu_threshold(values)
                self.assertTrue(in_two_groups(values, level))
                self.assertAlmostEqual((values >= level).mean(), 0.3, delta=0.01)

    def test_the_window_says_so_for_otsu(self) -> None:
        self.window._suppress_close_save_prompt = True
        rng = np.random.default_rng(3)
        maps = {"Fe": rng.normal(size=(100, 100)), "Co": 10.0 * patches(rng, 100, 0.3) + rng.normal(size=(100, 100))}
        ids = [
            self.window.add_stack_to_experiment(ImageStack(data[None].astype(np.float32), name=name))
            for name, data in maps.items()
        ]
        self.window.show_rgb_composite(ids)
        composite = self.window.rgb_composite_window
        self.addCleanup(composite.close)
        composite.set_mode("classes")
        composite.refresh()
        width = composite.minimumSizeHint().width()
        self.assertTrue(composite.lbl_error.text().startswith("Fe: the pixels do not fall into two groups."))
        composite.set_threshold(0, composite.threshold(0))  # by hand
        composite.refresh()
        self.assertEqual(composite.lbl_error.text(), "")
        self.assertEqual(composite.minimumSizeHint().width(), width)


class ComponentsLeftOutTests(MainWindowTestCase):
    @staticmethod
    def stack(contrast: float, layers: int = 6) -> tuple[ImageStack, np.ndarray, np.ndarray]:
        """Counts whose light decays by 20 %, with domains whose sign turns
        in the second half of the layers."""
        rng = np.random.default_rng(4)
        light = 500.0 * np.linspace(1.0, 0.8, layers)[:, None, None]
        domains = np.where(patches(rng, 200, 0.5), 1.0, -1.0)
        sign = np.where(np.arange(layers) < layers // 2, 1.0, -1.0)
        signal = light * (1.0 + contrast * sign[:, None, None] * domains)
        noisy = signal + np.sqrt(3.2 * signal) * rng.normal(size=signal.shape)
        return ImageStack(noisy.astype(np.float32), name="series"), domains, sign

    def test_domains_that_a_reconstruction_loses(self) -> None:
        source, domains, sign = self.stack(0.03)
        result = fit_spectral_pca(source)
        self.assertEqual((result.suggested_components, result.suggested_by_scree), (2, 1))

        def contrast(data) -> float:
            return float((np.tensordot(sign, data, 1) / data.sum(axis=0) * domains).mean())

        self.assertAlmostEqual(contrast(source.data), 0.03, delta=0.003)
        self.assertLess(abs(contrast(reconstruct_pca(result, 1)[0])), 0.001)
        self.assertEqual(result.structured_beyond(1), [2])
        self.assertEqual(result.structured_beyond(2), [])
        name = "components_with_structure_left_out"
        for count, left in ((1, [2]), (2, None)):
            made = pca_outputs(result, count, source_metadata={}, reconstruction=True)["PCA reconstruction"]
            self.assertEqual(made.attrs[ANALYSIS_METADATA_KEY]["result"].get(name), left)

    def test_noise_shows_no_structure(self) -> None:
        for layers in (3, 6, 20, 60):
            source, _domains, _sign = self.stack(0.0, layers)
            self.assertEqual(fit_spectral_pca(source).structured, [], layers)
            smooth = np.stack([gaussian_filter(layer, 2.0) for layer in source.data])
            self.assertEqual(fit_spectral_pca(ImageStack(smooth)).structured, [], layers)

    def test_pixels_without_a_value(self) -> None:
        source, _domains, _sign = self.stack(0.03)
        data = source.data.copy()
        data[:, :60] = np.nan
        self.assertEqual(fit_spectral_pca(ImageStack(data)).structured, [2])

    def test_most_components_of_a_few_layers_are_materials(self) -> None:
        """Three materials at six energies: only two components are noise."""
        rng = np.random.default_rng(9)
        energy = np.linspace(0, 1, 6)
        density = sum(
            np.clip(gaussian_filter(rng.normal(size=(150, 150)), 9) * 20, 0, 1)
            * (0.3 + np.exp(-((energy - centre) ** 2) / 0.01))[:, None, None]
            for centre in (0.2, 0.4, 0.8)
        )
        result = fit_spectral_pca(ImageStack(rng.poisson(2000 * np.exp(-density)).astype(float)))
        self.assertEqual(result.structured, [2, 3, 4])

    def test_rounding_errors_are_no_structure(self) -> None:
        rng = np.random.default_rng(10)
        image = 1.0 + gaussian_filter(rng.normal(size=(120, 120)), 8)
        for layers in (3, 6, 20):
            for kind in (np.float64, np.float32):
                data = (image * np.linspace(1.0, 1.7, layers)[:, None, None] ** 2).astype(kind)
                self.assertEqual(fit_spectral_pca(ImageStack(data)).structured, [], (layers, kind))

    def test_hot_pixels_do_not_end_the_search(self) -> None:
        source, _domains, _sign = self.stack(0.05, 20)
        rng = np.random.default_rng(11)
        data = source.data.astype(float)
        for row, column in rng.integers(0, 200, (6, 2)):
            data[:, row, column] += 3e4 * rng.random(20)
        self.assertEqual(max(fit_spectral_pca(ImageStack(data)).structured), 8)

    def test_the_window_names_them(self) -> None:
        window = SpectralPCAWindow("source", self.stack(0.03)[0])
        self.addCleanup(dispose, window)

        def finish() -> None:
            deadline = time.monotonic() + 15
            while window.is_running and time.monotonic() < deadline:
                QTest.qWait(10)

        window.calculate_pca()
        finish()
        self.assertEqual(window.retained.value(), 2)  # nothing is left out with the number suggested
        self.assertNotIn("left out", window.status.text())
        window.retained.setValue(1)
        self.assertIn("PC2 shows structure in the eigenimage and is left out with 1", window.status.text())
        window.save_results(reconstruction=True)
        finish()
        self.assertIn("Results prepared", window.status.text())
        self.assertIn("PC2 shows structure", window.status.text())
        window.retained.setValue(2)
        self.assertIn("PCA complete", window.status.text())
        self.assertNotIn("shows structure", window.status.text())


class FewCountsTests(MainWindowTestCase):
    def test_layers_of_few_counts(self) -> None:
        counts = np.stack([np.full((10, 10), value) for value in (100.0, 20.0, 0.0)])
        # Not the last: at 0 there is no OD (a masked border, cut corners).
        self.assertEqual(layers_of_few_counts(counts, 100.0), 1)
        self.assertEqual(layers_of_few_counts(counts, [100.0, np.nan, 100.0]), 0)
        self.assertEqual(layers_of_few_counts(counts / 100.0, 1.0), 0)  # I/I₀ already
        counts[1:] = 100.0
        counts[1, 0, :5] = 20.0  # a twentieth of the pixels
        self.assertEqual(layers_of_few_counts(counts, 100.0), 0)
        counts[1, 0, 5] = 20.0
        self.assertEqual(layers_of_few_counts(counts, 100.0), 1)

    def test_calculate_od_says_so(self) -> None:
        self.window._suppress_close_save_prompt = True
        rng = np.random.default_rng(5)
        for light, says in ((20.0, True), (2000.0, False)):
            density = np.linspace(0.0, 1.5, 4)[:, None, None]
            data = rng.poisson(light * np.exp(-density) * np.ones((4, 40, 40))).astype(np.float32)
            item_id = self.window.add_stack_to_experiment(ImageStack(data, name=f"stack{light:g}"))
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
            panel = self.window.processing
            panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("value"))
            panel.spin_stxm_i0.setValue(light)
            saved = self.window.stxm_optical_density()
            message = self.window.statusBar().currentMessage()
            # Before the pixels without a value: a narrow window cuts the end.
            self.assertEqual("_od. Photon counts below 25 make the mean OD too high" in message, says, message)
            self.assertEqual("many pixels on 4 of 4 layers" in message, says, message)
            record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(record.get("layers_with_many_values_below_25"), 4 if says else None)


class SharedLayersTests(MainWindowTestCase):
    def test_random_sample_says_how_many_layers_are_in_both(self) -> None:
        self.window._suppress_close_save_prompt = True
        data = 100.0 + np.random.default_rng(6).normal(size=(10, 8, 8))
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="series"))
        for count, says in ((5, ""), (10, "10 layers are in both averages and cancel")):
            self.window.workspace.data_tree.setCurrentItem(self.window.workspace._browser_items[source_id])
            with patch("PyQt6.QtWidgets.QInputDialog.getInt", return_value=(count, True)) as asked:
                self.window.calculate_random_sample_xmcd()
            self.assertIn("quieter than the real noise", asked.call_args.args[2])
            message = self.window.statusBar().currentMessage()
            self.assertIn(says, message)
            self.assertEqual("in both averages" in message, bool(says))


class MissingPixelsTests(MainWindowTestCase):
    def test_a_sum_that_misses_pixels_on_some_layers(self) -> None:
        self.window._suppress_close_save_prompt = True
        nearly = np.ones((3, 5000))
        nearly[1, :2] = np.nan  # two pixels of 5000: not worth a word
        self.assertEqual(uneven_sum_note(nearly), "")
        nearly[1, 2:4985] = np.nan
        self.assertIn("up to 99.7 % of the pixels", uneven_sum_note(nearly))
        uneven = np.full((4, 10, 10), 2.0)
        uneven[2, :, 0] = np.nan
        even = np.full((4, 10, 10), 2.0)
        even[:, :, 0] = np.nan  # a border without values on every layer
        combo = self.window.processing.cmb_zprofile_stat
        for name, data, statistic, says in (
            ("uneven", uneven, "sum", True), ("uneven mean", uneven, "mean", False), ("even", even, "sum", False),
        ):
            item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (0.0, 0.0, 9.0, 9.0)})
            combo.setCurrentIndex(combo.findData(statistic))
            self.window.plot_z_profile(source_display=display)
            profile = self.window.z_profile_window
            with self.subTest(name=name):
                note = "up to 10 % of the pixels have no value, not alike on every layer"
                self.assertEqual(note in profile.info_label.text(), says, profile.info_label.text())
                label = profile._analysis_metadata["parameters"]["statistic_label"]
                self.assertEqual(note in label, says)
                if statistic == "sum":  # the values stay as they were
                    np.testing.assert_allclose(profile._y, np.nansum(data, axis=(1, 2)))


class ResamplingNoteTests(MainWindowTestCase):
    def test_a_much_smaller_image_takes_single_points(self) -> None:
        dialog = ResamplingDialog(ImageStack(np.zeros((1, 64, 64)), name="image"))
        self.addCleanup(dispose, dialog)
        self.assertTrue(dialog.lbl_points.isHidden())
        width = dialog.sizeHint().width()
        for size, hidden in ((32, True), (31, False), (128, True)):
            dialog._spins["x"].setValue(size)
            self.assertEqual(dialog.lbl_points.isHidden(), hidden, size)
            self.assertLessEqual(dialog.sizeHint().width(), width)


if __name__ == "__main__":
    unittest.main()
