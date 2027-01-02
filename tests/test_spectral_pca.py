from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.analysis import ANALYSIS_METADATA_KEY
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.spectral_pca import (
    cluster_pca, fit_spectral_pca, pca_outputs, reconstruct_pca,
    suggest_components,
)
from pyathina.spectral_pca_window import SpectralPCAWindow


def mixture():
    spectra = np.array([[1., 2., 5., 2., 1.], [5., 3., 1., 2., 4.]])
    abundance = np.linspace(.05, .95, 48).reshape(6, 8)
    values = spectra[0, :, None, None] * abundance + spectra[1, :, None, None] * (1 - abundance)
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={
        "z": xr.DataArray([280., 282., 285., 290., 300.], dims="z", attrs={"units": "eV", "label": "Energy"}),
        "y": xr.DataArray(np.arange(6) * -.2, dims="y", attrs={"units": "µm"}),
        "x": xr.DataArray(np.arange(8) * .3, dims="x", attrs={"units": "µm"}),
    })
    return ImageStack.from_xarray(da, name="Mixture")


class SpectralPCATests(unittest.TestCase):
    def test_uncentered_matches_second_moment_and_recovers_mixture(self):
        source = mixture()
        result = fit_spectral_pca(source)
        matrix = source.data.reshape(5, -1).T
        reference = np.linalg.eigvalsh(matrix.T @ matrix)[::-1]
        np.testing.assert_allclose(result.eigenvalues, reference, atol=1e-11)
        reconstructed, residual = reconstruct_pca(result, 2)
        np.testing.assert_allclose(reconstructed, source.data, atol=1e-12)
        np.testing.assert_allclose(residual, 0, atol=1e-12)
        np.testing.assert_allclose(result.components @ result.components.T, np.eye(5), atol=1e-12)
        self.assertAlmostEqual(result.fractions.sum(), 1.)
        self.assertEqual(np.count_nonzero(result.eigenvalues > 1e-9), 2)
        for component in result.components:
            self.assertGreaterEqual(component[np.argmax(np.abs(component))], 0)

    def test_suggestion_is_the_components_before_the_elbow(self):
        # k values far above a flat noise level: the elbow on the log scree
        # is the first noise value (index k), so k components are suggested.
        for k in (1, 2, 3, 4):
            scree = np.r_[np.geomspace(1e6, 1e4, k), np.linspace(1.2, 1.0, 20)]
            self.assertEqual(suggest_components(scree), k)
        # A stack of exactly three materials with noise.
        rng = np.random.default_rng(3)
        energies = np.linspace(700., 720., 30)
        spectra = np.array([np.exp(-((energies - c) / 1.5) ** 2) + .3 for c in (705., 710., 715.)])
        values = (spectra.T @ rng.uniform(.1, 1., (3, 20 * 20))).reshape(30, 20, 20)
        values += rng.normal(0., .01, values.shape)
        for center in (False, True):
            result = fit_spectral_pca(ImageStack(values, name="three"), center=center)
            self.assertEqual(result.suggested_components, 3)

    def test_centered_mean_and_error_monotonicity(self):
        source = mixture()
        result = fit_spectral_pca(source, center=True)
        np.testing.assert_allclose(result.mean, source.data.mean(axis=(1, 2)))
        reconstructed, residual = reconstruct_pca(result, 1)
        np.testing.assert_allclose(reconstructed, source.data, atol=1e-12)
        np.testing.assert_allclose(residual, 0, atol=1e-12)
        noisy = source.copy()
        noisy.data[:] += np.random.default_rng(0).normal(0, .1, noisy.data.shape)
        result = fit_spectral_pca(noisy)
        errors = [np.linalg.norm(reconstruct_pca(result, n)[1]) for n in range(1, 6)]
        self.assertTrue(np.all(np.diff(errors) <= 0))

    def test_roi_fit_projects_full_image_and_excludes_nonfinite_spectra(self):
        source = mixture()
        source.data[0, 0, 0] = np.nan
        source.data[1, 0, 1] = np.inf
        mask = np.zeros(source.shape2d, dtype=bool)
        mask[1:3, 1:4] = True
        result = fit_spectral_pca(source, fit_mask=mask, layers=[4, 1, 0], center=True)
        self.assertEqual(result.training.sum(), 6)
        self.assertEqual(result.valid.sum(), 46)
        np.testing.assert_allclose(result.mean, source.data[[4, 1, 0]][:, mask].mean(axis=1))
        self.assertTrue(np.isfinite(result.eigenimages[:, 5, 7]).all())
        self.assertTrue(np.isnan(result.eigenimages[:, 0, :2]).all())
        source.data[:] = 0
        self.assertTrue(np.nanmax(result.source.data) > 0)  # owned snapshot

    def test_optical_density_from_i0_roi_matches_known_absorption(self):
        absorption = mixture().data * .1
        absorption[:, 0, :] = 0
        reference = np.array([100, 110, 120, 130, 140.])
        source = mixture()
        source.data[:] = reference[:, None, None] * np.exp(-absorption)
        mask = np.zeros(source.shape2d, bool)
        mask[0] = True
        result = fit_spectral_pca(source, preprocessing="od", i0_mask=mask)
        np.testing.assert_allclose(result.matrix.T.reshape(source.data.shape), absorption, atol=1e-14)
        result2 = fit_spectral_pca(source, preprocessing="od", i0=reference, layers=[1, 3, 4])
        np.testing.assert_allclose(result2.matrix.T.reshape(3, 6, 8), absorption[[1, 3, 4]], atol=1e-14)
        source.data[2, 2, 2] = 0
        self.assertFalse(fit_spectral_pca(source, preprocessing="od", i0=reference).valid.reshape(6, 8)[2, 2])

    def test_mean_normalization_and_validation(self):
        source = mixture()
        source.data[:, 0, 0] = 0
        result = fit_spectral_pca(source, preprocessing="mean")
        self.assertFalse(result.valid[0])
        np.testing.assert_allclose(result.matrix[result.valid].mean(axis=1), 1)
        for kwargs in ({"layers": [0]}, {"layers": [0, 0]}, {"layers": [-1, 0]},
                       {"fit_mask": np.zeros((6, 8), bool)}, {"fit_mask": np.ones((2, 2), bool)},
                       {"preprocessing": "od", "i0": np.zeros(5)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_spectral_pca(source, **kwargs)
        with self.assertRaises(InterruptedError):
            fit_spectral_pca(source, cancelled=lambda: True)
        with self.assertRaises(ValueError):
            fit_spectral_pca(ImageStack(np.zeros((3, 2, 2))))

    def test_a_difference_spectrum_of_zero_mean_is_left_out_in_any_order(self):
        # 0.1 + 0.2 - 0.1 - 0.2 is 1e-17 in this order: divided by it, the
        # first eigenvalue was 2e33.
        for second in ([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, -0.1, -np.nextafter(0.2, 1.0)]):
            pixels = np.array([[0.1, 0.2, -0.1, -0.2], second, [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
            for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
                with self.subTest(second=second, order=order):
                    result = fit_spectral_pca(
                        ImageStack(pixels[:, order].T.reshape(4, 2, 2)), preprocessing="mean"
                    )
                    kept = second[0] == 1.0
                    self.assertEqual(result.valid.tolist(), [False, kept, True, True])
                    self.assertAlmostEqual(result.eigenvalues[0], 12.0 if kept else 8.0)
        # A small mean of large values is one, of counts too.
        data = np.array([[30000.0, 5.0], [-30000.0, 6.0], [1e-6, 7.0]]).reshape(3, 1, 2)
        self.assertTrue(fit_spectral_pca(ImageStack(data), preprocessing="mean").valid.all())

    def test_clusters_over_a_high_background(self):
        # The offset common to all scores took the difference away: wrong
        # labels at 1e9 and above, and distances that were not 0.
        for baseline in (0.0, 1e6, 1e9, 1e12):
            for top_half in (False, True):
                with self.subTest(baseline=baseline, top_half=top_half):
                    data = np.full((2, 4, 4), baseline)
                    data[:, :, 3] += 1.0
                    mask = np.zeros((4, 4), bool)
                    mask[:2 if top_half else 4] = True
                    clusters = cluster_pca(fit_spectral_pca(ImageStack(data), fit_mask=mask), 1, 2)
                    np.testing.assert_array_equal(clusters.labels, [[1, 1, 1, 2]] * 4)
                    np.testing.assert_allclose(clusters.distances, 0.0, atol=1e-15 * max(baseline, 1.0))

    def test_a_cluster_of_one_pixel_has_no_standard_deviation(self):
        data = np.ones((3, 4, 4))
        data[0, :2], data[:, 3, 3] = 2.0, 50.0
        clusters = cluster_pca(fit_spectral_pca(ImageStack(data), center=True), 2, 2, seed=1)
        one = int(np.argmin(np.bincount(clusters.labels.ravel())[1:]))
        self.assertTrue(np.isnan(clusters.standard_deviations[one]).all())
        self.assertTrue(np.isfinite(clusters.standard_deviations[1 - one]).all())
        np.testing.assert_allclose(clusters.spectra[one], 50.0)

    def test_clustering_separates_known_spectral_classes_and_preserves_invalid(self):
        source = mixture()
        source.data[:, :, :4] = np.array([1, 2, 5, 2, 1])[:, None, None]
        source.data[:, :, 4:] = np.array([5, 3, 1, 2, 4])[:, None, None]
        source.data[:, 0, 0] = np.nan
        result = fit_spectral_pca(source)
        clusters = cluster_pca(result, 2, 2, seed=42)
        repeated = cluster_pca(result, 2, 2, seed=42)
        np.testing.assert_array_equal(clusters.labels, repeated.labels)
        self.assertEqual(clusters.labels[0, 0], 0)
        self.assertTrue(np.isnan(clusters.distances[0, 0]))
        self.assertEqual(len(np.unique(clusters.labels[1:, :4])), 1)
        self.assertEqual(len(np.unique(clusters.labels[:, 4:])), 1)
        self.assertNotEqual(clusters.labels[1, 0], clusters.labels[1, 7])
        np.testing.assert_allclose(clusters.distances[1:], 0, atol=1e-12)
        self.assertEqual(clusters.counts.sum(), 47)
        with self.assertRaises(ValueError):
            cluster_pca(result, 1, 2, exclude_first=True)
        reduced = cluster_pca(result, 2, 2, exclude_first=True)
        self.assertEqual(reduced.settings["components"], [2])

    def test_calibrated_outputs_round_trip_with_provenance(self):
        source = mixture()
        result = fit_spectral_pca(source, layers=[0, 2, 4])
        clusters = cluster_pca(result, 2, 2)
        outputs = pca_outputs(result, 2, source_metadata={"item_id": "original", "name": "Mixture"},
                              clusters=clusters, reconstruction=True)
        np.testing.assert_allclose(outputs["PCA eigenimages"].x, source.x_coords)
        np.testing.assert_allclose(outputs["PCA reconstruction"].z, source.z_coords[[0, 2, 4]])
        self.assertEqual(outputs["PC01 eigenspectrum"].spectral.attrs["units"], "eV")
        experiment = Experiment()
        for name, array in outputs.items():
            if array.ndim == 1:
                experiment.add_profile(array, name=name, kind="spectral_pca")
            else:
                experiment.add_stack(ImageStack.from_xarray(array), name=name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pca.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path)
        self.assertEqual(len(restored.items()), len(outputs))
        for item in restored.items():
            metadata = item.metadata[ANALYSIS_METADATA_KEY]
            self.assertEqual(metadata["source"]["item_id"], "original")
            self.assertEqual(metadata["parameters"]["layers"], [0, 2, 4])
            self.assertEqual(metadata["analysis_id"], result.analysis_id)

    def test_the_map_of_clusters_holds_numbers(self):
        # Between cluster 1 and cluster 3 no pixel of cluster 2 may appear.
        from pyathina.image_operations import is_numbered_map, resample_stack, rotate_stack
        from pyathina.spectral_pca import SpectralClusterResult

        labels = np.ones((6, 8), dtype=np.int32)
        labels[1:5, 2:6] = 3
        clusters = SpectralClusterResult(
            labels, np.zeros((6, 8)), np.ones((3, 5)), np.zeros((3, 5)), np.array([32, 0, 16]), {},
        )
        outputs = pca_outputs(fit_spectral_pca(mixture()), 1, source_metadata={}, clusters=clusters)
        numbers, distances = (
            ImageStack.from_xarray(outputs[name], name=name) for name in ("Cluster labels", "Cluster distances")
        )
        self.assertTrue(is_numbered_map(numbers))
        self.assertFalse(is_numbered_map(distances))
        turned = rotate_stack(numbers, 13.0).data
        larger = resample_stack(numbers, (1, 31, 31), method="linear", source_name="clusters").data
        for values in (turned[np.isfinite(turned)], larger):
            self.assertEqual(np.unique(values).tolist(), [1.0, 3.0])

    def test_pca_works_without_sklearn_and_clustering_explains_requirement(self):
        with patch.dict("sys.modules", {"sklearn.cluster": None}):
            result = fit_spectral_pca(mixture())
            self.assertEqual(len(result.components), 5)
            with self.assertRaisesRegex(ValueError, "scikit-learn"):
                cluster_pca(result, 2, 2)


class SpectralPCAWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = SpectralPCAWindow("source", mixture())

    def tearDown(self):
        if self.window._thread is not None:
            self.window.cancel_analysis()
            self.wait_idle()
        self.window.close()
        self.app.processEvents()

    def wait_idle(self):
        deadline = time.monotonic() + 15
        while self.window._thread is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(self.window._thread, "Background worker did not finish")

    def test_maps_are_oriented_like_image_windows(self):
        for plot in (self.window.eigenimage, self.window.cluster_image,
                     self.window.cluster_mask, self.window.distance_image):
            self.assertTrue(plot.getViewBox().yInverted())  # row 0 at the top
            self.assertTrue(plot.getAxis("top").isVisible())
            self.assertFalse(plot.getAxis("bottom").isVisible())

    def test_background_calculation_save_and_settings_invalidation(self):
        emitted = []
        self.window.save_requested.connect(lambda source, outputs: emitted.append((source, outputs)))
        self.window.calculate_pca()
        self.assertFalse(self.window.calculate.isEnabled())
        self.wait_idle()
        self.assertIsNotNone(self.window.result, self.window.status.text())
        self.assertTrue(self.window.save_pca.isEnabled())
        self.window.retained.setValue(2)
        self.window.cluster_count.setValue(2)
        self.window.calculate_clusters()
        self.wait_idle()
        self.assertIsNotNone(self.window.clusters, self.window.status.text())
        self.window.save_results(with_clusters=True)
        self.wait_idle()
        self.assertEqual(emitted[0][0], "source")
        self.assertIn("Cluster labels", emitted[0][1])
        self.window.seed.setValue(1)
        self.assertIsNone(self.window.clusters)
        self.assertFalse(self.window.save_clusters.isEnabled())
        self.window.center.setChecked(True)
        self.assertFalse(self.window.save_pca.isEnabled())
        self.assertFalse(self.window.run_clusters.isEnabled())
        self.window.save_results()
        self.assertEqual(len(emitted), 1)

    def test_missing_i0_and_bad_range_report_errors_without_worker(self):
        self.window.preprocessing.setCurrentIndex(2)
        self.window.calculate_pca()
        self.assertIn("ROI", self.window.status.text())
        self.assertIsNone(self.window._thread)
        self.window.preprocessing.setCurrentIndex(0)
        self.window.first_layer.setValue(4)
        self.window.calculate_pca()
        self.assertIn("two images", self.window.status.text())

    def test_i0_file_interpolates_coordinates_and_rejects_extrapolation(self):
        self.window.preprocessing.setCurrentIndex(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "i0.txt"
            np.savetxt(path, [[280, 100], [300, 200]])
            with patch("pyathina.spectral_pca_window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                self.window._load_i0()
            np.testing.assert_allclose(self.window.i0, [100, 110, 125, 150, 200])
            self.window.calculate_pca()
            self.wait_idle()
            self.assertIsNotNone(self.window.result)
            np.savetxt(path, [[285, 100], [300, 200]])
            with patch("pyathina.spectral_pca_window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                self.window._load_i0()
            self.assertIn("extrapolation", self.window.status.text())

    def test_i0_file_of_one_column_with_decimal_commas(self):
        # 900,25 was read as the energy 900 and the intensity 25.
        z = self.window.source.z_coords
        self.assertEqual(z.size, 5)

        def load(lines):
            self.window.i0 = None
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "i0.txt"
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                with patch(
                    "pyathina.spectral_pca_window.QFileDialog.getOpenFileName", return_value=(str(path), "")
                ):
                    self.window._load_i0()
            return self.window.i0

        np.testing.assert_allclose(
            load(["# I0", "900,25", "100,25", "500,5", "800,125", "650,25"]), [900.25, 100.25, 500.5, 800.125, 650.25]
        )
        # An intensity that changes by less than one: the same number before
        # every comma. As pairs it was refused (the same energy five times).
        np.testing.assert_allclose(load(["0,95", "0,96", "0,94", "0,97", "0,95"]), [0.95, 0.96, 0.94, 0.97, 0.95])
        np.testing.assert_allclose(
            load(["900,25", "900,31", "900,18", "900,02", "900,4"]), [900.25, 900.31, 900.18, 900.02, 900.4]
        )
        # Whole energies that run one way are energies, also in five lines.
        np.testing.assert_allclose(load(["270,90", "280,100", "290,150", "300,200", "310,210"])[[0, -1]], [100, 200])
        # The same energy twice is refused as before.
        self.assertIsNone(load(["270,90", "280,100", "280,150", "300,200", "310,210"]))

    def test_i0_file_with_column_names_as_athina_exports_profiles(self):
        # File > Export > Profile as TXT writes a line of column names
        # without "#"; the I₀ loader stopped at it.
        self.window.preprocessing.setCurrentIndex(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "I0 spectrum.txt"
            path.write_text(
                "# pyathina_text_export: 1\n# data_type: profile\n"
                "Photon energy (eV)\tsignal\n280\t100\n300\t200\n",
                encoding="utf-8",
            )
            with patch("pyathina.spectral_pca_window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                self.window._load_i0()
            self.assertNotIn("Cannot load", self.window.status.text())
            np.testing.assert_allclose(self.window.i0, [100, 110, 125, 150, 200])

    def test_i0_file_with_a_missing_reading_is_refused_also_with_column_names(self):
        self.window.preprocessing.setCurrentIndex(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "I0.txt"
            for missing in ("nan", "inf", "-inf", "0", "N/A"):
                for header in ("", "Energy I0\n"):
                    self.window.i0 = None
                    path.write_text(f"{header}280 100\n285 {missing}\n300 100\n", encoding="utf-8")
                    with patch("pyathina.spectral_pca_window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                        self.window._load_i0()
                    self.assertIsNone(self.window.i0)
                    self.assertIn("I₀ values must be finite and positive", self.window.status.text())

    def test_close_during_task_cancels_and_defers_window_destruction(self):
        closed = []
        self.window.closed.connect(lambda window: closed.append(True))
        self.window._start_task(lambda cancelled: self._slow_task(cancelled),
                                lambda value: self.fail("Cancelled result was delivered"), "Running")
        self.window.close()
        self.assertFalse(closed)
        self.wait_idle()
        self.assertEqual(closed, [True])
        # Avoid dereferencing a deleted QWidget in tearDown.
        self.window = SpectralPCAWindow("source", mixture())

    @staticmethod
    def _slow_task(cancelled):
        while not cancelled():
            time.sleep(.005)
        raise InterruptedError()


if __name__ == "__main__":
    unittest.main()
