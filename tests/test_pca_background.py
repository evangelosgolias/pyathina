from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import pyathina.pca_background as pca_background
from pyathina.models import ImageStack
from pyathina.pca_background import (
    RobustPCABackgroundModel,
    _gram_singular_value_threshold,
    _spectral_norm,
    robust_pca_decompose,
)


def _exact_threshold(matrix: np.ndarray, threshold: float) -> np.ndarray:
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return (u * np.maximum(s - threshold, 0.0)) @ vt


class RobustPCATests(unittest.TestCase):
    def test_the_sparse_fraction_is_that_of_the_values(self) -> None:
        # The limit grew with the image: of a large one it was 0 %.
        rng = np.random.default_rng(1)
        for pixels in (32 * 32, 128 * 128):
            background = np.outer(1.0 + 0.01 * np.arange(12), 1000.0 + 50.0 * np.sin(np.arange(pixels) / 99.0))
            foreground = 3.0 * (rng.random(background.shape) < 0.05)
            _low, _sparse, info = robust_pca_decompose(background + foreground, tolerance=1e-5)
            self.assertAlmostEqual(info["sparse_fraction"], np.mean(foreground > 0.0), delta=0.001)

    def test_recovers_the_published_benchmark(self) -> None:
        """Lin, Chen & Ma (arXiv:1009.5055), Sec. 5 set-up: a random rank-r
        matrix plus 5% gross errors uniform in [-500, 500], lambda = 1/sqrt(m).
        Inexact ALM recovers the rank and the error support exactly, with a
        relative error of ~1e-7 in about 20-25 iterations."""
        rng = np.random.default_rng(0)
        m, r = 200, 10
        low_rank = rng.normal(size=(m, r)) @ rng.normal(size=(m, r)).T
        errors = np.zeros(m * m)
        support = rng.choice(m * m, m * m // 20, replace=False)
        errors[support] = rng.uniform(-500, 500, support.size)
        errors = errors.reshape(m, m)
        recovered, sparse, info = robust_pca_decompose(
            low_rank + errors, tolerance=1e-7, max_iterations=500
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["rank"], r)
        self.assertLess(
            np.linalg.norm(recovered - low_rank) / np.linalg.norm(low_rank), 1e-5
        )
        np.testing.assert_array_equal(sparse != 0, errors != 0)
        self.assertLessEqual(info["iterations"], 40)

    def test_gram_threshold_matches_the_full_svd(self) -> None:
        rng = np.random.default_rng(1)
        for shape in ((12, 4000), (3000, 40)):
            matrix = rng.normal(size=(shape[0], 3)) @ rng.normal(size=(3, shape[1]))
            matrix += 0.01 * rng.normal(size=shape)
            threshold = 2.0  # above the noise singular values (~0.6)
            result, rank = _gram_singular_value_threshold(
                matrix, threshold, min(shape)
            )
            expected = _exact_threshold(matrix, threshold)
            self.assertEqual(rank, 3)
            np.testing.assert_allclose(result, expected, atol=1e-9 * np.abs(expected).max())
            self.assertAlmostEqual(
                _spectral_norm(matrix), np.linalg.norm(matrix, 2), places=8
            )

    def test_stack_decomposition_is_unchanged_by_the_fast_path(self) -> None:
        rng = np.random.default_rng(2)
        layers, pixels = 15, 3000
        background = np.outer(1 + 0.02 * np.arange(layers), 1000 + rng.random(pixels))
        data = background + rng.normal(0, 2, (layers, pixels))
        data[:, 100:130] += 300
        fast_low, fast_sparse, fast = robust_pca_decompose(data)
        with patch.object(pca_background, "GRAM_ASPECT_RATIO", 10**9):
            slow_low, slow_sparse, slow = robust_pca_decompose(data)
        self.assertEqual(fast["iterations"], slow["iterations"])
        self.assertEqual(fast["rank"], slow["rank"])
        scale = np.abs(data).max()
        np.testing.assert_allclose(fast_low, slow_low, atol=1e-7 * scale)
        np.testing.assert_allclose(fast_sparse, slow_sparse, atol=1e-7 * scale)

    def _cost(self, low_rank, sparse, info) -> float:
        return np.linalg.norm(low_rank, "nuc") + info["lambda"] * np.abs(sparse).sum()

    def test_a_signal_that_moves_is_foreground(self) -> None:
        # One new pixel bright in each layer: the least cost is that of an
        # empty background. The sum of the two agreed after one step, with 30
        # to 48 % of each pixel in the background.
        for layers, pixels, fall in ((8, 8, 0.0), (8, 8, 0.01), (9, 64, 0.0), (16, 64, 0.0), (64, 9, 0.0)):
            for cap in (0, 2):
                with self.subTest(layers=layers, pixels=pixels, fall=fall, cap=cap):
                    data = np.eye(layers, pixels) * np.linspace(1.0, 1.0 - fall, layers)[:, None]
                    low_rank, sparse, info = robust_pca_decompose(data, rank_cap=cap)
                    np.testing.assert_allclose(sparse, data, atol=1e-9)
                    np.testing.assert_allclose(low_rank, 0.0, atol=1e-9)
                    self.assertTrue(info["converged"])
                    self.assertEqual(info["rank"], 0)

    def test_a_noisy_stack_reaches_the_least_cost(self) -> None:
        # It stopped with a background of rank 7 (of 3 at the least cost).
        rng = np.random.default_rng(5)
        y, x = np.mgrid[0:40, 0:50]
        light = np.array([(1.0 + 0.05 * k) * (2000.0 + 30.0 * x + 10.0 * y) for k in range(12)])
        data = rng.poisson(light).astype(float).reshape(12, -1)
        data[4, 300:340] += 800.0
        low_rank, sparse, info = robust_pca_decompose(data)
        self.assertTrue(info["converged"])
        with patch.object(pca_background, "BALANCE_TOLERANCE", 1e-3):
            best_low, best_sparse, best = robust_pca_decompose(data, tolerance=1e-8, max_iterations=5000)
        self.assertTrue(best["converged"])
        self.assertEqual(info["rank"], best["rank"])
        self.assertLess(self._cost(low_rank, sparse, info) / self._cost(best_low, best_sparse, best) - 1.0, 5e-6)
        self.assertLess(np.linalg.norm(low_rank + sparse - data), 1e-6 * np.linalg.norm(data))

    def test_the_unit_of_the_data_makes_no_difference(self) -> None:
        data = np.ones((8, 64))
        data[np.arange(8), 5 * np.arange(8)] += 5.0
        expected = robust_pca_decompose(data)
        for factor in (1e-180, 1e-30, 1e-12, 1e153):
            with self.subTest(factor=factor):
                low_rank, sparse, info = robust_pca_decompose(data * factor)
                np.testing.assert_allclose(low_rank / factor, expected[0], rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(sparse / factor, expected[1], rtol=1e-9, atol=1e-9)
                self.assertEqual(info["iterations"], expected[2]["iterations"])

    def test_empty_pixels_are_not_measured_values(self) -> None:
        # They held the median of all: a wide empty border put half of a flat
        # layer into the foreground.
        measured = np.full((8, 8, 16), 10.0)
        measured[-1] = 20.0
        for empty in (np.nan, np.inf):
            bordered = np.concatenate((measured, np.full((8, 8, 16), empty)), axis=2)
            bordered[2, 3, 4] = empty
            bordered[5] = empty
            model = RobustPCABackgroundModel(ImageStack(bordered, name="border"))
            background, foreground = model.reconstruct()
            finite = np.isfinite(bordered)
            np.testing.assert_allclose(background[finite], bordered[finite], rtol=1e-5)
            np.testing.assert_allclose(foreground[finite], 0.0, atol=1e-4)
            self.assertTrue(np.isnan(background[~finite]).all() and np.isnan(foreground[~finite]).all())
            self.assertEqual(model.last_diagnostics["rank"], 1)
            self.assertEqual(model.last_diagnostics["matrix_shape"], [7, 128])
        # A hole in one layer comes back as the others have it.
        matrix = np.outer(1.0 + 0.1 * np.arange(9), 100.0 + np.arange(60))
        holed = matrix.copy()
        holed[4, 10:20] = np.nan
        low_rank, sparse, info = robust_pca_decompose(holed)
        np.testing.assert_allclose(low_rank, matrix, rtol=1e-4)
        self.assertEqual(info["sparse_fraction"], 0.0)

    def test_no_values_at_all(self) -> None:
        for shape in ((4, 8, 7), (1, 8, 7)):
            with self.assertRaisesRegex(ValueError, "every pixel is empty"):
                RobustPCABackgroundModel(ImageStack(np.full(shape, np.nan), name="empty")).reconstruct(patch_size=4)
        one = np.full((4, 8, 7), np.nan)
        one[1] = 3.0
        with self.assertRaisesRegex(ValueError, "at least two layers"):
            RobustPCABackgroundModel(ImageStack(one, name="one")).reconstruct()

    def test_the_sparse_fraction_is_that_of_the_result(self) -> None:
        # It was counted before the smoothing, and a pixel of a single image
        # as often as patches cover it.
        y, x = np.indices((12, 16))
        ripples = np.tile(10.0 + np.cos(2 * np.pi * x / 4.0) + np.cos(2 * np.pi * y / 3.0), (8, 1, 1))
        model = RobustPCABackgroundModel(ImageStack(ripples, name="ripples"))
        model.reconstruct()
        self.assertEqual(model.last_diagnostics["sparse_fraction"], 0.0)
        _background, foreground = model.reconstruct(smoothing_sigma=1.0)
        self.assertAlmostEqual(
            model.last_diagnostics["sparse_fraction"], np.mean(np.abs(foreground) > 1e-5), delta=0.01
        )
        for place in ((0, 0), (7, 7), (14, 15)):
            image = np.ones((1, 16, 16))
            image[0][place] += 20.0
            model = RobustPCABackgroundModel(ImageStack(image, name="spot"))
            for stride in (4, 3, 1):
                model.reconstruct(patch_size=4, patch_stride=stride)
                self.assertAlmostEqual(model.last_diagnostics["sparse_fraction"] * 256, 1.0)

    def test_the_record_has_what_ran(self) -> None:
        data = np.ones((16, 8, 8))
        data[1, 2, 0] = 9.0
        square = np.ones((1, 30, 30))
        square[0, 4, 4] = 9.0
        for stack, options, ran in (
            (data, {"solver": "full"}, "full_from_gram_matrix"),
            (data, {"solver": "truncated"}, "full_from_gram_matrix"),
            (data, {"solver": "truncated", "rank_cap": 2}, "truncated"),
            (data[:8], {"solver": "randomized", "rank_cap": 2}, "full_from_gram_matrix"),
            (square, {"solver": "truncated", "patch_size": 5, "patch_stride": 5}, "full"),
        ):
            with (
                self.subTest(options=options),
                patch.object(pca_background, "svds", wraps=pca_background.svds) as truncated,
                patch.object(
                    pca_background, "_gram_singular_value_threshold", wraps=_gram_singular_value_threshold
                ) as gram,
            ):
                model = RobustPCABackgroundModel(ImageStack(stack, name="solver"))
                model.reconstruct(**options)
                self.assertEqual(model.last_diagnostics["solver"], ran)
                self.assertEqual(truncated.called, ran == "truncated")
                self.assertEqual(gram.called, ran == "full_from_gram_matrix")
        # A patch larger than the image is cut to it.
        model = RobustPCABackgroundModel(ImageStack(np.ones((1, 8, 24)), name="low"))
        model.reconstruct(patch_size=16, patch_stride=12)
        self.assertEqual(model.last_diagnostics["matrix_shape"], [3, 64])
        self.assertEqual(model.last_diagnostics["patch_size_px"], 8)
        self.assertEqual(model.last_diagnostics["patch_stride_px"], 8)


if __name__ == "__main__":
    unittest.main()
