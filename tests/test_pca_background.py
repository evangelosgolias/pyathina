from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import pyathina.pca_background as pca_background
from pyathina.pca_background import (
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


if __name__ == "__main__":
    unittest.main()
