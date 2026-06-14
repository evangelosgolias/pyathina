from __future__ import annotations

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pyAthina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    WARP_MODEL_TRANSLATION,
    align_stack_to_reference,
    available_worker_count,
    estimate_shift_correlation,
)


class CorrelationAlignmentTests(unittest.TestCase):
    @staticmethod
    def _reference_image() -> np.ndarray:
        rng = np.random.default_rng(2026)
        return gaussian_filter(rng.normal(size=(96, 112)), sigma=2.0).astype(
            np.float32
        )

    def test_estimates_subpixel_correlation_shift(self) -> None:
        reference = self._reference_image()
        applied_shift = np.array([3.4, -5.7])
        moving = nd_shift(
            reference,
            applied_shift,
            order=3,
            mode="nearest",
        )

        estimated_shift, score = estimate_shift_correlation(reference, moving)

        np.testing.assert_allclose(
            estimated_shift,
            -applied_shift,
            atol=0.25,
        )
        self.assertGreater(score, 0.8)

    def test_aligns_stack_with_correlation_method(self) -> None:
        reference = self._reference_image()
        moving = nd_shift(reference, (4.0, -6.0), order=1, mode="nearest")
        stack = np.stack([reference, moving])

        aligned, shifts, transforms, models = align_stack_to_reference(
            stack,
            method=ALIGNMENT_METHOD_CORRELATION,
            num_workers=2,
        )

        np.testing.assert_allclose(shifts[1], [-4.0, 6.0], atol=0.15)
        np.testing.assert_allclose(transforms[1, :2, 2], [6.0, -4.0], atol=0.15)
        self.assertEqual(models, [WARP_MODEL_TRANSLATION] * 2)
        before = np.mean(np.abs(reference - moving))
        after = np.mean(np.abs(reference - aligned[1]))
        self.assertLess(after, before * 0.25)

    def test_available_worker_count_is_positive(self) -> None:
        self.assertGreaterEqual(available_worker_count(), 1)


if __name__ == "__main__":
    unittest.main()
