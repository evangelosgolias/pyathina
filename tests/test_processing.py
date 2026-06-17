from __future__ import annotations

import unittest

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pyAthina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_FEATURE,
    WARP_MODEL_TRANSLATION,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    align_stack_to_reference,
    apply_warp,
    available_worker_count,
    estimate_feature_transform,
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

    def test_estimates_feature_registration_transform(self) -> None:
        reference = np.zeros((160, 160), dtype=np.float32)
        for x, y, radius in (
            (30, 30, 5),
            (80, 35, 7),
            (130, 45, 4),
            (45, 100, 9),
            (110, 115, 6),
            (70, 140, 5),
            (135, 130, 8),
            (25, 130, 4),
        ):
            cv2.circle(reference, (x, y), radius, 1.0, -1)
        cv2.line(reference, (15, 80), (145, 88), 0.7, 2)
        source_transform = np.array(
            [[1.0, 0.0, -7.0], [0.0, 1.0, 5.0]],
            dtype=np.float32,
        )
        moving = cv2.warpAffine(
            reference,
            source_transform,
            (160, 160),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        transform, model, score = estimate_feature_transform(
            reference,
            moving,
            allow_rotation=False,
            allow_scale=False,
        )
        aligned = apply_warp(moving, transform)

        self.assertEqual(model, WARP_MODEL_TRANSLATION)
        self.assertGreater(score, 0.8)
        np.testing.assert_allclose(transform[:2, 2], [-7.0, 5.0], atol=0.5)
        self.assertLess(
            np.mean(np.abs(reference - aligned)),
            np.mean(np.abs(reference - moving)) * 0.1,
        )

    def test_aligns_stack_with_feature_registration_method(self) -> None:
        reference = np.zeros((160, 160), dtype=np.float32)
        for x, y, radius in (
            (30, 30, 5),
            (80, 35, 7),
            (130, 45, 4),
            (45, 100, 9),
            (110, 115, 6),
            (70, 140, 5),
            (135, 130, 8),
            (25, 130, 4),
        ):
            cv2.circle(reference, (x, y), radius, 1.0, -1)
        cv2.line(reference, (15, 80), (145, 88), 0.7, 2)
        moving = cv2.warpAffine(
            reference,
            np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -6.0]], dtype=np.float32),
            (160, 160),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        aligned, shifts, transforms, models = align_stack_to_reference(
            np.stack([reference, moving]),
            method=ALIGNMENT_METHOD_FEATURE,
            allow_rotation=False,
            allow_scale=False,
        )

        np.testing.assert_allclose(shifts[1], [-6.0, 4.0], atol=0.5)
        np.testing.assert_allclose(transforms[1, :2, 2], [4.0, -6.0], atol=0.5)
        self.assertEqual(models, [WARP_MODEL_TRANSLATION] * 2)
        self.assertLess(
            np.mean(np.abs(reference - aligned[1])),
            np.mean(np.abs(reference - moving)) * 0.1,
        )

    def test_cumulative_alignment_composes_neighbor_transforms(self) -> None:
        reference = self._reference_image()
        stack = np.stack(
            [
                nd_shift(
                    reference,
                    (index * 2.0, index * -3.0),
                    order=1,
                    mode="nearest",
                )
                for index in range(4)
            ]
        )

        aligned, shifts, transforms, models = align_stack_to_reference(
            stack,
            method=ALIGNMENT_METHOD_CORRELATION,
            reference_mode=ALIGNMENT_REFERENCE_CUMULATIVE,
        )

        np.testing.assert_allclose(shifts[3], [-6.0, 9.0], atol=0.5)
        np.testing.assert_allclose(transforms[3, :2, 2], [9.0, -6.0], atol=0.5)
        self.assertTrue(models[3].endswith("cumulative"))
        before = np.mean(np.abs(reference - stack[3]))
        after = np.mean(np.abs(reference - aligned[3]))
        self.assertLess(after, before * 0.4)

    def test_available_worker_count_is_positive(self) -> None:
        self.assertGreaterEqual(available_worker_count(), 1)


if __name__ == "__main__":
    unittest.main()
