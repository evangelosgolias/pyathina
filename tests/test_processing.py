from __future__ import annotations

import unittest

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_FEATURE,
    WARP_MODEL_TRANSLATION,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    apply_warp,
    available_worker_count,
    estimate_feature_transform,
    estimate_shift_correlation,
    suggest_alignment_roi,
    suggest_alignment_rois,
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

    def test_automatic_alignment_roi_finds_stable_feature_region(self) -> None:
        reference = np.zeros((256, 256), dtype=np.float32)
        for x, y, radius in (
            (150, 110, 5),
            (178, 116, 7),
            (162, 146, 6),
            (196, 156, 4),
            (138, 166, 8),
        ):
            cv2.circle(reference, (x, y), radius, 1.0, -1)
        cv2.line(reference, (132, 132), (206, 140), 0.75, 2)
        applied_shift = np.array([4.0, -6.0])
        moving = nd_shift(reference, applied_shift, order=1, mode="nearest")
        stack = np.stack([reference, moving])

        roi, details = suggest_alignment_roi(
            stack,
            reference_index=0,
            roi_size=80,
            sample_count=2,
        )

        self.assertEqual(details["method"], "auto_feature_roi_v1")
        self.assertGreater(details["score"], 0.0)
        self.assertLessEqual(roi[0], 178)
        self.assertGreaterEqual(roi[0] + roi[2], 150)
        self.assertLessEqual(roi[1], 146)
        self.assertGreaterEqual(roi[1] + roi[3], 110)

        aligned, shifts, _transforms, _models = align_stack_to_reference(
            stack,
            roi=roi,
            method=ALIGNMENT_METHOD_CORRELATION,
        )

        np.testing.assert_allclose(shifts[1], -applied_shift, atol=0.5)
        self.assertLess(
            np.mean(np.abs(reference - aligned[1])),
            np.mean(np.abs(reference - moving)) * 0.25,
        )

    def test_automatic_alignment_rois_return_multiple_regions(self) -> None:
        reference = np.zeros((256, 256), dtype=np.float32)
        for x, y in ((58, 66), (170, 72), (80, 184), (188, 178)):
            cv2.circle(reference, (x, y), 7, 1.0, -1)
            cv2.line(reference, (x - 18, y + 10), (x + 18, y + 14), 0.7, 2)
        moving = nd_shift(reference, (3.0, -4.0), order=1, mode="nearest")

        rois, details = suggest_alignment_rois(
            np.stack([reference, moving]),
            roi_size=64,
            roi_count=3,
            sample_count=2,
        )

        self.assertGreaterEqual(len(rois), 3)
        self.assertEqual(details["strategy"], "multi_roi_translation")
        self.assertEqual(details["roi_count"], len(rois))
        self.assertEqual(len(details["rois_pixel"]), len(rois))

    def test_multi_roi_alignment_rejects_inconsistent_roi(self) -> None:
        reference = np.zeros((192, 192), dtype=np.float32)
        for x, y in ((48, 54), (142, 56), (96, 136)):
            cv2.circle(reference, (x, y), 7, 1.0, -1)
            cv2.line(reference, (x - 18, y + 11), (x + 18, y + 14), 0.75, 2)
        applied_shift = np.array([4.0, -6.0])
        moving = nd_shift(reference, applied_shift, order=1, mode="nearest")
        bad_roi = (62, 102, 72, 72)
        moving[
            bad_roi[1] : bad_roi[1] + bad_roi[3],
            bad_roi[0] : bad_roi[0] + bad_roi[2],
        ] = 0.0
        cv2.circle(moving, (116, 154), 7, 1.0, -1)
        cv2.line(moving, (98, 165), (134, 168), 0.75, 2)
        rois = [(14, 20, 72, 72), (108, 22, 72, 72), bad_roi]

        aligned, shifts, transforms, models = align_stack_multi_roi_translation(
            np.stack([reference, moving]),
            rois,
            method=ALIGNMENT_METHOD_CORRELATION,
        )

        np.testing.assert_allclose(shifts[1], -applied_shift, atol=0.5)
        np.testing.assert_allclose(
            transforms[1, :2, 2],
            [-applied_shift[1], -applied_shift[0]],
            atol=0.5,
        )
        self.assertIn("multi_roi_correlation", models[1])
        self.assertLess(
            np.mean(np.abs(reference - aligned[1])),
            np.mean(np.abs(reference - moving)) * 0.5,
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
