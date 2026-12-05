from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pyathina import processing
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_METHOD_PHASE,
    WARP_MODEL_TRANSLATION,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    apply_warp,
    available_worker_count,
    estimate_feature_transform,
    estimate_shift_correlation,
    estimate_shift_phase_correlation,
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
        np.testing.assert_allclose(transforms[1, :2, 2], [-6.0, 4.0], atol=0.15)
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

        # Moved by (dy, dx) = (-6, 4): shifted back by (6, -4), as every
        # method reports it.
        np.testing.assert_allclose(shifts[1], [6.0, -4.0], atol=0.5)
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
            [applied_shift[1], applied_shift[0]],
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
        np.testing.assert_allclose(transforms[3, :2, 2], [-9.0, 6.0], atol=0.5)
        self.assertTrue(models[3].endswith("cumulative"))
        before = np.mean(np.abs(reference - stack[3]))
        after = np.mean(np.abs(reference - aligned[3]))
        self.assertLess(after, before * 0.4)

    def test_available_worker_count_is_positive(self) -> None:
        self.assertGreaterEqual(available_worker_count(), 1)


if __name__ == "__main__":
    unittest.main()


class PhaseCorrelationTests(unittest.TestCase):
    """Phase correlation measures a drift whatever the edges of the region,
    a still illumination or an inverted contrast. scikit-image's, used
    before, compared the region as if its opposite edges met; those edges do
    not move with the sample, so it often found no drift at all."""

    @staticmethod
    def _sample(size: int, margin: int, seed: int = 7) -> np.ndarray:
        """Smooth spots on a background, larger than the region by margin
        on each side, so a drift brings new content in at the edges, as in
        a microscope."""
        rng = np.random.default_rng(seed)
        side = size + 2 * margin
        image = np.zeros((side, side))
        for _ in range(60):
            y, x = rng.integers(4, side - 4, size=2)
            image[y - 2 : y + 3, x - 2 : x + 3] += rng.uniform(0.5, 1.5)
        texture = gaussian_filter(rng.normal(size=image.shape), 3)
        return gaussian_filter(image, 1.5) + 0.3 * texture + 2.0

    def _drifted(self, drift, size: int = 128, margin: int = 16, seed: int = 7):
        sample = self._sample(size, margin, seed)
        moved = nd_shift(sample, drift, order=3, mode="nearest")
        region = (slice(margin, margin + size), slice(margin, margin + size))
        return sample[region], moved[region]

    def test_a_drift_is_measured_whatever_the_edges_of_the_region(self) -> None:
        for drift in ((2.3, -1.7), (-4.6, 3.2), (0.4, 5.5)):
            with self.subTest(drift=drift):
                reference, moving = self._drifted(drift)
                shift, error, _phase = estimate_shift_phase_correlation(
                    reference.astype(np.float32), moving.astype(np.float32)
                )
                np.testing.assert_allclose(shift, -np.array(drift), atol=0.15)
                # The error says how well the regions match: an unrelated
                # region matches worse.
                unrelated = self._drifted(drift, seed=8)[1]
                self.assertLess(
                    error, estimate_shift_phase_correlation(reference, unrelated)[1]
                )

    def test_a_still_illumination_does_not_pull_the_match_to_no_shift(self) -> None:
        size, margin, drift = 128, 16, np.array([3.4, -2.6])
        sample = self._sample(size, margin)
        moved = nd_shift(sample, drift, order=3, mode="nearest")
        yy, xx = np.mgrid[0 : size + 2 * margin, 0 : size + 2 * margin] / (size + 2 * margin)
        vignette = np.exp(-((yy - 0.45) ** 2 + (xx - 0.55) ** 2) / 0.18) * (0.7 + 0.6 * xx)
        region = (slice(margin, margin + size), slice(margin, margin + size))
        shift, _error, _phase = estimate_shift_phase_correlation(
            (sample * vignette)[region], (moved * vignette)[region]
        )
        np.testing.assert_allclose(shift, -drift, atol=0.2)

    def test_a_layer_with_inverted_contrast_is_found(self) -> None:
        reference, moving = self._drifted((-1.5, 2.5))
        shift, _error, _phase = estimate_shift_phase_correlation(
            reference, 2.0 * moving.mean() - moving
        )
        np.testing.assert_allclose(shift, [1.5, -2.5], atol=0.15)

    def test_a_whole_pixel_shift_that_wraps_around_is_measured(self) -> None:
        image = gaussian_filter(np.random.default_rng(3).normal(size=(96, 96)), 2, mode="wrap")
        shift, error, _phase = estimate_shift_phase_correlation(
            image, np.roll(image, (3, -5), axis=(0, 1)), upsample_factor=20
        )
        np.testing.assert_allclose(shift, [-3.0, 5.0], atol=0.05)
        self.assertLess(error, 0.05)

    def test_a_flat_region_has_no_drift_to_measure(self) -> None:
        flat = np.full((32, 32), 5.0, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "intensity variation"):
            estimate_shift_phase_correlation(flat, flat)

    def test_phase_drift_correction_removes_the_drift_of_a_stack(self) -> None:
        sample = self._sample(128, 16)
        moved = np.array([(0.0, 0.0), (2.0, -3.0), (-3.5, 4.0), (5.0, 1.5)])
        region = (slice(16, 144), slice(16, 144))
        stack = np.stack(
            [nd_shift(sample, step, order=3, mode="nearest")[region] for step in moved]
        ).astype(np.float32)
        for workers in (1, 2):
            with self.subTest(workers=workers):
                _aligned, shifts, _transforms, models = align_stack_to_reference(
                    stack, method=ALIGNMENT_METHOD_PHASE, num_workers=workers
                )
                self.assertFalse(any("fallback" in model for model in models), models)
                np.testing.assert_allclose(shifts, -moved, atol=0.2)


class DriftMatricesTests(unittest.TestCase):
    """What a drift correction reports for each layer: the shift its content
    was moved by (as apply_shift takes it) and the matrix that corrects it
    again with apply_warp, as Apply saved drift correction does."""

    INNER = (slice(12, -12), slice(12, -12))

    @staticmethod
    def _stack() -> tuple[np.ndarray, np.ndarray]:
        reference = np.zeros((128, 136), dtype=np.float32)
        for x, y, radius in (
            (24, 26, 5), (70, 30, 7), (110, 40, 4), (36, 90, 8),
            (96, 100, 6), (60, 112, 5), (118, 92, 7),
        ):
            cv2.circle(reference, (x, y), radius, 1.0, -1)
        cv2.line(reference, (12, 66), (124, 74), 0.7, 2)
        reference = gaussian_filter(reference, 1.0)
        moved = np.array([(0.0, 0.0), (3.0, -4.0), (-2.0, 5.0), (5.0, 2.0)])
        stack = np.stack(
            [nd_shift(reference, step, order=1, mode="nearest") for step in moved]
        ).astype(np.float32)
        return stack, moved

    def test_every_method_reports_shifts_and_matrices_alike(self) -> None:
        stack, moved = self._stack()
        for method in (
            ALIGNMENT_METHOD_CORRELATION,
            ALIGNMENT_METHOD_PHASE,
            ALIGNMENT_METHOD_ECC,
            ALIGNMENT_METHOD_FEATURE,
        ):
            for reference_mode in (
                ALIGNMENT_REFERENCE_GLOBAL,
                ALIGNMENT_REFERENCE_CUMULATIVE,
            ):
                for workers in (1, 2):
                    with self.subTest(
                        method=method, reference_mode=reference_mode, workers=workers
                    ):
                        aligned, shifts, transforms, models = align_stack_to_reference(
                            stack,
                            method=method,
                            num_workers=workers,
                            reference_mode=reference_mode,
                        )
                        self.assertFalse(any("fallback" in m for m in models), models)
                        # Corrected by the opposite of what moved the content.
                        np.testing.assert_allclose(shifts, -moved, atol=0.6)
                        for index in range(1, len(stack)):
                            again = apply_warp(stack[index], transforms[index])
                            self.assertLess(
                                np.abs(again - aligned[index])[self.INNER].mean(),
                                0.005,
                            )
                            self.assertLess(
                                np.abs(aligned[index] - stack[0])[self.INNER].mean(),
                                0.25 * np.abs(stack[index] - stack[0])[self.INNER].mean(),
                            )

    def test_a_layer_registration_measures_by_phase_correlation_fits_in(self) -> None:
        """Frame to frame: Registration measures a layer it could not
        register by phase correlation, and the layers after it, whose
        corrections build on it, are still corrected."""
        stack, moved = self._stack()
        register = processing.estimate_ecc_transform
        calls = []

        def second_fails(*args, **kwargs):
            calls.append(None)
            if len(calls) == 2:
                raise RuntimeError("ECC did not converge")
            return register(*args, **kwargs)

        with patch(
            "pyathina.processing.estimate_ecc_transform", side_effect=second_fails
        ):
            aligned, shifts, transforms, models = align_stack_to_reference(
                stack,
                method=ALIGNMENT_METHOD_ECC,
                num_workers=1,
                reference_mode=ALIGNMENT_REFERENCE_CUMULATIVE,
            )
        self.assertIn("fallback", models[2])
        np.testing.assert_allclose(shifts, -moved, atol=0.6)
        for index in range(1, len(stack)):
            self.assertLess(
                np.abs(apply_warp(stack[index], transforms[index]) - aligned[index])[self.INNER].mean(),
                0.005,
            )
            self.assertLess(
                np.abs(aligned[index] - stack[0])[self.INNER].mean(),
                0.25 * np.abs(stack[index] - stack[0])[self.INNER].mean(),
            )
