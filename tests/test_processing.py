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
    WARP_MODEL_EUCLIDEAN,
    WARP_MODEL_TRANSLATION,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    apply_shift,
    apply_warp,
    available_worker_count,
    drift_measured,
    estimate_ecc_transform,
    estimate_feature_transform,
    estimate_shift_correlation,
    estimate_shift_phase_correlation,
    line_profile_from_image,
    MAX_LINE_SAMPLES,
    line_slice_from_stack,
    suggest_alignment_roi,
    suggest_alignment_rois,
    translation_transform_from_shift,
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

    @staticmethod
    def _window_of_moved_image(dx: float, dy: float) -> np.ndarray:
        """A 64 x 64 window of a larger image moved by (dx, dy), as drift
        looks in a measurement: content leaves at one edge and new content
        comes in at the other."""
        rng = np.random.default_rng(7)
        big = gaussian_filter(rng.normal(size=(128, 128)), sigma=2.0)
        ky = np.fft.fftfreq(128)[:, None]
        kx = np.fft.fftfreq(128)[None, :]
        moved = np.real(
            np.fft.ifft2(np.fft.fft2(big) * np.exp(-2j * np.pi * (ky * dy + kx * dx)))
        )
        return moved[32:96, 32:96]

    def test_correlation_does_not_shrink_a_drift(self) -> None:
        # Both regions used to be weighted by the same window, which pulled
        # the match towards no shift: 3.87 px for a drift of 4 px, 0.6 px
        # short for 12.4 px.
        reference = self._window_of_moved_image(0.0, 0.0)
        for dx, dy in [(4.0, 3.0), (-3.0, 2.0), (1.5, -0.7), (3.6, 2.4), (10.0, -7.0), (-12.4, 0.6)]:
            with self.subTest(dx=dx, dy=dy):
                (shift_y, shift_x), score = estimate_shift_correlation(
                    reference, self._window_of_moved_image(dx, dy)
                )
                # The shift that registers the moved layer is the drift back.
                self.assertAlmostEqual(shift_x, -dx, delta=0.05)
                self.assertAlmostEqual(shift_y, -dy, delta=0.05)
                self.assertGreater(score, 0.9)

    def test_correlation_ignores_shifts_with_little_overlap(self) -> None:
        reference = self._window_of_moved_image(0.0, 0.0)
        (shift_y, shift_x), _score = estimate_shift_correlation(
            reference, self._window_of_moved_image(5.0, -2.0)
        )
        # Not some lag where a corner of a few pixels happens to match.
        self.assertAlmostEqual(shift_x, -5.0, delta=0.05)
        self.assertAlmostEqual(shift_y, 2.0, delta=0.05)
        with self.assertRaises(ValueError):
            estimate_shift_correlation(np.ones((32, 32)), self._window_of_moved_image(0, 0)[:32, :32])

    @staticmethod
    def _window_of_moved_domains(dx: float, dy: float) -> np.ndarray:
        """A 64 x 64 window of a larger image of magnetic domains (flat areas
        with sharp walls) moved by (dx, dy)."""
        rng = np.random.default_rng(5)
        big = np.tanh(20.0 * gaussian_filter(rng.normal(size=(128, 128)), sigma=6.0))
        ky = np.fft.fftfreq(128)[:, None]
        kx = np.fft.fftfreq(128)[None, :]
        moved = np.real(
            np.fft.ifft2(np.fft.fft2(big) * np.exp(-2j * np.pi * (ky * dy + kx * dx)))
        )
        return moved[32:96, 32:96].copy()

    def test_correlation_leaves_out_pixels_without_a_value(self) -> None:
        # NaN pixels used to be compared as the median of the region. The
        # corners a rotation leaves empty, or a dead area, stay in place on
        # every layer, so they pulled the match towards no shift: 0.26 to
        # 0.92 px off on these domains.
        yy, xx = np.mgrid[:64, :64]
        corners = np.abs(xx - 31.5) + np.abs(yy - 31.5) > 40.0
        stripe = np.zeros((64, 64), dtype=bool)
        stripe[:, :12] = True
        drifts = [(3.3, -2.6), (-4.4, 1.7), (2.2, 4.9), (-5.1, -3.8)]
        for name, empty in (("rotation's corners", corners), ("dead stripe", stripe)):
            reference = self._window_of_moved_domains(0.0, 0.0)
            reference[empty] = np.nan
            prepared = processing.prepare_correlation_reference(reference)
            for dx, dy in drifts:
                with self.subTest(empty=name, dx=dx, dy=dy):
                    moving = self._window_of_moved_domains(dx, dy)
                    moving[empty] = np.nan
                    (shift_y, shift_x), score = estimate_shift_correlation(
                        reference, moving, prepared=prepared
                    )
                    self.assertAlmostEqual(shift_x, -dx, delta=0.15)
                    self.assertAlmostEqual(shift_y, -dy, delta=0.15)
                    self.assertGreater(score, 0.9)
                    # The same without the prepared reference.
                    self.assertEqual(
                        estimate_shift_correlation(reference, moving),
                        ((shift_y, shift_x), score),
                    )
        # Pixels without a value in the moving layer only.
        moving = self._window_of_moved_domains(-3.5, 2.5)
        moving[20:40, 10:30] = np.nan
        (shift_y, shift_x), _score = estimate_shift_correlation(
            self._window_of_moved_domains(0.0, 0.0), moving
        )
        self.assertAlmostEqual(shift_x, 3.5, delta=0.1)
        self.assertAlmostEqual(shift_y, -2.5, delta=0.1)
        with self.assertRaises(ValueError):
            estimate_shift_correlation(np.full((16, 16), np.nan), np.ones((16, 16)))

    def test_the_unit_of_the_values_does_not_matter(self) -> None:
        # A drain current in A is all below 1e-6, and counted as blank.
        reference = self._window_of_moved_image(0.0, 0.0).astype(np.float64)
        moving = self._window_of_moved_image(3.0, -2.0).astype(np.float64)
        for factor in (1.0, 1e-12, 1e12):
            for level in (0.0, 50.0):
                with self.subTest(factor=factor, level=level):
                    shift, _score = estimate_shift_correlation(
                        ((reference + level) * factor).astype(np.float32),
                        ((moving + level) * factor).astype(np.float32),
                    )
                    np.testing.assert_allclose(shift, (2.0, -3.0), atol=0.1)
        # One value up to the rounding of float32 has no contrast.
        value = np.float32(0.1)
        blank = np.where(reference > np.median(reference), value, np.nextafter(value, np.float32(1)))
        for first, second in ((reference, blank), (blank, reference)):
            with self.assertRaisesRegex(ValueError, "intensity variation"):
                estimate_shift_correlation(first, second)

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


class AutomaticRegionTests(unittest.TestCase):
    """Auto drift on images with a round field of view, as PEEM images have:
    its edge, which stands still, is their strongest feature, and all the
    regions sat on it, so the drift of the sample under it was missed."""

    DRIFT = np.array([(0.0, 0.0), (3.0, -2.5), (6.0, -5.0)])
    SIDE, MARGIN = 240, 20

    @classmethod
    def _disc(cls, radius: float, side: int) -> np.ndarray:
        y, x = np.mgrid[:side, :side] - (side - 1) / 2
        return gaussian_filter((x * x + y * y <= radius**2).astype(float), 1.5)

    @classmethod
    def _stack(cls, sample: np.ndarray, field=1.0) -> np.ndarray:
        """The sample drifting under a still field of view: 100 counts where
        it is dark, up to 2000 more where it is not, with their noise."""
        inner = (slice(cls.MARGIN, -cls.MARGIN),) * 2
        rng = np.random.default_rng(5)
        return np.stack([
            rng.poisson(100 + 2000 * field * np.clip(nd_shift(sample, step, order=1)[inner], 0, None))
            for step in cls.DRIFT
        ]).astype(np.float32)

    @classmethod
    def _texture(cls, contrast: float = 0.15) -> np.ndarray:
        texture = gaussian_filter(np.random.default_rng(3).normal(size=(cls.SIDE + 2 * cls.MARGIN,) * 2), 3)
        return 1.0 + contrast * texture / texture.std()

    def _drift(self, stack: np.ndarray, rois) -> np.ndarray:
        return align_stack_multi_roi_translation(stack, rois, 0)[1]

    def test_a_round_field_of_view(self) -> None:
        field = self._disc(108, self.SIDE)
        y, x = np.mgrid[: self.SIDE, : self.SIDE] - (self.SIDE - 1) / 2
        turned = self._stack(self._texture(), self._disc(90, self.SIDE))
        turned[:, np.abs(x) + np.abs(y) > 0.75 * self.SIDE] = np.nan  # the empty corners of a turned image
        dark_spot = 1.0 - 0.9 * self._disc(25, self.SIDE + 2 * self.MARGIN)
        for name, stack in (
            ("field", self._stack(self._texture(), field)),
            ("weak contrast", self._stack(self._texture(0.05), field)),
            ("dark object in the middle", self._stack(self._texture() * dark_spot, field)),
            ("turned", turned),
        ):
            with self.subTest(name):
                rois, details = suggest_alignment_rois(stack)
                np.testing.assert_allclose(self._drift(stack, rois), -self.DRIFT, atol=0.25)
                self.assertEqual(details["rois_pixel"], [list(roi) for roi in rois])
                self.assertEqual(len(details["selected_rois"]), details["roi_count"])
        # One region (Auto ROI count 1): inside the field as well.
        [roi], _details = suggest_alignment_rois(stack, roi_count=1)
        np.testing.assert_allclose(self._drift(stack, [roi]), -self.DRIFT, atol=0.25)

    def test_other_images_keep_the_regions_they_had(self) -> None:
        side = self.SIDE + 2 * self.MARGIN
        disc = self._disc(75, side)
        domains = gaussian_filter((self._texture() > 1.0).astype(float), 1.0)
        corners = self._stack(self._texture())
        y, x = np.mgrid[: self.SIDE, : self.SIDE] - (self.SIDE - 1) / 2
        corners[:, np.abs(x) + np.abs(y) > 0.75 * self.SIDE] = np.nan
        for name, stack, right in (
            ("full field", self._stack(self._texture()), True),
            ("dark domains that reach the border", self._stack(0.1 + 0.9 * domains), True),
            # Dark around it too, but its edge drifts with the sample, and
            # the regions within it show noise only.
            ("bright disc on dark ground", self._stack(0.05 + 0.95 * disc), True),
            ("dark disc in a bright field", self._stack(1.0 - 0.95 * disc), True),
            ("empty corners", corners, True),
            # No region is clear of the dark surroundings.
            ("small field", self._stack(self._texture(), self._disc(42, self.SIDE)), False),
        ):
            with self.subTest(name):
                rois, details = suggest_alignment_rois(stack)
                self.assertEqual(
                    (rois, details),
                    processing._choose_alignment_rois(stack, 0, None, 5, 32, 7, avoid=None, measured={}),
                )
                if right:
                    np.testing.assert_allclose(self._drift(stack, rois), -self.DRIFT, atol=1.0)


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
                # The error says how well the regions match; an unrelated
                # region matches nowhere.
                self.assertLess(error, 0.1)
                unrelated = self._drifted(drift, seed=8)[1]
                with self.assertRaises(ValueError):
                    estimate_shift_phase_correlation(reference, unrelated)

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


class LineProfileEdgeTests(unittest.TestCase):
    """A line profile reads what the image shows up to its border and
    nothing beyond it (zeros used to be averaged in: a band along an edge
    came out a third too low, and a line drawn to the edge fell to 0)."""

    def test_a_band_along_an_edge_and_a_line_to_the_border(self) -> None:
        image = np.full((10, 12), 5.0)
        for start, end, width in (
            ((0.0, 0.0), (11.0, 0.0), 3),
            ((0.0, 9.0), (11.0, 9.0), 5),
            ((-0.5, 4.0), (11.5, 4.0), 1),
            ((-0.5, -0.5), (11.5, 9.5), 3),
        ):
            with self.subTest(start=start, end=end, width=width):
                _distance, profile = line_profile_from_image(image, start, end, width_px=width)
                np.testing.assert_allclose(profile, 5.0)

    def test_the_edge_pixels_reach_to_the_border(self) -> None:
        columns = np.tile(np.arange(12.0), (10, 1))  # each value its column
        _distance, profile = line_profile_from_image(columns, (-0.5, 3.0), (11.5, 3.0))
        np.testing.assert_allclose(profile, np.clip(np.linspace(-0.5, 11.5, profile.size), 0, 11))

    def test_a_line_of_whole_pixels_reads_those_pixels(self) -> None:
        # Its end points come from the screen, a hair off: some had a sample
        # too many, all of them between the pixels, or none at the border.
        rng = np.random.default_rng(8)
        image = rng.random((40, 320))
        for length in range(1, 301):
            x0 = float(rng.integers(0, 319 - length))
            for hair in (0.0, 2e-13, -2e-13):
                with self.subTest(length=length, hair=hair):
                    distance, profile = line_profile_from_image(image, (x0 - hair, 7.0), (x0 + length + hair, 7.0 + hair))
                    np.testing.assert_allclose(distance, np.arange(length + 1.0), atol=1e-9)
                    np.testing.assert_allclose(profile, image[7, int(x0):int(x0) + length + 1], atol=1e-9)
        for hair in (0.0, 2e-13):
            _distance, profile = line_profile_from_image(image, (-0.5 - hair, 7.0), (319.5 + hair, 7.0))
            self.assertEqual(profile.size, 321)
            np.testing.assert_allclose(profile[[0, -1]], image[7, [0, -1]])

    def test_beyond_the_image_there_is_no_data(self) -> None:
        image = np.full((10, 12), 5.0)
        _distance, profile = line_profile_from_image(image, (-3.0, 4.0), (14.0, 4.0))
        xs = np.linspace(-3.0, 14.0, profile.size)
        on_image = (xs >= -0.5) & (xs <= 11.5)
        np.testing.assert_array_equal(profile[on_image], 5.0)
        self.assertTrue(np.all(np.isnan(profile[~on_image])))
        _distance, point = line_profile_from_image(image, (20.0, 3.0), (20.0, 3.0))
        self.assertTrue(np.all(np.isnan(point)))
        _distance, plane = line_slice_from_stack(np.stack([image, 2 * image]), (0.0, 0.0), (11.0, 0.0), width_px=3)
        np.testing.assert_allclose(plane, [[5.0] * plane.shape[1], [10.0] * plane.shape[1]])

    def test_a_line_far_beyond_the_image_takes_no_more_samples(self) -> None:
        # Drawn in a view zoomed far out (nothing limits that): one sample per
        # pixel took all the memory, and athina stood still.
        image = np.full((10, 12), 5.0)
        for far in (1e6, 1e10, 1e33):
            with self.subTest(far=far):
                distance, profile = line_profile_from_image(image, (-far, 4.0), (far, 4.0), width_px=3)
                self.assertEqual((distance.size, profile.size), (MAX_LINE_SAMPLES, MAX_LINE_SAMPLES))
                self.assertEqual(distance[-1], 2 * far)
                values = profile[np.isfinite(profile)]
                np.testing.assert_array_equal(values, 5.0)
        # Every line that fits is sampled as before: one per pixel.
        distance, _profile = line_profile_from_image(image, (0.0, 4.0), (MAX_LINE_SAMPLES - 1.0, 4.0))
        np.testing.assert_allclose(distance, np.arange(float(MAX_LINE_SAMPLES)), rtol=1e-12)

    def test_an_empty_pixel_empties_only_the_samples_that_use_it(self) -> None:
        # A dead row: the profile along the row above it was empty as well.
        image = np.tile(np.arange(40.0), (30, 1))
        image[16] = np.nan
        for row in (15.0, 17.0):
            _distance, profile = line_profile_from_image(image, (5.0, row), (30.0, row))
            np.testing.assert_array_equal(profile, np.arange(5.0, 31.0))
        _distance, profile = line_profile_from_image(image, (5.0, 15.5), (30.0, 15.5))
        self.assertTrue(np.isnan(profile).all())  # half of it is the dead row
        # One dead pixel in a band of three rows: the mean of the other two.
        image = 10.0 * np.arange(10.0)[:, None] + np.arange(12.0)
        image[4, 6] = np.nan
        _distance, band = line_profile_from_image(image, (0.0, 4.0), (11.0, 4.0), width_px=3)
        np.testing.assert_allclose(band, 40.0 + np.arange(12.0))
        # Of two rows half a pixel off, both use it.
        _distance, band = line_profile_from_image(image, (0.0, 4.0), (11.0, 4.0), width_px=2)
        np.testing.assert_allclose(band, np.where(np.arange(12) == 6, np.nan, 40.0 + np.arange(12.0)))


class RegistrationDriftTests(unittest.TestCase):
    """Registration (ECC) with rotation measures drifts of many pixels (from
    no shift it ended in a wrong transform without an error beyond about
    10 px), and Feature registration with rotation only adds no scale."""

    @staticmethod
    def _sample() -> np.ndarray:
        rng = np.random.default_rng(12)
        size = 220
        image = np.zeros((size, size), np.float32)
        for _ in range(260):
            y, x = rng.integers(6, size - 6, 2)
            cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 5)), float(rng.uniform(0.4, 1.0)), -1)
        texture = gaussian_filter(rng.normal(size=(size, size)), 3)
        return (gaussian_filter(image, 1.2) + 0.25 * texture + 1.0).astype(np.float32)

    @staticmethod
    def _turned(image: np.ndarray, degrees: float, dx: float, dy: float) -> np.ndarray:
        size = image.shape[0]
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), degrees, 1.0)
        matrix[:, 2] += (dx, dy)
        return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    def test_registration_with_rotation_measures_a_large_drift(self) -> None:
        sample = self._sample()
        stack = np.stack(
            [sample]
            + [self._turned(sample, degrees, dx, dy) for degrees, dx, dy in ((1.5, 16.0, -8.0), (-3.0, -16.0, 5.3), (2.0, 8.0, 16.0))]
        )
        inner = (slice(40, -40), slice(40, -40))
        for options in ({"allow_rotation": True}, {"allow_rotation": True, "allow_scale": True, "allow_skew": True}):
            with self.subTest(**options):
                aligned, _shifts, _transforms, models = align_stack_to_reference(
                    stack, method=ALIGNMENT_METHOD_ECC, **options
                )
                self.assertFalse(any("fallback" in model for model in models), models)
                for index in range(1, len(stack)):
                    self.assertLess(
                        np.abs(aligned[index] - stack[0])[inner].mean(),
                        0.05 * np.abs(stack[index] - stack[0])[inner].mean(),
                    )

    def test_only_what_is_allowed_is_fitted(self) -> None:
        # With Allow scale alone Registration fitted a whole affine transform
        # and Feature a rotation too; with Allow rotation and Allow scale
        # Registration also skewed the layers.
        sample = self._sample()
        turn = np.radians(3.0)
        middle = np.array([110.0, 110.0])
        for layer, linear in (
            ("scaled", np.diag([1.03, 1.03])),
            ("turned", np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])),
            ("skewed", np.array([[1.0, 0.04], [0.0, 1.0]])),
        ):
            # What takes a point of the sample to its place in the layer.
            made = np.column_stack([linear, middle - linear @ middle + (2.0, -1.0)])
            moving = cv2.warpAffine(sample, made, (220, 220), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            for estimate, fine in ((estimate_ecc_transform, 0.001), (estimate_feature_transform, 0.008)):
                with self.subTest(layer=layer, estimate=estimate.__name__):
                    scaled, _model, _quality = estimate(
                        sample, moving, allow_rotation=False, allow_scale=True, allow_skew=False
                    )
                    self.assertEqual(scaled[0, 0], scaled[1, 1])
                    self.assertEqual((scaled[0, 1], scaled[1, 0]), (0.0, 0.0))
                    both, _model, _quality = estimate(
                        sample, moving, allow_rotation=True, allow_scale=True, allow_skew=False
                    )
                    self.assertAlmostEqual(both[0, 0], both[1, 1], places=6)
                    self.assertAlmostEqual(both[0, 1], -both[1, 0], places=6)
                    if layer == "skewed":
                        continue
                    self.assertAlmostEqual(scaled[0, 0], np.sqrt(np.linalg.det(linear)), delta=fine)
                    np.testing.assert_allclose(both[:2, :2], linear, atol=fine)
                    # The middle of the sample is found where it went.
                    for found in (scaled, both):
                        # (Feature finds other points on other processors.)
                        np.testing.assert_allclose(
                            found[:2, :2] @ middle + found[:2, 2], middle + (2.0, -1.0),
                            atol=0.1 if estimate is estimate_ecc_transform else 0.6,
                        )

    def test_layers_of_whole_numbers_are_turned_too(self) -> None:
        # OpenCV warps no int32 (an Igor wave, say): every layer was only
        # moved, by phase correlation, and its turn stayed.
        sample = np.rint(self._sample() * 1000)
        stack = np.stack([sample, np.rint(self._turned(sample, 3.0, 4.0, -2.0))])
        for method in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE):
            with self.subTest(method=method):
                expected, *_ = align_stack_to_reference(
                    stack.astype(np.float64), method=method, allow_rotation=True
                )
                aligned, _shifts, transforms, models = align_stack_to_reference(
                    stack.astype(np.int32), method=method, allow_rotation=True
                )
                self.assertFalse(any("fallback" in model for model in models), models)
                self.assertAlmostEqual(np.degrees(np.arctan2(transforms[1, 1, 0], transforms[1, 0, 0])), -3.0, delta=0.1)
                self.assertEqual(aligned.dtype, np.int32)
                np.testing.assert_array_equal(aligned, np.rint(expected))

    def test_whole_numbers_are_warped_and_rounded(self) -> None:
        # Each pixel takes 3/4 of its own value and 1/4 of the next one's:
        # 1.25, 8.75, 45 and, at the border, the last value again.
        matrix = np.array([[1, 0, 0.25], [0, 1, 0], [0, 0, 1]])
        for kind in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
            with self.subTest(kind=kind):
                warped = apply_warp(np.array([[0, 5, 20, 120]] * 3, dtype=kind), matrix)
                self.assertEqual(warped.dtype, np.dtype(kind))
                self.assertEqual(warped.tolist(), [[1, 9, 45, 120]] * 3)

    def test_feature_registration_with_rotation_only_adds_no_scale(self) -> None:
        sample = self._sample()
        for degrees in (-1.43, 1.83, 2.66):
            with self.subTest(degrees=degrees):
                matrix, model, _quality = estimate_feature_transform(
                    sample,
                    self._turned(sample, degrees, 3.0, -2.0),
                    allow_rotation=True,
                    allow_scale=False,
                    allow_skew=False,
                )
                self.assertEqual(model, WARP_MODEL_EUCLIDEAN)
                self.assertAlmostEqual(float(np.linalg.det(matrix[:2, :2].astype(np.float64))), 1.0, places=6)
                self.assertAlmostEqual(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])), -degrees, delta=0.1)


class GapsInDriftCorrectionTests(unittest.TestCase):
    """A pixel without a value (NaN) stays a local gap when a layer is
    moved: with cubic interpolation (Preferences) one NaN turned the whole
    corrected layer NaN."""

    @staticmethod
    def _image() -> np.ndarray:
        image = gaussian_filter(np.random.default_rng(0).normal(size=(60, 70)), 2)
        image[30, 35] = np.nan
        return image

    def test_a_cubic_shift_is_as_good_at_the_edges(self) -> None:
        # The spline had a kink at the edge: the outermost pixels came out
        # three times further off than with linear interpolation.
        def scene(dy, dx):
            y, x = np.mgrid[:40.0, :50.0]
            return 1000 + 300 * np.sin((x - dx) / 7) * np.cos((y - dy) / 9)

        for shift in ((0.0, 0.5), (0.5, 0.0), (-0.5, 0.25), (2.5, -3.5)):
            with self.subTest(shift=shift):
                known = np.s_[3:-3, 4:-4] if shift[0] == 2.5 else np.s_[1:-1, 1:-1]
                linear, cubic = (
                    np.abs(apply_shift(scene(0, 0), shift, order=order) - scene(*shift)) for order in (1, 3)
                )
                self.assertLess(cubic[known].max(), 0.5 * linear[known].max())
                # What comes in from outside is the value at the edge.
                if shift[0] == 2.5:
                    moved = apply_shift(scene(0, 0), shift, order=3)
                    np.testing.assert_allclose(moved[:3], moved[[0]].repeat(3, axis=0))

    def test_a_cubic_shift_of_counts_is_as_good_at_the_edges(self) -> None:
        # Whole numbers, as a camera gives them, still had the kink: only images of
        # floating-point numbers went on by their slope.
        y, x = np.mgrid[:40.0, :50.0]
        scene = 1000 + 300 * np.sin(x / 7) * np.cos(y / 9)
        moved_scene = 1000 + 300 * np.sin((x - 0.5) / 7) * np.cos(y / 9)
        for kind in (np.uint16, np.int32, np.int64):
            with self.subTest(kind=kind.__name__):
                counts = scene.astype(kind)
                linear, cubic = (
                    np.abs(apply_shift(counts, (0.0, 0.5), order=order) - moved_scene)[1:-1, 1:-1].max()
                    for order in (1, 3)
                )
                self.assertLess(cubic, linear)
                moved = apply_shift(counts, (1.5, -2.5), order=3)
                self.assertEqual(moved.dtype, counts.dtype)
                # Away from the edges as scipy has it, and whole pixels as they are.
                np.testing.assert_array_equal(
                    moved[14:-14, 14:-14], nd_shift(counts, (1.5, -2.5), order=3, mode="nearest")[14:-14, 14:-14]
                )
                np.testing.assert_array_equal(apply_shift(counts, (2.0, -3.0), order=3)[2:, :-3], counts[:-2, 3:])
        # A spline goes beyond a step: never past what the type holds (65535 is not 0 there).
        step = np.zeros((12, 12), dtype=np.uint16)
        step[:, 6:] = 65535
        moved = apply_shift(step, (0.0, 0.5), order=3)
        self.assertTrue(np.all(moved[:, :4] < 3000) and np.all(moved[:, 8:] > 62000))

    def test_a_shift_by_nothing_is_not_the_image_itself(self) -> None:
        # The cubic one gave the image back as it was passed: what was written
        # into the result was written into the source too.
        for order in (0, 1, 3):
            for shape in ((6, 7), (1, 7)):
                with self.subTest(order=order, shape=shape):
                    image = np.arange(float(np.prod(shape))).reshape(shape)
                    for shift in ((0.0, 0.0), (0.5, 0.0)):
                        moved = apply_shift(image, shift, order=order)
                        self.assertFalse(np.shares_memory(moved, image))
                        if not any(shift) or shape[0] == 1:
                            np.testing.assert_allclose(moved, image, rtol=1e-12, atol=1e-12)

    def test_a_moved_layer_keeps_its_gap_local(self) -> None:
        image = self._image()
        for order, fractional, whole in ((0, 1, 1), (1, 4, 1), (3, 16, 1)):
            with self.subTest(order=order):
                self.assertEqual(int(np.isnan(apply_shift(image, (1.5, -2.5), order=order)).sum()), fractional)
                self.assertEqual(int(np.isnan(apply_shift(image, (2.0, 3.0), order=order)).sum()), whole)
        # The values beside the gap are those of the image without it.
        full = gaussian_filter(np.random.default_rng(0).normal(size=(60, 70)), 2)
        moved = apply_shift(image, (1.5, -2.5), order=3)
        np.testing.assert_allclose(
            moved[~np.isnan(moved)], apply_shift(full, (1.5, -2.5), order=3)[~np.isnan(moved)], atol=1e-3
        )
        # An image of finite values is moved as scipy does it (a cubic one: away from the edges).
        middle = np.s_[20:40, 20:50]
        np.testing.assert_allclose(
            apply_shift(full, (1.5, -2.5), order=3)[middle],
            nd_shift(full, (1.5, -2.5), order=3, mode="nearest")[middle], atol=1e-6,
        )
        for order in (0, 1):
            np.testing.assert_array_equal(
                apply_shift(full, (1.5, -2.5), order=order),
                nd_shift(full, (1.5, -2.5), order=order, mode="nearest", prefilter=order > 1),
            )

    def test_whole_pixels_are_copied_whatever_the_type(self) -> None:
        for kind in ("u1", "i2", "i8", "u8", "f4", "f8", "c8", "c16"):
            image = (np.random.default_rng(1).normal(size=(6, 7)) * 50).astype(kind)
            if image.dtype.kind in "fc":
                image[2, 3], image[4, 1] = np.nan, np.inf
            for dy, dx in ((0, 0), (1, 0), (-2, 3), (0, -1), (50, -50)):
                rows, columns = (np.clip(np.arange(size) - by, 0, size - 1) for size, by in zip(image.shape, (dy, dx)))
                wanted = image[rows][:, columns]
                moved = [apply_shift(image, (dy, dx), order=order) for order in range(6)]
                matrix = translation_transform_from_shift((dy, dx))
                for result in (*moved, apply_warp(image, matrix), apply_warp(image, matrix[:2], order=0)):
                    self.assertEqual(result.dtype, image.dtype)
                    self.assertFalse(np.shares_memory(result, image))
                    np.testing.assert_array_equal(result, wanted, f"{kind} {dy} {dx}")

    def test_a_gap_adds_nothing_to_a_weak_pixel_beside_it(self) -> None:
        # Filled from the bright pixel, the gap counted with a weight of 1e-10.
        image = np.full((5, 6), 0.001)
        image[2, 2], image[1:4, 1] = np.nan, 1e9
        for by in (1 - 1e-10, 1 + 1e-10):
            moved = apply_shift(image, (0.0, by), order=1)
            self.assertEqual(np.argwhere(np.isnan(moved)).tolist(), [[2, 3]])
            np.testing.assert_allclose(moved[2, 4], 0.001, rtol=1e-8)

    def test_a_warped_layer_keeps_its_gap_local(self) -> None:
        # Apply saved drift corrections: a gap grew by a pixel up and to the
        # left, even in the reference layer, which is not moved.
        image = self._image()
        full = gaussian_filter(np.random.default_rng(0).normal(size=(60, 70)), 2)
        for kind in (np.float32, np.float64):
            for shift, gaps in (
                ((0.0, 0.0), [[30, 35]]),
                ((2.0, 3.0), [[32, 38]]),
                ((1.5, 0.0), [[31, 35], [32, 35]]),
                ((1.5, -2.5), [[31, 32], [31, 33], [32, 32], [32, 33]]),
            ):
                with self.subTest(kind=kind, shift=shift):
                    matrix = translation_transform_from_shift(shift)
                    warped = apply_warp(image.astype(kind), matrix)
                    self.assertEqual(warped.dtype, np.dtype(kind))
                    self.assertEqual(np.argwhere(np.isnan(warped)).tolist(), gaps)
                    valid = ~np.isnan(warped)
                    np.testing.assert_allclose(warped[valid], apply_warp(full.astype(kind), matrix)[valid], atol=1e-7)
        self.assertTrue(np.isnan(apply_warp(np.full((5, 6), np.nan), np.eye(3))).all())

    def test_cubic_drift_correction_of_a_stack_with_a_gap(self) -> None:
        image = self._image()
        stack = np.stack([image, np.roll(image, (2, 3), axis=(0, 1))])
        aligned, shifts, _transforms, _models = align_stack_to_reference(
            stack, method=ALIGNMENT_METHOD_CORRELATION, interpolation_order=3
        )
        np.testing.assert_allclose(shifts[1], (-2.0, -3.0), atol=0.15)
        self.assertLess(int(np.isnan(aligned[1]).sum()), 30)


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

    def test_frame_to_frame_goes_on_past_a_blank_layer(self) -> None:
        """A layer without contrast (the beam was lost) cannot be measured,
        and the next one was compared with it: the drift from before it to
        after it was lost, for every layer that followed."""
        stack, moved = self._stack()
        stack = np.concatenate([stack[:2], np.full_like(stack[:1], 0.4), stack[2:]])
        regions = [(0, 0, 136, 64), (0, 64, 136, 64)]

        def single(method):
            return lambda **options: align_stack_to_reference(stack, method=method, **options)

        runs = {method: single(method) for method in (
            ALIGNMENT_METHOD_CORRELATION, ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE,
        )}
        runs["regions"] = lambda **options: align_stack_multi_roi_translation(stack, regions, **options)
        for name, run in runs.items():
            # From the first layer on, and from the last one back. The blank
            # layer goes with the layer measured before it.
            for reference, blank_as in ((0, 1), (4, 2)):
                with self.subTest(run=name, reference=reference):
                    _aligned, shifts, _transforms, models = run(
                        reference_index=reference, reference_mode=ALIGNMENT_REFERENCE_CUMULATIVE
                    )
                    right = moved[[0, 1, blank_as, 2, 3]]
                    right = right[reference] - right
                    np.testing.assert_allclose(shifts, right, atol=0.6)
                    self.assertEqual([drift_measured(model) for model in models], [True, True, False, True, True])
            # The blank layer is the reference itself: its neighbours cannot
            # be measured, the layers beyond are still compared with those.
            with self.subTest(run=name, reference="the blank one"):
                _aligned, shifts, _transforms, models = run(
                    reference_index=2, reference_mode=ALIGNMENT_REFERENCE_CUMULATIVE
                )
                nothing = np.zeros(2)
                right = [moved[1] - moved[0], nothing, nothing, nothing, moved[2] - moved[3]]
                np.testing.assert_allclose(shifts, right, atol=0.6)
                self.assertEqual([drift_measured(model) for model in models], [True, False, True, False, True])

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
