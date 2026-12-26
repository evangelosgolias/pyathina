"""The drift is measured on the structure of the sample
(pyathina.shift_measurement): what stands still on the detector, the uneven
light, the gain of the camera's pixels, dirt or the rim of a round field of
view, does not pull it, and what cannot be measured is said. All series are
made up."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.special import erf

from pyathina import drift
from pyathina.models import ImageStack
from pyathina.processing import (
    apply_shift,
    estimate_ecc_transform,
    estimate_feature_transform,
    estimate_shift_correlation,
    estimate_shift_phase_correlation,
)
from pyathina.shift_measurement import Region, measure_shift, single_spikes

SIDE = 256
SHIFTS = np.array([(0.0, 0.0), (1.2, -0.4), (2.3, 0.5), (-0.4, -0.8), (4.9, -6.0), (-3.1, 5.4)])


def blobs(size: float, side: int = SIDE, seed: int = 0) -> np.ndarray:
    """Random structure of that size, with a spread of 1 and 16 pixels around it."""
    made = gaussian_filter(np.random.default_rng(seed).normal(size=(side + 32,) * 2), size, mode="wrap")
    return made / made.std()


def series(sample: np.ndarray, *, light=1.0, gain=0.0, noise=0.0, shifts=SHIFTS, seed=1) -> np.ndarray:
    """Layers that ``shifts`` put onto the first one: the sample drifts under
    a light and a pattern of the camera's pixels that stand still."""
    rng = np.random.default_rng(seed)
    moved = [nd_shift(sample, -step, order=3, mode="nearest")[16:-16, 16:-16] for step in np.asarray(shifts)]
    pattern = 1000 * light * (1 + gain * rng.normal(size=moved[0].shape))
    return np.stack([one * pattern + rng.normal(size=one.shape) * noise * 1000 for one in moved]).astype(np.float32)


def uneven(side: int = SIDE) -> np.ndarray:
    y, x = np.mgrid[-1 : 1 : side * 1j, -1 : 1 : side * 1j]
    return 1 - 0.35 * ((x + 0.2) ** 2 + (y - 0.1) ** 2)


def found(stack: np.ndarray, **options) -> drift.Corrected:
    return drift.corrected(ImageStack(stack, name="made"), largest=1e9, **options)


class StandingStillTests(unittest.TestCase):
    def test_every_way_on_a_raw_series(self) -> None:
        # 3 % contrast under 35 % of uneven light, 1.7 % gain and 8 % noise:
        # all ways found shifts of about 0, and Feature any.
        stack = series(1 + 0.05 * blobs(6), light=uneven(), gain=0.017, noise=0.08)
        for options in (
            {}, {"method": "Phase"}, {"region": "all"}, {"region": "all", "method": "Phase"},
            {"region": (30, 20, 200, 210)}, {"region": "all", "step_by_step": True},
            {"method": "Registration"}, {"method": "Feature"},
        ):
            with self.subTest(**options):
                result = found(stack, **options)
                np.testing.assert_allclose(result.shifts, SHIFTS, atol=0.6)
                self.assertLess(np.sqrt(np.mean((result.shifts - SHIFTS) ** 2)), 0.25)
                self.assertEqual(result.details["unaligned_layers"], [])

    def test_layers_with_inverted_contrast_under_uneven_light(self) -> None:
        weights = [1, -1, 1, -1, -1, 1]
        sample = blobs(6)
        stack = np.concatenate([
            series(1 + 0.05 * weight * sample, light=uneven(), noise=0.05, gain=0.017, shifts=[step], seed=index)
            for index, (weight, step) in enumerate(zip(weights, SHIFTS))
        ])
        for options in ({"region": "all"}, {"region": "all", "method": "Registration"}):
            with self.subTest(**options):
                np.testing.assert_allclose(found(stack, **options).shifts, SHIFTS, atol=0.5)

    def test_the_rim_of_a_round_field(self) -> None:
        y, x = np.mgrid[:SIDE, :SIDE] - SIDE / 2
        stack = np.where(np.hypot(y, x) < 0.45 * SIDE, series(1 + 0.1 * blobs(8), noise=0.05), 20.0)
        for method in ("Correlation", "Phase", "Registration"):
            with self.subTest(method):
                np.testing.assert_allclose(found(stack, method=method, region="all").shifts, SHIFTS, atol=0.25)
        # The rim of a bright sample on dark ground drifts with it.
        sample = gaussian_filter((np.hypot(*(np.mgrid[:288, :288] - 143.5)) < 60).astype(float), 1.0)
        np.testing.assert_allclose(found(series(0.02 + sample, noise=0.02), region="all").shifts, SHIFTS, atol=0.1)

    def test_dirt_on_the_detector(self) -> None:
        dirt = np.ones((SIDE, SIDE))
        for y, x in np.random.default_rng(4).integers(10, SIDE - 10, size=(8, 2)):
            dirt[y - 3 : y + 4, x - 3 : x + 4] = 0.6
        stack = series(1 + 0.1 * blobs(6), light=gaussian_filter(dirt, 1.0), noise=0.03)
        np.testing.assert_allclose(found(stack, region="all").shifts, SHIFTS, atol=0.2)

    def test_gaps_that_stand_still(self) -> None:
        y, x = np.mgrid[:SIDE, :SIDE]
        stack = series(1 + 0.1 * blobs(8), light=uneven(), noise=0.03)
        for name, gap in (
            ("corners", np.abs(x - SIDE / 2) + np.abs(y - SIDE / 2) > 0.65 * SIDE),
            ("stripes", (x // 4 == 30) | (y // 12 == 9)),
            ("pixels", np.random.default_rng(2).random((SIDE, SIDE)) < 0.02),
        ):
            with self.subTest(name):
                holed = np.where(gap, np.nan, stack)
                np.testing.assert_allclose(found(holed, region="all").shifts, SHIFTS, atol=0.2)

    def test_a_pattern_that_stands_still_as_strong_as_the_sample(self) -> None:
        # Scratches, or patchy light: as strong as the sample, and as wide.
        side = 400
        y, x = np.mgrid[:side, :side]
        scratches = np.ones((side, side))
        for angle, row, col in ((0.3, 60, 130), (1.4, 128, 290), (2.2, 170, 170), (2.9, 300, 60), (0.9, 190, 300), (0.1, 330, 200)):
            away = (y - row) * np.cos(angle) - (x - col) * np.sin(angle)
            scratches *= 1 - 0.3 * np.exp(-((away / 1.5) ** 2) / 2)
        patches = 1 + 0.08 * blobs(6, side, 21)[16:-16, 16:-16]
        for name, still in (("scratches", scratches), ("patches", patches)):
            stack = series(1 + 0.07 * blobs(5, side), light=still, noise=0.05)
            for method in ("Correlation", "Phase"):
                with self.subTest(name, method=method):
                    result = found(stack, region="all", method=method)
                    np.testing.assert_allclose(result.shifts, SHIFTS, atol=0.7)
        # And one that is all there is, on a sample that stands still.
        still = series(1 + 0.07 * blobs(5, side), light=scratches, noise=0.05, shifts=np.zeros((3, 2)))
        np.testing.assert_allclose(found(still, region="all").shifts, 0.0, atol=0.1)

    def test_a_field_of_view_over_dark_counts_and_a_small_one(self) -> None:
        y, x = np.mgrid[:SIDE, :SIDE] - SIDE / 2
        rng = np.random.default_rng(5)
        stack = series(1 + 0.1 * blobs(6), noise=0.05, light=uneven())
        for name, inside, dark in (("counts", 0.43, 600.0), ("small", 0.2, 20.0)):
            made = np.where(np.hypot(y, x) < inside * SIDE, stack, 0) + dark + rng.normal(size=stack.shape) * 20
            for options in ({"region": "all"}, {}, {"reference": ImageStack(made[:1], name="r")}):
                with self.subTest(name, options=list(options)):
                    np.testing.assert_allclose(found(made, **options).shifts, SHIFTS, atol=0.4)

    def test_an_island_on_dark_ground_moves_with_its_rim(self) -> None:
        y, x = np.mgrid[:288, :288] - 143.5
        for ground in (0.02, 0.5):
            for inner in (0.0, 0.02):
                sample = ground + gaussian_filter((np.hypot(1.2 * y, x) < 65) * (1 + inner * blobs(7)), 1.5)
                stack = series(sample, noise=0.04)
                for options in ({"region": "all"}, {"reference": ImageStack(stack[:1], name="r")}):
                    with self.subTest(ground=ground, inner=inner, options=list(options)):
                        np.testing.assert_allclose(found(stack, **options).shifts, SHIFTS, atol=0.12)

    def test_onto_an_image_around_zero(self) -> None:
        # XMCD: half of the domains lie below 0, and were taken for the dark.
        stack = series(0.05 * np.tanh(4 * blobs(9)), noise=0.02) / 1000
        result = found(stack, reference=ImageStack(stack[:1], name="r"))
        np.testing.assert_allclose(result.shifts, SHIFTS, atol=0.2)

    def test_onto_another_image_with_the_domains_inverted(self) -> None:
        side = 400
        ground, domains = 0.03 * blobs(8, side), np.sign(blobs(25, side, 3)) * 0.1
        shifts = SHIFTS[1:]
        onto = series(1 + ground + domains, light=uneven(side), gain=0.017, noise=0.01, shifts=[(0, 0)])
        stack = series(1 + ground - domains, light=uneven(side), gain=0.017, noise=0.08, shifts=shifts)
        result = found(stack, reference=ImageStack(onto, name="other"))
        np.testing.assert_allclose(result.shifts, shifts, atol=0.3)

    def test_a_turned_layer_under_uneven_light(self) -> None:
        # The gain and the light stand still while the sample turns by 2°.
        import cv2

        side, sample = 384, (1 + 0.05 * blobs(6, 480)).astype(np.float32)
        middle = (sample.shape[0] - 1) / 2
        turn = cv2.getRotationMatrix2D((middle, middle), 2.0, 1.0)
        turn[:, 2] += (3.0, -4.0)
        turned = cv2.warpAffine(sample, turn, sample.shape[::-1], flags=cv2.INTER_CUBIC)
        rng, edge = np.random.default_rng(6), (sample.shape[0] - side) // 2
        pattern = uneven(side) * (1 + 0.017 * rng.normal(size=(side, side)))
        inner = (slice(edge, edge + side),) * 2
        first, second = ((one[inner] * pattern + 0.05 * rng.normal(size=(side, side))) * 1000 for one in (sample, turned))
        places = np.array([(60.0, 60.0), (320.0, 60.0), (60.0, 320.0), (320.0, 320.0)])
        wanted = (places + edge) @ turn[:, :2].T + turn[:, 2] - edge
        for estimate in (estimate_ecc_transform, estimate_feature_transform):
            with self.subTest(estimate.__name__):
                matrix, _model, _score = estimate(first, second, allow_rotation=True, allow_scale=False)
                np.testing.assert_allclose(places @ matrix[:2, :2].T + matrix[:2, 2], wanted, atol=0.4)


class SamplesTests(unittest.TestCase):
    def test_clean_and_smooth_samples_keep_their_exactness(self) -> None:
        for size in (1.2, 4, 12, 40):
            with self.subTest(size=size):
                stack = series(1 + 0.1 * blobs(size), noise=0.001)
                np.testing.assert_allclose(found(stack, region="all").shifts, SHIFTS, atol=0.06)

    def test_stripe_domains(self) -> None:
        # They match nearly as well along the stripes: only their bends tell.
        y, x = np.mgrid[:288, :288]
        sample = np.tanh(3 * np.sin(2 * np.pi * (x + 0.4 * y + 4 * blobs(30, seed=4)) / 22))
        stack = series(1 + 0.12 * gaussian_filter(sample, 1.0), noise=0.04)
        for options in ({"region": "all"}, {}):
            with self.subTest(**options):
                np.testing.assert_allclose(found(stack, **options).shifts, SHIFTS, atol=0.5)

    def test_a_straight_edge_shows_no_shift_along_it(self) -> None:
        y, x = np.mgrid[:288, :288]
        stack = series(1 + 0.3 * np.tanh((x - 0.3 * y - 100) / 2), noise=0.04)
        for options in ({"region": "all"}, {"region": "all", "method": "Phase"}):
            result = found(stack, **options)
            told = result.details["unaligned_layers"] + result.details.get("uncertain_layers", [])
            wrong = np.flatnonzero(np.hypot(*(result.shifts - SHIFTS).T) > 1.0)
            self.assertLessEqual(set(wrong.tolist()), set(told))

    def test_single_pixels_moved_by_one(self) -> None:
        # What a pixel lacks of its neighbour was taken for the camera's gain.
        sample = 1 + 0.1 * np.sign(np.random.default_rng(3).normal(size=(SIDE + 32,) * 2))
        shifts = np.array([(0, 0), (0, 1), (1, 0), (2, 0), (-1, -1), (3, -5)], dtype=float)
        stack = series(sample, noise=0.05, shifts=shifts)
        np.testing.assert_allclose(found(stack, region="all").shifts, shifts, atol=0.1)

    def test_the_nearest_match_of_a_grating(self) -> None:
        # It matches as well one period further: correlation took any.
        y, x = np.mgrid[:SIDE, :SIDE].astype(float)
        wave = lambda dy, dx: np.cos(0.15 * (x + dx) + 0.05 * (y + dy)) * np.cos(0.15 * (y + dy) - 0.05 * (x + dx))
        rng = np.random.default_rng(0)
        stack = np.stack([100 + 10 * wave(*step) + rng.normal(size=x.shape) for step in SHIFTS])
        for method in ("Correlation", "Phase"):
            np.testing.assert_allclose(found(stack, method=method, region="all").shifts, SHIFTS, atol=0.1)

    def test_layers_with_inverted_contrast(self) -> None:
        stack = series(0.1 * blobs(8), noise=0.02)
        stack[1::2] *= -1
        for method in ("Correlation", "Phase"):
            np.testing.assert_allclose(found(1000 + stack, method=method, region="all").shifts, SHIFTS, atol=0.15)
        _shift, score = estimate_shift_correlation(stack[0], stack[1])
        self.assertLess(score, -0.9)
        self.assertEqual(estimate_shift_phase_correlation(stack[0], stack[1])[2], np.pi)


class NotMeasuredTests(unittest.TestCase):
    def test_nothing_but_noise_or_the_camera(self) -> None:
        nothing = np.ones((SIDE + 32,) * 2)
        for name, stack in (
            ("noise", series(nothing, noise=0.1)),
            ("light and gain", series(nothing, light=uneven(), gain=0.03, noise=0.03)),
        ):
            for options in ({"region": "all"}, {"region": "all", "method": "Phase"}, {}):
                with self.subTest(name, **options):
                    result = found(stack, **options)
                    self.assertEqual(result.details["unaligned_layers"], [1, 2, 3, 4, 5])
                    np.testing.assert_array_equal(result.shifts, 0.0)
                    np.testing.assert_array_equal(result.stack.data, stack)
                    self.assertIn("5 layers not measured, left as it was", result.summary())

    def test_a_layer_is_measured_through_its_neighbours(self) -> None:
        # Domains fade and turn round with the energy, beside a structure as
        # strong that does not: the last layers are not like the first.
        first, second = blobs(6), blobs(6, seed=9)
        stack = np.concatenate([
            series(1 + 0.1 * (np.cos(turn) * first + np.sin(turn) * second), noise=0.05, shifts=[step], seed=index)
            for index, (turn, step) in enumerate(zip(np.linspace(0, 0.5 * np.pi, 6), SHIFTS))
        ])
        for options in ({"region": "all"}, {"method": "Registration"}, {}):
            with self.subTest(**options):
                result = found(stack, **options)
                self.assertEqual(result.details["unaligned_layers"], [])
                np.testing.assert_allclose(result.shifts, SHIFTS, atol=1.2)  # (it adds up a little)
                self.assertIn("through layer", result.models[5])
                # The values are moved by that shift.
                again = apply_shift(stack[5], result.shifts[5])
                np.testing.assert_allclose(result.stack.data[5], again, atol=15.0)  # (OpenCV: 1/32 px)

    def test_a_slow_drift_step_by_step(self) -> None:
        # Phase rounded each step before they were added: what they lost had
        # the same sign in all of them.
        for step, subpixel in ((0.04, 10), (0.06, 10), (0.4, 1)):
            shifts = np.arange(20)[:, None] * np.array([-step, 0.0])
            stack = series(1 + 0.3 * blobs(4, side=160), noise=0.01, shifts=shifts)
            for region in (None, "all"):
                with self.subTest(step=step, subpixel=subpixel, region=region):
                    result = found(stack, method="Phase", region=region, step_by_step=True, subpixel=subpixel)
                    np.testing.assert_allclose(result.shifts, shifts, atol=0.5 / subpixel + 0.15)
                    np.testing.assert_allclose(result.shifts * subpixel, np.round(result.shifts * subpixel), atol=1e-4)

    def test_the_layers_after_a_step_that_was_not_measured(self) -> None:
        # Step by step they are as far off as the one that was not measured,
        # and only that one was named.
        shifts = np.array([(0, 0), (1, 0.5), (2, 1), (5, -2), (6, -1.5), (7, -1)])
        one, other = (series(1 + 0.1 * blobs(4, seed=seed), noise=0.03, shifts=shifts) for seed in (1, 2))
        stack = np.concatenate([one[:3], other[3:]])
        blank = one.copy()
        blank[3] = 1000 + 30 * np.random.default_rng(5).normal(size=blank[3].shape)
        for options in ({"region": "all"}, {}, {"region": "all", "method": "Phase"}, {"method": "Registration"}):
            with self.subTest(**options):
                result = found(stack, step_by_step=True, **options)
                self.assertEqual(result.details["unaligned_layers"], [3])
                self.assertEqual(result.details.get("uncertain_layers"), [4, 5])
                self.assertIn("4, 5", result.summary())
                backwards = found(stack, step_by_step=True, reference=5, **options)
                self.assertEqual(backwards.details["unaligned_layers"], [2])
                self.assertEqual(backwards.details.get("uncertain_layers"), [0, 1])
                # After a blank layer they are measured on the one before it.
                result = found(blank, step_by_step=True, **options)
                self.assertEqual(result.details["unaligned_layers"], [3])
                self.assertFalse(result.details.get("uncertain_layers"))
                np.testing.assert_allclose(result.shifts[4:], shifts[4:], atol=0.4)

    def test_a_shift_that_is_uncertain_is_told(self) -> None:
        stack = series(1 + 0.1 * blobs(6), noise=0.05)
        with patch("pyathina.processing.UNCERTAIN", 0.0):
            result = found(stack, region="all")
        self.assertEqual(result.details["uncertain_layers"], [1, 2, 3, 4, 5])
        self.assertIn("5 layers uncertain by more than a pixel", result.summary())
        np.testing.assert_allclose(result.shifts, SHIFTS, atol=0.3)

    def test_a_small_region_that_is_uncertain_is_told(self) -> None:
        # A wall between two domains, or the inside of one, tells no shift:
        # it was some pixels wrong, and no layer was named.
        shifts = SHIFTS[:4]
        stack = series(1 + 0.3 * np.tanh(3 * blobs(9)), noise=0.02, shifts=shifts)
        wrong = 0
        for method in ("Correlation", "Phase", "Registration", "Feature"):
            for x, y in ((100, 100), (60, 150), (170, 40), (130, 190)):
                with self.subTest(method, x=x, y=y):
                    result = found(stack, method=method, region=(x, y, 16, 16))
                    told = result.details["unaligned_layers"] + result.details.get("uncertain_layers", [])
                    off = np.flatnonzero(np.hypot(*(result.shifts - shifts).T) > 1.2)
                    wrong += len(off)
                    self.assertLessEqual(set(off.tolist()), set(told))
        self.assertGreater(wrong, 0)
        # A particle in it does tell.
        y, x = np.mgrid[:288, :288] - 143.5
        stack = series(1 + np.exp(-(x**2 + y**2) / 18), noise=0.02, shifts=shifts)
        for method in ("Correlation", "Phase", "Registration"):
            with self.subTest(method):
                result = found(stack, method=method, region=(112, 112, 32, 32))
                np.testing.assert_allclose(result.shifts, shifts, atol=0.3)
                self.assertEqual(result.details.get("uncertain_layers", []), [])

    def test_a_registration_that_finds_nothing(self) -> None:
        stack = series(np.ones((SIDE + 32,) * 2), light=uneven(), gain=0.017, noise=0.08, shifts=SHIFTS[:3])
        for method in ("Registration", "Feature"):
            for allow in (("rotation",), ("rotation", "scale", "skew")):
                with self.subTest(method, allow=allow):
                    self.assertEqual(found(stack, method=method, allow=allow).details["unaligned_layers"], [1, 2])

    def test_one_layer_without_the_sample(self) -> None:
        stack = series(1 + 0.1 * blobs(6), noise=0.05)
        stack[3] = 1000 + np.random.default_rng(8).normal(size=stack[3].shape) * 50
        result = found(stack)
        self.assertEqual(result.details["unaligned_layers"], [3])
        right = [0, 1, 2, 4, 5]
        np.testing.assert_allclose(result.shifts[right], SHIFTS[right], atol=0.3)


if __name__ == "__main__":
    unittest.main()
