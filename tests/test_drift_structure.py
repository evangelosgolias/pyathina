"""The drift is measured on the structure of the sample
(pyathina.shift_measurement): what stands still on the detector, the uneven
light, the gain of the camera's pixels, dirt or the rim of a round field of
view, does not pull it, and what cannot be measured is said. All series are
made up."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, shift as nd_shift
from scipy.special import erf

from pyathina import drift
from pyathina.image_frame import turned_by_drift
from pyathina.models import ImageStack
from pyathina.processing import (
    align_stack_to_reference,
    apply_shift,
    drift_by_phase_correlation,
    drift_uncertain,
    estimate_ecc_transform,
    estimate_feature_transform,
    estimate_shift_correlation,
    estimate_shift_phase_correlation,
    translation_transform_from_shift,
)
from pyathina.shift_measurement import Measured, Region, measure_shift, single_spikes
from pyathina.workers import AlignmentWorker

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


def edge_scan(seed: int, domains: str, *, flat: bool = True, helicity: bool = False, particles: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """An energy scan over an L3 edge (or layers at it, of alternating
    helicity) in a round field of view, and what puts each layer onto the
    first: particles of 5 %, and domains that only the layers at the edge show."""
    side, rng = 128, np.random.default_rng(seed)
    y, x = np.mgrid[: side + 40, : side + 40]
    sample = np.zeros(y.shape)
    for _particle in range(particles):
        top, left = rng.uniform(5, side + 35, 2)
        size = rng.uniform(1.5, 4.0)
        sample += rng.uniform(0.5, 1.5) * np.exp(-((y - top) ** 2 + (x - left) ** 2) / (2 * size**2))
    rng.standard_normal(y.shape)
    magnetization = np.ones(y.shape)
    if domains == "two":
        magnetization = np.where(x < side / 2 + 20 + 4 * np.sin(y / 9.0) + rng.uniform(-10, 10), 1.0, -1.0)
    elif domains == "maze":
        magnetization = np.where(gaussian_filter(rng.standard_normal(y.shape), 10.0) > 0, 1.0, -1.0)
    magnetization = gaussian_filter(magnetization, 0.8)
    y, x = np.mgrid[:side, :side]
    camera = 1 + 0.25 * ((x - side / 2) / side - 0.6 * (y - side / 2) / side)
    camera *= np.exp(-0.5 * ((x - 0.55 * side) ** 2 + (y - 0.45 * side) ** 2) / (2 * (0.6 * side) ** 2))
    camera *= 1 + 0.04 * rng.standard_normal(y.shape)
    camera *= np.hypot(x - side / 2 + 0.5, y - side / 2 + 0.5) < 0.46 * side
    energies = np.full(12, 708.5) if helicity else np.arange(703.0, 714.01, 0.75)
    drift_y = np.linspace(0, 4.0, energies.size) + 0.08 * np.cumsum(rng.standard_normal(energies.size))
    drift_x = np.linspace(0, -2.4, energies.size) + 0.08 * np.cumsum(rng.standard_normal(energies.size))
    shifts = -np.column_stack([drift_y - drift_y[0], drift_x - drift_x[0]])
    flat_field = rng.poisson(30000.0 * camera)
    line = 1 / (1 + ((energies - 708.5) / 0.7) ** 2)
    edge = 1 + 0.27 * (0.5 + np.arctan((energies - 708.0) / 0.5) / np.pi)
    layers = []
    for index, shift in enumerate(shifts):
        grains, sign = (nd_shift(one, -shift, order=3, mode="nearest")[20:-20, 20:-20] for one in (np.clip(sample, 0, 2), magnetization))
        sign = np.clip(sign, -1, 1) * (-1 if helicity and index % 2 else 1)
        counts = rng.poisson(3000 * camera * (edge[index] + 3 * (1 - 0.07 * sign) * line[index]) * (1 - 0.05 * grains))
        layers.append(counts / np.maximum(flat_field, 1.0) * 30000 if flat else counts)
    return np.asarray(layers, dtype=np.float32), shifts


def off(result: drift.Corrected, shifts: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(result.shifts) - shifts, axis=1)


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

    def test_a_turned_array_of_dots(self) -> None:
        # A regular array matches itself as well one period further: a better
        # match at another shift is no sign there that the place is wrong.
        import cv2

        side, period = 256, 24
        y, x = np.mgrid[: side + 120, : side + 120]
        dots = (np.cos(2 * np.pi * x / period) > 0.6) & (np.cos(2 * np.pi * y / period) > 0.6)
        sample = cv2.GaussianBlur((1 + 0.3 * dots).astype(np.float32), (0, 0), 1.2)
        middle = (sample.shape[0] - 1) / 2
        turn = cv2.getRotationMatrix2D((middle, middle), -1.5, 1.0)
        turn[:, 2] += (-3.0, 2.5)
        turned = cv2.warpAffine(sample, turn, sample.shape[::-1], flags=cv2.INTER_CUBIC)
        rng, inner = np.random.default_rng(100), (slice(60, 60 + side),) * 2
        first, second = ((one[inner] + 0.02 * rng.normal(size=(side, side))) * 1000 for one in (sample, turned))
        places = np.array([(40.0, 40.0), (216.0, 40.0), (40.0, 216.0), (216.0, 216.0)])
        wanted = (places + 60) @ turn[:, :2].T + turn[:, 2] - 60
        matrix, _model, _score = estimate_ecc_transform(first, second, allow_rotation=True, allow_scale=False)
        np.testing.assert_allclose(places @ matrix[:2, :2].T + matrix[:2, 2], wanted, atol=0.4)


class OntoAnotherImageTests(unittest.TestCase):
    def test_images_that_are_0_in_most_pixels(self) -> None:
        # Their middle value was divided by: the correction ended in an error of the program.
        pattern = 2.0 * (gaussian_filter(np.random.default_rng(42).normal(size=(128, 128)), 4) > 0)
        onto = apply_shift(pattern, (0.4, 1.4), order=1)
        for above in (0.0, 1.0):
            for image, reference, sign in ((pattern + above, onto, 1), (onto, pattern + above, -1)):
                with self.subTest(above=above, sign=sign):
                    done = drift.corrected(ImageStack(image[None]), reference=ImageStack(reference[None]))
                    np.testing.assert_allclose(done.shifts, [[0.4 * sign, 1.4 * sign]], atol=0.05)


class CountsTests(unittest.TestCase):
    def test_images_of_few_counts_keep_their_intensity(self) -> None:
        # Between two whole numbers the result was rounded to one of them.
        counts = np.random.default_rng(1).poisson(0.2, (3, 200, 200)).astype(np.uint16)
        by = np.array([(0.0, 0.0), (0.3, 0.3), (0.3, 0.3)])
        matrices = np.stack([translation_transform_from_shift(shift) for shift in by])
        done = []
        for worker in (
            AlignmentWorker(counts, 0, None, "phase", 10),
            AlignmentWorker(counts, 0, None, "phase", 10, whole_pixels=True),
        ):
            worker.finished.connect(lambda moved, *_others: done.append(moved))
            with patch("pyathina.workers.align_stack_to_reference", lambda data, **_options: (data, by, matrices, ["translation"] * 3)):
                worker.run()
        self.assertEqual([one.dtype for one in done], [np.float32, np.uint16])
        whole = ImageStack(counts, name="counts")
        turned = whole.data_array.assign_coords(y=whole.y_coords[::-1])
        turned = ImageStack.from_xarray(turned, name="counts")
        for name, moved in (
            ("Shift", drift.shifted(whole, by)),
            ("Apply saved", drift.moved_as_saved(whole, matrices, [1, 1, 1])),
            ("Apply saved, turned", drift.moved_as_saved(whole, matrices, [2, 2, 2])),
            ("Apply saved, y the other way", drift.moved_as_saved(whole, matrices, [1, 1, 1], measured_on=turned)),
        ):
            with self.subTest(name):
                np.testing.assert_allclose(moved.data.mean(axis=(1, 2)), counts.mean(axis=(1, 2)), rtol=0.01)
                np.testing.assert_array_equal(moved.data[0], counts[0])
        # Whole pixels are copied, and stay the whole numbers they are.
        kept = drift.shifted(whole, np.round(by) + (2, 1))
        self.assertEqual(kept.data.dtype, np.uint16)
        np.testing.assert_array_equal(kept.data[:, 2:, 1:], counts[:, :-2, :-1])
        # So do those of the nearest pixel (Preferences, Nearest neighbor): they became decimals for nothing.
        nearest = AlignmentWorker(counts, 0, None, "phase", 10, interpolation_order=0)
        nearest.finished.connect(lambda moved, *_others: done.append(moved))
        with patch("pyathina.workers.align_stack_to_reference", lambda data, **_options: (data, by, matrices, ["translation"] * 3)):
            nearest.run()
        self.assertEqual(done[-1].dtype, np.uint16)
        self.assertEqual(drift.moved_as_saved(whole, matrices, [1, 1, 1], interpolation_order=0).data.dtype, np.uint16)

    def test_the_drift_of_whole_numbers(self) -> None:
        sample = 3 * series(1 + 0.4 * blobs(6), noise=0)
        counts = np.random.default_rng(2).poisson(np.clip(sample, 0, None)).astype(np.uint16)
        as_counts, as_decimals = (found(one, region="all") for one in (counts, counts.astype(np.float32)))
        np.testing.assert_array_equal(as_counts.shifts, as_decimals.shifts)
        np.testing.assert_array_equal(as_counts.stack.data, as_decimals.stack.data)
        self.assertEqual(found(counts, region="all", whole_pixels=True).stack.data.dtype, np.uint16)
        self.assertEqual(found(counts, region="all", interpolation_order=0).stack.data.dtype, np.uint16)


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

    def test_domains_that_the_reference_does_not_show(self) -> None:
        # A pre-edge layer shows the particles alone, a layer at the edge two
        # domains with them: these drew the shift along their contrast.
        side = 128
        for seed in range(3):
            rng = np.random.default_rng(seed)
            y, x = np.mgrid[: side + 32, : side + 32]
            sample = np.ones(y.shape)
            for _particle in range(55):
                size, depth, top, left = rng.uniform((1.5, 0.15, 5, 5), (4, 0.5, side + 27, side + 27))
                sample -= depth * np.exp(-((y - top) ** 2 + (x - left) ** 2) / (2 * size**2))
            sample = np.clip(sample, 0.2, None)
            domains = 1 + 0.18 * np.where(x < side / 2 + 16 + 4 * np.sin(y / 9), 1, -1)
            with_domains = series(sample * domains, light=uneven(side), noise=0.02, seed=seed)
            stack = np.concatenate([series(sample, light=uneven(side), noise=0.02, seed=seed)[:1], with_domains[1:]])
            for options in ({}, {"region": "all"}):
                with self.subTest(seed=seed, **options):
                    np.testing.assert_allclose(found(stack, **options).shifts, SHIFTS, atol=0.3)

    def test_small_structures_that_agree_are_not_overruled(self) -> None:
        # The particles alone gave the shift of the last layer as the whole
        # image did; a wider look, less certain, then moved it by 0.25 px.
        side = 128
        rng = np.random.default_rng(0)
        y, x = np.mgrid[: side + 32, : side + 32]
        sample = np.ones(y.shape)
        for _particle in range(55):
            size, depth, top, left = rng.uniform((1.5, 0.15, 5, 5), (4, 0.5, side + 27, side + 27))
            sample -= depth * np.exp(-((y - top) ** 2 + (x - left) ** 2) / (2 * size**2))
        sample = np.clip(sample, 0.2, None)
        domains = 1 + 0.18 * np.where(x < side / 2 + 16 + 4 * np.sin(y / 9), 1, -1)
        with_domains = series(sample * domains, light=uneven(side), noise=0.02, seed=0)
        stack = np.concatenate([series(sample, light=uneven(side), noise=0.02, seed=0)[:1], with_domains[1:]])
        np.testing.assert_allclose(found(stack, region="all").shifts[5], SHIFTS[5], atol=0.15)

    def test_domains_of_the_other_helicity_beside_particles(self) -> None:
        # The domains of every second layer are inverted, the particles are
        # not: these were looked for inverted, too, and so not found.
        for seed in (0, 1, 3):
            particles = 1 + 0.03 * blobs(2.5, seed=seed + 7)
            domains = 0.1 * gaussian_filter(np.sign(blobs(25, seed=seed + 5)), 1.0)
            stack = np.concatenate([
                series(particles * (1 + sign * domains), light=uneven(), noise=0.03, gain=0.017, shifts=[step], seed=index)
                for index, (sign, step) in enumerate(zip([1, -1, 1, -1, 1, -1], SHIFTS))
            ])
            with self.subTest(seed=seed):
                np.testing.assert_allclose(found(stack, region="all").shifts, SHIFTS, atol=0.25)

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
                self.assertRegex(result.models[5], "through layer|with its neighbours")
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
        self.assertIn("5 layers uncertain, may be wrong by a pixel or more (1, 2", result.summary())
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


class TurnsAboutTheMiddle(unittest.TestCase):
    def test_a_layer_that_only_turned_is_not_told_as_drifted(self) -> None:
        """The shift told was that of the corner: 9 pixels for a turn of 3
        degrees about the middle, and largest=5 refused it."""
        side = 256
        sample, middle = blobs(4.0, side), side / 2 - 0.5 + 16
        y, x = np.mgrid[:side, :side] + 16 - middle
        layers = []
        for degrees in (0.0, 3.0):
            cos, sin = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
            layers.append(map_coordinates(sample, [cos * y - sin * x + middle, sin * y + cos * x + middle], order=3))
        stack = ImageStack((1000 + 100 * np.stack(layers)).astype(np.float32), name="turned")
        done = drift.corrected(stack, method="Registration", allow=("rotation",), largest=5)
        self.assertLess(np.abs(done.middles).max(), 0.2)
        self.assertAlmostEqual(abs(float(done.turns[1])), 3.0, delta=0.1)
        self.assertRegex(done.summary(), r"^largest shift 0\.\d\d px \(layer \d\) in the middle of the image, largest turn (2\.9|3\.0)\d° \(layer 1\)$")
        # The shifts kept are those of the matrices, as before.
        np.testing.assert_allclose(done.shifts, done.stack.data_array.attrs["alignment_shifts"])
        # The record tells that a layer turned, also of 4D data: directions on it are not known then.
        self.assertTrue(turned_by_drift({"operation": "drift_correction", **done.details}))
        for allow in ("rotation",), ():
            four = drift.corrected(ImageStack(np.stack([stack.data] * 2), name="4D"), method="Registration", allow=allow, largest=20)
            self.assertEqual(turned_by_drift({"operation": "drift_correction", **four.details}), bool(allow))
        with self.assertRaises(drift.DriftTooLarge):
            drift.corrected(ImageStack(series(blobs(4.0))), method="Registration", allow=("rotation",), largest=3)


class TurnsStepByStep(unittest.TestCase):
    """Registration with Cumulative where one layer could only be shifted:
    its turn is not known, and the layers after it, measured on it, missed
    that turn too, without a word."""

    TURNS = np.deg2rad([0.0, 2.0, 3.0, 1.0])

    def corrected(self, impossible: set) -> tuple[list, list]:
        """The turns found in degrees, and the models, where a registration
        of the pairs of layers ``impossible`` fails."""
        sample = blobs(4.0, 64)[16:-16, 16:-16]
        layers = np.stack([sample + 100.0 * number for number in range(4)])

        def register(reference, moving, **_options):
            base, layer = (int(round(float(np.mean(image - sample)) / 100.0)) for image in (reference, moving))
            if (base, layer) in impossible:
                raise ValueError("no match")
            turn = self.TURNS[layer] - self.TURNS[base]
            matrix = np.eye(3)
            matrix[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
            return matrix, "euclidean", 1.0

        with patch("pyathina.processing.estimate_feature_transform", register):
            _moved, _shifts, transforms, models = align_stack_to_reference(
                layers, method="feature_registration", allow_rotation=True, reference_mode="frame_to_frame_cumulative",
            )
        return np.rad2deg(np.arctan2(transforms[:, 1, 0], transforms[:, 0, 0])).round(3).tolist(), models

    def test_the_layers_after_it_are_measured_on_the_last_one_turned(self) -> None:
        turns, models = self.corrected({(0, 1)})
        self.assertEqual(turns, [0.0, 0.0, 3.0, 1.0])
        self.assertEqual([drift_by_phase_correlation(model) for model in models], [False, True, False, False])
        self.assertFalse(any(drift_uncertain(model) for model in models), models)

    def test_measured_on_it_all_the_same_they_are_uncertain(self) -> None:
        found = [Measured(np.zeros(2), 1.0, 0.01, 1.0, 64), ValueError("no shift")]  # of layer 1, and of layer 2 on layer 0
        with patch("pyathina.processing.measured_shift", side_effect=found):
            turns, models = self.corrected({(0, 1), (0, 2), (0, 3)})
        self.assertEqual(turns, [0.0, 0.0, 1.0, -1.0])
        self.assertEqual([drift_uncertain(model) for model in models], [False, False, True, True], models)


if __name__ == "__main__":
    unittest.main()
