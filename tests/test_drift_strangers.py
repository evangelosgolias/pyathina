"""Drift correction: what is no part of the sample, cosmic rays, hot pixels and the camera, must not lead it. (Apart from
test_drift_structure, whose helpers it uses: together they take too long for one file on a slow computer.)"""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.special import erf

from pyathina.models import ImageStack
from pyathina.processing import estimate_ecc_transform, estimate_feature_transform
from pyathina.shift_measurement import Region, measure_shift, single_spikes
from tests.test_drift_structure import SHIFTS, SIDE, blobs, found, series, uneven


class StrangersTests(unittest.TestCase):
    def test_a_large_series_as_from_the_microscope(self) -> None:
        # Two sizes of structure of 2 and 3 %, the noise of its photons.
        side = 512
        sample = 1 + 0.03 * blobs(6, side) + 0.02 * blobs(20, side, 5)
        shifts = np.array([(0, 0), (1.2, -0.4), (2.3, -2.1), (-3.1, -2.4)])
        for name, light, gain in (("light", uneven(side), 0.0), ("gain", 1.0, 0.017), ("both", uneven(side), 0.017)):
            stack = series(sample, light=light, gain=gain, noise=0.09, shifts=shifts)
            for method in ("Correlation", "Phase"):
                with self.subTest(name, method=method):
                    np.testing.assert_allclose(found(stack, method=method).shifts, shifts, atol=0.3)

    def test_hot_pixels_dead_lines_and_cosmic_rays(self) -> None:
        # One pixel of a hundred times the brightness was stronger than all else.
        clean = series(1 + 0.1 * blobs(6), noise=0.04)
        rng = np.random.default_rng(12)
        rows, cols, times = rng.integers(0, SIDE, 25), rng.integers(0, SIDE, 25), rng.uniform(5, 60, 25)
        hot, lines, rays = clean.copy(), clean.copy(), clean.copy()
        hot[:, rows, cols] *= times
        hot[:, rows[:5], (cols[:5] + 1) % SIDE] *= 20  # some side by side
        lines[:, :, 85] = 0
        lines[:, 140] *= 4
        for layer in rays:
            layer[rng.integers(0, SIDE, 25), rng.integers(0, SIDE, 25)] *= times
        for name, stack in (("hot", hot), ("lines", lines), ("rays", rays)):
            for options in ({"region": "all"}, {}, {"reference": ImageStack(stack[:1], name="r")}):
                with self.subTest(name, options=list(options)):
                    result = found(stack, **options)
                    np.testing.assert_allclose(result.shifts, SHIFTS, atol=0.25)
                    # They leave the measurement only, not the image.
                    self.assertEqual(float(result.stack.data[0].max()), float(stack[0].max()))

    def test_a_cosmic_ray_of_some_pixels(self) -> None:
        # The layer was laid on the ray, by the distance of the two rays.
        clean = series(1 + 0.05 * blobs(6), light=uneven(), gain=0.017, noise=0.03)
        for rows, cols in ((2, 3), (2, 6)):
            stack = clean[:4].copy()
            stack[0, 100 : 100 + rows, 100 : 100 + cols] = 15000
            stack[3, 106 : 106 + rows, 109 : 109 + cols] = 15000
            for options in ({"region": "all"}, {}, {"region": "all", "method": "Phase"}, {"method": "Registration"}, {"method": "Feature"}):
                with self.subTest(rows=rows, cols=cols, **options):
                    result = found(stack, **options)
                    np.testing.assert_allclose(result.shifts, SHIFTS[:4], atol=0.4)
                    self.assertEqual(float(result.stack.data[0].max()), 15000)

        # A registration that may turn the layer looks at the images itself.
        stack = clean.copy()
        stack[0, 100:102, 100:103] = stack[3, 106:108, 109:112] = 15000
        for estimate in (estimate_ecc_transform, estimate_feature_transform):
            with self.subTest(estimate.__name__):
                matrix, _model, _score = estimate(stack[0], stack[3], allow_rotation=True, allow_scale=False)
                middle = matrix[:2, :2] @ (128, 128) + matrix[:2, 2] - 128
                np.testing.assert_allclose(-middle[::-1], SHIFTS[3], atol=0.4)
                self.assertLess(abs(matrix[1, 0]), 0.003)

    def test_a_larger_cosmic_ray_or_a_track(self) -> None:
        # Of more than 12 pixels, or as thick as the median around it is wide.
        clean = series(1 + 0.05 * blobs(6), light=uneven(), gain=0.017, noise=0.03)[:4]
        shapes = {
            "4 x 4": np.ones((4, 4), bool), "5 x 5": np.ones((5, 5), bool), "2 x 10": np.ones((2, 10), bool),
            "1 x 15": np.ones((1, 15), bool), "diagonal": np.eye(14, dtype=bool), "wide diagonal": np.eye(14, dtype=bool) | np.eye(14, k=1, dtype=bool),
        }
        for name, shape in shapes.items():
            stack = clean.copy()
            for layer, y, x in ((0, 100, 100), (3, 106, 109)):
                stack[layer, y : y + shape.shape[0], x : x + shape.shape[1]][shape] = 15000
            for options in ({"region": "all"}, {}, {"method": "Registration"}):
                with self.subTest(name, **options):
                    np.testing.assert_allclose(found(stack, **options).shifts, SHIFTS[:4], atol=0.4)

    def test_the_only_particle_under_wide_patches_of_light(self) -> None:
        # The regions of Auto left it out as a ray, 2 to 6 pixels wrong, and
        # nothing was said; what the optics spread over more is none.
        shifts = np.array([(0, 0), (2, -1), (-3, 4), (5, 2)])
        yy, xx = np.mgrid[:SIDE, :SIDE]
        light = 1 + 0.05 * np.sin(yy / 17 + 1) * np.cos(xx / 23)
        for rows, cols, soft in ((3, 4, 0.0), (5, 5, 0.0), (5, 5, 0.8), (2, 15, 0.8)):
            sample = np.zeros((SIDE + 32,) * 2)
            sample[135 : 135 + rows, 141 : 141 + cols] = 5
            sample = 1 + (gaussian_filter(sample, soft) if soft else sample)
            rng = np.random.default_rng(1)
            stack = np.stack([np.roll(sample, tuple(-step), (0, 1))[16:-16, 16:-16] * light for step in shifts])
            stack = (1000 * stack + 20 * rng.normal(size=stack.shape)).astype(np.float32)
            with self.subTest(rows=rows, cols=cols, soft=soft):
                result = found(stack)
                if soft:
                    np.testing.assert_allclose(result.shifts, shifts, atol=0.4)
                    self.assertFalse(result.details.get("uncertain_layers"))
                else:
                    self.assertEqual(result.details.get("uncertain_layers"), [1, 2, 3])

    def test_the_only_particle_over_what_stands_still(self) -> None:
        # Taken for a cosmic ray it left the patchy light alone: no drift, and
        # not a word.
        shifts = np.array([(0, 0), (2, -1), (-3, 4), (5, 2)])
        light = 1 + 0.05 * blobs(8)[16:-16, 16:-16]
        sample = np.ones((SIDE + 32,) * 2)
        sample[120:122, 150:153] = 21
        rng = np.random.default_rng(3)
        stack = np.stack([np.roll(sample, tuple(-step), (0, 1))[16:-16, 16:-16] * light for step in shifts])
        stack = (1000 * stack + 10 * rng.normal(size=stack.shape)).astype(np.float32)
        for options in ({"region": "all"}, {"region": "all", "method": "Phase"}, {"method": "Registration"}):
            with self.subTest(**options):
                result = found(stack, **options)
                np.testing.assert_allclose(result.shifts, shifts, atol=0.1)
                self.assertEqual(result.details["uncertain_layers"], [1, 2, 3])
        self.assertEqual(found(stack).details["uncertain_layers"], [1, 2, 3])
        # Two rays, far apart, are no particle: the sample gives the shift.
        still = series(1 + 0.05 * blobs(6), noise=0.03, shifts=np.zeros((2, 2)))
        still[0, 30:32, 40:43] = still[1, 200:202, 190:193] = 15000
        np.testing.assert_allclose(found(still, region="all").shifts, 0, atol=0.1)

    def test_particles_that_come_and_go_do_not_fill_the_memory(self) -> None:
        # A region of the reference was kept for every set of them.
        places = [(40, 50), (60, 180), (90, 90), (120, 200), (150, 60), (180, 140), (210, 210)]
        stack = series(1 + 0.05 * blobs(6), noise=0.03, shifts=np.array([(0, 0)] + [(2, -3)] * 7))
        for index, layer in enumerate(stack):
            for number, (y, x) in enumerate(places, 1):
                if not index or number != index:  # one is missing in each
                    dy, dx = (2, -3) if index else (0, 0)
                    layer[y - dy : y - dy + 2, x - dx : x - dx + 3] = 15000
        region = Region.of(stack[0], (0, 0, SIDE, SIDE))
        for layer in stack[1:]:
            np.testing.assert_allclose(measure_shift(region, layer).shift, (2, -3), atol=0.2)
        kept = [key for key in region.kept if key[0] == "without"]
        self.assertGreater(len(kept), 1)
        self.assertLessEqual(len(kept), 4)

    def test_small_sharp_particles_are_no_cosmic_rays(self) -> None:
        # They move together, whatever a ray does.
        shifts = np.array([(0, 0), (2, -1), (-3, 4), (5, 2)])
        for count, soft in ((3, 0.0), (3, 0.7), (12, 0.0), (12, 0.7)):
            rng = np.random.default_rng(3)
            sample = np.zeros((SIDE + 32,) * 2)
            for y, x in rng.integers(40, SIDE - 10, size=(count, 2)):
                sample[y : y + 2, x : x + 2] = 20
            sample = 1 + (gaussian_filter(sample, soft) if soft else sample)
            stack = np.stack([np.roll(sample, tuple(-step), (0, 1))[16:-16, 16:-16] for step in shifts])
            stack = (1000 * stack + 30 * rng.normal(size=stack.shape)).astype(np.float32)
            stack[2, 30:32, 40:43] = 20000  # and one ray
            for method in ("Correlation", "Phase"):
                with self.subTest(count=count, soft=soft, method=method):
                    result = found(stack, region="all", method=method)
                    np.testing.assert_allclose(result.shifts, shifts, atol=0.1)

    def test_the_only_particle_moves_as_the_sample_does(self) -> None:
        # 2 x 2 pixels, spread by the optics over those beside them. Taken for
        # a ray it was left out: on weak domains the shifts were 0.3 to 0.5 px
        # off, not 0.1; and where it lay otherwise on the pixels, and was no
        # more as sharp, out of the reference alone: in a region around it, on
        # even ground, a layer came 3.9 px wrong and nothing was said.
        side, drifts = 200, np.array([(0, 0), (1.3, -0.7), (2.6, 0.4), (3.2, 2.1)])
        field = gaussian_filter(np.random.default_rng(1).standard_normal((side + 80,) * 2), 9)
        domains = gaussian_filter(np.tanh(4 * field / field.std()), 1.0)
        yy, xx = np.mgrid[:side, :side]
        light = 1 - 0.3 * (np.hypot(yy - 99.5, xx - 99.5) / 100) ** 2 + 0.15 * (xx - 99.5) / side

        def lit(at: np.ndarray, start: float) -> np.ndarray:
            return 0.5 * (erf((at - start) / 0.5**0.5) - erf((at - start - 2) / 0.5**0.5))

        for contrast in (0.03, 0.0):
            rng = np.random.default_rng(101)
            gain = 1 + 0.02 * rng.standard_normal((side, side))
            hot = rng.integers(0, side, 10), rng.integers(0, side, 10)
            stack = np.empty((len(drifts), side, side), np.float32)
            for layer, (dy, dx) in zip(stack, drifts):
                sample = contrast * nd_shift(domains, (dy, dx), order=3, mode="nearest")[40:-40, 40:-40]
                sample = sample + 8 * lit(yy, 87.5 + dy) * lit(xx, 96.5 + dx)
                layer[:] = rng.poisson(2000 * light * (1 + sample) * gain + 100)
                layer[hot] = 65535
            for options in ({"region": "all"}, {"region": (60, 50, 96, 96)}, {}, {"region": "all", "method": "Phase"}):
                with self.subTest(contrast=contrast, **options):
                    np.testing.assert_allclose(found(stack, **options).shifts, -drifts, atol=0.2)

    def test_hot_pixels_in_a_small_field_of_view_over_nothing(self) -> None:
        # The noise was taken from all of the image, most of it exactly 0: no
        # pixel stood out of it, and the hot ones gave no drift at all.
        y, x = np.mgrid[:SIDE, :SIDE] - SIDE / 2
        stack = series(1 + 0.05 * blobs(6), light=uneven(), gain=0.017, noise=0.03)[:4]
        stack[:, np.hypot(y, x) > 0.37 * SIDE] = 0
        rng = np.random.default_rng(8)
        stack[:, rng.integers(0, SIDE, 60), rng.integers(0, SIDE, 60)] = 65535
        for method in ("Correlation", "Phase", "Registration", "Feature"):
            with self.subTest(method):
                np.testing.assert_allclose(found(stack, method=method, region="all").shifts, SHIFTS[:4], atol=0.4)
        # Of single counts most are 0 everywhere: none stands out.
        counts = rng.poisson(0.05, (SIDE, SIDE)).astype(np.float32)
        self.assertEqual(len(single_spikes(counts)[0]), 0)


if __name__ == "__main__":
    unittest.main()
