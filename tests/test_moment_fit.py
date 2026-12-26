"""Moment maps by a fit: made-up iron pixels with known moments, in light that
differs from pixel to pixel, come out with those moments, whatever the moments
of the reference region, and scatter as much as their errors say."""

from __future__ import annotations

import json
import unittest
from unittest import mock

import numpy as np

from pyathina import example_experiment as ex
from pyathina import moment_fit as mf
from pyathina import moment_maps as mm
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe

X = ex.FE_ENERGY
HOLES = ex.Truth.HOLES
SCALE = np.linspace(-1.0, 1.0, X.size)  # the energies, for the light


def settings(**changes) -> sr.SumRuleSettings:
    steps = ex.FE_STEPS.copy()
    steps.average = 2.0
    return sr.SumRuleSettings(**{"steps": steps, "holes": HOLES, **changes})


def iron(orbital=0.09, spin=1.98, domain=1.0, shift=0.0, white=1.0) -> tuple[np.ndarray, np.ndarray]:
    """μ+ and μ− with an edge step of 1 and these moments (as
    example_experiment.iron makes them)."""
    r = 2.0 * white * sum(area for _centre, _width, area in ex.FE_LINES)
    q = -3.0 * orbital * r / (4.0 * HOLES)
    p = (4.0 * q - spin * r / HOLES) / 6.0
    mean = xe.step_sum(X, ex.FE_STEPS) + white * sum(ex._gauss(X - shift, *line) for line in ex.FE_LINES)
    half = 0.5 * domain * (ex._gauss(X - shift, 707.9, 1.9, p) + ex._gauss(X - shift, 720.8, 2.3, q - p))
    return mean + half, mean - half


def light(offset, slope) -> np.ndarray:
    """What w2 is multiplied by: one over a straight line in energy."""
    return 1.0 / (1.0 + np.asarray(offset) + np.multiply.outer(SCALE, slope))


def stacks(pixels, background=4.8, counts=1000.0, offsets=0.0, slopes=0.0, rng=None):
    """Two stacks (energies × 1 × pixels) of (μ+, μ−) on a background (4.8
    edge steps are 80 % of the signal), with ``counts`` above the edge."""
    size = counts / (background + 1.0)
    plus, minus = (size * (background + np.array([pixel[k] for pixel in pixels]).T) for k in (0, 1))
    minus = minus * light(np.broadcast_to(offsets, len(pixels)), np.broadcast_to(slopes, len(pixels)))
    if rng is not None:
        plus, minus = (rng.poisson(values).astype(float) for values in (plus, minus))
    return plus[:, None, :], minus[:, None, :]


def reference(pair=None, background=4.8, counts=1000.0, offset=0.0, slope=0.0, **changes) -> mf.Reference:
    w1, w2 = stacks([pair or iron()], background, counts, offset, slope)
    return mf.Reference(X, w1[:, 0, 0], w2[:, 0, 0], settings(**changes), split=713.0)


OTHERS = {  # (orbital, spin) of the pixels, none of them only that of the reference
    "as the reference": (iron(), (0.09, 1.98)),
    "opposite": (iron(domain=-1.0), (-0.09, -1.98)),
    "tilted": (iron(domain=0.4), (0.036, 0.792)),
    "orbital x 3": (iron(orbital=0.27), (0.27, 1.98)),
    "half the spin": (iron(spin=0.99), (0.09, 0.99)),
    "none": (iron(domain=0.0), (0.0, 0.0)),
}


class MomentFitTests(unittest.TestCase):
    def setUp(self) -> None:
        fewer = mock.patch.object(mf, "REFERENCE_RUNS", 20)  # (quicker)
        fewer.start()
        self.addCleanup(fewer.stop)

    def test_known_moments_in_uneven_light(self) -> None:
        pixels, truth = zip(*OTHERS.values())
        offsets, slopes = [0.0, 0.05, -0.08, 0.03, 0.0, 0.08], [0.0, 0.05, 0.03, -0.05, 0.04, -0.02]
        for background in (4.8, 0.3, 0.05):
            w1, w2 = stacks(pixels, background, offsets=offsets, slopes=slopes)
            maps = mf.fit_moments(X, w1, w2, reference(background=background))
            with self.subTest(background=background):
                self.assertEqual(maps.light, "line")
                np.testing.assert_allclose(maps.orbital[0], [value[0] for value in truth], atol=1e-3)
                np.testing.assert_allclose(maps.spin[0], [value[1] for value in truth], atol=5e-3)
                self.assertEqual(maps.remarks(), [])
        # By integrals, that light makes moments of its own.
        integrals = mm.pixel_moments(X, *stacks(pixels, offsets=offsets, slopes=slopes), settings(), split=713.0)
        self.assertGreater(abs(integrals.spin[0, 1] + 1.98), 1.0)

    def test_the_scatter_is_what_the_errors_say(self) -> None:
        rng = np.random.default_rng(4)
        repeats = 400
        for background, counts in ((4.8, 300), (4.8, 1000), (4.8, 10000), (0.05, 300)):
            pixels = [pair for pair, _truth in OTHERS.values() for _ in range(repeats)]
            offsets, slopes = (rng.uniform(-size, size, len(pixels)) for size in (0.08, 0.05))
            w1, w2 = stacks(pixels, background, counts, offsets, slopes, rng)
            maps = mf.fit_moments(X, w1, w2, reference(background=background, counts=counts))
            for index, (name, (_pair, truth)) in enumerate(OTHERS.items()):
                part = slice(index * repeats, (index + 1) * repeats)
                for key, true in zip(("orbital", "spin"), truth):
                    values, errors = maps.get(key)[0, part], maps.get(f"{key}_error")[0, part]
                    told = np.sqrt(np.mean(errors**2))
                    with self.subTest(background=background, counts=counts, pixel=name, key=key):
                        self.assertLess(abs(np.mean(values) - true), 4.0 * told / np.sqrt(repeats) + 0.01 * abs(true))
                        self.assertTrue(0.85 < np.std(values) / told < 1.15, np.std(values) / told)
            jump = maps.jump[0]
            self.assertTrue(0.9 < np.std(jump) / np.mean(maps.get("jump_error")) < 1.1)
            self.assertEqual(maps.others, 0)

    def test_less_noise_than_the_integrals_and_the_same_mean(self) -> None:
        rng = np.random.default_rng(5)
        w1, w2 = stacks([iron()] * 1500, counts=10000.0, rng=rng)  # even light: the integrals are right
        fitted = mf.fit_moments(X, w1, w2, reference(counts=10000.0))
        integrals = mm.pixel_moments(X, w1, w2, settings(), split=713.0)
        for key, most in (("orbital", 0.03), ("spin", 0.05)):
            self.assertLess(3.0 * np.std(fitted.get(key)), np.std(integrals.get(key)))
            self.assertAlmostEqual(np.mean(fitted.get(key)), np.mean(integrals.get(key)), delta=most)

    def test_the_numbers_of_the_integrals_without_noise(self) -> None:
        w1, w2 = stacks([iron(), iron(domain=-1.0), iron(domain=0.3)])
        cases = (
            {}, {"swap": True}, {"match": False}, {"polarization": 0.8, "angle": 30.0}, {"spin_correction": 1.5},
            {"edge": "m45", "holes": 7.0}, {"line": (698.0, 703.0)}, {"line": (698.0, 703.0), "swap": True},
        )
        for changes in cases:
            fitted = mf.fit_moments(X, w1, w2, reference(**changes))
            integrals = mm.pixel_moments(X, w1, w2, settings(**changes), split=713.0)
            with self.subTest(changes=changes):
                for key in ("orbital", "spin", "ratio", "p", "q", "r", "jump"):
                    np.testing.assert_allclose(fitted.get(key), integrals.get(key), rtol=3e-3, atol=1e-3)

    def test_one_pixel_is_the_pixel_of_the_maps(self) -> None:
        rng = np.random.default_rng(6)
        w1, w2 = (values.reshape(X.size, 6, 8) for values in stacks([iron(), iron(domain=-0.5)] * 24, rng=rng))
        order = np.argsort(-X)  # falling energies
        w1, w2 = w1[order].astype(np.uint16), w2[order].astype(np.float32)
        w1[5] = w1[5].astype(np.uint16)
        w2[7] = np.nan  # a layer without values
        other = np.arange(698.0, 736.1, 0.4)
        w2_other = np.array([np.interp(other, X[::-1][order], w2[order[::-1], row, column])
                             for row in range(6) for column in range(8)]).T.reshape(-1, 6, 8)
        self.assertFalse(np.all(np.isfinite(w2_other)))
        w2_other = np.nan_to_num(w2_other, nan=900.0)
        cases = (
            ({}, w2, None, 1), ({"swap": True}, w2, None, 2), ({"line": (698.0, 703.0)}, w2, None, 1),
            ({"match": False}, w2_other, other, 2),
        )
        for changes, second, x2, binning in cases:
            maps = mf.fit_moments(X[order], w1, second, reference(**changes), x2=x2, binning=binning, leave_out=0.3)
            record = json.loads(json.dumps(mf.maps_record(maps, {"w1": "a", "w2": "b"})))
            for row, column in ((0, 0), (2, 3)):
                pixel = mf.fit_pixel(X[order], w1, second, row=row, column=column, x2=x2, **mf.from_record(record))
                with self.subTest(changes=changes, pixel=(row, column)):
                    self.assertTrue(pixel.kept)
                    for key in ("orbital", "spin", "ratio", "p", "q", "r", "jump"):
                        self.assertAlmostEqual(pixel.values[key], maps.get(key)[row, column], places=7)
                    for key in mf.ERROR_KEYS:
                        self.assertAlmostEqual(pixel.errors[key], maps.get(f"{key}_error")[row, column], places=7)
                    np.testing.assert_allclose(pixel.strengths, maps.strengths[:, row, column], rtol=1e-9)
                    # Set to 0 before the edge and to 1 above it, …
                    steps = settings().steps
                    levels = xe.levels_from_data(pixel.x, 0.5 * (pixel.w1 + pixel.w2), steps)
                    np.testing.assert_allclose(levels, [0.0, 1.0] if "line" not in changes else levels, atol=1e-9)
                    self.assertAlmostEqual(levels[1], 1.0, delta=0.15)
                    # … and the drawn difference is that of the drawn spectra.
                    sign = -1.0 if changes.get("swap") else 1.0
                    np.testing.assert_allclose(pixel.difference, sign * (pixel.w1 - pixel.w2), atol=1e-12)
                    self.assertLess(np.std(pixel.difference - pixel.fit), np.std(pixel.difference) + 1e-12)

    def test_pixels_that_mean_nothing_are_left_out(self) -> None:
        w1, w2 = stacks([iron()] * 9)
        w1[:, 0, 0] = np.nan
        w2[40, 0, 1] = np.nan  # at one energy
        w1[:, 0, 2] = 700.0  # dead
        w2[:, 0, 3] = 0.0
        w1[:, 0, 4], w2[:, 0, 4] = 1000.0 + SCALE, 1000.0 - SCALE  # no edge
        w1[:, 0, 5], w2[:, 0, 5] = 2000.0 - w1[:, 0, 5], 2000.0 - w2[:, 0, 5]  # a step down
        maps = mf.fit_moments(X, w1, w2, reference())
        self.assertEqual(maps.kept[0].tolist(), [False] * 6 + [True] * 3)
        for key in (*mf.ERROR_NAMES, "orbital", "spin", "ratio", "p", "q", "r"):
            self.assertTrue(np.isnan(maps.get(key)[0, :6]).all() and np.isfinite(maps.get(key)[0, 6:]).all(), key)
        self.assertLess(maps.jump[0, 5], 0.0)  # (the step itself is shown)
        with self.assertRaisesRegex(ValueError, "no value at some energy"):
            mf.fit_pixel(X, w1, w2, maps.reference, 0, 1)
        self.assertFalse(
            mf.fit_pixel(X, w1, w2, maps.reference, 0, 5, leave_out=0.2, median_step=maps.median_step).kept
        )

    def test_a_reference_without_dichroism_is_refused(self) -> None:
        rng = np.random.default_rng(8)
        w1, w2 = stacks([iron()] * 4)
        for pair in (iron(domain=0.0), iron(domain=0.01)):  # opposite domains cancel
            nothing = reference(pair)
            nothing.w1 = nothing.w1 + rng.normal(0.0, 1.0, X.size)
            nothing.w2 = nothing.w2 + rng.normal(0.0, 1.0, X.size)
            with self.assertRaisesRegex(ValueError, "no clear dichroism at L₃.*inside one domain"):
                mf.fit_moments(X, w1, w2, nothing)
        maps = mf.fit_moments(X, w1, w2, reference(iron(domain=0.1)))
        np.testing.assert_allclose(maps.spin, 1.98, rtol=5e-3)
        self.assertIn("opposite domains", maps.remarks()[0])

    def test_a_reference_in_uneven_light_of_its_own(self) -> None:
        w1, w2 = stacks([iron(), iron(domain=-1.0)], offsets=[0.0, -0.05])
        maps = mf.fit_moments(X, w1, w2, reference(offset=0.05, slope=0.05))
        np.testing.assert_allclose(maps.spin[0], [1.98, -1.98], rtol=5e-3)
        np.testing.assert_allclose(maps.orbital[0], [0.09, -0.09], atol=2e-3)
        self.assertGreater(abs(maps.window_moments["spin"] - 1.98), 1.0)
        self.assertIn("in the region of the reference, too", maps.remarks()[0])

    def test_light_that_a_straight_line_corrects_only_roughly_is_told(self) -> None:
        # w2 times a straight line with a slope of 5 %: w1 / w2 is one over a
        # line then, no line, and what is left (the square of the slope, of a
        # signal that is mostly background) made m_spin 16 % too low and m_orb
        # more than twice too high in every pixel, without a word.
        plus, minus = stacks([iron()] * 3)
        (ref1,), (ref2,) = (values[:, 0, :1].T for values in (plus, minus))
        line = 1.0 + 0.05 * SCALE
        maps = mf.fit_moments(
            X, plus, minus * line[:, None, None], mf.Reference(X, ref1, ref2 * line, settings(), split=713.0)
        )
        self.assertLess(maps.spin[0, 0], 0.9 * 1.98)  # (the straight line cannot do better)
        told = [remark for remark in maps.remarks() if "only roughly" in remark]
        self.assertEqual(len(told), 1, maps.remarks())
        # What is told is how wrong the moments are.
        self.assertAlmostEqual(maps.light_doubt["spin"], 1.98 - maps.spin[0, 0], delta=0.03)
        self.assertAlmostEqual(maps.light_doubt["orbital"], maps.orbital[0, 0] - 0.09, delta=0.02)
        self.assertIn(f"± {maps.light_doubt['spin']:.2g}", told[0])
        # Light with a slope of 1 %, or none: the line is enough, and nothing is said.
        for slope in (0.0, 0.01):
            line = 1.0 + slope * SCALE
            maps = mf.fit_moments(
                X, plus, minus * line[:, None, None], mf.Reference(X, ref1, ref2 * line, settings(), split=713.0)
            )
            np.testing.assert_allclose(maps.spin[0], 1.98, rtol=0.02)
            self.assertFalse([remark for remark in maps.remarks() if "only roughly" in remark])

    def test_a_small_region_does_not_make_the_moments_smaller(self) -> None:
        # The noise of the reference adds to the squares of its parts: with
        # it, the strengths came out too low.
        rng = np.random.default_rng(9)
        w1, w2 = stacks([iron()] * 3, background=0.3)
        found = []
        for _ in range(60):
            region = reference(background=0.3)
            region.w1 = rng.poisson(5.0 * region.w1) / 5.0
            region.w2 = rng.poisson(5.0 * region.w2) / 5.0
            maps = mf.fit_moments(X, w1, w2, region)
            found.append((maps.spin[0, 0], maps.strengths[0, 0, 0], maps.reference_error["spin"]))
        spin, first, told = np.array(found).T
        self.assertAlmostEqual(np.mean(first), 1.0, delta=0.03)
        self.assertAlmostEqual(np.mean(spin), 1.98, delta=0.1)
        self.assertTrue(0.75 < np.std(spin) / np.mean(told) < 1.25, np.std(spin) / np.mean(told))

    def test_a_background_taken_off_before(self) -> None:
        w1, w2 = stacks([iron(), iron(domain=-1.0), iron(domain=0.4)], background=0.0, offsets=[0.0, 0.05, -0.08])
        w2 = w2 + np.array([0.0, 30.0, -20.0])  # each with a level of its own
        maps = mf.fit_moments(X, w1, w2, reference(background=0.0))
        self.assertEqual(maps.light, "offset")
        np.testing.assert_allclose(maps.spin[0], [1.98, -1.98, 0.792], rtol=5e-3)
        self.assertIn("near 0 before the edge", maps.remarks()[0])
        self.assertIn("offset", mf.maps_record(maps, {})["light_of_w2"])

    def test_too_few_energies_for_a_line(self) -> None:
        inside = X >= 704.75
        changes = {"steps": xe.EdgeSteps(pre=704.9, edges=ex.FE_STEPS.edges, post=734.0, width=1.0, average=0.3)}
        w1, w2 = stacks([iron(), iron(domain=-1.0)], offsets=[0.0, 0.05])
        whole = reference(**changes)
        region = mf.Reference(X[inside], whole.w1[inside], whole.w2[inside], whole.settings, 713.0)
        maps = mf.fit_moments(X[inside], w1[inside], w2[inside], region)
        self.assertEqual(maps.light, "constant")
        self.assertAlmostEqual(maps.spin[0, 0], -maps.spin[0, 1], places=2)
        self.assertIn("constant", mf.maps_record(maps, {})["light_of_w2"])

    def test_pixels_of_another_shape_are_counted(self) -> None:
        rng = np.random.default_rng(10)
        pixels = [iron()] * 400 + [iron(domain=-1.0)] * 400
        for other in (iron(shift=1.0), iron(white=1.4)):
            w1, w2 = stacks(pixels + [other] * 200, counts=10000.0, rng=rng)
            maps = mf.fit_moments(X, w1, w2, reference(counts=10000.0))
            self.assertLess(np.count_nonzero(maps.other_shape[0, :800]), 10)
            self.assertGreater(np.count_nonzero(maps.other_shape[0, 800:]), 190)
            self.assertIn(f"In {maps.others} of 1000 pixels", maps.remarks()[0])
            self.assertEqual(mf.maps_record(maps, {})["pixels_of_another_shape"], maps.others)

    def test_the_noise_is_told_with_the_signal_or_without(self) -> None:
        rng = np.random.default_rng(11)
        w1, w2 = stacks([iron()] * 1500, background=0.3)
        flat = [values + rng.normal(0.0, 30.0, values.shape) for values in (w1, w2)]
        counted = [rng.poisson(values) for values in (w1, w2)]
        for noisy, growth in ((flat, 0.0), (counted, 1.0)):
            maps = mf.fit_moments(X, *noisy, reference(background=0.3))
            self.assertAlmostEqual(maps.reference.growth, growth, delta=0.15)
            for key in ("orbital", "spin"):
                self.assertAlmostEqual(np.std(maps.get(key)) / np.mean(maps.get(f"{key}_error")), 1.0, delta=0.1)

    def test_other_units_a_stop_and_bad_input(self) -> None:
        w1, w2 = stacks([iron(), iron(domain=-1.0)])
        maps = mf.fit_moments(X, w1, w2, reference())
        kilo = reference()
        steps = kilo.settings.steps
        kilo.settings.steps = xe.EdgeSteps(
            pre=steps.pre / 1e3, edges=tuple(edge / 1e3 for edge in steps.edges), post=steps.post / 1e3,
            width=steps.width / 1e3, average=steps.average / 1e3,
        )
        kilo.x, kilo.split = X / 1e3, 0.713
        kilo.w1, kilo.w2 = kilo.w1 * 1e-6, kilo.w2 * 1e-6
        again = mf.fit_moments(X / 1e3, w1 * 1e-6, w2 * 1e-6, kilo)
        np.testing.assert_allclose(again.spin, maps.spin, rtol=1e-6)
        done = []
        mf.fit_moments(X, w1, w2, reference(), progress=lambda *of: done.append(of))
        self.assertEqual(done[-1], (2, 2))
        with self.assertRaises(InterruptedError):
            mf.fit_moments(X, w1, w2, reference(), cancelled=lambda: True)
        with self.assertRaisesRegex(ValueError, "same size"):
            mf.fit_moments(X, w1, w2[:, :, :1], reference())
        with self.assertRaisesRegex(ValueError, "one energy per layer"):
            mf.fit_moments(X[:-1], w1, w2, reference())
        with self.assertRaisesRegex(ValueError, "outside the images"):
            mf.fit_pixel(X, w1, w2, reference(), 0, 2)
        self.assertIsNone(mf.from_record({"settings": sr.settings_record(settings())}))


if __name__ == "__main__":
    unittest.main()
