"""Moment maps by a fit: made-up iron pixels with known moments, in light that
differs from pixel to pixel, come out with those moments, whatever the moments
of the reference region, and scatter as much as their errors say."""

from __future__ import annotations

import json
import math
import unittest
from unittest import mock

import numpy as np
from scipy.interpolate import CubicSpline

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

    def test_an_image_lost_in_w2_alone(self) -> None:
        # A straight line stood for it: at the top of L₃ that is a dichroism,
        # of the same sign in both domains and without magnetism.
        coarse = np.arange(0, X.size, 2)  # steps of 0.5 eV
        x = X[coarse]
        w1, w2 = (stack[coarse] for stack in stacks([iron(), iron(domain=0.0), iron(domain=-1.0)]))
        lost = int(np.argmin(np.abs(x - 708.0)))
        rest = np.delete(np.arange(x.size), lost)
        for method in ("fitted", "integrated"):
            maps = []
            for stack1, x1, x2 in ((w1[rest], x[rest], None), (w1, x, x[rest])):
                spectra = sr.common_grid(x1, stack1[:, 0, 0], x[rest], w2[rest, 0, 0])
                if method == "fitted":
                    fitted_with = mf.Reference(*spectra, settings(), split=713.0)
                    maps.append(mf.fit_moments(x1, stack1, w2[rest], fitted_with, x2=x2))
                else:
                    maps.append(mm.pixel_moments(x1, stack1, w2[rest], settings(), split=713.0, x2=x2))
            with self.subTest(method=method):
                self.assertAlmostEqual(maps[1].orbital[0, 1], 0.0, places=6)
                self.assertAlmostEqual(maps[1].orbital[0, 2], -maps[1].orbital[0, 0], places=6)
                for key in ("orbital", "spin", "jump"):
                    np.testing.assert_allclose(maps[1].get(key), maps[0].get(key), rtol=1e-9, atol=1e-9)

    def test_a_layer_of_w2_that_no_energy_uses(self) -> None:
        # One pixel missing in an image beyond the energies of w1 left that pixel empty.
        w1, w2 = (stack.reshape(X.size, 2, 2) for stack in stacks([iron()] * 4))
        for beside in (0.0, 0.05):
            x2, longer = np.r_[X + beside, X[-1] + 5.0], np.concatenate([w2, w2[-1:]])
            truth = mf.fit_moments(X, w1, longer, reference(), x2=x2)
            longer[-1, 0, 0] = np.nan
            maps = mf.fit_moments(X, w1, longer, reference(), x2=x2)
            np.testing.assert_array_equal(maps.spin, truth.spin)
            self.assertTrue(maps.kept.all())
            binned = mf.fit_moments(X, w1, longer, reference(), x2=x2, binning=2)
            self.assertEqual((binned.changing, binned.unpaired), (0, 0))

    def test_the_errors_of_bins_of_more_and_fewer_pixels(self) -> None:
        # One camera pixel of four under the peaks: the ± was 30 % too small there (and too large elsewhere).
        count = 400
        clean = stacks([iron()] * (4 * count), counts=1000.0)
        peaks = (np.abs(X - 708.0) < 2.0) | (np.abs(X - 721.0) < 2.0)
        for missing in (peaks, ~peaks):
            rng = np.random.default_rng(16)
            pair = [rng.poisson(stack).astype(float).reshape(X.size, 2, 2 * count) for stack in clean]
            for stack in pair:
                stack[missing, 1] = np.nan
                stack[missing, 0, 1::2] = np.nan
            maps = mf.fit_moments(X, *pair, reference(counts=1000.0), binning=2)
            self.assertEqual((maps.changing, maps.unpaired), (count, 0))
            self.assertEqual(mf.maps_record(maps, {})["pixels_of_changing_camera_pixels"], count)
            self.assertNotIn("camera pixels", " ".join(maps.remarks()))  # (no message box for it)
            self.assertLess(maps.others, 0.02 * count)
            for key in ("orbital", "spin"):
                told = math.sqrt(np.mean(maps.errors[key] ** 2))
                self.assertAlmostEqual(told / np.std(maps.get(key), ddof=1), 1.0, delta=0.12)
            one = mf.fit_pixel(X, *pair, maps.reference, 0, 5, binning=2)
            self.assertAlmostEqual(one.errors["spin"], maps.errors["spin"][0, 5], places=12)

    def test_w2_measured_beside_the_energies_of_w1(self) -> None:
        # Interpolated, w2 is rounded and w1 was not: the same difference in
        # every pixel, which came out as an orbital moment of up to −0.05
        # without magnetism, and twice as large in one domain as in the other.
        domains = (1.0, 0.0, -1.0)

        def spectra(x, sign):
            pairs = [iron(orbital=0.09, domain=domain) for domain in domains]
            fine = np.array([pair[0] if sign > 0 else pair[1] for pair in pairs]).T
            smooth = CubicSpline(X, fine)(x)
            return 200.0 * (4.8 + smooth)[:, None, :]

        for step, beside, step2 in ((0.5, 0.05, 0.5), (0.5, 0.1, 0.5), (0.5, 0.25, 0.5), (0.25, 0.1, 0.5), (0.5, 0.1, 0.25)):
            x, x2 = np.arange(698.5, 735.6, step), np.arange(698.0, 736.0, step2) + beside
            w1, w2 = spectra(x, 1), spectra(x2, -1)
            shown = sr.common_grid(x, w1[:, 0, 0], x2, w2[:, 0, 0])
            maps = mf.fit_moments(x, w1, w2, mf.Reference(*shown, settings(), split=713.0), x2=x2)
            with self.subTest(step=step, beside=beside, step2=step2):
                np.testing.assert_allclose(maps.orbital[0], [0.09, 0.0, -0.09], atol=0.012)
                np.testing.assert_allclose(maps.spin[0], [1.98, 0.0, -1.98], atol=0.04)

    def test_the_errors_with_w2_beside_w1(self) -> None:
        rng = np.random.default_rng(8)
        even, odd = np.arange(0, X.size, 2), np.arange(1, X.size, 2)  # w2 half a step beside
        w1, w2 = stacks([iron()] * 1500, counts=4000.0, rng=rng)
        true1, true2 = stacks([iron()], counts=4000.0)
        shown = sr.common_grid(X[even], true1[even, 0, 0], X[odd], true2[odd, 0, 0])
        maps = mf.fit_moments(X[even], w1[even], w2[odd], mf.Reference(*shown, settings(), 713.0), x2=X[odd])
        for key in ("orbital", "spin"):
            told = np.sqrt(np.mean(maps.get(f"{key}_error") ** 2))
            self.assertTrue(0.88 < np.std(maps.get(key)) / told < 1.12, np.std(maps.get(key)) / told)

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

    def test_islands_on_a_substrate(self) -> None:
        # Two pixels in three have no iron, and the light falls by 3 %: the
        # iron was left out, and the substrate kept.
        rng = np.random.default_rng(12)
        nothing = (np.zeros(X.size), np.zeros(X.size))
        w1, w2 = stacks([iron(), nothing, nothing] * 200, counts=3000.0)
        fall = np.linspace(1.0, 0.97, X.size)[:, None, None]
        w1, w2 = (rng.poisson(stack * fall).astype(float) for stack in (w1, w2))
        shown = mf.Reference(X, w1[:, 0, ::3].mean(axis=1), w2[:, 0, ::3].mean(axis=1), settings(), split=713.0)
        step = sr.analyse(X, shown.w1, shown.w2, settings()).jump
        for maps in (
            mf.fit_moments(X, w1, w2, shown),
            mm.pixel_moments(X, w1, w2, settings(), split=713.0, step=step),
        ):
            np.testing.assert_array_equal(maps.kept[0], np.tile([True, False, False], 200))
        # On a film that covers the image it is the median, as ever.
        self.assertEqual(mm.usual_step([1.0, 3.0, np.nan, 2.0], 1.8), 2.0)
        self.assertEqual(mm.usual_step([1.0, -3.0, -2.0], None), -2.0)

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

    def test_a_small_particle_of_another_shape_in_a_large_image(self) -> None:
        # 81 pixels, nearly all of another shape, were fewer than chance can
        # make in the whole image, and nothing was said.
        rng = np.random.default_rng(1)
        side, size = 144, 40000.0 / 5.8
        even, other = iron(), iron(spin=0.66, shift=1.0, white=1.5)
        particle = np.zeros((side, side), dtype=bool)
        particle[40:49, 50:59] = True
        w1, w2 = (
            rng.poisson(size * (4.8 + np.where(particle, other[k][::2, None, None], even[k][::2, None, None])))
            for k in (0, 1)
        )
        shown = mf.Reference(X[::2], *(size * (4.8 + mu[::2]) for mu in even), settings(), split=713.0)
        maps = mf.fit_moments(X[::2], w1, w2, shown)
        self.assertGreater(np.mean(maps.other_shape[particle]), 0.7)
        self.assertGreaterEqual(maps.others, 50)
        self.assertLessEqual(maps.others, np.count_nonzero(maps.other_shape))
        self.assertIn("another oxidation state", " ".join(maps.remarks()))
        # As many of them scattered over the image are chance.
        maps.other_shape = rng.permutation(maps.other_shape.ravel()).reshape(side, side)
        self.assertEqual(maps.others, 0)

    def film_with_a_pit(self, beside=0.0, pattern=0.0):
        """w1, w2 and the reference of a film in one domain with a pit that
        holds 20 % of the iron; w2 lies ``beside`` w1. ``pattern``: a pattern
        of the camera, elsewhere in w2 than in w1 after the drift correction."""
        rng = np.random.default_rng(3)
        rows, columns = np.mgrid[0:48, 0:48].astype(float)
        camera = rng.normal(0.0, 1.0, (48, 50))
        stacks_of = []
        for sign, shift in ((0, 0.0), (1, beside)):
            inside = [0.5 * (1.0 + np.tanh(10.0 - np.abs(at))) for at in (columns - shift - 24.0, rows - 24.0)]
            film = 1.0 - 0.8 * inside[0] * inside[1]
            here = 1.0 + pattern * camera[:, 2 * sign : 48 + 2 * sign]
            stacks_of.append(rng.poisson(3500.0 * here * (4.8 + film * iron()[sign][::2, None, None])))
        shown = [stack[:, 2:10].mean(axis=(1, 2)) for stack in stacks_of]
        return (*stacks_of, mf.Reference(X[::2], *shown, settings(), split=713.0))

    def test_w2_that_lies_beside_w1_is_told(self) -> None:
        # At 0.3 pixels the left rim of the pit had an m_orb of 0.5, the right
        # one −0.3, and nothing was said.
        for beside, pattern, told in ((0.0, 0.0, False), (0.3, 0.0, True), (0.0, 0.02, False), (0.5, 0.01, True)):
            w1, w2, shown = self.film_with_a_pit(beside, pattern)
            maps = mf.fit_moments(X[::2], w1, w2, shown)
            with self.subTest(beside=beside, pattern=pattern):
                self.assertEqual("pixels beside w1" in " ".join(maps.remarks()), told)
                self.assertAlmostEqual(maps.apart, beside, delta=0.1)
        # In pixels of the images, also where the maps have larger ones (it
        # said 0.6 pixels for 2 with a binning of 4, and nothing for 0.3).
        for beside, binning in ((0.0, 2), (0.0, 4), (0.3, 4), (2.0, 2), (2.0, 4)):
            w1, w2, shown = self.film_with_a_pit(beside)
            maps = mf.fit_moments(X[::2], w1, w2, shown, binning=binning)
            with self.subTest(beside=beside, binning=binning):
                self.assertEqual("pixels beside w1" in " ".join(maps.remarks()), beside > 0.0)
                self.assertAlmostEqual(maps.apart, beside, delta=0.1 + 0.25 * beside)
        # An even film with the pattern alone has nothing that could tell.
        self.assertEqual(mf._pixels_apart(np.ones((20, 20)), np.ones((20, 20))), 0.0)

    def test_a_rim_moved_by_the_drift_correction_is_not_taken_for_the_sample(self) -> None:
        # The sample lies right and the rim of the field of view 2 pixels
        # beside (the drift correction moved it): the message said without a
        # doubt that w2 lay beside w1, and to correct the drift.
        w1, w2, shown = self.film_with_a_pit()
        rows, columns = np.mgrid[0:48, 0:48].astype(float)
        for stack, moved in ((w1, 0.0), (w2, 2.0)):
            away = np.hypot(rows - 24.0, columns - 24.0 - moved)
            stack[:] = stack * (0.02 + 0.49 * (1.0 - np.tanh((away - 22.0) / 2.0)))
        maps = mf.fit_moments(X[::2], w1, w2, shown)
        said = " ".join(maps.remarks())
        self.assertGreater(maps.apart, 1.0)
        self.assertIn("rim of the field of view", said)
        self.assertNotIn("at the edges of the sample", said)

    def test_the_dark_level_of_the_camera_is_named(self) -> None:
        # With another exposure of w2 the light is no line in energy then: the
        # message said that the window, which was right, was wrong.
        domains = [iron(), iron(domain=0.0), iron(domain=-1.0)]
        for dark, exposure in ((100.0, 0.8), (100.0, 0.5), (0.0, 0.5), (100.0, 1.0)):
            w1, w2 = stacks(domains, background=1.0, counts=4000.0)
            w1, w2 = w1 + dark, w2 * exposure + dark
            maps = mf.fit_moments(X, w1, w2, mf.Reference(X, w1[:, 0, 0], w2[:, 0, 0], settings(), split=713.0))
            said = " ".join(maps.remarks())
            with self.subTest(dark=dark, exposure=exposure):
                if dark and exposure != 1.0:
                    self.assertAlmostEqual(maps.window_moments["orbital"], 0.09, delta=0.005)
                    self.assertIn("take the dark level off w1 and w2 first", said)
                    self.assertNotIn("with it corrected", said)
                else:
                    self.assertEqual(said, "")

    def test_light_that_changes_m_orb_alone_is_told(self) -> None:
        # 0.4 % over the energies: m_spin is 3 % off, m_orb nearly by half.
        shown = reference(background=1.0, counts=1e5, slope=0.002)
        maps = mf.fit_moments(X, *stacks([iron()], 1.0, 1e5, slopes=0.002), shown)
        self.assertLess(abs(maps.window_moments["spin"] - maps.reference_moments["spin"]), 0.08)
        (said,) = maps.remarks()
        self.assertIn("m_orb 0.09, not", said)

    def test_a_reference_too_noisy_for_its_own_error(self) -> None:
        # Nearly all noisy copies of it are refused: no ±, and nothing was said.
        noisy1, noisy2 = stacks([iron()], counts=20000.0, rng=np.random.default_rng(7))
        shown = mf.Reference(X, noisy1[:, 0, 0], noisy2[:, 0, 0], settings(), split=713.0)
        maps = mf.fit_moments(X, *stacks([iron()] * 4, counts=20000.0), shown)
        self.assertLess(maps.reference_moments["spin"], 1.4)  # (1.98)
        self.assertEqual(maps.reference_error, {})
        self.assertIn("so noisy that its own ± cannot be told", " ".join(maps.remarks()))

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

    def test_the_growth_of_the_noise_with_w2_beside_w1(self) -> None:
        # Interpolated between fine steps, w2 keeps less of its noise than
        # between coarse ones: that was taken for noise that does not grow
        # with the signal, and right pixels for those of another shape. With
        # w2 in coarser steps the errors came out 20 % too large.
        rng = np.random.default_rng(3)
        fine = np.concatenate([np.arange(684.0, 703.0), np.arange(703.0, 728.0, 0.25), np.arange(728.0, 750.0)])
        even = np.arange(685.0, 748.0, 0.5)
        pure = xe.EdgeSteps(pre=690.0, edges=(707.0, 720.0), post=745.0, width=1.0, average=1.0)

        def spectrum(x, sign):  # an edge step and the lines of iron, on a level of 1
            half = 0.5 * sign * (ex._gauss(x, 707.9, 1.9, -2.5) + ex._gauss(x, 720.8, 2.3, 1.6))
            return 300.0 * (1.0 + xe.step_sum(x, pure) + sum(ex._gauss(x, *line) for line in ex.FE_LINES) + half)

        for name, x, x2 in (("beside", fine, fine + 0.125), ("coarser", even, fine)):
            levels = spectrum(x, 1.0), spectrum(x2, -1.0)
            for growth in (0.0, 1.0):
                w1, w2 = (
                    level[:, None, None]
                    + np.sqrt(300.0 * (level / 300.0) ** growth)[:, None, None] * rng.normal(size=(level.size, 1, 1500))
                    for level in levels
                )
                shown = sr.common_grid(x, w1.mean(axis=(1, 2)), x2, w2.mean(axis=(1, 2)))
                found = mf.fit_moments(x, w1, w2, mf.Reference(*shown, settings(steps=pure), 714.0), x2=x2)
                with self.subTest(name, growth=growth):
                    self.assertAlmostEqual(found.reference.growth, growth, delta=0.2)
                    self.assertEqual(found.others, 0)
                    told = np.std(found.spin) / np.median(found.errors["spin"])
                    self.assertAlmostEqual(told, 1.0, delta=0.12)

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
