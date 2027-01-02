"""Numbers worked out a second way: edge points, XMCD sum rules, moment maps.

Each expectation is made here, by hand or from the definition, not with the
code it checks; the input is such that a wrong sign, end, step or default
shows: uneven and falling energies, points between the samples, offsets."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import nnls
from skimage.measure import points_in_poly

from pyathina import analysis
from pyathina import angle_histogram as ah
from pyathina import arrow_map as am
from pyathina import band_sharpen
from pyathina import color_wheel
from pyathina import complex_data
from pyathina import domain_polar as dp
from pyathina import fft_filter
from pyathina import image_operations
from pyathina import k_conversion
from pyathina import measurement_marks
from pyathina import moment_maps as mm
from pyathina import peak_fit as pf
from pyathina import processing
from pyathina import rgb_composite
from pyathina import slice_profiles
from pyathina import stxm
from pyathina import stxm_fit
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina import xmld
from pyathina import xmld_angle
from pyathina.chunks import reduce_chunks
from pyathina.models import ImageStack, scanned_oppositely
from pyathina.stxm import match_i0_spectrum
from pyathina.region_operations import format_region_statistics, partition_pixels, region_statistics
from pyathina.shift_measurement import Measured
from pyathina.xmcd import (
    _affine_matrix_from_point_pairs,
    _segment_domain_image,
    _warp_image_with_affine,
    calculate_averaged_xmcd,
    calculate_image_expression_stack,
    calculate_xmcd_stack,
    segment_domains,
    split_stack_xmcd_indices,
)
from tests.qt_cleanup import dispose


def bump(x, centre, fwhm, height):
    return height * np.exp(-4.0 * math.log(2.0) * ((np.asarray(x) - centre) / fwhm) ** 2)


def rise(x, centre, width):
    return 0.5 + np.arctan(2.0 * (np.asarray(x) - centre) / width) / math.pi


def uneven_energies(low: float, high: float, step: float, jitter: float, seed: int = 0) -> np.ndarray:
    """Energies as read back: up to ``jitter`` beside their even places."""
    even = np.arange(low, high, step)
    return even + np.random.default_rng(seed).uniform(-jitter, jitter, even.size)


def image(values, x=None, y=None, z=None, name="w", units=("eV", "µm", "µm")) -> ImageStack:
    """Images (layers, rows, columns) on the axes given (else by number)."""
    values = np.asarray(values)
    axes = {"z": z, "y": y, "x": x}
    coords = {
        axis: xr.DataArray(
            np.arange(size, dtype=float) if axes[axis] is None else np.asarray(axes[axis], dtype=float),
            dims=(axis,), attrs={"units": unit},
        )
        for axis, size, unit in zip("zyx", values.shape, units)
    }
    return ImageStack.from_xarray(xr.DataArray(values, dims=("z", "y", "x"), coords=coords), name=name)


class EdgePointNumbers(unittest.TestCase):
    def test_the_steepest_place_between_the_samples(self) -> None:
        for offset in (0.0, 0.2, 0.35):  # of the samples, half an eV apart
            x = np.arange(690.0, 720.0, 0.5) + offset
            for energies in (x, x[::-1]):
                found = xe.inflection_point(energies, rise(energies, 706.1, 3.0), 700.0, 712.0)
                self.assertAlmostEqual(found, 706.1, delta=0.02)
        # On the last sample of the range where the rise goes on beyond it.
        self.assertAlmostEqual(xe.inflection_point(x, rise(x, 706.1, 3.0), 700.0, 704.0), 703.85, places=9)

    def test_the_steepest_place_of_uneven_energies(self) -> None:
        # The mean of three points was put at the middle one: the slopes
        # jumped with the steps and the edge was up to 0.5 eV off.
        for seed in range(6):
            x = uneven_energies(695.0, 720.0, 0.2, 0.04, seed)
            y = 2.0 + 0.8 * rise(x, 706.0, 1.2)
            self.assertAlmostEqual(xe.inflection_point(x, y, 702.0, 710.0), 706.0, delta=0.04)
            self.assertAlmostEqual(pf.edge_position(x, y), 706.0, delta=0.16)  # a sample
        # A straight line has one slope, whatever the steps are.
        x = np.array([0.0, 1.0, 2.0, 2.1, 2.3, 2.4, 4.0, 5.0, 5.5])
        for passes in (1, 2):
            _at, slope = xe.smoothed_slope(x, 3.0 * x + 1.0, passes)
            np.testing.assert_allclose(slope[passes + 1 : -passes - 1], 3.0, rtol=1e-9)  # (but at the ends)

    def test_two_lines_with_a_satellite_between_them(self) -> None:
        x = np.arange(690.0, 740.0, 0.25)
        y = 1.0 + rise(x, 707.0, 1.0) + bump(x, 708.0, 2.0, 4.0) + bump(x, 713.0, 2.0, 2.2) + bump(x, 721.0, 2.5, 1.5)
        with_splitting = xe.find_edge_points(x, y, splitting=13.0)
        self.assertEqual(with_splitting.peaks, (708.0, 721.0))
        self.assertAlmostEqual(with_splitting.split, 717.0, delta=0.75)  # the lowest place of all between them
        self.assertEqual(xe.find_edge_points(x, y).peaks, (708.0, 713.0))  # the two strongest
        # The rise of a Gaussian line is steepest 0.4247 of its width before it.
        self.assertAlmostEqual(with_splitting.steps.edges[1], 721.0 - 0.4247 * 2.5, delta=0.08)
        # The ends: a twentieth of the 49.75 eV inside the data; the levels there.
        steps = with_splitting.steps
        self.assertAlmostEqual(steps.pre, 690.0 + 49.75 / 20.0, places=9)
        self.assertAlmostEqual(steps.post, 739.75 - 49.75 / 20.0, places=9)
        near = np.abs(x - steps.post) <= steps.average
        self.assertAlmostEqual(steps.levels[1], float(np.mean(y[near])), places=12)
        self.assertAlmostEqual(steps.average, 49.75 / 40.0, places=9)

    def test_a_second_line_that_is_only_a_shoulder(self) -> None:
        # Nothing but a slope after the first line: the highest place far enough
        # from it. (Weights 1 2 3 2 1 of the smoothing: 84.8, 86 and 84.6 ninths
        # at 710, 711 and 712.)
        x = np.arange(700.0, 741.0, 1.0)
        y = np.where(x <= 710.0, x - 700.0, 10.0 - 0.3 * (x - 710.0))
        found = xe.find_edge_points(x, y, average=0.5, width=1.0)
        self.assertEqual(found.peaks, (711.0, 714.0))  # three steps away

    def test_the_points_kept_in_order(self) -> None:
        steps = xe.EdgeSteps(pre=5.0, edges=(3.0, 3.2), post=4.0)
        moved = xe.ordered(steps, 1.0)
        self.assertEqual(moved.points(), [3.0, 4.0, 5.0, 6.0])
        self.assertEqual(xe.ordered(steps, -2.0).points(), [3.0, 3.2, 4.0, 5.0])

    def test_where_the_first_line_ends(self) -> None:
        x = np.arange(0.0, 21.0)
        y = np.array([0, 0, 0, 1, 6, 9, 6, 4, 3, 2, 1.5, 2, 3, 5, 4, 2, 1, 1, 1, 1, 1], float)
        steps = xe.EdgeSteps(pre=1.0, edges=(4.0, 13.0), post=19.0)
        self.assertEqual(xe.white_line_split(x, y, steps), 10.0)
        self.assertEqual(xe.white_line_split(x[::-1], y[::-1], steps), 10.0)
        steps.edges = (4.0, 9.0)  # the lowest place is at the second edge itself
        self.assertEqual(xe.white_line_split(x, y, steps), 9.0)
        steps.edges = (4.2, 4.6)  # no two points between them
        self.assertAlmostEqual(xe.white_line_split(x, y, steps), 4.4, places=12)
        steps.edges = (4.0,)
        self.assertIsNone(xe.white_line_split(x, y, steps))

    def test_the_edges_of_a_range_that_holds_only_one_of_them(self) -> None:
        first, splitting = xe.edge_lines("Fe", "l23")

        def guess(low, high):
            x = np.arange(low, high, 0.2)
            y = rise(x, first, 1.0) + bump(x, first + 1.0, 2.0, 3.0) + bump(x, first + splitting + 1.0, 2.0, 1.5)
            return xe.guess_edges(x, y).symbol

        self.assertEqual(guess(first - 12.0, first + splitting + 10.0), "Fe")
        # The table is within 3 eV of the edges: one just outside is still Fe's ...
        self.assertEqual(guess(first - 12.0, first + splitting - 2.0), "Fe")
        # ... one that ends 4 eV before L2 shows one edge.
        self.assertEqual(guess(first - 12.0, first + splitting - 4.0), "")
        self.assertEqual(guess(first + 2.0, first + splitting + 10.0), "Fe")  # the same before L3
        self.assertEqual(guess(first + 4.0, first + splitting + 10.0), "")

    def test_the_edges_found_again_between_the_points(self) -> None:
        x = np.arange(520.0, 560.0, 0.25)
        y = rise(x, 531.0, 0.8) + bump(x, 532.0, 1.5, 2.0) + bump(x, 526.0, 1.5, 9.0)
        steps = xe.EdgeSteps(pre=528.5, edges=(540.0,), post=550.0, edge_set="l23")
        # One edge, and only what lies between its points: not the line at 526.
        self.assertEqual(len(xe.inflection_edges(x, y, steps)), 1)
        fine = np.arange(530.0, 532.0, 0.001)
        steepest = fine[np.argmax(np.gradient(rise(fine, 531.0, 0.8) + bump(fine, 532.0, 1.5, 2.0)))]
        self.assertAlmostEqual(xe.inflection_edges(x, y, steps)[0], steepest, delta=0.05)

    def test_a_record_without_the_newer_keys(self) -> None:
        steps = xe.from_record({"pre": 1, "edges": [2, 3, 9], "post": 4})
        self.assertEqual((steps.edges, steps.edge_set), ((2.0, 3.0), "k"))
        steps = xe.from_record({"pre": 1, "edges": [2, 3], "post": 4, "shape": "box"})
        self.assertEqual((steps.edge_set, steps.ratio, steps.width, steps.average, steps.shape, steps.levels),
                         ("l23", 2.0, 1.0, 0.5, "arctan", None))
        one = xe.EdgeSteps(1.0, (2.0,), 3.0)
        self.assertEqual((one.ratio, one.width, one.average), (2.0, 1.0, 0.5))
        self.assertEqual(one.names(), ("Edge",))


def level(x, y, at, half):
    near = [v for e, v in zip(x, y) if abs(e - at) <= half + 1e-9]
    if near:
        return sum(near) / len(near)
    above = next(i for i, e in enumerate(x) if e > at)
    share = (at - x[above - 1]) / (x[above] - x[above - 1])
    return y[above - 1] + share * (y[above] - y[above - 1])


def integral(x, y, low, high):
    """Of the straight lines through the samples, from ``low`` to ``high``."""
    grid = [low, *(e for e in x if low < e < high), high]
    values = np.interp(grid, x, y)
    return sum(0.5 * (a + b) * (f - e) for e, f, a, b in zip(grid, grid[1:], values, values[1:]))


def by_hand(x, w1, w2, *, pre, first, second, post, width, average, split, share=2.0 / 3.0, match=True, swap=False):
    """p, q, r and the edge step from the definitions (Chen et al. 1995)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    x, w1, w2 = (np.array([float(v[i]) for i in order]) for v in (x, w1, w2))
    plus, minus = (w2, w1) if swap else (w1, w2)
    if match:
        low, high = level(x, plus, pre, average), level(x, plus, post, average)
        own_low, own_high = level(x, minus, pre, average), level(x, minus, post, average)
        minus = low + (minus - own_low) * (high - low) / (own_high - own_low)
    mean = (plus + minus) / 2.0
    low, high = level(x, mean, pre, average), level(x, mean, post, average)

    def steps(e):
        return share * rise(e, first, width) + (1.0 - share) * rise(e, second, width)

    background = low + (high - low) * (steps(x) - steps(pre)) / (steps(post) - steps(pre))
    step = high - low
    return (integral(x, plus - minus, pre, split) / step, integral(x, plus - minus, pre, post) / step,
            integral(x, plus + minus - 2.0 * background, pre, post) / step, step)


def iron(x, *, noise=0.0, seed=0, scale=1.0, offset=0.0, gain=1.0):
    """A pair of L2,3 spectra on ``x``: broad steps, two lines, dichroism."""
    mean = 1.0 + 0.6 * (2.0 / 3.0 * rise(x, 707.0, 3.0) + rise(x, 720.0, 3.0) / 3.0)
    lines = bump(x, 708.2, 2.4, 3.0) + bump(x, 721.3, 3.0, 1.4)
    dichroic = bump(x, 708.0, 2.2, -1.1) + bump(x, 721.0, 2.8, 0.7) + bump(x, 714.0, 5.0, 0.08)
    random = np.random.default_rng(seed)
    first = offset + scale * (mean + lines + 0.5 * dichroic) + random.normal(0.0, 1.0, x.size) * noise
    second = offset + scale * gain * (mean + lines - 0.5 * dichroic) + random.normal(0.0, 1.0, x.size) * noise
    return first, second


POINTS = {"pre": 697.3, "first": 706.8, "second": 720.1, "post": 737.4, "width": 3.4, "average": 1.6}


def iron_settings(**changes) -> sr.SumRuleSettings:
    steps = xe.EdgeSteps(pre=697.3, edges=(706.8, 720.1), post=737.4, width=3.4, average=1.6)
    return sr.SumRuleSettings(steps=steps, holes=3.39, **changes)


class SumRuleNumbers(unittest.TestCase):
    def test_the_integrals_and_moments_of_uneven_and_falling_energies(self) -> None:
        for seed in range(4):
            x = uneven_energies(690.0, 745.0, 0.5, 0.15, seed)
            split = float(x[48])  # a sample between the lines
            w1, w2 = iron(x, noise=0.01, seed=seed, scale=2.0, offset=-0.7, gain=1.2)
            for changes in ({}, {"match": False}, {"swap": True}):
                p, q, r, step = by_hand(x, w1, w2, split=split, **POINTS, **changes)
                settings = iron_settings(split=split, polarization=0.9, angle=25.0, spin_correction=1.1, **changes)
                for order in (slice(None), slice(None, None, -1)):
                    result = sr.analyse(x[order], w1[order], w2[order], settings)
                    np.testing.assert_allclose((result.p, result.q, result.r, result.jump), (p, q, r, step), rtol=1e-9)
                    self.assertEqual((result.cumulative_xas[0], result.xs[0], result.xs[-1]), (0.0, 697.3, 737.4))
                    beam = 0.9 * math.cos(math.radians(25.0))
                    self.assertAlmostEqual(result.moments["orbital"], -4.0 / 3.0 * q * 3.39 / r / beam, places=9)
                    self.assertAlmostEqual(result.moments["spin"], -(6.0 * p - 4.0 * q) * 3.39 / r / beam * 1.1, places=9)

    def test_a_spectrum_upside_down_and_the_defaults(self) -> None:
        # Electron yield turned round (a falling edge step): p, q and r are of
        # the data divided by the step, so nothing changes.
        x = np.arange(690.0, 745.0, 0.25)
        w1, w2 = iron(x)
        settings = iron_settings(split=714.0)
        up, down = sr.analyse(x, w1, w2, settings), sr.analyse(x, 5.0 - w1, 5.0 - w2, settings)
        self.assertLess(down.jump, 0.0)
        np.testing.assert_allclose((down.p, down.q, down.r), (up.p, up.q, up.r), rtol=1e-9)
        self.assertAlmostEqual(down.moments["orbital"], up.moments["orbital"], places=9)
        # One hole, full polarization along the beam, no correction.
        moments = sr.moments(-0.3, -0.06, 2.0)
        self.assertAlmostEqual(moments["orbital"], 4.0 * 0.06 / 6.0, places=12)
        self.assertAlmostEqual(moments["spin"], (6.0 * 0.3 - 4.0 * 0.06) / 2.0, places=12)
        self.assertAlmostEqual(sr.moments(-0.3, -0.06, -2.0)["orbital"], -4.0 * 0.06 / 6.0, places=12)
        record = sr.settings_from_record({"steps": {"pre": 1, "edges": [2, 3], "post": 4}, "edge": "x"})
        self.assertEqual(
            (record.edge, record.holes, record.polarization, record.angle, record.spin_correction, record.match, record.swap),
            ("l23", 1.0, 1.0, 0.0, 1.0, True, False),
        )

    def test_how_much_the_post_edge_point_matters(self) -> None:
        x = np.arange(690.0, 745.0, 0.25)
        w1, w2 = iron(x, noise=0.01)
        settings = iron_settings(split=714.0)

        def moments(post):
            p, q, r, _step = by_hand(x, w1, w2, split=714.0, **{**POINTS, "post": post})
            return -4.0 / 3.0 * q * 3.39 / r, -(6.0 * p - 4.0 * q) * 3.39 / r

        here, before, after = moments(737.4), moments(735.4), moments(739.4)
        change = sr.stability(x, w1, w2, settings, 2.0)
        for index, name in enumerate(("orbital", "spin")):
            both = [abs(before[index] - here[index]), abs(after[index] - here[index])]
            self.assertAlmostEqual(change[name], max(both), places=9)
        # Beyond the last energy (744.75) only the other side counts.
        change = sr.stability(x, w1, w2, settings, 8.0)
        self.assertAlmostEqual(change["spin"], abs(moments(729.4)[1] - here[1]), places=9)
        self.assertIsNone(sr.stability(x, w1, w2, settings, 18.0))  # 719.4: before the second edge

    def test_the_noise_and_what_it_does_to_the_integrals(self) -> None:
        random = np.random.default_rng(5)
        for size in (12, 20, 21, 80):  # second differences, then the smoothing
            slope = np.linspace(0.0, 30.0, size)
            found = [sr.noise_sigma(slope + random.normal(0.0, 0.3, size)) for _ in range(300)]
            self.assertAlmostEqual(np.mean(found), 0.3, delta=0.03)
        # The error of q from the noise of each point (its weights are the
        # steps of the integral), against that of copies with noise.
        x = np.arange(690.0, 745.0, 0.5)
        w1, w2 = iron(x, noise=0.02, seed=2)
        settings = iron_settings(split=714.0, match=False)
        spread = sr.noise_uncertainty(x, w1, w2, settings, runs=400)
        base = np.array(by_hand(x, w1, w2, split=714.0, match=False, **POINTS))
        variance = 0.0
        for index in range(x.size):
            for spectrum, sigma in ((0, spread["sigma"][0]), (1, spread["sigma"][1])):
                moved = [w1.copy(), w2.copy()]
                moved[spectrum][index] += 1e-4
                slope = (np.array(by_hand(x, *moved, split=714.0, match=False, **POINTS)) - base) / 1e-4
                variance = variance + (slope * sigma) ** 2
        for name, index in (("p", 0), ("q", 1), ("r", 2)):
            self.assertAlmostEqual(spread[name] / math.sqrt(variance[index]), 1.0, delta=0.12)


class MomentMapNumbers(unittest.TestCase):
    def test_pixels_against_the_definitions(self) -> None:
        x = uneven_energies(690.0, 745.0, 0.5, 0.15, 7)[::-1]
        split = float(x[60])
        looks = [{}, {"scale": 3.0, "offset": 0.4, "gain": 0.8}, {"scale": -1.0, "offset": 9.0}, {"noise": 0.03}]
        pairs = [iron(x, seed=index, **look) for index, look in enumerate(looks)]
        w1, w2 = (np.stack([pair[k] for pair in pairs], axis=1).reshape(x.size, 2, 2) for k in (0, 1))
        maps = mm.pixel_moments(x, w1, w2, iron_settings(polarization=0.8, angle=60.0), split=split, leave_out=-9.0)
        for index, pair in enumerate(pairs):
            p, q, r, step = by_hand(x, *pair, split=split, **POINTS)
            at = np.unravel_index(index, (2, 2))
            np.testing.assert_allclose([getattr(maps, name)[at] for name in ("p", "q", "r", "jump")], (p, q, r, step), rtol=1e-9)
            self.assertAlmostEqual(maps.orbital[at], -4.0 / 3.0 * q * 3.39 / r / 0.4, places=9)

    def test_which_pixels_are_left_out(self) -> None:
        # Edge steps 1 (three times), 0.25 and 0.15 of it: those below a
        # fifth of the median one go, whichever way the steps run.
        x = np.arange(690.0, 745.0, 0.5)
        done = []
        for sign in (1.0, -1.0):
            pairs = [iron(x, scale=sign * share, offset=3.0) for share in (1.0, 0.25, 0.15, 1.0, 1.0)]
            w1, w2 = (np.stack([pair[k] for pair in pairs], axis=1)[:, None, :] for k in (0, 1))
            maps = mm.pixel_moments(x, w1, w2, iron_settings(), split=714.0, progress=lambda *of: done.append(of))
            self.assertEqual(maps.kept[0].tolist(), [True, True, False, True, True])
            self.assertEqual(np.isfinite(maps.ratio[0]).tolist(), [True, True, False, True, True])
        self.assertEqual(done, [(5, 5), (5, 5)])

    def test_input_that_does_not_fit_is_refused(self) -> None:
        x = np.arange(690.0, 745.0, 0.5)
        w1, w2 = (np.repeat(w[:, None, None], 2, axis=2) for w in iron(x))
        turned = iron_settings()
        turned.steps.edges = (720.1, 706.8)
        one = iron_settings()
        one.steps.edges = (706.8,)
        for changes, words in (
            ({"stack2": w2[:-1]}, "same energies"),
            ({"stack2": w2[:-1], "x2": x}, "one energy per layer"),
            ({"x2": x + 52.0}, "too few energies in common"),
            ({"settings": turned}, "in order"),
            ({"settings": one}, "two edges"),
            ({"settings": iron_settings(edge="k")}, "Unknown edge"),
        ):
            arguments = {"x": x, "stack1": w1, "stack2": w2, "settings": iron_settings(), "split": 714.0, **changes}
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                mm.pixel_moments(**arguments)


class RegistrationNumbers(unittest.TestCase):
    """Drift and registration against images made at known places."""

    @classmethod
    def setUpClass(cls) -> None:
        random = np.random.default_rng(4)
        cls.blobs = np.column_stack([
            random.uniform(-20, 116, 260), random.uniform(-20, 100, 260), random.uniform(1.6, 4.0, 260), random.uniform(-1, 1, 260)
        ])
        cls.y, cls.x = np.mgrid[0:80, 0:96].astype(float)
        cls.reference = cls.scene(cls.x, cls.y)

    @classmethod
    def scene(cls, x, y) -> np.ndarray:
        out = np.zeros(np.shape(x))
        for cx, cy, sigma, height in cls.blobs:
            out += height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2))
        return out.astype(np.float32)

    def moved(self, matrix) -> np.ndarray:
        """The scene with its content moved: the value of the reference at p
        lies at matrix · p."""
        back = np.linalg.inv(matrix)
        return self.scene(*(back[row, 0] * self.x + back[row, 1] * self.y + back[row, 2] for row in (0, 1)))

    @staticmethod
    def matrix(degrees, scale, shift, about=(48.0, 40.0)) -> np.ndarray:
        turn = math.radians(degrees)
        linear = scale * np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        full = np.eye(3)
        full[:2, :2] = linear
        full[:2, 2] = np.array(about) - linear @ np.array(about) + np.array(shift)
        return full

    def off(self, found, expected, points) -> float:
        points = np.column_stack([np.array(points, float), np.ones(len(points))]).T
        return float(np.max(np.hypot(*((found @ points - expected @ points)[:2]))))

    def test_a_turn_a_scale_or_both_within_an_area(self) -> None:
        roi = (12, 10, 70, 60)
        corners = [(12, 10), (81, 10), (12, 69), (81, 69)]
        for turn, scale, allowed in ((4.0, 1.0, (True, False)), (0.0, 1.03, (False, True)), (-3.0, 0.98, (True, True))):
            expected = self.matrix(turn, scale, (2.2, -1.1))
            moving = self.moved(expected)
            found, _model, _score = processing.estimate_ecc_transform(
                self.reference, moving, roi=roi, allow_rotation=allowed[0], allow_scale=allowed[1]
            )
            self.assertLess(self.off(found, expected, corners), 0.1)
            # The matrix puts the layer back on the reference.
            back = processing.apply_warp(moving, found)[20:-20, 20:-20]
            self.assertLess(np.std(back - self.reference[20:-20, 20:-20]), 0.05 * np.std(self.reference))

    def test_features_that_turn_without_a_scale(self) -> None:
        # Squares of 9 pixels with sharp corners.
        levels = np.random.default_rng(8).uniform(size=(40, 40))
        y, x = np.mgrid[0:150, 0:170].astype(float)

        def squares(x, y) -> np.ndarray:
            image = levels[(np.floor(y / 9.0).astype(int) + 10), (np.floor(x / 9.0).astype(int) + 10)]
            return gaussian_filter(image, 0.8).astype(np.float32)

        expected = self.matrix(4.0, 1.0, (2.2, -1.1), about=(85.0, 75.0))
        back = np.linalg.inv(expected)
        moving = squares(*(back[row, 0] * x + back[row, 1] * y + back[row, 2] for row in (0, 1)))
        for roi in (None, (6, 9, 158, 136)):
            found, model, score = processing.estimate_feature_transform(squares(x, y), moving, roi=roi, allow_scale=False)
            self.assertLess(self.off(found, expected, [(20, 20), (150, 20), (20, 130), (150, 130)]), 1.0)
            np.testing.assert_allclose(found[:2, :2] @ found[:2, :2].T, np.eye(2), atol=1e-6)  # turned, not scaled
            self.assertEqual(model, processing.WARP_MODEL_EUCLIDEAN)
            self.assertGreater(score, 0.5)
            self.assertLessEqual(score, 1.0)

    def test_the_turn_and_shift_that_fit_points_best(self) -> None:
        turn = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])
        points = np.array([[10.0, 0.0], [14.0, 3.0], [11.0, 9.0], [30.0, 20.0]])
        found = processing._rigid_transform(points, points @ turn.T + [5.0, -2.0])
        np.testing.assert_allclose(found, np.column_stack([turn, [5.0, -2.0]]), atol=1e-5)
        # Points twice as far apart: the same turn about the middle, no scale.
        found = processing._rigid_transform(points, 2.0 * points)
        np.testing.assert_allclose(found, np.column_stack([np.eye(2), points.mean(axis=0)]), atol=1e-5)

    def test_the_correlation_of_what_overlaps(self) -> None:
        # Against Pearson's r of the pixels that overlap and have a value.
        reference = self.reference[20:44, 30:60].copy()
        moving = self.reference[22:46, 27:57].copy()  # the content 2 up, 3 right
        for gap in (None, (np.s_[3:6, 4:9], np.s_[15:18, 20:22])):
            first, second = reference.copy(), moving.copy()
            if gap is not None:
                first[gap[0]], second[gap[1]] = np.nan, np.nan
            (dy, dx), score = processing.estimate_shift_correlation(first, second)
            self.assertAlmostEqual(dy, 2.0, delta=0.05)
            self.assertAlmostEqual(dx, -3.0, delta=0.05)
            one, two = first[2:, :-3], second[:-2, 3:]
            both = np.isfinite(one) & np.isfinite(two)
            self.assertAlmostEqual(score, np.corrcoef(one[both], two[both])[0, 1], places=5)

    def test_the_common_shift_of_several_areas(self) -> None:
        def combined(*measurements):
            return processing._common_shift(
                [Measured(np.array(shift, float), 1.0, error, 5.0, 64) for shift, error in measurements]
            )

        # One far off is left out; of the rest the mean, by their uncertainties.
        shift, used, measured, error = combined(((1.0, -2.0), 0.1), ((1.2, -2.2), 0.1), ((1.4, -2.4), 0.1), ((9.0, 9.0), 0.01))
        np.testing.assert_allclose(shift, (1.2, -2.2))
        self.assertEqual((used, measured), (3, 4))
        self.assertAlmostEqual(error, 0.2 / np.sqrt(3))  # by how far they are apart: more than their own
        shift, *_counts, error = combined(((1.0, 5.0), 0.0), ((1.3, 5.6), np.sqrt(0.01)))
        np.testing.assert_allclose(shift, (1.1, 5.2))
        # Two that contradict each other are as good as none.
        self.assertGreater(combined(((1.0, 5.0), 0.1), ((1.0, -15.0), 0.1))[3], processing.UNCERTAIN)
        with self.assertRaisesRegex(ValueError, "No valid ROI"):
            combined()

    def test_where_the_automatic_areas_are_tried(self) -> None:
        self.assertEqual(processing._axis_window_positions(100, 40, 20), [0, 20, 40, 60])
        self.assertEqual(processing._axis_window_positions(100, 30, 20), [0, 20, 40, 60, 70])  # up to the last pixel
        self.assertEqual(processing._axis_window_positions(20, 30, 20), [0])
        self.assertEqual(processing._auto_roi_shape((100, 300), None), (64, 64))
        self.assertEqual(processing._auto_roi_shape((1000, 1600), None), (250, 250))
        self.assertEqual(processing._auto_roi_shape((100, 300), (5, 400)), (8, 300))
        # Layers to try: spread evenly, the ends among them, not the reference.
        self.assertEqual(processing._auto_alignment_sample_indices(13, 0, 4), [4, 8, 12])
        self.assertEqual(processing._auto_alignment_sample_indices(13, 8, 4), [0, 4, 12])
        self.assertEqual(processing._auto_alignment_sample_indices(3, 1, 7), [0, 2])
        self.assertEqual(processing._auto_alignment_sample_indices(1, 0, 7), [])
        # A quarter of the smaller area is shared; none of two side by side.
        self.assertAlmostEqual(processing._roi_overlap_fraction((0, 0, 10, 10), (5, 5, 20, 10)), 0.25)
        self.assertAlmostEqual(processing._roi_overlap_fraction((5, 5, 20, 10), (0, 0, 10, 10)), 0.25)
        self.assertEqual(processing._roi_overlap_fraction((0, 0, 10, 10), (10, 0, 10, 10)), 0.0)

    def test_every_way_to_align_counts_its_layers(self) -> None:
        shifts = np.array([[1.0, -2.0], [0.0, 0.0], [-1.5, 0.5], [2.0, 1.0]])
        stack = np.stack([self.scene(self.x - dx, self.y - dy) for dy, dx in shifts])
        methods = (processing.ALIGNMENT_METHOD_PHASE, processing.ALIGNMENT_METHOD_CORRELATION, processing.ALIGNMENT_METHOD_ECC)
        for method in methods:
            for mode in (processing.ALIGNMENT_REFERENCE_GLOBAL, processing.ALIGNMENT_REFERENCE_CUMULATIVE):
                for rois in (None, [(8, 8, 60, 56), (24, 16, 64, 56)]):
                    if rois and method == processing.ALIGNMENT_METHOD_ECC:
                        continue
                    seen = []
                    arguments = {
                        "reference_index": 1, "method": method, "reference_mode": mode,
                        "progress_callback": lambda *of, seen=seen: seen.append(of),
                    }
                    if rois:
                        done = processing.align_stack_multi_roi_translation(stack, rois=rois, **arguments)
                    else:
                        done = processing.align_stack_to_reference(stack, **arguments)
                    with self.subTest(method=method, mode=mode, rois=bool(rois)):
                        self.assertEqual(seen[-1], (4, 4))
                        numbers = [number for number, _of in seen]
                        if method == processing.ALIGNMENT_METHOD_ECC:  # (it measures the shifts, too, for its errors)
                            self.assertEqual(numbers, sorted(numbers))
                            numbers = sorted(set(numbers) - {0})
                        self.assertEqual(numbers, list(range(1, 5)))
                        # What each layer was moved by takes its drift back.
                        np.testing.assert_allclose(done[1], -shifts, atol=0.12)
                        for index in range(4):
                            np.testing.assert_allclose(done[2][index][:2, 2], -done[1][index][::-1], atol=1e-5)


class LineProfileNumbers(unittest.TestCase):
    def test_the_mean_across_a_slanted_line(self) -> None:
        # Values x·y are reproduced between the pixels: the mean of offsets o
        # to both sides of the line is x·y - dx dy <o²> / length².
        y, x = np.mgrid[0:40, 0:50].astype(float)
        start, end = (10.0, 8.0), (22.0, 17.0)  # 15 pixels long
        for width, spread in ((1, 0.0), (2, 0.25), (4, 1.25), (5, 2.0)):
            distance, profile = processing.line_profile_from_image(x * y, start, end, width_px=width)
            along = np.linspace(0.0, 1.0, 16)
            expected = (10.0 + 12.0 * along) * (8.0 + 9.0 * along) - 12.0 * 9.0 * spread / 225.0
            np.testing.assert_allclose(distance, 15.0 * along, atol=1e-12)
            np.testing.assert_allclose(profile, expected, rtol=1e-12)
        # A stack: the same for every layer; the defaults are one pixel wide.
        _distance, layers = processing.line_slice_from_stack(np.stack([x * y, 2.0 * x * y]), start, end)
        np.testing.assert_allclose(layers[1], 2.0 * layers[0], rtol=1e-12)
        np.testing.assert_allclose(layers[0], (10.0 + 12.0 * along) * (8.0 + 9.0 * along), rtol=1e-12)

    def test_a_point_a_border_and_a_gap(self) -> None:
        image = np.arange(20.0).reshape(4, 5)
        self.assertEqual(processing.line_profile_from_image(image, (2.5, 1.5), (2.5, 1.5))[1].tolist(), [13.0, 13.0])  # x 3, y 2
        self.assertEqual(processing.line_profile_from_image(image, (-0.4, 3.4), (-0.4, 3.4))[1][0], 15.0)
        self.assertTrue(np.isnan(processing.line_profile_from_image(image, (-0.6, 3.4), (-0.6, 3.4))[1][0]))
        # Three wide along the last row: the third row of samples is beside the image.
        _distance, profile = processing.line_profile_from_image(image, (0.0, 3.0), (4.0, 3.0), width_px=3)
        np.testing.assert_allclose(profile, 0.5 * (image[3] + image[2]))
        image[3, 2] = np.nan
        _distance, profile = processing.line_profile_from_image(image, (0.0, 3.0), (4.0, 3.0), width_px=3)
        np.testing.assert_allclose(profile, [12.5, 13.5, 12.0, 15.5, 16.5])

    def test_the_mean_of_angles(self) -> None:
        angles = np.array([[350.0, 170.0, 10.0, np.nan], [30.0, 190.0, 190.0, np.nan], [np.nan, 180.0, np.nan, np.nan]])
        np.testing.assert_allclose(processing._mean_angle(angles, 360.0), [10.0, 180.0, np.nan, np.nan], atol=1e-9)
        # With a negative angle among them: to both sides of 0, here ±90°.
        axes = np.array([[80.0, -80.0], [-80.0, -60.0]])
        np.testing.assert_allclose(np.abs(processing._mean_angle(axes, 180.0)), [90.0, 70.0], atol=1e-9)


class XmldFitNumbers(unittest.TestCase):
    """Fits of the angle dependence against a search over every K2."""

    ANGLES = np.radians([95.0, 70.0, 52.0, 31.0, 12.0, -4.0, -25.0, -49.0, -80.0])  # falling, uneven

    def least(self, wave, y, x, low=-np.inf, high=np.inf) -> float:
        """The least chi-square of K0 + K1 wave(x, K2) with K1 in its bounds."""
        shapes = wave(x, np.linspace(-np.pi, np.pi, 4001)[:, None])
        centred = shapes - shapes.mean(axis=1, keepdims=True)
        k1 = np.clip(centred @ (y - y.mean()) / np.sum(centred**2, axis=1), low, high)
        return float(np.min(np.sum((y - y.mean() - k1[:, None] * centred) ** 2, axis=1)))

    def test_the_least_misfit_of_every_way_to_write_the_wave(self) -> None:
        random = np.random.default_rng(12)
        data = 5.0 + random.normal(0.0, 1.0, (9, 1, 5))
        data[2, 0, 1] = data[6, 0, 1] = np.nan
        data[:6, 0, 3] = np.nan  # three values: the curve goes through them
        for text, wave in (
            (xmld.DEFAULT_XMLD_FIT_FUNCTION, lambda x, k2: np.cos(2.0 * (x - k2))),
            ("K0 + K1*sin(x + K2)^2", lambda x, k2: np.sin(x + k2) ** 2),
            ("K0 - 3*K1*cos(2*x + K2)", lambda x, k2: -3.0 * np.cos(2.0 * x + k2)),
        ):
            for constraints, low, high in (("K1 >= 0", 0.0, np.inf), ("K1 > 0.1\nK1 < 0.3", 0.1, 0.3), ("K1 >= 2", 2.0, np.inf)):
                result = xmld.fit_xmld_map(data, self.ANGLES, fit_function=text, constraints=constraints)
                for column in range(5):
                    y = data[:, 0, column]
                    keep = np.isfinite(y)
                    least = self.least(wave, y[keep], self.ANGLES[keep], low, high)
                    k0, k1, k2 = result.coefficients[:, 0, column]
                    curve = k0 + k1 * wave(self.ANGLES[keep], k2)
                    with self.subTest(model=text, constraints=constraints, column=column):
                        self.assertTrue(low - 1e-9 <= k1 <= high + 1e-9)
                        self.assertAlmostEqual(result.chi_square[0, column], np.sum((y[keep] - curve) ** 2), places=9)
                        self.assertAlmostEqual(result.chi_square[0, column], least, delta=1e-4 * (1.0 + least))
                self.assertTrue(result.success.all())

    def test_a_second_harmonic_from_every_start(self) -> None:
        # No exact solution: the best of the starts against every K2.
        random = np.random.default_rng(3)
        data = 2.0 + random.normal(0.0, 1.0, (9, 2, 2))
        result = xmld.fit_xmld_map(
            data, self.ANGLES, fit_function="K0 + K1*cos(2*(x - K2)) + K3*cos(4*(x - K2))", constraints="K2 >= -pi/2\nK2 <= pi/2"
        )
        for row, column in np.ndindex(2, 2):
            y = data[:, row, column]
            x = self.ANGLES - np.linspace(-np.pi / 2, np.pi / 2, 721)[:, None]
            designs = np.stack([np.ones(x.shape), np.cos(2.0 * x), np.cos(4.0 * x)], axis=2)
            fitted = designs @ (np.linalg.pinv(designs) @ y)[..., None]
            least = float(np.min(np.sum((y - fitted[..., 0]) ** 2, axis=1)))
            self.assertLess(result.chi_square[row, column], least * (1.0 + 1e-4) + 1e-9)
        self.assertEqual(result.error_count, 0)

    def test_angles_that_fix_no_wave_and_pixels_without_a_signal(self) -> None:
        def fixes(*degrees):
            return bool(xmld.fixes_a_wave(np.radians(degrees))[0])

        self.assertTrue(fixes(0.0, 60.0, 120.0))
        self.assertTrue(fixes(10.0, 20.0, 35.0))
        self.assertFalse(fixes(0.0, 90.0, 180.0, 270.0))  # two polarizations
        self.assertFalse(fixes(0.0, 90.0, np.nan, 45.0, 45.0) and not fixes(0.0, 90.0, 45.0))
        self.assertFalse(fixes(0.0, np.nan, 45.0))
        angles = np.radians([0.0, 30.0, 60.0, 90.0, 180.0])
        data = np.array([[1.0, 2.0, 4.0, 7.0, 1.0], [3.0, 3.0, 3.0, 3.0, 3.0], [1.0, np.nan, np.nan, 7.0, 2.0], [np.nan, np.nan, 1.0, 2.0, np.nan]])
        left = xmld.nothing_to_fit(data.T[:, :, None], angles, 3)
        self.assertEqual(left[:, 0].tolist(), [False, True, False, True])
        result = xmld.fit_xmld_map(data.T[:, :, None], angles)
        # The third has 0, 90 and 180 degrees only: two different polarizations.
        self.assertEqual(np.isfinite(result.coefficients[2, :, 0]).tolist(), [True, False, False, False])
        self.assertEqual(result.error_count, 0)

    def test_what_cannot_be_read(self) -> None:
        self.assertEqual(xmld.parse_initial_guesses("pi/4, -0.5,"), (math.pi / 4.0, -0.5))
        for wrong in ("", "K1", "1/0"):
            with self.assertRaises(ValueError):
                xmld.parse_initial_guesses(wrong)
        lower, upper = xmld.parse_constraints("K1 > 0\nk1>0.5; K0 < 3, K0 <= 7", ("K0", "K1", "K2"))
        self.assertEqual((lower.tolist(), upper.tolist()), ([-np.inf, 0.5, -np.inf], [3.0, np.inf, np.inf]))
        for wrong in ("K1 > 2\nK1 < 1", "K7 > 1", "K1 = 3"):
            with self.assertRaises(ValueError):
                xmld.parse_constraints(wrong, ("K0", "K1", "K2"))
        for wrong in ("K0 + open(x)", "K0 + y", "3*x", "K0 + K2*x", ""):
            with self.assertRaises(ValueError):
                xmld.compile_fit_function(wrong)


class AxisNumbers(unittest.TestCase):
    """Places on axes that rise, fall or have uneven steps."""

    AXES = (
        np.array([10.0, 10.5, 11.0, 11.5, 12.0, 12.5]),
        np.array([12.5, 12.0, 11.5, 11.0, 10.5, 10.0]),
        np.array([0.0, 1.0, 1.5, 2.5, 4.5, 4.75]),
        np.array([-1.0, -1.25, -3.25, -4.25, -4.75, -5.75]),
    )

    def test_pixels_of_places_and_places_of_pixels(self) -> None:
        for coords in self.AXES:
            stack = image(np.zeros((1, 2, 6)), x=coords)
            place = stack.coord_to_pixel_float_extrapolated
            first, last = coords[1] - coords[0], coords[5] - coords[4]
            for pixel in range(6):
                self.assertAlmostEqual(place("x", coords[pixel]), pixel, places=12)
                self.assertAlmostEqual(stack.pixel_to_coord_float("x", pixel), coords[pixel], places=12)
            self.assertAlmostEqual(place("x", 0.25 * coords[2] + 0.75 * coords[3]), 2.75, places=12)
            self.assertAlmostEqual(stack.pixel_to_coord_float("x", 2.75), 0.25 * coords[2] + 0.75 * coords[3], places=12)
            # Beyond the ends as if the first and the last step went on.
            self.assertAlmostEqual(place("x", coords[0] - 2.0 * first), -2.0, places=12)
            self.assertAlmostEqual(place("x", coords[5] + 3.0 * last), 8.0, places=12)
            self.assertAlmostEqual(stack.pixel_to_coord_float("x", -2.0), coords[0] - 2.0 * first, places=12)
            self.assertAlmostEqual(stack.pixel_to_coord_float("x", 8.0), coords[5] + 3.0 * last, places=12)
            self.assertAlmostEqual(stack.coord_to_pixel_float("x", coords[5] + 3.0 * last), 5.0, places=12)
        one = image(np.zeros((1, 2, 1)), x=[7.0])
        self.assertEqual((one.pixel_to_coord_float("x", 0.0), one.coord_to_pixel_float_extrapolated("x", 9.0)), (7.0, 2.0))

    def test_a_range_takes_every_pixel_it_touches(self) -> None:
        random = np.random.default_rng(6)
        for coords in self.AXES:
            stack = image(np.zeros((1, 2, 6)), x=coords)
            middle = 0.5 * (coords[1:] + coords[:-1])  # the borders between the pixels
            borders = np.concatenate([[2.0 * coords[0] - middle[0]], middle, [2.0 * coords[-1] - middle[-1]]])
            for _ in range(60):
                start, stop = random.uniform(borders.min() - 1.0, borders.max() + 1.0, 2)
                touched = [
                    pixel for pixel in range(6)
                    if min(borders[pixel : pixel + 2]) < max(start, stop) and max(borders[pixel : pixel + 2]) > min(start, stop)
                ]
                first, after = stack.coord_bounds_to_index_range("x", start, stop, allow_empty=True)
                self.assertEqual(list(range(first, after)), touched, (coords, start, stop))

    def test_the_samples_of_a_line_across_uneven_steps(self) -> None:
        y = np.arange(4.0)
        self.assertIsNone(image(np.zeros((1, 4, 6)), x=self.AXES[1], y=y).line_samples_px((10.0, 0.0), (12.0, 3.0)))
        for coords in self.AXES[2:]:
            stack = image(np.zeros((1, 4, 6)), x=coords, y=y)
            start, stop = coords[1], coords[4]
            columns, rows = stack.line_samples_px((start, 0.0), (stop, 3.0))[:2]
            finest = np.abs(np.diff(coords)).min()  # 0.25
            count = math.ceil(math.hypot((stop - start) / finest, 3.0)) + 1
            self.assertEqual(columns.size, count)
            order = np.argsort(coords)
            expected = np.interp(np.linspace(start, stop, count), coords[order], np.arange(6.0)[order])
            np.testing.assert_allclose(columns, expected, atol=1e-12)
            np.testing.assert_allclose(rows, np.linspace(0.0, 3.0, count), atol=1e-12)

    def test_the_unit_of_a_length(self) -> None:
        band = image(np.zeros((1, 30, 30)), x=5.0 * np.arange(30), y=0.1 * np.arange(30), units=("eV", "eV", "deg"))
        for start, stop, unit, length in (
            ((10.0, 0.5), (40.0, 0.5), "deg", 30.0), ((10.0, 0.5), (10.0, 2.5), "eV", 2.0), ((10.0, 0.5), (25.0, 0.9), "px", 5.0),
        ):
            self.assertEqual(band.distance_units(start, stop), unit)
            np.testing.assert_allclose(band.line_distance_axis(start, stop, 3), [0.0, length / 2.0, length])
        self.assertEqual(band.distance_units(), "")
        self.assertEqual(image(np.zeros((1, 3, 3))).distance_units((0.0, 0.0), (1.0, 2.0)), "µm")


class RegionAndDomainNumbers(unittest.TestCase):
    def test_the_statistics_of_a_region_by_hand(self) -> None:
        # Igor's WaveStats: 2, 4, 4, 10 beside a NaN and an infinity.
        layer = np.zeros((4, 5))
        layer[1, 1:4] = 2.0, np.nan, 4.0
        layer[2, 1:4] = 4.0, 10.0, np.inf
        stack = image([np.full((4, 5), 7.0), layer], x=10.0 + 0.5 * np.arange(5), y=-3.0 + 2.0 * np.arange(4))
        region = (10.26, -1.9, 1.4, 3.7)  # columns 1 to 3, rows 1 and 2
        stats = region_statistics(stack, region, 1)
        self.assertEqual((stats["bounds"], stats["npnts"], stats["numNaNs"], stats["numINFs"]), ((1, 1, 3, 2), 4, 1, 1))
        spread = math.sqrt((9 + 1 + 1 + 25) / 3.0)
        for name, value in {
            "avg": 5.0, "sum": 20.0, "sdev": spread, "sem": spread / 2.0, "rms": math.sqrt((4 + 16 + 16 + 100) / 4.0),
            "adev": (3 + 1 + 1 + 5) / 4.0, "skew": (-27 - 1 - 1 + 125) / 4.0 / spread**3,
            "kurt": (81 + 1 + 1 + 625) / 4.0 / spread**4 - 3.0, "min": 2.0, "max": 10.0,
        }.items():
            self.assertAlmostEqual(stats[name], value, places=12, msg=name)
        self.assertEqual((stats["minloc"], stats["maxloc"]), ((10.5, -1.0), (11.0, 1.0)))
        text = format_region_statistics(stats, "w")
        self.assertIn("left = 10.26; right = 11.66; top = -1.9; bottom = 1.8; layer = 1", text)
        self.assertIn("V_max     = 10  at x = 11, y = 1", text)
        # One pixel has no spread; a layer past the end is the last one.
        one = region_statistics(stack, (11.0, 1.0, 0.01, 0.01), 9)
        self.assertEqual((one["layer"], one["npnts"], one["avg"]), (1, 1, 10.0))
        self.assertTrue(np.isnan(one["sdev"]) and np.isnan(one["sem"]))  # one value has no spread
        self.assertTrue(np.isnan(one["skew"]) and np.isnan(one["kurt"]))
        self.assertEqual(region_statistics(stack, (11.5, 1.0, 0.01, 0.01), 1)["npnts"], 0)

    def test_the_size_of_a_partition(self) -> None:
        self.assertEqual(partition_pixels(7, 10), (6, 10))
        self.assertEqual(partition_pixels(7, 11, even=False), (7, 11))
        self.assertEqual(partition_pixels(7, 11, square=True), (6, 6))
        for size in ((0, 4), (4, 1)):
            with self.assertRaises(ValueError):
                partition_pixels(*size)

    def test_domains_of_both_signs_by_hand(self) -> None:
        image = np.array([
            [-3, -3, -3, 0, 0, 5, 0, 0],
            [-3, 0, -3, 0, 4, 4, 4, 0],
            [-3, -3, -3, 0, 4, -2, 4, 1],
            [0, 0, 0, 0, 4, 4, 4, 0],
            [-9, -9, 0, 3, 0, 0, 0, np.nan],
        ], float)
        labels, details = _segment_domain_image(
            image, method="manual", mode="signed", manual_threshold=-2.0, smoothing_sigma=0.0, min_size=2, fill_holes=True
        )
        # |value| from 2 on, areas of two pixels on; the hole in each domain
        # is of its sign, also where a pixel of the other was too small.
        np.testing.assert_array_equal(labels, [
            [1, 1, 1, 0, 0, 2, 0, 0], [1, 1, 1, 0, 2, 2, 2, 0], [1, 1, 1, 0, 2, 2, 2, 0], [0, 0, 0, 0, 2, 2, 2, 0], [1, 1, 0, 0, 0, 0, 0, 0],
        ])
        self.assertEqual(details["pixel_counts"], {0: 19, 1: 11, 2: 10})
        self.assertEqual((details["threshold"], details["labels"][1], details["labels"][2]), (2.0, "negative domain", "positive domain"))
        stack = ImageStack(np.stack([image, np.full((5, 8), np.nan), -image]), name="w")
        one = segment_domains(stack, method="manual", manual_threshold=4.0, current_index=2, fill_holes=False)
        self.assertEqual(one.data.shape, (1, 5, 8))
        self.assertEqual(np.unique(one.data, return_counts=True)[1].tolist(), [29, 9, 2])  # 0, up to -4, both 9
        every = segment_domains(stack, method="manual", manual_threshold=4.0, apply_all_layers=True)
        self.assertEqual([entry["source_layer"] for entry in every.data_array.attrs["DomainSegmentation"]["layers"]], [0, 1, 2])
        self.assertEqual(every.data_array.attrs["DomainSegmentation"]["layers"][1]["pixel_counts"], {0: 40})
        np.testing.assert_array_equal(every.data[1], 0)
        with self.assertRaisesRegex(ValueError, "outside the source stack"):
            segment_domains(stack, current_index=3)

    def test_means_of_layers_and_their_asymmetry(self) -> None:
        layers = np.array([[3.0, 1.0], [5.0, -1.0], [2.0, 0.0], [1.0, 0.0]]).reshape(4, 1, 2)
        stack = ImageStack(layers, name="w")
        result = calculate_averaged_xmcd(stack, [0, 1], [2, 3])
        self.assertAlmostEqual(result.data[0, 0, 0], (4.0 - 1.5) / 5.5, places=12)
        self.assertTrue(np.isnan(result.data[0, 0, 1]))  # 0 / 0
        for wrong in (([], [1]), ([1], []), ([0], [4])):
            with self.assertRaises(ValueError):
                calculate_averaged_xmcd(stack, *wrong)
        self.assertEqual(split_stack_xmcd_indices(5), ([0, 1, 2], [3, 4]))

    def test_three_points_moved(self) -> None:
        # x' = 1.2 x + 0.1 y + 2, y' = 0.9 y - 1: a spot at (20, 12) goes to (27.2, 9.8).
        source = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        moved = np.array([[2.0, -1.0], [14.0, -1.0], [3.0, 8.0]])
        matrix = _affine_matrix_from_point_pairs(source, moved)
        np.testing.assert_allclose(matrix, [[1.2, 0.1, 2.0], [0.0, 0.9, -1.0]], atol=1e-12)
        y, x = np.mgrid[0:30, 0:44].astype(float)
        spot = np.exp(-((x - 20.0) ** 2 + (y - 12.0) ** 2) / 18.0)
        result = _warp_image_with_affine(spot, matrix)
        weights = result / result.sum()
        self.assertAlmostEqual(float(np.sum(weights * x)), 27.2, delta=0.05)
        self.assertAlmostEqual(float(np.sum(weights * y)), 9.8, delta=0.05)
        with self.assertRaisesRegex(ValueError, "collinear"):
            _affine_matrix_from_point_pairs(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), moved)
        with self.assertRaisesRegex(ValueError, "singular"):
            _affine_matrix_from_point_pairs(source, np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))


class _Levels:
    """An image's colors: 512 different ones from ``low`` to ``high``."""

    def __init__(self, low: float, high: float) -> None:
        self.levels = low, high

    def getLevels(self):  # noqa: N802 (pyqtgraph API)
        return self.levels

    def getLookupTable(self, n, alpha):  # noqa: N802
        steps = np.arange(n)
        return np.column_stack([steps // 256, steps % 256, np.zeros(n, int)] + ([np.full(n, 255)] if alpha else [])).astype(np.uint8)


def colour_place(rgb) -> np.ndarray:
    """Where in the levels (0 to 1) the colors of :class:`_Levels` are."""
    rgb = np.asarray(rgb, dtype=float)
    return (rgb[..., 0] * 256.0 + rgb[..., 1] + 0.5) / 512.0


class DirectionNumbers(unittest.TestCase):
    """Arrows, roses, polar plots and color wheels: what is drawn where."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def arrows(self, **changes) -> am.Arrows:
        """Two arrows of 10 along (0.6, 0.8), at (5, 7) and (50, 70)."""
        values = {
            "x": np.array([5.0, 50.0]), "y": np.array([7.0, 70.0]), "ux": np.full(2, 0.6), "uy": np.full(2, 0.8),
            "length": np.full(2, 10.0), "colour_index": np.array([0, 1]), "palette": [QColor("#ff0000"), QColor("#0000ff")], "full": 10.0,
        }
        return am.Arrows(**{**values, **changes})

    def test_the_corners_of_an_arrow(self) -> None:
        shafts_x, shafts_y, heads_x, heads_y, connect = am.arrow_outlines(self.arrows(), np.array([True, False]))
        self.assertEqual((shafts_x.tolist(), shafts_y.tolist()), ([2.0, 8.0], [3.0, 11.0]))  # from the tail to the tip
        # The head: 0.32 of the arrow long, 0.42 of that to each side.
        base, side = np.array([8.0, 11.0]) - 3.2 * np.array([0.6, 0.8]), 0.42 * 3.2 * np.array([-0.8, 0.6])
        np.testing.assert_allclose(np.column_stack([heads_x, heads_y]), [(8.0, 11.0), base + side, base - side, (8.0, 11.0)])
        self.assertEqual(connect.tolist(), [1, 1, 1, 0])
        # A double arrow has a second head, at the tail, that points the other way.
        *_shafts, heads_x, heads_y, connect = am.arrow_outlines(self.arrows(double=True), np.array([True, False]))
        base = np.array([2.0, 3.0]) + 3.2 * np.array([0.6, 0.8])
        np.testing.assert_allclose(np.column_stack([heads_x, heads_y])[4:], [(2.0, 3.0), base + side, base - side, (2.0, 3.0)])
        self.assertEqual(connect.size, 8)
        # Short arrows: 0.6 of a full head, at most 0.8 (double: half) of the arrow.
        short = self.arrows(length=np.array([3.0, 2.0]))
        np.testing.assert_allclose(am.head_lengths(short), [1.92, 1.6])
        short.double = True
        np.testing.assert_allclose(am.head_lengths(short), [1.5, 1.0])
        self.assertEqual(am.arrow_outlines(self.arrows(length=np.array([0.0, 10.0])))[0].size, 2)

    def test_the_arrows_drawn_and_what_they_cover(self) -> None:
        item = am.ArrowMapItem()
        item.set_arrows(self.arrows(), line_width=2.0, outline=False)
        self.assertEqual((item.path_count(), item.arrow_count), (2, 2))
        whole = item.boundingRect()  # tails, tips and heads with 5 % round them
        side = 0.42 * 3.2 * np.array([0.8, 0.6])
        low, high = np.array([2.0, 3.0]), np.array([53.0, 74.0])
        wide = np.maximum(high, np.array([53.0, 74.0]) - 3.2 * np.array([0.6, 0.8]) + side) - low
        margin = 0.05 * wide.max()
        np.testing.assert_allclose(
            (whole.left(), whole.top(), whole.width(), whole.height()), (*(low - margin), *(wide + 2.0 * margin)), atol=1e-9
        )
        # One arrow to the right, 40 px long: its head is at the right end.
        one = am.Arrows(np.array([30.0]), np.array([20.0]), np.array([1.0]), np.array([0.0]), np.array([40.0]),
                        np.array([0]), [QColor("#ffffff")], False, 40.0)
        for outline in (False, True):
            item.set_arrows(one, line_width=2.0, outline=outline, grid=([1.0, 59.0], [5.0, 35.0]))
            self.assertEqual(item.grid_lines(), 4)
            picture = QImage(60, 40, QImage.Format.Format_RGB32)
            picture.fill(QColor("#0000ff"))
            painter = QPainter(picture)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            item.paint(painter)
            painter.end()
            seen = np.array([[picture.pixelColor(x, y).red() for x in range(60)] for y in range(40)])
            white = np.argwhere(seen[8:32, 4:56] > 250) + (8, 4)
            self.assertAlmostEqual(white[:, 1].min(), 10, delta=1)
            self.assertAlmostEqual(white[:, 1].max(), 49, delta=1.5)
            heights = [np.count_nonzero(white[:, 1] == column) for column in (15, 38)]
            self.assertLessEqual(heights[0], 3)  # the shaft, 2 px
            self.assertGreaterEqual(heights[1], 9)  # the head's base, 2 x 5.4 px
            self.assertGreater(seen[6:34, 1].min(), 60)  # the grid's left border
            self.assertEqual(seen[2, 2:58].max(), 0)  # nothing above it

    def test_hues_and_pixel_sizes(self) -> None:
        for period in (180, 360):
            bins, palette = am.angle_colours([0.0, period / 3.0, 2.0 * period / 3.0, -period / 3.0, period], period)
            hues = [palette[index].hsvHueF() for index in bins]
            np.testing.assert_allclose([0.0 if hue > 0.999 else hue for hue in hues], [0.0, 1 / 3, 2 / 3, 2 / 3, 0.0], atol=0.5 / 64 + 1e-3)
        self.assertAlmostEqual(am.pixel_size([5.0, 4.5, 4.0], [0.0, 0.2, 0.5, 0.7]), 0.2)
        self.assertEqual(am.pixel_size([5.0], [3.0]), 1.0)

    def test_the_wedges_of_a_rose(self) -> None:
        path = ah._wedge_path(30.0, 60.0, 2.0)
        points = [path.elementAt(index) for index in range(path.elementCount())]
        self.assertEqual((points[0].x, points[0].y), (0.0, 0.0))
        for index, (x, y) in ((1, (math.sqrt(3.0), 1.0)), (16, (1.0, math.sqrt(3.0))), (31, (0.0, 2.0))):
            self.assertAlmostEqual(points[index].x, x, places=9)
            self.assertAlmostEqual(points[index].y, y, places=9)
        canvas = ah.RoseCanvas(pg.PlotItem())
        histogram = ah.AngleHistogram(np.array([10, 0, 30, 60]), 180)  # wedges of 45°, twice round
        for area_true, sizes in ((False, (1 / 6, 0.5, 1.0)), (True, (math.sqrt(1 / 6), math.sqrt(0.5), 1.0))):
            canvas.draw(histogram, np.arange(24).reshape(8, 3), area_true=area_true, caption="a", message="b")
            wedges = canvas.rose._wedges
            self.assertEqual([color.red() for _path, color in wedges], [0, 6, 9, 12, 18, 21])
            for (path, _color), start, size in zip(wedges, (0, 90, 135, 180, 270, 315), (*sizes, *sizes)):
                corner = path.elementAt(1)
                self.assertAlmostEqual(math.hypot(corner.x, corner.y), size, places=9)
                self.assertAlmostEqual(math.degrees(math.atan2(corner.y, corner.x)) % 360.0, start % 360, places=6)
            self.assertEqual(canvas.rose._rings, [math.sqrt(0.5) if area_true else 0.5, 1.0])
            places = [(text.pos().x(), text.pos().y()) for text in canvas._texts]
            ring = canvas.rose._rings[0]
            np.testing.assert_allclose(places[0], (ring * math.cos(math.radians(67.5)), ring * math.sin(math.radians(67.5))))
            self.assertIn("30%", canvas._texts[0].textItem.toPlainText())  # half of the largest, 60 %
            self.assertIn("60%", canvas._texts[1].textItem.toPlainText())
            np.testing.assert_allclose(places[3], (1.2 * math.sqrt(0.5), 1.2 * math.sqrt(0.5)))
            self.assertEqual(canvas._texts[3].textItem.toPlainText(), "45°")
            self.assertEqual(len(places), 12)
        canvas.draw(histogram, scale=120.0)
        self.assertAlmostEqual(canvas.rose._wedges[2][0].boundingRect().width(), 0.5, places=6)  # 60 of 120 %, from 135°
        # Angles on the border of two bins count in the upper one.
        for width in (1.0, 1.5, 2.0, 3.0, 5.0, 6.0, 7.5, 10.0, 15.0):
            borders = np.arange(0.0, 180.0, width)
            self.assertEqual(ah.count_angles(borders, bin_width=width).counts.tolist(), [1] * borders.size, width)

    def test_the_color_of_a_direction(self) -> None:
        directions = [10.0, 100.0, 190.0]
        for low, high, unit in ((0.0, 180.0, "degrees"), (0.0, math.pi, "radians")):
            places = colour_place(ah.direction_colors(directions, _Levels(low, high), unit=unit))
            np.testing.assert_allclose(places, [10 / 180, 100 / 180, 10 / 180], atol=1.5 / 512)
        # Levels that are no angles: one turn from the lowest.
        places = colour_place(ah.direction_colors([90.0, 270.0], _Levels(0.0, 1000.0)))
        np.testing.assert_allclose(places, [0.09, 0.27], atol=1.5 / 512)
        grey = ah.direction_colors([0.0, 90.0, 180.0], None)
        self.assertEqual(grey[:, 0].tolist(), [0, 128, 255])
        # A wheel from -90 to 90, turned by 30°: the value v lies along v + 30°.
        across = 80
        wheel = color_wheel.render_wheel(across / 2, -90.0, 90.0, lambda values: color_wheel.lut_colors(_Levels(-90.0, 90.0), values), 30.0)
        size = wheel.width()
        for direction, value in ((30.0, 0.0), (75.0, 45.0), (0.0, -30.0), (-90.0, 60.0), (165.0, -45.0)):
            turn = math.radians(direction)
            x, y = size / 2 * (1 + 0.6 * math.cos(turn)), size / 2 * (1 - 0.6 * math.sin(turn))
            color = wheel.pixelColor(int(x), int(y))
            self.assertAlmostEqual(float(colour_place([color.red(), color.green()])) * 180.0 - 90.0, value, delta=1.5)
        self.assertEqual((wheel.pixelColor(1, 1).alpha(), wheel.pixelColor(size // 2, size // 2).alpha()), (0, 255))

    def test_a_polar_plot(self) -> None:
        nan = float("nan")
        np.testing.assert_allclose(dp._circular_smooth(np.array([1.0, 2.0, 3.0, nan]), 2), [1.5, 2.0, 2.5, 2.0])
        np.testing.assert_allclose(dp._circular_smooth(np.array([1.0, 2.0, 3.0]), 0), [1.0, 2.0, 3.0])
        profile = dp.build_domain_polar_profile([10.0, 100.0, 190.0, 100.0], [2.0, -4.0, 4.0, 8.0], periodicity=180, bins=4)
        np.testing.assert_allclose(profile.base_radius, [3.0, nan, 6.0, nan])
        settings = {
            "title": "a", "periodicity": 180, "statistic": "mean", "fill": True, "show_points": True, "color": "#ff0000",
            "direction": "counterclockwise", "zero_location": "E",
        }
        full = dp.build_domain_polar_profile([10.0, 60.0, 100.0, 170.0], [2.0, 1.0, 6.0, 4.0], periodicity=180, bins=4)
        for changes, first in (({}, 22.5), ({"direction": "clockwise", "zero_location": "N"}, 67.5), ({"zero_location": "N"}, 112.5)):
            window = dp.DomainPolarPlotWindow(full, {**settings, **changes}, "a", "b")
            try:
                curves = window.plot_widget.listDataItems()
                x, y = curves[-1].getData()
                np.testing.assert_allclose(np.hypot(x, y), [2, 1, 6, 4, 2, 1, 6, 4, 2], atol=1e-9)
                self.assertAlmostEqual(math.degrees(math.atan2(y[0], x[0])), first, places=9)
                rings = [np.hypot(*curve.getData()) for curve in curves[:4]]
                np.testing.assert_allclose([ring.min() for ring in rings], [1.5, 3.0, 4.5, 6.0])
                np.testing.assert_allclose([ring.max() for ring in rings], [1.5, 3.0, 4.5, 6.0])
                texts = {i.textItem.toPlainText(): i.pos() for i in window.plot_widget.plotItem.items if isinstance(i, pg.TextItem)}
                self.assertAlmostEqual(math.hypot(texts["30°"].x(), texts["30°"].y()), 6.6, places=9)
                away = math.degrees(math.atan2(texts["30°"].y(), texts["30°"].x()))
                self.assertAlmostEqual(away, {22.5: 30.0, 67.5: 60.0, 112.5: 120.0}[first], places=9)
                self.assertAlmostEqual(math.hypot(texts["4.5"].x(), texts["4.5"].y()), 4.5, places=9)
                (left, right), (bottom, top) = window.plot_widget.getViewBox().state["targetRange"]
                self.assertAlmostEqual(-left, right, places=6)
                self.assertGreaterEqual(min(right, top, -bottom), 7.2 - 1e-6)
            finally:
                dispose(window)

    def test_where_the_signal_is_largest(self) -> None:
        angles = np.linspace(-90.0, 90.0, 18001)[1:]
        for formula, constraints in (
            ("K0 + K1*cos(2*(x - K2))", "K1 >= 0"), ("K0 + K1*cos(2*(x - K2))", "K1 <= 0"), ("K0 + K1*sin(2*(x + K2))", "K1 >= 0"),
            ("K0 + K1*sin(x + K2)^2", "K1 > 0"), ("K0 - K1*sin(2*x - K2)", "K1 >= 0"),
        ):
            c, d = xmld_angle._largest_at(formula, constraints)
            model, _names = xmld.compile_fit_function(formula)
            for k2 in (-70.0, 12.0, 33.0):
                signal = model(np.radians(angles), np.array([1.0, -2.0 if "<=" in constraints else 2.0, math.radians(k2)]))
                away = (c * k2 + d - angles[np.argmax(signal)] + 90.0) % 180.0 - 90.0
                self.assertAlmostEqual(away, 0.0, delta=0.011, msg=formula)
        self.assertIsNone(xmld_angle._largest_at("K0 + K1*x", "K1 >= 0"))
        self.assertIsNone(xmld_angle._largest_at("K0 + K1*cos(2*(x - K2))", "K2 > 0"))
        self.assertEqual((xmld_angle.degrees_text(-0.001), xmld_angle.degrees_text(-13.2149)), ("0°", "−13.21°"))


class ImageOperationNumbers(unittest.TestCase):
    def test_opposite_scans_with_an_energy_measured_twice(self) -> None:
        # By number, 700 eV was divided by 720 eV because 710 was there twice.
        def scan(energies, light):
            return image((light * (np.asarray(energies) - 690.0))[:, None, None] * np.ones((1, 2, 3)), z=energies)

        steady, read_back = [700, 705, 710, 710, 715, 720], [700, 705, 710.002, 710.0, 715, 720]
        for up, down in ((steady, steady[::-1]), (read_back, steady[::-1]), (steady[::-1], read_back)):
            w1, w2 = scan(up, 2.0), scan(down, 1.0)
            with self.subTest(up=up):
                tolerance = {"rtol": 2e-4}  # (2 meV)
                np.testing.assert_allclose(image_operations.normalize_stack_by_stack(w1, w2).data, 2.0, **tolerance)
                np.testing.assert_allclose(calculate_xmcd_stack(w1, w2).data, 1.0 / 3.0, **tolerance)
                np.testing.assert_allclose(calculate_image_expression_stack(w1, w2, expression="w1/w2").data, 2.0, **tolerance)
                chunks = ImageStack.from_chunks([w1, w2], name="four").data
                np.testing.assert_allclose(chunks[0], 2.0 * chunks[1], **tolerance)
        # Plus and minus at each energy: plus stays paired with plus.
        up, down = scan([700, 700, 701, 701], 1.0), scan([701, 701, 700, 700], 1.0)
        for stack in (up, down):
            stack.data[1::2] *= 3.0
        np.testing.assert_allclose(image_operations.normalize_stack_by_stack(up, down).data, 1.0)
        # Fine steps with one step back as large as they are (a scan taken up
        # again) are no one energy: they are turned round with the others.
        z = np.concatenate([690.0 + np.arange(10), [700.0, 700.05, 700.1, 700.05, 700.1, 700.15, 700.2], 701.0 + np.arange(10)])
        np.testing.assert_allclose(scan(z[::-1], 1.0).along(scan(z, 1.0), layers=True).z_coords, z)
        # Up and down again, or one energy all the time, is no direction.
        for some, other in (([700, 710, 700], [710, 700, 710]), ([700, 700], [700, 700]), ([700, 701, 700.5], [701, 700, 699])):
            self.assertFalse(scanned_oppositely(np.array(some), "eV", np.array(other), "eV"))

    def test_opposite_scans_with_plus_and_minus_read_back_at_each_energy(self) -> None:
        def scan(energies, light, units="eV"):
            stack = image((np.asarray(light, dtype=float))[:, None, None] * np.ones((1, 2, 3)), z=energies)
            stack.data_array.coords["z"].attrs["units"] = units
            return stack

        def w1_and_w2(up, down, light, units="eV"):
            pair = scan(up, light, units), scan(down, light, units)
            return calculate_image_expression_stack(*pair, expression="100*w1 + w2").data[:, 0, 0]

        # The second of a pair is read higher as often as lower: at 701 eV by
        # more than any step back, and plus was put beside minus there.
        plus_minus = [1.0, 2.0] * 4
        up = [700.0, 699.999, 700.5, 700.501, 701.0, 701.003, 701.5, 701.499]
        down = [701.501, 701.5, 700.999, 701.003, 700.5, 700.501, 700.001, 700.0]
        for first, second in ((up, down), (down, up)):
            np.testing.assert_allclose(w1_and_w2(first, second, plus_minus), [101.0, 202.0] * 4)
        # All of them read higher: as many at each energy, and near each other.
        higher = [701.5, 701.501, 701.0, 701.001, 700.5, 700.502, 700.0, 700.003]
        np.testing.assert_allclose(w1_and_w2(up, higher, plus_minus), [101.0, 202.0] * 4)
        # A 705.4 eV image alone among pairs.
        uneven = [705.0, 705.001, 705.2, 705.199, 705.4, 705.6, 705.603]
        back = [705.603, 705.602, 705.4, 705.2, 705.204, 705.001, 705.002]
        alone = scan(back, [1, 2, 5, 1, 2, 1, 2]).along(scan(uneven, [1, 2, 1, 2, 5, 1, 2]), layers=True)
        np.testing.assert_allclose(alone.data[:, 0, 0], [1, 2, 1, 2, 5, 1, 2])
        # Steps of 0.1 eV: 6 or 8 meV back at one energy are no way back.
        energies = np.arange(11) * 0.1 + 705.0
        for wobble in ([0.0, -0.006], [0.0, 0.004, -0.004, 0.002]):
            count = len(wobble)
            up = np.repeat(energies, count) + np.tile(wobble, energies.size)
            down = np.repeat(energies[::-1], count) + np.tile(wobble, energies.size)
            light = np.arange(up.size, dtype=float)
            order = light.reshape(-1, count)[::-1].ravel()
            with self.subTest(count=count):
                np.testing.assert_allclose(scan(down, light).along(scan(up, light), layers=True).data[:, 0, 0], order)
                np.testing.assert_allclose(match_i0_spectrum(light, down, "eV", scan(up, light)), order)
                # Binning leaves out the same energies of both.
                bins = (3 * count, 1, 1)
                kept = [image_operations.bin_stack(scan(z, light), bins, source_name="w").z_coords for z in (up, down)]
                np.testing.assert_allclose(kept[0], kept[1][::-1], atol=1e-9)
        # Steps of a scan are steps, however near each other two of them lie.
        for fields in ([-1000.0, -10.0, 10.0, 1000.0], [0.0, 0.5, 1000.0], [0.0, 100.0, 200.0, 200.5, 300.0]):
            back = scan(fields[::-1], fields[::-1], "mT").along(scan(fields, fields, "mT"), layers=True)
            np.testing.assert_allclose(back.data[:, 0, 0], fields)
        # A loop with two images at each field is paired by number.
        loop = np.repeat([-50.0, 0.0, 50.0, 0.0, -50.0], 2) + np.tile([0.0, 0.01], 5)
        self.assertFalse(scanned_oppositely(loop, "mT", -loop, "mT"))

    def test_images_at_one_field_or_temperature_are_no_scan(self) -> None:
        # Plus and minus at 50 mT: the last digit turned one stack round.
        for units, one, other in (
            ("mT", [49.999, 50.006], [50.014, 49.993]), ("K", [299.999, 300.006], [300.014, 299.993]),
            ("deg", [45.0, 45.001], [45.001, 45.0]), ("mT", [0.004, -0.011], [-0.003, 0.002]),
            # Five of them lie in two groups by chance.
            ("K", [299.99, 299.98, 299.99, 299.99, 300.02], [300.03, 300.0, 300.01, 300.01, 300.01]),
        ):
            with self.subTest(units=units, one=one):
                self.assertFalse(scanned_oppositely(np.array(one), units, np.array(other), units))
                self.assertFalse(scanned_oppositely(np.array(other), units, np.array(one), units))
        # Two fields are one, and so is a scan in small steps.
        small = np.linspace(45.0, 45.04, 9)
        for one, other in (([-50.0, 50.0], [50.3, -49.8]), ([0.0, 5.0], [5.0, 0.1]), (small, small[::-1])):
            self.assertTrue(scanned_oppositely(np.array(one), "mT", np.array(other), "mT"))

    def test_the_background_of_uneven_steps_is_fitted_over_the_axis(self) -> None:
        # The image is a plane: counted by pixels, a sixth of it was left.
        x = np.r_[np.arange(700.0, 706.0, 0.5), np.arange(706.0, 712.0, 0.1), np.arange(712.0, 726.1, 0.5)]
        y = np.r_[np.arange(0.0, 1.0, 0.1), np.arange(1.0, 10.0, 0.4)]
        for columns, rows in ((x, y), (x[::-1], y), (x, y[::-1])):
            plane = image(4.0 * (columns - 700.0)[None, None, :] + 10.0 * rows[None, :, None], columns, rows)
            line = ((10.0, 5.0), (60.0, 5.0))
            for method, points in (("surface", None), ("x_profile", None), ("y_profile", None), ("drawn_profile", line)):
                with self.subTest(method, first=(columns[0], rows[0])):
                    left = image_operations.remove_background(plane, method=method, order=1, line_points=points).data
                    np.testing.assert_allclose(left, 0.0, atol=1e-8)
            # Along a slanted line, as drawn on the image, the slope is
            # straight but for the half pixel a line of pixels is wide.
            ends = [plane.coord_to_pixel_float("x", at) for at in (704.0, 722.0)], [plane.coord_to_pixel_float("y", at) for at in (2.0, 8.0)]
            left = image_operations.remove_background(plane, method="drawn_profile", order=1, line_points=tuple(zip(*ends))).data
            self.assertLess(np.abs(left).max(), 4.0)
        # A line on it, by least squares over the axes' own values.
        bumpy = 4.0 * (x - 700.0) + 10.0 * y[:, None] + 20.0 * np.exp(-((x - 709.0) ** 2))
        grid_x, grid_y = (grid.ravel() for grid in np.meshgrid(x - 712.0, y))
        terms = np.column_stack([np.ones(grid_x.size), grid_x, grid_y, grid_x**2, grid_x * grid_y, grid_y**2])
        wanted = bumpy.ravel() - terms @ np.linalg.lstsq(terms, bumpy.ravel(), rcond=None)[0]
        left = image_operations.remove_background(image(bumpy[None], x, y), method="surface", order=2).data
        np.testing.assert_allclose(left.ravel(), wanted, atol=1e-7)

    def test_a_line_drawn_out_of_the_image_keeps_its_direction(self) -> None:
        # Its ends were held at the border of the image: a line at 34° that
        # began 16 pixels to the left of it was taken for one at 43°.
        rows, columns = np.mgrid[0:24, 0:30].astype(float)
        even = image((3.0 + 0.2 * columns - 0.1 * rows + np.sin(0.4 * columns) * np.cos(0.3 * rows))[None])
        within = image_operations.remove_background(even, method="drawn_profile", order=1, line_points=((2.0, 3.0), (20.0, 15.0))).data
        beyond = image_operations.remove_background(even, method="drawn_profile", order=1, line_points=((-16.0, -9.0), (38.0, 27.0))).data
        np.testing.assert_allclose(beyond, within, atol=1e-9)
        # On uneven steps too: the same line on the image, drawn three times as long.
        x = np.r_[np.arange(700.0, 706.0, 0.5), np.arange(706.0, 712.0, 0.1), np.arange(712.0, 726.1, 0.5)]
        y = np.r_[np.arange(0.0, 1.0, 0.1), np.arange(1.0, 10.0, 0.4)]
        for columns, rows in ((x, y), (x[::-1], y), (x, y[::-1])):
            with self.subTest(first=(columns[0], rows[0])):
                uneven = image((np.sin(0.3 * columns)[None, :] * np.cos(0.5 * rows)[:, None] + 0.1 * columns[None, :])[None], columns, rows)
                found = [
                    image_operations.remove_background(
                        uneven, method="drawn_profile", order=1, line_points=uneven.physical_line_to_pixel(*ends)
                    ).data
                    for ends in (((704.0, 2.0), (722.0, 8.0)), ((686.0, -4.0), (740.0, 14.0)))
                ]
                np.testing.assert_allclose(found[1], found[0], atol=1e-9)

    def test_a_spot_turns_about_the_centre_as_it_is_seen(self) -> None:
        # y goes down on the screen, however the rows are stored: a turn to the
        # left takes a place dx to the right and dy below the centre to
        # dx cos + dy sin, dy cos - dx sin.
        rows, columns = np.arange(41) * 0.5, np.arange(61) * 0.25
        for x in (3.0 + columns, 18.0 - columns):
            for y in (-2.0 + rows, 18.0 - rows):
                centre = np.array([10.5, 8.0])
                spot = centre + (3.5, -2.0)
                values = np.exp(-((x[None, :] - spot[0]) ** 2 + (y[:, None] - spot[1]) ** 2) / 0.8)
                stack = image([values], x=x, y=y)
                for angle, flips in ((30.0, {}), (-120.0, {}), (90.0, {}), (30.0, {"flip_y": True}), (30.0, {"flip_x": True})):
                    turned = image_operations.rotate_stack(stack, angle, **flips)
                    dx, dy = 3.5 * (-1 if "flip_x" in flips else 1), -2.0 * (-1 if "flip_y" in flips else 1)
                    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                    weight = np.nan_to_num(turned.data[0])
                    found = (
                        float(np.sum(weight * turned.x_coords) / weight.sum()),
                        float(np.sum(weight * turned.y_coords[:, None]) / weight.sum()),
                    )
                    np.testing.assert_allclose(found, (10.5 + dx * c + dy * s, 8.0 + dy * c - dx * s), atol=0.01)
                    self.assertAlmostEqual(abs(turned.x_coords[1] - turned.x_coords[0]), 0.25, places=9)
                    # The corners of the 15 by 20 µm image: the size it needs.
                    wide = 15.0 * abs(c) + 20.0 * abs(s)
                    self.assertAlmostEqual(float(np.ptp(turned.x_coords)), wide, delta=0.2501)

    def test_straight_lines_stay_straight_at_other_sizes(self) -> None:
        # Values a + b x + c y + d z on uneven, falling axes are given back at
        # every new place, the ends included; gaps stay where they are.
        z, y, x = np.array([2.0, 5.0, 6.0]), np.array([4.0, 3.0, 1.0, 0.5]), np.array([0.0, 1.0, 1.5, 4.0, 4.5])

        def plane(z, y, x):
            return 1.0 + 0.5 * z[:, None, None] - 2.0 * y[:, None] + 3.0 * x

        for method in ("linear", "cubic"):
            result = image_operations.resample_stack(image(plane(z, y, x), x=x, y=y, z=z), (5, 7, 3), method=method, source_name="w")
            np.testing.assert_allclose(result.y_coords, np.linspace(4.0, 0.5, 7))
            np.testing.assert_allclose(result.data, plane(np.linspace(2.0, 6.0, 5), result.y_coords, np.linspace(0.0, 4.5, 3)), atol=1e-9)
        values = plane(z, y, x)
        values[0, 1, 3] = np.nan  # at x 4: between 1.5 and 4.5 nothing can be known
        result = image_operations.resample_stack(image(values, x=x, y=y, z=z), (3, 4, 10), method="linear", source_name="w")
        self.assertEqual(np.isnan(result.data).sum(axis=(0, 1)).tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
        self.assertEqual(image_operations.resample_stack(image(values, x=x, y=y, z=z), (1, 1, 1), source_name="w").data[0, 0, 0], values[0, 0, 0])
        with self.assertRaisesRegex(ValueError, "singleton"):
            image_operations.resample_stack(image(values[:, :1], x=x), (3, 2, 5), source_name="w")
        with self.assertRaisesRegex(ValueError, "nearest, linear, or cubic"):
            image_operations.resample_stack(image(values), (3, 2, 5), method="best", source_name="w")

    def test_a_background_line_by_line(self) -> None:
        random = np.random.default_rng(2)
        values = random.normal(size=(6, 9))
        x, y = np.arange(9.0), np.arange(6.0)
        stack = image([values])
        rows = image_operations.remove_background(stack, method="x_profile", order=2).data[0]
        columns = image_operations.remove_background(stack, method="y_profile", order=1).data[0]
        for row in range(6):
            np.testing.assert_allclose(rows[row], values[row] - np.polyval(np.polyfit(x, values[row], 2), x), atol=1e-9)
        for column in range(9):
            line = values[:, column]
            np.testing.assert_allclose(columns[:, column], line - np.polyval(np.polyfit(y, line, 1), y), atol=1e-9)
        # Along a drawn line at 45°, in bands one pixel wide from the outermost
        # pixel on (one diagonal, or two 0.7 px apart): each its own line.
        slanted = image_operations.remove_background(stack, method="drawn_profile", order=1, line_points=((1.0, 1.0), (4.0, 4.0))).data[0]
        across, along = np.subtract.outer(y, x) / math.sqrt(2.0), np.add.outer(y, x)
        bands = np.floor(across - across.min() + 0.5)
        self.assertEqual(np.unique(bands).size, 10)
        for band in range(1, 9):
            line, place = values[bands == band], along[bands == band]
            np.testing.assert_allclose(slanted[bands == band], line - np.polyval(np.polyfit(place, line, 1), place), atol=1e-9)
        # Fitted in an area, the lines beside it take those of its border.
        inside = image_operations.remove_background(stack, method="x_profile", order=1, fit_roi=(2, 1, 5, 3)).data[0]
        for row, fitted in ((0, 1), (1, 1), (3, 3), (5, 3)):
            line = np.polyfit(x[2:7], values[fitted, 2:7], 1)
            np.testing.assert_allclose(inside[row], values[row] - np.polyval(line, x), atol=1e-9)
        # A surface of order 2 with a gap: all six terms go.
        grid_y, grid_x = np.meshgrid(y, x, indexing="ij")
        surface = 3.0 - grid_x + 2.0 * grid_y + 0.3 * grid_x**2 - 0.1 * grid_x * grid_y + 0.7 * grid_y**2
        surface[2, 3] = np.nan
        flat = image_operations.remove_background(image([surface]), method="surface", order=2).data[0]
        np.testing.assert_allclose(flat[np.isfinite(flat)], 0.0, atol=1e-9)
        self.assertEqual(int(np.isnan(flat).sum()), 1)
        np.testing.assert_allclose(  # order 1 as numpy fits it
            image_operations.remove_background(stack, method="surface").data[0],
            (values.ravel() - (design := np.column_stack([np.ones(54), grid_x.ravel(), grid_y.ravel()])) @ np.linalg.lstsq(design, values.ravel(), rcond=None)[0]).reshape(6, 9),
            atol=1e-9,
        )
        for wrong in ({"method": "none"}, {"method": "surface", "order": -1}, {"method": "drawn_profile"},
                      {"method": "drawn_profile", "line_points": ((1, 1), (1, 1))}, {"method": "surface", "fit_roi": (9, 0, 3, 3)}):
            with self.assertRaises(ValueError):
                image_operations.remove_background(stack, **wrong)

    def test_filters_and_flattening_by_their_kernels(self) -> None:
        values = np.random.default_rng(7).uniform(1.0, 3.0, (7, 8))
        stack = image([values, 2.0 * values])
        padded = np.pad(values, 1, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        weights = np.exp(-(1.17**2) * np.array([1.0, 0.0, 1.0]))
        weights = np.outer(weights, weights) / weights.sum() ** 2
        expected = {
            "average": windows.mean(axis=(2, 3)), "median": np.median(windows, axis=(2, 3)), "gaussian": np.sum(windows * weights, axis=(2, 3)),
        }
        sigma = np.exp(-0.5 * (np.array([1.0, 0.0, 1.0]) / 0.7) ** 2)
        blurred = np.sum(windows * np.outer(sigma, sigma) / sigma.sum() ** 2, axis=(2, 3))
        for method, result in {**expected, "unsharp": 2.0 * values - blurred}.items():
            filtered = image_operations.apply_image_filter(stack, method=method, size=3, passes=1, sigma=0.7)
            np.testing.assert_allclose(filtered.data[0], result, atol=1e-12, err_msg=method)
            np.testing.assert_allclose(filtered.data[1], 2.0 * result, atol=1e-12)
        close, far = np.meshgrid([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
        near = np.exp(-(close + far) / (2.0 * 0.7**2) - (windows - values[..., None, None]) ** 2 / (2.0 * 0.7**2)) * ((close + far) < 2.0)
        bilateral = image_operations.apply_image_filter(stack, method="bilateral", size=3, passes=1, sigma=0.7, apply_all_layers=False, current_index=1)
        np.testing.assert_array_equal(bilateral.data[0], values)  # only the layer asked for
        doubled = 2.0 * windows
        near = np.exp(-(close + far) / (2.0 * 0.7**2) - (doubled - 2.0 * values[..., None, None]) ** 2 / (2.0 * 0.7**2)) * ((close + far) < 2.0)
        np.testing.assert_allclose(bilateral.data[1], np.sum(near * doubled, axis=(2, 3)) / near.sum(axis=(2, 3)), atol=0.01)
        # Flatten: less the background, or over it (its mean 1).
        for method, background in expected.items():
            one = image_operations.remove_background_by_flattening(stack, size=3, passes=1, method=method)
            np.testing.assert_allclose(one.data[0], values - background, atol=1e-12)
            ratio = image_operations.remove_background_by_flattening(stack, size=3, passes=1, method=method, kind="multiplicative")
            np.testing.assert_allclose(ratio.data[1], 2.0 * values / (background / background.mean()), atol=1e-12)
        twice = image_operations.remove_background_by_flattening(stack, size=3, passes=2, method="average")
        again = np.lib.stride_tricks.sliding_window_view(np.pad(expected["average"], 1, mode="edge"), (3, 3)).mean(axis=(2, 3))
        np.testing.assert_allclose(twice.data[0], values - again, atol=1e-12)
        for wrong in ({"size": 0}, {"size": 4}, {"passes": 0}, {"method": "x"}, {"kind": "x"}):
            with self.assertRaises(ValueError):
                image_operations.remove_background_by_flattening(stack, **{"size": 3, "passes": 1, "method": "median", **wrong})
        for wrong in ({"size": 2}, {"passes": 0}, {"method": "x"}, {"sigma": 0.0}, {"sigma": np.nan}):
            with self.assertRaises(ValueError):
                image_operations.apply_image_filter(stack, **{"size": 3, "passes": 1, "method": "median", **wrong})

    def test_edges_and_thresholds_by_hand(self) -> None:
        # A step of 2 from column 1 to 2 and one of 1 down from row 2 on.
        values = np.array([[0, 0, 2, 2, 2], [0, 0, 2, 2, 2], [1, 1, 3, 3, 3], [1, 1, 3, 3, np.nan]], float)
        stack = image([values, -values])
        for method, centre, step in (("sobel", 2, 4.0), ("scharr", 10, 16.0)):
            edges = image_operations.detect_image_edges(stack, method=method).data
            dx, dy = 2.0 * step, 1.0 * step  # weights 1 2 1 or 3 10 3 on the two sides
            self.assertAlmostEqual(edges[0, 0, 1], dx)
            self.assertAlmostEqual(edges[0, 2, 0], dy)
            self.assertAlmostEqual(edges[0, 1, 1], math.hypot(dx, dy))
            self.assertAlmostEqual(edges[1, 1, 1], math.hypot(dx, dy))
            self.assertAlmostEqual(edges[0, 0, 4], 0.0)
            self.assertEqual(np.isnan(edges[0]).sum(), 1)
        laplacian = image_operations.detect_image_edges(stack, method="laplacian", size=1).data[0]
        self.assertEqual((laplacian[0, 1], laplacian[0, 2], laplacian[1, 0], laplacian[1, 2]), (2.0, 2.0, 1.0, 1.0))
        self.assertEqual(set(np.unique(image_operations.detect_image_edges(stack, method="canny", threshold_low=5, threshold_high=9).data[0, :3])), {0.0, 255.0})
        for wrong in ({"method": "x"}, {"method": "sobel", "size": 9}, {"method": "canny", "threshold_low": 9, "threshold_high": 5}):
            with self.assertRaises(ValueError):
                image_operations.detect_image_edges(stack, **wrong)
        # The mean of the nineteen is 30/19, their median 2.
        mean = image_operations.threshold_image_stack(stack, method="mean", output="zero_below").data
        np.testing.assert_array_equal(mean[0], np.where(values > 30 / 19, values, np.where(np.isnan(values), np.nan, 0.0)))
        median = image_operations.threshold_image_stack(stack, method="median", polarity="dark", output="zero_above").data
        np.testing.assert_array_equal(median[0], np.where(values <= 2.0, 0.0, values))
        manual = image_operations.threshold_image_stack(stack, method="manual", threshold=-1.0, apply_all_layers=False, current_index=1).data
        np.testing.assert_array_equal(manual[0], values)
        np.testing.assert_array_equal(manual[1], np.where(np.isnan(values), np.nan, (-values >= -1.0).astype(float)))
        self.assertEqual(int(np.nansum(image_operations.threshold_image_stack(stack, method="manual").data[0])), 19)
        for wrong in ({"method": "x"}, {"method": "mean", "polarity": "x"}, {"method": "mean", "output": "x"}, {"method": "manual", "threshold": np.inf}):
            with self.assertRaises(ValueError):
                image_operations.threshold_image_stack(stack, **wrong)

    def test_the_centre_of_a_histogram(self) -> None:
        random = np.random.default_rng(1)
        # Two domains: the centre is that of the larger one, not the mean.
        values = np.concatenate([random.normal(0.03, 0.004, 9000), random.normal(-0.05, 0.004, 1000)]).reshape(100, 100)
        centre, fitted = image_operations.gaussian_histogram_centre(values)
        self.assertTrue(fitted)
        self.assertAlmostEqual(centre, 0.03, delta=0.0005)
        self.assertEqual(image_operations.gaussian_histogram_centre(np.full((3, 3), 2.0)), (2.0, False))
        centred, shifts, unfitted = image_operations.centre_stack_histograms(image([values, np.full((100, 100), np.nan)]))
        self.assertEqual((shifts, unfitted), ([centre, 0.0], [1]))
        np.testing.assert_allclose(centred.data[0], values - centre, atol=1e-15)


class MomentumNumbers(unittest.TestCase):
    """k = 0.512317 √Ekin sin α and its inverse, forward from the angles."""

    K = 0.5123167

    def test_a_photon_energy_scan(self) -> None:
        photon = np.array([90.0, 80.0, 72.0, 60.0, 50.0])  # falling, uneven
        angles = np.linspace(-12.0, 14.0, 53)
        energies = np.array([0.0, 1.5])  # binding energies
        values = 5.0 + 0.4 * photon[None, :, None] + 0.3 * angles[None, None, :] + energies[:, None, None]
        stack = image(np.repeat(values, 1, axis=0), x=angles, y=photon, z=energies, units=("eV", "eV", "deg"))
        for kind, sign in (("binding", 1.0), ("fermi", -1.0)):
            settings = k_conversion.KSettings(
                "z", "x", kind, work_function=4.4, angle_zero=1.0, second="photon", second_axis="y", inner_potential=12.0, points=201, second_points=161,
            )
            result = k_conversion.convert(stack, settings)
            self.assertEqual((result.axis_label("x"), result.axis_label("y")), ("k (1/Å)", "kz (1/Å)"))
            kinetic = photon[None, :] - 4.4 - sign * energies[:, None]
            alpha = np.radians(angles - 1.0)
            # The ends of the axes: all that was measured.
            self.assertAlmostEqual(result.x_coords[0], -self.K * math.sqrt(kinetic.max()) * math.sin(math.radians(13.0)), places=5)
            self.assertAlmostEqual(result.x_coords[-1], self.K * math.sqrt(kinetic.max()) * math.sin(math.radians(13.0)), places=5)
            self.assertAlmostEqual(result.y_coords[-1], self.K * math.sqrt(kinetic.max() + 12.0), places=5)
            self.assertAlmostEqual(result.y_coords[0], self.K * math.sqrt(kinetic.min() * math.cos(math.radians(13.0)) ** 2 + 12.0), places=5)
            for layer, row, column in ((0, 1, 5), (1, 2, 40), (0, 3, 26), (1, 3, 12)):
                k = self.K * math.sqrt(kinetic[layer, row]) * math.sin(alpha[column])
                kz = self.K * math.sqrt(kinetic[layer, row] * math.cos(alpha[column]) ** 2 + 12.0)
                place = [[np.interp(kz, result.y_coords, np.arange(161))], [np.interp(k, result.x_coords, np.arange(201))]]
                self.assertAlmostEqual(map_coordinates(result.data[layer], place, order=1)[0], values[layer, row, column], delta=0.02)

    def test_two_angles_on_a_falling_axis_with_a_gap(self) -> None:
        tilt, angles = np.linspace(8.0, -6.0, 29), np.linspace(-10.0, 10.0, 41)
        kinetic = 21.0
        values = 50.0 + tilt[:, None] + 2.0 * angles
        for geometry in ("tilt", "deflector"):
            stack = image([values], x=angles, y=tilt, z=[kinetic], units=("eV", "deg", "deg"))
            settings = k_conversion.KSettings("z", "x", second="angle", second_axis="y", geometry=geometry, points=81, second_points=57)
            result = k_conversion.convert(stack, settings)
            for row, column in ((3, 4), (14, 20), (20, 33)):
                a, b = math.radians(angles[column]), math.radians(tilt[row])
                if geometry == "tilt":
                    k = np.array([math.sin(a), math.cos(a) * math.sin(b)])
                else:
                    k = np.array([a, b]) * math.sin(math.hypot(a, b)) / math.hypot(a, b) if a or b else np.zeros(2)
                k *= self.K * math.sqrt(kinetic)
                place = [[np.interp(k[1], result.y_coords, np.arange(57))], [np.interp(k[0], result.x_coords, np.arange(81))]]
                self.assertAlmostEqual(map_coordinates(result.data[0], place, order=1)[0], values[row, column], delta=0.02)
        for changes, words in (
            ({"second": "field"}, "Unknown second axis"), ({"energy_axis": "x"}, "an axis each"), ({"energy_axis": "t"}, "an axis each"),
            ({"geometry": "x"}, "Unknown geometry"), ({"energy_kind": "binding"}, "not positive"), ({"angle_zero": 81.0}, "90°"),
        ):
            with self.assertRaisesRegex(ValueError, words):
                k_conversion.convert(stack, replace(settings, **changes))
        twice = image([values], x=np.r_[angles[:-1], angles[-2]], y=tilt, z=[kinetic], units=("eV", "deg", "deg"))
        with self.assertRaisesRegex(ValueError, "rise or fall"):
            k_conversion.convert(twice, settings)

    def test_what_the_dialog_reads_of_a_photon_scan(self) -> None:
        stack = image(np.zeros((2, 3, 5)), x=[2.0, 4.0, 6.0, 8.0, 10.0], y=[60.0, 70.0, 95.0], z=[-1.0, 0.0], units=("eV", "eV", "deg"))
        extent = k_conversion.k_extent(stack, k_conversion.KSettings("z", "x", "fermi", work_function=5.0, second="photon", second_axis="y"))
        self.assertEqual(extent["kinetic_eV"], (54.0, 90.0))
        np.testing.assert_allclose(extent["angles_deg"], (2.0, 10.0))
        np.testing.assert_allclose(extent["k"], (self.K * math.sqrt(54.0) * math.sin(math.radians(2.0)), self.K * math.sqrt(90.0) * math.sin(math.radians(10.0))), rtol=1e-6)


class StxmNumbers(unittest.TestCase):
    def test_optical_density_of_every_kind_of_i0(self) -> None:
        counts = np.random.default_rng(3).integers(1, 900, (3, 4, 5))
        counts[1, 2, 2] = 0
        spectrum, picture = np.array([1000.0, 1500.0, 1200.0]), 1000.0 + np.arange(20.0).reshape(4, 5)
        for i0, full in ((800, np.full((3, 4, 5), 800.0)), (spectrum, np.broadcast_to(spectrum[:, None, None], (3, 4, 5))),
                         (picture, np.broadcast_to(picture, (3, 4, 5))), (np.broadcast_to(picture, (3, 4, 5)) * 2.0, np.broadcast_to(picture, (3, 4, 5)) * 2.0)):
            density, without = stxm.optical_density(counts, i0)
            with np.errstate(divide="ignore"):
                expected = np.log(full) - np.log(counts)
            expected[1, 2, 2] = np.nan
            np.testing.assert_allclose(density, expected, rtol=1e-6)
            self.assertEqual(without, 1)
        self.assertEqual(stxm.optical_density(counts[0], 800)[0].shape, (1, 4, 5))
        self.assertTrue(np.isnan(stxm.optical_density(counts, -1.0)[0]).all())
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        values = counts.astype(float)
        values[2, 1, 2] = np.nan
        np.testing.assert_allclose(stxm.i0_from_mask(values, mask), [np.mean(counts[0][mask]), np.mean(counts[1][mask]), np.nanmean(values[2, 1:3, 2:4])])
        values[2, 1:3, 2:4] = np.nan
        with self.assertRaisesRegex(ValueError, "no values on some layers"):
            stxm.i0_from_mask(values, mask)

    def test_the_layers_of_an_element_map(self) -> None:
        data = np.array([1.0, 2.0, 4.0, 3.0, 9.0, 27.0, 20.0])[:, None, None] * np.array([[1.0, 2.0]])
        np.testing.assert_allclose(stxm.element_map(data, 0, 5), [[26.0, 52.0]])
        np.testing.assert_allclose(stxm.element_map(data, 0, 5, 1), [[56 / 3 - 1.5, 2 * (56 / 3 - 1.5)]], rtol=1e-6)  # layers 0-1 and 4-6
        np.testing.assert_allclose(stxm.element_map(data, 5, 2, 1, intensities=True), [[-math.log(3.0 / (56 / 3))] * 2], rtol=1e-6)
        self.assertTrue(np.isnan(stxm.element_map(-data, 0, 5, intensities=True)).all())
        np.testing.assert_allclose(stxm.element_map(1e-12 * data, 0, 5, intensities=True), [[-math.log(27.0)] * 2], rtol=1e-6)  # currents in A
        for arguments, words in (((0, 7), "outside the stack \\(0–6\\)"), ((-1, 3), "outside"), ((3, 3), "different layers"), ((2, 4, 1), "overlap")):
            with self.assertRaisesRegex(ValueError, words):
                stxm.element_map(data, *arguments)

    def test_an_i0_spectrum_against_the_energies(self) -> None:
        layers = np.array([700.0, 702.0, 705.0, 706.0])
        stack = image(np.zeros((4, 2, 2)), z=layers)
        values = np.array([1.0, 2.0, 3.0, 4.0])
        for energies, units, expected in (
            (layers / 1000.0, "keV", values), (layers[::-1], "eV", values[::-1]), (layers + 0.06, "eV", values),
            (None, "eV", values), (layers + 50.0, "", values), ([1.0, 2.0, 3.0, 4.0], "nm", values),
        ):
            np.testing.assert_array_equal(stxm.match_i0_spectrum(values, energies, units, stack), expected)
        with self.assertRaisesRegex(ValueError, "layer 3: 709 eV and 706 eV"):
            stxm.match_i0_spectrum(values, [700.0, 702.5, 705.0, 709.0], "eV", stack)

    def test_amounts_that_cannot_be_negative(self) -> None:
        # Against scipy's NNLS, pixel by pixel; the offset may be negative.
        random = np.random.default_rng(9)
        energies = np.linspace(700.0, 720.0, 12)
        spectra = [stxm_fit.Reference(name, energies, 0.3 + bump(energies, centre, 4.0, 1.0)) for name, centre in (("a", 705.0), ("b", 711.0), ("c", 716.0))]
        design = np.column_stack([reference.values for reference in spectra])
        data = (design @ random.normal(0.4, 0.8, (3, 12)) + random.normal(0.0, 0.1, (12, 12))).reshape(12, 3, 4)
        for offset in (False, True):
            result = stxm_fit.fit_references(data, energies, spectra, offset=offset)
            for pixel in range(12):
                row, column = divmod(pixel, 4)
                y = data[:, row, column]
                matrix = np.column_stack([design, np.ones(12), -np.ones(12)]) if offset else design
                found, misfit = nnls(matrix, y)
                np.testing.assert_allclose(result.maps[:, row, column], found[:3], atol=1e-8)
                self.assertAlmostEqual(result.residual[row, column], misfit / math.sqrt(12.0), places=9)
                if offset:
                    self.assertAlmostEqual(result.offset[row, column], found[3] - found[4], places=8)
                    np.testing.assert_allclose(stxm_fit._nonnegative_one(np.column_stack([design, np.ones(12)]), y, free_last=True)[:3], found[:3], atol=1e-8)
        free = stxm_fit.fit_references(data, energies, spectra, nonnegative=False, energy_range=(716.0, 702.0))
        used = (energies >= 702.0) & (energies <= 716.0)
        self.assertEqual(free.used.tolist(), used.tolist())
        np.testing.assert_allclose(free.maps.reshape(3, 12), np.linalg.lstsq(design[used], data.reshape(12, 12)[used], rcond=None)[0], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "more energies than unknowns \\(4\\)"):
            stxm_fit.fit_references(data, energies, spectra, offset=True, energy_range=(energies[2], energies[5]))


class ComplexAndFourierNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_ramp_of_the_phase(self) -> None:
        rows, columns = np.indices((20, 30))
        ramp = 0.7 * columns - 1.9 * rows + 2.5
        size = 1.0 + 0.5 * np.sin(columns) ** 2
        values = size * np.exp(1j * ramp)
        values[4, 7] = np.nan
        values[5, 5] = 0.0
        for weighted in (True, False):
            for region in (None, (3, -2, 9, 12)):
                fit = complex_data.phase_ramp_fit(values, weighted=weighted, region=region)
                np.testing.assert_allclose(fit, (0.7, -1.9, 2.5), atol=1e-9)
        left = complex_data.remove_phase_ramp(values, fit)
        np.testing.assert_allclose(left[np.isfinite(left)], size[np.isfinite(left)] * (values[np.isfinite(left)] != 0), atol=1e-9)
        # Bright pixels count for more when weighted: 3 at 0.4 rad, 1 at 0.
        two = np.array([[3.0 * np.exp(0.4j), 1.0], [3.0 * np.exp(0.4j), 1.0]])
        _a, _b, offset = complex_data.phase_ramp_fit(two, plane=False)
        self.assertAlmostEqual(offset, math.atan2(3.0 * math.sin(0.4), 3.0 * math.cos(0.4) + 1.0), places=12)
        self.assertAlmostEqual(complex_data.phase_ramp_fit(two, plane=False, weighted=False)[2], 0.2, places=12)
        for wrong in (np.zeros((4, 4), complex), np.full((4, 4), np.nan, complex), np.ones((2, 3, 4), complex)):
            with self.assertRaises(ValueError):
                complex_data.phase_ramp_fit(wrong)
        with self.assertRaisesRegex(ValueError, "cancel"):
            complex_data.phase_ramp_fit(np.array([[1.0, -1.0]], complex), plane=False)
        colors = complex_data.hue_rgb(np.array([0.0, math.pi / 3.0, -math.pi / 3.0, math.pi, 2.0 * math.pi / 3.0, np.nan]))
        np.testing.assert_allclose(colors, [[0, 1, 1], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [0, 0, 0]], atol=1e-6)  # cyan, blue, green, red, magenta

    def test_axes_of_the_two_parts(self) -> None:
        first = image(np.ones((1, 2, 3)), x=[0.0, -5.0, -10.0])
        second = image(np.full((1, 2, 3), 90.0), x=[0.0, -5.0, -10.0], name="p")
        turned = complex_data.combine_stacks(first, second, "magnitude_phase", degrees=True)
        np.testing.assert_allclose(turned.data, np.full((1, 2, 3), 1j), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "x axes"):
            complex_data.combine_stacks(first, image(np.ones((1, 2, 3)), x=[0.0, -5.0, -10.1]), "real_imaginary")

    def test_waves_taken_out_and_shapes_of_a_mask(self) -> None:
        rows, columns = np.indices((24, 32))
        along, down = np.cos(2.0 * np.pi * 3.0 * columns / 32.0), np.sin(2.0 * np.pi * 5.0 * rows / 24.0)
        # On an axis in steps of 0.5: 3 periods in 16 µm are 0.1875 per µm.
        stack = image([3.0 + along + 2.0 * down], x=0.5 * np.arange(32), y=-0.25 * np.arange(24))
        window = fft_filter.FFTFilterWindow("a", stack)
        try:
            wave, across = 3.0 / 16.0, 5.0 / 6.0
            shapes = {
                "circle": {"type": "circle", "center": [wave, 0.0], "radius": 0.03},
                "ellipse": {"type": "ellipse", "bounds": [wave + 0.05, 0.1, wave - 0.05, -0.1]},
                "rectangle": {"type": "rectangle", "bounds": [wave, -0.01, wave + 0.01, 0.01]},
                "freehand": {"type": "freehand", "points": [[wave - 0.03, -0.1], [wave + 0.03, -0.1], [wave, 0.12]]},
            }
            for name, shape in shapes.items():
                window.set_layer(0)
                window._shapes[:] = [shape]
                window.cmb_effect.setCurrentIndex(window.cmb_effect.findData("remove"))
                np.testing.assert_allclose(window.apply_filtering(), 3.0 + 2.0 * down, atol=1e-9, err_msg=name)
                window.cmb_effect.setCurrentIndex(window.cmb_effect.findData("allow"))
                np.testing.assert_allclose(window.apply_filtering(), along, atol=1e-9, err_msg=name)
                self.assertIn(f"{100.0 * 2 / (24 * 32):.2f}%", window.status.text())
            window._shapes[:] = [{"type": "circle", "center": [0.0, across], "radius": 0.02}]
            np.testing.assert_allclose(window.apply_filtering(), 2.0 * down, atol=1e-9)
            # A drawn outline against scikit-image's points in a polygon.
            outline = np.array([[0.05, 0.1], [0.6, 0.35], [0.4, 1.3], [0.33, 0.6], [-0.2, 1.1]])
            grid = np.column_stack([axis.ravel() for axis in np.meshgrid(window._frequency_x, window._frequency_y)])
            np.testing.assert_array_equal(window._polygon_mask(outline).ravel(), points_in_poly(grid, outline))
            self.assertFalse(window._polygon_mask(outline[:2]).any())
        finally:
            dispose(window)

    def test_the_curvature_of_a_band(self) -> None:
        # Zhang et al. (2011): f'' / (C0 + f'^2)^1.5 with C0 a share of the largest f'^2.
        x = np.array([0.0, 1.0, 2.0, 4.0, 5.0, 7.0, 8.0])
        values = np.array([x**2, 3.0 * x**2, np.full(7, 5.0)])[:, None, :] * np.ones((1, 2, 1))
        slope = np.gradient(x**2, x)
        result = band_sharpen.sharpen_stack(image(values, x=x), "curvature", ("x",), factor=0.2, negate=False)
        for layer, scale in ((0, 1.0), (1, 3.0)):  # C0 of each layer
            squares = (scale * slope) ** 2
            np.testing.assert_allclose(result.data[layer, 0], 2.0 * scale / (0.2 * squares.max() + squares) ** 1.5, rtol=1e-9)
        np.testing.assert_array_equal(result.data[2], 0.0)
        np.testing.assert_allclose(band_sharpen.sharpen_stack(image(values, x=x), "second", ("x",)).data[1], -6.0)
        self.assertAlmostEqual(band_sharpen.largest_squared_slope(image(values, x=x), ("x",)), float(np.max(9.0 * slope**2)))
        # Through the layers one C0 for all of them.
        z = np.arange(5.0)
        stack = image(np.multiply.outer(z**2, np.array([[1.0, 2.0, 0.0]])), z=z)
        through = band_sharpen.sharpen_stack(stack, "curvature", ("z",), factor=0.1, negate=False).data
        slopes = np.gradient(z**2)
        np.testing.assert_allclose(through[:, 0, 0], 2.0 / (0.1 * 4.0 * slopes.max() ** 2 + slopes**2) ** 1.5)
        # A value there twice has no step: two axes go by the pixels then.
        twice = image(np.random.default_rng(0).normal(size=(1, 5, 6)), x=[0.0, 1.0, 1.0, 2.0, 2.5, 3.0])
        self.assertTrue(np.isfinite(band_sharpen.sharpen_stack(twice, "laplacian", ("x", "y"), width=3).data).all())
        for axes, layer, shown in ((("x",), 9, ("x", "y", {"z": 4})), (("z",), 0, ("x", "z", {"y": 0})), (("x", "z"), 0, ("x", "z", {"y": 0})),
                                   (("y", "z"), 0, ("y", "z", {"x": 1}))):
            plane, *rest = band_sharpen.preview_plane(stack, axes, layer)
            self.assertEqual(tuple(rest), shown)
            self.assertEqual(plane.shape, {"y": (1, 3), "z": (5, 3 if shown[0] == "x" else 1)}[shown[1]])


class UnevenSharpeningNumbers(unittest.TestCase):
    """A slope on an axis whose steps change had false lines there: the box
    mean lay beside its pixel."""

    ENERGIES = np.r_[np.arange(700.0, 706.0, 0.5), np.arange(706.0, 710.0, 0.1), np.arange(710.0, 716.0, 0.5)]

    def test_a_slope_has_no_lines_and_a_peak_one(self) -> None:
        energies = self.ENERGIES
        for axis in (energies, energies[::-1]):
            stack = image([np.multiply.outer(np.ones(4), 3.0 * (axis - 700.0) + bump(axis, 708.0, 1.0, 2.0) * peak) for peak in (0.0, 1.0)], x=axis)
            for method in ("second", "curvature"):
                result = band_sharpen.sharpen_stack(stack, method, ("x",), width=3, times=2).data[:, 1]
                np.testing.assert_allclose(result[0, 4:-4], 0.0, atol=1e-6)
            second = band_sharpen.sharpen_stack(stack, "second", ("x",), width=3, times=1).data[1, 1]
            self.assertAlmostEqual(axis[np.argmax(second)], 708.0, places=6)
            self.assertAlmostEqual(second.max(), 2.0 * 8.0 * math.log(2.0), delta=0.08 * 11.1)  # height · 8 ln 2 / width²
            slope = band_sharpen.largest_squared_slope(stack, ("x",), width=3, times=2)
            expected = band_sharpen.sharpen_stack(stack, "curvature", ("x",), width=3, times=2, factor=0.1).data
            again = band_sharpen.sharpen_array(stack.data, "curvature", (2,), coords=(axis,), width=3, times=2, factor=0.1, c0=0.1 * slope)
            np.testing.assert_allclose(again[1], expected[1])  # what the preview takes

    def test_two_axes_in_mean_steps(self) -> None:
        # 3 E + k²: only the momentum bends, by 2 per pixel squared.
        k = np.arange(-4.0, 5.0)
        stack = image([3.0 * self.ENERGIES + k[:, None] ** 2, (3.0 * self.ENERGIES + k[:, None] ** 2) * 2.0], x=self.ENERGIES, y=k)
        inner = np.s_[:, 2:-2, 4:-4]
        for width in (1, 3):
            result = band_sharpen.sharpen_stack(stack, "laplacian", ("x", "y"), width=width, negate=False).data
            np.testing.assert_allclose(result[inner], np.array([2.0, 4.0])[:, None, None] * np.ones(result[inner].shape), atol=1e-6)
        # The 2D curvature as Zhang et al. write it, a slope of 3 eV per mean step.
        along, across = 3.0 * np.diff(self.ENERGIES).mean(), 2.0 * k[2:-2]
        curved = band_sharpen.sharpen_stack(stack, "curvature2d", ("x", "y"), factor=0.2, negate=False).data[0]
        c = 1.0 / (0.2 * (along**2 + 7.0**2))  # the steepest: 7 between the last two of k²
        expected = (1.0 + c * along**2) * 2.0 / (1.0 + c * along**2 + c * across**2) ** 1.5
        np.testing.assert_allclose(curved[2:-2, 4:-4], expected[:, None] * np.ones((5, self.ENERGIES.size - 8)), rtol=1e-6)


class CompositeNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_colors_from_levels(self) -> None:
        values = np.array([[0.0, 1.0, 2.0, 3.0, 5.0, np.nan]])
        np.testing.assert_allclose(rgb_composite.channel_intensity(values, 1.0, 5.0), [[0, 0, 0.25, 0.5, 1, 0]])
        np.testing.assert_allclose(rgb_composite.channel_intensity(values, 1.0, 5.0, 2.0), [[0, 0, 0.5, math.sqrt(0.5), 1, 0]])
        np.testing.assert_allclose(rgb_composite.channel_intensity(values, 5.0, 1.0), [[1, 1, 0.75, 0.5, 0, 0]])  # turned round
        np.testing.assert_allclose(rgb_composite.channel_intensity(values, 2.0, 2.0), [[0, 0, 0, 1, 1, 0]])
        np.testing.assert_allclose(rgb_composite.channel_intensity(values, 1.0, 5.0, np.nan), [[0, 0, 0.25, 0.5, 1, 0]])
        rgb = rgb_composite.compose_rgb([values, None, 5.0 - values], [(0.0, 5.0), (0.0, 1.0), (0.0, 5.0)])
        self.assertEqual(rgb.tolist(), [[[0, 0, 255], [51, 0, 204], [102, 0, 153], [153, 0, 102], [255, 0, 0], [0, 0, 0]]])
        many = np.r_[np.arange(101.0), np.nan]
        self.assertEqual(rgb_composite.auto_levels(many), (1.0, 99.0))
        self.assertEqual(rgb_composite.auto_levels([4.0] * 500 + [9.0]), (4.0, 9.0))
        self.assertEqual((rgb_composite.auto_levels([3.0, 3.0]), rgb_composite.auto_levels([np.nan])), ((3.0, 4.0), (0.0, 1.0)))

    def test_the_classes_of_three_maps(self) -> None:
        present = np.array([[code >> bit & 1 for code in range(8)] for bit in range(3)], float)
        codes = rgb_composite.overlap_codes(present[:, None, :], (1.0, 0.5, 0.2))
        self.assertEqual(codes.tolist(), [list(range(8))])  # at the threshold counts
        self.assertEqual(rgb_composite.class_names(["Fe", None, "Ni"]),
                         ["none", "Fe", "map 2", "Fe + map 2", "Ni", "Fe + Ni", "map 2 + Ni", "Fe + map 2 + Ni"])
        present[1, 3] = np.nan
        self.assertEqual(rgb_composite.overlap_codes(present[:, None, :], (1.0, 0.5, 0.2)).tolist(), [[0, 1, 2, -1, 4, 5, 6, 7]])
        # The legend: each disk in its color, two in their mix, all in the middle.
        spots = {1: (0.2, 0.4), 2: (0.8, 0.4), 4: (0.5, 0.8), 3: (0.5, 0.25), 5: (0.33, 0.56), 6: (0.67, 0.56), 7: (0.5, 0.47), 0: (0.03, 0.5)}
        for mode in ("classes", "rgb"):
            picture = rgb_composite.legend_pixmap(mode, "rgb", ["", "", ""]).toImage()
            self.assertEqual((picture.width(), picture.height()), (140, 140))
            for code, (x, y) in spots.items():
                expected = QColor(rgb_composite.CLASS_COLORS[code]) if mode == "classes" else QColor(*(255 * (code >> bit & 1) for bit in range(3)))
                self.assertEqual(picture.pixelColor(int(140 * x), int(140 * y)).name(), expected.name() if code else "#ffffff", (mode, code))
        two = rgb_composite.legend_pixmap("rgb", "rgb", ["", "", ""], present=(True, False, True)).toImage()
        self.assertEqual((two.pixelColor(70, 66).name(), two.pixelColor(112, 56).name()), ("#ff00ff", "#000000"))

    def test_the_split_of_two_groups_beside_a_few_wild_pixels(self) -> None:
        random = np.random.default_rng(5)
        clean = np.where(np.indices((100, 100))[0] < 60, 1.0, 3.0) + random.normal(0.0, 0.1, (100, 100))
        self.assertAlmostEqual(rgb_composite.otsu_threshold(clean), 2.0, delta=0.35)
        for wild in (((3, 4, 1e5),), ((3, 4, 1e5), (70, 8, -2e4)), ((3, 4, 1e5), (50, 50, 3e3), (70, 8, -2e4))):
            values = clean.copy()
            for row, column, value in wild:
                values[row, column] = value
            self.assertAlmostEqual(rgb_composite.otsu_threshold(values), 2.0, delta=0.35)
        # A particle of 3 x 3 pixels is no hot pixel: it keeps the split.
        values = np.ones((200, 200)) + random.normal(0.0, 0.01, (200, 200))
        values[50:53, 70:73] = 1000.0
        self.assertGreater(rgb_composite.otsu_threshold(values, 256), 100.0)
        self.assertEqual((rgb_composite.otsu_threshold([[np.nan]]), rgb_composite.otsu_threshold([[7.0, 7.0]])), (0.0, 7.0))
        for shape, whole in (("..#/.#./#..", True), ("##./##./...", False), ("###/.../...", False), ("#../.../..#", False), (".#./###/.#.", True)):
            mask = np.array([[cell == "#" for cell in row] for row in shape.split("/")])
            self.assertEqual(rgb_composite._holds_object(np.pad(mask, 2)), whole, shape)


class MeasuringNumbers(unittest.TestCase):
    def test_distances_angles_and_their_inverse(self) -> None:
        values = measurement_marks.mark_values([(1.0, 2.0), (4.0, -2.0), (1.0, -2.0)], 0.5)
        self.assertEqual((values["raw_dx"], values["raw_dy"], values["raw_distance"]), (3.0, -4.0, 5.0))
        self.assertEqual((values["scaled_dx"], values["scaled_dy"], values["scaled_distance"]), (1.5, -2.0, 2.5))
        self.assertAlmostEqual(values["reciprocal_dx"], 1 / 1.5)
        self.assertEqual((values["reciprocal_dy"], values["reciprocal_distance"], values["angle_degrees"]), (0.5, 0.4, 90.0))
        values = measurement_marks.mark_values([(0.0, 0.0), (2.0, 0.0), (1.0, 0.0)], two_pi=True)
        self.assertAlmostEqual(values["reciprocal_distance"], math.pi)
        self.assertEqual((values["reciprocal_dy"], values["angle_degrees"]), (math.inf, 180.0))
        values = measurement_marks.mark_values([(5.0, 1.0), (3.0, 1.0 + 2.0 * math.sqrt(3.0)), (1.0, 1.0)])
        self.assertAlmostEqual(values["angle_degrees"], 60.0)
        self.assertIsNone(measurement_marks.mark_values([(1.0, 1.0), (2.0, 1.0), (1.0, 1.0)])["angle_degrees"])
        record = {"kind": "distance", "space": "reciprocal", "points": [[0.0, 0.0], [4.0, 0.0]], "inverse_two_pi": True, "note": "a", "name": "q"}
        self.assertEqual(measurement_marks.mark_labels(record, "nm"), ("q = 1.570796 nm⁻¹  a", "q = 1.570796 nm⁻¹"))
        self.assertEqual(measurement_marks.mark_labels({**record, "inverse_two_pi": False, "name": "", "scale_factor": 2.0}, "nm")[1], "R = 0.125")

    def test_the_mean_and_the_sum_of_chunks(self) -> None:
        nan = np.nan
        chunks = [[1.0, nan, nan], [4.0, 6.0, nan], [10.0, 8.0, nan]]
        stack = ImageStack(np.array(chunks).reshape(3, 1, 1, 3), name="w")
        np.testing.assert_allclose(reduce_chunks(stack).data[0, 0], [5.0, 7.0, nan])
        np.testing.assert_allclose(reduce_chunks(stack, "sum").data[0, 0], [15.0, nan, nan])
        np.testing.assert_allclose(reduce_chunks(stack, "sum", [1, 2]).data[0, 0], [14.0, 14.0, nan])
        angles = stack.data_array.copy(data=np.array([[170.0, 80.0, 30.0], [190.0, 100.0, nan], [180.0, 120.0, 40.0]]).reshape(3, 1, 1, 3))
        angles.attrs.update(units="deg", quantity="angle")
        np.testing.assert_allclose(np.mod(reduce_chunks(ImageStack.from_xarray(angles, name="w")).data[0, 0], 360.0), [180.0, 100.0, 35.0], atol=1e-4)
        for wrong in (("median",), ("mean", [])):
            with self.assertRaises(ValueError):
                reduce_chunks(stack, *wrong)

    def test_lines_and_areas_of_a_slice(self) -> None:
        z, y, x = np.array([1.0, 2.0, 4.0]), np.array([3.0, 2.5, 2.0, 1.5, 1.0]), np.arange(6.0) * 0.25

        def place(z, y, x):
            return 100.0 * z + 10.0 * y + x

        stack = image(place(*np.meshgrid(z, y, x, indexing="ij")), x=x, y=y, z=z, units=("eV", "µm", "µm"))
        # Across y: x to the right, z up; a level line, an upright one, a slanted one in pixels.
        dimension, positions, plane, attrs = slice_profiles.line_plane(stack, "y", "x", "z", (0.25, 2.0), (1.0, 2.0))
        self.assertEqual((dimension, attrs["units"]), ("x", "µm"))
        np.testing.assert_allclose(plane, place(2.0, y[:, None], positions))
        dimension, positions, plane, _attrs = slice_profiles.line_plane(stack, "y", "x", "z", (0.5, 1.0), (0.5, 4.0))
        self.assertEqual(dimension, "z")
        np.testing.assert_allclose(plane, place(positions, y[:, None], 0.5))
        dimension, positions, plane, attrs = slice_profiles.line_plane(stack, "z", "x", "y", (0.0, 3.0), (1.0, 1.0), 3)
        length = math.hypot(1.0, 2.0)
        self.assertEqual((dimension, attrs["units"]), ("distance", "µm"))
        np.testing.assert_allclose(positions[[0, -1]], [0.0, length])
        np.testing.assert_allclose(plane[:, 2:-2], place(z[:, None], 3.0 - 2.0 * positions / length, positions / length)[:, 2:-2])
        # What a line three pixels wide takes: 1.5 pixels to each side.
        corners = slice_profiles.line_band(stack, "x", "y", (0.25, 2.5), (1.0, 2.5), 3)
        self.assertEqual(corners, [(0.25, 1.75), (1.0, 1.75), (1.0, 3.25), (0.25, 3.25)])
        self.assertEqual(slice_profiles.line_band(stack, "x", "y", (0.5, 2.0), (0.5, 2.0), 1), [(0.375, 2.25), (0.625, 2.25), (0.625, 1.75), (0.375, 1.75)])
        np.testing.assert_allclose(slice_profiles.area_curve(stack, "z", "x", "y", (0.3, 1.2, 0.5, 1.0)), place(z, 1.5, 0.5))
        self.assertTrue(np.isnan(slice_profiles.area_curve(stack, "z", "x", "y", (9.0, 9.0, 1.0, 1.0))).all())
        self.assertEqual([slice_profiles.averaged_range(*arguments) for arguments in ((5, 3, 10), (5, 4, 10), (0, 3, 10), (9, 4, 10))],
                         [(4, 6), (4, 7), (0, 1), (8, 9)])

    def test_the_pixels_of_an_area(self) -> None:
        x, y = 0.5 * np.arange(12), 6.0 - 0.5 * np.arange(10)
        grid_x, grid_y = np.meshgrid(x, y)
        outline = [[0.7, 1.8], [4.9, 2.2], [3.1, 5.4], [2.4, 3.3], [0.9, 5.1]]
        mask = analysis.area_mask({"type": "polygon", "points": outline}, x, y)
        np.testing.assert_array_equal(mask.ravel(), points_in_poly(np.column_stack([grid_x.ravel(), grid_y.ravel()]), outline))
        # A rectangle takes the pixels it touches, not those whose border it shares.
        mask = analysis.area_mask({"type": "rectangle", "bounds": (0.75, 2.3, 1.0, 0.5)}, x, y)
        self.assertEqual((np.flatnonzero(mask.any(axis=0)).tolist(), y[mask.any(axis=1)].tolist()), ([2, 3], [3.0, 2.5]))
        self.assertEqual(analysis.mask_pixel_bounds(mask), (2, 6, 2, 2))
        self.assertIsNone(analysis.mask_pixel_bounds(np.zeros((3, 3), bool)))


if __name__ == "__main__":
    unittest.main()
