"""The magnetization map (pyathina.magnetization_map, image_laying) on made-up
series whose truth is known (tests.magnetic_sample), and its two commands."""

from __future__ import annotations

import json
import tempfile
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import lru_cache
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from pyathina import image_laying, magnetization_map as mm
from pyathina.direction_maps import SIZE, directions_on_image, is_direction_map, mark_of
from pyathina.drawing import normalize_records
from pyathina.experiment import DRAWING_METADATA_KEY, Experiment
from pyathina.history_macro import Words, tried, written
from pyathina.image_frame import image_frame, turn_left
from pyathina.image_laying import Laying, Place, moved
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, is_angle_map, subset_layer_metadata
from pyathina.macros import MacroFile, names_for
from pyathina.project_io import _from_json_value, _json_value
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xmcd import _warp_image_with_affine
from tests.magnetic_sample import SIGNAL, Sample, apart, series, stack_of, turn

FIVE = (0.0, 72.0, 144.0, 216.0, 288.0)
SOURCES = {"w1": {"name": "Co_plus"}, "w2": {"name": "Co_minus"}}


@lru_cache(maxsize=None)
def sample(kind: str = "pads", seed: int = 1, size: int = 192) -> Sample:
    """A film with bare pads; "film" has none, "out" domains out of the plane, "nothing" no marks on it."""
    more = {
        "pads": {}, "film": {"pads": False}, "out": {"up": 0.35}, "nothing": {"grains": 0.0, "marks": 0, "pads": False},
        "two": {"pads": False, "directions": (30, -150)}, "only out": {"up": 1.0},
    }[kind]
    return Sample(seed, size, domains=int(200 * (size / 256) ** 2), **more)


@lru_cache(maxsize=None)
def usual():
    """A series of five images and its map, for the tests that change settings."""
    made = series(sample("out"), FIVE)
    settings = mm.Settings(FIVE, light=30.0, fov_rotation=25.0, zero=made.rectangles(2))
    return made, settings, mm.magnetization_map(stack_of(made.w1), stack_of(made.w2, "w2"), settings)


def squares(seed: int, size: int = 192, pitch: int = 44, side: int = 28, missing: float = 0.0) -> Sample:
    """An array of equal squares with a closed flux, which goes round this way
    or that by chance; a part of them ``missing``."""
    made = Sample(seed, size, grains=0.002, marks=0, pads=False)
    u, v = ((one + pitch / 2) % pitch - pitch / 2 for one in (made.right, made.above))
    column, row = (np.floor((one + pitch / 2) / pitch).astype(int) for one in (made.right, made.above))
    way = np.where(np.abs(u) > np.abs(v), np.where(u > 0, 90.0, -90.0), np.where(v > 0, 180.0, 0.0))
    way = np.radians(way + 180.0 * (np.random.default_rng(seed).random((40, 40)) < 0.5)[row, column])
    there = np.random.default_rng(seed + 1).random((40, 40))[row, column] >= missing
    inside = there & (np.maximum(np.abs(u), np.abs(v)) < side / 2)
    made.m = np.stack([ndimage.gaussian_filter(one * inside, 1.0) for one in (np.cos(way), np.sin(way), 0.0 * way)])
    made.bright = made.bright * (0.7 + 0.5 * ndimage.gaussian_filter(inside.astype(float), 0.8))
    made.inside = ndimage.binary_erosion(sum(np.hypot(*np.gradient(one)) for one in made.m) < 0.02, iterations=2) & inside
    return made


def off(result: mm.MagnetizationMap, made) -> tuple[float, float, float, float]:
    """(mean and scatter of the direction's error, the scatter that was told, the share of the pixels kept)."""
    error = apart(result.angle, made.direction)
    known = np.isfinite(error)
    told = result.angle_error[known]
    return (
        float(error[known].mean()), float(np.sqrt(np.mean(error[known] ** 2))), float(np.sqrt(np.mean(told**2))),
        float(known.sum() / np.isfinite(made.direction).sum()),
    )


def known_laying(azimuths, m, *, light=30.0, grazing=16.0, along=True, noise=0.004, sense=1, offsets=0.0, slope=(0.0, 0.0),
                 seed=0, shape=(96, 96), electrons=20000.0) -> mm.Laid:
    """Images of a place with the magnetization ``m`` (3 x pixels, in the lab
    of image 1) which lie on each other already. The physics is written out
    here once more: the light seen from the sample turns against it."""
    rng = np.random.default_rng(seed)
    count = len(azimuths)
    ny, nx = shape
    m = np.broadcast_to(np.asarray(m, dtype=float).reshape(3, *(np.shape(m)[1:] or (1, 1))), (3, ny, nx))
    w1, w2 = np.empty((count, ny, nx), np.float32), np.empty((count, ny, nx), np.float32)
    x, y = np.meshgrid(np.arange(nx) - (nx - 1) / 2, (ny - 1) / 2 - np.arange(ny))
    places = []
    for i, azimuth in enumerate(azimuths):
        way, up = np.radians(light - sense * (azimuth - azimuths[0])), np.radians(grazing)
        ray = np.array([np.cos(up) * np.cos(way), np.cos(up) * np.sin(way), -np.sin(up)])
        there = turn(sense * (azimuth - azimuths[0])) @ np.stack([x, y]).reshape(2, -1)  # on the camera, unturned
        xmcd = SIGNAL * np.tensordot(ray, m, 1) * (1 if along else -1) + np.broadcast_to(offsets, count)[i]
        xmcd = xmcd + (np.asarray(slope) @ there).reshape(ny, nx) / (min(ny, nx) / 2)
        for stack, sign in ((w1, 1.0), (w2, -1.0)):
            stack[i] = electrons * (1.0 + sign * xmcd) * (1.0 + noise * np.sqrt(2.0) * rng.normal(size=shape))
        places.append(Place(turn(sense * (azimuth - azimuths[0])), np.zeros(2)))
    tiles = mm._Tiles(shape)
    laying = Laying(places, sense, 1.0, [1.0] * count, [0.0] * count)
    own = np.stack([mm.noise_in_tiles((a - b) / (a + b), a + b, tiles) for a, b in zip(w1, w2)])
    laid = mm.Laid(w1, w2, laying, np.zeros((count, 2)), own, np.zeros_like(own), tiles)
    laid.settings = mm.Settings(tuple(azimuths), flip_y=False)
    return laid


def solved(laid: mm.Laid, **given) -> mm.MagnetizationMap:
    return mm.solve(laid, replace(laid.settings, **{"light": 30.0, "zero": ((40, 40, 16, 16),), **given}))


def with_bare_middle(direction, size=1.0, out=0.0, shape=(96, 96)) -> np.ndarray:
    """The magnetization of a film along ``direction`` (degrees), bare in the middle."""
    way = np.radians(np.broadcast_to(direction, shape))
    m = np.stack([size * np.cos(way), size * np.sin(way), np.broadcast_to(float(out), shape)])
    m[:, 36:60, 36:60] = 0.0
    return m


class DirectionTests(unittest.TestCase):
    """The wave of each pixel, on images that lie on each other already."""

    def test_every_direction_for_light_from_all_sides(self) -> None:
        # The four quadrants side by side.
        directions = np.repeat(np.repeat(np.array([[100.0, 10.0], [-170.0, -80.0]]), 48, 0), 48, 1)
        for light in (0.0, 75.0, 180.0, -130.0):
            for along in (True, False):
                laid = known_laying(FIVE, with_bare_middle(directions), light=light, along=along)
                result = solved(laid, light=light, along=along)
                error = apart(result.angle, directions)
                self.assertGreater(np.isfinite(error).sum(), 7000)
                for direction in np.unique(directions):
                    self.assertLess(abs(np.nanmean(error[directions == direction])), 0.5, (light, direction, along))
            # Given the wrong way round, the light or the bright one, it is off by as much.
            turned = solved(laid, light=light, along=True).angle
            self.assertLess(abs(np.nanmean(apart(turned, directions + 180.0))), 0.5)

    def test_the_part_out_of_the_plane_and_its_sign(self) -> None:
        for out in (0.6, -0.6):
            for along in (True, False):
                laid = known_laying(FIVE, with_bare_middle(50.0, 0.8, out), grazing=20.0, along=along)
                result = solved(laid, grazing=20.0, along=along)
                there = np.isfinite(result.angle)
                self.assertAlmostEqual(float(np.mean(result.out[there])) / SIGNAL, out, delta=0.02)
                self.assertAlmostEqual(float(np.mean(result.in_plane[there])) / SIGNAL, 0.8, delta=0.02)

    def test_three_to_eight_images_even_or_not_and_counted_either_way(self) -> None:
        for azimuths in ((0, 120, 240), (0, 90, 180, 270), (5, 60, 170, 200, 290), (0, 40, 80, 130, 180, 230, 300, 340)):
            for sense in (1, -1):
                laid = known_laying(azimuths, with_bare_middle(-35.0, 0.9, 0.3), sense=sense, seed=len(azimuths))
                result = solved(laid)
                error = apart(result.angle[np.isfinite(result.angle)], -35.0)
                told = np.sqrt(np.mean(result.angle_error[np.isfinite(result.angle)] ** 2))
                self.assertLess(abs(error.mean()), 0.8)
                self.assertAlmostEqual(np.sqrt(np.mean(error**2)) / told, 1.0, delta=0.15, msg=str((azimuths, sense)))
                self.assertEqual(result.misfit is None, len(azimuths) == 3)

    def test_the_told_error_grows_with_the_noise_and_beside_the_circle(self) -> None:
        told = {}
        for noise in (0.002, 0.008):
            result = solved(known_laying(FIVE, with_bare_middle(120.0), noise=noise))
            told[noise] = np.nanmedian(result.angle_error[np.isfinite(result.angle)])
        self.assertAlmostEqual(told[0.008] / told[0.002], 4.0, delta=0.4)
        beside = solved(known_laying((0, 25, 50, 75), with_bare_middle(120.0), noise=0.002))
        self.assertEqual(beside.answers[1].state, mm.ORANGE)
        self.assertIn("0° to 75° only | out of plane", str(beside.answers[1]))

    def test_the_direction_is_empty_where_there_is_none(self) -> None:
        for m in (np.zeros((3, 96, 96)), with_bare_middle(0.0, 0.0, 1.0)):  # nothing, and all out of the plane
            result = solved(known_laying(FIVE, m, noise=0.006))
            self.assertLess(np.isfinite(result.angle).mean(), 0.002)
            self.assertIn("hardly any pixel is magnetized in the plane", str(result.answers[3]))
        some = solved(known_laying(FIVE, with_bare_middle(0.0), noise=0.006))
        self.assertLess(np.isfinite(some.angle[38:58, 38:58]).mean(), 0.01)  # the bare middle

    def test_the_limit_leaves_out_what_is_known_worse(self) -> None:
        laid = known_laying(FIVE, with_bare_middle(0.0, np.linspace(0.05, 1.0, 96)[:, None] * np.ones(96)), noise=0.008)
        kept = []
        for worst in (8.0, 20.0, 60.0):
            result = solved(laid, worst=worst)
            known = np.isfinite(result.angle)
            self.assertLessEqual(result.angle_error[known].max(), worst)
            kept.append(known.mean())
        self.assertEqual(kept, sorted(kept))
        self.assertGreater(kept[-1] - kept[0], 0.3)

    def test_no_single_pixels_by_chance(self) -> None:
        # Of pixels without magnetism one in 70 has a direction known to 20° by chance.
        laid = known_laying(FIVE, np.zeros((3, 1, 1)), noise=0.006, shape=(200, 200))
        fitted = solved(laid).fitted
        alone = (fitted.error < 20.0) & (fitted.vague < 20.0)
        self.assertGreater(alone.mean(), 0.003)
        self.assertLess(np.isfinite(solved(laid).angle).mean(), 0.0005)


class ZeroTests(unittest.TestCase):
    def test_another_brightness_of_the_helicities_in_each_image(self) -> None:
        offsets = np.array([0.012, -0.008, 0.004, -0.015, 0.009])
        laid = known_laying(FIVE, with_bare_middle(50.0), offsets=offsets)
        result = solved(laid)
        np.testing.assert_allclose(result.fitted.zero.offsets, offsets, atol=4e-4)
        self.assertLess(abs(np.nanmean(apart(result.angle, 50.0))), 0.5)
        self.assertTrue(result.good)
        # Without a rectangle, and with one direction only, the zero is not known, and it says so.
        unknown = solved(laid, zero=())
        self.assertIsNone(unknown.out)
        self.assertEqual((unknown.answers[3].state, unknown.answers[3].value), (mm.ORANGE, "zero not known"))

    def test_a_slope_on_the_camera_needs_two_rectangles(self) -> None:
        # Turned back with each image it looks like a vortex that fits perfectly.
        shape, m = (160, 160), np.zeros((3, 160, 160))
        way = np.radians(40.0)
        m[0], m[1] = np.cos(way), np.sin(way)
        pads = ((20, 70, 20, 20), (70, 10, 20, 20), (120, 100, 20, 20))
        for x, y, width, height in pads:
            m[:, y:y + height, x:x + width] = 0.0
        laid = known_laying(FIVE, m, slope=(0.01, -0.006), shape=shape)
        for count in (1, 2, 3):
            result = solved(laid, zero=pads[:count])
            error = apart(result.angle, 40.0)
            more = np.sqrt(np.nanmean(error**2)) / np.sqrt(np.nanmean(result.angle_error[np.isfinite(error)] ** 2))
            self.assertGreater(more, 2.0) if count == 1 else self.assertAlmostEqual(more, 1.0, delta=0.1)
            self.assertAlmostEqual(result.fitted.whole, 1.0, delta=0.1)  # the misfit does not see it
            self.assertEqual("light the image alike" in " ".join(result.unchecked), count == 1)
        np.testing.assert_allclose(result.fitted.zero.slope, (0.01, -0.006), atol=1e-3)

    def test_a_film_whose_domains_are_equally_strong(self) -> None:
        directions = np.repeat(np.repeat(np.array([[20, 110, -70], [-160, 20, 110], [-70, -160, 20]]), 32, 0), 32, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        offsets = np.array([0.012, -0.008, 0.004, -0.015, 0.009])
        result = solved(known_laying(FIVE, m, offsets=offsets), zero=())
        self.assertEqual(result.fitted.zero.how, "domains")
        self.assertLess(abs(np.nanmean(apart(result.angle, directions))), 0.5)
        self.assertEqual(result.answers[3].state, mm.BLACK)
        self.assertIn("if all domains are equally strong", str(result.answers[3]))
        self.assertIsNone(result.out)
        # Two opposite directions lie on many circles; and with domains out of the plane they are not equally strong.
        two = np.where(directions < 0, 20.0, -160.0)
        for other in (np.stack([np.cos(np.radians(two)), np.sin(np.radians(two)), 0 * two]), np.where(directions == 110, [[[0]], [[0]], [[1]]], m)):
            result = solved(known_laying(FIVE, other, offsets=offsets), zero=())
            self.assertEqual(result.answers[3].value, "zero not known")

    def test_islands_on_bare_ground_are_no_film(self) -> None:
        # A circle goes through the noise of the bare ground and some islands; the others lie far outside of it.
        y, x = np.mgrid[:128, :128]
        for seed in range(30):
            rng = np.random.default_rng(seed)
            m = np.zeros((3, 128, 128))
            for _ in range(rng.integers(3, 9)):
                column, row, radius = *rng.uniform(5, 123, 2), rng.uniform(5, 14)
                inside = np.hypot(x - column, y - row) < radius
                way = np.arctan2(y - row, x - column) + np.pi / 2 * rng.choice([-1, 1])
                m[0][inside], m[1][inside] = np.cos(way)[inside], np.sin(way)[inside]
            m = np.stack([ndimage.gaussian_filter(one, 1.2) for one in m])
            laid = known_laying(FIVE, m, noise=0.004, offsets=rng.normal(0, 0.015, 5), shape=(128, 128), seed=seed)
            result = solved(laid, zero=())
            self.assertEqual(result.answers[3].value, "zero not known", (seed, result.answers[3]))

    def test_a_rectangle_on_a_domain_is_noticed(self) -> None:
        directions = np.repeat(np.repeat(np.array([[20, 110, -70], [-160, 20, 110], [-70, -160, 20]]), 32, 0), 32, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        for azimuths in (FIVE, (0.0, 120.0, 240.0)):
            result = solved(known_laying(azimuths, m), zero=((40, 40, 16, 16),))
            self.assertEqual((result.answers[3].state, result.answers[3].value), (mm.ORANGE, "a domain in the rectangle?"))
        # Also when the helicities are not equally bright, so that the light is not seen in it: the zero then lies on the
        # circle of the other domains, and not in its middle.
        for seed in range(6):
            offsets = np.random.default_rng(seed).normal(0, 0.03, 5)
            result = solved(known_laying(FIVE, m, offsets=offsets, seed=seed), zero=((40, 40, 16, 16),))
            self.assertEqual(result.answers[3].value, "a domain in the rectangle?", (seed, result.answers[3]))
        bare = m.copy()
        bare[:, 4:26, 4:26] = 0.0
        result = solved(known_laying(FIVE, bare), zero=((6, 6, 16, 16), (40, 40, 16, 16)))
        self.assertEqual(result.answers[3].state, mm.ORANGE)
        self.assertIn(result.answers[3].value, ("the rectangles do not agree", "a domain in one rectangle?"))


    def test_a_domain_in_one_of_two_rectangles_is_no_slope(self) -> None:
        # It looks just like a slope that stays with the camera, one of 7 % here; it would make a vortex of the film.
        shape = (160, 160)
        left = np.where(np.arange(160) < 90, 40.0, 220.0) * np.ones(shape)
        for grazing in (16.0, 60.0):
            m = np.stack([np.cos(np.radians(left)), np.sin(np.radians(left)), np.zeros(shape)])
            m[:, 70:90, 20:40] = 0.0
            laid = known_laying(FIVE, m, grazing=grazing, shape=shape)
            on_a_domain = solved(laid, grazing=grazing, zero=((22, 72, 16, 16), (112, 72, 16, 16)))
            self.assertGreater(np.hypot(*on_a_domain.fitted.zero.slope), 0.02)
            self.assertLess(on_a_domain.fitted.whole, 1.1)  # and it fits
            self.assertEqual((on_a_domain.answers[3].state, on_a_domain.answers[3].value), (mm.ORANGE, "a domain in one rectangle?"))
            # One rectangle on a domain, with light from high above as well.
            alone = solved(laid, grazing=grazing, zero=((112, 72, 16, 16),))
            self.assertEqual((alone.answers[3].state, alone.answers[3].value), (mm.ORANGE, "a domain in the rectangle?"))

    def test_nor_is_it_where_the_two_rectangles_are_close_to_each_other(self) -> None:
        # The slope is then so steep that it makes waves of its own, three times as high as those of the domains. What is
        # odd in the rectangle must not be compared with them.
        tiles = np.array([[20, 110, -70, 20], [-160, 20, 110, -70], [-70, -160, 20, 110], [20, 110, -70, -160]])
        directions, shape = np.repeat(np.repeat(tiles, 40, 0), 40, 1), (160, 160)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros(shape)])
        m[:, 85:101, 60:76] = 0.0
        for azimuths in ((0.0, 90.0, 180.0, 270.0), FIVE, (0.0, 120.0, 240.0)):
            laid = known_laying(azimuths, m, shape=shape)
            for zero in (((62, 87, 12, 12), (84, 90, 12, 12)), ((62, 87, 12, 12), (81, 82, 10, 10))):
                with self.subTest(images=len(azimuths), zero=zero):
                    result = solved(laid, zero=zero)
                    self.assertGreater(np.nanmedian(result.in_plane), 2.4 * SIGNAL)
                    self.assertEqual((result.answers[3].state, result.answers[3].value), (mm.ORANGE, "a domain in one rectangle?"))
            both_right = solved(laid, zero=((61, 86, 6, 6), (69, 94, 6, 6)))
            self.assertEqual(both_right.answers[3].state, mm.GOOD, both_right.answers[3])

    def test_no_false_alarm_about_a_rectangle(self) -> None:
        # Helicities of any brightness: with few images that follows the light by chance.
        alarms = 0
        for seed in range(24):
            offsets = np.random.default_rng(seed).normal(0, 0.02, 4)
            laid = known_laying((0, 90, 180, 270), with_bare_middle(50.0), offsets=offsets, seed=seed)
            alarms += "a domain in the rectangle?" in str(solved(laid).answers[3])
        self.assertLessEqual(alarms, 1)
        # Much bare ground, and a few islands on it.
        rng = np.random.default_rng(5)
        m, shape = np.zeros((3, 160, 160)), (160, 160)
        for x, y in ((20, 25), (110, 30), (60, 120), (130, 110)):
            way = np.radians(rng.uniform(0, 360) + 90.0 * np.add.outer(np.arange(24) // 12, 2 * (np.arange(24) // 12)))
            m[:, y:y + 24, x:x + 24] = np.cos(way), np.sin(way), 0.0 * way
        for seed in range(4):
            result = solved(known_laying(FIVE, m, shape=shape, seed=seed), zero=((70, 70, 16, 16),))
            self.assertGreater(result.left_out, 0.85)
            self.assertEqual(result.answers[3].state, mm.BLACK, result.answers[3])

    def test_nothing_checks_one_rectangle(self) -> None:
        laid = known_laying(FIVE, with_bare_middle(50.0))
        one = solved(laid)
        self.assertEqual(one.answers[3].state, mm.BLACK)
        self.assertIn("nothing checks one rectangle, two check each other", str(one.answers[3]))
        self.assertTrue(one.good)
        two = solved(laid, zero=((38, 38, 8, 8), (50, 50, 8, 8)))
        self.assertEqual(two.answers[3].state, mm.GOOD)

    def test_a_rectangle_that_lies_partly_on_a_domain_is_noticed(self) -> None:
        """Moved off a bare pad, step by step: where it makes the map wrong it
        is told, and it is not where it does no harm."""
        for azimuths in (FIVE, (0.0, 120.0, 240.0)):
            made = series(sample("pads", 3, 224), azimuths, 3)
            x, y, width, height = made.rectangles()[0]
            settings = mm.Settings(azimuths, light=30.0, fov_rotation=25.0, zero=((x, y, width, height),))
            result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
            self.assertNotEqual(result.answers[3].state, mm.ORANGE)
            self.assertEqual(result.fitted.zero.within, 0.0)
            right = off(result, made)[1]
            for step in range(4, 32, 4):
                moved_ = mm.solve(result.laid, replace(settings, zero=((x + step, y, width, height),)), result)
                with self.subTest(images=len(azimuths), step=step):
                    if off(moved_, made)[1] > 1.8 * right:
                        self.assertEqual((moved_.answers[3].state, moved_.answers[3].value), (mm.ORANGE, "a domain in the rectangle?"))
            self.assertGreater(off(moved_, made)[1], 3 * right)  # (the last one lies wholly on a domain)

    def test_a_spot_that_is_wider_with_one_helicity(self) -> None:
        # What is the same all round the middle of the camera is the same in each image that is turned back. It looks
        # like magnetization out of the plane, at the edge here by the given part of the moment.
        y, x = np.mgrid[:96, :96]
        rise = SIGNAL * np.sin(np.radians(16.0)) * (np.hypot(x - 47.5, y - 47.5) / 48) ** 2

        def answer(m, part, zero=((38, 38, 8, 8), (50, 50, 8, 8))):
            """(the fourth answer; how many degrees the part out of the plane is off in the usual pixel)"""
            laid = known_laying(FIVE, m)
            laid.w1, laid.w2 = laid.w1 * (1 + part * rise), laid.w2 * (1 - part * rise)
            result = solved(laid, zero=zero)
            self.assertLess(np.nanmedian(np.abs(apart(result.angle, np.degrees(np.arctan2(m[1], m[0]))))), 4.0)
            return result.answers[3], np.degrees(np.arctan(np.sqrt(np.nanmean((result.out / SIGNAL - m[2]) ** 2))))

        def told(answer) -> int:
            return int(re.search(r"out of plane ± (\d+)°", str(answer)).group(1))

        film = with_bare_middle(50.0)
        good, off = answer(film, 0.0)
        self.assertEqual(good.state, mm.GOOD)
        self.assertTrue(0.8 * off < told(good) < 1.6 * off, (off, good))
        wrong, _off = answer(film, 0.5)
        self.assertEqual((wrong.state, wrong.value[0]), (mm.ORANGE, "±"))
        self.assertRegex(str(wrong), "but out of plane it changes by 2[4-8]° from the middle to the edge")
        self.assertIn("is the light's spot wider with one helicity?", str(wrong))
        # Two rectangles that do not lie equally far from the middle see it, too.
        film[:, 42:54, 76:88] = 0.0
        wrong, _off = answer(film, 1.6, ((42, 42, 12, 12), (76, 42, 12, 12)))
        self.assertIn("the rectangles do not agree | is the light's spot wider", str(wrong))
        # Domains out of the plane hide it. Then the told error must allow for it (without that it was 3 to 4 times
        # too small).
        times = []
        for seed in range(12):
            up = 0.5 * np.random.default_rng(seed).choice([-1.0, 0.0, 1.0], (6, 6)).repeat(16, 0).repeat(16, 1)
            m = with_bare_middle(50.0)
            m[2] = np.where(m[0] != 0, up, 0.0)
            hidden, off = answer(m, 0.5)
            times.append(off / told(hidden))
        self.assertLess(np.median(times), 1.0)
        self.assertLess(max(times), 2.0)


class OneAgainstTheOthersTests(unittest.TestCase):
    def test_a_weaker_image_and_one_of_other_domains(self) -> None:
        directions = np.repeat(np.repeat(np.array([[20, 110, -70], [-160, 20, 110], [-70, -160, 20]]), 32, 0), 32, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        m[:, 36:60, 36:60] = 0.0
        laid = known_laying(FIVE, m)
        good = solved(laid)
        self.assertEqual(good.answers[2].state, mm.GOOD)
        np.testing.assert_allclose([row.contrast for row in good.images], 1.0, atol=0.03)
        total, xmcd = laid.w1[2] + laid.w2[2], (laid.w1[2] - laid.w2[2]) / (laid.w1[2] + laid.w2[2])
        laid.w1[2], laid.w2[2] = total * (1 + 0.8 * xmcd) / 2, total * (1 - 0.8 * xmcd) / 2
        weak = solved(laid)
        self.assertEqual((weak.answers[2].state, weak.answers[2].layer), (mm.ORANGE, 2))
        self.assertAlmostEqual(weak.images[2].contrast, 0.8, delta=0.04)
        self.assertEqual(weak.answers[3].value, "not known")
        laid.w1[2], laid.w2[2] = laid.w1[2][:, ::-1].copy(), laid.w2[2][:, ::-1].copy()  # the domains changed
        changed = solved(laid)
        self.assertEqual((changed.answers[2].state, changed.answers[2].layer), (mm.ORANGE, 2))
        # Without that image all is well again, with the four others.
        without = solved(laid, used=(True, True, False, True, True))
        self.assertTrue(without.good, without.answers)
        self.assertFalse(without.images[2].used)

    def test_one_domain_that_changed_in_one_of_many_images(self) -> None:
        # It is a small part of the picture, so that all together fit well.
        azimuths = tuple(45.0 * k for k in range(8))
        directions = np.repeat(np.repeat(np.array([[20, 110, -70, 20], [-160, 20, 110, -70], [-70, -160, 20, 110], [20, 110, -70, -160]]), 40, 0), 40, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((160, 160))])
        m[:, 70:90, 70:90] = 0.0
        laid = known_laying(azimuths, m, shape=(160, 160))
        given = {"zero": ((72, 72, 16, 16),)}
        self.assertEqual(solved(laid, **given).answers[2].state, mm.GOOD)
        there = np.s_[1, :40, :40]  # the light goes along this one in image 2, nearly
        laid.w1[there], laid.w2[there] = laid.w2[there].copy(), laid.w1[there].copy()
        result = solved(laid, **given)
        self.assertLess(result.fitted.whole, 1.5)
        self.assertEqual(result.answers[2].state, mm.ORANGE)
        self.assertRegex(str(result.answers[2]), r"\d+ % of the area does not fit \| did a domain change in one image")
        self.assertGreater(np.median(result.angle_error[8:32, 8:32]), 8.0)  # there the direction is known badly

    def test_a_right_map_fits_also_with_sharp_edges(self) -> None:
        # Bright squares with a drift between the helicities: at their edges the images never fit quite.
        made = series(squares(4), FIVE, 3, fov_rotation=0.0, shift=4.0, lens=0.002, relief=1.5, electrons=200000.0)
        settings = mm.Settings(FIVE, light=30.0, zero=((69, 69, 9, 9), (113, 113, 9, 9)))
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        self.assertGreater(np.nanmax(result.misfit), 4.0)
        self.assertEqual(result.answers[2].state, mm.GOOD, result.answers[2])
        self.assertLess(abs(off(result, made)[0]), 0.5)

    def test_exchanged_helicities(self) -> None:
        directions = np.repeat(np.repeat(np.array([[20, 110, -70], [-160, 20, 110], [-70, -160, 20]]), 32, 0), 32, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        m[:, 36:60, 36:60] = 0.0
        for azimuths, image in ((FIVE, 3), ((0.0, 120.0, 240.0), 1), ((0.0, 90.0, 180.0, 270.0), 1)):
            laid = known_laying(azimuths, m)
            self.assertNotEqual(solved(laid).answers[2].state, mm.ORANGE)
            laid.w1[image], laid.w2[image] = laid.w2[image].copy(), laid.w1[image].copy()
            answer = solved(laid).answers[2]
            self.assertEqual((answer.state, answer.link), (mm.ORANGE, mm.EXCHANGE), str(answer))
            self.assertIn("w1 and w2 exchanged", str(answer))
            self.assertEqual(answer.layer, image)
            right = solved(laid, exchanged=tuple(i == image for i in range(len(azimuths))))
            self.assertLess(abs(np.nanmean(apart(right.angle, directions))), 0.5)
            if len(azimuths) != 4:
                self.assertNotEqual(right.answers[2].state, mm.ORANGE, str(right.answers[2]))
                continue
            # At 0, 90, 180 and 270° the second and the fourth image make the images fit, but the maps are different.
            self.assertIn("in image 2 or in image 4", str(answer))
            wrong = solved(laid, exchanged=(False, False, False, True))
            self.assertGreater(np.nanmean(np.abs(apart(wrong.angle, directions))), 30.0)
            for one in (right, wrong):
                self.assertEqual(one.answers[2].state, mm.ORANGE)
                self.assertIn("either fits, each with another map", str(one.answers[2]))

    def test_an_exchange_that_leaves_half_of_the_domains_without_a_wave_does_not_fit(self) -> None:
        # Domains at 45° to the light, an azimuth every 90°: with image 1 or 3 exchanged as well, half of the domains
        # seem to point out of the plane, and the other half has nothing but misfit.
        directions = 30.0 + np.repeat(np.repeat(np.array([[45, 135, -45], [-135, 45, 135], [-45, -135, 45]]), 32, 0), 32, 1)
        m = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        m[:, 36:60, 36:60] = 0.0
        laid = known_laying((0.0, 90.0, 180.0, 270.0), m)
        laid.w1[1], laid.w2[1] = laid.w2[1].copy(), laid.w1[1].copy()
        found = solved(laid)
        self.assertEqual(found.fitted.swapped, [1, 3])
        self.assertIn("w1 and w2 exchanged in image 2 or in image 4", str(found.answers[2]))
        self.assertEqual(solved(laid, exchanged=(False, True, False, False)).fitted.instead, (1, 3))
        self.assertEqual(solved(laid, exchanged=(False, False, False, True)).fitted.instead, (3, 1))


    def test_helicities_in_turn_at_quarter_turns_are_named_as_not_checked(self) -> None:
        # Measured + -, - +, + -, - +: with an azimuth every 90° the images fit, and the map is mirrored about the light.
        directions = np.repeat(np.repeat(np.array([[20, 110, -70], [-160, 20, 110], [-70, -160, 20]]), 32, 0), 32, 1)
        flat = np.stack([np.cos(np.radians(directions)), np.sin(np.radians(directions)), np.zeros((96, 96))])
        out = flat.copy()
        out[:, 64:, :32] = np.array([0.0, 0.0, 1.0])[:, None, None]
        said = "w1 the same helicity in images 2, 4 as in the others"
        four, again = (0.0, 90.0, 180.0, 270.0), (0.0, 91.0, 178.0, 271.0, 360.0)
        for m in (flat, out):
            m[:, 36:60, 36:60] = 0.0
        for azimuths, m, named in (
            (four, flat, True), (again, flat, True), (four, out, False), (FIVE, flat, False), ((0.0, 90.0, 180.0, 225.0), flat, False),
            ((0.0, 120.0, 240.0), flat, False),
        ):
            laid = known_laying(azimuths, m)
            result = solved(laid)
            self.assertEqual(said in result.unchecked, named, (azimuths, result.unchecked))
            self.assertLess(abs(np.nanmean(apart(result.angle, directions))), 0.5)
            laid.w1[1::2], laid.w2[1::2] = laid.w2[1::2].copy(), laid.w1[1::2].copy()
            wrong = solved(laid)
            if named:
                self.assertLess(np.nanmean(np.abs(apart(wrong.angle, 2 * 30.0 - directions))), 6.0)
                self.assertIn(said, wrong.unchecked)
                self.assertNotEqual(wrong.answers[2].state, mm.ORANGE)
            elif len(azimuths) > 3:  # it does not fit, or it is named
                self.assertTrue(wrong.answers[2].state == mm.ORANGE or said in wrong.unchecked, (azimuths, wrong.answers[2]))


class PlacesTests(unittest.TestCase):
    """From the pixels of a dataset to the picture and back."""

    def test_a_view_there_and_back(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.random((20, 30))
        place = Place(turn(33.0) @ np.array([[1.01, 0.01], [-0.005, 0.99]]), np.array([2.5, -1.5]))
        for flip in (True, False):
            for down in (True, False):
                for left in (True, False):
                    view = mm.View(flip, down, left)
                    picture = view.picture(image)
                    pixel = np.array([[4.0, 7.0], [21.0, 3.0]])
                    at = view.places(pixel, image.shape)
                    for (x, y), (column, row) in zip(at, pixel):
                        there = picture[int(round((20 - 1) / 2 - y)), int(round(x + (30 - 1) / 2))]
                        self.assertEqual(there, image[int(row), int(column)])
                    np.testing.assert_allclose(view.pixels(at, image.shape), pixel)
                    x, y, width, height = view.rectangle((3, 5, 7, 4), image.shape)
                    self.assertEqual(picture[y:y + height, x:x + width].sum(), image[5:9, 3:10].sum())
                    self.assertEqual(view.rectangle((x, y, width, height), image.shape), (3, 5, 7, 4))
                    # What a window shows of a saved map is the picture, flipped images included.
                    shown = mm.View(False, down, left).picture(view.stored(picture))
                    np.testing.assert_array_equal(shown, picture)
                    # As the console's Warp takes a matrix: from the image's pixels to those of image 1.
                    (a, b, c), (d, e, f) = view.matrix(place, image.shape)
                    on_first = view.places(pixel, image.shape)
                    on_this = view.pixels(on_first @ place.linear.T + place.shift, image.shape)
                    np.testing.assert_allclose(on_this @ [[a, d], [b, e]] + [c, f], pixel)

    def test_three_places_by_hand(self) -> None:
        place = Place(turn(140.0), np.array([4.0, -9.0]))
        three = np.array([(-60.0, -50.0), (70.0, -20.0), (-10.0, 65.0)])
        found = mm.place_by_points(three, three @ place.linear.T + place.shift, 2)
        np.testing.assert_allclose(found.linear, place.linear, atol=1e-9)
        np.testing.assert_allclose(found.shift, place.shift, atol=1e-9)
        on_a_line = np.array([(-60.0, -50.0), (0.0, 0.0), (60.0, 50.0)])
        with self.assertRaisesRegex(mm.Refused, "Image 2: the three places are close together, or on one line"):
            mm.place_by_points(on_a_line, on_a_line, 2)
        with self.assertRaisesRegex(mm.Refused, "not form the same triangle"):  # two of them exchanged
            mm.place_by_points(three, three[[1, 0, 2]], 2)

    def test_an_image_reduced_and_its_places(self) -> None:
        rng = np.random.default_rng(1)
        image = image_laying.blurred(rng.random((130, 101)).astype(np.float32), 6.0)
        small, f = image_laying.reduced(image, 40)
        self.assertEqual((f, small.shape), (4, (32, 25)))
        scale = image_laying.Scale(image.shape, f)
        place = Place(turn(20.0), np.array([6.0, -3.0]))
        there = image_laying.reduced(moved(image, place), 40)[0]
        inside = image_laying.disc(small.shape, 0.8)
        np.testing.assert_allclose(moved(small, scale.small(place))[inside], there[inside], atol=4e-3)
        np.testing.assert_allclose(scale.full(scale.small(place)).shift, place.shift)


class SettingsTests(unittest.TestCase):
    def test_changes_take_no_new_laying_and_give_the_same(self) -> None:
        made, settings, result = usual()
        with patch.object(mm, "lay_images", side_effect=AssertionError("laid again")):
            w1, w2 = stack_of(made.w1), stack_of(made.w2)
            for change in (
                {"light": 80.0}, {"grazing": 25.0}, {"along": False}, {"worst": 8.0}, {"fov_rotation": -10.0},
                {"used": (True, True, True, False, True)}, {"zero": made.rectangles(1)}, {"zero": ()},
                {"exchanged": (False, True, False, False, False)},
            ):
                given = replace(settings, **change)
                quick = mm.magnetization_map(w1, w2, given, before=result)
                whole = mm.solve(result.laid, given)
                np.testing.assert_array_equal(quick.angle, whole.angle)
                self.assertEqual(quick.answers, whole.answers)
        turned = mm.solve(result.laid, replace(settings, light=80.0), result)
        self.assertIs(turned.fitted, result.fitted)
        np.testing.assert_allclose(np.nanmean(apart(turned.angle, result.angle)), 50.0, atol=1e-3)
        # FoVRot turns the light's arrow on the picture, and not the direction in the lab.
        other = mm.solve(result.laid, replace(settings, fov_rotation=-10.0), result)
        np.testing.assert_array_equal(other.angle, result.angle)
        self.assertAlmostEqual(other.images[0].light - result.images[0].light, 35.0)
        for change in ({"azimuths": (0.0, 70.0, 144.0, 216.0, 288.0)}, {"flip_y": False}, {"by_hand": (None,) * 5}):
            self.assertFalse(settings.lays_as(replace(settings, **change)))
            with self.assertRaisesRegex(ValueError, "laid on each other again"):
                mm.solve(result.laid, replace(settings, **change))

    def test_what_cannot_be_is_refused(self) -> None:
        good = mm.Settings(FIVE)
        for change, said in (
            ({"grazing": 80.0}, "every azimuth gives the same image"), ({"grazing": 90.0}, "every azimuth gives the same image"),
            ({"grazing": 0.0}, "must be above 0°"), ({"azimuths": FIVE[:4]}, "5 images, but 4 azimuths"),
            ({"zero": ((50, 50, 60, 20),)}, "not inside the image of 100 × 90 pixels"), ({"zero": ((5, 5, 2, 9),)}, "smaller than 3 × 3"),
            ({"worst": 0.0}, "limit"), ({"light": float("nan")}, "number of degrees"),
            ({"by_hand": (((), ()), None, None, None, None)}, "Image 1 is the one that the others are laid on"),
        ):
            with self.assertRaisesRegex(mm.Refused, said):
                replace(good, **change).check(5, (90, 100))
        replace(good, grazing=79.9, zero=((40, 60, 60, 30),)).check(5, (90, 100))


class WholeTests(unittest.TestCase):
    """From two datasets to the map: turned, shifted and bent images with noise."""

    def made(self, sample_, azimuths, *, typed=None, rectangles=1, settings=None, view=(False, False), **more):
        """(the map of a made-up series, the series), the axes of its datasets
        running from high to low where ``view`` (x, y) says so."""
        one = series(sample_, azimuths, **more)
        fov_rotation = more.get("fov_rotation", 25.0)
        size, axes = one.w1.shape[-1], {}
        w1, w2, zero = one.w1, one.w2, one.rectangles(rectangles)
        if view[0]:
            w1, w2, axes["x"] = w1[:, :, ::-1], w2[:, :, ::-1], 0.01 * np.arange(size)[::-1]
            zero = tuple((size - x - width, y, width, height) for x, y, width, height in zero)
        if view[1]:
            w1, w2, axes["y"] = w1[:, ::-1], w2[:, ::-1], 0.01 * np.arange(size)[::-1]
            zero = tuple((x, size - y - height, width, height) for x, y, width, height in zero)
        given = mm.Settings(
            tuple(typed if typed is not None else map(float, azimuths)), light=more.get("light", 30.0),
            grazing=more.get("grazing", 16.0), along=more.get("along", True), zero=zero, fov_rotation=fov_rotation,
        )
        stacks = stack_of(w1, "Co_plus", **axes), stack_of(w2, "Co_minus", **axes)
        return mm.magnetization_map(*stacks, replace(given, **(settings or {}))), one

    def assert_right(self, result, made, *, kept=0.6, told=(0.8, 1.15), but=()) -> None:
        """The map has the true directions, as well as it says, and its images lie where they do."""
        mean, scatter, said, share = off(result, made)
        self.assertLess(abs(mean), 1.0)
        self.assertTrue(told[0] < scatter / said < told[1], (scatter, said))
        self.assertGreater(share, kept)
        for quarter in range(4):  # in every direction
            here = np.abs(apart(made.direction, 45.0 + 90.0 * quarter)) < 45.0
            if np.isfinite(result.angle[here]).sum() > 500:
                self.assertLess(abs(np.nanmean(apart(result.angle, made.direction)[here])), 2.0, quarter)
        size = made.w1.shape[-1]
        points = np.array([(0, 0), (0.3, 0), (0, 0.3), (-0.3, 0), (0, -0.3)]).T * size
        laying = result.laid.laying
        for i, (place, (linear, shift)) in enumerate(zip(laying.places, made.places)):
            if i in but or i in laying.lost:
                continue
            away = np.hypot(*((place.linear - linear) @ points + (place.shift - shift)[:, None]))
            self.assertLess(away.max(), 0.6, f"image {i + 1}")
            self.assertLess(away.mean(), laying.apart[i] + 0.25, f"image {i + 1}")

    def states(self, result) -> str:
        return "".join({mm.GOOD: "g", mm.ORANGE: "o", mm.BLACK: "b"}[answer.state] for answer in result.answers)

    def test_five_images_with_domains_out_of_the_plane(self) -> None:
        made, _settings, result = usual()
        self.assert_right(result, made)
        self.assertEqual(self.states(result), "gggg", result.answers)
        self.assertTrue(result.good)
        true = made.m[2][made.inside]
        found = result.out[made.inside] / SIGNAL
        self.assertAlmostEqual(np.nanmean(found[true > 0.95]), 1.0, delta=0.06)
        self.assertAlmostEqual(np.nanmean(found[true < -0.95]), -1.0, delta=0.06)
        self.assertAlmostEqual(np.nanmean(result.in_plane[np.isfinite(made.direction)]) / SIGNAL, 1.0, delta=0.05)
        # A domain out of the plane has no direction in it.
        self.assertLess(np.isfinite(result.angle[made.inside & (np.abs(made.m[2]) > 0.95)]).mean(), 0.01)
        for row, true_azimuth in zip(result.images, made.azimuths):
            self.assertLess(abs(row.found - true_azimuth), 0.6)
            self.assertLess(row.apart, 0.3)
        self.assertEqual(result.unchecked, (
            "light to 30°", "16° above the surface", "bright = along the light", "FoVRot 25°", "y-axis flipped",
            "nothing is magnetic in the rectangles",
        ))
        turned = mm.solve(result.laid, replace(result.settings, fov_rotation=-13.21), result)
        self.assertIn("FoVRot −13.2°", turned.unchecked)

    def test_uneven_azimuths_counted_the_other_way_and_against_the_light(self) -> None:
        result, made = self.made(
            sample(), (0, 55, 130, 200, 305), light=-100.0, fov_rotation=-70.0, anticlockwise=False, along=False, view=(True, False),
        )
        self.assert_right(result, made)
        self.assertIn("counted clockwise in the lab", str(result.answers[1]))
        # The last time they counted the other way: is the flip right?
        asked = mm.solve(result.laid, replace(result.settings, way_before=1), result).answers[1]
        self.assertEqual(asked.state, mm.ORANGE)
        self.assertIn("is Flip y-axis right?", str(asked))
        self.assertEqual(mm.solve(result.laid, replace(result.settings, way_before=-1), result).answers[1].state, mm.GOOD)

    def test_three_images_and_axes_that_run_down(self) -> None:
        result, made = self.made(sample(), (0, 120, 240), light=170.0, fov_rotation=0.0, view=(True, True))
        self.assert_right(result, made)
        self.assertEqual(self.states(result), "bgbb", result.answers)
        self.assertIn("shadows can hide a shift along the light", str(result.answers[0]))
        self.assertIn("three images always fit", str(result.answers[2]))

    def test_images_that_lie_as_in_the_lab_already(self) -> None:
        # Flipped and turned by FoVRot before: nothing is left to do.
        made = series(sample(), FIVE[:4], fov_rotation=0.0, light=60.0)
        size = made.w1.shape[-1]
        zero = tuple((x, size - y - height, width, height) for x, y, width, height in made.rectangles())
        settings = mm.Settings(FIVE[:4], light=60.0, zero=zero, flip_y=False)
        result = mm.magnetization_map(stack_of(made.w1[:, ::-1]), stack_of(made.w2[:, ::-1]), settings)
        self.assert_right(result, made)
        self.assertEqual(result.images[0].light, 60.0)

    def test_azimuths_that_are_mistyped_or_not_typed(self) -> None:
        for typed, state, said in (
            ((0.0, 72.0, 180.0, 216.0), mm.ORANGE, "image 3: 144°, not 180° | the map takes the angle found"),
            ((None,) * 4, mm.BLACK, "found in the images alone | no azimuths typed | spread over 216°"),
        ):
            result, made = self.made(sample(), FIVE[:4], typed=typed, wrong=0.0)
            self.assert_right(result, made)
            self.assertEqual(result.answers[1].state, state)
            self.assertEqual(str(result.answers[1]), said)
            np.testing.assert_allclose([row.found for row in result.images], FIVE[:4], atol=0.4)

    def test_an_image_of_another_place(self) -> None:
        other = sample("pads", 7)
        result, made = self.made(sample(), FIVE[:4], other=other, elsewhere=(3,))
        self.assert_right(result, made)
        self.assertEqual(result.laid.laying.lost, (3,))
        self.assertTrue(result.images[3].lost and np.isnan(result.images[3].found) and not result.images[3].used)
        self.assertEqual((result.answers[0].state, result.answers[0].link, result.answers[0].layer), (mm.ORANGE, mm.LAY_BY_HAND, 3))
        self.assertIn("image 4 lies nowhere", str(result.answers[0]))
        with self.assertRaisesRegex(mm.Refused, "Only 2 images lie on each other"):
            self.made(sample(), (0, 120, 240), other=other, elsewhere=(1,))
        with self.assertRaisesRegex(mm.Refused, "Image 1 does not lie on the others"):
            self.made(sample(), FIVE[:4], other=other, elsewhere=(0,))

    def test_an_image_laid_by_hand(self) -> None:
        def three(made, i, error):
            """Three places on image 1 and the same on image i, in the pixels of the datasets."""
            rng = np.random.default_rng(i)
            size = made.w1.shape[-1]
            places = np.array([(-0.24, -0.2), (0.27, -0.08), (-0.04, 0.25)]) * size
            linear, shift = made.places[i]
            there = places @ linear.T + shift + rng.uniform(-error, error, (3, 2))
            return tuple(tuple((float(x + (size - 1) / 2), float(y + (size - 1) / 2)) for x, y in one) for one in (places, there))

        # One that matches is laid on the others from there; the typed azimuth does not matter.
        made = series(sample(), FIVE[:4])
        points = (None, None, three(made, 2, 1.5), None)
        settings = mm.Settings((0.0, 72.0, 10.0, 216.0), light=30.0, fov_rotation=25.0, zero=made.rectangles(), by_hand=points)
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        self.assert_right(result, made)
        self.assertEqual((result.laid.laying.as_given, result.images[2].by_hand), ((), True))
        # What athina finds far beside these points is not taken: nobody clicks 8 px beside a mark.
        beside = tuple((x + 8.0, y) for x, y in points[2][1])
        given = replace(settings, by_hand=(None, None, (points[2][0], beside), None))
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), given)
        self.assertEqual(result.laid.laying.as_given, (2,))
        self.assertIn("image 3 lies as laid by hand", str(result.answers[0]))
        # On a film with nothing to see the points are taken as they are, and it says so.
        made = series(sample("nothing"), (0, 120, 240), spot=0.0)
        points = tuple(None if i == 0 else three(made, i, 0.5) for i in range(3))
        settings = mm.Settings((0.0, 120.0, 240.0), light=30.0, fov_rotation=25.0, by_hand=points)
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        self.assertEqual(result.laid.laying.as_given, (1, 2))
        self.assertIn("images 2, 3 lie as laid by hand", str(result.answers[0]))
        self.assertEqual(result.answers[0].state, mm.ORANGE)
        self.assertLess(abs(off(result, made)[0]), 1.5)

    def test_a_film_without_marks_lies_as_typed_and_nothing_can_check_it(self) -> None:
        made = series(sample("nothing"), (0, 90, 180, 270), shift=0.0, lens=0.0, wrong=0.0, drift=0.0, spot=0.2)
        result = mm.magnetization_map(
            stack_of(made.w1), stack_of(made.w2), mm.Settings((0.0, 90.0, 180.0, 270.0), light=30.0, fov_rotation=25.0)
        )
        self.assertIn("cannot be told | too few marks on images", str(result.answers[0]))
        self.assertIn("both ways round fit | taken as typed, plus is anticlockwise", str(result.answers[1]))
        self.assertEqual(self.states(result)[:2], "oo")
        self.assertLess(abs(off(result, made)[0]), 1.0)

    def test_a_few_marks_do_not_tell_how_far_apart_the_images_are(self) -> None:
        # Between the marks there is nothing but noise, which always looks as if it lay well.
        few = Sample(1, 192, grains=0.0, marks=3, domains=110)
        result, _made = self.made(few, FIVE[:4])
        self.assertEqual(result.answers[0].state, mm.ORANGE)
        self.assertIn("too few marks", str(result.answers[0]))
        self.assertTrue(np.isnan([row.apart for row in result.images]).any())
        # Fine grains that can hardly be seen are enough.
        result, made = self.made(Sample(1, 192, grains=0.01, marks=0, domains=110), FIVE[:4])
        self.assert_right(result, made)
        self.assertEqual(result.answers[0].state, mm.GOOD)

    def test_a_film_without_bare_ground(self) -> None:
        result, made = self.made(sample("film"), FIVE[:4], rectangles=0)
        self.assert_right(result, made)
        self.assertEqual(self.states(result), "gggb", result.answers)
        self.assertIsNone(result.out)
        # Domains in two opposite directions only: many zeros fit, so none is taken.
        result, _made = self.made(sample("two", 3), (0, 120, 240), rectangles=0)
        self.assertEqual((result.answers[3].state, result.answers[3].value), (mm.ORANGE, "zero not known"))

    def test_uneven_light_and_a_drift_between_the_helicities(self) -> None:
        # The sample drifts under the light, or the lenses move the whole picture: the images tell.
        for along in (False, True):
            result, made = self.made(sample(), FIVE[:4], spot=1.8, drift=2.5, spot_goes_along=along, rectangles=2)
            self.assert_right(result, made)
            self.assertEqual(self.states(result), "gggg", result.answers)
        # Three cannot tell it, so their map is known worse, and says so.
        result, made = self.made(sample(), (0, 120, 240), spot=1.8, drift=2.5)
        self.assertLess(off(result, made)[1], 1.15 * off(result, made)[2])
        self.assertIn("much of it from the uneven light: a flat field helps", str(result.answers[3]))

    def test_the_light_on_the_picture_goes_along_the_shadows(self) -> None:
        # The arrow that the user turns until it lies on a shadow.
        result, shaded = self.made(sample(), FIVE[:4], shadow=8.0, light=-100.0, fov_rotation=-70.0, anticlockwise=False)
        self.assert_right(result, shaded)
        plain = series(sample(), FIVE[:4], light=-100.0, fov_rotation=-70.0, anticlockwise=False)
        size = plain.w1.shape[-1]
        down, right = np.mgrid[1 - size:size, 1 - size:size]
        near = np.hypot(down, right) < 14
        for i, place in enumerate(result.laid.laying.places):
            lit, dark = (moved((one.w1[i] + one.w2[i])[::-1], place) for one in (plain, shaded))
            with np.errstate(invalid="ignore"):
                shadow = np.where(1.0 - dark / lit > 0.1, 1.0 - dark / lit, 0.0)
            # Where the shadows lie, seen from the marks that cast them.
            seen = np.where(near, fftconvolve(shadow, plain.marked[::-1, ::-1].astype(float)), 0.0)
            seen = np.where(near, np.maximum(seen - np.median(seen[near]), 0.0), 0.0)
            way = np.degrees(np.arctan2(-(seen * down).sum(), (seen * right).sum()))
            self.assertLess(abs(apart(way, result.images[i].light)), 15.0, f"image {i + 1}")

    def test_a_shift_that_the_relief_hides(self) -> None:
        # The side of a mark towards the light is bright and the other dark, just as if each image were shifted along its
        # light. The brightness matches perfectly 2 px beside the place; the domain walls tell it.
        result, made = self.made(sample(), FIVE, relief=2.0, rectangles=2)
        self.assert_right(result, made)
        self.assertEqual(self.states(result), "gggg", result.answers)
        self.assertIn("the domain walls agree", str(result.answers[0]))
        farthest = lambda one: max(np.hypot(*(place.shift - shift)) for place, (_, shift) in zip(one.laid.laying.places, made.places))
        self.assertLess(farthest(result), 0.35)
        with patch.object(mm, "common_shift", return_value=None):
            blind, _made = self.made(sample(), FIVE, relief=2.0, rectangles=2)
        self.assertGreater(farthest(blind), 2.0)
        self.assertLess(max(blind.laid.laying.apart), 0.1)  # nothing in the brightness says so
        self.assertEqual(blind.answers[0].state, mm.BLACK)
        # So the direction is not known beside the walls; inside the domains it is.
        walls = ndimage.binary_dilation(~made.inside, iterations=1) & ~made.bare
        self.assertLess(np.isfinite(blind.angle[walls]).mean(), 0.85 * np.isfinite(result.angle[walls]).mean())
        self.assertGreater(off(blind, made)[3], 0.8)

    def test_a_hidden_shift_that_is_larger_than_a_wall_is_wide(self) -> None:
        made = series(Sample(1, 320, domains=150), FIVE, shift=4.0, drift=0.0, lens=0.0, wrong=0.0)
        right = [Place(linear, shift) for linear, shift in made.places]
        laying = Laying(list(right), 1, 1.0, [1.0] * 5, [0.05] * 5)
        laying.shifted(range(5), np.array([-9.0, -6.0]), np.nan)
        images = made.w1[:, ::-1], made.w2[:, ::-1]
        mm._shift_by_the_domains(laying, *images, np.zeros((5, 2)), list(range(5)), lambda: None)
        np.testing.assert_allclose(laying.by_walls, (0.0, 0.0), atol=0.15)  # all together: there and back
        for place, there in zip(laying.places, right):
            self.assertLess(np.hypot(*(place.shift - there.shift)), 0.25)
        self.assertLess(laying.hidden, 0.2)

    def test_no_magnetization_in_the_walls_between_up_and_down(self) -> None:
        # There a shift along the light looks like magnetization across each wall, the same way round in all of them.
        made = series(sample("only out"), FIVE, relief=2.0, electrons=100000.0)
        settings = mm.Settings(FIVE, light=30.0, fov_rotation=25.0, zero=made.rectangles(2))
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        self.assertGreater(max(np.hypot(*(p.shift - s)) for p, (_, s) in zip(result.laid.laying.places, made.places)), 1.0)
        self.assertLess(np.isfinite(result.angle).mean(), 0.003)
        self.assertEqual(result.answers[0].state, mm.BLACK)
        self.assertIn("no domain wall tells it", str(result.answers[0]))
        # Told to be known, the same images show it.
        result.laid.laying.hidden = 0.1
        self.assertGreater(np.isfinite(mm.solve(result.laid, settings).angle).mean(), 0.05)

    def test_an_array_of_equal_squares(self) -> None:
        # An image lies as well on the next square, when the sample was moved by more than half the way.
        ground = [(x, y, 9, 9) for x, y in ((69, 69), (113, 113))]  # between four squares
        for shift, lies in ((4.0, True), (34.0, False)):
            made = series(squares(2), (0, 120, 240), 3, fov_rotation=0.0, shift=shift)
            settings = mm.Settings((0.0, 120.0, 240.0), light=30.0, zero=ground)
            result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
            far = [np.hypot(*(place.shift - at)) for place, (_, at) in zip(result.laid.laying.places, made.places)]
            self.assertEqual(max(far) < 5.0, lies, far)
            self.assertEqual((result.answers[0].state, result.answers[0].value), (mm.ORANGE, "the pattern repeats"))
            self.assertEqual((result.answers[0].link, result.answers[0].layer), (mm.LAY_BY_HAND, 1))
        # Four images or more that fit together show the same squares.
        made = series(squares(2), FIVE, 3, fov_rotation=0.0, shift=4.0)
        settings = mm.Settings(FIVE, light=30.0, zero=ground)
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        self.assertEqual(result.laid.laying.repeats, (1, 2, 3, 4))
        self.assertNotEqual(result.answers[0].value, "the pattern repeats", result.answers)
        self.assertEqual(self.states(result), "gggg", result.answers)
        # Half of the squares look like their neighbour by chance: one that does not fit is enough for a doubt.
        result.fitted.unfit = 0.03
        self.assertEqual(mm.solve(result.laid, settings, result).answers[0].value, "the pattern repeats")

    def test_steps_of_90_degrees_counted_the_other_way(self) -> None:
        # Squares look alike both ways round, but for the few that are missing.
        azimuths = (0, 90, 180, 270)
        made = series(squares(4, missing=0.15), azimuths, 2, fov_rotation=0.0, shift=4.0, anticlockwise=False)
        settings = mm.Settings(tuple(map(float, azimuths)), light=30.0, zero=((69, 69, 9, 9), (113, 113, 9, 9)))
        result = mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings)
        far = [np.hypot(*(place.shift - at)) for place, (_, at) in zip(result.laid.laying.places, made.places)]
        self.assertLess(max(far), 1.0)
        self.assertEqual(result.answers[1].state, mm.GOOD, result.answers[1])
        self.assertIn("counted clockwise in the lab", str(result.answers[1]))
        self.assertLess(abs(off(result, made)[0]), 1.0)

    def test_dirt_on_the_detector_and_a_round_field_of_view(self) -> None:
        result, made = self.made(sample(), FIVE[:4], dirt=0.3, rim=0.44)
        self.assert_right(result, made, kept=0.4)
        self.assertEqual(result.laid.laying.lost, ())
        far = np.hypot(*np.meshgrid(np.arange(192) - 95.5, np.arange(192) - 95.5))
        self.assertTrue(np.isnan(result.in_plane[far > 0.47 * 192]).all())  # beyond the rim is no sample

    def test_gaps_in_an_image(self) -> None:
        made = series(sample(), FIVE[:4])
        w1, w2 = made.w1.copy(), made.w2.copy()
        w1[1, 125:145], w2[2, :, 60:75], w2[3, 120:123, 50:53] = np.nan, np.nan, np.inf
        kept = w1.copy(), w2.copy()
        settings = mm.Settings(FIVE[:4], light=30.0, fov_rotation=25.0, zero=made.rectangles())
        result = mm.magnetization_map(stack_of(w1), stack_of(w2), settings)
        self.assert_right(result, made)
        known = np.isfinite(result.fitted.xmcd).sum(axis=0)
        self.assertTrue(np.isnan(result.angle[known < 3]).all() and np.isnan(result.in_plane[known < 3]).all())
        self.assertTrue(np.isfinite(result.in_plane[known == 3]).any() and (known == 2).any())
        for one, before in zip((w1, w2), kept):  # the user's data stay as they are
            np.testing.assert_array_equal(one, before)

    def test_images_that_are_too_few_or_do_not_turn(self) -> None:
        made = series(sample(), (0, 90, 0), wrong=0.0)
        with self.assertRaisesRegex(mm.Refused, "Three different azimuths at least are needed"):
            mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), mm.Settings((0.0, 90.0, 0.0)))
        made = series(sample(), (0, 0, 0), wrong=0.3)
        with self.assertRaisesRegex(mm.Refused, "The azimuths go over 240°, but the images do not turn: were they turned back already"):
            mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), mm.Settings((0.0, 120.0, 240.0)))

    def test_progress_and_cancel(self) -> None:
        made = series(sample("pads", 1, 300), (0, 120, 240))  # larger than what the images are measured on
        settings = mm.Settings((0.0, 120.0, 240.0), light=30.0, fov_rotation=25.0, zero=made.rectangles())
        told, roughly = [], []
        result = mm.magnetization_map(
            stack_of(made.w1), stack_of(made.w2), settings, lambda done, total: told.append(done / total), roughly=roughly.append,
        )
        self.assert_right(result, made)
        self.assertEqual(told, sorted(told))
        self.assertGreater(len(told), 40)
        self.assertGreater(told[-1], 0.9)
        self.assertLessEqual(told[-1], 1.0)
        np.testing.assert_allclose(mm.found_azimuths(roughly[0], settings.azimuths), [row.found for row in result.images], atol=0.7)

        def cancel(done, total):
            if done / total > 0.3:
                raise KeyboardInterrupt("Cancelled.")

        with self.assertRaisesRegex(KeyboardInterrupt, "Cancelled."):
            mm.magnetization_map(stack_of(made.w1), stack_of(made.w2), settings, cancel)


class RefusedTests(unittest.TestCase):
    """What no map can be made of says so, and what to do."""

    def refused(self, said: str, w1, w2, **more) -> None:
        with self.assertRaisesRegex(mm.Refused, said):
            mm.checked(w1, w2, **more)

    def test_datasets_that_do_not_fit(self) -> None:
        rng = np.random.default_rng(2)
        images = rng.uniform(900, 1100, (4, 40, 50))
        w1, w2 = stack_of(images, z=FIVE[:4], unit="deg"), stack_of(images * 1.01, z=FIVE[:4], unit="deg")
        self.assertIsNotNone(mm.checked(w1, w2))
        self.refused("w1 has 4 images and w2 has 3", w1, stack_of(images[:3]))
        self.refused("Three different azimuths at least", stack_of(images[:2]), stack_of(images[1:3]))
        self.refused("w1 has 61 images, the map takes 60 at most", *[stack_of(np.ones((61, 4, 4)))] * 2)
        self.refused("50 × 20 pixels: too few", stack_of(images[:, :20]), stack_of(images[:, 20:]))
        self.refused("50 × 40 pixels and those of w2 40 × 40", w1, stack_of(images[:, :, :40]))
        self.refused("w2 holds complex values", w1, stack_of(images * 1j))
        self.refused("w1 is a picture in colors", stack_of(images, pyathina_rgb_composite={}), w2)
        self.refused("pixels are not square", stack_of(images, x=0.02 * np.arange(50)), w2)
        self.refused("A pixel of w1 is 0.01 wide and one of w2 0.02", w1, stack_of(images * 1.01, x=0.02 * np.arange(50), y=0.02 * np.arange(40)))
        self.refused("w1 and w2 hold the same images", w1, stack_of(images))
        self.refused("not from their XMCD", stack_of(rng.normal(size=(4, 40, 50))), w2)
        empty = images.copy()
        empty[2] = np.nan
        self.refused("Image 3 of w2 is empty", w1, stack_of(empty))
        four = w1.data_array.expand_dims(t=[0.0, 1.0])
        self.refused("w1 is 4D data: extract the chunk first", type(w1).from_xarray(four), w2)
        flipped = {IMAGE_OPERATIONS_METADATA_KEY: [{"operation": "rotate_image", "angle_degrees_counterclockwise": 0.0, "vertical_flip": True}]}
        camera = {"source_filepath": "a.tif", "FoVRot": 10.0}
        self.refused("do not lie alike", stack_of(images, **camera), stack_of(images * 1.01, **camera, **flipped))

    def test_azimuths_of_the_two_datasets(self) -> None:
        images = np.random.default_rng(3).uniform(900, 1100, (4, 40, 50))
        up, down = (0.0, 90.0, 180.0, 270.0), (270.0, 180.0, 90.0, 0.0)
        w1 = stack_of(images, z=up, unit="deg")
        self.assertEqual(mm.azimuths_of(w1), up)
        self.assertEqual(mm.azimuths_of(stack_of(images, z=up)), ())
        np.testing.assert_allclose(mm.azimuths_of(stack_of(images, z=np.radians(up), unit="rad")), up)
        # One stack measured the other way round is put in the order of the other one.
        other = mm.checked(w1, stack_of(images[::-1] * 1.01, z=down, unit="deg"))
        np.testing.assert_allclose(other.data, images * 1.01)
        shuffled = stack_of(images * 1.01, z=(0.0, 180.0, 90.0, 270.0), unit="deg")
        self.refused("Image 2 is of 90° in w1 and of 180° in w2", w1, shuffled)
        mm.checked(w1, shuffled, typed=True)  # what was typed counts


class SavedTests(unittest.TestCase):
    """The maps as datasets."""

    def test_names_units_and_how_they_lie(self) -> None:
        made, _settings, result = usual()
        w1 = stack_of(made.w1, "Co_plus", FoVRot=25.0, source_filepath="a.tif")
        maps = mm.saved_maps(result, w1, SOURCES)
        self.assertEqual(list(maps), ["angle", "inplane", "out", "angle_error", "xmcd", "sum"])
        self.assertTrue(is_angle_map(maps["angle"]))
        self.assertFalse(is_angle_map(maps["angle_error"]))  # no tool takes it for a direction
        np.testing.assert_array_equal(maps["angle"].data[0], result.angle)
        np.testing.assert_array_equal(maps["angle"].y_coords, w1.y_coords)
        self.assertEqual(maps["xmcd"].data.shape, (5, 192, 192))
        for name in ("angle", "xmcd"):  # what is done with a saved map changes nothing of the result
            kept = result.fitted.xmcd if name == "xmcd" else result.angle
            self.assertFalse(np.shares_memory(maps[name].data, kept))
        # They lie as image 1, flipped: FoVRot is left to the lab.
        for stack in maps.values():
            self.assertEqual(turn_left(stack), (25.0, False))
        self.assertTrue(image_frame(maps["angle"]).agrees(image_frame(maps["sum"])))
        # 0° of the lab lies at -FoVRot on them; the arrows find the size that belongs to the directions.
        self.assertTrue(is_direction_map(maps["angle"]))
        self.assertEqual(directions_on_image(maps["angle"]), (True, -25.0))
        self.assertEqual(directions_on_image(maps["inplane"], SIZE), (True, -25.0))
        self.assertEqual(mark_of(maps["angle"])["map_id"], mark_of(maps["inplane"], SIZE)["map_id"])
        self.assertTrue(mark_of(maps["angle"])["map_id"])
        self.assertEqual([name for name, one in maps.items() if mark_of(one) or mark_of(one, SIZE)], ["angle", "inplane"])
        other = replace(result, settings=replace(result.settings, fov_rotation=0.0, lab=False))
        mark = mark_of(mm.saved_maps(other, w1, SOURCES)["angle"])
        self.assertEqual((mark["zero"], mark["of"]), (0.0, "first image"))
        self.assertNotEqual(mark["map_id"], mark_of(maps["angle"])["map_id"])
        # On the film that has no ground there is no map of the part out of the plane.
        self.assertNotIn("out", mm.saved_maps(mm.solve(result.laid, replace(result.settings, zero=())), w1, SOURCES))

    def test_the_wave_along_z_is_largest_at_the_direction_of_the_map(self) -> None:
        _made, settings, result = usual()
        maps = mm.saved_maps(result, stack_of(usual()[0].w1), SOURCES)
        z = np.radians(maps["xmcd"].z_coords)
        self.assertEqual(maps["xmcd"].axis_units("z"), "deg")
        there = np.isfinite(result.angle) & np.isfinite(maps["xmcd"].data).all(axis=0)
        a, b, _c = np.linalg.pinv(np.column_stack([np.cos(z), np.sin(z), np.ones(5)])) @ maps["xmcd"].data[:, there]
        self.assertLess(abs(np.mean(apart(np.degrees(np.arctan2(b, a)), result.angle[there]))), 0.01)

    def test_the_light_on_each_image_of_the_sum(self) -> None:
        made, _settings, result = usual()
        for axes in ({}, {"x": 0.01 * np.arange(192)[::-1], "y": 0.01 * np.arange(192)[::-1]}):
            saved = mm.saved_maps(result, stack_of(made.w1, **axes), SOURCES)["sum"]
            records = normalize_records(saved.data_array.attrs[DRAWING_METADATA_KEY])
            arrows = [one for one in records if one["kind"] == "line"]
            self.assertEqual([one["layer"] for one in arrows], [0, 1, 2, 3, 4])
            for row, arrow in zip(result.images, arrows):
                (x0, y0), (x1, y1) = arrow["points"]  # y grows downwards in a window
                self.assertLess(abs(apart(np.degrees(np.arctan2(y0 - y1, x1 - x0)), row.light)), 0.01)
                self.assertTrue(arrow["style"]["arrow_end"])
        # An arrow goes with its image, and is gone with it.
        attrs = subset_layer_metadata(dict(saved.data_array.attrs), [3, 1], n_images=5, source_name="s")
        self.assertEqual([one["id"] for one in attrs[DRAWING_METADATA_KEY] if one["layer"] == 0], ["light-3", "light-text-3"])
        self.assertEqual({one["layer"] for one in attrs[DRAWING_METADATA_KEY]}, {0, 1})

    def test_the_history_gives_the_settings_again(self) -> None:
        made, settings, result = usual()
        points = (((1.0, 2.0), (90.0, 8.0), (40.0, 99.0)), ((3.0, 2.0), (92.0, 8.0), (42.0, 99.0)))
        for change in (
            {}, {"used": (True, False, True, True, True), "exchanged": (False, False, True, False, False), "along": False, "worst": 9.0},
        ):
            given = replace(settings, **change)
            found = mm.solve(result.laid, given)
            maps = mm.saved_maps(found, stack_of(made.w1), {name: dict(one) for name, one in SOURCES.items()})
            record = maps["angle"].data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            saved = json.loads(json.dumps(_json_value(record), allow_nan=False))  # as an experiment file keeps it
            self.assertEqual(mm.settings_from(_from_json_value(saved)), given)
            self.assertEqual(saved["output_quantity"], "angle")
            self.assertEqual(saved["sources"]["w1"]["fingerprint"], mm.fingerprint(stack_of(made.w1)))
            self.assertEqual("saved_although" in saved, not found.good)
            self.assertEqual([one["image"] for one in saved["images"]], [1, 2, 3, 4, 5])
            self.assertEqual(saved["not_checked"][0], "light to 30°")
        by_hand = replace(result, settings=replace(settings, by_hand=(None, points, None, None, None)))
        self.assertEqual(mm.settings_from(mm.record_of(by_hand)).by_hand[1], points)
        # Its matrix lays the image as it was laid: with the console's Warp.
        warped = _warp_image_with_affine(made.w1[2], np.array(record["images"][2]["matrix_w1_xy"]))[::-1]
        np.testing.assert_allclose(warped[62:132, 60:130], result.laid.w1[2][62:132, 60:130], rtol=0.02)

    def test_a_fingerprint_changes_with_the_data(self) -> None:
        images = np.random.default_rng(4).random((3, 8, 9))
        first = mm.fingerprint(stack_of(images))
        self.assertEqual(first, mm.fingerprint(stack_of(images.copy(), "other name")))
        changed = images.copy()
        changed[2, 7, 8] += 1e-9
        self.assertNotEqual(first, mm.fingerprint(stack_of(changed)))
        self.assertNotEqual(first, mm.fingerprint(stack_of(images, y=0.01 * np.arange(8)[::-1])))  # shown the other way up
        for kind in (np.uint16, ">f4"):  # as files have them
            self.assertEqual(len(mm.fingerprint(stack_of((100 * images).astype(kind)))), 16)


class CommandTests(unittest.TestCase):
    """MakeStack and MagnetizationMap in a console without windows."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue().strip()

    def dataset(self, name: str):
        found = [item for item in self.experiment.items() if item.name == name]
        self.assertEqual(len(found), 1, name)
        return found[0].full_stack

    def test_a_stack_with_its_azimuths(self) -> None:
        rng = np.random.default_rng(5)
        images = rng.uniform(900, 1100, (3, 20, 30))
        for k, image in enumerate(images):
            self.experiment.add_stack(stack_of([image], f"p{k}", FoVRot=20.0, source_filepath=f"/data/p{k}.tif"), name=f"p{k}")
        self.assertEqual(self.line('s = MakeStack([p0, p1, p2], [0, 120, 240], "deg")'), "")
        stack = self.dataset("s")
        np.testing.assert_array_equal(stack.data, images)
        np.testing.assert_array_equal(stack.z_coords, (0, 120, 240))
        self.assertEqual(stack.axis_units("z"), "deg")
        self.assertEqual(turn_left(stack), (20.0, True))  # how the images lie is known, as after Make Stack
        self.assertEqual(self.line("t = MakeStack([p2, s])"), "")
        self.assertEqual(self.line('u = MakeStack(s, [10, 130, 250], "deg")'), "")  # one stack gets other values
        np.testing.assert_array_equal(self.dataset("u").z_coords, (10, 130, 250))
        self.assertEqual(turn_left(self.dataset("u")), (20.0, True))
        self.assertEqual(self.dataset("t").data.shape, (4, 20, 30))
        np.testing.assert_array_equal(self.dataset("t").data[0], images[2])
        self.assertIn("a number for each of the 3 layers", self.line('MakeStack([p0, p1, p2], [0, 120], "deg")'))
        self.assertIn("a unit needs the values", self.line('MakeStack([p0, p1], unit="deg")'))
        self.assertIn("needs images", self.line("MakeStack([])"))
        self.assertIn("same lateral dimensions", self.line("MakeStack([p0, Crop(p1, 0, 0, 5, 5)])"))
        # A dataset that is called so keeps its name.
        self.line("MakeStack = p0 * 2")
        np.testing.assert_allclose(self.dataset("MakeStack").data[0], 2 * images[0])
        self.assertIn("MakeStack", self.line("print(MakeStack)"))

    def test_the_map_in_the_console(self) -> None:
        made = series(sample(), (0, 90, 180, 270))
        for name, images in (("Co_plus", made.w1), ("Co_minus", made.w2)):
            stack = stack_of(images, name, z=(0, 90, 180, 270), unit="deg", FoVRot=25.0, source_filepath=f"/data/{name}.tif")
            self.experiment.add_stack(stack, name=name)
        zero = made.rectangles()[0]
        said = self.line(f"found = MagnetizationMap(Co_plus, Co_minus, light=30, zero={zero})")
        for text in ("✓ Do the images lie on each other? within", "✓ Do the azimuths agree? to", "✓ Does the fit describe them?",
                     "– How well is the direction known? ±", "Taken from you, no image can check it: light to 30°",
                     "Saved in root/Co_plus_magnetization: Co_plus_m_angle, Co_plus_m_inplane, Co_plus_m_out"):
            self.assertIn(text, said)
        angle = self.dataset("Co_plus_m_angle")
        self.assertLess(abs(np.nanmean(apart(angle.data[0], made.direction))), 1.0)
        self.assertEqual(turn_left(angle), (25.0, False))
        self.assertEqual(self.line("print(sorted(found), found['angle'].name)"),
                         "['angle', 'angle_error', 'inplane', 'out', 'sum', 'xmcd'] Co_plus_m_angle")
        # The line that makes it again, from the history of a saved map.
        record = angle.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        call = mm.call_of(mm.settings_from(record), "Co_plus", "Co_minus")
        self.assertEqual(call, (
            f"MagnetizationMap(Co_plus, Co_minus, azimuths=[0, 90, 180, 270], light=30, grazing=16, zero={zero}, "
            "fov_rotation=25, flip_y=True)"
        ))
        self.assertEqual(self.line("Undo()").count("Co_plus_m_"), 6)
        self.assertEqual([item.name for item in self.experiment.items()], ["Co_plus", "Co_minus"])
        self.assertEqual([folder.name for folder in self.experiment.folders()], ["root"])
        # An orange answer stops it; it can be told to go on.
        doubted = f"{call[:-1]}, exchange=[2]"
        said = self.line(f"{doubted})")
        self.assertIn("! Does the fit describe them?", said)
        self.assertIn("ValueError: MagnetizationMap stopped:", said)
        self.assertEqual(len(list(self.experiment.items())), 2)
        self.assertIn("Saved in root/Co_plus_magnetization", self.line(f"{doubted}, leave_out=4, anyway=True)"))
        record = self.dataset("Co_plus_m_sum").data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["images"][1]["exchanged"], record["images"][3]["left_out"]), (True, True))
        self.assertEqual(self.dataset("Co_plus_m_sum").n_images, 3)

    def test_from_history_makes_the_map_again(self) -> None:
        made = series(sample(), (0, 120, 240))
        for name, images in (("p", made.w1), ("m", made.w2)):
            for k, image in enumerate(images):
                self.experiment.add_stack(stack_of([image], f"{name}{k}"), name=f"{name}{k}")
            self.line(f'Co_{name} = MakeStack([{name}0, {name}1, {name}2], [0, 120, 240], "deg")')
        self.line(f"MagnetizationMap(Co_p, Co_m, light=30, fov_rotation=25, zero={made.rectangles()[0]})")
        item = next(item for item in self.experiment.items() if item.name == "Co_p_m_angle")
        names = names_for(self.console)
        words = Words({name.casefold(): name for name, value in names.items() if callable(value)}, frozenset(names), {})
        written_ = written(self.experiment, item, words)
        self.assertEqual((written_.left_out, written_.unsure), ([], []))
        self.assertIn("w1 = MakeStack([p0, p1, p2], [0, 120, 240], 'deg')", written_.text)
        with tempfile.TemporaryDirectory() as folder:
            file = MacroFile(Path(folder) / "macros.py", lambda: names)
            file.write(written_.text)
            self.assertEqual(tried(self.console, file, written_, item), (True, "The same as Co_p_m_angle, in every value."))

    def test_what_it_refuses(self) -> None:
        images = np.random.default_rng(6).uniform(900, 1100, (3, 40, 40))
        for name, values in (("a", images), ("b", images * 1.01), ("two", images[:2]), ("other", images[:2] + 1)):
            self.experiment.add_stack(stack_of(values, name), name=name)
        for call, text in (
            ("MagnetizationMap(two, other)", "Three different azimuths at least"),
            ("MagnetizationMap(a, b, grazing=85)", "With the light 85° above the surface every azimuth gives the same image"),
            ("MagnetizationMap(a, b, [0, 120])", "There are 3 images, but 2 azimuths"),
            ("MagnetizationMap(a, b, leave_out=[4])", "leave_out takes the numbers of images, 1 to 3"),
            ("MagnetizationMap(a, b, zero=(1, 2, 3))", "zero is x, y, width and height"),
            ("MagnetizationMap(a, b, by_hand={2: [(1, 2)]})", "by_hand takes three places"),
            ("MagnetizationMap(a, 3)", "MagnetizationMap needs a wave"),
        ):
            said = self.line(call)
            self.assertIn(text, said)
            self.assertNotIn("Refused", said)
        self.assertEqual(len(list(self.experiment.items())), 4)


if __name__ == "__main__":
    unittest.main()
