"""Measurements on images as a camera takes them: hot pixels, noise, a dark
surround, unequal domains. What is right stays as it was, a stray pixel spoils
no threshold, and where a number means less than it seems the program says so."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication
from scipy import ndimage as ndi

from pyathina import app_xmcd
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY as HISTORY,
    dark_flat_note,
    dark_surround,
    detect_image_edges,
    histogram_has_two_peaks,
    remove_background_by_flattening,
    threshold_image_stack,
)
from pyathina.formatting import pixels_and_share
from pyathina.models import ImageStack, otsu_border, without_strays, yen_border
from pyathina.operation_dialogs import FlattenBackgroundDialog, XMLDFitDialog
from pyathina.particle_analysis import ParticleAnalysisWindow, analyze_particles, doubtful_particles
from pyathina.region_operations import format_region_statistics, region_statistics
from pyathina.xmcd import (
    beyond_one,
    beyond_one_note,
    calculate_xmcd_stack,
    factors_and_errors,
    segment_domains,
    segmentation_found,
    segmentation_note,
)
from pyathina.xmld import (
    DEFAULT_XMLD_FIT_FUNCTION,
    XMLDInteractiveFitWindow,
    doubts_about_the_waves,
    fit_xmld_map,
    uneven_directions,
    widest_gap,
)
from tests.qt_cleanup import dispose
from tests.test_history_macro import _Buttons


def stack(values, name: str = "s") -> ImageStack:
    values = np.asarray(values, dtype=np.float64)
    return ImageStack(values[None] if values.ndim == 2 else values, name=name)


def camera(ideal: np.ndarray, seed: int, noise: float) -> np.ndarray:
    """``ideal`` with ``noise`` (of the mean) that neighbours share, as the
    detector spreads each electron over a few pixels."""
    grain = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=ideal.shape), 0.8)
    return ideal + noise * ideal.mean() * grain / grain.std()


def spots(size: int, count: int, radius: float, seed: int) -> np.ndarray:
    rows, columns = np.mgrid[:size, :size]
    rng, mask, places = np.random.default_rng(seed), np.zeros((size, size), dtype=bool), []
    while len(places) < count:
        place = rng.uniform(1.5 * radius, size - 1.5 * radius, 2)
        if all(np.hypot(*(place - other)) > 3 * radius for other in places):
            places.append(place)
            mask |= np.hypot(rows - place[0], columns - place[1]) < radius
    return mask


def halves(share: float, size: int = 200) -> np.ndarray:
    """1 on ``share`` of the image, else -1."""
    return np.where(np.mgrid[:size, :size][1] < share * size, 1.0, -1.0)


class HotPixelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bright = spots(256, 12, 14.0, 1)
        self.image = camera(np.where(self.bright, 1500.0, 1000.0), 2, 0.05)
        self.hot = self.image.copy()
        self.hot.ravel()[np.random.default_rng(3).integers(0, self.hot.size, 8)] = 65535.0

    def right(self, found) -> float:
        return float(np.mean((np.asarray(found) > 0) == self.bright))

    def test_threshold_segment_and_particles(self) -> None:
        self.assertLess(self.right(self.hot >= otsu_border(self.hot)), 0.9)  # with them in its scale
        warm = self.image.copy()
        warm.ravel()[[70, 9000, 33333]] = 30000.0
        self.assertLess(self.right(warm >= yen_border(warm)), 0.9)
        self.assertGreater(self.right(segment_domains(stack(warm), method="yen", mode="bright").data[0]), 0.97)
        strays: list[int] = []
        found = threshold_image_stack(stack(self.hot), method="otsu", strays=strays).data[0]
        self.assertGreater(self.right(found), 0.99)
        self.assertEqual(strays, [8])
        for method in ("otsu", "yen"):
            for sigma in (0.0, 1.0):
                found = segment_domains(stack(self.hot), method=method, mode="bright", smoothing_sigma=sigma)
                clean = segment_domains(stack(self.image), method=method, mode="bright", smoothing_sigma=sigma)
                self.assertGreater(self.right(found.data[0]), self.right(clean.data[0]) - 0.02, (method, sigma))
                self.assertIn("; 8 stray pixels (hot or dead)", segmentation_note(found))
        axis = np.arange(256.0)
        for method in ("otsu", "yen", "triangle"):
            result = analyze_particles(self.hot, x_coords=axis, y_coords=axis, threshold_method=method, min_area=300)
            self.assertEqual(len(result.measurements), 12, method)
            self.assertEqual(result.parameters["stray_pixels"], 8)

    def test_dead_pixels_too(self) -> None:
        self.image += 20000.0  # an offset, and pixels that give nothing
        self.image.ravel()[[7, 1234, 40000]] = 0.0
        found = threshold_image_stack(stack(self.image), method="otsu").data[0]
        self.assertGreater(self.right(found), 0.99)

    def test_the_ball_does_not_sink_into_a_dead_pixel(self) -> None:
        # The hole, as wide as the ball, was the only particle found.
        axis = np.arange(256.0)
        slope = 5000.0 + axis
        for polarity, side, bad in (("bright", 1.0, 0.0), ("dark", -1.0, 65535.0)):
            image = camera(slope + 1000.0 * side * spots(256, 12, 9.0, 2), 5, 0.005)
            spoiled = image.copy()
            spoiled[3, 128] = bad
            for radius in (8, 20, 40):
                clean, found = (
                    analyze_particles(
                        values, x_coords=axis, y_coords=axis, polarity=polarity, background_radius=radius, min_area=50
                    )
                    for values in (image, spoiled)
                )
                with self.subTest(polarity=polarity, radius=radius):
                    self.assertEqual((len(clean.measurements), len(found.measurements)), (12, 12))
                    self.assertEqual(found.parameters["stray_pixels"], 1)

    def test_nor_beside_particles_of_any_contrast(self) -> None:
        # Only a dead pixel far below the whole range was lifted for the ball:
        # with particles 40 % brighter than the ground it was not.
        from pyathina.particle_analysis import _less_background, rolling_ball_background

        axis, discs = np.arange(120.0), np.zeros((120, 120), dtype=bool)
        yy, xx = np.mgrid[:120, :120]
        for row, column in ((30, 30), (70, 85), (90, 25)):
            discs |= (yy - row) ** 2 + (xx - column) ** 2 <= 25
        for contrast in (0.4, 1.0, 5.0):
            for scale in (1.0, 1e-4):  # counts, and a normalised image
                with self.subTest(contrast=contrast, scale=scale):
                    image = scale * np.random.default_rng(3).poisson(1000.0 * (1.0 + contrast * discs)).astype(float)
                    dead = image.copy()
                    dead[35, 100] = dead[0, 60] = 0.0
                    clean, found = (_less_background(values, 15) for values in (image, dead))
                    self.assertLess(np.abs(found - clean)[dead > 0].max(), 0.1 * np.ptp(clean))
                    rows = analyze_particles(dead, x_coords=axis, y_coords=axis, background_radius=15).measurements
                    self.assertEqual(len(rows), 3)
                    self.assertLess(max(abs(row["area_px"] - 81) for row in rows), 12)
                    # Without one nothing is lifted.
                    unit = min(1.0, np.ptp(image) / 255.0)
                    np.testing.assert_array_equal(clean, (image / unit - rolling_ball_background(image / unit, 15)) * unit)

    def test_the_ball_follows_a_smoothed_image_as_it_is(self) -> None:
        # Its small dips lie three times as deep as most, too, and are no dead pixels.
        from scipy import ndimage as ndi

        from pyathina.particle_analysis import _less_background, rolling_ball_background

        yy, xx = np.mgrid[:300, :300]
        counts = np.random.default_rng(3).poisson(1000.0 + 0.5 * xx + 400.0 * ((yy - 90) ** 2 + (xx - 60) ** 2 <= 60))
        for sigma in (1, 2, 4):
            with self.subTest(sigma=sigma):
                image = ndi.gaussian_filter(counts.astype(float), sigma)
                unit = min(1.0, np.ptp(image) / 255.0)
                expected = (image / unit - rolling_ball_background(image / unit, 15)) * unit
                np.testing.assert_array_equal(_less_background(image, 15), expected)

    def test_a_hot_pixel_leaves_the_background_of_the_others(self) -> None:
        # Under the image cut to its range the ball lay higher everywhere: the
        # darkest pixels of the noise were lifted with the stray.
        from pyathina.particle_analysis import _less_background

        image = camera(5000.0 + np.arange(256.0) + 1000.0 * spots(256, 12, 9.0, 2), 5, 0.005)
        for scale in (1.0, 1e-4):  # counts, and a normalised image
            hot = image * scale
            hot[3, 128] = 65535.0 * scale
            others = np.ones(hot.shape, dtype=bool)
            others[3, 128] = False
            for radius in (8, 20):
                with self.subTest(scale=scale, radius=radius):
                    clean, found = (_less_background(values, radius) for values in (image * scale, hot))
                    self.assertGreaterEqual(found.min(), 0.0)  # the ball stays under every pixel
                    # (The one difference left: the ball's height follows the range without strays.)
                    self.assertLess(np.abs(found - clean)[others].max(), 0.02 * np.ptp(clean))

    def test_canny_finds_the_outline_beside_a_hot_pixel(self) -> None:
        # On 255 grey levels from 0 to 65535 the disc's edge was half a step.
        disc = np.hypot(*(np.mgrid[:128, :128] - 64.0)) <= 30
        image = 5000.0 + 1000.0 * disc + np.random.default_rng(0).normal(0.0, 30.0, disc.shape)
        hot = image.copy()
        hot[5, 5] = 65535.0
        clean, found = (detect_image_edges(stack(values), method="canny").data[0, 20:] > 0 for values in (image, hot))
        self.assertGreater(np.count_nonzero(clean), 180)
        self.assertLess(np.count_nonzero(clean != found), 0.1 * np.count_nonzero(clean))

    def test_infinite_values_take_no_part(self) -> None:
        # (Where one is subtracted or divided; they were cut to the brightest level.)
        self.hot[:40, :40] = np.inf
        image, count = without_strays(self.hot)
        self.assertGreater(count, 0)
        np.testing.assert_array_equal(np.isfinite(image), np.isfinite(self.hot))

    def test_numbers_as_one_writes_them(self) -> None:
        note = segmentation_note(segment_domains(stack(self.image), mode="bright"))
        self.assertRegex(note, r"threshold 1\d\d\d, ")  # it said 1.24e+03
        self.assertEqual([pixels_and_share(count, 1000000) for count in (1, 56000, 999000)],
                         ["1 pixel (under 0.01 %)", "56000 pixels (5.6 %)", "999000 pixels (100 %)"])

    def test_what_has_none_stays_to_the_last_digit(self) -> None:
        rng = np.random.default_rng(4)
        rare = camera(np.where(spots(256, 2, 3.0, 5), 4000.0, 1000.0), 6, 0.05)
        few = np.zeros((64, 64))
        few[10, 10], few[30, 40] = 1.0, 5.0  # nothing that neighbours share
        for name, image in {
            "domains": self.image, "noise": rng.normal(0, 1, (256, 256)), "its size": np.abs(rng.normal(0, 1, (256, 256))),
            "few counts": rng.poisson(0.3, (256, 256)).astype(float), "rare": rare, "single pixels": few,
            "gaps": np.where(spots(256, 5, 9.0, 7), np.nan, self.image), "one row": self.image[:1],
        }.items():
            with self.subTest(name):
                same, count = without_strays(image)
                self.assertEqual(count, 0)
                self.assertIs(same, image)
        self.assertNotIn("stray", segmentation_note(segment_domains(stack(self.image), mode="bright")))
        values = self.image.ravel()
        limits = threshold_image_stack(stack(self.image), method="otsu", output="zero_below").data[0]
        np.testing.assert_array_equal(limits > 0, self.image >= otsu_border(values))
        np.testing.assert_array_equal(
            segment_domains(stack(self.image), mode="bright", method="yen", fill_holes=False).data[0] > 0, self.image >= yen_border(values)
        )


class SegmentTests(unittest.TestCase):
    def test_the_shares_and_the_threshold(self) -> None:
        image = 0.05 * halves(0.3) + np.random.default_rng(0).normal(0, 0.005, (200, 200))
        image[:10] = np.nan
        found = segment_domains(stack(image), min_size=16)
        shares = segmentation_found(found)["percent_of_pixels"]
        self.assertAlmostEqual(sum(shares.values()), 100.0, delta=0.05)
        self.assertGreater(shares["neutral"], 20.0)  # there is none in this image
        [threshold] = segmentation_found(found)["thresholds"]
        self.assertEqual(
            segmentation_note(found),
            f": threshold ±{threshold:.3g}, {shares['negative']:.0f} % negative, "
            f"{shares['positive']:.0f} % positive, {shares['neutral']:.0f} % neutral",
        )
        bright = segmentation_found(segment_domains(stack(image), mode="bright"))["percent_of_pixels"]
        self.assertAlmostEqual(bright["bright"], 30.0, delta=0.5)
        numbered = segment_domains(stack(np.stack([image, image * 2.0])), mode="connected", apply_all_layers=True)
        self.assertAlmostEqual(segmentation_found(numbered)["percent_of_pixels"]["domains"], 30.0, delta=0.5)
        self.assertIn(" to ", segmentation_note(numbered))


class CentreHistogramTests(unittest.TestCase):
    def test_two_peaks(self) -> None:
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 1, (200, 200))
        for name, image, two in (
            ("domains", 0.05 * halves(0.3) + 0.01 * noise, True), ("equal", 0.05 * halves(0.5) + 0.02 * noise, True),
            ("merged", 0.03 * halves(0.3) + 0.08 * noise, False), ("one", 1000 + 20 * noise, False),
            ("counts", rng.poisson(5, (300, 300)), False), ("skewed", rng.exponential(1, (300, 300)), False),
            ("flat", np.ones((50, 50)), False), ("empty", np.full((50, 50), np.nan), False),
        ):
            with self.subTest(name):
                self.assertEqual(histogram_has_two_peaks(image), two)


class NoLightTests(unittest.TestCase):
    def setUp(self) -> None:
        rows, columns = np.mgrid[-1:1:200j, -1:1:200j]
        self.field = np.hypot(rows, columns) < 0.8
        rng = np.random.default_rng(2)
        self.plus, self.minus = (np.where(self.field, 1000.0, 0.0) + rng.normal(0, 3, self.field.shape) for _ in range(2))

    def test_pixels_beyond_one_are_counted(self) -> None:
        result = calculate_xmcd_stack(stack(self.plus), stack(self.minus))
        count = beyond_one(result)
        self.assertEqual(count, int(np.count_nonzero(np.abs(result.data) > 1.0)))
        self.assertGreater(count, 1000)
        self.assertRegex(beyond_one_note(result), rf"^; {count} pixels \(\d+ %\) beyond ±1: one of the images is negative there, as without light$")
        with_light = calculate_xmcd_stack(stack(self.plus + 100.0), stack(self.minus * 0.0))
        self.assertEqual((beyond_one(with_light), beyond_one_note(with_light)), (0, ""))  # 1 itself is possible

    def test_an_image_to_divide_by(self) -> None:
        self.assertRegex(dark_flat_note(stack(self.plus), "flat"), r"^; flat is almost 0 or negative in \d+ pixels \(\d+ %\): the result is noise there$")
        self.assertEqual(dark_flat_note(stack(self.plus + 200.0), "flat"), "")
        self.assertEqual(dark_flat_note(stack(np.where(self.field, 1000.0, 20.0)), "flat"), "")  # little light is light
        self.assertEqual(dark_flat_note(stack(np.where(self.field, 1000.0, 0.0)), "flat"), "")  # zeros are left out already
        self.assertEqual(dark_flat_note(ImageStack((self.plus + 1j)[None], name="flat"), "flat"), "")

    def test_an_image_to_divide_by_that_is_mostly_dark(self) -> None:
        # The median of all its pixels is that of the dark: only the negative
        # half of them was counted.
        rows, columns = np.mgrid[-1:1:200j, -1:1:200j]
        field = np.hypot(rows, columns) < 0.6
        flat = np.where(field, 1000.0, 0.0) + np.random.default_rng(3).normal(0, 3, field.shape)
        self.assertIn(f" {np.count_nonzero(~field)} pixels (72 %)", dark_flat_note(stack(flat), "flat"))

    def test_a_dark_border(self) -> None:
        self.assertAlmostEqual(dark_surround(self.plus), 1.0 - self.field.mean(), delta=0.06)  # with its margin
        side = np.where(np.mgrid[:200, :200][1] < 100, 300.0, 1000.0)
        slope = np.linspace(200, 1000, 200) * np.ones((200, 1))
        for name, image in {
            "a dark half": side, "a slope": slope, "one value": side * 0, "left out": np.where(self.field, self.plus, np.nan),
        }.items():
            with self.subTest(name):
                self.assertEqual(dark_surround(image), 0.0)
        # The dark one of two kinds of domains, and the ground of islands, reach
        # all corners now and then: they surround no field of view.
        rng = np.random.default_rng(7)
        for contrast in (0.1, 3.0):
            for _ in range(12):
                grain = ndi.gaussian_filter(rng.normal(size=(200, 200)), 8)
                domains = np.where(grain > np.quantile(grain, 0.75), 1.0 + contrast, 1.0)
                domains[[0, 0, -1, -1], [0, -1, 0, -1]] = 1.0
                self.assertEqual(dark_surround(1000 * domains + rng.normal(0, 20, domains.shape)), 0.0)
        inside = np.where(np.mgrid[:200, :200][1] // 25 % 2, 1300.0, 1000.0)
        self.assertGreater(dark_surround(np.where(self.field, inside, 20.0) + rng.normal(0, 20, inside.shape)), 0.4)


class FactorErrorTests(unittest.TestCase):
    def scatter(self, blur: float, size: int) -> tuple[float, float]:
        """(the real scatter of the factor, the error given), of 150 pairs."""
        rng, factors, errors = np.random.default_rng(3), [], []
        for _ in range(150):
            pair = []
            for level in (1000.0, 950.0):
                grain = rng.normal(size=(size + 8, size + 8))
                grain = ndi.gaussian_filter(grain, blur) if blur else grain
                pair.append(stack(level * (1 + 0.08 * grain[4:-4, 4:-4] / grain.std())))
            [(factor, error)] = factors_and_errors(*pair, (0, 0, size, size))
            factors.append(factor)
            errors.append(error)
        return float(np.std(factors)), float(np.mean(errors))

    def test_pixels_that_share_electrons(self) -> None:
        for blur, size in ((0.0, 30), (0.6, 30), (0.8, 30), (0.6, 12)):
            with self.subTest(blur=blur, size=size):
                real, given = self.scatter(blur, size)
                self.assertLess(abs(given / real - 1.0), 0.3)  # 2 to 3 times too small before

    def test_a_strip_of_one_row_and_a_perfect_pair(self) -> None:
        values = np.random.default_rng(5).normal(1000, 10, (4, 50))
        [(_factor, error)] = factors_and_errors(stack(values), stack(values[::-1]), (0, 1, 50, 1))
        self.assertGreater(error, 0.0)
        self.assertEqual(factors_and_errors(stack(values), stack(values), (0, 0, 50, 4)), [(1.0, 0.0)])

    def test_missing_pixels_say_nothing_of_the_noise(self) -> None:
        # Each reading fills 3 x 3 pixels. 512 missing columns on the left made
        # the error three times smaller, the same on the right did not.
        rng = np.random.default_rng(4)
        readings = np.kron(rng.choice([65.0, 135.0], (32, 64)), np.ones((3, 3)))
        empty = np.full((96, 512), np.nan)
        errors = []
        for values in (readings, np.hstack([empty, readings]), np.hstack([readings, empty])):
            flat = np.full_like(values, 100.0)
            [(_factor, error)] = factors_and_errors(stack(values), stack(flat), (0, 0, values.shape[1], 96))
            errors.append(error)
        np.testing.assert_allclose(errors, 0.35 / np.sqrt(32 * 64), rtol=0.05)
        np.testing.assert_allclose(errors, errors[0], rtol=1e-9)

    def test_one_pixel_says_nothing_of_the_error(self) -> None:
        # Its factor fits exactly: the error was given as 0.
        first, second = stack(np.full((6, 6), 80.0)), np.full((6, 6), np.nan)
        second[2, 2] = 100.0
        for region in ((2, 2, 1, 1), (1, 1, 3, 3)):
            with self.subTest(region=region), self.assertRaisesRegex(ValueError, "Only one pixel of the region"):
                factors_and_errors(first, stack(second), region)


class ParticleNoiseTests(unittest.TestCase):
    axis = np.arange(256.0)

    def found(self, image, **settings) -> dict:
        return analyze_particles(image, x_coords=self.axis, y_coords=self.axis, **settings).parameters

    def test_noise_is_told_from_particles(self) -> None:
        flat = np.full((256, 256), 1000.0)
        there = np.where(spots(256, 15, 8.0, 1), 1300.0, 1000.0)
        for settings in ({}, {"threshold_method": "li"}, {"threshold_method": "yen"}, {"threshold_method": "local"}):
            with self.subTest(settings):
                noise = self.found(camera(flat, 2, 0.08), **settings)
                self.assertGreater(noise["particle_count"], 0)
                self.assertIn("may be noise", doubtful_particles(noise))
        for settings, image in (({}, there), ({"threshold_method": "yen"}, there), ({"polarity": "dark"}, 2300.0 - there)):
            with self.subTest(settings):
                good = self.found(camera(image, 2, 0.05), min_area=50, **settings)
                self.assertEqual(good["particle_count"], 15)
                self.assertEqual(doubtful_particles(good), "")
        # Stray pixels on the ground are no noise of it.
        weak = camera(np.where(spots(256, 15, 8.0, 1), 700.0, 1000.0), 2, 0.04)
        weak.ravel()[[70, 9000, 33333, 60000]] = 65535.0
        for method in ("otsu", "li"):
            with self.subTest("strays", method=method):
                good = self.found(weak, polarity="dark", threshold_method=method, manual_threshold=850.0, min_area=50)
                self.assertGreater(good["contrast_to_noise"], 5.0)
        self.assertEqual(doubtful_particles(self.found(flat)), "")  # none at all, and no word
        self.assertEqual(doubtful_particles(self.found(there)), "")  # without noise

    def test_the_window_says_so_and_the_map_keeps_it(self) -> None:
        app = QApplication.instance() or QApplication([])
        window = ParticleAnalysisWindow("a", stack(camera(np.full((256, 256), 1000.0), 2, 0.08)))
        self.addCleanup(dispose, window)
        self.assertIn("The particles hardly stand out", window.status.text())
        saved = []
        window.save_requested.connect(lambda *what: saved.append(what[2]))
        window.save_particle_map()
        app.processEvents()
        self.assertIn("may be noise", saved[0]["note"])


class XMLDTests(unittest.TestCase):
    angles = np.deg2rad(np.arange(0.0, 180.0, 15.0))

    def layers(self, amplitude, axis: float = 20.0, *, decay: float = 0.0, noise: float = 0.01, angles=None) -> np.ndarray:
        angles = self.angles if angles is None else angles
        wave = np.cos(2 * (angles - np.deg2rad(axis)))[:, None, None] * np.broadcast_to(amplitude, (40, 40))
        light = 1.0 - decay * np.linspace(0, 1, angles.size)
        return 1000 * light[:, None, None] * (1 + wave) + np.random.default_rng(1).normal(0, 1000 * noise, wave.shape)

    def doubts(self, data) -> dict:
        return doubts_about_the_waves(data, self.angles, fit_xmld_map(data, self.angles), DEFAULT_XMLD_FIT_FUNCTION)

    def test_light_that_falls_makes_a_wave_in_every_pixel(self) -> None:
        shared = self.doubts(self.layers(0.0, decay=0.05, noise=0.002))["shared_wave"]
        self.assertAlmostEqual(shared["amplitude"], 17.6, delta=0.3)
        self.assertAlmostEqual(shared["angle_degrees"], 37.5, delta=1.0)
        # Domains across each other share none.
        domains = np.where(np.arange(40) < 20, 0.05, -0.05)
        self.assertEqual(self.doubts(self.layers(domains)), {})
        # Pixels without a value in one layer do not make one.
        gaps = self.layers(domains)
        gaps[:, :10] *= 3.0  # brighter there
        gaps[3, :10] = np.nan
        self.assertEqual(self.doubts(gaps), {})

    def test_a_layer_without_values_counts_as_not_there(self) -> None:
        for number in (0, 5):
            falling = self.layers(0.0, decay=0.05, noise=0.002)
            angles, others = np.delete(self.angles, number), np.delete(falling, number, axis=0)
            alone = doubts_about_the_waves(others, angles, fit_xmld_map(others, angles), DEFAULT_XMLD_FIT_FUNCTION)
            falling[number] = np.nan
            found = self.doubts(falling)
            self.assertEqual(found.keys(), alone.keys())
            for key, value in alone["shared_wave"].items():
                self.assertAlmostEqual(found["shared_wave"][key], value, places=6)
        angles = np.deg2rad(np.arange(0.0, 180.0, 36.0))
        for amplitude, noisy in ((0.0, True), (0.3, False)):
            data = self.layers(amplitude, noise=0.05, angles=angles)
            data[2] = np.nan
            found = doubts_about_the_waves(data, angles, fit_xmld_map(data, angles), DEFAULT_XMLD_FIT_FUNCTION)
            self.assertEqual(found.get("mostly_noise", False), noisy)

    def test_mostly_noise(self) -> None:
        self.assertTrue(self.doubts(self.layers(0.0, noise=0.05))["mostly_noise"])
        self.assertNotIn("mostly_noise", self.doubts(self.layers(0.1, noise=0.05)))
        # Over a part of 180° noise makes a wave two to three times as large.
        for degrees in (range(0, 61, 10), range(0, 91, 30), range(0, 91, 10)):
            angles = np.deg2rad(np.asarray(degrees, dtype=float))
            for amplitude, noisy in ((0.0, True), (0.2, False)):
                with self.subTest(degrees=degrees, amplitude=amplitude):
                    data = self.layers(amplitude, noise=0.05, angles=angles)
                    found = doubts_about_the_waves(data, angles, fit_xmld_map(data, angles), DEFAULT_XMLD_FIT_FUNCTION)
                    self.assertEqual(found.get("mostly_noise", False), noisy)

    def test_how_even_the_angles_are(self) -> None:
        for degrees, ratio, gap in (
            (np.arange(0, 180, 15), 1.0, 15.0), (np.arange(-90, 91, 30), 1.13, 30.0), (np.arange(0, 91, 10), 2.07, 90.0), ([0, 30, 60], 3.0, 120.0),
        ):
            given = np.deg2rad(np.asarray(degrees, dtype=float))
            self.assertAlmostEqual(uneven_directions(given), ratio, delta=0.01)
            self.assertAlmostEqual(widest_gap(given), gap, places=6)

    def test_the_dialog_says_when_noise_prefers_directions(self) -> None:
        QApplication.instance() or QApplication([])
        dialog = XMLDFitDialog(stack(np.zeros((10, 8, 8))))
        self.addCleanup(dispose, dialog)
        dialog.spin_first_angle.setValue(0.0)
        dialog.spin_angle_step.setValue(18.0)
        width = dialog.sizeHint().width()
        self.assertNotIn("noise", dialog.label_fit_angles.text())
        dialog.spin_angle_step.setValue(10.0)
        self.assertEqual(dialog.label_fit_angles.text(), "10 angles, a gap of 90°: noise prefers some directions.")
        self.assertIn("0, 10, 20", dialog.label_fit_angles.toolTip())
        self.assertLessEqual(dialog.sizeHint().width(), width)

    def test_the_errors_of_one_pixel(self) -> None:
        QApplication.instance() or QApplication([])
        data = self.layers(0.1, noise=0.03)
        result = fit_xmld_map(data, self.angles)
        window = XMLDInteractiveFitWindow(stack(data), result, self.angles, DEFAULT_XMLD_FIT_FUNCTION, source_name="s")
        self.addCleanup(dispose, window)
        squares = []
        for pixel in range(400):
            window.show_pixel(*divmod(pixel, 40))
            squares.append([value**2 for value in window.pixel_fit()["errors"].values()])
        real = result.coefficients.reshape(3, -1).std(axis=1)
        np.testing.assert_allclose(np.sqrt(np.mean(squares, axis=0)), real, rtol=0.15)
        self.assertRegex(window.line.text(), r"K1 = [\d.]+ ± [\d.]+ .*K2 = [\d.]+° ± [\d.]+°")
        noise = self.layers(0.0, noise=0.03)
        window.source, window.result = stack(noise), fit_xmld_map(noise, self.angles)
        weak = np.argmin(window.result.coefficients[1])
        window.show_pixel(*divmod(int(weak), 40))
        self.assertRegex(window.line.text(), r"K2 = -?[\d.]+° \(uncertain\)")
        # Points on the curve: no errors to tell.
        exact = self.layers(0.1, noise=0.0)
        window.source, window.result = stack(exact), fit_xmld_map(exact, self.angles)
        window.show_pixel(3, 3)
        self.assertEqual(window.pixel_fit()["errors"], {})
        self.assertNotIn("±", window.line.text())


class SmallWordsTests(unittest.TestCase):
    def test_flatten_dialog_says_what_stays(self) -> None:
        QApplication.instance() or QApplication([])
        dialog = FlattenBackgroundDialog(stack(np.zeros((8, 8))))
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.array_size(), 15)
        self.assertIn("up to about 4 px", dialog.lbl_kept.text())
        width = dialog.sizeHint().width()
        dialog.spin_size.setValue(401)
        self.assertIn("up to about 100 px", dialog.lbl_kept.text())
        dialog.spin_passes.setValue(4)
        self.assertIn("up to about 200 px", dialog.lbl_kept.text())
        self.assertLessEqual(dialog.sizeHint().width(), width + 20)
        dialog.spin_size.setValue(15)
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("median"))
        self.assertIn("Keeps spots up to about 8 px", dialog.lbl_kept.text())
        self.assertLessEqual(dialog.sizeHint().width(), width)
        rows, columns = np.mgrid[:80, :80]
        spot = np.where(np.hypot(rows - 40, columns - 40) <= 4, 1.0, 0.0)  # and it does keep it
        np.testing.assert_array_equal(remove_background_by_flattening(stack(spot), size=15, passes=1, method="median").data[0], spot)

    def test_v_sem_says_for_what(self) -> None:
        text = format_region_statistics(region_statistics(stack(np.arange(16.0).reshape(4, 4)), (0, 0, 4, 4), 0), "s")
        [line] = [line for line in text.splitlines() if "V_sem" in line]
        self.assertTrue(line.endswith("(for independent pixels)"))


class StatusTests(_Buttons):
    """What the main window says, and what the History keeps."""

    def said(self) -> str:
        return self.window.statusBar().currentMessage()

    def record(self, item) -> dict:
        return item.stack.data_array.attrs[HISTORY][-1]

    def test_a_dark_surround(self) -> None:
        test = NoLightTests()
        test.setUp()
        plus, minus = self.load("plus", test.plus[None]), self.load("minus", test.minus[None])
        with patch.object(self.window, "_select_xmcd_sources", return_value=(plus, minus)):
            self.made_by(self.window.calculate_selected_xmcd, plus, minus)
        self.assertRegex(self.said(), r"pixels \(\d+ %\) beyond ±1: one of the images is negative there, as without light\.$")
        self.show(plus)
        with self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=2, apply_all_layers=True, use_roi=False):
            self.window.remove_active_background()
        self.assertRegex(self.said(), r"the dark border \(5\d % of the image\) bends it")
        tip = self.window.statusBar().toolTip()
        self.assertEqual(" ".join(tip.split()), " ".join(self.said().split()))
        self.assertLessEqual(max(map(len, tip.splitlines())), 90)  # Qt does not wrap it: it left the screen
        self.show(minus)
        with self.dialog("FlattenBackgroundDialog", array_size=21, pass_count=1, flattening_method="gaussian",
                         flattening_kind="additive", apply_all_layers=True):
            self.window.flatten_active_background()
        self.assertIn("bends it", self.said())

    def test_segment_and_centre(self) -> None:
        image = 0.05 * halves(0.3) + np.random.default_rng(0).normal(0, 0.01, (200, 200))
        item = self.load("xmcd", image[None])
        with self.dialog("DomainSegmentationDialog", app_xmcd, threshold_method="otsu", segmentation_mode="signed", threshold_value=0.0,
                         smoothing_sigma=0.0, minimum_size=0, fill_holes=True, apply_all_layers=False):
            found = self.made_by(self.window.segment_active_domains)
        self.assertRegex(self.said(), r"threshold ±0\.0\d+, \d+ % negative, \d+ % positive, \d+ % neutral")
        self.assertEqual(set(self.record(found)["percent_of_pixels"]), {"negative", "positive", "neutral"})
        self.show(item)
        self.window.centre_active_histogram()
        self.assertIn("(it has two peaks, and the higher one is at zero now)", self.said())
        self.assertIn("That need not be zero XMC(L)D.", self.said())
        counts = self.load("counts", 1000.0 + np.random.default_rng(0).normal(0, 20, (1, 100, 100)))
        self.show(counts)  # no XMC(L)D: no word of one
        self.window.centre_active_histogram()
        self.assertRegex(self.said(), r"subtracted (99|100)\d\.\d+, the most frequent value\.$")

    def test_the_zero_of_an_interactive_xmcd(self) -> None:
        plus, minus = (camera(np.full((60, 80), level), seed, 0.05) for level, seed in ((1000.0, 1), (900.0, 2)))
        first, second = self.load("CL", plus[None]), self.load("CR", minus[None])
        with patch.object(self.window, "_select_xmcd_sources", return_value=(first, second)):
            self.window.open_interactive_xmcd()
        window = self.window.interactive_xmcd_windows[-1]
        self.addCleanup(window.close)
        window.btn_show_stats.setChecked(True)
        self.app.processEvents()
        self.assertNotIn("Zero in ROI", window.lbl_stats.text())
        window.chk_zero.setChecked(True)  # 16 × 12 pixels
        self.assertRegex(window.spin_factor.toolTip(), r"factor 1\.\d+ ± 0\.0\d+, XMC\(L\)D ± 0\.\d+ %")
        self.assertRegex(window.lbl_stats.text(), r"Zero in ROI: factor .* make the blue rectangle larger")
        stats = window.statistics()
        f_w2 = stats["w2_scaled"]["mean"]
        self.assertAlmostEqual(stats["xmcd_of_the_means"], (stats["w1"]["mean"] - f_w2) / (stats["w1"]["mean"] + f_w2), places=12)
        self.window._set_active_window(window.item_id)
        saved = self.made_by(window.save_requested.emit)
        record = saved.stack.data_array.attrs[HISTORY][0]
        self.assertAlmostEqual(record["zero_error"], record["factor_error"] / record["factor"] / 2, places=12)
        self.assertIn("make the blue rectangle larger", self.said())


if __name__ == "__main__":
    unittest.main()
