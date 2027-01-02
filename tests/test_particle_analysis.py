from __future__ import annotations

import csv
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractItemView, QApplication, QFileDialog, QMessageBox
from skimage import morphology, restoration

from pyathina.models import ImageStack, triangle_border
from pyathina.particle_analysis import (
    PARTICLE_COLUMNS,
    ParticleAnalysisWindow,
    analyze_particles,
    closed,
    opened,
    rolling_ball_background,
)


def _disks(size: int = 256, count: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size))
    placed = []
    while len(placed) < count:
        cy, cx = rng.uniform(15, size - 15, 2)
        if all((cy - y) ** 2 + (cx - x) ** 2 > 18**2 for y, x in placed):
            placed.append((cy, cx))
            image[(yy - cy) ** 2 + (xx - cx) ** 2 <= 6**2] = 100.0
    return image


class ParticleAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.axis = np.arange(256, dtype=float)

    def test_counts_separated_disks_exactly(self) -> None:
        image = _disks() + np.random.default_rng(1).normal(0, 4, (256, 256))
        result = analyze_particles(image, x_coords=self.axis, y_coords=self.axis)
        self.assertEqual(len(result.measurements), 60)
        areas = [row["area_px"] for row in result.measurements]
        self.assertAlmostEqual(np.median(areas), np.pi * 36, delta=10)

    @staticmethod
    def _on_uneven_axes(shape, x, y, **more) -> list[dict]:
        """The particles of ``shape(x, y)`` (true or false), as they are."""
        image = 100.0 * shape(*np.meshgrid(x, y))
        return analyze_particles(
            image, x_coords=x, y_coords=y, threshold_method="manual", manual_threshold=50.0, gaussian_sigma=0.0,
            min_area=5, **more,
        ).measurements

    def test_a_round_particle_stays_whole_on_an_uneven_axis(self) -> None:
        # The separation took every step as the mean one: 2 to 13 particles for one.
        x = np.concatenate([np.arange(200) * 0.05, 10.0 + np.arange(50) * 0.2])
        y = np.arange(120) * 0.1
        for across, down in ((x, y), (x[::-1], y[::-1])):
            for middle, radius in ((5.0, 1.0), (5.0, 3.0), (15.0, 2.0), (15.0, 4.0), (10.0, 3.0)):
                with self.subTest(middle=middle, radius=radius, falls=across[0] > across[-1]):
                    found = self._on_uneven_axes(lambda x, y: np.hypot(x - middle, y - 6.0) <= radius, across, down)
                    self.assertEqual(len(found), 1)
                    self.assertAlmostEqual(found[0]["area"] / (np.pi * radius**2), 1.0, delta=0.06)
            # The same with x and y exchanged; and two that touch are still two.
            found = self._on_uneven_axes(lambda y, x: np.hypot(x - 5.0, y - 6.0) <= 3.0, down, across)
            self.assertEqual(len(found), 1)
            for middle in (5.0, 15.0):
                found = self._on_uneven_axes(
                    lambda x, y: (np.hypot(x - middle, y - 3.5) <= 2.0) | (np.hypot(x - middle, y - 7.1) <= 2.0),
                    across, down,
                )
                self.assertEqual(len(found), 2)

    def test_solidity_on_an_uneven_axis_is_that_of_the_shape(self) -> None:
        # Counted in pixels the long side of a triangle was bent: 0.70.
        x = np.concatenate([np.arange(50) * 0.2, 10.0 + np.arange(200) * 0.05])
        y = np.arange(200) * 0.1
        for across in (x, x[::-1]):
            triangle, = self._on_uneven_axes(
                lambda x, y: (x > 2.0) & (y > 2.0) & ((x - 2.0) + (y - 2.0) < 15.0), across, y, watershed_enabled=False
            )
            self.assertGreater(triangle["solidity"], 0.98)
            self.assertLessEqual(triangle["solidity"], 1.0)
            corner, = self._on_uneven_axes(  # 1 - 1/4 of a square, over the hull of it: 3/4 to 7/8
                lambda x, y: (abs(x - 10) < 5) & (abs(y - 10) < 5) & ~((x > 10) & (y > 10)), across, y,
                watershed_enabled=False,
            )
            self.assertAlmostEqual(corner["solidity"], 6 / 7, delta=0.02)

    def test_an_axis_that_is_no_length_keeps_the_measures_it_had(self) -> None:
        # The exact distances and the hull need two axes that run one way and have a step: beside one
        # that turns back the centre fell back to a count of pixels (3.95), and beside one of a single
        # value the distances were divided by 0.
        x = np.concatenate([np.arange(40) * 0.1, 4.0 + np.arange(40) * 0.5])
        image = np.zeros((60, 80))
        image[10:20, 30:50] = 100.0  # from 2.95 to 8.75 along x
        image[35:50, 5:25] = 100.0
        for y in (np.concatenate([np.arange(30), np.arange(30)[::-1]]) * 0.3, np.full(60, 2.0)):
            for separated in (False, True):
                with self.subTest(turns_back=y[0] != y[1], separated=separated), warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)  # a division by 0
                    found = analyze_particles(
                        image, x_coords=x, y_coords=y, threshold_method="manual", manual_threshold=50.0,
                        gaussian_sigma=0.0, min_area=5, watershed_enabled=separated,
                    ).measurements
                    self.assertEqual(sum(row["area_px"] for row in found), 500.0)
                    self.assertTrue(all(0.9 < row["solidity"] <= 1.0 for row in found))
                    if not separated:  # (the separation cuts a long rectangle, as on even axes)
                        self.assertEqual([row["area_px"] for row in found], [200.0, 300.0])
                        self.assertAlmostEqual(found[0]["centroid_x"], 5.85, places=6)
                        self.assertTrue(np.isnan(found[0]["perimeter"]))

    def test_a_particle_around_a_pixel_without_a_value_has_a_mean(self) -> None:
        # Filling the particle's hole takes the NaN pixel in: its mean
        # intensity is that of its pixels with a value (it was NaN).
        image = np.zeros((40, 40))
        image[10:20, 10:20] = 5.0
        image[14, 14] = np.nan
        result = analyze_particles(
            image,
            x_coords=np.arange(40.0),
            y_coords=np.arange(40.0),
            threshold_method="manual",
            manual_threshold=1.0,
            gaussian_sigma=0.0,
            watershed_enabled=False,
            min_area=4,
        )
        self.assertEqual(len(result.measurements), 1)
        self.assertEqual(result.measurements[0]["area_px"], 100.0)
        self.assertEqual(result.measurements[0]["mean_intensity"], 5.0)

    def test_a_particle_of_angles_has_their_circular_mean(self) -> None:
        # Axes at 88 to 92 degrees; 92 is stored as -88, a hole that Fill
        # holes takes in. The plain mean of the numbers is 80.96.
        image = np.zeros((40, 40))
        image[10:20, 10:20] = 88.0
        image[14, 12:16] = -88.0
        settings = dict(
            x_coords=np.arange(40.0), y_coords=np.arange(40.0), threshold_method="manual", manual_threshold=45.0,
            gaussian_sigma=0.0, watershed_enabled=False, min_area=4,
        )
        result = analyze_particles(image, period=180.0, **settings)
        self.assertEqual([row["area_px"] for row in result.measurements], [100.0])
        self.assertAlmostEqual(result.measurements[0]["mean_intensity"], 88.16, places=2)
        self.assertEqual((result.parameters["mean"], result.parameters["angle_period"]), ("circular", 180.0))
        plain = analyze_particles(image, **settings)
        self.assertAlmostEqual(plain.measurements[0]["mean_intensity"], (96 * 88 - 4 * 88) / 100)
        self.assertNotIn("mean", plain.parameters)

    def test_oblong_pixels(self) -> None:
        # An ellipse of 3 x 1.5 µm, turned by 30 degrees: its perimeter (by
        # Ramanujan's formula 14.53 µm) and its eccentricity, sqrt(3)/2,
        # were those of its shape in pixels.
        turn = np.radians(30.0)
        for dx, dy in ((0.05, 0.05), (0.05, 0.2), (0.2, 0.1)):
            x, y = np.arange(-4.0, 4.0, dx), np.arange(-4.0, 4.0, dy)
            along = x * np.cos(turn) + y[:, None] * np.sin(turn)
            across = y[:, None] * np.cos(turn) - x * np.sin(turn)
            image = np.where((along / 3.0) ** 2 + (across / 1.5) ** 2 <= 1.0, 100.0, 0.0)
            [row] = analyze_particles(
                image, x_coords=x, y_coords=y, gaussian_sigma=0.0, watershed_enabled=False
            ).measurements
            with self.subTest(dx=dx, dy=dy):
                self.assertAlmostEqual(row["area"], np.pi * 4.5, delta=0.1)
                self.assertAlmostEqual(row["eccentricity"], np.sqrt(0.75), delta=0.01)
                if dx == dy:
                    self.assertAlmostEqual(row["perimeter"], 14.53, delta=0.3)
                    self.assertAlmostEqual(row["circularity"], 4 * np.pi * np.pi * 4.5 / 14.53**2, delta=0.04)
                else:
                    self.assertTrue(np.isnan(row["perimeter"]) and np.isnan(row["circularity"]))
        # Sides alike to 1 %: the count itself is no more exact.
        axis = np.arange(256, dtype=float)
        same, near = (
            analyze_particles(_disks(), x_coords=axis, y_coords=axis * step).measurements for step in (1.0, 1.005)
        )
        for first, second in zip(same, near):
            self.assertAlmostEqual(second["perimeter"] / first["perimeter"], 1.0025, places=4)

    def test_fast_background_matches_the_full_rolling_ball(self) -> None:
        yy, xx = np.mgrid[0:256, 0:256]
        image = _disks() + 50 + 40 * np.exp(-((xx - 120) ** 2 + (yy - 90) ** 2) / 90.0**2)
        image += np.random.default_rng(2).normal(0, 3, image.shape)
        for radius in (20, 40):  # shrink factors 2 and 4
            fast = rolling_ball_background(image, radius)
            full = restoration.rolling_ball(image, radius=radius)
            self.assertTrue(np.all(fast <= image + 1e-9))
            self.assertLess(np.median(np.abs(fast - full)), 3.0)
            counted = analyze_particles(
                image, x_coords=self.axis, y_coords=self.axis,
                background_radius=radius,
            )
            self.assertEqual(len(counted.measurements), 60)

    def test_the_ball_asks_for_no_unit(self) -> None:
        # The ball was measured against the values: under an image of about 1
        # it rose into the discs, which fell to 44 pieces.
        yy, xx = np.mgrid[:240, :240]
        light = 1.0 + 0.5 * xx / 240
        discs = np.zeros(light.shape, dtype=bool)
        for row, column in ((50, 50), (50, 150), (120, 100), (190, 50), (190, 190), (120, 200)):
            discs |= (yy - row) ** 2 + (xx - column) ** 2 <= 14**2
        noise = np.random.default_rng(5).normal(0, 0.01, light.shape)
        axis = np.arange(240.0)
        for polarity, sign in (("bright", 1.0), ("dark", -1.0)):
            image = light + sign * 0.4 * discs + noise
            hot = image.copy()
            hot[5, 5] += sign * 1000.0  # makes no other scale
            for radius in (30, 60):
                for unit, picture in ((1000.0, image), (1.0, image), (0.001, image), (1.0, hot)):
                    rows = analyze_particles(
                        unit * picture, x_coords=axis, y_coords=axis, background_radius=radius,
                        polarity=polarity, fill_holes=False,
                    ).measurements
                    with self.subTest(polarity=polarity, radius=radius, unit=unit, hot=picture is hot):
                        found = [row["area_px"] for row in rows if row["area_px"] > 100]
                        self.assertEqual(len(found), 6)
                        self.assertLess(max(abs(area - 613) for area in found), 13)
                        self.assertLessEqual(len(rows) - 6, int(picture is hot))

    def test_the_ball_leaves_images_in_counts_as_they_were(self) -> None:
        # On 4096 grey levels for every image the ball was 20 times flatter
        # under an 8-bit one and left its uneven light: 19 particles for 9.
        from pyathina.particle_analysis import _less_background, rolling_ball_background

        yy, xx = np.mgrid[:400, :400]
        discs = np.zeros(yy.shape, dtype=bool)
        for row in (90, 200, 310):
            for column in (90, 200, 310):
                discs |= (yy - row) ** 2 + (xx - column) ** 2 <= 14**2
        light = 50 + 150 * np.exp(-((yy - 200) ** 2 + (xx - 200) ** 2) / (2 * 150.0**2))
        noise = np.random.default_rng(3).normal(0, 2, light.shape)
        image = np.round(light + 40 * discs + noise)
        axis = np.arange(400.0)
        for unit in (1.0, 0.001):
            with self.subTest(unit=unit):
                rows = analyze_particles(
                    unit * image, x_coords=axis, y_coords=axis, background_radius=60, fill_holes=False
                ).measurements
                self.assertEqual(len(rows), 9)
                self.assertLess(max(abs(row["area_px"] - 613) for row in rows), 90)
        # An image that spans 255 or more: the same numbers as ever.
        counts = 10.0 * image
        np.testing.assert_array_equal(
            _less_background(counts, 60), counts - rolling_ball_background(counts, 60)
        )

    def test_large_radii_take_no_memory(self) -> None:
        # scikit-image's ball of 90 000 pixels took 260 GB, its table for a
        # disk of 100 pixels 10 GB: the system ended athina.
        rng = np.random.default_rng(0)
        image = rng.random((20, 31))
        narrow = image[:6]  # too narrow to be shrunk: scikit-image's ball
        for radius in (7, 25, 60):
            np.testing.assert_array_equal(
                rolling_ball_background(narrow, radius),
                restoration.rolling_ball(narrow, radius=radius),
            )
        for radius in (1, 3, 9):
            mask, disk = rng.random((20, 31)) < 0.6, morphology.disk(radius)
            np.testing.assert_array_equal(opened(mask, radius), morphology.opening(mask, disk))
            np.testing.assert_array_equal(closed(mask, radius), morphology.closing(mask, disk))
        # A disk larger than the image: nothing comes of nothing (it did).
        self.assertFalse(closed(np.zeros((2, 20), dtype=bool), 16).any())
        self.assertTrue(opened(np.ones((2, 20), dtype=bool), 16).all())
        result = analyze_particles(
            image, x_coords=np.arange(31.0), y_coords=np.arange(20.0),
            background_radius=100_000, opening_radius=1000, closing_radius=1000,
        )
        self.assertEqual(result.labels.shape, (20, 31))

    def test_area_limits_remove_small_and_large_objects(self) -> None:
        image = _disks()
        image[5:7, 100:102] = 100.0  # a 4-pixel speck away from the disks
        result = analyze_particles(
            image, x_coords=self.axis, y_coords=self.axis,
            min_area=20, max_area=50, exclude_border=False,
        )
        self.assertEqual(len(result.measurements), 0)  # disks are ~113 px
        result = analyze_particles(
            image, x_coords=self.axis, y_coords=self.axis,
            min_area=20, exclude_border=False,
        )
        self.assertEqual(len(result.measurements), 60)
        self.assertEqual(int(result.labels.max()), 60)  # relabelled 1..N

    def test_triangle_on_whole_numbers(self) -> None:
        # An 8-bit picture has fewer levels than the histogram had bins: the
        # empty bin beside the peak of the ground was taken for its foot.
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[:120, :120]
        true = np.zeros((120, 120), bool)
        for cy in range(20, 120, 40):
            for cx in range(20, 120, 40):
                true |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 81
        values = np.rint(np.where(true, 160.0, 60.0) + rng.normal(0.0, 5.0, true.shape))
        for name, image, dark in (
            ("8 bit", values, False), ("dark", 255.0 - values, True), ("normalised", values / 255.0, False),
            ("counts", rng.poisson(np.where(true, 40.0, 5.0)).astype(float), False),
            ("two levels", true * 1.0, False), ("three levels", true * 1.0 + (true & (xx > 60)), False),
        ):
            with self.subTest(name):
                found = analyze_particles(
                    image, x_coords=np.arange(120.0), y_coords=np.arange(120.0), threshold_method="triangle",
                    polarity="dark" if dark else "bright", gaussian_sigma=0.0, fill_holes=False,
                )
                self.assertEqual(len(found.measurements), 9)
                self.assertLess(np.mean((found.labels > 0) != true), 0.01)
        # With as many levels as bins it is as it was.
        from skimage.filters import threshold_triangle

        many = rng.normal(0.0, 1.0, 5000)
        self.assertEqual(triangle_border(many), threshold_triangle(many))

    def test_opening_and_closing_use_current_scikit_image(self) -> None:
        image = _disks()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            result = analyze_particles(
                image, x_coords=self.axis, y_coords=self.axis,
                opening_radius=1, closing_radius=1,
            )
        self.assertEqual(len(result.measurements), 60)


class ShapeTests(unittest.TestCase):
    """Shapes whose particles and sizes are known."""

    def found(self, image, *, dx=1.0, dy=1.0, x=None, y=None, separate=False, **given):
        rows, columns = image.shape
        return analyze_particles(
            image, x_coords=dx * np.arange(columns) if x is None else x, y_coords=dy * np.arange(rows) if y is None else y,
            threshold_method="manual", manual_threshold=0.5, gaussian_sigma=0, watershed_enabled=separate,
            fill_holes=False, **{"min_area": 1, **given},
        )

    def test_a_turned_image_has_the_same_perimeter(self) -> None:
        """Pixels 1 % longer than wide gave a perimeter, pixels 1 % wider than
        long none."""
        image = np.zeros((20, 24))
        image[5:13, 4:15] = 1
        for step, known in ((1.0, True), (1.01005, True), (1.02, False)):
            one = self.found(image, dx=step).measurements[0]
            other = self.found(image.T, dy=step).measurements[0]
            self.assertEqual(bool(np.isfinite(one["perimeter"])), known)
            for key in ("area", "perimeter", "circularity", "eccentricity"):
                np.testing.assert_allclose(one[key], other[key], rtol=1e-12, err_msg=f"{step} {key}")

    def test_a_shape_with_a_flat_middle_stays_one_particle(self) -> None:
        """A rod is as far from its border all along its middle: each end of
        that line got a seed, and the watershed cut the rod."""
        for height, width in ((2, 10), (6, 20), (9, 20), (10, 10)):
            image = np.zeros((48, 48))
            image[10:10 + height, 10:10 + width] = 1
            for turned in (image, image.T):
                result = self.found(turned, separate=True, peak_distance=5)
                self.assertEqual(len(result.measurements), 1, (height, width))
                np.testing.assert_array_equal(result.labels > 0, turned > 0)
        y, x = np.mgrid[-48:49, -48:49]
        pair = (((x - 8) ** 2 + y**2 <= 100) | ((x + 8) ** 2 + y**2 <= 100)).astype(float)
        self.assertEqual(len(self.found(pair, separate=True, peak_distance=5).measurements), 2)

    def test_a_rod_at_any_angle_stays_one_particle(self) -> None:
        """Its middle line goes up and down with the pixels, and each of its
        tops cut it: 3 to 15 particles."""
        bent = np.cumsum(np.linspace(0.8, 1.2, 97))
        rods = ((20, 6), (40, 5), (40, 7), (36, 12))
        for dx, dy, axis, sizes in ((1.0, 1.0, None, rods), (1.0, 0.5, None, rods[::3]), (1.0, 1.0, bent, rods)):
            x = dx * np.arange(97) if axis is None else axis
            y = dy * np.arange(97)
            for length, width in sizes:
                for degrees in range(0, 180, 5):
                    way = np.radians(degrees)
                    across, down = x - x[48] - 0.3, (y - y[48] - 0.2)[:, None]
                    along = np.abs(across * np.cos(way) + down * np.sin(way))
                    aside = np.abs(down * np.cos(way) - across * np.sin(way))
                    rod = ((along <= length / 2 * dy) & (aside <= width / 2 * dy)).astype(float)
                    result = self.found(rod, x=x, y=y, separate=True, peak_distance=5)
                    self.assertEqual(len(result.measurements), 1, (dx, dy, length, width, degrees))
                    np.testing.assert_array_equal(result.labels > 0, rod > 0)

    def test_discs_are_cut_where_there_is_a_neck(self) -> None:
        """Where ImageJ 1.54p's Watershed cuts them too."""
        y, x = np.mgrid[:120, :120]
        for radius, first_cut in ((4, 6), (6, 8), (10, 10), (15, 12), (25, 16)):
            for apart in range(radius // 2, 2 * radius + 3):
                pair = ((x - 32) ** 2 + (y - 55) ** 2 <= radius**2) | ((x - 32 - apart) ** 2 + (y - 55) ** 2 <= radius**2)
                count = len(self.found(pair.astype(float), separate=True, peak_distance=5).measurements)
                self.assertEqual(count, 2 if apart >= first_cut else 1, (radius, apart))

    def test_a_single_pixel_is_round_on_any_axis(self) -> None:
        """Its eccentricity was 1 on an uneven axis, from rounding alone."""
        image = np.zeros((20, 20))
        image[5, 5] = 1
        for step in (0.01, 1.3):
            for first in (0.0, 1.0, 100.0):
                x = step * (np.arange(20) + first)
                x[-1] += step
                row = self.found(image, x=x, y=x).measurements[0]
                self.assertAlmostEqual(row["eccentricity"], 0.0, places=6)


def _covered(item) -> tuple:
    """The area (x, y, width, height) an image item is drawn on."""
    rect = item.mapRectToParent(item.boundingRect())
    return (rect.x(), rect.y(), rect.width(), rect.height())


class ParticleAnalysisWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_overlay_and_highlight_lie_on_the_image(self) -> None:
        stack = ImageStack(
            _disks(size=128, count=5)[np.newaxis], name="particles"
        ).with_linear_axis_ranges(x_range=(0.0, 12.7), y_range=(0.0, 6.35))
        window = ParticleAnalysisWindow("particles", stack)
        self.addCleanup(window.close)
        image_area = (-0.05, -0.025, 12.8, 6.4)

        np.testing.assert_allclose(_covered(window.image_item), image_area)
        np.testing.assert_allclose(_covered(window.overlay_item), image_area)
        window.table.selectRow(0)
        self.assertIsNotNone(window.highlight_item.image)
        np.testing.assert_allclose(_covered(window.highlight_item), image_area)

        window.update_analysis()
        np.testing.assert_allclose(_covered(window.overlay_item), image_area)

    def test_a_layer_without_values_shows_and_saves_no_particles(self) -> None:
        # Those of the layer before stayed, and Save stored them as this
        # layer's; Export CSV of a window without any failed (2026-12-13).
        image = _disks(size=128, count=5)
        window = ParticleAnalysisWindow("layers", ImageStack(np.stack([image, np.full_like(image, np.nan)]), name="layers"))
        self.addCleanup(window.close)
        saved = []
        window.save_requested.connect(lambda *what: saved.append(what))
        self.assertEqual(window.table.rowCount(), 5)
        with mock.patch.object(QMessageBox, "warning") as warning, mock.patch.object(
            QFileDialog, "getSaveFileName"
        ) as choose, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an image of NaN
            window._layer_changed(1)
            warning.assert_called_once()
            self.assertIsNone(window.result)
            self.assertEqual(window.table.rowCount(), 0)
            window.save_particle_map()
            window.export_csv()
            choose.assert_not_called()
        self.assertEqual(saved, [])
        window._layer_changed(0)
        self.assertEqual(window.table.rowCount(), 5)
        window.save_particle_map()
        self.assertEqual(saved[0][2]["source_layer"], 0)

    def test_the_chosen_particle_stays_chosen_in_a_sorted_table(self) -> None:
        """The row stayed chosen, not the particle: after an export or a click
        on the image another one was marked."""
        image = np.zeros((64, 100))
        for left, width in ((10, 12), (40, 6), (70, 18)):
            image[10:20, left:left + width] = 100
        window = ParticleAnalysisWindow("Fe", ImageStack(image[np.newaxis], name="Fe"))
        self.addCleanup(window.close)
        window.chk_watershed.setChecked(False)
        window.update_analysis()
        table, column = window.table, PARTICLE_COLUMNS.index("area_px")

        def chosen() -> int:
            label = int(table.item(table.selectedItems()[0].row(), 0).text())
            np.testing.assert_array_equal(window.highlight_item.image[..., 3] > 0, window.result.labels == label)
            return label

        for order in (Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder):
            table.sortItems(column, order)
            for row in range(3):
                table.selectRow(row)
                label = chosen()
                with mock.patch("pyathina.particle_analysis.save_csv", return_value=None) as saved:
                    window.export_csv()
                saved.assert_called_once()
                self.assertEqual(chosen(), label)

    def test_export_csv_measures_the_dataset_as_it_is_now(self) -> None:
        # Processed since the window opened, the dataset had five particles:
        # the file held the three of before, and Save the five (2026-12-26).
        def spots(centres, radius):
            y, x = np.mgrid[:64, :200]
            image = np.zeros((64, 200))
            for column in centres:
                image[(x - column) ** 2 + (y - 32) ** 2 <= radius**2] = 100.0
            return ImageStack(image[np.newaxis], name="Fe")

        present = [spots((30, 80, 130), 10)]
        window = ParticleAnalysisWindow("Fe", present[0], stack_provider=lambda: present[0])
        self.addCleanup(window.close)
        saved = []
        window.save_requested.connect(lambda *what: saved.append(what[2]["measurements"]))

        def exported():
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "Fe.csv"
                with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    window.export_csv()
                return [float(row["area"]) for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines())]

        # Of 317 and 113 pixels; Opening takes the tips off the larger ones.
        self.assertEqual(exported(), [313.0] * 3)
        self.assertNotIn("dataset changed", window.status.text())
        present[0] = spots((20, 60, 100, 140, 180), 6)
        self.assertEqual(exported(), [113.0] * 5)
        self.assertIn("The dataset changed", window.status.text())
        self.assertIn("Exported 5 particles", window.status.text())
        self.assertEqual(window.table.rowCount(), 5)
        window.save_particle_map()
        self.assertEqual([row["area"] for row in saved[-1]], [113.0] * 5)

    def test_export_csv_leaves_the_view_and_the_chosen_particle(self) -> None:
        # Measured again for the file, the image was shown whole and the
        # chosen particle lost its mark, its row still selected (2026-12-26).
        y, x = np.mgrid[:64, :200]
        image = np.zeros((64, 200))
        for column in (30, 80, 130):
            image[(x - column) ** 2 + (y - 32) ** 2 <= 100] = 100.0
        window = ParticleAnalysisWindow("Fe", ImageStack(image[np.newaxis], name="Fe"))
        self.addCleanup(window.close)
        window.table.selectRow(1)
        label = int(window.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
        window.image_plot.vb.setRange(xRange=(60.0, 100.0), yRange=(20.0, 44.0), padding=0)
        view = window.image_plot.vb.viewRange()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Fe.csv"
            with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                window.export_csv()
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 4)
        np.testing.assert_allclose(window.image_plot.vb.viewRange(), view)
        self.assertEqual([item.row() for item in window.table.selectedItems()], [1] * len(PARTICLE_COLUMNS))
        marked = window.highlight_item.image
        self.assertIsNotNone(marked)
        np.testing.assert_array_equal(marked[..., 3] > 0, window.result.labels == label)

    def test_no_shape_where_x_and_y_have_different_units(self) -> None:
        # 0.1 µm by 0.1 nm was taken for a square pixel: a disc of pixels had
        # a perimeter, circularity 1.01 and eccentricity 0 (2026-12-26).
        y, x = np.mgrid[:80, :80]
        image = np.where((x - 40) ** 2 + (y - 40) ** 2 <= 20**2, 100.0, 0.0)[np.newaxis]
        shape = ("perimeter", "circularity", "eccentricity")
        for units, high, known in (
            (("µm", "µm"), 7.9, True),
            (("um", "µm"), 7.9, True),  # one unit in two spellings
            (("µm", "nm"), 7.9, False),
            (("µm", "eV"), 7.9, False),
            (("µm", "eV"), 23.7, False),
        ):
            with self.subTest(units=units, high=high):
                stack = ImageStack(image, name="Fe").with_linear_axis_ranges(
                    x_range=(0.0, 7.9), y_range=(0.0, high), axis_units=dict(zip("xy", units))
                )
                window = ParticleAnalysisWindow("Fe", stack)
                self.addCleanup(window.close)
                [row] = window.result.measurements
                self.assertAlmostEqual(row["area"], row["area_px"] * 0.01 * high / 7.9)
                cells = [window.table.item(0, PARTICLE_COLUMNS.index(key)).text() for key in shape]
                if known:
                    self.assertAlmostEqual(row["perimeter"], 4.0 * np.pi, delta=0.2)
                    self.assertAlmostEqual(row["circularity"], 1.0, delta=0.03)
                    self.assertAlmostEqual(row["eccentricity"], 0.0)
                else:
                    self.assertEqual(cells, [""] * 3)

    def test_the_table_sorts_by_number(self) -> None:
        # As text, an area of 81 was larger than one of 613.
        y, x = np.mgrid[:80, :160]
        image = np.zeros((80, 160))
        for column, radius in ((20, 14), (60, 5), (90, 9), (120, 3)):
            image[(x - column) ** 2 + (y - 40) ** 2 <= radius**2] = 100.0
        stack = ImageStack(image[np.newaxis], name="sizes").with_linear_axis_ranges(
            x_range=(0.0, 15.9), y_range=(0.0, 15.8)  # oblong pixels: no perimeter
        )
        window = ParticleAnalysisWindow("sizes", stack)
        self.addCleanup(window.close)
        # Discs of pixels are ovals twice as high as wide on the image here:
        # the separation would cut the largest.
        window.chk_watershed.setChecked(False)
        window.update_analysis()
        area, perimeter = PARTICLE_COLUMNS.index("area_px"), PARTICLE_COLUMNS.index("perimeter")

        def column(index):
            return [window.table.item(row, index).text() for row in range(window.table.rowCount())]

        for order in (Qt.SortOrder.DescendingOrder, Qt.SortOrder.AscendingOrder):
            window.table.sortItems(area, order)
            areas = [float(text) for text in column(area)]
            self.assertEqual(areas, sorted(areas, reverse=order == Qt.SortOrder.DescendingOrder))
        self.assertGreater(max(areas), 600)
        self.assertLess(min(areas), 100)
        # A column without values: empty, here and in the file.
        self.assertEqual(column(perimeter), [""] * 4)
        window.table.sortItems(perimeter)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sizes.csv"
            with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                window.export_csv()
            rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
        self.assertEqual([row["perimeter"] for row in rows], [""] * 4)
        self.assertEqual(sorted(float(row["area_px"]) for row in rows), areas)

    def test_the_table_is_read_and_copied_not_typed_over(self) -> None:
        window = ParticleAnalysisWindow("read", ImageStack(_disks(size=128, count=3)[np.newaxis], name="read"))
        self.addCleanup(window.close)
        window.show()
        item = window.table.item(1, PARTICLE_COLUMNS.index("area_px"))
        shown = item.text()
        window.table.setCurrentItem(item)
        window.table.setFocus()
        QTest.keyClicks(window.table.viewport(), "7")
        QTest.mouseDClick(
            window.table.viewport(), Qt.MouseButton.LeftButton, pos=window.table.visualItemRect(item).center()
        )
        self.assertEqual(window.table.state(), QAbstractItemView.State.NoState)  # no cell open
        self.assertEqual(item.text(), shown)
        QApplication.clipboard().setText("")
        QTest.keySequence(window.table, QKeySequence(QKeySequence.StandardKey.Copy))
        self.assertEqual(QApplication.clipboard().text(), shown)

    def test_particles_of_one_size_have_a_histogram(self) -> None:
        # An array of equal islands: their areas (0.36, 0.3600000000000001)
        # differ in the last digits, NumPy made no histogram of them, and the
        # window did not open (2026-12-22).
        image = np.zeros((60, 60))
        for row in (8, 24, 40):
            for column in (8, 24, 40):
                image[row : row + 10, column : column + 10] = 100.0
        window = ParticleAnalysisWindow("islands", ImageStack(image[np.newaxis], name="islands"))
        self.addCleanup(window.close)
        self.assertEqual([row["area_px"] for row in window.result.measurements], [100] * 9)
        for spread in (0, 1, 3):  # last digits
            for index, row in enumerate(window.result.measurements):
                row["equivalent_diameter"] = 0.7 + (index % (spread + 1)) * np.spacing(0.7)
            window._update_histogram()
            bars, = (item for item in window.hist_plot.items if isinstance(item, pg.BarGraphItem))
            self.assertEqual(sorted(bars.opts["height"]), [0, 0, 0, 0, 9])

    def test_a_typed_threshold_stays_on_every_layer(self) -> None:
        image = _disks(size=128, count=5)
        window = ParticleAnalysisWindow("typed", ImageStack(np.stack([image, 3.0 * image]), name="typed"))
        self.addCleanup(window.close)
        window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData("manual"))
        window.spin_manual.setValue(42.0)
        for layer in (1, 0):
            window.spin_layer.setValue(layer)
            self.assertEqual(window.spin_manual.value(), 42.0)
            self.assertEqual(window.result.threshold, 42.0)
        # With another method the field follows the layer: Otsu's, a start.
        window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData("otsu"))
        window.spin_layer.setValue(1)
        self.assertNotEqual(window.spin_manual.value(), 42.0)

    def test_preview_has_square_pixels_when_the_units_match(self) -> None:
        image = _disks(size=128, count=5)[np.newaxis]
        for units, square in ((("um", "um"), True), (("eV", "um"), False)):
            with self.subTest(units=units):
                stack = ImageStack(image, name="aspect").with_linear_axis_ranges(
                    x_range=(0.0, 12.7),
                    y_range=(0.0, 6.35),
                    axis_units={"x": units[0], "y": units[1]},
                )
                window = ParticleAnalysisWindow("aspect", stack)
                self.addCleanup(window.close)
                window.resize(1200, 800)
                window.show()
                self.app.processEvents()

                x_per_pixel, y_per_pixel = window.image_plot.vb.viewPixelSize()
                self.assertEqual(abs(x_per_pixel / y_per_pixel - 1.0) < 0.01, square)


if __name__ == "__main__":
    unittest.main()
