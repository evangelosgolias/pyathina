from __future__ import annotations

import os
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication
from skimage import restoration

from pyathina.models import ImageStack
from pyathina.particle_analysis import (
    ParticleAnalysisWindow,
    analyze_particles,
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

    def test_opening_and_closing_use_current_scikit_image(self) -> None:
        image = _disks()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            result = analyze_particles(
                image, x_coords=self.axis, y_coords=self.axis,
                opening_radius=1, closing_radius=1,
            )
        self.assertEqual(len(result.measurements), 60)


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
