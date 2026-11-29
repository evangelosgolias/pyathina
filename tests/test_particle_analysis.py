from __future__ import annotations

import unittest
import warnings

import numpy as np
from skimage import restoration

from pyAthina.particle_analysis import analyze_particles, rolling_ball_background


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


if __name__ == "__main__":
    unittest.main()
