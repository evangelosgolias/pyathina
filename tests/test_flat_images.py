"""Images of one value up to rounding (one divided by itself, a constant one
smoothed) are treated as constant ones: numpy makes no histogram of them
("Too many bins for data range"), which ended the RGB composite and the
Particle Analysis window as they opened (2026-12-13)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyathina.image_operations import gaussian_histogram_centre, threshold_image_stack
from pyathina.models import ImageStack, is_flat
from pyathina.particle_analysis import ParticleAnalysisWindow, analyze_particles
from pyathina.rgb_composite import otsu_threshold
from pyathina.xmcd import segment_domains


class FlatImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def images(self):
        """Pairs: the values up to rounding, and the constant image."""
        up = np.random.default_rng(0).random((20, 30)) > 0.5
        for value in (1.0, 5.3, -0.02, 1e30, 1e-20):
            flat = np.where(up, value, np.nextafter(value, np.inf))
            self.assertGreater(flat.max(), flat.min())
            yield value, flat, np.full((20, 30), value)

    def test_which_values_are_flat(self) -> None:
        self.assertTrue(is_flat(0.0, 0.0))
        self.assertTrue(is_flat(-3.0, -3.0))
        self.assertTrue(is_flat(1.0, 1.0 + 1e-13))
        self.assertFalse(is_flat(1.0, 1.0 + 1e-9))  # a real, if small, contrast
        self.assertFalse(is_flat(0.0, 1e-300))

    def test_thresholds(self) -> None:
        for value, flat, constant in self.images():
            for polarity in ("bright", "dark"):
                with self.subTest(value=value, polarity=polarity):
                    masks = [
                        threshold_image_stack(
                            ImageStack(image[None], name="s"), method="otsu", polarity=polarity, output="binary"
                        ).data
                        for image in (flat, constant)
                    ]
                    np.testing.assert_array_equal(*masks)
            with self.subTest(value=value):
                self.assertTrue((flat >= otsu_threshold(flat)).all())
                centre, fitted = gaussian_histogram_centre(flat)
                self.assertFalse(fitted)
                self.assertAlmostEqual(centre / value, 1.0, places=12)

    def test_domains(self) -> None:
        for value, flat, constant in self.images():
            for mode in ("bright", "dark", "signed", "connected"):
                with self.subTest(value=value, mode=mode):
                    labels = [
                        segment_domains(
                            ImageStack(image[None], name="s"), method="otsu", mode=mode, smoothing_sigma=1.0, min_size=1
                        )
                        for image in (flat, constant)
                    ]
                    labels = [np.asarray((x[0] if isinstance(x, tuple) else x).data) for x in labels]
                    np.testing.assert_array_equal(*labels)

    def test_particles(self) -> None:
        axes = {"x_coords": np.arange(30.0), "y_coords": np.arange(20.0)}
        for value, flat, constant in self.images():
            for method in ("otsu", "yen", "triangle", "li"):
                for polarity in ("bright", "dark"):
                    with self.subTest(value=value, method=method, polarity=polarity):
                        for image in (flat, constant):
                            result = analyze_particles(
                                image, threshold_method=method, polarity=polarity, gaussian_sigma=1.5, min_area=1, **axes
                            )
                            self.assertEqual(result.measurements, [])
        window = ParticleAnalysisWindow("flat", ImageStack(flat[None], name="flat"))
        self.addCleanup(window.close)
        self.assertEqual(window.table.rowCount(), 0)


if __name__ == "__main__":
    unittest.main()
