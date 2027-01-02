"""Eleventh hunt, FG: measuring structures on images, from the file to the
figure: particles of known size, distances, areas, periods."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.image_operations import (
    bin_stack,
    resample_stack,
    rotate_stack,
)
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ResamplingDialog
from pyathina.particle_analysis import analyze_particles
from pyathina.xmcd import segment_domains
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class ParticlesBesideEmptyPixels(unittest.TestCase):
    """Twelve discs of 81 or more pixels under light that rises to the right,
    with the edges a drift correction leaves empty, or with dead pixels."""

    def setUp(self) -> None:
        rows, columns = np.mgrid[:90, :160]
        self.discs = np.zeros(rows.shape, dtype=bool)
        for row in (16, 44, 70):
            for column in (18, 54, 90, 126):
                self.discs |= (rows - row) ** 2 + (columns - column) ** 2 <= 26
        self.image = 100.0 + 2.0 * columns + 60.0 * self.discs

    def _found(self, image: np.ndarray, sigma: float) -> np.ndarray:
        result = analyze_particles(
            image, x_coords=np.arange(160.0), y_coords=np.arange(90.0),
            background_radius=15, gaussian_sigma=sigma, watershed_enabled=False,
        )
        return result.labels

    def test_an_empty_edge_makes_no_particles(self) -> None:
        whole = self._found(self.image, 1.0)
        self.assertEqual(whole.max(), 12)
        self.image[:, -12:] = np.nan
        self.image[-9:, :] = np.nan
        for sigma in (0.0, 1.0):
            self.assertEqual(self._found(self.image, sigma).max(), 12)
        np.testing.assert_array_equal(self._found(self.image, 1.0)[:78, :144], whole[:78, :144])

    def test_dead_pixels_do_not_spoil_their_surroundings(self) -> None:
        dead = [(30, 140), (57, 36), (30, 108), (44, 90)]  # the last in a disc
        for row, column in dead:
            self.image[row, column] = np.nan
        found = self._found(self.image, 0.0)
        np.testing.assert_array_equal(found > 0, self.discs)


class RoundParticlesOnOblongPixels(unittest.TestCase):
    def _count(self, *centres, **settings) -> int:
        """Discs of 1 µm radius on pixels of 0.2 x 0.05 µm."""
        x, y = 0.2 * np.arange(60), 0.05 * np.arange(160)
        image = np.zeros((160, 60))
        for cx, cy in centres:
            image[(x - cx) ** 2 + (y[:, None] - cy) ** 2 <= 1.0] = 1.0
        found = analyze_particles(image, x_coords=x, y_coords=y, gaussian_sigma=0.0, **settings)
        return len(found.measurements)

    def test_a_disc_is_one_particle(self) -> None:
        self.assertEqual(self._count((3.1, 2.03), (8.47, 5.52)), 2)

    def test_two_that_touch_are_cut(self) -> None:
        self.assertEqual(self._count((3.1, 3.03), (4.8, 3.03), (8.4, 2.1), (8.4, 3.8)), 4)

    def test_axes_of_two_units_count_in_pixels(self) -> None:
        # deg against eV: 0.2 of one is not longer than 0.05 of the other. The
        # labels are those of the same pixels without axes.
        x, y = 0.2 * np.arange(60), 0.05 * np.arange(160)
        image = ((x - 8.4) ** 2 + (y[:, None] - 2.1) ** 2 <= 1.0) | ((x - 8.4) ** 2 + (y[:, None] - 3.8) ** 2 <= 1.0)

        def labels(x, y, **settings) -> np.ndarray:
            return analyze_particles(image.astype(float), x_coords=x, y_coords=y, gaussian_sigma=0.0, **settings).labels

        pixels = labels(np.arange(60.0), np.arange(160.0))
        np.testing.assert_array_equal(labels(x, y, one_unit=False), pixels)
        self.assertFalse(np.array_equal(labels(x, y), pixels))


class MapsOfNumbersTurned(MainWindowTestCase):
    """0 neutral, 1 a negative domain, 2 a positive one: between neutral and
    positive no negative domain appears."""

    def _domains(self) -> ImageStack:
        image = np.zeros((40, 50))
        image[10:30, 8:28] = 1.0  # 400 pixels
        image[12:20, 35:45] = -1.0  # 80
        return segment_domains(ImageStack(image[np.newaxis], name="xmcd"), method="manual", manual_threshold=0.5)

    def _numbers(self, stack: ImageStack) -> dict[int, int]:
        values = stack.data[np.isfinite(stack.data)]
        numbers, counts = np.unique(values, return_counts=True)
        self.assertLessEqual(set(numbers), {0, 1, 2})
        return dict(zip(numbers.astype(int).tolist(), counts.tolist()))

    def test_turned_and_resampled(self) -> None:
        domains = self._domains()
        self.assertEqual(self._numbers(domains), {0: 1520, 1: 80, 2: 400})
        turned = self._numbers(rotate_stack(domains, 30.0))
        self.assertAlmostEqual(turned[2], 400, delta=12)
        self.assertAlmostEqual(turned[1], 80, delta=6)
        finer = self._numbers(resample_stack(domains, (1, 79, 99), method="linear", source_name="xmcd"))
        self.assertAlmostEqual(finer[2] / 4, 400, delta=12)
        self.assertAlmostEqual(finer[1] / 4, 80, delta=6)

    def test_a_map_that_holds_amounts_is_interpolated(self) -> None:
        # Averaged over blocks, the numbers are no numbers of domains any more.
        averaged = bin_stack(self._domains(), (1, 3, 3), source_name="xmcd")
        turned = rotate_stack(averaged, 30.0).data
        self.assertGreater(np.unique(turned[np.isfinite(turned)]).size, 30)

    def test_the_window_says_so(self) -> None:
        dialog = ResamplingDialog(self._domains())
        self.addCleanup(dispose, dialog)
        self.assertEqual((dialog.interpolation_method(), dialog.cmb_method.isEnabled()), ("nearest", False))
        item_id = self.window.add_stack_to_experiment(self._domains())
        self.window.display_experiment_item(item_id)
        self.window._save_rotated_copy(item_id, 30.0, False)
        self.assertIn("a map of numbers: nearest pixels", self.window.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main()
