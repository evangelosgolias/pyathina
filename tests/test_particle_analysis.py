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

from pyathina.models import ImageStack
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
