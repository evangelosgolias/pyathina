"""Eleventh hunt, EK: the tools for images and tables (particles, PCA, FFT
filter, RGB composite, Slice viewer, band maps, Edit data, the Data menu's
dialogs), with values worked out by hand."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from pyathina.data_editor import _position_text
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LOADED_DATA_METADATA_KEY,
    angle_period,
    bin_stack,
    fov_rotation_from_metadata,
    layer_labels,
    remove_stack_layers,
)
from pyathina.k_conversion import KSettings, convert
from pyathina.models import ImageStack
from pyathina.particle_analysis import ParticleAnalysisWindow, analyze_particles, label_stack
from pyathina.pca_background import PCABackgroundWindow
from pyathina.spectral_pca_window import SpectralPCAWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def particles(image: np.ndarray, **settings) -> list[float]:
    """The areas in pixels that Particle analysis finds, without smoothing."""
    rows, columns = image.shape
    settings = {"gaussian_sigma": 0.0, "threshold_method": "manual", "manual_threshold": 0.5, **settings}
    result = analyze_particles(
        image, x_coords=np.arange(columns, dtype=float), y_coords=np.arange(rows, dtype=float), **settings
    )
    return sorted(row["area_px"] for row in result.measurements)


class ParticlesNearEachOtherTests(unittest.TestCase):
    """"Separate touching particles" cuts particles, and loses none."""

    def test_a_particle_beside_a_larger_one_is_kept(self) -> None:
        image = np.zeros((20, 40))
        image[5:14, 5:14] = 1.0  # 81 px
        image[7:12, 17:22] = 1.0  # 25 px, three empty columns to its left
        for distance in (5, 10, 12, 30):
            with self.subTest(peak_distance=distance):
                self.assertEqual(particles(image, peak_distance=distance), [25.0, 81.0])

    def test_two_small_islands_with_the_default_settings(self) -> None:
        image = np.zeros((14, 12))
        image[2:7, 3:8] = 1.0  # 5 x 5 px
        image[8:11, 3:7] = 1.0  # 3 x 4 px, one empty row below them
        self.assertEqual(particles(image), [12.0, 25.0])

    def test_pixels_that_touch_at_a_corner_stay_with_their_particle(self) -> None:
        image = np.zeros((20, 20))
        image[5:12, 5:12] = 1.0  # 49 px
        image[12, 12] = image[4, 4] = 1.0  # one more at each of two corners
        self.assertEqual(particles(image), [51.0])
        self.assertEqual(particles(image, watershed_enabled=False), [51.0])

    def test_two_touching_disks_are_still_cut(self) -> None:
        y, x = np.mgrid[:40, :60]
        image = (((y - 20) ** 2 + (x - 20) ** 2 <= 100) | ((y - 20) ** 2 + (x - 37) ** 2 <= 100)).astype(float)
        self.assertEqual(len(particles(image, watershed_enabled=False)), 1)
        self.assertEqual(len(particles(image)), 2)


class DarkParticlesOnASlopeTests(unittest.TestCase):
    """Squares of 7 x 7 px, 20 deep, in a background that rises by 1 a pixel:
    the ball takes the slope away, as it does under bright ones."""

    def image(self, height: float) -> np.ndarray:
        image = np.tile(50.0 + np.arange(120.0), (60, 1))
        for row, column in ((10, 15), (30, 50), (12, 85), (40, 95)):
            image[row:row + 7, column:column + 7] += height
        return image

    def test_dark_ones_are_found_as_bright_ones_are(self) -> None:
        settings = {"threshold_method": "otsu", "background_radius": 10, "watershed_enabled": False}
        self.assertEqual(particles(self.image(20.0), **settings), [49.0] * 4)
        self.assertEqual(particles(self.image(-20.0), polarity="dark", **settings), [49.0] * 4)
        # Without the ball the slope hides them.
        settings["background_radius"] = 0
        self.assertNotEqual(particles(self.image(-20.0), polarity="dark", **settings), [49.0] * 4)

    def test_manual_starts_from_the_level_used(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        for height, polarity in ((20.0, 0), (-20.0, 1)):
            with self.subTest(height=height):
                window = ParticleAnalysisWindow("id", ImageStack(self.image(height)[None], name="slope"))
                self.addCleanup(dispose, window)
                window.cmb_polarity.setCurrentIndex(polarity)
                window.spin_sigma.setValue(0.0)
                window.spin_background.setValue(10)
                window.update_analysis()
                window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData("manual"))
                # Between the background, 0 now, and the particles, 20 at most;
                # the image itself has values from 30 to 188.
                share = window.spin_manual.value() / height
                self.assertTrue(0.0 < share < 1.0, share)
                window.update_analysis()
                self.assertEqual([row["area_px"] for row in window.result.measurements], [49.0] * 4)
                # And without the ball again from the image's own level.
                window.spin_background.setValue(0)
                window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData("otsu"))
                window.update_analysis()
                self.assertGreater(window.spin_manual.value(), 50.0)


class ParticlesOnAnUnevenAxisTests(unittest.TestCase):
    """x in steps of 0.1 for 20 pixels, then of 2; y in steps of 1. The
    particle lies on the pixels 15 to 24 of x and 5 to 9 of y."""

    def test_place_and_shape(self) -> None:
        x = np.concatenate([0.1 * np.arange(20), 1.9 + 2.0 * np.arange(1, 11)])
        image = np.zeros((20, 30))
        image[5:10, 15:25] = 1.0
        settings = {"y_coords": np.arange(20.0), "gaussian_sigma": 0.0, "watershed_enabled": False}
        [particle] = analyze_particles(image, x_coords=x, **settings).measurements
        # From the edge 1.45 to the edge 12.9 (between 11.9 and 13.9).
        self.assertAlmostEqual(particle["area"], 5 * (12.9 - 1.45))
        self.assertAlmostEqual(particle["centroid_x"], (12.9 + 1.45) / 2)
        self.assertAlmostEqual(particle["centroid_y"], 7.0)
        # A rectangle 11.45 x 5 has 1 - (5/11.45)² = 0.81 = 0.9²; its pixels
        # as points give nearly that.
        self.assertAlmostEqual(particle["eccentricity"], 0.9, delta=0.02)
        self.assertTrue(np.isnan(particle["perimeter"]))
        # The other way round, and on even axes as before.
        [turned] = analyze_particles(image.T, **{**settings, "x_coords": np.arange(20.0), "y_coords": x}).measurements
        self.assertAlmostEqual(turned["centroid_y"], particle["centroid_x"])
        self.assertAlmostEqual(turned["eccentricity"], particle["eccentricity"])
        [even] = analyze_particles(image, x_coords=np.arange(30.0), **settings).measurements
        self.assertEqual((even["centroid_x"], even["centroid_y"]), (19.5, 7.0))


class PicturesOnAnUnevenAxisTests(unittest.TestCase):
    """x at 0, 1, 2 and 6, so the pixels reach from -0.5 over 0.5, 1.5 and 4
    to 8. Only the one at x = 1 is bright: from 1/8.5 to 2/8.5 of the width."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def assert_in_place(self, bright: list[bool]) -> None:
        places = np.flatnonzero(bright)
        self.assertGreater(places.size, 0)
        self.assertAlmostEqual(places[0] / len(bright), 1 / 8.5, delta=1 / len(bright))
        self.assertAlmostEqual((places[-1] + 1) / len(bright), 2 / 8.5, delta=1 / len(bright))
        self.assertTrue(all(bright[places[0]:places[-1] + 1]))

    def test_each_pixel_is_drawn_at_its_x(self) -> None:
        image = np.zeros((1, 5, 4))
        image[0, 1:4, 1] = 100.0
        stack = angle_map(image, x=([0.0, 1.0, 2.0, 6.0], "eV"), y=(np.arange(5), "µm"))
        for made in (ParticleAnalysisWindow, FFTFilterWindow, PCABackgroundWindow):
            with self.subTest(window=made.__name__):
                window = made("id", stack)
                self.addCleanup(dispose, window)
                item = window.source_item if made is PCABackgroundWindow else window.image_item
                item.render()
                picture = item.qimage
                self.assert_in_place([picture.pixelColor(c, 2).red() > 128 for c in range(picture.width())])

    def test_the_diameters_name_their_unit(self) -> None:
        for units, label in (
            (("µm", "um"), "Equivalent diameter (µm)"), (("eV", "µm"), "Equivalent diameter (√(eV·µm))"),
            (("px", ""), "Equivalent diameter (px)"), (("nm", "µm"), "Equivalent diameter (√(nm·µm))"),
        ):
            with self.subTest(units=units):
                stack = angle_map(np.zeros((1, 5, 4)), x=(np.arange(4), units[0]), y=(np.arange(5), units[1]))
                window = ParticleAnalysisWindow("id", stack)
                self.addCleanup(dispose, window)
                self.assertEqual(window.hist_plot.getAxis("bottom").labelText, label)

    def test_frequencies_of_an_uneven_axis_say_so(self) -> None:
        stack = angle_map(np.zeros((1, 5, 4)), x=([0.0, 1.0, 2.0, 6.0], "eV"), y=(0.5 * np.arange(5), "µm"))
        window = FFTFilterWindow("id", stack)
        self.addCleanup(dispose, window)
        self.assertEqual(window.fft_plot.getAxis("top").labelText, "kx (1/eV, by the mean step)")
        self.assertEqual(window.fft_plot.getAxis("left").labelText, "ky (1/µm)")

    def test_the_particle_lies_on_its_pixels(self) -> None:
        image = np.zeros((1, 5, 4))
        image[0, 1:4, 1] = 100.0
        window = ParticleAnalysisWindow(
            "id", angle_map(image, x=([0.0, 1.0, 2.0, 6.0], "eV"), y=(np.arange(5), "µm"))
        )
        self.addCleanup(dispose, window)
        window.spin_sigma.setValue(0.0)
        window.spin_min_area.setValue(1)
        window.update_analysis()
        self.assertEqual([row["area_px"] for row in window.result.measurements], [3.0])
        self.assert_in_place((window.overlay_item.image[2, :, 1] == 190).tolist())
        window.table.selectRow(0)
        self.assert_in_place((window.highlight_item.image[2, :, 3] > 0).tolist())


class I0SpectrumOfTheSameEnergiesTests(unittest.TestCase):
    """Spectral PCA, Load I₀ spectrum…: a text file with two decimals for a
    stack whose energies were kept in single precision (735.29998779…)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def load(self, energies, counts):
        z = np.array([700.1, 710.2, 720.4, 735.3], dtype=np.float32).astype(float)
        window = SpectralPCAWindow("id", angle_map(np.ones((4, 3, 3)), z=(z, "eV")))
        self.addCleanup(dispose, window)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "i0.txt"
            path.write_text("".join(f"{e:.2f} {c}\n" for e, c in zip(energies, counts)), encoding="utf-8")
            with mock.patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                window._load_i0()
        return window

    def test_rounded_ends_are_the_same_energies(self) -> None:
        window = self.load([700.1, 710.2, 720.4, 735.3], [100, 200, 300, 400])
        self.assertIsNotNone(window.i0, window.status.text())
        np.testing.assert_allclose(window.i0, [100, 200, 300, 400], rtol=1e-4)

    def test_a_spectrum_that_ends_before_is_still_refused(self) -> None:
        window = self.load([700.1, 710.2, 720.4, 735.0], [100, 200, 300, 400])
        self.assertIsNone(window.i0)
        self.assertIn("must cover", window.status.text())


class ParticleMapTests(unittest.TestCase):
    def test_the_record_has_the_block_size_used(self) -> None:
        image = np.zeros((25, 60))
        image[8:15, 20:30] = 1.0
        axes = {"x_coords": np.arange(60.0), "y_coords": np.arange(25.0), "threshold_method": "local"}
        for typed, used in ((31, 25), (9, 9)):  # no more than the 25 rows
            result = analyze_particles(image, local_block_size=typed, **axes)
            self.assertEqual(result.parameters["local_block_size"], used)

    def test_the_map_of_a_layer_says_which_image_it_is_of(self) -> None:
        stack = ImageStack(np.zeros((3, 4, 5)), name="scan")
        stack.data_array.attrs.update({
            LOADED_DATA_METADATA_KEY: [[n, f"/data/{name}.dat"] for n, name in enumerate(("a", "b", "c"))],
            "elmitec_image_metadata": [{"FoVRot": rotation} for rotation in (10.0, 20.0, 30.0)],
            "units": "deg",
        })
        labels = np.zeros((4, 5), dtype=int)
        labels[1:3, 1:3] = 1
        result = label_stack(stack, 2, labels)
        np.testing.assert_array_equal(result.data, labels[None])
        self.assertEqual(layer_labels(result, source_name="map"), ["/data/c.dat"])
        self.assertEqual(fov_rotation_from_metadata(result), 30.0)
        # Numbers of particles, not angles that a mean takes round the circle.
        self.assertIsNone(angle_period(result))
        self.assertEqual(stack.data_array.attrs["units"], "deg")


class EditDataOfAnotherSizeTests(MainWindowTestCase):
    """The dataset is binned or loses layers while its table is open."""

    def setUp(self) -> None:
        super().setUp()
        stack = ImageStack(np.arange(48.0).reshape(3, 4, 4), name="scan")
        self.item_id = self.window.experiment.add_stack(stack, name="scan").item_id
        self.window._refresh_browser()
        self.window.display_experiment_item(self.item_id)
        self.window.show_data_editor(self.item_id)
        self.editor = self.window._data_editors[self.item_id]

    def replace(self, change) -> None:
        item = self.window.experiment.get(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        self.window._replace_active_processed_stack(item, display, change(item.stack))

    def shown(self) -> list[list[str]]:
        model = self.editor.model
        return [
            [model.data(model.index(row, column)) for column in range(model.columnCount())]
            for row in range(model.rowCount())
        ]

    def test_the_table_shows_the_binned_image(self) -> None:
        self.replace(lambda stack: bin_stack(stack, (1, 2, 2), source_name="scan"))
        # The means of 0 1 4 5, 2 3 6 7, 8 9 12 13 and 10 11 14 15.
        self.assertEqual(self.shown(), [["2.5", "4.5"], ["10.5", "12.5"]])
        self.assertEqual(
            self.editor.model.headerData(1, Qt.Orientation.Horizontal), "1 (2.5)"
        )
        # And what is typed now goes into it.
        self.editor.model.setData(self.editor.model.index(0, 1), "7")
        self.assertTrue(self.editor.apply())
        np.testing.assert_array_equal(
            self.window.experiment.get(self.item_id).stack.data[0], [[2.5, 7.0], [10.5, 12.5]]
        )

    def test_the_layer_box_ends_at_the_last_layer_left(self) -> None:
        self.editor.set_layer(2)
        self.replace(lambda stack: remove_stack_layers(stack, [0], source_name="scan"))
        self.assertEqual((self.editor.layer, self.editor.spin_layer.maximum()), (1, 1))
        self.assertEqual(self.shown()[0], ["32", "33", "34", "35"])
        self.replace(lambda stack: remove_stack_layers(stack, [1], source_name="scan"))
        self.assertTrue(self.editor.spin_layer.isHidden())
        self.assertEqual(self.shown()[0], ["16", "17", "18", "19"])

    def test_typed_values_wait_in_the_old_table(self) -> None:
        self.editor.model.setData(self.editor.model.index(0, 0), "99")
        self.replace(lambda stack: bin_stack(stack, (1, 2, 2), source_name="scan"))
        self.assertEqual(self.shown()[0], ["99", "1", "2", "3"])
        with (
            mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
            mock.patch.object(QMessageBox, "warning") as warning,
        ):
            self.assertFalse(self.editor.apply())
        self.assertIn("3×2×2", warning.call_args.args[2])
        self.editor.revert()
        self.assertEqual(self.shown(), [["2.5", "4.5"], ["10.5", "12.5"]])


class RowTitlesTests(unittest.TestCase):
    def test_the_titles_tell_neighbours_apart(self) -> None:
        for coords, texts in (
            (778.0 + 0.05 * np.arange(4), ["778", "778.05", "778.1", "778.15"]),
            (12340.0 + 5.0 * np.arange(3), ["12340", "12345", "12350"]),
            # As short as they were where four digits do.
            (0.012345 * np.arange(3), ["0", "0.01235", "0.02469"]),
            (np.array([2.5]), ["2.5"]),
            (np.array([700.0, 700.0, np.nan]), ["700", "700", "nan"]),
        ):
            with self.subTest(coords=coords.tolist()):
                self.assertEqual([_position_text(coords, index) for index in range(coords.size)], texts)


class SavedCompositeTests(MainWindowTestCase):
    """RGB composite… on a saved composite or class map, one of whose maps
    was divided by 1000 in place since."""

    CLEAR_SETTINGS = ("rgb_composite",)

    def setUp(self) -> None:
        super().setUp()
        fe, co = np.zeros((6, 8)), np.zeros((6, 8))
        fe[1:4, 1:5] = 100.0  # 12 px
        co[2:5, 3:7] = 50.0  # 12 px, 4 of them in both
        self.ids = [
            self.window.experiment.add_stack(ImageStack(data[None], name=name), name=name).item_id
            for data, name in ((fe, "Fe"), (co, "Co"))
        ]
        self.window._refresh_browser()
        self.window.show_rgb_composite(self.ids)
        self.composite = self.window.rgb_composite_window
        for index, value in enumerate((50.0, 25.0)):
            self.composite.set_threshold(index, value)

    def divide_fe(self) -> None:
        item = self.window.experiment.get(self.ids[0])
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        data = item.stack.data_array.copy(data=item.stack.data / 1000.0)
        self.window._replace_active_processed_stack(item, display, ImageStack.from_xarray(data, name="Fe"))

    def test_the_composite_shows_the_map_as_it_was(self) -> None:
        self.composite.set_mode("rgb")
        self.composite.refresh()
        made = self.composite.composite_rgb().copy()
        self.assertEqual(int(np.count_nonzero(made[..., 0])), 12)
        saved = self.composite.save_composite()
        # With its maps as they were it goes on showing those.
        self.assertTrue(self.composite.load_composite(saved))
        self.assertEqual(self.composite.channel_ids()[:2], self.ids)
        self.divide_fe()
        self.assertTrue(self.composite.load_composite(saved))
        np.testing.assert_array_equal(self.composite.composite_rgb(), made)
        self.assertEqual(self.composite.channel_ids()[:2], [saved.item_id, self.ids[1]])
        self.assertEqual(self.composite.channel_names()[:2], ["Fe", "Co"])

    def test_the_class_map_says_which_map_changed(self) -> None:
        self.composite.set_mode("classes")
        self.composite.refresh()
        saved = self.composite.save_class_map()
        self.assertTrue(self.composite.load_composite(saved))
        self.assertEqual(self.composite.lbl_error.text(), "")
        np.testing.assert_array_equal(self.composite.class_codes(), saved.stack.data[0])
        self.divide_fe()
        self.assertTrue(self.composite.load_composite(saved))
        self.assertIn("Changed since the class map was saved: root/Fe", self.composite.lbl_error.text())

    def test_the_class_map_says_that_pixels_have_a_value_now(self) -> None:
        item = self.window.experiment.get(self.ids[0])
        measured = item.stack.data.copy()
        holes = measured.copy()
        holes[:, 1:4, 1:5] = np.nan
        self.composite.set_mode("classes")
        for before, after, says in ((holes, holes, False), (holes, measured, True), (holes, np.nan_to_num(holes), True)):
            item.stack.data[...] = before
            self.composite.refresh()
            saved = self.composite.save_class_map()
            self.assertEqual(np.count_nonzero(np.isnan(saved.stack.data)), 12)
            item.stack.data[...] = after
            self.assertTrue(self.composite.load_composite(saved))
            self.assertEqual("have one now" in self.composite.lbl_error.text(), says)


class OpenCompositeTests(MainWindowTestCase):
    """The RGB composite window while its maps change in place."""

    CLEAR_SETTINGS = ("rgb_composite",)

    def add(self, data: np.ndarray, name: str) -> str:
        item = self.window.experiment.add_stack(ImageStack(data, name=name), name=name)
        self.window._refresh_browser()
        return item.item_id

    def replace(self, item_id: str, change) -> None:
        item = self.window.experiment.get(item_id)
        self.window.display_experiment_item(item_id)
        self.window._replace_active_processed_stack(
            item, self.window.stack_display_windows[item_id], change(item.stack)
        )

    def test_the_layer_box_follows_the_stack(self) -> None:
        scan = self.add(np.arange(6.0)[:, None, None] * np.ones((6, 4, 4)), "scan")
        self.window.show_rgb_composite([scan])
        composite = self.window.rgb_composite_window
        composite.rows[0].layer.setValue(5)
        self.replace(scan, lambda stack: remove_stack_layers(stack, [3, 4, 5], source_name="scan"))
        composite.refresh()
        box = composite.rows[0].layer
        self.assertEqual((box.value(), box.maximum()), (2, 2))
        self.assertIn("(layer 2)", composite.lbl_status.text())
        self.replace(scan, lambda stack: remove_stack_layers(stack, [1, 2], source_name="scan"))
        composite.refresh()
        self.assertTrue(box.isHidden())

    def test_a_map_on_an_uneven_axis_is_drawn_at_its_places(self) -> None:
        # Pixels from -0.5 over 0.5, 1.5 and 4 to 8; the second is bright.
        image = np.zeros((1, 5, 4))
        image[0, :, 1] = 100.0
        stack = angle_map(image, x=([0.0, 1.0, 2.0, 6.0], "eV"), y=(np.arange(5), "µm"))
        item = self.window.experiment.add_stack(stack, name="map")
        self.window._refresh_browser()
        self.window.show_rgb_composite([item.item_id])
        composite = self.window.rgb_composite_window
        drawn = composite.image_item.image[2, :, 0] > 128
        places = np.flatnonzero(drawn)
        self.assertAlmostEqual(places[0] / drawn.size, 1 / 8.5, delta=1 / drawn.size)
        self.assertAlmostEqual((places[-1] + 1) / drawn.size, 2 / 8.5, delta=1 / drawn.size)
        self.assertEqual(composite.composite_rgb().shape, (5, 4, 3))

    def test_otsu_finds_the_level_of_a_map_that_became_small(self) -> None:
        image = np.zeros((1, 10, 10))
        image[0, 2:5, 2:6] = 100.0  # 12 px
        current = self.add(image, "current")
        self.window.show_rgb_composite([current])
        composite = self.window.rgb_composite_window
        composite.set_mode("classes")
        composite.rows[0].method.setCurrentIndex(composite.rows[0].method.findData("otsu"))
        composite.refresh()
        self.assertEqual(int(np.count_nonzero(composite.class_codes() == 1)), 12)
        # pA to A: to the box's 9 decimals the level was 0, and all were present.
        self.replace(
            current,
            lambda stack: ImageStack.from_xarray(stack.data_array.copy(data=stack.data * 1e-12), name="current"),
        )
        composite.refresh()
        self.assertEqual(int(np.count_nonzero(composite.class_codes() == 1)), 12)


class SliceViewerOverALoopTests(MainWindowTestCase):
    """Layers over a field run up and down: 0, 1, 2, 1, 0 T. Layer k holds
    100 k + 10 y + x."""

    CLEAR_SETTINGS = ("slice_viewer",)
    FIELD = [0.0, 1.0, 2.0, 1.0, 0.0]

    def setUp(self) -> None:
        super().setUp()
        self.viewer = self.view(self.FIELD, {"units": "T", "long_name": "field"})

    def view(self, z, z_attrs, name: str = "loop"):
        layer, y, x = np.indices((len(z), 3, 4))
        data = xr.DataArray(
            100.0 * layer + 10.0 * y + x,
            dims=("z", "y", "x"),
            coords={"z": ("z", np.asarray(z, dtype=float), z_attrs)},
        )
        self.item = self.window.experiment.add_stack(ImageStack.from_xarray(data, name=name), name=name)
        self.window._refresh_browser()
        self.window.open_slice_viewer([self.item.item_id])
        return self.window.slice_viewer_windows[self.item.item_id]

    def test_every_layer_stands_at_its_number_in_the_views(self) -> None:
        view = self.viewer.views["y"]
        # All five layers; the views went from -0.5 to 0.5 T, layer 2 at 0 T.
        rect = view._image_rect
        self.assertEqual((rect.top(), rect.bottom()), (-0.5, 4.5))
        self.assertEqual(view.plot.getAxis("left").labelText, "layer (index)")
        self.viewer._view_clicked(view, QPointF(1.0, 3.2))
        self.assertEqual((self.viewer.indices["z"], self.viewer.indices["x"]), (3, 1))
        self.assertEqual(view.lines["z"].value(), 3.0)
        # The boxes and the line below still say the field.
        self.assertEqual(self.viewer.views["z"].edit.text(), "1 T")
        self.assertIn("field 1 T", self.viewer.readout.text())

    def test_a_typed_field_takes_the_nearer_of_two_layers(self) -> None:
        for start, field, layer in ((2, "1", 1), (4, "1", 3), (3, "0", 4), (1, "0", 0), (0, "2 T", 2)):
            with self.subTest(start=start, field=field):
                self.viewer.set_index("z", start)
                edit = self.viewer.views["z"].edit
                edit.setText(field)
                edit.setModified(True)
                self.viewer.views["z"]._value_entered()
                self.assertEqual(self.viewer.indices["z"], layer)

    def test_curves_and_saved_profiles_keep_the_field(self) -> None:
        self.viewer.btn_profiles.setChecked(True)
        self.viewer.set_index("x", 2)
        self.viewer.set_index("y", 1)
        curve = self.viewer.panel.crossing["z"].curve
        np.testing.assert_array_equal(curve.xData, self.FIELD)
        np.testing.assert_array_equal(curve.yData, 100.0 * np.arange(5) + 12.0)
        saved = self.viewer.profile_data("cross:z")
        np.testing.assert_array_equal(saved["positions"], self.FIELD)
        self.assertEqual(saved["attrs"], {"units": "T", "long_name": "field"})
        # The plane under a line is an image: its rows are the layers.
        self.viewer.draw_line("z", (0.0, 1.0), (3.0, 1.0))
        plane = self.viewer.profile_data("plane")
        np.testing.assert_array_equal(plane["cut_coords"], np.arange(5.0))
        np.testing.assert_allclose(plane["values"], 100.0 * np.arange(5)[:, None] + 10.0 + np.arange(4))
        self.assertEqual(plane["parameters"]["layer_values"], self.FIELD)
        self.assertEqual(plane["parameters"]["layer_values_label"], "field (T)")

    def test_a_saved_slice_has_the_layers_as_rows(self) -> None:
        self.viewer.set_index("y", 1)
        self.viewer.save_slices(["y"])
        [saved] = [item for item in self.window.experiment.items() if item.name == "loop_y1"]
        np.testing.assert_array_equal(saved.stack.y_coords, np.arange(5.0))
        self.assertEqual(saved.stack.axis_label("y"), "layer (index)")
        np.testing.assert_array_equal(saved.stack.data[0], 100.0 * np.arange(5)[:, None] + 10.0 + np.arange(4))
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["layer_values"], record["layer_values_label"]), (self.FIELD, "field (T)"))
        # A saved layer keeps its field.
        self.viewer.set_index("z", 3)
        self.viewer.save_slices(["z"])
        [layer] = [item for item in self.window.experiment.items() if item.name == "loop_z3"]
        self.assertEqual(layer.stack.z_coords.tolist(), [1.0])
        self.assertEqual(layer.stack.axis_label("z"), "field (T)")

    def test_layers_at_one_energy_are_seen(self) -> None:
        viewer = self.view([778.0] * 3, {"units": "eV"}, name="fixed")
        self.assertEqual(viewer.views["x"]._image_rect.height(), 3.0)  # was 0
        self.assertEqual(viewer.views["z"].edit.text(), "778 eV")

    def test_a_z_that_runs_one_way_is_drawn_as_it_is(self) -> None:
        for z in ([700.0, 705.0, 710.0], [3.0, 2.0, 2.0, 0.0]):  # one of them twice
            viewer = self.view(z, {"units": "eV"}, name=f"scan{len(z)}")
            self.assertIs(viewer.stack, self.item.stack)
            self.assertEqual(viewer.views["y"].plot.getAxis("left").labelText, "layer (eV)")


def angle_map(values: np.ndarray, **axes) -> ImageStack:
    """``values`` over z, y, x with the axes (coordinates, unit) given."""
    coords = {axis: (axis, np.asarray(at, dtype=float), {"units": unit}) for axis, (at, unit) in axes.items()}
    return ImageStack.from_xarray(xr.DataArray(values, dims=("z", "y", "x"), coords=coords), name="map")


class AnglesToKBesideAGapTests(unittest.TestCase):
    """k = 0 is measured: it comes from 0° itself, whatever its neighbours are."""

    def test_one_angle(self) -> None:
        values = np.tile(np.arange(1.0, 10.0), (3, 1))  # -4 to 4°: 5 at 0°
        for gap in (3, 5):
            with self.subTest(gap=gap - 4):
                holed = values.copy()
                holed[:, gap] = np.nan
                stack = angle_map(holed[None], x=(np.arange(-4, 5), "deg"), y=([20.0, 20.2, 20.4], "eV"))
                result = convert(stack, KSettings(energy_axis="y", angle_axis="x"))
                self.assertEqual(result.x_coords[4], 0.0)
                np.testing.assert_allclose(result.data[0, :, 4], 5.0)
                # Beside the gap there is still nothing made up.
                self.assertTrue(np.isnan(result.data[0, :, gap]).all())

    def test_two_angles(self) -> None:
        for geometry in ("tilt", "deflector"):
            for gap in ((3, 5), (3, 3), (4, 4), (2, 4)):  # β, α: beside 0° / 0°
                with self.subTest(geometry=geometry, gap=gap):
                    values = np.full((7, 9, 2), 2.0)
                    values[gap] = np.nan
                    stack = angle_map(
                        values, x=([20.0, 20.4], "eV"), y=(np.arange(-4, 5), "deg"), z=(np.arange(-3, 4), "deg")
                    )
                    result = convert(
                        stack,
                        KSettings(energy_axis="x", angle_axis="y", second="angle", second_axis="z", geometry=geometry),
                    )
                    np.testing.assert_allclose(result.data[3, 4], 2.0)
                    self.assertTrue(np.isnan(result.data[gap]).all())


class EndsOfTheKAxisTests(unittest.TestCase):
    """The k axis runs from the first to the last angle at the highest
    kinetic energy: that row has no empty point."""

    def test_no_measured_point_is_lost(self) -> None:
        for last in range(3, 31):
            for energies in ([20.0, 20.5, 21.0], [83.0, 84.5, 86.0]):
                with self.subTest(last=last, energies=energies):
                    angles = np.linspace(-last, last, 11)
                    stack = angle_map(np.ones((1, 3, 11)), x=(angles, "deg"), y=(energies, "eV"))
                    result = convert(stack, KSettings(energy_axis="y", angle_axis="x"))
                    np.testing.assert_allclose(result.data[0, -1], 1.0)
                    # At the lower energies the ends were not measured.
                    self.assertTrue(np.isnan(result.data[0, 0, [0, -1]]).all())


class DrawFromACutLineTests(MainWindowTestCase):
    """Draw line and Draw area by the mouse, from where the cuts cross."""

    CLEAR_SETTINGS = ("slice_viewer",)

    def setUp(self) -> None:
        super().setUp()
        item = self.window.experiment.add_stack(ImageStack(np.zeros((4, 30, 40)), name="map"), name="map")
        self.window._refresh_browser()
        self.window.open_slice_viewer([item.item_id])
        self.viewer = self.window.slice_viewer_windows[item.item_id]
        self.viewer.resize(1200, 560)
        # pyqtgraph passes over moves that follow each other fast.
        rate = pg.getConfigOption("mouseRateLimit")
        pg.setConfigOption("mouseRateLimit", -1)
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", rate)

    def drag(self, start, end) -> None:
        view = self.viewer.views["z"]
        sizes: list = []

        def laid_out() -> bool:  # the column opens beside the views, and they give way
            sizes.append(view.box.sceneBoundingRect())
            return len(sizes) > 3 and sizes[-1].width() > 100 and sizes[-3:] == sizes[-1:] * 3

        self.assertTrue(self._wait_until(laid_out))
        viewport, left = view.graphics.viewport(), Qt.MouseButton.LeftButton
        first, last = (
            view.graphics.mapFromScene(view.box.mapViewToScene(QPointF(*point))) for point in (start, end)
        )
        QTest.mouseMove(viewport, first)
        QTest.mousePress(viewport, left, Qt.KeyboardModifier.NoModifier, first)
        for step in (1, 2, 3, 4):
            QTest.mouseMove(viewport, first + (last - first) * step / 4)
        QTest.mouseRelease(viewport, left, Qt.KeyboardModifier.NoModifier, last)

    def test_a_drag_draws_and_leaves_the_cuts(self) -> None:
        cut = (self.viewer._coord("x"), self.viewer._coord("y"))
        self.viewer.btn_line.setChecked(True)
        self.drag(cut, (30.0, 24.0))
        self.assertIsNotNone(self.viewer.line_roi)
        np.testing.assert_allclose(self.viewer.line_points(), [cut, (30.0, 24.0)], atol=0.5)
        self.assertEqual((self.viewer._coord("x"), self.viewer._coord("y")), cut)
        # An area in the middle of one that was drawn before.
        self.viewer.draw_area("z", (5.0, 3.0), (30.0, 24.0))
        self.viewer.btn_area.setChecked(True)
        self.drag(cut, (26.0, 20.0))
        np.testing.assert_allclose(self.viewer.area_bounds(), (*cut, 26.0 - cut[0], 20.0 - cut[1]), atol=0.5)
        # Then the lines can be dragged again.
        self.drag((cut[0], 28.0), (10.0, 28.0))
        self.assertEqual(self.viewer.indices["x"], 10)


if __name__ == "__main__":
    unittest.main()
