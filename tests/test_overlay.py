"""Graph > Overlay: two images on each other, and Save Moved (2026-12-24)."""

from __future__ import annotations

import unittest

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QImage, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter

from pyathina import drift
from pyathina.chunks import ChunkRunCancelled
from pyathina.figure_clipboard import copy_window_figure
from pyathina.history_macro import Words, written
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, resample_stack
from pyathina.models import ImageStack
from pyathina.overlay import (
    CLEAR,
    NotAligned,
    aligned_shift,
    common_rect,
    difference,
    laid,
    layer_of,
    shades,
    stored_shift,
)
from pyathina.ui_features import CommandPaletteDialog
from tests.main_window_case import MainWindowTestCase


def stack_of(values, name="Fe", *, x=None, y=None, units=("µm", "µm"), value_units="") -> ImageStack:
    """Images (layers, rows, columns), or one, with these axes."""
    values = np.asarray(values)
    values = values[np.newaxis] if values.ndim == 2 else values
    rows, columns = values.shape[-2:]
    array = xr.DataArray(
        values, dims=("z", "y", "x"),
        coords={
            "z": np.arange(len(values), dtype=float),
            "y": np.arange(rows, dtype=float) if y is None else np.asarray(y, dtype=float),
            "x": np.arange(columns, dtype=float) if x is None else np.asarray(x, dtype=float),
        },
        attrs={"units": value_units} if value_units else {},
    )
    for axis, unit in zip("xy", units):
        array.coords[axis].attrs["units"] = unit
    return ImageStack.from_xarray(array, name=name)


def pair(first: ImageStack, second: ImageStack):
    one, other, own = laid(layer_of(first, 0), layer_of(second, 0))
    return one, other, own


def domains(size: int = 160, seed: int = 3) -> np.ndarray:
    return gaussian_filter(np.random.default_rng(seed).standard_normal((size, size)), 6) > 0


class NumbersTests(unittest.TestCase):
    def test_images_lie_by_their_axes_in_units_of_length(self) -> None:
        fine = stack_of(np.ones((40, 40)), x=np.arange(40) * 0.5, y=np.arange(40) * 0.5)
        coarse = stack_of(
            np.ones((10, 20)), x=2000 + np.arange(20) * 1000.0, y=np.arange(10) * 1000.0, units=("nm", "nm")
        )
        first, second, own = pair(fine, coarse)
        self.assertTrue(own)
        np.testing.assert_allclose(second.rect, (1.5, -0.5, 20, 10))
        np.testing.assert_allclose(common_rect(first, second), (1.5, -0.25, 18.25, 9.75))
        np.testing.assert_allclose(second.moved((2, -1)).rect, (3.5, -1.5, 20, 10))

    def test_other_units_lie_by_pixels(self) -> None:
        for units in (("eV", "µm"), ("", ""), ("px", "px")):
            first, second, own = pair(stack_of(np.ones((4, 6))), stack_of(np.ones((3, 5)), units=units))
            self.assertFalse(own)
            self.assertEqual((first.rect, second.rect), ((-0.5, -0.5, 6, 4), (-0.5, -0.5, 5, 3)))

    def test_images_beside_each_other_do_not_overlap(self) -> None:
        first, second, _own = pair(stack_of(np.ones((4, 4))), stack_of(np.ones((4, 4)), x=np.arange(4) + 4.0))
        self.assertIsNone(common_rect(first, second))
        self.assertIsNone(difference(first, second))
        with self.assertRaisesRegex(NotAligned, "hardly overlap"):
            aligned_shift(first, second)

    def test_a_reversed_axis_is_shown_as_the_image_window_shows_it(self) -> None:
        values = np.arange(12.0).reshape(3, 4)
        there = stack_of(values)
        back = stack_of(values[::-1, ::-1], x=np.arange(4)[::-1], y=np.arange(3)[::-1])
        first, second, _own = pair(there, back)
        np.testing.assert_array_equal(second.values, values)
        self.assertEqual(first.rect, second.rect)
        self.assertEqual(stored_shift(second, (2, 3)), (-3, -2))
        self.assertEqual(stored_shift(first, (2, 3)), (3, 2))

    def test_difference_of_light_is_free_of_the_exposure(self) -> None:
        image = np.random.default_rng(1).uniform(50, 100, (20, 20))
        first, second, _own = pair(stack_of(image), stack_of(7 * image))
        found = difference(first, second)
        np.testing.assert_allclose(found.values, 0, atol=1e-6)
        self.assertEqual(found.text, "First / its mean − Second / its mean")

    def test_difference_of_xmcd_images_is_of_their_values(self) -> None:
        image = np.random.default_rng(1).normal(0, 0.1, (20, 20))
        found = difference(*pair(stack_of(image), stack_of(image - 0.25))[:2])
        np.testing.assert_allclose(found.values, 0.25, atol=1e-6)
        self.assertIn("as they are", found.text)
        mixed = difference(*pair(stack_of(image), stack_of(500 + 100 * image))[:2])
        np.testing.assert_allclose(mixed.values, 0, atol=1e-5)
        self.assertIn("standard deviations", mixed.text)

    def test_difference_of_angles_goes_the_short_way(self) -> None:
        first, second = (stack_of(np.full((4, 4), angle), value_units="deg") for angle in (179.0, -178.0))
        found = difference(*pair(first, second)[:2])
        np.testing.assert_allclose(found.values, -3, atol=1e-5)

    def test_difference_after_a_whole_shift_takes_the_values_themselves(self) -> None:
        image = np.random.default_rng(2).normal(size=(12, 12))
        image[5, 5] = np.nan
        first, second, _own = pair(stack_of(image), stack_of(np.roll(image, (1, -2), (0, 1))))
        found = difference(first, second.moved((2, -1)))
        self.assertTrue(np.all(found.values[:-1, 2:][np.isfinite(found.values[:-1, 2:])] == 0))
        self.assertEqual(int(np.isnan(found.values).sum()), 12 * 12 - 11 * 10 + 1)

    def test_difference_of_other_pixel_sizes_is_on_the_finer_ones(self) -> None:
        x = np.arange(40) * 0.5 + 0.25
        ramp = np.tile(x, (40, 1)) - 10
        coarse = np.arange(20) + 0.5
        other = stack_of(np.tile(coarse - 10, (20, 1)), x=coarse, y=coarse)
        first, second, _own = pair(stack_of(ramp, x=x, y=x), other)
        for one, other in ((first, second), (second, first)):
            found = difference(one, other).values
            self.assertEqual(found.shape, (40, 40))
            np.testing.assert_allclose(found[:, 1:-1], 0, atol=1e-6)

    def test_shades(self) -> None:
        np.testing.assert_array_equal(shades(np.array([-1.0, 0, 1, 2, 9, np.nan]), 0, 2), [0, 0, 127, 254, 254, CLEAR])

    def test_align_finds_a_shift_with_the_contrast_inverted(self) -> None:
        noise = np.random.default_rng(5)
        wide = domains(200)
        first = 1000 + 300.0 * wide[20:-20, 20:-20] + noise.normal(0, 20, (160, 160))
        second = 700 - 200.0 * wide[17:-23, 24:-16] + noise.normal(0, 20, (160, 160))
        one, other, _own = pair(stack_of(first), stack_of(second))
        np.testing.assert_allclose(aligned_shift(one, other), (4, -3), atol=0.3)
        np.testing.assert_allclose(aligned_shift(one, other, (3, -2)), (4, -3), atol=0.3)

    def test_align_with_other_pixel_sizes(self) -> None:
        wide = 1000 + 300.0 * gaussian_filter(domains(320).astype(float), 1)
        binned = np.roll(wide, (-6, 4), (0, 1)).reshape(160, 2, 160, 2).mean((1, 3))
        fine, coarse = np.arange(320) + 0.5, 2.0 * np.arange(160) + 1
        noise = np.random.default_rng(5)
        one, other, _own = pair(
            stack_of(wide + noise.normal(0, 20, wide.shape), x=fine, y=fine),
            stack_of(binned + noise.normal(0, 10, binned.shape), x=coarse, y=coarse),
        )
        np.testing.assert_allclose(aligned_shift(one, other), (-2, 3), atol=0.3)

    def test_align_refuses_images_with_nothing_in_common(self) -> None:
        noise = np.random.default_rng(5)
        first = 1000 + 300.0 * domains() + noise.normal(0, 20, (160, 160))
        with self.assertRaises(NotAligned):
            aligned_shift(*pair(stack_of(first), stack_of(noise.normal(1000, 20, (160, 160))))[:2])


    def test_align_of_angles_from_a_part_of_a_pixel(self) -> None:
        noise = np.random.default_rng(1)
        angles = np.degrees(np.arctan2(*(gaussian_filter(noise.normal(size=(200, 200)), 6) for _ in range(2))))
        images = [
            (part + noise.normal(0, 8, part.shape) + 180) % 360 - 180
            for part in (angles[20:-20, 20:-20], angles[17:-23, 24:-16])
        ]
        one, other, _own = pair(*(stack_of(image, value_units="deg") for image in images))
        for start in ((0, 0), (3.5, -2.5), (3.4, -2.4)):
            np.testing.assert_allclose(aligned_shift(one, other, start), (4, -3), atol=0.2)

    def test_align_says_in_plain_words_why_not(self) -> None:
        flat = stack_of(np.ones((60, 60)))
        with self.assertRaisesRegex(NotAligned, "no structure"):
            aligned_shift(*pair(flat, flat)[:2])

        def cancel(_done, _total) -> None:
            raise ChunkRunCancelled("Cancelled.")

        image = stack_of(1000 + 300.0 * domains())
        with self.assertRaises(ChunkRunCancelled):  # not a shift that was not found
            aligned_shift(*pair(image, image)[:2], progress=cancel)


class OverlayTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("overlay",)

    def setUp(self) -> None:
        super().setUp()
        noise = np.random.default_rng(5)
        wide = domains(100)
        self.first = 1000 + 300.0 * wide[10:-10, 10:-10] + noise.normal(0, 10, (80, 80))
        self.second = 500 - 100.0 * wide[8:-12, 13:-7] + noise.normal(0, 10, (3, 80, 80))
        self.ids = [
            self.window.add_stack_to_experiment(stack_of(self.first, "Fe")),
            self.window.add_stack_to_experiment(stack_of(self.second, "Co")),
        ]

    def item(self, index: int):
        return self.window.experiment.get(self.ids[index])

    def opened(self, ids=None):
        self.window.workspace.select_datasets(self.ids if ids is None else ids)
        self.window.run_command("overlay")
        return self.window.overlay_windows[-1]

    @staticmethod
    def pixel(overlay, x: float, y: float) -> tuple[int, int, int]:
        """The color painted at a place of the graph."""
        overlay._lay()
        QApplication.processEvents()
        picture = overlay.graph.grab().toImage()
        at = overlay.graph.mapFromScene(overlay.view.mapViewToScene(QPointF(x, y)))
        ratio = picture.devicePixelRatio()
        return picture.pixelColor(int(at.x() * ratio), int(at.y() * ratio)).getRgb()[:3]

    # ------------------------------------------------------------- opening
    def test_the_two_selected_images_are_filled_in(self) -> None:
        overlay = self.opened()
        self.assertEqual(overlay.item_ids(), tuple(self.ids))
        self.assertFalse(overlay.rows[0].layer.isVisible())
        self.assertTrue(overlay.rows[1].layer.isVisible())
        self.assertIn("by their axes (µm)", overlay.lbl_note.text())
        self.window.show_overlay()  # the same two: the same window
        self.assertEqual(self.window.overlay_windows, [overlay])
        self.assertIsNot(self.opened(self.ids[:1]), overlay)
        self.assertEqual(len(self.window.overlay_windows), 2)
        overlay.close()
        self.assertEqual(len(self.window.overlay_windows), 1)

    def test_the_image_in_front_is_the_first_one(self) -> None:
        self.window.display_experiment_item(self.ids[1])
        display = self.window.stack_display_windows[self.ids[1]]
        display.set_frame(2)
        self.window._set_active_window(self.ids[1], display)
        overlay = self.opened([])
        self.assertEqual(overlay.item_ids(), (self.ids[1], ""))
        self.assertEqual(overlay.rows[0].layer.value(), 2)  # the layer its window shows
        self.assertIn("Choose a second image", overlay.lbl_note.text())
        self.assertFalse(overlay.btn_align.isEnabled() or overlay.btn_save.isEnabled())

    def test_the_button_the_menu_and_the_search(self) -> None:
        self.window.workspace.select_datasets(self.ids)
        self.window.processing.btn_overlay.click()
        self.assertEqual(len(self.window.overlay_windows), 1)
        self.assertIn("overlay", self.window.subject_actions)
        for words in ("transparency", "opacity", "blink", "flicker", "swipe"):
            self.assertEqual(self.found(words), "overlay", words)

    def found(self, words: str) -> str:
        dialog = CommandPaletteDialog(self.window._commands_to_search(), set(), [], self.window)
        self.addCleanup(dialog.deleteLater)
        dialog.search.setText(words)
        return dialog._id(dialog.results.topLevelItem(0))

    # ------------------------------------------------------------ the pictures
    def flat(self):
        """An overlay of a white image on a black one, half as wide."""
        ids = [
            self.window.add_stack_to_experiment(stack_of(values, name))
            for name, values in (("black", np.zeros((40, 40))), ("white", np.ones((40, 20))))
        ]
        overlay = self.opened(ids)
        overlay._levels_for = lambda _item, _layer: ((0.0, 1.0), True)
        overlay.resize(600, 700)
        overlay.refresh()
        return overlay

    def test_fade_mixes_the_two(self) -> None:
        overlay = self.flat()
        paper = self.pixel(overlay, 30, 20)  # First alone, half transparent
        for fraction, there in ((0.0, 0), (0.5, 128), (1.0, 255)):
            overlay.set_fraction(fraction)
            for value in self.pixel(overlay, 10, 20):
                self.assertAlmostEqual(value, there, delta=3)
        self.assertGreater(self.pixel(overlay, 30, 20)[0], paper[0])  # nothing of First is left
        overlay.set_fraction(0.0)
        self.assertEqual(self.pixel(overlay, 30, 20), (0, 0, 0))

    def test_red_and_cyan_are_white_together(self) -> None:
        overlay = self.flat()
        overlay.set_colors("red_cyan")
        self.assertEqual(self.pixel(overlay, 10, 20), (0, 255, 255))
        overlay.set_images(self.ids[0], self.ids[0])
        red, green, blue = self.pixel(overlay, 40, 40)
        self.assertTrue(red == green == blue)

    def test_wipe_has_first_on_the_left(self) -> None:
        overlay = self.flat()
        overlay.set_mode("wipe")
        overlay.set_fraction(0.25)
        self.assertEqual(self.pixel(overlay, 5, 20), (0, 0, 0))
        self.assertEqual(self.pixel(overlay, 15, 20), (255, 255, 255))
        overlay.line.setValue(15.5)
        overlay._line_dragged()
        self.assertAlmostEqual(overlay.fraction(), 0.4, delta=0.001)

    def test_blink_changes_them_by_itself_and_by_hand(self) -> None:
        overlay = self.flat()
        QTest.keyClick(overlay, Qt.Key.Key_Space)
        self.assertEqual(overlay.mode(), "blink")
        self.assertEqual(overlay._blink.interval(), 500)
        before = overlay._second_in_front
        self.assertTrue(self._wait_until(lambda: overlay._second_in_front != before))
        QTest.keyClick(overlay, Qt.Key.Key_Space)  # now by hand
        self.assertFalse(overlay._blink.isActive())
        shown = {self.pixel(overlay, 15, 30)}
        QTest.keyClick(overlay, Qt.Key.Key_Space)
        shown.add(self.pixel(overlay, 15, 30))
        self.assertEqual(shown, {(0, 0, 0), (255, 255, 255)})
        overlay.mode_buttons["blink"].click()
        self.assertTrue(overlay._blink.isActive())
        overlay.hide()
        self.assertFalse(overlay._blink.isActive())

    def test_difference_is_white_where_they_are_equal(self) -> None:
        overlay = self.opened([self.ids[0], self.ids[0]])
        overlay.set_images(self.ids[0], self.ids[0])
        overlay.set_mode("difference")
        self.assertEqual(self.pixel(overlay, 40, 40), (255, 255, 255))
        values = np.zeros((40, 40)) - 0.1
        values[:, 20:] = 0.1
        ids = [self.window.add_stack_to_experiment(stack_of(v, "xmcd")) for v in (values, np.zeros((40, 40)))]
        overlay.set_images(*ids)
        red, _green, blue = self.pixel(overlay, 30, 20)
        self.assertGreater(red, blue + 50)  # First is higher
        red, _green, blue = self.pixel(overlay, 8, 20)
        self.assertGreater(blue, red + 50)
        self.assertIn("as they are", overlay.lbl_note.text())
        overlay.set_fraction(1.0)
        self.assertEqual(overlay.lbl_value.text(), "± 0.025")

    def test_the_contrast_is_that_of_the_window(self) -> None:
        self.window.display_experiment_item(self.ids[0])
        display = self.window.stack_display_windows[self.ids[0]]
        overlay = self.opened()
        display.viewer.hist.setLevels(900.0, 1500.0)
        overlay.refresh()
        np.testing.assert_allclose(overlay._shown[0].levels, (900, 1500), rtol=1e-6)
        middle = np.asarray(overlay.pictures[0].image)
        np.testing.assert_array_equal(middle, shades(self.first, 900.0, 1500.0))

    def test_nothing_is_changed_by_looking(self) -> None:
        self.window._mark_experiment_clean()
        before = [self.item(index).stack.data.copy() for index in (0, 1)]
        overlay = self.opened()
        for mode in ("wipe", "blink", "difference", "fade"):
            overlay.set_mode(mode)
            overlay.set_shift(3, 2)
            overlay._lay()
        overlay.exchange()
        for index in (0, 1):
            np.testing.assert_array_equal(self.item(index).stack.data, before[index])
        self.assertFalse(self.window._experiment_dirty)

    def test_the_sliders_do_no_new_contrast(self) -> None:
        overlay = self.opened()
        images = [picture.image for picture in overlay.pictures]
        for mode in ("fade", "wipe"):
            overlay.set_mode(mode)
            for fraction in (0.1, 0.9):
                overlay.set_fraction(fraction)
        self.assertTrue(all(picture.image is image for picture, image in zip(overlay.pictures, images)))

    # ---------------------------------------------------------- moving and saving
    def test_keys_and_the_mouse_move_the_second_image(self) -> None:
        overlay = self.opened()
        alt, shift = Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ShiftModifier
        QTest.keyClick(overlay, Qt.Key.Key_Right, alt)
        QTest.keyClick(overlay, Qt.Key.Key_Up, alt | shift)
        self.assertEqual(overlay.shift(), (1, -10))
        QTest.keyClick(overlay, Qt.Key.Key_Right)
        self.assertAlmostEqual(overlay.fraction(), 0.51)
        overlay.btn_reset.click()
        self.assertEqual(overlay.shift(), (0, 0))
        self.shift_drag(overlay, (20, 20), (32, 20), (45, 27))
        np.testing.assert_allclose(overlay.shift(), (25, 7), atol=1)
        self.assertTrue(all(value == round(value) for value in overlay.shift()))

    def shift_drag(self, overlay, *places) -> None:
        overlay._lay()
        QApplication.processEvents()
        viewport, shift = overlay.graph.viewport(), Qt.KeyboardModifier.ShiftModifier
        # Every step counts, however fast they come.
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", pg.getConfigOption("mouseRateLimit"))
        pg.setConfigOption("mouseRateLimit", -1)
        where = [QPointF(overlay.graph.mapFromScene(overlay.view.mapViewToScene(QPointF(*at)))) for at in places]
        left = Qt.MouseButton.LeftButton
        for kind, at, button, buttons in (
            (QEvent.Type.MouseMove, where[0], Qt.MouseButton.NoButton, Qt.MouseButton.NoButton),
            (QEvent.Type.MouseButtonPress, where[0], left, left),
            *((QEvent.Type.MouseMove, at, Qt.MouseButton.NoButton, left) for at in where[1:]),
            (QEvent.Type.MouseButtonRelease, where[-1], left, Qt.MouseButton.NoButton),
        ):
            everywhere = QPointF(viewport.mapToGlobal(at))
            QApplication.sendEvent(viewport, QMouseEvent(kind, at, everywhere, button, buttons, shift))

    def test_a_shift_drag_that_begins_on_the_line_moves_the_image(self) -> None:
        overlay = self.opened()
        overlay.set_mode("wipe")
        at = overlay.line.value()
        self.shift_drag(overlay, (at, 30), (at + 10, 30), (at + 15, 34))
        np.testing.assert_allclose(overlay.shift(), (15, 4), atol=1)
        self.assertEqual(overlay.fraction(), 0.5)

    def test_alt_and_the_arrows_in_a_number_box_move_the_image(self) -> None:
        overlay = self.opened()
        overlay.spin_x.setFocus()
        overlay.spin_x.lineEdit().setText("7.5 px")
        QTest.keyClick(overlay.spin_x, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
        QTest.keyClick(overlay.spin_x, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
        self.assertEqual(overlay.shift(), (8.5, -1))

    def test_align_and_what_it_says_when_it_cannot(self) -> None:
        overlay = self.opened()
        overlay.btn_align.click()
        np.testing.assert_allclose(overlay.shift(), (3, -2), atol=0.4)
        self.assertIn("Aligned", overlay.lbl_note.text())
        flat = self.window.add_stack_to_experiment(
            stack_of(np.random.default_rng(1).normal(1000, 10, (80, 80)), "noise")
        )
        overlay.set_images(self.ids[0], flat)
        overlay.btn_align.click()
        self.assertEqual(overlay.shift(), (0, 0))
        self.assertIn("Not moved", overlay.lbl_note.text())

    def test_save_moved_is_shift_of_the_console(self) -> None:
        overlay = self.opened()
        overlay.set_shift(3, -2)
        overlay.save_moved()
        saved = self.window.experiment.items()[-1]
        self.assertEqual((saved.name, saved.parent_id), ("Co_moved", self.item(1).parent_id))
        # Whole pixels: the values themselves, the border's at the edge.
        np.testing.assert_array_equal(saved.stack.data[:, :-2, 3:], self.second[:, 2:, :-3])
        np.testing.assert_array_equal(self.item(1).stack.data, self.second)
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["function"]), ("shift_layers", "apply_shift"))
        self.assertEqual(record["shifts_yx"], [[-2, 3]] * 3)
        self.assertEqual(record["interpolation_order"], 0)
        self.assertTrue(self.window._experiment_dirty)
        # Apply Saved moves another stack by the same.
        kept = drift.saved_drift_in(saved.stack.data_array.attrs, saved.stack.data.shape)
        np.testing.assert_allclose(kept["shifts_yx"], [[-2, 3]] * 3)
        text = written(self.window.experiment, saved, Words({"shift": "Shift"}, frozenset({"Shift"}), {})).text
        self.assertIn("Shift(", text)

    def test_save_moved_of_a_reversed_axis_goes_as_seen(self) -> None:
        back = self.window.add_stack_to_experiment(stack_of(self.second[0][::-1], "back", y=np.arange(80)[::-1]))
        overlay = self.opened([self.ids[0], back])
        overlay.set_shift(0, 4)
        overlay.save_moved()
        saved = self.window.experiment.items()[-1].stack
        np.testing.assert_array_equal(layer_of(saved, 0).values[4:], self.second[0][:-4])

    def test_save_moved_takes_all_chunks_and_the_interpolation(self) -> None:
        chunks = ImageStack.from_chunks([stack_of(self.second + 10 * chunk, "4D") for chunk in range(2)])
        item_id = self.window.add_stack_to_experiment(chunks)
        overlay = self.opened([self.ids[0], item_id])
        overlay.set_shift(0.5, 0)
        overlay.save_moved()
        saved = self.window.experiment.items()[-1].full_stack
        self.assertEqual(saved.data_array.shape, (2, 3, 80, 80))
        expected = (self.second[1, :, 1:] + self.second[1, :, :-1]) / 2 + 10
        np.testing.assert_allclose(saved.chunk(1).data[1][:, 1:], expected, rtol=1e-5)

    def test_save_moved_says_that_uneven_pixels_do_not_move_by_one_length(self) -> None:
        # Moved by so many columns, a line at 2.0 lay at 2.4, where the window showed it at 2.95.
        x = np.concatenate([np.arange(40) * 0.1, 4.0 + np.arange(40) * 0.4])
        uneven = self.window.add_stack_to_experiment(stack_of(self.second[0], "Co", x=x, y=np.arange(80) * 0.1))
        overlay = self.opened([self.ids[0], uneven])
        count = len(self.window.experiment.items())
        overlay.set_shift(4, 0)
        overlay.save_moved()
        self.assertEqual(len(self.window.experiment.items()), count)
        self.assertIn("Not saved: the steps of x are uneven", overlay.lbl_note.text())
        # Along the even axis, and by a hundredth of a pixel along the other one, it is right.
        overlay.set_shift(0.01, 4)
        overlay.save_moved()
        self.assertEqual(self.window.experiment.items()[-1].name, "Co_0_moved")
        # On the even axis that Resample makes, too.
        even = resample_stack(self.window.experiment.get(uneven).stack, (1, 80, 161), method="linear", source_name="Co")
        overlay = self.opened([self.ids[0], self.window.add_stack_to_experiment(even)])
        overlay.set_shift(4, 0)
        overlay.save_moved()
        self.assertEqual(len(self.window.experiment.items()), count + 3)

    def test_save_moved_of_numbered_domains_takes_the_nearest_pixel(self) -> None:
        values = np.zeros((80, 80))
        values[20:40, 24:44] = 2.0  # no 1, a negative domain, beside it
        numbers = stack_of(values, "domains")
        numbers.data_array.attrs["DomainSegmentation"] = {"method": "threshold"}
        overlay = self.opened([self.ids[0], self.window.add_stack_to_experiment(numbers)])
        overlay.set_shift(0.5, 0.25)
        overlay.save_moved()
        self.assertEqual(np.unique(self.window.experiment.items()[-1].full_stack.data).tolist(), [0.0, 2.0])

    def test_exchange_keeps_them_on_each_other(self) -> None:
        overlay = self.opened()
        overlay.rows[1].layer.setValue(2)
        overlay.set_shift(4, -1.5)
        overlay.exchange()
        self.assertEqual(overlay.item_ids(), tuple(self.ids[::-1]))
        self.assertEqual(overlay.shift(), (-4, 1.5))
        self.assertEqual(overlay.rows[0].layer.value(), 2)

    # -------------------------------------------------------- datasets that change
    def test_a_dataset_renamed_cropped_changed_or_removed(self) -> None:
        overlay = self.opened()
        overlay.rows[1].layer.setValue(2)
        item = self.item(1)
        self.window.experiment.rename_item(item.item_id, "Cobalt")
        self.window._refresh_browser()
        self.assertEqual(overlay.rows[1].combo.currentText(), "Cobalt")
        item.stack = stack_of(self.second[:2, 10:, 10:], "Cobalt", x=np.arange(10, 80), y=np.arange(10, 80))
        self.window._on_datasets_changed([item.item_id])
        self.assertEqual(overlay.rows[1].layer.value(), 1)
        self.assertEqual(overlay.pictures[1].image.shape, (70, 70))
        self.assertAlmostEqual(overlay._grounds[1].rect().left(), 9.5)
        overlay.set_shift(1, 1)
        self.window.experiment.remove(item.item_id)
        self.window._refresh_browser()
        self.assertEqual(overlay.item_ids(), (self.ids[0], ""))
        self.assertIn("Choose a second image", overlay.lbl_note.text())
        self.assertEqual(overlay.shift(), (0, 0))
        self.window.experiment.remove(self.ids[0])
        self.window._refresh_browser()
        self.assertIn("Choose two images", overlay.lbl_note.text())

    def test_images_that_do_not_overlap_are_told(self) -> None:
        far = self.window.add_stack_to_experiment(stack_of(self.first, "far", x=np.arange(80) + 500))
        overlay = self.opened([self.ids[0], far])
        self.assertIn("do not overlap", overlay.lbl_note.text())
        overlay.set_mode("difference")
        overlay.btn_align.click()
        self.assertIn("Not moved", overlay.lbl_note.text())

    # ------------------------------------------------------------- the window
    def test_mode_and_colors_are_remembered(self) -> None:
        overlay = self.opened()
        overlay.set_mode("wipe")
        overlay.set_colors("red_cyan")
        overlay.close()
        again = self.opened()
        self.assertEqual((again.mode(), again.colors()), ("wipe", "red_cyan"))

    def test_copy_figure(self) -> None:
        overlay = self.opened()
        QApplication.clipboard().clear()
        self.assertTrue(copy_window_figure(overlay))
        picture = QApplication.clipboard().image()
        self.assertIsInstance(picture, QImage)
        self.assertGreater(picture.width(), 1000)

    def test_long_names_do_not_widen_the_window(self) -> None:
        overlay = self.opened()
        width = overlay.minimumSizeHint().width()
        self.window.experiment.rename_item(self.ids[0], "a_long_name_" * 12)
        self.window._refresh_browser()
        self.assertEqual(overlay.minimumSizeHint().width(), width)


if __name__ == "__main__":
    unittest.main()
