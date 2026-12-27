"""What is drawn on an image stays with its pixels, or goes, when a command
moves them; and the other findings of the fourth hunt (21 December 2026):
names and numbers typed into editable boxes, a composite whose map is gone,
block angles of a map that was not turned, axes by position in scripts."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.models import ImageStack
from pyathina.scripting import image_axes_change
from tests.main_window_case import MainWindowTestCase, set_scaling


def image(name: str = "img", layers: int = 1, ny: int = 40, nx: int = 60) -> ImageStack:
    data = np.zeros((layers, ny, nx))
    for layer in range(layers):
        data[layer] = layer
    data[:, 20, 10] = data[:, 20, 34] = 100.0
    stack = ImageStack(data, name=name)
    stack.data_array = stack.data_array.assign_coords(
        x=("x", 100.0 + 0.5 * np.arange(nx)), y=("y", 50.0 + 0.5 * np.arange(ny))
    )
    return stack.with_linear_axis_ranges(axis_units={"x": "µm", "y": "µm"})


def kinds(window) -> list[str]:
    return sorted(str(record["kind"]) for record in window.viewer.drawing_layer.records())


class DrawingsFollowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def shown(self, stack: ImageStack, second: bool = False):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        first = self.window.stack_display_windows[item_id]
        other = self.window.display_experiment_item(item_id) if second else None
        self.window._set_active_window(item_id)
        QApplication.processEvents()
        return item_id, first, other

    def draw(self, window, x: float = 117.0, y: float = 60.0) -> None:
        layer = window.viewer.drawing_layer
        layer.add_record({"kind": "text", "pin": "image", "points": [[x, y]], "text": "B"})
        layer.add_record({"kind": "scalebar", "pin": "window", "points": [[0.9, 0.9]], "length": 2.0})

    def console(self, line: str) -> None:
        self.window._console_window().run_igor_command(line)
        QApplication.processEvents()

    def text_at(self, window):
        for record in window.viewer.drawing_layer.records():
            if record["kind"] == "text":
                return [round(float(value), 6) for value in record["points"][0]]
        return None

    def test_setscale_in_the_console_keeps_a_mark_on_its_pixels(self) -> None:
        # The axes went from µm to nm and the mark stayed at 105…117: inside
        # the first pixel, reading "D = 12 nm" for 12 µm.
        item_id, first, second = self.shown(image(), second=True)
        for window in (first, second):
            layer = window.viewer.drawing_layer
            layer.add_record({"kind": "distance", "points": [[105.0, 60.0], [117.0, 60.0]], "layer": 0})
            layer.add_record({"kind": "text", "pin": "image", "points": [[117.0, 60.0]], "text": "B"})
        self.console('SetScale/P x 100000,500,"nm", img')
        self.console('SetScale/P y 50000,500,"nm", img')
        for window in (first, second):
            layer = window.viewer.drawing_layer
            mark = next(record for record in layer.records() if record["kind"] == "distance")
            self.assertEqual([point[0] for point in mark["points"]], [105000.0, 117000.0])
            self.assertEqual(layer.mark_label(mark), "D = 12000 nm")
            self.assertEqual(self.text_at(window), [117000.0, 60000.0])

    def test_a_scale_bar_keeps_its_length_in_another_unit(self) -> None:
        # A bar of 2 µm was one of "2 nm" (or 500 nm one of "500 µm") once
        # the axes of the same image were given in the other unit.
        item_id, first, second = self.shown(image("scan"), second=True)
        self.draw(first)
        self.draw(second)
        item = self.window.experiment.get(item_id)
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="kept"):
            self.window.save_graph(first)
        figure = self.window.new_figure()
        self.addCleanup(figure.close)
        in_nm = lambda: set_scaling(self.window, item, (100000.0, 129500.0), (50000.0, 69500.0), unit="nm")
        in_um = lambda: set_scaling(self.window, item, (100.0, 129.5), (50.0, 69.5))

        def bars() -> list[float]:
            QApplication.processEvents()
            figure.look_again(at_once=True)
            return [
                *(record["length"] for window in (first, second) for record in window.viewer.drawing_layer.records()
                  if record["kind"] == "scalebar"),
                *(panel.drawn.bar_length for panel in figure.laid.panels),
            ]

        self.assertEqual(bars(), [2.0] * 4)
        in_nm()
        self.assertEqual(bars(), [2000.0] * 4)
        again = self.window.recreate_saved_graph("kept")
        self.assertEqual([one["length"] for one in again.viewer.drawing_layer.records() if one["kind"] == "scalebar"], [2000.0])
        again.close()
        in_um()
        self.assertEqual(bars(), [2.0] * 4)
        self.console('SetScale/P x 100000,500,"nm", scan')
        self.assertEqual(bars(), [2000.0] * 4)
        # Calibrated anew in the same unit, or an axis that was in no unit of
        # length: the number stays, as the bar shows the new scale.
        set_scaling(self.window, item, (0.0, 59.0), (0.0, 39.0), unit="nm")
        self.assertEqual(bars(), [2000.0] * 4)
        set_scaling(self.window, item, (0.0, 118.0), (0.0, 78.0), unit="px")
        self.assertEqual(bars(), [2000.0] * 4)

    def test_a_scale_bar_on_a_figure_page_whose_window_is_closed(self) -> None:
        item_id, window, _other = self.shown(image("scan"))
        self.draw(window)
        figure = self.window.new_figure()
        self.addCleanup(figure.close)
        window.close()
        for one, unit, length in ((1000.0, "nm", 2000.0), (1.0, "µm", 2.0)):
            scales = (100.0 * one, 129.5 * one), (50.0 * one, 69.5 * one)
            set_scaling(self.window, self.window.experiment.get(item_id), *scales, unit=unit)
            QApplication.processEvents()
            figure.look_again(at_once=True)
            self.assertEqual([panel.drawn.bar_length for panel in figure.laid.panels], [length])

    def test_a_scale_bar_keeps_its_number_when_the_unit_alone_is_put_right(self) -> None:
        # The numbers of the axes stay and are nm, not µm: the bar of 2 covers
        # the same pixels and shows the new scale. As 2000 nm it was 68 times
        # as wide as its image, and 2000 µm once the unit was changed back
        # with the window closed.
        item_id, first, second = self.shown(image("scan"), second=True)
        self.draw(first)
        self.draw(second)
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="kept"):
            self.window.save_graph(first)
        figure = self.window.new_figure()
        self.addCleanup(figure.close)

        def scaled(unit: str, windows=()) -> list[float]:
            set_scaling(self.window, self.window.experiment.get(item_id), (100.0, 129.5), (50.0, 69.5), unit=unit)
            QApplication.processEvents()
            figure.look_again(at_once=True)
            return [
                *(record["length"] for window in windows for record in window.viewer.drawing_layer.records()
                  if record["kind"] == "scalebar"),
                *(panel.drawn.bar_length for panel in figure.laid.panels),
            ]

        self.assertEqual(scaled("nm", (first, second)), [2.0] * 4)
        again = self.window.recreate_saved_graph("kept")
        self.assertEqual([one["length"] for one in again.viewer.drawing_layer.records() if one["kind"] == "scalebar"], [2.0])
        for window in (again, first, second):
            window.close()
        self.assertEqual(scaled("µm"), [2.0] * 2)

    def test_undo_of_setscale_brings_the_second_windows_drawing_back(self) -> None:
        item_id, first, second = self.shown(image(), second=True)
        self.draw(second)
        self.console('SetScale/P x 0,2,"", img')
        self.assertEqual(self.text_at(second), [68.0, 60.0])  # pixel 34
        console = self.window._console_window().console
        console._undo(console._undo_stack.pop())
        QApplication.processEvents()
        self.assertEqual(self.text_at(second), [117.0, 60.0])

    def test_reverse_keeps_what_is_drawn_where_it_is(self) -> None:
        # The data turn around with their coordinates: nothing moves.
        item_id, first, second = self.shown(image(), second=True)
        self.draw(first)
        self.draw(second)
        self.console("Reverse/DIM=0 img")
        stack = self.window.experiment.get(item_id).stack
        self.assertEqual(float(stack.x_coords[int(np.argmax(stack.data[0, 20] > 0))]), 117.0)
        self.assertEqual(self.text_at(first), [117.0, 60.0])
        self.assertEqual(self.text_at(second), [117.0, 60.0])

    def test_console_commands_that_move_the_pixels_drop_text_and_keep_the_bar(self) -> None:
        for number, line in enumerate(
            (
                "DeletePoints/M=0 0,10, {}",
                "InsertPoints/M=1 0,5, {}",
                "Redimension/N=(30,20) {}",
                "MatrixTranspose {}",
                "ImageTransform flipRows {}",
                "ImageTransform flipCols {}",
            )
        ):
            with self.subTest(line=line):
                name = f"img{number}"
                item_id, first, second = self.shown(image(name), second=True)
                self.draw(first)
                self.draw(second)
                self.assertEqual(kinds(first), ["scalebar", "text"])
                before = self.window.experiment.get(item_id).stack.data.copy()
                self.console(line.format(name))
                after = self.window.experiment.get(item_id).stack.data
                self.assertFalse(before.shape == after.shape and np.array_equal(before, after))
                self.assertEqual(kinds(first), ["scalebar"])
                self.assertEqual(kinds(second), ["scalebar"])

    def test_console_arithmetic_keeps_the_drawing(self) -> None:
        item_id, first, second = self.shown(image(), second=True)
        self.draw(first)
        self.draw(second)
        for line in ("img = img*2", "img += 1", "Smooth 3, img"):
            self.console(line)
        self.assertEqual(self.text_at(first), [117.0, 60.0])
        self.assertEqual(self.text_at(second), [117.0, 60.0])

    def test_rotate_axes_keeps_the_drawing_it_has_no_backup_for(self) -> None:
        item_id, first, second = self.shown(image(layers=3), second=True)
        self.draw(first)
        self.draw(second)
        with patch.object(QInputDialog, "getItem", return_value=("YXZ", True)), patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ), patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
            self.window.rotate_active_axes()
        QApplication.processEvents()
        self.assertEqual(self.window.experiment.get(item_id).stack.data.shape, (3, 60, 40))
        self.assertEqual(kinds(first), ["scalebar", "text"])
        self.assertEqual(kinds(second), ["scalebar", "text"])

    def test_rotate_by_fovrot_drops_text_in_both_windows(self) -> None:
        stack = image(layers=1)
        stack.data_array.attrs["FoVRot"] = 90.0
        item_id, first, second = self.shown(stack, second=True)
        self.draw(first)
        self.draw(second)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(
            QMessageBox, "information"
        ), patch.object(QMessageBox, "warning"):
            self.window.rotate_active_image_from_metadata()
        QApplication.processEvents()
        self.assertEqual(kinds(first), ["scalebar"])
        self.assertEqual(kinds(second), ["scalebar"])

    def test_transposing_a_square_image_drops_text(self) -> None:
        # Its axes keep their sizes: with x and y in µm the swap read as a
        # rescaling, and the text went to a third place.
        item_id, first, second = self.shown(image("sq", ny=40, nx=40), second=True)
        self.draw(first, x=115.0, y=54.0)
        self.draw(second, x=115.0, y=54.0)
        self.console("MatrixTranspose sq")
        self.assertEqual(kinds(first), ["scalebar"])
        self.assertEqual(kinds(second), ["scalebar"])

    def test_undo_of_setscale_on_a_4d_dataset(self) -> None:
        four = ImageStack(np.zeros((2, 2, 40, 60)), name="four")
        item_id, first, second = self.shown(four, second=True)
        self.draw(second, x=34.0, y=20.0)
        self.console('SetScale/P x 0,2,"", four')
        self.assertEqual(self.text_at(second), [68.0, 20.0])
        console = self.window._console_window().console
        console._undo(console._undo_stack.pop())
        QApplication.processEvents()
        self.assertEqual(self.text_at(second), [34.0, 20.0])

    def restore(self, item_id: str) -> None:
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(
            QMessageBox, "information"
        ), patch.object(QMessageBox, "warning"):
            self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()

    def test_restore_from_backup_keeps_what_was_drawn_since(self) -> None:
        # The user, 2026-12-21: "keep the drawing". The pixels are where they
        # were at the backup, so the text is as right on the restored image.
        item_id, first, _second = self.shown(image(layers=2))
        before = self.window.experiment.get(item_id).stack.data.copy()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(
            QMessageBox, "information"
        ), patch.object(QMessageBox, "warning"):
            self.window.centre_active_histogram()
        QApplication.processEvents()
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))
        self.draw(first)
        first.viewer.drawing_layer.add_record(
            {"kind": "distance", "points": [[105.0, 60.0], [117.0, 60.0]], "layer": 1}
        )
        self.restore(item_id)
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, before)
        self.assertEqual(kinds(first), ["distance", "scalebar", "text"])
        self.assertEqual(self.text_at(first), [117.0, 60.0])

    def test_restore_after_a_turn_brings_the_backups_drawing_back(self) -> None:
        # A square image turned by 90° has the same axes: what was drawn on
        # the turned image has no place on the one that comes back.
        item_id, first, _second = self.shown(image("sq", ny=40, nx=40))
        first.viewer.drawing_layer.add_record(
            {"kind": "text", "pin": "image", "points": [[105.0, 60.0]], "text": "old"}
        )
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(
            QMessageBox, "information"
        ), patch.object(QMessageBox, "warning"):
            self.window._overwrite_with_rotation(item_id, 90.0, False)
        QApplication.processEvents()
        self.assertEqual(kinds(first), [])
        first.viewer.drawing_layer.add_record(
            {"kind": "text", "pin": "image", "points": [[110.0, 55.0]], "text": "new"}
        )
        self.restore(item_id)
        texts = [record["text"] for record in first.viewer.drawing_layer.records()]
        self.assertEqual(texts, ["old"])

    def test_no_drawing_undo_crosses_a_flip_or_a_turn(self) -> None:
        # A mark deleted on layer 2, then Flip stack: ⌘Z brought it back on
        # layer 2, which holds old layer 1 since.
        flips = (lambda item_id: self.window.flip_active_stack(), image(layers=4))
        turns = (lambda item_id: self.window._overwrite_with_rotation(item_id, 90.0, False), image("sq", ny=40, nx=40))
        for name, (operation, stack) in {"flip": flips, "turn": turns}.items():
            with self.subTest(name):
                item_id, first, _second = self.shown(stack)
                layer = first.viewer.drawing_layer
                object_id = layer.add_record(
                    {"kind": "distance", "points": [[105.0, 60.0], [117.0, 60.0]], "layer": 0}
                )
                layer.remove_objects([object_id])
                self.assertTrue(layer.can_undo())
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    operation(item_id)
                QApplication.processEvents()
                self.assertFalse(layer.can_undo())
                self.assertFalse(layer.undo())
                self.assertEqual(layer.records(), [])

    def test_drawing_undo_stays_after_an_operation_on_values(self) -> None:
        item_id, first, _second = self.shown(image(layers=2))
        layer = first.viewer.drawing_layer
        layer.remove_objects([layer.add_record({"kind": "text", "pin": "image", "points": [[117.0, 60.0]], "text": "B"})])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(
            QMessageBox, "information"
        ), patch.object(QMessageBox, "warning"):
            self.window.centre_active_histogram()
        QApplication.processEvents()
        self.assertTrue(layer.undo())
        self.assertEqual(self.text_at(first), [117.0, 60.0])

    def test_restore_gives_a_second_window_its_drawing_of_the_backup_back(self) -> None:
        # The second window draws apart; its text was written before any
        # processing, and Restore after the pixels moved deleted it for good.
        def texts(window) -> list[str]:
            return [record["text"] for record in window.viewer.drawing_layer.records() if record["kind"] == "text"]

        flips = (lambda item_id: self.window.flip_active_stack(), image(layers=4))
        turns = (lambda item_id: self.window._overwrite_with_rotation(item_id, 90.0, False), image("sq", ny=40, nx=40))
        for name, (operation, stack) in {"flip": flips, "turn": turns}.items():
            with self.subTest(name):
                item_id, first, second = self.shown(stack, second=True)
                self.assertFalse(second.shows_image_drawing)
                for window, text in ((first, "one"), (second, "two")):
                    window.viewer.drawing_layer.add_record(
                        {"kind": "text", "pin": "image", "points": [[105.0, 55.0]], "text": text}
                    )
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    self.window.centre_active_histogram()
                    operation(item_id)
                second.viewer.drawing_layer.add_record(
                    {"kind": "text", "pin": "image", "points": [[110.0, 52.0]], "text": "after"}
                )
                self.restore(item_id)
                self.assertEqual((texts(first), texts(second)), (["one"], ["two"]))

    def test_restore_gives_the_drawing_back_to_a_window_that_took_the_first_ones_place(self) -> None:
        # The first window closed after the backup: the second took its key
        # (its display id became the dataset's) and Restore deleted its text.
        item_id, first, second = self.shown(image(layers=4), second=True)
        second.viewer.drawing_layer.add_record(
            {"kind": "text", "pin": "image", "points": [[105.0, 55.0]], "text": "two"}
        )
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.centre_active_histogram()
        first.close()
        QApplication.processEvents()
        self.assertIs(self.window.stack_display_windows[item_id], second)
        self.window._set_active_window(item_id, second)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.flip_active_stack()
        self.restore(item_id)
        texts = [record["text"] for record in second.viewer.drawing_layer.records() if record["kind"] == "text"]
        self.assertEqual(texts, ["two"])

    def test_a_second_windows_marks_go_with_their_layers(self) -> None:
        item_id, first, second = self.shown(image(layers=4), second=True)
        for window in (first, second):
            window.viewer.drawing_layer.add_record(
                {"kind": "distance", "points": [[105.0, 60.0], [117.0, 60.0]], "layer": 2}
            )

        def layers() -> list[int]:
            return [
                int(window.viewer.drawing_layer.records()[0]["layer"]) for window in (first, second)
            ]

        with patch.object(QInputDialog, "getText", return_value=("0-0", True)):
            self.window.remove_active_images()
        QApplication.processEvents()
        self.assertEqual(layers(), [1, 1])
        self.window.flip_active_stack()
        QApplication.processEvents()
        self.assertEqual(layers(), [1, 1])  # of three: the middle one stays
        with patch.object(QInputDialog, "getText", return_value=("1-1", True)):
            self.window._set_active_window(item_id)
            first.set_frame(1)
            self.window.remove_active_images()
        QApplication.processEvents()
        self.assertEqual([len(w.viewer.drawing_layer.records()) for w in (first, second)], [0, 0])

    def test_arrows_follow_the_chunk_of_a_4d_map_of_angles(self) -> None:
        angles = np.empty((2, 1, 12, 12))
        angles[0], angles[1] = 30.0, 80.0
        four = self.window.experiment.add_stack(ImageStack(angles, name="angles"))
        four.full_stack.data_array.attrs["units"] = "deg"
        other = self.window.experiment.add_stack(ImageStack(np.ones((1, 12, 12)), name="amp"))
        self.window.display_experiment_item(other.item_id)
        window = self.window.stack_display_windows[other.item_id]
        with patch.object(self.window, "_refresh_arrow_maps") as refreshed:
            self.window.set_item_chunk(four.item_id, 1)
        refreshed.assert_called_once_with({four.item_id})
        self.assertIsNotNone(window)


class AxesChangeTests(unittest.TestCase):
    def test_what_a_new_image_means_for_places_on_the_old_one(self) -> None:
        before = image()
        self.assertIsNone(image_axes_change(before, before.copy(deep=True)))
        scaled = before.with_linear_axis_ranges(x_range=(0.0, 59.0))
        old, new = image_axes_change(before, scaled)
        self.assertEqual((old[0][34], new[0][34]), (117.0, 34.0))
        # The same axis values turned around with the same data: SetScale.
        turned_axis = ImageStack.from_xarray(
            before.data_array.assign_coords(x=("x", before.x_coords[::-1].copy())), name="t"
        )
        old, new = image_axes_change(before, turned_axis)
        self.assertEqual(float(new[0][0]), float(before.x_coords[-1]))
        # Data and axis turned around together: Reverse, nothing moves.
        reversed_both = ImageStack.from_xarray(
            before.data_array.isel(x=slice(None, None, -1)).copy(deep=True), name="r"
        )
        self.assertIsNone(image_axes_change(before, reversed_both))
        smaller = ImageStack(np.zeros((1, 20, 30)), name="s")
        self.assertIsNone(image_axes_change(before, smaller)[1])


class CompositeTests(MainWindowTestCase):
    def test_a_composite_whose_map_is_gone_takes_its_own_layer_not_a_namesake(self) -> None:
        window = self.window
        window._suppress_close_save_prompt = True
        rng = np.random.default_rng(5)
        run1, run2 = window.experiment.create_folder("run1"), window.experiment.create_folder("run2")
        other = np.zeros((1, 20, 30))
        other[0, :, :15] = 1.0
        iron = window.add_stack_to_experiment(ImageStack(rng.random((1, 20, 30)), name="Fe"), run1.folder_id)
        cobalt = window.add_stack_to_experiment(ImageStack(rng.random((1, 20, 30)), name="Co"), run1.folder_id)
        window.add_stack_to_experiment(ImageStack(other, name="Fe"), run2.folder_id)
        window.show_rgb_composite([iron, cobalt])
        composite = window.rgb_composite_window
        composite.set_mode("rgb")
        composite.set_levels(0, 0.0, 1.0)
        composite.set_levels(1, 0.0, 1.0)
        composite.refresh()
        shown = composite.composite_rgb().copy()
        saved = composite.save_composite()
        window.experiment.remove(iron)
        window._refresh_browser()
        window.show_rgb_composite([saved.item_id])
        QApplication.processEvents()
        item, layer, _image = composite._channel_image(0)
        self.assertEqual((item.item_id, layer), (saved.item_id, 0))
        np.testing.assert_array_equal(composite.composite_rgb(), shown)

    def test_a_class_map_takes_no_namesake_of_a_map_that_is_gone(self) -> None:
        window = self.window
        window._suppress_close_save_prompt = True

        def step(name: str, count: int) -> ImageStack:  # 9 in the first columns, else 1
            row = np.where(np.arange(30) < count, 9.0, 1.0)
            return ImageStack(np.tile(row, (1, 20, 1)), name=name)

        run1, run2 = (window.experiment.create_folder(name) for name in ("run1", "run2"))
        iron = window.add_stack_to_experiment(step("Fe", 10), run1.folder_id)
        cobalt = window.add_stack_to_experiment(step("Co", 20), run1.folder_id)
        window.add_stack_to_experiment(step("Fe", 25), run2.folder_id)
        window.show_rgb_composite([iron, cobalt])
        composite = window.rgb_composite_window
        for index in (0, 1):
            composite.set_threshold(index, 5.0)
        saved = composite.save_class_map()

        # Renamed and moved, a map is still found by its id.
        window.experiment.rename_item(iron, "iron")
        window.experiment.move_item(iron, run2.folder_id)
        window.show_rgb_composite([saved.item_id])
        self.assertEqual(composite.channel_ids(), [iron, cobalt, ""])
        self.assertTrue(composite.lbl_error.isHidden())

        window.experiment.remove(iron)
        window._refresh_browser()
        window.show_rgb_composite([saved.item_id])
        QApplication.processEvents()
        self.assertEqual(composite.channel_ids(), ["", cobalt, ""])
        composite.refresh()  # as when the window comes to the front
        self.assertIn("run1/Fe", composite.lbl_error.text())
        self.assertFalse(composite.lbl_error.isHidden())

        # Added again, in another folder: it gives the classes, so it is it.
        again = window.add_stack_to_experiment(step("Fe", 10))
        window.show_rgb_composite([saved.item_id])
        self.assertEqual(composite.channel_ids(), [again, cobalt, ""])
        self.assertTrue(composite.lbl_error.isHidden())
        np.testing.assert_array_equal(composite.class_codes()[0, [5, 15, 25]], [3, 2, 0])

    def test_a_map_of_float64_added_again_is_found_by_its_name(self) -> None:
        # The composite keeps its maps as float32: compared as float64 no
        # map of float64 was ever the same.
        window = self.window
        window._suppress_close_save_prompt = True
        rng = np.random.default_rng(6)
        values = rng.random((1, 20, 30))
        iron = window.add_stack_to_experiment(ImageStack(values.copy(), name="Fe"))
        cobalt = window.add_stack_to_experiment(ImageStack(rng.random((1, 20, 30)), name="Co"))
        window.show_rgb_composite([iron, cobalt])
        composite = window.rgb_composite_window
        composite.set_mode("rgb")
        composite.refresh()
        saved = composite.save_composite()
        window.experiment.remove(iron)
        again = window.add_stack_to_experiment(ImageStack(values.copy(), name="Fe"))
        window._refresh_browser()
        window.show_rgb_composite([saved.item_id])
        QApplication.processEvents()
        self.assertEqual(composite._channel_image(0)[0].item_id, again)

    def test_a_threshold_of_huge_values_raises_nothing(self) -> None:
        from pyathina.rgb_composite import otsu_threshold

        image = np.full((16, 16), 1.0e30)
        image[:8] = np.nextafter(1.0e30, 2.0e30)
        self.assertTrue(np.isfinite(otsu_threshold(image)))


class ReopenTests(MainWindowTestCase):
    def test_the_window_that_was_active_is_active_after_open(self) -> None:
        import tempfile
        from pathlib import Path

        window = self.window
        window._suppress_close_save_prompt = True
        ids = [
            window.add_stack_to_experiment(ImageStack(np.full((2, 8, 9), float(number)), name=name))
            for number, name in enumerate("ABC")
        ]
        displays = [window.display_experiment_item(item_id) for item_id in ids]
        QTest.qWait(50)
        window._set_active_window(ids[0], displays[0])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "e.h5"
        window.save_experiment_file(path)
        window.open_experiment_file(path, confirm_unsaved=False)
        QTest.qWait(100)
        self.assertEqual(window.experiment.get(window.active_window_id).name, "A")
        self.assertFalse(window._experiment_has_unsaved_changes())


class CommandLineTests(unittest.TestCase):
    def test_wrong_values_end_in_a_line_not_a_traceback(self) -> None:
        import contextlib
        import io
        import tempfile
        from pathlib import Path

        from pyathina import batch_align, cli
        from pyathina.experiment import Experiment
        from pyathina.project_io import save_experiment_hdf5

        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiment()
            experiment.add_stack(ImageStack(np.ones((4, 6, 7)), name="image"))
            path = Path(folder) / "e.h5"
            save_experiment_hdf5(experiment, path)
            for parameter in ("indices=[7]", "indices=2"):
                said = io.StringIO()
                with contextlib.redirect_stderr(said):
                    code = cli.main(["apply", str(path), "select_layers", "image", "--param", parameter])
                self.assertNotEqual(code, 0)
                self.assertIn("pyathina cli: error:", said.getvalue())
            four = Path(folder) / "four.npy"
            np.save(four, np.ones((2, 3, 6, 7), dtype=np.float32))
            said = io.StringIO()
            with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
                batch_align.main([str(four), str(Path(folder) / "out.npy")])
            self.assertIn("4D", said.getvalue())


class ScriptAxesTests(MainWindowTestCase):
    def test_axes_under_other_names_keep_their_coordinates(self) -> None:
        data = xr.DataArray(
            np.arange(60.0).reshape(3, 4, 5),
            dims=("energy", "row", "col"),
            coords={
                "energy": ("energy", [700.0, 705.0, 710.0], {"units": "eV"}),
                "row": ("row", 0.1 * np.arange(4), {"units": "µm"}),
                "col": ("col", 2.0 + 0.1 * np.arange(5), {"units": "µm"}),
            },
        )
        item = self.window.script_session.add(data, name="named")
        stack = item.stack
        self.assertEqual(stack.z_coords.tolist(), [700.0, 705.0, 710.0])
        np.testing.assert_allclose(stack.x_coords, 2.0 + 0.1 * np.arange(5))
        np.testing.assert_allclose(stack.y_coords, 0.1 * np.arange(4))
        self.assertEqual((stack.axis_units("z"), stack.axis_units("x")), ("eV", "µm"))
        np.testing.assert_array_equal(stack.data, data.values)

    def test_axes_with_labels_that_are_no_numbers_are_taken_by_place(self) -> None:
        data = xr.DataArray(
            np.arange(40.0).reshape(2, 4, 5),
            dims=("pol", "y", "x"),
            coords={"pol": ["cp", "cm"]},
        )
        item = self.window.script_session.add(data, name="pols")
        np.testing.assert_array_equal(item.stack.data, data.values)

    def test_two_changes_before_the_window_hears_of_either(self) -> None:
        session = self.window.script_session
        item = self.window.experiment.add_stack(image("twice"))
        heard, session._changed = session._changed, lambda _item: None
        try:
            for factor in (1000.0, 2.0):
                stack = self.window.experiment.get(item.item_id).full_stack
                session.replace(item.item_id, stack.data_array.assign_coords(x=stack.x_coords * factor))
        finally:
            session._changed = heard
        old, new = session.axes_before.pop(item.item_id)
        self.assertEqual((float(old[0][34]), float(new[0][34])), (117.0, 234000.0))

    def test_two_brackets_on_an_integer_wave_are_refused_not_lost(self) -> None:
        from pyathina.wave_console import Wave

        wave = Wave(xr.DataArray(np.ones((2, 3, 4), dtype=np.uint16), dims=("z", "y", "x")), name="w")
        # The wave turns to floating point for the value (as Igor's are): a
        # part cannot do that for the whole.
        with self.assertRaisesRegex(TypeError, "one"):
            wave[0][0][0] = 42
        self.assertEqual(int(wave.xr.values[0, 0, 0]), 1)
        wave[0, 0, 1] = 7.5  # all indices in one
        self.assertEqual(float(wave.xr.values[0, 0, 1]), 7.5)
        real = Wave(xr.DataArray(np.ones((2, 3, 4)), dims=("z", "y", "x")), name="r")
        real[0][0][0] = 42  # shares the values: written in place
        self.assertEqual(float(real.xr.values[0, 0, 0]), 42.0)


if __name__ == "__main__":
    unittest.main()
