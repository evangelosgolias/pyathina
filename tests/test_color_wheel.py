"""The color wheel: a cyclic colormap folded around a circle."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
)

from pyathina.color_wheel import (
    WHEEL_RADIUS,
    check_wheel_range,
    direction_values,
    lut_colors,
    render_wheel,
    value_directions,
    wheel_turn,
    wheel_values,
)
from pyathina.drawing import DRAWING_METADATA_KEY, WheelPreview, ask_wheel_range, normalize_record
from pyathina.figure_export import FigureSettings, qimage_rgb_array, write_figure
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class WheelValueTests(unittest.TestCase):
    def test_each_direction_shows_its_own_angle(self) -> None:
        directions = np.array([0.0, 45.0, -45.0, 180.0, 135.0])
        np.testing.assert_allclose(
            wheel_values(directions, -90.0, 90.0),
            [0.0, 45.0, -45.0, 0.0, -45.0],
        )
        # An axis: up and down (90° and -90°) are one direction.
        self.assertAlmostEqual(
            float(wheel_values(np.array([90.0]), -90.0, 90.0)[0]),
            float(wheel_values(np.array([-90.0]), -90.0, 90.0)[0]),
        )
        np.testing.assert_allclose(
            wheel_values(np.array([-10.0, 190.0]), 0.0, 360.0),
            [350.0, 190.0],
        )

    def test_range_must_be_one_turn_at_most(self) -> None:
        check_wheel_range(-90, 90)
        check_wheel_range(0, 360)
        for first, last in ((90, -90), (0, 0), (0, 400), (0, float("nan"))):
            with self.assertRaises(ValueError):
                check_wheel_range(first, last)


def _answer(first: str, last: str):
    """Stand-in for QDialog.exec: type the values and press OK."""

    def run(dialog):
        dialog.findChild(QLineEdit, "wheel_first").setText(first)
        dialog.findChild(QLineEdit, "wheel_last").setText(last)
        dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        ).click()
        return dialog.result()

    return run


class RotationTests(unittest.TestCase):
    """The wheel's rotation (the user, 2026-12-12: "let the colorwheel
    rotation option, just rename it to 'Colorwheel rotation'. Remove the lab
    frame options"), and the mirrored wheels athina 1.25 to 1.33 saved."""

    WHEEL = {"kind": "colorwheel", "points": [[0.0, 0.0]], "first": -90, "last": 90}

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_values_and_directions(self) -> None:
        # Turned by 20°: the value 0 shows at 20°, 45 at 65°, 80 at 100°.
        directions = np.array([20.0, 65.0, 100.0, 200.0, -25.0])
        np.testing.assert_allclose(
            direction_values(directions, -90.0, 90.0, 20.0), [0.0, 45.0, 80.0, 0.0, -45.0]
        )
        # Mirrored, by −13°: a value φ lies along −13° − φ.
        directions = np.array([-13.0, -58.0, 32.0, 167.0, 77.0])
        np.testing.assert_allclose(
            direction_values(directions, -90.0, 90.0, -13.0, True),
            [0.0, 45.0, -45.0, 0.0, -90.0],
        )
        np.testing.assert_allclose(
            direction_values(directions, -90.0, 90.0), wheel_values(directions, -90.0, 90.0)
        )
        for turn in ((20.0, False), (-13.0, True)):
            for value in (0.0, 45.0, -45.0, 30.0):
                direction = value_directions(value, *turn)
                self.assertAlmostEqual(
                    float(direction_values(np.array([direction]), -90.0, 90.0, *turn)[0]), value
                )
        self.assertEqual(value_directions(30.0), 30.0)

    def test_the_picture_is_turned(self) -> None:
        def colors(values):  # red: the value, from -90 (0) to 90 (180)
            values = np.asarray(values)
            return np.stack(
                [np.round(values + 90.0), np.zeros_like(values), np.zeros_like(values)],
                axis=-1,
            ).astype(np.uint8)

        for turn, wanted in (((20.0, False), {20.0: 0.0, 65.0: 45.0, -10.0: -30.0}),
                             ((-13.0, True), {-13.0: 0.0, 32.0: -45.0, -58.0: 45.0})):
            image = render_wheel(10.0, -90.0, 90.0, colors, *turn)
            n = image.width()
            for direction, value in wanted.items():
                angle = np.radians(direction)
                x = int(n / 2 + 0.8 * n / 2 * np.cos(angle))
                y = int(n / 2 - 0.8 * n / 2 * np.sin(angle))
                self.assertAlmostEqual(image.pixelColor(x, y).red(), value + 90.0, delta=3, msg=(turn, direction))

    def test_saved_wheels(self) -> None:
        self.assertEqual(wheel_turn(normalize_record(dict(self.WHEEL, rotation=20))), (20.0, False))
        self.assertEqual(wheel_turn(normalize_record(dict(self.WHEEL, rotation="x"))), (0.0, False))
        self.assertEqual(wheel_turn(normalize_record(self.WHEEL)), (0.0, False))  # before 1.25
        # Of 1.25 to 1.33: mirrored for the camera's image, drawn as before…
        camera = dict(self.WHEEL, frame="camera", fov_rotation=-13.0)
        self.assertEqual(wheel_turn(normalize_record(camera)), (-13.0, True))
        # … and those of the image frame, which kept an unused FoVRot.
        image = dict(self.WHEEL, frame="image", fov_rotation=-13.0)
        self.assertEqual(wheel_turn(normalize_record(image)), (0.0, False))
        self.assertEqual(wheel_turn(normalize_record(dict(camera, frame="sideways"))), (0.0, False))

    def test_the_dialog_asks_for_one_rotation(self) -> None:
        seen = {}

        def run(dialog, rotation=20.0):
            preview = dialog.findChild(WheelPreview)
            seen["labels"] = [label.text() for label in dialog.findChildren(QLabel)]
            seen["others"] = dialog.findChildren(QRadioButton) + dialog.findChildren(QCheckBox)
            seen["buttons"] = {button.text().replace("&", "") for button in dialog.findChildren(QPushButton)}
            spin = dialog.findChild(QDoubleSpinBox, "wheel_rotation")
            seen["before"] = (spin.value(), preview.wheel())
            spin.setValue(rotation)
            seen["after"] = preview.wheel()
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        with patch.object(QDialog, "exec", new=run):
            answer = ask_wheel_range(None, -90.0, 90.0)
        self.assertEqual(answer, (-90.0, 90.0, 20.0))
        self.assertEqual(seen["before"], (0.0, (-90.0, 90.0, 0.0, False)))
        self.assertEqual(seen["after"], (-90.0, 90.0, 20.0, False))
        self.assertIn("Colorwheel rotation:", seen["labels"])
        self.assertEqual(seen["others"], [])
        self.assertEqual(seen["buttons"], {"OK", "Cancel"})
        words = " ".join(seen["labels"])
        for gone in ("FoVRot", "lab", "Directions", "camera", "mirrored"):
            self.assertNotIn(gone, words)
        # A mirrored wheel of an earlier athina says what it is.
        with patch.object(QDialog, "exec", new=run):
            self.assertEqual(ask_wheel_range(None, 0.0, 360.0, -13.0, {"mirrored": True}), (0.0, 360.0, 20.0))
        self.assertEqual(seen["before"], (-13.0, (0.0, 360.0, -13.0, True)))
        self.assertIn("mirrored", " ".join(seen["labels"]))


class RenderTests(unittest.TestCase):
    def test_wheel_picture_is_round_with_each_direction_in_its_color(
        self,
    ) -> None:
        def colors(values):  # red: the value, from -90 (0) to 90 (180)
            values = np.asarray(values)
            return np.stack(
                [np.round(values + 90.0), np.zeros_like(values), np.zeros_like(values)],
                axis=-1,
            ).astype(np.uint8)

        image = render_wheel(10.0, -90.0, 90.0, colors)
        n = image.width()
        self.assertEqual((n, image.height()), (80, 80))  # 4x sharper
        self.assertEqual(image.pixelColor(0, 0).alpha(), 0)  # outside
        right = image.pixelColor(n - 3, n // 2)  # 0°: the value 0
        self.assertEqual(right.alpha(), 255)
        self.assertAlmostEqual(right.red(), 90, delta=2)
        upper_right = image.pixelColor(int(n * 0.8), int(n * 0.2))  # 45°
        self.assertAlmostEqual(upper_right.red(), 135, delta=2)

    def test_without_an_image_the_wheel_is_gray(self) -> None:
        rgb = lut_colors(None, np.array([-90.0, 0.0, 90.0]))
        np.testing.assert_array_equal(rgb[:, 0], rgb[:, 1])
        self.assertEqual((rgb[0, 0], rgb[-1, 0]), (0, 255))


class ColorWheelWindowTests(MainWindowTestCase):
    """The color wheel as a drawing object in an image window."""

    def setUp(self) -> None:
        super().setUp()
        data = np.linspace(-90.0, 90.0, 40 * 60).reshape(1, 40, 60)
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="angles")
        )
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.layer = self.display.viewer.drawing_layer
        self.app.processEvents()

    def _add(self, first: str, last: str) -> None:
        """Add a wheel with the drawing tools' Color wheel… button."""
        if not self.layer.is_active():
            self.window.run_command("drawing_tools")
        with patch.object(QDialog, "exec", new=_answer(first, last)):
            self.window.drawing_palette.btn_add_color_wheel.click()

    def wheels(self) -> list[dict]:
        return [r for r in self.layer.records() if r["kind"] == "colorwheel"]

    def typed(self, rotation: float, seen: dict | None = None):
        """Stand-in for QDialog.exec: type the rotation and press OK."""

        def run(dialog):
            spin = dialog.findChild(QDoubleSpinBox, "wheel_rotation")
            if seen is not None:
                seen["start"] = spin.value()
                seen["notes"] = [label.text() for label in dialog.findChildren(QLabel, "wheel_note")]
            spin.setValue(rotation)
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        return patch.object(QDialog, "exec", new=run)

    def test_the_rotation_of_a_wheel_in_the_window(self) -> None:
        # No FoVRot of the metadata comes in.
        item = self.window.experiment.get(self.item_id)
        item.stack.data_array.attrs["FOV Rotation"] = -13.0
        self.window.run_command("drawing_tools")
        seen = {}
        with self.typed(20.0, seen):
            self.window.drawing_palette.btn_add_color_wheel.click()
        self.assertEqual(seen, {"start": 0.0, "notes": []})
        [wheel] = self.wheels()
        self.assertEqual(wheel["rotation"], 20.0)
        saved = item.stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual(wheel_turn(saved[0]), (20.0, False))
        # The picture in the window: the color of 0° at 20°, not at 0°.
        image = self.layer.wheel_image(wheel)
        plain = self.layer.wheel_image(dict(wheel, rotation=0.0))
        right = (image.width() - 3, image.height() // 2)
        self.assertNotEqual(image.pixelColor(*right), plain.pixelColor(*right))
        # Edit color wheel… starts with it; the next wheel too.
        with self.typed(5.0, seen):
            self.layer.edit_object(wheel["id"])
        self.assertEqual(seen["start"], 20.0)
        self.assertEqual(self.wheels()[0]["rotation"], 5.0)
        with self.typed(0.0, seen):
            self.window.drawing_palette.btn_add_color_wheel.click()
        self.assertEqual(seen["start"], 5.0)

    def test_a_mirrored_wheel_of_an_earlier_athina(self) -> None:
        self.layer.add_record({
            "id": "old", "kind": "colorwheel", "pin": "window", "points": [[0.97, 0.035]],
            "anchor": [1.0, 0.0], "first": -90.0, "last": 90.0, "frame": "camera", "fov_rotation": -13.0,
        })
        self.assertEqual(self.layer.color_wheel_turn(), (-13.0, True))
        seen = {}
        with self.typed(30.0, seen):
            self.layer.edit_object("old")
        self.assertEqual(seen["start"], -13.0)
        self.assertIn("mirrored", seen["notes"][0])
        self.assertEqual(self.layer.color_wheel_turn(), (30.0, True))  # still mirrored
        # A new wheel is not.
        with self.typed(0.0, seen):
            self.layer.add_color_wheel()
        self.assertEqual((seen["start"], seen["notes"]), (0.0, []))
        self.assertEqual(self.layer.color_wheel_turn(), (0.0, False))

    def test_add_saves_and_delete_removes_the_wheel(self) -> None:
        self._add("-90", "90")
        [wheel] = self.wheels()
        self.assertEqual((wheel["first"], wheel["last"]), (-90.0, 90.0))
        saved = self.window.experiment.get(
            self.item_id
        ).stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual([r["kind"] for r in saved], ["colorwheel"])
        # Reopening the dataset brings it back.
        self.layer.set_records([])
        self.display.load_drawing()
        self.assertEqual(len(self.wheels()), 1)
        # Selected and deleted, it is gone from the dataset too.
        self.layer.select([wheel["id"]])
        self.layer.delete_selected()
        self.assertNotIn(
            DRAWING_METADATA_KEY,
            self.window.experiment.get(self.item_id).stack.data_array.attrs,
        )

    def second_window(self):
        """Open the image in a second window."""
        second = self.window.display_experiment_item(self.item_id)
        self.app.processEvents()
        return second

    @staticmethod
    def ids(layer) -> list[str]:
        return [record["id"] for record in layer.records()]

    def test_a_second_window_of_the_image_has_its_own_drawing(self) -> None:
        # The bug: a wheel added in one window showed in every window of the
        # image, and deleting it in one deleted it in all.
        self._add("-90", "90")
        [wheel] = self.wheels()
        second = self.second_window()
        other = second.viewer.drawing_layer
        self.assertTrue(self.display.shows_image_drawing)
        self.assertFalse(second.shows_image_drawing)
        self.assertEqual(other.records(), [])  # it starts empty
        other.add_record({
            "id": "w2", "kind": "colorwheel", "pin": "window",
            "points": [[0.97, 0.035]], "anchor": [1.0, 0.0],
            "first": 0.0, "last": 180.0,
        })
        attrs = self.window.experiment.get(self.item_id).stack.data_array.attrs
        # The image keeps only the first window's wheel.
        self.assertEqual([r["id"] for r in attrs[DRAWING_METADATA_KEY]], [wheel["id"]])
        self.assertEqual(self.ids(self.layer), [wheel["id"]])
        self.assertTrue(self.window._experiment_layout_dirty)  # to be saved
        # Deleting either wheel leaves the other window's alone.
        self.layer.select([wheel["id"]])
        self.layer.delete_selected()
        self.assertEqual(self.wheels(), [])
        self.assertNotIn(DRAWING_METADATA_KEY, attrs)
        self.assertEqual(self.ids(other), ["w2"])
        self.layer.undo()
        other.select(["w2"])
        other.delete_selected()
        self.assertEqual(other.records(), [])
        self.assertEqual(self.ids(self.layer), [wheel["id"]])
        self.assertEqual([r["id"] for r in attrs[DRAWING_METADATA_KEY]], [wheel["id"]])

    def test_the_image_drawing_goes_to_the_next_window_opened(self) -> None:
        self._add("-90", "90")
        second = self.second_window()
        second.viewer.drawing_layer.add_record(
            {"id": "t2", "kind": "text", "points": [[5.0, 5.0]], "text": "second"}
        )
        self.display.close()
        self.app.processEvents()
        # The second window keeps its own drawing.
        self.assertEqual(self.ids(second.viewer.drawing_layer), ["t2"])
        self.assertFalse(second.shows_image_drawing)
        # The next window opened is the one that shows the image's drawing.
        third = self.window.display_experiment_item(self.item_id)
        self.assertTrue(third.shows_image_drawing)
        self.assertEqual(
            [r["kind"] for r in third.viewer.drawing_layer.records()], ["colorwheel"]
        )

    def test_the_experiment_keeps_each_window_with_its_drawing(self) -> None:
        self._add("-90", "90")
        [wheel] = self.wheels()
        second = self.second_window()
        second.viewer.drawing_layer.add_record(
            {"id": "t2", "kind": "text", "points": [[5.0, 5.0]], "text": "second"}
        )
        display_id = second.display_id
        self.window._suppress_close_save_prompt = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windows.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window.create_new_experiment()
                self.assertEqual(self.window._stack_displays_for_item(self.item_id), [])
                self.assertTrue(self.window.open_experiment_file(path))
        self.app.processEvents()
        first = self.window.stack_display_windows[self.item_id]
        restored = self.window.additional_stack_display_windows[display_id]
        self.assertTrue(first.shows_image_drawing)
        self.assertEqual(self.ids(first.viewer.drawing_layer), [wheel["id"]])
        self.assertFalse(restored.shows_image_drawing)
        self.assertEqual(self.ids(restored.viewer.drawing_layer), ["t2"])

    def test_a_copy_and_a_file_made_at_once_have_the_new_colors(self) -> None:
        self._add("-90", "90")
        hist = self.display.viewer.hist
        hist.gradient.loadPreset("viridis")
        hist.setLevels(-90.0, 90.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)

        def pictures() -> list[bytes]:
            path = folder / "wheel.png"
            write_figure(self.display.viewer, path, FigureSettings("PNG", 300, 300, True, 150.0, 8.0, False))
            images = [self.display._render_displayed_image(600), QImage(str(path))]
            return [np.asarray(qimage_rgb_array(image)).tobytes() for image in images]

        self.layer._wheel_timer.setInterval(10**6)  # the colors never settle by themselves
        pictures()
        hist.setLevels(-180.0, 180.0)
        self.assertTrue(self.layer._wheel_timer.isActive())
        at_once = pictures()
        self.layer._wheel_timer.stop()
        self.layer._repaint_wheels()
        for name, first, later in zip(("copy", "file"), at_once, pictures()):
            self.assertTrue(first == later, name)

    def test_wheel_uses_the_image_colors(self) -> None:
        self._add("-90", "90")
        viewer = self.display.viewer
        viewer.hist.setLevels(-90.0, 90.0)
        values = np.array([-90.0, 0.0, 45.0])
        lut = viewer.hist.getLookupTable(n=512, alpha=False)
        expected = np.asarray(lut)[
            np.minimum(((values + 90.0) / 180.0 * 512).astype(int), 511), :3
        ]
        np.testing.assert_array_equal(lut_colors(viewer.hist, values), expected)
        # A new colormap repaints the wheel in its colors (on screen once
        # the colors settle: dragging the levels changes them many times).
        [wheel] = self.wheels()
        before = self.layer.wheel_image(wheel)
        viewer.hist.gradient.loadPreset("viridis")
        self.assertIs(self.layer.wheel_image(wheel, settled=False), before)
        after = self.layer.wheel_image(wheel)
        self.assertIsNot(after, before)
        self.layer._wheel_timer.timeout.emit()
        self.assertIsNot(self.layer.wheel_image(wheel, settled=False), before)
        n = after.width()
        self.assertNotEqual(
            before.pixelColor(n - 3, n // 2), after.pixelColor(n - 3, n // 2)
        )
        lut = viewer.hist.getLookupTable(n=512, alpha=False)
        r, g, b = np.asarray(lut)[256, :3]
        color = after.pixelColor(n - 3, n // 2)  # 0°: the value 0
        for got, want in ((color.red(), r), (color.green(), g), (color.blue(), b)):
            self.assertAlmostEqual(got, int(want), delta=3)

    def test_wheel_keeps_its_size_and_corner_when_zooming(self) -> None:
        self._add("-90", "90")
        viewer = self.display.viewer
        [wheel] = self.wheels()
        item = self.layer.item(wheel["id"])
        before = item.outline_rect()
        self.assertEqual(before.width(), 2 * WHEEL_RADIUS)
        viewer.plot.vb.setRange(
            xRange=(10.0, 20.0), yRange=(5.0, 30.0), padding=0.0
        )
        self.app.processEvents()
        after = item.outline_rect()
        for a, b in (
            (before.left(), after.left()),
            (before.top(), after.top()),
            (before.width(), after.width()),
            (before.height(), after.height()),
        ):
            self.assertAlmostEqual(a, b, delta=1.0)
        area = viewer.plot.vb.boundingRect()
        self.assertLess(area.right() - after.right(), 30.0)
        self.assertLess(after.top() - area.top(), 30.0)

    def test_new_wheel_goes_on_the_image_when_it_does_not_fill_the_view(
        self,
    ) -> None:
        viewer = self.display.viewer
        # Zoomed out: empty space around the image.
        viewer.plot.vb.setRange(
            xRange=(-60.0, 120.0), yRange=(-60.0, 100.0), padding=0.0
        )
        self.app.processEvents()
        self._add("-90", "90")
        [wheel] = self.wheels()
        rect = self.layer.item(wheel["id"]).outline_rect()
        image = viewer.plot.vb.mapRectFromItem(
            viewer.image_item, viewer.image_item.boundingRect()
        )
        self.assertTrue(image.contains(rect.adjusted(1, 1, -1, -1)))

    def test_values_with_a_decimal_comma(self) -> None:
        with patch.object(QMessageBox, "warning") as warning:
            self._add("-1,5", "1,5")
        warning.assert_not_called()
        [wheel] = self.wheels()
        self.assertEqual((wheel["first"], wheel["last"]), (-1.5, 1.5))

    def test_bad_values_keep_the_dialog_open(self) -> None:
        with patch.object(QMessageBox, "warning") as warning:
            self._add("90", "-90")
        warning.assert_called_once()
        self.assertEqual(self.wheels(), [])


if __name__ == "__main__":
    unittest.main()
