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
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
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
    wheel_values,
)
from pyathina.drawing import DRAWING_METADATA_KEY, WheelPreview, ask_wheel_range, normalize_record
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


class CameraFrameTests(unittest.TestCase):
    """Lab angles on an image as the camera took it: mirrored, then turned
    by FoVRot, so a value φ lies along FoVRot − φ."""

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_values_and_directions(self) -> None:
        directions = np.array([-13.0, -58.0, 32.0, 167.0, 77.0])
        np.testing.assert_allclose(
            direction_values(directions, -90.0, 90.0, "camera", -13.0),
            [0.0, 45.0, -45.0, 0.0, -90.0],
        )
        np.testing.assert_allclose(
            direction_values(directions, -90.0, 90.0), wheel_values(directions, -90.0, 90.0)
        )
        for value in (0.0, 45.0, -45.0, 30.0):
            direction = value_directions(value, "camera", -13.0)
            self.assertAlmostEqual(
                float(direction_values(np.array([direction]), -90.0, 90.0, "camera", -13.0)[0]), value
            )
        self.assertEqual(value_directions(30.0), 30.0)

    def test_the_picture_is_mirrored_and_turned(self) -> None:
        def colors(values):  # red: the value, from -90 (0) to 90 (180)
            values = np.asarray(values)
            return np.stack(
                [np.round(values + 90.0), np.zeros_like(values), np.zeros_like(values)],
                axis=-1,
            ).astype(np.uint8)

        image = render_wheel(10.0, -90.0, 90.0, colors, "camera", -13.0)
        n = image.width()
        for direction in (-13.0, 32.0, -58.0, 120.0):
            angle = np.radians(direction)
            x = int(n / 2 + 0.8 * n / 2 * np.cos(angle))
            y = int(n / 2 - 0.8 * n / 2 * np.sin(angle))
            value = float(direction_values(np.array([direction]), -90.0, 90.0, "camera", -13.0)[0])
            self.assertAlmostEqual(image.pixelColor(x, y).red(), value + 90.0, delta=3, msg=direction)

    def test_records_keep_the_frame(self) -> None:
        wheel = {"kind": "colorwheel", "points": [[0.0, 0.0]], "first": -90, "last": 90}
        record = normalize_record(dict(wheel, frame="camera", fov_rotation=-13))
        self.assertEqual((record["frame"], record["fov_rotation"]), ("camera", -13.0))
        record = normalize_record(dict(wheel, frame="sideways", fov_rotation="x"))
        self.assertEqual((record["frame"], record["fov_rotation"]), ("image", 0.0))
        self.assertEqual(normalize_record(wheel)["frame"], "image")  # saved before 1.25

    def test_dialog_from_metadata(self) -> None:
        seen = {}

        def run(dialog):
            preview = dialog.findChild(WheelPreview)
            seen["before"] = preview.wheel()
            [metadata] = [b for b in dialog.findChildren(QPushButton) if b.text() == "From metadata"]
            seen["enabled"] = metadata.isEnabled()
            metadata.click()
            seen["after"] = preview.wheel()
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        with patch.object(QDialog, "exec", new=run):
            answer = ask_wheel_range(None, -90.0, 90.0, "image", 0.0, {"metadata_fov": -13.0})
        self.assertEqual(answer, (-90.0, 90.0, "camera", -13.0))
        self.assertEqual(seen["before"], (-90.0, 90.0, "image", 0.0))
        self.assertTrue(seen["enabled"])
        self.assertEqual(seen["after"], (-90.0, 90.0, "camera", -13.0))

        def no_metadata(dialog):
            [metadata] = [b for b in dialog.findChildren(QPushButton) if b.text() == "From metadata"]
            seen["no metadata"] = metadata.isEnabled()
            radios = {r.text().split(":")[0]: r for r in dialog.findChildren(QRadioButton)}
            radios["Image frame"].setChecked(True)
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        with patch.object(QDialog, "exec", new=no_metadata):
            answer = ask_wheel_range(None, 0.0, 360.0, "camera", 5.0, {})
        self.assertFalse(seen["no metadata"])
        self.assertEqual(answer, (0.0, 360.0, "image", 5.0))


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

    def test_camera_frame_with_fov_rotation_from_the_metadata(self) -> None:
        self.assertIsNone(self.layer.metadata_fov_rotation())  # none in this dataset
        item = self.window.experiment.get(self.item_id)
        item.stack.data_array.attrs["FOV Rotation"] = -13.0
        self.assertEqual(self.layer.metadata_fov_rotation(), -13.0)
        if not self.layer.is_active():
            self.window.run_command("drawing_tools")
        asked = {}

        def run(dialog):
            preview = dialog.findChild(WheelPreview)
            asked["start"] = preview.wheel()  # FoVRot ready, image frame still
            [metadata] = [b for b in dialog.findChildren(QPushButton) if b.text() == "From metadata"]
            metadata.click()
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        with patch.object(QDialog, "exec", new=run):
            self.window.drawing_palette.btn_add_color_wheel.click()
        self.assertEqual(asked["start"], (-90.0, 90.0, "image", -13.0))
        [wheel] = self.wheels()
        self.assertEqual((wheel["frame"], wheel["fov_rotation"]), ("camera", -13.0))
        saved = item.stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual((saved[0]["frame"], saved[0]["fov_rotation"]), ("camera", -13.0))
        # The picture in the window: the color of 0° at -13°, not at 0°.
        image = self.layer.wheel_image(wheel)
        plain = self.layer.wheel_image(dict(wheel, frame="image"))
        self.assertNotEqual(image.pixelColor(image.width() - 3, image.height() // 2),
                            plain.pixelColor(plain.width() - 3, plain.height() // 2))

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

    def test_bad_values_keep_the_dialog_open(self) -> None:
        with patch.object(QMessageBox, "warning") as warning:
            self._add("90", "-90")
        warning.assert_called_once()
        self.assertEqual(self.wheels(), [])


if __name__ == "__main__":
    unittest.main()
