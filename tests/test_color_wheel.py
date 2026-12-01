"""The color wheel: a cyclic colormap folded around a circle."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QMessageBox,
)

from pyathina.app import MainWindow
from pyathina.color_wheel import WHEEL_RADIUS, check_wheel_range, wheel_values
from pyathina.models import ImageStack
from pyathina.workspace import COLOR_WHEEL_METADATA_KEY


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
        first_edit, last_edit = dialog.findChildren(QLineEdit)
        first_edit.setText(first)
        last_edit.setText(last)
        dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        ).click()
        return dialog.result()

    return run


class ColorWheelWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        data = np.linspace(-90.0, 90.0, 40 * 60).reshape(1, 40, 60)
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="angles")
        )
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.app.processEvents()

    def tearDown(self) -> None:
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def _add(self, first: str, last: str) -> None:
        with patch.object(
            QDialog, "exec", new=_answer(first, last)
        ):
            self.window.processing.btn_add_color_wheel.click()

    def test_add_shows_saves_and_removes_the_wheel(self) -> None:
        self._add("-90", "90")
        wheel = self.display.viewer.color_wheel
        self.assertTrue(wheel.isVisible())
        state = self.window.experiment.get(
            self.item_id
        ).stack.data_array.attrs[COLOR_WHEEL_METADATA_KEY]
        self.assertEqual((state["first"], state["last"]), (-90.0, 90.0))
        self.assertTrue(state["visible"])

        # Reopening the dataset brings it back.
        self.display._load_color_wheel()
        self.assertTrue(wheel.isVisible())

        self.window.processing.btn_remove_color_wheel.click()
        self.assertFalse(wheel.isVisible())
        state = self.window.experiment.get(
            self.item_id
        ).stack.data_array.attrs[COLOR_WHEEL_METADATA_KEY]
        self.assertFalse(state["visible"])

    def test_wheel_uses_the_image_colors(self) -> None:
        self._add("-90", "90")
        viewer = self.display.viewer
        viewer.hist.setLevels(-90.0, 90.0)
        wheel = viewer.color_wheel
        values = np.array([-90.0, 0.0, 45.0])
        lut = viewer.hist.getLookupTable(n=512, alpha=False)
        expected = np.asarray(lut)[
            np.minimum(((values + 90.0) / 180.0 * 512).astype(int), 511), :3
        ]
        np.testing.assert_array_equal(wheel.colors(values), expected)

    def test_wheel_keeps_its_size_and_corner_when_zooming(self) -> None:
        self._add("-90", "90")
        viewer = self.display.viewer
        wheel = viewer.color_wheel
        before = wheel.mapRectToScene(wheel.boundingRect())
        viewer.plot.vb.setRange(
            xRange=(10.0, 20.0), yRange=(5.0, 30.0), padding=0.0
        )
        self.app.processEvents()
        after = wheel.mapRectToScene(wheel.boundingRect())
        for a, b in (
            (before.left(), after.left()),
            (before.top(), after.top()),
            (before.width(), after.width()),
            (before.height(), after.height()),
        ):
            self.assertAlmostEqual(a, b, delta=1.0)
        self.assertAlmostEqual(after.width(), 2 * WHEEL_RADIUS + 2.0)
        area = viewer.plot.vb.sceneBoundingRect()
        self.assertLess(area.right() - after.right(), 30.0)
        self.assertLess(after.top() - area.top(), 30.0)

    def test_wheel_stays_on_the_image_when_it_does_not_fill_the_view(
        self,
    ) -> None:
        self._add("-90", "90")
        viewer = self.display.viewer
        # Zoomed out: empty space around the image.
        viewer.plot.vb.setRange(
            xRange=(-60.0, 120.0), yRange=(-60.0, 100.0), padding=0.0
        )
        self.app.processEvents()
        wheel = viewer.color_wheel.mapRectToScene(
            viewer.color_wheel.boundingRect()
        )
        image = viewer.image_item.sceneBoundingRect()
        self.assertTrue(image.contains(wheel.adjusted(1, 1, -1, -1)))

    def test_bad_values_keep_the_dialog_open(self) -> None:
        with patch.object(QMessageBox, "warning") as warning, patch.object(
            QDialog, "exec", new=_answer("90", "-90")
        ):
            self.window.processing.btn_add_color_wheel.click()
        warning.assert_called_once()
        self.assertFalse(self.display.viewer.color_wheel.isVisible())


if __name__ == "__main__":
    unittest.main()
