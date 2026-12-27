"""The slider under the Data Browser's Preview: through the layers of a stack,
without its window."""

from __future__ import annotations

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel

from pyathina.experiment import ROOT_FOLDER_ID
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def energies(count: int = 4, name: str = "Fe_L3") -> ImageStack:
    """In layer n the pixel n of the first row is bright."""
    values = np.zeros((count, 5, 6), np.float32)
    for layer in range(count):
        values[layer, 0, layer] = 1.0
    stack = ImageStack(values, name=name)
    stack.data_array.coords["z"] = 700.0 + 0.5 * np.arange(count)
    stack.data_array.coords["z"].attrs["units"] = "eV"
    return stack


class PreviewLayersTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.browser = self.window.workspace
        self.browser.btn_details.setChecked(True)
        self.window.show()

    def add(self, stack: ImageStack) -> str:
        item_id = self.window.add_stack_to_experiment(stack)
        self.select(item_id)
        return item_id

    def select(self, item_id: str) -> None:
        self.assertTrue(self.browser.show_dataset(item_id))
        self.app.processEvents()

    def shown(self) -> tuple[int, str] | None:
        """The layer in the picture and what stands beside it; None without a slider."""
        row = self.browser.layer_slider
        if not row.isVisible():
            return None
        picture = self.browser.thumbnail._source_pixmap.toImage()
        bright = [column for column in range(picture.width()) if picture.pixelColor(column, 0).red() > 128]
        self.assertEqual(len(bright), 1)
        return bright[0], row.label.text()

    def wheel(self, up: int, *, sideways: int = 0, natural: bool = False) -> None:
        picture = self.browser.thumbnail
        place = QPointF(picture.rect().center())
        QApplication.sendEvent(picture, QWheelEvent(
            place, picture.mapToGlobal(place), QPoint(), QPoint(sideways, up), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, natural,
        ))

    def test_the_slider_and_the_wheel_go_through_the_layers(self) -> None:
        item_id = self.add(energies())
        item = self.window.experiment.get(item_id)
        before = item.stack.data.tobytes()
        self.assertEqual(self.shown(), (2, "2/3   701 eV"))  # the middle one
        self.browser.layer_slider.slider.setValue(0)
        self.assertEqual(self.shown(), (0, "0/3   700 eV"))
        self.wheel(120, natural=True)
        self.assertEqual(self.shown(), (1, "1/3   700.5 eV"))  # one layer for one notch, up as in the image window
        self.wheel(0, sideways=120)
        self.assertEqual(self.shown(), (1, "1/3   700.5 eV"))
        self.wheel(-120)
        self.wheel(-120)  # not below the first
        self.assertEqual(self.shown(), (0, "0/3   700 eV"))
        self.assertEqual((item.stack.data.tobytes(), self.window.stack_display_windows), (before, {}))

    def test_the_layer_stays_while_the_dataset_does(self) -> None:
        first, second = self.add(energies()), self.add(energies(3, "Co_L3"))
        self.assertEqual(self.shown(), (1, "1/2   700.5 eV"))
        self.browser.layer_slider.slider.setValue(2)
        self.browser._update_preview()  # after an operation, say
        self.assertEqual(self.shown(), (2, "2/2   701 eV"))
        self.select(first)
        self.assertEqual(self.shown(), (2, "2/3   701 eV"))
        self.assertEqual(self.browser.data_tree.selectedItems()[0].text(0), "Fe_L3")
        self.select(second)
        self.assertEqual(self.shown(), (1, "1/2   700.5 eV"))

    def test_only_where_there_are_layers(self) -> None:
        stack = self.add(energies())
        height = self.browser.details_tabs.height()
        self.add(ImageStack(np.eye(5)[None], name="image"))
        self.assertIsNone(self.shown())
        # Nothing moves away under the second click of a double click.
        self.assertEqual(self.browser.details_tabs.height(), height)
        self.wheel(120)  # nothing to turn
        self.select(stack)
        self.assertIsNotNone(self.shown())
        self.browser.reveal_node("folder", ROOT_FOLDER_ID)
        self.app.processEvents()
        self.assertIsNone(self.shown())
        self.assertIsNone(self.browser.layer_slider.stack)  # a removed dataset leaves the memory

    def test_a_long_value_neither_widens_the_window_nor_moves_the_slider(self) -> None:
        stack = energies()
        stack.data_array.coords["z"].attrs["units"] = "degrees of a very long name " * 3
        self.add(energies(4, "short"))
        least, place = self.window.minimumSizeHint().width(), self.browser.layer_slider.slider.pos()
        self.add(stack)
        self.assertEqual((self.window.minimumSizeHint().width(), self.browser.layer_slider.slider.pos()), (least, place))

    def test_a_long_path_does_not_push_the_slider_onto_the_picture(self) -> None:
        stack = energies()
        stack.source_path = "/data/" + "2026/a folder with a long name/" * 6 + "Fe_L3.h5"
        self.add(stack)
        for width in (300, 360, 600):
            self.window.resize(width, 700)
            self.app.processEvents()
            picture, slider = self.browser.thumbnail.geometry(), self.browser.layer_slider.geometry()
            self.assertGreater(slider.top(), picture.bottom(), width)
            shown = QLabel.text(self.browser.preview_details)
            self.assertEqual((shown.split("\n")[0], shown[-8:]), ("Fe_L3", "Fe_L3.h5"), width)
            room = QRect(0, 0, self.browser.preview_details.width(), 10000)
            wrapped = self.browser.preview_details.fontMetrics().boundingRect(room, int(Qt.TextFlag.TextWordWrap), shown)
            self.assertLessEqual(wrapped.height(), self.browser.preview_details.height(), width)
        self.assertIn(stack.source_path, self.browser.preview_details.toolTip())

    def test_another_chunk(self) -> None:
        first = energies().data
        item_id = self.add(ImageStack(np.stack([first, np.roll(first, 1, axis=2)]), name="4D"))
        self.browser.layer_slider.slider.setValue(1)
        self.assertEqual(self.shown()[0], 1)
        self.window.set_item_chunk(item_id, 1)
        self.assertTrue(self.browser._chunk_timer.isActive())
        ends = time.monotonic() + 5
        while self.browser._chunk_timer.isActive() and time.monotonic() < ends:
            QTest.qWait(5)
        self.assertEqual(self.shown()[0], 2)  # the same layer, of the chunk that is shown now
        self.browser.layer_slider.slider.setValue(2)
        self.assertEqual(self.shown()[0], 3)

    def test_layers_without_a_unit(self) -> None:
        self.add(ImageStack(energies().data, name="numbered"))
        self.assertEqual(self.shown(), (2, "2/3"))
        stack = ImageStack(energies().data, name="values")
        stack.data_array.coords["z"] = [5.0, 6.0, 7.0, 8.0]
        self.add(stack)
        self.assertEqual(self.shown(), (2, "2/3   7"))


if __name__ == "__main__":
    unittest.main()
