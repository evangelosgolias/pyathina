"""Figures of image windows: Copy without a gap between the axes and the
image."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.models import ImageStack
from pyathina.viewer import ImageAxisItem
from tests.main_window_case import MainWindowTestCase


def rgb(image: QImage) -> np.ndarray:
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    pointer = converted.bits()
    pointer.setsize(converted.sizeInBytes())
    rows = np.frombuffer(pointer, dtype=np.uint8).reshape(
        converted.height(), converted.bytesPerLine()
    )
    width = converted.width()
    return rows[:, : width * 3].reshape(converted.height(), width, 3).astype(int)


def axis_gaps(image: QImage) -> tuple[int, int]:
    """Background columns between the left axis line and a mid-grey
    image, and background rows between the top axis line and it."""
    pixels = rgb(image)
    grey = np.all(np.abs(pixels - 128) <= 16, axis=2)
    rows = np.flatnonzero(grey.mean(axis=1) > 0.3)
    columns = np.flatnonzero(grey.mean(axis=0) > 0.3)
    dark = pixels.max(axis=2) < 100
    background = pixels.min(axis=2) > 235
    gaps = []
    for dark_lines, background_lines, along, first in (
        (dark, background, rows, int(columns[0])),
        (dark.T, background.T, columns, int(rows[0])),
    ):
        # The axis line: the darkest column (row) next to the image.
        line = max(
            range(max(0, first - 12), first + 2),
            key=lambda index: dark_lines[along, index].sum(),
        )
        gaps.append(
            sum(
                1
                for index in range(line + 1, first + 3)
                if background_lines[along, index].mean() > 0.5
            )
        )
    return gaps[0], gaps[1]


class CopyGapTests(MainWindowTestCase):
    """Copy (⌘C, the Copy button) once showed a white strip between the
    axis lines and the image: pyqtgraph draws the lines one screen pixel
    outside the plot, and Copy paints the window 2-4 times larger."""

    def _display(self, data, *, size=(520, 420), x_range=(0, 30), y_range=(0, 20)):
        stack = ImageStack(data, name="flat").with_linear_axis_ranges(
            x_range=x_range, y_range=y_range
        )
        for axis in ("x", "y"):
            stack.data_array.coords[axis].attrs["units"] = "µm"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show()
        display.resize(*size)
        QTest.qWait(150)
        display.viewer.hist.setLevels(0.0, 1.0)
        display.chk_lock_levels.setChecked(True)
        return display

    def _copied(self, display) -> QImage:
        QApplication.clipboard().clear()
        QTest.qWait(50)
        self.assertTrue(display.copy_displayed_image_to_clipboard())
        image = QApplication.clipboard().image()
        self.assertFalse(image.isNull())
        return image

    def test_image_axes_lie_on_the_image(self) -> None:
        display = self._display(np.full((1, 40, 60), 0.5))
        for name in ("left", "top"):
            self.assertIsInstance(display.viewer.plot.getAxis(name), ImageAxisItem)
        self.assertFalse(display.viewer.plot.getAxis("right").isVisible())
        self.assertFalse(display.viewer.plot.getAxis("bottom").isVisible())

    def test_copy_has_no_gap_between_axes_and_image(self) -> None:
        display = self._display(np.full((1, 200, 300), 0.5))
        viewer = display.viewer
        cases = []

        def check(case: str) -> None:
            QTest.qWait(120)
            cases.append(case)
            self.assertEqual(axis_gaps(self._copied(display)), (0, 0), case)

        check("whole image")
        viewer.plot.vb.setRange(rect=QRectF(10.3, 5.2, 3.1, 2.2), padding=0.0)
        check("zoomed in")
        display.chk_lock_aspect.setChecked(True)
        check("zoomed in, 1:1")
        display.resize(1300, 420)
        check("wide window, 1:1")
        display.chk_lock_aspect.setChecked(False)
        viewer.fit_image_tight()
        check("wide window")
        display.resize(420, 1000)
        check("tall window")
        display.btn_hist.setChecked(True)
        check("histogram shown")
        display.resize(300, 260)  # a small close-up: copied 5 times larger
        check("small window")
        display.btn_hist.setChecked(False)
        display.chk_tight_area.setChecked(True)
        QTest.qWait(400)  # Tight fits the window after a moment
        check("tight")
        self.assertEqual(len(cases), 9)

    def test_copy_of_4d_data_has_no_gap(self) -> None:
        display = self._display(np.full((2, 3, 40, 60), 0.5))
        self.assertTrue(display.chunk_controls.isVisibleTo(display))
        self.assertEqual(axis_gaps(self._copied(display)), (0, 0))


if __name__ == "__main__":
    unittest.main()
