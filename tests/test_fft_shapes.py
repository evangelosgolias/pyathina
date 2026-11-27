from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyAthina.fft_filter import SHAPE_CHOICES, FFTFilterWindow
from pyAthina.models import ImageStack


class FFTShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        y, x = np.indices((32, 40))
        image = np.cos(2.0 * np.pi * 5.0 * x / 40.0)[None, :, :]
        self.editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="shapes"),
        )
        self.editor.resize(1000, 600)
        self.editor.show()
        QTest.qWait(30)
        self.addCleanup(self.editor.close)

    def _select(self, tool: str) -> None:
        index = self.editor.cmb_tool.findData(tool)
        self.assertGreaterEqual(index, 0, tool)
        self.editor.cmb_tool.setCurrentIndex(index)

    def _send(self, kind, frequency_xy, buttons=Qt.MouseButton.LeftButton):
        editor = self.editor
        scene = editor.fft_plot.vb.mapViewToScene(QPointF(*frequency_xy))
        local = QPointF(editor.graphics.mapFromScene(scene))
        button = (
            Qt.MouseButton.NoButton
            if kind == QEvent.Type.MouseMove
            else Qt.MouseButton.LeftButton
        )
        event = QMouseEvent(
            kind,
            local,
            local,
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        return editor.eventFilter(editor.graphics.viewport(), event)

    def _step(self) -> float:
        return float(abs(self.editor._frequency_x[1] - self.editor._frequency_x[0]))

    def test_shape_list(self) -> None:
        self.assertEqual(
            [value for _label, value in SHAPE_CHOICES],
            ["navigate", "circle", "ellipse", "rectangle", "freehand"],
        )
        self._select("freehand")
        self.assertIn("click again to stop", self.editor.status.text())

    def test_dragging_a_rectangle_adds_an_editable_rectangle(self) -> None:
        self._select("rectangle")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (6 * step, 5 * step), Qt.MouseButton.LeftButton)
        self._send(QEvent.Type.MouseButtonRelease, (8 * step, 6 * step), Qt.MouseButton.NoButton)

        self.assertEqual(len(self.editor._shapes), 1)
        shape = self.editor._shapes[0]
        self.assertEqual(shape["type"], "rectangle")
        np.testing.assert_allclose(
            shape["bounds"],
            [2 * step, 2 * step, 8 * step, 6 * step],
            atol=0.5 * step,
        )
        item = self.editor._shape_items[0]
        self.assertFalse(any(handle.typ == "r" for handle in item.getHandles()))
        rebuilt = self.editor._shape_from_item(item)
        np.testing.assert_allclose(rebuilt["bounds"], shape["bounds"], atol=1e-9)

    def test_freehand_click_starts_second_click_closes_the_area(self) -> None:
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("allow")
        )
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseButtonRelease, (2 * step, 2 * step), Qt.MouseButton.NoButton)
        self.assertTrue(self.editor._drawing)
        self._send(QEvent.Type.MouseMove, (10 * step, 2 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseMove, (10 * step, 8 * step), Qt.MouseButton.NoButton)
        # The preview already shows the closing edge back to the start.
        preview_x, preview_y = self.editor.drawing_curve.getData()
        self.assertAlmostEqual(float(preview_x[-1]), float(preview_x[0]))
        self.assertAlmostEqual(float(preview_y[-1]), float(preview_y[0]))
        self.assertEqual(len(self.editor._shapes), 0)

        self._send(QEvent.Type.MouseButtonPress, (2 * step, 8 * step))

        self.assertFalse(self.editor._drawing)
        self.assertEqual(len(self.editor._shapes), 1)
        shape = self.editor._shapes[0]
        self.assertEqual(shape["type"], "freehand")
        self.assertEqual(len(shape["points"]), 4)
        # The enclosed area (not just the traced line) is selected.
        self.editor._rebuild_mask()
        fx, fy = self.editor._frequency_x, self.editor._frequency_y
        col = int(np.argmin(np.abs(fx - 6 * step)))
        row = int(np.argmin(np.abs(fy - 5 * step)))
        self.assertTrue(self.editor._allowed_mask[row, col])

    def test_freehand_quick_second_click_still_closes(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (9 * step, 3 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseButtonDblClick, (5 * step, 9 * step))
        self.assertFalse(self.editor._drawing)
        self.assertEqual(len(self.editor._shapes), 1)

    def test_changing_mask_mode_keeps_shapes_and_inverts_mask(self) -> None:
        step = self._step()
        cx = float(self.editor._frequency_x[len(self.editor._frequency_x) // 2 + 8])
        self.editor._finish_shape(
            {"type": "rectangle", "bounds": [cx - step, -step, cx + step, step]}
        )
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("remove")
        )
        removed = self.editor._allowed_mask.copy()
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("allow")
        )
        self.assertEqual(len(self.editor._shapes), 1)
        self.assertEqual(len(self.editor._shape_items), 1)
        np.testing.assert_array_equal(self.editor._allowed_mask, ~removed)
        self.editor.btn_clear.click()
        self.assertEqual(self.editor._shapes, [])

    def test_new_drawing_does_not_show_the_previous_outline(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (9 * step, 2 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseMove, (9 * step, 8 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 8 * step))
        self.editor.btn_clear.click()

        self._send(QEvent.Type.MouseButtonPress, (-5 * step, -5 * step))

        x_data, y_data = self.editor.drawing_curve.getData()
        self.assertEqual(len(x_data), 1)
        self.assertAlmostEqual(float(x_data[0]), -5 * step, delta=0.5 * step)
        self.assertAlmostEqual(float(y_data[0]), -5 * step, delta=0.5 * step)

    def test_escape_cancels_a_freehand_shape(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (8 * step, 4 * step), Qt.MouseButton.NoButton)
        QTest.keyClick(self.editor, Qt.Key.Key_Escape)
        self.assertFalse(self.editor._drawing)
        self.assertEqual(self.editor._shapes, [])

    def test_ellipse_and_rectangle_masks(self) -> None:
        editor = self.editor
        step = self._step()
        editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("allow"))
        fx, fy = editor._frequency_x, editor._frequency_y
        cx = float(fx[len(fx) // 2 + 8])
        editor._shapes = [
            {"type": "ellipse", "bounds": [cx - 3 * step, -1.5 * step, cx + 3 * step, 1.5 * step]},
        ]
        editor._rebuild_mask()
        row = int(np.argmin(np.abs(fy)))
        inside = int(np.argmin(np.abs(fx - (cx + 2 * step))))
        outside = int(np.argmin(np.abs(fx - (cx + 4 * step))))
        self.assertTrue(editor._allowed_mask[row, inside])
        self.assertFalse(editor._allowed_mask[row, outside])

        editor._shapes = [
            {"type": "rectangle", "bounds": [cx - 0.5 * step, -0.5 * step, cx + 0.5 * step, 0.5 * step]},
        ]
        editor._rebuild_mask()
        self.assertEqual(int(editor._allowed_mask.sum()), 2)  # the peak and its mirror


if __name__ == "__main__":
    unittest.main()
