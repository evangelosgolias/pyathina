"""Numbers that came out wrong without a word, found by an independent review of
1.81.3: the same clicks and keys in the windows."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.models import ImageStack
from pyathina.moment_maps_dialog import MomentMapsDialog
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_moment_maps_ui import fe_stack
from tests.test_plot_options import GraphCase


class MainWindowNumbers(MainWindowTestCase):
    def stack(self, name: str, data) -> str:
        z = 700.0 + np.arange(len(data))
        array = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": ("z", z, {"units": "eV"})})
        return self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))

    def test_optical_density_with_a_complex_reference_is_refused(self) -> None:
        window, panel = self.window, self.window.processing
        signal = np.full((3, 4, 5), 100.0)
        target = self.stack("Fe", signal)
        window.display_experiment_item(target)
        window._apply_operations_window_panels(["stxm"])
        window._show_processing_window("stxm")
        for name, data, refused in (("real", 2.0 * signal, False), ("complex", (2 + 3j) * signal, True)):
            with self.subTest(name):
                key = self.stack(name, data)
                self.app.processEvents()
                window._set_active_window(target, window.stack_display_windows[target])
                panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("dataset"))
                panel._fill_stxm_datasets()
                panel.cmb_stxm_i0_dataset.setCurrentIndex(panel.cmb_stxm_i0_dataset.findData(key))
                before = {item.item_id for item in window.experiment.items()}
                with patch.object(QMessageBox, "warning") as warning:
                    QTest.mouseClick(panel.btn_stxm_od, Qt.MouseButton.LeftButton)
                made = [item for item in window.experiment.items() if item.item_id not in before]
                self.assertEqual((warning.call_count, len(made)), (1, 0) if refused else (0, 1))
                if made:
                    np.testing.assert_allclose(made[0].stack.data, np.log(2.0))

    # ------------------------------------------------------------ Edit data
    def type_in_first_cell(self, data, text: str):
        key = self.window.add_stack_to_experiment(ImageStack(data, name="Co"))
        self.window.show_data_editor(key)
        editor = self.window._data_editors[key]
        self.addCleanup(editor.close)
        self.addCleanup(editor.discard_changes)  # (else it asks, if the test fails)
        self.assertTrue(self._wait_until(editor.btn_apply.isVisible))
        cell = editor.model.index(0, 0)
        editor.table.setCurrentIndex(cell)
        editor.table.edit(cell)
        self.assertTrue(self._wait_until(lambda: editor.table.indexWidget(cell) is not None))
        line = editor.table.indexWidget(cell)
        line.selectAll()
        QTest.keyClicks(line, text)
        QTest.keyClick(line, Qt.Key.Key_Return)
        self.app.processEvents()
        return editor, self.window.experiment.get(key)

    def test_a_number_no_data_can_hold_is_not_taken(self) -> None:
        # 1e400 went in as infinity, and 1e-400 as 0.
        for text, said in (("1e400", "too large"), ("1e-400", "too small"), ("iron", "no number")):
            with self.subTest(text):
                editor, item = self.type_in_first_cell(np.ones((1, 2, 2), dtype=np.float32), text)
                self.assertFalse(editor.has_changes())
                self.assertIn(said, editor.lbl_changes.text())
                self.assertEqual(item.stack.data[0, 0, 0], 1.0)
        for text, value in (("1e-50", 1e-50), ("0e5", 0.0), ("inf", np.inf)):
            with self.subTest(text):
                editor, item = self.type_in_first_cell(np.ones((1, 2, 2), dtype=np.float32), text)
                self.assertNotIn("Not changed", editor.lbl_changes.text())
                QTest.mouseClick(editor.btn_apply, Qt.MouseButton.LeftButton)
                self.assertEqual(item.stack.data[0, 0, 0], value)

    def test_a_message_does_not_widen_the_editor(self) -> None:
        editor, _item = self.type_in_first_cell(np.ones((1, 2, 2)), "2")
        before = editor.minimumSizeHint().width()
        editor.refusal = "Not changed: that number is too large or too small to be stored"
        editor._update_state()
        self.assertEqual(editor.minimumSizeHint().width(), before)

    def test_whole_numbers_beyond_double_precision_do_not_change_silently(self) -> None:
        # 2.5 in one cell makes the dataset float64: 2^53 + 1, in another
        # chunk, lost a count.
        large = 2**53 + 1
        for dtype in (np.int64, np.uint64):
            for shape in ((1, 2, 2), (2, 2, 2, 2)):
                for text, answer, asked in (
                    ("2", None, False), ("2.5", QMessageBox.StandardButton.Cancel, True),
                    ("2.5", QMessageBox.StandardButton.Yes, True),
                ):
                    with self.subTest(dtype=dtype, shape=shape, text=text, answer=answer):
                        data = np.ones(shape, dtype=dtype)
                        data.flat[-1] = large
                        editor, item = self.type_in_first_cell(data, text)
                        with patch.object(QMessageBox, "question", return_value=answer) as question:
                            QTest.mouseClick(editor.btn_apply, Qt.MouseButton.LeftButton)
                        self.assertEqual(question.called, asked)
                        stored = item.full_stack.data
                        if answer == QMessageBox.StandardButton.Yes:
                            self.assertEqual((stored.dtype, stored.flat[0]), (np.dtype(np.float64), 2.5))
                        else:
                            self.assertEqual((stored.dtype, int(stored.flat[-1])), (np.dtype(dtype), large))
                            self.assertEqual(int(stored.flat[0]), 1 if asked else 2)

    # --------------------------------------------------------- moment maps
    def test_no_maps_of_one_row(self) -> None:
        window = self.window
        for sign, name in ((1.0, "plus"), (-1.0, "minus")):
            window.add_stack_to_experiment(fe_stack(sign, name, (1, 8)))
        self.app.processEvents()
        window.workspace.data_tree.clearSelection()
        window.open_sum_rules()
        rules = window.sum_rules_window
        self.addCleanup(rules.close)
        rules.cmb_region.setCurrentIndex(rules.cmb_region.findData("image"))
        rules.sources_changed.emit()
        self.assertTrue(self._wait_until(rules.btn_maps.isEnabled))
        seen = []

        def look() -> None:
            dialog = self.app.activeModalWidget()
            seen.append((dialog.btn_make.isEnabled(), dialog.cmb_binning.currentText()))
            QTest.mouseClick(dialog.btn_make, Qt.MouseButton.LeftButton)
            dialog.reject()

        QTimer.singleShot(0, look)
        with patch("sys.excepthook") as error:
            QTest.mouseClick(rules.btn_maps, Qt.MouseButton.LeftButton)
        error.assert_not_called()
        self.assertEqual(seen, [(False, "none: maps need 2 × 2 pixels or more")])


class MapsDialog(unittest.TestCase):
    def test_maps_need_two_rows_and_columns(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        for shape, possible in (((1, 8), False), ((8, 1), False), ((2, 8), True)):
            with self.subTest(shape):
                dialog = MomentMapsDialog(("plus", "minus"), shape, "split", folder="maps")
                self.addCleanup(dispose, dialog)
                self.assertEqual(dialog.btn_make.isEnabled(), possible)
                self.assertEqual(dialog.cmb_binning.isEnabled(), possible)


class AverageOnAGraph(GraphCase):
    def average(self, unit: str, shift: float) -> np.ndarray | None:
        x = 700.0 + np.r_[np.arange(6.0), np.arange(4.0, -1.0, -1.0)]
        label = f"{'Energy' if unit == 'eV' else 'Field'} ({unit})"
        window = ZProfileWindow()
        self.windows.append(window)
        window.set_profile(0.0 * x, x, (0, 1, 0, 1), "Fe", x_label=label)
        window.add_dropped_profile("id", "Co", x + shift, 8.0 * (x + shift - 700.0), unit=unit, label=label)
        plot = window.plot_widget.getPlotItem()
        plot.ctrl.averageGroup.setChecked(True)
        (_key, line), = plot.avgCurves.values()
        return line.getOriginalDataset()[1]

    def test_a_spectrum_scanned_up_and_down_is_no_field_loop(self) -> None:
        for shift in (0.25, 0.75):
            with self.subTest(shift):
                mean = self.average("eV", shift)
                self.assertTrue(np.isnan(mean[0]))  # below the first energy of the other
                np.testing.assert_allclose(mean[1:5], [4.0, 8.0, 12.0, 16.0])
        np.testing.assert_allclose(self.average("eV", 0.0)[:4], [0.0, 4.0, 8.0, 12.0])
        np.testing.assert_allclose(self.average("mT", 0.25)[:4], [1.0, 5.0, 9.0, 13.0])


if __name__ == "__main__":
    unittest.main()
