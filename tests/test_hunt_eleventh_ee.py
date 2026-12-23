"""Eleventh hunt, EE: the operations panels, the dialogs and the Data
Browser."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.browser_tree import ExperimentBrowserWindow
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog, EdgeDetectionDialog
from pyathina.ui_features import CommandPaletteDialog, UserCommand
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class ReferenceFrameTests(MainWindowTestCase):
    """EE1: the drift tab's Reference frame follows the layer shown until one
    is typed (the manual), and the one typed stays."""

    def _show(self, layers: int, name: str) -> tuple:
        item = self.window.experiment.add_stack(ImageStack(np.random.default_rng(1).random((layers, 8, 9)), name=name))
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        return item, self.window.stack_display_windows[item.item_id]

    def test_follows_the_layer_after_a_longer_stack(self) -> None:
        reference = self.window.processing.spin_reference
        _long, window = self._show(10, "long")
        window.set_frame(9)
        self.assertEqual(reference.value(), 9)
        _short, window = self._show(3, "short")
        self.assertEqual(reference.value(), 0)
        window.set_frame(2)
        self.assertEqual(reference.value(), 2)

    def test_follows_the_layer_after_layers_went(self) -> None:
        reference = self.window.processing.spin_reference
        item, window = self._show(10, "long")
        window.set_frame(9)
        shorter = ImageStack(item.stack.data[:4], name="long")
        self.window._replace_active_processed_stack(item, window, shorter)
        self.assertEqual(reference.value(), 3)
        window.set_frame(1)
        self.assertEqual(reference.value(), 1)

    def test_a_typed_one_stays(self) -> None:
        reference = self.window.processing.spin_reference
        item, window = self._show(6, "stack")
        reference.setValue(4)
        self.window.rename_experiment_item(item.item_id, "renamed")
        self.assertEqual(reference.value(), 4)
        self.window.backup_experiment_item(item.item_id)
        self.assertEqual(reference.value(), 4)
        window.set_frame(1)
        self.assertEqual(reference.value(), 4)
        # Another dataset: its own layer, until one is typed for it.
        _other, window = self._show(6, "other")
        window.set_frame(5)
        self.assertEqual(reference.value(), 5)


class PanelDuringDriftTests(MainWindowTestCase):
    """EE8: what the operations panel offers while a drift correction runs,
    and after it."""

    def setUp(self) -> None:
        super().setUp()
        self.stack = self.window.experiment.add_stack(ImageStack(np.ones((3, 6, 7)), name="stack"))
        self.window._refresh_browser()
        self.window.display_experiment_item(self.stack.item_id)
        panel = self.window.processing
        self.others = (panel.btn_bin_image, panel.btn_normalize_by_image, panel.btn_measure_distance, panel.btn_fft)
        self.window._alignment_running = True  # as while one works on the stack
        self.window._alignment_target_id = self.stack.item_id
        self.window._sync_processing_target()

    def tearDown(self) -> None:
        self.window._alignment_running = False
        super().tearDown()

    def _live(self) -> set:
        return {button.isEnabled() for button in self.others}

    def test_stays_off_when_the_dataset_is_renamed(self) -> None:
        self.assertEqual(self._live(), {False})
        self.window.rename_experiment_item(self.stack.item_id, "renamed")
        self.assertEqual(self._live(), {False})
        self.assertIn("renamed", self.window.processing.lbl_drift_target.text())

    def test_comes_back_with_an_interactive_window_in_front(self) -> None:
        images = [
            self.window.experiment.add_stack(ImageStack(np.full((1, 6, 7), value), name=name)).item_id
            for name, value in (("cp", 1.0), ("cm", 2.0))
        ]
        self.window._refresh_browser()
        self.window.workspace.select_datasets(images)
        with patch("pyathina.app_xmcd.XMCDSourceDialog.exec", return_value=QDialog.DialogCode.Accepted):
            self.window.open_interactive_xmcd()
        (preview,) = self.window._interactive_xmcd_items
        self.window._set_active_window(preview)
        self.assertEqual(self._live(), {False})
        self.window._end_alignment()
        self.assertEqual(self._live(), {True})
        self.assertFalse(self.window.processing.btn_align.isEnabled())  # it has its own


class OneDTargetTests(MainWindowTestCase):
    def test_the_target_line_says_the_new_name(self) -> None:
        """EE9: it named the saved profile as before the renaming."""
        curve = xr.DataArray(np.arange(5.0), dims=("x",), coords={"x": np.arange(5.0)})
        item = self.window.experiment.add_profile(curve, name="spec", kind="line profile")
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        panel = self.window.one_d_operations
        self.assertIn("spec", panel.lbl_target.text())
        self.window.rename_experiment_item(item.item_id, "Fe_L3")
        self.assertNotIn("spec", panel.lbl_target.text())
        self.assertIn("Fe_L3", panel.lbl_target.text())


class TooltipTests(MainWindowTestCase):
    def test_two_buttons_keep_their_explanation(self) -> None:
        """EE11: an image in front put their short names in its place."""
        item = self.window.experiment.add_stack(ImageStack(np.ones((3, 4, 5)), name="stack"))
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        panel = self.window.processing
        self.assertIn("stable feature-rich ROIs", panel.btn_auto_align.toolTip())
        self.assertIn("flip its vertical axis", panel.btn_rotate_image_from_metadata.toolTip())


class STXMTabTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stxm",)

    def test_the_i0_dataset_picked_is_shown_as_it_is_now(self) -> None:
        """EE6: renamed, removed, or of the experiment before."""
        experiment, panel = self.window.experiment, self.window.processing
        scan = experiment.add_stack(ImageStack(np.ones((3, 4, 5)), name="scan"))
        empty = experiment.add_stack(ImageStack(np.ones((1, 4, 5)), name="empty area"))
        self.window._refresh_browser()
        self.window.display_experiment_item(scan.item_id)
        box = panel.cmb_stxm_i0_dataset
        panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("dataset"))
        box.setCurrentIndex(box.findData(empty.item_id))
        self.window.rename_experiment_item(empty.item_id, "I0")
        self.assertEqual((box.currentText(), panel.stxm_i0_dataset_id()), ("I0", empty.item_id))
        self.window._remove_items_now([empty])
        self.assertEqual((box.currentText(), panel.stxm_i0_dataset_id()), ("(pick a dataset)", ""))
        box.setCurrentIndex(box.findData(scan.item_id))
        self.window._mark_experiment_clean()
        self.window.create_new_experiment()
        self.assertEqual(box.currentText(), "(pick a dataset)")

    def test_the_layers_stay_when_the_window_comes_back(self) -> None:
        """EE10: On-edge went from the last layer to the one shown."""
        experiment, panel = self.window.experiment, self.window.processing
        scan = experiment.add_stack(ImageStack(np.ones((9, 4, 5)), name="scan"))
        other = experiment.add_stack(ImageStack(np.ones((3, 4, 5)), name="other"))
        self.window._refresh_browser()
        self.window.display_experiment_item(scan.item_id)
        window = self.window.stack_display_windows[scan.item_id]
        window.set_frame(4)
        self.assertEqual(panel.stxm_layers(), (0, 8, 0))
        self.window.display_experiment_item(other.item_id)
        self.assertEqual(panel.stxm_layers(), (0, 2, 0))
        self.window._set_active_window(scan.item_id, window)
        self.assertEqual(panel.stxm_layers(), (0, 8, 0))
        panel.btn_stxm_on_shown.click()
        self.assertEqual(panel.stxm_layers(), (0, 4, 0))

    def test_from_stays_as_picked(self) -> None:
        """EE15: optical densities athina did not make were taken as
        intensities after another window had been in front."""
        experiment, panel = self.window.experiment, self.window.processing
        densities = np.array([0.2, 0.25, 0.9])[:, None, None] * np.ones((3, 4, 5))
        scan = experiment.add_stack(ImageStack(densities, name="od from elsewhere"))
        other = experiment.add_stack(ImageStack(np.ones((3, 4, 5)), name="other"))
        self.window._refresh_browser()
        self.window.display_experiment_item(scan.item_id)
        window = self.window.stack_display_windows[scan.item_id]
        self.assertEqual(panel.stxm_map_source(), "intensities")
        panel.cmb_stxm_map_from.setCurrentIndex(panel.cmb_stxm_map_from.findData("od"))
        self.window.display_experiment_item(other.item_id)
        self.assertEqual(panel.stxm_map_source(), "intensities")  # its own
        self.window._set_active_window(scan.item_id, window)
        self.assertEqual(panel.stxm_map_source(), "od")
        element_map = self.window.stxm_element_map()
        np.testing.assert_allclose(element_map.stack.data, 0.9 - 0.2, rtol=1e-6)


class CleanupListTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("cleanup",)

    def test_the_shape_of_4d_data_has_its_chunks(self) -> None:
        """EE7: beside the memory of all chunks stood the shape of one."""
        experiment = self.window.experiment
        experiment.add_stack(ImageStack(np.ones((5, 3, 4, 6)), name="map"))
        experiment.add_stack(ImageStack(np.ones((2, 4, 6)), name="stack"))
        shapes = {}

        def listed(dialog) -> int:
            for index in range(dialog.tree.topLevelItemCount()):
                row = dialog.tree.topLevelItem(index)
                texts = [row.text(column) for column in range(dialog.tree.columnCount())]
                shapes[texts[0]] = [text for text in texts if "×" in text]
            return QDialog.DialogCode.Rejected

        with (
            patch("pyathina.app_data_browser.QInputDialog.getDouble", return_value=(0.0, True)),
            patch("pyathina.app_data_browser.CleanupExperimentDialog.exec", listed),
        ):
            self.window.cleanup_experiment()
        self.assertEqual(shapes, {"map": ["5×3×4×6"], "stack": ["2×4×6"]})


class BrowserSelectionTests(MainWindowTestCase):
    """EE2, EE3: what a command of the Data Browser is about."""

    def setUp(self) -> None:
        super().setUp()
        self.browser = self.window.workspace
        self.tree = self.browser.data_tree
        self.window.resize(500, 700)
        self.window.show()
        self.ids = {
            name: self.window.experiment.add_stack(ImageStack(np.ones((2, 4, 5)), name=name)).item_id
            for name in "abc"
        }
        self.window._refresh_browser()

    def _click(self, name: str, held=Qt.KeyboardModifier.NoModifier) -> None:
        row = self.tree.visualItemRect(self.browser._browser_items[self.ids[name]])
        QTest.mouseClick(self.tree.viewport(), Qt.MouseButton.LeftButton, held, QPoint(60, row.center().y()))

    def _selected(self) -> list[str]:
        return [self.window.experiment.get(item_id).name for item_id in self.browser.selected_item_ids()]

    def test_a_dataset_without_points_has_no_picture(self) -> None:
        """EE13: it showed that of the dataset selected before."""
        empty = self.window.experiment.add_stack(ImageStack(np.zeros((1, 0, 5)), name="empty"))
        self.window._refresh_browser()
        self.browser.select_datasets([self.ids["a"]])
        self.assertFalse(self.browser.thumbnail.pixmap().isNull())
        self.browser.select_datasets([empty.item_id])
        self.assertTrue(self.browser.thumbnail.pixmap().isNull())
        self.assertEqual(self.browser.thumbnail.text(), "No points to show")

    def test_a_row_clicked_off_is_not_the_one_displayed(self) -> None:
        command = Qt.KeyboardModifier.ControlModifier
        self._click("a")
        self._click("c", command)
        self._click("b", command)
        self._click("b", command)  # off again
        self.assertEqual(self._selected(), ["a", "c"])
        displayed = []
        self.browser.display_requested.connect(displayed.append)
        self.browser.btn_display.click()
        self.assertEqual(displayed, [self.ids["c"]])
        self.assertTrue(self.browser.preview_details.text().startswith("c\n"))

    def test_a_row_clicked_off_stays_off(self) -> None:
        command = Qt.KeyboardModifier.ControlModifier
        for others in (["a", "c"], []):
            with self.subTest(others=others):
                self.tree.clearSelection()
                for name in others + ["b", "b"]:
                    self._click(name, command)
                self.assertEqual(self._selected(), others)
                self.window._refresh_browser()  # an image window closed, say
                self.assertEqual(self._selected(), others)

    def test_the_result_alone_is_selected_with_the_keys_held(self) -> None:
        for key, held in (
            (Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier),
            (Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier),
        ):
            with self.subTest(held=held):
                self._click("a")
                QTest.keyPress(self.tree, key, held)  # ⇧F, ⇧⌘M: held as the command runs
                self.window._refresh_browser(select_id=self.ids["c"])
                QTest.keyRelease(self.tree, key)
                self.assertEqual(self._selected(), ["c"])

    def test_a_drag_out_of_the_list_leaves_the_selection(self) -> None:
        """EE4: the folder under the pointer stayed selected in its place."""
        self._click("c")
        self._click("a", Qt.KeyboardModifier.ControlModifier)
        QTest.keyRelease(self.tree, Qt.Key.Key_Control)
        over = []

        def drag(self_, *_actions):
            place = self.tree.visualItemRect(self.browser._browser_items[self.ids["b"]]).center()
            for kind in (QDragEnterEvent, QDragMoveEvent, QDragMoveEvent):
                QApplication.sendEvent(self.tree.viewport(), kind(
                    place, Qt.DropAction.MoveAction, self_.mimeData(),
                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                ))
            over.extend(row.text(0) for row in self.tree.selectedItems())
            QApplication.sendEvent(self.tree.viewport(), QDragLeaveEvent())
            return Qt.DropAction.CopyAction

        with patch("pyathina.browser_tree.QDrag.exec", drag):
            self.tree.startDrag(Qt.DropAction.MoveAction)
        self.assertEqual(over, ["root"])  # where a drop would go
        self.assertEqual(self._selected(), ["c", "a"])
        self.assertEqual(self.browser.selected_node(), ("dataset", self.ids["a"]))


class BrowseExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_copy_is_greyed_when_the_filter_hides_the_selection(self) -> None:
        """EE12: it was live, and did nothing."""
        experiment = Experiment()
        for name in ("alpha", "beta"):
            experiment.add_stack(ImageStack(np.ones((1, 3, 4)), name=name))
        window = ExperimentBrowserWindow(experiment, "experiment.h5")
        self.addCleanup(dispose, window)
        window.tree.topLevelItem(0).child(0).setSelected(True)
        self.assertTrue(window.btn_take.isEnabled())
        window.filter_edit.setText("beta")
        self.assertFalse(window.btn_take.isEnabled())
        window.filter_edit.setText("")
        self.assertTrue(window.btn_take.isEnabled())


class CommandPaletteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_enter_runs_the_first_command_that_applies(self) -> None:
        """EE16: with a greyed one listed above it, Enter did nothing."""
        commands = [
            UserCommand("one", "Curve average", lambda: None, enabled=lambda: False),
            UserCommand("two", "Curve of layers", lambda: None),
            UserCommand("three", "Make curve", lambda: None),
            UserCommand("four", "Profile", lambda: None, enabled=lambda: False),
        ]
        # (What no command is called is looked up in the manual.)
        for typed, chosen in (("curve", "two"), ("profile", None), ("nothing", "manual:nothing")):
            with self.subTest(typed=typed):
                palette = CommandPaletteDialog(commands, set(), [])
                self.addCleanup(dispose, palette)
                palette.search.setText(typed)
                palette.search.returnPressed.emit()
                self.assertEqual(palette.chosen_command, chosen)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_scaling_refuses_pixels_on_one_place(self) -> None:
        """EE14: x from 0 to 0 was taken, and the image had no width."""

        def scaled(dataset, axis, value) -> dict | str:
            dialog = DatasetScalingDialog(dataset)
            self.addCleanup(dispose, dialog)
            for key in ("start", "end"):
                edit = dialog._rows[axis][key]
                edit.setText(value)
                edit.editingFinished.emit()
            with patch.object(QMessageBox, "warning") as warned:
                dialog.accept()
            if dialog.result() != QDialog.DialogCode.Accepted:
                return warned.call_args.args[2]
            return dialog.scaling()[0]

        stack = ImageStack(np.ones((3, 4, 5)), name="stack")
        self.assertIn("5 points would lie on one place", scaled(stack, "x", "0"))
        self.assertIn("4 points would lie on one place", scaled(stack, "y", "2"))
        # Three layers at one energy are possible, and so is an image of one column.
        self.assertEqual(scaled(stack, "z", "708.5")["z"], (708.5, 708.5))
        column = ImageStack(np.ones((1, 4, 1)), name="column")
        self.assertEqual(scaled(column, "x", "3")["x"], (3.0, 3.0))
        curve = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4.0)})
        self.assertIn("4 points", scaled(curve, "x", "1"))

    def test_greyed_boxes_do_not_refuse_ok(self) -> None:
        """EE5: an even matrix size, or a low threshold above the high one,
        left in the boxes that the method chosen does not use."""
        for method, box, value in (("scharr", "spin_size", 4), ("laplacian", "spin_low", 200.0)):
            with self.subTest(method=method):
                dialog = EdgeDetectionDialog(ImageStack(np.ones((1, 9, 9)), name="image"))
                self.addCleanup(dispose, dialog)
                getattr(dialog, box).setValue(value)
                dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData(method))
                self.assertFalse(getattr(dialog, box).isEnabled())
                with patch.object(QMessageBox, "warning") as warned:
                    dialog.accept()
                warned.assert_not_called()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.matrix_size(), 3)


if __name__ == "__main__":
    unittest.main()
