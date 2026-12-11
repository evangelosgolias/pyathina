"""Data > Set Equal Lateral Dimensions… in the main window and its dialog:
the selection, what each dataset becomes (values and coordinates), the
backup (unticked unless chosen, then remembered), datasets left out, and
open windows."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina.app_lateral_size import SETTINGS_BACKUP, SETTINGS_WHERE
from pyathina.lateral_size import BOTH, END, START
from pyathina.lateral_size_dialog import LateralSizeDialog
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def stack(shape: tuple[int, ...], name: str, offset: float = 0.0) -> ImageStack:
    """Values 0, 1, 2, … (+ offset); x = 10, 10.5, …; y = -3, -1, …"""
    values = np.arange(int(np.prod(shape)), dtype=float).reshape(shape) + offset
    dims = ("t", "z", "y", "x")[-len(shape):]
    coords = {
        "x": 10 + 0.5 * np.arange(shape[-1]),
        "y": -3 + 2.0 * np.arange(shape[-2]),
        "z": np.arange(shape[-3], dtype=float),
    }
    if len(shape) == 4:
        coords["t"] = np.arange(shape[0], dtype=float)
    return ImageStack.from_xarray(xr.DataArray(values, dims=dims, coords=coords), name=name)


def accept_with(where: str, backup: bool, seen: list | None = None):
    """A dialog exec that chooses ``where`` and the backup, then accepts;
    ``seen`` collects each dialog's own starting choice."""

    def exec_(dialog: LateralSizeDialog) -> int:
        if seen is not None:
            seen.append((dialog.where(), dialog.keep_backup()))
        dialog.side_buttons[where].setChecked(True)
        dialog.chk_backup.setChecked(backup)
        return QDialog.DialogCode.Accepted

    return exec_


class SetEqualLateralDimensionsTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("lateral_size",)

    def setUp(self) -> None:
        super().setUp()
        experiment_add = self.window.add_stack_to_experiment
        # (z, y, x) and (t, z, y, x): x 6, 4, 5 and y 5, 7, 5 → 4 × 5.
        self.image = stack((1, 5, 6), "image")
        self.stack3d = stack((2, 7, 4), "stack", offset=100)
        self.data4d = stack((3, 2, 5, 5), "four_d", offset=1000)
        self.ids = [experiment_add(s) for s in (self.image, self.stack3d, self.data4d)]

    def item(self, index: int):
        return self.window.experiment.get(self.ids[index])

    def run_crop(self, where: str, backup: bool, ids=None, seen=None) -> None:
        self.window.workspace.select_datasets(ids or self.ids)
        with patch.object(LateralSizeDialog, "exec", accept_with(where, backup, seen)):
            self.window.run_command("equal_lateral_dimensions")

    def test_the_data_menu_entry_needs_two_images(self) -> None:
        texts = [action.text().split("\t")[0] for action in self.window.subject_menus["Data"].actions()]
        self.assertEqual(texts[texts.index("Redimension…") + 1], "Set Equal Lateral Dimensions…")
        command = self.window._commands["equal_lateral_dimensions"]
        self.window.workspace.select_datasets(self.ids[:1])
        self.assertFalse(command.is_enabled())
        self.window.workspace.select_datasets(self.ids[:2])
        self.assertTrue(command.is_enabled())

    def test_each_dataset_loses_rows_and_columns_down_to_the_fewest(self) -> None:
        self.run_crop(BOTH, False)
        image, stack3d, data4d = (self.item(i).full_stack for i in range(3))
        # x: 6 → 4 (1 + 1), y: 5 stays.
        np.testing.assert_array_equal(image.data, self.image.data[:, :, 1:5])
        np.testing.assert_allclose(image.x_coords, [10.5, 11, 11.5, 12])
        np.testing.assert_allclose(image.y_coords, [-3, -1, 1, 3, 5])
        # x 4 stays, y: 7 → 5 (1 + 1); both layers.
        np.testing.assert_array_equal(stack3d.data, self.stack3d.data[:, 1:6, :])
        np.testing.assert_allclose(stack3d.y_coords, [-1, 1, 3, 5, 7])
        # x: 5 → 4 (0 + 1, the odd one at the end), every chunk alike.
        self.assertTrue(data4d.is_4d)
        np.testing.assert_array_equal(data4d.data, self.data4d.data[:, :, :, 0:4])
        np.testing.assert_allclose(data4d.x_coords, [10, 10.5, 11, 11.5])
        for item in (self.item(i) for i in range(3)):
            self.assertEqual(item.full_stack.shape2d, (5, 4))
            self.assertEqual(item.kind, "processed")
            self.assertIsNone(self.window.experiment.backup_for(item.item_id))  # not asked
        self.assertEqual(self.window.settings.value(SETTINGS_WHERE), BOTH)
        self.assertFalse(self.window.settings.value(SETTINGS_BACKUP, False, type=bool))

    def test_the_backup_starts_unticked_and_the_choice_is_remembered(self) -> None:
        seen: list = []
        self.run_crop(START, True, seen=seen)
        self.assertEqual(seen, [(BOTH, False)])  # as athina comes
        # x from the start: the image loses its first 2 columns of x.
        np.testing.assert_array_equal(self.item(0).full_stack.data, self.image.data[:, :, 2:6])
        for index in range(3):
            backup = self.window.experiment.backup_for(self.ids[index])
            self.assertIsNotNone(backup)
            original = (self.image, self.stack3d, self.data4d)[index]
            np.testing.assert_array_equal(backup.full_stack.data, original.data)
        # The next time starts as chosen.
        other = self.window.add_stack_to_experiment(stack((1, 6, 6), "other"))
        seen.clear()

        def look_and_cancel(dialog: LateralSizeDialog) -> int:
            seen.append((dialog.where(), dialog.keep_backup()))
            return QDialog.DialogCode.Rejected

        with patch.object(LateralSizeDialog, "exec", look_and_cancel):
            self.window.workspace.select_datasets([other, self.ids[0]])
            self.window.run_command("equal_lateral_dimensions")
        self.assertEqual(seen, [(START, True)])

    def test_a_dataset_with_a_backup_keeps_it(self) -> None:
        self.window.experiment.create_backup(self.ids[0])
        earlier = self.window.experiment.backup_for(self.ids[0]).full_stack.data.copy()
        self.run_crop(END, True)
        backup = self.window.experiment.backup_for(self.ids[0])
        np.testing.assert_array_equal(backup.full_stack.data, earlier)
        np.testing.assert_array_equal(self.item(0).full_stack.data, self.image.data[:, :, 0:4])

    def test_what_is_left_out_and_nothing_to_do(self) -> None:
        messages: list[str] = []
        profile = self.window.experiment.add_profile(
            xr.DataArray(np.arange(5.0), dims=("x",)), name="profile", kind="Igor wave"
        )
        self.window.experiment.create_backup(self.ids[1])
        backup = self.window.experiment.backup_for(self.ids[1])
        with patch.object(QMessageBox, "information", side_effect=lambda *a: messages.append(a[2])):
            self.window.set_equal_lateral_dimensions([profile.item_id, backup.item_id, self.ids[0]])
            same = [self.window.add_stack_to_experiment(stack((1, 5, 6), name)) for name in ("c", "d")]
            self.window.set_equal_lateral_dimensions([self.ids[0], *same])
        self.assertIn("Select two or more images", messages[0])
        self.assertIn("profile (not an image)", messages[0])
        self.assertIn(f"{backup.name} (a backup)", messages[0])
        self.assertIn("same lateral size already: 6 rows (x) × 5 columns (y)", messages[1])
        np.testing.assert_array_equal(self.item(0).full_stack.data, self.image.data)

    def test_cancel_changes_nothing(self) -> None:
        self.window.workspace.select_datasets(self.ids)
        with patch.object(LateralSizeDialog, "exec", lambda dialog: QDialog.DialogCode.Rejected):
            self.window.run_command("equal_lateral_dimensions")
        np.testing.assert_array_equal(self.item(0).full_stack.data, self.image.data)
        self.assertIsNone(self.window.settings.value(SETTINGS_WHERE, None))

    def test_open_windows_show_the_cropped_data(self) -> None:
        self.window.display_experiment_item(self.ids[1])
        self.app.processEvents()
        display = self.window.stack_display_windows[self.ids[1]]
        self.run_crop(BOTH, False)
        self.assertEqual(display.stack.shape2d, (5, 4))
        np.testing.assert_array_equal(display.stack.data, self.item(1).stack.data)


class LateralSizeDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_the_table_follows_the_side_chosen(self) -> None:
        dialog = LateralSizeDialog([("A", (512, 510)), ("B", (500, 512)), ("C", (506, 508))])
        self.assertEqual(dialog.where(), BOTH)
        self.assertFalse(dialog.keep_backup())
        self.assertTrue(dialog.btn_cancel.isDefault())
        self.assertFalse(dialog.btn_crop.isDefault())
        self.assertIn("3 datasets become 500 rows (x) × 508 columns (y)", dialog.lbl_intro.text())

        def row(index: int) -> list[str]:
            return [dialog.table.item(index, column).text() for column in range(5)]

        self.assertEqual(row(0), ["A", "512 × 510", "6 + 6", "1 + 1", "500 × 508"])
        self.assertEqual(row(1), ["B", "500 × 512", "–", "2 + 2", "500 × 508"])
        dialog.side_buttons[START].setChecked(True)
        self.assertEqual(row(0), ["A", "512 × 510", "12 + 0", "2 + 0", "500 × 508"])
        dialog.side_buttons[END].setChecked(True)
        self.assertEqual(row(2), ["C", "506 × 508", "0 + 6", "–", "500 × 508"])
        self.assertEqual(dialog.btn_crop.text(), "Crop 3 Datasets")
        self.assertTrue(dialog.lbl_left_out.isHidden())
        dialog.deleteLater()

    def test_a_dataset_already_at_the_size_is_not_counted(self) -> None:
        dialog = LateralSizeDialog(
            [("A", (4, 5)), ("B", (6, 5))], where=START, keep_backup=True, left_out=["P (a backup)"]
        )
        self.assertEqual(dialog.where(), START)
        self.assertTrue(dialog.keep_backup())
        self.assertEqual(dialog.btn_crop.text(), "Crop 1 Dataset")
        self.assertEqual(dialog.lbl_left_out.text(), "Left out: P (a backup).")
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
