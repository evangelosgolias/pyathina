"""A fresh MainWindow for each test (MainWindowTestCase), with the settings
it changes put back afterwards, and helpers the tests of several modules
share.
"""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QStyle, QStyleOptionButton

from pyathina.app import MainWindow
from pyathina.app_alignment import ALIGNMENT_SETTINGS_KEY
from pyathina.app_commands import COMMAND_SHORTCUTS_SETTINGS_KEY
from pyathina.app_experiment_files import RECENT_EXPERIMENTS_SETTINGS_KEY
from pyathina.app_image_views import (
    GRABBED_DISPLAY_SETTINGS_KEY,
    IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
)
from pyathina.dataset_scaling import Scaling
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.models import ImageStack
from pyathina.settings import app_settings
from pyathina.waves_dialogs import ChangeScalingDialog
from tests.qt_cleanup import dispose


# What a test may change in the settings; each test starts without them, and
# what was stored before is put back after it.
SETTINGS_KEYS = (
    IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
    GRABBED_DISPLAY_SETTINGS_KEY,
    HDF5ImportProfileDialog.SETTINGS_KEY,
    HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
    HDF5ImportProfileDialog.PROFILE_FILE_DIRECTORY_KEY,
    RECENT_EXPERIMENTS_SETTINGS_KEY,
    COMMAND_SHORTCUTS_SETTINGS_KEY,
    ALIGNMENT_SETTINGS_KEY,
)


def place_asked_for(dialog: QDialog) -> QRect:
    """Where the system is asked to make the window of a dialog that is about
    to be shown: where athina put it, else centred on the window it belongs to
    (as Qt does on the Mac), which is beyond the screen for a dialog wider
    than a narrow window at the edge."""
    asked = QRect(dialog.pos(), dialog.size())
    if not dialog.testAttribute(Qt.WidgetAttribute.WA_Moved):
        asked.moveCenter(dialog.parentWidget().window().geometry().center())
    return asked


def give_scaling(window: MainWindow, item_id: str, scaling) -> None:
    """Change Scaling of one dataset: (the first and last value of each axis,
    their labels, their units), as its Do It gives them."""
    said = window.scale_datasets({item_id: Scaling(*scaling)})
    if said:
        raise AssertionError(said)


def click_box(box) -> None:
    """A real click on the square of a tick box."""
    option = QStyleOptionButton()
    option.initFrom(box)
    square = box.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, box)
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=square.center())


def type_scaling(dialog, letter: str, **texts: str) -> None:
    """Tick an axis in the window Change Scaling and type into its fields:
    start, step, end, units, label."""
    row = dialog.rows[letter]
    if not row.check.isChecked():
        click_box(row.check)
    for key, text in texts.items():
        edit = row.edits[key]
        if not (row.check.isChecked() and edit.isEnabled()):
            raise AssertionError(f"{letter} {key} cannot be typed")
        edit.selectAll()
        if text:
            QTest.keyClicks(edit, text)
        else:
            QTest.keyClick(edit, Qt.Key.Key_Backspace)


def change_scaling(window: MainWindow, item_ids, fill, **opening) -> bool:
    """Open the window Change Scaling for these datasets, let ``fill`` type in
    it, and click Do It. True when it did it; else it was cancelled."""
    def used(dialog) -> int:
        dialog.setModal(True)  # as exec() does: the keys are no shortcuts of other windows
        dialog.show()
        fill(dialog)
        QTest.mouseClick(dialog.btn_do, Qt.MouseButton.LeftButton)
        if not dialog.result():
            dialog.reject()
        return dialog.result()

    with patch.object(ChangeScalingDialog, "exec", used):
        return bool(window.open_change_scaling(item_ids, **opening))


def set_scaling(window: MainWindow, item, x_range, y_range, unit: str = "µm") -> None:
    """Change Scaling of ``item``, x and y as in its dialog. (A
    stack that is put into the item leaves its saved areas and lines behind:
    no command does that.)"""
    names = {axis: str(item.stack.data_array.coords[axis].attrs.get("long_name", axis)) for axis in "xyz"}
    units = {"x": unit, "y": unit, "z": item.stack.axis_units("z")}
    scaling = ({"x": x_range, "y": y_range, "z": None}, names, units)
    give_scaling(window, item.item_id, scaling)


def measured(panel) -> dict[str, list[str]]:
    """The table of the panel Image measurements: each column by its head, with
    the texts for the distance, Δx and Δy."""
    return {
        head.text(): [cells[column].text() for cells in panel.cells]
        for column, head in enumerate(panel.heads) if head.text()
    }


class MainWindowTestCase(unittest.TestCase):
    """Each test gets a new MainWindow (self.window) on default settings:
    setUp removes the stored image display defaults, the grabbed window
    settings, HDF5 import profiles, recent experiments, command shortcuts
    and alignment settings. After the test, its tearDown and its own
    clean-ups, the profile, image and saved profile windows are closed, the
    window is deleted without asking to save, and those settings are put
    back."""

    # Settings groups of the tools a test class uses, such as "sum_rules":
    # removed before each test and again after its window is deleted.
    CLEAR_SETTINGS: tuple[str, ...] = ()

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        settings = app_settings()
        self._saved_settings = {key: settings.value(key, None) for key in SETTINGS_KEYS}
        for key in SETTINGS_KEYS + self.CLEAR_SETTINGS:
            settings.remove(key)
        self.window = MainWindow()
        # After the test's own clean-ups (they run last in, first out), so
        # what they undo, such as a drift correction marked as running,
        # cannot keep the window from closing.
        self.addCleanup(self._close_window)

    def _close_window(self) -> None:
        self.window._suppress_close_save_prompt = True
        if QApplication.keyboardModifiers() != Qt.KeyboardModifier.NoModifier:
            # A keyClick with Shift leaves it held: the next test's clicks
            # in the Data Browser extended the selection.
            QTest.keyRelease(self.window, Qt.Key.Key_Shift)
        for popup in (
            self.window.z_profile_window,
            self.window.line_profile_window,
            self.window.xps_profile_window,
            self.window.line_slice_window,
        ):
            if popup is not None:
                popup.close()
        for popup in list(self.window.xps_profile_windows.values()):
            popup.close()
        for _item_id, display in list(
            self.window._all_stack_display_entries()
        ):
            display.close()
        for _profile_id, viewer in list(
            self.window._all_saved_profile_entries()
        ):
            viewer.close()
        dispose(self.window)
        settings = app_settings()
        for key, value in self._saved_settings.items():
            if value is None:
                settings.remove(key)
            else:
                settings.setValue(key, value)
        for group in self.CLEAR_SETTINGS:
            settings.remove(group)

    def _wait_until(self, condition, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            QTest.qWait(10)
        return bool(condition())

    def _image_menu(self, item_id: str):
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        menu = display.viewer.marquee.view_box.menu
        menu.aboutToShow.emit()
        return display, menu

    def _open_image(
        self, name, shape, x_range, y_range, units=("µm", "µm")
    ):
        stack = ImageStack(np.zeros((1, *shape)), name=name).with_linear_axis_ranges(
            x_range=x_range, y_range=y_range
        )
        for axis, unit in zip(("x", "y"), units):
            stack.data_array.coords[axis].attrs["units"] = unit
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        QTest.qWait(250)
        return self.window.stack_display_windows[item_id]

    def _marquee_test_display(self, name: str):
        data = np.arange(3 * 10 * 10, dtype=float).reshape(3, 10, 10)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return item_id, display

    @staticmethod
    def _menu_texts(menu) -> list[str]:
        return [action.text() for action in menu.actions() if action.text()]

    @staticmethod
    def _trigger(menu, text: str) -> None:
        next(action for action in menu.actions() if action.text() == text).trigger()
