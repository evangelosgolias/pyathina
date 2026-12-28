"""The Data Browser closes like any other window, and athina goes on: on the
Mac, whose menu bar belongs to no window. Window > Data Browser (⌘B) opens it
again."""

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
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QProgressDialog, QWidget

from pyathina import updates
from pyathina.models import ImageStack
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.window_placement import place_beside
from tests.main_window_case import MainWindowTestCase
from tests.test_quit import QUESTION, QuitTests


def _stack(name: str) -> ImageStack:
    return ImageStack(np.random.default_rng(len(name)).random((3, 8, 9)), name=name)


def on_the_mac(case, window) -> None:
    """The menu bar as the Mac has it: apart from the Data Browser."""
    patcher = patch.object(window, "_goes_on_without_browser", return_value=True)
    patcher.start()
    case.addCleanup(patcher.stop)
    case.addCleanup(QApplication.setQuitOnLastWindowClosed, True)


class BrowserWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        for widget in QApplication.topLevelWidgets():  # of earlier tests
            if widget.isVisible():
                widget.hide()
        super().setUp()
        on_the_mac(self, self.window)
        self.window.show()
        self.item_id = self.window.add_stack_to_experiment(_stack("image"))
        self.display = self.window.display_experiment_item(self.item_id)
        QTest.qWait(30)

    def close_browser(self) -> None:
        self.window.close()  # its close button
        QTest.qWait(20)
        self.assertFalse(self.window.isVisible())

    def said(self, window) -> str:
        toast = window.findChild(QWidget, "window_message", Qt.FindChildOption.FindDirectChildrenOnly)
        return "" if toast is None or not toast.isVisible() else toast.accessibleDescription()

    def test_its_close_button_leaves_the_rest_open(self) -> None:
        self.window._mark_experiment_dirty("test")  # and nothing is asked
        with patch.object(QMessageBox, "exec", side_effect=AssertionError("asked")):
            self.close_browser()
        self.assertTrue(self.display.isVisible())
        self.assertEqual([item.name for item in self.window.experiment.items()], ["image"])
        # How it comes back is said once, in the window in front by then.
        [told] = [text for text in map(self.said, QApplication.topLevelWidgets()) if native_shortcut_text("Ctrl+B") in text]
        self.assertIn(native_shortcut_text("Ctrl+Q"), told)
        # The last window that closes does not end athina now.
        self.assertFalse(QApplication.quitOnLastWindowClosed())
        self.window.run_menu_command("data_browser")
        self.assertTrue(self.window.isVisible())
        self.assertTrue(QApplication.quitOnLastWindowClosed())
        self.assertIn(self.display, self.window.stack_display_windows.values())

    def test_closing_it_is_no_change_to_save(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(20):  # until the windows have their final places
                self.window.save_experiment_file(Path(folder) / "my.h5")
                QTest.qWait(60)
                if not self.window._experiment_has_unsaved_changes():
                    break
            self.close_browser()
            QTest.qWait(400)
            self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_the_key_works_in_every_window(self) -> None:
        self.close_browser()
        QTest.keyClick(self.display, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(self.window.isVisible())
        self.window.showMinimized()
        QTest.keyClick(self.display, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(self.window.isMinimized())

    def test_close_window_closes_it_too(self) -> None:
        with patch.object(self.window, "_front_window", return_value=self.window):
            self.assertIs(self.window._window_to_close(), self.window)
            self.window.close_front_window()
            self.assertFalse(self.window.isVisible())
            # Where its menus are part of it, closing it would end athina.
            self.window._goes_on_without_browser.return_value = False
            self.assertIsNone(self.window._window_to_close())

    def test_a_click_in_the_dock_opens_it_when_no_window_is_open(self) -> None:
        active = Qt.ApplicationState.ApplicationActive
        self.close_browser()
        self.app.applicationStateChanged.emit(active)
        QTest.qWait(20)
        self.assertFalse(self.window.isVisible())  # the image is there
        for widget in QApplication.topLevelWidgets():
            if widget is not self.window and widget.isVisible():
                widget.close()
        self.app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationInactive)
        QTest.qWait(20)
        self.assertFalse(self.window.isVisible())
        self.app.applicationStateChanged.emit(active)
        QTest.qWait(20)
        self.assertTrue(self.window.isVisible())

    def test_another_experiment_opens_it(self) -> None:
        self.window._suppress_close_save_prompt = True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "my.h5"
            self.window.save_experiment_file(path)
            self.close_browser()
            # Revert: the same experiment, the Data Browser stays closed.
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.assertFalse(self.window.isVisible())
            with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
                self.window.create_new_experiment()
            self.assertTrue(self.window.isVisible())
            self.close_browser()
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.assertTrue(self.window.isVisible())

    def test_show_source_data_opens_it(self) -> None:
        self.close_browser()
        self.window.show_source_data(self.item_id)
        self.assertTrue(self.window.isVisible())
        self.assertFalse(self.window._browser_closed)

    def test_revert_to_a_file_without_windows_opens_it(self) -> None:
        # Nothing of athina was on the screen then.
        self.window._suppress_close_save_prompt = True
        self.display.close()
        self.window.processing_window.close()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "my.h5"
            self.window.save_experiment_file(path)
            self.window.display_experiment_item(self.item_id)
            self.close_browser()
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.assertTrue(self.window.isVisible())

    def test_images_open_side_by_side_without_it(self) -> None:
        """All of them opened in the middle of the screen, each on the one
        before, with the Data Browser they open beside closed."""
        self.close_browser()
        first, window = QWidget(), QWidget()
        for widget in (first, window):
            widget.setWindowTitle("small")
            widget.resize(120, 90)
            self.addCleanup(widget.deleteLater)
        self.display.hide()
        self.window.processing_window.hide()
        place_beside(first, self.window)
        first.show()
        QTest.qWait(20)
        place_beside(window, self.window)
        window.show()
        QTest.qWait(20)
        self.assertFalse(window.frameGeometry().intersects(first.frameGeometry()))

    # -------------------------------------- what is selected in it
    def test_commands_are_for_the_image_in_front(self) -> None:
        """Change Scaling, File > Export > Image and the Slice Viewer take the
        dataset selected in the Data Browser: closed, that was one selected
        some time before, and not the image one looks at."""
        workspace = self.window.workspace
        others = [self.window.add_stack_to_experiment(_stack(name)) for name in ("w1", "w22")]
        workspace.select_datasets(others)
        self.assertEqual(workspace.selected_item_ids(), others)
        self.window._set_active_window(self.item_id, self.display)
        self.assertEqual(workspace.selected_item_ids(), others)  # open, it is the user's
        self.close_browser()
        self.assertEqual(workspace.selected_item_ids(), [self.item_id])
        self.assertEqual(self.window._image_export_item().item_id, self.item_id)
        second = self.window.display_experiment_item(others[1])
        self.window._set_active_window(others[1], second)
        self.assertEqual(workspace.selected_item_ids(), [others[1]])
        # A dataset made meanwhile is selected in the list, but not shown.
        made = self.window.add_stack_to_experiment(_stack("made"))
        self.window._refresh_browser(select_id=made)
        self.assertEqual(workspace.selected_item_ids(), [others[1]])
        # Open again, the list is as it was left, but for what was removed.
        self.window.show_data_browser()
        self.assertEqual(workspace.selected_item_ids(), others)
        self.close_browser()
        self.window.experiment.remove(others[0])
        self.window._refresh_browser()
        with patch.object(self.window, "notify", side_effect=AssertionError("said something")):
            self.window.show_data_browser()
        self.assertEqual(workspace.selected_item_ids(), [others[1]])

    def test_commands_are_for_the_saved_profile_in_front(self) -> None:
        """Change Scaling was for the image behind it."""
        workspace, x = self.window.workspace, np.arange(9.0)
        item = self.window.experiment.add_profile(
            xr.DataArray(x**2, dims=("x",), coords={"x": x}), name="line", kind="line"
        )
        self.window._refresh_browser()
        self.close_browser()
        profile = self.window.display_saved_profile(item)
        self.assertTrue(self._wait_until(lambda: workspace.selected_item_ids() == [item.item_id]))
        self.window._refresh_browser()  # (a dataset made meanwhile)
        self.assertEqual(workspace.selected_item_ids(), [item.item_id])
        self.display.activateWindow()
        self.assertTrue(self._wait_until(lambda: workspace.selected_item_ids() == [self.item_id]))
        profile.activateWindow()
        self.assertTrue(self._wait_until(lambda: workspace.selected_item_ids() == [item.item_id]))
        profile.close()
        self.window._refresh_browser()
        self.assertEqual(workspace.selected_item_ids(), [self.item_id])

    def test_a_folder_selected_stays_so(self) -> None:
        folder = self.window.experiment.create_folder("raw")
        self.window._refresh_browser(select_id=folder.folder_id)
        self.assertEqual(self.window.workspace.selected_folder_id(), folder.folder_id)
        self.close_browser()
        self.assertEqual(self.window.workspace.selected_item_ids(), [self.item_id])
        self.window.show_data_browser()
        self.assertEqual(self.window.workspace.selected_folder_id(), folder.folder_id)

    # -------------------------------------------------------- messages
    def test_how_it_comes_back_is_told_once_there_is_a_window(self) -> None:
        self.display.hide()
        self.window.processing_window.hide()
        self.close_browser()  # said to nobody
        self.window.show_data_browser()
        self.display.show()
        self.close_browser()
        self.assertIn(native_shortcut_text("Ctrl+B"), self.said(self.display))

    def test_a_message_is_not_lost_with_a_progress_window(self) -> None:
        # "XMLD fit finished for …" went with the window of the fit.
        self.close_browser()
        progress = QProgressDialog("Fitting…", "Abort", 0, 10, self.window)
        self.addCleanup(progress.deleteLater)
        progress.show()
        self.window._set_active_window(self.item_id, self.display)
        with patch.object(QApplication, "activeWindow", return_value=progress):
            self.assertIs(self.window._window_for_messages(), self.display)

    def test_a_moved_line_says_nothing_over_the_image(self) -> None:
        self.close_browser()
        self.window._set_active_window(self.item_id, self.display)
        with patch.object(QApplication, "activeWindow", return_value=self.display):
            self.window.notify("Copied a.")
            self.window._on_display_line_finished(self.item_id)
        self.assertEqual(self.window.statusBar().currentMessage(), "Line ROI ready.")
        self.assertEqual(self.said(self.display), "Copied a.")

    def test_messages_float_over_the_window_in_front(self) -> None:
        self.window.statusBar().showMessage("Saved a.")
        self.assertEqual(self.said(self.display), "")  # they are read in the bar
        self.close_browser()
        with patch.object(QApplication, "activeWindow", return_value=self.display):
            self.window.notify("Copied a.")
            self.assertEqual(self.said(self.display), "Copied a.")
            # What is told again and again stays in the bar.
            self.window._set_active_window(self.item_id, self.display)
            self.window.active_window_id = None
            self.window._set_active_window(self.item_id, self.display)
            self.assertEqual(self.window.statusBar().currentMessage(), "Operations target: image")
            self.assertEqual(self.said(self.display), "Copied a.")

    def test_a_message_is_not_lost_with_a_dialog(self) -> None:
        self.close_browser()
        dialog = QDialog(self.display)
        dialog.setModal(True)
        self.addCleanup(dialog.deleteLater)
        with patch.object(QApplication, "activeWindow", return_value=dialog):
            self.assertIs(self.window._window_for_messages(), self.display)
        with patch.object(QApplication, "activeWindow", return_value=None):
            self.assertIs(self.window._window_for_messages(), self.display)
            self.display.close()
            for widget in QApplication.topLevelWidgets():
                if widget is not self.window:
                    widget.hide()
            self.assertIsNone(self.window._window_for_messages())
            self.window.notify("said to nobody")  # and no error

    def test_a_long_message_does_not_widen_the_data_browser(self) -> None:
        width = self.window.width()
        self.window.notify("A message that is a good deal longer than the Data Browser is wide. " * 3)
        QTest.qWait(30)
        self.assertEqual(self.window.width(), width)
        self.assertLess(self.window.minimumSizeHint().width(), width)

    def test_a_long_message_goes_on_in_a_second_line(self) -> None:
        self.close_browser()
        self.display.resize(320, 300)
        words = "Removed the background from a dataset with a rather long name; backup retained."
        with patch.object(QApplication, "activeWindow", return_value=self.display):
            self.window.notify(words)
        toast = self.display.findChild(QWidget, "window_message")
        self.assertGreater(toast.text().count("\n"), 0)
        self.assertEqual(toast.text().replace("\n", " "), words)
        self.assertTrue(self.display.rect().contains(toast.geometry()))

    # ------------------------------------------------------------- update
    def test_restart_now_ends_athina(self) -> None:
        self.window._suppress_close_save_prompt = True
        self.close_browser()
        with (
            patch.object(updates, "restart_command", return_value=["athina"]),
            patch.object(self.window, "_start_again_after_quit") as again,
            patch.object(QApplication, "quit"),
        ):
            self.window.restart_athina()
            QTest.qWait(20)
            self.assertTrue(self.window._restart_after_close)
            self.app.aboutToQuit.disconnect(again)
        self.assertEqual(self.window.stack_display_windows, {})  # all of it closed


class QuitWithoutBrowserTests(QuitTests):
    """⌘Q with the Data Browser closed: the same questions, and the same
    windows open until they are answered."""

    def setUp(self) -> None:
        super().setUp()
        on_the_mac(self, self.window)
        self.window.close()
        self.assertFalse(self.window.isVisible())

    def test_a_color_dialog_does_not_outlive_the_main_window(self) -> None:
        dialog = self._open_color_dialog()
        self.window.close()  # hides the Data Browser, no more
        self.assertTrue(dialog.isVisible())
        self.assertTrue(self.window._close_for_good())
        self.assertFalse(dialog.isVisible())

    def test_a_panel_still_only_hides_when_it_is_closed(self) -> None:
        self.window.processing_window.close()
        self.assertFalse(self.window.processing_window.isVisible())
        self.window.run_menu_command("processing")
        self.assertTrue(self.window.processing_window.isVisible())
        self.assertFalse(self.window.isVisible())

    def test_it_stays_closed_when_athina_stays_open(self) -> None:
        self.change()
        self.assertFalse(self.quit())
        self.assertEqual(self.questions, [QUESTION])
        self.assertFalse(self.window.isVisible())
        self.window.show_data_browser()
        self.window.close()  # hidden again, not ended
        self.assertEqual(self.questions, [QUESTION])
        self.assertTrue(self.window._browser_closed)


if __name__ == "__main__":
    unittest.main()
