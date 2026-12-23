"""The eleventh search for faults, a review of the main window's fixes and of
what a random user met: where these fixes fell short of 1.51.0 or of what they
promise. What is right was worked out by hand."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from tests.main_window_case import MainWindowTestCase

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina.experiment import USER_NOTE_METADATA_KEY, Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole


def image(layers: int = 3, name: str = "image") -> ImageStack:
    values = np.arange(layers * 12 * 16, dtype=np.float32)
    return ImageStack(values.reshape(layers, 12, 16), name=name)


class MenuBarAfterTheListTests(MainWindowTestCase):
    """Windows and Linux: the entries of the Data Browser's menu bar are for
    its selection once its list was used, whatever window was in front before."""

    def setUp(self) -> None:
        super().setUp()
        window = self.window
        if window.subject_menu_bar is None:
            self.skipTest("the menu bar is the system's here")
        window.show()
        self.app.processEvents()
        self.selected, self.front = (
            window.experiment.add_stack(image(name=name)) for name in ("selected", "front")
        )
        window._refresh_browser(select_id=self.selected.item_id)
        self.shown = window.display_experiment_item(self.front.item_id)
        self.activate(self.shown)

    def activate(self, window) -> None:
        if QApplication.activeWindow() is not window:
            window.activateWindow()
            self.app.processEvents()
            QTest.qWaitForWindowActive(window)

    def use_the_list(self) -> None:
        window = self.window
        self.activate(window)
        tree = window.workspace.data_tree
        row = window.workspace._browser_items[self.selected.item_id]
        place = tree.visualItemRect(row).center()
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=place)

    def click_the_menu_bar(self) -> None:
        window = self.window
        self.activate(window)
        bar = window.menuBar()
        place = bar.actionGeometry(bar.actions()[0]).center()
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=place)
        self.addCleanup(QTest.mouseRelease, bar, Qt.MouseButton.LeftButton, pos=place)
        for action in bar.actions():
            if action.menu() is not None:
                action.menu().close()

    def opens(self) -> list[str]:
        """What View > Slice Viewer opens now."""
        return [item.name for item in self.window._slice_viewer_items()]

    def test_the_selection_counts_after_a_dialog_or_another_program(self) -> None:
        window = self.window
        self.click_the_menu_bar()
        self.assertEqual(self.opens(), ["front"])
        self.activate(self.shown)
        self.use_the_list()
        # A dialog closes, or the user comes back from another program: the
        # Data Browser is in front again, and its list is what was used last.
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowActivate))
        self.click_the_menu_bar()
        self.assertEqual(self.opens(), ["selected"])
        self.assertIs(window._front_window(), window)
        # The image in front again: it is the one.
        self.activate(self.shown)
        self.click_the_menu_bar()
        self.assertEqual(self.opens(), ["front"])

    def test_a_minimized_window_is_not_the_one_in_front(self) -> None:
        self.shown.showMinimized()
        self.click_the_menu_bar()
        self.assertEqual(self.opens(), ["selected"])

    def test_a_metadata_window_or_a_note_is_a_window_in_front_too(self) -> None:
        """Window > Close Window closed the image behind it, and its profiles."""
        window = self.window
        window.show_item_metadata(self.selected.item_id)
        shown = window.metadata_windows[self.selected.item_id]
        self.activate(shown)
        self.click_the_menu_bar()
        self.assertIs(window._window_to_close(), shown)
        window.close_front_window()
        self.app.processEvents()
        self.assertNotIn(self.selected.item_id, window.metadata_windows)
        self.assertTrue(self.shown.isVisible())
        # A question that was answered is none: the image is in front again.
        self.activate(self.shown)
        question = QDialog(self.shown)
        self.addCleanup(question.deleteLater)
        question.setModal(True)
        question.show()
        self.activate(question)
        question.close()
        self.click_the_menu_bar()
        self.assertIs(window._window_to_close(), self.shown)


class ConsoleUndoOfANoteTests(unittest.TestCase):
    """A line that puts other values in a wave and writes its note: Undo gives
    the wave the note it had, not that of the wave copied, nor none."""

    def test_the_note_from_before_the_line(self) -> None:
        for line in (
            'Duplicate/O w1, w2; Note w2, "x"',
            "Duplicate/O w1, w2; Note/K w2",
            'Make/O/N=5 w2; Note w2, "made"',
            'Note w2, "x"; Duplicate/O w1, w2',
        ):
            for own in ("mine", None):
                with self.subTest(line=line, own=own):
                    experiment = Experiment()
                    waves = [
                        experiment.add_profile(
                            xr.DataArray(np.full(5, value), dims=("x",)), name=name, kind="Igor wave"
                        )
                        for name, value in (("w1", 1.0), ("w2", 2.0))
                    ]
                    waves[0].metadata[USER_NOTE_METADATA_KEY] = {"text": "of w1"}
                    if own is not None:
                        waves[1].metadata[USER_NOTE_METADATA_KEY] = {"text": own}
                    console = WaveConsole(PyAthinaSession(experiment), mode="igor")
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        console.push(line)
                        console.push("Undo")
                    note = (waves[1].metadata.get(USER_NOTE_METADATA_KEY) or {}).get("text")
                    self.assertEqual(note, own)
                    np.testing.assert_array_equal(waves[1].profile.values, 2.0)

    def test_a_note_typed_since_stays(self) -> None:
        experiment = Experiment()
        item = experiment.add_profile(
            xr.DataArray(np.full(5, 2.0), dims=("x",)), name="w2", kind="Igor wave"
        )
        item.metadata[USER_NOTE_METADATA_KEY] = {"text": "mine"}
        console = WaveConsole(PyAthinaSession(experiment), mode="igor")
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            console.push('w2 = 7; Note w2, "x"')
            item.metadata[USER_NOTE_METADATA_KEY] = {"text": "typed in the Data Browser"}
            console.push("Undo")
        self.assertEqual(item.metadata[USER_NOTE_METADATA_KEY]["text"], "typed in the Data Browser")
        np.testing.assert_array_equal(item.profile.values, 2.0)


class MarkInTheTitleBarTests(MainWindowTestCase):
    """What quitting asks about shows in the title bar."""

    def test_tight_a_typed_note_and_the_saved_profiles_window(self) -> None:
        window = self.window
        window._modified_timer.setInterval(0)
        window.show()
        item_id = window.add_stack_to_experiment(image())
        shown = window.display_experiment_item(item_id)
        self.app.processEvents()
        shown.chk_lock_aspect.toggle()  # or Tight changes the view too, which shows
        shown.viewer._set_line_roi_points(QPointF(2.0, 2.0), QPointF(12.0, 9.0))
        shown.viewer.set_line_profile_defined(True)
        window.plot_line_profile(source_display=shown)
        window.line_profile_window.btn_save_profile.click()
        window.show_saved_profiles_overview(item_id)
        overview = window.saved_profile_overview_windows[item_id]
        window.show_item_metadata(item_id)
        folder = window.experiment.create_folder("Folder")
        window._refresh_browser()
        window.show_folder_note(folder.folder_id)
        with tempfile.TemporaryDirectory() as place:
            self.assertTrue(window.save_experiment_file(Path(place) / "marks.h5"))
        for name, change in (
            ("Tight", shown.chk_tight_area.toggle),
            ("the layer in Saved profiles", lambda: overview.spin_layer.setValue(2)),
            ("a dataset note", lambda: window.metadata_windows[item_id].note_edit.setPlainText("80 K")),
            ("a folder note", lambda: window.folder_note_windows[folder.folder_id].note_edit.setPlainText("run 2")),
        ):
            with self.subTest(name):
                self.assertTrue(self._wait_until(lambda: not window._modified_timer.isActive()))
                window._mark_experiment_clean()
                change()
                self.assertTrue(self._wait_until(window.isWindowModified, timeout=2.0))
                self.assertTrue(window._experiment_has_unsaved_changes())
            for dialog in (window.metadata_windows[item_id], window.folder_note_windows[folder.folder_id]):
                dialog.loaded_note = dialog.note_edit.toPlainText()  # as if saved

    def test_the_numbers_of_an_open_profile_count_whatever_their_number(self) -> None:
        """They are compared in short: as text, a plane profile of 600 layers
        took half a second at each window that was moved, and 1.3 s after Open."""
        window = self.window
        window.show()
        item_id = window.add_stack_to_experiment(image(12))
        shown = window.display_experiment_item(item_id)
        self.app.processEvents()
        shown.viewer._set_line_roi_points(QPointF(1.0, 2.0), QPointF(14.0, 9.0))
        shown.viewer.set_line_profile_defined(True)
        window.plot_line_slice(source_display=shown)
        plane = window.line_slice_window
        profile = window._layout_to_compare(True)["live_profiles"]["line_slice"]
        self.assertTrue(all(isinstance(profile[key], str) for key in ("image", "distance", "z_values")))
        seen = {window._experiment_light_fingerprint()}
        plane._slice_image[3, 4] += 1e-9  # one number of one layer
        seen.add(window._experiment_light_fingerprint())
        self.assertEqual(len(seen), 2)
        # The same numbers, among them one that is none, are no change.
        plane._slice_image[3, 4] = np.nan
        seen = {window._experiment_light_fingerprint()}
        plane._slice_image = np.array(plane._slice_image.tolist())
        plane._slice_image[3, 4] = -np.nan
        seen.add(window._experiment_light_fingerprint())
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
