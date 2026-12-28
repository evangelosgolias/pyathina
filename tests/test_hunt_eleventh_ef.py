"""The eleventh search for faults, the main window: commands, menus, spaces,
windows, unsaved changes, quitting, updates, backups, notes, workers. What is
right was worked out by hand or is what the manual says.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.main_window_case import MainWindowTestCase

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from pyathina.app_alignment import ALIGNMENT_EXPERIMENT_METADATA_KEY
from pyathina.experiment import Experiment
from pyathina.info_cursor import info_cursor_for
from pyathina.menu_arrangement import HIDDEN
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.window_placement import place_beside

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


def image(layers: int = 2, rows: int = 12, columns: int = 16, name: str = "image") -> ImageStack:
    values = np.arange(layers * rows * columns, dtype=np.float32)
    return ImageStack(values.reshape(layers, rows, columns), name=name)


class MenuKeysTests(MainWindowTestCase):
    """The keys of the menus where the menu bar is the Data Browser's
    (Windows, Linux; without a screen also on the Mac)."""

    def setUp(self) -> None:
        super().setUp()
        self.window.show()
        self.ran: list[str] = []

    def spy(self, **actions) -> None:
        for name, action in actions.items():
            action.triggered.disconnect()
            action.triggered.connect(lambda _checked=False, name=name: self.ran.append(name))

    def press(self, window, key, modifiers) -> None:
        window.activateWindow()
        self.app.processEvents()
        QTest.keyClick(QApplication.focusWidget() or window, key, modifiers)

    def test_save_open_and_the_palette_from_an_image_window(self) -> None:
        window = self.window
        if sys.platform == "darwin" and window.menuBar().isNativeMenuBar():
            self.skipTest("the Mac's own menu bar holds the keys for every window")
        self.spy(
            save=window.action_save_experiment, open=window.action_open_experiment,
            new=window.action_new_experiment, save_as=window.action_save_experiment_as,
            palette=window.action_command_palette, load=window.action_show_import,
            preferences=window.action_preferences,
        )
        item = window.experiment.add_stack(image())
        shown = window.display_experiment_item(item.item_id)
        for front in (shown, window):
            self.ran.clear()
            for key, modifiers in (
                (Qt.Key.Key_S, CTRL), (Qt.Key.Key_O, CTRL), (Qt.Key.Key_N, CTRL),
                (Qt.Key.Key_S, CTRL | SHIFT), (Qt.Key.Key_K, CTRL), (Qt.Key.Key_I, CTRL | SHIFT),
                (Qt.Key.Key_Comma, CTRL),
            ):
                self.press(front, key, modifiers)
            # Once each, from the Data Browser too.
            self.assertEqual(
                self.ran, ["save", "open", "new", "save_as", "palette", "load", "preferences"]
            )

    def test_the_palette_opens_by_its_key_with_a_menu_hidden(self) -> None:
        window = self.window
        if window.second_menu_bar is None:
            self.skipTest("menus are arranged on Windows and Linux only")
        self.spy(palette=window.action_command_palette)
        self.addCleanup(window.reset_menu_arrangement)
        window._change_menu_arrangement(
            lambda menus: menus.move("Analysis", HIDDEN), acted_on="Analysis"
        )
        self.app.processEvents()
        self.assertNotIn("Analysis", [a.text() for a in window.menuBar().actions()])
        self.press(window, Qt.Key.Key_K, CTRL)
        self.assertEqual(self.ran, ["palette"])


class CommandTargetTests(MainWindowTestCase):
    """A command is there when what it works on is."""

    def test_scaling_and_fft_filtering_are_there_with_a_dataset_for_them(self) -> None:
        window = self.window
        first = window.experiment.add_stack(image(name="first"))
        second = window.experiment.add_stack(image(name="second"))

        def there() -> list[bool]:
            window._refresh_subject_menus()
            enabled = [window._commands[name].is_enabled() for name in ("scaling", "fft_filter")]
            # The Image menu says the same as the palette.
            self.assertEqual(window.subject_actions["fft_filter"].isEnabled(), enabled[1])
            return enabled

        # Selected, no image open: both open on it (Set scaling from the
        # palette was greyed out).
        window._refresh_browser(select_id=first.item_id)
        self.assertIsNone(window.active_window_id)
        self.assertEqual(there(), [True, True])
        # Another image is being drift corrected: the selected one is free.
        window.display_experiment_item(second.item_id)
        window.show()
        self.app.processEvents()  # the Operations panel opens at the start
        window.activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is window))
        window._alignment_running, window._alignment_target_id = True, second.item_id
        try:
            self.assertEqual(there(), [True, True])
            window._alignment_target_id = first.item_id
            self.assertEqual(there(), [False, False])
        finally:
            window._alignment_running, window._alignment_target_id = False, None
        # Nothing selected: the filter opens on the image in front only.
        window.workspace.data_tree.setCurrentItem(None)
        window.workspace.data_tree.clearSelection()
        self.assertIsNone(window.workspace.selected_item_id())
        self.assertEqual(there(), [False, False])
        window.stack_display_windows[second.item_id].activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is not window))
        self.assertEqual(there(), [False, True])


class MenuBarOfTheDataBrowserTests(MainWindowTestCase):
    """On Windows and Linux a click on the menu bar brings the Data Browser to
    the front: its entries are for the window that was there before."""

    def setUp(self) -> None:
        super().setUp()
        window = self.window
        if window.second_menu_bar is None:
            self.skipTest("the menu bar is the system's here")
        window.show()
        self.app.processEvents()  # the Operations panel opens at the start
        self.selected, self.front = (
            window.experiment.add_stack(image(3, name=name)) for name in ("selected", "front")
        )
        window._refresh_browser(select_id=self.selected.item_id)
        self.shown = window.display_experiment_item(self.front.item_id)
        self.activate(self.shown)

    def activate(self, window) -> None:
        if QApplication.activeWindow() is not window:
            window.activateWindow()
            self.app.processEvents()
            QTest.qWaitForWindowActive(window)

    def open_menu(self, title: str):
        """Click a title of the menu bar: the Data Browser comes to the front."""
        window = self.window
        self.activate(window)
        for bar in (window.menuBar(), window.second_menu_bar):
            for action in bar.actions():
                if action.text() == title:
                    place = bar.actionGeometry(action).center()
                    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=place)
                    self.addCleanup(action.menu().close)
                    return action.menu()
        raise AssertionError(title)

    def choose(self, title: str, text: str) -> None:
        menu = self.open_menu(title)
        [entry] = [action for action in menu.actions() if action.text().split("\t")[0] == text]
        self.assertTrue(entry.isEnabled(), text)
        QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(entry).center())
        self.app.processEvents()

    def test_tools_open_on_the_image_in_front(self) -> None:
        window = self.window
        self.assertEqual(window.workspace.selected_item_id(), self.selected.item_id)
        self.choose("Graph", "Slice Viewer")
        self.assertEqual(list(window.slice_viewer_windows), [self.front.item_id])
        window.slice_viewer_windows[self.front.item_id].close()
        self.activate(self.shown)
        self.choose("Analysis", "Particle Analysis…")
        [tool] = window.particle_analysis_windows
        self.addCleanup(tool.close)
        self.assertIn("front", tool.windowTitle())

    def test_the_selection_counts_once_the_list_is_used(self) -> None:
        window = self.window
        self.activate(window)
        tree = window.workspace.data_tree
        row = window.workspace._browser_items[self.selected.item_id]
        place = tree.visualItemRect(row).center()
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=place)
        self.choose("Graph", "Slice Viewer")
        self.assertEqual(list(window.slice_viewer_windows), [self.selected.item_id])
        window.slice_viewer_windows[self.selected.item_id].close()

    def test_undo_and_info_cursor_are_of_the_window_in_front(self) -> None:
        window = self.window
        folder = window.experiment.create_folder("Folder")
        window.move_experiment_item(self.selected.item_id, folder.folder_id)
        self.activate(self.shown)
        menu = self.open_menu("Edit")
        self.assertEqual(window.action_undo.text(), "Undo")  # no view to go back to
        menu.close()
        window.edit_undo()
        self.assertEqual(self.selected.parent_id, folder.folder_id)  # it moved back
        self.activate(self.shown)
        self.choose("Graph", "Info Cursor")
        self.assertTrue(info_cursor_for(self.shown).is_shown())
        # A key in the Data Browser is the Data Browser's again.
        self.activate(window)
        window.workspace.data_tree.setFocus()
        QTest.keyClick(window.workspace.data_tree, Qt.Key.Key_Z, CTRL)
        self.assertEqual(self.selected.parent_id, window.experiment.root_folder_id)


class NotebookTests(MainWindowTestCase):
    def test_a_title_that_is_taken_is_no_change_at_every_autosave(self) -> None:
        window, experiment = self.window, self.window.experiment
        experiment.add_notebook("Lab")
        other = experiment.add_notebook("Other")
        window.show_notebook(other.notebook_id)
        shown = window.notebook_windows[other.notebook_id]
        for typed, kept in (("Lab", "Lab_1"), ("XMCD of Fe ", "XMCD of Fe"), ("", "Untitled Notebook")):
            with self.subTest(typed=typed):
                shown.text_edit.setFocus()
                shown.title_edit.setText(typed)
                window._prepare_experiment_for_saving()  # what Save does first
                self.assertEqual(other.title, kept)
                # The window shows the title that is kept.
                self.assertEqual(shown.title_edit.text(), kept)
                self.assertEqual(shown.windowTitle(), f"Notebook - {kept}")
        # While the title is being typed the window leaves it alone.
        with patch.object(shown.title_edit, "hasFocus", return_value=True):
            shown.title_edit.setText("Lab ")
            window._prepare_experiment_for_saving()
            self.assertEqual((shown.title_edit.text(), other.title), ("Lab ", "Lab_1"))
            window._mark_experiment_clean()
            stamp = other.modified_utc
            window._prepare_experiment_for_saving()  # the autosaves that follow
            self.assertEqual(other.modified_utc, stamp)
            self.assertFalse(window._experiment_has_unsaved_changes())


class UnsavedMarkTests(MainWindowTestCase):
    """The mark in the title bar and the question on quitting: both when
    something changed that a save would keep, neither when nothing did."""

    def setUp(self) -> None:
        super().setUp()
        window = self.window
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        window._modified_timer.setInterval(0)
        window._windows_settle_timer.setInterval(0)
        window.show()
        self.first, self.second = (
            window.experiment.add_stack(image(name=name)).item_id for name in ("first", "second")
        )
        window._refresh_browser()

    def wait(self, condition) -> bool:
        deadline = time.monotonic() + 3.0
        while not condition() and time.monotonic() < deadline:
            QTest.qWait(5)
        return condition()

    def show(self, item_id: str):
        """Show an image; its window has its frame then."""
        shown = self.window.display_experiment_item(item_id)
        QTest.qWaitForWindowExposed(shown)
        self.app.processEvents()
        return shown

    def settled(self) -> bool:
        """No look at the mark is due."""
        window = self.window
        timers = (window._modified_timer, window._windows_settle_timer)
        return self.wait(lambda: not any(timer.isActive() for timer in timers))

    def mark_and_question(self) -> tuple[bool, bool]:
        self.assertTrue(self.settled())
        return self.window.isWindowModified(), self.window._experiment_has_unsaved_changes()

    def test_an_experiment_just_opened_has_no_changes(self) -> None:
        window = self.window
        for item_id in (self.first, self.second, self.first):
            window.display_experiment_item(item_id)
        path = self.folder / "windows.h5"
        self.assertTrue(window.save_experiment_file(path))
        self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        # The system gives the windows their places a moment later, or athina
        # moves them onto the screen.
        shown = window.stack_display_windows[self.first]
        shown.move(shown.x() + 1, shown.y() + 23)
        self.assertEqual(self.mark_and_question(), (False, False))

    def test_nor_when_it_is_saved_right_after_that(self) -> None:
        window = self.window
        path = self.folder / "windows.h5"
        self.assertTrue(window.save_experiment_file(path))
        window._windows_settle_timer.setInterval(5000)
        self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        window.experiment.add_stack(image(name="third"))
        self.assertTrue(window._experiment_has_unsaved_changes())
        self.assertTrue(window.save_experiment_file(path))
        self.assertFalse(window._experiment_has_unsaved_changes())

    def test_nor_when_opening_it_took_long(self) -> None:
        """The time for the windows was over before the program had heard what
        the system did with them."""
        window = self.window
        self.show(self.first)
        path = self.folder / "windows.h5"
        self.assertTrue(window.save_experiment_file(path))
        window._windows_settle_timer.setInterval(100)
        self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        time.sleep(0.4)
        window._windows_settle_timer.stop()
        window._windows_have_settled()  # as soon as the program is asked
        shown = window.stack_display_windows[self.first]
        shown.move(shown.x() + 1, shown.y() + 23)
        self.assertFalse(window._experiment_has_unsaved_changes())  # nor is it on quitting at once
        self.assertEqual(self.mark_and_question(), (False, False))
        # Moved from now on, it is the user's.
        shown.move(shown.x() + 40, shown.y())
        self.assertEqual(self.mark_and_question(), (True, True))

    def test_a_profile_measured_anew_after_open_is_no_change(self) -> None:
        """One that was hidden by a space as its image changed was saved as it
        was; it is measured again as its image comes to the front."""
        window = self.window
        shown = self.show(self.first)
        shown.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 6.0, 6.0))
        window.plot_z_profile()
        window._set_active_window(self.second, self.show(self.second))

        def record() -> dict:
            return window.z_profile_window._analysis_metadata["result"]

        record()["x_label"] = "before Rotate Axes"
        path = self.folder / "profile.h5"
        self.assertTrue(window.save_experiment_file(path))
        self.assertTrue(window.open_experiment_file(path))
        window._set_active_window(self.first, window.stack_display_windows[self.first])
        self.assertNotEqual(record()["x_label"], "before Rotate Axes")
        self.assertEqual(self.mark_and_question(), (False, False))

    def test_a_change_right_after_open_counts(self) -> None:
        window = self.window
        window.display_experiment_item(self.first)
        path = self.folder / "change.h5"
        for change in (
            lambda: window.save_dataset_note(self.first, "measured at 80 K"),
            lambda: window.display_experiment_item(self.second),
            lambda: window.stack_display_windows[self.first].set_frame(1),
        ):
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
            change()
            self.assertEqual(self.mark_and_question(), (True, True))

    def test_a_click_on_another_image_is_nothing_to_save(self) -> None:
        window = self.window
        shown = self.show(self.first)
        self.show(self.second)
        self.assertTrue(window.save_experiment_file(self.folder / "click.h5"))
        window._set_active_window(self.first, shown)
        window._schedule_modified_marker()
        self.assertEqual(window.active_window_id, self.first)
        self.assertEqual(self.mark_and_question(), (False, False))

    def test_what_quitting_asks_about_shows_in_the_title_bar(self) -> None:
        window = self.window
        shown = self.show(self.first)
        shown.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 6.0, 6.0))
        window.plot_z_profile()
        self.app.processEvents()
        self.assertTrue(window.save_experiment_file(self.folder / "mark.h5"))
        graph = window.z_profile_window.plot_widget.plotItem.vb
        for name, change in (
            ("zoom of a graph", lambda: graph.setRange(xRange=(0.2, 0.7), padding=0)),
            ("Lock", shown.chk_lock_levels.toggle),
            ("Operations panel closed", window.processing_window.hide),
            ("Operations panel shown", window._show_processing_window),
        ):
            with self.subTest(name):
                self.settled()
                window._mark_experiment_clean()
                change()
                self.assertEqual(self.mark_and_question(), (True, True))

    def test_a_closed_window_shows_in_the_title_bar(self) -> None:
        """One of two windows of an image, and a saved profile's: they have
        left the lists of windows by the time they are hidden."""
        window = self.window
        profile = window.experiment.add_profile(
            xr.DataArray(np.arange(6.0), dims=("x",), coords={"x": np.arange(6.0)}),
            name="curve", kind="saved_line_profile",
        )
        window.display_experiment_item(profile.item_id)
        self.show(self.first)
        second = self.show(self.first)
        [graph] = window.saved_profile_windows.values()
        self.assertTrue(window.save_experiment_file(self.folder / "closed.h5"))
        for name, closed in (("graph", graph), ("second window", second)):
            with self.subTest(name):
                self.settled()
                window._mark_experiment_clean()
                closed.close()
                self.assertEqual(self.mark_and_question(), (True, True))

    def test_a_dragged_window_is_looked_at_when_it_rests(self) -> None:
        """Comparing takes a tenth of a second with hundreds of datasets: each
        step of the way puts it off."""
        window = self.window
        shown = self.show(self.first)
        window._mark_experiment_clean()
        for dragged in (shown, window.processing_window):
            with patch.object(window, "_modified_timer") as timer:
                timer.isActive.return_value = True  # a look is due already
                dragged.move(dragged.x() + 20, dragged.y() + 5)
                self.app.processEvents()
                self.assertTrue(timer.start.called)

    def test_drift_settings_a_save_puts_in_are_no_change(self) -> None:
        """An experiment written by a script has none; a save that was given
        up, and every autosave, add them."""
        window = self.window
        experiment = Experiment()
        experiment.add_stack(image())
        path = save_experiment_hdf5(experiment, self.folder / "script.h5")
        self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        self.assertNotIn(ALIGNMENT_EXPERIMENT_METADATA_KEY, window.experiment.metadata)
        window._prepare_experiment_for_saving()  # what an autosave does first
        self.assertIn(ALIGNMENT_EXPERIMENT_METADATA_KEY, window.experiment.metadata)
        window._schedule_modified_marker()
        self.assertEqual(self.mark_and_question(), (False, False))
        # Changed by the user, they are a change.
        window.processing.chk_whole_pixels.toggle()
        self.assertTrue(window._experiment_has_unsaved_changes())

    def test_a_view_put_back_differs_in_the_last_digits(self) -> None:
        from pyathina.app_unsaved_changes import _seen_range

        # From a run of the program: Save As, then Open of the same file.
        self.assertEqual(
            _seen_range([-13.915588477889022, 13.815588477889023]),
            _seen_range([-13.91558847788902, 13.81558847788902]),
        )
        self.assertEqual(_seen_range([0.0, 10.0]), _seen_range([0.0, 9.999999999999998]))
        # A thousandth of what is seen is a change, wherever the axis is.
        self.assertNotEqual(_seen_range([700.0, 710.0]), _seen_range([700.01, 710.01]))
        self.assertNotEqual(_seen_range([2e-9, 5e-9]), _seen_range([2.003e-9, 5.003e-9]))
        self.assertEqual(_seen_range([3.0, 3.0]), [3.0, 3.0])


class ActiveImageTests(MainWindowTestCase):
    def test_closing_a_window_in_the_background_leaves_the_front_one_active(self) -> None:
        """On the Mac its close button closes it where it is; the tools then
        took the layer and the areas of another window than the one in front."""
        window = self.window
        for closed in (0, 1):  # the image's first window, and a second one
            with self.subTest(closed=closed):
                item_id = window.experiment.add_stack(image(4)).item_id
                shown = [window.display_experiment_item(item_id) for _ in range(3)]
                for layer, display in enumerate(shown, start=1):
                    display.set_frame(layer)
                window._set_active_window(item_id, shown[2])
                shown[closed].close()
                self.assertIs(window._active_context()[1], shown[2])
                window.save_active_layer()
                saved = window.experiment.items()[-1].stack.data
                np.testing.assert_array_equal(saved[0], image(4).data[3])
                # The front one closed: one of the others is active.
                shown[2].close()
                self.assertIs(window._active_context()[1], shown[1 - closed])

    def test_the_panel_has_the_layer_of_the_active_window(self) -> None:
        """The wheel turns the layers of a window behind the active one, and
        the drift reference and the STXM panel's Shown took that layer."""
        window = self.window
        item_id = window.experiment.add_stack(image(6)).item_id
        front, behind = (window.display_experiment_item(item_id) for _ in range(2))
        window._set_active_window(item_id, front)
        panel = window.processing
        front.set_frame(2)
        self.assertEqual((panel.spin_reference.value(), panel._stxm_frame), (2, 2))
        behind.set_frame(4)
        self.assertEqual((panel.spin_reference.value(), panel._stxm_frame), (2, 2))
        window._set_active_window(item_id, behind)
        self.assertEqual((panel.spin_reference.value(), panel._stxm_frame), (4, 4))
        behind.set_frame(5)
        self.assertEqual((panel.spin_reference.value(), panel._stxm_frame), (5, 5))

    def test_the_data_browser_marks_no_image_while_an_interactive_window_is_active(self) -> None:
        """The operations work on its preview then, which is no dataset."""
        window = self.window
        ids = [
            window.experiment.add_stack(image(1, name=name)).item_id for name in ("w1", "w2")
        ]
        window._refresh_browser()
        shown = window.display_experiment_item(ids[0])

        def marked() -> list[str]:
            rows = window.workspace._browser_items
            return [item_id for item_id in ids if rows[item_id].font(0).bold()]

        self.assertEqual(marked(), [ids[0]])
        sources = tuple(window.experiment.get(item_id) for item_id in ids)
        with patch.object(window, "_select_xmcd_sources", return_value=sources):
            window.open_interactive_xmcd()
        [preview] = window._interactive_xmcd_items
        self.addCleanup(window._interactive_xmcd_windows[preview].close)
        window._set_active_window(preview)
        self.assertEqual(window.active_window_id, preview)
        self.assertEqual(marked(), [])
        window._set_active_window(ids[0], shown)
        self.assertEqual(marked(), [ids[0]])


class PlaceOfAWindowTests(MainWindowTestCase):
    def test_a_window_put_back_stays_where_it_was(self) -> None:
        """At Open each image opens beside the Data Browser and then gets the
        place it was saved with, on another monitor perhaps. The nudge onto
        the Data Browser's screen, due once a window has its title bar, came
        last. (Here with one screen, whose margin the window is in.)"""
        window = self.window
        window.show()
        shown = QWidget()
        self.addCleanup(shown.deleteLater)
        shown.resize(180, 90)
        shown.show()
        shown.move(4, 60)
        self.app.processEvents()
        place, kept = shown.pos(), window._geometry_text(shown)
        for saved in (kept, ""):
            shown.hide()
            with patch("pyathina.window_placement.QTimer") as later:
                place_beside(shown, window)
                shown.show()
            [nudge] = [call.args[1] for call in later.singleShot.call_args_list]
            self.app.processEvents()
            window._restore_geometry_text(shown, saved)
            self.app.processEvents()
            nudge()
            self.app.processEvents()
            if saved:
                self.assertEqual(shown.pos(), place)
        # One that has no place of its own is kept on the screen.
        self.assertGreaterEqual(shown.x(), 12)


if __name__ == "__main__":
    unittest.main()
