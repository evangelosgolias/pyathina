"""Tests of Workplace Spaces, through the main window."""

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
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina.app_spaces import PINNED_SPACE_TAG, WORKPLACE_SPACES_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class WorkplaceSpacesTests(MainWindowTestCase):
    """Workplace Spaces: assigning and pinning windows, and showing and hiding
    them by space."""

    def test_spaces_icon_toggles_spaces_panel(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.btn_spaces.icon().isNull())
        workspace.btn_spaces.click()
        self.assertTrue(self.window.spaces_panel.isVisible())
        workspace.btn_spaces.click()
        self.assertFalse(self.window.spaces_panel.isVisible())

    def test_workplace_spaces_assign_and_pin_windows(self) -> None:
        self.window.show_workplace_spaces()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="space-image")
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(20)
        display = self.window.stack_display_windows[item_id]
        state = self.window.experiment.metadata[
            WORKPLACE_SPACES_METADATA_KEY
        ]
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("Review", True),
        ):
            self.window.create_workplace_space()
        self.assertFalse(display.isVisible())

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(
            state["assignments"][f"image:{item_id}"],
            "Review",
        )
        self.assertTrue(display.isVisible())

        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.AltModifier,
        )
        self.assertEqual(
            state["assignments"][f"image:{item_id}"],
            PINNED_SPACE_TAG,
        )
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.NoModifier,
        )
        self.assertTrue(display.isVisible())
        self.assertTrue(self.window.processing_window.isVisible())

    def test_workplace_spaces_is_independent_window_menu_panel(self) -> None:
        # Named workplace layouts were removed; Spaces manages windows.
        self.assertFalse(hasattr(self.window, "layout_menu"))
        self.assertNotIn("save_layout", self.window._commands)
        self.window.action_workplace_spaces.trigger()
        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertEqual(
            self.window.spaces_panel.windowTitle(),
            "athina Spaces",
        )
        self.assertNotIn(
            self.window.spaces_panel,
            [
                page
                for page, _title in self.window.processing.tab_pages.values()
            ],
        )

    def test_opening_spaces_leaves_a_closed_operations_panel_closed(self) -> None:
        # The user's report: opening Spaces opened the Operations panel too.
        self.app.processEvents()  # the start's own Show Operations
        self.window.processing_window.close()
        for open_spaces in (
            self.window.action_workplace_spaces.trigger,  # Window > Spaces
            self.window.workspace.btn_spaces.click,  # the Data Browser's button
            lambda: self.window.run_command("workplace_spaces"),  # its key
        ):
            open_spaces()
            self.app.processEvents()
            self.assertTrue(self.window.spaces_panel.isVisible())
            self.assertFalse(self.window.processing_window.isVisible())
            self.window.spaces_panel.close()
        # Choosing a space (and showing its windows) does not open it either.
        self.window.show_workplace_spaces()
        self.window._workplace_space_row_clicked(0, Qt.KeyboardModifier.NoModifier)
        self.app.processEvents()
        self.assertFalse(self.window.processing_window.isVisible())
        # Window > Operations Panel still opens it.
        self.window.run_command("processing")
        self.assertTrue(self.window.processing_window.isVisible())

    def test_workplace_spaces_do_not_show_utility_panels(self) -> None:
        self.window.one_d_operations_window.hide()
        self.window.task_center.hide()
        self.window._spaces_last_window = self.window.one_d_operations_window

        self.window.show_workplace_spaces()
        self.app.processEvents()

        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())
        self.assertEqual(
            self.window.spaces_panel.lbl_window.text(),
            "Top window: none",
        )

        self.window.set_workplace_space_mode("all")
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())

        self.window._show_task_center()
        self.app.processEvents()
        self.assertTrue(self.window.task_center.isVisible())
        self.window.task_center.hide()
        self.window._workplace_spaces_state()["mode"] = "space"
        self.window.set_workplace_space_mode("all")
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())

    def test_workplace_spaces_move_linked_view_windows_together(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 6, 7)), name="space-linked-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 6, 7)), name="space-linked-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        self.window._link_views(first_id, second_id)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{first_id}": "Main",
            f"image:{second_id}": "Main",
        }
        self.window._spaces_last_window = first

        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.assertEqual(state["assignments"][f"image:{first_id}"], "Review")
        self.assertEqual(state["assignments"][f"image:{second_id}"], "Review")

    def test_workplace_spaces_unlinked_views_move_independently(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 6, 7)), name="space-unlinked-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 6, 7)), name="space-unlinked-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        self.window._link_views(first_id, second_id)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{first_id}": "Main",
            f"image:{second_id}": "Main",
        }
        self.window._spaces_last_window = first
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.window._unlink_view(first_id)
        self.window._spaces_last_window = first
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.assertNotIn(first_id, self.window._linked_views)
        self.assertNotIn(second_id, self.window._linked_views)
        self.assertEqual(state["assignments"][f"image:{first_id}"], "Main")
        self.assertEqual(
            state["assignments"][f"image:{second_id}"],
            "Review",
        )

    def test_workplace_spaces_move_profile_and_source_together(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-source",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        self.assertIsNotNone(profile)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Review")
        self.assertEqual(state["assignments"]["live_profile:line"], "Review")

        self.window._spaces_last_window = profile
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.assertEqual(state["assignments"]["live_profile:line"], "Main")

    def test_workplace_spaces_hide_preserves_live_line_profile_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-hide",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 1
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }
        self.window._apply_workplace_space_visibility()
        self.app.processEvents()

        self.assertFalse(display.isVisible())
        self.assertFalse(self.window.line_profile_window.isVisible())
        self.assertFalse(
            getattr(
                self.window.line_profile_window,
                "_suppress_hidden_signal_once",
                False,
            )
        )
        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.line_roi.isVisible())

        state["active_index"] = 0
        self.window._apply_workplace_space_visibility()
        self.app.processEvents()

        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.line_roi.isVisible())

    def test_closed_source_does_not_reopen_live_profile_with_spaces(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-reopen",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()
        self.assertTrue(self.window.line_profile_window.isVisible())

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        display.close()
        self.app.processEvents()

        self.assertNotIn("live_profile:line", state["assignments"])
        self.assertFalse(self.window.line_profile_window.isVisible())
        self.assertEqual(
            getattr(self.window.line_profile_window, "_source_display_item_id", ""),
            "",
        )

        self.window.display_experiment_item(item_id)
        self.app.processEvents()

        self.assertIn(item_id, self.window.stack_display_windows)
        self.assertFalse(self.window.line_profile_window.isVisible())

    def test_hidden_live_profile_does_not_move_or_reopen_with_source(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-hidden-move",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        self.assertTrue(profile.isVisible())

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        profile.close()
        self.app.processEvents()
        self.assertFalse(profile.isVisible())

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.app.processEvents()

        self.assertEqual(state["assignments"][f"image:{item_id}"], "Review")
        self.assertNotEqual(
            state["assignments"].get("live_profile:line"),
            "Review",
        )
        self.assertFalse(profile.isVisible())

    def test_space_double_click_requests_rename(self) -> None:
        self.window.show_workplace_spaces()
        viewport = self.window.spaces_panel.list_spaces.viewport()
        item_rect = self.window.spaces_panel.list_spaces.visualItemRect(
            self.window.spaces_panel.list_spaces.item(0)
        )
        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("Renamed", True),
        ):
            QTest.mouseDClick(
                viewport,
                Qt.MouseButton.LeftButton,
                pos=item_rect.center(),
            )
        self.assertEqual(
            self.window._workplace_spaces_state()["spaces"][0]["name"],
            "Renamed",
        )

    # ------------------------------------------------ Spaces: who joins where
    def _space_image(self, name: str) -> str:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name=name)
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(20)
        return item_id

    def _two_spaces(self, active: int = 0) -> dict:
        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = active
        state["mode"] = "space"
        return state

    def test_window_opened_while_spaces_closed_joins_the_selected_space(self) -> None:
        self.assertFalse(self.window.spaces_panel.isVisible())
        item_id = self._space_image("joins-main")
        state = self.window._workplace_spaces_state()
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.window.show_workplace_spaces()
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())

    def test_reopened_window_from_a_hidden_space_moves_and_shows(self) -> None:
        state = self._two_spaces(active=0)
        self.window.show_workplace_spaces()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="was-in-review")
        )
        state["assignments"][f"image:{item_id}"] = "Review"
        with patch.object(self.window, "notify") as notify:
            self.window.display_experiment_item(item_id)
            QTest.qWait(20)
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.assertIn("Review", notify.call_args.args[0])

    def test_a_second_window_keeps_its_space_when_the_first_closes(self) -> None:
        # It went to the space of the window closed (2026-12-13).
        state = self._two_spaces(active=0)
        self.window.show_workplace_spaces()
        item_id = self._space_image("in both")
        first = self.window.stack_display_windows[item_id]
        no_keys = Qt.KeyboardModifier.NoModifier
        self.window._workplace_space_row_clicked(1, no_keys)
        second = self.window.display_experiment_item(item_id)
        key = f"image_instance:{second.display_id}"
        self._wait_until(lambda: key in state["assignments"])
        self.window._workplace_space_row_clicked(0, no_keys)
        self.assertEqual((first.isVisible(), second.isVisible()), (True, False))

        first.close()

        self.assertIs(self.window.stack_display_windows[item_id], second)
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Review")
        self.assertNotIn(key, state["assignments"])
        self.window._workplace_space_row_clicked(1, no_keys)
        self.assertTrue(second.isVisible())
        self.window._workplace_space_row_clicked(0, no_keys)
        self.assertFalse(second.isVisible())

        # One in no space does not join that of the window closed either.
        third = self.window.display_experiment_item(item_id)
        self._wait_until(lambda: f"image_instance:{third.display_id}" in state["assignments"])
        state["assignments"].pop(f"image_instance:{third.display_id}")
        second.close()
        self.assertIs(self.window.stack_display_windows[item_id], third)
        self.assertNotIn(f"image:{item_id}", state["assignments"])

    def test_reopening_an_experiment_keeps_window_spaces(self) -> None:
        main_id = self._space_image("in-main")
        review_id = self._space_image("in-review")
        state = self._two_spaces(active=0)
        state["assignments"][f"image:{review_id}"] = "Review"
        saved = dict(state["assignments"])
        path = Path(tempfile.mkdtemp()) / "spaces.h5"
        self.addCleanup(lambda: path.parent.exists() and __import__("shutil").rmtree(path.parent))
        self.assertTrue(self.window.save_experiment_file(path))
        for panel_open in (False, True):
            if panel_open:
                self.window.show_workplace_spaces()
            else:
                self.window.spaces_panel.close()
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            QTest.qWait(50)
            state = self.window._workplace_spaces_state()
            self.assertEqual(state["assignments"], saved, f"panel open: {panel_open}")
        # With Spaces open, the saved view applies: Review windows are hidden.
        self.assertTrue(self.window.stack_display_windows[main_id].isVisible())
        self.assertFalse(self.window.stack_display_windows[review_id].isVisible())

    def test_live_profiles_in_a_space_not_selected_come_back_after_open(self) -> None:
        # A z-profile and a line profile in "Main", saved with "Review"
        # selected: they were left out of the layout and gone after Open.
        state = self._two_spaces(active=0)
        self.window.show_workplace_spaces()
        data = 10.0 * np.arange(3.0)[:, None, None] + np.ones((3, 8, 1)) * np.arange(9.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="A"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.6, 1.6, 2.8, 2.8)  # columns 2 to 4
        self.window.plot_z_profile()
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(7.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.assertTrue(self._wait_until(
            lambda: {"live_profile:z", "live_profile:line"} <= set(state["assignments"])
        ))
        state["active_index"] = 1
        self.window._apply_workplace_space_visibility()
        self.assertFalse(self.window.z_profile_window.isVisible())
        path = Path(tempfile.mkdtemp()) / "spaces.h5"
        self.addCleanup(lambda: path.parent.exists() and __import__("shutil").rmtree(path.parent))
        self.assertTrue(self.window.save_experiment_file(path))
        self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        z_profile = self.window.z_profile_window
        line = self.window.line_profile_window
        self.assertIsNotNone(z_profile)
        self.assertIsNotNone(line)
        self.assertFalse(z_profile.isVisible())  # "Review" is still selected
        self.assertFalse(line.isVisible())
        state = self.window._workplace_spaces_state()
        state["active_index"] = 0
        self.window._apply_workplace_space_visibility()
        self.assertTrue(z_profile.isVisible())
        self.assertTrue(line.isVisible())
        np.testing.assert_allclose(z_profile._y, [3.0, 13.0, 23.0])

    def test_a_profile_of_a_removed_dataset_in_a_hidden_space_stays_closed(self) -> None:
        # Its window was hidden by the space when its dataset went: the
        # layout kept it, and it came back after Open, showing the old values.
        state = self._two_spaces(active=0)
        self.window.show_workplace_spaces()
        data = 10.0 * np.arange(3.0)[:, None, None] + np.ones((3, 8, 1)) * np.arange(9.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="A"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.6, 1.6, 2.8, 2.8)
        self.window.plot_z_profile()
        self.assertTrue(self._wait_until(lambda: "live_profile:z" in state["assignments"]))
        state["active_index"] = 1
        self.window._apply_workplace_space_visibility()
        self.assertFalse(self.window.z_profile_window.isVisible())
        self.assertIn("z_profile", self.window._live_profile_layout_state())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([item_id])
        QTest.qWait(10)
        self.assertIsNone(self.window.experiment.get(item_id))
        self.assertNotIn("z_profile", self.window._live_profile_layout_state())

    def test_opening_spaces_keeps_visible_windows_without_a_space(self) -> None:
        item_id = self._space_image("legacy")
        state = self.window._workplace_spaces_state()
        state["assignments"].clear()  # e.g. an older experiment file
        self.window.show_workplace_spaces()
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")

    def test_opening_spaces_does_not_reopen_a_closed_console(self) -> None:
        # The console joins the selected space when it opens. Closed, it
        # stays there (hidden), and opening Spaces used to show it again.
        workspace = self.window.workspace
        workspace.btn_console.click()
        QTest.qWait(20)
        console = self.window.python_console_window
        state = self.window._workplace_spaces_state()
        self.assertEqual(state["assignments"]["python_console"], "Main")
        workspace.btn_console.click()  # closed by the user
        workspace.btn_spaces.click()
        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertFalse(console.isVisible())
        self.window.set_workplace_space_mode("all")  # every open window
        self.assertFalse(console.isVisible())

    def test_a_window_a_space_hid_then_closed_by_the_user_stays_closed(self) -> None:
        state = self._two_spaces(active=1)
        self.window.show_workplace_spaces()
        self.window.workspace.btn_console.click()  # opens in "Review"
        QTest.qWait(20)
        console = self.window.python_console_window
        self.assertEqual(state["assignments"]["python_console"], "Review")
        no_keys = Qt.KeyboardModifier.NoModifier
        self.window._workplace_space_row_clicked(0, no_keys)  # "Main" hides it
        self.assertFalse(console.isVisible())
        self.window.workspace.btn_console.click()  # opened here by the user
        self.assertTrue(console.isVisible())
        self.window.workspace.btn_console.click()  # and closed
        self.window._workplace_space_row_clicked(1, no_keys)  # back to "Review"
        self.assertFalse(console.isVisible())

    def test_orphans_button_counts_and_stands_out_while_hidden(self) -> None:
        from pyathina.theme import ROLE_PROPERTY

        kept_id = self._space_image("kept")
        orphan_id = self._space_image("orphan")
        state = self._two_spaces(active=1)
        state["assignments"][f"image:{kept_id}"] = "Main"
        state["assignments"][f"image:{orphan_id}"] = "Review"
        self.window.show_workplace_spaces()
        button = self.window.spaces_panel.btn_orphans
        self.assertEqual(button.text(), "Orphans")
        self.assertEqual(button.property(ROLE_PROPERTY), "neutral")
        # Deleting "Review" leaves its window in no space, hidden.
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes):
            self.window.delete_active_workplace_space()
        orphan = self.window.stack_display_windows[orphan_id]
        self.assertFalse(orphan.isVisible())
        self.assertEqual(button.text(), "Orphans (1)")
        self.assertEqual(button.property(ROLE_PROPERTY), "attention")
        self.assertIn("hidden", button.toolTip())
        # Showing the orphans: no longer hidden, so no alert.
        self.window.set_workplace_space_mode("orphans")
        self.assertTrue(orphan.isVisible())
        self.assertEqual(button.text(), "Orphans (1) ✓")
        self.assertEqual(button.property(ROLE_PROPERTY), "neutral")
        # Closing the orphan window clears the count.
        orphan.close()
        QTest.qWait(30)
        self.assertEqual(button.text(), "Orphans ✓")

    def test_a_panel_on_its_own_stays_in_every_space(self) -> None:
        main = self.window
        state = self._two_spaces(active=0)
        main.show_workplace_spaces()
        self._space_image("w1")
        panels = [main._show_individual_processing_window(name) for name in ("drift", "stxm")]
        main._workplace_space_row_clicked(1, Qt.KeyboardModifier.NoModifier)
        self.assertEqual([panel.isVisible() for panel in panels], [True, True])
        self.assertFalse([key for key in state["assignments"] if "panel" in key])
        # The panel in front is no window to move.
        last = main._spaces_last_window
        main.eventFilter(panels[0], QEvent(QEvent.Type.WindowActivate))
        self.assertIs(main._spaces_last_window, last)

    def test_the_windows_of_the_tools_stay_in_every_space(self) -> None:
        main = self.window
        self._two_spaces(active=0)
        main.show_workplace_spaces()
        main.show_rgb_composite([self._space_image("Fe")])
        main._workplace_space_row_clicked(1, Qt.KeyboardModifier.NoModifier)
        self.assertTrue(main.rgb_composite_window.isVisible())


if __name__ == "__main__":
    unittest.main()
