"""The subject menus (Data, Image, Drift, View, Profiles, Magnetism, STXM,
Analysis) between Edit and Utilities, which took the place of Operations and
Plot: entries run their command (its current shortcut shown, greyed out when
it does not apply) or click the panel button they stand for (enabled and
checked as it is); Window > Panels opens the panels."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QRectF
from PyQt6.QtWidgets import QInputDialog, QStyle

from pyathina.app_subject_menus import Button, Cmd, SUBJECT_MENUS, subject_entries
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class SubjectMenuTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def show_image(self, name: str = "Fe_L", shape=(5, 8, 10)):
        """Display a stack and make its window the active one."""
        data = np.random.default_rng(len(name)).random(shape).astype(np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return item_id, display

    def entries(self, title: str) -> list[str]:
        """A menu as the user sees it: '-' for a line, then its entries,
        with '(off)' after greyed-out ones."""
        menu = self.window.subject_menus[title]
        menu.aboutToShow.emit()
        return [
            "-"
            if action.isSeparator()
            else action.text() + ("" if action.isEnabled() else " (off)")
            for action in menu.actions()
        ]

    def enabled(self) -> dict[str, bool]:
        self.window.subject_menus["Profiles"].aboutToShow.emit()
        return {
            key: action.isEnabled()
            for key, action in self.window.subject_actions.items()
        }

    def action(self, key: str):
        return self.window.subject_actions[key]

    def test_the_analysis_tools_explain_themselves(self) -> None:
        for command_id in ("spectral_pca", "pca_background", "particle_analysis"):
            self.assertIn(
                "Uses the front image window, or the Data Browser selection.",
                self.action(command_id).toolTip(),
            )
        self.assertTrue(self.window.subject_menus["Analysis"].toolTipsVisible())

    def test_a_checkable_entry_shows_what_its_button_does(self) -> None:
        path = "processing.btn_draw_rectangle"
        action, button = self.action(path), self.window._subject_button(path)
        self.assertTrue(action.isCheckable())
        # The menu opened while the button was on; the button went off
        # since, so it takes no click.
        action.setEnabled(True)
        button.setEnabled(False)
        action.trigger()
        self.assertFalse(button.isChecked())
        self.assertFalse(action.isChecked())
        # A button that takes the click (its tool itself is not started:
        # without an image it would ask in a dialog).
        button.setEnabled(True)
        with patch.object(button, "click", lambda: button.setChecked(not button.isChecked())):
            action.trigger()
        self.assertTrue(button.isChecked())
        self.assertTrue(action.isChecked())
        button.setChecked(False)

    def test_a_row_of_their_own_where_the_menu_bar_is_in_the_window(self) -> None:
        bar = self.window.menuBar()
        row = self.window.subject_menu_bar
        if bar.isNativeMenuBar():  # the Mac: all of them in the menu bar
            self.assertIsNone(row)
            return
        # Windows and Linux (and offscreen): the menu bar holds File, Edit,
        # Utilities, Window and Help; the subject menus have a row of their
        # own at the top of the Data Browser.
        self.assertEqual(
            [action.text() for action in bar.actions()],
            ["File", "Edit", "Macros", "Utilities", "Window", "Help"],
        )
        self.assertEqual(
            [action.text() for action in row.actions()],
            ["Data", "Image", "Drift", "View", "Profiles", "Magnetism", "STXM", "Analysis"],
        )
        self.assertIs(self.window.workspace.layout().menuBar(), row)
        self.assertFalse(row.isNativeMenuBar())
        # Alt goes to the window's menu bar (File), not to the row.
        hint = QStyle.StyleHint.SH_MenuBar_AltKeyNavigation
        self.assertEqual(row.style().styleHint(hint, None, row), 0)
        # The menus are the window's: the row's style sheet stays off them.
        for menu in self.window.subject_menus.values():
            self.assertIs(menu.parent(), self.window)
            self.assertEqual(menu.styleSheet(), "")
        # The Browser keeps its size (as high as the screen has room for); the
        # row sits right under the menu bar, as wide as the window.
        self.window.show()
        self.app.processEvents()
        frame = self.window.frameGeometry().height() - self.window.height()
        room = self.window.screen().availableGeometry().height() - frame
        self.assertEqual((self.window.width(), self.window.height()), (580, min(820, room)))
        top = row.mapTo(self.window, QPoint(0, 0))
        self.assertEqual((top.x(), top.y()), (0, bar.geometry().bottom() + 1))
        self.assertEqual(row.width(), self.window.width())

    def test_the_menus_sit_between_edit_and_utilities(self) -> None:
        titles = [menu.title() for menu in self.window.menu_bar_menus()]
        self.assertEqual(
            titles,
            ["File", "Edit", "Data", "Image", "Drift", "View", "Profiles",
             "Magnetism", "STXM", "Analysis", "Macros", "Utilities", "Window", "Help"],
        )
        self.show_image()
        self.assertEqual(
            self.entries("Profiles"),
            [
                "Z-profile\tZ",
                "Line Profile\tL",
                "Plane Profile\tP",
                "XPS Profile",
                "XPS Profiles from Saved Settings",
                "Saved Profiles of This Image (off)",  # none saved yet
                "-",
                "Draw ROI",  # a submenu
                "-",
                "Save Graph…",
                "Saved Graphs",  # a submenu: the saved graphs by name
            ],
        )
        self.assertTrue(self.action("linked_view").isCheckable())
        self.assertFalse(self.action("z_profile").isCheckable())

    def test_every_entry_is_a_command_or_a_panel_button(self) -> None:
        for entry in subject_entries():
            if isinstance(entry, Cmd):
                self.assertIn(entry.command_id, self.window._commands, entry)
            elif isinstance(entry, Button):
                self.assertIsNotNone(self.window._subject_button(entry.path), entry)
        # Every button of the panels' command tabs has its entry.
        buttons = {entry.path for entry in subject_entries() if isinstance(entry, Button)}
        self.assertIn("processing.btn_flip_stack", buttons)
        self.assertIn("processing.waves_buttons.make", buttons)
        self.assertIn("one_d_operations.operations_bar.btn_formula", buttons)
        self.assertEqual([title for title, _ in SUBJECT_MENUS][0], "Data")

    def test_a_button_entry_clicks_its_button(self) -> None:
        button = self.window.processing.btn_flip_stack
        clicked = []
        button.clicked.connect(lambda: clicked.append(True))
        action = self.action("processing.btn_flip_stack")
        self.entries("Image")
        self.assertFalse(action.isEnabled())  # no image: as the button
        action.trigger()
        self.assertEqual(clicked, [])
        self.show_image()
        self.entries("Image")
        self.assertTrue(action.isEnabled())
        action.trigger()
        self.assertEqual(clicked, [True])
        # A button that is on or off: the entry is too.
        rectangle = self.action("processing.btn_draw_rectangle")
        self.entries("Profiles")
        self.assertTrue(rectangle.isCheckable())
        rectangle.trigger()
        self.entries("Profiles")
        self.assertTrue(self.window.processing.btn_draw_rectangle.isChecked())
        self.assertTrue(rectangle.isChecked())

    def test_panels_open_from_their_menus_and_window_panels(self) -> None:
        self.app.processEvents()  # the Operations panel opens at start
        self.assertEqual(
            [action.text() for action in self.window.panels_menu.actions() if action.text()],
            ["Profilers", "Drift Correction",
             "Image Processing", "Explore", "Magnetism", "STXM", "Make/Edit Data",
             "1D Data Processing", "4D Data Processing"],
        )
        self.window.panel_actions["drift"].trigger()
        self.app.processEvents()
        self.assertTrue(self.window.individual_processing_windows["drift"].isVisible())
        stxm_panel = next(
            action for action in self.window.subject_menus["STXM"].actions()
            if action.text() == "STXM Panel…"
        )
        stxm_panel.trigger()
        self.app.processEvents()
        self.assertTrue(self.window.individual_processing_windows["stxm"].isVisible())
        self.assertIn(
            "Clean Up Experiment…", [action.text() for action in self.window.file_menu.actions()]
        )

    def test_entries_grey_out_when_they_do_not_apply(self) -> None:
        plots = ("z_profile", "line_profile", "line_slice", "xps_profile",
                 "stxm_spectrum", "angle_histogram", "rgb_composite", "linked_view",
                 "saved_profiles_overview", "chunks_t_profile", "chunks_tz_map",
                 "domain_polar", "sum_rules")
        self.assertFalse(any(self.enabled()[key] for key in plots))  # nothing loaded
        self.show_image("Fe_L")
        enabled = self.enabled()
        for command_id in ("z_profile", "line_profile", "line_slice",
                           "xps_profile", "stxm_spectrum", "angle_histogram",
                           "rgb_composite", "linked_view"):
            self.assertTrue(enabled[command_id], command_id)
        for command_id in ("saved_profiles_overview", "chunks_t_profile",
                           "chunks_tz_map", "domain_polar", "sum_rules"):
            self.assertFalse(enabled[command_id], command_id)
        self.show_image("hs", shape=(3, 4, 5, 6))  # 4D, now the active one
        enabled = self.enabled()
        self.assertTrue(enabled["chunks_t_profile"])
        self.assertTrue(enabled["chunks_tz_map"])
        self.assertTrue(enabled["domain_polar"])  # two images now

    def test_entries_run_their_command(self) -> None:
        item_id, display = self.show_image()
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.entries("Profiles")  # opening the menu
        self.action("z_profile").trigger()
        profile = self.window.z_profile_window
        self.assertIsNotNone(profile)
        self.assertEqual(profile._y.size, 5)
        self.assertEqual(self.window._recent_commands[0], "z_profile")
        self.action("stxm_spectrum").trigger()  # the ROI spectrum
        self.assertIs(self.window.z_profile_window, profile)
        self.assertEqual(self.window._recent_commands[0], "stxm_spectrum")
        # A saved profile: its overview opens over the active image.
        self.window.save_z_profile()
        self.assertTrue(self.enabled()["saved_profiles_overview"])
        self.action("saved_profiles_overview").trigger()
        self.assertIn(item_id, self.window.saved_profile_overview_windows)

    def test_a_disabled_entry_does_nothing(self) -> None:
        self.entries("Profiles")
        self.action("z_profile").trigger()  # no image
        self.assertIsNone(self.window.z_profile_window)
        self.assertNotIn("z_profile", self.window._recent_commands)

    def test_linked_view_is_checked_while_the_active_image_is_linked(self) -> None:
        self.show_image("second")
        first_id, _display = self.show_image("first")
        action = self.action("linked_view")
        self.entries("View")
        self.assertFalse(action.isChecked())
        with patch.object(
            QInputDialog, "getItem",
            side_effect=lambda _parent, _title, _label, items, *args: (items[0], True),
        ):
            action.trigger()
        self.assertIn(first_id, self.window._linked_views)
        self.assertTrue(action.isChecked())
        action.trigger()  # unlinks
        self.assertNotIn(first_id, self.window._linked_views)
        self.assertFalse(action.isChecked())
        self.entries("View")
        self.assertFalse(action.isChecked())

    def test_linked_view_tells_two_windows_of_one_image_apart(self) -> None:
        # Both had one text in the list, and either choice linked the last.
        twice, _display = self.show_image("twice")
        self.window.display_experiment_item(twice)
        [first, second] = [
            key for key, window in self.window._all_stack_display_entries() if window.item_id == twice
        ]
        front, display = self.show_image("front")
        numbered = ["twice  [root/twice]  (window 1)", "twice  [root/twice]  (window 2)"]
        titled = ["twice  [root/twice]", "zoomed  [root/twice]"]
        for title, expected in (("", numbered), ("zoomed", titled)):
            self.window._stack_display_for_key(second).set_own_title(title)
            for choice, key in ((0, first), (1, second)):
                self.window._set_active_window(front, display)
                with patch.object(
                    QInputDialog, "getItem",
                    side_effect=lambda _parent, _title, _label, items, *args: (items[choice], True),
                ) as ask:
                    self.window.toggle_linked_view()
                self.assertEqual(ask.call_args.args[3], expected)
                self.assertEqual(self.window._linked_views[front], key)
                self.window._set_active_window(front, display)
                self.window.toggle_linked_view()

    def test_entries_show_the_shortcuts_as_they_are_now(self) -> None:
        self.window._command_shortcuts = {"z_profile": "Shift+Z", "line_profile": ""}
        self.window._install_command_shortcuts()
        self.window._rebuild_command_menus()
        texts = {
            key: action.text()
            for key, action in self.window.subject_actions.items()
        }
        self.assertEqual(texts["z_profile"], "Z-profile\tShift+Z")
        self.assertEqual(texts["line_profile"], "Line Profile")  # no key now
        self.assertEqual(texts["line_slice"], "Plane Profile\tP")



    def test_the_menu_copies_no_saved_analysis(self) -> None:
        # The Plot menu is refreshed after every command: finding whether
        # the image has saved profiles reads their records, no copies.
        item_id, display = self.show_image()
        display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 4.0, 4.0))
        self.window.plot_z_profile()
        self.window.save_z_profile()
        self.app.processEvents()
        with patch("pyathina.analysis.deepcopy", side_effect=AssertionError("copied")):
            self.assertTrue(self.window._active_has_saved_profiles())
            self.window._refresh_subject_menus()

if __name__ == "__main__":
    unittest.main()
