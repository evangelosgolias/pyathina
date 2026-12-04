"""The Plot menu: every plot in one list, in sections, between Operations
and Utilities. Entries run their command, show its current shortcut and
grey out when it does not apply; the command palette lists the same plots
under Plot."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication, QInputDialog

from pyathina.app import PLOT_MENU, MainWindow
from pyathina.models import ImageStack
from pyathina.shortcut_cheatsheet import CATEGORY_ORDER


class PlotMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def show_image(self, name: str = "Fe_L", shape=(5, 8, 10)):
        """Display a stack and make its window the active one."""
        data = np.random.default_rng(len(name)).random(shape).astype(np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return item_id, display

    def entries(self) -> list[str]:
        """The menu as the user sees it: '-- Section' for each section, then
        its entries, with '(off)' after greyed-out ones."""
        self.window.plot_menu.aboutToShow.emit()
        return [
            f"-- {action.text()}"
            if action.isSeparator()
            else action.text() + ("" if action.isEnabled() else " (off)")
            for action in self.window.plot_menu.actions()
        ]

    def enabled(self) -> dict[str, bool]:
        self.window.plot_menu.aboutToShow.emit()
        return {
            command_id: action.isEnabled()
            for command_id, action in self.window.plot_actions.items()
        }

    def test_the_menu_sits_between_operations_and_utilities(self) -> None:
        titles = [action.text() for action in self.window.menuBar().actions()]
        self.assertEqual(
            titles[titles.index("Operations"):titles.index("Utilities") + 1],
            ["Operations", "Plot", "Utilities"],
        )
        self.show_image()
        self.assertEqual(
            self.entries(),
            [
                "-- Profiles",
                "Z-profile\tZ",
                "Line profile\tL",
                "Plane profile\tP",
                "XPS profile",
                "Saved profiles of this image (off)",  # none saved yet
                "-- Time series",
                "t profile (4D) (off)",  # not a 4D stack
                "t–z map (4D) (off)",
                "-- Spectra",
                "OD spectrum (STXM)",
                "XMCD sum rules… (off)",  # needs two spectra of 8 energies
                "-- Angles",
                "Angle histogram",
                "Domain polar plot… (off)",  # needs two images
                "-- Images",
                "RGB composite…",
                "Linked view\tShift+L",
            ],
        )
        self.assertTrue(self.window.plot_actions["linked_view"].isCheckable())
        self.assertFalse(self.window.plot_actions["z_profile"].isCheckable())

    def test_entries_grey_out_when_they_do_not_apply(self) -> None:
        self.assertFalse(any(self.enabled().values()))  # nothing loaded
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
        self.window.plot_menu.aboutToShow.emit()  # opening the menu
        self.window.plot_actions["z_profile"].trigger()
        profile = self.window.z_profile_window
        self.assertIsNotNone(profile)
        self.assertEqual(profile._y.size, 5)
        self.assertEqual(self.window._recent_commands[0], "z_profile")
        self.window.plot_actions["stxm_spectrum"].trigger()  # the ROI spectrum
        self.assertIs(self.window.z_profile_window, profile)
        self.assertEqual(self.window._recent_commands[0], "stxm_spectrum")
        # A saved profile: its overview opens over the active image.
        self.window.save_z_profile()
        self.assertTrue(self.enabled()["saved_profiles_overview"])
        self.window.plot_actions["saved_profiles_overview"].trigger()
        self.assertIn(item_id, self.window.saved_profile_overview_windows)

    def test_a_disabled_entry_does_nothing(self) -> None:
        self.window.plot_menu.aboutToShow.emit()
        self.window.plot_actions["z_profile"].trigger()  # no image
        self.assertIsNone(self.window.z_profile_window)
        self.assertNotIn("z_profile", self.window._recent_commands)

    def test_linked_view_is_checked_while_the_active_image_is_linked(self) -> None:
        self.show_image("second")
        first_id, _display = self.show_image("first")
        action = self.window.plot_actions["linked_view"]
        self.window.plot_menu.aboutToShow.emit()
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
        self.window.plot_menu.aboutToShow.emit()
        self.assertFalse(action.isChecked())

    def test_entries_show_the_shortcuts_as_they_are_now(self) -> None:
        self.window._command_shortcuts = {"z_profile": "Shift+Z", "line_profile": ""}
        self.window._install_command_shortcuts()
        self.window._rebuild_command_menus()
        texts = {
            command_id: action.text()
            for command_id, action in self.window.plot_actions.items()
        }
        self.assertEqual(texts["z_profile"], "Z-profile\tShift+Z")
        self.assertEqual(texts["line_profile"], "Line profile")  # no key now
        self.assertEqual(texts["line_slice"], "Plane profile\tP")

    def test_the_palette_lists_the_same_plots_under_plot(self) -> None:
        commands = self.window._commands
        for _title, entries in PLOT_MENU:
            for command_id, _text in entries:
                self.assertIn(command_id, commands)
                # Linked view links two image windows: a View setting.
                expected = "View" if command_id == "linked_view" else "Plot"
                self.assertEqual(commands[command_id].category, expected, command_id)
        self.assertEqual(commands["chunks_t_profile"].label, "t profile (4D)")
        self.assertIn("Plot", CATEGORY_ORDER)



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
            self.window._refresh_plot_menu()

if __name__ == "__main__":
    unittest.main()
