"""The Window and Help menus, after Scripts, and the Operations menu
they took Spaces and Background Tasks from.

Window: Minimize (⌘M) and Zoom act on the front window, Window Title… (⌘Y)
too (tests/test_window_titles.py); Spaces, Background Tasks and Bring All to
Front; then every open athina window by title, grouped by kind, the front
one ticked; choosing one brings it to the front.
Help: the online manual, the keyboard shortcuts, the command palette, what
is new and where to report a problem. Entries run their command, so they
show its current key, and they are never moved by their words on macOS."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QMenu, QWidget

from pyathina.app_window_menus import (
    MANUAL_URL,
    REPORT_PROBLEM_URL,
    WHATS_NEW_URL,
)
from pyathina.models import ImageStack
from pyathina.shortcut_cheatsheet import CATEGORY_ORDER
from pyathina.ui_features import CommandPaletteDialog, add_menu_entry
from pyathina.window_titles import WINDOW_TITLE_SHORTCUT
from tests.main_window_case import MainWindowTestCase


def texts(menu: QMenu) -> list[str]:
    """The entries as the user sees them: '-' for a line (hidden lines
    left out), '(off)' after greyed-out entries, '✓' after ticked ones."""
    shown = []
    for action in menu.actions():
        if not action.isVisible():
            continue
        if action.isSeparator():
            shown.append("-")
            continue
        text = action.text()
        if not action.isEnabled():
            text += " (off)"
        if action.isChecked():
            text += " ✓"
        shown.append(text)
    return shown


# The words with which Qt on macOS moves an entry left to its default role
# (TextHeuristicRole) to the application menu: starting with these, or
# ending with "about" (qcocoamenuitem.mm, detectMenuRole).
QT_APPLICATION_MENU_WORDS = (
    "about", "config", "preference", "options", "setting", "setup", "quit",
    "exit",
)


def moved_by_qt(text: str) -> bool:
    caption = text.replace("&", "").casefold()
    return any(
        name.startswith(QT_APPLICATION_MENU_WORDS) or name.endswith("about")
        for name in (caption, caption.split("\t")[0])
    )


def menu_bar_entries(window) -> list[QAction]:
    """Every entry of the menu bar, submenus included, each menu filled as
    when it opens."""
    entries = []
    menus = list(window.menu_bar_menus())
    while menus:
        menu = menus.pop(0)
        menu.aboutToShow.emit()
        for action in menu.actions():
            if action.isSeparator():
                continue
            entries.append(action)
            if action.menu() is not None:
                menus.append(action.menu())
    return entries


class RolesWhenAdded(QMenu):
    """A menu that notes the role each entry has as it joins: on macOS, Qt
    places the entry (in the application menu, by its words) right then."""

    def __init__(self) -> None:
        super().__init__()
        self.roles: list[QAction.MenuRole] = []

    def actionEvent(self, event) -> None:
        if event.type() == QEvent.Type.ActionAdded:
            self.roles.append(event.action().menuRole())
        super().actionEvent(event)


class MenuEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_an_entry_has_its_role_before_it_joins_the_menu(self) -> None:
        menu = RolesWhenAdded()
        action = add_menu_entry(menu, "Settings & notes")
        self.assertEqual(menu.roles, [QAction.MenuRole.NoRole])
        self.assertEqual(action.text(), "Settings && notes")
        self.assertIs(action.parent(), menu)  # menu.clear() deletes it
        self.assertEqual(menu.actions(), [action])


class ReportAProblemTests(unittest.TestCase):
    def test_report_a_problem_opens_a_new_issue_on_github(self) -> None:
        """Problems go where the code, the manual and the app downloads are:
        GitHub (Report a Problem… opened a new issue on GitLab)."""
        self.assertEqual(
            REPORT_PROBLEM_URL,
            "https://github.com/evangelosgolias/pyathina/issues/new",
        )


class WindowAndHelpMenuTests(MainWindowTestCase):
    def setUp(self) -> None:
        # The menu lists every window of the application: hide those left
        # on screen by earlier tests (their main windows are closed).
        for widget in QApplication.topLevelWidgets():
            if widget.isVisible():
                widget.hide()
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def show_image(self, name: str):
        data = np.random.default_rng(len(name)).random((5, 8, 10)).astype(np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return display

    def window_menu(self, front=None) -> list[str]:
        with patch.object(self.window, "_front_window", return_value=front):
            self.window.window_menu.aboutToShow.emit()
        return texts(self.window.window_menu)

    def help_menu(self) -> list[str]:
        self.window.help_menu.aboutToShow.emit()
        return texts(self.window.help_menu)

    def entry(self, menu: QMenu, text: str) -> QAction:
        for action in menu.actions():
            if action.text().split("\t")[0] == text:
                return action
        raise AssertionError(f"{text!r} is not in {menu.title()}")

    def test_window_and_help_come_last_in_the_menu_bar(self) -> None:
        titles = [menu.title() for menu in self.window.menu_bar_menus()]
        self.assertEqual(
            titles,
            ["File", "Edit", "View", "Image", "Analysis", "Window", "Help"],
        )

    def test_window_opens_the_operations_panel(self) -> None:
        entries = texts(self.window.panels_menu)
        self.assertNotIn("Spaces", entries)
        self.assertNotIn("Background Tasks", entries)
        self.entry(self.window.window_menu, "Operations Panel").trigger()
        self.app.processEvents()
        self.assertTrue(self.window.processing_window.isVisible())

    def test_window_menu_commands(self) -> None:
        # No window open: the list and the line above it are not shown.
        self.assertEqual(
            self.window_menu(),
            [
                # Where the menus are part of the Data Browser, ⌘W does not
                # close it: it is athina itself (test_browser_window).
                "Close Window\tCtrl+W (off)",
                "Minimize\tCtrl+M",
                "Zoom",
                f"Window Title…\t{WINDOW_TITLE_SHORTCUT} (off)",
                "-",
                "Duplicate Graph\tShift+D (off)",
                "Save Graph… (off)",
                "Saved Graphs",
                "-",
                "Spaces",
                "Background Tasks",
                "-",
                "Data Browser\tCtrl+B",
                "Operations Panel",
                "Panels",
                "Scripts",
                "-",
                "Bring All to Front",
            ],
        )
        self.assertIs(
            self.entry(self.window.window_menu, "Spaces"),
            self.window.action_workplace_spaces,
        )
        self.entry(self.window.window_menu, "Background Tasks").trigger()
        self.app.processEvents()
        self.assertTrue(self.window.task_center.isVisible())
        self.window.action_workplace_spaces.trigger()
        self.app.processEvents()
        self.assertTrue(self.window.spaces_panel.isVisible())

    def test_open_windows_are_listed_by_kind_and_title(self) -> None:
        self.window.show()
        fe = self.show_image("Fe_L")
        self.show_image("b & c")  # "&" is shown, not a mnemonic
        self.window.run_command("line_profile")
        self.window.toggle_shortcut_cheatsheet()
        self.app.processEvents()
        graph = self.window.line_profile_window
        self.assertIsNotNone(graph)
        entries = self.window_menu(front=fe)
        listed = entries[entries.index("Bring All to Front") + 1:]
        self.assertEqual(
            listed,
            [
                "-",
                "athina Data Browser",  # "[*]" (unsaved) is not shown
                "-",
                "b && c",
                "Fe_L ✓",  # the front window
                "-",
                "Line profile",
                "-",
                "athina Operations Panel",  # opens with the Data Browser
                "Keyboard shortcuts",
            ],
        )
        checked = [
            action for action in self.window.window_menu.actions()
            if action.isChecked()
        ]
        self.assertEqual([action.text() for action in checked], ["Fe_L"])
        # Opening the menu again lists the windows once.
        self.assertEqual(self.window_menu(front=fe), entries)

    def test_windows_that_are_not_listed(self) -> None:
        self.window.show()
        hidden = self.show_image("hidden")
        hidden.hide()
        untitled = QWidget()
        untitled.show()
        popup = QMenu()
        popup.addAction("an entry")
        popup.setWindowTitle("a popup")
        popup.popup(self.window.pos())
        self.app.processEvents()
        try:
            entries = self.window_menu()
            self.assertEqual(
                entries[entries.index("Bring All to Front") + 1:],
                ["-", "athina Data Browser", "-", "athina Operations Panel"],
            )
        finally:
            popup.close()
            untitled.close()

    def test_choosing_a_window_brings_it_to_the_front(self) -> None:
        self.window.show()
        fe = self.show_image("Fe_L")
        fe.showMinimized()
        self.assertTrue(fe.isMinimized())
        self.window_menu()
        raised, activated = [], []
        with patch.object(QWidget, "raise_", lambda widget: raised.append(widget)), \
                patch.object(
                    QWidget, "activateWindow",
                    lambda widget: activated.append(widget),
                ):
            self.entry(self.window.window_menu, "Fe_L").trigger()
        self.assertFalse(fe.isMinimized())  # restored
        self.assertEqual(raised, [fe])
        self.assertEqual(activated, [fe])

    def test_a_window_deleted_after_the_menu_opened_is_skipped(self) -> None:
        other = QWidget()
        other.setWindowTitle("Notes")
        other.show()
        self.window_menu()
        action = self.entry(self.window.window_menu, "Notes")
        sip.delete(other)  # as Qt deletes a window that closed
        action.trigger()  # nothing to bring to the front; no error
        self.assertNotIn("Notes", self.window_menu())

    def test_minimize_and_zoom_act_on_the_front_window(self) -> None:
        self.window.show()
        fe = self.show_image("Fe_L")
        with patch.object(self.window, "_front_window", return_value=fe):
            self.window.run_command("minimize_window")
            self.assertTrue(fe.isMinimized())
            fe.showNormal()
            self.window.run_command("zoom_window")
            self.assertTrue(fe.isMaximized())
            self.window.run_command("zoom_window")  # back to its size
            self.assertFalse(fe.isMaximized())
        self.assertFalse(self.window.isMinimized())
        # No front window, or a menu in front: nothing happens.
        popup = QMenu()
        for front in (None, popup):
            with patch.object(self.window, "_front_window", return_value=front):
                self.window.run_command("minimize_window")
                self.window.run_command("zoom_window")
        self.assertFalse(popup.isMinimized())
        self.assertFalse(popup.isMaximized())

    def test_close_window_keeps_the_data_and_the_data_browser(self) -> None:
        # ⌘W: the only key that closed a window (⌘⌫) removed its dataset too.
        self.window.show()
        fe = self.show_image("Fe_L")
        items = len(self.window.experiment.items())
        with patch.object(self.window, "_front_window", return_value=fe):
            self.assertIn("Close Window\tCtrl+W", self.window_menu(fe)[0])
            self.window.run_command("close_window")
        self.app.processEvents()
        self.assertNotIn(fe, self.window.stack_display_windows.values())  # closed
        self.assertEqual(len(self.window.experiment.items()), items)
        with patch.object(self.window, "_front_window", return_value=self.window):
            self.window.close_front_window()  # the Data Browser stays
        self.assertTrue(self.window.isVisible())

    def test_bring_all_to_front_raises_every_window_the_front_one_last(self) -> None:
        self.window.show()
        fe = self.show_image("Fe_L")
        bc = self.show_image("b & c")
        minimized = self.show_image("minimized")
        minimized.showMinimized()
        raised = []
        with patch.object(QWidget, "raise_", lambda widget: raised.append(widget)), \
                patch.object(QWidget, "activateWindow", lambda widget: None), \
                patch.object(self.window, "_front_window", return_value=fe):
            self.window.run_command("bring_all_to_front")
        self.assertEqual(
            raised, [self.window, bc, fe, self.window.processing_window, fe]
        )
        self.assertTrue(minimized.isMinimized())  # stays in the Dock

    def test_help_menu(self) -> None:
        self.assertEqual(
            self.help_menu(),
            [
                "athina Manual",
                "Keyboard Shortcuts\tCtrl+Shift+H",
                "Search Commands…",  # (its keys are the entry's own)
                "Commands",
                "-",
                "What's New in athina",
                "Check for Updates…",
                "Report a Problem…",
            ],
        )
        opened = []

        def open_url(url) -> bool:
            opened.append(url.toString())
            return True

        with patch(
            "pyathina.app_window_menus.QDesktopServices.openUrl",
            side_effect=open_url,
        ):
            for text in ("athina Manual", "What's New in athina", "Report a Problem…"):
                self.entry(self.window.help_menu, text).trigger()
        self.assertEqual(opened, [MANUAL_URL, WHATS_NEW_URL, REPORT_PROBLEM_URL])
        self.assertTrue(WHATS_NEW_URL.startswith(MANUAL_URL))
        self.assertTrue(WHATS_NEW_URL.endswith("whats_new.html"))

    def test_a_page_that_does_not_open_is_reported(self) -> None:
        with patch(
            "pyathina.app_window_menus.QDesktopServices.openUrl", return_value=False
        ):
            self.window.run_command("manual")
        self.assertIn(MANUAL_URL, self.window.statusBar().currentMessage())

    def test_keyboard_shortcuts_and_the_command_palette(self) -> None:
        self.entry(self.window.help_menu, "Keyboard Shortcuts").trigger()
        self.app.processEvents()
        self.assertTrue(self.window.shortcut_cheatsheet.isVisible())
        # (The real window: it is given its place before it is shown.)
        with patch.object(CommandPaletteDialog, "exec") as shown:
            self.window.action_command_palette.trigger()
        shown.assert_called_once()
        self.assertIn(
            "Ctrl+K",
            [key.toString() for key in self.window.action_command_palette.shortcuts()],
        )

    def test_entries_show_the_shortcuts_as_they_are_now(self) -> None:
        self.window._command_shortcuts = {
            "minimize_window": "",
            "shortcut_cheatsheet": "Ctrl+Alt+H",
            "zoom_window": "Ctrl+Alt+Z",
        }
        self.window._install_command_shortcuts()
        self.window._rebuild_command_menus()
        self.assertEqual(
            self.entry(self.window.window_menu, "Minimize").text(), "Minimize"
        )
        self.assertEqual(
            self.entry(self.window.window_menu, "Zoom").text(), "Zoom\tCtrl+Alt+Z"
        )
        self.assertEqual(
            self.entry(self.window.help_menu, "Keyboard Shortcuts").text(),
            "Keyboard Shortcuts\tCtrl+Alt+H",
        )

    def test_entries_stay_in_their_menus_on_macos(self) -> None:
        # Qt moves entries whose words start with About, Preferences,
        # Settings, Setup, Options, Quit or Exit to the application menu,
        # unless their role says otherwise: window titles can be anything.
        self.window.show()
        self.show_image("Settings & options")
        self.show_image("Quit early")
        self.window_menu()
        for menu in (self.window.window_menu, self.window.help_menu):
            for action in menu.actions():
                if not action.isSeparator():
                    self.assertEqual(
                        action.menuRole(),
                        # The one entry meant for the application menu.
                        QAction.MenuRole.ApplicationSpecificRole
                        if action.text() == "Check for Updates…"
                        else QAction.MenuRole.NoRole,
                        action.text(),
                    )

    def test_no_menu_bar_entry_moves_to_the_application_menu(self) -> None:
        # Names Qt would move to the application menu in place of About,
        # Settings or Quit; Notebooks and Open Recent are rebuilt each time
        # they open, and deleting a moved entry hid that entry there.
        for title in ("Settings", "Setup & tips", "About the sample",
                      "Quit notes", "Exit plan", "Options", "Preferences",
                      "Config", "Notes about"):
            self.window.experiment.add_notebook(title)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "About").mkdir()
        recent = [Path(folder.name) / "Settings.h5", Path(folder.name) / "About" / "run.h5"]
        for path in recent:
            path.write_bytes(b"")
        self.window._recent_experiment_paths = [str(path) for path in recent]
        commands = list(self.window._commands)
        self.window._favorite_commands = set(commands)
        self.window._recent_commands = commands
        self.window._rebuild_command_menus()
        self.window.show()
        self.show_image("Settings & about")
        entries = menu_bar_entries(self.window)
        shown = [action.text() for action in entries]
        for text in ("Setup && tips", "About the sample", "Settings && about"):
            self.assertIn(text, shown)  # "&" shows as it is
        self.assertEqual(
            sum(text.startswith(("1. Settings.h5", "2. run.h5")) for text in shown), 2
        )
        self.assertEqual(
            [
                action.text() for action in entries
                if action.menuRole() == QAction.MenuRole.TextHeuristicRole
                and moved_by_qt(action.text())
            ],
            [],
        )
        # The entries athina itself puts in the application menu.
        self.assertEqual(
            [
                (action.text(), action.menuRole()) for action in entries
                if action.menuRole() not in (
                    QAction.MenuRole.TextHeuristicRole, QAction.MenuRole.NoRole
                )
            ],
            [
                ("Preferences...", QAction.MenuRole.PreferencesRole),
                ("Check for Updates…", QAction.MenuRole.ApplicationSpecificRole),
            ],
        )

    def test_an_entrys_key_runs_the_command_that_applies(self) -> None:
        """The Mac's menu bar takes ⌘I before the window in front does, for
        View > Info Cursor as long as that entry was last on. In the Data
        Browser the key is Show metadata's: nothing happened there once a
        command had run on an image or graph."""
        self.window.show()
        display = self.show_image("Fe_L")
        ran = []
        for command_id in ("info_cursor", "browser_info"):
            self.window._commands[command_id] = replace(
                self.window._commands[command_id],
                callback=lambda value=command_id: ran.append(value),
            )
        entry = self.window.subject_actions["info_cursor"]
        self.assertTrue(entry.text().endswith("\tCtrl+I"))
        workspace = self.window.workspace
        with patch.object(self.window, "_front_window", return_value=display):
            self.window.run_command("info_cursor")  # refreshes the menus
            self.assertTrue(entry.isEnabled())
            entry.trigger()
        self.assertEqual(ran, ["info_cursor", "info_cursor"])
        with (
            patch.object(self.window, "_front_window", return_value=self.window),
            patch.object(workspace, "data_tree_has_focus", return_value=True),
        ):
            entry.trigger()
        self.assertEqual(ran[2:], ["browser_info"])
        # Neither applies: nothing.
        display.close()
        self.app.processEvents()
        entry.setEnabled(True)
        with (
            patch.object(self.window, "_front_window", return_value=None),
            patch.object(workspace, "data_tree_has_focus", return_value=False),
            patch.object(self.window, "_info_cursor_window", return_value=None),
        ):
            entry.trigger()
        self.assertEqual(len(ran), 3)

    def test_commands_in_the_palette_and_the_cheatsheet(self) -> None:
        commands = self.window._commands
        for command_id in ("minimize_window", "zoom_window", "bring_all_to_front"):
            self.assertEqual(commands[command_id].category, "Workspace", command_id)
        for command_id in ("manual", "whats_new", "report_problem"):
            self.assertEqual(commands[command_id].category, "Help", command_id)
        self.assertIn("Help", CATEGORY_ORDER)
        self.assertEqual(
            self.window._effective_command_shortcuts()["minimize_window"], "Ctrl+M"
        )


if __name__ == "__main__":
    unittest.main()
