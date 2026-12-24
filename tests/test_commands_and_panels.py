"""Tests of commands, their keys, the menus and the operations panels."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QRect, Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QGroupBox, QMessageBox, QScrollArea

from pyathina.app_commands import COMMAND_SHORTCUTS_SETTINGS_KEY
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.settings import app_settings
from pyathina.theme import tokens as theme_tokens
from pyathina.ui_features import ShortcutEditorDialog, UserCommand
from tests.main_window_case import MainWindowTestCase


class CommandsAndPanelsTests(MainWindowTestCase):
    """Commands and their keys (the shortcut editor, the cheat sheet, the
    Command Palette, favorites), the menus, and the operations panels."""

    def test_command_shortcuts_have_athina_defaults(self) -> None:
        shortcuts = self.window._effective_command_shortcuts()

        self.assertEqual(shortcuts["average"], "A")
        self.assertEqual(shortcuts["background"], "B")
        self.assertEqual(shortcuts["auto_drift"], "D")
        self.assertEqual(shortcuts["manual_drift"], "Shift+D")
        self.assertEqual(shortcuts["z_profile"], "Z")
        self.assertEqual(shortcuts["line_profile"], "L")
        self.assertEqual(shortcuts["range_panel"], "R")
        self.assertEqual(shortcuts["save_view"], "Shift+S")
        self.assertEqual(shortcuts["apply_view"], "S")
        self.assertEqual(shortcuts["apply_display_settings"], "Shift+C")
        self.assertNotIn("save_display_defaults", shortcuts)
        self.assertEqual(shortcuts["unpack_to_sources"], "Ctrl+Shift+U")
        self.assertEqual(
            self.window._shortcut_to_command["D"],
            "auto_drift",
        )

    def test_command_shortcuts_persist_custom_and_cleared_values(self) -> None:
        self.window._command_shortcuts = {
            "average": "Alt+A",
            "background": "",
        }
        self.window._save_command_shortcuts()

        settings = app_settings()
        stored = json.loads(
            str(settings.value(COMMAND_SHORTCUTS_SETTINGS_KEY))
        )

        self.assertEqual(stored["average"], "Alt+A")
        self.assertEqual(stored["background"], "")
        loaded = self.window._load_command_shortcuts()
        self.assertEqual(loaded["average"], "Alt+A")
        self.assertEqual(loaded["background"], "")

    def _shortcut_editor(self) -> ShortcutEditorDialog:
        return ShortcutEditorDialog(
            list(self.window._commands.values()),
            self.window._effective_command_shortcuts(),
            self.window._command_default_shortcuts(),
            self.window,
        )

    def test_shortcut_editor_accepts_the_defaults(self) -> None:
        # ⌘I is athina's for two commands that work in different places:
        # the metadata in the Data Browser, cursor A in other windows.
        dialog = self._shortcut_editor()
        with patch("pyathina.ui_features.QMessageBox.warning") as warning:
            dialog._accept_if_valid()
        warning.assert_not_called()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        # A key the user gives two commands is still a conflict.
        dialog = self._shortcut_editor()
        dialog._editors["fft"].setKeySequence(QKeySequence("Ctrl+I"))
        with patch("pyathina.ui_features.QMessageBox.warning") as warning:
            dialog._accept_if_valid()
        warning.assert_called_once()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_shortcut_editor_takes_one_stroke(self) -> None:
        # A second key in the cell made "Ctrl+J, Ctrl+U", which was saved and
        # shown and never ran: it replaces the first now.
        dialog = self._shortcut_editor()
        editor = dialog._editors["average"]
        editor.clear()
        for key in (Qt.Key.Key_J, Qt.Key.Key_U):
            QTest.keyClick(editor, key, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(dialog.shortcuts()["average"], "Ctrl+U")

    def test_a_users_key_stays_theirs_over_a_new_default(self) -> None:
        # Bound before ⌘T opened the drawing tools: the user's key wins.
        self.window._command_shortcuts = {"fft": "Ctrl+T"}
        self.window._install_command_shortcuts()
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual(shortcuts["fft"], "Ctrl+T")
        self.assertNotIn("drawing_tools", shortcuts)
        self.assertEqual(self.window._shortcut_to_commands["Ctrl+T"], ["fft"])
        # Once the editor saved every key, the user's choices stand as they are.
        self.window._command_shortcuts = {"fft": "Shift+F", "drawing_tools": "Ctrl+T"}
        self.assertEqual(
            self.window._effective_command_shortcuts()["drawing_tools"], "Ctrl+T"
        )

    def test_command_shortcut_triggers_registered_callback(self) -> None:
        called = []
        self.window._commands["test_shortcut"] = UserCommand(
            "test_shortcut",
            "Test shortcut",
            lambda: called.append(True),
            "Tests",
            None,
            "Alt+T",
        )
        self.window._install_command_shortcuts()

        QTest.keyClick(
            self.window,
            Qt.Key.Key_T,
            Qt.KeyboardModifier.AltModifier,
        )

        self.assertEqual(called, [True])

    def test_fft_button_and_shift_f_make_name_fft(self) -> None:
        defaults = self.window._command_default_shortcuts()
        self.assertEqual(defaults["fft"], "Shift+F")
        self.assertFalse(defaults.get("fft_filter"))  # it had ⇧F before
        self.assertEqual(self.window._shortcut_to_command.get("Shift+F"), "fft")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.default_rng(0).random((2, 4, 6)), name="ring")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertTrue(self.window.processing.btn_fft.isEnabled())
        self.window.processing.btn_fft.click()
        saved = [item for item in self.window.experiment.items() if item.name == "ring_fft"]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].kind, "FFT")
        self.assertEqual(saved[0].full_stack.data.shape, (2, 4, 6))
        self.assertIsNotNone(self.window.stack_display_windows.get(saved[0].item_id))
        records = saved[0].full_stack.data_array.attrs["pyathina_image_operations"]
        self.assertEqual(records[-1]["operation"], "fft")

    def test_shift_x_opens_interactive_xmcd_for_two_selected_datasets(self) -> None:
        self.assertEqual(
            self.window._command_default_shortcuts()["interactive_xmcd"],
            "Shift+X",
        )
        self.assertEqual(
            self.window._shortcut_to_command.get("Shift+X"),
            "interactive_xmcd",
        )
        first = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="first")
        )
        second = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="second")
        )
        command = self.window._commands["interactive_xmcd"]
        with patch.object(
            self.window.workspace, "selected_item_ids", return_value=[first]
        ):
            self.assertFalse(command.is_enabled())
        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[first, second],
        ), patch.object(self.window, "open_interactive_xmcd") as open_xmcd:
            self.assertTrue(command.is_enabled())
            self.window._commands["interactive_xmcd"] = replace(
                command, callback=open_xmcd
            )
            self.window.run_command("interactive_xmcd")
        open_xmcd.assert_called_once()

    def test_x_shortcut_calculates_xmcd_from_two_layer_top_graph(self) -> None:
        data = np.array(
            [
                [[3.0, 0.0], [2.0, 4.0]],
                [[1.0, 0.0], [2.0, 2.0]],
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="pair")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertEqual(
            self.window._shortcut_to_command.get("X"),
            "xmcd",
        )
        before = {item.item_id for item in self.window.experiment.items()}

        with patch.object(QMessageBox, "information") as information:
            self.window.run_command("xmcd")

        information.assert_not_called()
        created = [
            item
            for item in self.window.experiment.items()
            if item.item_id not in before
        ]
        self.assertEqual(len(created), 1)
        result = created[0]
        self.assertEqual(result.name, "pair_xmcd")
        assert result.stack is not None
        np.testing.assert_allclose(
            result.stack.data[0],
            [[0.5, np.nan], [0.0, 1.0 / 3.0]],
        )
        history = result.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual(history[-1]["operation"], "two_layer_xmcd")
        self.assertEqual(history[-1]["w1"]["indices"], [0])
        self.assertEqual(history[-1]["w2"]["indices"], [1])

    def test_console_icon_toggles_python_console(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.btn_console.icon().isNull())
        workspace.btn_console.click()
        self.assertTrue(self.window.python_console_window.isVisible())
        workspace.btn_console.click()
        self.assertFalse(self.window.python_console_window.isVisible())

    def test_shortcut_cheatsheet_opens_from_db_button_and_lists_shortcuts(self) -> None:
        from pyathina.shortcut_cheatsheet import native_shortcut_text

        self.assertEqual(
            self.window._command_default_shortcuts()["shortcut_cheatsheet"],
            "Ctrl+Shift+H",
        )
        self.assertEqual(
            self.window._shortcut_to_command.get("Ctrl+/"),
            "shortcut_cheatsheet",
        )
        self.window.workspace.btn_shortcuts.click()
        panel = self.window.shortcut_cheatsheet
        self.assertTrue(panel.isVisible())
        entries = {(entry.keys, entry.description) for entry in panel.entries()}
        self.assertIn(
            (native_shortcut_text("Ctrl+R"), "Rename selected item"),
            entries,
        )
        self.assertIn(
            (native_shortcut_text("Ctrl+K"), "Search and run any command"),
            entries,
        )
        self.assertIn(("Scroll", "Step through the layers of a stack"), entries)
        self.assertEqual(panel.tree.topLevelItem(0).text(0), "Data Browser")

        panel.filter_edit.setText("drift")
        shown = panel.visible_descriptions()
        self.assertTrue(any("drift" in text.casefold() for text in shown))
        self.assertNotIn("Rename selected item", shown)

        self.window.toggle_shortcut_cheatsheet()
        self.assertFalse(panel.isVisible())

    def test_cmd_slash_works_however_the_layout_types_the_slash(self) -> None:
        from PyQt6.QtGui import QKeyEvent

        control = Qt.KeyboardModifier.ControlModifier
        shift = Qt.KeyboardModifier.ShiftModifier
        option = Qt.KeyboardModifier.AltModifier
        cases = (
            (Qt.Key.Key_Slash, control, "/"),  # US layout
            (Qt.Key.Key_Slash, control | shift, "/"),  # Swedish: Shift+7
            (Qt.Key.Key_7, control | shift, "/"),  # physical key reported
            (Qt.Key.Key_Slash, control | option, "/"),  # Option layouts
            (Qt.Key.Key_H, control | shift, "H"),  # letter fallback
        )
        for key, modifiers, text in cases:
            event = QKeyEvent(QEvent.Type.KeyPress, key, modifiers, text)
            self.assertIn(
                "shortcut_cheatsheet",
                [
                    self.window._shortcut_to_command.get(sequence)
                    for sequence in self.window._shortcut_candidates_from_event(event)
                ],
                (key, modifiers, text),
            )
        # Letters keep their exact meaning: Shift+D is not D.
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_D, shift, "D")
        self.assertEqual(
            self.window._shortcut_candidates_from_event(event),
            ["Shift+D"],
        )

    def test_shortcut_cheatsheet_shows_customised_shortcuts(self) -> None:
        from pyathina.shortcut_cheatsheet import native_shortcut_text

        self.window._command_shortcuts["browser_rename"] = "Ctrl+Shift+R"
        self.window._install_command_shortcuts()
        self.window.toggle_shortcut_cheatsheet()
        panel = self.window.shortcut_cheatsheet
        keys = {
            entry.description: entry.keys for entry in panel.entries()
        }
        self.assertEqual(
            keys["Rename selected item"],
            native_shortcut_text("Ctrl+Shift+R"),
        )
        with patch.object(self.window, "show_shortcut_editor") as editor:
            panel.edit_requested.disconnect()
            panel.edit_requested.connect(editor)
            panel.btn_edit.click()
        editor.assert_called_once()

    def test_data_browser_shortcut_defaults(self) -> None:
        defaults = self.window._command_default_shortcuts()
        expected = {
            "browser_display": "Return",
            "browser_rename": "Ctrl+R",
            "browser_remove": "Ctrl+Backspace",
            "browser_new_folder": "Ctrl+Shift+N",
            "browser_info": "Ctrl+I",
            "browser_details": "Space",
            "current_data_folder": "Ctrl+F",
            "browser_filter": "Ctrl+Shift+F",
            "browser_duplicate": "Ctrl+D",
            "browser_make_stack": "Ctrl+Shift+M",
        }
        for command_id, shortcut in expected.items():
            self.assertEqual(defaults[command_id], shortcut, command_id)
        self.assertEqual(
            self.window._shortcut_to_command.get("Del"),
            "browser_remove",
        )
        self.assertNotIn("F", self.window._shortcut_to_command)
        self.assertEqual(
            self.window.workspace.action_rename.shortcut().toString(),
            "Ctrl+R",
        )

    def test_search_commands_button_opens_command_palette(self) -> None:
        self.assertIn("Search commands", self.window.processing.btn_search_commands.text())
        with patch.object(self.window, "show_command_palette") as show:
            self.window.processing.command_palette_requested.disconnect()
            self.window.processing.command_palette_requested.connect(show)
            self.window.processing.btn_search_commands.click()
        show.assert_called_once()

    def test_xmcd_button_uses_two_layer_front_graph(self) -> None:
        data = np.array([[[3.0, 2.0]], [[1.0, 2.0]]])
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="button-pair")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch.object(QMessageBox, "information") as information:
            self.window.processing.btn_calculate_xmcd.click()

        information.assert_not_called()
        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "button-pair_xmcd"
        )
        np.testing.assert_allclose(saved.stack.data[0], [[0.5, 0.0]])

    def test_xmcd_button_prefers_two_selected_images_over_front_stack(self) -> None:
        stack_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 2, 2)), name="front-pair")
        )
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 2, 2), 3.0), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 2, 2), 1.0), name="second")
        )
        self.window.display_experiment_item(stack_id)
        self.window._set_active_window(stack_id)
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)
        with patch("pyathina.app_xmcd.XMCDSourceDialog", return_value=dialog):
            self.window.processing.btn_calculate_xmcd.click()

        names = [item.name for item in self.window.experiment.items()]
        self.assertNotIn("front-pair_xmcd", names)
        saved = next(
            item for item in self.window.experiment.items() if item.name == "xmcd"
        )
        np.testing.assert_allclose(saved.stack.data, 0.5)

    def test_xmcd_button_explains_sources_for_other_front_graphs(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 2, 2)), name="three-layers")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        before = len(self.window.experiment.items())

        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[item_id],
        ), patch.object(QMessageBox, "information") as information:
            self.window.processing.btn_calculate_xmcd.click()

        information.assert_called_once()
        self.assertIn("two-layer stack", information.call_args.args[2])
        self.assertEqual(len(self.window.experiment.items()), before)

    def test_l_shortcut_opens_profile_window_and_starts_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-line")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_window:
            self.window.run_command("line_profile")

        self.assertIsNotNone(self.window.line_profile_window)
        self.assertTrue(self.window.line_profile_window.isVisible())
        show_window.assert_called_once()
        self.assertIs(show_window.call_args.args[1], display)
        self.assertTrue(self.window.processing.chk_line_roi.isChecked())
        self.assertTrue(display.viewer._line_draw_mode)

    def test_analysis_tools_are_analysis_menu_entries(self) -> None:
        self.assertFalse(hasattr(self.window, "experimental_window"))
        texts = [action.text() for action in self.window.analysis_tool_actions]
        self.assertEqual(
            texts,
            ["Spectral PCA / Clusters…", "Robust PCA Background…", "Particle Analysis…"],
        )
        menu = self.window.subject_menus["Analysis"].actions()
        first = menu.index(self.window.analysis_tool_actions[0])
        last = menu.index(self.window.analysis_tool_actions[-1])
        self.assertTrue(menu[first - 1].isSeparator())
        self.assertTrue(menu[last + 1].isSeparator())

    def test_operations_tabs_can_launch_as_individual_panels(self) -> None:
        page, title = self.window.processing.tab_pages["xmcd"]
        callback = MagicMock()
        self.window.processing.combination_metadata_toggled.connect(
            callback
        )

        self.window._show_individual_processing_window("xmcd")

        individual = self.window.individual_processing_windows[
            "xmcd"
        ]
        self.assertTrue(individual.isVisible())
        self.assertEqual(
            individual.windowTitle(),
            f"athina {title} Panel",
        )
        self.assertIs(individual.centralWidget(), page)
        self.assertIs(page.parent(), individual)
        self.assertTrue(page.isVisible())
        self.assertGreater(page.size().width(), 0)
        self.assertGreater(page.size().height(), 0)
        self.assertEqual(self.window.processing.tabs.indexOf(page), -1)
        self.window.processing.btn_toggle_comb_metadata.click()
        callback.assert_called_once_with(True)

        self.window._show_processing_window()

        self.assertFalse(individual.isVisible())
        # STXM is not one of its tabs unless chosen in Preferences.
        self.assertEqual(self.window.processing.tabs.count(), 6)
        self.assertEqual(
            [
                self.window.processing.tabs.tabText(index)
                for index in range(self.window.processing.tabs.count())
            ],
            [
                "Profilers",
                "Drift",
                "Processing",
                "Explore",
                "Magnetism",
                "Make/Edit data",
            ],
        )

    def test_explore_images_is_an_individual_panel_with_view_controls(
        self,
    ) -> None:
        page, title = self.window.processing.tab_pages["explore_images"]
        image_page = self.window.processing.tab_pages["image_processing"][0]

        self.assertEqual(title, "Explore")
        for button in (
            self.window.processing.btn_save_roi_view,
            self.window.processing.btn_apply_roi_view,
            self.window.processing.btn_linked_view,
            self.window.processing.btn_rotate_image_from_metadata,
        ):
            self.assertTrue(page.isAncestorOf(button))
            self.assertFalse(image_page.isAncestorOf(button))

        self.window._show_individual_processing_window("explore_images")
        individual = self.window.individual_processing_windows[
            "explore_images"
        ]
        self.assertTrue(individual.isVisible())
        self.assertEqual(
            individual.windowTitle(),
            "athina Explore Panel",
        )
        self.assertIs(individual.centralWidget(), page)

    def test_operations_panels_fit_smaller_monitors_and_scroll(self) -> None:
        for page, _title in self.window.processing.tab_pages.values():
            self.assertIsInstance(page, QScrollArea)
            self.assertTrue(page.widgetResizable())
            self.assertEqual(page.minimumSize().width(), 0)
            self.assertEqual(page.minimumSize().height(), 0)
            self.assertIsNotNone(page.widget())

        panel_window = self.window.processing_window
        panel_window.show()
        self.app.processEvents()
        available = QRect(80, 60, 380, 440)
        panel_window._fit_to_available_geometry(available)
        self.app.processEvents()

        self.assertLessEqual(panel_window.frameGeometry().width(), 380)
        self.assertLessEqual(panel_window.frameGeometry().height(), 440)
        self.assertGreaterEqual(panel_window.frameGeometry().left(), 80)
        self.assertGreaterEqual(panel_window.frameGeometry().top(), 60)
        self.assertLessEqual(panel_window.frameGeometry().right(), 459)
        self.assertLessEqual(panel_window.frameGeometry().bottom(), 499)

        for panel_id in self.window.processing.tab_pages:
            self.window._show_individual_processing_window(panel_id)
            individual = self.window.individual_processing_windows[panel_id]
            individual._fit_to_available_geometry(available)
            self.app.processEvents()
            self.assertLessEqual(individual.frameGeometry().width(), 380)
            self.assertLessEqual(individual.frameGeometry().height(), 440)
            individual.hide()
            self.window.processing.attach_tab(panel_id)

        one_d = self.window.one_d_operations_window
        one_d.show()
        self.app.processEvents()
        one_d._fit_to_available_geometry(QRect(20, 30, 300, 360))
        self.app.processEvents()
        self.assertLessEqual(one_d.frameGeometry().width(), 300)
        self.assertLessEqual(one_d.frameGeometry().height(), 360)
        self.assertEqual(
            self.window.one_d_operations.btn_baseline.text(),
            "Baseline...",
        )
        self.assertEqual(
            self.window.one_d_operations.btn_background.text(),
            "Background...",
        )

        for spin in (
            self.window.processing.spin_reference,
            self.window.processing.spin_upsample,
            self.window.processing.spin_workers,
        ):
            self.assertLessEqual(spin.width(), 86)
            self.assertIn(theme_tokens().disabled_text, spin.styleSheet())
        self.assertEqual(
            self.window.processing.btn_manual_drift.text(),
            "Manual drift",
        )
        self.assertEqual(
            self.window.processing.btn_set_manual_anchor.text(),
            "Anchor",
        )
        self.assertEqual(
            self.window.processing.btn_apply_saved_drift.text(),
            "Apply saved",
        )
        self.assertEqual(
            self.window.processing.btn_apply_saved_drift.toolTip(),
            "Apply saved drift correction",
        )
        for button in (
            self.window.processing.btn_apply_saved_drift,
            self.window.processing.btn_restore,
            self.window.processing.btn_operations_restore,
            self.window.processing.btn_save_roi_view,
            self.window.processing.btn_apply_roi_view,
        ):
            self.assertGreater(button.maximumWidth(), 10000)
            self.assertEqual(button.maximumHeight(), 32)
        for button in (
            self.window.processing.btn_apply_saved_drift,
            self.window.processing.btn_restore,
            self.window.processing.btn_operations_restore,
            self.window.processing.btn_save_roi_view,
        ):
            self.assertIn("border-radius: 6px", button.styleSheet())
            self.assertIn("padding: 2px 8px", button.styleSheet())

    def test_utility_menus_are_grouped_under_utilities(self) -> None:
        top_level = [
            action.text()
            for action in self.window.menuBar().actions()
            if action.text()
        ]
        self.assertIn("Utilities", top_level)
        for title in ("Notebooks", "Scripting", "Commands"):
            self.assertNotIn(title, top_level)

        utilities_menu = next(
            action.menu()
            for action in self.window.menuBar().actions()
            if action.text() == "Utilities"
        )
        # The photoemission database comes first, not in a submenu.
        first = utilities_menu.actions()[0]
        self.assertIs(first, self.window.action_xps_reference)
        self.assertEqual(first.text(), "Photoemission database...")
        self.assertIsNone(first.menu())
        utility_titles = [
            action.text()
            for action in utilities_menu.actions()
            if action.menu() is not None
        ]
        self.assertEqual(utility_titles, ["Notebooks", "Scripting", "Commands"])
        self.assertIs(self.window.notebooks_menu.parent(), utilities_menu)
        self.assertIs(self.window.scripting_menu.parent(), utilities_menu)
        self.assertIs(self.window.commands_menu.parent(), utilities_menu)

    def test_commands_track_favorites_and_recent_usage(self) -> None:
        self.window.set_command_favorite("tasks", True)
        self.window.run_command("tasks")

        self.assertIn("tasks", self.window._favorite_commands)
        self.assertEqual(self.window._recent_commands[0], "tasks")
        self.assertTrue(self.window.task_center.isVisible())

    def test_window_panels_lists_every_panel(self) -> None:
        titles = [menu.title() for menu in self.window.menu_bar_menus()]
        self.assertNotIn("Operations", titles)  # its commands are in the subject menus
        self.assertNotIn("Plot", titles)
        entries = [
            "-" if action.isSeparator() else action.text()
            for action in self.window.panels_menu.actions()
        ]
        self.assertEqual(
            entries,
            [
                "Profilers", "Drift Correction", "Image Processing",
                "Explore", "Magnetism", "STXM", "Make/Edit Data", "-",
                "1D Data Processing", "4D Data Processing",
            ],
        )

    def test_control_labels_and_menu_structure(self) -> None:
        self.assertEqual(
            self.window.processing.chk_profile_roi.text(),
            "Set Rectangular ROI",
        )
        self.assertEqual(
            self.window.processing.chk_line_roi.text(),
            "Set Line ROI",
        )
        self.assertFalse(hasattr(self.window.processing, "spin_line_width"))
        self.assertTrue(hasattr(self.window.processing, "btn_draw_line"))
        self.assertTrue(hasattr(self.window.processing, "btn_draw_rectangle"))
        self.assertEqual(
            self.window.processing.chk_operations_roi.text(),
            "Set Rectangular ROI",
        )
        self.assertEqual(
            self.window.processing.btn_save_roi_view.text(),
            "Save view",
        )
        self.assertEqual(
            self.window.processing.btn_apply_roi_view.text(),
            "Apply view",
        )
        self.assertFalse(
            hasattr(self.window.workspace, "btn_load_folder_elsewhere")
        )
        self.assertFalse(
            hasattr(self.window.workspace, "btn_load_elsewhere")
        )
        self.assertEqual(
            self.window.workspace.btn_load_selected.text(),
            "Load",
        )
        self.assertEqual(
            self.window.workspace.btn_browse_experiment.text(),
            "Browse…",
        )
        self.assertEqual(
            self.window.workspace.btn_load_stack.text(),
            "Load as stack",
        )
        self.assertEqual(
            self.window.workspace.btn_load_id_stack.text(),
            "Load ID…",
        )
        root_item = self.window.workspace.data_tree.topLevelItem(0)
        self.assertEqual(root_item.text(0), "root")
        self.assertTrue(root_item.font(0).bold())
        menu_names = [menu.title() for menu in self.window.menu_bar_menus()]
        self.assertEqual(
            menu_names[:5], ["File", "Edit", "Data", "Image", "Drift"]
        )
        file_menu = self.window.menuBar().actions()[0].menu()
        self.assertEqual(
            [action.text() for action in file_menu.actions() if action.text()],
            [
                "New Experiment",
                "Open Experiment…",
                "Open Recent",
                "Open Example Experiment",
                "Save Experiment",
                "Save Experiment As…",
                "Revert Changes…",
                "Clean Up Experiment…",
                "Scan List…",
                "Import",
                "Export",
            ],
        )
        self.assertEqual(
            [
                action.text()
                for action in self.window.export_menu.actions()
            ],
            ["Image/stack…", "Graphics…", "Profile as TXT…"],
        )

    def test_1d_operations_panel_has_inline_smoothing_controls(self) -> None:
        panel = self.window.one_d_operations
        self.assertTrue(panel.operations_bar.btn_smoothing.isHidden())
        self.assertFalse(panel.btn_apply_smoothing.isEnabled())
        self.assertFalse(panel.btn_background.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("loess")
        )
        self.assertTrue(panel.spin_smoothing_span.isEnabled())
        self.assertTrue(panel.spin_smoothing_robust.isEnabled())
        self.assertFalse(panel.spin_smoothing_window.isEnabled())
        self.assertFalse(panel.edit_smoothing_coefficients.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("savitzky_golay")
        )
        self.assertTrue(panel.spin_smoothing_window.isEnabled())
        self.assertTrue(panel.spin_smoothing_polynomial.isEnabled())
        self.assertFalse(panel.spin_smoothing_sigma.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("custom")
        )
        self.assertTrue(panel.edit_smoothing_coefficients.isEnabled())
        self.assertFalse(panel.spin_smoothing_window.isEnabled())

        class DummyProfile:
            def __init__(self) -> None:
                self.plot_widget = QGroupBox()

            def _operation_profile_data(self):
                return np.arange(5), np.arange(5), []

        dummy = DummyProfile()
        self.addCleanup(dummy.plot_widget.close)
        panel.set_profile_target(dummy, label="dummy")
        self.assertTrue(panel.btn_apply_smoothing.isEnabled())
        self.assertTrue(panel.btn_background.isEnabled())


if __name__ == "__main__":
    unittest.main()
