"""Preferences > Workspace > Tabs in the Operations window: the panels that
Operations > Operations window (all tabs) shows (STXM and the 1D and 4D data
processing panels are out unless chosen). A panel left out still opens on
its own from the Operations menu; a panel open on its own goes back to the
Operations window when its window closes only if it is one of its tabs."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtWidgets import QApplication

from pyathina.preferences import (
    DEFAULT_OPERATIONS_WINDOW_PANELS,
    OPERATIONS_WINDOW_PANELS,
    PREFERENCES_KEY,
    Preferences,
    PreferencesDialog,
)
from tests.main_window_case import MainWindowTestCase

# The tabs by default (Make/Edit data: Igor's Data menu).
DEFAULT_TABS = ["Profilers", "Drift", "Processing", "Explore", "Magnetism", "Make/Edit data"]


class _Settings:
    """Stands in for QSettings: one stored value."""

    def __init__(self, raw="") -> None:
        self.raw = raw

    def value(self, _key, _default=None):
        return self.raw

    def setValue(self, _key, value) -> None:
        self.raw = value

    def sync(self) -> None:
        pass


class OperationsWindowPreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_default_and_what_is_read_back(self) -> None:
        self.assertEqual(
            Preferences().operations_window_panels,
            ("profilers", "drift", "image_processing", "explore_images", "xmcd", "waves"),
        )
        self.assertEqual(DEFAULT_OPERATIONS_WINDOW_PANELS, Preferences().operations_window_panels)

        def read(stored):
            raw = __import__("json").dumps({"operations_window_panels": stored})
            return Preferences.load(_Settings(raw)).operations_window_panels

        # In the Operations window's order; unknown panels dropped.
        self.assertEqual(read(["stxm", "nonsense", "profilers"]), ("profilers", "stxm"))
        self.assertEqual(read(["four_d", "one_d"]), ("one_d", "four_d"))
        # Nothing valid (the window would be empty) or not a list: default.
        self.assertEqual(read([]), DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.assertEqual(read(["nonsense"]), DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.assertEqual(read("stxm"), DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.assertEqual(
            Preferences.load(_Settings("")).operations_window_panels,
            DEFAULT_OPERATIONS_WINDOW_PANELS,
        )
        settings = _Settings()
        Preferences(operations_window_panels=("drift", "one_d")).save(settings)
        self.assertEqual(Preferences.load(settings).operations_window_panels, ("drift", "one_d"))

    def test_the_group_in_preferences_workspace(self) -> None:
        dialog = PreferencesDialog(Preferences())
        self.addCleanup(dialog.deleteLater)
        group = dialog.operations_window_panels
        self.assertEqual(group.title(), "Tabs in the Operations window")
        self.assertEqual(
            [check.text() for check in group.checks.values()],
            [text for _panel_id, text, _shown in OPERATIONS_WINDOW_PANELS],
        )
        self.assertEqual(
            [check.text() for check in group.checks.values()][-4:],
            ["STXM", "Make/Edit data", "1D data processing", "4D data processing"],
        )
        self.assertEqual(group.value(), DEFAULT_OPERATIONS_WINDOW_PANELS)
        for panel_id in ("stxm", "one_d", "four_d"):
            self.assertFalse(group.checks[panel_id].isChecked())
        # The last one left cannot be turned off.
        group.setValue(("drift",))
        self.assertFalse(group.checks["drift"].isEnabled())
        self.assertTrue(group.checks["stxm"].isEnabled())
        group.checks["stxm"].setChecked(True)
        self.assertTrue(group.checks["drift"].isEnabled())
        self.assertEqual(dialog.preferences().operations_window_panels, ("drift", "stxm"))
        group.checks["drift"].setChecked(False)
        self.assertFalse(group.checks["stxm"].isEnabled())
        dialog.restore_defaults()
        self.assertEqual(group.value(), DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.assertTrue(all(check.isEnabled() for check in group.checks.values()))


class OperationsWindowTabsTests(MainWindowTestCase):
    CLEAR_SETTINGS = (PREFERENCES_KEY,)

    def tab_texts(self) -> list[str]:
        tabs = self.window.processing.tabs
        return [tabs.tabText(index) for index in range(tabs.count())]

    def choose(self, *panel_ids: str) -> None:
        """Preferences > Workspace > Tabs in the Operations window, then
        Apply."""
        dialog = PreferencesDialog(Preferences.load(self.window.settings))
        self.addCleanup(dialog.deleteLater)
        dialog.applied.connect(self.window._apply_preferences)
        dialog.operations_window_panels.setValue(panel_ids)
        dialog.apply()

    def menu_action(self, text: str):
        """Window > Panels > text."""
        return next(
            action for action in self.window.panels_menu.actions()
            if action.text() == text
        )

    def test_stxm_is_left_out_and_opens_on_its_own(self) -> None:
        self.window._show_processing_window()
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)
        page = self.window.processing.panel_page("stxm")
        self.menu_action("STXM").trigger()
        stxm = self.window.individual_processing_windows["stxm"]
        self.assertTrue(stxm.isVisible())
        self.assertIs(stxm.centralWidget(), page)
        # Operations window (all tabs) leaves it open on its own.
        self.window._show_processing_window()
        self.assertTrue(stxm.isVisible())
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)
        # Closed, it does not become a tab, and opens again on its own.
        stxm.close()
        self.assertFalse(stxm.isVisible())
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)
        self.menu_action("STXM").trigger()
        self.assertTrue(stxm.isVisible())
        self.assertIs(stxm.centralWidget(), page)

    def test_tabs_chosen_apply_at_once(self) -> None:
        self.window._show_processing_window()
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS, "stxm")
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS[:5], "STXM", "Make/Edit data"])
        self.assertEqual(  # in the Operations window's order
            Preferences.load(self.window.settings).operations_window_panels,
            ("profilers", "drift", "image_processing", "explore_images", "xmcd", "stxm", "waves"),
        )
        self.choose("drift", "xmcd", "stxm")
        self.assertEqual(self.tab_texts(), ["Drift", "Magnetism", "STXM"])
        # Left out, Profilers still opens on its own.
        self.menu_action("Profilers").trigger()
        profilers = self.window.individual_processing_windows["profilers"]
        self.assertTrue(profilers.isVisible())
        self.assertIs(profilers.centralWidget(), self.window.processing.panel_page("profilers"))
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS)
        # Open on its own when chosen again: it comes back once closed.
        self.assertTrue(profilers.isVisible())
        self.assertEqual(self.tab_texts(), DEFAULT_TABS[1:])
        profilers.close()
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)

    def test_one_d_and_four_d_data_processing_as_tabs(self) -> None:
        window = self.window
        one_d_panel = window.one_d_operations
        four_d_page = window.processing.four_d_page
        one_d_window = window.one_d_operations_window
        four_d_window = window.four_d_processing_window
        self.assertIs(one_d_window.centralWidget(), one_d_panel)
        self.assertIs(four_d_window.centralWidget(), four_d_page)
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS, "one_d", "four_d")
        window._show_processing_window()
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "1D data", "4D data"])
        self.assertIsNone(one_d_window.centralWidget())
        self.assertIsNone(four_d_window.centralWidget())
        self.assertFalse(one_d_window.isVisible())
        # Operations > 1D data processing: on its own, out of the tabs.
        self.menu_action("1D Data Processing").trigger()
        self.assertTrue(one_d_window.isVisible())
        self.assertIs(one_d_window.centralWidget(), one_d_panel)
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "4D data"])
        # Closed: back among the tabs, in its place.
        one_d_window.close()
        self.assertFalse(one_d_window.isVisible())
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "1D data", "4D data"])
        # A profile window's Process ▾: the tab, in the Operations window.
        window.processing_window.hide()
        window._show_1d_operations_for(None)
        self.assertTrue(window.processing_window.isVisible())
        self.assertFalse(one_d_window.isVisible())
        self.assertEqual(window.processing.tabs.currentWidget(), one_d_panel)
        # 4D data processing the same way.
        window.action_show_4d_processing.trigger()
        self.assertTrue(four_d_window.isVisible())
        self.assertIs(four_d_window.centralWidget(), four_d_page)
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "1D data"])
        four_d_window.close()
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "1D data", "4D data"])
        # Left out again: each back in its own window, which opens as before.
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)
        self.assertIs(one_d_window.centralWidget(), one_d_panel)
        self.assertIs(four_d_window.centralWidget(), four_d_page)
        self.assertFalse(one_d_window.isVisible())
        window._show_1d_operations_for(None)
        self.assertTrue(one_d_window.isVisible())
        one_d_window.close()
        self.assertIs(one_d_window.centralWidget(), one_d_panel)
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)

    def test_a_layout_restore_closing_their_windows_puts_tabs_back(self) -> None:
        # Opening an experiment saved with the 1D and 4D windows and the
        # Operations window closed hides those windows by code, without the
        # close the user makes: the panels stayed in the hidden windows and
        # were missing from the Operations window's tabs.
        from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY

        window = self.window
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS, "one_d", "four_d")
        self.menu_action("1D Data Processing").trigger()
        window.action_show_4d_processing.trigger()
        self.assertFalse(window.processing.is_tab("one_d"))
        self.assertFalse(window.processing.is_tab("four_d"))
        window.experiment.metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = {
            "schema_version": 1,
            "processing_visible": False,
        }
        window._restore_current_workspace_layout()
        self.assertFalse(window.one_d_operations_window.isVisible())
        self.assertFalse(window.four_d_processing_window.isVisible())
        self.assertTrue(window.processing.is_tab("one_d"))
        self.assertTrue(window.processing.is_tab("four_d"))
        self.assertIsNone(window.one_d_operations_window.centralWidget())
        self.assertEqual(self.tab_texts(), [*DEFAULT_TABS, "1D data", "4D data"])
        # Not tabs: they stay in their own (hidden) windows.
        self.choose(*DEFAULT_OPERATIONS_WINDOW_PANELS)
        self.menu_action("1D Data Processing").trigger()
        window._restore_current_workspace_layout()
        self.assertFalse(window.one_d_operations_window.isVisible())
        self.assertIs(window.one_d_operations_window.centralWidget(), window.one_d_operations)
        self.assertEqual(self.tab_texts(), DEFAULT_TABS)

    def test_the_choice_holds_at_the_next_start(self) -> None:
        self.choose("stxm", "one_d")
        self.window._suppress_close_save_prompt = True
        from tests.qt_cleanup import dispose

        dispose(self.window)
        from pyathina.app import MainWindow

        self.window = MainWindow()
        self.window._show_processing_window()
        self.assertEqual(self.tab_texts(), ["STXM", "1D data"])
        self.assertIsNone(self.window.one_d_operations_window.centralWidget())

    def test_spaces_do_not_show_a_panel_window_left_empty(self) -> None:
        window = self.window
        window._show_individual_processing_window("drift")
        drift = window.individual_processing_windows["drift"]
        self.assertTrue(drift.isVisible())
        state = window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["mode"] = "space"
        state["assignments"] = {"operation_panel:drift": "Main"}
        state["active_index"] = 1
        window._apply_workplace_space_visibility()
        self.assertTrue(drift.isVisible())  # the panels stay in every space
        # Operations window (all tabs) takes the Drift tab back meanwhile.
        window._show_processing_window()
        self.assertIsNone(drift.centralWidget())
        self.assertIn("Drift", self.tab_texts())
        state["active_index"] = 0
        window._apply_workplace_space_visibility()
        self.assertFalse(drift.isVisible())


if __name__ == "__main__":
    unittest.main()
