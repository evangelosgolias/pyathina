"""Arranging the menus where the menu bar is part of the Data Browser
(Windows, Linux, and offscreen): the right-click menu, the arrangement saved
and shown, the top row handing menus on when the Browser is narrow, and
Arrange Menus… with the Hidden shelf."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest

from pyathina.app import MainWindow
from pyathina.menu_arrangement import (
    HIDDEN,
    SECOND,
    SETTINGS_KEY,
    TOP,
    MenuArrangement,
    top_row,
)
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

SUBJECTS = ["Data", "Image", "Drift", "View", "Profiles", "Magnetism", "STXM", "Analysis"]


def titles(bar) -> list[str]:
    return [action.text() for action in bar.actions()]


def entries(menu) -> list[str]:
    return ["-" if action.isSeparator() else action.text() for action in menu.actions()]


def entry(menu, text):
    for action in menu.actions():
        if action.text() == text:
            return action
    raise AssertionError(f"{text!r} is not in {entries(menu)}")


class MenuArrangementTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("menus",)

    def setUp(self) -> None:
        super().setUp()
        if self.window.subject_menu_bar is None:
            self.skipTest("the system's menu bar (the Mac) keeps every menu as it comes")
        self.window.show()
        self.settle()

    def settle(self) -> None:
        """Let the resize events and the menu layout timer run."""
        for _ in range(5):
            self.app.processEvents()
            if not self.window._menu_layout_timer.isActive():
                break

    def rows(self) -> tuple[list[str], list[str]]:
        return titles(self.window.menuBar()), titles(self.window.subject_menu_bar)

    def context(self, title: str):
        for bar in (self.window.menuBar(), self.window.subject_menu_bar):
            for action in bar.actions():
                if action.text() == title:
                    return self.window._menu_bar_context_menu(action)
        raise AssertionError(f"{title!r} is not shown")

    def saved(self) -> MenuArrangement:
        return MenuArrangement.from_json(
            self.window.settings.value(SETTINGS_KEY, ""),
            self.window._menu_arrangement_default,
        )

    # ------------------------------------------------------- right-click
    def test_the_menus_start_as_athina_comes(self) -> None:
        self.assertEqual(self.rows(), (["File", "Edit", "Macros", "Utilities", "Window", "Help"], SUBJECTS))
        bar = self.window.menuBar()
        self.assertEqual(bar.contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)
        self.assertEqual(
            self.window.subject_menu_bar.contextMenuPolicy(),
            Qt.ContextMenuPolicy.CustomContextMenu,
        )

    def test_right_click_moves_hides_and_resets_a_menu(self) -> None:
        menu = self.context("Magnetism")
        self.assertEqual(
            entries(menu),
            ["Move Left", "Move Right", "Move to Top Row", "-", "Hide Magnetism",
             "Show Hidden Menus", "-", "Arrange Menus…", "Reset Menus"],
        )
        self.assertFalse(entry(menu, "Show Hidden Menus").isEnabled())  # none hidden
        self.assertFalse(entry(menu, "Reset Menus").isEnabled())  # as athina comes
        entry(menu, "Move Left").trigger()
        self.assertEqual(
            self.rows()[1],
            ["Data", "Image", "Drift", "View", "Magnetism", "Profiles", "STXM", "Analysis"],
        )
        self.assertEqual(self.saved().second, self.rows()[1])  # saved at once

        entry(self.context("Magnetism"), "Move to Top Row").trigger()
        self.assertEqual(
            self.rows()[0], ["File", "Edit", "Macros", "Utilities", "Magnetism", "Window", "Help"]
        )
        # In the top row it offers the way back; the first can't go left.
        menu = self.context("Macros")
        self.assertIn("Move to Second Row", entries(menu))
        self.assertFalse(entry(menu, "Move Left").isEnabled())
        self.assertTrue(entry(menu, "Move Right").isEnabled())

        entry(self.context("STXM"), "Hide STXM").trigger()
        self.assertNotIn("STXM", self.rows()[0] + self.rows()[1])
        self.assertEqual(self.saved().hidden, ["STXM"])
        hidden = entry(self.context("Data"), "Show Hidden Menus")
        self.assertTrue(hidden.isEnabled())
        entry(hidden.menu(), "STXM").trigger()
        self.assertEqual(self.rows()[1][-1], "STXM")  # back, at the end

        reset = entry(self.context("Data"), "Reset Menus")
        self.assertTrue(reset.isEnabled())
        reset.trigger()
        self.assertEqual(self.rows(), (["File", "Edit", "Macros", "Utilities", "Window", "Help"], SUBJECTS))
        self.assertEqual(self.saved(), self.window._menu_arrangement_default)

    def test_file_edit_window_and_help_stay_where_they_are(self) -> None:
        for title in ("File", "Edit", "Window", "Help"):
            self.assertEqual(
                entries(self.context(title)),
                ["Show Hidden Menus", "-", "Arrange Menus…", "Reset Menus"],
                title,
            )

    def test_the_second_row_goes_away_when_it_is_empty(self) -> None:
        def hide_all(arrangement) -> None:
            for title in SUBJECTS:
                arrangement.move(title, HIDDEN)

        self.window._change_menu_arrangement(hide_all)
        self.settle()
        self.assertEqual(self.rows()[1], [])
        self.assertTrue(self.window.subject_menu_bar.isHidden())
        # The commands of a hidden menu still run (keys, Ctrl+K, panels).
        self.assertIn("xmcd", self.window._commands)
        self.window.reset_menu_arrangement()
        self.assertFalse(self.window.subject_menu_bar.isHidden())

    def test_a_top_row_too_wide_for_the_browser_hands_menus_on(self) -> None:
        def move_up(arrangement) -> None:
            for title in ("Image", "Drift", "Magnetism", "View", "Profiles", "Analysis"):
                arrangement.move(title, TOP)

        self.window.resize(1400, 820)
        self.settle()
        self.window._change_menu_arrangement(move_up)
        wide_top = self.rows()[0]
        self.assertEqual(
            wide_top,
            ["File", "Edit", "Macros", "Utilities", "Image", "Drift", "Magnetism", "View",
             "Profiles", "Analysis", "Window", "Help"],
        )
        self.window.resize(480, 820)
        self.settle()
        top, second = self.rows()
        bar = self.window.menuBar()
        self.assertLess(len(top), len(wide_top))
        self.assertEqual(top[:2], ["File", "Edit"])
        self.assertEqual(top[-2:], ["Window", "Help"])
        # What did not fit opens the second row, in its order.
        handed_on = [title for title in wide_top if title not in top]
        self.assertEqual(second[: len(handed_on)], handed_on)
        # Nothing of the top row is behind »: every title lies in the bar.
        for action in bar.actions():
            rect = bar.actionGeometry(action)
            self.assertTrue(rect.isValid(), action.text())
            self.assertLessEqual(rect.right(), bar.width() - 1, action.text())
        # The arrangement is kept: wide again, they go back up.
        self.assertEqual(self.saved().top, wide_top[2:-2])
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows()[0], wide_top)

    def wide_top_row(self) -> list[str]:
        """Six menus moved up at 1400 px: the top row then."""
        def move_up(arrangement) -> None:
            for title in ("Image", "Drift", "Magnetism", "View", "Profiles", "Analysis"):
                arrangement.move(title, TOP)

        self.window.resize(1400, 820)
        self.settle()
        self.window._change_menu_arrangement(move_up)
        return self.rows()[0]

    def test_menus_shown_lower_for_room_go_back_up_after_a_change(self) -> None:
        wide_top = self.wide_top_row()
        self.window.resize(480, 820)
        self.settle()
        self.assertLess(len(self.rows()[0]), len(wide_top))  # some went down
        entry(self.context("STXM"), "Hide STXM").trigger()
        self.assertEqual(self.saved().top, wide_top[2:-2])  # still the top row's
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows()[0], wide_top)
        self.assertNotIn("STXM", self.rows()[1])

    def test_arranging_keeps_them_in_the_top_row_too(self) -> None:
        wide_top = self.wide_top_row()
        self.window.resize(480, 820)
        self.settle()
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        self.assertTrue(arranger.handed_on)
        QTest.mouseClick(arranger.shelf.done_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertEqual(self.saved().top, wide_top[2:-2])
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows()[0], wide_top)

    def test_the_menu_bars_take_no_keys_while_arranging(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        self.settle()
        for row in (arranger.top_row, arranger.second_row):
            self.assertFalse(row.bar.isEnabled())  # no menu opens by Alt or F10
            self.assertTrue(row.isEnabled())
            self.assertTrue(row.isVisible())
            self.assertEqual(row.geometry(), row.bar.geometry())
        QTest.mouseClick(arranger.shelf.done_button, Qt.MouseButton.LeftButton)
        self.assertTrue(self.window.menuBar().isEnabled())
        self.assertTrue(self.window.subject_menu_bar.isEnabled())

    def test_a_saved_arrangement_comes_back_in_a_new_window(self) -> None:
        self.window._change_menu_arrangement(
            lambda arrangement: (
                arrangement.move("Magnetism", TOP, 0),
                arrangement.move("STXM", HIDDEN),
            )
        )
        other = MainWindow()
        try:
            other._suppress_close_save_prompt = True
            self.assertEqual(other.menu_arrangement, self.window.menu_arrangement)
            self.assertEqual(
                titles(other.menuBar()),
                ["File", "Edit", "Magnetism", "Macros", "Utilities", "Window", "Help"],
            )
            self.assertNotIn("STXM", titles(other.subject_menu_bar))
        finally:
            dispose(other)

    # --------------------------------------------------------- arranging
    def tile_centre(self, row_widget, title: str) -> QPoint:
        for name, _kind, rect in row_widget.tiles():
            if name == title:
                return row_widget.mapToGlobal(rect.center().toPoint())
        raise AssertionError(f"{title!r} is not a tile of {row_widget.row}")

    def drag(self, arranger, title: str, from_widget, to_global: QPoint) -> None:
        start = self.tile_centre(from_widget, title)
        arranger.press(title, start, QPoint(10, 10))
        arranger.move_to(start + QPoint(20, 0))
        arranger.move_to(to_global)
        arranger.release(to_global)

    def test_arranging_drags_menus_between_the_rows_and_onto_the_shelf(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        self.assertIsNotNone(arranger)
        self.assertTrue(arranger.shelf.isVisible())
        for row, bar in ((arranger.top_row, self.window.menuBar()),
                         (arranger.second_row, self.window.subject_menu_bar)):
            self.assertTrue(row.isVisible())
            self.assertEqual(row.geometry(), bar.rect())  # covers its bar
        # The shelf sits right under the second row.
        shelf_top = arranger.shelf.mapTo(self.window, QPoint(0, 0)).y()
        second = self.window.subject_menu_bar
        self.assertEqual(shelf_top, second.mapTo(self.window, QPoint(0, second.height())).y())

        # Image up beside Edit: left of Utilities' middle in the top row.
        edit = self.tile_centre(arranger.top_row, "Edit")
        self.drag(arranger, "Image", arranger.second_row, edit + QPoint(30, 0))
        self.assertEqual(arranger.arrangement.top, ["Image", "Macros", "Utilities"])
        # STXM onto the shelf.
        shelf = arranger.shelf.tiles.mapToGlobal(QPoint(arranger.shelf.tiles.start_x() + 5, 10))
        self.drag(arranger, "STXM", arranger.second_row, shelf)
        self.assertEqual(arranger.arrangement.hidden, ["STXM"])
        # Drift to the front of the second row.
        data = self.tile_centre(arranger.second_row, "Data")
        self.drag(arranger, "Drift", arranger.second_row, data - QPoint(30, 0))
        self.assertEqual(arranger.arrangement.second[:2], ["Drift", "Data"])
        # The menus don't change until Done.
        self.assertEqual(self.rows()[0], ["File", "Edit", "Macros", "Utilities", "Window", "Help"])

        QTest.mouseClick(arranger.shelf.done_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertIsNone(self.window.menu_arranger)
        self.assertEqual(
            self.rows(),
            (["File", "Edit", "Image", "Macros", "Utilities", "Window", "Help"],
             ["Drift", "Data", "View", "Profiles", "Magnetism", "Analysis"]),
        )
        self.assertEqual(self.saved().hidden, ["STXM"])
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(self.window.findChild(type(arranger.shelf), "menu_shelf"))

    def test_a_tile_dragged_with_the_mouse(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        row = arranger.second_row
        start = row.mapFromGlobal(self.tile_centre(row, "Data"))
        QTest.mousePress(row, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(row, start + QPoint(12, 0))
        # Lifted, Data leaves its place and the tiles after it close up:
        # aim just past Drift's middle as the row now shows it.
        drift = next(rect for name, _kind, rect in row.tiles(gap=False) if name == "Drift")
        end = drift.center().toPoint() + QPoint(5, 0)
        QTest.mouseMove(row, end)
        self.assertTrue(arranger.drag.started)
        self.assertTrue(arranger.ghost.isVisible())
        self.assertIn(("Data", "gap"), arranger.entries(SECOND))
        QTest.mouseRelease(row, Qt.MouseButton.LeftButton, pos=end)
        self.assertIsNone(arranger.drag)
        self.assertFalse(arranger.ghost.isVisible())
        self.assertEqual(arranger.arrangement.second[:3], ["Image", "Drift", "Data"])
        # A click without a drag moves nothing, and opens no menu.
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(arranger.arrangement.second[:3], ["Image", "Drift", "Data"])
        self.assertIsNone(self.app.activePopupWidget())

    def test_the_top_row_takes_a_menu_only_while_it_fits(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        # Fill the top row as far as it goes.
        for title in SUBJECTS:
            if self.window.top_row_fits(top_row([*arranger.arrangement.top, title])):
                arranger.arrangement.move(title, TOP)
        arranger.update_rows()
        left = list(arranger.arrangement.second)
        self.assertTrue(left)  # thirteen menus never fit one row of 580 px
        title = left[0]
        before = arranger.arrangement.copy()
        edit = self.tile_centre(arranger.top_row, "Edit")
        self.drag(arranger, title, arranger.second_row, edit + QPoint(30, 0))
        self.assertEqual(arranger.arrangement, before)  # back where it was

    def test_reset_and_esc_on_the_shelf(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        data = self.tile_centre(arranger.second_row, "Data")
        self.drag(arranger, "Analysis", arranger.second_row, data - QPoint(30, 0))
        self.assertEqual(arranger.arrangement.second[0], "Analysis")
        QTest.mouseClick(arranger.shelf.reset_button, Qt.MouseButton.LeftButton)
        self.assertEqual(arranger.arrangement, self.window._menu_arrangement_default)
        # Esc ends arranging, as Done does.
        self.assertEqual(arranger.escape.key(), QKeySequence(Qt.Key.Key_Escape))
        self.assertEqual(arranger.escape.context(), Qt.ShortcutContext.WindowShortcut)
        arranger.escape.activated.emit()
        self.settle()
        self.assertIsNone(self.window.menu_arranger)
        self.assertEqual(self.rows(), (["File", "Edit", "Macros", "Utilities", "Window", "Help"], SUBJECTS))

    def test_no_right_click_menu_while_arranging(self) -> None:
        self.window.arrange_menus()
        menus_before = len(self.window.findChildren(type(self.context("Data"))))
        self.window._show_menu_bar_context_menu(self.window.subject_menu_bar, QPoint(5, 5))
        self.assertIsNone(self.app.activePopupWidget())
        self.assertGreaterEqual(menus_before, 1)


if __name__ == "__main__":
    unittest.main()
