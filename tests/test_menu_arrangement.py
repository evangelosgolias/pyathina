"""Arranging the menus where the menu bar is part of the Data Browser
(Windows, Linux, and offscreen): the right-click menu, the arrangement saved
and shown, the top row handing menus on when the Browser is narrow, and
Arrange Menus… with the Hidden shelf."""

from __future__ import annotations

import json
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

SUBJECTS = ["Data", "Image", "Profiles", "Analysis", "Graph"]
ONE_ROW = (["File", "Edit", *SUBJECTS, "Window", "Help"], [])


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
        if self.window.second_menu_bar is None:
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
        return titles(self.window.menuBar()), titles(self.window.second_menu_bar)

    def context(self, title: str):
        for bar in (self.window.menuBar(), self.window.second_menu_bar):
            for action in bar.actions():
                if action.text() == title:
                    return self.window._menu_bar_context_menu(action)
        raise AssertionError(f"{title!r} is not shown")

    def saved(self) -> MenuArrangement:
        return MenuArrangement.from_json(
            self.window.settings.value(SETTINGS_KEY, ""),
            self.window._menu_arrangement_default,
        )

    def two_rows(self) -> None:
        """Image and Analysis moved down."""
        self.window._change_menu_arrangement(
            lambda menus: (menus.move("Image", SECOND), menus.move("Analysis", SECOND))
        )
        self.settle()
        self.assertEqual(self.rows()[1], ["Image", "Analysis"])

    # ------------------------------------------------------- right-click
    def test_the_menus_start_as_athina_comes(self) -> None:
        self.assertEqual(self.rows(), ONE_ROW)
        self.assertTrue(self.window.second_menu_bar.isHidden())
        # All of them fit where the Browser opens, none behind a ».
        self.assertEqual(self.window.width(), 580)
        self.assert_in_the_bar()
        for bar in (self.window.menuBar(), self.window.second_menu_bar):
            self.assertEqual(bar.contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)

    def assert_in_the_bar(self) -> None:
        bar = self.window.menuBar()
        for action in bar.actions():
            rect = bar.actionGeometry(action)
            self.assertTrue(rect.isValid(), action.text())
            self.assertLessEqual(rect.right(), bar.width() - 1, action.text())

    def test_right_click_moves_hides_and_resets_a_menu(self) -> None:
        menu = self.context("Image")
        self.assertEqual(
            entries(menu),
            ["Move Left", "Move Right", "Move to Second Row", "-", "Hide Image",
             "Show Hidden Menus", "-", "Arrange Menus…", "Reset Menus"],
        )
        self.assertFalse(entry(menu, "Show Hidden Menus").isEnabled())  # none hidden
        self.assertFalse(entry(menu, "Reset Menus").isEnabled())  # as athina comes
        entry(menu, "Move Left").trigger()
        self.assertEqual(self.rows()[0][2:-2], ["Image", "Data", "Profiles", "Analysis", "Graph"])
        self.assertEqual(self.saved().top, ["Image", "Data", "Profiles", "Analysis", "Graph"])  # saved at once
        menu = self.context("Image")  # the first can't go left
        self.assertFalse(entry(menu, "Move Left").isEnabled())
        self.assertTrue(entry(menu, "Move Right").isEnabled())

        entry(menu, "Move to Second Row").trigger()
        self.assertEqual(self.rows(), (["File", "Edit", "Data", "Profiles", "Analysis", "Graph", "Window", "Help"], ["Image"]))
        self.assertFalse(self.window.second_menu_bar.isHidden())
        # There it offers the way back.
        entry(self.context("Image"), "Move to Top Row").trigger()
        self.assertEqual(self.rows()[0][2:-2], ["Data", "Profiles", "Analysis", "Graph", "Image"])
        self.assertTrue(self.window.second_menu_bar.isHidden())

        entry(self.context("Graph"), "Hide Graph").trigger()
        self.assertNotIn("Graph", self.rows()[0] + self.rows()[1])
        self.assertEqual(self.saved().hidden, ["Graph"])
        # The commands of a hidden menu still run (keys, Ctrl+K, panels).
        self.assertIn("overlay", self.window._commands)
        hidden = entry(self.context("Image"), "Show Hidden Menus")
        self.assertTrue(hidden.isEnabled())
        entry(hidden.menu(), "Graph").trigger()
        self.assertEqual(self.rows()[0][-3], "Graph")  # back, at the end of the top row

        reset = entry(self.context("Image"), "Reset Menus")
        self.assertTrue(reset.isEnabled())
        reset.trigger()
        self.assertEqual(self.rows(), ONE_ROW)
        self.assertEqual(self.saved(), self.window._menu_arrangement_default)

    def test_file_edit_window_and_help_stay_where_they_are(self) -> None:
        for title in ("File", "Edit", "Window", "Help"):
            self.assertEqual(
                entries(self.context(title)),
                ["Show Hidden Menus", "-", "Arrange Menus…", "Reset Menus"],
                title,
            )

    def test_the_second_row_goes_away_when_it_is_empty(self) -> None:
        self.two_rows()
        self.assertFalse(self.window.second_menu_bar.isHidden())
        self.window._change_menu_arrangement(lambda menus: [menus.move(title, HIDDEN) for title in SUBJECTS])
        self.assertEqual(self.rows()[1], [])
        self.assertTrue(self.window.second_menu_bar.isHidden())

    def narrow(self) -> None:
        """Too narrow for all of the top row."""
        self.window.setMinimumWidth(0)
        self.window.centralWidget().setMinimumWidth(0)
        self.window.resize(self.window.menu_bar_start(self.window.menuBar()) + sum(
            self.window.menu_title_width(title) + 8 for title in ("File", "Edit", "Data", "Image", "Window")
        ), 820)
        self.settle()

    def test_a_top_row_too_wide_for_the_browser_hands_menus_on(self) -> None:
        self.narrow()
        top, second = self.rows()
        self.assertEqual((top[:2], top[-2:]), (["File", "Edit"], ["Window", "Help"]))
        # What did not fit is on the second row, in its order, and nothing of
        # the top row is behind ».
        self.assertTrue(second)
        self.assertEqual(top[2:-2] + second, SUBJECTS)
        self.assertFalse(self.window.second_menu_bar.isHidden())
        self.assert_in_the_bar()
        # The arrangement is kept: wide again, they go back up.
        self.assertEqual(self.saved().top, SUBJECTS)
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows(), ONE_ROW)

    def test_menus_shown_lower_for_room_go_back_up_after_a_change(self) -> None:
        self.narrow()
        self.assertIn("Analysis", self.rows()[1])
        entry(self.context("Data"), "Hide Data").trigger()
        self.assertEqual(self.saved(), MenuArrangement(SUBJECTS[1:], [], ["Data"]))  # still the top row's
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows(), (["File", "Edit", *SUBJECTS[1:], "Window", "Help"], []))

    def test_arranging_keeps_them_in_the_top_row_too(self) -> None:
        self.narrow()
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        self.assertTrue(arranger.handed_on)
        QTest.mouseClick(arranger.shelf.done_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertEqual(self.saved().top, SUBJECTS)
        self.window.resize(1400, 820)
        self.settle()
        self.assertEqual(self.rows(), ONE_ROW)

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
        self.assertTrue(self.window.second_menu_bar.isEnabled())

    def test_a_saved_arrangement_comes_back_in_a_new_window(self) -> None:
        self.window._change_menu_arrangement(
            lambda arrangement: (
                arrangement.move("Analysis", TOP, 0),
                arrangement.move("Graph", HIDDEN),
            )
        )
        other = MainWindow()
        try:
            other._suppress_close_save_prompt = True
            self.assertEqual(other.menu_arrangement, self.window.menu_arrangement)
            self.assertEqual(
                titles(other.menuBar()),
                ["File", "Edit", "Analysis", "Data", "Image", "Profiles", "Window", "Help"],
            )
            self.assertNotIn("Graph", titles(other.second_menu_bar))
        finally:
            dispose(other)

    def test_an_arrangement_of_the_14_menus_loses_no_command(self) -> None:
        """Saved before the menus became 7: Magnetism moved up, View, Drift,
        Analysis and Utilities hidden."""
        self.window.settings.setValue(SETTINGS_KEY, json.dumps({
            TOP: ["Macros", "Magnetism"], SECOND: ["STXM", "Data", "Profiles", "Image"], HIDDEN: ["View", "Drift", "Analysis", "Utilities"],
        }))
        other = MainWindow()
        try:
            other._suppress_close_save_prompt = True
            # Analysis has STXM now, which was not hidden, and Graph has some
            # of Window.
            self.assertEqual(other.menu_arrangement, MenuArrangement(["Analysis", "Graph"], ["Data", "Profiles", "Image"]))
            shown = titles(other.menuBar()) + titles(other.second_menu_bar)
            self.assertEqual(set(shown), {menu.title() for menu in other.menu_bar_menus()})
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
        self.two_rows()
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        self.assertIsNotNone(arranger)
        self.assertTrue(arranger.shelf.isVisible())
        for row, bar in ((arranger.top_row, self.window.menuBar()),
                         (arranger.second_row, self.window.second_menu_bar)):
            self.assertTrue(row.isVisible())
            self.assertEqual(row.geometry(), bar.rect())  # covers its bar
        # The shelf sits right under the second row.
        shelf_top = arranger.shelf.mapTo(self.window, QPoint(0, 0)).y()
        second = self.window.second_menu_bar
        self.assertEqual(shelf_top, second.mapTo(self.window, QPoint(0, second.height())).y())

        # Analysis up beside Edit: left of Data's middle in the top row.
        edit = self.tile_centre(arranger.top_row, "Edit")
        self.drag(arranger, "Analysis", arranger.second_row, edit + QPoint(30, 0))
        self.assertEqual(arranger.arrangement.top, ["Analysis", "Data", "Profiles", "Graph"])
        # Image onto the shelf.
        shelf = arranger.shelf.tiles.mapToGlobal(QPoint(arranger.shelf.tiles.start_x() + 5, 10))
        self.drag(arranger, "Image", arranger.second_row, shelf)
        self.assertEqual(arranger.arrangement.hidden, ["Image"])
        # Graph down to the second row, which is empty now.
        second = arranger.second_row
        self.drag(arranger, "Graph", arranger.top_row, second.mapToGlobal(QPoint(20, second.height() // 2)))
        self.assertEqual(arranger.arrangement.second, ["Graph"])
        # The menus don't change until Done.
        self.assertEqual(self.rows(), (["File", "Edit", "Data", "Profiles", "Graph", "Window", "Help"], ["Image", "Analysis"]))

        QTest.mouseClick(arranger.shelf.done_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertIsNone(self.window.menu_arranger)
        self.assertEqual(self.rows(), (["File", "Edit", "Analysis", "Data", "Profiles", "Window", "Help"], ["Graph"]))
        self.assertEqual(self.saved().hidden, ["Image"])
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(self.window.findChild(type(arranger.shelf), "menu_shelf"))

    def test_a_tile_dragged_with_the_mouse(self) -> None:
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        row = arranger.top_row
        start = row.mapFromGlobal(self.tile_centre(row, "Data"))
        QTest.mousePress(row, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(row, start + QPoint(12, 0))
        # Lifted, Data leaves its place and the tiles after it close up:
        # aim just past Image's middle as the row now shows it.
        image = next(rect for name, _kind, rect in row.tiles(gap=False) if name == "Image")
        end = image.center().toPoint() + QPoint(5, 0)
        QTest.mouseMove(row, end)
        self.assertTrue(arranger.drag.started)
        self.assertTrue(arranger.ghost.isVisible())
        self.assertIn(("Data", "gap"), arranger.entries(TOP))
        QTest.mouseRelease(row, Qt.MouseButton.LeftButton, pos=end)
        self.assertIsNone(arranger.drag)
        self.assertFalse(arranger.ghost.isVisible())
        self.assertEqual(arranger.arrangement.top, ["Image", "Data", "Profiles", "Analysis", "Graph"])
        # A click without a drag moves nothing, and opens no menu.
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(arranger.arrangement.top, ["Image", "Data", "Profiles", "Analysis", "Graph"])
        self.assertIsNone(self.app.activePopupWidget())

    def test_the_top_row_takes_a_menu_only_while_it_fits(self) -> None:
        self.two_rows()
        self.narrow()
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        # Fill the top row as far as it goes.
        for title in ("Image", "Analysis"):
            if self.window.top_row_fits(top_row([*arranger.arrangement.top, title])):
                arranger.arrangement.move(title, TOP)
        arranger.update_rows()
        left = list(arranger.arrangement.second)
        self.assertTrue(left)  # they do not all fit
        before = arranger.arrangement.copy()
        edit = self.tile_centre(arranger.top_row, "Edit")
        self.drag(arranger, left[0], arranger.second_row, edit + QPoint(30, 0))
        self.assertEqual(arranger.arrangement, before)  # back where it was

    def test_reset_and_esc_on_the_shelf(self) -> None:
        self.two_rows()
        self.window.arrange_menus()
        arranger = self.window.menu_arranger
        image = self.tile_centre(arranger.second_row, "Image")
        self.drag(arranger, "Analysis", arranger.second_row, image - QPoint(30, 0))
        self.assertEqual(arranger.arrangement.second, ["Analysis", "Image"])
        QTest.mouseClick(arranger.shelf.reset_button, Qt.MouseButton.LeftButton)
        self.assertEqual(arranger.arrangement, self.window._menu_arrangement_default)
        # Esc ends arranging, as Done does.
        self.assertEqual(arranger.escape.key(), QKeySequence(Qt.Key.Key_Escape))
        self.assertEqual(arranger.escape.context(), Qt.ShortcutContext.WindowShortcut)
        arranger.escape.activated.emit()
        self.settle()
        self.assertIsNone(self.window.menu_arranger)
        self.assertEqual(self.rows(), ONE_ROW)

    def test_no_right_click_menu_while_arranging(self) -> None:
        self.window.arrange_menus()
        menus_before = len(self.window.findChildren(type(self.context("Image"))))
        self.window._show_menu_bar_context_menu(self.window.second_menu_bar, QPoint(5, 5))
        self.assertIsNone(self.app.activePopupWidget())
        self.assertGreaterEqual(menus_before, 1)


if __name__ == "__main__":
    unittest.main()
