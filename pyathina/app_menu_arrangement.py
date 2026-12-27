"""Arranging the menus where the menu bar is part of the Data Browser
(Windows, Linux; the user's pick B of the mockups, 2026-12-11).

A right-click on a menu's title moves it left or right, to the other row, or
hides it; Arrange Menus… drags them all, with the Hidden shelf
(:mod:`pyathina.menu_arranger`); Reset Menus brings back the layout athina
comes with, which is one row. The arrangement is saved
(:mod:`pyathina.menu_arrangement`). The second row shows only when it has menus:
those moved there, and the last ones of a top row that does not fit the
Browser, so that none ends up behind the menu bar's ». On the Mac the system's
menu bar keeps every menu as it comes.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtWidgets import QMenu, QMenuBar, QStyle

from pyathina.menu_arrangement import (
    FIXED_END,
    FIXED_START,
    HIDDEN,
    SECOND,
    SETTINGS_KEY,
    TOP,
    MenuArrangement,
    display_rows,
    top_row,
)
from pyathina.menu_arranger import MenuArranger
from pyathina.ui_features import add_menu_entry

# The second row leaves the Alt key to the window's menu bar, so that Alt goes
# to File, as on Windows (a style hint: no Python event filter, which PyQt's
# clean-up at exit could call; see qt_exit).
SECOND_ROW_STYLE = "QMenuBar { menubar-altkey-navigation: 0; }"


class MenuArrangementMixin:
    """The main window's side of arranging the menus."""

    def _init_menu_arrangement(self) -> None:
        """Once every menu is made: read the saved arrangement and show it,
        where the menu bar is part of the window."""
        self.menu_arrangement: MenuArrangement | None = None
        self.menu_arranger: MenuArranger | None = None
        if self.menuBar().isNativeMenuBar():
            return
        # At the top of the Browser, outside the margins of its contents.
        self.second_menu_bar = QMenuBar(self.workspace)
        self.second_menu_bar.setNativeMenuBar(False)
        self.second_menu_bar.setStyleSheet(SECOND_ROW_STYLE)
        self.workspace.layout().setMenuBar(self.second_menu_bar)
        bars = (self.menuBar(), self.second_menu_bar)
        self._menu_bar_actions = {
            menu.menuAction() for menu in self._menus_by_title.values()
        }
        self._menu_arrangement_default = MenuArrangement(list(self.subject_menus))
        self.menu_arrangement = MenuArrangement.from_json(
            self.settings.value(SETTINGS_KEY, ""), self._menu_arrangement_default
        )
        for bar in bars:
            bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            bar.customContextMenuRequested.connect(
                lambda pos, bar=bar: self._show_menu_bar_context_menu(bar, pos)
            )
        # After a resize, once the menu bars have their new width.
        self._menu_layout_timer = QTimer(self)
        self._menu_layout_timer.setSingleShot(True)
        self._menu_layout_timer.setInterval(0)
        self._menu_layout_timer.timeout.connect(self._apply_menu_arrangement)
        self._apply_menu_arrangement()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        timer = getattr(self, "_menu_layout_timer", None)
        if timer is not None:
            timer.start()

    # ------------------------------------------------------------ widths
    def menu_title_width(self, title: str) -> int:
        """A title's width in the menu bar: its text and what the style adds
        around it (measured on File, as laid out)."""
        bar = self.menuBar()
        metrics = bar.fontMetrics()
        file_rect = bar.actionGeometry(self._menus_by_title["File"].menuAction())
        padding = file_rect.width() - metrics.horizontalAdvance("File")
        if file_rect.width() <= 0 or padding < 0:
            padding = 24  # not laid out yet
        return metrics.horizontalAdvance(title) + padding

    def menu_bar_start(self, bar: QMenuBar) -> int:
        """Where a menu bar's first title starts, as Qt lays it out."""
        style = bar.style()
        return sum(
            style.pixelMetric(metric, None, bar)
            for metric in (
                QStyle.PixelMetric.PM_MenuBarPanelWidth,
                QStyle.PixelMetric.PM_MenuBarHMargin,
                QStyle.PixelMetric.PM_MenuBarItemSpacing,
            )
        )

    def top_row_fits(self, titles: list[str]) -> bool:
        """Does a top row of these menus fit the Browser's width? Before
        the window is shown: yes (it is arranged again when it shows)."""
        bar = self.menuBar()
        if not bar.isVisible():
            return True
        style = bar.style()
        spacing = style.pixelMetric(QStyle.PixelMetric.PM_MenuBarItemSpacing, None, bar)
        frame = style.pixelMetric(QStyle.PixelMetric.PM_MenuBarPanelWidth, None, bar)
        width = self.menu_bar_start(bar) + frame + 2
        width += sum(self.menu_title_width(title) + spacing for title in titles)
        return width <= bar.width()

    # ------------------------------------------------------------- shown
    def _apply_menu_arrangement(self) -> None:
        """Show the menus as arranged: the top row as far as it fits, the
        rest on the second row, which shows only when it has menus (or
        while arranging)."""
        if self.menu_arrangement is None:
            return
        top, second = display_rows(self.menu_arrangement, self.top_row_fits)
        bars = ((self.menuBar(), top), (self.second_menu_bar, second))
        if any(self._menu_bar_titles(bar) != titles for bar, titles in bars):
            for bar, _titles in bars:
                for action in bar.actions():
                    if action in self._menu_bar_actions:
                        bar.removeAction(action)
            for bar, titles in bars:
                for title in titles:
                    bar.addAction(self._menus_by_title[title].menuAction())
        arranging = self.menu_arranger is not None
        self.second_menu_bar.setVisible(bool(second) or arranging)
        if arranging:
            self.menu_arranger.relayout()

    def _menu_bar_titles(self, bar: QMenuBar) -> list[str]:
        return [action.text() for action in bar.actions() if action in self._menu_bar_actions]

    def _shown_menu_arrangement(self) -> MenuArrangement:
        """The arrangement as the menu bar shows it now (a top row too wide
        for the Browser has handed menus on), for changes to start from."""
        top, second = display_rows(self.menu_arrangement, self.top_row_fits)
        return MenuArrangement(
            top[len(FIXED_START):len(top) - len(FIXED_END)],
            second,
            list(self.menu_arrangement.hidden),
        )

    def _handed_on_menus(self, shown: MenuArrangement) -> list[str]:
        """Menus of the top row that ``shown`` has on the second row, for
        lack of room only."""
        return [title for title in self.menu_arrangement.top if title in shown.second]

    @staticmethod
    def _put_back_handed_on(
        arrangement: MenuArrangement, handed_on: list[str], keep: str | None = None
    ) -> MenuArrangement:
        """The menus shown on the second row only for lack of room go back
        to the end of the top row, where they were (``keep``, moved by the
        user, stays where it went): the Browser shows them there again
        when it is wide enough."""
        for title in handed_on:
            if title != keep and title in arrangement.second:
                arrangement.second.remove(title)
                arrangement.top.append(title)
        return arrangement

    def _change_menu_arrangement(
        self, change: Callable[[MenuArrangement], None], acted_on: str | None = None
    ) -> None:
        """Change the menus as the bar shows them (``acted_on``: the menu
        the user moved), and keep the ones shown lower for lack of room in
        the top row."""
        arrangement = self._shown_menu_arrangement()
        handed_on = self._handed_on_menus(arrangement)
        change(arrangement)
        self._set_menu_arrangement(self._put_back_handed_on(arrangement, handed_on, acted_on))

    def _set_menu_arrangement(self, arrangement: MenuArrangement) -> None:
        self.menu_arrangement = arrangement
        self.settings.setValue(SETTINGS_KEY, arrangement.to_json())
        self._apply_menu_arrangement()

    def reset_menu_arrangement(self) -> None:
        """Reset Menus: the layout athina comes with."""
        if self.menu_arrangement is not None:
            self._set_menu_arrangement(self._menu_arrangement_default.copy())

    # ------------------------------------------------------- right-click
    def _show_menu_bar_context_menu(self, bar: QMenuBar, pos: QPoint) -> None:
        if self.menu_arranger is not None:
            return
        menu = self._menu_bar_context_menu(bar.actionAt(pos))
        menu.exec(bar.mapToGlobal(pos))
        menu.deleteLater()

    def _menu_bar_context_menu(self, action) -> QMenu:
        """A right-click on the menu bar: for a menu that can move, moving
        and hiding it; on any title, the hidden menus, Arrange Menus… and
        Reset Menus."""
        shown = self._shown_menu_arrangement()
        title = action.text() if action is not None and action.menu() is not None else None
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        place = shown.where(title)
        if place is not None:
            row, index = place

            def move(change) -> None:
                self._change_menu_arrangement(change, acted_on=title)

            left = add_menu_entry(menu, "Move Left")
            left.setEnabled(index > 0)
            left.triggered.connect(lambda: move(lambda a: a.move(title, row, index - 1)))
            right = add_menu_entry(menu, "Move Right")
            right.setEnabled(index < len(shown.row(row)) - 1)
            right.triggered.connect(lambda: move(lambda a: a.move(title, row, index + 1)))
            if row == TOP:
                down = add_menu_entry(menu, "Move to Second Row")
                down.triggered.connect(lambda: move(lambda a: a.move(title, SECOND)))
            else:
                up = add_menu_entry(menu, "Move to Top Row")
                room = self.top_row_fits(top_row([*shown.top, title]))
                up.setEnabled(room)
                if not room:
                    up.setToolTip("No room in the top row at this width")
                up.triggered.connect(lambda: move(lambda a: a.move(title, TOP)))
            menu.addSeparator()
            hide = add_menu_entry(menu, f"Hide {title}")
            hide.triggered.connect(lambda: move(lambda a: a.move(title, HIDDEN)))
        hidden = QMenu("Show Hidden Menus", menu)
        for hidden_title in shown.hidden:
            entry = add_menu_entry(hidden, hidden_title)
            entry.triggered.connect(
                lambda _checked=False, value=hidden_title: self._change_menu_arrangement(
                    lambda a: a.move(value, TOP), acted_on=value
                )
            )
        menu.addMenu(hidden).setEnabled(bool(shown.hidden))
        menu.addSeparator()
        arrange = add_menu_entry(menu, "Arrange Menus…")
        arrange.triggered.connect(self.arrange_menus)
        reset = add_menu_entry(menu, "Reset Menus")
        reset.setEnabled(self.menu_arrangement != self._menu_arrangement_default)
        reset.triggered.connect(self.reset_menu_arrangement)
        return menu

    # --------------------------------------------------------- arranging
    def arrange_menus(self) -> None:
        """Arrange Menus…: drag the menus along the rows, between them and
        onto the Hidden shelf; Done or Esc ends it."""
        if self.menu_arrangement is None or self.menu_arranger is not None:
            return
        shown = self._shown_menu_arrangement()
        self.menu_arranger = MenuArranger(
            self, shown, self._menu_arrangement_default, handed_on=self._handed_on_menus(shown)
        )
        self.menu_arranger.finished.connect(self._finish_arranging_menus)
        self.menu_arranger.start()
        self._apply_menu_arrangement()
        self.notify(
            "Drag the menus along the rows, between them or onto Hidden; "
            "Done or Esc when finished.",
            8000,
        )

    def _finish_arranging_menus(self) -> None:
        arranger, self.menu_arranger = self.menu_arranger, None
        if arranger is None:
            return
        arrangement = self._put_back_handed_on(arranger.arrangement.copy(), arranger.handed_on)
        arranger.close()
        self._set_menu_arrangement(arrangement)
