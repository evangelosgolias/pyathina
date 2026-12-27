"""The Window and Help menus of the menu bar.

Window: Minimize (⌘M) and Zoom of the front window, Window Title… (⌘Y) for
an image window or a graph; Duplicate Graph (⇧D), Save Graph… and Saved Graphs
(app_saved_graphs); Spaces and Background Tasks; the Data Browser (⌘B,
app_browser_window), the Operations Panel, each panel on its own
(app_subject_menus) and Scripts; Bring All to Front, then every open athina
window by its title, the front one ticked; choosing one brings it to the front.
The windows stay separate windows: the menu only switches between them.

Help: the manual, the keyboard shortcuts, the command search, Commands (the
keys to change, Favorites, Recent), what is new,
Check for Updates… (in the application menu on macOS) and where to report a
problem (online pages open in the browser). On macOS the system adds its
search field to the Help menu.

MainWindow takes these methods from :class:`WindowMenusMixin`.
"""

from __future__ import annotations

import sys
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, Qt, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QKeySequence
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QWidget

from pyathina.figure_window import FigureWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.ui_features import UserCommand, add_menu_entry, menu_text
from pyathina.window_titles import WINDOW_TITLE_SHORTCUT, OwnTitle, ask_window_title
from pyathina.workspace import ExperimentBrowserWindow, StackDisplayWindow

MANUAL_URL = "https://evangelosgolias.github.io/pyathina/"
WHATS_NEW_URL = MANUAL_URL + "whats_new.html"
# The table of every kind of file athina reads (made from file_formats).
SUPPORTED_FILES_URL = MANUAL_URL + "file_formats.html"
REPORT_PROBLEM_URL = "https://github.com/evangelosgolias/pyathina/issues/new"

# (command id, menu text), None for a line, or the method that makes a submenu.
# Entries run their command, so the palette, the keys and the menu do the same
# thing.
WINDOW_MENU = (
    ("close_window", "Close Window"),
    ("minimize_window", "Minimize"),
    ("zoom_window", "Zoom"),
    ("window_title", "Window Title…"),
    None,
    ("duplicate_graph", "Duplicate Graph"),
    ("save_graph", "Save Graph…"),
    "_create_saved_graphs_menu",
    None,
    ("workplace_spaces", "Spaces"),
    ("tasks", "Background Tasks"),
    None,
    ("data_browser", "Data Browser"),
    ("processing", "Operations Panel"),  # the panel with its tabs
    "_create_panels_menu",
    "_create_scripts_menu",
    None,
    ("bring_all_to_front", "Bring All to Front"),
)
HELP_MENU = (
    ("manual", "athina Manual"),
    ("shortcut_cheatsheet", "Keyboard Shortcuts"),
    # Help > Commands follows it (_add_commands_menu).
    ("command_palette", "Search Commands…"),
    None,
    ("whats_new", "What's New in athina"),
    ("check_updates", "Check for Updates…"),
    ("report_problem", "Report a Problem…"),
)
# On the Mac these go to the application menu (athina), as Mac apps do.
APPLICATION_MENU_COMMANDS = frozenset({"check_updates"})
# The command palette is not a command of its own: its key is fixed.
COMMAND_PALETTE_KEY = "Ctrl+K"

# What tells which window a menu's entry is meant for (_follow_front_window).
MENU_CONTEXT_EVENTS = frozenset(
    {
        QEvent.Type.WindowActivate,
        QEvent.Type.MouseButtonPress,
        QEvent.Type.NonClientAreaMouseButtonPress,  # its title bar
        QEvent.Type.KeyPress,
        QEvent.Type.ShortcutOverride,
    }
)

# Windows the Window menu leaves out: menus, tooltips and the like.
_NOT_WINDOWS = frozenset(
    {
        Qt.WindowType.Popup,
        Qt.WindowType.ToolTip,
        Qt.WindowType.SplashScreen,
        Qt.WindowType.Desktop,
    }
)


class WindowMenusMixin:
    """The Window and Help menus of MainWindow (``self`` is the main
    window)."""

    def _window_and_help_commands(self) -> list[UserCommand]:
        return [
            UserCommand(
                "close_window",
                "Close the front window (the data stay)",
                self.close_front_window,
                "Workspace",
                lambda: self._window_to_close() is not None,
                "Ctrl+W",
            ),
            UserCommand(
                "minimize_window",
                "Minimize the front window",
                self.minimize_front_window,
                "Workspace",
                None,
                "Ctrl+M",
            ),
            UserCommand(
                "zoom_window",
                "Zoom the front window",
                self.zoom_front_window,
                "Workspace",
            ),
            UserCommand(
                "window_title",
                "Change the front window's title",
                self.change_window_title,
                "Workspace",
                lambda: self._window_to_title() is not None,
                WINDOW_TITLE_SHORTCUT,
            ),
            UserCommand(
                "data_browser",
                "Show the Data Browser",
                self.show_data_browser,
                "Workspace",
                None,
                "Ctrl+B",
            ),
            UserCommand(
                "bring_all_to_front",
                "Bring all athina windows to the front",
                self.bring_all_windows_to_front,
                "Workspace",
            ),
            UserCommand(
                "manual",
                "Open the athina manual (online)",
                self.open_manual,
                "Help",
            ),
            UserCommand(
                "whats_new",
                "What's new in athina (online)",
                self.open_whats_new,
                "Help",
            ),
            UserCommand(
                "report_problem",
                "Report a problem (opens the issue page)",
                self.report_problem,
                "Help",
            ),
        ]

    # ------------------------------------------------------------- menus
    def _create_window_and_help_menus(self) -> None:
        """Window and Help, the last two (Help last, as on every Mac)."""
        self.window_menu = self.menuBar().addMenu("Window")
        self._window_menu_entries = self._add_command_entries(
            self.window_menu, WINDOW_MENU
        )
        self.action_workplace_spaces = self._window_menu_entries["workplace_spaces"][0]
        self._window_list_separator = self.window_menu.addSeparator()
        self._window_list_actions: list[QAction] = []
        self.window_menu.aboutToShow.connect(self._refresh_window_menu)

        self.help_menu = self.menuBar().addMenu("Help")
        self._help_menu_entries = self._add_command_entries(
            self.help_menu, HELP_MENU
        )
        self._add_commands_menu()
        self.help_menu.aboutToShow.connect(
            lambda: self._refresh_menu_commands(self._help_menu_entries)
        )
        self._refresh_window_and_help_menus()
        self._menu_keys_from_every_window()

    def _add_commands_menu(self) -> None:
        """Help > Commands, below Search Commands…: the keys to change, and
        the favorite and recent commands."""
        self.commands_menu = QMenu("Commands", self.help_menu)
        self.commands_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        self.action_shortcut_editor = self.commands_menu.addAction("Keyboard shortcuts...")
        self.action_shortcut_editor.triggered.connect(self.show_shortcut_editor)
        self.favorites_menu = self.commands_menu.addMenu("Favorites")
        self.recent_menu = self.commands_menu.addMenu("Recent")
        self.favorites_menu.aboutToShow.connect(self._fill_favorites_menu)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        entries = self.help_menu.actions()
        self.help_menu.insertMenu(entries[entries.index(self.action_command_palette) + 1], self.commands_menu)

    def _menu_keys_from_every_window(self) -> None:
        """Save, Open, the Command Palette… by their keys, whichever window is
        in front. The Mac's menu bar is there for every window; on Windows and
        Linux it is the Data Browser's, and Ctrl+S with an image in front saved
        nothing."""
        if sys.platform == "darwin" and self.menuBar().isNativeMenuBar():
            return
        for action in (
            self.action_new_experiment,
            self.action_open_experiment,
            self.action_save_experiment,
            self.action_save_experiment_as,
            self.action_show_import,
            self.action_preferences,
            self.action_command_palette,
        ):
            action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            self.addAction(action)

    # ----------------------------------------- the window an entry is for
    def _init_menu_context(self) -> None:
        self._front_before = None  # the window in front last, but this one (a weakref)
        self._menu_bar_for = None  # the same, once the menu bar was clicked
        self._browser_used = True  # since that window was in front
        self.second_menu_bar = None  # (app_menu_arrangement)

    def _follow_front_window(self, watched, kind) -> None:
        """Where the menu bar is part of the Data Browser (Windows, Linux), a
        click on it brings the Data Browser to the front, and its entries were
        for that: with an image in front, View > Slice Viewer and the Analysis
        tools opened the dataset selected in the list, Undo took back a move,
        and Info Cursor was greyed out. They are for the window that was in
        front (:meth:`_front_window`), until something else in the Data Browser
        is used."""
        if kind == QEvent.Type.WindowActivate:
            # (The Data Browser comes to the front again after a dialog and
            # after another program: its list is what was used last then.)
            if (
                watched is not self
                and watched.isWindow()  # (its widgets are told, too)
                and watched.windowType() not in _NOT_WINDOWS
                and not watched.isModal()
            ):
                self._front_before, self._menu_bar_for = weakref.ref(watched), None
                self._browser_used = False
        elif watched.window() is not self:
            return  # (the keys in an open menu, too)
        elif watched is not self.menuBar() and watched is not self.second_menu_bar:
            self._browser_used, self._menu_bar_for = True, None
        elif kind == QEvent.Type.MouseButtonPress and not self._browser_used:
            self._menu_bar_for = self._front_before

    def _window_before_menu_bar(self) -> QWidget | None:
        """The window that was in front when the Data Browser's own menu bar
        was clicked; None when the Data Browser itself was."""
        window = self._menu_bar_for() if self._menu_bar_for is not None else None
        if window is None or sip.isdeleted(window) or not window.isVisible() or window.isMinimized():
            return None
        return window

    def _add_command_entries(
        self, menu: QMenu, entries
    ) -> dict[str, tuple[QAction, str]]:
        added: dict[str, tuple[QAction, str]] = {}
        for entry in entries:
            if entry is None:
                menu.addSeparator()
                continue
            if isinstance(entry, str):
                getattr(self, entry)(menu)
                continue
            command_id, text = entry
            if command_id in APPLICATION_MENU_COMMANDS:
                # The role before the entry joins the menu (add_menu_entry).
                action = QAction(menu_text(text), menu)
                action.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
                menu.addAction(action)
            else:
                action = add_menu_entry(menu, text)
            if command_id == "command_palette":
                action.setShortcuts([QKeySequence(COMMAND_PALETTE_KEY), QKeySequence("Meta+K")])
                action.triggered.connect(self.show_command_palette)
                self.action_command_palette = action
                continue
            action.triggered.connect(
                lambda _checked=False, value=command_id: self.run_menu_command(value)
            )
            added[command_id] = (action, text)
        return added

    def _refresh_menu_commands(self, entries) -> None:
        """Shortcuts as they are now; entries that do not apply greyed out."""
        shortcuts = self._effective_command_shortcuts()
        for command_id, (action, text) in entries.items():
            command = self._commands.get(command_id)
            shortcut = shortcuts.get(command_id, "")
            action.setText(f"{text}\t{shortcut}" if shortcut else text)
            action.setEnabled(command is not None and command.is_enabled())

    def _refresh_window_and_help_menus(self) -> None:
        """After a command or a shortcut change (the keys a menu shows are
        the keys macOS gives its entries)."""
        if getattr(self, "_window_menu_entries", None) is None:
            return
        self._refresh_menu_commands(self._window_menu_entries)
        self._refresh_menu_commands(self._help_menu_entries)

    def _refresh_window_menu(self) -> None:
        """The open windows, by kind, below the commands."""
        self._refresh_menu_commands(self._window_menu_entries)
        self._refresh_saved_graphs_menu()
        menu = self.window_menu
        for action in self._window_list_actions:
            menu.removeAction(action)
            action.deleteLater()
        self._window_list_actions = []
        front = self._front_window()
        previous = None
        windows = self._athina_windows()
        titles = self.experiment.list_names(
            (self.experiment.get(str(getattr(window, "item_id", "") or "")) for _group, window in windows),
            [window.windowTitle().replace("[*]", "").strip() for _group, window in windows],
        )
        for (group, window), title in zip(windows, titles):
            if previous is not None and group != previous:
                self._window_list_actions.append(menu.addSeparator())
            previous = group
            action = add_menu_entry(menu, title)
            if window is front:
                action.setCheckable(True)
                action.setChecked(True)
            reference = weakref.ref(window)
            action.triggered.connect(
                lambda _checked=False, ref=reference: self._bring_window_to_front(ref())
            )
            self._window_list_actions.append(action)
        self._window_list_separator.setVisible(bool(self._window_list_actions))

    # ----------------------------------------------------------- windows
    def _athina_windows(self) -> list[tuple[int, QWidget]]:
        """The open athina windows as (kind, window): the Data Browser,
        then image windows, graphs, and the other windows, each kind by
        title. Minimized windows count; menus and modal dialogs do not."""
        found = []
        for widget in QApplication.topLevelWidgets():
            try:
                if (
                    sip.isdeleted(widget)
                    or not widget.isWindow()
                    or not widget.isVisible()
                    or widget.windowType() in _NOT_WINDOWS
                    or (isinstance(widget, QDialog) and widget.isModal())
                ):
                    continue
                title = widget.windowTitle().replace("[*]", "").strip()
            except RuntimeError:  # deleted meanwhile
                continue
            if title:
                found.append((self._window_kind(widget), title.casefold(), widget))
        found.sort(key=lambda entry: entry[:2])
        return [(kind, widget) for kind, _title, widget in found]

    def _window_kind(self, widget) -> int:
        if widget is self or isinstance(widget, ExperimentBrowserWindow):
            return 0
        if isinstance(widget, StackDisplayWindow):
            return 1
        if isinstance(
            widget, (ProfileGraphMixin, LineSliceWindow, SavedProfilesOverviewWindow)
        ):
            return 2
        return 3

    def _window_menu_target(self):
        """The window Minimize and Zoom act on: the front athina window."""
        window = self._front_window()
        if window is None:
            return None
        try:
            if sip.isdeleted(window) or window.windowType() in _NOT_WINDOWS:
                return None
        except RuntimeError:
            return None
        return window

    @staticmethod
    def _bring_window_to_front(window) -> None:
        if window is None:
            return
        try:
            if sip.isdeleted(window):
                return
            if window.isMinimized():
                window.setWindowState(
                    window.windowState() & ~Qt.WindowState.WindowMinimized
                )
            window.raise_()
            window.activateWindow()
        except RuntimeError:  # closed meanwhile
            pass

    def _window_to_close(self):
        """The window Close Window (⌘W) closes: the front one. The Data Browser
        only where athina goes on without it (on Windows and Linux closing it
        ends athina)."""
        window = self._window_menu_target()
        return None if window is self and not self._goes_on_without_browser() else window

    def close_front_window(self) -> None:
        window = self._window_to_close()
        if window is not None:
            window.close()

    def minimize_front_window(self) -> None:
        window = self._window_menu_target()
        if window is not None:
            window.showMinimized()

    def zoom_front_window(self) -> None:
        """Fill the screen with the front window, or give it back its size."""
        window = self._window_menu_target()
        if window is None:
            return
        if window.isMaximized():
            window.showNormal()
        else:
            window.showMaximized()

    # ------------------------------------------------------ window title
    def _window_to_title(self) -> OwnTitle | FigureWindow | None:
        """The window Window Title… is for: the front one, if it is an image
        window, a graph or a figure. With the Data Browser, a panel or the console in
        front (the menu bar of Windows and Linux is the Data Browser's), the
        image window or graph that was in front last."""
        front = self._front_window()
        if isinstance(front, OwnTitle | FigureWindow):
            return front
        beside = (
            None,
            self,
            self.processing_window,
            self.one_d_operations_window,
            self.four_d_processing_window,
            *self.individual_processing_windows.values(),
            self.spaces_panel,
            self.task_center,
            self.drawing_palette,
            self.python_console_window,
        )
        if not any(front is window for window in beside):
            return None  # another tool's window, a note, a dialog
        last = self._last_titled_window
        for window in (
            last() if last is not None else None,
            self._active_stack_display_window,
        ):
            if window is None or sip.isdeleted(window) or not window.isVisible():
                continue
            return window
        return None

    def change_window_title(self) -> None:
        """Window Title… (⌘Y): ask for the title of the front image window or
        graph. Its dataset keeps its name; an empty title brings the usual
        one back."""
        window = self._window_to_title()
        if window is None:
            return
        if isinstance(window, FigureWindow):  # its title is the figure's name
            self.rename_figure(window.figure_id)
            return
        before = window.own_title
        title = ask_window_title(window)
        if title is None or sip.isdeleted(window):
            return
        window.set_own_title(title)
        if window.own_title == before:
            return
        self._mark_experiment_layout_dirty("layout:window title")
        # What names the window, beside the Window menu.
        self._refresh_1d_operations_target(window)
        self._retarget_drawing_palette()
        if self._spaces_last_window is window:
            self.spaces_panel.set_top_window(window.windowTitle())

    def bring_all_windows_to_front(self) -> None:
        """Every athina window in front of other applications' windows: the
        Data Browser lowest, then the images, graphs and other windows, and
        the front window on top."""
        front = self._window_menu_target()
        for _kind, window in self._athina_windows():
            if not window.isMinimized():
                window.raise_()
        if front is not None and not front.isMinimized():
            self._bring_window_to_front(front)

    # -------------------------------------------------------------- help
    def open_manual(self) -> None:
        self._open_url(MANUAL_URL)

    def open_whats_new(self) -> None:
        self._open_url(WHATS_NEW_URL)

    def open_supported_files(self) -> None:
        """File > Import > Supported Files…, and the Import window's All
        formats: the manual's table of what athina reads."""
        self._open_url(SUPPORTED_FILES_URL)

    def report_problem(self) -> None:
        self._open_url(REPORT_PROBLEM_URL)

    def _open_url(self, url: str) -> None:
        if not QDesktopServices.openUrl(QUrl(url)):
            self.notify(f"Could not open {url} in a browser.", 8000)
