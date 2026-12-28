"""The Data Browser is a window like the others: on the Mac athina goes on
without it.

The Mac's menu bar is there whichever window is open, so its images, graphs
and commands do without the Data Browser. Its close button and Close Window
(⌘W) only hide it, and ask nothing, for nothing is lost. While it is closed the
image or saved profile in front is what is selected there. Window > Data Browser
(⌘B) brings it back from any window of athina; so do a click on athina in the
Dock while no window is open, New and Open Experiment, and an image's Show
source data. ⌘Q ends athina, with its questions, the Data Browser open or
closed.

On Windows and Linux the menus are part of the Data Browser: closing it ends
athina, and Ctrl+B brings it to the front.

MainWindow takes these methods from :class:`BrowserWindowMixin`.
"""

from __future__ import annotations

import sys
import textwrap

from PyQt6 import sip
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QProgressDialog, QSizePolicy, QStatusBar

from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.ui_features import say_in_window

# The Mac's own way out of full screen: hidden before that is over, the window
# leaves an empty screen behind.
LEAVING_FULL_SCREEN_MS = 1000
MESSAGE_MS = 4000
# Windows that are none of athina's own: menus, lists and tooltips.
_PASSING = (Qt.WindowType.Popup, Qt.WindowType.ToolTip, Qt.WindowType.SplashScreen)


class BrowserStatusBar(QStatusBar):
    """The status bar of the Data Browser. What a command says there is said
    in the window in front (``elsewhere``) while the Data Browser is closed."""

    def __init__(self, elsewhere, parent=None) -> None:
        super().__init__(parent)
        self._elsewhere = elsewhere
        # As QMainWindow's own: a long message does not widen the window.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        # Its end is cut then: the tooltip has all of it.
        self.messageChanged.connect(lambda message: self.setToolTip(textwrap.fill(message, 90)))

    def showMessage(self, message: str, timeout: int = 0) -> None:  # noqa: N802 (Qt API)
        super().showMessage(message, timeout)
        self._elsewhere(message, timeout)

    def show_here(self, message: str, timeout: int = 0) -> None:
        """A message for the Data Browser alone: what is told again and again
        and was not asked for (the image in front, how far a run is)."""
        super().showMessage(message, timeout)


class BrowserWindowMixin:
    """The Data Browser as a window that closes (``self`` is the main window)."""

    def _init_browser_window(self) -> None:
        self._browser_closed = False  # by the user, and athina goes on
        self._closes_for_good = False  # athina is asked to end
        self._told_how_to_reopen = False
        self._selected_before = None  # in the Data Browser, as it was closed
        self._profile_in_front = None  # a weak reference to a saved profile's window
        self.setStatusBar(BrowserStatusBar(self._say_without_browser, self))
        QApplication.instance().applicationStateChanged.connect(self._athina_came_to_front)

    def _goes_on_without_browser(self) -> bool:
        """Whether athina stays open when the Data Browser closes: where its
        menus are not part of that window."""
        return sys.platform == "darwin" and self.menuBar().isNativeMenuBar()

    def close_data_browser(self) -> None:
        """The Data Browser's close button on the Mac: hide it."""
        if not self._browser_closed:
            self._selected_before = (self.workspace.selected_node(), self.workspace.selected_item_ids())
        self._browser_closed = True
        # Of windows that close, the last one would end athina.
        QApplication.setQuitOnLastWindowClosed(False)
        if self.isFullScreen():
            self.showNormal()
            QTimer.singleShot(LEAVING_FULL_SCREEN_MS, self._hide_closed_browser)
        else:
            self._hide_closed_browser()

    def _hide_closed_browser(self) -> None:
        if not self._browser_closed:
            return  # asked for again meanwhile
        self.hide()
        self._select_image_in_front()
        if not self._told_how_to_reopen:  # (said to nobody with no window open: the next time)
            self._told_how_to_reopen = self._say_without_browser(
                f"athina stays open: {native_shortcut_text('Ctrl+B')} opens the Data Browser again, {native_shortcut_text('Ctrl+Q')} quits."
            )

    def _select_image_in_front(self) -> None:
        """While the Data Browser is closed, nobody sees which datasets are
        selected there: the image in front is, or the saved profile. Change
        Scaling, Export, the Slice Viewer and others take the selection first,
        and changed or saved a dataset that was selected some time before."""
        if self._browser_closed and not self.workspace.naming_a_row_of(self.experiment):
            profile = self._profile_in_front() if self._profile_in_front is not None else None
            in_front = profile is not None and not sip.isdeleted(profile) and profile.isVisible()
            self.workspace.select_only(profile.item_id if in_front else self.active_window_id)

    def show_data_browser(self) -> None:
        """Window > Data Browser (⌘B): in front of the other windows, opened
        again if it was closed or minimized."""
        self._browser_closed = False
        if self._selected_before is not None:  # as it was left
            node, item_ids = self._selected_before
            self._selected_before = None
            if node is None or node[0] == "dataset" or not self.workspace.reveal_node(*node):
                self.workspace.select_datasets(item_ids)  # (those removed meanwhile have no row)
        if not self.isVisible():
            self.show()
        QApplication.setQuitOnLastWindowClosed(True)
        self._bring_window_to_front(self)

    def _reopen_data_browser(self) -> None:
        """Another experiment: its datasets are listed there, and without an
        image window of its own nothing of it would be seen."""
        if self._browser_closed:
            self._selected_before = None  # of the experiment before
            self.show_data_browser()

    def _athina_came_to_front(self, state) -> None:
        """A click on athina in the Dock while none of its windows is open:
        the Data Browser is there again."""
        if state == Qt.ApplicationState.ApplicationActive and self._browser_closed:
            QTimer.singleShot(0, self._show_browser_if_alone)

    def _show_browser_if_alone(self) -> None:
        """Also after an import: with no window open its datasets came, and
        its message was said, where nobody saw them."""
        if self._browser_closed and not self._athina_windows():
            self.show_data_browser()

    def _close_for_good(self) -> bool:
        """Close the Data Browser and with it athina, after its questions;
        False: the user keeps athina open."""
        self._closes_for_good = True
        try:
            return self.close()
        finally:
            self._closes_for_good = False

    # ------------------------------------------------ messages without it
    def _say_without_browser(self, message: str, timeout: int = 0) -> bool:
        """What the status bar says, over the window in front while the Data
        Browser is closed; whether there was one."""
        if not self._browser_closed or not message:
            return False
        window = self._window_for_messages()
        if window is not None:
            # (0: until the next message; long ones take longer to read.)
            say_in_window(window, message, timeout or max(MESSAGE_MS, 60 * len(message)))
        return window is not None

    def _window_for_messages(self):
        """The window the user is at, not a menu, a question or a progress
        window, which are about to close (what a run ended with was gone with
        its own); without any the active image's, else any open one."""
        front = QApplication.activeWindow()
        while front is not None and (
            front.windowType() in _PASSING or isinstance(front, QProgressDialog)
            or (isinstance(front, QDialog) and front.isModal())
        ):
            owner = front.parentWidget()
            front = None if owner is None else owner.window()
        open_ones = [window for _kind, window in self._athina_windows()]
        for window in (front, self._active_stack_display_window, *open_ones):
            if (
                window is not None and window is not self and not sip.isdeleted(window)
                and window.isVisible() and not window.isMinimized()
            ):
                return window
        return None
