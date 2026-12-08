"""The windows that hold the operations panels, and the panels detached
from them: each fits its screen and says when the user hides it.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal, QRect, QSize, Qt
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget

from pyathina.operations_panels import OneDOperationsPanel, ProcessingPanel
from pyathina.ui_features import defer_call


class _MonitorAwarePanelWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._preferred_panel_size = QSize(420, 620)
        self._screen_signal_connected = False
        self._fitting_to_screen = False
        self._fit_generation = 0
        self.setMinimumSize(260, 220)
        self.resize(self._preferred_panel_size)

    def set_panel_widget(self, widget: QWidget) -> None:
        """The panel back in this window, from a tab of the Operations
        window (Preferences > Workspace > Tabs in the Operations window)."""
        if self.centralWidget() is widget:
            return
        widget.setWindowFlags(Qt.WindowType.Widget)
        widget.setParent(self)
        self.setCentralWidget(widget)
        widget.show()

    def take_panel_widget(self) -> QWidget | None:
        """The panel out of this window (hidden, without a parent), to be a
        tab of the Operations window."""
        widget = self.takeCentralWidget()
        if widget is not None:
            widget.hide()
            widget.setParent(None)
        return widget

    def showEvent(self, event) -> None:
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not self._screen_signal_connected:
            handle.screenChanged.connect(self._screen_changed)
            self._screen_signal_connected = True
        generation = self._fit_generation
        defer_call(self, lambda generation=generation: (
                self.fit_to_current_screen()
                if generation == self._fit_generation
                else None
            ), 0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # A zoomed size (Window > Zoom) is not the panel's own: kept, it
        # filled the screen again at the next fit.
        if (
            self.isVisible()
            and not self._fitting_to_screen
            and not (self.isMaximized() or self.isFullScreen())
        ):
            self._preferred_panel_size = QSize(event.size())

    def _screen_changed(self, screen) -> None:
        defer_call(self, lambda: self.fit_to_current_screen(screen), 0)

    def fit_to_current_screen(self, screen=None) -> None:
        # The screen that screenChanged named may be gone by the time this
        # deferred call runs: Qt deletes a display's QScreen when the display
        # is disconnected (asleep, unplugged), and lists only the live ones.
        if screen is not None and screen not in QApplication.screens():
            screen = None
        target_screen = screen or self.screen() or QApplication.primaryScreen()
        if target_screen is None:
            return
        available = target_screen.availableGeometry().adjusted(
            12,
            12,
            -12,
            -12,
        )
        self._fit_to_available_geometry(available)

    def _fit_to_available_geometry(self, available: QRect) -> None:
        if available.isEmpty():
            return
        self._fit_generation += 1
        self.setMinimumSize(
            min(self.minimumWidth(), max(1, available.width())),
            min(self.minimumHeight(), max(1, available.height())),
        )
        frame = self.frameGeometry()
        frame_extra_width = max(0, frame.width() - self.width())
        frame_extra_height = max(0, frame.height() - self.height())
        maximum_width = max(1, available.width() - frame_extra_width)
        maximum_height = max(1, available.height() - frame_extra_height)
        target_width = max(
            1,
            min(
            self._preferred_panel_size.width(),
            maximum_width,
            ),
        )
        target_height = max(
            1,
            min(
            self._preferred_panel_size.height(),
            maximum_height,
            ),
        )

        self._fitting_to_screen = True
        try:
            old_minimum = self.minimumSize()
            old_maximum = self.maximumSize()
            self.setFixedSize(target_width, target_height)
            self.resize(target_width, target_height)
            frame = self.frameGeometry()
            left = min(
                max(frame.left(), available.left()),
                max(available.left(), available.right() - frame.width() + 1),
            )
            top = min(
                max(frame.top(), available.top()),
                max(available.top(), available.bottom() - frame.height() + 1),
            )
            frame_offset = self.pos() - frame.topLeft()
            self.move(left + frame_offset.x(), top + frame_offset.y())
            restored_minimum = (
                QSize(
                    min(old_minimum.width(), maximum_width),
                    min(old_minimum.height(), maximum_height),
                )
                if (
                    old_minimum.width() > maximum_width
                    or old_minimum.height() > maximum_height
                )
                else old_minimum
            )
            defer_call(self, lambda: (
                    self.setMinimumSize(restored_minimum),
                    self.setMaximumSize(old_maximum),
                ), 0)
        finally:
            self._fitting_to_screen = False


class ProcessingWindow(_MonitorAwarePanelWindow):
    user_hidden = pyqtSignal()

    def __init__(self, panel: ProcessingPanel, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina Operations Panel")
        self._preferred_panel_size = QSize(420, 620)
        self.resize(self._preferred_panel_size)
        self.setCentralWidget(panel)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class OneDOperationsWindow(_MonitorAwarePanelWindow):
    """Persistent standalone window for the 1D data processing panel."""

    user_hidden = pyqtSignal()

    def __init__(self, panel: OneDOperationsPanel, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina 1D data processing Panel")
        self.setCentralWidget(panel)
        self._preferred_panel_size = QSize(380, 520)
        self.resize(self._preferred_panel_size)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class FourDProcessingWindow(_MonitorAwarePanelWindow):
    """Persistent standalone window for the 4D data processing panel
    (:attr:`ProcessingPanel.four_d_page`)."""

    user_hidden = pyqtSignal()

    def __init__(self, panel: QWidget, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina 4D data processing Panel")
        self.setCentralWidget(panel)
        self._preferred_panel_size = QSize(380, 440)
        self.resize(self._preferred_panel_size)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class IndividualProcessingWindow(_MonitorAwarePanelWindow):
    reattach_requested = pyqtSignal(str)

    def __init__(
        self,
        panel_id: str,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.panel_id = str(panel_id)
        self._allow_close = False
        self.setWindowTitle(f"athina {title} Panel")

    def set_panel_widget(self, widget: QWidget) -> None:
        if self.centralWidget() is widget:
            return
        widget.setWindowFlags(Qt.WindowType.Widget)
        widget.setParent(self)
        self.setCentralWidget(widget)
        self._preferred_panel_size = QSize(
            min(self._preferred_panel_size.width(), 420),
            min(self._preferred_panel_size.height(), 620),
        )
        self.resize(self._preferred_panel_size)
        widget.show()

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.reattach_requested.emit(self.panel_id)
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()
