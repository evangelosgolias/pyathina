"""Copy the frontmost graph or image, with its axes, to the clipboard.

Cmd+C (macOS) or Ctrl+C (Windows/Linux) copies a figure from the active
athina window so it can be pasted into PowerPoint and similar
applications. Text widgets keep their normal copy behaviour.
"""

from __future__ import annotations

import logging

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QRectF, Qt
from PyQt6.QtGui import QColor, QCursor, QImage, QKeySequence, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QTextEdit,
    QToolButton,
    QWidget,
)

from pyathina.qt_exit import install_application_event_filter

LOGGER = logging.getLogger(__name__)

# Rendered width floor and oversampling, so pasted figures stay sharp when
# enlarged on a slide.
MINIMUM_EXPORT_WIDTH = 1600
EXPORT_SCALE = 2.0
MAXIMUM_EXPORT_SCALE = 4.0
_FILTER_PROPERTY = "_pyathina_figure_copy_filter"


def render_view(view: pg.GraphicsView, *, scale: float | None = None) -> QImage:
    """Render a pyqtgraph view (plot or image, including axes) to an image.

    The view is painted at a higher device-pixel ratio, so text, line widths
    and markers all scale together, exactly as on a high-DPI screen.
    """
    width = max(1, view.width())
    height = max(1, view.height())
    if scale is None:
        scale = min(
            MAXIMUM_EXPORT_SCALE,
            max(EXPORT_SCALE, MINIMUM_EXPORT_WIDTH / width),
        )
    image = QImage(
        int(round(width * scale)),
        int(round(height * scale)),
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.setDevicePixelRatio(scale)
    background = view.backgroundBrush().color()
    image.fill(background if background.alpha() else QColor("white"))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        view.render(painter, QRectF(0, 0, width, height), view.rect())
    finally:
        painter.end()
    image.setDevicePixelRatio(1.0)
    dots_per_meter = int(round(96.0 * scale / 0.0254))
    image.setDotsPerMeterX(dots_per_meter)
    image.setDotsPerMeterY(dots_per_meter)
    image.setText("Software", "athina")
    window = view.window()
    if window is not None and window.windowTitle():
        image.setText("Title", window.windowTitle())
    return image


def _visible_views(window: QWidget) -> list[pg.GraphicsView]:
    return [
        view
        for view in window.findChildren(pg.GraphicsView)
        if view.isVisible() and view.width() > 1 and view.height() > 1
    ]


def _view_containing(widget: QWidget | None) -> pg.GraphicsView | None:
    while widget is not None:
        if isinstance(widget, pg.GraphicsView):
            return widget
        widget = widget.parentWidget()
    return None


def figure_view_for_window(
    window: QWidget,
    preferred: QWidget | None = None,
) -> pg.GraphicsView | None:
    """Choose the graph to copy: the one under the mouse, else the one that
    received the shortcut or has focus, else the largest visible graph."""
    views = _visible_views(window)
    if not views:
        return None
    for candidate in (
        QApplication.widgetAt(QCursor.pos()),
        preferred,
        QApplication.focusWidget(),
    ):
        view = _view_containing(candidate)
        if view in views:
            return view
    return max(views, key=lambda view: view.width() * view.height())


def copy_window_figure(
    window: QWidget | None,
    preferred: QWidget | None = None,
) -> bool:
    """Copy the active figure of ``window``; return whether anything was copied."""
    if window is None:
        return False
    view = figure_view_for_window(window, preferred)
    if view is None:
        return False
    # Windows with a single figure may provide a tailored rendering (for
    # example, image displays embed dataset metadata). Use it unless the
    # user points at a different graph in a multi-graph window.
    whole = getattr(window, "copy_figure", None)
    if callable(whole):  # a window of several pictures that copies them all
        return bool(whole(preferred))
    custom = getattr(window, "copy_displayed_image_to_clipboard", None)
    if callable(custom) and len(_visible_views(window)) == 1:
        return bool(custom())
    try:
        image = render_view(view)
        QApplication.clipboard().setImage(image)
    except Exception:
        LOGGER.exception("Copying figure to the clipboard failed")
        return False
    if isinstance(window, QMainWindow):
        window.statusBar().showMessage(
            f"Copied figure to clipboard ({image.width()} x {image.height()} px).",
            4000,
        )
    return True


def copy_view_figure(view: pg.GraphicsView) -> bool:
    """Copy one graph (with axes) to the clipboard and report it."""
    try:
        image = render_view(view)
        QApplication.clipboard().setImage(image)
    except Exception:
        LOGGER.exception("Copying figure to the clipboard failed")
        return False
    window = view.window()
    if isinstance(window, QMainWindow):
        window.statusBar().showMessage(
            f"Copied figure to clipboard ({image.width()} x {image.height()} px).",
            4000,
        )
    return True


COPY_TOOLTIP = "Copy this graph to the clipboard, with axes, for slides"


def make_copy_figure_button(view_getter) -> QToolButton:
    """Toolbar button that copies the graph returned by ``view_getter``."""
    from pyathina.toolbar import ToolButton

    shortcut = QKeySequence(QKeySequence.StandardKey.Copy).toString(
        QKeySequence.SequenceFormat.NativeText
    )
    button = ToolButton("Copy", "copy", tooltip=f"{COPY_TOOLTIP} ({shortcut})")
    button.setAccessibleName("Copy figure")
    button.clicked.connect(lambda: copy_view_figure(view_getter()))
    return button


class _CornerCopyButton(QObject):
    """Keep a small copy button in the top-right corner of a graph."""

    MARGIN = 6

    def __init__(self, view: pg.GraphicsView) -> None:
        super().__init__(view)
        from pyathina.icons import set_icon

        self.view = view
        self.button = QToolButton(view)
        self.button.setAutoRaise(True)
        self.button.setAccessibleName("Copy figure")
        self.button.setToolTip(COPY_TOOLTIP)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        set_icon(self.button, "copy", size=14)
        self.button.clicked.connect(lambda: copy_view_figure(self.view))
        self.button.raise_()
        view.installEventFilter(self)
        self._place()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.view and event.type() in {
            QEvent.Type.Resize,
            QEvent.Type.Show,
        }:
            self._place()
        return False

    def _place(self) -> None:
        hint = self.button.sizeHint()
        self.button.resize(hint)
        self.button.move(
            max(0, self.view.width() - hint.width() - self.MARGIN),
            self.MARGIN,
        )
        self.button.raise_()


def add_corner_copy_button(view: pg.GraphicsView) -> QToolButton:
    """Add a copy button to the corner of a graph; return the button."""
    helper = _CornerCopyButton(view)
    view.setProperty("_pyathina_corner_copy", True)
    return helper.button


def _is_text_target(widget: QWidget | None) -> bool:
    """Return whether Cmd/Ctrl+C should keep its normal meaning here."""
    if widget is None:
        return False
    if isinstance(
        widget,
        (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QAbstractItemView),
    ):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    if isinstance(widget, QLabel) and widget.hasSelectedText():
        return True
    return False


class FigureCopyShortcut(QObject):
    """Application-wide Cmd/Ctrl+C handler for figures."""

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if (
            event.type() == QEvent.Type.KeyPress
            and event.matches(QKeySequence.StandardKey.Copy)
            and isinstance(watched, QWidget)
        ):
            focus = QApplication.focusWidget()
            if _is_text_target(focus):
                return False
            window = QApplication.activeWindow()
            if window is None or not isinstance(watched, QWidget):
                return False
            if watched.window() is not window:
                return False
            return copy_window_figure(window, preferred=watched)
        return False


def install_figure_copy_shortcut(app: QApplication | None = None) -> FigureCopyShortcut | None:
    """Install the handler once per application and return it."""
    app = app or QApplication.instance()
    if app is None:
        return None
    existing = getattr(app, _FILTER_PROPERTY, None)
    if existing is not None:
        return existing
    handler = FigureCopyShortcut(app)
    install_application_event_filter(handler, app)
    setattr(app, _FILTER_PROPERTY, handler)
    return handler
