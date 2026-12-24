"""Copy the frontmost graph or image, with its axes, to the clipboard.

Cmd+C (macOS) or Ctrl+C (Windows/Linux) copies a figure from the active
athina window so it can be pasted into PowerPoint and similar
applications. Text widgets keep their normal copy behaviour.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QRectF, Qt
from PyQt6.QtGui import QColor, QCursor, QImage, QKeySequence, QPainter, QPen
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

from pyathina.graph_dialogs import without_frame
from pyathina.qt_exit import install_application_event_filter
from pyathina.ui_features import say_in_window

LOGGER = logging.getLogger(__name__)

# Rendered width floor and oversampling, so pasted figures stay sharp when
# enlarged on a slide.
MINIMUM_EXPORT_WIDTH = 1600
EXPORT_SCALE = 2.0
MAXIMUM_EXPORT_SCALE = 4.0
# A curve of more points is drawn in segments (long_curves_in_segments).
LONG_CURVE = 2000
_FILTER_PROPERTY = "_pyathina_figure_copy_filter"


class FigurePainter(QPainter):
    """Paints a picture of a graph with its lines ``line_scale`` times as
    wide. Qt draws a "cosmetic" line, as pyqtgraph's all are, so many pixels
    of the picture wide, however large the picture is: curves came out 2 to 4
    times too thin in a copied graph, arrows as hairlines at 600 dpi."""

    def __init__(self, image: QImage, line_scale: float) -> None:
        super().__init__(image)
        self.line_scale = float(line_scale)

    def setPen(self, pen) -> None:  # noqa: N802 (Qt API)
        if isinstance(pen, QPen) and pen.isCosmetic():
            pen = QPen(pen)
            pen.setWidthF((pen.widthF() or 1.0) * self.line_scale)  # (0 is 1 pixel)
        super().setPen(pen)


@contextmanager
def scaled_axis_lines(axes: Iterable[pg.AxisItem], width: float = 1.0) -> Iterator[None]:
    """For the moment the axis lines and ticks of ``axes`` scale with a
    picture (an axis plays them from a record of its own, past
    :class:`FigurePainter`): ``width`` logical pixels wide."""
    kept = [
        (axis, getattr(axis, "_pen", None), getattr(axis, "_tickPen", None)) for axis in axes
    ]
    try:
        for axis, *_pens in kept:
            pens = [QPen(axis.pen()), QPen(axis.tickPen())]
            for pen in pens:
                pen.setCosmetic(False)
                pen.setWidthF(max(1.0, pen.widthF()) * width)
            axis._pen, axis._tickPen = pens
            axis.picture = None
        yield
    finally:
        for axis, pen, tick_pen in kept:
            axis._pen, axis._tickPen, axis.picture = pen, tick_pen, None


@contextmanager
def long_curves_in_segments(view: pg.GraphicsView) -> Iterator[None]:
    """For the moment the long curves of ``view`` are drawn segment by
    segment. pyqtgraph does so itself where a pen is wider than a pixel, as
    Qt needs seconds for the path of such a line (10 s for 30,000 points);
    it cannot know that :class:`FigurePainter` makes the others wider."""
    curves = []
    for item in view.scene().items():
        if not isinstance(item, pg.PlotCurveItem) or item.opts.get("segmentedLineMode") != "auto":
            continue
        pen, (x, _y) = item.opts["pen"], item.getData()
        # (Dashes run along a path; where two segments of a transparent line
        # meet it would show.)
        if x is not None and len(x) > LONG_CURVE and isinstance(pen, QPen) and (
            pen.style() == Qt.PenStyle.SolidLine and pen.isSolid() and pen.color().alpha() == 255
        ):
            curves.append(item)
    try:
        for curve in curves:
            curve.opts["segmentedLineMode"] = "on"
        yield
    finally:
        for curve in curves:
            curve.opts["segmentedLineMode"] = "auto"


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
    # The lines as wide as on this screen, which shows so many pixels of its
    # own for each of the window's.
    on_screen = view.devicePixelRatioF()
    axes = [item for item in view.scene().items() if isinstance(item, pg.AxisItem)]
    painter = FigurePainter(image, scale / on_screen)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        # (Whole pixels: of 1.3, some of the grid's lines were 1 wide, some 2.)
        width_on_axes = max(1, round(scale / on_screen)) / scale
        with scaled_axis_lines(axes, width_on_axes), long_curves_in_segments(view), without_frame(view.scene()):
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


def displayed_picture(view: pg.GraphicsView, width: float) -> QImage:
    """``view`` as on screen, ``width`` pixels wide. In place of pyqtgraph's
    ImageExporter, whose lines are so many pixels of the picture wide."""
    # (An arrow map is painted from pixels kept of it, but in export mode.)
    items = [item for item in view.scene().items() if hasattr(item, "setExportMode")]
    for item in items:
        item.setExportMode(True, {"antialias": True, "resolutionScale": 1.0})
    try:
        image = render_view(view, scale=max(1.0, float(width)) / max(1, view.width()))
    finally:
        for item in items:
            item.setExportMode(False)
    dots_per_meter = int(round(view.logicalDpiX() / 0.0254))
    image.setDotsPerMeterX(dots_per_meter)
    image.setDotsPerMeterY(dots_per_meter)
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
    whole = getattr(window, "copy_figure", None)
    view = figure_view_for_window(window, preferred)
    if view is None:  # (a figure's page is none of pyqtgraph's)
        return bool(whole(preferred)) if callable(whole) else False
    # Windows with a single figure may provide a tailored rendering (for
    # example, image displays embed dataset metadata). Use it unless the
    # user points at a different graph in a multi-graph window.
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
        say_in_window(
            window,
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
        say_in_window(
            window,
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
