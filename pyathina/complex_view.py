"""The parts of an image window that show complex values: the Show as box
and the key drawn over the image in the Phase and Color views.

The Show as box sits in the toolbar of a complex dataset's image window
only. Its list is a menu: the five views (pyathina.complex_data.VIEWS),
then Phase in degrees, Unwrap phase and Colour wheel, then Extract to
dataset… and Remove phase ramp….

The key is a small disk in the image's top-right corner (it can be
dragged): in the Phase view the colours of the phase on the image's
colour table, anticlockwise from 0 on the right; in the Colour view the
hue of the phase with the brightness of the magnitude growing outwards. It
belongs to the graph, so Copy and Export graphics include it.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QColor, QFont, QImage, QPainter, QPen
from PyQt6.QtWidgets import QComboBox, QMenu

from pyathina import complex_data
from pyathina.color_wheel import lut_colors


class ShowAsBox(QComboBox):
    """What a complex image shows: a box whose list is a menu with the
    views, the phase options and Extract to dataset…"""

    view_chosen = pyqtSignal(str)
    degrees_toggled = pyqtSignal(bool)
    unwrap_toggled = pyqtSignal(bool)
    wheel_toggled = pyqtSignal(bool)
    extract_requested = pyqtSignal()
    phase_ramp_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        for view in complex_data.VIEWS:
            self.addItem(complex_data.VIEW_TEXT[view], view)
        # Never wider than its longest view (memory: no window auto-resize).
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.setMinimumContentsLength(9)
        self.setToolTip(
            "Show as: what the image shows of its complex values (the "
            "values stay complex). Magnitude |z|, real or imaginary part, "
            "phase, or color: hue from the phase, brightness from the "
            "magnitude."
        )
        self.setAccessibleName("Show as")
        self.degrees = False
        self.unwrap = False
        self.wheel = True
        self.menu: QMenu | None = None
        self.currentIndexChanged.connect(self._index_changed)

    def view(self) -> str:
        return str(self.currentData())

    def set_view(self, view: str) -> None:
        """Show ``view`` in the box without telling anyone."""
        index = self.findData(view)
        if index >= 0 and index != self.currentIndex():
            self.blockSignals(True)
            try:
                self.setCurrentIndex(index)
            finally:
                self.blockSignals(False)

    def _index_changed(self, _index: int) -> None:
        self.view_chosen.emit(self.view())

    def build_menu(self) -> QMenu:
        """The list as a menu (built each time it opens)."""
        menu = QMenu(self)
        group = QActionGroup(menu)
        group.setExclusive(True)
        current = self.view()
        for view in complex_data.VIEWS:
            action = QAction(complex_data.VIEW_TEXT[view], menu)
            action.setCheckable(True)
            action.setChecked(view == current)
            action.setData(view)
            action.triggered.connect(
                lambda _checked=False, value=view: self._choose(value)
            )
            group.addAction(action)
            menu.addAction(action)
        menu.addSeparator()
        for text, value, signal, tip in (
            (
                "Phase in degrees", self.degrees, self.degrees_toggled,
                "The phase in degrees (−180…180) instead of radians (−π…π).",
            ),
            (
                "Unwrap phase", self.unwrap, self.unwrap_toggled,
                "Remove the 2π jumps of the phase within each image "
                "(scikit-image unwrap_phase).",
            ),
            (
                "Color wheel", self.wheel, self.wheel_toggled,
                "The key of the Phase and Color views in the image's corner.",
            ),
        ):
            action = QAction(text, menu)
            action.setCheckable(True)
            action.setChecked(bool(value))
            action.setToolTip(tip)
            action.toggled.connect(signal.emit)
            menu.addAction(action)
        menu.addSeparator()
        extract = QAction("Extract to dataset…", menu)
        extract.setToolTip(
            "Make real datasets of the magnitude, phase, real or imaginary "
            "part, for the tools that work on real values."
        )
        extract.triggered.connect(lambda _checked=False: self.extract_requested.emit())
        menu.addAction(extract)
        ramp = QAction("Remove phase ramp…", menu)
        ramp.setToolTip(
            "Remove the phase ramp and offset (or the offset only) of each "
            "layer; the values stay complex. Restore from backup undoes it."
        )
        ramp.triggered.connect(lambda _checked=False: self.phase_ramp_requested.emit())
        menu.addAction(ramp)
        menu.setToolTipsVisible(True)
        return menu

    def _choose(self, view: str) -> None:
        index = self.findData(view)
        if index >= 0:
            if index == self.currentIndex():
                self.view_chosen.emit(view)
            else:
                self.setCurrentIndex(index)

    def showPopup(self) -> None:  # noqa: N802 (Qt API)
        self.menu = self.build_menu()
        try:
            self.menu.exec(self.mapToGlobal(QPoint(0, self.height())))
        finally:
            menu, self.menu = self.menu, None
            menu.deleteLater()


class ComplexKeyItem(pg.GraphicsWidget, pg.GraphicsWidgetAnchor):
    """The key of the Phase or Colour view, in the image's top-right corner
    of the view box (it can be dragged elsewhere)."""

    WHEEL = 64  # pixels across
    MARGIN = 8
    CAPTION = 16

    def __init__(self, histogram: pg.HistogramLUTItem) -> None:
        pg.GraphicsWidget.__init__(self)
        pg.GraphicsWidgetAnchor.__init__(self)
        self.histogram = histogram
        self.mode: str | None = None  # "phase" or "colour"
        self.degrees = False
        self._wheel: QImage | None = None
        self._wheel_key = None
        width = self.WHEEL + 2 * self.MARGIN + 2 * 22
        height = self.WHEEL + 2 * self.MARGIN + self.CAPTION
        self.setFixedWidth(width)
        self.setFixedHeight(height)
        self.setZValue(10_000)
        self.hide()

    def place(self, parent) -> None:
        """Put the key in ``parent``'s (the view box's) top-right corner."""
        self.setParentItem(parent)
        self.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-10, 10))

    def set_mode(self, mode: str | None, *, degrees: bool = False) -> None:
        self.mode = mode if mode in ("phase", "colour") else None
        self.degrees = bool(degrees)
        self._wheel_key = None
        self.setVisible(self.mode is not None)
        self.update()

    def refresh(self, *_args) -> None:
        """The image's colours or levels changed (the Phase view's key
        follows them)."""
        if self.mode == "phase":
            self._wheel_key = None
            self.update()

    def caption(self) -> str:
        if self.mode == "colour":
            return "hue φ · bright |z|"
        return "phase (°)" if self.degrees else "phase (rad)"

    def half_turn_text(self) -> str:
        """What stands at the left of the wheel."""
        return "±180" if self.degrees else "±π"

    def _wheel_image(self) -> QImage:
        size = self.WHEEL * 2  # drawn at twice the size: sharp when copied
        if self.mode == "colour":
            key = ("colour", size)
            if self._wheel_key != key:
                rgba = np.ascontiguousarray(complex_data.wheel_rgba(size))
                self._wheel = QImage(
                    rgba.data, size, size, 4 * size, QImage.Format.Format_RGBA8888
                ).copy()
                self._wheel_key = key
            return self._wheel
        key = ("phase", size, self.degrees)
        if self._wheel_key != key or self._wheel is None:
            y, x = np.mgrid[0:size, 0:size] + 0.5
            dx = x - size / 2.0
            dy = size / 2.0 - y
            direction = np.arctan2(dy, dx)  # anticlockwise from the right
            values = np.degrees(direction) if self.degrees else direction
            rgb = lut_colors(self.histogram, values)
            alpha = np.clip(size / 2.0 - np.hypot(dx, dy), 0.0, 1.0)
            rgba = np.ascontiguousarray(
                np.dstack([rgb, np.rint(alpha * 255).astype(np.uint8)]),
                dtype=np.uint8,
            )
            self._wheel = QImage(
                rgba.data, size, size, 4 * size, QImage.Format.Format_RGBA8888
            ).copy()
            self._wheel_key = key
        return self._wheel

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(0, 0, self.width(), self.height())

    def paint(self, painter: QPainter, *_args) -> None:
        if self.mode is None:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 215))
        painter.drawRoundedRect(self.boundingRect(), 6, 6)
        left = (self.width() - self.WHEEL) / 2.0
        wheel = QRectF(left, self.MARGIN, self.WHEEL, self.WHEEL)
        painter.drawImage(wheel, self._wheel_image())
        painter.setPen(QPen(QColor(90, 90, 90), 0.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(wheel)
        font = QFont(painter.font())
        font.setPointSizeF(8.5)
        painter.setFont(font)
        painter.setPen(QColor(35, 35, 35))
        middle = wheel.center().y()
        painter.drawText(
            QRectF(wheel.right() + 3, middle - 8, 20, 16),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            "0",
        )
        painter.drawText(
            QRectF(wheel.left() - 23, middle - 8, 20, 16),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            self.half_turn_text(),
        )
        painter.drawText(
            QRectF(0, wheel.bottom() + 1, self.width(), self.CAPTION),
            int(Qt.AlignmentFlag.AlignCenter),
            self.caption(),
        )

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self.autoAnchor(self.pos() + event.pos() - event.lastPos())

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if not event.isExit():
            event.acceptDrags(Qt.MouseButton.LeftButton)

