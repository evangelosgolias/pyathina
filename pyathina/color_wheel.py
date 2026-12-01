"""A color wheel drawn over an image: a cyclic colormap folded around a
circle, as a key for maps of angles (domain or axis directions).

Each direction on the wheel has the color of the value equal to that
direction: angles are counted anticlockwise from the right, in degrees, and
the span from the first to the last value is one period. For -90…90 the
period is 180°, so every color appears twice, on opposite sides, as an
axis (θ and θ + 180°) should; for 0…360 it appears once.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen

WHEEL_RADIUS = 40.0  # screen pixels
WHEEL_MARGIN = 14.0  # from the visible image's top-right corner
_RENDER_SCALE = 4  # sharp when copied at a larger size


def wheel_values(
    directions: np.ndarray, first: float, last: float
) -> np.ndarray:
    """The value shown at each direction (degrees, anticlockwise from the
    right): the direction itself, folded into ``first``…``last``."""
    first, last = float(first), float(last)
    period = last - first
    return first + np.mod(np.asarray(directions, dtype=np.float64) - first, period)


def check_wheel_range(first: float, last: float) -> None:
    """Raise ValueError unless ``first``…``last`` can be a wheel's period."""
    first, last = float(first), float(last)
    if not (np.isfinite(first) and np.isfinite(last)):
        raise ValueError("The first and last values must be numbers.")
    if not 0.0 < last - first <= 360.0:
        raise ValueError(
            "The last value must be above the first by at most 360 "
            "(one turn of the wheel)."
        )


class ColorWheelItem(pg.GraphicsObject):
    """The wheel, in screen pixels at the top-right of the visible part
    of the image (``image_rect``, data coordinates, or the whole ViewBox).

    A child of the ViewBox itself (not of its data group), so it stays round
    and the same size whatever the zoom or pixel aspect, and the image
    export includes it. Colors come from ``color_source``, a
    HistogramLUTItem: the image's own lookup table and levels.
    """

    def __init__(
        self, view_box: pg.ViewBox, color_source, image_rect=None
    ) -> None:
        super().__init__(view_box)
        self._view_box = view_box
        self._color_source = color_source
        self._image_rect = image_rect
        self.first = -90.0
        self.last = 90.0
        self._image: QImage | None = None
        self.setZValue(1_000_000)  # above the image and the drawn marks
        self.setFlag(self.GraphicsItemFlag.ItemIgnoresParentOpacity)
        view_box.sigResized.connect(self.place)
        view_box.sigRangeChanged.connect(self.place)
        color_source.sigLevelsChanged.connect(self.refresh)
        color_source.sigLookupTableChanged.connect(self.refresh)
        self.hide()

    def disconnect_sources(self) -> None:
        for signal, slot in (
            (self._view_box.sigResized, self.place),
            (self._view_box.sigRangeChanged, self.place),
            (self._color_source.sigLevelsChanged, self.refresh),
            (self._color_source.sigLookupTableChanged, self.refresh),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def set_range(self, first: float, last: float) -> None:
        check_wheel_range(first, last)
        self.first = float(first)
        self.last = float(last)
        self.refresh()

    def refresh(self, *_args) -> None:
        self._image = None
        self.place()
        self.update()

    def _area(self) -> QRectF:
        """Where the wheel goes, in ViewBox coordinates."""
        area = self._view_box.boundingRect()
        if self._image_rect is None:
            return area
        image = self._image_rect()
        if image is None:
            return area
        corners = [
            self._view_box.mapFromView(point)
            for point in (image.topLeft(), image.bottomRight())
        ]
        if any(corner is None for corner in corners):
            return area
        shown = QRectF(corners[0], corners[1]).normalized()
        shown = shown.intersected(area)
        size = 2.0 * (WHEEL_RADIUS + WHEEL_MARGIN)
        # A sliver of image left in view: use the whole area instead.
        if shown.width() < size or shown.height() < size:
            return area
        return shown

    def place(self, *_args) -> None:
        if not self.isVisible() and _args:
            return  # placed again when shown
        rect = self._area()
        size = 2.0 * WHEEL_RADIUS
        self.setPos(
            rect.right() - WHEEL_MARGIN - size,
            rect.top() + WHEEL_MARGIN,
        )

    def boundingRect(self) -> QRectF:
        size = 2.0 * WHEEL_RADIUS
        return QRectF(-1.0, -1.0, size + 2.0, size + 2.0)

    def colors(self, values: np.ndarray) -> np.ndarray:
        """RGB (uint8) of ``values`` as the image shows them."""
        lut = self._color_source.getLookupTable(n=512, alpha=False)
        lut = np.asarray(lut, dtype=np.uint8)[:, :3]
        low, high = (float(v) for v in self._color_source.getLevels())
        span = high - low if high != low else 1.0
        fraction = np.clip((values - low) / span, 0.0, 1.0)
        index = np.minimum((fraction * len(lut)).astype(int), len(lut) - 1)
        return lut[index]

    def _render(self) -> QImage:
        n = int(2 * WHEEL_RADIUS * _RENDER_SCALE)
        y, x = np.mgrid[0:n, 0:n] + 0.5
        dx = x - n / 2.0
        dy = n / 2.0 - y
        directions = np.degrees(np.arctan2(dy, dx))
        rgb = self.colors(wheel_values(directions, self.first, self.last))
        radius = np.hypot(dx, dy) / _RENDER_SCALE
        # Anti-aliased rim: alpha falls off over the last pixel.
        alpha = np.clip((WHEEL_RADIUS - radius) * _RENDER_SCALE, 0.0, 1.0)
        rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        image = QImage(
            rgba.data, n, n, 4 * n, QImage.Format.Format_RGBA8888
        ).copy()
        return image

    def paint(self, painter: QPainter, *_args) -> None:
        if self._image is None:
            self._image = self._render()
        size = 2.0 * WHEEL_RADIUS
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(QRectF(0.0, 0.0, size, size), self._image)
        pen = QPen(QColor("black"), 1.5)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(
            QPointF(WHEEL_RADIUS, WHEEL_RADIUS), WHEEL_RADIUS, WHEEL_RADIUS
        )
