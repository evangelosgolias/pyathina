"""The curves of a profile graph as the Curves window sets them: lines,
markers, sticks to zero or bars, filled to zero, moved and multiplied
(:class:`pyathina.profile_style.ProfileCurveStyle` is the record).

The data of a curve stay as they are: ``getOriginalDataset()`` and
:func:`pyathina.plot_options.curve_drawn` give them, and all that reads a number
asks there. :func:`pyathina.plot_options.curve_on_axes` and ``getData()`` say
where the curve is drawn.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.LegendItem import ItemSample
from pyqtgraph.graphicsItems.ScatterPlotItem import drawSymbol
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPaintEngine, QPen

from pyathina.error_bars import ErrorBars, ErrorEnds, error_ends
from pyathina.formatting import compact_number
from pyathina.plot_options import curve_drawn, curve_modes
from pyathina.profile_style import AS_IT_IS, CurvePlace, ProfileCurveStyle
from pyathina.theme import display_color

# A log axis has no zero: what goes to zero goes this many decades below all
# values, out of every view.
_BELOW = 40.0
_REACH = 4.0  # screen pixels: a click this near a curve is on it


def zero_in_view(y, zero: float, log: bool) -> float:
    """Where the view has the zero of a curve, which is at ``zero`` of the
    axis; ``y``: its values in the view."""
    if not log:
        return zero
    if zero > 0.0:
        return float(np.log10(zero))
    seen = np.asarray(y)[np.isfinite(y)]
    return (float(seen.min()) if seen.size else 0.0) - _BELOW


def place_text(place: CurvePlace, scales: tuple[float, float], x_turned: bool, y_turned: bool) -> str:
    """In words how a curve is moved and multiplied: "×10, moved up by 0.2".
    ``scales``: what its axes multiply x and y by."""
    told = [
        f"{'' if axis == 'y' else 'along x '}×{compact_number(number, 4)}"
        for axis, number in (("y", place.y_multiplier), ("x", place.x_multiplier)) if number != 1.0
    ]
    moves = []
    for offset, scale, turned, ways in (
        (place.y_offset, scales[1], y_turned, ("up", "down")), (place.x_offset, scales[0], x_turned, ("right", "left")),
    ):
        if offset:
            moves.append(f"{ways[(offset * scale > 0.0) == turned]} by {compact_number(abs(offset * scale), 4)}")
    return ", ".join(told + ([f"moved {' and '.join(moves)}"] if moves else []))


def bar_ends(x) -> tuple[np.ndarray, np.ndarray]:
    """Each bar goes from the x of its point to that of the next, as in Igor;
    the last one, which has no next, is as wide as the one before it."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return x, x
    return x, np.append(x[1:], 2.0 * x[-1] - x[-2])


def boxes_path(left, right, low, high) -> QPainterPath:
    """Rectangles as one path, without those that have a side at NaN."""
    sides = np.column_stack((left, right, low, high))
    left, right, low, high = sides[np.isfinite(sides).all(axis=1)].T
    # All the same way round, or one that lies on another would leave a hole.
    left, right = np.minimum(left, right), np.maximum(left, right)
    low, high = np.minimum(low, high), np.maximum(low, high)
    joined = np.tile([True, True, True, True, False], left.size)
    path = pg.arrayToQPath(
        np.column_stack((left, left, right, right, left)).ravel(),
        np.column_stack((low, high, high, low, low)).ravel(), connect=joined,
    )
    path.setFillRule(Qt.FillRule.WindingFill)
    return path


def lines_path(x0, y0, x1, y1) -> QPainterPath:
    """Single lines as one path, without those that have an end at NaN."""
    ends = np.column_stack((x0, y0, x1, y1))
    ends = ends[np.isfinite(ends).all(axis=1)]
    return pg.arrayToQPath(ends[:, [0, 2]].ravel(), ends[:, [1, 3]].ravel(), connect="pairs")


def paint_boxes(painter: QPainter, left, right, low, high, *, lines: bool) -> None:
    """Rectangles with the painter's pen or brush, or with ``lines`` what are
    no more than lines. Into a file as one path; but on the screen Qt makes one
    outline of all of a path, which took seconds for some thousand of them, so
    there they are drawn one by one."""
    device, view = painter.paintEngine(), painter.transform()
    if device is None or device.type() != QPaintEngine.Type.Raster or view.isRotating():
        painter.drawPath(lines_path(left, low, right, high) if lines else boxes_path(left, right, low, high))
        return
    pen, brush = QPen(painter.pen()), QBrush(painter.brush())
    if not pen.isCosmetic():
        pen.setWidthF(pen.widthF() * abs(view.m22()))
        pen.setCosmetic(True)
    room, margin = QRectF(painter.viewport()), pen.widthF() + 10.0
    if painter.hasClipping():
        room &= view.mapRect(painter.clipBoundingRect())
    room = QRectF(room.toAlignedRect())
    with np.errstate(invalid="ignore", over="ignore"):
        across = np.column_stack((left, right)) * view.m11() + view.dx()
        up = np.column_stack((low, high)) * view.m22() + view.dy()
        seen = (
            (across.max(axis=1) >= room.left() - margin) & (across.min(axis=1) <= room.right() + margin)
            & (up.max(axis=1) >= room.top() - margin) & (up.min(axis=1) <= room.bottom() + margin)
        )
    across = np.clip(across[seen], room.left() - margin, room.right() + margin)
    up = np.clip(up[seen], room.top() - margin, room.bottom() + margin)
    ends = np.column_stack((across[:, 0], up[:, 0], across[:, 1], up[:, 1])).tolist()
    if not ends or room.isEmpty():
        return
    # Without an edge the corners are on whole pixels, or a light seam would
    # be between two that touch.
    smooth = bool(painter.renderHints() & painter.RenderHint.Antialiasing) and pen.style() != Qt.PenStyle.NoPen

    def draw(onto: QPainter) -> None:
        onto.setRenderHint(onto.RenderHint.Antialiasing, smooth)
        onto.setPen(pen)
        onto.setBrush(brush)
        if lines:
            onto.drawLines([QLineF(*one) for one in ends])
        else:
            onto.drawRects([QRectF(x0, y0, x1 - x0, y1 - y0).normalized() for x0, y0, x1, y1 in ends])

    color = pen.color() if pen.style() != Qt.PenStyle.NoPen else brush.color()
    opacity = color.alphaF()
    painter.save()
    painter.resetTransform()
    if opacity == 1.0:
        draw(painter)
    else:  # all of them as one, or they would be darker where two meet
        color.setAlphaF(1.0)
        pen.setColor(color)
        brush.setColor(color)
        ratio = painter.device().devicePixelRatioF()
        layer = QImage((room.size() * ratio).toSize(), QImage.Format.Format_ARGB32_Premultiplied)
        layer.setDevicePixelRatio(ratio)
        layer.fill(0)
        onto = QPainter(layer)
        onto.translate(-room.topLeft())
        draw(onto)
        onto.end()
        painter.setOpacity(painter.opacity() * opacity)
        painter.drawImage(room.topLeft(), layer)
    painter.restore()


def upright_pen(pen) -> QPen:
    """For a stick, which ends at its value and not half a width above it."""
    pen = QPen(pen)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    return pen


def error_color(style: ProfileCurveStyle) -> QColor:
    """Of the error bars of a curve, or of their shading."""
    color, opacity = style.error_bars.drawn_color(style.color, style.opacity)
    found = QColor(display_color(color))
    found.setAlphaF(opacity)
    return found


class _Shapes(pg.GraphicsObject):
    """What of a curve is no line through its points: sticks or bars."""

    def __init__(self, curve: ProfileCurve) -> None:
        super().__init__(curve)
        self.setFlag(self.GraphicsItemFlag.ItemStacksBehindParent, False)
        self.setZValue(-1.0)  # the symbols are over them
        self._curve = curve
        self._boxes = (np.zeros(0),) * 4  # from and to along x, the zero line and the value
        self._corners = np.zeros((0, 2)), np.zeros((0, 2))  # low and high ends along x and y

    def take(self, x, y, zero: float) -> None:
        """``x`` and ``y`` of the points and the zero line, as the view has
        them."""
        self.prepareGeometryChange()
        base = np.full(len(y), zero)
        left, right = bar_ends(x) if self._curve.mode == "bars" else (x, x)
        drawn = np.isfinite(left) & np.isfinite(right) & np.isfinite(y)
        self._boxes = tuple(np.asarray(ends, dtype=np.float64)[drawn] for ends in (left, right, base, y))
        low = y if self._curve.zero_is_endless() else base
        self._corners = np.column_stack((left, right))[drawn], np.column_stack((low, y))[drawn]
        self.update()

    def ends(self, ax: int, across=None) -> tuple[float, float] | tuple[None, None]:
        """From where to where they go along an axis: what autoscale shows.
        ``across``: only those within this range of the other axis."""
        ends, other = self._corners[ax], self._corners[1 - ax]
        if across is not None:
            ends = ends[(other.max(axis=1) >= across[0]) & (other.min(axis=1) <= across[1])] if len(ends) else ends
        return (float(ends.min()), float(ends.max())) if ends.size else (None, None)

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        across, up = self.pixelVectors()
        half = self._curve.opts["pen"].widthF() if isinstance(self._curve.opts["pen"], QPen) else 1.0
        wide, high = (half * (one.length() if one is not None else 0.0) for one in (across, up))
        left, right, base, y = self._boxes
        if not len(y):
            return QRectF()
        x0, x1 = min(left.min(), right.min()), max(left.max(), right.max())
        y0, y1 = min(base.min(), y.min()), max(base.max(), y.max())
        return QRectF(x0, y0, x1 - x0, y1 - y0).adjusted(-wide, -high, wide, high)

    def viewTransformChanged(self) -> None:  # noqa: N802 (pyqtgraph API)
        self.prepareGeometryChange()

    def paint(self, painter, *_args) -> None:
        curve = self._curve
        if curve.opts["antialias"] or pg.getConfigOption("antialias"):
            painter.setRenderHint(painter.RenderHint.Antialiasing)
        bars = curve.mode == "bars"
        if bars and curve.opts["fillLevel"] is not None:
            painter.setPen(QPen(Qt.PenStyle.NoPen))
            painter.setBrush(curve.opts["fillBrush"])
            paint_boxes(painter, *self._boxes, lines=False)
        painter.setPen(upright_pen(curve.opts["pen"]))
        painter.setBrush(pg.mkBrush(None))
        paint_boxes(painter, *self._boxes, lines=not bars)

    def is_at(self, place: QPointF) -> bool:
        """Whether a place of the scene is on them."""
        view, (left, right, base, y) = self.sceneTransform(), self._boxes
        across = np.sort(np.column_stack((left, right)) * view.m11() + view.dx() - place.x(), axis=1)
        up = np.sort(np.column_stack((base, y)) * view.m22() + view.dy() - place.y(), axis=1)
        return bool(np.any(((across + (-_REACH, _REACH)) * (1, -1) <= 0).all(axis=1) & ((up + (-_REACH, _REACH)) * (1, -1) <= 0).all(axis=1)))


def error_places(ends: ErrorEnds, mode: str, logs: tuple[bool, bool]) -> dict[str, tuple]:
    """Of the bars along "x" and "y", as the view has them: where they stand
    across, the points that they begin at, and their two ends (None: no bars on
    that side; on a log axis one that goes below zero ends far below all)."""
    def in_view(values, log: bool, endless: float | None = None):
        if not log:
            return np.asarray(values)
        with np.errstate(divide="ignore", invalid="ignore"):
            places = np.where(values > 0.0, np.log10(np.abs(values)), np.nan)
        return places if endless is None else np.where(np.asarray(values) <= 0.0, endless, places)

    x, y = (in_view(values, log) for values, log in zip((ends.x, ends.y), logs))
    found = {}
    for axis, pair, across, start, log in (("x", ends.along_x, y, x, logs[0]), ("y", ends.along_y, x, y, logs[1])):
        if pair is None:
            continue
        if axis == "y" and mode == "bars":  # in the middle of a bar
            left, right = bar_ends(across)
            across = 0.5 * (left + right)
        seen = start[np.isfinite(start)]
        endless = (float(seen.min()) if seen.size else 0.0) - _BELOW
        found[axis] = across, start, tuple(None if end is None else in_view(end, log, endless) for end in pair)
    return found


def shading_outlines(across, start, pair) -> list[np.ndarray]:
    """What lies between the two ends of the errors along y: an outline for each
    run of points without a gap."""
    low, high = (start if end is None else end for end in pair)
    there = np.isfinite(across) & np.isfinite(start) & np.isfinite(low) & np.isfinite(high)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], there, [False])).astype(np.int8)))
    return [
        np.column_stack((np.concatenate((across[a:b], across[a:b][::-1])), np.concatenate((low[a:b], high[a:b][::-1]))))
        for a, b in zip(edges[::2], edges[1::2])
    ]


class _ErrorBars(pg.GraphicsObject):
    """The error bars of a curve, or the shading in their place: under its
    line and its markers, over its bars."""

    def __init__(self, curve: ProfileCurve) -> None:
        super().__init__(curve)
        self.setFlag(self.GraphicsItemFlag.ItemStacksBehindParent, False)
        self.setZValue(-0.5)
        self._curve = curve
        self._clear()

    def _clear(self) -> None:
        self._shade, self._bars, self._caps = QPainterPath(), [], {}
        self._corners = {0: (np.zeros(0), np.zeros(0)), 1: (np.zeros(0), np.zeros(0))}

    def take(self, places: dict[str, tuple], bars: ErrorBars) -> None:
        """``places``: :func:`error_places`."""
        self.prepareGeometryChange()
        self._clear()
        for axis, (across, start, pair) in places.items():
            number, seen = int(axis == "y"), np.nanmin(start) - 0.5 * _BELOW if np.isfinite(start).any() else 0.0
            for end in pair:
                if end is None:
                    continue
                there = np.isfinite(across) & np.isfinite(start) & np.isfinite(end)
                drawn = there & (end > seen) if self._curve.opts["logMode"][number] else there
                ends, others = self._corners[number]
                self._corners[number] = np.append(ends, end[drawn]), np.append(others, across[drawn])
                if bars.shading and number:
                    continue
                from_, to, at = start[there], end[there], across[there]
                self._bars.append((at, at, from_, to) if number else (from_, to, at, at))
                self._caps.setdefault(axis, []).append((across[drawn], end[drawn]))
            if bars.shading and number:
                for outline in shading_outlines(across, start, pair):
                    self._shade.addPath(pg.arrayToQPath(*outline.T))
                    self._shade.closeSubpath()
        self.update()

    def ends(self, ax: int, across=None) -> tuple[float, float] | tuple[None, None]:
        """As :meth:`_Shapes.ends`."""
        ends, others = self._corners[ax]
        if across is not None:
            ends = ends[(others >= across[0]) & (others <= across[1])]
        return (float(ends.min()), float(ends.max())) if ends.size else (None, None)

    def reach(self) -> float:
        """Pixels beside the points that the caps take."""
        bars = self._curve.error_bars
        return 0.5 * max(bars.cap_width + bars.bar_thickness, bars.cap_thickness)

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        wide, high = (self.reach() * (one.length() if one is not None else 0.0) for one in self.pixelVectors())
        rect = self._shade.boundingRect()
        for x0, x1, y0, y1 in self._bars:
            if len(x0):
                left, low = min(x0.min(), x1.min()), min(y0.min(), y1.min())
                rect = rect.united(QRectF(left, low, max(x0.max(), x1.max()) - left, max(y0.max(), y1.max()) - low))
        return rect.adjusted(-wide, -high, wide, high)

    def viewTransformChanged(self) -> None:  # noqa: N802 (pyqtgraph API)
        self.prepareGeometryChange()

    def paint(self, painter, *_args) -> None:
        curve, bars = self._curve, self._curve.error_bars
        if curve.opts["antialias"] or pg.getConfigOption("antialias"):
            painter.setRenderHint(painter.RenderHint.Antialiasing)
        color = error_color(curve.style)
        painter.fillPath(self._shade, pg.mkBrush(color))
        painter.setBrush(pg.mkBrush(None))
        if bars.bar_thickness:
            painter.setPen(upright_pen(pg.mkPen(color, width=bars.bar_thickness)))
            for ends in self._bars:
                paint_boxes(painter, *ends, lines=True)
        wide, high = (0.5 * bars.cap_width * (one.length() if one is not None else 0.0) for one in self.pixelVectors())
        for axis, caps in self._caps.items() if bars.cap_thickness and bars.cap_width else ():
            painter.setPen(upright_pen(pg.mkPen(color, width=bars.cap_thickness)))
            for across, end in caps:
                lines = (across - wide, across + wide, end, end) if axis == "y" else (end, end, across - high, across + high)
                paint_boxes(painter, *lines, lines=True)


def sample_shapes(mode: str, width: float, height: float) -> tuple[QPainterPath, QPainterPath]:
    """Of a curve in a legend, in ``width`` × ``height``: what its fill covers
    and what its pen draws."""
    fill, lines = QPainterPath(), QPainterPath()
    if mode == "bars":
        for left, top in ((0.1, 0.45), (0.5, 0.2)):
            lines.addRect(QRectF(left * width, top * height, 0.4 * width, (0.85 - top) * height))
        return lines, lines
    fill.addRect(QRectF(0.0, 0.5 * height, width, 0.35 * height))
    if mode == "sticks":
        for across, top in ((0.15, 0.5), (0.5, 0.15), (0.85, 0.3)):
            lines.moveTo(across * width, 0.85 * height)
            lines.lineTo(across * width, top * height)
    elif mode != "markers":
        lines.moveTo(0.0, 0.5 * height)
        lines.lineTo(width, 0.5 * height)
    return fill, lines


class CurveSample(ItemSample):
    """The curve beside its name in the legend, drawn as in the graph.
    (pyqtgraph's had a triangle with the thick line of the curve for a fill,
    and a line for markers and bars.)"""

    def paint(self, painter, *_args) -> None:
        curve = self.item
        if not isinstance(curve, ProfileCurve) or not curve.isVisible():
            super().paint(painter, *_args)
            return
        painter.setRenderHint(painter.RenderHint.Antialiasing, bool(curve.opts["antialias"]))
        fill, lines = sample_shapes(curve.mode, 20.0, 22.0)
        if curve.opts["fillLevel"] is not None and curve.mode != "sticks":
            painter.fillPath(fill, pg.mkBrush(curve.opts["fillBrush"]))
        painter.strokePath(lines, upright_pen(curve.opts["pen"]) if curve.mode in ("sticks", "bars") else pg.mkPen(curve.opts["pen"]))
        if curve.opts["symbol"] is not None and curve.mode in ("markers", "both"):
            points = curve.scatter.opts
            painter.translate(10, 10)
            drawSymbol(painter, curve.opts["symbol"], points["size"], pg.mkPen(points["pen"]), pg.mkBrush(points["brush"]))


class ProfileCurve(pg.PlotDataItem):
    """A curve of a profile graph (see the module)."""

    # (pyqtgraph draws a curve while it makes it, so these are there before.)
    mode = "lines"
    place = AS_IT_IS
    style = ProfileCurveStyle()
    _shapes: _Shapes | None = None
    _errors: _ErrorBars | None = None
    _errors_given: dict[str, tuple] = {}  # noqa: RUF012 (never changed in place)

    def set_drawing(self, style: ProfileCurveStyle) -> None:
        """The mode and the place; the caller sets pens, symbols and fill,
        which draws the curve again."""
        self.mode, self.style = style.mode, style
        if style.place != self.place:
            self.place = style.place
            self._datasetMapped = self._datasetDisplay = None
            self.updateItems(styleUpdate=False)
            self.informViewBoundsChanged()

    @property
    def error_bars(self) -> ErrorBars:
        return self.style.error_bars

    def set_errors_given(self, given: dict[str, tuple]) -> None:
        """The values of the datasets with its errors, by the axis, those of the
        minus and of the plus errors."""
        before, self._errors_given = self._errors_given, given
        if before or given:
            self._draw_errors()
        self.informViewBoundsChanged()

    def error_ends(self) -> ErrorEnds | None:
        """Where its error bars end, in numbers of its axes; None: there are
        none, as of a slope or a Fourier transform."""
        if not self.error_bars.along() or self._dataset is None or len(self._dataset.x) != len(self._dataset.y):
            return None
        modes = curve_modes(self)
        if modes["fftMode"] or modes["derivativeMode"] or modes["phasemapMode"]:
            return None
        return error_ends(
            self.error_bars, self._dataset.x, self._dataset.y, curve_drawn(self)[1], self.place, self._errors_given
        )

    def _draw_errors(self) -> None:
        ends = self.error_ends()
        if ends is not None and self._errors is None:
            self._errors = _ErrorBars(self)
        if self._errors is not None:
            places = {} if ends is None else error_places(ends, self.mode, self.opts["logMode"])
            self._errors.take(places, self.error_bars)
            self._errors.setVisible(bool(places))

    def zero(self) -> float:
        """Where the view has the zero of the data."""
        y = None if self._datasetMapped is None else self._datasetMapped.y
        return zero_in_view(np.zeros(0) if y is None else y, self.place.y_offset, self.opts["logMode"][1])

    def zero_is_endless(self) -> bool:
        """Whether its axis has no zero, so that autoscale goes to the values."""
        return bool(self.opts["logMode"][1]) and self.place.y_offset <= 0.0

    def updateItems(self, styleUpdate: bool = True) -> None:  # noqa: N802, N803 (pyqtgraph API)
        kept = {name: self.opts[name] for name in ("pen", "fillLevel")}
        shapes = self.mode in ("sticks", "bars")
        if self.mode not in ("lines", "both"):
            self.opts["pen"] = None
        if shapes:
            self.opts["fillLevel"] = None
        elif kept["fillLevel"] is not None:
            self._getDisplayDataset()  # (the zero of a log axis is below the values)
            self.opts["fillLevel"] = self.zero()
        try:
            super().updateItems(styleUpdate)
        finally:
            self.opts.update(kept)
        if shapes and self._shapes is None:
            self._shapes = _Shapes(self)
        if self._shapes is not None:
            shown = shapes and self._dataset is not None
            self._shapes.setVisible(shown)
            if shown:
                self._shapes.take(self._datasetMapped.x, self._datasetMapped.y, self.zero())
        if self._errors is not None or self.error_bars.along():
            self._draw_errors()

    def dataBounds(self, ax: int, frac: float = 1.0, orthoRange=None):  # noqa: N802, N803 (pyqtgraph API)
        """With the sticks, bars and error bars, and without the lower end of a fill on a
        log axis, which is below all views."""
        line, level = self.curve, self.curve.opts["fillLevel"]
        endless = level is not None and self.zero_is_endless()
        if endless:
            line.opts["fillLevel"] = None
            line.invalidateBounds()
        try:
            found = [*super().dataBounds(ax, frac, orthoRange)]
        finally:
            if endless:
                line.opts["fillLevel"] = level
                line.invalidateBounds()
        for beside in self._beside():
            found += beside.ends(ax, orthoRange)
        found = [end for end in found if end is not None]
        return (min(found), max(found)) if found else (None, None)

    def _beside(self) -> list:
        """What is drawn of it beside its line and its markers."""
        return [one for one in (self._shapes, self._errors) if one is not None and one.isVisible()]

    def errors_reach(self, ax: int) -> list[float]:
        """From where to where its error bars go along an axis of the view."""
        return [end for end in self._errors.ends(ax) if end is not None] if self._errors in self._beside() else []

    def shapes_ends(self, ax: int) -> list[float]:
        """Where sticks, bars and error bars end along an axis of the view: a
        bar goes on behind its point."""
        return [end for beside in self._beside() for end in beside.ends(ax) if end is not None]

    def pixelPadding(self) -> int:  # noqa: N802 (pyqtgraph API)
        pen, beside = self.opts["pen"], self._beside()
        return max(
            super().pixelPadding(), pen.widthF() * 0.7072 if self._shapes in beside and isinstance(pen, QPen) else 0,
            self._errors.reach() if self._errors in beside else 0,
        )

    def is_at(self, place: QPointF) -> bool:
        """Whether a place of the scene is on the curve as it is drawn."""
        line, points, shapes = self.curve, self.scatter, self._shapes
        return self.isVisible() and (
            line.isVisible() and line.mouseShape().contains(line.mapFromScene(place))
            or points.isVisible() and len(points.pointsAt(points.mapFromScene(place))) > 0
            or shapes is not None and shapes.isVisible() and shapes.is_at(place)
        )
