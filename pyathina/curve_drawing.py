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
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPainterPath, QPainterPathStroker, QPen

from pyathina.formatting import compact_number
from pyathina.profile_style import AS_IT_IS, CurvePlace, ProfileCurveStyle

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


def upright_pen(pen) -> QPen:
    """For a stick, which ends at its value and not half a width above it."""
    pen = QPen(pen)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    return pen


class _Shapes(pg.GraphicsObject):
    """What of a curve is no line through its points: sticks or bars."""

    def __init__(self, curve: ProfileCurve) -> None:
        super().__init__(curve)
        self.setFlag(self.GraphicsItemFlag.ItemStacksBehindParent, False)
        self.setZValue(-1.0)  # the symbols are over them
        self._curve = curve
        self._path = QPainterPath()
        self._corners = np.zeros((0, 2)), np.zeros((0, 2))  # low and high ends along x and y

    def take(self, x, y, zero: float) -> None:
        """``x`` and ``y`` of the points and the zero line, as the view has
        them."""
        self.prepareGeometryChange()
        base = np.full(len(y), zero)
        if self._curve.mode == "bars":
            left, right = bar_ends(x)
            self._path = boxes_path(left, right, base, y)
        else:
            left = right = x
            self._path = lines_path(x, base, x, y)
        drawn = np.isfinite(left) & np.isfinite(right) & np.isfinite(y)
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
        return self._path.boundingRect().adjusted(-wide, -high, wide, high)

    def viewTransformChanged(self) -> None:  # noqa: N802 (pyqtgraph API)
        self.prepareGeometryChange()

    def paint(self, painter, *_args) -> None:
        curve = self._curve
        if curve.opts["antialias"] or pg.getConfigOption("antialias"):
            painter.setRenderHint(painter.RenderHint.Antialiasing)
        painter.setPen(upright_pen(curve.opts["pen"]))
        filled = curve.mode == "bars" and curve.opts["fillLevel"] is not None
        painter.setBrush(curve.opts["fillBrush"] if filled else pg.mkBrush(None))
        painter.drawPath(self._path)

    def is_at(self, place: QPointF) -> bool:
        """Whether a place of the scene is on them."""
        if self._curve.mode == "bars" and self._path.contains(self.mapFromScene(place)):
            return True
        stroker = QPainterPathStroker()
        stroker.setWidth(2.0 * _REACH)
        return stroker.createStroke(self.mapToScene(self._path)).contains(place)


class ProfileCurve(pg.PlotDataItem):
    """A curve of a profile graph (see the module)."""

    # (pyqtgraph draws a curve while it makes it, so these are there before.)
    mode = "lines"
    place = AS_IT_IS
    _shapes: _Shapes | None = None

    def set_drawing(self, style: ProfileCurveStyle) -> None:
        """The mode and the place; the caller sets pens, symbols and fill,
        which draws the curve again."""
        self.mode = style.mode
        if style.place != self.place:
            self.place = style.place
            self._datasetMapped = self._datasetDisplay = None
            self.updateItems(styleUpdate=False)
            self.informViewBoundsChanged()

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

    def dataBounds(self, ax: int, frac: float = 1.0, orthoRange=None):  # noqa: N802, N803 (pyqtgraph API)
        """With the sticks and bars, and without the lower end of a fill on a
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
        if self._shapes is not None and self._shapes.isVisible():
            found += self._shapes.ends(ax, orthoRange)
        found = [end for end in found if end is not None]
        return (min(found), max(found)) if found else (None, None)

    def shapes_ends(self, ax: int) -> list[float]:
        """Where sticks and bars end along an axis of the view: a bar goes on
        behind its point."""
        shapes = self._shapes is not None and self._shapes.isVisible()
        return [end for end in self._shapes.ends(ax) if end is not None] if shapes else []

    def pixelPadding(self) -> int:  # noqa: N802 (pyqtgraph API)
        pen = self.opts["pen"]
        shapes = self._shapes is not None and self._shapes.isVisible() and isinstance(pen, QPen)
        return max(super().pixelPadding(), pen.widthF() * 0.7072 if shapes else 0)

    def is_at(self, place: QPointF) -> bool:
        """Whether a place of the scene is on the curve as it is drawn."""
        line, points, shapes = self.curve, self.scatter, self._shapes
        return self.isVisible() and (
            line.isVisible() and line.mouseShape().contains(line.mapFromScene(place))
            or points.isVisible() and len(points.pointsAt(points.mapFromScene(place))) > 0
            or shapes is not None and shapes.isVisible() and shapes.is_at(place)
        )
