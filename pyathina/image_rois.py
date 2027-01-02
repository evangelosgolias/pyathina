"""The lines and areas drawn on an image, which the mouse moves no farther
than the image goes: the ends of a line, the points of a path and the middle
of an area stop at the centres of the outer pixels, the corners of a polygon
at the image's edges. Farther out a profile had points without a value.

(The ends stop at the centres, not at the edges: beyond a centre there is
only the pixel's own value again, and a line from edge to edge has its points
halfway between the pixels where one from centre to centre has the pixels.)

What the program sets is not limited here; models.line_in_image is for a line
that comes from elsewhere.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from pyqtgraph import Point

from pyathina.models import place_on_image


class _OnImage:
    """An ROI that stays on its image; ``axes`` gives the x and the y values
    of the image's pixels."""

    isMoving = False  # pyqtgraph sets it after the first changes
    _handle_room = 0.0  # how far beyond the outer centres its points may go, in pixels

    def __init__(self, *args, axes, **kwargs) -> None:
        self._axes = axes
        super().__init__(*args, **kwargs)

    def _kept(self) -> list:
        """The places that stay on the image, as the axes count them."""
        return [self.mapToParent(self.boundingRect().center())]

    def _way_back(self) -> tuple[float, float]:
        """How far to move it until they are on the image."""
        places = np.array([(place.x(), place.y()) for place in self._kept()])
        moves = np.array([place_on_image(*self._axes(), *place) for place in places]) - places
        return tuple(float(moves[np.argmax(np.abs(moves[:, axis])), axis]) for axis in (0, 1))

    def translate(self, *args, update=True, finish=True, **kwargs) -> None:
        super().translate(*args, update=False, **kwargs)
        if update:
            if self.isMoving:
                super().translate(self._way_back(), snap=False, update=False)
            self.stateChanged(finish=finish)

    def stateChanged(self, finish=True) -> None:
        # Turned (Option-drag) or stretched (Shift-drag) too far: it stays as it was.
        if self.lastState is not None and self.isMoving and self.mouseDragHandler.dragMode != "translate":
            if max(map(abs, self._way_back())) > 0.0:
                pg.ROI.setState(self, self.lastState, update=False)
        super().stateChanged(finish=finish)

    def checkPointMove(self, handle, pos, modifiers) -> bool:
        """A handle is dragged to ``pos``, in the scene: to there, or to where
        it has to stop."""
        info = self.handles[self.indexOfHandle(handle)]
        place = self.mapSceneToParent(Point(pos))
        if info["type"] == "s":  # an area: its middle is between this corner and the one opposite
            fixed = self.mapToParent(info["center"] * self.state["size"])
            in_shape = bool(modifiers & Qt.KeyboardModifier.AltModifier)  # pyqtgraph keeps width to height
            if in_shape:
                corner = self.mapToParent(info["pos"] * self.state["size"])
                place = fixed + Point(place - fixed).proj(Point(corner - fixed))
            middle = 0.5 * (place + fixed)
            stop = Point(*place_on_image(*self._axes(), middle.x(), middle.y()))
            if stop == middle or in_shape:
                return stop == middle
            stop = 2.0 * stop - fixed
        else:
            stop = Point(*place_on_image(*self._axes(), place.x(), place.y(), self._handle_room))
            if stop == place:
                return True
        stop = self.mapToScene(self.mapFromParent(stop))
        for roi in handle.rois:
            roi.movePoint(handle, stop, finish=False, coords="scene")
        return False


class RectangleOnImage(_OnImage, pg.ROI):
    pass


class AreaOnImage(_OnImage, pg.RectROI):
    pass


class EllipseOnImage(_OnImage, pg.EllipseROI):
    pass


class PolygonOnImage(_OnImage, pg.PolyLineROI):
    _handle_room = 0.5  # where drawing puts them: its outer pixels have their centres inside


class PathOnImage(_OnImage, pg.PolyLineROI):
    def _kept(self) -> list:
        return [self.mapToParent(handle.pos()) for handle in self.getHandles()]


class LineOnImage(_OnImage, pg.LineSegmentROI):
    _kept = PathOnImage._kept
    # Its ends as they were typed, until it moves again: read from the screen
    # they differ in the last digits, by a millionth of a pixel on an axis
    # from 700 to 700.004.
    typed_ends: tuple | None = None

    def stateChanged(self, finish=True) -> None:
        self.typed_ends = None
        super().stateChanged(finish=finish)
