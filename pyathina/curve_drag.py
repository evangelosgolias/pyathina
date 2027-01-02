"""Hold the mouse on a curve of a graph for a moment and move the curve, as in
Igor: its offset follows the mouse. With Shift it goes straight, with Option
(Alt) its multiplier changes, Esc puts it back. The data stay as they are."""

from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import QEvent, QObject, QPointF, Qt, QTimer

from pyathina.cursors import safe_cursor
from pyathina.formatting import compact_number
from pyathina.plot_options import curve_drawn
from pyathina.profile_style import CurvePlace
from pyathina.ui_features import ToastLabel

HOLD_MS = 600
_STILL = 5.0  # pixels: a hand that holds the mouse still
_LEFT = Qt.MouseButton.LeftButton


def moved(place: CurvePlace, across: float, up: float, logs: tuple[bool, bool]) -> CurvePlace:
    """``place`` after a move by so much of the view. On a log axis that is a
    factor, for all of the curve: it keeps its shape."""
    changed = {}
    for axis, by, log in (("x", across, logs[0]), ("y", up, logs[1])):
        offset, multiplier = f"{axis}_offset", f"{axis}_multiplier"
        if log:
            changed |= {name: getattr(place, name) * 10.0**by for name in (offset, multiplier)}
        else:
            changed[offset] = getattr(place, offset) + by
    return replace(place, **changed)


def stretched(place: CurvePlace, factor: float, about: float) -> CurvePlace:
    """``place`` with ``factor`` times the multiplier of y; the value ``about``
    of the data stays where it is."""
    multiplier = place.y_multiplier * factor
    return replace(place, y_multiplier=multiplier, y_offset=place.y_offset + (place.y_multiplier - multiplier) * about)


class CurveDrag(QObject):
    """For ``window``, a graph with
    :class:`pyathina.profile_graph.ProfileGraphMixin`."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self._port = window.plot_widget.viewport()
        self._port.installEventFilter(self)
        self._hold = QTimer(self)
        self._hold.setSingleShot(True)
        self._hold.setInterval(HOLD_MS)
        self._hold.timeout.connect(self._take)
        self._pressed = QPointF()  # where in the viewport
        self._target = ""  # the curve that moves
        self._began = CurvePlace()
        self._followed: list = []  # whether the view follows new values by itself
        self.readout: ToastLabel | None = None  # while a curve moves

    def _views(self) -> list:
        return [self._window.plot_widget.getViewBox(), self._window.right_axis.view]

    def is_moving(self) -> bool:
        return bool(self._target)

    def eventFilter(self, _port, event) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
        if self.is_moving():
            return self._while_moving(kind, event)
        if kind == QEvent.Type.MouseButtonPress and event.button() == _LEFT:
            self._pressed = event.position()
            self._hold.start()
        elif self._hold.isActive():
            if kind == QEvent.Type.MouseMove and (event.position() - self._pressed).manhattanLength() <= _STILL:
                return True  # (or the marquee would begin with the first pixel after half a second)
            if kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease, QEvent.Type.Hide):
                self._hold.stop()
        return False

    def _while_moving(self, kind, event) -> bool:
        if kind == QEvent.Type.MouseMove and event.buttons() & _LEFT:
            self._follow(event.position(), event.modifiers())
            return True
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and event.key() == Qt.Key.Key_Escape:
            event.accept()
            if kind == QEvent.Type.KeyPress:
                self._window.place_curve(self._target, self._began)
                self._end()
            return True
        if kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease, QEvent.Type.Hide):
            self._window.curve_was_placed(self._target, self._began)
            self._end()
        return False

    def _take(self) -> None:
        """The mouse was held: the curve under it goes along from here."""
        window, scene = self._window, self._window.plot_widget.scene()
        place = window.plot_widget.mapToScene(self._pressed.toPoint())
        legend, hover = window.graph_look.legend, scene.lastHoverEvent
        taken = (
            scene.mouseGrabberItem() is not None or hover is not None and hover.dragItems().get(_LEFT) is not None
            or not scene.clickEvents or window.clicks_are_taken()
            or legend is not None and legend.isVisible() and legend.sceneBoundingRect().contains(place)
            or not window.plot_widget.getViewBox().sceneBoundingRect().contains(place)
        )
        target = "" if taken else window.curve_at(place)
        if not target:
            return
        scene.clickEvents.clear()  # no click and no marquee of this press any more
        scene.dragButtons.clear()  # (nor of one in a window that was closed meanwhile)
        self._target, self._began = target, window.place_of_curve(target)
        # (Or the axes would run with the curve.)
        self._followed = [(view, list(view.state["autoRange"])) for view in self._views()]
        for view in self._views():
            view.enableAutoRange(x=False, y=False)
        self.readout = ToastLabel(self._port)
        self.readout.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._port.setCursor(safe_cursor(Qt.CursorShape.SizeAllCursor))
        self._port.grabKeyboard()
        self._say(self._began)

    def _end(self) -> None:
        self._target = ""
        self._port.releaseKeyboard()
        self._port.unsetCursor()
        self.readout.hide()
        self.readout.deleteLater()
        self.readout = None
        for view, (across, up) in self._followed:
            view.enableAutoRange(x=across, y=up)
        self._window.say_where_curves_are()

    def _follow(self, to: QPointF, keys) -> None:
        window, target = self._window, self._target
        view, way = window.view_of_curve(target), to - self._pressed
        if keys & Qt.KeyboardModifier.AltModifier:
            # Twice as high for a quarter of the graph upwards.
            factor = 2.0 ** (-4.0 * way.y() / max(view.sceneBoundingRect().height(), 1.0))
            place = stretched(self._began, factor, self._about())
        else:
            if keys & Qt.KeyboardModifier.ShiftModifier:
                way = QPointF(way.x(), 0.0) if abs(way.x()) >= abs(way.y()) else QPointF(0.0, way.y())
            one, other = view.mapSceneToView(self._pressed), view.mapSceneToView(self._pressed + way)
            logs = window._profile_graph_curve_for_target(target).opts["logMode"]
            place = moved(self._began, other.x() - one.x(), other.y() - one.y(), logs)
        window.place_curve(target, place)
        self._say(place)

    def _about(self) -> float:
        """The value that Option leaves where it is: that of cursor A on this
        curve, else 0."""
        cursor = getattr(self._window, "_info_cursor", None)
        curve = self._window._profile_graph_curve_for_target(self._target)
        if cursor is None or not cursor.is_shown() or cursor.free or cursor._trace_item is not curve:
            return 0.0
        value = float(curve_drawn(curve)[1][cursor.point])
        return value if value == value else 0.0

    def _say(self, place: CurvePlace) -> None:
        """In the lower left corner, as its axes count."""
        scales = self._window.scales_of_curve(self._target)
        parts = []
        for name, value in (("X", place.x_multiplier), ("Y", place.y_multiplier)):
            if value != 1.0:
                parts.append(f"{name} × {compact_number(value, 4)}")
        offsets = place.x_offset * scales[0], place.y_offset * scales[1]
        parts.append(f"Offset X {compact_number(offsets[0], 4)}, Y {compact_number(offsets[1], 4)}")
        self.readout.setText("   ".join(parts))
        self.readout.adjustSize()
        box = self._window.plot_widget.getViewBox().sceneBoundingRect()
        self.readout.move(round(box.left()) + 6, round(box.bottom()) - self.readout.height() - 6)
        self.readout.show()
        self.readout.raise_()
