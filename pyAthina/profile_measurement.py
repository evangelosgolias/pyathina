from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pyAthina.theme import button_style, set_button_role, set_button_state
from pyAthina.viewer import LinkedCrosshairLine


CURSOR_COLORS = ("#d32f2f", "#1976d2")


MEASUREMENT_BUTTON_METRICS = {"radius": 9, "padding": "3px 10px"}


def measurement_button_style() -> str:
    """Rounded toggle styling for measurement mode buttons."""
    return button_style("toggle", **MEASUREMENT_BUTTON_METRICS)


def rounded_measurement_action_style() -> str:
    """Neutral rounded styling for measurement action and mode buttons."""
    return button_style("neutral", **MEASUREMENT_BUTTON_METRICS)


def style_measurement_toggle(button) -> None:
    set_button_role(button, "toggle", **MEASUREMENT_BUTTON_METRICS)


def style_measurement_action(button) -> None:
    set_button_role(button, "neutral", **MEASUREMENT_BUTTON_METRICS)


def style_measurement_state(button, on: bool) -> None:
    set_button_state(button, on, **MEASUREMENT_BUTTON_METRICS)


def measurement_readout_html(
    points: list[tuple[float, float]],
    *,
    delta_x: float | None = None,
    delta_y: float | None = None,
    delta_x_name: str = "Δx",
    delta_y_name: str = "Δy",
) -> str:
    positions = []
    for index, (x, y) in enumerate(points[:2]):
        color = CURSOR_COLORS[index]
        positions.append(
            f'<span style="color:{color}"><b>Cursor {index + 1}</b>: '
            f"x={x:.6g}, y={y:.6g}</span>"
        )
    if len(points) < 2:
        return " | ".join(positions)
    x1, y1 = points[0]
    x2, y2 = points[1]
    dx = abs(x2 - x1) if delta_x is None else float(delta_x)
    dy = abs(y2 - y1) if delta_y is None else float(delta_y)
    positions.extend(
        (f"{delta_x_name} = {dx:.6g}", f"{delta_y_name} = {dy:.6g}")
    )
    return " | ".join(positions)


class TwoCursorMeasurement:
    """Two linked, draggable crosshairs for a pyqtgraph plot."""

    def __init__(self, plot, label) -> None:
        self.plot = plot
        self.label = label
        self.points: list[tuple[float, float]] = []
        self.items = []
        self.crosshairs: list[dict] = []
        self.guides = []

    def set_enabled(self, enabled: bool) -> None:
        if not enabled:
            self.clear()
            return
        x_range, y_range = self.plot.getViewBox().viewRange()
        self.points = [
            (
                x_range[0] + fraction * (x_range[1] - x_range[0]),
                y_range[0] + fraction * (y_range[1] - y_range[0]),
            )
            for fraction in (0.35, 0.65)
        ]
        self._redraw()

    def clear(self) -> None:
        for item in self.items:
            self.plot.removeItem(item)
        self.items.clear()
        self.crosshairs.clear()
        self.guides.clear()
        self.points.clear()

    def _redraw(self) -> None:
        for item in self.items:
            self.plot.removeItem(item)
        self.items.clear()
        self.crosshairs.clear()
        self.guides.clear()
        for index, (x, y) in enumerate(self.points):
            color = CURSOR_COLORS[index]
            pen = pg.mkPen(color, width=1.5)
            hover_pen = pg.mkPen(color, width=3)
            vertical = LinkedCrosshairLine(
                pos=x,
                angle=90,
                movable=True,
                pen=pen,
                hoverPen=hover_pen,
                crosshair_position=lambda i=index: self.points[i],
                crosshair_moved=lambda new_x, new_y, i=index: self._move(
                    i, new_x, new_y
                ),
            )
            horizontal = LinkedCrosshairLine(
                pos=y,
                angle=0,
                movable=True,
                pen=pen,
                hoverPen=hover_pen,
                crosshair_position=lambda i=index: self.points[i],
                crosshair_moved=lambda new_x, new_y, i=index: self._move(
                    i, new_x, new_y
                ),
            )
            target = pg.TargetItem(
                pos=(x, y),
                size=11,
                symbol="crosshair",
                pen=pg.mkPen(color, width=2.5),
                hoverPen=pg.mkPen("#ffffff", width=3),
                movable=True,
            )
            state = {
                "vertical": vertical,
                "horizontal": horizontal,
                "target": target,
                "syncing": False,
            }
            self.crosshairs.append(state)
            target.sigPositionChanged.connect(
                lambda target_item=target, i=index: self._target_moved(
                    i, target_item
                )
            )
            for item in (vertical, horizontal, target):
                self.plot.addItem(item)
                self.items.append(item)
        x1, y1 = self.points[0]
        x2, y2 = self.points[1]
        guide_pen = pg.mkPen(
            "#6a1b9a", width=1.5, style=Qt.PenStyle.DashLine
        )
        self.guides = [
            pg.PlotDataItem([x1, x2], [y1, y1], pen=guide_pen),
            pg.PlotDataItem([x2, x2], [y1, y2], pen=guide_pen),
        ]
        for item in self.guides:
            self.plot.addItem(item)
            self.items.append(item)
        self._update_label()

    def _target_moved(self, index: int, target: pg.TargetItem) -> None:
        if self.crosshairs[index]["syncing"]:
            return
        point = target.pos()
        self._move(index, point.x(), point.y())

    def _move(self, index: int, x: float, y: float) -> None:
        self.points[index] = (float(x), float(y))
        state = self.crosshairs[index]
        state["syncing"] = True
        try:
            state["vertical"].setPos(float(x))
            state["horizontal"].setPos(float(y))
            state["target"].setPos(float(x), float(y))
        finally:
            state["syncing"] = False
        x1, y1 = self.points[0]
        x2, y2 = self.points[1]
        self.guides[0].setData([x1, x2], [y1, y1])
        self.guides[1].setData([x2, x2], [y1, y2])
        self._update_label()

    def _update_label(self) -> None:
        self.label.setText(measurement_readout_html(self.points))


class TwoTargetDistanceMeasurement:
    """Explore Images-style two-target distance measurement."""

    def __init__(self, plot, changed_callback=None) -> None:
        self.plot = plot
        self.changed_callback = changed_callback
        self._syncing = False
        self._last_positions: list[tuple[float, float]] = []
        self.targets = []
        for index, color in enumerate(CURSOR_COLORS):
            target = pg.TargetItem(
                pos=(0.0, 0.0),
                size=13,
                symbol="crosshair",
                pen=pg.mkPen(color, width=2.5),
                hoverPen=pg.mkPen("#ffffff", width=3),
                movable=True,
            )
            target.setZValue(55)
            target.hide()
            target.sigPositionChanged.connect(
                lambda _target=None, i=index: self._changed(i)
            )
            self.plot.addItem(target)
            self.targets.append(target)
        self.line = pg.PlotCurveItem(pen=pg.mkPen("#6a1b9a", width=2.5))
        self.line.setZValue(52)
        self.line.hide()
        self.plot.addItem(self.line)

    def set_enabled(self, enabled: bool) -> None:
        if not enabled:
            for target in self.targets:
                target.hide()
            self.line.hide()
            return
        x_range, y_range = self.plot.getViewBox().viewRange()
        self.targets[0].setPos(
            x_range[0] + 0.3 * (x_range[1] - x_range[0]),
            y_range[0] + 0.5 * (y_range[1] - y_range[0]),
        )
        self.targets[1].setPos(
            x_range[0] + 0.7 * (x_range[1] - x_range[0]),
            y_range[0] + 0.5 * (y_range[1] - y_range[0]),
        )
        for target in self.targets:
            target.show()
        self._last_positions = self.points()
        self.line.show()
        self._changed()

    def points(self) -> list[tuple[float, float]]:
        return [
            (float(target.pos().x()), float(target.pos().y()))
            for target in self.targets
        ]

    def _changed(self, moved_index: int | None = None) -> None:
        if not self.targets[0].isVisible():
            return
        if self._syncing:
            return
        points = self.points()
        if (
            moved_index in (0, 1)
            and len(self._last_positions) == 2
            and QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        ):
            old_x, old_y = self._last_positions[moved_index]
            new_x, new_y = points[moved_index]
            other_index = 1 - moved_index
            other_x, other_y = self._last_positions[other_index]
            self._syncing = True
            try:
                self.targets[other_index].setPos(
                    other_x + new_x - old_x,
                    other_y + new_y - old_y,
                )
            finally:
                self._syncing = False
            points = self.points()
        self._last_positions = points
        self.line.setData(
            [points[0][0], points[1][0]],
            [points[0][1], points[1][1]],
        )
        if self.changed_callback is not None:
            self.changed_callback(points[0], points[1])
