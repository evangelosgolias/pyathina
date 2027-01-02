"""Measure: the panel Image measurements, and what an image window and the plane
profile share to measure in it.

:class:`Measuring` keeps how a window reads the distance between its cursors:
along its axes, by a scale that the user set, or as one over it.
:class:`MeasurementPanel` shows that and changes it, for one window at a time.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QFontMetrics
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from pyathina.drawing import above_drawing
from pyathina.drawing_palette import rule
from pyathina.formatting import parse_finite
from pyathina.info_cursor import ImageReadout, pixel_under
from pyathina.measurement_marks import (
    NO_DISTANCE,
    format_number,
    mark_distance,
    mark_values,
    only_pixels,
    report_table,
    scale_factor_of,
)
from pyathina.models import place_in_pixels, runs_one_way
from pyathina.profile_measurement import CURSOR_COLORS
from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_button_role, set_label_role, tabular_digits, widget_role
from pyathina.ui_features import ElidedLabel, wrap_without_widening

CURSOR_NAMES = (("Cursor 1", CURSOR_COLORS[0]), ("Cursor 2", CURSOR_COLORS[1]), ("Corner", None))
SCALE_COLOR = "#e65100"


class ScaleLine:
    """Show scale: a dashed line where the scale of Measure was set, and what
    it reads there. A few points beside its place, where the line between the
    cursors would cover it."""

    def __init__(self, plot: pg.PlotItem) -> None:
        self._view = plot.vb
        self._points: tuple | None = None
        self.line = pg.PlotCurveItem(pen=pg.mkPen(SCALE_COLOR, width=2, style=Qt.PenStyle.DashLine))
        self.label = pg.TextItem(color=SCALE_COLOR, fill=pg.mkBrush(255, 255, 255, 190))
        for item, z_value in ((self.line, 51), (self.label, 53)):
            item.setZValue(z_value)
            item.hide()
            plot.addItem(item, ignoreBounds=True)
            above_drawing(self._view, item)
        self._view.sigRangeChanged.connect(self._place)
        self._view.sigResized.connect(self._place)

    def show(self, points, text: str) -> None:
        self._points = tuple(points)
        self.label.setText(text)
        self.line.show()
        self.label.show()
        self._place()

    def hide(self) -> None:
        self._points = None
        self.line.hide()
        self.label.hide()

    def _place(self, *_args) -> None:
        if self._points is None:
            return
        first, second = (self._view.mapViewToScene(QPointF(*point)) for point in self._points)
        along = second - first
        length = math.hypot(along.x(), along.y())
        if not length:
            return
        beside = QPointF(-along.y(), along.x()) / length
        if beside.y() < 0:  # below the cursors' line, whichever way it runs
            beside = -beside
        ends = [self._view.mapSceneToView(point + 9 * beside) for point in (first, second)]
        self.line.setData([end.x() for end in ends], [end.y() for end in ends])
        self.label.setAnchor(((1 - beside.x()) / 2, (1 - beside.y()) / 2))
        self.label.setPos(self._view.mapSceneToView((first + second) / 2 + 12 * beside))


class Measuring:
    """What a window measures between its cursors, for the panel. The window
    gives ``measurement_points``, ``measurement_units``, ``measuring`` and
    ``measurement_image``, moves a cursor (``move_measurement_point``), and has
    a ``scale_line`` and, while it measures in one, its ``measurement_panel``."""

    _measurement_scale = 1.0  # scale_factor_of
    _measurement_calibrated = False  # by Set scale
    _measurement_reciprocal = False
    _measurement_two_pi = False
    _scale_points: tuple | None = None  # the cursors when the scale was set
    _scale_shown = False

    def measurement_axes(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The places of an image's pixels along x and y; None: what is shown
        has no pixels of an image."""
        return None

    def measurement_marks(self) -> list[dict] | None:
        """The marks kept on the image; None: none are kept here."""
        return None

    def measurement_two_pi(self) -> bool:
        """Whether 2π counts: for one over a distance, not for a scale that
        was typed (it would cancel)."""
        return self._measurement_two_pi and self._measurement_reciprocal and not self._measurement_calibrated

    def measurement_values(self) -> dict:
        points = self.measurement_points()
        values = mark_values(
            points, self._measurement_scale, self.measurement_two_pi(), self.measurement_units()
        )
        values["points"] = points
        return values

    def set_measurement_scale(self, value: float) -> None:
        """The distance between the cursors now reads ``value``, others in
        proportion, or in inverse proportion where the scale is reciprocal."""
        points = self.measurement_points()[:2]
        distance = mark_distance(*points, self.measurement_units())
        if math.isnan(distance):
            raise ValueError(NO_DISTANCE)
        if distance <= 0.0:
            raise ValueError("Place the cursors apart first.")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Type a number greater than 0.")
        factor = scale_factor_of(value, distance, self._measurement_reciprocal)
        if not (math.isfinite(factor) and factor > 0.0):
            raise ValueError("This number is out of range for the distance.")
        self._measurement_scale = factor
        self._measurement_calibrated = True
        self._scale_points = tuple(points)
        self._scale_shown = True
        self.measurement_changed()

    def remove_measurement_scale(self) -> None:
        self._measurement_scale = 1.0
        self._measurement_calibrated = False
        self._scale_points = None
        self._scale_shown = False
        self.measurement_changed()

    def set_measurement_reciprocal(self, reciprocal: bool, *, two_pi: bool | None = None) -> None:
        """One over the distances, or the distances. A scale is of one kind:
        its numbers would mean something else."""
        if self._measurement_calibrated and bool(reciprocal) != self._measurement_reciprocal:
            kind = "reciprocal" if self._measurement_reciprocal else "real"
            raise ValueError(f"The scale set is {kind}. Remove it to set another kind.")
        self._measurement_reciprocal = bool(reciprocal)
        if two_pi is not None:
            self._measurement_two_pi = bool(two_pi)
        self.measurement_changed()

    def show_measurement_scale(self, shown: bool) -> None:
        self._scale_shown = bool(shown)
        self.measurement_changed()

    def measurement_scale_kind(self) -> str:
        """Rec or Real; "" where no scale is set."""
        if not self._measurement_calibrated:
            return ""
        return "Rec" if self._measurement_reciprocal else "Real"

    def measurement_scale_texts(self) -> tuple[str, str]:
        """What the scale reads where it was set, and that place's distance in
        pixels and along the axes ("321 pixels = 8.03 µm")."""
        columns = [
            (head, *numbers[0]) for head, numbers in self._measurement_columns(self._scale_points)
        ]
        *places, (_head, value, _unit) = columns
        texts = []
        for head, number, unit in places:
            name, _, of_all = head.partition(" (")
            unit = "pixels" if name == "Pixels" else unit or of_all.rstrip(")")
            if not math.isnan(number):  # turned onto axes whose units do not convert
                texts.append(f"{format_number(number)} {unit}".rstrip())
        return "–" if math.isnan(value) else format_number(value), " = ".join(texts)

    def _measurement_columns(self, points) -> list[tuple[str, list[tuple[float, str]]]]:
        """report_table of these two points."""
        units, two_pi = self.measurement_units(), self.measurement_two_pi()
        coords = self.measurement_axes()
        pixels, axes = None, True
        if coords is not None:
            places = [
                # One that turns back is drawn evenly between its ends.
                axis if runs_one_way(axis) else np.linspace(axis[0], axis[-1], axis.size) for axis in coords
            ]
            pixels = tuple(
                place_in_pixels(axis, points[1][i], True) - place_in_pixels(axis, points[0][i], True)
                for i, axis in enumerate(places)
            )
            own = getattr(units, "x", units), getattr(units, "y", units)
            axes = not all(map(only_pixels, places, own))
        return report_table(
            mark_values(points[:2], self._measurement_scale, two_pi, units),
            units, self._measurement_calibrated, self._measurement_reciprocal, two_pi, pixels, axes,
        )

    def measurement_columns(self) -> list[tuple[str, list[tuple[float, str]]]]:
        return self._measurement_columns(self.measurement_points())

    def measured_pixel(self, point) -> float:
        """The value of the pixel under a cursor; nan beside the image."""
        image, x, y, rect = self.measurement_image()
        if image is None or not QRectF(rect).normalized().contains(QPointF(*point)):
            return math.nan
        column, row = pixel_under(ImageReadout(image, x, y, rect=rect), *point)
        return float(image[row, column])

    def measurement_changed(self) -> None:
        """Show what changed: in the panel, and the scale on the image."""
        if self.measuring() and self._scale_shown and self._measurement_calibrated:
            self.scale_line.show(
                self._scale_points, f"{self.measurement_scale_kind()} {self.measurement_scale_texts()[0]}"
            )
        else:
            self.scale_line.hide()
        panel = self.measurement_panel
        if panel is not None and panel.source is self and self.measuring():
            panel.refresh()


class ValueLabel(ElidedLabel):
    """A value, rounded to seven digits and cut (…) where there is no room; its
    tooltip and right-click > Copy have all digits."""

    def __init__(self, copy_table) -> None:
        super().__init__()
        self.full = ""
        self._copy_table = copy_table
        tabular_digits(self)

    def show_value(self, text: str, full: str | None = None) -> None:
        self.full = text if full is None else full
        self.setText(text)
        self.setToolTip(self.full)

    def show_number(self, number: float, unit: str = "") -> None:
        text, full = number_texts(number, unit)
        self.show_value(text, full)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt API)
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        copy = menu.addAction("Copy")
        copy.setEnabled(bool(self.full))
        copy.triggered.connect(lambda: QApplication.clipboard().setText(self.full))
        menu.addAction("Copy All").triggered.connect(self._copy_table)
        menu.popup(event.globalPos())


def number_texts(number: float, unit: str = "") -> tuple[str, str]:
    """A number as shown and as copied (every digit of it)."""
    if math.isinf(number):  # one over 0
        return "–", ""
    if math.isnan(number):
        return "undefined", ""
    unit = f" {unit}" if unit else ""
    return format_number(number) + unit, repr(number).removesuffix(".0") + unit


class MeasurementPanel(QDialog):
    """Image measurements: the cursors, what lies between them, the scale and
    the marks of one window (``source``, a :class:`Measuring`)."""

    closed = pyqtSignal()
    edit_requested = pyqtSignal()
    ROWS = ("Distance", "Δx", "Δy")

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Image measurements")
        self.source: Measuring | None = None
        self._points: list[tuple[float, float]] = []
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.addLayout(self._build_modes())
        layout.addLayout(self._build_cursors())
        layout.addWidget(rule())
        layout.addLayout(self._build_table())
        layout.addWidget(rule())
        for row in self._build_scale():
            layout.addLayout(row)
        layout.addWidget(self.lbl_message)
        layout.addWidget(rule())
        layout.addWidget(self._caption("Marks on the image"))
        layout.addLayout(self._build_marks())
        layout.addWidget(self.lbl_marks)
        layout.addStretch(1)
        note = QLabel(
            "Drag the cursors on the image, or type their places. Set scale takes the distance between them now."
        )
        set_label_role(note, "hint")
        layout.addWidget(wrap_without_widening(note))
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)  # Return in a field is for the field
        # (A line to spare for a long message.)
        self.resize(470, self.sizeHint().height() + note.fontMetrics().lineSpacing())

    # ------------------------------------------------------------ building
    @staticmethod
    def _caption(text: str) -> QLabel:
        label = QLabel(text)
        set_label_role(label, "hint")
        return label

    def _button(self, text: str, action, tooltip: str = "", role: str = "neutral") -> QPushButton:
        """A button that first takes what was typed for the cursors: on the Mac
        a click leaves the field its focus."""
        button = QPushButton(text)
        button.setToolTip(tooltip)
        set_button_role(button, role, padding="3px 12px")
        if role == "toggle":  # bold while it is on
            font = QFont(button.font())
            font.setBold(True)
            button.setMinimumWidth(QFontMetrics(font).horizontalAdvance(text) + 28)

        def clicked() -> None:
            if self.source is None:
                return
            if self._take_typed():
                action()
            else:
                self.refresh()  # a click has switched this button

        button.clicked.connect(lambda _checked=False: clicked())
        return button

    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        row.addStretch(1)
        return row

    def _build_modes(self) -> QHBoxLayout:
        self.btn_distance = self._button(
            "Distance", lambda: self.source.start_measurement("distance"), "Measure between two cursors", "toggle"
        )
        self.btn_angle = self._button(
            "Distance and angle", lambda: self.source.start_measurement("angle"),
            "Measure also the angle at a third cursor, the corner", "toggle",
        )
        self._modes = QButtonGroup(self)
        for button in (self.btn_distance, self.btn_angle):
            button.setCheckable(True)
            self._modes.addButton(button)
        self.btn_distance.setChecked(True)
        return self._row(self.btn_distance, self.btn_angle)

    def _build_cursors(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.edits: list[tuple[QLineEdit, QLineEdit]] = []
        self.lbl_pixels: list[ValueLabel] = []
        self._corner_widgets = []
        for row, (name, color) in enumerate(CURSOR_NAMES):
            caption = QLabel(name)
            if color is None:
                set_label_role(caption, "warning")
            else:
                caption.setText(f'<b style="color:{color}">{name}</b>')  # as on the image
            pair = []
            widgets = [caption]
            for axis in "xy":
                edit = QLineEdit()
                edit.setFixedWidth(edit.fontMetrics().horizontalAdvance("-1.234567e-09") + 16)
                edit.setAccessibleName(f"{name} {axis}")
                edit.editingFinished.connect(self._take_typed)
                widgets += [QLabel(axis), edit]
                pair.append(edit)
            value = ValueLabel(self.copy_all)
            widgets.append(value)
            for column, widget in enumerate(widgets):
                grid.addWidget(widget, row, column)
            self.edits.append(tuple(pair))
            self.lbl_pixels.append(value)
            if row == 2:
                self._corner_widgets = widgets
        grid.setColumnStretch(5, 1)
        return grid

    def _build_table(self) -> QGridLayout:
        grid = self._table = QGridLayout()
        grid.setHorizontalSpacing(12)
        self.heads = [self._head() for _column in range(3)]
        self.cells = [[ValueLabel(self.copy_all) for _column in range(3)] for _row in self.ROWS]
        for column, head in enumerate(self.heads, start=1):
            grid.addWidget(head, 0, column)
            grid.setColumnStretch(column, 1)
        for row, (name, cells) in enumerate(zip(self.ROWS, self.cells), start=1):
            grid.addWidget(QLabel(name), row, 0)
            for column, cell in enumerate(cells, start=1):
                grid.addWidget(cell, row, column)
        self.lbl_difference, self.lbl_angle = ValueLabel(self.copy_all), ValueLabel(self.copy_all)
        for row, (name, label) in enumerate((("Δ value", self.lbl_difference), ("Angle", self.lbl_angle)), start=4):
            caption = QLabel(name)
            grid.addWidget(caption, row, 0)
            grid.addWidget(label, row, 1, 1, 3)
        self._corner_widgets += [caption, self.lbl_angle]
        for widget in self._corner_widgets:  # their rows stay free: nothing jumps
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
            widget.hide()
        return grid

    @staticmethod
    def _head() -> ElidedLabel:
        head = ElidedLabel()
        set_label_role(head, "hint")
        return head

    def _build_scale(self) -> list[QHBoxLayout]:
        self.lbl_kind = QLabel("Real")
        set_label_role(self.lbl_kind, "badge")
        policy = self.lbl_kind.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.lbl_kind.setSizePolicy(policy)
        self.lbl_kind.setFixedSize(self.lbl_kind.sizeHint())
        self.lbl_kind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_kind.hide()
        self.lbl_scale = ElidedLabel("none set")
        state = QHBoxLayout()
        state.addWidget(self._caption("Scale"))
        state.addWidget(self.lbl_scale, stretch=1)
        state.addWidget(self.lbl_kind)
        self.btn_real = self._button("Real", lambda: self._set_kind(False), "Distances")
        self.btn_reciprocal = self._button(
            "Reciprocal", lambda: self._set_kind(True), "One over the distances: of a diffraction pattern or an FFT"
        )
        self.chk_two_pi = QCheckBox("With 2π (2π/distance)")
        self.chk_two_pi.setToolTip("2π/distance for 1/distance. A scale that you set has its own numbers.")
        self.chk_two_pi.clicked.connect(
            lambda checked: self._try(lambda: self.source.set_measurement_reciprocal(True, two_pi=checked))
        )
        self.edit_scale = QLineEdit()
        self.edit_scale.setFixedWidth(self.edits[0][0].maximumWidth())
        self.edit_scale.setAccessibleName("This distance is")
        self.edit_scale.textEdited.connect(lambda _text: self.say(""))
        self.btn_set_scale = self._button(
            "Set scale", self._set_scale, "The distance between the cursors now is the number typed"
        )
        self.edit_scale.returnPressed.connect(self.btn_set_scale.click)
        self.btn_show_scale = self._button(
            "Show scale", self._toggle_scale_line, "Show on the image where the scale was set", "toggle"
        )
        self.btn_show_scale.setCheckable(True)
        self.btn_remove_scale = self._button(
            "Remove scale", lambda: self._try(lambda: self.source.remove_measurement_scale())
        )
        self.lbl_message = wrap_without_widening(QLabel())
        self.lbl_message.setTextFormat(Qt.TextFormat.PlainText)
        set_label_role(self.lbl_message, "warning")
        self.lbl_message.setMinimumHeight(self.lbl_message.fontMetrics().lineSpacing() + 2)
        return [
            state,
            self._row(self.btn_real, self.btn_reciprocal, self.chk_two_pi),
            self._row(QLabel("This distance is"), self.edit_scale, self.btn_set_scale),
            self._row(self.btn_show_scale, self.btn_remove_scale),
        ]

    def _build_marks(self) -> QHBoxLayout:
        self.btn_mark_distance = self._button(
            "Mark distance", lambda: self.source.save_measurement_mark("distance"), "Keep the distance on the image"
        )
        self.btn_mark_angle = self._button(
            "Mark angle", lambda: self.source.save_measurement_mark("angle"),
            "Keep the angle on the image (with Distance and angle)",
        )
        self.btn_undo = self._button(
            "Undo", lambda: self.source.undo_measurement_annotation(), "Remove the last mark"
        )
        self.btn_clear = self._button("Clear", self._confirm_clear, "Remove all marks from the image", "danger")
        self.btn_edit = self._button(
            "Edit…", self.edit_requested.emit,
            "Opens the drawing tools, where marks move, relabel (double-click), restyle and delete like drawn objects",
        )
        self.lbl_marks = self._head()
        return self._row(self.btn_mark_distance, self.btn_mark_angle, self.btn_undo, self.btn_clear, self.btn_edit)

    # ------------------------------------------------------------- showing
    def measure(self, source: Measuring) -> None:
        """Show what ``source`` measures, from now on."""
        if self.source is not source:
            self.source = source
            self.say("")
        self.refresh()
        self.show()
        self.raise_()

    def refresh(self) -> None:
        source = self.source
        marks = source.measurement_marks()
        angle = source.measurement_mode() == "angle"
        points = source.measurement_points()[:3 if angle else 2]
        self.setWindowTitle(f"Image measurements: {source.measurement_title()}")
        (self.btn_angle if angle else self.btn_distance).setChecked(True)
        self.btn_angle.setEnabled(marks is not None)
        for widget in self._corner_widgets:
            widget.setVisible(angle)
        self._show_points(points)
        values = [source.measured_pixel(point) for point in points]
        for label, value in zip(self.lbl_pixels, values):
            if math.isinf(value):
                label.show_value(f"value {value}", str(value))
                continue
            text, full = number_texts(value)
            label.show_value(f"value {text if full else '–'}", full)
        columns = source.measurement_columns()
        for column, head in enumerate(self.heads):
            used = column < len(columns)
            head.setText(columns[column][0] if used else "")
            head.setToolTip(head.text())
            for row, cells in enumerate(self.cells):
                if not used:
                    cells[column].show_value("")
                    continue
                number, unit = columns[column][1][row]
                cells[column].show_number(number, unit)
                if math.isnan(number):
                    cells[column].setToolTip(NO_DISTANCE)
        difference = values[1] - values[0]
        self.lbl_difference.show_number(difference)
        if math.isnan(difference):
            self.lbl_difference.show_value("–", "")
        degrees = source.measurement_values()["angle_degrees"] if angle else None
        if degrees is None:
            self.lbl_angle.show_value("undefined" if angle else "", "")
        else:
            self.lbl_angle.show_value(f"{format_number(degrees)}°", f"{degrees!r}°")
        self._show_scale()
        self._show_marks(marks, angle)

    def _show_points(self, points) -> None:
        """The cursors' places; one being typed stays until the cursor moves."""
        for index, (pair, point) in enumerate(zip(self.edits, points)):
            before = self._points[index] if index < len(self._points) else (None, None)
            for edit, number, old in zip(pair, point, before):
                if number != old or not edit.isModified():
                    edit.setText(format_number(number))
                    edit.setToolTip(repr(number))
                    edit.setModified(False)
        self._points = list(points)

    def _show_scale(self) -> None:
        source = self.source
        kind = source.measurement_scale_kind()
        reciprocal = source._measurement_reciprocal
        # Always one in blue: the kind of numbers shown.
        for button, chosen in ((self.btn_real, not reciprocal), (self.btn_reciprocal, reciprocal)):
            role = "primary" if chosen else "neutral"
            if widget_role(button) != role:
                set_button_role(button, role, padding="3px 12px", bold=False)
        with signals_blocked(self.chk_two_pi):
            self.chk_two_pi.setChecked(source.measurement_two_pi())
        self.chk_two_pi.setEnabled(reciprocal and not kind)
        self.lbl_kind.setText(kind)
        self.lbl_kind.setVisible(bool(kind))
        if kind:
            value, places = source.measurement_scale_texts()
            self.lbl_scale.setText(f"{places} = {value}")
        else:
            self.lbl_scale.setText("none set")
        self.lbl_scale.setToolTip(self.lbl_scale.text() if kind else "")
        self.btn_show_scale.setChecked(bool(kind) and source._scale_shown)
        for button in (self.btn_show_scale, self.btn_remove_scale):
            button.setEnabled(bool(kind))

    def _show_marks(self, marks: list[dict] | None, angle: bool) -> None:
        for button in (self.btn_mark_distance, self.btn_edit):
            button.setEnabled(marks is not None)
        self.btn_mark_angle.setEnabled(marks is not None and angle)
        for button in (self.btn_undo, self.btn_clear):
            button.setEnabled(bool(marks))
        if marks is None:
            text = "Marks are kept on images, not on a plane profile."
        else:
            text = "On the image: " + ", ".join(mark["label"] for mark in marks) if marks else "No marks yet."
        self.lbl_marks.setText(text)
        self.lbl_marks.setToolTip(text)

    def say(self, text: str) -> None:
        self.lbl_message.setText(text)

    # -------------------------------------------------------------- acting
    def _try(self, action) -> None:
        """Do it, or say why not."""
        self.say("")
        try:
            action()
        except ValueError as exc:
            self.say(str(exc))
            self.refresh()

    def _take_typed(self) -> bool:
        """Put the cursors where it was typed; False: what was typed is no number.
        That stays in its field: leaving the field comes before the click on a
        button, which would act on the old place."""
        if self.source is None:
            return True
        for index, pair in enumerate(self.edits[:len(self._points)]):
            if not any(edit.isModified() for edit in pair):
                continue
            typed = [
                parse_finite(edit.text()) if edit.isModified() else number
                for edit, number in zip(pair, self._points[index])
            ]
            if None in typed:
                self.say("Type a number for the place of a cursor.")
                return False
            for edit in pair:
                edit.setModified(False)
            self.say("")
            self.source.move_measurement_point(index, *typed)
        return True

    def _set_kind(self, reciprocal: bool) -> None:
        self._try(lambda: self.source.set_measurement_reciprocal(reciprocal))

    def _set_scale(self) -> None:
        value = parse_finite(self.edit_scale.text())
        self._try(lambda: self.source.set_measurement_scale(0.0 if value is None else value))

    def _toggle_scale_line(self) -> None:
        self._try(lambda: self.source.show_measurement_scale(self.btn_show_scale.isChecked()))

    def _confirm_clear(self) -> None:
        answer = QMessageBox.question(
            self,
            "Clear markings",
            "Remove all saved measurement markings from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.source.clear_measurement_annotations()

    def copy_all(self) -> None:
        """The cursors and the table with every digit, for a notebook or a
        spreadsheet."""
        if self.source is None:
            return
        lines = [
            [name, *(repr(number) for number in point), label.full]
            for (name, _color), point, label in zip(CURSOR_NAMES, self._points, self.lbl_pixels)
        ]
        columns = sum(bool(head.text()) for head in self.heads)
        lines = [["", "x", "y", "value"], *lines, ["", *(head.text() for head in self.heads[:columns])]]
        lines += [
            [name, *(cell.full or cell.text() for cell in cells[:columns])]
            for name, cells in zip(self.ROWS, self.cells)
        ]
        lines.append(["Δ value", self.lbl_difference.full])
        if self.lbl_angle.text():
            lines.append(["Angle", self.lbl_angle.full or self.lbl_angle.text()])
        QApplication.clipboard().setText("\n".join("\t".join(line) for line in lines))

    def done(self, result: int) -> None:
        """Esc comes here as well, without a close event."""
        super().done(result)
        for edit in sum(self.edits, ()):
            edit.setModified(False)  # shows the cursor's place when opened again
        self.say("")  # (and nothing about what was typed)
        self.closed.emit()
