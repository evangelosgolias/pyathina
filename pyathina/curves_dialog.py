"""The Curves window: how the curves of a graph are drawn (the button Style, a
double-click on a curve, or right-click > Curves…). The record that it sets is
:class:`pyathina.profile_style.ProfileCurveStyle`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from pyathina.axis_dialog import open_beside, row
from pyathina.drawing_palette import swatch_icon
from pyathina.error_bars_dialog import ErrorBarsDialog
from pyathina.formatting import compact_number, parse_finite
from pyathina.graph_dialogs import _GoesWith
from pyathina.profile_style import (
    LINE_STYLE_LABELS,
    MODE_LABELS,
    SYMBOL_LABELS,
    ProfileCurveStyle,
    picker_color,
    save_profile_curve_style,
)
from pyathina.qt_signals import signals_blocked
from pyathina.theme import display_color, set_button_role, set_label_role

# The modes in which a part of the window does something.
WITH_LINE = ("lines", "both", "sticks", "bars")
WITH_MARKER = ("markers", "both")
WITH_FILL = ("lines", "both", "markers", "bars")
PLACES = ("x_offset", "y_offset", "x_multiplier", "y_multiplier")


@dataclass
class CurveOfGraph:
    """A curve of a graph, as the window lists it."""

    target: str  # as the graph calls it
    name: str
    style: ProfileCurveStyle
    shown: bool
    scales: tuple[float, float]  # what its axes multiply its x and y by
    axis: str  # "left" or "right"


class CurvesDialog(QDialog):
    """The curves of ``window``, a graph with
    :class:`pyathina.profile_graph.ProfileGraphMixin`, which follows at once.
    What is changed is changed for all that are selected; the boxes show the
    first of them, as in Igor."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.setWindowTitle("Curves")
        self.graph = window
        self._edited: QLineEdit | None = None  # the box that is being typed in
        self._errors: ErrorBarsDialog | None = None
        self._curves: list[CurveOfGraph] = []
        self._make_list()
        self._make_boxes()
        self._make_buttons()
        sides = QHBoxLayout()
        sides.addWidget(self.list, 1)
        sides.addLayout(self._form())
        layout = QVBoxLayout(self)
        layout.addLayout(sides)
        layout.addWidget(self.hint)
        layout.addLayout(self._button_row())
        _GoesWith(self, window, self.close)

    # ............................................................ the parts
    def _make_list(self) -> None:
        self.list = QListWidget()
        self.list.setAccessibleName("Curves of the graph")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setMinimumWidth(170)
        self.list.itemSelectionChanged.connect(self._another_curve)
        self.hint = QLabel()
        set_label_role(self.hint, "hint")

    def _make_boxes(self) -> None:
        self.cmb_axis = QComboBox()
        for axis in ("left", "right"):
            self.cmb_axis.addItem(axis.capitalize(), axis)
        self.cmb_axis.setAccessibleName("Axis")
        self.cmb_axis.activated.connect(
            lambda _index: self.graph.move_to_axis([curve.target for curve in self.chosen()], self.cmb_axis.currentData())
        )
        self.btn_color, self.spin_opacity = self._color_boxes("Color", self._pick_color)
        self.spin_opacity.setMinimum(5)
        self.chk_show = QCheckBox("Show")
        self.chk_show.setToolTip("Off: the curve stays in the graph and is not drawn.")
        self.chk_show.toggled.connect(self._show_toggled)
        self.cmb_mode = self._list_box(MODE_LABELS, lambda style, mode: style.with_mode(mode), "Mode")
        self.cmb_mode.setItemData(
            list(MODE_LABELS).index("bars"),
            "From the x of a point to that of the next. The last bar is as wide as the one before it.",
            Qt.ItemDataRole.ToolTipRole,
        )
        self.spin_width = self._size_box((0.5, 12.0, 0.5), "width", "Size of the line")
        self.cmb_line = self._list_box(LINE_STYLE_LABELS, lambda style, line: replace(style, line_style=line), "Style of the line")
        markers = {symbol: name for symbol, name in SYMBOL_LABELS.items() if symbol != "none"}
        self.cmb_marker = self._list_box(markers, lambda style, symbol: replace(style, symbol=symbol), "Marker")
        self.spin_marker = self._size_box((1.0, 32.0, 1.0), "symbol_size", "Size of the markers")
        self.chk_fill = QCheckBox("Fill to zero")
        self.chk_fill.toggled.connect(lambda on: self._change(lambda style: replace(style, fill_enabled=on)))
        self.btn_fill, self.spin_fill = self._color_boxes("Color of the fill", self._pick_fill)
        self.chk_errors = QCheckBox("Error bars")
        self.chk_errors.toggled.connect(self._errors_toggled)
        self.btn_errors = QPushButton("Options…")
        self.btn_errors.setAutoDefault(False)
        self.btn_errors.setAccessibleName("Options of the error bars")
        self.btn_errors.clicked.connect(self._show_errors)
        self.edits = {name: QLineEdit() for name in PLACES}
        for name, edit in self.edits.items():
            edit.setFixedWidth(72)
            edit.setAccessibleName(name.replace("_", " ").capitalize())
            edit.textEdited.connect(lambda text, name=name: self._typed(name, text))
            edit.editingFinished.connect(self._left_box)
        for name in PLACES[2:]:
            self.edits[name].setToolTip("1, or 0: as the data are.")
        self.spin_opacity.valueChanged.connect(
            lambda percent: self._change(lambda style: replace(style, opacity=percent / 100.0))
        )
        self.spin_fill.valueChanged.connect(
            lambda percent: self._change(lambda style: replace(style, fill_opacity=percent / 100.0))
        )

    def _color_boxes(self, name: str, pick: Callable[[], None]) -> tuple[QPushButton, QSpinBox]:
        button, opacity = QPushButton(), QSpinBox()
        set_button_role(button, "neutral", padding="2px 6px")
        button.setAccessibleName(name)
        button.setAutoDefault(False)
        button.clicked.connect(pick)
        opacity.setRange(0, 100)
        opacity.setSuffix(" %")
        opacity.setAccessibleName(f"{name}, opacity")
        opacity.setToolTip("Opacity: 100 % hides what is behind.")
        return button, opacity

    def _list_box(self, entries: dict[str, str], changed: Callable, name: str) -> QComboBox:
        box = QComboBox()
        for value, label in entries.items():
            box.addItem(label, value)
        box.setAccessibleName(name)
        box.activated.connect(lambda _index: self._change(lambda style: changed(style, box.currentData())))
        return box

    def _size_box(self, sizes: tuple[float, float, float], key: str, name: str) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        low, high, step = sizes
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setDecimals(1)
        box.setSuffix(" px")
        box.setAccessibleName(name)
        box.valueChanged.connect(lambda size: self._change(lambda style: replace(style, **{key: size})))
        return box

    def _form(self) -> QFormLayout:
        form = self.form = QFormLayout()
        form.addRow("Axis", row(self.cmb_axis))
        form.addRow("Color", row(self.btn_color, self.spin_opacity, self.chk_show))
        form.addRow("Mode", row(self.cmb_mode))
        form.addRow("Line", row(self.spin_width, self.cmb_line))
        form.addRow("Marker", row(self.spin_marker, self.cmb_marker))
        form.addRow("", row(self.chk_fill, self.btn_fill, self.spin_fill))
        form.addRow("", row(self.chk_errors, self.btn_errors))
        form.addRow("Offset", row("X", self.edits["x_offset"], "Y", self.edits["y_offset"]))
        form.addRow("Multiplier", row("X", self.edits["x_multiplier"], "Y", self.edits["y_multiplier"]))
        return form

    def _make_buttons(self) -> None:
        self.btn_automatic = QPushButton("Automatic")
        self.btn_automatic.setToolTip("The look that athina gives a new curve. The axis, offset, multiplier and error bars stay.")
        self.btn_automatic.clicked.connect(self._automatic)
        self.btn_default = QPushButton("Save default")
        self.btn_default.setToolTip(
            "New curves begin like this one: color (if you chose one), mode, line, marker and fill.\n"
            "Not with its axis, offset, multiplier and error bars."
        )
        self.btn_default.clicked.connect(self._save_default)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        for button in (self.btn_automatic, self.btn_default):
            button.setAutoDefault(False)
        self.btn_close.setDefault(True)

    def _button_row(self) -> QHBoxLayout:
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_automatic)
        buttons.addWidget(self.btn_default)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        return buttons

    # ............................................................ which curves
    def chosen(self) -> list[CurveOfGraph]:
        """Those selected, in the order of the graph."""
        return [curve for number, curve in enumerate(self._curves) if self.list.item(number).isSelected()]

    def open_for(self, target: str) -> None:
        """Beside the graph, with this curve selected; "": those that are, or
        the first."""
        self.refill()
        if target:
            self.choose([target])
        open_beside(self, self.graph)

    def choose(self, targets: list[str]) -> None:
        """Select these, or the first curve when none of them is there."""
        found = [number for number, curve in enumerate(self._curves) if curve.target in targets]
        with signals_blocked(self.list):
            for number in range(self.list.count()):
                self.list.item(number).setSelected(number in (found or [0]))
            self.list.setCurrentRow((found or [0])[0], self.list.selectionModel().SelectionFlag.NoUpdate)
        self._another_curve()

    def _another_curve(self) -> None:
        self._edited = None
        self._show()

    def _left_box(self) -> None:
        self._edited = None
        self._show()

    # ............................................................ what is shown
    def refill(self) -> None:
        """The curves as they are now, but not the box that is being typed in."""
        was = [curve.target for curve in self.chosen()] if self._curves else []
        before, self._curves = [curve.target for curve in self._curves], self.graph.curves_of_graph()
        with signals_blocked(self.list):
            while self.list.count() > len(self._curves):
                self.list.takeItem(self.list.count() - 1)
            for number, curve in enumerate(self._curves):
                if number >= self.list.count():
                    self.list.addItem(QListWidgetItem())
                item, color = self.list.item(number), QColor(display_color(curve.style.color))
                item.setText(curve.name if curve.axis == "left" else f"{curve.name} (right)")
                item.setToolTip(curve.name if curve.shown else f"{curve.name}\nNot shown")
                item.setIcon(swatch_icon(color.name()))
                item.setForeground(self.palette().brush(
                    self.palette().ColorGroup.Active if curve.shown else self.palette().ColorGroup.Disabled,
                    self.palette().ColorRole.Text,
                ))
        if self._curves and (not self.chosen() or before != [curve.target for curve in self._curves]):
            self.choose(was)
        else:
            self._show()

    def _show(self) -> None:
        chosen = self.chosen()
        for box in (
            self.cmb_axis, self.btn_color, self.spin_opacity, self.chk_show, self.cmb_mode, self.btn_automatic, self.btn_default,
            self.chk_errors,
            *self.edits.values(),
        ):
            box.setEnabled(bool(chosen))
        style = chosen[0].style if chosen else ProfileCurveStyle().normalized()
        self.cmb_axis.setCurrentIndex(self.cmb_axis.findData(chosen[0].axis if chosen else "left"))
        color, fill = (QColor(display_color(one)).name() for one in (style.color, style.fill_color))
        with signals_blocked(self.spin_opacity, self.chk_show, self.spin_width, self.spin_marker, self.chk_fill, self.spin_fill, self.chk_errors):
            self.chk_errors.setChecked(style.error_bars.shown)
            self.spin_opacity.setValue(round(100 * style.opacity))
            self.chk_show.setChecked(bool(chosen) and chosen[0].shown)
            self.spin_width.setValue(style.width)
            self.spin_marker.setValue(style.symbol_size)
            self.chk_fill.setChecked(style.fill_enabled)
            self.spin_fill.setValue(round(100 * style.fill_opacity))
        for button, shown in ((self.btn_color, color), (self.btn_fill, fill)):
            button.setIcon(swatch_icon(shown))
            button.setText(shown)
        for box, value in ((self.cmb_mode, style.mode), (self.cmb_line, style.line_style), (self.cmb_marker, style.symbol)):
            if value != "none":  # (a marker is chosen for when there is one)
                box.setCurrentIndex(box.findData(value))
        for boxes, modes in (
            ((self.spin_width, self.cmb_line), WITH_LINE), ((self.spin_marker, self.cmb_marker), WITH_MARKER),
            ((self.chk_fill,), WITH_FILL),
        ):
            for box in boxes:
                box.setEnabled(bool(chosen) and style.mode in modes)
        for box in (self.btn_fill, self.spin_fill):
            box.setEnabled(self.chk_fill.isEnabled() and style.fill_enabled)
        self.btn_errors.setEnabled(bool(chosen) and style.error_bars.shown)
        if self._errors is not None and self._errors.isVisible():
            self._errors.refill()
        for name, edit in self.edits.items():
            if edit is not self._edited:
                edit.setText(compact_number(self._as_shown(name, chosen[0]) if chosen else 0.0))
                edit.setCursorPosition(0)
        self.hint.setText(
            f"{len(chosen)} curves: a change is for all of them. The boxes show the first." if len(chosen) > 1
            else "Drawn = multiplier × data + offset. The data stay as they are."
        )

    @staticmethod
    def _as_shown(name: str, curve: CurveOfGraph) -> float:
        """A part of a curve's place, an offset as its axis counts."""
        value = getattr(curve.style.place, name)
        return value * curve.scales[name.startswith("y")] if name.endswith("offset") else value

    # ............................................................ what is chosen
    def _change(self, change: Callable[[ProfileCurveStyle], ProfileCurveStyle]) -> None:
        self.change_each(lambda curve: change(curve.style))

    def change_each(self, change: Callable[[CurveOfGraph], ProfileCurveStyle]) -> None:
        self.graph.set_curve_styles({curve.target: change(curve) for curve in self.chosen()})

    def _show_toggled(self, shown: bool) -> None:
        self.graph.show_curves([curve.target for curve in self.chosen()], shown)

    def _errors_toggled(self, shown: bool) -> None:
        self._change(lambda style: replace(style, error_bars=replace(style.error_bars, shown=shown)))
        if shown and not any(curve.style.error_bars.along() for curve in self.chosen()):
            self._show_errors()  # (nothing was chosen yet)

    def _show_errors(self) -> None:
        if self._errors is None:
            self._errors = ErrorBarsDialog(self)
        self._errors.open()

    def _typed(self, name: str, text: str) -> None:
        self._edited = self.edits[name]
        value = parse_finite(text)
        if value is None:
            if text.strip():
                return  # what is no number changes nothing
            value = 0.0

        def placed(curve: CurveOfGraph) -> ProfileCurveStyle:
            scale = curve.scales[name.startswith("y")] if name.endswith("offset") else 1.0
            return replace(curve.style, place=replace(curve.style.place, **{name: value / scale}))

        self.change_each(placed)

    def _pick_color(self) -> None:
        self._pick("Color of the curve", "color", "opacity", lambda style, color: style.with_color(color))

    def _pick_fill(self) -> None:
        self._pick("Color of the fill", "fill_color", "fill_opacity", lambda style, color: replace(style, fill_color=color))

    def _pick(self, title: str, key: str, opacity: str, colored: Callable) -> None:
        style = self.chosen()[0].style
        start = picker_color(getattr(style, key), getattr(style, opacity))
        picked = QColorDialog.getColor(start, self, title, QColorDialog.ColorDialogOption.ShowAlphaChannel)
        if not picked.isValid():
            return
        color = None if picked.name() == start.name() else picked.name()  # (only the opacity)
        part = round(picked.alphaF(), 2)
        self._change(lambda one: replace(one if color is None else colored(one, color), **{opacity: part}))

    def _automatic(self) -> None:
        self.change_each(lambda curve: self.graph.usual_curve_style(curve.target))

    def _save_default(self) -> None:
        curve = self.chosen()[0]
        save_profile_curve_style(curve.style, own_color=self.graph.own_curve_color(curve.target))
