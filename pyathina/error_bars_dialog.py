"""The options of the error bars, a window of the Curves window and for the
curves that are selected there. The record that it sets is
:class:`pyathina.error_bars.ErrorBars`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from pyathina.axis_dialog import open_beside, row
from pyathina.drawing_palette import swatch_icon
from pyathina.error_bars import KINDS, SAME, AxisErrors, ErrorBars
from pyathina.formatting import compact_number, parse_finite
from pyathina.graph_dialogs import _GoesWith
from pyathina.profile_style import picker_color
from pyathina.qt_signals import signals_blocked
from pyathina.theme import display_color, set_button_role, set_label_role

AXES = ("y", "x")
SIZES = {
    "cap_width": ("Cap width", 64.0), "cap_thickness": ("Cap thickness", 12.0), "bar_thickness": ("Bar thickness", 12.0),
}


class ErrorBarsDialog(QDialog):
    """``curves``: the Curves window, which says for which curves and changes
    them."""

    def __init__(self, curves) -> None:
        super().__init__(curves)
        self.setWindowTitle("Error Bars")
        self.curves = curves
        self._edited: QLineEdit | None = None  # the box that is being typed in
        self.kinds: dict[str, QComboBox] = {}
        self.values: dict[str, QLineEdit] = {}
        self.datasets: dict[tuple[str, str], QComboBox] = {}
        for axis in AXES:
            self._make_axis(axis)
        self._make_looks()
        self._lay_out()
        _GoesWith(self, curves, self.close)

    # ............................................................ the parts
    def _make_axis(self, axis: str) -> None:
        kind, value = QComboBox(), QLineEdit()
        for key, text in KINDS.items():
            kind.addItem(text, key)
        kind.setItemData(
            list(KINDS).index("sqrt"), "For counts: the error of 100 is 10.", Qt.ItemDataRole.ToolTipRole,
        )
        kind.setAccessibleName(f"{axis.upper()} error bars")
        kind.activated.connect(lambda _index: self._change_axis(axis, kind=kind.currentData()))
        value.setFixedWidth(80)
        value.setAccessibleName(f"{axis.upper()} error")
        value.textEdited.connect(lambda text: self._typed(axis, text))
        value.editingFinished.connect(self._left_box)
        self.kinds[axis], self.values[axis] = kind, value
        for side, tip in (("plus", "The dataset with the errors upwards or to the right"), ("minus", "Downwards or to the left")):
            box = QComboBox()
            box.setAccessibleName(f"{axis.upper()} errors, {side}")
            box.setToolTip(tip)
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(12)
            box.activated.connect(
                lambda _index, side=side, box=box: self._change_axis(axis, **{side: box.currentData()})
            )
            self.datasets[axis, side] = box

    def _make_looks(self) -> None:
        self.chk_shading = QCheckBox("Shading instead of bars (Y)")
        self.chk_shading.toggled.connect(lambda on: self._change(lambda bars: replace(bars, shading=on)))
        self.sizes: dict[str, QDoubleSpinBox] = {}
        for key, (name, most) in SIZES.items():
            box = self.sizes[key] = QDoubleSpinBox()
            box.setRange(0.0, most)
            box.setSingleStep(1.0 if key == "cap_width" else 0.5)
            box.setDecimals(1)
            box.setSuffix(" px")
            box.setAccessibleName(name)
            box.valueChanged.connect(lambda size, key=key: self._change(lambda bars: replace(bars, **{key: size})))
        self.btn_color, self.btn_automatic = QPushButton(), QPushButton("Automatic")
        set_button_role(self.btn_color, "neutral", padding="2px 6px")
        self.btn_color.setAccessibleName("Color of the error bars")
        self.btn_color.setToolTip("With its opacity")
        self.btn_color.clicked.connect(self._pick_color)
        self.btn_automatic.setToolTip("The color of the curve; a shading has 30 % opacity.")
        self.btn_automatic.clicked.connect(lambda: self._change(lambda bars: replace(bars, color="", opacity=1.0)))
        self.hint = QLabel()
        set_label_role(self.hint, "hint")
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        for button in (self.btn_color, self.btn_automatic):
            button.setAutoDefault(False)
        self.btn_close.setDefault(True)

    def _lay_out(self) -> None:
        form = QFormLayout()
        self.units = {}
        for axis in AXES:
            self.units[axis] = QLabel()
            form.addRow(f"{axis.upper()} error bars", row(self.kinds[axis], self.values[axis], self.units[axis]))
            form.addRow("", row("+", self.datasets[axis, "plus"], "−", self.datasets[axis, "minus"]))
        form.addRow("", self.chk_shading)
        for key, (name, _most) in SIZES.items():
            form.addRow(name, row(self.sizes[key]))
        form.addRow("Color", row(self.btn_color, self.btn_automatic))
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.hint)
        layout.addLayout(buttons)

    def open(self) -> None:
        self.refill()
        open_beside(self, self.curves)

    # ............................................................ what is shown
    def refill(self) -> None:
        """Of the first of the curves selected, but not the box that is being
        typed in."""
        chosen = self.curves.chosen()
        self.setEnabled(bool(chosen))
        if not chosen:
            return
        first, bars = chosen[0], chosen[0].style.error_bars
        for axis, errors in (("y", bars.y), ("x", bars.x)):
            self._show_axis(axis, errors, first)
        with signals_blocked(self.chk_shading, *self.sizes.values()):
            self.chk_shading.setChecked(bars.shading)
            for key, box in self.sizes.items():
                box.setValue(getattr(bars, key))
        color, opacity = bars.drawn_color(first.style.color, first.style.opacity)
        self.btn_color.setIcon(swatch_icon(display_color(color)))
        self.btn_color.setText(f"{display_color(color)}, {round(100 * opacity)} %")
        self.btn_automatic.setEnabled(bool(bars.color))
        needed = "dataset" in (bars.x.kind, bars.y.kind) and not self.curves.graph.error_datasets(first.target)
        self.hint.setText(
            f"No 1D dataset has the {self.curves.graph.points_of(first.target)} points of this curve." if needed
            else "Errors are of the data. A multiplier of the curve multiplies them, too."
        )

    def _show_axis(self, axis: str, errors: AxisErrors, curve) -> None:
        kind, value = self.kinds[axis], self.values[axis]
        kind.setCurrentIndex(kind.findData(errors.kind))
        typed = errors.kind in ("percent", "constant")
        value.setEnabled(typed)
        if value is not self._edited:
            value.setText(compact_number(errors.value * self._scale(axis, errors.kind, curve)) if typed else "")
            value.setCursorPosition(0)
        self.units[axis].setText("%" if errors.kind == "percent" else "")
        offered = self.curves.graph.error_datasets(curve.target) if errors.kind == "dataset" else []
        for side, first in (("plus", [("", "None")]), ("minus", [(SAME, "Same as plus"), ("", "None")])):
            box, chosen = self.datasets[axis, side], getattr(errors, side)
            entries = [*first, *offered]
            if chosen not in [item_id for item_id, _name in entries]:
                entries.append((chosen, "(does not fit any more)"))
            with signals_blocked(box):
                box.clear()
                for item_id, name in entries:
                    box.addItem(name, item_id)
                box.setCurrentIndex(box.findData(chosen))
            box.setEnabled(errors.kind == "dataset")

    @staticmethod
    def _scale(axis: str, kind: str, curve) -> float:
        """A constant is shown and typed as the axis counts."""
        return abs(curve.scales[axis == "y"]) if kind == "constant" else 1.0

    # ............................................................ what is chosen
    def _change(self, change: Callable[[ErrorBars], ErrorBars]) -> None:
        self.curves.change_each(lambda curve: replace(curve.style, error_bars=change(curve.style.error_bars)))

    def _change_axis(self, axis: str, **changes) -> None:
        self._change(lambda bars: replace(bars, **{axis: replace(getattr(bars, axis), **changes)}))

    def _typed(self, axis: str, text: str) -> None:
        self._edited = self.values[axis]
        value = parse_finite(text)
        if value is None:
            if text.strip():
                return  # what is no number changes nothing
            value = 0.0

        def changed(curve):
            errors = getattr(curve.style.error_bars, axis)
            errors = replace(errors, value=value / self._scale(axis, errors.kind, curve))
            return replace(curve.style, error_bars=replace(curve.style.error_bars, **{axis: errors}))

        self.curves.change_each(changed)

    def _left_box(self) -> None:
        self._edited = None
        self.refill()

    def _pick_color(self) -> None:
        first = self.curves.chosen()[0].style
        color, opacity = first.error_bars.drawn_color(first.color, first.opacity)
        picked = QColorDialog.getColor(
            picker_color(color, opacity), self, "Color of the error bars", QColorDialog.ColorDialogOption.ShowAlphaChannel
        )
        if picked.isValid():
            self._change(lambda bars: replace(bars, color=picked.name(), opacity=round(picked.alphaF(), 2)))
