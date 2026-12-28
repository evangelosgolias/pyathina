from __future__ import annotations

from dataclasses import dataclass, replace
import json

import pyqtgraph as pg
from PyQt6.QtCore import QSettings, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from pyathina.theme import display_color
from pyathina.settings import app_settings, kept_or_usual


PROFILE_CURVE_STYLE_SETTINGS_KEY = "profiles/curve_style_default"

LINE_STYLE_LABELS = {
    "solid": "Solid",
    "dash": "Dashed",
    "dot": "Dotted",
    "dash_dot": "Dash-dot",
}
LINE_STYLE_QT = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
    "dash_dot": Qt.PenStyle.DashDotLine,
}
SYMBOL_LABELS = {
    "none": "None",
    "o": "Circle",
    "s": "Square",
    "t": "Triangle",
    "+": "Plus",
    "x": "Cross",
}


def _normalized_color(value: str, fallback: str) -> str:
    color = QColor(str(value))
    if not color.isValid():
        color = QColor(str(fallback))
    if not color.isValid():
        color = QColor("#000000")
    return color.name()


def _color_with_opacity(value: str, opacity: float) -> QColor:
    color = QColor(_normalized_color(value, "#000000"))
    color.setAlphaF(max(0.0, min(float(opacity), 1.0)))
    return color


def _full_brightness_picker_color(value: str) -> QColor:
    """Open the native color wheel visibly instead of at a black value."""
    color = QColor(_normalized_color(value, "#000000"))
    hue, saturation, _value, alpha = color.getHsv()
    color.setHsv(max(0, hue), saturation, 255, alpha)
    return color


@dataclass(frozen=True)
class ProfileCurveStyle:
    color: str = "#000000"
    width: float = 4.0
    line_style: str = "solid"
    opacity: float = 1.0
    symbol: str = "none"
    symbol_size: float = 7.0
    fill_enabled: bool = False
    fill_color: str = "#000000"
    fill_opacity: float = 0.18

    def normalized(self, *, default_color: str = "#000000") -> "ProfileCurveStyle":
        line_style = str(self.line_style)
        if line_style not in LINE_STYLE_QT:
            line_style = "solid"
        symbol = str(self.symbol)
        if symbol not in SYMBOL_LABELS:
            symbol = "none"
        return replace(
            self,
            color=_normalized_color(self.color, default_color),
            width=max(0.5, min(float(self.width), 12.0)),
            line_style=line_style,
            opacity=max(0.05, min(float(self.opacity), 1.0)),
            symbol=symbol,
            symbol_size=max(1.0, min(float(self.symbol_size), 32.0)),
            fill_color=_normalized_color(
                self.fill_color,
                self.color or default_color,
            ),
            fill_opacity=max(0.0, min(float(self.fill_opacity), 1.0)),
        )

    def with_color(self, color: str) -> "ProfileCurveStyle":
        normalized = _normalized_color(color, self.color)
        return replace(
            self,
            color=normalized,
            fill_color=normalized if not self.fill_enabled else self.fill_color,
        )

    def to_dict(self) -> dict:
        style = self.normalized(default_color=self.color)
        return {
            "color": style.color,
            "width": float(style.width),
            "line_style": style.line_style,
            "opacity": float(style.opacity),
            "symbol": style.symbol,
            "symbol_size": float(style.symbol_size),
            "fill_enabled": bool(style.fill_enabled),
            "fill_color": style.fill_color,
            "fill_opacity": float(style.fill_opacity),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict | None,
        *,
        default_color: str = "#000000",
    ) -> "ProfileCurveStyle":
        if not isinstance(payload, dict):
            return cls(color=_normalized_color(default_color, "#000000"))
        return cls(
            color=str(payload.get("color", default_color)),
            width=float(payload.get("width", 4.0)),
            line_style=str(payload.get("line_style", "solid")),
            opacity=float(payload.get("opacity", 1.0)),
            symbol=str(payload.get("symbol", "none")),
            symbol_size=float(payload.get("symbol_size", 7.0)),
            fill_enabled=bool(payload.get("fill_enabled", False)),
            fill_color=str(payload.get("fill_color", payload.get("color", default_color))),
            fill_opacity=float(payload.get("fill_opacity", 0.18)),
        ).normalized(default_color=default_color)


def stored_profile_curve_payload(*, settings: QSettings | None = None) -> dict:
    """The default curve style as stored: only the values set, so a
    default without a color leaves each curve its own color (the text
    color, or the color of a saved profile's mark)."""
    target = settings or app_settings()
    raw = target.value(PROFILE_CURVE_STYLE_SETTINGS_KEY, "")
    if isinstance(raw, dict):
        return dict(raw)
    try:
        payload = json.loads(str(raw)) if raw else {}
    except (TypeError, ValueError):
        payload = {}
    usual = ProfileCurveStyle().to_dict()
    return {
        key: value for key, value in (payload if isinstance(payload, dict) else {}).items()
        if key not in usual or kept_or_usual(value, usual[key]) == value
    }


def store_profile_curve_payload(
    payload: dict,
    *,
    settings: QSettings | None = None,
) -> None:
    """Keep ``payload`` as the default curve style; an empty one removes
    the default, so curves take athina's own again."""
    target = settings or app_settings()
    if payload:
        target.setValue(
            PROFILE_CURVE_STYLE_SETTINGS_KEY,
            json.dumps(payload, sort_keys=True),
        )
    else:
        target.remove(PROFILE_CURVE_STYLE_SETTINGS_KEY)
    target.sync()


def profile_curve_payload_is_default(payload: dict) -> bool:
    """Whether a stored default changes nothing: no color of its own and
    every other value athina's default."""
    if "color" in payload:
        return False
    defaults = ProfileCurveStyle().to_dict()
    for key, value in payload.items():
        if key == "fill_color":
            continue  # drawn only with fill on, which is checked here
        if key not in defaults or value != defaults[key]:
            return False
    return True


def load_profile_curve_style(
    *,
    default_color: str = "#000000",
    settings: QSettings | None = None,
) -> ProfileCurveStyle:
    payload = stored_profile_curve_payload(settings=settings)
    return ProfileCurveStyle.from_dict(payload, default_color=default_color)


def save_profile_curve_style(
    style: ProfileCurveStyle,
    *,
    own_color: str | None = None,
    settings: QSettings | None = None,
) -> None:
    """Keep ``style`` as the default. Its color is no part of it while the
    curve still has its own (``own_color``): a wider black curve would make
    every new one black."""
    payload = style.to_dict()
    if own_color is not None and payload["color"] == _normalized_color(own_color, ""):
        color = payload.pop("color")
        if payload["fill_color"] == color:
            del payload["fill_color"]
    store_profile_curve_payload(
        {} if profile_curve_payload_is_default(payload) else payload, settings=settings
    )


def profile_curve_pen(style: ProfileCurveStyle):
    normalized = style.normalized(default_color=style.color)
    return pg.mkPen(
        _color_with_opacity(display_color(normalized.color), normalized.opacity),
        width=float(normalized.width),
        style=LINE_STYLE_QT[normalized.line_style],
    )


def apply_profile_curve_style(curve, style: ProfileCurveStyle) -> None:
    normalized = style.normalized(default_color=style.color)
    pen = profile_curve_pen(normalized)
    curve.setPen(pen)
    symbol = None if normalized.symbol == "none" else normalized.symbol
    curve.setSymbol(symbol)
    curve.setSymbolSize(float(normalized.symbol_size))
    curve.setSymbolPen(pen)
    curve.setSymbolBrush(
        _color_with_opacity(display_color(normalized.color), normalized.opacity)
    )
    if normalized.fill_enabled:
        curve.setFillLevel(0.0)
        curve.setBrush(
            pg.mkBrush(
                _color_with_opacity(
                    display_color(normalized.fill_color),
                    normalized.fill_opacity,
                )
            )
        )
    else:
        curve.setFillLevel(None)
        curve.setBrush(None)


class ProfileStylePanel(QFrame):
    style_changed = pyqtSignal(str, object)
    default_requested = pyqtSignal(object)
    legend_toggled = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setWindowTitle("Profile style")
        self._targets: dict[str, dict] = {}
        self._updating = False
        self._current_style = ProfileCurveStyle()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        title = QLabel("Profile Style")
        title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)

        form = QFormLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)

        self.cmb_target = QComboBox()
        form.addRow("Target", self.cmb_target)

        self.chk_legend = QCheckBox("Show legend")
        self.chk_legend.setToolTip("Show or hide labels for all plotted profiles")
        form.addRow("Legend", self.chk_legend)

        color_row = QHBoxLayout()
        self.btn_color = QPushButton()
        self.btn_color.setFixedWidth(44)
        self.btn_color.setToolTip("Set curve color")
        color_row.addWidget(self.btn_color)
        color_row.addStretch()
        form.addRow("Color", color_row)

        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(0.5, 12.0)
        self.spin_width.setSingleStep(0.5)
        self.spin_width.setDecimals(1)
        self.spin_width.setSuffix(" px")
        form.addRow("Stroke", self.spin_width)

        self.cmb_line_style = QComboBox()
        for value, label in LINE_STYLE_LABELS.items():
            self.cmb_line_style.addItem(label, value)
        form.addRow("Line", self.cmb_line_style)

        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(5, 100)
        form.addRow("Opacity", self.slider_opacity)

        self.cmb_symbol = QComboBox()
        for value, label in SYMBOL_LABELS.items():
            self.cmb_symbol.addItem(label, value)
        form.addRow("Marker", self.cmb_symbol)

        self.spin_symbol_size = QDoubleSpinBox()
        self.spin_symbol_size.setRange(1.0, 32.0)
        self.spin_symbol_size.setSingleStep(1.0)
        self.spin_symbol_size.setDecimals(1)
        self.spin_symbol_size.setSuffix(" px")
        form.addRow("Marker size", self.spin_symbol_size)

        self.chk_fill = QCheckBox("Fill to zero")
        form.addRow("", self.chk_fill)

        fill_color_row = QHBoxLayout()
        self.btn_fill_color = QPushButton()
        self.btn_fill_color.setFixedWidth(44)
        self.btn_fill_color.setToolTip("Set fill color")
        fill_color_row.addWidget(self.btn_fill_color)
        fill_color_row.addStretch()
        form.addRow("Fill color", fill_color_row)

        self.spin_fill_opacity = QSpinBox()
        self.spin_fill_opacity.setRange(0, 100)
        self.spin_fill_opacity.setSuffix(" %")
        form.addRow("Fill alpha", self.spin_fill_opacity)

        layout.addLayout(form)

        buttons = QDialogButtonBox()
        self.btn_reset = buttons.addButton(
            "Reset",
            QDialogButtonBox.ButtonRole.ResetRole,
        )
        self.btn_default = buttons.addButton(
            "Save default",
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        self.btn_close = buttons.addButton(
            "Close",
            QDialogButtonBox.ButtonRole.RejectRole,
        )
        layout.addWidget(buttons)

        self.cmb_target.currentIndexChanged.connect(self._target_changed)
        self.chk_legend.toggled.connect(self._legend_toggled)
        self.btn_color.clicked.connect(self._choose_color)
        self.btn_fill_color.clicked.connect(self._choose_fill_color)
        self.spin_width.valueChanged.connect(self._emit_current_style)
        self.cmb_line_style.currentIndexChanged.connect(self._emit_current_style)
        self.slider_opacity.valueChanged.connect(self._emit_current_style)
        self.cmb_symbol.currentIndexChanged.connect(self._emit_current_style)
        self.spin_symbol_size.valueChanged.connect(self._emit_current_style)
        self.chk_fill.toggled.connect(self._fill_toggled)
        self.spin_fill_opacity.valueChanged.connect(self._emit_current_style)
        self.btn_reset.clicked.connect(self._reset_current_style)
        self.btn_default.clicked.connect(self._save_current_as_default)
        self.btn_close.clicked.connect(self.hide)

    def set_targets(
        self,
        targets: list[dict],
        *,
        current_id: str | None = None,
    ) -> None:
        previous = current_id or str(self.cmb_target.currentData() or "")
        self._targets = {str(target["id"]): dict(target) for target in targets}
        self._updating = True
        try:
            self.cmb_target.clear()
            for target in targets:
                self.cmb_target.addItem(str(target["label"]), str(target["id"]))
            index = self.cmb_target.findData(previous)
            self.cmb_target.setCurrentIndex(max(0, index))
        finally:
            self._updating = False
        self._target_changed()

    def set_legend_state(self, checked: bool) -> None:
        self._updating = True
        try:
            self.chk_legend.setChecked(bool(checked))
        finally:
            self._updating = False

    def _target_id(self) -> str:
        return str(self.cmb_target.currentData() or "")

    def _target_entry(self) -> dict | None:
        return self._targets.get(self._target_id())

    def _target_changed(self) -> None:
        if self._updating:
            return
        entry = self._target_entry()
        if entry is None:
            return
        self._set_style(ProfileCurveStyle.from_dict(entry.get("style")))

    def _set_style(self, style: ProfileCurveStyle) -> None:
        self._current_style = style.normalized(default_color=style.color)
        self._updating = True
        try:
            self.spin_width.setValue(float(self._current_style.width))
            index = self.cmb_line_style.findData(self._current_style.line_style)
            self.cmb_line_style.setCurrentIndex(max(0, index))
            self.slider_opacity.setValue(int(round(self._current_style.opacity * 100)))
            index = self.cmb_symbol.findData(self._current_style.symbol)
            self.cmb_symbol.setCurrentIndex(max(0, index))
            self.spin_symbol_size.setValue(float(self._current_style.symbol_size))
            self.chk_fill.setChecked(bool(self._current_style.fill_enabled))
            self.spin_fill_opacity.setValue(
                int(round(self._current_style.fill_opacity * 100))
            )
            self._update_color_button(self.btn_color, self._current_style.color)
            self._update_color_button(
                self.btn_fill_color,
                self._current_style.fill_color,
            )
            self._update_fill_controls()
        finally:
            self._updating = False

    def _style_from_controls(self) -> ProfileCurveStyle:
        return ProfileCurveStyle(
            color=self._current_style.color,
            width=float(self.spin_width.value()),
            line_style=str(self.cmb_line_style.currentData() or "solid"),
            opacity=float(self.slider_opacity.value()) / 100.0,
            symbol=str(self.cmb_symbol.currentData() or "none"),
            symbol_size=float(self.spin_symbol_size.value()),
            fill_enabled=bool(self.chk_fill.isChecked()),
            fill_color=self._current_style.fill_color,
            fill_opacity=float(self.spin_fill_opacity.value()) / 100.0,
        ).normalized(default_color=self._current_style.color)

    def _emit_current_style(self, *_args) -> None:
        if self._updating:
            return
        target_id = self._target_id()
        if not target_id:
            return
        style = self._style_from_controls()
        self._current_style = style
        if target_id in self._targets:
            self._targets[target_id]["style"] = style.to_dict()
        self.style_changed.emit(target_id, style)

    def _legend_toggled(self, checked: bool) -> None:
        if self._updating:
            return
        self.legend_toggled.emit(bool(checked))

    def _fill_toggled(self, *_args) -> None:
        self._update_fill_controls()
        self._emit_current_style()

    def _update_fill_controls(self) -> None:
        enabled = bool(self.chk_fill.isChecked())
        self.btn_fill_color.setEnabled(enabled)
        self.spin_fill_opacity.setEnabled(enabled)

    def _choose_color(self) -> None:
        color = QColorDialog.getColor(
            _full_brightness_picker_color(self._current_style.color),
            self,
            "Curve color",
        )
        if not color.isValid():
            return
        self._current_style = self._current_style.with_color(color.name())
        self._update_color_button(self.btn_color, self._current_style.color)
        self._emit_current_style()

    def _choose_fill_color(self) -> None:
        color = QColorDialog.getColor(
            _full_brightness_picker_color(self._current_style.fill_color),
            self,
            "Fill color",
        )
        if not color.isValid():
            return
        self._current_style = replace(
            self._current_style,
            fill_color=color.name(),
        )
        self._update_color_button(self.btn_fill_color, self._current_style.fill_color)
        self._emit_current_style()

    def _reset_current_style(self) -> None:
        entry = self._target_entry()
        if entry is None:
            return
        style = ProfileCurveStyle.from_dict(entry.get("default_style"))
        self._set_style(style)
        self._emit_current_style()

    def _save_current_as_default(self) -> None:
        style = self._style_from_controls()
        entry = self._target_entry() or {}
        save_profile_curve_style(style, own_color=entry.get("own_color"))
        self.default_requested.emit(style)

    def _update_color_button(self, button: QPushButton, color: str) -> None:
        color_name = _normalized_color(color, "#000000")
        button.setStyleSheet(
            "QPushButton {"
            f"background-color: {color_name};"
            "border: 1px solid #777;"
            "min-height: 18px;"
            "}"
        )
