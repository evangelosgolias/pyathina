"""How a curve of a graph is drawn: the one record that windows, experiments,
saved graphs and figures share (the Curves window sets it, and
:mod:`pyathina.curve_drawing` draws it)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import json
import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor

from pyathina.error_bars import NO_ERROR_BARS, ErrorBars
from pyathina.formatting import parse_finite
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

# As Igor calls them.
MODE_LABELS = {
    "lines": "Lines between points",
    "sticks": "Sticks to zero",
    "markers": "Markers",
    "both": "Lines and markers",
    "bars": "Bars",
}


def _number(value, usual: float = 0.0) -> float:
    found = parse_finite(str(value))
    return usual if found is None else float(found)


@dataclass(frozen=True)
class CurvePlace:
    """Where a curve is drawn: multiplier × data + offset, along x and y. The
    data stay as they are, and so do all numbers that are read of them."""

    x_offset: float = 0.0
    y_offset: float = 0.0
    x_multiplier: float = 1.0
    y_multiplier: float = 1.0

    def normalized(self) -> CurvePlace:
        """A multiplier of 0 is none, as in Igor."""
        return CurvePlace(
            _number(self.x_offset), _number(self.y_offset),
            _number(self.x_multiplier) or 1.0, _number(self.y_multiplier) or 1.0,
        )

    def on_axes(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Where the axes have the x and y of the data."""
        return (
            self.x_multiplier * np.asarray(x) + self.x_offset,
            self.y_multiplier * np.asarray(y) + self.y_offset,
        )

    def data_x(self, x):
        """The x of the data that is drawn at ``x``."""
        return (np.asarray(x) - self.x_offset) / self.x_multiplier


AS_IT_IS = CurvePlace()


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


def picker_color(value: str, opacity: float) -> QColor:
    """A color for a color dialog to begin with. The Mac's color wheel is all
    black at a black one."""
    color = _color_with_opacity(value, opacity)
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
    mode: str = ""  # one of MODE_LABELS; "": by the symbol, as before 1.83
    axis: str = ""  # "left", "right" or where the curve usually is
    place: CurvePlace = AS_IT_IS
    layer: int = 0  # the higher is drawn over the others; of one layer, the later in the graph
    error_bars: ErrorBars = NO_ERROR_BARS

    def normalized(self, *, default_color: str = "#000000") -> "ProfileCurveStyle":
        line_style = str(self.line_style)
        if line_style not in LINE_STYLE_QT:
            line_style = "solid"
        symbol = str(self.symbol)
        if symbol not in SYMBOL_LABELS:
            symbol = "none"
        mode = str(self.mode)
        if mode in ("sticks", "bars"):
            symbol = "none"
        elif mode == "markers":
            symbol = "o" if symbol == "none" else symbol
        else:
            mode = "lines" if symbol == "none" else "both"
        return replace(
            self,
            mode=mode,
            axis=self.axis if self.axis in ("left", "right") else "",
            place=self.place.normalized(),
            layer=int(_number(self.layer)),
            error_bars=self.error_bars.normalized(),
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

    def with_mode(self, mode: str) -> ProfileCurveStyle:
        """``mode``: one of :data:`MODE_LABELS`."""
        symbol = "o" if mode in ("markers", "both") and self.symbol == "none" else self.symbol
        return replace(self, mode=mode, symbol="none" if mode == "lines" else symbol).normalized(default_color=self.color)

    def at_place_of(self, other: ProfileCurveStyle) -> ProfileCurveStyle:
        """This look, with what belongs to the ``other`` curve and to no look:
        its axis, its place, its layer and its error bars."""
        return replace(self, axis=other.axis, place=other.place, layer=other.layer, error_bars=other.error_bars)

    def on_scaled_axes(self, x_scale: float, y_scale: float) -> ProfileCurveStyle:
        """For the same curve with its x and y multiplied by these: what is
        a distance along them goes with them."""
        place, bars = self.place, self.error_bars
        scaled = {
            name: replace(errors, value=errors.value * scale)
            for name, errors, scale in (("x", bars.x, x_scale), ("y", bars.y, y_scale)) if errors.kind == "constant"
        }
        return replace(
            self, place=replace(place, x_offset=place.x_offset * x_scale, y_offset=place.y_offset * y_scale),
            error_bars=replace(bars, **scaled),
        )

    def to_dict(self) -> dict:
        """As plain values. What is new since 1.82 only where it is used: a
        graph without it is the same record in both."""
        style = self.normalized(default_color=self.color)
        later = {}
        if style.mode in ("markers", "sticks", "bars"):
            later["mode"] = style.mode
        if style.axis:
            later["axis"] = style.axis
        if style.place != AS_IT_IS:
            later["place"] = asdict(style.place)
        if style.layer:
            later["layer"] = style.layer
        if style.error_bars != NO_ERROR_BARS:
            later["error_bars"] = style.error_bars.to_dict()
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
            **later,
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
        place = payload.get("place")
        place = place if isinstance(place, dict) else {}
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
            mode=str(payload.get("mode", "")),
            axis=str(payload.get("axis", "")),
            layer=payload.get("layer", 0),
            error_bars=ErrorBars.from_dict(payload.get("error_bars")),
            place=CurvePlace(**{one.name: place[one.name] for one in fields(CurvePlace) if one.name in place}),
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
    payload = style.at_place_of(ProfileCurveStyle()).to_dict()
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
    if hasattr(curve, "set_drawing"):  # (pyathina.curve_drawing; the curves of other windows are lines)
        curve.set_drawing(normalized)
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
