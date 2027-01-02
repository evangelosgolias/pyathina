"""The error bars of a curve: the record of what was chosen for them, and how
long they are.

Errors are of the data, as in Igor: a curve that is multiplied has them
multiplied with it. Windows, files and the figure page share this.
:mod:`pyathina.curve_drawing` draws them, :mod:`pyathina.error_bars_dialog`
sets them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np
from PyQt6.QtGui import QColor

from pyathina.formatting import parse_finite

KINDS = {
    "none": "None", "percent": "% of value", "sqrt": "Square root of value", "constant": "Constant",
    "dataset": "Dataset +/−",
}
SAME = "same"  # in place of the dataset of the minus errors: those of plus
SHADE = 0.3  # the opacity of a shading whose color nobody chose


def _at_least_zero(value, usual: float, most: float = np.inf) -> float:
    found = parse_finite(str(value))
    return usual if found is None else min(abs(float(found)), most)


@dataclass(frozen=True)
class AxisErrors:
    """Along x or along y."""

    kind: str = "none"  # one of KINDS
    value: float = 0.0  # the percent, or the constant
    plus: str = ""  # the dataset of the errors; "": no bars on this side
    minus: str = SAME

    def normalized(self) -> AxisErrors:
        return AxisErrors(
            self.kind if self.kind in KINDS else "none", _at_least_zero(self.value, 0.0), str(self.plus), str(self.minus),
        )

    def datasets(self) -> tuple[str, str]:
        """Of the minus and of the plus errors; "": there are none."""
        return (self.plus if self.minus == SAME else self.minus), self.plus

    def used(self) -> list[str]:
        """The datasets that it takes its errors from."""
        return [item_id for item_id in dict.fromkeys(self.datasets()) if item_id] if self.kind == "dataset" else []

    def lengths(self, values: np.ndarray, given: tuple) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The minus and the plus errors of ``values``; None: no bars on that
        side. ``given``: the values of :meth:`datasets`."""
        values = np.asarray(values, dtype=np.float64)
        if self.kind == "dataset":
            return tuple(
                None if errors is None or np.shape(errors) != values.shape else np.asarray(errors, dtype=np.float64)
                for errors in given
            )
        if self.kind == "percent":
            errors = np.abs(values) * self.value / 100.0
        elif self.kind == "sqrt":  # (of counts: less than none has no error)
            errors = np.sqrt(np.where(values >= 0.0, values, np.nan))
        elif self.kind == "constant":
            errors = np.full(values.shape, self.value)
        else:
            return None, None
        return errors, errors


@dataclass(frozen=True)
class ErrorBars:
    shown: bool = False
    x: AxisErrors = AxisErrors()
    y: AxisErrors = AxisErrors()
    shading: bool = False  # in place of the bars along y
    cap_width: float = 7.0  # in pixels, as the lines
    cap_thickness: float = 1.0
    bar_thickness: float = 1.0
    color: str = ""  # "": that of the curve
    opacity: float = 1.0

    def normalized(self) -> ErrorBars:
        color = QColor(str(self.color)) if self.color else QColor()
        return replace(
            self, shown=bool(self.shown), x=self.x.normalized(), y=self.y.normalized(), shading=bool(self.shading),
            cap_width=_at_least_zero(self.cap_width, 7.0, 64.0), cap_thickness=_at_least_zero(self.cap_thickness, 1.0, 12.0),
            bar_thickness=_at_least_zero(self.bar_thickness, 1.0, 12.0),
            color=color.name() if color.isValid() else "", opacity=_at_least_zero(self.opacity, 1.0, 1.0),
        )

    def along(self) -> dict[str, AxisErrors]:
        """What there is to draw, by the axis."""
        return {name: errors for name, errors in (("x", self.x), ("y", self.y)) if self.shown and errors.kind != "none"}

    def drawn_color(self, color: str, opacity: float) -> tuple[str, float]:
        """Where the curve has this color and opacity."""
        if self.color:
            return self.color, self.opacity
        return color, SHADE if self.shading else opacity

    def to_dict(self) -> dict:
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, payload) -> ErrorBars:
        if not isinstance(payload, dict):
            return NO_ERROR_BARS
        found = {one.name: payload[one.name] for one in fields(cls) if one.name in payload}
        for axis in ("x", "y"):
            own = found.get(axis)
            own = own if isinstance(own, dict) else {}
            found[axis] = AxisErrors(**{one.name: own[one.name] for one in fields(AxisErrors) if one.name in own})
        return cls(**found).normalized()


NO_ERROR_BARS = ErrorBars()


@dataclass
class ErrorEnds:
    """Where the bars of a curve end, as its axes count, a pair (of the minus
    and of the plus errors) for each axis that has bars. None: no bars there."""

    x: np.ndarray
    y: np.ndarray
    along_x: tuple | None = None
    along_y: tuple | None = None


def error_ends(bars: ErrorBars, x, y, drawn_y, place, given: dict[str, tuple]) -> ErrorEnds:
    """``x``, ``y``: the data; ``drawn_y``: what is drawn of them without their
    place (their mean subtracted), ``place``: a
    :class:`pyathina.profile_style.CurvePlace`; ``given``: the values of the
    datasets with errors, by the axis."""
    x, y = (np.asarray(values, dtype=np.float64) for values in (x, y))
    base = {"x": x, "y": np.asarray(drawn_y, dtype=np.float64)}
    found = ErrorEnds(*place.on_axes(base["x"], base["y"]))
    for axis, errors in bars.along().items():
        lengths = errors.lengths({"x": x, "y": y}[axis], given.get(axis, (None, None)))
        ends = []
        for sign, length in zip((-1.0, 1.0), lengths):
            moved = {**base, axis: base[axis] + sign * length} if length is not None else None
            ends.append(None if moved is None else place.on_axes(moved["x"], moved["y"])[axis == "y"])
        if any(one is not None for one in ends):
            setattr(found, f"along_{axis}", tuple(ends))
    return found
