"""Error bars and error band in the windows that show the fit of one pixel
(**Inspect XMLD Fit**, **Inspect Moment Maps**). The bars are the scatter of the
points about the fit, the band is the standard error of the fitted curve. One
of the two at a time, or none."""

from __future__ import annotations

import numpy as np

from pyathina.curve_drawing import ProfileCurve
from pyathina.error_bars import AxisErrors, ErrorBars
from pyathina.profile_style import ProfileCurveStyle
from pyathina.toolbar import ToolButton

NONE = np.zeros(0)


class FitErrors:
    """The two buttons, and the errors on the points and on the curve."""

    def __init__(self, points: ProfileCurve, curve: ProfileCurve, colors: tuple[str, str], changed=None) -> None:
        self.btn_bars = ToolButton(
            "Error bars", "error-bars", checkable=True,
            tooltip="Show how far the points scatter about the fit (one standard deviation)",
        )
        self.btn_band = ToolButton(
            "Error band", "error-band", checkable=True,
            tooltip="Show how well the fitted curve is known (one standard error)",
        )
        self._changed = changed
        self._parts = []  # (button, curve, the style with its errors)
        for button, item, color, shading in (
            (self.btn_bars, points, colors[0], False), (self.btn_band, curve, colors[1], True),
        ):
            errors = ErrorBars(y=AxisErrors("dataset"), shading=shading)
            self._parts.append((button, item, ProfileCurveStyle(color=color, mode="lines" if shading else "markers", error_bars=errors)))
        self.take(NONE, NONE)
        self.btn_bars.toggled.connect(lambda on: self._toggled(self.btn_band, on))
        self.btn_band.toggled.connect(lambda on: self._toggled(self.btn_bars, on))

    def _toggled(self, other: ToolButton, on: bool) -> None:
        if on:
            other.setChecked(False)
        self._draw()
        if self._changed is not None:
            self._changed()

    def wanted(self) -> bool:
        return self.btn_bars.isChecked() or self.btn_band.isChecked()

    def take(self, scatter: np.ndarray, of_curve: np.ndarray) -> None:
        """The errors of the points and of the curve that are shown, one for
        each of their values; empty: there are none."""
        self._lengths = scatter, of_curve
        self._draw()

    def _draw(self) -> None:
        for (button, item, style), lengths in zip(self._parts, self._lengths):
            shown = ErrorBars(shown=button.isChecked(), y=style.error_bars.y, shading=style.error_bars.shading)
            item.set_drawing(ProfileCurveStyle(color=style.color, mode=style.mode, error_bars=shown))
            item.set_errors_given({"y": (lengths, lengths)})
