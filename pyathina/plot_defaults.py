"""Defaults for new graphs, from Preferences > Plots.

The main window sets them at startup and when the preferences change; a
graph reads them when it is made, so open graphs keep their own settings.
The default curve style is kept with the curve styles
(:mod:`pyathina.profile_style`), where Style > Save default also puts it.
"""

from __future__ import annotations

from dataclasses import dataclass

GRID_ALPHA = 0.25


@dataclass(frozen=True)
class PlotDefaults:
    grid: bool = False  # ticks inside
    legend: bool = False  # shown once a graph has more than one curve
    point_trace: bool = True
    line_profile_width: int = 1  # line, XPS and plane profiles, in pixels


_current = PlotDefaults()


def plot_defaults() -> PlotDefaults:
    """The defaults new graphs take now."""
    return _current


def set_plot_defaults(preferences) -> PlotDefaults:
    """Take the plot settings of ``preferences`` (a Preferences)."""
    global _current
    _current = PlotDefaults(
        grid=bool(preferences.grid_lines),
        legend=bool(preferences.plot_legend),
        point_trace=bool(preferences.point_trace),
        line_profile_width=max(1, int(preferences.line_profile_width)),
    )
    return _current


def show_grid(plot, *, alpha: float = GRID_ALPHA) -> None:
    """Grid lines on a new graph (a PlotWidget or PlotItem), or ticks inside,
    as the defaults say."""
    shown = _current.grid
    plot.showGrid(x=shown, y=shown, alpha=alpha)
