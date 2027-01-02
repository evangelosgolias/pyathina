"""Show as ▸ of a graph's right-click menu, on its curves.

pyqtgraph draws the Fourier transform, the slope, the signal along x or the
signal without its mean in place of a curve's own numbers. Here is what that
makes of the numbers of a graph, and what pyqtgraph got wrong of it: the
transform of points in falling order, a slope of the transform, the mean of a
curve with a missing point, Clip to View where x does not rise, and the last
points, missing points and log axes under Downsample (which graphs saved
before 1.83 can have on).
"""

from __future__ import annotations

import re

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.PlotDataItem import PlotDataset

from pyathina import info_cursor
from pyathina.models import runs_one_way
from pyathina.profile_style import AS_IT_IS
from pyathina.ui_features import say_in_window

NOT_OWN_X = (
    "The graph shows no distances now: right-click it, choose Show as > Data, then {again}."
)
NO_TRANSFORM = "No Fourier transform of a curve whose x turns back or does not change."
# In pyqtgraph's words: the boxes of its menu, which nobody sees, and the modes of a curve.
_BOXES = {
    "subtractMeanMode": "subtractMeanCheck",
    "fftMode": "fftCheck",
    "derivativeMode": "derivativeCheck",
    "phasemapMode": "phasemapCheck",
}


# The entries of Show as ▸ that are one or the other, by the mode of each.
SHOWN_AS = {
    "Data": None, "Derivative": "derivativeMode", "Fourier Transform (FFT)": "fftMode", "Y Against Y′": "phasemapMode",
}


class GuideLine(pg.PlotDataItem):
    """A line of Measure: it is between two places of the graph, whatever Show
    as makes of the curves. The Fourier transform of an upright one, with
    no length along x, was an error at every cursor set."""

    not_a_curve = True  # no numbers for a file

    def _leave(self, _state) -> None:
        pass

    setFftMode = setDerivativeMode = setPhasemapMode = setSubtractMeanMode = _leave


def boxes(plot) -> dict:
    """The boxes of the menu by the mode they set. (pyqtgraph 0.13 is allowed
    too, and its first releases have no Subtract Mean.)"""
    found = {mode: getattr(plot.ctrl, box, None) for mode, box in _BOXES.items()}
    return {mode: box for mode, box in found.items() if box is not None}


def modes_on(plot) -> dict[str, bool]:
    ticked = {mode: box.isChecked() for mode, box in boxes(plot).items()}
    return {mode: ticked.get(mode, False) for mode in _BOXES}


def shown_as(plot) -> list[str]:
    """What is drawn of the curves, of :data:`SHOWN_AS`: one of them, or the two
    of a graph saved before 1.83."""
    on = modes_on(plot)
    return [name for name, mode in SHOWN_AS.items() if on.get(mode)] or ["Data"]


def show_as(plot, name: str) -> None:
    """``name``: of :data:`SHOWN_AS`."""
    there = boxes(plot)
    for mode in SHOWN_AS.values():
        if mode in there:
            there[mode].setChecked(mode == SHOWN_AS[name])


def shows_own_x(plot) -> bool:
    """Whether the x axis counts what the curves have along x, and not
    frequencies or the signal."""
    modes = modes_on(plot)
    return not (modes["fftMode"] or modes["phasemapMode"])


def _name_and_unit(title: str) -> tuple[str, str]:
    """"Photon energy" and "eV" of "Photon energy (eV)"."""
    found = re.fullmatch(r"(.*\S)\s*\(([^()]*)\)", title.strip())
    return (found.group(1), found.group(2).strip()) if found else (title.strip(), "")


def names_of_options(options, bottom: str, left: str) -> dict[str, str | None]:
    """The titles of a graph's axes when its right-click menu shows other
    numbers than the curves': their derivative, their Fourier transform or the
    one against the other. ``bottom``, ``left``: the titles of the curves'
    own. None: nobody can say (the derivative of a transform)."""
    (x, x_unit), (y, y_unit) = _name_and_unit(bottom), _name_and_unit(left)
    per_x = x_unit[2:] if x_unit.startswith("1/") else f"1/({x_unit})" if re.search(r"[\s/]", x_unit) else f"1/{x_unit}"

    def titled(text: str, unit: str) -> str:
        return f"{text} ({unit})" if unit else text

    steepness = titled(f"d({y})/d({x})", per_x if x_unit and not y_unit else f"{y_unit}/{x_unit}" if x_unit else y_unit)
    names: dict[str, str | None] = {}
    if "phasemapCheck" in options:  # (it goes before the others)
        names = {"bottom": left, "left": steepness}
    elif "fftCheck" in options and "derivativeCheck" in options:
        return {"bottom": None, "left": None}
    elif "derivativeCheck" in options:
        names = {"left": steepness}
    elif "fftCheck" in options:
        names = {"bottom": titled("Frequency", per_x if x_unit else ""), "left": titled(f"FFT magnitude of {y}", y_unit)}
    elif "subtractMeanCheck" in options:
        names = {"left": titled(f"{y} − mean", y_unit)}
    return names if x and y else dict.fromkeys(names)


def names_drawn(modes: dict, own_x: tuple[str, str], own_y: tuple[str, str]) -> list[tuple[str, str]]:
    """The names and units of the x and y drawn with these ``modes`` on, where
    ``own_x`` and ``own_y`` are those of the curves: empty where nobody can
    say."""
    ticked = {_BOXES[mode] for mode, on in modes.items() if on}
    titles = names_of_options(ticked, *(f"{name} ({unit})" if name and unit else name for name, unit in (own_x, own_y)))
    drawn = {"bottom": own_x, "left": own_y}
    for side, title in titles.items():
        # (The last brackets of d(Signal)/d(z) hold no unit: no space before them.)
        found = re.fullmatch(r"(.*\S)\s+\((.*)\)", title or "")
        drawn[side] = (found.group(1), found.group(2)) if found else (title or "", "")
    return list(drawn.values())


def drawn_scales(plot, x_scale: float, y_scale: float = 1.0) -> tuple[float, float]:
    """What the x and y drawn are multiplied by where the curves' own x and y
    are by ``x_scale`` and ``y_scale``: a frequency is per distance and so is
    a slope, and Y vs. Y' has the signal itself along x."""
    modes = modes_on(plot)
    if modes["phasemapMode"]:  # (pyqtgraph draws it before the others)
        return y_scale, y_scale / x_scale
    if modes["fftMode"]:
        x_scale = 1.0 / x_scale
    return x_scale, y_scale / x_scale if modes["derivativeMode"] else y_scale


def range_to_keep(plot) -> list[list[float]]:
    """The x and y ranges a graph shows, for an experiment's layout. Show
    as is not kept, so neither is a range of what they draw."""
    return [] if any(modes_on(plot).values()) else info_cursor.shown_values(plot)


def _fourier(x, y) -> tuple[np.ndarray, np.ndarray]:
    """pyqtgraph's transform. It is a method of a curve before pyqtgraph 0.14,
    which needs no curve for it, and a function of the class since."""
    own = pg.PlotDataItem.__dict__["_fourierTransform"]
    return own.__func__(x, y) if isinstance(own, staticmethod) else own(None, x, y)


def _has_no_transform(x) -> bool:
    x = x[np.isfinite(x)]
    return not runs_one_way(x) or bool(x.size and x[0] == x[-1])


def _slope(x, y) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.diff(y) / np.diff(x)


def _between(values) -> np.ndarray:
    """Where the slope from each point to the next belongs: in their middle.
    At the first of the two, scans up and down were a whole step apart."""
    return values[:-1] + np.diff(values) / 2.0


def transformed(x, y, modes: dict, log_x: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The x and y drawn of a curve, before the log10 of log axes."""
    x, y = (values.astype(np.float64) if values.dtype.kind in "biu" else values for values in map(np.asarray, (x, y)))
    if modes["phasemapMode"]:
        return _between(y), _slope(x, y)
    if modes["derivativeMode"] and not modes["fftMode"]:
        return _between(x), _slope(x, y)
    if modes["subtractMeanMode"] and (finite := np.isfinite(y)).any():
        y = y - np.mean(y[finite])
    if modes["fftMode"]:
        if _has_no_transform(x):  # its frequencies came out from the distance between its two ends
            return x[:0], y[:0]
        if x.size and x[-1] < x[0]:
            x, y = x[::-1], y[::-1]
        x, y = _fourier(x, y)
        if log_x:  # the constant part, at frequency 0
            x, y = x[1:], y[1:]
        if modes["derivativeMode"]:
            x, y = _between(x), _slope(x, y)
    return x, y


def curve_modes(curve) -> dict[str, bool]:
    return {mode: bool(curve.opts.get(mode)) for mode in _BOXES}


def curve_drawn(curve) -> tuple[np.ndarray, np.ndarray]:
    """The x and y that a graph shows of a curve, before the log10 of log axes.
    They are the curve's own numbers, which its cursors read: where its
    multipliers and offsets put them says :func:`curve_on_axes`."""
    modes = curve_modes(curve)
    x, y = curve.getOriginalDataset()
    if x is None or y is None or not any(modes.values()):
        return x, y
    if hasattr(curve, "mean_drawn") and modes["fftMode"] and not modes["phasemapMode"]:
        return curve.mean_drawn(curve, modes)  # Average
    return transformed(x, y, modes, curve.opts["logMode"][0])


def curve_on_axes(curve) -> tuple[np.ndarray, np.ndarray]:
    """Where a curve is drawn, as its axes count it: :func:`curve_drawn`,
    moved and multiplied."""
    x, y = curve_drawn(curve)
    place = getattr(curve, "place", AS_IT_IS)
    return (x, y) if x is None or y is None or place == AS_IT_IS else place.on_axes(x, y)


def curve_in_view(curve) -> tuple[np.ndarray, np.ndarray]:
    """All points of a curve where its view has them (log axes: their log10;
    NaN: no place). ``getData()`` gives only those that are drawn now."""
    found = []
    for values, log in zip(curve_on_axes(curve), curve.opts["logMode"]):
        values = np.zeros(0) if values is None else np.asarray(values, dtype=np.float64)
        if log:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.where(values > 0.0, np.log10(np.abs(values)), np.nan)
        found.append(values)
    return tuple(found)


def thinned(x, y, count: int, method: str, log_x: bool = False, log_y: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Downsample's Mean, or its Peak (the highest and the lowest value), of
    every ``count`` points, before the log10 of log axes. pyqtgraph left out
    the last points where they fill no group, and a whole group for one
    missing point: a peak could be gone with either."""
    groups = -(-x.size // count)
    has_place = np.isfinite(x) & ((x > 0.0) | (not log_x))
    drawable = has_place & np.isfinite(y)
    if log_y and method == "peak":  # the lowest that a log axis can show
        drawable &= y > 0.0
    padded = np.full(groups * count, np.nan)
    padded[: x.size] = np.where(drawable, y, np.nan)
    padded = padded.reshape(groups, count)
    # The point in the middle of each group (the last can be a shorter one), or
    # the nearest to it that has a place on the axis.
    first = np.arange(groups) * count
    middle = np.minimum(count, x.size - first) // 2
    away = np.full(groups * count, np.inf)
    away[: x.size][has_place] = 0.0
    away = away.reshape(groups, count) + np.abs(np.arange(count) - middle[:, None])
    places = x[first + np.where(np.isfinite(away).any(axis=1), np.argmin(away, axis=1), middle)]
    if method == "peak":
        both = np.fmax.reduce(padded, axis=1), np.fmin.reduce(padded, axis=1)
        return np.repeat(places, 2), np.column_stack(both).ravel()
    known = np.isfinite(padded)
    with np.errstate(invalid="ignore"):
        return places, np.where(known, padded, 0.0).sum(axis=1) / known.sum(axis=1)


def _points_per_group(curve) -> int:
    """How many points Downsample makes one of: the number typed, or with Auto
    pyqtgraph's own for the width of the graph."""
    options = curve.opts
    count = options["downsample"] if isinstance(options["downsample"], int) else 1
    if not options["autoDownsample"]:
        return count
    x, view = curve._datasetMapped.x, curve.getViewBox()
    x = x[np.isfinite(x)]
    if view is not None and x.size > 1 and x[-1] != x[0] and view.width():
        step = abs(float(x[-1] - x[0])) / (x.size - 1)
        wanted = view.viewRect().width() / step / (view.width() * options["autoDownsampleFactor"])
        if np.isfinite(wanted):
            count = int(max(1.0, wanted))
    # The last one where they hardly differ, or the graph never comes to rest.
    if abs(count - curve._adsLastValue) <= 0.01 * max(count, curve._adsLastValue):
        count = curve._adsLastValue
    curve._adsLastValue = count
    return count


def _display_thinned(curve, modes: dict):
    """The points drawn with Downsample's Mean or Peak on: pyqtgraph clips
    what :func:`thinned` leaves of the curve."""
    options, mapped = curve.opts, curve._datasetMapped
    if options["autoDownsample"] and curve.property("xViewRangeWasChanged"):
        curve._datasetDisplay = None
    count = _points_per_group(curve)
    made_of, (last, last_mapped, few) = (count, options["downsampleMethod"]), getattr(curve, "_thinned", (None,) * 3)
    if count > 1 and (last_mapped is not mapped or last != made_of):
        x, y = curve_on_axes(curve)
        few = PlotDataset(*thinned(x, y, count, options["downsampleMethod"], *options["logMode"]))
        if True in options["logMode"]:
            few.applyLogMapping(options["logMode"])
        curve._thinned = made_of, mapped, few
    kept = {name: options[name] for name in ("downsample", "autoDownsample")}
    options.update(downsample=1, autoDownsample=False)
    if count > 1:
        curve._datasetMapped = few
    try:
        return _display_clipped(curve)
    finally:
        options.update(kept)
        curve._datasetMapped = mapped


_display_dataset = pg.PlotDataItem._getDisplayDataset


def _dataset_drawn(curve):
    """In place of pyqtgraph's _getDisplayDataset."""
    options = curve.opts
    thins = (
        (options["autoDownsample"] or options["downsample"] != 1) and options["downsampleMethod"] in ("mean", "peak")
        and curve._dataset is not None and np.shape(curve._dataset.x) == np.shape(curve._dataset.y)
        and not isinstance(options["connect"], np.ndarray)
    )
    modes = curve_modes(curve)
    if curve._dataset is None or not (
        options["clipToView"] or thins or any(modes.values()) or getattr(curve, "place", AS_IT_IS) != AS_IT_IS
    ):
        return _display_dataset(curve)
    if curve._datasetMapped is None:
        dataset = PlotDataset(*curve_on_axes(curve))
        if True in options["logMode"]:
            dataset.applyLogMapping(options["logMode"])
        curve._datasetMapped = dataset
    return _display_thinned(curve, modes) if thins else _display_clipped(curve)


def _display_clipped(curve):
    options = curve.opts
    if not options["clipToView"] or np.all(np.diff(curve._datasetMapped.x) >= 0.0):
        return _display_dataset(curve)
    # It looks for the ends of the view in x as if that rose: of a falling
    # axis, or of a signal along x, no point was left.
    options["clipToView"] = False
    try:
        return _display_dataset(curve)
    finally:
        options["clipToView"] = True


_add_item = pg.PlotItem.addItem
_spectrum_mode = pg.PlotItem.updateSpectrumMode
_set_data = pg.PlotDataItem.setData


def _spectrum_mode_set(plot, on=None) -> None:
    _spectrum_mode(plot, on)
    for curve in plot.curves:
        _say_why_not_drawn(curve)


def _data_set(curve, *args, **kwargs) -> None:
    """In place of pyqtgraph's setData: a live graph gets another curve."""
    _set_data(curve, *args, **kwargs)
    _say_why_not_drawn(curve)


def _say_why_not_drawn(curve) -> None:
    """A word when a curve is not drawn any more (once: a live graph gets new
    data all the time)."""
    if not isinstance(curve, pg.PlotDataItem):
        return
    x = curve.getOriginalDataset()[0] if curve.opts["fftMode"] and not curve.opts["phasemapMode"] else None
    missing = x is not None and len(x) > 0 and _has_no_transform(np.asarray(x, dtype=np.float64))
    if missing and not getattr(curve, "_missing_said", False):
        view = curve.getViewWidget()
        if view is None:
            return
        say_in_window(view.window(), NO_TRANSFORM, 8000)
    curve._missing_said = missing


def _item_added(plot, item, *args, **kwargs) -> None:
    """In place of pyqtgraph's addItem, which hands a new curve FFT and Subtract
    Mean but not these two: with dy/dx on, a curve added to the graph and the
    Average line were the signal itself among slopes."""
    _add_item(plot, item, *args, **kwargs)
    modes = modes_on(plot)
    if modes["derivativeMode"] and hasattr(item, "setDerivativeMode"):
        item.setDerivativeMode(True)
    if modes["phasemapMode"] and hasattr(item, "setPhasemapMode"):
        item.setPhasemapMode(True)
    _say_why_not_drawn(item)


def install() -> None:
    pg.PlotDataItem._getDisplayDataset = _dataset_drawn
    pg.PlotItem.addItem = _item_added
    pg.PlotItem.updateSpectrumMode = _spectrum_mode_set
    pg.PlotDataItem.setData = _data_set
