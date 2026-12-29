"""Second derivative and curvature of images and stacks (Image > Filters >
Second Derivative…, the user's pick 1A of 2026-12-19): the usual way
to make broad bands of a band map visible.

Methods (``f`` is the data after the smoothing asked for):

* ``"second"``: the second derivative along one axis, in that axis' own
  units (d²I/dE² along an energy in eV is per eV²).
* ``"curvature"``: the 1D curvature along one axis,
  ``C = f″ / (C0 + f′²)^1.5`` with ``C0 = factor × max(f′²)``
  (the curvature method of P. Zhang et al., Rev. Sci. Instrum. 82, 043712
  (2011)).
* ``"laplacian"``: ``fxx + fyy`` over two axes.
* ``"curvature2d"``: the 2D curvature over two axes,
  ``[(1 + c fx²) fyy − 2 c fx fy fxy + (1 + c fy²) fxx] / (1 + c fx² + c fy²)^1.5``
  with ``c = 1 / C0`` and ``C0 = factor × max(fx² + fy²)``; for one axis it
  is the 1D curvature times ``C0^1.5`` (the paper's 2D curvature with equal
  weights for the two axes, up to a constant factor).

The two-axis methods take their derivatives **per pixel** (on an uneven axis
per mean step): an energy and a momentum have no common unit, and per pixel
both axes weigh alike. The one-axis methods use the axis' coordinates, also
when they are uneven.

Smoothing is a box of ``width`` pixels run ``times`` times along the
method's axes (its ends repeat the edge value); on an uneven axis it follows
the derivatives (:func:`smoothed_derivative`). A pixel without a value
leaves its neighbourhood without one: nothing is made up.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina.image_operations import in_slabs, rename_quantity
from pyathina.models import ImageStack, runs_one_way, steps_differ

METHODS = {
    "second": ("Second derivative", 1),
    "curvature": ("Curvature (1D)", 1),
    "curvature2d": ("Curvature (2D)", 2),
    "laplacian": ("Laplacian", 2),
}
_DIMENSION = {"z": 0, "y": 1, "x": 2}
PAIRS = (("x", "y"), ("x", "z"), ("y", "z"))


class NothingToScale(ValueError):
    """The values do not change: they have no curvature."""


def box_smooth(values: np.ndarray, axes: tuple[int, ...], width: int, times: int) -> np.ndarray:
    """A box mean of ``width`` pixels, ``times`` times, along each of
    ``axes`` (width 1: nothing)."""
    result = np.asarray(values, dtype=np.float64)
    width = max(1, int(width))
    if width == 1:
        return result
    # Each point from its own neighbours: SciPy's uniform filter keeps a
    # running sum, in which one pixel without a value emptied the rest of
    # its line.
    if width % 2:
        weights = np.full(width, 1.0 / width)
    else:
        # An even box has no middle pixel: laid over width + 1 pixels with
        # half a pixel at each end, it stays centred. (A plain even kernel
        # sits half a pixel to one side, and moved the bands by that much
        # with every pass.)
        weights = np.r_[0.5, np.ones(width - 1), 0.5] / width
    for _pass in range(max(1, int(times))):
        for axis in axes:
            result = ndimage.correlate1d(result, weights, axis=axis, mode="nearest")
    return result


def first_derivative(values: np.ndarray, axis: int, coords: np.ndarray | None = None) -> np.ndarray:
    """Central differences along ``axis`` (one-sided at the ends), per unit
    of ``coords``, or per pixel without them."""
    if values.shape[axis] < 2:
        return np.zeros_like(values, dtype=np.float64)
    if coords is None:
        return np.gradient(values, axis=axis)
    return np.gradient(values, np.asarray(coords, dtype=np.float64), axis=axis)


def second_derivative(values: np.ndarray, axis: int, coords: np.ndarray | None = None) -> np.ndarray:
    """The three-point second difference along ``axis``:
    ``2 [(f₊ − f₀)/h₊ − (f₀ − f₋)/h₋] / (h₊ + h₋)``, exact for a parabola on
    even and uneven coordinates. The two end points take their neighbour's
    value."""
    values = np.asarray(values, dtype=np.float64)
    count = values.shape[axis]
    if count < 3:
        raise ValueError("A second derivative needs three points along the axis.")
    moved = np.moveaxis(values, axis, -1)
    x = np.arange(count, dtype=np.float64) if coords is None else np.asarray(coords, dtype=np.float64)
    ahead, behind = x[2:] - x[1:-1], x[1:-1] - x[:-2]
    inner = 2.0 * ((moved[..., 2:] - moved[..., 1:-1]) / ahead - (moved[..., 1:-1] - moved[..., :-2]) / behind) / (ahead + behind)
    result = np.empty_like(moved)
    result[..., 1:-1] = inner
    result[..., 0], result[..., -1] = inner[..., 0], inner[..., -1]
    return np.moveaxis(result, -1, axis)


def smoothed_derivative(
    derivative, values: np.ndarray, axis: int, coords, width: int, times: int, progress=None
) -> np.ndarray:
    """``derivative`` (the first or the second) along ``axis`` of ``values``
    smoothed along it. On an uneven axis the derivative is taken first
    and then smoothed (with even steps that is the same): the mean of a box
    lies beside its pixel where the steps change, and a slope had false lines
    there, higher than the bands. (In slabs, before each of which ``progress``
    may raise to cancel: what the second derivative works with took three
    times the memory of its result.)"""

    def run(part: np.ndarray) -> np.ndarray:
        if coords is not None and steps_differ(coords):
            return box_smooth(derivative(np.asarray(part, dtype=np.float64), axis, coords), (axis,), width, times)
        return derivative(box_smooth(part, (axis,), width, times), axis, coords)

    return in_slabs(run, values, axis, values.shape[axis], progress)


def _in_mean_steps(coords) -> np.ndarray | None:
    """The places of an uneven axis' pixels, counted in its mean step, for
    derivatives per pixel; None on an even axis, where a pixel is a step, and
    on one that holds a value twice, or nearly: an energy measured twice and
    read back comes out a meV apart, or goes back by one, and the noise of the
    two over a step that small was the highest line of the map."""
    places = np.zeros(0) if coords is None else np.asarray(coords, dtype=np.float64)
    if not steps_differ(places):
        return None
    steps = np.diff(places) / np.mean(np.diff(places))
    return None if np.min(steps) < 0.1 else np.r_[0.0, np.cumsum(steps)]


def _squared_slopes(values, axes: tuple[int, ...], coords, width: int, times: int) -> np.ndarray:
    """f′² (one axis, in its units) or fa² + fb² (two, per pixel) after the
    smoothing, as :func:`sharpen_array` takes them."""
    if len(axes) == 1:
        # An axis with a value twice gives Inf here, quietly: sharpen_array
        # then refuses it in words.
        with np.errstate(divide="ignore", invalid="ignore"):
            return smoothed_derivative(first_derivative, values, axes[0], coords[0], width, times) ** 2
    # Smoothed before or after the slopes as sharpen_array does it.
    along = [_in_mean_steps(places) for places in coords]
    uneven = any(places is not None for places in along)
    smooth = np.asarray(values, dtype=np.float64) if uneven else box_smooth(values, axes, width, times)
    slopes = [first_derivative(smooth, axis, places) for axis, places in zip(axes, along)]
    if uneven:
        slopes = [box_smooth(slope, axes, width, times) for slope in slopes]
    return slopes[0] ** 2 + slopes[1] ** 2


def one_place(values: np.ndarray, axes: tuple[int, ...], coords, squares, width: int, times: int):
    """The pixel (its indices) that alone makes the largest of ``squares``
    (:func:`_squared_slopes` of ``values``), as a hot pixel does: with the
    median of its neighbours in its place the largest is less than a quarter.
    None when there is no such pixel."""
    if not np.any(np.isfinite(squares)):
        return None
    top = np.unravel_index(int(np.nanargmax(squares)), squares.shape)
    # How far one pixel reaches through the smoothing and the derivative.
    reach = [(int(width) // 2) * max(1, int(times)) + 1 if axis in axes else 0 for axis in range(values.ndim)]
    near = tuple(
        slice(max(0, at - 2 * far - 1), at + 2 * far + 2) if far else slice(at, at + 1) for at, far in zip(top, reach)
    )
    part = np.array(values[near], dtype=np.float64)
    calm = ndimage.median_filter(part, size=[3 if far else 1 for far in reach], mode="nearest")
    off = np.nan_to_num(np.abs(part - calm))
    odd = np.unravel_index(int(np.argmax(off)), part.shape)
    if off[odd] == 0.0:
        return None
    part[odd] = calm[odd]
    pixel = tuple(int(cut.start + at) for cut, at in zip(near, odd))
    # The squares it reaches, without it; all others as they are.
    touched = tuple(slice(max(0, at - far), at + far + 1) for at, far in zip(pixel, reach))
    inside = tuple(slice(cut.start - whole.start, cut.stop - whole.start) for cut, whole in zip(touched, near))
    places = tuple(None if along is None else np.asarray(along)[near[axis]] for along, axis in zip(coords, axes))
    others = np.array(squares, dtype=np.float64)
    others[touched] = 0.0
    without = _squared_slopes(part, axes, places, width, times)[inside]
    rest = max(float(np.nanmax(others, initial=0.0)), float(np.nanmax(without, initial=0.0)))
    return pixel if float(squares[top]) > 4.0 * rest else None


def hot_pixel_remark(found: list[tuple[int, ...]], layers: int) -> str:
    """A word when one pixel sets the C₀ of a curvature ("" when none does):
    of data with so many ``layers``, or of each layer (``found`` by
    :func:`one_place`)."""
    if not found:
        return ""
    *layer, y, x = found[0]
    where = f"x {x}, y {y}" + (f", layer {layer[0]}" if layer and layers > 1 else "")
    more = f" (and in {len(found) - 1} more layers)" if len(found) > 1 else ""
    return f"C₀ is set by one pixel ({where}){more}, probably a hot or dead one: remove it first."


def sharpen_array(
    values: np.ndarray,
    method: str,
    axes: tuple[int, ...],
    *,
    coords: tuple[np.ndarray | None, ...] = (),
    width: int = 1,
    times: int = 1,
    factor: float = 0.05,
    negate: bool = True,
    c0: float | None = None,
    remarks: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """``method`` of ``values`` along ``axes`` (one axis, or two for the 2D
    methods; ``coords`` are those axes' coordinates, which the 2D methods
    count in mean steps when they are uneven). ``negate`` gives −result: bands bright. ``c0``, if given, is
    the curvature's C₀ instead of the one of ``values`` (a preview of one
    plane takes that of its dataset). ``remarks``, if given, gets a word when
    one hot pixel sets that C₀. ``progress(done, total)`` is told before each
    layer, or step, and may raise to cancel."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}.")
    if len(axes) != METHODS[method][1]:
        raise ValueError(f"{METHODS[method][0]} takes {METHODS[method][1]} axis or axes.")
    if np.iscomplexobj(values):
        raise ValueError("Complex data: choose a part to show first (Show as).")
    if len(axes) == 1 and coords and coords[0] is not None:
        # A derivative over a step of zero does not exist: those slices
        # came out as Inf and NaN, without a word.
        along = np.asarray(coords[0], dtype=np.float64)
        repeated = np.flatnonzero(np.diff(along) == 0.0)
        if repeated.size:
            at = int(repeated[0])
            raise ValueError(
                f"The axis has {along[at]:g} twice (points {at} and {at + 1}): a derivative needs a step "
                "between them. Remove one of the two first."
            )
        # (At a turn the points before and after it can be at one energy, and
        # the second derivative divides by the distance between them.)
        back = np.sign(along[-1] - along[0]) * (along[2:] - along[:-2]) <= 0.0
        if not runs_one_way(along) or back.any():
            way = np.sign(np.diff(along))
            at = int(np.flatnonzero(way != way[0])[0])
            raise ValueError(
                f"The axis turns back at {along[at]:g} (point {at}): a derivative needs points that run one way. "
                "Crop the data to one way of the scan first."
            )
    # Layer by layer, each with a C₀ of its own, when the method works within
    # the layers (a stack of band maps): over the whole stack a dim layer was
    # scaled by the bright one, and its curvature came out as a plain second
    # derivative. (Also the memory of what lies between is that of one layer.)
    per_layer = np.ndim(values) == 3 and 0 not in axes
    hot: list[tuple[int, ...]] = []
    flat: list[tuple[int, ...]] = []
    nothing = f"The data do not change {'along this axis' if len(axes) == 1 else 'over these axes'}: there is no curvature to scale."

    def scale(part, squares, layer: tuple[int, ...]) -> float:
        """C₀ of ``part`` by the ``squares`` of its slopes. A layer that does
        not change has no curvature (0, as its derivatives are): any C₀ gives
        that; only when every layer is flat there is nothing to scale."""
        if c0 is not None:
            if not c0 > 0.0:
                raise NothingToScale(nothing)
            return c0
        if remarks is not None:
            pixel = one_place(part, axes, coords or (None,) * len(axes), squares, width, times)
            if pixel is not None:
                hot.append((layer or pixel[:-2]) + pixel[-2:])
        found = float(factor) * float(np.nanmax(squares, initial=0.0))
        if per_layer and not 0.0 < found < np.inf:
            flat.append(layer)
            return 1.0
        if not found > 0.0:
            raise NothingToScale(nothing)
        return found

    def sharpened(part: np.ndarray, layer: tuple[int, ...] = ()) -> np.ndarray:
        told = None if per_layer else progress
        if len(axes) == 1:
            axis = axes[0]
            along = coords[0] if coords else None
            second = smoothed_derivative(second_derivative, part, axis, along, width, times, told)
            if method == "second":
                return second
            first = smoothed_derivative(first_derivative, part, axis, along, width, times, told)
            return second / (scale(part, first**2, layer) + first**2) ** 1.5
        if told is not None:
            told(0, 0)
        a, b = axes
        along_a, along_b = (_in_mean_steps(places) for places in coords) if coords else (None, None)
        uneven = along_a is not None or along_b is not None
        # (Smoothed after the derivatives on uneven axes: smoothed_derivative.)
        smooth = np.asarray(part, dtype=np.float64) if uneven else box_smooth(part, axes, width, times)
        fa, fb = first_derivative(smooth, a, along_a), first_derivative(smooth, b, along_b)
        faa, fbb = second_derivative(smooth, a, along_a), second_derivative(smooth, b, along_b)
        fab = first_derivative(fa, b, along_b)
        if uneven:
            fa, fb, faa, fbb, fab = (box_smooth(each, axes, width, times) for each in (fa, fb, faa, fbb, fab))
        if method == "laplacian":
            return faa + fbb
        c = 1.0 / scale(part, fa**2 + fb**2, layer)
        return ((1.0 + c * fa**2) * fbb - 2.0 * c * fa * fb * fab + (1.0 + c * fb**2) * faa) / (
            1.0 + c * fa**2 + c * fb**2
        ) ** 1.5

    if per_layer:
        result = np.empty(np.shape(values), dtype=np.float64)
        for index in range(len(result)):
            if progress is not None:
                progress(index, len(result))
            result[index] = sharpened(values[index : index + 1], (index,))[0]
        if len(flat) == len(result):
            raise NothingToScale(nothing)
    else:
        result = sharpened(values)
    said = hot_pixel_remark(hot, np.shape(values)[0])
    if said:
        remarks.append(said)
    return -result if negate else result


def quantity(method: str) -> str:
    """What the values are that ``method`` gives."""
    return "curvature" if method.startswith("curvature") else "Laplacian" if method == "laplacian" else "second derivative"


def sharpen_stack(
    stack: ImageStack,
    method: str,
    axes: tuple[str, ...],
    *,
    width: int = 1,
    times: int = 1,
    factor: float = 0.05,
    negate: bool = True,
    remarks: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """``method`` along the stack's ``axes`` ("x", "y", "z"), as a stack with
    the same axes. Its values are no longer in the data's units (nor
    angles), so the units go. ``remarks`` and ``progress``: as in
    :func:`sharpen_array`."""
    coords = tuple(getattr(stack, f"{axis}_coords") for axis in axes)
    data = sharpen_array(
        np.asarray(stack.data),
        method,
        tuple(_DIMENSION[axis] for axis in axes),
        coords=coords,
        width=width,
        times=times,
        factor=factor,
        negate=negate,
        remarks=remarks,
        progress=progress,
    )
    da = stack.data_array
    attrs = deepcopy(dict(da.attrs))
    attrs.pop("units", None)
    rename_quantity(attrs, quantity(method))
    result = xr.DataArray(
        data, dims=da.dims, coords={axis: da.coords[axis].copy(deep=True) for axis in da.dims}, attrs=attrs, name=da.name
    )
    return ImageStack.from_xarray(result, name=stack.name, source_path=stack.source_path)


def largest_squared_slope(
    stack: ImageStack, axes: tuple[str, ...], *, width: int = 1, times: int = 1,
    remarks: list[str] | None = None,
) -> float:
    """The largest f′² (one axis, in its units) or fx² + fy² (two, per
    pixel) of the whole of ``stack`` after the smoothing: C₀ / factor of a
    curvature through the layers, as :func:`sharpen_array` takes it. A
    preview of one plane needs it to show the lines the result has.
    ``remarks``: as in :func:`sharpen_array`."""
    dimensions = tuple(_DIMENSION[axis] for axis in axes)
    values = np.asarray(stack.data)
    values = np.abs(values) if np.iscomplexobj(values) else values
    coords = tuple(getattr(stack, f"{axis}_coords") for axis in axes)
    squares = _squared_slopes(values, dimensions, coords, width, times)
    if remarks is not None and np.all(np.isfinite(squares) | np.isnan(squares)):
        pixel = one_place(values, dimensions, coords, squares, width, times)
        said = hot_pixel_remark([] if pixel is None else [pixel], values.shape[0])
        if said:
            remarks.append(said)
    return float(np.nanmax(squares, initial=0.0))


def preview_plane(stack: ImageStack, axes: tuple[str, ...], layer: int) -> tuple[np.ndarray, str, str, dict]:
    """The plane a preview shows for a method along ``axes``: the layer for
    axes in the image, else the cut through the layers at the middle of the
    other axis. (values, its horizontal axis, its vertical axis, where it
    was taken: {axis: index})."""
    data = np.asarray(stack.data)
    if "z" not in axes:
        index = int(np.clip(layer, 0, data.shape[0] - 1))
        return data[index], "x", "y", {"z": index}
    other = "y" if "x" in axes or axes == ("z",) else "x"
    if set(axes) == {"y", "z"}:
        other = "x"
    index = data.shape[_DIMENSION[other]] // 2
    if other == "y":
        return data[:, index, :], "x", "z", {"y": index}
    return data[:, :, index], "y", "z", {"x": index}
