"""Second derivative and curvature of images and stacks (Image > Second
Derivative and Curvature…, the user's pick 1A of 2026-12-19): the usual way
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

from copy import deepcopy

import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina.models import ImageStack, is_uneven

METHODS = {
    "second": ("Second derivative", 1),
    "curvature": ("Curvature (1D)", 1),
    "curvature2d": ("Curvature (2D)", 2),
    "laplacian": ("Laplacian", 2),
}
_DIMENSION = {"z": 0, "y": 1, "x": 2}
PAIRS = (("x", "y"), ("x", "z"), ("y", "z"))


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
    derivative, values: np.ndarray, axes: tuple[int, ...], axis: int, coords, width: int, times: int
) -> np.ndarray:
    """``derivative`` (the first or the second) along ``axis`` of ``values``
    smoothed along ``axes``. On an uneven axis the derivative is taken first
    and then smoothed (with even steps that is the same): the mean of a box
    lies beside its pixel where the steps change, and a slope had false lines
    there, higher than the bands."""
    if coords is not None and is_uneven(coords):
        return box_smooth(derivative(np.asarray(values, dtype=np.float64), axis, coords), axes, width, times)
    return derivative(box_smooth(values, axes, width, times), axis, coords)


def _in_mean_steps(coords) -> np.ndarray | None:
    """The places of an uneven axis' pixels, counted in its mean step, for
    derivatives per pixel; None on an even axis, where a pixel is a step, and
    on one that holds a value twice, or nearly: an energy measured twice and
    read back comes out a meV apart, or goes back by one, and the noise of the
    two over a step that small was the highest line of the map."""
    places = np.zeros(0) if coords is None else np.asarray(coords, dtype=np.float64)
    if not is_uneven(places):
        return None
    steps = np.diff(places) / np.mean(np.diff(places))
    return None if np.min(steps) < 0.1 else np.r_[0.0, np.cumsum(steps)]


def _flat_layers_kept(c0):
    """A layer that does not change has no curvature (0, as its derivatives
    are): any C₀ gives that; only when every layer is flat there is nothing
    to scale."""
    if np.ndim(c0) and np.any(c0 > 0.0):
        return np.where(c0 > 0.0, c0, 1.0)
    return c0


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
) -> np.ndarray:
    """``method`` of ``values`` along ``axes`` (one axis, or two for the 2D
    methods; ``coords`` are those axes' coordinates, which the 2D methods
    count in mean steps when they are uneven). ``negate`` gives −result: bands bright. ``c0``, if given, is
    the curvature's C₀ instead of the one of ``values`` (a preview of one
    plane takes that of its dataset)."""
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
    # C₀ of each layer, when the method works within the layers (a stack of
    # band maps): over the whole stack a dim layer was scaled by the bright
    # one, and its curvature came out as a plain second derivative.
    per_layer = np.ndim(values) == 3 and 0 not in axes
    over = (1, 2) if per_layer else None

    def largest_of(squares):
        found = np.nanmax(squares, axis=over, keepdims=per_layer, initial=0.0)
        return np.where(np.isfinite(found), found, 0.0) if per_layer else float(found)
    if method in ("second", "curvature"):
        axis = axes[0]
        along = coords[0] if coords else None
        second = smoothed_derivative(second_derivative, values, axes, axis, along, width, times)
        if method == "second":
            result = second
        else:
            first = smoothed_derivative(first_derivative, values, axes, axis, along, width, times)
            if c0 is None:
                c0 = _flat_layers_kept(float(factor) * largest_of(first**2))
            if not np.all(c0 > 0.0):
                raise ValueError("The data do not change along this axis: there is no curvature to scale.")
            result = second / (c0 + first**2) ** 1.5
    else:
        a, b = axes
        along_a, along_b = (_in_mean_steps(places) for places in coords) if coords else (None, None)
        uneven = along_a is not None or along_b is not None
        # (Smoothed after the derivatives on uneven axes: smoothed_derivative.)
        smooth = np.asarray(values, dtype=np.float64) if uneven else box_smooth(values, axes, width, times)
        fa, fb = first_derivative(smooth, a, along_a), first_derivative(smooth, b, along_b)
        faa, fbb = second_derivative(smooth, a, along_a), second_derivative(smooth, b, along_b)
        fab = first_derivative(fa, b, along_b)
        if uneven:
            fa, fb, faa, fbb, fab = (box_smooth(part, axes, width, times) for part in (fa, fb, faa, fbb, fab))
        if method == "laplacian":
            result = faa + fbb
        else:
            if c0 is None:
                c0 = _flat_layers_kept(float(factor) * largest_of(fa**2 + fb**2))
            if not np.all(c0 > 0.0):
                raise ValueError("The data do not change over these axes: there is no curvature to scale.")
            c = 1.0 / c0
            result = ((1.0 + c * fa**2) * fbb - 2.0 * c * fa * fb * fab + (1.0 + c * fb**2) * faa) / (
                1.0 + c * fa**2 + c * fb**2
            ) ** 1.5
    return -result if negate else result


def sharpen_stack(
    stack: ImageStack,
    method: str,
    axes: tuple[str, ...],
    *,
    width: int = 1,
    times: int = 1,
    factor: float = 0.05,
    negate: bool = True,
) -> ImageStack:
    """``method`` along the stack's ``axes`` ("x", "y", "z"), as a stack with
    the same axes. Its values are no longer in the data's units (nor
    angles), so the units go."""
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
    )
    da = stack.data_array
    attrs = deepcopy(dict(da.attrs))
    attrs.pop("units", None)
    result = xr.DataArray(
        data, dims=da.dims, coords={axis: da.coords[axis].copy(deep=True) for axis in da.dims}, attrs=attrs, name=da.name
    )
    return ImageStack.from_xarray(result, name=stack.name, source_path=stack.source_path)


def largest_squared_slope(
    stack: ImageStack, axes: tuple[str, ...], *, width: int = 1, times: int = 1
) -> float:
    """The largest f′² (one axis, in its units) or fx² + fy² (two, per
    pixel) of the whole of ``stack`` after the smoothing: C₀ / factor of a
    curvature through the layers, as :func:`sharpen_array` takes it. A
    preview of one plane needs it to show the lines the result has."""
    dimensions = tuple(_DIMENSION[axis] for axis in axes)
    values = np.asarray(stack.data)
    values = np.abs(values) if np.iscomplexobj(values) else values
    if len(axes) == 1:
        # An axis with a value twice gives Inf here, quietly: sharpen_array
        # then refuses it in words.
        with np.errstate(divide="ignore", invalid="ignore"):
            along = getattr(stack, f"{axes[0]}_coords")
            squares = smoothed_derivative(first_derivative, values, dimensions, dimensions[0], along, width, times) ** 2
    else:
        # Smoothed before or after the slopes as sharpen_array does it.
        along = [_in_mean_steps(getattr(stack, f"{axis}_coords")) for axis in axes]
        uneven = any(places is not None for places in along)
        smooth = np.asarray(values, dtype=np.float64) if uneven else box_smooth(values, dimensions, width, times)
        slopes = [first_derivative(smooth, dimension, places) for dimension, places in zip(dimensions, along)]
        if uneven:
            slopes = [box_smooth(slope, dimensions, width, times) for slope in slopes]
        squares = slopes[0] ** 2 + slopes[1] ** 2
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
