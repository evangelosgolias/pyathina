"""Wave console: calculate with datasets by name.

Every dataset in the current Data Browser folder is available by its name
(or, for names that are not valid Python, by an alias such as
``source_bin`` for ``source [bin]``). Assignments go back into the
experiment:

* ``w3 = w1 - w2`` creates ``w3`` in the current folder (or overwrites it,
  if it exists);
* ``w1 = w1 * 2``, ``w1 *= 2`` and ``w1[0] = 0`` change ``w1`` itself;
* ``w2 = Smooth(w1, 5)`` leaves ``w1`` alone and creates ``w2``.

``Undo()`` reverts the last command. Names starting with ``_`` stay plain
Python variables.

The console has two modes. ``"python"`` reads plain Python.
``"igor"`` emulates Igor Pro's command line: the line is parsed by
:mod:`pyathina.igor_syntax` and run by :mod:`pyathina.igor_runtime` (wave
assignments with ``p q r x y z``, subranges, operations with flags, Igor
functions). This module has no Qt dependency.
"""

from __future__ import annotations

import builtins
import code
import functools
import io
import keyword
import re
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from pathlib import Path
from threading import get_ident, local
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
from numpy.lib.mixins import NDArrayOperatorsMixin

from pyathina import complex_data
from pyathina.analysis import history_in, moves_undone
from pyathina.drift import DRIFT_KEYS, without_drift_of_others
from pyathina.console_lines import BY_COMMAND
from pyathina.experiment import (
    ROOT_FOLDER_ID,
    USER_NOTE_METADATA_KEY,
    ExperimentFolder,
    ExperimentItem,
    dataset_nbytes,
    forget_scale_bars,
    keep_drawing_keys,
)
from pyathina.folder_commands import CALL, FolderCommands, translated
from pyathina.formatting import composed
from pyathina.image_operations import (
    ANGLE_UNITS,
    IMAGE_OPERATIONS_METADATA_KEY,
    apply_image_filter,
    EmptyLayers,
    average_layers,
    bin_stack,
    crop_stack_to_roi,
    detect_image_edges,
    drift_of_other_size,
    energy_per_pixel_to_new_pixels,
    rearrange_layers,
    remove_stack_layers,
    resample_stack,
    reverse_stack,
    rotate_axes,
    select_stack_layers,
)
from pyathina.models import AXES_4D, ImageStack, deep_copy, physical_memory
from pyathina.ondemand import is_on_demand
from pyathina.scripting import PyAthinaSession, image_axes_change, layer_numbers, masked_as_nan, whole_number

# A wave of no more points than this is worked out where it stands; larger ones
# in a thread behind a window with Cancel (which made loops over small ones slow).
DONE_AT_ONCE = 300_000
UNDO_DEPTH = 10
# Each step keeps the waves of before the line: ten lines on a stack of 1 GB
# took 10 GB. Together they take at most this part of the computer's memory,
# 4 GB of 16: ten steps of a stack up to 400 MB (100 images of 1024 x 1024).
UNDO_MEMORY = 0.25
CONSOLE_OPERATION = "console"
MACRO_OPERATION = "macro"  # a function of the user's file (pyathina.macros)
_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")

MODES = ("python", "igor")


class ADataset(str):
    """Among the files of a wave (Wave._files) a dataset, which is no file:
    its text is empty."""

    item_id = ""


# The files of waves whose values became plain numbers in the command at work.
_TAKEN_OUT: dict[str, None] = {}


def forget_error(error: BaseException | None) -> None:
    """Python keeps the last error with all that its functions held: after a
    macro that failed these were whole stacks, until the next error."""
    seen: set[int] = set()
    todo = [error]
    while todo:
        one = todo.pop()
        if one is not None and id(one) not in seen:
            seen.add(id(one))
            traceback.clear_frames(one.__traceback__)
            todo += [one.__cause__, one.__context__]
    for name in ("last_exc", "last_type", "last_value", "last_traceback"):
        if hasattr(sys, name):
            delattr(sys, name)


def _step_nbytes(step: list[tuple]) -> int:
    """Memory of the data an undo step keeps: replaced waves and removed
    datasets (data read on demand stay in their file)."""
    size = 0
    for entry in step:
        if entry[0] == "replace":
            values = np.asarray(entry[2].data)
            size += 0 if is_on_demand(values) else values.nbytes
        elif entry[0] in ("remove", "folder_remove"):
            for item in [entry[1]] if entry[0] == "remove" else entry[2]:
                on_demand = item.full_stack is not None and is_on_demand(item.full_stack.data)
                size += 0 if on_demand else dataset_nbytes(item)
    return size


# ------------------------------------------------------------------ waves


def _unwrap(value):
    if isinstance(value, Wave):
        return value._da.values
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap(item) for item in value)
    return value


def _index(key, shape: tuple[int, ...]):
    """An index for numpy into values of ``shape``. Arithmetic makes point
    numbers double (``idx + 1``), and numpy takes only integers. A comparison
    that was stored (``mask = w > 5``) is a wave of 1 and 0 and picks the
    points where it is 1, as the comparison itself does."""
    given = key if isinstance(key, tuple) else (key,)
    entries = _unwrap(given)
    entries = [
        _stored_mask(entries, place, shape, stored=getattr(given[place], "item_id", None) is not None)
        for place in range(len(entries))
    ]
    return tuple(entries) if isinstance(key, tuple) else entries[0]


def _point_numbers(values):
    if isinstance(values, np.ndarray) and values.dtype.kind == "f" and np.all(np.mod(values, 1) == 0):
        return values.astype(np.int64)
    return values


def _stored_mask(entries: tuple, place: int, shape: tuple[int, ...], *, stored: bool):
    """An array of an index: a mask when it is made of 1 and 0 and as long
    as the axis it stands for, or has rows and columns itself. (As point
    numbers they were layers 0 and 1: stack[mask] = 0 cleared those two.)
    np.ix_ of stored masks gives numpy such rows and columns, which it
    refuses: numbers they are not. Worked out on the spot, 1 and 0 can also
    be the order of two points."""
    values = entries[place]
    if not isinstance(values, np.ndarray) or values.dtype.kind != "f" or not values.size:
        return _point_numbers(values)
    zeros_and_ones = bool(np.all((values == 0) | (values == 1)))
    if values.ndim > 1 and len(shape) > 1:
        return values != 0 if zeros_and_ones else values  # numpy refuses the others
    if any(entry is Ellipsis for entry in entries[:place]):
        axis = len(shape) - sum(map(_axes_taken, entries[place:]))
    else:
        axis = sum(map(_axes_taken, entries[:place]))
    as_long = values.ndim == 1 and 0 <= axis < len(shape) and values.size == shape[axis]
    if zeros_and_ones and as_long and (stored or values.size > 2):
        return values != 0
    return _point_numbers(values)


def _axes_taken(entry) -> int:
    """How many axes an entry of an index stands for: a mask one for each of
    its own."""
    if entry is None:
        return 0
    return entry.ndim if isinstance(entry, np.ndarray) and entry.dtype == np.bool_ else 1


def _numpy_index(key) -> bool:
    """Whether numpy, whose rules an assignment w[key] = … follows, reads
    ``key`` otherwise than xarray. Two lists of numbers pick points
    (w[np.nonzero(w > 5)]), where xarray takes every row of the one with
    every column of the other; and the points of a list that a : keeps apart
    from a number come first (w[0, :, [1, 2]]: a row for each)."""
    if not isinstance(key, tuple):
        return False
    lists = [place for place, index in enumerate(key) if np.ndim(index) > 0]
    if len(lists) != 1:
        return len(lists) > 1
    taken = sorted(lists + [place for place, index in enumerate(key) if isinstance(index, (int, np.integer))])
    return taken[-1] - taken[0] >= len(taken) and any(place not in taken for place in range(lists[0]))


def _numbers_taken(data: xr.DataArray, key, axis: str) -> np.ndarray | None:
    """What ``data[key]`` takes along an axis, by its numbers; None: all of
    them as they are, or not to be told."""
    if axis not in data.dims:
        return None
    entries = list(key) if isinstance(key, tuple) else [key]
    for place, entry in enumerate(entries):
        if entry is Ellipsis:
            entries[place : place + 1] = [slice(None)] * (data.ndim - len(entries) + 1)
            break
    place = data.dims.index(axis)
    if place >= len(entries) or isinstance(entries[place], slice) and entries[place] == slice(None):
        return None
    numbers = np.arange(data.sizes[axis])
    try:
        taken = np.atleast_1d(numbers[entries[place]])
    except (IndexError, TypeError, ValueError):
        return None
    return None if np.array_equal(taken, numbers) else taken


def _pixels_apart(data: xr.DataArray, key) -> tuple[float, float]:
    """How many pixels of ``data`` two neighbours in ``data[key]`` are apart
    along x and y: 2 and 2 for w[:, ::2, ::2]."""
    apart = []
    for axis in ("x", "y"):
        taken = _numbers_taken(data, key, axis)
        steps = np.unique(np.abs(np.diff(taken))) if taken is not None and taken.ndim == 1 else ()
        apart.append(float(steps[0]) if len(steps) == 1 and steps[0] else 1.0)
    return apart[0], apart[1]


# xarray's own ways to take or order layers, by energy too: w.sel(z=slice(705, 710)).
_SELECTIONS = {"isel", "sel", "sortby", "head", "tail", "thin", "drop_isel", "drop_sel", "dropna", "drop_duplicates"}
# Those that move them, or make layers and pixels between them or beside them.
_REARRANGING = {"roll", "shift", "reindex", "reindex_like", "interp", "interp_like", "pad"}
# The numbers of the chunks, layers, rows and columns, as coordinates that go
# along; the first is no small whole number, as what a method fills gaps with is.
_NUMBERS = {
    "t": "pyathina_chunk_number", "z": "pyathina_layer_number", "y": "pyathina_row_number", "x": "pyathina_column_number",
}
_FIRST_NUMBER = 2.0**20 + 0.25


def _numbered(data: xr.DataArray) -> xr.DataArray:
    """``data`` with the numbers of its chunks, layers, rows and columns."""
    return data.assign_coords({
        name: (axis, _FIRST_NUMBER + np.arange(data.sizes[axis])) for axis, name in _NUMBERS.items() if axis in data.dims
    })


def _without_numbers(found):
    """What a function given numbered data made that is no data itself: two
    parts of them, a table. The numbers are none of the user's columns."""
    if isinstance(found, (xr.DataArray, xr.Dataset)):
        return found.drop_vars(list(_NUMBERS.values()), errors="ignore")
    if type(found) in (list, tuple):
        return type(found)(_without_numbers(one) for one in found)
    if type(found) is dict:
        return {key: _without_numbers(one) for key, one in found.items()}
    if isinstance(found, pd.DataFrame):
        return found.drop(columns=list(_NUMBERS.values()), errors="ignore")
    return found


def _has_complex(value) -> bool:
    if isinstance(value, (list, tuple)):
        return any(map(_has_complex, value))
    return np.iscomplexobj(value._da if isinstance(value, Wave) else value)


def _beside_complex(value):
    """Real values that are put among complex ones, a wave with its axes: see
    :func:`complex_data.beside_complex`."""
    if isinstance(value, (list, tuple)):
        return type(value)(map(_beside_complex, value))
    if isinstance(value, Wave):
        return value if value.dtype.kind != "f" else Wave._like([value], complex_data.beside_complex(value._da.values))
    if isinstance(value, xr.DataArray):
        return value.copy(data=complex_data.beside_complex(value.values))
    return complex_data.beside_complex(value)


class _Loc:
    """``w.loc``: xarray's own, but what is picked keeps its layers' names,
    their drift and the energy per pixel (w.loc[::-1] had them the old way
    round)."""

    def __init__(self, wave: "Wave") -> None:
        self._wave = wave

    def __getitem__(self, key):
        found = _numbered(self._wave._da).loc[_unwrap(key)]
        part = self._wave._made_from_numbered(found)
        if isinstance(part, Wave):
            return part.xr
        return self._wave._da.loc[_unwrap(key)]  # a single point

    def __setitem__(self, key, value) -> None:
        self._wave._da.loc[_unwrap(key)] = _unwrap(_beside_complex(value) if self._wave.dtype.kind == "c" else value)


def _same_values(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two arrays of one shape are equal, NaN where NaN is. Bit by bit
    first: most waves of a line were only read, and of 500 MB that takes a
    tenth of the time."""
    bits = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}.get(one.dtype.itemsize)
    if one.dtype == other.dtype and bits is not None and np.array_equal(one.view(bits), other.view(bits)):
        return True
    return complex_data.same_values(one, other)


def _same_attribute(one, other) -> bool:
    """Whether two attributes are equal, with the arrays inside dictionaries
    and lists, which Python does not compare there."""
    arrays = isinstance(one, np.ndarray) or isinstance(other, np.ndarray)
    if not arrays:
        try:
            if one == other:  # most are, and this is the quickest
                return True
        except Exception:  # arrays inside: one by one
            pass
    if isinstance(one, Mapping) and isinstance(other, Mapping):
        return one.keys() == other.keys() and all(_same_attribute(value, other[key]) for key, value in one.items())
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        return len(one) == len(other) and all(map(_same_attribute, one, other))
    try:
        if arrays:
            one, other = np.asarray(one), np.asarray(other)
            return one.shape == other.shape and bool(np.all((one == other) | (one != one) & (other != other)))
        return bool(one == other) or bool(one != one and other != other)
    except Exception:  # an object that does not compare: as before
        return True


def _same_axes_and_attributes(stored: xr.DataArray, changed: xr.DataArray) -> bool:
    """Whether ``changed`` has the axes, coordinates and attributes of
    ``stored`` (axes or units set through w.xr were dropped)."""
    return stored.coords.keys() == changed.coords.keys() and _same_attribute(stored.attrs, changed.attrs) and all(
        coord.variable.equals(changed.coords[name].variable) and _same_attribute(coord.attrs, changed.coords[name].attrs)
        for name, coord in stored.coords.items()
    )


# Functions that make plain numbers of an angle: cos(φ), exp(iφ).
_OF_ANGLES = frozenset({np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh, np.exp, np.expm1, np.exp2})


def _in_double(ufunc, values):
    """Whole-number waves as double in arithmetic, as in Igor: 8- and 16-bit
    counts would wrap around. Comparisons and bit operations take them as
    they are, and beside single precision numpy does not count in integers."""
    if "d" * ufunc.nin + "->" + "d" * ufunc.nout not in ufunc.types:
        return values
    if any(np.asarray(value).dtype.kind not in "iub" for value in values):
        return values
    # True/false waves stay numpy's (masks): + of two is a logical or, as
    # p[(p > 50) + (p < 10)] means in Python. Counted as numbers (Igor's
    # 1 + 1 = 2) they indexed points 0, 1 and 2 without a word.
    return [
        value.astype(np.float64) if isinstance(value, np.ndarray) and value.dtype.kind in "iu" else value
        for value in values
    ]


def _numpy_functions(names: str) -> frozenset:
    """Those of ``names`` that the numpy in use has."""
    found = (functools.reduce(lambda part, name: getattr(part, name, None), text.split("."), np) for text in names.split())
    return frozenset(function for function in found if function is not None)


# numpy's functions that multiply, subtract or add up in the number type of
# what they are given: of 16-bit counts np.diff gave 65436 for -100.
_ARITHMETIC = _numpy_functions(
    "diff ediff1d unwrap ptp trapezoid trapz prod nanprod cumprod nancumprod cumulative_prod dot inner vdot outer kron "
    "tensordot cross einsum convolve correlate polyadd polysub polymul polyval vander quantile nanquantile percentile "
    "nanpercentile piecewise apply_along_axis apply_over_axes "
    "linalg.outer linalg.cross linalg.tensordot linalg.matrix_power linalg.multi_dot "
    # (To be filled or added up in: total = np.zeros_like(w1[0]).)
    "zeros_like ones_like empty_like full_like"
)
# Those that add up in whole numbers, as the wave's own sum() (see _sum_type).
_ADDING_UP = _numpy_functions("nansum nancumsum")
# Where those that have them take dtype= and out= without the name.
_DTYPE_PLACE = {
    **dict.fromkeys(_numpy_functions("prod nanprod cumprod nancumprod full_like nansum nancumsum"), 2),
    **dict.fromkeys(_numpy_functions("zeros_like ones_like empty_like"), 1),
}
_OUT_PLACE = {
    **dict.fromkeys(_numpy_functions("ptp dot outer"), 2),
    **dict.fromkeys(_numpy_functions("prod nanprod cumprod nancumprod quantile nanquantile percentile nanpercentile"), 3),
}
# Those that only take the shape: the number type is enough, no copy in double.
_OF_ITS_SHAPE = _numpy_functions("zeros_like ones_like empty_like full_like")
# Those that interpolate between two neighbours of the sorted counts: without
# a sign nothing wraps around (the larger minus the smaller), and no copy in
# double is needed, which for a stack took eight times its memory.
_BETWEEN_NEIGHBOURS = _numpy_functions("quantile nanquantile percentile nanpercentile")
# Those that hand the counts on to a function of the user's.
_WITH_A_FUNCTION = _numpy_functions("apply_along_axis apply_over_axes")
# numpy's functions, and xarray's methods, that put given numbers among those of
# a wave, in its number type (-1 among 16-bit counts became 65535): the places
# and names of the arguments that hold values, not conditions or widths.
_PUTTING = {
    np.where: ((1, 2), ()),
    np.select: ((1, 2), ("choicelist", "default")),
    np.choose: ((1,), ("choices",)),
    np.pad: ((0,), ("array", "constant_values", "end_values")),
    np.insert: ((0, 2), ("arr", "values")),
    "where": ((1,), ("other",)),
    "shift": ((1,), ("fill_value",)),
    "pad": ((3, 4), ("constant_values", "end_values")),
    "reindex": ((), ("fill_value",)),
    "reindex_like": ((), ("fill_value",)),
}
# Those that write into the array they are given first, and the place of what they write.
_FILLING = {np.copyto: 1, np.putmask: 2, np.place: 2}
# numpy's functions that are no ufuncs and yet work out each point from the
# same point alone, as arithmetic does: the result keeps the axes. (Not np.copy
# and np.array: they are how one asks for an array.) With the places of the
# arguments whose values the result holds, and so their unit and first their
# axes; and of those that only lend it their axes: the condition of np.where,
# or an image whose phase, class or mask is made. (Of np.interp not the curve
# it looks up. The numbers that come back do not tell: a phase and a rounded
# value are both floats.)
_POINT_BY_POINT = {
    **dict.fromkeys(_numpy_functions("round around fix real imag real_if_close nan_to_num"), ((0,), ())),
    **dict.fromkeys(_numpy_functions(
        "angle isreal iscomplex isposinf isneginf sinc i0 interp digitize isin"
    ), ((), (0,))),
    np.searchsorted: ((), (1,)), np.isclose: ((), (0, 1)), np.clip: ((0, 1, 2), ()),
    np.where: ((1, 2), (0,)), np.select: ((1, 2), (0,)), np.choose: ((1,), (0,)),
}
# Those that find a number type for all the arrays they are given.
_TYPE_FOR_ALL = {np.where, np.select, np.choose, "where"}
# xarray's methods that do.
_ARITHMETIC_METHODS = {
    "diff", "integrate", "cumulative_integrate", "prod", "cumprod", "quantile", "reduce", "coarsen", "weighted",
    "groupby", "groupby_bins", "resample", "rolling", "cumulative",
}


def _double(values):
    """Whole numbers (of an array or xarray data) as double. True/false stay."""
    return values.astype(np.float64) if values.dtype.kind in "iu" else values


def _sum_type(dtype):
    """The number type in which numbers of the type ``dtype`` are added up:
    whole numbers in 64 bits, on every computer. By itself NumPy 1 on Windows
    takes 32, and the sum of a camera image wrapped around. None: numpy's own."""
    return {"u": np.uint64, "i": np.int64, "b": np.int64}.get(dtype.kind)


def _counts_in_double(value, kinds: str = "iu"):
    """What a function of numpy is given, its waves of whole numbers as waves
    in double (as arrays, np.prod(w1, axis=0) lost the axes and the name).
    ``kinds``: "i" leaves those without a sign as they are."""
    if isinstance(value, Wave) and value.dtype.kind in kinds:
        return Wave._like([value], value._da.values.astype(np.float64))
    if type(value) in (list, tuple) and any(isinstance(item, Wave) for item in value):
        return type(value)(_counts_in_double(item, kinds) for item in value)
    return value


def _waves_of(values) -> list["Wave"]:
    """The waves in ``values``, also in a list: np.select([w1 > 0], [w1])."""
    parts = [_waves_of(value) if isinstance(value, (list, tuple)) else [value] for value in values]
    return [value for part in parts for value in part if isinstance(value, Wave)]


def _whole_types(value) -> set:
    """The number types of the waves of whole numbers in ``value``."""
    if isinstance(value, Wave):
        return {value.dtype} if value.dtype.kind in "iu" else set()
    if isinstance(value, (list, tuple)):
        return set().union(*map(_whole_types, value))
    return set()


def _fits(value, dtype: np.dtype, arrays: bool) -> bool:
    """Whether whole numbers of ``dtype`` can hold the numbers in ``value``
    (``arrays``: those of arrays, too)."""
    if isinstance(value, dict):
        return all(_fits(one, dtype, arrays) for one in value.values())
    if isinstance(value, (list, tuple)):
        return all(_fits(one, dtype, arrays) for one in value)
    if value is None or (np.ndim(value) and not arrays):
        return True
    numbers = np.asarray(_unwrap(value))
    if numbers.dtype == dtype or not numbers.size:
        return True
    if numbers.dtype.kind not in "iuf":
        return numbers.dtype.kind != "O"  # (a whole number beyond 64 bits)
    limits = np.iinfo(dtype)
    if not (numbers.min() >= limits.min and numbers.max() <= limits.max):  # (nor NaN)
        return False
    return numbers.dtype.kind != "f" or bool(np.all(numbers == np.floor(numbers)))


def _all_fit(function, args, kwargs, dtypes) -> bool:
    """Whether the numbers ``function`` (of _PUTTING) is given fit."""
    places, names = _PUTTING[function]
    values = [args[place] for place in places if place < len(args)] + [kwargs[name] for name in names if name in kwargs]
    return all(_fits(values, dtype, function not in _TYPE_FOR_ALL) for dtype in dtypes)


def _may_wrap(dtype: np.dtype) -> bool:
    """Whether arithmetic in this number type wraps around with the numbers of
    images: 8 and 16 bits, and all without a sign."""
    return dtype.kind == "u" or dtype.kind == "i" and dtype.itemsize < 4


_NO_NAME = re.compile(r"dim_\d+")  # xarray's names of axes that have none


def _without_axes(data: xr.DataArray) -> bool:
    """Whether xarray's data are a plain array (as a wave: _of_numpy), or a
    part of one: the axes of np.clip(w1, 0, 200)[0] are dim_1 and dim_2."""
    return not data.coords and not data.attrs and all(_NO_NAME.fullmatch(str(dim)) for dim in data.dims)


def _with_leading_axes(data: xr.DataArray, shape: tuple[int, ...], waves) -> xr.DataArray:
    """``data`` as a stack or 4D data of ``shape``, if only leading axes of
    length 1 are missing: w1[1] - dark has the metadata of w1, not those of
    the dark image, which is a stack of one layer."""
    missing = len(shape) - data.ndim
    if not 0 < missing <= len(AXES_4D) - data.ndim or shape != (1,) * missing + data.shape:
        return data
    if data.ndim < 2 or tuple(data.dims) != AXES_4D[-data.ndim:]:
        return data
    for axis in reversed(AXES_4D[-len(shape):-data.ndim]):
        # (The mean over the layers has no number of its own: that of the other.)
        other = next((wave._da for wave in waves if wave.shape == shape and axis in wave._da.coords), None)
        own = axis in data.coords or other is None
        data = data.expand_dims(axis) if own else data.expand_dims(axis).assign_coords({axis: other.coords[axis]})
    return data


# By thread: the function of numpy that is at work on a wave (``function``).
_IN_NUMPY = local()


class _ForNumpyOnly:
    """A method numpy finds, which looks for it in the class, and nobody who
    asks the wave: xarray keeps whatever has an ``__array_function__`` as it
    is, and xr.DataArray(w1) would hold the wave in place of its values."""

    def __init__(self, function) -> None:
        self._function = function

    def __get__(self, instance, owner=None):
        if instance is not None:
            raise AttributeError("__array_function__")
        return self._function


def _wrap(value, name: str = ""):
    """xarray results as waves, zero-dimensional results as numbers."""
    if isinstance(value, xr.DataArray):
        if value.ndim == 0:
            return value.values.item()
        return Wave(value, name=name)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    return value


# xarray's methods that give windows of a wave, to take the mean or so of.
_WINDOWS = {"rolling", "rolling_exp", "coarsen", "cumulative", "weighted"}


class _Windows:
    """What they give, and what is worked out of it as a wave: xarray's own
    data went on in a macro, and the next command took no such thing."""

    def __init__(self, made, wave: "Wave") -> None:
        self._made, self._wave = made, wave

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = getattr(self._made, name)
        if not callable(attribute):
            return attribute

        @functools.wraps(attribute)
        def call(*args, **kwargs):
            found = attribute(*_unwrap(args), **kwargs)
            if isinstance(found, xr.DataArray) and any(name in found.coords for name in _NUMBERS.values()):
                return self._wave._made_from_numbered(found)
            result = self._wave._result_of(found)
            if isinstance(result, Wave) and result.shape != self._wave.shape:
                result._layers, result._widths = None, (1.0, 1.0)  # (not layer for layer)
            return result

        return call

    def __iter__(self):
        return iter(self._made)

    def __len__(self) -> int:
        return len(self._made)

    def __dir__(self):
        return dir(self._made)

    def __repr__(self) -> str:
        return repr(self._made)


class _Count(int):
    """The least or largest count of an image: Python's whole number, exact
    however large (as numpy's, max() ** 5 of 16-bit counts wrapped around),
    with what scikit-image asks of numpy's (``image.max().astype(float)``)."""

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.int64(self), name)


def _axis_numbers(axis) -> bool:
    """Whether ``axis`` is numpy's: a number, or numbers. (Axes have names.)"""
    axes = axis if isinstance(axis, tuple) else (axis,)
    return bool(axes) and all(isinstance(one, (int, np.integer)) for one in axes)


# xarray's methods that take the axis first, as numpy's of the same name.
_BY_AXIS = {"var", "prod", "any", "all", "squeeze"}
# Methods of numpy's arrays that would change the values behind a wave's back.
_NOT_FOR_WAVES = {"resize", "setfield", "setflags"}


@functools.cache
def _public(kind: type) -> tuple[str, ...]:
    return tuple(name for name in dir(kind) if not name.startswith("_"))


class Wave(NDArrayOperatorsMixin):
    """A dataset's values with its axes, used like an Igor wave.

    Arithmetic is point by point, like Igor (numpy broadcasting rules), and
    the result keeps the axes and metadata of the first wave of matching
    shape. ``wave.xr`` gives the underlying xarray data for anything else.
    """

    __array_priority__ = 1000

    def __init__(
        self,
        data_array: xr.DataArray,
        *,
        name: str = "",
        item_id: str | None = None,
    ) -> None:
        self._da = data_array
        self.name = str(name)
        self.item_id = item_id
        # The files its values come from; an ADataset among them stands for a
        # dataset, whose files its own metadata have. Also through others: of
        # (a - b) / (a + b) those of both.
        self._files: tuple[str, ...] = ()
        # What Load gave, or layers of it, as they were read: each layer is
        # of its own file only.
        self._as_loaded = False
        # A part taken with w[i]: the wave, the index, and the wave's _values
        # then. It shares the wave's values. With a list of numbers for index
        # it is a copy, and None stands for the wave, which stayed in memory
        # with every one.
        self._part: tuple[Wave | None, Any, object] | None = None
        # Another one when all the values are worked out anew (w += 1): the
        # parts taken before keep those they have.
        self._values = object()
        # The line that read this wave is done: no change of it is kept.
        self._done = False
        # And its layers: what each was in the wave, and how many that had.
        # What the metadata say of each layer (its start voltage, its drift)
        # follows when they are asked for or stored (_own); a copy of them
        # for every w[i] would slow a loop down.
        self._layers: tuple[list[int], int] | None = None
        # How many of its pixels one here stands for, along x and y (2 and 2
        # of w[:, ::2, ::2]): the energy per pixel follows in the same way.
        self._widths: tuple[float, float] = (1.0, 1.0)

    # numpy protocol -------------------------------------------------------
    def _plain_numbers(self) -> None:
        """Values of it go on as plain numbers, which do not know their files
        (the mean of a dark image): the command notes them."""
        _TAKEN_OUT.update(dict.fromkeys(file for file in self._files if file))

    def __array__(self, dtype=None, copy=None):
        self._plain_numbers()
        values = self._da.values
        if copy:
            return np.array(values, dtype=dtype, copy=True)
        return np.asarray(values, dtype=dtype)

    @_ForNumpyOnly
    def __array_function__(self, function, types, args, kwargs):
        """numpy's functions do with a wave what they did without this, those
        that calculate with its counts in double, as the operators. What works
        point by point (np.where) has the wave's axes, as arithmetic: Normalise
        turned np.where(w1 > 0, w1, 0) upside down when the y axis of w1 runs
        down. Counts that another function hands on (np.concatenate) are a wave
        without axes, as those of the wave's methods: np.sort(w1) - 104 wrapped
        around as an array's. (Not within another of its functions, which goes
        on with the array.)"""
        if getattr(_IN_NUMPY, "function", None) is not None:
            return self._numpys(function, args, kwargs)
        # (A function of the user's within it does count: its waves are its own.)
        _IN_NUMPY.function = None if function in _WITH_A_FUNCTION or function is np.piecewise else function
        try:
            result = self._numpys(function, args, kwargs)
        finally:
            _IN_NUMPY.function = None
        given = (*args, *kwargs.values())
        # (Made in the number type it was told, or an array of the user's own.)
        if function in _OF_ITS_SHAPE or kwargs.get("dtype") is not None or any(result is value for value in given):
            return result
        held, lent = (
            _waves_of(given[place] for place in places if place < len(given))
            for places in _POINT_BY_POINT.get(function, ((), ()))
        )
        points = [*held, *lent]
        values = result._da.values if isinstance(result, Wave) else result  # (np.choose: by the wave's own method)
        if points and type(values) is np.ndarray and values.dtype.kind in "biufc":
            made = self._like(points, values)
            if isinstance(made, Wave):  # (of a single point: a number)
                made._give_unit(held[0] if held else None)
        else:
            made = _counts_as_waves(result, [value for value in given if isinstance(value, Wave)])
        if args and args[0] is self:
            def again(wave):
                part = function(wave, *args[1:], **kwargs)
                return part if isinstance(part, Wave) else Wave(xr.DataArray(part))

            made = self._seen(made, again)
        return made

    @staticmethod
    def _numpys(function, args, kwargs):
        implementation = getattr(function, "_implementation", function)
        if function in _FILLING and len(args) > 1 and isinstance(args[0], Wave) and _without_axes(args[0]._whole()._da):
            # numpy writes into an array only: a = np.copy(w1); np.putmask(a, a > 100, 0)
            filled, values = args[0], args[_FILLING[function]] if len(args) > _FILLING[function] else kwargs
            fits = filled.dtype.kind not in "iu" or _fits(values, filled.dtype, True)
            filled._make_room(filled.dtype if fits else np.dtype(np.float64))
            return implementation(*_unwrap(args), **{key: _unwrap(value) for key, value in kwargs.items()})
        if function in _ARITHMETIC:
            given = {
                key: kwargs.get(key, args[places[function]] if places.get(function, len(args)) < len(args) else None)
                for key, places in (("dtype", _DTYPE_PLACE), ("out", _OUT_PLACE))
            }
            out = given["out"]
            # An array of whole numbers to be filled takes no double: numpy's own.
            if given["dtype"] is None and not (isinstance(out, np.ndarray) and out.dtype.kind in "iu"):
                if function in _OF_ITS_SHAPE and args and isinstance(args[0], Wave):
                    if args[0].dtype.kind in "iu":
                        place = _DTYPE_PLACE[function]
                        if len(args) > place:
                            args = (*args[:place], np.float64, *args[place + 1:])
                        else:
                            kwargs = {**kwargs, "dtype": np.float64}
                    return implementation(*args, **kwargs)
                if function in _BETWEEN_NEIGHBOURS:
                    args = tuple(value if value is out else _counts_in_double(value, "i") for value in args)
                    kwargs = {key: value if value is out else _counts_in_double(value, "i") for key, value in kwargs.items()}
                    result = implementation(*args, **kwargs)
                    # (A count itself, as method="nearest" gives, goes on as double all the same.)
                    return result.astype(np.float64) if out is None and getattr(result, "dtype", np.dtype(float)).kind in "iu" else result
                counts = args, kwargs
                # (out itself, not a copy of it, is to be filled.)
                args = tuple(value if value is out else _counts_in_double(value) for value in args)
                kwargs = {key: value if value is out else _counts_in_double(value) for key, value in kwargs.items()}
                if function in _WITH_A_FUNCTION:
                    try:
                        return implementation(*args, **kwargs)
                    except TypeError:  # a function that takes whole numbers only (np.bincount): as they are
                        return implementation(*counts[0], **counts[1])
        elif function in _ADDING_UP and args and isinstance(args[0], Wave):
            if kwargs.get("dtype") is None and len(args) <= _DTYPE_PLACE[function]:
                kwargs = {**kwargs, "dtype": _sum_type(args[0].dtype)}
        elif function in _PUTTING and not _all_fit(function, args, kwargs, _whole_types((*args, *kwargs.values()))):
            places, names = _PUTTING[function]
            args = tuple(_counts_in_double(value) if place in places else value for place, value in enumerate(args))
            kwargs = {key: _counts_in_double(value) if key in names else value for key, value in kwargs.items()}
        if function in _PUTTING and _has_complex((*args, *kwargs.values())):
            places, names = _PUTTING[function]
            args = tuple(_beside_complex(value) if place in places else value for place, value in enumerate(args))
            kwargs = {key: _beside_complex(value) if key in names else value for key, value in kwargs.items()}
        return implementation(*args, **kwargs)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop("out", None)
        # where= with out=: numpy leaves the other points of out as they
        # were; computed apart, they were undefined values (and a wave as
        # the mask recursed).
        where = kwargs.pop("where", True)
        where = np.asarray(_unwrap(where)) if where is not True else True
        if method != "__call__":
            # A reduction's where= picks the points it takes: numpy's own.
            if where is not True:
                kwargs["where"] = where
            where = True
        if out is not None and isinstance(out[0], Wave):
            out[0]._follow()
        templates = [value for value in inputs if isinstance(value, Wave)]
        values = _unwrap(inputs)
        if kwargs.get("dtype") is None and (out is None or isinstance(out[0], Wave)):
            if method in ("__call__", "outer"):
                values = _in_double(ufunc, values)
            elif method in ("reduce", "accumulate", "reduceat") and ufunc in (np.subtract, np.multiply):
                values = (*_in_double(ufunc, values[:1]), *values[1:])  # (the others are places)
        if where is not True and out is None:
            kwargs["where"] = where
        result = getattr(ufunc, method)(*values, **kwargs)
        if out is not None:
            # In-place operators (``w += 1``) store the result in ``out``.
            target = out[0]
            current = np.asarray(_unwrap(target))
            if np.shape(result) != current.shape:
                # numpy refuses this; the wave became another size, without
                # its axes (img += s of a stack).
                raise ValueError(
                    f"operands could not be broadcast to the size of the wave "
                    f"{tuple(current.shape)} (the result is {tuple(np.shape(result))})"
                )
            if where is not True:
                result = np.where(where, result, current)
            if isinstance(target, Wave):
                target._change(result)
                target._whole()._made_of(target, *templates)
                return target
            np.copyto(target, result)
            return target
        if isinstance(result, tuple):
            return tuple(self._like(templates, part) for part in result)
        result = self._like(templates, result)
        if ufunc in _OF_ANGLES and isinstance(result, Wave):
            # cos(φ) in rad was averaged as an angle, by circular means.
            if str(result._da.attrs.get("units", "") or "").strip().casefold() in ANGLE_UNITS:
                del result._da.attrs["units"]
        elif ufunc in (np.multiply, np.add, np.subtract) and method == "__call__" and isinstance(result, Wave):
            # Plain numbers, a mask of 1 and 0 say, times an image or added to
            # it: in the image's unit. (Not the product of a wave's own layers:
            # counts times counts.)
            with_unit = [wave for wave in templates if wave._da.attrs.get("units")]
            if with_unit and not result._da.attrs.get("units"):
                result._give_unit(with_unit[0])
        return result

    @staticmethod
    def _like(templates: list["Wave"], result):
        if not isinstance(result, np.ndarray) or result.ndim == 0:
            for template in templates:
                template._plain_numbers()
            return result.item() if isinstance(result, np.ndarray) else result
        # (One without axes comes last: np.clip(w1, 0, 200) - w1 has those of w1.)
        for template in sorted(templates, key=lambda wave: _without_axes(wave._da)):
            data = _with_leading_axes(template._da, result.shape, templates)
            if data.shape == result.shape:
                wave = Wave(data.copy(deep=False, data=result), name=template.name)
                wave._layers, wave._widths = template._layers, template._widths
                if result.dtype.kind == "b":
                    # Yes and no are no quantity: (angle > 90) * image is in the image's unit.
                    wave._give_unit(None)
                return wave._made_of(template, *templates)
        return Wave(xr.DataArray(result))._made_of(*templates)

    def _give_unit(self, other: "Wave | None") -> None:
        """The unit of the values of ``other``; None: they are plain numbers."""
        self._da.attrs.pop("units", None)
        if other is not None and "units" in other._da.attrs:
            self._da.attrs["units"] = other._da.attrs["units"]

    def _made_of(self, *waves) -> "Wave":
        """This wave, whose values are made of those of ``waves``: their
        files are its files, too."""
        self._files = tuple(dict.fromkeys(file for wave in (self, *waves) if isinstance(wave, Wave) for file in wave._files))
        self._as_loaded = False
        return self

    def _own(self) -> xr.DataArray:
        """The data, a part's with the metadata of its own layers and pixels."""
        if self._layers is not None:
            layers, count = self._layers
            self._layers = None
            self._da = self._da.copy(deep=False)
            self._da.attrs = rearrange_layers(self._da.attrs, layers, n_images=count)
        if self._widths != (1.0, 1.0):
            widths, self._widths = self._widths, (1.0, 1.0)
            self._da = self._da.copy(deep=False)
            self._da.attrs = energy_per_pixel_to_new_pixels(self._da.attrs, *widths)
        return self._da

    def _as_shown(self) -> xr.DataArray:
        """The data as a dataset is given them, whose axes are in one order:
        the rows and columns are those the wave shows. (w.swapaxes(1, 2) was
        turned back by the names of its axes, without a word.)"""
        data = self._own()
        if not _axes_exchanged(data) or data.dtype.kind not in "biufc":
            return data
        axes, dims = AXES_4D[-data.ndim:], tuple(data.dims)
        if data.dtype.kind == "b":  # a mask, (w > 5).T: stored as 1 and 0
            data = data.astype(np.float64)
        if data.ndim == 4 and dims[0] != "t":  # chunks as rows, columns or layers: their values alone
            units = {key: value for key, value in data.attrs.items() if key == "units"}
            return xr.DataArray(data.values, dims=axes, attrs=units, name=data.name)
        order = "".join(reversed(dims[-3:] if data.ndim > 2 else ("z", *dims))).upper()
        stack = PyAthinaSession._as_stack(data, name=self.name or "wave")
        turned = stack.map_chunks(lambda chunk: rotate_axes(chunk, order)).data_array
        turned.name = data.name
        # What was drawn and measured on the old rows and columns.
        keep_drawing_keys(turned.attrs)
        if turned.coords["x"].attrs.get("units", "") != stack.axis_units("x"):
            forget_scale_bars(turned.attrs)
        return turned

    def _taken_from(self) -> "Wave | None":
        """The wave whose values these are part of; None for values of their
        own."""
        wave, _key, values = self._part or (None, None, None)
        return wave if wave is not None and wave._values is values else None

    def _whole(self) -> "Wave":
        """The wave whose values these are part of in the end, or itself."""
        wave = self
        while (whole := wave._taken_from()) is not None:
            wave = whole
        return wave

    def _follow(self) -> None:
        """A part taken before its wave became double (it had whole numbers)
        or a copy (its values were read on demand) is one of the new values."""
        wave = self._taken_from()
        if wave is not None:
            wave._follow()
            if not np.may_share_memory(self._da.values, wave._da.values):
                taken = self._part[1]
                part = taken(wave) if callable(taken) else wave[taken]
                self._da, self._layers, self._widths = part._da, part._layers, part._widths

    def _change(self, result: np.ndarray) -> None:
        """In-place arithmetic. That on a part changes the wave it was taken
        from, as in numpy (for _layer in w1: _layer -= _layer.mean()); the
        wave stayed as it was, without a word."""
        wave = self._whole()
        wave._as_loaded = self._as_loaded = False
        if wave is self or wave._done and not self._da.values.flags.writeable:
            self._set_values(result)
            self._part = None
            return
        self._make_room(result.dtype)
        self._da.values[...] = result

    def _make_room(self, dtype) -> None:
        """The wave these are part of can be written to, and takes values of
        ``dtype``: whole numbers become double."""
        wave = self._whole()
        if not wave._da.values.flags.writeable:
            wave._da = deep_copy(wave._da)
        own = wave._da.dtype
        if np.issubdtype(own, np.integer) and np.result_type(own, dtype) != own:
            wave._da = wave._da.astype(np.float64)
        self._follow()

    def _seen(self, part, again):
        """``part``, what a method (``again``) made of this wave: where numpy
        gives a view (reshape, ravel, swapaxes) a change of it in place is one
        of this wave, also of whole numbers, which become double."""
        if isinstance(part, Wave) and np.may_share_memory(part._da.values, self._da.values):
            part._part = (self, again, self._values)
        return part

    def _set_values(self, values) -> None:
        self._values = object()
        array = np.asarray(_unwrap(values))
        if array.shape == self.shape:
            self._da = self._da.copy(deep=False, data=array)
        else:
            self._da = xr.DataArray(array, attrs=dict(self._da.attrs))

    # array-like -------------------------------------------------------------
    @property
    def xr(self) -> xr.DataArray:
        self._plain_numbers()
        return self._own()

    @property
    def values(self) -> np.ndarray:
        self._plain_numbers()
        return self._da.values

    data = values

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._da.shape)

    @property
    def ndim(self) -> int:
        return self._da.ndim

    @property
    def size(self) -> int:
        return int(self._da.size)

    @property
    def dtype(self):
        return self._da.dtype

    @property
    def dims(self) -> tuple:
        if _without_axes(self._da):
            raise AttributeError("dims")  # (see __getattr__)
        return tuple(self._da.dims)

    @property
    def coords(self):
        return self._da.coords

    @property
    def attrs(self) -> dict:
        return self._own().attrs

    def __len__(self) -> int:
        return int(self._da.shape[0]) if self._da.ndim else 0

    def __iter__(self):
        if self.ndim == 1 and _without_axes(self._da):  # for n in np.unique(w1): its numbers, as quickly as an array's
            self._plain_numbers()
            for index in range(len(self)):
                yield self._da.values[index].item()
            return
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, key):
        key = _index(key, self._da.shape)
        try:
            part = self._picked(key) if _numpy_index(key) else _wrap(self._da[key], self.name)
        except (IndexError, TypeError, ValueError, KeyError):
            part = self._picked(key)
        if isinstance(part, Wave):
            part._files, part._as_loaded = self._files, self._as_loaded
            shared = np.may_share_memory(part._da.values, self._da.values)
            part._part = (self if shared else None, key, self._values)
            part._layers = self._layers
            layers = _numbers_taken(self._da, key, "z")
            if layers is not None:
                part._take_layers(self, layers.tolist())
            if "t" in self._da.dims or any(name in self._da.attrs for name in DRIFT_KEYS):
                part._drop_drift_of_others(self._da, key)
                part._mark_other_size(self._da)
            apart = _pixels_apart(self._da, key)
            part._widths = self._widths[0] * apart[0], self._widths[1] * apart[1]
        else:
            self._plain_numbers()
        return part

    def _take_layers(self, wave: "Wave", layers: list[int] | None) -> None:
        """This is made of those layers of ``wave``, and of their files (None:
        of layers that were none before, so nothing is known of any)."""
        count = wave._da.sizes["z"]
        before, count = wave._layers or (range(count), count)
        if layers is None or before is None:
            self._layers = None, count
            return
        self._layers = [before[layer] for layer in layers], count
        each = wave._da.attrs.get("source_files")
        if wave._as_loaded and len(wave._files) > 1 and isinstance(each, (list, tuple)) and len(each) == count:
            own = [str(Path(str(each[layer])).absolute()) for layer in self._layers[0]]
            others = {str(Path(str(file)).absolute()) for file in each} - set(own)
            self._files = tuple(file for file in wave._files if file not in others)

    def _drop_drift_of_others(self, whole: xr.DataArray, key) -> None:
        """The corrections saved with 4D data are those of one chunk, and any
        are in the rows and columns as they were: Drift composed its own with
        them, and Apply Saved moved another stack wrongly."""
        chunk = _numbers_taken(whole, key, "t") if "t" in whole.dims else None
        turned = any(
            numbers is not None and len(numbers) > 1 and numbers[1] < numbers[0]
            for numbers in (_numbers_taken(whole, key, axis) for axis in ("y", "x") if axis in whole.dims)
        )
        if turned or chunk is not None:
            self._da = self._da.copy(deep=False)
            self._da.attrs = without_drift_of_others(
                dict(self._da.attrs), None if turned else int(chunk[0]) if len(chunk) == 1 else -1
            )

    def _mark_other_size(self, whole: xr.DataArray) -> None:
        """A part of the rows or columns of ``whole``, or more of them: the
        saved drift corrections are of the pixels as they were."""
        sizes = [tuple(one.sizes.get(axis, 0) for axis in "yx") for one in (whole, self._da)]
        if sizes[0] != sizes[1] and any(name in self._da.attrs for name in DRIFT_KEYS):
            self._da = self._da.copy(deep=False)
            self._da.attrs = dict(self._da.attrs)
            drift_of_other_size(self._da.attrs, *sizes)

    def _selected(self, name: str, data: xr.DataArray, /, *args, **kwargs):
        """What xarray's method ``name`` picks or makes of the layers and
        pixels of ``data`` (its own, or as double), which it is told the
        numbers of."""
        numbered = _numbered(data)
        found = getattr(numbered, name)(*args, **kwargs)
        if name in ("roll", "shift"):  # the values alone move, not the coordinates
            by = {**((args[0] if args else kwargs.get("shifts")) or {}), **kwargs}
            for axis, number in _NUMBERS.items():
                if axis in found.dims:
                    moved = getattr(numbered.coords[number].variable, name)({axis: int(by.get(axis, 0))})
                    found = found.assign_coords({number: moved})
        if name == "pipe":
            if data is self._da:  # what the function changed in its data is changed in the wave
                self._da = _without_numbers(numbered)
            if not isinstance(found, xr.DataArray):
                return self._result_of(_without_numbers(found))
            for axis in ("t", "z"):
                # d - d[0]: xarray drops the numbers that differ, and the energies say the same.
                index, number = data.indexes.get(axis), _NUMBERS[axis]
                if axis in found.dims and number not in found.coords and index is not None:
                    if index.is_unique and index.equals(found.indexes.get(axis)):
                        found = found.assign_coords({number: numbered.coords[number].variable})
        part = self._made_from_numbered(found)
        if isinstance(part, Wave):
            part._as_loaded = self._as_loaded and name in _SELECTIONS
        return part

    def _made_from_numbered(self, found):
        """What xarray made of this wave with its numbers (_numbered): the
        layers go with what is recorded of them, and the energy per pixel is
        that of the pixels now (w.isel(x=slice(None, None, 2)) kept that of
        pixels half as wide)."""
        if not isinstance(found, xr.DataArray):
            return self._result_of(found)
        numbers = {
            axis: np.atleast_1d(found.coords[name].values) - _FIRST_NUMBER
            for axis, name in _NUMBERS.items() if name in found.coords
        }
        part = self._result_of(found.drop_vars([name for name in _NUMBERS.values() if name in found.coords]))
        if not isinstance(part, Wave):
            return part
        layers = numbers.get("z")
        if "z" in self._da.dims and (layers is None or layers.ndim != 1):  # (windows as an axis of their own)
            part._take_layers(self, None)
        elif layers is not None:
            count = self._da.sizes["z"]
            whole = np.rint(np.nan_to_num(layers, nan=-1.0))
            if not np.array_equal(whole, np.arange(count)) or not np.allclose(layers, whole, atol=1e-6, rtol=0.0):
                known = np.allclose(layers, whole, atol=1e-6, rtol=0.0) and bool(np.all((whole >= 0) & (whole < count)))
                part._take_layers(self, whole.astype(int).tolist() if known else None)
        widths = []
        for axis, before in zip("xy", self._widths):
            own, size = numbers.get(axis), self._da.sizes.get(axis, 0)
            if own is not None:  # (what a fill_value stands for is no pixel: 0 was one a million pixels away)
                own = np.where((own > -size - 1.0) & (own < 2.0 * size + 1.0), own, np.nan)
            steps = np.abs(np.diff(own)) if own is not None and own.ndim == 1 else np.zeros(0)
            steps = steps[np.isfinite(steps)]
            even = steps.size and steps[0] > 1e-6 and np.allclose(steps, steps[0], atol=1e-6, rtol=0.0)
            widths.append(before * round(float(steps[0]), 9) if even else before)
        part._widths = widths[0], widths[1]
        if any(own is not None and own.ndim == 1 and own.size > 1 and np.all(np.diff(own) < 0) for own in map(numbers.get, "xy")):
            part._da = part._da.copy(deep=False)  # mirrored, as w[:, :, ::-1]: the drift was of the old rows and columns
            part._da.attrs = without_drift_of_others(dict(part._da.attrs))
        elif "t" in self._da.dims:  # and w[1] has that of its own chunk alone
            chunks = numbers.get("t", np.zeros(0))
            if not np.array_equal(chunks, np.arange(self._da.sizes["t"])):
                own = int(chunks[0]) if chunks.size == 1 and float(chunks[0]).is_integer() else -1
                part._da = part._da.copy(deep=False)
                part._da.attrs = without_drift_of_others(dict(part._da.attrs), own)
        part._mark_other_size(self._da)
        return part

    def _picked(self, key):
        """The points a mask or lists of numbers pick: a plain array, which
        has no axes. Whole numbers of 8 or 16 bits and those without a sign as
        double, as in all arithmetic here: u[u > 100] *= 2 wrapped around. The
        others stay what they are: np.bincount(labels[labels > 0]) takes only
        whole numbers."""
        values = np.asarray(self._da.values[key])
        if values.ndim and _may_wrap(values.dtype):
            values = values.astype(np.float64)
        return _wrap(values)

    def __setitem__(self, key, value) -> None:
        self._whole()._as_loaded = self._as_loaded = False
        if isinstance(value, Wave):
            self._whole()._made_of(value)
        value = _unwrap(_beside_complex(value) if self.dtype.kind == "c" else value)
        # What numpy's functions made of counts takes values as an array does:
        # through its parts, and in its number type when that can hold them
        # (for _l in np.clip(w1, 0, 200): _l[_l > 100] = 0).
        plain = _without_axes(self._whole()._da)
        fits = plain and self.dtype.kind in "iu" and _fits(value, self.dtype, True)
        if self._part and (plain or callable(self._part[1])) and self._taken_from() is not None:
            self._make_room(self.dtype if fits else np.asarray(value).dtype)
            self._da.values[_index(key, self._da.shape)] = value
            return
        if self._part and not (plain and self._part[0] is None) and (
            not self._da.values.flags.writeable
            or (
                np.issubdtype(self._da.dtype, np.integer)
                and np.result_type(self._da.dtype, np.asarray(value).dtype) != self._da.dtype
            )
        ):
            # w[0][0][0] = 42: the part would be copied first, and the value
            # was lost without a word.
            raise TypeError(
                "this part of the wave cannot be changed through two brackets; "
                "give all indices in one: w[0, 0, 0] = value"
            )
        if not self._da.values.flags.writeable:
            # Values read on demand from a file: copy them at the first change.
            self._da = deep_copy(self._da)
        if not fits and np.issubdtype(self._da.dtype, np.integer) and (
            np.result_type(self._da.dtype, np.asarray(value).dtype) != self._da.dtype
        ):
            # Igor waves are floating point: a fractional or negative value
            # must not be truncated or wrap around in an integer image.
            self._da = self._da.astype(np.float64)
        self._da.values[_index(key, self._da.shape)] = value

    def __float__(self) -> float:
        self._plain_numbers()
        return float(np.asarray(self._da.values))

    def __int__(self) -> int:
        self._plain_numbers()
        return int(np.asarray(self._da.values))

    def __bool__(self) -> bool:
        return bool(np.asarray(self._da.values))

    def copy(self) -> "Wave":
        return Wave(deep_copy(self._own()), name=self.name)._made_of(self)

    # reductions (also used by np.mean(w), np.max(w), ...) --------------------
    def _reduce(self, operation, dim=None, *, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        if keepdims:
            kwargs["keepdims"] = True
        if axis is None and _axis_numbers(dim):
            dim, axis = None, dim  # w.mean(0), as in numpy
        some = {key: _unwrap(kwargs.pop(key)) for key in ("where", "initial") if key in kwargs}
        if operation == "sum" and _sum_type(self.dtype) is not None:
            kwargs["dtype"] = _sum_type(self.dtype)
        found = getattr(self._da, operation)(dim=dim, axis=axis, **kwargs)
        if some:  # numpy's own; NaN counts for nothing here too
            if dim is not None:
                axis = self._da.get_axis_num(dim)
            function = getattr(np, f"nan{operation}" if self._da.dtype.kind in "fc" else operation)
            found = found.copy(data=function(self._da.values, axis=axis, **kwargs, **some))
        if out is not None:  # (it stayed as it was, without a word)
            found, taker = np.asarray(found), np.asarray(out)
            whole = found.dtype.kind in "iub" and taker.dtype.kind in "iu"
            if taker.shape != found.shape or not (
                isinstance(out, Wave) or whole or np.can_cast(found.dtype, taker.dtype, "same_kind")
            ):  # numpy refuses these: it was repeated, or cut to whole numbers
                raise ValueError(
                    f"out= is {taker.dtype} of the size {taker.shape}: the result is {found.dtype} of the size {found.shape}"
                )
            out[...] = found
            return out
        return self._result_of(found)

    def _result_of(self, value):
        """_wrap of what xarray made of this wave."""
        result = _wrap(value, self.name)
        if isinstance(result, Wave):
            result._layers, result._widths = self._layers, self._widths
            result._files = self._files
        else:
            self._plain_numbers()
        return result

    def mean(self, dim=None, **kwargs):
        return self._reduce("mean", dim, **kwargs)

    def sum(self, dim=None, **kwargs):
        return self._reduce("sum", dim, **kwargs)

    def min(self, dim=None, **kwargs):
        return self._count(self._reduce("min", dim, **kwargs))

    def max(self, dim=None, **kwargs):
        return self._count(self._reduce("max", dim, **kwargs))

    @staticmethod
    def _count(value):
        """The least and the largest count of an image (see _Count)."""
        return _Count(value) if type(value) is int and abs(value) < 2**63 else value

    def std(self, dim=None, **kwargs):
        return self._reduce("std", dim, **kwargs)

    def median(self, dim=None, **kwargs):
        """The median of all points, or along an axis (by its name, or axis=0)."""
        return self._reduce("median", dim, **kwargs)

    # what xarray does in another way than numpy --------------------------------
    def argmax(self, axis=None, **kwargs):
        return self._as_numpy("argmax", axis, **kwargs)

    def argmin(self, axis=None, **kwargs):
        return self._as_numpy("argmin", axis, **kwargs)

    def argsort(self, axis=-1, **kwargs):
        return self._as_numpy("argsort", axis, **kwargs)

    def cumsum(self, axis=None, **kwargs):
        return self._as_numpy("cumsum", axis, **kwargs)

    def cumprod(self, axis=None, **kwargs):
        return self._as_numpy("cumprod", axis, **kwargs)

    def _as_numpy(self, name: str, axis, **kwargs):
        """numpy's method: xarray adds up along every axis where numpy counts
        through all points in a row, and warns of its argmax. By the name of an
        axis (``cumsum("z")``, ``dim="z"``) it is xarray's."""
        data = _double(self._da) if name == "cumprod" and kwargs.get("dtype") is None else self._da
        by_name = isinstance(axis, str) or "dim" in kwargs
        if name == "cumsum" and (by_name or isinstance(axis, tuple)) and kwargs.get("dtype") is None:
            kwargs["dtype"] = _sum_type(self.dtype)
        if by_name:
            dim = kwargs.pop("dim", axis)
            return self._result_of(getattr(data, name)(dim, **kwargs))
        if isinstance(axis, tuple):  # along several axes, which numpy cannot
            return self._result_of(getattr(data, name)(axis=axis, **kwargs))
        values = self._da.values
        if name in ("cumsum", "cumprod") and values.dtype.kind in "iub" and kwargs.get("dtype") is None:
            values = values.astype(np.float64)  # as all arithmetic of waves
        # NaN (the border a drift correction leaves) counts for nothing, as in
        # max() and sum(): numpy's argmax gave the place of the first NaN.
        skipping = name != "argsort" and values.dtype.kind in "fc" and bool(np.isnan(values).any())
        method = functools.partial(getattr(np, f"nan{name}"), values) if skipping else getattr(values, name)
        result = method(axis=axis, **{key: value for key, value in kwargs.items() if value is not None})
        if np.ndim(result) == 0:
            return result.item() if hasattr(result, "item") else result
        if name.startswith("arg") and axis is not None and np.shape(result) != self.shape:
            return self._along(result, axis)  # the layer of the maximum: an image with this one's scale
        return self._like([self], result)

    def _along(self, result: np.ndarray, axis: int) -> "Wave":
        """``result`` of a method along ``axis``, on the other axes."""
        place = axis % self.ndim
        others = self._da.isel({self._da.dims[place]: 0 if result.ndim < self.ndim else slice(0, 1)}, drop=True)
        return self._result_of(others.copy(deep=False, data=result))

    def dot(self, other, **kwargs):
        if isinstance(other, xr.DataArray):  # by the names of the axes: xarray's
            return self._result_of(_double(self._da).dot(_double(other), **kwargs))
        values = self._da.values, np.asarray(_unwrap(other))
        if kwargs.get("out") is None:
            values = tuple(_double(one) for one in values)
        result = _wrap(np.dot(*values, **kwargs))
        return result._made_of(self, other) if isinstance(result, Wave) else result

    def transpose(self, *axes, **kwargs):
        """Axes by number, as in numpy, or by name."""
        if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list))):
            axes = tuple(axes[0] or ())
        if axes and all(isinstance(axis, (int, np.integer)) for axis in axes):
            axes = tuple(self._da.dims[axis] for axis in axes)
        turned = self._result_of(self._da.transpose(*axes, **kwargs))
        return self._seen(turned, lambda wave: wave.transpose(*axes, **kwargs))

    @property
    def T(self):  # noqa: N802 (numpy's name)
        return self.transpose()

    def swapaxes(self, axis1, axis2):
        order = list(range(self.ndim))
        order[axis1], order[axis2] = order[axis2], order[axis1]
        return self.transpose(order)

    # in place: the wave itself changes, a part (w[0].sort()) in its wave
    def sort(self, axis=-1, **kwargs) -> None:
        self[...] = np.sort(self._da.values, axis=axis, **kwargs)

    def partition(self, kth, axis=-1, **kwargs) -> None:
        self[...] = np.partition(self._da.values, kth, axis=axis, **kwargs)

    def fill(self, value) -> None:
        self[...] = value

    def put(self, indices, values, mode="raise") -> None:
        changed = np.array(self._da.values, dtype=np.result_type(self.dtype, np.asarray(_unwrap(values))))
        changed.put(_unwrap(indices), _unwrap(values), mode=mode)
        self[...] = changed

    def _of_numpy(self, name: str):
        """What numpy's arrays have and xarray's do not (reshape, flatten,
        take…): numpy's own. An array it gives is a wave without axes, since
        its points may be at other places, and counts in double as any wave."""
        attribute = getattr(self._da.values, name)
        if not callable(attribute):
            return attribute

        def call(*args, **kwargs):
            result = attribute(*_unwrap(args), **{key: _unwrap(value) for key, value in kwargs.items()})
            if isinstance(result, np.ndarray) and result.ndim and result.dtype.kind in "biufc":
                made = Wave(xr.DataArray(result))._made_of(self, *args)
                return self._seen(made, lambda wave: getattr(wave, name)(*args, **kwargs))
            return result

        call.__doc__ = getattr(attribute, "__doc__", None)
        return call

    def __dir__(self):
        return sorted({*super().__dir__(), *_public(np.ndarray), *_public(xr.DataArray)} - _NOT_FOR_WAVES)

    def as_dataset(self):
        """Its values as a dataset is given them (session.add): with its axes,
        or a plain array."""
        return _storable(self)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ("dims", "variable", "encoding") and _without_axes(self._da):
            # xarray asks for these: w1.xr - np.clip(w1, 0, 9) is point by
            # point, as with any array, not by the names of axes it has not.
            raise AttributeError(name)
        if name == "loc":
            return _Loc(self)
        try:
            attribute = getattr(self._da, name)
        except AttributeError:
            if name in _NOT_FOR_WAVES or not hasattr(np.ndarray, name):
                raise AttributeError(f"a wave has no {name!r}") from None
            return self._of_numpy(name)
        if callable(attribute):

            def call(*args, **kwargs):
                if name in _BY_AXIS and len(args) == 1 and _axis_numbers(args[0]):
                    args, kwargs = (), {"axis": args[0], **kwargs}  # w.any(0), as in numpy
                data = self._da
                # (A quantile lies between two neighbours: without a sign nothing wraps around.)
                if name in _ARITHMETIC_METHODS and self.dtype.kind in ("i" if name == "quantile" else "iu") and kwargs.get("dtype") is None:
                    data = _double(data)
                elif name in _PUTTING and not _all_fit(name, args, kwargs, _whole_types(self)):
                    data = _double(data)
                args = _unwrap(args)
                if name == "where" and _has_complex((data, *args, *kwargs.values())):
                    data, args = _beside_complex(data), (*args[:1], *map(_beside_complex, args[1:2]), *args[2:])
                    kwargs = {key: _beside_complex(value) if key == "other" else value for key, value in kwargs.items()}
                dropping = name == "where" and (kwargs.get("drop") or len(args) > 2 and args[2])
                if name in _SELECTIONS or name in _REARRANGING or name == "pipe" or dropping:
                    return self._selected(name, data, *args, **kwargs)
                if name == "weighted":  # the sum of the weights wraps around, too
                    args = [_double(one) if isinstance(one, xr.DataArray) else one for one in args]
                    kwargs = {key: _double(one) if isinstance(one, xr.DataArray) else one for key, one in kwargs.items()}
                data = _numbered(data) if name == "coarsen" else data
                result = (attribute if data is self._da else getattr(data, name))(*args, **kwargs)
                return _Windows(result, self) if name in _WINDOWS else self._result_of(result)

            call.__doc__ = getattr(attribute, "__doc__", None)
            return call
        return self._result_of(attribute)

    def __str__(self) -> str:
        return str(self._da.values) if _without_axes(self._da) else repr(self)

    def __repr__(self) -> str:
        if _without_axes(self._da):  # np.unique(w1): its numbers, as an array's
            return repr(self._da.values)
        label = f"'{self.name}'" if self.name else "(unsaved)"
        axes = []
        for dim, size in zip(self._da.dims, self._da.shape):
            text = f"{dim}={size}"
            if dim in self._da.coords and size:
                values = np.asarray(self._da.coords[dim].values)
                if np.issubdtype(values.dtype, np.number):
                    units = self._da.coords[dim].attrs.get("units", "")
                    text += f" [{values[0]:.6g}…{values[-1]:.6g}{' ' + units if units else ''}]"
            axes.append(text)
        return f"<Wave {label} {', '.join(axes)} {self._da.dtype}>"


def _counts_as_waves(result, waves: list[Wave]):
    """What a function of numpy made of ``waves``, its arrays of counts as
    waves without axes, and a single count as Python's whole number."""
    if type(result) is np.ndarray and result.ndim and _may_wrap(result.dtype):
        return Wave(xr.DataArray(result))._made_of(*waves)
    if isinstance(result, np.integer) and _may_wrap(result.dtype):
        return _Count(result)
    if type(result) in (list, tuple):
        return type(result)(_counts_as_waves(one, waves) for one in result)
    if isinstance(result, tuple) and hasattr(result, "_fields"):  # np.unique_counts
        return type(result)(*(_counts_as_waves(one, waves) for one in result))
    return result


def _axes_exchanged(data: xr.DataArray) -> bool:
    """Whether data have a dataset's axes in another order: w[0].T,
    np.moveaxis(w, 0, 2)."""
    axes = AXES_4D[-data.ndim:]
    return data.ndim > 1 and data.dims != axes and set(data.dims) == set(axes)


def _exchange_recorded(attrs: dict, data: xr.DataArray) -> dict:
    """``attrs`` of a wave with ``data`` as it is shown (Wave._as_shown): their
    history says which axes were exchanged, for Rotate by FoVRot."""
    if not _axes_exchanged(data):
        return attrs
    order = "".join(str(axis) for axis in data.dims[::-1]).upper()
    before = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    return {**attrs, IMAGE_OPERATIONS_METADATA_KEY: [
        *(before if isinstance(before, list) else [before]),
        {"operation": "rotate_axes", "permutation": f"{order}Z" if data.ndim == 2 else order, BY_COMMAND: True},
    ]}


def _storable(value):
    """Return data that can become a wave, or ``None``."""
    if isinstance(value, Wave):
        data = value._as_shown()
        if _without_axes(data):  # w1 = np.clip(w1, 0, 200) keeps the axes of w1, as with any array
            data = data.values
    elif isinstance(value, xr.DataArray):
        data = value
    elif isinstance(value, np.ndarray):
        data = masked_as_nan(value)
    else:
        return None
    if not 1 <= data.ndim <= 4:
        return None
    # (NumPy counts differences of times, "m", as whole numbers: no dataset
    # holds them, and dt = t - t[0] is a variable as t is.)
    if data.dtype.kind == "m" or not (
        np.issubdtype(data.dtype, np.number) or data.dtype == np.bool_
    ):
        return None
    if data.dtype == np.bool_:
        data = data.astype(np.float64)
    return deep_copy(data) if isinstance(data, xr.DataArray) else np.array(data)


def wave_alias(name: str) -> str:
    """Python name for a dataset name (``source [bin]`` → ``source_bin``)."""
    alias = re.sub(r"\W+", "_", str(name)).strip("_")
    if not alias:
        return ""
    if alias[0].isdigit():
        alias = f"w_{alias}"
    if keyword.iskeyword(alias):
        alias = f"{alias}_"
    return alias


# --------------------------------------------------------------- namespace


class WaveNamespace(dict):
    """Console namespace that finds waves by name and stores assignments.

    Plain variables live in the dict itself; waves are looked up (as fresh
    copies) only when a name is missing, so they never go stale.
    """

    def __init__(self, console: "WaveConsole") -> None:
        super().__init__()
        self._console = console

    def __missing__(self, key):
        value = self._console._lookup(key)
        if value is _NOT_FOUND:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value) -> None:
        if self._console._assign(key, value):
            dict.pop(self, key, None)
            return
        super().__setitem__(key, value)

    def update(self, *args, **kwargs) -> None:
        """Arrays are stored as if typed (IPython's %run gives the names of a
        script like this); the rest are variables, whatever a wave is called."""
        for key, value in dict(*args, **kwargs).items():
            if isinstance(value, (Wave, np.ndarray, xr.DataArray)):
                self[key] = value
            else:
                super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        if dict.__contains__(self, key):
            super().__delitem__(key)
            return
        if self._console.find_wave(key) is not None:
            # Printed: Python would make "name 'w' is not defined" of any error.
            self._console.write(f"'{key}' is a wave; use KillWaves({key}) to remove it.\n")
            return
        raise KeyError(key)


class WavesByName(dict):
    """The names of a notebook (athina's Jupyter kernel): the datasets of the
    current data folder, a copy of each, and the console's commands are there
    by name, but what the notebook assigns stays its own. (``session.add``
    makes a dataset.)"""

    def __init__(self, console: "WaveConsole") -> None:
        super().__init__()
        self._console = console
        self._read: dict[str, tuple[Wave, xr.DataArray]] = {}  # in this cell, and what it was then

    def __missing__(self, key):
        # A dataset "Sum" or the command Print is not sum() or print(), and
        # the search for one took longer than the function itself.
        value = _NOT_FOUND if not isinstance(key, str) or hasattr(builtins, key) else self._console._lookup(key)
        if value is _NOT_FOUND:
            raise KeyError(key)
        if isinstance(value, Wave) and self._read.get(key, (None,))[0] is not value:
            self._read[key] = value, self._console.as_read(value)
        return value

    def end_cell(self) -> None:
        """A wave the cell changed in place (``w1[0] = 0``) is the notebook's
        own from now on, as one it assigned: the next cell read the dataset
        anew, and the change was gone without a word."""
        read, self._read = self._read, {}
        for name, (wave, before) in read.items():
            if name in self:
                continue
            values = np.asarray(before.values)
            same = np.may_share_memory(wave.values, values) or (
                wave.shape == values.shape and _same_values(values, wave.values)
            )
            if not same or not _same_axes_and_attributes(before, wave._da):
                dict.__setitem__(self, name, wave)
        self._console.end_cell()


class _Told:
    """``ls`` and ``pwd`` tell what they are asked also without parentheses,
    as in a shell (Python showed ``<function WaveList at 0x…>``)."""

    def __init__(self, function) -> None:
        functools.update_wrapper(self, function)
        self._function = function

    def __call__(self):
        return self._function()

    def __repr__(self) -> str:
        said = io.StringIO()
        with redirect_stdout(said):
            answer = self._function()
        return said.getvalue().rstrip() if answer is None else str(answer)


_NOT_FOUND = object()


class _Step(list):
    """What one command changed, for Undo(). Its ``number`` tells which
    steps came after it."""

    def __init__(self, entries, number: int) -> None:
        super().__init__(entries)
        self.number = number


_RESERVED = {"session", "data", "np", "xr", "Wave", "__builtins__", "__name__"}


# ------------------------------------------------------------------ console


@contextmanager
def _printed_errors():
    handler, sys.excepthook = sys.excepthook, sys.__excepthook__
    try:
        yield
    finally:
        sys.excepthook = handler


class WaveConsole(code.InteractiveConsole):
    """Python console where datasets are waves, as in Igor's command line."""

    def __init__(
        self,
        session: PyAthinaSession,
        extra: dict | None = None,
        *,
        mode: str = "python",
    ) -> None:
        self.session = session
        self.mode = "python"
        self._igor = None  # IgorRuntime, made when first needed
        self.folder_commands = FolderCommands(self)  # cd raw, mkdir test1 ...
        self._short_words: dict[str, object] = {}  # ls, cd and pwd as functions
        self._cache: dict[str, Wave] = {}
        self._read_from: dict[str, xr.DataArray] = {}  # what those of _cache are copies of
        self._accessed: list[str] = []
        self._transaction: list[tuple] = []
        self._cells_of = session.experiment  # (of a notebook, see end_cell)
        self._running_in = 0  # the thread of the command at work
        self._running = False  # a command, which has its own undo step only at its end
        self._undo_stack: list[_Step] = []
        self._steps_made = 0
        # What each wave looked like when the console last left it, and how
        # often something else changed it in between: Undo puts back only
        # what no menu or window has worked on since.
        self._known: dict[str, object] = {}
        self._generation: dict[str, int] = {}
        self._command_text = ""
        self._igor_line = False
        # (name, runs): the window with Cancel while Run(...) runs a macro.
        self.macro_goes_on: Callable | None = None
        self.in_run = False  # in a macro that Run runs
        self._macro = ""  # the text of the macro that runs
        # The user's own functions (pyathina.macros.MacroFile), known here by
        # their names, too; and the text of those this command has used.
        self.macro_file = None
        self.returned: tuple | None = None  # (which part of a macro's result is stored now,)
        self._macros_used: dict[str, str] = {}
        self._on_the_way = ""
        self._changed_name = ""  # of the dataset that a line changed in place, for its history
        self._layer_progress: Callable[[int, int], None] | None = None
        self._typed: str | None = None  # what runs now, as it was typed
        self._typed_lines: list[str] = []
        # By folder, dataset (item id) and name: what else it is called here.
        self._short_names: dict[tuple[str, str, str], str] = {}
        self._helpers: dict[str, Callable] = {}
        # The commands' own spellings (Smooth, W, cd): only these are not
        # stored as waves when assigned to.
        self._helper_names: set[str] = set()
        # The commands that came later (Load, Drift, XMCD ...): a dataset or a
        # variable that has such a name keeps it.
        self.later_commands: dict[str, Callable] = {}
        self.files_read: list[str] = []  # by Load in this command
        namespace = WaveNamespace(self)
        dict.__setitem__(namespace, "__builtins__", builtins)
        dict.__setitem__(namespace, "__name__", "__console__")
        super().__init__(namespace)
        self._extra = dict(extra or {})
        self.install_names()
        self.set_mode(mode)

    def is_taken(self, name: str) -> bool:
        """Whether a dataset or a variable of the user's has this name. (ls, cd
        and pwd are functions of the console's own.)"""
        value = dict.get(self.locals, name, _NOT_FOUND)
        if value is _NOT_FOUND:
            return self.find_wave(name) is not None
        return not self.is_own_word(name, value)

    def is_own_word(self, name: str, value) -> bool:
        """Whether ``value`` is ls, cd or pwd as the console made it."""
        return self._short_words.get(name, _NOT_FOUND) is value

    def store_changes(self, item_ids: Iterable[str]) -> None:
        """Store what this command has changed in place until now (``w1[0] = 0``)
        of these datasets; it goes on with the same waves."""
        waves = self._cache
        self._cache = {item_id: waves[item_id] for item_id in item_ids if item_id in waves}
        try:
            self._commit_changed_waves()
        finally:
            self._cache = waves

    def rename(self, item: ExperimentItem, name: str) -> None:
        """Give a dataset another name. The mark of a saved profile takes it
        too, in its attributes: the wave that this command goes on with gets
        them (it brought the old mark back as it was stored)."""
        held = self._cache.get(item.item_id) if self._running else None
        if held is not None:
            self.store_changes([item.item_id])
        self.session.rename(item, name)
        if held is not None:
            now = item.full_stack.data_array if item.full_stack is not None else item.profile
            held._da.attrs = deepcopy(dict(now.attrs))
            held.name = item.name

    def put_folder(self, folder_id: str, parent_id: str, name: str) -> str:
        """Move a data folder and name it, in one step. The name it has now:
        with a number, when another one is called so there."""
        around = self.experiment.get_folder(parent_id)
        while around is not None:
            if around.folder_id == folder_id:
                raise ValueError(f"{around.name} cannot go into itself.")
            around = self.experiment.get_folder(around.parent_id) if around.parent_id is not None else None
        free = self._free_folder_name(name, parent_id, folder_id)
        # (By another name on the way, which neither place has.)
        self.experiment.rename_folder(folder_id, uuid4().hex)
        self.experiment.move_folder(folder_id, parent_id)
        self.experiment.rename_folder(folder_id, free)
        return free

    def _free_folder_name(self, name: str, parent_id: str, but_for: str = "") -> str:
        used = {one.name.casefold() for one in self.experiment.folders(parent_id) if one.folder_id != but_for}
        free, number = name, 0
        while free.casefold() in used:
            free, number = f"{name}_{number}", number + 1
        return free

    def remove_folder(self, folder_id: str) -> None:
        """Remove a data folder with all that is in it, for Undo() to bring
        back. ValueError when a dataset in it has to stay (it is being drift
        corrected; the menus refuse such a folder too)."""
        refused = self.session.removal_refused
        for item_id in self.experiment.descendant_item_ids(folder_id) if refused is not None else ():
            item = self.experiment.get(item_id)
            said = refused(item) if item is not None else None
            if said:
                raise ValueError(said)
        current = self.experiment.current_folder_id
        folders, removed = self.experiment.remove_folder(folder_id)
        # Where one was, if that went with it: Undo() goes back there.
        was_in = current if any(folder.folder_id == current for folder in folders) else None
        self._transaction.append(("folder_remove", folders, removed, was_in))
        for item in removed:
            self._cache.pop(item.item_id, None)
            self.session._notify_changed(item)  # its windows close, as after KillWaves
        self.session._notify_changed(None)

    def install_names(self) -> None:
        """The commands and what else is there from the start."""
        self._install_helpers()
        from pyathina.macros import SessionOfConsole

        for key, value in {
            "session": SessionOfConsole(self),
            "data": self.session.datasets,
            "np": np,
            "xr": xr,
            "Wave": Wave,
            **self._extra,
        }.items():
            dict.__setitem__(self.locals, key, value)

    def make_way(self) -> None:
        """The later commands are no variables: :meth:`_lookup` finds them,
        after the datasets, one of which may be called so (in any case, or
        "XMCD (%)" as XMCD), as it was before there was the command."""
        for name, function in self.later_commands.items():
            if dict.get(self.locals, name) is function:
                dict.pop(self.locals, name)

    def command_names(self) -> list[str]:
        """The names :meth:`install_names` gives."""
        return [*self._helper_names, "session", "data", "np", "xr", "Wave", "help", "input", *self._extra]

    # ----------------------------------------------------------------- modes
    def set_mode(self, mode: str) -> None:
        """``"python"`` or ``"igor"``; waves and variables stay."""
        if mode not in MODES:
            raise ValueError(f"Unknown console mode: {mode!r}")
        if mode == self.mode:
            return
        self.resetbuffer()
        self.mode = mode

    @property
    def igor(self):
        """The Igor Pro emulation runtime."""
        if self._igor is None:
            from pyathina.igor_runtime import IgorRuntime

            self._igor = IgorRuntime(self)
        return self._igor

    # -------------------------------------------------------------- running
    def push(self, line: str, *args, **kwargs) -> bool:
        if self.mode == "igor":
            # Igor's command line is one line: nothing continues.
            self.resetbuffer()
            self.run_igor_line(line)
            return False
        # Folder commands as calls, also in a block, whose lines come one by one.
        before = "\n".join(self.buffer).split("\n") if self.buffer else []
        self._typed_lines = [*(self._typed_lines if before else ()), line]
        lines = translated("\n".join([*before, line]), self.is_taken).split("\n")
        self._typed = "\n".join(self._typed_lines)
        try:
            return super().push("\n".join(lines[len(before) :]), *args, **kwargs)
        finally:
            self._typed = None

    def run_igor_line(self, line: str) -> None:
        """Run one Igor command line, whatever the console's mode (the
        Waves dialogs' Do It): one undo step, as typed in Igor mode."""
        self._command_text = line
        self._igor_line = True
        try:
            with self._command():
                try:
                    self.igor.execute_line(line)
                except KeyboardInterrupt:  # Cancel in the window of a long command
                    self.showtraceback()
        finally:
            self._igor_line = False

    def forget_read(self) -> None:
        """The next time a wave is read, it is as it is then."""
        self._cache.clear()
        self._read_from.clear()
        self._accessed = []

    def read_again(self) -> None:
        """The waves read in this line have the values of their datasets again:
        a macro that failed had changed one, which was stored at the end."""
        for item_id, wave in self._cache.items():
            item = self.experiment.get(item_id)
            if item is not None and not self.is_as_stored(wave):
                wave._da = deep_copy(item.full_stack.data_array if item.full_stack is not None else item.profile)
                wave._values = object()

    def line_done(self) -> None:
        """A line of a command of several lines is done (a statement of a
        cell): what it changed is stored, and the next one reads the waves
        anew, as when they are typed one after the other. (``w1[0] = 0`` and
        then ``session.save()`` saved w1 as it was; ``_bg = w1[0]`` and then
        ``_bg /= 2`` changed w1.)"""
        if not self._running:
            return
        self._commit_changed_waves()
        for wave in self._cache.values():
            wave._done = True
        self.forget_read()

    @contextmanager
    def command(self, text: str, *, macro: str = ""):
        """A command that runs elsewhere (a cell of IPython) with the names of
        this console: what it changes is stored as it ends, one undo step.
        ``macro``: the text of the macro that it runs, for the history."""
        self._command_text = text
        self._macro = macro
        failed = None
        try:
            with self._command(), xr.set_options(keep_attrs=True):
                try:
                    yield
                except Exception as exc:  # not of the user's cell: IPython shows those
                    failed = exc
        finally:  # (Cancel and exit() are no Exceptions: the next lines were recorded as the macro)
            self._macro = ""
        if failed is not None:
            raise failed

    def runsource(self, source, filename="<console>", symbol="single"):
        # History and provenance keep the line as typed.
        self._command_text = self._typed or source
        return super().runsource(source, filename, symbol)

    def runcode(self, compiled) -> None:
        with self._command():
            try:
                with xr.set_options(keep_attrs=True):
                    exec(compiled, self.locals)
            except SystemExit:
                self.write("exit() is not available in the athina console.\n")
            except BaseException:
                self.showtraceback()

    # An error in what was typed is printed, as Python's own console prints
    # it. Python gives it to the program's handler of unexpected errors where
    # there is one: athina's opened "Unexpected error" for every typing error.
    def showtraceback(self) -> None:
        error = sys.exc_info()[1]
        if hasattr(error, "_render_traceback_"):  # "cd: there is no data folder raw.", "Cancelled."
            self.write("\n".join(error._render_traceback_()) + "\n")
            forget_error(error)
            return
        with _printed_errors():
            super().showtraceback()
        self.write(self.name_taken(error))
        forget_error(error)

    def name_taken(self, error) -> str:
        """What is said after the error of a line like XMCD(a, b) where a
        dataset is called xmcd, as athina calls its results: the name is the
        dataset's then (:meth:`make_way`), and Python says no more than that a
        Wave is not callable. "" for other errors."""
        if not isinstance(error, TypeError) or "'Wave' object is not callable" not in str(error):
            return ""
        for name in self.later_commands:
            item = self.find_wave(name)
            if item is not None and re.search(rf"\b{name}\s*\(", self._command_text):
                return f"The name {name} is that of your dataset {item.name} here. Rename the dataset to use the command {name}(...).\n"
        return ""

    def showsyntaxerror(self, *args, **kwargs) -> None:
        error, typed = sys.exc_info()[1], "\n".join(self._typed_lines).split("\n")
        if isinstance(error, SyntaxError) and CALL in (error.text or "") and 0 < (error.lineno or 0) <= len(typed):
            # The line as it was typed; the place in it is of the call.
            error.text, error.offset, error.end_offset = typed[error.lineno - 1], None, None
        with _printed_errors():
            super().showsyntaxerror(*args, **kwargs)

    @contextmanager
    def _command(self):
        """One command: collect its changes into one undo step."""
        self.make_way()
        self.files_read = []
        _TAKEN_OUT.clear()
        self._macros_used = {}
        self._cache.clear()
        self._accessed = []
        self._transaction = []
        self.session.made[get_ident()] = []
        self._running, self._running_in = True, get_ident()
        try:
            yield
        except Exception:
            self.showtraceback()
        finally:
            try:
                self._commit_changed_waves()
            except Exception:
                self.showtraceback()
            finally:  # (athina does not end while a command runs)
                self._running = False
            self._end_step()
            self.session.made.pop(get_ident(), None)
            for wave in self._cache.values():
                wave._done = True
            self._cache.clear()
            self._read_from.clear()

    def _end_step(self) -> None:
        """What was changed until now is one step for Undo."""
        self._record_made()
        if self._transaction:
            self._steps_made += 1
            self._transaction = _Step(self._transaction, self._steps_made)
            self._undo_stack.append(self._transaction)
            self._limit_undo()
            self._remember_waves(self._transaction)
        self._transaction = []

    def _record_made(self) -> None:
        """What session.add and session.apply have made belongs to the step
        too: Undo() took back the command before them instead."""
        made = self.session.made.get(get_ident())
        if made:
            known = {entry[1] for entry in self._transaction if entry[0] == "add"}
            self._transaction += [
                ("add", item_id) for item_id in made
                if item_id not in known and self.experiment.get(item_id) is not None
            ]
            made.clear()

    def end_cell(self) -> None:
        """A cell of a notebook, whose commands act at once, has ended: they
        are one step for its Undo(), and waves are read anew. (Undo said
        "Nothing to undo", and what KillWaves removed stayed in memory.)"""
        if self._cells_of is not self.experiment:  # another one was opened
            self._cells_of, self._transaction = self.experiment, []
            self.forget_undo()
        self._end_step()
        self.session.made[get_ident()] = []
        self.files_read = []
        _TAKEN_OUT.clear()
        self.forget_read()

    def _limit_undo(self) -> None:
        """The newest steps, as many as UNDO_DEPTH and UNDO_MEMORY allow; the
        last one always stays."""
        most = UNDO_MEMORY * (physical_memory() or 2**41)
        kept = size = 0
        for step in reversed(self._undo_stack[-UNDO_DEPTH:]):
            size += _step_nbytes(step)
            if kept and size > most:
                break
            kept += 1
        del self._undo_stack[:-kept]

    # --------------------------------------------------------------- lookup
    @property
    def experiment(self):
        return self.session.experiment

    def _current_folder_id(self) -> str:
        return self.experiment.current_folder_id

    def find_wave(self, name: str, folder_id: str | None = None) -> ExperimentItem | None:
        folder = folder_id or self._current_folder_id()
        key = composed(name).casefold()
        items = self.experiment.items(folder)
        for item in items:
            if item.name.casefold() == key:
                return item
        short_names = self.short_names(folder)
        for item in items:
            if short_names[item.name.casefold()].casefold() == key:
                return item
        return None

    def short_names(self, folder_id: str, unstored: Iterable[ExperimentItem] = ()) -> dict[str, str]:
        """By name (any case), the alias of each wave of a folder, and of
        ``unstored`` ones that will be in it. Of two that would have the same
        one the first in the list has it, the others get a number behind it
        ("XAS mu+" and "XAS mu-": XAS_mu and XAS_mu__2), never the name of
        another wave. As long as a wave exists its alias means no other.
        (Two underscores: XAS_mu_2 = … is to make a new wave.)"""
        items = {item.name.casefold(): item for item in self.experiment.items(folder_id)}
        for item in unstored:
            items.setdefault(item.name.casefold(), item)
        ids = {item.item_id for item in items.values()}
        given = self._short_names
        for key in list(given):
            folder, item_id, name = key
            gone = item_id not in ids and self.experiment.get(item_id) is None
            # Or another wave is called so by now.
            if gone or (folder == folder_id and given[key] != name and given[key].casefold() in items):
                del given[key]
        keys = {lowered: (folder_id, item.item_id, item.name) for lowered, item in items.items()}
        taken = {*items, *(short.casefold() for key, short in given.items() if key[0] == folder_id)}
        repeated = []
        for key in keys.values():
            if key not in given:
                short = wave_alias(key[2])
                if short not in ("", key[2]) and short.casefold() in taken:
                    repeated.append(key)
                else:
                    given[key] = short
                    taken.add(short.casefold())
        for key in repeated:
            first, number = wave_alias(key[2]), 2
            while f"{first}__{number}".casefold() in taken:
                number += 1
            given[key] = f"{first}__{number}"
            taken.add(given[key].casefold())
        return {lowered: given[key] for lowered, key in keys.items()}

    def _wave_for(self, item: ExperimentItem) -> Wave:
        cached = self._cache.get(item.item_id)
        if cached is not None:
            return cached
        data = item.full_stack.data_array if item.full_stack is not None else item.profile
        self._read_from[item.item_id] = data
        if np.asarray(data.values).flags.writeable:
            data = deep_copy(data)
        else:
            # Read-only values (a large file read on demand) are shared until
            # the first change (Wave.__setitem__ copies them then).
            data = data.copy(deep=False)
            data.attrs = deepcopy(dict(data.attrs))
        wave = Wave(data, name=item.name, item_id=item.item_id)
        read = ADataset()
        read.item_id = item.item_id
        wave._files = (read,)
        self._cache[item.item_id] = wave
        if item.item_id not in self._accessed:
            self._accessed.append(item.item_id)
        return wave

    def own_copy(self, item: ExperimentItem) -> Wave:
        """A wave of a dataset, whose changes are not stored in it at the end
        of the command."""
        cached = self._cache.pop(item.item_id, None)
        wave = self._wave_for(item)
        self._cache.pop(item.item_id, None)
        if cached is not None:
            self._cache[item.item_id] = cached
        return wave

    def is_as_stored(self, wave: Wave) -> bool:
        """Whether a wave has the values and axes of its dataset, which is
        still there."""
        item = self.experiment.get(wave.item_id) if wave.item_id is not None else None
        if item is None:
            return False
        stored = item.full_stack.data_array if item.full_stack is not None else item.profile
        return stored.shape == wave.shape and _same_values(np.asarray(stored.values), wave._da.values) and (
            _same_axes_and_attributes(stored, wave._da)
        )

    def as_read(self, wave: Wave) -> xr.DataArray:
        """What ``wave`` was as it was read. (athina has other values by now
        when it changed the dataset meanwhile, in its own thread.)"""
        data = self._read_from[wave.item_id].copy(deep=False)
        data.attrs = deepcopy(dict(data.attrs))
        return data

    def _lookup(self, key: str):
        item = self.find_wave(key)
        if item is not None:
            return self._wave_for(item)
        macro = self.macro_named(key) if key not in self._helper_names and not hasattr(builtins, str(key)) else None
        if macro is not None:
            self._macros_used[key] = self.macro_file.record(key)
            return self._macro_called(key)
        helper = self._helpers.get(str(key).casefold(), self.later_commands.get(key))
        if helper is not None:
            return helper
        return _NOT_FOUND

    def _macro_called(self, name: str) -> Callable:
        """A macro for a line, x = corrected(w1, flat): it works on copies of
        the datasets it is given, as in its window."""
        from pyathina.macros import own_waves

        function = self.macro_file.function(name)

        @functools.wraps(function)
        def called(*values, **named):
            return function(*map(own_waves, values), **{key: own_waves(value) for key, value in named.items()})

        return called

    def macros(self) -> list:
        """The user's macros (:class:`pyathina.macros.Macro`), as their file is now."""
        return self.macro_file.macros() if self.macro_file is not None else []

    def macro_named(self, name: str):
        """One of them, or None."""
        return next((macro for macro in self.macros() if macro.name == name), None)

    # ----------------------------------------------------------- assignment
    def _sources(self) -> list[str]:
        return [
            item_id for item_id in self._accessed if self.experiment.get(item_id)
        ]

    def _parameters(self, value, data) -> dict[str, Any]:
        """What the history says of ``value``, stored as ``data``: the command,
        and the files its values come from. Plain numbers do not know theirs
        (np.median(stack, axis=0)): then those that the command has read."""
        parameters: dict[str, Any] = {"command": self._command_text.strip()}
        if self._igor_line:
            parameters["mode"] = "igor"
            parameters["shape"] = [int(size) for size in np.shape(data)]
        own = [file for file in value._files if file] if isinstance(value, Wave) else []
        if own:
            parameters["files"] = own
        # Of several: the one whose axes and metadata it has, the flat field's
        # in flat = Load(...) - dark.
        if isinstance(value, Wave) and value._files and len(own) + len(self._sources()) > 1:
            first = value._files[0]
            parameters["goes_on_from"] = {"file": first} if first else {"item_id": first.item_id}
        # Of a wave: the files of which plain numbers were taken in this
        # command, which may be in it (a - Load(dark).mean()).
        others = _TAKEN_OUT if isinstance(value, Wave) else self.files_read
        others = [file for file in dict.fromkeys(others) if file not in own]
        if others:
            parameters["files_read"] = others
        # Layers of a series, Load("w0*.tif")[2:5]: the line is about all of it.
        if isinstance(value, Wave) and set(self.files_read) - {*own, *others}:
            parameters["loaded"] = list(dict.fromkeys(self.files_read))
        if self._macro or self._macros_used:  # as they were then: the file is worked on
            parameters["macro"] = self._macro or "\n\n".join(self._macros_used.values())
        if self._on_the_way:
            parameters["kept"] = self._on_the_way
        if self._changed_name:
            parameters["changed"] = self._changed_name
        if self.returned is not None:
            parameters["returned"] = self.returned[0]
        return parameters

    @property
    def _operation(self) -> str:
        return MACRO_OPERATION if self._macro or self._macros_used else CONSOLE_OPERATION

    def _assign(self, key: str, value) -> bool:
        """Store ``key = value`` as a wave when it is one; else ``False``."""
        if key.startswith("_"):
            return False
        item = self.find_wave(key)
        data = _storable(value)
        if item is not None:
            if data is None and isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
                current = self._wave_for(item)
                data = np.full(current.shape, value, dtype=np.float64)
            if data is None:
                raise TypeError(
                    f"'{item.name}' is a wave; assign array data or a number "
                    "to it, or use another name."
                )
            self._replace(item, data, value)
            return True
        # A command's name in another case (w for W, smooth for Smooth) is a
        # name like any other: w = w1 * 2 stored nothing.
        if data is None or key in _RESERVED or key in self._helper_names:
            return False
        self._add(data, key, value)
        return True

    def _remember_waves(self, transaction: list[tuple]) -> None:
        killed = {
            item.item_id: item
            for entry in transaction if entry[0] in ("remove", "folder_remove")
            for item in ([entry[1]] if entry[0] == "remove" else entry[2])
        }
        for k, entry in enumerate(transaction):
            if entry[0] in ("replace", "add"):
                item = self.experiment.get(entry[1])
                if item is not None:
                    self._known[item.item_id] = item.change_signature()
                if entry[0] == "replace":
                    # Its note now: one typed elsewhere since stays, one that
                    # came with the line (Duplicate/O) goes with it.
                    item = item or killed.get(entry[1])
                    note = None if item is None else item.metadata.get(USER_NOTE_METADATA_KEY)
                    transaction[k] = (*entry, note)

    def _changed_by_this_line(self, item: ExperimentItem) -> bool:
        return any(entry[0] in ("replace", "add") and entry[1] == item.item_id for entry in self._transaction)

    def _changed_elsewhere(self, item: ExperimentItem) -> bool:
        """Something other than the console changed the wave since the
        console last left it."""
        if self._changed_by_this_line(item):
            return False  # this command line's own change (w=2; w+=1)
        known = self._known.get(item.item_id)
        return known is not None and item.change_signature() != known

    def forget_undo(self) -> None:
        """Another experiment was opened: nothing of the one before can be
        taken back into it."""
        self._undo_stack.clear()
        self._known.clear()
        self._generation.clear()
        self._cache.clear()

    def forget_removed(self) -> None:
        """Drop what the steps hold of datasets removed outside the console
        (in the Data Browser): Undo cannot bring them back, and their copies
        stayed in memory. What KillWaves or KillDataFolder removed comes back
        with Undo, and the steps before it are then of use again."""
        if self._running or not self._undo_stack:
            return  # (a line at work: its own removals have no step yet)
        there = {item.item_id for item in self.experiment.items()}
        for step in reversed(self._undo_stack):
            for entry in step:
                if entry[0] in ("remove", "folder_remove"):
                    there.update(item.item_id for item in ([entry[1]] if entry[0] == "remove" else entry[2]))
            step[:] = [
                entry for entry in step
                if entry[0] not in ("replace", "add", "note", "rename", "move") or entry[1] in there
            ]
        self._undo_stack[:] = [step for step in self._undo_stack if step]

    def _replace(self, item: ExperimentItem, data, value=None) -> None:
        """``data`` in the dataset; ``value``: the wave or array it was."""
        exchanged = isinstance(value, Wave) and _axes_exchanged(value._da)
        if exchanged:  # (a square image: nothing else can tell)
            self.session.pixels_moved.add(item.item_id)
        try:
            self.replaced(item, lambda: self.session.replace(
                item,
                data,
                sources=self._sources(),
                operation=self._operation,
                parameters=self._parameters(value, data),
                copy=False,
            ))
        finally:
            if exchanged:
                self.session.pixels_moved.discard(item.item_id)

    def replaced(self, item: ExperimentItem, replace: Callable[[], Any]) -> None:
        """``replace`` gives the dataset other values, which Undo takes back."""
        previous = item.full_stack if item.full_stack is not None else item.profile
        first = not self._changed_by_this_line(item)
        scales = len(self.experiment.scales_followed.get(item.item_id, ()))
        if self._changed_elsewhere(item):
            # The steps before this one are of a wave that no longer is.
            self._generation[item.item_id] = self._generation.get(item.item_id, 0) + 1
            self._known.pop(item.item_id, None)
        replace()
        if first:  # Undo takes back the whole line: a loop kept a copy per pass
            self._transaction.append(
                ("replace", item.item_id, previous, self._generation.get(item.item_id, 0), scales)
            )
        self._cache.pop(item.item_id, None)

    def _add(self, data, name: str, value=None) -> ExperimentItem:
        """A new dataset of ``data``; ``value``: the wave or array it was."""
        # (A dataset divided by an image from a file does not come from that file.)
        files = value._files if isinstance(value, Wave) else ()
        item = self.session.add(
            data,
            name=name,
            kind="console",
            sources=self._sources(),
            operation=self._operation,
            parameters=self._parameters(value, data),
            parent_id=self._current_folder_id(),
            source_path=files[0] if len(files) == 1 and files[0] and not self._sources() else None,
        )
        self._transaction.append(("add", item.item_id))
        return item

    @contextmanager
    def on_the_way(self, name: str):
        before, self._on_the_way = self._on_the_way, name
        try:
            yield
        finally:
            self._on_the_way = before

    def _store(self, name: str, value) -> Wave:
        with self.on_the_way(str(name)):
            return self._stored(name, value)

    def _stored(self, name: str, value) -> Wave:
        """Create or overwrite the wave called ``name`` (any name)."""
        data = _storable(value)
        if data is None:
            raise TypeError("Only array data can be stored as a wave.")
        existing = self.find_wave(name)
        if existing is not None and existing.name.casefold() == str(name).casefold():
            self._replace(existing, data, value)
            item = existing
        else:
            item = self._add(data, str(name), value)
        return self._wave_for(item)

    def _commit_changed_waves(self) -> None:
        """Store waves changed in place (``w1[0] = 0``, ``w1 += 1``)."""
        for item_id, wave in list(self._cache.items()):
            item = self.experiment.get(item_id)
            if item is None:
                continue
            stored = item.full_stack.data_array if item.full_stack is not None else item.profile
            if stored.shape == wave.shape and _same_values(
                np.asarray(stored.values), wave._da.values
            ) and _same_axes_and_attributes(stored, wave._da):
                continue
            self._changed_name = item.name
            try:
                self._replace(item, deep_copy(wave._da), wave)
            finally:
                self._changed_name = ""

    # ----------------------------------------------------------- helpers
    def _item_of(self, wave) -> ExperimentItem:
        if isinstance(wave, Wave):
            if wave.item_id is not None:
                item = self.experiment.get(wave.item_id)
                if item is not None:
                    return item
            raise ValueError(
                "This wave is not stored yet; assign it to a name first "
                "(for example w3 = ...)."
            )
        if isinstance(wave, ExperimentItem):
            return wave
        item = self.find_wave(str(wave))
        if item is not None:
            return item
        return self.session.resolve(self._path_to_reference(str(wave)))

    @staticmethod
    def _path_to_reference(text: str) -> str:
        return text.replace(":", "/").strip("/")

    def _stack_of(self, wave, *, only_read: bool = False) -> ImageStack:
        """A stack of its own with the wave's values; with ``only_read`` they
        are the wave's, not copied, for a command that makes new ones."""
        if not isinstance(wave, Wave):
            raise TypeError("Expected a wave.")
        if wave.ndim == 1:
            raise ValueError("This command needs an image wave, not a profile.")
        data = wave._as_shown()
        if only_read:
            values = data.values.view()
            values.flags.writeable = False
            attrs = deepcopy(data.attrs)
            data = data.copy(deep=False, data=values)
            data.attrs = attrs
        else:
            data = deep_copy(data)
        data.attrs = _exchange_recorded(data.attrs, wave._da)  # (the command's result may go to a file)
        return PyAthinaSession._as_stack(data, name=wave.name or "wave")

    def _result(self, stack: ImageStack, wave: Wave) -> Wave:
        return Wave(stack.data_array, name=wave.name)._made_of(wave)

    def resolve_folder(self, path) -> ExperimentFolder:
        text = str(path).strip()
        experiment = self.experiment
        if text in ("", ":", "."):
            return experiment.get_folder(self._current_folder_id())
        if text.startswith("::") and "/" not in text:
            # Igor's parent folder: each colon after the first goes one up
            # ("::a" was the current folder's a, "cd('::')" stayed put).
            leading = len(text) - len(text.lstrip(":"))
            text = ":" + "..:" * (leading - 1) + text[leading:]
        parts = re.split(r"[:/]", text)
        if parts[0].casefold() == "root":
            folder = experiment.root_folder()
            parts = parts[1:]
        else:
            folder = experiment.get_folder(self._current_folder_id())
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                if folder.parent_id is not None:
                    folder = experiment.get_folder(folder.parent_id)
                continue
            child = next(
                (
                    candidate
                    for candidate in experiment.folders(folder.folder_id)
                    if candidate.name.casefold() == composed(part).casefold()
                ),
                None,
            )
            if child is None:
                raise KeyError(f"No data folder '{part}' in {experiment.folder_path(folder.folder_id)}.")
            folder = child
        return folder

    def _install_helpers(self) -> None:
        console = self

        def waves_args(waves) -> list:
            flat = []
            for wave in waves:
                if isinstance(wave, (list, tuple)):
                    flat.extend(wave)
                else:
                    flat.append(wave)
            return flat

        # -- transformations (return a new wave) ---------------------------
        def Smooth(wave, size=3, method="gaussian", passes=1, sigma=1.0):
            """Smooth(w, size=3, method="gaussian"|"average"|"median"|"bilateral"|"unsharp", passes=1, sigma=1.0)"""
            if not isinstance(wave, Wave) and isinstance(size, Wave):
                wave, size = size, wave  # Igor order: Smooth 5, w
            stack = apply_image_filter(
                console._stack_of(wave),
                method=str(method),
                size=size,
                passes=passes,
                sigma=float(sigma),
                progress=console._layer_progress,
            )
            return console._result(stack, wave)

        def Bin(wave, x=2, y=None, z=1):
            """Bin(w, x=2, y=x, z=1): bin by integer factors."""
            if isinstance(wave, (int, np.integer)):
                return builtins.bin(wave)  # Python's own: names ignore case
            stack = bin_stack(
                console._stack_of(wave),
                tuple(whole_number(factor, "A factor of Bin") for factor in (z, x if y is None else y, x)),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Crop(wave, x, y, width, height):
            """Crop(w, x, y, width, height) in pixels."""
            stack = crop_stack_to_roi(
                console._stack_of(wave),
                tuple(whole_number(value, "Each number of Crop") for value in (x, y, width, height)),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Resample(wave, z, y, x, method="linear"):
            """Resample(w, z, y, x, method="linear") to a new shape."""
            stack = resample_stack(
                console._stack_of(wave),
                tuple(whole_number(value, "Each size of Resample") for value in (z, y, x)),
                method=str(method),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Average(wave):
            """Average(w): mean of all layers with values (one image)."""
            empty = EmptyLayers()
            averaged = average_layers(console._stack_of(wave), empty)
            if note := empty.note():
                print(f"Average: {note.removeprefix('; ')}.")
            return console._result(averaged, wave)

        def Reverse(wave):
            """Reverse(w): reverse the layer order."""
            stack = reverse_stack(console._stack_of(wave), source_name=wave.name)
            return console._result(stack, wave)

        def _indices(values) -> list[int]:
            flat = waves_args(values)  # (a wave: its whole numbers, idx = np.flatnonzero(mask); no mask, see layer_numbers)
            lists = [value if isinstance(value, Iterable) and np.ndim(value) != 0 else [value] for value in flat]
            return [number for one in lists for number in layer_numbers(one)]

        def SelectLayers(wave, *indices):
            """SelectLayers(w, 0, 2, 5): keep these layers (0-based)."""
            stack = select_stack_layers(
                console._stack_of(wave), _indices(indices), source_name=wave.name
            )
            return console._result(stack, wave)

        def RemoveLayers(wave, *indices):
            """RemoveLayers(w, 0, 2): remove these layers (0-based)."""
            stack = remove_stack_layers(
                console._stack_of(wave), _indices(indices), source_name=wave.name
            )
            return console._result(stack, wave)

        def RotateAxes(wave, order):
            """RotateAxes(w, "XZY"): swap axes, as Image > Geometry > Rotate Axes."""
            return console._result(rotate_axes(console._stack_of(wave), str(order)), wave)

        def Edges(wave, method="sobel", size=3, passes=1):
            """Edges(w, method="sobel"|"scharr"|"laplacian"|"canny", size=3)"""
            if isinstance(wave, Wave) and np.iscomplexobj(wave._da.data):
                raise ValueError(f"Edges needs real values: abs({wave.name or 'w'})**2, say, of a complex image.")
            stack = detect_image_edges(
                console._stack_of(wave),
                method=str(method),
                size=size,
                passes=passes,
            )
            return console._result(stack, wave)

        # -- waves and folders (act immediately) ----------------------------
        def Duplicate(wave, name):
            """Duplicate(w, "new name"): copy a wave (overwrites that name)."""
            return console._store(str(name), wave)

        def Make(name, shape, value=0.0):
            """Make("w", 100), Make("img", (z, y, x)) or Make("hs", (t, z, y, x)): new wave filled with value."""
            dims = tuple(whole_number(size, "A size of Make") for size in ([shape] if np.isscalar(shape) else shape))
            return console._store(str(name), np.full(dims, value, dtype=np.float64))

        def KillWaves(*waves):
            """KillWaves(w1, w2, ...): remove waves from the experiment."""
            for wave in waves_args(waves):
                item = console._item_of(wave)
                removed = console.session.remove(item)
                console._cache.pop(removed.item_id, None)
                console._transaction.append(("remove", removed))

        def Rename(wave, name):
            """Rename(w, "new name")"""
            item = console._item_of(wave)
            old = item.name
            console.rename(item, str(name))
            console._transaction.append(("rename", item.item_id, old))

        def Display(*waves, **options):
            """Display(w1, ...): open a viewer for each wave."""
            shown = getattr(builtins, "display", None)  # IPython's, for figures and the like
            if shown is not None and (options or not all(isinstance(wave, (Wave, str, ExperimentItem)) for wave in waves_args(waves))):
                return shown(*waves, **options)
            for wave in waves_args(waves):
                console.session.display(console._item_of(wave))

        def between_pixels(wave, *places):
            """As the Igor console's Interp2D and Interp3D, for one place or arrays of them."""
            from pyathina.igor_functions import interp_nd
            from pyathina.igor_runtime import IgorError

            wave = wave if isinstance(wave, Wave) else W(wave)
            if np.iscomplexobj(wave.values):
                raise TypeError("real values only: take w.real, w.imag or np.abs(w) first")
            try:
                found = interp_nd(wave, [np.asarray(place, dtype=np.float64) for place in places], len(places))
            except IgorError as error:
                raise ValueError(str(error)) from None
            return found if found.ndim else float(found)

        def Interp2D(w, x, y):
            """Interp2D(img, x, y): between the pixels of an image (bilinear, NaN outside); x and y in its units, numbers or arrays."""
            return between_pixels(w, x, y)

        def Interp3D(w, x, y, z):
            """Interp3D(stack, x, y, z): between the pixels and layers of a stack (trilinear, NaN outside)."""
            return between_pixels(w, x, y, z)

        def W(name):
            """W("liberal name") or W("root:folder:name"): any wave by name or path."""
            if isinstance(name, Wave):
                return name
            text = str(name)
            item = console.find_wave(text)  # a name may have : or / in it
            if item is None and (":" in text or "/" in text):
                # Folder and name split at each separator in turn: the name
                # may hold ":" or "/" itself (scan.h5:/entry/data).
                # The last first: root:sub:a is sub's a, as before (not a
                # wave of root called "sub:a").
                for match in reversed(list(re.finditer(r"[:/]", text))):
                    folder_text, leaf = text[: match.end()], text[match.end():]
                    if not leaf:
                        continue
                    try:
                        folder = console.resolve_folder(folder_text)
                    except (KeyError, ValueError):
                        continue
                    item = console.find_wave(leaf, folder.folder_id)
                    if item is not None:
                        break
            if item is None:
                item = console.session.resolve(console._path_to_reference(text))
            return console._wave_for(item)

        def WaveList():
            """WaveList() / ls: waves and folders in the current data folder."""
            folder_id = console._current_folder_id()
            short_names = console.short_names(folder_id)
            print(console.experiment.folder_path(folder_id) + ":")
            for folder in console.experiment.folders(folder_id):
                print(f"  {folder.name}/")
            for item in console.experiment.items(folder_id):
                data = item.full_stack.data_array if item.full_stack is not None else item.profile
                alias = short_names[item.name.casefold()]
                shown = item.name if alias in ("", item.name) else f"{item.name}  (as {alias})"
                print(f"  {shown:40s} {'×'.join(str(n) for n in data.shape)}")

        def SetDataFolder(path):
            """SetDataFolder("root:sub") / cd sub / cd ..: change the current folder."""
            folder = console.resolve_folder(path)
            console.folder_commands.go_to(folder)
            print(console.experiment.folder_path(folder.folder_id))

        def GetDataFolder():
            """GetDataFolder() / pwd: the current data folder."""
            return console.experiment.folder_path(console._current_folder_id())

        def NewDataFolder(name):
            """NewDataFolder("name"): create a folder in the current folder."""
            folder = console.experiment.create_folder(str(name))
            console._transaction.append(("folder_add", folder.folder_id))
            console.session._notify_changed(None)
            return console.experiment.folder_path(folder.folder_id)

        def Undo():
            """Undo(): revert the last command that changed waves."""
            console._cache.clear()
            console._record_made()
            if console._transaction:  # of the lines above it in the same cell
                begun, console._transaction = console._transaction, []
                console._remember_waves(begun)
                console._undo(begun)
                return
            if not console._undo_stack:
                print("Nothing to undo.")
                return
            console._undo(console._undo_stack.pop())

        def Commands():
            """Commands(): list the console commands."""
            from pyathina import console_help

            for line in console_help.text_lines("python"):
                print(line)
            print("The ? button shows this list with the rules and examples.")

        # -- numbers ---------------------------------------------------------
        def mean(wave):
            """mean(w): mean of all points (NaN ignored); complex for a
            complex wave."""
            values = np.asarray(wave)
            if np.iscomplexobj(values):  # failed on the app's cast guard
                return complex(np.nanmean(values.astype(np.complex128)))
            return float(np.nanmean(values.astype(np.float64)))

        def WaveMax(wave):
            """WaveMax(w): largest value (of the real part of a complex wave)."""
            return float(np.nanmax(np.real(np.asarray(wave)).astype(np.float64)))

        def WaveMin(wave):
            """WaveMin(w): smallest value (of the real part of a complex wave)."""
            return float(np.nanmin(np.real(np.asarray(wave)).astype(np.float64)))

        def numpnts(wave):
            """numpnts(w): number of points."""
            return int(np.size(np.asarray(wave)))

        def Print(*values, **options):
            """Print(...) / print x: print values."""
            print(*values, **options)

        def per_chunk(transform):
            """4D waves: the transform runs on every chunk; the chunks are
            joined again."""

            @functools.wraps(transform)
            def run(wave, *args, **kwargs):
                if not isinstance(wave, Wave) and args and isinstance(args[0], Wave):
                    wave, args = args[0], (wave, *args[1:])  # Smooth 5, w
                if not isinstance(wave, Wave):
                    return transform(wave, *args, **kwargs)
                title = f"{transform.__name__}: {wave.name}"
                if wave.ndim != 4 and wave.size <= DONE_AT_ONCE:
                    return transform(wave, *args, **kwargs)
                if wave.ndim != 4:
                    def work(progress):
                        console._layer_progress = progress  # for a slow one: Cancel is heard after each layer
                        try:
                            return transform(wave, *args, **kwargs)
                        finally:
                            console._layer_progress = None

                    return console.session.long_work(title, work)
                stack = console._stack_of(wave)
                result = console.session.long_work(title, lambda progress: stack.map_chunks(
                    lambda chunk: console._stack_of(
                        transform(Wave(chunk.data_array, name=wave.name), *args, **kwargs)
                    ),
                    progress=progress,
                ))
                return console._result(result, wave)

            return run

        transforms = [
            per_chunk(transform)
            for transform in (
                Smooth, Bin, Crop, Resample, Average, Reverse,
                SelectLayers, RemoveLayers, RotateAxes, Edges,
            )
        ]
        def between(action):
            """What changes the experiment itself is done between two actions
            of the user (a notebook runs in a thread of its own)."""

            @functools.wraps(action)
            def run(*args, **kwargs):
                if console._running and console._running_in != get_ident():
                    # It would wait for the main thread, which waits for this one.
                    raise RuntimeError(
                        f"{action.__name__} works in the line or macro itself, not in a thread that it has started."
                    )
                return console.session.between_actions(lambda: action(*args, **kwargs))

            return run

        actions = [
            Duplicate, Make, between(KillWaves), between(Rename), Display, WaveList,
            between(SetDataFolder), GetDataFolder, between(NewDataFolder), between(Undo), Commands, Print,
        ]
        others = [W, mean, WaveMax, WaveMin, numpnts, Interp2D, Interp3D]
        for function in [*transforms, *actions, *others]:
            self._helpers[function.__name__.casefold()] = function
            self._helper_names.add(function.__name__)
            dict.__setitem__(self.locals, function.__name__, function)
        for short, function in (("cd", self._helpers["setdatafolder"]), ("ls", WaveList), ("pwd", GetDataFolder)):
            self._helpers[short] = function
            self._helper_names.add(short)
            self._short_words[short] = function if short == "cd" else _Told(function)
            dict.__setitem__(self.locals, short, self._short_words[short])

        from pyathina.console_steps import commands  # (which needs this module)

        for function in commands(self):
            name = function.__name__
            self.later_commands[name] = between(function) if name == "Keep" else function
        self.later_commands["Normalize"] = self.later_commands["Normalise"]
        self.make_way()

        def run_folder_command(line):
            """cd raw, mkdir test1 and the like, as folder_commands.translated writes them."""
            return console.folder_commands(line, sys._getframe(1))

        dict.__setitem__(self.locals, CALL, run_folder_command)

        # Python's help() and input() read the terminal athina was started
        # from: the console froze until something was typed there.
        def help(thing=None):  # noqa: A001 - the console's own help
            """help(x): the documentation of x; help(): the console's commands."""
            if thing is None:
                Commands()
                return
            import pydoc

            print(pydoc.render_doc(thing, renderer=pydoc.plaintext))

        def input(prompt=""):  # noqa: A001
            """input() cannot be answered in the console."""
            raise RuntimeError(
                "input() cannot be answered in athina's console: give the value "
                "in the line instead."
            )

        for function in (help, input):
            dict.__setitem__(self.locals, function.__name__, function)

    # ----------------------------------------------------------------- undo
    @property
    def last_step(self) -> "_Step | None":
        """What Undo() would take back."""
        return self._undo_stack[-1] if self._undo_stack else None

    @property
    def steps_made(self) -> int:
        """How many steps there have been, those taken back too: a place in
        time for :meth:`take_back_to`."""
        return self._steps_made

    def datasets_of(self, step: list) -> list[tuple[str, ExperimentItem]]:
        """The datasets a step made ("add") and changed ("replace"), those that
        are there."""
        return [
            (entry[0], item) for entry in step
            if entry[0] in ("add", "replace") and (item := self.experiment.get(entry[1])) is not None
        ]

    def take_back_to(self, place: int) -> None:
        """Undo the steps made since :attr:`steps_made` was ``place``, and
        never one of before."""
        while self._undo_stack and self._undo_stack[-1].number > place:
            self._undo(self._undo_stack.pop())

    def _undo(self, transaction: list[tuple]) -> None:
        session = self.session
        kept: list[str] = []  # changed by a menu or window since: left alone
        left: list[tuple] = []  # what could not be put back
        changed = {entry[1] for entry in transaction if entry[0] == "replace"}
        made = {
            entry[1]: item.name for entry in transaction
            if entry[0] == "add" and (item := self.experiment.get(entry[1])) is not None
        }
        # Notes typed since the line, which stay: looked at before a Note of
        # the line itself is taken back.
        typed = {
            entry[1] for entry in transaction
            if entry[0] == "replace" and (item := self.experiment.get(entry[1])) is not None
            and item.metadata.get(USER_NOTE_METADATA_KEY) != entry[5]
        }

        def back(item: ExperimentItem) -> None:
            """Killed by the line that changed it before: it is as the
            console left it, and that change is taken back next."""
            if item.item_id in changed:
                self._known[item.item_id] = item.change_signature()

        for entry in reversed(transaction):
            kind = entry[0]
            if kind in ("replace", "add"):
                item = self.experiment.get(entry[1])
                stale = kind == "replace" and item is not None and entry[3] != self._generation.get(item.item_id, 0)
                if item is not None and (stale or self._changed_elsewhere(item)):
                    if item.name not in kept:
                        kept.append(item.name)
                    continue
            if kind == "replace":
                _, item_id, previous, _generation, scales, *_ = entry
                item = self.experiment.get(item_id)
                if item is None:
                    continue
                note = item.metadata.get(USER_NOTE_METADATA_KEY)
                if item_id not in typed:  # the one before the line
                    before = previous.data_array if isinstance(previous, ImageStack) else previous
                    note = before.attrs.get(USER_NOTE_METADATA_KEY)
                if isinstance(previous, ImageStack):
                    if item.full_stack is not None:
                        # What was measured after a step that moved the pixels
                        # has no place on the image as it was, also with no
                        # window of it open.
                        moves_undone(
                            self.experiment, item_id, item.full_stack.data_array.attrs, previous.data_array.attrs
                        )
                    change = image_axes_change(item.full_stack, previous)
                    if change is not None:
                        # Undo of SetScale: what the windows hold goes back too.
                        session.axes_before[item_id] = change
                    # And the places of the image's saved profiles, also with
                    # no window of it open, through every scale of the line.
                    session.scales_before[item_id] = min(scales, session.scales_before.get(item_id, scales))
                    if item.full_stack is not None:
                        session.steps_before.setdefault(item_id, history_in(item.full_stack.data_array.attrs))
                    self.experiment.update_stack(
                        item_id, previous, update_name=False, whole=True
                    )
                else:
                    item.profile = previous
                if note is None:
                    item.metadata.pop(USER_NOTE_METADATA_KEY, None)
                else:
                    item.metadata[USER_NOTE_METADATA_KEY] = note
                session._notify_changed(item)
                self._known[item_id] = item.change_signature()
            elif kind == "note":
                _, item_id, note, *written = entry
                item = self.experiment.get(item_id)
                if item is not None and written and item.metadata.get(USER_NOTE_METADATA_KEY) != written[0]:
                    if item.name not in kept:
                        kept.append(item.name)  # typed elsewhere since
                elif item is not None:
                    if note is None:
                        item.metadata.pop(USER_NOTE_METADATA_KEY, None)
                    else:
                        item.metadata[USER_NOTE_METADATA_KEY] = note
                    session._notify_changed(item)
            elif kind == "folder_note":
                _, folder_id, note, *written = entry
                folder = self.experiment.get_folder(folder_id)
                if folder is not None and written and folder.note != written[0]:
                    if folder.name not in kept:
                        kept.append(folder.name)
                elif folder is not None:
                    self.experiment.set_folder_note(folder_id, note)
                    session._notify_changed(None)
            elif kind == "add":
                if self.experiment.get(entry[1]) is not None:
                    session.remove(entry[1])
            elif kind == "remove":
                old, parent_id = entry[1].name, entry[1].parent_id
                item = session.restore(entry[1])
                back(item)
                if item.name != old:
                    print(f"{old} is called {item.name}: there is another {old} by now.")
                if item.parent_id != parent_id:
                    print(f"{item.name} is in root: the folder it was in is gone.")
            elif kind in ("rename", "move"):
                item, old = self.experiment.get(entry[1]), entry[-1]
                if item is None:
                    continue
                # MoveWave within its folder only renamed it (move_item
                # refuses a dataset with a backup).
                parent_id = entry[2] if kind == "move" else item.parent_id
                was = item.name, item.parent_id
                gone = self.experiment.get_folder(parent_id) is None
                why = "the folder it was in is gone"
                try:
                    if parent_id != item.parent_id and not gone:
                        self.experiment.move_item(item.item_id, parent_id)
                    session.rename(item.item_id, old)
                except ValueError as error:  # another one is called so by now, or it has a backup since
                    why = str(error).rstrip(".")
                    session.renamed.add(item.item_id)
                    session._notify_changed(item)
                if item.parent_id != parent_id:
                    print(f"{item.name} stays in {self.folder_commands.text(self.experiment.get_folder(item.parent_id))}: {why}.")
                elif item.name != old:
                    if any(one.name.casefold() == old.casefold() for one in self.experiment.items(parent_id)):
                        why = f"there is another {old} by now"
                    print(f"{old} is called {item.name}: {why}.")
                if (item.name, item.parent_id) == was != (old, parent_id):
                    left.append(entry)
            elif kind == "folder_add":
                folder = self.experiment.get_folder(entry[1])
                if folder is not None and self.experiment.folder_has_contents(folder.folder_id):
                    print(f"The data folder {folder.name} stays: there is something in it by now.")
                    left.append(entry)
                elif folder is not None:
                    self.experiment.remove_folder(folder.folder_id)
                    session._notify_changed(None)
            elif kind == "folder_move":
                _, folder_id, parent_id, old = entry
                folder = self.experiment.get_folder(folder_id)
                if folder is not None:
                    try:
                        if self.experiment.get_folder(parent_id) is None:
                            raise ValueError("the folder it was in is gone")
                        name = self.put_folder(folder_id, parent_id, old)
                    except ValueError as error:  # or its place is in itself by now
                        print(f"The data folder {folder.name} stays where it is: {str(error).rstrip('.')}.")
                        left.append(entry)
                        continue
                    if name != old:
                        print(f"The data folder {old} is called {name}: there is another {old} by now.")
                    session._notify_changed(None)
            elif kind == "folder_remove":
                _, folders, items, current = entry
                ids = {folder.folder_id for folder in folders}
                for folder in folders:
                    if folder.parent_id in ids:
                        continue  # below the one that was removed
                    if self.experiment.get_folder(folder.parent_id) is None:
                        folder.parent_id = ROOT_FOLDER_ID
                    old, folder.name = folder.name, self._free_folder_name(folder.name, folder.parent_id)
                    if folder.name != old:
                        print(f"The data folder {old} is called {folder.name}: there is another {old} by now.")
                # The last one removed first, so that each finds its place.
                for folder in reversed(folders):
                    self.experiment.insert_folder(folder)
                for removed in reversed(items):
                    if self.experiment.get(removed.item_id) is None:
                        self.experiment.insert_item(removed)
                        back(removed)
                if current is not None and self.experiment.get_folder(current) is not None:
                    self.experiment.set_current_folder(current)
                session._notify_changed(None)
        for name in kept:
            print(f"{name} was changed since; not undone.")
        checked = ("replace", "add", "note", "folder_note")  # may be left
        transaction = [entry for entry in transaction if not any(entry is one for one in left)]
        if transaction and (not kept or len(kept) < len({entry[1] for entry in transaction if entry[0] in checked}) or any(
            entry[0] not in checked for entry in transaction
        )):
            print(f"Undid: {self._describe(transaction, made)}")

    def _describe(self, transaction: list[tuple], made: dict[str, str]) -> str:
        """The datasets of a step that was taken back. ``made``: the names of
        those it had made, which are gone."""
        names = []
        for entry in transaction:
            if entry[0].startswith("folder"):
                if "data folders" not in names:
                    names.append("data folders")
                continue
            item = entry[1] if isinstance(entry[1], ExperimentItem) else self.experiment.get(entry[1])
            name = item.name if item is not None else made.get(entry[1])
            if name is not None and name not in names:
                names.append(name)
        return ", ".join(names) or "changes"
