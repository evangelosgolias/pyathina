"""Igor Pro operations for the console's Igor Pro emulation.

Each operation reads its flags and parameters with an
:class:`~pyathina.igor_runtime.OpCursor`, following the syntax in the Igor
Pro reference (``Make/O/N=(10,20) img``, ``SetScale/P x 0, 0.1, "µm", w``,
``Smooth/B 5, w``…). Operations that change waves record undo steps and
provenance through the console.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from datetime import datetime, timezone
from functools import wraps

import numpy as np
import xarray as xr

from pyathina import complex_data
from pyathina.experiment import USER_NOTE_METADATA_KEY
from pyathina.formatting import composed
from pyathina.image_operations import (
    CHUNKS_METADATA_KEY,
    _join_recorded_values,
    _recorded_values,
    keep_shared_layer_values,
    energy_per_pixel_to_new_pixels,
    rearrange_layers,
    window_sums,
)
from pyathina.igor_runtime import (
    Assign,
    Dims,
    IgorError,
    IgorRuntime,
    ListLit,
    OpCursor,
    Ref,
    _real_only,
    _from_igor_array,
    _to_igor_array,
    cast_to,
    check_wave_size,
    dims_of,
    format_number,
    igor_regex,
    resize_like,
    round_away,
    whole,
)
from pyathina.igor_syntax import STAR, Dollar, Str, parse_statement
from pyathina.models import steps_differ
from pyathina.xy_curves import curve_name, curve_over, interpolated, was_made_of, x_axis_name

OPERATIONS: dict = {}
SUMMARIES: dict[str, str] = {}
# The flags each operation takes, in upper case (OpCursor.flags refuses the
# others); None takes any flag and ignores it (window commands: Display/K=1).
FLAGS: dict[str, frozenset | None] = {}


def summary_flags(summary: str) -> frozenset:
    """The flags a summary lists: ``/B=box /EDGE=1|2 /O/N=n`` → B, EDGE, O, N."""
    return frozenset(name.upper() for name in re.findall(r"/([A-Za-z][A-Za-z0-9]*)", summary))


def operation(*names: str, summary: str = "", flags: str = "", any_flags: bool = False):
    """Register an operation. It takes the flags its summary lists and those
    in ``flags`` (taken but not listed, such as Make/Y)."""

    def register(impl):
        taken = None if any_flags else summary_flags(summary) | frozenset(flags.upper().split())
        for name in names:
            OPERATIONS[name.casefold()] = impl
            FLAGS[name.casefold()] = taken
        SUMMARIES[names[0]] = summary
        return impl

    return register


# --------------------------------------------------------------- helpers


def _complex_of(dtype) -> np.dtype:
    """The complex type of a real number type: /C with /S or /D. NumPy has
    no complex integers, so Igor's complex integer waves are refused."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return dtype
    if dtype == np.float64:
        return np.dtype(np.complex128)
    if dtype == np.float32:
        return np.dtype(np.complex64)
    raise IgorError(
        "complex integer waves are not supported in athina: use /C with "
        "/S (single) or /D (double precision)"
    )


def _dtype(flags, default=np.float32):
    """Number type from Igor's type flags (/C: its complex type)."""
    code = flags.number("Y")
    if code is not None:
        return _dtype_from_code(int(code))
    base = _real_dtype(flags, default)
    return _complex_of(base) if "C" in flags else base


def _real_dtype(flags, default=np.float32):
    """The type the precision flags ask for (``default`` without one)."""
    unsigned = "U" in flags
    if "B" in flags:
        return np.uint8 if unsigned else np.int8
    if "W" in flags:
        return np.uint16 if unsigned else np.int16
    if "I" in flags:
        return np.uint32 if unsigned else np.int32
    if "L" in flags:
        return np.uint64 if unsigned else np.int64
    if "D" in flags:
        return np.float64
    if "S" in flags:
        return np.float32
    return default


def _dtype_from_code(code: int):
    if code & 1:
        return _complex_of(_dtype_from_code(code & ~1))
    unsigned = bool(code & 0x40)
    for bit, signed_type, unsigned_type in (
        (0x08, np.int8, np.uint8), (0x10, np.int16, np.uint16),
        (0x20, np.int32, np.uint32), (0x80, np.int64, np.uint64),
    ):
        if code & bit:
            return unsigned_type if unsigned else signed_type
    if code & 4:
        return np.float64
    if code & 2:
        return np.float32
    raise IgorError(f"unsupported wave type code {code}")


def _no_text(flags, name: str) -> None:
    if "T" in flags:
        raise IgorError(f"{name}: text waves are not supported in athina")


def _redimension_dtype(flags, current) -> np.dtype:
    """Redimension's new number type. The precision flags keep a wave real
    or complex, as in Igor; /C makes it complex, /R real (dropping the
    imaginary part, as asked)."""
    current = np.dtype(current)
    if "C" in flags and "R" in flags:
        raise IgorError("Redimension: use /C or /R, not both")
    code = flags.number("Y")
    if code is not None:
        dtype = np.dtype(_dtype_from_code(int(code)))
        if "R" in flags and np.issubdtype(dtype, np.complexfloating):
            raise IgorError("Redimension: /R asks for a real type, /Y for a complex one")
        return dtype
    is_complex = np.issubdtype(current, np.complexfloating)
    part = np.empty(0, dtype=current).real.dtype if is_complex else current
    base = np.dtype(_real_dtype(flags, part))
    if "R" in flags:
        return base
    if "C" in flags or is_complex:
        if np.issubdtype(base, np.integer) and "C" in flags and not is_complex:
            # An integer wave made complex: a float type that holds it.
            base = np.dtype(np.float64 if base.itemsize >= 4 else np.float32)
        return _complex_of(base)
    return base


def _igor_numpy_shape(igor_shape) -> tuple:
    """(rows, columns, layers[, chunks]) → numpy ([chunks,] layers, columns, rows)."""
    igor_shape = list(igor_shape)
    if len(igor_shape) == 1:
        return (igor_shape[0],)
    if len(igor_shape) == 2:
        return (1, igor_shape[1], igor_shape[0])
    if len(igor_shape) == 4 and igor_shape[3] != 1:
        return (igor_shape[3], igor_shape[2], igor_shape[1], igor_shape[0])
    return (igor_shape[2], igor_shape[1], igor_shape[0])


def _with_values(data: xr.DataArray, igor_values: np.ndarray, *, dtype=None) -> xr.DataArray:
    """``data`` with new values given in Igor order (scaling kept or
    extended)."""
    values = _from_igor_array(np.asarray(igor_values))
    if dtype is not None:
        values = cast_to(values, dtype)
    return resize_like(data, values)


def _set_coords(data: xr.DataArray, dim_name: str, values, units=None, delta=None) -> xr.DataArray:
    attrs = dict(data.coords[dim_name].attrs) if dim_name in data.coords else {}
    if units is not None:
        attrs["units"] = units
    if delta is not None and np.size(values) < 2:
        attrs["delta"] = float(delta)
    return data.assign_coords({dim_name: xr.DataArray(np.asarray(values, dtype=np.float64), dims=(dim_name,), attrs=attrs)})


def _with_layer_value(data: xr.DataArray, source: xr.DataArray) -> xr.DataArray:
    """``data``, an image made of the image ``source``: it has the z value of
    that one (its photon energy) as its own."""
    if data.ndim == source.ndim == 3 and data.sizes["z"] == source.sizes["z"] == 1 and "z" in source.coords:
        return data.assign_coords(z=source.coords["z"])
    return data


def _select(
    runtime: IgorRuntime, cursor: OpCursor, data: xr.DataArray, specs, *, name: str = "wave"
) -> xr.DataArray:
    """Igor /R=[a,b][c,d] or /R=(x1,x2) ranges as an xarray selection
    (``name``: the wave's, for errors)."""
    dims = Dims(data)
    selection = {}
    for dim, (kind, span) in enumerate(specs[: dims.ndims]):
        vector = runtime.span_vector(span, kind, dims, dim, cursor.ctx, name=name)
        selection[dims.name(dim)] = vector
    selected = data.isel(selection)
    for dim, vector in enumerate(selection.values()):
        if np.size(vector) == 1 < dims.sizes[dim]:  # one point keeps the step, as in Igor
            name = dims.name(dim)
            selected = _set_coords(selected, name, selected.coords[name].values, delta=dims.scaling(dim)[1])
    if "z" in selection:
        order = np.atleast_1d(np.asarray(selection["z"])).astype(int).tolist()
        selected = _follow_layers(data, selected, 2, order)
    if "t" in selection and CHUNKS_METADATA_KEY in selected.attrs:
        chosen = np.atleast_1d(np.asarray(selection["t"])).astype(int).tolist()
        selected.attrs[CHUNKS_METADATA_KEY] = [
            *selected.attrs[CHUNKS_METADATA_KEY], {"operation": "extract_chunks", "chunks": chosen}
        ]
    return selected


def _store(runtime: IgorRuntime, item, data: xr.DataArray, *, pixels_moved: bool = False):
    """Write new data (any shape) into an existing wave. ``pixels_moved``:
    the values went to other points under the same axes (a flip, a sort, a
    rotation of the points), which nothing else can tell: text, shapes and
    marks drawn on the image have no place on it any more."""
    if runtime.held is not None:
        runtime.hold(item, lambda: _store(runtime, item, data, pixels_moved=pixels_moved))
        return None
    if not pixels_moved:
        return runtime.replace_data(item, data)
    runtime.session.pixels_moved.add(item.item_id)
    try:
        return runtime.replace_data(item, data)
    finally:
        runtime.session.pixels_moved.discard(item.item_id)


def _all_or_none(impl):
    """An operation on a list of waves works all of them out before it stores
    the first: when it refuses one of them, or memory runs out, none has
    changed. (Sort had sorted the key and the waves before the refused one;
    the command typed again then found the key in order, and left the others
    as they were.)"""

    @wraps(impl)
    def run(runtime, cursor, name) -> None:
        runtime.held = []
        try:
            impl(runtime, cursor, name)
            runtime.store_held()
        finally:
            runtime.held = None

    return run


def _result_dtype(dtype):
    """The number type of slopes, sums and other values that counts cannot
    hold: they would be rounded, and cut at 0 and 65535. Also in place."""
    dtype = np.dtype(dtype)
    return dtype if np.issubdtype(dtype, np.inexact) else np.dtype(np.float32)


def _by_part(function, values, *, whole: bool = False) -> np.ndarray:
    """``function(values)`` in double precision; of complex values it takes
    the real and the imaginary part on their own, as Igor does. ``whole``:
    the function gets the wave as 1D, rows first."""
    if whole:
        return _by_part(function, values.ravel()).reshape(values.shape)
    if not np.iscomplexobj(values):
        return function(np.asarray(values, dtype=np.float64))
    real, imaginary = (function(np.asarray(part, dtype=np.float64)) for part in (values.real, values.imag))
    result = np.empty(real.shape, dtype=np.complex128)
    result.real, result.imag = real, imaginary
    return result


# ------------------------------------------------------------ waves


@operation("Make", summary="Make [/O/N=n or (rows,cols,layers,chunks)/D/I/W/B/U/C] name [= expr or {list}], …", flags="S L Y C T")
def op_make(runtime: IgorRuntime, cursor: OpCursor, name: str) -> None:
    flags = cursor.flags()
    _no_text(flags, "Make")
    dtype = _dtype(flags)
    sizes = flags.numbers("N")
    if sizes is None:
        sizes = [128]
    if len(sizes) > 4:
        if any(s for s in sizes[4:]):
            raise IgorError("Make: athina waves have up to four dimensions")
        sizes = sizes[:4]
    sizes = [whole(s, "Make: a size") for s in sizes]
    overwrite = "O" in flags
    made = []
    try:
        while True:
            folder, wave_name = cursor.target()
            value_node = None
            if cursor.accept("="):
                value_node = cursor.parser.list_literal() if cursor.tok.is_op("{") else cursor.expression()
            if runtime.find_wave(wave_name, folder, alias=False) is not None and not overwrite:
                raise IgorError(f"Make: a wave named '{wave_name}' already exists (use /O to overwrite)")
            if isinstance(value_node, ListLit):
                values = runtime.list_values(value_node, cursor.ctx)
                data = runtime.new_data(values.shape[::-1], dtype, values=values)
                value_node = None
            else:
                data = runtime.new_data(sizes, dtype)
            made.append((folder, wave_name, runtime.prepare_wave(folder, wave_name, data, value_node, cursor.ctx)))
            if not cursor.accept(","):
                break
        cursor.end()
    finally:
        runtime.forget_prepared()
    # Only now that everything has worked: an error changes nothing.
    for folder, wave_name, data in made:
        runtime.create_wave(folder, wave_name, data, overwrite=True, keep_note=False)


@operation("Duplicate", summary="Duplicate [/O /R=[a,b][c,d] or (x1,x2)] src, dest [, dest2…]", flags="RMD")
def op_duplicate(runtime, cursor, name) -> None:
    flags = cursor.flags()
    source = cursor.wave()
    data = runtime.read(source)._own()
    specs = flags.ranges("R") or flags.ranges("RMD")
    if specs:
        data = _select(runtime, cursor, data, specs, name=source.name)
    cursor.expect(",", "a destination name")
    targets = [cursor.target()]
    while cursor.accept(","):
        targets.append(cursor.target())
    cursor.end()
    overwrite = "O" in flags
    for folder, wave_name in targets:
        existing = runtime.find_wave(wave_name, folder, alias=False)
        if existing is not None and not overwrite:
            raise IgorError(f"Duplicate: a wave named '{wave_name}' already exists (use /O to overwrite)")
        if existing is not None and existing.item_id == source.item_id and not specs:
            continue
        runtime.create_wave(folder, wave_name, data.copy(deep=True), overwrite=True, keep_note=False)


@operation("KillWaves", summary="KillWaves [/A/Z] name, …")
def op_killwaves(runtime, cursor, name) -> None:
    flags = cursor.flags()
    items = []
    if "A" in flags:
        items = list(runtime.experiment.items(runtime.current_folder()))
    else:
        while not cursor.at_end():
            node = cursor.name_node()
            kind = runtime.resolve_wave(node, cursor.ctx)
            if kind[0] == "wave":
                items.append(kind[1])
            elif "Z" not in flags:
                raise IgorError(f"KillWaves: no wave named '{kind[2] if kind[0] == 'new' else kind[1]}'")
            if not cursor.accept(","):
                break
    cursor.end()
    for item in items:
        removed = runtime.session.remove(item)
        runtime.console._transaction.append(("remove", removed))
        runtime._reads.pop(removed.item_id, None)


@operation("Rename", summary="Rename oldName, newName")
def op_rename(runtime, cursor, name) -> None:
    node = cursor.name_node()
    cursor.expect(",", "a new name")
    new_node = cursor.name_node()
    cursor.end()
    if isinstance(new_node, Ref) and new_node.folder and not new_node.literal:
        raise IgorError("Rename: the new name must be a simple name (use MoveWave to move)")
    new_name = cursor.target(new_node)[1]
    kind = runtime.resolve(node, cursor.ctx)
    if kind[0] == "new":
        kind = runtime.resolve_wave(node, cursor.ctx)  # a wave called s
    if kind[0] == "wave":
        item = kind[1]
        if runtime.find_wave(new_name, item.parent_id, alias=False) not in (None, item):
            raise IgorError(f"Rename: '{new_name}' already exists")
        runtime.check_wave_name(item.parent_id, new_name)
        old = item.name
        runtime.console.rename(item, new_name)
        runtime.console._transaction.append(("rename", item.item_id, old))
        return
    if kind[0] == "var":
        if runtime.variable_key(new_name) is not None:
            raise IgorError(f"Rename: '{new_name}' already exists")
        # Refuses the names of waves and athina's own, as Variable does.
        runtime.set_variable(new_name, runtime.get_variable(kind[1]))
        dict.__setitem__(runtime.variables, new_name, dict.pop(runtime.variables, kind[1]))
        return
    raise IgorError(f"Rename: no wave or variable named '{kind[2]}'")


@operation("MoveWave", summary="MoveWave wave, destFolder:[newName]")
def op_movewave(runtime, cursor, name) -> None:
    item = cursor.wave()
    cursor.expect(",", "a destination")
    text = cursor.folder()
    cursor.end()
    if text.endswith(":") or text in ("", ":"):
        folder_text, new_name = text, item.name
    else:
        folder_text, new_name = runtime.split_name(text)
    folder = runtime.folder_from_path(folder_text) if folder_text else runtime.current_folder()
    if runtime.find_wave(new_name, folder, alias=False) not in (None, item):
        raise IgorError(f"MoveWave: '{new_name}' already exists there")
    if (folder, new_name) != (item.parent_id, item.name):
        runtime.check_wave_name(folder, new_name)
    old_parent, old_name = item.parent_id, item.name
    experiment = runtime.experiment
    if folder != item.parent_id:
        experiment.move_item(item.item_id, folder)
    if new_name != item.name:
        runtime.console.rename(item, new_name)  # tells the backup's windows too
    runtime.console._transaction.append(("move", item.item_id, old_parent, old_name))
    runtime.session._notify_changed(item)


@operation("Redimension", summary="Redimension [/N=n or (rows,cols,layers,chunks) /D/S/I/W/B/U /C /R /E=1] wave, …", flags="L Y T")
@_all_or_none
def op_redimension(runtime, cursor, name) -> None:
    flags = cursor.flags()
    _no_text(flags, "Redimension")
    items = cursor.waves()
    cursor.end()
    sizes = flags.numbers("N")
    reshape = flags.choice("E", (0, 1), 0) == 1
    for item in items:
        wave = runtime.read(item)
        values = np.asarray(wave.values)
        dims = dims_of(wave)
        dtype = _redimension_dtype(flags, values.dtype)
        if np.issubdtype(values.dtype, np.complexfloating) and not np.issubdtype(dtype, np.complexfloating):
            values = values.real  # /R: Igor drops the imaginary part
        if sizes is not None:
            target = list(dims.sizes)
            wanted = [whole(s, "Redimension: a size") for s in sizes]
            new_shape = []
            for dim, size in enumerate(wanted):
                if size == -1:
                    size = target[dim] if dim < len(target) else 1
                new_shape.append(size)
            while len(new_shape) > 1 and new_shape[-1] == 0:
                new_shape.pop()
            if len(new_shape) > 4:
                raise IgorError("Redimension: athina waves have up to four dimensions")
            numpy_shape = _igor_numpy_shape(new_shape)
            check_wave_size(
                math.prod(numpy_shape), max(values.dtype.itemsize, np.dtype(dtype).itemsize), along=sum(numpy_shape)
            )
            if reshape or dims.ndims == 1 or len(new_shape) == 1:
                flat = values.ravel()  # Igor's memory order
                result = np.zeros(int(np.prod(numpy_shape)), dtype=values.dtype)
                count = min(flat.size, result.size)
                result[:count] = flat[:count]
                result = result.reshape(numpy_shape)
            else:
                result = np.zeros(numpy_shape, dtype=values.dtype)
                old = values
                while old.ndim < len(numpy_shape):
                    old = old[np.newaxis]  # gains layers or chunks
                while old.ndim > len(numpy_shape):
                    old = old[0]  # keeps chunk 0
                region = tuple(slice(0, min(a, b)) for a, b in zip(old.shape, numpy_shape))
                result[region] = old[region]
        else:
            result = values
        own = wave._own()
        data = resize_like(own, cast_to(result, dtype))
        if reshape and own.sizes.get("z", 1) > 1 and own.sizes["z"] == data.sizes.get("z") and (
            math.prod(values.shape[-2:]) != math.prod(result.shape[-2:])
        ):
            # As many layers, but of the pixels of others: what was recorded
            # with each image (its energy, its exposure) is no layer's now.
            data.attrs = rearrange_layers(own.attrs, None, n_images=own.sizes["z"])
            runtime.write(
                f"  note: the layers of '{item.name}' have pixels of other layers now: what was recorded with each "
                "is taken off; z is as it was"
            )
        _store(runtime, item, data)


@operation("SetScale", summary='SetScale [/I/P] x|y|z|d, num1, num2 [, "units"], wave, …')
@_all_or_none
def op_setscale(runtime, cursor, name) -> None:
    flags = cursor.flags()
    which = cursor.word("x, y, z, t or d").casefold()
    if which not in ("x", "y", "z", "t", "d"):
        raise IgorError("SetScale: the first parameter is x, y, z, t or d")
    cursor.accept(",")
    num1 = cursor.number()
    cursor.expect(",")
    num2 = cursor.number()
    if which != "d" and not (math.isfinite(num1) and math.isfinite(num2)):  # (d: no axis)
        raise IgorError(f"SetScale: the scale needs two numbers, not {format_number(num1)} and {format_number(num2)}")
    cursor.expect(",")
    units = None
    if cursor.tok.kind == "string" or (
        cursor.tok.kind == "name"  # a string variable or a function: WaveUnits(w, 0)
        and (isinstance(runtime.get_variable(cursor.tok.text), str) or cursor.parser.peek().is_op("("))
    ) or cursor.tok.is_op("("):
        units = cursor.string()
        cursor.expect(",", "a wave name")
    items = cursor.waves()
    cursor.end()
    for item in items:
        data = runtime.read(item)._own()
        dims = Dims(data)
        if which == "d" or (which == "y" and dims.ndims == 1):
            new = data.copy(deep=False)
            new.attrs = dict(data.attrs)
            new.attrs["igor_full_scale"] = [num1, num2]
            if units is not None:
                new.attrs["units"] = units
            _store(runtime, item, new)
            continue
        dim = "xyzt".index(which)
        if dim >= dims.ndims:
            if dim == 2 and data.ndim == 3:
                # A single image: set the z value of its one layer.
                new = _set_coords(data, "z", [num1], units)
                _store(runtime, item, new)
                continue
            raise IgorError(f"SetScale {which}: '{item.name}' has no such dimension")
        size = dims.sizes[dim]
        count = max(size, 2)
        if "P" in flags:
            delta = num2
        elif "I" in flags:
            delta = (num2 - num1) / (count - 1)
        else:
            delta = (num2 - num1) / count
        if delta == 0:
            delta = 1.0
        coords = num1 + delta * np.arange(size, dtype=np.float64)
        new = _set_coords(data, dims.name(dim), coords, units, delta)
        _store(runtime, item, new)


@operation("CopyScales", summary="CopyScales [/I/P] source, wave, …")
@_all_or_none
def op_copyscales(runtime, cursor, name) -> None:
    flags = cursor.flags()
    source = cursor.wave()
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    src = runtime.read(source)._own()
    src_dims = Dims(src)
    for item in items:
        data = runtime.read(item)._own()
        dims = Dims(data)
        new = data
        for dim in range(min(src_dims.ndims, dims.ndims)):
            offset, delta = src_dims.scaling(dim)
            size = dims.sizes[dim]
            uneven = src_dims.sizes[dim] == size and not src_dims.uniform(dim)
            if "P" in flags or src_dims.sizes[dim] < 2 or uneven:
                coords = src_dims.to_scale(dim, np.arange(size))
            else:
                end = src_dims.to_scale(dim, src_dims.sizes[dim] - (1 if "I" in flags else 0))
                span = float(end) - offset
                step = span / ((size - 1) if "I" in flags else size) if size > 1 else delta
                coords = offset + step * np.arange(size)
            new = _set_coords(new, dims.name(dim), coords, src_dims.units(dim), delta)
        new = new.copy(deep=False)
        new.attrs = dict(new.attrs)
        if "units" in src.attrs:
            new.attrs["units"] = src.attrs["units"]
        _store(runtime, item, new)


def _note_folder_target(runtime, cursor) -> str | None:
    """The folder id when Note's target is a data folder path (it ends in
    ``:``: ``root:a:``, ``:``, ``::``); else None, nothing read."""
    start = cursor.parser.index
    try:
        spec = cursor.parser.folder_spec()
    except Exception:
        spec = None
    if isinstance(spec, str) and spec.endswith(":"):
        return runtime.folder_from_path(spec)
    cursor.parser.index = start
    return None


@operation("Note", summary='Note [/K/NOCR] wave|folder: [, "text"]')
def op_note(runtime, cursor, name) -> None:
    # Igor notes waves only; a data folder path sets athina's folder note.
    flags = cursor.flags()
    folder_id = _note_folder_target(runtime, cursor)
    item = cursor.wave() if folder_id is None else None
    text = None
    if cursor.accept(","):
        text = cursor.string()
    cursor.end()
    if folder_id is not None:
        folder_note = runtime.experiment.get_folder(folder_id).note
        current = "" if "K" in flags else folder_note.replace("\n", "\r")
    else:
        current = "" if "K" in flags else runtime.wave_note(runtime.read(item))
    if text is not None:
        separator = "" if (not current or "NOCR" in flags) else "\r"
        current = current + separator + text
    if folder_id is not None:
        old_note = runtime.experiment.get_folder(folder_id).note
        runtime.experiment.set_folder_note(folder_id, current)
        # With the note written: Undo leaves a note changed since alone.
        runtime.console._transaction.append(
            ("folder_note", folder_id, old_note, runtime.experiment.get_folder(folder_id).note)
        )
        runtime.session._notify_changed(None)
        return
    now = datetime.now(timezone.utc).isoformat()
    existing = item.metadata.get(USER_NOTE_METADATA_KEY, {})
    # A step of its own for Undo (it took back the command before instead).
    old_note = dict(existing) if isinstance(existing, dict) and existing else None
    created = existing.get("created_utc", now) if isinstance(existing, dict) else now
    written = {
        "text": current.replace("\r\n", "\n").replace("\r", "\n"),
        "created_utc": created,
        "modified_utc": now,
    }
    item.metadata[USER_NOTE_METADATA_KEY] = written
    # With the note written: Undo leaves a note typed since (in the Info
    # window) alone, as it does data changed elsewhere.
    runtime.console._transaction.append(("note", item.item_id, old_note, dict(written)))
    runtime.session._notify_changed(item)


def _follow_layers(data: xr.DataArray, new: xr.DataArray, dim: int, order) -> xr.DataArray:
    """``new``, made of ``data`` by rearranging dimension ``dim`` (2 the
    layers, 3 the chunks): the metadata of each layer go with it (``order``:
    the old layer of every new one; None when there are new ones)."""
    if dim == 2 and "z" in data.dims:
        new.attrs = rearrange_layers(data.attrs, order, n_images=data.sizes["z"], one_image=new.sizes.get("z") == 1)
    elif dim == 3 and CHUNKS_METADATA_KEY in new.attrs:
        # Which stack each chunk was is not followed here.
        new.attrs[CHUNKS_METADATA_KEY] = [*new.attrs[CHUNKS_METADATA_KEY], {"operation": "console"}]
    return new


def _own_coords(data: xr.DataArray, new: xr.DataArray, dim: int, places) -> xr.DataArray:
    """``new``, made of ``data`` by taking out or putting in points of
    dimension ``dim``: on an uneven axis (photon energies) each point keeps
    its own coordinate. ``places``: the old point of every new one, between
    two for one put there, beyond the ends for one added. An even axis keeps
    its start and step, as in Igor."""
    dims = Dims(data)
    if dim >= dims.ndims or not len(places) or dims.uniform(dim):
        return new
    return _set_coords(new, dims.name(dim), dims.to_scale(dim, places))


def _places_with_new(size: int, first: int, number: int) -> np.ndarray:
    """_own_coords' places when ``number`` points go in before ``first``: at
    the ends one step apart, else evenly into the gap."""
    inserted = np.arange(1, number + 1)
    if first == 0:
        inserted = inserted - number - 1
    elif first < size:
        inserted = inserted / (number + 1)
    return np.concatenate([np.arange(first), max(first - 1, 0) + inserted, np.arange(first, size)])


def _insert_or_delete(runtime, cursor, delete: bool) -> None:
    flags = cursor.flags()
    dim = flags.choice("M", (0, 1, 2, 3), 0)
    start = cursor.number()
    cursor.expect(",")
    count = cursor.number()
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    value = flags.number("V", 0.0)
    if math.isnan(start) or math.isnan(count):  # (INF: to the end)
        raise IgorError(f"{cursor.name}: the point and the number of points must be numbers, not NaN")
    if count < 1:  # none: the waves stay as they are, with all that is known of their layers
        return
    for item in items:
        wave = runtime.read(item)
        dims = dims_of(wave)
        values = _to_igor_array(np.asarray(wave.values), dims)
        if dim > 3:
            raise IgorError("athina waves have up to four dimensions")
        while values.ndim <= dim:
            values = values[..., np.newaxis]
        size = values.shape[dim]
        first = int(min(max(start, 0), size))
        number = count
        order = None
        if delete:
            number = int(min(number, size))
            if first >= size:
                continue
            places = order = [index for index in range(size) if not first <= index < first + number]
            values = np.delete(values, np.arange(first, min(first + number, size)), axis=dim)
            if values.shape[dim] == 0:
                values = np.zeros((0,), dtype=values.dtype)
        else:
            others = math.prod(values.shape[:dim] + values.shape[dim + 1 :])
            # (the new points are made in double precision first)
            check_wave_size(others * (size + number), max(values.dtype.itemsize, 8), along=size + number)
            number = int(number)
            block_shape = list(values.shape)
            block_shape[dim] = number
            block = np.full(block_shape, value, dtype=np.float64)
            values = np.concatenate(
                [np.take(values, range(first), axis=dim), cast_to(block, values.dtype), np.take(values, range(first, size), axis=dim)],
                axis=dim,
            )
            places = _places_with_new(size, first, number)
        new = _own_coords(wave._own(), _with_values(wave._own(), values), dim, places)
        _store(runtime, item, _follow_layers(wave._own(), new, dim, order))


@operation("InsertPoints", summary="InsertPoints [/M=dim /V=value] before, count, wave, …")
@_all_or_none
def op_insertpoints(runtime, cursor, name) -> None:
    _insert_or_delete(runtime, cursor, delete=False)


@operation("DeletePoints", summary="DeletePoints [/M=dim] start, count, wave, …")
@_all_or_none
def op_deletepoints(runtime, cursor, name) -> None:
    _insert_or_delete(runtime, cursor, delete=True)


def _times_as_layers(data: xr.DataArray, wave) -> int:
    """How often the layers of ``wave`` are layers of the joined ``data``: once,
    but once for each chunk where the chunks of a 4D wave follow as layers."""
    return 1 if "t" in data.dims else wave._own().sizes.get("t", 1)


def _own_layer_values(data: xr.DataArray, waves) -> xr.DataArray:
    """``data``, the ``waves`` joined along the layers: every layer with the
    z value (the photon energy) it had, when all waves have the same units.
    (The layers of a second stack got the step of the first one: 715 eV was
    called 710.) Else images are numbered, and a stack goes on with its step, as
    in Igor."""
    z = [wave._own().coords["z"] for wave in waves]
    units = {str(coord.attrs.get("units", "")).strip() for coord in z}
    if len(units) == 1 and not units & {"", "index"}:
        return _set_coords(data, "z", np.concatenate(
            [np.tile(coord.values, _times_as_layers(data, wave)) for coord, wave in zip(z, waves)]
        ))
    if all(dims_of(wave).ndims == 2 for wave in waves):
        return _set_coords(data, "z", np.arange(len(waves)), "" if len(units) > 1 else None)
    return data


def _own_recorded_values(data: xr.DataArray, stacks) -> None:
    """Every layer of ``data``, the ``stacks`` joined along the layers, has
    the values recorded with its image (its start voltage), as Append images
    gives them; all had those of the first one."""
    joined = deepcopy(dict(stacks[0].data_array.attrs))
    _join_recorded_values(joined, stacks, list(range(data.sizes["z"])))
    data.attrs = deepcopy(data.attrs)
    for keys, entry in _recorded_values(joined).items():
        group = data.attrs if len(keys) == 1 else data.attrs.setdefault(keys[0], {})
        group[keys[-1]] = entry


@operation("Concatenate", summary='Concatenate [/O/NP[=dim]/KILL] {w1, w2, …} or "w1;w2;", dest')
def op_concatenate(runtime, cursor, name) -> None:
    flags = cursor.flags()
    sources = []
    if cursor.tok.is_op("{"):
        literal = cursor.parser.list_literal()
        for node in literal.items:
            sources.append(cursor.wave(node))
    else:
        text = cursor.string()
        for wave_name in [n for n in text.split(";") if n]:
            sources.append(cursor.wave(Dollar(Str(wave_name))))  # as $"name": names may hold ":"
    cursor.expect(",", "a destination wave")
    folder, dest_name = cursor.target()
    cursor.end()
    if not sources:
        raise IgorError("Concatenate: no source waves")
    existing = runtime.find_wave(dest_name, folder, alias=False)
    if existing is not None and any(s.item_id == existing.item_id for s in sources):
        raise IgorError("Concatenate: the destination cannot be one of the sources")
    waves = [runtime.read(item) for item in sources]
    if existing is not None and "O" not in flags:
        waves = [runtime.read(existing)] + waves
    arrays = [_to_igor_array(np.asarray(w.values), dims_of(w)) for w in waves]
    if flags.raw("NP") is not None:
        dim = flags.choice("NP", (0, 1, 2, 3), 0)
        width = max(max(a.ndim for a in arrays), dim + 1)
        arrays = [a.reshape(a.shape + (1,) * (width - a.ndim)) for a in arrays]
        result = np.concatenate(arrays, axis=dim)
    else:
        shapes = [a.shape for a in arrays]
        alike = all(s == shapes[0] for s in shapes)
        if alike and len(shapes[0]) < 4 and "NP" not in flags:
            dim = len(shapes[0])
            result = np.stack(arrays, axis=dim)
        else:
            shared = 0
            low = min(len(s) for s in shapes)
            while shared < low and all(s[shared] == shapes[0][shared] for s in shapes):
                shared += 1
            if alike and "NP" in flags:  # longer along the last dimension, no new one
                shared -= 1
            dim = shared
            pieces = [np.reshape(a, a.shape[:dim] + (-1,), order="F") for a in arrays]
            result = np.concatenate(pieces, axis=dim)
    if result.ndim > 4:
        raise IgorError("Concatenate: the result would have more than four dimensions")
    template = waves[0].xr
    data = _with_values(template, result)
    if dim == 2 and all(wave.ndim >= 3 for wave in waves):  # (the chunks of 4D data share their layers' values)
        data = _own_layer_values(data, waves)
        _own_recorded_values(
            data, [runtime.item_of(wave).stack for wave in waves for _chunk in range(_times_as_layers(data, wave))]
        )
    elif dim == 3:
        data.attrs = deepcopy(data.attrs)
        keep_shared_layer_values(data.attrs, [wave._own().attrs for wave in waves[1:]], data.sizes["z"])
    runtime.create_wave(folder, dest_name, data, overwrite=True)
    if "KILL" in flags:
        for item in {item.item_id: item for item in sources}.values():  # (given twice: killed once)
            removed = runtime.session.remove(item)
            runtime.console._transaction.append(("remove", removed))


def _sorted_order(runtime, name: str, keys, falling: bool) -> np.ndarray:
    """The points of the ``keys`` (waves) in the order of their values, the
    first key before the next. Whole numbers are compared as they are: as
    double precision, times in ns were all the same."""
    values = [np.asarray(runtime.read(key).values).ravel() for key in keys]
    if any(one.size != values[0].size for one in values):
        raise IgorError(f"{name}: the key waves must have the same length")
    if any(np.iscomplexobj(one) for one in values):
        raise _real_only(name)
    order = np.lexsort(tuple(reversed(values)))
    return order[::-1] if falling else order


@operation("Sort", summary="Sort [/R/A] key or {key1, key2}, wave, …")
@_all_or_none
def op_sort(runtime, cursor, name) -> None:
    flags = cursor.flags()
    if cursor.tok.is_op("{"):
        literal = cursor.parser.list_literal()
        keys = [cursor.wave(node) for node in literal.items]
    else:
        keys = [cursor.wave()]
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    order = _sorted_order(runtime, "Sort", keys, "R" in flags)
    for item in items:
        wave = runtime.read(item)
        values = np.asarray(wave.values)
        dims = dims_of(wave)
        igor = _to_igor_array(values, dims)
        if igor.shape[0] != order.size:
            raise IgorError(f"Sort: '{item.name}' has {igor.shape[0]} rows, the key {order.size}")
        _store(
            runtime, item, _with_values(wave._own(), igor[order]),
            pixels_moved=not np.array_equal(order, np.arange(order.size)),
        )


def _dim_flag(flags, default: int) -> int:
    """/DIM=d: -1 (the whole wave as 1D) or a dimension 0 to 3."""
    dim = flags.number("DIM", default)
    if dim is None:
        return default
    if not (-1 <= dim <= 3 and float(dim).is_integer()):
        raise IgorError(f"{flags.cursor.name}: /DIM={format_number(dim)} is not one of -1, 0, 1, 2, 3")
    return int(dim)


@operation("Reverse", summary="Reverse [/DIM=d /P] wave [/D=dest], …")
@_all_or_none
def op_reverse(runtime, cursor, name) -> None:
    flags = cursor.flags()
    dim = _dim_flag(flags, -1)
    jobs = []
    while True:
        item = cursor.wave()
        own = cursor.flags(of_wave=True)
        jobs.append((item, own.name_node("D")))
        if not cursor.accept(","):
            break
    cursor.end()
    for item, dest in jobs:
        wave = runtime.read(item)
        data = wave._own()
        dims = Dims(data)
        values = np.asarray(data.values)
        # Turned under the same axes (the whole wave, or with /P): the
        # drawing has no place (with the axes turned too, it keeps its own).
        moved = dim < 0 and dims.ndims > 1 or "P" in flags
        if dim < 0 and dims.ndims > 1:
            new_values = values.ravel()[::-1].reshape(values.shape)
            new = data.copy(deep=False, data=new_values)
            for turned in (2, 3)[: max(0, dims.ndims - 2)]:
                new = _follow_layers(data, new, turned, list(range(dims.sizes[2]))[::-1])
        else:
            use = 0 if dim < 0 else dim
            if use >= dims.ndims:
                raise IgorError(f"Reverse: '{item.name}' has no dimension {use}")
            axis = dims.axes[use]
            new = data.copy(deep=False, data=np.flip(values, axis=axis).copy())
            new = _follow_layers(data, new, use, list(range(dims.sizes[use]))[::-1])
            if "P" not in flags:
                coords = dims.coords(use)[::-1]
                new = _set_coords(new, dims.name(use), coords)
        _write_result(runtime, cursor, item, dest, new, pixels_moved=moved)


def _write_result(
    runtime, cursor, item, dest_node, data: xr.DataArray, *, pixels_moved: bool = False
) -> None:
    """In place, or into /D=dest (created or overwritten), of an operation
    that is _all_or_none."""
    if dest_node is None:
        _store(runtime, item, data, pixels_moved=pixels_moved)
        return
    folder, dest_name = cursor.target(dest_node)
    runtime.check_wave_name(folder, dest_name)
    runtime.hold(
        runtime.find_wave(dest_name, folder, alias=False),
        lambda: runtime.create_wave(folder, dest_name, data, overwrite=True),
    )


@operation("Rotate", summary="Rotate points, wave, …")
@_all_or_none
def op_rotate(runtime, cursor, name) -> None:
    shift = whole(round_away(cursor.number()), "Rotate: the number of points")
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    for item in items:
        wave = runtime.read(item)
        data = wave._own()
        dims = Dims(data)
        values = np.asarray(data.values)
        if dims.ndims == 1:
            new = data.copy(deep=False, data=np.roll(values, shift))
            offset, delta = dims.scaling(0)
            if dims.uniform(0) and values.size:
                # Values that don't wrap around keep their X: a rotation
                # by more than the wave's length moves them by the rest,
                # in the rotation's direction.
                moved = shift % values.size if shift >= 0 else -(-shift % values.size)
                new = _set_coords(new, dims.name(0), offset - moved * delta + delta * np.arange(dims.sizes[0]))
        else:
            new = data.copy(deep=False, data=np.roll(values.ravel(), shift).reshape(values.shape))
        _store(runtime, item, new, pixels_moved=dims.ndims > 1 and shift % max(values.size, 1) != 0)


@operation("Unwrap", summary="Unwrap modulus, wave, …")
@_all_or_none
def op_unwrap(runtime, cursor, name) -> None:
    """Undo ``wave = mod(wave, modulus)``: wherever a value jumps from the
    one before by more than half the modulus, it and the rest of the wave
    move by the multiple of the modulus that removes the jump. 1D waves
    only, as in Igor; points without a value (NaN) stay as they are and do
    not count as the value before."""
    modulus = float(cursor.number())
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    if not math.isfinite(modulus) or modulus == 0:
        raise IgorError("Unwrap: the modulus must be a number other than 0")
    period = abs(modulus)
    for item in items:
        wave = runtime.read(item)
        values = np.asarray(wave.values)
        if dims_of(wave).ndims != 1:
            raise IgorError(f"Unwrap: '{item.name}' is not 1D (Unwrap works with 1D waves only)")
        if np.iscomplexobj(values):
            raise IgorError(f"Unwrap: '{item.name}' is complex; unwrap its phase, a real wave")
        result = np.asarray(values, dtype=np.float64).copy()
        finite = np.isfinite(result)
        if np.count_nonzero(finite) > 1:
            result[finite] = np.unwrap(result[finite], period=period)
        data = wave._own().copy(deep=False, data=cast_to(result, _result_dtype(values.dtype)))
        _store(runtime, item, data)


@operation("SplitWave", summary='SplitWave [/N=baseName or /NAME="a;b;" /SDIM=n /SCL=1 /DDF=folder /O /NOTE] wave', flags="FREE OREF")
def op_splitwave(runtime, cursor, name) -> None:
    """New waves of the columns of a 2D wave, the layers of a 3D one or the
    chunks of a 4D one (/SDIM: the dimensions of the new waves, 1 up to one
    fewer than the wave's). They are named baseName0, baseName1… (/N) or
    from a list (/NAME); /SCL=1 copies the scaling and units of the
    dimensions they keep, and gives each image the z value of its layer (a
    chunk its t value, in its record). S_waveNames lists them."""
    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    for unsupported in ("FREE", "OREF"):
        if unsupported in flags:
            raise IgorError(f"SplitWave: /{unsupported} (free waves) is not available in athina")
    wave = runtime.read(item)
    dims = dims_of(wave)
    if dims.ndims < 2:
        raise IgorError(f"SplitWave: '{item.name}' must have two or more dimensions")
    keep = flags.number("SDIM")
    keep = dims.ndims - 1 if keep is None else int(keep)
    if not 1 <= keep < dims.ndims:
        raise IgorError(f"SplitWave: /SDIM must be from 1 to {dims.ndims - 1}")
    igor = _to_igor_array(np.asarray(wave.values), dims)
    kept_shape = igor.shape[:keep]
    count = int(np.prod(igor.shape[keep:]))
    # Igor's memory order: the first remaining dimension varies fastest.
    pieces = igor.reshape(*kept_shape, count, order="F")
    names_text = flags.string("NAME")
    base = flags.string("N")
    if names_text is not None:
        names = [part for part in str(names_text).split(";") if part]
        if len(names) < count:
            given = len(names)
            raise IgorError(
                f"SplitWave: /NAME gives {given} name{'' if given == 1 else 's'} for {count} waves"
            )
        names = names[:count]
    elif base is not None:
        names = [f"{base}{index}" for index in range(count)]
    else:
        raise IgorError("SplitWave: name the new waves with /N=baseName or /NAME=\"a;b;…\"")
    if len({composed(wave_name).casefold() for wave_name in names}) < count:
        raise IgorError("SplitWave: /NAME has one name twice: each new wave needs its own")
    folder = runtime.current_folder()
    target = flags.string("DDF")
    if target is not None:
        folder = _split_destination_folder(runtime, str(target))
    for wave_name in names:
        if folder == item.parent_id and wave_name.casefold() == item.name.casefold():
            raise IgorError("SplitWave: the source wave cannot be overwritten")
        if runtime.find_wave(wave_name, folder, alias=False) is not None and "O" not in flags:
            raise IgorError(f"SplitWave: a wave named '{wave_name}' already exists (use /O to overwrite)")
    copy_scaling = flags.choice("SCL", (0, 1), 0) == 1
    note = runtime.wave_note(wave) if "NOTE" in flags else ""
    for index, wave_name in enumerate(names):
        values = np.ascontiguousarray(pieces[..., index])
        data = runtime.new_data(list(kept_shape), values.dtype, values=_from_igor_array(values))
        if copy_scaling:
            for dim in range(keep):
                axis = dims.name(dim)
                data = _set_coords(data, axis, np.asarray(wave._own().coords[axis].values), units=dims.units(dim))
            units = str(wave._own().attrs.get("units", "") or "")
            if units:
                data.attrs["units"] = units
            if keep == 2:
                # An image has the value of its layer (its photon energy) as
                # its own, as Save Layer gives it; Concatenate takes it back.
                layer = wave._own().coords["z"][[index % dims.sizes[2]]]
                data = data.assign_coords(z=("z", np.asarray(layer.values, dtype=np.float64), dict(layer.attrs)))
            if dims.ndims == 4 and keep > 1:
                chunk = index // math.prod(dims.sizes[keep:3])
                data.attrs[CHUNKS_METADATA_KEY] = [
                    {"operation": "extract_chunks", "chunks": [chunk], "t_values": [float(dims.coords(3)[chunk])]}
                ]
        created = runtime.create_wave(folder, wave_name, data, overwrite=True)
        if note:
            from pyathina.experiment import USER_NOTE_METADATA_KEY

            created.metadata[USER_NOTE_METADATA_KEY] = {
                "text": note.replace("\r", "\n"),
            }
    runtime.set_variable("S_waveNames", "".join(f"{n};" for n in names))


def _split_destination_folder(runtime, path: str) -> str:
    """SplitWave/DDF: the folder ``path`` (made when missing)."""
    try:
        return runtime.folder_from_path(path)
    except IgorError:
        pass
    parent_text, leaf = runtime.split_name(path.rstrip(":")) if ":" in path.rstrip(":") else ("", path.rstrip(":"))
    parent = runtime.folder_from_path(parent_text) if parent_text else runtime.current_folder()
    folder = runtime.experiment.create_folder(leaf.strip("'"), parent_id=parent)
    runtime.console._transaction.append(("folder_add", folder.folder_id))
    return folder.folder_id


# -------------------------------------------------------------- analysis


def _x_axis(dims: Dims, dim: int, xwave, point_scaling: bool, *, edges: bool = False) -> np.ndarray:
    """The X of every point of a dimension, or with dim -1 of the whole wave
    as 1D. ``edges``: an X wave of one point more has the bins' edges."""
    size = dims.sizes[dim] if dim >= 0 else math.prod(dims.sizes)
    if point_scaling:
        return np.arange(size, dtype=np.float64)
    if xwave is not None:
        xs = np.asarray(xwave.values, dtype=np.float64).ravel()
        if xs.size < size:
            raise IgorError("the X wave has fewer points than the data")
        return xs if edges and xs.size == size + 1 else xs[:size]
    if dim < 0:
        offset, delta = dims.scaling(0)
        return offset + delta * np.arange(size)
    return dims.coords(dim)


def _whole_wave_dim(dims: Dims) -> int:
    """_x_axis' dimension for a search, which takes images and stacks as 1D:
    their points go on along X with the step of the rows, as in WaveStats."""
    return 0 if dims.ndims == 1 else -1


def _calculus_dim(flags, dims: Dims) -> int:
    """Rows without /DIM; -1 for /DIM=-1, the whole wave as 1D, where that
    is something else."""
    dim = _dim_flag(flags, 0)
    return 0 if dim < 0 and dims.ndims == 1 else dim


def _calculus_jobs(runtime, cursor):
    flags = cursor.flags()
    jobs = []
    while True:
        item = cursor.wave()
        own = cursor.flags(of_wave=True)
        xnode = own.name_node("X")
        jobs.append((item, own.name_node("D"), cursor.wave(xnode) if xnode is not None else None))
        if not cursor.accept(","):
            break
    cursor.end()
    return flags, jobs


@operation("Differentiate", summary="Differentiate [/DIM=d /METH=m /EP=e /P] wave [/X=xw] [/D=dest], …")
@_all_or_none
def op_differentiate(runtime, cursor, name) -> None:
    flags, jobs = _calculus_jobs(runtime, cursor)
    method = flags.choice("METH", (0, 1, 2), 0)
    end_points = flags.choice("EP", (0, 1), 0)
    for item, dest, xitem in jobs:
        wave = runtime.read(item)
        data = wave._own()
        dims = Dims(data)
        dim = _calculus_dim(flags, dims)
        if dim >= dims.ndims:
            raise IgorError(f"{name.capitalize()}: '{item.name}' has no dimension {dim}")
        xs = _x_axis(dims, dim, runtime.read(xitem) if xitem else None, "P" in flags)
        axis = dims.axes[dim] if dim >= 0 else 0
        # No slope where X does not go on: over a step of 0, and at a turn,
        # between two points on the same side of it.
        way = np.sign(np.diff(xs))
        if method:
            none = np.r_[way, way[-1:]] == 0 if method == 1 else np.r_[way[:1], way] == 0
        else:
            none = np.r_[way[:1], way] * np.r_[way, way[-1:]] <= 0

        def derivative(values):
            y = np.moveaxis(values, axis, -1)
            if y.shape[-1] < 2:
                return np.zeros_like(values)
            with np.errstate(all="ignore"):
                if method in (1, 2):
                    d = np.diff(y, axis=-1) / np.diff(xs)
                    edge = d[..., -1:] if method == 1 else d[..., :1]
                    d = np.concatenate([d, edge] if method == 1 else [edge, d], axis=-1)
                else:
                    d = np.gradient(y, xs, axis=-1, edge_order=1)
            d[..., none] = np.nan
            return np.moveaxis(d, -1, axis)

        result = _by_part(derivative, data.values, whole=dim < 0)
        out_dtype = _result_dtype(np.asarray(wave.values).dtype)
        new = data.copy(deep=False, data=cast_to(result, out_dtype))
        if end_points == 1 and dim >= 0 and dims.sizes[dim] > 1:
            drop = {0: [0, -1], 1: [-1], 2: [0]}[method]
            keep = np.delete(np.arange(dims.sizes[dim]), [d % dims.sizes[dim] for d in drop])
            new = new.isel({dims.name(dim): keep})
            none = none[keep]
        if none.any():
            runtime.write(
                f"  note: no derivative (NaN) at {none.sum()} of the {none.size} X values of '{item.name}': X stays the same or "
                "turns back there. Divide the scan at its turns, or average the readings at one X, first"
            )
        _write_result(runtime, cursor, item, dest, new)


@operation("Integrate", summary="Integrate [/DIM=d /METH=m /T /P] wave [/X=xw] [/D=dest], …")
@_all_or_none
def op_integrate(runtime, cursor, name) -> None:
    flags, jobs = _calculus_jobs(runtime, cursor)
    method = 1 if "T" in flags else flags.choice("METH", (0, 1, 2), 0)
    for item, dest, xitem in jobs:
        wave = runtime.read(item)
        data = wave._own()
        dims = Dims(data)
        dim = _calculus_dim(flags, dims)
        if dim >= dims.ndims:
            raise IgorError(f"{name.capitalize()}: '{item.name}' has no dimension {dim}")
        if dim < 0 and method == 2:
            raise IgorError("Integrate/METH=2 adds a point: give the dimension with /DIM=0 to 3")
        xs = _x_axis(dims, dim, runtime.read(xitem) if xitem else None, "P" in flags, edges=True)
        steps = np.diff(xs)
        if not steps.size:  # one point is as wide as the step of its axis
            steps = np.array([1.0 if "P" in flags else dims.scaling(max(dim, 0))[1]])
        axis = dims.axes[dim] if dim >= 0 else 0

        def integral(values):
            y = np.moveaxis(values, axis, -1)
            n = y.shape[-1]
            widths = np.append(steps, steps[-1])[:n]
            if method == 1:
                out = np.zeros(y.shape)
                if n > 1:
                    out[..., 1:] = np.cumsum(0.5 * steps[: n - 1] * (y[..., :-1] + y[..., 1:]), axis=-1)
            elif method == 2:
                out = np.concatenate([np.zeros(y.shape[:-1] + (1,)), np.cumsum(widths * y, axis=-1)], axis=-1)
            else:
                out = np.cumsum(widths * y, axis=-1)
            return np.moveaxis(out, -1, axis)

        result = _by_part(integral, data.values, whole=dim < 0)
        out_dtype = _result_dtype(np.asarray(wave.values).dtype)
        result = cast_to(result, out_dtype)
        if method == 2:
            new = resize_like(data, result)  # one more point along the dimension
        else:
            new = data.copy(deep=False, data=result)
        _write_result(runtime, cursor, item, dest, new)


def _pad_mode(end_effect: int) -> str:
    return {0: "reflect", 1: "wrap", 2: "constant", 3: "edge"}.get(int(end_effect), "reflect")


def _pad_last(values: np.ndarray, before: int, after: int, mode: str) -> np.ndarray:
    width = [(0, 0)] * (values.ndim - 1) + [(before, after)]
    if mode == "constant":
        return np.pad(values, width)
    if mode == "reflect" and values.shape[-1] < 2:
        mode = "edge"
    return np.pad(values, width, mode=mode)


def _binomial(y: np.ndarray, passes: int, mode: str) -> np.ndarray:
    """Binomial smoothing along the last axis, ``passes`` times."""
    y = y.astype(np.float64)
    if y.shape[-1] < 2:
        return y
    for _ in range(max(passes, 0)):
        padded = _pad_last(y, 1, 1, mode)
        y = 0.25 * padded[..., :-2] + 0.5 * padded[..., 1:-1] + 0.25 * padded[..., 2:]
    return y


def _boxcar(y: np.ndarray, width: int, passes: int, mode: str) -> np.ndarray:
    """Sliding average along the last axis; NaNs are skipped, as in Igor."""
    y = y.astype(np.float64)
    before = width // 2
    after = width - 1 - before
    if y.shape[-1] < 2 or width < 2:
        return y
    for _ in range(max(passes, 1)):
        padded = _pad_last(y, before, after, mode)
        finite = ~np.isnan(padded)
        with np.errstate(all="ignore"):  # INF and -INF in one run average to NaN
            total = window_sums(np.where(finite, padded, 0.0), width)
            number = window_sums(finite.astype(np.float64), width)
            y = np.where(number > 0, total / np.maximum(number, 1), np.nan)
    return y


def _running_percentile(y: np.ndarray, width: int, percentile: float) -> np.ndarray:
    """Running percentile along the last axis; the window shrinks at the
    ends and NaNs are skipped."""
    import warnings

    from numpy.lib.stride_tricks import sliding_window_view

    before = width // 2
    after = width - 1 - before
    pad = [(0, 0)] * (y.ndim - 1) + [(before, after)]
    padded = np.pad(y.astype(np.float64), pad, constant_values=np.nan)
    windows = sliding_window_view(padded, width, axis=-1)
    # The windows are a view, but the percentile copies them: a few
    # million values at a time (all at once took the wave's size times the
    # window's, gigabytes for a large wave and window).
    out = np.empty(y.shape, dtype=np.float64)
    rows = max(math.prod(y.shape[:-1]), 1)
    step = max(1, (1 << 22) // (rows * width))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, y.shape[-1], step):
            part = windows[..., start : start + step, :]
            if percentile == 50:
                out[..., start : start + step] = np.nanmedian(part, axis=-1)
            else:
                out[..., start : start + step] = np.nanpercentile(part, percentile, axis=-1, method="weibull")
    return out


@operation("Smooth", summary="Smooth [/B[=passes] /M=threshold /S=2|4 /E=e /DIM=d] num, wave, …", flags="EVEN MPCT R")
@_all_or_none
def op_smooth(runtime, cursor, name) -> None:
    flags = cursor.flags()
    num = cursor.number()
    cursor.expect(",", "a wave")
    items = cursor.waves()
    cursor.end()
    mode = _pad_mode(flags.choice("E", (0, 1, 2, 3), 0))
    dim = _dim_flag(flags, -1)
    # Igor's limits: num (passes, or points in the window) and /B's passes
    # are 1 to 32767; larger ones only took memory or time.
    if "S" not in flags and not num <= 32767:
        raise IgorError("Smooth: num is from 1 to 32767")
    if "B" in flags and not (flags.number("B", 1) or 1) <= 32767:
        raise IgorError("Smooth: /B=passes is from 1 to 32767")
    for item in items:
        wave = runtime.read(item)
        data = wave._own()
        dims = Dims(data)
        values = np.asarray(data.values)
        out_dtype = values.dtype
        if "M" in flags:
            threshold = flags.number("M", 0.0)
            replacement = flags.number("R", None)
            percentile = float(flags.number("MPCT", 50.0))
            width = int(num)

            def one(y):
                if width <= 1 or not y.size:
                    return y.astype(np.float64)
                smooth = _running_percentile(y, width, percentile)
                if threshold is None or threshold == 0:
                    return smooth if replacement is None else np.full_like(smooth, replacement)
                if math.isnan(threshold):
                    fill = smooth if replacement is None else np.full_like(smooth, replacement)
                    return np.where(np.isnan(y), fill, y)
                outlier = np.abs(y - smooth) > threshold
                fill = smooth if replacement is None else np.full_like(smooth, replacement)
                return np.where(outlier, fill, y)

        elif "S" in flags:
            from scipy.signal import savgol_filter

            order = flags.whole("S", 2)
            width = int(num)
            if order not in (2, 4):
                raise IgorError("Smooth/S: the order must be 2 or 4")
            if width % 2 == 0 or width < 5:
                raise IgorError("Smooth/S: the number of points must be odd, 5 to 25")
            out_dtype = _result_dtype(values.dtype)  # (beside a step it goes beyond the wave's values)
            scipy_mode = {"reflect": "mirror", "wrap": "wrap", "constant": "constant", "edge": "nearest"}[mode]

            def one(y):
                if y.shape[-1] < width:
                    return y.astype(np.float64)
                return savgol_filter(y.astype(np.float64), width, order, mode=scipy_mode, axis=-1)

        elif "B" in flags:
            passes = flags.whole("B", 1) or 1
            width = int(num)
            if width % 2 == 0 and "EVEN" not in flags:
                width += 1

            def one(y):
                return _boxcar(y, width, passes, mode)

        else:
            passes = int(num)

            def one(y):
                return _binomial(y, passes, mode)

        if dim < 0 or dims.ndims == 1:
            result = _by_part(one, values, whole=True)
        else:
            if dim >= dims.ndims:
                raise IgorError(f"Smooth: '{item.name}' has no dimension {dim}")
            axis = dims.axes[dim]
            result = _by_part(lambda y: np.moveaxis(one(np.moveaxis(y, axis, -1)), -1, axis), values)
        _store(runtime, item, data.copy(deep=False, data=cast_to(result, out_dtype)))


def _stats(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    n = finite.size
    result = {
        "V_npnts": float(n),
        "V_numNaNs": float(np.count_nonzero(np.isnan(values))),
        "V_numINFs": float(np.count_nonzero(np.isinf(values))),
    }
    if n == 0:
        for key in ("V_avg", "V_Sum", "V_sdev", "V_sem", "V_rms", "V_adev", "V_skew", "V_kurt", "V_min", "V_max"):
            result[key] = math.nan
        return result
    mean = float(np.mean(finite))
    sdev = float(np.std(finite, ddof=1)) if n > 1 else math.nan
    with np.errstate(all="ignore"):
        result.update(
            V_avg=mean,
            V_Sum=float(np.sum(finite)),
            V_sdev=sdev,
            V_sem=sdev / math.sqrt(n) if n > 1 else math.nan,
            V_rms=float(np.sqrt(np.mean(finite**2))),
            V_adev=float(np.mean(np.abs(finite - mean))),
            V_skew=float(np.mean(((finite - mean) / sdev) ** 3)) if n > 1 and sdev else math.nan,
            V_kurt=float(np.mean(((finite - mean) / sdev) ** 4) - 3) if n > 1 and sdev else math.nan,
            V_min=float(np.min(finite)),
            V_max=float(np.max(finite)),
        )
    return result


_DIM_LABELS = ("Row", "Col", "Layer", "Chunk")
# The higher moments, which WaveStats/M=1 sets to NaN.
_HIGHER_MOMENTS = ("V_sdev", "V_sem", "V_rms", "V_adev", "V_skew", "V_kurt")
# The rows of Igor's M_WaveStats (meanL1 and meanL2 are the confidence
# interval of the mean, which has no V_ variable).
_M_WAVESTATS_ROWS = (
    "V_npnts", "V_numNaNs", "V_numINFs", "V_avg", "V_sdev", "V_rms", "V_adev",
    "V_skew", "V_kurt", "V_minloc", "V_min", "V_maxloc", "V_max",
    "V_minRowLoc", "V_minColLoc", "V_minLayerLoc", "V_minChunkLoc",
    "V_maxRowLoc", "V_maxColLoc", "V_maxLayerLoc", "V_maxChunkLoc",
    "V_startRow", "V_endRow", "V_Sum", "meanL1", "meanL2", "V_sem",
    "V_startCol", "V_endCol", "V_startLayer", "V_endLayer", "V_startChunk", "V_endChunk",
)


def _igor_order(values: np.ndarray, dims: Dims) -> np.ndarray:
    """``values`` with its axes in Igor's order (rows, columns, layers,
    chunks), without a single layer that makes a stack a 2D wave."""
    extra = tuple(axis for axis in range(values.ndim) if axis not in dims.axes)
    if extra:
        values = values.squeeze(axis=extra)
        axes = [axis - sum(1 for gone in extra if gone < axis) for axis in dims.axes]
    else:
        axes = list(dims.axes)
    return np.transpose(values, axes)


# WaveStats /C=method: the parts of complex values, by bit.
_WAVESTATS_PARTS = ((1, "real"), (2, "imaginary"), (4, "magnitude"), (8, "phase"))


def _wavestats_part(values: np.ndarray, part: str | None) -> np.ndarray:
    """The values WaveStats takes (float64): a part of complex values
    (/C), else the values; the phase is atan2(imag, real) in radians."""
    if part is None:
        return np.asarray(values, dtype=np.float64)
    if part == "real":
        return np.asarray(values.real, dtype=np.float64)
    if part == "imaginary":
        return np.asarray(values.imag, dtype=np.float64)
    if part == "magnitude":
        return np.abs(values.astype(np.complex128))
    return np.arctan2(values.imag.astype(np.float64), values.real.astype(np.float64))


@operation(
    "WaveStats",
    summary="WaveStats [/Q /M=1|2 /R=[a,b] or (x1,x2) /RMD=[..][..] /P /W /ALPH=a /C=method] wave",
)
def op_wavestats(runtime, cursor, name) -> None:
    """Igor's WaveStats, as Igor Pro 9.05 gives it (checked there): the
    statistics of the finite values; V_minloc and V_maxloc are the X of the
    point in the wave taken as one dimension (x0 + dx * point); with /RMD
    the ranges are the block's; locations of dimensions the wave lacks, and
    the higher moments with /M=1, are NaN.

    Complex waves (/C=method, Igor's documented bits): 1 the real part, 2
    the imaginary part, 4 the magnitude, 8 the phase atan2(imag, real).
    Method 0 (the default) takes the real part. A method other than 0
    makes M_WaveStats, one column per part chosen in that order (2D even
    for one part; the range rows only in the first column, the confidence
    interval of the real part only, as Igor 9.05 gives it); the V_
    variables are those of the
    first, and V_numINFs is 0. Igor 9.05 sets V_endRow to 2·(N−1) for a
    complex wave of N points; athina gives the last row, N−1, as Igor's
    page defines it."""
    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    wave = runtime.read(item)
    data = wave._own()
    dims = Dims(data)
    # Igor's flat order: rows fastest, then columns, layers and chunks.
    raw = _igor_order(np.asarray(data.values), dims).ravel(order="F")
    method = 0
    parts: list[str | None] = [None]
    if np.iscomplexobj(raw):
        value = flags.number("C", 0)
        method = int(value) if value is not None and math.isfinite(value) else -1
        if not 0 <= method <= 15 or method != value:
            raise IgorError("WaveStats: /C is a sum of 1 (real), 2 (imaginary), 4 (magnitude) and 8 (phase)")
        parts = [part for bit, part in _WAVESTATS_PARTS if method & bit] or ["real"]
    rmd = flags.ranges("RMD")
    specs = flags.ranges("R")
    ranges = {f"V_{end}{label}": math.nan for label in _DIM_LABELS for end in ("start", "end")}
    if rmd:
        vectors = [
            runtime.span_vector(span, kind, dims, dim, cursor.ctx, name=item.name)
            for dim, (kind, span) in enumerate(rmd[: dims.ndims])
        ]
        vectors += [np.arange(dims.sizes[dim]) for dim in range(len(vectors), dims.ndims)]
        for label, vector in zip(_DIM_LABELS, vectors):
            if vector.size:
                ranges[f"V_start{label}"] = float(vector[0])
                ranges[f"V_end{label}"] = float(vector[-1])
        grids = np.meshgrid(*vectors, indexing="ij")
        points = np.ravel_multi_index(grids, dims.sizes, order="F").ravel(order="F")
    else:
        start, end = 0, raw.size - 1
        if specs:
            start, end = _flat_range(runtime, cursor, dims, raw.size, specs[0])
        ranges["V_startRow"], ranges["V_endRow"] = float(start), float(end)
        points = np.arange(start, end + 1)
    lower_only = flags.choice("M", (1, 2), 2) == 1
    unscaled = "P" in flags
    alpha = flags.number("ALPH", 0.05)
    results = []
    for index, part in enumerate(parts):
        segment = _wavestats_part(raw[points], part)
        stats = _wavestats_of(segment, points, dims, lower_only=lower_only, unscaled=unscaled, rmd=bool(rmd))
        stats.update(ranges)
        if method:
            stats["V_numINFs"] = 0.0  # as Igor's /C mode
            if index:  # Igor 9.05 gives the range in the first column only
                stats.update(dict.fromkeys(ranges, math.nan))
        # The confidence interval of the mean at significance /ALPH (0.05);
        # Igor 9.05 gives it for the real part only (NaN for the others).
        count = stats["V_npnts"]
        stats["meanL1"] = stats["meanL2"] = math.nan
        if count > 1 and not lower_only and 0.0 < alpha < 1.0 and part in (None, "real"):
            from scipy.stats import t as student_t

            reach = float(student_t.ppf(1.0 - alpha / 2.0, count - 1)) * stats["V_sem"]
            stats["meanL1"] = stats["V_avg"] - reach
            stats["meanL2"] = stats["V_avg"] + reach
        results.append(stats)
    stats = results[0]
    for key, value in stats.items():
        if key not in ("meanL1", "meanL2"):
            dict.__setitem__(runtime.variables, key, float(value))
    if "Q" not in flags:
        def show(keys):
            parts_text = [f"{k}= {format_number(stats[k])};" for k in keys if k in stats]
            if parts_text:
                runtime.write("  " + " ".join(parts_text))

        shown_labels = _DIM_LABELS[: dims.ndims]
        show(("V_npnts", "V_numNaNs", "V_numINFs", "V_avg"))
        show(("V_Sum",) if lower_only else ("V_Sum", "V_sdev", "V_sem"))
        if not lower_only:
            show(("V_rms", "V_adev", "V_skew", "V_kurt"))
        show(("V_minloc", "V_min", "V_maxloc", "V_max"))
        show(tuple(f"V_{prefix}{label}Loc" for label in shown_labels for prefix in ("min", "max")))
        show(tuple(f"V_{end}{label}" for label in shown_labels for end in ("start", "end")
                   if label == "Row" or rmd))
    if "W" in flags or method:
        table = np.array(
            [[result[key] for key in _M_WAVESTATS_ROWS] for result in results], dtype=np.float64
        ).T
        if table.shape[1] == 1 and not method:
            table = table[:, 0]  # a column per part with /C, as in Igor
        runtime.create_wave(
            runtime.current_folder(), "M_WaveStats",
            runtime.new_data(table.shape, np.float64, values=_from_igor_array(table)),
            overwrite=True,
        )


def _wavestats_of(segment, points, dims: Dims, *, lower_only: bool, unscaled: bool, rmd: bool) -> dict:
    """WaveStats of the real values ``segment``, taken from the wave's
    ``points`` (flat Igor order): the moments and where the minimum and
    maximum are."""
    stats = _stats(segment)
    if lower_only:
        stats.update(dict.fromkeys(_HIGHER_MOMENTS, math.nan))
    # The places of V_min and V_max, which leave out NaN and INF as the
    # other statistics do (not of an INF in the wave).
    finite = np.isfinite(segment)
    for prefix, chooser in (("min", np.argmin), ("max", np.argmax)):
        stats[f"V_{prefix}loc"] = math.nan
        for label in _DIM_LABELS:
            stats[f"V_{prefix}{label}Loc"] = math.nan
        if not finite.any():
            continue
        fill = np.inf if prefix == "min" else -np.inf
        point = int(points[int(chooser(np.where(finite, segment, fill)))])
        where = np.unravel_index(point, dims.sizes, order="F")
        # /P gives the point itself, except with /RMD on a wave of two or
        # more dimensions, where Igor keeps the X.
        if unscaled and not (rmd and dims.ndims > 1):
            stats[f"V_{prefix}loc"] = float(point)
        else:
            stats[f"V_{prefix}loc"] = float(dims.to_scale(0, point))
        if dims.ndims == 1:  # always a point number for 1D waves
            stats[f"V_{prefix}RowLoc"] = float(where[0])
            continue
        for dim, label in enumerate(_DIM_LABELS[: dims.ndims]):
            index = where[dim]
            stats[f"V_{prefix}{label}Loc"] = float(index if unscaled else dims.to_scale(dim, index))
    return stats


def _range_ends(runtime, cursor, dims: Dims, count: int, spec) -> tuple[int, int]:
    """/R=[a,b] (points) or /R=(x1,x2) (X of dimension 0) on the wave as 1D:
    the points of a and b in the order given, not clipped."""
    kind, span = spec
    offset, delta = dims.scaling(0)

    def point(node, default):
        if node is None or node is STAR:
            return default
        value = runtime.number(node, cursor.ctx)
        if kind == "(":
            value = float(dims.to_index(0, value)) if dims.ndims == 1 else (value - offset) / (delta or 1.0)
        if not math.isfinite(value):
            return count - 1 if value > 0 else 0
        return int(math.floor(value + 0.5))

    first = point(span.start, 0)
    last = point(span.end, count - 1)  # [a] alone: to the end
    return first, last


def _flat_range(runtime, cursor, dims: Dims, count: int, spec) -> tuple[int, int]:
    """/R=[a,b] (points) or /R=(x1,x2) (X of dimension 0) on the wave as 1D.
    A range beside the wave ends one before its start: it holds no point."""
    first, last = sorted(_range_ends(runtime, cursor, dims, count, spec))
    first = max(first, 0)
    return first, max(min(last, count - 1), first - 1)  # (-3 was counted from the end)


def _search_range(runtime, cursor, dims: Dims, count: int, spec) -> tuple[int, int]:
    """/R of FindLevel, FindLevels and FindPeak: the first and last points
    of the search, in the order given (b before a searches backwards);
    /R=[a] or /R=(x) runs to the end of the wave."""
    first, last = _range_ends(runtime, cursor, dims, count, spec)
    return min(max(first, 0), count - 1), min(max(last, 0), count - 1)


def _search_points(values: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Points from start to stop (either way round), in that order, whose
    values are finite: searches skip NaN and INF."""
    if values.size == 0:
        return np.zeros(0, dtype=np.int64)
    step = 1 if stop >= start else -1
    order = np.arange(start, stop + step, step)
    return order[np.isfinite(values[order])]


def _odd_box(box) -> int:
    """/B=box of FindLevel and FindPeak: an even box is the next odd one;
    1 to 32767, as Smooth's (a larger one only took memory)."""
    if box is None:
        return 1
    if not box <= 32767:
        raise IgorError("/B=box is a number of points from 1 to 32767")
    box = int(box)
    if box <= 1:
        return 1
    return box + 1 - box % 2


class _LevelSearch:
    """The search of FindLevel and FindLevels: values derived from the
    wave's by a sliding average (/B, the first and last (box-1)/2 points
    have none), the search range (/R, either direction) and the level
    crossings in it."""

    def __init__(self, runtime, cursor, flags, item) -> None:
        wave = runtime.read(item)
        self.dims = dims_of(wave)
        y = np.asarray(wave.values, dtype=np.float64).ravel()
        self.xs = _x_axis(self.dims, _whole_wave_dim(self.dims), None, False)
        box = _odd_box(flags.number("B", 1))
        if box > 1:
            half = box // 2
            derived = np.full(y.shape, np.nan)
            if y.size > 2 * half:
                derived[half:-half] = _boxcar(y, box, 1, "edge")[half:-half]
            y = derived
        self.values = y
        self.start, self.stop = 0, y.size - 1
        specs = flags.ranges("R")
        if specs and y.size:
            self.start, self.stop = _search_range(runtime, cursor, self.dims, y.size, specs[0])
        self.step = 1 if self.stop >= self.start else -1
        self.edge = flags.choice("EDGE", (0, 1, 2), 0)

    def crossings(self, level: float, start: int, stop: int, *, touch: bool) -> list[tuple[float, float, bool, int]]:
        """Crossings of level searching from point start to point stop, in
        search order: (point, X, rising, the point before it in search
        order). Rising and falling are as seen from the wave's start. A
        crossing between two finite values with NaNs between them is
        interpolated between those two (Igor 8 and later); with touch, a
        value equal to the level followed by one beyond it is a crossing."""
        order = _search_points(self.values, start, stop)
        if order.size < 2:
            return []
        left = np.minimum(order[:-1], order[1:])
        right = np.maximum(order[:-1], order[1:])
        a, b = self.values[left], self.values[right]
        rising = (a < level) & (level <= b)
        falling = (a > level) & (level >= b)
        if touch:
            rising |= (a == level) & (b > a)
            falling |= (a == level) & (b < a)
        keep = np.zeros(a.shape, dtype=bool)
        if self.edge != 2:
            keep |= rising
        if self.edge != 1:
            keep |= falling
        found = []
        for index in np.flatnonzero(keep):
            low, high, va, vb = int(left[index]), int(right[index]), a[index], b[index]
            fraction = 0.0 if vb == va else (level - va) / (vb - va)
            point = low + (high - low) * fraction
            x = self.xs[low] + (self.xs[high] - self.xs[low]) * fraction
            found.append((float(point), float(x), bool(rising[index]), int(order[index])))
        return found

    def beyond(self, point: float, x: float, distance: float) -> float:
        """The point |distance| X units beyond a crossing in the search
        direction."""
        if self.dims.ndims == 1 and self.xs.size >= 2:
            direction = self.step * (1.0 if self.xs[-1] >= self.xs[0] else -1.0)
            return float(self.dims.to_index(0, x + direction * abs(distance)))
        return point + self.step * abs(distance / (self.dims.scaling(0)[1] or 1.0))

    def confirm(self, level: float, crossing, distance: float, *, touch: bool):
        """/T=dx: search again from dx beyond a crossing back towards it;
        the (point, X) halfway between the two crossings, or the crossing's
        own when the second search finds none."""
        point, x, _rising, before = crossing
        target = self.beyond(point, x, distance)
        if not math.isfinite(target):
            return point, x
        start = int(math.floor(target + 0.5))
        start = min(start, self.stop) if self.step > 0 else max(start, self.stop)
        second = self.crossings(level, start, before, touch=touch)
        if not second:
            return point, x
        return (point + second[0][0]) / 2, (x + second[0][1]) / 2


class _RectangleOutside(Exception):
    """ImageStats /G beyond the image (or start after end)."""


def _roi_mask(runtime, cursor, flags, image_shape_yx) -> np.ndarray | None:
    """Pixels inside the ROI (Igor: ROI wave pixels equal to 0)."""
    node = flags.name_node("R")
    if node is not None:
        roi = runtime.read(cursor.wave(node))
        mask = np.asarray(roi.values)
        mask = mask[0] if mask.ndim == 3 else mask
        if mask.shape != image_shape_yx:
            raise IgorError("ImageStats: the ROI wave must have the image's rows and columns")
        return mask == 0
    rect = flags.numbers("G") or flags.numbers("RECT")
    if rect is not None:
        if len(rect) != 4:
            raise IgorError("ImageStats: /G={startP, endP, startQ, endQ}")
        p0, p1, q0, q1 = (int(v) for v in rect)
        rows_y, columns_x = image_shape_yx
        if flags.numbers("G") is not None and not (
            0 <= p0 <= p1 < columns_x and 0 <= q0 <= q1 < rows_y
        ):
            # Igor: a rectangle beyond the image is not used; V_flag = -1
            # (the statistics of the part inside were given instead).
            raise _RectangleOutside()
        mask = np.zeros(image_shape_yx, dtype=bool)
        mask[max(q0, 0) : q1 + 1, max(p0, 0) : p1 + 1] = True
        return mask
    return None


@operation("ImageStats", summary="ImageStats [/P=layer /C=chunk /R=roiWave /G={p0,p1,q0,q1} /BEAM /M=1] image", flags="RECT")
def op_imagestats(runtime, cursor, name) -> None:
    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    wave = runtime.read(item)
    data = wave._own()
    dims = Dims(data)
    if dims.ndims < 2:
        raise IgorError("ImageStats: needs a 2D, 3D or 4D wave")
    values = np.asarray(data.values)
    if values.ndim == 4:  # one chunk, the first without /C, as in Igor
        chunk = flags.whole("C", 0)
        if not 0 <= chunk < values.shape[0]:
            raise IgorError(f"ImageStats: '{item.name}' has no chunk {chunk}")
        values = values[chunk]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:
        values = values[np.newaxis]
    try:
        mask = _roi_mask(runtime, cursor, flags, values.shape[1:])
    except _RectangleOutside:
        dict.__setitem__(runtime.variables, "V_flag", -1.0)
        return
    if "BEAM" in flags:
        selected = values[:, mask] if mask is not None else values.reshape(values.shape[0], -1)
        selected = np.where(np.isfinite(selected), selected, np.nan)  # as _stats
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                averages = np.nanmean(selected, axis=1)
                maxima = np.nanmax(selected, axis=1)
                minima = np.nanmin(selected, axis=1)
        z = np.asarray(data.coords["z"].values, dtype=np.float64) if "z" in data.coords else np.arange(values.shape[0], dtype=np.float64)
        z_units = data.coords["z"].attrs.get("units", "") if "z" in data.coords else ""
        folder = runtime.current_folder()
        for wave_name, column in (("W_ISBeamAvg", averages), ("W_ISBeamMax", maxima), ("W_ISBeamMin", minima)):
            beam = xr.DataArray(
                column.astype(np.float64),
                dims=("x",),
                coords={"x": xr.DataArray(z, dims=("x",), attrs={"units": z_units})},
                attrs={"units": data.attrs.get("units", "")},
            )
            runtime.create_wave(folder, wave_name, beam, overwrite=True)
        layer = values[-1][mask] if mask is not None else values[-1].ravel()
        stats = _stats(layer)
    else:
        plane = flags.whole("P", -1)
        if plane < 0:
            plane = 0
        if plane >= values.shape[0]:
            raise IgorError(f"ImageStats: '{item.name}' has no layer {plane}")
        image = values[plane]
        selected = image[mask] if mask is not None else image.ravel()
        stats = _stats(selected)
        # Where V_min and V_max are: NaN and INF left out, as from them.
        usable = np.isfinite(image) if mask is None else (mask & np.isfinite(image))
        masked = np.where(usable, image, np.nan)
        if usable.any():
            min_q, min_p = np.unravel_index(int(np.nanargmin(masked)), masked.shape)
            max_q, max_p = np.unravel_index(int(np.nanargmax(masked)), masked.shape)
        else:
            min_q = min_p = max_q = max_p = -1
        stats.update(
            V_minRowLoc=float(min_p), V_minColLoc=float(min_q),
            V_maxRowLoc=float(max_p), V_maxColLoc=float(max_q),
            V_minLayerLoc=float(plane) if dims.ndims == 3 else math.nan,
            V_maxLayerLoc=float(plane) if dims.ndims == 3 else math.nan,
        )
    stats.pop("V_numNaNs", None)
    stats.pop("V_numINFs", None)
    stats["V_flag"] = 0.0
    for key, value in stats.items():
        dict.__setitem__(runtime.variables, key, float(value))


def _new_wave(runtime, name: str, values_igor: np.ndarray, template: xr.DataArray | None = None, dims_from=None):
    """Create an output wave (Igor order values) in the current folder."""
    values = np.asarray(values_igor)
    data = runtime.new_data(values.shape, values.dtype, values=_from_igor_array(values))
    if template is not None and dims_from is not None:
        template_dims = Dims(template)
        new_dims = Dims(data)
        for new_dim, old_dim in enumerate(dims_from):
            if old_dim is None or new_dim >= new_dims.ndims:
                continue
            coords = template_dims.coords(old_dim)
            if coords.size == new_dims.sizes[new_dim]:
                data = _set_coords(data, new_dims.name(new_dim), coords, template_dims.units(old_dim))
    return runtime.create_wave(runtime.current_folder(), name, data, overwrite=True)


@operation("ImageTransform", summary="ImageTransform [/P=layer /G=n /BEAM={row,col} /CHIX=chunk /D=wave /METH=m /NP=n /O] keyword image")
def op_imagetransform(runtime, cursor, name) -> None:
    flags = cursor.flags()
    keyword = cursor.word("a keyword (getPlane, getBeam, sumPlanes, …)")
    item = cursor.wave()
    cursor.end()
    wave = runtime.read(item)
    data = wave._own()
    dims = Dims(data)
    igor = _to_igor_array(np.asarray(data.values), dims)  # (rows, cols[, layers])
    if igor.ndim < 2:
        # (A Python IndexError before.)
        raise IgorError(
            f"ImageTransform {keyword}: '{item.name}' is 1D; ImageTransform takes images "
            "(2D, 3D or 4D waves)"
        )
    key = keyword.casefold()
    plane = flags.whole("P", 0)

    def layer_of(index: int) -> np.ndarray:
        if igor.ndim == 4:
            raise IgorError(f"ImageTransform {keyword}: needs a 2D or 3D wave (getChunk takes one chunk of a 4D wave)")
        if igor.ndim == 2:
            if index != 0:
                raise IgorError(f"ImageTransform: '{item.name}' has one layer")
            return igor
        if not 0 <= index < igor.shape[2]:
            raise IgorError(f"ImageTransform: '{item.name}' has no layer {index}")
        return igor[:, :, index]

    def flipped(turn) -> np.ndarray:
        """The whole wave, or with /P its one layer, turned round."""
        if "P" not in flags:
            return igor[turn]
        layer = layer_of(plane)
        new = igor.copy()
        new.reshape(*igor.shape[:2], -1)[:, :, plane] = layer[turn]
        return new

    def need_3d() -> None:
        if igor.ndim != 3:
            raise IgorError(f"ImageTransform {keyword}: needs a 3D wave")

    def point(number: float, dim: int) -> int:
        """A row, column or layer there is (-1 would be the last one)."""
        if not 0 <= int(number) < igor.shape[dim]:
            raise IgorError(f"ImageTransform: '{item.name}' has no {('row', 'column', 'layer')[dim]} {int(number)}")
        return int(number)

    def in_place(values, dim: int | None = None, order=None, places=()) -> None:
        """Into the wave itself; ``dim`` and ``order`` when layers or chunks
        changed places (_follow_layers), ``places`` when some were taken out
        or put in (_own_coords)."""
        new = _own_coords(data, _with_values(data, values), dim or 0, places)
        _store(runtime, item, new if dim is None else _follow_layers(data, new, dim, order))

    def chunk_index(count: int, *, insert: bool = False) -> int:
        index = flags.whole("CHIX", 0)
        if not 0 <= index < count + (1 if insert else 0):
            raise IgorError(f"ImageTransform {keyword}: /CHIX={index} is outside 0..{count - (0 if insert else 1)}")
        return index

    def chunk_data(value_dtype) -> np.ndarray:
        node = flags.name_node("D")
        if node is None:
            raise IgorError(f"ImageTransform {keyword}: give the 3D chunk with /D=wave")
        source = runtime.read(cursor.wave(node))
        chunk = _to_igor_array(np.asarray(source.values), dims_of(source))
        if chunk.ndim == 2:
            chunk = chunk[:, :, np.newaxis]
        if chunk.ndim != 3 or chunk.shape != igor.shape[:3]:
            raise IgorError(
                f"ImageTransform {keyword}: /D needs a wave of {igor.shape[0]} x {igor.shape[1]} x {igor.shape[2]} points"
            )
        if chunk.dtype != value_dtype:
            raise IgorError(f"ImageTransform {keyword}: /D must have the same number type as the image")
        return chunk

    if key == "getchunk":
        if igor.ndim != 4:
            raise IgorError(f"ImageTransform getChunk: '{item.name}' has no chunks (a 4D wave is needed)")
        _new_wave(runtime, "M_Chunk", igor[:, :, :, chunk_index(igor.shape[3])], data, (0, 1, 2))
    elif key == "setchunk":
        if igor.ndim != 4:
            raise IgorError(f"ImageTransform setChunk: '{item.name}' has no chunks (a 4D wave is needed)")
        index = chunk_index(igor.shape[3])
        updated = igor.copy()
        updated[:, :, :, index] = chunk_data(igor.dtype)
        in_place(updated, 3)
    elif key == "insertchunk":
        if igor.ndim == 2:
            raise IgorError("ImageTransform insertChunk: needs a 3D or 4D wave")
        stack = igor if igor.ndim == 4 else igor[:, :, :, np.newaxis]
        index = chunk_index(stack.shape[3], insert=True)
        chunk = chunk_data(stack.dtype)
        in_place(
            np.concatenate([stack[..., :index], chunk[..., np.newaxis], stack[..., index:]], axis=3), 3,
            places=_places_with_new(stack.shape[3], index, 1),
        )
    elif key == "getplane":
        _new_wave(runtime, "M_ImagePlane", layer_of(plane), data, (0, 1))
    elif key == "getbeam":
        need_3d()
        beam = flags.numbers("BEAM")
        if not beam or len(beam) != 2:
            raise IgorError("ImageTransform getBeam: use /BEAM={row, column}")
        row, column = point(beam[0], 0), point(beam[1], 1)
        _new_wave(runtime, "W_Beam", igor[row, column, :], data, (2,))
    elif key == "getrow":
        row = point(flags.whole("G", 0), 0)
        _new_wave(runtime, "W_ExtractedRow", layer_of(plane)[row, :], data, (1,))
    elif key == "getcol":
        column = point(flags.whole("G", 0), 1)
        _new_wave(runtime, "W_ExtractedCol", layer_of(plane)[:, column], data, (0,))
    elif key == "sumplanes":
        need_3d()
        out_type = np.float64 if igor.dtype == np.float64 else np.float32
        _new_wave(runtime, "M_SumPlanes", np.sum(igor, axis=2, dtype=np.float64).astype(out_type), data, (0, 1))
    elif key == "sumplane":
        dict.__setitem__(runtime.variables, "V_value", float(np.sum(layer_of(plane), dtype=np.float64)))
    elif key == "averageimage":
        need_3d()
        stack = igor.astype(np.float64)
        _new_wave(runtime, "M_AveImage", np.mean(stack, axis=2), data, (0, 1))
        _new_wave(runtime, "M_StdvImage", np.std(stack, axis=2, ddof=1) if stack.shape[2] > 1 else np.zeros(stack.shape[:2]), data, (0, 1))
    elif key in ("zprojection", "xprojection", "yprojection"):
        need_3d()
        method = flags.whole("METH", 1)
        reducer = {1: np.max, 2: np.mean, 3: np.min}.get(method)
        if reducer is None:
            raise IgorError("ImageTransform: /METH=1 (max), 2 (average) or 3 (min)")
        axis = {"xprojection": 0, "yprojection": 1, "zprojection": 2}[key]
        kept = tuple(d for d in range(3) if d != axis)
        out = reducer(igor.astype(np.float64), axis=axis)
        _new_wave(runtime, f"M_{key[0]}Projection", out, data, kept)
    elif key == "sumallrows":
        _new_wave(runtime, "W_sumRows", np.sum(layer_of(plane), axis=1, dtype=np.float64), data, (0,))
    elif key == "sumallcols":
        _new_wave(runtime, "W_sumCols", np.sum(layer_of(plane), axis=0, dtype=np.float64), data, (1,))
    elif key in ("fliprows", "flipcols"):
        new = flipped(np.s_[::-1] if key == "fliprows" else np.s_[:, ::-1])
        # Text, shapes and marks drawn on the image would stay behind.
        runtime.session.pixels_moved.add(item.item_id)
        try:
            in_place(new)
        finally:
            runtime.session.pixels_moved.discard(item.item_id)
    elif key == "flipplanes":
        need_3d()
        in_place(igor[:, :, ::-1], 2, list(range(igor.shape[2]))[::-1])
    elif key == "removezplane":
        need_3d()
        point(plane, 2)
        count = flags.whole("NP", 1)
        left = np.delete(np.arange(igor.shape[2]), np.arange(plane, min(plane + count, igor.shape[2])))
        kept = igor[:, :, left]
        if "O" in flags:
            in_place(kept, 2, left.tolist(), left)
        else:
            _new_wave(runtime, "M_ReducedWave", kept, data, (0, 1))
    elif key == "transposevol":
        need_3d()
        mode = flags.whole("G", 1)
        # Igor's table: w[p][r][q], w[r][p][q], w[r][q][p], w[q][r][p], w[q][p][r].
        orders = {1: (0, 2, 1), 2: (1, 2, 0), 3: (2, 1, 0), 4: (2, 0, 1), 5: (1, 0, 2)}
        if mode not in orders:
            raise IgorError("ImageTransform transposeVol: /G=1 to 5")
        _new_wave(runtime, "M_VolumeTranspose", np.transpose(igor, orders[mode]), data, orders[mode])
    else:
        raise IgorError(
            f"ImageTransform {keyword} is not available in athina (available: getPlane, getBeam, "
            "getRow, getCol, sumPlane, sumPlanes, averageImage, x/y/zProjection, sumAllRows, "
            "sumAllCols, flipRows, flipCols, flipPlanes, removeZplane, transposeVol, "
            "getChunk, setChunk, insertChunk)"
        )


def _fill_nans(image: np.ndarray, size: int) -> np.ndarray:
    """One pass of NaNZapMedian: each NaN with a number among the ``size`` x
    ``size`` pixels around it becomes the median of those numbers."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy import ndimage

    missing = np.isnan(image)
    rows, columns = np.nonzero(missing & ndimage.maximum_filter(~missing, size, mode="nearest"))
    before = size // 2
    windows = sliding_window_view(np.pad(image, (before, size - 1 - before), mode="edge"), (size, size))
    filled = image.copy()
    step = max(1, (1 << 22) // size**2)  # a few million values at a time
    for start in range(0, rows.size, step):
        part = rows[start : start + step], columns[start : start + step]
        filled[part] = np.nanmedian(windows[part].reshape(-1, size**2), axis=1)
    return filled


@operation("MatrixFilter", "ImageFilter", summary="MatrixFilter [/N=n /P=passes] avg|gauss|median|min|max|sharpen|point|FindEdges image")
def op_matrixfilter(runtime, cursor, name) -> None:
    from scipy import ndimage

    from pyathina.image_operations import igor_gauss_weights, local_average, median_filter

    flags = cursor.flags()
    method = cursor.word("a filter (avg, gauss, median, min, max, …)").casefold()
    item = cursor.wave()
    cursor.end()
    size = flags.whole("N", 3)
    passes = flags.whole("P", 1)
    if not 3 <= size <= 333:
        raise IgorError(f"{name}: expected /N between 3 and 333")
    if method == "gauss" and size % 2 == 0:
        # Igor takes it but moves the image by a pixel along y, and no result
        # depends on the pixels at q = 1 (Igor Pro 9.05).
        raise IgorError(f"{name}: gauss needs an odd /N in athina")
    wave = runtime.read(item)
    data = wave._own()
    values = np.asarray(data.values)
    images = values.astype(np.float64)
    if images.ndim == 1:
        raise IgorError(f"{name}: needs an image")
    images = images.reshape(math.prod(images.shape[:-2]), *images.shape[-2:])  # the layers of every chunk

    def one(image):
        if method == "avg":
            return local_average(image, size)
        if method == "gauss":
            # Igor's kernel, measured in Igor (image_operations.igor_gauss_filter).
            kernel = igor_gauss_weights(size)
            out = ndimage.correlate1d(image, kernel, axis=0, mode="nearest")
            return ndimage.correlate1d(out, kernel, axis=1, mode="nearest")
        if method == "median":
            try:
                return median_filter(image, size)
            except ValueError as error:  # its table would not fit in memory
                raise IgorError(f"{name}: {error}") from None
        if method in ("min", "max"):
            # NaN counts for nothing, as in max(): SciPy compares with it, and
            # what came out depended on the side it lay on.
            missing = np.isnan(image)
            if method == "min":
                found = ndimage.minimum_filter(np.where(missing, np.inf, image), size, mode="nearest")
            else:
                found = ndimage.maximum_filter(np.where(missing, -np.inf, image), size, mode="nearest")
            found[ndimage.minimum_filter(missing, size, mode="nearest")] = np.nan  # nothing but NaN
            return found
        if method in ("sharpen", "sharpenmore", "point"):
            centre = {"sharpen": 12.0, "sharpenmore": 9.0, "point": 8.0}[method]
            kernel = -np.ones((3, 3))
            kernel[1, 1] = centre
            if method == "sharpen":
                kernel /= 4.0
            return ndimage.convolve(image, kernel, mode="nearest")
        if method == "findedges":
            return np.hypot(ndimage.sobel(image, 0, mode="nearest"), ndimage.sobel(image, 1, mode="nearest"))
        if method == "nanzapmedian":
            return _fill_nans(image, size)
        raise IgorError(f"{name} {method} is not available in athina")

    result = images.copy()
    for index in range(images.shape[0]):
        image = images[index]
        if method == "nanzapmedian" and "P" not in flags:
            # Igor: "automatically cycles through matrix until all NaNs are
            # gone" (or none can be filled: an image of NaNs stays one).
            left = math.inf
            while np.count_nonzero(np.isnan(image)) < left:
                left = np.count_nonzero(np.isnan(image))
                image = one(image)
        else:
            for _ in range(max(passes, 1)):
                image = one(image)
        result[index] = image
    result = result.reshape(values.shape)
    # Means, medians, min and max lie between the image's own values; these
    # do not.
    beyond = method in ("sharpen", "sharpenmore", "point", "findedges")
    out_dtype = _result_dtype(values.dtype) if beyond else values.dtype
    _store(runtime, item, data.copy(deep=False, data=cast_to(result, out_dtype)))


@operation("FindLevel", summary="FindLevel [/B=box /EDGE=1|2 /P /Q /R=(x1,x2) /T=dx] wave, level")
def op_findlevel(runtime, cursor, name) -> None:
    flags = cursor.flags()
    item = cursor.wave()
    cursor.expect(",")
    level = cursor.number()
    cursor.end()
    search = _LevelSearch(runtime, cursor, flags, item)
    crossings = search.crossings(level, search.start, search.stop, touch=True)
    if not crossings:
        dict.__setitem__(runtime.variables, "V_flag", 1.0)
        dict.__setitem__(runtime.variables, "V_LevelX", math.nan)
        if "Q" not in flags:
            raise IgorError("FindLevel: level not found")
        return
    crossing = crossings[0]
    point, x = crossing[0], crossing[1]
    distance = flags.number("T", None)
    if distance:
        point, x = search.confirm(level, crossing, distance, touch=True)
    x_value = point if "P" in flags else x
    rising = crossing[2]
    dict.__setitem__(runtime.variables, "V_flag", 0.0)
    dict.__setitem__(runtime.variables, "V_LevelX", float(x_value))
    dict.__setitem__(runtime.variables, "V_rising", 1.0 if rising else 0.0)
    if "Q" not in flags:
        runtime.write(f"  V_Flag= 0; V_LevelX= {format_number(x_value)}; V_rising= {int(rising)};")


@operation("FindLevels", summary="FindLevels [/B=box /D=dest /EDGE=1|2 /M=minWidthX /N=max /P /Q /R=(x1,x2) /T=dx] wave, level", flags="DEST")
def op_findlevels(runtime, cursor, name) -> None:
    flags = cursor.flags()
    item = cursor.wave()
    cursor.expect(",")
    level = cursor.number()
    cursor.end()
    search = _LevelSearch(runtime, cursor, flags, item)
    limit = flags.number("N", None)
    limit = abs(search.stop - search.start) + 1 if limit is None or not math.isfinite(limit) else int(limit)
    min_width = abs(flags.number("M", 0.0) or 0.0)
    # /T searches no further than where the search for the next crossing starts.
    distance = min(abs(flags.number("T", 0.0) or 0.0), min_width)
    found = []
    last_x = None
    for crossing in search.crossings(level, search.start, search.stop, touch=False):
        if len(found) >= limit:
            break
        point, x = crossing[0], crossing[1]
        if last_x is not None and abs(x - last_x) < min_width:
            continue
        last_x = x
        if distance:
            point, x = search.confirm(level, crossing, distance, touch=False)
        found.append(point if "P" in flags else x)
    dest_node = flags.name_node("DEST") or flags.name_node("D")
    folder, dest_name = cursor.target(dest_node) if dest_node is not None else (runtime.current_folder(), "W_FindLevels")
    runtime.create_wave(folder, dest_name, runtime.new_data((len(found),), np.float64, values=np.array(found, dtype=np.float64)))
    flag = 2.0 if not found else (0.0 if len(found) >= limit else 1.0)
    dict.__setitem__(runtime.variables, "V_flag", flag)
    dict.__setitem__(runtime.variables, "V_LevelsFound", float(len(found)))
    if "Q" not in flags:
        if not found:
            raise IgorError("FindLevels: no level crossings found")
        runtime.write(f"  V_Flag= {int(flag)}; V_LevelsFound= {len(found)};")


def _second_derivative_zero(s2: np.ndarray, centre: float, direction: int) -> float:
    """Where the second derivative s2 (at whole points; NaN where there is
    none) crosses from negative to zero or above, walking from centre in
    direction, linearly interpolated; NaN if it doesn't."""
    low = math.floor(centre)
    walk = []
    if centre != low and low + 1 < s2.size:
        walk.append((centre, s2[low] + (s2[low + 1] - s2[low]) * (centre - low)))
    index = low if (direction < 0 or centre == low) else low + 1
    while 0 <= index < s2.size:
        walk.append((float(index), s2[index]))
        index += direction
    previous = None
    for position, value in walk:
        if math.isnan(value):
            if position == centre and previous is None:
                continue
            return math.nan
        if value < 0:
            previous = (position, value)
        elif previous is not None:
            before, negative = previous
            return before + (position - before) * negative / (negative - value)
    return math.nan


def _find_peak(s: np.ndarray, start: int, stop: int, level, single: bool, x: np.ndarray):
    """FindPeak's search from point start to point stop (either way round)
    for the first maximum of s: (centre, leading edge, trailing edge) in
    points, an edge NaN when it isn't found, or None. The centre is where
    the derivative crosses zero, the edges where the second derivative
    does, both linearly interpolated; the leading edge is the one nearer
    start. With a level the peak needs two successive values above it (one
    when single). NaN and INF values are skipped. On an ``x`` with uneven
    steps (Igor's waves have none) the derivatives are taken over x: from
    point to point a change of the step looked like one of the slope."""
    order = _search_points(s, start, stop)
    if order.size < 3:
        return None
    v = s[order]
    steps = np.arange(order.size, dtype=np.float64)
    at = np.abs(x[order] - x[order[0]]) if steps_differ(x) else steps
    if not np.all(np.diff(at) > 0):  # one x twice: no slope between them
        at = steps
    middle = 0.5 * (at[:-1] + at[1:])
    d = np.diff(v) / np.diff(at)
    moving = np.flatnonzero(d)
    turns = (d[moving[:-1]] > 0) & (d[moving[1:]] < 0)
    s2 = np.full(v.size, np.nan)
    # (By points as it was: the two ways round a straight slope differently.)
    s2[1:-1] = v[:-2] - 2 * v[1:-1] + v[2:] if at is steps else np.diff(d) / np.diff(middle)

    def to_point(u: float) -> float:
        return float(np.interp(u, steps, order)) if math.isfinite(u) else math.nan

    for rise, fall in zip(moving[:-1][turns], moving[1:][turns]):
        top = rise + 1
        if level is not None:
            if not v[top] > level:
                continue
            if not single and not (v[rise] > level or (top + 1 < v.size and v[top + 1] > level)):
                continue
        centre = middle[rise] + (middle[fall] - middle[rise]) * d[rise] / (d[rise] - d[fall])
        if at is not steps:
            centre = float(np.interp(centre, at, steps))
        leading = _second_derivative_zero(s2, centre, -1)
        trailing = _second_derivative_zero(s2, centre, 1)
        return to_point(centre), to_point(leading), to_point(trailing)
    return None


@operation("FindPeak", summary="FindPeak [/B=box /I /M=minLevel /N /P /Q /R=(x1,x2)] wave")
def op_findpeak(runtime, cursor, name) -> None:
    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    wave = runtime.read(item)
    dims = dims_of(wave)
    y = np.asarray(wave.values, dtype=np.float64).ravel()
    xs = _x_axis(dims, _whole_wave_dim(dims), None, False)
    start, stop = 0, y.size - 1
    specs = flags.ranges("R")
    if specs and y.size:
        start, stop = _search_range(runtime, cursor, dims, y.size, specs[0])
    box = _odd_box(flags.number("B", 1))
    smooth = _boxcar(y, box, 1, "edge") if box > 1 else y
    sign = -1.0 if "N" in flags else 1.0
    minimum = flags.number("M", None)
    peak = _find_peak(sign * smooth, start, stop, None if minimum is None else sign * minimum, "I" in flags, xs)
    names = ("V_PeakLoc", "V_PeakVal", "V_PeakWidth", "V_LeadingEdgeLoc", "V_TrailingEdgeLoc")
    if peak is None:
        for key in names:
            dict.__setitem__(runtime.variables, key, math.nan)
        if "Q" not in flags:
            raise IgorError("FindPeak: peak not found")
        # Igor sets V_flag only with /Q.
        dict.__setitem__(runtime.variables, "V_flag", 1.0)
        return
    centre, leading, trailing = peak

    def place(point: float) -> float:
        if math.isnan(point):
            return math.nan
        return float(point) if "P" in flags else float(np.interp(point, np.arange(xs.size), xs))

    # The peak value: the greater (with /N the lesser) of the two
    # unsmoothed values on either side of the centre.
    low = int(math.floor(centre))
    pair = y[low : low + 2]
    pair = pair[np.isfinite(pair)]
    value = (float(pair.min()) if sign < 0 else float(pair.max())) if pair.size else math.nan
    results = {
        "V_PeakLoc": place(centre),
        "V_PeakVal": value,
        "V_LeadingEdgeLoc": place(leading),
        "V_TrailingEdgeLoc": place(trailing),
    }
    results["V_PeakWidth"] = abs(results["V_TrailingEdgeLoc"] - results["V_LeadingEdgeLoc"])
    for key, number in results.items():
        dict.__setitem__(runtime.variables, key, number)
    if "Q" in flags:
        dict.__setitem__(runtime.variables, "V_flag", 0.0)
    else:
        runtime.write(
            f"  V_PeakLoc= {format_number(results['V_PeakLoc'])}; V_PeakVal= {format_number(results['V_PeakVal'])}; "
            f"V_PeakWidth= {format_number(results['V_PeakWidth'])};"
        )


# Of a histogram whose X are the centres of its bins: where the first begins.
_FIRST_EDGE = "histogram_first_edge"


def _bins_of(dims: Dims) -> tuple[float, float, bool]:
    """The start of the first bin of a histogram, the width of each, and
    whether its X are their centres (/C, /P). A wave does not show that, and
    /A took centres for edges: the counts moved by half a bin."""
    first, width = dims.scaling(0)
    edge = dims.da.coords[dims.name(0)].attrs.get(_FIRST_EDGE) if dims.name(0) in dims.da.coords else None
    # (Not after SetScale, which leaves the note where it is.)
    centred = edge is not None and abs(first - edge - width / 2) <= 1e-3 * abs(width)
    return (float(edge) if centred else first), width, centred


@operation("Histogram", summary="Histogram [/B={start,width,n} or /B=1…5 /C /CUM /P /A /DP /DEST=d /R=..] src [, dest]")
def op_histogram(runtime, cursor, name) -> None:
    flags = cursor.flags()
    source = cursor.wave()
    dest_folder = dest_name = None
    if cursor.accept(","):
        dest_folder, dest_name = cursor.target()
    cursor.end()
    values = np.asarray(runtime.read(source).values, dtype=np.float64).ravel()
    specs = flags.ranges("R")
    if specs:
        start, end = _flat_range(runtime, cursor, dims_of(runtime.read(source)), values.size, specs[0])
        values = values[start : end + 1]
    values = values[np.isfinite(values)]
    raw = flags.raw("B")
    # The wave named after the source gives /B=1 and /B=2 their bins; the one
    # written, /DEST or that one, has the counts /A adds to.
    named = runtime.find_wave(dest_name, dest_folder, alias=False) if dest_name else None
    dest_node = flags.name_node("DEST")
    if dest_node is not None:
        dest_folder, dest_name = cursor.target(dest_node)
    elif dest_name is None:
        dest_folder, dest_name = runtime.current_folder(), "W_Histogram"
    written = runtime.find_wave(dest_name, dest_folder, alias=False)
    existing = named if named is not None else written
    centred = "C" in flags or "P" in flags
    mode = None
    if raw is not None and raw[0] == "list":
        numbers = flags.numbers("B")
        if len(numbers) != 3 or not (numbers[2] >= 1 and math.isfinite(numbers[2])):
            raise IgorError("Histogram: /B={start, width, number of bins} (one bin or more)")
        start_bin, width, count = numbers
        count = int(count)
    else:
        # Igor: without /B, /A bins as the destination is scaled (/B=2) and
        # anything else as /B=1; with no destination athina uses /B=3.
        if raw is not None:
            mode = flags.choice("B", (1, 2, 3, 4, 5), 2)
        elif "A" in flags:
            mode = 2
        else:
            mode = 1 if named is not None else 3
        if mode in (1, 2):
            if existing is None:
                raise IgorError("Histogram: /B=1 and /B=2 use an existing destination wave's bins")
            dest_dims = dims_of(runtime.read(existing))
            count = dest_dims.sizes[0]
            if mode == 1:
                low, high = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
                width = ((high - low) / count if count else 1.0) or 1.0
                start_bin = low
            else:
                start_bin, width, _ = _bins_of(dest_dims)
        else:
            count_points = max(values.size, 1)
            low, high = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
            width = 0.0
            if mode == 4 and values.size > 1:
                width = 3.49 * float(np.std(values)) * count_points ** (-1 / 3)
            elif mode == 5 and values.size:
                q75, q25 = np.percentile(values, [75, 25])
                width = 2 * float(q75 - q25) * count_points ** (-1 / 3)
            if width > 0:
                bins = math.ceil((high - low) / width)
                check_wave_size(bins + 1)
                count = max(int(bins), 1)
            else:
                # Sturges (/B=3), also when the data give no width (no
                # spread, or no interquartile range: the width was 1).
                count = int(1 + math.log2(count_points))
                width = (high - low) / count if count else 1.0
            start_bin = low
            width = width or 1.0
    if not (width > 0 and count > 0):
        raise IgorError("Histogram: the bins need a positive width and number")
    check_wave_size(count + 1)
    edges = start_bin + width * np.arange(count + 1)
    if mode in (None, 2):
        counts, _ = np.histogram(values, bins=edges)
        # Bins set by hand or by the destination are open at the top, the
        # last one too.
        counts[-1] -= np.count_nonzero(values == edges[-1])
    else:
        # Bins set from the data cover all of it, the maximum included.
        if values.size:
            edges[-1] = max(edges[-1], float(values.max()))
        counts, _ = np.histogram(values, bins=edges)
    counts = counts.astype(np.float64)
    if "CUM" in flags:
        counts = np.cumsum(counts)
    if "P" in flags:
        total = max(values.size, 1)
        counts = counts / total / width if "CUM" not in flags else counts / total
    if "A" in flags and written is not None:
        wave = runtime.read(written)
        previous = np.asarray(wave.values, dtype=np.float64).ravel()
        old_start, old_width, old_centred = _bins_of(dims_of(wave))
        # No edge a thousandth of a bin away: less is the rounding of X.
        shifts = old_start - start_bin, old_start + old_width * count - start_bin - width * count
        same_bins = previous.size == count and max(map(abs, shifts)) <= 1e-3 * width
        if previous.any():
            if not same_bins:
                raise IgorError(
                    f"Histogram: '{written.name}' has other bins ({previous.size} from {old_start:g}, each {old_width:g} "
                    "wide): /A without /B adds to those"
                )
            if "P" in flags:
                raise IgorError("Histogram: /A adds counts, /P makes them a density: use one of the two")
            counts = counts + previous
        centred = centred or same_bins and old_centred  # its X stay as they are
    offset = start_bin + (width / 2 if centred else 0.0)
    data = runtime.new_data((count,), np.float64 if "DP" in flags else np.float32, values=counts)
    data = _set_coords(data, "x", offset + width * np.arange(count), delta=width)
    if centred:
        data.coords["x"].attrs[_FIRST_EDGE] = float(start_bin)
    runtime.create_wave(dest_folder, dest_name, data, overwrite=True)


@operation("Extract", summary="Extract [/INDX /O] src, dest, condition (with p, x, …)")
def op_extract(runtime, cursor, name) -> None:
    flags = cursor.flags()
    source = cursor.wave()
    cursor.expect(",")
    folder, dest_name = cursor.target()
    cursor.expect(",")
    condition = cursor.expression()
    cursor.end()
    existing = runtime.find_wave(dest_name, folder, alias=False)
    if existing is not None and existing.item_id == source.item_id and "O" not in flags:
        raise IgorError("Extract: use /O to overwrite the source wave")
    wave = runtime.read(source)
    dest = runtime.destination(source, wave, [], cursor.ctx)
    from pyathina.igor_runtime import Ctx

    rhs = Ctx(source.parent_id, dest)
    mask = np.broadcast_to(np.asarray(runtime.numeric(runtime.eval(condition, rhs), rhs)) != 0, np.shape(wave.values))
    values = np.asarray(wave.values)
    selected = np.flatnonzero(mask).astype(np.float64) if "INDX" in flags else values[mask]
    dtype = np.float64 if "INDX" in flags else values.dtype
    runtime.create_wave(folder, dest_name, runtime.new_data((selected.size,), dtype, values=selected))


@operation("MakeIndex", summary="MakeIndex [/R] key or {key1, key2}, indexWave")
def op_makeindex(runtime, cursor, name) -> None:
    flags = cursor.flags()
    if cursor.tok.is_op("{"):
        keys = [cursor.wave(node) for node in cursor.parser.list_literal().items]
    else:
        keys = [cursor.wave()]
    cursor.expect(",")
    folder, index_name = cursor.target()
    cursor.end()
    order = _sorted_order(runtime, "MakeIndex", keys, "R" in flags)
    # Single precision holds the point numbers of up to 2^24 points, a double
    # index wave more: rounded ones repeated some points and left out others.
    dtype = np.dtype(np.float32 if order.size <= 2**24 else np.float64)
    existing = runtime.find_wave(index_name, folder, alias=False)
    if existing is not None:
        kept = np.asarray(runtime.read(existing).values).dtype
        if kept.kind == "f" and order.size <= 2 ** (np.finfo(kept).nmant + 1):
            dtype = kept
    runtime.create_wave(folder, index_name, runtime.new_data((order.size,), dtype, values=order.astype(np.float64)))


@operation("IndexSort", summary="IndexSort indexWave, wave, …")
@_all_or_none
def op_indexsort(runtime, cursor, name) -> None:
    index_item = cursor.wave()
    cursor.expect(",")
    items = cursor.waves()
    cursor.end()
    raw = np.asarray(runtime.read(index_item).values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(raw)):
        # Cast to integers, NaN became point 0 on Apple silicon (and a
        # number beyond any wave elsewhere): repeated values, no error.
        raise IgorError(f"IndexSort: the index wave '{index_item.name}' has NaN or INF values")
    order = np.asarray(round_away(raw), dtype=np.int64)
    for item in items:
        wave = runtime.read(item)
        igor = _to_igor_array(np.asarray(wave.values), dims_of(wave))
        if igor.shape[0] != order.size or np.any((order < 0) | (order >= igor.shape[0])):
            raise IgorError(f"IndexSort: the index does not fit '{item.name}'")
        _store(
            runtime, item, _with_values(wave._own(), igor[order]),
            pixels_moved=not np.array_equal(order, np.arange(order.size)),
        )


@operation("MatrixTranspose", summary="MatrixTranspose [/DEST=d] matrix")
def op_matrixtranspose(runtime, cursor, name) -> None:
    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    wave = runtime.read(item)
    dims = dims_of(wave)
    if dims.ndims != 2:
        raise IgorError("MatrixTranspose: needs a 2D wave")
    igor = _to_igor_array(np.asarray(wave.values), dims)
    data = runtime.new_data(igor.T.shape, igor.dtype, values=_from_igor_array(igor.T))
    for new_dim, old_dim in ((0, 1), (1, 0)):
        data = _set_coords(
            data, Dims(data).name(new_dim), dims.coords(old_dim), dims.units(old_dim), dims.scaling(old_dim)[1]
        )
    data = _with_layer_value(data, wave._own())
    data.attrs = energy_per_pixel_to_new_pixels(dict(wave._own().attrs), axes=("y", "x"))
    dest_node = flags.name_node("DEST")
    if dest_node is not None:
        folder, dest_name = cursor.target(dest_node)
        runtime.create_wave(folder, dest_name, data, overwrite=True)
    else:
        # A square image keeps its axes' sizes: nothing else can tell.
        runtime.session.pixels_moved.add(item.item_id)
        try:
            _store(runtime, item, data)
        finally:
            runtime.session.pixels_moved.discard(item.item_id)


def _fourier_destination(runtime, cursor, flags, item, default: str | None):
    """(folder, name) of an FFT or IFFT result: /DEST, else ``default`` in
    the current data folder, else None to overwrite the source wave."""
    dest_node = flags.name_node("DEST")
    if dest_node is not None:
        folder, dest_name = cursor.target(dest_node)
        existing = runtime.find_wave(dest_name, folder, alias=False)
        if existing is not None and existing.item_id == item.item_id:
            raise IgorError(f"{cursor.name}: the destination cannot be the source wave")
        return folder, dest_name
    if default is None:
        return None
    return runtime.current_folder(), default


def _fourier_store(runtime, item, destination, data) -> None:
    if destination is None:
        _store(runtime, item, data)
    else:
        runtime.create_wave(destination[0], destination[1], data, overwrite=True)


def _fourier_rows_cols(flags, name: str, dims) -> int | None:
    """The one axis /COLS (rows: along each column) or /ROWS (along each
    row) transforms, or None for every dimension."""
    chosen = [flag for flag in ("ROWS", "COLS") if flag in flags]
    if not chosen:
        return None
    if len(chosen) > 1:
        raise IgorError(f"{name}: /ROWS or /COLS, not both")
    if dims.ndims != 2:
        raise IgorError(f"{name}: /ROWS and /COLS are for 2D waves")
    return 1 if chosen[0] == "ROWS" else 0


def _note_uneven_steps(runtime, name: str, item, dims: Dims, along: int | None) -> None:
    """A transform takes every step of a dimension as its first. Igor's waves
    have no others; an energy or delay axis of athina can have, and then the
    frequencies of the result are not those of the data."""
    for dim in range(dims.ndims) if along is None else (along,):
        if not dims.uniform(dim):
            steps = np.abs(np.diff(dims.coords(dim)))
            runtime.write(
                f"  note: the {'xyzt'[dim]} steps of '{item.name}' are uneven ({format_number(steps.min())} to "
                f"{format_number(steps.max())}); {name} takes them all as the first, {format_number(steps[0])}"
            )


@operation(
    "FFT",
    summary="FFT [/OUT=1…7 /MAG /MAGS /REAL /DEST=d /PAD={n,…} /RP=[a,b] /RX=(x1,x2) "
    "/WINF=window /ROWS /COLS /Z] wave",
    flags="FREE HCC HCS",
)
def op_fft(runtime, cursor, name) -> None:
    """Igor's FFT (see igor_fourier for the definition): a complex result by
    default (/OUT=1), the real part, magnitude, its square, the phase or the
    scaled magnitude (squared) with /OUT=2…7. Without flags (or with /Z
    only) the result replaces the wave, as in Igor; with others it goes to
    W_FFT (1D) or M_FFT unless /DEST. Each transformed dimension gets the
    step 1/(N·dx), from 0 or centred on 0 where rotated, and conjugate
    units (s ↔ Hz, m ↔ m^-1)."""
    from pyathina import igor_fourier as fourier

    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    if "HCC" in flags or "HCS" in flags:
        raise IgorError("FFT: the hypercomplex transforms (/HCC, /HCS) are not available in athina")
    if "FREE" in flags:
        raise IgorError("FFT: /FREE is for user functions; give the result a name with /DEST")
    convenience = [mode for flag, mode in (("REAL", 2), ("MAG", 3), ("MAGS", 4)) if flag in flags]
    if len(convenience) > 1:
        raise IgorError("FFT: /REAL, /MAG and /MAGS go one at a time")
    out = flags.number("OUT")
    if out is None:
        out = convenience[0] if convenience else 1
    if out not in (1, 2, 3, 4, 5, 6, 7):
        raise IgorError("FFT: /OUT is 1 (complex) to 7")
    out = int(out)
    wave = runtime.read(item)
    dims = dims_of(wave)
    along = _fourier_rows_cols(flags, "FFT", dims)
    if along is not None and flags.name_node("DEST") is None:
        raise IgorError("FFT: /ROWS and /COLS need /DEST")
    _note_uneven_steps(runtime, "FFT", item, dims, along)
    values = _to_igor_array(np.asarray(wave.values), dims)
    double = values.dtype in (np.float64, np.complex128)
    starts = [dims.scaling(dim)[0] for dim in range(dims.ndims)]
    deltas = [dims.scaling(dim)[1] or 1.0 for dim in range(dims.ndims)]
    segment = flags.ranges("RP") or flags.ranges("RX")
    if segment:
        if dims.ndims != 1:
            raise IgorError("FFT: /RP and /RX are for 1D waves")
        first, last = _flat_range(runtime, cursor, dims, values.size, segment[0])
        values = values[first:last + 1]
        starts[0] = float(dims.to_scale(0, first))
        if values.size < 4 or values.size % 2:
            raise IgorError("FFT: the range needs an even number of points, four or more")
    if not np.all(np.isfinite(values)):
        raise IgorError("FFT: the wave holds NaN or INF values")
    kind = flags.string("WINF")
    if kind:
        if dims.ndims != 1:
            raise IgorError("FFT: /WINF is for 1D waves")
        try:
            values = values * fourier.window(kind, values.shape[0])
        except ValueError:
            raise IgorError(
                f"FFT: no window named {kind} (" + ", ".join(fourier.window_names()) + ")"
            ) from None
    pad = flags.numbers("PAD")
    if pad:
        if len(pad) > values.ndim:
            raise IgorError(f"FFT: /PAD gives {len(pad)} sizes for a wave of {values.ndim} dimensions")
        widths = []
        for dim, size in enumerate(values.shape):
            target = int(pad[dim]) if dim < len(pad) else size
            if target < size:
                raise IgorError("FFT: /PAD sizes cannot be smaller than the wave's")
            widths.append((0, target - size))
        values = np.pad(values, widths)
    axes = tuple(range(values.ndim)) if along is None else (along,)
    is_complex = np.iscomplexobj(values)
    if not is_complex and values.shape[axes[0]] % 2:
        what = "columns" if along == 1 else "rows"
        raise IgorError(f"FFT: the number of {what} of a real wave must be even")
    if values.shape[axes[0]] < 2 or values.size < 4:
        raise IgorError("FFT: the wave needs four points or more")
    sizes = values.shape
    spectrum, rotated = fourier.fft(values, axes, rotate="Z" not in flags)
    with np.errstate(all="ignore"):
        if out == 1:
            result = spectrum
        elif out == 2:
            result = spectrum.real
        elif out == 3:
            result = np.abs(spectrum)
        elif out == 4:
            result = np.abs(spectrum) ** 2
        elif out == 5:
            result = np.angle(spectrum)
        else:
            power = fourier.scaled_power(spectrum, None if is_complex else axes[0])
            result = np.sqrt(power) if out == 6 else power
    if out == 1:
        dtype = np.complex128 if double else np.complex64
    else:
        dtype = np.float64 if double else np.float32
    data = runtime.new_data(result.shape, dtype, values=_from_igor_array(result))
    new_dims = Dims(data)
    for dim in range(new_dims.ndims):
        count = result.shape[dim]
        if dim in axes:
            step = 1.0 / (sizes[dim] * deltas[dim])
            start = -step * (count // 2) if dim in rotated else 0.0
            data = _set_coords(
                data, new_dims.name(dim), start + step * np.arange(count),
                units=fourier.conjugate_units(dims.units(dim)), delta=step,
            )
        else:  # not transformed: as they were
            data = _set_coords(
                data, new_dims.name(dim), dims.coords(dim), units=dims.units(dim), delta=deltas[dim],
            )
    data = _with_layer_value(data, wave._own())
    data.attrs = dict(wave._own().attrs)
    only_z = set(flags.values) <= {"Z"}
    default = None if only_z else ("W_FFT" if values.ndim == 1 else "M_FFT")
    _fourier_store(runtime, item, _fourier_destination(runtime, cursor, flags, item, default), data)


@operation("IFFT", summary="IFFT [/C /R /Z /DEST=d /ROWS /COLS] wave", flags="FREE")
def op_ifft(runtime, cursor, name) -> None:
    """Igor's IFFT (igor_fourier), as Igor 9.05 gives it: a real result of
    2·(N−1) points by default, reading the wave as the non-negative
    frequencies of real values; a complex result of N points for a 1D wave
    of 2^n points (unless /R) or with /C. The dimensions an FFT centres are
    rotated back by N/2 first, whatever the scaling (unless /Z). Each
    transformed dimension gets the step 1/(points·dx) from 0 and the
    conjugate units (Hz → s, 1/m → m). The result replaces the wave unless
    /DEST (/ROWS: M_RowFFT, /COLS: M_ColFFT)."""
    from pyathina import igor_fourier as fourier

    flags = cursor.flags()
    item = cursor.wave()
    cursor.end()
    if "FREE" in flags:
        raise IgorError("IFFT: /FREE is for user functions; give the result a name with /DEST")
    if "C" in flags and "R" in flags:
        raise IgorError("IFFT: /C or /R, not both")
    wave = runtime.read(item)
    dims = dims_of(wave)
    along = _fourier_rows_cols(flags, "IFFT", dims)
    values = _to_igor_array(np.asarray(wave.values), dims)
    if not np.iscomplexobj(values):
        raise IgorError("IFFT: the wave must be complex (an FFT's result)")
    if not np.all(np.isfinite(values)):
        raise IgorError("IFFT: the wave holds NaN or INF values")
    axes = tuple(range(values.ndim)) if along is None else (along,)
    if along is None:
        count = values.shape[0]
        power_of_two = dims.ndims == 1 and count > 0 and count & (count - 1) == 0
        complex_result = "C" in flags or (power_of_two and "R" not in flags)
    else:
        complex_result = "C" in flags
    deltas = [dims.scaling(dim)[1] or 1.0 for dim in range(dims.ndims)]
    # Igor rotates back whatever the first point's x (its IFFT page says
    # only when it is not 0; Igor 9.05 does it for x = 0 too).
    unrotate = () if "Z" in flags else (axes if complex_result else axes[1:])
    if not complex_result and values.shape[axes[0]] < 2:
        raise IgorError("IFFT: a real result needs two points or more")
    result = fourier.ifft(values, axes, real_result=not complex_result, unrotate=unrotate)
    double = values.dtype == np.complex128
    if complex_result:
        dtype = np.complex128 if double else np.complex64
    else:
        dtype = np.float64 if double else np.float32
    data = runtime.new_data(result.shape, dtype, values=_from_igor_array(result))
    new_dims = Dims(data)
    for dim in range(new_dims.ndims):
        count = result.shape[dim]
        if dim in axes:
            step = 1.0 / (count * deltas[dim])
            data = _set_coords(
                data, new_dims.name(dim), step * np.arange(count),
                units=fourier.conjugate_units(dims.units(dim)), delta=step,
            )
        else:  # not transformed: as they were
            data = _set_coords(
                data, new_dims.name(dim), dims.coords(dim), units=dims.units(dim), delta=deltas[dim],
            )
    data = _with_layer_value(data, wave._own())
    data.attrs = dict(wave._own().attrs)
    default = {None: None, 1: "M_RowFFT", 0: "M_ColFFT"}[along]
    _fourier_store(runtime, item, _fourier_destination(runtime, cursor, flags, item, default), data)


@operation("SplitString", summary="SplitString /E=regex str, s1, s2, …")
def op_splitstring(runtime, cursor, name) -> None:
    flags = cursor.flags()
    pattern = flags.string("E")
    if pattern is None:
        raise IgorError("SplitString: give the regular expression with /E=")
    text = cursor.string()
    targets = []
    while cursor.accept(","):
        targets.append(cursor.target()[1])
    cursor.end()
    try:
        match = re.search(igor_regex(pattern), text)
    except re.error as error:
        raise IgorError(f"SplitString: {error}") from error
    groups = match.groups() if match else ()
    for index, target in enumerate(targets):
        runtime.set_variable(target, (groups[index] or "") if index < len(groups) else "")
    dict.__setitem__(runtime.variables, "V_flag", float(sum(1 for g in groups if g is not None)))
    runtime.set_variable("S_value", match.group(0) if match else "")


@operation("Beep", "Sleep", "DoAlert", summary="Beep, Sleep, DoAlert (DoAlert prints its message)", any_flags=True)
def op_quiet(runtime, cursor, name) -> None:
    if name.casefold() == "doalert":
        cursor.flags()
        cursor.number()
        cursor.expect(",")
        runtime.write("  " + cursor.string())
        dict.__setitem__(runtime.variables, "V_flag", 1.0)
        return
    # Beep makes no sound and Sleep does not wait in the console.
    return


@operation("SetRandomSeed", summary="SetRandomSeed [/BETR] seed (the same seed repeats enoise, gnoise, …)")
def op_setrandomseed(runtime, cursor, name) -> None:
    cursor.flags()  # /BETR: athina's generator is seeded well anyway
    seed = cursor.number()
    cursor.end()
    if not math.isfinite(seed):
        raise IgorError("SetRandomSeed: the seed is a number, usually from 0 to 1")
    from pyathina import igor_functions

    igor_functions.reseed(seed)


# Common Igor operations athina does not provide: a clear message instead
# of a syntax error.
UNSUPPORTED = (
    "Resample Interpolate3D Loess CurveFit FuncFit FuncFitMD Convolve Correlate "
    "FilterFIR FilterIIR Hanning WindowFunction ImageInterpolate ImageRotate ImageRegistration "
    "ImageThreshold ImageAnalyzeParticles ImageEdgeDetection ImageMorphology ImageGenerateROIMask "
    "ImageLineProfile ImageSave ImageLoad LoadWave Save SaveExperiment LoadData HDF5LoadData "
    "SetAxis Label Legend TextBox Tag ColorScale RemoveFromGraph DoWindow KillWindow "
    "MoveWindow NewLayout AppendToLayout Notebook NewPanel Button Slider PopupMenu SetVariable "
    "ValDisplay PulseStats StatsLinearRegression Optimize FindRoots MatrixMultiply MatrixInverse "
    "MatrixEigenV MatrixSVD MatrixLUD SplitWave WaveTransform SetDimLabel CopyDimLabels Cursor "
    "ShowInfo NewPath PathInfo Open Close FReadLine fprintf wfprintf sscanf Smooth2D"
).split()


def _unsupported(runtime, cursor, name) -> None:
    raise IgorError(f"Igor's {name} operation is not available in athina (type Commands for the list)")


for _name in UNSUPPORTED:
    OPERATIONS.setdefault(_name.casefold(), _unsupported)


# ----------------------------------------------------------------- MatrixOp


@operation(
    "MatrixOp",
    summary="MatrixOp [/O /KCLS /P=1|2 /S] dest = expression (x matrix product, . dot product, "
    "^t transpose; layer by layer)",
    flags="AT C FS NPRM NTHR NV",
)
def op_matrixop(runtime, cursor, name) -> None:
    from pyathina import igor_matrixop
    from pyathina.igor_runtime import Ctx, dims_of
    from pyathina.wave_console import Wave

    flags = cursor.flags()  # /C /NTHR /FS /NPRM /NV /AT change nothing in athina
    print_mode = flags.choice("P", (0, 1, 2), 0)
    node = cursor.name_node()
    folder, dest_name = cursor.target(node)
    cursor.expect("=", "'='")
    expression = igor_matrixop.parse(cursor)
    cursor.end()
    existing = runtime.find_wave(dest_name, folder, alias=False)
    if existing is not None and "O" not in flags:
        raise IgorError(f"MatrixOp: '{dest_name}' already exists (use /O)")
    value = igor_matrixop.evaluate(runtime, expression, Ctx(cursor.ctx.folder_id))
    array = igor_matrixop.result(value, keep_dims="KCLS" in flags)
    if print_mode:
        for line in igor_matrixop.printed(dest_name, array):
            runtime.write(line)
        if print_mode == 2:
            return  # printed only
    sizes = array.shape[::-1]
    data = array
    if isinstance(value, Wave) and dims_of(value).sizes == sizes:
        data = value._own().copy(deep=True)  # a copy of a wave or of its layers
    else:
        # The scaling of the destination (/S) or of a wave of the same size.
        templates = list(runtime._templates)
        if "S" in flags and existing is not None:
            templates.insert(0, runtime.read(existing))
        template = next((w for w in templates if dims_of(w).sizes == sizes), None)
        if template is not None:
            data = template._own().copy(deep=True, data=array.reshape(template._own().shape))
    runtime.create_wave(folder, dest_name, data, overwrite=True)


@operation("FastOp", "MultiThread", summary="FastOp dest = expr; MultiThread dest = expr (same as the assignment)")
def op_fastop(runtime, cursor, name) -> None:
    tokens = cursor.statement.tokens
    statement = parse_statement(tokens[:-1], cursor.statement.text, [])
    if not isinstance(statement, Assign):
        raise IgorError(f"{name}: expected an assignment")
    runtime.assign(statement, cursor.ctx)


# ----------------------------------------------------------- display


def _display(runtime, cursor, name) -> None:
    cursor.flags()
    items, partly = [], False
    while not cursor.at_end():
        if cursor.accept_word("vs"):
            x = cursor.wave()
            if partly or cursor.tok.is_op("["):
                raise IgorError(f"{name}: athina plots whole waves vs another, no parts of them")
            items = [_y_vs_x(runtime, y, x, name) for y in items]
            continue
        if cursor.accept_word("as"):
            cursor.string()
            continue
        items.append(cursor.wave())
        while cursor.tok.is_op("["):
            partly = True
            # Subrange display (w[][0]): athina shows the whole wave.
            cursor.parser.advance()
            cursor.parser.spans("]")
        if not cursor.accept(","):
            if cursor.at_end() or cursor.tok.is_word("vs", "as"):
                continue
            raise IgorError(f"{name}: unexpected {cursor.tok.text!r}")
    for item in items:
        try:
            runtime.session.display(item)
        except RuntimeError as error:
            raise IgorError(f"{name}: {error}") from error


def _y_vs_x(runtime, y, x, name: str):
    """The curve of ``y`` over the values of ``x``, a wave of its own (a graph
    of athina shows waves over their own axis): ``y_vs_x``, made again when it
    is there and of the same two waves."""
    if runtime.session.display_requested is None:
        raise IgorError(f"{name}: Display needs the athina window.")
    try:
        curve, note = curve_over(y, x)
    except ValueError as error:
        raise IgorError(f"{name}: {error}") from error
    folder, wanted, number = runtime.current_folder(), curve_name(y.name, x.name), 0
    called = wanted
    while (there := runtime.find_wave(called, folder, alias=False)) is not None and not was_made_of(there.metadata, y, x):
        number += 1
        called = f"{wanted}_{number}"
    made = runtime.create_wave(folder, called, curve)
    runtime.write(f"  made {made.name}{f': {note}' if note else ''}")
    return made


@operation("Interpolate2", summary="Interpolate2 [/T=1|2 /N=points /E=1|2 /I[=0|3] /X=xDest /Y=yDest] [xWave,] yWave")
def op_interpolate2(runtime, cursor, name) -> None:
    flags = cursor.flags()
    if flags.number("T") == 3:
        raise IgorError(f"{name}: athina has straight lines (/T=1) and the cubic spline (/T=2), no smoothing spline")
    spline = flags.choice("T", (1, 2), 2) == 2
    natural = flags.choice("E", (1, 2), 1) == 2
    where = 1 if "I" in flags and flags.raw("I") is None else flags.number("I", 0)
    if where not in (0, 3):
        raise IgorError(f"{name}: athina has /I=0 (even steps) and /I=3 (the x of the destination)")
    from_dest = where == 3
    first = cursor.wave()
    second = cursor.wave() if cursor.accept(",") else None
    cursor.end()
    source = second or first
    y = runtime.read(source)
    data = y._own()
    pair = {source.name: data} if second is None else {first.name: runtime.read(first)._own(), source.name: data}
    for called, wave in pair.items():
        if wave.ndim != 1 or np.iscomplexobj(wave.values):
            raise IgorError(f"{name}: '{called}' is not a 1D wave of real numbers")
    if second is None:
        xs, x_attrs = data.coords[data.dims[0]].values, dict(data.coords[data.dims[0]].attrs)
    else:
        given = pair[first.name]
        if given.size != data.size:
            raise IgorError(f"{name}: '{first.name}' has {given.size} points and '{source.name}' {data.size}")
        xs, x_attrs = given.values, {"long_name": x_axis_name(first.name, given), "units": str(given.attrs.get("units", "") or "")}
    y_node, x_node = flags.name_node("Y"), flags.name_node("X")
    folder, y_name = cursor.target(y_node) if y_node is not None else (
        runtime.current_folder(), f"{source.name}_{'CS' if spline else 'L'}"
    )
    x_folder, x_name = cursor.target(x_node) if x_node is not None else (None, None)
    there = runtime.find_wave(y_name, folder, alias=False)
    if from_dest:
        dest = runtime.find_wave(x_name, x_folder, alias=False) if x_name else there
        if dest is None:
            raise IgorError(f"{name}: /I=3 takes the x of '{x_name or y_name}', which is not there")
        dest_data = runtime.read(dest)._own()
        if dest_data.ndim != 1 or x_name and np.iscomplexobj(dest_data.values):
            raise IgorError(f"{name}: '{dest.name}' is not a 1D wave of real numbers")
        at = np.asarray(dest_data.values if x_name else dest_data.coords[dest_data.dims[0]].values, dtype=np.float64)
    else:
        count = flags.whole("N", max(200, data.size))
        if count < 2:
            raise IgorError(f"{name}: /N is two points or more")
        check_wave_size(count)
        good = np.isfinite(np.asarray(xs, dtype=np.float64)) & np.isfinite(data.values.astype(np.float64))
        ends = np.asarray(xs, dtype=np.float64)[good]
        at = np.linspace(ends.min(), ends.max(), count) if ends.size else np.zeros(count)
    try:
        values = interpolated(xs, data.values, at, spline=spline, natural=natural)
    except ValueError as error:
        raise IgorError(f"{name}: {error}") from error
    single = there is not None and runtime.read(there).dtype == np.float32
    result = runtime.new_data((at.size,), np.float32 if single else np.float64, values=values)
    result.attrs.update({key: data.attrs[key] for key in ("units", "long_name") if key in data.attrs})
    if x_name:
        if not from_dest:
            x_result = runtime.new_data((at.size,), np.float64, values=at)
            x_result.attrs.update({"units": x_attrs.get("units", "")})
            runtime.create_wave(x_folder, x_name, x_result)
    else:
        result = result.assign_coords({result.dims[0]: (result.dims[0], at, x_attrs)})
    runtime.create_wave(folder, y_name, result)
    if outside := int(np.count_nonzero(np.isnan(values) & np.isfinite(at))):
        runtime.write(f"  note: {outside} of {at.size} points lie outside the data and have no value (NaN)")


@operation("Display", summary="Display wave, … [vs xWave] (opens a viewer per wave)", any_flags=True)
def op_display(runtime, cursor, name) -> None:
    _display(runtime, cursor, name)


@operation("NewImage", "AppendToGraph", "AppendImage", summary="NewImage image; AppendToGraph/AppendImage open a viewer", any_flags=True)
def op_newimage(runtime, cursor, name) -> None:
    _display(runtime, cursor, name)


def _complex_view_request(runtime, item, kind: str, view: str, name: str, what: str) -> None:
    try:
        count = runtime.session.set_complex_view(item, kind, view)
    except RuntimeError as error:
        raise IgorError(f"{name}: {error}") from error
    if not count:
        raise IgorError(f"{name}: no window shows {what} (Display it first)")


@operation(
    "ModifyImage",
    summary="ModifyImage image, imCmplxMode=m (0 magnitude, 1 real, 2 imaginary, 3 phase; "
    "athina takes imCmplxMode only)",
)
def op_modifyimage(runtime, cursor, name) -> None:
    """What the image windows of a complex wave show (Igor's imCmplxMode:
    0 magnitude, 1 real part, 2 imaginary part, 3 phase in radians). Igor's
    other image settings are not available."""
    cursor.flags()
    item = cursor.wave()
    if cursor.tok.is_op("#"):
        cursor.parser.advance()
        cursor.number()  # an instance number: athina has one image per window
    modes = []
    while cursor.accept(","):
        keyword = cursor.word("a keyword")
        if keyword.casefold() != "imcmplxmode":
            raise IgorError(f"ModifyImage: athina takes imCmplxMode only, not {keyword}")
        cursor.expect("=", "'='")
        value = cursor.number()
        if value not in (0, 1, 2, 3):
            raise IgorError("ModifyImage: imCmplxMode is 0 (magnitude), 1 (real), 2 (imaginary) or 3 (phase)")
        modes.append(int(value))
    cursor.end()
    if not modes:
        raise IgorError("ModifyImage: give imCmplxMode=m")
    if item.profile is not None:
        raise IgorError(f"ModifyImage: '{item.name}' is not an image (ModifyGraph cmplxMode for curves)")
    if not complex_data.is_complex(item.stack.data):
        return  # Igor: no effect on real images
    view = ("magnitude", "real", "imaginary", "phase")[modes[-1]]
    _complex_view_request(runtime, item, "image", view, name, f"'{item.name}'")


def _labels_of_axis(cursor) -> tuple[str | None, str]:
    """(axis) = n of noLabel; None: all axes."""
    axis = None
    if cursor.accept("("):
        axis = cursor.word("an axis").casefold()
        cursor.expect(")", "')'")
    cursor.expect("=", "'='")
    value = cursor.number()
    if value not in (0, 1, 2):
        raise IgorError("ModifyGraph: noLabel is 0 (numbers and title), 1 (title only) or 2 (none)")
    return axis, ("both", "title", "none")[int(value)]


@operation(
    "ModifyGraph",
    summary="ModifyGraph cmplxMode[(trace)]=c (0 real and imaginary, 1 real, 2 imaginary, "
    "3 magnitude, 4 phase), noLabel[(axis)]=n (0 numbers and title, 1 title only, 2 none); "
    "athina takes these two only",
)
def op_modifygraph(runtime, cursor, name) -> None:
    """What curve windows show of complex values (Igor's cmplxMode: 0 both
    parts, 1 real, 2 imaginary, 3 magnitude, 4 phase in radians), for the
    trace named or, without one, the front curve window; and what is written
    at the axes of the graph in front (Igor's noLabel: 0 numbers and title,
    1 the title, 2 nothing), at the axis named or at all. Igor's other graph
    settings are not available."""
    cursor.flags()
    changes, labels = [], []
    while True:
        keyword = cursor.word("a keyword")
        if keyword.casefold() == "nolabel":
            labels.append(_labels_of_axis(cursor))
            if not cursor.accept(","):
                break
            continue
        if keyword.casefold() != "cmplxmode":
            raise IgorError(f"ModifyGraph: athina takes cmplxMode and noLabel only, not {keyword}")
        trace = None
        if cursor.accept("("):
            trace = cursor.wave()
            if cursor.tok.is_op("#"):
                cursor.parser.advance()
                cursor.number()  # an instance: athina has one curve per window
            cursor.expect(")", "')'")
        cursor.expect("=", "'='")
        value = cursor.number()
        if value not in (0, 1, 2, 3, 4):
            raise IgorError(
                "ModifyGraph: cmplxMode is 0 (real and imaginary), 1 (real), 2 (imaginary), "
                "3 (magnitude) or 4 (phase)"
            )
        changes.append((trace, complex_data.CURVE_VIEWS[int(value)]))
        if not cursor.accept(","):
            break
    cursor.end()
    for trace, view in changes:
        if trace is not None and trace.profile is None:
            raise IgorError(f"ModifyGraph: '{trace.name}' is not a curve (ModifyImage imCmplxMode for images)")
        what = f"'{trace.name}'" if trace is not None else "a curve in front"
        _complex_view_request(runtime, trace, "curve", view, name, what)
    for axis, wanted in labels:
        try:
            axes = runtime.session.set_axis_labels(axis, wanted)
        except RuntimeError as error:
            raise IgorError(f"{name}: {error}") from error
        if not axes:
            raise IgorError(f"{name}: no graph or image is in front (Display it first)")
        if axis is not None and axis not in axes:
            raise IgorError(f"{name}: no axis {axis} there, its axes are {' and '.join(axes)}")


@operation("Edit", summary="Edit wave, … (opens Edit data)", any_flags=True)
def op_edit(runtime, cursor, name) -> None:
    cursor.flags()
    items = []
    while not cursor.at_end():
        if cursor.accept_word("as"):
            cursor.string()
            continue
        items.append(cursor.wave())
        if cursor.tok.is_op(".") and cursor.parser.peek().kind == "name":
            cursor.parser.advance()
            cursor.parser.advance()  # wave.xy, wave.ld: columns shown anyway
        if not cursor.accept(","):
            break
    for item in items:
        try:
            runtime.session.edit(item)
        except RuntimeError as error:
            raise IgorError(f"Edit: {error}") from error


# ------------------------------------------------------- print and strings


_PRINTF = re.compile(
    r"%(?P<flags>[-+ #0]*)(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d+))?"
    r"(?:(?P<w>W)(?P<wdigit>[0-3])(?P<wconv>P)|(?P<conv>[diouxXeEfFgGsScb%]))"
)
_PREFIXES = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]


def format_printf(fmt: str, args: list) -> str:
    """C-style printf with Igor's rules (%d rounds away from zero, %b
    binary, %W0P prefixes)."""
    out: list[str] = []
    position = 0
    values = list(args)

    def take(what: str):
        if not values:
            raise IgorError(f"printf: not enough parameters for {what}")
        return values.pop(0)

    for match in _PRINTF.finditer(fmt):
        out.append(fmt[position : match.start()])
        position = match.end()
        conv = match.group("conv")
        if conv == "%":
            out.append("%")
            continue
        flags = match.group("flags") or ""
        width = match.group("width")
        prec = match.group("prec")
        if width == "*":
            width = str(int(round_away(_num(take("*")))))
        if prec == "*":
            prec = str(int(round_away(_num(take("*")))))
        spec = "%" + flags + (width or "") + ("." + prec if prec is not None else "")
        text_spec = "%" + flags.replace("0", "") + (width or "") + ("." + prec if prec is not None else "")
        value = take(conv or "%W")
        if match.group("w"):
            out.append(_prefix_format(_num(value), int(match.group("wdigit")), prec, flags, width))
            continue
        if conv in "sS":
            out.append((spec + "s") % (value if isinstance(value, str) else format_number(_num(value))))
            continue
        number = _num(value)
        if conv in "eEfFgG":
            if math.isnan(number):
                out.append((text_spec.split(".")[0] + "s") % "NaN")
            elif math.isinf(number):
                out.append((text_spec.split(".")[0] + "s") % ("inf" if number > 0 else "-inf"))
            else:
                out.append((spec + conv) % number)
            continue
        if not math.isfinite(number):
            out.append((text_spec.split(".")[0] + "s") % ("NaN" if math.isnan(number) else "inf" if number > 0 else "-inf"))
            continue
        integer = int(round_away(number))
        if conv in "di":
            out.append((spec + "d") % integer)
        elif conv == "u":
            out.append((spec + "d") % (integer if integer >= 0 else integer + 2**64))
        elif conv in "oxX":
            out.append((spec + conv) % (integer if integer >= 0 else integer + 2**64))
        elif conv == "c":
            out.append((text_spec.split(".")[0] + "s") % chr(integer))
        elif conv == "b":
            text = format(integer if integer >= 0 else integer + 2**64, "b")
            if prec is not None:
                text = text.rjust(int(prec), "0")
            if width:
                text = text.ljust(int(width)) if "-" in flags else text.rjust(int(width), "0" if "0" in flags else " ")
            out.append(text)
    out.append(fmt[position:])
    return "".join(out)


def _num(value) -> float:
    if isinstance(value, str):
        raise IgorError("printf: a numeric conversion got a string")
    array = np.asarray(value)
    if array.ndim != 0:
        raise IgorError("printf: parameters must be single values")
    if np.iscomplexobj(array):
        return float(array.real)
    return float(array)


def _prefix_format(value: float, digit: int, prec, flags: str, width) -> str:
    space = " " if digit in (1, 3) else ""
    magnitude = abs(value)
    scale, prefix = 1.0, ""
    if magnitude:
        for factor, symbol in _PREFIXES:
            if magnitude >= factor * 0.9999999:
                scale, prefix = factor, symbol
                break
        else:
            scale, prefix = _PREFIXES[-1]
    scaled = value / scale
    if digit in (0, 1):
        text = f"{scaled:.{int(prec) if prec is not None else 6}f}"
    else:
        text = f"{scaled:.{int(prec) if prec is not None else 6}g}"
    return text + space + prefix


@operation("Print", summary="Print [/D] expr, … (waves print as {values})")
def op_print(runtime, cursor, name) -> None:
    flags = cursor.flags()
    digits = 15 if "D" in flags else 6
    values = []
    while not cursor.at_end():
        values.append(runtime.eval(cursor.expression(), cursor.ctx))
        if not cursor.accept(","):
            break
    cursor.end()
    if not values:
        runtime.write("")
        return
    runtime.print_values(values, digits=digits)


@operation("printf", summary='printf "format", value, … (C format; \\r ends the line)')
def op_printf(runtime, cursor, name) -> None:
    fmt = cursor.string()
    args = []
    while cursor.accept(","):
        args.append(runtime.eval(cursor.expression(), cursor.ctx))
    cursor.end()
    text = format_printf(fmt, args).replace("\r\n", "\n").replace("\r", "\n")
    print(text, end="")


@operation("sprintf", summary='sprintf strVar, "format", value, …')
def op_sprintf(runtime, cursor, name) -> None:
    node = cursor.name_node()
    cursor.expect(",")
    fmt = cursor.string()
    args = []
    while cursor.accept(","):
        args.append(runtime.eval(cursor.expression(), cursor.ctx))
    cursor.end()
    target = cursor.target(node)[1]
    runtime.set_variable(target, format_printf(fmt, args))


def _declare(runtime, cursor, kind: str) -> None:
    flags = cursor.flags()
    if kind == "string" and "C" in flags:
        raise IgorError("String: /C is not a String flag")
    while True:
        node = cursor.name_node()
        target = cursor.target(node)[1]
        cursor.flags()  # /N=name (functions only)
        value = None
        if cursor.accept("="):
            value = runtime.eval(cursor.expression(), cursor.ctx)
        if kind == "string":
            if value is not None and not isinstance(value, str):
                raise IgorError(f"String {target}: the initial value must be text")
            if value is None:
                existing = runtime.get_variable(target)
                value = existing if isinstance(existing, str) else ""
        else:
            if isinstance(value, str):
                raise IgorError(f"Variable {target}: the initial value must be a number")
            if value is None:
                existing = runtime.get_variable(target)
                value = existing if (existing is not None and not isinstance(existing, str)) else 0.0
            else:
                value = runtime.numeric(value, cursor.ctx)
                if np.ndim(value) != 0:
                    raise IgorError(f"Variable {target}: needs a single number")
                if "C" in flags:
                    value = complex(np.asarray(value))
        runtime.set_variable(target, value)
        if not cursor.accept(","):
            break
    cursor.end()


@operation("Variable", summary="Variable [/C/G] name [= expr], …")
def op_variable(runtime, cursor, name) -> None:
    _declare(runtime, cursor, "number")


@operation("String", summary='String [/G] name [= "text"], …')
def op_string(runtime, cursor, name) -> None:
    _declare(runtime, cursor, "string")


@operation("WAVE", "NVAR", "SVAR", "DFREF", summary="WAVE/NVAR/SVAR references (accepted, as on Igor's command line)")
def op_reference(runtime, cursor, name) -> None:
    # Igor: "Inline wave references are allowed on the command line but do
    # nothing."
    return


def _kill_variables(runtime, cursor, strings: bool) -> None:
    flags = cursor.flags()
    numeric, text = runtime.variable_names()
    pool = text if strings else numeric
    if "A" in flags:
        for key in pool:
            dict.pop(runtime.variables, key, None)
        cursor.end()
        return
    while not cursor.at_end():
        target = cursor.target()[1]
        key = runtime.variable_key(target)
        if key is None or key not in pool:
            if "Z" not in flags:
                raise IgorError(f"no {'string' if strings else 'variable'} named '{target}'")
        else:
            dict.pop(runtime.variables, key, None)
        if not cursor.accept(","):
            break
    cursor.end()


@operation("KillVariables", summary="KillVariables [/A/Z] name, …")
def op_killvariables(runtime, cursor, name) -> None:
    _kill_variables(runtime, cursor, strings=False)


@operation("KillStrings", summary="KillStrings [/A/Z] name, …")
def op_killstrings(runtime, cursor, name) -> None:
    _kill_variables(runtime, cursor, strings=True)


# ---------------------------------------------------------------- folders


@operation("SetDataFolder", "cd", summary="SetDataFolder root:a:b (also cd, cd :sub, cd ::, cd ..)")
def op_setdatafolder(runtime, cursor, name) -> None:
    text = cursor.folder()
    cursor.end()
    if not text:
        raise IgorError(f"{name}: give a data folder")
    folder = runtime.folder_from_path(text)
    runtime.experiment.set_current_folder(folder)
    runtime.session._notify_changed(None)


@operation("pwd", summary="pwd: print the current data folder")
def op_pwd(runtime, cursor, name) -> None:
    cursor.end()
    runtime.write("  " + runtime.folder_text(runtime.current_folder()))


@operation("NewDataFolder", summary="NewDataFolder [/O/S] path")
def op_newdatafolder(runtime, cursor, name) -> None:
    flags = cursor.flags()
    text = cursor.folder()
    cursor.end()
    if not text:
        raise IgorError("NewDataFolder: give a name")
    parent_text, leaf = runtime.split_name(text.rstrip(":")) if ":" in text.rstrip(":") else ("", text.rstrip(":"))
    leaf = leaf.strip("'")
    parent = runtime.folder_from_path(parent_text) if parent_text else runtime.current_folder()
    existing = next(
        (f for f in runtime.experiment.folders(parent) if f.name.casefold() == leaf.casefold()),
        None,
    )
    if existing is not None:
        if "O" not in flags:
            raise IgorError(f"NewDataFolder: '{leaf}' already exists (use /O)")
        folder = existing
    else:
        folder = runtime.experiment.create_folder(leaf, parent_id=parent)
        runtime.console._transaction.append(("folder_add", folder.folder_id))
    if "S" in flags:
        runtime.experiment.set_current_folder(folder.folder_id)
    runtime.session._notify_changed(None)


@operation("KillDataFolder", summary="KillDataFolder [/Z] path")
def op_killdatafolder(runtime, cursor, name) -> None:
    flags = cursor.flags()
    if cursor.at_end():  # no path would be the current folder: at root, everything
        raise IgorError("KillDataFolder: give the data folder to remove")
    text = cursor.folder()
    cursor.end()
    try:
        folder = runtime.folder_from_path(text)
    except IgorError:
        if "Z" in flags:
            dict.__setitem__(runtime.variables, "V_flag", 1.0)
            return
        raise
    experiment = runtime.experiment
    # The dataset being drift corrected stays, as with KillWaves (the menus
    # refuse such a folder too).
    refused = runtime.session.removal_refused
    if refused is not None:
        for item_id in experiment.descendant_item_ids(folder):
            item = experiment.get(item_id)
            said = refused(item) if item is not None else None
            if said:
                raise IgorError(f"KillDataFolder: {said}")
    if folder == experiment.root_folder_id:
        items = list(experiment.items(folder))
        for item in items:
            removed = runtime.session.remove(item)
            runtime.console._transaction.append(("remove", removed))
        killed = [child.folder_id for child in experiment.folders(folder)]
    else:
        killed = [folder]
    for folder_id in killed:
        runtime.console.remove_folder(folder_id)
    dict.__setitem__(runtime.variables, "V_flag", 0.0)
    runtime.session._notify_changed(None)


@operation("Dir", summary="Dir [path]: list folders, waves, variables and strings")
def op_dir(runtime, cursor, name) -> None:
    text = cursor.folder() if not cursor.at_end() else ""
    cursor.end()
    folder = runtime.folder_from_path(text) if text else runtime.current_folder()
    for line in runtime.folder_listing(-1, folder).splitlines():
        runtime.write("  " + line)


# ------------------------------------------------------------------ misc


@operation("Execute", summary='Execute [/Z] "command line"', flags="P Q")
def op_execute(runtime, cursor, name) -> None:
    flags = cursor.flags()
    text = cursor.string()
    cursor.end()
    runtime.execute_depth = getattr(runtime, "execute_depth", 0) + 1
    try:
        if runtime.execute_depth > 20:
            raise IgorError("Execute: too deeply nested")
        error = runtime.run_lines(text)[0]
        if "Z" in flags:
            dict.__setitem__(runtime.variables, "V_flag", 0.0 if error is None else 1.0)
        elif error is not None:
            raise error
    finally:
        runtime.execute_depth -= 1


@operation("Silent", "PauseUpdate", "ResumeUpdate", "DoUpdate", summary="Silent, PauseUpdate, ResumeUpdate, DoUpdate (no effect)")
def op_noop(runtime, cursor, name) -> None:
    return


@operation("Abort", summary='Abort ["message"]')
def op_abort(runtime, cursor, name) -> None:
    message = cursor.string() if not cursor.at_end() else "Aborted"
    raise IgorError(message)


@operation("Undo", summary="Undo: revert the last command line that changed waves (athina)")
def op_undo(runtime, cursor, name) -> None:
    cursor.end()
    runtime.console._helpers["undo"]()


@operation("ls", summary="ls: waves and folders here, with sizes (athina)")
def op_ls(runtime, cursor, name) -> None:
    cursor.end()
    runtime.console._helpers["wavelist"]()


@operation("Commands", summary="Commands: this list (athina)")
def op_commands(runtime, cursor, name) -> None:
    cursor.end()
    from pyathina import console_help

    for line in console_help.text_lines("igor"):
        runtime.write(line)
    runtime.write("The ? button shows this list with the rules and examples.")


def _pyathina_transform(helper_name: str):
    def impl(runtime, cursor, name) -> None:
        helper = runtime.console._helpers[helper_name.casefold()]
        node = cursor.name_node()
        item = cursor.wave(node)
        args = [runtime.read(item)]
        while cursor.accept(","):
            args.append(runtime.eval(cursor.expression(), cursor.ctx))
        cursor.end()
        try:
            result = helper(*args)
        except IgorError:
            raise
        except Exception as error:
            raise IgorError(f"{name}: {error}") from error
        _store(runtime, item, result._own().copy(deep=True))

    return impl


for _helper in ("Bin", "Crop", "Average", "SelectLayers", "RemoveLayers", "RotateAxes", "Edges"):
    OPERATIONS[_helper.casefold()] = _pyathina_transform(_helper)
