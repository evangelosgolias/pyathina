"""Run Igor Pro command lines on athina's experiment.

:class:`IgorRuntime` executes statements parsed by
:mod:`pyathina.igor_syntax` with Igor's rules:

* a wave assignment evaluates the right side once for every point of the
  destination (here: all points at once, with numpy), with ``p q r s`` the
  row, column, layer and chunk of each point and ``x y z t`` their scaled
  values;
* waves named on the right side return their value at the destination's
  ``p q r s``; ``w[i][j][k][l]`` indexes points (rows first) and ``w(x)(y)``
  scaled values, interpolating linearly in 1D waves; indices past the ends
  stop at the first or last point;
* the destination keeps its size, number type and scaling.

Dimensions follow Igor: dimension 0 (rows, ``p``, ``x``) is athina's x
axis, dimension 1 (columns, ``q``, ``y``) its y axis, dimension 2 (layers,
``r``, ``z``) its z axis and dimension 3 (chunks, ``s``, ``t``) the chunk
axis t of 4D data. A single image (one layer) is a 2D wave, a stack with
one chunk a 3D wave.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

from pyathina.complex_data import ComplexWarning
from pyathina.experiment import ExperimentItem
from pyathina.formatting import composed
from pyathina.image_operations import rearrange_layers
from pyathina.igor_syntax import (
    STAR,
    Assign,
    Binary,
    Dollar,
    ExprStatement,
    Group,
    IgorSyntaxError,
    Index,
    ListLit,
    Node,
    Num,
    Operation,
    Parser,
    Ref,
    Span,
    Str,
    Ternary,
    Unary,
    parse_line,
)
from pyathina.models import physical_memory


class IgorError(Exception):
    """An error Igor would report (printed without a traceback)."""


def _real_only(what: str) -> IgorError:
    return IgorError(
        f"{what} takes real values only; make them from the complex ones first: "
        "mag = cabs(w), or real(w), imag(w)"
    )


def check_wave_size(points, itemsize: int = 8, *, along: float = 0.0) -> None:
    """Refuse a wave larger than half the computer's memory: making it
    would swap the computer to a halt or have the system stop athina, so a
    slip such as Make/N=1e10 would lose unsaved work. ``along`` is the sum
    of its dimensions: each point along one costs a double of scaling, and
    as much again in the index over it (2e9 bytes in a row: 32 GB)."""
    memory = physical_memory() or 2**41
    size = float(points) * int(itemsize) + 16.0 * float(along)
    if not size <= memory / 2:
        raise IgorError(
            f"a wave of {float(points):g} points does not fit in memory "
            f"({size / 2**30:.3g} GB; this computer has {memory / 2**30:.3g} GB)"
        )


# Coordinates of the destination point in a wave assignment.
INDEX_SYMBOLS = {"p": 0, "q": 1, "r": 2, "s": 3}
SCALED_SYMBOLS = {"x": 0, "y": 1, "z": 2, "t": 3}
SYMBOLS = {**INDEX_SYMBOLS, **SCALED_SYMBOLS}
# x and p can also be used as variables, as in Igor; t and s too, outside
# assignments to 4D waves. The others always mean the destination's point.
STORABLE_SYMBOLS = {"x", "p", "t", "s"}
RESERVED_SYMBOLS = {"y", "z", "q", "r"}


def _symbol_message(name: str) -> str:
    key = name.casefold()
    what = "point number" if key in INDEX_SYMBOLS else "scaled value"
    return (
        f"{name} is only defined in a wave assignment (the destination's {what} "
        f"in dimension {SYMBOLS[key]})"
    )


def _is_symbol(node) -> bool:
    """Whether a name is x, y, z, t, p, q, r or s as it stands: in an
    expression never a wave (a wave called so is 's' in quotes)."""
    return (
        isinstance(node, Ref)
        and not node.quoted
        and not node.folder
        and node.name.casefold() in SYMBOLS
    )


def _symbol_is_no_wave(name: str) -> str:
    return f"{name} is a built-in Igor function; use another name (a wave called {name} is '{name}')"


# Points set one after another, about 100,000 a second, when the destination
# reads itself at other points.
SEQUENTIAL_LIMIT = 200_000


# ---------------------------------------------------------- Igor dimensions


def refuse_loop(positions: np.ndarray, axis: str = "x") -> None:
    """An IgorError where positions go up and down again, as a field loop does:
    each branch has its own value at one of them."""
    from pyathina.profile_operations import there_and_back

    if there_and_back(positions):
        raise IgorError(
            f"{axis} goes up and down again (a loop), so there are several values at one {axis}: "
            "use one branch only (Duplicate/R=[first,last] in the Igor console)"
        )


class Dims:
    """Igor's view of a dataset: dimension 0 (rows) is the last numpy axis.

    athina stacks are (z, y, x), or (t, z, y, x) with chunks; a stack with
    one layer is a 2D wave.
    """

    def __init__(self, data: xr.DataArray) -> None:
        self.da = data
        shape = tuple(data.shape)
        if data.ndim == 1:
            axes: tuple[int, ...] = (0,)
        elif data.ndim == 2:
            axes = (1, 0)
        elif data.ndim == 3:
            axes = (2, 1) if shape[0] == 1 else (2, 1, 0)
        elif data.ndim == 4:
            axes = (3, 2, 1, 0)
        else:
            raise IgorError("athina waves have one to four dimensions")
        self.axes = axes
        self.ndims = len(axes)
        self.sizes = tuple(shape[axis] for axis in axes)
        self.shape = shape
        self._coords: dict[int, np.ndarray] = {}
        self._uniform: dict[int, bool] = {}
        self._one_way: set[int] = set()

    def dim_of_axis(self, axis: int) -> int | None:
        return self.axes.index(axis) if axis in self.axes else None

    def name(self, dim: int) -> str:
        return str(self.da.dims[self.axes[dim]])

    def coords(self, dim: int) -> np.ndarray:
        cached = self._coords.get(dim)
        if cached is not None:
            return cached
        name = self.name(dim)
        size = self.sizes[dim]
        values = np.arange(size, dtype=np.float64)
        if name in self.da.coords and self.da.coords[name].size == size:
            found = np.asarray(self.da.coords[name].values)
            if np.issubdtype(found.dtype, np.number):
                values = found.astype(np.float64, copy=False)
        self._coords[dim] = values
        return values

    def scaling(self, dim: int) -> tuple[float, float]:
        values = self.coords(dim)
        if values.size >= 2:
            return float(values[0]), float(values[1] - values[0])
        name = self.name(dim)
        delta = 1.0
        if name in self.da.coords:
            delta = float(self.da.coords[name].attrs.get("delta", 1.0))
        return (float(values[0]) if values.size else 0.0), delta

    def units(self, dim: int) -> str:
        name = self.name(dim)
        if name in self.da.coords:
            return str(self.da.coords[name].attrs.get("units", ""))
        return ""

    def label(self, dim: int) -> str:
        """What the axis of a dimension is called, with its unit."""
        name = self.name(dim)
        own = self.da.coords[name].attrs.get("long_name") if name in self.da.coords else None
        return f"{own or name} ({self.units(dim)})"

    def uniform(self, dim: int) -> bool:
        cached = self._uniform.get(dim)
        if cached is not None:
            return cached
        values = self.coords(dim)
        result = True
        if values.size >= 3:
            steps = np.diff(values)
            # Relative to the step only: delays in seconds have steps of 1e-13.
            result = bool(np.allclose(steps, steps[0], rtol=1e-6, atol=0.0))
        self._uniform[dim] = result
        return result

    def one_way(self, dim: int) -> None:
        """An IgorError where a dimension goes up and down again (looked up once)."""
        if dim not in self._one_way and not self.uniform(dim):
            refuse_loop(self.coords(dim), "xyzt"[dim])
        self._one_way.add(dim)

    def to_index(self, dim: int, value):
        """Fractional point index of a scaled value (not clipped)."""
        offset, delta = self.scaling(dim)
        value = np.asarray(value, dtype=np.float64)
        if self.uniform(dim) or self.sizes[dim] < 2:
            return (value - offset) / (delta or 1.0)
        self.one_way(dim)
        values = self.coords(dim)
        index = np.arange(values.size, dtype=np.float64)
        if values[0] > values[-1]:
            values, index = values[::-1], index[::-1]
        result = np.interp(value, values, index)
        # Straight lines beyond the ends, as with Igor's scaling.
        low = value < values[0]
        high = value > values[-1]
        if np.any(low) or np.any(high):
            first = (index[1] - index[0]) / (values[1] - values[0])
            last = (index[-1] - index[-2]) / (values[-1] - values[-2])
            result = np.where(low, index[0] + (value - values[0]) * first, result)
            result = np.where(high, index[-1] + (value - values[-1]) * last, result)
        return result

    def to_scale(self, dim: int, index):
        """Scaled value of a (fractional) point index."""
        index = np.asarray(index, dtype=np.float64)
        if self.uniform(dim) or self.sizes[dim] < 2:
            offset, delta = self.scaling(dim)
            return offset + index * delta
        values = self.coords(dim)
        positions = np.arange(values.size, dtype=np.float64)
        result = np.interp(index, positions, values)
        low = index < 0
        high = index > values.size - 1
        if np.any(low) or np.any(high):
            result = np.where(low, values[0] + index * (values[1] - values[0]), result)
            result = np.where(
                high,
                values[-1] + (index - values.size + 1) * (values[-1] - values[-2]),
                result,
            )
        return result


def dims_of(wave) -> Dims:
    """Igor dimensions of a wave (cached on the wave)."""
    if isinstance(wave, xr.DataArray):
        return Dims(wave)
    data = wave._own()
    cached = wave.__dict__.get("_igor_dims")
    if cached is not None and cached.da is data:
        return cached
    dims = Dims(data)
    wave.__dict__["_igor_dims"] = dims
    return dims


def round_away(values):
    """Igor's rounding: halves away from zero."""
    values = np.asarray(values, dtype=np.float64)
    return np.trunc(values + np.copysign(0.5, values))


def whole(value, what: str) -> int:
    """``value`` as a count; ``what`` it is, for the error."""
    if not math.isfinite(value):
        raise IgorError(f"{what} must be a number, not {format_number(value)}")
    return int(value)


def cast_to(values, dtype) -> np.ndarray:
    """Store values in a wave's number type (integers round, as in Igor)."""
    dtype = np.dtype(dtype)
    values = np.asarray(values)
    if np.iscomplexobj(values) and not np.issubdtype(dtype, np.complexfloating):
        raise IgorError("complex values cannot be stored in a real wave")
    if np.issubdtype(dtype, np.integer):
        rounded = round_away(values)
        info = np.iinfo(dtype)
        rounded = np.where(np.isfinite(rounded), rounded, 0)
        return np.clip(rounded, info.min, info.max).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return values.astype(dtype)
    return values.astype(dtype, copy=False)


# ---------------------------------------------------------------- values


def is_number(value) -> bool:
    return isinstance(value, (int, float, complex, np.number)) and not isinstance(value, bool)


def _list_dtype(values) -> np.dtype:
    """complex128 when a value of a {list} is complex, else float64."""
    return np.dtype(np.complex128 if any(isinstance(v, complex) for v in values) else np.float64)


def as_float(value):
    """Python number for 0-d results, arrays stay arrays."""
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return value.item()
        return value
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.complexfloating):
        return complex(value)
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    return value


def format_number(value, digits: int = 6) -> str:
    if isinstance(value, (complex, np.complexfloating)):
        return f"({format_number(value.real, digits)},{format_number(value.imag, digits)})"
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}g}"


# --------------------------------------------------------- evaluation state


@dataclass
class Destination:
    """The points a wave assignment sets, and their p q r / x y z."""

    item: ExperimentItem
    name: str
    dims: Dims
    vectors: list  # per Igor dimension: int64 index vector
    full: bool
    grids: dict = field(default_factory=dict)
    region_shape: tuple = ()

    @property
    def shape(self) -> tuple:
        return self.dims.shape

    def numpy_index(self) -> tuple:
        """Index of the region in the destination's numpy array."""
        per_axis: list = []
        for axis in range(len(self.dims.shape)):
            dim = self.dims.dim_of_axis(axis)
            per_axis.append(np.array([0]) if dim is None else self.vectors[dim])
        return np.ix_(*per_axis)


@dataclass
class Ctx:
    folder_id: str
    dest: Destination | None = None


@dataclass
class FnCall:
    """What a built-in function receives besides its arguments."""

    runtime: "IgorRuntime"
    ctx: Ctx


@dataclass
class Function:
    name: str
    impl: Callable
    params: str = ""  # e.g. "w,n?,n?", "n*", "s,s"
    returns: str = "n"
    doc: str = ""

    def kinds(self) -> list[tuple[str, bool, bool]]:
        """(kind, optional, variadic) for each parameter."""
        result = []
        for part in [p for p in self.params.split(",") if p]:
            variadic = part.endswith("*")
            optional = part.endswith("?") or variadic
            result.append((part.rstrip("?*"), optional, variadic))
        return result


# ---------------------------------------------------------------- runtime


class IgorRuntime:
    """Executes Igor command lines for a :class:`WaveConsole`."""

    def __init__(self, console) -> None:
        from pyathina import igor_functions, igor_operations

        self.console = console
        self.functions: dict[str, Function] = igor_functions.FUNCTIONS
        self.operations: dict[str, Callable] = igor_operations.OPERATIONS
        self._reads: dict[str, Any] = {}
        self._live: dict[str, Any] = {}
        # What an operation on several waves stores at its end (_all_or_none):
        # the dataset, the waves read until then, and how to store it.
        self.held: list | None = None
        # The waves a Make has worked out and not stored yet.
        self._pending: list[ExperimentItem] = []
        self._out_of_range: list[str] = []
        # Waves of which an assignment reads a point it has set before.
        self._set_before_read: list[str] = []
        # Waves read outside a wave assignment: a new wave made from an
        # expression takes the scaling of the first one of its shape.
        self._templates: list = []
        self.execute_depth = 0
        # Names resolved in the current statement (they cannot change while
        # its right side is evaluated).
        self._names: dict = {}

    # -- plumbing ---------------------------------------------------------
    @property
    def session(self):
        return self.console.session

    @property
    def experiment(self):
        return self.console.session.experiment

    @property
    def variables(self) -> dict:
        return self.console.locals

    def current_folder(self) -> str:
        return self.experiment.current_folder_id

    def ctx(self) -> Ctx:
        return Ctx(self.current_folder())

    def write(self, text: str) -> None:
        print(text.replace("\r\n", "\n").replace("\r", "\n"))

    # -- running --------------------------------------------------------------
    def execute_line(self, text: str) -> None:
        """Run what was typed or pasted; stops at the first error, as Igor does."""
        error, line = self.run_lines(text, typed=True)
        if error is not None:
            where = "" if line.strip() == text.strip() else f' (in the line "{line.strip()}", where it stopped)'
            print(f"error: {error}{where}")
            self._print_warnings()

    def run_lines(self, text: str, *, typed: bool = False) -> tuple[Exception | None, str]:
        """Run the lines of a text one after the other, up to the first error:
        that and its line (also for Execute). ``typed``: the history of a
        dataset has each line as a step of its own, as typed one by one."""
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if line.strip():
                if typed:
                    self.console._command_text = line
                error = self.run_line(line)
                if error is not None:
                    return error, line
        return None, ""

    def run_line(self, text: str) -> Exception | None:
        """Run the commands of a line up to the first error, which it returns."""
        try:
            statements = parse_line(text, self.operations.keys())
        except IgorSyntaxError as error:
            return error
        for statement in statements:
            self._reads.clear()
            self._out_of_range, self._set_before_read = [], []
            self._templates = []
            self._names = {}
            try:
                self.execute(statement)
            except (IgorError, IgorSyntaxError) as error:
                return error
            except ComplexWarning:
                # complex_data's cast guard: an imaginary part would be lost.
                return _real_only(getattr(statement, "name", "this expression"))
            except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RuntimeError, MemoryError) as error:
                # An athina routine refused (for example a shape it cannot
                # use, a number too large for a count, or memory running out).
                return IgorError(f"{type(error).__name__}: {error}")
            finally:
                self._reads.clear()
                # They held the waves of the last line, also once removed.
                self._names, self._templates = {}, []
            self._print_warnings()
        return None

    def _print_warnings(self) -> None:
        for name in dict.fromkeys(self._out_of_range):
            self.write(f"  warning: index out of range for wave '{name}'; used the end point")
        for name in dict.fromkeys(self._set_before_read):
            self.write(
                f"  note: the right side reads a point of '{name}' that this command sets first, so its new "
                f"value, as in Igor. For the value before, read a copy: Duplicate {_quote_name(name)}, old"
            )
        self._out_of_range, self._set_before_read = [], []

    def preview_assignment(self, text: str):
        """What the assignment ``text`` (``dest = expr``, or ``+=``, ``-=``,
        ``*=``, ``/=``) would store, without storing anything: ``(name, value)``, value the
        destination's new values (numpy order) for a wave, or the new value
        of a variable (also of ``Variable v = expr`` and ``String s = expr``,
        which make one). Raises IgorError (or IgorSyntaxError) when it cannot
        run. Compose expression's Test."""
        self._reads.clear()
        self._out_of_range, self._set_before_read = [], []
        self._templates = []
        self._names = {}
        statements = parse_line(text, self.operations.keys())
        if len(statements) == 1 and isinstance(statements[0], Operation):
            if statements[0].name.casefold() in ("variable", "string"):  # a new variable
                name = OpCursor(self, statements[0], self.ctx()).target()[1]
                return self._preview_variable(name, lambda: self.execute(statements[0]))
        if len(statements) != 1 or not isinstance(statements[0], Assign):
            raise IgorError("Test takes one assignment: destination = expression")
        statement = statements[0]
        if statement.op == ":=":
            raise IgorError("dependency formulas (:=) are not supported in athina; use =")
        ctx = self.ctx()
        target = statement.target
        suffixes: list[Index] = []
        base = target
        while isinstance(base, Index):
            suffixes.append(base)
            base = base.base
        suffixes.reverse()

        def refuse(*_args) -> None:
            raise IgorError("Test works on expressions, not lists of values")

        try:
            resolved = self.resolve(base, ctx)
            if resolved[0] == "wave":
                # A list of values can change the size too: it is stored
                # another way than the values new_values catches.
                self.assign_list = refuse
                try:
                    return resolved[1].name, self.new_values(resolved[1], suffixes, statement, ctx)
                finally:
                    del self.assign_list
            if resolved[0] == "var":
                return self._preview_variable(resolved[1], lambda: self.assign(statement, ctx))
            value = self.eval(statement.value, ctx)
            if statement.op != "=" or suffixes:
                raise IgorError(f"no wave or variable named '{resolved[2]}'")
            return resolved[2], value
        finally:
            self._reads.clear()

    def _preview_variable(self, name: str, run: Callable[[], None]) -> tuple[str, Any]:
        """The value ``run`` gives the variable ``name``, with the command's
        own checks; every variable is then as it was before."""
        before = dict(self.variables)
        try:
            with np.errstate(all="ignore"):
                run()
            return name, self.get_variable(name)
        finally:
            self._reads.clear()
            for key in [key for key in self.variables if key not in before]:
                dict.pop(self.variables, key)
            dict.update(self.variables, before)

    def new_values(self, item: ExperimentItem, suffixes: list[Index], statement: Assign, ctx: Ctx) -> np.ndarray:
        """What assign_wave would store, without storing it."""
        captured: list = []
        self.write_values = lambda _item, values: captured.append(np.asarray(values))
        try:
            self.assign_wave(item, suffixes, statement, ctx)
        finally:
            del self.write_values
        return captured[0]

    def execute(self, statement) -> None:
        ctx = self.ctx()
        if isinstance(statement, Assign):
            self.assign(statement, ctx)
        elif isinstance(statement, Operation):
            operation = self.operations[statement.name.casefold()]
            cursor = OpCursor(self, statement, ctx)
            operation(self, cursor, statement.name)
        elif isinstance(statement, ExprStatement):
            value = self.eval(statement.expr, ctx)
            if value is None:
                return
            self.print_values([value])

    # -- names, folders and objects ---------------------------------------------
    def folder_from_path(self, path: str, base: str | None = None) -> str:
        """Folder id for an Igor path prefix (``root:a:``, ``:b:``, ``::``)
        or an athina path (``..``, ``root/a``)."""
        experiment = self.experiment
        base = base or self.current_folder()
        text = str(path).strip()
        if text in ("", ":", "."):
            return base
        parts = _split_path(text.replace("/", ":") if "'" not in text else text)
        if parts and parts[0].casefold() == "root" and not parts[0].startswith("'"):
            folder = experiment.root_folder_id
            parts = parts[1:]
        else:
            folder = base
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                parent = experiment.get_folder(folder).parent_id
                folder = parent or folder
                continue
            name = part[1:-1] if part.startswith("'") and part.endswith("'") else part
            child = next(
                (
                    candidate.folder_id
                    for candidate in experiment.folders(folder)
                    if candidate.name.casefold() == composed(name).casefold()
                ),
                None,
            )
            if child is None:
                raise IgorError(f"no data folder named '{name}' in {self.folder_text(folder)}")
            folder = child
        return folder

    def folder_text(self, folder_id: str) -> str:
        """Igor path of a folder: ``root:`` or ``root:sub:``."""
        path = self.experiment.folder_path(folder_id)
        parts = [part for part in path.split("/") if part]
        if not parts:
            return "root:"
        quoted = [parts[0]] + [_quote_name(part) for part in parts[1:]]
        return ":".join(quoted) + ":"

    def find_wave(self, name: str, folder_id: str, *, alias: bool = True) -> ExperimentItem | None:
        key = composed(name).casefold()
        pending = [item for item in self._pending if item.parent_id == folder_id]
        items = pending + self.experiment.items(folder_id)
        for item in items:
            if item.name.casefold() == key:
                return item
        if alias:
            short_names = self.console.short_names(folder_id, pending)
            for item in items:
                if short_names[item.name.casefold()].casefold() == key:
                    return item
        return None

    def wave_behind_symbol(self, node, folder_id: str) -> ExperimentItem | None:
        """The wave called x, y, z, t, p, q, r or s, when ``node`` is that
        name without its quotes."""
        return self.find_wave(node.name, folder_id, alias=False) if _is_symbol(node) else None

    def not_found(self, node, folder_id: str, message: str) -> IgorError:
        """The error for a name in an expression: ``message``, or that the
        wave of this name needs quotes there."""
        found = self.wave_behind_symbol(node, folder_id)
        return IgorError(message if found is None else _symbol_is_no_wave(node.name))

    def has_object(self, name: str, folder_id: str) -> bool:
        """Whether a wave or data folder in ``folder_id`` is called ``name``
        (any case)."""
        if self.find_wave(name, folder_id, alias=False) is not None:
            return True
        key = composed(name).casefold()
        return any(folder.name.casefold() == key for folder in self.experiment.folders(folder_id))

    def ref_location(self, node: "Ref", folder_id: str) -> tuple[str, str]:
        """(folder id, name) of a name reference from ``folder_id``. athina
        names may hold ``:`` (datasets named after an HDF5 path), which Igor
        reads as folder separators: a quoted name with ``:`` names the object
        called so when there is one, else it is a path (to a folder that
        exists) or a new object's name."""
        if node.literal:
            if self.has_object(node.literal, folder_id):
                return folder_id, node.literal
            try:
                folder = self.folder_from_path(node.folder, folder_id)
            except IgorError:
                return folder_id, node.literal
            return folder, node.name
        folder = self.folder_from_path(node.folder, folder_id) if node.folder else folder_id
        return folder, node.name

    def split_target(self, text: str, folder_id: str) -> tuple[str, str]:
        """(folder id, name) of a ``$"…"`` string: the object called so in
        ``folder_id`` when there is one (athina names may hold ``:``), else
        an Igor path."""
        text = str(text)
        if ":" in text and self.has_object(text, folder_id):
            return folder_id, text
        prefix, leaf = self.split_name(text)
        folder = self.folder_from_path(prefix, folder_id) if prefix else folder_id
        return folder, leaf

    def split_name(self, text: str) -> tuple[str, str]:
        """``"root:sub:w"`` → (folder path, ``"w"``)."""
        text = str(text)
        if ":" not in text:
            if len(text) > 1 and text.startswith("'") and text.endswith("'"):
                text = text[1:-1]
            return "", text
        parts = _split_path(text)
        leaf = parts[-1] if parts else ""
        prefix = text[: len(text) - len(leaf)]
        if leaf.startswith("'") and leaf.endswith("'"):
            leaf = leaf[1:-1]
        return prefix, leaf

    def variable_key(self, name: str) -> str | None:
        """Key of the console variable called ``name`` (any case)."""
        variables = self.variables
        if dict.__contains__(variables, name) and _is_variable(dict.__getitem__(variables, name)):
            return name
        key = name.casefold()
        for existing, value in variables.items():
            if existing.casefold() == key and not existing.startswith("__") and _is_variable(value):
                return existing
        return None

    def get_variable(self, name: str):
        key = self.variable_key(name)
        return None if key is None else dict.__getitem__(self.variables, key)

    def set_variable(self, name: str, value, *, folder_id: str | None = None) -> None:
        from pyathina.wave_console import _RESERVED

        if name.casefold() not in SYMBOLS and self.find_wave(
            name, folder_id or self.current_folder(), alias=False
        ) is not None:
            raise IgorError(f"'{name}' is a wave; a variable cannot have the same name")
        if name in _RESERVED or name.casefold() in self.console._helpers:
            raise IgorError(f"'{name}' is an athina name; use another variable name")
        if name.casefold() in RESERVED_SYMBOLS:
            raise IgorError(f"{name} is a built-in Igor function (scaled or point index); use another name")
        key = self.variable_key(name) or name
        if isinstance(value, str):
            stored = value
        elif isinstance(value, (complex, np.complexfloating)):
            stored = complex(value)
        else:
            stored = float(value)
        dict.__setitem__(self.variables, key, stored)

    def variable_names(self) -> tuple[list[str], list[str]]:
        """(numeric variables, string variables) of the console."""
        from pyathina.wave_console import _RESERVED

        numeric: list[str] = []
        strings: list[str] = []
        for key, value in self.variables.items():
            if key.startswith("_") or key in _RESERVED:
                continue
            if isinstance(value, str):
                strings.append(key)
            elif is_number(value):
                numeric.append(key)
        return numeric, strings

    def folder_listing(self, mode: int, folder_id: str | None = None, separator: str = "\r") -> str:
        """Igor's DataFolderDir text: FOLDERS, WAVES, VARIABLES, STRINGS."""
        folder = folder_id or self.current_folder()
        numeric, strings = self.variable_names()
        groups = (
            (1, "FOLDERS", [f.name for f in self.experiment.folders(folder)]),
            (2, "WAVES", [item.name for item in self.experiment.items(folder)]),
            (4, "VARIABLES", numeric),
            (8, "STRINGS", strings),
        )
        lines = []
        for bit, label, names in groups:
            if mode == -1 or mode & bit:
                lines.append(f"{label}:" + ",".join(_quote_name(n) for n in names) + ";")
        return separator.join(lines) + separator

    def wave_note(self, wave) -> str:
        """The wave note (the dataset note in athina), lines ending in \\r."""
        from pyathina.experiment import USER_NOTE_METADATA_KEY

        item = self.item_of(wave)
        metadata = item.metadata if item is not None else wave.attrs
        note = metadata.get(USER_NOTE_METADATA_KEY)
        if isinstance(note, dict):
            text = str(note.get("text", ""))
        elif note:
            text = str(note)
        else:
            igor = metadata.get("igor_wave", {})
            text = str(igor.get("note", "")) if isinstance(igor, dict) else ""
        return text.replace("\r\n", "\n").replace("\n", "\r")

    def read(self, item: ExperimentItem):
        """The wave of an item for reading (no copy; never changed in place)."""
        from pyathina.wave_console import Wave

        live = self._live.get(item.item_id)
        if live is not None:
            return live
        if self.held and any(item is of for of, _read, _store in self.held):
            self.store_held()  # this one is made from an earlier result of the operation
        wave = self._reads.get(item.item_id)
        if wave is None:
            data = item.full_stack.data_array if item.full_stack is not None else item.profile
            wave = Wave(data, name=item.name, item_id=item.item_id)
            self._reads[item.item_id] = wave
        if item.item_id not in self.console._accessed:
            self.console._accessed.append(item.item_id)
        return wave

    def item_of(self, wave) -> ExperimentItem | None:
        item_id = getattr(wave, "item_id", None)
        return self.experiment.get(item_id) if item_id else None

    def resolve(self, node: Node, ctx: Ctx):
        """What a name node refers to: ("wave", item), ("var", key),
        ("new", folder_id, name)."""
        if isinstance(node, Dollar):
            text = self.eval(node.expr, ctx)
            if not isinstance(text, str):
                raise IgorError("$ needs a string expression")
            if not text:
                raise IgorError("$ got an empty name")
            folder, leaf = self.split_target(text, ctx.folder_id)
            item = self.find_wave(leaf, folder, alias=False)
            return ("wave", item) if item is not None else ("new", folder, leaf)
        if isinstance(node, Ref):
            if node.literal:
                folder, leaf = self.ref_location(node, ctx.folder_id)
                item = self.find_wave(leaf, folder, alias=False)
                return ("wave", item) if item is not None else ("new", folder, leaf)
            return self._resolve_name(node.name, node.folder, quoted=node.quoted, ctx=ctx)
        if isinstance(node, Group):
            return self.resolve(node.expr, ctx)
        raise IgorError("expected a wave or variable name")

    def resolve_wave(self, node: Node, ctx: Ctx):
        """:meth:`resolve` where only a wave can be meant (``WaveStats s``,
        ``numpnts(s)``): also a wave called x, y, z, t, p, q, r or s."""
        item = self.wave_behind_symbol(node, ctx.folder_id)
        return ("wave", item) if item is not None else self.resolve(node, ctx)

    def _resolve_name(self, name: str, prefix: str, *, quoted: bool, ctx: Ctx):
        folder = self.folder_from_path(prefix, ctx.folder_id) if prefix else ctx.folder_id
        if not prefix and not quoted:
            if name.casefold() in RESERVED_SYMBOLS:
                return ("new", folder, name)
            key = self.variable_key(name)
            if key is not None:
                return ("var", key)
            if name.casefold() in SYMBOLS:
                return ("new", folder, name)
        item = self.find_wave(name, folder, alias=not quoted)
        if item is not None:
            return ("wave", item)
        return ("new", folder, name)

    # -- expressions ---------------------------------------------------------
    def eval(self, node: Node, ctx: Ctx):
        if isinstance(node, Num):
            return node.value
        if isinstance(node, Str):
            return node.value
        if isinstance(node, Group):
            return self.eval(node.expr, ctx)
        if isinstance(node, Ref):
            return self.lookup(node, ctx)
        if isinstance(node, Dollar):
            kind = self.resolve(node, ctx)
            if kind[0] == "wave":
                return self.read(kind[1])
            if kind[0] == "var":
                return dict.__getitem__(self.variables, kind[1])
            raise IgorError(f"no wave or variable named '{kind[2]}'")
        if isinstance(node, Unary):
            return self.unary(node, ctx)
        if isinstance(node, Binary):
            return self.binary(node, ctx)
        if isinstance(node, Ternary):
            return self.ternary(node, ctx)
        if isinstance(node, Index):
            return self.eval_index(node, ctx)
        if isinstance(node, ListLit):
            raise IgorError("a {list} of values can only be assigned to a wave")
        raise IgorError(f"cannot evaluate {type(node).__name__}")

    def lookup(self, node: Ref, ctx: Ctx):
        if node.literal:
            folder, name = self.ref_location(node, ctx.folder_id)
            item = self.find_wave(name, folder, alias=False)
            if item is None:
                raise IgorError(f"no wave named '{name}' in {self.folder_text(folder)}")
            return self.read(item)
        name = node.name
        key = name.casefold()
        if not node.quoted and not node.folder:
            if key in SYMBOLS:
                value = self.symbol(key, ctx)
                if value is not None:
                    return value
                if key in RESERVED_SYMBOLS:
                    raise self.not_found(node, ctx.folder_id, _symbol_message(name))
            variable = self.variable_key(name)
            if variable is not None:
                return dict.__getitem__(self.variables, variable)
            if key in SYMBOLS:
                raise self.not_found(node, ctx.folder_id, _symbol_message(name))
        memo_key = (name, node.folder, node.quoted, ctx.folder_id)
        item = self._names.get(memo_key)
        if item is None:
            folder = self.folder_from_path(node.folder, ctx.folder_id) if node.folder else ctx.folder_id
            item = self.find_wave(name, folder, alias=not node.quoted)
            if item is not None:
                self._names[memo_key] = item
        if item is not None:
            return self.read(item)
        folder = self.folder_from_path(node.folder, ctx.folder_id) if node.folder else ctx.folder_id
        if node.quoted or node.folder:
            raise IgorError(f"no wave named '{name}' in {self.folder_text(folder)}")
        function = self.functions.get(key)
        if function is not None and function.params == "":
            return as_float(function.impl(FnCall(self, ctx)))
        if key in ("k" + str(n) for n in range(20)):
            return 0.0
        python = self._python_name(name)
        if python is not _MISSING:
            return python
        if function is not None:
            raise IgorError(f"{function.name} is a function: use {function.name}(...)")
        raise IgorError(f"unknown name or symbol '{name}'")

    def _python_name(self, name: str):
        variables = self.variables
        if dict.__contains__(variables, name):
            value = dict.__getitem__(variables, name)
            if value is not self.console.later_commands.get(name, _MISSING):  # (Load, Drift: Python's)
                return value
        helper = self.console._helpers.get(name.casefold())
        if helper is not None:
            return helper
        return _MISSING

    def symbol(self, key: str, ctx: Ctx):
        """``p q r s x y z t`` in a wave assignment (``None`` elsewhere)."""
        dest = ctx.dest
        if dest is None:
            if key in STORABLE_SYMBOLS:
                return None  # a variable called x or p, if any
            return None
        if key in ("t", "s") and dest.dims.ndims < 4:
            # No chunks: 0, unless a variable has the name.
            if self.variable_key(key) is not None:
                return None
            return 0.0 if key == "t" else 0
        return dest.grids[key]

    # -- numbers -------------------------------------------------------------------
    def numeric(self, value, ctx: Ctx, what: str = "a number"):
        """A value as a number or array; waves give their values at the
        destination's points."""
        from pyathina.wave_console import Wave

        if isinstance(value, Wave):
            if ctx.dest is None:
                self._templates.append(value)
            return _double(self.point_values(value, ctx))
        if isinstance(value, (bool, np.bool_)):
            return float(value)
        if is_number(value):
            return _double(value)
        if isinstance(value, np.ndarray):
            if value.dtype == np.bool_:
                return value.astype(np.float64)
            if not (np.issubdtype(value.dtype, np.number)):
                raise IgorError(f"expected {what}")
            return _double(value)
        if isinstance(value, xr.DataArray):
            return _double(np.asarray(value.values))
        if isinstance(value, str):
            raise IgorError(f"expected {what}, got a string")
        raise IgorError(f"expected {what}, got {type(value).__name__}")

    def point_values(self, wave, ctx: Ctx):
        """``wave`` as ``wave[p][q][r]`` for the destination's points."""
        values = np.asarray(wave.values)
        dest = ctx.dest
        if dest is None:
            return values
        if dest.full and values.shape == dest.shape:
            return values
        dims = dims_of(wave)
        index: list = []
        for axis in range(values.ndim):
            dim = dims.dim_of_axis(axis)
            if dim is None:
                index.append(0)
                continue
            grid = dest.grids["pqrs"[dim]] if dim < 4 else 0
            index.append(self._clip(grid, values.shape[axis], wave.name))
        return values[tuple(index)]

    def _clip(self, index, size: int, name: str):
        array = np.asarray(index)
        if array.size and (array.min() < 0 or array.max() > size - 1):
            self._out_of_range.append(name or "wave")
            array = np.clip(array, 0, max(size - 1, 0))
        return array

    def unary(self, node: Unary, ctx: Ctx):
        value = self.numeric(self.eval(node.operand, ctx), ctx)
        op = node.op
        with np.errstate(all="ignore"):
            if op == "-":
                return as_float(np.negative(value))
            if op == "+":
                return value
            if op == "!":
                return as_float((np.asarray(value) == 0).astype(np.float64))
            if op in ("~", "%~"):
                return as_float(np.invert(_to_int(value)).astype(np.float64))
        raise IgorError(f"unknown operator {op}")

    def binary(self, node: Binary, ctx: Ctx):
        op = node.op
        if op in ("&&", "||"):
            return self.logical(node, ctx)
        left = self.eval(node.left, ctx)
        right = self.eval(node.right, ctx)
        if isinstance(left, str) or isinstance(right, str):
            return self.string_binary(op, left, right)
        a = self.numeric(left, ctx)
        b = self.numeric(right, ctx)
        with np.errstate(all="ignore"):
            if op == "+":
                return as_float(np.add(a, b))
            if op == "-":
                return as_float(np.subtract(a, b))
            if op == "*":
                return as_float(np.multiply(a, b))
            if op == "/":
                return as_float(np.true_divide(a, b))
            if op == "^":
                return as_float(_power(a, b))
            if op in ("==", "!=", ">", "<", ">=", "<="):
                result = {
                    "==": np.equal, "!=": np.not_equal, ">": np.greater,
                    "<": np.less, ">=": np.greater_equal, "<=": np.less_equal,
                }[op](a, b)
                return as_float(np.asarray(result, dtype=np.float64))
            if op in ("&", "%&"):
                return as_float(np.bitwise_and(_to_int(a), _to_int(b)).astype(np.float64))
            if op in ("|", "%|"):
                return as_float(np.bitwise_or(_to_int(a), _to_int(b)).astype(np.float64))
            if op == "%^":
                return as_float(np.bitwise_xor(_to_int(a), _to_int(b)).astype(np.float64))
            if op == "<<":
                return as_float(np.left_shift(_to_int(a), _to_int(b)).astype(np.float64))
            if op == ">>":
                return as_float(np.right_shift(_to_int(a), _to_int(b)).astype(np.float64))
        raise IgorError(f"unknown operator {op}")

    def string_binary(self, op: str, left, right):
        if not (isinstance(left, str) and isinstance(right, str)):
            raise IgorError(f"cannot combine a string and a number with {op}")
        if op == "+":
            return left + right
        if op in ("==", "!="):
            equal = left == right
            return float(equal if op == "==" else not equal)
        raise IgorError(f"the {op} operator does not work on strings")

    def logical(self, node: Binary, ctx: Ctx):
        left = self.numeric(self.eval(node.left, ctx), ctx)
        if np.ndim(left) == 0:
            truth = bool(left != 0)
            if node.op == "&&" and not truth:
                return 0.0
            if node.op == "||" and truth:
                return 1.0
            right = self.numeric(self.eval(node.right, ctx), ctx)
            if np.ndim(right) == 0:
                return float(right != 0)
            return (np.asarray(right) != 0).astype(np.float64)
        right = self.numeric(self.eval(node.right, ctx), ctx)
        a = np.asarray(left) != 0
        b = np.asarray(right) != 0
        result = np.logical_and(a, b) if node.op == "&&" else np.logical_or(a, b)
        return result.astype(np.float64)

    def ternary(self, node: Ternary, ctx: Ctx):
        condition = self.eval(node.cond, ctx)
        test = self.numeric(condition, ctx)
        if np.ndim(test) == 0:
            chosen = node.first if test != 0 else node.second
            return self.eval(chosen, ctx)
        first = self.eval(node.first, ctx)
        second = self.eval(node.second, ctx)
        if isinstance(first, str) or isinstance(second, str):
            raise IgorError("? : with a varying condition needs numeric values")
        a = self.numeric(first, ctx)
        b = self.numeric(second, ctx)
        with np.errstate(all="ignore"):
            return np.where(np.asarray(test) != 0, a, b)

    # -- indexing and calls ---------------------------------------------------
    def eval_index(self, node: Index, ctx: Ctx):
        chain: list[Index] = []
        base: Node = node
        while isinstance(base, Index):
            chain.append(base)
            base = base.base
        chain.reverse()
        position = 0
        value = _MISSING
        # name(...) is a function call unless the name is a wave.
        if isinstance(base, Ref) and chain and chain[0].kind == "(" and not base.quoted and not base.folder:
            function = self.functions.get(base.name.casefold())
            if function is not None:
                value = self.call_function(function, chain[0].spans, ctx)
                position = 1
            elif self.find_wave(base.name, ctx.folder_id) is None and self.variable_key(base.name) is None:
                target = self._python_name(base.name)
                if target is _MISSING:
                    raise IgorError(f"unknown function '{base.name}'")
                value = self.call_python(target, chain[0].spans, ctx)
                position = 1
        if value is _MISSING:
            value = self.eval(base, ctx)
        while position < len(chain):
            suffix = chain[position]
            if suffix.kind == ".":
                try:
                    value = getattr(_lent(value), suffix.attr)
                except AttributeError as error:
                    raise IgorError(f"no attribute '{suffix.attr}'") from error
                position += 1
                if position < len(chain) and chain[position].kind == "(" and callable(value):
                    value = self.call_python(value, chain[position].spans, ctx)
                    position += 1
                continue
            from pyathina.wave_console import Wave

            if isinstance(value, Wave):
                end = position
                while end < len(chain) and chain[end].kind in ("[", "("):
                    end += 1
                value = self.index_wave(value, chain[position:end], ctx)
                position = end
                continue
            if isinstance(value, str) and suffix.kind == "[":
                value = self.index_string(value, suffix.spans, ctx)
                position += 1
                continue
            if callable(value) and suffix.kind == "(":
                value = self.call_python(value, suffix.spans, ctx)
                position += 1
                continue
            if isinstance(value, np.ndarray) and suffix.kind == "[":
                value = self.index_array(value, chain[position:], ctx)
                position = len(chain)
                continue
            if isinstance(value, (list, tuple)) and suffix.kind == "[" and not suffix.spans[0].is_range:
                value = value[int(self.number(suffix.spans[0].start, ctx))]
                position += 1
                continue
            raise IgorError("cannot index this value")
        return value

    def index_wave(self, wave, suffixes: list[Index], ctx: Ctx):
        """``w[i][j](z)``: values at points (rows first) or scaled values."""
        dims = dims_of(wave)
        specs: list[tuple[str, Span]] = []
        for suffix in suffixes:
            spans = suffix.spans
            if suffix.kind == "(" and len(spans) == 2 and not spans[0].is_range:
                spans = [Span(start=spans[0].start, end=spans[1].start, is_range=True)]
            if len(spans) != 1:
                raise IgorError("use one pair of brackets or parentheses per dimension: w[i][j]")
            specs.append((suffix.kind, spans[0]))
        if any(span.is_range or span.empty for _, span in specs):
            if ctx.dest is not None:
                raise IgorError(
                    "a range or [] works only on the left side of a wave assignment"
                )
            return self.slice_wave(wave, specs, ctx)
        positions = []
        for dim, (kind, span) in enumerate(specs):
            if dim >= dims.ndims:
                extra = self.numeric(self.eval(span.start, ctx), ctx)
                if np.any(np.asarray(extra) != 0):
                    self._out_of_range.append(wave.name)
                continue
            value = self.numeric(self.eval(span.start, ctx), ctx)
            positions.append(dims.to_index(dim, value) if kind == "(" else value)
        values = np.asarray(wave.values)
        if all(isinstance(v, (int, float, np.integer, np.floating)) for v in positions):
            return self._index_scalar(wave, values, dims, [float(v) for v in positions])
        if dims.ndims == 1:
            position = np.asarray(positions[0], dtype=np.float64) if positions else np.float64(0)
            size = values.shape[0]
            if size == 0:
                raise IgorError(f"wave '{wave.name}' has no points")
            if np.any((position < 0) | (position > size - 1)):
                self._out_of_range.append(wave.name)
            if np.all(position == np.floor(position)):
                return as_float(values[np.clip(position, 0, size - 1).astype(np.int64)])
            return as_float(np.interp(position, np.arange(size, dtype=np.float64), _double(values)))
        index: list = []
        missing = None
        for axis in range(values.ndim):
            dim = dims.dim_of_axis(axis)
            if dim is None:
                index.append(0)
                continue
            position = np.asarray(positions[dim] if dim < len(positions) else 0, dtype=np.float64)
            nan = np.isnan(position)
            if nan.any():
                # A NaN index reads NaN, as in 1D waves (numpy would make it point 0).
                missing = nan if missing is None else missing | nan
                position = np.where(nan, 0.0, position)
            # Clip before the integer cast: INF would wrap around on some computers.
            rounded = self._clip(np.floor(position + 0.5), values.shape[axis], wave.name)
            index.append(np.asarray(rounded).astype(np.int64))
        result = values[tuple(index)]
        if missing is not None:
            result = np.where(missing, np.nan, result)
        return as_float(result)

    def _index_scalar(self, wave, values: np.ndarray, dims: Dims, positions: list[float]):
        """``w[i][j]`` with single numbers (point-by-point evaluation)."""
        if any(math.isnan(position) for position in positions):
            return math.nan  # a NaN index reads NaN, as with a wave of indices
        if dims.ndims == 1:
            size = values.shape[0]
            if size == 0:
                raise IgorError(f"wave '{wave.name}' has no points")
            position = positions[0] if positions else 0.0
            if position < 0 or position > size - 1:
                self._out_of_range.append(wave.name)
                position = min(max(position, 0.0), size - 1.0)
            low = int(math.floor(position))
            fraction = position - low
            if fraction == 0.0:
                return as_float(values[low])
            return _double(values[low]) * (1.0 - fraction) + _double(values[min(low + 1, size - 1)]) * fraction
        index = []
        for axis in range(values.ndim):
            dim = dims.dim_of_axis(axis)
            if dim is None:
                index.append(0)
                continue
            point = float(np.floor((positions[dim] if dim < len(positions) else 0.0) + 0.5))
            size = values.shape[axis]
            if point < 0 or point > size - 1:
                self._out_of_range.append(wave.name)
                point = min(max(point, 0.0), size - 1.0)
            index.append(int(point))
        return as_float(values[tuple(index)])

    def slice_wave(self, wave, specs, ctx: Ctx):
        """``w[][][3]`` outside a wave assignment: a new wave (athina
        extension; Igor uses Duplicate/R), as Duplicate/R makes it."""
        from pyathina.igor_operations import _select
        from pyathina.wave_console import Wave

        part = Wave(_select(self, FnCall(self, ctx), wave._own(), specs, name=wave.name), name=wave.name)
        # Its points in the wave, for Print: w[10,12] printed as w[0]= {…}.
        dims = dims_of(wave)
        spans = [*specs[: dims.ndims], *[("[", Span(empty=True))] * (dims.ndims - len(specs))]
        part.__dict__["_points"] = [
            self.span_vector(span, kind, dims, dim, ctx, name=wave.name) for dim, (kind, span) in enumerate(spans)
        ]
        return part

    def index_array(self, values: np.ndarray, suffixes, ctx: Ctx):
        index = []
        for suffix in suffixes:
            if suffix.kind != "[" or len(suffix.spans) != 1 or suffix.spans[0].is_range:
                raise IgorError("cannot index this value")
            index.append(int(self.number(suffix.spans[0].start, ctx)))
        return as_float(values[tuple(index)])

    def index_string(self, text: str, spans, ctx: Ctx) -> str:
        span = spans[0]
        n = len(text)
        if span.empty:
            return text
        start = self.number(span.start, ctx) if span.start not in (None, STAR) else 0
        if not span.is_range:
            # Out of range is an empty string, INF and NaN too.
            return text[int(start)] if -1 < start < n else ""
        end = n - 1 if span.end in (None, STAR) else self.number(span.end, ctx)
        first = max(0, int(start)) if np.isfinite(start) else (0 if start < 0 else n)
        last = min(n - 1, int(end)) if np.isfinite(end) else (n - 1 if end > 0 else -1)
        return text[first : last + 1] if first <= last else ""

    def number(self, node, ctx: Ctx) -> float:
        value = self.numeric(self.eval(node, ctx), ctx)
        if np.ndim(value) != 0:
            raise IgorError("expected a single number")
        return as_float(value)

    def string(self, node, ctx: Ctx) -> str:
        value = self.eval(node, ctx)
        if not isinstance(value, str):
            raise IgorError("expected a string expression")
        return value

    def call_function(self, function: Function, spans: list[Span], ctx: Ctx):
        args = [] if (len(spans) == 1 and spans[0].empty) else [span.start for span in spans]
        if any(arg is None or arg is STAR for arg in args):
            raise IgorError(f"{function.name}: missing parameter")
        kinds = function.kinds()
        values: list = []
        for index, arg in enumerate(args):
            if index < len(kinds):
                kind = kinds[index][0]
            elif kinds and kinds[-1][2]:
                kind = kinds[-1][0]
            else:
                raise IgorError(f"{function.name}: too many parameters")
            values.append(self.argument(kind, arg, ctx, function.name))
        required = sum(1 for _, optional, _ in kinds if not optional)
        if len(values) < required:
            raise IgorError(f"{function.name}: expected {required} parameter(s)")
        try:
            result = function.impl(FnCall(self, ctx), *values)
        except (ComplexWarning, TypeError) as error:
            # numpy has no loop for complex numbers, or would drop a part.
            if not any(np.iscomplexobj(value) for value in values):
                raise
            raise _real_only(function.name) from error
        return as_float(result)

    def argument(self, kind: str, node: Node, ctx: Ctx, where: str):
        from pyathina.wave_console import Wave

        if kind == "w":
            return self.wave_argument(node, ctx, where)
        if kind == "r":
            # An unevaluated name: the function resolves it (WaveExists).
            return node
        known = len(self._templates)
        value = self.eval(node, ctx)
        if kind == "a":
            # MatrixOp: turned, cut or multiplied, the result does not have
            # the rows and columns of the waves in here.
            del self._templates[known:]
        elif kind == "e" and isinstance(value, Wave):
            self._templates.append(value)
        elif kind == "n":
            return self.numeric(value, ctx)
        if kind == "s":
            if not isinstance(value, str):
                raise IgorError(f"{where}: expected a string")
            return value
        return value

    def wave_argument(self, node: Node, ctx: Ctx, where: str = ""):
        from pyathina.wave_console import Wave

        if isinstance(node, (Ref, Dollar)):
            kind = self.resolve_wave(node, ctx)
            if kind[0] == "wave":
                return self.read(kind[1])
            value = self.eval(node, ctx)
        else:
            value = self.eval(node, ctx)
        if isinstance(value, Wave):
            return value
        raise IgorError(f"{where + ': ' if where else ''}expected a wave name")

    def call_python(self, target, spans: list[Span], ctx: Ctx):
        args = [] if (len(spans) == 1 and spans[0].empty) else [span.start for span in spans]
        values = []
        for arg in args:
            if arg is None or arg is STAR:
                raise IgorError("missing parameter")
            values.append(_lent(self.eval(arg, ctx)))
        try:
            try:
                result = target(*values)
            except ValueError as error:
                # Some of scikit-image take only values they could write to,
                # and a function may work in place on np.asarray(w): these
                # get a copy.
                copies = [_copy_of_lent(value) for value in values]
                if "read-only" not in str(error) or all(copy is value for copy, value in zip(copies, values)):
                    raise
                result = target(*copies)
        except IgorError:
            raise
        except Exception as error:  # an athina helper or Python function failed
            raise IgorError(f"{getattr(target, '__name__', 'call')}: {error}") from error
        return as_float(result) if not isinstance(result, (list, tuple, dict)) else result

    # -- assignments ---------------------------------------------------------
    def assign(self, statement: Assign, ctx: Ctx) -> None:
        if statement.op == ":=":
            raise IgorError("dependency formulas (:=) are not supported in athina; use =")
        target = statement.target
        suffixes: list[Index] = []
        base = target
        while isinstance(base, Index):
            suffixes.append(base)
            base = base.base
        suffixes.reverse()
        if isinstance(base, Ref) and not base.quoted and not base.folder:
            if base.name.casefold() in RESERVED_SYMBOLS:
                raise IgorError(_symbol_is_no_wave(base.name))
        resolved = self.resolve(base, ctx)
        kind = resolved[0]
        if kind == "wave":
            self.assign_wave(resolved[1], suffixes, statement, ctx)
            return
        if kind == "var":
            self.assign_variable(resolved[1], suffixes, statement, ctx)
            return
        # A new name.
        folder_id, name = resolved[1], resolved[2]
        if suffixes:
            raise self.not_found(base, ctx.folder_id, f"no wave named '{name}'")
        value = self.eval(statement.value, ctx) if not isinstance(statement.value, ListLit) else None
        if isinstance(statement.value, ListLit):
            data = self.list_values(statement.value, ctx)
            self.create_wave(folder_id, name, self.new_data(data.shape[::-1], data.dtype, values=data))
            return
        if statement.op != "=":
            raise self.not_found(base, ctx.folder_id, f"no wave or variable named '{name}'")
        self.store_new(folder_id, name, value)

    def store_new(self, folder_id: str, name: str, value) -> None:
        """``name = value`` for a new name: a wave for array data
        (athina extension), else a variable."""
        from pyathina.wave_console import Wave, masked_as_nan

        if name.startswith("_"):
            dict.__setitem__(self.variables, name, value)
            return
        if isinstance(value, Wave) or (isinstance(value, np.ndarray) and value.ndim >= 1):
            if isinstance(value, Wave):
                data = value._own().copy(deep=True)
            else:
                array = np.array(masked_as_nan(value))
                if array.dtype == np.bool_:
                    array = array.astype(np.float64)
                waves = [*self._reads.values(), *self._templates]
                if waves and all(w.dtype in (np.float32, np.complex64) for w in waves):
                    array = _single(array)  # imported images do not double in size
                template = next((w for w in self._templates if w.shape == array.shape), None)
                data = template._own().copy(deep=True, data=array) if template is not None else array
            self.create_wave(folder_id, name, data)
            return
        if isinstance(value, xr.DataArray):
            self.create_wave(folder_id, name, value.copy(deep=True))
            return
        if isinstance(value, str) or is_number(value) or isinstance(value, (bool, np.bool_)):
            self.set_variable(name, value, folder_id=folder_id)
            return
        dict.__setitem__(self.variables, name, value)

    def assign_variable(self, key: str, suffixes, statement: Assign, ctx: Ctx) -> None:
        current = dict.__getitem__(self.variables, key)
        op = statement.op
        if isinstance(current, str):
            if op not in ("=", "+="):
                raise IgorError(f"{op} does not work on strings")
            value = self.eval(statement.value, ctx)
            if not isinstance(value, str):
                raise IgorError(f"'{key}' is a string variable; assign a string")
            if suffixes:
                if len(suffixes) != 1 or suffixes[0].kind != "[":
                    raise IgorError("string subranges use brackets: s[0,4] = \"text\"")
                value = self.string_subrange(current, suffixes[0].spans[0], value, ctx)
            elif op == "+=":
                value = current + value
            dict.__setitem__(self.variables, key, value)
            return
        if suffixes:
            raise IgorError(f"'{key}' is a variable, not a wave")
        value = self.eval(statement.value, ctx)
        if isinstance(value, str):
            raise IgorError(f"'{key}' is a numeric variable; assign a number")
        value = self.numeric(value, ctx)
        if np.ndim(value) != 0:
            raise IgorError(f"'{key}' is a variable; assign a single number")
        if op != "=":
            value = _combine(op, current, value)
        dict.__setitem__(self.variables, key, complex(value) if isinstance(value, complex) else float(value))

    def string_subrange(self, text: str, span: Span, value: str, ctx: Ctx) -> str:
        n = len(text)
        start = 0 if span.start in (None, STAR) else self.number(span.start, ctx)
        first = int(min(max(start, 0), n)) if np.isfinite(start) else (n if start > 0 else 0)
        if not span.is_range:
            return text[:first] + value + text[first:]
        end = n if span.end in (None, STAR) else self.number(span.end, ctx)
        last = int(min(max(end, 0), n)) if np.isfinite(end) else (n if end > 0 else 0)
        return text[:first] + value + text[last + 1 :] if last >= first else text[:first] + value + text[first:]

    # -- wave assignment ------------------------------------------------------
    def span_vector(self, span: Span, kind: str, dims: Dims, dim: int, ctx: Ctx, *, name: str):
        """Point numbers a subrange selects in one dimension."""
        size = dims.sizes[dim]
        if span.empty:
            return np.arange(size)

        def point(node, default):
            if node is None or node is STAR:
                return default
            value = self.number(node, ctx)
            if kind == "(":
                value = float(dims.to_index(dim, value))
            if np.isnan(value):
                # Not the first point: w[NaN] = 0 would quietly change it.
                raise IgorError(f"index out of range for wave '{name}' (point NaN, {size} points)")
            if not np.isfinite(value):
                return size - 1 if value > 0 else 0
            return int(math.floor(value + 0.5))

        if not span.is_range:
            index = point(span.start, size - 1 if span.start is STAR else 0)  # w[*]: the last one
            if index < 0 or index >= size:
                raise IgorError(f"index out of range for wave '{name}' (point {index:g}, {size} points)")
            return np.array([index])
        start = point(span.start, 0)
        end = point(span.end, size - 1)
        step = 1.0 if span.step in (None, STAR) else self.number(span.step, ctx)
        if not step >= 1:
            raise IgorError("the subrange increment must be positive")
        step = int(min(step, max(size, 1)))
        if start > end:
            start, end = end, start
        start = min(max(start, 0), size)
        end = max(min(end, size - 1), -1)
        return np.arange(start, end + 1, step)

    def destination(self, item: ExperimentItem, wave, specs, ctx: Ctx) -> Destination:
        dims = dims_of(wave)
        if len(specs) > dims.ndims:
            for kind, span in specs[dims.ndims:]:
                if span.empty or (not span.is_range and span.start is not None and self.number(span.start, ctx) == 0):
                    continue
                raise IgorError(f"'{wave.name}' has {dims.ndims} dimension(s)")
            specs = specs[: dims.ndims]
        vectors = []
        full = True
        for dim in range(dims.ndims):
            if dim < len(specs):
                kind, span = specs[dim]
                vector = self.span_vector(span, kind, dims, dim, ctx, name=wave.name)
                if not (span.empty or (span.is_range and vector.size == dims.sizes[dim] and span.step is None)):
                    full = False
            else:
                vector = np.arange(dims.sizes[dim])
            vectors.append(vector.astype(np.int64))
        dest = Destination(item, wave.name, dims, vectors, full)
        ndim = len(dims.shape)
        grids: dict[str, Any] = {}
        for dim in range(4):
            if dim < dims.ndims:
                axis = dims.axes[dim]
                shape = [1] * ndim
                shape[axis] = -1
                vector = vectors[dim]
                grids["pqrs"[dim]] = vector.reshape(shape)
                grids["xyzt"[dim]] = dims.to_scale(dim, vector).reshape(shape)
            else:
                grids["pqrs"[dim]] = np.int64(0)
                scale = 0.0
                if dim == 2 and ndim == 3:
                    z = np.asarray(wave._own().coords["z"].values) if "z" in wave._own().coords else np.array([0.0])
                    scale = float(z[0]) if z.size else 0.0
                grids["xyzt"[dim]] = np.float64(scale)
        dest.grids = grids
        region = []
        for axis in range(ndim):
            dim = dims.dim_of_axis(axis)
            region.append(1 if dim is None else len(vectors[dim]))
        dest.region_shape = tuple(region)
        return dest

    def assign_wave(self, item: ExperimentItem, suffixes: list[Index], statement: Assign, ctx: Ctx) -> None:
        wave = self.read(item)
        specs: list[tuple[str, Span]] = []
        for suffix in suffixes:
            if suffix.kind == ".":
                raise IgorError("cannot assign to an attribute")
            spans = suffix.spans
            if suffix.kind == "(" and len(spans) == 2 and not spans[0].is_range:
                spans = [Span(start=spans[0].start, end=spans[1].start, is_range=True)]
            if len(spans) != 1:
                raise IgorError("use one pair of brackets per dimension: w[i][j]")
            specs.append((suffix.kind, spans[0]))
        value_node = statement.value
        if len(specs) == 1 and specs[0][0] == "[" and not specs[0][1].is_range and not specs[0][1].empty:
            index_wave = self._maybe_index_wave(specs[0][1].start, ctx)
            if index_wave is not None:
                self.assign_index_wave(item, wave, index_wave, statement, ctx)
                return
        if isinstance(value_node, ListLit):
            self.assign_list(item, wave, specs, value_node, statement.op, ctx)
            return
        dest = self.destination(item, wave, specs, ctx)
        rhs = Ctx(item.parent_id, dest)
        values = np.asarray(wave.values)
        in_order = self._dims_in_order(value_node, item, rhs)
        if in_order:
            result_values = self.assign_sequential(item, wave, dest, statement, rhs, in_order)
        else:
            result = self.eval(value_node, rhs)
            if isinstance(result, str):
                raise IgorError(f"'{wave.name}' is a numeric wave; it cannot hold text")
            result = self.numeric(result, rhs)
            if statement.op != "=" or not dest.full:
                current = values[dest.numpy_index()] if not dest.full else values
                if statement.op != "=":
                    with np.errstate(all="ignore"):
                        result = _combine(statement.op, current, result)
            region_shape = dest.region_shape if not dest.full else values.shape
            try:
                block = np.broadcast_to(result, region_shape)
            except ValueError as error:
                raise IgorError(
                    f"the right side has shape {np.shape(result)}, the destination {region_shape}"
                ) from error
            block = cast_to(block, values.dtype)
            if dest.full:
                result_values = np.array(block)
            else:
                result_values = values.copy()
                result_values[dest.numpy_index()] = block
        self.write_values(item, result_values)

    def _maybe_index_wave(self, node, ctx: Ctx):
        from pyathina.wave_console import Wave

        if not isinstance(node, (Ref, Dollar)):
            return None
        if isinstance(node, Ref) and not node.quoted and not node.folder and node.name.casefold() in SYMBOLS:
            return None
        try:
            kind = self.resolve(node, ctx)
        except IgorError:
            return None
        if kind[0] == "wave":
            wave = self.read(kind[1])
            return wave if isinstance(wave, Wave) else None
        return None

    def assign_index_wave(self, item, wave, index_wave, statement: Assign, ctx: Ctx) -> None:
        """``dest[indexWave] = expr``: set the listed points (Igor 8)."""
        dims = dims_of(wave)
        values = np.asarray(wave.values)
        indices = np.asarray(index_wave.values)
        index_dims = dims_of(index_wave)
        # Igor wants valid point numbers; numpy would turn NaN into point 0
        # on Apple silicon, so check before the integer cast.
        if not np.all(np.isfinite(indices)):
            raise IgorError(f"the index wave '{index_wave.name}' has NaN or INF values")
        if index_dims.ndims == 1:
            rounded = round_away(indices).ravel()
            if np.any((rounded < 0) | (rounded >= values.size)):
                raise IgorError(f"index out of range for wave '{wave.name}'")
            linear = rounded.astype(np.int64)
            flat_positions = linear
            per_dim = []
            remaining = linear.copy()
            for dim in range(dims.ndims):
                per_dim.append(remaining % dims.sizes[dim])
                remaining //= dims.sizes[dim]
            symbols_from = [linear] + [np.zeros_like(linear)] * (dims.ndims - 1)
        else:
            # Igor index wave: one row per point, one column per dimension.
            table = round_away(_to_igor_array(indices, index_dims))
            columns = [table[:, dim] for dim in range(min(table.shape[1], dims.ndims))]
            for dim, column in enumerate(columns):
                if np.any((column < 0) | (column >= dims.sizes[dim])):
                    raise IgorError(f"index out of range for wave '{wave.name}'")
            per_dim = [column.astype(np.int64) for column in columns]
            while len(per_dim) < dims.ndims:
                per_dim.append(np.zeros(table.shape[0], dtype=np.int64))
            symbols_from = per_dim
            flat_positions = None
        count = len(per_dim[0])
        dest = Destination(item, wave.name, dims, [np.arange(count)], False)
        grids: dict[str, Any] = {}
        # Igor takes the wave as 1D with a 1D index wave: "q, r, s, y, z and
        # t return zero", not where the y axis starts.
        scaled = 1 if index_dims.ndims == 1 else dims.ndims
        for dim in range(4):
            vector = symbols_from[dim] if dim < len(symbols_from) else np.zeros(count, dtype=np.int64)
            grids["pqrs"[dim]] = vector
            grids["xyzt"[dim]] = dims.to_scale(dim, vector) if dim < scaled else np.zeros(count)
        dest.grids = grids
        dest.region_shape = (count,)
        rhs = Ctx(item.parent_id, dest)
        if isinstance(statement.value, ListLit):
            items = statement.value.items
            if len(items) != 1:
                raise IgorError("with an index wave, give the values as {valueWave}")
            result = np.asarray(self.wave_argument(items[0], ctx).values).ravel()
        else:
            result = self.numeric(self.eval(statement.value, rhs), rhs)
        numpy_index = []
        for axis in range(values.ndim):
            dim = dims.dim_of_axis(axis)
            numpy_index.append(np.zeros(count, dtype=np.int64) if dim is None else per_dim[dim])
        numpy_index = tuple(numpy_index)
        if statement.op != "=":
            # One listed point after the other: a point that is listed three
            # times is changed three times (counts[bin] += 1).
            changed = np.array(_double(values), dtype=np.result_type(_double(values), result))
            in_turn = {"+=": np.add, "-=": np.subtract, "*=": np.multiply, "/=": np.true_divide}[statement.op]
            with np.errstate(all="ignore"):
                in_turn.at(changed, numpy_index, np.broadcast_to(result, (count,)))
            result = changed[numpy_index]
        new_values = values.copy()
        new_values[numpy_index] = cast_to(np.broadcast_to(result, (count,)), values.dtype)
        self.write_values(item, new_values)

    def _dims_in_order(self, node: Node, item: ExperimentItem, ctx: Ctx) -> list[int]:
        """The dimensions in which the right side reads the destination at
        other points than the one it sets: 0 for ``w[p-1]``, 1 for
        ``w[p][q-1]``. Igor then sees values already set in this statement,
        so their points are set one after another. In the other dimensions a
        point reads only its own row, column, layer or chunk, and all are set
        at once, unless something reads the whole destination (``sum(w)``) or
        is Python: then every point is on its own (all dimensions)."""
        ndims = ctx.dest.dims.ndims
        shifted: set[int] = set()
        one_by_one = False

        def what(node, wave_only: bool = False) -> str:
            """"destination", "wave" (another), "var", "new" (no such name).
            ``wave_only``: a function's wave parameter, where s is the wave
            called s as the function itself reads it."""
            try:
                found = self.resolve_wave(node, ctx) if wave_only else self.resolve(node, ctx)
            except IgorError:
                return ""
            if found[0] == "wave" and found[1].item_id == item.item_id:
                return "destination"
            return found[0]

        def visit(current) -> None:
            nonlocal one_by_one
            if isinstance(current, Index):
                chain: list[Index] = []
                root: Node = current
                while isinstance(root, Index):
                    chain.insert(0, root)
                    root = root.base
                function = None
                if isinstance(root, Ref) and chain[0].kind == "(" and not root.quoted and not root.folder:
                    function = self.functions.get(root.name.casefold())
                if function is not None:
                    one_by_one |= any(
                        kind == "w" and what(span.start, wave_only=True) == "destination"
                        for (kind, _, _), span in zip(function.kinds(), chain[0].spans)
                    )
                elif what(root) == "new" or any(suffix.kind == "." for suffix in chain):
                    one_by_one = True
                elif what(root) == "destination":
                    elsewhere = _shifted_dims(chain, ndims)
                    shifted.update(elsewhere)
                    if elsewhere and self._reads_point_set_before(chain, elsewhere, ctx):
                        self._set_before_read.append(item.name)
                visit(root)
                for suffix in chain:
                    for span in suffix.spans:
                        visit(span.start)
                        visit(span.end)
                        visit(span.step)
            elif isinstance(current, Unary):
                visit(current.operand)
            elif isinstance(current, Binary):
                visit(current.left)
                visit(current.right)
            elif isinstance(current, Ternary):
                visit(current.cond)
                visit(current.first)
                visit(current.second)
            elif isinstance(current, (Group, Dollar)):
                visit(current.expr)

        visit(node)
        # Rows go point by point in a wave of up to SEQUENTIAL_LIMIT points, as
        # they always did: a value read between two points of a 1D wave can
        # differ in its last bit when many are read at once.
        one_by_one |= 0 in shifted and math.prod(ctx.dest.region_shape) <= SEQUENTIAL_LIMIT
        return list(range(ndims)) if shifted and one_by_one else sorted(shifted)

    def _reads_point_set_before(self, chain: list[Index], dims: set[int], ctx: Ctx) -> bool:
        """Whether ``w[p][q][0]`` reads, in the dimensions ``dims``, one point
        for all, which the assignment sets before others that read it:
        stack = stack[p][q][r]/stack[p][q][0] makes layer 0 equal to 1 and
        then divides the others by that."""
        dest = ctx.dest
        last = True
        for dim in dims:
            suffix = chain[dim] if dim < len(chain) else None  # left out: point 0
            start = suffix.spans[0].start if suffix is not None and len(suffix.spans) == 1 else None
            size = dest.dims.sizes[dim]
            if start is None:
                point = 0.0
            elif start is STAR:
                point = size - 1.0
            elif _goes_with_the_point(start):  # w[p-1], a running sum
                return False
            else:
                try:
                    point = float(self.numeric(self.eval(start, Ctx(ctx.folder_id)), ctx))
                except (IgorError, TypeError, ValueError):
                    return False
                if suffix.kind == "(":
                    point = float(dest.dims.to_index(dim, point))
            if point != point:  # NaN reads NaN
                return False
            point = round(min(max(point, 0.0), size - 1.0))
            set_here = dest.vectors[dim]
            if point not in set_here:
                return False
            last &= point == int(set_here[-1])
        return not last

    def assign_sequential(self, item, wave, dest: Destination, statement: Assign, rhs: Ctx, in_order: list[int]):
        """Reading values already set, in Igor's order: rows first, then
        columns, layers and chunks (Igor's own loop, used when the
        destination indexes itself). One step for each point of the
        dimensions ``in_order``, all points of the others at once."""
        from pyathina.wave_console import Wave

        dims = dest.dims
        steps = math.prod(len(dest.vectors[dim]) for dim in in_order)
        if steps > SEQUENTIAL_LIMIT:
            raise IgorError(
                f"the right side reads '{wave.name}' at other points, so they are set one after another, "
                f"as in Igor; {steps:,} steps are too many (at most {SEQUENTIAL_LIMIT:,}). To read the "
                "values it has now, use a copy (Duplicate)"
            )
        values = np.array(wave.values, copy=True)
        live = Wave(wave._own().copy(deep=False, data=values), name=wave.name, item_id=item.item_id)
        self._live[item.item_id] = live
        try:
            scales = {dim: dims.to_scale(dim, np.arange(dims.sizes[dim])) for dim in in_order}
            grids: dict[str, Any] = dict(dest.grids)
            position: list = [0] * values.ndim
            shape = [1] * values.ndim
            for dim in set(range(dims.ndims)) - set(in_order):
                position[dims.axes[dim]] = grids["pqrs"[dim]]
                shape[dims.axes[dim]] = len(dest.vectors[dim])
            step_ctx = Ctx(rhs.folder_id, Destination(item, wave.name, dims, dest.vectors, False, grids, tuple(shape)))
            integer = np.issubdtype(values.dtype, np.integer)
            slowest_first = in_order[::-1]
            for numbers in np.ndindex(*[len(dest.vectors[dim]) for dim in slowest_first]):
                for dim, number in zip(slowest_first, numbers):
                    index = int(dest.vectors[dim][number])
                    grids["pqrs"[dim]] = position[dims.axes[dim]] = index
                    grids["xyzt"[dim]] = float(scales[dim][index])
                result = self.numeric(self.eval(statement.value, step_ctx), step_ctx)
                if len(in_order) == dims.ndims and np.ndim(result) != 0:
                    result = np.asarray(result).ravel()[0]
                where = tuple(position)
                if statement.op != "=":
                    result = _combine(statement.op, values[where], result)
                if integer or isinstance(result, (complex, np.ndarray)):
                    result = cast_to(result, values.dtype)
                values[where] = result
        finally:
            self._live.pop(item.item_id, None)
        return values

    def assign_list(self, item, wave, specs, node: ListLit, op: str, ctx: Ctx) -> None:
        """``w = {1,2,3}`` (redimensions) and ``w[5] = {5,6,7}`` (sets,
        and adds rows or columns when needed)."""
        if op != "=":
            raise IgorError("lists of values work only with =")
        block = self.list_values(node, ctx)  # numpy order: (columns, rows) or (rows,)
        dims = dims_of(wave)
        values = np.asarray(wave.values)
        if not specs:
            data = cast_to(block if block.ndim == 1 else block[np.newaxis], values.dtype)
            self.replace_shape(item, wave, data)
            return
        block_igor = block.T if block.ndim == 2 else block  # Igor order (rows, columns)
        block_sizes = list(block_igor.shape) + [1] * 4
        starts, steps = [], []
        for dim in range(max(dims.ndims, block_igor.ndim, len(specs))):
            if dim < len(specs):
                kind, span = specs[dim]
                if span.empty:
                    starts.append(0)
                    steps.append(1)
                    continue
                start = 0 if span.start in (None, STAR) else self.number(span.start, ctx)
                if kind == "(" and dim < dims.ndims:
                    start = float(dims.to_index(dim, start))
                size = dims.sizes[dim] if dim < dims.ndims else 1
                if start == np.inf:
                    start = size - 1
                start = float(np.floor(start + 0.5))
                # A list adds points after the end, never before the start:
                # numpy counted a negative one from the end.
                if not start >= 0:
                    raise IgorError(f"index out of range for wave '{wave.name}' (point {start:g}, {size} points)")
                step = 1.0 if (not span.is_range or span.step in (None, STAR)) else self.number(span.step, ctx)
                if not step >= 1:
                    raise IgorError("the subrange increment must be positive")
                starts.append(int(start))
                steps.append(int(min(step, 2**53)))
            else:
                starts.append(0)
                steps.append(1)
        igor_sizes = list(dims.sizes)
        needed = []
        for dim in range(len(starts)):
            length = block_sizes[dim]
            last = starts[dim] + steps[dim] * (length - 1)
            current = igor_sizes[dim] if dim < len(igor_sizes) else 1
            needed.append(max(current, last + 1))
        igor_values = _to_igor_array(values, dims)
        if any(n != c for n, c in zip(needed, list(igor_values.shape) + [1] * len(needed))) or len(needed) > igor_values.ndim:
            check_wave_size(math.prod(needed), values.dtype.itemsize, along=sum(needed))
            grown = np.zeros(needed, dtype=values.dtype)
            grown[tuple(slice(0, s) for s in igor_values.shape)] = igor_values.reshape(
                igor_values.shape + (1,) * (len(needed) - igor_values.ndim)
            ) if len(needed) > igor_values.ndim else igor_values
            igor_values = grown
        else:
            igor_values = igor_values.copy()
        index = tuple(
            np.arange(starts[dim], starts[dim] + steps[dim] * block_sizes[dim], steps[dim])
            for dim in range(len(starts))
        )
        target_block = block_igor.reshape(tuple(block_sizes[: len(starts)]))
        igor_values[np.ix_(*index)] = cast_to(target_block, values.dtype)
        self.replace_shape(item, wave, _from_igor_array(igor_values))

    def list_values(self, node: ListLit, ctx: Ctx) -> np.ndarray:
        """``{1,2,3}`` → shape (3,); ``{{1,2,3},{4,5,6}}`` → (2, 3): one
        row of the result per Igor column. With a complex value among them
        the block is complex (it ended in Python's TypeError)."""
        rows = []
        nested = any(isinstance(item, ListLit) for item in node.items)
        if nested:
            for item in node.items:
                if not isinstance(item, ListLit):
                    raise IgorError("mixing values and {lists} in one list")
                rows.append([self.number(value, ctx) for value in item.items])
            width = max(len(row) for row in rows) if rows else 0
            data = np.zeros((len(rows), width), dtype=_list_dtype(value for row in rows for value in row))
            for index, row in enumerate(rows):
                data[index, : len(row)] = row
            return data
        values = [self.number(value, ctx) for value in node.items]
        return np.array(values, dtype=_list_dtype(values))

    # -- writing waves -----------------------------------------------------
    def hold(self, item: ExperimentItem | None, store: Callable[[], Any]) -> None:
        """Keep ``store`` for the end of the operation; ``item``: the dataset
        it changes, None for a new one. One that cannot be changed is refused
        now, before anything is stored."""
        if item is not None:
            self.session.check_changeable(item)
        self.held.append((item, list(self.console._accessed), store))

    def store_held(self) -> None:
        """Store what the operation has worked out, each with the waves read
        until then as its sources in the history."""
        held, self.held = self.held, None
        read = self.console._accessed
        try:
            for _item, sources, store in held:
                self.console._accessed = sources
                store()
        finally:
            self.console._accessed = read
            self.held = []

    def write_values(self, item: ExperimentItem, values: np.ndarray) -> None:
        """New values for an existing wave (same shape: scaling kept)."""
        self.console._replace(item, values)
        self._reads.pop(item.item_id, None)

    def replace_shape(self, item: ExperimentItem, wave, values: np.ndarray) -> None:
        """New values whose shape may differ; scaling start and delta kept."""
        data = resize_like(wave._own(), values)
        self.replace_data(item, data)

    def replace_data(self, item: ExperimentItem, data: xr.DataArray) -> ExperimentItem:
        """Replace an item's data (any shape); a profile becomes an image or
        the reverse by removing and adding it under the same name."""
        is_profile = item.profile is not None
        if (data.ndim == 1) == is_profile:
            self.console._replace(item, data)
            self._reads.pop(item.item_id, None)
            return self.experiment.get(item.item_id)
        folder_id, name = item.parent_id, item.name
        # Replaced by data of another kind (an image by a 1D wave): its
        # backup stays in the experiment, as before 1.42.7 (it was gone with
        # it, kept only in the console's Undo, and not saved).
        removed = self.session.remove(item, keep_backup=True)
        self.console._transaction.append(("remove", removed))
        self._reads.pop(item.item_id, None)
        return self.add_wave(folder_id, name, data)

    def add_wave(self, folder_id: str, name: str, data) -> ExperimentItem:
        new = self.session.add(
            data,
            name=name,
            kind="console",
            sources=self.console._sources(),
            operation="console",
            parameters=self.console._parameters(None, data),
            parent_id=folder_id,
        )
        self.console._transaction.append(("add", new.item_id))
        return new

    def check_wave_name(self, folder_id: str, name: str) -> None:
        if not name or not str(name).strip():
            raise IgorError("a wave needs a name")
        if self.variable_key(name) is not None and folder_id == self.current_folder():
            raise IgorError(f"'{name}' is a variable; a wave cannot have the same name")

    def prepare_wave(self, folder_id: str, name: str, data: xr.DataArray, value: Node | None, ctx: Ctx) -> xr.DataArray:
        """``data`` with the values of ``name = value``, not stored yet: when
        the expression fails, a wave of that name stays as it was. The name
        means the new wave until forget_prepared()."""
        from pyathina.wave_console import Wave

        self.check_wave_name(folder_id, name)
        item = ExperimentItem(f"prepared {len(self._pending)}", name, None, None, parent_id=folder_id)
        self._pending.insert(0, item)
        self._names.clear()
        self._live[item.item_id] = Wave(data, name=name, item_id=item.item_id)
        if value is not None:
            statement = Assign("", target=Ref(name), op="=", value=value)
            data = data.copy(deep=False, data=self.new_values(item, [], statement, ctx))
            self._live[item.item_id] = Wave(data, name=name, item_id=item.item_id)
        return data

    def forget_prepared(self) -> None:
        self._pending.clear()
        self._live.clear()

    def create_wave(
        self, folder_id: str, name: str, data, *, overwrite: bool = True, keep_note: bool = True
    ) -> ExperimentItem:
        """Make or overwrite the wave ``name`` in a folder (``keep_note``
        False: the note of an overwritten image goes with its data)."""
        from pyathina.experiment import USER_NOTE_METADATA_KEY

        self.check_wave_name(folder_id, name)
        existing = self.find_wave(name, folder_id, alias=False)
        if not isinstance(data, xr.DataArray):
            array = np.asarray(data)
            if array.ndim == 0 or array.ndim > 4:
                raise IgorError("a wave needs one to four dimensions")
            data = self.new_data(array.shape[::-1] if array.ndim > 1 else array.shape, array.dtype, values=array)
        if existing is not None:
            if not overwrite:
                raise IgorError(f"a wave named '{existing.name}' already exists (use /O to overwrite)")
            item = self.replace_data(existing, data)
            if not keep_note and USER_NOTE_METADATA_KEY not in data.attrs:
                # Experiment.update_stack puts the old note on data without one.
                if item.metadata.pop(USER_NOTE_METADATA_KEY, None) is not None:
                    self.session._notify_changed(item)
            return item
        return self.add_wave(folder_id, name, data)

    def new_data(self, igor_shape, dtype=np.float32, *, values=None) -> xr.DataArray:
        """A new wave's data: point scaling, blank units; ``igor_shape`` is
        (rows, columns, layers, chunks). ``values`` is in numpy order."""
        igor_shape = [int(n) for n in igor_shape]
        while len(igor_shape) > 1 and igor_shape[-1] == 0:
            igor_shape.pop()
        if any(n < 0 for n in igor_shape):
            raise IgorError("the number of points cannot be negative")
        if len(igor_shape) > 4:
            raise IgorError("athina waves have up to four dimensions (rows, columns, layers, chunks)")
        if len(igor_shape) == 4 and igor_shape[3] == 1:
            igor_shape.pop()  # one chunk: a 3D wave
        if len(igor_shape) == 4 and igor_shape[2] == 0:
            raise IgorError("a wave with chunks needs at least one layer")
        dtype = np.dtype(dtype)
        check_wave_size(math.prod(igor_shape), dtype.itemsize, along=sum(igor_shape))
        if len(igor_shape) == 1:
            shape = (igor_shape[0],)
            dims = ("x",)
        elif len(igor_shape) == 2:
            shape = (1, igor_shape[1], igor_shape[0])
            dims = ("z", "y", "x")
        elif len(igor_shape) == 3:
            shape = (igor_shape[2], igor_shape[1], igor_shape[0])
            dims = ("z", "y", "x")
        else:
            shape = (igor_shape[3], igor_shape[2], igor_shape[1], igor_shape[0])
            dims = ("t", "z", "y", "x")
        if values is None:
            array = np.zeros(shape, dtype=dtype)
        else:
            array = cast_to(np.asarray(values).reshape(shape), dtype)
        coords = {}
        for dim, size in zip(dims, shape):
            coords[dim] = xr.DataArray(
                np.arange(size, dtype=np.float64), dims=(dim,), attrs={"units": ""}
            )
        return xr.DataArray(array, dims=dims, coords=coords, attrs={})

    # -- printing ------------------------------------------------------------
    def print_values(self, values: list, *, digits: int = 6) -> None:
        from pyathina.wave_console import Wave

        line: list[str] = []
        for value in values:
            if isinstance(value, Wave):
                if line:
                    self.write("  " + "  ".join(line))
                    line = []
                for text in self.wave_lines(value, digits):
                    self.write(text)
                continue
            line.append(self.format_value(value, digits))
        if line:
            self.write("  " + "  ".join(line))

    def format_value(self, value, digits: int = 6) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (bool, np.bool_)):
            return format_number(float(value), digits)
        if is_number(value):
            return format_number(value, digits)
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return format_number(value.item(), digits)
            flat = value.ravel()
            shown = ",".join(format_number(v, digits) for v in flat[:1000])
            return "{" + shown + (",…" if flat.size > 1000 else "") + "}"
        if value is None:
            return ""
        return repr(value)

    def wave_lines(self, wave, digits: int = 6, limit: int = 100) -> list[str]:
        """Igor's ``Print wave`` form: ``  w[0]= {1,2,3}``, one line per
        column (and layer)."""
        dims = dims_of(wave)
        values = _to_igor_array(np.asarray(wave.values), dims)
        points = getattr(wave, "_points", None)  # of a part of a wave: which of its points
        if points is None:
            points = [range(size) for size in values.shape]
        values = values.reshape([len(part) for part in points])
        name = _quote_name(wave.name) if wave.name else "wave"
        lines: list[str] = []
        if values.ndim == 1:
            columns = [((), values)]
        elif values.ndim == 2:
            columns = [((c,), values[:, c]) for c in range(values.shape[1])]
        elif values.ndim == 3:
            columns = [
                ((c, layer), values[:, c, layer])
                for layer in range(values.shape[2])
                for c in range(values.shape[1])
            ]
        else:
            columns = [
                ((c, layer, chunk), values[:, c, layer, chunk])
                for chunk in range(values.shape[3])
                for layer in range(values.shape[2])
                for c in range(values.shape[1])
            ]
        for suffix, column in columns:
            tail = "".join(f"[{part[i]}]" for part, i in zip(points[1:], suffix))
            numbers = [format_number(v, digits) for v in column]
            start = 0
            while start < len(numbers) or (start == 0 and not numbers):
                prefix = f"  {name}[{points[0][start] if numbers else 0}]{tail}= {{"
                end = start
                width = len(prefix)
                while end < len(numbers) and (end == start or width + len(numbers[end]) + 2 <= 200):
                    width += len(numbers[end]) + 1
                    end += 1
                lines.append(prefix + ",".join(numbers[start:end]) + "}")
                if len(lines) >= limit:
                    lines.append("  (printed the first 100 lines)")
                    return lines
                if not numbers:
                    break
                start = end
        return lines


_MISSING = object()


# ------------------------------------------------------------------ helpers


# POSIX character classes of Igor's regular expressions (PCRE, ASCII), as
# ranges of code points.
_POSIX_CLASSES = {
    "alnum": ((0x30, 0x39), (0x41, 0x5A), (0x61, 0x7A)),
    "alpha": ((0x41, 0x5A), (0x61, 0x7A)),
    "ascii": ((0x00, 0x7F),),
    "blank": ((0x09, 0x09), (0x20, 0x20)),
    "cntrl": ((0x00, 0x1F), (0x7F, 0x7F)),
    "digit": ((0x30, 0x39),),
    "graph": ((0x21, 0x7E),),
    "lower": ((0x61, 0x7A),),
    "print": ((0x20, 0x7E),),
    "punct": ((0x21, 0x2F), (0x3A, 0x40), (0x5B, 0x60), (0x7B, 0x7E)),
    "space": ((0x09, 0x0D), (0x20, 0x20)),
    "upper": ((0x41, 0x5A),),
    "word": ((0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)),
    "xdigit": ((0x30, 0x39), (0x41, 0x46), (0x61, 0x66)),
}
_POSIX_CLASS = re.compile(r"\[:(\^?)([a-z]+):\]")


def _class_ranges(ranges, negated: bool) -> str:
    if negated:
        complement, start = [], 0
        for low, high in ranges:
            if low > start:
                complement.append((start, low - 1))
            start = high + 1
        complement.append((start, 0x10FFFF))
        ranges = complement
    return "".join(
        f"\\U{low:08x}" if low == high else f"\\U{low:08x}-\\U{high:08x}"
        for low, high in ranges
    )


def igor_regex(pattern: str) -> str:
    """An Igor regular expression (PCRE, as GrepString and SplitString take
    it) in the syntax of Python's re: POSIX classes such as [[:digit:]] and
    [[:^alpha:]], \\Q…\\E for literal text and (?<name>…) groups. Python
    reads [[:digit:]] as a set of the characters "[:digt" instead."""
    out: list[str] = []
    index, size = 0, len(pattern)
    while index < size:
        char = pattern[index]
        if char == "\\" and index + 1 < size:
            if pattern[index + 1] == "Q":
                end = pattern.find("\\E", index + 2)
                out.append(re.escape(pattern[index + 2 : end if end >= 0 else size]))
                index = end + 2 if end >= 0 else size
                continue
            out.append(pattern[index : index + 2])
            index += 2
            continue
        if pattern.startswith("(?<", index) and index + 3 < size and (pattern[index + 3].isalpha() or pattern[index + 3] == "_"):
            out.append("(?P<")
            index += 3
            continue
        if char != "[":
            out.append(char)
            index += 1
            continue
        position = index + 1
        body = ["["]
        if position < size and pattern[position] == "^":
            body.append("^")
            position += 1
        if position < size and pattern[position] == "]":
            body.append("\\]")  # a ] first in a set is the character
            position += 1
        while position < size and pattern[position] != "]":
            if pattern[position] == "\\" and position + 1 < size:
                body.append(pattern[position : position + 2])
                position += 2
                continue
            match = _POSIX_CLASS.match(pattern, position)
            if match and match.group(2) in _POSIX_CLASSES:
                body.append(_class_ranges(_POSIX_CLASSES[match.group(2)], bool(match.group(1))))
                position = match.end()
                continue
            body.append("\\[" if pattern[position] == "[" else pattern[position])
            position += 1
        if position >= size:
            out.append(pattern[index:])  # unclosed: re says so
            break
        body.append("]")
        out.append("".join(body))
        index = position + 1
    return "".join(out)


def _lent(value):
    """A wave for Python: the dataset's own values, not to be written to
    (Wave copies them at the first change). A function of the Python mode
    that changes its argument changed the dataset, with nothing to undo."""
    from pyathina.wave_console import Wave

    if not isinstance(value, Wave) or not value.values.flags.writeable:
        return value
    values = value.values.view()
    values.flags.writeable = False
    return Wave(value._own().copy(deep=False, data=values), name=value.name, item_id=value.item_id)


def _copy_of_lent(value):
    """A copy of read-only values, which a function may write to."""
    from pyathina.wave_console import Wave

    if isinstance(value, Wave) and not value.values.flags.writeable:
        return Wave(value._own().copy(deep=True), name=value.name, item_id=value.item_id)
    return value.copy() if isinstance(value, np.ndarray) and not value.flags.writeable else value


def _is_variable(value) -> bool:
    return isinstance(value, (str, int, float, complex, np.number)) and not isinstance(value, bool)


def _quote_name(name: str) -> str:
    import re

    return name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) else f"'{name}'"


def _split_path(text: str) -> list[str]:
    """Split an Igor path on ``:``, keeping 'quoted' parts; each extra
    ``:`` means the parent folder."""
    parts: list[str] = []
    current = ""
    quoted = False
    leading = True
    colons = 0
    for char in text:
        if char == "'" and (quoted or not current):  # inside a name (Tom's) it is a letter
            quoted = not quoted
            current += char
            leading = False
            continue
        if char == ":" and not quoted:
            if current:
                parts.append(current)
                current = ""
                colons = 0
            else:
                colons += 1
                if leading:
                    if colons > 1:
                        parts.append("..")
                else:
                    parts.append("..")
            continue
        current += char
        leading = False
    if current:
        parts.append(current)
    return parts


def _goes_with_the_point(node) -> bool:
    """Whether an index names the destination's point (p, q, x ...)."""
    if isinstance(node, Ref) and not node.quoted and not node.folder and node.name.casefold() in SYMBOLS:
        return True
    parts = node if isinstance(node, (list, tuple)) else vars(node).values() if isinstance(node, (Node, Span)) else ()
    return any(_goes_with_the_point(part) for part in parts)


def _shifted_dims(chain: list[Index], ndims: int) -> set[int]:
    """The dimensions in which ``w[…][…]`` is not the destination's own
    point (``w[p][q]``, ``w(x)(y)``); an index left out is point 0."""
    shifted = set(range(ndims))
    for dim, suffix in enumerate(chain[:ndims]):
        start = suffix.spans[0].start if len(suffix.spans) == 1 else None
        expected = ("pqrs" if suffix.kind == "[" else "xyzt")[dim]
        if isinstance(start, Ref) and start.name.casefold() == expected and not start.folder:
            shifted.discard(dim)
    return shifted


def _double(values):
    """Igor works expressions out in double precision (complex waves in
    complex double), whatever the number types of the waves in them: 8- and
    16-bit integers would wrap around, single precision over- and underflow."""
    if isinstance(values, (float, complex)):
        return values
    if np.ndim(values) == 0:
        return complex(values) if np.iscomplexobj(values) else float(values)
    return values.astype(np.complex128 if np.iscomplexobj(values) else np.float64, copy=False)


def _single(values: np.ndarray) -> np.ndarray:
    """Floating-point ``values`` in single precision, unless they are too large
    or too small for it (they would become INF or 0)."""
    if values.dtype.kind not in "fc":
        return values
    largest = np.max(np.abs(values), initial=0.0, where=np.isfinite(values))
    limits = np.finfo(np.float32)
    if largest and not limits.tiny <= largest <= limits.max:
        return values
    return values.astype(np.complex64 if np.iscomplexobj(values) else np.float32)


def _combine(op: str, current, value):
    if not isinstance(current, str):
        current = _double(current)
    with np.errstate(all="ignore"):
        if op == "+=":
            if isinstance(current, str):
                return current + value
            return np.add(current, value)
        if op == "-=":
            return np.subtract(current, value)
        if op == "*=":
            return np.multiply(current, value)
        if op == "/=":
            return np.true_divide(current, value)
    return value


def _power(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return np.power(a.astype(complex), b)
    return np.power(a.astype(np.float64, copy=False), b.astype(np.float64, copy=False))


def _to_int(value):
    """Bitwise operands: integers by truncation; NaN and INF count as 0."""
    array = np.asarray(value, dtype=np.float64)
    array = np.where(np.isfinite(array), np.trunc(array), 0.0)
    return array.astype(np.int64)


def _to_igor_array(values: np.ndarray, dims: Dims) -> np.ndarray:
    """numpy ((t,) z, y, x) values → Igor order (rows, columns[, layers[, chunks]])."""
    if values.ndim == 1:
        return values
    if values.ndim == 2:
        return values.T
    if values.ndim == 4:
        return values.transpose(3, 2, 1, 0)
    if dims.ndims == 2:
        return values[0].T
    return values.transpose(2, 1, 0)


def _from_igor_array(values: np.ndarray) -> np.ndarray:
    """Igor order (rows, columns[, layers[, chunks]]) → numpy order."""
    if values.ndim == 1:
        return values
    if values.ndim == 2:
        return values.T[np.newaxis]
    if values.ndim == 4:
        return values.transpose(3, 2, 1, 0)
    return values.transpose(2, 1, 0)


def resize_like(data: xr.DataArray, values: np.ndarray) -> xr.DataArray:
    """``values`` (numpy order) with ``data``'s scaling start, delta and
    units extended or cut to the new size (an uneven axis is cut, or goes on
    with its last step)."""
    values = np.asarray(values)
    if data.ndim == 1 and values.ndim > 1:
        # Its points are the rows, also where its axis has another name (the
        # "z" of a Z profile, the "distance" of a line profile).
        data = data.reset_coords(drop=True).rename({data.dims[0]: "x"})
    if values.ndim == 1:
        dims_names = (data.dims[0],) if data.ndim == 1 else ("x",)
    elif values.ndim == 3:
        dims_names = ("z", "y", "x")
    elif values.ndim == 4:
        dims_names = ("t", "z", "y", "x")
    else:
        raise IgorError("unexpected array shape")
    coords = {}
    for axis, (dim, size) in enumerate(zip(dims_names, values.shape)):
        attrs = {}
        offset, delta = 0.0, 1.0
        if dim in data.coords and data.coords[dim].ndim == 1:
            attrs = dict(data.coords[dim].attrs)
            existing = np.asarray(data.coords[dim].values, dtype=np.float64)
            if existing.size >= 2:
                offset, delta = float(existing[0]), float(existing[1] - existing[0])
                if size == 1:  # one point has no step of its own; Igor's waves keep it
                    attrs["delta"] = delta
            elif existing.size == 1:
                offset = float(existing[0])
                delta = float(attrs.get("delta", 1.0))
            if existing.size == size:
                coords[dim] = xr.DataArray(existing, dims=(dim,), attrs=attrs)
                continue
            if existing.size >= 3:
                old = Dims(data)
                number = old.dim_of_axis(data.dims.index(dim))
                if not old.uniform(number):
                    coords[dim] = xr.DataArray(old.to_scale(number, np.arange(size)), dims=(dim,), attrs=attrs)
                    continue
        coords[dim] = xr.DataArray(
            offset + delta * np.arange(size, dtype=np.float64), dims=(dim,), attrs=attrs
        )
    attrs = dict(data.attrs)
    if "z" in data.dims and "z" in dims_names and data.sizes["z"] != values.shape[dims_names.index("z")]:
        # Another number of layers: the names of the old ones are no use.
        attrs = rearrange_layers(
            attrs, None, n_images=data.sizes["z"], one_image=values.shape[dims_names.index("z")] == 1
        )
    return xr.DataArray(values, dims=dims_names, coords=coords, attrs=attrs, name=data.name)


# ------------------------------------------------------------ operations


class OpCursor:
    """Reads an operation's flags and parameters."""

    def __init__(self, runtime: IgorRuntime, statement: Operation, ctx: Ctx) -> None:
        self.runtime = runtime
        self.statement = statement
        self.ctx = ctx
        self.parser = Parser(statement.tokens, statement.text)
        self.name = statement.name

    # -- tokens -------------------------------------------------------------
    @property
    def tok(self):
        return self.parser.tok

    def at_end(self) -> bool:
        return self.parser.at_end()

    def accept(self, *ops: str) -> bool:
        return self.parser.accept(*ops) is not None

    def expect(self, op: str, what: str | None = None) -> None:
        if not self.accept(op):
            raise IgorError(f"{self.name}: expected {what or repr(op)}")

    def accept_word(self, *words: str) -> str | None:
        if self.tok.is_word(*[w.casefold() for w in words]):
            return self.parser.advance().text
        return None

    def word(self, what: str = "a keyword") -> str:
        if self.tok.kind != "name":
            raise IgorError(f"{self.name}: expected {what}")
        return self.parser.advance().text

    def end(self) -> None:
        if not self.at_end():
            raise IgorError(f"{self.name}: unexpected {self.tok.text!r}")

    # -- flags --------------------------------------------------------------
    def flags(self, *, of_wave: bool = False) -> "Flags":
        """The flags here. ``of_wave``: those after a wave (/X=xw /D=dest),
        where a comma that follows is the one before the next wave."""
        flags = Flags(self)
        while self.tok.is_op("/") and self.parser.peek().kind == "name":
            self.parser.advance()
            name = self.parser.advance().text.upper()
            value: Any = None
            if self.accept("="):
                value = self._flag_value()
            flags.values[name] = value
        if flags.values:
            if not of_wave:
                self.accept(",")
            self._refuse_unknown_flags(flags)
        return flags

    def _refuse_unknown_flags(self, flags: "Flags") -> None:
        """A flag the operation does not take stops it before it starts, as
        in Igor (a typo such as Make/Q would otherwise go unnoticed)."""
        from pyathina.igor_operations import FLAGS

        taken = FLAGS.get(self.name.casefold())
        if taken is None:
            return
        for name in flags.values:
            if name not in taken:
                listed = " ".join(f"/{flag}" for flag in sorted(taken)) or "none"
                raise IgorError(f"{self.name}: unknown flag /{name} (flags: {listed})")

    def _flag_value(self):
        parser = self.parser
        token = parser.tok
        if token.is_op("("):
            groups = []
            while parser.tok.is_op("("):
                parser.advance()
                groups.append(parser.spans(")"))
            return ("paren", groups)
        if token.is_op("["):
            groups = []
            while parser.tok.is_op("["):
                parser.advance()
                groups.append(parser.spans("]"))
            return ("bracket", groups)
        if token.is_op("{"):
            return ("list", parser.list_literal())
        if token.is_op("-", "+") and parser.peek().kind == "number":
            sign = -1.0 if parser.advance().text == "-" else 1.0
            return ("num", sign * parser.advance().value)
        if token.kind == "number":
            return ("num", parser.advance().value)
        if token.kind == "string":
            return ("str", parser.advance().value)
        if token.is_op("$", ":") or token.kind in ("name", "qname"):
            return ("name", parser.name_ref())
        if token.is_op("*"):
            parser.advance()
            return ("num", math.inf)
        raise IgorError(f"{self.name}: unexpected flag value {token.text!r}")

    # -- parameters ---------------------------------------------------------
    def expression(self) -> Node:
        if self.at_end() or self.tok.is_op(","):
            raise IgorError(f"{self.name}: expected a parameter")
        return self.parser.expression()

    def value(self):
        return self.runtime.eval(self.expression(), self.ctx)

    def number(self) -> float:
        return self.runtime.number(self.expression(), self.ctx)

    def string(self) -> str:
        value = self.value()
        if not isinstance(value, str):
            raise IgorError(f"{self.name}: expected a string")
        return value

    def name_node(self) -> Node:
        return self.parser.name_ref()

    def target(self, node: Node | None = None) -> tuple[str, str]:
        """(folder id, name) of a possibly new object."""
        node = node if node is not None else self.name_node()
        runtime = self.runtime
        if isinstance(node, Dollar):
            text = runtime.eval(node.expr, self.ctx)
            if not isinstance(text, str) or not text:
                raise IgorError(f"{self.name}: $ needs a non-empty string")
            return runtime.split_target(text, self.ctx.folder_id)
        if isinstance(node, Ref):
            return runtime.ref_location(node, self.ctx.folder_id)
        raise IgorError(f"{self.name}: expected a name")

    def wave(self, node: Node | None = None):
        """An existing wave parameter."""
        node = node if node is not None else self.name_node()
        kind = self.runtime.resolve_wave(node, self.ctx)
        if kind[0] != "wave":
            name = kind[2] if kind[0] == "new" else kind[1]
            raise IgorError(f"{self.name}: no wave named '{name}'")
        return kind[1]

    def waves(self) -> list:
        items = [self.wave()]
        while self.accept(","):
            items.append(self.wave())
        return items

    def folder(self) -> str:
        spec = self.parser.folder_spec()
        if isinstance(spec, Node):
            text = self.runtime.eval(spec.expr if isinstance(spec, Dollar) else spec, self.ctx)
            if not isinstance(text, str):
                raise IgorError(f"{self.name}: expected a data folder path")
            return text
        return spec


class Flags:
    """Parsed flags of one operation (names in upper case)."""

    def __init__(self, cursor: OpCursor) -> None:
        self.cursor = cursor
        self.values: dict[str, Any] = {}

    def __contains__(self, name: str) -> bool:
        return name.upper() in self.values

    def raw(self, name: str):
        return self.values.get(name.upper())

    def number(self, name: str, default=None):
        value = self.values.get(name.upper(), _MISSING)
        if value is _MISSING:
            return default
        if value is None:
            return default
        kind, payload = value
        if kind == "num":
            return payload
        if kind == "paren" and len(payload) == 1 and len(payload[0]) == 1:
            return self.cursor.runtime.number(payload[0][0].start, self.cursor.ctx)
        raise IgorError(f"{self.cursor.name}: /{name} needs a number")

    def whole(self, name: str, default: int) -> int:
        """A flag that counts or numbers something (/N=3, /P=layer)."""
        return whole(self.number(name, default), f"{self.cursor.name}: /{name}")

    def choice(self, name: str, choices, default: int) -> int:
        """A flag that picks a mode: one of ``choices`` (Smooth/E=0…3), or
        an error instead of quietly using the default."""
        value = self.number(name, default)
        if value is None:
            return default
        if value not in choices:
            allowed = ", ".join(str(choice) for choice in choices)
            raise IgorError(f"{self.cursor.name}: /{name}={format_number(value)} is not one of {allowed}")
        return int(value)

    def numbers(self, name: str) -> list[float] | None:
        value = self.values.get(name.upper())
        if value is None:
            return None
        kind, payload = value
        runtime = self.cursor.runtime
        if kind == "num":
            return [payload]
        if kind == "paren" and len(payload) == 1:
            return [runtime.number(span.start, self.cursor.ctx) if span.start is not None else 0.0 for span in payload[0] if not span.empty]
        if kind == "list":
            return [runtime.number(item, self.cursor.ctx) for item in payload.items]
        raise IgorError(f"{self.cursor.name}: /{name} needs numbers")

    def string(self, name: str, default=None):
        value = self.values.get(name.upper())
        if value is None:
            return default
        kind, payload = value
        if kind == "str":
            return payload
        if kind == "name":
            text = self.cursor.runtime.eval(payload.expr, self.cursor.ctx) if isinstance(payload, Dollar) else payload.name
            return text
        if kind == "paren" and len(payload) == 1 and len(payload[0]) == 1 and payload[0][0].start is not None:
            # /E=(expr): a string expression in parentheses, as in Igor.
            return self.cursor.runtime.string(payload[0][0].start, self.cursor.ctx)
        raise IgorError(f"{self.cursor.name}: /{name} needs a string")

    def name_node(self, name: str):
        value = self.values.get(name.upper())
        if value is None:
            return None
        kind, payload = value
        if kind != "name":
            raise IgorError(f"{self.cursor.name}: /{name} needs a name")
        return payload

    def ranges(self, name: str):
        """/R=[a,b][c,d] or /R=(x1,x2)(y1,y2): list of (kind, Span). A number
        alone stays one: that row, column or layer (span_vector), or in a 1D
        range the start of what goes to the end (_range_ends)."""
        value = self.values.get(name.upper())
        if value is None:
            return None
        kind, groups = value
        if kind not in ("paren", "bracket"):
            raise IgorError(f"{self.cursor.name}: /{name} needs [ranges] or (ranges)")
        specs = []
        bracket = "[" if kind == "bracket" else "("
        for spans in groups:
            if len(spans) == 2 and not spans[0].is_range:
                spans = [Span(start=spans[0].start, end=spans[1].start, is_range=True)]
            if len(spans) == 1 and spans[0].start is STAR and not spans[0].is_range:
                spans = [Span(empty=True)]  # [*]: all of it
            if len(spans) > 1:  # (0,5,2,5)
                raise IgorError(f"{self.cursor.name}: /{name} needs two numbers, such as /{name}=(0.5,2.5)")
            specs.append((bracket, spans[0]))
        return specs
