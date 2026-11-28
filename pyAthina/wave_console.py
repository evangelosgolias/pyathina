"""Igor-style wave console: calculate with datasets by name.

Every dataset in the current Data Browser folder is available by its name
(or, for names that are not valid Python, by an alias such as
``source_bin`` for ``source [bin]``). Assignments go back into the
experiment:

* ``w3 = w1 - w2`` creates ``w3`` in the current folder (or overwrites it,
  if it exists);
* ``w1 = w1 * 2``, ``w1 *= 2`` and ``w1[0] = 0`` change ``w1`` itself;
* ``Smooth w1, 5`` (command syntax) changes ``w1``; ``w2 = Smooth(w1, 5)``
  leaves ``w1`` alone and creates ``w2``.

``Undo()`` reverts the last command. Names starting with ``_`` stay plain
Python variables. This module has no Qt dependency.
"""

from __future__ import annotations

import builtins
import code
import keyword
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from numpy.lib.mixins import NDArrayOperatorsMixin

from pyAthina.experiment import ExperimentFolder, ExperimentItem
from pyAthina.image_operations import (
    apply_image_filter,
    average_stack,
    bin_stack,
    crop_stack_to_roi,
    detect_image_edges,
    remove_stack_layers,
    resample_stack,
    reverse_stack,
    rotate_axes,
    select_stack_layers,
)
from pyAthina.models import ImageStack
from pyAthina.scripting import PyAthinaSession

UNDO_DEPTH = 10
CONSOLE_OPERATION = "console"
_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")


# ------------------------------------------------------------------ waves


def _unwrap(value):
    if isinstance(value, Wave):
        return value._da.values
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap(item) for item in value)
    return value


def _wrap(value, name: str = ""):
    """xarray results as waves, zero-dimensional results as numbers."""
    if isinstance(value, xr.DataArray):
        if value.ndim == 0:
            return value.values.item()
        return Wave(value, name=name)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    return value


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

    # numpy protocol -------------------------------------------------------
    def __array__(self, dtype=None, copy=None):
        values = self._da.values
        if copy:
            return np.array(values, dtype=dtype, copy=True)
        return np.asarray(values, dtype=dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop("out", None)
        templates = [value for value in inputs if isinstance(value, Wave)]
        result = getattr(ufunc, method)(*_unwrap(inputs), **kwargs)
        if out is not None:
            # In-place operators (``w += 1``) store the result in ``out``.
            target = out[0]
            if isinstance(target, Wave):
                target._set_values(result)
                return target
            np.copyto(target, result)
            return target
        if isinstance(result, tuple):
            return tuple(self._like(templates, part) for part in result)
        return self._like(templates, result)

    @staticmethod
    def _like(templates: list["Wave"], result):
        if not isinstance(result, np.ndarray) or result.ndim == 0:
            return result.item() if isinstance(result, np.ndarray) else result
        for template in templates:
            if template.shape == result.shape:
                return Wave(
                    template._da.copy(deep=False, data=result),
                    name=template.name,
                )
        return Wave(xr.DataArray(result))

    def _set_values(self, values) -> None:
        array = np.asarray(_unwrap(values))
        if array.shape == self.shape:
            self._da = self._da.copy(deep=False, data=array)
        else:
            self._da = xr.DataArray(array, attrs=dict(self._da.attrs))

    # array-like -------------------------------------------------------------
    @property
    def xr(self) -> xr.DataArray:
        return self._da

    @property
    def values(self) -> np.ndarray:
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
        return tuple(self._da.dims)

    @property
    def coords(self):
        return self._da.coords

    @property
    def attrs(self) -> dict:
        return self._da.attrs

    def __len__(self) -> int:
        return int(self._da.shape[0]) if self._da.ndim else 0

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, key):
        key = _unwrap(key)
        try:
            return _wrap(self._da[key], self.name)
        except (IndexError, TypeError, ValueError, KeyError):
            return _wrap(np.asarray(self._da.values[key]), self.name)

    def __setitem__(self, key, value) -> None:
        value = _unwrap(value)
        if np.issubdtype(self._da.dtype, np.integer) and (
            np.result_type(self._da.dtype, np.asarray(value).dtype) != self._da.dtype
        ):
            # Igor waves are floating point: a fractional or negative value
            # must not be truncated or wrap around in an integer image.
            self._da = self._da.astype(np.float64)
        self._da.values[_unwrap(key)] = value

    def __float__(self) -> float:
        return float(np.asarray(self._da.values))

    def __int__(self) -> int:
        return int(np.asarray(self._da.values))

    def __bool__(self) -> bool:
        return bool(np.asarray(self._da.values))

    def copy(self) -> "Wave":
        return Wave(self._da.copy(deep=True), name=self.name)

    # reductions (also used by np.mean(w), np.max(w), ...) --------------------
    def _reduce(self, operation, dim=None, *, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        if keepdims:
            kwargs["keepdims"] = True
        return _wrap(getattr(self._da, operation)(dim=dim, axis=axis, **kwargs), self.name)

    def mean(self, dim=None, **kwargs):
        return self._reduce("mean", dim, **kwargs)

    def sum(self, dim=None, **kwargs):
        return self._reduce("sum", dim, **kwargs)

    def min(self, dim=None, **kwargs):
        return self._reduce("min", dim, **kwargs)

    def max(self, dim=None, **kwargs):
        return self._reduce("max", dim, **kwargs)

    def std(self, dim=None, **kwargs):
        return self._reduce("std", dim, **kwargs)

    def median(self, dim=None, **kwargs):
        return self._reduce("median", dim, **kwargs)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = getattr(self._da, name)
        if callable(attribute):

            def call(*args, **kwargs):
                return _wrap(attribute(*_unwrap(args), **kwargs), self.name)

            call.__doc__ = getattr(attribute, "__doc__", None)
            return call
        return _wrap(attribute, self.name)

    def __repr__(self) -> str:
        label = f"'{self.name}'" if self.name else "(unsaved)"
        axes = []
        for dim, size in zip(self._da.dims, self._da.shape):
            text = f"{dim}={size}"
            if dim in self._da.coords and size:
                values = np.asarray(self._da.coords[dim].values)
                if np.issubdtype(values.dtype, np.number):
                    units = self._da.coords[dim].attrs.get("units", "")
                    text += f" [{values[0]:.4g}…{values[-1]:.4g}{' ' + units if units else ''}]"
            axes.append(text)
        return f"<Wave {label} {', '.join(axes)} {self._da.dtype}>"


def _storable(value):
    """Return data that can become a wave, or ``None``."""
    if isinstance(value, Wave):
        data = value._da
    elif isinstance(value, xr.DataArray):
        data = value
    elif isinstance(value, np.ndarray):
        data = value
    else:
        return None
    if not 1 <= data.ndim <= 3:
        return None
    if not (
        np.issubdtype(data.dtype, np.number) or data.dtype == np.bool_
    ):
        return None
    if data.dtype == np.bool_:
        data = data.astype(np.float64)
    return data.copy(deep=True) if isinstance(data, xr.DataArray) else np.array(data)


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

    def __delitem__(self, key) -> None:
        if dict.__contains__(self, key):
            super().__delitem__(key)
            return
        if self._console._find_wave(key) is not None:
            raise TypeError(
                f"'{key}' is a wave; use KillWaves({key}) to remove it."
            )
        raise KeyError(key)


_NOT_FOUND = object()
_RESERVED = {"session", "data", "np", "xr", "Wave", "__builtins__", "__name__"}


# ------------------------------------------------------- command syntax


@dataclass(frozen=True)
class CommandSpec:
    name: str
    # Positions of arguments that are new names, quoted when typed bare.
    name_args: tuple[int, ...] = ()
    # The whole argument is a folder path, quoted when typed bare.
    path_arg: bool = False
    # Command syntax writes the result back into the first wave argument.
    transform: bool = False


def _split_args(text: str) -> list[str]:
    """Split on top-level commas (not inside brackets or quotes)."""
    parts: list[str] = []
    depth = 0
    quote = ""
    current = []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "'\"":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    tail = "".join(current).strip()
    if tail or parts:
        parts.append(tail)
    return parts


_NOT_COMMAND_START = re.compile(
    r"^(?:[=(\[.,:;+\-*/%<>!&|^@~]|(?:is|in|and|or|not|if|else|for)\b)"
)


def translate_command_line(line: str, commands: dict[str, CommandSpec]) -> str:
    """Rewrite Igor command syntax (``Smooth w1, 5``) as Python.

    Lines that do not start with a known command are returned unchanged.
    """
    match = re.match(r"^(\s*)([A-Za-z_]\w*)(?:\s+(.*?))?\s*$", line)
    if match is None:
        return line
    indent, word, rest = match.group(1), match.group(2), match.group(3)
    spec = commands.get(word.casefold())
    if spec is None:
        return line
    if rest is None:
        return f"{indent}{spec.name}()"
    if spec.path_arg and rest[:1] not in "=(":
        # Folder paths are typed bare: cd .., cd root:sample.
        argument = rest if rest[:1] in "'\"" else repr(rest)
        return f"{indent}{spec.name}({argument})"
    if _NOT_COMMAND_START.match(rest):
        return line
    args = _split_args(rest)
    for position in spec.name_args:
        if position < len(args) and _IDENTIFIER.match(args[position]):
            args[position] = repr(args[position])
    call = f"{spec.name}({', '.join(args)})"
    if spec.transform:
        target = next(
            (
                arg
                for arg in args
                if _IDENTIFIER.match(arg) and not keyword.iskeyword(arg)
            ),
            None,
        )
        if target is not None:
            return f"{indent}{target} = {call}"
    return f"{indent}{call}"


# ------------------------------------------------------------------ console


class WaveConsole(code.InteractiveConsole):
    """Python console where datasets are waves, as in Igor's command line."""

    def __init__(self, session: PyAthinaSession, extra: dict | None = None) -> None:
        self.session = session
        self._cache: dict[str, Wave] = {}
        self._accessed: list[str] = []
        self._transaction: list[tuple] = []
        self._undo_stack: list[list[tuple]] = []
        self._command_text = ""
        self.commands: dict[str, CommandSpec] = {}
        self._helpers: dict[str, Callable] = {}
        namespace = WaveNamespace(self)
        dict.__setitem__(namespace, "__builtins__", builtins)
        dict.__setitem__(namespace, "__name__", "__console__")
        super().__init__(namespace)
        self._install_helpers()
        for key, value in {
            "session": session,
            "data": session.datasets,
            "np": np,
            "xr": xr,
            "Wave": Wave,
            **(extra or {}),
        }.items():
            dict.__setitem__(namespace, key, value)

    # -------------------------------------------------------------- running
    def push(self, line: str, *args, **kwargs) -> bool:
        return super().push(
            translate_command_line(line, self.commands), *args, **kwargs
        )

    def runsource(self, source, filename="<console>", symbol="single"):
        self._command_text = source
        return super().runsource(source, filename, symbol)

    def runcode(self, compiled) -> None:
        self._cache.clear()
        self._accessed = []
        self._transaction = []
        try:
            with xr.set_options(keep_attrs=True):
                exec(compiled, self.locals)
        except SystemExit:
            self.write("exit() is not available in the pyAthina console.\n")
        except BaseException:
            self.showtraceback()
        finally:
            try:
                self._commit_changed_waves()
            except Exception:
                self.showtraceback()
            if self._transaction:
                self._undo_stack.append(self._transaction)
                del self._undo_stack[:-UNDO_DEPTH]
            self._transaction = []
            self._cache.clear()

    # --------------------------------------------------------------- lookup
    @property
    def experiment(self):
        return self.session.experiment

    def _current_folder_id(self) -> str:
        return self.experiment.current_folder_id

    def _find_wave(self, name: str, folder_id: str | None = None) -> ExperimentItem | None:
        folder = folder_id or self._current_folder_id()
        key = str(name).casefold()
        items = self.experiment.items(folder)
        for item in items:
            if item.name.casefold() == key:
                return item
        for item in items:
            if wave_alias(item.name).casefold() == key:
                return item
        return None

    def _wave_for(self, item: ExperimentItem) -> Wave:
        cached = self._cache.get(item.item_id)
        if cached is not None:
            return cached
        data = item.stack.data_array if item.stack is not None else item.profile
        wave = Wave(data.copy(deep=True), name=item.name, item_id=item.item_id)
        self._cache[item.item_id] = wave
        if item.item_id not in self._accessed:
            self._accessed.append(item.item_id)
        return wave

    def _lookup(self, key: str):
        item = self._find_wave(key)
        if item is not None:
            return self._wave_for(item)
        helper = self._helpers.get(str(key).casefold())
        if helper is not None:
            return helper
        return _NOT_FOUND

    # ----------------------------------------------------------- assignment
    def _sources(self) -> list[str]:
        return [
            item_id for item_id in self._accessed if self.experiment.get(item_id)
        ]

    def _parameters(self) -> dict[str, Any]:
        return {"command": self._command_text.strip()}

    def _assign(self, key: str, value) -> bool:
        """Store ``key = value`` as a wave when it is one; else ``False``."""
        if key.startswith("_"):
            return False
        item = self._find_wave(key)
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
            self._replace(item, data)
            return True
        if data is None or key in _RESERVED or key.casefold() in self._helpers:
            return False
        self._add(data, key)
        return True

    def _replace(self, item: ExperimentItem, data) -> None:
        previous = item.stack if item.stack is not None else item.profile
        self.session.replace(
            item,
            data,
            sources=self._sources(),
            operation=CONSOLE_OPERATION,
            parameters=self._parameters(),
        )
        self._transaction.append(("replace", item.item_id, previous))
        self._cache.pop(item.item_id, None)

    def _add(self, data, name: str) -> ExperimentItem:
        item = self.session.add(
            data,
            name=name,
            kind="console",
            sources=self._sources(),
            operation=CONSOLE_OPERATION,
            parameters=self._parameters(),
            parent_id=self._current_folder_id(),
        )
        self._transaction.append(("add", item.item_id))
        return item

    def _store(self, name: str, value) -> Wave:
        """Create or overwrite the wave called ``name`` (any name)."""
        data = _storable(value)
        if data is None:
            raise TypeError("Only array data can be stored as a wave.")
        existing = self._find_wave(name)
        if existing is not None and existing.name.casefold() == str(name).casefold():
            self._replace(existing, data)
            item = existing
        else:
            item = self._add(data, str(name))
        return self._wave_for(item)

    def _commit_changed_waves(self) -> None:
        """Store waves changed in place (``w1[0] = 0``, ``w1 += 1``)."""
        for item_id, wave in list(self._cache.items()):
            item = self.experiment.get(item_id)
            if item is None:
                continue
            stored = item.stack.data_array if item.stack is not None else item.profile
            if stored.shape == wave.shape and np.array_equal(
                np.asarray(stored.values), wave.values, equal_nan=True
            ):
                continue
            self._replace(item, wave._da.copy(deep=True))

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
        item = self._find_wave(str(wave))
        if item is not None:
            return item
        return self.session.resolve(self._path_to_reference(str(wave)))

    @staticmethod
    def _path_to_reference(text: str) -> str:
        return text.replace(":", "/").strip("/")

    def _stack_of(self, wave) -> ImageStack:
        if not isinstance(wave, Wave):
            raise TypeError("Expected a wave.")
        if wave.ndim == 1:
            raise ValueError("This command needs an image wave, not a profile.")
        return PyAthinaSession._as_stack(
            wave._da.copy(deep=True), name=wave.name or "wave"
        )

    def _result(self, stack: ImageStack, wave: Wave) -> Wave:
        return Wave(stack.data_array, name=wave.name)

    def _resolve_folder(self, path) -> ExperimentFolder:
        text = str(path).strip()
        experiment = self.experiment
        if text in ("", ":", "."):
            return experiment.get_folder(self._current_folder_id())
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
                    if candidate.name.casefold() == part.casefold()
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
                size=int(size),
                passes=int(passes),
                sigma=float(sigma),
            )
            return console._result(stack, wave)

        def Bin(wave, x=2, y=None, z=1):
            """Bin(w, x=2, y=x, z=1): bin by integer factors."""
            stack = bin_stack(
                console._stack_of(wave),
                (int(z), int(x if y is None else y), int(x)),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Crop(wave, x, y, width, height):
            """Crop(w, x, y, width, height) in pixels."""
            stack = crop_stack_to_roi(
                console._stack_of(wave),
                (int(x), int(y), int(width), int(height)),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Resample(wave, z, y, x, method="linear"):
            """Resample(w, z, y, x, method="linear") to a new shape."""
            stack = resample_stack(
                console._stack_of(wave),
                (int(z), int(y), int(x)),
                method=str(method),
                source_name=wave.name,
            )
            return console._result(stack, wave)

        def Average(wave):
            """Average(w): mean of all layers (one image)."""
            return console._result(average_stack(console._stack_of(wave)), wave)

        def Reverse(wave):
            """Reverse(w): reverse the layer order."""
            stack = reverse_stack(console._stack_of(wave), source_name=wave.name)
            return console._result(stack, wave)

        def _indices(values) -> list[int]:
            flat = waves_args(values)
            return [int(value) for value in flat]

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
            """RotateAxes(w, "XZY"): swap axes, as in the Rotate menu."""
            return console._result(rotate_axes(console._stack_of(wave), str(order)), wave)

        def Edges(wave, method="sobel", size=3, passes=1):
            """Edges(w, method="sobel"|"scharr"|"laplacian"|"canny", size=3)"""
            stack = detect_image_edges(
                console._stack_of(wave),
                method=str(method),
                size=int(size),
                passes=int(passes),
            )
            return console._result(stack, wave)

        # -- waves and folders (act immediately) ----------------------------
        def Duplicate(wave, name):
            """Duplicate(w, "new name"): copy a wave (overwrites that name)."""
            return console._store(str(name), wave)

        def Make(name, shape, value=0.0):
            """Make("w", 100) or Make("img", (z, y, x)): new wave filled with value."""
            dims = (int(shape),) if np.isscalar(shape) else tuple(int(s) for s in shape)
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
            console.session.rename(item, str(name))
            console._transaction.append(("rename", item.item_id, old))

        def Display(*waves):
            """Display(w1, ...): open a viewer for each wave."""
            for wave in waves_args(waves):
                console.session.display(console._item_of(wave))

        def W(name):
            """W("liberal name") or W("root:folder:name"): any wave by name or path."""
            text = str(name)
            if ":" in text or "/" in text:
                folder_text, _, leaf = re.sub(r"[:/]+$", "", text).replace("/", ":").rpartition(":")
                folder = console._resolve_folder(folder_text or ":")
                item = console._find_wave(leaf, folder.folder_id)
            else:
                item = console._find_wave(text)
            if item is None:
                item = console.session.resolve(console._path_to_reference(text))
            return console._wave_for(item)

        def WaveList():
            """WaveList() / ls: waves and folders in the current data folder."""
            folder_id = console._current_folder_id()
            print(console.experiment.folder_path(folder_id) + ":")
            for folder in console.experiment.folders(folder_id):
                print(f"  {folder.name}/")
            for item in console.experiment.items(folder_id):
                data = item.stack.data_array if item.stack is not None else item.profile
                alias = wave_alias(item.name)
                shown = item.name if alias == item.name else f"{item.name}  (as {alias})"
                print(f"  {shown:40s} {'×'.join(str(n) for n in data.shape)}")

        def SetDataFolder(path):
            """SetDataFolder("root:sub") / cd sub / cd ..: change the current folder."""
            folder = console._resolve_folder(path)
            console.experiment.set_current_folder(folder.folder_id)
            console.session._notify_changed(None)
            print(console.experiment.folder_path(folder.folder_id))

        def GetDataFolder():
            """GetDataFolder() / pwd: the current data folder."""
            return console.experiment.folder_path(console._current_folder_id())

        def NewDataFolder(name):
            """NewDataFolder("name"): create a folder in the current folder."""
            folder = console.experiment.create_folder(str(name))
            console.session._notify_changed(None)
            return console.experiment.folder_path(folder.folder_id)

        def Undo():
            """Undo(): revert the last command that changed waves."""
            console._cache.clear()
            if not console._undo_stack:
                print("Nothing to undo.")
                return
            console._undo(console._undo_stack.pop())

        def Commands():
            """Commands(): list the console commands."""
            for helper in sorted(set(console._helpers.values()), key=lambda f: f.__name__):
                doc = (helper.__doc__ or "").strip().splitlines()
                print(f"  {doc[0] if doc else helper.__name__}")

        # -- numbers ---------------------------------------------------------
        def mean(wave):
            """mean(w): mean of all points (NaN ignored)."""
            return float(np.nanmean(np.asarray(wave, dtype=np.float64)))

        def WaveMax(wave):
            """WaveMax(w): largest value."""
            return float(np.nanmax(np.asarray(wave, dtype=np.float64)))

        def WaveMin(wave):
            """WaveMin(w): smallest value."""
            return float(np.nanmin(np.asarray(wave, dtype=np.float64)))

        def numpnts(wave):
            """numpnts(w): number of points."""
            return int(np.size(np.asarray(wave)))

        def Print(*values):
            """Print(...) / print x: print values."""
            print(*values)

        transforms = [
            Smooth, Bin, Crop, Resample, Average, Reverse,
            SelectLayers, RemoveLayers, RotateAxes, Edges,
        ]
        actions = {
            Duplicate: CommandSpec("Duplicate", name_args=(1,)),
            Make: CommandSpec("Make", name_args=(0,)),
            KillWaves: CommandSpec("KillWaves"),
            Rename: CommandSpec("Rename", name_args=(1,)),
            Display: CommandSpec("Display"),
            WaveList: CommandSpec("WaveList"),
            SetDataFolder: CommandSpec("SetDataFolder", path_arg=True),
            GetDataFolder: CommandSpec("GetDataFolder"),
            NewDataFolder: CommandSpec("NewDataFolder", path_arg=True),
            Undo: CommandSpec("Undo"),
            Commands: CommandSpec("Commands"),
            Print: CommandSpec("Print"),
        }
        others = [W, mean, WaveMax, WaveMin, numpnts]
        for function in transforms:
            self.commands[function.__name__.casefold()] = CommandSpec(
                function.__name__, transform=True
            )
        for function, spec in actions.items():
            self.commands[function.__name__.casefold()] = spec
        # Short forms.
        self.commands["cd"] = CommandSpec("SetDataFolder", path_arg=True)
        self.commands["ls"] = CommandSpec("WaveList")
        self.commands["pwd"] = CommandSpec("GetDataFolder")
        for function in [*transforms, *actions, *others]:
            self._helpers[function.__name__.casefold()] = function
            dict.__setitem__(self.locals, function.__name__, function)
        for short, function in (("cd", SetDataFolder), ("ls", WaveList), ("pwd", GetDataFolder)):
            self._helpers[short] = function
            dict.__setitem__(self.locals, short, function)

    # ----------------------------------------------------------------- undo
    def _undo(self, transaction: list[tuple]) -> None:
        session = self.session
        for entry in reversed(transaction):
            kind = entry[0]
            if kind == "replace":
                _, item_id, previous = entry
                item = self.experiment.get(item_id)
                if item is None:
                    continue
                if isinstance(previous, ImageStack):
                    self.experiment.update_stack(item_id, previous, update_name=False)
                else:
                    item.profile = previous
                session._notify_changed(item)
            elif kind == "add":
                if self.experiment.get(entry[1]) is not None:
                    session.remove(entry[1])
            elif kind == "remove":
                session.restore(entry[1])
            elif kind == "rename":
                _, item_id, old = entry
                if self.experiment.get(item_id) is not None:
                    session.rename(item_id, old)
        print(f"Undid: {self._describe(transaction)}")

    def _describe(self, transaction: list[tuple]) -> str:
        names = []
        for entry in transaction:
            item = entry[1] if isinstance(entry[1], ExperimentItem) else self.experiment.get(entry[1])
            if item is not None and item.name not in names:
                names.append(item.name)
        return ", ".join(names) or "changes"
