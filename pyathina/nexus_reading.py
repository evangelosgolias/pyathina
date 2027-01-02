"""What a NeXus file calls its data (https://www.nexusformat.org).

A NeXus file has groups NXdata: a signal with its axes. :class:`Contents` finds
them, the ones the file shows first at the front, with application definitions
(NXxps, NXmpes, NXxas, NXstxm …) or without, and in the forms of older files.
What a file does not say is not guessed: such an axis is numbered. The images
of any other HDF5 file are listed too. :mod:`pyathina.io` reads the values.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.energy_calibration import energy_axis_kind
from pyathina.formatting import no_unit
from pyathina.hdf5_reading import (
    decode_h5_value,
    h5_attribute,
    h5_get,
    h5_is_list,
    h5_list,
    h5_place,
    h5_scalars_and_texts,
    h5_text,
    h5_units,
    is_image_dataset,
    is_numeric_dataset,
    visit_h5_items,
)
from pyathina.models import ev_in

# A NXdata in no other groups than these is a result to look at; one inside an
# instrument, a process or a fit is a part of it.
_OUTER_CLASSES = frozenset({"NXroot", "NXentry", "NXsubentry", "NXcollection", ""})
_ENTRY_CLASSES = ("NXentry", "NXsubentry")
_ANALYSER_CLASSES = ("NXelectronanalyzer", "NXelectronanalyser")  # today's name, and before
_TITLE_MOST = 60  # letters of an entry's title in the name of a dataset

# Units as athina writes them.
_UNITS = {
    "electron_volt": "eV", "electronvolt": "eV", "electron volt": "eV", "ev": "eV",
    "um": "µm", "\u03bcm": "µm", "micrometer": "µm", "micrometre": "µm", "micron": "µm",
    "nanometer": "nm", "nanometre": "nm", "angstrom": "Å", "1/angstrom": "1/Å",
    "degree": "deg", "pixel": "px",
    "dimensionless": "", "unitless": "", "1": "",
}

# The names of energies, and of other quantities that are scanned: whole names, with
# "_" as a space. No list with another name is an axis by its length alone.
_ENERGIES = frozenset({"energy", "energies", "hv", "mono"}) | {
    f"{kind} energy" for kind in ("binding", "kinetic", "photon", "incident", "excitation", "mono")
}
_AXES = _ENERGIES | {
    "x", "y", "z", "sample x", "sample y", "kx", "ky", "angle", "angles", "theta", "phi", "tilt", "polar", "azimuth",
    "delay", "time", "temperature", "field",
}


@dataclass(frozen=True)
class Signal:
    """One signal of a NXdata group."""

    group: str  # its path
    field: str
    entry: str  # the path of its NXentry; "" without one
    shape: tuple[int, ...]
    dimensions: tuple[int, ...]  # those of the dataset: one, for a curve
    colors: bool  # the last dimension is red, green, blue

    @property
    def path(self) -> str:
        return f"{self.group}/{self.field}"

    @property
    def sizes(self) -> tuple[int, ...]:
        """Its shape without the colors."""
        return self.shape[: len(self.shape) - self.colors]

    @property
    def is_errors(self) -> bool:
        return self.field.endswith("errors")

    @property
    def is_curve(self) -> bool:
        return len(self.dimensions) == 1


class Contents:
    """What there is in an open HDF5 file.

    ``first``: the signals the file itself shows, at its front the one it
    names as the default. ``others``: signals inside an instrument, a fit ….
    ``first_places``: where the arrays of the first lie (h5_place), whatever
    their path. ``images``: the paths of the other two- to four-dimensional
    datasets. Each array once, or once for each of its calibrations.
    ``names``: what a dataset of a signal is called, by its path.
    ``missing``: files that are linked and not there. ``left_out``: the signals
    athina has no dataset for, each (path, reason)."""

    def __init__(self, h5: h5py.File) -> None:
        self.h5 = h5
        self.missing: list[str] = []
        self.left_out: list[tuple[str, str]] = []
        self._classes: dict[str, str] = {}  # of the groups, by path
        self._entries: dict[str, str] = {}  # the NXentry each group is in
        self._inside: dict[tuple[str, bool], dict[str, list[str]]] = {}  # of an entry, see _groups_inside
        self._plots: dict[tuple[str, int], str] = {}  # the NXdata groups, by place
        self._scalars: dict[str, dict[str, Any]] = {}
        self._placed: dict[str, tuple[list[str], dict[int, str]]] = {}  # the axes of a signal, by its path
        images: dict[tuple[str, int], str] = {}

        def visitor(name: str, obj) -> None:
            path = f"/{name}" if name else ""
            if isinstance(obj, h5py.Group):
                self._add_group(path, obj)
            elif is_image_dataset(obj):
                images[h5_place(obj)] = path

        visit_h5_items(h5, visitor, self.missing)
        self.signals: dict[str, Signal] = {}
        self.first, self.others = self._in_order()
        self.first_places = {h5_place(self.dataset(signal)) for signal in self.first}
        known = self.first_places | {h5_place(self.dataset(signal)) for signal in self.others}
        self.images = [path for place, path in images.items() if place not in known]
        self.names = self._names()

    def dataset(self, signal: Signal) -> h5py.Dataset:
        return h5_get(self.h5, signal.path)

    # ------------------------------------------------------- which data
    def _add_group(self, path: str, group: h5py.Group) -> None:
        nx_class = _text(group, "NX_class") or ("" if path else "NXroot")
        above = self._entries.get(_parent(path), "")
        entry = path if nx_class == "NXentry" else above
        self._classes[path], self._entries[path] = nx_class, entry
        if nx_class == "NXdata":
            self._plots[h5_place(group)] = path

    def _default(self, path: str) -> str | None:
        """The NXdata group that the chain of @default from ``path`` ends at."""
        group = h5_get(self.h5, path or "/")
        for _step in range(32):
            if not isinstance(group, h5py.Group):
                return None
            if h5_place(group) in self._plots:
                return self._plots[h5_place(group)]
            name = _text(group, "default")
            group = h5_get(group, name) if name else None
        return None

    def _outer(self, path: str) -> bool:
        while path:
            path = _parent(path)
            if self._classes.get(path, "") not in _OUTER_CLASSES:
                return False
        return True

    def _reach_from_entries(self) -> None:
        """A NXdata that lies directly in an entry is data of it, though a
        link from inside the instrument was seen first."""
        inside = {place for place, path in self._plots.items() if not self._outer(path)}
        for path in list(self._classes) if inside else ():
            if self._classes[path] not in _OUTER_CLASSES or not self._outer(path):
                continue
            group = h5_get(self.h5, path or "/")
            for name in group:
                plot = h5_get(group, name)
                if isinstance(plot, h5py.Group) and (place := h5_place(plot)) in inside:
                    inside.remove(place)
                    self._plots[place] = f"{path}/{name}"
                    self._classes[f"{path}/{name}"] = "NXdata"
                    self._entries[f"{path}/{name}"] = self._entries[path]

    def _in_order(self) -> tuple[list[Signal], list[Signal]]:
        # (The NeXus part of an athina experiment shows only what its own part has.)
        if not self._plots or "pyathina_format" in self.h5.attrs:
            return [], []
        self._reach_from_entries()
        # The file's own default; then of entry after entry its default and the others.
        entries = [path for path, nx_class in self._classes.items() if nx_class in _ENTRY_CLASSES]
        shown = [group for path in entries if (group := self._default(path))]
        shown += [path for path in self._plots.values() if self._outer(path)]
        shown.sort(key=lambda path: _natural_key(self._entries[path]))
        shown = list(dict.fromkeys(filter(None, [self._default(""), *shown])))
        seen: dict[tuple[str, int], list[Signal]] = defaultdict(list)

        def signals_of(groups) -> list[Signal]:
            found = [signal for path in groups for signal in self._signals_in(path, seen)]
            self.signals.update({signal.path: signal for signal in found})
            return found

        first = signals_of(shown)
        others = signals_of(path for path in self._plots.values() if path not in shown)
        # The errors of an image are no image to begin with.
        others = [signal for signal in first if signal.is_errors and not signal.is_curve] + others
        first = [signal for signal in first if signal not in others]
        return (first, others) if first else (others, [])

    def _signals_in(self, path: str, seen: dict[tuple[str, int], list[Signal]]) -> list[Signal]:
        group = h5_get(self.h5, path)
        main = self._signal_name(path, group)
        if main is None:
            return []
        named = _text(group, "signal")
        if named and named != main:
            self.left_out.append((f"{path}/{named}", f"the signal by the file, but not in it; {main} is taken"))
        fields = [main, *_names_in(h5_attribute(group, "auxiliary_signals")), *_older_signals(group)]
        fields += [errors for errors in (*(f"{name}_errors" for name in fields), "errors") if errors in group]
        found = []
        for name in dict.fromkeys(fields):
            dataset = h5_get(group, name)
            if not is_numeric_dataset(dataset) or dataset.size < 2:
                continue
            signal, same = self._signal(path, name, dataset), seen[h5_place(dataset)]
            if any(self._says_no_more(signal, other) for other in same):
                continue
            same.append(signal)
            if len(signal.dimensions) > 4:
                self.left_out.append((signal.path, f"it has {len(signal.dimensions)} dimensions"))
            elif signal.is_curve and len(_names_in(h5_attribute(group, "axes"))) > dataset.ndim:
                self.left_out.append((signal.path, "single points of a map"))
            else:
                found.append(signal)
        return found

    def _says_no_more(self, signal: Signal, other: Signal) -> bool:
        """Of two signals with one array, in two groups: whether the first says
        nothing that the other does not. The same counts over the kinetic and
        over the binding energy are two spectra."""
        if signal.is_errors != other.is_errors or self._factors(signal) != self._factors(other):
            return False
        return len(signal.dimensions) > 4 or all(
            "values" not in axis
            or "values" in known and axis["units"] == known["units"]
            and np.array_equal(axis["values"], known["values"], equal_nan=True)
            for axis, known in zip(self.axes(signal), self.axes(other))
        )

    def _factors(self, signal: Signal) -> tuple[list[float], str]:
        apply, unscaled = scaling(h5_get(self.h5, signal.group), signal.field)
        return [] if apply is None else apply(np.array([0.0, 1.0])).tolist(), unscaled

    def _signal(self, path: str, name: str, dataset: h5py.Dataset) -> Signal:
        colors = (
            _text(dataset, "interpretation").startswith("rgb") and dataset.ndim > 2 and dataset.shape[-1] in (3, 4)
        )
        dimensions = tuple(range(dataset.ndim - colors))
        long = tuple(index for index in dimensions if dataset.shape[index] != 1)
        if not colors and len(long) <= 1 or len(dimensions) > 4:
            dimensions = long
        while len(dimensions) == 4 and dataset.shape[dimensions[0]] == 1:
            dimensions = dimensions[1:]  # one photon energy, say, of a stack
        return Signal(path, name, self._entries[path], dataset.shape, dimensions, colors)

    def _signal_name(self, path: str, group: h5py.Group) -> str | None:
        named = _text(group, "signal")
        if named and group.get(named, getlink=True) is not None:
            return named  # (its file can be missing: then no other field is the signal)
        fields = {name: field for name in group if is_numeric_dataset(field := h5_get(group, name)) and field.ndim}
        for name, field in fields.items():
            if _text(field, "signal") == "1":
                return name
        if self.definition(path).startswith("NXxas") and "absorbed_beam" in fields:
            return "absorbed_beam"
        if "data" in fields:
            return "data"
        ranks = {
            name: field.ndim for name, field in fields.items()
            if "axis" not in field.attrs and not name.endswith("errors")
        }
        largest = [name for name, rank in ranks.items() if rank == max(ranks.values())]
        return largest[0] if len(largest) == 1 else None

    def definition(self, path: str) -> str:
        """The application definition that holds at ``path``; "" for none."""
        while path:
            if self._classes.get(path) in _ENTRY_CLASSES:
                named = h5_get(self.h5, f"{path}/definition")
                if isinstance(named, h5py.Dataset):
                    return h5_text(named[()]).strip()
            path = _parent(path)
        return ""

    def entry_of(self, path: str) -> str:
        """The path of the NXentry that ``path`` is in; "" without one."""
        while path not in self._entries:
            path = _parent(path)
        return self._entries[path]

    # ------------------------------------------------------------- names
    def _names(self) -> dict[str, str]:
        """The file's name for its only data; else with the title of the entry
        or its name, that of the group, and of the field where it has several.
        Where names were the same, with the groups that are not."""
        stem = Path(self.h5.filename).stem
        entries = list(dict.fromkeys(signal.entry for signal in self.first))
        titles = {entry: self._title(entry) for entry in entries}
        distinct = all(titles.values()) and len(set(titles.values())) == len(titles)
        several = Counter(signal.group for signal in self.signals.values() if not signal.is_errors)
        groups = {signal.group for signal in self.first}
        parts: dict[str, tuple[list[str], list[str]]] = {}
        same: dict[str, list[Signal]] = defaultdict(list)
        for signal in self.signals.values():
            words = [stem]
            if len(entries) > 1 and signal.entry:
                words = [titles[signal.entry]] if distinct and signal.entry in titles else [stem, signal.entry[1:]]
            field, errors = re.fullmatch(r"(.*?)(_?errors)?", signal.field, re.DOTALL).groups()
            group = signal.group.rsplit("/", 1)[-1]
            rest = [group] if groups != {signal.group} and group != "data" else []
            rest += [field] if several[signal.group] > 1 and field else []
            rest += ["errors"] if errors else []
            parts[signal.path] = words, rest
            same["_".join(words + rest)].append(signal)
        names, first = {}, set(self.first)
        for name, signals in same.items():
            above = [signal.group.removeprefix(signal.entry).split("/")[1:-1] for signal in signals]
            shown = [signal for signal in signals if signal in first]
            for signal, folders in zip(signals, above):
                words, rest = parts[signal.path]
                if shown != [signal]:  # (one of the data keeps its name beside other arrays)
                    words = words + [folder for folder in folders if not all(folder in others for others in above)]
                names[signal.path] = "_".join(words + rest)
        return names

    def _title(self, entry: str) -> str:
        title = h5_get(self.h5, f"{entry}/title")
        text = h5_text(title[()]).strip() if isinstance(title, h5py.Dataset) and title.size == 1 else ""
        return text if len(text) <= _TITLE_MOST else ""

    # -------------------------------------------------------------- axes
    def _named_axes(self, signal: Signal) -> list[str]:
        named = _names_in(h5_attribute(h5_get(self.h5, signal.group), "axes"))
        named = named or _names_in(h5_attribute(self.dataset(signal), "axes"))
        if not named:  # those of the first signal hold for one beside it
            group = h5_get(self.h5, signal.group)
            first = h5_get(group, self._signal_name(signal.group, group) or signal.field)
            if isinstance(first, h5py.Dataset) and first.shape == signal.shape:
                named = _names_in(h5_attribute(first, "axes"))
        return named

    def axis_fields(self, signal: Signal) -> list[str]:
        """The field with the axis of each dimension of the signal; "" for a
        dimension without one."""
        return self._placed_axes(signal)[0]

    def _placed_axes(self, signal: Signal) -> tuple[list[str], dict[int, str]]:
        if signal.path not in self._placed:
            self._placed[signal.path] = self._find_axes(signal)
        return self._placed[signal.path]

    def _find_axes(self, signal: Signal) -> tuple[list[str], dict[int, str]]:
        """The axis fields; and what the file does not say of a dimension, with
        an axis or without one, to which several lists could belong.

        The file names them by @axes, NAME_indices or, in older files, marks
        (axis=1). A dimension that it names none of gets a list of its length,
        which no other dimension has, that runs one way: the only energies by
        their name, or the only list there is, when it has the name of an axis.
        None beside a link that leads nowhere: it could be a list too."""
        group, sizes = h5_get(self.h5, signal.group), signal.sizes
        fields = [""] * len(signal.shape)
        named = self._named_axes(signal)
        for name, index in zip(named, self._places_named(group, named, signal)):
            if index in range(len(fields)) and not fields[index]:
                fields[index] = name
        without = {index for index, name in enumerate(fields) if name == "."}  # the file says there is no axis
        fields = ["" if name == "." else name for name in fields]
        given: dict[int, list[str]] = defaultdict(list)
        for attribute in group.attrs:
            name, is_place, _rest = attribute.partition("_indices")
            index = _single(h5_attribute(group, attribute)) if is_place and name in group else None
            if index in range(len(fields)) and not fields[index] and name != signal.field:
                given[index].append(name)
        left = [index for index in signal.dimensions if not fields[index] and index not in without]
        if not given and not left:
            return fields, {}

        lists = self._lists_beside(group, signal)
        all_read = all(h5_get(group, name) is not None for name in group)
        one_way = {name: way for name, field in lists.items() if (way := _runs_one_way(field)) is not None}
        if not given and not any(fields):
            given = _marked_axes(lists, sizes)
        by_file = {*fields, *(name for names in given.values() for name in names)}
        unclear: dict[int, str] = {}
        for index in sorted({*given, *left}):
            names = given.get(index) or [
                name for name in one_way if name not in by_file and index in _places(lists[name], sizes)
            ]
            scanned = {name: one_way[name] for name in names if name in one_way}
            axis = names[0] if len(names) == 1 else _the_axis(scanned)
            if axis and index not in given and not (  # not named by the file: only without a doubt
                all_read and one_way[axis] and _plain(axis) in _AXES and _only_place(lists[axis], sizes) == index
            ):
                axis = ""
            fields[index] = axis
            others = [name for name in names if name != axis and (name in scanned or not axis)]
            if others and signal.shape[index] > 1:
                which = _which(sorted(filter(None, [axis, *others])))
                unclear[index] = f"the file does not say {which} is its axis"
        return fields, unclear

    def _places_named(self, group: h5py.Group, named: list[str], signal: Signal) -> list[int | None]:
        """The dimension of each name in @axes: the one its NAME_indices gives,
        else its place in the list; of a list with fewer names than there are
        dimensions the only one that it can belong to by its length."""
        places: list[int | None] = []
        for at, name in enumerate(named):
            field, indices = h5_get(group, name), h5_attribute(group, f"{name}_indices")
            if indices is not None:
                places.append(_single(indices))
            elif len(named) < len(signal.sizes):
                places.append(_only_place(field, signal.sizes) if isinstance(field, h5py.Dataset) else None)
            else:
                places.append(at if len(named) <= len(signal.shape) else None)
        return places

    def _lists_beside(self, group: h5py.Group, signal: Signal) -> dict[str, h5py.Dataset]:
        """The lists that fit a dimension of the signal by their length, and
        tables with the name of an axis; neither its errors nor other signals."""
        signals = {signal.field, self._signal_name(signal.group, group)}
        signals.update(_names_in(h5_attribute(group, "auxiliary_signals")))
        return {
            name: field for name in group
            if name not in signals and not name.endswith("errors")
            and is_numeric_dataset(field := h5_get(group, name)) and "signal" not in field.attrs
            and field.ndim and (h5_is_list(field) or _plain(name) in _AXES) and _places(field, signal.sizes)
        }

    def axes(self, signal: Signal) -> list[dict[str, Any]]:
        """For each dimension of the signal's dataset the ``values``, the
        ``label`` and the ``units`` of its axis, or a ``problem``: why they
        cannot be had. ``unsure``: why it could be another axis. Empty for a
        dimension the file has no axis of."""
        fields, unclear = self._placed_axes(signal)
        group = h5_get(self.h5, signal.group)
        apart = self._apart_from_errors(signal)
        unplaced = ", ".join(name for name in self._named_axes(signal) if name not in (".", *fields))
        without = {"problem": f"no clear place for {unplaced}"} if unplaced else {}
        axes = []
        for index in signal.dimensions:
            if not fields[index]:
                axes.append({"problem": unclear[index]} if index in unclear else dict(without))
                continue
            size, why = signal.shape[index], unclear.get(index, "")
            if index in apart and getattr(h5_get(group, fields[index]), "size", 0) != size:
                # The longer of the two has all the points. By its own length the one
                # behind took the energies of the points for the edges of bins.
                size, said = apart[index]
                why = why or said
            axis = self._axis(signal.group, fields[index], size)
            if "values" in axis:
                axis["values"] = axis["values"][: signal.shape[index]]
                if why:
                    axis["unsure"] = why
            axes.append(axis)
        return axes

    def _apart_from_errors(self, signal: Signal) -> dict[int, tuple[int, str]]:
        """Where a signal and its errors have not as many values, as of a scan that was
        stopped between the two: by dimension the larger number, and what to say."""
        group = h5_get(self.h5, signal.group)
        main = signal.field.removesuffix("errors").removesuffix("_") or self._signal_name(signal.group, group)
        errors = signal.field if signal.is_errors else f"{main}_errors"
        if errors not in group and main == self._signal_name(signal.group, group):
            errors = "errors"
        shapes = [field.shape for name in (main, errors) if is_numeric_dataset(field := h5_get(group, name or ""))]
        # (One error alone is that of all the values.)
        if len(shapes) < 2 or len(shapes[0]) != len(shapes[1]) or np.prod(shapes[1]) == 1:
            return {}
        return {
            index: (max(sizes), f"{main} has {sizes[0]} values and {errors} {sizes[1]}, both are taken from the first on")
            for index, sizes in enumerate(zip(*shapes)) if sizes[0] != sizes[1]
        }

    def _axis(self, path: str, name: str, size: int) -> dict[str, Any]:
        group = h5_get(self.h5, path)
        field = h5_get(group, name)
        definition, path = self.definition(path), f"{path}/{name}"
        if not isinstance(field, h5py.Dataset):
            return {"problem": f"{path} not found"}
        if not is_numeric_dataset(field):
            return {"problem": f"{path} holds no numbers"}
        if field.size not in (size, size + 1) or not h5_is_list(field):
            return {"problem": f"{path} does not give {size} values"}
        try:
            values, there = h5_list(field, np.float64)
        except ValueError as exc:
            return {"problem": f"{path}: {exc}"}
        if not there.any():
            return {"problem": f"{path} was never written"}
        scale, unscaled = scaling(group, name)
        if unscaled:
            return {"problem": f"{path}: {unscaled}"}
        values = np.where(there, values if scale is None else scale(values), np.nan)
        if values.size == size + 1:  # the edges of the bins
            values = (values[:-1] + values[1:]) / 2
        units = athina_unit(h5_units(field))
        return {"values": values, "units": units, "label": _axis_label(field, name, units, definition)}

    # ------------------------------------------------------ what is known
    def scalars(self, entry: str) -> dict[str, Any]:
        """The single values and texts of an entry; "": of the whole file."""
        if entry not in self._scalars:
            self._scalars[entry] = h5_scalars_and_texts(h5_get(self.h5, entry or "/"), entry)
        return self._scalars[entry]

    def recorded(self, signal: Signal, layers: int) -> dict[str, dict[str, Any]]:
        """What the entry says of the measurement, under athina's names, each
        with ``value``, ``units`` and ``path``. ``layers``: how many the stack
        has, for energies given one by one."""
        found, of_layer = {}, {}
        for index, name in enumerate(self.axis_fields(signal)):
            if name and index not in signal.dimensions:  # one energy, of a spectrum over another axis or a stack
                axis = self._axis(signal.group, name, 1)
                if "values" in axis:
                    place = f"{signal.group}/{name}"
                    found[axis["label"]] = {"path": place, "value": float(axis["values"][0]), "units": axis["units"]}
            elif name and layers == 1 and not signal.is_curve and signal.shape[index] == 1:
                # The energy of a single image: layers that share it are numbered when files are joined.
                axis = self._axis(signal.group, name, 1)
                if "values" in axis and not no_unit(axis["units"]):
                    own = {"path": f"{signal.group}/{name}", "value": float(axis["values"][0]), "units": axis["units"]}
                    of_layer[axis["label"]] = own
        for name in ("Photon Energy", "Work Function", "sample", "instrument"):
            energy = name in ("Photon Energy", "Work Function")
            for paths in self._recorded_places(name, signal):
                values = [value for path in paths if (value := self._recorded_value(path, layers, energy=energy))]
                if values:
                    # Two monochromators, say, that do not agree: not known which is meant.
                    if all((one["value"], one["units"]) == (values[0]["value"], values[0]["units"]) for one in values):
                        found[name] = values[0]
                    break
        place = f"{signal.group}/energy"
        field = h5_get(self.h5, place)
        if (
            "Photon Energy" not in found and self.definition(signal.group).startswith("NXstxm")
            and "energy" not in self.axis_fields(signal) and isinstance(field, h5py.Dataset) and field.size == 1
        ):  # one energy of the whole image, beside it
            axis = self._axis(signal.group, "energy", 1)
            if "values" in axis and np.isfinite(axis["values"][0]) and ev_in(axis["units"]) is not None:
                found["Photon Energy"] = {"path": place, "value": float(axis["values"][0]), "units": axis["units"]}
        # The axis last: of two names for one energy the first is read, and the
        # monochromator's is the one measured (xpsprofile.metadata_number).
        return found | {name: own for name, own in of_layer.items() if name not in found}

    def _recorded_places(self, name: str, signal: Signal) -> Iterator[list[str]]:
        """Where a value can be, one group of paths after the other: in the
        NXsubentry of the signal first, then in its NXentry. Of data beside the
        NXsubentry groups it can be in one of these too."""
        own = signal.group
        while own != signal.entry and self._classes.get(own) != "NXsubentry":
            own = _parent(own)
        around = [self._groups_inside(path) for path in dict.fromkeys((own, signal.entry))]
        if own == signal.entry and "NXsubentry" in around[0]:
            around.append(self._groups_inside(own, whole=True))
        for inside in around:
            if name == "Photon Energy":
                # Not the light that pumps; and the monochromator is not that of a laser beside it.
                monos = [one for one in inside.get("NXmonochromator", []) if not _is_of("pump", self._names_around(one))]
                others = "pump|laser" if monos else "pump"
                beams = [beam for beam in inside.get("NXbeam", []) if not _is_of(others, self._names_around(beam))]
                probe = [beam for beam in beams if beam.endswith("/beam_probe")]
                yield [f"{beam}/incident_energy" for beam in probe or (beams if len(beams) == 1 else [])]
                yield [f"{one}/energy" for one in monos]
            elif name == "Work Function":
                yield [f"{one}/work_function" for kind in _ANALYSER_CLASSES for one in inside.get(kind, [])]
            else:
                places = sorted(inside.get(f"NX{name}", []), key=lambda one: one.count("/"))
                yield [f"{one}/name" for one in places if one.count("/") == places[0].count("/")]

    def _names_around(self, path: str) -> list[str]:
        """The name of a group and of those around it, up to its NXentry or NXsubentry."""
        names = []
        while path and self._classes.get(path) not in _ENTRY_CLASSES:
            names.append(path.rsplit("/", 1)[-1].casefold())
            path = _parent(path)
        return names

    def _groups_inside(self, entry: str, whole: bool = False) -> dict[str, list[str]]:
        """The groups of an NXentry or NXsubentry by their class, those of the
        groups in a NXsubentry of it only of the ``whole``. By its own paths, though
        several entries can link to one instrument."""
        if (entry, whole) not in self._inside:
            groups: dict[str, list[str]] = defaultdict(list)
            seen: set[tuple[str, int]] = set()

            def look(path: str, group: h5py.Group) -> None:
                seen.add(h5_place(group))
                for name in group:
                    inner = h5_get(group, name)
                    if not isinstance(inner, h5py.Group) or h5_place(inner) in seen:
                        continue
                    nx_class = _text(inner, "NX_class")
                    if nx_class not in ("NXentry", "NXdata"):
                        groups[nx_class].append(f"{path}/{name}")
                        if whole or nx_class != "NXsubentry":
                            look(f"{path}/{name}", inner)

            look(entry, h5_get(self.h5, entry))
            self._inside[entry, whole] = dict(groups)
        return self._inside[entry, whole]

    def _recorded_value(self, path: str, layers: int, *, energy: bool) -> dict[str, Any] | None:
        field = h5_get(self.h5, path)
        if not isinstance(field, h5py.Dataset) or field.size not in (1, layers) or is_numeric_dataset(field) != energy:
            return None
        units = athina_unit(h5_units(field))
        if energy and ev_in(units) is None:
            return None  # a number without its unit is no energy
        if energy and field.size > 1 and isinstance(h5_get(self.h5, f"{path}_weights"), h5py.Dataset):
            return None  # the lines of one source, not one energy for each layer
        try:
            values, there = h5_list(field, field.dtype)
        except ValueError:
            return None  # in a file that is not there
        if not there.any():
            return None
        if energy and not there.all():
            values = np.where(there, values, np.nan)
        value = decode_h5_value(values)
        if len(value) == 1:
            value = value[0]
        return {"path": path, "value": value, "units": units}

    def start_time(self, signal: Signal) -> str:
        time = h5_get(self.h5, f"{signal.entry}/start_time") if signal.entry else None
        return h5_text(time[()]).strip() if isinstance(time, h5py.Dataset) and time.size == 1 else ""


# ------------------------------------------------------------ one field
def scaling(group: h5py.Group, name: str) -> tuple[Callable[[np.ndarray], np.ndarray] | None, str]:
    """What makes the values of a field those of NXdata, with its NAME_offset
    and NAME_scaling_factor: (value + offset) * scaling_factor; None where it
    has neither. In double precision, whatever comes in: 100000001 -
    100000000 was 0 in single. Then, when the file has no value for one of
    them, why: the values cannot be had then."""
    numbers = []
    for what, neutral in (("offset", 0.0), ("scaling_factor", 1.0)):
        field = h5_get(group, f"{name}_{what}")
        if field is None and group.get(f"{name}_{what}", getlink=True) is not None:
            return None, f"{name}_{what} is not there"
        if not is_numeric_dataset(field) or field.size != 1:
            numbers.append(neutral)
            continue
        try:
            value, there = h5_list(field, np.float64)
        except ValueError as exc:
            return None, f"{name}_{what}: {exc}"
        if not there.all():
            return None, f"{name}_{what} was never written"
        numbers.append(float(value[0]))
    offset, factor = numbers
    if (offset, factor) == (0.0, 1.0):
        return None, ""

    def apply(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        values = values.astype(np.complex128 if values.dtype.kind == "c" else np.float64)
        return (values + offset) * factor

    return apply, ""


def label_of(field: h5py.Dataset, name: str, units: str) -> str:
    """The field's long_name, without its unit at the end, or its name."""
    label = _text(field, "long_name").strip()
    match = re.fullmatch(r"(.+?)\s*[(\[]([^()\[\]]+)[)\]]", label)
    if match and athina_unit(match[2]) == units:
        label = match[1]
    return label or name


def _axis_label(field: h5py.Dataset, name: str, units: str, definition: str) -> str:
    """The label of an axis; of energies with their kind, which athina's
    tools read in it, where the file says it elsewhere."""
    label = label_of(field, name, units)
    if energy_axis_kind(label) or not is_energy(f"{name} {label}", units):
        return label
    said = _text(field, "type").casefold()
    if said.startswith(("binding", "kinetic")):
        return f"{said[:7].capitalize()} energy"
    return "Photon energy" if definition.startswith(("NXxas", "NXstxm")) else label


def athina_unit(unit: str) -> str:
    unit = unit.strip()
    one = unit.casefold()
    return _UNITS.get(one, _UNITS.get(one.removesuffix("s"), unit))


def is_energy(label: str, units: str) -> bool:
    return ev_in(units) is not None or no_unit(units) and re.search("energy|energies", label.casefold()) is not None


def _text(node, attribute: str) -> str:
    value = h5_attribute(node, attribute)
    return "" if value is None else h5_text(value).strip()


def _older_signals(group: h5py.Group) -> list[str]:
    """The further signals as older files mark them: signal=2, 3 …."""
    numbers = {}
    for name in group:
        field = h5_get(group, name)
        mark = _text(field, "signal") if is_numeric_dataset(field) else ""
        if mark.isdecimal() and int(mark) > 1:
            numbers[name] = int(mark)
    return sorted(numbers, key=numbers.get)


def _is_of(light: str, names: list[str]) -> bool:
    """Whether a beam or a monochromator is that of a ``light`` ("pump|laser"): by its
    own name, the first of ``names``, else by the nearest group around it that says."""
    said = next((name for name in names if re.search(f"probe|{light}", name)), "")
    return re.search(light, names[0]) is not None or bool(said) and "probe" not in said


def _names_in(value: Any) -> list[str]:
    """The fields that an attribute names: a list, or one text as in older
    files, "y:x" or "[y,x]"."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray)) and np.size(value) > 1:
        return [h5_text(one).strip() for one in value]
    return [name.strip() for name in re.split(r"[:,]", h5_text(value).strip(" []")) if name.strip()]


def _single(indices: Any) -> int | None:
    """The one dimension an axis belongs to; None for positions over several,
    or where the file does not say."""
    try:
        indices = np.ravel(indices).astype(int)  # (of None a TypeError)
    except (TypeError, ValueError):
        return None
    return int(indices[0]) if indices.size == 1 else None


def _natural_key(path: str) -> list[tuple[int, str]]:
    """2.1 before 10.1."""
    return [(int(part), "") if part.isdecimal() else (-1, part) for part in re.split(r"(\d+)", path)]


def _parent(path: str) -> str:
    return path.rpartition("/")[0]


# ----------------------------------------------- the lists beside the data
def _plain(name: str) -> str:
    return re.sub(r"[\W_]+", " ", name).strip().casefold()


def _which(names: list[str]) -> str:
    if len(names) == 1:
        return f"whether {names[0]}"
    return f"which of {', '.join(names[:3])}{', …' if len(names) > 3 else ''}"


def _places(field: h5py.Dataset, sizes: tuple[int, ...]) -> list[int]:
    """The dimensions that a list can belong to by its length: it has a value
    for each point, or for each edge of the bins, one more."""
    lengths = {length for length in field.shape if length != 1} or {1}
    return [index for index, size in enumerate(sizes) if size in lengths or size > 1 and size + 1 in lengths]


def _only_place(field: h5py.Dataset, sizes: tuple[int, ...]) -> int | None:
    """The one dimension that a list with a value for each point can belong to."""
    places = _places(field, sizes)
    return places[0] if len(places) == 1 and field.size == sizes[places[0]] else None


def _runs_one_way(field: h5py.Dataset) -> bool | None:
    """Whether the values only rise or only fall, as in a scan; None for one
    value throughout. True where they cannot be read: _axis says why."""
    if not h5_is_list(field):
        return False
    try:
        values, there = h5_list(field, np.float64)
    except (ValueError, OSError):
        return True
    steps = np.diff(values[there & np.isfinite(values)])
    if steps.size and not steps.any():
        return None
    return bool(np.all(steps > 0) or np.all(steps < 0))


def _the_axis(lists: dict[str, bool]) -> str:
    """Of the lists for one dimension (whether each runs one way) its axis:
    the only energies that do, or the only list; "" where it is not clear."""
    energies = [name for name, one_way in lists.items() if one_way and _plain(name) in _ENERGIES]
    names = energies or [*lists]
    return names[0] if len(names) == 1 else ""


def _marked_axes(lists: dict[str, h5py.Dataset], sizes: tuple[int, ...]) -> dict[int, list[str]]:
    """The dimensions of the lists that older files mark with axis=1, 2 …. 1 is
    the first dimension in most definitions (NXstxm, NXiqproc), the last in
    some (NXtofraw), and some files count from 0: the lengths decide. A list
    that they leave two dimensions has no clear place."""
    marks = {
        name: number for name, field in lists.items()
        if (number := _single(h5_attribute(field, "axis"))) is not None
    }
    ways = [
        way for way in (
            {name: number - 1 for name, number in marks.items()},
            {name: len(sizes) - number for name, number in marks.items()},
            marks,
        )
        if all(index in _places(lists[name], sizes) for name, index in way.items())
    ]
    found: dict[int, list[str]] = defaultdict(list)
    for name in marks:
        places = {way[name] for way in ways}
        if len(places) == 1:
            found[places.pop()].append(name)
    for index, names in found.items():
        primary = [name for name in names if _single(h5_attribute(lists[name], "primary")) == 1]
        found[index] = primary if len(primary) == 1 else names
    return found
