"""The part of an experiment file for other programs: a NeXus entry.

athina keeps an experiment in a layout of its own (:mod:`pyathina.project_io`).
Beside it, ``/entry`` shows the same folders and datasets under their names, as
general NeXus (https://www.nexusformat.org), which silx, nexusformat and others
plot with axes and units. The arrays are links to athina's own, stored once.
athina itself never reads this part. No application definition is named: what
one asks for, as the source of the light, athina does not know.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import xarray as xr
from h5py import h5a, h5d, h5g, h5o, h5p, h5s, h5t

from pyathina import __version__
from pyathina.analysis import ANALYSIS_METADATA_KEY, PROFILE_OPERATION_METADATA_KEY, history_in
from pyathina.experiment import (
    DRAWING_METADATA_KEY,
    ROOT_FOLDER_ID,
    USER_NOTE_METADATA_KEY,
    Experiment,
    ExperimentItem,
    named_pictures,
)
from pyathina.formatting import attrs_unit, no_unit, python_scalar, unit_inverted, unit_known
from pyathina.hdf5_writing import hdf5_text
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, SCRIPT_OPERATION_METADATA_KEY
from pyathina.spectrum_sets import curve_steps

LOGGER = logging.getLogger(__name__)

_TEXT = h5py.string_dtype(encoding="utf-8")
# The types of nearly all fields and attributes, in the file and in memory, and
# the space of a single value, made once: a quarter of the time of a field went into them.
_TYPES = {
    dtype: (h5t.py_create(dtype, logical=True), h5t.py_create(dtype))
    for dtype in (_TEXT, np.dtype(float), np.dtype(np.int64), np.dtype(bool))
}
_ONE = h5s.create(h5s.SCALAR)
# The value beside its name: fewer writes to the disk. 64 kB at most, and a text of a list takes twice its bytes here.
_COMPACT = h5p.create(h5p.DATASET_CREATE)
_COMPACT.set_layout(h5d.COMPACT)
_COMPACT.set_obj_track_times(False)  # as h5py has it
# Groups list what is in them as it was written, not by name: step 10 of a history after step 9.
_IN_ORDER = h5p.create(h5p.GROUP_CREATE)
_IN_ORDER.set_link_creation_order(h5p.CRT_ORDER_TRACKED | h5p.CRT_ORDER_INDEXED)
# A NeXus name has 63 characters at most.
MOST_LETTERS = 63
# Metadata longer than this (a map of labels) are in athina's own part only:
# letters of a text, bytes of numbers.
MOST_CHARACTERS = 100_000
# What NeXus gives a meaning of its own in a NXentry and in a NXdata: no
# folder, dataset or axis is called so.
ENTRY_NAMES = frozenset({
    "title", "experiment_identifier", "experiment_description", "experiment_documentation",
    "collection_identifier", "collection_description", "entry_identifier", "entry_identifier_uuid",
    "features", "definition", "definition_local", "start_time", "end_time", "duration",
    "collection_time", "run_cycle", "program_name", "revision", "pre_sample_flightpath",
    "notes", "thumbnail",
})
DATA_NAMES = frozenset({
    "data", "title", "note", "metadata", "coordinates", "history", "original",
    "errors", "offset", "scaling_factor",
})
# Metadata with a place of their own in a NXdata, and the drawing on the image.
_NOT_AS_FIELDS = frozenset({
    "units", "long_name", IMAGE_OPERATIONS_METADATA_KEY, SCRIPT_OPERATION_METADATA_KEY,
    ANALYSIS_METADATA_KEY, PROFILE_OPERATION_METADATA_KEY, USER_NOTE_METADATA_KEY, DRAWING_METADATA_KEY,
})
# Units as UDUNITS spells them, which NeXus asks for.
_UNIT_WORDS = {"px": "pixel", "pixels": "pixel", "deg": "degree", "degrees": "degree"}
_UNIT_SIGNS = {"\u00b5": "u", "\u03bc": "u", "\u00c5": "angstrom", "\u212b": "angstrom", "\u00b0": "degree"}
# (After NFKC, which makes one letter of the two for micro and for angstrom.)
_KNOWN_UNITS = frozenset(
    "pm \u00c5 nm \u03bcm um mm cm m meV eV keV fs ps ns \u03bcs us ms s min h Hz kHz MHz GHz THz K mK \u00b0C "
    "deg degree degrees \u00b0 mrad rad px pixel pixels \u03bcT uT mT T G kG Oe kOe A/m kA/m "
    "nA \u03bcA uA mA A mV V kV pA mbar counts cps % a.u. arb.u.".split()
) | {"arb. u.", "arb. units"}


def has_place_in_entry(item: ExperimentItem) -> bool:
    """Not a curve of texts: NeXus plots numbers."""
    return item.profile is None or item.profile.dtype.kind in "biufc"


def write_entry(
    h5: h5py.File, experiment: Experiment, path: Path, check: Callable[[], None], written: Callable[[], None]
) -> None:
    """Add ``/entry`` to the file ``h5`` that ``experiment`` was just written
    to, and will be at ``path``. ``check`` raises when the save is cancelled or
    its disk fails. Any other fault leaves the file without this part.
    ``written`` is called after each dataset."""
    try:
        # Without a name until it is complete: HDF5 drops it otherwise.
        entry = h5.create_group(None, track_order=True)
        _write_entry(entry, h5["datasets"], experiment, path, check, written)
        h5["entry"] = entry
        # Four and no more: with over eight attributes HDF5 moves them all to the
        # end of the file, where the Scan list of athina 1.71.0 and before does
        # not find the name of an experiment.
        _mark(h5.id, "NX_class", "NXroot")
        _mark(h5.id, "default", "entry")
        _mark(h5.id, "creator", "athina")
        _mark(h5.id, "file_time", datetime.now(timezone.utc).isoformat())
    except Exception as exc:  # noqa: BLE001 - the experiment itself is complete
        check()
        LOGGER.warning("%s is saved without its NeXus part: %s: %s", path.name, type(exc).__name__, exc)


def _write_entry(
    entry: h5py.Group,
    stored: h5py.Group,
    experiment: Experiment,
    path: Path,
    check: Callable[[], None],
    written: Callable[[], None],
) -> None:
    _mark(entry.id, "NX_class", "NXentry")
    _text(entry, "title", path.stem)
    _mark(_text(entry, "program_name", "athina"), "version", __version__)
    times = [time for item in experiment.items() for time in _times(item.metadata.get("timestamp"))]
    if times:
        # (No end_time: the files say when an image was taken or a scan began, not when all ended.)
        first = min(times, key=lambda time: time if time.tzinfo else time.replace(tzinfo=timezone.utc))
        _text(entry, "start_time", first.isoformat())

    items = [item for item in experiment.items() if has_place_in_entry(item)]
    inside: dict[str, dict[str, str]] = {}  # of each folder: what it holds, by id
    for one in experiment.folders():
        inside.setdefault(one.parent_id, {})[one.folder_id] = one.name
    for one in items:
        inside.setdefault(one.parent_id, {})[one.item_id] = one.name
    names = {ROOT_FOLDER_ID: "entry"}
    for folder_id, held in inside.items():
        taken = {*ENTRY_NAMES, "note", "notebooks"} if folder_id == ROOT_FOLDER_ID else {"title", "note"}
        names.update(zip(held, valid_names(held.values(), taken)))
    groups = {ROOT_FOLDER_ID: entry}

    def folder_group(folder_id: str) -> h5py.Group:
        if folder_id not in groups:
            folder = experiment.get_folder(folder_id)
            parent = folder_group(folder.parent_id)
            groups[folder_id] = _group(parent, names[folder_id], "NXcollection")
            _text(groups[folder_id], "title", folder.name)
        return groups[folder_id]

    for folder in experiment.folders():
        group = folder_group(folder.folder_id)
        if folder.note:
            _note(group, "note", folder.note)
    for item in items:
        check()
        name = names[item.item_id]
        _dataset(groups[item.parent_id], name, item, stored[item.item_id])
        # The first dataset is what a program shows when it opens the file.
        folder_id = item.parent_id
        while folder_id is not None and "default" not in groups[folder_id].attrs:
            _mark(groups[folder_id].id, "default", name)
            name = names[folder_id]
            folder_id = experiment.get_folder(folder_id).parent_id
        written()
    _notebooks(entry, experiment)


def _dataset(parent: h5py.Group, name: str, item: ExperimentItem, stored: h5py.Group) -> None:
    """One dataset of the experiment as a NXdata, with what is known of it."""
    if item.profile is not None:
        group = _data(parent, name, item.name, item.profile, stored["profile"])
    else:
        group = _data(parent, name, item.name, item.full_stack.data_array, stored["current"])
        if item.is_4d:
            _mark(group.id, "default_slice", _texts([str(item.current_chunk), "0", ".", "."]))
        if stored["original/data"] != group["data"]:
            original = item.original_stack.data_array
            _data(group, "original", f"{item.name}, original", original, stored["original"])
    metadata = item.metadata
    note = metadata.get(USER_NOTE_METADATA_KEY)
    if isinstance(note, Mapping) and note.get("text"):
        _note(group, "note", note["text"], date=note.get("created_utc"))
    if known := {key: value for key, value in metadata.items() if key not in _NOT_AS_FIELDS}:
        _fields(_group(group, "metadata", "NXcollection"), known)
    _history(group, item)


def _data(parent: h5py.Group, name: str, title: str, array: xr.DataArray, stored: h5py.Group) -> h5py.Group:
    """A NXdata with links to the ``stored`` values and axes of ``array``."""
    group = _group(parent, name, "NXdata")
    _text(group, "title", title)
    axes = valid_names(array.dims, set(DATA_NAMES))
    _mark(group.id, "signal", "data")
    _mark(group.id, "axes", _texts(axes))
    unit = str(array.attrs.get("units") or "")
    data = _link(group, "data", stored, "data", array.attrs.get("long_name") or title, unit)
    _mark(data, "interpretation", "spectrum" if array.ndim == 1 else "image")
    for index, (dim, axis) in enumerate(zip(array.dims, axes)):
        _mark(group.id, f"{axis}_indices", index)
        about = array.coords[dim].attrs
        _link(group, axis, stored, f"coords/{dim}/values", about.get("long_name") or dim, _unit(about))
    others = {
        str(key): {"value": array.coords[key].values, "units": _unit(array.coords[key].attrs)}
        for key in array.coords if key not in array.dims
    }
    if others:  # a temperature for each point
        _fields(_group(group, "coordinates", "NXcollection"), others)
    return group


def _link(group: h5py.Group, name: str, stored: h5py.Group, place: str, label: Any, unit: str) -> h5d.DatasetID:
    """A NeXus link to the array at ``place`` in ``stored``: a hard link, with
    that place as its target. The label has the unit in it, as silx shows the
    label alone."""
    array = h5d.open(stored.id, place.encode())
    label = str(label)
    if not no_unit(unit):
        _mark(array, "units", nexus_unit(unit))
        if not label.endswith(f"({unit})"):
            label = f"{label} ({unit})"
    _mark(array, "long_name", label)
    _mark(array, "target", f"{stored.name}/{place}")
    h5o.link(array, group.id, name.encode())
    return array


def _history(group: h5py.Group, item: ExperimentItem) -> None:
    """What was done to the dataset, oldest first: where a profile was
    measured, then its operations."""
    steps = history_in(item.metadata) if item.profile is None else curve_steps(item)
    analysis = item.metadata.get(ANALYSIS_METADATA_KEY)
    measured = [analysis] if isinstance(analysis, Mapping) else []
    if not (steps := [*measured, *steps]):
        return
    history = _group(group, "history", "NXcollection")
    for index, record in enumerate(steps, 1):
        kind = record.get("operation") or record.get("analysis_type") or "step"
        step = _group(history, valid_name(f"{index}_{kind}", set()), "NXprocess")
        _text(step, "program", "athina")
        _field(step, "sequence_index", index)
        # Only what the record has: which version made an old one is not known.
        if version := record.get("pyathina_version"):
            _text(step, "version", version)
        for time in _times(record.get("created_utc")):
            _text(step, "date", time.isoformat())
        _fields(_group(step, "parameters", "NXparameters"), record)


def _notebooks(entry: h5py.Group, experiment: Experiment) -> None:
    if not (notebooks := experiment.notebooks()):
        return
    group = _group(entry, "notebooks", "NXcollection")
    for notebook, name in zip(notebooks, valid_names((one.title for one in notebooks), set())):
        note = _note(
            group, name, notebook.text,
            markdown=notebook.markdown, description=notebook.title, date=notebook.created_utc,
        )
        pictures = named_pictures(notebook.pictures, notebook.text)
        names = valid_names(pictures, {"type", "description", "date", "data"})
        for (file_name, picture), name in zip(pictures.items(), names):
            one = _group(note, name, "NXnote")
            _text(one, "type", "image/png" if picture.startswith(b"\x89PNG") else "image/jpeg")
            _text(one, "file_name", file_name)
            _field(one, "data", np.frombuffer(picture, np.uint8))


def _note(
    parent: h5py.Group, name: str, text: Any, *, markdown: bool = False, description: str = "", date: Any = None
) -> h5py.Group:
    note = _group(parent, name, "NXnote")
    _text(note, "type", "text/markdown" if markdown else "text/plain")
    if description:
        _text(note, "description", description)
    for time in _times(date):
        _text(note, "date", time.isoformat())
    _text(note, "data", re.sub(r"\r\n?|\n", "\r\n", str(text)))  # as NXnote asks
    return note


def _fields(group: h5py.Group, values: Mapping) -> None:
    """Metadata as fields: numbers, texts, lists of them and values with a
    unit. What is nested deeper is JSON text; an empty value is left out."""
    fields = []
    for key, value in values.items():
        unit = ""
        if isinstance(value, Mapping) and "value" in value and isinstance(value.get("units"), str):
            value, unit = value["value"], value["units"]
        value = _field_value(value)
        if value is not None:
            fields.append((str(key), value, unit))
    for (key, value, unit), name in zip(fields, valid_names((key for key, *_ in fields), set())):
        field = _field(group, name, value)
        if not no_unit(unit):
            _mark(field, "units", nexus_unit(unit))
        if name != key:
            _mark(field, "long_name", key)


def _field_value(value: Any) -> Any:
    """``value`` as a field holds it, or None for one that has no place there."""
    if isinstance(value, np.generic):
        value = python_scalar(value)
    if value is None or isinstance(value, (bool, float, complex)):
        return value
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return value
    if isinstance(value, np.ndarray):
        if value.size and value.dtype.kind in "biufc":
            return value if value.nbytes <= MOST_CHARACTERS else None
        value = value.tolist()
    if isinstance(value, (list, tuple)) and value:
        kinds = {type(one) for one in value}
        if kinds == {type(None)}:
            return None
        if kinds <= {str, type(None)}:
            return _texts([one or "" for one in value])
        if kinds == {bool} or kinds <= {int, float, type(None)}:
            numbers = np.array([np.nan if one is None else one for one in value])
            if numbers.dtype.kind in "biuf":
                return numbers if numbers.nbytes <= MOST_CHARACTERS else None
    text = value if isinstance(value, str) else _json(value)
    return text if 0 < len(text) <= MOST_CHARACTERS else None


def _json(value: Any) -> str:
    plain = _plain(value)
    return plain if isinstance(plain, str) else json.dumps(plain, ensure_ascii=False)


def _plain(value: Any) -> Any:
    """``value`` for JSON; of a long array only its size."""
    if isinstance(value, np.generic):
        value = python_scalar(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _plain(one) for key, one in value.items()}
    if isinstance(value, np.ndarray):
        if value.size > MOST_CHARACTERS // 10:
            return f"array of {' x '.join(map(str, value.shape))}"
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value.isoformat() if isinstance(value, (date, datetime)) else str(value)


def valid_names(texts: Iterable[Any], used: set[str]) -> list[str]:
    """A NeXus name for each of ``texts``. One that is such a name already
    keeps it: ``Fe_2`` is never the second ``Fe``."""
    texts = [str(text) for text in texts]
    names = {index: valid_name(text, used) for index, text in enumerate(texts)
             if text not in used and valid_name(text, set()) == text}
    return [names[index] if index in names else valid_name(text, used) for index, text in enumerate(texts)]


def valid_name(text: Any, used: set[str]) -> str:
    """``text`` as a NeXus name that is not in ``used`` yet, and is then."""
    text = str(text).replace("\u00b5", "u").replace("\u03bc", "u")
    text = unicodedata.normalize("NFKD", text).replace("\u2212", "-").encode("ascii", "ignore").decode()
    # The signs of a polarization or a field; any other "-" only joins two words.
    text = text.replace("+", " plus ")
    text = re.sub(r"(?<=[A-Za-z0-9])-(?![A-Za-z0-9-])|(?<![A-Za-z0-9-])-(?=\.?[0-9])", " minus ", text)
    text = re.sub(r"[^A-Za-z0-9_.]+", "_", text).strip("_.") or "unnamed"
    name, number = _cut(text, MOST_LETTERS), 1
    while name in used:
        number += 1
        name = f"{_cut(text, MOST_LETTERS - len(str(number)) - 1)}_{number}"
    used.add(name)
    return name


def _cut(text: str, most: int) -> str:
    """``text`` without its middle: the number of an image stands at the end."""
    if len(text) <= most:
        return text
    end = most // 2
    return f"{text[:most - 1 - end].rstrip('_.')}_{text[-end:].lstrip('_.')}"


def _unit(about: Mapping) -> str:
    """The unit of an axis. One that is in its name only has to be known:
    "Energy (binding)" has none."""
    unit = attrs_unit(about)
    # (Also what athina itself counts with: radians, ev.)
    known = any(
        unicodedata.normalize("NFKC", one) in _KNOWN_UNITS or unit_known(one) for one in (unit, unit_inverted(unit))
    )
    return unit if known or str(about.get("units") or "").strip() else ""


def nexus_unit(unit: str) -> str:
    """``unit`` as NeXus and UDUNITS spell it."""
    unit = unit.strip()
    for sign, letters in _UNIT_SIGNS.items():
        unit = unit.replace(sign, letters)
    return _UNIT_WORDS.get(unit, unit)


def _times(value: Any) -> list[datetime]:
    """The times in a value of the metadata: a text, or one for each image.
    One without a time zone stays so."""
    if isinstance(value, Mapping):
        value = value.get("value")
    times = []
    for one in value if isinstance(value, (list, tuple)) else [value]:
        try:
            times.append(datetime.fromisoformat(str(one).strip().replace("Z", "+00:00")))
        except ValueError:
            pass
    return times


def _group(parent: h5py.Group, name: str, nx_class: str) -> h5py.Group:
    group = h5py.Group(h5g.create(parent.id, name.encode(), gcpl=_IN_ORDER))
    _mark(group.id, "NX_class", nx_class)
    return group


def _text(group: h5py.Group, name: str, text: Any) -> h5d.DatasetID:
    return _field(group, name, str(text))


def _field(group: h5py.Group, name: str, value: Any) -> h5d.DatasetID:
    """``group.create_dataset(name, data=value)`` in under half the time: a
    dataset of the experiment can have a hundred of these."""
    value, kind, in_memory, space = _for_hdf5(value)
    field = h5d.create(group.id, name.encode(), kind, space, _COMPACT if value.nbytes < 30_000 else None)
    field.write(h5s.ALL, h5s.ALL, value, in_memory)
    return field


def _mark(place: h5g.GroupID | h5d.DatasetID, name: str, value: Any) -> None:
    """``attrs[name] = value`` of a group or a field, a new attribute, in under
    half the time too."""
    value, kind, in_memory, space = _for_hdf5(value)
    h5a.create(place, name.encode(), kind, space).write(value, in_memory)


def _for_hdf5(value: Any) -> tuple[np.ndarray, h5t.TypeID, h5t.TypeID, h5s.SpaceID]:
    """``value`` as an array, its types in the file and in memory, its space."""
    # (Row by row without gaps, which the writing here asks for: a table can be a transposed one.)
    value = np.asarray(hdf5_text(value), dtype=_TEXT) if isinstance(value, str) else np.asarray(value, order="C")
    kind, in_memory = _TYPES.get(value.dtype) or (h5t.py_create(value.dtype, logical=True), h5t.py_create(value.dtype))
    return value, kind, in_memory, h5s.create_simple(value.shape) if value.shape else _ONE


def _texts(values: list[str]) -> np.ndarray:
    return np.array([hdf5_text(value) for value in values], dtype=_TEXT)
