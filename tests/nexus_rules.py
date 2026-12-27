"""The rules of the NeXus manual for the classes athina writes: a small
validator for the tests. ``broken_rules(h5)`` lists what a file breaks."""

from __future__ import annotations

import re
from datetime import datetime

import h5py
import numpy as np

NAME = re.compile(r"[a-zA-Z0-9_]([a-zA-Z0-9_.]*[a-zA-Z0-9_])?")
# What each class may contain. Any of them: these, as NXobject has them.
ANYWHERE = {"NXcollection", "NXdata", "NXlog", "NXnote", "NXparameters"}
GROUPS = {
    "NXentry": ANYWHERE | {
        "NXuser", "NXsample", "NXinstrument", "NXmonitor", "NXprocess", "NXsubentry",
    },
    "NXdata": ANYWHERE,
    "NXnote": ANYWHERE,
    "NXprocess": ANYWHERE,
    "NXparameters": ANYWHERE,
}  # a NXcollection: anything
# The fields that a class names, and what each holds.
TEXT, TIME, COUNT, ANY = "text", "time", "count", "any"
FIELDS = {
    "NXentry": {
        "title": TEXT, "program_name": TEXT, "start_time": TIME, "end_time": TIME,
        "definition": TEXT, "duration": COUNT, "run_cycle": TEXT, "revision": TEXT,
    },
    "NXnote": {
        "author": TEXT, "date": TIME, "type": TEXT, "file_name": TEXT, "description": TEXT,
        "sequence_index": COUNT, "data": ANY,
    },
    "NXprocess": {"program": TEXT, "sequence_index": COUNT, "version": TEXT, "date": TIME},
}
INTERPRETATIONS = {"scalar", "spectrum", "image", "rgb-image", "rgba-image", "hsl-image", "hsla-image", "cmyk-image", "vertex"}


def text_of(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def children(group: h5py.Group, nx_class: str) -> dict[str, h5py.Group]:
    return {
        name: child for name, child in group.items()
        if isinstance(child, h5py.Group) and child.attrs.get("NX_class") == nx_class
    }


def default_data(h5: h5py.File) -> h5py.Group | None:
    """The NXdata at the end of the @default chain, as a program that opens
    the file finds it."""
    group: h5py.Group = h5
    while group.attrs.get("NX_class") != "NXdata":
        if "default" not in group.attrs:
            return None
        group = group[group.attrs["default"]]
    return group


def broken_rules(h5: h5py.File) -> list[str]:
    broken: list[str] = []
    if h5.attrs.get("NX_class") != "NXroot":
        broken.append("/: no NXroot")
    entries = children(h5, "NXentry")
    if not entries:
        broken.append("/: no NXentry")
    for entry in entries.values():
        _check(entry, broken)
    return broken


def _check(group: h5py.Group, broken: list[str]) -> None:
    def rule(kept: bool, what: str) -> None:
        if not kept:
            broken.append(f"{group.name}: {what}")

    nx_class = group.attrs.get("NX_class")
    rule(isinstance(nx_class, str), "no NX_class")
    if "default" in group.attrs:
        rule(group.attrs["default"] in group, "@default names nothing in it")
    fields = FIELDS.get(nx_class, {})
    for name, child in group.items():
        rule(bool(NAME.fullmatch(name)) and len(name) <= 63, f"the name {name!r}")
        if isinstance(child, h5py.Dataset):
            _check_field(name, child, fields.get(name, ANY), nx_class, rule)
            continue
        rule(name not in fields, f"{name} is a group, not a field")
        rule(nx_class not in GROUPS or child.attrs.get("NX_class") in GROUPS[nx_class], f"{name} in a {nx_class}")
        _check(child, broken)
    if nx_class == "NXdata":
        _check_data(group, rule)
    if nx_class == "NXnote" and text_of(group["type"][()]).startswith("text/"):
        rule(not re.search(r"(?<!\r)\n|\r(?!\n)", text_of(group["data"][()])), "lines of text without CR LF")
    if nx_class == "NXcollection" and (steps := children(group, "NXprocess")):
        indices = sorted(int(step["sequence_index"][()]) for step in steps.values())
        rule(indices == list(range(1, len(steps) + 1)), f"steps numbered {indices}")


def _check_field(name: str, field: h5py.Dataset, kind: str, nx_class: str, rule) -> None:
    if kind in (TEXT, TIME):
        rule(h5py.check_string_dtype(field.dtype) is not None and field.shape == (), f"{name} is no text")
    if kind == TIME:
        try:
            datetime.strptime(text_of(field[()])[:19], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            rule(False, f"{name} is no ISO 8601 time")
    if kind == COUNT:
        rule(field.dtype.kind in "iu" and int(field[()]) >= 1, f"{name} is no positive integer")
    if nx_class in ("NXnote", "NXprocess"):
        rule(name in FIELDS[nx_class], f"{name} is not a field of {nx_class}")
    for attribute in ("units", "long_name", "target", "interpretation"):
        if attribute in field.attrs:
            rule(isinstance(field.attrs[attribute], str) and bool(field.attrs[attribute]), f"{name}@{attribute}")
    rule(field.attrs.get("interpretation", "image") in INTERPRETATIONS, f"{name}@interpretation")
    if "target" in field.attrs:
        target = field.attrs["target"]
        rule(target.startswith("/") and field.file.get(target) == field, f"{name} is not its target")


def _check_data(group: h5py.Group, rule) -> None:
    signal = group.attrs.get("signal")
    field = group.get(signal) if isinstance(signal, str) else None
    rule(isinstance(field, h5py.Dataset), "no signal")
    if not isinstance(field, h5py.Dataset):
        return
    rule(field.ndim >= 1 and (field.dtype.kind in "iufc"), "the signal is no array of numbers")
    axes = group.attrs.get("axes")
    if not isinstance(axes, np.ndarray) or axes.shape != (field.ndim,):
        rule(False, "@axes does not name each dimension")
        return
    rule(len(set(axes)) == len(axes), "one axis twice")
    for position, axis in enumerate(axes):
        if axis == ".":
            continue
        if not isinstance(group.get(axis), h5py.Dataset):
            rule(False, f"no axis {axis}")
            continue
        indices = np.atleast_1d(group.attrs.get(f"{axis}_indices", position))
        rule(indices.dtype.kind in "iu" and list(indices) == [position], f"{axis}_indices")
        rule(group[axis].shape in ((field.shape[position],), (field.shape[position] + 1,)), f"the length of {axis}")
    for name in group.attrs:
        if name.endswith("_indices"):
            rule(name.removesuffix("_indices") in group, f"@{name} of no field")
    if "default_slice" in group.attrs:
        chosen = [str(one) for one in group.attrs["default_slice"]]
        rule(len(chosen) == field.ndim, "@default_slice")
        rule(all(one == "." or 0 <= int(one) < size for one, size in zip(chosen, field.shape)), "@default_slice")
    for name, one in group.items():
        if name.endswith("_errors"):
            rule(one.shape == group[name.removesuffix("_errors")].shape, f"the shape of {name}")
