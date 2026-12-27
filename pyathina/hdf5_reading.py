"""What reading an HDF5 file needs, whatever is in it: texts, units and
attributes as Python values, and its groups, datasets and links."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.file_checks import whole_path
from pyathina.formatting import python_scalar

_LINKS_MOST = 32  # one after the other; more lead round in a circle
ONLINE_ONLY = " (online only: download it first)"  # behind the name of a file


# ----------------------------------------------------------------- values
def _decoded(raw: bytes | str) -> str:
    """UTF-8, or what older programs wrote: of their "µm" the first sign was lost.
    (h5py gives text of any length as a str, with a surrogate for each such
    byte.) Only these are changed: a text cut within a sign keeps the others."""
    text = raw if isinstance(raw, str) else raw.decode("utf-8", "surrogateescape")
    return re.sub("[\udc80-\udcff]", lambda sign: chr(ord(sign[0]) - 0xDC00), text)


def decode_h5_value(value: Any) -> Any:
    if isinstance(value, (bytes, str)):
        return _decoded(value)
    if isinstance(value, h5py.Reference):
        # A pointer to another object of the file, as the axes of netCDF
        # files are attached with: it can be neither copied nor saved.
        return repr(value)
    if isinstance(value, tuple):  # a row of a compound array
        return tuple(
            decode_h5_value(v) if isinstance(v, (h5py.Reference, tuple)) else v
            for v in value
        )
    if isinstance(value, np.void) and value.dtype.names:
        return {
            str(field): decode_h5_value(value[field])
            for field in value.dtype.names
        }
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return decode_h5_value(value[()])
        if value.dtype.kind in {"S", "O", "U", "V", "c"}:
            return [decode_h5_value(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, (complex, np.complexfloating)):
        # Keep metadata JSON-friendly: complex scalars become [real, imag].
        return [float(value.real), float(value.imag)]
    if isinstance(value, np.generic):
        return decode_h5_value(python_scalar(value))
    return value


def h5_text(value: Any) -> str:
    """The text of an HDF5 attribute, or of a list of them."""
    if isinstance(value, (bytes, str)):
        return _decoded(value)
    if isinstance(value, h5py.Empty):
        return ""  # an attribute without a value: its unit was "Empty(dtype=…)"
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return h5_text(value[()])
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(h5_text(item) for item in value)
    return str(value)


def h5_attribute(node, name: str) -> Any:
    """An attribute; None without one, or of a kind h5py cannot read."""
    try:
        return node.attrs.get(name)
    except (OSError, TypeError, ValueError):
        return None


def h5_units(node) -> str:
    """The unit an HDF5 dataset names for its values; "" when it names none."""
    for key in ("units", "unit", "Units"):
        if key in node.attrs:
            unit = h5_attribute(node, key)
            return "" if unit is None else h5_text(unit).strip()
    return ""


def h5_attributes(node) -> dict[str, Any]:
    return {str(key): decode_h5_value(h5_attribute(node, key)) for key in node.attrs}


def h5_scalars_and_texts(group: h5py.Group, path: str = "") -> dict[str, Any]:
    """The single values and short texts in ``group``, which lies at
    ``path``, by their paths."""
    items: dict[str, Any] = {}

    def visitor(name: str, obj) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        try:
            if obj.ndim == 0 or obj.dtype.kind in {"S", "O", "U"} and obj.size <= 128:
                items[f"{path}/{name}"] = decode_h5_value(obj[()])
        except Exception:  # noqa: BLE001 - one that cannot be read
            pass

    group.visititems(visitor)
    return items


def is_numeric_dataset(obj) -> bool:
    try:
        return isinstance(obj, h5py.Dataset) and obj.shape is not None and np.issubdtype(obj.dtype, np.number)
    except TypeError:  # of a type that numpy does not have
        return False


def is_image_dataset(obj) -> bool:
    return is_numeric_dataset(obj) and obj.ndim in {2, 3, 4}


def h5_is_list(node) -> bool:
    """Whether an HDF5 dataset holds its values one after the other (a row
    or a column too)."""
    return isinstance(node, h5py.Dataset) and sum(size != 1 for size in node.shape or ()) <= 1


# -------------------------------------------------------- paths and links
def absolute_h5_path(path: str) -> str:
    path = str(path).strip()
    return path if path.startswith("/") else f"/{path}"


def h5_place(obj) -> tuple[str, int]:
    """The same for one group or dataset, by whichever path it was reached."""
    return obj.file.filename, h5py.h5o.get_info(obj.id).addr


def linked_file(h5: h5py.File, name: str) -> list[Path]:
    """Where HDF5 looks for a file that ``h5`` names: from its folder, else a
    full path's file beside it, then from the current folder, and last beside
    the file itself where ``h5`` was opened by a link to it (not on Windows)."""
    folder = Path(h5.filename).parent
    beside = Path(name).name if Path(name).is_absolute() else name
    places = [folder / name, folder / beside, Path(beside)]
    if os.name == "posix":
        places.append(Path(h5.filename).resolve().parent / beside)
    return places


def linked_online_only(h5: h5py.File, name: str) -> bool:
    """Whether a file that ``h5`` names, the first there is, waits for its download."""
    from pyathina.cloud_files import is_online_only  # (it loads Qt)

    return next((is_online_only(path) for path in linked_file(h5, name) if path.exists()), False)


def h5_source_gone(h5: h5py.File, name: str, dataset: str) -> list[str]:
    """The files a virtual dataset of ``h5`` lacks for ``dataset`` in the file it
    names, "." for ``h5`` itself, from where a link can lead to another; none
    when it is there."""
    if name != "." and linked_online_only(h5, name):
        raise ValueError(f"its values are in {name}, which is online only: download it first")
    gone: list[str] = []
    there = name == "." and h5_get(h5, dataset, gone) is not None
    for path in linked_file(h5, name) if name != "." else ():
        try:
            with h5py.File(path, "r") as source:
                there = h5_get(source, dataset, gone) is not None
            break
        except (OSError, KeyError, RuntimeError):
            continue
    if waiting := next((file for file in gone if file.endswith(ONLINE_ONLY)), ""):
        raise ValueError(f"its values are in {waiting.removesuffix(ONLINE_ONLY)}, which is online only: download it first")
    return [] if there else gone or [dataset if name == "." else name]


def h5_list(ds: h5py.Dataset, dtype) -> np.ndarray:
    """The values of a list. An error when they are in files that are not
    there: HDF5 gives zeros for them."""
    sources = {(source.file_name, source.dset_name) for source in ds.virtual_sources()} if ds.is_virtual else ()
    # (A pattern, with "%": HDF5 takes the files there are.)
    gone = [file for name, dataset in sources if "%" not in name + dataset for file in h5_source_gone(ds.file, name, dataset)]
    if gone:
        raise ValueError(files_not_there(gone))
    return np.asarray(ds[()], dtype).ravel()


def h5_get(group: h5py.Group, path: str, missing: list[str] | None = None, *, _links: int = _LINKS_MOST):
    """What lies at ``path``; None when nothing does, or a link leads nowhere.
    A link into a file that is online only is not followed: HDF5, and all of
    athina, would stand still until its download. The files that are not there
    are added to ``missing``, that one too."""
    place = group.file["/"] if path.startswith("/") else group
    try:
        for name in path.split("/"):
            if name in ("", "."):
                continue
            if not isinstance(place, h5py.Group):
                return None
            link = place.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                place = h5_get(place, link.path, missing, _links=_links - 1) if _links else None
                continue
            outside = isinstance(link, h5py.ExternalLink)
            if outside and (gone := _not_to_follow(place.file, link, _links)):
                if missing is not None:
                    missing.extend(gone)
                return None
            place = place.get(name)
            if place is None and outside and missing is not None:
                missing.append(link.filename)
    except (OSError, RuntimeError, ValueError):  # damaged
        return None
    return place


def _not_to_follow(h5: h5py.File, link: h5py.ExternalLink, links: int) -> list[str]:
    """The files for which a link is not followed: its own when that is online
    only, or those that the links in it lead to."""
    if linked_online_only(h5, link.filename):
        return [f"{link.filename}{ONLINE_ONLY}"]
    gone: list[str] = []
    for path in linked_file(h5, link.filename) if links else ():
        try:
            with h5py.File(path, "r") as other:
                h5_get(other, link.path, gone, _links=links - 1)
            break
        except (OSError, RuntimeError, ValueError):
            continue
    return gone


def visit_h5_items(h5: h5py.File, visitor, missing: list[str] | None = None) -> None:
    """``h5.visititems(visitor)``, then the groups and datasets that only
    links lead to: the images of a beamline's master file are in files of
    their own. Each object once, by its path in this file, a group before
    what is in it. ``missing``: see :func:`h5_get`."""
    files: dict[str, str] = {}  # the same file, however its links spell it
    seen: set[tuple[str, int]] = set()

    def take(path: str, obj) -> bool:
        """Show a group or dataset to the visitor, if it is a new one."""
        if not isinstance(obj, (h5py.Group, h5py.Dataset)):
            return False  # a named type, or a link that leads nowhere
        # Not its hash, nor ==: they change when its file is opened again.
        file, address = h5_place(obj)
        if file not in files:
            files[file] = str(whole_path(file))
        place = (files[file], address)
        if place in seen:
            return False
        seen.add(place)
        visitor(path, obj)
        return True

    def visit(top: str) -> None:
        groups = [top]

        def each(name: str, obj) -> None:
            if take(f"{top}{name}", obj) and isinstance(obj, h5py.Group):
                groups.append(f"{top}{name}/")

        h5[top or "/"].visititems(each)
        for path in groups:
            group = h5[path or "/"]
            for name in group:
                if isinstance(group.get(name, getlink=True), h5py.HardLink):
                    continue
                obj = h5_get(group, name, missing)
                if take(f"{path}{name}", obj) and isinstance(obj, h5py.Group):
                    visit(f"{path}{name}/")

    take("", h5["/"])
    visit("")


def files_not_there(files: list[str], relation: str = "") -> str:
    """"raw_1.h5 and 2 more are not there or cannot be read"."""
    files = list(dict.fromkeys(files))
    if len(files) == 1:
        return f"{files[0]}{relation} is not there or cannot be read"
    return f"{files[0]} and {len(files) - 1} more{relation} are not there or cannot be read"


def files_linked_to(missing: list[str]) -> str:
    """What to say of the files an HDF5 file links to that are ``missing``
    (h5_get); "" of none."""
    return files_not_there(missing, ", to which it links,") if missing else ""
