"""What reading an HDF5 file needs, whatever is in it: texts, units and
attributes as Python values, and its groups, datasets and links."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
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
                if h5_never_written(obj):
                    return  # 0 eV, say, was nobody's photon energy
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


@contextmanager
def _h5_source(h5: h5py.File, name: str, dataset: str, gone: list[str]) -> Iterator[h5py.Dataset | None]:
    """The dataset that a virtual one of ``h5`` takes values from, in the file it
    names ("." for ``h5`` itself). None when it is not there; the files it lacks
    are added to ``gone``, also those that a link leads to from there."""
    if name != "." and linked_online_only(h5, name):
        raise ValueError(f"its values are in {name}, which is online only: download it first")
    lacking: list[str] = []
    with ExitStack() as opened:
        file = h5 if name == "." else None
        for path in linked_file(h5, name) if file is None else ():
            try:
                file = opened.enter_context(h5py.File(path, "r"))
                break
            except (OSError, KeyError, RuntimeError):
                continue
        source = None if file is None else h5_get(file, dataset, lacking)
        if waiting := next((one for one in lacking if one.endswith(ONLINE_ONLY)), ""):
            raise ValueError(f"its values are in {waiting.removesuffix(ONLINE_ONLY)}, which is online only: download it first")
        if not isinstance(source, h5py.Dataset):
            gone += lacking or [dataset if name == "." else name]
            source = None
        yield source


def h5_list(ds: h5py.Dataset, dtype) -> tuple[np.ndarray, np.ndarray]:
    """The values of a list, and which of them were written. An error when
    some are in files that are not there."""
    written = h5_written(ds, 0)
    if written is not None and written.files:
        raise ValueError(files_not_there(written.files))
    values = np.asarray(ds[()], dtype).ravel()
    return values, np.ones(values.size, dtype=bool) if written is None else ~written.never.ravel()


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


# ------------------------------------------------- what was never written
@dataclass(frozen=True)
class Written:
    """Which images of a stack (the axes before the last two), or which values
    of a list, an HDF5 file has. HDF5 gives its fill value, mostly zero, for
    all the others, and no error tells it: they are no measurement."""

    some: np.ndarray  # a part of it is there, or all
    gaps: np.ndarray  # a part of it was never written
    gone: np.ndarray  # a part of it is in a file that is not there
    files: list[str]  # the files that are not there

    @property
    def whole(self) -> np.ndarray:
        return self.some & ~self.gaps & ~self.gone

    @property
    def never(self) -> np.ndarray:
        return ~self.some & ~self.gone


def h5_written(ds: h5py.Dataset, image_axes: int = 2) -> Written | None:
    """What was written of a dataset, by images, or with ``image_axes`` 0 by
    values: of a scan that was stopped, or still runs, the file can have the room
    for all. Of a virtual dataset, in the files that it takes its values from.
    None when all was, or when it can not be told; an error when nothing is
    there, as the files are not."""
    if not ds.size:
        return None
    files: list[str] = []
    try:
        found = _pieces(ds, image_axes, files, _LINKS_MOST)
    except (AttributeError, RuntimeError):
        return None  # an older h5py, or a file that does not say
    if found is None:
        return None
    pieces, steps = found
    every = [np.arange(size) for size in ds.shape]
    some, gaps, gone = _by_image(pieces, steps, every, ds.shape, max(0, ds.ndim - image_axes))
    if files and not some.any():  # nothing but zeros, of 35 GB in one case
        raise ValueError(files_not_there(files))
    written = Written(some, gaps, gone, files)
    return None if written.whole.all() and not files else written


def h5_never_written(ds: h5py.Dataset) -> bool:
    """Whether a dataset was made and no value of it was ever written."""
    written = h5_written(ds, 0)
    return written is not None and bool(written.never.all())


def _pieces(
    ds: h5py.Dataset, image_axes: int, files: list[str], links: int
) -> tuple[np.ndarray, tuple[int, ...]] | None:
    """For the pieces a dataset is stored in, whether each has something, a
    gap, or a part in a file that is not there (the fields of Written); and the
    size of a piece. None when all was written."""
    if ds.is_virtual:
        lead = max(0, ds.ndim - image_axes)
        pieces = _pieces_of_sources(ds, lead, image_axes, files, links)
        return pieces.reshape(*pieces.shape, *(1,) * (ds.ndim - lead)), (1,) * lead + ds.shape[lead:]
    if ds.chunks is None:  # in one piece, made at the first write
        if ds.id.get_storage_size() > 0:
            return None
        return np.array([False, True, False]).reshape(3, *(1,) * ds.ndim), ds.shape
    grid = [-(-size // step) for size, step in zip(ds.shape, ds.chunks)]
    if ds.id.get_num_chunks() >= math.prod(grid):
        return None
    pieces = np.zeros((3, *grid), dtype=bool)
    pieces[1] = True

    def stored(chunk) -> None:
        at = tuple(start // step for start, step in zip(chunk.chunk_offset, ds.chunks))
        pieces[(0, *at)], pieces[(1, *at)] = True, False

    if hasattr(ds.id, "chunk_iter"):
        ds.id.chunk_iter(stored)
    else:
        for index in range(ds.id.get_num_chunks()):
            stored(ds.id.get_chunk_info(index))
    return pieces, ds.chunks


def _pieces_of_sources(ds: h5py.Dataset, lead: int, image_axes: int, files: list[str], links: int) -> np.ndarray:
    """:func:`_pieces` of a virtual dataset, by its images, over its ``lead``
    first axes. An image that it takes from nowhere was never written; a strip
    of one, as between two detectors, is meant to be empty."""
    found = np.zeros((3, *ds.shape[:lead]), dtype=bool)
    sources: dict[tuple[str, str], tuple] = {}  # (many images can come from one)
    for name, dataset, places, grows, known, selection in _taken_from(ds):
        if (name, dataset) not in sources:
            with _h5_source(ds.file, name, dataset, files) as source:
                shape = None if source is None else source.shape
                stored = None if source is None or not links else _pieces(source, image_axes, files, links - 1)
                sources[name, dataset] = shape, stored
        shape, stored = sources[name, dataset]
        part = np.array([shape is not None, False, shape is None])
        if shape is not None:
            taken, grows_there, known_there = _selected(selection, shape)
            if None not in (grows, grows_there):  # as far as there is something to take
                length = min(len(places[grows]), len(taken[grows_there]))
                places[grows], taken[grows_there] = places[grows][:length], taken[grows_there][:length]
            if stored is not None and known and known_there:
                part = _by_image(*stored, taken, [len(one) for one in places], lead)
        found[(slice(None), *np.ix_(*places[:lead]))] |= part.reshape(3, *part.shape[1:] or (1,) * lead)
    return found


def _taken_from(ds: h5py.Dataset) -> Iterator[tuple[str, str, list[np.ndarray], int | None, int, Any]]:
    """Where each part of a virtual dataset comes from, a file and a dataset in
    it; its places here, as :func:`_selected` gives them; the selection there."""
    for source in ds.virtual_sources():
        names, selection = (source.file_name, source.dset_name), source.src_space
        places, grows, block = _selected(source.vspace, ds.shape)
        numbers, along = range(1), None
        if grows is not None and "%b" in "".join(names):  # part 0 in the file with 0 for %b, part 1 in that with 1 …
            along, grows_there = places[grows], grows
            numbers, grows = range(-(-len(along) // block)), None
        for number in numbers:
            if along is not None:
                places[grows_there] = along[number * block : (number + 1) * block]
            name, dataset = (re.sub("%[b%]", lambda sign: "%" if sign[0] == "%%" else str(number), one) for one in names)
            yield name, dataset, list(places), grows, block, selection


def _selected(space, shape: tuple[int, ...]) -> tuple[list[np.ndarray], int | None, int]:
    """The indices that a selection takes along each axis of a dataset; the axis
    along which it has no end, None for none, and the length of a block there.
    That is 0 when the selection is not every combination of these indices: then
    which value goes where can not be told."""
    if space.get_select_type() == h5py.h5s.SEL_ALL:
        return [np.arange(size) for size in shape], None, 1
    if space.get_select_type() != h5py.h5s.SEL_HYPERSLABS or not space.is_regular_hyperslab():
        # Images 0, 2 and 5, say: in blocks, by their first and last corners.
        ends = np.moveaxis(space.get_select_hyper_blocklist().astype(np.int64), 2, 0)
        listed = [np.unique(np.concatenate([np.arange(low, high + 1) for low, high in np.unique(one, axis=0)])) for one in ends]
        return listed, None, int(math.prod(map(len, listed)) == space.get_select_npoints())
    # Every 4th image, say, of a detector that writes four files. (Without an
    # end is a count, or one block, of 2^64 - 1, and such a selection has no bounds.)
    taken, endless, length = [], None, 1
    for axis, (size, start, stride, count, block) in enumerate(zip(shape, *space.get_regular_hyperslab())):
        if h5py.h5s.UNLIMITED in (count, block):
            endless, length = axis, min(block, max(size, 1))
        stride, count, block = (min(number, size) for number in (stride, count, block))
        behind = np.arange(start, size) - start
        stride = max(stride, block, 1)  # (of one block it is just 1)
        taken.append(start + behind[(behind % stride < block) & (behind // stride < count)])
    return taken, endless, length


def _by_image(pieces: np.ndarray, steps, taken: list[np.ndarray], sizes, lead: int) -> np.ndarray:
    """:func:`_pieces` of the values ``taken`` from a dataset, indices along
    each of its axes, for the images of another that they fill one after the
    other: with ``sizes`` along its axes, ``lead`` of them before those of an image.
    (A list of images can fill a raster of them.)"""
    lengths = [len(one) for one in taken]
    for first in range(lead, len(sizes) + 1):  # the axes from here on together, where they are together there too
        for axis in range(len(lengths) + 1):
            if (math.prod(lengths[:axis]), math.prod(lengths[axis:])) == (math.prod(sizes[:first]), math.prod(sizes[first:])):
                at = [one // step for one, step in zip(taken, steps)]
                at[axis:] = map(np.unique, at[axis:])
                part = pieces[np.ix_(range(3), *at)].any(axis=tuple(range(axis + 1, len(at) + 1)))
                return part.reshape(3, *sizes[:first]).any(axis=tuple(range(lead + 1, first + 1)))
    return pieces.reshape(3, -1).any(axis=1)  # it does not tell which value goes where: any can be missing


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
