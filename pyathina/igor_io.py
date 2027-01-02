"""Import Igor Pro experiments (HDF5 ``.h5xp`` and packed ``.pxp``) and
calibrated numeric waves (``.ibw``)."""

from __future__ import annotations

import io
import itertools
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO

import h5py
import numpy as np
import xarray as xr

from pyathina import complex_data, ondemand
from pyathina.experiment import Experiment
from pyathina.hdf5_reading import files_linked_to, h5_get, h5_place
from pyathina.io import IMPORT_NOTE_KEY, import_remarks, load_h5_dataset, load_ptycho_transmission_map
from pyathina.models import AXES_3D, AXES_4D, ImageStack
from pyathina.nexus_reading import Contents
from pyathina.softimax_ptycho import is_softimax_ptycho_file


IGOR_SOURCE_FORMAT_KEY = "source_format"
IGOR_WAVE_METADATA_KEY = "igor_wave"
IGOR_PACKED_DATA_PATH = "/Packed Data"
# Experiment metadata of an imported packed experiment: the waves left out,
# each {"path": Igor path, "reason": "text wave", ...}.
IGOR_SKIPPED_WAVES_KEY = "igor_skipped_waves"
# Of an HDF5 file or athina experiment that is damaged: what could not be
# read, each {"path": …, "reason": …}.
UNREAD_DATASETS_KEY = "unread_datasets"

# Packed experiment records read (Igor Technical Note PTN003); the others
# (variables, history, procedures, notebooks, ...) are skipped unread.
_PACKED_WAVE_RECORD = 3
_PACKED_FOLDER_START_RECORD = 9
_PACKED_FOLDER_END_RECORD = 10
# Igor Pro 9 keeps its larger waves (from about 100 MB) in two kinds of
# record that no technical note describes: a header (binary wave version 6,
# or 8 with a long name) and the values in blocks. Worked out from files
# Igor 9.05 wrote with known waves (2026-12-18), see _wave6_header.
_PACKED_WAVE6_HEADER_RECORD = 43
_PACKED_WAVE6_DATA_RECORD = 44
_WAVE6_HEADER_BYTES = 324
# A block of values: wave id (int32), first point (int64), number of points
# (int64), bytes (int32), then the values, rows fastest.
_WAVE6_BLOCK_HEAD = "iqqi"
_WAVE6_BLOCK_HEAD_BYTES = 24
_WAVE6_LABEL_BYTES = 32
# Igor's number-type flag for complex waves.
_IGOR_COMPLEX_TYPE = 0x01
# That for 64-bit integers (Igor Pro 7 and later).
_IGOR_INT64_TYPE = 0x80
# Number types of waves of references, to data folders and to other waves.
_IGOR_REFERENCE_TYPES = (256, 16384)
# Version 5 and 7 binary waves (Igor Technical Note TN003): a 64-byte binary
# header and a 320-byte wave header, then the data.
_WAVE5_HEADER_BYTES = 384
# Payload entry for the long name of a version 7 wave (read with the wave).
_LONG_NAME_KEY = "pyathina_long_name"
# A wave's texts from before Igor 7 are in the encoding of the computer it was
# saved on: this byte of a version 5 wave says which (1 Mac, 2 Windows, 0 not
# said), else the byte order (big-endian: a PowerPC Mac).
_WAVE5_PLATFORM_AT = 64 + 228
# Igor 6.3 to 9 write the encodings of a wave's texts into bytes that were
# kept free (zero) before: 1 UTF-8, 2 Mac OS Roman, 3 Windows. A wave made
# by Igor 9 on a Mac has 1 in five of them.
_WAVE5_SAID_ENCODINGS_AT = (64 + 23, 64 + 24, 64 + 25, 64 + 229, 64 + 230, 64 + 231)
_OLD_ENCODING_KEY = "pyathina_old_encoding"
# The id of what a plain HDF5 file holds: this and its path in the file, so that
# another reading of the file, which may have grown, finds it. (Not the path
# alone: with_new_ids would change it where the metadata say it.)
H5_ID_PREFIX = "h5:"


def load_browsable_experiment(path: str | Path) -> Experiment:
    """Load a supported external experiment for read-only browsing."""
    source = Path(path).expanduser()
    suffix = source.suffix.casefold()
    if suffix == ".h5xp":
        return load_h5xp_experiment(source)
    if suffix == ".pxp":
        return load_pxp_experiment(source)
    if suffix == ".ibw":
        experiment = Experiment()
        payload = _load_binary_wave(source)
        source_data = np.asarray(payload["wave"]["wData"])
        if source_data.ndim == 1:
            profile = _ibw_payload_to_profile(source, payload)
            experiment.add_profile(
                profile,
                name=str(profile.name or source.stem),
                kind="Igor wave",
                parent_id=experiment.root_folder_id,
            )
        else:
            stack = _ibw_payload_to_stack(source, payload, dtype=np.float32)
            experiment.add_stack(
                stack,
                name=stack.name,
                kind="Igor wave",
                parent_id=experiment.root_folder_id,
            )
        return experiment

    from pyathina.project_io import load_experiment_hdf5
    from pyathina.project_io import READABLE_PROJECT_FORMATS

    with h5py.File(source, "r") as h5:
        file_format = _text(h5.attrs.get("pyathina_format"))
    if file_format in READABLE_PROJECT_FORMATS:
        unread: list[dict[str, str]] = []
        experiment = load_experiment_hdf5(source, unread=unread)
        experiment.metadata[UNREAD_DATASETS_KEY] = unread
        return experiment
    return load_hdf5_dataset_experiment(source)


def load_hdf5_dataset_experiment(path: str | Path) -> Experiment:
    """Create a browsable experiment from numeric HDF5 image datasets. Of a
    NeXus file what it calls its data comes first, spectra too; the folder
    "Other arrays" has the rest."""
    source = Path(path).expanduser()
    experiment = Experiment()
    links = ""
    if is_softimax_ptycho_file(source):
        # As Load: its transmission map, not the gigabytes of detector
        # frames that a link leads to.
        _add_h5_data(experiment, load_ptycho_transmission_map(source))
    else:
        with h5py.File(source, "r") as h5:
            contents = Contents(h5)
            links = files_linked_to(contents.missing)
            for place, reason in contents.left_out:
                _note_unread(experiment, place, reason)
            for signal in contents.first:
                _import_h5_dataset(contents, signal.path, experiment, experiment.root_folder_id, source)
            if not contents.first:
                _import_hdf5_dataset_group(contents, h5, experiment, experiment.root_folder_id, source)
            elif contents.others or contents.images:
                folder = experiment.create_folder("Other arrays", parent_id=experiment.root_folder_id)
                if not _import_hdf5_dataset_group(contents, h5, experiment, folder.folder_id, source):
                    experiment.remove_folder(folder.folder_id)
    if not experiment.items():
        unread = unread_datasets_text(experiment.metadata.get(UNREAD_DATASETS_KEY, []))
        why = "; ".join(filter(None, [links, unread]))
        raise ValueError(
            "No numeric 2D or 3D image datasets were found in this HDF5 file"
            + (f" ({why})." if why else ".")
        )
    remarks = import_remarks(
        item.profile if item.full_stack is None else item.full_stack for item in experiment.items()
    ).removeprefix("; ")
    note = "; ".join(filter(None, [links and f"{source.name}: {links}", remarks]))
    if note:  # what the file lacks
        experiment.metadata[IMPORT_NOTE_KEY] = note
    return experiment


def _free_folder_name(experiment: Experiment, name: str, parent_id: str) -> str:
    """The folder's name for an HDF5 group. Case and outer spaces make no
    difference to athina, as they do to HDF5: "Run" and "run" are two."""
    used = {folder.name.casefold() for folder in experiment.folders(parent_id)}
    base = name.strip() or "Untitled"
    names = itertools.chain([base], (f"{base}_{n}" for n in itertools.count()))
    return next(free for free in names if free.casefold() not in used)


def _note_unread(experiment: Experiment, path: str, reason: str) -> None:
    experiment.metadata.setdefault(UNREAD_DATASETS_KEY, []).append({"path": path, "reason": reason})


def _add_h5_data(
    experiment: Experiment, data: ImageStack | xr.DataArray, name: str = "", parent_id: str | None = None,
    item_id: str | None = None,
) -> None:
    more = {"kind": "HDF5 dataset", "parent_id": parent_id, "item_id": item_id}
    if isinstance(data, ImageStack):
        experiment.add_stack(data, name=name or data.name, **more)
    else:
        experiment.add_profile(data, name=name or str(data.name), **more)


def _import_h5_dataset(
    contents: Contents, path: str, experiment: Experiment, parent_id: str, source: Path, name: str = ""
) -> int:
    """One dataset into a folder, if it can be read and holds something."""
    try:
        data = load_h5_dataset(source, path, contents=contents)
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - the others are whole
        _note_unread(experiment, path, str(exc))
        return 0
    if isinstance(data, ImageStack) and not data.data.size:  # none of its images was ever written
        return 0
    _add_h5_data(experiment, data, name, parent_id, f"{H5_ID_PREFIX}{path}")
    return 1


def _import_hdf5_dataset_group(
    contents: Contents,
    group: h5py.Group,
    experiment: Experiment,
    parent_id: str,
    source: Path,
    path: str = "",
    above: tuple[h5py.Group, ...] = (),
) -> int:
    """The images in ``group``, with its groups as folders; how many. Not
    those that a NeXus file calls its data, which have come before."""
    imported = 0
    above = (*above, group)
    for name in group:
        obj = h5_get(group, name)
        if isinstance(obj, h5py.Group):
            if obj in above:  # a link back up
                continue
            folder = experiment.create_folder(
                _free_folder_name(experiment, name, parent_id), parent_id=parent_id,
                folder_id=f"{H5_ID_PREFIX}{path}/{name}",
            )
            child_imported = _import_hdf5_dataset_group(
                contents,
                obj,
                experiment,
                folder.folder_id,
                source,
                f"{path}/{name}",
                above,
            )
            if child_imported:
                imported += child_imported
            else:
                experiment.remove_folder(folder.folder_id)
            continue
        # Not obj.name: of a linked dataset, that is its name in its own file.
        dataset_path = f"{path}/{name}"
        if dataset_path not in contents.signals and (not _is_numeric_wave(obj) or not obj.size):
            continue
        signal = contents.signals.get(dataset_path)
        if signal in contents.first or signal is None and h5_place(obj) in contents.first_places:
            continue
        imported += _import_h5_dataset(contents, dataset_path, experiment, parent_id, source, name)
    return imported


def load_h5xp_experiment(path: str | Path) -> Experiment:
    """Import an Igor Pro ``.h5xp`` experiment hierarchy: 1D waves as
    profiles, 2D to 4D waves as image datasets. Text and empty waves are left
    out and listed, as by :func:`load_pxp_experiment`."""
    source = Path(path).expanduser()
    experiment = Experiment()
    with h5py.File(source, "r") as h5:
        file_attrs = _h5_attrs(h5)
        _import_h5_group(
            h5,
            experiment,
            experiment.root_folder_id,
            source,
            file_attrs,
        )
    if not experiment.items():
        raise ValueError(
            "No numeric Igor waves were found in this H5XP file"
            + _nothing_imported(experiment)
        )
    return experiment


def load_h5xp_packed_data_experiment(path: str | Path) -> Experiment:
    """Import numeric Igor waves from the ``/Packed Data`` group only."""
    source = Path(path).expanduser()
    experiment = Experiment()
    with h5py.File(source, "r") as h5:
        if IGOR_PACKED_DATA_PATH not in h5:
            raise ValueError(
                f"Igor H5XP file does not contain {IGOR_PACKED_DATA_PATH}."
            )
        packed_data = h5[IGOR_PACKED_DATA_PATH]
        if not isinstance(packed_data, h5py.Group):
            raise ValueError(
                f"Igor H5XP path {IGOR_PACKED_DATA_PATH} is not a group."
            )
        file_attrs = _h5_attrs(h5)
        _import_h5_group(
            packed_data,
            experiment,
            experiment.root_folder_id,
            source,
            file_attrs,
            excluded_group_paths={f"{IGOR_PACKED_DATA_PATH}/Packages"},
        )
    if not experiment.items():
        raise ValueError(
            "No numeric Igor waves were found in /Packed Data"
            + _nothing_imported(experiment)
        )
    return experiment


def load_pxp_experiment(path: str | Path, *, skip_packages: bool = False) -> Experiment:
    """Import the data folders and numeric waves of an Igor Pro packed
    experiment (``.pxp``).

    1D waves become profiles; 2D to 4D waves become image datasets, Igor's
    chunks the chunk axis t; complex waves stay complex. Scaling, units,
    dimension labels and the wave note are kept as for ``.ibw`` files. Text
    and empty waves are left out and listed in
    ``experiment.metadata[IGOR_SKIPPED_WAVES_KEY]``
    (see :func:`skipped_waves_summary`); data folders without numeric waves
    are omitted. Variables, procedures, notebooks and the history are not
    read.
    """
    source = Path(path).expanduser()
    experiment = Experiment()
    skipped: list[dict[str, str]] = []
    created: list[str] = []
    with source.open("rb") as handle:
        records, cut_off, byte_order = _packed_records(handle, source)
        blocks = _wave6_blocks(handle, records)
        # (folder id, Igor path) from root to the current data folder.
        folders = [(experiment.root_folder_id, "root")]
        for record_type, superseded, offset, size in records:
            if record_type == _PACKED_FOLDER_START_RECORD:
                handle.seek(offset)
                name = _text(handle.read(size), _byte_order_encoding(byte_order)).strip() or "Untitled"
                parent_id, parent_path = folders[-1]
                folder = next(
                    (
                        child
                        for child in experiment.folders(parent_id)
                        if child.name.casefold() == name.casefold()
                    ),
                    None,
                )
                if folder is None:
                    folder = experiment.create_folder(name, parent_id=parent_id)
                    created.append(folder.folder_id)
                folders.append(
                    (folder.folder_id, f"{parent_path}:{_igor_path_name(name)}")
                )
            elif record_type == _PACKED_FOLDER_END_RECORD:
                if len(folders) > 1:
                    folders.pop()
            elif record_type == _PACKED_WAVE_RECORD and not superseded:
                parent_id, parent_path = folders[-1]
                _import_packed_wave(
                    experiment,
                    handle,
                    offset,
                    size,
                    source,
                    parent_id,
                    parent_path,
                    skipped,
                )
            elif record_type == _PACKED_WAVE6_HEADER_RECORD and not superseded:
                parent_id, parent_path = folders[-1]
                _import_packed_wave6(
                    experiment,
                    handle,
                    offset,
                    size,
                    blocks,
                    source,
                    parent_id,
                    parent_path,
                    skipped,
                )
    if skip_packages:
        # Open leaves out Igor's root:Packages (the procedures' own waves),
        # as it does for .h5xp files: one experiment opened as two others.
        for folder in experiment.folders(experiment.root_folder_id):
            if folder.name == "Packages":
                experiment.remove_folder(folder.folder_id)
        # Nor are its text waves "not imported".
        skipped = [entry for entry in skipped if not str(entry.get("path", "")).startswith("root:Packages:")]
    # Children were created after their parents: remove empty ones first.
    for folder_id in reversed(created):
        if experiment.get_folder(folder_id) is not None and not experiment.folder_has_contents(folder_id):
            experiment.remove_folder(folder_id)
    if skipped:
        experiment.metadata[IGOR_SKIPPED_WAVES_KEY] = skipped
    if cut_off:
        experiment.metadata[IMPORT_NOTE_KEY] = (
            f"{source.name} ends early (nothing but zeros follows): waves are "
            "missing, and the last one may be in part zeros"
        )
    if not experiment.items():
        raise ValueError(
            "No numeric Igor waves were found in this packed experiment"
            + _nothing_imported(experiment)
        )
    return experiment


def _nothing_imported(experiment: Experiment) -> str:
    """Why, for the end of an error: which waves were left out."""
    summary = skipped_waves_summary(experiment)
    skipped = experiment.metadata.get(IGOR_SKIPPED_WAVES_KEY, [])
    detail = next((entry["detail"] for entry in skipped if entry.get("detail")), "")
    return (f" ({summary})." if summary else ".") + (f" {detail}" if detail else "")


def unread_datasets_text(unread: list[dict[str, str]]) -> str:
    """"2 could not be read: root/a, root/b" ("" of none)."""
    if not unread:
        return ""
    names = ", ".join(str(entry.get("path", "")) for entry in unread[:3])
    return f"{len(unread)} could not be read: {names}{', …' if len(unread) > 3 else ''}"


def skipped_waves_summary(experiment: Experiment) -> str:
    """'not imported: 3 text waves, 1 empty wave' for the waves an Igor
    experiment import left out; empty when none were."""
    counts: dict[str, int] = {}
    for entry in experiment.metadata.get(IGOR_SKIPPED_WAVES_KEY, []):
        reason = str(entry.get("reason", "")) or "unreadable wave"
        counts[reason] = counts.get(reason, 0) + 1
    if not counts:
        return ""
    return "not imported: " + ", ".join(
        f"{count} {reason}{'' if count == 1 else 's'}"
        for reason, count in counts.items()
    )


def _packed_records(
    handle: BinaryIO,
    source: Path,
) -> tuple[list[tuple[int, bool, int, int]], bool, str]:
    """Type, superseded flag, data offset and data size of each record,
    whether the file ends in zeros instead of records (a copy that made room
    for the whole file and stopped before its end), and its byte order.

    The record headers are little- or big-endian (files from PowerPC Macs);
    the right byte order is the one whose records end exactly at the end of
    the file.
    """
    try:
        from igor2 import packed
    except ImportError as exc:
        raise ImportError(
            "Reading Igor .pxp files requires the igor2 package."
        ) from exc

    file_size = source.stat().st_size
    for byte_order in ("<", ">"):
        header = packed.setup_packed_file_record_header(byte_order=byte_order)
        records: list[tuple[int, bool, int, int]] = []
        offset = 0
        while offset + header.size <= file_size:
            handle.seek(offset)
            fields = header.unpack_from(handle.read(header.size))
            start = offset + header.size
            size = int(fields["numDataBytes"])
            if size < 0 or start + size > file_size:
                break
            record_type = int(fields["recordType"])
            records.append(
                (
                    record_type & packed.PACKEDRECTYPE_MASK,
                    bool(record_type & packed.SUPERCEDED_MASK),
                    start,
                    size,
                )
            )
            offset = start + size
        zeros = 0  # (an empty record of type 0, eight zeros, is none)
        while records and records[-1][0] == records[-1][3] == 0:
            records.pop()
            zeros += 1
        if records and offset == file_size:
            return records, zeros > 0, byte_order
    raise ValueError(
        f"{source.name} is not an Igor packed experiment, or it is damaged."
    )


def _import_packed_wave(
    experiment: Experiment,
    handle: BinaryIO,
    offset: int,
    size: int,
    source: Path,
    parent_id: str,
    folder_path: str,
    skipped: list[dict[str, str]],
) -> None:
    """Add the wave record in bytes ``offset`` to ``offset + size`` of a
    packed experiment to ``experiment``, or note in ``skipped`` why it was
    left out."""
    try:
        payload = _read_binary_wave(handle, offset, offset + size)
    except (MemoryError, OSError):
        raise  # out of memory or disk space: not a fault of this wave
    except Exception as exc:  # igor2 fails on some odd waves (0 x n points)
        name = _raw_wave_name(handle, offset, offset + size) or "?"
        skipped.append(
            {
                "path": f"{folder_path}:{_igor_path_name(name)}",
                "reason": "unreadable wave",
                "detail": str(exc),
            }
        )
        return
    name = _wave_name(b"", payload) or "wave"
    _add_packed_payload(experiment, payload, name, source, parent_id, folder_path, skipped)


def _add_packed_payload(
    experiment: Experiment,
    payload: dict[str, Any],
    name: str,
    source: Path,
    parent_id: str,
    folder_path: str,
    skipped: list[dict[str, str]],
) -> None:
    """Add an unpacked wave of a packed experiment as a profile (1D) or an
    image dataset, or note in ``skipped`` why it was left out."""
    wave = payload["wave"]
    wave_path = f"{folder_path}:{_igor_path_name(name)}"
    values = _wave_values(wave)
    wave_type = int(wave["wave_header"].get("type", 0))
    if wave_type == 0:
        reason = "text wave"
    elif not np.issubdtype(values.dtype, np.number):
        # Types igor2 does not decode: 64-bit integers, wave references.
        reason = "unsupported wave"
    elif values.size == 0:
        reason = "empty wave"
    else:
        reason = ""
    if reason:
        skipped.append({"path": wave_path, "reason": reason})
        return
    try:
        if values.ndim == 1:
            profile = _ibw_payload_to_profile(
                source, payload, wave_name=name, igor_path=wave_path
            )
            experiment.add_profile(
                profile, name=name, kind="Igor wave", parent_id=parent_id
            )
        else:
            stack = _ibw_payload_to_stack(
                source, payload, wave_name=name, igor_path=wave_path
            )
            experiment.add_stack(
                stack, name=name, kind="Igor wave", parent_id=parent_id
            )
    except (TypeError, ValueError) as exc:
        skipped.append(
            {"path": wave_path, "reason": "unreadable wave", "detail": str(exc)}
        )


def _wave6_blocks(
    handle: BinaryIO, records: list[tuple[int, bool, int, int]]
) -> dict[int, list[tuple[int, int, int, int]]]:
    """The blocks of values of Igor 9's large waves, by wave id: (first
    point, number of points, bytes, where the values start)."""
    blocks: dict[int, list[tuple[int, int, int, int]]] = {}
    for record_type, superseded, offset, size in records:
        if record_type != _PACKED_WAVE6_DATA_RECORD or superseded or size < _WAVE6_BLOCK_HEAD_BYTES:
            continue
        handle.seek(offset)
        head = handle.read(_WAVE6_BLOCK_HEAD_BYTES)
        # Igor 9 writes these in the machine's order; Macs and PCs are
        # little-endian now.
        wave_id, first, count, nbytes = struct.unpack("<" + _WAVE6_BLOCK_HEAD, head)
        if nbytes != size - _WAVE6_BLOCK_HEAD_BYTES:
            continue  # not a block as Igor 9.05 writes them
        blocks.setdefault(wave_id, []).append((first, count, nbytes, offset + _WAVE6_BLOCK_HEAD_BYTES))
    for parts in blocks.values():
        parts.sort()
    return blocks


def _wave6_header(raw: bytes) -> dict[str, Any]:
    """Unpack the header record of one of Igor 9's large waves (little-
    endian; byte offsets):

    0 version (6, or 8 with a long name), 8 wave id, 12 and 16 creation and
    modification dates, 20 points (int64), 28 number type, 36 name (32
    bytes), 68 sizes of the four dimensions (int64), 100 their steps and
    132 their starts (double), 272 bytes of the formula, 276 of the note,
    280 of the data units, 284 of each dimension's units, 300 of each
    dimension's labels (32 bytes a label, from index -1), 316 of the long
    name. From 324 those texts follow, in that order. Units have no short
    form here: all are in the texts.
    """
    if len(raw) < _WAVE6_HEADER_BYTES:
        raise ValueError("The wave's header is cut short.")
    version = struct.unpack_from("<h", raw, 0)[0]
    if version not in (6, 8):
        raise ValueError(f"Unknown Igor wave version {version}.")
    wave_id, = struct.unpack_from("<i", raw, 8)
    npnts, = struct.unpack_from("<q", raw, 20)
    wave_type, = struct.unpack_from("<i", raw, 28)
    shape = [int(n) for n in struct.unpack_from("<4q", raw, 68)]
    deltas = list(struct.unpack_from("<4d", raw, 100))
    starts = list(struct.unpack_from("<4d", raw, 132))
    formula_size, note_size, units_size = struct.unpack_from("<3i", raw, 272)
    dim_units_sizes = [int(n) for n in struct.unpack_from("<4i", raw, 284)]
    label_sizes = [int(n) for n in struct.unpack_from("<4i", raw, 300)]
    long_name_size, = struct.unpack_from("<i", raw, 316)
    sizes = [formula_size, note_size, units_size, *dim_units_sizes, *label_sizes, long_name_size]
    if any(size < 0 for size in sizes) or _WAVE6_HEADER_BYTES + sum(sizes) > len(raw):
        raise ValueError("The wave's header does not hold its texts.")
    texts, position = [], _WAVE6_HEADER_BYTES
    for size in sizes:
        texts.append(raw[position : position + size])
        position += size
    formula, note, data_units = texts[0:3]
    labels = [
        [_text(block[start : start + _WAVE6_LABEL_BYTES]) for start in range(0, len(block), _WAVE6_LABEL_BYTES)]
        for block in texts[7:11]
    ]
    name = _text(texts[11]) if version == 8 and long_name_size else _text(raw[36:68])
    return {
        "version": int(version),
        "id": int(wave_id),
        "npnts": int(npnts),
        "type": int(wave_type),
        "name": name,
        "shape": shape,
        "deltas": deltas,
        "starts": starts,
        "formula": formula,
        "note": note,
        "data_units": data_units,
        "dim_units": b"".join(texts[3:7]),
        "dim_units_sizes": dim_units_sizes,
        "labels": labels,
    }


def _wave6_payload(
    handle: BinaryIO,
    header: dict[str, Any],
    parts: list[tuple[int, int, int, int]],
    *,
    dtype=np.float32,
) -> dict[str, Any]:
    """A large wave as igor2 would unpack a binary wave: its values from the
    blocks ``parts`` (see :func:`_wave6_blocks`), the rest from ``header``.
    A large 4D wave is read on demand, chunk by chunk, as a version 5 one."""
    try:
        from igor2.binarywave import TYPE_TABLE
    except ImportError as exc:
        raise ImportError("Reading Igor waves requires the igor2 package.") from exc
    value_type = TYPE_TABLE.get(header["type"])
    if value_type is None:
        raise ValueError(f"Igor number type {header['type']} is not read.")
    value_dtype = np.dtype(value_type).newbyteorder("<")
    shape = [n for n in header["shape"] if n > 0]
    npnts = int(header["npnts"])
    if not shape or int(np.prod(shape, dtype=np.int64)) != npnts:
        raise ValueError("The wave's size does not match its dimensions.")
    # The blocks must cover the points once, in order.
    expected = 0
    for first, count, nbytes, _start in parts:
        if first != expected or nbytes != count * value_dtype.itemsize:
            raise ValueError("The wave's values are incomplete.")
        expected += count
    if expected != npnts:
        raise ValueError("The wave's values are incomplete.")

    def read(first: int, count: int) -> np.ndarray:
        """Points ``first`` to ``first + count`` (Igor's order)."""
        values = np.empty(count, dtype=value_dtype)
        done = 0
        for start, size, _nbytes, where in parts:
            low, high = max(first, start), min(first + count, start + size)
            if low >= high:
                continue
            handle.seek(where + (low - start) * value_dtype.itemsize)
            raw = handle.read((high - low) * value_dtype.itemsize)
            if len(raw) != (high - low) * value_dtype.itemsize:
                raise ValueError("The wave's values are cut short.")
            values[low - first : high - first] = np.frombuffer(raw, dtype=value_dtype)
            done += high - low
        if done != count:
            raise ValueError("The wave's values are incomplete.")
        return values

    if len(shape) == 4 and value_dtype.kind in "iuf" and ondemand.wants_on_demand(shape, dtype):
        rows, columns, layers, chunks = shape
        per_chunk = rows * columns * layers
        data = ondemand.fill_temporary(
            (chunks, layers, columns, rows),
            lambda index: read(index * per_chunk, per_chunk).reshape(layers, columns, rows),
            dtype=dtype,
        )
    else:
        data = read(0, npnts).reshape(shape[::-1])
    padded = lambda values: (list(values) + [0.0] * 4)[:4]  # noqa: E731
    return {
        "version": header["version"],
        _LONG_NAME_KEY: header["name"],
        "wave": {
            "wave_header": {
                "type": header["type"],
                "npnts": npnts,
                "nDim": [int(n) for n in header["shape"]],
                "sfA": padded(header["deltas"]),
                "sfB": padded(header["starts"]),
                "bname": header["name"].encode("utf-8", errors="replace")[:31],
                "dataUnits": b"",
                "dimUnits": [b""] * 4,
            },
            "bin_header": {"dimEUnitsSize": header["dim_units_sizes"]},
            # Igor's order (rows first), as igor2 gives the values: a view.
            "wData": data.transpose(),
            "formula": header["formula"],
            "note": header["note"],
            "data_units": header["data_units"],
            "dimension_units": header["dim_units"],
            "labels": header["labels"],
        },
    }


def _import_packed_wave6(
    experiment: Experiment,
    handle: BinaryIO,
    offset: int,
    size: int,
    blocks: dict[int, list[tuple[int, int, int, int]]],
    source: Path,
    parent_id: str,
    folder_path: str,
    skipped: list[dict[str, str]],
) -> None:
    """Add one of Igor 9's large waves (its header record in bytes
    ``offset`` to ``offset + size``), or note why it was left out."""
    handle.seek(offset)
    raw = handle.read(size)
    try:
        header = _wave6_header(raw)
        if header["type"] == 0:
            skipped.append({"path": f"{folder_path}:{_igor_path_name(header['name'] or 'wave')}", "reason": "text wave"})
            return
        payload = _wave6_payload(handle, header, blocks.get(header["id"], []))
    except (MemoryError, OSError):
        raise
    except Exception as exc:
        name = _text(raw[36:68]) if len(raw) >= 68 else "?"
        skipped.append(
            {"path": f"{folder_path}:{_igor_path_name(name or '?')}", "reason": "unreadable wave", "detail": str(exc)}
        )
        return
    _add_packed_payload(experiment, payload, header["name"] or "wave", source, parent_id, folder_path, skipped)


def _igor_path_name(name: str) -> str:
    """A name as written in an Igor path: liberal names in single quotes."""
    return name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) else f"'{name}'"


def load_ibw_stack(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load a numeric 2D to 4D Igor binary wave as an image stack.

    Igor's chunks (dimension 3) become athina's chunk axis t.
    """
    source = Path(path).expanduser()
    payload = _load_binary_wave(source, dtype=dtype)
    return _ibw_payload_to_stack(source, payload, dtype=dtype)


def load_ibw_profile(path: str | Path, dtype=np.float64) -> xr.DataArray:
    """Load a numeric 1D Igor binary wave as a saved profile."""
    source = Path(path).expanduser()
    payload = _load_binary_wave(source)
    return _ibw_payload_to_profile(source, payload, dtype=dtype)


def ibw_is_profile(path: str | Path) -> bool:
    """Whether an Igor binary wave is one-dimensional (a spectrum), from its
    header alone. Versions 1 to 3 hold only 1D waves."""
    try:
        with open(Path(path).expanduser(), "rb") as handle:
            head = handle.read(_WAVE5_HEADER_BYTES)
    except OSError:
        return False
    return head_is_profile(head)


def head_is_profile(head: bytes) -> bool:
    """The same of the first bytes of a file."""
    if len(head) < 2:
        return False
    byte_order = ">" if head[0] == 0 else "<"
    version = struct.unpack_from(f"{byte_order}h", head, 0)[0]
    if version in (1, 2, 3):
        return True
    if version not in (5, 7) or len(head) < 148:
        return False
    shape = struct.unpack_from(f"{byte_order}4l", head, 132)
    return sum(1 for n in shape if n > 0) == 1


def load_ibw(path: str | Path) -> ImageStack | xr.DataArray:
    """Load a numeric Igor binary wave: a 1D wave as a profile (as
    :func:`load_ibw_profile`), a 2D to 4D wave as an image stack (as
    :func:`load_ibw_stack`)."""
    source = Path(path).expanduser()
    payload = _load_binary_wave(source)
    if np.ndim(payload["wave"]["wData"]) == 1:
        return _ibw_payload_to_profile(source, payload)
    return _ibw_payload_to_stack(source, payload)


def _wave_values(wave: dict[str, Any]) -> np.ndarray:
    """The values of a binary wave: complex integer waves, which igor2 reads
    as pairs of fields, as complex values (complex64 up to 16-bit integers,
    complex128 for 32-bit ones)."""
    values = wave["wData"]
    if ondemand.is_on_demand(values):
        return values
    values = np.asarray(values)
    names = values.dtype.names
    if names is not None and set(names) == {"real", "imag"}:
        dtype = complex_data.complex_dtype(values.dtype["real"])
        result = np.empty(values.shape, dtype=dtype)
        result.real = values["real"]
        result.imag = values["imag"]
        return result
    return values


def _require_numbers(wave: dict[str, Any], values: np.ndarray) -> None:
    """Refuse a wave whose values igor2 does not read as numbers (it gives
    them as one row, whatever the shape of the wave)."""
    if np.issubdtype(values.dtype, np.number):
        return
    wave_type = int(wave["wave_header"].get("type", 0))
    if wave_type == 0:
        raise ValueError("Text Igor binary waves can not be imported.")
    if wave_type & _IGOR_INT64_TYPE:
        raise ValueError(
            "Igor waves of 64-bit integers can not be imported: make them "
            "double precision in Igor (Redimension/D) and save them again."
        )
    raise ValueError("Igor waves of references can not be imported.")


def _ibw_payload_to_stack(
    source: Path,
    payload: dict[str, Any],
    *,
    dtype=np.float32,
    wave_name: str = "",
    igor_path: str | None = None,
) -> ImageStack:
    """An image stack from an unpacked binary wave.

    ``wave_name`` and ``igor_path`` are given for a wave of a packed
    experiment (``source``), see :func:`_ibw_metadata`.
    """
    version = int(payload.get("version", 0))
    wave = payload["wave"]
    source_data = _wave_values(wave)
    _require_numbers(wave, source_data)
    if source_data.ndim not in {2, 3, 4}:
        raise ValueError(
            "Only 2D, 3D or 4D numeric Igor binary waves can be imported as images."
        )
    if complex_data.is_complex(source_data):
        # Complex values stay complex (complex64 for float32 images).
        dtype = complex_data.complex_dtype(dtype)

    values = _igor_array_to_zyx(source_data)
    if ondemand.is_on_demand(values) and values.dtype == np.dtype(dtype):
        data = values  # read chunk by chunk from the file already
    elif values.ndim == 4 and ondemand.wants_on_demand(values.shape, dtype):
        # Like large 4D HDF5 data: a temporary memory-mapped copy.
        data = ondemand.fill_temporary(
            values.shape, values.__getitem__, dtype=dtype
        )
    else:
        data = np.asarray(values, dtype=dtype)
    axis_info = _ibw_axis_info(wave, source_data.shape)
    wave_name = wave_name or _ibw_wave_name(source, payload)
    metadata = _ibw_metadata(
        source,
        payload,
        axis_info,
        source_data.shape,
        wave_name,
        version,
        igor_path=igor_path,
    )
    # Igor's data units of an image too (SetScale d …, "deg"): a 1D wave
    # kept them, a map of angles lost them.
    data_units = _ibw_data_units(wave)
    if data_units:
        metadata = {**metadata, "units": data_units}
    data_array = xr.DataArray(
        data,
        dims=AXES_4D if data.ndim == 4 else AXES_3D,
        coords=_coords_from_source_axes(axis_info, source_data.shape),
        attrs=metadata,
        name="intensity",
    )
    return ImageStack.from_xarray(
        data_array,
        name=wave_name or source.stem,
        source_path=str(source.resolve()),
    )


def _ibw_payload_to_profile(
    source: Path,
    payload: dict[str, Any],
    *,
    dtype=np.float64,
    wave_name: str = "",
    igor_path: str | None = None,
) -> xr.DataArray:
    """A profile from an unpacked 1D binary wave (``wave_name`` and
    ``igor_path`` as for :func:`_ibw_payload_to_stack`)."""
    version = int(payload.get("version", 0))
    wave = payload["wave"]
    source_data = _wave_values(wave)
    _require_numbers(wave, source_data)
    if source_data.ndim != 1:
        raise ValueError("Only 1D Igor binary waves can be imported as profiles.")
    if complex_data.is_complex(source_data):
        dtype = complex_data.complex_dtype(dtype)  # complex128 for float64

    axis_info = _ibw_axis_info(wave, source_data.shape)
    wave_name = wave_name or _ibw_wave_name(source, payload)
    metadata = _ibw_metadata(
        source,
        payload,
        axis_info,
        source_data.shape,
        wave_name,
        version,
        igor_path=igor_path,
    )
    axis_meta = axis_info[0]
    data_units = _ibw_data_units(wave)
    attrs = dict(metadata)
    if data_units:
        attrs["units"] = data_units
    return xr.DataArray(
        np.asarray(source_data, dtype=dtype),
        dims=("x",),
        coords={"x": _coord("x", axis_meta, "x", "")},
        attrs=attrs,
        name=wave_name or source.stem,
    )


def _ibw_metadata(
    source: Path,
    payload: dict[str, Any],
    axis_info: list[dict[str, Any]],
    source_shape: tuple[int, ...],
    wave_name: str,
    version: int,
    *,
    igor_path: str | None = None,
) -> dict[str, Any]:
    """Igor metadata of a wave from an ``.ibw`` file, or, with ``igor_path``
    (``root:folder:wave``), from the packed experiment ``source``."""
    wave = payload["wave"]
    header = wave["wave_header"]
    file_path = str(source.resolve())
    wave_metadata = {
        "path": file_path if igor_path is None else igor_path,
        "version": version,
        "wave_name": wave_name,
        "type": int(header.get("type", 0)),
        "npnts": int(header.get("npnts", int(np.prod(source_shape)))),
        "nDim": [int(value) for value in header.get("nDim", [])],
        "axis_scaling": _axis_scaling_metadata(axis_info),
        "data_units": _ibw_data_units(wave),
        "note": _wave_text(wave, wave.get("note")),
        "formula": _wave_text(wave, wave.get("formula")),
    }
    if igor_path is not None:
        wave_metadata["file"] = file_path
    return {
        IGOR_SOURCE_FORMAT_KEY: "igor_ibw" if igor_path is None else "igor_pxp",
        IGOR_WAVE_METADATA_KEY: wave_metadata,
    }


def _load_binary_wave(path: Path, *, dtype=np.float32) -> dict[str, Any]:
    """Unpack an ``.ibw`` file (see :func:`_read_binary_wave`)."""
    size = path.stat().st_size
    if size < 2:
        raise ValueError(f"Not a valid Igor binary wave file: {path}")
    with path.open("rb") as handle:
        return _read_binary_wave(handle, 0, size, dtype=dtype)


def _read_binary_wave(
    handle: BinaryIO,
    start: int,
    end: int,
    *,
    dtype=np.float32,
) -> dict[str, Any]:
    """Unpack the binary wave in bytes ``start`` to ``end`` of ``handle``
    (an ``.ibw`` file, or a wave record of a packed experiment).

    A numeric 4D wave large enough to be read on demand (as ``dtype``
    values) never goes into memory whole: its metadata are unpacked without
    the data, which are then copied chunk by chunk into a temporary file
    (:mod:`pyathina.ondemand`). Other waves are read whole.
    """
    handle.seek(start)
    head = handle.read(min(end - start, _WAVE5_HEADER_BYTES))
    if len(head) < 2:
        raise ValueError("Not a valid Igor binary wave.")
    _check_wave_size(head, end - start)
    payload = None
    layout = _on_demand_wave_layout(head, dtype)
    if layout is not None:
        payload = _read_wave_on_demand(handle, start, end, *layout, dtype=dtype)
    if payload is None:
        handle.seek(start)
        payload = _parse_binary_wave(handle.read(end - start))
    elif int(payload.get("version", 0)) == 7:
        payload[_LONG_NAME_KEY] = _long_wave_name_at(handle, start, end)
    payload["wave"][_OLD_ENCODING_KEY] = _old_encoding(head)
    return payload


def _byte_order_encoding(byte_order: str) -> str:
    return "mac_roman" if byte_order == ">" else "cp1252"


def _old_encoding(head: bytes) -> str:
    """The encoding of the texts that are not UTF-8 in a wave with the first
    bytes ``head``."""
    mac = head[0] == 0
    if _binary_wave_version(head) in (5, 7) and len(head) > max(_WAVE5_SAID_ENCODINGS_AT):
        platform = head[_WAVE5_PLATFORM_AT]
        if platform in (1, 2):
            mac = platform == 1
        # A Mac with Igor 7 to 9 writes the same byte, also for texts that
        # came from Windows: such a wave says its encodings itself, and is an
        # old Mac one only where it says Mac OS Roman.
        said = {head[at] for at in _WAVE5_SAID_ENCODINGS_AT} - {0}
        if said and (2 not in said or 3 in said):
            mac = False
    return "mac_roman" if mac else "cp1252"


def _check_wave_size(head: bytes, size: int) -> None:
    """Refuse a wave that says of itself, in its first 384 bytes ``head``, to
    be larger than the ``size`` bytes there are of it. igor2 makes room for
    what a damaged header says: gigabytes, for a file of 700 bytes."""
    from igor2.binarywave import TYPE_TABLE

    order = ">" if head[0] == 0 else "<"
    version = struct.unpack_from(f"{order}h", head, 0)[0]
    if version in (5, 7):
        # The sizes of formula, note, units, labels and text from byte 8 on.
        header, type_at, points_at, parts = _WAVE5_HEADER_BYTES, 80, 76, (8, 12)
    elif version in (1, 2, 3):
        # The sizes of note and (3) formula from byte 6 on. (Not that of a
        # picture behind them, which says nothing: "Ignore on read".)
        type_at = {1: 8, 2: 16, 3: 20}[version]
        header, points_at = type_at + 110, type_at + 42
        parts = (6, {1: 0, 2: 1, 3: 2}[version])
    else:
        return  # igor2 says that it does not know it
    fits = size >= header
    if fits:
        sizes = struct.unpack_from(f"{order}{parts[1]}l", head, parts[0])
        (points,) = struct.unpack_from(f"{order}l", head, points_at)
        value_type = TYPE_TABLE.get(struct.unpack_from(f"{order}h", head, type_at)[0])
        # (Of a text wave, how long its values are is not said here.)
        values = 0 if value_type is None else points * np.dtype(value_type).itemsize
        fits = min(sizes, default=0) >= 0 and header + values + sum(sizes) <= size
    if not fits:
        raise ValueError("the wave is larger than its file: the file is cut off, or damaged")


def _on_demand_wave_layout(
    head: bytes, dtype
) -> tuple[tuple[int, int, int, int], np.dtype] | None:
    """Igor shape (rows, columns, layers, chunks) and value type of a
    version 5 or 7 numeric 4D wave large enough to be read on demand, from
    its first 384 bytes; None for any other wave."""
    if len(head) < _WAVE5_HEADER_BYTES:
        return None
    byte_order = ">" if head[0] == 0 else "<"
    version = struct.unpack_from(f"{byte_order}h", head, 0)[0]
    if version not in (5, 7):
        return None
    wave_type = int(struct.unpack_from(f"{byte_order}h", head, 80)[0])
    shape = tuple(int(n) for n in struct.unpack_from(f"{byte_order}4l", head, 132))
    if wave_type & _IGOR_COMPLEX_TYPE or any(n <= 0 for n in shape):
        return None
    try:
        from igor2.binarywave import TYPE_TABLE
    except ImportError:
        return None
    value_type = TYPE_TABLE.get(wave_type)
    if value_type is None:
        return None  # text
    value_dtype = np.dtype(value_type).newbyteorder(byte_order)
    if value_dtype.kind not in "iuf" or not ondemand.wants_on_demand(shape, dtype):
        return None
    return shape, value_dtype


class _DataSection:
    """Where the skipped data of a binary wave are in the stream."""

    def __init__(self, offset: int, size: int) -> None:
        self.offset = int(offset)
        self.size = int(size)


def _parser_skipping_data():
    """igor2's binary wave parser, but the data of version 5 and 7 waves
    are skipped instead of read; ``wData`` is then a :class:`_DataSection`.

    Raises when igor2 does not give each parser its own structures (then
    nothing of igor2 is changed).
    """
    from igor2 import binarywave

    wave = binarywave.setup_wave(byte_order="=")
    wave5 = wave._wave_versions[5]
    if wave5 is getattr(binarywave, "Wave5", None):
        raise RuntimeError("igor2 shares its wave parser")
    position = next(
        index for index, field in enumerate(wave5.fields) if field.name == "wData"
    )
    field = wave5.fields[position]

    class SkippedData(type(field)):
        def unpack(self, stream):
            offset = stream.tell()
            stream.seek(int(self.data_size), io.SEEK_CUR)
            return _DataSection(offset, int(self.data_size))

    wave5.fields[position] = SkippedData(
        field.format,
        field.name,
        default=field.default,
        help=field.help,
        count=field.count,
        array=field.array,
    )
    wave5.setup()
    wave._wave_versions[7] = wave5
    return wave


def _read_wave_on_demand(
    handle: BinaryIO,
    start: int,
    end: int,
    igor_shape: tuple[int, int, int, int],
    value_dtype: np.dtype,
    *,
    dtype,
) -> dict[str, Any] | None:
    """A large 4D wave's payload with its data read on demand (see
    :func:`_read_binary_wave`); None when igor2 can not skip the data."""
    try:
        parser = _parser_skipping_data()
    except Exception:
        return None
    handle.seek(start)
    payload = parser.unpack_stream(handle)
    section = payload["wave"].get("wData")
    if not isinstance(section, _DataSection):
        return None
    rows, columns, layers, chunks = igor_shape
    chunk_bytes = rows * columns * layers * value_dtype.itemsize
    if section.size != chunk_bytes * chunks or section.offset + section.size > end:
        raise ValueError("The wave's data do not match its dimensions.")

    def read_chunk(index: int) -> np.ndarray:
        # Igor stores rows fastest, then columns, layers and chunks: one
        # chunk is one block, (layers, columns, rows) in C order.
        handle.seek(section.offset + index * chunk_bytes)
        raw = handle.read(chunk_bytes)
        if len(raw) != chunk_bytes:
            raise ValueError(f"The wave ends before chunk {index}.")
        return np.frombuffer(raw, dtype=value_dtype).reshape(layers, columns, rows)

    values = ondemand.fill_temporary(
        (chunks, layers, columns, rows), read_chunk, dtype=dtype
    )
    # Igor's order, as igor2 gives the data (a view: nothing is copied).
    payload["wave"]["wData"] = values.transpose(3, 2, 1, 0)
    return payload


def _parse_binary_wave(data: bytes) -> dict[str, Any]:
    """Unpack a binary wave (an ``.ibw`` file or a packed experiment's wave
    record) with igor2.

    Version 7 (Igor Pro 8, for long wave names) is version 5 with the name
    added at the end, which igor2 does not know.
    """
    try:
        from igor2 import binarywave
    except ImportError as exc:
        raise ImportError(
            "Reading Igor waves requires the igor2 package."
        ) from exc

    if _binary_wave_version(data) == 7:
        wave = binarywave.setup_wave(byte_order="=")
        wave._wave_versions[7] = wave._wave_versions[5]
        payload = wave.unpack_stream(io.BytesIO(data))
        payload[_LONG_NAME_KEY] = _long_wave_name(data)
        return payload
    return binarywave.load(io.BytesIO(data))


def _binary_wave_version(data: bytes) -> int:
    if len(data) < 2:
        raise ValueError("Not a valid Igor binary wave.")
    byte_order = ">" if data[0] == 0 else "<"
    return int(struct.unpack_from(f"{byte_order}h", data)[0])


def _ibw_wave_name(path: Path, payload: dict[str, Any]) -> str:
    return _wave_name(b"", payload) or path.stem


def _wave_name(data: bytes, payload: dict[str, Any]) -> str:
    """A binary wave's name: the long name of version 7 (read with the
    wave, or from ``data``), else the header's."""
    if int(payload.get("version", 0)) in (6, 8):  # Igor 9's large waves
        return str(payload.get(_LONG_NAME_KEY) or "")
    if int(payload.get("version", 0)) == 7:
        long_name = payload.get(_LONG_NAME_KEY) or _long_wave_name(data)
        if long_name:
            return long_name
    return _wave_text(payload["wave"], payload["wave"]["wave_header"].get("bname"))


def _long_wave_name(data: bytes) -> str:
    """The name at the end of a version 7 binary wave; the 16-bit field at
    byte 56 of the binary header gives its size."""
    if len(data) < 58:
        return ""
    byte_order = ">" if data[0] == 0 else "<"
    size = int(struct.unpack_from(f"{byte_order}H", data, 56)[0])
    if size <= 0 or size > len(data):
        return ""
    return data[-size:].decode("utf-8", errors="replace").split("\0", 1)[0]


def _long_wave_name_at(handle: BinaryIO, start: int, end: int) -> str:
    """:func:`_long_wave_name` of the wave in bytes ``start`` to ``end`` of
    ``handle``, reading only the header and the name."""
    if end - start < 58:
        return ""
    handle.seek(start)
    head = handle.read(58)
    byte_order = ">" if head[0] == 0 else "<"
    size = int(struct.unpack_from(f"{byte_order}H", head, 56)[0])
    if size <= 0 or size > end - start:
        return ""
    handle.seek(end - size)
    return handle.read(size).decode("utf-8", errors="replace").split("\0", 1)[0]


def _raw_wave_name(handle: BinaryIO, start: int, end: int) -> str:
    """The name of the version 5 or 7 binary wave in bytes ``start`` to
    ``end`` of ``handle``, read from its headers without igor2 (for a wave
    igor2 can not unpack)."""
    if end - start < 124:
        return ""
    handle.seek(start)
    head = handle.read(min(end - start, _WAVE5_HEADER_BYTES))
    version = _binary_wave_version(head)
    if version == 7:
        return _long_wave_name_at(handle, start, end)
    # WaveHeader5.bname: 28 bytes into the header after the 64-byte BinHeader5.
    return _text(head[92:124], _old_encoding(head)) if version == 5 else ""


def _ibw_axis_info(
    wave: dict[str, Any],
    shape: tuple[int, ...],
) -> list[dict[str, Any]]:
    header = wave["wave_header"]
    if "sfA" in header:
        deltas = np.asarray(header.get("sfA", []), dtype=np.float64)
        starts = np.asarray(header.get("sfB", []), dtype=np.float64)
    else:
        # Versions 1 to 3 are 1D: x = hsA * point + hsB.
        deltas = np.asarray([header.get("hsA", 1.0)], dtype=np.float64)
        starts = np.asarray([header.get("hsB", 0.0)], dtype=np.float64)
    units = _ibw_dimension_units(wave)
    labels = _ibw_dimension_labels(wave)
    result: list[dict[str, Any]] = []
    for index, size in enumerate(shape):
        delta = float(deltas[index]) if index < deltas.size else 1.0
        start = float(starts[index]) if index < starts.size else 0.0
        values = _linear_igor_coordinates(start, delta, int(size))
        result.append(
            {
                "values": values,
                "start": start,
                "delta": delta,
                "end": float(values[-1]),
                "units": units[index] if index < len(units) else "",
                "label": labels[index] if index < len(labels) else "",
            }
        )
    return result


def _ibw_dimension_units(wave: dict[str, Any]) -> list[str]:
    header = wave["wave_header"]
    if "dimUnits" not in header:
        # Versions 1 to 3: the x units only.
        return [_wave_text(wave, header.get("xUnits")), "", "", ""]
    encoding = wave.get(_OLD_ENCODING_KEY, "cp1252")
    short_units = _string_vector(header.get("dimUnits"), 4, encoding)
    sizes = [int(value) for value in wave["bin_header"].get("dimEUnitsSize", [])]
    extended = _split_optional_strings(wave.get("dimension_units"), sizes, encoding)
    return [
        extended[index] or short_units[index]
        for index in range(4)
    ]


def _ibw_data_units(wave: dict[str, Any]) -> str:
    extended = _wave_text(wave, wave.get("data_units"))
    if extended:
        return extended
    return _wave_text(wave, wave["wave_header"].get("dataUnits"))


def _ibw_dimension_labels(wave: dict[str, Any]) -> list[str]:
    labels = wave.get("labels")
    result: list[str] = []
    if isinstance(labels, (list, tuple)):
        for axis_labels in labels[:4]:
            if isinstance(axis_labels, (list, tuple)) and axis_labels:
                result.append(_wave_text(wave, axis_labels[0]))
            else:
                result.append("")
    while len(result) < 4:
        result.append("")
    return result


def _split_optional_strings(value: Any, sizes: list[int], old_encoding: str) -> list[str]:
    data = value if isinstance(value, bytes) else _text(value).encode()
    result: list[str] = []
    start = 0
    for size in sizes[:4]:
        end = start + max(0, int(size))
        result.append(_text(data[start:end], old_encoding))
        start = end
    while len(result) < 4:
        result.append("")
    return result


def _import_h5_group(
    group: h5py.Group,
    experiment: Experiment,
    parent_id: str,
    source: Path,
    file_attrs: dict[str, Any],
    excluded_group_paths: set[str] | None = None,
) -> int:
    imported = 0
    for name, obj in group.items():
        if isinstance(obj, h5py.Group):
            if excluded_group_paths and obj.name in excluded_group_paths:
                continue
            folder = experiment.create_folder(name, parent_id=parent_id)
            child_imported = _import_h5_group(
                obj,
                experiment,
                folder.folder_id,
                source,
                file_attrs,
                excluded_group_paths=excluded_group_paths,
            )
            if child_imported:
                imported += child_imported
            else:
                experiment.remove_folder(folder.folder_id)
            continue
        # Igor marks its waves with their type; what has none is a variable,
        # a setting, a procedure. (An image is taken without the mark.)
        if not _is_numeric_wave(obj) and (
            not isinstance(obj, h5py.Dataset) or _h5_wave_type(obj.attrs) is None
        ):
            continue
        reason = _h5_wave_left_out(obj)
        if reason:
            experiment.metadata.setdefault(IGOR_SKIPPED_WAVES_KEY, []).append(
                {"path": obj.name, "reason": reason}
            )
            continue
        try:
            wave = _h5_wave(
                obj,
                source=source,
                file_attrs=file_attrs,
            )
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - as of a packed experiment's
            experiment.metadata.setdefault(IGOR_SKIPPED_WAVES_KEY, []).append(
                {"path": obj.name, "reason": "unreadable wave", "detail": str(exc)}
            )
            continue
        add = (
            experiment.add_stack
            if isinstance(wave, ImageStack)
            else experiment.add_profile
        )
        add(wave, name=name, kind="Igor wave", parent_id=parent_id)
        imported += 1
    return imported


def _is_numeric_wave(obj: Any) -> bool:
    if not isinstance(obj, h5py.Dataset):
        return False
    if _is_dimension_scale(obj):
        return False
    return (
        obj.ndim in {2, 3, 4}
        and np.issubdtype(obj.dtype, np.number)
    )


def _is_dimension_scale(dataset: h5py.Dataset) -> bool:
    return _text(dataset.attrs.get("CLASS")).casefold() == "dimension_scale"


def _h5_wave_type(attrs) -> int | None:
    """The number type Igor writes with every wave in HDF5 (0: text), or
    None for a dataset that is no wave."""
    try:
        return int(np.asarray(attrs.get("IGORWaveType")).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _h5_wave_left_out(dataset: h5py.Dataset) -> str:
    """Why a wave is not imported, in the words for a packed experiment's;
    "" when it is."""
    wave_type = _h5_wave_type(dataset.attrs)
    if wave_type == 0 or not np.issubdtype(dataset.dtype, np.number):
        return "text wave"
    if wave_type in _IGOR_REFERENCE_TYPES or not 1 <= dataset.ndim <= 4:
        return "unsupported wave"
    return "" if dataset.size else "empty wave"


def _h5_is_complex_wave(attrs: dict[str, Any]) -> bool:
    """Whether Igor wrote this dataset from a complex wave: it marks one with
    an IGORComplexWave attribute, and its IGORWaveType has the complex bit."""
    if "IGORComplexWave" in attrs:
        return True
    return bool((_h5_wave_type(attrs) or 0) & _IGOR_COMPLEX_TYPE)


def _h5_complex_values(values: np.ndarray) -> np.ndarray:
    """A complex wave as Igor writes it to HDF5 ("as if its number of rows
    were doubled": the real and imaginary parts of each value one after the
    other down a column) back as complex values."""
    if values.ndim == 0 or values.shape[0] % 2:
        raise ValueError("A complex Igor wave in HDF5 has an even number of rows.")
    dtype = complex_data.complex_dtype(values.dtype)
    result = np.empty((values.shape[0] // 2, *values.shape[1:]), dtype=dtype)
    result.real = values[0::2]
    result.imag = values[1::2]
    return result


def _h5_wave(
    dataset: h5py.Dataset,
    *,
    source: Path,
    file_attrs: dict[str, Any],
) -> ImageStack | xr.DataArray:
    """A 1D wave as a profile, a 2D to 4D wave as an image stack, as of an
    ``.ibw`` file (:func:`load_ibw`)."""
    source_data = np.asarray(dataset)
    attrs = _h5_attrs(dataset)
    if _h5_is_complex_wave(attrs) and not complex_data.is_complex(source_data):
        source_data = _h5_complex_values(source_data)
    axis_info = _h5_axis_info(dataset, source_data.shape, attrs)
    name = dataset.name.rsplit("/", 1)[-1]
    metadata = {
        IGOR_SOURCE_FORMAT_KEY: "igor_h5xp",
        IGOR_WAVE_METADATA_KEY: {
            "path": dataset.name,
            "file_attrs": file_attrs,
            "group_attrs": _h5_attrs(dataset.parent),
            "dataset_attrs": attrs,
            "axis_scaling": _axis_scaling_metadata(axis_info),
            "note": _first_text(
                attrs,
                ("note", "wave_note", "WaveNote", "IGORWaveNote"),
            ),
        },
    }
    if source_data.ndim == 1:
        metadata[IGOR_WAVE_METADATA_KEY]["file"] = str(source.resolve())
        units = _string_vector(attrs.get("IGORWaveUnits"), 1)  # the data's, first
        if any(units):
            metadata["units"] = units[0]
        dtype = np.complex128 if complex_data.is_complex(source_data) else np.float64
        return xr.DataArray(
            source_data.astype(dtype),
            dims=("x",),
            coords={"x": _coord("x", axis_info[0], "x", "")},
            attrs=metadata,
            name=name,
        )
    data = _igor_array_to_zyx(source_data)
    if np.issubdtype(data.dtype, np.integer):
        # As of an .ibw or .pxp: a difference of integers has no negative
        # values, or stops at the type's largest one.
        data = data.astype(np.float32)
    units = _string_vector(attrs.get("IGORWaveUnits"), 1)  # the data's, first
    if any(units):
        metadata["units"] = units[0]
    data_array = xr.DataArray(
        data,
        dims=AXES_4D if data.ndim == 4 else AXES_3D,
        coords=_coords_from_source_axes(axis_info, source_data.shape),
        attrs=metadata,
        name="intensity",
    )
    return ImageStack.from_xarray(
        data_array,
        name=name,
        source_path=str(source.resolve()),
    )


def _h5_axis_info(
    dataset: h5py.Dataset,
    shape: tuple[int, ...],
    attrs: dict[str, Any],
) -> list[dict[str, Any]]:
    count = len(shape)
    deltas = _numeric_vector(
        _first_value(attrs, ("sfA", "delta", "deltas")),
        count,
    )
    starts = _numeric_vector(
        _first_value(attrs, ("sfB", "start", "starts")),
        count,
    )
    combined = _first_value(attrs, ("IGORWaveScaling", "wave_scaling"))
    if combined is not None:
        combined_starts, combined_deltas = _start_delta_vectors(
            combined,
            count,
        )
        if combined_starts is not None:
            starts = combined_starts
        if combined_deltas is not None:
            deltas = combined_deltas
    units = _string_vector(
        _first_value(attrs, ("dimUnits", "dimension_units")), count
    )
    if not units:
        # Igor's own: the data units come first, then those of each dimension.
        units = _string_vector(_first_value(attrs, ("IGORWaveUnits",)), count + 1)[1:]
    labels = _string_vector(
        _first_value(
            attrs,
            ("dimLabels", "dimension_labels", "IGORDimensionLabels"),
        ),
        count,
    )
    if not labels:
        # Igor's own: a column per dimension, whose first row is its label
        # (the rows below are the labels of its elements).
        rows = _first_value(attrs, ("IGORWaveDimensionLabels",))
        labels = _string_vector(rows[0] if rows else None, count)

    result: list[dict[str, Any]] = []
    for index, size in enumerate(shape):
        values = _attached_dimension_scale(dataset, index, size)
        if values is None:
            start = float(starts[index]) if starts is not None else 0.0
            delta = float(deltas[index]) if deltas is not None else 1.0
            values = _linear_igor_coordinates(start, delta, size)
        else:
            start = float(values[0])
            delta = float(values[1] - values[0]) if size > 1 else 0.0
        result.append(
            {
                "values": values,
                "start": start,
                "delta": delta,
                "end": float(values[-1]),
                "units": units[index] if units else "",
                "label": labels[index] if labels else "",
            }
        )
    return result


def _attached_dimension_scale(
    dataset: h5py.Dataset,
    index: int,
    size: int,
) -> np.ndarray | None:
    try:
        scales = list(dataset.dims[index].values())
    except Exception:
        return None
    for scale in scales:
        try:
            values = np.asarray(scale, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if values.ndim == 1 and values.size == size:
            return values
    return None


def _igor_array_to_zyx(data: np.ndarray) -> np.ndarray:
    """Igor's (rows, columns, layers, chunks) order to (t,) z, y, x."""
    if data.ndim == 2:
        return np.asarray(data).T[np.newaxis, :, :]
    if data.ndim == 3:
        return np.asarray(data).transpose(2, 1, 0)
    if data.ndim == 4:
        return np.asarray(data).transpose(3, 2, 1, 0)
    raise ValueError("Igor waves must have two to four dimensions.")


def _coords_from_source_axes(
    axis_info: list[dict[str, Any]],
    source_shape: tuple[int, ...],
) -> dict[str, xr.DataArray]:
    x_meta = axis_info[0]
    y_meta = axis_info[1]
    if len(source_shape) >= 3:
        z_meta = axis_info[2]
    else:
        z_meta = {"values": np.array([0.0]), "units": "index", "label": "layer"}
    coords = {
        "z": _coord("z", z_meta, "layer", _numbered_units(z_meta)),
        "y": _coord("y", y_meta, "y", ""),
        "x": _coord("x", x_meta, "x", ""),
    }
    if len(source_shape) == 4:
        coords = {"t": _coord("t", axis_info[3], "t", _numbered_units(axis_info[3])), **coords}
    return coords


def _numbered_units(metadata: dict[str, Any]) -> str:
    """"index" for an axis Igor left unscaled (0, 1, 2, …); "" for one with
    a scaling of its own but no units (energies set with SetScale/P z 700,
    0.5, "" were read as layer numbers, and Make stack renumbered them)."""
    values = np.asarray(metadata.get("values", []), dtype=np.float64)
    return "index" if np.array_equal(values, np.arange(values.size, dtype=np.float64)) else ""


def _coord(
    axis: str,
    metadata: dict[str, Any],
    default_label: str,
    default_units: str,
) -> xr.DataArray:
    label = _text(metadata.get("label")) or default_label
    units = _text(metadata.get("units")) or default_units
    return xr.DataArray(
        np.asarray(metadata["values"], dtype=np.float64),
        dims=(axis,),
        attrs={"long_name": label, "units": units},
    )


def _linear_igor_coordinates(
    start: float,
    delta: float,
    size: int,
) -> np.ndarray:
    end = float(start) + (int(size) - 1) * float(delta)
    if size <= 1:
        return np.array([float(start)], dtype=np.float64)
    return np.linspace(float(start), end, int(size), dtype=np.float64)


def _start_delta_vectors(
    value: Any,
    count: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None, None
    if matrix.ndim == 1 and matrix.size >= 2 * count:
        pairs = matrix[: 2 * count].reshape(count, 2)
        return pairs[:, 0], pairs[:, 1]
    if matrix.ndim != 2:
        return None, None
    if matrix.shape[0] >= count + 1 and matrix.shape[1] == 2:
        # Igor's HDF5 export writes one leading row for data-value scaling,
        # followed by one [delta, start] row for each wave dimension.
        dimensions = matrix[1 : count + 1]
        return (
            np.asarray(dimensions[:, 1], dtype=np.float64),
            np.asarray(dimensions[:, 0], dtype=np.float64),
        )
    if matrix.shape[0] == 2 and matrix.shape[1] >= count:
        # H5XP follows Igor's wave-header order: sfA (delta), then
        # sfB (start). Check this before the ambiguous 2D pair layout.
        return (
            np.asarray(matrix[1, :count], dtype=np.float64),
            np.asarray(matrix[0, :count], dtype=np.float64),
        )
    if matrix.shape[0] >= count and matrix.shape[1] >= 2:
        # Some exporters store one (start, delta) pair per dimension.
        return (
            np.asarray(matrix[:count, 0], dtype=np.float64),
            np.asarray(matrix[:count, 1], dtype=np.float64),
        )
    if matrix.shape[0] >= 2 and matrix.shape[1] >= count:
        return (
            np.asarray(matrix[0, :count], dtype=np.float64),
            np.asarray(matrix[1, :count], dtype=np.float64),
        )
    return None, None


def _axis_scaling_metadata(
    axis_info: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "start": float(axis["start"]),
            "delta": float(axis["delta"]),
            "end": float(axis["end"]),
            "size": int(np.asarray(axis["values"]).size),
            "label": _text(axis.get("label")),
            "units": _text(axis.get("units")),
        }
        for axis in axis_info
    ]


def _h5_attrs(obj) -> dict[str, Any]:
    return {
        str(key): _plain_value(value)
        for key, value in obj.attrs.items()
    }


def _plain_value(value: Any) -> Any:
    if isinstance(value, h5py.Reference):
        return repr(value)
    if isinstance(value, bytes):
        return _text(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _plain_value(value.item())
        return [_plain_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _wave_text(wave: dict[str, Any], value: Any) -> str:
    """A text of an unpacked binary wave."""
    return _text(value, wave.get(_OLD_ENCODING_KEY, "cp1252"))


def _text(value: Any, old_encoding: str = "cp1252") -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.split(b"\0", 1)[0]
        try:
            return text.decode("utf-8")
        except UnicodeDecodeError:
            # From before Igor 7: the computer's encoding, one byte for "µ".
            return text.decode(old_encoding, errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype == "S1":
            # One text, byte by byte: "µ" is two of them in UTF-8.
            return _text(value.tobytes(), old_encoding)
        if value.dtype.kind in {"S", "U"}:
            if value.ndim == 0:
                return _text(value.item(), old_encoding)
            return "".join(_text(item, old_encoding) for item in value.tolist()).split(
                "\0", 1
            )[0]
        if value.ndim == 0:
            return _text(value.item(), old_encoding)
    if isinstance(value, (list, tuple)):
        return "".join(_text(item, old_encoding) for item in value).split("\0", 1)[0]
    return str(value).split("\0", 1)[0]


def _numeric_vector(value: Any, count: int) -> np.ndarray | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size < count:
        return None
    return vector[:count]


def _string_vector(value: Any, count: int, old_encoding: str = "cp1252") -> list[str]:
    if value is None:
        return []
    if isinstance(value, np.ndarray) and value.ndim > 1:
        items = list(value)
    elif isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        items = [value]
    result = [_text(item, old_encoding) for item in items[:count]]
    while len(result) < count:
        result.append("")
    return result


def _first_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    casefolded = {key.casefold(): value for key, value in metadata.items()}
    for key in keys:
        if key.casefold() in casefolded:
            return casefolded[key.casefold()]
    return None


def _first_text(metadata: dict[str, Any], keys: tuple[str, ...]) -> str:
    return _text(_first_value(metadata, keys))
