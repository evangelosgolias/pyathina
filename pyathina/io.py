"""Image-stack import helpers and lightweight TIFF writers."""

from __future__ import annotations

import fnmatch
import json
import math
from pathlib import Path
import re
import struct
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import h5py
import numpy as np
import tifffile
import xarray as xr

from pyathina import file_formats
from pyathina.file_checks import is_file, is_folder
from pyathina.formatting import composed, in_units, plain_digits, same_unit
from pyathina.models import AXES_3D, AXES_4D, DEFAULT_AXIS_UNITS, ImageStack, holds_each
from pyathina import complex_data, ondemand, softimax_ptycho, stxm_hdr
from pyathina.hdf5_parallel import unwritten_images
from pyathina.hdf5_reading import (
    absolute_h5_path,
    decode_h5_value,
    files_linked_to,
    files_not_there,
    h5_attributes,
    h5_get,
    h5_is_list,
    h5_list,
    h5_source_gone,
    h5_units,
    is_image_dataset,
)
from pyathina.nexus_reading import Contents, Signal, athina_unit, is_energy, label_of, scaled, scaling
from pyathina.scan_patterns import name_order
from pyathina.elmitec import (
    build_elmitec_axis_info,
    build_elmitec_import_metadata,
    covers_a_square,
    elmitec_fields_of_view,
    infer_elmitec_z_axis,
    is_scanned,
    nearly_one_value,
    read_elmitec_dat,
    recorded_field_of_view,
)


# Every list of extensions comes from pyathina.file_formats.
_SUPPORTED_STACK_EXTENSIONS = file_formats.STACK_SUFFIXES

# HDF5 file extensions: PtyPy reconstructions (``.ptyr``) and NeXus
# (``.nxs``) too.
HDF5_FILE_EXTENSIONS = file_formats.HDF5_SUFFIXES

# Ordinary pictures, read with Pillow. The frames of an animated GIF or PNG
# become the layers of one stack.
PICTURE_FILE_EXTENSIONS = file_formats.PICTURE_SUFFIXES

# The real images a complex dataset can be read as, when one is asked for
# (complex_component); without one, complex datasets stay complex and their
# image windows choose what to show (pyathina.complex_data).
COMPLEX_IMAGE_COMPONENTS = ("amplitude", "phase")
_COMPLEX_COMPONENT_FUNCTIONS = {
    "amplitude": np.abs,
    "phase": np.angle,
    "real": np.real,
    "imag": np.imag,
}

# Preferred TVIPS stack dataset paths.
#
# The current user dataset convention is:
#   /root/entry/instrument/tvips/data
#
# We keep a few normalized variants as fallbacks because some HDF5 files may expose
# the same logical path with or without a leading slash, or without the top-level
# 'root' group. If none of these paths exists, athina falls back to the previous
# automatic dataset search.
_PREFERRED_H5_DATASET_PATHS = (
    "/root/entry/instrument/tvips/data",
    "root/entry/instrument/tvips/data",
    "/entry/instrument/tvips/data",
    "entry/instrument/tvips/data",
)


def _complex_to_real(data: np.ndarray, component: str) -> np.ndarray:
    try:
        function = _COMPLEX_COMPONENT_FUNCTIONS[component]
    except KeyError:
        raise ValueError(
            f"Unknown complex component {component!r}; expected one of "
            f"{', '.join(_COMPLEX_COMPONENT_FUNCTIONS)}."
        ) from None
    return function(data)


def _h5_images_there(ds: h5py.Dataset) -> tuple[int, str]:
    """How many entries of the first axis of an HDF5 dataset to load, and
    what to say of the images that are not in the file. HDF5 fills them in,
    mostly with zeros, without a word: images that were never written (left
    out where they end the stack), and those of a virtual dataset whose
    files are not there."""
    if ds.ndim < 2 or not ds.size:
        return int(ds.shape[0]), ""
    filled = "zeros" if not ds.fillvalue else f"filled with {ds.fillvalue}"
    total = math.prod(ds.shape[:-2])
    unwritten = unwritten_images(ds)
    if unwritten is not None:
        if ds.ndim == 2:
            return int(ds.shape[0]), f"the image was never written ({filled})"
        written = total - int(unwritten.sum())
        note = f"{written} of {total} images are in the file (the others were never written)"
        begun = np.flatnonzero(~unwritten.reshape(ds.shape[0], -1).all(axis=1))
        count = int(begun[-1]) + 1 if begun.size else 0
        between = int(unwritten[:count].sum())
        if between:
            note += f"; {between} of the {unwritten[:count].size} loaded are {filled}"
        return count, note
    if ds.is_virtual:
        missing, files = _h5_sources_missing(ds)
        if files:
            # (None, when a dataset that can grow ends before theirs.)
            lacking = f"{int(missing.sum())} of {total} images are {filled}, whole or in part: "
            return int(ds.shape[0]), f"{lacking if missing.any() else ''}{files_not_there(files)}"
    return int(ds.shape[0]), ""


def _h5_sources_missing(ds: h5py.Dataset) -> tuple[np.ndarray, list[str]]:
    """Which images of a virtual dataset come, whole or in part, from files
    that are not where it says, and the names of those files; an error when
    none of its files is there."""
    missing = np.zeros(ds.shape[:-2], dtype=bool)
    gone: dict[tuple[str, str], list[str]] = {}
    for source in ds.virtual_sources():
        place = (source.file_name, source.dset_name)
        if "%" in "".join(place):
            gone[place] = []  # a pattern: HDF5 takes the files there are
            continue
        if place not in gone:
            gone[place] = h5_source_gone(ds.file, *place)
        if gone[place]:
            space = source.vspace
            if space.get_select_type() == h5py.h5s.SEL_HYPERSLABS and space.is_regular_hyperslab():
                # Every 4th image, say, of a detector that writes four files.
                # (In a dataset that can grow, without an end: such a
                # selection has no bounds, and asking for them was an error.)
                images = []
                for size, start, *selected in zip(missing.shape, *space.get_regular_hyperslab()):
                    # (Without an end is a count, or one block, of 2^64 - 1.)
                    stride, count, block = (min(number, size) for number in selected)
                    stride = max(stride, block)  # (of one block it is just 1)
                    behind = np.arange(start, size) - start
                    images.append(start + behind[(behind % stride < block) & (behind // stride < count)])
            else:
                low, high = space.get_select_bounds()
                images = [np.arange(a, b + 1) for a, b in zip(low, high)][: missing.ndim]
            missing[np.ix_(*images)] = True
    files = [file for files in gone.values() for file in files]
    if files and all(gone.values()):  # nothing but zeros, of 35 GB in one case
        raise ValueError(files_not_there(files))
    return missing, files


def _read_h5_image_data(
    ds: h5py.Dataset,
    dtype,
    complex_component: str | None = None,
    count: int | None = None,
    scale: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, str | None]:
    """Read an HDF5 dataset, or the first ``count`` entries of its first
    axis, as an array of ``dtype``. ``scale`` makes the numbers of the file
    those of the data (nexus_reading.scaling), before they are cut to ``dtype``.

    Complex values stay complex, in the complex type of ``dtype`` (complex64
    for float32), unless ``complex_component`` asks for one real part. HDF5
    can not convert complex compounds to floats while reading, so a part is
    taken in NumPy.
    """
    is_complex = np.issubdtype(ds.dtype, np.complexfloating)
    component = complex_component if is_complex else None
    if is_complex and component is None:
        dtype = complex_data.complex_dtype(dtype)
    if scale is not None and np.dtype(dtype).kind in "biu":
        dtype = np.float64
    whole = count is None or count == ds.shape[0]
    shape = ds.shape if whole else (count, *ds.shape[1:])
    if ondemand.wants_on_demand(shape, dtype):
        return _read_h5_on_demand(ds, shape, dtype, component, scale), component
    if scale is not None:
        # Read as the file keeps them (a compressed chunk of many images was
        # unpacked for each of them), in double precision one at a time.
        data = np.empty(shape, dtype=dtype)
        together = ds.chunks[0] if ds.chunks else 1
        for first in range(0, shape[0], together):
            for index, values in enumerate(ds[first : min(first + together, shape[0])], first):
                values = scale(values)
                data[index] = values if component is None else _complex_to_real(values, component)
        return data, component
    values = ds if whole and component is None else ds[: shape[0]]
    if component is not None:
        return np.asarray(_complex_to_real(values, component), dtype=dtype), component
    return np.asarray(values, dtype=dtype), None


def _read_h5_on_demand(ds: h5py.Dataset, shape, dtype, component: str | None, scale=None) -> np.ndarray:
    """A large 4D dataset, read chunk by chunk into a private temporary
    file that is memory-mapped instead of held in memory.

    The source file itself is never mapped: a source on a network or cloud
    drive that changes or disconnects would otherwise crash the program.
    """
    dtype = np.dtype(dtype)

    def read_chunk(index: int) -> np.ndarray:
        values = ds[index] if scale is None else scale(ds[index])
        if component is not None:
            values = _complex_to_real(values, component)
        return np.asarray(values, dtype=dtype)

    return ondemand.fill_temporary(shape, read_chunk, dtype=dtype)


def _default_pixel_index_axis_info(shape: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """Return the safe fallback axis metadata.

    Fallback behavior requested by the user:
    - x axis: pixel index 0 .. nx-1, units='px'
    - y axis: pixel index 0 .. ny-1, units='px'
    - z axis: layer number 0 .. nz-1, units='index'

    These defaults are used whenever the HDF5 file does not provide readable axis
    ranges/coordinates for one or more dimensions. A 4D shape
    ``(t, z, y, x)`` adds the chunk axis t: chunk number 0 .. nt-1.
    """
    nz, ny, nx = shape[-3:]
    info = {
        "z": {
            "values": np.arange(nz, dtype=np.float64),
            "label": "layer",
            "units": "index",
        },
        "y": {
            "values": np.arange(ny, dtype=np.float64),
            "label": "y",
            "units": "px",
        },
        "x": {
            "values": np.arange(nx, dtype=np.float64),
            "label": "x",
            "units": "px",
        },
    }
    if len(shape) == 4:
        info["t"] = {
            "values": np.arange(shape[0], dtype=np.float64),
            "label": "t",
            "units": "index",
        }
    return info


def _as_float_1d_array(value: Any, expected_size: int | None = None) -> np.ndarray | None:
    """Try to convert HDF5 metadata into a 1D float coordinate array.

    Returns None if the value is missing, not numeric, or not compatible with the
    expected axis length.
    """
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        return None
    try:
        arr = arr.astype(np.float64)
    except (TypeError, ValueError):
        return None
    if expected_size is not None and arr.size != int(expected_size):
        return None
    return arr


def _linspace_from_range(start: Any, stop: Any, size: int) -> np.ndarray | None:
    """Build a coordinate vector from a start/stop pair, or return None."""
    try:
        start_f = float(start)
        stop_f = float(stop)
    except (TypeError, ValueError):
        return None
    if size <= 0:
        return None
    if size == 1:
        return np.array([start_f], dtype=np.float64)
    return np.linspace(start_f, stop_f, int(size), dtype=np.float64)


def _read_optional_h5_value(h5: h5py.File, path: str | None) -> Any:
    """Read a dataset by absolute HDF5 path, returning None when unavailable.

    This is intended for the user-editable axis-mapping helper below.
    """
    if not path:
        return None
    try:
        node = h5_get(h5, path)
        return decode_h5_value(node[()]) if isinstance(node, h5py.Dataset) else None
    except Exception:
        return None


def _h5_import_profile_data_path(import_profile: dict[str, Any] | None) -> str | None:
    if not isinstance(import_profile, dict):
        return None
    value = str(import_profile.get("data_path", "")).strip()
    return absolute_h5_path(value) if value else None


# More values than this are data, not metadata.
METADATA_VALUES_MAX = 100_000


def _h5_axis_info_from_import_profile(
    h5: h5py.File,
    shape: tuple[int, int, int],
    import_profile: dict[str, Any] | None,
) -> dict[str, dict[str, Any]] | None:
    if not isinstance(import_profile, dict):
        return None
    axes = import_profile.get("axes")
    if not isinstance(axes, dict):
        return None

    axis_info = _default_pixel_index_axis_info(shape)
    axis_names = AXES_4D if len(shape) == 4 else AXES_3D
    expected_sizes = dict(zip(axis_names, shape))
    for axis in axis_names:
        mapping = axes.get(axis)
        if not isinstance(mapping, dict):
            continue
        path = str(mapping.get("path", "")).strip()
        if path:
            node = h5_get(h5, path)
            # (Images put there by mistake are not read: as lists of numbers
            # they take twenty times their memory.)
            no_list = isinstance(node, h5py.Dataset) and not h5_is_list(node)
            value = None if no_list else _read_optional_h5_value(h5, path)
            # A column of values is read as a list; of more values than
            # layers, as a stopped scan leaves them, the first are theirs.
            values = _as_float_1d_array(None if value is None else np.squeeze(value))
            size = expected_sizes[axis]
            if values is None or values.size < size:
                # Numbered, and not called eV: the label and the units are
                # those of the values.
                axis_info[axis]["problem"] = (
                    f"{path} not found" if value is None and not no_list
                    else f"{path} does not give {size} values"
                )
                continue
            known = np.isfinite(values[:size])
            if axis in ("x", "y") and not known.all():
                # Positions a stopped scan did not reach: an image over them
                # could not be drawn.
                axis_info[axis]["problem"] = f"{path} gives {np.count_nonzero(known)} of {size} values"
                continue
            # The unit of the file, unless the profile names one. "px", "index"
            # and "layer" are those of numbered axes: 0 to 2.5 mm were 2.5 px.
            axis_info[axis].update(values=values[:size], units=h5_units(node))
            if axis == "z":
                axis_info[axis]["label"] = path.rstrip("/").rsplit("/", 1)[-1]
        label = str(mapping.get("label", "")).strip()
        units = str(mapping.get("units", "")).strip()
        if label:
            axis_info[axis]["label"] = label
        if units:
            axis_info[axis]["units"] = units
    return axis_info


def reading_error(path: str | Path, exc: Exception) -> str:
    """Why a file could not be read, with its name: it can be one of many."""
    # (str() of a KeyError, as HDF5's are, puts quotes around it.)
    reason = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
    name, reason = Path(path).name, reason or type(exc).__name__
    if isinstance(exc, OSError):  # in plainer words than HDF5's
        for words, meaning in {
            "unable to lock file": "another program is writing it",
            "already open for write": "another program is writing it, or stopped without closing it",
            "truncated file": "the file is cut off",
            "file signature not found": "it is not an HDF5 file, or it is damaged",
        }.items():
            if words in reason:
                reason = meaning
    return reason if reason.startswith(name) else f"{name}: {reason}"


# In a dataset's metadata: what its file lacks ("run.tif: 32 of 40 images are
# in the file (it is cut off)"). Of the file, not of the dataset's history: a
# file athina exports later is whole.
IMPORT_NOTE_KEY = "import_note"
# How many arrays a NeXus file has besides what it calls its data.
OTHER_ARRAYS_KEY = "nexus_other_arrays"
# How many more images or stacks it calls its data, where one was asked for.
MORE_IMAGES_KEY = "nexus_more_images"


def import_remarks(stacks) -> str:
    """What the status bar says of loaded stacks that miss something: axes
    whose values an import profile could not give ("; z axis numbered:
    /entry/mono not found") or that a file leaves unsure, images of a TIFF
    file that are not alike, what is missing in the file (IMPORT_NOTE_KEY)."""
    records = [
        record
        for stack in stacks
        for attrs in [getattr(stack, "data_array", stack).attrs]  # (or a spectrum)
        for record in (attrs, *attrs.get("source_metadata", ()))  # of each file
    ]
    axes: dict[str, dict[str, None]] = {}  # by what is said of them
    for record in records:
        for axis, info in record.get("h5_axis_info", {}).items():
            if "problem" in info:
                axes.setdefault(f"numbered: {info['problem']}", {})[axis] = None
            elif "unsure" in info:
                axes.setdefault(f"is {info['label']}: {info['unsure']}", {})[axis] = None
    remarks = [f"; {', '.join(names)} axis {said}" for said, names in axes.items()][:4]
    left_out = sum(record.get("tiff_images_left_out", 0) for record in records)
    if left_out:
        remarks.append(f"; {left_out} image(s) of another size, type or series left out")
    more = sum(record.get(MORE_IMAGES_KEY, 0) for record in records)
    if more:
        remarks.append(f"; {more} more image dataset(s) of these files left out: Load opens them")
    others = sum(record.get(OTHER_ARRAYS_KEY, 0) for record in records)
    if others:
        remarks.append(f"; {others} other array(s) in the file: Browse… shows them")
    notes = list(dict.fromkeys(record[IMPORT_NOTE_KEY] for record in records if IMPORT_NOTE_KEY in record))
    remarks += [f"; {note}" for note in notes[:2]]
    if len(notes) > 2:
        remarks.append(f"; the same in {len(notes) - 2} more file(s)")
    return "".join(remarks)


def _h5_metadata_from_import_profile(
    h5: h5py.File,
    import_profile: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(import_profile, dict):
        return {}
    mappings = import_profile.get("metadata")
    if not isinstance(mappings, list):
        return {}

    result: dict[str, Any] = {}
    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict):
            continue
        path = str(mapping.get("path", "")).strip()
        if not path:
            continue
        label = str(mapping.get("label", "")).strip() or Path(path).name or f"metadata_{index + 1}"
        node = h5_get(h5, path)
        units = str(mapping.get("units", "")).strip()
        if not units and isinstance(node, h5py.Dataset):
            units = h5_units(node)  # else 0.7 keV was read as 0.7 eV
        if isinstance(node, h5py.Dataset) and (node.size or 0) > METADATA_VALUES_MAX:
            continue  # images, put there by mistake (as the preview says)
        value = _read_optional_h5_value(h5, path)
        if value is None:
            continue
        result[label] = {
            "path": absolute_h5_path(path),
            "value": value,
            "units": units,
        }
    return result


def _extract_h5_axis_info_for_user_tags(
    h5: h5py.File,
    dataset_path: str,
    shape: tuple[int, int, int],
) -> dict[str, dict[str, Any]]:
    """User-editable HDF5 axis mapping helper.

    Edit this function to connect your HDF5 tags/datasets to athina's axis model.
    The expected return value is a dictionary with keys 'x', 'y', and 'z'.
    For each axis you may provide:

        {
            "values": 1D numeric array with exactly the axis length,
            "label":  axis name shown in the UI, e.g. 'energy', 'x', 'sample x',
            "units":  unit string, e.g. 'eV', 'um', 'mm', 'px'
        }

    You do NOT need to fill everything. Any missing or unreadable field falls back to:
        x -> pixel index 0..nx-1 in px
        y -> pixel index 0..ny-1 in px
        z -> layer number 0..nz-1

    Two common ways to populate an axis are shown below:

    1) Exact coordinate vector already stored in the file:
         x_values = _read_optional_h5_value(h5, '/entry/instrument/x_axis')
         axis_info['x']['values'] = _as_float_1d_array(x_values, expected_size=shape[2])

    2) Only a range is stored, so coordinates must be constructed:
         x_start = ds.attrs.get('x_start_um')
         x_stop  = ds.attrs.get('x_stop_um')
         axis_info['x']['values'] = _linspace_from_range(x_start, x_stop, shape[2])
         axis_info['x']['label'] = 'x'
         axis_info['x']['units'] = 'um'

    Notes:
    - shape is always ordered as (z, y, x)
    - dataset_path is the HDF5 path of the selected image stack
    - ds.attrs contains dataset attributes, parent.attrs group attributes, and h5.attrs
      file attributes are also available if you need them
    """
    axis_info = _default_pixel_index_axis_info(shape)

    ds = h5[dataset_path]
    parent = ds.parent if isinstance(ds.parent, h5py.Group) else h5

    # ---------------------------------------------------------------------
    # Fill in your real HDF5 tags below.
    # Everything in this block is optional. If a tag is absent or invalid,
    # athina will automatically fall back to pixels / layer index.
    # ---------------------------------------------------------------------

    # Example placeholders for direct 1D coordinate datasets.
    # Replace the HDF5 paths with the ones used at your beamline / facility.
    x_values = _read_optional_h5_value(h5, None)  # e.g. '/entry/axes/x'
    y_values = _read_optional_h5_value(h5, None)  # e.g. '/entry/axes/y'
    z_values = _read_optional_h5_value(h5, None)  # e.g. '/entry/axes/energy'

    x_values = _as_float_1d_array(x_values, expected_size=shape[2])
    y_values = _as_float_1d_array(y_values, expected_size=shape[1])
    z_values = _as_float_1d_array(z_values, expected_size=shape[0])

    if x_values is not None:
        axis_info['x']['values'] = x_values
        axis_info['x']['label'] = 'x'
        axis_info['x']['units'] = 'px'  # e.g. change to 'um'

    if y_values is not None:
        axis_info['y']['values'] = y_values
        axis_info['y']['label'] = 'y'
        axis_info['y']['units'] = 'px'  # e.g. change to 'um'

    if z_values is not None:
        axis_info['z']['values'] = z_values
        axis_info['z']['label'] = 'z'   # e.g. change to 'energy'
        axis_info['z']['units'] = DEFAULT_AXIS_UNITS['z']  # e.g. change to 'eV'

    # Example placeholders for start/stop metadata stored in attributes.
    # Uncomment/adapt if your file stores only a range and not the full axis vector.
    #
    # x_start = ds.attrs.get('x_start') or parent.attrs.get('x_start') or h5.attrs.get('x_start')
    # x_stop = ds.attrs.get('x_stop') or parent.attrs.get('x_stop') or h5.attrs.get('x_stop')
    # x_from_range = _linspace_from_range(x_start, x_stop, shape[2])
    # if x_from_range is not None:
    #     axis_info['x']['values'] = x_from_range
    #     axis_info['x']['label'] = 'x'
    #     axis_info['x']['units'] = 'um'
    #
    # y_start = ds.attrs.get('y_start') or parent.attrs.get('y_start') or h5.attrs.get('y_start')
    # y_stop = ds.attrs.get('y_stop') or parent.attrs.get('y_stop') or h5.attrs.get('y_stop')
    # y_from_range = _linspace_from_range(y_start, y_stop, shape[1])
    # if y_from_range is not None:
    #     axis_info['y']['values'] = y_from_range
    #     axis_info['y']['label'] = 'y'
    #     axis_info['y']['units'] = 'um'
    #
    # z_start = ds.attrs.get('z_start') or parent.attrs.get('z_start') or h5.attrs.get('z_start')
    # z_stop = ds.attrs.get('z_stop') or parent.attrs.get('z_stop') or h5.attrs.get('z_stop')
    # z_from_range = _linspace_from_range(z_start, z_stop, shape[0])
    # if z_from_range is not None:
    #     axis_info['z']['values'] = z_from_range
    #     axis_info['z']['label'] = 'energy'
    #     axis_info['z']['units'] = 'eV'

    # Optional axis-name placeholders from attributes. Replace these keys with your own.
    # axis_info['x']['label'] = str(ds.attrs.get('x_name', axis_info['x']['label']))
    # axis_info['y']['label'] = str(ds.attrs.get('y_name', axis_info['y']['label']))
    # axis_info['z']['label'] = str(ds.attrs.get('z_name', axis_info['z']['label']))

    _apply_ptypy_axis_info(parent, dataset_path, shape, axis_info)

    return axis_info


def is_ptypy_h5(h5: h5py.File) -> bool:
    """Return whether an open HDF5 file looks like a PtyPy reconstruction."""
    description = decode_h5_value(_read_optional_h5_value(h5, "/header/description"))
    if isinstance(description, str) and "ptypy" in description.casefold():
        return True
    return "/content/obj" in h5 and "/content/probe" in h5


def _apply_ptypy_axis_info(
    parent: h5py.Group,
    dataset_path: str,
    shape: tuple[int, int, int],
    axis_info: dict[str, dict[str, Any]],
) -> None:
    """Calibrate x/y from PtyPy storage ``_psize`` and ``_origin`` (metres).

    PtyPy storages keep pixel size and origin as (y, x) pairs next to their
    ``data`` array. Coordinates are converted to micrometres.
    """
    if not isinstance(parent, h5py.Group) or "_psize" not in parent:
        return
    psize = _as_float_1d_array(_read_optional_h5_value(parent, "_psize"))
    if psize is None or psize.size not in {1, 2} or not np.all(np.isfinite(psize)):
        return
    if np.any(psize <= 0):
        return
    psize = np.broadcast_to(psize, (2,))
    origin = _as_float_1d_array(_read_optional_h5_value(parent, "_origin"), 2)
    if origin is None or not np.all(np.isfinite(origin)):
        origin = np.zeros(2, dtype=np.float64)
    metres_to_um = 1e6
    for index, axis in enumerate(("y", "x")):
        size = shape[1 + index]
        axis_info[axis]["values"] = (
            origin[index] + np.arange(size, dtype=np.float64) * psize[index]
        ) * metres_to_um
        axis_info[axis]["label"] = axis
        axis_info[axis]["units"] = "µm"
    parts = [part for part in dataset_path.split("/") if part]
    if "probe" in parts[:-1]:
        axis_info["z"]["label"] = "mode"
    elif "obj" in parts[:-1]:
        axis_info["z"]["label"] = "layer"


def _build_coords_from_axis_info(shape: tuple[int, ...], axis_info: dict[str, dict[str, Any]]) -> dict[str, xr.DataArray]:
    defaults = _default_pixel_index_axis_info(shape)
    coords: dict[str, xr.DataArray] = {}

    for axis, size in zip(AXES_4D if len(shape) == 4 else AXES_3D, shape):
        meta = dict(defaults[axis])
        meta.update(axis_info.get(axis, {}))

        values = _as_float_1d_array(meta.get("values"), expected_size=size)
        if values is None:
            values = np.asarray(defaults[axis]["values"], dtype=np.float64)

        label = str(meta.get("label", axis)) if meta.get("label", axis) is not None else axis
        units = str(meta.get("units", defaults[axis]["units"])) if meta.get("units", defaults[axis]["units"]) is not None else ""

        coords[axis] = xr.DataArray(
            values,
            dims=(axis,),
            attrs={"units": units, "long_name": label},
        )

    return coords


def _normalize_image_array(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim == 2:
        return arr[np.newaxis, :, :]
    if arr.ndim in (3, 4):
        return arr
    raise ValueError(
        "Unsupported image shape. Expected a 2D image, a 3D stack or 4D "
        "data with shape (ny, nx), (n_images, ny, nx) or "
        "(n_chunks, n_images, ny, nx)."
    )


def rgb_to_grayscale(data: np.ndarray, sample_axis: int = -1) -> np.ndarray:
    """Convert RGB/RGBA samples to Rec. 709 luminance values.

    Alpha is deliberately ignored: athina stores scientific scalar images,
    rather than compositing them against an arbitrary display background.
    """
    rgb = np.moveaxis(np.asarray(data), int(sample_axis), -1)
    if rgb.shape[-1] not in {3, 4}:
        raise ValueError("RGB data must contain three or four color samples.")
    values = rgb[..., :3].astype(np.float64, copy=False)
    return np.tensordot(
        values,
        np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64),
        axes=([-1], [0]),
    )


# What a TIFF file whose samples are red, green and blue says of them (the
# YCbCr of JPEG is read as RGB; LINEAR_RAW is a camera's own colours).
_TIFF_COLORS = ("RGB", "YCBCR", "LINEAR_RAW", "CMYK")


def _tiff_photometric(page) -> str:
    """What the values of a TIFF page say they are: CMYK of four inks, which
    could be others (InkSet). Complex values are never colours. Nor is RGB
    in separate planes from tifffile (and so from scikit-image) a word of
    who wrote the file: it calls any three or four images of a script so."""
    if page.dtype is not None and np.dtype(page.dtype).kind == "c":
        return ""
    name = str(getattr(page.photometric, "name", ""))
    if name == "RGB" and page.planarconfig == 2 and str(page.software).startswith("tifffile"):
        return ""
    return "CMYK" if name == "SEPARATED" and int(page.tags.valueof("InkSet", 1)) == 1 else name


def _tiff_sample_axis(shape, axes: str, photometric: str) -> int | None:
    """The axis that holds three or four color samples. Channels (C) are
    colours only in an RGB file: ImageJ's are images of their own. Samples
    (S) are colours only where the file says so: a detector's are not."""
    colors, counts = photometric.upper(), {4} if photometric == "CMYK" else {3, 4}
    return next(
        (
            index
            for index, name in enumerate(axes)
            if (name == "S" and colors in _TIFF_COLORS or name == "C" and "RGB" in colors)
            and shape[index] in counts
        ),
        None,
    )


def _cmyk_to_rgb(data: np.ndarray, sample_axis: int) -> np.ndarray:
    """The red, green and blue light that four inks leave, on the last axis."""
    full = np.iinfo(data.dtype).max if data.dtype.kind in "iu" else 1.0
    left = full - np.moveaxis(data, sample_axis, -1).astype(np.float64)
    return left[..., :3] * left[..., 3:] / full


def _without_other_samples(data: np.ndarray, axes: str, page) -> tuple[np.ndarray, str]:
    """TIFF data and its axes without samples that are no colours: of a gray
    picture with transparency the gray value (as from PNG), of other pictures
    each sample as a layer. They were taken for the columns of an image."""
    index = axes.find("S")
    if (
        index < 0
        or data.ndim != len(axes)
        or _tiff_sample_axis(data.shape, axes, _tiff_photometric(page)) is not None
    ):
        return data, axes
    others = axes[:index] + axes[index + 1 :]
    if data.shape[index] == 2 and tuple(page.extrasamples) in {(1,), (2,)}:  # transparency
        return data.take(0, axis=index), others
    return np.moveaxis(data, index, 0), f"C{others}"


def _normalize_tiff_image_array(
    data: np.ndarray,
    axes: str,
    photometric: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize TIFF scalar/stack data and identify colour sample axes."""
    arr = np.asarray(data)
    axis_names = str(axes or "").upper()
    sample_axis = _tiff_sample_axis(arr.shape, axis_names, str(photometric))
    # Some plain TIFF writers omit useful axes metadata. A final RGB(A)
    # dimension is nevertheless unambiguous for ordinary 2-D colour images.
    if (
        sample_axis is None
        and "RGB" in str(photometric).upper()
        and arr.ndim == 3
        and arr.shape[-1] in {3, 4}
    ):
        sample_axis = arr.ndim - 1
    if sample_axis is None:
        return _normalize_image_array(arr), {}
    channels = int(arr.shape[sample_axis])
    if photometric == "CMYK":
        mode, gray = "CMYK", rgb_to_grayscale(_cmyk_to_rgb(arr, sample_axis))
    else:
        mode, gray = "RGBA" if channels == 4 else "RGB", rgb_to_grayscale(arr, sample_axis=sample_axis)
    return _normalize_image_array(gray), {
        "source_color_mode": mode,
        "color_conversion": "Rec. 709 luminance",
        "source_tiff_axes": axis_names,
    }


def _build_xarray_from_numpy(
    data: np.ndarray,
    *,
    name: str,
    metadata: dict[str, Any] | None = None,
    coords: dict[str, xr.DataArray] | None = None,
    include_signal_name: bool = True,
) -> xr.DataArray:
    arr = _normalize_image_array(np.asarray(data))
    coord_map = coords if coords is not None else _build_coords_from_axis_info(arr.shape, {})
    attrs = dict(metadata or {})
    if include_signal_name:
        attrs.setdefault("signal_name", name)
    dims = AXES_4D if arr.ndim == 4 else AXES_3D
    return xr.DataArray(arr, dims=dims, coords=coord_map, attrs=attrs, name=name)


def list_h5_datasets(path: str | Path, *, curves: bool = False) -> list[str]:
    """The images and stacks in an HDF5 file by their paths, what a NeXus
    file calls its data first; with ``curves`` its spectra too."""
    with h5py.File(Path(path), "r") as h5:
        contents = Contents(h5)
        signals = [signal.path for signal in (*contents.first, *contents.others) if curves or not signal.is_curve]
        return signals + contents.images


def load_h5_file(path: str | Path, dtype=np.float32) -> ImageStack | xr.DataArray:
    """What an HDF5 file is loaded for: a spectrum, where a NeXus file has
    nothing but spectra as its data; else the images (choose_h5_dataset)."""
    path = Path(path).absolute()
    if not softimax_ptycho.is_softimax_ptycho_file(path):
        with h5py.File(path, "r") as h5:
            contents = Contents(h5)
            spectra = contents.first and all(signal.is_curve for signal in contents.first)
            if spectra and not _preferred_images(h5):
                return _h5_curve(contents, path, contents.first[0])
    return load_stack_from_h5(path, dtype=dtype)


def choose_h5_dataset(path: str | Path) -> str:
    """The images of an HDF5 file to load when none are asked for."""
    with h5py.File(Path(path), "r") as h5:
        return _chosen_images(Contents(h5))


# Small user-editable hook for the primary image dataset path.
#
# If your facility later changes the stack location, edit the tuple near the top of
# this file (_PREFERRED_H5_DATASET_PATHS). For now, athina will first try:
#   /root/entry/instrument/tvips/data
# and only if that is absent will it revert to automatic dataset discovery.
def _preferred_images(h5: h5py.File) -> str | None:
    paths = (path for path in _PREFERRED_H5_DATASET_PATHS if is_image_dataset(h5_get(h5, path)))
    return next(map(absolute_h5_path, paths), None)


def _chosen_images(contents: Contents) -> str:
    """The preferred images, else those a NeXus file calls its data, else the
    largest."""
    h5 = contents.h5
    if preferred := _preferred_images(h5):
        return preferred
    for signal in contents.first:
        if not signal.is_curve:
            return signal.path
    candidates = [signal.path for signal in contents.others if not signal.is_curve] + contents.images
    if is_ptypy_h5(h5):
        # A PtyPy reconstruction's sample image is the object, even when
        # the (multi-mode) probe array is larger.
        objects = [name for name in candidates if name.startswith("/content/obj/")]
        if objects:
            return objects[0]
    if not candidates and contents.first:
        raise ValueError("it holds spectra and no images.")
    if not candidates:
        links = files_linked_to(contents.missing)
        raise ValueError(
            "No numeric 2D, 3D or 4D image datasets were found in this "
            f"HDF5 file{f' ({links})' if links else ''}. Expected TVIPS "
            "data at /root/entry/instrument/tvips/data."
        )

    def sort_key(name: str) -> tuple[int, int]:
        # A stack first (as before 4D support), then 4D data, then a
        # single image; the largest of a kind. The Import window opens
        # any other dataset.
        ds = h5_get(h5, name)
        rank = {3: 2, 4: 1}.get(int(ds.ndim), 0)
        return (rank, int(np.prod(ds.shape)))

    return max(candidates, key=sort_key)


def _h5_metadata(
    contents: Contents,
    dataset_path: str,
    axis_info: dict[str, dict[str, Any]],
    import_profile: dict[str, Any] | None = None,
    layers: int = 1,
) -> dict[str, Any]:
    """The metadata of a dataset; in a NeXus file with those of its own entry,
    and of a signal with what the entry says under athina's names; ``layers``: how
    many images it was planned with, for energies given one by one."""
    h5, signal = contents.h5, contents.signals.get(dataset_path)
    ds = h5_get(h5, dataset_path)
    parent = ds.parent if isinstance(ds.parent, h5py.Group) else h5
    mapped_metadata = _h5_metadata_from_import_profile(h5, import_profile)
    # Of a file without NXdata: the values of the whole file.
    entry = contents.entry_of(dataset_path) if contents.signals else ""
    nexus = {}
    if signal is not None:
        parent = h5_get(h5, signal.group)
        # What the import profile names comes first, and is read first.
        recorded = contents.recorded(signal, layers)
        mapped_metadata |= {name: value for name, value in recorded.items() if name not in mapped_metadata}
        if definition := contents.definition(signal.group):
            nexus["nexus_definition"] = definition
        if start := contents.start_time(signal):
            nexus["timestamp"] = {"value": start, "units": "", "format": "ISO 8601"}
    return {
        "h5_dataset_path": dataset_path,
        **nexus,
        "h5_file_attrs": h5_attributes(h5),
        "h5_group_attrs": h5_attributes(parent),
        "h5_dataset_attrs": h5_attributes(ds),
        "h5_scalar_and_string_items": dict(contents.scalars(entry)),
        "h5_import_profile": dict(import_profile or {}),
        "h5_mapped_metadata": mapped_metadata,
        "h5_axis_info": {
            axis: {
                "label": str(meta.get("label", axis)),
                "units": str(meta.get("units", "")),
                "n_values": int(np.asarray(meta.get("values", [])).size),
                **{key: meta[key] for key in ("problem", "unsure", "file_dimension", "first_dimension") if key in meta},
            }
            for axis, meta in axis_info.items()
        },
        # Placeholder for user mapping of HDF5 metadata into domain-specific attrs.
        "user_metadata": dict(mapped_metadata),
    }


def load_stack_from_h5(
    path: str | Path,
    dataset_path: str | None = None,
    dtype=np.float32,
    import_profile: dict[str, Any] | None = None,
    complex_component: str | None = None,
) -> ImageStack:
    """Load a numeric HDF5 dataset as a calibrated image stack.

    Complex datasets (such as PtyPy object and probe arrays) stay complex,
    unless ``complex_component`` asks for one real part: ``"amplitude"``,
    ``"phase"``, ``"real"`` or ``"imag"``.
    """
    path = Path(path)
    if (
        dataset_path is None
        and _h5_import_profile_data_path(import_profile) is None
        and softimax_ptycho.is_softimax_ptycho_file(path)
    ):
        # A raw SoftiMAX ptychography scan opens as its transmission map;
        # a dataset asked for by path still opens as itself.
        return load_ptycho_transmission_map(path, dtype=dtype)
    chosen = _h5_import_profile_data_path(import_profile) or (absolute_h5_path(dataset_path) if dataset_path else None)
    with h5py.File(path, "r") as h5:
        contents = Contents(h5)
        stack = _h5_stack(contents, path, chosen or _chosen_images(contents), dtype, import_profile, complex_component)
        images = {signal.path for signal in contents.first if not signal.is_curve}
    if chosen is None:
        # A larger one could be in a file that is not there.
        _add_import_note(stack, path, files_linked_to(contents.missing))
        if len(images) > 1:
            stack.data_array.attrs[MORE_IMAGES_KEY] = len(images) - 1
    return stack


def _add_import_note(data: ImageStack | xr.DataArray, path: Path, note: str) -> None:
    if note:
        attrs = getattr(data, "data_array", data).attrs
        attrs[IMPORT_NOTE_KEY] = "; ".join(filter(None, [attrs.get(IMPORT_NOTE_KEY), f"{path.name}: {note}"]))


def _h5_stack(
    contents: Contents,
    path: Path,
    dataset_path: str,
    dtype=np.float32,
    import_profile: dict[str, Any] | None = None,
    complex_component: str | None = None,
) -> ImageStack:
    """One dataset of an open HDF5 file as an image stack."""
    missing: list[str] = []
    ds = h5_get(contents.h5, dataset_path, missing)
    if ds is None and missing:
        raise ValueError(f"{dataset_path}: {files_not_there(missing)}.")
    if ds is None:
        raise ValueError(
            f"Requested HDF5 dataset not found: {dataset_path}. "
            "Expected TVIPS data at /root/entry/instrument/tvips/data."
        )
    if not isinstance(ds, h5py.Dataset):
        raise ValueError(
            f"{dataset_path} is a group, not a dataset: give the path of the images in it."
        )
    # An import profile with axes says itself what the dimensions are.
    signal = None if (import_profile or {}).get("axes") else contents.signals.get(dataset_path)
    images = signal is not None and not signal.is_curve or ds.shape is not None and ds.ndim in {2, 3, 4}
    if not images or ds.dtype.kind not in "biufc":
        raise ValueError(
            f"{dataset_path} holds no images (shape {ds.shape}, {ds.dtype}): "
            "a 2D, 3D or 4D dataset of numbers is expected."
        )
    count, note = _h5_images_there(ds)
    planned = int(ds.shape[0])
    scale = None if signal is None or signal.is_curve else scaling(h5_get(contents.h5, signal.group), signal.field)
    data, component = _read_h5_image_data(ds, dtype, complex_component, count, scale)
    turned = False
    if signal is None or signal.is_curve:
        data = _normalize_image_array(data)
        axis_info = _h5_axis_info(contents.h5, dataset_path, data.shape, import_profile)
    else:
        data, axis_info, turned = _nexus_images(contents, signal, data)
    first = signal is None or signal.is_curve or signal.dimensions[0] == 0  # the layers are the first dimension
    by_layer = count < planned and data.ndim == 3 and not turned and first
    coords = _build_coords_from_axis_info(data.shape, axis_info)
    layers = planned if by_layer else data.shape[-3]
    metadata = _h5_metadata(contents, dataset_path, axis_info, import_profile, layers)
    if by_layer:
        # The photon energies (say) of the images that are there: of a list
        # for all that were planned, each layer was given the first.
        from pyathina.image_operations import rearrange_layers  # (it loads cv2)

        metadata = rearrange_layers(metadata, list(range(count)), n_images=planned)
    if note:
        metadata[IMPORT_NOTE_KEY] = f"{path.name}: {note}"
    if count < planned:
        metadata["hdf5_images_left_out"] = planned - count
    name = f"{path.name}:{dataset_path}" if signal is None else contents.names[dataset_path]
    if component is not None:
        metadata["complex_component"] = component
        name = f"{name} [{component}]"
    data_array = _build_xarray_from_numpy(
        data,
        name=component or "intensity",
        metadata=metadata,
        coords=coords,
    )
    return ImageStack.from_xarray(data_array, name=name, source_path=str(path))


def _nexus_images(
    contents: Contents, signal: Signal, data: np.ndarray
) -> tuple[np.ndarray, dict[str, dict[str, Any]], bool]:
    """The images of a NeXus signal and its axes, from its values, which
    can be fewer along the first dimension; and whether they were turned: of
    a stack with its energies along another dimension (angle, angle, energy)
    the layers become the energies; one image over energies stays one."""
    if signal.colors:
        data = rgb_to_grayscale(data).astype(data.dtype)
    sizes = [data.shape[index] for index in signal.dimensions]
    if not data.size:  # nothing was written, of a first dimension of length 1 that is left out too
        sizes[0] = 0
    data = data.reshape(sizes)
    axes = contents.axes(signal)
    for axis, size in zip(axes, data.shape):
        if "values" in axis:
            axis["values"] = axis["values"][:size]
    energies = [
        index for index, axis in enumerate(axes) if "values" in axis and is_energy(axis["label"], axis["units"])
    ]
    turned = data.ndim == 3 and len(energies) == 1 and energies != [0]
    if turned:
        single = [index for index, size in enumerate(data.shape) if size == 1]
        layers = (single or energies)[0]
        data = np.ascontiguousarray(np.moveaxis(data, layers, 0))
        axes.insert(0, axes.pop(layers))
    data = _normalize_image_array(data)
    axis_info = _default_pixel_index_axis_info(data.shape)
    for name, axis in zip(("t", "z", "y", "x")[-len(axes):], axes):
        known = np.isfinite(axis.get("values", ()))
        if name in "xy" and not known.all():  # an image over them could not be drawn
            axis = {"problem": f"{axis['label']} gives {np.count_nonzero(known)} of {known.size} values"}
        axis_info[name].update(axis)
    if turned and layers:  # Load tells the dimension of the layers, and which it was before: the first
        axis_info["z"].update(file_dimension=signal.dimensions[layers] + 1, first_dimension=signal.dimensions[0] + 1)
    return data, axis_info, turned


def _h5_curve(contents: Contents, path: Path, signal: Signal) -> xr.DataArray:
    """A spectrum of an open NeXus file as a 1D dataset (dimension ``x``)."""
    ds, group = contents.dataset(signal), h5_get(contents.h5, signal.group)
    values = scaled(group, signal.field, h5_list(ds, _loaded_dtype(ds.dtype, np.float64)))
    [axis] = contents.axes(signal)
    x = axis.get("values", np.arange(values.size, dtype=np.float64))
    unwritten = unwritten_images(ds, 0)  # HDF5 gives zeros for them
    there = np.ones(x.size, dtype=bool) if unwritten is None else ~unwritten.ravel()
    if not there.any():
        raise ValueError("its values were never written")
    units = athina_unit(h5_units(ds))
    attrs = {
        **_h5_metadata(contents, signal.path, {"x": axis}),
        "source_filepath": str(path),
        "long_name": label_of(ds, signal.field, units),
        "units": units,
    }
    known = there & np.isfinite(x)
    notes = []
    if not there.all():
        notes.append(f"{np.count_nonzero(there)} of {x.size} points are in the file (the others were never written)")
    if not known[there].all():  # a scan that was stopped
        notes.append(f"{np.count_nonzero(known)} of {np.count_nonzero(there)} points have a place on the axis")
    if notes:
        attrs[IMPORT_NOTE_KEY] = f"{path.name}: {'; '.join(notes)}"
    about = {"long_name": axis.get("label", "point"), "units": axis.get("units", "index")}
    return xr.DataArray(
        values[known],
        dims=("x",),
        coords={"x": xr.DataArray(x[known], dims=("x",), attrs=about)},
        attrs=attrs,
        name=contents.names[signal.path],
    )


def _h5_axis_info(
    h5: h5py.File,
    dataset_path: str,
    shape: tuple[int, ...],
    import_profile: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Axis values for a (z, y, x) or (t, z, y, x) dataset.

    An import profile can map all four axes. The user-tag hook works on the
    z, y and x axes; the chunk axis t then counts chunks.
    """
    from_profile = _h5_axis_info_from_import_profile(h5, shape, import_profile)
    if from_profile is not None:
        return from_profile
    axis_info = _extract_h5_axis_info_for_user_tags(h5, dataset_path, tuple(shape[-3:]))
    if len(shape) == 4:
        axis_info["t"] = _default_pixel_index_axis_info(shape)["t"]
    return axis_info


def load_h5_dataset(
    path: str | Path, dataset_path: str, dtype=np.float32, *, contents: Contents | None = None
) -> ImageStack | xr.DataArray:
    """One dataset of an HDF5 file: images as a stack, a spectrum of a NeXus
    file as a 1D dataset. Complex values stay complex. ``contents``: those of
    the file, where it is open for several of its datasets."""
    path = Path(path).absolute()
    if contents is None:
        with h5py.File(path, "r") as h5:
            return load_h5_dataset(path, dataset_path, dtype, contents=Contents(h5))
    dataset_path = absolute_h5_path(dataset_path)
    signal = contents.signals.get(dataset_path)
    if signal is not None and signal.is_curve:
        return _h5_curve(contents, path, signal)
    return _h5_stack(contents, path, dataset_path, dtype)


def load_all_from_h5(
    path: str | Path, dtype=np.float32, *, unread: list[str] | None = None, everything: bool = True
) -> list[ImageStack | xr.DataArray]:
    """The numeric image datasets of an HDF5 file, and the images and spectra
    a NeXus file calls its data, those first; without ``everything`` of a
    NeXus file only these.

    Complex datasets, such as PtyPy object and probe arrays, stay complex.
    One that cannot be read, in a damaged file, is an error; with a list
    ``unread`` it is added there ("file:/path (reason)"), if others load.
    """
    path = Path(path)
    if softimax_ptycho.is_softimax_ptycho_file(path):
        # Its image datasets are placeholders (eiger_integrals is left NaN)
        # and position tables; the frames give the transmission map.
        return [load_ptycho_transmission_map(path, dtype=dtype)]
    loaded: list[ImageStack | xr.DataArray] = []
    with h5py.File(path, "r") as h5:
        contents = Contents(h5)
        links = files_linked_to(contents.missing)
        failed = [f"{path.name}:{place} ({why})" for place, why in contents.left_out]
        others = [signal.path for signal in contents.others] + contents.images
        chosen = [signal.path for signal in contents.first]
        if everything or not chosen or _preferred_images(h5):
            chosen, others = chosen + others, []
        if not chosen:
            raise ValueError(
                "No numeric 2D, 3D or 4D image datasets were found in this HDF5 file"
                + (f": {'; '.join(filter(None, [links, *failed]))}." if links or failed else ".")
            )
        for index, dataset_path in enumerate(chosen, start=1):
            try:
                loaded.append(load_h5_dataset(path, dataset_path, dtype, contents=contents))
            except Exception as exc:
                nothing_left = index == len(chosen) and not loaded
                if unread is None or isinstance(exc, MemoryError) or nothing_left:
                    raise
                failed.append(f"{path.name}:{dataset_path} ({exc})")
    if unread is not None:
        unread.extend(failed)
    _add_import_note(loaded[0], path, links)
    if others:
        getattr(loaded[0], "data_array", loaded[0]).attrs[OTHER_ARRAYS_KEY] = len(others)
    return loaded


def _loaded_dtype(stored: np.dtype, dtype) -> np.dtype:
    """The type to load ``stored`` values as when ``dtype`` is asked for:
    complex values stay complex."""
    if np.issubdtype(stored, np.complexfloating):
        return complex_data.complex_dtype(dtype)
    return np.dtype(dtype)


def _read_npy_chunks_on_demand(path: Path, dtype) -> np.ndarray | None:
    """A large 4D ``.npy`` array copied chunk by chunk, with plain reads,
    into a temporary file read on demand; ``None`` if it is not one.

    The file itself is never memory-mapped (see :mod:`pyathina.ondemand`).
    """
    with open(path, "rb") as handle:
        try:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                header = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                header = np.lib.format.read_array_header_2_0(handle)
            else:
                return None
        except ValueError:
            return None
        shape, fortran_order, stored = header
        stored = np.dtype(stored)
        dtype = _loaded_dtype(stored, dtype)
        if (
            fortran_order
            or stored.hasobject
            or not ondemand.wants_on_demand(shape, dtype)
        ):
            return None
        offset = handle.tell()
        chunk_shape = tuple(int(size) for size in shape[1:])
        chunk_bytes = int(np.prod(chunk_shape, dtype=np.int64)) * stored.itemsize

        def read_chunk(index: int) -> np.ndarray:
            handle.seek(offset + index * chunk_bytes)
            raw = handle.read(chunk_bytes)
            if len(raw) != chunk_bytes:
                raise ValueError(f"{path.name} ends before chunk {index}.")
            return np.frombuffer(raw, dtype=stored).reshape(chunk_shape)

        return ondemand.fill_temporary(shape, read_chunk, dtype=dtype)


def load_stack_from_npy(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load a NumPy array as an image stack (2D to 4D).

    Large 4D arrays are read on demand (see :mod:`pyathina.ondemand`).
    """
    path = Path(path)
    with open(path, "rb") as handle:
        if handle.read(6) != b"\x93NUMPY":  # (np.load speaks of pickled objects)
            raise ValueError(f"{path.name} is not a NumPy array file (.npy), or it is damaged.")
    data = _read_npy_chunks_on_demand(path, dtype)
    if data is None:
        data = np.load(path)
        data = np.asarray(data, dtype=_loaded_dtype(data.dtype, dtype))  # writable
    data_array = _build_xarray_from_numpy(data, name="intensity", metadata={"user_metadata": {}})
    return ImageStack.from_xarray(data_array, name=path.name, source_path=str(path))


def load_stack_from_tiff(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load a TIFF image or stack.

    A hyperstack with time frames and slices (ImageJ ``TZYX``, or athina's
    own 4D export) gives 4D data, one chunk per frame. Large ones are read
    on demand, one frame at a time. athina's own export comes back in double
    precision where single precision, the default, does not hold its values.
    """
    path = Path(path)
    with tifffile.TiffFile(path) as tiff:
        cut = _cut_off_tiff(path, tiff)
        photometric = _tiff_photometric(tiff.pages[0])
        if cut is None:
            series = tiff.series[0]
            keyframe, shape, stored = series.keyframe, series.shape, series.dtype
            axes = str(getattr(series, "axes", "") or "").upper()
            alike = _tiff_series_alike(tiff)
            left_out = sum(len(one.pages) for one in tiff.series) - sum(
                len(one.pages) for one in alike
            )
        else:
            keyframe = tiff.pages[0]
            raw, axes, left_out = cut.values, cut.axes, cut.left_out
            shape, stored = raw.shape, raw.dtype
        dtype = _loaded_dtype(stored, dtype)
        own = _own_export(tiff)
        # Values single precision may not hold: the export promises them back.
        double = own is not None and dtype == np.float32 and not np.can_cast(stored, dtype)
        layout = _tiff_chunk_layout(shape, axes)
        chunked, frames_first = layout if layout is not None else (None, True)
        if (
            cut is None
            and chunked is not None
            and frames_first
            and ondemand.wants_on_demand(chunked, dtype)
        ):
            per_chunk = int(chunked[1])
            if double:  # (its values are not known before they are read)
                dtype = _keeps_every(stored)
            data = ondemand.fill_temporary(
                chunked,
                lambda index: np.asarray(
                    _tiff_values(
                        path,
                        [series],
                        key=range(index * per_chunk, (index + 1) * per_chunk),
                    ),
                    dtype=dtype,
                ).reshape(chunked[1:]),
                dtype=dtype,
            )
            color_metadata = {}
        else:
            if cut is None:
                raw = _tiff_values(path, alike)
                if len(alike) > 1:
                    axes = f"I{keyframe.axes}".upper()
            if chunked is not None and not frames_first:
                raw = raw.transpose(1, 0, 2, 3)  # slices first in the file
            elif chunked is None:
                raw, axes = _without_other_samples(raw, axes, keyframe)
            data, color_metadata = _normalize_tiff_image_array(
                raw, "" if chunked is not None else axes, photometric
            )
            if chunked is None and np.ndim(data) == 4:
                # 4D after turning colour samples into gray (TZYXS), or four
                # axes without time frames (channels, say): which axis holds
                # the chunks must be known, it is not guessed.
                remaining = axes
                if color_metadata:
                    sample = _tiff_sample_axis(raw.shape, axes, photometric)
                    remaining = axes[:sample] + axes[sample + 1 :]
                layout = _tiff_chunk_layout(np.shape(data), remaining)
                if layout is None:
                    raise ValueError(
                        f"{path.name} has four dimensions (axes "
                        f"{axes or 'unknown'}) but no time axis with slices. "
                        "athina reads 4D TIFF files as time series of stacks "
                        "(ImageJ axes TZYX)."
                    )
                if not layout[1]:
                    data = np.asarray(data).transpose(1, 0, 2, 3)
            if double and not holds_each(data, dtype):
                dtype = np.dtype(np.float64) if holds_each(data, np.float64) else _keeps_every(stored)
            data = np.asarray(data, dtype=dtype)
            own_shape = _own_4d_export(tiff) if cut is None else None
            if own_shape is not None and data.ndim < 4:
                # athina's own 4D export with one chunk, or one layer in each
                # chunk: the TIFF series drops an axis of length one.
                if int(np.prod(own_shape)) == data.size:
                    data = data.reshape(own_shape)
                elif data.ndim == 3:  # written before the shape was (1.42.2)
                    data = data[:, np.newaxis]
        if own is not None and cut is not None:
            own = _own_export_cut_off(own, np.shape(data))
    metadata = {
        "user_metadata": {},
        # athina's own export: the dataset's metadata (units, note, drawing)
        **(_own_export_attrs(own) if own is not None else {}),
        "source_format": "tiff",
        **color_metadata,
        **({"tiff_images_left_out": left_out} if left_out else {}),
        **({IMPORT_NOTE_KEY: cut.note} if cut is not None else {}),
        **({"tiff_cut_off": cut.lacks} if cut is not None and cut.lacks else {}),
    }
    data_array = _build_xarray_from_numpy(data, name="intensity", metadata=metadata)
    if own is not None:
        data_array = data_array.assign_coords(
            _own_export_coords(own, dict(data_array.sizes))
        )
    return ImageStack.from_xarray(data_array, name=path.name, source_path=str(path))


def _keeps_every(stored: np.dtype) -> np.dtype:
    """The type for each value of ``stored``: float64, but 64-bit integers stay
    integers, as float64 has only every second one above 2**53."""
    return stored.newbyteorder("=") if stored.kind in "iu" and stored.itemsize == 8 else np.dtype(np.float64)


def _own_export(tiff) -> dict | None:
    """The description athina's TIFF export writes (coordinates, attrs), or
    None for other TIFF files."""
    try:
        said = (tiff.shaped_metadata or [{}])[0]
    except Exception:  # no such description
        return None
    if isinstance(said, dict) and bool(said.get("pyathina_tiff_export")):
        if isinstance(said.get("attrs"), dict):
            # What the file it was loaded from lacked, or each of the files
            # of a joined stack: this one is whole.
            of_files = said["attrs"].get("source_metadata")
            records = [said["attrs"], *(of_files if isinstance(of_files, list) else ())]
            for key in (IMPORT_NOTE_KEY, OTHER_ARRAYS_KEY, MORE_IMAGES_KEY, "tiff_images_left_out", "tiff_cut_off"):
                for record in records:
                    if isinstance(record, dict):
                        record.pop(key, None)
        return said
    return None


def _own_export_cut_off(said: dict, shape: tuple[int, ...]) -> dict:
    """athina's export of which only the first layers (chunks, of 4D data)
    are in the file, with the coordinates and the metadata of those."""
    axis = "t" if len(shape) == 4 else "z"
    try:
        entry = said["coordinates"][axis]
        n_images = len(entry["values"])
        first = {**entry, "values": entry["values"][: shape[0]]}
    except (KeyError, TypeError):
        return said
    said = {**said, "coordinates": {**said["coordinates"], axis: first}}
    if axis == "z" and isinstance(said.get("attrs"), dict):
        from pyathina.image_operations import rearrange_layers  # (it loads cv2)

        said["attrs"] = rearrange_layers(
            said["attrs"], list(range(shape[0])), n_images=n_images
        )
    return said


def _own_export_frame(said: dict) -> tuple[int, int] | None:
    """(the frame, the layers of its stack) of athina's export of one frame,
    else None."""
    frame = said.get("exported_frame_index")
    coordinates = said.get("coordinates")
    z = coordinates.get("z") if isinstance(coordinates, dict) else None
    values = _as_float_1d_array(z.get("values")) if isinstance(z, dict) else None
    if not isinstance(frame, int) or values is None or not values.size:
        return None
    # The export keeps the frame number as asked and writes the nearest one.
    return max(0, min(frame, values.size - 1)), int(values.size)


def _own_export_attrs(said: dict) -> dict[str, Any]:
    """The dataset's metadata athina's TIFF export kept. Of one frame, what
    belongs to each layer (marks, per-layer records) is that frame's only."""
    attrs = said.get("attrs")
    if not isinstance(attrs, dict):
        return {}
    one = _own_export_frame(said)
    if one is None:
        return attrs
    from pyathina.image_operations import rearrange_layers  # (it loads cv2)

    frame, n_images = one
    return rearrange_layers(attrs, [frame], n_images=n_images)


def _own_export_coords(said: dict, sizes: dict[str, int]) -> dict[str, xr.DataArray]:
    """The coordinates (values and attrs) athina's TIFF export kept, of each
    axis whose length is the data's; the other axes keep their pixels."""
    saved = said.get("coordinates")
    coords: dict[str, xr.DataArray] = {}
    if not isinstance(saved, dict):
        return coords
    one = _own_export_frame(said)
    for axis, size in sizes.items():
        entry = saved.get(axis)
        if not isinstance(entry, dict):
            continue
        values = _as_float_1d_array(entry.get("values"))
        if values is None:
            continue
        if axis == "z" and one is not None and size == 1:
            values = values[one[0] : one[0] + 1]  # one frame: its own z value
        if values.size != size:
            continue
        attrs = entry.get("attrs")
        coords[axis] = xr.DataArray(
            values, dims=(axis,), attrs=dict(attrs) if isinstance(attrs, dict) else {}
        )
    return coords


class _CutOffTiff(NamedTuple):
    """What there is of a TIFF file that ends too early."""

    values: np.ndarray
    axes: str
    left_out: int  # images of another size or type
    note: str
    lacks: str  # "images" for sure, by the "end" of its pages, or "": perhaps none


def _cut_off_tiff(path: Path, tiff) -> _CutOffTiff | None:
    """The whole images of a TIFF file that ends too early: a copy that
    stopped, a disk that was full, a file still being written. None for a
    whole file. (tifffile gives the first image alone, as if it were all
    there is, or an error.)"""
    size = tiff.filehandle.size
    headers, missing = _tiff_page_chain(tiff)
    count = len(headers)
    if not count:
        raise ValueError("the file is cut off, or damaged, before its first image")
    first = tiff.pages[0]
    lead, letters = _tiff_axes_described(tiff, first)
    described = math.prod(lead)

    def whole(page) -> bool:
        if not page.size and page.index:
            return True  # a later page without an image (of notes, say)
        if page.is_contiguous:
            # tifffile reads what the image takes: some programs write a
            # larger number of bytes than there are.
            return page.dataoffsets[0] + page.nbytes <= size
        lengths = page.databytecounts
        if page.size and page.compression == 1 and page.planarconfig == 1 and not page.is_tiled:
            # In strips too; some give the last one, of fewer rows, the length
            # of the others.
            row, rows = page.nbytes // page.imagelength, page.rowsperstrip
            lengths = [
                min(length, row * max(0, min(rows, page.imagelength - index * rows)))
                for index, length in enumerate(lengths)
            ]
        return bool(page.dataoffsets) and all(
            offset + length <= size for offset, length in zip(page.dataoffsets, lengths)
        )

    # Stacks as ImageJ and tifffile write them: all images in a row, and the
    # headers of the other pages, if they have any, behind the last one. (A
    # header before that: single images, saved from a longer stack with its
    # description. The headers were read as an image.)
    in_a_row = 0
    if described > count and first.dataoffsets and first.is_contiguous:
        start = first.dataoffsets[0]
        behind = [place for place in (*headers, missing) if place > start]
        if not behind or min(behind) >= start + described * first.nbytes:
            in_a_row = min(described, max(0, size - start) // first.nbytes)
    if not missing and (
        in_a_row == described or in_a_row <= count and whole(tiff.pages[count - 1])
    ):
        return None

    left_out = 0
    if in_a_row and (missing or in_a_row > count):
        values = np.fromfile(
            path,
            dtype=first.dtype.newbyteorder(tiff.byteorder),
            count=in_a_row * math.prod(first.shape),
            offset=start,
        ).reshape(in_a_row, *first.shape)
    else:
        pages = [page for page in map(tiff.pages.__getitem__, range(count)) if whole(page)]
        kind = (first.shape, first.axes, first.dtype)
        alike = [page for page in pages if (page.shape, page.axes, page.dtype) == kind]
        if not alike:
            raise ValueError("the file is cut off before the end of its first image")
        values, left_out = _tiff_page_values(path, alike), len(pages) - len(alike)
    there = len(values)
    # Whether something is missing. The next header would stand near the end of
    # the file, a little behind it: a place far from there is none. A program
    # can leave such a word where a 0 belongs, in all its files.
    lacks = ""
    if there < described or not missing or there + left_out < count:
        lacks = "images"
    elif size - 4096 <= missing <= size + 2 * first.nbytes + 65536:
        lacks = "end"
    note = (
        f"{there} of {described} images are in the file (it is cut off)"
        if there < described
        else f"the file {'is' if lacks else 'seems to be'} cut off after {there} image(s)"
    )
    axes = f"I{first.axes}"
    if len(lead) == 2 and there >= lead[1]:  # the whole time frames
        frames = there // lead[1]
        if there % lead[1]:
            note += f"; the first {frames * lead[1]} are loaded"
        values = values[: frames * lead[1]].reshape(frames, lead[1], *first.shape)
        axes = f"{letters}{first.axes}"
    return _CutOffTiff(values, axes.upper(), left_out, f"{path.name}: {note}", lacks)


def _tiff_page_chain(tiff) -> tuple[set[int], int]:
    """Where the page headers of a TIFF file are that are whole, and where the
    last of them says that the next one is: 0 at the end of a whole file, else
    a place without a header, mostly behind the end of the file."""
    form, handle = tiff.tiff, tiff.filehandle
    handle.seek(8 if form.version == 43 else 4)  # (43: BigTIFF)
    (place,) = struct.unpack(form.offsetformat, handle.read(form.offsetsize))
    seen: set[int] = set()
    while place and place not in seen:  # (a circle ends for tifffile too)
        handle.seek(place)
        head = handle.read(form.tagnosize)
        tags = struct.unpack(form.tagnoformat, head)[0] if len(head) == form.tagnosize else 0
        length = tags * form.tagsize
        rest = handle.read(length + form.offsetsize) if 0 < tags <= 4096 else b""
        if len(rest) < max(1, length):
            return seen, place
        seen.add(place)
        if len(rest) < length + form.offsetsize:  # cut off within that word
            return seen, place + form.tagnosize + length
        (place,) = struct.unpack(form.offsetformat, rest[length:])
    return seen, 0


def _tiff_axes_described(tiff, first) -> tuple[tuple[int, ...], str]:
    """The axes above the single image that the file's own description
    (ImageJ's or tifffile's) gives, longer than one: ((5, 8), "TZ")."""
    ndim = len(first.shape)
    try:
        if tiff.is_imagej:
            said = tiff.imagej_metadata or {}
            sizes = [said.get("frames", 1), said.get("slices", 1)]
            if ndim == 2:  # (else the channels are the image's colors)
                sizes.append(said.get("channels", 1))
            letters = "TZC"
            if max(sizes) < 2 or str(said.get("order", "czt")).lower() not in {"czt", "default"}:
                sizes, letters = [max(math.prod(sizes), said.get("images", 1))], "I"
        else:
            said = json.loads(first.description)
            shape = said["shape"]
            sizes, letters = shape[:-ndim], str(said.get("axes") or "")
            if tuple(shape[-ndim:]) != tuple(first.shape):
                return (), ""
            if len(letters) != len(shape):
                letters = "I" * len(sizes)
        lead = [(int(n), axis) for n, axis in zip(sizes, letters) if int(n) > 1]
    except (AttributeError, KeyError, TypeError, ValueError):
        return (), ""  # no such description
    return tuple(n for n, _axis in lead), "".join(axis for _n, axis in lead)


def _tiff_page_values(path: Path, pages: list) -> np.ndarray:
    """The images of single pages (tifffile's); as _tiff_values, with Pillow
    for compressions tifffile needs another package for."""
    try:
        return np.stack([np.asarray(page.asarray()) for page in pages])
    except ValueError as error:
        values = _pillow_tiff_pages(path, pages) if "imagecodecs" in str(error) else None
        if values is None:
            raise
        return values


def _tiff_series_alike(tiff) -> list:
    """The series of a TIFF file that make its stack. Images written one by
    one, as a loop with tifffile does, are a series each: those of the first
    one's size and type are the layers. Of 4D data, and of a file whose
    format tells its series apart (the positions of OME-TIFF), the first
    series alone."""
    first = tiff.series[0]

    def images(series) -> tuple | None:
        page = series.keyframe
        if (
            series.kind not in {"shaped", "generic", "uniform"}
            or len(series.shape) > len(page.shape) + 1
            or len(series.pages) * page.size != series.size
        ):
            return None
        return page.shape, page.axes, series.dtype

    if images(first) is None:
        return [first]
    return [series for series in tiff.series if images(series) == images(first)]


def _tiff_values(path: Path, series: list, key: range | None = None) -> np.ndarray:
    """The values of a TIFF series (of its pages ``key``), or the images of
    several in the order of the file."""
    pages = [page for one in series for page in one.pages]
    try:
        if len(series) == 1:
            return np.asarray(series[0].asarray(key=key))
        images = np.concatenate(
            [np.asarray(one.asarray()).reshape(-1, *one.keyframe.shape) for one in series]
        )
        return images[np.argsort([page.index for page in pages])]
    except ValueError as error:
        if (
            "imagecodecs" not in str(error)
            or series[0].is_multifile  # OME-TIFF, with pages of other files
            or series[0].transform is not None
            or None in pages  # missing in the file
        ):
            raise
        # LZW and some other compressions need that package, which is not
        # among athina's; Pillow reads them.
        if len(series) > 1:
            pages.sort(key=lambda page: page.index)
        elif key is not None:
            pages = [pages[index] for index in key]
        values = _pillow_tiff_pages(path, pages)
        if values is None:
            raise
        whole = len(series) == 1 and key is None
        return values.reshape(series[0].shape) if whole else values


def _pillow_tiff_pages(path: Path, pages: list) -> np.ndarray | None:
    """Pages of a TIFF file (tifffile's), read with Pillow. None when it can
    not read them, or would change their values: it inverts some pictures,
    turns others, reads 16-bit colours at 8 bits and mixes up the bytes of
    big-endian files but for uint16."""
    from PIL import Image

    first = pages[0].keyframe
    kind = first.photometric.name
    dtype = first.dtype.newbyteorder("=")
    if (
        not (
            kind in {"MINISBLACK", "RGB", "PALETTE"}
            or kind == "YCBCR" and first.compression.name == "JPEG"
        )
        or first.bitspersample not in {8, 16, 32}
        or 1 in first.extrasamples  # colours multiplied by their alpha
        or first.parent.byteorder == ">" and dtype.itemsize > 1 and dtype != np.uint16
    ):
        return None
    images = []
    try:
        with Image.open(path) as picture:
            for page in pages:
                picture.seek(page.index)
                if picture.getexif().get(_EXIF_ORIENTATION_TAG, 1) != 1:
                    return None
                values = np.asarray(picture)
                if (
                    values.shape != first.shape
                    or values.itemsize < dtype.itemsize
                    or (values.dtype.kind == "f") != (dtype.kind == "f")
                ):
                    return None
                # Pillow holds uint32 and int16 values as int32.
                images.append(values.astype(dtype))
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError):
        return None
    return np.stack(images)


def _own_4d_export(tiff) -> tuple[int, ...] | None:
    """The shape a TIFF file says it holds when it is athina's export of a 4D
    dataset (() when written before the shape was), else None."""
    try:
        said = (tiff.shaped_metadata or [{}])[0]
    except Exception:  # no such description
        return None
    if not (
        isinstance(said, dict)
        and bool(said.get("pyathina_tiff_export"))
        and str(said.get("axes", "")).upper() == "TZYX"
    ):
        return None
    try:
        shape = tuple(int(size) for size in said.get("pyathina_shape") or ())
    except (TypeError, ValueError):
        return ()
    return shape if len(shape) == 4 else ()


def _tiff_chunk_layout(shape, axes: str) -> tuple[tuple[int, int, int, int], bool] | None:
    """(t, z, y, x) for a TIFF series with time frames and slices, and
    whether frames come first in the file; None for other series (a plain
    stack, colour samples)."""
    shape = tuple(int(size) for size in shape)
    axes = str(axes or "").upper()
    if len(shape) != 4 or len(axes) != 4 or not axes.endswith("YX"):
        return None
    leading = axes[:2]
    if "T" not in leading or any(axis not in "TZIQ" for axis in leading):
        return None  # colour channels (C, S) or other dimensions
    sizes = dict(zip(axes, shape))
    other = leading.replace("T", "", 1) or "T"
    frames_first = leading[0] == "T"
    t_size = shape[0] if frames_first else shape[1]
    z_size = shape[1] if frames_first else shape[0]
    return (t_size, z_size, sizes["Y"], sizes["X"]), frames_first


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_EXIF_ORIENTATION_TAG = 0x0112
# Colour modes of pictures, as the metadata names them (Pillow's names
# otherwise: RGB, RGBA, CMYK).
_PICTURE_COLOR_MODE_NAMES = {"P": "palette", "PA": "palette"}


def load_stack_from_picture(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load a PNG, JPEG or GIF picture.

    The frames of an animated GIF or PNG become the layers of one stack.
    Colour pictures are turned to gray (Rec. 709 luminance, as colour TIFF
    files are); gray pictures saved in colour keep their values exactly.
    A picture is turned as its EXIF orientation says, as viewers show it.
    """
    from PIL import Image, ImageSequence

    path = Path(path)
    data = None
    converted = False
    with Image.open(path) as picture:
        picture_format = str(picture.format or "").upper()
        source_mode = picture.mode
        try:
            orientation = int(picture.getexif().get(_EXIF_ORIENTATION_TAG, 1))
        except Exception:  # a broken EXIF block leaves the picture as stored
            orientation = 1
        single = int(getattr(picture, "n_frames", 1)) == 1
        fine = picture_format == "PNG" and _png_holds_16_bit_color(path)
        if fine and single:
            # Pillow reads 16-bit colour at 8 bits; OpenCV keeps all 16.
            gray, converted = _gray_picture_values(_read_16_bit_color_png(path))
            data = np.asarray(
                _apply_exif_orientation(gray, orientation), dtype=dtype
            )[np.newaxis]
        else:
            # A JPEG file's second frame (MPO) is a preview or the other half
            # of a stereo pair, not a layer.
            only_first = picture_format in {"JPEG", "MPO"}
            count = 1 if only_first else int(getattr(picture, "n_frames", 1))
            frames = [picture] if only_first else ImageSequence.Iterator(picture)
            filled = 0
            for frame in frames:
                if filled == count:
                    break
                gray, frame_converted = _picture_frame_values(frame)
                gray = _apply_exif_orientation(gray, orientation)
                if data is None:
                    data = np.empty((count, *gray.shape), dtype=dtype)
                elif gray.shape != data.shape[1:]:
                    raise ValueError(f"The frames of {path.name} differ in size.")
                data[filled] = gray
                converted = converted or frame_converted
                filled += 1
            if data is None:
                raise ValueError(f"{path.name} holds no image.")
            data = data[:filled]
    metadata: dict[str, Any] = {
        "user_metadata": {},
        "source_format": "jpeg" if picture_format == "MPO" else picture_format.lower(),
    }
    if converted:
        metadata["source_color_mode"] = _PICTURE_COLOR_MODE_NAMES.get(
            source_mode, source_mode
        )
        metadata["color_conversion"] = "Rec. 709 luminance"
    if fine and not single:
        metadata[IMPORT_NOTE_KEY] = (
            f"{path.name}: the colors of its frames have 16 bits, of which only the upper 8 can be read "
            "(save each frame as a PNG or TIFF file of its own to keep all)"
        )
    data_array = _build_xarray_from_numpy(data, name="intensity", metadata=metadata)
    return ImageStack.from_xarray(data_array, name=path.name, source_path=str(path))


def _picture_frame_values(frame) -> tuple[np.ndarray, bool]:
    """One picture frame (a Pillow image) as a 2-D array, and whether its
    colours were turned to luminance."""
    mode = frame.mode
    if mode == "1":
        return np.asarray(frame, dtype=np.uint8), False
    if mode in {"L", "I", "F"} or mode.startswith("I;16"):
        return np.asarray(frame), False
    if mode == "LA":
        return np.asarray(frame)[..., 0], False
    if mode not in {"RGB", "RGBA"}:
        # Palette (GIF, PNG) and CMYK (JPEG) pictures. Via RGBA, a palette's
        # transparency raises no warning; alpha is ignored either way.
        has_alpha = mode == "PA" or "transparency" in frame.info
        frame = frame.convert("RGBA" if has_alpha else "RGB")
    return _gray_picture_values(np.asarray(frame))


def _gray_picture_values(samples: np.ndarray) -> tuple[np.ndarray, bool]:
    """Gray values from colour samples (last axis; alpha is ignored), and
    whether they were turned to luminance: equal channels are a gray
    picture saved in colour, and keep their values exactly."""
    red, green, blue = samples[..., 0], samples[..., 1], samples[..., 2]
    if np.array_equal(red, green) and np.array_equal(green, blue):
        return red, False
    return rgb_to_grayscale(samples), True


def _png_holds_16_bit_color(path: Path) -> bool:
    """Whether a PNG file holds 16-bit colour samples (or gray with alpha,
    which Pillow reads at 8 bits too), from its header (the IHDR chunk
    follows the signature)."""
    with open(path, "rb") as handle:
        head = handle.read(26)
    return (
        len(head) == 26
        and head[:8] == _PNG_SIGNATURE
        and head[12:16] == b"IHDR"
        and head[24] == 16  # bit depth
        and head[25] in (2, 4, 6)  # colour type: RGB, gray with alpha, RGBA
    )


def _read_16_bit_color_png(path: Path) -> np.ndarray:
    """The red, green and blue samples of a 16-bit color PNG file."""
    import cv2

    raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[-1] not in (3, 4):
        raise ValueError(f"{path.name} could not be read as a 16-bit color PNG.")
    return raw[..., 2::-1]  # OpenCV gives blue, green, red (and alpha)


def _apply_exif_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """An image turned as its EXIF orientation says to show it: the steps
    of Pillow's ``ImageOps.exif_transpose``, on the first two axes."""
    if orientation == 2:
        return image[:, ::-1]
    if orientation == 3:
        return image[::-1, ::-1]
    if orientation == 4:
        return image[::-1]
    if orientation == 5:
        return np.swapaxes(image, 0, 1)
    if orientation == 6:
        return np.rot90(image, -1)
    if orientation == 7:
        return np.swapaxes(image[::-1, ::-1], 0, 1)
    if orientation == 8:
        return np.rot90(image, 1)
    return image


def load_stack_from_dat(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load an Elmitec/UView DAT file with instrument metadata."""
    path = Path(path)
    parsed = read_elmitec_dat(path)
    data = np.asarray(parsed.data, dtype=dtype)
    axis_info = build_elmitec_axis_info(parsed)
    coords = _build_coords_from_axis_info(data.shape, axis_info)
    metadata = build_elmitec_import_metadata(parsed, path)
    fields_of_view = elmitec_fields_of_view(parsed)
    if len(fields_of_view) > 1:
        sizes = ", ".join(f"{size:g}" for size in fields_of_view[:3])
        metadata[IMPORT_NOTE_KEY] = (
            f"{path.name}: images of different fields of view "
            f"({sizes}{', …' if len(fields_of_view) > 3 else ''} µm), x and y are in pixels"
        )
    elif fields_of_view and not covers_a_square(parsed):
        metadata[IMPORT_NOTE_KEY] = (
            f"{path.name}: images of {data.shape[-1]} × {data.shape[-2]} pixels, the file does not say "
            f"along which side its field of view ({fields_of_view[0]:g} µm) is, x and y are in pixels"
        )
    data_array = _build_xarray_from_numpy(
        data,
        name="intensity",
        metadata=metadata,
        coords=coords,
        include_signal_name=False,
    )
    return ImageStack.from_xarray(
        data_array,
        name=path.stem,
        source_path=str(path),
    )


def in_name_order(paths: Iterable[str | Path]) -> list[Path]:
    """Files in the order of their names, as a person sorts them (name_order)."""
    paths = [Path(path) for path in paths]
    order = _file_order(path.name for path in paths)
    return sorted(paths, key=lambda path: order[path.name])


def _file_order(names: Iterable[str]) -> dict[str, tuple]:
    """name_order of files: by what stands before the ending, or w.tif, the
    first of a series, came after w1.tif and w2.tif. What begins with a digit
    is no ending: the rest of a number, of the folder "T=-0.25", or a count,
    "s.10", which name_order reads."""
    parts = {name: (Path(name).stem, Path(name).suffix) for name in names}
    parts = {name: (name, "") if ending[1:2].isdigit() else (stem, ending) for name, (stem, ending) in parts.items()}
    order = name_order(stem for stem, _ending in parts.values())
    return {name: (order[stem], ending.casefold(), name) for name, (stem, ending) in parts.items()}


# Load matching gathers these (not Igor waves, which may be spectra).
MATCHABLE_IMAGE_SUFFIXES = file_formats.MATCHABLE_SUFFIXES
_WILDCARD_CHARACTERS = frozenset("*?[")


def filename_pattern_regex(pattern: str) -> re.Pattern[str]:
    """Case-insensitive regex for a filename pattern (Igor's ``ListMatch``):
    ``*`` is any text, ``?`` one character, ``[abc]`` one of those. A
    pattern without wildcards matches names that contain it."""
    text = composed(pattern).strip()
    if not text:
        raise ValueError("Enter a filename pattern, such as *-0042-*.")
    if not _WILDCARD_CHARACTERS.intersection(text):
        text = f"*{text}*"
    return re.compile(fnmatch.translate(text.casefold()))


def find_files_matching(
    folder: str | Path,
    pattern: str,
    *,
    include_subfolders: bool = False,
    suffixes=MATCHABLE_IMAGE_SUFFIXES,
) -> list[Path]:
    """Image files in ``folder`` whose names match ``pattern``, naturally
    sorted (see :func:`filename_pattern_regex`)."""
    root = Path(folder).expanduser()
    if not is_folder(root):
        raise ValueError(f"Not a folder: {root}")
    regex = filename_pattern_regex(pattern)
    candidates = root.rglob("*") if include_subfolders else root.iterdir()
    matches = [
        path
        for path in candidates
        if is_file(path)
        and not _hidden(path)
        and path.suffix.casefold() in suffixes
        and regex.fullmatch(composed(path.name).casefold())
        and not _text_dat(path)
        and not _athina_experiment(path)
    ]

    # Files in the folder itself first, then subfolder by subfolder.
    parts = {path: path.relative_to(root).parts for path in matches}
    folders = name_order(folder for own in parts.values() for folder in own[:-1])
    files = _file_order(own[-1] for own in parts.values())
    matches.sort(key=lambda path: (len(parts[path]), [folders[one] for one in parts[path][:-1]], files[parts[path][-1]]))
    return prefer_data_files(matches)


def prefer_data_files(paths) -> list[Path]:
    """Matched files without the pictures among them when there are data
    files too (a PNG or JPEG beside a DAT file is mostly a snapshot of it);
    pictures alone stay."""
    paths = list(paths)
    data = [
        path for path in paths
        if Path(path).suffix.casefold() not in PICTURE_FILE_EXTENSIONS
    ]
    return data if data else paths


def stack_name_from_pattern(pattern: str, fallback: str) -> str:
    """A dataset name from a filename pattern: its longest literal part,
    without the extension (``*-0042-*.dat`` gives ``w0042``)."""
    pieces = re.split(r"\*|\?|\[[^\]]*\]", str(pattern).strip())
    pieces = [piece for piece in pieces if piece and not piece.startswith(".")]
    core = max(pieces, key=len, default="")
    core = Path(core).stem if Path(core).suffix.casefold() in MATCHABLE_IMAGE_SUFFIXES else core
    core = re.sub(r"\W+", "_", plain_digits(core)).strip("_")
    if not core:
        core = re.sub(r"\W+", "_", plain_digits(fallback)).strip("_") or "matched"
    if core[0].isdigit():
        core = f"w{core}"
    return core


def _hidden(path: Path) -> bool:
    """A name starting with a dot: the "._" files a Mac leaves on USB drives
    and network shares (not images: nothing loaded, with a wrong error)."""
    return path.name.startswith(".")


def _text_dat(path: Path, unread: Callable[[Path], bool] | None = None) -> bool:
    """A ``.dat`` file of text spectra (no Elmitec image header): no layer.

    A file for which ``unread`` is true, by default one that a cloud drive
    keeps online only, is not read, which would download it: it counts as an
    image (the loader reads it once local)."""
    if path.suffix.casefold() != ".dat":
        return False
    if unread is None:
        from pyathina.cloud_files import is_online_only as unread

    if unread(path):
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(512)
    except OSError:
        return False  # the image reader says what is wrong
    if not head or head.startswith(b"UKSOFT2001") or b"\x00" in head:
        return False  # empty, an Elmitec image, or binary: not text
    # Lines of numbers: a spectrum (anything else the image reader judges).
    return b"\n" in head and any(chr(byte).isdigit() for byte in head)


def _athina_experiment(path: Path, unread: Callable[[Path], bool] | None = None) -> bool:
    """An athina experiment, named after the run whose files it stands beside:
    no layer. (Its largest dataset, the result, became the last layers of the
    raw data's stack.) ``unread``: as for :func:`_text_dat`."""
    if path.suffix.casefold() not in file_formats.ATHINA_EXPERIMENT.extensions:
        return False
    if unread is None:
        from pyathina.cloud_files import is_online_only as unread
    from pyathina.project_io import is_experiment_file

    return not unread(path) and is_experiment_file(path)


def _stxm_header(path: Path, unread: Callable[[Path], bool] | None = None) -> bool:
    """The ``.hdr`` header of an STXM scan; one for which ``unread`` is true
    is not read, and counts as one."""
    if path.suffix.casefold() != stxm_hdr.STXM_HEADER_SUFFIX:
        return False
    return (unread is not None and unread(path)) or stxm_hdr.is_stxm_header(path)


def list_dat_files_in_folder(
    path: str | Path, *, unread: Callable[[Path], bool] | None = None
) -> list[Path]:
    """Return naturally sorted DAT files (Elmitec images) from a folder; one
    for which ``unread`` is true is not read, and counts as an image."""
    folder = Path(path)
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    files = [
        child
        for child in folder.iterdir()
        if is_file(child)
        and not _hidden(child)
        and child.suffix.casefold() == ".dat"
        and not _text_dat(child, unread)
    ]
    if not files:
        raise ValueError(f"No .dat files were found in folder: {folder}")
    return in_name_order(files)


def list_folder_stack_files(
    path: str | Path, *, unread: Callable[[Path], bool] | None = None
) -> list[Path]:
    """The files a folder loads from: its DAT files, else the STXM
    headers (``.hdr``) in it, naturally sorted.

    A file for which ``unread`` is true is not read to see what it is, and
    counts in: one that a cloud drive keeps online only would be downloaded
    meanwhile. List the folder again when it is on this computer."""
    folder = Path(path)
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    try:
        return list_dat_files_in_folder(folder, unread=unread)
    except ValueError:
        pass
    headers = in_name_order(
        child
        for child in folder.iterdir()
        if is_file(child)
        and not _hidden(child)
        and _stxm_header(child, unread)
    )
    if not headers:
        raise ValueError(
            f"No .dat files or STXM scans (.hdr) were found in folder: {folder}"
        )
    return headers


def with_files_read_along(paths) -> list[Path]:
    """``paths`` and the files loading them also reads, found from the
    folder listing alone (no file is opened): an STXM header's ``.xim``
    images (``<name>_a.xim``, ``<name>_a000.xim``…) and a SoftiMAX scan's
    detector files (``<name>_eiger.hdf5``). For downloading cloud files
    before a load."""
    result: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if path not in seen:
            seen.add(path)
            result.append(path)

    for value in paths:
        path = Path(value)
        add(path)
        suffix = path.suffix.casefold()
        if suffix == stxm_hdr.STXM_HEADER_SUFFIX:
            pattern = f"{glob_escape(path.stem)}_*{stxm_hdr.STXM_IMAGE_SUFFIX}"
        elif suffix in HDF5_FILE_EXTENSIONS:
            # Only SoftiMAX's detector file: a wider pattern would download
            # unrelated files whose names merely start alike.
            pattern = f"{glob_escape(path.stem)}_eiger{path.suffix}"
        else:
            continue
        try:
            if pattern.isascii():
                companions = path.parent.glob(pattern)
            else:  # å may be stored as an a and a ring
                companions = (
                    child for child in path.parent.iterdir()
                    if fnmatch.fnmatch(composed(child.name), composed(pattern))
                )
            companions = in_name_order(companions)
        except OSError:
            continue
        for companion in companions:
            if is_file(companion):
                add(companion)
    return result


def glob_escape(text: str) -> str:
    """``text`` with the glob wildcards ``*?[`` taken literally."""
    return re.sub(r"([*?\[])", r"[\1]", str(text))


def load_stack_from_stxm_hdr(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load an STXM_Control scan (``.hdr`` header and ``.xim`` images).

    x and y are the header's PAxis and QAxis points (Sample X and Sample Y
    in µm for an image; the row of an image is its QAxis point); the
    layers are the images recorded, at the header's energies. A stack that
    was stopped has fewer layers than energies. The newest image of a scan
    that still runs is left out until it is whole; what is missing is said
    (IMPORT_NOTE_KEY). The counts are as recorded.
    """
    path = Path(path)
    scan = stxm_hdr.read_stxm_header(path)
    files = scan.image_files()
    expected = (scan.y_axis.values.size, scan.x_axis.values.size)
    ended = {number for number, file in files.items() if stxm_hdr.ends_with_a_line(file)}
    images: dict[int, np.ndarray] = {}
    lacking = []
    for number, file_path in files.items():
        try:
            image = stxm_hdr.read_xim(file_path)
            if image.shape != expected:
                raise ValueError(
                    f"{file_path.name} is {image.shape[0]} × {image.shape[1]}; "
                    f"{path.name} says {expected[0]} × {expected[1]}."
                )
            if ended and number not in ended:  # as the others are, it is not
                raise ValueError(f"{file_path.name} is cut off within its last number.")
        except ValueError:
            if number != max(files) or not images:
                raise
            # The newest image, of a scan or a copy that still runs.
            lacking.append(f"{file_path.name} is not whole yet")
            break
        images[number] = image
    if len(files) == 1 and not ended:
        lacking.append("its last line has no end, it may be cut off")
    numbers = list(images)
    missing = sorted(set(range(numbers[-1])) - set(numbers))
    if missing:
        more = f" and {len(missing) - 1} more are" if len(missing) > 1 else " is"
        name = f"{path.stem}_a{missing[0]:03d}{stxm_hdr.STXM_IMAGE_SUFFIX}"
        lacking.insert(0, f"{name}{more} not there")
    data = np.stack(list(images.values())).astype(dtype, copy=False)
    definition = scan.header["ScanDefinition"]
    stack_axis = definition.get("StackAxis") or {}
    energy_label = str(stack_axis.get("Name", "Energy") or "Energy")
    energy_units = str(stack_axis.get("Unit", "eV") or "eV")
    energies = scan.energies[numbers]
    axis_info = {
        "z": {"values": energies, "label": energy_label, "units": energy_units},
        "y": {
            "values": scan.y_axis.values,
            "label": scan.y_axis.name,
            "units": scan.y_axis.units,
        },
        "x": {
            "values": scan.x_axis.values,
            "label": scan.x_axis.name,
            "units": scan.x_axis.units,
        },
    }
    coords = _build_coords_from_axis_info(data.shape, axis_info)
    channel = scan.channels[0] if scan.channels else {}
    image_info = [
        info for info in scan.image_info if int(info.get("index", -1)) in images
    ]
    metadata = {
        "source_format": "stxm_control",
        "source_files": [str(path), *(str(files[number]) for number in numbers)],
        "stxm_scan_type": scan.scan_type,
        "stxm_channel": str(channel.get("Name", "")),
        "stxm_channel_units": str(channel.get("Unit", "")),
        "stxm_dwell_ms": definition.get("Dwell"),
        "stxm_images_recorded": len(images),
        "stxm_energies_planned": int(scan.energies.size),
        "stxm_energies_planned_eV": [float(value) for value in scan.energies],
        "stxm_image_info": image_info,
        "stxm_header": scan.header,
        "user_metadata": {},
    }
    notes = []
    if lacking:
        notes.append(
            f"{len(images)} of {scan.energies.size} images are loaded: "
            + ", ".join(lacking)
        )
    if others := scan.other_channels():
        first = f"{channel.get('Name') or 'channel'} (_a)"
        notes.append(f"only {first} is loaded, not {', '.join(others)}")
    if notes:
        metadata[IMPORT_NOTE_KEY] = f"{path.name}: {'; '.join(notes)}"
    data_array = _build_xarray_from_numpy(
        data,
        name="intensity",
        metadata=metadata,
        coords=coords,
        include_signal_name=False,
    )
    return ImageStack.from_xarray(
        data_array,
        name=path.stem,
        source_path=str(path),
    )


def load_ptycho_transmission_map(path: str | Path, dtype=np.float32) -> ImageStack:
    """A raw SoftiMAX ptychography scan as its transmission map (see
    :mod:`pyathina.softimax_ptycho`): total counts per frame at the measured
    positions, on a regular grid in µm."""
    path = Path(path)
    scan = softimax_ptycho.read_ptycho_transmission(path)
    x_grid, y_grid, image = softimax_ptycho.grid_points(scan.x, scan.y, scan.counts)
    energy = scan.energy_eV
    axis_info = {
        "z": (
            {"values": np.array([energy]), "label": "Energy", "units": "eV"}
            if energy is not None
            else {}
        ),
        "y": {"values": y_grid, "label": "Sample Y", "units": "µm"},
        "x": {"values": x_grid, "label": "Sample X", "units": "µm"},
    }
    data = image[np.newaxis].astype(dtype)
    coords = _build_coords_from_axis_info(data.shape, axis_info)
    metadata = {
        "source_format": "softimax_ptycho_transmission",
        "source_files": [str(path), str(path.parent / scan.eiger_file)],
        "ptycho_points": int(scan.counts.size),
        "ptycho_point_x_um": [float(value) for value in scan.x],
        "ptycho_point_y_um": [float(value) for value in scan.y],
        "ptycho_point_counts": [float(value) for value in scan.counts],
        "ptycho_count_time_s": scan.count_time_s,
        "ptycho_grid_step_um": float(x_grid[1] - x_grid[0]) if x_grid.size > 1 else None,
        "ptycho_map": (
            "total counts of each Eiger frame at its measured position, "
            "interpolated linearly onto the grid; NaN outside the scanned region"
        ),
        "user_metadata": {},
    }
    if scan.frames_unwritten:
        metadata[IMPORT_NOTE_KEY] = (
            f"{path.name}: {scan.counts.size - scan.frames_unwritten} of {scan.counts.size} "
            "frames are in the file (the others were never written)"
        )
    data_array = _build_xarray_from_numpy(
        data,
        name="transmission",
        metadata=metadata,
        coords=coords,
        include_signal_name=False,
    )
    return ImageStack.from_xarray(
        data_array,
        name=f"{path.stem} transmission",
        source_path=str(path),
    )


def _validate_stack_axes(stacks: list[ImageStack]) -> None:
    first = stacks[0]
    for stack in stacks[1:]:
        if stack.shape2d != first.shape2d:
            raise ValueError(
                "Selected files do not have the same image dimensions: "
                f"{first.name} is {first.shape2d}, while {stack.name} is "
                f"{stack.shape2d}."
            )
        for axis in ("x", "y"):
            first_values = getattr(first, f"{axis}_coords")
            values = getattr(stack, f"{axis}_coords")
            if (
                first_values.shape != values.shape
                or not np.allclose(first_values, values, rtol=1e-9, atol=1e-12)
                or not same_unit(first.axis_units(axis), stack.axis_units(axis))
            ):
                raise ValueError(
                    f"Selected files have incompatible {axis}-axis calibration: "
                    f"{first.name} and {stack.name}."
                )
        # Images that are not square have no scale that would tell them apart.
        fields = [recorded_field_of_view(one.data_array.attrs) for one in (first, stack)]
        if first.axis_units("x") == "px" and None not in fields and not np.isclose(*fields, rtol=1e-6, atol=0.0):
            raise ValueError(
                f"Selected files have different fields of view: {first.name} ({fields[0]:g} µm) "
                f"and {stack.name} ({fields[1]:g} µm)."
            )


def _combined_z_axis(
    stacks: list[ImageStack],
) -> tuple[np.ndarray, str, str]:
    candidates: list[tuple[np.ndarray, str, str]] = []
    for stack in stacks:
        attrs = stack.data_array.attrs
        image_metadata = attrs.get("elmitec_image_metadata")
        candidate = (
            infer_elmitec_z_axis(image_metadata)
            if isinstance(image_metadata, list)
            else None
        )
        if candidate is None:
            coord = stack.data_array.coords["z"]
            values = np.asarray(coord.values, dtype=np.float64)
            label = str(coord.attrs.get("long_name", "z"))
            units = str(coord.attrs.get("units", ""))
            is_default = (
                label in {"z", "layer"}
                and units in {"", "index"}
                and np.array_equal(values, np.arange(values.size, dtype=np.float64))
            )
            if is_default:
                return (
                    np.arange(sum(item.n_images for item in stacks), dtype=np.float64),
                    "layer",
                    "index",
                )
            candidate = values, label, units
        candidates.append(candidate)

    # One quantity in two units (eV in one file, keV in the next): that of the first.
    unit_of_all = candidates[0][2]
    counted = [in_units(values, unit, unit_of_all) for values, _, unit in candidates]
    if all(values is not None for values in counted):
        candidates = [(values, label, unit_of_all) for values, (_, label, _) in zip(counted, candidates)]
    labels = {label for _, label, _ in candidates}
    units = {unit for _, _, unit in candidates}
    values = np.concatenate([item[0] for item in candidates])
    # Whether all of them are what the microscope recorded with its images.
    fields = (stack.data_array.attrs.get(label) for stack, (_, label, _) in zip(stacks, candidates))
    readings = all(isinstance(entry, dict) and "source" in entry for entry in fields)
    one_axis = len(labels) == 1 and len(units) == 1 and np.unique(values).size > 1
    if one_axis and not (readings and nearly_one_value(values, candidates[0][2])):
        return values, candidates[0][1], candidates[0][2]
    # DAT files of one start voltage each, over the photon energy, say.
    nearly_one = None
    for name in ("Start Voltage", "Photon Energy"):
        entries = [stack.data_array.attrs.get(name) for stack in stacks]
        if not all(isinstance(entry, dict) and isinstance(entry.get("units"), str) for entry in entries):
            continue
        recorded = [
            _as_float_1d_array(np.atleast_1d(entry.get("value")), expected_size=stack.n_images)
            for stack, entry in zip(stacks, entries)
        ]
        if any(values is None or not np.isfinite(values).all() for values in recorded):
            continue
        values = np.concatenate(recorded)
        if len({entry["units"] for entry in entries}) == 1 and is_scanned(values):
            found = values, name, entries[0]["units"]
            if not (readings and nearly_one_value(values, found[2])):
                return found
            nearly_one = nearly_one or found
    return nearly_one or (
        np.arange(sum(item.n_images for item in stacks), dtype=np.float64),
        "layer",
        "index",
    )


def _file_holds_4d(path: Path, import_profile: dict[str, Any] | None = None) -> bool:
    """Whether a file loads as 4D data, from its header alone (no data are
    read). False when that can not be told; loading then decides."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".npy":
            with open(path, "rb") as handle:
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    shape = np.lib.format.read_array_header_1_0(handle)[0]
                elif version == (2, 0):
                    shape = np.lib.format.read_array_header_2_0(handle)[0]
                else:
                    return False
            return len(shape) == 4 and int(shape[0]) > 1
        if suffix in {".tif", ".tiff"}:
            with tifffile.TiffFile(path) as tiff:
                series = tiff.series[0]
                layout = _tiff_chunk_layout(
                    series.shape, str(getattr(series, "axes", "") or "")
                )
            return layout is not None and layout[0][0] > 1
        if suffix == ".ibw":
            with open(path, "rb") as handle:
                head = handle.read(148)
            if len(head) < 148:
                return False
            byte_order = ">" if head[0] == 0 else "<"
            if struct.unpack_from(f"{byte_order}h", head, 0)[0] not in (5, 7):
                return False
            # WaveHeader5.nDim: rows, columns, layers, chunks.
            n_dim = struct.unpack_from(f"{byte_order}4l", head, 132)
            return all(size > 0 for size in n_dim) and n_dim[3] > 1
        if suffix in HDF5_FILE_EXTENSIONS:
            dataset_path = _h5_import_profile_data_path(import_profile) or choose_h5_dataset(path)
            with h5py.File(path, "r") as h5:
                dataset = h5[dataset_path]
                if dataset.ndim != 4 or int(dataset.shape[0]) <= 1:
                    return False
                # A NeXus file can say that one of the four is the colors.
                has_axes = (import_profile or {}).get("axes")
                signal = None if has_axes else Contents(h5).signals.get(absolute_h5_path(dataset_path))
                return signal is None or len(signal.dimensions) == 4
    except Exception:
        return False
    return False


def load_stacks_from_files(
    paths: list[str | Path],
    *,
    dtype=np.float32,
    name: str | None = None,
    h5_import_profile: dict[str, Any] | None = None,
    keep_order: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Load compatible files and concatenate their layers, in the order of
    their names; with ``keep_order`` in the order they are given.
    ``progress(done, total)`` is told before each file; what it raises ends
    the loading."""
    if not paths:
        raise ValueError("No files were selected.")
    ordered_paths = [Path(path).absolute() for path in paths]
    if not keep_order:
        ordered_paths = in_name_order(ordered_paths)

    def refuse_4d(path: Path) -> None:
        raise ValueError(
            f"{path.name} holds 4D data, which cannot be joined with other "
            "files into one stack. Open it on its own."
        )

    if len(ordered_paths) > 1:
        # From the file headers, before any (possibly slow) loading.
        for path in ordered_paths:
            if _file_holds_4d(path, h5_import_profile):
                refuse_4d(path)
    stacks = []
    for path in ordered_paths:
        if progress is not None:
            progress(len(stacks), len(ordered_paths))
        try:
            stacks.append(
                load_stack_auto(path, dtype=dtype, import_profile=h5_import_profile)
            )
        except Exception as exc:
            if isinstance(exc, MemoryError):
                raise
            raise ValueError(reading_error(path, exc)) from exc
    if len(stacks) > 1:
        # (An odd end in every file: their program's habit. Only one that lacks
        # images is cut off then, and it is the one to name.)
        lacks = [stack.data_array.attrs.get("tiff_cut_off") for stack in stacks]
        for path, stack, lacking in zip(ordered_paths, stacks, lacks):
            if stack.is_4d:
                refuse_4d(path)
            attrs = stack.data_array.attrs
            if lacking == "images" or lacking and not all(lacks):
                # Every image after the missing ones would move up.
                raise ValueError(
                    f"{attrs[IMPORT_NOTE_KEY]}. It cannot be joined with other "
                    "files into one stack. Open it on its own."
                )
    if not any(stack.data.size for stack in stacks):
        raise ValueError(f"No image in {ordered_paths[0].name}.")
    if len(stacks) == 1:
        stack = stacks[0]
        if name is not None:
            stack.name = name
        return stack
    _validate_stack_axes(stacks)

    from pyathina.image_operations import joined_recorded_values, on_one_turn, one_turn_note, shared_value_attrs  # (it loads cv2)

    data = np.concatenate([stack.data for stack in on_one_turn(stacks)], axis=0)
    z_values, z_label, z_units = _combined_z_axis(stacks)
    if z_units == "index":
        # Numbered layers: as of a TIFF file, every image after the missing
        # ones would move up. (With their energies, each keeps its own.)
        for stack in stacks[:-1]:
            if "hdf5_images_left_out" in stack.data_array.attrs:
                raise ValueError(
                    f"{stack.data_array.attrs[IMPORT_NOTE_KEY]}. It cannot be joined "
                    "with the files after it into one stack. Open it on its own."
                )
    first = stacks[0]
    coords = {
        "z": xr.DataArray(
            z_values,
            dims=("z",),
            attrs={"long_name": z_label, "units": z_units},
        ),
        "y": first.data_array.coords["y"].copy(deep=True),
        "x": first.data_array.coords["x"].copy(deep=True),
    }
    metadata = {
        **shared_value_attrs(stacks)[0],
        "source_format": "multi_file_stack",
        "source_files": [str(path) for path in ordered_paths],
        "source_stack_names": [stack.name for stack in stacks],
        # The file of every layer.
        "LoadedData": list(enumerate(
            str(path) for path, stack in zip(ordered_paths, stacks) for _layer in range(stack.n_images)
        )),
        "source_metadata": [dict(stack.data_array.attrs) for stack in stacks],
        "user_metadata": {},
        **({IMPORT_NOTE_KEY: note.replace(", all angles", "the angles of all files are now")} if (note := one_turn_note(stacks)) else {}),
        # The start voltage, the exposure… of every layer, which go with it.
        **joined_recorded_values(stacks),
    }
    data_array = _build_xarray_from_numpy(
        data,
        name="intensity",
        metadata=metadata,
        coords=coords,
    )
    stack_name = name or f"{len(ordered_paths)} files"
    common_parent = ordered_paths[0].parent
    source_path = (
        str(common_parent)
        if all(path.parent == common_parent for path in ordered_paths)
        else None
    )
    return ImageStack.from_xarray(
        data_array,
        name=stack_name,
        source_path=source_path,
    )


def loaded_files(attrs) -> list[str]:
    """The files to load for data with these metadata, as far as they are
    known: each file of a stack made of several, one after the other; else the
    one file. That one can have others read along with it, which cannot be
    loaded: the .xim images of a .hdr header, a detector's file."""
    files = attrs.get("source_files")
    files = [str(path) for path in files] if isinstance(files, (list, tuple)) else []
    return files if attrs.get("source_format") == "multi_file_stack" else files[:1]


def load_dat_folder(
    path: str | Path, dtype=np.float32, *, files: list[Path] | None = None
) -> ImageStack:
    """Load every DAT file in a folder as one traceable stack; a folder of
    an STXM scan (its ``.hdr`` and ``.xim`` files) loads that scan.
    ``files``: only these of its files, listed before."""
    folder = Path(path).absolute()
    files = list_folder_stack_files(folder) if files is None else list(files)
    if files[0].suffix.casefold() == stxm_hdr.STXM_HEADER_SUFFIX:
        return load_stacks_from_files(files, dtype=dtype)
    stack = load_stacks_from_files(
        files,
        dtype=dtype,
        name=folder.name,
    )
    assert stack.data_array is not None
    attrs = dict(stack.data_array.attrs)
    # The file of every layer, which files of several images have more of.
    attrs.setdefault("LoadedData", [(index, str(files[0])) for index in range(stack.n_images)])
    attrs["source_files"] = [str(file_path) for file_path in files]
    stack.data_array.attrs = attrs
    stack.source_path = str(folder)
    return stack


def load_stack_auto(
    path: str | Path,
    dataset_path: str | None = None,
    dtype=np.float32,
    import_profile: dict[str, Any] | None = None,
) -> ImageStack:
    """Load a supported image file using its filename extension."""
    # The dataset keeps the whole path: a relative one names another file, or
    # none, once athina runs in another folder, and the exports, which write
    # over no file that data came from, did not know the raw file.
    path = Path(path).absolute()
    suffix = path.suffix.lower()
    if suffix not in _SUPPORTED_STACK_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".npy":
        return load_stack_from_npy(path, dtype=dtype)
    if suffix in {".tif", ".tiff"}:
        return load_stack_from_tiff(path, dtype=dtype)
    if suffix in PICTURE_FILE_EXTENSIONS:
        return load_stack_from_picture(path, dtype=dtype)
    if suffix == ".dat":
        return load_stack_from_dat(path, dtype=dtype)
    if suffix == stxm_hdr.STXM_HEADER_SUFFIX:
        return load_stack_from_stxm_hdr(path, dtype=dtype)
    if suffix == ".ibw":
        from pyathina.igor_io import load_ibw_stack

        return load_ibw_stack(path, dtype=dtype)
    return load_stack_from_h5(
        path,
        dataset_path=dataset_path,
        dtype=dtype,
        import_profile=import_profile,
    )


def save_image_tiff(path: str | Path, image: np.ndarray) -> None:
    """Write one image to TIFF."""
    tifffile.imwrite(str(path), np.asarray(image))


def save_stack_tiff(path: str | Path, stack: np.ndarray) -> None:
    """Write an image stack (or 4D data, frame by frame) to multi-page TIFF."""
    # Unless told, tifffile takes three or four layers for colour samples.
    tifffile.imwrite(str(path), np.asarray(stack), photometric="minisblack")
