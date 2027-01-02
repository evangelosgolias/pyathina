"""Stable Python scripting facade for live and file-backed experiments."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from datetime import datetime, timezone
import inspect
from pathlib import Path
from threading import RLock, get_ident
from typing import Any

import numpy as np
import xarray as xr

from pyathina import __version__
from pyathina.analysis import hide_copied_mark, history_in, moves_undone, pixels_moved, stored_analysis_metadata
from pyathina.complex_data import same_values
from pyathina.console_lines import AFTER_COMMAND, layers_stay
from pyathina.experiment import (
    BACKUP_SUFFIX,
    DRAWING_METADATA_KEY,
    Experiment,
    ExperimentItem,
    keep_drawing_keys,
    require_numbers,
)
from pyathina.file_checks import whole_path
from pyathina.formatting import composed
from pyathina.image_operations import (
    DRIFT_KEYS,
    IMAGE_OPERATIONS_METADATA_KEY,
    SAVED_DRIFT_METADATA_KEY,
    SCRIPT_OPERATION_METADATA_KEY,
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    append_operation_name,
    apply_image_filter,
    average_layers,
    bin_stack,
    crop_stack_to_roi,
    detect_image_edges,
    drift_of_other_size,
    forget_saved_drift,
    remove_stack_layers,
    resample_stack,
    reverse_stack,
    rotate_axes,
    select_stack_layers,
    true_or_false,
    whole_number,
)
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY
from pyathina.models import AXES_3D, AXES_4D, ImageStack, deep_copy, layer_places
from pyathina.operands import goes_on, operand_of_a_line
from pyathina.project_io import save_experiment_hdf5
from pyathina.source_files import is_source_file, source_data_paths


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# The parameters each operation of PyAthinaSession.apply takes: (required,
# optional). filter and edges take those of the function they call.
_OPERATION_PARAMETERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "average": ((), ()),
    "bin": ((), ("factors", "z", "y", "x")),
    "crop": ((), ("roi", "roi_pixel", "frame_index")),
    "remove_layers": (("indices",), ()),
    "resample": ((), ("shape", "target_shape", "method")),
    "reverse": ((), ()),
    "rotate_axes": (("permutation",), ()),
    "select_layers": (("indices",), ()),
}


def _operation_key(operation: str) -> str:
    return str(operation).strip().casefold().replace("-", "_")


def _operation_parameters(key: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """An operation's (required, optional) parameters; None if there is no
    such operation."""
    function = {"filter": apply_image_filter, "edges": detect_image_edges}.get(key)
    if function is None:
        return _OPERATION_PARAMETERS.get(key)
    parameters = [
        parameter
        for name, parameter in inspect.signature(function).parameters.items()
        if name not in ("stack", "gaussian_by_sigma")  # the latter for old steps only
    ]
    empty = inspect.Parameter.empty
    return (
        tuple(parameter.name for parameter in parameters if parameter.default is empty),
        tuple(parameter.name for parameter in parameters if parameter.default is not empty),
    )


# Two names of one parameter: with both, one counted for nothing.
_ONE_OR_THE_OTHER = {
    "bin": (("factors",), ("z", "y", "x")),
    "crop": (("roi",), ("roi_pixel",)),
    "resample": (("shape",), ("target_shape",)),
}


def layer_numbers(values: Iterable[Any]) -> list[int]:
    """The numbers of layers. True and False for each (``energy > 706``) were
    read as layers 1 and 0."""
    masked = true_or_false(values)
    if not masked and hasattr(values, "as_dataset") and getattr(getattr(values, "dtype", None), "kind", "") not in ("i", "u"):
        # A wave of the console: a mask kept as one is 0.0 and 1.0, which
        # were the layers 0 and 1. (Whole numbers are those of flatnonzero,
        # and one with other numbers, 0.0, 2.0 and 5.0, is no mask.)
        if np.isin(np.asarray(values), (0, 1)).all():
            raise TypeError(
                "Layers are given by their numbers, not by a wave: "
                "np.flatnonzero(mask) gives those where a mask is 1."
            )
    found = [] if masked else list(values)
    if masked or any(true_or_false(value) for value in found):
        raise ValueError(
            "Layers are given by their numbers, not by True and False: "
            "np.flatnonzero(mask) gives the numbers where a mask is True."
        )
    return [whole_number(value, "A layer's number") for value in found]


def _check_parameters(operation: str, parameters: Mapping[str, Any]) -> None:
    """Refuse a parameter the operation does not take (a misspelt one would
    leave the operation at its default without a word), and say which one it
    needs when one is missing."""
    key = _operation_key(operation)
    spec = _operation_parameters(key)
    if spec is None:
        return  # no such operation: _run_operation says so
    required, optional = spec
    unknown = sorted(set(parameters) - set(required) - set(optional))
    if unknown:
        given = ", ".join(unknown)
        if not (required or optional):
            raise ValueError(f"{key} takes no parameters ({given} given).")
        raise ValueError(
            f"{key} does not take {given} (its parameters: "
            f"{', '.join((*required, *optional))})."
        )
    missing = [name for name in required if name not in parameters]
    if missing:
        raise ValueError(f"{key} needs {', '.join(missing)}.")
    given = [
        [name for name in names if parameters.get(name) is not None] for names in _ONE_OR_THE_OTHER.get(key, ())
    ]
    if given and all(given):
        raise ValueError(f"{key} takes {', '.join(given[0])} or {', '.join(given[1])}, not both.")


class DatasetCollection(Mapping[str, xr.DataArray]):
    """Read-only mapping-like view over datasets in a session."""

    def __init__(self, session: "PyAthinaSession") -> None:
        self._session = session

    def __getitem__(self, key: str) -> xr.DataArray:
        return self._session.get(key)

    def __iter__(self) -> Iterator[str]:
        return (item.item_id for item in self._session.experiment.items())

    def __len__(self) -> int:
        return len(self._session.experiment)

    def __repr__(self) -> str:
        rows = [
            f"{item.item_id[:8]}  {self._session.experiment.item_path(item.item_id)}"
            for item in self._session.experiment.items()
        ]
        return "\n".join(rows) if rows else "<no datasets>"

    def names(self) -> list[str]:
        return [item.name for item in self._session.experiment.items()]

    def paths(self) -> list[str]:
        return [
            self._session.experiment.item_path(item.item_id)
            for item in self._session.experiment.items()
        ]


def masked_as_nan(values: np.ndarray) -> np.ndarray:
    """A masked array of numpy with NaN for what is masked. A dataset holds no
    mask: the values hidden behind it came back, some of them not even worked
    out (numpy leaves them alone in arithmetic). The result is no view of it."""
    if not isinstance(values, np.ma.MaskedArray):
        return values
    if not np.ma.is_masked(values):
        return np.array(values.data)
    return (values if values.dtype.kind in "fc" else values.astype(np.float64)).filled(np.nan)


def _given(data):
    """What a dataset is made of, as a script gave it: a wave of the console
    with its axes, and NaN where an array is masked."""
    as_dataset = getattr(data, "as_dataset", None)
    if as_dataset is not None and not isinstance(data, (ImageStack, xr.DataArray)):
        stored = as_dataset()
        return data if stored is None else stored
    return masked_as_nan(data)


def _are_numbers(coordinate: xr.DataArray) -> bool:
    try:
        np.asarray(coordinate.values, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return True


def _as_profile(data) -> xr.DataArray | None:
    """One-dimensional data as a profile, else ``None``."""
    if isinstance(data, xr.DataArray) and data.ndim == 1:
        return deep_copy(data)
    if isinstance(data, np.ndarray) and data.ndim == 1:
        return xr.DataArray(
            np.asarray(data).copy(),
            dims=("index",),
            coords={"index": np.arange(len(data))},
        )
    return None


def _keep_calibration(item: ExperimentItem, data):
    """A bare array of the dataset's shape keeps its axes and metadata.

    As in Igor, assigning values to an existing wave keeps its scaling; only
    data that bring their own coordinates (xarray) or change the shape
    replace them.
    """
    if not isinstance(data, np.ndarray):
        return data
    current = item.profile if item.profile is not None else item.full_stack.data_array
    values = np.asarray(data)
    if values.shape == current.shape:
        return current.copy(deep=True, data=values.copy())
    if (
        item.full_stack is not None
        and values.ndim == 2
        and current.shape[0] == 1
        and values.shape == current.shape[1:]
    ):
        return current.copy(deep=True, data=values[np.newaxis].copy())
    return data


def _shape_of(item: ExperimentItem) -> list[int]:
    return [int(size) for size in (item.full_stack.data if item.full_stack is not None else item.profile).shape]


def _steps(attrs: Mapping[str, Any]) -> list[tuple]:
    """What tells the steps of a dataset's history from those of another."""
    records = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    records = [records] if isinstance(records, dict) else records
    return [
        (record.get("operation"), record.get("created_utc")) if isinstance(record, dict) else ()
        for record in (records if isinstance(records, list) else [])
    ]


def image_axes_change(before: ImageStack | None, after: ImageStack | None):
    """What a new image means for things placed on the old one's pixels.

    None: the pixels are where they were. ``(old, new)``, each (x values, y
    values, and where there are as many layers their places): the same pixels
    with other coordinates (SetScale), so a place moves from ``old`` to
    ``new``. ``(old, None)``: other rows or columns, a place on the old image
    has none on the new one.

    An axis whose values are turned around with the data turned around too
    (Reverse) keeps its places: the data went with their coordinates.
    """
    if before is None or after is None or before.is_empty or after.is_empty:
        return None
    old = tuple(np.asarray(before.data_array.coords[axis].values) for axis in ("x", "y"))
    new = tuple(np.asarray(after.data_array.coords[axis].values) for axis in ("x", "y"))
    if any(a.shape != b.shape for a, b in zip(old, new)):
        return old, None
    if before.n_images == after.n_images:
        old, new = (*old, layer_places(before.z_coords)), (*new, layer_places(after.z_coords))
    same = [np.array_equal(a, b, equal_nan=True) for a, b in zip(old, new)]
    if all(same):
        return None
    turned = [
        not equal and a.size > 1 and np.array_equal(a[::-1], b, equal_nan=True)
        for equal, a, b in zip(same, old, new)
    ]
    if any(turned) and before.data.shape == after.data.shape:
        if not same_values(before.data, after.data):
            # Reversed, not rescaled: on those axes nothing moves.
            new = tuple(a if was_turned else b for was_turned, a, b in zip(turned, old, new))
            if all(np.array_equal(a, b, equal_nan=True) for a, b in zip(old, new)):
                return None
    return old, new


def _turned_since(before: ImageStack, after: ImageStack) -> bool:
    """Whether ``after`` is ``before`` turned or mirrored (RotateImage of the
    console, among other steps of a line), by its history."""
    own, history = (history_in(stack.data_array.attrs) for stack in (before, after))
    names = [[str(record.get("operation", "")) for record in records] for records in (own, history)]
    return names[1][: len(own)] == names[0] and any(
        name == "rotate_image_from_metadata"
        or name == "rotate_image"
        and (
            float(record.get("angle_degrees_counterclockwise", 0.0)) % 360.0 != 0.0
            or bool(record.get("vertical_flip")) or bool(record.get("horizontal_flip"))
        )
        for name, record in zip(names[1][len(own) :], history[len(own) :])
    )


def _coordinates_hold(before: ImageStack, after: ImageStack) -> bool:
    """Whether what lies at an x and y of ``before`` lies there in ``after``
    too, which has other rows or columns: cut out with its coordinates
    (w[:, 5:20, 5:20]), rows more or less at the end, binned or resampled;
    not when rows were taken out before others (DeletePoints), which moved up."""
    old = [np.asarray(before.data_array.coords[axis].values, dtype=np.float64) for axis in ("y", "x")]
    new = [np.asarray(after.data_array.coords[axis].values, dtype=np.float64) for axis in ("y", "x")]
    if all(np.isin(b, a).all() or np.isin(a, b).all() for a, b in zip(old, new)):
        # The same grid: its values tell. (With other layers, the first.)
        rows, columns = (np.intersect1d(a, b, return_indices=True)[1:] for a, b in zip(old, new))
        images = [stack.data.reshape(-1, *stack.data.shape[-2:]) for stack in (before, after)]
        if before.data.shape[:-2] != after.data.shape[:-2]:
            images = [layers[:1] for layers in images]

        def same(one: np.ndarray, other: np.ndarray) -> bool:
            # Values interpolated at their own points differ by rounding, and
            # are NaN beside one.
            known = ~(np.isnan(one) | np.isnan(other))
            one, other = one[known], other[known]
            return np.allclose(one, other, rtol=0.0, atol=1e-6 * float(np.abs(one).max(initial=0.0)))

        return all(
            same(one[rows[0][:, None], columns[0]], other[rows[1][:, None], columns[1]])
            for one, other in zip(*images)
        )

    def covers(a: np.ndarray, b: np.ndarray) -> bool:
        if min(a.size, b.size) < 2:
            return False
        step, wider = a[1] - a[0], b[1] - b[0]
        near = 0.01 * abs(step)
        if abs(b[0] - a[0]) < near and abs(b[-1] - a[-1]) < near:
            return True  # as many points between the same ends
        # Rows that filled no bin: at the end, or where y falls at the start.
        left = ((b[0] - wider / 2) - (a[0] - step / 2)) / wider, ((a[-1] + step / 2) - (b[-1] + wider / 2)) / wider
        return bool(-0.01 < min(left) and max(left) < 1 and min(left) < 0.01)

    return all(map(covers, old, new))


class PyAthinaSession:
    """Controlled scripting facade for a live or file-backed experiment.

    Reads return defensive xarray copies by default. Changes enter the
    experiment through explicit methods such as :meth:`add` and
    :meth:`apply`, allowing athina to record provenance.
    """

    def __init__(
        self,
        experiment: Experiment,
        *,
        project_path: str | Path | None = None,
        changed: Callable[[ExperimentItem | None], None] | None = None,
        interface: str = "python",
    ) -> None:
        self.experiment = experiment
        self.project_path = (
            whole_path(project_path)
            if project_path is not None
            else None
        )
        self.interface = str(interface)
        self.files_loaded: set[Path] = set()  # by the console's Load
        self.files_written: set[Path] = set()  # by its Export
        self.datasets = DatasetCollection(self)
        self._changed = changed
        # For the GUI: the x and y values an image had before replace() gave
        # it others (what its windows hold must move with the pixels).
        self.axes_before: dict[str, tuple] = {}  # see image_axes_change
        # Images that Undo put back: how many of Experiment.scales_followed
        # they had before the line; the later ones are to be taken back.
        self.scales_before: dict[str, int] = {}
        # And their history before it.
        self.steps_before: dict[str, list] = {}
        # For the GUI too: datasets (their ids) with a name it does not show yet.
        self.renamed: set[str] = set()
        # Images whose next replace() moves the pixels under the same axes
        # (rows or columns flipped): nothing can tell from the axes.
        self.pixels_moved: set[str] = set()
        # Set by the GUI: called in its thread before :meth:`save` writes, with
        # the file and whether the script named it; stores what is typed in
        # open windows, and an error of it stops the save.
        self.before_saving: Callable[[Path, bool], None] = lambda _destination, _named: None
        # Set by the GUI: told of each file :meth:`save` wrote.
        self.file_saved: Callable[[Path], None] | None = None
        # Set by the GUI: opens a viewer for a dataset (``Display`` command).
        self.display_requested: Callable[[ExperimentItem], None] | None = None
        # Set by the GUI: opens Edit data for a dataset (Igor's ``Edit``).
        self.edit_requested: Callable[[ExperimentItem], None] | None = None
        # Set by the GUI: what windows show of complex values (Igor's
        # ModifyImage imCmplxMode and ModifyGraph cmplxMode); returns how
        # many windows it changed.
        self.complex_view_requested: (
            Callable[[ExperimentItem | None, str, str], int] | None
        ) = None
        # Set by the GUI: what is written at an axis of the graph in front, or
        # at all of them (Igor's ModifyGraph noLabel); returns its axes, none
        # where no graph is in front.
        self.axis_labels_requested: Callable[[str | None, str], list[str]] | None = None
        # By thread, while a command of a console runs there: the datasets
        # add() has made since, which its Undo() takes back.
        self.made: dict[int, list[str]] = {}
        self._lock = RLock()
        # Backups removed with their dataset, to come back with it.
        self._removed_backups: dict[str, ExperimentItem] = {}
        # Set by the GUI: why a dataset cannot be removed now (its drift
        # correction is running), or None. The menus refuse that already.
        self.removal_refused: Callable[[ExperimentItem], str | None] | None = None
        # Set by the GUI: calls a function in its thread, between two of the
        # user's actions, and gives its result (a notebook runs in another).
        self.between_actions: Callable[[Callable[[], Any]], Any] = lambda function: function()
        # Set by the GUI: long work of a command, ``work(progress)``, in a window
        # with Cancel that says ``text``; its result.
        self.long_work: Callable[[str, Callable[[Callable[[int, int], None]], Any]], Any] = (
            lambda _text, work: work(lambda _done, _total: None)
        )
        # Set by the GUI: downloads those of the files that a cloud drive
        # keeps online only (an error when that does not work).
        self.files_needed: Callable[[Iterable[Path]], None] = lambda _paths: None
        # Set by the GUI: the HDF5 import profile in use (or None), and how
        # images that move are interpolated (0 to 5, a preference).
        self.import_profile: Callable[[], dict | None] = lambda: None
        self.interpolation_order: Callable[[], int] = lambda: 1

    def list(self) -> list[dict[str, Any]]:
        """Return compact descriptions of all datasets."""
        return [
            {
                "id": item.item_id,
                "name": item.name,
                "path": self.experiment.item_path(item.item_id),
                "kind": item.kind,
                "shape": tuple(
                    item.full_stack.data.shape
                    if item.full_stack is not None
                    else item.profile.shape
                ),
            }
            for item in self.experiment.items()
        ]

    def resolve(self, reference: str | ExperimentItem) -> ExperimentItem:
        """Resolve an item, identifier, name, or Data Browser path."""
        if isinstance(reference, ExperimentItem):
            current = self.experiment.get(reference.item_id)
            if current is None:
                raise KeyError("The dataset is not part of this experiment.")
            return current
        key = composed(reference)
        by_id = self.experiment.get(key)
        if by_id is not None:
            return by_id
        matches = [
            item
            for item in self.experiment.items()
            if item.name == key
            or self.experiment.item_path(item.item_id) == key
        ]
        if not matches:
            raise KeyError(f"No dataset matches '{key}'.")
        if len(matches) > 1:
            paths = ", ".join(
                self.experiment.item_path(item.item_id) for item in matches
            )
            raise KeyError(f"Dataset name '{key}' is ambiguous: {paths}")
        return matches[0]

    def get(
        self,
        reference: str | ExperimentItem,
        *,
        copy: bool = True,
    ) -> xr.DataArray:
        """Return a dataset as an xarray data array.

        A deep copy is returned unless ``copy`` is false. 4D data come with
        all chunks, dims ``(t, z, y, x)``.
        """
        item = self.resolve(reference)
        data_array = (
            item.full_stack.data_array if item.full_stack is not None else item.profile
        )
        assert data_array is not None
        return deep_copy(data_array) if copy else data_array

    def add(
        self,
        data: ImageStack | xr.DataArray | np.ndarray,
        *,
        name: str,
        kind: str = "scripted",
        sources: list[str | ExperimentItem] | None = None,
        operation: str = "session.add",
        parameters: dict[str, Any] | None = None,
        parent_id: str | None = None,
        source_path: str | Path | None = None,
    ) -> ExperimentItem:
        """Add an image or profile and record scripting provenance.
        ``source_path``: the file an image came from, as Import notes it."""
        with self._lock:
            source_items = [
                self.resolve(source) for source in (sources or [])
            ]
            data = _given(data)
            if (
                isinstance(data, xr.DataArray)
                and data.ndim == 1
            ) or (
                isinstance(data, np.ndarray)
                and data.ndim == 1
            ):
                profile = (
                    deep_copy(data)
                    if isinstance(data, xr.DataArray)
                    else xr.DataArray(
                        np.asarray(data),
                        dims=("index",),
                        coords={"index": np.arange(len(data))},
                    )
                )
                profile.attrs = self._provenance_attrs(
                    dict(profile.attrs),
                    source_items=source_items,
                    operation=operation,
                    parameters=parameters or {},
                )
                hide_copied_mark(profile.attrs)
                item = self.experiment.add_profile(
                    profile,
                    name=name,
                    kind=kind,
                    parent_id=parent_id,
                )
                self._note_made(item)
                self._notify_changed(item)
                return item
            stack = self._as_stack(data, name=name)
            if source_path and not stack.source_path:
                stack.source_path = str(source_path)
            self._record_provenance(
                stack,
                source_items=source_items,
                operation=operation,
                parameters=parameters or {},
            )
            hide_copied_mark(stack.data_array.attrs)
            item = self.experiment.add_stack(
                stack,
                name=name,
                kind=kind,
                parent_id=parent_id,
            )
        self._note_made(item)
        self._notify_changed(item)
        return item

    def apply(
        self,
        operation: str,
        source: str | ExperimentItem,
        *,
        name: str | None = None,
        parent_id: str | None = None,
        **parameters: Any,
    ) -> ExperimentItem:
        """Apply a registered operation and add the derived dataset.

        4D data are processed chunk by chunk (every chunk).
        """
        source_item = self.resolve(source)
        _check_parameters(operation, parameters)
        if source_item.full_stack is None:
            raise ValueError("Image operations require an image dataset.")
        result = source_item.full_stack.map_chunks(
            lambda chunk: self._run_operation(
                operation,
                chunk.copy(deep=True),
                source_name=source_item.name,
                parameters=parameters,
            )
        )
        # As a menu command's new image: text, shapes and marks belong to the
        # image they were drawn on (a mark on layer 3 stayed on layer 3 of
        # layers binned in pairs).
        keep_drawing_keys(result.data_array.attrs)
        output_name = name or f"{source_item.name} [{operation}]"
        return self.add(
            result,
            name=output_name,
            kind=f"scripted {operation}",
            sources=[source_item],
            operation=operation,
            parameters=parameters,
            parent_id=parent_id,
        )

    @staticmethod
    def check_changeable(item: ExperimentItem) -> None:
        """ValueError for a backup. As the menus: it is only restored or
        removed (after e_undo = 5, Restore gave 5)."""
        if item.kind == "backup":
            raise ValueError(
                f"'{item.name}' is a backup: restore it or remove it; "
                "it cannot be changed."
            )

    def replace(
        self,
        reference: str | ExperimentItem,
        data: ImageStack | xr.DataArray | np.ndarray,
        *,
        sources: list[str | ExperimentItem] | None = None,
        operation: str = "session.replace",
        parameters: dict[str, Any] | None = None,
        copy: bool = True,
    ) -> ExperimentItem:
        """Overwrite a dataset's values in place and record provenance.

        Images stay images and profiles stay profiles. The dataset takes a
        copy of ``data``; without ``copy``, ``data`` itself, which the caller
        then must not change any more.
        """
        with self._lock:
            item = self.resolve(reference)
            self.check_changeable(item)
            source_items = [self.resolve(source) for source in (sources or [])]
            given = _given(data)
            copied = given is not data
            data = _keep_calibration(item, given)
            copied = copied or data is not given
            if item.profile is not None:
                profile = _as_profile(data)
                if profile is None:
                    raise ValueError(
                        f"'{item.name}' is a profile; assign one-dimensional data."
                    )
                require_numbers(profile, item.name)
                profile.attrs = self._provenance_attrs(
                    dict(profile.attrs),
                    source_items=source_items,
                    operation=operation,
                    parameters=parameters or {},
                )
                hide_copied_mark(profile.attrs, stored_analysis_metadata(item))
                item.profile = profile
            else:
                if _as_profile(data) is not None:
                    raise ValueError(
                        f"'{item.name}' is an image; assign two- to "
                        "four-dimensional data."
                    )
                stack = self._as_stack(data, name=item.name)
                if copy and not copied and not isinstance(data, ImageStack):
                    stack = stack.owned_copy()
                self._record_provenance(
                    stack,
                    source_items=source_items,
                    operation=operation,
                    parameters=parameters or {},
                    replaced=item,
                )
                self._drift_follows(item, stack)
                self._pairs_follow(item, stack)
                self._drawing_follows(item, stack)
                if item.full_stack is not None:
                    # With the history of another image (w = other in Python),
                    # without a step that moved the pixels of this one: what
                    # was measured since has no place, window or not.
                    moves_undone(
                        self.experiment, item.item_id, item.full_stack.data_array.attrs, stack.data_array.attrs
                    )
                hide_copied_mark(stack.data_array.attrs, stored_analysis_metadata(item))
                # The whole dataset, whatever its chunks: not one chunk.
                self.experiment.update_stack(
                    item.item_id, stack, update_name=False, whole=True
                )
        self._notify_changed(item)
        return item

    @staticmethod
    def _pairs_follow(item: ExperimentItem, stack: ImageStack) -> None:
        """Which two images each XMC(L)D combination is of is known no more
        after a line that may have given layers the values of others under
        their old names: pairs[:] = pairs[::-1]. (Reverse(pairs) and
        pairs[::-1] take the names along.)"""
        before, attrs = item.full_stack, stack.data_array.attrs
        pairs = attrs.get(XMCD_COMBINATION_PAIRS_METADATA_KEY)
        if pairs is None or before is None or pairs != before.data_array.attrs.get(XMCD_COMBINATION_PAIRS_METADATA_KEY):
            return
        images = before.data, stack.data
        known = images[0].ndim == images[1].ndim == 3 and len(images[0]) == len(images[1])
        if not known or not (layers_stay(attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]) or same_values(*images)):
            del attrs[XMCD_COMBINATION_PAIRS_METADATA_KEY]

    def _drift_follows(self, item: ExperimentItem, stack: ImageStack) -> None:
        """Saved drift corrections are shifts in rows and columns. Where
        these were turned round or moved with their values (Reverse), the
        corrections go, as with Rotate image: Apply saved moved a partner
        stack the other way by them, twice the drift."""
        before, attrs = item.full_stack, stack.data_array.attrs
        if before is None or not any(key in attrs for key in DRIFT_KEYS):
            return
        saved = before.data_array.attrs.get(SAVED_DRIFT_METADATA_KEY)
        if saved is not None and attrs.get(SAVED_DRIFT_METADATA_KEY) == saved:
            # Its own images, with rows or columns more or less (InsertPoints);
            # not others under a name that was used before.
            drift_of_other_size(attrs, before.data.shape, stack.data.shape)
        moved = item.item_id in self.pixels_moved
        if not moved and before.data.shape == stack.data.shape:
            axes = [
                [np.asarray(one.data_array.coords[axis].values) for one in (before, stack)] for axis in ("x", "y")
            ]
            turned = any(old.size > 1 and np.array_equal(old[::-1], new) for old, new in axes)
            # (Rescaled only, the values stay in their rows.)
            moved = turned and not same_values(before.data, stack.data)
        if moved:
            forget_saved_drift(attrs)

    def _drawing_follows(self, item: ExperimentItem, stack: ImageStack) -> None:
        """``stack`` replaces the image of ``item``. With other x and y
        values on the same pixels (SetScale) its drawing and marks stay on
        their pixels, and the marks' values are worked out again; with other
        rows or columns, text, shapes and marks have no place any more (only
        scale bars and color wheels stay)."""
        change = image_axes_change(item.full_stack, stack)
        moved_by_command = item.item_id in self.pixels_moved
        if moved_by_command and item.full_stack is not None:
            self.pixels_moved.discard(item.item_id)
        elif item.full_stack is not None:
            # a = RotateImage(a, 90) of a square image: the axes do not tell
            # (nor when they are the same but for their rounding).
            moved_by_command = _turned_since(item.full_stack, stack)
        if moved_by_command and item.full_stack is not None:
            before = item.full_stack.data_array.coords
            change = (tuple(np.asarray(before[axis].values) for axis in ("x", "y")), None)
        if change is None:
            return
        old_xy, new_xy = change
        if new_xy is None:
            keep_drawing_keys(stack.data_array.attrs)
            if moved_by_command or not _coordinates_hold(item.full_stack, stack):
                pixels_moved(
                    self.experiment, item.item_id, item.full_stack.data_array.attrs, stack.data_array.attrs
                )
        else:
            # Lazily: the drawing module needs Qt, a script may not.
            from pyathina.drawing import rescaled_drawing
            from pyathina.measurement_marks import xy_units

            moved = rescaled_drawing(
                stack.data_array.attrs,
                old_xy,
                new_xy,
                xy_units(stack),
                xy_units(item.full_stack),
            )
            if moved is not None:
                stack.data_array.attrs = moved
        if self._changed is not None:
            # Two changes before the window hears of either (a notebook cell):
            # from the first one's axes to the last one's.
            earlier = self.axes_before.get(item.item_id)
            if earlier is not None:
                change = (earlier[0], None if earlier[1] is None else new_xy)
            self.axes_before[item.item_id] = change

    def remove(
        self, reference: str | ExperimentItem, *, keep_backup: bool = False
    ) -> ExperimentItem:
        """Remove a dataset from the experiment and return it; its ``_undo``
        backup goes with it, as from the Data Browser (left behind, it could
        not be restored, and blocked every operation on a new dataset of the
        name). :meth:`restore` brings both back."""
        with self._lock:
            if (
                isinstance(reference, ExperimentItem)
                and self.experiment.get(reference.item_id) is None
            ):
                return reference  # gone with its dataset (KillWaves/A)
            item = self.resolve(reference)
            refused = self.removal_refused(item) if self.removal_refused is not None else None
            if refused:
                raise ValueError(refused)
            backup = None if keep_backup else self.experiment.backup_for(item.item_id)
            if backup is not None:  # first, as restore() puts it back last
                self.experiment.remove(backup.item_id)
                self._removed_backups[item.item_id] = backup
            self.experiment.remove(item.item_id)
        if backup is not None:
            self._notify_changed(backup)  # its windows close too
        self._notify_changed(item)
        return item

    def restore(self, item: ExperimentItem) -> ExperimentItem:
        """Put back a dataset removed with :meth:`remove`, with its backup."""
        with self._lock:
            before = item.name
            if self.experiment.get(item.item_id) is None:
                self.experiment.insert_item(item)
            if item.name != before:  # with a number: another one took its name
                self.renamed.add(item.item_id)
            backup = self._removed_backups.pop(item.item_id, None)
            if backup is not None and self.experiment.get(backup.item_id) is None:
                # Restore finds a backup by its source's name, which is
                # another one when a new dataset took the name meanwhile.
                backup.name = f"{self.experiment.get(item.item_id).name}{BACKUP_SUFFIX}"
                if backup.original_stack is not None:
                    backup.original_stack.name = backup.name
                self.experiment.insert_item(backup)
        self._notify_changed(item)
        return item

    def rename(self, reference: str | ExperimentItem, name: str) -> ExperimentItem:
        with self._lock:
            item = self.resolve(reference)
            before = item.name
            item = self.experiment.rename_item(item.item_id, name)
            backup = self.experiment.backup_for(item.item_id)
        if item.name != before:
            self.renamed.update(one.item_id for one in (item, backup) if one is not None)
        if backup is not None:
            self._notify_changed(backup)  # renamed along
        self._notify_changed(item)
        return item

    def display(self, reference: str | ExperimentItem) -> ExperimentItem:
        """Ask the GUI to open a viewer for a dataset."""
        item = self.resolve(reference)
        if self.display_requested is None:
            raise RuntimeError("Display needs the athina window.")
        self.display_requested(item)
        return item

    def edit(self, reference: str | ExperimentItem) -> ExperimentItem:
        """Ask the GUI to open Edit data (a table of values) for a dataset."""
        item = self.resolve(reference)
        if self.edit_requested is None:
            raise RuntimeError("Edit needs the athina window.")
        self.edit_requested(item)
        return item

    def set_complex_view(
        self,
        reference: str | ExperimentItem | None,
        kind: str,
        view: str,
    ) -> int:
        """Ask the GUI to show complex values as ``view``: in the image
        windows of a dataset (``kind`` "image", complex_data.VIEWS) or its
        curve windows (``kind`` "curve", complex_data.CURVE_VIEWS; with no
        dataset the front curve window). Returns how many windows changed."""
        item = self.resolve(reference) if reference is not None else None
        if self.complex_view_requested is None:
            raise RuntimeError("Showing complex values needs the athina window.")
        return int(self.complex_view_requested(item, kind, view))

    def set_axis_labels(self, axis: str | None, labels: str) -> list[str]:
        """Ask the GUI to write ``labels`` (graph_axis.LABELS) at an axis of the
        graph or image in front, or at all of them. Returns the names of its
        axes; none where there is no graph in front."""
        if self.axis_labels_requested is None:
            raise RuntimeError("The axes of a graph need the athina window.")
        return self.axis_labels_requested(axis, labels)

    def _note_made(self, item: ExperimentItem) -> None:
        """For the step of the command at work, also from a thread that it has
        started (an error left what those had made, and Undo did not know it)."""
        made = self.made.get(get_ident())
        if made is None and len(self.made) == 1:
            made = next(iter(self.made.values()))
        if made is not None:
            made.append(item.item_id)

    def raw_files(self) -> set[Path]:
        """The files that nothing may be written over: those of the
        experiment's datasets, and all that Load has read since athina was
        started (of m = np.median(_dark, axis=0) nothing else knows _dark's)."""
        return source_data_paths(self.experiment) | self.files_loaded

    def note_loaded(self, paths) -> None:
        self.files_loaded |= {whole_path(path) for path in paths} - self.files_written

    def note_written(self, path) -> None:
        """athina wrote it: loaded again, it is no raw file."""
        self.files_written.add(whole_path(path))
        self.files_loaded.discard(whole_path(path))

    def save(self, path: str | Path | None = None) -> Path:
        """Save without overwriting any imported source data file."""
        destination = (
            whole_path(path)
            if path is not None
            else self.project_path
        )
        if destination is None:
            raise ValueError("Provide a path before saving this experiment.")
        # The file it was opened from or saved to is its own, as in the window.
        if destination != self.project_path and is_source_file(destination, self.raw_files()):
            raise ValueError(
                "The experiment cannot be saved over an imported source "
                "data file."
            )
        # As File > Save Experiment writes it, as it is now: a dataset moved into a new
        # folder meanwhile was written without its folder, and the file could
        # not be opened.
        def state() -> Experiment:
            self.before_saving(destination, path is not None)
            return self.experiment.snapshot(copy_arrays=False)

        snapshot = self.between_actions(state)
        saved = save_experiment_hdf5(snapshot, destination)
        self.project_path = whole_path(saved)
        if self.file_saved is not None:
            self.file_saved(saved)
        return saved

    @staticmethod
    def operations() -> tuple[str, ...]:
        return (
            "average",
            "bin",
            "crop",
            "edges",
            "filter",
            "remove_layers",
            "resample",
            "reverse",
            "rotate_axes",
            "select_layers",
        )

    def _notify_changed(self, item: ExperimentItem | None) -> None:
        if self._changed is not None:
            self._changed(item)

    @staticmethod
    def _as_stack(
        data: ImageStack | xr.DataArray | np.ndarray,
        *,
        name: str,
    ) -> ImageStack:
        if isinstance(data, ImageStack):
            result = data.copy(deep=True)
            result.name = name
            return result
        if isinstance(data, xr.DataArray):
            array = data
            # A part taken with an index (s[1], ts[:, 1]) keeps where it was
            # taken as a coordinate of no dimension: the layer's energy goes
            # back as its z (it was z = 0 "index"); the others would clash
            # with the axes taken by place (a series of a 4D wave lost all).
            if (
                array.ndim == 2 and "z" not in array.dims and "z" in array.coords
                and array.coords["z"].ndim == 0 and array.coords["z"].dtype.kind in "iuf"
            ):  # (a label, s.sel(z="cp"), is dropped as before)
                array = array.expand_dims("z")
            scalars = [name for name, coord in array.coords.items() if coord.ndim == 0 and name not in array.dims]
            if scalars:
                array = array.drop_vars(scalars)
            # (A monitor called "x" beside the energies is no axis, but has the
            # name of one. A stack keeps its axes only.)
            names = AXES_4D if array.ndim == 4 else AXES_3D
            array = array.drop_vars([name for name in names if name in array.coords and name not in array.dims])
            if array.ndim == 2 and "z" in array.dims:
                # s[:, 0]: a (z, x) image, taken by place as (y, x).
                array = array.rename(dict(zip(array.dims, ("y", "x"))))
            if array.ndim == 2:
                array = array.expand_dims(z=[0.0])
            if array.ndim not in (3, 4):
                raise ValueError(
                    "Added image data must have two to four dimensions."
                )
            axes = AXES_4D if array.ndim == 4 else AXES_3D
            # Labels ("cp", "cm") are no axis of an image: numbers from 0 are.
            array = array.drop_vars([axis for axis in array.dims if axis in array.coords and not _are_numbers(array.coords[axis])])
            if set(array.dims) == set(axes):
                array = array.transpose(*axes)
            elif tuple(array.dims) != axes:
                # Axes under other names (energy, y, x): taken by their place,
                # as the values are, with their coordinates.
                array = array.rename(dict(zip(array.dims, axes)))
            return ImageStack.from_xarray(array, name=name)
        array = np.asarray(data)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        return ImageStack(array, name=name)

    def _record_provenance(
        self,
        stack: ImageStack,
        *,
        source_items: list[ExperimentItem],
        operation: str,
        parameters: dict[str, Any],
        replaced: ExperimentItem | None = None,
    ) -> None:
        from pyathina.direction_maps import wheels_follow
        from pyathina.image_frame import frame_record, image_frame_record, reversed_axes
        from pyathina.image_operations import fitted_directions

        lay = fitted_directions(stack)  # before this step
        stack.data_array.attrs = self._provenance_attrs(
            dict(stack.data_array.attrs),
            source_items=source_items,
            operation=operation,
            parameters=parameters,
        )
        record = stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        # How the images read lay (pyathina.image_frame): not known for one
        # whose axes run the other way, as its values were read by number.
        for entry, item in zip(record["sources"], source_items):
            if item.full_stack is not None:
                opposite = item is not replaced and reversed_axes(item.full_stack, stack)
                entry.update(frame_record(None) if opposite else image_frame_record(item.full_stack))
        # The axes that run the other way round since while the values stayed
        # (SetScale): the windows show the images mirrored along them.
        turned = reversed_axes(replaced.full_stack, stack) if replaced is not None else []
        before = replaced.full_stack.data if turned else None
        stayed = turned and same_values(before, stack.data)
        record["reversed_axes"] = turned if stayed else []
        wheels_follow(lay, stack)
        # w = other in Python takes the other image's drawing along, and its
        # history; Restore from backup must not take that for what was drawn
        # on this one.
        if replaced is not None and replaced.full_stack is not None:
            attrs, own = stack.data_array.attrs, replaced.full_stack.data_array.attrs
            record["drawing_kept"] = _steps(attrs)[:-1] == _steps(own) and all(
                # (as text: a NaN is not equal to itself)
                str(attrs.get(key)) == str(own.get(key)) for key in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY)
            )

    def _provenance_attrs(
        self,
        attrs: dict[str, Any],
        *,
        source_items: list[ExperimentItem],
        operation: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        attrs = append_operation_name(attrs, str(operation))
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        paths = [self.experiment.item_path(item.item_id) for item in source_items]
        first = goes_on(source_items, history)
        sources = [
            {
                "item_id": item.item_id,
                "name": item.name,
                "data_browser_path": path,
                "kind": item.kind,
                **(
                    {"history_goes_on": True, "shape": _shape_of(item)} if item is first
                    else operand_of_a_line(item, history, data_browser_path=path)
                ),
            }
            for item, path in zip(source_items, paths)
        ]
        record = {
            "operation": str(operation),
            "function": str(operation),
            "parameters": deepcopy(parameters),
            "sources": sources,
            "created_utc": _utc_now_iso(),
            "interface": self.interface,
            "pyathina_version": __version__,
            **({AFTER_COMMAND: True} if history and isinstance(history[-1], dict) and history[-1].get("by_command") else {}),
        }
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = [*history, record]
        attrs[SCRIPT_OPERATION_METADATA_KEY] = record
        return attrs

    @staticmethod
    def _run_operation(
        operation: str,
        stack: ImageStack,
        *,
        source_name: str,
        parameters: dict[str, Any],
    ) -> ImageStack:
        key = _operation_key(operation)
        values = dict(parameters)
        if key == "average":
            return average_layers(stack)
        if key == "bin":
            factors = values.pop("factors", None)
            if factors is None:
                factors = (
                    values.pop("z", 1),
                    values.pop("y", 1),
                    values.pop("x", 1),
                )
            return bin_stack(
                stack,
                tuple(whole_number(value, "A factor of bin") for value in factors),
                source_name=source_name,
            )
        if key == "rotate_axes":
            return rotate_axes(stack, str(values["permutation"]))
        if key == "reverse":
            return reverse_stack(stack, source_name=source_name)
        if key == "select_layers":
            return select_stack_layers(
                stack,
                layer_numbers(values["indices"]),
                source_name=source_name,
            )
        if key == "remove_layers":
            return remove_stack_layers(
                stack,
                layer_numbers(values["indices"]),
                source_name=source_name,
            )
        if key == "crop":
            roi = values.get("roi_pixel", values.get("roi"))
            if roi is None:
                raise ValueError("crop requires roi=(x, y, width, height).")
            return crop_stack_to_roi(
                stack,
                tuple(whole_number(value, "Each number of roi") for value in roi),
                source_name=source_name,
                frame_index=values.get("frame_index"),
            )
        if key == "resample":
            shape = values.get("target_shape", values.get("shape"))
            if shape is None:
                raise ValueError("resample requires shape=(z, y, x).")
            return resample_stack(
                stack,
                tuple(whole_number(value, "Each number of shape") for value in shape),
                method=str(values.get("method", "linear")),
                source_name=source_name,
            )
        if key == "filter":
            return apply_image_filter(stack, **values)
        if key == "edges":
            return detect_image_edges(stack, **values)
        raise ValueError(
            f"Unknown operation '{operation}'. Available operations: "
            + ", ".join(PyAthinaSession.operations())
        )
