"""In-memory experiment hierarchy and dataset ownership model."""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import xarray as xr

from pyathina.console_lines import command_of, points_stay
from pyathina.formatting import composed, same_unit, storable
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY, xy_units
from pyathina.models import ImageStack, deep_copy

ROOT_FOLDER_ID = "root"
BACKUP_SUFFIX = "_undo"
BACKUP_METADATA_KEY = "pyathina_backup"
COPY_METADATA_KEY = "pyathina_copy"
STACKED_IMAGES_METADATA_KEY = "StackedImages"
STACKED_IMAGE_SOURCES_METADATA_KEY = "StackedImageSources"
GLOBAL_DRIFT_REFERENCE_METADATA_KEY = "GlobalDriftReference"
SAVED_ROI_VIEW_METADATA_KEY = "SavedROIView"
# Rectangle saved with the marquee/ROI menu "Save ROI" (Igor: Save Rect ROI).
SAVED_RECT_ROI_METADATA_KEY = "SavedRectROI"
SAVED_XPS_PROFILE_METADATA_KEY = "SavedXPSProfileParameters"
USER_NOTE_METADATA_KEY = "pyathina_user_note"
# The drawing over an image and its keys to the image (as in
# pyathina.drawing, which needs Qt): a new image made from another keeps
# only those, its scale bars and color wheels; not its text, shapes or
# measurement marks.
DRAWING_METADATA_KEY = "pyathina_drawing"
DRAWING_KEY_KINDS = ("scalebar", "colorwheel")


# Operations that change values only: every pixel and layer stays where it
# is, so what is drawn on the image is as right before as after them.
VALUES_ONLY_OPERATIONS = frozenset({
    "apply_image_filter", "centre_histogram", "detect_image_edges", "edit_data",
    "energy_calibration", "fft_filtering", "normalise_by_image", "normalise_by_line",
    "normalise_by_stack", "optical_density", "remove_background",
    "remove_background_by_flattening", "remove_phase_ramp",
    "robust_pca_background_extraction", "second_derivative", "set_value_units", "threshold_image",
})
_OPERATIONS_KEY = "pyathina_image_operations"  # as in pyathina.image_operations


def _recorded_operations(stack: ImageStack) -> list[dict]:
    records = stack.data_array.attrs.get(_OPERATIONS_KEY, [])
    records = [records] if isinstance(records, dict) else records
    return [
        record if isinstance(record, dict) else {}
        for record in (records if isinstance(records, list) else [])
    ]


def operation_names(stack: ImageStack) -> list[str]:
    """The names of the operations recorded on ``stack``, oldest first."""
    return [str(record.get("operation", "")) for record in _recorded_operations(stack)]


def pixels_stayed(present: ImageStack, restored: ImageStack, *, rescaled: bool = False) -> bool:
    """Whether what was done to ``present`` since its backup ``restored``
    left every pixel and layer where it is; with ``rescaled``, on other axes
    perhaps (Change Scaling, SetScale in the console)."""
    now, then = operation_names(present), operation_names(restored)
    return now[: len(then)] == then and _leave_the_pixels(
        _recorded_operations(present)[len(then) :], rescaled=rescaled
    )


def place_of_the_pixels(stack: ImageStack) -> tuple:
    """What a rectangle kept in pixels of ``stack`` goes by: the size of its
    images, their x and y values, and all that was done to it but changes of
    its values. The same later: the rectangle lies on the same pixels."""
    axes = tuple(stack.data_array.coords[axis].values.tobytes() for axis in ("y", "x"))
    return (*axes, *(repr(record) for record in _recorded_operations(stack) if not _leave_the_pixels([record], rescaled=False)))


def only_rescaled(stack: ImageStack) -> bool:
    """Whether every pixel of ``stack`` is where it was loaded or made: all
    that is recorded on it changed values, or its scale."""
    return _leave_the_pixels(_recorded_operations(stack), rescaled=True)


def rescaled_in_console(stack: ImageStack) -> bool:
    """Whether SetScale or CopyScales of the console is recorded on ``stack``."""
    return any(
        record.get("operation") == "console" and _rescales(record) for record in _recorded_operations(stack)
    )


def _rescales(record: dict) -> bool:
    return _leave_the_pixels([record], rescaled=True) and not _leave_the_pixels([record], rescaled=False)


def rescaled_since(present: ImageStack, restored: ImageStack) -> bool:
    """Whether ``present`` was given another scale since its backup
    ``restored``: Change Scaling, or SetScale or CopyScales in the console."""
    return any(map(_rescales, _recorded_operations(present)[len(operation_names(restored)) :]))


def moved_in_console(present: ImageStack, restored: ImageStack) -> bool:
    """Whether a line of the console since the backup ``restored`` may have
    put the values of ``present`` on other pixels (a NumPy transpose of a
    square image leaves the x and y values, and no step is marked for it), or
    ``present`` is another image altogether."""
    now, then = operation_names(present), operation_names(restored)
    return now[: len(then)] != then or not _leave_the_pixels(
        [record for record in _recorded_operations(present)[len(then) :] if record.get("operation") == "console"],
        rescaled=True,
    )


def joined_scales(scales: list[tuple]) -> list[tuple]:
    """The changes of an image's axes that its saved profiles followed, each
    (old, new) with (x values, y values, z values), in fewer steps: one
    that goes on where the one before ended is part of it, and there and back
    is none. (Rows taken out between two of them: those stay two.)"""
    joined: list[tuple] = []
    for old, new in scales:
        # (A file of athina 1.81.7 or older has no z values.)
        if joined and len(joined[-1][1]) == len(old) and all(map(np.array_equal, joined[-1][1], old)):
            old = joined.pop()[0]
        if not all(map(np.array_equal, old, new)):
            joined.append((old, new))
    # (Back on the axes of then, with other units perhaps.)
    return joined or [(new, new) for _old, new in scales[-1:]]


def _leave_the_pixels(records: list[dict], *, rescaled: bool) -> bool:
    return all(
        points_stay(command_of(record), rescaled=rescaled) if name == "console"
        else name in VALUES_ONLY_OPERATIONS or (rescaled and name == "set_dataset_scaling")
        for name, record in ((str(record.get("operation", "")), record) for record in records)
    )


def keep_what_is_drawn(present: ImageStack, restored: ImageStack) -> bool:
    """Restore from backup: give ``restored`` (the backup's image) the
    drawing and the marks ``present`` has now, when every pixel is where it
    was at the backup: the same rows, columns and layers, and since then only
    operations that change values, or the scale; then they go to the backup's
    axes on the same pixels. What was drawn after the backup is as right on
    the restored image. False (and nothing changed) otherwise: the backup's
    own drawing is the right one."""
    if present.data.shape != restored.data.shape or not pixels_stayed(present, restored, rescaled=True):
        return False
    since = _recorded_operations(present)[len(operation_names(restored)) :]
    if any(record["operation"] == "console" and not record.get("drawing_kept") for record in since):
        return False  # w = other in Python: what is drawn is the other image's
    drawn = present.data_array.attrs
    axes, units = zip(*(
        ([stack.data_array.coords[axis].values for axis in ("x", "y")], xy_units(stack)) for stack in (present, restored)
    ))
    followed = [np.array_equal(old, new, equal_nan=True) for old, new in zip(*axes)]
    if not all(followed) or units[0] != units[1]:
        # Lazily, as in pyathina.scripting: the drawing module needs Qt.
        from pyathina.drawing import coordinate_map, rescaled_drawing

        if any(not same and coordinate_map(old, new) is None for same, old, new in zip(followed, *axes)):
            return False  # no place can follow
        drawn = rescaled_drawing(drawn, *axes, units[1], units[0]) or drawn
    for key in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY):
        if key in drawn:
            restored.data_array.attrs[key] = deepcopy(drawn[key])
        else:
            restored.data_array.attrs.pop(key, None)
    return True


def keep_drawing_keys(attrs: dict) -> None:
    """Of the drawing in ``attrs`` keep only the scale bars and color
    wheels; text, shapes and measurement marks belong to the image they
    were drawn on (a mark on layer 37 of a stack has no place on a map made
    from it)."""
    attrs.pop(MEASUREMENT_METADATA_KEY, None)
    records = attrs.get(DRAWING_METADATA_KEY)
    if records is None:
        return
    kept = [
        dict(record)
        for record in (records if isinstance(records, (list, tuple)) else [])
        if isinstance(record, dict) and record.get("kind") in DRAWING_KEY_KINDS
    ]
    if kept:
        attrs[DRAWING_METADATA_KEY] = kept
    else:
        attrs.pop(DRAWING_METADATA_KEY, None)


def forget_scale_bars(attrs: dict) -> None:
    """Take the scale bars out of the drawing in ``attrs``: the image's x
    axis measures something else now, and their length is in its old unit (a
    bar of 5° was drawn as one of 5 1/Å, longer than the whole k map)."""
    attrs.pop("pyathina_scale_bar", None)  # as versions before 1.11 kept it
    records = attrs.get(DRAWING_METADATA_KEY)
    if isinstance(records, (list, tuple)):
        attrs[DRAWING_METADATA_KEY] = [
            record for record in records if not (isinstance(record, dict) and record.get("kind") == "scalebar")
        ]


def with_new_ids(value, new_ids: dict[str, str]):
    """Metadata of imported datasets with the ids these have in this
    experiment: every reference to one of them (the image a profile was
    measured on, a backup's source, the images that a stack unpacks to, the
    history) follows it."""
    if isinstance(value, str):
        # (Also as a part: "curve:<id>" is a word typed in a figure, "profile:<id>" a window.)
        return ":".join(new_ids.get(part, part) for part in value.split(":"))
    if isinstance(value, dict):
        return {with_new_ids(key, new_ids): with_new_ids(item, new_ids) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(with_new_ids(item, new_ids) for item in value)
    return value


def _same_array(first: ImageStack, second: ImageStack | None) -> bool:
    """Whether two stacks hold the same values in memory."""
    if second is None:
        return False
    one, other = (np.asarray(stack.data) for stack in (first, second))
    return (
        one.ctypes.data == other.ctypes.data
        and (one.shape, one.strides, one.dtype) == (other.shape, other.strides, other.dtype)
    )


def require_numbers(profile: xr.DataArray, name: str) -> None:
    """Refuse a curve over dates or with text in it: an experiment file has
    no place for them, and one such curve kept the whole experiment, and its
    recovery copy, from being saved."""
    for what, values in (("values", profile), *((f"axis '{dim}'", profile[dim]) for dim in profile.dims)):
        kind = values.dtype.kind
        if kind in "mM":
            raise ValueError(
                f"'{name}' has dates or times as its {what}, and a dataset holds numbers. "
                "Seconds, for times t: (t - t[0]) / np.timedelta64(1, 's')."
            )
        if kind not in "biufcS":
            raise ValueError(
                f"'{name}' has {'text' if kind in 'UT' else 'something else than numbers'} as its {what}, "
                "and a dataset holds numbers. If they are numbers: np.asarray(values, float)."
            )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Identity:
    """Which object something was, without relying on ``id()``.

    CPython reuses the ids of freed objects, so an id alone can match a
    different, later object. A weak reference (when the type allows one)
    stops matching once its object is gone; other objects (e.g. dicts) are
    held by a plain reference.
    """

    __slots__ = ("_is_none", "_weak", "_strong")

    def __init__(self, obj) -> None:
        self._is_none = obj is None
        self._weak = None
        self._strong = None
        if obj is not None:
            try:
                self._weak = weakref.ref(obj)
            except TypeError:
                self._strong = obj

    def _target(self):
        return self._weak() if self._weak is not None else self._strong

    def same_as(self, other: "_Identity") -> bool:
        if self._is_none or other._is_none:
            return self._is_none and other._is_none
        mine = self._target()
        return mine is not None and mine is other._target()


class ChangeSignature:
    """Identity of a dataset's data and metadata objects; two signatures
    are equal only while they name the very same, still existing objects."""

    __slots__ = ("_parts",)

    def __init__(self, objects) -> None:
        self._parts = tuple(_Identity(obj) for obj in objects)

    def __eq__(self, other) -> bool:
        if not isinstance(other, ChangeSignature):
            return NotImplemented
        return len(self._parts) == len(other._parts) and all(
            mine.same_as(theirs) for mine, theirs in zip(self._parts, other._parts)
        )

    __hash__ = None


@dataclass
class ExperimentFolder:
    """A folder node in the Data Browser hierarchy."""
    folder_id: str
    name: str
    parent_id: str | None = ROOT_FOLDER_ID
    # The user's folder note (plain text; "" = none).
    note: str = ""

    def __post_init__(self) -> None:
        self.name = composed(storable(self.name))  # of an older experiment


@dataclass
class ExperimentItem:
    """A stored image dataset or one-dimensional profile.

    The immutable ``item_id`` is used by provenance records. The user-facing
    name may change and is unique only inside its parent folder.

    A 4D dataset keeps all chunks in :attr:`full_stack`; :attr:`stack` is the
    current chunk (``chunk_index``) as a 3D stack, which is what the 3D tools
    and image windows use. Assigning a 3D stack to :attr:`stack` replaces
    that chunk; assigning a 4D stack (or to :attr:`full_stack`) replaces the
    whole dataset.
    """
    item_id: str
    name: str
    stack: ImageStack | None
    original_stack: ImageStack | None
    parent_id: str = ROOT_FOLDER_ID
    kind: str = "loaded"
    profile: xr.DataArray | None = None
    added_utc: str = field(default_factory=_utc_now_iso)
    # Last change of the data or its metadata ("" = never since added).
    modified_utc: str = ""
    # 4D datasets: the chunk the tools and windows work on, and whether
    # processing applies to every chunk instead.
    chunk_index: int = 0
    all_chunks: bool = False

    def __post_init__(self) -> None:
        self.name = composed(storable(self.name))  # of an older experiment

    @property
    def last_modified_utc(self) -> str:
        return self.modified_utc or self.added_utc

    @property
    def is_4d(self) -> bool:
        full = self.full_stack
        return full is not None and full.is_4d

    @property
    def current_chunk(self) -> int:
        """``chunk_index`` within the dataset's chunks (0 for 3D data)."""
        full = self.full_stack
        if full is None or not full.is_4d:
            return 0
        return min(max(int(self.chunk_index), 0), full.n_chunks - 1)

    def stack_beside(self, shown: ImageStack) -> ImageStack:
        """What of this dataset goes with ``shown``, the data of another one
        or a chunk of it: of 4D data with as many chunks the one of the same
        number, else the chunk this dataset shows."""
        chunk = shown.chunk_info
        if self.is_4d and chunk is not None and chunk.count == self.full_stack.n_chunks:
            return self.full_stack.chunk(chunk.index)
        return self.stack

    def change_signature(self) -> ChangeSignature:
        """Identity of the current data and metadata objects.

        Processing replaces these objects (new stack, new attrs dict), so a
        different signature means the dataset changed. For 4D data this is
        the whole dataset: moving to another chunk changes nothing.
        """
        stack = self.full_stack
        data_array = stack.data_array if stack is not None else None
        profile = self.profile
        return ChangeSignature(
            (
                stack,
                data_array,
                data_array.attrs if data_array is not None else None,
                profile,
                profile.attrs if profile is not None else None,
            )
        )

    @property
    def metadata(self) -> dict:
        if self.profile is not None:
            return self.profile.attrs
        if self.full_stack is not None:
            return self.full_stack.data_array.attrs
        return {}

    @property
    def is_image(self) -> bool:
        return self.stack is not None

    @property
    def is_line_profile(self) -> bool:
        return self.profile is not None and self.profile.ndim == 1


def _item_stack(item: ExperimentItem) -> ImageStack | None:
    full = item.__dict__.get("_full_stack")
    if full is None or not full.is_4d:
        return full
    index = item.current_chunk
    cached = item.__dict__.get("_chunk_view")
    if (
        cached is not None
        and cached[0] is full
        and cached[1] is full.data_array
        and cached[2] == index
    ):
        view = cached[3]
    else:
        view = full.chunk(index)
        item.__dict__["_chunk_view"] = (full, full.data_array, index, view)
    view.name = full.name
    return view


def _set_item_stack(item: ExperimentItem, stack: ImageStack | None) -> None:
    full = item.__dict__.get("_full_stack")
    if (
        stack is not None
        and full is not None
        and full.is_4d
        and not stack.is_4d
    ):
        cached = item.__dict__.get("_chunk_view")
        if cached is not None and cached[0] is full and stack is cached[3]:
            return  # the current chunk itself: nothing changed
        stack = full.with_chunk(item.current_chunk, stack)
    item.__dict__["_full_stack"] = stack
    item.__dict__.pop("_chunk_view", None)


def _item_full_stack(item: ExperimentItem) -> ImageStack | None:
    return item.__dict__.get("_full_stack")


def _set_item_full_stack(item: ExperimentItem, stack: ImageStack | None) -> None:
    item.__dict__["_full_stack"] = stack
    item.__dict__.pop("_chunk_view", None)


# Properties added after the dataclass is built: its __init__ assigns
# ``self.stack``, which then goes through the setter.
ExperimentItem.stack = property(
    _item_stack,
    _set_item_stack,
    doc=(
        "The image stack as 3D tools see it: for a 4D dataset the current "
        "chunk (a view); assigning a 3D stack replaces that chunk."
    ),
)
ExperimentItem.full_stack = property(
    _item_full_stack,
    _set_item_full_stack,
    doc="The stored stack: 3D, or 4D with all chunks.",
)


@dataclass
class ExperimentNotebook:
    """User-authored narrative notes stored with an experiment: Markdown, and
    the PNG or JPEG files its text names, as ``![Picture 1](picture-1.png)``."""
    notebook_id: str
    title: str
    text: str = ""
    created_utc: str = field(default_factory=_utc_now_iso)
    modified_utc: str = field(default_factory=_utc_now_iso)
    pictures: dict[str, bytes] = field(default_factory=dict)
    markdown: bool = True  # False: plain text, whose signs stay as they are typed

    def __post_init__(self) -> None:
        self.title = composed(self.title)  # of an older experiment


def named_pictures(pictures: Mapping[str, bytes], text: str) -> dict[str, bytes]:
    """The pictures of a notebook whose names are in its ``text``. The others
    stay for Undo while the experiment is open, and are not saved."""
    return {name: data for name, data in pictures.items() if name in text}


# Where the figures are kept: in the metadata, beside the saved graphs, and not
# in a part of the file of their own as the notebooks are. An older athina,
# which knows no figures, keeps them there when it saves the experiment.
FIGURES_METADATA_KEY = "pyathina_figures"
# There also the pictures of the notebooks, in the file: an older athina keeps
# them, where it would leave out a new part of its "Notebooks". In the program
# they are with their notebooks.
NOTEBOOK_PICTURES_METADATA_KEY = "pyathina_notebook_pictures"
# And which of them are Markdown: those of athina until 1.64 are plain text.
NOTEBOOKS_IN_MARKDOWN_METADATA_KEY = "pyathina_notebooks_in_markdown"


@dataclass
class ExperimentFigure:
    """A figure of the experiment (Graph > New Figure): its name, and what is on
    its page (:meth:`pyathina.figure_page.Page.record`). As it was when it was
    asked for: change one with :meth:`Experiment.update_figure`."""
    figure_id: str
    title: str
    record: dict = field(default_factory=dict)
    created_utc: str = field(default_factory=_utc_now_iso)
    modified_utc: str = field(default_factory=_utc_now_iso)


def arrays_in_memory(item: ExperimentItem) -> dict[int, int]:
    """The arrays a dataset keeps: its data, and its original when that is a
    separate copy. Where each is in memory (two datasets may share one: a
    backup is its dataset's original), with its size. Only looks at where
    they are: data read on demand stay in their file."""
    if item.profile is not None:
        kept = [item.profile.values]
    else:
        kept = [stack.data for stack in (item.full_stack, item.original_stack) if stack is not None]
    arrays: dict[int, int] = {}
    for values in map(np.asarray, kept):
        owner = values  # a part of an array (a chunk) keeps all of it
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        place = int(owner.ctypes.data)
        arrays[place] = max(arrays.get(place, 0), int(values.nbytes))
    return arrays


def arrays_nbytes(arrays: Iterable[dict[int, int]]) -> int:
    """Memory of the arrays of several datasets (:func:`arrays_in_memory` of
    each), each counted once."""
    sizes: dict[int, int] = {}
    for one in arrays:
        for place, size in one.items():
            sizes[place] = max(sizes.get(place, 0), size)
    return sum(sizes.values())


def dataset_nbytes(item: ExperimentItem) -> int:
    """Memory used by a dataset: its data, plus its original when that is a
    separate copy."""
    return arrays_nbytes([arrays_in_memory(item)])


def data_nbytes(item: ExperimentItem) -> int:
    """Size of the dataset's own values (the wave), without copies."""
    if item.profile is not None:
        return int(item.profile.values.nbytes)
    stack = item.full_stack
    if stack is None:
        return 0
    return int(np.asarray(stack.data).nbytes)


def format_size(nbytes: int) -> str:
    """Readable size: ``13 MB``, ``300 MB``, ``1.2 GB`` (decimal units)."""
    value = float(nbytes)
    if value >= 1e9:
        return f"{value / 1e9:.1f} GB"
    if value >= 10e6:
        return f"{value / 1e6:.0f} MB"
    if value >= 1e6:
        return f"{value / 1e6:.1f} MB"
    if value >= 1e3:
        return f"{value / 1e3:.0f} kB"
    return f"{int(value)} B"


# The experiment's dictionaries are iterated over copies (list(...)): the
# Jupyter kernel's thread adds and removes datasets while the GUI thread
# saves or autosaves ("OrderedDict mutated during iteration").
class Experiment:
    """Own folders, datasets, notebooks, figures and experiment-wide metadata.

    This class has no Qt dependency and is shared by the GUI, CLI, and
    scripting interfaces.
    """

    def __init__(self) -> None:
        self.metadata: dict = {}
        self._folders: OrderedDict[str, ExperimentFolder] = OrderedDict()
        self._folders[ROOT_FOLDER_ID] = ExperimentFolder(
            folder_id=ROOT_FOLDER_ID,
            name="root",
            parent_id=None,
        )
        self._items: OrderedDict[str, ExperimentItem] = OrderedDict()
        self._notebooks: OrderedDict[str, ExperimentNotebook] = OrderedDict()
        self.current_folder_id = ROOT_FOLDER_ID
        # Last seen data/metadata identities, for update_modified_times().
        self._signatures: dict[str, ChangeSignature] = {}
        # Datasets touch() found replaced, for update_modified_times().
        self._replaced: set[str] = set()
        # What came before each removed dataset or folder in its list (None:
        # nothing), for putting it back where it was (Undo in the console).
        self._came_after: dict[str, str | None] = {}
        # By image: the changes of its x and y values that the areas and lines
        # of its saved profiles followed, oldest first (see joined_scales).
        # Going back, they follow the same ones the other way.
        self.scales_followed: dict[str, list[tuple]] = {}

    def __len__(self) -> int:
        return len(self._items)

    def snapshot(self, *, copy_arrays: bool = True) -> "Experiment":
        """An independent copy for saving on another thread.

        By default arrays are copied, so later edits in the open experiment
        cannot change the data being written (autosave). With
        ``copy_arrays=False`` they are shared, which is enough while user
        input is on hold (Save): processing replaces arrays rather than
        changing them. A dataset whose original shares its values with the
        current stack shares one copy of them.
        """

        def copied_stack(stack: ImageStack) -> ImageStack:
            # Read-only values (read on demand from a file) cannot change:
            # owned_copy shares them.
            result = stack.owned_copy() if copy_arrays else stack.copy(deep=False)
            if not copy_arrays:
                result.data_array.attrs = deepcopy(result.data_array.attrs)
            return result

        def copied_profile(profile: xr.DataArray) -> xr.DataArray:
            result = profile.copy(deep=copy_arrays)
            if not copy_arrays:
                result.attrs = deepcopy(result.attrs)
            return result

        copy = Experiment()
        copy.metadata = deepcopy(self.metadata)
        copy.current_folder_id = self.current_folder_id
        copy._folders = OrderedDict(
            (key, replace(folder)) for key, folder in list(self._folders.items())
        )
        copy._notebooks = OrderedDict(
            (key, deepcopy(notebook)) for key, notebook in list(self._notebooks.items())
        )
        for key, item in list(self._items.items()):
            full = item.full_stack
            stack = copied_stack(full) if full is not None else None
            original = item.original_stack
            if original is not None and original is full:
                original = stack
            elif copy_arrays and original is not None and _same_array(original, full):
                # One copy of the values; the scale, units and metadata are
                # its own: those of the dataset may have been changed since.
                original = original.owned_copy(values=stack.data)
            elif original is not None:
                original = copied_stack(original)
            copy._items[key] = ExperimentItem(
                item_id=item.item_id,
                name=item.name,
                stack=stack,
                original_stack=original,
                parent_id=item.parent_id,
                kind=item.kind,
                profile=copied_profile(item.profile) if item.profile is not None else None,
                added_utc=item.added_utc,
                modified_utc=item.modified_utc,
                chunk_index=item.chunk_index,
                all_chunks=item.all_chunks,
            )
        return copy

    @property
    def root_folder_id(self) -> str:
        return ROOT_FOLDER_ID

    def root_folder(self) -> ExperimentFolder:
        return self._folders[ROOT_FOLDER_ID]

    def items(self, parent_id: str | None = None) -> list[ExperimentItem]:
        """Return all items, or direct children of one folder."""
        if parent_id is None:
            return list(self._items.values())
        parent = str(parent_id)
        return [
            item for item in list(self._items.values()) if item.parent_id == parent
        ]

    def folders(self, parent_id: str | None = None) -> list[ExperimentFolder]:
        """Return all folders, or direct children of one folder."""
        if parent_id is None:
            return list(self._folders.values())
        parent = str(parent_id)
        return [
            folder
            for folder in list(self._folders.values())
            if folder.parent_id == parent
        ]

    def touch(self, item_id: str) -> None:
        """Record that a dataset's data or metadata changed now."""
        item = self.get(item_id)
        if item is not None:
            item.modified_utc = _utc_now_iso()
            signature = item.change_signature()
            previous = self._signatures.get(item.item_id)
            if previous is not None and previous != signature:
                self._replaced.add(item.item_id)
            self._signatures[item.item_id] = signature

    def update_modified_times(self) -> list[str]:
        """Stamp datasets whose data or metadata objects were replaced since
        the last call (e.g. by any processing step). Returns their ids, and
        those of datasets replaced and stamped by touch() meanwhile: every
        dataset that changed (a drawing or a note, changed in place, is not
        a replacement)."""
        changed = []
        for item in list(self._items.values()):
            signature = item.change_signature()
            previous = self._signatures.get(item.item_id)
            if previous is not None and previous != signature:
                item.modified_utc = _utc_now_iso()
                changed.append(item.item_id)
            elif item.item_id in self._replaced:
                changed.append(item.item_id)
            self._signatures[item.item_id] = signature
        self._replaced.clear()
        return changed

    def item_nbytes(self, item_id: str) -> int:
        """Memory used by a dataset (see :func:`dataset_nbytes`)."""
        item = self.get(item_id)
        return dataset_nbytes(item) if item is not None else 0

    def nbytes_freed(self, items: Iterable[ExperimentItem]) -> int:
        """Memory that removing these datasets frees: what they share with
        each other counts once, what one that stays shares, not at all."""
        going = {item.item_id for item in items}
        kept = {item.item_id: arrays_in_memory(item) for item in self.items()}
        return arrays_nbytes(kept.values()) - arrays_nbytes(
            arrays for item_id, arrays in kept.items() if item_id not in going
        )

    def get(self, item_id: str) -> ExperimentItem | None:
        """Return a dataset by stable identifier."""
        return self._items.get(str(item_id))

    def get_folder(self, folder_id: str) -> ExperimentFolder | None:
        return self._folders.get(str(folder_id))

    def notebooks(self) -> list[ExperimentNotebook]:
        return list(self._notebooks.values())

    def get_notebook(self, notebook_id: str) -> ExperimentNotebook | None:
        return self._notebooks.get(str(notebook_id))

    def add_notebook(
        self,
        title: str = "Untitled Notebook",
        text: str = "",
        pictures: Mapping[str, bytes] | None = None,
        *,
        markdown: bool = True,
    ) -> ExperimentNotebook:
        """Create a notebook with a unique title."""
        notebook = ExperimentNotebook(
            notebook_id=uuid4().hex,
            title=self._unique_notebook_title(title),
            text=str(text),
            pictures=dict(pictures or {}),
            markdown=bool(markdown),
        )
        self._notebooks[notebook.notebook_id] = notebook
        return notebook

    def update_notebook(
        self,
        notebook_id: str,
        *,
        title: str,
        text: str,
        markdown: bool | None = None,
    ) -> ExperimentNotebook:
        notebook = self._notebooks[str(notebook_id)]
        notebook.title = self._unique_notebook_title(
            title,
            exclude_id=notebook.notebook_id,
        )
        notebook.text = str(text)
        notebook.markdown = notebook.markdown if markdown is None else bool(markdown)
        notebook.modified_utc = _utc_now_iso()
        return notebook

    def remove_notebook(
        self,
        notebook_id: str,
    ) -> ExperimentNotebook | None:
        return self._notebooks.pop(str(notebook_id), None)

    # ........................................................... figures
    def _figure_entries(self) -> list[dict]:
        """The figures as the metadata hold them."""
        entries = self.metadata.get(FIGURES_METADATA_KEY)
        return [
            entry for entry in (entries if isinstance(entries, (list, tuple)) else ())
            if isinstance(entry, dict) and entry.get("id") and isinstance(entry.get("page"), dict)
        ]

    def figures(self) -> list[ExperimentFigure]:
        """The figures in the order they were made."""
        return [
            ExperimentFigure(
                str(entry["id"]), str(entry.get("title") or "Figure"), entry["page"],
                str(entry.get("created_utc") or ""), str(entry.get("modified_utc") or ""),
            )
            for entry in self._figure_entries()
        ]

    def get_figure(self, figure_id: str) -> ExperimentFigure | None:
        return next((figure for figure in self.figures() if figure.figure_id == str(figure_id)), None)

    def add_figure(
        self, title: str = "", record: dict | None = None, *, created_utc: str = "", modified_utc: str = ""
    ) -> ExperimentFigure:
        """Keep a figure under a name of its own: "Figure 1", "Figure 2" …
        without a ``title``. The times: of one from another experiment."""
        entry = {
            "id": uuid4().hex,
            "title": self.unique_figure_title(title),
            "created_utc": created_utc or _utc_now_iso(),
            "modified_utc": modified_utc or _utc_now_iso(),
            "page": deepcopy(record or {}),
        }
        entries = self.metadata.get(FIGURES_METADATA_KEY)
        if not isinstance(entries, list):
            entries = self.metadata[FIGURES_METADATA_KEY] = list(entries) if isinstance(entries, tuple) else []
        entries.append(entry)
        return self.get_figure(entry["id"])

    def update_figure(
        self,
        figure_id: str,
        *,
        title: str | None = None,
        record: dict | None = None,
    ) -> ExperimentFigure:
        """Give a figure another name or page (None: as it is)."""
        entry = next((entry for entry in self._figure_entries() if entry["id"] == str(figure_id)), None)
        if entry is None:
            raise KeyError(figure_id)
        if title is not None:
            entry["title"] = self.unique_figure_title(title, exclude_id=str(figure_id))
        if record is not None:
            entry["page"] = deepcopy(record)
        entry["modified_utc"] = _utc_now_iso()
        return self.get_figure(figure_id)

    def remove_figure(self, figure_id: str) -> ExperimentFigure | None:
        figure = self.get_figure(figure_id)
        if figure is not None:
            entries = self.metadata[FIGURES_METADATA_KEY]
            self.metadata[FIGURES_METADATA_KEY] = [
                entry for entry in entries if not (isinstance(entry, dict) and entry.get("id") == figure.figure_id)
            ]
            if not self.metadata[FIGURES_METADATA_KEY]:
                del self.metadata[FIGURES_METADATA_KEY]
        return figure

    def unique_figure_title(self, proposed: str, *, exclude_id: str | None = None) -> str:
        """``proposed`` as the name of a figure, with a number where another
        one has it (case ignored)."""
        used = {
            figure.title.casefold() for figure in self.figures() if figure.figure_id != exclude_id
        }
        base = " ".join(composed(storable(proposed)).split())
        if base and base.casefold() not in used:
            return base
        number = 2 if base else 1
        base = base or "Figure"
        while f"{base} {number}".casefold() in used:
            number += 1
        return f"{base} {number}"

    def folder_path(self, folder_id: str) -> str:
        return "/".join(self.folder_names(folder_id))

    def folder_names(self, folder_id: str) -> list[str]:
        """The names of the folders down to this one, root first. (In a path
        a "/" of a name can not be told from one between two names.)"""
        folder = self.get_folder(folder_id)
        if folder is None:
            return []
        parts = [folder.name]
        parent_id = folder.parent_id
        while parent_id is not None:
            parent = self.get_folder(parent_id)
            if parent is None:
                break
            parts.append(parent.name)
            parent_id = parent.parent_id
        return parts[::-1]

    def item_path(self, item_id: str) -> str:
        """Return the current Data Browser path of a dataset."""
        item = self.get(item_id)
        if item is None:
            return ""
        folder_path = self.folder_path(item.parent_id)
        if not folder_path:
            return item.name
        return f"{folder_path}/{item.name}"

    def list_names(self, items, names=None) -> list[str]:
        """What a list of datasets shows for each of ``items``: its name (or
        that of ``names``, where the list says more), with the folder where
        two datasets have one name: "cp [scan1]". Scans kept in a folder each
        often hold stacks of the same names, and such a list could not tell
        them apart. An item may be None (no dataset)."""
        items = list(items)
        names = [str(item.name) for item in items] if names is None else [str(name) for name in names]
        holders: dict[str, set[str]] = {}
        for item, name in zip(items, names):
            if item is not None:
                holders.setdefault(name, set()).add(item.item_id)
        root = f"{self.root_folder().name}/"
        return [
            f"{name} [{self.folder_path(item.parent_id).removeprefix(root)}]"
            if item is not None and len(holders[name]) > 1
            else name
            for item, name in zip(items, names)
        ]

    def create_folder(
        self,
        name: str,
        *,
        parent_id: str | None = None,
        folder_id: str | None = None,
    ) -> ExperimentFolder:
        """Create a uniquely named folder below a parent folder."""
        parent = self._folder_or_current(parent_id)
        folder_name = self._required_name(name, "Folder")
        if any(
            folder.parent_id == parent.folder_id
            and folder.name.casefold() == folder_name.casefold()
            for folder in list(self._folders.values())
        ):
            raise ValueError(
                f"A data folder named '{folder_name}' already exists here."
            )
        folder = ExperimentFolder(
            folder_id=folder_id or uuid4().hex,
            name=folder_name,
            parent_id=parent.folder_id,
        )
        self._folders[folder.folder_id] = folder
        return folder

    def rename_folder(
        self,
        folder_id: str,
        name: str,
    ) -> ExperimentFolder:
        folder = self._folders[str(folder_id)]
        if folder.folder_id == ROOT_FOLDER_ID:
            raise ValueError("The root experiment folder cannot be renamed.")
        folder_name = self._required_name(name, "Folder")
        if any(
            sibling.parent_id == folder.parent_id
            and sibling.folder_id != folder.folder_id
            and sibling.name.casefold() == folder_name.casefold()
            for sibling in list(self._folders.values())
        ):
            raise ValueError(
                f"A data folder named '{folder_name}' already exists here."
            )
        folder.name = folder_name
        return folder

    def set_folder_note(self, folder_id: str, text: str) -> ExperimentFolder:
        """Set a folder's note; blank text removes it. Root has one too."""
        folder = self._folders[str(folder_id)]
        note = str(text).replace("\r\n", "\n").replace("\r", "\n")
        folder.note = note if note.strip() else ""
        return folder

    def set_current_folder(self, folder_id: str) -> ExperimentFolder:
        folder = self._folders[str(folder_id)]
        self.current_folder_id = folder.folder_id
        return folder

    def move_folder(
        self,
        folder_id: str,
        parent_id: str,
    ) -> ExperimentFolder:
        folder = self._folders[str(folder_id)]
        target = self._folders[str(parent_id)]
        if folder.folder_id == ROOT_FOLDER_ID:
            raise ValueError("The root experiment folder cannot be moved.")
        if target.folder_id == folder.folder_id:
            raise ValueError("A folder cannot be moved into itself.")
        if target.folder_id in self._descendant_folder_ids(folder.folder_id):
            raise ValueError(
                "A folder cannot be moved into one of its descendants."
            )
        if folder.parent_id == target.folder_id:
            return folder
        if any(
            sibling.parent_id == target.folder_id
            and sibling.folder_id != folder.folder_id
            and sibling.name.casefold() == folder.name.casefold()
            for sibling in list(self._folders.values())
        ):
            raise ValueError(
                f"A data folder named '{folder.name}' already exists here."
            )
        folder.parent_id = target.folder_id
        return folder

    def move_item(
        self,
        item_id: str,
        folder_id: str,
        *,
        name: str | None = None,
    ) -> ExperimentItem:
        """Move a dataset to a folder, under its name or ``name``, with a
        number when that is taken there."""
        item = self._items[str(item_id)]
        if item.kind == "backup":
            raise ValueError("Backup datasets cannot be moved.")
        if self.backup_for(item.item_id) is not None:
            raise ValueError(
                "Remove the dataset backup before moving its source."
            )
        target = self._folders[str(folder_id)]
        if item.parent_id == target.folder_id:
            return item
        item.name = self._unique_name(
            name or item.name,
            parent_id=target.folder_id,
        )
        item.parent_id = target.folder_id
        for stack in (item.full_stack, item.original_stack):  # as rename_item
            if stack is not None:
                stack.name = item.name
        return item

    def add_stack(
        self,
        stack: ImageStack,
        *,
        name: str | None = None,
        kind: str = "loaded",
        parent_id: str | None = None,
        derived: bool = False,
        item_id: str | None = None,
    ) -> ExperimentItem:
        """Add an image or stack. ``derived``: a new image made from
        another one; of the drawing it came with it keeps only the scale
        bars and color wheels (see keep_drawing_keys), and the mark of a
        saved profile it was made from starts hidden."""
        parent = self._folder_or_current(parent_id)
        item_name = self._unique_name(
            name or stack.name,
            parent_id=parent.folder_id,
        )
        owned_stack = stack.owned_copy()
        owned_stack.name = item_name
        if derived:
            from pyathina.analysis import hide_copied_mark

            keep_drawing_keys(owned_stack.data_array.attrs)
            hide_copied_mark(owned_stack.data_array.attrs)
        item = ExperimentItem(
            item_id=item_id or uuid4().hex,
            name=item_name,
            stack=owned_stack,
            original_stack=owned_stack.owned_copy(),
            parent_id=parent.folder_id,
            kind=str(kind),
        )
        self._items[item.item_id] = item
        return item

    def add_profile(
        self,
        profile: xr.DataArray,
        *,
        name: str,
        kind: str,
        parent_id: str | None = None,
        item_id: str | None = None,
    ) -> ExperimentItem:
        if not isinstance(profile, xr.DataArray) or profile.ndim != 1:
            raise ValueError("Line profiles must be one-dimensional xarray data.")
        require_numbers(profile, name)
        parent = self._folder_or_current(parent_id)
        item_name = self._unique_name(
            name,
            parent_id=parent.folder_id,
        )
        item = ExperimentItem(
            item_id=item_id or uuid4().hex,
            name=item_name,
            stack=None,
            original_stack=None,
            parent_id=parent.folder_id,
            kind=str(kind),
            profile=deep_copy(profile),
        )
        self._items[item.item_id] = item
        return item

    def stack_items(
        self,
        item_ids: list[str],
        *,
        name: str = "ath_stack",
        kind: str = "stack",
        parent_id: str | None = None,
    ) -> ExperimentItem:
        ordered_ids = list(dict.fromkeys(str(item_id) for item_id in item_ids))
        if len(ordered_ids) < 2:
            raise ValueError("Select at least two image datasets to make a stack.")

        selected: list[ExperimentItem] = []
        for item_id in ordered_ids:
            item = self.get(item_id)
            if item is None:
                raise ValueError("A selected dataset no longer exists.")
            if not item.is_image:
                raise ValueError(
                    f"'{item.name}' is a profile. Only images and image "
                    "stacks can be combined."
                )
            selected.append(item)

        first = selected[0]
        assert first.stack is not None
        expected_shape = first.stack.shape2d
        for item in selected[1:]:
            assert item.stack is not None
            if item.stack.shape2d != expected_shape:
                raise ValueError(
                    "All selected datasets must have the same lateral "
                    f"dimensions. '{first.name}' is {expected_shape[0]} x "
                    f"{expected_shape[1]}, while '{item.name}' is "
                    f"{item.stack.shape2d[0]} x {item.stack.shape2d[1]}."
                )
            for axis in ("x", "y"):
                # As Insert into stack: the layers take the first image's axes.
                if not same_unit(item.stack.axis_units(axis), first.stack.axis_units(axis)):
                    raise ValueError(
                        f"All selected datasets must have the same {axis}-axis units: "
                        f"'{first.name}' is in '{first.stack.axis_units(axis)}', "
                        f"'{item.name}' in '{item.stack.axis_units(axis)}'."
                    )

        from pyathina.image_frame import image_frame_record
        from pyathina.image_operations import (
            DRIFT_KEYS, DRIFT_NOT_KNOWN, _names_fov_rotation, joined_recorded_values, on_one_turn, shared_value_attrs,
        )

        data = np.concatenate(
            [stack.along(first.stack).data for stack in on_one_turn([item.stack for item in selected])],
            axis=0,
        )
        z_coords, z_attrs = self._combined_stack_z_axis(selected)
        coords = {
            "z": xr.DataArray(z_coords, dims=("z",), attrs=z_attrs),
            "y": first.stack.data_array.coords["y"].copy(deep=True),
            "x": first.stack.data_array.coords["x"].copy(deep=True),
        }
        stacked_images: list[str] = []
        stacked_sources: list[dict] = []
        for item in selected:
            assert item.stack is not None
            labels, sources = self.layer_provenance(item.item_id)
            stacked_images.extend(labels)
            # With the images' FoVRot, which the stack's metadata lacks, for
            # Fit XMLD map.
            frame = image_frame_record(item.stack)
            stacked_sources.extend({**source, **frame} for source in sources)

        # Of every layer its own (exposure, photon energy), as Append. But not the
        # FoVRot, which says that the images lie as the camera took them: of images
        # turned since it did, once the sources above are gone (Binning of layers).
        recorded = joined_recorded_values([item.stack for item in selected])
        for values in (recorded, recorded.get("h5_mapped_metadata", {}), recorded.get("user_metadata", {})):
            for key in [key for key in values if _names_fov_rotation(key)]:
                del values[key]
        # Of stacks that drift corrections moved, as Append: the next one is not all.
        if any(
            item.stack.n_images > 1 and not {*DRIFT_KEYS, DRIFT_NOT_KNOWN}.isdisjoint(item.stack.data_array.attrs)
            for item in selected
        ):
            recorded[DRIFT_NOT_KNOWN] = True

        data_array = xr.DataArray(
            data,
            dims=("z", "y", "x"),
            coords=coords,
            attrs={
                **recorded,
                **shared_value_attrs([item.stack for item in selected])[0],
                STACKED_IMAGES_METADATA_KEY: stacked_images,
                STACKED_IMAGE_SOURCES_METADATA_KEY: stacked_sources,
                "ListOfOperations": ["stack_items"],
            },
            name="intensity",
        )
        stack = ImageStack.from_xarray(data_array, name=name)
        from pyathina.source_files import remember_raw_files

        remember_raw_files(stack, selected)
        return self.add_stack(
            stack,
            name=name,
            kind=kind,
            parent_id=parent_id,
        )

    def layer_provenance(
        self,
        item_id: str,
        *,
        as_recorded: bool = False,
    ) -> tuple[list[str], list[dict]]:
        """The names of a dataset's layers, and where each is written back to
        by Unpack to source: the dataset it was stacked from. The layers of a
        dataset that others were inserted into are its own, all of them, at
        the places they have now; ``as_recorded``: as its metadata has them."""
        item = self._items[str(item_id)]
        if not item.is_image:
            raise ValueError("Only image datasets have layer provenance.")
        assert item.stack is not None
        from pyathina.image_operations import layer_orders, layers_known

        attrs = item.stack.data_array.attrs
        known = layers_known(attrs)
        labels = self._flatten_stacked_images(
            attrs.get(STACKED_IMAGES_METADATA_KEY)
        )
        if not known or len(labels) != item.stack.n_images:
            labels = (
                [item.name]
                if item.stack.n_images == 1
                else [
                    f"{item.name}[{index}]"
                    for index in range(item.stack.n_images)
                ]
            )
        path = self.item_path(item.item_id)
        orders = layer_orders(attrs, range(item.stack.n_images))
        sources = [
            {
                "source_item_id": item.item_id,
                "source_name": item.name,
                "data_browser_path": path,
                "source_layer": index,
                "source_order": orders[index],
                **({"source_chunk": item.current_chunk} if item.is_4d else {}),
            }
            for index in range(item.stack.n_images)
        ]
        existing_sources = attrs.get(
            STACKED_IMAGE_SOURCES_METADATA_KEY
        )
        if (
            known
            and isinstance(existing_sources, (list, tuple))
            and len(existing_sources) == item.stack.n_images
            and all(isinstance(entry, dict) for entry in existing_sources)
        ):
            existing = deepcopy(list(existing_sources))
            if as_recorded or all(entry.get("source_item_id") != item.item_id for entry in existing):
                return labels, existing
            # Its numbers are those from before the insertion; and a layer
            # put in from 4D data has that dataset's chunk.
            for entry in existing:
                entry.pop("source_chunk", None)
            sources = [{**entry, **own} for entry, own in zip(existing, sources)]
        return labels, sources

    def rename_item(
        self,
        item_id: str,
        name: str,
    ) -> ExperimentItem:
        item = self._items[str(item_id)]
        if item.kind == "backup":
            raise ValueError("Backup datasets cannot be renamed.")
        item_name = self._required_name(name, "Dataset")
        # Restore finds a backup by its source's name: it is renamed along.
        backup = self.backup_for(item.item_id)
        renamed = [(item, item_name)]
        if backup is not None:
            renamed.append((backup, f"{item_name}{BACKUP_SUFFIX}"))
        for owner, new_name in renamed:
            if any(
                sibling.parent_id == item.parent_id
                and sibling.item_id != owner.item_id
                and sibling.name.casefold() == new_name.casefold()
                for sibling in list(self._items.values())
            ):
                its_backup = " (the name its backup would get)" if owner is backup else ""
                raise ValueError(
                    f"A dataset named '{new_name}'{its_backup} already exists here."
                )
        for owner, new_name in renamed:
            owner.name = new_name
            for stack in (owner.full_stack, owner.original_stack):
                if stack is not None:
                    stack.name = new_name
        return item

    def update_stack(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        update_name: bool = True,
        whole: bool = False,
    ) -> ExperimentItem:
        """Store new data for an image dataset.

        For a 4D dataset a 3D ``stack`` replaces the current chunk (what 3D
        tools return); ``whole=True`` replaces the whole dataset with
        ``stack``, whatever its dimensions (the console and scripts).
        """
        item = self._items[str(item_id)]
        if not item.is_image:
            raise ValueError("Only image datasets can be replaced with a stack.")
        user_note = item.metadata.get(USER_NOTE_METADATA_KEY)
        if (
            user_note is not None
            and USER_NOTE_METADATA_KEY not in stack.data_array.attrs
        ):
            stack.data_array.attrs[USER_NOTE_METADATA_KEY] = deepcopy(
                user_note
            )
        before = item.full_stack
        if whole:
            item.full_stack = stack
        else:
            item.stack = stack
        if before is not None and before is not item.full_stack:
            from pyathina.layer_places import keep_scale_change

            keep_scale_change(before, item.full_stack)
        self.touch(item.item_id)
        if update_name:
            item.name = self._unique_name(
                stack.name,
                parent_id=item.parent_id,
                exclude_id=item.item_id,
            )
        stack.name = item.name
        if item.full_stack is not None:
            item.full_stack.name = item.name
        return item

    def replace_original(self, item_id: str, stack: ImageStack) -> None:
        self._items[str(item_id)].original_stack = stack.owned_copy()

    def backup_for(self, item_id: str) -> ExperimentItem | None:
        source = self.get(item_id)
        if source is None or not source.is_image or source.kind == "backup":
            return None
        expected_name = f"{source.name}{BACKUP_SUFFIX}"
        for candidate in self.items(source.parent_id):
            if (
                candidate.is_image
                and candidate.kind == "backup"
                and candidate.name == expected_name
                and self._backup_source_id(candidate) == source.item_id
            ):
                return candidate
        return None

    def source_for_backup(
        self,
        backup_id: str,
    ) -> ExperimentItem | None:
        backup = self.get(backup_id)
        if backup is None or not backup.is_image or backup.kind != "backup":
            return None
        source = self.get(self._backup_source_id(backup) or "")
        if (
            source is None
            or not source.is_image
            or source.parent_id != backup.parent_id
            or backup.name != f"{source.name}{BACKUP_SUFFIX}"
        ):
            return None
        return source

    def release_lone_backups(self, item_ids: Iterable[str] | None = None) -> None:
        """Make a dataset of its own of each backup (of all, or of
        ``item_ids``) whose dataset is not here: it was not copied along from
        another experiment, or could not be read. A backup can be neither
        renamed, copied nor processed, and this one not restored either."""
        for item_id in list(self._items) if item_ids is None else item_ids:
            backup = self.get(item_id)
            if backup is None or backup.kind != "backup" or self.source_for_backup(item_id) is not None:
                continue
            record = backup.metadata.get(BACKUP_METADATA_KEY)
            backup.kind = str(record.get("source_kind", "loaded")) if isinstance(record, dict) else "loaded"
            for stack in (backup.full_stack, backup.original_stack):
                if stack is not None:
                    stack.data_array.attrs.pop(BACKUP_METADATA_KEY, None)

    def create_backup(self, item_id: str) -> ExperimentItem:
        source = self._items[str(item_id)]
        if not source.is_image or source.kind == "backup":
            raise ValueError("Only non-backup image datasets can be backed up.")
        expected_name = f"{source.name}{BACKUP_SUFFIX}"
        if any(
            item.parent_id == source.parent_id
            and item.name.casefold() == expected_name.casefold()
            for item in list(self._items.values())
        ):
            raise ValueError(
                f"A dataset named '{expected_name}' already exists here."
            )
        assert source.full_stack is not None
        backup_stack = source.full_stack.owned_copy()
        backup_stack.data_array.attrs[BACKUP_METADATA_KEY] = {
            "source_item_id": source.item_id,
            "source_name": source.name,
            "source_kind": source.kind,
        }
        backup_stack.name = expected_name

        preserved_original = backup_stack.copy(deep=False)
        preserved_original.name = source.name
        preserved_original.data_array.attrs = {
            key: deepcopy(value)
            for key, value in source.full_stack.data_array.attrs.items()
        }
        source.original_stack = preserved_original

        backup = ExperimentItem(
            item_id=uuid4().hex,
            name=expected_name,
            stack=backup_stack,
            original_stack=backup_stack,
            parent_id=source.parent_id,
            kind="backup",
        )
        self._items[backup.item_id] = backup
        return backup

    def restore_from_backup(
        self,
        item_id: str,
    ) -> tuple[ExperimentItem, ExperimentItem]:
        selected = self._items[str(item_id)]
        if selected.kind == "backup":
            backup = selected
            source = self.source_for_backup(backup.item_id)
        else:
            source = selected
            backup = self.backup_for(source.item_id)
        if source is None or backup is None:
            raise ValueError("No matching exact-name backup exists.")
        assert backup.full_stack is not None
        restored = backup.full_stack.owned_copy()
        backup_metadata = restored.data_array.attrs.pop(
            BACKUP_METADATA_KEY,
            {},
        )
        restored.name = source.name
        # What was drawn since the backup stays when the pixels did.
        self.restored_drawing_kept = source.full_stack is not None and keep_what_is_drawn(
            source.full_stack, restored
        )
        # The note typed last: an older one in the backup replaced a newer
        # one without a word (only when there was one at the backup).
        present_note = source.metadata.get(USER_NOTE_METADATA_KEY)
        if present_note is None:
            restored.data_array.attrs.pop(USER_NOTE_METADATA_KEY, None)
        else:
            restored.data_array.attrs[USER_NOTE_METADATA_KEY] = deepcopy(present_note)
        source = self.update_stack(
            source.item_id,
            restored,
            update_name=False,
            whole=True,  # not one chunk, if it became 4D since
        )
        source.original_stack = restored.copy(deep=False)
        if isinstance(backup_metadata, dict):
            source.kind = str(
                backup_metadata.get("source_kind", "loaded")
            )
        else:
            source.kind = "loaded"
        removed_backup = self.remove(backup.item_id)
        return source, removed_backup

    def make_copy(self, item_id: str) -> ExperimentItem:
        source = self._items[str(item_id)]
        if source.kind == "backup":
            raise ValueError("Backup datasets cannot be copied.")
        copy_metadata = {
            "source_item_id": source.item_id,
            "source_name": source.name,
        }
        if source.full_stack is not None:
            copied_stack = source.full_stack.owned_copy()
            copied_stack.data_array.attrs[COPY_METADATA_KEY] = copy_metadata
            return self.add_stack(
                copied_stack,
                name=source.name,
                kind="copy",
                parent_id=source.parent_id,
            )
        if source.profile is not None:
            copied_profile = deep_copy(source.profile)
            copied_profile.attrs = deepcopy(source.profile.attrs)
            copied_profile.attrs[COPY_METADATA_KEY] = copy_metadata
            return self.add_profile(
                copied_profile,
                name=source.name,
                kind="copy",
                parent_id=source.parent_id,
            )
        raise ValueError("Only dataset items can be copied.")

    def remove(self, item_id: str) -> ExperimentItem | None:
        item_id = str(item_id)
        return self._take_out(self._items, item_id) if item_id in self._items else None

    def _take_out(self, records: OrderedDict, key: str):
        """Remove a dataset or folder and remember its place."""
        before = None
        for other in list(records):
            if other == key:
                break
            before = other
        self._came_after[key] = before
        return records.pop(key)

    def _put_back(self, records: OrderedDict, key: str, value) -> None:
        """A removed dataset or folder where it was: after the one before
        it, or, when that is gone too, after the one before that. One this
        experiment never held goes to the end. Several come back in their
        places when put back in the reverse order of their removal."""
        records[key] = value
        if key not in self._came_after:
            return
        before = self._came_after.pop(key)
        while before is not None and before not in records:
            before = self._came_after.get(before)
        if before is None:
            records.move_to_end(key, last=False)
            return
        keys = list(records)
        for later in keys[keys.index(before) + 1 : -1]:
            records.move_to_end(later)

    def insert_folder(self, folder: ExperimentFolder) -> None:
        """Put a removed folder back (used to undo a removal)."""
        self._put_back(self._folders, folder.folder_id, folder)

    def insert_item(self, item: ExperimentItem) -> ExperimentItem:
        """Put a removed item back (used to undo a removal)."""
        if item.item_id in self._items:
            raise ValueError("The dataset is already part of this experiment.")
        if self.get_folder(item.parent_id) is None:
            item.parent_id = ROOT_FOLDER_ID
        item.name = self._unique_name(item.name, parent_id=item.parent_id)
        if item.full_stack is not None:
            item.full_stack.name = item.name
        self._put_back(self._items, item.item_id, item)
        return item

    def remove_folder(
        self,
        folder_id: str,
    ) -> tuple[list[ExperimentFolder], list[ExperimentItem]]:
        folder_id = str(folder_id)
        if folder_id == ROOT_FOLDER_ID:
            raise ValueError("The root experiment folder cannot be removed.")
        folder = self._folders[folder_id]
        folder_ids = {folder_id}
        changed = True
        while changed:
            changed = False
            for child in list(self._folders.values()):
                if (
                    child.parent_id in folder_ids
                    and child.folder_id not in folder_ids
                ):
                    folder_ids.add(child.folder_id)
                    changed = True
        removed_items: list[ExperimentItem] = []
        for item_id, item in list(self._items.items()):
            if item.parent_id in folder_ids:
                removed_items.append(self._take_out(self._items, item_id))
        removed_folders: list[ExperimentFolder] = []
        for remove_id in list(self._folders):
            if remove_id in folder_ids:
                removed_folders.append(self._take_out(self._folders, remove_id))
        if self.current_folder_id not in self._folders:
            self.current_folder_id = folder.parent_id or ROOT_FOLDER_ID
        return removed_folders, removed_items

    def folder_has_contents(self, folder_id: str) -> bool:
        folder_id = str(folder_id)
        if any(item.parent_id == folder_id for item in list(self._items.values())):
            return True
        return any(
            folder.parent_id == folder_id
            for folder in list(self._folders.values())
        )

    def descendant_item_ids(self, folder_id: str) -> list[str]:
        folder_id = str(folder_id)
        folder_ids = self._descendant_folder_ids(folder_id)
        folder_ids.add(folder_id)
        return [
            item.item_id
            for item in list(self._items.values())
            if item.parent_id in folder_ids
        ]

    @classmethod
    def from_records(
        cls,
        folders: list[ExperimentFolder],
        items: list[ExperimentItem],
        *,
        current_folder_id: str = ROOT_FOLDER_ID,
        metadata: dict | None = None,
        notebooks: list[ExperimentNotebook] | None = None,
    ) -> "Experiment":
        experiment = cls()
        experiment.metadata = deepcopy(metadata or {})
        folder_records = OrderedDict(
            (folder.folder_id, folder)
            for folder in folders
        )
        if ROOT_FOLDER_ID not in folder_records:
            folder_records[ROOT_FOLDER_ID] = ExperimentFolder(
                folder_id=ROOT_FOLDER_ID,
                name="root",
                parent_id=None,
            )
            folder_records.move_to_end(ROOT_FOLDER_ID, last=False)
        for folder in folder_records.values():
            if (
                folder.folder_id != ROOT_FOLDER_ID
                and folder.parent_id not in folder_records
            ):
                raise ValueError(
                    f"Folder '{folder.name}' has a missing parent."
                )
        item_records = OrderedDict((item.item_id, item) for item in items)
        for item in item_records.values():
            if item.parent_id not in folder_records:
                raise ValueError(
                    f"Dataset '{item.name}' has a missing parent folder."
                )
        experiment._folders = folder_records
        experiment._items = item_records
        experiment._notebooks = OrderedDict(
            (notebook.notebook_id, notebook)
            for notebook in (notebooks or [])
        )
        experiment.current_folder_id = (
            str(current_folder_id)
            if str(current_folder_id) in folder_records
            else ROOT_FOLDER_ID
        )
        return experiment

    def _unique_notebook_title(
        self,
        proposed: str,
        *,
        exclude_id: str | None = None,
    ) -> str:
        base = composed(proposed).strip() or "Untitled Notebook"
        used = {
            notebook.title.casefold()
            for notebook in list(self._notebooks.values())
            if notebook.notebook_id != exclude_id
        }
        if base.casefold() not in used:
            return base
        number = 1
        while f"{base}_{number}".casefold() in used:
            number += 1
        return f"{base}_{number}"

    def _folder_or_current(
        self,
        folder_id: str | None,
    ) -> ExperimentFolder:
        target_id = self.current_folder_id if folder_id is None else str(folder_id)
        return self._folders[target_id]

    def _descendant_folder_ids(self, folder_id: str) -> set[str]:
        descendants: set[str] = set()
        pending = [str(folder_id)]
        while pending:
            parent_id = pending.pop()
            children = [
                folder.folder_id
                for folder in list(self._folders.values())
                if folder.parent_id == parent_id
                and folder.folder_id not in descendants
            ]
            descendants.update(children)
            pending.extend(children)
        return descendants

    @staticmethod
    def _required_name(name: str, kind: str) -> str:
        value = composed(storable(name)).strip()
        if not value:
            raise ValueError(f"{kind} name cannot be empty.")
        return value

    def _unique_name(
        self,
        proposed: str,
        *,
        parent_id: str,
        exclude_id: str | None = None,
    ) -> str:
        base = composed(storable(proposed)).strip() or "Untitled"
        used = {
            item.name.casefold()
            for item in list(self._items.values())
            if item.parent_id == parent_id and item.item_id != exclude_id
        }
        if base.casefold() not in used:
            return base
        number = 0
        while f"{base}_{number}".casefold() in used:
            number += 1
        return f"{base}_{number}"

    @staticmethod
    def _flatten_stacked_images(value) -> list[str]:
        if not isinstance(value, (list, tuple)):
            return []
        flattened: list[str] = []
        for entry in value:
            if isinstance(entry, (list, tuple)):
                flattened.extend(Experiment._flatten_stacked_images(entry))
            elif entry is not None:
                flattened.append(str(entry))
        return flattened

    @staticmethod
    def _combined_stack_z_axis(
        items: list[ExperimentItem],
    ) -> tuple[np.ndarray, dict]:
        stacks = [item.stack for item in items]
        assert all(stack is not None for stack in stacks)
        first_coord = stacks[0].data_array.coords["z"]
        first_attrs = dict(first_coord.attrs)
        first_identity = (
            str(first_attrs.get("long_name", "z")),
            str(first_attrs.get("units", "")),
        )
        compatible = all(
            (
                str(
                    stack.data_array.coords["z"].attrs.get(
                        "long_name",
                        "z",
                    )
                ),
                str(stack.data_array.coords["z"].attrs.get("units", "")),
            )
            == first_identity
            for stack in stacks[1:]
        )
        # A layer-index axis is renumbered 0, 1, 2…: combining single images
        # would otherwise give every layer index 0.
        is_index = first_identity[1].strip().casefold() == "index"
        if compatible and not is_index:
            return (
                np.concatenate(
                    [
                        np.asarray(
                            stack.data_array.coords["z"].values,
                            dtype=np.float64,
                        )
                        for stack in stacks
                    ]
                ),
                first_attrs,
            )
        total = sum(stack.n_images for stack in stacks)
        attrs = first_attrs if compatible else {"long_name": "layer", "units": "index"}
        return np.arange(total, dtype=np.float64), attrs

    @staticmethod
    def _backup_source_id(item: ExperimentItem) -> str | None:
        if item.full_stack is None:
            return None
        metadata = item.full_stack.data_array.attrs.get(BACKUP_METADATA_KEY)
        if not isinstance(metadata, dict):
            return None
        source_id = metadata.get("source_item_id")
        return str(source_id) if source_id else None
