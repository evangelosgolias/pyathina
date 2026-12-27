"""How a dataset's images lie: as the camera took them, or as in the lab.

The camera flips the vertical axis of the lab's view and turns it by its
FoVRot, counter-clockwise as seen. A dataset's history records every flip
and turn athina made of its images since, so how they lie now is known
exactly (:class:`Frame`), and so is what is left to the lab's view
(:func:`turn_to_lab`). A dataset made from images (a stack of them, an
XMC(L)D result) has not their FoVRot in its metadata, and binning a stack
along its layers drops what it keeps of them; so every record keeps how the
images lay before the step, and their FoVRot (:func:`image_frame_record`).
Where nothing says it, it is not known: only a file's images lie as the
camera took them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyathina.console_lines import command_of, operation_key, step_moves_nothing, told_by_its_command
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    _find_fov_rotation_values,
    _metadata_numbers,
)
from pyathina.models import ImageStack

# What a dataset made from images keeps of each of them.
IMAGE_FRAME_KEY = "image_frame"
IMAGE_FOV_ROTATION_KEY = "image_fov_rotation_degrees"
# What the turn Fit XMLD map makes of a stack is recorded as made for: the
# user gave it, so the stack is in the lab after it.
LAB_TURN = "Fit XMLD map: turned to the lab"
# The same for a stack it only flips, because the color wheel and the arrows
# are turned in place of the image: TURN_LEFT_KEY is the turn the user gave,
# which is left to the lab's view.
LAB_FLIP = "Fit XMLD map: flipped, not turned to the lab"
TURN_LEFT_KEY = "turn_left_degrees"
# In the record of a turn: it went the way the windows show it. Until 1.33 it
# went the other way on an image of which one axis runs backwards.
TURNED_AS_SEEN = "turned_as_seen"
# A turn left smaller than this (degrees) is none: a pixel in 1000.
NEGLIGIBLE_TURN = 0.05
# Console commands after which it is not known which chunk of 4D data an image
# is of; one index alone (quad[1]) takes a chunk in Python.
_CHUNK_COMMAND = re.compile(
    r"/\s*(m|dim)\s*=\s*3\b|\b(getchunk|setchunk|insertchunk|redimension|concatenate)\b|(\[[^\]]*\]){4}"
    r"|(?<!\])\[[^\[\]]*\](?!\[)",
    re.IGNORECASE,
)
# What a file's reader writes: the images are the file's.
_FILE_KEYS = frozenset({"source_format", "source_filepath", "source_files", "h5_dataset_path", "user_metadata"})
# Steps whose result has none of its images' metadata. Until 1.33 their
# records did not say how the images lay.
_MADE_OF_IMAGES = frozenset({
    "xmcd", "interactive_xmcd", "image_calculation", "interactive_image_calculation",
    "two_layer_xmcd", "split_stack_xmcd", "random_sample_xmcd", "xmcd_combinations", "xmld_map_fit",
    "magnetization_map", "stitch_images",
})


def folded_turn(angle: float) -> float:
    """An angle in (-180, 180], free of rounding (0, not 1e-15)."""
    folded = 180.0 - (180.0 - float(angle)) % 360.0
    return round(folded, 9) + 0.0


@dataclass(frozen=True)
class Frame:
    """How an image lies against the one it is ``of``: the camera's image,
    or the lab's view. Flipped top to bottom when ``flipped``, then turned
    by ``turn`` degrees, counter-clockwise as seen."""

    of: str = "camera"  # or "lab"
    flipped: bool = False
    turn: float = 0.0

    def then(self, turn: float = 0.0, *, flip_y: bool = False, flip_x: bool = False) -> Frame:
        """The image flipped and then turned once more."""
        flipped, angle = self.flipped, self.turn
        if flip_y:  # it turns the turn made before the other way round
            flipped, angle = not flipped, -angle
        if flip_x:  # the same, and half a turn
            flipped, angle = not flipped, 180.0 - angle
        return Frame(self.of, flipped, folded_turn(angle + float(turn)))

    @property
    def mirrored(self) -> bool:
        """Whether it shows the lab mirrored, as the camera does."""
        return self.flipped == (self.of == "lab")

    @property
    def untouched(self) -> bool:
        """Whether it is the camera's image, as it was taken."""
        return self.of == "camera" and not self.flipped and abs(self.turn) < NEGLIGIBLE_TURN

    def agrees(self, other: Frame) -> bool:
        return (
            self.of == other.of
            and self.flipped == other.flipped
            and abs(folded_turn(self.turn - other.turn)) < NEGLIGIBLE_TURN
        )


def before_turn(turn: float) -> Frame:
    """How an image lies that shows the lab's view once it is turned by
    ``turn`` degrees, counter-clockwise as seen."""
    return Frame("lab", turn=folded_turn(-float(turn)))


def turn_to_lab(frame: Frame, fov_rotation: float) -> tuple[float, bool]:
    """(turn, flip_y): an image that lies as ``frame``, of a camera with this
    FoVRot, is brought to the lab's view by flipping it top to bottom (when
    True), then turning it by ``turn`` degrees counter-clockwise."""
    # The camera's own step, done once more, is turn(FoVRot) after flip; what
    # was done since is undone first.
    if frame.of == "lab":
        return (frame.turn, True) if frame.flipped else (folded_turn(-frame.turn), False)
    if frame.flipped:
        return folded_turn(float(fov_rotation) - frame.turn), False
    return folded_turn(float(fov_rotation) + frame.turn), True


# ---------------------------------------------------------------- records
def _recorded(value: Any, key: str) -> list:
    """The values kept under ``key`` anywhere in a dataset's metadata."""
    if isinstance(value, Mapping):
        found = [value[key]] if key in value else []
        for name, entry in value.items():
            if name != DRAWING_METADATA_KEY:  # thousands of arrows, perhaps
                found += _recorded(entry, key)
        return found
    if isinstance(value, (list, tuple)):
        return [entry for part in value for entry in _recorded(part, key)]
    return []


def _records(attrs: Mapping) -> list[Mapping]:
    """A dataset's own history records."""
    history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    if isinstance(history, Mapping):
        history = [history]
    if not isinstance(history, (list, tuple)):
        return []
    return [entry for entry in history if isinstance(entry, Mapping)]


@dataclass(frozen=True)
class Image:
    """What is known of an image: how it lies, and its FoVRot."""

    frame: Frame | None = None
    fov_rotation: float | None = None

    @property
    def left(self) -> tuple[float, bool] | None:
        """(turn, flip_y) that brings it to the lab (:func:`turn_to_lab`),
        (0, False) when it is there; None when that is not known."""
        if self.frame is None or (self.frame.of == "camera" and self.fov_rotation is None):
            return None
        turn, flip_y = turn_to_lab(self.frame, self.fov_rotation or 0.0)
        return (0.0 if abs(turn) < NEGLIGIBLE_TURN else turn), flip_y


def _kept(entry: Any) -> list[Image]:
    """The images an entry of the metadata keeps (:func:`image_frame_record`):
    one for all of them, or one a layer; [] when it keeps none."""
    if not isinstance(entry, Mapping) or IMAGE_FRAME_KEY not in entry:
        return []
    kept, values = entry[IMAGE_FRAME_KEY], entry.get(IMAGE_FOV_ROTATION_KEY)
    try:
        frame = Frame(str(kept["of"]), bool(kept["flipped"]), float(kept["turn"]))
    except (KeyError, TypeError, ValueError):
        frame = None
    values = values if isinstance(values, (list, tuple)) else [values]
    return [Image(frame, None if value is None else float(value)) for value in values]


def common_frame(frames: list[Frame | None]) -> Frame | None:
    """The frame of images that all lie alike; None when they do not, or
    when it is not known of one."""
    first = frames[0]
    return first if first is not None and all(f is not None and f.agrees(first) for f in frames) else None


def _made_from(record: Mapping) -> list[Image]:
    """The images a step was made of, as they were before it, when its
    record says."""
    source, sources = record.get("source"), record.get("sources")
    if _kept(source):
        return _kept(source)
    if isinstance(source, Mapping) and isinstance(source.get("snapshot_attrs"), Mapping):
        return _images(source["snapshot_attrs"])  # the maps of an XMLD fit of 1.33 lie as its stack did
    if isinstance(sources, Mapping):
        sources = list(sources.values())
    return [image for entry in (sources if isinstance(sources, (list, tuple)) else ()) for image in _kept(entry)]


def _one_if_alike(images: list[Image]) -> list[Image]:
    return images[:1] if len(set(images)) == 1 else images


def _start(attrs: Mapping) -> list[Image]:
    """The images of a dataset before its history's steps, as its own
    metadata says: those it was stacked from, or a file's, as the camera took
    them; [] when it says nothing of them."""
    sources = attrs.get(STACKED_IMAGE_SOURCES_METADATA_KEY)
    if isinstance(sources, (list, tuple)) and sources:
        return _one_if_alike([image for source in sources for image in _kept(source) or [Image()]])
    operations = attrs.get(LIST_OF_OPERATIONS_METADATA_KEY)
    if isinstance(operations, (list, tuple)) and operations and operations[0] == "stack_items":
        return []  # Make stack's, and its sources are gone; it has the values recorded for them
    # What athina's own records hold is of other datasets.
    own = {key: value for key, value in attrs.items() if not str(key).startswith("pyathina_")}
    values = [float(value) for value in _find_fov_rotation_values(own) if np.isfinite(value)]
    if values:
        return _one_if_alike([Image(Frame(), value) for value in values])
    analysis = attrs.get("pyathina_analysis")  # the images Spectral PCA makes
    if isinstance(analysis, Mapping):
        return _made_from(analysis) or [Image()]
    return [Image(Frame())] if _FILE_KEYS & set(own) else []


def _after(image: Image, record: Mapping, backwards: tuple[bool, bool]) -> Frame | None:
    """How ``image`` lies after the step ``record``. ``backwards``: whether
    the x and the y axis of the dataset run from high to low now."""
    operation, frame = operation_key(record), image.frame
    if record.get("made_for") == LAB_TURN:
        return Frame("lab")
    if operation == "magnetization_map" and "xmcd" in (record.get("sources") or ()):
        return frame  # it lies as its stack of XMCD images does
    if record.get("made_for") == LAB_FLIP or operation == "magnetization_map":
        # (Until 1.65.0 the maps of the magnetization lay as the first of two stacks, flipped where the user said so.)
        left = record.get(TURN_LEFT_KEY)
        return before_turn(left) if isinstance(left, (int, float)) else None
    if frame is None:
        return None
    if operation in ("rotate_image", "rotate_image_from_metadata"):
        if operation == "rotate_image":
            turn, flip_y = record.get("angle_degrees_counterclockwise"), bool(record.get("vertical_flip"))
        else:
            turn, flip_y = record.get("metadata_rotation_degrees"), True
            if turn is None and "applied_rotation_degrees" in record:
                turn = -float(record["applied_rotation_degrees"])
            turn = image.fov_rotation if turn is None else turn
        if turn is None:
            return None
        turn = -float(turn) if _turned_the_other_way(record, backwards) else float(turn)
        return frame.then(turn, flip_y=flip_y, flip_x=bool(record.get("horizontal_flip")))
    if operation == "rotate_axes":
        parameters = record.get("parameters")
        order = record.get("permutation") or (
            parameters.get("permutation") if isinstance(parameters, Mapping) else None
        )
        order = str(order or "").strip().upper()
        if order == "XYZ":
            return frame
        # Rows become columns: flipped top to bottom, then a quarter turn
        # clockwise. Any other order puts the layers into the image.
        return frame.then(-90.0, flip_y=True) if order == "YXZ" else None
    if operation == "slice":  # of the Slice viewer: across the layers, or one
        return frame if record.get("axis") == "z" else None
    turned_round = record.get("reversed_axes")
    if operation == "set_dataset_scaling":
        # An axis that runs the other way now shows the image mirrored.
        if turned_round is None:  # not recorded until 1.33
            ranges = record.get("axis_ranges")
            return None if isinstance(ranges, Mapping) and any(map(_runs_backwards, (ranges.get("x"), ranges.get("y")))) else frame
        return frame.then(flip_x="x" in turned_round, flip_y="y" in turned_round)
    if operation == "console" or "interface" in record:
        if not step_moves_nothing(record) or any(
            source.frame is None or _alike(image, source) is False for source in _made_from(record)
        ):
            return None
        if turned_round is None:  # not recorded until 1.33: SetScale may have turned one round
            return None if any(backwards) and re.search(r"setscale|copyscales", command_of(record), re.I) else frame
        return frame.then(flip_x="x" in turned_round, flip_y="y" in turned_round)
    return frame


def turned_by_drift(record: Mapping) -> bool:
    """Whether a drift correction turned layers, by 1 degree or more: the
    sample lies as on the reference then, but directions found before the step
    do not. (A registration turns every layer by some tenths of a degree.) Of
    a correction measured on the dataset itself the record has only the models."""
    if record.get("operation") == "drift_correction":
        models = str(record.get("chunk_models") or record.get("models"))
        return "euclidean" in models or "affine" in models
    if record.get("operation") != "apply_saved_drift_corrections" or record.get("transforms") is None:
        return False
    matrices = np.asarray(record["transforms"], dtype=np.float64).reshape(-1, 3, 3)
    turns = np.degrees(np.arctan2(matrices[:, 1, 0] - matrices[:, 0, 1], matrices[:, 0, 0] + matrices[:, 1, 1]))
    return bool((np.abs(turns) >= 1.0).any())


def _turned_the_other_way(record: Mapping, backwards: tuple[bool, bool]) -> bool:
    """Whether a turn of athina until 1.33 went against what the window
    showed: one axis ran backwards then, as Rotate by FoVRot recorded, or
    (Rotate image…) runs so now."""
    if record.get(TURNED_AS_SEEN):
        return False
    steps = record.get("source_axis_steps")
    if isinstance(steps, Mapping) and "x" in steps and "y" in steps:
        return float(steps["x"]) * float(steps["y"]) < 0.0
    return backwards[0] != backwards[1]


def _alike(first: Image, second: Image) -> bool | None:
    """Whether two images lie the same way; None when that is not known, as
    for one without FoVRot and history."""
    for image in (first, second):
        if image.frame is None or (image.left is None and image.frame.untouched):
            return None
    if first.frame.mirrored != second.frame.mirrored:
        return False
    if first.frame.of == second.frame.of:
        return first.frame.agrees(second.frame)
    if first.left is None or second.left is None:
        return None
    return first.left[1] == second.left[1] and abs(folded_turn(first.left[0] - second.left[0])) < NEGLIGIBLE_TURN


def _runs_backwards(span) -> bool:
    """Whether an axis, or a (first, last) pair, goes from high to low."""
    try:
        return float(span[0]) > float(span[-1])
    except (IndexError, TypeError, ValueError):
        return False


def reversed_axes(before: ImageStack, after: ImageStack) -> list[str]:
    """The axes, "x" and "y", that run the other way round in ``after``: the
    windows show its image mirrored along them."""
    return [
        axis
        for axis in ("x", "y")
        if _runs_backwards(before.data_array.coords[axis].values)
        != _runs_backwards(after.data_array.coords[axis].values)
    ]


def _own_chunks(records: list[Mapping], chunk: int | None) -> list[tuple[bool, int | None]]:
    """For every record, whether the step was made on the images asked for,
    and the chunk they were before it (None: several, or not known).
    ``chunk`` is theirs now: its number in 4D data, None in 3D data."""
    steps: list[tuple[bool, int | None]] = []
    place: int | None = 0 if chunk is None else chunk
    hyper = chunk is not None
    for record in reversed(records):
        operation, listed = record.get("operation"), record.get("chunks")
        on_it = True
        if operation == "console" or "interface" in record:
            # A script's step is made on every chunk. A command that moves or
            # takes chunks: which one this was is not worked out here (nor of a
            # macro, whose call does not say what it does).
            if operation == "macro" or _CHUNK_COMMAND.search(command_of(record)):
                place, hyper = None, True
        elif operation == "combine_stacks":  # the history is the first stack's
            steps.append((True, place))
            place, hyper = (0 if place == 0 else None), False
            continue
        elif operation == "remove_chunks":
            removed = sorted(int(index) for index in record.get("removed_chunks") or ())
            for index in removed if place is not None else ():
                place += index <= place
            hyper = True
        elif operation in ("swap_z_and_t", "mean_of_chunks", "sum_of_chunks"):
            place, hyper = None, True
        elif isinstance(listed, (list, tuple)):
            numbers = [int(index) for index in listed]
            if operation in ("extract_chunks", "split_chunks"):
                place = numbers[place] if place is not None and place < len(numbers) else None
            elif hyper:  # made on these chunks of 4D data, which stayed 4D
                on_it = place in numbers if place is not None else False
                if place is None:
                    steps.append((False, None))
                    continue
            else:  # 3D data made from a chunk
                place = numbers[0] if len(numbers) == 1 else None
            hyper = True
        elif listed is not None and not hyper:  # "all" the chunks, in 3D data
            place, hyper = None, True
        steps.append((on_it, place))
    return steps[::-1]


def _images(
    attrs: Mapping, chunk: int | None = None, backwards: tuple[bool, bool] = (False, False), *,
    start: list[Image] | None = None, guess: bool = False,
) -> list[Image]:
    """What is known of the images, one for all or one a layer: what they
    were made of (``start``), then step by step. ``guess``: a step that may
    have turned them is taken for one that did not."""
    images, records = _start(attrs) if start is None else start, _records(attrs)
    for record, (on_it, place) in zip(records, _own_chunks(records, chunk)):
        if record.get("operation") == "combine_stacks" and isinstance(record.get("sources"), (list, tuple)):
            # Each chunk lies as the stack it was; the history is the first's.
            stacks = [_kept(source) for source in record["sources"]]
            if not all(stacks):  # until 1.33
                images = images if place == 0 else [Image()]
            elif place is None:
                images = [image for stack in stacks for image in stack]
            else:
                images = stacks[place] if place < len(stacks) else [Image()]
            continue
        added = _kept(record)  # images added, or layers written: how all lie since
        if not on_it:
            if place is None and (added or _after(Image(Frame(), 0.0), record, backwards) != Frame()):
                # A turn of some chunks, and the images are of several.
                images = [Image(None, image.fov_rotation) for image in images]
            continue
        if added:
            # Their FoVRot by layer, as long as the metadata has it: layers
            # can have gone since.
            by_layer = images if any(image.fov_rotation is not None for image in images) else added
            images = [Image(added[0].frame, image.fov_rotation) for image in by_layer]
            continue
        made = record.get("operation") in _MADE_OF_IMAGES
        if told_by_its_command(record):
            continue  # (its sources lay as they did before the command's own step)
        if made or all(image.left is None for image in images):  # or there are none
            before = _made_from(record)  # what was known then may be more
            if before and (made or not images or all(image.frame is not None for image in before)):
                images = before
            elif made:
                images = [Image()]
        images = [
            Image(image.frame if guess and after is None else after, image.fov_rotation)
            for image in images or [Image(Frame())] for after in [_after(image, record, backwards)]
        ]
    return images or [Image(Frame())]


# -------------------------------------------------------------- of a stack
def images_of(stack: ImageStack, *, guess: bool = False) -> list[Image]:
    """How the images of ``stack`` lie, and their FoVRot: one for all of
    them, or one a layer. Of 4D data: of the chunk ``stack`` is, or of all.
    ``guess``: as if no step of the console had turned them."""
    attrs = stack.data_array.attrs
    backwards = _runs_backwards(stack.x_coords), _runs_backwards(stack.y_coords)
    if stack.chunk_info is None and stack.is_4d:
        start = _start(attrs)
        return [
            image for t in range(stack.n_chunks)
            for image in _images(attrs, t, backwards, start=start, guess=guess)
        ]
    return _images(attrs, None if stack.chunk_info is None else stack.chunk_info.index, backwards, guess=guess)


def image_frame(stack: ImageStack) -> Frame | None:
    """How the images of ``stack`` lie, by its history; None when it does
    not say (a console command that can turn an image, axes exchanged with
    the layers, images that do not lie alike, or a result of images made
    before athina 1.34). Of 4D data: of the chunk ``stack`` is, or of all."""
    return common_frame([image.frame for image in images_of(stack)])


def images_by(attrs: Mapping) -> list[Image]:
    """As :func:`images_of`, of a dataset that had this metadata."""
    return _images(attrs)


def recorded_frame(attrs: Mapping) -> Frame | None:
    """As :func:`image_frame`, of a dataset that had this metadata."""
    return common_frame([image.frame for image in _images(attrs)])


def image_fov_rotations(stack: ImageStack) -> list[float]:
    """The FoVRot of the images of ``stack`` (degrees), one for all or one a
    layer; [] when there are none. When it is not known how they lie, any
    the metadata holds: a start for what the user is asked."""
    images = images_of(stack)
    values = [image.fov_rotation for image in images if image.fov_rotation is not None]
    if not values and any(image.frame is None for image in images):
        attrs = dict(stack.data_array.attrs)
        values = [*_find_fov_rotation_values(attrs), *_metadata_numbers(_recorded(attrs, IMAGE_FOV_ROTATION_KEY))]
    return [float(value) for value in values if np.isfinite(value)]


def image_fov_rotation(stack: ImageStack) -> float | None:
    """The one FoVRot of the images of ``stack``; None when there is none,
    or more than one, or it is not known of every image."""
    values = [image.fov_rotation for image in images_of(stack)]
    if None in values or not np.allclose(values, values[0], rtol=0.0, atol=1e-6):
        return None
    return values[0]


def frame_record(frame: Frame | None) -> dict:
    """``frame`` as a record keeps it."""
    if frame is None:
        return {IMAGE_FRAME_KEY: None}
    return {IMAGE_FRAME_KEY: {"of": frame.of, "flipped": frame.flipped, "turn": frame.turn}}


def _settled(images: list[Image]) -> Frame | None:
    """How images lie: in the lab, when they are there by their own FoVRot.
    Those of slightly different FoVRot, each turned by its own, lie alike
    then."""
    return common_frame([
        Frame("lab") if image.left == (0.0, False) else image.frame for image in dict.fromkeys(images)
    ])


def settled_frame(stack: ImageStack) -> Frame | None:
    """How the images of ``stack`` lie, "in the lab" for those turned there."""
    return _settled(images_of(stack))


def image_frame_record(*stacks: ImageStack) -> dict:
    """What a dataset made from ``stacks`` keeps of how their images lie, and
    of their FoVRot: one value, or one a layer when they differ."""
    images = []
    for stack in stacks:
        own = images_of(stack)
        images += own * stack.n_images if len(own) == 1 else own
    record, values = frame_record(_settled(images)), [image.fov_rotation for image in images]
    if any(value is not None for value in values):
        record[IMAGE_FOV_ROTATION_KEY] = values[0] if len(set(values)) == 1 else values
    return record


def turn_left(stack: ImageStack) -> tuple[float, bool] | None:
    """(turn, flip_y) that brings the images of ``stack`` to the lab (see
    :func:`turn_to_lab`), (0, False) when they are there; None when that is
    not known, or not the same for all."""
    left = {image.left for image in images_of(stack)}
    return left.pop() if len(left) == 1 else None


def lie_alike(first: ImageStack, second: ImageStack) -> bool | None:
    """Whether the images of two datasets lie the same way, so that a pixel
    of one is the same place on the other; None when that is not known, as
    for an image without FoVRot and history."""
    found = {_alike(a, b) for a in set(images_of(first)) for b in set(images_of(second))}
    return found.pop() if len(found) == 1 else None


def turned_in_athina(stack: ImageStack) -> bool:
    """Whether the history of ``stack``, or of what it was made from, has a
    turn: then its empty corners are no surprise."""
    attrs = dict(stack.data_array.attrs)
    turns = {"rotate_image", "rotate_image_from_metadata"}
    return any(str(operation) in turns for operation in _recorded(attrs, "operation")) or any(
        isinstance(kept, Mapping) and bool(kept.get("turn")) for kept in _recorded(attrs, IMAGE_FRAME_KEY)
    )
