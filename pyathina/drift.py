"""Drift correction without windows: what the Drift panel
(:mod:`pyathina.app_alignment`) and the console's ``Drift`` share. Which shifts
are believed, what a corrected stack keeps of its correction, and the whole
correction of a stack in one call (:func:`corrected`), as Auto Drift does it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from pyathina.console_lines import changes_values_alone, command_of
from pyathina.experiment import VALUES_ONLY_OPERATIONS
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, moved_by_nearest_pixels
from pyathina.models import ImageStack
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_METHOD_PHASE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    WARP_MODEL_NOT_MEASURED,
    WARP_MODEL_TRANSLATION,
    _shift_from_transform,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    apply_shift,
    apply_warp,
    available_worker_count,
    drift_by_phase_correlation,
    drift_measured,
    drift_uncertain,
    measured_shift,
    nearest_pixel_alignment,
    normalize_alignment_roi,
    prepare_correlation_reference,
    side_by_side,
    suggest_alignment_rois,
    translation_transform_from_shift,
    whole_pixel_alignment,
    whole_pixel_shifts_from_transforms,
)
from pyathina.shift_measurement import dark_surroundings, in_pixels, is_field_of_view, single_columns, single_spikes

SAVED_DRIFT_CORRECTIONS_METADATA_KEY = "pyathina_saved_drift_corrections"
# Commands that leave the chunks of 4D data their numbers.
_CHUNKS_STAY = VALUES_ONLY_OPERATIONS | {
    "apply_saved_drift_corrections", "global_reference_drift", "linear_drift_correction",
    "manual_cascade_drift", "manual_click_drift", "manual_drift_image", "set_dataset_scaling",
}
# Version 2: the matrix of a translation is the one apply_warp reads. Version
# 1 stored it with the opposite sign (Correlation, Phase, and a layer that
# Registration or Feature registration measured by phase correlation
# instead), so Apply saved moved those layers the wrong way; their shifts
# were right, and give the matrices again.
SAVED_DRIFT_CORRECTIONS_VERSION = 2


def repaired_saved_drift_transforms(
    metadata: dict,
    transforms: np.ndarray,
    shifts: np.ndarray,
    models: list,
) -> np.ndarray:
    """The matrices of saved drift corrections as apply_warp reads them:
    those of translations saved before version 2 rebuilt from their shifts
    (frame-to-frame Registration with a phase-correlation layer cannot be
    rebuilt and is left as saved)."""
    try:
        version = int(metadata.get("version", 0) or 0)
    except (TypeError, ValueError):
        return transforms
    if (
        version != 1
        or np.ndim(transforms) != 3
        or np.shape(shifts) != (len(transforms), 2)
    ):
        return transforms
    method = str(metadata.get("method", ""))
    cumulative = (
        str(metadata.get("reference_mode", "")) == ALIGNMENT_REFERENCE_CUMULATIVE
    )
    repaired = np.array(transforms, dtype=np.float32, copy=True)
    for index, shift in enumerate(shifts):
        model = str(models[index]) if index < len(models) else ""
        if method in (ALIGNMENT_METHOD_CORRELATION, ALIGNMENT_METHOD_PHASE) or (
            not cumulative and "fallback" in model
        ):
            repaired[index] = translation_transform_from_shift(shift)
    return repaired


def saved_drift_in(attrs: dict, shape) -> dict | None:
    """The saved drift corrections of a stack of ``shape`` (with ``attrs``):
    those of this version, or the alignment matrices of older files."""
    saved = attrs.get(SAVED_DRIFT_CORRECTIONS_METADATA_KEY)
    transforms = attrs.get("alignment_transforms")
    shifts = attrs.get("alignment_shifts")
    models = attrs.get("alignment_models")
    if transforms is None or shifts is None or models is None:
        return dict(saved) if isinstance(saved, dict) else None
    of_layers = {
        "transforms": np.asarray(transforms).tolist(),
        "shifts_yx": np.asarray(shifts).tolist(),
        "models": list(models),
    }
    if not isinstance(saved, dict):
        return {
            "version": 0,
            **of_layers,
            "source_shape": list(shape),
            "method": "legacy_alignment_metadata",
        }
    if of_layers["shifts_yx"] == saved.get("shifts_yx") or len(of_layers["shifts_yx"]) != shape[0]:
        return dict(saved)
    # Flip stack and Remove image(s) of athina until 1.42.9 took each layer's
    # matrix along, but left the saved corrections in the old order.
    image = list(saved.get("source_shape") or shape)[1:]
    return {**saved, **of_layers, "source_shape": [int(shape[0]), *image]}


def chunk_with_saved_drift(attrs: dict) -> int | None:
    """The chunk of 4D data that its saved corrections were made on, and
    which has them already: as its history says, while the chunks have
    kept their numbers since. None: not known."""
    records = attrs.get(IMAGE_OPERATIONS_METADATA_KEY)
    for record in reversed(records if isinstance(records, list) else []):
        name = str(record.get("operation", "")) if isinstance(record, dict) else ""
        if name == "drift_correction":
            chunks = record.get("chunks")
            return int(chunks[0]) if isinstance(chunks, (list, tuple)) and len(chunks) == 1 else None
        if name not in _CHUNKS_STAY and not (name == "console" and changes_values_alone(command_of(record))):
            return None
    return None


def without_drift_of_others(attrs: dict, chunk: int | None = None) -> dict:
    """The metadata of a part of a dataset without the corrections saved with
    it, which are not the part's: those of another ``chunk`` of 4D data than
    the one taken, or (None) of rows or columns that run the other way. Where
    the part may have been moved by them, that is marked: a correction made
    after it is not all that moved it (DRIFT_NOT_KNOWN)."""
    of = chunk_with_saved_drift(attrs)
    if chunk is not None and of == chunk:
        return attrs
    left = {key: value for key, value in attrs.items() if key not in DRIFT_KEYS}
    if len(left) < len(attrs) and (of is None or chunk is None or chunk < 0):
        left[DRIFT_NOT_KNOWN] = True
    return left


def correction_rank(matrix: np.ndarray) -> int:
    """0 for a correction that leaves its layer as it is, 1 for one that
    moves it, 2 for one that turns, scales or skews it."""
    matrix = np.asarray(matrix)
    if not (
        np.array_equal(matrix[:2, :2], np.eye(2))
        and np.array_equal(matrix[2], (0.0, 0.0, 1.0))
    ):
        return 2
    return 1 if np.any(matrix[:2, 2]) else 0


def saved_drift_ranks(saved: dict, transforms, models: list) -> list[int]:
    """What each matrix of a saved drift does (:func:`correction_rank`) when
    another stack is moved by it. A layer that its correction leaves in place
    is copied as it is."""
    ranks = [correction_rank(matrix) for matrix in transforms]
    if str(saved.get("method", "")) in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE):
        # Registration warped also the layers it only shifted (OpenCV,
        # linear): warped again so, as the source was. Its phase
        # correlation fallbacks were shifted.
        ranks = [
            2 if rank == 1 and "fallback" not in str(models[index] if index < len(models) else "")
            else rank
            for index, rank in enumerate(ranks)
        ]
    return ranks


def _moved_layer(image, transform, rank: int, whole_shift, interpolation_order: int, angles: bool):
    """An image moved by the matrix of a correction (``rank``: see
    :func:`correction_rank`), or by a shift of whole pixels instead."""
    if whole_shift is not None:
        return apply_shift(image, tuple(whole_shift), order=0, mode="nearest")
    if rank == 1:
        # By the shift, interpolated as Preferences says, as
        # drift correction moved the source (OpenCV's warp is
        # always linear, on a 1/32 px grid).
        return apply_shift(image, tuple(_shift_from_transform(transform)), order=interpolation_order, mode="nearest")
    if rank == 2:
        return apply_warp(image, transform, order=0 if angles else 1)
    return image


def moved_as_saved(
    stack: ImageStack, transforms, ranks: list[int], *, measured_on: ImageStack | None = None,
    whole_shifts=None, interpolation_order: int = 1, angles: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """A 3D ``stack`` moved by the drift correction that ``measured_on`` got.
    ``whole_shifts``: by these shifts of whole pixels instead."""
    # The saved shifts are in the rows and columns of the dataset they
    # were measured on: a stack stored with x or y the other way is
    # turned to it first, and back (it got twice the drift there).
    turned = stack.along(measured_on) if measured_on is not None else stack
    result = turned.copy(deep=True)
    for layer in range(turned.n_images):
        if progress is not None:
            progress(layer, turned.n_images)
        result.data[layer] = _moved_layer(
            turned.data[layer], transforms[layer], ranks[layer], None if whole_shifts is None else whole_shifts[layer],
            interpolation_order, angles,
        )
    if turned is stack:
        return result
    back = result.along(stack)
    # The stack as it was, with the corrected values in its own order.
    own = stack.copy(deep=True)
    own.data[...] = back.data
    return own


def corrections_in_own_rows(stack: ImageStack, measured_on: ImageStack | None, transforms) -> tuple:
    """(shifts, matrices) of the corrections ``measured_on`` got, in the rows
    and columns of ``stack``, which :func:`moved_as_saved` moved by them: what
    ``stack`` keeps as its own saved drift. An axis that the two store in
    opposite directions is turned round."""
    matrices = np.array(transforms, dtype=np.float64)
    turn = np.eye(3)
    if measured_on is not None:
        for row, axis, count in ((0, "x", stack.shape2d[1]), (1, "y", stack.shape2d[0])):
            mine, theirs = (one.data_array.coords[axis].values for one in (stack, measured_on))
            if min(mine.size, theirs.size) > 1 and (mine[-1] < mine[0]) != (theirs[-1] < theirs[0]):
                turn[row] = 0.0
                turn[row, row], turn[row, 2] = -1.0, count - 1.0
    matrices = turn @ matrices @ turn
    return np.stack([_shift_from_transform(matrix) for matrix in matrices]) + 0.0, matrices


def composed_saved_drift(
    previous: dict | None,
    transforms,
    models: list,
    shape,
) -> tuple[np.ndarray, list] | None:
    """The saved drift corrections of a stack of ``shape`` after it was
    corrected again by ``transforms``, as one matrix per layer: Apply saved
    then moves a partner stack as all the corrections together moved this
    one (it moved it by the last only). None without earlier corrections of
    these layers and this image size (then the new ones are all there is).
    apply_warp takes each output pixel from the input at matrix · position,
    so the earlier correction's matrix comes first: previous @ new."""
    if not isinstance(previous, dict):
        return None
    shape = tuple(int(value) for value in shape)
    saved_shape = previous.get("source_shape")
    if saved_shape and tuple(int(value) for value in saved_shape) != shape:
        return None
    try:
        old = np.asarray(previous["transforms"], dtype=np.float64)
        old_shifts = np.asarray(previous.get("shifts_yx", []), dtype=np.float64)
        old_models = [str(model) for model in previous.get("models", [])]
        old = np.asarray(
            repaired_saved_drift_transforms(previous, old, old_shifts, old_models),
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError):
        return None
    new = np.asarray(transforms, dtype=np.float64)
    if old.shape != (shape[0], 3, 3) or new.shape != old.shape:
        return None
    composed = old @ new
    # Each layer named by the correction that did most to it. (Corrections
    # taken from another stack can come without names: saved ones need none.)
    new_models = [str(model) for model in models] + [""] * shape[0]
    names = [
        new_models[index]
        if (correction_rank(new[index]) >= correction_rank(old[index]) and index < len(models))
        or index >= len(old_models)
        else old_models[index]
        for index in range(shape[0])
    ]
    return composed, names


def layers_where(models: list, test) -> list:
    """The layers whose model passes ``test``; a list for each chunk when
    ``models`` has one for each (empty when no chunk has such a layer)."""
    if models and isinstance(models[0], (list, tuple)):
        chunks = [layers_where(list(chunk), test) for chunk in models]
        return chunks if any(chunks) else []
    return [index for index, model in enumerate(models) if test(str(model))]


def layers_text(layers: list) -> tuple[int, str]:
    """How many layers of :func:`layers_where`, and the first of them:
    "2, 3", or "chunk 1: 2, 3; chunk 4: 0"."""
    by_chunk = isinstance(layers[0], list)
    total, left, parts = 0, 12, []
    for chunk, found in enumerate(layers if by_chunk else [layers]):
        total += len(found)
        if found[:left]:
            parts.append((f"chunk {chunk}: " if by_chunk else "") + ", ".join(map(str, found[:left])))
        left -= len(found[:left])
    return total, "; ".join(parts) + ("…" if total > 12 else "")



# A drift is implausible beyond a tenth of the image, and never below this
# many pixels (a small or binned image drifts by a few pixels all the same).
IMPLAUSIBLE_DRIFT_FRACTION = 0.1
IMPLAUSIBLE_DRIFT_MIN_PX = 8.0


def implausible_drift_limits(image_shape) -> tuple[float, float]:
    """(along y, along x) beyond which a drift shift is implausible."""
    return tuple(
        max(IMPLAUSIBLE_DRIFT_FRACTION * float(n), IMPLAUSIBLE_DRIFT_MIN_PX) for n in image_shape
    )


def implausible_limit_text(image_shape) -> str:
    """What :func:`implausible_shifts` goes by: "a tenth of the image, 102 px here"."""
    along_y, along_x = implausible_drift_limits(image_shape)
    if max(along_y, along_x) == IMPLAUSIBLE_DRIFT_MIN_PX:
        return f"{IMPLAUSIBLE_DRIFT_MIN_PX:.0f} px"
    here = f"{along_x:.0f} px"
    if round(along_y) != round(along_x):
        here += f" along x and {along_y:.0f} px along y"
    return f"a tenth of the image, {here} here"


def implausible_shifts(shifts, image_shape) -> list[tuple[str, float]]:
    """(label, size in px) of each layer whose drift shift is beyond
    :func:`implausible_drift_limits` along y or x: "3", or "chunk 2 layer 3"
    for a 4D run (``shifts`` (layers, 2) or (chunks, layers, 2), as
    (dy, dx))."""
    values = np.asarray(shifts, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != 2:
        return []
    limit_y, limit_x = implausible_drift_limits(image_shape)
    found = []
    for index in np.ndindex(values.shape[:-1]):
        dy, dx = values[index]
        if not (np.isfinite(dy) and np.isfinite(dx)):
            continue
        if abs(dy) > limit_y or abs(dx) > limit_x:
            label = str(index[-1]) if len(index) == 1 else f"chunk {index[0]} layer {index[1]}"
            found.append((label, float(np.hypot(dy, dx))))
    return found


# In the metadata of a part that saved corrections may have moved, which are
# not its own as they stand (another chunk's, or of turned rows).
DRIFT_NOT_KNOWN = "pyathina_drift_not_known"
DRIFT_KEYS = (
    "alignment_shifts",
    "alignment_transforms",
    "alignment_models",
    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
)


def store_saved_drift(
    attrs: dict,
    shape,
    shifts,
    transforms,
    models: list,
    details: dict,
    *,
    compose: bool = True,
) -> None:
    """Into ``attrs`` of a stack of ``shape`` that was just corrected by
    ``transforms``: its saved drift corrections, these after those it had
    (``compose``), so that Apply saved repeats all of them. None when it was
    moved before by corrections that are not known any more."""
    if attrs.get(DRIFT_NOT_KNOWN) and compose:
        for key in DRIFT_KEYS:
            attrs.pop(key, None)
        return
    attrs.pop(DRIFT_NOT_KNOWN, None)
    composed = (
        composed_saved_drift(saved_drift_in(attrs, shape), transforms, models, shape)
        if compose
        else None
    )
    if composed is not None:
        transforms, models = composed
        shifts = np.stack([_shift_from_transform(matrix) for matrix in transforms]) + 0.0
    attrs["alignment_shifts"] = np.asarray(shifts)
    attrs["alignment_transforms"] = np.asarray(transforms)
    attrs["alignment_models"] = list(models)
    attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
        "version": SAVED_DRIFT_CORRECTIONS_VERSION,
        **details,
        "source_shape": [int(value) for value in shape],
        "shifts_yx": np.asarray(shifts).tolist(),
        "transforms": np.asarray(transforms).tolist(),
        "models": list(models),
    }


def shifted(
    stack: ImageStack,
    shifts,
    *,
    interpolation_order: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """``stack`` with each layer (of every chunk) moved by its own (dy, dx)
    of ``shifts``, in pixels: Shift of the console, and Save Moved of the
    Overlay window. A stack keeps the shifts, so that Apply Saved moves
    another one by them."""
    by = np.asarray(shifts, dtype=np.float64)
    count = stack.n_chunks * stack.n_images
    done = iter(range(count))

    def moved(chunk: ImageStack) -> ImageStack:
        result = chunk.copy(deep=True)
        for layer, shift in enumerate(by):
            if progress is not None:
                progress(next(done), count)
            if shift.any():
                result.data[layer] = apply_shift(
                    result.data[layer], tuple(shift), order=interpolation_order, mode="nearest"
                )
        return result

    result = stack.map_chunks(moved)
    attrs = result.data_array.attrs
    if result.is_4d:
        for key in DRIFT_KEYS:
            attrs.pop(key, None)
    else:
        store_saved_drift(
            attrs, result.data.shape, by, np.stack([translation_transform_from_shift(shift) for shift in by]),
            [WARP_MODEL_TRANSLATION] * len(by), {"method": "shift"},
        )
    return result


# --------------------------------------------- a whole correction in one call
# The methods by the names of their buttons in the Drift panel.
METHODS = {
    "Correlation": ALIGNMENT_METHOD_CORRELATION,
    "Phase": ALIGNMENT_METHOD_PHASE,
    "Registration": ALIGNMENT_METHOD_ECC,
    "Feature": ALIGNMENT_METHOD_FEATURE,
}
# As the panel comes: what Auto Drift takes until it is told otherwise.
REGION_COUNT = 5
UPSAMPLE_FACTOR = 10
MOST_REGIONS = 12  # that the panel takes
EDGE_SMOOTHINGS = (1.5, 3.0, 6.0)  # pixels (sigma), before the edges of two images are compared
_AROUND = 8.0  # times the smoothing: see edge_strength
MOVEMENTS = ("rotation", "scale", "skew")  # of a layer, besides its shift


class DriftTooLarge(ValueError):
    """The shifts found are hardly drift; the stack was left as it was.
    ``finding`` is what was found, without the advice after it."""

    def __init__(self, finding: str, advice: str = "") -> None:
        super().__init__(f"{finding} {advice}".strip())
        self.finding, self.advice = finding, advice


@dataclass
class Corrected:
    """A stack after its drift correction, with what was done."""

    stack: ImageStack
    shifts: np.ndarray  # (dy, dx) of each layer; of each chunk's, for 4D data
    models: list
    details: dict  # for the history, under the names the panel records

    def summary(self) -> str:
        """In a line: "largest shift 2.13 px (layer 17)"."""
        sizes = np.hypot(self.shifts[..., 0], self.shifts[..., 1])
        at = np.unravel_index(int(np.argmax(sizes)), sizes.shape)
        layer = f"layer {at[-1]}" if len(at) == 1 else f"chunk {at[0]} layer {at[1]}"
        said = f"largest shift {sizes[at]:.2f} px ({layer})"
        for layers, what in (
            (
                layers_where(self.models, lambda model: not drift_measured(model)),
                "not measured, moved like the one before"
                if self.details.get("reference_mode") == ALIGNMENT_REFERENCE_CUMULATIVE else "not measured, left as it was",
            ),
            (layers_where(self.models, drift_by_phase_correlation), "by phase correlation instead"),
            (layers_where(self.models, drift_uncertain), "uncertain, may be wrong by a pixel or more"),
        ):
            if layers:
                count, names = layers_text(layers)
                said += f"; {count} {'layer' if count == 1 else 'layers'} {what} ({names})"
        return said


def method_named(name: str) -> str:
    """A method by its button's name, or the start of it, in any case."""
    typed = str(name).strip().casefold()
    found = [key for key in METHODS if typed and key.casefold().startswith(typed)]
    found += [key for key, value in METHODS.items() if value == typed and key not in found]
    if len(found) != 1:
        raise ValueError(f"There is no drift method {name!r}: use " + ", ".join(METHODS) + ".")
    return found[0]


def corrected(
    stack: ImageStack,
    *,
    method: str = "Correlation",
    reference: int | ImageStack = 0,
    region: Sequence[int] | None = None,
    largest: float | None = None,
    whole_pixels: bool = False,
    step_by_step: bool = False,
    interpolation_order: int = 1,
    regions: int = REGION_COUNT,
    subpixel: int = UPSAMPLE_FACTOR,
    allow: Sequence[str] = (),
    progress: Callable[[int, int], None] | None = None,
) -> Corrected:
    """``stack`` with its layers moved onto layer ``reference``, as Auto Drift
    moves them: each layer's shift is measured in ``regions`` places with clear
    features (Correlation, Phase), or in the whole image (Registration,
    Feature). ``region`` (x, y, width, height, in pixels): there instead, as
    Drift with a ROI; "all": in the whole image, as Drift without one. 4D data:
    each chunk.

    A layer is shifted, to 1/``subpixel`` of a pixel, and nothing else; with
    Registration and Feature ``allow`` names what else it may be: "rotation",
    "scale", "skew" (as the panel's ticks).

    ``reference`` can be another image of the same size, the average of
    another stack for instance: the layers are moved onto that. The shift is
    then measured on the edges in both, over the whole image, so that domains
    may be bright in one and dark in the other.

    A shift of more than ``largest`` pixels is an error (DriftTooLarge) and
    the stack stays as it is; without it the limit is the one beyond which the
    panel asks: a tenth of the image, eight pixels at least."""
    name = method_named(method)
    key = METHODS[name]
    layers = stack.n_images
    shape = stack.shape2d
    onto = None  # the image that is no layer of the stack
    if isinstance(reference, ImageStack):
        if reference.is_4d or reference.n_images != 1:
            raise ValueError("The reference is a layer's number or one image: of a stack, its average.")
        if reference.shape2d != shape:
            raise ValueError(
                f"The reference image has {reference.shape2d[1]} × {reference.shape2d[0]} pixels, "
                f"{stack.name} {shape[1]} × {shape[0]}."
            )
        onto, reference = np.asarray(reference.along(stack).data), 0
    reference = int(reference)
    if not -layers <= reference < layers:
        raise ValueError(f"There is no layer {reference}: {stack.name} has {layers} (0 to {layers - 1}).")
    reference %= layers
    allowed = {str(one).strip().casefold() for one in ([allow] if isinstance(allow, str) else allow)}
    if allowed - set(MOVEMENTS):
        raise ValueError(f"A layer may be allowed {', '.join(MOVEMENTS)}, not {', '.join(sorted(allowed - set(MOVEMENTS)))}.")
    if not 1 <= int(regions) <= MOST_REGIONS:
        raise ValueError(f"The number of regions is from 1 to {MOST_REGIONS}, not {regions}.")
    roi, whole_image = None, isinstance(region, str) and region.strip().casefold() == "all"
    if isinstance(region, str) and not whole_image:
        raise ValueError(f'The region is x, y, width and height in pixels, or "all", not {region!r}.')
    if region is not None and not whole_image:
        x, y, width, height = (int(value) for value in region)
        if width < 2 or height < 2 or x < 0 or y < 0 or x + width > shape[1] or y + height > shape[0]:
            raise ValueError(
                f"The region ({x}, {y}, {width}, {height}) is not inside the image of "
                f"{shape[1]} × {shape[0]} pixels: give x, y, width and height in pixels."
            )
        roi = normalize_alignment_roi((x, y, width, height), shape)
    nearest = moved_by_nearest_pixels(stack)  # no mean of two angles, or of two numbers of things
    options = {
        "reference_index": reference,
        "method": key,
        "upsample_factor": max(1, int(subpixel)),
        "interpolation_order": int(interpolation_order),
        "num_workers": min(available_worker_count(), max(1, layers - (1 if onto is None else 0))),
        "reference_mode": ALIGNMENT_REFERENCE_CUMULATIVE if step_by_step else ALIGNMENT_REFERENCE_GLOBAL,
    }
    registers = key in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE)
    turns = {f"allow_{name}": registers and not whole_pixels and name in allowed for name in MOVEMENTS}
    # (Two images are compared as a whole: with one pair that is more exact.)
    by_regions = roi is None and not whole_image and not registers and onto is None
    chunks = [stack.chunk(index) for index in range(stack.n_chunks)] if stack.is_4d else [stack]
    results: list = [None] * len(chunks)

    def measured(number: int, rois=None) -> tuple:
        """One chunk corrected, in ``rois`` where these are given."""
        chunk = chunks[number]

        def told(done: float, total: float) -> None:
            if progress is not None:
                progress(int(100 * (number + done / max(total, 1)) / len(chunks)), 100)

        return _corrected_chunk(
            chunk.data, onto, roi, int(regions) if by_regions else 0, {**options, **(turns if registers else {})},
            whole_pixels, nearest, told, rois=rois,
        )

    problems = {}
    for number in range(len(chunks)):
        try:
            results[number] = measured(number)
        except ValueError as error:
            if not stack.is_4d:
                raise
            problems[number] = error
    if len(problems) == len(chunks):
        raise ValueError(f"{stack.name}: {next(iter(problems.values()))}")
    for number in problems:  # a dark chunk: in the regions of another one, as Auto Drift; or not at all
        found = next(result[4] for result in results if result is not None)
        try:
            results[number] = measured(number, found)
        except ValueError:
            data = np.asarray(chunks[number].data)
            results[number] = (
                data.copy(), np.zeros((layers, 2)), np.stack([translation_transform_from_shift((0.0, 0.0))] * layers),
                [WARP_MODEL_TRANSLATION if layer == reference else WARP_MODEL_NOT_MEASURED for layer in range(layers)], found, {},
            )
    shifts = np.stack([result[1] for result in results]) if stack.is_4d else results[0][1]
    models = [result[3] for result in results] if stack.is_4d else results[0][3]
    _believed(shifts, shape, largest, stack.name)
    details = {
        "method": key,
        "source_shape": [int(size) for size in stack.data_array.shape],
        "reference_mode": options["reference_mode"],
        "reference_index": reference,
        **({} if onto is None else {"reference_index": 0, "reference": "another image", "measured_on": "edges"}),
        "roi_pixel": roi if results[0][4] is None else normalize_alignment_roi(results[0][4][0], shape),
        "rois_pixel": None if results[0][4] is None else [[int(value) for value in one] for one in results[0][4]],
        "auto_roi": by_regions,
        "auto_roi_count": int(regions),
        "auto_roi_details": results[0][5],
        **({"chunk_regions": [  # each chunk was measured in its own
            {"rois_pixel": [[int(value) for value in one] for one in result[4]], "auto_roi_details": result[5]}
            for result in results
        ]} if stack.is_4d and by_regions else {}),
        "upsample_factor": options["upsample_factor"],
        **turns,
        "num_workers": options["num_workers"],
        "interpolation_order": (
            0 if whole_pixels or nearest
            else 1 if registers
            else int(interpolation_order)
        ),
        "whole_pixels": bool(whole_pixels),
        "unaligned_layers": layers_where(models, lambda model: not drift_measured(model)),
    }
    by_phase = layers_where(models, drift_by_phase_correlation)
    if by_phase:
        details["layers_by_phase_correlation"] = by_phase
    uncertain = layers_where(models, drift_uncertain)
    if uncertain:
        details["uncertain_layers"] = uncertain
    data_array = stack.data_array
    attrs = dict(data_array.attrs)
    if stack.is_4d:
        details["chunks"] = "all"
        details["chunk_shifts_yx"] = [result[1].tolist() for result in results]
        for one in DRIFT_KEYS:  # no saved drift: a correction for each chunk
            attrs.pop(one, None)
        attrs["alignment_shifts"] = np.asarray(shifts)
        attrs["alignment_models"] = [list(chunk) for chunk in models]
        values = np.stack([result[0] for result in results])
    else:
        details["shifts_yx"] = np.asarray(shifts, dtype=np.float64).tolist()
        details["models"] = [str(model) for model in models]
        store_saved_drift(
            attrs, stack.data.shape, shifts, results[0][2], list(models),
            {name: details[name] for name in ("method", "reference_mode", "reference_index")},
        )
        if results[0][5] is not None and SAVED_DRIFT_CORRECTIONS_METADATA_KEY in attrs:
            attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY]["auto_roi"] = dict(results[0][5])
        values = np.asarray(results[0][0])
    moved = data_array.copy(data=values)
    moved.attrs = attrs
    return Corrected(
        ImageStack.from_xarray(moved, name=stack.name, source_path=stack.source_path), np.asarray(shifts), models, details,
    )


def _part_of(told, start: float, end: float):
    """The progress of a part of the work, from ``start`` to ``end`` of it."""
    return lambda done, total: told(start + (end - start) * done / max(total, 1), 1)


def _of_each(work, layers: Sequence, shape, told) -> list:
    """``work(layer)`` of all layers of this ``shape``, some side by side."""
    results = []
    with side_by_side(min(8, available_worker_count()), shape, copies=8) as threads:
        for result in threads.map(work, layers):
            results.append(result)
            told(len(results), len(layers))
    return results


def _corrected_chunk(data, onto, roi, regions: int, options: dict, whole_pixels: bool, angles: bool, told, rois=None):
    """(layers, shifts, matrices, models, regions, how they were found) of a
    3D stack: the steps of Auto Drift (measured in so many ``regions``) or
    Drift (0) and of pyathina.workers.AlignmentWorker. ``rois``: in these."""
    if onto is not None:
        # Another image can have its domains the other way round, bright where
        # these are dark: with the sample's own structure in both, Phase and
        # Correlation of the values went some pixels wrong. A border between
        # two domains is one in both images, so the shift is measured on the
        # edges, and the values are moved by it. The image comes before the
        # first layer, and is taken out again.
        some = [np.abs(image) if np.iscomplexobj(image) else image for image in (onto[0], *_a_few(data))]
        field = is_field_of_view(some[0], some[1:])
        smoothing = _edge_smoothing(onto[0], data, field, _part_of(told, 0, 0.3))
        edges = np.stack(_of_each(
            lambda image: edge_strength(image, smoothing, field), (*onto, *data), data.shape[1:], _part_of(told, 0.3, 0.4)
        ))
        _edges, shifts, transforms, models, rois, details = _corrected_chunk(
            edges, None, roi, regions, options, False, False, _part_of(told, 0.4, 0.9), rois
        )
        del _edges, edges
        shifts, transforms, models = shifts[1:], transforms[1:], models[1:]
        whole = None
        if whole_pixels:
            whole = whole_pixel_shifts_from_transforms(transforms)
            shifts = np.asarray(whole, dtype=np.float64)
            transforms = np.stack([translation_transform_from_shift(shift) for shift in whole])
        ranks = saved_drift_ranks({"method": options["method"]}, transforms, models)
        moved = np.stack(_of_each(
            lambda layer: _moved_layer(
                data[layer], transforms[layer], ranks[layer], None if whole is None else whole[layer],
                options["interpolation_order"], angles,
            ),
            range(len(data)), data.shape[1:], _part_of(told, 0.9, 1),
        ))
        return moved, shifts, transforms, models, rois, details
    details = None if rois is None else {}
    if regions and rois is None:
        rois, details = suggest_alignment_rois(
            np.abs(data) if np.iscomplexobj(data) else data,
            reference_index=options["reference_index"],
            roi_count=regions,
            progress_callback=_part_of(told, 0, 1 / 3),
        )
        told = _part_of(told, 1 / 3, 1)
    if rois is not None:
        roi = normalize_alignment_roi(rois[0], data.shape[1:])
    if rois is not None and len(rois) > 1:
        moved, shifts, transforms, models = align_stack_multi_roi_translation(
            data, rois, progress_callback=told, **options
        )
    else:
        moved, shifts, transforms, models = align_stack_to_reference(data, roi=roi, progress_callback=told, **options)
    if whole_pixels:
        moved = None  # its memory, before that of the other
        moved, shifts, transforms, models = whole_pixel_alignment(data, shifts, models=models)
    elif angles:
        moved = None
        moved = nearest_pixel_alignment(data, transforms)
    return moved, np.asarray(shifts), np.asarray(transforms), list(models), rois, details


def _a_few(data: np.ndarray) -> list[np.ndarray]:
    """Some layers from first to last."""
    return [data[index] for index in np.unique(np.linspace(0, len(data) - 1, 5).astype(int))]


def _edge_smoothing(onto: np.ndarray, data: np.ndarray, field: bool, told) -> float:
    """The smoothing (pixels) at which the edges of images give their shifts
    onto another image best, by a few of them: with more noise or wider
    borders a stronger one."""
    some = _a_few(data)
    best, least = EDGE_SMOOTHINGS[0], np.inf

    def error_of(image: np.ndarray) -> float:
        try:
            return min(measured_shift(prepared, edge_strength(image, smoothing, field)).error, 1.0)
        except ValueError:  # none that can be trusted
            return 2.0

    with side_by_side(available_worker_count(), onto.shape) as threads:
        for tried, smoothing in enumerate(EDGE_SMOOTHINGS):
            prepared = prepare_correlation_reference(edge_strength(onto, smoothing, field))
            errors = []
            for error in threads.map(error_of, some):
                errors.append(error)
                told(tried * len(some) + len(errors), len(EDGE_SMOOTHINGS) * len(some))
            error = float(np.mean(errors))
            if error < 0.8 * least:
                best, least = smoothing, error
    return best


def edge_strength(image, smoothing: float = EDGE_SMOOTHINGS[0], field: bool = True) -> np.ndarray:
    """How steep an image is in every pixel, after a little ``smoothing``,
    less the mean around it: high along every border, whichever side of it is
    bright. It fades to 0 towards pixels without a value and towards the dark
    surround of a round field of view, whose rim is no edge of the sample's
    and does not move with it (a plain mask is a rim itself); not ``field``:
    the dark surround is the ground of a bright sample."""
    values = np.asarray(np.abs(image) if np.iscomplexobj(image) else image, dtype=np.float32)
    known = np.isfinite(values)
    known[single_spikes(values)] = False
    known[single_columns(values.T)] = False
    known[:, single_columns(values)] = False

    def blurred(one: np.ndarray, sigma: float) -> np.ndarray:
        return cv2.GaussianBlur(one, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)

    smooth = blurred(np.where(known, values, np.float32(0)), smoothing)
    if not known.all():
        weight = blurred(known.astype(np.float32), smoothing)
        smooth /= np.maximum(weight, 1e-3)
        known = weight > 0.6  # single pixels without a value are filled
    strength = np.hypot(
        *(cv2.Sobel(smooth, cv2.CV_32F, dx, dy, ksize=3, borderType=cv2.BORDER_REFLECT) for dx, dy in ((0, 1), (1, 0)))
    )
    outside = ~known
    dark = dark_surroundings(np.where(known, smooth, np.float32(np.nan))) if field else None
    if dark is not None:
        outside = outside | in_pixels(dark, slice(0, values.shape[0]), slice(0, values.shape[1]))
    if outside.all():
        return np.zeros_like(strength)
    # Nothing right beside it: what is steep there is its own border.
    seen = distance_transform_edt(~outside) > 4 * smoothing if outside.any() else ~outside
    if not seen.any():
        return np.zeros_like(strength)
    weight, around = seen.astype(np.float32), _AROUND * smoothing
    strength = strength - blurred(strength * weight, around) / np.maximum(blurred(weight, around), 1e-3)
    return np.where(seen, strength, np.float32(np.nan))


def _believed(shifts, shape, largest: float | None, name: str) -> None:
    """Raise DriftTooLarge for shifts that are hardly drift."""
    if largest is None:
        suspect = implausible_shifts(shifts, shape)
        more = f"more than {implausible_limit_text(shape)}"
    else:
        values = np.asarray(shifts, dtype=np.float64)
        sizes = np.hypot(values[..., 0], values[..., 1])
        suspect = [
            (str(at[-1]) if len(at) == 1 else f"chunk {at[0]} layer {at[1]}", float(sizes[at]))
            for at in np.ndindex(sizes.shape) if sizes[at] > float(largest)
        ]
        more = f"more than the {float(largest):g} px allowed"
    if not suspect:
        return
    label, size = max(suspect, key=lambda one: one[1])
    more_layers = len(suspect) - 1
    others = f" and too much in {more_layers} other{'s' if more_layers > 1 else ''}" if more_layers else ""
    where = f"layer {label}" if label.isdigit() else label
    raise DriftTooLarge(
        f"{name}: the drift found looks wrong, {size:.3g} px in {where}{others} ({more}).",
        "The stack was left as it is. Another method, another reference layer or a region on a clear "
        "feature may help; largest=… (in pixels) allows more.",
    )
