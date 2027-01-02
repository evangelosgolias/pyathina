"""Repeat Processing… (Image menu): the steps a dataset's history records,
made again on other datasets (the user's choice, 2026-12-11, of the
design review's suggestions).

A repeatable step calls the very function its menu command calls, with the
settings the history recorded: binning, resampling, Flip Stack, Rotate,
Rotate by FoVRot (each dataset's own), filters, Flatten background,
Threshold, Edges, and on complex values extracting a part, Remove phase ramp
(fitted anew on each dataset) and the tools run on the part a window showed.
Steps that depend on more than their settings (a drift correction and its
reference, fits, a region or the values of one dataset) are listed with
why, and not repeated.

Each step takes real or complex values, or both (binning, flip, rotations,
resampling, linear filters), and leaves real or complex ones: :func:`start_values` says
what the steps chosen start from, :func:`misfit` which of them does not
take what the ones before it leave.

On 4D data each step runs on every chunk; a step made on the current layer
only acts on the same layer number. The record a repeat leaves is worked
out on the dataset repeated on (its sizes, layers, FoVRot, fits), as its
command would record it there. This module
has no Qt: the main window adds the results as new datasets
(app_repeat_processing), so the datasets chosen never change.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pyathina import complex_data
from pyathina import image_operations as ops
from pyathina.image_frame import (
    _after,
    _runs_backwards,
    _turned_the_other_way,
    Frame,
    Image,
    image_frame,
    LAB_FLIP,
    LAB_TURN,
    TURNED_AS_SEEN,
)
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack

# Keys of a history record that are not the step's settings.
RECORD_KEYS = frozenset({"operation", "function", "source", "chunks", "repeated_from"})

# Why steps athina records are not repeated (by the record's "operation").
NOT_REPEATED = {
    "drift_correction": "a drift correction depends on its reference and settings",
    "apply_saved_drift_corrections": "saved drift belongs to the dataset it was measured on",
    "set_dataset_scaling": "each dataset keeps its own scaling",
    "set_value_units": "each dataset keeps its own units",
    "edit_data": "edits values of that dataset only",
    "equal_lateral_dimensions": "crops to the sizes of the datasets chosen then",
    "partition_region": "a region of that dataset's pixels",
    "partition_layer": "a region of that dataset's pixels",
    "partition_wave": "a region of that dataset's pixels",
    "slice": "a slice chosen in that dataset",
    "save_current_view": "a region of that dataset's pixels",
    "robust_pca_background_extraction": "a fit: run it on each dataset",
    "particle_analysis": "an analysis: run it on each dataset",
    "xmld_map_fit": "a fit: run it on each dataset",
    "magnetization_map": "a fit: run it on each dataset",
    "peak_fit_maps": "a fit: run it on each dataset",
    "reference_fit": "a fit: run it on each dataset",
    "xmcd_moment_maps": "made from spectra: run it on each dataset",
    "energy_calibration": "calibrates that dataset's energies",
    "unpack_to_source": "writes into other datasets",
    "combine_stacks": "made from several datasets",
    "make_stack": "made from several datasets",
    "stitch_images": "made from several images: Same places for, in Stitch Images, makes another set",
    "combine_as_complex": "made from several datasets",
}
DEFAULT_REASON = "this step cannot be repeated yet"


@dataclass(frozen=True)
class Step:
    """One step of a dataset's history, as Repeat Processing lists it."""

    index: int  # in the history
    record: dict
    title: str
    reason: str = ""  # why it is not repeated; "" when it is
    takes: str = "real"  # "real" or "complex" values, or "any"
    leaves: str = "real"  # or "complex", or "same" as it takes

    @property
    def repeatable(self) -> bool:
        return not self.reason

    @property
    def one_layer(self) -> bool:
        """Made on one layer (a number), not on all."""
        return self.record.get("apply_to") == "current_layer"


def history(stack: ImageStack) -> list[dict]:
    """The operations a stack's history records, oldest first."""
    records = stack.data_array.attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    if isinstance(records, dict):
        records = [records]
    return [record for record in records if isinstance(record, dict)] if isinstance(records, list) else []


def settings_of(record: dict) -> dict:
    """The settings a record keeps (what a repeat records again)."""
    return {key: value for key, value in record.items() if key not in RECORD_KEYS}


def _layers(record: dict) -> str:
    if record.get("apply_to") == "current_layer":
        if "current_layer" not in record:
            return ", one layer only"
        return f", layer {int(record['current_layer'])} only"
    return ""


def _layer_settings(record: dict) -> dict:
    return {
        "apply_all_layers": record.get("apply_to", "all_layers") != "current_layer",
        "current_index": int(record.get("current_layer", 0)),
    }


def _shape(stack: ImageStack) -> list[int]:
    return [int(value) for value in stack.data.shape]


def _step_size(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(np.diff(values))) if values.size > 1 else 1.0


# --------------------------------------------------------- one per command
# The steps whose record depends on the data return the new stack and the
# settings their record keeps there, as the command records them; the
# others (Threshold, Edges) return the stack and keep the recorded settings.
def _binning(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    factors = record["factors"]
    z, y, x = int(factors.get("z", 1)), int(factors["y"]), int(factors["x"])
    result = ops.bin_stack(stack, (z, y, x), source_name=stack.name)
    details = {
        "factors": {"x": x, "y": y, "z": z},
        "source_shape": _shape(stack),
        "target_shape": _shape(result),
        # The layers, rows and columns binned (of each chunk).
        "trimmed_shape": [n * f for n, f in zip(_shape(result)[-3:], (z, y, x))],
    }
    return result, {**details, **ops.circular_mean_record(stack)}


def _binning_title(record: dict) -> str:
    factors = record["factors"]
    layers = f", ×{int(factors['z'])} layers" if int(factors.get("z", 1)) > 1 else ""
    return f"Binning ×{int(factors['x'])} (x), ×{int(factors['y'])} (y){layers}"


def _resampling_method(record: dict) -> str:
    """The method chosen (a map of angles records nearest, what it got)."""
    return str(record.get("requested_interpolation", record.get("interpolation", "linear")))


def _resampling(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    # The same factor on each axis: the recorded size on a dataset of the
    # recorded size, in proportion on another.
    source = [int(value) for value in record["source_shape"]][-3:]
    target = [int(value) for value in record["target_shape"]][-3:]
    shape = stack.data.shape[-3:]
    size = tuple(
        max(1, int(round(now * wanted / was))) if was else now
        for now, was, wanted in zip(shape, source, target)
    )
    method = _resampling_method(record)
    result = ops.resample_stack(stack, size, method=method, source_name=stack.name)
    return result, {
        "interpolation": ops.interpolation_for(stack, method),
        "requested_interpolation": method,
        "source_shape": _shape(stack),
        "target_shape": _shape(result),
    }


def _resampling_title(record: dict) -> str:
    source = [int(value) for value in record["source_shape"]][-2:]
    target = [int(value) for value in record["target_shape"]][-2:]
    y, x = (f"{wanted / was:g}" if was else "1" for was, wanted in zip(source, target))
    scale = f"×{x}" if x == y else f"×{x} (x), ×{y} (y)"
    return f"Resampling {scale} ({_resampling_method(record)})"


def _flip(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    count = stack.n_images
    if count < 2:  # as the command, which refuses it
        raise ValueError("it has one layer: nothing to flip")
    result = ops.reverse_stack(stack, source_name=stack.name)
    return result, {
        "source_layers": list(range(count)),
        "result_layers": list(range(count - 1, -1, -1)),
    }


def _rotate(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    # As the command: Rotate image… takes the default interpolation.
    angle = float(record["angle_degrees_counterclockwise"])
    flip_y = bool(record.get("vertical_flip", False))
    flip_x = bool(record.get("horizontal_flip", False))
    result = ops.rotate_stack(stack, angle, flip_y=flip_y, flip_x=flip_x)
    return result, {
        TURNED_AS_SEEN: True,
        "angle_degrees_counterclockwise": angle,
        "vertical_flip": flip_y,
        **({"horizontal_flip": flip_x} if "horizontal_flip" in record else {}),
        "interpolation": ops.interpolation_for(stack),
        "outside_value": "NaN",
        "source_shape": _shape(stack),
        "result_shape": _shape(result),
    }


def _may_turn_round(record: dict, backwards: tuple[bool, bool]) -> bool:
    """Whether a step may have made the x or the y axis run the other way."""
    scaling = record.get("operation") in ("set_dataset_scaling", "console") or "interface" in record
    return scaling and _after(Image(Frame(), 0.0), record, backwards) != Frame()


def _as_seen(record: dict) -> dict:
    """The step of an older athina that turned the image the other way than
    typed (steps_of tells which), as the window showed it: that turn was
    looked at, and is the one to make again."""
    typed = float(record["angle_degrees_counterclockwise"])
    if typed % 180.0 == 0.0:  # either way
        return record
    return dict(record, angle_degrees_counterclockwise=-typed, typed_degrees=typed, **{TURNED_AS_SEEN: True})


def _rotate_title(record: dict) -> str:
    flips = [
        text
        for key, text in (("vertical_flip", "top to bottom"), ("horizontal_flip", "left to right"))
        if record.get(key)
    ]
    flip = f" after flipping {' and '.join(flips)}" if flips else ""
    typed = f", as seen (typed as {record['typed_degrees']:g}° in an older athina)" if "typed_degrees" in record else ""
    return f"Rotate {float(record['angle_degrees_counterclockwise']):g}°{flip}{typed}"


def _rotate_by_fovrot(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    rotated, applied = ops.rotate_image_from_metadata(stack)
    return rotated, {
        TURNED_AS_SEEN: True,
        "metadata_key": "FoVRot / FOV Rotation",
        "metadata_rotation_degrees": -applied,
        "applied_rotation_degrees": applied,
        "vertical_flip": True,
        "interpolation": ops.interpolation_for(stack),
        "source_shape": _shape(stack),
        "result_shape": _shape(rotated),
        "source_axis_steps": {"x": _step_size(stack.x_coords), "y": _step_size(stack.y_coords)},
        "result_axis_steps": {"x": _step_size(rotated.x_coords), "y": _step_size(rotated.y_coords)},
    }


def _by_sigma(record: dict) -> bool:
    """Whether a filter step is a Gaussian of athina until 1.14.1: sigma wide
    at any matrix size, and recorded so. Its width follows from the size
    since, also where Repeat Processing until 1.50 made such a step again
    and kept the sigma in the record."""
    return record.get("method") == "gaussian" and "sigma" in record and (
        "repeated_from" not in record or bool(record.get("gaussian_by_sigma"))
    )


def _filter(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    method = str(record["method"])
    result = ops.apply_image_filter(
        stack,
        method=method,
        size=int(record["matrix_size"]),
        passes=int(record["passes"]),
        sigma=float(record.get("sigma", 1.0)),
        gaussian_by_sigma=_by_sigma(record),
        **_layer_settings(record),
    )
    details = {
        key: value for key, value in settings_of(record).items() if key not in ("mean", "angle_period")
    }
    if method in ops.AVERAGING_IMAGE_FILTERS:  # of a map of angles: circular means
        details.update(ops.circular_mean_record(stack))
    if _by_sigma(record):
        details["gaussian_by_sigma"] = True
    return result, details


def _filter_title(record: dict) -> str:
    passes = int(record["passes"])
    sigma = f", sigma {float(record['sigma']):g} px" if _by_sigma(record) else ""
    return (
        f"{str(record['method']).capitalize()} filter, {int(record['matrix_size'])} px, "
        f"{passes} pass{'es' if passes != 1 else ''}{sigma}{_layers(record)}"
    )


def _flatten(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    kind = str(record.get("kind", "additive"))
    result = ops.remove_background_by_flattening(
        stack,
        size=int(record["array_size"]),
        passes=int(record["passes"]),
        method=str(record["method"]),
        kind=kind,
        **_layer_settings(record),
    )
    return result, {**settings_of(record), "kind": kind}


def _flatten_title(record: dict) -> str:
    more = ", divided" if record.get("kind") == "multiplicative" else ""
    if record["method"] == "gaussian" and "kind" not in record:
        # Until 1.26, without the kind. Until 1.14.1 the Gaussian was about
        # half as wide, and nothing tells those records from the others.
        more = "; made by an older athina, the width may differ"
    return f"Flatten background ({record['method']}, {int(record['array_size'])} px{more}){_layers(record)}"


def _threshold(stack: ImageStack, record: dict) -> ImageStack:
    return ops.threshold_image_stack(
        stack,
        method=str(record["method"]),
        threshold=float(record.get("threshold", 0.0)),
        polarity=str(record.get("polarity", "bright")),
        output=str(record.get("output", "binary")),
        **_layer_settings(record),
    )


def _threshold_title(record: dict) -> str:
    return f"Threshold ({record['method']}, {record.get('polarity', 'bright')}){_layers(record)}"


def _edges(stack: ImageStack, record: dict) -> ImageStack:
    thresholds = record.get("thresholds") or {}
    return ops.detect_image_edges(
        stack,
        method=str(record["method"]),
        size=int(record.get("matrix_size", 3)),
        passes=int(record.get("passes", 1)),
        threshold_low=float(thresholds.get("low", 50.0)),
        threshold_high=float(thresholds.get("high", 150.0)),
        **_layer_settings(record),
    )


def _part(record: dict) -> complex_data.ShownPart:
    """The part of complex values a record names (extracted, or shown when
    a tool ran on it)."""
    return complex_data.ShownPart(
        str(record["part"]),
        degrees=record.get("phase_units") == complex_data.phase_units(True),
        unwrap=bool(record.get("unwrapped", False)),
    )


def _extract(stack: ImageStack, record: dict) -> ImageStack:
    part = _part(record)
    return complex_data.extract_stack(
        stack, part.part, degrees=part.degrees, unwrap=part.unwrap, source_name=stack.name
    )


def _remove_phase_ramp(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    """Each layer's own fit, as the command makes it (no region: see
    :func:`steps_of`)."""
    result, fits = complex_data.remove_phase_ramp_stack(
        stack,
        plane=record["removed"] == "ramp and offset",
        weighted=bool(record["weighted_by_magnitude"]),
        region=None,
        **_layer_settings(record),
    )
    return result, dict(settings_of(record), fits=fits)


def _remove_phase_ramp_title(record: dict) -> str:
    what = "phase ramp" if record["removed"] == "ramp and offset" else "phase offset"
    weighted = ", weighted" if record.get("weighted_by_magnitude") else ""
    return f"Remove {what} (each dataset's own fit{weighted}){_layers(record)}"


@dataclass(frozen=True)
class _Repeat:
    run: Callable[[ImageStack, dict], object]
    title: Callable[[dict], str]
    layered: bool = False  # may act on one layer only
    records: bool = False  # run returns (stack, its record's settings)
    takes: str = "real"  # see Step
    leaves: str = "real"


REPEATS: dict[str, _Repeat] = {
    "image_binning": _Repeat(_binning, _binning_title, records=True, takes="any", leaves="same"),
    "image_resampling": _Repeat(
        _resampling, _resampling_title, records=True, takes="any", leaves="same"
    ),
    "flip_stack": _Repeat(
        _flip, lambda record: "Flip stack (reverse the layer order)",
        records=True, takes="any", leaves="same",
    ),
    "rotate_image": _Repeat(_rotate, _rotate_title, records=True, takes="any", leaves="same"),
    "rotate_image_from_metadata": _Repeat(
        _rotate_by_fovrot, lambda record: "Rotate by FoVRot (each dataset's own)",
        records=True, takes="any", leaves="same",
    ),
    "extract_complex_part": _Repeat(
        _extract, lambda record: f"Extract {_part(record).text()}", takes="complex", leaves="real"
    ),
    "remove_phase_ramp": _Repeat(
        _remove_phase_ramp, _remove_phase_ramp_title, layered=True, records=True,
        takes="complex", leaves="complex",
    ),
    "apply_image_filter": _Repeat(_filter, _filter_title, layered=True, records=True),
    "remove_background_by_flattening": _Repeat(_flatten, _flatten_title, layered=True, records=True),
    "threshold_image": _Repeat(_threshold, _threshold_title, layered=True),
    "detect_image_edges": _Repeat(
        _edges, lambda record: f"Edges ({record['method']}){_layers(record)}", layered=True
    ),
}


def _plain_title(record: dict) -> str:
    name = str(record.get("operation") or record.get("function") or "step")
    return name.replace("_", " ").capitalize()


def steps_of(stack: ImageStack) -> list[Step]:
    """Every step of a stack's history, each with whether it is repeated."""
    steps = []
    backwards = _runs_backwards(stack.x_coords), _runs_backwards(stack.y_coords)
    records = history(stack)
    for index, record in enumerate(records):
        record = _with_layer(record)
        operation = str(record.get("operation", ""))
        repeat = REPEATS.get(operation)
        takes, leaves = _values(record, repeat)
        reason = ""
        if repeat is None:
            reason = NOT_REPEATED.get(operation, DEFAULT_REASON)
        elif record.get("made_for") in (LAB_TURN, LAB_FLIP):
            reason = "Fit XMLD map turns each stack itself, by its own FoVRot"
        elif operation == "remove_phase_ramp" and isinstance(record.get("fit_region_px"), (list, tuple)):
            reason = "fitted in a region of that dataset's pixels"
        elif record.get("apply_to") == "current_layer" and "current_layer" not in record:
            reason = "made on one layer, which was not recorded"
        elif (
            operation == "image_resampling"
            and "requested_interpolation" not in record
            and str(record.get("interpolation", "")) == "nearest"
        ):
            # Recorded before the method chosen was: a map of angles got
            # nearest pixels, whatever was chosen, and what the dataset was
            # at that step is not known (its units may have changed since).
            reason = (
                "recorded by an older athina as nearest pixels, which maps of "
                "angles got whatever method was chosen"
            )
        elif operation == "rotate_image_from_metadata" and _turned_the_other_way(record, backwards):
            # Made again rightly it would not match this one, and as it was
            # made neither would show the lab.
            reason = (
                "an older athina turned this image the wrong way, as one of its axes "
                "runs backwards; start again from its backup or file"
            )
        try:
            if not reason and operation == "rotate_image" and _turned_the_other_way(record, backwards):
                # By the axes of now: not when they may have been others then.
                if not any(_may_turn_round(later, backwards) for later in records[index + 1:]):
                    record = _as_seen(record)
            title = repeat.title(record) if repeat is not None else _plain_title(record)
            if "complex_part" in record:
                title = f"{title}, on the {_part(record['complex_part']).text()}"
        except (KeyError, TypeError, ValueError):
            title, reason = _plain_title(record), reason or "its record is incomplete"
        steps.append(Step(index, record, title, reason, takes, leaves))
    return steps


def check_target(stack: ImageStack, records: list[dict]) -> None:
    """ValueError when ``stack``, before anything is repeated on it, rules
    the steps ``records`` out: turned to the lab already, Rotate by FoVRot
    would turn it back to the camera's side."""
    rotation = "rotate_image_from_metadata"
    if any(record.get("operation") == rotation for record in records):
        frame = image_frame(stack)
        if frame is None:  # not known how it lies: as until 1.33
            turned = any(record.get("operation") == rotation for record in history(stack))
        else:
            turned = not frame.mirrored
        if turned:
            raise ValueError("it was turned already")


def _with_layer(record: dict) -> dict:
    """``record``, with the layer Remove phase ramp was run on when only its
    fit names it (records of athina 1.32 and before)."""
    if record.get("operation") != "remove_phase_ramp" or "current_layer" in record:
        return record
    if record.get("apply_to") != "current_layer":
        return record
    fits = record.get("fits")
    while isinstance(fits, (list, tuple)) and fits:  # 4D data: a list per chunk
        fits = fits[0]
    if isinstance(fits, dict) and "layer" in fits:
        return dict(record, current_layer=int(fits["layer"]))
    return record


def _values(record: dict, repeat: _Repeat | None) -> tuple[str, str]:
    """What a step takes and leaves (Step.takes, Step.leaves): a tool run on
    the part of complex values a window showed takes complex values and
    leaves that part processed; a linear filter without such a part takes
    both, as its command, which filters complex values in place."""
    if "complex_part" in record:
        return "complex", "real"
    if record.get("operation") == "apply_image_filter" and record.get("method") in ops.LINEAR_IMAGE_FILTERS:
        return "any", "same"
    if repeat is None:
        return "any", "same"
    return repeat.takes, repeat.leaves


def start_values(steps: list[Step]) -> str:
    """What values ``steps``, made in order, start from: "real", "complex",
    or "any" when each of them takes both."""
    return next((step.takes for step in steps if step.takes != "any"), "any")


def misfit(steps: list[Step]) -> tuple[Step, str] | None:
    """The first of ``steps``, made in order, that does not take the values
    the ones before it leave, and what those are; None when all fit."""
    values = "any"
    for step in steps:
        if step.takes != "any":
            if values not in ("any", step.takes):
                return step, values
            values = step.takes
        if step.leaves != "same":
            values = step.leaves
    return None


def fitting(steps: list[Step]) -> list[Step]:
    """``steps`` without those before the last misfit: what can be repeated
    as the history has it (a dataset made from two others, then worked on,
    is repeated from there)."""
    while (found := misfit(steps)) is not None:
        steps = steps[steps.index(found[0]):]
    return steps


def run_step(
    stack: ImageStack, record: dict, *, after_chunk: Callable[[int, int], None] | None = None
) -> tuple[ImageStack, dict]:
    """``stack`` with one recorded step made again (every chunk of 4D data),
    and the settings its record keeps there; ValueError says why it cannot
    be. ``after_chunk(done, total)`` follows each chunk of 4D data and may
    raise to stop."""
    repeat = REPEATS.get(str(record.get("operation", "")))
    if repeat is None:
        raise ValueError("This step cannot be repeated.")
    takes, _leaves = _values(record, repeat)
    is_complex = complex_data.is_complex(stack.data)
    if takes == "complex" and not is_complex:
        raise ValueError("it does not hold complex values")
    if takes == "real" and is_complex:
        raise ValueError("it holds complex values: extract a part first")
    part = _part(record["complex_part"]) if "complex_part" in record else None
    if repeat.layered and record.get("apply_to") == "current_layer":
        layer = int(record.get("current_layer", 0))
        if not 0 <= layer < stack.n_images:
            raise ValueError(f"it has no layer {layer} (the step acts on that layer only)")

    if record.get("operation") == "rotate_image_from_metadata":
        ops.fov_rotation_from_metadata(stack)  # one for all its chunks, or a ValueError

    details: list[dict] = []

    def one(chunk: ImageStack) -> ImageStack:
        try:
            made = repeat.run(chunk if part is None else part.stack(chunk), record)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"the step's record is incomplete ({exc})") from None
        result, settings = made if repeat.records else (made, settings_of(record))
        details.append(dict(settings))
        return result

    result = stack.map_chunks(one, progress=after_chunk) if stack.is_4d else one(stack)
    if result.is_4d and record.get("operation") == "extract_complex_part" and _part(record).unwrap:
        complex_data.join_turns(result.data, stack.data, degrees=_part(record).degrees)
    # The first chunk's (4D: the sizes are put right below); fits are each
    # chunk's own, in the order of the chunks, as the command records them.
    settings = details[0]
    if "fits" in settings and len(details) > 1:
        settings["fits"] = [each["fits"] for each in details]
    for key, value in (("source_shape", stack), ("target_shape", result), ("result_shape", result)):
        if key in settings:
            settings[key] = _shape(value)
    return result, settings
