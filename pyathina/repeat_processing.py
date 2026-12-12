"""Repeat Processing… (Image menu): the steps a dataset's history records,
made again on other datasets (the user's choice, 2026-12-11, of the
design review's suggestions).

A repeatable step calls the very function its menu command calls, with the
settings the history recorded: binning, resampling, Flip Stack, Rotate,
Rotate by FoVRot (each dataset's own), filters, Flatten background,
Threshold and Edges. Steps that depend on more than their settings (a drift
correction and its reference, fits, a region or the values of one dataset,
one part of complex values) are listed with why, and not repeated.

On 4D data each step runs on every chunk; a step made on the current layer
only acts on the same layer number. Complex datasets are not repeated on.
The record a repeat leaves is worked out on the dataset repeated on (its
sizes, layers, FoVRot), as its command would record it there. This module
has no Qt: the main window adds the results as new datasets
(app_repeat_processing), so the datasets chosen never change.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pyathina import complex_data
from pyathina import image_operations as ops
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack

# Keys of a history record that are not the step's settings.
RECORD_KEYS = frozenset({"operation", "function", "source", "chunks", "repeated_from"})

# Why steps athina records are not repeated (by the record's "operation").
NOT_REPEATED = {
    "drift_correction": "a drift correction depends on its reference and settings",
    "apply_saved_drift_corrections": "saved drift belongs to the dataset it was measured on",
    "set_dataset_scaling": "each dataset keeps its own scaling",
    "edit_data": "edits values of that dataset only",
    "equal_lateral_dimensions": "crops to the sizes of the datasets chosen then",
    "partition_region": "a region of that dataset's pixels",
    "partition_layer": "a region of that dataset's pixels",
    "partition_wave": "a region of that dataset's pixels",
    "save_current_view": "a region of that dataset's pixels",
    "robust_pca_background_extraction": "a fit: run it on each dataset",
    "particle_analysis": "an analysis: run it on each dataset",
    "xmld_map_fit": "a fit: run it on each dataset",
    "peak_fit_maps": "a fit: run it on each dataset",
    "reference_fit": "a fit: run it on each dataset",
    "xmcd_moment_maps": "made from spectra: run it on each dataset",
    "energy_calibration": "calibrates that dataset's energies",
    "unpack_to_source": "writes into other datasets",
    "combine_stacks": "made from several datasets",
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
        return f", layer {int(record.get('current_layer', 0))} only"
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
# others (filters, Flatten, Threshold, Edges) return the stack and keep the
# recorded settings.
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
    period = ops.angle_period(stack)
    if period is not None:  # a map of angles: circular means
        details.update({"mean": "circular", "angle_period": period})
    return result, details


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
    result = ops.rotate_stack(stack, angle, flip_y=flip_y)
    return result, {
        "angle_degrees_counterclockwise": angle,
        "vertical_flip": flip_y,
        "interpolation": ops.interpolation_for(stack),
        "outside_value": "NaN",
        "source_shape": _shape(stack),
        "result_shape": _shape(result),
    }


def _rotate_title(record: dict) -> str:
    flip = " after flipping top to bottom" if record.get("vertical_flip") else ""
    return f"Rotate {float(record['angle_degrees_counterclockwise']):g}°{flip}"


def _rotate_by_fovrot(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    if any(step.get("operation") == "rotate_image_from_metadata" for step in history(stack)):
        raise ValueError("it is rotated by its FoVRot already")
    rotated, applied = ops.rotate_image_from_metadata(stack)
    return rotated, {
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


def _filter(stack: ImageStack, record: dict) -> ImageStack:
    return ops.apply_image_filter(
        stack,
        method=str(record["method"]),
        size=int(record["matrix_size"]),
        passes=int(record["passes"]),
        sigma=float(record.get("sigma", 1.0)),
        **_layer_settings(record),
    )


def _filter_title(record: dict) -> str:
    passes = int(record["passes"])
    return (
        f"{str(record['method']).capitalize()} filter, {int(record['matrix_size'])} px, "
        f"{passes} pass{'es' if passes != 1 else ''}{_layers(record)}"
    )


def _flatten(stack: ImageStack, record: dict) -> ImageStack:
    return ops.remove_background_by_flattening(
        stack,
        size=int(record["array_size"]),
        passes=int(record["passes"]),
        method=str(record["method"]),
        kind=str(record.get("kind", "additive")),
        **_layer_settings(record),
    )


def _flatten_title(record: dict) -> str:
    divided = ", divided" if record.get("kind") == "multiplicative" else ""
    return f"Flatten background ({record['method']}, {int(record['array_size'])} px{divided}){_layers(record)}"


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


@dataclass(frozen=True)
class _Repeat:
    run: Callable[[ImageStack, dict], object]
    title: Callable[[dict], str]
    layered: bool = False  # may act on one layer only
    records: bool = False  # run returns (stack, its record's settings)


REPEATS: dict[str, _Repeat] = {
    "image_binning": _Repeat(_binning, _binning_title, records=True),
    "image_resampling": _Repeat(_resampling, _resampling_title, records=True),
    "flip_stack": _Repeat(_flip, lambda record: "Flip stack (reverse the layer order)", records=True),
    "rotate_image": _Repeat(_rotate, _rotate_title, records=True),
    "rotate_image_from_metadata": _Repeat(
        _rotate_by_fovrot, lambda record: "Rotate by FoVRot (each dataset's own)", records=True
    ),
    "apply_image_filter": _Repeat(_filter, _filter_title, layered=True),
    "remove_background_by_flattening": _Repeat(_flatten, _flatten_title, layered=True),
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
    for index, record in enumerate(history(stack)):
        operation = str(record.get("operation", ""))
        repeat = REPEATS.get(operation)
        reason = ""
        if "complex_part" in record:
            reason = "made on one part of complex values"
        elif repeat is None:
            reason = NOT_REPEATED.get(operation, DEFAULT_REASON)
        elif (
            operation == "image_resampling"
            and "requested_interpolation" not in record
            and ops.is_angle_map(stack)
        ):
            # Recorded before the method chosen was: a map of angles gets
            # nearest pixels, whatever was chosen.
            reason = "made on a map of angles; the method chosen was not recorded"
        try:
            title = repeat.title(record) if repeat is not None else _plain_title(record)
        except (KeyError, TypeError, ValueError):
            title, reason = _plain_title(record), reason or "its record is incomplete"
        steps.append(Step(index, record, title, reason))
    return steps


def run_step(stack: ImageStack, record: dict) -> tuple[ImageStack, dict]:
    """``stack`` with one recorded step made again (every chunk of 4D data),
    and the settings its record keeps there; ValueError says why it cannot
    be."""
    repeat = REPEATS.get(str(record.get("operation", "")))
    if repeat is None or "complex_part" in record:
        raise ValueError("This step cannot be repeated.")
    if complex_data.is_complex(stack.data):
        raise ValueError("complex values are not repeated on")
    if repeat.layered and record.get("apply_to") == "current_layer":
        layer = int(record.get("current_layer", 0))
        if not 0 <= layer < stack.n_images:
            raise ValueError(f"it has no layer {layer} (the step acts on that layer only)")

    details: list[dict] = []

    def one(chunk: ImageStack) -> ImageStack:
        try:
            made = repeat.run(chunk, record)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"the step's record is incomplete ({exc})") from None
        result, settings = made if repeat.records else (made, settings_of(record))
        if not details:  # the first chunk's (4D: the sizes are put right below)
            details.append(dict(settings))
        return result

    result = stack.map_chunks(one) if stack.is_4d else one(stack)
    settings = details[0]
    for key, value in (("source_shape", stack), ("target_shape", result), ("result_shape", result)):
        if key in settings:
            settings[key] = _shape(value)
    return result, settings
