"""Sets of spectra: groups of 1D datasets that Peak fitting, the sum rules
and the 1D operations step through and run on all at once.

Two kinds are found in the Data Browser:

* the areas of one image: its Z profiles saved from an area (rectangle,
  ellipse, circle, polygon or point), as they were saved (not the results
  of operations on them);
* the spectra of one folder: the 1D datasets directly in it, without line
  profiles and the curves that Save fit and the sum rules made.

A set needs at least two spectra; its spectra are in name order (ROI 2
before ROI 10).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import xarray as xr

from pyathina import peak_fit as pf
from pyathina.analysis import (
    PROFILE_OPERATION_METADATA_KEY,
    history_in,
    recorded_angle_period,
    stored_analysis_metadata,
)
from pyathina.console_lines import calculates_nothing, operation_key
from pyathina.experiment import ROOT_FOLDER_ID, Experiment, ExperimentItem
from pyathina.scan_patterns import name_order
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    append_operation_name,
)

# The geometry types of an area (a Z profile's region; not a line).
AREA_TYPES = frozenset(
    {"rectangular_roi", "rectangle", "circle", "ellipse", "polygon", "point"}
)
# Results that are not spectra of their own: fit curves, sum-rule curves.
RESULT_OPERATIONS = frozenset({"peak_fit", "xmcd_sum_rules"})
SET_HINT = (
    "A set: two or more Z profiles saved from areas of one image, or two or "
    "more spectra in one folder of the Data Browser"
)


@dataclass(frozen=True)
class SpectrumSet:
    """A group of spectra: ``members`` are dataset ids, in order."""

    key: str  # "areas:<image id>" or "folder:<folder id>"
    name: str  # "Fe_L23 · 6 areas"
    members: tuple[str, ...]
    names: tuple[str, ...]  # the members' names
    kind: str  # "areas" or "folder"
    source_id: str  # the image or the folder

    def __len__(self) -> int:
        return len(self.members)

    def index(self, item_id: str | None) -> int:
        """The position of a dataset in the set; −1 when it is not in it."""
        try:
            return self.members.index(str(item_id))
        except ValueError:
            return -1

    def name_of(self, item_id: str | None) -> str:
        index = self.index(item_id)
        return self.names[index] if index >= 0 else ""


@dataclass
class SetSpectrum:
    """One spectrum of a set, as a tool needs it."""

    item_id: str
    name: str
    x: np.ndarray
    y: np.ndarray
    x_label: str = "Energy"
    y_label: str = "Signal"
    photon_energy: float | None = None
    # Whether its dataset holds other values by now.
    changed: Callable[[], bool] | None = None
    # Whether its energies were given another scale by now.
    rescaled: Callable[[], bool] | None = None


def in_name_order(items: Iterable[ExperimentItem]) -> list[ExperimentItem]:
    """Datasets in the order of their names: ROI 2 before ROI 10."""
    items = list(items)
    order = name_order(item.name for item in items)
    return sorted(items, key=lambda item: order[item.name])


def profile_operation(item: ExperimentItem) -> dict | None:
    """The 1D operation that made a dataset (its record), None for a
    profile as it was saved or loaded."""
    if item.profile is None:
        return None
    metadata = stored_analysis_metadata(item)
    if isinstance(metadata, dict):
        parameters = metadata.get("parameters")
        operation = (
            parameters.get("profile_operation") if isinstance(parameters, dict) else None
        )
    else:
        operation = item.profile.attrs.get(PROFILE_OPERATION_METADATA_KEY)
    return operation if isinstance(operation, dict) else None


def _console_steps(item: ExperimentItem) -> list[dict]:
    records = item.profile.attrs.get(IMAGE_OPERATIONS_METADATA_KEY)
    records = records if isinstance(records, (list, tuple)) else [records]
    return [record for record in records if isinstance(record, dict) and operation_key(record) == "console"]


def with_step_named(profile: xr.DataArray, source: ExperimentItem, operation: dict) -> None:
    """The names of the steps of ``source`` and of the 1D ``operation`` in the
    metadata of its result ``profile``, which keeps only the last operation:
    they tell when that one was done (:func:`curve_steps`)."""
    key = LIST_OF_OPERATIONS_METADATA_KEY
    names = {key: source.profile.attrs[key]} if key in source.profile.attrs else {}
    if name := operation.get("operation"):
        names = append_operation_name(names, str(name))
    profile.attrs = {**profile.attrs, **names}


def curve_steps(item: ExperimentItem) -> list[dict]:
    """What was done to a curve, oldest first: the steps recorded with their
    settings, the 1D operation that made it, and by its name alone each of the
    others (a new scaling, a calibration, typed values)."""
    records, operation = history_in(item.profile.attrs), profile_operation(item)
    names = item.profile.attrs.get(LIST_OF_OPERATIONS_METADATA_KEY, [])
    names = [names] if isinstance(names, str) else list(names) if isinstance(names, (list, tuple)) else []

    def is_of(record: dict | None, name: str) -> bool:
        return record is not None and name in (record.get("operation"), record.get("function"))

    steps = []
    # From the last one back: a result can have the names alone of what was done before it.
    for name in reversed(names):
        while records and not any(is_of(records[-1], one) for one in names):
            steps.insert(0, records.pop())
        if is_of(operation, name):
            steps.insert(0, operation)
            operation = None
        else:
            steps.insert(0, records.pop() if records and is_of(records[-1], name) else {"operation": name})
    steps = [*records, *steps]
    if operation is not None:  # not named, as before 1.71.1
        if stored_analysis_metadata(item) is not None:
            place = 0  # what it made of a measured profile had none of the steps before it
        else:  # after as many lines of the console as were there
            lines = [index for index, step in enumerate(steps) if operation_key(step) == "console"]
            before = operation.get("console_steps_before")  # (a number, as quantity_known asks)
            place = [*lines, len(steps)][min(max(before, 0) if isinstance(before, int) else 0, len(lines))]
        steps.insert(place, operation)
    return steps


def quantity_known(item: ExperimentItem) -> bool:
    """Whether a curve still is what its data say. The difference or the ratio
    of two spectra (an expression, a line in the console) has the name and the
    unit of the first one, and nobody knows what it is."""
    if item.profile is None:
        return False
    steps, operation = _console_steps(item), profile_operation(item)
    if operation is not None:
        before = operation.get("console_steps_before")
        steps = steps[before if isinstance(before, int) else 0 :]
    if not all(map(calculates_nothing, steps)):
        return False
    if operation is None:
        return True
    name = operation.get("operation")
    # (The sum rules give their curves names of their own.)
    return name == "xmcd_sum_rules" or name != "expression" and operation.get("quantity_known") is not False


def curve_angle_period(item: ExperimentItem | None) -> float | None:
    """The period of the angles a saved curve holds, by its record
    (analysis.recorded_angle_period); None for other values, and once a line of
    the console has calculated with them: the cosine of a phase stays within
    one turn, and its means are ordinary ones."""
    if item is None or item.profile is None or not quantity_known(item):
        return None
    return recorded_angle_period(stored_analysis_metadata(item))


def with_quantity(operation: dict, source: ExperimentItem) -> dict:
    """The record of a 1D operation on ``source``, with what
    :func:`quantity_known` has to know of that one: the result keeps only its
    last operation."""
    known, steps = quantity_known(source), len(_console_steps(source))
    return {
        **operation, **({} if known else {"quantity_known": False}), **({"console_steps_before": steps} if steps else {}),
    }


def is_result_curve(item: ExperimentItem) -> bool:
    """A curve of a peak fit or of the sum rules (not a spectrum)."""
    operation = profile_operation(item)
    if operation is None:
        return False
    return (
        str(operation.get("operation", "")) in RESULT_OPERATIONS
        or pf.PEAK_FIT_METADATA_KEY in operation
    )


def area_geometry(item: ExperimentItem) -> dict | None:
    """The area a Z profile was saved from (its geometry record); None for
    other datasets."""
    if item.profile is None or item.profile.ndim != 1:
        return None
    metadata = stored_analysis_metadata(item)
    if not isinstance(metadata, dict) or metadata.get("analysis_type") != "z_profile":
        return None
    geometry = metadata.get("geometry")
    if not isinstance(geometry, dict) or geometry.get("type") not in AREA_TYPES:
        return None
    return geometry


def area_source_id(item: ExperimentItem) -> str:
    """The image an area's Z profile was taken from ("" if unknown)."""
    metadata = stored_analysis_metadata(item)
    source = metadata.get("source") if isinstance(metadata, dict) else None
    return str(source.get("item_id", "")) if isinstance(source, dict) else ""


def area_statistic(item: ExperimentItem) -> str:
    """How the area's pixels were combined: "mean" or "sum"."""
    metadata = stored_analysis_metadata(item)
    parameters = metadata.get("parameters") if isinstance(metadata, dict) else None
    statistic = parameters.get("statistic") if isinstance(parameters, dict) else None
    return "sum" if statistic == "sum" else "mean"


def is_spectrum(item: ExperimentItem) -> bool:
    """A 1D dataset on an energy (or other spectral) axis: not a line
    profile across an image, not a result curve."""
    if not item.is_line_profile or item.profile.size < 2:
        return False
    metadata = stored_analysis_metadata(item)
    if isinstance(metadata, dict) and metadata.get("analysis_type") == "line_profile":
        return False
    if item.profile.dims[0] == "distance":
        return False
    return not is_result_curve(item)


def find_sets(experiment: Experiment) -> list[SpectrumSet]:
    """The sets of the experiment: the areas of each image (images in
    Data Browser order), then the spectra of each folder."""
    sets: list[SpectrumSet] = []
    areas: dict[str, list[ExperimentItem]] = {}
    spectra: dict[str, list[ExperimentItem]] = {}  # by folder: one pass
    for item in experiment.items():
        if item.profile is None:
            continue
        if is_spectrum(item):
            spectra.setdefault(item.parent_id, []).append(item)
        if area_geometry(item) is None or profile_operation(item) is not None:
            continue
        image_id = area_source_id(item)
        image = experiment.get(image_id)
        if image is None or image.stack is None:
            continue
        areas.setdefault(image_id, []).append(item)
    areas = {image_id: members for image_id, members in areas.items() if len(members) >= 2}
    images = experiment.list_names(experiment.get(image_id) for image_id in areas)
    for (image_id, members), image in zip(areas.items(), images):
        members = in_name_order(members)
        sets.append(
            SpectrumSet(
                key=f"areas:{image_id}",
                name=f"{image} · {len(members)} areas",
                members=tuple(item.item_id for item in members),
                names=tuple(experiment.list_names(members)),
                kind="areas",
                source_id=image_id,
            )
        )
    folders = [experiment.root_folder()] + [
        folder for folder in experiment.folders() if folder.folder_id != ROOT_FOLDER_ID
    ]
    for folder in folders:
        members = spectra.get(folder.folder_id, [])
        if len(members) < 2:
            continue
        members = in_name_order(members)
        sets.append(
            SpectrumSet(
                key=f"folder:{folder.folder_id}",
                name=f"{experiment.folder_path(folder.folder_id)} · {len(members)} spectra",
                members=tuple(item.item_id for item in members),
                names=tuple(item.name for item in members),
                kind="folder",
                source_id=folder.folder_id,
            )
        )
    return sets
