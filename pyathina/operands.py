"""What a history keeps of the second dataset of a step (w2 of an XMC(L)D, the
image a stack was divided by, the stack whose drift was applied): which one it
was, its files, and what had been done to it until then.

The result goes on with the history of the first dataset only. Without this,
what had been done to the other one was known as long as it was in the
experiment, unchanged; the two averages behind an XMCD are often removed.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from pyathina.analysis import history_in, source_metadata, stored_analysis_metadata
from pyathina.console_lines import BY_COMMAND
from pyathina.experiment import ExperimentItem
from pyathina.io import loaded_files
from pyathina.text_spectra import TABLE_CALL, TEXT_SPECTRUM_KEY, file_of_spectrum, part_with_column

# The histories in a history hold others in turn, and a = a * b, b = b * a ...
# doubles them each time: no more steps than this are kept with one.
STEPS_MOST = 60
_LOOKED_AT = 20  # records: where the same dataset's history is looked for
_PART = "h5_dataset_path"


def operands_of(record: Mapping) -> list[dict]:
    """What a step's record says of the datasets it was made of."""
    found = []
    for key in ("source", "sources", "reference", "correction_source", "second"):
        value = record.get(key)
        if key == "sources" and value is not None:
            found += list(value.values()) if isinstance(value, Mapping) else list(value) if isinstance(value, (list, tuple)) else []
        else:
            found.append(value)
    return [entry for entry in found if isinstance(entry, dict)]


def number_of_steps(history, most: int = STEPS_MOST) -> int:
    """The steps of a history with those of the histories in it; it stops
    counting beyond ``most``."""
    count, todo = 0, [history]
    while todo and count <= most:
        for record in todo.pop():
            count += 1
            todo += [entry["history"] for entry in operands_of(record) if isinstance(entry.get("history"), (list, tuple))]
    return count


def kept_history(attrs: Mapping) -> dict[str, Any]:
    """``{"history": [...]}`` for the record of a step made with a dataset of
    these metadata; how many steps there were when they are too many to keep."""
    history = history_in(attrs)
    if number_of_steps(history) > STEPS_MOST:
        return {"steps": len(history)}
    return {"history": deepcopy(history)}


def sharing_steps(entry, own: list) -> Any:
    """What a step keeps of its second dataset, without the steps at the
    beginning that the result's ``own`` history has already: a stack laid on
    its own average, again and again, doubled its history each time."""
    history = entry.get("history") if isinstance(entry, Mapping) else None
    shared = 0
    for one, other in zip(history or (), own):
        if str(one) != str(other):  # (as text: see operand_of_a_line)
            break
        shared += 1
    return {**entry, "shared_steps": shared, "history": history[shared:]} if shared else entry


def whole_history(entry: Mapping, own: list) -> list[dict] | None:
    """The history of a step's second dataset, with the steps it shares with
    the result's ``own``; None when the record does not have it."""
    history = entry.get("history")
    if not isinstance(history, (list, tuple)):
        return None
    return [record for record in (*own[: int(entry.get("shared_steps") or 0)], *history) if isinstance(record, dict)]


def part_of(item: ExperimentItem) -> str:
    """Which part of its file a dataset is, as Load takes it: the path in an
    HDF5 file, or in each of several files; one of the columns of a text file.
    The LoadTable(...) that reads it from a table; "" of others."""
    attrs = item.full_stack.data_array.attrs if item.full_stack is not None else item.profile.attrs
    if attrs.get(_PART):
        return str(attrs[_PART])
    record = attrs.get(TEXT_SPECTRUM_KEY)
    if isinstance(record, Mapping) and record.get(TABLE_CALL):
        return f"LoadTable({record[TABLE_CALL]})"
    if isinstance(record, Mapping):
        return part_with_column(record)
    files = attrs.get("source_metadata")
    parts = {str(one.get(_PART) or "") for one in files if isinstance(one, Mapping)} if isinstance(files, (list, tuple)) else set()
    return parts.pop() if len(parts) == 1 else ""


def operand_metadata(item: ExperimentItem, *, data_browser_path: str | None = None) -> dict[str, Any]:
    """:func:`source_metadata` of a step's second dataset, with its files when
    there are several, the part of an HDF5 file it is, and its history. Of a
    spectrum: what it is (:func:`profile_metadata`)."""
    if item.full_stack is None:
        return {
            "item_id": item.item_id, "name": item.name, "data_browser_path": data_browser_path or item.name,
            **profile_metadata(item),
        }
    attrs = item.full_stack.data_array.attrs
    files = loaded_files(attrs)
    return {
        **source_metadata(item, data_browser_path=data_browser_path),
        **({"files": files} if len(files) > 1 else {}),
        **({"part": part} if (part := part_of(item)) else {}),
        "shape": [int(size) for size in item.full_stack.data.shape],
        **kept_history(attrs),
    }


def _own_history(item: ExperimentItem) -> list[dict]:
    return history_in(item.full_stack.data_array.attrs if item.full_stack is not None else item.profile.attrs)


def goes_on(items: list[ExperimentItem], history: list) -> ExperimentItem | None:
    """Of the datasets that a line read, the one whose history its result goes
    on with: the one with all steps of ``history`` before those of the line's
    own commands. (In ``d = b - w`` after ``b = Drift(w)``, w's is only the
    beginning of b's; and ``d = np.asarray(w)`` goes on with d's own.)"""
    for item in items:
        own = _own_history(item)
        # (As text: a record can hold a NaN, or an array, which are not equal to themselves.)
        if own and len(own) <= len(history) and str(history[len(own) - 1]) == str(own[-1]):
            if all(isinstance(record, dict) and record.get(BY_COMMAND) for record in history[len(own):]):
                return item
    return None


def operand_of_a_line(item: ExperimentItem, history: list, *, data_browser_path: str) -> dict[str, Any]:
    """What a line of the console keeps of a dataset that it read, whose
    history is not the one that its result, with the steps ``history``, goes
    on with (:func:`goes_on`)."""
    own = _own_history(item)
    for record in reversed(history[-_LOOKED_AT:]):  # a loop: kept once
        for entry in operands_of(record):
            if entry.get("item_id") != item.item_id or "history" not in entry:
                continue
            before = whole_history(entry, history) or []
            if len(before) == len(own):
                if str(before) == str(own):
                    return {"steps": len(own)}
                return operand_metadata(item, data_browser_path=data_browser_path)  # loaded anew since
    return operand_metadata(item, data_browser_path=data_browser_path)


def profile_metadata(item: ExperimentItem) -> dict[str, Any]:
    """The file a spectrum was read from, or the image it was measured on and
    where (its analysis record), and its history."""
    attrs = item.profile.attrs
    file = file_of_spectrum(attrs)
    analysis = stored_analysis_metadata(item)
    known = {} if analysis is None or number_of_steps(history_in(attrs)) > STEPS_MOST else {
        "analysis": {key: deepcopy(analysis[key]) for key in ("analysis_type", "source", "geometry", "parameters") if key in analysis}
    }
    return {
        **({"system_path": file} if file else {}), **({"part": part} if (part := part_of(item)) else {}),
        **known, **kept_history(attrs),
    }
