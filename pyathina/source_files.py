"""The files the data of an experiment were loaded from: nothing writes over
them (Save as, the exports, ``session.save``)."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from unicodedata import normalize

from pyathina.analysis import get_analysis_metadata
from pyathina.file_checks import is_foreign, is_there, same_file, whole_path
from pyathina.file_formats import IMPORTABLE_SUFFIXES
from pyathina.formatting import composed
from pyathina.igor_io import IGOR_WAVE_METADATA_KEY, UNREAD_DATASETS_KEY
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.text_spectra import file_of_spectrum


# The files behind a dataset joined from others (Make stack, Insert, Combine):
# they stay known when those datasets are removed. Not one for each layer, as
# "source_files" can be.
RAW_FILES_METADATA_KEY = "pyathina_raw_files"


def _resolved(value) -> Path:
    # One of another kind of system is a file of another computer: as it
    # stands, no file here is the same.
    return Path(str(value)) if is_foreign(str(value)) else whole_path(str(value))


def remember_raw_files(result, items) -> None:
    """Note in ``result``, joined from ``items``, the files of these."""
    files = source_data_paths(items)
    if files:
        result.data_array.attrs[RAW_FILES_METADATA_KEY] = sorted(
            # (a foreign one: a Mac's keeps its slashes on Windows)
            str(path) if path.is_absolute() else path.as_posix() for path in files
        )


def source_data_paths(experiment) -> set[Path]:
    """Every file a dataset of ``experiment`` (or of a list of datasets), in
    whatever folder, came from: images with their backups and originals, each
    file of a stack made of several, spectra and profiles."""
    paths: set[Path] = set()
    for item in experiment.items() if hasattr(experiment, "items") else experiment:
        if item.full_stack is None:
            wave = item.metadata.get(IGOR_WAVE_METADATA_KEY)
            # A wave of an experiment: "path" is its Igor path.
            wave = wave.get("file") or wave.get("path") if isinstance(wave, dict) else None
            if wave and Path(str(wave)).suffix.lower() in IMPORTABLE_SUFFIXES:
                paths.add(_resolved(wave))
            if file := file_of_spectrum(item.metadata):  # (of any ending: a table)
                paths.add(_resolved(file))
            source = (get_analysis_metadata(item) or {}).get("source", {})
            if isinstance(source, dict):
                source_path = source.get("system_path") or source.get("source_path")
                if source_path:
                    paths.add(_resolved(source_path))
            paths.update(_files_of_operands(item.metadata.get(IMAGE_OPERATIONS_METADATA_KEY)))
            continue
        for stack in (item.full_stack, item.original_stack):
            if stack is None:
                continue
            if stack.source_path:
                paths.add(_resolved(stack.source_path))
            attrs = stack.data_array.attrs
            for value in (*attrs.get("source_files", []), *attrs.get(RAW_FILES_METADATA_KEY, [])):
                paths.add(_resolved(value))
            for entry in attrs.get("LoadedData", []):
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    paths.add(_resolved(entry[1]))
            paths.update(_files_of_operands(attrs.get(IMAGE_OPERATIONS_METADATA_KEY)))
    for entry in getattr(experiment, "metadata", {}).get(UNREAD_DATASETS_KEY, []):
        # The damaged file this is the readable part of; once it is deleted,
        # its name is free for this experiment.
        if entry.get("file") and is_there(entry["file"]):
            paths.add(_resolved(entry["file"]))
    return paths


def _files_of_operands(records) -> set[Path]:
    """The files of the images a result was calculated from (w1 and w2 of
    XMC(L)D), which may have been removed since, and those that a command of
    the console or a macro read (Load)."""
    paths: set[Path] = set()
    for record in records if isinstance(records, (list, tuple)) else [records]:
        parameters = record.get("parameters") if isinstance(record, dict) else None
        if isinstance(parameters, dict):
            for key in ("files", "files_read"):
                paths.update(_resolved(file) for file in parameters.get(key, ()))
        sources = record.get("sources") if isinstance(record, dict) else None
        if isinstance(sources, dict):
            sources = list(sources.values())
        for source in sources if isinstance(sources, (list, tuple)) else []:
            if isinstance(source, dict):
                paths.update(_resolved(file) for file in (source.get("system_path"), *source.get("files", ())) if file)
                paths.update(_files_of_operands(source.get("history", ())))
    return paths


def without_repeats(files) -> list[Path]:
    """``files`` without those that are one file, as a file chosen along
    with its folder is (a Mac's folder stores å as an a and a ring)."""
    kept: list[Path] = []
    known: dict[str, list[Path]] = {}
    for path in files:
        whole = whole_path(path)
        same = known.setdefault(composed(whole), [])
        if not is_source_file(path, same):
            same.append(whole)
            kept.append(path)
    return kept


def _name_key(path: Path) -> str:
    return normalize("NFC", path.name).casefold()


def is_source_file(path: Path, source_files: Collection[Path]) -> bool:
    """Whether data of the experiment were loaded from this file, in
    whatever case its name is typed (the Mac and Windows ignore it) and
    however its accents are stored."""
    path = whole_path(path)
    return path in source_files or any(
        _name_key(source) == _name_key(path) and same_file(path, source)
        for source in source_files
    )
