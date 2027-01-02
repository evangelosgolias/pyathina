"""The steps of a measurement as console commands: Load, LoadTable, Scale, Drift,
ApplyDrift, Shift, Warp, Normalise, Flatten, Background, RotateImage, Repeat,
XMCD, Formula, Spectrum, MakeStack, Stitch, MagnetizationMap, Keep and Export.

With them a chain of work is a line (``Average(Drift(Load(file)))``) or a
function of the user's own (a macro, :mod:`pyathina.macros`). Each does what
its button does, by the same calculation, and writes the same step into the
history of its result.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
import xarray as xr

from pyathina import drift
from pyathina.analysis import area_statistic, path_note, source_metadata, z_profile_data_array
from pyathina.console_lines import BY_COMMAND
from pyathina.experiment import Experiment, ExperimentItem, keep_drawing_keys
from pyathina.file_checks import is_file, is_folder, is_there
from pyathina.image_frame import frame_record, image_frame_record, reversed_axes
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    EmptyLayers,
    LeftOut,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    angle_period,
    angles_wrap,
    append_operation_name,
    by_number_note,
    forget_saved_drift,
    interpolation_for,
    is_numbered_map,
    moved_by_nearest_pixels,
    normalize_stack_by_image,
    normalize_stack_by_line,
    normalize_stack_by_stack,
    one_turn_note,
    only_numbered_note,
    period_record,
    remove_background,
    remove_background_by_flattening,
    rotate_stack,
)
from pyathina.file_formats import SPECTRUM_FILE_SUFFIXES
from pyathina.formatting import composed
from pyathina.io import (
    HDF5_FILE_EXTENSIONS,
    MORE_IMAGES_KEY,
    filename_pattern_regex,
    find_files_matching,
    import_remarks,
    list_h5_datasets,
    load_dat_folder,
    load_h5_dataset,
    load_h5_file,
    load_stack_auto,
    load_stacks_from_files,
    loaded_files,
    reading_error,
    stack_name_from_pattern,
    with_files_read_along,
)
from pyathina.models import ImageStack, ev_in, layers_turned_round, scanned_oppositely
from pyathina.operands import kept_history, operand_metadata, sharing_steps
from pyathina.processing import translation_transform_from_shift, whole_pixel_shifts_from_transforms
from pyathina.project_io import is_experiment_file
from pyathina.scripting import PyAthinaSession
from pyathina.source_files import is_source_file, without_repeats
from pyathina.stxm import match_i0_spectrum
from pyathina.table_import import load_table
from pyathina.text_export import export_profile_item_txt
from pyathina.text_spectra import TEXT_SPECTRUM_KEY, is_elmitec_dat, load_text_spectra

LOGGER = logging.getLogger(__name__)
_WILDCARDS = frozenset("*?[")
# Export: a file's suffix and the format it stands for. A stack can only be
# written whole into these of them.
_PICTURES = {
    ".tif": "TIFF", ".tiff": "TIFF", ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG",
    ".pdf": "PDF", ".webp": "WebP", ".bmp": "BMP", ".gif": "GIF",
}
_OF_STACKS = frozenset({"TIFF", "PDF", "GIF", "WebP"})


class Stopped(KeyboardInterrupt):
    """Cancel was pressed: the command, or the macro it was in, ends. (No
    Exception: a macro that goes on after an error with the next file would
    go on after this, too.)"""

    def __init__(self) -> None:
        super().__init__("Cancelled.")

    def _render_traceback_(self) -> list[str]:  # IPython's name
        return [str(self)]


def told_shortly(function: Callable) -> Callable:
    """``function``, a command: what it refuses is told without the lines of
    athina's own code on the way (they go to the log). The error stands
    under the user's line, in a macro too."""
    function.__qualname__ = function.__name__  # not "commands.<locals>.Drift() missing 1 ..."

    @functools.wraps(function)
    def command(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, TypeError, OSError, MemoryError, Stopped) as error:
            LOGGER.debug("%s refused", function.__name__, exc_info=True)
            raise error.with_traceback(None) from None

    return command


# ------------------------------------------------------------------- files
def _is_text_spectrum(path: Path) -> bool:
    suffix = path.suffix.casefold()
    return suffix in SPECTRUM_FILE_SUFFIXES or (suffix == ".dat" and not is_elmitec_dat(path))


def files_named(source) -> tuple[list[Path], str]:
    """The files that ``source`` stands for, and a name for their stack: one
    file, a list of them, which stay in this order, or a pattern such as
    ``run/*-0042-*.dat``, in the order of their names."""
    if isinstance(source, (list, tuple, set, frozenset)):
        found = without_repeats(path for one in source for path in files_named(one)[0])
        if not found:
            raise ValueError("Load: the list of files is empty.")
        return found, ""
    text = str(source).strip()
    path = Path(text).expanduser()
    if not text:
        raise ValueError('Load needs a file: Load("/path/to/image.tif").')
    if _WILDCARDS & set(path.name) and not is_there(path):
        folder = path.parent
        if not is_folder(folder):
            raise FileNotFoundError(f"There is no folder {folder}.")
        found = find_files_matching(folder, path.name)
        if not found:
            raise FileNotFoundError(f"No image file in {folder} fits {path.name}.")
        return found, stack_name_from_pattern(path.name, folder.name)
    if not is_there(path):
        beside = "" if path.is_absolute() else f" in {Path.cwd()}"
        if re.search(r"[\t\n\r\a\b\f\v]", text):  # "D:\new\test.tif"
            raise FileNotFoundError(f"In {text!r} a \\ was read as a special sign: write the path with / or as r\"...\".")
        raise FileNotFoundError(f"There is no file {path}{beside}.")
    return [path], ""


def files_to_read(source) -> list[Path]:
    """The files that Load reads for ``source``, or may read, by their names
    alone: nothing is opened (one that a cloud drive keeps online only would
    be downloaded meanwhile)."""
    if isinstance(source, (list, tuple, set, frozenset)):
        return list(dict.fromkeys(path for one in source for path in files_to_read(one)))
    path = Path(str(source).strip()).expanduser()
    if is_file(path):
        return with_files_read_along([path])
    folder, fits = path, None
    if not is_folder(path) and _WILDCARDS & set(path.name):
        folder, fits = path.parent, filename_pattern_regex(path.name)
    if not is_folder(folder):
        return []
    inside = [one for one in folder.iterdir() if is_file(one) and not one.name.startswith(".")]
    if fits is None:
        return sorted(one for one in inside if one.suffix.casefold() in (".dat", ".hdr", ".xim"))
    return with_files_read_along(sorted(one for one in inside if fits.fullmatch(composed(one.name).casefold())))


def load(source, part=None, profile=None, progress=None) -> tuple[ImageStack | xr.DataArray, list[Path], str]:
    """(data, the files read, what to say of them) of a file, or of several
    as one stack; as Import reads them. ``part``: which one of a file that
    holds several, by its name or number. ``profile``: the HDF5 import
    profile in use. ``progress(done, total)`` before each of several files."""
    paths, name = files_named(source)
    if len(paths) == 1 and is_folder(paths[0]):
        if part is not None:
            raise ValueError("A folder is loaded as one stack: it has no part to choose.")
        try:
            stack = load_dat_folder(paths[0])
        except ValueError as error:
            raise ValueError(f'{error} For other files give a pattern: Load("{paths[0]}/*.tif").') from None
        return stack, _files_of(stack, paths), import_remarks([stack])
    folders = [path.name for path in paths if is_folder(path)]
    if folders:
        raise ValueError(f"{folders[0]} is a folder: load it on its own.")
    if len(paths) > 1:
        for path in paths:
            if _is_text_spectrum(path):
                raise ValueError(f"{path.name} holds spectra: load such files one by one, not as a stack.")
        profile = _for_all_files(paths, part, profile)
        # A list stays in the order in which it was typed: plus, minus.
        stack = load_stacks_from_files(paths, name=name or None, h5_import_profile=profile, keep_order=True, progress=progress)
        return stack, _files_of(stack, paths), _turned(stack) + import_remarks([stack])
    path = paths[0]
    try:
        data, said = _load_file(path, part, profile)
    except (MemoryError, FileNotFoundError):
        raise
    except Exception as error:
        raise ValueError(reading_error(path, error)) from error
    return data, paths, said + _turned(data) + import_remarks([data])


def _turned(data: ImageStack | xr.DataArray) -> str:
    """What to say of a NeXus stack (angle, angle, energy): a macro from
    before athina read NeXus has numbers of layers and pixels for the array
    as it is in the file."""
    attrs = getattr(data, "data_array", data).attrs
    for record in (attrs, *attrs.get("source_metadata", ())):  # of each file
        layers = record.get("h5_axis_info", {}).get("z", {})
        if "file_dimension" in layers:
            return (
                f"; its layers are dimension {layers['file_dimension']} of the array in the file "
                f"(dimension {layers['first_dimension']} in athina 1.71 and older)"
            )
    return ""


def _files_of(stack: ImageStack, paths: list[Path]) -> list[Path]:
    """The files of a stack, in the order of its layers."""
    return [Path(path) for path in loaded_files(stack.data_array.attrs)] or paths


def _for_all_files(paths: list[Path], part, profile) -> dict | None:
    """The HDF5 import profile to read several files with: the same data set
    of each. It is not guessed which one (the largest was taken, the dark
    images of a scan)."""
    held = [path for path in paths if path.suffix.casefold() in HDF5_FILE_EXTENSIONS]
    for path in held:
        if is_experiment_file(path):
            raise ValueError(f"{path.name} is an athina experiment: open it, or drag datasets out of it (File > Import > Browse Experiment…).")
    if part is not None:
        if len(held) < len(paths):
            raise ValueError("Of several files a part can be chosen only where all are HDF5 files.")
        wanted, images, _said = _h5_part(held[0], part)
        if not images:
            raise ValueError(f"{wanted} in {held[0].name} is a spectrum: load such files one by one, not as a stack.")
        return {**(profile or {}), "data_path": wanted}
    if profile is None:
        for path in held:
            inside = list_h5_datasets(path)
            if len(inside) > 1:
                raise ValueError(
                    f'{path.name} holds {len(inside)} images: say which one to take of every file, '
                    f'Load(files, "{inside[0]}") for example, or set an HDF5 import profile (File > Import).'
                )
    return profile


def _load_file(path: Path, part, profile) -> tuple[ImageStack | xr.DataArray, str]:
    suffix = path.suffix.casefold()
    if _is_text_spectrum(path):
        spectra = load_text_spectra(path)
        left = int((spectra[0].attrs.get(TEXT_SPECTRUM_KEY) or {}).get("other_blocks", 0) or 0) if spectra else 0
        said = f"; {left} other block(s) of numbers left out (the longest was read)" if left else ""
        if part is None and len(spectra) == 1:
            return spectra[0], said
        return _chosen(spectra, [str(one.name) for one in spectra], part, path, "spectra"), said
    if suffix == ".ibw":
        from pyathina.igor_io import load_ibw

        _no_part(path, part)
        return load_ibw(path), ""
    if suffix in HDF5_FILE_EXTENSIONS:
        if is_experiment_file(path):
            raise ValueError("an athina experiment: open it, or drag datasets out of it (File > Import > Browse Experiment…)")
        if part is None and profile is not None:
            return _with_an_image(load_stack_auto(path, import_profile=profile)), ""
        if part is not None:
            wanted, images, said = _h5_part(path, part)
            if images and profile is not None:  # as of several files
                return _with_an_image(load_stack_auto(path, import_profile={**profile, "data_path": wanted})), said
            return _with_an_image(load_h5_dataset(path, wanted)), said
        inside = list_h5_datasets(path, curves=True)
        data = _with_an_image(load_h5_file(path))
        # Its other images are named here, with the way to read them: not counted once more.
        getattr(data, "data_array", data).attrs.pop(MORE_IMAGES_KEY, None)
        read = str(getattr(data, "data_array", data).attrs.get("h5_dataset_path", ""))
        others = [one for one in inside if one.strip("/") != read.strip("/")]
        more = f' and {len(others) - 2} more' if len(others) > 2 else ""
        said = f"; read {read}, it also holds {', '.join(others[:2])}{more} (Load(file, \"…\") reads those)"
        return data, said if others and read else ""
    _no_part(path, part)
    return _with_an_image(load_stack_auto(path)), ""


def _h5_part(path: Path, part) -> tuple[str, bool, str]:
    """(the path of the dataset ``part`` in an HDF5 file, whether it is images,
    what to say of it). The numbers count the spectra too, of one file as of
    several. A name that images and spectra end with is that of the images."""
    inside, images = list_h5_datasets(path, curves=True), list_h5_datasets(path)
    try:
        wanted = _chosen(inside, inside, part, path, "datasets")
    except ValueError as unclear:
        try:
            wanted = _chosen(images, images, part, path, "images")
        except ValueError:
            raise unclear from None
    by_number = isinstance(part, (int, np.integer)) and len(inside) > 1
    return wanted, wanted in images, f"; read {wanted}" if by_number else ""


def _no_part(path: Path, part) -> None:
    if part is not None:
        raise ValueError("it holds one image or stack, no part to choose")


def _with_an_image(data: ImageStack | xr.DataArray) -> ImageStack | xr.DataArray:
    if not data.data.size:
        raise ValueError("no image in it")
    return data


def _chosen(things: list, names: list[str], part, path: Path, what: str):
    """The one called ``part``, by its name (or the end of it) or number."""
    if isinstance(part, (int, np.integer)) and not isinstance(part, bool) and -len(things) <= part < len(things):
        return things[int(part)]
    typed = str(part).strip().casefold() if part is not None else ""
    exact = [i for i, name in enumerate(names) if name.casefold().strip("/") == typed.strip("/")]
    ends = [i for i, name in enumerate(names) if typed and name.casefold().endswith(typed)]
    if len(exact or ends) == 1:
        return things[(exact or ends)[0]]
    listed = ", ".join(f'"{name}"' for name in names[:8]) + (", …" if len(names) > 8 else "")
    raise ValueError(f"it holds {len(names)} {what}: say which, Load(file, 0) or by name ({listed})")


# ------------------------------------------------------------- the commands
def commands(console) -> list[Callable]:
    """The commands of :mod:`pyathina.wave_console`'s ``console``."""
    from pyathina.wave_console import Wave, _exchange_recorded

    session = console.session

    def worked_out(wave, title: str, work: Callable, *, only_read: bool = False):
        """``work(stack, progress)`` of the wave's stack, for all its chunks
        where it is 4D; in a window with Cancel where there is one.
        ``only_read``: ``work`` leaves the stack's values alone."""
        stack = console._stack_of(wave, only_read=only_read)
        return session.long_work(f"{title}: {stack.name}", lambda progress: work(stack, progress))

    def every_chunk(function: Callable) -> Callable:
        def work(stack, progress):
            return stack.map_chunks(function, progress=progress)

        return work

    def every_layer(function: Callable) -> Callable:
        """``function(chunk, told)`` for every chunk, where ``told(done,
        total)`` is called before each layer: Cancel is heard there."""
        def work(stack, progress):
            chunks = iter(range(stack.n_chunks))

            def one(chunk: ImageStack) -> ImageStack:
                before = next(chunks) * chunk.n_images
                return function(chunk, lambda done, _total: progress(before + done, stack.n_chunks * chunk.n_images))

            return stack.map_chunks(one)

        return work

    def source_of(wave) -> dict:
        """What the history says of a wave that a step was made of: how its
        images lay, and which dataset it was, or which files it came from."""
        frame = {}
        if wave.ndim > 1:
            data = wave._own()
            # (Rows and columns exchanged in the line, w.T: no history says so.)
            own = wave._as_shown() is data
            frame = image_frame_record(PyAthinaSession._as_stack(data, name=wave.name or "wave")) if own else frame_record(None)
        item = console.experiment.get(wave.item_id) if wave.item_id is not None else None
        if item is not None and item.stack is not None:
            return {**frame, **source_metadata(item, data_browser_path=console.experiment.item_path(item.item_id))}
        files = [file for file in wave._files if file]
        return {
            **frame, "name": wave.name, "system_path": path_note(files[0]) if len(files) == 1 else None,
            **({"files": files} if len(files) > 1 else {}),
        }

    def operand(wave) -> dict:
        """The same of a step's second wave, with what had been done to it:
        the result goes on with the history of the first one."""
        item = console.experiment.get(wave.item_id) if wave.item_id is not None else None
        if item is not None:
            known = operand_metadata(item, data_browser_path=console.experiment.item_path(item.item_id))
            # (The wave may have been changed since in this line.)
            return {**source_of(wave), **known, **kept_history(wave._own().attrs)}
        return {**source_of(wave), **kept_history(wave._own().attrs)}

    def with_step(stack: ImageStack, wave, operation: str, function: str, *, others=(), **details) -> "Wave":
        """``stack`` as a wave, its history with this step added as the
        command of the menus adds it. ``others``: waves whose values are in
        it, too."""
        result = console._result(stack, wave)._made_of(*others)
        add_step(result, wave, operation, function, history=stack.data_array.attrs, **details)
        return result

    def add_step(result, wave, operation: str, function: str, *, history=None, **details) -> None:
        """This step after those of ``history`` (attributes; without it those
        of ``wave``, which ``result`` was made of)."""
        before = (wave._own().attrs if history is None else history).get(IMAGE_OPERATIONS_METADATA_KEY, [])
        before = [before] if isinstance(before, dict) else list(before) if isinstance(before, list) else []
        source = {} if "sources" in details else {"source": source_of(wave)}
        # BY_COMMAND: the step after it is the line, or the macro, that made both.
        details = {
            key: {name: sharing_steps(entry, before) for name, entry in value.items()} if key == "sources"
            else sharing_steps(value, before) if key in ("reference", "correction_source") else value
            for key, value in details.items()
        }
        record = {"operation": operation, "function": function, **source, **deepcopy(details), BY_COMMAND: True}
        attrs = append_operation_name(dict(result._own().attrs), function)
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = [*deepcopy(before), record]
        result._own().attrs = attrs

    def an_image(value, command: str) -> None:
        if not isinstance(value, Wave):
            raise TypeError(
                f"{command} needs a wave: a dataset's name, W('its name'), or what Load and the other commands give."
            )

    def real_values(wave, command: str) -> None:
        """Said in words: NumPy's warning on the way would come out of a
        hundred lines of athina's, or the imaginary part was dropped."""
        if np.iscomplexobj(wave._da.data):
            raise ValueError(f"{command} needs real values: abs({wave.name or 'w'})**2, say, of a complex image.")

    def Load(file, part=None):
        """Load(file, part=None): the image, stack or spectrum in a file.

        Several files become one stack: Load([a, b]), Load("folder/*-0042-*.tif"),
        or Load("folder") for .dat files or STXM scans.
        part: which one of a file that holds several, by name or by number, from 0."""
        session.files_needed(files_to_read(file))
        profile = session.import_profile()

        def reading(progress):
            return load(file, part, profile, progress)

        reading.only_reads = True  # Cancel need not wait for a drive that hangs
        data, paths, said = session.long_work("Loading", reading)
        files = note_read(paths)
        if said:
            print(f"{paths[0].name}{said}".replace("; ", ": ", 1))
        return as_read(data, files)

    def note_read(paths) -> list[str]:
        files = [str(path.absolute()) for path in paths]
        console.files_read += files
        session.note_loaded(files)
        return files

    def as_read(data, files: list[str]) -> "Wave":
        """What a file holds as a wave that knows its files."""
        wave = (
            Wave(data.data_array, name=data.name) if isinstance(data, ImageStack)
            else Wave(data, name=str(data.name or Path(files[0]).stem))
        )
        wave._files, wave._as_loaded = tuple(files), True
        return wave

    def LoadTable(file, x=0, y=None, separator=None, decimal=None, names=None, first=None, table=None, as_image=False):
        """LoadTable(file, x=0, y=None): columns of a text or JSON file as curves over the column x; a list of waves, or one where there is one.

        x, y: by number, from 0, or by name; x=None: over the point numbers; y=[1, 3]: these, without it all others with numbers.
        separator: "tab", "comma", "semicolon", "blanks"; decimal: "." or ","; names: their line, or a list of names; first: the first
        line of numbers; table: which one of a JSON file; as_image=True: one image of all numbers. Without them: as found."""
        path = Path(str(file)).expanduser()
        if not is_file(path):
            files_named(file)  # says what is wrong with the name
            raise ValueError(f"LoadTable reads one file, and {path.name} is none.")
        session.files_needed([path])

        def reading(_progress):
            return load_table(path, x, y, separator, decimal, names, first, table, as_image)

        reading.only_reads = True
        made = session.long_work("Loading", reading)
        said = import_remarks(made)
        if said:
            print(said.removeprefix("; "))
        files = note_read([path])
        waves = [as_read(data, files) for data in made]
        return waves[0] if len(waves) == 1 and (as_image or not isinstance(y, (list, tuple))) else waves

    def Drift(
        wave, method="Correlation", reference=0, region=None, largest=None, whole_pixels=False, step_by_step=False,
        *, regions=drift.REGION_COUNT, subpixel=drift.UPSAMPLE_FACTOR, order=None, allow=(),
    ):
        """Drift(w, method="Correlation", reference=0): w with its drift corrected, as Auto Drift does it.

        method: "Correlation", "Phase", "Registration" or "Feature". The last two measure in the whole
            image.
        reference: the layer the others are moved onto, or another image: Drift(cr, reference=cl) lays cr on it, measured on the edges in both.
        region: (x, y, width, height) in pixels, where the drift is measured, or "all", the whole image; without it in several clear features, and onto another image in all of it.
        largest: the largest shift to believe, in pixels; without it a tenth of the image, but at least 8. Beyond it is an error.
        whole_pixels: shifts rounded to pixels, values not interpolated.
        step_by_step: each layer onto the one before (the features change along the stack).
        regions, subpixel, order, allow: the panel's Auto ROIs, Upsample, the interpolation of Preferences, and its ticks ("rotation", "scale", "skew") for Registration and Feature."""
        an_image(wave, "Drift")
        onto = None
        if isinstance(reference, (Wave, np.ndarray, xr.DataArray)):
            an_image(reference, "Drift: reference")
            onto = console._stack_of(reference)

        def work(stack, progress):
            return drift.corrected(
                stack, method=method, reference=reference if onto is None else onto, region=region, largest=largest,
                whole_pixels=bool(whole_pixels), step_by_step=bool(step_by_step),
                interpolation_order=_spline(order), regions=int(regions), subpixel=int(subpixel), allow=allow,
                progress=progress,
            )

        done = worked_out(wave, "Drift correction", work, only_read=True)
        print(f"{wave.name or 'Drift'}: {done.summary()}")
        if onto is not None:
            done.details["reference"] = operand(reference)
        return with_step(done.stack, wave, "drift_correction", "align_stack_to_reference", **done.details)

    def _spline(order) -> int:
        """An interpolation by its number, 0 to 5; that of Preferences without one."""
        if order is None:
            return session.interpolation_order()
        if int(order) not in range(6):
            raise ValueError(f"order is that of the interpolation, 0 (nearest pixel) to 5, not {order}.")
        return int(order)

    def ApplyDrift(wave, corrected, whole_pixels=False, order=None):
        """ApplyDrift(w, corrected): w moved by the drift correction that another stack got, corrected = Drift(other): as Apply Saved does it.

        whole_pixels: the shifts rounded to pixels, values not interpolated."""
        an_image(wave, "ApplyDrift")
        an_image(corrected, "ApplyDrift")
        measured_on = console._stack_of(corrected)
        measured_on = measured_on.chunk(0) if measured_on.is_4d else measured_on
        saved = drift.saved_drift_in(measured_on.data_array.attrs, measured_on.data.shape)
        name = corrected.name or "It"
        if saved is None and measured_on.data_array.attrs.get(drift.DRIFT_NOT_KNOWN):
            raise ValueError(
                f"What moved {name} is not all known: it had a drift correction before it was cropped, binned, turned, "
                "given other layers or taken out of its dataset, or one that was not saved with it. Apply the drift "
                "correction of the whole images first, and then do the same with both."
            )
        if saved is None:
            raise ValueError(f"{name} has no drift correction to apply: ApplyDrift(w, Drift(other)).")
        try:
            transforms = np.asarray(saved["transforms"], dtype=np.float32)
            shifts = np.asarray(saved.get("shifts_yx", []), dtype=np.float64)
            models = list(saved.get("models", []))
            transforms = drift.repaired_saved_drift_transforms(saved, transforms, shifts, models)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"The drift correction of {name} cannot be read: {error}") from None
        stack = console._stack_of(wave)
        shape = (stack.n_images, *stack.shape2d)
        if transforms.shape != (stack.n_images, 3, 3) or tuple(saved.get("source_shape") or shape) != shape:
            raise ValueError("ApplyDrift needs two of the same number of layers and the same size of images.")
        done = None
        if wave.item_id is not None and wave.item_id == corrected.item_id:  # they are its own
            done = drift.chunk_with_saved_drift(corrected._own().attrs) if stack.is_4d else None
            if done is None:
                raise ValueError(f"{name} has these corrections already: ApplyDrift(another stack, {name}).")
        nearest = moved_by_nearest_pixels(stack)
        ranks = drift.saved_drift_ranks(saved, transforms, models)
        spline = 0 if nearest else _spline(order)
        measured = transforms
        shifts, transforms = drift.corrections_to_apply(saved, measured, shifts, ranks, spline, nearest or whole_pixels)
        whole = whole_pixel_shifts_from_transforms(transforms) if whole_pixels else None
        def moved(chunk: ImageStack, told) -> ImageStack:
            if done is not None and chunk.chunk_info is not None and chunk.chunk_info.index == done:
                return chunk.copy(deep=True)  # it has them
            return drift.moved_as_saved(
                chunk, transforms, ranks, measured_on=measured_on, whole_shifts=whole, interpolation_order=spline, angles=nearest,
                progress=told,
            )

        result = worked_out(wave, "Drift correction", every_layer(moved))
        if measured_on.scanned_opposite_to(stack):
            print("Their z values run opposite ways: layers were paired by number.")
        if done is not None:
            print(f"Chunk {done} has these corrections already: the others were moved.")
            again = drift.moved_before_text(
                stack.data_array.attrs, [chunk for chunk in range(stack.n_chunks) if chunk != done]
            )
            if again:
                print(again)
        warped = max(ranks, default=0) == 2 and whole is None
        applied = transforms if whole is None else np.stack([translation_transform_from_shift(shift) for shift in whole])
        turned = drift.turned_axes(result, measured_on)
        own_shifts, own = drift.corrections_in_own_rows(result, measured_on, applied)
        if turned:
            print(drift.turned_axes_text(turned, name))
        if other := drift.other_pixels_text(measured_on, stack.data.shape, name):
            print(other)
        if uneven := drift.uneven_text(result, own_shifts):
            print(f"{uneven}.")
        applied_models = models if whole is None else ["translation"] * len(whole)
        attrs = dict(result.data_array.attrs)
        # Its own from now on, after those it had.
        if not drift.add_to_saved_drift(
            attrs, result.data.shape[-3:],
            *drift.corrections_in_own_rows(result, measured_on, measured if whole is None else applied), applied_models,
            {"method": str(saved.get("method", "")) if whole is None else "shift"},
            applied=None if whole is not None
            else drift.applied_in_own_rows(result, measured_on, applied, ranks, spline, nearest),
            moved=[chunk for chunk in range(result.n_chunks) if chunk != done] if result.is_4d else None,
        ):
            print(f"{drift.NOT_SAVED}.")
        result.data_array.attrs = attrs
        return with_step(
            result, wave, "apply_saved_drift_corrections", "apply_warp" if warped else "apply_shift", others=(corrected,),
            interpolation_order=0 if whole is not None or nearest else 1 if warped else spline,
            correction_source=operand(corrected), saved_method=str(saved.get("method", "")),
            shifts_yx=(own_shifts if turned else shifts if whole is None else np.asarray(whole)).tolist(),
            transforms=(own if turned else applied).tolist(), transform_models=applied_models, whole_pixels=whole is not None,
            **({} if done is None else {"chunk_left_as_it_was": done}),
        )

    def Shift(wave, dy, dx=None, order=1):
        """Shift(w, dy, dx): every layer moved by dy rows and dx columns; Shift(w, {3: (1.2, -0.5)}): layer 3 alone.

        order: of the interpolation, 1 linear, 0 the nearest pixel."""
        an_image(wave, "Shift")
        stack = console._stack_of(wave)
        by = np.zeros((stack.n_images, 2))
        if isinstance(dy, dict):
            for layer, shift in dy.items():
                if int(layer) not in range(stack.n_images) or np.shape(shift) != (2,):
                    raise ValueError(f"Shift: {layer}: {shift} is not a layer of 0 to {stack.n_images - 1} with its (dy, dx).")
                by[int(layer)] = shift
        elif dx is None or np.ndim(dy) or np.ndim(dx):
            raise ValueError("Shift needs dy and dx, two numbers of pixels, or layers with theirs, {3: (1.2, -0.5)}.")
        else:
            by[:] = dy, dx
        if not np.isfinite(by).all():
            raise ValueError("Shift: dy and dx are numbers of pixels.")
        spline = 0 if moved_by_nearest_pixels(stack) else _spline(order)

        result = worked_out(
            wave, "Shift",
            lambda stack, progress: drift.shifted(stack, by, interpolation_order=spline, progress=progress), only_read=True,
        )
        return with_step(
            result, wave, "shift_layers", "apply_shift", shifts_yx=by.tolist(), interpolation_order=spline, boundary_mode="nearest",
        )

    def Warp(wave, matrix):
        """Warp(w, [[a, b, c], [d, e, f]]): every layer warped: the pixel (x, y) goes to (a x + b y + c, d x + e y + f), as w2 in Interactive XMC(L)D."""
        an_image(wave, "Warp")
        real_values(wave, "Warp")
        from pyathina.xmcd import _warp_image_with_affine

        numbers = np.asarray(matrix, dtype=np.float64)
        if numbers.shape != (2, 3) or not np.isfinite(numbers).all() or abs(np.linalg.det(numbers[:, :2])) < 1e-9:
            raise ValueError("Warp needs two rows of three numbers, [[1, 0, 0], [0, 1, 0]] for no warp.")
        if angles_wrap(console._stack_of(wave)):
            raise ValueError("Warp interpolates: no mean of two angles is right on a map of angles.")
        order = 0 if is_numbered_map(console._stack_of(wave)) else 1  # (as Rotate: the nearest pixels)

        def warped(stack: ImageStack, told) -> ImageStack:
            layers = []
            for layer in stack.data:
                told(len(layers), stack.n_images)
                layers.append(_warp_image_with_affine(np.asarray(layer), numbers, order))
            return _with_values(stack, np.stack(layers))

        result = worked_out(wave, "Warp", every_layer(warped))
        keep_drawing_keys(result.data_array.attrs)
        forget_saved_drift(result.data_array.attrs)
        return with_step(
            result, wave, "warp_image", "_warp_image_with_affine", affine_matrix_xy=numbers.tolist(),
            **({} if order else {"interpolation_order": 0}),
        )

    def Repeat(wave, step, **settings):
        """Repeat(w, "threshold_image", method="otsu"): a step as a history names it with its settings, made again as Repeat Processing does."""
        an_image(wave, "Repeat")
        from pyathina.repeat_processing import NOT_REPEATED, REPEATS, run_step

        step = str(step)
        if step not in REPEATS:
            why = NOT_REPEATED.get(step)
            raise ValueError(f"{step}: {why}." if why else f"Repeat makes these steps: {', '.join(REPEATS)}.")
        record = {"operation": step, "function": step, **settings}
        if settings.get("apply_to") != "current_layer":
            record["apply_to"] = "all_layers"
        details: dict = {}

        def again(stack, progress):
            result, kept = run_step(stack, record, after_chunk=progress if stack.is_4d else None)
            details.update(kept)
            return result

        result = worked_out(wave, str(step).replace("_", " ").capitalize(), again)
        return with_step(result, wave, step, step, **details)

    def light_limit(leave_out, command: str) -> float:
        """leave_out=5: in per cent of the median light."""
        if isinstance(leave_out, (bool, np.bool_)):  # True was 1 %
            raise ValueError(f"{command}: leave_out is a number, leave_out=5 for 5 % of the median light.")
        return float(leave_out)

    def Normalise(wave, by, layers=None, leave_out=0):
        """Normalise(w, by): w divided by an image, by a stack (layer by layer), or by a spectrum or list (a number for each layer).

        layers: divide by this layer of a stack, 3, or by the mean of some, (0, 4).
        leave_out: 5 leaves the result empty where the image to divide by is below 5 % of its median light."""
        an_image(wave, "Normalise")
        percent = light_limit(leave_out, "Normalise")
        only_an_image = "Normalise: leave_out is for a single image to divide by."
        if not isinstance(by, Wave) or by.ndim == 1:
            if layers is not None:
                raise ValueError("Normalise: layers are of a stack to divide by.")
            if percent:
                raise ValueError(only_an_image)
            values = one_a_layer(wave, by)
            result = worked_out(
                wave, "Normalise", every_chunk(lambda stack: normalize_stack_by_line(stack, values))
            )
            reference = {
                **(operand(by) if isinstance(by, Wave) else {"name": "values", "values": values.tolist()}),
                "points": int(values.size),
            }
            return with_step(
                result, wave, "normalise_by_line", "normalize_stack_by_line", others=(by,), reference=reference
            )
        reference = console._stack_of(by)
        if reference.is_4d:
            raise ValueError("Normalise: divide by one chunk of 4D data, by[0] say.")
        if isinstance(layers, (list, tuple)):
            if len(layers) != 2:
                raise ValueError("Normalise: layers is one number, or the first and the last, (0, 4).")
            layers = (int(layers[0]), int(layers[1]))
        elif layers is not None:
            layers = int(layers)
        if reference.n_images == 1 and layers in (None, 0):
            left_out = LeftOut()
            result = worked_out(wave, "Normalise", every_chunk(lambda stack: normalize_stack_by_image(
                stack, reference, leave_out=percent, left_out=left_out.of(stack)
            )))
            if percent:
                print(left_out.dark_text(percent))
            say_by_number(wave, by, values=True)
            return with_step(
                result, wave, "normalise_by_image", "normalize_stack_by_image", others=(by,), reference=operand(by),
                **left_out.dark_record(percent),
            )
        if percent:
            raise ValueError(only_an_image)
        empty = EmptyLayers()
        result = worked_out(
            wave, "Normalise",
            every_chunk(lambda stack: normalize_stack_by_stack(stack, reference, layers=layers, empty=empty)),
        )
        if note := empty.note():
            print(f"Normalise: {note.removeprefix('; ')} in {by.name}.")
        say_by_number(wave, by, layers=layers is None, values=True)
        return with_step(
            result, wave, "normalise_by_stack", "normalize_stack_by_stack", others=(by,),
            reference=operand(by), reference_layers=list(layers) if isinstance(layers, tuple) else layers,
        )

    def say_by_number(wave, by, *, layers: bool = True, values: bool = False) -> None:
        """As the window's status line: that the axes say something else."""
        stacks = [console._stack_of(one) for one in (wave, by)]
        names = (wave.name or "the first", by.name or "the second")
        said = by_number_note(*(one.chunk(0) if one.is_4d else one for one in stacks), names, layers=layers, values=values)
        if said:
            print(said.strip())

    def one_a_layer(wave, by) -> np.ndarray:
        """The numbers to divide each layer by: a spectrum's by energy, as
        Normalise by line takes them, others in their order."""
        stack = console._stack_of(wave)
        stack = stack.chunk(0) if stack.is_4d else stack
        if isinstance(by, (str, Path)):
            raise ValueError(f"Normalise: a file is loaded first, Normalise(w, Load({str(by)!r})).")
        if not isinstance(by, Wave):
            return np.asarray(by, dtype=np.float64).ravel()
        values = np.asarray(by._own().values)
        if np.iscomplexobj(values):
            raise ValueError("Normalise: divide by a real spectrum, abs(w) say.")
        axis = by._own().coords.get(by._own().dims[0])
        if axis is None:
            return np.asarray(values, dtype=np.float64)
        units = str(axis.attrs.get("units", "")).strip()
        if ev_in(units):
            return match_i0_spectrum(values, np.asarray(axis.values), units, stack, "reference", name=str(axis.attrs.get("long_name", "")))
        turned = scanned_oppositely(axis.values, units, stack.z_coords, stack.axis_units("z"))
        return np.asarray(values[layers_turned_round(axis.values, units)] if turned else values, dtype=np.float64)

    def Flatten(wave, size=15, passes=1, method="gaussian", divide=False):
        """Flatten(w, size=15, passes=1, method="gaussian"): each layer less itself smoothed, to take slow changes across the image away.

        size: of the filter in pixels, odd, larger than the details to keep.
        method: "gaussian", "average" or "median".
        divide: divide by the smoothed layer (uneven light) instead of subtracting it."""
        an_image(wave, "Flatten")
        real_values(wave, "Flatten")
        kind = "multiplicative" if divide else "additive"

        def work(stack, progress):
            # (Cancel is heard after each layer, or after each chunk of 4D data.)
            each_layer = None if stack.is_4d else progress
            return stack.map_chunks(lambda chunk: remove_background_by_flattening(
                chunk, size=int(size), passes=int(passes), method=str(method), kind=kind, progress=each_layer,
            ), progress=progress if stack.is_4d else None)

        result = worked_out(wave, "Flatten", work)
        return with_step(
            result, wave, "remove_background_by_flattening", "remove_background_by_flattening",
            method=str(method), kind=kind, array_size=int(size), passes=int(passes), apply_to="all_layers",
        )

    def Background(wave, order=1, method="surface", region=None):
        """Background(w, order=1, method="surface"): each layer less a polynomial surface fitted to it (order 1: a plane).

        method: "surface", or "x_profile" or "y_profile" (line by line along x or y).
        region: (x, y, width, height) in pixels, where it is fitted; without it the whole image."""
        an_image(wave, "Background")
        real_values(wave, "Background")
        if str(method).strip().casefold() == "drawn_profile":
            raise ValueError("A drawn line is for the window: use Background… in the Image menu.")
        where = None
        if region is not None:
            where = tuple(int(value) for value in region)
            rows, columns = console._stack_of(wave).shape2d
            if len(where) != 4 or min(where[:2]) < 0 or min(where[2:]) < 1 or where[0] + where[2] > columns or where[1] + where[3] > rows:
                raise ValueError(f"The region {where} is not inside the image of {columns} × {rows} pixels.")
        result = worked_out(wave, "Background", every_layer(lambda stack, told: remove_background(
            stack, method=str(method), order=int(order), fit_roi=where, progress=told,
        )))
        return with_step(
            result, wave, "remove_background", "remove_background",
            method=str(method), polynomial_order=int(order), apply_to="all_layers",
            **({} if where is None else {"fit_roi": {"type": "rectangular_roi", "pixel": where}}),
        )

    def RotateImage(wave, angle, flip_y=False, flip_x=False):
        """RotateImage(w, angle): every layer turned by an angle in degrees, counter-clockwise as seen; the image grows to hold it.

        angle: "FoVRot": turned to the lab by the image's own FoVRot, as Rotate by FoVRot does it.
        flip_y, flip_x: mirrored top to bottom, or left to right, first."""
        an_image(wave, "RotateImage")
        if isinstance(angle, str):
            if angle.strip().casefold() != "fovrot" or flip_y or flip_x:
                raise ValueError('RotateImage needs an angle in degrees, or "FoVRot" alone.')
            return Repeat(wave, "rotate_image_from_metadata")
        turn = {"flip_y": bool(flip_y), "flip_x": bool(flip_x)}
        before = console._stack_of(wave)
        result = worked_out(wave, "Rotate image", every_layer(
            lambda stack, told: rotate_stack(stack, float(angle), progress=told, **turn)
        ))
        keep_drawing_keys(result.data_array.attrs)  # text and marks have their place on the image as it was
        return with_step(
            result, wave, "rotate_image", "rotate_stack", angle_degrees_counterclockwise=float(angle),
            vertical_flip=turn["flip_y"], horizontal_flip=turn["flip_x"], turned_as_seen=True,
            interpolation=interpolation_for(before), outside_value="NaN",
            source_shape=list(before.data.shape), result_shape=list(result.data.shape),
        )

    def XMCD(first, second, factor=1.0, zero=None, leave_out=0):
        """XMCD(a, b, factor=1.0): (a - f b) / (a + f b), layer by layer, of two images or stacks of the same size.

        factor: b is taken so many times, to make both equally bright (Factor in Interactive XMC(L)D).
        zero: (x, y, width, height) in pixels, a place without magnetic signal: the factor, one for each layer, that makes both equally bright there.
        leave_out: 5 leaves the result empty where a + f b is below 5 % of its median light, each layer by itself."""
        an_image(first, "XMCD")
        an_image(second, "XMCD")
        real_values(first, "XMCD")
        real_values(second, "XMCD")
        percent = light_limit(leave_out, "XMCD")
        # (Its windows need Qt, this module does not.)
        from pyathina.xmcd import beyond_one, beyond_one_text, calculate_xmcd_stack, factors_and_errors

        a, b = console._stack_of(first), console._stack_of(second)
        if a.data.shape != b.data.shape:
            raise ValueError(
                f"XMCD needs two of the same size, not {_size(a)} and {_size(b)}."
            )
        found = {}
        if zero is not None:
            if float(factor) != 1.0:
                raise ValueError("XMCD: give a factor, or the region where the result is zero, not both.")
            if a.is_4d:
                raise ValueError("XMCD: zero=... is for one chunk of 4D data, a[0].")
            zero = [int(value) for value in zero]
            if len(zero) != 4:
                raise ValueError("XMCD: zero is x, y, width and height in pixels.")
            factor, errors = map(list, zip(*factors_and_errors(a, b, zero)))
            found = {"zero_region_pixel": zero}
            low, high = min(factor), max(factor)
            offset = 50 * max(error / abs(one) for one, error in zip(factor, errors))  # half of it, in per cent
            print(
                (f"factor {low:.6g} ± {errors[0]:.2g}" if len(factor) == 1 else f"factors {low:.6g} to {high:.6g}, one for each layer")
                + f"; XMC(L)D ± {offset:.2g} %"
            )
        factor = float(factor) if np.ndim(factor) == 0 else factor[0] if len(factor) == 1 else factor
        numbers = iter(range(a.n_chunks))
        left_out = LeftOut()
        result = session.long_work("XMCD", lambda progress: a.map_chunks(
            lambda stack: calculate_xmcd_stack(
                stack, b.chunk(next(numbers)) if b.is_4d else b, factor=factor,
                leave_out=percent, left_out=left_out.of(stack), progress=None if a.is_4d else progress,
            ), progress=progress
        ))
        if percent:
            print(left_out.dark_text(percent))
        say_by_number(first, second, values=True)
        if np.min(factor) > 0 and (count := beyond_one(result)):
            print(beyond_one_text(count, result.data_array.size))
        wave = Wave(first._own(), name=f"{first.name or 'w1'}_xmcd", item_id=first.item_id)._made_of(first, second)
        return with_step(
            result, wave, "xmcd", "calculate_xmcd_stack", factor=factor, **found, **left_out.dark_record(percent),
            formula="(w1-w2)/(w1+w2)" if factor == 1.0 else "(w1-factor*w2)/(w1+factor*w2)",
            sources={"w1": operand(first), "w2": operand(second)},
        )

    def Formula(text, w1, w2=None):
        """Formula("where(w2 > 0.1, w1, nan)", w1, w2): what Image Calculation makes of its formula, layer by layer (log has base 10, ln is the natural logarithm)."""
        an_image(w1, "Formula")
        second = w1 if w2 is None else w2
        an_image(second, "Formula")
        from pyathina.xmcd import attrs_of_all_chunks, calculate_image_expression_stack, masks_with_unit

        a, b = console._stack_of(w1), console._stack_of(second)
        if a.data.shape != b.data.shape:
            raise ValueError(f"Formula needs two of the same size, not {_size(a)} and {_size(b)}.")
        numbers, masks, kept = iter(range(a.n_chunks)), masks_with_unit(a, b), []

        def calculate(stack):
            made = calculate_image_expression_stack(
                stack, b.chunk(next(numbers)) if b.is_4d else b, expression=str(text), masks=masks
            )
            kept.append(dict(made.data_array.attrs))
            return made

        result = session.long_work("Formula", lambda progress: a.map_chunks(calculate, progress=progress))
        result.data_array.attrs = attrs_of_all_chunks(kept)
        say_by_number(w1, second)
        wave = Wave(w1._own(), name=f"{w1.name or 'w1'}_calc", item_id=w1.item_id)._made_of(w1, second)
        return with_step(
            result, wave, "image_calculation", "calculate_image_expression_stack", factor=1.0, formula=str(text),
            sources={"w1": operand(w1), "w2": operand(second)},
        )

    def of_values(stack: ImageStack, wave, units: str) -> "Wave":
        """``stack`` with this unit of its values."""
        stack.data_array.attrs["units"] = units
        return with_step(stack, wave, "set_value_units", "set_value_units", units=units)

    def Scale(wave, units=None, labels=None, **ranges):
        """Scale(w, z=(635, 660), units={"z": "eV"}): the values of the axes, from the first to the last layer (z), row (y) or column (x), as Change Scaling sets them.

        labels: the names of the axes, {"z": "Photon energy"}. units={"d": "counts"}: the unit of the values, as in SetScale d."""
        an_image(wave, "Scale")
        stack = console._stack_of(wave)
        wrong = [name for name in ranges if name not in stack.axes]
        if wrong:
            raise ValueError(f"Scale: {wrong[0]} is no axis of it, they are {', '.join(stack.axes)}.")
        spans = {}
        for axis, span in ranges.items():
            if np.shape(span) != (2,) or not np.isfinite(np.asarray(span, dtype=np.float64)).all():
                raise ValueError(f"Scale: {axis} needs two numbers, that of its first and of its last pixel or layer.")
            spans[axis] = tuple(float(value) for value in span)
        texts = {}
        value_units = None
        if isinstance(units, dict) and "d" in units:
            units = dict(units)
            value_units = str(units.pop("d"))
            if not (units or labels or spans):
                return of_values(stack, wave, value_units)
        for what, given in (("units", units), ("labels", labels)):
            if given is not None and (not isinstance(given, dict) or set(given) - set(stack.axes)):
                raise ValueError(f'Scale: {what} are given by axis, {{"z": "eV"}}.')
            texts[what] = {axis: str(text) for axis, text in (given or {}).items()}
        result = stack.with_linear_axis_ranges(
            **{f"{axis}_range": span for axis, span in spans.items()}, axis_labels=texts["labels"], axis_units=texts["units"],
        )
        scaled = with_step(
            result, wave, "set_dataset_scaling", "with_linear_axis_ranges", axis_ranges=spans, axis_labels=texts["labels"],
            axis_units=texts["units"], reversed_axes=reversed_axes(stack, result),
        )
        return scaled if value_units is None else of_values(console._stack_of(scaled), scaled, value_units)

    def Spectrum(wave, x=None, y=None, width=None, height=None, statistic="mean"):
        """Spectrum(w, x, y, width, height): the mean of a rectangle (pixels) in every layer, a curve along z; Spectrum(w): of the whole image.

        statistic: "mean" or "sum"."""
        an_image(wave, "Spectrum")
        real_values(wave, "Spectrum")
        if statistic not in ("mean", "sum"):
            raise ValueError(f'Spectrum: statistic is "mean" or "sum", not {statistic!r}.')
        stack = console._stack_of(wave)
        if stack.is_4d:
            raise ValueError("Spectrum needs a stack: one chunk of 4D data is w[0].")
        rows, columns = stack.shape2d
        given = [x, y, width, height]
        if all(value is None for value in given):
            given = [0, 0, columns, rows]
        elif any(value is None for value in given):
            raise ValueError("Spectrum needs x, y, width and height, all in pixels, or none of them.")
        x, y, width, height = (int(value) for value in given)
        if width < 1 or height < 1 or x < 0 or y < 0 or x + width > columns or y + height > rows:
            raise ValueError(
                f"The rectangle ({x}, {y}, {width}, {height}) is not inside the image of {columns} × {rows} pixels."
            )
        area = np.asarray(stack.data[:, y : y + height, x : x + width])
        period = angle_period(stack) if statistic == "mean" else None
        values = area_statistic(area.reshape(stack.n_images, -1), statistic, period=period)
        profile = z_profile_data_array(
            stack.z_coords, values, metadata={}, z_attrs=dict(stack.data_array.coords["z"].attrs)
        )
        attrs = stack.data_array.attrs
        profile.attrs = {
            "long_name": str(attrs.get("long_name", "") or "intensity"),
            "units": str(attrs.get("units", "") or ""),
            "region_pixel": [x, y, width, height],
        }
        spectrum = Wave(profile, name=f"{wave.name or 'w'}_spectrum")._made_of(wave)
        add_step(
            spectrum, wave, "spectrum", "area_statistic", region_pixel=[x, y, width, height], statistic=statistic,
            **period_record(period),
        )
        return spectrum

    def MakeStack(images, values=None, unit=""):
        """MakeStack([a, b, c], [0, 120, 240], "deg"): images and stacks of one size after each other as one stack, as Make Stack does.

        values: the z axis, a number for each layer, in this unit; without them it is that of the images."""
        waves = list(images) if isinstance(images, (list, tuple)) else [images]
        if not waves:
            raise ValueError("MakeStack needs images: MakeStack([a, b, c]).")
        # Made as Make Stack makes it, in an experiment that is gone afterwards.
        made_in, items = Experiment(), []
        for number, wave in enumerate(waves):
            an_image(wave, "MakeStack")
            stack = console._stack_of(wave)
            if stack.is_4d:
                raise ValueError(f"MakeStack takes images and stacks: one chunk of 4D data, {wave.name or 'w'}[0] say.")
            items.append(made_in.add_stack(stack, name=wave.name or f"image {number + 1}"))
        stack = made_in.stack_items([item.item_id for item in items]).stack if len(items) > 1 else items[0].stack
        if values is not None:
            numbers = np.asarray(values, dtype=np.float64)
            if numbers.shape != (stack.n_images,) or not np.isfinite(numbers).all():
                raise ValueError(f"MakeStack: values need a number for each of the {stack.n_images} layers.")
            z = xr.DataArray(numbers, dims=("z",), attrs={"units": str(unit or "")})
            stack = ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name=stack.name, source_path=stack.source_path)
        elif unit:
            raise ValueError("MakeStack: a unit needs the values it belongs to, MakeStack([a, b], [0, 90], \"deg\").")
        elif note := only_numbered_note([item.stack for item in items]):
            print(f"MakeStack: {note.removeprefix(', ')}.")
        if note := one_turn_note([item.stack for item in items]):
            print(f"MakeStack: {note.removeprefix(', ')}.")
        sources = {f"image {number + 1}": operand(wave) for number, wave in enumerate(waves)}
        known = stack.data_array.attrs.get(STACKED_IMAGE_SOURCES_METADATA_KEY) if len(items) > 1 else None
        for entry in known or ():  # which dataset each was: that experiment is gone
            number = next((n for n, item in enumerate(items) if item.item_id == entry.get("source_item_id")), None)
            if number is not None:
                entry.pop("source_item_id")
                entry.pop("data_browser_path", None)
                wave = waves[number]
                if wave.item_id is not None and console.experiment.get(wave.item_id) is not None:
                    entry.update(source_item_id=wave.item_id, data_browser_path=console.experiment.item_path(wave.item_id))
        first = waves[0]
        wave = Wave(first._own(), name=f"{first.name or 'image'}_stack", item_id=first.item_id)._made_of(*waves)
        return with_step(
            stack, wave, "make_stack", "MakeStack", layers=[item.stack.n_images for item in items],
            **({} if values is None else {"values": numbers.tolist(), "unit": str(unit or "")}), sources=sources,
        )

    def Stitch(images, places, *, layers=None, factors=None, offsets=None, blend="soft", order=1, origin=None, without_rim=False):
        """Stitch([a, b, c], [(0, 0), (412, -7.5), (830.2, 3)]): images of neighbouring regions as one large map, as Stitch Images saves it.

        places: (x, y) of each image, in pixels to the right and down. Of stacks every layer is stitched; layers=[0, 2, 1]: one of each.
        One stack instead of a list: its layers are the pieces.
        factors, offsets: one for each image (value * factor + offset), or a list of them for each layer.
        blend: where images overlap "soft", "sharp" (one image, the nearest pixel) or "mean".
        origin: the values of the axes at the place (0, 0); without it those of the first image.
        without_rim: leave out the dark surroundings of a round field of view."""
        one = not isinstance(images, (list, tuple))
        waves = [images] if one else list(images)
        for wave in waves:
            an_image(wave, "Stitch")
        found = [console._stack_of(wave) for wave in waves]
        if any(stack.is_4d for stack in found):
            raise ValueError("Stitch takes images and stacks: one chunk of 4D data, w[0] say.")
        places = np.asarray(places, dtype=np.float64)
        if one:
            layers = list(range(found[0].n_images)) if layers is None else [int(layer) for layer in layers]
            found *= len(layers)
        elif layers is not None:
            layers = [int(layer) for layer in layers]
        if places.shape != (len(found), 2) or not np.isfinite(places).all():
            raise ValueError(f"Stitch needs a place (x, y) for each of the {len(found)} pieces.")
        if layers is not None and (
            len(layers) != len(found) or any(layer not in range(stack.n_images) for layer, stack in zip(layers, found))
        ):
            raise ValueError("Stitch: layers has the number of a layer of each stack, from 0.")
        for name, given in (("factors", factors), ("offsets", offsets)):
            if given is not None and np.shape(given)[-1:] != (len(found),):
                raise ValueError(f"Stitch: {name} needs a number for each of the {len(found)} pieces.")
        from pyathina.layer_places import layers_record
        from pyathina.stitching import energies_note, map_of, record_of

        spline = _spline(order)
        names = [f"layer {layer}" for layer in layers] if one else [wave.name or f"image {n + 1}" for n, wave in enumerate(waves)]
        if any(np.iscomplexobj(stack.data) for stack in found):
            print("Stitch: complex values: the amplitude.")
        settings = dict(factors=factors, offsets=offsets, blend=str(blend), order=spline, origin=origin, without_rim=bool(without_rim))
        result = session.long_work("Stitch", lambda progress: map_of(found, layers, places, names, **settings, progress=progress))
        if layers is None and (note := energies_note(found, names)):
            print(f"Stitch:{note}")
        sources = {f"image {number + 1}": operand(wave) for number, wave in enumerate(waves)}
        first = waves[0]
        wave = Wave(first._own(), name=f"{first.name or 'image'}_map", item_id=first.item_id)._made_of(*waves)
        return with_step(
            result, wave, "stitch_images", "Stitch", **record_of(places, layers, of_one_stack=one, **settings), sources=sources,
            layers_then=[layers_record(stack, wave.name or "") for wave, stack in zip(waves, found)],
        )

    def MagnetizationMap(xmcd, directions=None, grazing=16, along=True, worst=20, leave_out=(), anyway=False):
        """MagnetizationMap(xmcd, [0, 72, 144, 216, 288]): the direction and size of the magnetization in every pixel, from a stack of XMCD images.

        xmcd: finished XMCD images that lie on each other, a layer for each direction of the light, three at least.
        directions: where the light goes on each image in degrees, 0 to the right, 90 up; without them the z axis, when it is in degrees or radians.
        grazing: the angle between the light and the surface.
        along: True when the XMCD is positive where the magnetization points along the light.
        worst: directions known worse than so many degrees are left out.
        leave_out: layers to leave out, [3] say, numbered from 1.
        It prints three answers, and stops when one is doubtful, unless anyway=True. The maps go into a new folder."""
        an_image(xmcd, "MagnetizationMap")
        from pyathina import magnetization_map as maps

        stack = console._stack_of(xmcd)
        if directions is None:
            directions = maps.directions_of(stack)
            if not directions:
                raise ValueError("MagnetizationMap: the z axis is not in degrees. Give the directions of the light, one for each layer.")
        out = {leave_out} if np.ndim(leave_out) == 0 else set(leave_out)
        if not out <= set(range(1, stack.n_images + 1)):
            raise ValueError(f"MagnetizationMap: leave_out takes the numbers of layers, 1 to {stack.n_images}.")
        settings = maps.Settings(
            directions=tuple(None if one is None else float(one) for one in np.atleast_1d(directions)), grazing=float(grazing),
            along=bool(along), worst=float(worst), used=tuple(i + 1 not in out for i in range(stack.n_images)) if out else (),
        )
        try:
            result = session.long_work(f"Magnetization map: {stack.name}", lambda _progress: maps.magnetization_map(stack, settings))
        except maps.Refused as refused:
            raise ValueError(str(refused)) from None  # (its name says nothing to the user)
        for answer in result.answers:
            print(f"{maps.MARKS[answer.state]} {answer.question} {answer}")
        print(maps.AS_GIVEN)
        if not result.good and not anyway:
            doubts = "; ".join(str(answer) for answer in result.answers if answer.state == maps.ORANGE)
            raise ValueError(f"MagnetizationMap stopped: {doubts}. With anyway=True it saves the maps all the same.")
        name = xmcd.name or "xmcd"
        saved = maps.saved_maps(result, stack, operand(xmcd))
        for key, one in saved.items():
            one.name = f"{name}_m_{key}"
        return session.between_actions(lambda: kept_in_a_folder(f"{name}_{maps.FOLDER}", saved, "magnetization map"))

    def kept_in_a_folder(name: str, stacks: dict[str, ImageStack], kind: str) -> dict:
        """Stacks as datasets in a new folder: one step for Undo(), and no step in their history."""
        parent = console._current_folder_id()
        folder = console.experiment.create_folder(console._free_folder_name(name, parent), parent_id=parent)
        console._transaction.append(("folder_add", folder.folder_id))
        waves = {}
        for key, stack in stacks.items():
            item = console.experiment.add_stack(stack, name=stack.name, kind=kind, parent_id=folder.folder_id)
            console._transaction.append(("add", item.item_id))
            session._notify_changed(item)
            waves[key] = console._wave_for(item)
        named = ", ".join(wave.name for wave in waves.values())
        print(f"Saved in {console.experiment.folder_path(folder.folder_id)}: {named}")
        return waves

    def Run(macro, *values, **named):
        """Run("averaged", "w034.tif"): a macro of yours as its window runs it: what it returns become datasets. A list of files or datasets is a run for each."""
        from pyathina.macros import run_line

        run_line(console, macro, values, named)

    def Keep(wave, name=None):
        """Keep(w, name=None): w as a dataset of the experiment, under its own name or this one. (In a function: what is not kept or returned is gone at its end.)"""
        data = _storable_or_error(wave)
        called = str(name or getattr(wave, "name", "") or "wave")
        with console.on_the_way(called):
            return console._wave_for(console._add(data, called, wave))

    def Export(wave, file, overwrite=False):
        """Export(w, file): w as a file. A stack or image as .tif (its values) or as a picture (.png, .pdf …), a spectrum as .txt or .csv. In a folder it gets its own name.

        overwrite: write over a file that is there."""
        path = exported(wave, file, overwrite)
        print(f"{getattr(wave, 'name', '') or 'Exported'}: written to {path}")

    def exported(wave, file, overwrite: bool) -> Path:
        data = _storable_or_error(wave)
        path = Path(str(file)).expanduser().absolute()
        if is_folder(path):
            from pyathina.export_dialogs import file_name
            from pyathina.macros import Dataset, stem_of

            called = str(getattr(wave, "name", "") or "wave")
            path /= file_name(stem_of(Dataset("", called, called, called))) + (".txt" if np.ndim(data) == 1 else ".tif")
        suffix = path.suffix.casefold()
        if not is_folder(path.parent):
            raise FileNotFoundError(f"There is no folder {path.parent}.")
        if is_there(path) and not overwrite:
            raise FileExistsError(f"{path.name} is there already: Export(w, file, overwrite=True) writes over it.")
        own = wave._files if isinstance(wave, Wave) else ()
        if is_source_file(path, {*session.raw_files(), *(Path(file) for file in own if file)}):
            raise ValueError(f"{path.name} holds data that were loaded from it: choose another name.")
        if isinstance(wave, Wave) and isinstance(data, xr.DataArray):
            # No line of the console says so in the file: how the images lie since.
            data.attrs = _exchange_recorded(data.attrs, wave._da)
        name = getattr(wave, "name", "") or path.stem
        if isinstance(data, np.ndarray):
            data = xr.DataArray(data, dims=("index",)) if data.ndim == 1 else session._as_stack(data, name=name)
        elif data.ndim > 1:
            data = session._as_stack(data, name=name)
        if not isinstance(data, ImageStack):
            if suffix not in (".txt", ".csv"):
                raise ValueError("A spectrum is exported as text: give the file a name ending in .txt or .csv.")
            if not data.coords:
                data = data.assign_coords({data.dims[0]: np.arange(data.size, dtype=np.float64)})
            export_profile_item_txt(_unstored(name, profile=data), path)
            session.note_written(path)
            return path
        form = _PICTURES.get(suffix)
        if form is None:
            raise ValueError(f"Export writes {', '.join(sorted(_PICTURES))} files, not {suffix or 'one without a suffix'}.")
        if data.is_4d and form != "TIFF":
            raise ValueError("4D data are written as .tif, or chunk by chunk: w[0].")
        if data.n_images > 1 and form not in _OF_STACKS:
            raise ValueError(f"A stack cannot be a {form} picture: use .tif, .pdf, .gif or .webp, or one layer, w[0].")
        if np.iscomplexobj(data.data):
            raise ValueError("Export writes real values: abs(w), or np.angle(w), of complex ones.")
        from pyathina.image_export import export_image_item, joined_layers_text, metadata_file

        if form != "TIFF" and is_there(beside := metadata_file(path)) and not overwrite:
            raise FileExistsError(f"{beside.name} is there already: Export(w, file, overwrite=True) writes over it.")

        item = _unstored(name, stack=data)
        session.long_work("Export", lambda _progress: export_image_item(
            item, path, format_name=form, scope="stack" if data.is_4d or data.n_images > 1 else "image",
        ))
        session.note_written(path)
        joined = joined_layers_text(path, data.n_images)
        if joined:
            print(f"{path.name}: {joined}")
        return path

    def _storable_or_error(wave):
        from pyathina.wave_console import _storable

        data = _storable(wave)
        if data is None:
            raise TypeError("Only waves and arrays of numbers can be kept or exported.")
        return data

    return [
        told_shortly(command)
        for command in (
            Load, LoadTable, Scale, Drift, ApplyDrift, Shift, Warp, Normalise, Flatten, Background, RotateImage, Repeat, XMCD, Formula,
            Spectrum, MakeStack, Stitch, MagnetizationMap, Run, Keep, Export,
        )
    ]


def _with_values(stack: ImageStack, values: np.ndarray) -> ImageStack:
    """``stack`` with other values of the same size."""
    changed = stack.data_array.copy(data=values)
    changed.attrs = deepcopy(dict(stack.data_array.attrs))
    return ImageStack.from_xarray(changed, name=stack.name, source_path=stack.source_path)


def _unstored(name: str, *, stack: ImageStack | None = None, profile: xr.DataArray | None = None) -> ExperimentItem:
    """What the exports take: a dataset, here of no experiment."""
    return ExperimentItem("", name, stack, None, kind="wave", profile=profile)


def _size(stack: ImageStack) -> str:
    return " × ".join(str(value) for value in reversed(stack.data.shape))

