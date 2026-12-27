"""Every kind of file athina reads, declared once.

The Import window (its list, its Kind column, the files it greys out), drag
and drop, the file dialogs' filters, Load matching and the manual's table
of supported files (docs/file_formats.rst) all come from :data:`FORMATS`,
so they cannot disagree. The readers stay where they are (pyathina.io,
igor_io, stxm_hdr, project_io, stxm_fit); a format says how athina opens
it. Add a format here, with its reader, and everything else follows.

This module imports nothing from athina or Qt: the manual's build reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

# How athina opens a format.
LOAD = "load"  # Load, Load as stack, drag and drop: datasets in the Data Browser
BROWSE = "browse"  # Browse…: an experiment browser, its datasets dragged in
EXPERIMENT = "experiment"  # File > Open Experiment
TOOL = "tool"  # read by a tool, not imported (``tools`` names it)


@dataclass(frozen=True)
class FileFormat:
    """One kind of file: the name the Import window's Kind column shows, its
    extensions (lower case, with the dot), what athina makes of it and how
    it is opened."""

    name: str
    extensions: tuple[str, ...]
    gives: str
    opens: tuple[str, ...]
    # Load matching gathers it into a stack.
    match: bool = False
    # It can be a layer of a stack (Load as stack): images, not spectra.
    stack: bool = True
    # A folder of these loads as one stack (Load, Load as stack, drops).
    folder: bool = False
    # An ordinary picture (read with Pillow).
    picture: bool = False
    # An HDF5 file (HDF import profiles, Full HDF5 import).
    hdf5: bool = False
    # For TOOL: the tools that read it.
    tools: str = ""
    # More on how it opens (drops, Load), after the ways above.
    notes: str = ""
    # Files read with it, not on their own (an STXM scan's .xim images).
    companions: tuple[str, ...] = ()


FORMATS: tuple[FileFormat, ...] = (
    FileFormat(
        "Elmitec DAT", (".dat",),
        "Image or stack with calibrated axes and instrument metadata",
        (LOAD,), match=True, folder=True,
        notes="a .dat file of text columns loads as spectra",
    ),
    FileFormat(
        "TIFF", (".tif", ".tiff"),
        "Image or stack, a layer per page; an ImageJ hyperstack (TZYX) as 4D data",
        (LOAD,), match=True,
    ),
    FileFormat(
        "PNG", (".png",),
        "Picture; an animated PNG's frames become layers; 16-bit values kept",
        (LOAD,), match=True, picture=True,
    ),
    FileFormat("JPEG", (".jpg", ".jpeg"), "Picture", (LOAD,), match=True, picture=True),
    FileFormat(
        "GIF", (".gif",), "Picture; an animated GIF's frames become layers",
        (LOAD,), match=True, picture=True,
    ),
    FileFormat(
        "NumPy array", (".npy",), "Stack (z, y, x), or 4D data (t, z, y, x)",
        (LOAD,), match=True,
    ),
    FileFormat(
        "HDF5", (".h5", ".hdf5", ".hdf"),
        "2D to 4D datasets: the largest, or the one chosen; HDF import "
        "profiles map a beamline's layout. A raw SoftiMAX ptychography scan "
        "opens as its transmission map",
        (LOAD, BROWSE), match=True, hdf5=True,
    ),
    FileFormat(
        "NeXus", (".nxs",),
        "The images and spectra the file calls its data, with axes and units; "
        "also in HDF5 files of another ending",
        (LOAD, BROWSE), match=True, hdf5=True,
    ),
    FileFormat(
        "PtyPy reconstruction", (".ptyr",),
        "PtyPy reconstruction: its object, complex",
        (LOAD, BROWSE), match=True, hdf5=True,
    ),
    FileFormat(
        "STXM scan", (".hdr",),
        "STXM_Control scan or energy stack: the header with its .xim images",
        (LOAD,), match=True, folder=True, companions=(".xim",),
    ),
    # Not gathered by Load matching: an Igor wave may be a spectrum, which
    # cannot join a stack of images.
    FileFormat(
        "Igor wave", (".ibw",), "Igor binary wave: a 2D to 4D image or a 1D spectrum",
        (LOAD, BROWSE),
    ),
    FileFormat(
        "Igor experiment", (".pxp", ".h5xp"),
        "Igor experiment with its data folders: spectra and images",
        (EXPERIMENT, BROWSE),
        notes="Load and drag and drop browse it",
    ),
    FileFormat(
        "athina experiment", (".h5", ".hdf5"),
        "Your experiment: its folders, datasets, settings and windows",
        (EXPERIMENT, BROWSE),
        notes="dropped alone, it asks whether to open it or browse its datasets",
    ),
    FileFormat(
        "Spectrum (text)",
        (".txt", ".csv", ".tsv", ".asc", ".xas", ".xmu", ".nor", ".ref"),
        "Spectra in columns: x, then one or more spectra, each a 1D dataset; "
        "the line above the numbers names them (pyathina.text_spectra)",
        (LOAD, TOOL), stack=False,
        tools="STXM Reference fit (reference spectra), Spectral PCA (I₀)",
    ),
)


def suffixes(*, opens: str | None = None, **flags: bool) -> frozenset[str]:
    """The extensions of the formats opened as ``opens`` (any, when None)
    whose flags (``match``, ``folder``, ``picture``, ``hdf5``) are as
    given."""
    found: set[str] = set()
    for file_format in FORMATS:
        if opens is not None and opens not in file_format.opens:
            continue
        if any(getattr(file_format, flag) != value for flag, value in flags.items()):
            continue
        found.update(file_format.extensions)
    return frozenset(found)


def _imported(file_format: FileFormat) -> bool:
    return LOAD in file_format.opens or BROWSE in file_format.opens


# Loaded as datasets: images and stacks (pyathina.io.load_stack_auto,
# igor_io.load_ibw), and spectra in text files (pyathina.text_spectra).
LOADABLE_SUFFIXES = suffixes(opens=LOAD)
# Images and stacks: what pyathina.io.load_stack_auto reads.
STACK_SUFFIXES = suffixes(opens=LOAD, stack=True)
# Spectra in text files, each column a 1D dataset.
SPECTRUM_FILE_SUFFIXES = suffixes(opens=LOAD, stack=False)
# Opened in an experiment browser (Browse…).
BROWSABLE_SUFFIXES = suffixes(opens=BROWSE)
# What the Import window lists and drag and drop takes.
IMPORTABLE_SUFFIXES = LOADABLE_SUFFIXES | BROWSABLE_SUFFIXES
# Browsed, never loaded: Load and drops open these in a browser.
BROWSE_ONLY_SUFFIXES = BROWSABLE_SUFFIXES - LOADABLE_SUFFIXES
# Gathered into one stack by Load matching.
MATCHABLE_SUFFIXES = suffixes(opens=LOAD, match=True)
PICTURE_SUFFIXES = suffixes(picture=True)
HDF5_SUFFIXES = suffixes(hdf5=True)
# File > Open Experiment: athina's own, and Igor experiments.
EXPERIMENT_SUFFIXES = suffixes(opens=EXPERIMENT)
SPECTRUM_SUFFIXES = suffixes(opens=TOOL)


def _named(name: str) -> FileFormat:
    return next(file_format for file_format in FORMATS if file_format.name == name)


ATHINA_EXPERIMENT = _named("athina experiment")
IGOR_EXPERIMENT = _named("Igor experiment")
IGOR_EXPERIMENT_SUFFIXES = frozenset(IGOR_EXPERIMENT.extensions)


def format_for(suffix: str) -> FileFormat | None:
    """The imported format of an extension (``".dat"`` or ``"dat"``): the
    first that has it, as the Kind column names it."""
    key = str(suffix).casefold()
    if key and not key.startswith("."):
        key = "." + key
    for file_format in FORMATS:
        if _imported(file_format) and key in file_format.extensions:
            return file_format
    return None


def companion_of(suffix: str) -> FileFormat | None:
    """The format a file of this extension is read with (``.xim``: the STXM
    scan's header), if it is one's companion."""
    key = str(suffix).casefold()
    if key and not key.startswith("."):
        key = "." + key
    for file_format in FORMATS:
        if key in file_format.companions:
            return file_format
    return None


def kind_name(suffix: str) -> str | None:
    """The Import window's Kind for an extension (``".dat"`` or ``"dat"``):
    the first imported format that has it."""
    file_format = format_for(suffix)
    return None if file_format is None else file_format.name


# The Import window's Kind column, by extension.
KIND_NAMES: dict[str, str] = {
    suffix: name
    for suffix in sorted(IMPORTABLE_SUFFIXES)
    if (name := kind_name(suffix)) is not None
}

# The Import window's file list: patterns in both cases, as file systems
# that tell them apart need.
IMPORT_NAME_FILTERS: tuple[str, ...] = tuple(
    pattern
    for suffix in sorted(IMPORTABLE_SUFFIXES)
    for pattern in (f"*{suffix}", f"*{suffix.upper()}")
)


def dialog_filter(label: str, extensions) -> str:
    """One file dialog filter: ``"TIFF (*.tif *.tiff)"``."""
    patterns = " ".join(f"*{suffix}" for suffix in extensions)
    return f"{label} ({patterns})"


def dialog_filters(*filters: str, all_files: str = "last") -> str:
    """Filters for a file dialog, with All files ``"last"``, ``"first"``
    (the dialog then shows every file at first) or ``"none"``."""
    everything = ["All files (*)"]
    return ";;".join([
        *(everything if all_files == "first" else []),
        *filters,
        *(everything if all_files == "last" else []),
    ])


def _format_filters(opens: str) -> list[str]:
    return [
        dialog_filter(file_format.name, file_format.extensions)
        for file_format in FORMATS
        if opens in file_format.opens
    ]


def import_dialog_filter() -> str:
    """Every file Load takes, then one filter per format."""
    return dialog_filters(
        dialog_filter("Files athina imports", sorted(LOADABLE_SUFFIXES)),
        *_format_filters(LOAD),
    )


def browse_dialog_filter(all_files: str = "last") -> str:
    """Every file Browse… opens, then one filter per format."""
    return dialog_filters(
        dialog_filter("Browsable files", sorted(BROWSABLE_SUFFIXES)),
        *_format_filters(BROWSE),
        all_files=all_files,
    )


def open_experiment_dialog_filter() -> str:
    """File > Open Experiment: athina's and Igor's experiments."""
    return dialog_filters(
        dialog_filter("Experiments", [*ATHINA_EXPERIMENT.extensions, *IGOR_EXPERIMENT.extensions]),
        dialog_filter(ATHINA_EXPERIMENT.name, ATHINA_EXPERIMENT.extensions),
        dialog_filter(IGOR_EXPERIMENT.name, IGOR_EXPERIMENT.extensions),
    )


def save_experiment_dialog_filter() -> str:
    """Save Experiment As: athina's own format only."""
    return dialog_filters(dialog_filter(ATHINA_EXPERIMENT.name, ATHINA_EXPERIMENT.extensions))


def hdf5_dialog_filter(all_files: str = "last") -> str:
    return dialog_filters(
        dialog_filter("HDF5 files", sorted(HDF5_SUFFIXES)), all_files=all_files
    )


# Spectra in the order the format lists them (the dialog shows them so);
# the tools read text .dat files too, which Load takes for Elmitec images
# unless they are text.
SPECTRUM_SUFFIXES_ORDERED: tuple[str, ...] = tuple(
    suffix
    for file_format in FORMATS
    if TOOL in file_format.opens
    for suffix in file_format.extensions
) + (".dat",)


def spectrum_dialog_filter() -> str:
    return dialog_filters(dialog_filter("Spectra", SPECTRUM_SUFFIXES_ORDERED))


def how_opened(file_format: FileFormat, *, short: bool = False) -> str:
    """How a format is opened, in the manual's and the app's words; short,
    for the Import window's note."""
    ways: list[str] = []
    if LOAD in file_format.opens:
        if file_format.stack:
            ways.append("Load, Load as stack" if short else "Load, Load as stack, drag and drop")
        else:
            ways.append("Load" if short else "Load, drag and drop")
        if file_format.match:
            ways.append("Load matching")
        if file_format.folder:
            ways.append(
                "a folder of them is one stack" if short
                else "a folder of them loads as one stack"
            )
    if EXPERIMENT in file_format.opens:
        ways.append("File > Open Experiment")
    if BROWSE in file_format.opens:
        ways.append("Browse…")
    if file_format.notes:
        ways.append(file_format.notes)
    if TOOL in file_format.opens and not short:
        ways.append(f"read by {file_format.tools}")
    return "; ".join(ways)


def brief(file_format: FileFormat) -> str:
    """What you get, to its first stop: for the Import window's note."""
    text = file_format.gives
    for stop in (". ", "; "):
        text = text.split(stop, 1)[0]
    return text


def manual_table_lines() -> list[str]:
    """The manual's table of supported files (reStructuredText)."""
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 18 16 40 26",
        "",
        "   * - Files",
        "     - Kind",
        "     - What you get",
        "     - How to open them",
    ]
    for file_format in FORMATS:
        extensions = ", ".join(f"``{suffix}``" for suffix in file_format.extensions)
        lines += [
            f"   * - {extensions}",
            f"     - {file_format.name}",
            f"     - {file_format.gives}",
            f"     - {how_opened(file_format)}",
        ]
    return lines
