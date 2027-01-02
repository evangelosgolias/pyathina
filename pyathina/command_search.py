"""How Search Commands (⌘K) finds a command.

People look for a command by what it is called in their field, or in another
program: "flat field", "crop", "align", "dichroism". athina calls these
**Normalise By Image**, **Partition**, **Drift** and **XMC(L)D**, and the search
found nothing for 44 of 68 such words. So each command has the words of others
beside its own names (:data:`WORDS`), and the list shows which one it was found by.

:func:`find` is the search. It takes the words in any order, half typed, in other
forms (*averaging*, *averages*), in British or American spelling, written together
or apart. Only when nothing has all of them does it try a slip of the keyboard,
and then what has some of the words; :attr:`Answer.sure` is False for these, and
Return runs none of them at once.

To add a command: nothing is needed for it to be found by its name and its menu.
What else it is called goes into :data:`WORDS`, one phrase for each way to say it.
Only words that say what the command does: a search that opens the wrong thing is
worse than one that finds nothing. Where a word fits several commands and one of
them is meant, it goes into :data:`FIRST_FOR`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

# By command id, or by the name of the panel's button (the menus' Button entries; waves.* are those of Data).
WORDS: dict[str, tuple[str, ...]] = {
    # ------------------------------------------------------------------ data
    "display": ("open image", "view", "plot", "show image"),
    "browser_display": ("open image", "view", "plot", "show image"),
    "browser_info": ("header", "properties", "attributes", "info"),
    "browser_rename": ("change name",),
    "browser_remove": ("delete", "delete dataset", "remove dataset", "delete folder", "kill", "erase", "trash"),
    "browser_new_folder": ("mkdir", "create folder", "directory"),
    "browser_filter": ("search datasets", "find dataset"),
    "browser_duplicate": ("copy dataset",),
    "browser_make_stack": ("combine images", "merge images", "join images", "stack images", "image sequence", "build stack"),
    "metadata": ("header", "properties", "attributes", "info", "inspector", "history", "provenance", "processing steps", "source file"),
    "scaling": (
        "axis units", "calibrate axes", "pixel size", "calibrate pixels", "calibrate pixel size", "field of view", "µm per pixel", "micrometers", "microns",
        "energy scale", "set axes",
    ),
    "load_matching_files": ("import files", "wildcard", "file pattern"),
    "copy_active_image": ("duplicate image",),
    "plot_y_vs_x": ("one curve against another", "Display vs", "hysteresis loop", "XY plot", "parametric plot"),
    "graph_axes": ("axis range", "axis title", "axis label", "ticks", "tick labels", "limits", "scale of the axis", "Modify Axis"),
    "graph_curves": (
        "line width", "line style", "color of a curve", "markers", "symbols", "bars", "sticks", "fill",
        "offset a curve", "waterfall", "multiply a curve", "hide a curve",
    ),
    "graph_text": (
        "font", "font size", "text size", "letters", "bold", "italic", "underline", "strikethrough", "color of text", "text color",
        "text style", "title size", "legend font",
    ),
    "graph_legend": ("names of the curves", "key", "curve labels"),
    "duplicate_graph": ("copy graph", "clone", "duplicate window", "duplicate image", "same graph again"),
    "current_data_folder": ("go to folder", "change folder"),
    "equal_lateral_dimensions": ("same size", "same number of pixels", "crop to the same size", "trim"),
    "convert_angles_to_k": ("ARPES", "k space", "momentum conversion", "Brillouin zone"),
    "waves.make": ("new dataset", "new image", "create data", "empty image"),
    "waves.duplicate": ("copy dataset",),
    "waves.concatenate": ("merge", "join", "append data", "combine datasets"),
    "waves.split": ("cut in parts", "divide in parts"),
    "waves.redimension": ("change number of points", "data type", "float", "integer", "reshape"),
    "rotate": ("transpose", "swap axes", "exchange axes"),
    "waves.insert_points": ("add rows", "add columns", "pad"),
    "waves.delete_points": ("remove rows", "remove columns", "cut points"),
    "waves.compose": ("formula", "expression", "calculator", "wave assignment"),
    "waves.unwrap": ("phase jumps",),
    "waves.rotate": ("shift values", "wrap around"),
    "waves.scaling": ("axis units", "calibrate axes", "pixel size", "energy scale", "set scale"),
    "waves.rename": ("change name",),
    "waves.kill": ("KillWaves", "delete data", "remove data", "delete dataset", "remove dataset", "erase"),
    # ----------------------------------------------------------------- image
    "btn_insert_images": ("add layers", "add images to a stack"),
    "btn_append_images": ("add layers", "add images to a stack", "merge stacks", "join stacks"),
    "extract_layers": ("substack", "part of a stack", "subset of layers", "select layers", "crop energies"),
    "btn_extract_images_to_folder": ("split stack into images", "single images"),
    "btn_save_layer": ("keep one layer", "single image"),
    "btn_remove_images": ("delete layers", "delete images", "bad frames", "bad layers"),
    "unpack_to_sources": ("write the layers back into their datasets",),
    "average": ("mean image", "mean of a stack", "average images", "average frames", "merge frames"),
    "btn_average_delete_stack": ("mean image",),
    "btn_flip_stack": ("reverse order of layers", "reverse stack", "reverse energies", "invert z"),
    "rotate_image": ("turn image", "rotation angle", "rotate 90 degrees", "straighten", "flip image", "mirror image", "flip horizontally", "flip vertically"),
    "btn_rotate_image_from_metadata": ("field of view rotation", "turn image"),
    "bin": ("rebin", "downsample", "reduce pixels", "fewer pixels"),
    "resample": ("interpolate", "rescale", "resize", "number of pixels", "upsample"),
    "btn_partition_stack": ("crop", "crop to ROI", "crop region", "cut out a region", "trim", "clip"),
    "btn_partition_image": ("crop one layer", "cut out a region", "trim", "clip"),
    "btn_normalize_by_image": (
        "flat field", "flat fielding", "detector gain", "detector correction", "channelplate", "MCP", "white image", "reference image",
        "defocused image", "divide by image", "division", "shading correction", "illumination",
    ),
    "btn_normalize_by_line": ("I0", "I zero", "izero", "mirror current", "mesh current", "beam current", "ring current", "divide by spectrum"),
    "normalise_by_stack": ("divide stacks", "I0 stack", "flat field stack"),
    "centre_histogram": ("gaussian fit of the histogram",),
    "btn_image_calculation": (
        "image arithmetic", "image calculator", "image math", "subtract images", "subtraction of images", "divide images", "add images", "sum images",
        "multiply", "multiplication", "addition", "difference image", "ratio of images", "dark image", "dark frame", "formula", "expression",
    ),
    "btn_interactive_image_calculation": ("image arithmetic", "subtract images", "divide images", "difference image", "ratio of images"),
    "background": ("background subtraction", "subtract background", "polynomial background", "plane fit", "stripes", "tilt"),
    "btn_flatten_background": (
        "background subtraction", "uneven illumination", "illumination correction", "shading correction", "level image", "vignetting",
        "high pass",
    ),
    "filter": (
        "smooth", "denoise", "noise reduction", "remove noise", "median filter", "gaussian blur", "bilateral", "sharpen", "unsharp mask",
        "hot pixels", "dead pixels", "cosmic rays", "outliers", "spikes",
    ),
    "threshold": ("binary image", "binarize", "mask", "segmentation"),
    "edges": ("edge detection", "find edges", "contours", "outline", "sobel", "canny"),
    "second_derivative": ("Second Derivative and Curvature", "ARPES bands", "differentiate", "laplacian", "sharpen bands"),
    "fft": ("fourier transform",),
    "fft_filter": ("fourier filter", "periodic noise", "remove stripes", "mask in fourier space", "low pass", "high pass", "band pass", "notch filter"),
    "btn_rgb_to_grayscale": ("Color: RGB → Gray", "grayscale", "black and white", "convert color image"),
    "btn_grayscale_to_rgb": ("Color: Gray → RGB", "three color channels",),
    "complex_extract": ("magnitude", "phase", "real part", "imaginary part", "ptychography"),
    "complex_phase_ramp": ("phase tilt", "ptychography"),
    "complex_combine": ("magnitude and phase", "real and imaginary"),
    "repeat_processing": ("batch", "same steps on other data", "apply to many", "recipe", "macro", "reprocess"),
    # ----------------------------------------------------------------- drift
    "auto_drift": (
        "align images", "alignment", "image registration", "register stack", "shift correction", "stabilize", "undrift", "StackReg", "feature tracking",
        "phase correlation", "subpixel shifts",
    ),
    "btn_align": ("align images", "alignment", "image registration", "register stack", "correct drift"),
    "btn_auto_align": ("align images", "alignment", "image registration", "register stack"),
    "btn_apply_saved_drift": ("same shifts on another stack", "align like another stack", "copy drift"),
    "manual_drift": ("align by hand", "alignment by hand", "shift images"),
    "btn_set_manual_anchor": ("align by hand",),
    "btn_drift_image": ("align one image", "shift one image"),
    "btn_cascade_drift": ("align the following images",),
    "btn_linear_drift": ("even drift", "interpolate drift"),
    "btn_global_reference_drift": ("align to one image", "register to a reference"),
    "btn_save_global_reference": ("reference image for the alignment",),
    "restore_drift_backup": ("undo drift", "undo processing", "original data", "revert image"),
    # ------------------------------------------------------------------ view
    "range_panel": ("brightness", "contrast", "histogram", "image histogram", "image range", "color scale", "levels", "limits", "colormap", "LUT"),
    "save_view": ("keep zoom", "copy zoom", "same region"),
    "apply_view": ("paste zoom", "same region", "same zoom"),
    "save_display_defaults": ("grab default", "grab window settings", "grab display range", "copy contrast", "copy colormap", "same look"),
    "apply_display_settings": ("apply settings", "apply grabbed settings", "apply display settings", "paste contrast", "paste colormap", "same look", "same contrast"),
    "square_image": ("aspect ratio", "square pixels"),
    "info_cursor": ("pixel value", "coordinates", "readout", "value under the mouse"),
    "drawing_tools": ("scale bar", "annotate", "annotation", "text on image", "text on graph", "annotate graph", "arrow", "label", "color wheel", "rectangle", "draw"),
    "linked_view": ("synchronize windows", "compare images", "side by side", "same zoom", "same layer", "link or unlink graph sliders"),
    "overlay": (
        "transparency", "opacity", "transparent", "alpha", "compare images", "compare two images", "blink",
        "flicker", "swipe", "wipe", "fade", "blend", "crossfade", "superimpose", "difference of images", "before and after",
        "move one image onto another",
    ),
    "stitch_images": (
        "mosaic", "panorama", "tile", "tiles", "tiling", "merge images", "large map", "combine images", "neighbouring images",
        "join images", "montage", "stage positions", "blend overlaps",
    ),
    "rgb_composite": ("overlay", "merge channels", "false color", "element overlap", "color overlay"),
    "new_figure": (
        "figure for a paper", "paper", "publication", "panels", "panel letters", "page layout", "layout", "figure page", "multi-panel figure",
        "arrange graphs", "a b c",
    ),
    "slice_viewer": ("3D data", "volume", "cube", "orthogonal slices", "ARPES", "band map", "cross section"),
    "measure_distance": (
        "image measurements", "length", "size", "ruler", "width", "measure angle", "protractor", "mark distance", "mark angle",
        "length on the image", "annotate length", "annotate angle", "edit marks", "clear marks", "set scale", "show scale", "remove scale",
        "scale of measured distances", "reciprocal space", "reciprocal distance", "1/distance",
    ),
    # -------------------------------------------------------------- profiles
    "z_profile": (
        "spectrum", "XAS", "XANES", "NEXAFS", "EXAFS", "absorption spectrum", "spectrum of a region", "energy scan", "region of interest",
        "time trace", "field series", "hysteresis loop", "LEEM I(V)", "LEED I(V)", "IV curve", "reflectivity", "EDC",
    ),
    "line_profile": ("line scan", "cross section", "line cut", "intensity along a line", "MDC"),
    "line_slice": ("cut through a stack", "cross section of a stack", "reslice", "kymograph", "line through all layers"),
    "xps_profile": (
        "photoemission spectrum", "XPS spectrum", "binding energy", "kinetic energy", "photon energy", "work function", "start voltage", "STV",
        "dispersive plane",
    ),
    "saved_profiles_overview": ("spectra of this image",),
    "btn_draw_line": ("region of interest", "select"),
    "btn_draw_rectangle": ("region of interest", "select area", "box"),
    "btn_draw_circle": ("region of interest", "select area"),
    "btn_draw_ellipse": ("region of interest", "select area"),
    "btn_draw_polygon": ("region of interest", "select area", "lasso"),
    "btn_draw_clear": ("remove region of interest", "delete ROI"),
    "save_graph": ("keep graph", "recreate window"),
    "export_graphics": ("export figure", "save figure", "publication", "save picture", "print", "PNG", "SVG", "PDF", "dpi"),
    # ------------------------------------------------------------- magnetism
    "xmcd": (
        "XMCD", "XMLD", "dichroism", "magnetic circular dichroism", "linear dichroism", "asymmetry", "magnetic contrast", "circular left and right",
        "difference over sum", "magnetization image", "polarization",
    ),
    "interactive_xmcd": (
        "iXMC(L)D", "iXMCD", "dichroism", "linear dichroism", "asymmetry", "align two images", "magnetic contrast", "warp", "circular left and right",
    ),
    "btn_xmcd_combinations": ("XMCD of all pairs", "all pairs", "dichroism of all pairs"),
    "btn_split_stack_xmcd": ("Split Stack XMC(L)D", "XMCD of two halves", "dichroism of two halves"),
    "btn_random_sample_xmcd": ("Random Sample XMC(L)D", "XMCD of random halves", "dichroism of random halves", "noise estimate"),
    "sum_rules": ("spin moment", "orbital moment", "magnetic moment", "magnetization in µB"),
    "inspect_moment_maps": ("fit of one pixel", "pixel spectra", "spin moment", "orbital moment"),
    "domain_segmentation": ("magnetic domains", "domain area", "count domains"),
    "domain_polar": ("magnetic domains", "azimuthal plot"),
    "angle_histogram": ("rose plot", "domain directions", "distribution of angles", "magnetic domains"),
    "arrow_map": ("vector map", "vectors", "quiver", "magnetization direction", "spin direction"),
    "xmld": ("XMLD", "linear dichroism", "antiferromagnet", "Néel vector", "spin axis", "polarization angle", "domains"),
    "magnetization_map": (
        "vector map", "azimuth", "azimuth series", "magnetization direction", "magnetization vector", "vector magnetometry",
        "3D magnetization", "spin direction", "out of plane", "rotate the sample", "direction of the light", "XMCD",
    ),
    "btn_inspect_xmld": ("linear dichroism", "fit of one pixel"),
    # ------------------------------------------------------------------ STXM
    "stxm_od": ("absorbance", "Beer-Lambert", "transmission to absorption", "I0"),
    "stxm_map": ("chemical map", "pre-edge", "difference of two energies"),
    "stxm_reference_fit": (
        "thickness", "linear combination", "stack fit", "composition maps", "quantitative maps", "component maps", "oxidation state",
    ),
    "stxm_spectrum": ("absorbance spectrum", "absorption spectrum"),
    "btn_stxm_composite": ("overlay", "element overlap"),
    # -------------------------------------------------------------- analysis
    "btn_formula": ("formula", "calculate"),
    "btn_normalize_average": ("normalize spectrum",),
    "btn_zero_average": ("subtract mean", "normalize spectrum"),
    "btn_normalize_mean": ("normalize spectrum", "edge jump"),
    "btn_normalize_max": ("normalize spectrum", "peak to one"),
    "btn_smoothing": ("Savitzky-Golay", "smooth spectrum", "denoise spectrum", "noise reduction"),
    "btn_baseline": ("background of a spectrum", "subtract background"),
    "btn_background": ("background of a spectrum", "subtract background", "linear background", "Shirley", "Tougaard"),
    "stitch_spectra": (
        "stitching", "stitch", "merge spectra", "join spectra", "combine spectra", "concatenate", "energy windows", "dispersive plane",
        "wide spectrum", "survey", "overlap", "stitch layers",
    ),
    "peak_fit": (
        "curve fit", "fit curve", "fit spectrum", "gaussian", "lorentzian", "voigt", "Doniach-Sunjic", "doublet", "satellites", "peak position",
        "FWHM", "peak width", "line shape", "Shirley", "Tougaard", "core level", "deconvolution", "XANES", "arctan step", "edge step", "Fermi edge",
        "binding energy",
    ),
    "quantify": ("quantification", "concentration", "composition", "stoichiometry", "atomic percent", "cross sections", "sensitivity factors"),
    "xps_reference": ("binding energies", "periodic table", "Auger", "spin-orbit splitting", "element lines", "absorption edges"),
    "spectral_pca": (
        "principal components", "k-means", "clustering", "classification", "classify pixels", "machine learning", "eigenspectra", "multivariate", "SVD",
    ),
    "pca_background": ("low rank", "sparse", "separate moving objects"),
    "particle_analysis": ("analyze particles", "grains", "islands", "nanoparticles", "size distribution", "count particles", "watershed", "area"),
    "chunks_combine": ("time series", "temperature series", "series of stacks"),
    "chunks_t_profile": ("time trace", "time series", "delay scan", "pump probe"),
    "chunks_tz_map": ("time series",),
    # ------------------------------------------------- windows and the program
    "processing": ("toolbox", "tools"),
    "workplace_spaces": ("workspace", "tidy windows", "arrange windows", "group windows", "virtual desktop"),
    "tasks": ("progress", "running"),
    "shortcut_cheatsheet": ("keys", "hotkeys"),
    "shortcuts": ("change keys", "hotkeys"),
    "manual": ("documentation", "help", "tutorial"),
    "whats_new": ("release notes", "changes", "version"),
    "report_problem": ("bug", "crash", "help", "contact", "e-mail", "email"),
    "check_updates": ("new version", "upgrade"),
    "close_window": ("close",),
    "zoom_window": ("maximize",),
    # ---------------------------------------------------- File, Edit, Scripts
    "action_open_example": ("demo", "sample data", "test data", "tutorial", "learn", "try athina"),
    "action_new_experiment": ("start again", "empty experiment"),
    "action_open_experiment": ("load experiment", "pxp", "h5"),
    "action_save_experiment": ("store",),
    "action_revert_experiment": ("discard changes",),
    "action_cleanup_experiment": ("file size", "memory", "free space", "large datasets"),
    "action_scan_list": (
        "scans", "ScanID", "scan number", "beamline", "beamtime", "watch folder", "monitor folder", "new files", "new images", "raw", "raw data",
        "lab book", "labbook", "logbook", "notes on scans", "measurement log", "running scan", "import scan", "preview of images",
        "star", "mark a scan", "summary of the beamtime", "beamtime report", "live spectrum",
    ),
    "action_show_import": (
        "load files", "load image", "load stack", "stack from files", "load spectrum", "open image", "open TIFF", "open data", "read files", "h5", "HDF5", "dat",
        "Elmitec", "UView", "SoftiMAX",
    ),
    "action_browse_experiment": ("copy from another experiment", "take datasets from a file"),
    "action_import_table": (
        "csv", "tsv", "json", "text", "text file", "ASCII", "columns", "columns of numbers", "delimited", "separator", "decimal comma", "spreadsheet",
        "excel", "import table", "import text",
    ),
    "action_hdf_import_profile": ("beamline files", "NeXus", "HDF5 paths"),
    "action_supported_files": ("file formats", "file types"),
    "action_export_image": ("save as TIFF", "save image", "save stack", "tif", "PNG", "JPEG", "GIF", "movie", "animation", "video"),
    "action_export_profiles": (
        "profile as TXT", "export profile as TXT", "save spectrum", "save profile", "export spectrum", "export curves", "1D data", "ASCII", "text file",
        "CSV", "spreadsheet",
    ),
    "action_undo": ("take back",),
    "action_preferences": (
        "settings", "options", "dark mode", "light mode", "theme", "autosave", "default colormap", "configuration", "file names of a scan",
        "file name pattern", "ScanID pattern", "wildcards",
    ),
    "action_new_notebook": ("notes", "lab book", "logbook"),
    "action_my_macros": (
        "macro", "script", "batch", "batch processing", "automate", "automation", "many files", "chain of operations", "sequence of steps", "own command",
        "user function", "procedure", "workflow", "pipeline", "plugin", "new macro", "edit macro",
    ),
    "action_macro_from_history": (
        "macro from steps", "write macro", "record macro", "recorder", "recipe", "same steps for other files", "reproduce", "steps as Python",
        "copy as Python", "processing steps", "script from history",
    ),
    "action_python_console": ("terminal", "command line", "IPython", "Igor", "Igor console", "script"),
    "action_start_jupyter": ("notebook", "JupyterLab"),
}

# Of the commands a word fits, the one that is meant by it.
FIRST_FOR: dict[str, tuple[str, ...]] = {
    "action_save_experiment": ("save",),
    "action_save_experiment_as": ("save as",),
    "action_open_experiment": ("open",),
    "action_scan_list": ("scan", "scan list", "scans", "ScanID"),
    "action_new_notebook": ("log",),
    "browser_make_stack": ("stack", "make stack", "combine"),
    "manual": ("manual", "help"),
    "metadata": ("metadata", "history",),
    "browser_info": ("metadata",),
    "stxm_od": ("OD",),
    "sum_rules": ("moment", "moments"),
    "rgb_composite": ("composite", "RGB"),
    "new_figure": ("figure", "figures", "paper", "panels", "publication", "page layout", "layout", "panel letters"),
    "shortcut_cheatsheet": ("shortcuts", "keyboard shortcuts", "keys"),
    "window_title": ("title",),
    "action_show_import": ("import", "import data", "import files", "import images", "load", "load data", "load files", "open file"),
    "action_import_table": ("csv", "json", "columns", "excel", "import csv", "import text", "table"),
    "browser_remove": ("delete", "remove"),
    "waves.kill": ("delete", "remove"),
    "copy_active_image": ("copy", "copy image"),
    "auto_drift": ("drift", "align", "align stack", "registration", "drift panel"),
    "xmcd": ("XMCD", "XMC(L)D"),
    "xmld": ("XMLD",),
    "magnetization_map": ("azimuth", "azimuths", "magnetization direction", "magnetization"),
    "arrow_map": ("vector map",),
    "domain_segmentation": ("domains", "domain"),
    "xps_profile": ("XPS",),
    "rotate_image": ("rotate", "rotation", "turn"),
    "btn_image_calculation": ("calculate", "math", "add", "subtract", "multiply", "divide", "difference", "ratio"),
    "scaling": ("scale", "scaling", "units", "FOV", "field of view"),
    "z_profile": ("spectrum", "spectra", "z", "profile"),
    "peak_fit": ("fit", "fit peaks", "fit spectrum", "peak fit"),
    "line_profile": ("line", "image profile"),
    "btn_draw_rectangle": ("ROI", "region", "region of interest"),
    "particle_analysis": ("count", "particles"),
    "tip:zoom": ("zoom",),
    "average": ("average", "mean image"),
    "btn_partition_stack": ("crop", "crop image", "cut", "trim"),
    "btn_normalize_by_image": ("normalize", "normalize image", "flat field"),
    "btn_normalize_average": ("normalize", "normalize spectrum"),
    "action_export_profiles": ("save spectrum", "export spectrum"),
    "browser_new_folder": ("new folder", "folder"),
    "stxm_reference_fit": ("thickness",),
}

# Names that say more than the menu's, for a row that stands alone.
NAMES = {
    "btn_xmcd_combinations": "XMC(L)D of all pairs (Combinations)",
    "btn_toggle_comb_metadata": "XMC(L)D: Pair Labels",
    "waves.rotate": "Rotate Values (shift them round)",
    "save_graph": "Save graph: keep the image or graph in front",
    "new_figure": "New figure, with panels (a), (b) … for a paper",
}

# Commands that change the data in front as soon as they are chosen, without a
# question: Return first chooses them, a second one runs them.
AT_ONCE = frozenset({
    "btn_rotate_image_from_metadata",
    "btn_align", "btn_auto_align", "btn_apply_saved_drift", "btn_drift_image", "btn_cascade_drift", "btn_linear_drift",
    "btn_global_reference_drift", "btn_flip_stack", "btn_insert_images", "btn_append_images", "centre_histogram",
    "restore_drift_backup", "chunks_swap",
})

# Commands that write or replace the experiment, or close a window: so too,
# unless their name is typed ("sampling" is not "sample data").
BY_NAME = frozenset({"action_new_experiment", "action_open_example", "action_save_experiment", "close_window"})

# What a greyed command waits for, where it is not just an image window.
_MANUAL = "manual drift switched on (in the Drift Correction panel)"
NEEDS = {
    "equal_lateral_dimensions": "two or more images selected in the Data Browser",
    "chunks_combine": "two or more stacks selected in the Data Browser",
    "fft_filter": "an image selected in the Data Browser",
    "convert_angles_to_k": "an image or stack, in front or selected",
    "slice_viewer": "a stack, in front or selected",
    "btn_flip_stack": "a stack in front", "btn_average_delete_stack": "a stack in front",
    "restore_drift_backup": "a backup of the image in front",
    "btn_apply_saved_drift": "a drift-corrected dataset selected in the Data Browser, and a stack in front",
    "btn_set_manual_anchor": _MANUAL, "btn_linear_drift": _MANUAL, "btn_save_global_reference": _MANUAL,
    "btn_drift_image": "an anchor set in manual drift", "btn_cascade_drift": "an anchor set in manual drift",
    "btn_show_global_reference": "a reference saved in manual drift", "btn_global_reference_drift": "a reference saved in manual drift",
    "complex_extract": "complex data in front", "complex_phase_ramp": "complex data in front",
    "repeat_processing": "a dataset with processing steps, and another image",
    "info_cursor": "an image or a graph in front", "saved_profiles_overview": "an image with saved profiles",
    "plot_y_vs_x": "two curves selected in the Data Browser",
    "graph_axes": "an image or a graph in front", "graph_curves": "a graph of profiles in front", "graph_text": "an image or a graph in front", "graph_legend": "a graph with named curves in front",
    "duplicate_graph": "an image or the graph of a saved profile in front",
    "save_graph": "an image or the graph of a saved profile in front", "export_graphics": "an image window", "sum_rules": "two spectra or energy stacks",
    "action_undo": "something to take back in the window in front", "action_redo": "something undone in the window in front",
    "action_revert_experiment": "an experiment that has a file", "action_export_image": "an image",
    "action_export_profiles": "a saved profile selected in the Data Browser, or its graph in front",
    "action_copy_jupyter_command": "a running Jupyter kernel", "action_stop_jupyter": "a running Jupyter kernel",
}

# Where a command is that no menu has.
PLACES = {
    "display": "Data Browser", "metadata": "Data Browser", "scaling": "Data Browser",
    "current_data_folder": "Data Browser", "browser_rename": "Data Browser", "browser_remove": "Data Browser",
    "browser_new_folder": "Data Browser", "browser_details": "Data Browser", "browser_filter": "Data Browser",
    "browser_duplicate": "Data Browser", "browser_make_stack": "Data Browser", "browser_display": "Data Browser",
    "browser_info": "Data Browser",
}
# The same function twice: the search lists the other one.
TWINS = {"browser_display": "display"}

# What is done with the mouse, or in a window of its own: (id, what to do, page of the manual, words).
TIPS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "tip:roi_stats", "Mean of a region: drag a rectangle on the image, click inside it, ROI stats", "basics/image_window.html",
        ("statistics", "ROI statistics", "wave stats", "average intensity", "mean value", "standard deviation", "std", "region of interest"),
    ),
    (
        "tip:zoom", "Zoom: drag a rectangle on the image, click inside it, Expand", "basics/image_window.html",
        ("zoom in", "enlarge", "magnify", "magnification"),
    ),
    (
        "tip:autoscale", "Whole image again: double-click beside the image", "basics/image_window.html",
        ("autoscale", "auto scale", "zoom out", "reset zoom", "fit to window", "full view"),
    ),
    (
        "tip:colormap", "Colormap: right-click the color bar of an image", "how_to_display_export.html",
        ("change colormap", "color map", "color table", "palette", "LUT", "false color", "reverse colormap"),
    ),
    (
        "tip:compare", "Compare spectra: drag saved profiles from the Data Browser onto a graph", "basics/z_profile.html",
        ("overlay spectra", "add curve", "append curve", "append to graph", "AppendToGraph", "several spectra in one graph"),
    ),
    (
        "tip:axis", "Axis, title or legend of a graph: right-click it, or double-click its numbers, a title or a name in the legend", "how_to_axes_legend.html#graph-look",
        ("axis title", "axis label", "axis range", "ticks", "tick marks", "minor ticks", "decimals", "legend", "graph frame", "Modify Axis",
         "ModifyGraph", "SetAxis", "rename curve", "text size", "font size", "grid lines", "subscript", "superscript", "Greek letters", "special characters",
         "show legend", "hide axis labels", "hide numbers", "noLabel", "reverse axis", "invert axis", "graph title",
         "remove title", "order of curves", "sort legend"),
    ),
    (
        "tip:calibrate", "Calibrate energies: Process ▾ > Calibrate energy… in the window of a spectrum", "how_to_peak_fitting.html",
        ("energy calibration", "calibrate the energy axis", "energy shift", "shift spectrum", "Fermi level"),
    ),
    (
        "tip:backup", "Back up a dataset: right-click it in the Data Browser, Back up dataset", "basics/data_browser.html",
        ("backup", "make backup", "back up", "save a copy", "safety copy"),
    ),
    (
        "tip:sort", "Sort datasets: click a column title of the Data Browser", "basics/data_browser.html",
        ("sort by name", "sort by date", "sort by size", "order of datasets"),
    ),
    (
        "tip:notes", "Note of a dataset or folder: Metadata window, Dataset note", "basics/metadata.html",
        ("comment", "write a note", "remark", "folder note"),
    ),
)


@dataclass(frozen=True)
class Entry:
    """What the search looks at of a command: its names (its own, and the
    menu's), its place in the menus, what others call it, and the words that
    mean it before all others."""

    names: tuple[str, ...]
    place: str = ""
    others: tuple[str, ...] = ()
    first_for: tuple[str, ...] = ()


@dataclass(frozen=True)
class Found:
    """A command that fits. ``rank``: 0 the word means it, 1 its whole name, 2
    another name, 3 and 4 these begin so, 5 to 7 they contain it; ``more``: how
    many words more they have; ``word``: the other name it was found by;
    ``named``: its whole name was typed, letter by letter."""

    index: int
    rank: int
    more: int = 0
    word: str = ""
    named: bool = False

    @property
    def group(self) -> int:
        """The rank, a command's own name and the words of others alike."""
        return (self.rank + 1) // 2 if self.rank < 7 else 3


@dataclass(frozen=True)
class Answer:
    """``sure``: every word was found as it was typed. Else ``note`` says what
    was looked for instead. ``words``: what to look up in the manual.
    ``trusted``: up to which rank a command is what is meant. One word that a
    command only has somewhere in its names is too vague ("frames"), and a
    plain one even at their beginning ("images")."""

    fitting: tuple[Found, ...]
    sure: bool
    words: str
    note: str = ""
    trusted: int = 6


class _Word(NamedTuple):
    plain: str  # small letters, without accents
    spelled: str  # in the American spelling
    stem: str  # without its ending


_FILLERS = frozenset("an and are at by can do does for from how in into is it my of off on or please that the this to want with".split())
_PLAIN = frozenset(  # left out when nothing has all the words: "crop stack", "add scale bar"
    "add apply change create data dataset do edit find function get image layer make map new open picture put run save see set show stack start "
    "tool use wave".split()
)
_COUNTS = frozenset("a between each i some two".split())  # words in "I(V)", and none in a sentence
_SPELLING = (
    (r"^(behavi|col|fav|harb|lab|neighb|vap)ou", r"\1o"), (r"^grey", "gray"),
    (r"^(cent|fib|lit|met|micromet|millimet|nanomet)re(s?)$", r"\1er\2"), (r"^centr(ed|ing)$", r"center\1"),
    (r"lys(e|es|ed|er|ing)$", r"lyz\1"), (r"is(e|es|ed|er|ing|ation|ations|able)$", r"iz\1"),
)


_KEPT = ("composite",)  # not a composition
_IRREGULAR = {"analysis": "analyze", "analyses": "analyze", "axes": "axis", "maxima": "maximum", "spectra": "spectrum"}


def _stem(word: str) -> str:
    """The word without its ending: averaging, averaged, averages, average."""
    word = _IRREGULAR.get(word, word)
    if len(word) > 4 and word.endswith("ies"):
        word = f"{word[:-3]}y"
    elif len(word) > 4 and word.endswith(("sses", "xes", "ches", "shes", "zes")) and not word.endswith("izes"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word in _KEPT:
        return word
    for ending, least in (("ation", 3), ("ment", 5), ("ion", 5), ("ing", 3), ("ed", 3)):
        rest = word[: -len(ending)]
        if word.endswith(ending) and len(rest) >= least:
            if ending in ("ing", "ed") and len(rest) > 3 and rest[-1] == rest[-2] and rest[-1] not in "aeiouls":
                rest = rest[:-1]  # cropping, fitted
            word = rest
            break
    if len(word) > 5 and word.endswith("ate"):
        return word[:-3]
    if len(word) > 4 and word.endswith("at"):
        return word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


@lru_cache(maxsize=8192)
def words(text: str) -> tuple[_Word, ...]:
    """The words of a text."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char)).casefold()
    plain = plain.replace("\u03bc", "u")  # the micro sign, too: NFKD makes it this letter
    result = []
    for word in re.findall(r"[^\W_]+", plain):
        spelled = word
        for british, american in _SPELLING:
            spelled = re.sub(british, american, spelled)
        result.append(_Word(word, spelled, _stem(spelled)))
    return tuple(result)


@lru_cache(maxsize=8192)
def _content(text: str) -> tuple[_Word, ...]:
    """The words that say something: "average of the layers", "average layers"."""
    return tuple(word for word in words(text) if word.plain not in _FILLERS) or words(text)


def _asked(query: str) -> tuple[_Word, ...]:
    """The same of what is typed: "how do I subtract two images"."""
    typed = _content(query)
    if len(words(query)) > 2:
        typed = tuple(word for word in typed if word.plain not in _COUNTS) or typed
    return typed


def _same(typed: _Word, word: _Word) -> bool:
    return typed.spelled == word.spelled or typed.stem == word.stem


def _begun(typed: _Word, word: _Word) -> bool:
    """The word, or its beginning: half typed."""
    return word.plain.startswith(typed.plain) or word.spelled.startswith(typed.spelled) or typed.stem == word.stem


@lru_cache(maxsize=65536)
def _fit(typed: tuple[_Word, ...], text: tuple[_Word, ...]) -> tuple[int, int] | None:
    """How the typed words fit a text (0: it is the text, 1: it begins so, 2:
    it has them all), and how many words more the text has."""
    more = len(text) - len(typed)
    if more >= 0:
        if all(map(_same, typed[:-1], text)):
            last = text[len(typed) - 1]
            if more == 0 and _same(typed[-1], last):
                return 0, 0
            if _begun(typed[-1], last):
                return 1, more
        if all(any(_begun(one, word) for word in text) for one in typed):
            return 2, more
    # Written together, or apart: flatfield, z profile, gray scale.
    one = "".join(word.spelled for word in typed)
    if len(one) < 4:
        return None
    for first in range(len(text)):
        together = ""
        for last in range(first, len(text)):
            together += text[last].spelled
            if last == first and len(typed) == 1:
                continue  # one word with one word: looked at above
            if together == one or _stem(together) == _stem(one):
                whole = first == 0 and last == len(text) - 1
                return (0 if whole else 1 if first == 0 else 2), len(text) - 1 - last + first
            if len(typed) == 1 and len(together) > len(one):
                if together.startswith(one):
                    return (1 if first == 0 else 2), len(text) - 1 - last + first
                break
    return None


def _found(typed: tuple[_Word, ...], index: int, entry: Entry) -> Found | None:
    spelled = [word.spelled for word in typed]
    named = any(spelled == [word.spelled for word in _content(one)] for one in (*entry.names, *entry.first_for))
    meant = next((one for one in entry.first_for if _fit(typed, _content(one)) == (0, 0)), None)
    if meant is not None:
        return Found(index, 0, 0, "" if any(_fit(typed, _content(one)) for one in entry.names) else meant, named)
    best = None
    for one in entry.names:
        fit = _fit(typed, _content(one))
        if fit is not None:
            best = min(best or (9, 0, ""), (1 + 2 * fit[0], fit[1], ""))
    for one in entry.others:
        fit = _fit(typed, _content(one))
        if fit is not None:
            best = min(best or (9, 0, ""), (2 + 2 * fit[0], fit[1], one))
    if best is None and entry.names:
        fit = _fit(typed, _content(f"{entry.names[0]} {entry.place}"))
        best = None if fit is None else (7, fit[1], "")
    return None if best is None else Found(index, *best, named)


def _all_that_fit(typed: tuple[_Word, ...], entries: list[Entry]) -> list[Found]:
    return [one for one in (_found(typed, index, entry) for index, entry in enumerate(entries)) if one is not None]


def _slips(typed: str, word: str) -> int:
    """Letters too many, missing, wrong or in the wrong order."""
    before, row = [], list(range(len(word) + 1))
    for i, char in enumerate(typed, 1):
        earlier, before, row = before, row, [i]
        for j, other in enumerate(word, 1):
            least = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (char != other))
            if i > 1 and j > 1 and char == word[j - 2] and typed[i - 2] == other:
                least = min(least, earlier[j - 2] + 1)
            row.append(least)
    return row[-1]


def _nearest(word: str, known: set[str]) -> str:
    """The word that is meant by a slip of the keyboard, or the same again."""
    if len(word) < 5:
        return word
    allowed = 1 if len(word) < 10 else 2
    near = ((_slips(word, one), one) for one in known if one[0] == word[0] and abs(len(one) - len(word)) <= allowed)
    slips, one = min(near, default=(9, word))
    return one if slips <= allowed else word


def _plain(word: _Word) -> bool:
    return word.plain in _PLAIN or word.plain.removesuffix("s") in _PLAIN


def _some_that_fit(typed: tuple[_Word, ...], entries: list[Entry]) -> list[Found]:
    """What has some of the words, best first. A word that few commands have
    counts more: "average layers" is about the average."""
    asked = [word for word in typed if not _plain(word)] or list(typed)
    there: list[dict[_Word, str]] = []  # of each entry: the words it has, and where ("": in a name)
    for entry in entries:
        has: dict[_Word, str] = {}
        for text, shown in [(one, "") for one in entry.names] + [(one, one) for one in entry.others]:
            for word in asked:
                if word not in has and any(_begun(word, other) for other in _content(text)):
                    has[word] = shown
        there.append(has)
    count = {word: sum(word in has for has in there) for word in asked}
    worth = {word: 1.0 / count[word] if 0 < count[word] <= 12 else 0.0 for word in asked}
    values = [(sum(worth[word] for word in has), index) for index, has in enumerate(there)]
    most = max((value for value, _index in values), default=0.0)
    if not most:
        return []
    kept = sorted((one for one in values if one[0] >= 0.5 * most), key=lambda one: (-one[0], one[1]))[:12]
    return [
        Found(index, 8, place, there[index][max(there[index], key=worth.get)]) for place, (_value, index) in enumerate(kept)
    ]


def find(query: str, entries: list[Entry]) -> Answer:
    """The entries that fit, each with how well (in their order: who shows
    them sorts them)."""
    query = " ".join(query.split())
    typed = _asked(query)
    if not typed:  # nothing, or only signs
        return Answer(tuple(Found(index, 1) for index, entry in enumerate(entries) if query in " ".join(entry.names)), True, query)
    fitting = _all_that_fit(typed, entries)
    by_place = fitting if all(one.rank == 7 for one in fitting) else []  # "image average": only with the menu's words
    if fitting and not by_place:
        sure = any(len(word.plain) > 1 for word in typed) or min(one.rank for one in fitting) < 3  # (not "C+ C-")
        return Answer(tuple(fitting), sure, query, trusted=6 if len(typed) > 1 else 2 if _plain(typed[0]) else 4)
    every = {word for entry in entries for text in (*entry.names, entry.place, *entry.others) for word in words(text)}
    known = {word.plain for word in every if len(word.plain) > 4}
    meant = query
    for one in typed:
        if not any(_begun(one, word) for word in every):
            instead = _nearest(one.plain, known)
            meant = re.sub(rf"(?i)(?<!\w){re.escape(_as_typed(one, query))}(?!\w)", instead, meant)
    if meant != query:
        fitting = _all_that_fit(_asked(meant), entries)
        if fitting:
            return Answer(tuple(fitting), False, meant, f"Nothing is called “{query}”. These are for “{meant}”.")
    typed = _asked(meant)
    telling = tuple(word for word in typed if not _plain(word))
    if telling and telling != typed:
        fitting = _all_that_fit(telling, entries)
        if fitting:
            said = " ".join(_as_typed(word, meant) for word in telling)
            return Answer(tuple(fitting), False, meant, f"Nothing has all these words. These are for “{said}”.")
    if by_place:
        return Answer(tuple(by_place), False, query)
    fitting = _some_that_fit(typed, entries)
    return Answer(tuple(fitting), False, meant, "Nothing has all these words. These have some of them." if fitting else "")


def _as_typed(word: _Word, query: str) -> str:
    """The word as it stands in the query, with its capitals and accents."""
    return next((one for one in re.findall(r"[^\W_]+", query) if words(one)[:1] == (word,)), word.plain)
