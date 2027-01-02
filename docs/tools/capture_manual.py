"""Render the manual's screenshots from the real interface.

Run from the repository root:

    python docs/tools/capture_manual.py            # every screenshot
    python docs/tools/capture_manual.py preferences-saving   # only these

Uses offscreen Qt, isolated preferences and synthetic example data; it never
opens a user's experiment. Writes PNG captures with numbered badges to
``docs/_static/manual``; each page explains the numbers under the figure.
The pictures of the page on axes, titles and drawing: ``capture_axes.py``.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import h5py
import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy import ndimage

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina.app import MainWindow  # noqa: E402
from pyathina.models import ImageStack  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "_static" / "manual"
# Names given on the command line: write only those images.
ONLY = set(sys.argv[1:])
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#c04b13"

app = QApplication([])
app.setStyle("Fusion")
window = MainWindow()
window._suppress_close_save_prompt = True
window.resize(560, 700)
window.show()


def settle(ms: int = 350) -> None:
    QTest.qWait(ms)
    for _ in range(12):
        app.processEvents()


def anchor(widget, target) -> QPoint:
    """Badge position: a QPoint in widget coordinates, or a child widget.

    Small controls get the badge on their top-right corner so their label
    stays readable; large areas get it inside their top-left corner.
    """
    if isinstance(target, QPoint):
        return target
    if isinstance(target, tuple):  # (child widget, point inside it)
        child, offset = target
        return child.mapTo(widget, offset)
    origin = target.mapTo(widget, QPoint(0, 0))
    if target.height() <= 48:
        return QPoint(origin.x() + target.width() - 2, origin.y() + 2)
    # Large areas: inside the top-right corner, where content is sparse.
    return QPoint(origin.x() + target.width() - 30, origin.y() + 18)


def capture(name: str, widget, title: str, notes: list) -> None:
    """Save ``name.png``: the window with numbered badges.

    ``notes`` are ``(target, label, explanation)``; the manual repeats the
    explanations, in the same order, as the numbered list under the figure.
    """
    if ONLY and name not in ONLY:
        return
    settle()
    pixmap = widget.grab()
    badges(pixmap, [anchor(widget, note[0]) for note in notes], widget.width(), widget.height())
    pixmap.save(str(OUT / f"{name}.png"))
    print("wrote", name, title, flush=True)


def capture_beside(name: str, widgets, title: str, notes: list, gap: int = 12) -> None:
    """Like capture, for windows side by side, left to right, with a
    transparent gap; ``notes`` are ``(index of the window, target, label,
    explanation)``."""
    if ONLY and name not in ONLY:
        return
    settle()
    grabs = [widget.grab() for widget in widgets]
    width = sum(grab.width() for grab in grabs) + gap * (len(grabs) - 1)
    height = max(grab.height() for grab in grabs)
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    lefts, left = [], 0
    for grab in grabs:
        painter.drawPixmap(left, 0, grab)
        lefts.append(left)
        left += grab.width() + gap
    painter.end()
    points = [
        anchor(widgets[index], target) + QPoint(lefts[index], 0)
        for index, target, *_rest in notes
    ]
    badges(pixmap, points, width, height)
    pixmap.save(str(OUT / f"{name}.png"))
    print("wrote", name, title, flush=True)


def badges(pixmap, points, width: int, height: int) -> None:
    """Numbered badges at ``points``, kept inside ``width`` × ``height``."""
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    font = QFont("Helvetica")
    font.setPixelSize(13)
    font.setBold(True)
    painter.setFont(font)
    radius = 11
    for index, point in enumerate(points, 1):
        x = min(max(point.x(), radius + 2), width - radius - 2)
        y = min(max(point.y(), radius + 2), height - radius - 2)
        painter.setPen(QPen(QColor("white"), 2))
        painter.setBrush(QColor(ACCENT))
        painter.drawEllipse(QPoint(x, y), radius, radius)
        painter.setPen(QColor("white"))
        painter.drawText(
            QRectF(x - radius, y - radius, 2 * radius, 2 * radius),
            int(Qt.AlignmentFlag.AlignCenter),
            str(index),
        )
    painter.end()


def save_plain(name: str, widget) -> None:
    if ONLY and name not in ONLY:
        return
    settle(150)
    widget.adjustSize()
    widget.grab().save(str(OUT / f"{name}.png"))
    print("wrote", name, flush=True)


# ---------------------------------------------------------------- data
# Synthetic, clearly not measurements.
yy, xx = np.mgrid[-1:1:150j, -1:1:200j]
domains = np.tanh(6 * np.sin(9 * xx + 3 * np.sin(5 * yy)))
energy = np.linspace(700.0, 720.0, 21)
peak = np.exp(-((energy - 709.0) / 2.0) ** 2)
values = np.asarray(
    [100 + 22 * domains * p + 8 * np.cos(8 * yy) + 3 * xx for p in peak], dtype=np.float32
)


def calibrated(array, name, z=None, z_label="Photon energy", z_units="eV"):
    coords = {"y": np.linspace(0, 15, array.shape[1]), "x": np.linspace(0, 20, array.shape[2])}
    coords["z"] = z if z is not None else np.arange(array.shape[0], dtype=float)
    da = xr.DataArray(array, dims=("z", "y", "x"), coords=coords)
    for axis, label, unit in (("x", "X", "µm"), ("y", "Y", "µm"), ("z", z_label, z_units)):
        da.coords[axis].attrs.update(long_name=label, units=unit)
    return ImageStack.from_xarray(da, name=name)


browser = window.workspace
experiment = window.experiment
folder = experiment.create_folder("Fe L3 edge")
window.set_current_data_folder(folder.folder_id)
stack_id = window.add_stack_to_experiment(calibrated(values, "Fe_L3_stack", z=energy))
cplus = values[8] + 6 * domains
cminus = values[8] - 6 * domains
xmcd_folder = experiment.create_folder("XMCD", parent_id=experiment.root_folder_id)
window.set_current_data_folder(xmcd_folder.folder_id)
cp_id = window.add_stack_to_experiment(
    calibrated(cplus[np.newaxis], "C_plus", z_label="layer", z_units="index")
)
cm_id = window.add_stack_to_experiment(
    calibrated(cminus[np.newaxis], "C_minus", z_label="layer", z_units="index")
)
window.set_current_data_folder(folder.folder_id)
window._refresh_browser(select_id=stack_id)

tmp = tempfile.TemporaryDirectory(prefix="pyathina-manual-")
root = Path(tmp.name) / "Beamtime_2026"
root.mkdir()
for index in range(3):
    np.save(root / f"scan_{index + 1:02}.npy", values[index])
sample_h5 = root / "beamline_scan.h5"
with h5py.File(sample_h5, "w") as h5:
    h5.create_dataset("/scan/detector/images", data=values[:6])
    h5.create_dataset("/scan/axes/photon_energy", data=energy[:6]).attrs["units"] = "eV"
    h5.create_dataset("/scan/axes/sample_y", data=np.linspace(0, 15, 150))
    h5.create_dataset("/scan/axes/sample_x", data=np.linspace(0, 20, 200)).attrs["units"] = "um"
    h5.create_dataset("/scan/meta/polarization", data=b"C+")
    h5.create_dataset("/scan/meta/exposure", data=0.5).attrs["units"] = "s"

# ------------------------------------------------------------- 1 import
browser.set_root_path(str(root))
browser.import_window.resize(560, 640)
browser.show_import_window()
settle()
iw = browser.import_window
model, tree = browser.file_model, browser.file_tree
selection = tree.selectionModel()
from PyQt6.QtCore import QItemSelectionModel  # noqa: E402

parent = tree.rootIndex()
for row in range(model.rowCount(parent)):
    index = model.index(row, 0, parent)
    if model.fileName(index).startswith("scan_"):
        selection.select(
            index,
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
tree.setFocus()
browser.root_edit.setText("~/Data/Beamtime_2026")  # readable example path
browser.pattern_edit.setText("scan_*")
capture(
    "import",
    iw,
    "Import files, stacks and experiments",
    [
        # Top-left corner: on the right edge the badge would cover the label.
        ((browser.btn_set_root, QPoint(0, 2)), "Set root","Open the selected folder, or pick one. Your experiment is not affected."),
        (browser.file_tree, "Select files", "Click one file; Shift- or Cmd-click several."),
        (browser.pattern_group, "Load files by name", "Files whose names match a pattern become one stack."),
        (browser.btn_load_selected, "Load", "Each selected file becomes its own dataset."),
        (browser.btn_load_stack, "Load as stack", "Compatible files become the layers of one stack."),
        (browser.btn_browse_experiment, "Browse…", "Open another .h5 experiment and drag datasets into yours."),
    ],
)
iw.hide()

# --------------------------------------------------------------- 2 hdf5
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog  # noqa: E402

dialog = HDF5ImportProfileDialog()
dialog.resize(1000, 640)
dialog.show()
dialog.load_sample_file(sample_h5)
dialog.profile_name.setText("My beamline")
settle(600)
dialog.tree.expandAll()
set_active = next(b for b in dialog.findChildren(type(dialog.btn_open_sample)) if b.text() == "Set active")
capture(
    "hdf5-profile",
    dialog,
    "Teach athina your HDF5 layout",
    [
        (dialog.btn_open_sample, "Open HDF5 file…", "Pick one of your files: athina guesses the data, axes and metadata."),
        (dialog.tree, "File structure", "Browse the groups and datasets to check the guess."),
        (dialog.data_path, "Image data", "Path of the 2D/3D image dataset. Every field stays editable."),
        (dialog.metadata_table, "Metadata", "Scalars and short texts to keep, with your labels and units."),
        (set_active, "Save and Set active", "Name it, Save profile, then Set active: Import uses it for .h5 files."),
    ],
)
dialog.close()

# ------------------------------------------------------- 3 data browser
browser.btn_details.setChecked(True) if browser.btn_details.isCheckable() else None
if not browser.details_tabs.isVisible():
    browser.btn_details.click()
browser.details_tabs.setCurrentIndex(1)
window.resize(560, 760)
window._refresh_browser(select_id=stack_id)
settle()
capture(
    "data-browser",
    window,
    "The Data Browser: your experiment",
    [
        (browser.current_folder_status, "Current folder", "New data lands here. Set it with Folder > Set current folder."),
        (browser.btn_folder_menu, "Buttons", "Display, Folder and Actions menus, Details, Import, console, Spaces, shortcuts."),
        ((browser.data_tree, QPoint(230, 150)), "Datasets and folders", "Select to inspect, double-click to display, drag to reorganise."),
        ((browser.data_tree.header(), QPoint(200, 10)), "Column titles", "Click to sort; right-click for columns and every sort order."),
        (browser.details_tabs.tabBar(), "Details", "Preview, Inspector (axes, units, metadata) and History."),
    ],
)
save_plain("browser-header-menu", browser.build_column_menu())

# ------------------------------------------------------------ 4 metadata
from pyathina.workspace import MetadataDialog  # noqa: E402

meta = MetadataDialog(experiment.get(stack_id))
meta.resize(640, 560)
meta.note_edit.setPlainText("Domain contrast strongest at 709 eV.")
meta.show()
capture(
    "metadata",
    meta,
    "Metadata and notes",
    [
        (meta.metadata_view, "Everything recorded", "Searchable: axes, units, source, acquisition values and processing history."),
        (meta.note_edit, "Your note", "Observations that travel with the dataset."),
        (meta.btn_save_note, "Save note", "Stores the note; save the experiment to keep it."),
    ],
)
meta.close_without_asking()  # it would ask whether to save the note

# --------------------------------------------------------- 5 image window
window.display_experiment_item(stack_id)
display = window.stack_display_windows[stack_id]
window._set_active_window(stack_id, display)
display.resize(820, 640)
display.set_frame(8)
display.btn_hist.setChecked(True)
viewer = display.viewer
viewer.set_rectangle_roi(QRectF(2.0, 2.0, 5.0, 4.0))
viewer.marquee.set_marquee(QRectF(11.0, 7.0, 6.0, 5.0))
settle()


def view_point(x: float, y: float) -> QPoint:
    scene = viewer.plot.vb.mapViewToScene(QPointF(x, y))
    return viewer.mapTo(display, viewer.mapFromScene(scene))


capture(
    "image-window",
    display,
    "Image window: contrast, marquee and ROI",
    [
        (display.btn_hist, "Hist", "Histogram row: contrast buttons, Lock and numeric limits."),
        (display.btn_auto_contrast, "Auto · µ±3σ", "Contrast from the visible area, or from the marquee while Hist is on."),
        ((display.chk_tight_area, QPoint(40, 3)), "1:1 · Tight", "Square pixels; window kept fitted to the image."),
        (display.slider, "Layers", "Drag, type a layer, or scroll over the image."),
        (view_point(14.0, 7.0), "Marquee", "Drag to draw. Click inside for zoom, profiles, stats, partition."),
        (view_point(4.5, 2.0), "ROI", "Shift-drag to draw. Click inside for its menu; Shift-click outside removes it."),
        ((display.btn_save_graph, QPoint(-9, 5)), "Save graph", "Keep the window as it is; Graph > Saved Graphs opens it again."),
    ],
)
save_plain("marquee-menu", viewer.marquee.build_menu())
save_plain("roi-menu", viewer.build_roi_menu())
viewer.marquee.clear_marquee()

# ------------------------------------------- 5a export graphics (⇧⌘E)
from pyathina import figure_export  # noqa: E402
from pyathina.export_dialogs import ExportGraphicsDialog  # noqa: E402

if not ONLY or "export-graphics" in ONLY:
    shown_range = viewer.plot.vb.viewRange()
    viewer.plot.vb.setRange(rect=QRectF(10.0, 6.0, 6.0, 4.5), padding=0.0)
    export_dialog = ExportGraphicsDialog(
        Path("~/Figures/domains"),
        window_size_pt=figure_export.window_size_pt(viewer),
        window_font_pt=display._axis_font_pt(),
        square_pixels=True,
        measure=display.measure_figure,
        title=display.windowTitle(),
        parent=display,
    )
    export_dialog.show()
    capture(
        "export-graphics",
        export_dialog,
        "Export graphics",
        [
            (export_dialog.cmb_format, "Format", "PNG, TIFF, JPEG: pixels. PDF, SVG: text and lines as vectors."),
            (export_dialog.cmb_units, "Size", "Width and height in cm, inches or points, or the window's size."),
            ((export_dialog.chk_square, QPoint(export_dialog.chk_square.sizeHint().width() + 12, 4)), "Square pixels", "The height follows the width and the area in view."),
            (export_dialog.cmb_dpi, "Resolution", "Pixels per inch: 300 to 600 for print."),
            (export_dialog.cmb_font, "Text size", "The axis labels and numbers, in points."),
            ((export_dialog.lbl_output, QPoint(export_dialog.lbl_output.fontMetrics().horizontalAdvance(export_dialog.lbl_output.text()) + 14, 4)), "Output", "The figure's size, and its pixels."),
        ],
    )
    export_dialog.close()
    viewer.plot.vb.setRange(
        xRange=shown_range[0], yRange=shown_range[1], padding=0.0
    )

# ------------------------------------------------------- 5a cursor A
from pyathina.info_cursor import info_cursor_for  # noqa: E402

display.btn_hist.setChecked(False)
viewer.roi.hide()
cursor = info_cursor_for(display)
cursor.show()
cursor.move_to(12.2, 6.1)
second = cursor.cursors.cursors["B"]
second.show()
second.move_to(6.0, 12.0)
settle()
capture(
    "cursor-a",
    display,
    "Cursors A to D (⌘I)",
    [
        ((cursor.bar.badge, QPoint(9, -12)), "Place and value", "x and y, to read or to type, the value, column and row, the layer."),
        ((cursor.bar.lbl_pair, QPoint(-10, 8)), "The pair", "Δx, Δy and the distance from A to B."),
        ((cursor.cursors.strip.letters["D"], QPoint(32, 9)), "Waiting letters", "Drag one onto the image, or click it."),
    ],
)
second.hide()
cursor.hide()

# ------------------------------------------------------ 5b drawing tools
window.toggle_drawing_tools(display)
palette = window.drawing_palette
layer = viewer.drawing_layer
# A saved z-profile, marked where it was measured (removed after the figure).
from pyathina.analysis import ANALYSIS_METADATA_KEY  # noqa: E402

source_name = experiment.get(stack_id).name
zprof = xr.DataArray(peak, dims=("z",), coords={"z": energy})
zprof.attrs[ANALYSIS_METADATA_KEY] = {
    "schema_version": 2,
    "analysis_type": "z_profile",
    "source": {"item_id": stack_id, "name": source_name},
    "geometry": {"type": "rectangular_roi", "physical": [15.4, 1.6, 3.4, 2.8]},
    "result": {"x_label": "Photon energy", "y_label": "Mean"},
}
zprof_item = experiment.add_profile(zprof, name=f"{source_name}_zprof", kind="z profile")
window._annotate_saved_analysis(zprof_item, show_on_source=True)
for record in (
    {"kind": "text", "points": [[0.8, 0.8]], "text": "Domain wall",
     "style": {"line_color": "#ffffff", "fill_color": "#000000",
               "fill_opacity": 0.55, "font_size": 17, "bold": True}},
    {"kind": "line", "points": [[4.2, 2.6], [7.4, 5.4]],
     "style": {"line_color": "#ffd60a", "line_width": 3, "arrow_end": True}},
    {"kind": "polygon",
     "points": [[14.6, 7.6], [18.6, 7.0], [19.2, 11.2], [15.2, 11.8]],
     "style": {"line_color": "#ff4fd8", "line_width": 2.5,
               "fill_color": "#ff4fd8", "fill_opacity": 0.25}},
    {"kind": "scalebar", "pin": "window", "points": [[0.95, 0.93]],
     "anchor": [1.0, 0.5], "length": 5.0},
    {"kind": "ellipse", "points": [[8.8, 4.2], [13.6, 8.2]],
     "style": {"line_color": "#00e5ff", "line_width": 2.5, "dash": "dash"}},
):
    layer.add_record({"pin": "image", **record})
from pyathina.measurement_marks import mark_to_drawing  # noqa: E402

for mark in (  # measurement marks on the layer shown
    {"type": "distance", "points": [[8.6, 12.6], [14.6, 10.4]]},
    {"type": "angle", "points": [[6.4, 13.0], [4.2, 9.6], [2.2, 13.0]]},
):
    layer.add_record(mark_to_drawing({"layer": 8, **mark}), select=False)
layer.select([next(item.object_id for item in layer.items() if item.kind == "ellipse")])
settle()
capture("drawing", display, "Drawing on the image", [])
capture(
    "drawing-tools",
    palette,
    "Drawing tools",
    [
        (palette.tool_buttons["arrow"], "Tools", "Select, text, line, arrow, rectangle, ellipse, polygon."),
        (palette.btn_add_scale_bar, "Keys", "A scale bar or a color wheel in a corner of the image."),
        (palette.spin_width, "Style", "Line, fill, arrow heads and text of the selection and of new objects."),
        (palette.btn_pin_window, "Pin to", "Image: stays on its feature. Window: keeps its place."),
        (palette.btn_delete, "Arrange", "Front, back, duplicate, delete, undo, redo."),
        (palette.btn_clear_all, "Clear all", "Everything drawn on the image; ⌘Z brings it back."),
    ],
)
window._remove_items_now([experiment.get(zprof_item.item_id)])
layer.select_all()
layer.delete_selected()  # the dataset keeps no drawing
window.toggle_drawing_tools()
viewer.roi.show()
display.btn_hist.setChecked(True)

# ------------------------------------------------------ 5b rotate image
window._set_active_window(stack_id, display)
window.open_image_rotation()
rotation = window.image_rotation_windows[stack_id]
rotation.resize(600, 560)
rotation.set_angle(20.0)
rotation.update_preview()
rotation.plot.autoRange()
capture("image-rotation", rotation, "Rotate image", [])
rotation.close()

# ------------------------------------------------------------ 6 profilers
panel = window.processing_window
panel.resize(560, 470)
panel.show()
window.processing.select_tab("profilers")
p = window.processing
capture(
    "profilers-tab",
    panel,
    "Profilers: pick a shape and a profile",
    [
        (p.lbl_profile_target, "Target", "The image the profilers use: check it first."),
        (p.draw_shape_buttons["line"], "ROI Draw", "Line for line and plane profiles; an area for a z-profile."),
        (p.btn_z_profile, "Plot z-profile", "Intensity in the area, layer by layer.  Key: Z"),
        (p.btn_line_profile, "Plot line profile", "Intensity along the line.  Key: L"),
        (p.btn_line_slice, "Plot plane profile", "The line through every layer, as an image.  Key: P"),
    ],
)
panel.hide()

# ------------------------------------------------------------- 7 z-profile
window._set_active_window(stack_id, display)
window.plot_z_profile()
z_window = window.z_profile_window
z_window.resize(820, 560)
z_window.show()
capture(
    "z-profile",
    z_window,
    "Z-profile: a spectrum from an area",
    [
        (z_window.btn_set_z_scale, "Set scale", "Calibrate the horizontal axis."),
        (z_window.btn_measure, "Measure", "Two cursors for positions and differences."),
        (z_window.btn_process, "Process", "Peak fitting, baseline, smoothing, normalization."),
        (QPoint(420, 330), "Live curve", "Follows the ROI as you move it. The red line marks the current layer."),
        (z_window.btn_save_profile, "Save", "Keeps the curve and its ROI in the Data Browser."),
    ],
)
z_window.hide()

# ---------------------------------------------------------- 8 line profile
viewer.remove_area_selection()
viewer._set_line_roi_points(QPointF(3.0, 4.0), QPointF(16.0, 11.0))
viewer.set_line_profile_defined(True)
window.launch_line_profile_shortcut()
line_window = window.line_profile_window
line_window.resize(820, 540)
line_window.show()
capture(
    "line-profile",
    line_window,
    "Line profile: intensity along a line",
    [
        (line_window.spin_profile_width, "Width", "Pixels averaged across the line. Wider = less noise."),
        (line_window.btn_point_trace, "Point trace", "The mouse over the graph shows its point on the image."),
        (line_window.btn_measure, "Measure", "Two cursors for distances and intensity differences."),
        (line_window.btn_process, "Process", "Peak fitting, baseline, background, smoothing."),
        (QPoint(420, 320), "Live curve", "Drag the line's ends or body on the image; the curve follows."),
        (line_window.btn_save_profile, "Save", "Keeps the curve and the line in the Data Browser."),
    ],
)

# ------------------------------------------------------ 8a point trace
line_window.btn_measure.setChecked(True)
trace_x = line_window._x
trace_y = float(np.mean(line_window._y))
line_window._move_crosshair(0, float(trace_x[-1]) * 0.25, trace_y)
line_window._move_crosshair(1, float(trace_x[-1]) * 0.6, trace_y)
trace_box = line_window.point_trace.view_box
line_window.point_trace._mouse_moved(
    trace_box.mapViewToScene(
        QPointF(float(trace_x[-1]) * 0.85, float(np.mean(trace_box.viewRange()[1])))
    )
)
trace_dots = {kind: (x, y) for x, y, kind in viewer.point_trace_dots()}
capture(
    "point-trace",
    display,
    "Point trace on the image",
    [
        (view_point(*trace_dots["hover"]) + QPoint(-14, -14), "Mouse", "The point of the graph under the mouse."),
        (view_point(*trace_dots["cursor1"]) + QPoint(-14, -14), "Cursors", "With Measure on: cursor 1 (red) and cursor 2 (blue)."),
    ],
)
line_window.btn_measure.setChecked(False)
line_window.point_trace.eventFilter(
    line_window.point_trace._viewport, QEvent(QEvent.Type.Leave)
)
line_window.hide()

# --------------------------------------------------------- 9 plane profile
window._set_active_window(stack_id, display)
viewer._set_line_roi_points(QPointF(3.0, 4.0), QPointF(16.0, 11.0))
viewer.line_roi.show()
viewer.set_line_profile_defined(True)
window.plot_line_slice(source_display=display)
plane = window.line_slice_window
plane.resize(820, 600)
plane.show()
settle(600)
reverse = plane.btn_reverse_line
save_plane = plane.btn_save_profile
capture(
    "plane-profile",
    plane,
    "Plane profile: a line through every layer",
    [
        (QPoint(330, 330), "Distance × layer image", "Across: distance along the line. Up: layer (energy, time…)."),
        (reverse, "Reverse", "Flip the direction of the line."),
        (plane.btn_point_trace, "Point trace", "The mouse over the slice shows its distance on the image."),
        (save_plane, "Save", "Keeps the slice as an image dataset."),
    ],
)
plane.hide()

# ---------------------------------------------------------------- 10 xmcd
panel.resize(560, 420)
panel.show()
window.processing.select_tab("xmcd")
capture(
    "magnetism-tab",
    panel,
    "Magnetism: XMC(L)D",
    [
        (p.btn_calculate_xmcd, "XMC(L)D", "(w1 − w2)/(w1 + w2) for two selected images, or a 2-layer stack.  Key: X"),
        (p.btn_interactive_xmcd, "iXMC(L)D", "Align, scale and inspect before saving.  Key: Shift+X"),
        (p.btn_sum_rules, "Sum rules", "Orbital and spin moments from two helicity spectra."),
    ],
)
panel.hide()
experiment_items = {item.name: item for item in experiment.items()}
window._select_xmcd_sources = lambda **_kw: (experiment_items["C_plus"], experiment_items["C_minus"])
window.open_interactive_xmcd()
ixmcd = next(iter(window._interactive_xmcd_windows.values()))
ixmcd.resize(860, 640)
ixmcd.show()
settle(600)
factor = ixmcd.spin_factor
capture(
    "ixmcd",
    ixmcd,
    "Interactive XMCD",
    [
        (factor, "Factor", "Scales w2 before (w1 − f·w2)/(w1 + f·w2)."),
        (ixmcd.chk_zero, "Zero in ROI", "Finds the factor from a place without magnetic signal."),
        (ixmcd.spin_drift, "Drift px", "Arrow keys move w2 by this many pixels."),
        (ixmcd.btn_show_stats, "Stats", "Mean, spread and RMS (inside the ROI if one is drawn)."),
        (ixmcd.btn_save, "Save XMCD", "Saves the result with factor, drift and statistics."),
    ],
)
ixmcd.close()
del window._select_xmcd_sources  # the XMCD further down has images of its own

# -------------------------------------------------------------- 11 spaces
window.show_workplace_spaces()
spaces = window.spaces_panel
spaces.resize(360, 480)
window.create_workplace_space = getattr(window, "create_workplace_space")
state = window._workplace_spaces_state()
state["spaces"] = [{"name": "Main"}, {"name": "Fe L3 spectra"}, {"name": "XMCD"}]
window._refresh_spaces_panel()
spaces.set_orphans(2, 2)  # two windows in no space, hidden in this view
capture(
    "spaces",
    spaces,
    "Spaces: groups of windows",
    [
        (spaces.btn_new, "New", "Create a space. Every window you open joins the selected space."),
        ((spaces.list_spaces, QPoint(150, 30)), "Your spaces", "Click to switch; double-click to rename."),
        ((spaces.btn_orphans, QPoint(14, 34)), "All · Orphans", "Show every window, or those in no space. Amber with a count: orphans are hidden."),
        ((spaces.lbl_window, QPoint(250, 44)), "Move windows", "Shift-click a space to move the top window there; Alt-click pins it."),
    ],
)
spaces.hide()

# ---------------------------------------------------------- 12 shortcuts
window.toggle_shortcut_cheatsheet()
sheet = window.shortcut_cheatsheet
sheet.resize(640, 640)
sheet.show()
capture(
    "shortcuts",
    sheet,
    "Keyboard shortcuts (⇧⌘H)",
    [
        (QPoint(320, 30), "Filter", "Type a word, a key like shift+d, or press a shortcut to find it."),
        (QPoint(320, 330), "Everything in one place", "Command keys, general keys and mouse actions."),
    ],
)

# ------------------------------------------------- 13 cleanup experiment
from pyathina.workspace import CleanupExperimentDialog  # noqa: E402

cleanup_rows = [
    {
        "item_id": item.item_id,
        "name": item.name,
        "path": experiment.item_path(item.item_id),
        "size_mb": experiment.item_nbytes(item.item_id) / 1e6,
        "shape": "×".join(str(n) for n in item.stack.data.shape),
        "displayed": bool(window._dataset_displayed(item.item_id)),
    }
    for item in experiment.items()
    if item.stack is not None
]
cleanup_rows.sort(key=lambda entry: entry["size_mb"], reverse=True)
cleanup = CleanupExperimentDialog(cleanup_rows, 0.1)
cleanup.resize(640, 380)
cleanup.tree.topLevelItem(cleanup.tree.topLevelItemCount() - 1).setCheckState(
    0, Qt.CheckState.Unchecked
)
cleanup.show()
capture(
    "cleanup",
    cleanup,
    "Cleanup experiment",
    [
        ((cleanup.tree, QPoint(470, 34)), "Tick to delete", "Untick the datasets to keep."),
        ((cleanup.chk_force, QPoint(232, 6)), "Force", "Also delete displayed datasets, closing their windows."),
        (cleanup.btn_proceed, "Proceed", "Asks once more before deleting."),
    ],
)
cleanup.close()

# ---------------------------------------------------------- 13b edit data
window.show_data_editor(stack_id)
editor = window._data_editors[stack_id]
editor.resize(720, 460)
editor.set_layer(8)
editor.table.scrollTo(editor.model.index(0, 0))
editor.model.setData(editor.model.index(2, 3), "0")
editor._update_state()
editor.show()
capture(
    "data-editor",
    editor,
    "Edit data: a table of the values",
    [
        (editor.btn_next, "Layers", "◀ / ▶ or type a layer number (0-based: k/N-1)."),
        ((editor.table, QPoint(300, 80)), "Values", "Double-click a cell and type a number (or NaN)."),
        (editor.btn_apply, "Apply / Revert", "Apply writes the changes to the dataset, with a History entry."),
    ],
)
editor.revert()
editor.close()

# ----------------------------------------------------- 14 saving/autosave
from pyathina.preferences import Preferences, PreferencesDialog  # noqa: E402
from PyQt6.QtWidgets import QTabWidget  # noqa: E402

prefs = PreferencesDialog(Preferences(autosave_enabled=True))
prefs.resize(500, 330)
tabs = prefs.findChild(QTabWidget)
tabs.setCurrentIndex(tabs.count() - 1)
prefs.show()
capture(
    "preferences-saving",
    prefs,
    "Preferences: autosave",
    [
        (prefs.autosave_enabled, "Autosave", "On or off (off by default)."),
        (prefs.autosave_minutes, "Every", "Minutes between recovery copies (10 by default)."),
    ],
)
prefs.close()

prefs = PreferencesDialog(Preferences())
prefs.resize(540, 600)
tabs = prefs.findChild(QTabWidget)
tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Plots"))
prefs.show()
capture(
    "preferences-plots",
    prefs,
    "Preferences: plots",
    [
        (prefs.plots_white, "White backgrounds", "Off by default."),
        (prefs.grid_lines, "Grid lines", "Off by default."),
        (prefs.plot_legend, "Legend", "Off by default."),
        (prefs.curve_color, "Curve", "Text color, 4 px, solid, no markers."),
        (prefs.point_trace, "Point trace", "On by default."),
        (prefs.zprofile_statistic, "Z-profile statistic", "Mean value."),
        (prefs.line_profile_width, "Line profile width", "1 px."),
        (prefs.btn_restore_plot_defaults, "Restore plot defaults", "This tab only."),
    ],
)
prefs.close()

# ------------------------------------------------------------- update window
from pyathina.update_window import UpdateWindow  # noqa: E402

update = UpdateWindow()
update.show_offer("1.11.0", "1.10.0", installable=True, check_at_start=True)
update.show()
capture(
    "update-window",
    update,
    "A newer athina",
    [
        (update.button("What's new"), "What's new", "The changes, on the manual's What's new page."),
        (update.button("Later"), "Later", "Not offered again at start for a day."),
        (update.button("Update"), "Update", "Download and install in the background."),
        ((update.chk_at_start, QPoint(update.chk_at_start.sizeHint().width() + 14, 10)),
         "At start", "The check at start (also in Preferences > General)."),
    ],
)
update.close()

# ------------------------------------------------------ 15 angle histogram
# Last, so the extra dataset stays out of the other captures.
from pyathina.colormaps import twilight_shifted  # noqa: E402

rng = np.random.default_rng(11)
stripes = np.sin(9 * xx + 3 * np.sin(5 * yy))
walls = np.abs(np.sin(4 * xx - 6 * yy)) < 0.15
phase_layers = []
for shift in (0.4, 0.0, -0.4):  # more of the 45° domains layer by layer
    phase = np.where(stripes > shift, 45.0, -45.0)
    phase = np.where(walls, 0.0, phase) + rng.normal(0.0, 8.0, phase.shape)
    phase_layers.append((phase + 90.0) % 180.0 - 90.0)
phase_stack = calibrated(
    np.asarray(phase_layers, dtype=np.float32),
    "xmld_angle",
    z=np.array([1.6, 5.0, 10.0]),
    z_label="Thickness",
    z_units="nm",
)
phase_stack.data_array.attrs["units"] = "deg"
phase_id = window.add_stack_to_experiment(phase_stack)
window.display_experiment_item(phase_id)
phase_display = window.stack_display_windows[phase_id]
phase_display.viewer.hist.gradient.setColorMap(twilight_shifted())
phase_display.viewer.hist.setLevels(-90.0, 90.0)
window._set_active_window(phase_id, phase_display)
window.show_angle_histogram()
roses = window.angle_histogram_window
roses.cmb_labels.setCurrentIndex(roses.cmb_labels.findData("crystal"))
roses.resize(400, 660)
roses.refresh()
capture(
    "angle-histogram",
    roses,
    "Angle histogram",
    [
        (roses.cmb_pixels, "Pixels", "Whole image or inside the ROI; Only where another map is high enough."),
        (roses.spin_bin, "Bins", "Bin width and symmetry: with 180°, θ and θ + 180° are one axis."),
        (roses.edit_second, "Labels", "Degrees, or crystal directions at 0° and 90°."),
        ((roses.plot_widget, QPoint(30, 24)), "Rose", "Share of the pixels per direction, in the image's colors."),
        (roses.btn_series, "Series", "One rose per layer or per selected dataset, on one scale."),
    ],
)
roses.close()

# ------------------------------------------------------- 15b arrow map
# On the amplitude map: stripes, weak at the walls.
amplitude_layers = [
    np.where(walls, 0.25, 0.75 + 0.15 * np.tanh(3 * stripes)) + rng.normal(0.0, 0.04, xx.shape)
    for _ in range(3)
]
amplitude_id = window.add_stack_to_experiment(
    calibrated(
        np.asarray(amplitude_layers, dtype=np.float32),
        "xmld_amplitude",
        z=np.array([1.6, 5.0, 10.0]),
        z_label="Thickness",
        z_units="nm",
    )
)
window.display_experiment_item(amplitude_id)
amplitude_display = window.stack_display_windows[amplitude_id]
amplitude_display.resize(560, 470)
amplitude_display.show()
window._set_active_window(amplitude_id, amplitude_display)
window.processing.btn_arrow_map.click()
arrow_dialog = window._arrow_map_dialog_for(amplitude_display)
# 16 px blocks on a centred grid, with its borders shown.
arrow_dialog.spin_block.setValue(16)
arrow_dialog.btn_grid_centre.click()
arrow_dialog.chk_show_grid.setChecked(True)
arrow_dialog.resize(470, 500)
capture_beside(
    "arrow-map",
    (amplitude_display, arrow_dialog),
    "Arrow map",
    [
        (1, arrow_dialog.cmb_angles, "Angles", "The angle map and its period: 180° double arrows, 360° arrows."),
        (1, arrow_dialog.spin_block, "Block", "One arrow per block: the circular mean of its N × N pixels."),
        (1, arrow_dialog.spin_grid_y, "Grid", "Where the blocks start; Centre sets the offsets that centre them."),
        (1, arrow_dialog.cmb_weight, "Weight and length", "Weak pixels count less; mixed blocks get short arrows, or none."),
        (0, (amplitude_display.viewer, QPoint(150, 60)), "Arrows", "On the image, in the colour of their angle."),
        (
            1,
            (arrow_dialog.lbl_status, QPoint(arrow_dialog.lbl_status.width() - 16, arrow_dialog.lbl_status.height() - 12)),
            "Status",
            "Arrows drawn and hidden, and the pixels left out.",
        ),
    ],
)
arrow_dialog.close()
amplitude_display.close()
experiment.remove(amplitude_id)
window._refresh_browser()

# ------------------------------------------------------------ 15c XMLD map
# A ring of six domains, brightest with the light along their edge, as the
# camera takes it: the lab with its vertical axis flipped, then turned by
# FoVRot. The fit turns the stack back (as Rotate by FoVRot) and runs there.
from pyathina.image_operations import rotate_stack  # noqa: E402
from pyathina.operation_dialogs import XMLDFitDialog  # noqa: E402
from pyathina.xmld import (  # noqa: E402
    DEFAULT_XMLD_FIT_FUNCTION,
    XMLDInteractiveFitWindow,
    fit_xmld_map,
)

LIGHT = np.arange(-90.0, 91.0, 15.0)
XMLD_SIZE, XMLD_FOV_ROTATION = 220, 25.0


def seen_from(rows: int, columns: int):
    """x to the right and up, in pixels from the image's centre."""
    row, column = np.mgrid[0:rows, 0:columns]
    return column - (columns - 1) / 2.0, (rows - 1) / 2.0 - row


def lab_sample(right, up):
    """(on the ring, direction of its edge, on the dust particle) in the lab."""
    directions = 60.0 * np.arange(6)
    normals = np.deg2rad(directions + 90.0)
    reach = np.stack([right * np.cos(t) + up * np.sin(t) for t in normals])
    size = reach.max(axis=0)
    dust = (right - 64) ** 2 + (up - 62) ** 2 < 8**2
    return (size > 44) & (size < 74), directions[reach.argmax(axis=0)], dust


def xmld_stack(data, name, **attrs):
    pixels = [np.arange(n) * 0.02 for n in data.shape]
    da = xr.DataArray(
        data.astype(np.float32),
        dims=("z", "y", "x"),
        coords={"z": LIGHT[: data.shape[0]], "y": pixels[1], "x": pixels[2]},
        attrs=attrs,
    )
    for axis, label, unit in (("x", "X", "µm"), ("y", "Y", "µm"), ("z", "Light angle", "deg")):
        da.coords[axis].attrs.update(long_name=label, units=unit)
    return ImageStack.from_xarray(da, name=name)


rng = np.random.default_rng(3)
right, up = seen_from(XMLD_SIZE, XMLD_SIZE)
turn = np.deg2rad(-XMLD_FOV_ROTATION)
ring, edge, dust = lab_sample(
    right * np.cos(turn) - up * np.sin(turn), -(right * np.sin(turn) + up * np.cos(turn))
)
xmld_data = (
    100.0
    + np.where(ring, 14.0, 0.0) * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - edge))
    + 30.0 * dust
    + rng.normal(0.0, 1.5, (LIGHT.size, XMLD_SIZE, XMLD_SIZE))
)
before_xmld = {item.item_id for item in experiment.items()}
xmld_windows = []
for name in ("camera", "lab"):
    item_id = window.add_stack_to_experiment(
        xmld_stack(xmld_data, f"XMLD_{name}", FoVRot=XMLD_FOV_ROTATION)
    )
    window.display_experiment_item(item_id)
    shown = window.stack_display_windows[item_id]
    shown.resize(380, 460)
    if name == "lab":
        window._set_active_window(item_id, shown)
        window.rotate_active_image_from_metadata()
        lab_stack = experiment.get(item_id).stack
    shown.set_frame(int(np.argmin(np.abs(LIGHT))))  # the light at 0°
    shown.viewer.hist.setLevels(80.0, 135.0)
    shown.viewer.plot.autoRange()
    xmld_windows.append(shown)
xmld_fit = fit_xmld_map(np.asarray(lab_stack.data), np.deg2rad(LIGHT))
on_ring, _edge, _dust = lab_sample(*seen_from(*lab_stack.shape2d))
xmld_angles = np.where(on_ring, np.rad2deg(xmld_fit.coefficients[2]), np.nan)
angle_stack = ImageStack.from_xarray(
    xr.DataArray(
        xmld_angles[np.newaxis],
        dims=("z", "y", "x"),
        coords={"z": [0.0], "y": lab_stack.data_array.coords["y"], "x": lab_stack.data_array.coords["x"]},
        attrs={"units": "deg"},
    ),
    name="XMLD_lab_xmld_angle",
)
xmld_angle_id = window.add_stack_to_experiment(angle_stack)
window.display_experiment_item(xmld_angle_id)
angle_display = window.stack_display_windows[xmld_angle_id]
angle_display.resize(380, 460)
angle_display.viewer.hist.gradient.setColorMap(pg.colormap.get("CET-C6"))
angle_display.viewer.hist.setLevels(-90.0, 90.0)
angle_display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0)
angle_display.viewer.drawing_layer.clear_selection()
window._set_active_window(xmld_angle_id, angle_display)
window.open_arrow_map_dialog()
xmld_arrows = window._arrow_map_dialog_for(angle_display)
window._apply_arrow_map(
    angle_display,
    replace(
        xmld_arrows.settings(), block=18, threshold=0.8, colour_mode="single", colour="#000000"
    ),
)
xmld_arrows.hide()
xmld_windows.append(angle_display)
for shown in xmld_windows:  # directions need pixels square on the screen
    window._set_active_window(shown.item_id, shown)
    window.run_command("square_image")
    settle(150)
capture_beside(
    "xmld-lab",
    [shown.viewer for shown in xmld_windows],
    "The camera's image, the lab, and the angle map",
    [
        (0, QPoint(90, 70), "Camera", "With the light at 0°, the bright domains lie 25° off the horizontal."),
        (1, QPoint(90, 70), "Lab", "Turned to the lab, the same domains lie along the light."),
        (2, QPoint(90, 70), "Map", "The angle of each domain, as the image shows it: wheel and arrows as they come."),
    ],
)
for shown in xmld_windows:
    shown.close()

# The same map twice: the image turned to the lab, and only flipped, with
# the wheel and the arrows turned in its place.
unturned_windows = []
for name, stack, left in (
    ("XMLD_lab_xmld_angle", lab_stack, 0.0),
    (
        "XMLD_flipped_xmld_angle",
        rotate_stack(xmld_stack(xmld_data, "XMLD_flipped"), 0.0, flip_y=True),
        XMLD_FOV_ROTATION,
    ),
):
    fitted = fit_xmld_map(np.asarray(stack.data), np.deg2rad(LIGHT))
    here_right, here_up = seen_from(*stack.shape2d)
    to_lab = np.deg2rad(left)
    on_ring, _edge, _dust = lab_sample(
        here_right * np.cos(to_lab) - here_up * np.sin(to_lab),
        here_right * np.sin(to_lab) + here_up * np.cos(to_lab),
    )
    item_id = window.add_stack_to_experiment(
        ImageStack.from_xarray(
            xr.DataArray(
                np.where(on_ring, np.rad2deg(fitted.coefficients[2]), np.nan)[np.newaxis],
                dims=("z", "y", "x"),
                coords={"z": [0.0], "y": stack.data_array.coords["y"], "x": stack.data_array.coords["x"]},
                attrs={"units": "deg"},
            ),
            name=name,
        )
    )
    window.display_experiment_item(item_id)
    shown = window.stack_display_windows[item_id]
    shown.resize(420, 500)
    shown.viewer.hist.gradient.setColorMap(pg.colormap.get("CET-C6"))
    shown.viewer.hist.setLevels(-90.0, 90.0)
    shown.viewer.drawing_layer.add_color_wheel(-90.0, 90.0, rotation=-left)
    shown.viewer.drawing_layer.clear_selection()
    window._set_active_window(item_id, shown)
    window.open_arrow_map_dialog()  # along the wheel
    its_arrows = window._arrow_map_dialog_for(shown)
    window._apply_arrow_map(
        shown,
        replace(
            its_arrows.settings(), period=180, block=18, threshold=0.8, colour_mode="single", colour="#000000"
        ),
    )
    its_arrows.hide()
    window.run_command("square_image")
    settle(150)
    unturned_windows.append(shown)
capture_beside(
    "xmld-unturned",
    [shown.viewer for shown in unturned_windows],
    "The map turned to the lab, and not turned with a turned wheel",
    [
        (0, QPoint(90, 70), "Image turned", "The wheel and the arrows as they come."),
        (1, QPoint(90, 70), "Image flipped only", "The wheel and the arrows turned by −FoVRot."),
    ],
)
for shown in unturned_windows:
    shown.close()

# One pixel: the signal against the light's angle, largest at 30°.
one_light = np.arange(-90.0, 91.0, 10.0)
one_pixel = (
    100.0
    + 14.0 * np.cos(2.0 * np.deg2rad(one_light - 30.0))
    + np.random.default_rng(4).normal(0.0, 0.6, one_light.size)
)[:, None, None] * np.ones((1, 2, 2))
one_fit = fit_xmld_map(one_pixel, np.deg2rad(one_light))
pixel_window = XMLDInteractiveFitWindow(
    ImageStack(one_pixel, name="XMLD_lab"),
    one_fit,
    np.deg2rad(one_light),
    DEFAULT_XMLD_FIT_FUNCTION,
    source_name="XMLD_lab",
)
pixel_window.resize(640, 400)
pixel_window.show()
pixel_window.show_pixel(1, 1)
settle()


def pixel_point(angle: float, signal: float) -> QPoint:
    scene = pixel_window.plot.getPlotItem().vb.mapViewToScene(QPointF(angle, signal))
    return pixel_window.plot.mapTo(pixel_window, pixel_window.plot.mapFromScene(scene))


capture(
    "xmld-signal",
    pixel_window,
    "The signal of one pixel",
    [
        (pixel_point(30.0, 110.5), "Largest", "The signal is largest with the light at 30°: the map shows 30° here."),
        (pixel_point(-60.0, 89.5), "Smallest", "It is smallest 90° away, at −60°."),
        ((pixel_window.line, QPoint(612, 8)), "Parameters", "K0 the mean, K1 the swing, K2 the angle of the largest signal."),
    ],
)
pixel_window.close()

xmld_dialog = XMLDFitDialog(xmld_stack(xmld_data, "XMLD", FoVRot=XMLD_FOV_ROTATION))
xmld_dialog.show()
capture(
    "xmld-fit",
    xmld_dialog,
    "Fit XMLD map",
    [
        (xmld_dialog.spin_first_angle, "Light angles", "As they were set, one per layer."),
        (
            (xmld_dialog.chk_flip_x, QPoint(xmld_dialog.chk_flip_x.width() + 16, 9)),
            "To the lab",
            "FoVRot from the metadata, and the flips: the stack is turned, then fitted.",
        ),
        (
            (xmld_dialog.radio_turn_wheel, QPoint(xmld_dialog.radio_turn_wheel.width() + 16, 9)),
            "What FoVRot turns",
            "The image, or the color wheel and the arrows on its maps instead.",
        ),
        (
            (xmld_dialog.radio_smallest, QPoint(xmld_dialog.radio_smallest.width() + 16, 9)),
            "Largest or smallest",
            "Which of the two angles the map shows.",
        ),
        (xmld_dialog.edit_fit_function, "Fit function", "Written by the choice above, or typed; the line under it says what K2 is."),
    ],
)
xmld_dialog.close()
for item in list(experiment.items()):
    if item.item_id not in before_xmld:
        experiment.remove(item.item_id)
window._refresh_browser()

# -------------------------------------------------------- 15d slice viewer
# A made-up band map: kx, ky and the energy along the layers.
band_kx, band_ky, band_e = np.linspace(-1.35, 0.5, 150), np.linspace(-1.6, 1.8, 200), np.linspace(42, 46, 180)
band_energy, band_y, band_x = np.meshgrid(band_e, band_ky, band_kx, indexing="ij")
band_r2 = band_x**2 + 1.2 * band_y**2


def band(centre, width):
    return np.exp(-(((band_energy - centre) / width) ** 2))


band_map = xr.DataArray(
    0.35
    + 0.9 * band(45.65, 0.1) * (0.5 + 0.8 * np.exp(-band_r2 / 0.12))
    + 0.75 * band(45.6 - 5.5 * band_r2, 0.13) * np.exp(-band_r2 / 0.6)
    + 0.4 * band(44.7 - 2.6 * band_r2, 0.2) * np.exp(-band_r2 / 1.2)
    + 0.45 * band(44.15 + 0.35 * np.cos(2.2 * band_y) * np.cos(2.6 * band_x), 0.22) * (1 - np.exp(-band_r2 / 0.25))
    + np.random.default_rng(1).normal(0.0, 0.02, band_energy.shape),
    dims=("z", "y", "x"),
    coords={"z": band_e, "y": band_ky, "x": band_kx},
)
for axis, label, unit in (("x", "kx", "1/Å"), ("y", "ky", "1/Å"), ("z", "Energy", "eV")):
    band_map.coords[axis].attrs.update(long_name=label, units=unit)
band_id = window.add_stack_to_experiment(ImageStack.from_xarray(band_map, name="band_map"))
window.display_experiment_item(band_id)
band_display = window.stack_display_windows[band_id]
window._set_active_window(band_id, band_display)
window.open_slice_viewer()
slices = window.slice_viewer_windows[band_id]
slices.chk_y_up.setChecked(True)
for axis, value in (("x", -0.38), ("y", 0.057), ("z", 44.235)):
    slices.set_value(axis, value)
settle()
slices.resize(1120, 560)
settle()
capture(
    "slice-viewer",
    slices,
    "The slice viewer",
    [
        (slices.views["y"].graphics, "Layers against x", "Taken at one y."),
        (slices.views["x"].graphics, "Layers against y", "Taken at one x."),
        ((slices.views["z"].graphics, QPoint(40, 40)), "One layer", "As the image window shows it."),
        (slices.views["z"].edit, "Index and value", "Of each cut: type either."),
        (slices.btn_save, "Save", "Keeps a cut or a profile as a dataset."),
    ],
)
# The profiles: docked to the first view, and the column with a line drawn.
slices.views["y"].btn_profile.click()
slices.draw_line("z", (-1.15, -1.05), (0.35, 1.25))
slices.resize(1400, 640)
settle()
first = slices.views["y"]


def in_view(item):
    """A badge inside the top-right corner of a docked graph."""
    corner = first.graphics.mapFromScene(item.sceneBoundingRect().topRight())
    return (first.graphics, corner + QPoint(-30, 18))


capture(
    "slice-viewer-profiles",
    slices,
    "The slice viewer's profiles",
    [
        (slices.views["y"].btn_profile, "A view's dot", "Profiles along its two lines, docked to it."),
        (in_view(first.top), "Along the horizontal line", "Here kx, at the energy cut."),
        (in_view(first.dock_side), "Along the vertical line", "Here the energy, at the kx cut."),
        (slices.btn_line, "Draw line, Draw path and Draw area", "Draw in any view."),
        (slices.panel.line.graph, "Along the line", "At the view's cut."),
        (slices.panel.plane_graph, "The plane", "The line through every slice."),
    ],
)
slices.views["y"].btn_profile.click()
slices.remove_drawn("line")
slices.btn_profiles.setChecked(False)
slices.chk_y_up.setChecked(False)
slices.close()
band_display.close()
experiment.remove(band_id)
window._refresh_browser()

# ------------------------------------------------------- 16 RGB composite
# Three element maps of one area, overlapping in places.
def element_blob(cx: float, cy: float) -> np.ndarray:
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.33 ** 2))


rng = np.random.default_rng(5)
element_ids = []
for name, (cx, cy), scale in (
    ("Fe_map", (-0.28, -0.22), 1.0),
    ("Co_map", (0.28, -0.22), 0.8),
    ("Ni_map", (0.0, 0.28), 0.6),
):
    signal = scale * element_blob(cx, cy) * (1 + 0.12 * domains)
    signal = signal + rng.normal(0.0, 0.03, signal.shape)
    element_ids.append(
        window.add_stack_to_experiment(
            calibrated(
                signal[np.newaxis].astype(np.float32), name,
                z_label="layer", z_units="index",
            )
        )
    )
window.show_rgb_composite(element_ids)
composite = window.rgb_composite_window
composite.set_mode("rgb")
composite.set_palette("rgb")
composite.resize(800, 600)  # the offscreen screen is 800 px wide
composite.refresh()
capture(
    "rgb-composite",
    composite,
    "RGB composite",
    [
        (
            (composite.radio_classes, QPoint(composite.radio_classes.width() + 12, 8)),
            "Mode",
            "RGB composite or overlap classes.",
        ),
        (composite.rows[0].combo, "Maps", "Up to three maps of one area, one per color."),
        (composite.rows[0].low, "Levels", "Each map's low and high level, and γ."),
        (composite.cmb_palette, "Colors", "Red, green, blue, or color-blind safe."),
        (
            (composite.lbl_legend, QPoint(composite.lbl_legend.width() - 12, composite.lbl_legend.height() // 2)),
            "Legend",
            "How the colors mix where maps overlap.",
        ),
    ],
)
composite.set_mode("classes")
composite.refresh()
capture(
    "rgb-classes",
    composite,
    "Overlap classes",
    [
        (composite.rows[0].method, "Threshold", "Otsu, Manual or Low level."),
        (composite.rows[0].threshold, "Level", "A map counts as present at or above it."),
        ((composite.table, QPoint(composite.table.width() - 14, 12)), "Table", "Pixels and area of each class."),
        (composite.btn_save_classes, "Save", "The composite, the class map or one class as a mask."),
    ],
)
composite.close()

# -------------------------------------------------------------- 16b overlay
# One area at two edges: domains at the first, none at the second, and the
# same dark flakes in both, a few pixels apart.
flakes = np.ones_like(domains, dtype=float)
for flake_x, flake_y, radius in ((-0.45, -0.4, 0.06), (0.5, -0.55, 0.05), (0.2, 0.45, 0.08), (-0.6, 0.55, 0.04)):
    flakes[(xx - flake_x) ** 2 + (yy - flake_y) ** 2 < radius ** 2] = 0.35
overlay_ids = [
    window.add_stack_to_experiment(
        calibrated(
            (signal + rng.normal(0.0, 0.02, signal.shape))[np.newaxis].astype(np.float32), name,
            z_label="layer", z_units="index",
        )
    )
    for name, signal in (
        ("Fe_708eV_avg", (1 + 0.2 * domains) * flakes),
        ("Co_778eV_avg", 0.8 * np.roll(flakes, (3, -5), (0, 1))),
    )
]
window.workspace.select_datasets(overlay_ids)
window.show_overlay()
overlay = window.overlay_windows[-1]
overlay.set_mode("wipe")
overlay.set_fraction(0.55)
capture(
    "overlay",
    overlay,
    "Overlay",
    [
        (overlay.rows[0].combo, "First and Second", "Any two images; the button with two arrows exchanges them."),
        (overlay.mode_buttons["difference"], "Fade, Wipe, Blink, Difference", "Four ways to compare them."),
        (overlay.slider, "The slider", "The mix, the line, the speed or the contrast."),
        (overlay.btn_align, "Move second", "By numbers, by Align, or with Shift and the mouse."),
        (overlay.btn_save, "Save Moved", "Keeps the moved image as a new dataset."),
    ],
)
overlay.close()

# -------------------------------------------------------- 16c stitch images
# Six neighbouring regions of one large sample, each with another brightness.
wide = np.random.default_rng(6)
large = 0.7 + 0.25 * (ndimage.gaussian_filter(wide.standard_normal((620, 620)), 13) > 0)
large_y, large_x = np.mgrid[:620, :620]
for _flake in range(40):
    (flake_x, flake_y), radius = wide.uniform(0, 620, 2), wide.uniform(4, 10)
    large[np.hypot(large_x - flake_x, large_y - flake_y) < radius] = 0.3
large = ndimage.gaussian_filter(large, 1.0)
region_ids = [
    window.add_stack_to_experiment(
        calibrated(
            (flux * large[top:top + 200, left:left + 200] + wide.normal(0.0, 0.015, (200, 200)))[np.newaxis].astype(np.float32),
            f"Fe_region_{number + 1}", z_label="layer", z_units="index",
        )
    )
    for number, (left, top, flux) in enumerate(
        ((20, 30, 1.0), (195, 22, 0.86), (380, 40, 1.1), (35, 195, 0.95), (205, 205, 1.05), (385, 212, 0.9))
    )
]
window.workspace.select_datasets(region_ids)
window.stitch_images()
stitch = window.stitch_images_windows[-1]
stitch.resize(1010, 640)
stitch.place_all()
stitch.select(4)
stitch.settle()
capture(
    "stitch-images",
    stitch,
    "Stitch Images",
    [
        (stitch.table, "The pieces", "Their places in pixels and factors; Pin keeps one where it is."),
        (stitch.btn_place, "Place All, Snap This", "Find the places of all pieces, or of the selected one nearby."),
        (stitch.cmb_way, "Brightness and Overlap", "Factors from the overlaps; a soft blend or a sharp seam."),
        (stitch.cmb_same, "Same places for", "The other helicity, or every layer, with the same places."),
        (stitch.lbl_agree, "How well they agree", "In pixels; orange when a piece needs a look."),
        (stitch.view_buttons["difference"], "Stitched, Pieces, Difference", "The map, the pieces to be moved, the overlaps."),
    ],
)
stitch.close()

# ---------------------------------------------------------------- 17 STXM
# A transmission stack: an iron-rich particle and one without iron, under a
# beam whose I₀ falls with energy.
rng = np.random.default_rng(17)
iron = np.clip(1 - ((xx + 0.4) ** 2 + yy ** 2) / 0.3 ** 2, 0, None)
other = np.clip(1 - ((xx - 0.45) ** 2 + (yy - 0.1) ** 2) / 0.28 ** 2, 0, None)
edge = 1 / (1 + np.exp(-(energy - 708.0) / 0.6)) + 1.5 * np.exp(-((energy - 709.0) / 0.8) ** 2)
beam = 1000.0 * (1 - 0.01 * (energy - 700.0))
transmitted = np.asarray(
    [
        level * np.exp(-(iron * (0.1 + 0.4 * jump) + 0.3 * other))
        + rng.normal(0.0, 4.0, iron.shape)
        for level, jump in zip(beam, edge)
    ],
    dtype=np.float32,
)
stxm_id = window.add_stack_to_experiment(calibrated(transmitted, "Fe_STXM", z=energy))
window.display_experiment_item(stxm_id)
stxm_display = window.stack_display_windows[stxm_id]
stxm_display.set_frame(9)
window._set_active_window(stxm_id, stxm_display)
# Not a tab unless chosen (Preferences > Workspace): Window > Panels > STXM
# opens it on its own.
stxm_window = window._show_individual_processing_window("stxm")
stxm_window.resize(560, 560)
p.spin_stxm_pre.setValue(5)
p.spin_stxm_on.setValue(9)
p.spin_stxm_width.setValue(1)
capture(
    "stxm-tab",
    stxm_window,
    "STXM",
    [
        (p.cmb_stxm_i0, "I₀ from", "An ROI on an empty area, a value or a dataset."),
        (p.btn_stxm_od, "Calculate OD", "−ln(I/I₀) of the target, saved as <name>_od."),
        (p.cmb_stxm_map_from, "From", "An OD stack, or raw intensities."),
        (p.btn_stxm_on_shown, "Edges", "The pre-edge and on-edge layers; Shown takes the layer shown."),
        (
            (p.spin_stxm_width, QPoint(p.spin_stxm_width.width() + 14, p.spin_stxm_width.height() // 2)),
            "Average",
            "Each side averages ± this many layers.",
        ),
        (p.btn_stxm_map, "Make element map", "OD(on) − OD(pre), saved as <name>_map."),
        (p.btn_stxm_fit, "Reference fit", "Maps of known spectra in every pixel."),
        (p.btn_stxm_spectrum, "Spectra", "The OD spectrum of the ROI, and the RGB composite."),
    ],
)
stxm_window.hide()

# The reference fit: an OD stack of two iron oxides that overlap (made for
# it), their spectra from files: the OD of 1 nm of FeO, μ/ρ of Fe2O3 with
# its density; tried where they overlap.
from pyathina.stxm import OD_KIND, STXM_METADATA_KEY  # noqa: E402

fit_energy = np.linspace(700.0, 720.0, 41)


def oxide(center, e):
    jump = 0.002 * (0.5 + np.arctan((e - center) / 0.6) / np.pi)
    return 0.001 + jump + 0.006 * np.exp(-0.5 * ((e - center - 0.8) / 1.2) ** 2)


feo_map = 40.0 * np.clip(1 - ((xx + 0.25) ** 2 + yy ** 2) / 0.35 ** 2, 0, None) ** 0.5
fe2o3_map = 30.0 * np.clip(1 - ((xx - 0.2) ** 2 + (yy - 0.05) ** 2) / 0.35 ** 2, 0, None) ** 0.5
fit_od = (
    oxide(707.0, fit_energy)[:, None, None] * feo_map
    + oxide(709.0, fit_energy)[:, None, None] * fe2o3_map
    + np.random.default_rng(23).normal(0.0, 0.003, (fit_energy.size,) + xx.shape)
).astype(np.float32)
oxides = calibrated(fit_od, "Fe_oxides_od", z=fit_energy)
oxides.data_array.attrs[STXM_METADATA_KEY] = {"kind": OD_KIND}
oxides_id = window.add_stack_to_experiment(oxides)
window.display_experiment_item(oxides_id)
oxides_display = window.stack_display_windows[oxides_id]
window._set_active_window(oxides_id, oxides_display)
settle()
fit_window = window.open_reference_fit()
reference_folder = Path(tempfile.mkdtemp())
fine = np.linspace(695.0, 725.0, 301)
feo_file = reference_folder / "FeO_OD1.txt"
feo_file.write_text(
    "# FeO: the OD of 1 nm (synthetic)\n"
    + "".join(f"{e:.3f} {v:.6e}\n" for e, v in zip(fine, oxide(707.0, fine))),
    encoding="utf-8",
)
fe2o3_file = reference_folder / "Fe2O3_mu.csv"
fe2o3_file.write_text(
    "Energy (eV),mu/rho (cm2/g)\n"
    + "".join(f"{e:.3f},{v:.6e}\n" for e, v in zip(fine, oxide(709.0, fine) * 1e7 / 5.24)),
    encoding="utf-8",
)
fit_window.add_files([feo_file, fe2o3_file])
fit_window.table.cellWidget(1, 2).setValue(5.24)
oxides_display.viewer.start_drawing("select")
oxides_display.viewer.set_rectangle_roi(QRectF(9.0, 7.0, 1.4, 1.2))  # where both are
settle()
fit_window.resize(1080, 600)
fit_window.refresh_try()
capture(
    "stxm-reference-fit",
    fit_window,
    "Reference fit",
    [
        (
            (fit_window.table, QPoint(fit_window.table.width() - 24, fit_window.table.height() // 2)),
            "References", "Each with its kind, density and energy shift.",
        ),
        (fit_window.btn_from_dataset, "Add", "A text file, the ROI on the stack, or a saved spectrum."),
        (
            (fit_window.chk_offset, QPoint(fit_window.chk_offset.width() + 12, fit_window.chk_offset.height() // 2)),
            "Amounts", "Not negative; an offset in each pixel if asked.",
        ),
        (fit_window.btn_all_energies, "Energies", "The energies fitted."),
        (fit_window.edit_folder, "Save in", "The new folder for the maps."),
        (fit_window.plot_box, "Try ROI", "The ROI's OD, each reference's part and the fit."),
        (fit_window.btn_fit, "Fit all", "Every pixel, in the background."),
    ],
)
fit_window.close()

# --------------------------------------------------------- 18 peak fitting
# A synthetic Au 4f doublet with a second, smaller state 1.1 eV higher.
from pyathina import peak_fit as pf  # noqa: E402
from pyathina.peak_fit_window import PeakFitWindow  # noqa: E402

binding = np.linspace(80.0, 92.0, 241)
truth = pf.FitModel(background="shirley", binding_energy=True, fit_range=(80.0, 92.0))
for name, position, height in (("metal", 84.0, 1000.0), ("oxide", 85.1, 250.0)):
    truth.components.append(
        pf.Component(
            name=name, shape="voigt", position=pf.Parameter(position),
            height=pf.Parameter(height), fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.3),
            doublet=True, splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True),
        )
    )
truth.offset.value = 100.0
truth.shirley.value = 0.08
counts = np.random.default_rng(18).poisson(pf.evaluate(truth, binding).total).astype(float)
fit = PeakFitWindow(
    binding, counts, source_name="Au4f_zprof_1", x_label="Binding energy (eV)",
    y_label="Counts", parent=window,
)
metal = fit.add_element_line("Au", "4f")
metal.splitting.value = 3.67
second = fit.add_component("voigt")
second.name, second.doublet, second.partner = "Au 4f7/2 ox", True, "Au 4f5/2 ox"
second.splitting = pf.Parameter(3.67, True)
second.ratio = pf.Parameter(0.75, True)
second.widths_from = metal.uid
fit._rebuild_cards()
fit.range_region.setRegion((80.5, 91.5))
fit.run_fit()
# A set: four areas of one image, the oxide growing from one to the next.
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet  # noqa: E402

area_ids = ("area1", "area2", "area3", "area4")
area_names = tuple(f"Au4f_zprof_{k}" for k in range(1, 5))


def area_spectrum(item_id):
    k = area_ids.index(item_id)
    model = truth.copy()
    model.components[1].height.value = 250.0 * (1 + k)
    values = np.random.default_rng(180 + k).poisson(pf.evaluate(model, binding).total)
    return SetSpectrum(item_id, area_names[k], binding, values.astype(float),
                       "Binding energy (eV)", "Counts")


fit.spectrum_source = area_spectrum
fit.dataset_id = "area1"  # the spectrum shown is the first of the set
fit.set_sets([SpectrumSet("areas:au", "Au4f · 4 areas", area_ids, area_names, "areas", "au")])
fit.set_bar.choose("areas:au")
fit.resize(1100, 760)
fit.show()
settle(400)
fit.plot.autoRange()
settle(200)


def view_point(plot, x, y):
    """A point of the graph in the window's coordinates."""
    scene = plot.getViewBox().mapViewToScene(QPointF(x, y))
    return plot.mapTo(fit, plot.mapFromScene(scene))


first_card = fit.cards[metal.uid]
handle_y = float(fit._handles[metal.uid].pos().y())
capture(
    "peak-fit",
    fit,
    "Peak fitting",
    [
        (fit.btn_fit, "Run fit", "Fit the free values; Undo and Redo step through changes."),
        (fit.set_bar.cmb_set, "Set", "Step through a set of spectra; fit all; their table."),
        (fit.cmb_axis, "Axis", "Binding or kinetic energy (XPS), or photon energy (XAS)."),
        (fit.cmb_background, "Background", "Shirley, linear or constant, fitted; or from the data."),
        (fit.btn_add_peak, "Add", "Peaks, element lines from the XPS table, steps, templates."),
        ((first_card, QPoint(first_card.width() - 14, 44)), "Component", "Shape, values, Fix, errors, doublet."),
        (view_point(fit.plot, 84.0, handle_y) + QPoint(14, 0), "Handle", "Drag it to move the component."),
        (view_point(fit.plot, 80.5, handle_y * 0.6), "Range", "Only the points inside are fitted."),
        ((fit.residual_plot, QPoint(40, 14)), "Residuals", "Data − fit, and the table of areas."),
    ],
)
fit.close()

# ------------------------------------------------- 19 XAS edge steps, sum rules
# Synthetic Fe L₂,₃ spectra: steps 2 : 1 under two white lines, and an XMCD
# of a domain pattern (μ+ and μ− swap their white lines in the other domain).
import math  # noqa: E402

from pyathina import xas_edges as xe  # noqa: E402


def gaussian(x, centre, fwhm, area=1.0):
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return area * np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


fe_energy = np.round(np.arange(698.0, 736.01, 0.25), 3)
fe_steps = xe.EdgeSteps(pre=700.0, edges=(707.2, 720.1), post=734.0, width=1.0)
fe_mean = (
    0.2 + xe.step_sum(fe_energy, fe_steps)
    + gaussian(fe_energy, 708.0, 2.1, 2.6) + gaussian(fe_energy, 721.0, 2.6, 1.3)
)
fe_xmcd = -0.55 * gaussian(fe_energy, 707.8, 1.9) + 0.28 * gaussian(fe_energy, 720.7, 2.3)
noise = np.random.default_rng(19)

xas_fit = PeakFitWindow(
    fe_energy, 1200.0 + 300.0 * fe_mean + noise.normal(0.0, 1.2, fe_energy.size),
    source_name="Fe_L23_zprof", x_label="Photon energy (eV)", y_label="Mean", parent=window,
)
xas_fit.apply_template("l23_edge")
xas_fit.chk_normalize.setChecked(True)
xas_fit.run_fit()
xas_fit.resize(1100, 780)
xas_fit.show()
settle(400)
xas_fit.plot.autoRange()
settle(200)
fit = xas_fit  # view_point maps into this window
edge_steps = xas_fit.model.edge_steps
editor = xas_fit.edge_editor
capture(
    "peak-fit-xas",
    xas_fit,
    "Peak fitting: XAS edge steps",
    [
        (xas_fit.cmb_background, "Edge steps", "Steps through four points, fixed in the fit."),
        ((editor, QPoint(editor.width() - 30, 80)), "Points", "Pre-edge, L₃, L₂, post-edge: values and levels."),
        (view_point(xas_fit.plot, edge_steps.pre, 0.0) + QPoint(0, -16), "Pre-edge", "Drag the points on the graph."),
        (view_point(xas_fit.plot, edge_steps.edges[0], 0.45) + QPoint(14, 0), "Edges", "On the inflection points of the rises."),
        (editor.btn_find, "Find", "Find inflection points between the outer points."),
        (xas_fit.chk_normalize, "Normalize", "0 at the pre-edge point, 1 at the post-edge point."),
    ],
)
xas_fit.close()


def fe_stack(sign, name):
    yy_, xx_ = np.mgrid[0:60, 0:80].astype(float)
    pattern = np.tanh(3.0 * np.sin(xx_ / 9.0 + np.sin(yy_ / 11.0)))
    data = np.asarray(
        [
            1500.0 + 400.0 * fe_mean[k] + sign * 200.0 * pattern * fe_xmcd[k]
            + noise.normal(0.0, 6.0, pattern.shape)
            for k in range(fe_energy.size)
        ],
        dtype=np.float32,
    )
    return calibrated(data, name, z=fe_energy)


plus_id = window.add_stack_to_experiment(fe_stack(1.0, "Fe_cplus"))
minus_id = window.add_stack_to_experiment(fe_stack(-1.0, "Fe_cminus"))
window.display_experiment_item(plus_id)
settle(300)
fe_display = window.stack_display_windows[plus_id]
window._set_active_window(plus_id, fe_display)
fe_display.viewer.set_rectangle_roi(QRectF(0.5, 0.5, 3.0, 3.0))
settle(200)
window.open_sum_rules()
sums = window.sum_rules_window
settle(300)  # placed on the (small, offscreen) screen first
sums.resize(1280, 990)  # every group of the left side in view
settle(600)
sums.plot_xas.autoRange()
sums.plot_xmcd.autoRange()
settle(200)
capture(
    "sum-rules",
    sums,
    "XMCD sum rules",
    [
        (sums.cmb_w1, "Spectra", "w1 (μ+) and w2 (μ−): stacks or saved profiles, and the area."),
        (sums.cmb_element, "Edge", "Edge, element and holes n_h (▾ for the metal and the ions)."),
        ((sums.steps_editor, QPoint(sums.steps_editor.width() - 30, 50)), "Points", "Pre-edge, L₃, L₂, post-edge; the step shape."),
        ((sums.plot_xas, QPoint(60, 40)), "XAS", "μ+, μ−, their mean, the steps and the points to drag."),
        ((sums.plot_xmcd, QPoint(60, 40)), "XMCD", "The XMCD and its integrals p and q; the split line."),
        ((sums.tile_orbital, QPoint(sums.tile_orbital.width() - 16, 46)), "Moments", "m_orb, m_spin^eff, their ratio and sum, ± from the noise."),
        (sums.btn_save, "Save", "Copy, Export (CSV) and Save the curves with the record."),
    ],
)
sums.close()

# ------------------------------------------ the example (first_steps), the search
def example_item(name):
    return next(item for item in window.experiment.items() if item.name == name)


def example_window(name, width=400, height=430):
    """A dataset of the example, open and in front."""
    item = example_item(name)
    window.display_experiment_item(item.item_id)
    display = window.stack_display_windows[item.item_id]
    window._set_active_window(item.item_id, display)
    display.resize(width, height)
    settle(120)
    return display


window._confirm_replace_experiment_with_unsaved_changes = lambda *_: True
window.workspace.btn_details.setChecked(False)
settle(120)  # (as high as the details need until the layout has gone on)
window.resize(560, 440)
window.open_example()
window.workspace.data_tree.expandAll()
notebook = next(iter(window.notebook_windows.values()))
notebook.resize(640, 440)
capture_beside(
    "first-steps",
    [window, notebook],
    "File > Open Example Experiment",
    [
        (0, QPoint(250, 179), "Folders", "One for each kind of work."),
        (1, QPoint(240, 50), "Start here", "The steps, and what should come out."),
    ],
)
notebook.close()
if not ONLY or "first-steps-xmcd" in ONLY:
    from PyQt6.QtWidgets import QDialog  # noqa: E402

    from pyathina import example_experiment as example  # noqa: E402
    from pyathina.operation_dialogs import XMCDSourceDialog  # noqa: E402

    raw = example_window("CL_raw")
    averages = []
    for name in ("CL_raw", "CR_raw"):
        example_window(name)
        window._refresh_browser(select_id=example_item("flat_field").item_id)
        window.normalize_active_stack_by_image()
        example_window(f"{name}_norm_img")
        window._click_subject_button("processing.btn_auto_align")
        while window._alignment_running:
            settle(50)
        window.average_active_stack()
        averages.append(example_item(f"{name}_norm_img_avg"))
    average = example_window("CL_raw_norm_img_avg")
    window.workspace.selected_item_ids = lambda: [item.item_id for item in averages]
    XMCDSourceDialog.exec = lambda dialog: QDialog.DialogCode.Accepted  # w1 and w2 as selected
    window.open_interactive_xmcd()
    del window.workspace.selected_item_ids
    preview = window.interactive_xmcd_windows[-1]
    preview.btn_align.setChecked(True)
    speck = np.asarray((10.3, 9.8))  # the speck of dust in the middle, where the first frames show it
    preview.viewer.set_crosshair_position(*(speck + example.drift(12, 0.0)[0]))
    preview.sum_viewer.set_crosshair_position(*(speck + example.drift(12, 1.3)[0]))
    preview.btn_apply_align.click()
    before = {item.item_id for item in window.experiment.items()}
    preview.btn_save.click()
    preview.close()
    result = example_window(next(item.name for item in window.experiment.items() if item.item_id not in before))
    capture_beside(
        "first-steps-xmcd",
        [raw, average, result],
        "From raw images to XMCD",
        [
            (0, QPoint(raw.width() - 24, 90), "Raw", "One frame, with the detector's pattern."),
            (1, QPoint(average.width() - 24, 90), "Average", "Normalised, without drift, averaged."),
            (2, QPoint(result.width() - 24, 90), "XMCD", "+0.08 and −0.08."),
        ],
    )
if not ONLY or "magnetization-map" in ONLY:
    from unittest.mock import patch  # noqa: E402

    with patch.object(window.workspace, "selected_item_ids", lambda: [example_item("Co_xmcd").item_id]):
        window.open_magnetization_map()
    magnetization = window.magnetization_windows[-1]
    settle(300)  # placed on the (small, offscreen) screen first
    magnetization.resize(960, 700)
    while not magnetization.btn_save.isEnabled():
        settle(50)
    magnetization.step(1)
    settle(100)
    (x0, x1), (y0, y1) = magnetization.arrow.line.getData()
    arrow = magnetization.viewer.mapTo(magnetization, magnetization.viewer.mapFromScene(
        magnetization.viewer.plot.vb.mapViewToScene(QPointF((x0 + x1) / 2 - 0.9, (y0 + y1) / 2))
    ))
    first = magnetization.answers[0]
    capture(
        "magnetization-map",
        magnetization,
        "Magnetization Map",
        [
            ((magnetization.table, QPoint(150, 200)), "Layers", "One for each direction of the light."),
            ((magnetization.spin_step, QPoint(magnetization.spin_step.width() + 16, 10)), "Directions", "Of the light on the images."),
            ((magnetization.spin_grazing, QPoint(232, 10)), "Light", "Its angle to the surface."),
            (magnetization.cmb_show, "Show", "The layers and the maps."),
            (arrow, "Arrow", "The light on this layer."),
            ((first, QPoint(first.width() - 18, 44)), "Answers", "Green is good."),
        ],
    )
    magnetization.close()
if not ONLY or "command-search" in ONLY:
    from pyathina.ui_features import CommandPaletteDialog  # noqa: E402

    example_window("CL_raw")
    search = CommandPaletteDialog(window._commands_to_search(), set(), [], window)
    search.search.setText("crop")
    search.search.deselect()
    search.resize(720, 300)
    search.show()
    settle(100)
    rows = [search.results.topLevelItem(row) for row in range(search.results.topLevelItemCount())]
    list_at = search.results.viewport().mapTo(search, QPoint(0, 0))
    header = search.results.header()

    def cell(row: int, column: int, right: int = 0) -> QPoint:
        """In a row of the list: beside its text in that column."""
        middle = search.results.visualItemRect(rows[row]).center().y()
        text = search.results.fontMetrics().horizontalAdvance(rows[row].text(column))
        return list_at + QPoint(header.sectionPosition(column) + (header.sectionSize(column) - text - 22 if right else text + 18), middle)

    capture(
        "command-search",
        search,
        "Search Commands",
        [
            (search.search, "Your words", "What you want to do."),
            (cell(0, 0), "Commands", "What fits best first."),
            (cell(1, 1), "Word", "By which each was found."),
            (cell(1, 2, right=1), "Place", "Where it is, and its key."),
            (cell(len(rows) - 1, 0), "Manual", "The same words in the manual."),
            (search.btn_pin, "Pin", "Keeps the command in Favorites."),
        ],
    )
    search.close()

if not ONLY or ONLY & {"my-macros", "macro-window", "macro-results", "macro-from-history"}:
    from pyathina import app_macros  # noqa: E402
    from pyathina.experiment import Experiment  # noqa: E402
    from pyathina.image_export import export_image_item  # noqa: E402

    frames = example_item("CL_raw").stack
    raw_files = []
    for number, name in enumerate(("w033_CL", "w034_CR", "w035_CL", "w036_CR")):
        stack = frames.copy(deep=True) if name.endswith("CL") else example_item("CR_raw").stack.copy(deep=True)
        if number == 2:  # one image of another place: no drift
            stack.data_array.values[7] = np.roll(stack.data_array.values[7], 60, axis=1)
        raw_files.append(Path(tmp.name) / f"{name}.tif")
        export_image_item(Experiment().add_stack(stack, name=name), raw_files[-1], format_name="TIFF", scope="stack")
    window.show_macros_window()
    mine = window.macros_window
    mine.resize(760, 500)
    mine.lbl_path.setText("Saved as you type in ~/Library/Application Support/pyathina/macros.py")
    mine.go_to(14)
    settle(100)
    capture(
        "my-macros",
        mine,
        "My Macros",
        [
            (mine.names.viewport().mapTo(mine, QPoint(120, 60)), "Your macros", "A click goes to one."),
            (mine.editor.mapTo(mine, QPoint(mine.editor.width() - 60, 190)), "The file", "Saved as you type."),
            (mine.btn_new, "New", "A macro to start from."),
            (mine.lbl_state.mapTo(mine, QPoint(330, 8)), "State", "What is wrong, with its line."),
            (mine.btn_run, "Run…", "Asks for the arguments."),
        ],
    )
    mine.close()

    def fill_and_run(dialog) -> bool:
        dialog.fields["file"].add(raw_files)
        dialog.show()
        settle(100)
        save_plain("macro-window", dialog)
        dialog.hide()
        return True

    app_macros.run_dialog, shown = fill_and_run, app_macros.run_dialog
    window.run_macro("averaged")
    app_macros.run_dialog = shown
    results = window.macro_results_windows[-1]
    settle(100)
    if not ONLY or "macro-results" in ONLY:
        results.grab().save(str(OUT / "macro-results.png"))  # (as wide as it opens)
    results.close()

if not ONLY or "macro-from-history" in ONLY:
    from unittest.mock import patch  # noqa: E402

    from pyathina import app_macros  # noqa: E402
    from pyathina.io import load_stack_auto  # noqa: E402

    def by_mouse(name: str):
        """A raw stack from its file, its drift corrected, averaged: the steps of a user."""
        path = Path(tmp.name) / f"{name}.tif"
        item = window.experiment.get(window.add_stack_to_experiment(load_stack_auto(path)))
        window.display_experiment_item(item.item_id)
        window._set_active_window(item.item_id)
        window.run_alignment(auto_roi=True)
        while window._alignment_running:
            settle(50)
        before = {one.item_id for one in window.experiment.items()}
        window.average_active_stack()
        return next(one for one in window.experiment.items() if one.item_id not in before)

    averages = [by_mouse(name) for name in ("w033_CL", "w034_CR")]
    window.workspace.select_datasets([one.item_id for one in averages])
    with patch.object(window, "_select_xmcd_sources", lambda **_options: tuple(averages)):
        window.calculate_selected_xmcd()
    window.workspace.select_datasets([window.experiment.items()[-1].item_id])

    def check_and_show(dialog) -> bool:
        dialog.show()
        dialog.resize(600, 450)
        dialog.btn_check.click()
        settle(100)
        dialog.grab().save(str(OUT / "macro-from-history.png"))
        dialog.hide()
        return False

    with patch.object(app_macros, "run_dialog", check_and_show):
        window.macro_from_history()

if not ONLY or "scan-list" in ONLY:
    from datetime import datetime, timedelta  # noqa: E402

    from pyathina.scan_window import Box  # noqa: E402
    from tests.test_elmitec import _file_header, _image_header  # noqa: E402

    data = Path(tmp.name) / "beamtime December"
    side = 256
    rows, columns = np.mgrid[-1:1:side * 1j, -1:1:side * 1j]
    pattern = np.tanh(7 * np.sin(6 * columns + 2 * np.sin(4 * rows)))
    light = np.exp(-1.6 * (rows**2 + columns**2))
    noise = np.random.default_rng(12)

    def edge(number: int) -> float:
        """The brightness of an image: two peaks and a step, as at the Fe edges."""
        return 1 + 0.8 * np.exp(-(((number - 48) / 3) ** 2)) + 0.5 * np.exp(-(((number - 80) / 4) ** 2)) + 0.2 * (number > 45)

    for folder, scan_id, count, minutes in (
        ("0385 overview", "0385", 1, 0), ("0386 Fe L3 XMCD", "0386", 24, 6), ("0387 Fe L3 XMCD", "0387", 24, 13),
        ("0388 Fe XAS", "0388", 40, 25), ("0389 Fe XAS 300 K", "0389", 120, 44), ("0390 Fe L3 XAS", "0390", 88, 70),
    ):
        (data / folder).mkdir(parents=True)
        for number in range(count):
            at = datetime(2026, 12, 14, 13, 2, 10) + timedelta(minutes=minutes, seconds=8 * number)
            image = light * edge(number) * (900 + 160 * pattern * (1 if int(scan_id) % 2 else -1)) + noise.normal(0, 25, (side, side))
            path = data / folder / f"{at:%Y%m%d_%H%M%S}-20261214-{scan_id}.dat"
            path.write_bytes(
                _file_header(width=side, height=side, images=1) + _image_header(start_voltage=2.2) + np.clip(image, 0, 60000).astype("<u2").tobytes()
            )
            os.utime(path, (at.timestamp(), at.timestamp()))
    window.show_scan_list()
    scans = window.scan_window
    scans.set_folder(str(data))
    while scans._last_look is None or scans.looker.going is not None:
        settle(50)
    for row, scan in enumerate(scans.model.rows):
        note = {
            "0386": "C+, good", "0387": "C−, same place", "0388": "beam dump at the end: use the first 30", "0389": "sample warm",
        }.get(scan.scan_id)
        if note:
            scans.notes.type(scan, note, "")
    scans.model.set_notes(*scans._texts(scans.model.scans))
    scans.model.mark([scan for scan in scans.model.rows if scan.scan_id in ("0386", "0387", "0389")], True)
    window.scan_window.context.sources = lambda: [Path(one) for scan in scans.model.rows if scan.scan_id in ("0386", "0387") for one in scan.paths]
    scans.experiment_changed()
    scans.resize(1290, 560)
    scans.list.setCurrentIndex(scans.model.index(0, 0))
    settle(1500)
    scans.preview.set_box(Box(94, 70, 158, 118, side, side))
    while scans.preview.previews.waits():
        settle(50)
    settle(300)
    scans.edit_folder.setText("/Users/me/Data/beamtime December")
    capture(
        "scan-list",
        scans,
        "Scan List",
        [
            (scans.edit_folder, "Folder", "Your data."),
            (scans.btn_refresh, "Refresh", "Looks at once."),
            (scans.cmb_show, "Show and Filter", "All rows, or some."),
            (scans.list.viewport().mapTo(scans, QPoint(560, 160)), "The list", "The newest first."),
            (scans.preview, "The images", "And the curve of a rectangle."),
            (scans.btn_import, "Import", "As a stack. Export is on the left."),
        ],
    )
    scans.close()

if not ONLY or "figure-page" in ONLY or "user-data" in ONLY:
    for one in list(window.stack_display_windows.values()):
        one.close()
    settle(100)
    window.open_example()
    for one in window.notebook_windows.values():
        one.close()
    example_window("XMLD_stack")
    example_window("flat_field")
    example_window("CL_raw")
    window.display_experiment_item(example_item("Au_4f").item_id)
    settle(300)
    window.new_figure()
    settle(900)
    page = list(window.figure_windows.values())[-1]
    page.resize(860, 720)
    settle(500)
    save_page = [
        (page.btn_panels, "Panels", "What is in the figure."),
        (page.cmb_journal, "For", "The journal."),
        (page.cmb_width, "Width", "One or two columns."),
        (QPoint(page.width() // 2 - 40, page.height() // 2 - 60), "A panel", "Click it for its options."),
        (QPoint(330, page.height() - 16), "The last line", "Whether it fits."),
    ]
    capture("figure-page", page, "New Figure", save_page)
    page.close()
    window.workspace.btn_details.setChecked(False)
    window.resize(560, 330)
    window.workspace.data_tree.expandAll()
    capture("user-data", window, "UserData", [(QPoint(190, 146), "UserData", "What you wrote.")])

if not ONLY or "notebook" in ONLY:
    from pyathina.figure_clipboard import copy_view_figure  # noqa: E402

    window.open_example()
    for one in window.notebook_windows.values():
        one.close()
    kept = window.experiment.add_notebook("Fe squares", """# Fe squares, first look
Sample **Fe_07**, annealed at 420 K. Light at 45 degrees to the edges.

- Flat field divided, 12 frames averaged
- Next: the *same* place at 80 K

| Edge | Energy (eV) | Frames |
|:-----|------------:|-------:|
| Fe L3 | 708.0 | 12 |
| Fe L2 | 721.2 | 24 |

""")
    window.show_notebook(kept.notebook_id)
    notes = window.notebook_windows[kept.notebook_id]
    notes.resize(560, 720)
    notes.text_edit.moveCursor(notes.text_edit.textCursor().MoveOperation.End)
    window.display_experiment_item(example_item("Au_4f").item_id)
    settle(300)
    graph = next(one for one in window.saved_profile_windows.values() if one.item_id == example_item("Au_4f").item_id)
    copy_view_figure(graph.plot_widget)
    notes.text_edit.paste()
    notes.text_edit.setPlainText(notes.text_edit.toPlainText().replace("![Picture 1]", "![Au 4f of the clean sample]"))
    graph.close()
    notes.btn_read.click()
    settle(300)
    capture(
        "notebook",
        notes,
        "Notebook",
        [
            (notes.btn_write, "Write", "The text as you type it."),
            (notes.btn_read, "Read", "The finished page."),
            (notes.btn_picture, "Add Picture…", "Or paste it."),
            (notes.btn_export, "Export", "PDF or Markdown."),
        ],
    )
    notes.close()

# ------------------------------------------------- Stitch Spectra
# Five made-up windows of an Fe 2p spectrum, each with a brightness of its own.
if not ONLY or "stitch-spectra" in ONLY:
    from pyathina.stitch_spectra import Window  # noqa: E402
    from pyathina.stitch_window import StitchSource, StitchWindow  # noqa: E402

    def fe_2p(energy):
        lines = ((707.3, 1.4, 900.0), (711.0, 3.0, 600.0), (720.3, 2.5, 800.0))
        return 700.0 + 15.0 * (energy - 700.0) + sum(
            height * np.exp(-4.0 * np.log(2.0) * ((energy - centre) / fwhm) ** 2) for centre, fwhm, height in lines
        )

    along = np.linspace(0.0, 6.5, 1100)
    of_noise = np.random.default_rng(12)
    parts = [
        Window(start + along, of_noise.poisson(20.0 * g * fe_2p(start + along)) / 20.0,
               f"Layer {layer} ({start + 3.25:.6g} V)", np.linspace(-1.0, 1.0, 1100))
        for layer, (start, g) in enumerate(zip(700.0 + 3.9 * np.arange(5), (1.0, 0.97, 1.03, 1.12, 0.88)))
    ]
    stitching = StitchWindow(
        lambda: StitchSource("Fe2p_windows · 5 layers", parts, "Kinetic Energy (eV)"), print, start_voltages=print,
    )
    stitching.cmb_match.setCurrentIndex(stitching.cmb_match.findData("factor"))
    stitching.show()
    settle(300)
    capture(
        "stitch-spectra",
        stitching,
        "Stitch Spectra",
        [
            (stitching.table, "Windows", "One row for each: its tick and what it was matched by."),
            (stitching.cmb_match, "Match by", "What may differ from window to window."),
            (stitching.cmb_join, "Join", "How overlapping windows become one curve."),
            (stitching.lbl_agreement, "Agreement", "How well the overlaps agree."),
            (stitching.plot, "Spectra", "Matched and stitched, and as measured."),
            (stitching.plot_difference, "Difference", "What is left in the overlaps."),
        ],
    )
    stitching.close()

print("Wrote manual screenshots to", OUT, flush=True)
tmp.cleanup()
os._exit(0)
