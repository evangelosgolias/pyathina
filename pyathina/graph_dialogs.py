"""The windows pyqtgraph opens for a graph belong to the graph.

Export... in a graph's right-click menu, the file dialog after it and the
color dialogs of a color scale's handle and of Export's background stood
alone: they stayed open when the graph was closed. Close in the Export window
then failed, each time ("wrapped C/C++ object of type QGraphicsRectItem has
been deleted": the frame it draws around what is exported had gone with the
graph), and on Windows and Linux athina went on running with nothing else open.

What goes wrong with an export is said in a message, not as an error of
athina's; graphs can be saved as SVG with a Qt that closes its paths; and the
CSV and HDF5 files hold the numbers of the curves, all of them.
"""

from __future__ import annotations

import csv
import io
import itertools
import logging
import re
import shutil
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import QMessageBox
from pyqtgraph import BarGraphItem, ColorButton, PlotCurveItem, PlotDataItem, PlotItem, ScatterPlotItem
from pyqtgraph.exporters import CSVExporter, Exporter, HDF5Exporter, ImageExporter, SVGExporter
from pyqtgraph.graphicsItems.GradientEditorItem import GradientEditorItem
from pyqtgraph.GraphicsScene.exportDialog import ExportDialog
from pyqtgraph.GraphicsScene.GraphicsScene import GraphicsScene

from pyathina import plot_options
from pyathina.plot_options import transformed
from pyathina.tiff_export import replaced_when_whole

logger = logging.getLogger(__name__)

_svg = sys.modules[SVGExporter.__module__]
_correct_coordinates = _svg.correctCoordinates
_file_save_dialog = Exporter.fileSaveDialog
_file_save_finished = Exporter.fileSaveFinished
_raise_color_dialog = GradientEditorItem.raiseColorDialog
_select_color = ColorButton.selectColor
_export_csv = CSVExporter.export
_export_hdf5 = HDF5Exporter.export
_export_image = ImageExporter.export
_remove_item = PlotItem.removeItem


def _view_of(scene):
    """The widget that shows ``scene``. (Its window can go on without it: the
    overview of saved profiles makes its graphs anew.)"""
    views = scene.views() if scene is not None and not sip.isdeleted(scene) else ()
    return views[0] if views else None


def _window_of(scene):
    """The window that shows ``scene``."""
    view = _view_of(scene)
    return None if view is None else view.window()


class _GoesWith(QObject):
    """Calls ``close`` as soon as ``window`` is closed: some of athina's are only
    hidden then (Z profile, Sum rules, the periodic table), and Qt leaves the
    dialogs that belong to them open."""

    def __init__(self, dialog, window, close) -> None:
        super().__init__(dialog)
        self._close = close
        window.installEventFilter(self)

    def eventFilter(self, _window, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QEvent.Type.Hide and not event.spontaneous():  # (minimized, it is)
            self._close()
        return False


def _say(exporter, error: Exception, parent) -> None:
    """Why nothing was exported."""
    logger.warning("Export of a graph: %s", error, exc_info=True)
    text = f"Nothing was exported: {str(error) or type(error).__name__}"
    if not isinstance(exporter.item, PlotItem) and "PlotItem" in str(error):
        text = 'This format is for one plot: select "Plot" under "Entire Scene", then press Export again.'
    QMessageBox.warning(parent, "Export", text)


class _ExportWindow(ExportDialog):
    def eventFilter(self, graph, event) -> bool:  # noqa: N802 (Qt's name)
        """Some windows are only hidden when they are closed (Z profile, Sum
        rules, the periodic table): this one closes with them too."""
        if event.type() == QEvent.Type.Hide and not event.spontaneous() and not graph.window().isVisible():
            self.close()
        return False

    def close(self) -> None:
        if not sip.isdeleted(self.selectBox):
            self.selectBox.hide()
        self.setVisible(False)

    def exportFormatChanged(self, item, previous) -> None:  # noqa: N802 (pyqtgraph's name)
        try:
            super().exportFormatChanged(item, previous)
        except AttributeError:
            # The plot chosen has left the graph (a series of roses arranged
            # anew): list those it has now.
            QTimer.singleShot(0, self.updateItemList)

    def exportClicked(self) -> None:  # noqa: N802 (pyqtgraph's name)
        try:
            super().exportClicked()
        except Exception as error:
            _say(self.currentExporter, error, self)

    def copyClicked(self) -> None:  # noqa: N802 (pyqtgraph's name)
        try:
            super().copyClicked()
        except Exception as error:
            _say(self.currentExporter, error, self)


def _show_export_dialog(scene, *_checked) -> None:
    """Export... in the right-click menu: a window of the graph, which Qt
    deletes with it."""
    if scene.exportDialog is None or sip.isdeleted(scene.exportDialog):
        scene.exportDialog = _ExportWindow(scene)
    view = _view_of(scene)
    if view is not None and scene.exportDialog.parentWidget() is not view:
        scene.exportDialog.setParent(view, Qt.WindowType.Window)
        view.installEventFilter(scene.exportDialog)
    scene.exportDialog.show(scene.contextMenuItem)


def _show_file_dialog(exporter, *args, **kwargs) -> None:
    """Where to save what is exported: a window of the graph too. (pyqtgraph
    makes it without a parent, and shows it at once.)"""
    module, view = sys.modules[Exporter.__module__], _view_of(exporter.getScene())
    without_parent = module.FileDialog
    module.FileDialog = lambda: without_parent(view)
    try:
        _file_save_dialog(exporter, *args, **kwargs)
    finally:
        module.FileDialog = without_parent
    if view is not None:
        _GoesWith(exporter.fileDialog, view.window(), exporter.fileDialog.close)
    exporter.fileDialog.finished.connect(exporter.fileDialog.deleteLater)


def _file_chosen(exporter, file_name: str) -> None:
    parent = exporter.fileDialog.parent()
    # pyqtgraph adds the extension after Qt has asked whether the file may be
    # replaced: "line" replaced a line.csv without a word.
    ending = re.search(r"\*(\.\w+)\b", exporter.fileDialog.selectedNameFilter())
    if ending is not None and Path(file_name).suffix.lower() != ending[1].lower():
        file_name += ending[1].lower()
        if Path(file_name).exists() and QMessageBox.question(
            parent, "Export", f"{Path(file_name).name} already exists. Do you want to replace it?"
        ) != QMessageBox.StandardButton.Yes:
            return
    target = Path(file_name)
    try:
        # (Written straight over it, an earlier export was lost when the
        # writing failed: a full disk.)
        with without_frame(exporter.getScene()), replaced_when_whole(target) as beside:
            if isinstance(exporter, HDF5Exporter) and target.exists() and not target.samefile(beside):
                shutil.copyfile(target, beside)  # the graph is added to what the file holds
            _file_save_finished(exporter, str(beside))
    except Exception as error:
        _say(exporter, error, parent)


def _curves_of(plot) -> list[tuple[str | None, np.ndarray, np.ndarray]]:
    """(name, x, y) of each curve shown that has numbers: the curve's own, not
    the points drawn (their log10 on log axes, thinned out, or only those
    shown), with x as the axis of a scaled line profile counts it. Compare's
    is in a view of its own beside the graph's, which the axis at the right
    is of; the lines of Measure and the dot of Point trace are no curves."""
    items = [(item, item.name()) for item in plot.curves]
    right = plot.getAxis("right")
    beside = right.linkedView()
    if beside is not None and beside is not plot.getViewBox() and beside.isVisible():
        items += [(item, item.name() or right.labelText or None) for item in beside.addedItems if isinstance(item, PlotDataItem)]
    scale = float(getattr(plot.getAxis("bottom"), "data_scale", 1.0))
    curves = []
    for item, name in items:
        if not item.isVisible() or getattr(item, "not_a_curve", False):
            continue
        x, y = item.getOriginalDataset() if hasattr(item, "getOriginalDataset") else item.getData()
        if x is not None and y is not None and len(x):
            curves.append((name, np.asarray(x) if scale == 1.0 else np.asarray(x) * scale, np.asarray(y)))
    if not curves:
        raise ValueError("this graph has no curve with numbers.")
    return curves


def _x_is_written(exporter, curves, number: int) -> bool:
    """Whether curve ``number`` gets its x values. With one x for all, those
    that have other x values keep theirs: they stood beside the first's."""
    if exporter.params["columnMode"] == "(x,y) per plot" or not number:
        return True
    first, x = curves[0][1], curves[number][1]
    return len(x) != len(first) or not bool(np.all((x == first) | ((x != x) & (first != first))))


def _digits(value, precision: int) -> str:
    """``precision`` digits after the point; below 1, that many that count (a
    current of 1.2e-12 A was written as 0.0000000000)."""
    small = bool(abs(value) < 1)
    return np.format_float_positional(
        value, precision=max(1, precision) if small else precision, fractional=not small, trim="-"
    )


def _write_csv(exporter, fileName=None) -> None:  # noqa: N803 (pyqtgraph's name)
    """In place of pyqtgraph's, whose second file from one Export window had
    no x column any more."""
    if fileName is None or not isinstance(exporter.item, PlotItem):
        _export_csv(exporter, fileName)
        return
    curves, header, columns = _curves_of(exporter.item), [], []
    for number, (name, x, y) in enumerate(curves):
        titles = (f"x{number:04}", f"y{number:04}") if name is None else (f"{name}_x", f"{name}_y")
        if _x_is_written(exporter, curves, number):
            header.append(titles[0])
            columns.append(x)
        header.append(titles[1])
        columns.append(y)
    precision = int(exporter.params["precision"])
    with open(fileName, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="," if exporter.params["separator"] == "comma" else "\t")
        writer.writerow(header)
        for row in itertools.zip_longest(*columns, fillvalue=""):
            writer.writerow([value if isinstance(value, str) else _digits(value, precision) for value in row])


def _write_hdf5(exporter, fileName=None) -> None:  # noqa: N803 (pyqtgraph's name)
    """In place of pyqtgraph's, which wrote what is drawn, and nothing where a
    curve is empty. The file is laid out as before: rows x, y (x, y ...), or
    a group with x and y of each curve where they have not all the same x."""
    if fileName is None or not isinstance(exporter.item, PlotItem):
        _export_hdf5(exporter, fileName)
        return
    import h5py

    curves, name = _curves_of(exporter.item), exporter.params["Name"]
    x_too = [_x_is_written(exporter, curves, number) for number in range(len(curves))]
    one_x = exporter.params["columnMode"] != "(x,y) per plot"
    # Made in memory and written by Python: HDF5 does not survive a disk that
    # is full, it ended athina.
    path = Path(fileName)
    there = path.exists()
    memory = io.BytesIO(path.read_bytes() if there else b"")
    # (With "a", a file that HDF5 cannot read would be emptied.)
    with h5py.File(memory, "r+" if there else "w") as file:
        if name in file:  # (Qt has asked whether to replace it.)
            del file[name]
        if len({len(x) for _name, x, _y in curves}) > 1 or (one_x and any(x_too[1:])):
            group = file.create_group(name)
            for number, (curve, x, y) in enumerate(curves):
                curve = str(number) if curve is None else curve
                while curve in group:  # two of the same name
                    curve += "_"
                group.create_dataset(curve, data=np.array([x, y], dtype=float))
        else:
            rows = [row for too, (_name, x, y) in zip(x_too, curves, strict=True) for row in ((x, y) if too else (y,))]
            file.create_dataset(name, data=np.array(rows, dtype=float))
    path.write_bytes(memory.getbuffer())


def _write_image(exporter, fileName=None, toBytes=False, copy=False):  # noqa: N803 (pyqtgraph's names)
    """The file is written by Python, which says when it could not be: Qt did
    not when only the end of a picture had no room on the disk."""
    if fileName is None:
        return _export_image(exporter, fileName, toBytes, copy)
    # (figure_export needs this module.)
    from pyathina.figure_export import picture_file

    path = Path(fileName)
    path.write_bytes(picture_file(_export_image(exporter, toBytes=True), path.suffix.lstrip(".")))
    return True


def _coordinates_of_closed_paths(node, defs, item, options) -> None:
    """pyqtgraph moves the points of what Qt drew as SVG. Qt 6.11 ends a closed
    path with a Z, in which it looked for x and y: no graph could be saved.
    They are taken out for it, and put back."""
    closed = []
    for path in node.getElementsByTagName("path"):
        points, ends = [], []
        for part in path.getAttribute("d").split():
            if part in ("Z", "z"):
                ends.append(len(points))
            else:
                points.append(part)
        if ends:
            path.setAttribute("d", " ".join(points))
            closed.append((path, ends))
    _correct_coordinates(node, defs, item, options)
    for path, ends in closed:
        points = path.getAttribute("d").split()
        for end in reversed(ends):
            points.insert(end, "Z")
        path.setAttribute("d", " ".join(points))


def _show_color_dialog(gradient, tick) -> None:
    """The color of a handle. It stays a window of its own, which leaves the
    image free to be looked at while the color is chosen, but goes with it."""
    window = _window_of(gradient.scene())
    if window is not None and not gradient.colorDialog.property("_pyathina_goes_with_its_graph"):
        window.destroyed.connect(gradient.colorDialog.hide)
        _GoesWith(gradient.colorDialog, window, gradient.colorDialog.hide)  # (close would take the color back)
        gradient.colorDialog.setProperty("_pyathina_goes_with_its_graph", True)
    _raise_color_dialog(gradient, tick)


def _not_for_this_item(_item, *_args) -> None:
    """Plot Options of the right-click menu (FFT, Downsample, Clip to View,
    Alpha) ask every item of a graph; the edges of a filled area, a line
    being drawn, dots and bars have no such mode, which was an error."""


def _average_with_curve(plot, curve) -> None:
    """Average of Plot Options: the curves shown at the same x, and made again
    when one of them changes. pyqtgraph took them point by point whatever
    their x, began again where one had another number of points, averaged
    the logarithms on log axes, and kept the line when a curve changed."""
    if not _is_averaged(curve):
        return
    if not getattr(curve, "_average_follows", False):
        curve._average_follows = True
        curve.sigPlotChanged.connect(_average_again)
        curve.visibleChanged.connect(partial(_average_again, curve))
    if not plot.avgCurves:
        line = PlotDataItem()
        line.is_an_average = True
        line.mean_drawn = _mean_spectrum
        line.setPen(plot.avgPen)
        line.setShadowPen(plot.avgShadowPen)
        line.setZValue(100)
        plot.addItem(line, skipAverage=True)
        line.setAlpha(1.0, False)
        plot.avgCurves[()] = [0, line]
    _draw_average(plot)


def _is_averaged(curve) -> bool:
    return isinstance(curve, PlotDataItem) and not (
        getattr(curve, "not_a_curve", False) or getattr(curve, "is_an_average", False)
    )


def _average_again(curve) -> None:
    view = None if sip.isdeleted(curve) else curve.getViewBox()
    plot = view.parentItem() if view is not None else None
    if isinstance(plot, PlotItem) and curve in plot.curves:
        _draw_average(plot)


def _averaged_curves(plot) -> list[tuple]:
    data = [(curve, *curve.getOriginalDataset()) for curve in plot.curves if _is_averaged(curve) and curve.isVisible()]
    return [(curve, x, y) for curve, x, y in data if x is not None and len(y)]


def _mean_spectrum(line, modes: dict) -> tuple[np.ndarray, np.ndarray]:
    """Average with Power Spectrum (FFT) on: the mean of the magnitudes shown. A
    magnitude is not linear: of the mean of two waves half a period apart it
    was 0, where both curves have their peak."""
    view = line.getViewBox()
    plot = view.parentItem() if view is not None else None
    curves = [
        transformed(x, y, modes, line.opts["logMode"][0])
        for _curve, x, y in (_averaged_curves(plot) if isinstance(plot, PlotItem) else ())
    ]
    curves = [(x, y) for x, y in curves if x.size]
    return _mean_curve(curves) if curves else (np.empty(0), np.empty(0))


def _draw_average(plot) -> None:
    if not plot.avgCurves or not plot.ctrl.averageGroup.isChecked():
        return
    # (profile_operations needs this module's graphs.)
    from pyathina.profile_operations import over_energies

    line = plot.avgCurves[()][1]
    if line not in plot.items:  # (the graph is being emptied)
        return
    data = _averaged_curves(plot)
    try:
        period = _common_period(plot, [curve for curve, _x, _y in data])
        energies = over_energies(plot.getAxis("bottom").labelText)
        mean = _mean_curve([(x, y) for _curve, x, y in data], period, energies=energies)
        line.setData(*mean, stepMode=data[0][0].opts["stepMode"])
    except (ValueError, IndexError):  # no curve, or none that can be told apart
        line.setData([], [])


def _common_period(plot, curves) -> float | None:
    """The period of ``curves`` if all of them hold angles that repeat with
    the same: their window knows."""
    known = getattr(_window_of(plot.scene()), "angle_period_of", None)
    periods = {known(curve) for curve in curves} if known is not None else set()
    return periods.pop() if len(periods) == 1 else None


def _mean_curve(curves, period: float | None = None, *, energies: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The mean of curves at the x of the first, or of the first field loop:
    between the points of the others, and missing where one of them has no
    value. ValueError with two loops over unlike fields (which branch?).
    ``energies``: a spectrum scanned up and down is no loop. ``period``: that
    of angles, whose mean is a circular one."""
    from pyathina.profile_operations import aligned_profile_values, mean_of_curves, there_and_back

    x = np.asarray(curves[0][0])
    if any(not np.array_equal(own_x, x, equal_nan=True) for own_x, _y in curves):
        if not energies:
            x = next((np.asarray(own_x) for own_x, _y in curves if there_and_back(own_x)), x)
        curves = [(x, aligned_profile_values(x, own_x, y, energies=energies, period=period)) for own_x, y in curves]
    return x, mean_of_curves(np.array([y for _x, y in curves]), period)


def _removed(plot, item) -> None:
    was_averaged = item in plot.curves
    _remove_item(plot, item)
    if was_averaged:
        _draw_average(plot)


def _show_button_color_dialog(button, *_checked) -> None:
    """The color of a button (Export's background): its dialog stayed, and
    changed nothing any more. The button is hidden with its window, and when
    another format replaces it."""
    if not button.colorDialog.property("_pyathina_goes_with_its_graph"):
        _GoesWith(button.colorDialog, button, button.colorDialog.hide)
        button.colorDialog.setProperty("_pyathina_goes_with_its_graph", True)
    _select_color(button)


@contextmanager
def without_frame(scene):
    """``scene`` as it is painted into a figure: without the yellow frame of an
    Export window that is open (it was in every copy of the graph)."""
    dialog = getattr(scene, "exportDialog", None)
    frame = None if dialog is None or sip.isdeleted(dialog) or not dialog.selectBox.isVisible() else dialog.selectBox
    if frame is not None:
        frame.hide()
    try:
        yield
    finally:
        if frame is not None:
            frame.show()


def install() -> None:
    """From now on, for the graphs that are made after this."""
    plot_options.install()
    GraphicsScene.showExportDialog = _show_export_dialog
    Exporter.fileSaveDialog = _show_file_dialog
    Exporter.fileSaveFinished = _file_chosen
    CSVExporter.export = _write_csv
    HDF5Exporter.export = _write_hdf5
    ImageExporter.export = _write_image
    _svg.correctCoordinates = _coordinates_of_closed_paths
    GradientEditorItem.raiseColorDialog = _show_color_dialog
    PlotItem.addAvgCurve = _average_with_curve
    PlotItem.removeItem = _removed
    for kind in (BarGraphItem, PlotCurveItem, ScatterPlotItem):
        for name in ("setFftMode", "setDownsampling", "setClipToView", "setAlpha"):
            if not hasattr(kind, name):
                setattr(kind, name, _not_for_this_item)
    ColorButton.selectColor = _show_button_color_dialog
