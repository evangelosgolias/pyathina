"""The windows pyqtgraph opens for a graph close with it: Export... of the
right-click menu, the file dialog after it, the color dialog of a color scale."""

from __future__ import annotations

import csv
import errno
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtCore import QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication, QColorDialog, QDialog, QMainWindow, QMessageBox
from pyqtgraph import ColorButton, GraphicsLayoutWidget
from pyqtgraph.exporters import CSVExporter, Exporter, HDF5Exporter, ImageExporter, SVGExporter
from pyqtgraph.GraphicsScene.exportDialog import ExportDialog

from pyathina.figure_clipboard import render_view
from pyathina.models import ImageStack
from tests.full_disk import full_disk
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class _FileDialog(QDialog):
    """Stands in for pyqtgraph's (a real one writes in the user's settings)."""

    fileSelected = pyqtSignal(str)

    def _nothing(self, *_args) -> None:
        pass

    setFileMode = setAcceptMode = setNameFilter = setNameFilters = setDirectory = _nothing

    def selectedNameFilter(self) -> str:
        return "*.csv"


def _shown(kind) -> list:
    return [window for window in QApplication.topLevelWidgets() if isinstance(window, kind) and window.isVisible()]


class GraphDialogsTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        failed = []
        before, sys.excepthook = sys.excepthook, lambda kind, value, _trace: failed.append(f"{kind.__name__}: {value}")
        self.addCleanup(lambda: self.assertEqual(failed, []))
        self.addCleanup(setattr, sys, "excepthook", before)
        self.window.show()

    def graph(self):
        """A saved line profile in its window."""
        x = np.arange(20.0)
        item = self.window.experiment.add_profile(
            xr.DataArray(x**2, dims=("x",), coords={"x": x}, name="line"), name="line", kind="line"
        )
        self.window.display_saved_profile(item)
        graph = self.window.saved_profile_windows[item.item_id]
        self.assertTrue(self._wait_until(graph.isVisible))
        return graph

    def export_window(self, graph) -> ExportDialog:
        """Export... of its right-click menu."""
        scene = graph.plot_widget.scene()
        scene.contextMenuItem = getattr(graph, "item", None) or graph.plot_widget.getPlotItem().vb
        scene.contextMenu[0].trigger()
        self.assertTrue(self._wait_until(scene.exportDialog.isVisible))
        return scene.exportDialog

    def test_export_closes_with_its_graph(self) -> None:
        """It stayed, and Close failed each time: "wrapped C/C++ object of type
        QGraphicsRectItem has been deleted"."""
        graph = self.graph()
        dialog = self.export_window(graph)
        self.assertEqual((dialog.windowTitle(), dialog.isWindow()), ("Export", True))
        dialog.ui.closeBtn.click()
        self.assertEqual((dialog.isVisible(), graph.isVisible()), (False, True))
        self.assertIs(self.export_window(graph), dialog)  # the same again
        graph.close()
        self.assertTrue(self._wait_until(lambda: sip.isdeleted(dialog)))
        self.assertEqual(_shown(ExportDialog), [])

    def test_with_a_window_that_is_only_hidden(self) -> None:
        """Closed, the live profiles, the sum rules, the angle histogram and
        the photoemission database are kept and shown again: Export... stayed
        on the screen without its graph, and so did the file dialog."""
        self.window.show_xps_reference()
        database = self.window.xps_reference_window
        plot = database.cross_section_plot
        with patch.object(sys.modules[Exporter.__module__], "FileDialog", _FileDialog):
            dialog = self.export_window(SimpleNamespace(plot_widget=plot))
            dialog.ui.exportBtn.click()
            self.assertEqual(len(_shown(_FileDialog)), 1)
            database.close()
            self.assertFalse(sip.isdeleted(database))
            self.assertEqual(_shown(ExportDialog) + _shown(_FileDialog), [])
        self.assertFalse(dialog.selectBox.isVisible())  # no frame when it is shown again
        self.window.show_xps_reference()
        self.assertIs(self.export_window(SimpleNamespace(plot_widget=plot)), dialog)

    def test_the_style_popup_of_a_live_profile(self) -> None:
        """⌘W of the Mac's menu bar reaches the window behind the pop-up:
        it stayed, over nothing."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.arange(16.0).reshape(1, 4, 4), name="img"))
        self.window.display_experiment_item(item_id)
        viewer = self.window.stack_display_windows[item_id].viewer
        viewer._set_line_roi_points(QPointF(0.0, 0.0), QPointF(3.0, 3.0))
        viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        profile._show_profile_style_panel()
        self.assertTrue(profile._profile_style_panel.isVisible())
        profile.close()
        self.assertFalse(profile._profile_style_panel.isVisible())

    def test_nothing_stays_when_athina_ends(self) -> None:
        """On Windows and Linux it went on running with that window alone."""
        self.export_window(self.graph())
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.assertTrue(self._wait_until(lambda: not _shown(ExportDialog)))

    def test_a_window_of_no_other_ends_with_athina(self) -> None:
        """"Matplotlib Window" of Export..., or a plot made in the console:
        athina went on running with it (Windows, Linux)."""
        figure = type("MainWindow", (QMainWindow,), {"__module__": "matplotlib.backends.backend_qt"})()
        self.addCleanup(dispose, figure)
        figure.show()
        self.window._close_data_windows()  # another experiment
        self.assertTrue(figure.isVisible())
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.assertFalse(figure.isVisible())

    def test_plots_arranged_anew_while_export_is_open(self) -> None:
        """A series of roses has other plots after a change of its layout: the
        formats of Export... raised "'NoneType' object has no attribute 'views'"."""
        view = GraphicsLayoutWidget()
        self.addCleanup(dispose, view)
        view.addPlot()
        view.show()
        dialog = self.export_window(SimpleNamespace(plot_widget=view, item=view.getItem(0, 0).vb))
        view.clear()
        plots = [view.addPlot(), view.addPlot()]
        formats = dialog.ui.formatList
        for row in range(formats.count()):
            formats.setCurrentRow(row)
        tree = dialog.ui.itemTree
        listed = lambda: [tree.topLevelItem(0).child(row).gitem for row in range(tree.topLevelItem(0).childCount())]
        self.assertTrue(self._wait_until(lambda: len(listed()) == 2))
        self.assertEqual(set(map(id, listed())), set(map(id, plots)))

    def test_the_file_dialog_too(self) -> None:
        with patch.object(sys.modules[Exporter.__module__], "FileDialog", _FileDialog), tempfile.TemporaryDirectory() as folder:
            graph = self.graph()
            dialog = self.export_window(graph)
            dialog.ui.exportBtn.click()
            chosen = _shown(_FileDialog)
            self.assertEqual([one.parentWidget().window() for one in chosen], [graph])
            chosen[0].fileSelected.emit(str(Path(folder) / "line.csv"))
            chosen[0].accept()
            with open(Path(folder) / "line.csv", encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual([float(value) for value in rows[4][:2]], [3.0, 9.0])
            dialog.ui.exportBtn.click()
            self.assertEqual(len(_shown(_FileDialog)), 1)
            graph.close()
            self.assertTrue(self._wait_until(lambda: not _shown(_FileDialog)))

    def test_an_earlier_export_stays_when_the_disk_is_full(self) -> None:
        """It was replaced by the beginning of the new one, of a picture
        without a word, and a full disk ended athina in an HDF5 file."""
        plot = self.graph().plot_widget.getPlotItem()
        with tempfile.TemporaryDirectory() as folder:
            for kind, ending in ((CSVExporter, ".csv"), (HDF5Exporter, ".h5"), (ImageExporter, ".png"), (SVGExporter, ".svg")):
                with self.subTest(ending=ending):
                    path = Path(folder) / f"line{ending}"
                    exporter = kind(plot)
                    exporter.fileDialog = SimpleNamespace(
                        parent=lambda: None, opts={}, selectedNameFilter=lambda ending=ending: f"*{ending}"
                    )
                    with patch.object(QMessageBox, "warning") as said:
                        exporter.fileSaveFinished(str(path))
                        said.assert_not_called()
                        earlier = path.read_bytes()
                        plot.setTitle(f"another graph {ending}")
                        with full_disk(), self.assertLogs("pyathina.graph_dialogs", "WARNING"):
                            exporter.fileSaveFinished(str(path))
                    self.assertIn(os.strerror(errno.ENOSPC), said.call_args.args[2])
                    self.assertEqual(path.read_bytes(), earlier)
                    self.assertEqual([one.name for one in Path(folder).iterdir()], [path.name])
                    path.unlink()

    def test_a_graph_is_added_to_an_hdf5_file(self) -> None:
        plot = self.graph().plot_widget.getPlotItem()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "line.h5"
            with h5py.File(path, "w") as file:
                file["mine"] = np.arange(5.0)
            exporter = HDF5Exporter(plot)
            exporter.fileDialog = SimpleNamespace(parent=lambda: None, opts={}, selectedNameFilter=lambda: "*.h5")
            exporter.fileSaveFinished(str(path))
            with h5py.File(path) as file:
                self.assertEqual(sorted(file), ["Export", "mine"])
                np.testing.assert_array_equal(file["mine"], np.arange(5.0))
                np.testing.assert_array_equal(file["Export"], [np.arange(20.0), np.arange(20.0) ** 2])
            # One that is damaged is left alone.
            path.write_bytes(b"no HDF5 file")
            with patch.object(QMessageBox, "warning") as said, self.assertLogs("pyathina.graph_dialogs", "WARNING"):
                exporter.fileSaveFinished(str(path))
            said.assert_called_once()
            self.assertEqual(path.read_bytes(), b"no HDF5 file")

    def test_a_graph_as_svg(self) -> None:
        """Qt 6.11 closes paths with a Z: "not enough values to unpack"."""
        plot = self.graph().plot_widget.getPlotItem()
        plot.plot([0, 5, 9], [0, 300, 100], fillLevel=0, brush="r")
        written = SVGExporter(plot).export(toBytes=True)
        written = written if isinstance(written, bytes) else written.encode()
        self.assertTrue(QSvgRenderer(written).isValid())
        self.assertIn(b"Z", written)

    def test_what_goes_wrong_is_said(self) -> None:
        """A list of numbers is written for one plot, not for the scene."""
        dialog = self.export_window(self.graph())
        dialog.ui.itemTree.setCurrentItem(dialog.ui.itemTree.topLevelItem(0))
        dialog.ui.formatList.setCurrentRow(0)
        self.assertTrue(dialog.ui.formatList.currentItem().text().startswith("CSV"))
        with patch.object(QMessageBox, "warning") as said, self.assertLogs("pyathina.graph_dialogs", "WARNING"):
            dialog.ui.exportBtn.click()
        self.assertIn('select "Plot"', said.call_args.args[2])
        self.assertEqual(_shown(_FileDialog), [])

    def test_the_color_dialog_of_a_color_scale(self) -> None:
        """It stays a window of its own, which leaves the image free."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.arange(16.0).reshape(1, 4, 4), name="img"))
        self.window.display_experiment_item(item_id)
        image = self.window.stack_display_windows[item_id]
        gradient = image.viewer.hist.gradient
        for _ in range(2):
            gradient.raiseColorDialog(list(gradient.ticks)[0])
            self.assertEqual([one.parentWidget() for one in _shown(QColorDialog)], [None])
        image.close()
        self.assertTrue(self._wait_until(lambda: not _shown(QColorDialog)))

    def test_the_background_color_of_an_export(self) -> None:
        """Its dialog stayed when Export..., the graph or the format had gone,
        and nothing came of the color chosen in it."""
        graph = self.graph()
        dialog = self.export_window(graph)
        formats = dialog.ui.formatList
        rows = {formats.item(row).text().split()[0]: row for row in range(formats.count())}

        def choose() -> QColorDialog:
            formats.setCurrentRow(rows["CSV"])
            formats.setCurrentRow(rows["Image"])
            self.assertTrue(self._wait_until(lambda: any(one.isVisible() for one in dialog.findChildren(ColorButton))))
            next(one for one in dialog.findChildren(ColorButton) if one.isVisible()).click()
            (color,) = _shown(QColorDialog)
            return color

        color = choose()
        color.setCurrentColor(QColor("red"))
        color.accept()
        self.assertEqual(dialog.currentExporter.parameters()["background"].name(), "#ff0000")
        for close in (lambda: formats.setCurrentRow(rows["CSV"]), dialog.ui.closeBtn.click, graph.close):
            if not dialog.isVisible():
                self.export_window(graph)
            choose()
            close()
            self.assertTrue(self._wait_until(lambda: not _shown(QColorDialog)))

    def test_a_copy_has_no_yellow_frame(self) -> None:
        graph = self.graph()

        def yellow() -> int:
            image = render_view(graph.plot_widget).convertToFormat(QImage.Format.Format_RGBA8888)
            values = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint8)
            red, green, blue = values.reshape(image.height(), image.width(), 4)[..., :3].transpose(2, 0, 1).astype(int)
            return int(((red > 200) & (green > 200) & (blue < 90)).sum())

        dialog = self.export_window(graph)
        self.assertEqual(yellow(), 0)
        self.assertTrue(dialog.selectBox.isVisible())  # on the screen it stays
