"""Review U: the Export window of graphs, and the numbers in its files."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtWidgets import QMessageBox
from pyqtgraph.exporters import CSVExporter, Exporter, HDF5Exporter, ImageExporter
from pyqtgraph.GraphicsScene.exportDialog import ExportDialog

from pyathina import graph_dialogs
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_graph_dialogs import _FileDialog, _shown

ONE_X = "(x,y,y,y) for all plots"


class ExportWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        failed = []
        before, sys.excepthook = sys.excepthook, lambda kind, value, _trace: failed.append(f"{kind.__name__}: {value}")
        self.addCleanup(lambda: self.assertEqual(failed, []))
        self.addCleanup(setattr, sys, "excepthook", before)
        self.window.show()
        self.item_id = self.window.add_stack_to_experiment(ImageStack(np.random.rand(4, 16, 16), name="im"))
        self.window.display_experiment_item(self.item_id)
        self.save_a_profile(1.0)

    def save_a_profile(self, start: float) -> None:
        viewer = self.window.stack_display_windows[self.item_id].viewer
        viewer.set_selection_geometry({"type": "rectangle", "bounds": [start, start, start + 3.0, start + 3.0]})
        self.window.plot_z_profile()
        self.window.save_z_profile()

    def export_window(self, plot_widget) -> ExportDialog:
        scene = plot_widget.scene()
        scene.contextMenuItem = plot_widget.getPlotItem().vb
        scene.contextMenu[0].trigger()
        self.assertTrue(self._wait_until(scene.exportDialog.isVisible))
        return scene.exportDialog

    def test_a_graph_made_anew_in_its_window(self) -> None:
        """The overview of saved profiles makes its graphs again with each one
        saved: Close failed as reported, "wrapped C/C++ object of type
        QGraphicsRectItem has been deleted"."""
        self.window.show_saved_profiles_overview(self.item_id)
        overview = self.window.saved_profile_overview_windows[self.item_id]
        dialog = self.export_window(next(iter(overview.curve_plots.values())))
        self.save_a_profile(6.0)
        self.assertEqual(len(overview.analyses), 2)
        self.assertTrue(self._wait_until(lambda: sip.isdeleted(dialog)))
        self.assertTrue(overview.isVisible())

    def test_a_window_that_is_only_hidden(self) -> None:
        graph = self.window.z_profile_window
        dialog = self.export_window(graph.plot_widget)
        graph.close()
        self.assertTrue(self._wait_until(lambda: not dialog.isVisible()))
        graph.show()
        self.assertFalse(dialog.isVisible())
        self.assertIs(self.export_window(graph.plot_widget), dialog)

    def test_a_file_is_not_replaced_unasked(self) -> None:
        """"line" replaced line.csv: the ending is added after Qt has asked."""
        with patch.object(sys.modules[Exporter.__module__], "FileDialog", _FileDialog), tempfile.TemporaryDirectory() as folder:
            written = Path(folder) / "line.csv"
            written.write_text("mine", encoding="utf-8")
            self.export_window(self.window.z_profile_window.plot_widget).ui.exportBtn.click()
            chosen = _shown(_FileDialog)[0]
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as asked:
                chosen.fileSelected.emit(str(Path(folder) / "line"))
            self.assertEqual((asked.call_count, written.read_text(encoding="utf-8")), (1, "mine"))
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                chosen.fileSelected.emit(str(Path(folder) / "line"))
            self.assertNotEqual(written.read_text(encoding="utf-8"), "mine")
            with patch.object(QMessageBox, "question") as asked:  # Qt has asked
                chosen.fileSelected.emit(str(written))
            asked.assert_not_called()


    def test_log_axes_are_not_kept_and_neither_is_their_range(self) -> None:
        """The range of log10 (0 to 3) was kept, and shown on linear axes when
        the experiment was opened again."""
        graph = self.window.z_profile_window
        graph.curve.setData(np.arange(1.0, 5.0), np.array([1.0, 10.0, 100.0, 1000.0]))
        graph.plot_widget.setLogMode(x=False, y=True)
        graph.plot_widget.setYRange(0.0, 3.0, padding=0)
        states = self.window._live_profile_layout_state()
        kept = next(state["view_range"] for state in states.values() if isinstance(state, dict) and "view_range" in state)
        np.testing.assert_allclose(kept[1], [1.0, 1000.0])

    def test_plot_options_of_the_sum_rules(self) -> None:
        """Each box ended in an error: "PlotCurveItem has no attribute setFftMode"."""
        self.window.open_sum_rules()
        window = self.window.sum_rules_window
        for plot in (window.plot_xas.getPlotItem(), window.plot_xmcd.getPlotItem()):
            ctrl = plot.ctrl
            for box in (ctrl.fftCheck, ctrl.downsampleCheck, ctrl.clipToViewCheck, ctrl.alphaGroup, ctrl.averageGroup):
                box.setChecked(True)
                box.setChecked(False)
        window.close()


class ExportedNumbersTests(unittest.TestCase):
    ENERGY = np.linspace(700.0, 720.0, 5)

    @classmethod
    def setUpClass(cls) -> None:
        pg.mkQApp()
        graph_dialogs.install()

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def plot(self, *curves) -> pg.PlotItem:
        widget = pg.PlotWidget()
        self.addCleanup(dispose, widget)
        for x, y, name in curves:
            widget.plot(x, y, name=name)
        return widget.getPlotItem()

    def csv(self, exporter) -> list[list[str]]:
        exporter.export(str(self.folder / "a.csv"))
        with open(self.folder / "a.csv", encoding="utf-8", newline="") as file:
            return list(csv.reader(file))

    def hdf5(self, plot, column_mode: str = "(x,y) per plot"):
        exporter = HDF5Exporter(plot)
        exporter.params["columnMode"] = column_mode
        exporter.export(str(self.folder / "a.h5"))
        with h5py.File(self.folder / "a.h5") as file:
            data = file["Export"]
            return data[()] if isinstance(data, h5py.Dataset) else {name: one[()] for name, one in data.items()}

    def test_small_numbers(self) -> None:
        """A drain current in A was 0.0000000000."""
        current = np.array([1.2345678e-12, -2.5e-12, 0.0, np.nan, 123456.789012])
        rows = self.csv(CSVExporter(self.plot((self.ENERGY, current, 'Fe "L3", 5 µm'))))
        self.assertEqual(rows[0], ['Fe "L3", 5 µm_x', 'Fe "L3", 5 µm_y'])
        np.testing.assert_allclose([float(row[1]) for row in rows[1:]], current, rtol=1e-9)
        self.assertEqual([row[1] for row in rows[3:]], ["0", "nan", "123456.789012"])

    def test_one_x_for_all(self) -> None:
        """The second file had no x; and a curve with other x stood beside the first's."""
        x = self.ENERGY
        exporter = CSVExporter(self.plot((x, 2 * x, "a"), (x, 3 * x, "b"), (x + 5, 4 * x, "c")))
        exporter.params["columnMode"] = ONE_X
        for _ in range(2):
            rows = self.csv(exporter)
            self.assertEqual(rows[0], ["a_x", "a_y", "b_y", "c_x", "c_y"])
            np.testing.assert_allclose([float(value) for value in rows[1]], [700, 1400, 2100, 705, 2800])
        self.assertEqual(sorted(self.hdf5(exporter.item, ONE_X)), ["a", "b", "c"])
        np.testing.assert_allclose(self.hdf5(exporter.item, ONE_X)["c"], [x + 5, 4 * x])

    def test_hdf5_holds_the_numbers_not_what_is_drawn(self) -> None:
        x = np.arange(1.0, 20001.0)
        plot = self.plot((x, x**2, "a"))
        plot.plot([], [])  # an empty one, as many graphs have
        for box in (plot.ctrl.logXCheck, plot.ctrl.logYCheck):
            box.setChecked(True)
        plot.setDownsampling(auto=True, mode="peak")
        plot.setClipToView(True)
        plot.setXRange(1, 2, padding=0)
        for _ in range(2):  # also into the same file again
            np.testing.assert_array_equal(self.hdf5(plot), [x, x**2])

    def test_bars_and_dots_in_plot_options_and_files(self) -> None:
        """The histogram of the particle sizes: each box was an error."""
        plot = self.plot((self.ENERGY, 2 * self.ENERGY, "a"))
        plot.addItem(pg.BarGraphItem(x=np.arange(3.0), height=np.array([4.0, 0.0, 2.0]), width=0.8))
        plot.addItem(pg.ScatterPlotItem([1.0], [2.0]))
        plot.plot([], [])
        rows = self.csv(CSVExporter(plot))
        self.assertEqual(rows[0], ["a_x", "a_y", "x0001", "y0001", "x0002", "y0002"])
        self.assertEqual([float(row[3]) for row in rows[1:4]], [4.0, 0.0, 2.0])
        ctrl = plot.ctrl
        for box in (ctrl.fftCheck, ctrl.downsampleCheck, ctrl.clipToViewCheck, ctrl.alphaGroup, ctrl.averageGroup):
            box.setChecked(True)
            box.setChecked(False)
        plot.updateSpectrumMode(True)  # (in a slot an error is only reported)
        plot.updateDownsampling()
        plot.updateAlpha()
        ctrl.averageGroup.setChecked(True)
        plot.recomputeAverages()
        ctrl.averageGroup.setChecked(False)

    def test_a_picture_that_was_not_written(self) -> None:
        plot = self.plot((self.ENERGY, self.ENERGY, "a"))
        with self.assertRaises(OSError):
            ImageExporter(plot).export(str(self.folder / "no" / "a.png"))
