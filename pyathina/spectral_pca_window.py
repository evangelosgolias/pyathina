"""Non-modal spectral PCA explorer, independent of profiler orchestration."""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from pyathina import file_formats
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ev_in
from pyathina.spectral_pca import cluster_pca, fit_spectral_pca, pca_outputs, estimate_pca_memory
from pyathina.stxm_fit import read_reference_file
from pyathina.text_spectra import read_lines
from pyathina.preferences import Preferences
from pyathina.viewer import FiniteLevelsImageItem, image_axis_items, put_x_axis_on_top
from pyathina.icons import set_icon
from pyathina.plain_text import plain_label
from pyathina.toolbar import ToolButton
from pyathina.ui_features import ElidedLabel


LOGGER = logging.getLogger(__name__)


def _i0_table_with_commas(path, energies: np.ndarray) -> np.ndarray:
    """The numbers of an I₀ file with commas: columns, or one number per line
    with a decimal comma. ``900,25`` can be both. It is one number where the
    file has a line per layer and the numbers before the commas go up and
    down, or are all the same (0,95 and 0,96; 900,25 and 900,31): energies
    run one way, or as ``energies``, those of the layers."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    if table.shape == (len(energies), 2) and not np.allclose(table[:, 0], energies, rtol=0.0, atol=1.0):
        steps = np.diff(table[:, 0])
        if (np.any(steps > 0) and np.any(steps < 0)) or (steps.size and not np.any(steps)):
            lines = (line.split("#")[0].strip() for line in read_lines(Path(path)))
            lines = [line for line in lines if line]
            if all(re.fullmatch(r"[+-]?\d+,\d+([eE][+-]?\d+)?", line) for line in lines):
                return np.array([[float(line.replace(",", "."))] for line in lines])
    return table


class AnalysisWorker(QObject):
    """A single cancellable task; native SVD/k-means finish before cancellation."""

    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    stopped = pyqtSignal()
    done = pyqtSignal()

    def __init__(self, function):
        super().__init__()
        self.function = function
        self.cancelled = Event()

    def run(self):
        try:
            result = self.function(self.cancelled.is_set)
            if self.cancelled.is_set():
                raise InterruptedError()
            self.completed.emit(result)
        except InterruptedError:
            self.stopped.emit()
        except Exception as exc:
            LOGGER.exception("Spectral PCA analysis failed")
            self.failed.emit(str(exc) or type(exc).__name__)
        finally:
            self.done.emit()


class SpectralPCAWindow(QMainWindow):
    """Analyze an owned source snapshot; save only explicitly requested outputs."""

    closed = pyqtSignal(object)
    save_requested = pyqtSignal(str, object)

    def __init__(self, source_id, source, *, source_metadata=None, selection_mask=None,
                 selection_geometry=None, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.source_id = str(source_id)
        self.source = source.copy(deep=True)
        self.source_metadata = deepcopy(source_metadata or {"item_id": self.source_id, "name": source.name})
        self.mask = None if selection_mask is None else np.array(selection_mask, dtype=bool, copy=True)
        self.geometry = deepcopy(selection_geometry)
        self.i0 = None
        self.result = None
        self.clusters = None
        self._thread = self._worker = None
        self._closing = False
        self._stale = True
        self.setWindowTitle(f"Spectral PCA / clusters — {source.name}")
        self.resize(1100, 790)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        note = QLabel("Analyze an aligned stack. Inspect eigenimages and eigenspectra before choosing significant components. Source data are captured when this window opens.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.settings_widget = QWidget()
        settings = QHBoxLayout(self.settings_widget)
        left, right = QFormLayout(), QFormLayout()
        settings.addLayout(left)
        settings.addLayout(right)
        self.preprocessing = QComboBox()
        for label, value in (("As supplied / already normalized", "raw"),
                             ("Normalize each pixel by its spectral mean", "mean"),
                             ("Optical density: −ln(I / I₀)", "od")):
            self.preprocessing.addItem(label, value)
        left.addRow("Signal", self.preprocessing)
        self.center = QCheckBox("Subtract fitted mean spectrum")
        self.center.setToolTip("Off follows the MANTiS uncentered decomposition; on performs centered PCA.")
        left.addRow("Centered PCA", self.center)
        self.fit_region = QComboBox()
        self.fit_region.addItem("Full image", False)
        if self.mask is not None and self.mask.any():
            self.fit_region.addItem("Captured source ROI", True)
        left.addRow("Fit using", self.fit_region)
        self.i0_source = QComboBox()
        self.i0_source.addItem("Captured source ROI", "roi")
        self.i0_source.addItem("Loaded I₀ spectrum", "file")
        self.load_i0 = QPushButton("Load I₀ spectrum…")
        set_icon(self.load_i0, "folder", size=15)
        self.load_i0.clicked.connect(self._load_i0)
        i0_row = QHBoxLayout()
        i0_row.addWidget(self.i0_source)
        i0_row.addWidget(self.load_i0)
        right.addRow("OD reference", i0_row)
        self.first_layer, self.last_layer = QSpinBox(), QSpinBox()
        for spin in (self.first_layer, self.last_layer):
            spin.setRange(0, source.n_images - 1)
        self.last_layer.setValue(source.n_images - 1)
        row = QHBoxLayout()
        row.addWidget(self.first_layer)
        row.addWidget(QLabel("through"))
        row.addWidget(self.last_layer)
        right.addRow("Layer indices (inclusive)", row)
        # On one line, the tooltip has it whole: wrapped in a narrow window it
        # was cut off at the top and bottom.
        self.i0_label = ElidedLabel("I₀ can come from the captured ROI or a two-column coordinate/intensity text file.")
        self.i0_label.setToolTip(self.i0_label.text())
        right.addRow(self.i0_label)
        layout.addWidget(self.settings_widget)
        actions = QHBoxLayout()
        self.calculate = ToolButton("Calculate PCA", "run")
        self.cancel = ToolButton("Cancel", "cancel", tooltip="Cancel calculation")
        actions.addWidget(self.calculate)
        actions.addWidget(self.cancel)
        actions.addStretch()
        self.calculate.clicked.connect(self.calculate_pca)
        self.cancel.clicked.connect(self.cancel_analysis)
        layout.addLayout(actions)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        pca_tab = QWidget()
        pca_layout = QVBoxLayout(pca_tab)
        row = QHBoxLayout()
        self.component = QSpinBox()
        self.component.setRange(1, 1)
        self.retained = QSpinBox()
        self.retained.setRange(1, 1)
        row.addWidget(QLabel("Inspect component"))
        row.addWidget(self.component)
        row.addWidget(QLabel("Significant components"))
        row.addWidget(self.retained)
        self.variance_label = QLabel("Calculate PCA to inspect components.")
        row.addWidget(self.variance_label, 1)
        pca_layout.addLayout(row)
        grid = QGridLayout()
        self.eigenimage, self.image_item = self._image_plot("Eigenimage (pixel coordinates)")
        self.eigenspectrum = pg.PlotWidget(title="Eigenspectrum", axisItems=look_axes())
        add_corner_copy_button(self.eigenspectrum)
        self.scree = pg.PlotWidget(title="Eigenvalues / scree (log scale)", axisItems=look_axes())
        add_corner_copy_button(self.scree)
        self.scree.setLogMode(y=True)
        self.cumulative = pg.PlotWidget(title="Cumulative captured fraction", axisItems=look_axes())
        add_corner_copy_button(self.cumulative)
        self.cumulative.setYRange(0, 1)
        for widget, r, c in ((self.eigenimage, 0, 0), (self.eigenspectrum, 0, 1),
                              (self.scree, 1, 0), (self.cumulative, 1, 1)):
            grid.addWidget(widget, r, c)
        pca_layout.addLayout(grid, 1)
        save_row = QHBoxLayout()
        self.save_pca = ToolButton("Save PCA results", "save", primary=True)
        self.save_reconstruction = ToolButton(
            "Save reconstruction", "save",
            tooltip="Save the reconstruction and residual",
        )
        save_row.addStretch()
        save_row.addWidget(self.save_pca)
        save_row.addWidget(self.save_reconstruction)
        pca_layout.addLayout(save_row)
        self.tabs.addTab(pca_tab, "PCA")
        cluster_tab = QWidget()
        cluster_layout = QVBoxLayout(cluster_tab)
        row = QHBoxLayout()
        self.cluster_count = QSpinBox()
        self.cluster_count.setRange(2, 100)
        self.cluster_count.setValue(5)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.exclude_first = QCheckBox("Exclude PC1 (reduce thickness effects)")
        self.run_clusters = ToolButton("Calculate clusters", "run")
        row.addWidget(QLabel("Clusters"))
        row.addWidget(self.cluster_count)
        row.addWidget(QLabel("Seed"))
        row.addWidget(self.seed)
        row.addWidget(self.exclude_first)
        row.addWidget(self.run_clusters)
        cluster_layout.addLayout(row)
        grid = QGridLayout()
        self.cluster_image, self.cluster_item = self._image_plot("Cluster labels; 0 = invalid")
        self.cluster_mask, self.mask_item = self._image_plot("Selected cluster")
        self.cluster_spectrum = pg.PlotWidget(title="Cluster mean ± standard deviation", axisItems=look_axes())
        add_corner_copy_button(self.cluster_spectrum)
        self.distance_image, self.distance_item = self._image_plot("Distance to assigned center")
        for widget, r, c in ((self.cluster_image, 0, 0), (self.cluster_mask, 0, 1),
                              (self.cluster_spectrum, 1, 0), (self.distance_image, 1, 1)):
            grid.addWidget(widget, r, c)
        cluster_layout.addLayout(grid, 1)
        row = QHBoxLayout()
        self.cluster_index = QSpinBox()
        self.cluster_index.setRange(1, 1)
        self.cluster_info = QLabel()
        self.save_clusters = ToolButton("Save clusters", "save", primary=True)
        row.addWidget(QLabel("Inspect cluster"))
        row.addWidget(self.cluster_index)
        row.addWidget(self.cluster_info, 1)
        row.addWidget(self.save_clusters)
        cluster_layout.addLayout(row)
        self.tabs.addTab(cluster_tab, "Cluster analysis")
        self.status = plain_label("Ready. PCA uses the supplied signal without mean subtraction by default.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.memory_note = QLabel()
        self.memory_note.setWordWrap(True)
        layout.addWidget(self.memory_note)
        self.component.valueChanged.connect(self._show_component)
        self.retained.valueChanged.connect(self._retained_changed)
        self.cluster_index.valueChanged.connect(self._show_cluster)
        self.run_clusters.clicked.connect(self.calculate_clusters)
        self.save_pca.clicked.connect(lambda: self.save_results())
        self.save_reconstruction.clicked.connect(lambda: self.save_results(reconstruction=True))
        self.save_clusters.clicked.connect(lambda: self.save_results(with_clusters=True))
        for signal in (self.preprocessing.currentIndexChanged, self.center.toggled,
                       self.fit_region.currentIndexChanged, self.i0_source.currentIndexChanged,
                       self.first_layer.valueChanged, self.last_layer.valueChanged):
            signal.connect(self._invalidate_pca)
        for signal in (self.cluster_count.valueChanged, self.seed.valueChanged, self.exclude_first.toggled):
            signal.connect(self._invalidate_clusters)
        self.image_item.setLookupTable(pg.ColorMap([0, .5, 1], ["#d73027", "#ffffff", "#4575b4"]).getLookupTable())
        self.looks = [
            GraphLook(self, graph.getPlotItem()) for graph in (self.eigenspectrum, self.scree, self.cluster_spectrum)
        ]
        self.looks.append(GraphLook(
            self, self.cumulative.getPlotItem(),
            autoscale=lambda: (self.cumulative.autoRange(), self.cumulative.setYRange(0, 1)),
        ))
        self._update_controls()

    @staticmethod
    def _image_plot(title):
        plot = pg.PlotWidget(
            title=title, axisItems=image_axis_items("left", "top")
        )
        plot.setAspectLocked(True)
        plot.invertY(True)  # row 0 at the top, as in image windows
        put_x_axis_on_top(plot)
        plot.setLabel("top", "X pixel")
        plot.setLabel("left", "Y pixel")
        image = FiniteLevelsImageItem(axisOrder="row-major")
        plot.addItem(image)
        return plot, image

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def _update_controls(self):
        running = self._thread is not None
        ready = self.result is not None and not self._stale and not running
        self.settings_widget.setEnabled(not running)
        self.calculate.setEnabled(not running)
        self.cancel.setEnabled(running)
        for widget in (self.component, self.retained, self.save_pca, self.save_reconstruction, self.run_clusters):
            widget.setEnabled(ready)
        for widget in (self.cluster_count, self.seed, self.exclude_first):
            widget.setEnabled(not running)
        self.save_clusters.setEnabled(ready and self.clusters is not None)
        self.cluster_index.setEnabled(ready and self.clusters is not None)
        od = self.preprocessing.currentData() == "od"
        self.i0_source.setEnabled(od)
        self.load_i0.setEnabled(od)
        layers = max(1, self.last_layer.value() - self.first_layer.value() + 1)
        self.memory_note.setText(
            f"Estimated additional PCA memory: {estimate_pca_memory(self.source, layers) / 1024**3:.2f} GiB. "
            f"Budget: up to {Preferences.load().memory_percent}% of total RAM, limited by available memory."
        )

    def _invalidate_pca(self, *_):
        self._stale = True
        self._invalidate_clusters()
        if self.result is not None:
            self.status.setText("Settings changed. Calculate PCA again before saving or clustering.")
        self._update_controls()

    def _invalidate_clusters(self, *_):
        self.clusters = None
        for item in (self.cluster_item, self.mask_item, self.distance_item):
            item.clear()
        self.cluster_spectrum.clear()
        self.cluster_info.clear()
        self._update_controls()

    def _load_i0(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load I₀ spectrum", "", file_formats.spectrum_dialog_filter()
        )
        if not path:
            return
        try:
            try:
                table = np.loadtxt(path, ndmin=2)
            except ValueError:
                try:
                    table = _i0_table_with_commas(path, self.source.z_coords)
                except ValueError:
                    # Column names without "#" (athina's own Profile as TXT),
                    # semicolons, decimal commas: read as the reference fit
                    # reads spectra.
                    table = np.column_stack(read_reference_file(path, missing=True))
            if table.ndim == 2 and table.shape[1] == 1:
                if table.shape[0] != self.source.n_images:
                    raise ValueError("A one-column I₀ file needs one value per source layer.")
                reference = table[:, 0]
            elif table.ndim == 2 and table.shape[1] == 2:
                if len(table) < 2:
                    raise ValueError("Provide at least two I₀ coordinate/intensity rows.")
                order = np.argsort(table[:, 0])
                x, y = table[order, 0], table[order, 1]
                if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
                    raise ValueError("I₀ coordinates must be finite and unique.")
                if not np.all(np.isfinite(y)):
                    raise ValueError("I₀ values must be finite and positive.")
                # The same energies read back with fewer digits are not beyond
                # the ends (735.30 for 735.29999 eV): as near as the optical
                # density tools take them (stxm.match_i0_spectrum).
                z = self.source.z_coords
                slack = 0.01 * float(np.median(np.abs(np.diff(z)))) if z.size > 1 else 0.0
                if ev_in(self.source.axis_units("z")) is not None:
                    slack = max(slack, 1e-4 * float(np.max(np.abs(z))))
                if z.min() < x[0] - slack or z.max() > x[-1] + slack:
                    raise ValueError("I₀ coordinates must cover the source spectral range; extrapolation is disabled.")
                reference = np.interp(self.source.z_coords, x, y)
            else:
                raise ValueError("Use one intensity column or two coordinate/intensity columns.")
            if not np.all(np.isfinite(reference) & (reference > 0)):
                raise ValueError("I₀ values must be finite and positive.")
        except (OSError, ValueError) as exc:
            self.status.setText(f"Cannot load I₀: {exc}")
            return
        self.i0 = reference.copy()
        self.i0_source.setCurrentIndex(1)
        self.i0_label.setText(f"Loaded I₀: {Path(path).name}")
        self.i0_label.setToolTip(str(path))
        self._invalidate_pca()

    def pca_parameters(self):
        start, stop = self.first_layer.value(), self.last_layer.value()
        if stop <= start:
            raise ValueError("Choose a layer range containing at least two images.")
        parameters = {"preprocessing": self.preprocessing.currentData(), "center": self.center.isChecked(),
                      "layers": np.arange(start, stop + 1),
                      "fit_mask": self.mask if self.fit_region.currentData() else None}
        if parameters["preprocessing"] == "od":
            if self.i0_source.currentData() == "roi":
                if self.mask is None or not self.mask.any():
                    raise ValueError("Draw a source ROI and reopen this tool, or load an I₀ spectrum.")
                parameters["i0_mask"] = self.mask
            else:
                if self.i0 is None:
                    raise ValueError("Load an I₀ spectrum first.")
                parameters["i0"] = self.i0.copy()
        return parameters

    def _start_task(self, function, callback, message):
        if self._thread is not None:
            return
        self._worker = AnalysisWorker(function)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.completed.connect(callback)
        self._worker.failed.connect(self._failed)
        self._worker.stopped.connect(self._cancelled)
        self._worker.done.connect(self._thread.quit)
        self._worker.done.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._cleanup)
        self.status.setText(message)
        self._update_controls()
        self._thread.start()

    def _failed(self, message):
        self.status.setText(f"Analysis failed: {message}")

    def _cancelled(self):
        self.status.setText("Calculation cancelled.")

    def _cleanup(self):
        self._thread.deleteLater()
        self._thread = self._worker = None
        self._update_controls()
        if self._closing:
            self.close()

    def cancel_analysis(self):
        if self._worker is not None:
            self._worker.cancelled.set()
            self.status.setText("Cancelling after the current numerical step finishes…")

    def calculate_pca(self):
        try:
            parameters = self.pca_parameters()
            import psutil
            memory = psutil.virtual_memory()
            budget = min(memory.available, memory.total * Preferences.load().memory_percent / 100)
            estimate = estimate_pca_memory(self.source, len(parameters["layers"]))
            if estimate > budget:
                raise ValueError(
                    f"PCA needs approximately {estimate / 1024**3:.2f} GiB additional memory; "
                    "reduce the layer range or bin/crop the source, or adjust the memory budget in Preferences."
                )
        except ValueError as exc:
            self._failed(str(exc))
            return
        self._stale = True
        self._invalidate_clusters()

        def analyze(cancelled):
            result = fit_spectral_pca(self.source, cancelled=cancelled, copy_source=False, **parameters)
            result.structured  # worked out here, not in the GUI thread
            return result

        self._start_task(analyze, self._pca_finished, "Calculating spectral PCA…")

    def _pca_finished(self, result):
        self.result = result
        self.result.settings["captured_selection_geometry"] = deepcopy(self.geometry)
        self._stale = False
        self._invalidate_clusters()
        for spin in (self.component, self.retained):
            spin.setMaximum(len(result.components))
        self.component.setValue(1)
        self.retained.setValue(result.suggested_components)
        self.scree.clear()
        self.cumulative.clear()
        indices = np.arange(1, len(result.components) + 1)
        self.scree.plot(indices, np.maximum(result.eigenvalues, np.finfo(float).tiny), symbol="o", pen="#4575b4")
        self.cumulative.plot(indices, np.cumsum(result.fractions), symbol="o", pen="#4575b4")
        self.scree.setLabel("bottom", "Component")
        self.cumulative.setLabel("bottom", "Component")
        self._show_component()
        self._retained_changed()

    def _suggested_by(self) -> str:
        """Where the suggested number comes from, and that of the scree."""
        count, scree = self.result.suggested_components, self.result.suggested_by_scree
        if not self.result.structured or count > max(self.result.structured):
            return "before the elbow of the scree"
        return "up to the last eigenimage with structure" + (
            f"; before the elbow of the scree: {scree}" if scree != count else "")

    def _left_out_note(self, count: int) -> str:
        """A word on the components with structure that ``count`` leaves out."""
        left = self.result.structured_beyond(count)
        if not left:
            return ""
        names = ", ".join(f"PC{component}" for component in left[:4]) + ("…" if len(left) > 4 else "")
        return (f" {names} {'shows' if len(left) == 1 else 'show'} structure in the eigenimage and "
                f"{'is' if len(left) == 1 else 'are'} left out with {count}: a reconstruction loses it, "
                "however high the captured fraction.")

    def _show_component(self, *_):
        if self.result is None:
            return
        i = self.component.value() - 1
        values = self.result.eigenimages[i]
        finite = np.abs(values[np.isfinite(values)])
        bound = max(float(finite.max()) if finite.size else 0, 1e-15)
        self.image_item.setImage(values, levels=(-bound, bound), autoLevels=False)
        self.eigenspectrum.clear()
        self.eigenspectrum.plot(self.source.z_coords[self.result.layers], self.result.components[i], pen="#4575b4")
        self.eigenspectrum.setLabel("bottom", self.source.axis_label("z"))
        self.eigenimage.setTitle(f"PC{i+1}: {100*self.result.fractions[i]:.3g}% captured signal")

    def _retained_changed(self, *_):
        self._invalidate_clusters()
        if self.result is not None:
            fraction = self.result.fractions[:self.retained.value()].sum()
            self.variance_label.setText(f"Captured: {100*fraction:.3g}%")
            if not self._stale:
                result = self.result
                self.status.setText(
                    f"PCA complete: {result.valid.sum()} valid pixels, {result.training.sum()} fitting pixels; "
                    f"{len(result.valid) - result.valid.sum()} excluded. Suggested components: "
                    f"{result.suggested_components} ({self._suggested_by()}); inspect before accepting."
                    + self._left_out_note(self.retained.value())
                )

    def calculate_clusters(self):
        if self.result is None or self._stale:
            return
        result, count = self.result, self.retained.value()
        kwargs = dict(clusters=self.cluster_count.value(), exclude_first=self.exclude_first.isChecked(), seed=self.seed.value())
        self._invalidate_clusters()
        self._start_task(lambda cancelled: cluster_pca(result, count, cancelled=cancelled, **kwargs),
                         self._clusters_finished, "Clustering retained PCA scores…")

    def _clusters_finished(self, clusters):
        self.clusters = clusters
        self.cluster_index.setMaximum(len(clusters.counts))
        self.cluster_index.setValue(1)
        colors = np.array([[0, 0, 0, 255]] + [pg.intColor(i, hues=len(clusters.counts)).getRgb() for i in range(len(clusters.counts))], dtype=np.uint8)
        self.cluster_item.setLookupTable(colors)
        self.cluster_item.setImage(clusters.labels, levels=(0, len(clusters.counts)), autoLevels=False)
        self.distance_item.setImage(clusters.distances, autoLevels=True)
        self._show_cluster()
        self.status.setText("Clustering complete. Inspect mean spectra and distance map; large distances indicate poor membership.")

    def _show_cluster(self, *_):
        if self.clusters is None:
            return
        index = self.cluster_index.value() - 1
        self.mask_item.setImage((self.clusters.labels == index + 1).astype(float), levels=(0, 1), autoLevels=False)
        self.cluster_spectrum.clear()
        x = self.source.z_coords[self.result.layers]
        mean, std = self.clusters.spectra[index], self.clusters.standard_deviations[index]
        self.cluster_spectrum.plot(x, mean, pen="#4575b4")
        self.cluster_spectrum.plot(x, mean - std, pen=pg.mkPen("#999999", style=Qt.PenStyle.DashLine))
        self.cluster_spectrum.plot(x, mean + std, pen=pg.mkPen("#999999", style=Qt.PenStyle.DashLine))
        self.cluster_spectrum.setLabel("bottom", self.source.axis_label("z"))
        self.cluster_info.setText(f"{self.clusters.counts[index]} pixels; signal: {self.result.settings['preprocessing']}")

    def save_results(self, *, reconstruction=False, with_clusters=False):
        if self.result is None or self._stale or self._thread is not None:
            return
        if with_clusters and self.clusters is None:
            return
        result, count = self.result, self.retained.value()
        clusters = self.clusters if with_clusters else None
        self._start_task(lambda cancelled: pca_outputs(
            result, count, source_metadata=self.source_metadata, clusters=clusters,
            reconstruction=reconstruction, cancelled=cancelled), self._outputs_ready,
            "Preparing calibrated results…")

    def _outputs_ready(self, outputs):
        if self._closing:
            return
        self.save_requested.emit(self.source_id, outputs)
        note = self._left_out_note(self.retained.value()) if "PCA reconstruction" in outputs else ""
        self.status.setText("Results prepared for the Data Browser." + note)

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window works on it by its id)."""
        self.setWindowTitle(f"Spectral PCA / clusters — {name}")

    def closeEvent(self, event):
        if self._thread is not None:
            self._closing = True
            self.cancel_analysis()
            event.ignore()
            return
        self.closed.emit(self)
        super().closeEvent(event)
