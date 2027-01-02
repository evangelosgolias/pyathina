"""The window "Fit of one pixel": what the fit of the moment maps made of the
pixel under cursor A (:mod:`pyathina.moment_fit`). Above, its two spectra as
corrected for the light and normalised; below, their difference with the
fitted curve; over them the moments with their errors and the two strengths.
The main window opens it and moves it along with the cursor
(:mod:`pyathina.app_moment_fit`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QMainWindow, QVBoxLayout, QWidget

from pyathina import moment_fit as mf
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.curve_drawing import ProfileCurve
from pyathina.figure_clipboard import make_copy_figure_button
from pyathina.fit_errors import NONE, FitErrors
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.plot_defaults import show_grid
from pyathina.sum_rules_window import SPLIT_COLOR, _with_error
from pyathina.theme import apply_plot_theme
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import ElidedLabel
from pyathina.xmld import XMLD_DATA_SYMBOL_COLOR, XMLD_FIT_CURVE_COLOR

GAP = "     "


@dataclass
class FittedStacks:
    """The two stacks of a run of fitted maps as they were, and what
    :func:`moment_fit.from_record` gives for it."""

    x: np.ndarray
    data1: np.ndarray
    data2: np.ndarray
    x2: np.ndarray | None
    arguments: dict

    @property
    def shape(self) -> tuple[int, int]:
        """Rows and columns of the maps."""
        return tuple(int(size) // self.arguments["binning"] for size in self.data1.shape[1:])

    def fit(self, row: int, column: int) -> mf.PixelFit:
        if not all(0 <= at < size for at, size in zip((row, column), self.shape)):
            raise ValueError("Outside the maps: the binning left this edge of the image out.")
        return mf.fit_pixel(self.x, self.data1, self.data2, row=row, column=column, x2=self.x2, **self.arguments)


class MomentPixelWindow(QMainWindow):
    """The fit of one pixel of moment maps, for the pixel under cursor A on a
    map, on w1 or on w2. Save asks to keep the difference and the curve
    (``save_requested``)."""

    closed = pyqtSignal(object)
    save_requested = pyqtSignal(object)

    def __init__(self, stacks: FittedStacks, *, names: tuple[str, str], x_label: str, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(680, 680)
        self.stacks = stacks
        self.row: int | None = None
        self.column: int | None = None
        self.fit: mf.PixelFit | None = None  # None: nothing to fit there
        settings = stacks.arguments["reference"].settings
        self.edges = xe.EDGE_SETS[sr.EDGES[settings.edge]["edge_set"]]["names"]
        self.set_names(names)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.btn_save = ToolButton(
            "Save", "save", primary=True,
            tooltip="Save this pixel's difference and fitted curve to the Data Browser",
        )
        self.btn_save.clicked.connect(lambda: self.save_requested.emit(self))
        self.btn_copy_figure = make_copy_figure_button(lambda: self.graphs)
        self.toolbar = Toolbar()
        # Two lines that shorten themselves: they never widen the window.
        self.line, self.strength_line = ElidedLabel(), ElidedLabel()
        self.line.setStyleSheet("font-weight: 600;")

        self.graphs = pg.GraphicsLayoutWidget()
        self.plot_spectra = self.graphs.addPlot(row=0, col=0, axisItems=look_axes())
        self.plot_difference = self.graphs.addPlot(row=1, col=0, axisItems=look_axes())
        self.graphs.ci.layout.setRowStretchFactor(0, 4)
        self.graphs.ci.layout.setRowStretchFactor(1, 3)
        self.plot_difference.setXLink(self.plot_spectra)
        self.plot_spectra.addLegend(offset=(-10, 5))
        self.plot_difference.addLegend(offset=(-10, -10))
        for plot, label in (
            (self.plot_spectra, "Absorption (edge step = 1)"),
            (self.plot_difference, "Difference"),
        ):
            show_grid(plot)
            plot.setLabel("left", label)
            plot.getAxis("left").setWidth(70)  # one under the other, with room for -0.0025
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot_difference.setLabel("bottom", x_label)
        w1, w2 = XMLD_DATA_SYMBOL_COLOR, XMLD_FIT_CURVE_COLOR
        self.curve_w1 = self.plot_spectra.plot(pen=pg.mkPen(w1, width=1.6), name="w1")
        self.curve_w2 = self.plot_spectra.plot(pen=pg.mkPen(w2, width=1.6), name="w2")
        self.fit_curve = ProfileCurve(pen=pg.mkPen(XMLD_FIT_CURVE_COLOR, width=2.5))
        self.data_curve = ProfileCurve(
            pen=None, symbol="o", symbolSize=5, symbolBrush=XMLD_DATA_SYMBOL_COLOR,
            symbolPen=pg.mkPen(XMLD_DATA_SYMBOL_COLOR), name="w2 − w1" if settings.swap else "w1 − w2",
        )
        self.plot_difference.addItem(self.data_curve)
        # (After the points in the legend, and over them, as noise hides it.)
        self.plot_difference.addItem(self.fit_curve)
        self.plot_difference.legend.addItem(self.fit_curve, "fit")
        self.errors = FitErrors(self.data_curve, self.fit_curve, (XMLD_DATA_SYMBOL_COLOR, XMLD_FIT_CURVE_COLOR))
        self.toolbar.add_end(self.errors.btn_bars, self.errors.btn_band, self.btn_copy_figure, self.btn_save)
        self.split_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(SPLIT_COLOR, style=Qt.PenStyle.DashLine))
        self.plot_difference.addItem(self.split_line, ignoreBounds=True)
        apply_plot_theme(self.graphs)
        above = GraphLook(self, self.plot_spectra, legend=self.plot_spectra.legend)
        self.looks = [above, GraphLook(self, self.plot_difference, legend=self.plot_difference.legend, shares_x=above)]

        layout.addWidget(self.toolbar)
        layout.addWidget(self.line)
        layout.addWidget(self.strength_line)
        layout.addWidget(self.graphs, stretch=1)
        self.setCentralWidget(central)

    def set_names(self, names: tuple[str, str]) -> None:
        """The names of w1 and w2, in the title: they can be renamed."""
        self.names = (str(names[0]), str(names[1]))
        self.setWindowTitle(f"Fit of one pixel: {self.names[0]} / {self.names[1]}")

    def show_pixel(self, row: int, column: int) -> None:
        """Show the fit of a pixel of the maps (or why there is none)."""
        if (row, column) == (self.row, self.column):
            return
        self.row, self.column = int(row), int(column)
        try:
            self.fit, message = self.stacks.fit(self.row, self.column), ""
        except ValueError as exc:
            self.fit, message = None, str(exc)
        fit, none = self.fit, np.zeros(0)
        for curve, values in (
            (self.curve_w1, "w1"), (self.curve_w2, "w2"), (self.data_curve, "difference"), (self.fit_curve, "fit"),
        ):
            curve.setData(*((none, none) if fit is None else (fit.x, getattr(fit, values))))
        self.errors.take(*((NONE, NONE) if fit is None else (fit.scatter, fit.fit_errors)))
        self.split_line.setVisible(fit is not None)
        if fit is not None:
            self.split_line.setValue(fit.split)
        self.btn_save.setEnabled(fit is not None)
        place = f"p {self.column}, q {self.row}"
        self.line.setText(f"{place}{GAP}{message}" if fit is None else GAP.join([place, *self.moments_text(fit)]))
        self.strength_line.setText("" if fit is None else self.strengths_text(fit))
        for label in (self.line, self.strength_line):
            label.setToolTip(label.text())

    @staticmethod
    def moments_text(fit: mf.PixelFit) -> list[str]:
        return [
            f"{name} {_with_error(fit.values[key], fit.errors[key])}"
            for key, name in (("spin", "m_spin"), ("orbital", "m_orb"), ("ratio", "m_orb/m_spin"))
        ]

    def strengths_text(self, fit: mf.PixelFit) -> str:
        """The two strengths, and what they are measured by; or what stands
        against the numbers."""
        parts = [f"{edge} × {strength:.2f}" for edge, strength in zip(self.edges, fit.strengths)]
        if not fit.kept:
            share = 100.0 * self.stacks.arguments["leave_out"]
            parts.append(f"Left out of the maps: its edge step is below {share:.3g} % of the median")
        elif fit.other_shape:
            parts.append("Its spectra have another shape than the reference: the moments are uncertain")
        else:
            parts.append("(1 = as in the region of the reference)")
        return GAP.join(parts)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)
