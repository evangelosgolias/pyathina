"""The Profiles column of the Slice viewer (layout A, the user's pick of
2026-12-18): beside the three views, what the profiles show.

* **Crossing**: the curves along the three axes through the place where the
  cuts cross.
* **Line**: along a line drawn in a view, the profile at the view's cut and
  the plane under the line (every slice of its cut axis).
* **Area**: the mean over an area drawn in a view, along its cut axis.

The column only shows; the numbers come from :mod:`pyathina.slice_profiles`
through the viewer. Its marks of the cuts can be dragged to move them.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.icons import icon
from pyathina.models import _coord_edges
from pyathina.plain_text import html_text
from pyathina.theme import apply_plot_theme, tokens
from pyathina.viewer import VisibleHistogramImageItem

MODES = ("crossing", "line", "area")
LINE_COLOUR = "#e8a33b"


def _graph() -> pg.PlotWidget:
    graph = pg.PlotWidget(axisItems=look_axes())
    apply_plot_theme(graph)
    graph.setMinimumSize(80, 70)
    item = graph.getPlotItem()
    item.hideButtons()
    item.setMenuEnabled(False)
    axis = item.getAxis("left")
    axis.width_is_the_least = True  # (counts above 9999 had no numbers)
    axis.setWidth(40)
    return graph


def _title(text: str) -> str:
    return f"<span style='font-size:9pt; color:{tokens().muted}'>{html_text(text)}</span>"


class _Curve:
    """One graph of the column: a curve and the mark of a cut on it."""

    def __init__(self, axis_of_mark: str | None = None, colour: str = "#888888") -> None:
        self.graph = _graph()
        self.plot = self.graph.getPlotItem()
        self.curve = self.plot.plot([], [], pen=pg.mkPen(tokens().plot_fg, width=1.3))
        self.mark = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen(colour, width=2), hoverPen=pg.mkPen(colour, width=4))
        self.mark.setZValue(20)
        self.plot.addItem(self.mark, ignoreBounds=True)
        self.mark_axis = axis_of_mark

    def show(self, x, y, mark: float | None, *, title: str, label: str, colour: str | None = None, tip: str = "") -> None:
        self.curve.setData(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        self.plot.setTitle(_title(title))
        self.graph.setToolTip(tip or title)  # the whole of a title cut short
        self.plot.setLabel("bottom", label)
        if colour is not None:
            self.mark.setPen(pg.mkPen(colour, width=2))
            self.mark.setHoverPen(pg.mkPen(colour, width=4))
        self.mark.setVisible(bool(mark is not None and np.isfinite(mark)))
        if mark is not None and np.isfinite(mark):
            self.mark.blockSignals(True)
            self.mark.setValue(float(mark))
            self.mark.blockSignals(False)
        self.plot.enableAutoRange()

    def clear(self) -> None:
        self.curve.setData([], [])
        self.plot.setTitle("")
        self.mark.hide()


class SliceProfilesPanel(QWidget):
    """The column: Crossing, Line or Area, one at a time."""

    mode_chosen = pyqtSignal(str)
    remove_requested = pyqtSignal(str)  # "line" or "area"
    names_changed = pyqtSignal(list)  # of a path's points
    cut_dragged = pyqtSignal(str, float)  # axis, coordinate on a curve
    plane_dragged = pyqtSignal(str, float)  # axis, coordinate on the plane

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.setMinimumWidth(150)
        self.setMaximumWidth(380)
        self.mode_buttons: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        head = QHBoxLayout()
        head.setContentsMargins(2, 0, 2, 0)
        head.setSpacing(2)
        tips = {
            "crossing": "Curves along the three axes where the cuts cross",
            "line": "Along the line drawn in a view: the profile, and the plane under it",
            "area": "The mean over the area drawn in a view, along its cut axis",
        }
        for mode in MODES:
            button = QToolButton()
            button.setText(mode.capitalize())
            button.setCheckable(True)
            button.setAutoRaise(True)
            button.setToolTip(tips[mode])
            group.addButton(button)
            # Never squeezed to "Cr…ng": the column is as wide as its head.
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False, mode=mode: self.mode_chosen.emit(mode))
            self.mode_buttons[mode] = button
            head.addWidget(button)
        head.addStretch(1)
        self.btn_remove = QToolButton()
        self.btn_remove.setIcon(icon("trash", size=16))
        self.btn_remove.setAutoRaise(True)
        self.btn_remove.setToolTip("Remove the line or the area")
        self.btn_remove.clicked.connect(lambda: self.remove_requested.emit(self.mode()))
        head.addWidget(self.btn_remove)

        self.pages = QStackedWidget()
        self.crossing = {axis: _Curve(axis) for axis in ("z", "x", "y")}
        self.line = _Curve()
        self.area = _Curve()
        self.plane_graph = _graph()
        self.plane_plot = self.plane_graph.getPlotItem()
        # Paints every row and column at its place, also on an uneven axis.
        self.plane_image = VisibleHistogramImageItem()
        self.plane_plot.addItem(self.plane_image)
        self.plane_plot.getViewBox().setDefaultPadding(0.0)
        self.plane_plot.getViewBox().setBorder(pg.mkPen(LINE_COLOUR, width=2))
        self.plane_mark = pg.InfiniteLine(angle=0, movable=True)
        self.plane_mark.setZValue(20)
        self.plane_plot.addItem(self.plane_mark, ignoreBounds=True)
        self.line_hint = self._hint(
            "<b>Draw path</b> in the toolbar, then drag in a view for a line, or click "
            "the points of a path and double-click at its end."
        )
        self.area_hint = self._hint("<b>Draw area</b> in the toolbar, then drag in a view.")
        self.edit_names = QLineEdit()
        self.edit_names.setPlaceholderText("Names of the points: Γ K M")
        self.edit_names.setToolTip(
            "Names for the points of the path, with spaces between them:\n"
            "they label the points in the view and the axes below"
        )
        self.edit_names.setClearButtonEnabled(True)
        self.edit_names.textChanged.connect(lambda text: self.names_changed.emit(text.split()))
        self.edit_names.hide()
        self._marks: list = []
        self.page_of: dict[str, QWidget] = {}
        for mode, graphs, hint in (
            ("crossing", [curve.graph for curve in self.crossing.values()], None),
            ("line", [self.line.graph, self.plane_graph], self.line_hint),
            ("area", [self.area.graph], self.area_hint),
        ):
            page = QWidget()
            column = QVBoxLayout(page)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(3)
            if hint is not None:
                column.addWidget(hint)
            if mode == "line":
                column.addWidget(self.edit_names)
            for position, graph in enumerate(graphs):
                column.addWidget(graph, 3 if graph is self.plane_graph else 2)
            self.pages.addWidget(page)
            self.page_of[mode] = page

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)
        outer.addLayout(head)
        outer.addWidget(self.pages, 1)

        for curve in (*self.crossing.values(), self.line, self.area):
            curve.mark.sigDragged.connect(lambda line, curve=curve: self._mark_dragged(curve, line))
        self.plane_mark.sigDragged.connect(lambda line: self._plane_mark_dragged(line))
        # Double-click the numbers of an axis, or right-click: the Axis dialog.
        self.looks = [
            GraphLook(self, graph.getPlotItem())
            for graph in (*(graph for graph, _page in self.curve_graphs()), self.plane_graph)
        ]
        self._mark_axis = {"line": None, "area": None, "plane": None}
        self.refresh_look()
        self.set_mode("crossing")

    def refresh_look(self) -> None:
        """Colours of the current appearance (light or dark): the curves
        were black on the dark background after a switch."""
        theme = tokens()
        for button in self.mode_buttons.values():
            # The Mac style hardly marks a checked tool button.
            button.setStyleSheet(
                "QToolButton { padding: 2px 7px; border: 1px solid transparent; border-radius: 4px; }"
                f"QToolButton:checked {{ background: {theme.on_bg}; border-color: {theme.on_border}; color: {theme.on_text}; }}"
            )
        for curve in (*self.crossing.values(), self.line, self.area):
            curve.curve.setPen(pg.mkPen(theme.plot_fg, width=1.3))
        for hint in (self.line_hint, self.area_hint):
            hint.setStyleSheet(f"color: {theme.muted};")

    @staticmethod
    def _hint(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {tokens().muted};")
        return label

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(300, super().sizeHint().height())

    # ----------------------------------------------------------------- modes
    def mode(self) -> str:
        for mode, button in self.mode_buttons.items():
            if button.isChecked():
                return mode
        return "crossing"

    def set_mode(self, mode: str) -> None:
        self.mode_buttons[mode].setChecked(True)
        self.pages.setCurrentWidget(self.page_of[mode])
        self.btn_remove.setVisible(mode != "crossing")

    # ------------------------------------------------------------ dragging
    def _mark_dragged(self, curve: _Curve, line) -> None:
        axis = curve.mark_axis
        if curve is self.line:
            axis = self._mark_axis["line"]
        elif curve is self.area:
            axis = self._mark_axis["area"]
        if axis:
            self.cut_dragged.emit(axis, float(line.value()))

    def _plane_mark_dragged(self, line) -> None:
        if self._mark_axis["plane"]:
            self.plane_dragged.emit(self._mark_axis["plane"], float(line.value()))

    # -------------------------------------------------------------- showing
    def show_line(self, positions, profile, mark_axis: str, *, title: str, label: str, tip: str = "") -> None:
        self._mark_axis["line"] = None  # the line profile has no cut on it
        self.line.show(positions, profile, None, title=title, label=label, tip=tip)
        self.line_hint.hide()

    def show_plane(self, positions, plane, cut_coords, cut_value: float, *, axis: str, colour: str, label: str, cut_label: str, levels, colours=None) -> None:
        """``colours``: the lookup table of a map of directions, whose first
        and last color are one; grey for other data."""
        self._mark_axis["plane"] = axis
        positions = np.asarray(positions, dtype=np.float64)
        cut_coords = np.asarray(cut_coords, dtype=np.float64)
        across, up = _coord_edges(positions), _coord_edges(cut_coords)
        if across[-1] == across[0]:  # a line without length
            across = np.array([across[0] - 0.5, across[0] + 0.5])
        self.plane_image.setImage(np.asarray(plane, dtype=np.float64), autoLevels=False, levels=levels)
        self.plane_image.setLookupTable(colours)
        self.plane_image.setRect(
            QRectF(float(across[0]), float(up[0]), float(across[-1] - across[0]), float(up[-1] - up[0]))
        )
        self.plane_image.set_axes(positions, cut_coords)
        self.plane_plot.setTitle(_title("plane under the line"))
        self.plane_graph.setToolTip("The plane: along the line, every slice of the view's cut axis")
        self.plane_plot.setLabel("bottom", label)
        self.plane_plot.setLabel("left", cut_label)
        self.plane_mark.setPen(pg.mkPen(colour, width=2))
        self.plane_mark.setHoverPen(pg.mkPen(colour, width=4))
        self.plane_mark.blockSignals(True)
        self.plane_mark.setValue(float(cut_value))
        self.plane_mark.blockSignals(False)
        self.plane_mark.show()
        self.plane_plot.enableAutoRange()

    def show_marks(self, marks, names) -> None:
        """Dashed lines at the points of a path on the two graphs; with
        ``names`` (one for each mark) they label the axes in place of the
        numbers."""
        for item, plot in self._marks:
            plot.removeItem(item)
        self._marks = []
        self.edit_names.setVisible(True)
        for plot in (self.line.plot, self.plane_plot):
            for mark in marks:
                line = pg.InfiniteLine(float(mark), angle=90, pen=pg.mkPen(LINE_COLOUR, width=1, style=Qt.PenStyle.DashLine))
                line.setZValue(15)
                plot.addItem(line, ignoreBounds=True)
                self._marks.append((line, plot))
            axis = plot.getAxis("bottom")
            axis.setTicks([[(float(mark), str(name)) for mark, name in zip(marks, names)]] if names and marks else None)

    def set_names(self, names) -> None:
        """Show ``names`` in the box without saying they were typed."""
        text = " ".join(str(name) for name in names)
        if self.edit_names.text().split() != text.split():
            self.edit_names.blockSignals(True)
            self.edit_names.setText(text)
            self.edit_names.blockSignals(False)

    def clear_line(self) -> None:
        self.show_marks([], [])
        self.edit_names.hide()
        self.line.clear()
        self.plane_image.clear()
        self.plane_mark.hide()
        self.plane_plot.setTitle("")
        self.line_hint.show()

    def show_area(self, x, curve, mark: float, *, axis: str, colour: str, title: str, label: str, tip: str = "") -> None:
        self._mark_axis["area"] = axis
        self.area.show(x, curve, mark, title=title, label=label, colour=colour, tip=tip)
        self.area_hint.hide()

    def clear_area(self) -> None:
        self.area.clear()
        self.area_hint.show()

    def shown_graphs(self) -> list[pg.PlotWidget]:
        """The graphs of the page shown that hold something, top to bottom."""
        mode = self.mode()
        if mode == "crossing":
            return [curve.graph for curve in self.crossing.values()]
        if mode == "line":
            return [] if self.line.curve.xData is None or len(self.line.curve.xData) == 0 else [self.line.graph, self.plane_graph]
        return [] if self.area.curve.xData is None or len(self.area.curve.xData) == 0 else [self.area.graph]

    def curve_graphs(self) -> list[tuple[pg.PlotWidget, QWidget]]:
        """The graphs that read with ⌘I, each with its page."""
        return [
            *((curve.graph, self.page_of["crossing"]) for curve in self.crossing.values()),
            (self.line.graph, self.page_of["line"]),
            (self.area.graph, self.page_of["area"]),
        ]
