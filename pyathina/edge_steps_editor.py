"""The editor of edge steps drawn through points (:mod:`pyathina.xas_edges`).

Shared by Peak fitting (the "Edge steps (points)" background) and the XMCD
sum rules: one row per point (pre-edge, the edges, post-edge) with its
value and a note, the step shape, width and height ratio, the averaging of
the levels and Find inflection points. The windows keep the steps; the
editor shows them (:meth:`EdgeStepsEditor.set_steps`) and says what the
user changed. :func:`point_handle` makes the matching handles for a graph.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from pyathina import xas_edges as xe
from pyathina.theme import set_label_role
from pyathina.ui_features import CompactDoubleSpinBox

PRE_COLOR = "#2f6db5"
EDGE_COLOR = "#e07b00"
POST_COLOR = "#009e73"
_KIND_STYLE = {
    "pre": ("o", "●", PRE_COLOR),
    "edge": ("d", "◆", EDGE_COLOR),
    "post": ("o", "●", POST_COLOR),
}
# The rows of the editor and the handles: the pre-edge point, up to two
# edges, the post-edge point.
ROWS = (("pre", 0), ("edge", 0), ("edge", 1), ("post", 0))


def number_box(
    value: float,
    *,
    low: float,
    high: float,
    step: float,
    suffix: str = "",
    prefix: str = "",
    width: int = 96,
) -> CompactDoubleSpinBox:
    box = CompactDoubleSpinBox(significant_digits=6)
    box.setRange(low, high)
    box.setDecimals(6)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setPrefix(prefix)
    box.setKeyboardTracking(False)
    box.setFixedWidth(width)
    return box


def point_index(kind: str, edge: int, edges: int) -> int:
    """The index in :meth:`EdgeSteps.points` of a row: the pre-edge point
    is 0, the edges follow, the post-edge point is last."""
    if kind == "pre":
        return 0
    if kind == "edge":
        return 1 + edge
    return 1 + edges


def label_options(kind: str) -> dict:
    """Where a handle's name goes: above the pre-edge point, below right of
    an edge point, below left of the post-edge point (pixels, y up)."""
    color = _KIND_STYLE[kind][2]
    if kind == "pre":
        return {"color": color, "offset": (6, 16), "anchor": (0, 0.5)}
    if kind == "post":
        return {"color": color, "offset": (-8, -16), "anchor": (1, 0.5)}
    return {"color": color, "offset": (8, -14), "anchor": (0, 0.5)}


def point_handle(kind: str, name: str) -> pg.TargetItem:
    """A handle for one point, dragged along x (the window puts it back on
    its curve)."""
    symbol, _glyph, color = _KIND_STYLE[kind]
    handle = pg.TargetItem(
        pos=(0.0, 0.0), size=13, symbol=symbol,
        pen=pg.mkPen("#ffffff", width=1.5), brush=pg.mkBrush(color),
        hoverBrush=pg.mkBrush(QColor(color).lighter(130)),
        movable=True, label=name, labelOpts=label_options(kind),
    )
    handle.setZValue(30)
    handle.setToolTip(f"{name}: drag along the energy")
    return handle


def _row_name(name: str) -> str:
    """"L₃ edge", or "Edge" for the one edge of a K spectrum."""
    return name if name.casefold() == "edge" else f"{name} edge"


def handle_names(steps: xe.EdgeSteps) -> list[str]:
    """The names on the handles, in the order of :data:`ROWS`."""
    names = steps.names()
    return ["Pre-edge", names[0], names[1] if len(names) > 1 else "", "Post-edge"]


class EdgeStepsEditor(QWidget):
    """Rows for the points of edge steps and how the steps are drawn."""

    # The index of the point in EdgeSteps.points() and its new value.
    point_edited = pyqtSignal(int, float)
    # "edge_set", "shape", "width", "ratio" or "average", and the new value.
    setting_edited = pyqtSignal(str, object)
    find_requested = pyqtSignal()

    def __init__(self, *, edge_set_choice: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._edges = 2
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        row = 0
        self.cmb_edge_set = QComboBox()
        for key, entry in xe.EDGE_SETS.items():
            self.cmb_edge_set.addItem(entry["label"], key)
        self.cmb_edge_set.setToolTip(
            "The edges under the spectrum: two steps 2 : 1 for L₃ and L₂, "
            "3 : 2 for M₅ and M₄, or one step (K)"
        )
        if edge_set_choice:
            grid.addWidget(QLabel("Edges"), row, 0, 1, 2)
            grid.addWidget(self.cmb_edge_set, row, 2, 1, 2)
            row += 1
        else:
            self.cmb_edge_set.setVisible(False)
        self.glyphs: list[QLabel] = []
        self.names: list[QLabel] = []
        self.spins: list[CompactDoubleSpinBox] = []
        self.notes: list[QLabel] = []
        for index, (kind, edge) in enumerate(ROWS):
            _symbol, glyph_text, color = _KIND_STYLE[kind]
            glyph = QLabel(glyph_text)
            glyph.setStyleSheet(f"color: {color}; font-size: 15px;")
            glyph.setFixedWidth(16)
            name = QLabel()
            spin = number_box(0.0, low=-1e9, high=1e9, step=0.1, width=104)
            note = QLabel()
            set_label_role(note, "hint")
            grid.addWidget(glyph, row, 0)
            grid.addWidget(name, row, 1)
            grid.addWidget(spin, row, 2)
            grid.addWidget(note, row, 3)
            spin.valueChanged.connect(lambda value, i=index: self._point_changed(i, value))
            self.glyphs.append(glyph)
            self.names.append(name)
            self.spins.append(spin)
            self.notes.append(note)
            row += 1
        shape_row = QHBoxLayout()
        shape_row.setSpacing(4)
        self.cmb_shape = QComboBox()
        for key in xe.STEP_SHAPES:
            self.cmb_shape.addItem(xe.STEP_SHAPE_LABELS[key], key)
        self.cmb_shape.setToolTip("Arctan: a Lorentzian slope (long tails); erf: a Gaussian slope")
        self.spin_width = number_box(1.0, low=1e-4, high=1e4, step=0.1, width=78)
        self.spin_width.setToolTip("The FWHM of the steps' slope")
        self.lbl_ratio = QLabel("L₃ : L₂")
        self.spin_ratio = number_box(2.0, low=0.05, high=20.0, step=0.05, suffix=" : 1", width=82)
        self.spin_ratio.setToolTip(
            "Height of the first step over the second: 2 : 1 for L₃ : L₂, 3 : 2 for M₅ : M₄"
        )
        shape_row.addWidget(QLabel("Step"))
        shape_row.addWidget(self.cmb_shape)
        shape_row.addWidget(QLabel("Width"))
        shape_row.addWidget(self.spin_width)
        shape_row.addWidget(self.lbl_ratio)
        shape_row.addWidget(self.spin_ratio)
        shape_row.addStretch()
        grid.addLayout(shape_row, row, 0, 1, 4)
        row += 1
        tools_row = QHBoxLayout()
        tools_row.setSpacing(4)
        self.btn_find = QPushButton("Find inflection points")
        self.btn_find.setToolTip(
            "Put the edge points on the inflection points of the rising edges "
            "between the pre- and post-edge points"
        )
        self.spin_average = number_box(0.5, low=0.0, high=1e4, step=0.1, prefix="± ", width=78)
        self.spin_average.setToolTip(
            "The levels at the pre- and post-edge points: the mean of the data within ± this"
        )
        tools_row.addWidget(self.btn_find)
        tools_row.addWidget(QLabel("Average"))
        tools_row.addWidget(self.spin_average)
        tools_row.addStretch()
        grid.addLayout(tools_row, row, 0, 1, 4)
        row += 1
        self.lbl_hint = QLabel("Drag the points on the graph.")
        self.lbl_hint.setWordWrap(True)
        set_label_role(self.lbl_hint, "hint")
        grid.addWidget(self.lbl_hint, row, 0, 1, 4)
        grid.setColumnStretch(3, 1)
        self.setToolTip(
            "The edge points are the centres of the steps; the steps pass "
            "through the levels at the pre- and post-edge points"
        )

        self.cmb_edge_set.currentIndexChanged.connect(
            lambda _index: self.setting_edited.emit("edge_set", str(self.cmb_edge_set.currentData()))
        )
        self.cmb_shape.currentIndexChanged.connect(
            lambda _index: self.setting_edited.emit("shape", str(self.cmb_shape.currentData()))
        )
        self.spin_width.valueChanged.connect(lambda value: self.setting_edited.emit("width", float(value)))
        self.spin_ratio.valueChanged.connect(lambda value: self.setting_edited.emit("ratio", float(value)))
        self.spin_average.valueChanged.connect(
            lambda value: self.setting_edited.emit("average", float(value))
        )
        self.btn_find.clicked.connect(self.find_requested.emit)

    def _widgets(self) -> tuple:
        return (
            self.cmb_edge_set, self.cmb_shape, self.spin_width, self.spin_ratio,
            self.spin_average, *self.spins,
        )

    def _point_changed(self, row: int, value: float) -> None:
        kind, edge = ROWS[row]
        self.point_edited.emit(point_index(kind, edge, self._edges), float(value))

    def rows_in_use(self) -> list[int]:
        """The rows shown: all four for two edges, three for one."""
        return [0, 1, 3] if self._edges == 1 else [0, 1, 2, 3]

    def spin_for(self, index: int) -> CompactDoubleSpinBox:
        """The box of point ``index`` (in :meth:`EdgeSteps.points` order)."""
        return self.spins[self.rows_in_use()[index]]

    def set_steps(self, steps: xe.EdgeSteps, *, x_step: float | None = None) -> None:
        """Show ``steps`` (no signals): its points, names, shape, width,
        ratio and averaging; ``x_step`` is the step of the arrows."""
        widgets = self._widgets()
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self._edges = 1 if len(steps.edges) == 1 else 2
            self.cmb_edge_set.setCurrentIndex(max(0, self.cmb_edge_set.findData(steps.edge_set)))
            names = steps.names()
            used = self.rows_in_use()
            for row in range(len(ROWS)):
                shown = row in used
                for widget in (self.glyphs[row], self.names[row], self.spins[row], self.notes[row]):
                    widget.setVisible(shown)
            self.names[0].setText("Pre-edge")
            self.names[1].setText(_row_name(names[0]))
            self.names[2].setText(_row_name(names[1]) if len(names) > 1 else "")
            self.names[3].setText("Post-edge")
            for index, value in enumerate(steps.points()):
                spin = self.spin_for(index)
                if x_step:
                    spin.setSingleStep(float(x_step))
                spin.setValue(float(value))
            self.cmb_shape.setCurrentIndex(max(0, self.cmb_shape.findData(steps.shape)))
            self.spin_width.setValue(float(steps.width))
            self.spin_ratio.setValue(float(steps.ratio))
            self.spin_average.setValue(float(steps.average))
            two = self._edges == 2
            self.lbl_ratio.setVisible(two)
            self.spin_ratio.setVisible(two)
            if two:
                self.lbl_ratio.setText(f"{names[0]} : {names[1]}")
            if x_step:
                for spin in (self.spin_width, self.spin_average):
                    spin.setSingleStep(float(x_step))
        finally:
            for widget in widgets:
                widget.blockSignals(False)

    def set_notes(self, notes: list[str]) -> None:
        """One note per point (in :meth:`EdgeSteps.points` order)."""
        used = self.rows_in_use()
        for row in range(len(ROWS)):
            self.notes[row].setText("")
        for index, text in enumerate(notes[: len(used)]):
            self.notes[used[index]].setText(text)

    def set_hint(self, text: str) -> None:
        self.lbl_hint.setText(text)
