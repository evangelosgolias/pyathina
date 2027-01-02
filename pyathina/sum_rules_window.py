"""The XMCD sum-rules window: one window, everything visible and live.

On the left, from top to bottom: the two spectra (w1 = μ+, w2 = μ−, from two
energy stacks and the ROI of the image window, or from two saved
z-profiles) and the line through their pre-edge, the edge and the holes
n_h, the four points of the edge steps, the L₃ | L₂ split of the integrals
and the corrections (P_c, the angle θ between the beam and the
magnetization, a spin correction factor). On the right: the XAS with the edge steps and their points (drag them), the XMCD
with the two integrals and the split (drag it), and the moments. Every
change updates the graphs and the moments; ⌘Z and ⇧⌘Z step through the
changes. The maths is in :mod:`pyathina.sum_rules`.
"""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.dataset_drops import accept_dataset_drops
from pyathina.edge_steps_editor import ROWS, EdgeStepsEditor, label_options, point_handle
from pyathina.export_dialogs import save_csv
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ev_in, unit_scale, within
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import show_grid
from pyathina.set_bar import SetBar, SetResultsWindow, run_over_set, set_action_button
from pyathina.settings import app_settings
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.spectrum_sets import SpectrumSet
from pyathina.theme import apply_plot_theme, set_label_role, tokens
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import CompactDoubleSpinBox, ElidedLabel, run_dialog, set_spin_box_width, wrap_without_widening
from pyathina.qt_signals import signals_blocked

PLUS_COLOR = "#d62728"
MINUS_COLOR = "#1f77b4"
INTEGRAL_COLOR = "#7b3fa0"
SPLIT_COLOR = "#5f6b7a"
FIRST_FILL = (230, 126, 34, 70)
SECOND_FILL = (0, 158, 115, 60)
STEPS_FILL = (120, 120, 120, 45)
UNDO_LIMIT = 100
SETTINGS_PREFIX = "sum_rules/"
REGION_TIP = (
    "Where the spectra of stacks come from: the area drawn in the image window "
    "of w1 (of w2 when w1 is a profile), the same pixels in the other stack, "
    "or the whole image"
)
# How far the post-edge point moves for the stability line (eV).
STABILITY_SHIFT = 2.0
SET_HINT = (
    "A set: two or more Z profiles saved from areas of an image of the size "
    "of w1 and w2 (two energy stacks); each area is averaged in both"
)


def _fmt(number, digits: int = 4) -> str:
    if number is None or not np.isfinite(number):
        return "—"
    return f"{float(number):.{digits}g}"


def _with_error(value, error) -> str:
    """``value ± error``, the error to two significant digits and the value
    to the same decimal place."""
    if value is None or not np.isfinite(value):
        return "—"
    if error is None or not np.isfinite(error) or error <= 0:
        return f"{float(value):.3f}"
    decimals = int(min(max(1 - math.floor(math.log10(float(error))), 1), 6))
    return f"{float(value):.{decimals}f} ± {float(error):.{decimals}f}"


def _spin(
    value: float,
    *,
    low: float,
    high: float,
    step: float,
    suffix: str = "",
    digits: int = 6,
    width: int = 96,
) -> CompactDoubleSpinBox:
    box = CompactDoubleSpinBox(significant_digits=digits)
    box.setRange(low, high)
    box.setDecimals(6)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    set_spin_box_width(box, width)
    return box


def _glyph(text: str, color: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {color}; font-size: 15px;")
    label.setFixedWidth(16)
    return label


def _hint(text: str = "") -> QLabel:
    label = wrap_without_widening(QLabel(text))  # names never widen it
    set_label_role(label, "hint")
    return label


_TILE_TIP = (
    "± one standard deviation from the noise of the spectra: the spread over "
    "copies of w1 and w2 with as much noise again.\nPoint-to-point noise only: "
    "slow changes of the light (ring current, beam position) are not in it"
)


class _Tile(QFrame):
    """One result: its name, its value, a note."""

    def __init__(self, title: str, note: str) -> None:
        super().__init__()
        self.setObjectName("sumRulesTile")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(1)
        heading = QLabel(title)
        set_label_role(heading, "hint")
        # Shortened to fit: a long value never widens the window (the
        # tooltip and Copy give it whole).
        self.value = ElidedLabel("—")
        self.value.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.value.setToolTip(_TILE_TIP)
        self.note = _hint(note)
        layout.addWidget(heading)
        layout.addWidget(self.value)
        layout.addWidget(self.note)

    def set_value(self, text: str) -> None:
        self.value.setText(text)
        self.value.setToolTip(_TILE_TIP if text == "—" else f"{text}\n\n{_TILE_TIP}")


class SumRulesWindow(QMainWindow):
    """Orbital and spin moments from two helicity spectra (XMCD sum rules)."""

    # The choice of w1, w2 or the region changed: send the spectra again.
    sources_changed = pyqtSignal()
    # [(x, y, name, details)] and the record: save these curves.
    save_requested = pyqtSignal(object)
    # Maps of the moments in every pixel of w1 and w2 (two stacks).
    maps_requested = pyqtSignal()
    # The fit of one pixel of such maps.
    inspect_requested = pyqtSignal()
    closed = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("XMCD sum rules")
        self.resize(1280, 860)
        self._x = np.zeros(0)
        self._w1 = np.zeros(0)
        self._w2 = np.zeros(0)
        self._w2_measured = None
        self._x_label = "Photon energy (eV)"
        self._names = ("w1", "w2")
        self._sources: dict = {}
        self.settings: sr.SumRuleSettings | None = None
        self.result: sr.SumRuleResult | None = None
        self.stable: dict | None = None
        self.without_line: dict | None = None  # the moments without the pre-edge line
        self._line_kept: tuple[float, float] | None = None  # while it is off
        self.uncertainty: dict | None = None
        self.remarks: list[str] = []  # what stands against the numbers
        self.error = ""
        self._undo: list[sr.SumRuleSettings] = []
        self._redo: list[sr.SumRuleSettings] = []
        # The edge and element guessed for the spectra the settings were
        # made on: the user's own choices stay until spectra show another.
        self._guessed: tuple[str, str] | None = None
        self._dragging = False
        self._drag_undo = False  # a drag's undo step, taken at its first change
        self._placing = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(30)
        self._refresh_timer.timeout.connect(self.refresh)
        # Sets of areas: the spectra of an area (the main window sets it:
        # a dict as for the spectra shown), the result of each area and
        # their table.
        self.member_spectra: Callable[[str], dict] | None = None
        # Before "Sum rules of all": what tells later whether w1 or w2 holds
        # other values than then.
        self.watch_sources: Callable[[], Callable[[], bool]] | None = None
        self._stacks_region = True  # w1 and w2 are stacks: a region applies
        self._set_results: dict[
            str, tuple[str, int | None, sr.SumRuleResult | None, str, Callable[[], bool] | None]
        ] = {}
        self._set_results_of: tuple[str | None, str | None] = (None, None)  # their w1 and w2
        self._set_results_unit = ""  # of the energies they were made on
        self._set_results_window: SetResultsWindow | None = None

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(6)
        outer.addWidget(self._build_toolbar())
        outer.addWidget(self._build_set_bar())
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_controls())
        body.addLayout(self._build_results_side(), stretch=1)
        outer.addLayout(body, stretch=1)
        self.setCentralWidget(central)

        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)
        self._load_preferences()
        self._update_history_buttons()
        self._set_enabled(False)
        self._show_message("Choose w1 (μ+) and w2 (μ−): two energy stacks or two saved z-profiles.")

    # ------------------------------------------------------------ building
    def _build_toolbar(self) -> QWidget:
        self.btn_find_points = ToolButton(
            "Find points", "search", primary=True,
            tooltip="Place the pre-edge, edge and post-edge points from the XAS: "
            "the edges on the inflection points of the rising edges",
        )
        self.btn_undo = ToolButton("Undo", "undo", tooltip=f"Undo the last change  ({native_shortcut_text('Ctrl+Z')})")
        self.btn_redo = ToolButton("Redo", "redo", tooltip=f"Redo  ({native_shortcut_text('Ctrl+Shift+Z')})")
        self.btn_formulas = ToolButton(
            "Formulas", "help", tooltip="The sum rules used here, and what limits them"
        )
        self.btn_maps = ToolButton(
            "Maps", "grid",
            tooltip="Maps of m_orb and m_spin^eff: the sum rules of this window in "
            "every pixel of w1 and w2 (two energy stacks)",
        )
        self.btn_inspect = ToolButton(
            "Inspect", "pointer",
            tooltip="The fit of one pixel of the moment maps of w1 and w2: the pixel under cursor A",
        )
        self.btn_copy = ToolButton("Copy table", "copy", tooltip="Copy the results as text, tab separated")
        self.btn_export = ToolButton(
            "Export", "export", tooltip="Save the spectra, the steps, the integrals and the results as CSV"
        )
        self.btn_save = ToolButton(
            "Save", "save",
            tooltip="Save the XMCD, the XAS and the edge steps to the Data Browser, "
            "with the points, the integrals and the moments",
        )
        bar = Toolbar()
        bar.add_group(self.btn_find_points, self.btn_undo, self.btn_redo)
        bar.add_group(self.btn_formulas, self.btn_maps, self.btn_inspect)
        bar.add_end(self.btn_copy, self.btn_export, self.btn_save)
        self.btn_find_points.clicked.connect(self.find_points)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_formulas.clicked.connect(self.show_formulas)
        self.btn_maps.clicked.connect(self.maps_requested)
        self.btn_inspect.clicked.connect(self.inspect_requested)
        self.btn_copy.clicked.connect(self.copy_results)
        self.btn_export.clicked.connect(self._export_clicked)
        self.btn_save.clicked.connect(self.save)
        return bar

    def _build_set_bar(self) -> SetBar:
        self.set_bar = SetBar(self, hint=SET_HINT)
        self.btn_run_set = set_action_button(
            "Sum rules of all",
            "The sum rules of this window (its points and settings) on every "
            "area of the set: w1 and w2 averaged over each area",
            short="Run all",
        )
        self.btn_set_results = set_action_button(
            "Results of the set…",
            "The table of the moments of each area of the set",
            short="Results…",
        )
        self.set_bar.add_action(self.btn_run_set)
        self.set_bar.add_action(self.btn_set_results)
        self.set_bar.set_changed.connect(self._set_changed)
        self.set_bar.member_changed.connect(lambda _item_id: self._refresh_set_results())
        self.btn_run_set.clicked.connect(self.run_set)
        self.btn_set_results.clicked.connect(self.show_set_results)
        return self.set_bar

    def _build_controls(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        self.lbl_heading = wrap_without_widening(plain_label("No spectra"))
        set_label_role(self.lbl_heading, "heading")
        layout.addWidget(self.lbl_heading)

        # Spectra
        spectra = QGroupBox("Spectra")
        grid = QGridLayout(spectra)
        grid.setContentsMargins(8, 6, 8, 8)
        grid.setVerticalSpacing(4)
        self.cmb_w1 = QComboBox()
        self.cmb_w2 = QComboBox()
        self.cmb_region = QComboBox()
        for combo in (self.cmb_w1, self.cmb_w2, self.cmb_region):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(12)
        self.cmb_w1.setToolTip("μ+: an energy stack or a saved z-profile")
        self.cmb_w2.setToolTip("μ−: the other helicity (or magnetization direction)")
        self.cmb_region.setToolTip(REGION_TIP)
        # A dataset dragged from the Data Browser; two fill w1 and w2.
        accept_dataset_drops(self.cmb_w1, self.cmb_w2)
        grid.addWidget(_glyph("—", PLUS_COLOR), 0, 0)
        grid.addWidget(QLabel("w1 (μ+)"), 0, 1)
        grid.addWidget(self.cmb_w1, 0, 2)
        grid.addWidget(_glyph("—", MINUS_COLOR), 1, 0)
        grid.addWidget(QLabel("w2 (μ−)"), 1, 1)
        grid.addWidget(self.cmb_w2, 1, 2)
        grid.addWidget(QLabel("Region"), 2, 1)
        grid.addWidget(self.cmb_region, 2, 2)
        self.lbl_region = _hint()
        self.lbl_region.setTextFormat(Qt.TextFormat.PlainText)  # a dataset's name
        grid.addWidget(self.lbl_region, 3, 1, 1, 2)
        self.chk_match = QCheckBox("Match w2 to w1 at the pre- and post-edge points")
        self.chk_match.setToolTip(
            "Scale and shift w2 so its levels at the two outer points are those "
            "of w1: removes a different I₀ or gain of the two helicities"
        )
        self.chk_swap = QCheckBox("Swap w1 and w2 (sign of the XMCD)")
        # A sloping background: a line through a region before the edge.
        self.chk_line = QCheckBox("Subtract a line through the pre-edge")
        self.chk_line.setToolTip(
            "For a background or light that falls over the scan: a straight line through\n"
            "the blue region is taken off w1 and w2 before everything else. Drag the\n"
            "region or its edges. It needs a scan that starts 12 eV or more before the edge."
        )
        self.line_row = QWidget()
        line_row = QHBoxLayout(self.line_row)
        line_row.setContentsMargins(24, 0, 0, 0)
        line_row.setSpacing(4)
        self.spin_line_low = _spin(0.0, low=-1e9, high=1e9, step=0.1, width=86)
        self.spin_line_high = _spin(0.0, low=-1e9, high=1e9, step=0.1, width=86)
        for widget in (QLabel("from"), self.spin_line_low, QLabel("to"), self.spin_line_high):
            line_row.addWidget(widget)
        line_row.addStretch()
        self.line_row.setVisible(False)
        grid.addWidget(self.chk_line, 4, 1, 1, 2)
        grid.addWidget(self.line_row, 5, 1, 1, 2)
        grid.addWidget(self.chk_match, 6, 1, 1, 2)
        grid.addWidget(self.chk_swap, 7, 1, 1, 2)
        grid.setColumnStretch(2, 1)
        layout.addWidget(spectra)

        # Edge
        edge = QGroupBox("Edge")
        grid = QGridLayout(edge)
        grid.setContentsMargins(8, 6, 8, 8)
        grid.setVerticalSpacing(4)
        self.cmb_edge = QComboBox()
        for key, entry in sr.EDGES.items():
            self.cmb_edge.addItem(entry["label"], key)
        self.cmb_element = QComboBox()
        self.cmb_element.setToolTip(
            "Sets n_h (the metal or an ion, from the menu ▾) and helps Find "
            "points tell the two white lines apart"
        )
        self.spin_holes = _spin(1.0, low=0.0, high=14.0, step=0.01, width=80)
        self.spin_holes.setToolTip("n_h: the holes in the 3d (L₂,₃) or 4f (M₄,₅) shell")
        self.btn_holes = QToolButton()
        self.btn_holes.setText("▾")
        self.btn_holes.setToolTip("n_h of the metal or of an ion of the element")
        self.btn_holes.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.holes_menu = QMenu(self.btn_holes)
        self.holes_menu.aboutToShow.connect(self._fill_holes_menu)
        self.btn_holes.setMenu(self.holes_menu)
        self.lbl_holes = _hint()
        holes_row = QHBoxLayout()
        holes_row.setSpacing(4)
        holes_row.addWidget(self.spin_holes)
        holes_row.addWidget(self.btn_holes)
        holes_row.addStretch()
        grid.addWidget(QLabel("Edge"), 0, 0)
        grid.addWidget(self.cmb_edge, 0, 1)
        grid.addWidget(QLabel("Element"), 0, 2)
        grid.addWidget(self.cmb_element, 0, 3)
        grid.addWidget(QLabel("Holes n<sub>h</sub>"), 1, 0)
        grid.addLayout(holes_row, 1, 1)
        grid.addWidget(self.lbl_holes, 1, 2, 1, 2)
        grid.setColumnStretch(3, 1)
        layout.addWidget(edge)

        # Edge steps
        steps = QGroupBox("Edge step: 4 points")
        steps_layout = QVBoxLayout(steps)
        steps_layout.setContentsMargins(8, 6, 8, 8)
        self.steps_editor = EdgeStepsEditor()
        self.steps_editor.set_hint("Drag the points on the XAS graph.")
        steps_layout.addWidget(self.steps_editor)
        layout.addWidget(steps)

        # Integrals
        integrals = QGroupBox("Integrals")
        grid = QGridLayout(integrals)
        grid.setContentsMargins(8, 6, 8, 8)
        self.lbl_split = QLabel("L₃ | L₂ split")
        self.spin_split = _spin(0.0, low=-1e9, high=1e9, step=0.1, width=104)
        self.chk_split_auto = QCheckBox("Auto")
        self.chk_split_auto.setToolTip("At the XAS minimum between the two white lines")
        grid.addWidget(self.lbl_split, 0, 0)
        grid.addWidget(self.spin_split, 0, 1)
        grid.addWidget(self.chk_split_auto, 0, 2)
        grid.addWidget(
            _hint("From the pre- to the post-edge point; the dashed integrals should end flat."),
            1, 0, 1, 3,
        )
        grid.setColumnStretch(2, 1)
        layout.addWidget(integrals)

        # Corrections
        corrections = QGroupBox("Corrections")
        grid = QGridLayout(corrections)
        grid.setContentsMargins(8, 6, 8, 8)
        grid.setVerticalSpacing(4)
        self.spin_polarization = _spin(1.0, low=0.01, high=1.0, step=0.01, width=80)
        self.spin_polarization.setToolTip("P_c: the degree of circular polarization")
        self.spin_angle = _spin(0.0, low=0.0, high=89.0, step=1.0, suffix="°", width=80)
        self.spin_angle.setToolTip(
            "θ: the angle between the beam and the magnetization of the area "
            "(in PEEM, of the domain under the ROI)"
        )
        self.lbl_cos = _hint()
        self.spin_spin_correction = _spin(1.0, low=0.1, high=10.0, step=0.01, width=80)
        self.spin_spin_correction.setToolTip(
            "Multiplies the spin moment: the jj-mixing correction of the ion, "
            "from multiplet calculations (Piamonteze et al., Phys. Rev. B 80, "
            "184410 (2009)); 1 for metals"
        )
        grid.addWidget(QLabel("Circular polarization P<sub>c</sub>"), 0, 0)
        grid.addWidget(self.spin_polarization, 0, 1)
        grid.addWidget(QLabel("Beam to magnetization θ"), 1, 0)
        grid.addWidget(self.spin_angle, 1, 1)
        grid.addWidget(self.lbl_cos, 1, 2)
        grid.addWidget(QLabel("Spin correction"), 2, 0)
        grid.addWidget(self.spin_spin_correction, 2, 1)
        grid.addWidget(_hint("jj mixing of ions"), 2, 2)
        grid.addWidget(_hint("p and q are divided by P<sub>c</sub>·cos θ."), 3, 0, 1, 3)
        grid.setColumnStretch(2, 1)
        layout.addWidget(corrections)
        layout.addStretch()

        for combo in (self.cmb_w1, self.cmb_w2):
            combo.currentIndexChanged.connect(lambda _index: self._refresh_set_results())
        self.cmb_w1.activated.connect(lambda _index: self.sources_changed.emit())
        self.cmb_w2.activated.connect(lambda _index: self.sources_changed.emit())
        self.cmb_region.activated.connect(lambda _index: self.sources_changed.emit())
        self.chk_line.toggled.connect(self.set_line)
        for end, spin in enumerate((self.spin_line_low, self.spin_line_high)):
            spin.valueChanged.connect(lambda value, i=end: self._line_typed(i, value))
        self.chk_match.toggled.connect(lambda on: self._set_flag("match", on))
        self.chk_swap.toggled.connect(lambda on: self._set_flag("swap", on))
        self.cmb_edge.currentIndexChanged.connect(
            lambda _index: self.set_edge(str(self.cmb_edge.currentData()))
        )
        self.cmb_element.currentIndexChanged.connect(
            lambda _index: self.set_element(str(self.cmb_element.currentData() or ""))
        )
        self.spin_holes.valueChanged.connect(lambda value: self._set_number("holes", value))
        self.steps_editor.point_edited.connect(self.set_point)
        self.steps_editor.setting_edited.connect(self._set_step_value)
        self.steps_editor.find_requested.connect(self.find_inflection_points)
        self.spin_split.valueChanged.connect(self.set_split)
        self.chk_split_auto.toggled.connect(self._split_auto_toggled)
        self.spin_polarization.valueChanged.connect(
            lambda value: self._set_number("polarization", value)
        )
        self.spin_angle.valueChanged.connect(lambda value: self._set_number("angle", value))
        self.spin_spin_correction.valueChanged.connect(
            lambda value: self._set_number("spin_correction", value)
        )

        self._groups = (spectra, edge, steps, integrals, corrections)
        self._fill_elements()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        scroll.setMinimumWidth(410)
        scroll.setMaximumWidth(460)
        return scroll

    def _plot(self, left: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(plot)
        add_corner_copy_button(plot)
        show_grid(plot, alpha=0.2)
        plot.setLabel("left", left)
        plot.getAxis("left").enableAutoSIPrefix(False)
        return plot

    @staticmethod
    def _right_axis(plot: pg.PlotWidget, label: str) -> pg.ViewBox:
        item = plot.getPlotItem()
        box = pg.ViewBox()
        item.showAxis("right")
        item.scene().addItem(box)
        axis = item.getAxis("right")
        axis.linkToView(box)
        axis.setLabel(label, color=INTEGRAL_COLOR)
        axis.setPen(pg.mkPen(INTEGRAL_COLOR))
        axis.setTextPen(pg.mkPen(INTEGRAL_COLOR))
        axis.enableAutoSIPrefix(False)
        box.setXLink(item)
        box.setMouseEnabled(x=False, y=False)

        def sync() -> None:
            box.setGeometry(item.vb.sceneBoundingRect())
            box.linkedViewChanged(item.vb, box.XAxis)

        item.vb.sigResized.connect(sync)
        # (The link has the range alone: with energies from high to low the integral was drawn turned round.)
        item.vb.sigXRangeChanged.connect(lambda: box.invertX(item.vb.xInverted()))
        sync()
        return box

    def _build_results_side(self) -> QVBoxLayout:
        side = QVBoxLayout()
        side.setSpacing(6)
        splitter = QSplitter(Qt.Orientation.Vertical)
        foreground = tokens().plot_fg

        self.plot_xas = self._plot("XAS (edge step = 1)")
        self.plot_xas.addLegend(offset=(-12, 8), brush=self._legend_brush())
        self.curve_w1 = self.plot_xas.plot([], [], pen=pg.mkPen(PLUS_COLOR, width=1.2), name="w1 (μ+)")
        self.curve_w2 = self.plot_xas.plot([], [], pen=pg.mkPen(MINUS_COLOR, width=1.2), name="w2 (μ−)")
        self.curve_mean = self.plot_xas.plot(
            [], [], pen=pg.mkPen(foreground, width=2), name="XAS (w1 + w2)/2"
        )
        self.curve_steps = self.plot_xas.plot(
            [], [], pen=pg.mkPen("#7a7a7a", width=1.6, style=Qt.PenStyle.DashLine),
            name="Edge steps",
        )
        self._fill_top = pg.PlotCurveItem([], [], pen=pg.mkPen(None))
        self._fill_bottom = pg.PlotCurveItem([], [], pen=pg.mkPen(None))
        self.plot_xas.addItem(self._fill_top)
        self.plot_xas.addItem(self._fill_bottom)
        fill = pg.FillBetweenItem(self._fill_top, self._fill_bottom, brush=pg.mkBrush(*STEPS_FILL))
        fill.setZValue(-2)
        self.plot_xas.addItem(fill)
        self.handles: list[pg.TargetItem] = []
        for index, (kind, _edge) in enumerate(ROWS):
            handle = point_handle(kind, ("Pre-edge", "L₃", "L₂", "Post-edge")[index])
            handle.sigPositionChanged.connect(
                lambda item, i=index: self._handle_moved(i, item)
            )
            handle.sigPositionChangeFinished.connect(self._drag_finished)
            self.plot_xas.addItem(handle)
            self.handles.append(handle)
        self.line_region = pg.LinearRegionItem(
            brush=pg.mkBrush(47, 109, 181, 35), pen=pg.mkPen("#2f6db5", width=1.2),
        )
        self.line_region.setZValue(-6)
        self.line_region.setVisible(False)
        self.line_region.setToolTip("The line through this pre-edge region is taken off: drag the region or its edges")
        self.line_region.sigRegionChanged.connect(self._line_dragged)
        self.line_region.sigRegionChangeFinished.connect(self._drag_finished)
        self.plot_xas.addItem(self.line_region, ignoreBounds=True)
        self.box_r = self._right_axis(self.plot_xas, "∫ (μ+ + μ− − steps) dE")
        self.curve_cum_r = pg.PlotCurveItem(
            [], [], pen=pg.mkPen(INTEGRAL_COLOR, width=1.6, style=Qt.PenStyle.DashLine)
        )
        self.box_r.addItem(self.curve_cum_r)
        self.mark_r = pg.ScatterPlotItem([], [], symbol="o", size=8, brush=pg.mkBrush(INTEGRAL_COLOR), pen=None)
        self.box_r.addItem(self.mark_r)
        self.label_r = pg.TextItem("", color=INTEGRAL_COLOR, anchor=(1.05, 1.1))
        # The labels take no part in a graph's auto range: they keep their
        # size on the screen, so a graph fitted to them alone (no spectra)
        # shrank at every update, to about 1e-305, where zooming raised
        # "Cannot set range [nan, nan]".
        self.box_r.addItem(self.label_r, ignoreBounds=True)

        self.plot_xmcd = self._plot("XMCD w1 − w2 (edge step = 1)")
        self.plot_xmcd.setXLink(self.plot_xas)
        self.plot_xmcd.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen("#8a8a8a", width=1)))
        self._fill_items = []
        for color in (FIRST_FILL, SECOND_FILL):
            top = pg.PlotCurveItem([], [], pen=pg.mkPen(None))
            zero = pg.PlotCurveItem([], [], pen=pg.mkPen(None))
            self.plot_xmcd.addItem(top)
            self.plot_xmcd.addItem(zero)
            area = pg.FillBetweenItem(top, zero, brush=pg.mkBrush(*color))
            area.setZValue(-2)
            self.plot_xmcd.addItem(area)
            self._fill_items.append((top, zero))
        self.curve_xmcd = self.plot_xmcd.plot([], [], pen=pg.mkPen(foreground, width=2))
        self.split_line = pg.InfiniteLine(
            0.0, angle=90, movable=True,
            pen=pg.mkPen(SPLIT_COLOR, width=1.6, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(SPLIT_COLOR, width=3),
            label="L₃ | L₂", labelOpts={"position": 0.08, "color": SPLIT_COLOR},
        )
        self.split_line.setToolTip("Where the L₃ integral (p) ends: drag it")
        self.split_line.sigPositionChanged.connect(self._split_dragged)
        self.split_line.sigPositionChangeFinished.connect(self._drag_finished)
        self.plot_xmcd.addItem(self.split_line)
        self.box_xmcd = self._right_axis(self.plot_xmcd, "∫ XMCD dE")
        self.curve_cum_xmcd = pg.PlotCurveItem(
            [], [], pen=pg.mkPen(INTEGRAL_COLOR, width=1.6, style=Qt.PenStyle.DashLine)
        )
        self.box_xmcd.addItem(self.curve_cum_xmcd)
        self.mark_pq = pg.ScatterPlotItem([], [], symbol="o", size=8, brush=pg.mkBrush(INTEGRAL_COLOR), pen=None)
        self.box_xmcd.addItem(self.mark_pq)
        self.label_p = pg.TextItem("", color=INTEGRAL_COLOR, anchor=(1.08, -0.15))
        self.label_q = pg.TextItem("", color=INTEGRAL_COLOR, anchor=(1.0, -0.25))
        self.box_xmcd.addItem(self.label_p, ignoreBounds=True)
        self.box_xmcd.addItem(self.label_q, ignoreBounds=True)
        self.edge_labels = []
        for color in ("#b85c00", "#00795a"):
            label = pg.TextItem("", color=color, anchor=(0.5, 0.5))
            font = label.textItem.font()
            font.setBold(True)
            font.setPixelSize(15)
            label.setFont(font)
            self.plot_xmcd.addItem(label, ignoreBounds=True)
            self.edge_labels.append(label)
        xas, xmcd = self.plot_xas.getPlotItem(), self.plot_xmcd.getPlotItem()
        above = GraphLook(self, xas, legend=xas.legend)
        self.looks = [above, GraphLook(self, xmcd, shares_x=above)]
        splitter.addWidget(self.plot_xas)
        splitter.addWidget(self.plot_xmcd)
        splitter.setSizes([380, 320])
        side.addWidget(splitter, stretch=1)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        unit = " (μ<sub>B</sub>/atom)"
        self.tile_orbital = _Tile("Orbital m<sub>orb</sub>" + unit, "from q and r")
        self.tile_spin = _Tile(
            "Spin m<sub>spin</sub><sup>eff</sup>" + unit,
            "m<sub>s</sub> + 7⟨T<sub>z</sub>⟩: T<sub>z</sub> not separated",
        )
        self.tile_ratio = _Tile(
            "m<sub>orb</sub> / m<sub>spin</sub><sup>eff</sup>",
            "needs no n<sub>h</sub>, P<sub>c</sub> or angle",
        )
        self.tile_total = _Tile(
            "Total" + unit, "m<sub>orb</sub> + m<sub>spin</sub><sup>eff</sup>"
        )
        for tile in (self.tile_orbital, self.tile_spin, self.tile_ratio, self.tile_total):
            tiles.addWidget(tile, stretch=1)
        side.addLayout(tiles)
        self.lbl_summary = _hint()
        self.lbl_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side.addWidget(self.lbl_summary)
        self.lbl_remarks = wrap_without_widening(QLabel())
        set_label_role(self.lbl_remarks, "warning")
        self.lbl_remarks.setVisible(False)
        side.addWidget(self.lbl_remarks)
        return side

    def refresh_look(self) -> None:
        """Colours of the current appearance (light or dark), and the
        integrals' own colour on their axes."""
        for curve in (self.curve_mean, self.curve_xmcd):
            curve.setPen(pg.mkPen(tokens().plot_fg, width=2))
        self.plot_xas.getPlotItem().legend.setBrush(self._legend_brush())
        for plot in (self.plot_xas, self.plot_xmcd):
            axis = plot.getAxis("right")
            axis.setPen(pg.mkPen(INTEGRAL_COLOR))
            axis.setTextPen(pg.mkPen(INTEGRAL_COLOR))

    @staticmethod
    def _legend_brush():
        background = QColor(tokens().plot_bg)
        background.setAlpha(225)
        return pg.mkBrush(background)

    # ---------------------------------------------------------- preferences
    def _load_preferences(self) -> None:
        settings = app_settings()

        def number(key: str, default: float) -> float:
            try:
                return float(settings.value(SETTINGS_PREFIX + key, default))
            except (TypeError, ValueError):
                return default

        edge = str(settings.value(SETTINGS_PREFIX + "edge", "l23") or "l23")
        self._preferences = {
            "edge": edge if edge in sr.EDGES else "l23",
            "element": str(settings.value(SETTINGS_PREFIX + "element", "") or ""),
            "holes": number("holes", 1.0),
            "polarization": min(max(number("polarization", 1.0), 0.01), 1.0),
            "angle": min(max(number("angle", 0.0), 0.0), 89.0),
            "shape": str(settings.value(SETTINGS_PREFIX + "shape", "arctan") or "arctan"),
        }

    def _store_preferences(self) -> None:
        if self.settings is None:
            return
        settings = app_settings()
        for key, value in (
            ("edge", self.settings.edge),
            ("element", self.settings.element),
            ("holes", self.settings.holes),
            ("polarization", self.settings.polarization),
            ("angle", self.settings.angle),
            ("shape", self.settings.steps.shape),
        ):
            settings.setValue(SETTINGS_PREFIX + key, value)

    # --------------------------------------------------------------- sources
    def set_sources(
        self,
        entries: list[tuple[str, str]],
        w1: str | None,
        w2: str | None,
        regions: list[tuple[str, str]],
        region: str | None = None,
    ) -> None:
        """The datasets to choose from ((id, label)), the chosen w1 and w2,
        and the regions ((key, label)) with the chosen one."""
        for combo, chosen in ((self.cmb_w1, w1), (self.cmb_w2, w2)):
            with signals_blocked(combo):
                combo.clear()
                for item_id, label in entries:
                    combo.addItem(label, item_id)
                index = combo.findData(chosen) if chosen is not None else -1
                combo.setCurrentIndex(index)
        with signals_blocked(self.cmb_region):
            self.cmb_region.clear()
            for key, label in regions:
                self.cmb_region.addItem(label, key)
            if region is not None:
                self.cmb_region.setCurrentIndex(max(0, self.cmb_region.findData(region)))
            self.cmb_region.setEnabled(bool(regions))

    def source_entries(self) -> list[tuple[str, str]]:
        """The datasets listed for w1 and w2: (id, label)."""
        return [
            (str(self.cmb_w1.itemData(index)), self.cmb_w1.itemText(index))
            for index in range(self.cmb_w1.count())
        ]

    def source_ids(self) -> tuple[str | None, str | None]:
        first = self.cmb_w1.currentData()
        second = self.cmb_w2.currentData()
        return (
            None if first is None else str(first),
            None if second is None else str(second),
        )

    def region(self) -> str:
        """"roi", "image", or "area:<id>" for the area of a set shown."""
        member = self.set_bar.current_member()
        if member is not None:
            return f"area:{member}"
        return str(self.cmb_region.currentData() or "roi")

    def set_region_enabled(self, on: bool) -> None:
        """The region is for stacks: off when w1 and w2 are profiles, and
        while a set of areas gives it."""
        self._stacks_region = bool(on)
        in_set = self.set_bar.current_set() is not None
        self.cmb_region.setEnabled(bool(on) and not in_set and self.cmb_region.count() > 0)
        self.cmb_region.setToolTip(
            "The area of the set shown (the set bar)" if in_set
            else REGION_TIP if on else "Saved profiles are used as they are: no region"
        )

    def set_spectra(
        self,
        x,
        w1,
        w2,
        *,
        x_label: str = "Photon energy (eV)",
        names: tuple[str, str] = ("w1", "w2"),
        region_text: str = "",
        sources: dict | None = None,
        w2_x=None,
        paired=None,
    ) -> None:
        """Show two spectra (w2 on the x of w1 when it has its own,
        ``w2_x``; ``paired``: see :func:`sum_rules.common_grid`). The points stay where they are while they fit the new
        spectra; else they are found again."""
        try:
            w2_x = x if w2_x is None else w2_x
            xs, first, second = sr.common_grid(x, w1, w2_x, w2, paired)
        except ValueError as exc:
            self.clear_spectra(str(exc))
            return
        if xs.size < 8:
            self.clear_spectra("The spectra need at least eight energies.")
            return
        same_energies = np.array_equal(self._x, xs)
        self._x, self._w1, self._w2 = xs, first, second
        self._w2_measured = sr.as_measured(xs, w2_x, w2)
        unit_before = self._x_unit()
        self._x_label = str(x_label or "Photon energy (eV)")
        rescaled = self._settings_in_unit_of_axis(unit_before)
        self._names = (str(names[0]), str(names[1]))
        self._sources = dict(sources or {})
        of_w1, of_w2 = (one or name for one, name in zip(self.source_ids(), self._names))
        curves = {self.curve_w1: of_w1, self.curve_w2: of_w2}
        look = self.looks[0]
        look.curves_of({key: curves.get(curve, f"{of_w1} {of_w2}") for curve, key, _name in look.rows})
        self._show_heading()
        self.lbl_region.setText(region_text)
        self.lbl_region.setToolTip(region_text)
        self.plot_xmcd.setLabel("bottom", self._x_label)
        self._set_enabled(True)
        if self.settings is None:
            self.settings = self._initial_settings()
            if self.settings is None:
                return
            self._show_settings()
        elif not self._points_fit_spectra():
            # Another energy range: the edge and element it shows when it
            # shows another (with the element's n_h), and the points found
            # again; Undo brings back those set before.
            self._snapshot()
            self._guess_edge_into(self.settings)
            self._find_points_into(self.settings, keep_shape=True)
            self._line_kept = None
            if self.settings.line is not None:
                self.settings.line = self._line_region_found()
            self._show_settings()
        elif self.settings.line is not None and not self._line_fits(self.settings.line):
            # The points fit a scan that begins behind the pre-edge region.
            self._snapshot()
            self._keep_line_before(self.settings)
            self._show_settings()
        elif rescaled:
            self._show_settings()
        self.refresh()
        self._refresh_set_results()  # w1 or w2 may have other values now
        if not same_energies:  # else the graphs stay as they are (zoomed)
            self.plot_xas.enableAutoRange()
            self.plot_xmcd.enableAutoRange()

    def _settings_in_unit_of_axis(self, unit_before: str) -> bool:
        """After spectra in keV follow spectra in eV, or the other way round:
        the energies of the settings, and of those Undo and Redo bring back,
        go over to the new unit. As they were, no points were found (steps
        1.25 keV wide), or the steps came out 0.001 eV wide. Not when the
        points lie in the spectra as they are: then only the name of the unit
        was put right. Whether they did."""
        scale = unit_scale(unit_before, self._x_unit())
        if scale is None or scale == 1.0 or self.settings is None or self._points_fit_spectra():
            return False
        for settings in (self.settings, *self._undo, *self._redo):
            steps = settings.steps
            steps.pre, steps.post = scale * steps.pre, scale * steps.post
            steps.edges = tuple(scale * edge for edge in steps.edges)
            steps.width, steps.average = scale * steps.width, scale * steps.average
            if settings.split is not None:
                settings.split = scale * settings.split
            if settings.line is not None:
                settings.line = tuple(scale * value for value in settings.line)
        if self._line_kept is not None:
            self._line_kept = tuple(scale * value for value in self._line_kept)
        return True

    # ---------------------------------------------------------------- sets
    def set_sets(self, sets: list[SpectrumSet]) -> None:
        """The sets of areas to choose from (the main window: those on
        images of the size of w1 and w2)."""
        self.set_bar.set_sets(sets)
        self._refresh_set_results()

    def _set_changed(self, _spectrum_set: SpectrumSet | None) -> None:
        self.set_region_enabled(self._stacks_region)
        self._refresh_set_results()

    def run_set(self) -> int:
        """The sum rules of the window (its points and settings) on every
        area of the set; opens the table. Returns how many were made."""
        spectrum_set = self.set_bar.current_set()
        if spectrum_set is None or self.member_spectra is None or self.settings is None:
            return 0
        settings = self.settings
        made = 0
        if self._set_results_of != self.source_ids() or self._set_results_unit != self._x_unit():
            self._set_results, self._set_results_of = {}, self.source_ids()
            self._set_results_unit = self._x_unit()
        changed = self.watch_sources() if self.watch_sources is not None else None

        def analyse(item_id: str) -> None:
            nonlocal made
            name = spectrum_set.name_of(item_id)
            pixels = None
            try:
                spectra = self.member_spectra(item_id)
                pixels = spectra.get("pixels")
                (x1, y1), (x2, y2) = spectra["curves"]
                xs, first, second = sr.common_grid(x1, y1, x2, y2, spectra.get("paired"))
                result = sr.analyse(xs, first, second, settings)
                said = " ".join(sr.remarks(
                    xs, first, second, settings, result, self._ev_per_unit(), w2_measured=sr.as_measured(xs, x2, y2)
                ))
            except ValueError as exc:
                self._set_results[item_id] = (name, pixels, None, str(exc), changed)
                return
            self._set_results[item_id] = (name, pixels, result, said, changed)
            made += 1

        self.set_bar.set_busy(True)
        try:
            run_over_set(
                self, "Sum rules of the set",
                list(zip(spectrum_set.members, spectrum_set.names)), analyse,
            )
        finally:
            self.set_bar.set_busy(False)
        self.show_set_results()
        return made

    def set_results(self, exact: bool = False) -> tuple[list[str], list[tuple[str, list[str]]]]:
        """The sum rules of each area of the set: the header and (area,
        cells) of each; ``exact``: all digits."""
        spectrum_set = self.set_bar.current_set()
        results = self._set_results if self._set_results_of == self.source_ids() else {}
        # That of the energies then: the axes may be in keV by now.
        unit = self._set_results_unit if results else self._x_unit()
        header = [
            "Area", "Pixels", "Edge step", "m_orb (μB/atom)", "m_spin^eff (μB/atom)",
            "m_orb / m_spin^eff", "m_total (μB/atom)", f"p ({unit})", f"q ({unit})",
            f"r ({unit})", "Note",
        ]
        if spectrum_set is None:
            return header, []

        def number(value, digits: int = 4) -> str:
            if value is None or not np.isfinite(value):
                return ""
            value = float(value) + 0.0  # no "-0"
            return f"{value:.10g}" if exact else _fmt(value, digits)

        rows = []
        outdated = {watch: watch() for watch in {entry[4] for entry in results.values()} if watch is not None}
        for item_id, name in zip(spectrum_set.members, spectrum_set.names):
            entry = results.get(item_id)
            if entry is None:
                rows.append((item_id, [name] + [""] * 9 + ["not made"]))
                continue
            _name, pixels, result, error, watch = entry
            old = "w1 or w2 had other values or energies then" if outdated.get(watch) else ""
            cells = [name, "" if pixels is None else str(pixels)]
            if result is None:
                rows.append((item_id, cells + [""] * 8 + ["; ".join(filter(None, (error, old)))]))
                continue
            moments = result.moments
            cells += [
                number(result.jump),
                number(moments["orbital"]),
                number(moments["spin"]),
                number(moments["ratio"]),
                number(moments["total"]),
                number(result.p),
                number(result.q),
                number(result.r),
                "; ".join(filter(None, (self._swap_hint(moments) and "check w1/w2", error, old))),
            ]
            rows.append((item_id, cells))
        return header, rows

    def show_set_results(self) -> None:
        """The table of the sum rules of the set (one window, kept
        current)."""
        if self.set_bar.current_set() is None:
            return
        window = self._set_results_window
        if window is None:
            window = SetResultsWindow(
                "Sum rules of the set",
                self.set_results,
                note="Each area with the points and settings the window had at "
                "Sum rules of all. Double-click a row to show that area.",
                file_name="set_sum_rules.csv",
                parent=self,
            )
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.member_requested.connect(self.set_bar.show_item)
            window.closed.connect(self._set_results_closed)
            self._set_results_window = window
        self._refresh_set_results()
        window.show()
        window.raise_()
        window.activateWindow()

    def _set_results_closed(self, window) -> None:
        if self._set_results_window is window:
            self._set_results_window = None

    def _refresh_set_results(self) -> None:
        window = self._set_results_window
        if window is None:
            return
        spectrum_set = self.set_bar.current_set()
        window.set_title(
            f"Sum rules of the set — {spectrum_set.name}" if spectrum_set is not None
            else "Sum rules of the set — no set chosen"
        )
        window.current = self.set_bar.current_member()
        window.refresh()

    def can_make_maps(self) -> bool:
        """Maps need the sum rules' result and two energy stacks as w1 and
        w2 (not saved profiles)."""
        return (
            self.result is not None
            and self.settings is not None
            and all(
                isinstance(self._sources.get(variable), dict)
                and self._sources[variable].get("kind") == "stack"
                for variable in ("w1", "w2")
            )
        )

    def spectra(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The energies, w1 and w2 as shown (before the match)."""
        return self._x.copy(), self._w1.copy(), self._w2.copy()

    def region_record(self) -> dict | None:
        """The region the spectra are the mean of, for a record."""
        region = self._sources.get("region")
        return dict(region) if isinstance(region, dict) else None

    def _update_maps_button(self) -> None:
        self.btn_maps.setEnabled(self.can_make_maps())

    def clear_spectra(self, message: str) -> None:
        self._x = np.zeros(0)
        self._w1 = np.zeros(0)
        self._w2 = np.zeros(0)
        self._w2_measured = None
        self.result = None
        self.lbl_heading.setText("No spectra")
        self.lbl_region.setText("")
        self._set_enabled(False)
        self._clear_graphs()
        self._show_message(message)
        self._refresh_set_results()

    def has_spectra(self) -> bool:
        return self._x.size >= 8

    def _points_fit_spectra(self) -> bool:
        if self.settings is None or not self.has_spectra():
            return False
        points = self.settings.steps.points()
        return bool(np.all(within(np.array([points[0], points[-1]]), float(self._x[0]), float(self._x[-1]))))

    def _set_enabled(self, on: bool) -> None:
        for group in self._groups[1:]:
            group.setEnabled(on)
        for button in (self.btn_find_points, self.btn_copy, self.btn_export, self.btn_save):
            button.setEnabled(on)
        self._update_maps_button()
        for handle in self.handles:
            handle.setVisible(on)
        self.split_line.setVisible(on)
        self.chk_line.setEnabled(on)
        self.line_row.setEnabled(on)
        self.line_region.setVisible(on and self.settings is not None and self.settings.line is not None)

    # ------------------------------------------------------------- settings
    def _initial_settings(self) -> sr.SumRuleSettings | None:
        """The settings for the first spectra: the edge and element the
        energy range shows (else the last ones used), n_h of the element
        (the last value when it is the same element), P_c and θ as last
        time, the points found in the XAS."""
        prefs = self._preferences
        edge = prefs["edge"]
        element = prefs["element"] if prefs["element"] in sr.ELEMENTS[edge] else ""
        holes = prefs["holes"]
        # The edges are known in eV: energies in keV are told none.
        guess = xe.guess_edges(self._x * self._ev_per_unit(), 0.5 * (self._w1 + self._w2))
        self._guessed = (guess.edge_set, guess.symbol)
        if guess.edge_set in sr.EDGES and guess.symbol in sr.ELEMENTS[guess.edge_set]:
            if guess.symbol != element:
                presets = sr.hole_presets(guess.symbol)
                holes = presets[0][1] if presets else holes
            edge, element = guess.edge_set, guess.symbol
        settings = sr.SumRuleSettings(
            steps=xe.EdgeSteps(
                pre=float(self._x[0]), edges=(float(self._x[0]), float(self._x[-1])),
                post=float(self._x[-1]), edge_set=sr.EDGES[edge]["edge_set"],
                ratio=xe.EDGE_SETS[sr.EDGES[edge]["edge_set"]]["ratio"],
                shape=prefs["shape"] if prefs["shape"] in xe.STEP_SHAPES else "arctan",
            ),
            edge=edge,
            element=element,
            holes=holes,
            polarization=prefs["polarization"],
            angle=prefs["angle"],
        )
        self._find_points_into(settings, keep_shape=False)
        return settings

    def _guess_edge_into(self, settings: sr.SumRuleSettings) -> None:
        """The edge and element the spectra show, with the element's first
        n_h, when they show another element than the spectra before them and
        than ``settings`` (else it is left as it is: an edge, element or n_h
        the user chose stays)."""
        # The edges are known in eV: energies in keV are told none.
        guess = xe.guess_edges(self._x * self._ev_per_unit(), 0.5 * (self._w1 + self._w2))
        guessed, self._guessed = self._guessed, (guess.edge_set, guess.symbol)
        if guessed == self._guessed:
            return
        if guess.edge_set not in sr.EDGES or guess.symbol not in sr.ELEMENTS[guess.edge_set]:
            return
        if (guess.edge_set, guess.symbol) == (settings.edge, settings.element):
            return
        settings.edge, settings.element = guess.edge_set, guess.symbol
        edge_set = sr.EDGES[settings.edge]["edge_set"]
        if settings.steps.edge_set != edge_set:
            settings.steps.edge_set = edge_set
            settings.steps.ratio = xe.EDGE_SETS[edge_set]["ratio"]
        presets = sr.hole_presets(guess.symbol)
        if presets:
            settings.holes = presets[0][1]

    def _splitting(self, settings: sr.SumRuleSettings) -> float | None:
        """How far apart the two edges of the element are, in the unit of the
        axis: the table has it in eV, and 13.1 on an axis in keV told no two
        white lines apart (a line before L₃ was taken for it, L₃ for L₂)."""
        guide = sr.edge_guide(settings.element, settings.edge)
        return None if guide is None else guide[1] / self._ev_per_unit()

    def _find_points_into(self, settings: sr.SumRuleSettings, *, keep_shape: bool) -> bool:
        """Place the points of ``settings`` from the XAS; False (and the
        reason shown) when they cannot be found."""
        if not self.has_spectra():
            return False
        mean = 0.5 * (self._w1 + self._w2)
        steps = settings.steps
        try:
            found = xe.find_edge_points(
                self._x, mean,
                edge_set=sr.EDGES[settings.edge]["edge_set"],
                splitting=self._splitting(settings),
                shape=steps.shape,
                width=steps.width if keep_shape else None,
                average=steps.average if keep_shape else None,
                ratio=steps.ratio if keep_shape else None,
            )
        except ValueError as exc:
            self.error = str(exc)
            self._show_message(str(exc))
            return False
        settings.steps = found.steps
        settings.split = None
        return True

    def _show_settings(self) -> None:
        """Put the settings into the widgets (without signals)."""
        settings = self.settings
        if settings is None:
            return
        widgets = (
            self.cmb_edge, self.cmb_element, self.spin_holes, self.chk_match,
            self.chk_line, self.spin_line_low, self.spin_line_high,
            self.chk_swap, self.spin_split, self.chk_split_auto,
            self.spin_polarization, self.spin_angle, self.spin_spin_correction,
        )
        with signals_blocked(*widgets):
            self.cmb_edge.setCurrentIndex(max(0, self.cmb_edge.findData(settings.edge)))
            self._fill_elements()
            self.cmb_element.setCurrentIndex(max(0, self.cmb_element.findData(settings.element)))
            self.spin_holes.setValue(settings.holes)
            self.chk_match.setChecked(settings.match)
            self.chk_swap.setChecked(settings.swap)
            self.chk_line.setChecked(settings.line is not None)
            self.line_row.setVisible(settings.line is not None)
            step = xe.median_step(self._x) if self.has_spectra() else 0.1
            for spin, value in zip((self.spin_line_low, self.spin_line_high), settings.line or (0.0, 0.0)):
                spin.setSingleStep(step)
                spin.setValue(value)
            self.steps_editor.set_steps(settings.steps, x_step=step)
            self.spin_split.setSingleStep(step)
            self.chk_split_auto.setChecked(settings.split is None)
            self.spin_split.setEnabled(settings.split is not None)
            if settings.split is not None:
                self.spin_split.setValue(settings.split)
            self.spin_polarization.setValue(settings.polarization)
            self.spin_angle.setValue(settings.angle)
            self.spin_spin_correction.setValue(settings.spin_correction)
        names = xe.EDGE_SETS[sr.EDGES[settings.edge]["edge_set"]]["names"]
        self.lbl_split.setText(f"{names[0]} | {names[1]} split")
        for index, name in ((1, names[0]), (2, names[1])):
            self.handles[index].setLabel(name, label_options("edge"))
        self.split_line.label.setFormat(f"{names[0]} | {names[1]}")
        self.tile_spin.note.setText(
            f"m<sub>s</sub> + {sr.EDGES[settings.edge]['dipole'].replace('T_z', 'T<sub>z</sub>')}"
            ": T<sub>z</sub> not separated"
        )
        self.lbl_cos.setText(f"cos θ = {math.cos(math.radians(settings.angle)):.3f}")
        self._update_holes_hint()

    def _fill_elements(self) -> None:
        edge = str(self.cmb_edge.currentData() or "l23")
        current = self.cmb_element.currentData()
        with signals_blocked(self.cmb_element):
            self.cmb_element.clear()
            self.cmb_element.addItem("—", "")
            for symbol in sr.ELEMENTS[edge]:
                self.cmb_element.addItem(symbol, symbol)
            self.cmb_element.setCurrentIndex(max(0, self.cmb_element.findData(current)))

    def _fill_holes_menu(self) -> None:
        self.holes_menu.clear()
        symbol = self.settings.element if self.settings is not None else ""
        presets = sr.hole_presets(symbol) if symbol else []
        if not presets:
            action = self.holes_menu.addAction("Choose an element for its presets")
            action.setEnabled(False)
            return
        for label, holes in presets:
            self.holes_menu.addAction(
                label, lambda checked=False, v=holes: self.set_holes(v)
            )

    def _update_holes_hint(self) -> None:
        if self.settings is None:
            self.lbl_holes.setText("")
            return
        symbol = self.settings.element
        preset = next(
            (
                label for label, holes in (sr.hole_presets(symbol) if symbol else [])
                if abs(holes - float(self.settings.holes)) < 1e-9
            ),
            "",
        )
        if preset:
            # "Fe metal: 3.39 (Chen et al. 1995)" -> "Fe metal", in full as the tooltip
            self.lbl_holes.setText(preset.split(":")[0])
            self.lbl_holes.setToolTip(preset)
            return
        shell = sr.EDGES[self.settings.edge]["shell"]
        full = sr.EDGES[self.settings.edge]["full"]
        self.lbl_holes.setText(f"{shell}ⁿ ions: {full} − n (▾)")
        self.lbl_holes.setToolTip(
            f"The holes in the {shell} shell: {full} − n for a {shell}ⁿ ion; "
            "the menu ▾ has the metal and the usual ions of the element"
        )

    def _snapshot(self) -> None:
        if self.settings is None:
            return
        self._undo.append(self.settings.copy())
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._update_history_buttons()

    def _update_history_buttons(self) -> None:
        self.btn_undo.setEnabled(bool(self._undo))
        self.btn_redo.setEnabled(bool(self._redo))

    def can_undo(self) -> bool:
        return bool(self._undo) and self.settings is not None

    def can_redo(self) -> bool:
        return bool(self._redo) and self.settings is not None

    def undo(self) -> None:
        if not self._undo or self.settings is None:
            return
        self._redo.append(self.settings.copy())
        self.settings = self._undo.pop()
        self._after_history()

    def redo(self) -> None:
        if not self._redo or self.settings is None:
            return
        self._undo.append(self.settings.copy())
        self.settings = self._redo.pop()
        self._after_history()

    def _after_history(self) -> None:
        self._show_settings()
        self._update_history_buttons()
        self.refresh()

    def _changed(self, *, show: bool = False) -> None:
        if show:
            self._show_settings()
        self._store_preferences()
        self._refresh_timer.start()

    def _set_flag(self, name: str, on: bool) -> None:
        if self.settings is None or getattr(self.settings, name) == bool(on):
            return
        self._snapshot()
        setattr(self.settings, name, bool(on))
        self._changed()

    # ------------------------------------------------------ the pre-edge line
    def set_line(self, on) -> None:
        """Take a straight line through a pre-edge region off both spectra:
        ``on`` True (the region it had, or the one athina finds), a region
        (low, high), or False."""
        if self.settings is None:
            return
        region = None
        if isinstance(on, (tuple, list)):
            # Inside the spectrum and before the first edge, as the points
            # are kept between their neighbours.
            step = xe.median_step(self._x)
            most = float(self.settings.steps.edges[0]) - step
            low, high = (min(max(float(value), float(self._x[0])), most) for value in sorted(on))
            region = tuple(sorted((max(float(self._x[0]), min(low, high - 2.0 * step)), high)))
        elif on:
            region = self._line_kept if self._line_fits(self._line_kept) else self._line_region_found()
        if region == self.settings.line:
            self._show_settings()  # its boxes and its place on the graph
            self._place_handles()
            return
        if not self._dragging or self._drag_undo:
            self._snapshot()
            self._drag_undo = False
        self._line_kept = region or self.settings.line
        self.settings.line = region
        self._changed(show=True)

    def _line_region_found(self, steps: xe.EdgeSteps | None = None) -> tuple[float, float]:
        return sr.line_region(self._x, steps or self.settings.steps, self._ev_per_unit())

    def _line_fits(self, region, steps: xe.EdgeSteps | None = None) -> bool:
        """Whether a line can go through ``region``: three energies in it,
        and the first edge behind it."""
        if region is None or region[1] >= (steps or self.settings.steps).edges[0]:
            return False
        return int(np.count_nonzero((self._x >= region[0] - 1e-9) & (self._x <= region[1] + 1e-9))) >= 3

    def _keep_line_before(self, settings: sr.SumRuleSettings) -> None:
        """The pre-edge region found again when the points of ``settings``
        were, and it no longer lies before the edge."""
        if settings.line is not None and not self._line_fits(settings.line, settings.steps):
            settings.line = self._line_region_found(settings.steps)

    def _line_typed(self, end: int, value: float) -> None:
        if self.settings is not None and self.settings.line is not None:
            ends = list(self.settings.line)
            ends[end] = float(value)
            self.set_line(tuple(ends))

    def _line_dragged(self, *_args) -> None:
        if self._placing or self.settings is None:
            return
        if not self._dragging:
            self._dragging = True
            self._drag_undo = True
        self.set_line(self.line_region.getRegion())

    def _set_number(self, name: str, value: float) -> None:
        if self.settings is None or float(getattr(self.settings, name)) == float(value):
            return
        self._snapshot()
        setattr(self.settings, name, float(value))
        if name == "holes":
            self._update_holes_hint()
        if name == "angle":
            self.lbl_cos.setText(f"cos θ = {math.cos(math.radians(float(value))):.3f}")
        self._changed()

    def _set_step_value(self, name: str, value) -> None:
        # The edge set follows the Edge box (L₂,₃ or M₄,₅).
        if name == "edge_set" or self.settings is None or getattr(self.settings.steps, name) == value:
            return
        self._snapshot()
        setattr(self.settings.steps, name, value)
        self._changed()

    def set_holes(self, holes: float) -> None:
        if self.settings is None:
            return
        if float(self.settings.holes) != float(holes):
            self._snapshot()
            self.settings.holes = float(holes)
        with signals_blocked(self.spin_holes):
            self.spin_holes.setValue(float(holes))
        self._update_holes_hint()
        self._changed()

    def set_edge(self, edge: str) -> None:
        if self.settings is None or edge not in sr.EDGES or edge == self.settings.edge:
            return
        self._snapshot()
        self.settings.edge = edge
        edge_set = sr.EDGES[edge]["edge_set"]
        self.settings.steps.edge_set = edge_set
        self.settings.steps.ratio = xe.EDGE_SETS[edge_set]["ratio"]
        if self.settings.element not in sr.ELEMENTS[edge]:
            self.settings.element = ""
        self._changed(show=True)

    def set_element(self, symbol: str) -> None:
        if self.settings is None or symbol == self.settings.element:
            return
        self._snapshot()
        self.settings.element = symbol
        presets = sr.hole_presets(symbol) if symbol else []
        if presets:
            self.settings.holes = presets[0][1]
        self._changed(show=True)

    def set_point(self, index: int, value: float) -> None:
        """Move point ``index`` (0 pre-edge, 1 and 2 the edges, 3 post-edge)
        to ``value``, kept between its neighbours."""
        if self.settings is None or not self.has_spectra():
            return
        steps = self.settings.steps
        points = steps.points()
        if not 0 <= index < len(points):
            return
        gap = xe.median_step(self._x) / 2.0
        low = float(self._x[0]) if index == 0 else points[index - 1] + gap
        if index == 1 and self.settings.line is not None:  # behind the pre-edge region
            low = max(low, self.settings.line[1] + gap)
        high = float(self._x[-1]) if index == len(points) - 1 else points[index + 1] - gap
        value = float(min(max(float(value), low), high))
        spin = self.steps_editor.spin_for(index)
        if spin.value() != value:  # also when the point stays at its limit
            with signals_blocked(spin):
                spin.setValue(value)
        if value == points[index]:
            self._place_handles()
            return
        if not self._dragging or self._drag_undo:
            self._snapshot()
            self._drag_undo = False
        points[index] = value
        steps.pre, steps.post = points[0], points[-1]
        steps.edges = tuple(points[1:-1])
        self._changed()

    def set_split(self, value: float | None) -> None:
        if self.settings is None:
            return
        value = None if value is None else float(value)
        if value == self.settings.split:
            return
        if not self._dragging or self._drag_undo:
            self._snapshot()
            self._drag_undo = False
        self.settings.split = value
        for widget, state in ((self.chk_split_auto, value is None),):
            with signals_blocked(widget):
                widget.setChecked(state)
        self.spin_split.setEnabled(value is not None)
        if value is not None and self.spin_split.value() != value:
            with signals_blocked(self.spin_split):
                self.spin_split.setValue(value)
        self._changed()

    def _split_auto_toggled(self, on: bool) -> None:
        if on:
            self.set_split(None)
            return
        current = self.result.split if self.result is not None else None
        if current is None and self.settings is not None and self.has_spectra():
            # No result yet: where Auto would put it, between the edges.
            steps = self.settings.steps
            current = xe.white_line_split(self._x, 0.5 * (self._w1 + self._w2), steps)
            if current is None and len(steps.edges) >= 2:
                current = 0.5 * (float(steps.edges[0]) + float(steps.edges[1]))
        self.set_split(self.spin_split.value() if current is None else current)

    def find_points(self) -> None:
        """Place all four points from the XAS again (keeping the shape,
        width, ratio and averaging of the steps)."""
        if self.settings is None or not self.has_spectra():
            return
        work = self.settings.copy()
        if not self._find_points_into(work, keep_shape=True):
            return
        self._keep_line_before(work)
        old = self.settings
        if (work.steps.points(), work.split, work.line) == (old.steps.points(), old.split, old.line):
            return  # they lie there already: nothing for Undo
        self._snapshot()
        self.settings = work
        self._changed(show=True)

    def find_inflection_points(self) -> None:
        """The edge points on the inflection points of the rising edges,
        between the pre- and post-edge points as they are."""
        if self.settings is None or not self.has_spectra():
            return
        steps = self.settings.steps
        try:
            edges = xe.inflection_edges(
                self._x, 0.5 * (self._w1 + self._w2), steps,
                splitting=self._splitting(self.settings),
            )
        except ValueError as exc:
            self._show_message(str(exc))
            return
        if edges == steps.edges:
            return  # they lie there already: nothing for Undo
        self._snapshot()
        steps.edges = edges
        self._keep_line_before(self.settings)
        self._changed(show=True)

    # -------------------------------------------------------------- drawing
    def _show_heading(self) -> None:
        """Which spectrum less which the XMCD is: with Swap the other way
        round (the heading stayed w1 − w2)."""
        swapped = self.settings is not None and self.settings.swap
        first, second = reversed(self._names) if swapped else self._names
        self.lbl_heading.setText(f"{first} − {second}")
        self.lbl_heading.setToolTip(self.lbl_heading.text())

    def refresh(self) -> None:
        """Compute the sum rules and draw them."""
        self._refresh_timer.stop()
        if self.settings is None or not self.has_spectra():
            return
        self._show_heading()
        try:
            self.result = sr.analyse(self._x, self._w1, self._w2, self.settings)
            self.error = ""
        except ValueError as exc:
            self.result = None
            self.error = str(exc)
        self._update_maps_button()
        if self.result is None:
            self._draw_raw()
            self._show_message(self.error)
            return
        self.stable = sr.stability(
            self._x, self._w1, self._w2, self.settings, STABILITY_SHIFT / self._ev_per_unit()
        )
        self.without_line = None
        if self.settings.line is not None:
            try:
                self.without_line = sr.analyse(
                    self._x, self._w1, self._w2, replace(self.settings, line=None)
                ).moments
            except ValueError:
                pass
        self.uncertainty = sr.noise_uncertainty(
            self._x, self._w1, self._w2, self.settings, w2_measured=self._w2_measured
        )
        self.remarks = sr.remarks(
            self._x, self._w1, self._w2, self.settings, self.result, self._ev_per_unit(), w2_measured=self._w2_measured
        )
        self._draw()
        self._show_results()

    def _normalized(self, values) -> np.ndarray:
        result = self.result
        return (np.asarray(values, dtype=np.float64) - result.levels[0]) / result.jump

    def _draw_raw(self) -> None:
        """The spectra as they are, when the sum rules cannot be computed."""
        self.curve_w1.setData(self._x, self._w1)
        self.curve_w2.setData(self._x, self._w2)
        self.curve_mean.setData(self._x, 0.5 * (self._w1 + self._w2))
        for item in (
            self.curve_steps, self._fill_top, self._fill_bottom, self.curve_xmcd,
            self.curve_cum_r, self.curve_cum_xmcd,
        ):
            item.setData([], [])
        for top, zero in self._fill_items:
            top.setData([], [])
            zero.setData([], [])
        for item in (self.mark_r, self.mark_pq):
            item.setData([], [])
        for label in (self.label_r, self.label_p, self.label_q, *self.edge_labels):
            label.setText("")
        self.plot_xas.setLabel("left", "XAS")
        self._place_handles()

    def _clear_graphs(self) -> None:
        for item in (
            self.curve_w1, self.curve_w2, self.curve_mean, self.curve_steps,
            self._fill_top, self._fill_bottom, self.curve_xmcd, self.curve_cum_r,
            self.curve_cum_xmcd,
        ):
            item.setData([], [])
        for top, zero in self._fill_items:
            top.setData([], [])
            zero.setData([], [])
        for item in (self.mark_r, self.mark_pq):
            item.setData([], [])
        for label in (self.label_r, self.label_p, self.label_q, *self.edge_labels):
            label.setText("")
        for tile in (self.tile_orbital, self.tile_spin, self.tile_ratio, self.tile_total):
            tile.set_value("—")

    def _draw(self) -> None:
        result = self.result
        settings = self.settings
        x = result.x
        self.plot_xas.setLabel("left", "XAS (edge step = 1)")
        self.curve_w1.setData(x, self._normalized(result.plus))
        self.curve_w2.setData(x, self._normalized(result.minus))
        mean = self._normalized(result.mean)
        steps = self._normalized(result.background)
        self.curve_mean.setData(x, mean)
        self.curve_steps.setData(x, steps)
        inside = (x >= settings.steps.pre) & (x <= settings.steps.post)
        self._fill_top.setData(x[inside], mean[inside])
        self._fill_bottom.setData(x[inside], steps[inside])
        self.curve_cum_r.setData(result.xs, result.cumulative_xas)
        self.mark_r.setData([result.xs[-1]], [result.r])
        self.label_r.setText(f"r = {_fmt(result.r)}")
        self.label_r.setPos(float(result.xs[-1]), result.r)
        self._fit_right_box(self.box_r, result.cumulative_xas, low_margin=0.03, high_margin=0.6)

        xmcd_full = (result.plus - result.minus) / result.jump
        self.curve_xmcd.setData(x, xmcd_full)
        xs = result.xs
        for (top, zero), (low, high) in zip(
            self._fill_items,
            ((settings.steps.pre, result.split), (result.split, settings.steps.post)),
        ):
            keep = (xs >= low) & (xs <= high)
            top.setData(xs[keep], result.xmcd[keep])
            zero.setData(xs[keep], np.zeros(int(np.count_nonzero(keep))))
        # (With p, which lies on it, where the split is between two energies.)
        at = int(np.searchsorted(xs, result.split))
        self.curve_cum_xmcd.setData(np.insert(xs, at, result.split), np.insert(result.cumulative_xmcd, at, result.p))
        self.mark_pq.setData([result.split, float(xs[-1])], [result.p, result.q])
        self.label_p.setText(f"p = {_fmt(result.p)}")
        self.label_p.setPos(result.split, result.p)
        self.label_q.setText(f"q = {_fmt(result.q)}")
        self.label_q.setPos(float(xs[-1]), result.q)
        self._fit_right_box(self.box_xmcd, result.cumulative_xmcd, low_margin=0.35, high_margin=0.35)
        names = xe.EDGE_SETS[sr.EDGES[settings.edge]["edge_set"]]["names"]
        for label, name, (low, high) in zip(
            self.edge_labels, names,
            ((settings.steps.pre, result.split), (result.split, settings.steps.post)),
        ):
            keep = (xs >= low) & (xs <= high)
            if not np.any(keep):
                label.setText("")
                continue
            values = result.xmcd[keep]
            index = int(np.argmax(np.abs(values)))
            label.setText(name)
            label.setPos(float(xs[keep][index]), 0.45 * float(values[index]))
        self._placing = True
        try:
            self.split_line.setValue(result.split)
        finally:
            self._placing = False
        if settings.split is None:
            with signals_blocked(self.spin_split):
                self.spin_split.setValue(result.split)
        self._place_handles()

    @staticmethod
    def _fit_right_box(box: pg.ViewBox, values, *, low_margin: float, high_margin: float) -> None:
        values = np.asarray(values, dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        low = min(float(finite.min()), 0.0)
        high = max(float(finite.max()), 0.0)
        span = (high - low) or 1.0
        box.setYRange(low - low_margin * span, high + high_margin * span, padding=0)

    def _place_handles(self) -> None:
        if self.settings is None or not self.has_spectra():
            return
        points = self.settings.steps.points()
        if self.result is not None:
            ys = [0.0]
            steps = self._normalized(self.result.background)
            ys += [float(np.interp(e, self.result.x, steps)) for e in points[1:-1]]
            ys.append(1.0)
        else:
            mean = 0.5 * (self._w1 + self._w2)
            ys = [float(np.interp(p, self._x, mean)) for p in points]
        self._placing = True
        try:
            self.line_region.setVisible(self.settings.line is not None)
            if self.settings.line is not None:
                with signals_blocked(self.line_region):  # (it says "finished" too: the end of a drag)
                    self.line_region.setRegion(self.settings.line)
            for handle, x, y in zip(self.handles, points, ys):
                handle.setPos(x, y)
        finally:
            self._placing = False

    def _handle_moved(self, index: int, handle) -> None:
        if self._placing:
            return
        if not self._dragging:
            # One undo step for the whole drag, when it changes something.
            self._dragging = True
            self._drag_undo = True
        self.set_point(index, float(handle.pos().x()))

    def _split_dragged(self) -> None:
        if self._placing:
            return
        if not self._dragging:
            self._dragging = True
            self._drag_undo = True
        self.set_split(float(self.split_line.value()))

    def _drag_finished(self, *_args) -> None:
        self._dragging = False
        self._drag_undo = False
        self.refresh()

    def _show_results(self) -> None:
        result = self.result
        moments = result.moments
        errors = self.uncertainty or {}
        for tile, name in (
            (self.tile_orbital, "orbital"), (self.tile_spin, "spin"),
            (self.tile_ratio, "ratio"), (self.tile_total, "total"),
        ):
            tile.set_value(_with_error(moments[name], errors.get(name)))
        parts = [
            f"p = {_fmt(result.p)}, q = {_fmt(result.q)}, r = {_fmt(result.r)} "
            "(edge step = 1)"
        ]
        if self.uncertainty is not None:
            sigma = self.uncertainty["sigma"]
            parts.append(
                f"± from the point-to-point noise only (σ ≈ {_fmt(sigma[0], 2)}, {_fmt(sigma[1], 2)})"
            )
        if self.stable is not None:
            parts.append(
                f"post-edge point {self.stable['side']} {_fmt(self.stable['shift'], 3)} {self._x_unit()}: "
                f"m<sub>orb</sub> ± {_fmt(self.stable['orbital'], 2)}, "
                f"m<sub>spin</sub> ± {_fmt(self.stable['spin'], 2)}"
            )
        if self.without_line is not None:
            parts.append(
                f"without the line: m<sub>orb</sub> {_fmt(self.without_line['orbital'], 3)}, "
                f"m<sub>spin</sub> {_fmt(self.without_line['spin'], 3)}"
            )
        hint = self._swap_hint(moments)
        if hint:
            parts.append(hint)
        self.lbl_summary.setText(" · ".join(parts))
        self._show_remarks(self.remarks)
        self.steps_editor.set_notes(
            [f"level {_fmt(result.levels[0])}", "step centre", "step centre",
             f"level {_fmt(result.levels[1])}"]
        )

    def _swap_hint(self, moments: dict) -> str:
        """A word on w1 and w2 when the signs say they may be the other way
        round: a negative spin moment, or for Ce–Sm (whose spin moment is
        opposite their orbital moment) a negative orbital moment."""
        element = self.settings.element if self.settings is not None else ""
        if element in sr.OPPOSITE_SPIN_ELEMENTS:
            if moments["orbital"] < 0:
                return (
                    "a negative orbital moment: are w1 and w2 the other way "
                    f"round (Swap)? (For {element} the spin moment is opposite "
                    "the orbital moment.)"
                )
            return ""
        if moments["spin"] < 0:
            return "a negative spin moment: are w1 and w2 the other way round (Swap)?"
        return ""

    def _show_remarks(self, said: list[str]) -> None:
        self.lbl_remarks.setText(" ".join(said))
        self.lbl_remarks.setVisible(bool(said))

    def _show_message(self, text: str) -> None:
        for tile in (self.tile_orbital, self.tile_spin, self.tile_ratio, self.tile_total):
            tile.set_value("—")
        self.lbl_summary.setText(text)
        self._show_remarks([])

    # --------------------------------------------------------------- output
    def results_rows(self) -> list[list[str]]:
        """[name, value, ± from the noise, unit]: the moments, the integrals
        and the settings."""
        if self.result is None or self.settings is None:
            return []
        result, settings = self.result, self.settings
        moments = result.moments
        errors = self.uncertainty or {}
        names = xe.EDGE_SETS[sr.EDGES[settings.edge]["edge_set"]]["names"]
        unit = self._x_unit()

        def error(name: str) -> str:
            return _fmt(errors[name], 3) if name in errors else ""

        rows = [
            ["Quantity", "Value", "± (noise)", "Unit"],
            ["m_orb", _fmt(moments["orbital"], 6), error("orbital"), "μB/atom"],
            ["m_spin_eff", _fmt(moments["spin"], 6), error("spin"), "μB/atom"],
            ["m_orb / m_spin_eff", _fmt(moments["ratio"], 6), error("ratio"), ""],
            ["m_total", _fmt(moments["total"], 6), error("total"), "μB/atom"],
            ["p", _fmt(result.p, 6), error("p"), f"{unit} (edge step = 1)"],
            ["q", _fmt(result.q, 6), error("q"), f"{unit} (edge step = 1)"],
            ["r", _fmt(result.r, 6), error("r"), f"{unit} (edge step = 1)"],
        ]
        settings_rows = [
            ["edge", sr.EDGES[settings.edge]["label"], ""],
            ["element", settings.element or "—", ""],
            ["n_h", _fmt(settings.holes, 6), ""],
            ["P_c", _fmt(settings.polarization, 6), ""],
            ["angle", _fmt(settings.angle, 6), "deg"],
            ["spin correction", _fmt(settings.spin_correction, 6), ""],
            ["pre-edge", _fmt(settings.steps.pre, 8), unit],
            [names[0], _fmt(settings.steps.edges[0], 8), unit],
            [names[1], _fmt(settings.steps.edges[1], 8), unit],
            ["post-edge", _fmt(settings.steps.post, 8), unit],
            [f"{names[0]} | {names[1]} split", _fmt(result.split, 8), unit],
            ["step shape", settings.steps.shape, ""],
            ["step width", _fmt(settings.steps.width, 6), unit],
            [f"{names[0]} : {names[1]}", _fmt(settings.steps.ratio, 6), ""],
            ["average ±", _fmt(settings.steps.average, 6), unit],
            ["match w2 to w1", "yes" if settings.match else "no", ""],
            ["swap w1 and w2", "yes" if settings.swap else "no", ""],
            *(
                [["line subtracted, pre-edge region", " – ".join(_fmt(v, 8) for v in settings.line), unit]]
                if settings.line is not None else []
            ),
            ["w1", self._names[0], ""],
            ["w2", self._names[1], ""],
        ]
        if self.uncertainty is not None:
            sigma = self.uncertainty["sigma"]
            settings_rows.append(["noise σ of w1, w2", f"{_fmt(sigma[0])}, {_fmt(sigma[1])}", ""])
            settings_rows.append(
                ["± (noise)", "point-to-point noise only, no slow changes of the light", ""]
            )
        if self.stable is not None:
            settings_rows.append(
                [f"post-edge {self.stable['side']} {_fmt(self.stable['shift'], 3)}: m_orb, m_spin_eff change",
                 f"{_fmt(self.stable['orbital'], 3)}, {_fmt(self.stable['spin'], 3)}", "μB/atom"]
            )
        settings_rows += [["remark", text, ""] for text in self.remarks]
        rows += [[name, value, "", row_unit] for name, value, row_unit in settings_rows]
        return rows

    def _ev_per_unit(self) -> float:
        """eV in one unit of the energy axis: 1000 in keV, 0.001 in meV (the
        edges of the guess and the stability shift are in eV)."""
        return ev_in(self._x_unit()) or 1.0

    def _x_unit(self) -> str:
        label = self._x_label
        if "(" in label and label.endswith(")"):
            return label[label.rfind("(") + 1 : -1]
        return "eV"

    def _finish_refresh(self) -> None:
        """Compute a change made just before now: its result is saved."""
        if self._refresh_timer.isActive():
            self.refresh()

    def copy_results(self) -> None:
        self._finish_refresh()
        rows = self.results_rows()
        if rows:
            QApplication.clipboard().setText("\n".join("\t".join(row) for row in rows))

    def _export_clicked(self) -> None:
        if self.result is None:
            return
        save_csv(self, "Export sum rules", f"{self._names[0]}_sum_rules", self.export_csv)

    def export_csv(self, path: str) -> None:
        """The results as # lines, then the spectra (edge step = 1), the
        steps, the XMCD and the two integrals (empty outside the points)."""
        self._finish_refresh()
        if self.result is None:
            return
        result = self.result
        x = result.x
        inside = (x >= result.xs[0]) & (x <= result.xs[-1])
        cumulative_r = np.where(inside, np.interp(x, result.xs, result.cumulative_xas), np.nan)
        cumulative_xmcd = np.where(inside, np.interp(x, result.xs, result.cumulative_xmcd), np.nan)
        columns = (
            ("energy", x),
            ("mu_plus", self._normalized(result.plus)),
            ("mu_minus", self._normalized(result.minus)),
            ("xas", self._normalized(result.mean)),
            ("edge_steps", self._normalized(result.background)),
            ("xmcd", (result.plus - result.minus) / result.jump),
            ("integral_xas_minus_steps", cumulative_r),
            ("integral_xmcd", cumulative_xmcd),
        )
        with open(path, "w", newline="", encoding="utf-8") as handle:
            for row in self.results_rows()[1:]:
                handle.write("# " + "\t".join(row) + "\n")
            writer = csv.writer(handle)
            writer.writerow([name for name, _values in columns])
            for index in range(x.size):
                writer.writerow(
                    ["" if not np.isfinite(values[index]) else f"{values[index]:.10g}" for _name, values in columns]
                )

    def record(self) -> dict | None:
        if self.result is None or self.settings is None:
            return None
        sources = dict(self._sources)
        sources.setdefault("w1", {"name": self._names[0]})
        sources.setdefault("w2", {"name": self._names[1]})
        return sr.result_record(
            self.settings, self.result, sources=sources, stable=self.stable,
            uncertainty=self.uncertainty, said=self.remarks,
        )

    def save(self) -> None:
        """Send the XMCD, the XAS and the edge steps (edge step = 1) with the
        record of the analysis, to be saved."""
        self._finish_refresh()
        record = self.record()
        if record is None:
            return
        result = self.result
        details = {"operation": "xmcd_sum_rules", sr.SUM_RULES_METADATA_KEY: record}
        payload = [
            (result.x, (result.plus - result.minus) / result.jump, "sr_xmcd", dict(details, curve="xmcd")),
            (result.x, self._normalized(result.mean), "sr_xas", dict(details, curve="xas")),
            (result.x, self._normalized(result.background), "sr_steps", dict(details, curve="edge steps")),
        ]
        self.save_requested.emit(payload)

    def show_formulas(self) -> None:
        box = QMessageBox(
            QMessageBox.Icon.Information, "XMCD sum rules", FORMULAS_HTML, QMessageBox.StandardButton.Ok, self
        )
        box.setTextFormat(Qt.TextFormat.RichText)
        run_dialog(box)

    def close_set_results(self) -> None:
        """Close the table of the set. (This window is only hidden when it is
        closed: the table stayed, and a double click in it showed nothing.)"""
        if self._set_results_window is not None:
            self._set_results_window.close()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.close_set_results()
        self.closed.emit(self)
        super().closeEvent(event)


FORMULAS_HTML = """
<p><b>Integrals</b> (spectra divided by the edge step of the XAS):<br>
p = ∫ (μ+ − μ−) dE over the first edge (L₃ or M₅), from the pre-edge point to the split<br>
q = ∫ (μ+ − μ−) dE over both edges, to the post-edge point<br>
r = ∫ (μ+ + μ− − 2·steps) dE over both edges</p>
<p><b>L₂,₃</b> (Chen et al., Phys. Rev. Lett. 75, 152 (1995)):<br>
m<sub>orb</sub> = −4 q n<sub>h</sub> / 3r &nbsp;&nbsp;
m<sub>spin</sub><sup>eff</sup> = −(6p − 4q) n<sub>h</sub> / r = m<sub>spin</sub> + 7⟨T<sub>z</sub>⟩<br>
<b>M₄,₅</b> (Carra et al., Phys. Rev. Lett. 70, 694 (1993)):<br>
m<sub>orb</sub> = −2 q n<sub>h</sub> / r &nbsp;&nbsp;
m<sub>spin</sub><sup>eff</sup> = −(5p − 3q) n<sub>h</sub> / r = m<sub>spin</sub> + 6⟨T<sub>z</sub>⟩<br>
in μ<sub>B</sub> per atom; p and q are divided by P<sub>c</sub>·cos θ.
m<sub>orb</sub> / m<sub>spin</sub><sup>eff</sup> needs neither n<sub>h</sub> nor P<sub>c</sub> nor θ.</p>
<p><b>Edge steps:</b> arctan (or erf) steps at the two edge points, 2 : 1 (L₃ : L₂) or 3 : 2
(M₅ : M₄), through the levels at the pre- and post-edge points.</p>
<p><b>Limits.</b> The spin sum rule is approximate for ions: about 5–10 % for Ni²⁺ and 5–20 %
for Fe²⁺, and of no use for Mn³⁺ (Piamonteze et al., Phys. Rev. B 80, 184410 (2009)); the
spin correction factor takes such a correction. Electron-yield saturation at grazing incidence
can make m<sub>orb</sub> wrong for films thicker than a few nm (Nakajima et al., Phys. Rev. B 59,
6421 (1999)). A negative spin moment usually means w1 and w2 are the other way round: Swap.</p>
"""
