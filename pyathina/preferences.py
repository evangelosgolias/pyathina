"""Persistent application defaults and their Preferences dialog."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QMenu, QPushButton, QRadioButton, QSpinBox, QTabWidget, QToolButton, QVBoxLayout,
    QWidget,
)

from pyathina.plot_defaults import GRID_ALPHA
from pyathina.profile_style import (
    LINE_STYLE_LABELS,
    LINE_STYLE_QT,
    SYMBOL_LABELS,
    ProfileCurveStyle,
    profile_curve_payload_is_default,
    store_profile_curve_payload,
    stored_profile_curve_payload,
)
from pyathina.scan_patterns import MAXPEEM_LINES, Rules, ScanLine, lines_from
from pyathina.scan_preferences import ScanLines, ScanListPage
from pyathina.settings import app_settings
from pyathina.theme import APPEARANCES, DARK, LIGHT, is_dark, set_label_role
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import ask_color
from pyathina.updates import EXPERIMENTAL, STABLE

PREFERENCES_KEY = "application/preferences"
COLORMAPS = ("grey", "thermal", "flame", "yellowy", "bipolar", "spectrum", "cyclic", "twilight_shifted")
ZPROFILE_STATISTICS = ("mean", "sum")
# The Plots tab's own settings, which Restore plot defaults resets.
PLOT_FIELDS = (
    "plots_white", "grid_lines", "plot_legend", "point_trace",
    "zprofile_statistic", "line_profile_width",
)
# Combo boxes that keep their value as item data, not as their text.
_DATA_COMBOS = frozenset({"contrast_mode", "appearance", "zprofile_statistic"})
TEXT_COLOR = "Text color"
SCAN_LOOK_SECONDS = (5, 3600)  # the least and the most between two looks for new scans
# Preferences > Workspace > Tabs in the Operations window: the panels that
# Window > Operations Panel can show, in their order there,
# as (panel id, check box, shown unless changed). A panel left out still
# opens on its own from Window > Panels.
OPERATIONS_WINDOW_PANELS = (
    ("profilers", "Profilers", True),
    ("drift", "Drift", True),
    ("image_processing", "Processing", True),
    ("explore_images", "Explore", True),
    ("xmcd", "Magnetism", True),
    ("stxm", "STXM", False),
    ("waves", "Make/Edit data", True),
    ("one_d", "1D data processing", False),
    ("four_d", "4D data processing", False),
)
DEFAULT_OPERATIONS_WINDOW_PANELS = tuple(
    panel_id for panel_id, _text, shown in OPERATIONS_WINDOW_PANELS if shown
)


def _operations_window_panels(value, default: tuple[str, ...]) -> tuple[str, ...]:
    """The panels chosen, in the Operations window's order; ``default``
    when there is no valid choice (the window shows at least one)."""
    if not isinstance(value, (list, tuple)):
        return default
    chosen = tuple(
        panel_id for panel_id, _text, _shown in OPERATIONS_WINDOW_PANELS
        if panel_id in value
    )
    return chosen or default


@dataclass(frozen=True)
class Preferences:
    colormap: str = "grey"
    contrast_mode: str = "mean_sigma"
    auto_contrast: bool = True
    histogram_visible: bool = False
    aspect_locked: bool = False
    worker_count: int = 0
    interpolation: str = "linear"
    memory_percent: int = 75
    restore_layout: bool = True
    show_processing: bool = True
    operations_window_panels: tuple[str, ...] = DEFAULT_OPERATIONS_WINDOW_PANELS
    scan_look_seconds: int = 30
    scan_lines: tuple[ScanLine, ...] = MAXPEEM_LINES
    scan_series: bool = True
    appearance: str = "system"
    plots_white: bool = False
    grid_lines: bool = False  # ("plot_grid", on by default, until 1.70.5)
    plot_legend: bool = False
    point_trace: bool = True
    zprofile_statistic: str = "mean"
    line_profile_width: int = 1
    autosave_enabled: bool = False
    autosave_minutes: int = 10
    check_updates: bool = True
    update_channel: str = STABLE

    @classmethod
    def load(cls, settings=None):
        settings = settings if settings is not None else app_settings()
        raw = settings.value(PREFERENCES_KEY, "")
        try:
            values = json.loads(raw) if isinstance(raw, str) and raw else raw
        except (TypeError, ValueError):
            values = {}
        values = values if isinstance(values, dict) else {}
        defaults = asdict(cls())
        clean = {}
        choices = {"colormap": COLORMAPS, "contrast_mode": ("mean_sigma", "auto"),
                   "interpolation": ("nearest", "linear", "cubic"),
                   "appearance": APPEARANCES,
                   "update_channel": (STABLE, EXPERIMENTAL),
                   "zprofile_statistic": ZPROFILE_STATISTICS}
        for key, default in defaults.items():
            value = values.get(key, default)
            if key in choices:
                clean[key] = value if value in choices[key] else default
            elif key == "operations_window_panels":
                clean[key] = _operations_window_panels(value, default)
            elif key == "scan_lines":
                clean[key] = lines_from(value)
            elif isinstance(default, bool):
                clean[key] = value if isinstance(value, bool) else default
            else:
                try:
                    value = int(value)
                except (ValueError, TypeError, OverflowError):
                    value = default
                if key == "memory_percent":
                    clean[key] = max(10, min(90, value))
                elif key == "autosave_minutes":
                    clean[key] = max(1, min(240, value))
                elif key == "line_profile_width":
                    clean[key] = max(1, min(200, value))
                elif key == "scan_look_seconds":
                    clean[key] = max(SCAN_LOOK_SECONDS[0], min(SCAN_LOOK_SECONDS[1], value))
                else:
                    clean[key] = max(0, min(1024, value))
        return cls(**clean)

    def save(self, settings=None):
        settings = settings if settings is not None else app_settings()
        settings.setValue(PREFERENCES_KEY, json.dumps(asdict(self), sort_keys=True))
        settings.sync()

    @property
    def interpolation_order(self):
        return {"nearest": 0, "linear": 1, "cubic": 3}[self.interpolation]

    @property
    def scan_rules(self) -> Rules:
        """Which files the scan list takes for a scan."""
        return Rules(self.scan_lines, self.scan_series)


class OperationsWindowPanels(QGroupBox):
    """Preferences > Workspace: the panels the Operations window shows as
    tabs. The last one left cannot be turned off."""

    def __init__(self, parent=None) -> None:
        super().__init__("Tabs in the Operations window", parent)
        grid = QGridLayout(self)
        self.checks: dict[str, QCheckBox] = {}
        for index, (panel_id, text, _shown) in enumerate(OPERATIONS_WINDOW_PANELS):
            check = QCheckBox(text)
            check.toggled.connect(self._keep_one)
            grid.addWidget(check, index // 3, index % 3)
            self.checks[panel_id] = check
        hint = QLabel(
            "Applies at once. A tab left out still opens on its own from "
            "Window > Panels."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        grid.addWidget(hint, grid.rowCount(), 0, 1, 3)

    def value(self) -> tuple[str, ...]:
        return tuple(
            panel_id for panel_id, check in self.checks.items() if check.isChecked()
        )

    def setValue(self, panel_ids) -> None:
        chosen = set(panel_ids)
        for panel_id, check in self.checks.items():
            with signals_blocked(check):
                check.setChecked(panel_id in chosen)
        self._keep_one()

    def _keep_one(self, *_args) -> None:
        checked = [check for check in self.checks.values() if check.isChecked()]
        for check in self.checks.values():
            check.setEnabled(len(checked) != 1 or not check.isChecked())


class UpdateChannel(QWidget):
    """Preferences > General: which versions are offered."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.stable = QRadioButton("Stable versions")
        self.experimental = QRadioButton("Experimental versions, too")
        self.stable.setChecked(True)
        for radio, says in (
            (self.stable, "Features that have proved themselves, and corrections."),
            (self.experimental, "The newest features first. They can still have faults: check important results."),
        ):
            note = QLabel(says)
            note.setWordWrap(True)
            set_label_role(note, "hint")
            layout.addWidget(radio)
            layout.addWidget(note)

    def value(self) -> str:
        return EXPERIMENTAL if self.experimental.isChecked() else STABLE

    def setValue(self, channel: str) -> None:
        (self.experimental if channel == EXPERIMENTAL else self.stable).setChecked(True)


class PreferencesDialog(QDialog):
    applied = pyqtSignal(object)

    def __init__(self, preferences: Preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(540, 600)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        def page(title, note):
            widget = QWidget()
            outer = QVBoxLayout(widget)
            if note:
                label = QLabel(note)
                label.setWordWrap(True)
                outer.addWidget(label)
            form = QFormLayout()
            outer.addLayout(form)
            outer.addStretch()
            tabs.addTab(widget, title)
            return form

        general = page("General", "")
        updates_box = QGroupBox("Updates")
        updates_layout = QVBoxLayout(updates_box)
        self.check_updates = QCheckBox("Check for updates when athina starts")
        updates_layout.addWidget(self.check_updates)
        self.update_channel = UpdateChannel()
        updates_layout.addWidget(self.update_channel)
        updates_note = QLabel(
            "athina asks PyPI for the newest version number; nothing about "
            "you or your data is sent."
        )
        updates_note.setWordWrap(True)
        set_label_role(updates_note, "hint")
        updates_layout.addWidget(updates_note)
        general.addRow(updates_box)

        display = page("Display", "Defaults for newly opened image windows. Saved project display settings take precedence.")
        self.appearance = QComboBox()
        self.appearance.addItem("Follow system", "system")
        self.appearance.addItem("Light", "light")
        self.appearance.addItem("Dark", "dark")
        display.addRow("Appearance", self.appearance)
        self.colormap = QComboBox()
        self.colormap.addItems(COLORMAPS)
        display.addRow("Colormap", self.colormap)
        self.contrast_mode = QComboBox()
        self.contrast_mode.addItem("Mean ± 3σ", "mean_sigma")
        self.contrast_mode.addItem("Full intensity range", "auto")
        display.addRow("Contrast range", self.contrast_mode)
        self.auto_contrast = QCheckBox("Update contrast automatically")
        self.histogram_visible = QCheckBox("Show histogram")
        self.aspect_locked = QCheckBox("Lock image aspect ratio")
        for widget in (self.auto_contrast, self.histogram_visible, self.aspect_locked):
            display.addRow(widget)

        self._build_plots_page(tabs)

        processing = page("Processing", "Applies to the next calculation. Interpolation sets the resampling default and drift-correction interpolation where supported.")
        self.worker_count = QSpinBox()
        self.worker_count.setRange(0, 1024)
        self.worker_count.setSpecialValueText("Automatic")
        processing.addRow("Worker threads", self.worker_count)
        self.interpolation = QComboBox()
        self.interpolation.addItems(["nearest", "linear", "cubic"])
        processing.addRow("Interpolation", self.interpolation)
        self.memory_percent = QSpinBox()
        self.memory_percent.setRange(10, 90)
        self.memory_percent.setSuffix("% of RAM")
        processing.addRow("Processing memory budget", self.memory_percent)

        workspace = page("Workspace", "Applies at the next application startup or when opening an experiment.")
        self.restore_layout = QCheckBox("Restore saved experiment windows")
        self.show_processing = QCheckBox("Show Operations Panel on startup")
        workspace.addRow(self.restore_layout)
        workspace.addRow(self.show_processing)
        self.operations_window_panels = OperationsWindowPanels()
        workspace.addRow(self.operations_window_panels)
        self.scan_page = ScanListPage(SCAN_LOOK_SECONDS)
        self.scan_look_seconds = self.scan_page.seconds
        self.scan_lines, self.scan_series = self.scan_page.lines, self.scan_page.series
        tabs.addTab(self.scan_page, "Scan List")
        self.tabs = tabs

        saving = page(
            "Saving",
            "Autosave keeps a recovery copy of the open experiment in "
            "athina's own folder (never over your file). If athina does "
            "not close normally, it is offered at the next start. Saving "
            "the experiment removes the copy.",
        )
        self.autosave_enabled = QCheckBox("Autosave the experiment")
        self.autosave_minutes = QSpinBox()
        self.autosave_minutes.setRange(1, 240)
        self.autosave_minutes.setSuffix(" min")
        self.autosave_enabled.toggled.connect(self.autosave_minutes.setEnabled)
        saving.addRow(self.autosave_enabled)
        saving.addRow("Every", self.autosave_minutes)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.RestoreDefaults,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.apply)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)
        self._load_curve()
        self.set_preferences(preferences)
        self.autosave_minutes.setEnabled(self.autosave_enabled.isChecked())

    # ------------------------------------------------------------ Plots tab
    def _build_plots_page(self, tabs: QTabWidget) -> None:
        widget = QWidget()
        outer = QVBoxLayout(widget)
        note = QLabel(
            "Defaults for new graphs. Open graphs keep their own settings; "
            "Style ▸ in a profile window changes that graph."
        )
        note.setWordWrap(True)
        outer.addWidget(note)

        look = QGroupBox("Look")
        form = QFormLayout(look)
        self.plots_white = QCheckBox("Keep plot backgrounds white (for figures)")
        self.grid_lines = QCheckBox("Grid lines")
        self.grid_lines.setToolTip("In place of the ticks inside the axes")
        self.plot_legend = QCheckBox("Legend")
        self.plot_legend.setToolTip(
            "Show the legend once a graph has more than one curve (Compare, "
            "appended curves)"
        )
        for box in (self.plots_white, self.grid_lines, self.plot_legend):
            form.addRow(box)
        self._curve_color: str | None = None  # None: each curve's own
        self._curve_base: dict = {}
        self._stored_curve: dict = {}
        self._curve_shown: tuple = ()
        self.curve_color = QToolButton()
        self.curve_color.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.curve_color.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.curve_color.setToolTip(
            "Text color: each curve keeps its own color (the text color, or "
            "for a saved profile the color of its mark on the image)"
        )
        color_menu = QMenu(self.curve_color)
        self.action_text_color = color_menu.addAction(TEXT_COLOR)
        self.action_other_color = color_menu.addAction("Other color…")
        self.curve_color.setMenu(color_menu)
        self.curve_width = QDoubleSpinBox()
        self.curve_width.setRange(0.5, 12.0)
        self.curve_width.setSingleStep(0.5)
        self.curve_width.setDecimals(1)
        self.curve_width.setSuffix(" px")
        self.curve_line = QComboBox()
        for value, label in LINE_STYLE_LABELS.items():
            self.curve_line.addItem(label, value)
        self.curve_markers = QComboBox()
        for value, label in SYMBOL_LABELS.items():
            self.curve_markers.addItem(
                "No markers" if value == "none" else label, value
            )
        row = QHBoxLayout()
        row.addWidget(self.curve_color)
        row.addWidget(QLabel("Width"))
        row.addWidget(self.curve_width)
        row.addWidget(self.curve_line)
        row.addWidget(self.curve_markers)
        row.addStretch()
        form.addRow("Curve", row)
        self.curve_preview = self._make_curve_preview()
        form.addRow("", self.curve_preview)
        outer.addWidget(look)

        windows = QGroupBox("Profile windows")
        form = QFormLayout(windows)
        self.point_trace = QCheckBox(
            "Point trace on at start (line, XPS and plane profiles)"
        )
        self.point_trace.setToolTip(
            "The mouse over the graph shows its point on the image as a dot. "
            "The Point trace button in each window turns it on and off."
        )
        self.zprofile_statistic = QComboBox()
        self.zprofile_statistic.addItem("Mean value", "mean")
        self.zprofile_statistic.addItem("Summed ROI intensity", "sum")
        self.zprofile_statistic.setToolTip(
            "What a z-profile adds up in its ROI, layer by layer (also in "
            "the Profilers panel)"
        )
        self.line_profile_width = QSpinBox()
        self.line_profile_width.setRange(1, 200)
        self.line_profile_width.setSuffix(" px")
        self.line_profile_width.setToolTip(
            "The width new line, XPS and plane profiles sample across their "
            "line (Width in each window): this many lines, 1 px apart.\n"
            "Igor athina's line profile Sampling w and iXPS Width w are "
            "2w + 1 here; its plane profile Width is the same."
        )
        form.addRow(self.point_trace)
        form.addRow("Z-profile statistic", self.zprofile_statistic)
        form.addRow("Line profile width", self.line_profile_width)
        outer.addWidget(windows)
        restore = QHBoxLayout()
        restore.addStretch()
        self.btn_restore_plot_defaults = QPushButton("Restore plot defaults")
        restore.addWidget(self.btn_restore_plot_defaults)
        outer.addLayout(restore)
        outer.addStretch()
        tabs.addTab(widget, "Plots")

        self.action_text_color.triggered.connect(lambda: self._set_curve_color(None))
        self.action_other_color.triggered.connect(self._choose_curve_color)
        self.btn_restore_plot_defaults.clicked.connect(self.restore_plot_defaults)
        for signal in (
            self.plots_white.toggled,
            self.grid_lines.toggled,
            self.curve_width.valueChanged,
            self.curve_line.currentIndexChanged,
            self.curve_markers.currentIndexChanged,
        ):
            signal.connect(self._update_curve_preview)

    def _make_curve_preview(self) -> pg.PlotWidget:
        """A spectrum drawn as new graphs will draw it."""
        plot = pg.PlotWidget()
        plot.setFixedHeight(84)
        plot.setMouseEnabled(False, False)
        plot.setMenuEnabled(False)
        plot.hideButtons()
        for name in ("left", "bottom"):
            plot.getAxis(name).setStyle(showValues=False, tickLength=0)
        x = np.linspace(700.0, 730.0, 61)
        y = (
            1.0
            + 0.9 * np.exp(-0.5 * ((x - 708.0) / 1.3) ** 2)
            + 0.5 * np.exp(-0.5 * ((x - 721.0) / 1.6) ** 2)
        )
        self._preview_curve = plot.plot(x, y)
        plot.setToolTip("How new graphs draw a curve")
        return plot

    def _plot_colors(self) -> tuple[str, str]:
        """The background and text color of new graphs, as chosen here."""
        tokens = LIGHT if self.plots_white.isChecked() or not is_dark() else DARK
        return tokens.plot_bg, tokens.plot_fg

    def _curve_display_color(self) -> str:
        color = self._curve_color
        if color is None or QColor(color).name() == "#000000":
            return self._plot_colors()[1]  # black is drawn in the text color
        return QColor(color).name()

    def _update_curve_preview(self, *_args) -> None:
        background, foreground = self._plot_colors()
        plot = self.curve_preview
        plot.setBackground(background)
        for name in ("left", "bottom"):
            plot.getAxis(name).setPen(foreground)
        shown = self.grid_lines.isChecked()
        plot.showGrid(x=shown, y=shown, alpha=GRID_ALPHA)
        _color, width, line_style, symbol = self._curve_choice()
        style = ProfileCurveStyle.from_dict(self._curve_base)
        color = QColor(self._curve_display_color())
        color.setAlphaF(style.opacity)
        pen = pg.mkPen(color, width=width, style=LINE_STYLE_QT[line_style])
        curve = self._preview_curve
        curve.setPen(pen)
        curve.setSymbol(None if symbol == "none" else symbol)
        curve.setSymbolSize(style.symbol_size)
        curve.setSymbolPen(pen)
        curve.setSymbolBrush(pg.mkBrush(color))
        self._show_curve_color()

    def _show_curve_color(self) -> None:
        color = self._curve_color
        own = color is None or QColor(color).name() == "#000000"
        swatch = QPixmap(14, 14)
        swatch.fill(QColor(self._curve_display_color()))
        self.curve_color.setIcon(QIcon(swatch))
        self.curve_color.setText(TEXT_COLOR if own else QColor(color).name())

    def _set_curve_color(self, color: str | None) -> None:
        self._curve_color = None if color is None else QColor(color).name()
        self._update_curve_preview()

    def _choose_curve_color(self) -> None:
        start = QColor(self._curve_color or "#1976d2")
        color = ask_color(start, self, "Curve color")
        if color.isValid():
            self._set_curve_color(color.name())

    def _curve_choice(self) -> tuple:
        """The curve settings shown: (color or None, width, line, markers)."""
        return (
            self._curve_color,
            float(self.curve_width.value()),
            str(self.curve_line.currentData()),
            str(self.curve_markers.currentData()),
        )

    def _set_curve_controls(self, payload: dict) -> None:
        style = ProfileCurveStyle.from_dict(payload)
        self._curve_color = style.color if "color" in payload else None
        with signals_blocked(
            self.curve_width,
            self.curve_line,
            self.curve_markers,
        ):
            self.curve_width.setValue(style.width)
            self.curve_line.setCurrentIndex(max(0, self.curve_line.findData(style.line_style)))
            self.curve_markers.setCurrentIndex(max(0, self.curve_markers.findData(style.symbol)))
        self._update_curve_preview()

    def _load_curve(self) -> None:
        """The default curve style as stored (Style ▸ Save default keeps
        the same one)."""
        self._stored_curve = stored_profile_curve_payload()
        self._curve_base = dict(self._stored_curve)
        self._set_curve_controls(self._curve_base)
        self._curve_shown = self._curve_choice()

    def _reset_curve(self) -> None:
        self._curve_base = {}
        self._set_curve_controls({})

    def curve_payload(self) -> dict:
        """The default curve style these settings make ({}: athina's own)."""
        color, width, line_style, symbol = self._curve_choice()
        payload = dict(self._curve_base)
        payload.update(width=width, line_style=line_style, symbol=symbol)
        if symbol != ProfileCurveStyle.from_dict(self._curve_base).symbol:
            payload.pop("mode", None)  # (with or without markers, as chosen here)
        if color is None:
            payload.pop("color", None)
        else:
            payload["color"] = color
        return {} if profile_curve_payload_is_default(payload) else payload

    def _save_curve(self) -> None:
        """Keep the curve settings as the default curve style, only when
        they changed here."""
        if (
            self._curve_choice() == self._curve_shown
            and self._curve_base == self._stored_curve
        ):
            return
        payload = self.curve_payload()
        store_profile_curve_payload(payload)
        self._stored_curve = dict(payload)
        self._curve_base = dict(payload)
        self._curve_shown = self._curve_choice()

    def set_preferences(self, preferences):
        for key, value in asdict(preferences).items():
            widget = getattr(self, key)
            if isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, (QSpinBox, OperationsWindowPanels, ScanLines, UpdateChannel)):
                widget.setValue(value)
            elif key in _DATA_COMBOS:
                widget.setCurrentIndex(max(0, widget.findData(value)))
            else:
                widget.setCurrentText(value)

    def preferences(self):
        values = {}
        for key in asdict(Preferences()):
            widget = getattr(self, key)
            values[key] = (widget.isChecked() if isinstance(widget, QCheckBox) else
                           widget.value() if isinstance(widget, (QSpinBox, OperationsWindowPanels, ScanLines, UpdateChannel))
                           else
                           widget.currentData() if key in _DATA_COMBOS
                           else widget.currentText())
        return Preferences(**values)

    def restore_defaults(self):
        """Every tab back to athina's defaults (applied with OK or Apply)."""
        self.set_preferences(Preferences())
        self._reset_curve()

    def restore_plot_defaults(self):
        """The Plots tab back to athina's defaults; other tabs unchanged."""
        defaults = Preferences()
        self.set_preferences(replace(
            self.preferences(),
            **{key: getattr(defaults, key) for key in PLOT_FIELDS},
        ))
        self._reset_curve()

    def apply(self) -> bool:
        """False when a pattern of the scan list is wrong: its tab says why."""
        if not self.scan_page.is_right():
            self.tabs.setCurrentWidget(self.scan_page)
            return False
        self._save_curve()
        self.applied.emit(self.preferences())
        return True

    def accept(self):
        if self.apply():
            super().accept()
