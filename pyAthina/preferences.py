"""Persistent application defaults and their Preferences dialog."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QLabel, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from pyAthina.settings import app_settings
from pyAthina.theme import APPEARANCES

PREFERENCES_KEY = "application/preferences"
COLORMAPS = ("grey", "thermal", "flame", "yellowy", "bipolar", "spectrum", "cyclic", "twilight_shifted")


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
    appearance: str = "system"
    plots_white: bool = False
    autosave_enabled: bool = False
    autosave_minutes: int = 10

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
                   "appearance": APPEARANCES}
        for key, default in defaults.items():
            value = values.get(key, default)
            if key in choices:
                clean[key] = value if value in choices[key] else default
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


class PreferencesDialog(QDialog):
    applied = pyqtSignal(object)

    def __init__(self, preferences: Preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(500, 360)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        def page(title, note):
            widget = QWidget()
            outer = QVBoxLayout(widget)
            label = QLabel(note)
            label.setWordWrap(True)
            outer.addWidget(label)
            form = QFormLayout()
            outer.addLayout(form)
            outer.addStretch()
            tabs.addTab(widget, title)
            return form

        display = page("Display", "Defaults for newly opened image windows. Saved project display settings take precedence.")
        self.appearance = QComboBox()
        self.appearance.addItem("Follow system", "system")
        self.appearance.addItem("Light", "light")
        self.appearance.addItem("Dark", "dark")
        display.addRow("Appearance", self.appearance)
        self.plots_white = QCheckBox("Keep plot backgrounds white (for figures)")
        display.addRow(self.plots_white)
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

        saving = page(
            "Saving",
            "Autosave keeps a recovery copy of the open experiment in "
            "pyAthina's own folder (never over your file). If pyAthina does "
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
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(lambda: self.set_preferences(Preferences()))
        layout.addWidget(buttons)
        self.set_preferences(preferences)
        self.autosave_minutes.setEnabled(self.autosave_enabled.isChecked())

    def set_preferences(self, preferences):
        for key, value in asdict(preferences).items():
            widget = getattr(self, key)
            if isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, QSpinBox):
                widget.setValue(value)
            elif key in {"contrast_mode", "appearance"}:
                widget.setCurrentIndex(max(0, widget.findData(value)))
            else:
                widget.setCurrentText(value)

    def preferences(self):
        values = {}
        for key in asdict(Preferences()):
            widget = getattr(self, key)
            values[key] = (widget.isChecked() if isinstance(widget, QCheckBox) else
                           widget.value() if isinstance(widget, QSpinBox) else
                           widget.currentData() if key in {"contrast_mode", "appearance"}
                           else widget.currentText())
        return Preferences(**values)

    def apply(self):
        self.applied.emit(self.preferences())

    def accept(self):
        self.apply()
        super().accept()
