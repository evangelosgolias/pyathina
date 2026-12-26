"""Image windows (StackDisplayWindow): an image or a stack of images with
its toolbar, frame slider and tools, and the windows shown beside it
(ROI statistics and the measurement report).
"""

from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import pyqtSignal, QEvent, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QAction,
    QFontDatabase,
    QKeySequence,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.colormaps import twilight_shifted
from pyathina.complex_view import ComplexKeyItem, ShowAsBox
from pyathina.direction_maps import (
    directions_on_image,
    is_direction_map,
    place_note,
    wheels_along,
    whole_turn,
    whole_turn_levels,
)
from pyathina.image_operations import fitted_directions, is_xmld_k2_map, marks_on_layers
from pyathina.drawing import (
    PROFILE_KIND,
    coordinate_map,
    normalize_records,
    rescaled_drawing,
    saved_records,
    with_drawing,
)
from pyathina import figure_export
from pyathina.export_dialogs import (
    GRAPHICS_EXPORT_SETTINGS_KEY,
    ExportGraphicsDialog,
    export_folder,
    file_name,
    in_folder,
)
from pyathina.figure_clipboard import displayed_picture
from pyathina.formatting import compact_number, same_unit
from pyathina.icons import set_icon
from pyathina.info_cursor import ImageReadout, InfoCursor, insert_bar_after
from pyathina.measurement_marks import (
    drawing_to_mark,
    mark_to_drawing,
    mark_units,
    mark_values,
    now_utc,
    reciprocal_units,
    scaled_units,
)
from pyathina.models import ImageStack
from pyathina.plain_text import html_text, plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.rgb_composite import apply_class_colors
from pyathina.settings import app_settings
from pyathina.signals import PEEMSignals
from pyathina.theme import set_button_role, set_label_role, tabular_digits
from pyathina.ui_features import FlowLayout, defer_call, say_in_window, set_spin_box_width
from pyathina.viewer import (
    build_histogram_row,
    configure_aspect_toggle,
    configure_histogram_toggle,
    contrast_levels,
    HISTOGRAM_LEVEL_DIGITS,
    HISTOGRAM_LEVEL_FIELD_WIDTH,
    HISTOGRAM_TOGGLE_METRICS,
    PEEMImageView,
    typed_levels,
)
from pyathina.window_titles import OwnTitle
from pyathina.xmcd import XMCD_COMBINATION_PAIRS_METADATA_KEY


LOGGER = logging.getLogger(__name__)

# New image windows open with square pixels unless more elongated than this.
LAUNCH_MAX_ELONGATION = 5.0

# An image window's key for Close and remove dataset… (⌘⌫ on macOS), as the
# Data Browser's Remove.
CLOSE_AND_REMOVE_SHORTCUT = "Ctrl+Backspace"

# What the Active badge tells.
ACTIVE_BADGE_TIP = "Operations and shortcuts act on this window."


class RegionStatisticsDialog(QDialog):
    """Region statistics (Igor WaveStats) shown beside the image window."""

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("ROI stats")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(460, 380)
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setPlainText(str(text))
        row = QHBoxLayout()
        btn_copy = QPushButton("Copy")
        set_button_role(btn_copy, "neutral", padding="3px 12px")
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.text.toPlainText())
        )
        btn_close = QPushButton("Close")
        set_button_role(btn_close, "neutral", padding="3px 12px")
        btn_close.clicked.connect(self.close)
        row.addStretch(1)
        row.addWidget(btn_copy)
        row.addWidget(btn_close)
        layout.addWidget(self.text)
        layout.addLayout(row)


class MeasurementReportWindow(QDialog):
    closed = pyqtSignal()
    save_requested = pyqtSignal()
    angle_toggled = pyqtSignal(bool)
    undo_requested = pyqtSignal()
    clear_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Image measurements")
        self.resize(470, 350)
        self.setMinimumHeight(330)
        layout = QVBoxLayout(self)
        self.lbl_mode = QLabel()
        self.lbl_mode.setStyleSheet("font-weight: 700;")
        self.lbl_positions = QLabel()
        self.lbl_positions.setWordWrap(True)
        self.lbl_positions.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.lbl_values = QLabel()
        self.lbl_values.setWordWrap(True)
        self.lbl_values.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        set_label_role(self.lbl_values, "panel")
        self.lbl_values.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        note = QLabel(
            "Drag red cursor 1 and blue cursor 2 on the image. With Angle "
            "on, drag the large amber crosshair to set the corner where "
            "the angle is measured. Save marks the measurement on the "
            "image."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        button_row = QHBoxLayout()
        self.btn_save = QPushButton("Save")
        self.btn_save.setToolTip(
            "Mark the current distance (or angle, with Angle on) on the image"
        )
        set_button_role(self.btn_save, "primary", padding="3px 12px")
        self.btn_angle = QPushButton("Angle")
        self.btn_angle.setCheckable(True)
        self.btn_angle.setToolTip(
            "Measure the angle at an extra cursor instead of the distance"
        )
        set_button_role(self.btn_angle, "toggle", padding="3px 12px")
        self.btn_undo = QPushButton("Undo")
        self.btn_undo.setToolTip("Remove the last saved marking")
        set_button_role(self.btn_undo, "neutral", padding="3px 12px")
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Remove all saved markings from the image")
        set_button_role(self.btn_clear, "danger", padding="3px 12px")
        button_row.addWidget(self.btn_save)
        button_row.addWidget(self.btn_angle)
        button_row.addStretch(1)
        button_row.addWidget(self.btn_undo)
        button_row.addWidget(self.btn_clear)
        self.btn_save.clicked.connect(self.save_requested)
        self.btn_angle.toggled.connect(self.angle_toggled)
        self.btn_undo.clicked.connect(self.undo_requested)
        self.btn_clear.clicked.connect(self._confirm_clear)
        layout.addWidget(self.lbl_mode)
        layout.addWidget(self.lbl_positions)
        layout.addWidget(self.lbl_values)
        layout.addLayout(button_row)
        layout.addWidget(note)

    def _confirm_clear(self) -> None:
        answer = QMessageBox.question(
            self,
            "Clear markings",
            "Remove all saved measurement markings from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.clear_requested.emit()

    def set_markings_available(self, available: bool, count: int = 0) -> None:
        """Enable the buttons (not for plane measurements) and Undo/Clear
        only when markings exist."""
        for button in (self.btn_save, self.btn_angle):
            button.setEnabled(bool(available))
        for button in (self.btn_undo, self.btn_clear):
            button.setEnabled(bool(available) and int(count) > 0)

    def set_report(
        self,
        mode: str,
        text: str,
        positions_html: str = "",
    ) -> None:
        self.lbl_mode.setText(
            "Angle measurement"
            if str(mode) == "angle"
            else "Distance measurement"
        )
        with signals_blocked(self.btn_angle):
            self.btn_angle.setChecked(str(mode) == "angle")
        self.lbl_positions.setText(str(positions_html))
        self.lbl_values.setText(str(text))

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)


class StackDisplayWindow(OwnTitle, QMainWindow):
    closed = pyqtSignal(str)
    activated = pyqtSignal(str)
    frame_changed = pyqtSignal(str, int)
    # 4D data: another chunk asked for, and the All chunks switch.
    chunk_changed = pyqtSignal(str, int)
    all_chunks_toggled = pyqtSignal(str, bool)
    roi_changed = pyqtSignal(str)
    line_roi_changed = pyqtSignal(str)
    line_roi_finished = pyqtSignal(str)
    # An ROI or line drawing stopped unfinished (the drawing tools took over).
    drawing_stopped = pyqtSignal(str)
    source_geometry_requested = pyqtSignal(str)
    profile_overview_requested = pyqtSignal(str)
    measurement_saved = pyqtSignal(str, object)
    measurement_mode_changed = pyqtSignal(str, str)
    # The drawing's records after each change made with the drawing tools.
    drawing_changed = pyqtSignal(str, object)
    # ⌘⌫ in the window: close it and remove its dataset (the app asks).
    close_and_remove_requested = pyqtSignal(str)
    # The save button: keep this window as a saved graph (the app asks for
    # its name; Profiles > Saved Graphs recreates it).
    save_graph_requested = pyqtSignal(str)
    # Show as ▸ Extract to dataset… of a complex image (the app asks which
    # parts).
    extract_complex_requested = pyqtSignal(str)
    # Show as ▸ Remove phase ramp… (the app asks how).
    phase_ramp_requested = pyqtSignal(str)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        title: str,
        parent=None,
        *,
        own_drawing: list[dict] | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        self.current_index = 0
        # Arrow map (Magnetism > Arrow Map…): its overlay and settings.
        self.arrow_map_item = None
        self.arrow_map_settings: dict | None = None
        # What the arrows were drawn along, if along it: the light's angle of
        # their map, the color wheel (app_arrow_map turns them with these).
        self.arrow_map_along: tuple = (None, None)
        # The marks of the dataset's saved profiles, from the main window:
        # () -> [{"mark_id", "geometry", "source", "text", "default_text",
        # "style", "hidden"}, …] (see ImageViewer.profile_mark_record).
        self.profile_marks: Callable[[], list[dict]] | None = None
        # The files the experiment's data came from, from the main window:
        # an export never replaces them.
        self.source_files: Callable[[], set[Path]] = set
        # What the window draws on: None for the image's drawing (kept in
        # its metadata, shown by the first window open on the image), else
        # the window's own records (a second window of the image draws apart
        # from the first; the experiment's layout keeps them).
        self.own_drawing: list[dict] | None = (
            None if own_drawing is None else self._without_profile_marks(own_drawing)
        )
        self._contrast_mode = "mean_sigma"
        self._has_contrast_levels = False
        # Complex data (pyathina.complex_data): what the image shows of its
        # values, and the colours and contrast mode to go back to after the
        # Phase or Colour view.
        self.complex_view = complex_data.DEFAULT_VIEW
        self.phase_degrees = False
        self.unwrap_phase = False
        self.show_complex_key = True
        self._gradient_before_complex: dict | None = None
        self._contrast_mode_before_phase: str | None = None
        # The last image computed from complex values: (key, image).
        self._complex_image_cache: tuple | None = None
        # The pixels the contrast was last taken from (contrast_region_key).
        self._contrast_region = None
        self._suspend_contrast_updates = False
        # True while the window is laid out for export (figure_export).
        self.is_exporting_figure = False
        self._measurement_mode = "distance"
        self._measurement_scale = 1.0
        self._measurement_scale_reference: float | None = None
        self._measurement_reciprocal = False
        self._measurement_two_pi = False
        self._tight_resize_running = False
        self._tight_resize_axis = "width"
        self._tight_resize_ready = False
        # Viewer size from the saved window defaults, applied at first show.
        self._launch_viewer_size: tuple[int, int] | None = None
        self._syncing_histogram_fields = False
        self.measurement_report = MeasurementReportWindow(self)
        self.measurement_report.closed.connect(self.stop_measurement)
        self.measurement_report.save_requested.connect(
            lambda: self.save_measurement_mark(self._measurement_mode)
        )
        self.measurement_report.angle_toggled.connect(
            self._measurement_angle_toggled
        )
        self.measurement_report.undo_requested.connect(
            self.undo_measurement_annotation
        )
        self.measurement_report.clear_requested.connect(
            self.clear_measurement_annotations
        )
        self.signals = PEEMSignals()
        self.setWindowTitle(title)
        self.resize(950, 720)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)  # the image gets the space
        layout.setSpacing(4)
        toolbar_row = QHBoxLayout()
        self.toolbar = QWidget()
        primary_controls = FlowLayout(self.toolbar, spacing=3)
        self.btn_auto_contrast = QPushButton("Auto")
        self.btn_auto_contrast.setToolTip(
            "Auto contrast (minimum to maximum) for the whole image, "
            "calculated from the marquee when Hist is on, otherwise from the "
            "visible area."
        )
        self.btn_hist_mean_sigma = QPushButton("µ±3σ")
        self.btn_hist_mean_sigma.setToolTip(
            "Set levels to mean ± three sigma for the whole image, "
            "calculated from the marquee when Hist is on, otherwise from the "
            "visible area."
        )
        self.btn_hist = QPushButton("Hist")
        self.btn_hist.setToolTip(
            "Show or hide the histogram and precise low/high level fields."
        )
        self.btn_show_acquisition = QPushButton(
            "Show acquisition geometry"
        )
        self.btn_show_acquisition.hide()
        self.btn_show_profiles = QPushButton("Show saved profiles")
        self.btn_show_profiles.hide()
        self.btn_copy_display = QPushButton("Copy")
        self.btn_copy_display.setToolTip(
            "Copy the displayed image with axes and annotations"
        )
        # Right of the toolbar, before the Active badge, as Copy: an icon.
        self.btn_save_graph = QPushButton()
        self.btn_save_graph.setToolTip(
            "Save graph…: keep this window's colors, zoom and pan, display "
            "range, layer and drawing under a name. Profiles > Saved Graphs "
            "recreates it."
        )
        self.btn_save_graph.setAccessibleName("Save graph")
        # Complex data only: what the image shows (Show as).
        self.cmb_show_as = ShowAsBox()
        self.cmb_show_as.hide()
        for button, width in (
            (self.btn_auto_contrast, 50),
            (self.btn_hist_mean_sigma, 54),
            (self.btn_hist, 66),
            (self.btn_copy_display, 34),
            (self.btn_save_graph, 34),
        ):
            button.setFixedWidth(width)
        self.btn_copy_display.setText("")
        self.btn_copy_display.setAccessibleName("Copy")
        set_icon(self.btn_copy_display, "copy", size=15)
        set_icon(self.btn_hist, "histogram", size=14)
        set_icon(self.btn_save_graph, "save", size=15)
        for button in (
            self.btn_auto_contrast,
            self.btn_hist_mean_sigma,
            self.btn_copy_display,
            self.btn_save_graph,
            # The Mac's own buttons are taller: the toolbar cut them off.
            self.btn_show_acquisition,
            self.btn_show_profiles,
        ):
            set_button_role(button, "neutral", **HISTOGRAM_TOGGLE_METRICS)
        self.chk_lock_levels = QCheckBox("Lock")
        self.chk_lock_levels.setChecked(False)
        self.chk_lock_levels.setToolTip(
            "Lock contrast and freeze the histogram levels."
        )
        self.chk_lock_levels.hide()
        # Toggle buttons: "1:1" in a square, "t" (Tight) in a filled square.
        self.chk_lock_aspect = QPushButton()
        configure_aspect_toggle(self.chk_lock_aspect, tight=False)
        self.chk_tight_area = QPushButton()
        configure_aspect_toggle(self.chk_tight_area, tight=True)
        self.chk_lock_levels.setSizePolicy(
            QSizePolicy.Policy.Minimum,
            QSizePolicy.Policy.Preferred,
        )
        self.chk_lock_levels.setMinimumWidth(
            self.chk_lock_levels.sizeHint().width() + 1
        )
        self.edit_hist_low = QLineEdit()
        self.edit_hist_high = QLineEdit()
        self.lbl_hist_low = QLabel("H<sub>low</sub>")
        self.lbl_hist_high = QLabel("H<sub>high</sub>")
        for label in (self.lbl_hist_low, self.lbl_hist_high):
            label.setToolTip("Histogram display level")
            label.hide()
        for edit, placeholder in (
            (self.edit_hist_low, "low"),
            (self.edit_hist_high, "high"),
        ):
            edit.setPlaceholderText(placeholder)
            edit.setMinimumWidth(0)
            edit.setFixedWidth(HISTOGRAM_LEVEL_FIELD_WIDTH)
            edit.setAlignment(
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
            )
            edit.setSizePolicy(
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Fixed,
            )
            edit.setToolTip("Set histogram display level")
            edit.hide()
        self.lbl_frame = QLabel()
        self.lbl_frame.hide()
        self.lbl_frame.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        # The badge: "Active" on the window operations act on, "Active/L"
        # when its view is also linked to another window's (View > Linked
        # view), "L" on a linked window that is not the active one.
        self.lbl_active = QLabel("Active")
        self.lbl_active.setToolTip(ACTIVE_BADGE_TIP)
        set_label_role(self.lbl_active, "badge")
        self.lbl_active.hide()
        self._badge_active = False
        self._badge_partner: str | None = None
        # One toolbar row: contrast, histogram and copy, then the view
        # options; at its right end Save graph and the Active badge (on a
        # line of their own when the window is too narrow, so they never
        # make it wider). The histogram level fields get their own row,
        # shown only while the histogram is visible.
        primary_controls.addWidget(self.btn_hist)
        primary_controls.addWidget(self.chk_lock_aspect)
        primary_controls.addWidget(self.chk_tight_area)
        primary_controls.addSpacing(12)
        # Shown for complex data only (it takes its space with it).
        primary_controls.addWidget(self.cmb_show_as)
        primary_controls.addSpacing(12)
        primary_controls.addWidget(self.btn_copy_display)
        primary_controls.addSpacing(8)
        primary_controls.addWidget(self.btn_show_acquisition)
        primary_controls.addWidget(self.btn_show_profiles)
        primary_controls.addStretch()
        primary_controls.addWidget(self.btn_save_graph)
        primary_controls.addWidget(self.lbl_active)
        self.toolbar.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        toolbar_row.addWidget(self.toolbar, stretch=1)
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_auto_contrast, self.btn_hist_mean_sigma),
            lock=self.chk_lock_levels,
            low=(self.lbl_hist_low, self.edit_hist_low),
            high=(self.lbl_hist_high, self.edit_hist_high),
        )

        self.viewer = PEEMImageView(self.signals)
        self.viewer.drawing_layer.wheel_note_source = self._wheel_note
        self.viewer.drawing_layer.wheel_rotation_source = self._wheel_rotation
        self.viewer.drawing_layer.wheel_degree_source = self._wheel_degree
        self.viewer.drawing_layer.wheel_range_source = self._wheel_range
        self.viewer.drawing_layer.wheel_directions_source = self._wheel_directions
        configure_histogram_toggle(
            self.btn_hist,
            self.viewer.hist,
            visible=False,
        )
        # One height for the toolbar buttons, whatever the fonts.
        for button in (
            self.chk_lock_aspect,
            self.chk_tight_area,
            self.btn_copy_display,
            self.btn_save_graph,
        ):
            button.setFixedHeight(self.btn_hist.sizeHint().height())
        self.viewer.hist.sigLevelsChanged.connect(
            self._update_histogram_level_fields
        )
        self.edit_hist_low.editingFinished.connect(self._histogram_fields_left)
        self.edit_hist_high.editingFinished.connect(self._histogram_fields_left)
        self.viewer.set_layer_wheel_callback(
            lambda step: self.set_frame(self.current_index + step),
            enabled=lambda: self.stack.n_images > 1,
        )
        self.viewer.set_measurement_changed_callback(
            self._update_measurement_report
        )
        self.viewer.marquee.add_action(
            "Auto contrast here", self.auto_contrast_in_rect
        )
        # With Hist on, Auto and µ±3σ use the marquee region (the levels
        # still apply to the whole image).
        self.viewer.contrast_rect_provider = (
            lambda: self.viewer.marquee.marquee()
            if self.btn_hist.isChecked()
            else None
        )
        self._contrast_update_timer = QTimer(self)
        self._contrast_update_timer.setSingleShot(True)
        self._contrast_update_timer.setInterval(30)
        self._contrast_update_timer.timeout.connect(
            self._update_contrast_after_view_change
        )
        self._tight_resize_timer = QTimer(self)
        self._tight_resize_timer.setSingleShot(True)
        self._tight_resize_timer.setInterval(160)
        self._tight_resize_timer.timeout.connect(
            self._apply_tight_area_resize
        )
        # While it runs, the view changes of a Tight resize set no new contrast.
        self._tight_contrast_timer = QTimer(self)
        self._tight_contrast_timer.setSingleShot(True)
        self._tight_contrast_timer.setInterval(80)
        self._tight_contrast_timer.timeout.connect(
            self._contrast_update_timer.stop
        )
        self._tight_ready_timer = QTimer(self)
        self._tight_ready_timer.setSingleShot(True)
        self._tight_ready_timer.setInterval(0)
        self._tight_ready_timer.timeout.connect(
            self._tight_display_became_ready
        )
        self.viewer.plot.vb.sigRangeChanged.connect(
            self._schedule_visible_contrast_update
        )
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, stack.n_images - 1))
        self.slider.setTracking(True)
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setToolTip(
            "Displayed layer (0-based) / number of layers"
        )
        set_spin_box_width(self.spin_layer, 96)
        self.lbl_layer_info = plain_label()
        self.lbl_layer_info.setToolTip("Layer axis value")
        set_label_role(self.lbl_layer_info, "hint")
        tabular_digits(self.lbl_layer_info)
        tabular_digits(self.spin_layer)
        self.layer_controls = QWidget()
        slider_row = QHBoxLayout(self.layer_controls)
        slider_row.setContentsMargins(0, 0, 0, 0)
        # 4D data: a chunk row above the layer row; both rows are labelled
        # then. Hidden for 3D data.
        self.lbl_layer_caption = QLabel("Layer")
        self.lbl_chunk_caption = QLabel("Chunk")
        caption_width = 4 + max(
            self.lbl_layer_caption.fontMetrics().horizontalAdvance(text)
            for text in ("Layer", "Chunk")
        )
        for caption in (self.lbl_layer_caption, self.lbl_chunk_caption):
            set_label_role(caption, "hint")
            caption.setFixedWidth(caption_width)
        self.lbl_layer_caption.hide()
        slider_row.addWidget(self.lbl_layer_caption)
        slider_row.addWidget(self.slider, stretch=1)
        slider_row.addSpacing(6)
        slider_row.addWidget(self.spin_layer)
        slider_row.addWidget(self.lbl_layer_info)
        self.chunk_slider = QSlider(Qt.Orientation.Horizontal)
        self.chunk_slider.setTracking(True)
        self.spin_chunk = QSpinBox()
        self.spin_chunk.setToolTip(
            "Displayed chunk (0-based) / number of chunks (↑/↓)"
        )
        set_spin_box_width(self.spin_chunk, 96)
        self.lbl_chunk_info = plain_label()
        self.lbl_chunk_info.setToolTip("Chunk axis value")
        set_label_role(self.lbl_chunk_info, "hint")
        tabular_digits(self.lbl_chunk_info)
        tabular_digits(self.spin_chunk)
        self.btn_all_chunks = QPushButton("All chunks")
        self.btn_all_chunks.setCheckable(True)
        set_button_role(self.btn_all_chunks, "toggle")
        self.btn_all_chunks.setToolTip(
            "On: processing (filters, background, normalising, binning, "
            "XMCD, drift correction…) applies to every chunk of this 4D "
            "dataset. Off: only to the chunk shown. Turning images, flipping "
            "the stack and removing layers always apply to every chunk."
        )
        self.chunk_controls = QWidget()
        chunk_row = QHBoxLayout(self.chunk_controls)
        chunk_row.setContentsMargins(0, 0, 0, 0)
        chunk_row.addWidget(self.lbl_chunk_caption)
        chunk_row.addWidget(self.chunk_slider, stretch=1)
        chunk_row.addSpacing(6)
        chunk_row.addWidget(self.spin_chunk)
        chunk_row.addWidget(self.lbl_chunk_info)
        chunk_row.addWidget(self.btn_all_chunks)
        self.chunk_controls.hide()
        self.lbl_combination_pair = plain_label()
        set_label_role(self.lbl_combination_pair, "heading")
        self.lbl_combination_pair.hide()
        self._combination_metadata_visible = False
        layout.addLayout(toolbar_row)
        layout.addWidget(self.histogram_row)
        layout.addWidget(self.chunk_controls)  # 4D only: the chunk slider
        layout.addWidget(self.layer_controls)  # the layer slider, on top
        layout.addWidget(self.viewer, stretch=1)
        layout.addWidget(self.lbl_combination_pair)
        self.setCentralWidget(panel)

        self.slider.valueChanged.connect(self.set_frame)
        # ←/→ step through the layers, ⇧ by 10; text fields keep the arrows.
        for keys, step in (("Left", -1), ("Right", 1), ("Shift+Left", -10), ("Shift+Right", 10)):
            QShortcut(QKeySequence(keys), self).activated.connect(
                lambda step=step: self.step_layer(step)
            )
        self.spin_layer.valueChanged.connect(self.set_frame)
        self.chunk_slider.valueChanged.connect(self._request_chunk)
        self.spin_chunk.valueChanged.connect(self._request_chunk)
        self.btn_all_chunks.toggled.connect(
            lambda enabled: self.all_chunks_toggled.emit(self.item_id, enabled)
        )
        # ↑/↓ step through the chunks of 4D data, ⇧ by 10. Only while the
        # chunk row is shown: other windows keep the arrow keys for the
        # focused control (the layer slider, a list).
        self._chunk_shortcuts = []
        for keys, step in (("Up", 1), ("Down", -1), ("Shift+Up", 10), ("Shift+Down", -10)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(lambda step=step: self.step_chunk(step))
            shortcut.setEnabled(False)
            self._chunk_shortcuts.append(shortcut)
        self.btn_auto_contrast.clicked.connect(self.auto_contrast)
        self.btn_hist_mean_sigma.clicked.connect(
            self.histogram_mean_3sigma
        )
        self.btn_hist.toggled.connect(
            self._refresh_tight_fit_after_layout_change
        )
        self.btn_hist.toggled.connect(
            self._set_histogram_field_visibility
        )
        self.btn_show_acquisition.clicked.connect(
            lambda: self.source_geometry_requested.emit(self.item_id)
        )
        self.btn_show_profiles.clicked.connect(
            lambda: self.profile_overview_requested.emit(self.item_id)
        )
        self.btn_copy_display.clicked.connect(
            self.copy_displayed_image_to_clipboard
        )
        self.btn_save_graph.clicked.connect(
            lambda: self.save_graph_requested.emit(self.item_id)
        )
        self.complex_key = ComplexKeyItem(self.viewer.hist)
        self.complex_key.place(self.viewer.plot.vb)
        self.viewer.hist.sigLevelsChanged.connect(self.complex_key.refresh)
        self.viewer.hist.gradient.sigGradientChanged.connect(
            self.complex_key.refresh
        )
        self.cmb_show_as.view_chosen.connect(self.set_complex_view)
        self.cmb_show_as.degrees_toggled.connect(self.set_phase_degrees)
        self.cmb_show_as.unwrap_toggled.connect(self.set_unwrap_phase)
        self.cmb_show_as.wheel_toggled.connect(self.set_complex_key_visible)
        self.cmb_show_as.extract_requested.connect(
            lambda: self.extract_complex_requested.emit(self.item_id)
        )
        self.cmb_show_as.phase_ramp_requested.connect(
            lambda: self.phase_ramp_requested.emit(self.item_id)
        )
        # A window shortcut: Qt runs it before the app's key handling, so
        # the Data Browser's ⌘⌫ and Delete keep their meaning there, and
        # Delete still removes a selected measurement mark here.
        self.action_close_and_remove = QAction(
            "Close and remove dataset…", self
        )
        self.action_close_and_remove.setShortcut(
            QKeySequence(CLOSE_AND_REMOVE_SHORTCUT)
        )
        self.action_close_and_remove.setShortcutContext(
            Qt.ShortcutContext.WindowShortcut
        )
        self.action_close_and_remove.triggered.connect(
            lambda: self.close_and_remove_requested.emit(self.item_id)
        )
        self.addAction(self.action_close_and_remove)
        self.chk_lock_levels.toggled.connect(
            self._set_contrast_locked
        )
        self.chk_lock_aspect.toggled.connect(
            self._set_aspect_locked
        )
        self.chk_tight_area.toggled.connect(self._set_tight_area)
        self.signals.roi_changed.connect(self._on_viewer_roi_changed)
        self.signals.line_profile_changed.connect(
            lambda *_: self.line_roi_changed.emit(self.item_id)
        )
        self.signals.line_profile_finished.connect(
            lambda *_: self.line_roi_finished.emit(self.item_id)
        )
        self.signals.drawing_stopped.connect(
            lambda: self.drawing_stopped.emit(self.item_id)
        )
        self._update_complex_controls()
        self.set_frame(0)
        self._set_aspect_locked(self.chk_lock_aspect.isChecked())
        self.load_drawing()
        self.viewer.drawing_layer.changed.connect(self._drawing_records_changed)
        self._update_layer_controls()
        self._update_chunk_controls()

    def grab_display_settings(self) -> dict:
        """What Grab keeps of this window for Apply settings: the display
        range (H_low and H_high) with its Lock tick, the colormap, 1:1 and
        Tight. Nothing else: not the window size, the contrast mode (Auto or
        µ±3σ) or whether Hist is on."""
        levels = self.viewer.hist.getLevels()
        try:
            low, high = (float(value) for value in levels)
        except (TypeError, ValueError):
            low = high = float("nan")
        return {
            "levels": (
                [low, high]
                if np.isfinite(low) and np.isfinite(high) and low < high
                else None
            ),
            "lock_levels": bool(self.chk_lock_levels.isChecked()),
            "gradient": self.viewer.hist.gradient.saveState(),
            "aspect_1_to_1": bool(self.chk_lock_aspect.isChecked()),
            "tight": bool(self.chk_tight_area.isChecked()),
        }

    def apply_grabbed_display_settings(self, settings: dict) -> None:
        """Give this window what Grab kept (grab_display_settings), whatever
        image it shows: the colormap, 1:1 and Tight, the Lock tick and the
        display range. A class map keeps its class colours and levels."""
        if not isinstance(settings, dict) or not settings:
            return
        # Contrast updates wait until the view changes of 1:1 and Tight are
        # done, as when a saved display is restored; the range is set again
        # after them, so it holds with Lock off too until the next layer or
        # view change.
        self._suspend_contrast_updates = True
        self._contrast_update_timer.stop()
        self._tight_contrast_timer.stop()
        try:
            gradient = settings.get("gradient")
            if isinstance(gradient, dict):
                try:
                    self.viewer.hist.gradient.restoreState(gradient)
                except (KeyError, TypeError, ValueError, IndexError):
                    LOGGER.warning("Grabbed colormap not applied: %r", gradient)
                self.viewer.hist.gradient.showTicks(False)
            tight = bool(settings.get("tight", False))
            # Tight keeps the pixels square, so it comes with 1:1.
            aspect = tight or bool(settings.get("aspect_1_to_1", False))
            if self.chk_lock_aspect.isChecked() != aspect:
                self.chk_lock_aspect.setChecked(aspect)
            if self.chk_tight_area.isChecked() != tight:
                self.chk_tight_area.setChecked(tight)
            self.chk_lock_levels.setChecked(
                bool(settings.get("lock_levels", False))
            )
            self._pending_restored_levels = None
            levels = settings.get("levels")
            if isinstance(levels, (list, tuple)) and len(levels) == 2:
                try:
                    low, high = (float(value) for value in levels)
                except (TypeError, ValueError):
                    low = high = float("nan")
                if np.isfinite(low) and np.isfinite(high) and low < high:
                    self._pending_restored_levels = (low, high)
                    self.viewer.hist.setLevels(low, high)
                    self._has_contrast_levels = True
            if apply_class_colors(self):
                self._pending_restored_levels = None  # the class levels
        finally:
            defer_call(self, self._finish_display_restore, 0)

    def _wheel_rotation(self) -> float | None:
        """The rotation at which a color wheel shows the directions of an
        XMLD fit's angles: 0 on an image in the lab, else what makes up for
        the turn the image did not get. None for other images, and for one
        that shows the lab mirrored, where no rotation does. The same for a
        map of directions, whose wheel is mirrored where its image is."""
        from pyathina.xmld_angle import k2_meaning, value_directions

        if is_direction_map(self.stack):
            directions = directions_on_image(self.stack)
            return None if directions is None else round(directions[1], 2) + 0.0
        directions = value_directions(self.stack) if k2_meaning(self.stack) == "angle" else None
        if directions is None or not directions[0]:
            return None
        return round(directions[1], 2) + 0.0

    def _wheel_directions(self) -> tuple[bool, bool]:
        """Whether the image is a map of directions, and whether it shows them
        mirrored (flipped since)."""
        directions = directions_on_image(self.stack)
        return is_direction_map(self.stack), directions is not None and not directions[0]

    def _wheel_degree(self) -> float:
        """One degree in the unit of the values shown, for the color wheel:
        on a map in radians every direction had the color of an end."""
        from pyathina.angle_histogram import guess_angle_unit

        if self.is_complex and self.complex_view == "phase":
            unit = complex_data.phase_units(self.phase_degrees)
        else:
            unit = str(self.stack.data_array.attrs.get("units", "") or "").strip().casefold()
        if unit in {"mrad", "milliradian", "milliradians"}:
            return 1000.0 * np.pi / 180.0
        # Without a unit from the levels: a wheel needs those of a map in
        # degrees to span many of them.
        radians = guess_angle_unit(self.viewer.hist.getLevels(), unit) == "radians"
        return np.pi / 180.0 if radians else 1.0

    def _wheel_range(self) -> tuple[float, float]:
        """The first and last value a new color wheel starts with: -90 and
        90, but on the map of an XMLD fit whose constraints kept K2 in another
        half turn that one, as 0 to 180 (the wheel had no color of such a map
        for the directions above 90°). A map of directions goes once round."""
        from pyathina.xmld_angle import k2_period

        if is_direction_map(self.stack):
            return whole_turn(self.stack) or (-180.0, 180.0)
        if is_xmld_k2_map(self.stack) and k2_period(self.stack) == 180:
            values, degree = np.asarray(self.stack.data), self._wheel_degree()
            low = np.fmin.reduce(values, axis=None) / degree
            high = np.fmax.reduce(values, axis=None) / degree
            for first in (-90.0, 0.0, -45.0, 45.0, 90.0, -180.0, -135.0):
                # (π in single precision is above π)
                if first - 0.05 <= low and high <= first + 180.05:
                    return first, first + 180.0
        return -90.0, 90.0

    def _wheel_note(self) -> str:
        """What the color wheel's dialog says of an XMLD fit's map whose
        values are not the directions seen: a phase, or the light's angle on
        an image that is not in the lab. Of a map of directions: where its 0°
        is."""
        if is_direction_map(self.stack):
            return place_note(self.stack)
        from pyathina.xmld_angle import (
            degrees_text,
            is_joined_phase,
            k2_meaning,
            turn_not_made,
            value_directions,
            zero_of_the_lab,
        )

        meaning = k2_meaning(self.stack)
        if meaning == "phase":
            return (
                "This map holds a fit's phase, not the light's angle: its values are\n"
                "no directions. Fit the stack again (Magnetism > Fit XMLD Map…)."
            )
        if self._wheel_rotation():
            left = turn_not_made(self.stack)
            if left is not None:
                return f"Set by the fit: this image was not turned by FoVRot ({degrees_text(left)})."
            return f"This image lies turned: 0° of the lab is at {degrees_text(self._wheel_rotation())} on it."
        if meaning == "angle" and value_directions(self.stack) not in (None, (True, 0.0)):
            return (
                "This map is not in the lab: its values are not the directions seen.\n"
                "Fit the stack again (Magnetism > Fit XMLD Map…)."
            )
        if is_joined_phase(self.stack):
            return (
                "This map was made of a fit's phase, which need not be the light's angle.\n"
                "For directions, fit the stack again (Magnetism > Fit XMLD Map…)."
            )
        return zero_of_the_lab(self.stack)

    # ------------------------------------------------------------ arrow map
    def show_arrow_map(self, arrows, settings: dict, grid=None) -> None:
        """Draw the arrows of an arrow map (pyathina.arrow_map) over the
        image; ``settings`` are kept with saved graphs and the layout;
        ``grid``: the block borders to show (x and y, axis units), or None."""
        from pyathina.arrow_map import ArrowMapItem

        if self.arrow_map_item is None:
            self.arrow_map_item = ArrowMapItem()
            # Not counted in the view's range (Auto range, fitting the image).
            self.viewer.plot.addItem(self.arrow_map_item, ignoreBounds=True)
        self.arrow_map_item.set_arrows(
            arrows,
            line_width=float(settings.get("line_width", 2.0)),
            outline=settings.get("colour_mode") == "single",
            grid=grid,
        )
        self.arrow_map_settings = dict(settings)

    def clear_arrow_map(self, *, keep_settings: bool = False) -> None:
        """No arrows (``keep_settings``: until the arrow map can be drawn
        again, as when its angle map is being changed)."""
        if self.arrow_map_item is not None:
            self.arrow_map_item.clear()
        if not keep_settings:
            self.arrow_map_settings = None

    @property
    def arrow_count(self) -> int:
        item = self.arrow_map_item
        return 0 if item is None else int(getattr(item, "arrow_count", 0))

    def display_state(self) -> dict:
        """Capture the image appearance separately from numerical data."""
        levels = self.viewer.hist.getLevels()
        state = {
            "levels": list(levels) if levels is not None else None,
            "gradient": self.viewer.hist.gradient.saveState(),
            "contrast_mode": self._contrast_mode,
            "lock_contrast": self.chk_lock_levels.isChecked(),
            "hist_visible": self.btn_hist.isChecked(),
            "aspect_locked": self.chk_lock_aspect.isChecked(),
            "tight_display": self.chk_tight_area.isChecked(),
        }
        if self.is_complex:
            state["complex"] = {
                "view": self.complex_view,
                "phase_degrees": self.phase_degrees,
                "unwrap_phase": self.unwrap_phase,
                "key": self.show_complex_key,
                "gradient_before": self._gradient_before_complex,
                "contrast_mode_before": self._contrast_mode_before_phase,
            }
        return state

    def restore_display_state(self, state: dict) -> None:
        if not isinstance(state, dict) or not state:
            return
        self._suspend_contrast_updates = True
        self._contrast_update_timer.stop()
        self._tight_contrast_timer.stop()
        try:
            self._restore_complex_state(state.get("complex"))
            self._contrast_mode = state.get("contrast_mode", self._contrast_mode)
            self.chk_lock_levels.setChecked(bool(state.get("lock_contrast", False)))
            self.btn_hist.setChecked(bool(state.get("hist_visible", False)))
            self.chk_lock_aspect.setChecked(bool(state.get("aspect_locked", False)))
            self.chk_tight_area.setChecked(bool(state.get("tight_display", False)))
            if isinstance(state.get("gradient"), dict):
                self.viewer.hist.gradient.restoreState(state["gradient"])
                self.viewer.hist.gradient.showTicks(False)
            levels = state.get("levels")
            self._pending_restored_levels = None
            if levels is not None and len(levels) == 2:
                low, high = map(float, levels)
                if np.isfinite(low) and np.isfinite(high) and low < high:
                    self._pending_restored_levels = (low, high)
                    self.viewer.hist.setLevels(low, high)
                    self._has_contrast_levels = True
        finally:
            # Apply again after queued geometry changes, before enabling the
            # normal contrast updates for subsequent user navigation.
            defer_call(self, self._finish_display_restore, 0)

    def _finish_display_restore(self) -> None:
        self._contrast_update_timer.stop()
        self._tight_contrast_timer.stop()
        levels = getattr(self, "_pending_restored_levels", None)
        if levels is not None:
            self.viewer.hist.setLevels(*levels)
            # The levels of the pixels in view: a view change that shows
            # the same pixels keeps them, as levels typed in the window.
            self._contrast_region = self.viewer.contrast_region_key()
        self._pending_restored_levels = None
        self._suspend_contrast_updates = False

    def apply_display_defaults(self, defaults: dict) -> None:
        """Apply validated user-level display preferences to this window."""
        if not isinstance(defaults, dict):
            return
        try:
            width = max(480, int(defaults.get("width", self.width())))
            height = max(420, int(defaults.get("height", self.height())))
        except (TypeError, ValueError):
            width, height = self.width(), self.height()
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, max(480, available.width()))
            height = min(height, max(420, available.height()))
        aspect_locked = bool(defaults.get("use_aspect_default") and defaults.get("aspect_1_to_1"))
        tight_area = False
        contrast_mode = str(
            defaults.get("contrast_mode", "mean_sigma")
        )
        if contrast_mode not in {"auto", "mean_sigma"}:
            contrast_mode = "mean_sigma"

        self._tight_resize_timer.stop()
        self.resize(width, height)
        if contrast_mode != self._contrast_mode:
            # The image is drawn already, with the levels of the other range.
            self._contrast_mode = contrast_mode
            self._update_visible_contrast(force=True)
        colormap = defaults.get("colormap")
        if is_direction_map(self.stack) and colormap != "twilight_shifted":
            colormap = "cyclic"  # -180° and 180° are one direction, and one color
        if colormap:
            if colormap == "twilight_shifted":
                from pyathina.colormaps import twilight_shifted
                self.viewer.hist.gradient.setColorMap(twilight_shifted())
            else:
                try:
                    self.viewer.hist.gradient.loadPreset(str(colormap))
                except KeyError:
                    LOGGER.warning("Unknown default colormap: %s", colormap)
            self.viewer.hist.gradient.showTicks(False)
        self.btn_hist.setChecked(bool(defaults.get("histogram_visible", False)))
        self.chk_lock_levels.setChecked(
            bool(defaults.get("lock_contrast", False))
        )
        apply_class_colors(self)  # a class map keeps its class colors
        with signals_blocked(self.chk_lock_aspect):
            self.chk_lock_aspect.setChecked(aspect_locked)
        self.viewer.set_aspect_locked(aspect_locked)
        with signals_blocked(self.chk_tight_area):
            self.chk_tight_area.setChecked(tight_area)
        if tight_area:
            # Saved viewer dimensions describe the previous toolbar/histogram
            # layout. Restoring them asynchronously would undo the initial
            # tight window geometry immediately after the window is shown.
            if self.isVisible():
                self._set_tight_area(True)
            return
        try:
            viewer_width = max(320, int(defaults["viewer_width"]))
            viewer_height = max(240, int(defaults["viewer_height"]))
        except (KeyError, TypeError, ValueError):
            return
        if not self._tight_resize_ready:
            # Not shown yet: the launch layout starts from this canvas. (A
            # later resize would override a layout restored after opening.)
            self._launch_viewer_size = (viewer_width, viewer_height)
            return
        defer_call(self, lambda: self._resize_for_viewer_area(
                viewer_width,
                viewer_height,
            ), 0)

    def _resize_for_viewer_area(
        self,
        viewer_width: int,
        viewer_height: int,
    ) -> None:
        """Resize the frame so its image viewer matches a saved canvas."""
        width = self.width() + int(viewer_width) - self.viewer.width()
        height = self.height() + int(viewer_height) - self.viewer.height()
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())
        width = max(self.minimumSizeHint().width(), width)
        height = max(self.minimumSizeHint().height(), height)
        self._tight_resize_timer.stop()
        self._tight_resize_running = True
        try:
            self.resize(width, height)
        finally:
            self._tight_resize_running = False
            self._tight_resize_timer.stop()

    def _set_aspect_locked(self, locked: bool) -> None:
        self.viewer.set_aspect_locked(locked)
        if not locked and self.chk_tight_area.isChecked():
            self.chk_tight_area.setChecked(False)

    def _set_tight_area(self, enabled: bool) -> None:
        if enabled:
            self._tight_resize_ready = True
            if not self.chk_lock_aspect.isChecked():
                self.chk_lock_aspect.setChecked(True)
            self.viewer.fit_tight()  # a zoomed view keeps its area
            self._schedule_tight_area_resize()
        else:
            self._tight_resize_timer.stop()
            self._tight_contrast_timer.stop()

    def _tight_display_became_ready(self) -> None:
        """Run the initial tight pass after the shown layout has settled."""
        self._tight_resize_ready = True
        if self.chk_tight_area.isChecked():
            # set_frame() already fitted the image range. Only correct the
            # window geometry here; a delayed view fit could overwrite a zoom,
            # linked range, or saved view applied just after opening.
            self._tight_resize_timer.stop()
            self._apply_tight_area_resize()
        else:
            self._apply_launch_layout()

    def _square_pixel_ratio(self) -> float | None:
        """Width/height of the image, if it should open with square pixels:
        both axes in the same units and not extremely elongated."""
        if self.viewer.current_image is None:
            return None
        if not same_unit(self.stack.axis_units("x"), self.stack.axis_units("y")):
            return None  # e.g. energy against momentum: fill the window
        rect = self.viewer._image_rect()
        width, height = abs(float(rect.width())), abs(float(rect.height()))
        if not (width > 0.0 and height > 0.0):
            return None
        ratio = width / height
        limit = LAUNCH_MAX_ELONGATION
        return ratio if 1.0 / limit <= ratio <= limit else None

    def _apply_launch_layout(self) -> None:
        """Open 1:1 with the window hugging the image.

        This happens once, when the window first appears. Nothing stays
        locked and the 1:1 and Tight boxes are left as they are, so later
        resizing and zooming behave as before.
        """
        self.viewer.settle_axis_sizes()
        plot = self.viewer.plot.vb.sceneBoundingRect()
        plot_width, plot_height = float(plot.width()), float(plot.height())
        if min(plot_width, plot_height) <= 0.0:
            return
        # The canvas to fill: the default one, or the saved one.
        canvas_width, canvas_height = plot_width, plot_height
        if self._launch_viewer_size is not None:
            canvas_width += self._launch_viewer_size[0] - self.viewer.width()
            canvas_height += self._launch_viewer_size[1] - self.viewer.height()
            self._launch_viewer_size = None
        ratio = self._square_pixel_ratio()
        start_width, start_height = self.width(), self.height()
        wrapped = 0  # extra toolbar height at the new width
        for _attempt in range(3):
            box_width, box_height = canvas_width, canvas_height - wrapped
            if ratio is not None:
                # The largest image of this shape inside that canvas.
                box_width = min(box_width, box_height * ratio)
                box_height = box_width / ratio
            width = start_width + round(box_width - plot_width)
            growth = self._toolbar_growth(width - start_width)
            if growth == wrapped:
                break
            wrapped = growth
        height = start_height + round(box_height - plot_height) + wrapped
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())
        minimum = self.minimumSizeHint()
        width = max(width, minimum.width())
        height = max(height, minimum.height())
        wrapped = self._toolbar_growth(width - start_width)
        if (width, height) != (start_width, start_height):
            self.resize(width, height)
        if ratio is not None:
            self._show_square_pixels(
                plot_width + self.width() - start_width,
                plot_height + self.height() - start_height - wrapped,
            )

    def _toolbar_growth(self, width_change: int) -> int:
        """How much taller the wrapping toolbar and histogram rows get if the
        window width changes by ``width_change``, with the "Active" badge
        shown."""
        available = self.toolbar.width() + width_change
        self.lbl_active.ensurePolished()  # its size, also while hidden
        growth = self.toolbar.layout().height_for_width(
            available, shown=(self.lbl_active,)
        ) - self.toolbar.height()
        row = self.histogram_row
        if not row.isHidden():
            growth += (
                row.layout().heightForWidth(row.width() + width_change)
                - row.height()
            )
        return growth

    def _show_square_pixels(self, plot_width: float, plot_height: float) -> None:
        """Where the window could not take the image's shape (minimum size),
        widen the view range instead of stretching the image."""
        rect = self.viewer._image_rect()
        width, height = abs(float(rect.width())), abs(float(rect.height()))
        if min(plot_width, plot_height) <= 0.0:
            return
        units_per_pixel = max(width / plot_width, height / plot_height)
        span_x = units_per_pixel * plot_width
        span_y = units_per_pixel * plot_height
        if abs(span_x / width - 1.0) < 0.01 and abs(span_y / height - 1.0) < 0.01:
            return  # the window fits the image
        center = rect.center()
        self.viewer.plot.vb.setRange(
            xRange=(center.x() - span_x / 2.0, center.x() + span_x / 2.0),
            yRange=(center.y() - span_y / 2.0, center.y() + span_y / 2.0),
            padding=0.0,
            update=True,
            disableAutoRange=True,
        )

    def _refresh_tight_fit_after_layout_change(self, *_args) -> None:
        """Reapply tight fitting after histogram geometry changes."""
        if not self.chk_tight_area.isChecked():
            return
        # The graphics layout updates after the toggle signal returns. Fit the
        # view on the next event-loop pass and let the existing delayed resize
        # use the histogram's settled width.
        defer_call(self, self.viewer.fit_tight, 0)
        self._schedule_tight_area_resize("width")

    def _schedule_tight_area_resize(self, axis: str | None = None) -> None:
        if axis in {"width", "height"}:
            self._tight_resize_axis = axis
        self._tight_resize_timer.start()

    def _apply_tight_area_resize(self) -> None:
        if (
            self._tight_resize_running
            or not self.chk_tight_area.isChecked()
            or not self.chk_lock_aspect.isChecked()
            or self.viewer.current_image is None
        ):
            return
        image_rect = self.viewer.tight_area()  # the area zoomed to, or all
        image_width = abs(float(image_rect.width()))
        image_height = abs(float(image_rect.height()))
        plot_rect = self.viewer.plot.vb.sceneBoundingRect()
        plot_width = float(plot_rect.width())
        plot_height = float(plot_rect.height())
        if min(image_width, image_height, plot_width, plot_height) <= 0.0:
            return
        desired_ratio = image_width / image_height
        current_ratio = plot_width / plot_height
        if abs(current_ratio / desired_ratio - 1.0) <= 0.035:
            return
        width = self.width()
        height = self.height()
        width_candidate = round(
            width + plot_height * desired_ratio - plot_width
        )
        height_candidate = round(
            height + plot_width / desired_ratio - plot_height
        )
        screen = self.screen() or QApplication.primaryScreen()
        maximum_width = 1_000_000
        maximum_height = 1_000_000
        if screen is not None:
            available = screen.availableGeometry().adjusted(12, 12, -12, -12)
            maximum_width = available.width()
            maximum_height = available.height()
        minimum_width = self.minimumSizeHint().width()
        minimum_height = self.minimumSizeHint().height()
        width_candidate = min(
            maximum_width,
            max(minimum_width, width_candidate),
        )
        height_candidate = min(
            maximum_height,
            max(minimum_height, height_candidate),
        )
        width_plot = plot_width + (width_candidate - width)
        height_plot = plot_height + (height_candidate - height)
        width_error = abs(width_plot / plot_height / desired_ratio - 1.0)
        height_error = abs(
            plot_width / max(height_plot, 1.0) / desired_ratio - 1.0
        )
        if (
            self._tight_resize_axis == "height"
            and height_error <= width_error * 1.15
        ):
            target_width, target_height = width, height_candidate
        elif (
            self._tight_resize_axis == "width"
            and width_error <= height_error * 1.15
        ):
            target_width, target_height = width_candidate, height
        elif width_error < height_error:
            target_width, target_height = width_candidate, height
        else:
            target_width, target_height = width, height_candidate
        if abs(target_width - width) < 2 and abs(target_height - height) < 2:
            return
        self._tight_resize_running = True
        previous_suspend = self._suspend_contrast_updates
        self._suspend_contrast_updates = True
        try:
            self.resize(target_width, target_height)
        finally:
            self._suspend_contrast_updates = previous_suspend
            self._contrast_update_timer.stop()
            self._tight_resize_running = False
        self._tight_contrast_timer.start()

    @staticmethod
    def _without_profile_marks(records) -> list[dict]:
        """Drawing records without the saved profiles' marks (those are
        the image's, in every window)."""
        return [
            record for record in normalize_records(records)
            if record.get("kind") != PROFILE_KIND
        ]

    @property
    def shows_image_drawing(self) -> bool:
        """Whether the window shows and edits the image's own drawing (the
        first window open on the image), not one of its own."""
        return self.own_drawing is None

    def use_own_drawing(self, records) -> None:
        """Draw apart from the image: show ``records`` as the window's own
        drawing (a second window of the image, or one restored as such)."""
        self.own_drawing = self._without_profile_marks(records)
        self.load_drawing()

    def renumber_own_layers(self, layers: list[int]) -> None:
        """The stack's layers changed order or number (``layers``: the old
        number of each layer it has now): the marks of the window's own
        drawing go with their layers, as the image's own do."""
        if not self.own_drawing:
            return
        self.own_drawing = marks_on_layers(self.own_drawing, layers)
        self.load_drawing()

    def use_image_drawing(self) -> None:
        """Show and edit the image's own drawing (kept in its metadata)."""
        self.own_drawing = None
        self.load_drawing()

    def drawing_records(self) -> list[dict]:
        """What the window shows as its drawing, without the saved
        profiles' marks: the image's or its own."""
        if self.own_drawing is None:
            return saved_records(self.stack.data_array.attrs)
        return copy.deepcopy(self.own_drawing)

    def rescale_own_drawing(self, old_axes, new_axes) -> None:
        """Set scaling of the image (``old_axes`` and ``new_axes``: its x
        and y values before and after): the window's own drawing stays on
        its pixels, as the image's does."""
        if not self.own_drawing:
            return
        units = self._measurement_units()
        moved = rescaled_drawing(
            with_drawing({}, self.own_drawing, units), old_axes, new_axes, units
        )
        if moved is not None:
            self.own_drawing = saved_records(moved)
            self.load_drawing()

    def load_drawing(self) -> None:
        """Show the drawing: the image's saved one (text, shapes, scale
        bars, color wheels (one saved before they were drawing objects shows
        as one) and measurement marks), or the window's own, and the marks
        of the image's saved profiles (under the rest). Unchanged records
        are left alone, so the order, selection and undo steps stay."""
        saved = self.drawing_records()
        layer = self.viewer.drawing_layer
        layer.x_units = self.stack.axis_units("x").strip()
        layer.mark_units = self._measurement_units()
        layer.current_layer = int(self.current_index)
        provider = self.profile_marks
        if callable(provider):
            marks = [
                self.viewer.profile_mark_record(
                    mark.pop("mark_id"), mark.pop("geometry"), **mark
                )
                for mark in (dict(spec) for spec in provider())
            ]
            saved = [mark for mark in marks if mark is not None] + saved

        def by_id(records) -> dict:
            return {record["id"]: record for record in records}

        shown = {item.object_id: item.record for item in layer.items()}
        if by_id(saved) != shown or [record["id"] for record in saved] != [
            item.object_id for item in layer.items()
        ]:
            layer.set_records(saved)
        else:
            layer.relayout()  # labels follow the units

    def _drawing_records_changed(self, records) -> None:
        """The drawing or a mark changed: keep it with the dataset, or with
        the window when it draws apart (the saved profiles' marks go to the
        dataset either way)."""
        self._update_marking_buttons()
        if self.own_drawing is not None:
            self.own_drawing = self._without_profile_marks(records)
        self.drawing_changed.emit(self.item_id, records)

    def measurement_marks(self) -> list[dict]:
        """The measurement marks on the image (every layer), in the saved
        format of pyathina.measurement_marks, oldest first."""
        units = self._measurement_units()
        return [
            drawing_to_mark(record, units)
            for record in self.viewer.drawing_layer.mark_records()
        ]

    def start_measurement(self, mode: str) -> None:
        self._measurement_mode = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        self.viewer.show_measurement(self._measurement_mode)
        self._update_measurement_report()
        self._update_marking_buttons()
        if not self.measurement_report.isVisible():
            self.measurement_report.show()
            self.measurement_report.raise_()

    def set_measurement_reciprocal(
        self,
        reciprocal: bool,
        *,
        two_pi: bool | None = None,
    ) -> None:
        self._measurement_reciprocal = bool(reciprocal)
        if two_pi is not None:
            self._measurement_two_pi = bool(two_pi)
        self._update_measurement_report()

    def stop_measurement(self) -> None:
        self.viewer.hide_measurement()

    def set_measurement_scale(self, value: float) -> None:
        raw = self.measurement_values()["raw_distance"]
        if raw <= 0.0:
            raise ValueError(
                "The two main crosshairs must be at different positions."
            )
        scaled_value = float(value)
        if not np.isfinite(scaled_value) or scaled_value <= 0.0:
            raise ValueError("Scale distance must be a positive number.")
        self._measurement_scale = scaled_value / raw
        self._measurement_scale_reference = scaled_value
        self._update_measurement_report()

    def rescale_measurement(self, old_axes, new_axes) -> None:
        """Set scaling of the image (``old_axes`` and ``new_axes``: its x and
        y values before and after): the Measure cursors stay on their
        pixels, and a calibration (Set scale…) keeps the distance it gives
        them, as calibrated marks do."""
        map_x = coordinate_map(old_axes[0], new_axes[0])
        map_y = coordinate_map(old_axes[1], new_axes[1])
        if map_x is None or map_y is None:
            return
        first, second = self.viewer.measurement_points()[:2]
        if self._measurement_scale != 1.0:
            old = math.dist(first, second)
            new = math.dist(
                (map_x(first[0]), map_y(first[1])),
                (map_x(second[0]), map_y(second[1])),
            )
            if old > 0.0 and new > 0.0 and math.isfinite(old / new):
                self._measurement_scale *= old / new
        self.viewer.remap_measurement(map_x, map_y)
        self._update_measurement_report()

    def rescale_selections(self, old_axes, new_axes, zoomed: QRectF | None) -> None:
        """Set scaling of the image: the area, the line and the XPS markers
        stay on their pixels too, and so does the view (``zoomed``: the area
        it was zoomed to before), which had none of the image in it."""
        map_x = coordinate_map(old_axes[0], new_axes[0])
        map_y = coordinate_map(old_axes[1], new_axes[1])
        if map_x is None or map_y is None:
            return
        self.viewer.remap_selections(map_x, map_y)
        if zoomed is not None:
            corners = (
                QPointF(map_x(point.x()), map_y(point.y()))
                for point in (zoomed.topLeft(), zoomed.bottomRight())
            )
            self.viewer.plot.vb.setRange(rect=QRectF(*corners).normalized(), padding=0.0)

    def measurement_values(self) -> dict:
        first, second, corner = self.viewer.measurement_points()
        values = mark_values(
            [first, second, corner],
            self._measurement_scale,
            self._measurement_two_pi,
        )
        values["points"] = [first, second, corner]
        return values

    def _measurement_units(self) -> str:
        return mark_units(self.stack.axis_units("x"), self.stack.axis_units("y"))

    @staticmethod
    def _measurement_number(value: float) -> str:
        return "∞" if not np.isfinite(value) else f"{value:.7g}"

    def _update_measurement_report(self) -> None:
        if not self.viewer.measurement_targets[0].isVisible():
            return
        values = self.measurement_values()
        unit = self._measurement_units()
        suffix = f" {unit}" if unit else ""
        scaled_unit = scaled_units(unit, self._measurement_scale)
        scaled_suffix = f" {scaled_unit}" if scaled_unit else ""
        first, second, corner = values["points"]
        html_suffix = html_text(suffix)
        positions = [
            '<span style="color:#d32f2f"><b>Cursor 1</b>: '
            f"x={self._measurement_number(first[0])}{html_suffix}, "
            f"y={self._measurement_number(first[1])}{html_suffix}</span>",
            '<span style="color:#1976d2"><b>Cursor 2</b>: '
            f"x={self._measurement_number(second[0])}{html_suffix}, "
            f"y={self._measurement_number(second[1])}{html_suffix}</span>",
        ]
        if self._measurement_mode == "angle":
            positions.append(
                '<span style="color:#d81b60"><b>Angle corner</b>: '
                f"x={self._measurement_number(corner[0])}{html_suffix}, "
                f"y={self._measurement_number(corner[1])}{html_suffix}</span>"
            )
        lines = [
            "Original axes:",
            "  distance = "
            f"{self._measurement_number(values['raw_distance'])}{suffix}",
            f"  Δx = {self._measurement_number(values['raw_dx'])}{suffix}",
            f"  Δy = {self._measurement_number(values['raw_dy'])}{suffix}",
        ]
        if self._measurement_reciprocal:
            inverse_unit = f" {reciprocal_units(scaled_unit)}" if scaled_unit else ""
            prefix = "2π/" if self._measurement_two_pi else "1/"
            lines.extend(
                [
                    f"Reciprocal scale ({prefix}distance):",
                    "  R distance = "
                    f"{self._measurement_number(values['reciprocal_distance'])}"
                    f"{inverse_unit}",
                    "  R horizontal = "
                    f"{self._measurement_number(values['reciprocal_dx'])}"
                    f"{inverse_unit}",
                    "  R vertical = "
                    f"{self._measurement_number(values['reciprocal_dy'])}"
                    f"{inverse_unit}",
                ]
            )
        else:
            lines.extend(
                [
                    "Scaled direct distance:",
                    "  D distance = "
                    f"{self._measurement_number(values['scaled_distance'])}"
                    f"{scaled_suffix}",
                    "  D horizontal = "
                    f"{self._measurement_number(values['scaled_dx'])}{scaled_suffix}",
                    "  D vertical = "
                    f"{self._measurement_number(values['scaled_dy'])}{scaled_suffix}",
                ]
            )
        if self._measurement_mode == "angle":
            angle = values["angle_degrees"]
            lines.append(
                "Angle = "
                + (
                    "undefined"
                    if angle is None
                    else f"{self._measurement_number(angle)}°"
                )
            )
        self.measurement_report.set_report(
            self._measurement_mode,
            "\n".join(lines),
            "<br>".join(positions),
        )

    def measurement_label(self, mode: str) -> str:
        values = self.measurement_values()
        if str(mode) == "angle":
            angle = values["angle_degrees"]
            return (
                "Angle undefined"
                if angle is None
                else f"{angle:.6g}°"
            )
        prefix = "R" if self._measurement_reciprocal else "D"
        value = (
            values["reciprocal_distance"]
            if self._measurement_reciprocal
            else values["scaled_distance"]
        )
        unit = scaled_units(self._measurement_units(), self._measurement_scale)
        if self._measurement_reciprocal:
            unit = reciprocal_units(unit)
        return (
            f"{prefix} = {self._measurement_number(value)}"
            + (f" {unit}" if unit else "")
        )

    def save_measurement_mark(self, mode: str, note: str = "") -> dict:
        """Keep the measurement on the image as a mark: a drawing object
        on this layer whose value follows its points (Edit, or the drawing
        tools, move, relabel and delete it)."""
        measurement_type = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        values = self.measurement_values()
        record = {
            "id": uuid4().hex,
            "type": measurement_type,
            "points": [
                [float(x), float(y)]
                for x, y in values["points"][
                    : 3 if measurement_type == "angle" else 2
                ]
            ],
            "name": "",
            "note": str(note).strip(),
            "space": (
                "reciprocal" if self._measurement_reciprocal else "direct"
            ),
            "inverse_two_pi": bool(self._measurement_two_pi),
            "scale_factor": float(self._measurement_scale),
            "layer": int(self.current_index),
            "created_utc": now_utc(),
        }
        layer = self.viewer.drawing_layer
        object_id = layer.add_record(mark_to_drawing(record), select=False)
        saved = layer.item(object_id).record if object_id else None
        if saved is None:
            return record
        record = drawing_to_mark(saved, self._measurement_units())
        self.measurement_saved.emit(self.item_id, record)
        return record

    def clear_measurement_annotations(self) -> None:
        """Remove every mark, on every layer (⌘Z in the drawing tools
        brings them back)."""
        layer = self.viewer.drawing_layer
        layer.remove_objects([record["id"] for record in layer.mark_records()])
        self._update_marking_buttons()

    def undo_measurement_annotation(self) -> dict | None:
        """Remove the last saved mark (from the image and metadata)."""
        marks = self.measurement_marks()
        if not marks:
            return None
        latest = max(
            range(len(marks)),
            key=lambda index: (str(marks[index].get("created_utc", "")), index),
        )
        self.viewer.drawing_layer.remove_objects([marks[latest]["id"]])
        self._update_marking_buttons()
        return marks[latest]

    def _measurement_angle_toggled(self, enabled: bool) -> None:
        mode = "angle" if enabled else "distance"
        self.start_measurement(mode)
        self.measurement_mode_changed.emit(self.item_id, mode)

    def _update_marking_buttons(self) -> None:
        self.measurement_report.set_markings_available(
            True, len(self.viewer.drawing_layer.mark_records())
        )

    def set_active_indicator(self, active: bool) -> None:
        self._badge_active = bool(active)
        self._update_badge()

    def set_linked_indicator(self, partner: str | None) -> None:
        """Show that the window's view is linked (View > Linked View) to
        that of the window showing ``partner``, or not (None)."""
        self._badge_partner = None if partner is None else str(partner)
        self._update_badge()

    def _update_badge(self) -> None:
        """The badge at the right end of the toolbar: "Active", "Active/L",
        "L", or none."""
        active, partner = self._badge_active, self._badge_partner
        if active:
            text = "Active/L" if partner is not None else "Active"
        else:
            text = "L" if partner is not None else ""
        tips = [ACTIVE_BADGE_TIP] if active else []
        if partner is not None:
            tips.append(
                f"Linked view with {partner}: zoom and pan follow each other "
                "(View > Linked View)."
            )
        if text:
            self.lbl_active.setText(text)
            self.lbl_active.setToolTip(" ".join(tips))
        self.lbl_active.setVisible(bool(text))

    def set_analysis_annotation(
        self,
        *,
        available: bool,
        color: str = "#000000",
    ) -> None:
        self.btn_show_acquisition.setVisible(bool(available))
        if available:
            self.btn_show_acquisition.setStyleSheet(
                f"border: 2px solid {str(color)};"
            )
        else:
            self.btn_show_acquisition.setStyleSheet("")

    def set_saved_profiles_available(self, available: bool) -> None:
        self.btn_show_profiles.setVisible(bool(available))

    @contextmanager
    def exporting_figure(self) -> Iterator[None]:
        """For the moment the window is laid out at an export size: its
        contrast does not follow the visible area and a linked window does
        not follow its view (the view range changes and comes back)."""
        suspended = self._suspend_contrast_updates
        self._suspend_contrast_updates = True
        self.is_exporting_figure = True
        try:
            yield
        finally:
            self.is_exporting_figure = False
            self._suspend_contrast_updates = suspended

    def figure_metadata(self) -> dict[str, str]:
        """What an exported figure records of where it comes from."""
        metadata = {
            "Dataset": self.usual_title,
            "ItemId": str(self.item_id),
            "DisplayedLayer": str(self.current_index),
            "SourcePath": str(self.stack.source_path or ""),
        }
        info = getattr(self.stack, "chunk_info", None)
        if info is not None and info.count > 1:
            metadata["Chunk"] = str(info.index)
        if self.is_complex:
            metadata["ShownAs"] = self.shown_as_text()
        return metadata

    def measure_figure(
        self, settings: figure_export.FigureSettings
    ) -> figure_export.FigureLayout:
        """The size a figure of the window would have."""
        with self.exporting_figure():
            return figure_export.measure(self.viewer, settings)

    def write_figure(
        self, path: str | Path, settings: figure_export.FigureSettings
    ) -> tuple[Path, figure_export.FigureLayout]:
        """Export the window as a figure (figure_export.write_figure)."""
        with self.exporting_figure():
            return figure_export.write_figure(
                self.viewer,
                path,
                settings,
                title=self.windowTitle(),
                metadata=self.figure_metadata(),
            )

    def _render_displayed_image(self, width: int):
        """The window's graph as on screen, ``width`` pixels wide (Copy)."""
        # The drawing is exported, its selection handles are not.
        self.viewer.drawing_layer.set_decorations_visible(False)
        try:
            image = displayed_picture(self.viewer, width)
        finally:
            self.viewer.drawing_layer.set_decorations_visible(True)
        image.setText("Software", "athina")
        image.setText("Dataset", self.usual_title)
        image.setText("ItemId", self.item_id)
        image.setText("DisplayedLayer", str(self.current_index))
        if self.is_complex:
            image.setText("ShownAs", self.shown_as_text())
        image.setText(
            "SourcePath",
            str(self.stack.source_path or ""),
        )
        image.setText(
            "AxisMetadata",
            json.dumps(
                {
                    axis: {
                        "values": np.asarray(
                            self.stack.data_array.coords[axis].values
                        ).tolist(),
                        "attrs": dict(
                            self.stack.data_array.coords[axis].attrs
                        ),
                    }
                    for axis in ("z", "y", "x")
                },
                default=str,
            ),
        )
        return image

    def _square_figure(self) -> bool:
        """Whether an exported figure should keep the pixels square: the
        x and y axes in the same units, or 1:1 on."""
        one_unit = same_unit(self.stack.axis_units("x"), self.stack.axis_units("y"))
        return one_unit or self.chk_lock_aspect.isChecked()

    def _axis_font_pt(self) -> float:
        font = self.viewer.plot.getAxis("left").style["tickFont"] or self.font()
        if font.pointSizeF() > 0:
            return round(float(font.pointSizeF()), 1)
        return round(
            font.pixelSize() * figure_export.POINTS_PER_INCH
            / figure_export.screen_dpi(self.viewer),
            1,
        )

    def export_graphics(self) -> bool:
        """Export graphics… (⇧⌘E), as Igor's Save Graphics: the graph at
        the size, resolution and text size chosen in the dialog, as PNG,
        TIFF, JPEG, PDF or SVG (figure_export)."""
        settings = app_settings()
        remembered = settings.value(GRAPHICS_EXPORT_SETTINGS_KEY, None)
        try:
            remembered = json.loads(str(remembered)) if remembered else None
        except ValueError:
            remembered = None
        folder = export_folder()
        dialog = ExportGraphicsDialog(
            folder / file_name(self.windowTitle(), "image"),
            window_size_pt=figure_export.window_size_pt(self.viewer),
            window_font_pt=self._axis_font_pt(),
            square_pixels=self._square_figure(),
            measure=self.measure_figure,
            remembered=remembered if isinstance(remembered, dict) else None,
            title=self.windowTitle(),
            source_files=self.source_files(),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            path, figure = dialog.export_settings()
            path, layout = self.write_figure(path, figure)
        except Exception as exc:
            LOGGER.exception("Export graphics failed")
            QMessageBox.critical(self, "Export graphics", str(exc))
            return False
        settings.setValue(
            GRAPHICS_EXPORT_SETTINGS_KEY, json.dumps(dialog.remembered())
        )
        settings.setValue("export/last_directory", str(path.parent))
        settings.sync()
        size = f"{layout.width_pt / figure_export.POINTS_PER_UNIT['cm']:.2f} × "
        size += f"{layout.height_pt / figure_export.POINTS_PER_UNIT['cm']:.2f} cm"
        if figure.format not in figure_export.VECTOR_FORMATS:
            columns, rows = layout.pixel_size(figure.dpi)
            size += f", {columns} × {rows} px at {figure.dpi:g} dpi"
        say_in_window(self, f"Exported {path.name}{in_folder(path, folder)} ({size}).")
        return True

    def copy_displayed_image_to_clipboard(self) -> bool:
        try:
            width = max(1600, int(self.viewer.width() * 2))
            image = self._render_displayed_image(width)
            QApplication.clipboard().setImage(image)
        except Exception as exc:
            LOGGER.exception("Clipboard copy failed")
            QMessageBox.critical(
                self,
                "Clipboard error",
                str(exc),
            )
            return False
        say_in_window(
            self,
            f"Copied displayed image at {image.width()} x "
            f"{image.height()} px."
        )
        return True

    def set_stack(self, stack: ImageStack, title: str | None = None) -> None:
        if self.own_drawing:
            # Of the image's own drawing the step itself turned the wheels.
            self.own_drawing = wheels_along(
                self.own_drawing, fitted_directions(self.stack), fitted_directions(stack), whole=is_direction_map(stack)
            )
        self.stack = stack
        self._complex_image_cache = None
        self._update_complex_controls()
        self.current_index = min(self.current_index, stack.n_images - 1)
        self.slider.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        if title is not None:
            self.setWindowTitle(title)
        self._update_layer_controls()
        self._update_chunk_controls()
        self.set_frame(self.current_index)
        self.load_drawing()
        apply_class_colors(self)  # a class map shows in its class colors

    def _update_layer_controls(self) -> None:
        self.layer_controls.setVisible(self.stack.n_images > 1)

    # ---------------------------------------------------------- 4D chunks
    def _update_chunk_controls(self) -> None:
        """Show the chunk row for one chunk of 4D data (``stack.chunk_info``)."""
        info = getattr(self.stack, "chunk_info", None)
        chunked = info is not None and info.count > 1
        self.chunk_controls.setVisible(chunked)
        self.lbl_layer_caption.setVisible(chunked)
        for shortcut in getattr(self, "_chunk_shortcuts", ()):
            shortcut.setEnabled(chunked)
        if not chunked:
            return
        for control in (self.chunk_slider, self.spin_chunk):
            with signals_blocked(control):
                control.setRange(0, info.count - 1)
                control.setValue(info.index)
        # 0-based on both sides, as for layers.
        self.spin_chunk.setSuffix(f"/{info.count - 1}")
        text = info.value_text()
        self.lbl_chunk_info.setText(text)
        self.lbl_chunk_info.setVisible(bool(text))

    @property
    def current_chunk(self) -> int:
        info = getattr(self.stack, "chunk_info", None)
        return int(info.index) if info is not None else 0

    def _request_chunk(self, index: int) -> None:
        """Ask for another chunk; the stack shown changes when the owner
        answers with :meth:`set_stack`."""
        info = getattr(self.stack, "chunk_info", None)
        if info is None:
            return
        index = max(0, min(int(index), info.count - 1))
        if index != info.index:
            self.chunk_changed.emit(self.item_id, index)

    def step_chunk(self, step: int) -> None:
        """Move ``step`` chunks (↑/↓); a focused number box keeps the keys."""
        focus = QApplication.focusWidget()
        if (
            isinstance(focus, QAbstractSpinBox)
            and focus is not self.spin_chunk
            and self.isAncestorOf(focus)
        ):
            focus.stepBy(1 if step > 0 else -1)
            return
        info = getattr(self.stack, "chunk_info", None)
        if info is None or info.count <= 1:
            return
        self._request_chunk(info.index + int(step))

    def set_all_chunks(self, enabled: bool) -> None:
        """Show the All chunks switch state (without signalling)."""
        with signals_blocked(self.btn_all_chunks):
            self.btn_all_chunks.setChecked(bool(enabled))

    def make_info_cursor(self) -> InfoCursor:
        """Cursor A on the image (⌘I): reads a pixel's value on the layer
        shown (see pyathina.info_cursor)."""
        panel = self.centralWidget()
        cursor = InfoCursor(
            self.viewer.plot,
            image_source=self._info_cursor_readout,
            keys_widget=self,
            bar_parent=panel,
        )
        insert_bar_after(panel.layout(), self.viewer, cursor.bar)
        self.viewer.image_item.sigImageChanged.connect(cursor.schedule_refresh)
        return cursor

    def _info_cursor_readout(self) -> ImageReadout | None:
        image = self.viewer.current_image
        if image is None or np.asarray(image).ndim != 2:
            return None
        extra = []
        if self.stack.n_images > 1:
            info = self._layer_info_text(self.stack.z_value(self.current_index))
            extra.append(
                f"layer {self.current_index}" + (f" ({info})" if info else "")
            )

        def name(axis: str) -> str:
            label = str(self.stack.axis_label(axis) or axis).strip()
            units = str(self.stack.axis_units(axis) or "").strip()
            if units and label.endswith(f"({units})"):
                label = label[: -len(units) - 2].strip()
            return label or axis

        value_label = "value"
        value_units = str(self.stack.data_array.attrs.get("units", "") or "")
        more_values = []
        if self.is_complex:
            value_label, value_units = self._complex_value_label(value_units)
            if self.complex_view == "colour":
                frame = self.stack.data[self.current_index]
                more_values.append((
                    "φ",
                    complex_data.component(frame, "phase", degrees=self.phase_degrees),
                    complex_data.phase_units(self.phase_degrees),
                ))
        return ImageReadout(
            image=np.asarray(image),
            x=np.asarray(self.viewer.x_coords, dtype=np.float64),
            y=np.asarray(self.viewer.y_coords, dtype=np.float64),
            x_label=name("x"),
            x_units=str(self.stack.axis_units("x") or "").strip(),
            y_label=name("y"),
            y_units=str(self.stack.axis_units("y") or "").strip(),
            value_label=value_label,
            value_units=value_units,
            extra=extra,
            rect=self.viewer._image_rect(),
            more_values=more_values,
        )

    def _layer_info_text(self, z_value: float) -> str:
        """Layer axis value such as '706 eV'; empty for plain layer indices."""
        units = str(self.stack.axis_units("z") or "").strip()
        plain_units = units in {"", "index"}
        if plain_units and float(z_value) == float(self.current_index):
            return ""
        value = f"{z_value:.6g}"
        return value if plain_units else f"{value} {units}"

    # ------------------------------------------------------- complex data
    @property
    def is_complex(self) -> bool:
        """Whether the dataset shown holds complex values."""
        return complex_data.is_complex(self.stack.data)

    def shown_as_text(self) -> str:
        """What the image shows of complex values, e.g. 'Phase (°, unwrapped)'."""
        text = complex_data.VIEW_TEXT.get(self.complex_view, self.complex_view)
        if self.complex_view == "phase":
            details = [complex_data.phase_units(self.phase_degrees)]
            if self.unwrap_phase:
                details.append("unwrapped")
            text += f" ({', '.join(details)})"
        return text

    def _complex_value_label(self, units: str) -> tuple[str, str]:
        """The readout's name and unit of the value shown."""
        view = self.complex_view
        if view == "phase":
            return "φ", complex_data.phase_units(self.phase_degrees)
        names = {"magnitude": "|z|", "colour": "|z|", "real": "Re", "imaginary": "Im"}
        return names.get(view, "value"), units

    def _displayed_values(self, frame: np.ndarray) -> np.ndarray:
        """The real image shown for one layer: the layer itself, or what
        Show as asks of complex values."""
        if not complex_data.is_complex(frame):
            return frame
        key = (
            id(self.stack.data),
            self.current_index,
            self.complex_view,
            self.phase_degrees,
            self.unwrap_phase,
        )
        cached = self._complex_image_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        image = complex_data.view_image(
            frame,
            self.complex_view,
            degrees=self.phase_degrees,
            unwrap=self.unwrap_phase,
        )
        self._complex_image_cache = (key, image)
        return image

    def _update_complex_controls(self) -> None:
        """Show the Show as box (and the key) for complex data only; a
        dataset that is no longer complex gets its colours back."""
        complex_values = self.is_complex
        if not complex_values and self.complex_view != complex_data.DEFAULT_VIEW:
            self._leave_view(self.complex_view)
            self.complex_view = complex_data.DEFAULT_VIEW
        self.cmb_show_as.set_view(self.complex_view)
        self.cmb_show_as.degrees = self.phase_degrees
        self.cmb_show_as.unwrap = self.unwrap_phase
        self.cmb_show_as.wheel = self.show_complex_key
        self.cmb_show_as.setVisible(complex_values)
        self.cmb_show_as.setFixedHeight(self.btn_hist.sizeHint().height())
        self._update_complex_key()

    def _update_complex_key(self) -> None:
        mode = None
        if self.is_complex and self.show_complex_key:
            if self.complex_view == "colour":
                mode = "colour"
            elif self.complex_view == "phase" and not self.unwrap_phase:
                mode = "phase"
        self.complex_key.set_mode(mode, degrees=self.phase_degrees)

    def _leave_view(self, view: str) -> None:
        """Give back the colours (and the contrast mode) a view replaced."""
        if view in ("phase", "colour") and self._gradient_before_complex is not None:
            try:
                self.viewer.hist.gradient.restoreState(self._gradient_before_complex)
            except (KeyError, TypeError, ValueError, IndexError):
                LOGGER.warning("Colours before the %s view not restored", view)
            self.viewer.hist.gradient.showTicks(False)
            self._gradient_before_complex = None
        if view == "phase" and self._contrast_mode_before_phase is not None:
            if self._contrast_mode == "phase_range":
                self._contrast_mode = self._contrast_mode_before_phase
            self._contrast_mode_before_phase = None

    def _enter_view(self, view: str) -> None:
        if view in ("phase", "colour") and self._gradient_before_complex is None:
            self._gradient_before_complex = self.viewer.hist.gradient.saveState()
        if view == "phase":
            # A cyclic colour table: −π and π look the same.
            self.viewer.hist.gradient.setColorMap(twilight_shifted())
            self.viewer.hist.gradient.showTicks(False)
            if not self.unwrap_phase:
                self._use_phase_range()
        elif view == "colour":
            # The colour bar shows the brightness the levels give.
            self.viewer.hist.gradient.loadPreset("grey")
            self.viewer.hist.gradient.showTicks(False)

    def _use_phase_range(self) -> None:
        if self._contrast_mode != "phase_range":
            self._contrast_mode_before_phase = self._contrast_mode
            self._contrast_mode = "phase_range"

    def set_complex_view(self, view: str) -> None:
        """Show complex values as ``view`` (complex_data.VIEWS)."""
        view = str(view)
        if view not in complex_data.VIEWS:
            raise ValueError(f"Unknown view {view!r}")
        if not self.is_complex:
            return
        previous = self.complex_view
        if view != previous:
            self._leave_view(previous)
            self.complex_view = view
            self._enter_view(view)
        self.cmb_show_as.set_view(view)
        self._redraw_complex(new_levels=view != previous)

    def set_phase_degrees(self, degrees: bool) -> None:
        degrees = bool(degrees)
        if degrees == self.phase_degrees:
            return
        self.phase_degrees = degrees
        self.cmb_show_as.degrees = degrees
        self._redraw_complex(new_levels=self.complex_view == "phase")

    def set_unwrap_phase(self, unwrap: bool) -> None:
        unwrap = bool(unwrap)
        if unwrap == self.unwrap_phase:
            return
        self.unwrap_phase = unwrap
        self.cmb_show_as.unwrap = unwrap
        if self.complex_view == "phase":
            if unwrap:
                # Unwrapped phases go beyond ±π: contrast from the values.
                self._leave_phase_range()
            else:
                self._use_phase_range()
        self._redraw_complex(new_levels=self.complex_view == "phase")

    def _leave_phase_range(self) -> None:
        if self._contrast_mode == "phase_range":
            self._contrast_mode = self._contrast_mode_before_phase or "mean_sigma"
        self._contrast_mode_before_phase = None

    def set_complex_key_visible(self, visible: bool) -> None:
        self.show_complex_key = bool(visible)
        self.cmb_show_as.wheel = self.show_complex_key
        self._update_complex_key()

    def _redraw_complex(self, *, new_levels: bool) -> None:
        if new_levels:
            self._has_contrast_levels = False
        self._update_complex_key()
        # The image changes, so Cursor A reads the new values too.
        self.set_frame(self.current_index)

    def _restore_complex_state(self, state) -> None:
        """A saved window's Show as settings, without changing its colours
        or levels (they are restored with the rest)."""
        if not isinstance(state, dict) or not self.is_complex:
            return
        view = state.get("view")
        if view in complex_data.VIEWS:
            self.complex_view = view
        self.phase_degrees = bool(state.get("phase_degrees", False))
        self.unwrap_phase = bool(state.get("unwrap_phase", False))
        self.show_complex_key = bool(state.get("key", True))
        gradient = state.get("gradient_before")
        self._gradient_before_complex = gradient if isinstance(gradient, dict) else None
        mode = state.get("contrast_mode_before")
        self._contrast_mode_before_phase = mode if isinstance(mode, str) else None
        self._complex_image_cache = None
        self._update_complex_controls()
        self.set_frame(self.current_index)

    def step_layer(self, step: int) -> None:
        """Move ``step`` layers (the slider stops at the first and last)."""
        self.slider.setValue(self.current_index + int(step))

    def set_frame(self, index: int) -> None:
        self.current_index = max(0, min(int(index), self.stack.n_images - 1))
        z_value = self.stack.z_value(self.current_index)
        for control in (self.slider, self.spin_layer):
            with signals_blocked(control):
                control.setValue(self.current_index)
        # 0-based on both sides: the last of N layers reads (N-1)/(N-1).
        self.spin_layer.setSuffix(f"/{max(0, self.stack.n_images - 1)}")
        info = self._layer_info_text(z_value)
        self.lbl_layer_info.setText(info)
        self.lbl_layer_info.setVisible(bool(info))
        frame = self.stack.data[self.current_index]
        self.viewer.set_image(
            self._displayed_values(frame),
            x_coords=self.stack.x_coords,
            y_coords=self.stack.y_coords,
            axis_labels={
                "x": self.stack.axis_label("x"),
                "y": self.stack.axis_label("y"),
            },
            auto_levels=False,
        )
        # The Colour view: hue from the phase, brightness from the levels.
        self.viewer.image_item.set_hue(
            complex_data.hue_rgb(np.angle(frame))
            if self.is_complex and self.complex_view == "colour"
            else None
        )
        self.viewer.drawing_layer.set_current_layer(self.current_index)
        self._update_visible_contrast(force=not self._has_contrast_levels)
        self.lbl_frame.setText(f"L: {self.current_index} ({z_value:.6g})")
        self._update_combination_pair_label()
        self.frame_changed.emit(self.item_id, self.current_index)

    def set_combination_metadata_visible(self, visible: bool) -> None:
        self._combination_metadata_visible = bool(visible)
        self._update_combination_pair_label()

    def _update_combination_pair_label(self) -> None:
        pairs = self.stack.data_array.attrs.get(
            XMCD_COMBINATION_PAIRS_METADATA_KEY,
            [],
        )
        if (
            not self._combination_metadata_visible
            or not isinstance(pairs, (list, tuple))
            or self.current_index >= len(pairs)
        ):
            self.lbl_combination_pair.hide()
            return
        pair = pairs[self.current_index]
        if not isinstance(pair, dict):
            self.lbl_combination_pair.hide()
            return
        values = pair.get("z_values")
        if not isinstance(values, (list, tuple)) or len(values) != 2:
            self.lbl_combination_pair.hide()
            return
        first, second = (float(value) for value in values)
        units = str(pair.get("z_units", "")).strip()
        text = f"XMC(L)D pair: ({first:.6g}, {second:.6g})"
        if units:
            text += f" {units}"
        self.lbl_combination_pair.setText(text)
        self.lbl_combination_pair.show()

    def show_roi(self, visible: bool) -> None:
        if visible and not self.viewer.has_roi():
            x_edges = self.stack.axis_edges("x")
            y_edges = self.stack.axis_edges("y")
            x0, x1 = float(x_edges[0]), float(x_edges[-1])
            y0, y1 = float(y_edges[0]), float(y_edges[-1])
            self.viewer.set_roi(
                x0 + 0.25 * (x1 - x0),
                y0 + 0.25 * (y1 - y0),
                0.5 * (x1 - x0),
                0.5 * (y1 - y0),
            )
        self.viewer.show_roi(visible)

    def apply_roi_view(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        x0, x1 = (float(value) for value in x_range)
        y0, y1 = (float(value) for value in y_range)
        previous_levels = self.viewer.hist.getLevels()
        self._contrast_update_timer.stop()
        self._suspend_contrast_updates = True
        try:
            if self.chk_tight_area.isChecked():
                self.chk_tight_area.setChecked(False)
            if self.chk_lock_aspect.isChecked():
                self.chk_lock_aspect.setChecked(False)
            self.viewer.plot.vb.setRange(
                xRange=(x0, x1),
                yRange=(y0, y1),
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
            self.viewer.update_histogram_from_visible_image()
            if previous_levels is not None:
                low, high = previous_levels
                self.viewer.hist.setLevels(float(low), float(high))
        finally:
            self._suspend_contrast_updates = False
            self._contrast_update_timer.stop()

    def _on_viewer_roi_changed(self, *_args) -> None:
        # The ROI does not affect contrast; only pass the change on.
        self.roi_changed.emit(self.item_id)

    def start_line_roi(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)
        self.viewer.start_line_profile_drawing()

    def set_line_width(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)

    def event(self, event) -> bool:
        # One that a space has hidden since (at Open) is not come to the front.
        if event.type() == QEvent.Type.WindowActivate and self.isVisible():
            self.activated.emit(self.item_id)
        return super().event(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._tight_resize_ready:
            # super().showEvent() gives the graphics layout real dimensions;
            # complete the initial resize synchronously so no pending startup
            # callback can overwrite a view applied immediately afterwards.
            self._tight_ready_timer.stop()
            self._tight_display_became_ready()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (
            self._tight_resize_running
            or not self._tight_resize_ready
            or not hasattr(self, "chk_tight_area")
            or not self.chk_tight_area.isChecked()
        ):
            return
        width_change = abs(event.size().width() - event.oldSize().width())
        height_change = abs(event.size().height() - event.oldSize().height())
        companion_axis = "height" if width_change >= height_change else "width"
        self._schedule_tight_area_resize(companion_axis)

    def keyPressEvent(self, event) -> None:
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Shift:
            self.viewer.clear_linked_cursor()
        super().keyReleaseEvent(event)

    def auto_contrast(self) -> None:
        self._set_contrast_mode("auto", unlock=True)

    def histogram_mean_3sigma(self) -> None:
        self._set_contrast_mode("mean_sigma", force=True)

    def _set_contrast_mode(
        self,
        mode: str,
        *,
        unlock: bool = False,
        force: bool = False,
    ) -> None:
        self._contrast_mode = str(mode)
        if unlock:
            with signals_blocked(self.chk_lock_levels):
                self.chk_lock_levels.setChecked(False)
        self._update_visible_contrast(force=force)

    def _set_contrast_locked(self, locked: bool) -> None:
        pass

    def _set_histogram_field_visibility(self, visible: bool) -> None:
        shown = bool(visible)
        self.histogram_row.setVisible(shown)
        self.lbl_hist_low.setVisible(shown)
        self.lbl_hist_high.setVisible(shown)
        self.edit_hist_low.setVisible(shown)
        self.edit_hist_high.setVisible(shown)
        self.chk_lock_levels.setVisible(shown)
        if not visible:
            self.edit_hist_low.clearFocus()
            self.edit_hist_high.clearFocus()

    def _update_histogram_level_fields(self, *_args) -> None:
        levels = self.viewer.hist.getLevels()
        if levels is None or self._syncing_histogram_fields:
            return
        low, high = (float(value) for value in levels)
        self._syncing_histogram_fields = True
        try:
            self.edit_hist_low.setText(
                compact_number(low, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_high.setText(
                compact_number(high, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_low.setCursorPosition(0)
            self.edit_hist_high.setCursorPosition(0)
        finally:
            self._syncing_histogram_fields = False

    def _histogram_fields_left(self) -> None:
        # Also when only left: levels that were not typed keep the digits
        # the fields do not show.
        if self.edit_hist_low.isModified() or self.edit_hist_high.isModified():
            self._apply_histogram_level_fields()

    def _apply_histogram_level_fields(self) -> None:
        if self._syncing_histogram_fields:
            return
        levels = typed_levels(
            self.edit_hist_low, self.edit_hist_high, self.viewer.hist.getLevels()
        )
        if levels is None:
            return
        low, high = levels
        self._syncing_histogram_fields = True
        try:
            self.viewer.hist.setLevels(low, high)
        finally:
            self._syncing_histogram_fields = False
        self._update_histogram_level_fields()

    def _schedule_visible_contrast_update(self, *_args) -> None:
        if (
            self._suspend_contrast_updates
            or self._tight_resize_running
            or self._tight_contrast_timer.isActive()
        ):
            return
        self._contrast_update_timer.start()

    def auto_contrast_in_rect(self, rect) -> None:
        """Set contrast from the pixels inside a rectangle and hold it
        (Lock on) so zooming does not replace it; Auto releases it."""
        rect = rect.normalized()
        image = self.viewer.image_data_in_rect(
            rect.x(), rect.y(), rect.width(), rect.height()
        )
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        # Same rule as the Auto button: the region's minimum and maximum.
        self._contrast_mode = "auto"
        low, high = contrast_levels(finite, mean_sigma=False)
        with signals_blocked(self.chk_lock_levels):
            self.chk_lock_levels.setChecked(True)
        self.viewer.hist.setLevels(low, high)
        self._has_contrast_levels = True
        self._update_histogram_level_fields()

    def _update_contrast_after_view_change(self) -> None:
        """After a zoom, pan or 1:1: new contrast only when other pixels
        are in view, so levels the user typed survive a view change that
        shows the same image region."""
        if (
            self._has_contrast_levels
            and self.viewer.contrast_region_key() == self._contrast_region
        ):
            return
        self._update_visible_contrast()

    def _update_visible_contrast(self, *, force: bool = False) -> None:
        self._contrast_region = self.viewer.contrast_region_key()
        image = self.viewer.update_histogram_from_visible_image()
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        if self.chk_lock_levels.isChecked() and not force:
            return
        low, high = self._contrast_levels(finite)
        self.viewer.hist.setLevels(low, high)
        self._has_contrast_levels = True
        self._update_histogram_level_fields()

    def _contrast_levels(self, finite: np.ndarray) -> tuple[float, float]:
        if self._contrast_mode == "phase_range":
            # The wrapped phase: its whole range, as for a cyclic colour table.
            return complex_data.phase_range(self.phase_degrees)
        turn = whole_turn_levels(self.stack)
        if turn is not None:
            return turn  # the colors go once round, as the directions do
        return contrast_levels(finite, mean_sigma=self._contrast_mode == "mean_sigma")

    def closeEvent(self, event) -> None:
        self.measurement_report.close()
        self.closed.emit(self.item_id)  # the drawing tools let go of it
        self.viewer.drawing_layer.set_active(False)
        self.viewer.drawing_layer.cleanup()
        super().closeEvent(event)
