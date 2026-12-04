from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import time
import uuid
import warnings
import weakref
from collections.abc import Callable

import numpy as np
import xarray as xr
from PyQt6.QtCore import (
    QByteArray,
    QEvent,
    QEventLoop,
    QPointF,
    QRect,
    QRectF,
    QSize,
    QTimer,
    Qt,
)
from PyQt6 import sip
from PyQt6.QtGui import QAction, QCursor, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QTextEdit,
    QVBoxLayout,
)

from pyathina.region_operations import (
    format_region_statistics,
    partition_stack,
    region_pixels,
    region_statistics,
)
from pyathina.analysis import (
    ANALYSIS_ANNOTATION_KEY,
    ANALYSIS_METADATA_KEY,
    add_analysis_annotation,
    analysis_metadata,
    analysis_tag,
    get_analysis_metadata,
    line_profile_data_array,
    line_roi_metadata,
    plane_profile_stack,
    rectangular_roi_metadata,
    source_metadata,
    stored_analysis_metadata,
    z_profile_data_array,
)
from pyathina.experiment import (
    BACKUP_METADATA_KEY,
    COPY_METADATA_KEY,
    GLOBAL_DRIFT_REFERENCE_METADATA_KEY,
    SAVED_RECT_ROI_METADATA_KEY,
    SAVED_ROI_VIEW_METADATA_KEY,
    SAVED_XPS_PROFILE_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    USER_NOTE_METADATA_KEY,
    Experiment,
    ExperimentItem,
    format_size,
)
from pyathina.data_browser_menu import show_shortcut_hint
from pyathina.angle_histogram import AngleHistogramWindow, area_selection
from pyathina.stxm import (
    element_map_stack,
    i0_from_mask,
    match_i0_spectrum,
    od_stack,
)
from pyathina.rgb_composite import (
    CLASS_METADATA_KEY,
    COMPOSITE_METADATA_KEY,
    RGBCompositeWindow,
)
from pyathina.domain_polar import (
    DomainPolarDialog,
    DomainPolarPlotWindow,
    build_domain_polar_profile,
)
from pyathina.image_operations import (
    AXIS_PERMUTATIONS,
    IMAGE_OPERATIONS_METADATA_KEY,
    LAYER_METADATA_KEYS,
    PER_LAYER_METADATA_KEYS,
    apply_image_filter,
    append_operation_name,
    average_stack,
    bin_stack,
    centre_stack_histograms,
    detect_image_edges,
    fft_magnitude_stack,
    insert_stack_data,
    keep_every_layer_marks,
    layer_labels,
    parse_layer_selection,
    parse_remove_selection,
    remove_background,
    remove_background_by_flattening,
    normalize_stack_by_image,
    normalize_stack_by_line,
    normalize_stack_by_stack,
    parse_reference_layers,
    resample_stack,
    reverse_stack,
    rgb_stack_to_grayscale,
    rotate_axes,
    rotate_image_from_metadata,
    rotate_stack,
    remove_stack_layers,
    select_stack_layers,
    threshold_image_stack,
)
from pyathina.image_export import export_image_item
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_rotation import ImageRotationWindow
from pyathina.pca_background import PCABackgroundWindow
from pyathina.figure_clipboard import install_figure_copy_shortcut
from pyathina.qt_exit import install_application_event_filter
from pyathina import qt_gc
from pyathina.ui_features import defer_call
from pyathina.settings import app_settings
from pyathina.autosave import AutosaveManager, delete_recovery, find_recoverable
from pyathina.data_editor import DataEditorWindow
from pyathina.plot_defaults import plot_defaults, set_plot_defaults
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.theme import apply_appearance
from pyathina.window_placement import (
    install_dialog_placement,
    place_beside,
    show_remembered,
)
from pyathina.shortcut_cheatsheet import (
    ShortcutCheatsheet,
    command_entries,
    general_entries,
    native_shortcut_text,
)
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from pyathina.particle_analysis import (
    PARTICLE_ANALYSIS_METADATA_KEY,
    ParticleAnalysisWindow,
)
from pyathina.igor_io import (
    load_browsable_experiment,
    load_h5xp_packed_data_experiment,
    load_ibw,
    skipped_waves_summary,
)
from pyathina.io import (
    MATCHABLE_IMAGE_SUFFIXES,
    find_files_matching,
    prefer_data_files,
    list_dat_files_in_folder,
    HDF5_FILE_EXTENSIONS,
    load_all_stacks_from_h5,
    load_dat_folder,
    load_stack_auto,
    load_stacks_from_files,
    stack_name_from_pattern,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina import chunks as chunk_ops
from pyathina import ondemand
from pyathina.chunks import ChunkRunCancelled
from pyathina.models import ImageStack, format_axis_value
from pyathina.xpsprofile import (
    XPSProfileWindow,
    XPSScale,
    metadata_number,
    photon_energy_from_metadata,
    start_voltage_from_metadata,
    xps_axis_label,
)
from pyathina.profile_sampling import (
    sample_line_profile_from_points,
    sample_line_profile_from_surface,
    sample_xps_profile_from_points,
    sample_xps_profile_from_surface,
    xps_display_axis,
)
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_METHOD_PHASE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    apply_shift,
    apply_warp,
    available_worker_count,
    line_slice_from_stack,
    normalize_alignment_roi,
    roi_integrated_signal,
    roi_mean_signal,
    suggest_alignment_rois,
)
from pyathina.profileviewer import SavedProfileWindow
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.saved_profile_registry import SavedProfileWindowRegistry
from pyathina.workspace_layout import WorkspaceLayoutController
from pyathina.project_io import (
    _json_value,
    is_experiment_file,
    load_experiment_hdf5,
    save_experiment_hdf5,
)
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import (
    JupyterKernelController,
    PythonConsoleWindow,
    SessionChangeBridge,
)
from pyathina.spaces import SpacesPanel
from pyathina.theme import configure_plot_theme
from pyathina.text_export import export_profile_item_txt
from pyathina.ui_features import (
    CommandPaletteDialog,
    ShortcutEditorDialog,
    TaskCenterWindow,
    ToastLabel,
    UserCommand,
)
from pyathina.cloud_files import (
    BackgroundDownload,
    cloud_name,
    online_only_files,
    total_size,
)
from pyathina.drawing import (
    PROFILE_KIND,
    PROFILE_STYLE,
    normalize_style,
    rescaled_drawing,
    rescaled_geometry,
    with_drawing,
)
from pyathina.drawing_palette import DrawingPalette
from pyathina.info_cursor import info_cursor_for
from pyathina.measurement_marks import mark_units
from pyathina.workers import (
    AlignmentWorker,
    BackgroundCall,
    XMLDFitWorker,
    create_alignment_thread,
    create_xmld_fit_thread,
)
from pyathina.workspace import (
    CLOSE_AND_REMOVE_SHORTCUT,
    CleanupExperimentDialog,
    BROWSE_ONLY_SUFFIXES,
    IMPORTABLE_SUFFIXES,
    DataBrowserTree,
    RegionStatisticsDialog,
    SaveProgressDialog,
    BackgroundRemovalDialog,
    BinningDialog,
    CombineChunksDialog,
    DatasetScalingDialog,
    DatasetImageExportDialog,
    DomainSegmentationDialog,
    EdgeDetectionDialog,
    ExperimentBrowserWindow,
    FlattenBackgroundDialog,
    HDF5ImportProfileDialog,
    ImageFilterDialog,
    IndividualProcessingWindow,
    FolderNoteDialog,
    MetadataDialog,
    NotebookWindow,
    OneDOperationsPanel,
    OneDOperationsWindow,
    FourDProcessingWindow,
    ProcessingPanel,
    ProcessingWindow,
    ResamplingDialog,
    StackDisplayWindow,
    ThresholdDialog,
    WorkspaceDock,
    XMCDSourceDialog,
    XMLDFitDialog,
)
from pyathina.xmcd import (
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    InteractiveImageCalculationWindow,
    InteractiveXMCDWindow,
    calculate_averaged_xmcd,
    calculate_image_expression_stack,
    calculate_xmcd_combinations,
    calculate_xmcd_stack,
    random_sample_xmcd_indices,
    segment_domains,
    split_stack_xmcd_indices,
)
from pyathina.xmld import (
    XMLDFitResult,
    XMLDFitInspectionWindow,
    compile_fit_function,
    parse_constraints,
    parse_initial_guesses,
)
from pyathina.xps_periodic_table import XPSPeriodicTableWindow
from pyathina.zprofile import TProfileWindow, ZProfileWindow


SAVED_DRIFT_CORRECTIONS_METADATA_KEY = "pyathina_saved_drift_corrections"
IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY = "display/image_window_defaults"
RECENT_EXPERIMENTS_SETTINGS_KEY = "experiment/recent_h5_files"
COMMAND_SHORTCUTS_SETTINGS_KEY = "commands/shortcuts"
ALIGNMENT_SETTINGS_KEY = "alignment/options"
ALIGNMENT_EXPERIMENT_METADATA_KEY = "pyathina_alignment_options"
WORKPLACE_SPACES_METADATA_KEY = "pyathina_workplace_spaces"
CURRENT_WORKSPACE_LAYOUT_METADATA_KEY = "pyathina_current_workspace_layout"
PINNED_SPACE_TAG = "__pinned__"
SPACE_UTILITY_WINDOW_KEYS = {
    "operations",
    "one_d_operations",
    "four_d_processing",
    "tasks",
}
# Operations menu names of the tabs that open as their own windows.
OPERATIONS_MENU_TITLES = {
    "profilers": "Profilers",
    "drift": "Drift correction",
    "image_processing": "Image processing",
    "explore_images": "Explore datasets",
    "xmcd": "Magnetism",
    "stxm": "STXM",
}
# The Plot menu: (section title, ((command id, menu text), ...)). Each entry
# runs that command, shows its current shortcut and greys out when the
# command does not apply. The native macOS menu bar draws sections as plain
# lines without their titles, so each entry must make sense on its own.
PLOT_MENU = (
    ("Profiles", (
        ("z_profile", "Z-profile"),
        ("line_profile", "Line profile"),
        ("line_slice", "Plane profile"),
        ("xps_profile", "XPS profile"),
        ("saved_profiles_overview", "Saved profiles of this image"),
    )),
    ("Time series", (
        ("chunks_t_profile", "t profile (4D)"),
        ("chunks_tz_map", "t–z map (4D)"),
    )),
    ("Spectra", (
        ("stxm_spectrum", "OD spectrum (STXM)"),
        ("sum_rules", "XMCD sum rules…"),
    )),
    ("Angles", (
        ("angle_histogram", "Angle histogram"),
        ("domain_polar", "Domain polar plot…"),
    )),
    ("Images", (
        ("rgb_composite", "RGB composite…"),
        ("linked_view", "Linked view"),
    )),
)
# Plot menu entries that are on or off rather than run once.
PLOT_MENU_CHECKABLE = frozenset({"linked_view"})
XPS_MIN_BINDING_ENERGY_EV = -10.0
# How a 1D operation (baseline, background, peak fit, …) made a profile
# from one without an analysis record (a loaded Igor wave, say).
PROFILE_OPERATION_METADATA_KEY = "pyathina_profile_operation"
FINGERPRINT_BLOCK_BYTES = 32 * 1024 * 1024
FINGERPRINT_WORKERS = max(1, min(8, os.cpu_count() or 1))
# Saves slower than this show a progress window.
SAVE_PROGRESS_DELAY_S = 0.5
logger = logging.getLogger(__name__)


def _block_digest(block: np.ndarray) -> bytes:
    return hashlib.sha256(block).digest()


class ImageCalculationDialog(QDialog):
    def __init__(
        self,
        first: ExperimentItem,
        second: ExperimentItem,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calculate image expression")
        self._items = (first, second)
        self.cmb_w1 = QComboBox()
        self.cmb_w2 = QComboBox()
        for combo in (self.cmb_w1, self.cmb_w2):
            combo.addItem(first.name, first.item_id)
            combo.addItem(second.name, second.item_id)
        self.cmb_w2.setCurrentIndex(1)
        self.expression_edit = QLineEdit("(w1-w2)/(w1+w2)")
        self.expression_edit.setPlaceholderText("Example: w1 + 2*log(w2)")

        note = QLabel(
            "Use w1 and w2 in the expression. Supported functions are the "
            "same as iCalculate."
        )
        note.setWordWrap(True)
        form = QFormLayout()
        form.addRow("w1", self.cmb_w1)
        form.addRow("w2", self.cmb_w2)
        form.addRow("Expression", self.expression_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def source_ids(self) -> tuple[str, str]:
        return (
            str(self.cmb_w1.currentData()),
            str(self.cmb_w2.currentData()),
        )

    def expression(self) -> str:
        return self.expression_edit.text().strip()


# Commands that replace or rewrite the active dataset's data.
DATA_EDIT_COMMANDS = frozenset(
    {
        "scaling",
        "rotate",
        "bin",
        "resample",
        "background",
        "filter",
        "threshold",
        "edges",
        "fft_filter",
        "unpack_to_sources",
        "restore_drift_backup",
    }
)


# Additional keys for commands that keep their default shortcut.
COMMAND_SHORTCUT_ALIASES = {
    "browser_remove": ("Del",),
    "browser_display": ("Enter",),
    # ⌘/ is the common "shortcuts" key on US-style layouts; the default
    # ⇧⌘H uses a letter, so it works on every keyboard layout.
    "shortcut_cheatsheet": ("Ctrl+/",),
}


class MainWindow(QMainWindow):
    """Compact experiment controller for independent image windows."""

    def __init__(self) -> None:
        super().__init__()
        configure_plot_theme()
        self.setWindowTitle("athina Data Browser[*]")
        self.resize(580, 820)

        self.settings = app_settings()
        # Preferences > Plots: what new graphs start with.
        set_plot_defaults(Preferences.load(self.settings))
        # Cmd/Ctrl+C copies the frontmost graph or image (idempotent).
        install_figure_copy_shortcut()
        install_dialog_placement()
        self.experiment = Experiment()
        self._suppress_close_save_prompt = False
        self._saved_experiment_fingerprint = ""
        self._saved_experiment_light_fingerprint = ""
        self._experiment_dirty = False
        self._experiment_data_dirty = False
        self._experiment_layout_dirty = False
        # Bumped on every change; autosave compares it between runs.
        self._autosave_generation = 0
        self._data_editors: dict = {}
        # (front window, focus) while running a command palette command.
        self._command_context: tuple | None = None
        self._saving = False
        # Bumped by data changes (not by moving windows).
        self._data_generation = 0
        # Updates the unsaved-changes marker shortly after changes.
        self._modified_timer = QTimer(self)
        self._modified_timer.setSingleShot(True)
        self._modified_timer.setInterval(300)
        self._modified_timer.timeout.connect(self._update_modified_marker)
        self.project_path: Path | None = None
        self._script_change_bridge = SessionChangeBridge(self)
        self._script_change_bridge.changed.connect(
            self._on_script_dataset_changed
        )
        self.script_session = PyAthinaSession(
            self.experiment,
            changed=self._script_change_bridge.changed.emit,
            interface="live-python",
        )
        self._script_change_bridge.display.connect(
            lambda item: self.display_experiment_item(item.item_id)
        )
        self.script_session.display_requested = (
            self._script_change_bridge.display.emit
        )
        self._script_change_bridge.edit.connect(
            lambda item: self.show_data_editor(item.item_id)
        )
        self.script_session.edit_requested = self._script_change_bridge.edit.emit
        self.python_console_window: PythonConsoleWindow | None = None
        self.jupyter_kernel = JupyterKernelController(self.script_session)
        self.stack_display_windows: dict[str, StackDisplayWindow] = {}
        self.additional_stack_display_windows: dict[
            str,
            StackDisplayWindow,
        ] = {}
        self._active_stack_display_window: StackDisplayWindow | None = None
        # One floating drawing-tools panel; it works on the active window.
        self.drawing_palette: DrawingPalette | None = None
        # One angle histogram; it follows the active window, as the
        # drawing tools do.
        self.angle_histogram_window: AngleHistogramWindow | None = None
        self.rgb_composite_window: RGBCompositeWindow | None = None
        self.saved_profile_windows: dict[str, SavedProfileWindow] = {}
        self.additional_saved_profile_windows: dict[str, SavedProfileWindow] = {}
        self.saved_profile_registry = SavedProfileWindowRegistry(
            self.saved_profile_windows,
            self.additional_saved_profile_windows,
        )
        self.metadata_windows: dict[str, MetadataDialog] = {}
        self.folder_note_windows: dict[str, FolderNoteDialog] = {}
        self.fft_filter_windows: list[FFTFilterWindow] = []
        self.image_rotation_windows: dict[str, ImageRotationWindow] = {}
        self.pca_background_windows: list[PCABackgroundWindow] = []
        self.spectral_pca_windows: list[SpectralPCAWindow] = []
        self.profile_baseline_windows: list[BaselineSubtractionWindow] = []
        self.xps_background_windows: list[XPSBackgroundSubtractionWindow] = []
        self.peak_fit_windows: list[PeakFitWindow] = []
        # One sum-rules window, kept when closed (its settings and history).
        self.sum_rules_window: SumRulesWindow | None = None
        self._sum_rules_inputs: dict = {}
        # w1 and w2 as their spectra were made (see _sum_rules_state).
        self._sum_rules_made_from: list = []
        self._sum_rules_timer = QTimer(self)
        self._sum_rules_timer.setSingleShot(True)
        self._sum_rules_timer.setInterval(80)
        self._sum_rules_timer.timeout.connect(self._update_sum_rules_spectra)
        self.particle_analysis_windows: list[ParticleAnalysisWindow] = []
        self.domain_polar_windows: list[DomainPolarPlotWindow] = []
        self.notebook_windows: dict[str, NotebookWindow] = {}
        self.xps_reference_window: XPSPeriodicTableWindow | None = None
        self.saved_profile_overview_windows: dict[
            str,
            SavedProfilesOverviewWindow,
        ] = {}
        self.experiment_browser_windows: list[
            ExperimentBrowserWindow
        ] = []
        self.active_window_id: str | None = None

        self.z_profile_window: ZProfileWindow | None = None
        self.t_profile_window: TProfileWindow | None = None
        self.line_profile_window: LineProfileWindow | None = None
        self.xps_profile_window: XPSProfileWindow | None = None
        self.xps_profile_windows: dict[str, XPSProfileWindow] = {}
        self.line_slice_window: LineSliceWindow | None = None
        self._last_measurement_surface = "image"
        self._pending_line_profile_width = plot_defaults().line_profile_width
        self._saved_z_profile_parameters: dict | None = None
        self._saved_line_profile_parameters: dict | None = None
        self._saved_xps_profile_parameters: dict | None = None
        self._pending_profile_after_draw: dict[str, str] = {}

        self._alignment_thread = None
        self._alignment_worker = None
        self._alignment_target_id: str | None = None
        self._alignment_running = False
        # 4D drift correction: the source data and chunk, and the queue of
        # chunks when every chunk is corrected.
        self._alignment_source_full: ImageStack | None = None
        self._alignment_source_chunk = 0
        self._alignment_chunk_run: dict | None = None
        self._alignment_chunk_item_id: str | None = None
        self._alignment_operation_details: dict = {}
        self._alignment_reference_target_id: str | None = None
        self._alignment_reference_user_set = False
        self._xmld_fit_thread = None
        self._xmld_fit_worker = None
        self._xmld_fit_source_id: str | None = None
        self._xmld_fit_source_snapshot = None
        self._xmld_fit_experiment = None
        self._xmld_fit_source_record = None
        self._xmld_fit_settings: dict = {}
        self._xmld_fit_progress: QProgressDialog | None = None
        self.xmld_inspection_windows: list[
            XMLDFitInspectionWindow
        ] = []
        self._transient_auto_delete_pending: set[str] = set()
        self._pending_background_removal: dict | None = None
        self._manual_drift_states: dict[str, dict] = {}
        self._global_drift_reference: dict | None = None
        self._global_reference_visible = False
        self._saved_roi_view: dict | None = None
        self.interactive_xmcd_windows: list[InteractiveXMCDWindow] = []
        self._interactive_xmcd_items: dict[str, ExperimentItem] = {}
        self._interactive_xmcd_windows: dict[
            str,
            InteractiveXMCDWindow,
        ] = {}
        self._linked_views: dict[str, str] = {}
        self._syncing_linked_view = False
        self._syncing_linked_frame = False
        self._combination_metadata_visible = False
        self._move_undo: dict | None = None
        self._commands: dict[str, UserCommand] = {}
        self._shortcut_to_command: dict[str, str] = {}
        # A key may serve several commands; the first one that applies
        # where you are runs (⌘I: metadata in the Data Browser, cursor A
        # on an image or graph).
        self._shortcut_to_commands: dict[str, list[str]] = {}
        self._command_shortcuts: dict[str, str] = (
            self._load_command_shortcuts()
        )
        self._favorite_commands = set(
            self.settings.value("commands/favorites", [], type=list) or []
        )
        self._recent_commands = list(
            self.settings.value("commands/recent", [], type=list) or []
        )
        self._recent_experiment_paths = list(
            self.settings.value(
                RECENT_EXPERIMENTS_SETTINGS_KEY,
                [],
                type=list,
            )
            or []
        )[:10]
        self.task_center = TaskCenterWindow(self)
        # Downloads of online-only files before a load (cloud drives).
        self._downloads: list[BackgroundDownload] = []
        self._download_count = 0
        # Slow searches run on a thread (Load matching with Subfolders).
        self._background_calls: list[BackgroundCall] = []
        # The last Open Experiment stopped before reading the file (busy,
        # a declined question, a download cancelled or failed): Open Recent
        # then keeps the file in its list.
        self._last_open_refused = False
        self.toast = ToastLabel(self)
        self.statusBar().addPermanentWidget(self.toast)

        saved_root = self.settings.value("loader/root_path", str(Path.home()))
        root_path = Path(str(saved_root)).expanduser()
        if not root_path.is_dir():
            root_path = Path.home()
        self.workspace = WorkspaceDock(root_path, self)
        self.workspace_dock = self.workspace
        self.setCentralWidget(self.workspace)
        self.processing = ProcessingPanel()
        self._set_zprofile_statistic(
            Preferences.load(self.settings).zprofile_statistic
        )
        self.processing.set_image_display_defaults_available(
            bool(self._image_display_defaults())
        )
        self.processing.set_worker_range(available_worker_count())
        if self.settings.contains(PREFERENCES_KEY):
            preferences = Preferences.load(self.settings)
            self.processing.spin_workers.setValue(
                min(preferences.worker_count or available_worker_count(), self.processing.spin_workers.maximum())
            )
        self._connect_alignment_settings_persistence()
        self.processing.spin_reference.valueChanged.connect(
            self._mark_alignment_reference_user_set
        )
        self.processing_window = ProcessingWindow(self.processing, self)
        self.processing_window.user_hidden.connect(self._processing_panel_closed)
        self.one_d_operations = OneDOperationsPanel()
        self.one_d_operations_window = OneDOperationsWindow(
            self.one_d_operations,
            self,
        )
        self._one_d_operations_user_hidden = False
        self._one_d_operations_target = None
        self._one_d_operations_profile_type = "line"
        # 4D data processing: its own panel, built by the Operations panel.
        self.four_d_processing_window = FourDProcessingWindow(
            self.processing.four_d_page,
            self,
        )
        self.individual_processing_windows: dict[
            str,
            IndividualProcessingWindow,
        ] = {}
        self.spaces_panel = SpacesPanel(self)
        self._spaces_last_window = None
        # Windows Spaces has already seen (weak: closed windows drop out, and
        # a new window can never be mistaken for an old one).
        self._spaces_known_windows: weakref.WeakSet = weakref.WeakSet()
        self._spaces_orphan_update_pending = False
        install_application_event_filter(self)
        # Garbage is collected in the GUI thread only, at safe moments.
        qt_gc.install()
        self._connect_spaces_panel()
        self._connect_workspace()
        # Menu bar order: File, Edit, Operations, Utilities.
        file_menu = self.menuBar().addMenu("File")
        self.file_menu = file_menu
        new_project = file_menu.addAction("New Experiment")
        open_project = file_menu.addAction("Open Experiment...")
        self.recent_experiments_menu = file_menu.addMenu(
            "Open Recent .h5 experiment..."
        )
        self.recent_experiments_menu.aboutToShow.connect(
            self._rebuild_recent_experiments_menu
        )
        file_menu.addSeparator()
        open_igor_h5xp = file_menu.addAction("Open Igor Pro .h5xp ...")
        load_hdf5_folder = file_menu.addAction("Full HDF5 import...")
        set_hdf_import_profile = file_menu.addAction(
            "Set HDF Import Profile..."
        )
        file_menu.addSeparator()
        save_project = file_menu.addAction("Save Experiment")
        save_project_as = file_menu.addAction("Save Experiment As...")
        self.action_revert_experiment = file_menu.addAction(
            "Revert Changes..."
        )
        self.action_revert_experiment.setEnabled(False)
        file_menu.addSeparator()
        self.export_menu = file_menu.addMenu("Export")
        self.action_export_image = self.export_menu.addAction(
            "Image/stack..."
        )
        self.action_export_image_tiff = self.action_export_image
        self.action_export_profile_txt = self.export_menu.addAction(
            "Profile as TXT..."
        )
        self.action_export_image.triggered.connect(
            self.export_image_dialog
        )
        self.action_export_profile_txt.triggered.connect(
            self.export_profile_txt_dialog
        )
        self.export_menu.aboutToShow.connect(self._update_export_actions)
        new_project.triggered.connect(self.create_new_experiment)
        open_project.triggered.connect(self.open_experiment_dialog)
        open_igor_h5xp.triggered.connect(self.open_igor_h5xp_dialog)
        set_hdf_import_profile.triggered.connect(
            self.set_hdf_import_profile_dialog
        )
        load_hdf5_folder.triggered.connect(self.load_hdf5_folder_dialog)
        save_project.triggered.connect(self.save_experiment)
        save_project_as.triggered.connect(self.save_experiment_as_dialog)
        self.action_revert_experiment.triggered.connect(
            self.revert_experiment_changes
        )
        self.edit_menu = self.menuBar().addMenu("Edit")
        self.action_undo_move = self.edit_menu.addAction("Undo last move")
        self.action_undo_move.setShortcut(QKeySequence.StandardKey.Undo)
        self.action_undo_move.setEnabled(False)
        self.action_undo_move.triggered.connect(self.undo_last_move)
        self.edit_menu.addSeparator()
        self.action_preferences = self.edit_menu.addAction("Preferences...")
        self.action_preferences.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.action_preferences.setShortcut(QKeySequence.StandardKey.Preferences)
        self.action_preferences.triggered.connect(self.show_preferences)
        window_menu = self.menuBar().addMenu("Operations")
        self.window_menu = window_menu
        self.action_show_import = window_menu.addAction("Import...")
        self.action_show_import.triggered.connect(
            self.workspace.show_import_window
        )
        window_menu.addSeparator()
        show_processing = window_menu.addAction("Operations")
        show_processing.triggered.connect(self._show_processing_window)
        show_1d_operations = window_menu.addAction("1D data processing")
        show_1d_operations.triggered.connect(self._show_1d_operations_window)
        self.action_show_4d_processing = window_menu.addAction(
            "4D data processing"
        )
        self.action_show_4d_processing.triggered.connect(
            self._show_4d_processing_window
        )
        window_menu.addSeparator()
        # Each operations tab can open as its own panel, listed directly.
        self.individual_panel_actions = []
        for panel_id, (_page, title) in self.processing.tab_pages.items():
            action = window_menu.addAction(
                OPERATIONS_MENU_TITLES.get(panel_id, title)
            )
            action.triggered.connect(
                lambda _checked=False, value=panel_id: (
                    self._show_individual_processing_window(value)
                )
            )
            self.individual_panel_actions.append(action)
        self.individual_panels_menu = window_menu
        window_menu.addSeparator()
        # Analysis tools still under development, each opened directly.
        self.analysis_tool_actions = []
        for text, slot, tooltip in (
            ("Spectral PCA / clusters", self.open_spectral_pca,
             "Eigenimages, eigenspectra and scree; reconstruct spectra and "
             "classify pixels. Uses the front image window, or the Data "
             "Browser selection."),
            ("Robust PCA background", self.open_pca_background,
             "Separate a low-rank background from a sparse foreground. Uses "
             "the front image window, or the Data Browser selection."),
            ("Particle analysis", self.open_particle_analysis,
             "Thresholding, watershed separation and calibrated particle "
             "measurements. Uses the front image window, or the Data "
             "Browser selection."),
        ):
            action = window_menu.addAction(text)
            action.setToolTip(tooltip)
            action.triggered.connect(lambda _checked=False, run=slot: run())
            self.analysis_tool_actions.append(action)
        window_menu.addSeparator()
        show_tasks = window_menu.addAction("Background Tasks")
        show_tasks.triggered.connect(self._show_task_center)
        self.action_workplace_spaces = window_menu.addAction("Spaces")
        self.action_workplace_spaces.triggered.connect(
            self.show_workplace_spaces
        )
        window_menu.addSeparator()
        self.action_cleanup_experiment = window_menu.addAction(
            "Cleanup experiment..."
        )
        self.action_cleanup_experiment.triggered.connect(self.cleanup_experiment)
        self._create_plot_menu()
        self.utilities_menu = self.menuBar().addMenu("Utilities")
        self.notebooks_menu = self.utilities_menu.addMenu("Notebooks")
        self.action_new_notebook = self.notebooks_menu.addAction(
            "New notebook..."
        )
        self.action_new_notebook.triggered.connect(self.create_notebook)
        self.notebooks_menu.aboutToShow.connect(
            self._rebuild_notebooks_menu
        )
        references_menu = self.utilities_menu.addMenu("References")
        self.action_xps_reference = references_menu.addAction(
            "XPS periodic table..."
        )
        self.action_xps_reference.triggered.connect(self.show_xps_reference)
        self.scripting_menu = self.utilities_menu.addMenu("Scripting")
        self.action_python_console = self.scripting_menu.addAction(
            "Python console"
        )
        self.action_start_jupyter = self.scripting_menu.addAction(
            "Start Jupyter kernel"
        )
        self.action_copy_jupyter_command = self.scripting_menu.addAction(
            "Copy Jupyter connection command"
        )
        self.action_stop_jupyter = self.scripting_menu.addAction(
            "Stop Jupyter kernel"
        )
        self.action_copy_jupyter_command.setEnabled(False)
        self.action_stop_jupyter.setEnabled(False)
        self.action_python_console.triggered.connect(
            self.show_python_console
        )
        self.action_start_jupyter.triggered.connect(
            self.start_jupyter_kernel
        )
        self.action_copy_jupyter_command.triggered.connect(
            self.copy_jupyter_connection_command
        )
        self.action_stop_jupyter.triggered.connect(
            self.stop_jupyter_kernel
        )
        self.commands_menu = self.utilities_menu.addMenu("Commands")
        self.action_command_palette = self.commands_menu.addAction(
            "Command palette..."
        )
        self.action_command_palette.setShortcuts(
            [QKeySequence("Ctrl+K"), QKeySequence("Meta+K")]
        )
        self.action_command_palette.triggered.connect(
            self.show_command_palette
        )
        self.action_shortcut_editor = self.commands_menu.addAction(
            "Keyboard shortcuts..."
        )
        self.action_shortcut_editor.triggered.connect(
            self.show_shortcut_editor
        )
        self.favorites_menu = self.commands_menu.addMenu("Favorites")
        self.recent_menu = self.commands_menu.addMenu("Recent")
        self._build_command_registry()
        self._install_command_shortcuts()
        self._rebuild_command_menus()
        self._refresh_browser()
        self.statusBar().showMessage(
            "Load data, display it, then use the last image window touched."
        )
        self._mark_experiment_clean()
        self._install_autosave()
        if Preferences.load(self.settings).show_processing:
            defer_call(self, self._show_processing_window, 0)

    # ------------------------------------------------------------ autosave
    def _install_autosave(self) -> None:
        self.autosave = AutosaveManager(
            prepare=self._prepare_experiment_for_saving,
            experiment=lambda: self.experiment,
            project_path=lambda: self.project_path,
            busy=self._long_processing_running,
            state_key=lambda: (
                self._autosave_generation,
                self._experiment_light_fingerprint(),
            ),
            parent=self,
        )
        self.autosave.saved.connect(
            lambda _path: self.statusBar().showMessage(
                "Autosaved a recovery copy of the experiment.", 4000
            )
        )
        self.autosave.failed.connect(lambda message: self.notify(message, 8000))
        self.autosave.skipped.connect(
            lambda message: self.statusBar().showMessage(message, 6000)
        )
        preferences = Preferences.load(self.settings)
        self.autosave.configure(
            preferences.autosave_enabled, preferences.autosave_minutes
        )

    def _prepare_experiment_for_saving(self) -> None:
        """Put pending edits into the experiment (Save and autosave)."""
        self._commit_open_notebooks()
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )

    def _long_processing_running(self) -> bool:
        return bool(
            self._saving
            or self._alignment_running
            or self._xmld_fit_thread is not None
            or any(window.is_running for window in self.spectral_pca_windows)
        )

    def offer_autosave_recovery(self) -> bool:
        """At startup: offer recovery files left by a session that did not
        close normally. Returns True if one was recovered."""
        for entry in find_recoverable():
            when = entry["saved_utc"]
            try:
                when = datetime.fromisoformat(when).astimezone().strftime(
                    "%Y-%m-%d %H:%M"
                )
            except ValueError:
                pass
            prompt = QMessageBox(self)
            prompt.setIcon(QMessageBox.Icon.Warning)
            prompt.setWindowTitle("Recover experiment")
            prompt.setText(
                f"athina did not close normally. An autosaved copy of "
                f"{entry['name']} from {when} was found."
            )
            prompt.setInformativeText(
                "Recover opens the copy; save it to keep it. Discard deletes "
                "the copy. Later keeps it and asks again at the next start."
                + (
                    f"\n\nExperiment file: {entry['project_path']}"
                    if entry["project_path"]
                    else ""
                )
            )
            recover = prompt.addButton("Recover", QMessageBox.ButtonRole.AcceptRole)
            discard = prompt.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
            prompt.addButton("Later", QMessageBox.ButtonRole.RejectRole)
            prompt.setDefaultButton(recover)
            prompt.exec()
            clicked = prompt.clickedButton()
            if clicked is discard:
                delete_recovery(entry["path"])
                continue
            if clicked is recover:
                return self._recover_autosave(entry)
        return False

    def _recover_autosave(self, entry: dict) -> bool:
        path = Path(entry["path"])
        if not self.open_experiment_file(path, confirm_unsaved=False, remember=False):
            return False
        # Back to the user's file (or untitled); unsaved until they save.
        self.project_path = entry["project_path"]
        self._rebind_script_session()
        self._update_project_title()
        self.autosave.adopt(path)
        self._mark_experiment_dirty("recovered_autosave")
        self.notify(
            f"Recovered {entry['name']}. Save the experiment to keep it."
        )
        return True

    def show_preferences(self) -> None:
        preferences = Preferences.load(self.settings)
        if not self.settings.contains(PREFERENCES_KEY):
            defaults = self._image_display_defaults()
            preferences = replace(
                preferences,
                contrast_mode=defaults.get("contrast_mode", preferences.contrast_mode),
                auto_contrast=not defaults.get("lock_contrast", False),
                worker_count=self.processing.spin_workers.value(),
            )
        dialog = PreferencesDialog(preferences, self)
        dialog.applied.connect(self._apply_preferences)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _set_zprofile_statistic(self, statistic: str) -> None:
        """What the next z-profile adds up in its ROI (Operations >
        Profilers), as Preferences > Plots says."""
        combo = self.processing.cmb_zprofile_stat
        index = combo.findData(str(statistic))
        if index >= 0:
            combo.setCurrentIndex(index)

    def _apply_preferences(self, preferences: Preferences) -> None:
        previous = Preferences.load(self.settings)
        preferences.save(self.settings)
        # New graphs take the plot defaults; open ones keep their own.
        set_plot_defaults(preferences)
        if preferences.zprofile_statistic != previous.zprofile_statistic:
            self._set_zprofile_statistic(preferences.zprofile_statistic)
        if (
            preferences.line_profile_width != previous.line_profile_width
            and self.line_profile_window is None
        ):
            self._pending_line_profile_width = preferences.line_profile_width
        self.autosave.configure(
            preferences.autosave_enabled, preferences.autosave_minutes
        )
        apply_appearance(
            preferences.appearance,
            plots_white=preferences.plots_white,
        )
        defaults = self._image_display_defaults()
        defaults.update(
            colormap=preferences.colormap, contrast_mode=preferences.contrast_mode,
            lock_contrast=not preferences.auto_contrast,
            histogram_visible=preferences.histogram_visible,
            aspect_1_to_1=preferences.aspect_locked,
            use_aspect_default=True,
        )
        defaults.pop("gradient", None)
        self.settings.setValue(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY, json.dumps(defaults))
        # Current jobs retain their captured parameters.
        if not self._alignment_running:
            self.processing.spin_workers.setValue(min(
                preferences.worker_count or available_worker_count(),
                self.processing.spin_workers.maximum(),
            ))
        else:
            self._pending_preference_workers = preferences.worker_count
        self.processing.set_image_display_defaults_available(True)
        self.notify(
            "Preferences saved. Display and plot defaults apply to new windows."
        )

    def _connect_workspace(self) -> None:
        self.workspace.load_paths_requested.connect(self.load_workspace_paths)
        self.workspace.files_dropped.connect(self.import_dropped_files)
        self.setAcceptDrops(True)
        self.workspace.load_stack_paths_requested.connect(
            self.load_workspace_stack_paths
        )
        self.workspace.load_id_stack_requested.connect(
            self.load_id_stack_from_root
        )
        self.workspace.xps_from_saved_settings_requested.connect(
            self.xps_profiles_from_saved_settings
        )
        self.workspace.xps_saved_settings_provider = (
            lambda: isinstance(
                (self._saved_xps_parameters() or {}).get("scale"), dict
            )
        )
        self.workspace.load_pattern_stack_requested.connect(
            lambda pattern, subfolders: self.load_pattern_stack_from_root(
                pattern, include_subfolders=subfolders
            )
        )
        self.workspace.browse_experiment_requested.connect(
            self.browse_experiment_dialog
        )
        self.workspace.browse_paths_requested.connect(
            self.browse_experiment_paths
        )
        self.workspace.import_experiment_nodes_requested.connect(
            self.import_experiment_nodes
        )
        self.workspace.display_requested.connect(self.display_experiment_item)
        self.workspace.remove_items_requested.connect(
            self.remove_experiment_items
        )
        self.workspace.remove_folder_requested.connect(
            self.remove_experiment_folder
        )
        self.workspace.rename_item_requested.connect(
            self.rename_experiment_item
        )
        self.workspace.rename_folder_requested.connect(
            self.rename_experiment_folder
        )
        self.workspace.rename_item_to_requested.connect(
            self.rename_experiment_item
        )
        self.workspace.rename_folder_to_requested.connect(
            self.rename_experiment_folder
        )
        self.workspace.create_folder_requested.connect(self.create_data_folder)
        self.workspace.set_current_folder_requested.connect(
            self.set_current_data_folder
        )
        self.workspace.show_metadata_requested.connect(self.show_item_metadata)
        self.workspace.show_folder_note_requested.connect(self.show_folder_note)
        self.workspace.edit_data_requested.connect(self.show_data_editor)
        self.workspace.selection_changed.connect(
            self._update_saved_drift_selection
        )
        self.workspace.show_analysis_geometry_requested.connect(
            self.show_analysis_geometry
        )
        self.workspace.show_profile_overview_requested.connect(
            self.show_saved_profiles_overview
        )
        self.workspace.set_scaling_requested.connect(self.set_item_scaling)
        self.workspace.average_item_requested.connect(
            self.average_experiment_item
        )
        self.workspace.move_item_requested.connect(self.move_experiment_item)
        self.workspace.move_items_requested.connect(
            self.move_experiment_items
        )
        self.workspace.move_folder_requested.connect(
            self.move_experiment_folder
        )
        self.workspace.backup_item_requested.connect(
            self.backup_experiment_item
        )
        self.workspace.restore_backup_requested.connect(
            self.restore_experiment_backup
        )
        self.workspace.make_copy_requested.connect(
            self.make_experiment_copy
        )
        self.workspace.combine_4d_requested.connect(self.combine_stacks_to_4d)
        self.workspace.rgb_composite_requested.connect(self.show_rgb_composite)
        self.workspace.make_stack_requested.connect(
            self.make_stack_from_selected
        )
        self.workspace.make_transient_stack_requested.connect(
            self.make_transient_stack_from_selected
        )
        self.workspace.profile_graph_targets_provider = (
            self._profile_append_graph_targets
        )
        self.workspace.append_profiles_to_graph_requested.connect(
            self.append_profiles_to_graph
        )
        self.workspace.root_changed.connect(
            lambda path: self.settings.setValue("loader/root_path", path)
        )

        self.processing.show_roi_toggled.connect(self.show_active_roi)
        self.processing.line_roi_toggled.connect(self.show_active_line_roi)
        self.processing.alignment_roi_toggled.connect(
            self.show_alignment_roi
        )
        self.processing.z_profile_requested.connect(self.plot_z_profile)
        self.processing.line_profile_requested.connect(self.plot_line_profile)
        self.processing.xps_profile_requested.connect(
            self.launch_xps_profile
        )
        self.processing.draw_mode_requested.connect(
            self.start_active_drawing
        )
        self.processing.line_slice_requested.connect(self.plot_line_slice)
        self.processing.alignment_requested.connect(self.run_alignment)
        self.processing.automatic_alignment_requested.connect(
            lambda: self.run_alignment(auto_roi=True)
        )
        self.processing.apply_saved_drift_requested.connect(
            self.apply_selected_saved_drift
        )
        self.processing.restore_requested.connect(self.restore_original_stack)
        self.processing.manual_drift_enabled_toggled.connect(
            self.set_manual_drift_enabled
        )
        self.processing.manual_anchor_requested.connect(
            self.set_manual_drift_anchor
        )
        self.processing.manual_drift_image_requested.connect(
            self.drift_current_image_manually
        )
        self.processing.manual_cascade_requested.connect(
            self.cascade_manual_drift
        )
        self.processing.manual_click_drift_toggled.connect(
            self.set_click_to_drift
        )
        self.processing.linear_drift_requested.connect(
            self.linear_manual_drift
        )
        self.processing.save_global_reference_requested.connect(
            self.save_global_drift_reference
        )
        self.processing.show_global_reference_toggled.connect(
            self.show_global_drift_reference
        )
        self.processing.global_reference_drift_requested.connect(
            self.drift_wrt_global_reference
        )
        self.processing.average_stack_requested.connect(
            self.average_active_stack
        )
        self.processing.average_delete_stack_requested.connect(
            self.average_and_delete_active_stack
        )
        self.processing.flip_stack_requested.connect(self.flip_active_stack)
        self.processing.fft_requested.connect(self.fft_active_stack)
        self.processing.extract_chunks_requested.connect(self.extract_active_chunks)
        self.processing.split_chunks_requested.connect(self.split_active_chunks_to_folder)
        self.processing.remove_chunks_requested.connect(self.remove_active_chunks)
        self.processing.swap_chunks_requested.connect(self.swap_active_layers_and_chunks)
        self.processing.average_chunks_requested.connect(
            lambda: self.reduce_active_chunks("mean")
        )
        self.processing.sum_chunks_requested.connect(
            lambda: self.reduce_active_chunks("sum")
        )
        self.processing.t_profile_requested.connect(self.plot_t_profile)
        self.processing.tz_map_requested.connect(self.make_active_tz_map)
        self.processing.combine_chunks_requested.connect(
            lambda: self.combine_stacks_to_4d(self.workspace.selected_item_ids())
        )
        self.processing.rotate_axes_requested.connect(self.rotate_active_axes)
        self.processing.bin_image_requested.connect(self.bin_active_image)
        self.processing.resample_image_requested.connect(
            self.resample_active_image
        )
        self.processing.rgb_to_grayscale_requested.connect(
            self.convert_active_rgb_to_grayscale
        )
        self.processing.grayscale_to_rgb_requested.connect(
            self.apply_false_color_to_active_image
        )
        self.processing.normalize_by_image_requested.connect(
            self.normalize_active_stack_by_image
        )
        self.processing.normalize_by_line_requested.connect(
            self.normalize_active_stack_by_line
        )
        self.processing.normalize_by_stack_requested.connect(
            self.normalize_active_stack_by_stack
        )
        self.processing.centre_histogram_requested.connect(
            self.centre_active_histogram
        )
        self.processing.rotate_image_requested.connect(
            self.open_image_rotation
        )
        self.processing.image_calculation_requested.connect(
            self.calculate_selected_image_expression
        )
        self.processing.interactive_image_calculation_requested.connect(
            self.open_interactive_image_calculation
        )
        self.processing.remove_background_requested.connect(
            self.remove_active_background
        )
        self.processing.flatten_background_requested.connect(
            self.flatten_active_background
        )
        self.one_d_operations.operation_result_requested.connect(
            self._save_1d_profile_operation
        )
        self.one_d_operations.baseline_requested.connect(
            self.open_profile_baseline_subtraction
        )
        self.one_d_operations.background_requested.connect(
            self.open_xps_background_subtraction
        )
        self.one_d_operations.peak_fit_requested.connect(self.open_peak_fit)
        self.one_d_operations_window.user_hidden.connect(
            self._one_d_operations_window_user_hidden
        )
        self.four_d_processing_window.user_hidden.connect(
            lambda: self._mark_experiment_layout_dirty(
                "four_d_processing_hidden"
            )
        )
        self.processing.filter_image_requested.connect(
            self.filter_active_image
        )
        self.processing.threshold_image_requested.connect(
            self.threshold_active_image
        )
        self.processing.fft_filter_requested.connect(
            self.open_fft_filter
        )
        self.processing.detect_edges_requested.connect(
            self.detect_active_edges
        )
        self.processing.insert_images_requested.connect(
            self.insert_selected_images
        )
        self.processing.append_images_requested.connect(
            self.append_selected_images
        )
        self.processing.unpack_to_source_requested.connect(
            self.unpack_active_stack_to_sources
        )
        self.processing.save_layer_requested.connect(
            self.save_active_layer
        )
        self.processing.remove_images_requested.connect(
            self.remove_active_images
        )
        self.processing.extract_images_requested.connect(
            self.extract_active_images
        )
        self.processing.extract_images_to_folder_requested.connect(
            self.extract_active_images_to_folder
        )
        self.processing.partition_stack_requested.connect(
            self.partition_active_stack
        )
        self.processing.partition_image_requested.connect(
            self.partition_active_image
        )
        self.processing.save_roi_view_requested.connect(
            self.save_active_roi_view
        )
        self.processing.apply_roi_view_requested.connect(
            lambda visible_only=False: self.apply_saved_roi_view(
                visible_only=visible_only
            )
        )
        self.processing.save_image_display_defaults_requested.connect(
            self.save_active_image_display_defaults
        )
        self.processing.apply_image_display_defaults_requested.connect(
            self.apply_image_display_defaults
        )
        self.processing.linked_view_requested.connect(
            self.toggle_linked_view
        )
        self.processing.rotate_image_from_metadata_requested.connect(
            self.rotate_active_image_from_metadata
        )
        self.processing.measure_distance_requested.connect(
            lambda: self.start_active_measurement("distance")
        )
        self.processing.measure_angle_requested.connect(
            lambda: self.start_active_measurement("angle")
        )
        self.processing.measurement_stopped_requested.connect(
            self.stop_active_measurement
        )
        self.processing.mark_distance_requested.connect(
            lambda: self.mark_active_measurement("distance")
        )
        self.processing.mark_angle_requested.connect(
            lambda: self.mark_active_measurement("angle")
        )
        self.processing.edit_measurement_markings_toggled.connect(
            self.set_active_measurement_marking_editing
        )
        self.processing.clear_measurement_markings_requested.connect(
            self.clear_active_measurement_markings
        )
        self.processing.set_measurement_scale_requested.connect(
            self.set_active_measurement_scale
        )
        self.processing.reciprocal_measurement_toggled.connect(
            self.set_active_measurement_reciprocal
        )
        self.processing.inverse_two_pi_toggled.connect(
            self.set_active_measurement_two_pi
        )
        self.workspace.shortcuts_requested.connect(
            self.toggle_shortcut_cheatsheet
        )
        self.workspace.spaces_requested.connect(self.toggle_workplace_spaces)
        self.workspace.console_requested.connect(self.toggle_python_console)
        self.processing.command_palette_requested.connect(
            self.show_command_palette
        )
        self.processing.calculate_xmcd_requested.connect(
            self.calculate_selected_xmcd
        )
        self.processing.interactive_xmcd_requested.connect(
            self.open_interactive_xmcd
        )
        self.processing.xmcd_combinations_requested.connect(
            self.calculate_xmcd_combinations
        )
        self.processing.split_stack_xmcd_requested.connect(
            self.calculate_split_stack_xmcd
        )
        self.processing.random_sample_xmcd_requested.connect(
            self.calculate_random_sample_xmcd
        )
        self.processing.xmld_fit_requested.connect(self.fit_selected_xmld_map)
        self.processing.xmld_inspect_requested.connect(
            self.inspect_saved_xmld_fit
        )
        self.processing.domain_segmentation_requested.connect(
            self.segment_active_domains
        )
        self.processing.domain_polar_plot_requested.connect(
            self.make_domain_polar_plot
        )
        self.processing.angle_histogram_requested.connect(
            self.show_angle_histogram
        )
        self.processing.rgb_composite_requested.connect(
            self.show_rgb_composite
        )
        self.processing.stxm_od_requested.connect(self.stxm_optical_density)
        self.processing.stxm_map_requested.connect(self.stxm_element_map)
        self.processing.stxm_spectrum_requested.connect(self.stxm_spectrum)
        self.processing.sum_rules_requested.connect(self.open_sum_rules)
        self.processing.stxm_dataset_provider = self._stxm_dataset_choices
        self.processing.combination_metadata_toggled.connect(
            self.set_combination_metadata_visible
        )

    def _connect_spaces_panel(self) -> None:
        """Connect the independent Spaces controller."""
        self.spaces_panel.new_requested.connect(self.create_workplace_space)
        self.spaces_panel.delete_requested.connect(
            self.delete_active_workplace_space
        )
        self.spaces_panel.show_all_requested.connect(
            lambda: self.set_workplace_space_mode("all")
        )
        self.spaces_panel.show_orphans_requested.connect(
            lambda: self.set_workplace_space_mode("orphans")
        )
        self.spaces_panel.row_clicked.connect(
            self._workplace_space_row_clicked
        )
        self.spaces_panel.rename_requested.connect(
            self.rename_workplace_space
        )

    def _workplace_spaces_state(self) -> dict:
        """Return a normalized, experiment-persistent Spaces state."""
        state = self.experiment.metadata.get(WORKPLACE_SPACES_METADATA_KEY)
        if not isinstance(state, dict):
            state = {}
            self.experiment.metadata[WORKPLACE_SPACES_METADATA_KEY] = state
        spaces = state.get("spaces")
        if not isinstance(spaces, list) or not spaces:
            spaces = [{"name": "Main"}]
            state["spaces"] = spaces
        normalized = []
        seen = set()
        for entry in spaces:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            if not name or name.casefold() in seen:
                continue
            seen.add(name.casefold())
            normalized.append({"name": name})
        if not normalized:
            normalized = [{"name": "Main"}]
        state["spaces"] = normalized
        state["active_index"] = max(
            0,
            min(int(state.get("active_index", 0)), len(normalized) - 1),
        )
        if state.get("mode") not in {"space", "all", "orphans"}:
            state["mode"] = "space"
        if not isinstance(state.get("assignments"), dict):
            state["assignments"] = {}
        return state

    def _space_window_entries(self) -> list[tuple[str, object]]:
        """Return currently existing windows with stable assignment keys."""
        entries = [
            ("operations", self.processing_window),
            ("one_d_operations", self.one_d_operations_window),
            ("four_d_processing", self.four_d_processing_window),
            ("tasks", self.task_center),
        ]
        if self.python_console_window is not None:
            entries.append(("python_console", self.python_console_window))
        entries.extend(
            (f"operation_panel:{panel_id}", window)
            for panel_id, window in self.individual_processing_windows.items()
        )
        entries.extend(
            (f"image:{item_id}", window)
            for item_id, window in self.stack_display_windows.items()
        )
        entries.extend(
            (f"image_instance:{display_id}", window)
            for display_id, window
            in self.additional_stack_display_windows.items()
        )
        entries.extend(
            (f"profile:{profile_id}", window)
            for profile_id, window in self._all_saved_profile_entries()
        )
        entries.extend(
            (f"metadata:{item_id}", window)
            for item_id, window in self.metadata_windows.items()
        )
        entries.extend(
            (f"folder_note:{folder_id}", window)
            for folder_id, window in self.folder_note_windows.items()
        )
        entries.extend(
            (f"notebook:{notebook_id}", window)
            for notebook_id, window in self.notebook_windows.items()
        )
        entries.extend(
            (f"profile_overview:{source_id}", window)
            for source_id, window in self.saved_profile_overview_windows.items()
        )
        for key, attribute in (
            ("live_profile:z", "z_profile_window"),
            ("live_profile:t", "t_profile_window"),
            ("live_profile:line", "line_profile_window"),
            ("live_profile:plane", "line_slice_window"),
        ):
            window = getattr(self, attribute)
            if window is not None:
                entries.append((key, window))
        seen_xps_windows = set()
        for source_id, window in self.xps_profile_windows.items():
            if window is None:
                continue
            seen_xps_windows.add(id(window))
            entries.append((f"live_profile:xps:{source_id}", window))
        if (
            self.xps_profile_window is not None
            and id(self.xps_profile_window) not in seen_xps_windows
        ):
            source_id = (
                self._profile_window_source_id(self.xps_profile_window)
                or "active"
            )
            entries.append(
                (f"live_profile:xps:{source_id}", self.xps_profile_window)
            )
        return entries

    def _all_saved_profile_entries(
        self,
    ) -> list[tuple[str, SavedProfileWindow]]:
        """Return primary and extra saved-profile graph windows."""
        return self.saved_profile_registry.entries()

    def _saved_profile_viewers_for_item(
        self,
        item_id: str,
    ) -> list[SavedProfileWindow]:
        return self.saved_profile_registry.viewers_for_item(item_id)

    def _saved_profile_viewer_for_item(
        self,
        item_id: str,
    ) -> SavedProfileWindow | None:
        return self.saved_profile_registry.first_for_item(item_id)

    def _space_key_for_window(self, target) -> str | None:
        for key, window in self._space_window_entries():
            if window is target:
                return key
        return None

    def _space_key_for_display_key(self, display_key: str) -> str | None:
        key = str(display_key or "")
        if not key:
            return None
        if key in self.stack_display_windows:
            return f"image:{key}"
        if key in self.additional_stack_display_windows:
            return f"image_instance:{key}"
        if (
            self.line_slice_window is not None
            and key == str(getattr(self.line_slice_window, "display_id", ""))
        ):
            return "live_profile:plane"
        return None

    @staticmethod
    def _space_key_is_image_like(key: str) -> bool:
        return (
            str(key).startswith("image:")
            or str(key).startswith("image_instance:")
            or str(key) == "live_profile:plane"
        )

    @staticmethod
    def _space_key_is_profile_like(key: str) -> bool:
        return (
            str(key).startswith("live_profile:")
            or str(key).startswith("profile:")
            or str(key).startswith("profile_overview:")
        )

    def _space_display_key_for_entry(self, key: str, window) -> str:
        if self._space_key_is_image_like(key):
            return str(getattr(window, "display_id", "") or "")
        return ""

    def _space_source_item_id_for_entry(self, key: str, window) -> str:
        if str(key).startswith("image:") or str(key).startswith(
            "image_instance:"
        ):
            return str(getattr(window, "item_id", "") or "")
        if str(key).startswith("profile_overview:"):
            return str(key).split(":", 1)[1]
        if str(key).startswith("profile:"):
            item = self.experiment.get(str(getattr(window, "item_id", "")))
            metadata = get_analysis_metadata(item) if item is not None else None
            source = metadata.get("source", {}) if isinstance(metadata, dict) else {}
            if isinstance(source, dict):
                return str(source.get("item_id", "") or "")
            return ""
        if str(key).startswith("live_profile:xps:"):
            source_id = self._profile_window_source_id(window)
            if source_id:
                return source_id
            fallback = str(key).rsplit(":", 1)[-1]
            return "" if fallback == "active" else fallback
        if str(key).startswith("live_profile:"):
            return self._profile_window_source_id(window)
        return ""

    def _space_directly_linked_window_keys(
        self,
        seed_key: str,
    ) -> set[str]:
        entries = dict(self._space_window_entries())
        seed_window = entries.get(seed_key)
        if seed_window is None or seed_key in SPACE_UTILITY_WINDOW_KEYS:
            return set()
        seed_display_key = self._space_display_key_for_entry(
            seed_key,
            seed_window,
        )
        seed_source_display_key = str(
            getattr(seed_window, "_source_display_id", "") or ""
        )
        seed_source_item_id = self._space_source_item_id_for_entry(
            seed_key,
            seed_window,
        )
        seed_is_image_like = self._space_key_is_image_like(seed_key)
        seed_is_profile_like = self._space_key_is_profile_like(seed_key)

        linked_keys = set()
        linked_display_key = self._linked_views.get(seed_display_key)
        if (
            seed_display_key
            and linked_display_key
            and self._linked_views.get(str(linked_display_key))
            == seed_display_key
        ):
            linked_space_key = self._space_key_for_display_key(
                str(linked_display_key)
            )
            if linked_space_key is not None:
                linked_keys.add(linked_space_key)

        for candidate_key, candidate_window in entries.items():
            if (
                candidate_key == seed_key
                or candidate_key in SPACE_UTILITY_WINDOW_KEYS
            ):
                continue
            candidate_display_key = self._space_display_key_for_entry(
                candidate_key,
                candidate_window,
            )
            candidate_source_display_key = str(
                getattr(candidate_window, "_source_display_id", "") or ""
            )
            candidate_source_item_id = self._space_source_item_id_for_entry(
                candidate_key,
                candidate_window,
            )
            candidate_is_image_like = self._space_key_is_image_like(
                candidate_key
            )
            candidate_is_profile_like = self._space_key_is_profile_like(
                candidate_key
            )
            if candidate_is_profile_like and not candidate_window.isVisible():
                continue

            if (
                seed_display_key
                and candidate_source_display_key == seed_display_key
            ):
                linked_keys.add(candidate_key)
                continue
            if (
                candidate_display_key
                and seed_source_display_key == candidate_display_key
            ):
                linked_keys.add(candidate_key)
                continue
            if (
                seed_source_item_id
                and candidate_source_item_id == seed_source_item_id
                and (
                    (seed_is_image_like and candidate_is_profile_like)
                    or (seed_is_profile_like and candidate_is_image_like)
                )
            ):
                linked_keys.add(candidate_key)
        return linked_keys

    def _space_linked_window_group_keys(self, key: str) -> set[str]:
        group = {str(key)}
        pending = [str(key)]
        while pending:
            current = pending.pop()
            for linked_key in self._space_directly_linked_window_keys(current):
                if linked_key in group:
                    continue
                group.add(linked_key)
                pending.append(linked_key)
        return group

    def _all_stack_display_entries(
        self,
    ) -> list[tuple[str, StackDisplayWindow]]:
        """Return every image display, including duplicate instances."""
        entries = list(self.stack_display_windows.items())
        entries.extend(self.additional_stack_display_windows.items())
        return entries

    def _display_key_for_window(
        self,
        window: StackDisplayWindow | None,
    ) -> str:
        if window is None:
            return str(self.active_window_id or "")
        return str(getattr(window, "display_id", window.item_id))

    def _stack_display_for_key(
        self,
        display_key: str,
    ) -> StackDisplayWindow | None:
        key = str(display_key)
        return (
            self.stack_display_windows.get(key)
            or self.additional_stack_display_windows.get(key)
        )

    def _stack_displays_for_item(
        self,
        item_id: str,
    ) -> list[StackDisplayWindow]:
        """Return all display instances for one dataset."""
        target_id = str(item_id)
        return [
            window
            for source_id, window in self._all_stack_display_entries()
            if window.item_id == target_id
        ]

    def eventFilter(self, watched, event) -> bool:
        """Track the last active athina window and adopt new windows."""
        if sip.isdeleted(watched):
            # An object being torn down (e.g. a native QWindow) can still
            # deliver events through the application-wide filter.
            return False
        if event.type() == QEvent.Type.KeyPress:
            line_slice = getattr(self, "line_slice_window", None)
            if line_slice is not None and line_slice.isVisible():
                try:
                    watched_window = watched.window()
                except AttributeError:
                    watched_window = None
                if (
                    watched_window is line_slice
                    and line_slice._handle_histogram_shortcut_event(event)
                ):
                    return True
            if self._handle_histogram_shortcut_for_window(watched, event):
                return True
            if self._handle_command_shortcut(watched, event):
                return True
        elif event.type() == QEvent.Type.WindowActivate:
            self._maybe_set_1d_operations_target(watched)
            if watched not in {self, self.spaces_panel}:
                key = self._space_key_for_window(watched)
                if key is not None and key not in SPACE_UTILITY_WINDOW_KEYS:
                    self._spaces_last_window = watched
                    self.spaces_panel.set_top_window(watched.windowTitle())
        elif event.type() == QEvent.Type.Show and watched is not self.spaces_panel:
            defer_call(watched, lambda target=watched: self._register_space_window(target), 0)
            self._mark_window_layout_dirty(watched)
        elif event.type() == QEvent.Type.Hide:
            self._mark_window_layout_dirty(watched)
            if self._space_key_for_window(watched) is not None:
                self._schedule_spaces_orphan_update()
        elif event.type() in {
            QEvent.Type.Move,
            QEvent.Type.Resize,
            QEvent.Type.WindowStateChange,
        }:
            self._mark_window_layout_dirty(watched)
        try:
            return super().eventFilter(watched, event)
        except RuntimeError:  # the watched object was deleted meanwhile
            return False

    def _mark_window_layout_dirty(self, window) -> None:
        key = self._space_key_for_window(window)
        if key is not None and key not in SPACE_UTILITY_WINDOW_KEYS:
            self._mark_experiment_layout_dirty("layout_window_event")

    @staticmethod
    def _shortcut_text_from_event(event) -> str:
        key = int(event.key())
        modifier_keys = {
            int(Qt.Key.Key_Shift),
            int(Qt.Key.Key_Control),
            int(Qt.Key.Key_Alt),
            int(Qt.Key.Key_Meta),
        }
        if key in modifier_keys:
            return ""
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        modifier_value = (
            int(modifiers.value)
            if hasattr(modifiers, "value")
            else int(modifiers)
        )
        return QKeySequence(modifier_value | key).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    @classmethod
    def _shortcut_candidates_from_event(cls, event) -> list[str]:
        """Key sequences an event may stand for, across keyboard layouts.

        Symbols such as "/" need Shift (Swedish: Shift+7) or Option on many
        layouts, and macOS may report the physical key instead of the
        symbol. Besides the literal sequence, also try the typed character
        with only Cmd/Ctrl, so "⌘/" matches however the "/" was produced.
        """
        candidates = [cls._shortcut_text_from_event(event)]
        key = int(event.key())
        modifiers = event.modifiers()
        command_modifiers = modifiers & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        command_value = (
            int(command_modifiers.value)
            if hasattr(command_modifiers, "value")
            else int(command_modifiers)
        )
        symbol_keys = []
        text = event.text()
        if len(text) == 1 and text.isprintable() and not text.isalnum():
            symbol_keys.append(ord(text))
        is_letter = int(Qt.Key.Key_A) <= key <= int(Qt.Key.Key_Z)
        if not is_letter and 0x20 < key < 0x7F and not chr(key).isalnum():
            symbol_keys.append(key)
        for symbol in symbol_keys:
            candidates.append(
                QKeySequence(command_value | symbol).toString(
                    QKeySequence.SequenceFormat.PortableText
                )
            )
        return [value for value in dict.fromkeys(candidates) if value]

    @staticmethod
    def _shortcut_text_from_string(value: str) -> str:
        return QKeySequence(str(value)).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    @staticmethod
    def _shortcut_focus_is_editing(widget) -> bool:
        if widget is None:
            return False
        editing_types = (
            QAbstractSpinBox,
            QComboBox,
            QKeySequenceEdit,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
        )
        return isinstance(widget, editing_types)

    def _handle_command_shortcut(self, watched, event) -> bool:
        if event.isAutoRepeat():
            return False
        focus = QApplication.focusWidget()
        if self._shortcut_focus_is_editing(focus):
            return False
        for sequence in self._shortcut_candidates_from_event(event):
            for command_id in self._shortcut_to_commands.get(sequence, []):
                command = self._commands.get(command_id)
                if command is not None and command.is_enabled():
                    self.run_command(command_id)
                    return True
        return False

    def _handle_histogram_shortcut_for_window(self, watched, event) -> bool:
        if event.isAutoRepeat():
            return False
        focus = QApplication.focusWidget()
        if self._shortcut_focus_is_editing(focus):
            return False
        sequence = self._shortcut_text_from_event(event)
        if self._shortcut_to_command.get(sequence) != "range_panel":
            return False
        try:
            watched_window = watched.window()
        except AttributeError:
            watched_window = None
        button = getattr(watched_window, "btn_hist", None)
        if button is None:
            return False
        button.setChecked(not button.isChecked())
        return True

    def _register_space_window(self, window) -> None:
        """A window the user opens joins the selected space, with the Spaces
        panel open or not, so no new window is left without a space.

        A window that belonged to another space moves to the selected one
        (it is on screen now; that space is hidden), and a pinned window
        stays pinned. Windows restored with an experiment are marked known
        before they show, so they keep the space saved with it.
        """
        key = self._space_key_for_window(window)
        if key is None or key in SPACE_UTILITY_WINDOW_KEYS:
            return
        if window in self._spaces_known_windows:
            return
        if not window.isVisible():
            return  # closed again before this ran: it registers when shown
        self._spaces_known_windows.add(window)
        state = self._workplace_spaces_state()
        active_name = state["spaces"][state["active_index"]]["name"]
        previous = state["assignments"].get(key)
        if previous not in {active_name, PINNED_SPACE_TAG}:
            state["assignments"][key] = active_name
            if previous and any(space["name"] == previous for space in state["spaces"]):
                self.notify(
                    f"Moved {window.windowTitle()} from space "
                    f"\u201c{previous}\u201d to \u201c{active_name}\u201d.",
                    6000,
                )
        self._schedule_spaces_orphan_update()

    def _mark_space_windows_known(self) -> None:
        """Windows open now are not new to Spaces: they keep their space."""
        self._spaces_known_windows = weakref.WeakSet(
            window for _key, window in self._space_window_entries()
        )

    def _adopt_visible_orphans(self) -> list[str]:
        """Windows on screen that belong to no space join the selected one,
        so nothing disappears when a space view is applied. Orphans that are
        out of sight (e.g. from a deleted space) stay orphans."""
        state = self._workplace_spaces_state()
        active_name = state["spaces"][state["active_index"]]["name"]
        adopted = []
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS or state["assignments"].get(key):
                continue
            try:
                visible = window.isVisible()
            except RuntimeError:
                continue
            if visible:
                state["assignments"][key] = active_name
                adopted.append(key)
        return adopted

    # ----------------------------------------------------- orphan indicator
    @staticmethod
    def _space_window_is_open(window) -> bool:
        """On screen, or hidden by the Spaces view (not closed by the user)."""
        try:
            return bool(
                window.isVisible()
                or getattr(window, "_hidden_by_spaces_view", False)
            )
        except RuntimeError:
            return False

    def _spaces_orphan_counts(self) -> tuple[int, int]:
        """(open windows in no space, how many of them the view hides)."""
        state = self.experiment.metadata.get(WORKPLACE_SPACES_METADATA_KEY)
        assignments = state.get("assignments") if isinstance(state, dict) else None
        if not isinstance(assignments, dict):
            assignments = {}
        count = hidden = 0
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS or assignments.get(key):
                continue
            if not self._space_window_is_open(window):
                continue
            count += 1
            try:
                hidden += not window.isVisible()
            except RuntimeError:
                pass
        return count, hidden

    def _update_spaces_orphan_indicator(self) -> None:
        self._spaces_orphan_update_pending = False
        self.spaces_panel.set_orphans(*self._spaces_orphan_counts())

    def _schedule_spaces_orphan_update(self) -> None:
        if self._spaces_orphan_update_pending or not self.spaces_panel.isVisible():
            return
        self._spaces_orphan_update_pending = True
        defer_call(self, self._update_spaces_orphan_indicator, 0)

    def toggle_workplace_spaces(self) -> None:
        """Show the Spaces panel, or close it when it is already open."""
        if self.spaces_panel.isVisible():
            self.spaces_panel.close()
            return
        self.show_workplace_spaces()

    def show_workplace_spaces(self) -> None:
        """Launch the independent Spaces panel."""
        state = self._workplace_spaces_state()
        self._mark_space_windows_known()
        if state["mode"] == "space":
            # Windows on screen without a space join the selected one, so
            # opening Spaces never makes them disappear.
            self._adopt_visible_orphans()
        self._refresh_spaces_panel()
        show_remembered(self.spaces_panel, "spaces", self, activate=True)
        self.processing_window.show()
        if state["mode"] != "all":
            self._apply_workplace_space_visibility()

    def _refresh_spaces_panel(self) -> None:
        state = self._workplace_spaces_state()
        self.spaces_panel.set_spaces(
            state["spaces"],
            state["active_index"],
            mode=state["mode"],
        )
        self.spaces_panel.set_orphans(*self._spaces_orphan_counts())
        if self._spaces_last_window is not None:
            try:
                key = self._space_key_for_window(self._spaces_last_window)
                if (
                    key is None
                    or key in SPACE_UTILITY_WINDOW_KEYS
                ):
                    self._spaces_last_window = None
                    self.spaces_panel.set_top_window(None)
                else:
                    self.spaces_panel.set_top_window(
                        self._spaces_last_window.windowTitle()
                    )
            except RuntimeError:
                self._spaces_last_window = None
                self.spaces_panel.set_top_window(None)

    def _unique_space_name(self, proposed: str, ignore_index=None) -> bool:
        name = str(proposed).strip()
        if not name:
            return False
        spaces = self._workplace_spaces_state()["spaces"]
        return all(
            index == ignore_index
            or str(space["name"]).casefold() != name.casefold()
            for index, space in enumerate(spaces)
        )

    def _current_layout_space_keys(self) -> set[str]:
        """Return visible window keys that should travel with a layout."""
        keys = set()
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS:
                continue
            try:
                if window.isVisible():
                    keys.add(key)
            except RuntimeError:
                continue
        return keys

    def create_workplace_space(self) -> None:
        state = self._workplace_spaces_state()
        while True:
            name, accepted = QInputDialog.getText(
                self,
                "New Workplace Space",
                "Unique space name:",
            )
            if not accepted:
                return
            name = str(name).strip()
            if self._unique_space_name(name):
                break
            QMessageBox.warning(
                self,
                "Invalid space name",
                "Enter a non-empty name that is not already in use.",
            )
        index = state["active_index"] + 1
        state["spaces"].insert(index, {"name": name})
        state["active_index"] = index
        state["mode"] = "space"
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def delete_active_workplace_space(self) -> None:
        state = self._workplace_spaces_state()
        if not state["spaces"]:
            return
        index = state["active_index"]
        name = state["spaces"][index]["name"]
        answer = QMessageBox.question(
            self,
            "Delete Workplace Space",
            f"Delete '{name}'? Its windows will become unassigned.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        state["spaces"].pop(index)
        for key, assignment in list(state["assignments"].items()):
            if assignment == name:
                state["assignments"].pop(key, None)
        if not state["spaces"]:
            state["spaces"] = [{"name": "Main"}]
        state["active_index"] = min(index, len(state["spaces"]) - 1)
        state["mode"] = "space"
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def rename_workplace_space(self, index: int) -> None:
        state = self._workplace_spaces_state()
        if not 0 <= index < len(state["spaces"]):
            return
        old_name = state["spaces"][index]["name"]
        while True:
            name, accepted = QInputDialog.getText(
                self,
                "Rename Workplace Space",
                "New name:",
                text=old_name,
            )
            if not accepted:
                return
            name = str(name).strip()
            if self._unique_space_name(name, ignore_index=index):
                break
            QMessageBox.warning(
                self,
                "Invalid space name",
                "Enter a non-empty name that is not already in use.",
            )
        state["spaces"][index]["name"] = name
        for key, assignment in list(state["assignments"].items()):
            if assignment == old_name:
                state["assignments"][key] = name
        self._refresh_spaces_panel()

    def _workplace_space_row_clicked(
        self,
        index: int,
        modifiers,
    ) -> None:
        state = self._workplace_spaces_state()
        if not 0 <= index < len(state["spaces"]):
            return
        state["active_index"] = index
        state["mode"] = "space"
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        if alt:
            self._assign_top_window_to_space(PINNED_SPACE_TAG)
        elif shift:
            self._assign_top_window_to_space(
                state["spaces"][index]["name"]
            )
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def _assign_top_window_to_space(self, assignment: str | None) -> None:
        window = self._spaces_last_window
        key = self._space_key_for_window(window)
        if key is None:
            self.notify("Activate an athina window before assigning it.")
            return
        if key in SPACE_UTILITY_WINDOW_KEYS:
            self.notify(f"{window.windowTitle()} is visible in every Space.")
            return
        assignments = self._workplace_spaces_state()["assignments"]
        linked_keys = self._space_linked_window_group_keys(key)
        if assignment is None:
            for linked_key in linked_keys:
                assignments.pop(linked_key, None)
            message = f"Made {window.windowTitle()} an orphan."
        else:
            for linked_key in linked_keys:
                assignments[linked_key] = assignment
            message = (
                f"Pinned {window.windowTitle()} to all spaces."
                if assignment == PINNED_SPACE_TAG
                else f"Moved {window.windowTitle()} to {assignment}."
            )
        if len(linked_keys) > 1:
            message += f" Also moved {len(linked_keys) - 1} linked window(s)."
        self.notify(message)

    def set_workplace_space_mode(self, mode: str) -> None:
        state = self._workplace_spaces_state()
        state["mode"] = "space" if state["mode"] == mode else mode
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def _apply_workplace_space_visibility(self) -> None:
        state = self._workplace_spaces_state()
        mode = state["mode"]
        active_name = state["spaces"][state["active_index"]]["name"]
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS:
                continue
            assignment = state["assignments"].get(key)
            if mode == "all":
                visible = True
            elif mode == "orphans":
                visible = assignment in {None, "", PINNED_SPACE_TAG}
            else:
                visible = assignment in {active_name, PINNED_SPACE_TAG}
            try:
                if (
                    not visible
                    and window.isVisible()
                    and self._space_key_is_profile_like(key)
                ):
                    setattr(window, "_suppress_hidden_signal_once", True)
                    setattr(window, "_hidden_by_workplace_space", True)
                if (
                    visible
                    and self._space_key_is_profile_like(key)
                    and not window.isVisible()
                    and not getattr(window, "_hidden_by_workplace_space", False)
                ):
                    setattr(window, "_hidden_by_spaces_view", False)
                    continue
                # Remember what this view hides, as opposed to windows the
                # user closed (for the Orphans count).
                hidden_by_view = not visible and (
                    window.isVisible()
                    or getattr(window, "_hidden_by_spaces_view", False)
                )
                window.setVisible(visible)
                setattr(window, "_hidden_by_spaces_view", hidden_by_view)
                if visible and self._space_key_is_profile_like(key):
                    setattr(window, "_hidden_by_workplace_space", False)
            except RuntimeError:
                continue
        self._update_spaces_orphan_indicator()

    def _show_processing_window(self, panel_id: str | None = None) -> None:
        self._reattach_all_processing_tabs()
        if not isinstance(panel_id, str):
            panel_id = None
        if panel_id is not None:
            self.processing.select_tab(panel_id)
        show_remembered(self.processing_window, "operations_panel", self)

    def _show_1d_operations_window(
        self,
        _checked: bool = False,
        *,
        user_requested: bool = True,
    ) -> None:
        if user_requested:
            self._one_d_operations_user_hidden = False
        elif self._one_d_operations_user_hidden:
            self.one_d_operations_window.hide()
            return
        show_remembered(
            self.one_d_operations_window,
            "operations_1d_panel",
            self,
        )

    def _show_4d_processing_window(self, _checked: bool = False) -> None:
        """Operations > 4D data processing."""
        show_remembered(
            self.four_d_processing_window,
            "operations_4d_panel",
            self,
        )

    def _one_d_operations_window_user_hidden(self) -> None:
        self._one_d_operations_user_hidden = True
        self._mark_experiment_layout_dirty("one_d_operations_hidden")

    def _show_1d_operations_for(self, target, section: str | None = None) -> None:
        """Open 1D data processing on ``target``'s curve, at ``section``
        ("operations", "smoothing", "baseline" or "fitting")."""
        self._set_1d_operations_target(target)
        self._show_1d_operations_window()
        if section:
            # After the panel's layout has settled, so the scroll is right.
            QTimer.singleShot(0, lambda: self.one_d_operations.show_section(section))

    def _connect_process_menu(self, window) -> None:
        """A profile window's Process ▾ menu works on that window's curve,
        whichever profile is the 1D data processing target."""
        actions = getattr(window, "process_actions", None)
        if not actions:
            return

        def kind() -> str:
            return self._profile_target_type(window)

        actions["peak_fit"].triggered.connect(
            lambda: self.open_peak_fit(window, kind())
        )
        actions["baseline"].triggered.connect(
            lambda: self.open_profile_baseline_subtraction(window, kind())
        )
        actions["background"].triggered.connect(
            lambda: self.open_xps_background_subtraction(window, kind())
        )
        actions["smooth"].triggered.connect(
            lambda: self._show_1d_operations_for(window, "smoothing")
        )
        actions["normalize"].triggered.connect(
            lambda: self._show_1d_operations_for(window, "operations")
        )
        actions["panel"].triggered.connect(
            lambda: self._show_1d_operations_for(window)
        )
        window.process_menu.aboutToShow.connect(
            lambda: actions["background"].setVisible(self._is_xps_curve(window))
        )

    def _is_xps_curve(self, target) -> bool:
        """An XPS spectrum: from an XPS profile, or on an electron-energy
        axis (Shirley and Tougaard backgrounds belong to these only)."""
        if isinstance(target, XPSProfileWindow):
            return True
        if "xps" in str(getattr(target, "profile_type", "") or "").lower():
            return True
        labels = [self._profile_target_axis_labels(target)[0]]
        plot_widget = getattr(target, "plot_widget", None)
        if plot_widget is not None:  # the axis name the graph shows
            labels.append(plot_widget.getPlotItem().getAxis("bottom").labelText)
        text = " ".join(str(label or "") for label in labels).lower()
        return any(
            word in text
            for word in ("binding", "kinetic", "start voltage", "stv")
        )

    def _profile_target_type(self, target) -> str:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            return "z" if analysis_type == "z_profile" else "line"
        return "z" if isinstance(target, ZProfileWindow) else "line"

    def _profile_target_label(self, target) -> str:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            title = (
                target.tabs.tabText(target.tabs.currentIndex())
                if target.tabs.currentIndex() >= 0
                else "Saved profiles"
            )
            return f"{target.windowTitle()} | {title or analysis_type}"
        name = (
            getattr(target, "_source_name", "")
            or getattr(target, "_profile_name", "")
            or target.windowTitle()
        )
        return f"{target.windowTitle()} | {name}"

    def _maybe_set_1d_operations_target(self, target) -> None:
        if isinstance(
            target,
            (
                LineProfileWindow,
                ZProfileWindow,
                XPSProfileWindow,
                SavedProfileWindow,
                SavedProfilesOverviewWindow,
            ),
        ):
            self._set_1d_operations_target(target)

    def _set_1d_operations_target(self, target) -> None:
        if target is None:
            self._one_d_operations_target = None
            self._one_d_operations_profile_type = "line"
            self.one_d_operations.set_profile_target(None)
            return
        self._one_d_operations_target = target
        self._one_d_operations_profile_type = self._profile_target_type(target)
        self.one_d_operations.set_profile_target(
            target,
            label=self._profile_target_label(target),
            profile_type=self._one_d_operations_profile_type,
        )

    def _clear_1d_operations_target_if(self, target) -> None:
        if target is not None and self._one_d_operations_target is target:
            self._set_1d_operations_target(None)

    def _refresh_1d_operations_target(self, target=None) -> None:
        target = target or self._one_d_operations_target
        if target is None:
            self._set_1d_operations_target(None)
            return
        if target is self._one_d_operations_target:
            self._set_1d_operations_target(target)

    def _individual_processing_window(
        self,
        panel_id: str,
    ) -> IndividualProcessingWindow | None:
        entry = self.processing.tab_pages.get(str(panel_id))
        if entry is None:
            return None
        window = self.individual_processing_windows.get(str(panel_id))
        if window is None:
            _page, title = entry
            window = IndividualProcessingWindow(panel_id, title, self)
            window.reattach_requested.connect(
                self._reattach_processing_tab
            )
            self.individual_processing_windows[str(panel_id)] = window
        return window

    def _show_individual_processing_window(
        self,
        panel_id: str,
    ) -> IndividualProcessingWindow | None:
        window = self._individual_processing_window(panel_id)
        page = self.processing.detach_tab(panel_id)
        if window is None or page is None:
            return None
        window.set_panel_widget(page)
        if not window.isVisible():
            place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        return window

    @staticmethod
    def _clamp_rect_to_available(
        left: int,
        top: int,
        width: int,
        height: int,
        available: QRect,
    ) -> QRect:
        width = max(1, min(int(width), available.width()))
        height = max(1, min(int(height), available.height()))
        max_left = available.right() - width + 1
        max_top = available.bottom() - height + 1
        left = min(max(int(left), available.left()), max_left)
        top = min(max(int(top), available.top()), max_top)
        return QRect(left, top, width, height)

    @staticmethod
    def _move_window_frame_inside_available(
        window,
        available: QRect,
        *,
        frame_left: int,
        frame_top: int,
    ) -> None:
        if available.isEmpty():
            return
        frame = window.frameGeometry()
        extra_width = max(0, frame.width() - window.width())
        extra_height = max(0, frame.height() - window.height())
        frame_safety = 12
        max_content_width = max(
            1,
            available.width() - extra_width - frame_safety,
        )
        max_content_height = max(
            1,
            available.height() - extra_height - frame_safety,
        )
        content_width = min(max(1, window.width()), max_content_width)
        content_height = min(max(1, window.height()), max_content_height)
        if (
            content_width != window.width()
            or content_height != window.height()
        ):
            window.resize(content_width, content_height)
            frame = window.frameGeometry()

        frame_offset = window.pos() - frame.topLeft()
        max_left = max(
            available.left(),
            available.right() - frame.width() + 1,
        )
        max_top = max(
            available.top(),
            available.bottom() - frame.height() + 1,
        )
        left = min(max(int(frame_left), available.left()), max_left)
        top = min(max(int(frame_top), available.top()), max_top)
        window.move(left + frame_offset.x(), top + frame_offset.y())

    @classmethod
    def _sidecar_rect_for_frame(
        cls,
        *,
        display_frame: QRect,
        available: QRect,
        window_size: QSize,
        minimum_size: QSize | None = None,
        gap: int = 10,
    ) -> QRect:
        desired_width = max(1, min(int(window_size.width()), available.width()))
        desired_height = max(
            1,
            min(int(window_size.height()), available.height()),
        )
        if minimum_size is None:
            minimum_size = QSize(0, 0)
        min_width = min(
            desired_width,
            max(320, min(int(minimum_size.width()), desired_width)),
        )
        min_height = min(
            desired_height,
            max(240, min(int(minimum_size.height()), desired_height)),
        )

        def vertical_top(height: int) -> int:
            return min(
                max(display_frame.top(), available.top()),
                available.bottom() - int(height) + 1,
            )

        def horizontal_left(width: int) -> int:
            return min(
                max(display_frame.left(), available.left()),
                available.right() - int(width) + 1,
            )

        right_left = display_frame.right() + gap
        right_space = available.right() - right_left + 1
        if right_space >= min_width and available.height() >= min_height:
            width = min(desired_width, right_space)
            height = min(desired_height, available.height())
            return cls._clamp_rect_to_available(
                right_left,
                vertical_top(height),
                width,
                height,
                available,
            )

        left_space = display_frame.left() - gap - available.left()
        if left_space >= min_width and available.height() >= min_height:
            width = min(desired_width, left_space)
            height = min(desired_height, available.height())
            return cls._clamp_rect_to_available(
                display_frame.left() - gap - width,
                vertical_top(height),
                width,
                height,
                available,
            )

        below_top = display_frame.bottom() + gap
        below_space = available.bottom() - below_top + 1
        if available.width() >= min_width and below_space >= min_height:
            width = min(desired_width, available.width())
            height = min(desired_height, below_space)
            return cls._clamp_rect_to_available(
                horizontal_left(width),
                below_top,
                width,
                height,
                available,
            )

        above_space = display_frame.top() - gap - available.top()
        if available.width() >= min_width and above_space >= min_height:
            width = min(desired_width, available.width())
            height = min(desired_height, above_space)
            return cls._clamp_rect_to_available(
                horizontal_left(width),
                display_frame.top() - gap - height,
                width,
                height,
                available,
            )

        return cls._clamp_rect_to_available(
            display_frame.center().x() - desired_width // 2,
            display_frame.center().y() - desired_height // 2,
            desired_width,
            desired_height,
            available,
        )

    def _place_window_beside_display(self, window, display) -> None:
        if display is None:
            self._place_window_on_available_screen(window)
            return
        screen = (
            display.screen()
            or self.screen()
            or QApplication.primaryScreen()
        )
        if screen is None:
            return
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        rect = self._sidecar_rect_for_frame(
            display_frame=display.frameGeometry(),
            available=available,
            window_size=window.size(),
            minimum_size=window.minimumSizeHint(),
        )
        window.resize(rect.size())
        self._move_window_frame_inside_available(
            window,
            available,
            frame_left=rect.left(),
            frame_top=rect.top(),
        )

    def _place_window_beside_active_display(self, window) -> None:
        context = self._active_context(show_message=False)
        if context is None:
            self._place_window_on_available_screen(window)
            return
        _item, display = context
        self._place_window_beside_display(window, display)

    def _placement_anchor(self):
        """Window new tools open beside: the active image, else this one."""
        context = self._active_context(show_message=False)
        if context is not None:
            return context[1]
        return self

    def _browse_anchor(self):
        """Experiment browsers open beside the Import window when it is open."""
        import_window = self.workspace.import_window
        return import_window if import_window.isVisible() else self

    def _show_graph_linked_window(
        self,
        window,
        display,
        *,
        activate: bool = False,
        raise_window: bool = True,
        place: bool = True,
    ) -> None:
        window._source_display_item_id = str(display.item_id)
        window._source_display_id = str(
            getattr(display, "display_id", display.item_id)
        )
        was_visible = window.isVisible()
        if place:
            self._place_window_beside_display(window, display)
        if not was_visible:
            window.show()
        if raise_window:
            window.raise_()
        if activate and raise_window:
            window.activateWindow()

    def _show_processing_panel_sidecar(
        self,
        panel_id: str,
        *,
        focus_widget=None,
    ) -> IndividualProcessingWindow | None:
        window = self._show_individual_processing_window(panel_id)
        if window is None:
            self._show_processing_window(panel_id)
            return None
        self._place_window_beside_active_display(window)
        if focus_widget is not None:
            defer_call(focus_widget, lambda widget=focus_widget: widget.setFocus(
                    Qt.FocusReason.ShortcutFocusReason
                ), 0)
        return window

    def _reattach_processing_tab(self, panel_id: str) -> None:
        if str(panel_id) == "drift":
            self._stop_manual_drift_session()
        window = self.individual_processing_windows.get(str(panel_id))
        if window is not None and window.centralWidget() is not None:
            window.take_panel_widget()
        self.processing.attach_tab(panel_id)

    def _processing_panel_closed(self) -> None:
        drift_panel = self.individual_processing_windows.get("drift")
        if drift_panel is None or not drift_panel.isVisible():
            self._stop_manual_drift_session()

    def _reattach_all_processing_tabs(self) -> None:
        for panel_id, window in self.individual_processing_windows.items():
            if window.centralWidget() is not None:
                window.take_panel_widget()
            window.hide()
            self.processing.attach_tab(panel_id)

    def _show_task_center(self) -> None:
        show_remembered(self.task_center, "background_tasks", self)

    def show_xps_reference(self) -> None:
        if self.xps_reference_window is None:
            self.xps_reference_window = XPSPeriodicTableWindow(self)
        show_remembered(
            self.xps_reference_window,
            "xps_reference",
            self,
            activate=True,
        )

    def _active_display(self) -> StackDisplayWindow | None:
        context = self._active_context(show_message=False)
        if context is None:
            return None
        _item, display = context
        return display if isinstance(display, StackDisplayWindow) else None

    def _active_histogram_target(self):
        active_window = self._front_window()
        focus = self._focused_widget()
        focus_window = focus.window() if focus is not None else None
        for candidate in (active_window, focus_window):
            if (
                candidate is not None
                and candidate is not self
                and hasattr(candidate, "btn_hist")
            ):
                return candidate
        if (
            self.line_slice_window is not None
            and self.line_slice_window.isVisible()
            and (
                active_window is self.line_slice_window
                or focus_window is self.line_slice_window
                or self.line_slice_window.isActiveWindow()
            )
        ):
            return self.line_slice_window
        return self._active_display()

    def _active_plane_profile_window(self) -> LineSliceWindow | None:
        active_window = self._front_window()
        focus = self._focused_widget()
        focus_window = focus.window() if focus is not None else None
        window = self.line_slice_window
        if (
            window is not None
            and window.isVisible()
            and window._slice_image.size > 0
            and (
                active_window is window
                or focus_window is window
                or focus is window
                or (focus is not None and window.isAncestorOf(focus))
                or window.isActiveWindow()
                or self._last_measurement_surface == "plane"
            )
        ):
            return window
        return None

    def _active_line_profile_source(
        self,
        *,
        show_message: bool = True,
    ):
        plane_window = self._active_plane_profile_window()
        if plane_window is not None:
            return None, plane_window
        return self._active_context(show_message=show_message)

    def toggle_active_histogram(self) -> None:
        target = self._active_histogram_target()
        if target is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return
        target.btn_hist.setChecked(not target.btn_hist.isChecked())

    def toggle_active_square_image(self) -> None:
        display = self._active_display()
        if display is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return
        display.chk_lock_aspect.setChecked(
            not display.chk_lock_aspect.isChecked()
        )

    def show_auto_drift_panel(self) -> None:
        context = self._active_context()
        if context is None:
            return
        self._save_alignment_settings()
        self._show_processing_panel_sidecar(
            "drift",
            focus_widget=self.processing.btn_auto_align,
        )
        self.notify(
            "Choose drift options, then press Auto drift correction."
        )

    def show_manual_drift_panel(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        self._save_alignment_settings()
        self._show_processing_panel_sidecar(
            "drift",
            focus_widget=self.processing.btn_set_manual_anchor,
        )
        self.set_manual_drift_enabled(True)
        display.raise_()
        display.activateWindow()
        self._set_active_window(item.item_id, display)
        self.notify(
            "Manual drift ready: place the crosshair on a feature, "
            "then set the anchor."
        )

    def toggle_manual_drift_shortcut(self) -> None:
        self.show_manual_drift_panel()

    def launch_line_profile_shortcut(self) -> None:
        context = self._active_line_profile_source()
        if context is None:
            return
        _item, display = context
        profile_window = self._ensure_line_profile_window()
        display.viewer.set_line_endpoint_labels_visible(True)
        if display.viewer.has_line_profile_roi():
            self.plot_line_profile(
                show_errors=False,
                source_display=display,
            )
            return
        self._show_graph_linked_window(profile_window, display)
        display.set_line_width(self.line_profile_width)
        if self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        self.notify("Draw a line ROI in the active image window.")

    def _default_xps_start_voltage(
        self,
        item: ExperimentItem,
        frame_index: int,
    ) -> float | None:
        if item.stack is None:
            return None
        value = start_voltage_from_metadata(dict(item.stack.data_array.attrs))
        if value is not None:
            return value
        z_coord = item.stack.data_array.coords.get("z")
        if z_coord is None:
            return None
        label = str(z_coord.attrs.get("long_name", "")).casefold()
        if label in {"start voltage", "stv", "stv(v)"}:
            return item.stack.z_value(frame_index)
        return None

    def _xps_parameter_value_for_item(
        self,
        item: ExperimentItem,
        frame_index: int,
        settings: dict,
        key: str,
        metadata_names: tuple[str, ...],
    ) -> float | None:
        attrs = dict(item.stack.data_array.attrs)
        if key == "start_voltage":
            value = self._default_xps_start_voltage(item, frame_index)
        elif key == "photon_energy":
            value = photon_energy_from_metadata(attrs)
        else:
            value = metadata_number(attrs, metadata_names)
        if value is not None:
            return float(value)
        try:
            return float(settings[key])
        except (KeyError, TypeError, ValueError):
            return None

    def launch_xps_profile(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        window = self._ensure_xps_profile_window(item.item_id)
        window.set_layer_count(item.stack.n_images)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        if window.xps_scale() is None:
            window.set_defaults(
                start_voltage=self._default_xps_start_voltage(
                    item,
                    display.current_index,
                ),
                photon_energy=photon_energy_from_metadata(
                    dict(item.stack.data_array.attrs)
                ),
            )
        self._show_graph_linked_window(window, display)
        display.set_line_width(self._window_profile_width(window))
        display.viewer.set_line_endpoint_labels_visible(False)
        scale = window.xps_scale()
        if scale is None:
            if not display.viewer.xps_scale_markers_visible():
                display.viewer.show_xps_scale_markers()
            window.set_scale_markers_visible(True)
        else:
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=self._window_profile_width(window),
            )
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        elif self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        self.notify("Place Low KE and High KE, then press Set XPS scale.")

    def copy_active_image_shortcut(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        self.make_experiment_copy(item.item_id)
        copied = self.workspace.selected_item_id()
        if copied is not None:
            self.display_experiment_item(copied)

    def set_shortcut_current_data_folder(self) -> None:
        """Make the selected folder, or the selected item's folder, current."""
        folder_id = self.workspace.selected_parent_folder_id()
        if folder_id is None:
            self.statusBar().showMessage(
                "Select a folder or dataset in the Data Browser to set the "
                "current data folder.",
                4000,
            )
            return
        self.set_current_data_folder(folder_id)

    def _alignment_method_buttons(self) -> dict[str, object]:
        return {
            ALIGNMENT_METHOD_ECC: self.processing.radio_registration,
            ALIGNMENT_METHOD_FEATURE: (
                self.processing.radio_feature_registration
            ),
            ALIGNMENT_METHOD_CORRELATION: self.processing.radio_correlation,
            ALIGNMENT_METHOD_PHASE: self.processing.radio_phase,
        }

    def _set_alignment_method(self, method: str) -> None:
        button = self._alignment_method_buttons().get(str(method))
        if button is None:
            button = self.processing.radio_correlation
        for candidate in self._alignment_method_buttons().values():
            candidate.blockSignals(True)
        try:
            button.setChecked(True)
        finally:
            for candidate in self._alignment_method_buttons().values():
                candidate.blockSignals(False)
        self.processing._update_registration_controls()

    def _alignment_settings_payload(self) -> dict:
        return {
            "method": self._current_alignment_method(),
            "reference_mode": self._current_alignment_reference_mode(),
            "upsample_factor": int(self.processing.spin_upsample.value()),
            "workers": int(self.processing.spin_workers.value()),
            "auto_roi_count": int(
                self.processing.spin_auto_roi_count.value()
            ),
            "allow_rotation": self.processing.chk_allow_rotation.isChecked(),
            "allow_scale": self.processing.chk_allow_scale.isChecked(),
            "allow_skew": self.processing.chk_allow_skew.isChecked(),
            "save_metadata": (
                self.processing.chk_save_drift_metadata.isChecked()
            ),
            "manual_subpixel": (
                self.processing.chk_manual_subpixel.isChecked()
            ),
            "global_drift_scope": self.processing.global_drift_scope(),
        }

    def _restore_alignment_settings(
        self,
        *,
        from_experiment: bool = False,
    ) -> None:
        settings = None
        if from_experiment:
            raw_experiment = self.experiment.metadata.get(
                ALIGNMENT_EXPERIMENT_METADATA_KEY
            )
            if isinstance(raw_experiment, dict):
                settings = raw_experiment
        if settings is None:
            raw = self.settings.value(ALIGNMENT_SETTINGS_KEY, "")
            if not isinstance(raw, str) or not raw:
                return
            try:
                settings = json.loads(raw)
            except (TypeError, ValueError):
                return
        if not isinstance(settings, dict):
            return

        self._set_alignment_method(str(settings.get("method", "")))
        reference_mode = str(settings.get("reference_mode", ""))
        self.processing.chk_cumulative_alignment.setChecked(
            reference_mode == ALIGNMENT_REFERENCE_CUMULATIVE
        )
        for key, widget in (
            ("upsample_factor", self.processing.spin_upsample),
            ("workers", self.processing.spin_workers),
            ("auto_roi_count", self.processing.spin_auto_roi_count),
        ):
            try:
                value = int(settings[key])
            except (KeyError, TypeError, ValueError):
                continue
            widget.setValue(
                max(widget.minimum(), min(value, widget.maximum()))
            )
        for key, widget in (
            ("allow_rotation", self.processing.chk_allow_rotation),
            ("allow_scale", self.processing.chk_allow_scale),
            ("allow_skew", self.processing.chk_allow_skew),
            ("save_metadata", self.processing.chk_save_drift_metadata),
            ("manual_subpixel", self.processing.chk_manual_subpixel),
        ):
            if key in settings:
                widget.setChecked(bool(settings[key]))
        scope = str(settings.get("global_drift_scope", ""))
        index = self.processing.cmb_global_drift_scope.findData(scope)
        if index >= 0:
            self.processing.cmb_global_drift_scope.setCurrentIndex(index)
        self.processing._update_registration_controls()

    def _connect_alignment_settings_persistence(self) -> None:
        for button in self._alignment_method_buttons().values():
            button.toggled.connect(self._save_alignment_settings)
        for spin in (
            self.processing.spin_upsample,
            self.processing.spin_workers,
            self.processing.spin_auto_roi_count,
        ):
            spin.valueChanged.connect(self._save_alignment_settings)
        for checkbox in (
            self.processing.chk_cumulative_alignment,
            self.processing.chk_allow_rotation,
            self.processing.chk_allow_scale,
            self.processing.chk_allow_skew,
            self.processing.chk_save_drift_metadata,
            self.processing.chk_manual_subpixel,
        ):
            checkbox.toggled.connect(self._save_alignment_settings)
        self.processing.cmb_global_drift_scope.currentIndexChanged.connect(
            self._save_alignment_settings
        )

    def _save_alignment_settings(self, *_args) -> None:
        payload = self._alignment_settings_payload()
        self.settings.setValue(
            ALIGNMENT_SETTINGS_KEY,
            json.dumps(payload, sort_keys=True),
        )
        self.settings.sync()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = payload

    def notify(self, message: str, timeout_ms: int = 3500) -> None:
        self.statusBar().showMessage(str(message), timeout_ms)
        self.toast.show_message(str(message), timeout_ms)

    def _build_command_registry(self) -> None:
        has_active = lambda: self._active_context(show_message=False) is not None
        has_histogram_target = (
            lambda: self._active_histogram_target() is not None
        )
        has_selection = lambda: self.workspace.selected_item_id() is not None

        def has_active_4d() -> bool:
            context = self._active_context(show_message=False)
            return context is not None and context[0].is_4d

        def image_count() -> int:
            return sum(1 for item in self.experiment.items() if item.is_image)

        # Interactive XMCD needs exactly two datasets selected in the browser.
        two_selected = lambda: len(self.workspace.selected_item_ids()) == 2
        # Data Browser shortcuts act only while the browser has focus, so
        # keys such as Return, Space and Delete keep their usual meaning
        # everywhere else.
        browser_focus = lambda: self.workspace.data_tree_has_focus()
        browser_active = lambda: self.workspace.data_browser_is_active()
        commands = [
            UserCommand(
                "display",
                "Display selected dataset",
                lambda: self.workspace._emit_display_selected(),
                "Data",
                has_selection,
            ),
            UserCommand(
                "metadata",
                "Show selected metadata",
                lambda: self.workspace._emit_metadata_selected(),
                "Data",
                has_selection,
            ),
            UserCommand(
                "scaling",
                "Set dataset scaling",
                lambda: self.workspace._emit_scaling_selected(),
                "Data",
                has_selection,
            ),
            UserCommand(
                "average",
                "Average active stack",
                self.average_active_stack,
                "Image processing",
                has_active,
                "A",
            ),
            UserCommand(
                "rotate",
                "Rotate axes",
                self.rotate_active_axes,
                "Image processing",
                has_active,
            ),
            *(
                UserCommand(
                    command_id,
                    label,
                    callback,
                    "4D data processing",
                    has_active_4d,
                )
                for command_id, label, callback in (
                    ("chunks_extract", "Extract chunk", self.extract_active_chunks),
                    ("chunks_split", "Split chunks to folder", self.split_active_chunks_to_folder),
                    ("chunks_remove", "Remove chunks", self.remove_active_chunks),
                    ("chunks_swap", "Swap layers and chunks (z ↔ t)", self.swap_active_layers_and_chunks),
                    ("chunks_average", "Average chunks", lambda: self.reduce_active_chunks("mean")),
                    ("chunks_sum", "Sum chunks", lambda: self.reduce_active_chunks("sum")),
                )
            ),
            *(
                UserCommand(command_id, label, callback, "Plot", has_active_4d)
                for command_id, label, callback in (
                    ("chunks_t_profile", "t profile (4D)", self.plot_t_profile),
                    ("chunks_tz_map", "t–z map (4D)", self.make_active_tz_map),
                )
            ),
            UserCommand(
                "chunks_combine",
                "Combine selected stacks into 4D",
                lambda: self.combine_stacks_to_4d(self.workspace.selected_item_ids()),
                "4D data processing",
                lambda: len(self.workspace.selected_item_ids()) >= 2,
            ),
            UserCommand(
                "bin",
                "Image binning",
                self.bin_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "resample",
                "Image resampling",
                self.resample_active_image,
                "Image processing",
                has_active,
                "Shift+R",
            ),
            UserCommand(
                "background",
                "Remove background",
                self.remove_active_background,
                "Image processing",
                has_active,
                "B",
            ),
            UserCommand(
                "filter",
                "Apply image filter",
                self.filter_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "threshold",
                "Apply image threshold",
                self.threshold_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "edges",
                "Detect image edges",
                self.detect_active_edges,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "z_profile",
                "Plot z-profile",
                self.plot_z_profile,
                "Plot",
                has_active,
                "Z",
            ),
            UserCommand(
                "line_profile",
                "Plot line profile",
                self.launch_line_profile_shortcut,
                "Plot",
                has_active,
                "L",
            ),
            UserCommand(
                "xps_profile",
                "Plot XPS profile",
                self.launch_xps_profile,
                "Plot",
                has_active,
            ),
            UserCommand(
                "xps_from_saved_settings",
                "XPS profiles from saved settings",
                self.xps_profiles_from_saved_settings,
                "Profilers",
                has_selection,
            ),
            UserCommand(
                "line_slice",
                "Plot plane profile",
                self.plot_line_slice,
                "Plot",
                has_active,
                "P",
            ),
            UserCommand(
                "xmcd",
                "Calculate XMC(L)D",
                self.calculate_selected_xmcd,
                "Magnetism/FE",
                None,
                "X",
            ),
            UserCommand(
                "interactive_xmcd",
                "Interactive XMCD",
                self.open_interactive_xmcd,
                "Magnetism/FE",
                two_selected,
                "Shift+X",
            ),
            UserCommand(
                "xmld",
                "Fit XMLD map",
                self.fit_selected_xmld_map,
                "Magnetism/FE",
            ),
            UserCommand(
                "domain_segmentation",
                "Domain segmentation",
                self.segment_active_domains,
                "Magnetism/FE",
                has_active,
            ),
            UserCommand(
                "domain_polar",
                "Make domain polar plot",
                self.make_domain_polar_plot,
                "Plot",
                lambda: image_count() >= 2,  # an angle map and a radius map
            ),
            UserCommand(
                "angle_histogram",
                "Angle histogram",
                self.show_angle_histogram,
                "Plot",
                lambda: image_count() >= 1,
            ),
            UserCommand(
                "rgb_composite",
                "RGB composite of three maps",
                self.show_rgb_composite,
                "Plot",
                lambda: image_count() >= 1,
            ),
            UserCommand(
                "saved_profiles_overview",
                "Saved profiles of the active image",
                self.show_active_saved_profiles,
                "Plot",
                self._active_has_saved_profiles,
            ),
            UserCommand(
                "stxm_spectrum",
                "OD spectrum of the ROI (STXM)",
                self.stxm_spectrum,
                "Plot",
                has_active,
            ),
            UserCommand(
                "sum_rules",
                "XMCD sum rules (orbital and spin moments)",
                self.open_sum_rules,
                "Plot",
                lambda: len(self._sum_rule_sources()) >= 2,
            ),
            UserCommand(
                "stxm_od",
                "Optical density (STXM)",
                self.stxm_optical_density,
                "STXM",
                has_active,
            ),
            UserCommand(
                "stxm_map",
                "Element map (STXM)",
                self.stxm_element_map,
                "STXM",
                has_active,
            ),
            UserCommand(
                "peak_fit",
                "Peak fitting (XPS/XAS) of the active 1D profile",
                self.open_peak_fit,
                "Profilers",
                lambda: self._one_d_operations_target is not None,
            ),
            UserCommand(
                "xps_reference",
                "XPS periodic table",
                self.show_xps_reference,
                "References",
            ),
            UserCommand(
                "save_view",
                "Save active view",
                self.save_active_roi_view,
                "View",
                has_active,
                "S",
            ),
            UserCommand(
                "apply_view",
                "Apply saved view to active window",
                self.apply_saved_roi_view,
                "View",
                has_active,
                "Shift+S",
            ),
            UserCommand(
                "range_panel",
                "Show contrast/range panel",
                self.toggle_active_histogram,
                "View",
                has_histogram_target,
                "R",
            ),
            UserCommand(
                "square_image",
                "Toggle square image",
                self.toggle_active_square_image,
                "View",
                has_active,
                "N",
            ),
            UserCommand(
                "save_display_defaults",
                "Grab window settings as default",
                self.save_active_image_display_defaults,
                "View",
                has_active,
            ),
            UserCommand(
                "auto_drift",
                "Automatic drift correction panel",
                self.show_auto_drift_panel,
                "Drift correction",
                has_active,
                "D",
            ),
            UserCommand(
                "manual_drift",
                "Manual drift correction panel",
                self.show_manual_drift_panel,
                "Drift correction",
                has_active,
                "Shift+D",
            ),
            UserCommand(
                "restore_drift_backup",
                "Restore image from backup",
                self.restore_original_stack,
                "Drift correction",
                has_active,
                "Shift+B",
            ),
            UserCommand(
                "measure_distance",
                "Measure distance",
                lambda: self.start_active_measurement("distance"),
                "Measurements",
                has_active,
                "I",
            ),
            UserCommand(
                "drawing_tools",
                "Drawing tools (text, arrows, shapes)",
                self.toggle_drawing_tools,
                "View",
                None,
                "Ctrl+T",
            ),
            UserCommand(
                "info_cursor",
                "Show info: cursor A on the image or graph",
                self.toggle_info_cursor,
                "View",
                lambda: not browser_focus()
                and self._info_cursor_window() is not None,
                "Ctrl+I",
            ),
            UserCommand(
                "extract_layers",
                "Extract stack layers",
                self.extract_active_images,
                "Image processing",
                has_active,
                "Shift+E",
            ),
            UserCommand(
                "fft",
                "FFT of image or stack",
                self.fft_active_stack,
                "Image processing",
                has_active,
                "Shift+F",
            ),
            UserCommand(
                "fft_filter",
                "FFT filtering (interactive)",
                self.open_fft_filter,
                "Image processing",
                has_selection,
            ),
            UserCommand(
                "rotate_image",
                "Rotate image (interactive)",
                self.open_image_rotation,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "centre_histogram",
                "Centre histogram (Gaussian fit)",
                self.centre_active_histogram,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "normalise_by_stack",
                "Normalise by stack",
                self.normalize_active_stack_by_stack,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "load_matching_files",
                "Load files matching a pattern",
                self.show_pattern_loader,
                "Data",
            ),
            UserCommand(
                "linked_view",
                "Link or unlink graph sliders",
                self.toggle_linked_view,
                "View",
                has_active,
                "Shift+L",
            ),
            UserCommand(
                "copy_active_image",
                "Make copy of active image",
                self.copy_active_image_shortcut,
                "Data",
                has_active,
                "Shift+O",
            ),
            UserCommand(
                "unpack_to_sources",
                "Unpack stack layers to source waves",
                self.unpack_active_stack_to_sources,
                "Image processing",
                has_active,
                "Ctrl+Shift+U",
            ),
            UserCommand(
                "current_data_folder",
                "Set current data folder",
                self.set_shortcut_current_data_folder,
                "Data Browser",
                None,
                "Ctrl+F",
            ),
            UserCommand(
                "shortcut_cheatsheet",
                "Show keyboard shortcuts",
                self.toggle_shortcut_cheatsheet,
                "Workspace",
                None,
                "Ctrl+Shift+H",
            ),
            UserCommand(
                "browser_display",
                "Display selected datasets",
                self.workspace.display_selected_items,
                "Data Browser",
                browser_focus,
                "Return",
            ),
            UserCommand(
                "browser_rename",
                "Rename selected item",
                self.workspace.rename_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+R",
            ),
            UserCommand(
                "browser_remove",
                "Remove selected items",
                self.workspace.remove_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+Backspace",
            ),
            UserCommand(
                "browser_new_folder",
                "New data folder",
                self.workspace.create_folder,
                "Data Browser",
                browser_active,
                "Ctrl+Shift+N",
            ),
            UserCommand(
                "browser_info",
                "Show metadata",
                self.workspace.show_selected_metadata,
                "Data Browser",
                browser_focus,
                "Ctrl+I",
            ),
            UserCommand(
                "browser_details",
                "Show or hide details",
                self.workspace.toggle_details,
                "Data Browser",
                browser_focus,
                "Space",
            ),
            UserCommand(
                "browser_filter",
                "Filter Data Browser by name",
                self.workspace.show_tree_filter,
                "Data Browser",
                browser_active,
                "Ctrl+Shift+F",
            ),
            UserCommand(
                "browser_duplicate",
                "Duplicate selected dataset",
                self.workspace.duplicate_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+D",
            ),
            UserCommand(
                "browser_make_stack",
                "Make stack from selected images",
                self.workspace.make_stack_from_selection,
                "Data Browser",
                browser_focus,
                "Ctrl+Shift+M",
            ),
            UserCommand(
                "workplace_spaces",
                "Show Spaces",
                self.show_workplace_spaces,
                "Workspace",
            ),
            UserCommand(
                "tasks",
                "Show background tasks",
                self._show_task_center,
                "Workspace",
            ),
            UserCommand(
                "processing",
                "Show Operations",
                self._show_processing_window,
                "Workspace",
            ),
            UserCommand(
                "spectral_pca",
                "Spectral PCA / clusters",
                self.open_spectral_pca,
                "Workspace",
            ),
            UserCommand(
                "pca_background",
                "Robust PCA background",
                self.open_pca_background,
                "Workspace",
            ),
            UserCommand(
                "particle_analysis",
                "Particle analysis",
                self.open_particle_analysis,
                "Workspace",
            ),
            UserCommand(
                "shortcuts",
                "Keyboard shortcuts",
                self.show_shortcut_editor,
                "Workspace",
            ),
        ]
        # Commands that change the active dataset's data are unavailable for
        # the dataset that drift correction is still working on.
        editable = lambda: (
            has_active() and not self._active_item_is_aligning()
        )
        commands = [
            replace(command, enabled=editable)
            if command.command_id in DATA_EDIT_COMMANDS
            else command
            for command in commands
        ]
        self._commands = {command.command_id: command for command in commands}

    def toggle_shortcut_cheatsheet(self) -> None:
        """Show or hide the floating keyboard-shortcut cheatsheet."""
        panel = getattr(self, "shortcut_cheatsheet", None)
        if panel is not None and panel.isVisible():
            panel.close()
            return
        if panel is None:
            panel = ShortcutCheatsheet(self)
            panel.edit_requested.connect(self.show_shortcut_editor)
            self.shortcut_cheatsheet = panel
        shortcuts = self._effective_command_shortcuts()
        panel.set_entries(
            command_entries(self._commands.values(), shortcuts)
            + general_entries(),
            toggle_keys=self._cheatsheet_keys_text(shortcuts),
        )
        show_remembered(panel, "shortcut_cheatsheet", self, activate=True)
        panel.filter_edit.setFocus()

    def _cheatsheet_keys_text(self, shortcuts: dict[str, str]) -> str:
        keys = [shortcuts.get("shortcut_cheatsheet", "")]
        if keys[0] == self._command_default_shortcuts().get("shortcut_cheatsheet"):
            keys.extend(COMMAND_SHORTCUT_ALIASES.get("shortcut_cheatsheet", ()))
        shown = [native_shortcut_text(key) for key in keys if key]
        return " or ".join(shown)

    def _active_item_is_aligning(self) -> bool:
        if not self._alignment_running:
            return False
        context = self._active_context(show_message=False)
        return (
            context is not None
            and context[0].item_id == self._alignment_target_id
        )

    def show_command_palette(self) -> None:
        # Where the user was: the palette takes the focus while it is open,
        # but which commands apply, and to what, depends on it.
        front = QApplication.activeWindow()
        focus = QApplication.focusWidget()
        dialog = CommandPaletteDialog(
            list(self._commands.values()),
            self._favorite_commands,
            self._recent_commands,
            self,
        )
        dialog.favorite_toggled.connect(self.set_command_favorite)
        dialog.exec()
        command_id = dialog.chosen_command
        dialog.deleteLater()
        if command_id is None:
            return
        self._command_context = (front, focus)
        try:
            if front is not None and not sip.isdeleted(front):
                front.activateWindow()
                front.raise_()
            if focus is not None and not sip.isdeleted(focus):
                focus.setFocus()
            QApplication.processEvents()
            # Availability was checked when the palette opened.
            self.run_command(command_id, check_enabled=False)
        finally:
            self._command_context = None

    def _front_window(self):
        """The active window; for a command palette command, the one that
        was active before the palette opened."""
        if self._command_context is not None:
            front = self._command_context[0]
            if front is None or not sip.isdeleted(front):
                return front
        return QApplication.activeWindow()

    def _focused_widget(self):
        """Like :meth:`_front_window`, for the keyboard focus."""
        if self._command_context is not None:
            focus = self._command_context[1]
            if focus is None or not sip.isdeleted(focus):
                return focus
        return QApplication.focusWidget()

    def run_command(self, command_id: str, *, check_enabled: bool = True) -> None:
        command = self._commands.get(str(command_id))
        if command is None or (check_enabled and not command.is_enabled()):
            return
        command.callback()
        self._recent_commands = [
            command.command_id,
            *(
                value
                for value in self._recent_commands
                if value != command.command_id
            ),
        ][:10]
        self.settings.setValue("commands/recent", self._recent_commands)
        self._rebuild_command_menus()

    def _command_default_shortcuts(self) -> dict[str, str]:
        return {
            command_id: self._shortcut_text_from_string(
                command.default_shortcut
            )
            for command_id, command in self._commands.items()
            if command.default_shortcut
        }

    def _load_command_shortcuts(self) -> dict[str, str]:
        raw = self.settings.value(COMMAND_SHORTCUTS_SETTINGS_KEY, "")
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        if not isinstance(decoded, dict):
            return {}
        return {
            str(command_id): self._shortcut_text_from_string(str(shortcut))
            for command_id, shortcut in decoded.items()
        }

    def _save_command_shortcuts(self) -> None:
        defaults = self._command_default_shortcuts()
        overrides = {
            command_id: shortcut
            for command_id, shortcut in self._command_shortcuts.items()
            if shortcut != defaults.get(command_id, "")
        }
        self.settings.setValue(
            COMMAND_SHORTCUTS_SETTINGS_KEY,
            json.dumps(overrides, sort_keys=True),
        )
        self.settings.sync()

    def _effective_command_shortcuts(self) -> dict[str, str]:
        defaults = self._command_default_shortcuts()
        chosen = self._command_shortcuts
        # A key the user gave a command stays theirs: a default that is the
        # same key (of a command added by an update, say) gives way.
        taken = {
            shortcut
            for command_id, shortcut in chosen.items()
            if shortcut and shortcut != defaults.get(command_id, "")
        }
        shortcuts = {
            command_id: shortcut
            for command_id, shortcut in defaults.items()
            if command_id in chosen or shortcut not in taken
        }
        shortcuts.update(chosen)
        return {
            command_id: shortcut
            for command_id, shortcut in shortcuts.items()
            if command_id in self._commands and shortcut
        }

    def _install_command_shortcuts(self) -> None:
        shortcuts = self._effective_command_shortcuts()
        self._shortcut_to_command = {}
        self._shortcut_to_commands = {}
        for command_id, shortcut in shortcuts.items():
            if shortcut not in self._shortcut_to_command:
                self._shortcut_to_command[shortcut] = command_id
            self._shortcut_to_commands.setdefault(shortcut, []).append(command_id)
        # Extra keys that run a command when it keeps its default shortcut.
        defaults = self._command_default_shortcuts()
        for command_id, aliases in COMMAND_SHORTCUT_ALIASES.items():
            if shortcuts.get(command_id) != defaults.get(command_id):
                continue
            for alias in aliases:
                alias = self._shortcut_text_from_string(alias)
                self._shortcut_to_command.setdefault(alias, command_id)
                commands = self._shortcut_to_commands.setdefault(alias, [])
                if command_id not in commands:
                    commands.append(command_id)
        self.workspace.set_shortcut_hints(
            {
                command_id: shortcut
                for command_id, shortcut in shortcuts.items()
                if shortcut
            }
        )
        if getattr(self, "line_slice_window", None) is not None:
            self.line_slice_window.set_histogram_shortcut(
                shortcuts.get("range_panel", "")
            )

    def show_shortcut_editor(self) -> None:
        defaults = self._command_default_shortcuts()
        shortcuts = self._effective_command_shortcuts()
        dialog = ShortcutEditorDialog(
            list(self._commands.values()),
            shortcuts,
            defaults,
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._command_shortcuts = {
            command_id: self._shortcut_text_from_string(shortcut)
            for command_id, shortcut in dialog.shortcuts().items()
        }
        self._save_command_shortcuts()
        self._install_command_shortcuts()
        self._rebuild_command_menus()
        self.notify("Keyboard shortcuts saved.")

    def set_command_favorite(self, command_id: str, pinned: bool) -> None:
        if pinned:
            self._favorite_commands.add(str(command_id))
        else:
            self._favorite_commands.discard(str(command_id))
        self.settings.setValue(
            "commands/favorites",
            sorted(self._favorite_commands),
        )
        self._rebuild_command_menus()

    def _create_plot_menu(self) -> None:
        """The Plot menu, between Operations and Utilities: every plot in
        one list, in sections. Entries run their command, so the palette,
        the keys and the menu do the same thing."""
        self.plot_menu = self.menuBar().addMenu("Plot")
        self.plot_actions: dict[str, QAction] = {}
        self._plot_menu_texts: dict[str, str] = {}
        for title, entries in PLOT_MENU:
            self.plot_menu.addSection(title)
            for command_id, text in entries:
                action = self.plot_menu.addAction(text)
                action.setCheckable(command_id in PLOT_MENU_CHECKABLE)
                action.triggered.connect(
                    lambda _checked=False, value=command_id: self.run_command(value)
                )
                self.plot_actions[command_id] = action
                self._plot_menu_texts[command_id] = text
        self.plot_menu.aboutToShow.connect(self._refresh_plot_menu)

    def _refresh_plot_menu(self) -> None:
        """Shortcuts as they are now, entries that do not apply greyed out,
        and Linked view checked while the active image is linked."""
        actions = getattr(self, "plot_actions", None)
        if not actions:
            return
        shortcuts = self._effective_command_shortcuts()
        for command_id, action in actions.items():
            command = self._commands.get(command_id)
            text = self._plot_menu_texts[command_id]
            shortcut = shortcuts.get(command_id, "")
            action.setText(f"{text}\t{shortcut}" if shortcut else text)
            action.setEnabled(command is not None and command.is_enabled())
        actions["linked_view"].setChecked(self._active_view_is_linked())

    def _active_view_is_linked(self) -> bool:
        if self._active_stack_display_window is None:
            return False
        return (
            self._display_key_for_window(self._active_stack_display_window)
            in self._linked_views
        )

    def _active_has_saved_profiles(self) -> bool:
        context = self._active_context(show_message=False)
        return context is not None and bool(
            self._saved_analyses_for_source(context[0].item_id)
        )

    def show_active_saved_profiles(self) -> None:
        """The saved profiles of the active image, drawn over it (as Show
        saved profiles in its window)."""
        context = self._active_context()
        if context is not None:
            self.show_saved_profiles_overview(context[0].item_id)

    def _rebuild_command_menus(self) -> None:
        self._refresh_plot_menu()
        shortcuts = self._effective_command_shortcuts()
        for menu, ids in (
            (self.favorites_menu, sorted(self._favorite_commands)),
            (self.recent_menu, self._recent_commands),
        ):
            menu.clear()
            for command_id in ids:
                command = self._commands.get(command_id)
                if command is None:
                    continue
                shortcut = shortcuts.get(command_id, "")
                label = (
                    f"{command.label}\t{shortcut}"
                    if shortcut
                    else command.label
                )
                action = menu.addAction(label)
                action.setEnabled(command.is_enabled())
                action.triggered.connect(
                    lambda _checked=False, value=command_id: self.run_command(value)
                )
            if not menu.actions():
                empty = menu.addAction("None")
                empty.setEnabled(False)

    @staticmethod
    def _view_range_state(view_range) -> list[list[float]]:
        return WorkspaceLayoutController.view_range_state(view_range)

    def _current_workspace_layout_state(self) -> dict:
        windows = {}
        for item_id, window in self.stack_display_windows.items():
            if not window.isVisible():
                continue
            windows[str(item_id)] = {
                "geometry": self._geometry_text(window),
                "layer": int(window.current_index),
                "view_range": self._view_range_state(
                    window.viewer.plot.vb.viewRange()
                ),
                "hist_visible": bool(window.viewer.hist.isVisible()),
                "lock_contrast": bool(window.chk_lock_levels.isChecked()),
                "aspect_locked": bool(window.chk_lock_aspect.isChecked()),
                "tight_display": bool(window.chk_tight_area.isChecked()),
                "display_state": window.display_state(),
            }
        profile_windows = {
            profile_id: {
                "item_id": str(window.item_id),
                "profile_display_id": str(profile_id),
                "geometry": self._geometry_text(window),
                "view_range": self._view_range_state(
                    window.plot_widget.plotItem.vb.viewRange()
                ),
            }
            for profile_id, window in self._all_saved_profile_entries()
            if window.isVisible()
        }
        overview_windows = {
            source_id: {
                "geometry": self._geometry_text(window),
                "layer": int(window.spin_layer.value()),
                "tab": int(window.tabs.currentIndex()),
            }
            for source_id, window in self.saved_profile_overview_windows.items()
            if window.isVisible()
        }
        state = {
            "schema_version": 1,
            "active_item_id": self.active_window_id,
            "windows": windows,
            "profile_windows": profile_windows,
            "profile_overviews": overview_windows,
            "live_profiles": self._live_profile_layout_state(),
            "processing_visible": self.processing_window.isVisible(),
            "one_d_operations_visible": (
                self.one_d_operations_window.isVisible()
            ),
            "one_d_operations_geometry": self._geometry_text(
                self.one_d_operations_window
            ),
            "four_d_processing_visible": (
                self.four_d_processing_window.isVisible()
            ),
            "four_d_processing_geometry": self._geometry_text(
                self.four_d_processing_window
            ),
            "individual_processing_panels": {
                panel_id: {
                    "visible": window.isVisible(),
                    "geometry": self._geometry_text(window),
                }
                for panel_id, window in self.individual_processing_windows.items()
            },
            "space_window_keys": sorted(self._current_layout_space_keys()),
        }
        return state

    def _store_current_workspace_layout(self) -> None:
        self.experiment.metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = (
            self._current_workspace_layout_state()
        )

    def _restore_stack_display_layouts(self, layout: dict) -> None:
        window_states = layout.get("windows", {})
        if not isinstance(window_states, dict):
            return
        for item_id, state in window_states.items():
            if self.experiment.get(item_id) is None:
                continue
            if item_id not in self.stack_display_windows:
                self.display_experiment_item(item_id)
            window = self.stack_display_windows.get(item_id)
            if window is None or not isinstance(state, dict):
                continue
            self._restore_geometry_text(window, state.get("geometry"))
            window.set_frame(int(state.get("layer", 0)))
            window.btn_hist.setChecked(bool(state.get("hist_visible", False)))
            window.chk_lock_levels.setChecked(
                bool(state.get("lock_contrast", False))
            )
            window.chk_lock_aspect.setChecked(
                bool(state.get("aspect_locked", False))
            )
            window.chk_tight_area.setChecked(
                bool(state.get("tight_display", False))
            )
            self._restore_plot_range(window.viewer.plot, state)
            window.restore_display_state(state.get("display_state", {}))

    def _restore_current_workspace_layout(self) -> None:
        layout = self.experiment.metadata.get(
            CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
        )
        if not isinstance(layout, dict):
            return
        self._restore_stack_display_layouts(layout)
        self._restore_saved_profile_layouts(layout)
        self._restore_live_profile_layouts(layout.get("live_profiles", {}))
        if layout.get("processing_visible", True):
            self._show_processing_window()
        else:
            self.processing_window.hide()
        if layout.get("one_d_operations_visible", False):
            self._restore_geometry_text(
                self.one_d_operations_window,
                layout.get("one_d_operations_geometry"),
            )
        self.one_d_operations_window.hide()
        if layout.get("four_d_processing_visible", False):
            self._show_4d_processing_window()
            self._restore_geometry_text(
                self.four_d_processing_window,
                layout.get("four_d_processing_geometry"),
            )
        else:
            self.four_d_processing_window.hide()
        panel_states = layout.get("individual_processing_panels", {})
        if isinstance(panel_states, dict):
            for panel_id, state in panel_states.items():
                if not isinstance(state, dict) or not state.get("visible"):
                    continue
                self._show_individual_processing_window(panel_id)
                window = self.individual_processing_windows.get(panel_id)
                if window is not None:
                    self._restore_geometry_text(
                        window,
                        state.get("geometry"),
                    )
        active_id = str(layout.get("active_item_id", ""))
        if active_id in self.stack_display_windows:
            self._set_active_window(active_id)

    @staticmethod
    def _geometry_text(window) -> str:
        return bytes(window.saveGeometry().toHex()).decode("ascii")

    def _restore_geometry_text(self, window, value) -> None:
        text = str(value or "")
        if text:
            window.restoreGeometry(QByteArray.fromHex(text.encode()))
        self._place_window_on_available_screen(window)

    def _place_window_on_available_screen(
        self,
        window,
        *,
        force: bool = False,
    ) -> None:
        screens = QApplication.screens()
        frame = window.frameGeometry()
        if not force and any(
            screen.availableGeometry().intersects(frame)
            for screen in screens
        ):
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        if available.isEmpty():
            return
        width = max(1, min(window.width(), available.width()))
        height = max(1, min(window.height(), available.height()))
        window.resize(width, height)
        frame = window.frameGeometry()
        parent_center = self.frameGeometry().center()
        left = min(
            max(parent_center.x() - frame.width() // 2, available.left()),
            max(available.left(), available.right() - frame.width() + 1),
        )
        top = min(
            max(parent_center.y() - frame.height() // 2, available.top()),
            max(available.top(), available.bottom() - frame.height() + 1),
        )
        # Calling move explicitly before show prevents Qt from attempting to
        # centre a large profiler over a narrow side panel off-screen.
        self._move_window_frame_inside_available(
            window,
            available,
            frame_left=left,
            frame_top=top,
        )

    def _live_profile_layout_state(self) -> dict:
        result = {}
        z_window = self.z_profile_window
        if (
            z_window is not None
            and z_window.isVisible()
            and z_window._y.size
        ):
            result["z_profile"] = {
                "geometry": self._geometry_text(z_window),
                "raw_x": z_window._raw_x.tolist(),
                "x": z_window._x.tolist(),
                "y": z_window._y.tolist(),
                "stack_name": z_window._stack_name,
                "roi": z_window._roi,
                "x_label": z_window._x_label,
                "y_label": z_window._y_label,
                "title": z_window._title,
                "export_column_name": z_window._export_column_name,
                "source_name": z_window._source_name,
                "analysis_metadata": z_window._analysis_metadata,
                "annotation_color": z_window._annotation_color,
                "curve_style": z_window.profile_curve_style_state("main"),
                "view_range": z_window.plot_widget.plotItem.vb.viewRange(),
                "current_value": float(z_window.current_index_line.value()),
                "current_frame_index": z_window._current_frame_index,
                "current_raw_value": z_window._current_raw_value,
                "z_display_scale": z_window.z_display_scale_state(),
            }
        line_window = self.line_profile_window
        if (
            line_window is not None
            and line_window.isVisible()
            and line_window._y.size
        ):
            result["line_profile"] = {
                "geometry": self._geometry_text(line_window),
                "x": line_window._x.tolist(),
                "y": line_window._y.tolist(),
                "stack_name": line_window._stack_name,
                "frame_value": float(line_window._frame_value),
                "profile_width": int(line_window._profile_width),
                "line_points": line_window._line_points,
                "x_label": line_window._x_label,
                "source_name": line_window._source_name,
                "analysis_metadata": line_window._analysis_metadata,
                "view_range": line_window.plot_widget.plotItem.vb.viewRange(),
            }
        slice_window = self.line_slice_window
        if (
            slice_window is not None
            and slice_window.isVisible()
            and slice_window._slice_image.size
        ):
            result["line_slice"] = {
                "geometry": self._geometry_text(slice_window),
                "distance": slice_window._distance.tolist(),
                "z_values": slice_window._z_values.tolist(),
                "image": slice_window._slice_image.tolist(),
                "stack_name": slice_window._stack_name,
                "profile_width": int(slice_window._profile_width),
                "line_points": slice_window._line_points,
                "x_label": slice_window._x_label,
                "y_label": slice_window._y_label,
                "source_name": slice_window._source_name,
                "analysis_metadata": slice_window._analysis_metadata,
                "view_range": slice_window.plot.vb.viewRange(),
                "current_value": float(
                    slice_window.current_index_line.value()
                ),
            }
        return result

    @staticmethod
    def _restore_plot_range(plot, state: dict) -> None:
        view_range = state.get("view_range")
        if (
            isinstance(view_range, (list, tuple))
            and len(view_range) == 2
        ):
            plot.setXRange(*view_range[0], padding=0)
            plot.setYRange(*view_range[1], padding=0)

    def _restore_saved_profile_layouts(self, layout: dict) -> None:
        states = layout.get("profile_windows", {})
        if isinstance(states, dict):
            for profile_id, state in states.items():
                if isinstance(state, dict):
                    item_id = str(state.get("item_id", profile_id))
                else:
                    item_id = str(profile_id)
                item = self.experiment.get(item_id)
                if item is None or item.profile is None:
                    continue
                display_id = (
                    str(state.get("profile_display_id", profile_id))
                    if isinstance(state, dict)
                    else str(profile_id)
                )
                window = self.display_saved_profile(
                    item,
                    profile_display_id=display_id,
                )
                if window is None or not isinstance(state, dict):
                    continue
                self._restore_geometry_text(window, state.get("geometry"))
                self._restore_plot_range(window.plot_widget, state)
        overviews = layout.get("profile_overviews", {})
        if isinstance(overviews, dict):
            for source_id, state in overviews.items():
                source = self.experiment.get(source_id)
                if source is None or source.stack is None:
                    continue
                self.show_saved_profiles_overview(source_id)
                window = self.saved_profile_overview_windows.get(source_id)
                if window is None or not isinstance(state, dict):
                    continue
                self._restore_geometry_text(window, state.get("geometry"))
                window.spin_layer.setValue(int(state.get("layer", 0)))
                window.tabs.setCurrentIndex(int(state.get("tab", 0)))

    def _restore_live_profile_layouts(self, states) -> None:
        if not isinstance(states, dict):
            return
        state = states.get("z_profile")
        if isinstance(state, dict):
            window = self._ensure_z_profile_window()
            window.set_profile(
                state.get("y", []),
                state.get("raw_x", state.get("x", [])),
                state.get("roi", (0.0, 0.0, 0.0, 0.0)),
                state.get("stack_name", ""),
                x_label=state.get("x_label", "z"),
                y_label=state.get("y_label", "Value"),
                title=state.get("title", ""),
                export_column_name=state.get(
                    "export_column_name",
                    "value",
                ),
                source_name=state.get("source_name", ""),
                analysis_metadata=state.get("analysis_metadata"),
            )
            window.set_annotation_color(
                state.get("annotation_color", "#000000")
            )
            curve_style = state.get("curve_style")
            if not isinstance(curve_style, dict):
                curve_style = {
                    "color": state.get("annotation_color", "#000000"),
                    "width": int(state.get("line_width", 2)),
                }
            window.set_profile_curve_style_state(
                "main",
                curve_style,
                default_color=state.get("annotation_color", "#000000"),
            )
            z_display_scale = state.get("z_display_scale")
            if isinstance(z_display_scale, dict):
                window.set_z_display_scale(
                    start=float(z_display_scale.get("start", 0.0)),
                    step=float(z_display_scale.get("step", 1.0)),
                    end=float(z_display_scale.get("end", 0.0)),
                    calculated=str(
                        z_display_scale.get("calculated", "end")
                    ),
                    autoscale=False,
                )
            if state.get("current_frame_index") is not None:
                window.set_current_frame(
                    int(state.get("current_frame_index", 0)),
                    raw_value=state.get("current_raw_value"),
                )
            else:
                window.set_current_value(float(state.get("current_value", 0.0)))
            self._restore_geometry_text(window, state.get("geometry"))
            self._restore_plot_range(window.plot_widget, state)
            window.show()
            window.raise_()
        state = states.get("line_profile")
        if isinstance(state, dict):
            window = self._ensure_line_profile_window()
            window.set_profile(
                state.get("x", []),
                state.get("y", []),
                state.get("frame_value", 0.0),
                state.get("stack_name", ""),
                state.get("line_points", ((0.0, 0.0), (0.0, 0.0))),
                state.get("profile_width", 1),
                x_label=state.get("x_label", "distance"),
                source_name=state.get("source_name", ""),
                analysis_metadata=state.get("analysis_metadata"),
            )
            self._restore_geometry_text(window, state.get("geometry"))
            self._restore_plot_range(window.plot_widget, state)
            window.show()
            window.raise_()
        state = states.get("line_slice")
        if isinstance(state, dict):
            window = self._ensure_line_slice_window()
            window.set_slice(
                state.get("distance", []),
                state.get("z_values", []),
                state.get("image", []),
                state.get("stack_name", ""),
                state.get("line_points", ((0.0, 0.0), (0.0, 0.0))),
                state.get("profile_width", 1),
                x_label=state.get("x_label", "distance"),
                y_label=state.get("y_label", "z"),
                source_name=state.get("source_name", ""),
                analysis_metadata=state.get("analysis_metadata"),
            )
            window.set_current_value(float(state.get("current_value", 0.0)))
            self._restore_geometry_text(window, state.get("geometry"))
            self._restore_plot_range(window.plot, state)
            window.show()
            window.raise_()

    def create_new_experiment(self) -> None:
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction or XMLD fitting to finish before creating a new "
                "experiment.",
            )
            return
        if not self._confirm_replace_experiment_with_unsaved_changes(
            "creating a new experiment"
        ):
            return
        self._close_data_windows()
        self.experiment = Experiment()
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self.project_path = None
        self._rebind_script_session()
        self.active_window_id = None
        self._manual_drift_states.clear()
        self._global_drift_reference = None
        self._global_reference_visible = False
        self._saved_roi_view = None
        self._transient_auto_delete_pending.clear()
        self._pending_background_removal = None
        self.processing.set_roi_view_saved(False)
        self.processing.set_active_target(None, None)
        self._sync_manual_drift_controls(None, None)
        self._refresh_browser(
            select_id=self.experiment.current_folder_id
        )
        self._mark_experiment_clean()
        self._update_project_title()
        self.autosave.discard()
        self.statusBar().showMessage("Created a new experiment.")

    def open_experiment_dialog(self) -> None:
        initial = str(
            self.settings.value(
                "experiment/last_directory",
                str(Path.home()),
            )
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open athina experiment",
            initial,
            "athina experiment (*.h5 *.hdf5);;All files (*)",
        )
        if path:
            self.open_experiment_file(path)

    def _remember_recent_experiment(self, path: str | Path) -> None:
        resolved = Path(path).expanduser().resolve()
        if resolved.suffix.lower() not in {".h5", ".hdf5"}:
            return
        normalized = str(resolved)
        self._recent_experiment_paths = [
            normalized,
            *[
                existing
                for existing in self._recent_experiment_paths
                if str(existing) != normalized
            ],
        ][:10]
        self.settings.setValue(
            RECENT_EXPERIMENTS_SETTINGS_KEY,
            self._recent_experiment_paths,
        )

    def _forget_recent_experiment(self, path: str | Path) -> None:
        normalized = str(Path(path).expanduser().resolve())
        self._recent_experiment_paths = [
            existing
            for existing in self._recent_experiment_paths
            if str(existing) != normalized
        ]
        self.settings.setValue(
            RECENT_EXPERIMENTS_SETTINGS_KEY,
            self._recent_experiment_paths,
        )

    def _experiment_replace_action_for_path(self, path: str | Path) -> str:
        candidate = Path(path).expanduser().resolve()
        if (
            self.project_path is not None
            and candidate == self.project_path.expanduser().resolve()
        ):
            return "reloading this experiment"
        return "opening another experiment"

    def _open_recent_experiment(self, path: str) -> None:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            self._forget_recent_experiment(candidate)
            QMessageBox.information(
                self,
                "Recent experiment unavailable",
                f"The experiment file no longer exists:\n{candidate}",
            )
            return
        if self._alignment_running:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before opening a project.",
            )
            return
        if not self._confirm_replace_experiment_with_unsaved_changes(
            self._experiment_replace_action_for_path(candidate)
        ):
            return
        if (
            not self.open_experiment_file(candidate, confirm_unsaved=False)
            and not self._last_open_refused
        ):
            # Only a file that could not be read leaves the list.
            self._forget_recent_experiment(candidate)

    def _rebuild_recent_experiments_menu(self) -> None:
        self.recent_experiments_menu.clear()
        existing_paths = [
            str(Path(path).expanduser().resolve())
            for path in self._recent_experiment_paths
            if Path(path).expanduser().is_file()
        ][:10]
        if existing_paths != self._recent_experiment_paths:
            self._recent_experiment_paths = existing_paths
            self.settings.setValue(
                RECENT_EXPERIMENTS_SETTINGS_KEY,
                existing_paths,
            )
        if not existing_paths:
            empty_action = self.recent_experiments_menu.addAction(
                "No recent experiments"
            )
            empty_action.setEnabled(False)
            return
        for index, path_text in enumerate(existing_paths, start=1):
            path = Path(path_text)
            label = f"{index}. {path.name} — {path.parent}"
            action = self.recent_experiments_menu.addAction(
                label.replace("&", "&&")
            )
            action.setToolTip(path_text)
            action.triggered.connect(
                lambda _checked=False, value=path_text: (
                    self._open_recent_experiment(value)
                )
            )
        self.recent_experiments_menu.addSeparator()
        clear_action = self.recent_experiments_menu.addAction(
            "Clear Recent Experiments"
        )
        clear_action.triggered.connect(self._clear_recent_experiments)

    def _clear_recent_experiments(self) -> None:
        self._recent_experiment_paths.clear()
        self.settings.remove(RECENT_EXPERIMENTS_SETTINGS_KEY)

    def open_igor_h5xp_dialog(self) -> None:
        initial = str(
            self.settings.value(
                "experiment/import_last_directory",
                self.workspace.root_edit.text() or str(Path.home()),
            )
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Igor Pro H5XP experiment",
            initial,
            "Igor Pro experiments (*.h5xp);;All files (*)",
        )
        if path:
            self.open_igor_h5xp_file(path)

    def open_igor_h5xp_file(self, path: str | Path) -> bool:
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction or XMLD fitting to finish before opening a project.",
            )
            return False
        if not self._confirm_replace_experiment_with_unsaved_changes(
            "opening an Igor Pro experiment"
        ):
            return False
        source_path = Path(path).expanduser().resolve()
        try:
            experiment = load_h5xp_packed_data_experiment(source_path)
        except Exception as exc:
            logger.exception("Open Igor Pro H5XP failed")
            QMessageBox.critical(self, "Open Igor Pro H5XP error", str(exc))
            return False
        self._close_data_windows()
        self.experiment = experiment
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self._manual_drift_states.clear()
        self._global_drift_reference = None
        self._global_reference_visible = False
        self._saved_roi_view = None
        self._transient_auto_delete_pending.clear()
        self._pending_background_removal = None
        self.processing.set_roi_view_saved(False)
        self.project_path = None
        self._rebind_script_session()
        self.active_window_id = None
        self.processing.set_active_target(None, None)
        self._sync_manual_drift_controls(None, None)
        self.settings.setValue(
            "experiment/import_last_directory",
            str(source_path.parent),
        )
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        self._saved_experiment_fingerprint = ""
        self._saved_experiment_light_fingerprint = ""
        self._mark_experiment_dirty("imported_h5xp")
        self._update_project_title()
        self.statusBar().showMessage(
            f"Imported /Packed Data from {source_path.name}; save as .h5."
        )
        return True

    def browse_experiment_dialog(self) -> None:
        initial = str(
            self.settings.value(
                "experiment/import_last_directory",
                self.workspace.root_edit.text() or str(Path.home()),
            )
        )
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Browse experiments",
            initial,
            "All files (*);;"
            "Browsable experiments (*.h5 *.hdf5 *.hdf *.ptyr *.h5xp *.pxp);;"
            "athina experiments (*.h5 *.hdf5);;"
            "PtyPy reconstructions (*.ptyr);;"
            "Igor Pro experiments (*.h5xp *.pxp)",
        )
        self.browse_experiment_paths(paths)

    def browse_experiment_paths(self, paths) -> None:
        """Open experiment files in read-only experiment browsers; an
        online-only file is downloaded first, in the background."""
        for value in paths:
            path = Path(value).expanduser().resolve()
            # A browser window does not belong to the open experiment.
            self._when_local(
                [path],
                lambda path=path: self._browse_experiment_path(path),
                same_experiment=False,
            )

    def _browse_experiment_path(self, path: Path) -> None:
        try:
            imported = load_browsable_experiment(path)
        except Exception as exc:
            logger.exception("Browse experiment failed")
            QMessageBox.critical(
                self,
                "Browse experiment error",
                f"{path.name}: {exc}",
            )
            return
        window = ExperimentBrowserWindow(imported, path, self)
        window.closed.connect(
            lambda closed: self.experiment_browser_windows.remove(closed)
            if closed in self.experiment_browser_windows
            else None
        )
        self.experiment_browser_windows.append(window)
        place_beside(window, self._browse_anchor())
        window.show()
        window.raise_()
        self.settings.setValue(
            "experiment/import_last_directory",
            str(path.parent),
        )
        skipped = skipped_waves_summary(imported)
        self.statusBar().showMessage(
            f"Browsing experiment {path.name}"
            + (f" ({skipped})" if skipped else "")
        )

    def import_experiment_nodes(
        self,
        payload: object,
        target_folder_id: str,
    ) -> None:
        if not isinstance(payload, dict):
            return
        source_path = Path(
            str(payload.get("source_path", ""))
        ).expanduser()
        nodes = payload.get("nodes")
        if not source_path.is_file() or not isinstance(nodes, list):
            QMessageBox.warning(
                self,
                "Import experiment error",
                "The dragged experiment data is no longer available.",
            )
            return
        try:
            imported = load_browsable_experiment(source_path)
            added_ids = self._merge_imported_experiment_nodes(
                imported,
                source_path=source_path,
                target_folder_id=target_folder_id,
                nodes=nodes,
            )
        except Exception as exc:
            logger.exception("Import experiment failed")
            QMessageBox.critical(
                self,
                "Import experiment error",
                str(exc),
            )
            return
        self._refresh_browser(
            select_id=added_ids[-1] if added_ids else target_folder_id
        )
        self.statusBar().showMessage(
            f"Imported {len(added_ids)} dataset(s) from {source_path.name}."
        )

    def _merge_imported_experiment_nodes(
        self,
        imported: Experiment,
        *,
        source_path: Path,
        target_folder_id: str,
        nodes: list,
    ) -> list[str]:
        resolved_nodes = [
            self._resolve_import_node(imported, node)
            for node in nodes
            if isinstance(node, dict)
        ]
        selected_folders = {
            node_id
            for node_type, node_id in resolved_nodes
            if node_type == "folder"
            and imported.get_folder(node_id) is not None
        }
        selected_items = {
            node_id
            for node_type, node_id in resolved_nodes
            if node_type == "dataset"
            and imported.get(node_id) is not None
        }
        if not selected_folders and not selected_items:
            return []

        def has_selected_ancestor(folder_id: str) -> bool:
            folder = imported.get_folder(folder_id)
            while folder is not None and folder.parent_id is not None:
                if folder.parent_id in selected_folders:
                    return True
                folder = imported.get_folder(folder.parent_id)
            return False

        top_folders = {
            folder_id
            for folder_id in selected_folders
            if not has_selected_ancestor(folder_id)
        }
        included_folders: set[str] = set()
        for folder_id in top_folders:
            included_folders.add(folder_id)
            included_folders.update(
                imported._descendant_folder_ids(folder_id)
            )
        selected_items = {
            item_id
            for item_id in selected_items
            if imported.get(item_id).parent_id not in included_folders
        }

        folder_map: dict[str, str] = {}
        if imported.root_folder_id in top_folders:
            folder_map[imported.root_folder_id] = str(target_folder_id)
        pending = [
            folder
            for folder in imported.folders()
            if folder.folder_id in included_folders
            and folder.folder_id != imported.root_folder_id
        ]
        while pending:
            progressed = False
            for folder in list(pending):
                parent_id = (
                    str(target_folder_id)
                    if folder.folder_id in top_folders
                    else folder_map.get(str(folder.parent_id))
                )
                if parent_id is None:
                    continue
                created = self.experiment.create_folder(
                    self._unique_import_folder_name(
                        folder.name,
                        parent_id=parent_id,
                    ),
                    parent_id=parent_id,
                )
                self.experiment.set_folder_note(created.folder_id, folder.note)
                folder_map[folder.folder_id] = created.folder_id
                pending.remove(folder)
                progressed = True
            if not progressed:
                raise ValueError(
                    "Imported experiment has an invalid folder tree."
                )

        added_ids: list[str] = []
        item_map: dict[str, str] = {}
        source_items = [
            item
            for item in imported.items()
            if item.item_id in selected_items
            or item.parent_id in included_folders
            or imported.root_folder_id in top_folders
            and item.parent_id == imported.root_folder_id
        ]
        for source_item in source_items:
            parent_id = folder_map.get(
                source_item.parent_id,
                str(target_folder_id),
            )
            if source_item.profile is not None:
                profile = source_item.profile.copy(deep=True)
                item = self.experiment.add_profile(
                    profile,
                    name=source_item.name,
                    kind=source_item.kind,
                    parent_id=parent_id,
                )
            else:
                assert source_item.stack is not None
                assert source_item.original_stack is not None
                stack = source_item.stack.copy(deep=True)
                item = self.experiment.add_stack(
                    stack,
                    name=source_item.name,
                    kind=source_item.kind,
                    parent_id=parent_id,
                )
                original = source_item.original_stack.copy(deep=True)
                original.name = item.name
                item.original_stack = original
            added_ids.append(item.item_id)
            item_map[source_item.item_id] = item.item_id

        for item_id in added_ids:
            item = self.experiment.get(item_id)
            if item is None or item.stack is None:
                continue
            for stack in (item.full_stack, item.original_stack):
                if stack is None:
                    continue
                for key in (BACKUP_METADATA_KEY, COPY_METADATA_KEY):
                    metadata = stack.data_array.attrs.get(key)
                    if not isinstance(metadata, dict):
                        continue
                    source_id = str(metadata.get("source_item_id", ""))
                    if source_id in item_map:
                        metadata["source_item_id"] = item_map[source_id]
        if added_ids or folder_map:
            self._mark_experiment_dirty("imported_experiment_nodes")
        return added_ids

    @staticmethod
    def _resolve_import_node(
        experiment: Experiment,
        node: dict,
    ) -> tuple[str, str]:
        node_type = str(node.get("type", ""))
        node_id = str(node.get("id", ""))
        if node_type == "folder" and experiment.get_folder(node_id) is not None:
            return node_type, node_id
        if node_type == "dataset" and experiment.get(node_id) is not None:
            return node_type, node_id
        path = str(node.get("path", ""))
        if node_type == "folder":
            for folder in experiment.folders():
                if experiment.folder_path(folder.folder_id) == path:
                    return node_type, folder.folder_id
        elif node_type == "dataset":
            for item in experiment.items():
                if experiment.item_path(item.item_id) == path:
                    return node_type, item.item_id
        return node_type, ""

    def _unique_import_folder_name(
        self,
        proposed: str,
        *,
        parent_id: str,
    ) -> str:
        base = str(proposed).strip() or "Untitled"
        used = {
            folder.name.casefold()
            for folder in self.experiment.folders(parent_id)
        }
        if base.casefold() not in used:
            return base
        number = 0
        while f"{base}_{number}".casefold() in used:
            number += 1
        return f"{base}_{number}"

    def open_experiment_file(
        self,
        path: str | Path,
        *,
        confirm_unsaved: bool = True,
        remember: bool = True,
    ) -> bool:
        # Every return before the file is read says nothing about the file.
        self._last_open_refused = True
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction or XMLD fitting to finish before opening a project.",
            )
            return False
        if (
            confirm_unsaved
            and not self._confirm_replace_experiment_with_unsaved_changes(
                self._experiment_replace_action_for_path(path)
            )
        ):
            return False
        # An online-only file downloads first (a window with Cancel).
        if not self._download_with_dialog([path], "Open experiment"):
            return False
        self._last_open_refused = False
        try:
            experiment = load_experiment_hdf5(path)
        except Exception as exc:
            logger.exception("Open experiment failed")
            QMessageBox.critical(self, "Open experiment error", str(exc))
            return False
        self._close_data_windows()
        self.experiment = experiment
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self._manual_drift_states.clear()
        saved_reference = self.experiment.metadata.get(
            GLOBAL_DRIFT_REFERENCE_METADATA_KEY
        )
        self._global_drift_reference = (
            dict(saved_reference)
            if isinstance(saved_reference, dict)
            else None
        )
        saved_roi_view = self.experiment.metadata.get(
            SAVED_ROI_VIEW_METADATA_KEY
        )
        self._saved_roi_view = (
            dict(saved_roi_view)
            if isinstance(saved_roi_view, dict)
            else None
        )
        self.processing.set_roi_view_saved(
            self._saved_roi_view is not None
        )
        self._restore_alignment_settings(from_experiment=True)
        self._global_reference_visible = False
        self.project_path = Path(path).expanduser().resolve()
        self._rebind_script_session()
        if remember:
            self.settings.setValue(
                "experiment/last_directory",
                str(self.project_path.parent),
            )
        self.active_window_id = None
        self.processing.set_active_target(None, None)
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        if Preferences.load(self.settings).restore_layout:
            self._restore_current_workspace_layout()
        # Restored windows keep the spaces saved with the experiment (they
        # are not "opened by the user").
        self._mark_space_windows_known()
        if self.spaces_panel.isVisible():
            if self._workplace_spaces_state()["mode"] == "space":
                self._adopt_visible_orphans()
            self._refresh_spaces_panel()
            if self._workplace_spaces_state()["mode"] != "all":
                self._apply_workplace_space_visibility()
        self._mark_experiment_clean()
        self._update_project_title()
        self.autosave.discard()
        self.statusBar().showMessage(
            f"Opened experiment {self.project_path.name}"
        )
        if remember:
            self._remember_recent_experiment(self.project_path)
        return True

    def revert_experiment_changes(self) -> bool:
        if self.project_path is None:
            QMessageBox.information(
                self,
                "No saved experiment",
                "Save the experiment before using Revert Changes.",
            )
            return False
        answer = QMessageBox.question(
            self,
            "Revert changes",
            (
                f"Reload {self.project_path.name} from disk and discard "
                "unsaved changes?"
            ),
            (
                QMessageBox.StandardButton.Ok
                | QMessageBox.StandardButton.Cancel
            ),
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Ok:
            return False
        return self.open_experiment_file(
            self.project_path,
            confirm_unsaved=False,
        )

    def save_experiment(self) -> bool:
        if self.project_path is None:
            return self.save_experiment_as_dialog()
        return self.save_experiment_file(self.project_path)

    def save_experiment_as_dialog(self) -> bool:
        initial = (
            str(self.project_path)
            if self.project_path is not None
            else str(
                Path(
                    str(
                        self.settings.value(
                            "experiment/last_directory",
                            str(Path.home()),
                        )
                    )
                )
                / "experiment.h5"
            )
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save athina experiment",
            initial,
            "athina experiment (*.h5 *.hdf5);;All files (*)",
        )
        if not path:
            return False
        destination = Path(path)
        if destination.suffix.lower() not in {".h5", ".hdf5"}:
            destination = destination.with_suffix(".h5")
        return self.save_experiment_file(destination)

    def save_experiment_file(self, path: str | Path) -> bool:
        if self._saving:
            return False
        self._commit_open_notebooks()
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )
        destination_path = Path(path).expanduser().resolve()
        if (
            destination_path != self.project_path
            and destination_path in self._source_data_paths()
        ):
            QMessageBox.critical(
                self,
                "Source data is read-only",
                (
                    "The experiment cannot be saved over an imported source "
                    "data file. Choose a different .h5 filename."
                ),
            )
            return False
        generation = self._data_generation
        try:
            destination = self._write_experiment_with_progress(destination_path)
        except Exception as exc:
            logger.exception("Save experiment failed")
            QMessageBox.critical(self, "Save experiment error", str(exc))
            return False
        self.project_path = destination.resolve()
        self.script_session.project_path = self.project_path
        self.settings.setValue(
            "experiment/last_directory",
            str(self.project_path.parent),
        )
        self._update_project_title()
        self.statusBar().showMessage(
            f"Saved experiment to {self.project_path.name}"
        )
        self._remember_recent_experiment(self.project_path)
        if self._data_generation == generation:
            self._mark_experiment_clean()
            # Saved for real: the recovery copy is no longer needed.
            self.autosave.discard()
        else:
            self.notify("Saved; changes made while saving are not saved yet.", 8000)
        return True

    def _write_experiment_with_progress(self, path: Path) -> Path:
        """Write the experiment on a worker thread, with a progress window
        when it takes a while.

        User input waits until the file is written, and the writer gets a
        snapshot, so nothing that happens meanwhile changes the file.
        """
        snapshot = self.experiment.snapshot(copy_arrays=False)
        result: dict = {}
        progress = [0, 0]

        def report(done: int, total: int) -> None:
            progress[0], progress[1] = done, total

        def write() -> None:
            try:
                result["path"] = save_experiment_hdf5(snapshot, path, progress=report)
            except BaseException as exc:  # re-raised on the GUI thread
                result["error"] = exc

        thread = threading.Thread(target=write, name="pyathina-save")
        dialog = None
        self._saving = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            thread.start()
            started = time.monotonic()
            while thread.is_alive():
                thread.join(0.02)
                if not thread.is_alive():
                    break
                if dialog is None and time.monotonic() - started >= SAVE_PROGRESS_DELAY_S:
                    dialog = SaveProgressDialog(path.name, self)
                    dialog.show()
                if dialog is not None:
                    dialog.set_progress(*progress)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        finally:
            thread.join()
            self._saving = False
            QApplication.restoreOverrideCursor()
            if dialog is not None:
                dialog.finish()
        if "error" in result:
            raise result["error"]
        return result["path"]

    def _selected_experiment_item(self) -> ExperimentItem | None:
        item_id = self.workspace.selected_item_id()
        return self.experiment.get(item_id or "")

    def _image_export_item(self) -> ExperimentItem | None:
        selected = self._selected_experiment_item()
        if selected is not None and selected.is_image:
            return selected
        active = self.experiment.get(self.active_window_id or "")
        return active if active is not None and active.is_image else None

    def _profile_export_item(self) -> ExperimentItem | None:
        selected = self._selected_experiment_item()
        if selected is not None and selected.profile is not None:
            return selected
        return None

    def _update_export_actions(self) -> None:
        self.action_export_image.setEnabled(
            self._image_export_item() is not None
        )
        self.action_export_profile_txt.setEnabled(
            self._profile_export_item() is not None
        )

    def _export_initial_path(
        self,
        item: ExperimentItem,
        suffix: str,
    ) -> Path:
        default_directory = (
            self.project_path.parent
            if self.project_path is not None
            else Path.home()
        )
        directory = Path(
            str(
                self.settings.value(
                    "export/last_directory",
                    str(default_directory),
                )
            )
        ).expanduser()
        if not directory.is_dir():
            directory = default_directory
        invalid = '\\/:*?"<>|'
        safe_name = "".join(
            "_" if character in invalid else character
            for character in item.name
        ).strip() or "dataset"
        normalized_suffix = (
            suffix if suffix.startswith(".") else f".{suffix}"
        )
        if not safe_name.lower().endswith(normalized_suffix.lower()):
            safe_name += normalized_suffix
        return directory / safe_name

    def _choose_export_path(
        self,
        item: ExperimentItem,
        title: str,
        *,
        suffix: str,
        file_filter: str,
        alternate_suffixes: tuple[str, ...] = (),
    ) -> Path | None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(self._export_initial_path(item, suffix)),
            file_filter,
        )
        if not path:
            return None
        destination = Path(path).expanduser()
        normalized_suffix = (
            suffix if suffix.startswith(".") else f".{suffix}"
        )
        accepted_suffixes = {
            normalized_suffix.lower(),
            *(
                value.lower()
                if value.startswith(".")
                else f".{value.lower()}"
                for value in alternate_suffixes
            ),
        }
        if destination.suffix.lower() not in accepted_suffixes:
            destination = destination.with_suffix(normalized_suffix)
        return destination

    def export_image_dialog(self) -> bool:
        item = self._image_export_item()
        if item is None:
            QMessageBox.information(
                self,
                "No image selected",
                "Select an image dataset or activate an image window first.",
            )
            return False
        assert item.stack is not None
        display = self.stack_display_windows.get(item.item_id)
        current_index = display.current_index if display is not None else 0
        dialog = DatasetImageExportDialog(
            self._export_initial_path(item, ".tiff"),
            stack_size=item.stack.n_images,
            current_index=current_index,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            destination, format_name, scope, dpi = (
                dialog.export_settings()
            )
            export_image_item(
                item,
                destination,
                format_name=format_name,
                scope=scope,
                frame_index=current_index,
                dpi=dpi,
            )
        except Exception as exc:
            logger.exception("Image export failed")
            QMessageBox.critical(self, "Image export error", str(exc))
            return False
        self.settings.setValue(
            "export/last_directory",
            str(destination.parent),
        )
        self.statusBar().showMessage(
            f"Exported {item.name} to {destination.name}"
        )
        return True

    def export_image_tiff_dialog(self) -> bool:
        return self.export_image_dialog()

    def export_profile_txt_dialog(self) -> bool:
        item = self._profile_export_item()
        if item is None:
            QMessageBox.information(
                self,
                "No profile selected",
                "Select a saved profile in the Data Browser first.",
            )
            return False
        destination = self._choose_export_path(
            item,
            "Export profile as text",
            suffix=".txt",
            file_filter="Text files (*.txt);;All files (*)",
        )
        if destination is None:
            return False
        try:
            export_profile_item_txt(item, destination)
        except Exception as exc:
            logger.exception("Profile export failed")
            QMessageBox.critical(self, "Profile export error", str(exc))
            return False
        self.settings.setValue(
            "export/last_directory",
            str(destination.parent),
        )
        self.statusBar().showMessage(
            f"Exported {item.name} to {destination.name}"
        )
        return True

    def _source_data_paths(self) -> set[Path]:
        source_paths: set[Path] = set()
        source_suffixes = {
            ".dat",
            ".h5",
            ".hdf5",
            ".hdf",
            ".ptyr",
            ".h5xp",
            ".npy",
            ".tif",
            ".tiff",
        }
        for item in self.experiment.items():
            if not item.is_image:
                metadata = get_analysis_metadata(item) or {}
                source = metadata.get("source", {})
                if isinstance(source, dict):
                    source_path = (
                        source.get("system_path")
                        or source.get("source_path")
                    )
                    if source_path:
                        path = Path(str(source_path)).expanduser()
                        if path.suffix.lower() in source_suffixes:
                            source_paths.add(path.resolve())
                continue
            assert item.stack is not None
            assert item.original_stack is not None
            for stack in (item.full_stack, item.original_stack):
                if stack.source_path:
                    path = Path(stack.source_path).expanduser()
                    if path.suffix.lower() in source_suffixes:
                        source_paths.add(path.resolve())
                attrs = dict(stack.data_array.attrs)
                for value in attrs.get("source_files", []):
                    source_paths.add(Path(str(value)).expanduser().resolve())
                for entry in attrs.get("LoadedData", []):
                    if (
                        isinstance(entry, (list, tuple))
                        and len(entry) >= 2
                    ):
                        source_paths.add(
                            Path(str(entry[1])).expanduser().resolve()
                        )
        return source_paths

    def _update_project_title(self) -> None:
        title = "athina Data Browser"
        if self.project_path is not None:
            title += f" - {self.project_path.name}"
        # "[*]" is where Qt shows unsaved changes (on macOS, a dot in the
        # window's close button).
        self.setWindowTitle(title + "[*]")
        if hasattr(self, "action_revert_experiment"):
            self.action_revert_experiment.setEnabled(
                self.project_path is not None
            )

    def _close_data_editors(self, *, ask: bool = True) -> bool:
        """Close every Edit data window.

        With ``ask``, a window with unapplied changes asks to apply them
        (Save / Discard / Cancel); returns False when one stays open.
        Without, unapplied changes are dropped (the experiment is being
        replaced or its datasets removed)."""
        for editor in list(self._data_editors.values()):
            if sip.isdeleted(editor):
                continue
            if not ask:
                editor.discard_changes()
            if not editor.close():
                return False
        return True

    def _close_data_windows(self) -> None:
        self._close_data_editors(ask=False)
        self._clear_all_linked_views()
        for window in list(self.spectral_pca_windows):
            window.close()
        # Busy windows defer closure until their worker finishes. Keep them
        # registered so shutdown still sees them; the closed signal removes them.
        for window in list(self.pca_background_windows):
            window.close()
        self.pca_background_windows.clear()
        for window in list(self.profile_baseline_windows):
            window.close()
        self.profile_baseline_windows.clear()
        for window in list(self.xps_background_windows):
            window.close()
        self.xps_background_windows.clear()
        for window in list(self.peak_fit_windows):
            window.close()
        self.peak_fit_windows.clear()
        for window in list(self.particle_analysis_windows):
            window.close()
        self.particle_analysis_windows.clear()
        for window in list(self.domain_polar_windows):
            window.close()
        self.domain_polar_windows.clear()
        for window in list(self.fft_filter_windows):
            window.close()
        self.fft_filter_windows.clear()
        for window in list(self.image_rotation_windows.values()):
            window.close()
        self.image_rotation_windows.clear()
        for _item_id, window in list(self._all_stack_display_entries()):
            window.close()
        self.stack_display_windows.clear()
        self.additional_stack_display_windows.clear()
        self._active_stack_display_window = None
        for window in list(self.interactive_xmcd_windows):
            window.close()
        self.interactive_xmcd_windows.clear()
        self._interactive_xmcd_items.clear()
        self._interactive_xmcd_windows.clear()
        for _profile_id, window in list(self._all_saved_profile_entries()):
            window.close()
        self.saved_profile_windows.clear()
        self.additional_saved_profile_windows.clear()
        for window in list(self.saved_profile_overview_windows.values()):
            window.close()
        self.saved_profile_overview_windows.clear()
        metadata_windows = list(self.metadata_windows.values())
        metadata_windows.extend(self.folder_note_windows.values())
        self.metadata_windows.clear()
        self.folder_note_windows.clear()
        for window in metadata_windows:
            try:
                window.close()
            except RuntimeError:
                # The native Qt dialog may already have been deleted after
                # QDialog.reject(), before its Python wrapper is collected.
                pass
        for window in list(self.notebook_windows.values()):
            window.close()
        self.notebook_windows.clear()
        if self.python_console_window is not None:
            self.python_console_window.close()
            self.python_console_window = None
        for window in list(self.xmld_inspection_windows):
            window.close()
        self.xmld_inspection_windows.clear()
        for attribute in (
            "z_profile_window",
            "t_profile_window",
            "line_profile_window",
            "xps_profile_window",
            "line_slice_window",
        ):
            window = getattr(self, attribute)
            if window is not None:
                window.close()
                setattr(self, attribute, None)
        self._set_1d_operations_target(None)

    def load_stack_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select image files to load as one stack",
            "",
            "Image files (*.npy *.h5 *.hdf5 *.hdf *.ptyr *.tif *.tiff *.dat "
            "*.ibw *.png *.jpg *.jpeg *.gif);;"
            "All files (*)",
        )
        if paths:
            self._load_files(paths)

    def load_dat_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select folder containing DAT files",
            "",
        )
        if folder:
            self._load_dat_folder(folder)

    def load_hdf5_folder_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select HDF5 files for full import",
            "",
            "All files (*);;HDF5 files (*.h5 *.hdf5 *.hdf *.ptyr)",
        )
        if paths:
            self._full_hdf5_import(paths)

    def set_hdf_import_profile_dialog(self) -> None:
        dialog = HDF5ImportProfileDialog(parent=self)
        dialog.exec()

    # ------------------------------------------- files kept in the cloud
    @staticmethod
    def _download_text(pending: list[Path]) -> tuple[str, str]:
        """("Downloading X from OneDrive", "12 MB") for messages."""
        what = pending[0].name if len(pending) == 1 else f"{len(pending)} files"
        return (
            f"Downloading {what} from {cloud_name(pending[0])}",
            format_size(total_size(pending)),
        )

    def _when_local(self, paths, action, *, same_experiment: bool = True) -> bool:
        """Run ``action`` once the files are on this computer.

        A file a cloud drive keeps online only (OneDrive, iCloud Drive…)
        downloads on its first read, and a read on the GUI thread froze
        athina until it had. Such files are downloaded first, on a
        background thread, with athina usable meanwhile; then ``action``
        runs. With every file local it runs now. True when it ran now.

        With ``same_experiment`` (loads), ``action`` is skipped when
        another experiment was opened during the download: the data were
        meant for the one open when the load started.
        """
        pending = online_only_files(paths)
        if not pending:
            action()
            return True
        experiment = self.experiment
        label, size = self._download_text(pending)
        self._download_count += 1
        task_id = f"download_{self._download_count}"
        total = len(pending)
        self.task_center.update_task(task_id, label, 0, total)
        self.statusBar().showMessage(f"{label} ({size})…")

        def progress(done: int, count: int, _name: str) -> None:
            self.task_center.update_task(task_id, label, done, count)

        def finished(error: str) -> None:
            if self._saving:
                # Change nothing while the experiment is being written.
                QTimer.singleShot(250, lambda: finished(error))
                return
            if job in self._downloads:
                self._downloads.remove(job)
            job.deleteLater()
            if error == "cancelled":
                self.task_center.update_task(
                    task_id, label, 0, total, state="cancelled"
                )
                return
            if error:
                self.task_center.update_task(
                    task_id, label, 0, total, state="failed"
                )
                QMessageBox.critical(
                    self,
                    "Download error",
                    f"Could not download from {cloud_name(pending[0])}:\n{error}",
                )
                return
            if same_experiment and self.experiment is not experiment:
                self.task_center.update_task(
                    task_id,
                    f"{label}: not loaded, another experiment is open",
                    total,
                    total,
                    state="cancelled",
                )
                self.statusBar().showMessage(
                    f"{label}: done, but another experiment is open now, so "
                    "nothing was loaded. Load it again here if you want it."
                )
                return
            self.task_center.update_task(
                task_id, label, total, total, state="finished"
            )
            action()

        job = BackgroundDownload(
            pending, on_progress=progress, on_done=finished, parent=self
        )
        self._downloads.append(job)
        job.start()
        return False

    def _download_with_dialog(self, paths, title: str) -> bool | None:
        """Download online-only files before work that has to finish now
        (opening an experiment): a progress window with Cancel while athina
        keeps drawing. True when every file is local, None when cancelled,
        False when the download failed."""
        pending = online_only_files(paths)
        if not pending:
            return True
        label, size = self._download_text(pending)
        dialog = QProgressDialog(f"{label} ({size})…", "Cancel", 0, 0, self)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        state: dict[str, str] = {}
        loop = QEventLoop()

        def finished(error: str) -> None:
            state.setdefault("error", error)
            loop.quit()

        job = BackgroundDownload(pending, on_done=finished, parent=self)
        dialog.canceled.connect(loop.quit)
        job.start()
        dialog.show()
        loop.exec()
        dialog.close()
        dialog.deleteLater()
        if "error" not in state:
            # The file being read finishes in the background.
            job.cancel()
            self.statusBar().showMessage("Download cancelled.")
            return None
        if state["error"]:
            QMessageBox.critical(
                self,
                "Download error",
                f"Could not download from {cloud_name(pending[0])}:\n"
                f"{state['error']}",
            )
            return False
        return True

    def load_workspace_paths(self, paths: list[str], *, then=None) -> None:
        """Load each file as its own dataset (Import: Load, double-click).

        Online-only files are downloaded first, in the background
        (:meth:`_when_local`). ``then(item_ids)`` runs after the load."""
        try:
            files = self._expand_loader_paths(paths)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return

        def load() -> None:
            added = self._load_files_separately(files)
            if then is not None and added:
                then(added)

        self._when_local(files, load)

    def _load_files_separately(self, files: list[Path]) -> list[str]:
        try:
            profile = self._active_hdf5_import_profile()
            loaded_items: list[tuple[str, ImageStack | xr.DataArray]] = []
            for path in files:
                if self._is_hdf5_path(path) and profile is None:
                    loaded_items.extend(
                        ("stack", stack) for stack in load_all_stacks_from_h5(path)
                    )
                elif self._is_igor_binary_wave_path(path):
                    loaded_items.append(("ibw", load_ibw(path)))
                else:
                    loaded_items.append(
                        (
                            "stack",
                            load_stack_auto(
                                path,
                                import_profile=(
                                    profile if self._is_hdf5_path(path) else None
                                ),
                            ),
                        )
                    )
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(
                self,
                "Load error",
                str(exc),
            )
            return []

        added: list[str] = []
        last_item_id = None
        stack_count = 0
        profile_count = 0
        for _kind, data in loaded_items:
            if isinstance(data, ImageStack):
                item = self.experiment.add_stack(data)
                stack_count += 1
            else:
                item = self.experiment.add_profile(
                    data,
                    name=str(data.name or "profile"),
                    kind="Igor wave",
                )
                profile_count += 1
            last_item_id = item.item_id
            added.append(item.item_id)
        self._mark_experiment_dirty("load")
        self._refresh_browser(select_id=last_item_id)
        pieces = []
        if stack_count:
            pieces.append(f"{stack_count} dataset(s)")
        if profile_count:
            pieces.append(f"{profile_count} profile(s)")
        self.statusBar().showMessage(f"Added {' and '.join(pieces)} separately")
        return added

    # ---------------------------------------------- drag and drop import
    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._accept_file_drag(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        self._accept_file_drag(event)

    def _accept_file_drag(self, event) -> None:
        if DataBrowserTree.local_paths(event.mimeData()):
            # Copy, never move: the files stay where they are.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = DataBrowserTree.local_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        position = self.mapToGlobal(event.position().toPoint())
        defer_call(
            self,
            lambda: self.import_dropped_files(
                paths, self.experiment.current_folder_id, position
            ),
            0,
        )

    def import_dropped_files(self, paths, folder_id: str, position=None) -> None:
        """Files and folders dragged from the file manager onto the Data
        Browser, imported into ``folder_id``."""
        if self._saving:
            return
        candidates = [Path(path) for path in paths]
        supported = [
            path for path in candidates
            if path.is_dir()
            or (path.is_file() and path.suffix.casefold() in IMPORTABLE_SUFFIXES)
        ]
        skipped = [path.name for path in candidates if path not in supported]
        if skipped:
            self.notify(
                "Not imported (unsupported): " + ", ".join(skipped[:3])
                + ("…" if len(skipped) > 3 else ""),
                6000,
            )
        if not supported:
            return
        if (
            len(supported) == 1
            and supported[0].is_file()
            and is_experiment_file(supported[0])
        ):
            choice = self._choose_drop_action(
                ["Open this experiment", "Browse its datasets…"], position
            )
            if choice == "Open this experiment":
                self.open_experiment_file(supported[0])
            elif choice == "Browse its datasets…":
                self.browse_experiment_paths([str(supported[0])])
            return
        browse = [p for p in supported if p.suffix.casefold() in BROWSE_ONLY_SUFFIXES]
        load = [p for p in supported if p not in browse]
        if browse:
            self.browse_experiment_paths([str(path) for path in browse])
        if not load:
            return
        as_stack = False
        if len(load) > 1 or load[0].is_dir():
            choice = self._choose_drop_action(
                ["Import as separate datasets", "Import as one stack"], position
            )
            if choice is None:
                return
            as_stack = choice == "Import as one stack"
        # After the load, which may wait for a download first.
        def move(added: list[str]) -> None:
            self._move_items_into(added, folder_id)

        if as_stack:
            self.load_workspace_stack_paths([str(path) for path in load], then=move)
        else:
            self.load_workspace_paths([str(path) for path in load], then=move)

    def _choose_drop_action(self, options: list[str], position=None) -> str | None:
        menu = QMenu(self)
        actions = {menu.addAction(text): text for text in options}
        menu.addSeparator()
        menu.addAction("Cancel")
        chosen = menu.exec(position if position is not None else QCursor.pos())
        menu.deleteLater()
        return actions.get(chosen)

    def _move_items_into(self, item_ids: list[str], folder_id: str) -> None:
        """Move the datasets a drop added into the folder dropped on."""
        folder = self.experiment.get_folder(str(folder_id))
        added = [
            str(item_id)
            for item_id in item_ids
            if self.experiment.get(str(item_id)) is not None
        ]
        if (
            not added
            or folder is None
            or folder.folder_id == self.experiment.current_folder_id
        ):
            return
        for item_id in added:
            self.experiment.move_item(item_id, folder.folder_id)
        self._mark_experiment_dirty("import_drop")
        self._refresh_browser(select_id=added[-1])

    def load_workspace_stack_paths(self, paths: list[str], *, then=None) -> None:
        """Load the files as one stack (Import: Load as stack); online-only
        files are downloaded first. ``then([item_id])`` runs after."""
        selected = [Path(path) for path in paths]
        if len(selected) == 1 and selected[0].is_dir():
            self._load_dat_folder(selected[0], then=then)
            return
        try:
            files = self._expand_loader_paths(paths)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return
        self._load_files(files, then=then)

    def load_id_stack_from_root(self) -> None:
        """Load root-level files matching ``*-ID-*`` into a named stack."""
        identifier, accepted = QInputDialog.getText(
            self,
            "Load ID to stack",
            "File ID:",
        )
        identifier = str(identifier).strip()
        if not accepted or not identifier:
            return
        root = Path(self.workspace.root_edit.text()).expanduser()
        if not root.is_dir():
            QMessageBox.warning(
                self,
                "Load ID to stack",
                "The current loader root directory is not available.",
            )
            return
        marker = f"-{identifier}-"
        matches = prefer_data_files(
            path
            for path in root.iterdir()
            if (
                path.is_file()
                and marker in path.name
                and path.suffix.casefold() in MATCHABLE_IMAGE_SUFFIXES
            )
        )
        if not matches:
            QMessageBox.information(
                self,
                "Load ID to stack",
                f"No supported files matching *-{identifier}-* were found "
                f"directly in {root}.",
            )
            return
        def load() -> None:
            try:
                stack = load_stacks_from_files(
                    matches,
                    name=f"w{identifier}",
                )
            except Exception as exc:
                logger.exception("Load ID to stack failed")
                QMessageBox.critical(self, "Load ID to stack", str(exc))
                return
            stack.data_array.attrs["load_id"] = identifier
            stack.data_array.attrs["load_id_pattern"] = f"*-{identifier}-*"
            stack.data_array.attrs["load_id_search_root"] = str(root.resolve())
            stack.data_array.attrs["load_id_search_scope"] = "root_only"
            self.add_stack_to_experiment(stack)
            self.statusBar().showMessage(
                f"Added {stack.name} from {len(matches)} matching file(s)"
            )

        self._when_local(matches, load)

    def show_pattern_loader(self) -> None:
        """Open the Import window at its "Load files by name" pattern."""
        self.workspace.show_import_window()
        self.workspace.pattern_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self.workspace.pattern_edit.selectAll()

    def load_pattern_stack_from_root(
        self,
        pattern: str,
        *,
        include_subfolders: bool = False,
    ) -> str | None:
        """Load the image files in the loader root whose names match a
        pattern into one stack (Igor athina "Filename pattern matching to
        stack"): ``*`` is any text, ``?`` one character; a pattern without
        wildcards matches names that contain it."""
        title = "Load files matching a pattern"
        pattern = str(pattern).strip()
        if not pattern:
            QMessageBox.information(
                self, title, "Enter a filename pattern, such as *-0042-*."
            )
            return None
        root = Path(self.workspace.root_edit.text()).expanduser()
        if not root.is_dir():
            QMessageBox.warning(
                self, title, "The current loader root directory is not available."
            )
            return None
        if include_subfolders:
            self._search_matching_files_in_background(pattern, root)
            return None
        try:
            matches = find_files_matching(root, pattern, include_subfolders=False)
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return None
        return self._load_matching_files(
            pattern, root, matches, include_subfolders=False
        )

    def _search_matching_files_in_background(self, pattern: str, root: Path) -> None:
        """Load matching with Subfolders: walking every folder below the
        root can take long (a cloud drive lists folders over the network),
        so the search runs on a thread, with athina usable; then the files
        load (:meth:`_load_matching_files`)."""
        title = "Load files matching a pattern"
        experiment = self.experiment
        self._download_count += 1
        task_id = f"search_{self._download_count}"
        label = f"Searching for {pattern} in and below {root.name or root}"
        self.task_center.update_task(task_id, label, 0, 1)
        self.statusBar().showMessage(f"{label}…")

        def found(matches, error) -> None:
            if self._saving:
                # Change nothing while the experiment is being written.
                QTimer.singleShot(250, lambda: found(matches, error))
                return
            if job in self._background_calls:
                self._background_calls.remove(job)
            job.deleteLater()
            if error is not None:
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                if isinstance(error, ValueError):
                    QMessageBox.warning(self, title, str(error))
                else:
                    QMessageBox.critical(
                        self, title, f"Searching {root} failed:\n{error}"
                    )
                return
            if self.experiment is not experiment:
                self.task_center.update_task(
                    task_id,
                    f"{label}: not loaded, another experiment is open",
                    1,
                    1,
                    state="cancelled",
                )
                self.statusBar().showMessage(
                    f"{label}: done, but another experiment is open now, so "
                    "nothing was loaded."
                )
                return
            self.task_center.update_task(task_id, label, 1, 1, state="finished")
            self._load_matching_files(
                pattern, root, matches, include_subfolders=True
            )

        job = BackgroundCall(
            lambda: find_files_matching(root, pattern, include_subfolders=True),
            on_done=found,
            parent=self,
        )
        self._background_calls.append(job)
        job.start()

    def _load_matching_files(
        self,
        pattern: str,
        root: Path,
        matches: list[Path],
        *,
        include_subfolders: bool,
    ) -> str | None:
        title = "Load files matching a pattern"
        where = "in and below" if include_subfolders else "directly in"
        if not matches:
            QMessageBox.information(
                self,
                title,
                f"No image files matching {pattern} were found {where} {root}.",
            )
            return None
        added: list[str] = []

        def load() -> None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                stack = load_stacks_from_files(
                    matches,
                    name=stack_name_from_pattern(pattern, root.name),
                )
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                logger.exception("Load files matching a pattern failed")
                QMessageBox.critical(self, title, str(exc))
                return
            QApplication.restoreOverrideCursor()
            stack.data_array.attrs["load_pattern"] = pattern
            stack.data_array.attrs["load_pattern_search_root"] = str(root.resolve())
            stack.data_array.attrs["load_pattern_search_scope"] = (
                "subfolders" if include_subfolders else "root_only"
            )
            item_id = self.add_stack_to_experiment(stack)
            item = self.experiment.get(item_id)
            name = item.name if item is not None else stack.name
            self.statusBar().showMessage(
                f"Added {name} from {len(matches)} file(s) matching {pattern}"
            )
            added.append(item_id)

        # Online-only files download first: then None is returned now.
        self._when_local(matches, load)
        return added[0] if added else None

    @staticmethod
    def _expand_loader_paths(paths: list[str | Path]) -> list[Path]:
        files: list[Path] = []
        seen: set[str] = set()
        for value in paths:
            path = Path(value)
            if path.is_dir():
                candidates = list_dat_files_in_folder(path)
            elif path.is_file():
                candidates = [path]
            else:
                raise ValueError(f"Selected path does not exist: {path}")
            for candidate in candidates:
                key = str(candidate.resolve())
                if key not in seen:
                    seen.add(key)
                    files.append(candidate)
        if not files:
            raise ValueError("No image files were selected.")
        return files

    @staticmethod
    def _is_hdf5_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() in HDF5_FILE_EXTENSIONS

    @staticmethod
    def _is_igor_binary_wave_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() == ".ibw"

    @staticmethod
    def _list_hdf5_files_in_folder(folder: str | Path) -> list[Path]:
        path = Path(folder)
        if not path.is_dir():
            raise ValueError(f"Not a folder: {path}")
        files = [
            child
            for child in path.iterdir()
            if child.is_file() and child.suffix.lower() in HDF5_FILE_EXTENSIONS
        ]
        files.sort(key=lambda item: item.name.casefold())
        if not files:
            raise ValueError(f"No HDF5 files were found in folder: {path}")
        return files

    def _active_hdf5_import_profile(self) -> dict[str, object] | None:
        return HDF5ImportProfileDialog.active_profile(self.settings)

    @staticmethod
    def _after_load(item_id: str | None, then) -> None:
        if then is not None and item_id:
            then([item_id])

    def _load_files(self, paths, *, then=None) -> None:
        """Load files as one stack once they are local (online-only ones
        are downloaded first, in the background)."""
        files = [Path(path) for path in paths]
        self._when_local(
            files, lambda: self._after_load(self._load_files_now(files), then)
        )

    def _load_files_now(self, files: list[Path]) -> str | None:
        try:
            profile = self._active_hdf5_import_profile()
            if profile is None and any(self._is_hdf5_path(path) for path in files):
                raise ValueError(
                    "Loading HDF5 files as one stack requires an active HDF "
                    "import profile. Use File > Set HDF Import Profile..., "
                    "or use Load selected to import the whole HDF5 file."
                )
            stack = load_stacks_from_files(
                files,
                h5_import_profile=profile,
            )
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return None
        item_id = self.add_stack_to_experiment(stack)
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
        )
        return item_id

    def _load_hdf5_folder(self, folder) -> None:
        self._full_hdf5_import([folder])

    def _full_hdf5_import(self, paths: list[str | Path]) -> None:
        try:
            files: list[Path] = []
            seen: set[str] = set()
            for value in paths:
                path = Path(value)
                if path.is_dir():
                    candidates = self._list_hdf5_files_in_folder(path)
                elif path.is_file() and self._is_hdf5_path(path):
                    candidates = [path]
                elif path.is_file():
                    raise ValueError(f"Not an HDF5 file: {path}")
                else:
                    raise ValueError(f"Selected path does not exist: {path}")
                for candidate in candidates:
                    key = str(candidate.resolve())
                    if key not in seen:
                        seen.add(key)
                        files.append(candidate)
            if not files:
                raise ValueError("No HDF5 files were selected.")
        except Exception as exc:
            logger.exception("Full HDF5 import failed")
            QMessageBox.critical(self, "Full HDF5 import", str(exc))
            return
        self._when_local(files, lambda: self._full_hdf5_import_now(files))

    def _full_hdf5_import_now(self, files: list[Path]) -> None:
        try:
            imported = []
            for file_path in files:
                stacks = load_all_stacks_from_h5(file_path)
                for stack in stacks:
                    component = stack.data_array.attrs.get("complex_component")
                    stack.name = (
                        f"{file_path.name} {component}"
                        if component
                        else file_path.name
                    )
                    imported.append(stack)
        except Exception as exc:
            logger.exception("Full HDF5 import failed")
            QMessageBox.critical(self, "Full HDF5 import", str(exc))
            return
        last_item_id = None
        for stack in imported:
            item = self.experiment.add_stack(stack)
            last_item_id = item.item_id
        self._mark_experiment_dirty("full_hdf5_import")
        self._refresh_browser(select_id=last_item_id)
        self.statusBar().showMessage(
            f"Added {len(imported)} dataset(s) from {len(files)} HDF5 file(s)"
        )

    def _load_dat_folder(self, folder, *, then=None) -> None:
        """Load a folder's DAT files as one stack once they are local."""
        try:
            files = list_dat_files_in_folder(Path(folder))
        except Exception:
            files = []  # the load reports what is wrong
        self._when_local(
            files,
            lambda: self._after_load(self._load_dat_folder_now(folder), then),
        )

    def _load_dat_folder_now(self, folder) -> str | None:
        try:
            stack = load_dat_folder(folder)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return None
        item_id = self.add_stack_to_experiment(stack)
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
        )
        return item_id

    def add_stack_to_experiment(self, stack: ImageStack) -> str:
        item = self.experiment.add_stack(stack)
        self._mark_experiment_dirty("add_stack")
        self._refresh_browser(select_id=item.item_id)
        return item.item_id

    def create_data_folder(self, parent_id: str) -> None:
        parent = self.experiment.get_folder(parent_id)
        if parent is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "New data folder",
            f"Folder name in {self.experiment.folder_path(parent.folder_id)}:",
        )
        if not accepted:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(
                self,
                "Folder name required",
                "Enter a name for the new data folder.",
            )
            return
        try:
            folder = self.experiment.create_folder(
                name,
                parent_id=parent.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Folder name already used", str(exc))
            return
        self._mark_experiment_dirty("create_folder")
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Created data folder {self.experiment.folder_path(folder.folder_id)}"
        )

    def rename_experiment_item(
        self,
        item_id: str,
        requested_name: str | None = None,
    ) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        previous_name = item.name
        if requested_name is None:
            name, accepted = QInputDialog.getText(
                self,
                "Rename dataset",
                "Dataset name:",
                text=item.name,
            )
            if not accepted:
                return
        else:
            name = str(requested_name)
        try:
            item = self.experiment.rename_item(item.item_id, name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rename dataset", str(exc))
            self._refresh_browser(select_id=item.item_id)
            return
        self._mark_experiment_dirty("rename_item")
        if (
            item.item_id in self._transient_auto_delete_pending
            and self._is_transient_generated_name(previous_name)
            and not self._is_transient_generated_name(item.name)
        ):
            self._transient_auto_delete_pending.discard(item.item_id)
        analysis_metadata_value = get_analysis_metadata(item)
        if isinstance(analysis_metadata_value, dict):
            annotation = analysis_metadata_value.get(
                ANALYSIS_ANNOTATION_KEY
            )
            if isinstance(annotation, dict):
                annotation["label"] = item.name
                self._store_analysis_metadata(item, analysis_metadata_value)
                source = analysis_metadata_value.get("source", {})
                self._refresh_source_annotations(
                    str(source.get("item_id", ""))
                    if isinstance(source, dict)
                    else ""
                )
        displays = self._stack_displays_for_item(item.item_id)
        for display in displays:
            display.setWindowTitle(item.name)
        display = (
            self._active_stack_display_window
            if self._active_stack_display_window in displays
            else self.stack_display_windows.get(item.item_id)
        )
        for profile_viewer in self._saved_profile_viewers_for_item(
            item.item_id
        ):
            profile_viewer.set_profile_name(item.name)
        if self.active_window_id == item.item_id:
            self.processing.set_active_target(
                item,
                display.current_index if display is not None else None,
                backup_available=(
                    self.experiment.backup_for(item.item_id) is not None
                ),
            )
        self._refresh_browser(select_id=item.item_id)
        self.statusBar().showMessage(
            f"Renamed dataset to {item.name}. Source metadata is unchanged."
        )

    def rename_experiment_folder(
        self,
        folder_id: str,
        requested_name: str | None = None,
    ) -> None:
        folder = self.experiment.get_folder(folder_id)
        if (
            folder is None
            or folder.folder_id == self.experiment.root_folder_id
        ):
            return
        if requested_name is None:
            name, accepted = QInputDialog.getText(
                self,
                "Rename data folder",
                "Folder name:",
                text=folder.name,
            )
            if not accepted:
                return
        else:
            name = str(requested_name)
        try:
            folder = self.experiment.rename_folder(folder.folder_id, name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rename folder", str(exc))
            self._refresh_browser(select_id=folder.folder_id)
            return
        self._mark_experiment_dirty("rename_folder")
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Renamed data folder to "
            f"{self.experiment.folder_path(folder.folder_id)}"
        )

    def set_current_data_folder(self, folder_id: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        self.experiment.set_current_folder(folder.folder_id)
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Current data folder: {self.experiment.folder_path(folder.folder_id)}"
        )

    def move_experiment_item(self, item_id: str, folder_id: str) -> None:
        item = self.experiment.get(item_id)
        folder = self.experiment.get_folder(folder_id)
        if item is None or folder is None:
            return
        previous_parent = item.parent_id
        previous_name = item.name
        try:
            item = self.experiment.move_item(
                item.item_id,
                folder.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot move dataset", str(exc))
            return
        if item.parent_id == previous_parent:
            return
        self._move_undo = {
            "type": "datasets",
            "items": [(item.item_id, previous_parent)],
        }
        self.action_undo_move.setEnabled(True)
        display = self.stack_display_windows.get(item.item_id)
        if display is not None and item.stack is not None:
            display.set_stack(item.stack, item.name)
        if not self.workspace.move_dataset_node(
            item,
            folder.folder_id,
            self.active_window_id,
        ):
            self._refresh_browser(select_id=item.item_id)
        rename_text = (
            f" and renamed it to {item.name}"
            if item.name != previous_name
            else ""
        )
        self.statusBar().showMessage(
            f"Moved {previous_name} to "
            f"{self.experiment.folder_path(folder.folder_id)}{rename_text}"
        )

    def move_experiment_items(
        self,
        item_ids: list[str],
        folder_id: str,
    ) -> None:
        ordered_ids = list(dict.fromkeys(str(value) for value in item_ids))
        if len(ordered_ids) == 1:
            self.move_experiment_item(ordered_ids[0], folder_id)
            return
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        moved: list[tuple[ExperimentItem, str]] = []
        previous_locations: list[tuple[str, str]] = []
        for item_id in ordered_ids:
            item = self.experiment.get(item_id)
            if item is None:
                continue
            previous_parent = item.parent_id
            previous_name = item.name
            try:
                item = self.experiment.move_item(
                    item.item_id,
                    folder.folder_id,
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Cannot move dataset", str(exc))
                continue
            if item.parent_id == previous_parent:
                continue
            previous_locations.append((item.item_id, previous_parent))
            display = self.stack_display_windows.get(item.item_id)
            if display is not None and item.stack is not None:
                display.set_stack(item.stack, item.name)
            moved.append((item, previous_name))
        if not moved:
            return
        self._move_undo = {
            "type": "datasets",
            "items": previous_locations,
        }
        self.action_undo_move.setEnabled(True)
        self._refresh_browser(select_id=moved[-1][0].item_id)
        renamed = sum(
            item.name != previous_name for item, previous_name in moved
        )
        suffix = (
            f"; {renamed} renamed to keep names unique"
            if renamed
            else ""
        )
        self.statusBar().showMessage(
            f"Moved {len(moved)} dataset(s) to "
            f"{self.experiment.folder_path(folder.folder_id)}{suffix}"
        )

    def move_experiment_folder(
        self,
        folder_id: str,
        parent_id: str,
    ) -> None:
        folder = self.experiment.get_folder(folder_id)
        target = self.experiment.get_folder(parent_id)
        if folder is None or target is None:
            return
        previous_parent = folder.parent_id
        try:
            folder = self.experiment.move_folder(
                folder.folder_id,
                target.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot move folder", str(exc))
            return
        if folder.parent_id == previous_parent:
            return
        self._move_undo = {
            "type": "folder",
            "folder_id": folder.folder_id,
            "parent_id": previous_parent,
        }
        self.action_undo_move.setEnabled(True)
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Moved data folder to "
            f"{self.experiment.folder_path(folder.folder_id)}"
        )

    def undo_last_move(self) -> None:
        move = self._move_undo
        self._move_undo = None
        self.action_undo_move.setEnabled(False)
        if not isinstance(move, dict):
            return
        try:
            if move.get("type") == "datasets":
                restored = 0
                for item_id, parent_id in move.get("items", []):
                    if (
                        self.experiment.get(item_id) is not None
                        and self.experiment.get_folder(parent_id) is not None
                    ):
                        self.experiment.move_item(item_id, parent_id)
                        restored += 1
                self._refresh_browser(
                    select_id=(
                        move.get("items", [[""]])[-1][0]
                        if move.get("items")
                        else None
                    )
                )
                self.notify(f"Restored {restored} dataset move(s).")
            elif move.get("type") == "folder":
                folder_id = str(move.get("folder_id", ""))
                parent_id = str(move.get("parent_id", ""))
                self.experiment.move_folder(folder_id, parent_id)
                self._refresh_browser(select_id=folder_id)
                self.notify("Restored the folder move.")
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot undo move", str(exc))

    def show_item_metadata(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        dialog = self.metadata_windows.get(item.item_id)
        if dialog is None:
            dialog = MetadataDialog(item, self)
            dialog.closed.connect(self._on_metadata_closed)
            dialog.note_saved.connect(self.save_dataset_note)
            self.metadata_windows[item.item_id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_metadata_closed(self, item_id: str) -> None:
        self.metadata_windows.pop(str(item_id), None)

    def save_dataset_note(self, item_id: str, text: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        existing = item.metadata.get(USER_NOTE_METADATA_KEY, {})
        now = datetime.now(timezone.utc).isoformat()
        created = (
            existing.get("created_utc", now)
            if isinstance(existing, dict)
            else now
        )
        item.metadata[USER_NOTE_METADATA_KEY] = {
            "text": str(text),
            "created_utc": created,
            "modified_utc": now,
        }
        dialog = self.metadata_windows.get(item.item_id)
        if dialog is not None:
            dialog.update_item(item)
        self._refresh_browser_preview()
        self.statusBar().showMessage(f"Saved note for {item.name}")

    def show_folder_note(self, folder_id: str) -> None:
        """Open the note window of a Data Browser folder."""
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        dialog = self.folder_note_windows.get(folder.folder_id)
        if dialog is None:
            dialog = FolderNoteDialog(
                folder,
                self.experiment.folder_path(folder.folder_id),
                self,
            )
            dialog.closed.connect(self._on_folder_note_closed)
            dialog.note_saved.connect(self.save_folder_note)
            self.folder_note_windows[folder.folder_id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_folder_note_closed(self, folder_id: str) -> None:
        self.folder_note_windows.pop(str(folder_id), None)

    def save_folder_note(self, folder_id: str, text: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        dialog = self.folder_note_windows.get(folder.folder_id)
        if dialog is not None and folder.note != dialog.loaded_note:
            # Changed elsewhere (the console) while edited here.
            answer = QMessageBox.question(
                self,
                "Folder note changed",
                f"The note of {folder.name} was changed elsewhere after you "
                "started editing it. Replace it with your text?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.experiment.set_folder_note(folder.folder_id, text)
        if dialog is not None:
            dialog.loaded_note = folder.note
        self._mark_experiment_dirty("folder_note")
        self.workspace.update_folder_node(folder)
        self.statusBar().showMessage(f"Saved note for folder {folder.name}")

    def _sync_folder_note_windows(self) -> None:
        """Keep open folder notes on their folders: follow renames and
        moves; close the window of a removed folder."""
        for folder_id, dialog in list(self.folder_note_windows.items()):
            folder = self.experiment.get_folder(folder_id)
            if folder is None:
                self.folder_note_windows.pop(folder_id, None)
                try:
                    dialog.close()
                except RuntimeError:
                    pass
                continue
            dialog.update_folder(
                folder, self.experiment.folder_path(folder.folder_id)
            )

    def create_notebook(self) -> None:
        title, accepted = QInputDialog.getText(
            self,
            "New notebook",
            "Notebook title:",
            text="Untitled Notebook",
        )
        if not accepted:
            return
        notebook = self.experiment.add_notebook(title)
        self.show_notebook(notebook.notebook_id)

    def show_notebook(self, notebook_id: str) -> None:
        notebook = self.experiment.get_notebook(notebook_id)
        if notebook is None:
            return
        window = self.notebook_windows.get(notebook.notebook_id)
        if window is None:
            window = NotebookWindow(notebook, self)
            window.save_requested.connect(self.save_notebook)
            self.notebook_windows[notebook.notebook_id] = window
        place_beside(window, self)
        window.show()
        window.raise_()
        window.activateWindow()

    def save_notebook(
        self,
        notebook_id: str,
        title: str,
        text: str,
    ) -> None:
        notebook = self.experiment.update_notebook(
            notebook_id,
            title=title,
            text=text,
        )
        window = self.notebook_windows.get(notebook.notebook_id)
        if window is not None:
            window.update_notebook(notebook)
        self._mark_experiment_dirty("save_notebook")
        self.statusBar().showMessage(f"Saved notebook {notebook.title}")

    def _commit_open_notebooks(self) -> None:
        for notebook_id, window in list(self.notebook_windows.items()):
            title, text = window.editor_values()
            notebook = self.experiment.get_notebook(notebook_id)
            if (
                notebook is not None
                and (notebook.title != title or notebook.text != text)
            ):
                self.experiment.update_notebook(
                    notebook_id,
                    title=title,
                    text=text,
                )
                self._mark_experiment_dirty("commit_open_notebook")

    @staticmethod
    def _fingerprint_array(
        parts: list,
        value,
        *,
        include_values: bool = True,
        pool: ThreadPoolExecutor | None = None,
    ) -> None:
        """Add one NumPy-compatible array to an experiment digest.

        Values are hashed in place, block by block; large blocks go to
        ``pool`` (hashlib releases the GIL), so nothing is copied and big
        experiments are checked on several cores.
        """
        array = np.asarray(value)
        parts.append(str(array.dtype).encode("utf-8"))
        parts.append(repr(tuple(array.shape)).encode("ascii"))
        if not include_values:
            return
        if array.dtype.hasobject:
            parts.append(
                json.dumps(
                    _json_value(array),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            return
        flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        for start in range(0, flat.size, FINGERPRINT_BLOCK_BYTES):
            block = flat[start : start + FINGERPRINT_BLOCK_BYTES]
            if pool is not None and block.size >= 1 << 20:
                parts.append(pool.submit(_block_digest, block))
            else:
                parts.append(_block_digest(block))

    def _experiment_fingerprint(self, *, include_arrays: bool = True) -> str:
        """Return a deterministic digest of all persistable experiment data."""
        if not include_arrays:
            return self._digest_experiment(include_arrays=False, pool=None)
        with ThreadPoolExecutor(
            FINGERPRINT_WORKERS, thread_name_prefix="pyathina-hash"
        ) as pool:
            return self._digest_experiment(include_arrays=True, pool=pool)

    def _digest_experiment(
        self,
        *,
        include_arrays: bool,
        pool: ThreadPoolExecutor | None,
    ) -> str:
        # Bytes, or futures of array block digests, in a fixed order.
        parts: list = []

        def add_json(value) -> None:
            parts.append(
                json.dumps(
                    _json_value(value),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )

        metadata = dict(self.experiment.metadata)
        metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = (
            self._current_workspace_layout_state()
        )
        add_json(metadata)
        add_json(self.experiment.current_folder_id)
        for folder in self.experiment.folders():
            add_json(
                (folder.folder_id, folder.name, folder.parent_id, folder.note)
            )
        open_notebooks = {
            notebook_id: window.editor_values()
            for notebook_id, window in self.notebook_windows.items()
        }
        for notebook in self.experiment.notebooks():
            title, text = open_notebooks.get(
                notebook.notebook_id,
                (notebook.title, notebook.text),
            )
            add_json(
                (
                    notebook.notebook_id,
                    title,
                    text,
                    notebook.created_utc,
                    notebook.modified_utc,
                )
            )
        for item in self.experiment.items():
            add_json(
                (
                    item.item_id,
                    item.name,
                    item.parent_id,
                    item.kind,
                    item.added_utc,
                    item.metadata,
                )
            )
            for stack in (item.full_stack, item.original_stack):
                if stack is None:
                    add_json(None)
                    continue
                data_array = stack.data_array
                add_json(
                    (
                        stack.name,
                        stack.source_path,
                        data_array.name,
                        data_array.dims,
                        data_array.attrs,
                    )
                )
                self._fingerprint_array(
                    parts,
                    data_array.data,
                    include_values=include_arrays,
                    pool=pool,
                )
                for axis in data_array.dims:
                    coordinate = data_array.coords[axis]
                    add_json((axis, coordinate.attrs))
                    self._fingerprint_array(
                        parts,
                        coordinate.values,
                        include_values=include_arrays,
                    )
            if item.profile is not None:
                profile = item.profile
                add_json((profile.name, profile.dims, profile.attrs))
                self._fingerprint_array(
                    parts,
                    profile.values,
                    include_values=include_arrays,
                    pool=pool,
                )
                for axis in profile.dims:
                    coordinate = profile.coords[axis]
                    add_json((axis, coordinate.attrs))
                    self._fingerprint_array(
                        parts,
                        coordinate.values,
                        include_values=include_arrays,
                    )
        digest = hashlib.sha256()
        for part in parts:
            digest.update(part.result() if isinstance(part, Future) else part)
        return digest.hexdigest()

    def _experiment_light_fingerprint(self) -> str:
        """Return a layout/metadata digest that skips bulk array payloads."""
        return self._experiment_fingerprint(include_arrays=False)

    def _experiment_has_unsaved_changes(self) -> bool:
        """Return whether current persistable state differs from last save."""
        if (
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
        ):
            return True
        if (
            self._experiment_light_fingerprint()
            != self._saved_experiment_light_fingerprint
        ):
            return True
        return self._experiment_fingerprint() != self._saved_experiment_fingerprint

    def _mark_experiment_dirty(self, reason: str | None = None) -> None:
        """Mark persistable state dirty without immediately rehashing arrays."""
        self._experiment_dirty = True
        self._autosave_generation += 1
        reason_text = str(reason or "")
        if reason_text.startswith("layout"):
            self._experiment_layout_dirty = True
        else:
            self._experiment_data_dirty = True
            self._data_generation += 1
        self._schedule_modified_marker()

    def _mark_experiment_layout_dirty(
        self,
        reason: str | None = None,
    ) -> None:
        self._experiment_dirty = True
        self._autosave_generation += 1
        self._experiment_layout_dirty = True
        self._schedule_modified_marker()

    def _schedule_modified_marker(self) -> None:
        if not self._modified_timer.isActive():
            self._modified_timer.start()

    def _update_modified_marker(self) -> None:
        """Show whether the experiment has unsaved changes (cheap: flags,
        else a comparison without the data values)."""
        saved = getattr(self, "_saved_experiment_light_fingerprint", None)
        modified = bool(
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
            or (saved is not None and self._experiment_light_fingerprint() != saved)
        )
        self.setWindowModified(modified)

    def _mark_experiment_clean(self) -> None:
        """Record the current persistable state as saved."""
        self._saved_experiment_fingerprint = self._experiment_fingerprint()
        self._saved_experiment_light_fingerprint = (
            self._experiment_light_fingerprint()
        )
        self._experiment_dirty = False
        self._experiment_data_dirty = False
        self._experiment_layout_dirty = False
        self._modified_timer.stop()
        self.setWindowModified(False)

    def _rebuild_notebooks_menu(self) -> None:
        self.notebooks_menu.clear()
        self.action_new_notebook = self.notebooks_menu.addAction(
            "New notebook..."
        )
        self.action_new_notebook.triggered.connect(self.create_notebook)
        notebooks = self.experiment.notebooks()
        if not notebooks:
            return
        self.notebooks_menu.addSeparator()
        for notebook in notebooks:
            action = self.notebooks_menu.addAction(notebook.title)
            action.triggered.connect(
                lambda _checked=False, notebook_id=notebook.notebook_id: (
                    self.show_notebook(notebook_id)
                )
            )

    def set_item_scaling(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None or item.kind == "backup":
            return
        # 4D data: all four axes (the chunk axis t too).
        dataset = item.full_stack if item.full_stack is not None else item.profile
        if dataset is None:
            return
        dialog = DatasetScalingDialog(dataset, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        ranges, labels, units = dialog.scaling()
        if item.full_stack is not None:
            scaled_stack = item.full_stack.with_linear_axis_ranges(
                x_range=ranges["x"],
                y_range=ranges["y"],
                z_range=ranges["z"],
                axis_labels=labels,
                axis_units=units,
                t_range=ranges.get("t"),
            )
            self._record_image_operation(
                scaled_stack,
                item,
                "set_dataset_scaling",
                function_name="with_linear_axis_ranges",
                axis_ranges=ranges,
                axis_labels=labels,
                axis_units=units,
            )
            # The drawing and the marks stay on their pixels.
            moved = rescaled_drawing(
                scaled_stack.data_array.attrs,
                self._stack_xy_values(item.full_stack),
                self._stack_xy_values(scaled_stack),
                mark_units(
                    scaled_stack.axis_units("x"), scaled_stack.axis_units("y")
                ),
            )
            if moved is not None:
                scaled_stack.data_array.attrs = moved
            self._rescale_saved_geometry(
                item.item_id,
                self._stack_xy_values(item.full_stack),
                self._stack_xy_values(scaled_stack),
                {"x": scaled_stack.axis_units("x"), "y": scaled_stack.axis_units("y")},
            )
            item = self.experiment.update_stack(
                item.item_id,
                scaled_stack,
                update_name=False,
                whole=True,
            )
            self._refresh_views_of_item(item)  # every window of the image
        else:
            assert item.profile is not None
            profile = item.profile.copy(deep=True)
            axis = profile.dims[0]
            start, stop = ranges[axis]
            size = int(profile.sizes[axis])
            values = (
                np.array([start], dtype=np.float64)
                if size <= 1
                else np.linspace(start, stop, size, dtype=np.float64)
            )
            coord_attrs = (
                dict(profile.coords[axis].attrs)
                if axis in profile.coords
                else {}
            )
            label = labels[axis].strip()
            if label:
                coord_attrs["long_name"] = label
            else:
                coord_attrs.pop("long_name", None)
            coord_attrs["units"] = units[axis].strip()
            profile = profile.assign_coords(
                {
                    axis: xr.DataArray(
                        values,
                        dims=(axis,),
                        attrs=coord_attrs,
                    )
                }
            )
            attrs = append_operation_name(
                dict(profile.attrs),
                "set_dataset_scaling",
            )
            metadata = get_analysis_metadata(profile)
            x_label = self._profile_axis_label(profile)
            if metadata is not None:
                metadata.setdefault("result", {})["x_label"] = x_label
                attrs[ANALYSIS_METADATA_KEY] = metadata
            profile.attrs = attrs
            item.profile = profile
            for viewer in self._saved_profile_viewers_for_item(item.item_id):
                viewer.set_profile(
                    profile.coords[axis].values,
                    profile.values,
                    x_label=x_label,
                )
        self._refresh_browser(select_id=item.item_id)
        self.statusBar().showMessage(f"Updated scaling for {item.name}")

    def _rescale_saved_geometry(self, source_id: str, old_axes, new_axes, axis_units) -> None:
        """Set scaling of an image: its saved profiles keep where they were
        measured on its pixels (their marks stay with the image)."""
        for other in self.experiment.items():
            metadata = self._stored_analysis_metadata(other)
            source = metadata.get("source") if metadata is not None else None
            if not (
                isinstance(source, dict)
                and str(source.get("item_id", "")) == str(source_id)
            ):
                continue
            geometry = rescaled_geometry(
                metadata.get("geometry"), old_axes, new_axes, axis_units
            )
            if geometry is not None:
                self._store_analysis_metadata(other, {**metadata, "geometry": geometry})

    @staticmethod
    def _profile_axis_label(profile: xr.DataArray) -> str:
        """A profile's x label: the axis' name with its units (once)."""
        axis = profile.dims[0]
        attrs = profile.coords[axis].attrs if axis in profile.coords else {}
        name = str(attrs.get("long_name") or attrs.get("standard_name") or axis)
        units = str(attrs.get("units") or "").strip()
        return f"{name} ({units})" if units and f"({units})" not in name else name

    def backup_experiment_item(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        if self._alignment_running and item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before backing up this data.",
            )
            return
        try:
            backup = self.experiment.create_backup(item.item_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot create backup", str(exc))
            return
        self._refresh_browser(select_id=backup.item_id)
        if self.active_window_id == item.item_id:
            display = self.stack_display_windows.get(item.item_id)
            self.processing.set_active_target(
                item,
                display.current_index if display is not None else None,
                backup_available=True,
            )
        self.statusBar().showMessage(
            f"Backed up {item.name} as {backup.name}."
        )

    def restore_experiment_backup(self, item_id: str) -> None:
        selected = self.experiment.get(item_id)
        if selected is None:
            return
        if selected.kind == "backup":
            source = self.experiment.source_for_backup(selected.item_id)
            backup = selected
        else:
            source = selected
            backup = self.experiment.backup_for(selected.item_id)
        if source is None or backup is None:
            QMessageBox.warning(
                self,
                "No backup",
                "No matching exact-name _undo backup exists.",
            )
            return
        if self._alignment_running and source.item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before restoring this data.",
            )
            return
        try:
            source, backup = self.experiment.restore_from_backup(
                selected.item_id
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot restore backup", str(exc))
            return
        backup_window = self.stack_display_windows.pop(
            backup.item_id,
            None,
        )
        if backup_window is not None:
            backup_window.close()
        display = self.stack_display_windows.get(source.item_id)
        if display is not None:
            display.set_stack(source.stack, source.name)
            display.set_frame(display.current_index)
            display._update_visible_contrast(force=True)
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
        self._manual_drift_states.pop(source.item_id, None)
        self._refresh_browser(select_id=source.item_id)
        if self.active_window_id == source.item_id and display is not None:
            self.processing.set_active_target(
                source,
                display.current_index,
                backup_available=False,
            )
            self._sync_manual_drift_controls(source, display)
        else:
            self._sync_processing_target()
        self.processing.progress_align.setValue(0)
        self.processing.progress_align.setFormat("Restored")
        self._mark_experiment_dirty("restore_backup")
        self.statusBar().showMessage(
            f"Restored {source.name} from {backup.name} and deleted the backup."
        )

    def make_experiment_copy(self, item_id: str) -> None:
        try:
            copied = self.experiment.make_copy(item_id)
        except (KeyError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot make copy", str(exc))
            return
        # A copy of a saved profile does not mark the image a second time
        # over the original's mark: its On image starts off.
        resolved = self._analysis_annotation(copied)
        if resolved is not None and resolved[1].get("shown", False):
            metadata, annotation = resolved
            annotation["shown"] = False
            self._store_analysis_metadata(copied, metadata)
        self._mark_experiment_dirty("make_copy")
        self._refresh_browser(select_id=copied.item_id)
        self.statusBar().showMessage(f"Created independent copy {copied.name}.")

    def make_stack_from_selected(self, item_ids: list[str]) -> None:
        stacked = self._make_stack_from_selected(
            item_ids,
            name="ath_stack",
            kind="stack",
        )
        if stacked is None:
            return
        self._refresh_browser(select_id=stacked.item_id)
        self.statusBar().showMessage(
            f"Created {stacked.name} with "
            f"{stacked.stack.n_images} frame(s)."
        )

    def make_transient_stack_from_selected(
        self,
        item_ids: list[str],
    ) -> None:
        stacked = self._make_stack_from_selected(
            item_ids,
            name="ath_tr_stack",
            kind="transient stack",
        )
        if stacked is None:
            return
        self._transient_auto_delete_pending.add(stacked.item_id)
        self._refresh_browser(select_id=stacked.item_id)
        self.display_experiment_item(stacked.item_id)
        self.statusBar().showMessage(
            f"Created transient {stacked.name} with "
            f"{stacked.stack.n_images} frame(s)."
        )

    def _make_stack_from_selected(
        self,
        item_ids: list[str],
        *,
        name: str,
        kind: str,
    ) -> ExperimentItem | None:
        try:
            stacked = self.experiment.stack_items(
                item_ids,
                name=name,
                kind=kind,
                parent_id=self.experiment.current_folder_id,
            )
        except (KeyError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot create stack", str(exc))
            return None
        return stacked

    def average_active_stack(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        self.average_experiment_item(item.item_id)

    def fft_active_stack(self) -> None:
        """Stack/image operations ▸ FFT (⇧F): the magnitude of the Fourier
        transform of the image, or of every layer of a stack, as a new
        dataset ``<name>_fft``, opened in its own window.

        With a marquee on the image, of the marked region only (as Igor
        athina's FFT), cropped to even sizes as Partition region does; the
        marquee stays.
        """
        context = self._active_context()
        if context is None:
            return
        item, display = context
        marquee = getattr(getattr(display, "viewer", None), "marquee", None)
        rect = marquee.marquee() if marquee is not None else None
        region = self._rect_tuple(rect) if rect is not None else None

        def transform(stack: ImageStack) -> ImageStack:
            if region is not None:
                stack = partition_stack(
                    stack, region, source_name=item.name, even=True
                )
            return fft_magnitude_stack(stack, source_name=item.name)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = self._per_chunk(item, transform)
            region_pixel = (
                region_pixels(item.stack, region) if region is not None else None
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "FFT", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        details = {}
        if region is not None:
            details["roi"] = rectangular_roi_metadata(item, region, region_pixel)
            result.data_array.attrs.setdefault("fft", {})["region"] = list(region)
        self._record_image_operation(
            result,
            item,
            "fft",
            function_name="fft_magnitude_stack",
            output="magnitude, zero frequency in the centre",
            **details,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_fft",
            kind="FFT",
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(f"FFT of {item.name} as {saved.name}.")

    def average_and_delete_active_stack(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        if item is None or item.stack is None or item.stack.n_images <= 1:
            QMessageBox.warning(
                self,
                "Image stack required",
                "Avg+del stack requires the active top window to be a stack "
                "with at least two layers.",
            )
            return
        backup = self.experiment.backup_for(item.item_id)
        answer = QMessageBox.question(
            self,
            "Average and delete stack",
            (
                f"Average '{item.name}', save the result in the same folder, "
                "then delete the stack"
                f"{' and its backup' if backup is not None else ''}?"
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        assert item.stack is not None
        labels = layer_labels(item.stack, source_name=item.name)
        result = self._per_chunk(
            item,
            lambda stack: average_stack(stack),
            all_chunks=True,
        )
        self._record_image_operation(
            result,
            item,
            "average_delete_stack",
            function_name="average_stack",
            source_layers=list(range(item.stack.n_images)),
            source_layer_names=labels,
            deleted_source=True,
            deleted_backup=backup is not None,
        )
        result.name = f"{item.name}_avg"
        # The stack goes: its drawing and its marks of every layer stay with
        # the average (marks of one layer have no place on it).
        keep_every_layer_marks(result.data_array.attrs)
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="average",
            parent_id=item.parent_id,
        )
        removed_ids = {item.item_id}
        if backup is not None:
            removed_ids.add(backup.item_id)
        for source_id in removed_ids:
            for window in self._stack_displays_for_item(source_id):
                window.close()
            self.experiment.remove(source_id)
        if display is not None and not display.isHidden():
            display.close()
        if self.active_window_id in removed_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("average_delete_stack")
        self.statusBar().showMessage(
            f"Averaged {item.name} as {saved.name} and deleted the stack."
        )

    def convert_active_rgb_to_grayscale(self) -> None:
        """Convert a legacy channel stack into a scalar luminance image."""
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        assert item.stack is not None
        try:
            result = self._per_chunk(
                item,
                lambda stack: rgb_stack_to_grayscale(stack),
            )
        except ValueError as exc:
            QMessageBox.information(self, "RGB to grayscale", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "rgb_to_grayscale",
            function_name="rgb_stack_to_grayscale",
            weights=[0.2126, 0.7152, 0.0722],
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_grayscale",
            kind="grayscale",
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Converted {item.name} to Rec. 709 luminance as {saved.name}."
        )

    def apply_false_color_to_active_image(self) -> None:
        """Apply an RGB false-colour LUT without changing scalar data."""
        context = self._active_context()
        if context is None:
            return
        _item, display = context
        presets = [
            "thermal",
            "flame",
            "yellowy",
            "bipolar",
            "spectrum",
            "cyclic",
            "grey",
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Grayscale to RGB false colour",
            "Colour map (display/export only):",
            presets,
            0,
            False,
        )
        if not accepted:
            return
        try:
            display.viewer.hist.gradient.loadPreset(str(selected))
        except KeyError:
            QMessageBox.warning(
                self,
                "Cannot apply colour map",
                f"The colour map '{selected}' is not available.",
            )
            return
        display.viewer.hist.gradient.showTicks(False)
        self.statusBar().showMessage(
            f"Applied {selected} false colour; numerical data is unchanged."
        )

    def average_experiment_item(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None or not item.is_image or item.kind == "backup":
            QMessageBox.warning(
                self,
                "Cannot average dataset",
                "Select a regular image or image stack.",
            )
            return
        assert item.stack is not None
        if item.stack.n_images <= 1:
            return
        labels = layer_labels(item.stack, source_name=item.name)
        result = self._per_chunk(
            item,
            lambda stack: average_stack(stack),
        )
        self._record_image_operation(
            result,
            item,
            "average_stack",
            source_layers=list(range(item.stack.n_images)),
            source_layer_names=labels,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_avg",
            kind="average",
        )
        self.statusBar().showMessage(
            f"Averaged {item.stack.n_images} layer(s) as {saved.name}."
        )

    def flip_active_stack(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if item.stack.n_images < 2:
            QMessageBox.information(
                self,
                "Cannot flip stack",
                "The active dataset contains only one image.",
            )
            return
        result = self._per_chunk(
            item,
            lambda stack: reverse_stack(stack, source_name=item.name),
            in_place=True,
        )
        self._record_image_operation(
            result,
            item,
            "flip_stack",
            function_name="reverse_stack",
            source_layers=list(range(item.stack.n_images)),
            result_layers=list(range(item.stack.n_images - 1, -1, -1)),
        )
        item = self.experiment.update_stack(
            item.item_id,
            result,
            update_name=False,
        )
        item.kind = "processed"
        display.set_stack(item.stack, item.name)
        self._refresh_browser(select_id=item.item_id)
        self._sync_processing_target()
        self.statusBar().showMessage(
            f"Reversed the layer order of {item.name}."
        )

    def rotate_active_axes(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        labels = [
            f"{order}  (new X={order[0]}, Y={order[1]}, Z={order[2]})"
            for order in AXIS_PERMUTATIONS
            if order != "XYZ"
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Rotate axes",
            "Select which original axis becomes each new axis:",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        permutation = str(selected).split()[0]
        source_axis_metadata = {
            axis: {
                "size": int(item.stack.data_array.sizes[axis]),
                "start": float(item.stack.data_array.coords[axis].values[0]),
                "stop": float(item.stack.data_array.coords[axis].values[-1]),
                "attrs": dict(item.stack.data_array.coords[axis].attrs),
            }
            for axis in ("x", "y", "z")
        }
        archived_layer_metadata = {
            key: item.stack.data_array.attrs[key]
            for key in (*LAYER_METADATA_KEYS, *PER_LAYER_METADATA_KEYS)
            if key in item.stack.data_array.attrs
        }
        result = self._per_chunk(
            item,
            lambda stack: rotate_axes(stack, permutation),
            in_place=True,
        )
        self._record_image_operation(
            result,
            item,
            "rotate_axes",
            function_name="rotate_axes",
            permutation=permutation,
            mapping={
                "new_x": permutation[0].lower(),
                "new_y": permutation[1].lower(),
                "new_z": permutation[2].lower(),
            },
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
            source_axes=source_axis_metadata,
            archived_source_layer_metadata=archived_layer_metadata,
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Rotated axes of {item.name} to {permutation}."
        )

    def rotate_active_image_from_metadata(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._metadata_rotation_can_undo(item):
            self.restore_experiment_backup(item.item_id)
            return
        rotations: list[float] = []

        def rotate(stack: ImageStack) -> ImageStack:
            rotated, angle = rotate_image_from_metadata(stack)
            rotations.append(angle)
            return rotated

        try:
            result = self._per_chunk(item, rotate, in_place=True)
            applied_rotation = rotations[0]
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot rotate image from metadata",
                str(exc),
            )
            return
        metadata_rotation = -applied_rotation
        self._record_image_operation(
            result,
            item,
            "rotate_image_from_metadata",
            function_name="rotate_image_from_metadata",
            metadata_key="FoVRot / FOV Rotation",
            metadata_rotation_degrees=metadata_rotation,
            applied_rotation_degrees=applied_rotation,
            vertical_flip=True,
            interpolation="linear",
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
            source_axis_steps={
                "x": float(
                    np.mean(np.diff(item.stack.x_coords))
                    if item.stack.x_coords.size > 1
                    else 1.0
                ),
                "y": float(
                    np.mean(np.diff(item.stack.y_coords))
                    if item.stack.y_coords.size > 1
                    else 1.0
                ),
            },
            result_axis_steps={
                "x": float(
                    np.mean(np.diff(result.x_coords))
                    if result.x_coords.size > 1
                    else 1.0
                ),
                "y": float(
                    np.mean(np.diff(result.y_coords))
                    if result.y_coords.size > 1
                    else 1.0
                ),
            },
        )
        if not self._ensure_processing_backup(item, display):
            return
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Flipped Y and rotated {item.name} by "
            f"{applied_rotation:g} degrees from FoVRot metadata."
        )

    def _active_measurement_window(self) -> StackDisplayWindow | None:
        context = self._active_context()
        if context is None:
            return None
        _item, display = context
        if not isinstance(display, StackDisplayWindow):
            QMessageBox.information(
                self,
                "Measurement unavailable",
                "Measurements currently require a regular image window.",
            )
            return None
        return display

    def start_active_measurement(self, mode: str) -> None:
        if (
            str(mode).casefold() == "distance"
            and self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        ):
            display = self._active_measurement_window()
            if display is None:
                return
            for _item_id, other_display in self._all_stack_display_entries():
                if other_display is not display:
                    other_display.measurement_report.close()
            display.stop_measurement()
            report = display.measurement_report
            if not getattr(report, "_plane_stop_connected", False):
                report.closed.connect(
                    self.line_slice_window.stop_distance_measurement
                )
                report._plane_stop_connected = True
            self.line_slice_window.start_distance_measurement()
            if not report.isVisible():
                report.show()
                report.raise_()
            self.processing.set_measurement_mode_active("distance")
            return
        display = self._active_measurement_window()
        if display is not None:
            if self.line_slice_window is not None:
                self.line_slice_window.stop_distance_measurement()
            for _item_id, other_display in self._all_stack_display_entries():
                if other_display is not display:
                    other_display.measurement_report.close()
            display.set_measurement_reciprocal(
                self.processing.chk_reciprocal_measurement.isChecked(),
                two_pi=self.processing.chk_inverse_two_pi.isChecked(),
            )
            display.start_measurement(mode)
            self.processing.set_measurement_mode_active(
                "angle" if str(mode).casefold() == "angle" else "distance"
            )

    def stop_active_measurement(self) -> None:
        if self.line_slice_window is not None:
            self.line_slice_window.stop_distance_measurement()
        display = self._active_stack_display_window
        if display is not None:
            display.stop_measurement()
            display.measurement_report.hide()
        self.processing.stop_measurement_mode()

    def _measurement_report_closed(self, item_id: str) -> None:
        if str(item_id) != str(self.active_window_id):
            return
        self.processing.stop_measurement_mode()
        if self.line_slice_window is not None:
            self.line_slice_window.stop_distance_measurement()

    def _update_plane_measurement_report(self, first, second) -> None:
        display = self._active_stack_display_window
        if display is None:
            return
        if self.line_slice_window is None:
            return
        values = self.line_slice_window.distance_measurement_values()
        x1, y1 = values["first"]
        x2, y2 = values["second"]
        dx = values["raw_dx"]
        dy = values["raw_dy"]
        distance = values["raw_distance"]
        positions = (
            '<span style="color:#d32f2f"><b>Cursor 1</b>: '
            f"x={x1:.7g}, y={y1:.7g}</span><br>"
            '<span style="color:#1976d2"><b>Cursor 2</b>: '
            f"x={x2:.7g}, y={y2:.7g}</span>"
        )
        lines = [
            "Original axes:",
            f"  distance = {distance:.7g}",
            f"  Δx = {dx:.7g}",
            f"  Δy = {dy:.7g}",
        ]
        if self.processing.chk_reciprocal_measurement.isChecked():
            factor = (
                2.0 * np.pi
                if self.processing.chk_inverse_two_pi.isChecked()
                else 1.0
            )

            def inverse(value: float) -> float:
                return np.inf if np.isclose(value, 0.0) else factor / abs(value)

            lines.extend(
                [
                    "Reciprocal scale:",
                    f"  R distance = {inverse(values['scaled_distance']):.7g}",
                    f"  R horizontal = {inverse(values['scaled_dx']):.7g}",
                    f"  R vertical = {inverse(values['scaled_dy']):.7g}",
                ]
            )
        else:
            lines.extend(
                [
                    "Scaled direct distance:",
                    f"  D distance = {values['scaled_distance']:.7g}",
                    f"  D horizontal = {values['scaled_dx']:.7g}",
                    f"  D vertical = {values['scaled_dy']:.7g}",
                ]
            )
        display.measurement_report.set_report(
            "distance", "\n".join(lines), positions
        )
        display.measurement_report.set_markings_available(False)

    def set_active_measurement_scale(self) -> None:
        if (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        ):
            current = self.line_slice_window.distance_measurement_values()[
                "raw_distance"
            ]
            value, accepted = QInputDialog.getDouble(
                self,
                "Set measurement scale",
                "Distance between the two main cursors:",
                max(float(current), 1e-12),
                1e-12,
                1e300,
                8,
            )
            if accepted:
                try:
                    self.line_slice_window.set_measurement_scale(value)
                except ValueError as exc:
                    QMessageBox.warning(self, "Cannot set scale", str(exc))
            return
        display = self._active_measurement_window()
        if display is None:
            return
        display.start_measurement(display._measurement_mode)
        current = display.measurement_values()["raw_distance"]
        value, accepted = QInputDialog.getDouble(
            self,
            "Set measurement scale",
            "Distance between the two main crosshairs:",
            max(float(current), 1e-12),
            1e-12,
            1e300,
            8,
        )
        if not accepted:
            return
        try:
            display.set_measurement_scale(value)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot set scale", str(exc))

    def set_active_measurement_reciprocal(self, enabled: bool) -> None:
        if (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        ):
            self.line_slice_window.refresh_distance_measurement()
            return
        display = self._active_measurement_window()
        if display is not None:
            display.set_measurement_reciprocal(
                enabled,
                two_pi=self.processing.chk_inverse_two_pi.isChecked(),
            )

    def set_active_measurement_two_pi(self, enabled: bool) -> None:
        if (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        ):
            self.line_slice_window.refresh_distance_measurement()
            return
        display = self._active_measurement_window()
        if display is not None:
            display.set_measurement_reciprocal(
                self.processing.chk_reciprocal_measurement.isChecked(),
                two_pi=enabled,
            )

    def mark_active_measurement(self, mode: str) -> None:
        display = self._active_measurement_window()
        if display is None:
            return
        display.save_measurement_mark(mode)

    def set_active_measurement_marking_editing(self, enabled: bool) -> None:
        """Edit (Measurements): marks are drawing objects, so Edit opens
        the drawing tools on the image with the selection tool, where marks
        move, relabel (double-click), restyle and delete. Edit off closes
        them."""
        palette = self.drawing_palette
        is_open = palette is not None and palette.isVisible()
        if enabled and not is_open:
            self.toggle_drawing_tools()
            palette = self.drawing_palette
            if palette is not None and palette.layer is not None:
                palette.layer.set_tool("select")
        elif not enabled and is_open:
            palette.close()
        self._sync_marking_edit_button()

    def _sync_marking_edit_button(self, checked: bool | None = None) -> None:
        """Edit (Measurements) is checked while the drawing tools are open."""
        palette = self.drawing_palette
        button = self.processing.btn_edit_measurement_markings
        if checked is None:
            checked = bool(palette is not None and palette.isVisible())
        if button.isChecked() != checked:
            button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(False)

    def clear_active_measurement_markings(self) -> None:
        display = self._active_measurement_window()
        if display is None:
            return
        if not display.measurement_marks():
            return
        answer = QMessageBox.question(
            self,
            "Clear markings",
            "Remove all saved measurement markings from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            display.clear_measurement_annotations()

    def _save_image_measurement(self, item_id: str, record) -> None:
        """A mark was made (the drawing already saved it)."""
        item = self.experiment.get(str(item_id))
        if item is None or not isinstance(record, dict):
            return
        self.statusBar().showMessage(
            f"Saved {record.get('type', 'measurement')} marking in "
            f"{item.name} metadata."
        )

    # ------------------------------------------------------ drawing tools
    def _drawing_target(self) -> StackDisplayWindow | None:
        """The image window the drawing tools work on: the active one,
        unless it shows a protected backup."""
        window = self._active_stack_display_window
        if window is None:
            return None
        try:
            window.isVisible()
        except RuntimeError:  # closed meanwhile
            return None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.kind == "backup" or item.stack is None:
            return None
        return window

    def _info_cursor_window(self):
        """The window ⌘I works on: the front window when it has an image or
        a graph to read, else the active image window."""
        active = self._front_window()
        if active is not None and hasattr(active, "make_info_cursor"):
            return active
        window = self._active_stack_display_window
        try:
            if window is not None and window.isVisible():
                return window
        except RuntimeError:  # closed meanwhile
            pass
        return None

    def toggle_info_cursor(self) -> None:
        """⌘I: show or hide cursor A and its info bar (Igor's Show Info)
        on the front image or graph window."""
        cursor = info_cursor_for(self._info_cursor_window())
        if cursor is None:
            self.statusBar().showMessage(
                "Show info (⌘I) works on an image or graph window."
            )
            return
        cursor.toggle()

    def _drawing_tools_open_on(self, window) -> bool:
        palette = self.drawing_palette
        return bool(
            palette is not None
            and palette.isVisible()
            and window is not None
            and palette.layer is window.viewer.drawing_layer
        )

    def toggle_drawing_tools(
        self, window: StackDisplayWindow | None = None
    ) -> None:
        """Show or hide the drawing tools (⌘T): text, arrows, shapes,
        scale bars and color wheels on the active image window, or on
        ``window`` (its right-click menu). While open they follow the
        active image window."""
        palette = self.drawing_palette
        if window is None:
            if palette is not None and palette.isVisible():
                palette.close()
                return
            target = self._drawing_target()
        else:
            if self._drawing_tools_open_on(window):
                palette.close()
                return
            item = self.experiment.get(str(window.item_id))
            if item is None or item.kind == "backup":
                QMessageBox.information(
                    self,
                    "Backup is protected",
                    "Make a copy of regular data to draw on it.",
                )
                return
            target = window
        if palette is None:
            palette = DrawingPalette(self)
            # Still visible while it closes: Edit goes off.
            palette.closed.connect(
                lambda: self._sync_marking_edit_button(False)
            )
            self.drawing_palette = palette
        palette.set_layer(
            target.viewer.drawing_layer if target is not None else None,
            target.windowTitle() if target is not None else "",
        )
        if not palette.isVisible():
            palette.adjustSize()
            place_beside(palette, target if target is not None else self)
        palette.show()
        palette.raise_()
        self._sync_marking_edit_button()
        if target is not None:
            self.statusBar().showMessage(
                "Drawing tools: pick a tool and draw on the image. "
                "Done gives the mouse back to the image."
            )

    def _retarget_drawing_palette(self) -> None:
        """While open, the drawing tools follow the active image window."""
        palette = self.drawing_palette
        if palette is None or not palette.isVisible():
            return
        target = self._drawing_target()
        palette.set_layer(
            target.viewer.drawing_layer if target is not None else None,
            target.windowTitle() if target is not None else "",
        )

    def _update_drawing_tools_action(self, action, window) -> None:
        """The image menu's Drawing tools item: checked while open there."""
        action.setCheckable(True)
        action.setChecked(self._drawing_tools_open_on(window))
        show_shortcut_hint(
            action,
            self._effective_command_shortcuts().get("drawing_tools", ""),
        )

    @staticmethod
    def _stack_xy_values(stack: ImageStack) -> tuple[np.ndarray, np.ndarray]:
        coords = stack.data_array.coords
        return np.asarray(coords["x"].values), np.asarray(coords["y"].values)

    @staticmethod
    def _replace_item_attrs(item: ExperimentItem, attrs: dict) -> None:
        """Make ``attrs`` the dataset's metadata, changing its dictionary in
        place: the chunk view of a 4D dataset shares the 4D dataset's own
        (a new dictionary would stay with the view and be lost)."""
        targets = [item.stack.data_array.attrs]
        full = item.full_stack
        if full is not None and full.data_array.attrs is not targets[0]:
            targets.append(full.data_array.attrs)
        for target in targets:
            target.clear()
            target.update(attrs)

    def _save_drawing_state(self, item_id: str, records) -> None:
        """Keep the drawing in the dataset's metadata: the objects under the
        drawing key, the measurement marks under theirs; the saved profiles'
        marks with the saved profiles. The dataset's other windows show the
        change."""
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None or not isinstance(records, list):
            return
        self._store_profile_marks(item.item_id, records)
        records = [
            record for record in records
            if not (isinstance(record, dict) and record.get("kind") == PROFILE_KIND)
        ]
        stack = item.stack
        attrs = with_drawing(
            stack.data_array.attrs,
            records,
            mark_units(stack.axis_units("x"), stack.axis_units("y")),
        )
        self._replace_item_attrs(item, attrs)
        self.experiment.touch(item.item_id)
        for window in self._stack_displays_for_item(item.item_id):
            window.load_drawing()
        self._schedule_drawing_preview()
        self._schedule_modified_marker()

    def _schedule_drawing_preview(self) -> None:
        """The Data Browser's preview and metadata show a drawing change
        once the edits pause: a drag or a held arrow key sends many, and
        the browser keeps its selection."""
        timer = getattr(self, "_drawing_preview_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(150)
            timer.timeout.connect(self._refresh_browser_preview)
            self._drawing_preview_timer = timer
        timer.start()

    def bin_active_image(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        dialog = BinningDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        factors = dialog.factors()
        try:
            result = self._per_chunk(
                item,
                lambda stack: bin_stack(
                    stack,
                    factors,
                    source_name=item.name,
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot bin image", str(exc))
            return
        source_shape = tuple(int(value) for value in item.stack.data.shape)
        target_shape = tuple(int(value) for value in result.data.shape)
        self._record_image_operation(
            result,
            item,
            "image_binning",
            function_name="bin_stack",
            factors={
                "x": factors[2],
                "y": factors[1],
                "z": factors[0],
            },
            source_shape=source_shape,
            target_shape=target_shape,
            trimmed_shape=tuple(
                target_shape[index] * factors[index]
                for index in range(3)
            ),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_px",
            kind="binned image",
        )
        self.statusBar().showMessage(
            f"Binned {item.name} as {saved.name} ({target_shape})."
        )

    def resample_active_image(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        dialog = ResamplingDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        target_shape = dialog.target_shape()
        method = dialog.interpolation_method()
        try:
            result = self._per_chunk(
                item,
                lambda stack: resample_stack(
                    stack,
                    target_shape,
                    method=method,
                    source_name=item.name,
                ),
            )
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot resample image", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "image_resampling",
            function_name="resample_stack",
            interpolation=method,
            source_shape=tuple(
                int(value) for value in item.stack.data.shape
            ),
            target_shape=tuple(int(value) for value in target_shape),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_resampled",
            kind="resampled image",
        )
        self.statusBar().showMessage(
            f"Resampled {item.name} as {saved.name} ({target_shape})."
        )

    def _selected_single_reference_item(
        self,
        *,
        title: str,
        require_image: bool | None = None,
    ) -> ExperimentItem | None:
        selected = [
            self.experiment.get(item_id)
            for item_id in self.workspace.selected_item_ids()
        ]
        items = [item for item in selected if item is not None]
        if len(items) != 1:
            QMessageBox.information(
                self,
                title,
                "Select exactly one reference dataset in the Data Browser.",
            )
            return None
        item = items[0]
        if require_image is True and item.stack is None:
            QMessageBox.warning(
                self,
                title,
                "The selected reference must be an image dataset.",
            )
            return None
        if require_image is False and item.profile is None and item.stack is None:
            QMessageBox.warning(
                self,
                title,
                "The selected reference must be a line/profile dataset.",
            )
            return None
        return item

    def normalize_active_stack_by_image(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title="Normalise by image",
            require_image=True,
        )
        if reference is None:
            return
        assert item.stack is not None
        assert reference.stack is not None
        try:
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_image(stack, reference.stack),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by image", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "normalise_by_image",
            function_name="normalize_stack_by_image",
            reference=source_metadata(
                reference,
                data_browser_path=self.experiment.item_path(
                    reference.item_id
                ),
            ),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_img",
            kind="normalised image stack",
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} as {saved.name}."
        )

    def _line_normalization_values(
        self,
        reference: ExperimentItem,
    ) -> np.ndarray:
        if reference.profile is not None:
            return np.asarray(reference.profile.values, dtype=np.float64)
        if reference.stack is not None:
            data = np.asarray(reference.stack.data, dtype=np.float64)
            squeezed = np.squeeze(data)
            if squeezed.ndim != 1:
                raise ValueError(
                    "Line normalization reference must be a saved profile "
                    "or an image dataset that squeezes to one dimension."
                )
            return squeezed
        raise ValueError("The selected reference has no numeric data.")

    def normalize_active_stack_by_line(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title="Normalise by line",
            require_image=False,
        )
        if reference is None:
            return
        assert item.stack is not None
        try:
            values = self._line_normalization_values(reference)
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_line(stack, values),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by line", str(exc))
            return
        reference_metadata = {
            "item_id": reference.item_id,
            "name": reference.name,
            "data_browser_path": self.experiment.item_path(reference.item_id),
            "kind": reference.kind,
            "points": int(np.asarray(values).size),
        }
        self._record_image_operation(
            result,
            item,
            "normalise_by_line",
            function_name="normalize_stack_by_line",
            reference=reference_metadata,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_line",
            kind="normalised image stack",
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} as {saved.name}."
        )

    def normalize_active_stack_by_stack(self) -> None:
        """Igor athina "Stack with stack": divide the active stack by the
        stack selected in the Data Browser, layer by layer, by one of its
        layers, or by the average of a range of its layers."""
        title = "Normalise by stack"
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title=title,
            require_image=True,
        )
        if reference is None:
            return
        assert item.stack is not None
        assert reference.stack is not None
        text, accepted = QInputDialog.getText(
            self,
            title,
            f"Divide {item.name} by {reference.name} "
            f"({reference.stack.n_images} layer(s)):\n"
            "leave empty for layer by layer,\n"
            "N to use reference layer N,\n"
            "N1-N2 to use the average of layers N1 to N2 (0-based).",
        )
        if not accepted:
            return
        try:
            layers = parse_reference_layers(text, reference.stack.n_images)
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_stack(
                    stack, reference.stack, layers=layers
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by stack", str(exc))
            return
        if layers is None:
            used = "layer by layer"
        elif isinstance(layers, tuple):
            used = f"average of layers {layers[0]}-{layers[1]}"
        else:
            used = f"layer {layers}"
        self._record_image_operation(
            result,
            item,
            "normalise_by_stack",
            function_name="normalize_stack_by_stack",
            reference=source_metadata(
                reference,
                data_browser_path=self.experiment.item_path(
                    reference.item_id
                ),
            ),
            reference_layers=(
                None if layers is None
                else list(layers) if isinstance(layers, tuple)
                else int(layers)
            ),
            mode=used,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_stack",
            kind="normalised image stack",
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} ({used}) as "
            f"{saved.name}."
        )

    def centre_active_histogram(self) -> None:
        """Igor athina "Center image histogram": subtract from every layer
        the centre of a Gaussian fitted to its histogram, in place (Restore
        from backup undoes it). Useful to make XMCD/XMLD images symmetric
        about zero."""
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        # Per chunk index: every chunk of 4D data runs the shown one first.
        by_chunk: dict[int, tuple[list[float], list[int]]] = {}

        def centre(stack: ImageStack) -> ImageStack:
            result, layer_shifts, failed = centre_stack_histograms(stack)
            info = stack.chunk_info
            by_chunk[info.index if info is not None else 0] = (
                layer_shifts, failed
            )
            return result

        try:
            result = self._per_chunk(item, centre, in_place=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot centre histogram", str(exc))
            return
        shifts = [by_chunk[index][0] for index in sorted(by_chunk)]
        unfitted = [by_chunk[index][1] for index in sorted(by_chunk)]
        single = len(shifts) == 1
        self._record_image_operation(
            result,
            item,
            "centre_histogram",
            function_name="centre_stack_histograms",
            method="subtract the centre of a Gaussian fitted to a 256-bin "
            "histogram of each layer",
            shifts=shifts[0] if single else shifts,
            unfitted_layers=unfitted[0] if single else unfitted,
        )
        if not self._ensure_processing_backup(item, display):
            return
        self._replace_active_processed_stack(item, display, result)
        failed = sum(len(layers) for layers in unfitted)
        if single and len(shifts[0]) == 1:
            message = (
                f"Centred the histogram of {item.name}: subtracted "
                f"{shifts[0][0]:.6g}."
            )
        else:
            message = (
                f"Centred the histograms of {item.name} layer by layer "
                "(shifts in the History)."
            )
        if failed:
            message += (
                f" The Gaussian fit failed for {failed} layer(s); those "
                "used their fullest histogram bin (a layer without finite "
                "values stays as it was)."
            )
        self.statusBar().showMessage(message)

    def remove_active_background(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = BackgroundRemovalDialog(
            item.stack,
            self,
            roi_available=display.viewer.has_roi(),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        method = dialog.background_method()
        order = dialog.polynomial_order()
        apply_all = dialog.apply_all_layers()
        use_roi = dialog.use_roi()
        fit_roi_physical = None
        fit_roi_pixel = None
        if use_roi:
            if not display.viewer.has_roi():
                QMessageBox.warning(
                    self,
                    "ROI required",
                    "Draw or enable the rectangular ROI first.",
                )
                return
            fit_roi_physical = display.viewer.get_roi_bounds()
            fit_roi_pixel = item.stack.physical_roi_to_pixel(
                fit_roi_physical
            )
        if (
            method == "drawn_profile"
            and not display.viewer.line_profile_is_defined()
        ):
            self._pending_background_removal = {
                "item_id": item.item_id,
                "order": order,
                "apply_all": apply_all,
                "fit_roi_physical": fit_roi_physical,
                "fit_roi_pixel": fit_roi_pixel,
            }
            self.processing.chk_line_roi.setChecked(True)
            display.raise_()
            display.activateWindow()
            QMessageBox.information(
                self,
                "Draw background line",
                "Draw the background line in the active image window. "
                "Background removal will run when the line is finished.",
            )
            return
        self._apply_background_removal(
            item,
            display,
            method=method,
            order=order,
            apply_all=apply_all,
            fit_roi_physical=fit_roi_physical,
            fit_roi_pixel=fit_roi_pixel,
        )

    def _apply_background_removal(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        *,
        method: str,
        order: int,
        apply_all: bool,
        fit_roi_physical=None,
        fit_roi_pixel=None,
    ) -> None:
        assert item.stack is not None
        line_points = None
        line_details = None
        if method == "drawn_profile":
            if not display.viewer.has_line_profile_roi():
                display.viewer.show_line_profile_roi()
            start_physical, end_physical = (
                display.viewer.get_line_profile_points()
            )
            start_pixel, end_pixel = item.stack.physical_line_to_pixel(
                start_physical,
                end_physical,
            )
            line_points = (start_pixel, end_pixel)
            line_details = line_roi_metadata(
                item,
                start_physical,
                end_physical,
                start_pixel,
                end_pixel,
                1,
            )

        try:
            result = self._per_chunk(
                item,
                lambda stack: remove_background(
                    stack,
                    method=method,
                    order=order,
                    line_points=line_points,
                    apply_all_layers=apply_all,
                    current_index=display.current_index,
                    fit_roi=fit_roi_pixel,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot remove background",
                str(exc),
            )
            return
        if not self._ensure_processing_backup(item, display):
            return
        details = {
            "method": method,
            "polynomial_order": order,
            "apply_to": (
                "all_layers" if apply_all else "current_layer"
            ),
            "current_layer": int(display.current_index),
        }
        if line_details is not None:
            details["line_roi"] = line_details
        if fit_roi_pixel is not None and fit_roi_physical is not None:
            details["fit_roi"] = rectangular_roi_metadata(
                item,
                fit_roi_physical,
                fit_roi_pixel,
            )
        self._record_image_operation(
            result,
            item,
            "remove_background",
            function_name="remove_background",
            **details,
        )
        self._replace_active_processed_stack(item, display, result)
        if method == "drawn_profile":
            display.viewer.clear_line_profile_roi()
            if self._active_stack_display_window is display:
                self.processing.chk_line_roi.blockSignals(True)
                self.processing.chk_line_roi.setChecked(False)
                self.processing.chk_line_roi.blockSignals(False)
        self.statusBar().showMessage(
            f"Removed background from {item.name}; backup retained."
        )

    def flatten_active_background(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = FlattenBackgroundDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        size = dialog.array_size()
        passes = dialog.pass_count()
        method = dialog.flattening_method()
        apply_all = dialog.apply_all_layers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: remove_background_by_flattening(
                    stack,
                    size=size,
                    passes=passes,
                    method=method,
                    apply_all_layers=apply_all,
                    current_index=display.current_index,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot flatten background",
                str(exc),
            )
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "remove_background_by_flattening",
            function_name="remove_background_by_flattening",
            method=method,
            array_size=size,
            passes=passes,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(display.current_index),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Flattened background in {item.name}; backup retained."
        )

    def _analysis_tool_item(self) -> ExperimentItem | None:
        """The dataset an analysis tool opens on: the Data Browser selection
        when the Data Browser is in front, else the front image window's
        dataset; the other one when the first is not an image."""
        selected = self.workspace.selected_item_id()
        active = self.active_window_id
        front = self._front_window()
        order = (
            (selected, active)
            if front is None or front is self
            else (active, selected)
        )
        for item_id in order:
            item = self.experiment.get(item_id or "")
            if item is not None and item.is_image and item.kind != "backup":
                return item
        return None

    def open_spectral_pca(self) -> None:
        """Open spectral analysis on a snapshot of the target stack."""
        item = self._analysis_tool_item()
        if item is None or item.stack.n_images < 2:
            QMessageBox.information(
                self,
                "Select a spectral stack",
                "Click an image window, or select a dataset in the Data "
                "Browser, holding a stack with at least two layers.",
            )
            return
        display = self.stack_display_windows.get(item.item_id)
        mask = geometry = None
        if display is not None:
            geometry = display.viewer.selection_geometry()
            if geometry is not None and geometry.get("type") != "line":
                mask = display.viewer.selection_mask()
        metadata = source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
        metadata["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        window = SpectralPCAWindow(
            item.item_id, item.stack, source_metadata=metadata,
            selection_mask=mask, selection_geometry=geometry, parent=self,
        )
        window.save_requested.connect(self._save_spectral_pca_results)
        window.closed.connect(self._remove_spectral_pca_window)
        self.spectral_pca_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_spectral_pca_window(self, window) -> None:
        if window in self.spectral_pca_windows:
            self.spectral_pca_windows.remove(window)

    def _save_spectral_pca_results(self, source_id, outputs) -> None:
        source = self.experiment.get(source_id)
        if source is None or not source.is_image:
            QMessageBox.warning(self, "Source unavailable",
                                "The source is no longer in this experiment. Results were not saved.")
            return
        if not outputs:
            return
        name = self._unique_child_folder_name(source.parent_id, f"{source.name} PCA")
        folder = self.experiment.create_folder(name, parent_id=source.parent_id)
        saved = None
        for name, array in outputs.items():
            if array.ndim == 1:
                saved = self.experiment.add_profile(array, name=name, kind="spectral_pca", parent_id=folder.folder_id)
            else:
                saved = self.experiment.add_stack(ImageStack.from_xarray(array, name=name),
                                                   name=name, kind="spectral_pca", parent_id=folder.folder_id,
                                                   derived=True)
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("spectral_pca")
        self.statusBar().showMessage(f"Saved {len(outputs)} PCA datasets in {folder.name}.")

    def open_pca_background(self) -> None:
        """Open interactive PCA background modelling for the target stack."""
        item = self._analysis_tool_item()
        if item is None:
            QMessageBox.information(
                self,
                "Select an image stack",
                "Click an image window, or select an image stack in the Data "
                "Browser, first.",
            )
            return
        display = self.stack_display_windows.get(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        try:
            window = PCABackgroundWindow(
                item.item_id,
                item.stack,
                initial_layer=initial_layer,
                parent=self,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            QMessageBox.warning(
                self,
                "Cannot calculate PCA",
                str(exc),
            )
            return
        window.save_requested.connect(self._save_pca_background_result)
        window.closed.connect(self._remove_pca_background_window)
        self.pca_background_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_pca_background_window(self, window) -> None:
        if window in self.pca_background_windows:
            self.pca_background_windows.remove(window)

    def _save_pca_background_result(
        self,
        source_id: str,
        result_type: str,
        result,
        parameters,
    ) -> None:
        """Save a PCA background or corrected stack with provenance."""
        source = self.experiment.get(str(source_id))
        if (
            source is None
            or source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(parameters, dict)
        ):
            return
        output = (
            "background_model"
            if str(result_type) == "background"
            else "background_corrected"
        )
        self._record_image_operation(
            result,
            source,
            "robust_pca_background_extraction",
            function_name="robust_pca_decompose",
            output=output,
            **parameters,
        )
        if output == "background_model":
            name = f"{source.name}_rpca_background"
            kind = "RPCA low-rank background"
        else:
            name = f"{source.name}_rpca_foreground"
            kind = "RPCA sparse foreground"
        saved = self.experiment.add_stack(
            result,
            name=name,
            kind=kind,
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved {kind.lower()} as {saved.name}."
        )

    def open_particle_analysis(self) -> None:
        """Open robust particle analysis for the target image dataset."""
        item = self._analysis_tool_item()
        if item is None:
            QMessageBox.information(
                self,
                "Select an image",
                "Click an image window, or select an image dataset in the "
                "Data Browser, first.",
            )
            return
        display = self.stack_display_windows.get(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        window = ParticleAnalysisWindow(
            item.item_id,
            item.stack,
            initial_layer=initial_layer,
            parent=self,
        )
        window.save_requested.connect(self._save_particle_analysis)
        window.closed.connect(self._remove_particle_analysis_window)
        self.particle_analysis_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_particle_analysis_window(self, window) -> None:
        if window in self.particle_analysis_windows:
            self.particle_analysis_windows.remove(window)

    def _save_particle_analysis(
        self,
        source_id: str,
        result,
        metadata,
    ) -> None:
        """Save a particle label map and calibrated table with provenance."""
        source = self.experiment.get(str(source_id))
        if (
            source is None
            or source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(metadata, dict)
        ):
            return
        attrs = dict(result.data_array.attrs)
        attrs[PARTICLE_ANALYSIS_METADATA_KEY] = metadata
        result.data_array.attrs = attrs
        parameters = metadata.get("parameters", {})
        self._record_image_operation(
            result,
            source,
            "particle_analysis",
            function_name="analyze_particles",
            source_layer=int(metadata.get("source_layer", 0)),
            particle_count=len(metadata.get("measurements", [])),
            parameters=parameters,
            axis_units=metadata.get("axis_units", {}),
        )
        saved = self.experiment.add_stack(
            result,
            name=f"{source.name}_particles",
            kind="particle label map",
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved {len(metadata.get('measurements', []))} particle(s) "
            f"as {saved.name}."
        )

    def filter_active_image(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ImageFilterDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.filter_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        sigma = dialog.sigma()
        apply_all = dialog.apply_all_layers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: apply_image_filter(
                    stack,
                    method=method,
                    size=size,
                    passes=passes,
                    sigma=sigma,
                    apply_all_layers=apply_all,
                    current_index=display.current_index,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot filter image", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "apply_image_filter",
            function_name="apply_image_filter",
            method=method,
            matrix_size=size,
            passes=passes,
            sigma=sigma,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(display.current_index),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} filter to {item.name}; backup retained."
        )

    def threshold_active_image(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ThresholdDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.threshold_method()
        threshold = dialog.threshold_value()
        polarity = dialog.polarity()
        output = dialog.output_mode()
        apply_all = dialog.apply_all_layers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: threshold_image_stack(
                    stack,
                    method=method,
                    threshold=threshold,
                    polarity=polarity,
                    output=output,
                    apply_all_layers=apply_all,
                    current_index=display.current_index,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot threshold image", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "threshold_image",
            function_name="threshold_image_stack",
            method=method,
            threshold=threshold,
            polarity=polarity,
            output=output,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(display.current_index),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} threshold to {item.name}; backup retained."
        )

    def open_fft_filter(self) -> None:
        """Open the FFT mask editor for the selected Data Browser image."""
        item_id = self.workspace.selected_item_id()
        item = self.experiment.get(item_id or "")
        if item is None or not item.is_image or item.kind == "backup":
            QMessageBox.information(
                self,
                "Select an image",
                "Select an image dataset in the Data Browser first.",
            )
            return
        display = self.stack_display_windows.get(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        window = FFTFilterWindow(
            item.item_id,
            item.stack,
            initial_layer=initial_layer,
            parent=self,
        )
        window.save_requested.connect(self._save_fft_filtered_image)
        window.closed.connect(self._remove_fft_filter_window)
        self.fft_filter_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def open_image_rotation(self) -> None:
        """Igor athina "Image rotation": rotate the active image or stack by
        any angle in a window with a live preview."""
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        existing = self.image_rotation_windows.get(item.item_id)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        levels = colormap = None
        try:
            levels = tuple(float(v) for v in display.viewer.hist.getLevels())
            colormap = display.viewer.hist.gradient.colorMap()
        except Exception:  # the preview falls back to its own contrast
            logger.debug("Rotation preview without the window's colours", exc_info=True)
        window = ImageRotationWindow(
            item.item_id,
            item.stack,
            name=item.name,
            initial_layer=display.current_index,
            levels=levels,
            colormap=colormap,
            stack_provider=lambda item_id=item.item_id: self._current_stack_of(
                item_id
            ),
            parent=self,
        )
        window.save_copy_requested.connect(self._save_rotated_copy)
        window.overwrite_requested.connect(self._overwrite_with_rotation)
        window.closed.connect(self._remove_image_rotation_window)
        self.image_rotation_windows[item.item_id] = window
        place_beside(window, display)
        window.show()
        window.raise_()
        window.activateWindow()

    def _current_stack_of(self, item_id: str) -> ImageStack | None:
        item = self.experiment.get(str(item_id))
        return item.stack if item is not None else None

    def _remove_image_rotation_window(self, window) -> None:
        for key, value in list(self.image_rotation_windows.items()):
            if value is window:
                del self.image_rotation_windows[key]

    def _rotated_stack(
        self,
        item: ExperimentItem,
        angle: float,
        flip_y: bool,
        *,
        in_place: bool,
    ) -> ImageStack | None:
        # A copy of 4D data rotates the chunk shown (or every chunk with
        # "All chunks"); overwriting rotates every chunk, as all chunks
        # share one size.
        try:
            result = self._per_chunk(
                item,
                lambda stack: rotate_stack(stack, angle, flip_y=flip_y),
                in_place=in_place,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rotate image", str(exc))
            return None
        self._record_image_operation(
            result,
            item,
            "rotate_image",
            function_name="rotate_stack",
            angle_degrees_counterclockwise=float(angle),
            vertical_flip=bool(flip_y),
            interpolation="linear",
            outside_value="NaN",
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
        )
        return result

    def _save_rotated_copy(self, item_id: str, angle: float, flip_y: bool) -> None:
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None:
            QMessageBox.information(
                self, "Rotate image", "The dataset is no longer in the experiment."
            )
            return
        result = self._rotated_stack(item, angle, flip_y, in_place=False)
        if result is None:
            return
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_rot",
            kind="rotated image",
        )
        self.display_experiment_item(saved.item_id)
        flip = ", y flipped" if flip_y else ""
        self.statusBar().showMessage(
            f"Saved {item.name} rotated by {angle:g}°{flip} as {saved.name}."
        )

    def _overwrite_with_rotation(self, item_id: str, angle: float, flip_y: bool) -> None:
        item = self.experiment.get(str(item_id))
        display = self.stack_display_windows.get(str(item_id))
        if item is None or item.stack is None or display is None:
            QMessageBox.information(
                self,
                "Rotate image",
                "Open the dataset's image window to overwrite it; Save copy "
                "works without it.",
            )
            return
        if angle == 0.0 and not flip_y:
            self.statusBar().showMessage("Rotate image: 0° and no flip; nothing changed.")
            return
        answer = QMessageBox.question(
            self,
            "Overwrite with the rotated image?",
            f"Replace {item.name} with the rotated data? Restore from backup "
            "undoes it.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        result = self._rotated_stack(item, angle, flip_y, in_place=True)
        if result is None or not self._ensure_processing_backup(item, display):
            return
        self._replace_active_processed_stack(item, display, result)
        updated = self.experiment.get(item.item_id)
        window = self.image_rotation_windows.get(item.item_id)
        if window is not None and updated is not None and updated.stack is not None:
            window.set_stack(updated.stack, updated.name)
        flip = ", y flipped" if flip_y else ""
        self.statusBar().showMessage(
            f"Rotated {item.name} by {angle:g}°{flip}; backup retained."
        )

    def _remove_fft_filter_window(self, window) -> None:
        if window in self.fft_filter_windows:
            self.fft_filter_windows.remove(window)

    def _save_fft_filtered_image(
        self,
        source_id: str,
        result,
        details,
    ) -> None:
        """Save an FFT reconstruction with source and mask provenance."""
        source = self.experiment.get(str(source_id))
        if (
            source is None
            or source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(details, dict)
        ):
            return
        self._record_image_operation(
            result,
            source,
            "fft_filtering",
            function_name="fft_filter_image",
            **details,
        )
        result.name = f"{source.name}_fft"
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="FFT filtered image",
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved FFT-filtered image as {saved.name}."
        )

    def detect_active_edges(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = EdgeDetectionDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.edge_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        low, high = dialog.thresholds()
        apply_all = dialog.apply_all_layers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: detect_image_edges(
                    stack,
                    method=method,
                    size=size,
                    passes=passes,
                    threshold_low=low,
                    threshold_high=high,
                    apply_all_layers=apply_all,
                    current_index=display.current_index,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot detect edges", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "detect_image_edges",
            function_name="detect_image_edges",
            method=method,
            matrix_size=size,
            passes=passes,
            thresholds={"low": low, "high": high},
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(display.current_index),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} edge detection to {item.name}; "
            "backup retained."
        )

    def insert_selected_images(self) -> None:
        self._add_selected_images_to_active(append=False)

    def append_selected_images(self) -> None:
        self._add_selected_images_to_active(append=True)

    def _add_selected_images_to_active(self, *, append: bool) -> None:
        context = self._active_context()
        if context is None:
            return
        target, display = context
        assert target.stack is not None
        if target.is_4d:
            QMessageBox.information(
                self,
                "Add images",
                f"{target.name} is 4D data: images cannot be added to its "
                "chunks. Extract a chunk first (Image ▸ Chunks).",
            )
            return
        selected = []
        for item_id in self.workspace.selected_item_ids():
            if item_id == target.item_id:
                continue
            candidate = self.experiment.get(item_id)
            if candidate is not None and candidate.is_image:
                selected.append(candidate)
        if not selected:
            QMessageBox.information(
                self,
                "No images selected",
                "Select one or more image datasets in the Data Browser.",
            )
            return
        insertion_index = (
            target.stack.n_images if append else int(display.current_index)
        )
        target_labels, target_sources = self.experiment.layer_provenance(
            target.item_id
        )
        added_labels: list[str] = []
        added_sources: list[dict] = []
        additions: list[ImageStack] = []
        for candidate in selected:
            assert candidate.stack is not None
            labels, sources = self.experiment.layer_provenance(
                candidate.item_id
            )
            additions.append(candidate.stack)
            added_labels.extend(labels)
            added_sources.extend(sources)
        combined_labels = [
            *target_labels[:insertion_index],
            *added_labels,
            *target_labels[insertion_index:],
        ]
        combined_sources = [
            *target_sources[:insertion_index],
            *added_sources,
            *target_sources[insertion_index:],
        ]
        try:
            result = insert_stack_data(
                target.stack,
                additions,
                index=insertion_index,
                stacked_images=combined_labels,
                stacked_sources=combined_sources,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot edit stack", str(exc))
            return
        operation = "append_images" if append else "insert_images"
        self._record_image_operation(
            result,
            target,
            operation,
            function_name="insert_stack_data",
            insertion_index=insertion_index,
            inserted_item_ids=[
                candidate.item_id for candidate in selected
            ],
            inserted_names=added_labels,
        )
        self._replace_active_processed_stack(target, display, result)
        self.statusBar().showMessage(
            f"{'Appended' if append else 'Inserted'} "
            f"{len(added_labels)} layer(s) in {target.name}."
        )

    def unpack_active_stack_to_sources(self) -> None:
        context = self._active_context()
        if context is None:
            return
        stack_item, _ = context
        assert stack_item.stack is not None
        try:
            assignments = self._validated_unpack_assignments(stack_item)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot unpack to source", str(exc))
            return
        answer = QMessageBox.question(
            self,
            "Unpack to source",
            (
                f"Overwrite {len(assignments)} source dataset(s) using "
                f"{stack_item.stack.n_images} layer(s) from "
                f"'{stack_item.name}'?\n\n"
                "This operation does not create backups and cannot be undone."
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for target_id, layer_assignments in assignments.items():
            target = self.experiment.get(target_id)
            assert target is not None and target.stack is not None
            dtype = np.result_type(
                target.stack.data.dtype,
                stack_item.stack.data.dtype,
            )
            data = np.asarray(target.stack.data, dtype=dtype).copy()
            for source_layer, target_layer in layer_assignments:
                data[target_layer] = stack_item.stack.data[source_layer]
            result = target.stack.copy(deep=True)
            result.data[...] = data
            self._record_image_operation(
                result,
                stack_item,
                "unpack_to_source",
                function_name="unpack_to_source",
                target_item_id=target.item_id,
                layer_mapping=[
                    {
                        "stack_layer": source_layer,
                        "target_layer": target_layer,
                    }
                    for source_layer, target_layer in layer_assignments
                ],
            )
            updated = self.experiment.update_stack(
                target.item_id,
                result,
                update_name=False,
            )
            updated.kind = "processed"
            window = self.stack_display_windows.get(updated.item_id)
            if window is not None:
                window.set_stack(updated.stack, updated.name)
        self._refresh_browser(select_id=stack_item.item_id)
        self._sync_processing_target()
        self.statusBar().showMessage(
            f"Unpacked {stack_item.stack.n_images} layer(s) to "
            f"{len(assignments)} source dataset(s)."
        )

    def _validated_unpack_assignments(
        self,
        stack_item: ExperimentItem,
    ) -> dict[str, list[tuple[int, int]]]:
        assert stack_item.stack is not None
        attrs = stack_item.stack.data_array.attrs
        labels = attrs.get(STACKED_IMAGES_METADATA_KEY)
        if not isinstance(labels, (list, tuple)):
            raise ValueError("StackedImages metadata is missing.")
        labels = list(labels)
        if len(labels) != stack_item.stack.n_images:
            raise ValueError(
                "StackedImages count does not match the number of layers."
            )
        sources = attrs.get(STACKED_IMAGE_SOURCES_METADATA_KEY)
        if not (
            isinstance(sources, (list, tuple))
            and len(sources) == stack_item.stack.n_images
            and all(isinstance(entry, dict) for entry in sources)
        ):
            sources = self._resolve_legacy_unpack_sources(
                stack_item,
                labels,
            )

        assignments: dict[str, list[tuple[int, int]]] = {}
        used_targets: set[tuple[str, int]] = set()
        for stack_layer, (label, source) in enumerate(
            zip(labels, sources)
        ):
            item_id = str(source.get("source_item_id", ""))
            target = self.experiment.get(item_id)
            if target is None or not target.is_image:
                raise ValueError(
                    f"Layer {stack_layer} source '{label}' was not found."
                )
            if target.item_id == stack_item.item_id:
                raise ValueError(
                    "A stack cannot unpack a layer back into itself."
                )
            assert target.stack is not None
            target_layer = int(source.get("source_layer", 0))
            if target_layer < 0 or target_layer >= target.stack.n_images:
                raise ValueError(
                    f"Layer {stack_layer} refers to an invalid source layer "
                    f"in '{target.name}'."
                )
            target_key = (target.item_id, target_layer)
            if target_key in used_targets:
                raise ValueError(
                    f"More than one stack layer points to "
                    f"'{target.name}' layer {target_layer}."
                )
            used_targets.add(target_key)
            if target.stack.shape2d != stack_item.stack.shape2d:
                raise ValueError(
                    f"Source '{target.name}' has incompatible lateral "
                    "dimensions."
                )
            for axis in ("x", "y"):
                if not np.allclose(
                    getattr(target.stack, f"{axis}_coords"),
                    getattr(stack_item.stack, f"{axis}_coords"),
                    rtol=1e-9,
                    atol=1e-12,
                ):
                    raise ValueError(
                        f"Source '{target.name}' has incompatible {axis}-axis "
                        "coordinates."
                    )
            assignments.setdefault(target.item_id, []).append(
                (stack_layer, target_layer)
            )
        return assignments

    def _resolve_legacy_unpack_sources(
        self,
        stack_item: ExperimentItem,
        labels: list,
    ) -> list[dict]:
        sources = []
        for layer, label in enumerate(labels):
            matches = [
                item
                for item in self.experiment.items()
                if item.item_id != stack_item.item_id
                and item.is_image
                and item.name == str(label)
                and item.stack.n_images == 1
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Layer {layer} source name '{label}' does not resolve "
                    "to exactly one single-image dataset."
                )
            sources.append(
                {
                    "source_item_id": matches[0].item_id,
                    "source_layer": 0,
                }
            )
        return sources

    def _ensure_processing_backup(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
    ) -> bool:
        if item.item_id in self._interactive_xmcd_items:
            self.processing.set_active_target(
                item,
                display.current_index,
                interactive_preview=True,
            )
            return True
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            try:
                self.experiment.create_backup(item.item_id)
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Cannot create processing backup",
                    str(exc),
                )
                return False
            self._refresh_browser(select_id=item.item_id)
        self.processing.set_active_target(
            item,
            display.current_index,
            backup_available=True,
        )
        return True

    # ------------------------------------------------------------ 4D chunks
    def _per_chunk(
        self,
        item: ExperimentItem,
        operation: Callable[[ImageStack], ImageStack],
        *,
        in_place: bool = False,
        all_chunks: bool | None = None,
    ) -> ImageStack:
        """Run a 3D image operation on a dataset.

        3D data go to ``operation`` as they are. For 4D data it gets the
        current chunk, or every chunk (a 4D result) when the dataset's "All
        chunks" switch is on or ``all_chunks`` says so. A result of another
        size cannot replace one chunk in place (all chunks share one size),
        so such an in-place operation runs on every chunk. Cancelling the
        progress dialog raises :class:`ChunkRunCancelled` (a ValueError).
        """
        full = item.full_stack
        if full is None or not full.is_4d:
            return operation(item.stack)
        every = item.all_chunks if all_chunks is None else bool(all_chunks)
        first = None
        if not every:
            result = operation(item.stack)
            if not in_place or result.data.shape == item.stack.data.shape:
                return result
            first = result
        return self._map_chunks_with_progress(
            full, operation, primary=item.current_chunk, first=first
        )

    def _map_chunks_with_progress(
        self,
        full: ImageStack,
        operation: Callable[[ImageStack], ImageStack],
        *,
        primary: int = 0,
        first: ImageStack | None = None,
    ) -> ImageStack:
        """``full.map_chunks`` with a progress dialog that can cancel."""
        total = full.n_chunks
        dialog = QProgressDialog(
            f"Processing {total} chunks of {full.name}…",
            "Cancel",
            0,
            total,
            self,
        )
        dialog.setWindowTitle("All chunks")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(400)
        dialog.setValue(0)

        def progress(done: int, count: int) -> None:
            dialog.setValue(done)
            QApplication.processEvents()
            if dialog.wasCanceled():
                raise ChunkRunCancelled(
                    f"Cancelled after {done} of {count} chunks; "
                    f"{full.name} is unchanged."
                )

        def run(chunk: ImageStack) -> ImageStack:
            if first is not None and chunk.chunk_info is not None and chunk.chunk_info.index == primary:
                return first
            return operation(chunk)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return full.map_chunks(run, primary=primary, progress=progress)
        finally:
            QApplication.restoreOverrideCursor()
            dialog.close()
            dialog.deleteLater()

    def _replace_active_processed_stack(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        result: ImageStack,
        *,
        whole: bool = False,
    ) -> None:
        """Store a processing result; ``whole`` replaces a 4D dataset with
        ``result`` (whatever its dimensions) instead of one chunk."""
        if item.item_id in self._interactive_xmcd_items:
            item.stack = result
            display.set_stack(result, item.name)
            self.processing.set_active_target(
                item,
                display.current_index,
                interactive_preview=True,
            )
            return
        updated = self.experiment.update_stack(
            item.item_id,
            result,
            update_name=False,
            whole=whole,
        )
        updated.kind = "processed"
        display.set_stack(updated.stack, updated.name)
        for other in self._stack_displays_for_item(updated.item_id):
            if other is not display:
                other.set_stack(updated.stack, updated.name)
        self._refresh_browser(select_id=updated.item_id)
        self._sync_processing_target()

    def remove_active_images(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Remove image(s)",
            (
                "Enter a count, or 0-based layers/ranges such as "
                "0,3,5-8 (layer indices are 0-based):"
            ),
        )
        if not accepted:
            return
        try:
            indices = parse_remove_selection(
                value,
                current_index=display.current_index,
                n_images=item.stack.n_images,
            )
            labels = layer_labels(item.stack, source_name=item.name)
            removed_names = [labels[index] for index in indices]
            result = self._per_chunk(
                item,
                lambda stack: remove_stack_layers(
                    stack,
                    indices,
                    source_name=item.name,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot remove image(s)", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "remove_images",
            function_name="remove_stack_layers",
            removed_layers=list(indices),
            removed_layer_names=removed_names,
        )
        item = self.experiment.update_stack(
            item.item_id,
            result,
            update_name=False,
        )
        item.kind = "processed"
        display.set_stack(item.stack, item.name)
        self._refresh_browser(select_id=item.item_id)
        self._sync_processing_target()
        self.statusBar().showMessage(
            f"Removed {len(indices)} layer(s) from {item.name}."
        )

    def extract_active_images(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Extract image range",
            "Enter 0-based layers/ranges such as 0,3,5-8:",
        )
        if not accepted:
            return
        try:
            indices = parse_layer_selection(value, item.stack.n_images)
            labels = layer_labels(item.stack, source_name=item.name)
            result = self._per_chunk(
                item,
                lambda stack: select_stack_layers(
                    stack,
                    indices,
                    source_name=item.name,
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot extract images", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "extract_images",
            function_name="select_stack_layers",
            source_layers=list(indices),
            source_layer_names=[labels[index] for index in indices],
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_stck",
            kind="extracted stack",
        )
        self.statusBar().showMessage(
            f"Extracted {len(indices)} layer(s) as {saved.name}."
        )

    def save_active_layer(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        index = max(
            0,
            min(int(display.current_index), item.stack.n_images - 1),
        )
        try:
            labels = layer_labels(item.stack, source_name=item.name)
            result = select_stack_layers(
                item.stack,
                [index],
                source_name=item.name,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save layer", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "save_layer",
            function_name="select_stack_layers",
            source_layers=[index],
            source_layer_names=[labels[index]],
        )
        result.name = f"{item.name}_layer_{index}"
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="saved layer",
            derived=True,
            parent_id=item.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("save_layer")
        self.statusBar().showMessage(
            f"Saved layer {index} from {item.name} as {saved.name}."
        )

    def _unique_child_folder_name(self, parent_id: str, base_name: str) -> str:
        existing = {
            folder.name.casefold()
            for folder in self.experiment.folders(parent_id)
        }
        candidate = str(base_name).strip() or "folder"
        if candidate.casefold() not in existing:
            return candidate
        index = 0
        while True:
            candidate = f"{base_name}_{index}"
            if candidate.casefold() not in existing:
                return candidate
            index += 1

    def extract_active_images_to_folder(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Extract images to folder",
            "Enter 0-based layers/ranges such as 0,3,5-8:",
        )
        if not accepted:
            return
        try:
            indices = parse_layer_selection(value, item.stack.n_images)
            labels = layer_labels(item.stack, source_name=item.name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot extract images", str(exc))
            return
        folder_name = self._unique_child_folder_name(
            item.parent_id,
            f"{item.name}_extract",
        )
        folder = self.experiment.create_folder(
            folder_name,
            parent_id=item.parent_id,
        )
        saved_items = []
        for index in indices:
            try:
                result = select_stack_layers(
                    item.stack,
                    [index],
                    source_name=item.name,
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Cannot extract images", str(exc))
                return
            self._record_image_operation(
                result,
                item,
                "extract_image_to_folder",
                function_name="select_stack_layers",
                source_layers=[index],
                source_layer_names=[labels[index]],
                extract_folder=folder.name,
            )
            result.name = f"{item.name}_extract_{index}"
            saved_items.append(
                self.experiment.add_stack(
                    result,
                    name=result.name,
                    kind="extracted image",
                    derived=True,
                    parent_id=folder.folder_id,
                )
            )
        select_id = saved_items[0].item_id if saved_items else folder.folder_id
        self._refresh_browser(select_id=select_id)
        self._mark_experiment_dirty("extract_images_to_folder")
        self.statusBar().showMessage(
            f"Extracted {len(saved_items)} layer(s) to {folder.name}."
        )

    def partition_active_stack(self) -> None:
        self._partition_active_region(current_layer_only=False)

    def partition_active_image(self) -> None:
        self._partition_active_region(current_layer_only=True)

    def _partition_active_region(self, *, current_layer_only: bool) -> None:
        """Partition wave / Partition layer: the marquee, else the ROI."""
        context = self._active_context()
        if context is None:
            return
        item, display = context
        viewer = display.viewer
        rect = viewer.marquee.marquee() or viewer.roi_rect()
        if rect is None:
            QMessageBox.information(
                self,
                "Region required",
                "Draw a marquee on the image (or a rectangle ROI) first.",
            )
            return
        layer = int(display.current_index) if current_layer_only else None
        self._partition_region(
            item.item_id,
            rect,
            layer=layer,
            suffix=f"_PART_L{layer}" if layer is not None else "_PART",
            operation=(
                "partition_layer" if current_layer_only else "partition_wave"
            ),
        )

    def _record_image_operation(
        self,
        stack: ImageStack,
        source_item: ExperimentItem,
        operation: str,
        **details,
    ) -> None:
        function_name = str(details.pop("function_name", operation))
        source_record = details.pop("source_record", None)
        attrs = append_operation_name(
            dict(stack.data_array.attrs),
            function_name,
        )
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        history = list(history)
        history.append(
            {
                "operation": str(operation),
                "function": function_name,
                "source": deepcopy(source_record) if source_record is not None else source_metadata(
                    source_item,
                    data_browser_path=self.experiment.item_path(
                        source_item.item_id
                    ),
                ),
                **details,
            }
        )
        if source_item.is_4d:
            # Which chunks of the 4D source the operation used.
            history[-1].setdefault(
                "chunks",
                "all" if stack.is_4d else [int(source_item.current_chunk)],
            )
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = history
        stack.data_array.attrs = attrs

    def calculate_selected_xmcd(self) -> None:
        """Calculate XMC(L)D from a browser pair or the front two-layer stack.

        Two datasets selected in the Data Browser take priority. Otherwise
        the front graph is used when it is a two-layer stack (w1 = layer 0,
        w2 = layer 1).
        """
        if len(self.workspace.selected_item_ids()) != 2:
            if self._calculate_active_two_layer_xmcd():
                return
            QMessageBox.information(
                self,
                "Calculate XMC(L)D",
                "Bring a graph of a two-layer stack to the front, or select "
                "exactly two image datasets of the same size in the Data "
                "Browser.",
            )
            return
        sources = self._select_xmcd_sources(interactive=False)
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        result_name = (
            "xmcd3d"
            if w1_item.stack.n_images > 1
            else "xmcd"
        )
        result = calculate_xmcd_stack(
            w1_item.stack,
            w2_item.stack,
            name=result_name,
        )
        self._record_xmcd_operation(
            result,
            operation="xmcd",
            function_name="calculate_xmcd_stack",
            w1_source=self._xmcd_source_metadata(w1_item),
            w2_source=self._xmcd_source_metadata(w2_item),
            formula="(w1-w2)/(w1+w2)",
            factor=1.0,
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
        )
        self.statusBar().showMessage(
            f"Calculated XMCD as {saved.name}."
        )

    def _calculate_active_two_layer_xmcd(self) -> bool:
        """Calculate XMCD from layers 0 (w1) and 1 (w2) of the top graph.

        Returns False, without a message, when the top graph is not a
        two-layer image stack, so the caller can fall back to the two
        datasets selected in the Data Browser.
        """
        context = self._active_context(show_message=False)
        if context is None:
            return False
        source, _window = context
        if source.stack is None or source.stack.n_images != 2:
            return False
        result_name = f"{source.name}_xmcd"
        result = self._per_chunk(
            source,
            lambda stack: calculate_averaged_xmcd(
                stack,
                [0],
                [1],
                name=result_name,
            ),
        )
        self._record_image_operation(
            result,
            source,
            "two_layer_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(w1-w2)/(w1+w2)",
            w1=self._xmcd_layer_details(source.stack, [0]),
            w2=self._xmcd_layer_details(source.stack, [1]),
            source_layer_count=source.stack.n_images,
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
        )
        self.statusBar().showMessage(
            f"Calculated XMCD of {source.name} (layer 0 - layer 1) "
            f"as {saved.name}."
        )
        return True

    def segment_active_domains(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = DomainSegmentationDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.threshold_method()
        mode = dialog.segmentation_mode()
        threshold = dialog.threshold_value()
        sigma = dialog.smoothing_sigma()
        min_size = dialog.minimum_size()
        fill_holes = dialog.fill_holes()
        apply_all = dialog.apply_all_layers()
        try:
            result = segment_domains(
                item.stack,
                method=method,
                mode=mode,
                manual_threshold=threshold,
                smoothing_sigma=sigma,
                min_size=min_size,
                fill_holes=fill_holes,
                apply_all_layers=apply_all,
                current_index=display.current_index,
                name=f"{item.name}_domains",
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot segment domains", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "domain_segmentation",
            function_name="segment_domains",
            method=method,
            mode=mode,
            manual_threshold=float(threshold),
            smoothing_sigma=float(sigma),
            min_size=int(min_size),
            fill_holes=bool(fill_holes),
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(display.current_index),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_domains",
            kind="domain segmentation",
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved domain segmentation as {saved.name}."
        )

    def make_domain_polar_plot(self) -> None:
        items = [item for item in self.experiment.items() if item.is_image]
        if len(items) < 2:
            QMessageBox.information(
                self,
                "Two image datasets required",
                "Load at least two image datasets: one angle map and one "
                "radius map.",
            )
            return
        selected_ids = []
        for item_id in self.workspace.selected_item_ids():
            selected = self.experiment.get(item_id)
            if selected is not None and selected.is_image:
                selected_ids.append(item_id)
        dialog = DomainPolarDialog(items, selected_ids[:2], self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        angle_item = self.experiment.get(settings["angle_item_id"])
        radius_item = self.experiment.get(settings["radius_item_id"])
        if (
            angle_item is None
            or radius_item is None
            or angle_item.stack is None
            or radius_item.stack is None
        ):
            return
        if angle_item.item_id == radius_item.item_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "The polar-angle and radius datasets must be different.",
            )
            return
        if angle_item.stack.data.shape != radius_item.stack.data.shape:
            QMessageBox.warning(
                self,
                "Dimensions do not match",
                "The polar-angle and radius datasets must have exactly the "
                "same dimensions.",
            )
            return
        try:
            profile = build_domain_polar_profile(
                angle_item.stack.data,
                radius_item.stack.data,
                periodicity=settings["periodicity"],
                bins=settings["bins"],
                statistic=settings["statistic"],
                angle_unit=settings["angle_unit"],
                absolute_radius=settings["absolute_radius"],
                normalize=settings["normalize"],
                smoothing=settings["smoothing"],
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot make polar plot", str(exc))
            return
        window = DomainPolarPlotWindow(
            profile,
            settings,
            angle_item.name,
            radius_item.name,
            self,
        )
        window.closed.connect(self._remove_domain_polar_window)
        self.domain_polar_windows.append(window)
        window.show()
        window.raise_()
        window.activateWindow()

    def _angle_histogram_target(self) -> StackDisplayWindow | None:
        """The image window the angle histogram counts: the active one."""
        window = self._active_stack_display_window
        if window is None:
            return None
        try:
            window.isVisible()
        except RuntimeError:  # closed meanwhile
            return None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.stack is None:
            return None
        return window

    def show_angle_histogram(self) -> None:
        """Show the angle histogram: pixels per angle of the active image
        as a rose plot, following the active image window."""
        window = self.angle_histogram_window
        if window is None:
            window = AngleHistogramWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                item_for=lambda item_id: self.experiment.get(item_id),
                image_items=lambda: [
                    item for item in self.experiment.items() if item.is_image
                ],
                selected_items=lambda: [
                    item
                    for item in (
                        self.experiment.get(item_id)
                        for item_id in self.workspace.selected_item_ids()
                    )
                    if item is not None and item.is_image
                ],
                save_profile=lambda profile, name: self._save_line_analysis(
                    profile, name=name, kind="angle histogram"
                ),
                item_path=lambda item: self.experiment.item_path(item.item_id),
            )
            self.angle_histogram_window = window
        target = self._angle_histogram_target()
        window.set_target(target)
        if not window.isVisible():
            place_beside(window, target if target is not None else self)
        window.show()
        window.raise_()

    def _rgb_composite_layer(self, item) -> int:
        """The layer the image window of ``item`` shows (0 if none)."""
        window = self.stack_display_windows.get(str(item.item_id))
        if window is None:
            return 0
        try:
            return int(window.current_index)
        except (RuntimeError, AttributeError):  # closed meanwhile
            return 0

    def show_rgb_composite(self, item_ids=None) -> None:
        """Show the RGB composite window with the maps selected in the Data
        Browser: up to three images, the layers of one stack, or a saved
        composite or class map as it was made."""
        if not isinstance(item_ids, (list, tuple)):  # a button or command
            item_ids = self.workspace.selected_item_ids()
        items = [
            item
            for item in (self.experiment.get(str(item_id)) for item_id in item_ids)
            if item is not None
            and item.is_image
            and item.stack is not None
            and not item.is_4d
        ]
        window = self.rgb_composite_window
        if window is None:
            window = RGBCompositeWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                image_items=lambda: [
                    item for item in self.experiment.items() if item.is_image
                ],
                item_for=lambda item_id: self.experiment.get(item_id),
                layer_for=self._rgb_composite_layer,
                save_stack=lambda stack, kind: self._save_analysis_stack(
                    stack, kind=kind
                ),
                item_path=lambda item: self.experiment.item_path(item.item_id),
            )
            self.rgb_composite_window = window
        if len(items) == 1:
            item = items[0]
            attrs = item.stack.data_array.attrs
            saved = isinstance(attrs.get(COMPOSITE_METADATA_KEY), dict) or isinstance(
                attrs.get(CLASS_METADATA_KEY), dict
            )
            if saved:
                window.load_composite(item)
            elif 1 < item.stack.n_images <= 3:
                # A stack of two or three maps: its layers are the maps.
                layers = list(range(item.stack.n_images))
                window.set_channels([item.item_id] * len(layers), layers)
            else:
                window.set_channels([item.item_id])
        elif items:
            window.set_channels([item.item_id for item in items[:3]])
        if not window.isVisible():
            anchor = self._angle_histogram_target()  # the active image window
            place_beside(window, anchor if anchor is not None else self)
        window.show()
        window.raise_()
        window.activateWindow()

    # ------------------------------------------------------------ STXM
    def _stxm_dataset_choices(self) -> list[tuple[str, str]]:
        """Datasets that can give I₀: images, stacks and saved spectra."""
        return [
            (item.name, item.item_id)
            for item in self.experiment.items()
            if (item.is_image and item.stack is not None and not item.is_4d)
            or item.profile is not None
        ]

    def _stxm_i0_from_dataset(self, target: ExperimentItem) -> tuple[np.ndarray, dict]:
        reference = self.experiment.get(self.processing.stxm_i0_dataset_id())
        if reference is None:
            raise ValueError("Pick the I₀ dataset in the STXM tab.")
        if reference.item_id == target.item_id:
            raise ValueError("The I₀ dataset is the target itself.")
        if reference.profile is not None:
            profile = reference.profile
            axis = profile.dims[0]
            coords = profile.coords[axis] if axis in profile.coords else None
            values = match_i0_spectrum(
                profile.values,
                None if coords is None else coords.values,
                "" if coords is None else str(coords.attrs.get("units", "")),
                target.stack,
            )
        elif reference.stack is not None and not reference.is_4d:
            values = reference.stack.data  # read a layer at a time, not copied
        else:
            raise ValueError(f"{reference.name} cannot give I₀.")
        record = {
            "source": "dataset",
            "item_id": reference.item_id,
            "name": reference.name,
            "data_browser_path": self.experiment.item_path(reference.item_id),
        }
        return values, record

    def stxm_optical_density(self, *, show_errors: bool = True) -> ExperimentItem | None:
        """OD = −ln(I/I₀) of the target stack, saved as ``<name>_od`` and
        shown. I₀ comes from the STXM tab: an ROI on an empty area (drawn
        first, or drawn now), a value or a dataset."""
        context = self._active_context(show_message=show_errors)
        if context is None:
            return None
        item, display = context
        if not isinstance(display, StackDisplayWindow):
            if show_errors:
                QMessageBox.information(
                    self, "Optical density", "Activate an image window first."
                )
            return None
        source = self.processing.stxm_i0_source()
        mask = None
        i0 = None
        try:
            if source == "roi":
                if area_selection(display.viewer) is None:
                    if show_errors:
                        self._arm_profile_drawing(
                            display,
                            "rectangle",
                            "stxm_od",
                            "Draw a rectangle on an area without sample: its "
                            "mean, layer by layer, is I₀.",
                        )
                    return None
                mask = np.asarray(display.viewer.selection_mask(), dtype=bool)
                i0_record = {
                    "source": "roi",
                    "geometry": display.viewer.selection_geometry(),
                    "pixels": int(np.count_nonzero(mask)),
                }
            elif source == "value":
                i0 = float(self.processing.spin_stxm_i0.value())
                i0_record = {"source": "value", "value": i0}
            else:
                i0, i0_record = self._stxm_i0_from_dataset(item)
            without_value = [0]

            def operation(stack: ImageStack) -> ImageStack:
                record = dict(i0_record)
                reference = i0
                if mask is not None:
                    reference = i0_from_mask(stack.data, mask)
                    record["values"] = [float(value) for value in reference]
                result, bad = od_stack(stack, reference, i0_record=record)
                without_value[0] += bad
                return result

            result = self._per_chunk(item, operation)
        except ValueError as exc:
            if show_errors:
                QMessageBox.warning(self, "Optical density", str(exc))
            else:
                self.notify(f"Optical density: {exc}")
            return None
        self._record_image_operation(
            result,
            item,
            "optical_density",
            function_name="optical_density",
            i0_source=source,
        )
        saved = self._save_derived_image(
            result, name=f"{item.name}_od", kind="optical density"
        )
        message = f"Saved the optical density of {item.name} as {saved.name}."
        if without_value[0]:
            message += (
                f" {without_value[0]} pixel values where I or I₀ is not "
                "positive have no OD."
            )
        self.statusBar().showMessage(message)
        self.display_experiment_item(saved.item_id)
        return saved

    def stxm_element_map(self) -> ExperimentItem | None:
        """OD(on-edge) − OD(pre-edge) of the target (or −ln(I_on/I_pre) of
        intensities), with the layers set in the STXM tab; saved as
        ``<name>_map`` and shown."""
        context = self._active_context()
        if context is None:
            return None
        item, _display = context
        pre, on, width = self.processing.stxm_layers()
        source = self.processing.stxm_map_source()
        try:
            result = self._per_chunk(
                item,
                lambda stack: element_map_stack(stack, pre, on, width, source=source),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Element map", str(exc))
            return None
        self._record_image_operation(
            result,
            item,
            "element_map",
            function_name="element_map",
            pre_edge_layer=int(pre),
            on_edge_layer=int(on),
            average_width=int(width),
            map_source=source,
        )
        saved = self._save_derived_image(
            result, name=f"{item.name}_map", kind="element map"
        )
        self.statusBar().showMessage(
            f"Saved the element map of {item.name} as {saved.name}."
        )
        self.display_experiment_item(saved.item_id)
        return saved

    def stxm_spectrum(self) -> None:
        """The spectrum of the ROI on the target (the Z-profile): the OD
        spectrum of an OD stack."""
        self.plot_z_profile()

    def _retarget_angle_histogram(self) -> None:
        """While open, the angle histogram follows the active image window."""
        window = self.angle_histogram_window
        if window is None or not window.isVisible():
            return
        window.set_target(self._angle_histogram_target())

    def _remove_domain_polar_window(self, window) -> None:
        if window in self.domain_polar_windows:
            self.domain_polar_windows.remove(window)

    def _selected_xmcd_stack(
        self,
        *,
        operation_name: str,
    ) -> ExperimentItem | None:
        selected_ids = self.workspace.selected_item_ids()
        if len(selected_ids) != 1:
            QMessageBox.information(
                self,
                "Select one image stack",
                f"Select exactly one image stack for {operation_name}.",
            )
            return None
        source = self.experiment.get(selected_ids[0])
        if (
            source is None
            or not source.is_image
            or source.stack is None
            or source.stack.n_images < 2
        ):
            QMessageBox.warning(
                self,
                "Image stack required",
                f"{operation_name} requires an image stack with at least "
                "two layers.",
            )
            return None
        return source

    @staticmethod
    def _xmcd_layer_details(
        stack: ImageStack,
        indices: list[int],
    ) -> dict:
        return {
            "indices": [int(index) for index in indices],
            "z_values": [
                float(stack.z_value(index)) for index in indices
            ],
            "z_units": stack.axis_units("z"),
            "count": len(indices),
        }

    def calculate_split_stack_xmcd(self) -> None:
        source = self._selected_xmcd_stack(
            operation_name="split-stack XMCD"
        )
        if source is None:
            return
        assert source.stack is not None
        w1_indices, w2_indices = split_stack_xmcd_indices(
            source.stack.n_images
        )
        result = self._per_chunk(
            source,
            lambda stack: calculate_averaged_xmcd(
                stack,
                w1_indices,
                w2_indices,
                name=f"{source.name}_split_xmcd",
            ),
        )
        self._record_image_operation(
            result,
            source,
            "split_stack_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(mean(w1)-mean(w2))/(mean(w1)+mean(w2))",
            split_method="sequential_array_split",
            w1=self._xmcd_layer_details(source.stack, w1_indices),
            w2=self._xmcd_layer_details(source.stack, w2_indices),
            overlap_indices=[],
            source_layer_count=source.stack.n_images,
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_split_xmcd",
            kind="split stack xmcd",
        )
        self.statusBar().showMessage(
            f"Calculated split-stack XMCD as {saved.name}."
        )

    def calculate_random_sample_xmcd(self) -> None:
        source = self._selected_xmcd_stack(
            operation_name="random-sample XMCD"
        )
        if source is None:
            return
        assert source.stack is not None
        sample_size, accepted = QInputDialog.getInt(
            self,
            "XMCD using random sample",
            (
                "Number of layers N in each average. Samples are disjoint "
                "when N <= layers/2; otherwise overlap is allowed:"
            ),
            max(1, source.stack.n_images // 2),
            1,
            source.stack.n_images,
            1,
        )
        if not accepted:
            return
        w1_indices, w2_indices, seed = random_sample_xmcd_indices(
            source.stack.n_images,
            sample_size,
        )
        overlap = sorted(set(w1_indices).intersection(w2_indices))
        result = self._per_chunk(
            source,
            lambda stack: calculate_averaged_xmcd(
                stack,
                w1_indices,
                w2_indices,
                name=f"{source.name}_random_xmcd",
            ),
        )
        self._record_image_operation(
            result,
            source,
            "random_sample_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(mean(w1)-mean(w2))/(mean(w1)+mean(w2))",
            sample_size=int(sample_size),
            sampling_mode=(
                "independent_without_replacement"
                if sample_size > source.stack.n_images / 2
                else "disjoint_without_replacement"
            ),
            random_seed=int(seed),
            w1=self._xmcd_layer_details(source.stack, w1_indices),
            w2=self._xmcd_layer_details(source.stack, w2_indices),
            overlap_indices=overlap,
            overlap_count=len(overlap),
            source_layer_count=source.stack.n_images,
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_random_xmcd",
            kind="random sample xmcd",
        )
        self.statusBar().showMessage(
            f"Calculated random-sample XMCD as {saved.name}."
        )

    def calculate_xmcd_combinations(self) -> None:
        selected_ids = self.workspace.selected_item_ids()
        if len(selected_ids) != 1:
            QMessageBox.information(
                self,
                "Select one image stack",
                "Select exactly one image stack in the Data Browser.",
            )
            return
        source = self.experiment.get(selected_ids[0])
        if (
            source is None
            or not source.is_image
            or source.stack is None
            or source.stack.n_images < 2
        ):
            QMessageBox.warning(
                self,
                "Image stack required",
                "XMC(L)D combinations require one image stack with at "
                "least two layers.",
            )
            return
        pair_count = (
            source.stack.n_images * (source.stack.n_images - 1) // 2
        )
        if pair_count > 100:
            answer = QMessageBox.question(
                self,
                "Large XMC(L)D combination stack",
                (
                    f"This operation will create {pair_count} layers from "
                    f"{source.stack.n_images} source layers. Proceed?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        result = self._per_chunk(
            source,
            lambda stack: calculate_xmcd_combinations(
                stack,
                name="xmcdcomb3d",
            ),
        )
        self._record_image_operation(
            result,
            source,
            "xmcd_combinations",
            function_name="calculate_xmcd_combinations",
            formula="(w1-w2)/(w1+w2)",
            pair_count=int(pair_count),
            pair_metadata_key=XMCD_COMBINATION_PAIRS_METADATA_KEY,
        )
        saved = self._save_derived_image(
            result,
            name="xmcdcomb3d",
            kind="xmcd combinations",
        )
        self.statusBar().showMessage(
            f"Calculated {pair_count} XMC(L)D combinations as {saved.name}."
        )

    def set_combination_metadata_visible(self, visible: bool) -> None:
        self._combination_metadata_visible = bool(visible)
        for _item_id, window in self._all_stack_display_entries():
            window.set_combination_metadata_visible(
                self._combination_metadata_visible
            )

    def fit_selected_xmld_map(self) -> None:
        if self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "XMLD fit running",
                "Wait for the current XMLD map fit to finish.",
            )
            return
        selected = [
            self.experiment.get(item_id)
            for item_id in self.workspace.selected_item_ids()
        ]
        items = [
            item
            for item in selected
            if item is not None and item.is_image
        ]
        if len(items) != 1:
            QMessageBox.information(
                self,
                "Select one stack",
                "Select exactly one 3D XMLD image stack in the Data Browser.",
            )
            return
        item = items[0]
        assert item.stack is not None
        if item.stack.n_images < 3:
            QMessageBox.warning(
                self,
                "Not enough angles",
                "XMLD map fitting requires at least three stack layers.",
            )
            return
        dialog = XMLDFitDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        try:
            _, parameter_names = compile_fit_function(
                settings["fit_function"]
            )
            parse_constraints(settings["constraints"], parameter_names)
            settings["initial_guesses"] = list(
                parse_initial_guesses(settings["initial_guesses_text"])
                if settings["multiple_initial_values"]
                else (0.0,)
            )
        except (SyntaxError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid XMLD fit setup", str(exc))
            return
        angles_degrees = (
            settings["first_angle_degrees"]
            + settings["angle_step_degrees"]
            * np.arange(item.stack.n_images, dtype=np.float64)
        )
        self._capture_xmld_fit_source(item)
        self._xmld_fit_settings = {
            **settings,
            "angles_degrees": angles_degrees.tolist(),
            "fit_id": str(uuid.uuid4()),
        }
        self._xmld_fit_worker = XMLDFitWorker(
            self._xmld_fit_source_snapshot.stack.data,
            np.deg2rad(angles_degrees),
            settings,
        )
        self._xmld_fit_thread = create_xmld_fit_thread(
            self._xmld_fit_worker
        )
        self._xmld_fit_worker.progress.connect(self._on_xmld_fit_progress)
        self._xmld_fit_worker.finished.connect(self._on_xmld_fit_finished)
        self._xmld_fit_worker.failed.connect(self._on_xmld_fit_failed)
        self._xmld_fit_worker.cancelled.connect(self._on_xmld_fit_cancelled)
        self._xmld_fit_worker.finished.connect(self._cleanup_xmld_fit)
        self._xmld_fit_worker.failed.connect(self._cleanup_xmld_fit)
        self._xmld_fit_worker.cancelled.connect(self._cleanup_xmld_fit)
        self._xmld_fit_thread.finished.connect(
            self._xmld_fit_thread.deleteLater
        )
        self._xmld_fit_progress = QProgressDialog(
            "Fitting XMLD map...",
            "",
            0,
            item.stack.shape2d[0] * item.stack.shape2d[1],
            self,
        )
        self._xmld_fit_progress.setWindowTitle("Fit XMLD Map")
        self._xmld_fit_progress.setCancelButtonText("Abort")
        # Reaching the maximum must not hide the dialog before results arrive.
        self._xmld_fit_progress.setAutoReset(False)
        self._xmld_fit_progress.setAutoClose(False)
        self._xmld_fit_progress.canceled.connect(self.abort_xmld_fit)
        self._xmld_fit_progress.setMinimumDuration(0)
        self.processing.btn_fit_xmld.setEnabled(False)
        self._xmld_fit_thread.start()
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {item.name}",
            0,
            item.stack.shape2d[0] * item.stack.shape2d[1],
        )
        self.statusBar().showMessage(
            f"Fitting XMLD map for {item.name} using "
            f"{settings['num_workers']} worker threads."
        )

    def _on_xmld_fit_progress(self, done: int, total: int) -> None:
        source = self.experiment.get(self._xmld_fit_source_id or "")
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {source.name if source is not None else 'dataset'}",
            done,
            total,
        )
        worker = self._xmld_fit_worker
        if worker is not None and worker.cancel_requested:
            return
        if self._xmld_fit_progress is not None:
            self._xmld_fit_progress.setMaximum(int(total))
            self._xmld_fit_progress.setValue(int(done))
            self._xmld_fit_progress.setLabelText(
                f"Fitting XMLD map: {done}/{total} pixels"
            )

    @staticmethod
    def _xmld_fit_operation(item: ExperimentItem) -> dict | None:
        if item.stack is None:
            return None
        history = item.stack.data_array.attrs.get(
            IMAGE_OPERATIONS_METADATA_KEY,
            [],
        )
        if isinstance(history, dict):
            history = [history]
        if not isinstance(history, (list, tuple)):
            return None
        for operation in reversed(history):
            if (
                isinstance(operation, dict)
                and operation.get("operation") == "xmld_map_fit"
                and operation.get("fit_id")
            ):
                return operation
        return None

    def _available_xmld_fits(self) -> dict[str, dict]:
        fits: dict[str, dict] = {}
        for item in self.experiment.items():
            operation = self._xmld_fit_operation(item)
            if operation is None:
                continue
            fit_id = str(operation["fit_id"])
            entry = fits.setdefault(
                fit_id,
                {
                    "operation": operation,
                    "items": [],
                },
            )
            entry["items"].append(item)
        return fits

    def inspect_saved_xmld_fit(self) -> None:
        fits = self._available_xmld_fits()
        if not fits:
            QMessageBox.information(
                self,
                "No XMLD fits",
                "Fit an XMLD map before launching interactive inspection.",
            )
            return
        selected_ids = set(self.workspace.selected_item_ids())
        matching_fit_ids = set()
        for fit_id, entry in fits.items():
            operation = entry["operation"]
            source = operation.get("source", {})
            source_id = (
                str(source.get("item_id", ""))
                if isinstance(source, dict)
                else ""
            )
            if source_id in selected_ids or any(
                item.item_id in selected_ids for item in entry["items"]
            ):
                matching_fit_ids.add(fit_id)
        if len(matching_fit_ids) == 1:
            fit_id = next(iter(matching_fit_ids))
        else:
            candidate_ids = (
                sorted(matching_fit_ids)
                if matching_fit_ids
                else sorted(fits)
            )
            labels = []
            label_to_fit_id = {}
            for candidate_id in candidate_ids:
                operation = fits[candidate_id]["operation"]
                source = operation.get("source", {})
                source_name = (
                    str(source.get("name", "XMLD dataset"))
                    if isinstance(source, dict)
                    else "XMLD dataset"
                )
                label = (
                    f"{source_name} | fit {candidate_id[:8]} | "
                    f"{operation.get('fit_function', '')}"
                )
                labels.append(label)
                label_to_fit_id[label] = candidate_id
            selected, accepted = QInputDialog.getItem(
                self,
                "Inspect XMLD fit",
                "Select a fitted XMLD dataset:",
                labels,
                0,
                False,
            )
            if not accepted:
                return
            fit_id = label_to_fit_id[str(selected)]
        try:
            self._open_saved_xmld_fit(fits[fit_id])
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot inspect XMLD fit",
                str(exc),
            )

    def _open_saved_xmld_fit(self, fit_entry: dict) -> None:
        operation = fit_entry["operation"]
        source_metadata_value = operation.get("source", {})
        source_id = (
            str(source_metadata_value.get("item_id", ""))
            if isinstance(source_metadata_value, dict)
            else ""
        )
        source_item = self.experiment.get(source_id)
        expected = (source_metadata_value.get("snapshot_fingerprint")
                    if isinstance(source_metadata_value, dict) else None)
        if (expected and source_item is not None and source_item.stack is not None
                and expected != self._xmld_source_fingerprint(source_item.stack)):
            raise ValueError("The source data or calibration changed after this fit. Restore the fitted source before inspecting it.")
        source = self.experiment.get(source_id)
        if source is None or source.stack is None:
            raise ValueError(
                "The source angular stack is no longer in this experiment."
            )
        parameter_names = tuple(
            str(name) for name in operation.get("parameter_names", [])
        )
        if not parameter_names:
            raise ValueError("The saved fit has no parameter metadata.")
        output_by_quantity = {
            str(
                self._xmld_fit_operation(item).get("output_quantity", "")
            ): item
            for item in fit_entry["items"]
            if self._xmld_fit_operation(item) is not None
        }
        parameter_maps = []
        labels = {
            "K0": "XMLD offset",
            "K1": "XMLD amplitude",
            "K2": "XMLD phase",
        }
        for parameter_name in parameter_names:
            item = output_by_quantity.get(
                labels.get(parameter_name, parameter_name)
            )
            if item is None or item.stack is None:
                raise ValueError(
                    f"The saved {parameter_name} coefficient map is missing."
                )
            values = np.asarray(item.stack.data[0], dtype=np.float64)
            if parameter_name == "K2":
                values = np.deg2rad(values)
            parameter_maps.append(values)
        chi_square_item = output_by_quantity.get("XMLD fit chi-square")
        success_item = output_by_quantity.get("XMLD fit success")
        if (
            chi_square_item is None
            or chi_square_item.stack is None
            or success_item is None
            or success_item.stack is None
        ):
            raise ValueError("The saved fit quality maps are incomplete.")
        success = np.asarray(success_item.stack.data[0]) > 0.5
        result = XMLDFitResult(
            coefficients=np.stack(parameter_maps),
            chi_square=np.asarray(
                chi_square_item.stack.data[0],
                dtype=np.float64,
            ),
            success=success,
            parameter_names=parameter_names,
            error_count=int(success.size - np.count_nonzero(success)),
        )
        angles = np.deg2rad(
            np.asarray(operation.get("angles_degrees", []), dtype=np.float64)
        )
        if angles.size != source.stack.n_images:
            raise ValueError(
                "The saved angle axis does not match the source stack."
            )
        phase_item = output_by_quantity.get("XMLD phase")
        inspection = XMLDFitInspectionWindow(
            source.stack,
            result,
            angles,
            str(operation.get("fit_function", "")),
            source_name=source.name,
            phase_stack=(
                phase_item.stack
                if phase_item is not None and phase_item.stack is not None
                else None
            ),
            parent=self,
        )
        inspection.closed.connect(self._forget_xmld_inspection_window)
        self.xmld_inspection_windows.append(inspection)
        place_beside(inspection, self._placement_anchor())
        inspection.show()
        inspection.raise_()
        inspection.activateWindow()

    @staticmethod
    def _xmld_source_fingerprint(stack: ImageStack) -> str:
        digest = hashlib.sha256()
        for array in (stack.data, stack.z_coords, stack.y_coords, stack.x_coords):
            values = np.ascontiguousarray(array)
            digest.update(str((values.shape, values.dtype.str)).encode())
            digest.update(values.view(np.uint8))
        for axis in ("z", "y", "x"):
            digest.update(json.dumps(dict(stack.data_array.coords[axis].attrs),
                                     sort_keys=True, default=str).encode())
        return digest.hexdigest()

    def _capture_xmld_fit_source(self, item: ExperimentItem) -> None:
        self._xmld_fit_source_id = item.item_id
        self._xmld_fit_experiment = self.experiment
        self._xmld_fit_source_snapshot = replace(
            item, stack=item.stack.copy(deep=True), original_stack=None,
        )
        self._xmld_fit_source_record = source_metadata(
            item, data_browser_path=self.experiment.item_path(item.item_id),
        )
        self._xmld_fit_source_record["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        self._xmld_fit_source_record["snapshot_fingerprint"] = self._xmld_source_fingerprint(self._xmld_fit_source_snapshot.stack)

    def _on_xmld_fit_finished(self, result) -> None:
        source = self._xmld_fit_source_snapshot
        if (self.experiment is not self._xmld_fit_experiment
                or self.experiment.get(self._xmld_fit_source_id or "") is None
                or source is None or source.stack is None):
            self._on_xmld_fit_failed(
                "The source XMLD stack was removed before fitting finished."
            )
            return
        settings = dict(self._xmld_fit_settings)
        output_items = []
        for index, parameter_name in enumerate(result.parameter_names):
            values = np.asarray(result.coefficients[index])
            label = parameter_name
            units = ""
            suffix = parameter_name.casefold()
            if parameter_name == "K0":
                label, suffix = "XMLD offset", "xmld_offset"
            elif parameter_name == "K1":
                label, suffix = "XMLD amplitude", "xmld_amplitude"
            elif parameter_name == "K2":
                values = np.rad2deg(values)
                label, units, suffix = "XMLD phase", "deg", "xmld_phase"
            output_items.append(
                self._save_xmld_fit_map(
                    source,
                    values,
                    name=f"{source.name}_{suffix}",
                    kind="xmld fit map",
                    quantity=label,
                    units=units,
                    result=result,
                    settings=settings,
                )
            )
        output_items.append(
            self._save_xmld_fit_map(
                source,
                result.chi_square,
                name=f"{source.name}_xmld_chisq",
                kind="xmld fit quality",
                quantity="XMLD fit chi-square",
                units="",
                result=result,
                settings=settings,
            )
        )
        output_items.append(
            self._save_xmld_fit_map(
                source,
                result.success.astype(np.float64),
                name=f"{source.name}_xmld_success",
                kind="xmld fit quality",
                quantity="XMLD fit success",
                units="boolean",
                result=result,
                settings=settings,
            )
        )
        self._refresh_browser(select_id=output_items[0].item_id)
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {source.name}",
            1,
            1,
            state="finished",
        )
        self.notify(
            f"XMLD fit finished for {source.name}: "
            f"{result.error_count} pixel fit error(s). "
            "Use Inspect XMLD fit to explore it."
        )

    def _save_xmld_fit_map(
        self,
        source: ExperimentItem,
        values: np.ndarray,
        *,
        name: str,
        kind: str,
        quantity: str,
        units: str,
        result,
        settings: dict,
    ) -> ExperimentItem:
        assert source.stack is not None
        data_array = xr.DataArray(
            np.asarray(values, dtype=np.float64)[np.newaxis, :, :],
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    [0.0],
                    dims=("z",),
                    attrs={"long_name": "layer", "units": "index"},
                ),
                "y": source.stack.data_array.coords["y"].copy(deep=True),
                "x": source.stack.data_array.coords["x"].copy(deep=True),
            },
            attrs={
                "quantity": quantity,
                "units": units,
            },
            name=quantity,
        )
        stack = ImageStack.from_xarray(
            data_array,
            name=name,
            source_path=source.stack.source_path,
        )
        self._record_image_operation(
            stack,
            source,
            "xmld_map_fit",
            function_name="fit_xmld_map",
            fit_id=settings["fit_id"],
            fit_function=settings["fit_function"],
            constraints=settings["constraints"],
            first_angle_degrees=settings["first_angle_degrees"],
            angle_step_degrees=settings["angle_step_degrees"],
            angles_degrees=settings["angles_degrees"],
            multiple_initial_values=settings[
                "multiple_initial_values"
            ],
            initial_guesses=settings["initial_guesses"],
            initial_guesses_text=settings["initial_guesses_text"],
            num_workers=settings["num_workers"],
            parameter_names=list(result.parameter_names),
            output_quantity=quantity,
            output_units=units,
            fit_error_count=result.error_count,
            closed_form_pixel_count=result.closed_form_pixels,
            source_shape=list(source.stack.data.shape),
            source_record=self._xmld_fit_source_record,
        )
        return self._save_derived_image(stack, name=name, kind=kind)

    def _on_xmld_fit_failed(self, message: str) -> None:
        self.task_center.update_task(
            "xmld_fit",
            "XMLD fit",
            0,
            1,
            state="failed",
        )
        QMessageBox.critical(self, "XMLD fit error", str(message))
        self.statusBar().showMessage("XMLD map fitting failed.")

    def abort_xmld_fit(self) -> None:
        """Ask a running XMLD map fit to stop; no maps are saved."""
        worker = self._xmld_fit_worker
        if worker is None or worker.cancel_requested:
            return
        worker.cancel()
        if self._xmld_fit_progress is not None:
            # QProgressDialog hides itself on cancel; keep it visible while
            # the worker winds down.
            self._xmld_fit_progress.show()
            self._xmld_fit_progress.setLabelText("Aborting XMLD fit...")
        self.statusBar().showMessage("Aborting XMLD map fitting...")

    def _on_xmld_fit_cancelled(self) -> None:
        self.task_center.update_task(
            "xmld_fit",
            "XMLD fit aborted",
            0,
            1,
            state="cancelled",
        )
        self.statusBar().showMessage(
            "XMLD map fitting aborted; no maps were created."
        )

    def _cleanup_xmld_fit(self, *_args) -> None:
        if self._xmld_fit_progress is not None:
            # Closing a QProgressDialog emits canceled(); that must not be
            # mistaken for the user pressing Abort.
            self._xmld_fit_progress.canceled.disconnect(self.abort_xmld_fit)
            self._xmld_fit_progress.close()
            self._xmld_fit_progress = None
        self.processing.btn_fit_xmld.setEnabled(True)
        if self._xmld_fit_thread is not None:
            self._xmld_fit_thread.quit()
            self._xmld_fit_thread.wait()
            self._xmld_fit_thread = None
        self._xmld_fit_worker = None
        self._xmld_fit_source_id = None
        self._xmld_fit_source_snapshot = None
        self._xmld_fit_experiment = None
        self._xmld_fit_source_record = None
        self._xmld_fit_settings = {}

    def open_interactive_xmcd(self) -> None:
        sources = self._select_xmcd_sources(interactive=True)
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        w1_source = self._xmcd_source_metadata(w1_item)
        w2_source = self._xmcd_source_metadata(w2_item)
        try:
            window = InteractiveXMCDWindow(
                w1_item.stack,
                w2_item.stack,
                w1_name=w1_item.name,
                w2_name=w2_item.name,
                parent=self,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot start interactive XMCD",
                str(exc),
            )
            return
        item_id = f"interactive-xmcd-{id(window)}"
        window.set_item_id(item_id)
        result = window.result_stack()
        preview_item = ExperimentItem(
            item_id=item_id,
            name="iXMCD",
            stack=result,
            original_stack=result.copy(deep=True),
            kind="interactive xmcd preview",
        )
        self._interactive_xmcd_items[item_id] = preview_item
        self._interactive_xmcd_windows[item_id] = window
        window.save_requested.connect(
            lambda window=window, w1_source=w1_source, w2_source=w2_source: (
                self.save_interactive_xmcd(
                    window,
                    w1_source=w1_source,
                    w2_source=w2_source,
                )
            )
        )
        window.closed.connect(
            lambda window=window: self._remove_interactive_xmcd_window(
                window
            )
        )
        window.activated.connect(self._set_active_window)
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(self._on_display_line_finished)
        window.result_recalculated.connect(
            self._on_interactive_xmcd_recalculated
        )
        self.interactive_xmcd_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_active_window(item_id)

    def _save_overview_profile_operation(
        self,
        analysis_type: str,
        source_profile_id: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        source_profile = self.experiment.get(str(source_profile_id))
        if source_profile is None or source_profile.profile is None:
            return None
        metadata = get_analysis_metadata(source_profile)
        if not isinstance(metadata, dict):
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save profile operation",
                "The calculated profile has an invalid shape.",
            )
            return
        derived_metadata = deepcopy(metadata)
        parameters = dict(derived_metadata.get("parameters", {}))
        parameters["profile_operation"] = deepcopy(dict(details))
        parameters["operation_source_profile"] = {
            "item_id": source_profile.item_id,
            "name": source_profile.name,
        }
        derived_metadata["parameters"] = parameters
        result_metadata = dict(derived_metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "saved_profiles_overview"
        derived_metadata["result"] = result_metadata

        safe_name = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            str(result_name),
        ).strip("_") or "operation"
        if str(analysis_type) in {"line_profile", "xps_profile"}:
            profile = line_profile_data_array(
                x,
                values,
                metadata=derived_metadata,
                distance_attrs=result_metadata.get(
                    "distance_axis_attrs",
                    {"long_name": "distance"},
                ),
            )
            kind = "line profile"
        else:
            profile = z_profile_data_array(
                x,
                values,
                metadata=derived_metadata,
                z_attrs=result_metadata.get(
                    "z_axis_attrs",
                    {"long_name": "z"},
                ),
            )
            kind = "z profile"
        item = self._save_line_analysis(
            profile,
            name=f"{source_profile.name}_{safe_name}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            item, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(item.item_id)
        return item

    def calculate_selected_image_expression(self) -> None:
        selected = [
            item
            for item_id in self.workspace.selected_item_ids()
            if (item := self.experiment.get(item_id)) is not None
            and item.is_image
            and item.stack is not None
        ]
        if len(selected) != 2:
            QMessageBox.information(
                self,
                "Select two image datasets",
                "Select exactly two image datasets in the Data Browser.",
            )
            return
        dialog = ImageCalculationDialog(selected[0], selected[1], self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        w1_id, w2_id = dialog.source_ids()
        if w1_id == w2_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "w1 and w2 must be different datasets.",
            )
            return
        w1_item = self.experiment.get(w1_id)
        w2_item = self.experiment.get(w2_id)
        if w1_item is None or w2_item is None:
            return
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        expression = dialog.expression()
        try:
            result = calculate_image_expression_stack(
                w1_item.stack,
                w2_item.stack,
                expression=expression,
                name="calculateW",
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot calculate expression",
                str(exc),
            )
            return
        self._record_xmcd_operation(
            result,
            operation="image_calculation",
            function_name="calculate_image_expression_stack",
            w1_source=self._xmcd_source_metadata(w1_item),
            w2_source=self._xmcd_source_metadata(w2_item),
            formula=expression,
            factor=1.0,
        )
        saved = self._save_derived_image(
            result,
            name="calculateW",
            kind="image calculation",
        )
        self.statusBar().showMessage(
            f"Calculated expression as {saved.name}."
        )

    def open_interactive_image_calculation(self) -> None:
        sources = self._select_xmcd_sources(
            interactive=True,
            title="Select interactive image calculation sources",
        )
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        w1_source = self._xmcd_source_metadata(w1_item)
        w2_source = self._xmcd_source_metadata(w2_item)
        try:
            window = InteractiveImageCalculationWindow(
                w1_item.stack,
                w2_item.stack,
                w1_name=w1_item.name,
                w2_name=w2_item.name,
                parent=self,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot start interactive image calculation",
                str(exc),
            )
            return
        item_id = f"interactive-image-calculation-{id(window)}"
        window.set_item_id(item_id)
        result = window.result_stack()
        preview_item = ExperimentItem(
            item_id=item_id,
            name="iCalc",
            stack=result,
            original_stack=result.copy(deep=True),
            kind="interactive image calculation preview",
        )
        self._interactive_xmcd_items[item_id] = preview_item
        self._interactive_xmcd_windows[item_id] = window
        window.save_requested.connect(
            lambda window=window, w1_source=w1_source, w2_source=w2_source: (
                self.save_interactive_image_calculation(
                    window,
                    w1_source=w1_source,
                    w2_source=w2_source,
                )
            )
        )
        window.closed.connect(
            lambda window=window: self._remove_interactive_xmcd_window(
                window
            )
        )
        window.activated.connect(self._set_active_window)
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(self._on_display_line_finished)
        window.result_recalculated.connect(
            self._on_interactive_xmcd_recalculated
        )
        self.interactive_xmcd_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_active_window(item_id)

    def _on_interactive_xmcd_recalculated(
        self,
        item_id: str,
        stack: ImageStack,
    ) -> None:
        item = self._interactive_xmcd_items.get(str(item_id))
        if item is None:
            return
        item.stack = stack
        item.original_stack = stack.copy(deep=True)
        if self.active_window_id == item.item_id:
            self.processing.set_active_target(
                item,
                0,
                interactive_preview=True,
            )
            if (
                self.line_profile_window is not None
                and self.line_profile_window.isVisible()
                and self._interactive_xmcd_windows[
                    item.item_id
                ].viewer.has_line_profile_roi()
            ):
                self.plot_line_profile(show_errors=False)

    def save_interactive_xmcd(
        self,
        window: InteractiveXMCDWindow,
        *,
        w1_source: dict,
        w2_source: dict,
    ) -> None:
        result = window.result_stack()
        self._record_xmcd_operation(
            result,
            operation="interactive_xmcd",
            function_name="calculate_xmcd_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula="(w1-f*w2)/(w1+f*w2)",
            factor=window.factor,
            drift_yx_px=window.drift_yx,
            warp=window.warp_state(),
            statistics=window.statistics(),
        )
        saved = self._save_derived_image(
            result,
            name="iXMCD",
            kind="interactive xmcd",
        )
        self.statusBar().showMessage(
            f"Saved interactive XMCD as {saved.name}."
        )

    def save_interactive_image_calculation(
        self,
        window: InteractiveImageCalculationWindow,
        *,
        w1_source: dict,
        w2_source: dict,
    ) -> None:
        result = window.result_stack()
        self._record_xmcd_operation(
            result,
            operation="interactive_image_calculation",
            function_name="calculate_image_expression_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula=window.expression,
            factor=1.0,
            drift_yx_px=window.drift_yx,
            statistics=window.statistics(),
        )
        saved = self._save_derived_image(
            result,
            name="iCalc",
            kind="interactive image calculation",
        )
        self.statusBar().showMessage(
            f"Saved interactive image calculation as {saved.name}."
        )

    def _select_xmcd_sources(
        self,
        *,
        interactive: bool,
        title: str | None = None,
    ) -> tuple[ExperimentItem, ExperimentItem] | None:
        selected_ids = self.workspace.selected_item_ids()
        selected = [
            self.experiment.get(item_id)
            for item_id in selected_ids
        ]
        if len(selected) != 2 or any(item is None for item in selected):
            QMessageBox.information(
                self,
                "Select two datasets",
                "Select exactly two image datasets in the Data Browser.",
            )
            return None
        items = [item for item in selected if item is not None]
        if any(not item.is_image for item in items):
            QMessageBox.warning(
                self,
                "Image datasets required",
                "Both selected datasets must be images or image stacks.",
            )
            return None
        first, second = items
        assert first.stack is not None
        assert second.stack is not None
        if first.stack.data.shape != second.stack.data.shape:
            QMessageBox.warning(
                self,
                "Dimensions do not match",
                "w1 and w2 must have identical dimensions.",
            )
            return None
        if interactive and (
            first.stack.n_images != 1
            or second.stack.n_images != 1
        ):
            QMessageBox.warning(
                self,
                "Single images required",
                "Interactive XMCD operates only on two single images.",
            )
            return None
        dialog = XMCDSourceDialog(
            items,
            title=(
                title
                or (
                    "Select interactive XMCD sources"
                    if interactive
                    else "Select XMC(L)D sources"
                )
            ),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        w1_id, w2_id = dialog.source_ids()
        if w1_id == w2_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "w1 and w2 must be different selected datasets.",
            )
            return None
        w1_item = self.experiment.get(w1_id)
        w2_item = self.experiment.get(w2_id)
        if w1_item is None or w2_item is None:
            return None
        return w1_item, w2_item

    def _xmcd_source_metadata(self, item: ExperimentItem) -> dict:
        return source_metadata(
            item,
            data_browser_path=self.experiment.item_path(item.item_id),
        )

    @staticmethod
    def _record_xmcd_operation(
        stack: ImageStack,
        *,
        operation: str,
        function_name: str,
        w1_source: dict,
        w2_source: dict,
        formula: str,
        factor: float,
        **details,
    ) -> None:
        attrs = append_operation_name(
            dict(stack.data_array.attrs),
            function_name,
        )
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        history = list(history)
        history.append(
            {
                "operation": str(operation),
                "function": str(function_name),
                "formula": str(formula),
                "factor": float(factor),
                "sources": {
                    "w1": dict(w1_source),
                    "w2": dict(w2_source),
                },
                **details,
            }
        )
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = history
        stack.data_array.attrs = attrs

    def _remove_interactive_xmcd_window(
        self,
        window: InteractiveXMCDWindow,
    ) -> None:
        if window in self.interactive_xmcd_windows:
            self.interactive_xmcd_windows.remove(window)
        item_id = window.item_id
        self._interactive_xmcd_items.pop(item_id, None)
        self._interactive_xmcd_windows.pop(item_id, None)
        if self.active_window_id == item_id:
            self.active_window_id = None
            self.processing.set_active_target(None, None)

    def _save_derived_image(
        self,
        stack: ImageStack,
        *,
        name: str,
        kind: str,
    ) -> ExperimentItem:
        stack.name = name
        item = self.experiment.add_stack(
            stack,
            name=name,
            kind=kind,
            derived=True,
            parent_id=self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=item.item_id)
        return item

    def display_experiment_item(self, item_id: str) -> None:
        """Open a new independent graph window for an experiment dataset."""
        item = self.experiment.get(item_id)
        if item is None:
            return
        if item.profile is not None:
            self.display_saved_profile(item)
            return
        assert item.stack is not None
        window = StackDisplayWindow(
            item.item_id,
            item.stack,
            item.name,
            self,
        )
        window.viewer.set_xps_trace_changed_callback(
            lambda x, y, target=window: (
                self._on_xps_trace_marker_moved(target, x, y)
            )
        )
        display_id = (
            item.item_id
            if item.item_id not in self.stack_display_windows
            else f"{item.item_id}:display:{uuid.uuid4().hex}"
        )
        window.display_id = display_id
        window.closed.connect(
            lambda _item_id, target=window: (
                self._on_display_instance_closed(target)
            )
        )
        window.activated.connect(
            lambda _item_id, target=window: (
                self._set_active_window(target.item_id, target)
            )
        )
        window.frame_changed.connect(
            lambda emitted_item_id, index, target=window: (
                self._on_display_frame_changed(
                    emitted_item_id,
                    index,
                    source_display_id=self._display_key_for_window(target),
                )
            )
        )
        window.viewer.plot.vb.sigRangeChanged.connect(
            lambda *_args, target=window: (
                self._on_linked_view_range_changed(
                    self._display_key_for_window(target)
                )
            )
        )
        window.signals.linked_cursor_moved.connect(
            lambda x, y, target=window: (
                self._on_linked_cursor_moved(
                    self._display_key_for_window(target),
                    x,
                    y,
                )
            )
        )
        window.signals.linked_cursor_cleared.connect(
            lambda target=window: (
                self._on_linked_cursor_cleared(
                    self._display_key_for_window(target)
                )
            )
        )
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(self._on_display_line_finished)
        window.source_geometry_requested.connect(
            self.show_analysis_geometry
        )
        window.profile_overview_requested.connect(
            self.show_saved_profiles_overview
        )
        window.measurement_saved.connect(self._save_image_measurement)
        window.close_and_remove_requested.connect(self.close_and_remove_dataset)
        self._install_region_menus(window, item.item_id)
        # Click-to-drift owns left clicks: keep the marquee menu closed.
        window.viewer.marquee.menu_blocked = lambda item_id=item.item_id: bool(
            self._manual_drift_states.get(item_id, {}).get("click_mode")
        )
        window.measurement_mode_changed.connect(
            lambda _item_id, mode: self.processing.set_measurement_mode_active(mode)
        )
        window.measurement_report.closed.connect(
            lambda item_id=item.item_id: self._measurement_report_closed(
                item_id
            )
        )
        window.drawing_changed.connect(self._save_drawing_state)
        window.drawing_stopped.connect(self._on_display_drawing_stopped)
        window.signals.left_clicked.connect(
            lambda x, y, item_id=item.item_id: (
                self._on_display_left_clicked(item_id, x, y)
            )
        )
        window.set_combination_metadata_visible(
            self._combination_metadata_visible
        )
        # 4D data: the chunk row asks the dataset to show another chunk.
        window.chunk_changed.connect(self.set_item_chunk)
        window.all_chunks_toggled.connect(self.set_item_all_chunks)
        window.set_all_chunks(item.all_chunks)
        window.apply_display_defaults(self._image_display_defaults())
        analysis_metadata_value = get_analysis_metadata(item)
        annotation = (
            analysis_metadata_value.get(ANALYSIS_ANNOTATION_KEY)
            if isinstance(analysis_metadata_value, dict)
            else None
        )
        window.set_analysis_annotation(
            available=isinstance(annotation, dict),
            color=(
                str(annotation.get("color", "#000000"))
                if isinstance(annotation, dict)
                else "#000000"
            ),
        )
        window.set_saved_profiles_available(
            bool(self._saved_analyses_for_source(item.item_id))
        )
        if display_id == item.item_id:
            self.stack_display_windows[item_id] = window
        else:
            self.additional_stack_display_windows[display_id] = window
        # The marks of the dataset's saved profiles, on its drawing layer.
        window.profile_marks = lambda source_id=item.item_id: (
            self._profile_mark_specs(source_id)
        )
        window.load_drawing()
        # Beside the Data Browser, in the next free spot.
        place_beside(window, self)
        size_before_show = window.size()
        window.show()
        if window.size() != size_before_show:
            # Fitted to its image on opening: a better spot may be free.
            place_beside(window, self)
        window.raise_()
        window.activateWindow()
        self._set_active_window(item_id, window)

    def display_saved_profile(
        self,
        item: ExperimentItem,
        *,
        profile_display_id: str | None = None,
    ) -> SavedProfileWindow | None:
        profile = item.profile
        metadata = get_analysis_metadata(item)
        if profile is None:
            return None
        if metadata is None:
            metadata = {}
        axis_name = profile.dims[0]
        result = metadata.get("result", {})
        source = metadata.get("source", {})
        profile_type = str(
            metadata.get("analysis_type", item.kind)
        ).replace("_", " ")
        y_label = str(result.get("y_label", "")).strip()
        if not y_label:
            units = str(profile.attrs.get("units", "")).strip()
            y_label = f"Signal ({units})" if units else "Signal"
        window = SavedProfileWindow(
            item.item_id,
            item.name,
            profile.coords[axis_name].values,
            profile.values,
            x_label=str(result.get("x_label", self._profile_axis_label(profile))),
            y_label=y_label,
            profile_type=profile_type,
            source_name=str(source.get("name", item.name)),
            annotation_color=str(
                metadata.get(ANALYSIS_ANNOTATION_KEY, {}).get(
                    "color",
                    "#000000",
                )
            ),
            annotation_visible=self._profile_mark_shown(item),
            parent=self,
        )
        display_id = self.saved_profile_registry.register(
            window,
            item.item_id,
            display_id=profile_display_id,
        )
        window.profile_display_id = display_id
        self._connect_process_menu(window)
        window.closed.connect(
            lambda _item_id, target=window: (
                self._on_saved_profile_instance_closed(target)
            )
        )
        window.closed.connect(
            lambda _item_id, target=window: (
                self._clear_1d_operations_target_if(target)
            )
        )
        window.source_geometry_toggled.connect(
            self.set_analysis_geometry_visible
        )
        window.show_all_requested.connect(
            self.show_saved_profiles_overview
        )
        window.profiles_dropped.connect(
            lambda item_ids, w=window: self._add_dropped_profiles(
                w,
                item_ids,
            )
        )
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_1d_operations_target(window)
        return window

    def _saved_analyses_for_source(
        self,
        source_item_id: str,
    ) -> list[ExperimentItem]:
        result = []
        for item in self.experiment.items():
            # Read only, so no copy (the Plot menu asks after every command).
            metadata = stored_analysis_metadata(item)
            if not isinstance(metadata, dict):
                continue
            source = metadata.get("source", {})
            if (
                isinstance(source, dict)
                and str(source.get("item_id", ""))
                == str(source_item_id)
                and isinstance(
                    metadata.get(ANALYSIS_ANNOTATION_KEY),
                    dict,
                )
            ):
                result.append(item)
        return result

    def show_saved_profiles_overview(self, item_id: str) -> None:
        item = self.experiment.get(str(item_id))
        if item is None:
            return
        metadata = get_analysis_metadata(item)
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            source_id = (
                str(source.get("item_id", ""))
                if isinstance(source, dict)
                else ""
            )
        else:
            source_id = item.item_id if item.stack is not None else ""
        source_item = self.experiment.get(source_id)
        if source_item is None or source_item.stack is None:
            QMessageBox.information(
                self,
                "Source image unavailable",
                "The source dataset is no longer present in the experiment.",
            )
            return
        analyses = self._saved_analyses_for_source(source_id)
        if not analyses:
            QMessageBox.information(
                self,
                "No saved profiles",
                "No saved profiles are linked to this source image.",
            )
            return
        previous = self.saved_profile_overview_windows.pop(
            source_id,
            None,
        )
        if previous is not None:
            previous.close()
        window = SavedProfilesOverviewWindow(
            source_item,
            analyses,
            parent=self,
        )
        window.closed.connect(
            lambda closed_id: self.saved_profile_overview_windows.pop(
                closed_id,
                None,
            )
        )
        window.closed.connect(
            lambda _closed_id, target=window: (
                self._clear_1d_operations_target_if(target)
            )
        )
        window.operation_target_changed.connect(
            lambda target=window: self._refresh_1d_operations_target(target)
        )
        self.saved_profile_overview_windows[source_id] = window
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_1d_operations_target(window)

    def _analysis_annotation(
        self,
        item: ExperimentItem,
    ) -> tuple[dict, dict] | None:
        metadata = get_analysis_metadata(item)
        if not isinstance(metadata, dict):
            return None
        annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
        geometry = metadata.get("geometry")
        if not isinstance(annotation, dict) or not isinstance(geometry, dict):
            return None
        return metadata, annotation

    def _analysis_tag(self, metadata: dict, label: str) -> str:
        """``label`` without the source dataset's name, for its image."""
        source = metadata.get("source", {})
        if not isinstance(source, dict):
            return label
        item = self.experiment.get(str(source.get("item_id", "")))
        names = [item.name] if item is not None else []
        names.append(str(source.get("name", "")))
        return analysis_tag(label, names)

    def _refresh_source_annotations(self, source_item_id: str) -> None:
        """Show the marks of an image's saved profiles as they are now, in
        every window of the image (on its drawing layer)."""
        for display in self._stack_displays_for_item(str(source_item_id)):
            display.load_drawing()

    @staticmethod
    def _stored_analysis_metadata(item: ExperimentItem) -> dict | None:
        """An item's analysis metadata as kept, not a copy: only read it
        (get_analysis_metadata gives a copy to change)."""
        if item.profile is not None:
            metadata = item.profile.attrs.get(ANALYSIS_METADATA_KEY)
        elif item.stack is not None:
            metadata = item.stack.data_array.attrs.get(ANALYSIS_METADATA_KEY)
        else:
            return None
        return metadata if isinstance(metadata, dict) else None

    def _stored_mark(
        self, item: ExperimentItem | None, source_item_id: str
    ) -> tuple[dict, dict] | None:
        """A saved profile's metadata and annotation as kept (only read
        them), when it is a saved profile of this image with a mark."""
        metadata = None if item is None else self._stored_analysis_metadata(item)
        if metadata is None:
            return None
        source = metadata.get("source")
        annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
        if (
            isinstance(source, dict)
            and str(source.get("item_id", "")) == str(source_item_id)
            and isinstance(annotation, dict)
            and isinstance(metadata.get("geometry"), dict)
        ):
            return metadata, annotation
        return None

    def _profile_mark_specs(self, source_item_id: str) -> list[dict]:
        """The marks of an image's saved profiles, for its windows to draw
        (StackDisplayWindow.profile_marks): where each was measured, its
        label, style and whether it shows, as the saved profile keeps them."""
        specs = []
        for item in self.experiment.items():
            resolved = self._stored_mark(item, source_item_id)
            if resolved is None:
                continue
            metadata, annotation = resolved
            default = self._analysis_tag(
                metadata, str(annotation.get("label", item.name))
            )
            style = annotation.get("style")
            specs.append({
                "mark_id": f"{PROFILE_KIND}-{item.item_id}",
                "geometry": metadata["geometry"],
                "source": item.item_id,
                "text": str(annotation.get("text") or default),
                "default_text": default,
                "style": {
                    **(style if isinstance(style, dict) else {}),
                    "line_color": str(annotation.get("color", "#000000")),
                },
                "hidden": not bool(annotation.get("shown", False)),
            })
        return specs

    def _profile_mark_shown(self, item: ExperimentItem) -> bool:
        """Whether a saved profile's mark shows on its image (never when
        the image is gone)."""
        resolved = self._analysis_annotation(item)
        if resolved is None or not resolved[1].get("shown", False):
            return False
        source = resolved[0].get("source")
        source_item = (
            self.experiment.get(str(source.get("item_id", "")))
            if isinstance(source, dict)
            else None
        )
        return source_item is not None and source_item.stack is not None

    @staticmethod
    def _store_analysis_metadata(item: ExperimentItem, metadata: dict) -> None:
        if item.profile is not None:
            item.profile.attrs[ANALYSIS_METADATA_KEY] = metadata
        elif item.stack is not None:
            item.stack.data_array.attrs[ANALYSIS_METADATA_KEY] = metadata

    def _sync_source_buttons(self, item_id: str, shown: bool) -> None:
        """The On image buttons of a saved profile's windows."""
        for profile_window in self._saved_profile_viewers_for_item(str(item_id)):
            if profile_window.chk_show_source.isChecked() != bool(shown):
                profile_window.chk_show_source.blockSignals(True)
                profile_window.chk_show_source.setChecked(bool(shown))
                profile_window.chk_show_source.blockSignals(False)

    def _store_profile_marks(self, source_item_id: str, records: list) -> None:
        """Keep what was done to saved profiles' marks on an image's drawing
        layer with the saved profiles: hidden or shown, color, style and
        label. A saved profile whose mark the window did not have yet is
        left as it is."""
        changed = False
        for record in records:
            if not (isinstance(record, dict) and record.get("kind") == PROFILE_KIND):
                continue
            item = self.experiment.get(str(record.get("source", "")))
            stored = self._stored_mark(item, source_item_id)
            if stored is None:
                continue
            before = stored[1]
            style = normalize_style(record.get("style"), PROFILE_STYLE)
            annotation = {
                key: value for key, value in before.items()
                if key not in ("style", "text")
            }
            annotation["color"] = style["line_color"]
            annotation["shown"] = not bool(record.get("hidden", False))
            changes = {
                key: value for key, value in style.items()
                if key != "line_color" and value != PROFILE_STYLE[key]
            }
            if changes:
                annotation["style"] = changes
            text = str(record.get("text", "")).strip()
            if text and text != str(record.get("default_text", "")):
                annotation["text"] = text
            if annotation == before:
                continue
            changed = True
            metadata = get_analysis_metadata(item)
            metadata[ANALYSIS_ANNOTATION_KEY] = annotation
            self._store_analysis_metadata(item, metadata)
            if annotation["shown"] != bool(before.get("shown", False)):
                self._sync_source_buttons(item.item_id, annotation["shown"])
            if annotation["color"] != before.get("color"):
                self._recolor_saved_profile(item, annotation["color"])
        if changed:
            self._mark_experiment_dirty("profile_marks")

    def _recolor_saved_profile(self, item: ExperimentItem, color: str) -> None:
        """A saved profile's curve takes the new color of its mark: in its
        windows and in the saved-profiles overview of its image."""
        for profile_window in self._saved_profile_viewers_for_item(item.item_id):
            profile_window._profile_graph_set_target_color("main", color)
        for display in self._stack_displays_for_item(item.item_id):
            display.set_analysis_annotation(available=True, color=color)
        metadata = get_analysis_metadata(item) or {}
        source = metadata.get("source", {})
        overview = self.saved_profile_overview_windows.get(
            str(source.get("item_id", "")) if isinstance(source, dict) else ""
        )
        if overview is not None:
            overview.set_profile_color(item.item_id, color)

    def show_analysis_geometry(self, item_id: str) -> None:
        self.set_analysis_geometry_visible(item_id, True)

    def set_analysis_geometry_visible(
        self,
        item_id: str,
        visible: bool,
    ) -> None:
        """Show a saved profile's mark on its image (opening the image) or
        hide it; the saved profile keeps which."""
        analysis_item = self.experiment.get(str(item_id))
        if analysis_item is None:
            return
        resolved = self._analysis_annotation(analysis_item)
        if resolved is None:
            return
        metadata, annotation = resolved
        source = metadata.get("source", {})
        source_id = (
            str(source.get("item_id", ""))
            if isinstance(source, dict)
            else ""
        )
        source_item = self.experiment.get(source_id)
        if source_item is None or source_item.stack is None:
            if visible:
                QMessageBox.information(
                    self,
                    "Source image unavailable",
                    "The source dataset for this profile is no longer "
                    "present in the experiment.",
                )
            self._sync_source_buttons(analysis_item.item_id, False)
            return
        if bool(annotation.get("shown", False)) != bool(visible):
            annotation["shown"] = bool(visible)
            self._store_analysis_metadata(analysis_item, metadata)
            self._mark_experiment_dirty("profile_marks")
        if visible and source_id not in self.stack_display_windows:
            self.display_experiment_item(source_id)
        self._refresh_source_annotations(source_id)
        self._sync_source_buttons(analysis_item.item_id, visible)
        if visible:
            display = self.stack_display_windows.get(source_id)
            if display is not None:
                display.raise_()
            self.statusBar().showMessage(
                f"Showing acquisition geometry for {analysis_item.name}."
            )

    def activate_experiment_item(self, item_id: str) -> None:
        """Backward-compatible alias: display and activate the dataset."""
        self.display_experiment_item(item_id)

    def remove_experiment_item(self, item_id: str) -> None:
        self.remove_experiment_items([item_id])

    def remove_experiment_items(self, item_ids: list[str]) -> None:
        ordered_ids = list(dict.fromkeys(str(item_id) for item_id in item_ids))
        items = [
            item
            for item_id in ordered_ids
            if (item := self.experiment.get(item_id)) is not None
        ]
        if not items:
            return
        selected_ids = {item.item_id for item in items}
        if (
            self._alignment_running
            and self._alignment_target_id in selected_ids
        ):
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing the "
                "selected data.",
            )
            return
        # A backup can only restore its source, so it goes with it.
        backups: list[ExperimentItem] = []
        for item in items:
            backup = self.experiment.backup_for(item.item_id)
            if (
                backup is not None
                and backup.item_id not in selected_ids
                and all(other.item_id != backup.item_id for other in backups)
            ):
                backups.append(backup)
        if len(items) == 1:
            prompt = f"Remove '{items[0].name}' from this experiment?"
            if backups:
                prompt += f" Its backup '{backups[0].name}' is removed too."
        else:
            with_backups = (
                f", with {len(backups)} backup(s)" if backups else ""
            )
            prompt = (
                f"You are about to remove {len(items)} datasets from this "
                f"experiment{with_backups}. Do you want to proceed?"
            )
        answer = QMessageBox.question(
            self,
            "Remove selected datasets",
            prompt,
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._remove_items_now(items + backups)

    def _remove_items_now(self, items: list[ExperimentItem]) -> None:
        """Remove datasets and close every window that shows them."""
        selected_ids = {item.item_id for item in items}
        affected_profile_sources = {
            str(source.get("item_id", ""))
            for item in items
            if isinstance((metadata := get_analysis_metadata(item)), dict)
            and isinstance((source := metadata.get("source")), dict)
            and source.get("item_id")
        }
        windows = [
            window
            for item in items
            for window in self._stack_displays_for_item(item.item_id)
        ]
        profile_viewers = [
            viewer
            for item in items
            for viewer in self._saved_profile_viewers_for_item(item.item_id)
        ]
        for item in items:
            self._transient_auto_delete_pending.discard(item.item_id)
            self._close_tool_windows_for_item(item.item_id)
            self.experiment.remove(item.item_id)
        for window in windows:
            window.close()
        for viewer in profile_viewers:
            if viewer is not None:
                viewer.close()
        if self.active_window_id in selected_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        for source_id in affected_profile_sources:
            self._refresh_saved_profiles_for_source(source_id)
        self._refresh_browser()
        self._mark_experiment_dirty("remove_items")
        self.statusBar().showMessage(
            f"Removed {len(items)} dataset(s) from the experiment."
        )

    def _tool_windows_for_item(self, item_id: str) -> list:
        """Edit data and analysis windows working on a dataset (they hold
        its data, so deleting it frees nothing while they are open)."""
        item_id = str(item_id)
        windows = []
        editor = self._data_editors.get(item_id)
        if editor is not None and not sip.isdeleted(editor):
            windows.append(editor)
        rotation = self.image_rotation_windows.get(item_id)
        if rotation is not None and not sip.isdeleted(rotation):
            windows.append(rotation)
        for collection, attribute in (
            (self.particle_analysis_windows, "item_id"),
            (self.pca_background_windows, "item_id"),
            (self.spectral_pca_windows, "source_id"),
        ):
            windows.extend(
                window
                for window in collection
                if str(getattr(window, attribute, "")) == item_id
                and not sip.isdeleted(window)
            )
        return windows

    def _close_tool_windows_for_item(self, item_id: str) -> None:
        for window in self._tool_windows_for_item(item_id):
            if isinstance(window, DataEditorWindow):
                window.discard_changes()  # the dataset is being removed
            window.close()

    # ---------------------------------------------------- cleanup experiment
    def _dataset_displayed(self, item_id: str) -> bool:
        return bool(
            self._stack_displays_for_item(item_id)
            or self._saved_profile_viewers_for_item(item_id)
            or self._tool_windows_for_item(item_id)
        )

    def cleanup_experiment(self) -> None:
        """Operations > Cleanup experiment: list large datasets and delete the
        ticked ones; displayed ones are kept unless forced."""
        last = self.settings.value("cleanup/threshold_mb", 100.0)
        try:
            last = float(last)
        except (TypeError, ValueError):
            last = 100.0
        threshold, accepted = QInputDialog.getDouble(
            self,
            "Cleanup experiment",
            "List datasets using more than this much memory (MB):",
            last,
            0.0,
            1e9,
            1,
        )
        if not accepted:
            return
        self.settings.setValue("cleanup/threshold_mb", float(threshold))
        candidates = [
            {
                "item_id": item.item_id,
                "name": item.name,
                "path": self.experiment.item_path(item.item_id),
                "size_mb": self.experiment.item_nbytes(item.item_id) / 1e6,
                "shape": "×".join(
                    str(n)
                    for n in (
                        item.stack.data.shape
                        if item.stack is not None
                        else item.profile.shape
                    )
                ),
                "displayed": self._dataset_displayed(item.item_id),
            }
            for item in self.experiment.items()
            if self.experiment.item_nbytes(item.item_id) / 1e6 > threshold
        ]
        if not candidates:
            QMessageBox.information(
                self,
                "Cleanup experiment",
                f"No datasets are larger than {threshold:g} MB.",
            )
            return
        candidates.sort(key=lambda entry: entry["size_mb"], reverse=True)
        dialog = CleanupExperimentDialog(candidates, threshold, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._delete_cleanup_selection(dialog.checked_ids(), dialog.force_delete_displayed())

    def _delete_cleanup_selection(self, item_ids: list[str], force: bool) -> None:
        items = [
            item for item_id in item_ids
            if (item := self.experiment.get(item_id)) is not None
        ]
        if not items:
            return
        displayed = [item for item in items if self._dataset_displayed(item.item_id)]
        total_mb = sum(self.experiment.item_nbytes(item.item_id) for item in items) / 1e6
        details = (
            f"{len(displayed)} of them are displayed: their windows will be "
            "closed and they will be deleted."
            if force
            else f"{len(displayed)} of them are displayed and will be kept."
        ) if displayed else ""
        answer = QMessageBox.question(
            self,
            "Delete datasets",
            f"Are you sure you want to delete {len(items)} dataset(s) "
            f"({total_mb:.1f} MB) from the experiment?\n\n{details}".rstrip()
            + "\n\nThe removal becomes permanent when you save the experiment.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        kept_displayed = []
        kept_busy = []
        to_delete = []
        for item in items:
            if self._alignment_running and item.item_id == self._alignment_target_id:
                kept_busy.append(item)  # drift correction is using it
            elif item in displayed and not force:
                kept_displayed.append(item)
            else:
                to_delete.append(item)
        freed_mb = sum(self.experiment.item_nbytes(item.item_id) for item in to_delete) / 1e6
        if to_delete:
            self._remove_items_now(to_delete)

        def names(kept: list) -> str:
            return ", ".join(item.name for item in kept[:5]) + ("…" if len(kept) > 5 else "")

        message = f"Cleanup: deleted {len(to_delete)} dataset(s), {freed_mb:.1f} MB."
        if kept_displayed:
            message += f" Kept {len(kept_displayed)} displayed: {names(kept_displayed)}."
        if kept_busy:
            message += f" Kept {names(kept_busy)}: drift correction is using it."
        self.notify(message, 8000)

    def remove_experiment_folder(self, folder_id: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None or folder.folder_id == self.experiment.root_folder_id:
            return
        item_ids = self.experiment.descendant_item_ids(folder.folder_id)
        if self._alignment_running and self._alignment_target_id in item_ids:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing this folder.",
            )
            return
        if self.experiment.folder_has_contents(folder.folder_id):
            answer = QMessageBox.question(
                self,
                "Remove data folder",
                (
                    f"Remove '{folder.name}' and all of its contents from this "
                    "experiment?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        removed_folders, removed_items = self.experiment.remove_folder(
            folder.folder_id
        )
        affected_profile_sources = {
            str(source.get("item_id", ""))
            for item in removed_items
            if isinstance((metadata := get_analysis_metadata(item)), dict)
            and isinstance((source := metadata.get("source")), dict)
            and source.get("item_id")
        }
        for item in removed_items:
            self._transient_auto_delete_pending.discard(item.item_id)
            for window in self._stack_displays_for_item(item.item_id):
                window.close()
            for profile_viewer in self._saved_profile_viewers_for_item(
                item.item_id
            ):
                profile_viewer.close()
        removed_ids = {item.item_id for item in removed_items}
        if self.active_window_id in removed_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        for source_id in affected_profile_sources:
            self._refresh_saved_profiles_for_source(source_id)
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        self._mark_experiment_dirty("remove_folder")
        self.statusBar().showMessage(
            f"Removed {len(removed_folders)} folder(s) and {len(removed_items)} dataset(s)."
        )

    def _on_display_closed(self, item_id: str) -> None:
        window = self.stack_display_windows.get(str(item_id))
        if window is not None:
            self._on_display_instance_closed(window)

    def _on_display_instance_closed(
        self,
        window: StackDisplayWindow,
    ) -> None:
        """Unregister one display without affecting sibling instances."""
        palette = self.drawing_palette
        if palette is not None and palette.layer is window.viewer.drawing_layer:
            palette.set_layer(None)  # until another image window is active
        if self.angle_histogram_window is not None:
            self.angle_histogram_window.forget(window)
        item_id = str(window.item_id)
        display_id = str(getattr(window, "display_id", item_id))
        self._unlink_view(display_id)
        is_primary = self.stack_display_windows.get(item_id) is window
        if is_primary:
            self.stack_display_windows.pop(item_id, None)
        else:
            self.additional_stack_display_windows.pop(display_id, None)
        if is_primary:
            replacement_id = next(
                (
                    candidate_id
                    for candidate_id, candidate
                    in self.additional_stack_display_windows.items()
                    if candidate.item_id == item_id
                ),
                None,
            )
            if replacement_id is not None:
                replacement = self.additional_stack_display_windows.pop(
                    replacement_id
                )
                replacement.display_id = item_id
                self.stack_display_windows[item_id] = replacement
                self._remap_linked_view_key(replacement_id, item_id)
        if self._active_stack_display_window is window:
            self._active_stack_display_window = None
        if self._stack_displays_for_item(item_id):
            if self.active_window_id == item_id:
                replacement = self.stack_display_windows.get(item_id)
                if replacement is not None:
                    self._set_active_window(item_id, replacement)
            return
        self._close_live_profiles_for_closed_source(item_id)
        xps_window = self.xps_profile_windows.pop(item_id, None)
        if xps_window is not None:
            self._workplace_spaces_state()["assignments"].pop(
                f"live_profile:xps:{item_id}",
                None,
            )
            if xps_window.isVisible():
                xps_window.close()
            if self.xps_profile_window is xps_window:
                self.xps_profile_window = None
                remaining = self._iter_xps_profile_windows()
                self.xps_profile_window = remaining[0] if remaining else None
        self._unlink_view(item_id)
        item = self.experiment.get(item_id)
        auto_delete_pending = (
            item_id in self._transient_auto_delete_pending
        )
        self._transient_auto_delete_pending.discard(item_id)
        remove_transient = (
            auto_delete_pending
            and item is not None
            and item.kind == "transient stack"
            and self._is_transient_generated_name(item.name)
        )
        if remove_transient:
            removed = self.experiment.remove(item_id)
            if self.active_window_id == item_id:
                self.active_window_id = None
                self.processing.set_active_target(None, None)
            else:
                self._sync_processing_target()
            self._refresh_browser()
            if removed is not None:
                self.statusBar().showMessage(
                    f"Deleted transient stack {removed.name}."
                )
            return
        if self.active_window_id == item_id:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
            self._refresh_browser()

    @staticmethod
    def _is_transient_generated_name(name: str) -> bool:
        return re.fullmatch(r"ath_tr_stack(?:_\d+)?", str(name)) is not None

    def _on_saved_profile_instance_closed(
        self,
        window: SavedProfileWindow,
    ) -> None:
        self.saved_profile_registry.unregister(window)

    def _sync_processing_target(self) -> None:
        item, window = self._target_for_id(self.active_window_id)
        active_display_key = self._display_key_for_window(
            self._active_stack_display_window
        )
        self.processing.set_linked_view_active(
            active_display_key in self._linked_views
        )
        if item is None or window is None or item.kind == "backup":
            self.processing.set_active_target(None, None)
            self.processing.set_metadata_rotation_applied(False)
            self._sync_manual_drift_controls(None, None)
            return
        metadata_rotation_applied = self._metadata_rotation_can_undo(item)
        self.processing.set_active_target(
            item,
            self._alignment_reference_frame_for_target(
                item.item_id,
                window.current_index,
            ),
            backup_available=(
                self.experiment.backup_for(item.item_id) is not None
            ),
            interactive_preview=(
                item.item_id in self._interactive_xmcd_items
            ),
            roi_available=window.viewer.has_roi(),
        )
        self.processing.set_metadata_rotation_applied(
            metadata_rotation_applied
        )
        if item.item_id in self._interactive_xmcd_items:
            self._sync_manual_drift_controls(None, None)
        else:
            self._sync_manual_drift_controls(item, window)

    def _metadata_rotation_can_undo(self, item: ExperimentItem) -> bool:
        if item.stack is None or self.experiment.backup_for(item.item_id) is None:
            return False
        history = item.stack.data_array.attrs.get(
            IMAGE_OPERATIONS_METADATA_KEY,
            [],
        )
        if isinstance(history, dict):
            history = [history]
        if not isinstance(history, (list, tuple)) or not history:
            return False
        latest = history[-1]
        return (
            isinstance(latest, dict)
            and latest.get("operation") == "rotate_image_from_metadata"
        )

    def _set_active_window(
        self,
        item_id: str,
        window: StackDisplayWindow | InteractiveXMCDWindow | None = None,
    ) -> None:
        if window is None:
            item, window = self._target_for_id(item_id)
        else:
            item = (
                self.experiment.get(item_id)
                or self._interactive_xmcd_items.get(item_id)
            )
        if item is None or window is None:
            return
        self.active_window_id = item_id
        self._last_measurement_surface = "image"
        self._active_stack_display_window = (
            window if isinstance(window, StackDisplayWindow) else None
        )
        self._retarget_drawing_palette()
        self._retarget_angle_histogram()
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                window if isinstance(window, StackDisplayWindow) else None
            )
            in self._linked_views
        )
        for _candidate_id, candidate in self._all_stack_display_entries():
            candidate.set_active_indicator(candidate is window)
        if item.kind == "backup":
            self.processing.set_active_target(None, None)
            self.processing.set_metadata_rotation_applied(False)
            self._sync_manual_drift_controls(None, None)
            self._update_browser_active_item(item_id)
            self.statusBar().showMessage(
                f"Viewing protected backup: {item.name}"
            )
            return
        self.processing.set_active_target(
            item,
            self._alignment_reference_frame_for_target(
                item.item_id,
                window.current_index,
            ),
            backup_available=(
                self.experiment.backup_for(item.item_id) is not None
            ),
            interactive_preview=(
                item.item_id in self._interactive_xmcd_items
            ),
            roi_available=window.viewer.has_roi(),
        )
        self.processing.set_metadata_rotation_applied(
            self._metadata_rotation_can_undo(item)
        )
        if item.item_id in self._interactive_xmcd_items:
            self._sync_manual_drift_controls(None, None)
        else:
            self._sync_manual_drift_controls(item, window)
        if self._alignment_running:
            self.processing.set_alignment_running(True)

        if self.processing.chk_alignment_roi.isChecked():
            window.show_roi(True)
        self.processing.chk_profile_roi.blockSignals(True)
        self.processing.chk_profile_roi.setChecked(window.viewer.has_roi())
        self.processing.chk_profile_roi.blockSignals(False)
        self.processing.chk_operations_roi.blockSignals(True)
        self.processing.chk_operations_roi.setChecked(
            window.viewer.has_roi()
        )
        self.processing.chk_operations_roi.blockSignals(False)
        self.processing.chk_line_roi.blockSignals(True)
        self.processing.chk_line_roi.setChecked(
            window.viewer.has_line_profile_roi()
        )
        self.processing.chk_line_roi.blockSignals(False)
        if item.item_id not in self._interactive_xmcd_items:
            self._update_browser_active_item(item_id)
        self.statusBar().showMessage(f"Operations target: {item.name}")

    def _mark_alignment_reference_user_set(self, *_args) -> None:
        self._alignment_reference_user_set = True

    def _alignment_reference_frame_for_target(
        self,
        item_id: str,
        current_index: int,
    ) -> int | None:
        if self._alignment_reference_target_id != str(item_id):
            self._alignment_reference_target_id = str(item_id)
            self._alignment_reference_user_set = False
        if self._alignment_reference_user_set:
            return None
        return int(current_index)

    def _sync_alignment_reference_to_frame(
        self,
        item_id: str,
        current_index: int,
    ) -> None:
        reference_frame = self._alignment_reference_frame_for_target(
            item_id,
            current_index,
        )
        if reference_frame is None:
            return
        self.processing.spin_reference.blockSignals(True)
        try:
            self.processing.spin_reference.setValue(
                max(
                    self.processing.spin_reference.minimum(),
                    min(
                        int(reference_frame),
                        self.processing.spin_reference.maximum(),
                    ),
                )
            )
        finally:
            self.processing.spin_reference.blockSignals(False)

    def _update_browser_active_item(self, item_id: str) -> None:
        """Update active styling without touching accessible selection state."""
        self.workspace.set_active_item(item_id)

    def _target_for_id(
        self,
        item_id: str | None,
    ) -> tuple[
        ExperimentItem | None,
        StackDisplayWindow | InteractiveXMCDWindow | None,
    ]:
        target_id = str(item_id or "")
        item = self.experiment.get(target_id)
        window = (
            self._active_stack_display_window
            if (
                self._active_stack_display_window is not None
                and self._active_stack_display_window.item_id == target_id
            )
            else self.stack_display_windows.get(target_id)
        )
        if item is not None and window is not None:
            return item, window
        return (
            self._interactive_xmcd_items.get(target_id),
            self._interactive_xmcd_windows.get(target_id),
        )

    def _active_context(
        self,
        *,
        show_message: bool = True,
    ) -> tuple[
        ExperimentItem,
        StackDisplayWindow | InteractiveXMCDWindow,
    ] | None:
        item, window = self._target_for_id(self.active_window_id)
        if item is None or window is None:
            if show_message:
                QMessageBox.information(
                    self,
                    "No active image",
                    "Display an image and bring its window to the front first.",
                )
            return None
        if item.kind == "backup":
            if show_message:
                QMessageBox.information(
                    self,
                    "Backup is protected",
                    "Make a copy of regular data for processing.",
                )
            return None
        return item, window

    def _refresh_browser(self, select_id: str | None = None) -> None:
        self.workspace.refresh_experiment(
            self.experiment,
            self.active_window_id,
        )
        if select_id is not None:
            if not self.workspace.reveal_node("dataset", select_id):
                self.workspace.reveal_node("folder", select_id)
        self._refresh_browser_preview()
        self._sync_folder_note_windows()
        self._schedule_modified_marker()
        self._update_saved_drift_selection()
        self._refresh_sum_rule_sources()

    def _refresh_browser_preview(self) -> None:
        self.workspace._update_preview()

    def _rebind_script_session(self) -> None:
        self.script_session.experiment = self.experiment
        self.script_session.project_path = self.project_path

    def _on_script_dataset_changed(
        self,
        item: ExperimentItem | None,
    ) -> None:
        self._mark_experiment_dirty("script_dataset_changed")
        removed = item is not None and self.experiment.get(item.item_id) is None
        if removed:
            # Killed from the console: close its windows.
            for window in self._stack_displays_for_item(item.item_id):
                window.close()
            for viewer in self._saved_profile_viewers_for_item(item.item_id):
                viewer.close()
        elif item is not None:
            self._refresh_views_of_item(item)
        self._refresh_browser(
            select_id=item.item_id if item is not None and not removed else None
        )
        if item is not None:
            self.statusBar().showMessage(
                f"Console {'removed' if removed else 'updated'} {item.name}"
            )

    def _refresh_views_of_item(self, item: ExperimentItem) -> None:
        """A dataset changed in place: open windows show the new values."""
        if item.stack is not None:
            for window in self._stack_displays_for_item(item.item_id):
                window.set_stack(item.stack, item.name)
        elif item.profile is not None:
            viewers = self._saved_profile_viewers_for_item(item.item_id)
            for viewer in viewers:
                viewer.close()
            if viewers:
                self.display_saved_profile(item)
        if self.active_window_id == item.item_id:
            self._sync_processing_target()

    # -------------------------------------------------------------- edit data
    def show_data_editor(self, item_id: str) -> None:
        """Data Browser > Edit data...: a table of the dataset's values."""
        item = self.experiment.get(str(item_id))
        if item is None or (item.stack is None and item.profile is None):
            return
        existing = self._data_editors.get(item.item_id)
        if existing is not None:
            try:
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                self._data_editors.pop(item.item_id, None)
        if item.stack is not None:
            data_array = item.stack.data_array
            values = np.asarray(item.stack.data)
            coordinates = {
                axis: np.asarray(data_array.coords[axis].values)
                for axis in ("z", "y", "x")
            }
            displays = self._stack_displays_for_item(item.item_id)
            start_layer = int(displays[0].current_index) if displays else 0
        else:
            profile = item.profile
            values = np.asarray(profile.values)
            coordinates = {"x": np.asarray(profile.coords[profile.dims[0]].values)}
            start_layer = 0
        if np.iscomplexobj(values):
            QMessageBox.information(
                self,
                "Edit data",
                f"{item.name} holds complex values, which Edit data cannot show.",
            )
            return
        signature_box = [item.change_signature()]
        # 4D data: the editor shows (and Apply writes) the current chunk.
        chunk = item.current_chunk if item.is_4d else None
        title = item.name if chunk is None else f"{item.name} (chunk {chunk})"
        editor = DataEditorWindow(
            title,
            values,
            coordinates,
            lambda edited, changed, key=item.item_id, box=signature_box, chunk=chunk: (
                self._apply_data_edits(key, edited, changed, box, chunk=chunk)
            ),
            start_layer=start_layer,
            parent=self,
        )
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        # A bound method on "closed" (not a lambda on "destroyed", which
        # could run during teardown after self is gone).
        editor.closed.connect(self._forget_data_editor)
        self._data_editors[item.item_id] = editor
        place_beside(editor, self)
        editor.show()

    def _forget_xmld_inspection_window(self, window) -> None:
        if window in self.xmld_inspection_windows:
            self.xmld_inspection_windows.remove(window)

    def _forget_data_editor(self, editor) -> None:
        for item_id, value in list(self._data_editors.items()):
            if value is editor:
                self._data_editors.pop(item_id, None)

    def _apply_data_edits(
        self,
        item_id: str,
        values: np.ndarray,
        changed: int,
        signature_box: list,
        *,
        chunk: int | None = None,
    ) -> bool:
        """Write the editor's values to the dataset (Apply).

        ``values`` is a new array made by the editor; it becomes the
        dataset's data without another copy."""
        item = self.experiment.get(item_id)
        if item is None:
            QMessageBox.warning(
                self, "Edit data", "This dataset is no longer in the experiment."
            )
            return False
        if self._alignment_running and self._alignment_target_id == item_id:
            QMessageBox.information(
                self, "Edit data", "Wait for drift correction to finish."
            )
            return False
        if item.change_signature() != signature_box[0]:
            answer = QMessageBox.question(
                self,
                "Edit data",
                f"{item.name} was changed elsewhere since the editor opened. "
                "Overwrite it with the values in the editor?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        target_stack = item.stack
        if chunk is not None and item.is_4d and chunk < item.full_stack.n_chunks:
            target_stack = item.full_stack.chunk(chunk)
        current_shape = (
            target_stack.data.shape if target_stack is not None else item.profile.shape
        )
        if tuple(values.shape) != tuple(current_shape):
            QMessageBox.warning(
                self,
                "Edit data",
                f"{item.name} is now "
                + "×".join(str(n) for n in current_shape)
                + ", the editor shows "
                + "×".join(str(n) for n in values.shape)
                + ". Close Edit data and open it again to edit the new data.",
            )
            return False
        changed = int(changed)
        if target_stack is not None:
            result = ImageStack.from_xarray(
                target_stack.data_array.copy(deep=True, data=values),
                name=item.name,
                source_path=target_stack.source_path,
            )
            self._record_image_operation(
                result,
                item,
                "edit_data",
                function_name="edit_data",
                changed_values=changed,
                **({"chunks": [int(chunk)]} if target_stack.chunk_info is not None else {}),
            )
            if target_stack.chunk_info is not None:
                self.experiment.update_stack(
                    item.item_id,
                    item.full_stack.with_chunk(target_stack.chunk_info.index, result),
                    update_name=False,
                    whole=True,
                )
            else:
                self.experiment.update_stack(item.item_id, result, update_name=False)
        else:
            edited = item.profile.copy(deep=True, data=values)
            edited.attrs = append_operation_name(dict(edited.attrs), "edit_data")
            item.profile = edited
            self.experiment.touch(item.item_id)
        signature_box[0] = item.change_signature()
        self._refresh_views_of_item(item)
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty("edit_data")
        self.statusBar().showMessage(f"Edited {changed} value(s) in {item.name}.")
        return True

    def toggle_python_console(self) -> None:
        """Show the Python console, or close it when it is already open."""
        window = self.python_console_window
        if window is not None and window.isVisible():
            window.close()
            return
        self.show_python_console()

    def show_python_console(self) -> None:
        if self.python_console_window is None:
            self.python_console_window = PythonConsoleWindow(
                self.script_session,
                self,
            )
        show_remembered(
            self.python_console_window,
            "python_console",
            self,
            activate=True,
        )

    def start_jupyter_kernel(self) -> None:
        try:
            connection_file = self.jupyter_kernel.start()
        except Exception as exc:
            logger.exception("Jupyter kernel start failed")
            QMessageBox.information(
                self,
                "Jupyter support",
                str(exc),
            )
            return
        self.action_start_jupyter.setEnabled(False)
        self.action_copy_jupyter_command.setEnabled(True)
        self.action_stop_jupyter.setEnabled(True)
        QApplication.clipboard().setText(
            self.jupyter_kernel.connection_command()
        )
        QMessageBox.information(
            self,
            "Jupyter kernel started",
            (
                f"Connection file:\n{connection_file}\n\n"
                "A jupyter console connection command has been copied "
                "to the clipboard. The live namespace contains session, "
                "data, np, and xr."
            ),
        )

    def copy_jupyter_connection_command(self) -> None:
        try:
            command = self.jupyter_kernel.connection_command()
        except RuntimeError as exc:
            QMessageBox.information(self, "Jupyter support", str(exc))
            return
        QApplication.clipboard().setText(command)
        self.statusBar().showMessage(
            "Copied Jupyter connection command"
        )

    def stop_jupyter_kernel(self) -> None:
        self.jupyter_kernel.stop()
        self.action_start_jupyter.setEnabled(True)
        self.action_copy_jupyter_command.setEnabled(False)
        self.action_stop_jupyter.setEnabled(False)
        self.statusBar().showMessage("Stopped Jupyter kernel")

    def show_active_roi(self, visible: bool) -> None:
        context = self._active_context(show_message=visible)
        if context is None:
            if visible:
                self.processing.chk_profile_roi.blockSignals(True)
                self.processing.chk_profile_roi.setChecked(False)
                self.processing.chk_profile_roi.blockSignals(False)
                self.processing.chk_operations_roi.blockSignals(True)
                self.processing.chk_operations_roi.setChecked(False)
                self.processing.chk_operations_roi.blockSignals(False)
            return
        _, window = context
        window.show_roi(visible)
        for checkbox in (
            self.processing.chk_profile_roi,
            self.processing.chk_operations_roi,
        ):
            checkbox.blockSignals(True)
            checkbox.setChecked(visible)
            checkbox.blockSignals(False)
        if not visible and self.processing.chk_alignment_roi.isChecked():
            self.processing.chk_alignment_roi.blockSignals(True)
            self.processing.chk_alignment_roi.setChecked(False)
            self.processing.chk_alignment_roi.blockSignals(False)
        elif visible and not self.processing.chk_alignment_roi.isChecked():
            self.processing.chk_alignment_roi.blockSignals(True)
            self.processing.chk_alignment_roi.setChecked(True)
            self.processing.chk_alignment_roi.blockSignals(False)

    def save_active_roi_view(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        visible_x, visible_y = display.viewer.plot.vb.viewRange()
        x_range = tuple(sorted(float(value) for value in visible_x))
        y_range = tuple(sorted(float(value) for value in visible_y))
        if x_range[0] == x_range[1] or y_range[0] == y_range[1]:
            QMessageBox.warning(
                self,
                "Invalid view",
                "The saved view must have non-zero width and height.",
            )
            return
        self._saved_roi_view = {
            "x_range": x_range,
            "y_range": y_range,
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
        }
        self.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ] = dict(self._saved_roi_view)
        self.processing.set_roi_view_saved(True)
        self.statusBar().showMessage(
            f"Saved view from {item.name}: "
            f"x={x_range}, y={y_range}."
        )

    def _image_display_defaults(self) -> dict:
        """Load the persisted image-window display preferences."""
        value = self.settings.value(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            "",
        )
        if isinstance(value, dict):
            return dict(value)
        if not isinstance(value, str) or not value:
            return {}
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(decoded) if isinstance(decoded, dict) else {}

    def save_active_image_display_defaults(self) -> None:
        """Persist the active image window's display preferences."""
        context = self._active_context()
        if context is None:
            return
        item, display = context
        if not isinstance(display, StackDisplayWindow):
            QMessageBox.information(
                self,
                "Image window required",
                "Activate a regular displayed image window first.",
            )
            return
        defaults = display.display_defaults()
        self.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps(defaults, sort_keys=True),
        )
        self.settings.sync()
        self.processing.set_image_display_defaults_available(True)
        self.notify(
            "Grabbed window settings as default from "
            f"{item.name if item is not None else 'active image'}."
        )

    def _visible_stack_display_windows(self) -> list[StackDisplayWindow]:
        displays = []
        for _display_id, window in self._all_stack_display_entries():
            try:
                if window.isVisible():
                    displays.append(window)
            except RuntimeError:
                continue
        return displays

    def apply_image_display_defaults(self) -> None:
        """Apply persisted image-window defaults to active or visible windows."""
        defaults = self._image_display_defaults()
        if not defaults:
            QMessageBox.information(
                self,
                "No window defaults",
                "Grab window settings as default before applying them.",
            )
            return
        shift = bool(
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        )
        if shift:
            displays = self._visible_stack_display_windows()
            if not displays:
                QMessageBox.information(
                    self,
                    "No visible image windows",
                    "There are no visible image windows to update.",
                )
                return
        else:
            context = self._active_context()
            if context is None:
                return
            _item, display = context
            if not isinstance(display, StackDisplayWindow):
                QMessageBox.information(
                    self,
                    "Image window required",
                    "Activate a regular displayed image window first.",
                )
                return
            displays = [display]

        for display in displays:
            display.apply_display_defaults(defaults)
        scope = "visible image window(s)" if shift else "active image window"
        self.notify(f"Applied window settings to {len(displays)} {scope}.")

    def _validated_saved_roi_view(
        self,
    ) -> tuple[
        tuple[float, float],
        tuple[float, float],
        dict,
    ] | None:
        roi_view = self._saved_roi_view
        if roi_view is None:
            QMessageBox.information(
                self,
                "No saved view",
                "Save a view before applying it.",
            )
            self.processing.set_roi_view_saved(False)
            return None
        try:
            x_range = tuple(float(value) for value in roi_view["x_range"])
            y_range = tuple(float(value) for value in roi_view["y_range"])
            expected_units = dict(roi_view["axis_units"])
        except (KeyError, TypeError, ValueError):
            QMessageBox.warning(
                self,
                "Invalid saved view",
                "The saved view metadata is incomplete.",
            )
            return None
        if len(x_range) != 2 or len(y_range) != 2:
            QMessageBox.warning(
                self,
                "Invalid saved view",
                "The saved view metadata is incomplete.",
            )
            return None
        return x_range, y_range, expected_units

    def apply_saved_roi_view(self, visible_only: bool = False) -> None:
        saved_view = self._validated_saved_roi_view()
        if saved_view is None:
            return
        x_range, y_range, expected_units = saved_view
        if visible_only:
            self._apply_saved_roi_view_to_visible(
                x_range,
                y_range,
                expected_units,
            )
            return
        context = self._active_context()
        if context is None:
            return
        item, display = context
        actual_units = {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        }
        if actual_units != expected_units:
            QMessageBox.warning(
                self,
                "Incompatible view units",
                "The target axes use different units from the saved "
                f"view ({actual_units!r} instead of {expected_units!r}).",
            )
            return
        display.apply_roi_view(x_range, y_range)
        self.statusBar().showMessage(
            f"Applied saved view to {item.name}."
        )

    def _apply_saved_roi_view_to_visible(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        expected_units: dict,
    ) -> None:
        applied = 0
        skipped = 0
        for display in self._visible_stack_display_windows():
            item = self.experiment.get(str(display.item_id))
            if item is None or item.stack is None:
                continue
            actual_units = {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            }
            if actual_units != expected_units:
                skipped += 1
                continue
            display.apply_roi_view(x_range, y_range)
            applied += 1

        message = f"Applied saved view to {applied} visible window(s)."
        if skipped:
            message += f" Skipped {skipped} with incompatible axis units."
        self.statusBar().showMessage(message)

    def toggle_linked_view(self) -> None:
        source_window = self._active_stack_display_window
        source_id = self._display_key_for_window(source_window)
        source_item = (
            self.experiment.get(str(source_window.item_id))
            if source_window is not None
            else None
        )
        if source_window is None or source_item is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return
        if source_id in self._linked_views:
            linked_id = self._linked_views[source_id]
            linked_window = self._stack_display_for_key(linked_id)
            linked_item = (
                self.experiment.get(str(linked_window.item_id))
                if linked_window is not None
                else self.experiment.get(linked_id)
            )
            self._unlink_view(source_id)
            self.processing.set_linked_view_active(False)
            self.statusBar().showMessage(
                "Unlinked view from "
                f"{linked_item.name if linked_item is not None else linked_id}."
            )
            return

        source_units = {
            "x": source_item.stack.axis_units("x"),
            "y": source_item.stack.axis_units("y"),
        }
        candidates = []
        for item_id, window in self._all_stack_display_entries():
            if item_id == source_id or item_id in self._linked_views:
                continue
            item = self.experiment.get(str(window.item_id))
            if item is None or item.stack is None:
                continue
            units = {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            }
            if units == source_units:
                candidates.append(
                    (
                        f"{item.name}  "
                        f"[{self.experiment.item_path(window.item_id)}]",
                        item_id,
                    )
                )
        if not candidates:
            QMessageBox.information(
                self,
                "No compatible window",
                "Display another unlinked image with matching X and Y axis "
                "units first.",
            )
            return
        labels = [label for label, _item_id in candidates]
        selected, accepted = QInputDialog.getItem(
            self,
            "Linked view",
            f"Link {source_item.name} to:",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        target_id = dict(candidates)[selected]
        self._link_views(source_id, target_id)

    def _link_views(self, first_id: str, second_id: str) -> None:
        self._unlink_view(first_id)
        self._unlink_view(second_id)
        for item_id in (first_id, second_id):
            window = self._stack_display_for_key(item_id)
            if window is not None:
                window.chk_tight_area.setChecked(False)
                window.chk_lock_aspect.setChecked(False)
        self._linked_views[first_id] = second_id
        self._linked_views[second_id] = first_id
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )
        self._on_linked_view_range_changed(first_id)
        first_window = self._stack_display_for_key(first_id)
        second_window = self._stack_display_for_key(second_id)
        first = (
            self.experiment.get(str(first_window.item_id))
            if first_window is not None
            else None
        )
        second = (
            self.experiment.get(str(second_window.item_id))
            if second_window is not None
            else None
        )
        self.statusBar().showMessage(
            "Linked views: "
            f"{first.name if first is not None else first_id} and "
            f"{second.name if second is not None else second_id}. "
            "Hold Shift while moving the mouse to compare positions."
        )

    def _unlink_view(self, item_id: str) -> None:
        source_id = str(item_id)
        linked_ids = {source_id}
        target_id = self._linked_views.get(source_id)
        if target_id is not None:
            linked_ids.add(str(target_id))
        changed = False
        while True:
            pass_changed = False
            for current_id, linked_id in list(self._linked_views.items()):
                current_id = str(current_id)
                linked_id = str(linked_id)
                if current_id in linked_ids or linked_id in linked_ids:
                    linked_ids.add(current_id)
                    linked_ids.add(linked_id)
                    self._linked_views.pop(current_id, None)
                    changed = True
                    pass_changed = True
            if not pass_changed:
                break
        if not changed:
            return
        for linked_id in linked_ids:
            window = self._stack_display_for_key(linked_id)
            if window is not None:
                window.viewer.hide_linked_view_marker()
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )

    def _remap_linked_view_key(self, old_key: str, new_key: str) -> None:
        old_id = str(old_key)
        new_id = str(new_key)
        if old_id == new_id or old_id not in self._linked_views:
            return
        target_id = self._linked_views.pop(old_id)
        self._linked_views[new_id] = target_id
        if self._linked_views.get(target_id) == old_id:
            self._linked_views[target_id] = new_id
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )

    def _clear_all_linked_views(self) -> None:
        for item_id in list(self._linked_views):
            self._unlink_view(item_id)
        self._linked_views.clear()
        self.processing.set_linked_view_active(False)

    def _on_linked_view_range_changed(self, source_id: str) -> None:
        if self._syncing_linked_view:
            return
        target_id = self._linked_views.get(str(source_id))
        source = self._stack_display_for_key(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if source is None or target is None:
            return
        x_range, y_range = source.viewer.plot.vb.viewRange()
        self._syncing_linked_view = True
        try:
            target.apply_roi_view(
                tuple(float(value) for value in x_range),
                tuple(float(value) for value in y_range),
            )
        finally:
            self._syncing_linked_view = False

    def _on_linked_cursor_moved(
        self,
        source_id: str,
        x: float,
        y: float,
    ) -> None:
        target_id = self._linked_views.get(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if target is not None:
            target.viewer.set_linked_view_marker(float(x), float(y))

    def _sync_linked_frame(
        self,
        source_id: str,
        index: int,
    ) -> None:
        if self._syncing_linked_frame:
            return
        target_id = self._linked_views.get(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if target is None:
            return
        target_index = max(0, min(int(index), target.stack.n_images - 1))
        if target.current_index == target_index:
            return
        self._syncing_linked_frame = True
        try:
            target.set_frame(target_index)
        finally:
            self._syncing_linked_frame = False

    def _on_linked_cursor_cleared(self, source_id: str) -> None:
        target_id = self._linked_views.get(str(source_id))
        for item_id in (str(source_id), str(target_id or "")):
            window = self._stack_display_for_key(item_id)
            if window is not None:
                window.viewer.hide_linked_view_marker()

    def show_alignment_roi(self, visible: bool) -> None:
        context = self._active_context(show_message=visible)
        if context is None:
            if visible:
                self.processing.chk_alignment_roi.blockSignals(True)
                self.processing.chk_alignment_roi.setChecked(False)
                self.processing.chk_alignment_roi.blockSignals(False)
            return
        _, window = context
        window.show_roi(visible)
        self.processing.chk_profile_roi.blockSignals(True)
        self.processing.chk_profile_roi.setChecked(visible)
        self.processing.chk_profile_roi.blockSignals(False)
        self.processing.chk_operations_roi.blockSignals(True)
        self.processing.chk_operations_roi.setChecked(visible)
        self.processing.chk_operations_roi.blockSignals(False)

    def show_active_line_roi(self, visible: bool) -> None:
        context = self._active_line_profile_source(show_message=visible)
        if context is None:
            if visible:
                self.processing.chk_line_roi.blockSignals(True)
                self.processing.chk_line_roi.setChecked(False)
                self.processing.chk_line_roi.blockSignals(False)
            return
        _, display = context
        if not visible:
            display.viewer.hide_line_profile_roi()
            return
        display.set_line_width(self.line_profile_width)
        if display.viewer.line_profile_is_defined():
            display.viewer.show_line_profile_roi()
            return
        display.start_line_roi(self.line_profile_width)
        self.statusBar().showMessage(
            "Press and drag in the active image window to draw a line ROI."
        )

    def _display_for_profile_window(
        self,
        window,
    ) -> StackDisplayWindow | InteractiveXMCDWindow | LineSliceWindow | None:
        display_id = str(getattr(window, "_source_display_id", "") or "")
        if display_id:
            if (
                self.line_slice_window is not None
                and display_id == self.line_slice_window.display_id
            ):
                return self.line_slice_window
            for candidate_id, candidate in self._all_stack_display_entries():
                if str(candidate_id) == display_id:
                    return candidate
            interactive = self._interactive_xmcd_windows.get(display_id)
            if interactive is not None:
                return interactive
        metadata = getattr(window, "_analysis_metadata", None)
        source_id = ""
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            if isinstance(source, dict):
                source_id = str(source.get("item_id", ""))
        if not source_id:
            source_id = str(
                getattr(window, "_source_display_item_id", "") or ""
            )
        if (
            source_id
            and self._active_stack_display_window is not None
            and self._active_stack_display_window.item_id == source_id
        ):
            return self._active_stack_display_window
        if source_id:
            display = self.stack_display_windows.get(source_id)
            if display is not None:
                return display
            for (
                _display_id,
                candidate,
            ) in self.additional_stack_display_windows.items():
                if candidate.item_id == source_id:
                    return candidate
            _item, interactive = self._target_for_id(source_id)
            if isinstance(interactive, InteractiveXMCDWindow):
                return interactive
        if (
            self.line_slice_window is not None
            and source_id == self.line_slice_window.item_id
        ):
            return self.line_slice_window
        return None

    @staticmethod
    def _profile_window_source_id(window) -> str:
        if window is None:
            return ""
        metadata = getattr(window, "_analysis_metadata", None)
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            if isinstance(source, dict):
                source_id = str(source.get("item_id", "") or "")
                if source_id:
                    return source_id
        return str(getattr(window, "_source_display_item_id", "") or "")

    def _close_live_profiles_for_closed_source(self, source_item_id: str) -> None:
        source_id = str(source_item_id)
        assignments = self._workplace_spaces_state()["assignments"]

        def close_window(key: str, window) -> None:
            if window is None:
                return
            if self._profile_window_source_id(window) != source_id:
                return
            assignments.pop(key, None)
            if window.isVisible():
                window.close()
            setattr(window, "_source_display_item_id", "")
            setattr(window, "_source_display_id", "")

        close_window("live_profile:z", self.z_profile_window)
        close_window("live_profile:t", self.t_profile_window)
        close_window("live_profile:line", self.line_profile_window)
        close_window("live_profile:plane", self.line_slice_window)

    def _clear_line_profile_overlay(self, window=None) -> None:
        profile_window = window or self.line_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if display is None:
            return
        display.viewer.clear_line_profile_roi()
        if display.item_id == self.active_window_id:
            self.processing.chk_line_roi.blockSignals(True)
            self.processing.chk_line_roi.setChecked(False)
            self.processing.chk_line_roi.blockSignals(False)

    def _clear_xps_profile_overlay(self, window=None) -> None:
        profile_window = window or self.xps_profile_window
        display = (
            self._display_for_profile_window(profile_window)
            if profile_window is not None
            else None
        )
        if display is None and self._active_stack_display_window is not None:
            display = self._active_stack_display_window
        if display is not None:
            display.viewer.clear_xps_scale_overlay()
            display.viewer.hide_xps_trace_marker()
        self._clear_line_profile_overlay(profile_window)

    def _clear_z_profile_overlay(self) -> None:
        profile_window = self.z_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if display is None:
            return
        display.viewer.clear_area_selection()
        if display.item_id == self.active_window_id:
            for checkbox in (
                self.processing.chk_profile_roi,
                self.processing.chk_operations_roi,
                self.processing.chk_alignment_roi,
            ):
                checkbox.blockSignals(True)
                checkbox.setChecked(False)
                checkbox.blockSignals(False)

    def _set_z_profile_source_frame(self, index: int) -> None:
        profile_window = self.z_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if display is None or not isinstance(display, StackDisplayWindow):
            return
        frame_index = max(0, min(int(index), display.stack.n_images - 1))
        display.set_frame(frame_index)

    def _set_xps_profile_source_frame(
        self,
        index: int,
        profile_window: XPSProfileWindow | None = None,
    ) -> None:
        profile_window = profile_window or self.xps_profile_window
        if profile_window is None:
            return
        self.xps_profile_window = profile_window
        display = self._display_for_profile_window(profile_window)
        if display is None:
            display = self._active_stack_display_window
        if display is None or not isinstance(display, StackDisplayWindow):
            return
        frame_index = max(0, min(int(index), display.stack.n_images - 1))
        display.set_frame(frame_index)
        self.plot_xps_profile(
            window=profile_window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    @staticmethod
    def _line_point_at_fraction(
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        fraction: float,
    ) -> tuple[float, float]:
        f = min(max(float(fraction), 0.0), 1.0)
        x0, y0 = (float(value) for value in start_xy)
        x1, y1 = (float(value) for value in end_xy)
        return x0 + f * (x1 - x0), y0 + f * (y1 - y0)

    @staticmethod
    def _line_fraction_for_point(
        point_xy: tuple[float, float],
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> float:
        px, py = (float(value) for value in point_xy)
        x0, y0 = (float(value) for value in start_xy)
        x1, y1 = (float(value) for value in end_xy)
        dx = x1 - x0
        dy = y1 - y0
        denominator = dx * dx + dy * dy
        if denominator <= 1e-24:
            return 0.0
        fraction = ((px - x0) * dx + (py - y0) * dy) / denominator
        return min(max(float(fraction), 0.0), 1.0)

    def _xps_oriented_line_points(
        self,
        display: StackDisplayWindow,
        window: XPSProfileWindow,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        start_xy, end_xy = display.viewer.get_line_profile_points()
        scale = window.xps_scale()
        if scale is None:
            return start_xy, end_xy
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return start_xy, end_xy
        start_px, end_px = item.stack.physical_line_to_pixel(
            start_xy,
            end_xy,
        )
        low_px, high_px = item.stack.physical_line_to_pixel(
            scale.low_ke_xy,
            scale.high_ke_xy,
        )
        sample_direction = np.asarray(end_px) - np.asarray(start_px)
        energy_direction = np.asarray(high_px) - np.asarray(low_px)
        if float(np.dot(sample_direction, energy_direction)) < 0.0:
            return end_xy, start_xy
        return start_xy, end_xy

    @staticmethod
    def _set_xps_energy_mode(
        window: XPSProfileWindow,
        mode: str,
    ) -> None:
        index = window.cmb_energy_mode.findData(str(mode).upper())
        if index < 0:
            return
        window.cmb_energy_mode.blockSignals(True)
        try:
            window.cmb_energy_mode.setCurrentIndex(index)
        finally:
            window.cmb_energy_mode.blockSignals(False)

    def _xps_display_axis(
        self,
        window: XPSProfileWindow,
        scale,
        kinetic: np.ndarray,
    ) -> tuple[np.ndarray, str, object]:
        energy, mode, rejected = xps_display_axis(
            kinetic,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            self._set_xps_energy_mode(window, "KE")
            updated = window.update_xps_scale_settings(
                scale.low_ke_xy,
                scale.high_ke_xy,
            )
            self.statusBar().showMessage(
                "Binding energy would go below -10 eV; using KE scale."
            )
            return energy, "KE", updated or window.xps_scale() or scale
        return energy, mode, scale

    def _xps_trace_display(
        self,
        window: XPSProfileWindow | None = None,
    ) -> StackDisplayWindow | None:
        window = window or self.xps_profile_window
        if window is None:
            return None
        display = self._display_for_profile_window(window)
        if display is None:
            display = self._active_stack_display_window
        return display if isinstance(display, StackDisplayWindow) else None

    def _refresh_xps_trace_marker(
        self,
        display: StackDisplayWindow | None = None,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        display = display or self._xps_trace_display(window)
        if display is None:
            return
        if not window.trace_enabled() or not display.viewer.has_line_profile_roi():
            display.viewer.hide_xps_trace_marker()
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = window.trace_fraction()
        if fraction is None:
            fraction = 0.5
            window.set_trace_fraction(fraction)
        x, y = self._line_point_at_fraction(start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_toggled(
        self,
        enabled: bool,
        window: XPSProfileWindow | None = None,
    ) -> None:
        display = self._xps_trace_display(window)
        if display is None:
            return
        if enabled:
            self._refresh_xps_trace_marker(display, window)
        else:
            display.viewer.hide_xps_trace_marker()

    def _on_xps_trace_fraction_changed(
        self,
        fraction: float,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        display = self._xps_trace_display(window)
        if window is None or display is None or not window.trace_enabled():
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        x, y = self._line_point_at_fraction(start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_marker_moved(
        self,
        display: StackDisplayWindow,
        x: float,
        y: float,
    ) -> None:
        window = self._xps_profile_window_for_source(display.item_id)
        source_display = self._xps_trace_display(window)
        if (
            window is None
            or source_display is None
            or display is not source_display
            or not window.trace_enabled()
        ):
            return
        self.xps_profile_window = window
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = self._line_fraction_for_point((x, y), start_xy, end_xy)
        projected = self._line_point_at_fraction(start_xy, end_xy, fraction)
        window.set_trace_fraction(fraction)
        display.viewer.show_xps_trace_marker(*projected)

    def _connect_point_trace(self, window) -> None:
        """Draw a profile graph's Point trace dots on its source image."""
        window.point_trace.changed.connect(
            lambda dots, w=window: self._show_point_trace(w, dots)
        )

    def _show_point_trace(self, window, dots) -> None:
        """Point trace: show the dots of the profile graph ``window`` on
        the image (or plane profile) its line is drawn on, and take them
        off the one it was drawn on before."""
        display = self._display_for_profile_window(window) if dots else None
        viewer = getattr(display, "viewer", None)
        if not callable(getattr(viewer, "set_point_trace", None)):
            viewer = None
        previous = getattr(window, "_point_trace_viewer", None)
        if previous is not None and previous is not viewer:
            try:
                previous.set_point_trace(window, [])
            except RuntimeError:  # closed
                pass
        window._point_trace_viewer = viewer if dots else None
        if viewer is not None:
            viewer.set_point_trace(window, dots)

    def _drawing_target_for_mode(self, mode: str, *, show_message: bool):
        mode_key = str(mode).strip().lower()
        if mode_key in {"line", "clear", "select"}:
            plane_window = self._active_plane_profile_window()
            if plane_window is not None:
                return plane_window
        context = self._active_context(show_message=show_message)
        if context is None:
            return None
        return context[1]

    @staticmethod
    def _focus_display_viewport(display) -> None:
        viewer = getattr(display, "viewer", None)
        viewport_getter = getattr(viewer, "viewport", None)
        if callable(viewport_getter):
            viewport_getter().setFocus()
            return
        graphics = getattr(display, "graphics", None)
        graphics_viewport = getattr(graphics, "viewport", None)
        if callable(graphics_viewport):
            graphics_viewport().setFocus()
            return
        if viewer is not None:
            viewer.setFocus()

    def start_active_drawing(self, mode: str) -> None:
        display = self._drawing_target_for_mode(
            mode,
            show_message=mode != "clear",
        )
        if display is None:
            return
        display.viewer.start_drawing(mode)
        instructions = {
            "point": "Click in the image to place a point.",
            "line": "Drag in the image to draw a line.",
            "rectangle": "Drag in the image to draw a rectangle.",
            "circle": "Drag in the image to draw a circle.",
            "ellipse": "Drag in the image to draw an ellipse.",
            "polygon": "Click vertices; double-click to close the polygon.",
            "select": "Selection drawing stopped; existing geometry is movable.",
            "clear": "Drawing selection cleared.",
        }
        self.statusBar().showMessage(
            instructions.get(str(mode), "Drawing tool ready.")
        )

    def _arm_profile_drawing(
        self,
        display,
        mode: str,
        pending_kind: str,
        message: str,
    ) -> None:
        mode_key = str(mode).strip().lower()
        self._pending_profile_after_draw[str(display.item_id)] = str(
            pending_kind
        )
        self.processing.select_draw_mode(mode_key, emit=False)
        display.viewer.start_drawing(mode_key)
        if mode_key == "line":
            display.set_line_width(self.line_profile_width)
            display.viewer.set_line_endpoint_labels_visible(True)
        display.raise_()
        display.activateWindow()
        self._focus_display_viewport(display)
        self.notify(message)

    def _on_display_drawing_stopped(self, item_id: str) -> None:
        """An ROI or line drawing was stopped unfinished (the drawing tools
        took the mouse): the profile, OD or background removal that was to
        follow it is off, so a later ROI or line does not start it, and the
        panel's draw button goes off."""
        item_id = str(item_id)
        self._pending_profile_after_draw.pop(item_id, None)
        pending = self._pending_background_removal
        if pending is not None and pending.get("item_id") == item_id:
            self._pending_background_removal = None
        self._clear_profile_draw_selection_if_idle(
            self.stack_display_windows.get(item_id)
        )

    def _clear_profile_draw_selection_if_idle(self, display=None) -> None:
        viewer = getattr(display, "viewer", None)
        if viewer is not None and (
            bool(getattr(viewer, "_draw_drag_active", False))
            or bool(getattr(viewer, "_line_drag_active", False))
            or bool(getattr(viewer, "_line_draw_mode", False))
            or viewer.drawing_mode() is not None
        ):
            return
        self.processing.select_draw_mode("", emit=False)

    def _ensure_z_profile_window(self) -> ZProfileWindow:
        if self.z_profile_window is None:
            self.z_profile_window = ZProfileWindow(self)
            self._connect_process_menu(self.z_profile_window)
            self.z_profile_window.save_requested.connect(
                self.save_z_profile
            )
            self.z_profile_window.comparison_requested.connect(
                self.update_z_profile_comparison
            )
            self.z_profile_window.save_parameters_requested.connect(
                self.save_z_profile_parameters
            )
            self.z_profile_window.restore_parameters_requested.connect(
                self.restore_z_profile_parameters
            )
            self.z_profile_window.operation_result_requested.connect(
                lambda x, y, name, details: self._save_profile_operation(
                    self.z_profile_window,
                    "z",
                    x,
                    y,
                    name,
                    details,
                )
            )
            self.z_profile_window.profiles_dropped.connect(
                lambda item_ids: self._add_dropped_profiles(
                    self.z_profile_window,
                    item_ids,
                )
            )
            self.z_profile_window.hidden.connect(
                self._clear_z_profile_overlay
            )
            self.z_profile_window.hidden.connect(
                lambda: self._clear_1d_operations_target_if(
                    self.z_profile_window
                )
            )
            self.z_profile_window.layer_change_requested.connect(
                self._set_z_profile_source_frame
            )
            self._place_window_on_available_screen(
                self.z_profile_window,
                force=True,
            )
        return self.z_profile_window

    def _ensure_line_profile_window(self) -> LineProfileWindow:
        if self.line_profile_window is None:
            self.line_profile_window = LineProfileWindow(self)
            self._connect_point_trace(self.line_profile_window)
            self._connect_process_menu(self.line_profile_window)
            self.line_profile_window.profile_width_changed.connect(
                lambda width: self._on_line_profile_width_changed(
                    width,
                    profile_window=self.line_profile_window,
                )
            )
            self.line_profile_window.save_requested.connect(
                self.save_line_profile
            )
            self.line_profile_window.comparison_requested.connect(
                self.update_line_profile_comparison
            )
            self.line_profile_window.save_parameters_requested.connect(
                self.save_line_profile_parameters
            )
            self.line_profile_window.restore_parameters_requested.connect(
                self.restore_line_profile_parameters
            )
            self.line_profile_window.reverse_requested.connect(
                lambda: self.reverse_line_profile_direction(
                    self.line_profile_window
                )
            )
            self.line_profile_window.operation_result_requested.connect(
                lambda x, y, name, details: self._save_profile_operation(
                    self.line_profile_window,
                    "line",
                    x,
                    y,
                    name,
                    details,
                )
            )
            self.line_profile_window.profiles_dropped.connect(
                lambda item_ids: self._add_dropped_profiles(
                    self.line_profile_window,
                    item_ids,
                )
            )
            self.line_profile_window.hidden.connect(
                lambda: self._clear_line_profile_overlay(
                    self.line_profile_window
                )
            )
            self.line_profile_window.hidden.connect(
                lambda: self._clear_1d_operations_target_if(
                    self.line_profile_window
                )
            )
            self._place_window_on_available_screen(
                self.line_profile_window,
                force=True,
            )
        return self.line_profile_window

    def _iter_xps_profile_windows(self) -> list[XPSProfileWindow]:
        windows = list(self.xps_profile_windows.values())
        if (
            self.xps_profile_window is not None
            and self.xps_profile_window not in windows
        ):
            windows.append(self.xps_profile_window)
        return windows

    def _xps_profile_window_for_source(
        self,
        source_id: str,
    ) -> XPSProfileWindow | None:
        return self.xps_profile_windows.get(str(source_id))

    def _ensure_xps_profile_window(
        self,
        source_id: str | None = None,
    ) -> XPSProfileWindow:
        key = str(source_id or "")
        if not key:
            context = self._active_context(show_message=False)
            if context is not None:
                key = str(context[0].item_id)
        if key:
            window = self.xps_profile_windows.get(key)
            if window is not None:
                self.xps_profile_window = window
                return window
        elif self.xps_profile_window is not None:
            return self.xps_profile_window

        window = XPSProfileWindow(self)
        self._connect_point_trace(window)
        self._connect_process_menu(window)
        if key:
            self.xps_profile_windows[key] = window
        self.xps_profile_window = window
        window.profile_width_changed.connect(
            lambda width, w=window: self._on_line_profile_width_changed(
                width,
                profile_window=w,
            )
        )
        window.save_requested.connect(lambda w=window: self.save_xps_profile(w))
        window.comparison_requested.connect(
            lambda w=window: self.update_xps_profile_comparison(w)
        )
        window.save_parameters_requested.connect(
            lambda w=window: self.save_xps_profile_parameters(w)
        )
        window.restore_parameters_requested.connect(
            self.restore_xps_profile_parameters
        )
        window.scale_requested.connect(
            lambda w=window: self.set_xps_scale_from_markers(w)
        )
        window.energy_settings_changed.connect(
            lambda w=window: self._on_xps_energy_settings_changed(w)
        )
        window.layer_change_requested.connect(
            lambda index, w=window: self._set_xps_profile_source_frame(
                index,
                w,
            )
        )
        window.trace_toggled.connect(
            lambda enabled, w=window: self._on_xps_trace_toggled(enabled, w)
        )
        window.trace_fraction_changed.connect(
            lambda fraction, w=window: self._on_xps_trace_fraction_changed(
                fraction,
                w,
            )
        )
        window.operation_result_requested.connect(
            lambda x, y, name, details, w=window: self._save_profile_operation(
                w,
                "line",
                x,
                y,
                name,
                details,
            )
        )
        window.profiles_dropped.connect(
            lambda item_ids, w=window: self._add_dropped_profiles(
                w,
                item_ids,
            )
        )
        window.hidden.connect(
            lambda w=window: self._clear_xps_profile_overlay(w)
        )
        window.hidden.connect(
            lambda w=window: self._clear_1d_operations_target_if(w)
        )
        self._place_window_on_available_screen(window, force=True)
        return window

    def _profile_append_graph_targets(self) -> list[tuple[str, object]]:
        targets: list[tuple[str, object]] = []

        def add_target(window, label: str) -> None:
            if window is None or not callable(
                getattr(window, "add_dropped_profile", None)
            ):
                return
            try:
                visible = bool(window.isVisible())
            except RuntimeError:
                return
            if not visible:
                return
            targets.append((label, window))

        add_target(self.line_profile_window, "Line profile")
        add_target(self.z_profile_window, "Z profile")
        for window in self._iter_xps_profile_windows():
            source_name = getattr(window, "_source_name", "") or "XPS profile"
            add_target(window, f"XPS profile - {source_name}")
        for _profile_id, window in self._all_saved_profile_entries():
            name = getattr(window, "_profile_name", "") or window.windowTitle()
            viewers = self._saved_profile_viewers_for_item(window.item_id)
            if len(viewers) > 1:
                index = self.saved_profile_registry.window_index(window)
                name = f"{name} (window {index})"
            add_target(window, f"Saved profile - {name}")
        return targets

    def append_profiles_to_graph(self, item_ids, graph_window) -> None:
        if graph_window is None or not callable(
            getattr(graph_window, "add_dropped_profile", None)
        ):
            QMessageBox.information(
                self,
                "No profile graph",
                "Open a line, XPS, Z, or saved profile graph first.",
            )
            return
        self._add_dropped_profiles(graph_window, item_ids)
        graph_window.show()
        graph_window.raise_()
        graph_window.activateWindow()
        self._set_1d_operations_target(graph_window)

    def _add_dropped_profiles(self, window, item_ids) -> None:
        added = []
        rejected = []
        target_item_id = str(getattr(window, "item_id", "") or "")
        for item_id in dict.fromkeys(str(value) for value in item_ids):
            if target_item_id and item_id == target_item_id:
                continue
            item = self.experiment.get(item_id)
            if item is None or item.profile is None or item.profile.ndim != 1:
                rejected.append(item_id)
                continue
            dimension = item.profile.dims[0]
            window.add_dropped_profile(
                item.item_id,
                item.name,
                np.asarray(item.profile.coords[dimension].values),
                np.asarray(item.profile.values),
            )
            added.append(item.name)
        if added:
            window.autoscale()
            self._refresh_1d_operations_target(window)
            self.statusBar().showMessage(
                "Added profile line" + ("s: " if len(added) > 1 else ": ")
                + ", ".join(added)
            )
        if rejected:
            QMessageBox.information(
                window,
                "Profiles only",
                "Only saved one-dimensional profiles can be dropped onto "
                "a profile plot.",
            )

    def _ensure_line_slice_window(self) -> LineSliceWindow:
        if self.line_slice_window is None:
            self.line_slice_window = LineSliceWindow(self)
            self._connect_point_trace(self.line_slice_window)
            self.line_slice_window.set_histogram_shortcut(
                self._effective_command_shortcuts().get("range_panel", "R")
            )
            self.line_slice_window.profile_width_changed.connect(
                lambda width: self._on_line_profile_width_changed(
                    width,
                    profile_window=self.line_slice_window,
                )
            )
            self.line_slice_window.save_requested.connect(
                self.save_plane_profile
            )
            self.line_slice_window.activated.connect(
                lambda: setattr(self, "_last_measurement_surface", "plane")
            )
            self.line_slice_window.distance_measurement_changed.connect(
                self._update_plane_measurement_report
            )
            self.line_slice_window.reverse_requested.connect(
                lambda: self.reverse_line_profile_direction(
                    self.line_slice_window
                )
            )
            self.line_slice_window.line_roi_changed.connect(
                self._on_plane_profile_line_changed
            )
            self.line_slice_window.line_roi_finished.connect(
                self._on_plane_profile_line_finished
            )
            self.line_slice_window.hidden.connect(
                lambda: self._clear_line_profile_overlay(
                    self.line_slice_window
                )
            )
            self._place_window_on_available_screen(
                self.line_slice_window,
                force=True,
            )
        return self.line_slice_window

    def _item_for_data_browser_path(self, path: str) -> ExperimentItem | None:
        target = str(path).strip().strip("/")
        if not target:
            return None
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id) == target:
                return item
        casefolded = target.casefold()
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id).casefold() == casefolded:
                return item
        return None

    def _comparison_stack_from_path(self, path: str) -> ExperimentItem | None:
        item = self._item_for_data_browser_path(path)
        if item is None or not item.is_image or item.stack is None:
            return None
        return item

    def update_z_profile_comparison(self) -> None:
        window = self.z_profile_window
        if window is None:
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._comparison_stack_from_path(window.comparison_path())
        roi = window.profile_roi()
        if comparison is None or roi is None:
            window.clear_comparison_profile()
            return
        geometry = window.selection_geometry()
        if isinstance(geometry, dict) and geometry.get("type") != "rectangle":
            window.clear_comparison_profile()
            return
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        try:
            roi_px = comparison.stack.physical_roi_to_pixel(roi)
            if mode == "mean":
                profile = roi_mean_signal(comparison.stack.data, roi_px)
                label = "Comparison mean"
            else:
                profile = roi_integrated_signal(comparison.stack.data, roi_px)
                label = "Comparison sum"
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the Z-profile comparison")
            window.clear_comparison_profile()
            return
        window.set_comparison_profile(
            profile,
            comparison.stack.z_coords,
            label=f"{comparison.name} {label}",
        )

    def update_line_profile_comparison(self) -> None:
        window = self.line_profile_window
        if window is None:
            return
        display = self._display_for_profile_window(window)
        if isinstance(display, LineSliceWindow):
            window.clear_comparison_profile()
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._comparison_stack_from_path(window.comparison_path())
        line_points = window.line_points()
        if comparison is None or line_points is None:
            window.clear_comparison_profile()
            return
        frame_index = 0
        context = self._active_context(show_message=False)
        if context is not None:
            _item, display = context
            frame_index = int(display.current_index)
        frame_index = min(max(frame_index, 0), comparison.stack.n_images - 1)
        try:
            start_xy, end_xy = line_points
            sample = sample_line_profile_from_points(
                comparison.stack,
                frame_index,
                start_xy,
                end_xy,
                width_px=window.profile_width(),
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the line-profile comparison")
            window.clear_comparison_profile()
            return
        window.set_comparison_profile(
            sample.distance,
            sample.profile,
            label=f"{comparison.name} signal",
        )

    def update_xps_profile_comparison(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._comparison_stack_from_path(window.comparison_path())
        scale = window.xps_scale()
        line_points = window.line_points()
        if comparison is None or line_points is None or scale is None:
            window.clear_comparison_profile()
            return
        frame_index = 0
        context = self._active_context(show_message=False)
        if context is not None:
            _item, display = context
            frame_index = int(display.current_index)
        frame_index = min(max(frame_index, 0), comparison.stack.n_images - 1)
        try:
            start_xy, end_xy = line_points
            sample = sample_xps_profile_from_points(
                comparison.stack,
                frame_index,
                start_xy,
                end_xy,
                width_px=window.profile_width(),
                scale=scale,
            )
            energy, _mode, scale = self._xps_display_axis(
                window,
                scale,
                sample.kinetic_energy,
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the XPS-profile comparison")
            window.clear_comparison_profile()
            return
        window.set_comparison_profile(
            energy,
            sample.profile,
            label=f"{comparison.name} signal",
        )

    def save_z_profile_parameters(self) -> None:
        context = self._active_context(show_message=False)
        window = self.z_profile_window
        if context is None or window is None or window._roi is None:
            return
        item, display = context
        self._saved_z_profile_parameters = {
            "source_id": item.item_id,
            "roi": tuple(float(value) for value in window._roi),
            "statistic": str(
                self.processing.cmb_zprofile_stat.currentData() or "mean"
            ),
            "frame_index": int(display.current_index),
        }
        self.statusBar().showMessage("Saved z-profile parameters.")

    def restore_z_profile_parameters(self) -> None:
        params = self._saved_z_profile_parameters
        if not params:
            return
        source_id = str(params.get("source_id", ""))
        source = self.experiment.get(source_id)
        if source is None or not source.is_image:
            return
        if source_id not in self.stack_display_windows:
            self.display_experiment_item(source_id)
        display = self.stack_display_windows.get(source_id)
        if display is None:
            return
        self._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(*params["roi"])
        if "frame_index" in params:
            display.slider.setValue(int(params["frame_index"]))
        index = self.processing.cmb_zprofile_stat.findData(
            params.get("statistic", "mean")
        )
        if index >= 0:
            self.processing.cmb_zprofile_stat.setCurrentIndex(index)
        self.plot_z_profile(show_errors=False)
        self.statusBar().showMessage("Restored z-profile parameters.")

    def save_line_profile_parameters(self) -> None:
        context = self._active_context(show_message=False)
        window = self.line_profile_window
        if context is None or window is None or window._line_points is None:
            return
        item, display = context
        start_xy, end_xy = window._line_points
        self._saved_line_profile_parameters = {
            "source_id": item.item_id,
            "line_points": (
                tuple(float(value) for value in start_xy),
                tuple(float(value) for value in end_xy),
            ),
            "profile_width": int(window._profile_width),
            "frame_index": int(display.current_index),
        }
        self.statusBar().showMessage("Saved line-profile parameters.")

    def restore_line_profile_parameters(self) -> None:
        params = self._saved_line_profile_parameters
        if not params:
            return
        source_id = str(params.get("source_id", ""))
        source = self.experiment.get(source_id)
        if source is None or not source.is_image:
            return
        if source_id not in self.stack_display_windows:
            self.display_experiment_item(source_id)
        display = self.stack_display_windows.get(source_id)
        if display is None:
            return
        self._set_active_window(source_id)
        self.line_profile_width = int(params.get("profile_width", 1))
        display.set_line_width(self.line_profile_width)
        if "frame_index" in params:
            display.slider.setValue(int(params["frame_index"]))
        start_xy, end_xy = params["line_points"]
        display.viewer._set_line_roi_points(
            QPointF(float(start_xy[0]), float(start_xy[1])),
            QPointF(float(end_xy[0]), float(end_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        self.plot_line_profile(show_errors=False)
        self.statusBar().showMessage("Restored line-profile parameters.")

    def save_xps_profile_parameters(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        scale = window.xps_scale() if window is not None else None
        if window is None or window._line_points is None:
            return
        display = self._display_for_profile_window(window)
        if display is None:
            return
        item = self.experiment.get(display.item_id)
        if item is None:
            return
        self.xps_profile_window = window
        start_xy, end_xy = window._line_points
        self._saved_xps_profile_parameters = {
            "source_id": item.item_id,
            "line_points": (
                tuple(float(value) for value in start_xy),
                tuple(float(value) for value in end_xy),
            ),
            "profile_width": int(window._profile_width),
            "frame_index": int(display.current_index),
            "settings": window.xps_settings(),
            "scale": None
            if scale is None
            else {
                "low_ke_xy": tuple(float(value) for value in scale.low_ke_xy),
                "high_ke_xy": tuple(float(value) for value in scale.high_ke_xy),
            },
        }
        # Kept with the experiment too, as Igor athina's defaults are, for
        # "XPS profiles from saved settings".
        self.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY] = json.loads(
            json.dumps(self._saved_xps_profile_parameters)
        )
        self._mark_experiment_dirty("save_xps_profile_parameters")
        self.statusBar().showMessage("Saved XPS-profile parameters.")

    def _saved_xps_parameters(self) -> dict | None:
        """The XPS-profile parameters saved in this experiment, else the
        ones saved earlier in this session."""
        saved = self.experiment.metadata.get(SAVED_XPS_PROFILE_METADATA_KEY)
        if isinstance(saved, dict) and saved.get("line_points"):
            return saved
        return self._saved_xps_profile_parameters or None

    def restore_xps_profile_parameters(self) -> None:
        params = self._saved_xps_parameters()
        if not params:
            return
        context = self._active_context(show_message=True)
        if context is None:
            return
        item, display = context
        if item.stack is None:
            return
        start_xy, end_xy = params["line_points"]
        display.viewer._set_line_roi_points(
            QPointF(float(start_xy[0]), float(start_xy[1])),
            QPointF(float(end_xy[0]), float(end_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.set_line_endpoint_labels_visible(False)
        window = self._ensure_xps_profile_window(item.item_id)
        self._set_window_profile_width(
            window,
            int(params.get("profile_width", 1)),
        )
        display.set_line_width(self._window_profile_width(window))
        settings = params.get("settings", {})
        if isinstance(settings, dict):
            stv = self._xps_parameter_value_for_item(
                item,
                display.current_index,
                settings,
                "start_voltage",
                (),
            )
            epp = self._xps_parameter_value_for_item(
                item,
                display.current_index,
                settings,
                "energy_per_pixel",
                (
                    "Energy Per Pixel",
                    "EPP",
                    "energy_per_pixel",
                    "energy per pixel",
                ),
            )
            hv = self._xps_parameter_value_for_item(
                item,
                display.current_index,
                settings,
                "photon_energy",
                (),
            )
            wf = self._xps_parameter_value_for_item(
                item,
                display.current_index,
                settings,
                "work_function",
                (
                    "Work Function",
                    "Wf",
                    "WF",
                    "work_function",
                    "work function",
                ),
            )
            widgets = (
                window.spin_stv,
                window.spin_epp,
                window.spin_hv,
                window.spin_wf,
                window.cmb_energy_mode,
            )
            for widget in widgets:
                widget.blockSignals(True)
            try:
                if stv is not None:
                    window.spin_stv.setValue(float(stv))
                if epp is not None:
                    window.spin_epp.setValue(float(epp))
                if hv is not None:
                    window.spin_hv.setValue(float(hv))
                if wf is not None:
                    window.spin_wf.setValue(float(wf))
                index = window.cmb_energy_mode.findData(
                    str(settings.get("mode", "KE"))
                )
                if index >= 0:
                    window.cmb_energy_mode.setCurrentIndex(index)
            finally:
                for widget in widgets:
                    widget.blockSignals(False)
        scale = params.get("scale")
        if isinstance(scale, dict):
            low_ke_xy = scale.get("low_ke_xy", (0.0, 0.0))
            high_ke_xy = scale.get("high_ke_xy", (0.0, 0.0))
            window.set_xps_scale(low_ke_xy, high_ke_xy)
            display.viewer.show_xps_scale_guides(
                low_ke_xy,
                high_ke_xy,
                width_px=self._window_profile_width(window),
            )
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )
        self.statusBar().showMessage(
            "Restored XPS-profile parameters on the active dataset."
        )

    def xps_profiles_from_saved_settings(
        self,
        item_ids: list[str] | None = None,
    ) -> list[str]:
        """Igor athina "Extract XPS profile from saved settings": an XPS
        profile ``<name>_xps`` from every image selected in the Data
        Browser, with the line, width and XPS scale saved in an XPS profile
        window (Presets > Save current parameters). Each image's own start
        voltage, photon energy, energy per pixel and work function are used
        when its metadata has them; the saved values otherwise. Returns the
        new profiles' ids."""
        title = "XPS profiles from saved settings"
        params = self._saved_xps_parameters()
        scale_points = params.get("scale") if isinstance(params, dict) else None
        if not isinstance(scale_points, dict):
            QMessageBox.information(
                self,
                title,
                "Save the parameters of an XPS profile first: draw its line, "
                "set the XPS scale, then choose Presets > Save current "
                "parameters in the XPS profile window.",
            )
            return []
        ids = (
            list(item_ids)
            if item_ids is not None
            else self.workspace.selected_item_ids()
        )
        selected = [
            item for item in (self.experiment.get(i) for i in ids)
            if item is not None
        ]
        images = [
            item
            for item in selected
            if item.stack is not None
            and not item.is_4d
            and item.stack.n_images == 1
        ]
        if not images:
            QMessageBox.information(
                self,
                title,
                "Select one or more images (single-layer datasets) in the "
                "Data Browser.",
            )
            return []
        image_ids = {item.item_id for item in images}
        skipped = [
            f"{item.name}: not a single image"
            for item in selected
            if item.item_id not in image_ids
        ]
        saved_ids: list[str] = []
        for item in images:
            try:
                saved_ids.append(
                    self._xps_profile_from_saved_parameters(item, params)
                )
            except ValueError as exc:
                skipped.append(f"{item.name}: {exc}")
        if skipped:
            QMessageBox.information(
                self,
                title,
                f"Made {len(saved_ids)} XPS profile(s). Skipped:\n"
                + "\n".join(skipped),
            )
        self.statusBar().showMessage(
            f"Made {len(saved_ids)} XPS profile(s) from saved settings."
        )
        return saved_ids

    @staticmethod
    def _pixel_edge_range(coordinates) -> tuple[float, float]:
        """The span an image axis covers: from the outer edge of its first
        pixel to that of its last (pixel centres ± half a step)."""
        values = np.asarray(coordinates, dtype=np.float64)
        low, high = float(np.min(values)), float(np.max(values))
        step = abs(float(values[1] - values[0])) if values.size > 1 else 1.0
        # A hair more, for a point placed exactly on the edge.
        margin = 0.5 * step * (1.0 + 1e-9)
        return low - margin, high + margin

    def _xps_profile_from_saved_parameters(
        self,
        item: ExperimentItem,
        params: dict,
    ) -> str:
        assert item.stack is not None
        settings = params.get("settings") or {}
        values = {
            key: self._xps_parameter_value_for_item(
                item, 0, settings, key, names
            )
            for key, names in (
                ("start_voltage", ()),
                ("energy_per_pixel", (
                    "Energy Per Pixel", "EPP", "energy_per_pixel",
                    "energy per pixel",
                )),
                ("photon_energy", ()),
                ("work_function", (
                    "Work Function", "Wf", "WF", "work_function",
                    "work function",
                )),
            )
        }
        missing = [key.replace("_", " ") for key, value in values.items() if value is None]
        if missing:
            raise ValueError("no " + ", ".join(missing))
        (start_xy, end_xy) = params["line_points"]
        start_xy = tuple(float(value) for value in start_xy)
        end_xy = tuple(float(value) for value in end_xy)
        # The image reaches half a pixel beyond its first and last pixel
        # centres, and so may a line drawn on it.
        x_low, x_high = self._pixel_edge_range(item.stack.x_coords)
        y_low, y_high = self._pixel_edge_range(item.stack.y_coords)
        for x, y in (start_xy, end_xy):
            if not (x_low <= x <= x_high and y_low <= y <= y_high):
                raise ValueError("the saved line lies outside this image")
        scale_points = params["scale"]
        scale = XPSScale(
            low_ke_xy=tuple(float(value) for value in scale_points["low_ke_xy"]),
            high_ke_xy=tuple(float(value) for value in scale_points["high_ke_xy"]),
            start_voltage=float(values["start_voltage"]),
            energy_per_pixel=float(values["energy_per_pixel"]),
            photon_energy=float(values["photon_energy"]),
            work_function=float(values["work_function"]),
            mode=str(settings.get("mode", "KE")),
        )
        sample = sample_xps_profile_from_points(
            item.stack,
            0,
            start_xy,
            end_xy,
            width_px=max(1, int(params.get("profile_width", 1))),
            scale=scale,
        )
        energy, mode, rejected = xps_display_axis(
            sample.kinetic_energy,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            scale = replace(scale, mode="KE")
        metadata = self._xps_profile_metadata(
            item,
            0,
            sample,
            scale,
            mode,
            saved_settings=True,
        )
        profile = line_profile_data_array(
            energy,
            sample.profile,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(saved, show_on_source=False)
        self._refresh_profile_overview_for_metadata(metadata)
        return saved.item_id

    @staticmethod
    def _distance_axis_attrs(item: ExperimentItem) -> dict:
        x_unit = item.stack.axis_units("x")
        y_unit = item.stack.axis_units("y")
        unit = x_unit if x_unit == y_unit else x_unit or y_unit
        return {"long_name": "distance", "units": unit}

    # ------------------------------------------------ marquee / ROI menus
    def _install_region_menus(self, window, item_id: str) -> None:
        """Igor athina marquee items for one image window.

        Marquee menu: Z-profile, Save ROI, Apply saved ROI, ROI stats,
        Partition region, Partition square region (then the window's Auto
        contrast here). The ROI menu repeats the region items for the
        rectangle ROI. The right-click menu has Save current view, which
        needs no marquee, and Apply saved ROI.
        """
        viewer = window.viewer
        # Registered last-to-first so they sit before the window's items.
        for text, square in (
            ("Partition square region", True),
            ("Partition region", False),
        ):
            viewer.add_rect_action(
                text,
                lambda rect, i=item_id, sq=square: self._partition_region(
                    i, rect, square=sq
                ),
                first=True,
            )
        viewer.add_rect_action(
            "ROI stats",
            lambda rect, i=item_id: self._show_region_statistics(i, rect),
            first=True,
        )
        viewer.marquee.add_action(
            "Apply saved ROI",
            lambda _rect, i=item_id: self._apply_saved_rect_roi(i),
            first=True,
            enabled=self._has_saved_rect_roi,
        )
        viewer.add_rect_action(
            "Save ROI",
            lambda rect, i=item_id: self._save_rect_roi(i, rect),
            first=True,
        )
        viewer.add_region_action(
            "Z-profile",
            lambda i=item_id: self._z_profile_for_window(i),
            first=True,
        )
        viewer.add_context_action(
            "Save current view",
            lambda i=item_id: self._save_current_view(i),
        )
        viewer.add_context_action(
            "Apply saved ROI",
            lambda i=item_id: self._apply_saved_rect_roi(i),
            enabled=self._has_saved_rect_roi,
        )
        viewer.add_context_separator()
        viewer.add_context_action(
            "Drawing tools",
            lambda target=window: self.toggle_drawing_tools(target),
            update=lambda action, target=window: (
                self._update_drawing_tools_action(action, target)
            ),
        )
        # Igor athina's "Delete backup wave" and "Close and delete".
        viewer.add_context_separator()
        viewer.add_context_action(
            "Remove backup",
            lambda i=item_id: self.remove_backup_of(i),
            update=lambda action, i=item_id: self._update_remove_backup_action(
                action, i
            ),
        )
        viewer.add_context_action(
            "Close and remove dataset…",
            lambda i=item_id: self.close_and_remove_dataset(i),
            # The window's own ⌘⌫ (StackDisplayWindow).
            update=lambda action: show_shortcut_hint(
                action, CLOSE_AND_REMOVE_SHORTCUT
            ),
        )

    @staticmethod
    def _backup_size_text(backup: ExperimentItem) -> str:
        # From shape and type: a backup read on demand stays on disk.
        stack = backup.full_stack
        return format_size(int(stack.data_array.nbytes)) if stack else "0 B"

    def _update_remove_backup_action(self, action, item_id: str) -> None:
        backup = self.experiment.backup_for(item_id)
        if backup is None:
            action.setText("Remove backup")
            action.setEnabled(False)
            return
        action.setText(
            f"Remove backup ({backup.name}, {self._backup_size_text(backup)})"
        )
        action.setEnabled(True)

    def remove_backup_of(self, item_id: str) -> None:
        """Remove a dataset's backup (its _undo copy); the dataset and its
        windows stay. Like Igor athina's Delete backup wave, it does not ask."""
        backup = self.experiment.backup_for(item_id)
        if backup is None:
            self.statusBar().showMessage("This dataset has no backup.")
            return
        size = self._backup_size_text(backup)
        name = backup.name
        self._remove_items_now([backup])
        self.statusBar().showMessage(f"Removed backup {name} ({size}).")

    def _confirm_removal(self, title: str, text: str, details: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        box.setInformativeText(details)
        remove = box.addButton("Remove", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is remove

    def close_and_remove_dataset(self, item_id: str) -> None:
        """Close the dataset's image windows and remove it, with its backup,
        from the experiment (Igor athina's Close and delete). Asks first."""
        item = self.experiment.get(item_id)
        if item is None:
            return
        if self._alignment_running and self._alignment_target_id == item.item_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing this "
                "dataset.",
            )
            return
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            details = "This cannot be undone."
        else:
            details = (
                f"Its backup '{backup.name}' ({self._backup_size_text(backup)}) "
                "is removed too: it can only restore this dataset. This "
                "cannot be undone."
            )
        if not self._confirm_removal(
            "Close and remove dataset",
            f"Remove '{item.name}' from this experiment and close its window?",
            details,
        ):
            return
        name = item.name
        self._remove_items_now([item] if backup is None else [item, backup])
        self.statusBar().showMessage(
            f"Removed {name}" + ("" if backup is None else " and its backup")
            + " from the experiment."
        )

    def _region_target(self, item_id: str):
        item = self.experiment.get(str(item_id))
        display = self.stack_display_windows.get(str(item_id))
        if item is None or item.stack is None or display is None:
            return None
        return item, display

    @staticmethod
    def _rect_tuple(rect) -> tuple[float, float, float, float]:
        rect = rect.normalized()
        return float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height())

    def _has_saved_rect_roi(self) -> bool:
        return isinstance(
            self.experiment.metadata.get(SAVED_RECT_ROI_METADATA_KEY), dict
        )

    def _save_rect_roi(self, item_id: str, rect) -> None:
        """Make the rectangle this image's ROI and remember it app-wide."""
        target = self._region_target(item_id)
        if target is None:
            return
        item, display = target
        region = self._rect_tuple(rect)
        display.viewer.set_rectangle_roi(rect)
        self.experiment.metadata[SAVED_RECT_ROI_METADATA_KEY] = {
            "region": list(region),
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
        }
        self._mark_experiment_dirty("save_rect_roi")
        x, y, width, height = region
        self.statusBar().showMessage(
            f"Saved ROI from {item.name}: x={x:.6g}…{x + width:.6g}, "
            f"y={y:.6g}…{y + height:.6g}."
        )

    def _apply_saved_rect_roi(self, item_id: str) -> None:
        saved = self.experiment.metadata.get(SAVED_RECT_ROI_METADATA_KEY)
        target = self._region_target(item_id)
        if not isinstance(saved, dict) or target is None:
            return
        item, display = target
        units = {"x": item.stack.axis_units("x"), "y": item.stack.axis_units("y")}
        expected = dict(saved.get("axis_units", {}))
        if expected and units != expected:
            QMessageBox.warning(
                self,
                "Incompatible ROI units",
                "This image uses different axis units from the saved ROI "
                f"({units!r} instead of {expected!r}).",
            )
            return
        x, y, width, height = (float(v) for v in saved["region"])
        display.viewer.marquee.clear_marquee()
        display.viewer.set_rectangle_roi(QRectF(x, y, width, height))
        self.statusBar().showMessage(
            f"Applied the ROI saved from {saved.get('source_name', 'an image')} "
            f"to {item.name}."
        )

    def _show_region_statistics(self, item_id: str, rect) -> None:
        """Igor's Print ROI stats: WaveStats of the region on the shown layer."""
        target = self._region_target(item_id)
        if target is None or rect is None:
            return
        item, display = target
        try:
            stats = region_statistics(
                item.stack, self._rect_tuple(rect), int(display.current_index)
            )
        except ValueError as exc:
            QMessageBox.warning(self, "ROI stats", str(exc))
            return
        text = format_region_statistics(stats, item.name)
        # Parented to the image window, which keeps it alive; it deletes
        # itself when closed, so no Python list of open dialogs is kept.
        dialog = RegionStatisticsDialog(text, display)
        dialog.show()

    def _partition_region(
        self,
        item_id: str,
        rect,
        *,
        square: bool = False,
        layer: int | None = None,
        even: bool = True,
        suffix: str = "_PART",
        operation: str = "partition_region",
    ):
        """Igor's Partition region: crop to the rectangle into a new image
        (all layers, or one ``layer``), trimmed to even sizes or a square."""
        target = self._region_target(item_id)
        if target is None or rect is None:
            return None
        item, _display = target
        region = self._rect_tuple(rect)
        try:
            result = self._per_chunk(
                item,
                lambda stack: partition_stack(
                    stack,
                    region,
                    source_name=item.name,
                    even=even,
                    square=square,
                    layer=layer,
                ),
            )
            region_pixel = region_pixels(item.stack, region)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot partition", str(exc))
            return None
        details = {
            "roi": rectangular_roi_metadata(item, region, region_pixel),
            "even": bool(even),
            "square": bool(square),
        }
        if layer is not None:
            details["source_layer"] = int(layer)
        self._record_image_operation(
            result,
            item,
            operation,
            function_name="partition_stack",
            **details,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}{suffix}",
            kind="partition",
        )
        self._mark_experiment_dirty(operation)
        self.statusBar().showMessage(
            f"Saved {saved.name} ({'×'.join(str(n) for n in result.data.shape)})."
        )
        return saved

    def _save_current_view(self, item_id: str):
        """Save the visible part of the image (all layers) as a new image."""
        target = self._region_target(item_id)
        if target is None:
            return None
        _item, display = target
        (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
        rect = QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        return self._partition_region(
            item_id,
            rect,
            even=False,
            suffix="_view",
            operation="save_current_view",
        )

    def _z_profile_for_window(self, item_id: str) -> None:
        """Z-profile of the selection in one image window (region menus)."""
        if self.experiment.get(item_id) is None:
            return
        if self.active_window_id != item_id:
            self._set_active_window(item_id)
        self.plot_z_profile()

    def plot_z_profile(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
    ) -> None:
        context = self._active_context(show_message=show_errors)
        if context is None:
            return
        item, display = context
        selection_type = display.viewer.active_selection_type()
        if selection_type not in {
            "point", "rectangle", "circle", "ellipse", "polygon"
        }:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "rectangle",
                    "z",
                    "Draw a rectangle in the active image window, then "
                    "the z-profile will be plotted.",
                )
            return
        try:
            geometry = display.viewer.selection_geometry()
            mask = display.viewer.selection_mask()
            if geometry is None or not np.any(mask):
                raise ValueError("The active selection contains no pixels.")
            selected = np.asarray(item.stack.data)[:, mask]
            mode = str(
                self.processing.cmb_zprofile_stat.currentData() or "mean"
            )
            if mode == "mean":
                profile = np.mean(selected, axis=1)
                y_label = "Mean value"
                title = "Mean value vs z"
                statistic = "mean value"
                export_name = "mean_value"
            else:
                profile = np.sum(selected, axis=1)
                y_label = "Summed ROI intensity"
                title = "Summed ROI intensity vs z"
                statistic = "summed intensity"
                export_name = "summed_roi_intensity"
            geometry_metadata, roi_phys = self._selection_metadata(
                item, display, selection_type, geometry, mask
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Z profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Z profile error", str(exc))
            return
        profile_window = self._ensure_z_profile_window()
        metadata = analysis_metadata(
            "z_profile",
            item,
            geometry_metadata,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "statistic": mode,
                "statistic_label": statistic,
            },
            result={
                "x_label": item.stack.axis_label("z"),
                "y_label": y_label,
                "data_name": export_name,
                "z_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        profile_window.set_profile(
            profile,
            item.stack.z_coords,
            roi_phys,
            item.name,
            x_label=item.stack.axis_label("z"),
            y_label=y_label,
            title=title,
            statistic_text=statistic,
            export_column_name=export_name,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        profile_window.set_current_frame(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        profile_window._selection_geometry = geometry
        self.update_z_profile_comparison()
        self._set_1d_operations_target(profile_window)
        if bring_to_front:
            self._show_graph_linked_window(profile_window, display)
        self._clear_profile_draw_selection_if_idle(display)

    @staticmethod
    def _selection_metadata(
        item: ExperimentItem,
        display,
        selection_type: str,
        geometry: dict,
        mask,
    ) -> tuple[dict, tuple[float, float, float, float]]:
        """The record of the area selected in an image window, as saved
        with a z-profile, and its bounds (x, y, width, height)."""
        if selection_type == "rectangle":
            roi_phys = display.viewer.get_roi_bounds()
            roi_px = item.stack.physical_roi_to_pixel(roi_phys)
            return rectangular_roi_metadata(item, roi_phys, roi_px), tuple(roi_phys)
        if "bounds" in geometry:
            roi_phys = tuple(float(v) for v in geometry["bounds"])
        elif "point" in geometry:
            x, y = geometry["point"]
            roi_phys = (float(x), float(y), 0.0, 0.0)
        else:
            vertices = np.asarray(geometry["points"], dtype=float)
            x0, y0 = np.min(vertices, axis=0)
            x1, y1 = np.max(vertices, axis=0)
            roi_phys = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        metadata = {
            **geometry,
            "coordinate_space": "physical",
            "pixel_count": int(np.count_nonzero(mask)),
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
        }
        return metadata, roi_phys

    @staticmethod
    def _window_profile_width(window) -> int:
        """The profile width set in one profile window (1 px if none)."""
        spin = getattr(window, "spin_profile_width", None) if window else None
        try:
            return max(1, int(spin.value())) if spin is not None else 1
        except RuntimeError:  # window already deleted
            return 1

    @staticmethod
    def _set_window_profile_width(window, width: int) -> None:
        spin = getattr(window, "spin_profile_width", None) if window else None
        if spin is None:
            return
        spin.blockSignals(True)
        spin.setValue(max(1, int(width)))
        spin.blockSignals(False)

    @property
    def line_profile_width(self) -> int:
        """Width of the line-profile window; not shared with other windows."""
        window = getattr(self, "line_profile_window", None)
        if window is not None:
            return self._window_profile_width(window)
        return int(getattr(self, "_pending_line_profile_width", 1))

    @line_profile_width.setter
    def line_profile_width(self, width: int) -> None:
        width = max(1, int(width))
        window = getattr(self, "line_profile_window", None)
        if window is not None:
            self._set_window_profile_width(window, width)
        else:
            self._pending_line_profile_width = width

    def _on_line_profile_width_changed(
        self,
        width: int,
        *,
        profile_window=None,
    ) -> None:
        """Apply a profile-width change to that profile window only.

        Each profile window (line, XPS, plane) keeps its own width; it is
        not shared with other windows or used as a default for new ones.
        """
        width = max(1, int(width))
        display = (
            self._display_for_profile_window(profile_window)
            if profile_window is not None
            else None
        )
        if display is None:
            context = self._active_context(show_message=False)
            if context is None:
                return
            _, display = context
        display.set_line_width(width)
        if not display.viewer.has_line_profile_roi():
            return
        if isinstance(profile_window, XPSProfileWindow):
            if profile_window.isVisible():
                self.plot_xps_profile(
                    window=profile_window,
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                )
            return
        if (
            profile_window is not None
            and profile_window is self.line_slice_window
        ):
            if self.line_slice_window.isVisible():
                slice_geometry = QRect(self.line_slice_window.geometry())
                self.plot_line_slice(
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                    restore_geometry=slice_geometry,
                )
            return
        if (
            self.line_profile_window is not None
            and self.line_profile_window.isVisible()
        ):
            line_geometry = (
                QRect(self.line_profile_window.geometry())
                if profile_window is self.line_profile_window
                else None
            )
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=profile_window is not self.line_profile_window
                and not isinstance(display, LineSliceWindow),
                source_display=display,
                restore_geometry=line_geometry,
            )


    def reverse_line_profile_direction(self, window=None) -> None:
        display = (
            self._display_for_profile_window(window)
            if window is not None
            else None
        )
        if display is None:
            context = self._active_context(show_message=False)
            display = context[1] if context is not None else None
        if display is None or not display.viewer.has_line_profile_roi():
            return
        restore_geometry = None
        if window is not None and callable(
            getattr(window, "take_quiet_action_geometry", None)
        ):
            restore_geometry = window.take_quiet_action_geometry()
        elif window is not None and window.isVisible():
            restore_geometry = QRect(window.geometry())
        try:
            start_xy, end_xy = display.viewer.get_line_profile_points()
        except ValueError:
            return
        display.viewer._set_line_roi_points(
            QPointF(float(end_xy[0]), float(end_xy[1])),
            QPointF(float(start_xy[0]), float(start_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        if not isinstance(display, LineSliceWindow):
            self._set_active_window(display.item_id, display)
        if isinstance(window, XPSProfileWindow):
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        elif window is self.line_slice_window:
            self.plot_line_slice(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
                restore_geometry=restore_geometry,
            )
        else:
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
                restore_geometry=restore_geometry,
            )

    def _plane_profile_item_for_window(
        self,
        window: LineSliceWindow,
    ) -> ExperimentItem:
        metadata = (
            deepcopy(window._analysis_metadata)
            if isinstance(window._analysis_metadata, dict)
            else {}
        )
        result = metadata.get("result", {}) if isinstance(metadata, dict) else {}
        source = metadata.get("source", {}) if isinstance(metadata, dict) else {}
        if not isinstance(result, dict):
            result = {}
        if not isinstance(source, dict):
            source = {}
        distance_attrs = dict(
            result.get("distance_axis_attrs") or {"long_name": "distance"}
        )
        z_attrs = dict(result.get("z_axis_attrs") or {"long_name": "z"})
        source_name = (
            window._source_name
            or window._stack_name
            or source.get("name")
            or "plane_profile"
        )
        stack = plane_profile_stack(
            window._distance,
            window._z_values,
            window._slice_image,
            name=f"{source_name}_plane",
            source_path=source.get("system_path") or source.get("source_path"),
            metadata=metadata,
            distance_attrs=distance_attrs,
            z_attrs=z_attrs,
        )
        return ExperimentItem(
            item_id=window.item_id,
            name=f"{source_name} plane profile",
            stack=stack,
            original_stack=stack.copy(deep=True),
            kind="plane profile preview",
        )

    def _plot_line_profile_from_plane_profile(
        self,
        display: LineSliceWindow,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        restore_geometry: QRect | None = None,
    ) -> None:
        if display._slice_image.size == 0:
            if show_errors:
                QMessageBox.information(
                    self,
                    "No plane profile",
                    "Create a plane profile before drawing a line profile in it.",
                )
            return
        if not display.viewer.has_line_profile_roi():
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "line",
                    "Draw a line ROI in the active plane profile, then "
                    "the line profile will be plotted.",
                )
            return
        width = int(self.line_profile_width)
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(True)
        try:
            item = self._plane_profile_item_for_window(display)
            sample = sample_line_profile_from_surface(
                item.stack,
                display,
                width_px=width,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Line profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Line profile error", str(exc))
            return
        source_metadata_value = (
            display._analysis_metadata.get("source", {})
            if isinstance(display._analysis_metadata, dict)
            else {}
        )
        parent_path = (
            str(source_metadata_value.get("data_browser_path", ""))
            if isinstance(source_metadata_value, dict)
            else ""
        )
        metadata = analysis_metadata(
            "line_profile",
            item,
            line_roi_metadata(
                item,
                sample.start_xy,
                sample.end_xy,
                sample.start_px,
                sample.end_px,
                width,
            ),
            data_browser_path=(
                f"{parent_path} / live plane profile"
                if parent_path
                else display.windowTitle()
            ),
            parameters={
                "frame_index": 0,
                "frame_value": item.stack.z_value(0),
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
                "source_analysis": "plane_profile",
            },
            result={
                "x_label": item.stack.distance_label(),
                "y_label": "Signal",
                "distance_axis_attrs": self._distance_axis_attrs(item),
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        profile_window = self._ensure_line_profile_window()
        quiet_update = (
            not bring_to_front
            or bool(display._line_draw_mode)
            or bool(display._line_drag_active)
        )
        preserve_geometry = (
            quiet_update
            and profile_window.isVisible()
            and not bool(display._line_draw_mode)
            and not bool(display._line_drag_active)
        )
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(profile_window.geometry())
            if preserve_geometry
            else None
        )
        profile_window.set_profile(
            sample.distance,
            sample.profile,
            frame_value=item.stack.z_value(0),
            stack_name=item.name,
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(),
            source_name=display._source_name or display.windowTitle(),
            analysis_metadata=metadata,
        )
        self.update_line_profile_comparison()
        self._set_1d_operations_target(profile_window)
        refocus_source = bool(display._line_draw_mode) or bool(
            display._line_drag_active
        )
        self._show_graph_linked_window(
            profile_window,
            display,
            raise_window=not quiet_update,
            place=not (quiet_update and profile_window.isVisible()),
        )
        if refocus_source and display.isVisible():
            display.raise_()
            display.activateWindow()
            display.graphics.viewport().setFocus()
        elif previous_geometry is not None:
            profile_window.setGeometry(previous_geometry)
            defer_call(profile_window, lambda w=profile_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        self._clear_profile_draw_selection_if_idle(display)

    def plot_line_profile(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: (
            StackDisplayWindow | InteractiveXMCDWindow | LineSliceWindow | None
        ) = None,
        restore_geometry: QRect | None = None,
    ) -> None:
        if source_display is None:
            plane_window = self._active_plane_profile_window()
            if plane_window is not None:
                self._plot_line_profile_from_plane_profile(
                    plane_window,
                    show_errors=show_errors,
                    bring_to_front=bring_to_front,
                    restore_geometry=restore_geometry,
                )
                return
            context = self._active_context(show_message=show_errors)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            if isinstance(display, LineSliceWindow):
                self._plot_line_profile_from_plane_profile(
                    display,
                    show_errors=show_errors,
                    bring_to_front=bring_to_front,
                    restore_geometry=restore_geometry,
                )
                return
            item = (
                self.experiment.get(display.item_id)
                or self._interactive_xmcd_items.get(display.item_id)
            )
            if item is None or item.stack is None:
                return
        if not display.viewer.has_line_profile_roi():
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "line",
                    "Draw a line ROI in the active image window, then "
                    "the line profile will be plotted.",
                )
            return
        width = int(self.line_profile_width)
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(True)
        try:
            sample = sample_line_profile_from_surface(
                item.stack,
                display,
                width_px=width,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Line profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Line profile error", str(exc))
            return
        profile_window = self._ensure_line_profile_window()
        metadata = analysis_metadata(
            "line_profile",
            item,
            line_roi_metadata(
                item,
                sample.start_xy,
                sample.end_xy,
                sample.start_px,
                sample.end_px,
                width,
            ),
            data_browser_path=(
                self.experiment.item_path(item.item_id) or item.name
            ),
            parameters={
                "frame_index": int(display.current_index),
                "frame_value": item.stack.z_value(display.current_index),
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
            },
            result={
                "x_label": item.stack.distance_label(),
                "y_label": "Signal",
                "distance_axis_attrs": self._distance_axis_attrs(item),
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        preserve_geometry = not bring_to_front and profile_window.isVisible()
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(profile_window.geometry())
            if preserve_geometry
            else None
        )
        profile_window.set_profile(
            sample.distance,
            sample.profile,
            frame_value=item.stack.z_value(display.current_index),
            stack_name=item.name,
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(),
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        self.update_line_profile_comparison()
        self._set_1d_operations_target(profile_window)
        self._show_graph_linked_window(
            profile_window,
            display,
            raise_window=bring_to_front,
            place=not (not bring_to_front and profile_window.isVisible()),
        )
        if previous_geometry is not None:
            profile_window.setGeometry(previous_geometry)
            defer_call(profile_window, lambda w=profile_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        self._clear_profile_draw_selection_if_idle(display)

    def set_xps_scale_from_markers(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = self._display_for_profile_window(window)
        if display is None:
            context = self._active_context(show_message=True)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        if not display.viewer.xps_scale_markers_visible():
            scale = window.xps_scale()
            if scale is None:
                display.viewer.show_xps_scale_markers()
            else:
                display.viewer.show_xps_scale_markers(
                    scale.low_ke_xy,
                    scale.high_ke_xy,
                )
            window.set_scale_markers_visible(True)
            display.raise_()
            display.activateWindow()
            self.statusBar().showMessage(
                "Move Low KE and High KE, then press Set XPS scale."
            )
            return
        try:
            low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            low_px, high_px = item.stack.physical_line_to_pixel(
                low_ke_xy,
                high_ke_xy,
            )
            if np.hypot(
                high_px[0] - low_px[0],
                high_px[1] - low_px[1],
            ) <= 1e-12:
                raise ValueError("Low KE and High KE markers must be separated.")
            scale = window.set_xps_scale(low_ke_xy, high_ke_xy)
        except Exception as exc:
            logger.exception("XPS scale failed")
            window.set_scale_markers_visible(True)
            QMessageBox.warning(self, "XPS scale error", str(exc))
            return
        display.viewer.show_xps_scale_guides(
            scale.low_ke_xy,
            scale.high_ke_xy,
            width_px=self._window_profile_width(window),
        )
        self.statusBar().showMessage("XPS energy scale set.")
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        else:
            display.set_line_width(self._window_profile_width(window))
            display.viewer.set_line_endpoint_labels_visible(False)
            display.start_line_roi(self._window_profile_width(window))
            self.processing.chk_line_roi.blockSignals(True)
            self.processing.chk_line_roi.setChecked(True)
            self.processing.chk_line_roi.blockSignals(False)

    def _on_xps_energy_settings_changed(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        scale = window.xps_scale()
        if scale is None:
            return
        low_ke_xy = scale.low_ke_xy
        high_ke_xy = scale.high_ke_xy
        display = self._display_for_profile_window(window)
        context = self._active_context(show_message=False)
        if display is None and context is not None:
            candidate = context[1]
            display = (
                candidate
                if isinstance(candidate, StackDisplayWindow)
                else None
            )
        if (
            display is not None
            and window._scale_markers_visible
            and display.viewer.xps_scale_markers_visible()
        ):
            try:
                low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            except ValueError:
                pass
        window.update_xps_scale_settings(low_ke_xy, high_ke_xy)
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    def _xps_profile_metadata(
        self,
        item: ExperimentItem,
        frame_index: int,
        sample,
        scale: XPSScale,
        mode: str,
        **extra_parameters,
    ) -> dict:
        """Analysis metadata of an XPS profile: line geometry, the energy
        scale it used, and how it was sampled."""
        axis_label = xps_axis_label(mode)
        geometry = line_roi_metadata(
            item,
            sample.start_xy,
            sample.end_xy,
            sample.start_px,
            sample.end_px,
            sample.width_px,
        )
        geometry["xps_scale"] = {
            "low_ke_physical": tuple(
                float(value) for value in scale.low_ke_xy
            ),
            "high_ke_physical": tuple(
                float(value) for value in scale.high_ke_xy
            ),
            "low_ke_pixel": tuple(float(value) for value in sample.low_px),
            "high_ke_pixel": tuple(float(value) for value in sample.high_px),
            "start_voltage": float(scale.start_voltage),
            "energy_per_pixel": float(scale.energy_per_pixel),
            "photon_energy": float(scale.photon_energy),
            "work_function": float(scale.work_function),
            "mode": mode,
        }
        return analysis_metadata(
            "xps_profile",
            item,
            geometry,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "frame_index": int(frame_index),
                "frame_value": item.stack.z_value(int(frame_index)),
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
                "xps_scale": dict(geometry["xps_scale"]),
                **extra_parameters,
            },
            result={
                "x_label": axis_label,
                "y_label": "Signal",
                "distance_axis_attrs": {
                    "long_name": axis_label.replace(" (eV)", "").casefold(),
                    "units": "eV",
                },
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )

    def plot_xps_profile(
        self,
        *,
        window: XPSProfileWindow | None = None,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: StackDisplayWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = source_display or self._display_for_profile_window(window)
        if display is None:
            context = self._active_context(show_message=show_errors)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        window.set_layer_count(item.stack.n_images)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        scale = window.xps_scale()
        if scale is None:
            if show_errors:
                self.launch_xps_profile()
            return
        if not display.viewer.has_line_profile_roi():
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "xps",
                    "Draw a line ROI in the active image window, then "
                    "the XPS profile will be plotted.",
                )
            return
        width = int(self._window_profile_width(window))
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(False)
        if not display.viewer.xps_scale_markers_visible():
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=width,
            )
        try:
            sample = sample_xps_profile_from_surface(
                item.stack,
                display,
                width_px=width,
                scale=scale,
            )
            energy, mode, scale = self._xps_display_axis(
                window,
                scale,
                sample.kinetic_energy,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "XPS profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "XPS profile error", str(exc))
            return
        axis_label = xps_axis_label(mode)
        metadata = self._xps_profile_metadata(
            item, int(display.current_index), sample, scale, mode
        )
        window.set_profile(
            energy,
            sample.profile,
            frame_value=item.stack.z_value(display.current_index),
            stack_name=item.name,
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=sample.width_px,
            x_label=axis_label,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        self._refresh_xps_trace_marker(display, window)
        self.update_xps_profile_comparison(window)
        self._set_1d_operations_target(window)
        if bring_to_front:
            self._show_graph_linked_window(window, display)
        elif not window.isVisible():
            window.show()
        self._clear_profile_draw_selection_if_idle(display)

    def plot_line_slice(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display=None,
        restore_geometry: QRect | None = None,
    ) -> None:
        if source_display is None:
            context = self._active_context(show_message=show_errors)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            item = self.experiment.get(str(getattr(display, "item_id", "")))
            if item is None or item.stack is None:
                if show_errors:
                    QMessageBox.information(
                        self,
                        "Plane profile source missing",
                        "The source image for this plane profile is no longer available.",
                    )
                return
        if not display.viewer.has_line_profile_roi():
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "plane",
                    "Draw a line ROI in the active image window, then "
                    "the plane profile will be plotted.",
                )
            return
        width = self._window_profile_width(self.line_slice_window)
        display.set_line_width(width)
        try:
            start_xy, end_xy = display.viewer.get_line_profile_points()
            start_px, end_px = item.stack.physical_line_to_pixel(
                start_xy,
                end_xy,
            )
            _, slice_image = line_slice_from_stack(
                item.stack.data,
                start_px,
                end_px,
                width_px=width,
            )
            distance = item.stack.line_distance_axis(
                start_xy,
                end_xy,
                slice_image.shape[1],
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Z-slice failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Z-slice error", str(exc))
            return
        slice_window = self._ensure_line_slice_window()
        preserve_geometry = not bring_to_front and slice_window.isVisible()
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(slice_window.geometry())
            if preserve_geometry
            else None
        )
        metadata = analysis_metadata(
            "plane_profile",
            item,
            line_roi_metadata(
                item,
                start_xy,
                end_xy,
                start_px,
                end_px,
                width,
            ),
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
                "source_frames": int(item.stack.n_images),
            },
            result={
                "x_label": item.stack.distance_label(),
                "y_label": item.stack.axis_label("z"),
                "distance_axis_attrs": self._distance_axis_attrs(item),
                "z_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        slice_window.set_slice(
            distance,
            item.stack.z_coords,
            slice_image,
            stack_name=item.name,
            line_points=(start_xy, end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(),
            y_label=item.stack.axis_label("z"),
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        slice_window.set_current_value(
            item.stack.z_value(display.current_index)
        )
        self._show_graph_linked_window(
            slice_window,
            display,
            activate=bring_to_front,
            raise_window=bring_to_front,
            place=not (not bring_to_front and slice_window.isVisible()),
        )
        if previous_geometry is not None:
            slice_window.setGeometry(previous_geometry)
            defer_call(slice_window, lambda w=slice_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        self._last_measurement_surface = "plane"
        self._clear_profile_draw_selection_if_idle(display)

    def _save_analysis_stack(
        self,
        stack: ImageStack,
        *,
        kind: str,
    ) -> ExperimentItem:
        item = self.experiment.add_stack(
            stack,
            name=stack.name,
            kind=kind,
            derived=True,
            parent_id=self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty(f"save_{kind}")
        self.statusBar().showMessage(
            f"Saved {kind} as {item.name} in "
            f"{self.experiment.folder_path(item.parent_id)}"
        )
        return item

    def _save_line_analysis(
        self,
        profile: xr.DataArray,
        *,
        name: str,
        kind: str,
    ) -> ExperimentItem:
        item = self.experiment.add_profile(
            profile,
            name=name,
            kind=kind,
            parent_id=self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty(f"save_{kind}")
        self.statusBar().showMessage(
            f"Saved {kind} as {item.name} in "
            f"{self.experiment.folder_path(item.parent_id)}"
        )
        return item

    def _next_analysis_color_index(self) -> int:
        return sum(
            1
            for item in self.experiment.items()
            if isinstance(
                (get_analysis_metadata(item) or {}).get(
                    ANALYSIS_ANNOTATION_KEY
                ),
                dict,
            )
        )

    def _annotate_saved_analysis(
        self,
        item: ExperimentItem,
        *,
        show_on_source: bool = True,
    ) -> dict:
        metadata = get_analysis_metadata(item)
        if metadata is None:
            return {}
        metadata = add_analysis_annotation(
            metadata,
            label=item.name,
            color_index=self._next_analysis_color_index(),
        )
        metadata[ANALYSIS_ANNOTATION_KEY]["shown"] = bool(show_on_source)
        self._store_analysis_metadata(item, metadata)
        if show_on_source:
            self.set_analysis_geometry_visible(item.item_id, True)
        else:
            source = metadata.get("source", {})
            self._refresh_source_annotations(
                str(source.get("item_id", "")) if isinstance(source, dict) else ""
            )
        return metadata

    def save_line_profile(self) -> None:
        window = self.line_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        distance = np.asarray(window._x, dtype=np.float64)
        distance_attrs = dict(metadata["result"]["distance_axis_attrs"])
        if window.is_calibrated():
            # Save what the user sees: distances in calibrated units.
            distance = distance * float(window.x_scale())
            distance_attrs.update(
                {
                    "units": window.calibration_unit(),
                    "long_name": "calibrated distance",
                    "calibration_scale": float(window.x_scale()),
                    "calibration_reference": float(
                        window._calibration_reference[0]
                    ),
                }
            )
        profile = line_profile_data_array(
            distance,
            window._y,
            metadata=metadata,
            distance_attrs=distance_attrs,
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_lprof",
            kind="line profile",
        )
        source_id = str(
            metadata.get("source", {}).get("item_id", "")
            if isinstance(metadata.get("source"), dict)
            else ""
        )
        metadata = self._annotate_saved_analysis(
            item,
            show_on_source=self.experiment.get(source_id) is not None,
        )
        self._refresh_profile_overview_for_metadata(metadata)

    def save_xps_profile(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        self.xps_profile_window = window
        metadata = window._analysis_metadata
        profile = line_profile_data_array(
            window._x,
            window._y,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(
            item,
            show_on_source=False,
        )
        self._refresh_profile_overview_for_metadata(metadata)

    def save_z_profile(self) -> None:
        window = self.z_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        profile = z_profile_data_array(
            window._x,
            window._y,
            metadata=metadata,
            z_attrs=metadata["result"]["z_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_zprof",
            kind="z profile",
        )
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def _save_profile_operation(
        self,
        window,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        if window is None or not isinstance(window._analysis_metadata, dict):
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return
        metadata = deepcopy(window._analysis_metadata)
        parameters = dict(metadata.get("parameters", {}))
        operation_details = deepcopy(dict(details))
        if (
            "w2" in operation_details.get("variables", [])
            and window.comparison_enabled()
        ):
            operation_details["comparison_path"] = window.comparison_path()
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "live_profile_window"
        metadata["result"] = result_metadata

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(result_name)).strip("_")
        safe_name = safe_name or "operation"
        if profile_type == "line":
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=result_metadata.get(
                    "distance_axis_attrs",
                    {"long_name": "distance"},
                ),
            )
            kind = "line profile"
            suffix = "lprof"
        else:
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=result_metadata.get(
                    "z_axis_attrs",
                    {"long_name": "z"},
                ),
            )
            kind = "z profile"
            suffix = "zprof"
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_{safe_name}_{suffix}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            item, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(item.item_id)
        return item

    def _save_1d_profile_operation(
        self,
        target,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        """Save the result of a 1D operation next to its profile; returns
        the saved item (None when nothing was saved)."""
        if isinstance(target, SavedProfileWindow):
            return self._save_saved_profile_operation(
                target,
                x_values,
                result_values,
                result_name,
                details,
                display=display,
                show_on_source=show_on_source,
            )
        if isinstance(target, SavedProfilesOverviewWindow):
            payload = target.operation_result_payload(
                x_values,
                result_values,
                result_name,
                details,
            )
            if payload is None:
                return None
            return self._save_overview_profile_operation(
                *payload, display=display, show_on_source=show_on_source
            )
        return self._save_profile_operation(
            target,
            profile_type,
            x_values,
            result_values,
            result_name,
            details,
            display=display,
            show_on_source=show_on_source,
        )

    def _save_saved_profile_operation(
        self,
        window: SavedProfileWindow,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        item = self.experiment.get(window.item_id)
        if item is None or item.profile is None:
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return None
        metadata = get_analysis_metadata(item)
        if not isinstance(metadata, dict):
            # A profile loaded from a file (an Igor wave, say) has no
            # analysis record: save the result as a profile like it.
            saved = self._save_plain_profile_operation(
                item, x, values, result_name, details
            )
            if display:
                self.display_experiment_item(saved.item_id)
            return saved
        metadata = deepcopy(metadata)
        parameters = dict(metadata.get("parameters", {}))
        operation_details = deepcopy(dict(details))
        operation_details["input_profiles"] = [
            {
                "variable": "w1",
                "item_id": item.item_id,
                "name": item.name,
            }
        ]
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "saved_profile_window"
        metadata["result"] = result_metadata

        axis_name = item.profile.dims[0]
        axis_attrs = dict(item.profile.coords[axis_name].attrs)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(result_name)).strip("_")
        safe_name = safe_name or "operation"
        analysis_type = str(metadata.get("analysis_type", item.kind))
        if analysis_type == "z_profile" or item.kind.casefold().startswith("z"):
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=axis_attrs,
            )
            kind = "z profile"
            suffix = "zprof"
        else:
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=axis_attrs,
            )
            kind = "line profile"
            suffix = "lprof"
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name}_{suffix}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            saved, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(saved.item_id)
        return saved

    def _save_plain_profile_operation(
        self,
        item: ExperimentItem,
        x: np.ndarray,
        values: np.ndarray,
        result_name: str,
        details: dict,
        *,
        inputs: list[dict] | None = None,
    ) -> ExperimentItem:
        """The result of a 1D operation on a profile without an analysis
        record: a profile with the source's axis, units and kind, and the
        operation under ``PROFILE_OPERATION_METADATA_KEY`` (with ``inputs``
        as its input profiles, else the source)."""
        source = item.profile
        axis_name = source.dims[0]
        attrs = {
            key: deepcopy(value)
            for key, value in source.attrs.items()
            if key != PROFILE_OPERATION_METADATA_KEY
        }
        operation = deepcopy(dict(details))
        operation["input_profiles"] = deepcopy(inputs) if inputs else [
            {"variable": "w1", "item_id": item.item_id, "name": item.name}
        ]
        attrs[PROFILE_OPERATION_METADATA_KEY] = operation
        profile = xr.DataArray(
            np.asarray(values, dtype=np.float64),
            dims=(axis_name,),
            coords={
                axis_name: xr.DataArray(
                    np.asarray(x, dtype=np.float64),
                    dims=(axis_name,),
                    attrs=dict(source.coords[axis_name].attrs)
                    if axis_name in source.coords
                    else {},
                )
            },
            attrs=attrs,
            name=source.name,
        )
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(result_name)).strip("_")
        return self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name or 'operation'}",
            kind=str(item.kind or "profile"),
        )

    def _profile_target_axis_labels(self, target) -> tuple[str, str]:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            ordered = (
                target._ordered_operation_items(analysis_type)
                if analysis_type is not None
                else []
            )
            if ordered:
                metadata = get_analysis_metadata(ordered[0])
                result = (
                    metadata.get("result", {})
                    if isinstance(metadata, dict)
                    else {}
                )
                axis_name = ordered[0].profile.dims[0]
                return (
                    str(result.get("x_label", axis_name)),
                    str(result.get("y_label", "Signal")),
                )
            return ("x", "Signal")
        if isinstance(target, SavedProfileWindow):
            item = self.experiment.get(target.item_id)
            metadata = get_analysis_metadata(item) if item is not None else None
            result = metadata.get("result", {}) if isinstance(metadata, dict) else {}
            if item is not None and item.profile is not None:
                axis_name = item.profile.dims[0]
            else:
                axis_name = "x"
            return (
                str(result.get("x_label", axis_name)),
                str(result.get("y_label", "Signal")),
            )
        return (
            str(getattr(target, "_x_label", "x")),
            str(getattr(target, "_y_label", "Signal")),
        )

    def open_profile_baseline_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "Baseline Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = BaselineSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(
            lambda x_out, y_out, name, details, target=target, profile_type=profile_type: (
                self._save_1d_profile_operation(
                    target,
                    profile_type,
                    x_out,
                    y_out,
                    name,
                    details,
                )
            )
        )
        window.closed.connect(self._remove_profile_baseline_window)
        self.profile_baseline_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_profile_baseline_window(
        self,
        window: BaselineSubtractionWindow,
    ) -> None:
        if window in self.profile_baseline_windows:
            self.profile_baseline_windows.remove(window)

    def open_xps_background_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "XPS Background Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = XPSBackgroundSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(
            lambda x_out, y_out, name, details, target=target, profile_type=profile_type: (
                self._save_1d_profile_operation(
                    target,
                    profile_type,
                    x_out,
                    y_out,
                    name,
                    details,
                )
            )
        )
        window.closed.connect(self._remove_xps_background_window)
        self.xps_background_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_xps_background_window(
        self,
        window: XPSBackgroundSubtractionWindow,
    ) -> None:
        if window in self.xps_background_windows:
            self.xps_background_windows.remove(window)

    def open_peak_fit(self, target=None, profile_type: str | None = None) -> None:
        """Peak fitting of the active 1D profile (XPS core levels, XAS
        edges)."""
        target = target or self._one_d_operations_target
        if profile_type is None:
            profile_type = self._one_d_operations_profile_type
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "Peak fitting.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or np.count_nonzero(
            np.isfinite(x) & np.isfinite(y)
        ) < 4:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has too few points to fit.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = PeakFitWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(
            lambda curves, target=target, profile_type=profile_type: (
                self._save_peak_fit_curves(target, profile_type, curves)
            )
        )
        window.closed.connect(self._remove_peak_fit_window)
        # Closed is gone: its fit, plots and undo steps are freed.
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.peak_fit_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _save_peak_fit_curves(self, target, profile_type: str, curves) -> None:
        """Save the curves of a peak fit: the fit is shown, the background
        and the components go to the Data Browser beside it."""
        saved = []
        try:
            for index, (x_values, y_values, name, details) in enumerate(curves):
                # Only the fit opens and marks the image: the background
                # and the lines go to the Data Browser beside it.
                item = self._save_1d_profile_operation(
                    target,
                    profile_type,
                    x_values,
                    y_values,
                    name,
                    details,
                    display=index == 0,
                    show_on_source=index == 0,
                )
                if item is not None:
                    saved.append(item)
        except RuntimeError:  # the profile window was closed meanwhile
            pass
        if not saved:
            QMessageBox.information(
                self,
                "Save fit",
                "Nothing was saved: the profile this fit was made from is no "
                "longer there (closed or removed). Open it again and fit it "
                "from there.",
            )
            return
        self.statusBar().showMessage(
            f"Saved {saved[0].name} and {len(saved) - 1} more curves in "
            f"{self.experiment.folder_path(saved[0].parent_id)}"
        )

    def _remove_peak_fit_window(self, window: PeakFitWindow) -> None:
        if window in self.peak_fit_windows:
            self.peak_fit_windows.remove(window)

    # ------------------------------------------------------------ sum rules
    SUM_RULE_REGIONS = (
        ("roi", "Area in the image window"),
        ("image", "Whole image"),
    )

    def _sum_rule_sources(self) -> list[tuple[str, str]]:
        """(item id, label) of the datasets that give a spectrum for the
        sum rules: energy stacks and 1D profiles of eight points or more."""
        entries = []
        for item in self.experiment.items():
            if item.profile is not None:
                if item.profile.ndim == 1 and item.profile.size >= 8:
                    entries.append((item.item_id, f"{item.name}  (profile)"))
            elif (
                item.is_image
                and item.stack is not None
                and not item.is_4d
                and item.stack.n_images >= 8
            ):
                entries.append(
                    (item.item_id, f"{item.name}  ({item.stack.n_images} energies)")
                )
        return entries

    def _sum_rule_pair(
        self,
        entries: list[tuple[str, str]],
        current: tuple[str | None, str | None] = (None, None),
    ) -> tuple[str | None, str | None]:
        """w1 and w2: two datasets selected in the Data Browser, else the
        ones chosen before, else the active image and another of the same
        size (the other helicity), else the first two."""
        ids = [item_id for item_id, _label in entries]
        selected = [i for i in self.workspace.selected_item_ids() if i in ids]
        if len(selected) >= 2:
            return selected[0], selected[1]
        if current[0] in ids and current[1] in ids:
            return current
        if self.active_window_id in ids:
            first = self.active_window_id
        elif selected:
            first = selected[0]
        elif ids:
            first = ids[0]
        else:
            return None, None
        item = self.experiment.get(first)

        def same_kind(other: ExperimentItem | None) -> bool:
            if other is None or other.item_id == first:
                return False
            if item.profile is None and other.profile is None:
                return other.stack.data.shape == item.stack.data.shape
            return (item.profile is None) == (other.profile is None)

        second = next(
            (i for i in ids if same_kind(self.experiment.get(i))),
            next((i for i in ids if i != first), None),
        )
        return first, second

    def open_sum_rules(self) -> None:
        """The XMCD sum rules of two helicity spectra: two energy stacks
        (the area drawn in the image window, or the whole image) or two
        saved z-profiles."""
        window = self.sum_rules_window
        created = window is None
        if created:
            window = SumRulesWindow(parent=self)
            window.sources_changed.connect(self._update_sum_rules_spectra)
            window.save_requested.connect(self._save_sum_rule_curves)
            window.closed.connect(lambda _window: self._sum_rules_timer.stop())
            self.sum_rules_window = window
        entries = self._sum_rule_sources()
        w1, w2 = self._sum_rule_pair(
            entries, (None, None) if created else window.source_ids()
        )
        window.set_sources(
            entries, w1, w2, list(self.SUM_RULE_REGIONS),
            "roi" if created else window.region(),
        )
        self._update_sum_rules_spectra()
        if created:
            place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _refresh_sum_rule_sources(self) -> None:
        """Keep the sum rules' lists of datasets current while the window
        shows (datasets added, renamed or removed); the spectra are made
        again when w1 or w2 is gone."""
        window = self.sum_rules_window
        if window is None or not window.isVisible():
            return
        entries = self._sum_rule_sources()
        if entries != window.source_entries():
            ids = {item_id for item_id, _label in entries}
            current = window.source_ids()
            w1, w2 = (item_id if item_id in ids else None for item_id in current)
            window.set_sources(
                entries, w1, w2, list(self.SUM_RULE_REGIONS), window.region()
            )
            if (w1, w2) != current:
                self._sum_rules_timer.start()
                return
        self._sum_rules_follow_sources()

    def _sum_rules_state(self, item_ids) -> list:
        """What w1 and w2 are now: their data and metadata objects (which
        processing and edits replace; a drawing on the image does not) and
        the chunk a 4D dataset shows."""
        state = []
        for item_id in item_ids:
            item = self.experiment.get(str(item_id)) if item_id else None
            state.append(
                None if item is None
                else (item.change_signature(), item.current_chunk)
            )
        return state

    def _sum_rules_follow_sources(self) -> None:
        """Make the spectra again when w1 or w2 changed since they were
        made (processed, edited, another chunk shown)."""
        window = self.sum_rules_window
        if window is None or not window.isVisible():
            return
        if self._sum_rules_state(window.source_ids()) != self._sum_rules_made_from:
            self._sum_rules_timer.start()

    def _sum_rule_stack(self, item: ExperimentItem | None) -> bool:
        return item is not None and item.profile is None and item.stack is not None

    def _sum_rules_region_owner(self) -> str | None:
        """The stack whose image window gives the area: w1, or w2 when w1
        is a profile."""
        window = self.sum_rules_window
        if window is None:
            return None
        for item_id in window.source_ids():
            if item_id and self._sum_rule_stack(self.experiment.get(item_id)):
                return item_id
        return None

    def _update_sum_rules_spectra(self) -> None:
        """Give the sum-rules window the spectra of its w1 and w2."""
        self._sum_rules_timer.stop()
        window = self.sum_rules_window
        if window is None:
            return
        w1_id, w2_id = window.source_ids()
        self._sum_rules_made_from = self._sum_rules_state((w1_id, w2_id))
        message = ""
        if not w1_id or not w2_id:
            message = (
                "Choose w1 (μ+) and w2 (μ−): two energy stacks or two saved "
                "z-profiles."
            )
        elif w1_id == w2_id:
            message = "w1 and w2 are the same dataset: choose the other helicity for w2."
        spectra = None
        if not message:
            try:
                spectra = self._sum_rule_spectra(w1_id, w2_id, window.region())
            except ValueError as exc:
                message = str(exc)
        owner = self._sum_rules_region_owner()
        window.set_region_enabled(owner is not None)
        if spectra is None:
            self._sum_rules_inputs = {}
            window.clear_spectra(message)
            return
        self._sum_rules_inputs = spectra["inputs"]
        (x1, y1), (x2, y2) = spectra["curves"]
        window.set_spectra(
            x1, y1, y2,
            w2_x=x2,
            x_label=spectra["x_label"],
            names=spectra["names"],
            region_text=spectra["region_text"],
            sources=spectra["record"],
        )

    def _sum_rule_spectra(self, w1_id: str, w2_id: str, region: str) -> dict:
        """The spectra of w1 and w2: a stack's mean over the area drawn in
        the image window (the same pixels in both stacks) or over the whole
        image; a profile as it is. ValueError with what to do when they
        cannot be made."""
        items = [self.experiment.get(w1_id), self.experiment.get(w2_id)]
        if any(item is None for item in items):
            raise ValueError("w1 or w2 is no longer in the Data Browser.")
        stacks = [item for item in items if self._sum_rule_stack(item)]
        mask = None
        geometry = None
        region_text = ""
        if stacks:
            owner = stacks[0]
            shape = tuple(owner.stack.data.shape[1:])
            units = {"x": owner.stack.axis_units("x"), "y": owner.stack.axis_units("y")}
            if region == "roi":
                for other in stacks[1:]:
                    if tuple(other.stack.data.shape[1:]) != shape:
                        raise ValueError(
                            f"{owner.name} and {other.name} have images of different "
                            "sizes: one area needs aligned stacks of one size (or "
                            "choose Whole image)."
                        )
                display = self._sum_rules_display(owner.item_id)
                if display is None:
                    raise ValueError(
                        f"Open {owner.name} in an image window and draw an area "
                        "there, or choose Whole image."
                    )
                selection_type = display.viewer.active_selection_type()
                if selection_type not in {"point", "rectangle", "circle", "ellipse", "polygon"}:
                    raise ValueError(
                        f"Draw an area (rectangle, ellipse, polygon) in the image "
                        f"window of {owner.name}, or choose Whole image."
                    )
                selection = display.viewer.selection_geometry()
                mask = display.viewer.selection_mask()
                if selection is None or mask is None or not np.any(mask):
                    raise ValueError("The area holds no pixels.")
                if tuple(mask.shape) != shape:
                    raise ValueError("The area does not fit the images of w1 and w2.")
                geometry, _bounds = self._selection_metadata(
                    owner, display, selection_type, selection, mask
                )
                count = int(np.count_nonzero(mask))
                region_text = f"{selection_type.capitalize()} in {owner.name}: {count} px"
            else:
                counts = [int(np.prod(item.stack.data.shape[1:])) for item in stacks]
                geometry = {"type": "whole_image", "pixel_count": counts[0], "axis_units": units}
                region_text = (
                    f"Whole image: {counts[0]} px" if len(set(counts)) == 1
                    else f"Whole images: {' and '.join(str(n) for n in counts)} px"
                )
        curves = []
        labels = []
        record = {}
        for variable, item in zip(("w1", "w2"), items):
            if self._sum_rule_stack(item):
                values = self._layer_means(item.stack.data, mask)
                x = np.asarray(item.stack.z_coords, dtype=np.float64)
                labels.append(item.stack.axis_label("z"))
            else:
                profile = item.profile
                axis = profile.dims[0]
                x = np.asarray(
                    profile.coords[axis].values if axis in profile.coords
                    else np.arange(profile.size),
                    dtype=np.float64,
                )
                values = np.asarray(profile.values, dtype=np.float64)
                labels.append(self._profile_axis_label(profile))
            curves.append((x, values))
            record[variable] = {
                "item_id": item.item_id,
                "name": item.name,
                "data_browser_path": self.experiment.item_path(item.item_id),
                "kind": "stack" if self._sum_rule_stack(item) else "profile",
            }
        if stacks:
            record["region"] = {"mode": region, "geometry": deepcopy(geometry)}
        return {
            "curves": curves,
            "names": (items[0].name, items[1].name),
            "x_label": labels[0],
            "region_text": region_text,
            "record": record,
            "inputs": {
                "w1": items[0].item_id,
                "w2": items[1].item_id,
                "region": region if stacks else None,
                "geometry": geometry,
                "x_label": labels[0],
            },
        }

    def _sum_rules_display(self, item_id: str):
        """The image window of ``item_id`` whose area the sum rules take:
        the active one, else one with an area drawn, else the first."""
        displays = list(self._stack_displays_for_item(str(item_id)))
        active = self._active_stack_display_window
        with_area = [
            display for display in displays
            if area_selection(display.viewer) is not None
            or display.viewer.point_selection.isVisible()
        ]
        if active in with_area:
            return active
        if with_area:
            return with_area[0]
        if active in displays:
            return active
        return self.stack_display_windows.get(str(item_id))

    @staticmethod
    def _layer_means(data, mask) -> np.ndarray:
        """The mean of each layer of a stack over ``mask`` (or all of it),
        NaN pixels left out; one layer at a time, and only the rows and
        columns the mask reaches, so a large stack is not read whole."""
        values = np.empty(int(data.shape[0]), dtype=np.float64)
        rows = columns = slice(None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            filled_rows = np.flatnonzero(mask.any(axis=1))
            filled_columns = np.flatnonzero(mask.any(axis=0))
            if filled_rows.size and filled_columns.size:
                rows = slice(int(filled_rows[0]), int(filled_rows[-1]) + 1)
                columns = slice(int(filled_columns[0]), int(filled_columns[-1]) + 1)
                mask = mask[rows, columns]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a layer of NaN
            for index in range(values.size):
                layer = np.asarray(data[index, rows, columns])
                values[index] = np.nanmean(
                    layer[mask] if mask is not None else layer, dtype=np.float64
                )
        return values

    def _schedule_sum_rules_update(self, item_id: str) -> None:
        """The area changed in an image window: update the sum rules when
        their spectra come from it."""
        window = self.sum_rules_window
        if (
            window is None
            or not window.isVisible()
            or window.region() != "roi"
            or self._sum_rules_region_owner() != str(item_id)
        ):
            return
        self._sum_rules_timer.start()

    def _save_sum_rule_curves(self, payload) -> None:
        """Save the XMCD, the XAS and the edge steps of the sum rules (with
        the points, integrals and moments); the XMCD is shown."""
        inputs = dict(self._sum_rules_inputs)
        first = self.experiment.get(str(inputs.get("w1", "")))
        second = self.experiment.get(str(inputs.get("w2", "")))
        if first is None or second is None:
            QMessageBox.information(
                self,
                "Save sum rules",
                "Nothing was saved: w1 or w2 is no longer in the Data Browser.",
            )
            return
        sources = [
            {"variable": "w1", "item_id": first.item_id, "name": first.name},
            {"variable": "w2", "item_id": second.item_id, "name": second.name},
        ]
        y_labels = {
            "xmcd": "XMCD (edge step = 1)",
            "xas": "XAS (edge step = 1)",
            "edge steps": "Edge steps (edge step = 1)",
        }
        saved = []
        for index, (x_values, y_values, name, details) in enumerate(payload):
            operation = deepcopy(dict(details))
            operation["input_profiles"] = deepcopy(sources)
            y_label = y_labels.get(str(details.get("curve", "")), "Signal")
            saved.append(
                self._save_sum_rule_curve(
                    first, x_values, y_values, str(name), operation, inputs,
                    y_label, show_on_source=index == 0,
                )
            )
        if not saved:
            return
        self.display_experiment_item(saved[0].item_id)
        self.statusBar().showMessage(
            f"Saved {saved[0].name} and {len(saved) - 1} more curves in "
            f"{self.experiment.folder_path(saved[0].parent_id)}"
        )

    def _save_sum_rule_curve(
        self,
        source: ExperimentItem,
        x_values,
        y_values,
        name: str,
        operation: dict,
        inputs: dict,
        y_label: str,
        *,
        show_on_source: bool,
    ) -> ExperimentItem:
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(y_values, dtype=np.float64)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "sum_rules"
        if self._sum_rule_stack(source):
            z_attrs = dict(source.stack.data_array.coords["z"].attrs)
            metadata = analysis_metadata(
                "z_profile",
                source,
                deepcopy(inputs.get("geometry") or {}),
                data_browser_path=self.experiment.item_path(source.item_id),
                parameters={
                    "statistic": "mean",
                    "statistic_label": "mean value",
                    "profile_operation": operation,
                },
                result={
                    "x_label": str(inputs.get("x_label", "")),
                    "y_label": y_label,
                    "data_name": safe_name,
                    "z_axis_attrs": z_attrs,
                    "derived_profile_name": name,
                    "operation_source": "sum_rules_window",
                },
            )
            profile = z_profile_data_array(x, values, metadata=metadata, z_attrs=z_attrs)
            item = self._save_line_analysis(
                profile, name=f"{source.name}_{safe_name}_zprof", kind="z profile"
            )
            annotated = self._annotate_saved_analysis(
                item, show_on_source=show_on_source and inputs.get("region") == "roi"
            )
            self._refresh_profile_overview_for_metadata(annotated)
            return item
        metadata = get_analysis_metadata(source)
        if isinstance(metadata, dict):
            metadata = deepcopy(metadata)
            parameters = dict(metadata.get("parameters", {}))
            parameters["profile_operation"] = operation
            metadata["parameters"] = parameters
            result = dict(metadata.get("result", {}))
            result.update(
                {
                    "y_label": y_label,
                    "derived_profile_name": name,
                    "operation_source": "sum_rules_window",
                }
            )
            metadata["result"] = result
            axis = source.profile.dims[0]
            z_attrs = (
                dict(source.profile.coords[axis].attrs) if axis in source.profile.coords else {}
            )
            profile = z_profile_data_array(x, values, metadata=metadata, z_attrs=z_attrs)
            item = self._save_line_analysis(
                profile, name=f"{source.name}_{safe_name}_zprof", kind="z profile"
            )
            annotated = self._annotate_saved_analysis(item, show_on_source=False)
            self._refresh_profile_overview_for_metadata(annotated)
            return item
        return self._save_plain_profile_operation(
            source, x, values, name, operation, inputs=operation["input_profiles"]
        )

    def save_plane_profile(self) -> None:
        window = self.line_slice_window
        if (
            window is None
            or window._slice_image.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        source = metadata["source"]
        stack = plane_profile_stack(
            window._distance,
            window._z_values,
            window._slice_image,
            name=f"{window._source_name}_pprof",
            source_path=(
                source.get("system_path") or source.get("source_path")
            ),
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
            z_attrs=metadata["result"]["z_axis_attrs"],
        )
        item = self._save_analysis_stack(stack, kind="plane profile")
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def _refresh_profile_overview_for_metadata(
        self,
        metadata: dict,
    ) -> None:
        source = metadata.get("source", {})
        source_id = (
            str(source.get("item_id", ""))
            if isinstance(source, dict)
            else ""
        )
        self._refresh_saved_profiles_for_source(source_id)

    def _refresh_saved_profiles_for_source(self, source_id: str) -> None:
        source_id = str(source_id)
        self._refresh_source_annotations(source_id)
        analyses = self._saved_analyses_for_source(source_id)
        display = self.stack_display_windows.get(source_id)
        if display is not None:
            display.set_saved_profiles_available(bool(analyses))
        if source_id in self.saved_profile_overview_windows:
            if analyses and self.experiment.get(source_id) is not None:
                self.show_saved_profiles_overview(source_id)
            else:
                window = self.saved_profile_overview_windows.pop(source_id)
                window.close()

    def set_item_chunk(self, item_id: str, index: int) -> None:
        """Show chunk ``index`` of a 4D dataset in all its windows.

        The 3D tools then work on that chunk (``item.stack``); the layer
        shown stays the same. Profiles of the dataset follow.
        """
        item = self.experiment.get(str(item_id))
        if item is None or not item.is_4d:
            return
        full = item.full_stack
        index = min(max(int(index), 0), full.n_chunks - 1)
        if index == item.current_chunk:
            return
        item.chunk_index = index
        for window in self._stack_displays_for_item(item.item_id):
            window.set_stack(item.stack, item.name)
        self._sum_rules_follow_sources()
        if item.item_id != self.active_window_id:
            return
        self._sync_processing_target()
        # Profiles of the shown chunk follow (line profiles follow the frame
        # change that set_stack sends).
        if self.z_profile_window is not None and self.z_profile_window.isVisible():
            self.plot_z_profile(show_errors=False, bring_to_front=False)
        if self.line_slice_window is not None and self.line_slice_window.isVisible():
            self.plot_line_slice(show_errors=False, bring_to_front=False)
        t_window = getattr(self, "t_profile_window", None)
        if t_window is not None and t_window.isVisible():
            t_window.set_current_frame(
                index, raw_value=full.t_value(index)
            )

    # ------------------------------- 4D: the 4D data processing panel
    def _active_4d_context(self, title: str):
        """The active 4D dataset and its window, or None (with a message)."""
        context = self._active_context()
        if context is None:
            return None
        item, display = context
        if not item.is_4d:
            QMessageBox.information(
                self,
                title,
                f"{item.name} has no chunks: this needs 4D data.",
            )
            return None
        return item, display

    def _ask_chunks(self, item: ExperimentItem, title: str, prompt: str) -> list[int] | None:
        full = item.full_stack
        value, accepted = QInputDialog.getText(
            self,
            title,
            f"{prompt} (0-based chunks or ranges such as 0,3,5-8; "
            f"0–{full.n_chunks - 1}):",
            text=str(item.current_chunk),
        )
        if not accepted:
            return None
        try:
            return chunk_ops.parse_chunk_selection(value, full.n_chunks)
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return None

    def extract_active_chunks(self) -> None:
        """4D data processing ▸ Extract chunk: chunks of a 4D dataset as a
        new dataset."""
        context = self._active_4d_context("Extract chunk")
        if context is None:
            return
        item, _display = context
        indices = self._ask_chunks(item, "Extract chunk", "Chunks to copy")
        if indices is None:
            return
        result = chunk_ops.extract_chunks(item.full_stack, indices)
        self._record_image_operation(
            result,
            item,
            "extract_chunks",
            function_name="extract_chunks",
            chunks=list(indices),
        )
        name = (
            f"{item.name}_chunk{indices[0]}"
            if len(indices) == 1
            else f"{item.name}_chunks"
        )
        saved = self._save_derived_image(result, name=name, kind="extracted chunks")
        self.statusBar().showMessage(
            f"Extracted {len(indices)} chunk(s) of {item.name} as {saved.name}."
        )

    def split_active_chunks_to_folder(self) -> None:
        """4D data processing ▸ Split to folder: every chunk as a 3D stack in
        a folder."""
        context = self._active_4d_context("Split to folder")
        if context is None:
            return
        item, _display = context
        folder = self.experiment.create_folder(
            self._unique_child_folder_name(item.parent_id, f"{item.name}_chunks"),
            parent_id=item.parent_id,
        )
        saved_items = []
        for index, chunk in enumerate(chunk_ops.split_chunks(item.full_stack)):
            self._record_image_operation(
                chunk,
                item,
                "split_chunks",
                function_name="split_chunks",
                chunks=[index],
                split_folder=folder.name,
            )
            saved_items.append(
                self.experiment.add_stack(
                    chunk,
                    name=chunk.name,
                    kind="extracted chunk",
                    derived=True,
                    parent_id=folder.folder_id,
                )
            )
        self._refresh_browser(select_id=saved_items[0].item_id if saved_items else folder.folder_id)
        self._mark_experiment_dirty("split_chunks")
        self.statusBar().showMessage(
            f"Split {item.name} into {len(saved_items)} stacks in {folder.name}."
        )

    def remove_active_chunks(self) -> None:
        """4D data processing ▸ Remove chunks (in place, with a backup)."""
        context = self._active_4d_context("Remove chunks")
        if context is None:
            return
        item, display = context
        indices = self._ask_chunks(item, "Remove chunks", "Chunks to remove")
        if indices is None:
            return
        try:
            result = chunk_ops.remove_chunks(item.full_stack, indices)
        except ValueError as exc:
            QMessageBox.warning(self, "Remove chunks", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "remove_chunks",
            function_name="remove_chunks",
            removed_chunks=list(indices),
            chunks="all",
        )
        if item.current_chunk in indices:
            item.chunk_index = 0
        else:
            item.chunk_index = item.current_chunk - sum(1 for i in indices if i < item.current_chunk)
        self._replace_active_processed_stack(item, display, result, whole=True)
        self.statusBar().showMessage(
            f"Removed {len(indices)} chunk(s) from {item.name}; backup retained."
        )

    def swap_active_layers_and_chunks(self) -> None:
        """4D data processing ▸ Swap z ↔ t (in place, with a backup)."""
        context = self._active_4d_context("Swap z ↔ t")
        if context is None:
            return
        item, display = context
        result = chunk_ops.swap_z_and_t(item.full_stack)
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "swap_z_and_t",
            function_name="swap_z_and_t",
            chunks="all",
        )
        # The same image stays on screen: chunk c, layer l → chunk l, layer c.
        chunk, layer = item.current_chunk, display.current_index
        item.chunk_index = layer
        for window in self._stack_displays_for_item(item.item_id):
            window.current_index = chunk
        self._replace_active_processed_stack(item, display, result, whole=True)
        self.statusBar().showMessage(
            f"Swapped layers and chunks of {item.name}; backup retained."
        )

    def reduce_active_chunks(self, how: str) -> None:
        """4D data processing ▸ Average / Sum chunks: a new 3D stack."""
        title = "Average chunks" if how == "mean" else "Sum chunks"
        context = self._active_4d_context(title)
        if context is None:
            return
        item, _display = context
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = chunk_ops.reduce_chunks(item.full_stack, how)
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            f"{how}_of_chunks",
            function_name="reduce_chunks",
            statistic=how,
            chunks="all",
        )
        suffix = "tavg" if how == "mean" else "tsum"
        saved = self._save_derived_image(
            result, name=f"{item.name}_{suffix}", kind=title.lower()
        )
        self.statusBar().showMessage(f"{title} of {item.name} as {saved.name}.")

    def _selection_region(
        self, item: ExperimentItem, display, title: str, *, quiet: bool = False
    ):
        """(mask, geometry metadata, physical bounds) of the image window's
        selection, or None (with a message unless ``quiet``)."""
        selection_type = display.viewer.active_selection_type()
        if selection_type not in {"point", "rectangle", "circle", "ellipse", "polygon"}:
            if not quiet:
                QMessageBox.information(
                    self,
                    title,
                    "Draw a region (or a point) in the image window first.",
                )
            return None
        geometry = display.viewer.selection_geometry()
        mask = display.viewer.selection_mask()
        if geometry is None or not np.any(mask):
            if not quiet:
                QMessageBox.information(self, title, "The selection contains no pixels.")
            return None
        if selection_type == "rectangle":
            roi_phys = display.viewer.get_roi_bounds()
            roi_px = item.stack.physical_roi_to_pixel(roi_phys)
            geometry_metadata = rectangular_roi_metadata(item, roi_phys, roi_px)
        else:
            if "bounds" in geometry:
                roi_phys = tuple(float(v) for v in geometry["bounds"])
            elif "point" in geometry:
                x, y = geometry["point"]
                roi_phys = (float(x), float(y), 0.0, 0.0)
            else:
                vertices = np.asarray(geometry["points"], dtype=float)
                x0, y0 = np.min(vertices, axis=0)
                x1, y1 = np.max(vertices, axis=0)
                roi_phys = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            geometry_metadata = {
                **geometry,
                "coordinate_space": "physical",
                "pixel_count": int(np.count_nonzero(mask)),
                "axis_units": {
                    "x": item.stack.axis_units("x"),
                    "y": item.stack.axis_units("y"),
                },
            }
        return mask, geometry_metadata, roi_phys

    def _ensure_t_profile_window(self) -> TProfileWindow:
        if self.t_profile_window is None:
            self.t_profile_window = TProfileWindow(self)
            self._connect_process_menu(self.t_profile_window)
            self.t_profile_window.save_requested.connect(self.save_t_profile)
            self.t_profile_window.layer_change_requested.connect(
                self._set_t_profile_source_chunk
            )
            self._place_window_on_available_screen(
                self.t_profile_window,
                force=True,
            )
        return self.t_profile_window

    def _set_t_profile_source_chunk(self, index: int) -> None:
        """Dragging the t profile's marker shows that chunk."""
        window = self.t_profile_window
        if window is None:
            return
        display = self._display_for_profile_window(window)
        if display is None or not isinstance(display, StackDisplayWindow):
            display = self._active_stack_display_window
        if display is not None:
            self.set_item_chunk(display.item_id, int(index))

    def plot_t_profile(self, *, show_errors: bool = True, bring_to_front: bool = True) -> None:
        """4D data processing ▸ t profile: the region's mean (or sum) on the
        layer shown, for every chunk."""
        context = self._active_context(show_message=show_errors)
        if context is None:
            return
        item, display = context
        if not item.is_4d:
            if show_errors:
                QMessageBox.information(
                    self, "t profile", f"{item.name} has no chunks: a t profile needs 4D data."
                )
            return
        region = self._selection_region(
            item, display, "t profile", quiet=not show_errors
        )
        if region is None:
            return
        mask, geometry_metadata, roi_phys = region
        full = item.full_stack
        layer = int(display.current_index)
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        values = chunk_ops.t_profile(full, mask, layer, statistic=mode)
        if mode == "mean":
            y_label, statistic, export_name = "Mean value", "mean value", "mean_value"
        else:
            y_label, statistic, export_name = "Summed ROI intensity", "summed intensity", "summed_roi_intensity"
        layer_text = format_axis_value(full.z_value(layer), full.axis_units("z"))
        metadata = analysis_metadata(
            "t_profile",
            item,
            geometry_metadata,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "statistic": mode,
                "statistic_label": statistic,
                "layer": layer,
                "layer_value": float(full.z_value(layer)),
            },
            result={
                "x_label": full.axis_label("t"),
                "y_label": y_label,
                "data_name": export_name,
                "t_axis_attrs": dict(full.data_array.coords["t"].attrs),
            },
        )
        window = self._ensure_t_profile_window()
        window.set_profile(
            values,
            full.t_coords,
            roi_phys,
            item.name,
            x_label=full.axis_label("t"),
            y_label=y_label,
            title=f"{y_label} vs t (layer {layer}, {layer_text})",
            statistic_text=statistic,
            export_column_name=export_name,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        window.set_current_frame(item.current_chunk, raw_value=full.t_value(item.current_chunk))
        if bring_to_front:
            self._show_graph_linked_window(window, display)

    def save_t_profile(self) -> None:
        window = self.t_profile_window
        if (
            window is None
            or window._x.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        profile = xr.DataArray(
            np.asarray(window._y, dtype=np.float64),
            dims=("t",),
            coords={
                "t": xr.DataArray(
                    np.asarray(window._x, dtype=np.float64),
                    dims=("t",),
                    attrs=deepcopy(metadata["result"].get("t_axis_attrs", {})),
                )
            },
            attrs={
                "analysis_type": "t_profile",
                ANALYSIS_METADATA_KEY: deepcopy(metadata),
            },
            name="signal",
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_tprof",
            kind="t profile",
        )
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def make_active_tz_map(self) -> None:
        """4D data processing ▸ t–z map: the region's mean (or sum) for every
        layer and chunk, as an image (x: z, y: t)."""
        context = self._active_4d_context("t–z map")
        if context is None:
            return
        item, display = context
        region = self._selection_region(item, display, "t–z map")
        if region is None:
            return
        mask, geometry_metadata, _roi = region
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = chunk_ops.tz_map(item.full_stack, mask, statistic=mode)
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            "tz_map",
            function_name="tz_map",
            statistic=mode,
            region=geometry_metadata,
            chunks="all",
        )
        saved = self._save_derived_image(result, name=f"{item.name}_tz", kind="t-z map")
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(f"t–z map of {item.name} as {saved.name}.")

    def combine_stacks_to_4d(self, item_ids) -> None:
        """Data Browser ▸ Combine into 4D… / 4D data processing ▸ Combine
        stacks → 4D."""
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        items = [item for item in items if item is not None and item.is_image]
        if len(items) < 2:
            QMessageBox.information(
                self,
                "Combine into 4D",
                "Select two or more image stacks of one size in the Data Browser.",
            )
            return
        if any(item.is_4d or item.kind == "backup" for item in items):
            QMessageBox.information(
                self,
                "Combine into 4D",
                "Select 3D stacks only (no 4D datasets or backups).",
            )
            return
        dialog = CombineChunksDialog([item.name for item in items], self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        count = len(items)
        try:
            result = chunk_ops.combine_stacks(
                [item.stack for item in items],
                name=settings["name"],
                t_values=[settings["start"] + settings["step"] * i for i in range(count)],
                t_units=settings["units"],
                t_label=settings["label"],
                source_names=[item.name for item in items],
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Combine into 4D", str(exc))
            return
        self._record_image_operation(
            result,
            items[0],
            "combine_stacks",
            function_name="combine_stacks",
            sources=[
                source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
                for item in items
            ],
            chunks="all",
        )
        result.name = settings["name"]
        saved = self.experiment.add_stack(
            result,
            name=settings["name"],
            kind="4D",
            derived=True,
            parent_id=items[0].parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("combine_stacks")
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Combined {count} stacks into the 4D dataset {saved.name}."
        )

    def set_item_all_chunks(self, item_id: str, enabled: bool) -> None:
        """Switch whether processing of a 4D dataset applies to every chunk."""
        item = self.experiment.get(str(item_id))
        if item is None:
            return
        item.all_chunks = bool(enabled) and item.is_4d
        for window in self._stack_displays_for_item(item.item_id):
            setter = getattr(window, "set_all_chunks", None)
            if setter is not None:
                setter(item.all_chunks)

    def _on_display_frame_changed(
        self,
        item_id: str,
        index: int,
        *,
        source_display_id: str | None = None,
    ) -> None:
        self._sync_linked_frame(source_display_id or item_id, index)
        if item_id != self.active_window_id:
            return
        self.processing.set_stxm_frame(index)
        item, _ = self._target_for_id(item_id)
        if item is None:
            return
        self.processing.spin_reference.setMaximum(
            max(0, item.stack.n_images - 1)
        )
        self._sync_alignment_reference_to_frame(item.item_id, index)
        if self.z_profile_window is not None and self.z_profile_window.isVisible():
            self.z_profile_window.set_current_frame(
                index,
                raw_value=item.stack.z_value(index),
            )
        if (
            item.is_4d
            and self.t_profile_window is not None
            and self.t_profile_window.isVisible()
        ):
            # The t profile is of the layer shown.
            self.plot_t_profile(show_errors=False, bring_to_front=False)
        if (
            self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        ):
            self.line_slice_window.set_current_value(item.stack.z_value(index))
        if (
            self.line_profile_window is not None
            and self.line_profile_window.isVisible()
        ):
            self.plot_line_profile(show_errors=False)
        xps_window = self._xps_profile_window_for_source(item_id)
        if xps_window is not None and xps_window.isVisible():
            if xps_window.xps_scale() is None:
                xps_window.set_defaults(
                    start_voltage=self._default_xps_start_voltage(item, index)
                )
            self.plot_xps_profile(
                window=xps_window,
                show_errors=False,
                bring_to_front=False,
            )

    def _on_display_roi_changed(self, item_id: str) -> None:
        item_key = str(item_id)
        self._schedule_sum_rules_update(item_key)
        if item_id == self.active_window_id:
            _, display = self._target_for_id(item_id)
            if display is not None:
                visible = display.viewer.has_roi()
                for checkbox in (
                    self.processing.chk_profile_roi,
                    self.processing.chk_operations_roi,
                ):
                    checkbox.blockSignals(True)
                    checkbox.setChecked(visible)
                    checkbox.blockSignals(False)
                if (
                    not visible
                    and self.processing.chk_alignment_roi.isChecked()
                ):
                    self.processing.chk_alignment_roi.blockSignals(True)
                    self.processing.chk_alignment_roi.setChecked(False)
                    self.processing.chk_alignment_roi.blockSignals(False)
                elif (
                    visible
                    and not self.processing.chk_alignment_roi.isChecked()
                ):
                    self.processing.chk_alignment_roi.blockSignals(True)
                    self.processing.chk_alignment_roi.setChecked(True)
                    self.processing.chk_alignment_roi.blockSignals(False)
                pending = self._pending_profile_after_draw.get(item_key)
                if (
                    pending in {"z", "stxm_od"}
                    and not bool(getattr(display.viewer, "_draw_drag_active", False))
                    and display.viewer.drawing_mode() is None
                ):
                    self._pending_profile_after_draw.pop(item_key, None)
                    if pending == "stxm_od":
                        # The I₀ area is drawn: calculate the OD now.
                        self.stxm_optical_density(show_errors=False)
                        return
                    self.plot_z_profile(
                        show_errors=False,
                        bring_to_front=True,
                    )
                    return
        if (
            item_id == self.active_window_id
            and self.z_profile_window is not None
            and self.z_profile_window.isVisible()
        ):
            self.plot_z_profile(
                show_errors=False,
                bring_to_front=False,
            )
        if (
            item_id == self.active_window_id
            and self.t_profile_window is not None
            and self.t_profile_window.isVisible()
        ):
            self.plot_t_profile(show_errors=False, bring_to_front=False)

    def _on_display_line_changed(self, item_id: str) -> None:
        _item, display = self._target_for_id(str(item_id))
        if display is None:
            return
        if (
            item_id == self.active_window_id
            and self.line_profile_window is not None
            and self.line_profile_window.isVisible()
        ):
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        xps_window = self._xps_profile_window_for_source(str(item_id))
        if (
            xps_window is not None
            and xps_window.isVisible()
            and isinstance(display, StackDisplayWindow)
            and not display.viewer.xps_scale_markers_visible()
        ):
            self.plot_xps_profile(
                window=xps_window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        if item_id == self.active_window_id:
            if (
                self.line_slice_window is not None
                and self.line_slice_window.isVisible()
            ):
                self.plot_line_slice(
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                )

    def _on_plane_profile_line_changed(self, _item_id: str) -> None:
        window = self.line_slice_window
        if window is None:
            return
        if (
            self.line_profile_window is not None
            and self.line_profile_window.isVisible()
            and self._display_for_profile_window(self.line_profile_window)
            is window
        ):
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=window,
            )

    def _on_plane_profile_line_finished(self, item_id: str) -> None:
        self.statusBar().showMessage("Plane-profile line ROI ready.")
        pending = self._pending_profile_after_draw.pop(str(item_id), None)
        if pending == "line":
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=True,
                source_display=self.line_slice_window,
            )
            return
        self._on_plane_profile_line_changed(item_id)

    def _on_display_line_finished(self, item_id: str) -> None:
        item_key = str(item_id)
        if item_id == self.active_window_id:
            self.statusBar().showMessage("Line ROI ready.")
            pending = self._pending_profile_after_draw.pop(item_key, None)
            if pending == "line":
                self.plot_line_profile(show_errors=False)
            elif pending == "plane":
                self.plot_line_slice(show_errors=False)
            elif pending == "xps":
                self.plot_xps_profile(show_errors=False)
            else:
                self._on_display_line_changed(item_id)
        pending = self._pending_background_removal
        if pending is None or pending.get("item_id") != item_id:
            return
        self._pending_background_removal = None
        item, display = self._target_for_id(item_id)
        if item is None or display is None or item.kind == "backup":
            return
        self._apply_background_removal(
            item,
            display,
            method="drawn_profile",
            order=int(pending["order"]),
            apply_all=bool(pending["apply_all"]),
            fit_roi_physical=pending.get("fit_roi_physical"),
            fit_roi_pixel=pending.get("fit_roi_pixel"),
        )

    def _manual_drift_state(self, item_id: str) -> dict:
        return self._manual_drift_states.setdefault(
            str(item_id),
            {
                "enabled": False,
                "anchor_physical": None,
                "anchor_layer": None,
                "click_mode": False,
                "linear_start": None,
            },
        )

    def _stop_manual_drift_session(self) -> None:
        """End manual correction and remove its temporary image overlays."""
        self._manual_drift_states.clear()
        self._global_reference_visible = False
        for _item_id, display in self._all_stack_display_entries():
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
            display.viewer.set_global_reference_marker(None)
        self.processing.set_manual_drift_state(
            enabled=False,
            anchor_set=False,
            linear_pending=False,
            click_mode=False,
            global_reference_set=self._global_drift_reference is not None,
            global_reference_visible=False,
        )

    def _sync_manual_drift_controls(
        self,
        item: ExperimentItem | None,
        display: StackDisplayWindow | None,
    ) -> None:
        if item is None or display is None or item.kind == "backup":
            self.processing.set_manual_drift_state(
                enabled=False,
                anchor_set=False,
                linear_pending=False,
                click_mode=False,
                global_reference_set=(
                    self._global_drift_reference is not None
                ),
                global_reference_visible=False,
            )
            return
        state = self._manual_drift_state(item.item_id)
        enabled = bool(state["enabled"])
        anchor = state["anchor_physical"]
        linear_start = state["linear_start"]
        display.viewer.show_crosshair(
            enabled,
            reset_position=False,
        )
        display.viewer.set_anchor_marker(
            anchor if enabled else None
        )
        display.viewer.set_linear_reference(
            (
                linear_start["point_physical"]
                if enabled and linear_start is not None
                else None
            )
        )
        global_point = (
            self._visible_global_reference_point(item)
            if enabled
            else None
        )
        for _item_id, window in self._all_stack_display_entries():
            if window is not display:
                window.viewer.set_global_reference_marker(None)
        display.viewer.set_global_reference_marker(global_point)
        self.processing.set_manual_drift_state(
            enabled=enabled,
            anchor_set=anchor is not None,
            linear_pending=linear_start is not None,
            click_mode=bool(state["click_mode"]),
            global_reference_set=(
                self._global_drift_reference is not None
            ),
            global_reference_visible=(
                global_point is not None
                and self._global_reference_visible
            ),
        )

    def set_manual_drift_enabled(self, enabled: bool) -> None:
        context = self._active_context(show_message=enabled)
        if context is None:
            self.processing.set_manual_drift_state(
                enabled=False,
                anchor_set=False,
                linear_pending=False,
                click_mode=False,
                global_reference_set=(
                    self._global_drift_reference is not None
                ),
                global_reference_visible=False,
            )
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        state["enabled"] = bool(enabled)
        if enabled:
            display.viewer.show_crosshair(True, reset_position=True)
        else:
            state["click_mode"] = False
            state["linear_start"] = None
            self._global_reference_visible = False
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
            display.viewer.set_global_reference_marker(None)
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            (
                "Manual drift correction enabled."
                if enabled
                else "Manual drift correction disabled."
            )
        )

    def set_manual_drift_anchor(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = display.viewer.get_crosshair_position()
        state["anchor_physical"] = point
        state["anchor_layer"] = int(display.current_index)
        display.viewer.set_anchor_marker(point)
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            f"Manual drift anchor set on layer {display.current_index}."
        )

    def save_global_drift_reference(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = tuple(
            float(value)
            for value in display.viewer.get_crosshair_position()
        )
        self._global_drift_reference = {
            "point_physical": point,
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
            "source_layer": int(display.current_index),
        }
        self.experiment.metadata[
            GLOBAL_DRIFT_REFERENCE_METADATA_KEY
        ] = dict(self._global_drift_reference)
        self._global_reference_visible = True
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            f"Global drift reference saved from {item.name}, "
            f"layer {display.current_index}."
        )

    def show_global_drift_reference(self, visible: bool) -> None:
        context = self._active_context(show_message=visible)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        self._global_reference_visible = bool(
            visible
            and state["enabled"]
            and self._global_drift_reference is not None
        )
        self._sync_manual_drift_controls(item, display)

    def drift_wrt_global_reference(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        reference = self._global_drift_reference
        if not state["enabled"] or reference is None:
            QMessageBox.information(
                self,
                "Global reference required",
                "Enable manual drift correction and save a global "
                "reference first.",
            )
            return
        error = self._global_reference_compatibility_error(item)
        if error is not None:
            QMessageBox.warning(
                self,
                "Incompatible global reference",
                error,
            )
            return
        target = tuple(reference["point_physical"])
        current = display.viewer.get_crosshair_position()
        target_pixel = self._physical_point_to_pixel(item.stack, target)
        current_pixel = self._physical_point_to_pixel(item.stack, current)
        shift_yx = self._manual_shift_yx(
            reference_pixel=target_pixel,
            selected_pixel=current_pixel,
        )
        if self.processing.global_drift_scope() == "image":
            layers = [int(display.current_index)]
            scope = "current image"
        else:
            layers = list(range(item.stack.n_images))
            scope = "whole stack"
        corrected = self._apply_manual_drift_shifts(
            item,
            display,
            {layer: shift_yx for layer in layers},
            operation="global_reference_drift",
            details={
                "global_reference": dict(reference),
                "selected_point": {
                    "physical": tuple(float(value) for value in current),
                    "pixel": current_pixel,
                    "layer": int(display.current_index),
                },
                "scope": scope,
            },
            crosshair_target=target,
        )
        if corrected:
            self._global_reference_visible = True
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage(
                f"Drifted {scope} relative to the global reference."
            )

    def _visible_global_reference_point(
        self,
        item: ExperimentItem,
    ) -> tuple[float, float] | None:
        if not self._global_reference_visible:
            return None
        if self._global_reference_compatibility_error(item) is not None:
            return None
        assert self._global_drift_reference is not None
        return tuple(self._global_drift_reference["point_physical"])

    def _global_reference_compatibility_error(
        self,
        item: ExperimentItem,
    ) -> str | None:
        reference = self._global_drift_reference
        if reference is None:
            return "No global drift reference has been saved."
        expected_units = reference["axis_units"]
        actual_units = {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        }
        if actual_units != expected_units:
            return (
                "The target axes use different units from the saved "
                f"reference ({actual_units!r} instead of "
                f"{expected_units!r})."
            )
        point = tuple(reference["point_physical"])
        if not self._point_inside_stack(item.stack, point):
            return (
                "The saved global reference lies outside the target "
                "image coordinates."
            )
        return None

    def set_click_to_drift(self, enabled: bool) -> None:
        context = self._active_context(show_message=enabled)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        state["click_mode"] = bool(
            enabled
            and state["enabled"]
            and state["anchor_physical"] is not None
        )
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            (
                "Click-to-drift enabled: click the feature in each layer."
                if state["click_mode"]
                else "Click-to-drift disabled."
            )
        )

    def drift_current_image_manually(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        self._manual_drift_from_crosshair(
            item,
            display,
            layers=[int(display.current_index)],
            operation="manual_drift_image",
        )

    def cascade_manual_drift(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        first = int(display.current_index)
        self._manual_drift_from_crosshair(
            item,
            display,
            layers=list(range(first, item.stack.n_images)),
            operation="manual_cascade_drift",
        )

    def _manual_drift_from_crosshair(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        *,
        layers: list[int],
        operation: str,
    ) -> bool:
        state = self._manual_drift_state(item.item_id)
        anchor = state["anchor_physical"]
        if not state["enabled"] or anchor is None:
            QMessageBox.information(
                self,
                "Manual drift anchor required",
                "Enable manual drift correction and set an anchor first.",
            )
            return False
        current = display.viewer.get_crosshair_position()
        anchor_pixel = self._physical_point_to_pixel(item.stack, anchor)
        current_pixel = self._physical_point_to_pixel(item.stack, current)
        shift_yx = self._manual_shift_yx(
            reference_pixel=anchor_pixel,
            selected_pixel=current_pixel,
        )
        shifts = {int(layer): shift_yx for layer in layers}
        return self._apply_manual_drift_shifts(
            item,
            display,
            shifts,
            operation=operation,
            details={
                "anchor": {
                    "physical": tuple(float(value) for value in anchor),
                    "pixel": anchor_pixel,
                    "layer": int(state["anchor_layer"]),
                },
                "selected_point": {
                    "physical": tuple(float(value) for value in current),
                    "pixel": current_pixel,
                    "layer": int(display.current_index),
                },
            },
            crosshair_target=anchor,
        )

    def _on_display_left_clicked(
        self,
        item_id: str,
        x: float,
        y: float,
    ) -> None:
        if item_id != self.active_window_id:
            return
        item = self.experiment.get(item_id)
        display = self.stack_display_windows.get(item_id)
        if item is None or display is None:
            return
        state = self._manual_drift_state(item_id)
        if not (
            state["enabled"]
            and state["click_mode"]
            and state["anchor_physical"] is not None
        ):
            return
        if not self._point_inside_stack(item.stack, (x, y)):
            return
        display.viewer.set_crosshair_position(x, y)
        corrected = self._manual_drift_from_crosshair(
            item,
            display,
            layers=[int(display.current_index)],
            operation="manual_click_drift",
        )
        if corrected and display.current_index < item.stack.n_images - 1:
            display.set_frame(display.current_index + 1)

    def linear_manual_drift(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = display.viewer.get_crosshair_position()
        layer = int(display.current_index)
        start = state["linear_start"]
        if start is None:
            state["linear_start"] = {
                "point_physical": point,
                "layer": layer,
            }
            display.viewer.set_linear_reference(point)
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage(
                "Linear drift start set. Select the final layer and position."
            )
            return
        if layer == int(start["layer"]):
            QMessageBox.information(
                self,
                "Final layer required",
                "Select a different final layer for linear drift correction.",
            )
            return

        start_point = tuple(start["point_physical"])
        start_layer = int(start["layer"])
        start_pixel = self._physical_point_to_pixel(
            item.stack,
            start_point,
        )
        final_pixel = self._physical_point_to_pixel(item.stack, point)
        first = min(start_layer, layer)
        last = max(start_layer, layer)
        denominator = float(layer - start_layer)
        shifts = {}
        for index in range(first, last + 1):
            fraction = (index - start_layer) / denominator
            expected_x = start_pixel[0] + fraction * (
                final_pixel[0] - start_pixel[0]
            )
            expected_y = start_pixel[1] + fraction * (
                final_pixel[1] - start_pixel[1]
            )
            shifts[index] = self._manual_shift_yx(
                reference_pixel=start_pixel,
                selected_pixel=(expected_x, expected_y),
            )
        corrected = self._apply_manual_drift_shifts(
            item,
            display,
            shifts,
            operation="linear_drift_correction",
            details={
                "start": {
                    "physical": start_point,
                    "pixel": start_pixel,
                    "layer": start_layer,
                },
                "final": {
                    "physical": tuple(float(value) for value in point),
                    "pixel": final_pixel,
                    "layer": layer,
                },
                "interpolation": "linear by layer index",
            },
            crosshair_target=start_point,
        )
        if corrected:
            state["linear_start"] = None
            display.viewer.set_linear_reference(None)
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage("Linear drift correction applied.")

    def _apply_manual_drift_shifts(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        shifts: dict[int, tuple[float, float]],
        *,
        operation: str,
        details: dict,
        crosshair_target: tuple[float, float],
    ) -> bool:
        assert item.stack is not None
        result = item.stack.copy(deep=True)
        for layer, shift_yx in shifts.items():
            if layer < 0 or layer >= result.n_images:
                raise ValueError("Manual drift layer is outside the stack.")
            result.data[layer] = apply_shift(
                result.data[layer],
                shift_yx,
                order=1,
                mode="nearest",
            )
        if not self._ensure_processing_backup(item, display):
            return False
        serialized_shifts = [
            {
                "layer": int(layer),
                "shift_yx": tuple(float(value) for value in shift_yx),
            }
            for layer, shift_yx in sorted(shifts.items())
        ]
        details = dict(details)
        details["subpixel_correction"] = (
            self.processing.manual_subpixel_enabled()
        )
        self._record_image_operation(
            result,
            item,
            operation,
            function_name=operation,
            shifts=serialized_shifts,
            interpolation_order=1,
            boundary_mode="nearest",
            **details,
        )
        self._replace_active_processed_stack(item, display, result)
        display.viewer.set_crosshair_position(*crosshair_target)
        return True

    @staticmethod
    def _physical_point_to_pixel(
        stack: ImageStack,
        point: tuple[float, float],
    ) -> tuple[float, float]:
        start, _ = stack.physical_line_to_pixel(point, point)
        return tuple(float(value) for value in start)

    def _manual_shift_yx(
        self,
        *,
        reference_pixel: tuple[float, float],
        selected_pixel: tuple[float, float],
    ) -> tuple[float, float]:
        """Translate the selected image point exactly onto the reference."""
        shift = (
            float(reference_pixel[1] - selected_pixel[1]),
            float(reference_pixel[0] - selected_pixel[0]),
        )
        if self.processing.manual_subpixel_enabled():
            return shift

        def nearest_pixel(value: float) -> float:
            return float(
                np.copysign(np.floor(abs(value) + 0.5), value)
            )

        return tuple(nearest_pixel(value) for value in shift)

    @staticmethod
    def _point_inside_stack(
        stack: ImageStack,
        point: tuple[float, float],
    ) -> bool:
        x, y = (float(value) for value in point)
        return (
            float(np.min(stack.x_coords))
            <= x
            <= float(np.max(stack.x_coords))
            and float(np.min(stack.y_coords))
            <= y
            <= float(np.max(stack.y_coords))
        )

    def _current_alignment_method(self) -> str:
        if self.processing.radio_registration.isChecked():
            return ALIGNMENT_METHOD_ECC
        if self.processing.radio_feature_registration.isChecked():
            return ALIGNMENT_METHOD_FEATURE
        if self.processing.radio_correlation.isChecked():
            return ALIGNMENT_METHOD_CORRELATION
        return ALIGNMENT_METHOD_PHASE

    def _current_alignment_reference_mode(self) -> str:
        if self.processing.chk_cumulative_alignment.isChecked():
            return ALIGNMENT_REFERENCE_CUMULATIVE
        return ALIGNMENT_REFERENCE_GLOBAL

    @staticmethod
    def _saved_drift_metadata(
        item: ExperimentItem | None,
    ) -> dict | None:
        if item is None or item.stack is None:
            return None
        attrs = item.stack.data_array.attrs
        saved = attrs.get(SAVED_DRIFT_CORRECTIONS_METADATA_KEY)
        if isinstance(saved, dict):
            return dict(saved)
        transforms = attrs.get("alignment_transforms")
        shifts = attrs.get("alignment_shifts")
        models = attrs.get("alignment_models")
        if transforms is None or shifts is None or models is None:
            return None
        return {
            "version": 0,
            "transforms": np.asarray(transforms).tolist(),
            "shifts_yx": np.asarray(shifts).tolist(),
            "models": list(models),
            "source_shape": list(item.stack.data.shape),
            "method": "legacy_alignment_metadata",
        }

    def _selected_saved_drift_source(self) -> ExperimentItem | None:
        current = self.experiment.get(
            self.workspace.selected_item_id() or ""
        )
        if self._saved_drift_metadata(current) is not None:
            return current
        selected_ids = self.workspace.selected_item_ids()
        candidates = [
            item
            for item_id in selected_ids
            if (item := self.experiment.get(item_id)) is not None
            and self._saved_drift_metadata(item) is not None
        ]
        return candidates[0] if len(candidates) == 1 else None

    def _update_saved_drift_selection(self, *_args) -> None:
        self.processing.set_saved_drift_available(
            self._selected_saved_drift_source() is not None
        )

    def apply_selected_saved_drift(self) -> None:
        source = self._selected_saved_drift_source()
        if source is None:
            QMessageBox.information(
                self,
                "Saved drift corrections required",
                "Select exactly one dataset containing saved drift "
                "corrections in the Data Browser.",
            )
            self._update_saved_drift_selection()
            return
        context = self._active_context()
        if context is None:
            return
        target, display = context
        assert target.stack is not None
        metadata = self._saved_drift_metadata(source)
        assert metadata is not None
        try:
            transforms = np.asarray(
                metadata["transforms"],
                dtype=np.float32,
            )
            shifts = np.asarray(
                metadata.get("shifts_yx", []),
                dtype=np.float64,
            )
            models = list(metadata.get("models", []))
        except (KeyError, TypeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Invalid saved drift corrections",
                str(exc),
            )
            return
        expected_shape = tuple(metadata.get("source_shape", ()))
        actual_shape = tuple(int(value) for value in target.stack.data.shape)
        if (
            transforms.shape != (target.stack.n_images, 3, 3)
            or (
                expected_shape
                and (
                    len(expected_shape) != 3
                    or tuple(expected_shape) != actual_shape
                )
            )
        ):
            QMessageBox.warning(
                self,
                "Incompatible saved drift corrections",
                "The selected corrections require the same number of layers "
                "and image dimensions as the active target.",
            )
            return
        if not self._ensure_processing_backup(target, display):
            return
        result = target.stack.copy(deep=True)
        for layer, transform in enumerate(transforms):
            result.data[layer] = apply_warp(
                target.stack.data[layer],
                transform,
            )
        self._record_image_operation(
            result,
            target,
            "apply_saved_drift_corrections",
            function_name="apply_warp",
            correction_source=source_metadata(
                source,
                data_browser_path=self.experiment.item_path(
                    source.item_id
                ),
            ),
            saved_method=str(metadata.get("method", "")),
            shifts_yx=shifts.tolist(),
            transforms=transforms.tolist(),
            transform_models=models,
        )
        self._replace_active_processed_stack(target, display, result)
        self.notify(
            f"Applied saved drift corrections from {source.name} "
            f"to {target.name}."
        )

    def run_alignment(self, auto_roi: bool = False) -> None:
        context = self._active_context()
        if context is None:
            return
        self._save_alignment_settings()
        if self._alignment_running:
            QMessageBox.information(
                self,
                "Alignment running",
                "An alignment job is already running.",
            )
            return
        item, display = context
        manual_state = self._manual_drift_state(item.item_id)
        if manual_state["enabled"]:
            self.set_manual_drift_enabled(False)
        requested_workers = int(self.processing.spin_workers.value())
        try:
            num_workers = self._bounded_alignment_workers(
                item,
                requested_workers,
            )
        except MemoryError as exc:
            QMessageBox.critical(
                self,
                "Not enough memory for drift correction",
                str(exc),
            )
            return
        reference_index = max(
            0,
            min(
                int(self.processing.spin_reference.value()),
                item.stack.n_images - 1,
            ),
        )
        roi = None
        auto_rois = None
        auto_roi_details = None
        alignment_method = self._current_alignment_method()
        if auto_roi:
            auto_roi_count = int(self.processing.spin_auto_roi_count.value())
            self.statusBar().showMessage(
                f"Searching automatic drift ROIs for {item.name}..."
            )
            QApplication.processEvents()
            try:
                auto_rois, auto_roi_details = suggest_alignment_rois(
                    item.stack.data,
                    reference_index=reference_index,
                    roi_count=auto_roi_count,
                )
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Automatic drift ROIs not found",
                    str(exc),
                )
                return
            roi = auto_rois[0]
            physical_roi = item.stack.pixel_roi_to_physical(roi)
            display.viewer.set_roi(*physical_roi)
            display.viewer.show_roi(True)
            if alignment_method not in (
                ALIGNMENT_METHOD_CORRELATION,
                ALIGNMENT_METHOD_PHASE,
            ):
                alignment_method = ALIGNMENT_METHOD_CORRELATION
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            try:
                backup = self.experiment.create_backup(item.item_id)
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Cannot create drift backup",
                    str(exc),
                )
                return
            self._refresh_browser(select_id=item.item_id)
        self.processing.set_active_target(
            item,
            display.current_index,
            backup_available=True,
            roi_available=display.viewer.has_roi(),
        )
        self.processing.spin_reference.setValue(reference_index)
        if auto_roi:
            self.processing.chk_alignment_roi.blockSignals(True)
            self.processing.chk_alignment_roi.setChecked(True)
            self.processing.chk_alignment_roi.blockSignals(False)
            self.processing.chk_profile_roi.blockSignals(True)
            self.processing.chk_profile_roi.setChecked(True)
            self.processing.chk_profile_roi.blockSignals(False)
            self.processing.chk_operations_roi.blockSignals(True)
            self.processing.chk_operations_roi.setChecked(True)
            self.processing.chk_operations_roi.blockSignals(False)
        elif self.processing.chk_alignment_roi.isChecked():
            display.show_roi(True)
            self.processing.chk_profile_roi.blockSignals(True)
            self.processing.chk_profile_roi.setChecked(True)
            self.processing.chk_profile_roi.blockSignals(False)
            self.processing.chk_operations_roi.blockSignals(True)
            self.processing.chk_operations_roi.setChecked(True)
            self.processing.chk_operations_roi.blockSignals(False)
            roi = item.stack.physical_roi_to_pixel(
                display.viewer.get_roi_bounds()
            )
        roi = normalize_alignment_roi(roi, item.stack.data.shape[1:])

        self._alignment_running = True
        self._alignment_target_id = item.item_id
        self._alignment_operation_details = {
            "method": alignment_method,
            "reference_mode": self._current_alignment_reference_mode(),
            "reference_index": reference_index,
            "roi_pixel": roi,
            "rois_pixel": (
                None
                if auto_rois is None
                else [[int(value) for value in roi_i] for roi_i in auto_rois]
            ),
            "auto_roi": bool(auto_roi),
            "auto_roi_count": int(
                self.processing.spin_auto_roi_count.value()
            ),
            "auto_roi_details": auto_roi_details,
            "upsample_factor": int(self.processing.spin_upsample.value()),
            "allow_rotation": self.processing.chk_allow_rotation.isChecked(),
            "allow_scale": self.processing.chk_allow_scale.isChecked(),
            "allow_skew": self.processing.chk_allow_skew.isChecked(),
            "num_workers": num_workers,
            "requested_workers": requested_workers,
            "interpolation_order": Preferences.load(self.settings).interpolation_order,
        }
        self.processing.set_alignment_running(True)
        # The result is only applied if the dataset is still this exact stack.
        self._alignment_source_stack = item.stack
        # 4D data: the chunk being corrected, or (All chunks) every chunk in
        # turn, the shown one first.
        self._alignment_source_full = item.full_stack if item.is_4d else None
        self._alignment_source_chunk = item.current_chunk
        worker_options = dict(
            reference_index=reference_index,
            roi=roi,
            method=alignment_method,
            upsample_factor=int(self.processing.spin_upsample.value()),
            rois=auto_rois,
            allow_rotation=self.processing.chk_allow_rotation.isChecked(),
            allow_scale=self.processing.chk_allow_scale.isChecked(),
            allow_skew=self.processing.chk_allow_skew.isChecked(),
            num_workers=num_workers,
            interpolation_order=Preferences.load(self.settings).interpolation_order,
            reference_mode=self._current_alignment_reference_mode(),
        )
        if item.is_4d and item.all_chunks:
            current = item.current_chunk
            self._alignment_chunk_run = {
                "order": [current] + [
                    index
                    for index in range(item.full_stack.n_chunks)
                    if index != current
                ],
                "results": {},
                "options": worker_options,
            }
            self._alignment_operation_details["chunks"] = "all"
        else:
            self._alignment_chunk_run = None
            if item.is_4d:
                self._alignment_operation_details["chunks"] = [item.current_chunk]
        self._start_alignment_worker(item.stack.data, worker_options)
        self.task_center.update_task(
            "alignment",
            f"Drift correction: {item.name}",
            0,
            max(1, item.stack.n_images - 1),
        )
        worker_note = (
            f" using {num_workers} workers"
            if num_workers != requested_workers
            else ""
        )
        self.statusBar().showMessage(
            f"Drift correction started for {item.name}{worker_note}."
        )

    def _start_alignment_worker(self, data, options: dict) -> None:
        self._alignment_worker = AlignmentWorker(stack=data, **options)
        self._alignment_thread = create_alignment_thread(
            self._alignment_worker
        )
        self._alignment_worker.progress.connect(self._on_alignment_progress)
        self._alignment_worker.finished.connect(self._on_alignment_finished)
        self._alignment_worker.failed.connect(self._on_alignment_failed)
        self._alignment_worker.finished.connect(self._cleanup_alignment_thread)
        self._alignment_worker.failed.connect(self._cleanup_alignment_thread)
        self._alignment_thread.finished.connect(
            self._alignment_thread.deleteLater
        )
        self._alignment_thread.start()

    def _start_next_alignment_chunk(self) -> None:
        """All chunks: correct the next chunk, unless the data changed."""
        run = self._alignment_chunk_run
        source_full = self._alignment_source_full
        item = self.experiment.get(self._alignment_chunk_item_id or "")
        if run is None or source_full is None:
            return
        if item is None or item.full_stack is not source_full:
            self._alignment_chunk_run = None
            self._on_alignment_failed(
                "The dataset was changed or removed while its chunks were "
                "being drift corrected; it was left as it is."
            )
            return
        index = run["order"][len(run["results"])]
        self._alignment_target_id = item.item_id
        self._start_alignment_worker(
            source_full.chunk(index).data, run["options"]
        )

    def _bounded_alignment_workers(
        self,
        item: ExperimentItem,
        requested_workers: int,
    ) -> int:
        assert item.stack is not None
        requested = max(1, int(requested_workers))
        total_memory = self._total_physical_memory_bytes()
        if total_memory is None:
            return min(requested, item.stack.n_images)

        current_bytes = self._experiment_image_storage_bytes()
        output_bytes = int(item.stack.data.nbytes)
        if item.is_4d:
            # The corrected chunk goes back into the whole dataset, which is
            # then held in memory: every corrected chunk (All chunks), or the
            # copy of all chunks that replacing one chunk makes. Data read on
            # demand are not in current_bytes, so this is the real cost.
            output_bytes += int(np.asarray(item.full_stack.data).nbytes)
        frame_bytes = int(item.stack.data[0].nbytes)
        memory_budget = int(total_memory * Preferences.load(self.settings).memory_percent / 100)
        base_peak = current_bytes + output_bytes
        per_worker = max(1, 3 * frame_bytes)
        available_for_workers = memory_budget - base_peak
        if available_for_workers < per_worker:
            raise MemoryError(
                "The selected stack is too large for an in-memory correction "
                "with the current experiment contents.\n\n"
                f"Experiment image buffers: "
                f"{self._format_memory_size(current_bytes)}\n"
                f"Required alignment output: "
                f"{self._format_memory_size(output_bytes)}\n"
                f"Conservative RAM budget: "
                f"{self._format_memory_size(memory_budget)}\n\n"
                "The ROI reduces registration work, but the corrected result "
                "still contains every full-size image. Close other datasets, "
                "save and reopen a smaller experiment, or bin/crop the stack."
            )
        memory_workers = max(1, available_for_workers // per_worker)
        return min(
            requested,
            int(memory_workers),
            max(1, item.stack.n_images - 1),
        )

    def _experiment_image_storage_bytes(self) -> int:
        seen: set[tuple[int, int]] = set()
        total = 0
        for item in self.experiment.items():
            for stack in (item.full_stack, item.original_stack):
                if stack is None:
                    continue
                array = np.asarray(stack.data)
                if ondemand.is_on_demand(stack.data):
                    continue  # in a file, read on demand: not in memory
                root = array
                while isinstance(root.base, np.ndarray):
                    root = root.base
                key = (
                    int(root.__array_interface__["data"][0]),
                    int(root.nbytes),
                )
                if key in seen:
                    continue
                seen.add(key)
                total += int(root.nbytes)
        return total

    @staticmethod
    def _total_physical_memory_bytes() -> int | None:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            page_count = int(os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, TypeError, ValueError):
            return None
        total = page_size * page_count
        return total if total > 0 else None

    @staticmethod
    def _format_memory_size(size: int) -> str:
        return f"{int(size) / (1024 ** 3):.2f} GiB"

    def _on_alignment_progress(self, done: int, total: int) -> None:
        percent = int(round(100 * done / total)) if total else 0
        self.processing.progress_align.setValue(percent)
        item = self.experiment.get(self._alignment_target_id or "")
        run = self._alignment_chunk_run
        chunk_text = (
            f" (chunk {len(run['results']) + 1} of {len(run['order'])})"
            if run is not None
            else ""
        )
        self.task_center.update_task(
            "alignment",
            (
                f"Drift correction: {item.name}{chunk_text}"
                if item is not None
                else f"Drift correction{chunk_text}"
            ),
            done,
            total,
        )
        self.statusBar().showMessage(f"Drift correction{chunk_text}: {done}/{total}")

    def _on_alignment_finished(
        self,
        aligned_data,
        shifts,
        transforms,
        transform_models,
    ) -> None:
        run = getattr(self, "_alignment_chunk_run", None)
        if run is not None:
            index = run["order"][len(run["results"])]
            values = np.asarray(aligned_data)
            if "aligned" not in run:
                # One 4D result, filled chunk by chunk (no second copy).
                run["aligned"] = np.empty(
                    (len(run["order"]), *values.shape), dtype=values.dtype
                )
            run["aligned"][index] = values
            del values, aligned_data
            run["results"][index] = (
                np.asarray(shifts),
                np.asarray(transforms),
                list(transform_models),
            )
            if len(run["results"]) < len(run["order"]):
                # After this worker's thread is cleaned up.
                self._alignment_chunk_item_id = self._alignment_target_id
                done = len(run["results"])
                self.statusBar().showMessage(
                    f"Drift correction: chunk {done + 1} of {len(run['order'])}"
                )
                QTimer.singleShot(0, self._start_next_alignment_chunk)
                return
            self._alignment_chunk_run = None
            order = sorted(run["results"])
            aligned_data = run["aligned"]
            self._alignment_operation_details["chunk_shifts_yx"] = [
                run["results"][i][0].tolist() for i in order
            ]
            shifts = np.stack([run["results"][i][0] for i in order])
            transforms = np.stack([run["results"][i][1] for i in order])
            transform_models = [run["results"][i][2] for i in order]
        try:
            self._apply_alignment_result(
                aligned_data,
                shifts,
                transforms,
                transform_models,
            )
        except Exception:
            logger.exception("Applying the drift correction result failed")
            QMessageBox.critical(
                self,
                "Drift correction",
                "The drift correction result could not be applied. "
                "The dataset was left unchanged.",
            )
        finally:
            self._alignment_source_stack = None
            self._alignment_source_full = None
            self._alignment_running = False
            self._sync_processing_target()
            self.processing.set_alignment_running(False)

    def _apply_alignment_result(
        self,
        aligned_data,
        shifts,
        transforms,
        transform_models,
    ) -> None:
        item_id = self._alignment_target_id
        item = self.experiment.get(item_id or "")
        source = getattr(self, "_alignment_source_stack", None)
        source_full = getattr(self, "_alignment_source_full", None)
        all_chunks = np.ndim(aligned_data) == 4
        if item is not None and source_full is not None:
            # 4D data: moving to another chunk meanwhile is no change.
            changed_meanwhile = item.full_stack is not source_full
            if all_chunks:
                source = source_full
        else:
            changed_meanwhile = (
                item is not None
                and source is not None
                and item.stack is not source
            )
        if changed_meanwhile or all_chunks:
            # The dataset was edited while drift ran: keep the edit and
            # store the drift result separately instead of overwriting it.
            # (Every chunk corrected: the 4D data it came from.)
            base_stack = source
        else:
            base_stack = item.stack if item is not None else None
        if item is not None and base_stack is not None:
            attrs = dict(base_stack.data_array.attrs)
            if all_chunks:
                # One correction per chunk: kept per chunk, not as a saved
                # drift that could be applied to another 3D stack.
                for key in (
                    "alignment_shifts",
                    "alignment_transforms",
                    "alignment_models",
                    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
                ):
                    attrs.pop(key, None)
                if self.processing.chk_save_drift_metadata.isChecked():
                    attrs["alignment_shifts"] = np.asarray(shifts)
                    attrs["alignment_models"] = [list(models) for models in transform_models]
            elif self.processing.chk_save_drift_metadata.isChecked():
                attrs["alignment_shifts"] = np.asarray(shifts)
                attrs["alignment_transforms"] = np.asarray(transforms)
                attrs["alignment_models"] = list(transform_models)
                attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
                    "version": 1,
                    "method": str(
                        self._alignment_operation_details.get("method", "")
                    ),
                    "reference_mode": str(
                        self._alignment_operation_details.get(
                            "reference_mode",
                            "",
                        )
                    ),
                    "reference_index": int(
                        self._alignment_operation_details.get(
                            "reference_index",
                            0,
                        )
                    ),
                    "source_shape": [
                        int(value) for value in item.stack.data.shape
                    ],
                    "shifts_yx": np.asarray(shifts).tolist(),
                    "transforms": np.asarray(transforms).tolist(),
                    "models": list(transform_models),
                }
                auto_roi_details = self._alignment_operation_details.get(
                    "auto_roi_details"
                )
                if auto_roi_details is not None:
                    attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY][
                        "auto_roi"
                    ] = dict(auto_roi_details)
            else:
                for key in (
                    "alignment_shifts",
                    "alignment_transforms",
                    "alignment_models",
                    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
                ):
                    attrs.pop(key, None)
            aligned_da = xr.DataArray(
                np.asarray(aligned_data),
                dims=base_stack.data_array.dims,
                coords=base_stack.data_array.coords,
                attrs=attrs,
                name=base_stack.data_array.name,
            )
            aligned_stack = ImageStack.from_xarray(
                aligned_da,
                name=item.name,
                source_path=base_stack.source_path,
            )
            fallback_layers = [
                index
                for index, model in enumerate(transform_models)
                if "fallback" in str(model)
            ]
            self._record_image_operation(
                aligned_stack,
                item,
                "drift_correction",
                function_name="align_stack_to_reference",
                unaligned_layers=fallback_layers,
                **self._alignment_operation_details,
            )
            if changed_meanwhile:
                saved = self._save_derived_image(
                    aligned_stack,
                    name=f"{item.name}_drift",
                    kind="processed",
                )
                QMessageBox.information(
                    self,
                    "Drift correction",
                    f"{item.name} was changed while drift correction was "
                    f"running, so it was left as it is. The drift-corrected "
                    f"result was saved as {saved.name}.",
                )
                self._finish_alignment_feedback(fallback_layers)
                return
            if source_full is not None and not aligned_stack.is_4d:
                # Back into the chunk it came from, whichever is shown now.
                item = self.experiment.update_stack(
                    item.item_id,
                    source_full.with_chunk(
                        self._alignment_source_chunk, aligned_stack
                    ),
                    update_name=False,
                    whole=True,
                )
            else:
                item = self.experiment.update_stack(
                    item.item_id,
                    aligned_stack,
                    update_name=False,
                    whole=aligned_stack.is_4d,
                )
            item.kind = "processed"
            for display in self._stack_displays_for_item(item.item_id):
                display.set_stack(item.stack, item.name)
            display = self.stack_display_windows.get(item.item_id)
            self._refresh_browser(select_id=item.item_id)
            self._update_saved_drift_selection()
            if self.active_window_id == item.item_id and display is not None:
                self.processing.set_active_target(
                    item,
                    display.current_index,
                    backup_available=(
                        self.experiment.backup_for(item.item_id) is not None
                    ),
                )
            self._finish_alignment_feedback(fallback_layers)
            return
        self._finish_alignment_feedback([])

    def _finish_alignment_feedback(self, fallback_layers: list[int]) -> None:
        self.processing.progress_align.setValue(100)
        self.processing.progress_align.setFormat("Done")
        self.task_center.update_task(
            "alignment",
            "Drift correction",
            1,
            1,
            state="finished",
        )
        if fallback_layers:
            shown = ", ".join(str(index) for index in fallback_layers[:12])
            more = "…" if len(fallback_layers) > 12 else ""
            self.notify(
                f"Drift correction finished, but {len(fallback_layers)} "
                f"layer(s) could not be aligned and were left unshifted: "
                f"{shown}{more}.",
                timeout_ms=12000,
            )
            return
        self.notify("Drift correction finished.")

    def _on_alignment_failed(self, message: str) -> None:
        self._alignment_chunk_run = None
        self._alignment_source_full = None
        self._alignment_running = False
        self._sync_processing_target()
        self.processing.set_alignment_running(False)
        self.processing.progress_align.setValue(0)
        self.processing.progress_align.setFormat("Failed")
        self.task_center.update_task(
            "alignment",
            "Drift correction",
            0,
            1,
            state="failed",
        )
        QMessageBox.critical(self, "Alignment error", message)

    def _cleanup_alignment_thread(self, *_) -> None:
        if self._alignment_thread is not None:
            self._alignment_thread.quit()
            self._alignment_thread.wait()
            self._alignment_thread = None
        self._alignment_worker = None
        self._alignment_target_id = None
        if hasattr(self, "_pending_preference_workers"):
            workers = self._pending_preference_workers or available_worker_count()
            self.processing.spin_workers.setValue(min(workers, self.processing.spin_workers.maximum()))
            del self._pending_preference_workers

    def restore_original_stack(self) -> None:
        context = self._active_context()
        if context is None:
            return
        item, _ = context
        self.restore_experiment_backup(item.item_id)

    def _confirm_replace_experiment_with_unsaved_changes(
        self,
        action: str,
    ) -> bool:
        """Return whether the current experiment can be replaced."""
        # Unapplied Edit data changes first: applying them changes the
        # experiment that the next prompt offers to save.
        if not self._close_data_editors(ask=True):
            return False
        if not self._experiment_has_unsaved_changes():
            return True
        return self._confirm_unsaved_experiment_changes(action)

    def _confirm_unsaved_experiment_changes(self, action: str) -> bool:
        """Prompt to save dirty experiment state before a destructive action."""
        project_name = (
            self.project_path.name
            if self.project_path is not None
            else "this new experiment"
        )
        prompt = QMessageBox(self)
        prompt.setIcon(QMessageBox.Icon.Warning)
        prompt.setWindowTitle("Unsaved experiment changes")
        prompt.setText(f"Save changes to {project_name} before {action}?")
        prompt.setInformativeText(
            "Unsaved datasets, processing, metadata, notes, notebooks, "
            "and Spaces changes will be lost if you discard them."
        )
        save_button = prompt.addButton(
            "Save",
            QMessageBox.ButtonRole.AcceptRole,
        )
        discard_button = prompt.addButton(
            "Discard",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = prompt.addButton(
            "Cancel",
            QMessageBox.ButtonRole.RejectRole,
        )
        prompt.setDefaultButton(save_button)
        prompt.exec()
        clicked = prompt.clickedButton()
        if clicked is save_button:
            return self.save_experiment()
        return clicked is discard_button and clicked is not cancel_button

    def _confirm_close_with_unsaved_changes(self) -> bool:
        """Prompt to save dirty experiment state before application exit."""
        return self._confirm_unsaved_experiment_changes("closing")

    def closeEvent(self, event) -> None:
        if self._saving:
            event.ignore()
            return
        if (self._alignment_running or self._xmld_fit_thread is not None
                or any(window.is_running for window in self.spectral_pca_windows)):
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction, XMLD fitting or spectral analysis to finish before "
                "closing athina.",
            )
            event.ignore()
            return
        # Unapplied Edit data changes first (they would be lost silently:
        # the editors are destroyed with this window).
        if not self._close_data_editors(ask=not self._suppress_close_save_prompt):
            event.ignore()
            return
        if (
            not self._suppress_close_save_prompt
            and self._experiment_has_unsaved_changes()
            and not self._confirm_close_with_unsaved_changes()
        ):
            event.ignore()
            return
        self._close_data_windows()
        for window in list(self.experiment_browser_windows):
            window.close()
        self.experiment_browser_windows.clear()
        for window in self.individual_processing_windows.values():
            window.shutdown()
        self.one_d_operations_window.shutdown()
        self.four_d_processing_window.shutdown()
        self.processing_window.shutdown()
        self.jupyter_kernel.stop()
        # A clean quit: the user saved or chose to discard the changes.
        self.autosave.shutdown()
        QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)
