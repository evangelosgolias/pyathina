from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import time
import uuid
import weakref
from collections.abc import Callable

import numpy as np
import xarray as xr
from PyQt6.QtCore import (
    QByteArray,
    QEvent,
    QEventLoop,
    QRect,
    QRectF,
    QSize,
    QThread,
    QTimer,
    Qt,
)
from PyQt6 import sip
from PyQt6.QtGui import QAction, QCursor, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QVBoxLayout,
)

from pyathina import file_formats
from pyathina.app_subject_menus import SubjectMenusMixin
from pyathina.app_menu_arrangement import MenuArrangementMixin
from pyathina.app_lateral_size import LateralSizeMixin
from pyathina.app_repeat_processing import RepeatProcessingMixin
from pyathina.repeat_processing import history as operation_history
from pyathina.file_formats import SPECTRUM_FILE_SUFFIXES
from pyathina.formatting import axis_unit
from pyathina.text_spectra import TEXT_SPECTRUM_KEY, is_elmitec_dat, load_text_spectra
from pyathina.region_operations import (
    format_region_statistics,
    partition_stack,
    region_pixels,
    region_statistics,
)
from pyathina.analysis import (
    ANALYSIS_ANNOTATION_KEY,
    ANALYSIS_METADATA_KEY,
    get_analysis_metadata,
    line_roi_metadata,
    mask_pixel_bounds,
    rectangular_roi_metadata,
    source_metadata,
)
from pyathina.waves_dialogs import DIALOGS as WAVE_DIALOGS, WavesContext
from pyathina.complex_dialogs import (
    CombineComplexDialog,
    ExtractComplexDialog,
    PhaseRampDialog,
)
from pyathina.experiment import (
    BACKUP_METADATA_KEY,
    BACKUP_SUFFIX,
    arrays_in_memory,
    arrays_nbytes,
    GLOBAL_DRIFT_REFERENCE_METADATA_KEY,
    SAVED_RECT_ROI_METADATA_KEY,
    SAVED_ROI_VIEW_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    USER_NOTE_METADATA_KEY,
    Experiment,
    ExperimentItem,
    format_size,
    DRAWING_KEY_KINDS,
    keep_drawing_keys,
    operation_names,
    VALUES_ONLY_OPERATIONS,
    with_new_ids,
)
from pyathina.data_browser_menu import show_shortcut_hint
from pyathina.angle_histogram import AngleHistogramWindow, area_selection
from pyathina.stxm import (
    STXM_METADATA_KEY,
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
    AVERAGING_IMAGE_FILTERS,
    AXIS_PERMUTATIONS,
    EmptyLayers,
    IMAGE_OPERATIONS_METADATA_KEY,
    LAYER_METADATA_KEYS,
    LIST_OF_OPERATIONS_METADATA_KEY,
    PER_LAYER_METADATA_KEYS,
    LINEAR_IMAGE_FILTERS,
    apply_image_filter,
    append_operation_name,
    average_stack,
    bin_stack,
    centre_stack_histograms,
    circular_mean_record,
    detect_image_edges,
    fft_magnitude_stack,
    insert_stack_data,
    keep_every_layer_marks,
    layer_images,
    layer_labels,
    layers_known,
    loses_z_values,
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
    angle_period,
    fov_rotation_from_metadata,
    interpolation_for,
    is_angle_map,
    period_text,
    rotate_image_from_metadata,
    rotate_stack,
    rotated_shape,
    remove_stack_layers,
    select_stack_layers,
    threshold_image_stack,
)
from pyathina.image_export import export_image_item
from pyathina.image_frame import (
    NEGLIGIBLE_TURN,
    common_frame,
    frame_record,
    image_frame,
    image_frame_record,
    reversed_axes,
    settled_frame,
    turn_left,
    turn_to_lab,
)
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_rotation import ImageRotationWindow
from pyathina.pca_background import PCABackgroundWindow
from pyathina.figure_clipboard import install_figure_copy_shortcut
from pyathina.qt_exit import install_application_event_filter
from pyathina import complex_data, number_boxes, qt_gc
from pyathina.app_arrow_map import ArrowMapMixin
from pyathina.app_drawing import DrawingMixin
from pyathina.app_edit_undo import EditUndoMixin
from pyathina.app_peak_fit import PeakFitMixin
from pyathina.app_sets import SetsMixin
from pyathina.app_slice_viewer import SliceViewerMixin
from pyathina.app_stxm_fit import STXMFitMixin
from pyathina.app_sum_rules import SumRulesMixin
from pyathina.app_updates import UpdatesMixin
from pyathina.app_window_menus import WindowMenusMixin
from pyathina.app_xmld import XMLDFitMixin
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.tool_windows import (
    STAY_LISTED,
    forget_windows,
    kinds_closing_with_experiment,
    windows_of,
)
from pyathina.ui_features import add_menu_entry, defer_call
from pyathina.settings import app_settings
from pyathina.autosave import AutosaveManager, delete_recovery, find_recoverable
from pyathina.dataset_windows import stored_note
from pyathina.data_editor import DataEditorWindow
from pyathina.energy_calibration import energy_axis_kind
from pyathina.plot_defaults import set_plot_defaults
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.theme import apply_appearance
from pyathina.window_placement import (
    install_dialog_placement,
    place_beside,
    show_remembered,
)
from pyathina.shortcut_cheatsheet import ShortcutCheatsheet
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.window_titles import OwnTitle, title_state
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from pyathina.particle_analysis import (
    PARTICLE_ANALYSIS_METADATA_KEY,
    ParticleAnalysisWindow,
)
from pyathina.igor_io import (
    IGOR_WAVE_METADATA_KEY,
    load_browsable_experiment,
    load_h5xp_packed_data_experiment,
    load_pxp_experiment,
    ibw_is_profile,
    load_ibw,
    skipped_waves_summary,
)
from pyathina.io import (
    MATCHABLE_IMAGE_SUFFIXES,
    find_files_matching,
    prefer_data_files,
    list_folder_stack_files,
    HDF5_FILE_EXTENSIONS,
    load_all_stacks_from_h5,
    load_dat_folder,
    load_stack_auto,
    load_stacks_from_files,
    import_remarks,
    stack_name_from_pattern,
    with_files_read_along,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina import chunks as chunk_ops
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.chunks import ChunkRunCancelled
from pyathina.app_band_tools import BandToolsMixin
from pyathina.colormaps import gradient_colormap
from pyathina.cursors import wait_cursor
from pyathina.models import ImageStack, scanned_oppositely
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.processing import available_worker_count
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
from pyathina.scripting import PyAthinaSession, image_axes_change
from pyathina.scripting_ui import (
    JupyterKernelController,
    PythonConsoleWindow,
    SessionChangeBridge,
)
from pyathina.theme import configure_plot_theme
from pyathina.text_export import export_profile_item_txt
from pyathina.ui_features import TaskCenterWindow, ToastLabel
from pyathina.cloud_files import (
    BackgroundDownload,
    cloud_name,
    is_online_only,
    online_only_files,
    total_size,
)
from pyathina.drawing import (
    DRAWING_METADATA_KEY,
    LEGACY_COLOR_WHEEL_KEY,
    LEGACY_SCALE_BAR_KEY,
    length_decimals,
    rescaled_drawing,
    rescaled_geometry,
)
from pyathina.export_dialogs import ask_replace_file, beside_sources, may_export_to
from pyathina.info_cursor import info_cursor_for
from pyathina.source_files import is_source_file, remember_raw_files, source_data_paths
from pyathina.measurement_marks import mark_units
from pyathina.workers import BackgroundCall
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
from pyathina.xps_periodic_table import XPSPeriodicTableWindow
from pyathina.zprofile import ZProfileWindow
from pyathina.qt_signals import signals_blocked
from pyathina.app_spaces import (  # noqa: F401 (the two keys: re-exported)
    SpacesMixin,
    WORKPLACE_SPACES_METADATA_KEY,
    SPACE_UTILITY_WINDOW_KEYS,
    PINNED_SPACE_TAG,
)
from pyathina.app_alignment import (  # noqa: F401 (the two keys: re-exported)
    AlignmentMixin,
    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
    ALIGNMENT_SETTINGS_KEY,
    ALIGNMENT_EXPERIMENT_METADATA_KEY,
)
from pyathina.app_profiles import LiveProfilesMixin
from pyathina.app_saved_graphs import SavedGraphsMixin
from pyathina.app_saved_profiles import SavedProfilesMixin
from pyathina.app_commands import (  # noqa: F401 (the key: re-exported)
    CommandsMixin,
    COMMAND_SHORTCUTS_SETTINGS_KEY,
)


IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY = "display/image_window_defaults"
# What Grab default keeps for Apply settings: an image window's display
# range with its Lock tick, colormap, 1:1 and Tight. New windows do not take
# it; they open with the defaults above (the Preferences).
GRABBED_DISPLAY_SETTINGS_KEY = "display/grabbed_image_settings"
RECENT_EXPERIMENTS_SETTINGS_KEY = "experiment/recent_h5_files"
CURRENT_WORKSPACE_LAYOUT_METADATA_KEY = "pyathina_current_workspace_layout"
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




# File > Import > Import Window… (⇧⌘I): the File menu's New, Open, Save and
# Save As take the standard keys (⌘N, ⌘O, ⌘S, ⇧⌘S).
IMPORT_SHORTCUT = "Ctrl+Shift+I"



class MainWindow(
    SubjectMenusMixin,
    MenuArrangementMixin,
    LateralSizeMixin,
    RepeatProcessingMixin,
    ArrowMapMixin,
    SliceViewerMixin,
    BandToolsMixin,
    PeakFitMixin,
    STXMFitMixin,
    UpdatesMixin,
    SetsMixin,
    SumRulesMixin,
    DrawingMixin,
    WindowMenusMixin,
    EditUndoMixin,
    XMLDFitMixin,
    SpacesMixin,
    AlignmentMixin,
    LiveProfilesMixin,
    SavedProfilesMixin,
    SavedGraphsMixin,
    CommandsMixin,
    QMainWindow,
):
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
        number_boxes.install()
        self._init_experiment_state()
        self._init_scripting()
        self._init_window_registries()
        self._init_live_profiles()
        self._init_alignment()
        self._init_xmld_fit()
        self._init_arrow_map()
        self._init_slice_viewers()
        self._init_view_state()
        self._init_commands()
        self._init_tasks()
        self._create_panels()
        self._init_spaces()
        install_application_event_filter(self)
        # Garbage is collected in the GUI thread only, at safe moments.
        qt_gc.install()
        # A tool not made for complex values stops with an error instead of
        # quietly keeping only the real part.
        complex_data.install_cast_guard()
        self._connect_spaces_panel()
        self._connect_workspace()
        # Menu bar order: File, Edit, the subject menus (app_subject_menus),
        # Utilities, Window, Help. Where the menu bar is part of the window
        # (Windows, Linux) the subject menus have a row of their own below it.
        self._create_file_menu()
        self._create_edit_menu()
        # Data, Image, Drift, View, Profiles, Magnetism, STXM, Analysis.
        self._create_subject_menus()
        self._create_utilities_menu()
        self._build_command_registry()
        self._install_command_shortcuts()
        self._create_window_and_help_menus()
        for menu in self.menu_bar_menus():  # no mouse press in the Mac's own
            menu.aboutToShow.connect(number_boxes.take_typed)
        # Windows, Linux: the menus as the user arranged them.
        self._init_menu_arrangement()
        self._rebuild_command_menus()
        self._refresh_browser()
        self.statusBar().showMessage(
            "Load data, display it, then use the last image window touched."
        )
        self._mark_experiment_clean()
        self._install_autosave()
        if Preferences.load(self.settings).show_processing:
            defer_call(self, self._show_processing_window, 0)

    def _init_experiment_state(self) -> None:
        """The experiment and what follows its changes: the saved
        fingerprints, the unsaved-changes flags, the autosave generation and
        the timer of the unsaved-changes marker."""
        self.experiment = Experiment()
        self._suppress_close_save_prompt = False
        self._saved_experiment_fingerprint = ""
        self._saved_experiment_light_fingerprint = ""
        self._new_experiment_fingerprint: str | None = None
        self._experiment_dirty = False
        self._experiment_data_dirty = False
        self._experiment_layout_dirty = False
        # Bumped on every change; autosave compares it between runs.
        self._autosave_generation = 0
        self._data_editors: dict = {}
        # (front window, focus) while running a command palette command.
        self._command_context: tuple | None = None
        self._saving = False
        # Runs on every chunk of 4D data going on in a worker thread.
        self._chunk_runs = 0
        # While above 0, Data Browser refreshes wait for one at the end
        # (many datasets saved in a row: see one_browser_refresh).
        self._browser_hold = 0
        self._browser_held: list[str | None] | None = None
        # Bumped by data changes (not by moving windows).
        self._data_generation = 0
        # Updates the unsaved-changes marker shortly after changes.
        self._modified_timer = QTimer(self)
        self._modified_timer.setSingleShot(True)
        self._modified_timer.setInterval(300)
        self._modified_timer.timeout.connect(self._update_modified_marker)
        self.project_path: Path | None = None

    def _init_scripting(self) -> None:
        """The scripting session of the Python console and the Jupyter
        kernel, and the bridge that brings its changes to the GUI thread."""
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
        # Igor's ModifyImage imCmplxMode and ModifyGraph cmplxMode (the Igor
        # console runs in this thread).
        self.script_session.complex_view_requested = self._console_complex_view
        # KillWaves (or a notebook's session.remove) of the dataset being
        # drift corrected was accepted, and the result dropped.
        self.script_session.removal_refused = lambda item: (
            f"'{item.name}' is being drift corrected: wait for it to finish."
            if self._alignment_running and item.item_id == self._alignment_target_id
            else None
        )
        self.python_console_window: PythonConsoleWindow | None = None
        self.jupyter_kernel = JupyterKernelController(self.script_session)

    def _init_window_registries(self) -> None:
        """The windows athina keeps track of: image windows, saved
        profiles, tool windows, and those of the drawing tools, Peak fitting
        and the sum rules."""
        self.stack_display_windows: dict[str, StackDisplayWindow] = {}
        self.additional_stack_display_windows: dict[
            str,
            StackDisplayWindow,
        ] = {}
        self._active_stack_display_window: StackDisplayWindow | None = None
        self._init_drawing_tools()
        # One angle histogram; it follows the active window, as the
        # drawing tools do.
        self.angle_histogram_window: AngleHistogramWindow | None = None
        self.rgb_composite_window: RGBCompositeWindow | None = None
        self._init_reference_fit()
        self._init_updates()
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
        self._init_peak_fit()
        self._init_sum_rules()
        self.particle_analysis_windows: list[ParticleAnalysisWindow] = []
        self.domain_polar_windows: list[DomainPolarPlotWindow] = []
        self.notebook_windows: dict[str, NotebookWindow] = {}
        self.xps_reference_window: XPSPeriodicTableWindow | None = None
        # Made on first use (⇧⌘H).
        self.shortcut_cheatsheet: ShortcutCheatsheet | None = None
        self.saved_profile_overview_windows: dict[
            str,
            SavedProfilesOverviewWindow,
        ] = {}
        self.experiment_browser_windows: list[
            ExperimentBrowserWindow
        ] = []
        self.active_window_id: str | None = None

    def _init_view_state(self) -> None:
        """Pending work and links between windows: transient datasets
        waiting to be deleted, a background removal waiting for its line,
        the saved ROI view, Interactive XMCD, linked views, and the Data
        Browser's last move (for Undo)."""
        self._transient_auto_delete_pending: set[str] = set()
        self._pending_background_removal: dict | None = None
        self._saved_roi_view: dict | None = None
        self.interactive_xmcd_windows: list[InteractiveXMCDWindow] = []
        self._interactive_xmcd_items: dict[str, ExperimentItem] = {}
        self._interactive_xmcd_windows: dict[
            str,
            InteractiveXMCDWindow,
        ] = {}
        self._linked_views: dict[str, str] = {}
        # The image window or graph that was in front last (a weakref).
        self._last_titled_window = None
        self._syncing_linked_view = False
        self._syncing_linked_frame = False
        self._windows_get_new_stack = False
        self._combination_metadata_visible = False
        self._move_undo: dict | None = None
        # By backup id: what Restore from backup gives back that the backup's
        # data do not hold (see _create_backup).
        self._backup_window_state: dict[str, dict] = {}

    def _init_tasks(self) -> None:
        """Recent experiments, the background tasks (Task Center,
        downloads of online-only files, slow searches) and the status bar's
        toast."""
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

    def _create_panels(self) -> None:
        """The Data Browser (the central widget) and the operations
        panels: image operations, 1D and 4D data processing, and their
        windows."""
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
            bool(self._grabbed_display_settings())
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
        # Either can also be a tab of the Operations window (Preferences >
        # Workspace > Tabs in the Operations window).
        self.processing.add_panel_page(
            "one_d",
            self.one_d_operations,
            "1D data",
            "The curve of the profile window in front: operations, "
            "smoothing, baseline and background, peak fitting.",
        )
        self.processing.add_panel_page(
            "four_d", self.processing.four_d_page, "4D data"
        )
        self._apply_operations_window_panels(
            Preferences.load(self.settings).operations_window_panels
        )

    def _operations_panel_window(self, panel_id: str):
        """The window a panel of the Operations window opens in on its own
        (None for a tab not yet opened on its own)."""
        if panel_id == "one_d":
            return self.one_d_operations_window
        if panel_id == "four_d":
            return self.four_d_processing_window
        return self.individual_processing_windows.get(panel_id)

    def _apply_operations_window_panels(self, panel_ids) -> None:
        """Preferences > Workspace > Tabs in the Operations window: the
        panels chosen are its tabs (one open on its own comes back when its
        window closes); the others leave it, and open on their own from
        Window > Panels."""
        processing = self.processing
        processing.set_included_panels(panel_ids)
        for panel_id in processing.panel_order():
            page = processing.panel_page(panel_id)
            window = self._operations_panel_window(panel_id)
            in_window = window is not None and window.centralWidget() is page
            if panel_id in processing.included_panels:
                if in_window and window.isVisible():
                    continue  # back in the Operations window once closed
                if in_window:
                    window.take_panel_widget()
                processing.attach_tab(panel_id)
            elif panel_id in ("one_d", "four_d") and not in_window:
                # Out of the Operations window: in its own (hidden) window.
                window.set_panel_widget(page)

    def _panel_in_its_own_window(self, panel_id: str) -> None:
        """Window > Panels > 1D (4D) Data Processing: the panel in its own
        window, out of the Operations window if it is a tab there."""
        window = self._operations_panel_window(panel_id)
        page = self.processing.detach_tab(panel_id)
        if window is not None and page is not None:
            window.set_panel_widget(page)

    def _close_operations_panel_window(self, panel_id: str) -> None:
        """A layout restore closes a panel's own window: as when the user
        closes it, the panel goes back to the Operations window if it is
        one of its tabs (hide() alone left it in the hidden window)."""
        window = self._operations_panel_window(panel_id)
        if window is None:
            return
        window.hide()
        self._panel_back_to_operations_window(panel_id)

    def _panel_back_to_operations_window(self, panel_id: str) -> None:
        """A panel's own window was closed: back to the Operations window,
        if the panel is one of its tabs."""
        if panel_id not in self.processing.included_panels:
            return
        window = self._operations_panel_window(panel_id)
        if window is not None and window.centralWidget() is self.processing.panel_page(panel_id):
            window.take_panel_widget()
        self.processing.attach_tab(panel_id)

    def _create_file_menu(self) -> None:
        """File: new, open (athina or Igor experiments, recent), save and
        revert; Import and Export, each a menu."""
        file_menu = self.menuBar().addMenu("File")
        self.file_menu = file_menu
        new_project = file_menu.addAction("New Experiment")
        new_project.setShortcut(QKeySequence.StandardKey.New)
        open_project = file_menu.addAction("Open Experiment…")
        open_project.setShortcut(QKeySequence.StandardKey.Open)
        self.action_new_experiment = new_project
        self.action_open_experiment = open_project
        self.recent_experiments_menu = file_menu.addMenu("Open Recent")
        self.recent_experiments_menu.aboutToShow.connect(
            self._rebuild_recent_experiments_menu
        )
        file_menu.addSeparator()
        save_project = file_menu.addAction("Save Experiment")
        save_project.setShortcut(QKeySequence.StandardKey.Save)
        self.action_save_experiment = save_project
        save_project_as = file_menu.addAction("Save Experiment As…")
        save_project_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.action_save_experiment_as = save_project_as
        self.action_revert_experiment = file_menu.addAction(
            "Revert Changes…"
        )
        self.action_revert_experiment.setEnabled(False)
        self.action_cleanup_experiment = file_menu.addAction(
            "Clean Up Experiment…"
        )
        self.action_cleanup_experiment.triggered.connect(self.cleanup_experiment)
        file_menu.addSeparator()
        # Import, beside Export: every way of bringing data in, in one place
        # (pyathina.file_formats says what each kind of file gives).
        self.import_menu = file_menu.addMenu("Import")
        self.action_show_import = self.import_menu.addAction("Import Window…")
        self.action_show_import.setShortcut(QKeySequence(IMPORT_SHORTCUT))
        self.action_show_import.triggered.connect(
            self.workspace.show_import_window
        )
        self.action_browse_experiment = self.import_menu.addAction(
            "Browse Experiment…"
        )
        self.action_browse_experiment.triggered.connect(
            self.browse_experiment_dialog
        )
        self.import_menu.addSeparator()
        load_hdf5_folder = self.import_menu.addAction(
            "All Datasets of HDF5 Files…"
        )
        set_hdf_import_profile = self.import_menu.addAction(
            "HDF5 Import Profile…"
        )
        self.import_menu.addSeparator()
        self.action_supported_files = self.import_menu.addAction(
            "Supported Files…"
        )
        self.action_supported_files.triggered.connect(self.open_supported_files)
        self.export_menu = file_menu.addMenu("Export")
        self.action_export_image = self.export_menu.addAction(
            "Image/stack…"
        )
        self.action_export_image_tiff = self.action_export_image
        # Igor's File > Save Graphics: the active image window as a figure.
        self.action_export_graphics = self.export_menu.addAction("Graphics…")
        self.action_export_graphics.triggered.connect(
            lambda _checked=False: self.run_menu_command("export_graphics")
        )
        self.action_export_profile_txt = self.export_menu.addAction(
            "Profile as TXT…"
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
        set_hdf_import_profile.triggered.connect(
            self.set_hdf_import_profile_dialog
        )
        load_hdf5_folder.triggered.connect(self.load_hdf5_folder_dialog)
        save_project.triggered.connect(self.save_experiment)
        save_project_as.triggered.connect(self.save_experiment_as_dialog)
        self.action_revert_experiment.triggered.connect(
            self.revert_experiment_changes
        )

    def _create_edit_menu(self) -> None:
        """Edit: Undo and Redo of the window in front, and Preferences."""
        self.edit_menu = self.menuBar().addMenu("Edit")
        # Undo and Redo of the window in front (the Data Browser: a move).
        self._create_undo_entries()
        self.edit_menu.addSeparator()
        self.action_preferences = self.edit_menu.addAction("Preferences...")
        self.action_preferences.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.action_preferences.setShortcut(QKeySequence.StandardKey.Preferences)
        self.action_preferences.triggered.connect(self.show_preferences)

    def _create_utilities_menu(self) -> None:
        """Utilities: the Photoemission database first, then Notebooks,
        Scripting and Commands (palette, keys, Favorites, Recent)."""
        self.utilities_menu = self.menuBar().addMenu("Utilities")
        # First, on its own: the XPS reference data of the elements.
        self.action_xps_reference = self.utilities_menu.addAction(
            "Photoemission database..."
        )
        self.action_xps_reference.triggered.connect(self.show_xps_reference)
        self.notebooks_menu = self.utilities_menu.addMenu("Notebooks")
        self.action_new_notebook = self.notebooks_menu.addAction(
            "New notebook..."
        )
        self.action_new_notebook.triggered.connect(self.create_notebook)
        self.notebooks_menu.aboutToShow.connect(
            self._rebuild_notebooks_menu
        )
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
        self._commit_open_notes(ask=False)
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )

    def _long_processing_running(self) -> bool:
        return bool(
            self._saving
            or self._chunk_runs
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

    def _apply_preferences(self, preferences: Preferences) -> None:
        previous = Preferences.load(self.settings)
        preferences.save(self.settings)
        # New graphs take the plot defaults; open ones keep their own.
        set_plot_defaults(preferences)
        if preferences.operations_window_panels != previous.operations_window_panels:
            self._apply_operations_window_panels(preferences.operations_window_panels)
        if preferences.zprofile_statistic != previous.zprofile_statistic:
            self._set_zprofile_statistic(preferences.zprofile_statistic)
        if preferences.line_profile_width != previous.line_profile_width:
            self._set_new_profile_width(preferences.line_profile_width)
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
        self.notify(
            "Preferences saved. Display and plot defaults apply to new windows."
        )

    def _connect_workspace(self) -> None:
        """Connect the Data Browser and the operations panels."""
        self._connect_data_browser()
        self._connect_image_operations()
        self._connect_1d_operations()
        self._connect_image_tools()
        self._connect_analysis_tools()

    def _connect_data_browser(self) -> None:
        """The Data Browser's requests: loading and dropping files, the
        experiment tree (display, rename, move, copy, back up, remove),
        metadata, notes and data editing, new stacks, and the graphs that
        profiles can be added to."""
        self.workspace.datasets_changed.connect(self._on_datasets_changed)
        self.workspace.load_paths_requested.connect(self.load_workspace_paths)
        self.workspace.files_dropped.connect(self.import_dropped_files)
        # The empty Data Browser's buttons.
        self.workspace.open_experiment_requested.connect(self.open_experiment_dialog)
        self.workspace.supported_files_requested.connect(self.open_supported_files)
        self.workspace.recent_menu_requested.connect(self._rebuild_recent_experiments_menu)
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
        self.workspace.selection_changed.connect(self._update_waves_target)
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
        self.workspace.make_copies_requested.connect(
            self.make_experiment_copies
        )
        self.workspace.combine_4d_requested.connect(self.combine_stacks_to_4d)
        self.workspace.rgb_composite_requested.connect(self.show_rgb_composite)
        self.workspace.slice_viewer_requested.connect(self.open_slice_viewer)
        self.workspace.combine_complex_requested.connect(
            self.combine_selected_as_complex
        )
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

    def _connect_image_operations(self) -> None:
        """The operations panel, first part: ROIs, profiles, drift
        correction, stack and 4D operations, binning and resampling, color,
        normalization, rotation, image calculations and background
        removal."""
        self.processing.show_roi_toggled.connect(self.show_active_roi)
        self.processing.line_roi_toggled.connect(self.show_active_line_roi)
        self.processing.alignment_roi_toggled.connect(
            self.show_alignment_roi
        )
        self.processing.z_profile_requested.connect(self.plot_z_profile)
        self.processing.cmb_zprofile_stat.currentIndexChanged.connect(
            lambda _index: self._redraw_area_profiles()
        )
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
        self.processing.waves_operation_requested.connect(self.open_waves_dialog)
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

    def _connect_1d_operations(self) -> None:
        """1D data processing (its results, baseline, background, Peak
        fitting and sets) and the Hide of the 1D and 4D windows."""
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
        self._init_sets()
        self.one_d_operations_window.user_hidden.connect(
            self._one_d_operations_window_user_hidden
        )
        self.four_d_processing_window.user_hidden.connect(
            self._four_d_processing_window_user_hidden
        )

    def _connect_image_tools(self) -> None:
        """The operations panel, second part: filters, thresholds and
        edges, adding and extracting images, partitions, ROI views, display
        defaults, linked views and measurements."""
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
            self.grab_active_display_settings
        )
        self.processing.apply_image_display_defaults_requested.connect(
            lambda all_visible=False: self.apply_grabbed_display_settings(
                all_visible=all_visible
            )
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

    def _connect_analysis_tools(self) -> None:
        """The Data Browser's cheat sheet, Spaces and console buttons, the
        Command Palette, and the analysis tools: XMCD, XMLD, domains, the
        angle histogram, the RGB composite, STXM and the sum rules."""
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
        self.processing.arrow_map_requested.connect(self.open_arrow_map_dialog)
        self.processing.rgb_composite_requested.connect(
            self.show_rgb_composite
        )
        self.processing.stxm_od_requested.connect(self.stxm_optical_density)
        self.processing.stxm_map_requested.connect(self.stxm_element_map)
        self.processing.stxm_spectrum_requested.connect(self.stxm_spectrum)
        self.processing.stxm_fit_requested.connect(self.open_reference_fit)
        self.processing.sum_rules_requested.connect(self.open_sum_rules)
        self.processing.stxm_dataset_provider = self._stxm_dataset_choices
        self.processing.combination_metadata_toggled.connect(
            self.set_combination_metadata_visible
        )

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
            if isinstance(watched, OwnTitle):  # for Window Title…
                self._last_titled_window = weakref.ref(watched)
            if watched not in {self, self.spaces_panel}:
                key = self._space_key_for_window(watched)
                if key is not None and key not in SPACE_UTILITY_WINDOW_KEYS:
                    self._spaces_last_window = watched
                    self.spaces_panel.set_top_window(watched.windowTitle())
        elif event.type() == QEvent.Type.Show and watched is not self.spaces_panel:
            if getattr(watched, "_hidden_by_spaces_view", False):
                # On screen again, whoever showed it: closed now, it is
                # closed by the user and a view must not bring it back.
                watched._hidden_by_spaces_view = False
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
        self._panel_in_its_own_window("one_d")
        show_remembered(
            self.one_d_operations_window,
            "operations_1d_panel",
            self,
        )

    def _show_4d_processing_window(self, _checked: bool = False) -> None:
        """Window > Panels > 4D Data Processing."""
        self._panel_in_its_own_window("four_d")
        show_remembered(
            self.four_d_processing_window,
            "operations_4d_panel",
            self,
        )

    def _one_d_operations_window_user_hidden(self) -> None:
        self._one_d_operations_user_hidden = True
        self._panel_back_to_operations_window("one_d")
        self._mark_experiment_layout_dirty("one_d_operations_hidden")

    def _four_d_processing_window_user_hidden(self) -> None:
        self._panel_back_to_operations_window("four_d")
        self._mark_experiment_layout_dirty("four_d_processing_hidden")

    def _show_1d_operations_for(self, target, section: str | None = None) -> None:
        """Open 1D data processing on ``target``'s curve, at ``section``
        ("operations", "smoothing", "baseline" or "fitting"): its tab, if it
        is one in the Operations window, or else its own window."""
        self._set_1d_operations_target(target)
        if self.processing.is_tab("one_d"):
            show_remembered(self.processing_window, "operations_panel", self)
            self.processing.select_tab("one_d")
        else:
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
        actions["calibrate"].triggered.connect(
            lambda: self.open_profile_calibration(window)
        )

        def about_to_show() -> None:
            actions["background"].setVisible(self._is_xps_curve(window))
            calibrate = actions["calibrate"]
            calibrate.setVisible(self._is_energy_curve(window))
            if calibrate.isVisible():
                dataset_id, note = self._profile_target_dataset(window)
                calibrate.setEnabled(dataset_id is not None)
                calibrate.setToolTip(
                    "Shift the energy axis so a line or the Fermi edge sits at "
                    "its reference energy" if dataset_id is not None else note
                )

        window.process_menu.aboutToShow.connect(about_to_show)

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
        return any(energy_axis_kind(label) in ("binding", "kinetic") for label in labels)

    def _profile_target_type(self, target) -> str:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            return "z" if analysis_type in {"z_profile", "t_profile"} else "line"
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
        context = self._active_context(show_message=False, complex_ok=True)
        if context is None:
            self._place_window_on_available_screen(window)
            return
        _item, display = context
        self._place_window_beside_display(window, display)

    def _placement_anchor(self):
        """Window new tools open beside: the active image, else this one."""
        context = self._active_context(show_message=False, complex_ok=True)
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
        self._link_graph_window(window, display)
        was_visible = window.isVisible()
        if place:
            self._place_window_beside_display(window, display)
        if not was_visible:
            window.show()
        if raise_window:
            window.raise_()
        if activate and raise_window:
            window.activateWindow()

    @staticmethod
    def _link_graph_window(window, display) -> None:
        """Note which image window a profile window shows a profile of."""
        window._source_display_item_id = str(display.item_id)
        window._source_display_id = str(
            getattr(display, "display_id", display.item_id)
        )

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
        """Window > Operations Panel: each of its tabs that
        is open on its own comes back; a panel that is not one of its tabs
        (Preferences > Workspace) stays where it is."""
        for panel_id in self.processing.panel_order():
            if panel_id not in self.processing.included_panels:
                continue
            window = self._operations_panel_window(panel_id)
            if window is not None:
                if window.centralWidget() is self.processing.panel_page(panel_id):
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
        context = self._active_context(show_message=False, complex_ok=True)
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

    def copy_active_image_shortcut(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _display = context
        if self._refuse_preview(item, "Make copy"):
            return
        self.make_experiment_copy(item.item_id)
        copied = self.workspace.selected_item_id()
        if copied is not None:
            self.display_experiment_item(copied)

    def _refuse_preview(self, item: ExperimentItem, title: str) -> bool:
        """True, after telling the user, for the preview of an interactive
        window, which is no dataset of the experiment until it is saved."""
        if item.item_id not in self._interactive_xmcd_items:
            return False
        QMessageBox.information(
            self,
            title,
            "The interactive window shows a preview: save its result, then "
            "use the dataset saved.",
        )
        return True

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

    def notify(self, message: str, timeout_ms: int = 3500) -> None:
        self.statusBar().showMessage(str(message), timeout_ms)
        self.toast.show_message(str(message), timeout_ms)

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

    def _active_view_is_linked(self) -> bool:
        if self._active_stack_display_window is None:
            return False
        return (
            self._display_key_for_window(self._active_stack_display_window)
            in self._linked_views
        )

    @staticmethod
    def _view_range_state(view_range) -> list[list[float]]:
        return WorkspaceLayoutController.view_range_state(view_range)

    def _layout_window_state(self, window: StackDisplayWindow) -> dict:
        """An image window in an experiment's layout: its state, and its
        own drawing when it draws apart from the image."""
        state = self._image_window_state(window)
        if not window.shows_image_drawing:
            state["own_drawing"] = window.drawing_records()
        return state

    @staticmethod
    def _keep_in_layout(window: StackDisplayWindow) -> bool:
        """An open image window goes into the layout, also one a space hides:
        windows keep their space when the experiment is opened again (one in
        a space not selected at saving never came back)."""
        return window.isVisible() or bool(getattr(window, "_hidden_by_spaces_view", False))

    def _current_workspace_layout_state(self) -> dict:
        windows = {}
        for item_id, window in self.stack_display_windows.items():
            if not self._keep_in_layout(window):
                continue
            windows[str(item_id)] = self._layout_window_state(window)
        # The other windows of images (a second window of one image).
        more_windows = [
            {
                "item_id": str(window.item_id),
                "display_id": str(display_id),
                **self._layout_window_state(window),
            }
            for display_id, window in self.additional_stack_display_windows.items()
            if self._keep_in_layout(window)
        ]
        profile_windows = {
            profile_id: {
                "item_id": str(window.item_id),
                "profile_display_id": str(profile_id),
                "geometry": self._geometry_text(window),
                **title_state(window),
                "view_range": self._view_range_state(
                    window.plot_widget.plotItem.vb.viewRange()
                ),
                # Complex curves: what the window shows of them.
                **({"curve_view": window.curve_view} if window.is_complex else {}),
                # Saved profiles dropped onto its graph, as more curves.
                "dropped": [str(entry["item_id"]) for entry in window._dropped_profiles],
            }
            for profile_id, window in self._all_saved_profile_entries()
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False)
        }
        overview_windows = {
            source_id: {
                "geometry": self._geometry_text(window),
                **title_state(window),
                "layer": int(window.spin_layer.value()),
                "tab": int(window.tabs.currentIndex()),
            }
            for source_id, window in self.saved_profile_overview_windows.items()
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False)
        }
        state = {
            "schema_version": 1,
            "active_item_id": self.active_window_id,
            "windows": windows,
            "more_windows": more_windows,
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
            self._restore_image_window_state(window, state)
            self._restore_window_drawing(window, state)
        more_windows = layout.get("more_windows", [])
        for state in more_windows if isinstance(more_windows, list) else []:
            if not isinstance(state, dict):
                continue
            item = self.experiment.get(str(state.get("item_id", "")))
            if item is None or item.stack is None:
                continue
            window = self.display_experiment_item(
                item.item_id, display_id=state.get("display_id")
            )
            if window is None:
                continue
            self._restore_image_window_state(window, state)
            self._restore_window_drawing(window, state)

    def _restore_window_drawing(self, window: StackDisplayWindow, state: dict) -> None:
        """Give a restored window the drawing it had: its own, or the
        image's (unless another window of the image shows that already)."""
        own = state.get("own_drawing")
        if isinstance(own, list):
            window.use_own_drawing(own)
        elif not window.shows_image_drawing and not any(
            other.shows_image_drawing
            for other in self._stack_displays_for_item(window.item_id)
            if other is not window
        ):
            window.use_image_drawing()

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
        self._close_operations_panel_window("one_d")
        if layout.get("four_d_processing_visible", False):
            self._show_4d_processing_window()
            self._restore_geometry_text(
                self.four_d_processing_window,
                layout.get("four_d_processing_geometry"),
            )
        else:
            self._close_operations_panel_window("four_d")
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
            # Each window opened sends its own activation a moment later: the
            # last one restored became the active one, and the experiment
            # counted as changed at once.
            QTimer.singleShot(0, lambda: self._front_restored_window(active_id))

    def _front_restored_window(self, item_id: str) -> None:
        window = self.stack_display_windows.get(item_id)
        layout = self.experiment.metadata.get(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY)
        if (
            window is None
            or not isinstance(layout, dict)
            or str(layout.get("active_item_id", "")) != item_id
        ):
            return  # another experiment by now
        if window.isVisible():
            window.raise_()
            window.activateWindow()
        self._set_active_window(item_id)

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

    @staticmethod
    def _restore_plot_range(plot, state: dict) -> None:
        view_range = state.get("view_range")
        if (
            isinstance(view_range, (list, tuple))
            and len(view_range) == 2
        ):
            plot.setXRange(*view_range[0], padding=0)
            plot.setYRange(*view_range[1], padding=0)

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
        self._move_undo = None  # a move of the experiment before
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
            "Open experiment",
            initial,
            file_formats.open_experiment_dialog_filter(),
        )
        if path:
            if Path(path).suffix.casefold() in file_formats.IGOR_EXPERIMENT_SUFFIXES:
                self.open_igor_experiment_file(path)
            else:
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

    def _rebuild_recent_experiments_menu(self, menu=None) -> None:
        """File > Open Recent, or another menu of the same entries (the
        empty Data Browser's Recent button)."""
        menu = self.recent_experiments_menu if menu is None else menu
        menu.clear()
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
            empty_action = menu.addAction(
                "No recent experiments"
            )
            empty_action.setEnabled(False)
            return
        for index, path_text in enumerate(existing_paths, start=1):
            path = Path(path_text)
            label = f"{index}. {path.name} — {path.parent}"
            action = add_menu_entry(menu, label)
            action.setToolTip(path_text)
            action.triggered.connect(
                lambda _checked=False, value=path_text: (
                    self._open_recent_experiment(value)
                )
            )
        menu.addSeparator()
        clear_action = menu.addAction(
            "Clear Recent Experiments"
        )
        clear_action.triggered.connect(self._clear_recent_experiments)

    def _clear_recent_experiments(self) -> None:
        self._recent_experiment_paths.clear()
        self.settings.remove(RECENT_EXPERIMENTS_SETTINGS_KEY)

    def open_igor_h5xp_file(self, path: str | Path) -> bool:
        return self.open_igor_experiment_file(path)

    def open_igor_experiment_file(self, path: str | Path) -> bool:
        """An Igor experiment as the experiment (File > Open Experiment):
        an ``.h5xp`` file's /Packed Data, or a ``.pxp`` file's data
        folders. It is saved as an athina experiment."""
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
        # As open_experiment_file: an online-only file downloads first.
        if not self._download_with_dialog([source_path], "Open experiment"):
            return False
        is_pxp = source_path.suffix.casefold() == ".pxp"
        self.statusBar().showMessage(f"Opening {source_path.name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            experiment = (
                load_pxp_experiment(source_path, skip_packages=True) if is_pxp
                else load_h5xp_packed_data_experiment(source_path)
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()
            logger.exception("Open Igor Pro experiment failed")
            QMessageBox.critical(self, "Open Igor Pro experiment", str(exc))
            return False
        QApplication.restoreOverrideCursor()
        self._close_data_windows()
        self.experiment = experiment
        self._move_undo = None  # a move of the experiment before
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
        self._mark_experiment_dirty("imported_igor")
        self._update_project_title()
        what = source_path.name if is_pxp else f"/Packed Data from {source_path.name}"
        skipped = skipped_waves_summary(experiment)
        self.statusBar().showMessage(
            f"Imported {what}{f' ({skipped})' if skipped else ''}; save as .h5."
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
            file_formats.browse_dialog_filter(all_files="first"),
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
        self.statusBar().showMessage(f"Reading {path.name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            imported = load_browsable_experiment(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()
            logger.exception("Browse experiment failed")
            QMessageBox.critical(
                self,
                "Browse experiment error",
                f"{path.name}: {exc}",
            )
            return
        QApplication.restoreOverrideCursor()
        window = ExperimentBrowserWindow(imported, path, self)
        window.take_requested.connect(self._take_browsed_nodes)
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

    def _take_browsed_nodes(self, payload: dict) -> None:
        """Copy to Current Folder (or Return, a double-click) in a Browse
        experiment window: as dragging the rows into the current folder."""
        self.import_experiment_nodes(payload, self.experiment.current_folder_id)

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
                assert source_item.full_stack is not None
                assert source_item.original_stack is not None
                # All chunks of 4D data, not the one shown.
                item = self.experiment.add_stack(
                    source_item.full_stack,
                    name=source_item.name,
                    kind=source_item.kind,
                    parent_id=parent_id,
                )
                original = source_item.original_stack.owned_copy()
                original.name = item.name
                item.original_stack = original
            added_ids.append(item.item_id)
            item_map[source_item.item_id] = item.item_id

        for item_id in added_ids:
            item = self.experiment.get(item_id)
            for array in (
                [item.profile]
                if item.profile is not None
                else [stack.data_array for stack in (item.full_stack, item.original_stack)]
            ):
                array.attrs.update(with_new_ids(array.attrs, item_map))
            backup = item.metadata.get(BACKUP_METADATA_KEY)
            if item.kind == "backup" and isinstance(backup, dict):
                source_id = str(backup.get("source_item_id", ""))
                if source_id in added_ids:
                    # Restore finds a backup by its source's name, which may
                    # be another now.
                    item.name = self.experiment._unique_name(
                        f"{self.experiment.get(source_id).name}{BACKUP_SUFFIX}",
                        parent_id=item.parent_id,
                        exclude_id=item.item_id,
                    )
                    item.full_stack.name = item.original_stack.name = item.name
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
        # A large experiment takes seconds: say that athina is at work.
        self.statusBar().showMessage(f"Opening {Path(path).name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            experiment = load_experiment_hdf5(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()  # it went on saying "Opening …"
            logger.exception("Open experiment failed")
            QMessageBox.critical(self, "Open experiment error", str(exc))
            return False
        QApplication.restoreOverrideCursor()
        self._close_data_windows()
        self.experiment = experiment
        self._move_undo = None  # a move of the experiment before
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
        composite = self.rgb_composite_window
        if composite is not None and composite.isVisible():
            # Revert gives the same ids and names other values: draw again.
            composite.data_changed(composite.channel_ids())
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
            file_formats.save_experiment_dialog_filter(),
        )
        if not path:
            return False
        destination = Path(path)
        if destination.suffix.lower() not in {".h5", ".hdf5"}:
            # Another file than the dialog asked about.
            destination = destination.with_name(f"{destination.name}.h5")
            if os.path.exists(destination) and not ask_replace_file(self, destination):
                return False
        return self.save_experiment_file(destination)

    def save_experiment_file(self, path: str | Path) -> bool:
        if self._saving:
            return False
        self._commit_open_notebooks()
        self._commit_open_notes()
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )
        destination_path = Path(path).expanduser().resolve()
        if (
            destination_path != self.project_path
            and is_source_file(destination_path, self._source_data_paths())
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
        QApplication.setOverrideCursor(wait_cursor())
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
        shortcut = self._effective_command_shortcuts().get("export_graphics", "")
        self.action_export_graphics.setText(
            f"Graphics…\t{shortcut}" if shortcut else "Graphics…"
        )
        self.action_export_graphics.setEnabled(self._can_export_graphics())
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
        source_files = self._source_data_paths()
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(beside_sources(self._export_initial_path(item, suffix), source_files)),
            file_filter,
        )
        if not path:
            return None
        asked = destination = Path(path).expanduser()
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
            destination = destination.with_name(destination.name + normalized_suffix)
        if not may_export_to(self, destination, source_files, asked=asked):
            return None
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
        _item, display = self._target_for_id(item.item_id)
        current_index = display.current_index if display is not None else 0
        # Complex values: TIFF and pictures hold real values, so the part the
        # window shows is exported (the magnitude without a window).
        part = self._shown_part(item, display)
        dialog = DatasetImageExportDialog(
            self._export_initial_path(item, ".tiff"),
            stack_size=item.stack.n_images,
            current_index=current_index,
            complex_part=part.text() if part is not None else "",
            source_files=self._source_data_paths(),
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
                part=part,
            )
        except Exception as exc:
            logger.exception("Image export failed")
            QMessageBox.critical(self, "Image export error", str(exc))
            return False
        self.settings.setValue(
            "export/last_directory",
            str(destination.parent),
        )
        part_text = f" ({part.text()})" if part is not None else ""
        self.statusBar().showMessage(
            f"Exported {item.name}{part_text} to {destination.name}"
        )
        return True

    def export_image_tiff_dialog(self) -> bool:
        return self.export_image_dialog()

    def _can_export_graphics(self) -> bool:
        """An image window is active, or the Slice viewer is in front."""
        front = self._front_window()
        return self._graph_target() is not None or callable(getattr(front, "rendered", None))

    def export_graphics(self, window: StackDisplayWindow | None = None) -> bool:
        """Export graphics (⇧⌘E, File > Export > Graphics…, right-click an
        image): the active image window, or ``window``, as a figure at the
        size and resolution chosen, as Igor's Save Graphics."""
        if window is None:
            front = self._front_window()
            if callable(getattr(front, "rendered", None)) and hasattr(front, "export_graphics"):
                return front.export_graphics()  # the Slice viewer in front
            window = self._graph_target()
        if window is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return False
        return window.export_graphics()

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
        return source_data_paths(self.experiment)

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
        """Close the windows that show this experiment's data, before
        another experiment replaces it or athina quits: the kinds that
        TOOL_WINDOWS marks, in its order, and forget them."""
        self._close_data_editors(ask=False)
        self._clear_all_linked_views()
        own_code = {
            "stack_display_windows": self._close_stack_display_windows,
            "interactive_xmcd_windows": self._close_interactive_xmcd_windows,
            "saved_profile_windows": self._close_saved_profile_windows,
            "metadata_windows": self._close_metadata_windows,
        }
        for kind in kinds_closing_with_experiment():
            if kind in own_code:
                own_code[kind]()
                continue
            for window in windows_of(getattr(self, kind)):
                window.close()
            if kind not in STAY_LISTED:
                forget_windows(self, kind)
        self._set_1d_operations_target(None)

    def _close_stack_display_windows(self) -> None:
        # Both kinds at once: closing a primary display moves an
        # additional one of its dataset into its place.
        for _item_id, window in list(self._all_stack_display_entries()):
            window.close()
        self.stack_display_windows.clear()
        self.additional_stack_display_windows.clear()
        self._active_stack_display_window = None

    def _close_interactive_xmcd_windows(self) -> None:
        for window in list(self.interactive_xmcd_windows):
            window.close()
        self.interactive_xmcd_windows.clear()
        self._interactive_xmcd_items.clear()
        self._interactive_xmcd_windows.clear()

    def _close_metadata_windows(self) -> None:
        windows = list(self.metadata_windows.values())
        windows.extend(self.folder_note_windows.values())
        self.metadata_windows.clear()
        self.folder_note_windows.clear()
        for window in windows:
            try:
                getattr(window, "close_without_asking", window.close)()
            except RuntimeError:
                # The native Qt dialog may already have been deleted after
                # QDialog.reject(), before its Python wrapper is collected.
                pass

    def load_stack_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select image files to load as one stack",
            "",
            file_formats.import_dialog_filter(),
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
            file_formats.hdf5_dialog_filter(all_files="first"),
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
        # With the files a load reads along (an STXM header's images, a
        # ptychography scan's detector file), so none downloads mid-load.
        pending = online_only_files(with_files_read_along(paths))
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

    def load_workspace_paths(
        self, paths: list[str], *, folder_id: str | None = None
    ) -> None:
        """Load each file as its own dataset (Import: Load, double-click),
        into the current folder, or the one it was dropped on.

        Online-only files are downloaded first, in the background
        (:meth:`_when_local`)."""
        try:
            files = self._expand_loader_paths(paths)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return

        self._when_local(
            files, lambda: self._load_files_separately(files, folder_id)
        )

    def _drop_folder(self, folder_id: str | None) -> str | None:
        """The folder files were dropped on; None, for the current one, when
        it was removed while they were downloaded."""
        return folder_id if self.experiment.get_folder(str(folder_id)) else None

    def _load_files_separately(
        self, files: list[Path], folder_id: str | None = None
    ) -> list[str]:
        # Text files that hold no spectrum (notes beside the data, say), and
        # files without an image, are named in the status bar; the other
        # files load all the same.
        not_imported: list[str] = []
        # athina experiments are browsed, and their datasets dragged from
        # there: read as plain HDF5 files, they give each dataset twice and
        # without its axes and name.
        experiments = [
            path for path in files
            if self._is_hdf5_path(path) and is_experiment_file(path)
        ]
        browsing = ""
        if experiments:
            self.browse_experiment_paths(experiments)
            browsing = "Browsing athina experiment(s) " + ", ".join(
                path.name for path in experiments[:3]
            ) + ": drag datasets from there"
        try:
            profile = self._active_hdf5_import_profile()
            loaded_items: list[tuple[str, ImageStack | xr.DataArray]] = []
            for path in files:
                if path in experiments:
                    continue
                if self._is_hdf5_path(path) and profile is None:
                    loaded_items.extend(
                        ("stack", stack) for stack in load_all_stacks_from_h5(path)
                    )
                elif self._is_igor_binary_wave_path(path):
                    loaded_items.append(("ibw", load_ibw(path)))
                elif self._is_text_spectrum_path(path):
                    # Each column after x: a spectrum of its own.
                    try:
                        spectra = load_text_spectra(path)
                    except ValueError as exc:
                        not_imported.append(str(exc))
                        continue
                    loaded_items.extend(("text", spectrum) for spectrum in spectra)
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
        not_imported += [
            f"no image in {data.name}"
            for _kind, data in loaded_items
            if self._holds_no_image(data)
        ]
        loaded_items = [
            (kind, data) for kind, data in loaded_items if not self._holds_no_image(data)
        ]
        if not loaded_items:
            if browsing:
                self.statusBar().showMessage(browsing)
            if not_imported:
                self.notify("Not imported: " + "; ".join(not_imported[:2]), 8000)
            return []

        added: list[str] = []
        last_item_id = None
        stack_count = 0
        profile_count = 0
        # Runs of numbers a text file held besides the one read, by file.
        left_out: dict[str, int] = {}
        for kind, data in loaded_items:
            if isinstance(data, ImageStack):
                item = self.experiment.add_stack(
                    data, parent_id=self._drop_folder(folder_id)
                )
                stack_count += 1
            else:
                item = self.experiment.add_profile(
                    data,
                    name=str(data.name or "profile"),
                    kind="Text spectrum" if kind == "text" else "Igor wave",
                    parent_id=self._drop_folder(folder_id),
                )
                profile_count += 1
                record = data.attrs.get(TEXT_SPECTRUM_KEY)
                if isinstance(record, dict):
                    left_out[str(record.get("file", ""))] = int(
                        record.get("other_blocks", 0) or 0
                    )
            last_item_id = item.item_id
            added.append(item.item_id)
        self._mark_experiment_dirty("load")
        self._refresh_browser(select_id=last_item_id)
        pieces = []
        if stack_count:
            pieces.append(f"{stack_count} dataset(s)")
        if profile_count:
            pieces.append(f"{profile_count} profile(s)")
        message = f"Added {' and '.join(pieces)} separately"
        if sum(left_out.values()):
            message += (
                f"; {sum(left_out.values())} other block(s) of numbers left out "
                "(each file's longest was read)"
            )
        message += import_remarks(
            data for _kind, data in loaded_items if isinstance(data, ImageStack)
        )
        if not_imported:
            message += "; not imported: " + "; ".join(not_imported[:2])
        if browsing:
            message += f". {browsing}"
        self.statusBar().showMessage(message)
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
        only_spectra = all(
            path.is_file() and path.suffix.casefold() in SPECTRUM_FILE_SUFFIXES
            for path in load
        )
        if (len(load) > 1 or load[0].is_dir()) and not only_spectra:
            choice = self._choose_drop_action(
                ["Import as separate datasets", "Import as one stack"], position
            )
            if choice is None:
                return
            as_stack = choice == "Import as one stack"
        if as_stack:
            self.load_workspace_stack_paths(
                [str(path) for path in load], folder_id=folder_id
            )
        else:
            self.load_workspace_paths([str(path) for path in load], folder_id=folder_id)

    def _choose_drop_action(self, options: list[str], position=None) -> str | None:
        menu = QMenu(self)
        actions = {menu.addAction(text): text for text in options}
        menu.addSeparator()
        menu.addAction("Cancel")
        chosen = menu.exec(position if position is not None else QCursor.pos())
        menu.deleteLater()
        return actions.get(chosen)

    def load_workspace_stack_paths(
        self, paths: list[str], *, folder_id: str | None = None
    ) -> None:
        """Load the files as one stack (Import: Load as stack), into the
        current folder, or the one they were dropped on; online-only files
        are downloaded first."""
        selected = [Path(path) for path in paths]
        if len(selected) == 1 and selected[0].is_dir():
            self._load_dat_folder(selected[0], folder_id)
            return
        try:
            files = self._expand_loader_paths(paths)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return
        # Told by their contents: read once local (a read of an online-only
        # file downloads it on the GUI thread).
        self._when_local(files, lambda: self._load_stack_files(files, folder_id))

    def _load_stack_files(self, files: list[Path], folder_id: str | None) -> None:
        # Spectra are no layers: each becomes a dataset of its own, and the
        # images, if any, make the stack.
        # By content too: a .dat file of text spectra (not an Elmitec
        # image) or a 1D Igor wave stopped the whole stack.
        spectra = [
            path for path in files
            if self._is_text_spectrum_path(path)
            or (self._is_igor_binary_wave_path(path) and ibw_is_profile(path))
        ]
        images = [path for path in files if path not in spectra]
        if spectra:
            self.load_workspace_paths(
                [str(path) for path in spectra], folder_id=folder_id
            )
            if not images:
                self.notify(
                    "Spectra cannot be the layers of a stack: each was loaded "
                    "as a dataset of its own.",
                    6000,
                )
                return
        self._load_files(images, folder_id)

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
                and not path.name.startswith(".")  # a Mac's "._" files
                and marker in path.name
                and path.suffix.casefold() in MATCHABLE_IMAGE_SUFFIXES
                # Not read while online only (it would download now).
                and (is_online_only(path) or not self._is_text_spectrum_path(path))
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
                    h5_import_profile=self._active_hdf5_import_profile(),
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
                + import_remarks([stack])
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
            QApplication.setOverrideCursor(wait_cursor())
            try:
                stack = load_stacks_from_files(
                    matches,
                    name=stack_name_from_pattern(pattern, root.name),
                    # As Load as stack: the profile says which dataset of an
                    # HDF5 file is the image (each file's largest was taken).
                    h5_import_profile=self._active_hdf5_import_profile(),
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
                + import_remarks([stack])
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
                candidates = list_folder_stack_files(path)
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
    def _holds_no_image(data) -> bool:
        """What a scan stopped before its first image leaves: no window can
        show it."""
        return isinstance(data, ImageStack) and not data.data.size

    @staticmethod
    def _is_hdf5_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() in HDF5_FILE_EXTENSIONS

    @staticmethod
    def _is_igor_binary_wave_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() == ".ibw"

    @staticmethod
    def _is_text_spectrum_path(path: str | Path) -> bool:
        """A text file of spectra: by its name, or a ``.dat`` file that is
        not an Elmitec image (no UKSOFT2001 header)."""
        suffix = Path(path).suffix.casefold()
        if suffix in SPECTRUM_FILE_SUFFIXES:
            return True
        return suffix == ".dat" and not is_elmitec_dat(path)

    @staticmethod
    def _list_hdf5_files_in_folder(folder: str | Path) -> list[Path]:
        path = Path(folder)
        if not path.is_dir():
            raise ValueError(f"Not a folder: {path}")
        files = [
            child
            for child in path.iterdir()
            if child.is_file()
            and not child.name.startswith(".")
            and child.suffix.lower() in HDF5_FILE_EXTENSIONS
        ]
        files.sort(key=lambda item: item.name.casefold())
        if not files:
            raise ValueError(f"No HDF5 files were found in folder: {path}")
        return files

    def _active_hdf5_import_profile(self) -> dict[str, object] | None:
        return HDF5ImportProfileDialog.active_profile(self.settings)

    def _load_files(self, paths, folder_id: str | None = None) -> None:
        """Load files as one stack once they are local (online-only ones
        are downloaded first, in the background)."""
        files = [Path(path) for path in paths]
        self._when_local(files, lambda: self._load_files_now(files, folder_id))

    def _load_files_now(
        self, files: list[Path], folder_id: str | None = None
    ) -> str | None:
        try:
            profile = self._active_hdf5_import_profile()
            if profile is None and any(self._is_hdf5_path(path) for path in files):
                raise ValueError(
                    "Loading HDF5 files as one stack requires an active HDF "
                    "import profile. Use File > Import > HDF5 Import Profile…, "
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
        item_id = self.add_stack_to_experiment(stack, self._drop_folder(folder_id))
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
            + import_remarks([stack])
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
        # athina experiments are browsed, as Load does: read as plain HDF5
        # files their stored arrays came in twice, without axes or names.
        experiments = [path for path in files if is_experiment_file(path)]
        if experiments:
            self.browse_experiment_paths(experiments)
            files = [path for path in files if path not in experiments]
            if not files:
                return
        try:
            imported = []
            empty = []
            for file_path in files:
                stacks = load_all_stacks_from_h5(file_path)
                for stack in stacks:
                    if self._holds_no_image(stack):
                        empty.append(stack.name)
                        continue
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
            + (f"; no image in {', '.join(empty[:2])}" if empty else "")
        )

    def _load_dat_folder(self, folder, folder_id: str | None = None) -> None:
        """Load a folder's DAT files as one stack once they are local."""
        try:
            files = list_folder_stack_files(Path(folder))
        except Exception:
            files = []  # the load reports what is wrong
        self._when_local(files, lambda: self._load_dat_folder_now(folder, folder_id))

    def _load_dat_folder_now(self, folder, folder_id: str | None = None) -> str | None:
        try:
            stack = load_dat_folder(folder)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return None
        item_id = self.add_stack_to_experiment(stack, self._drop_folder(folder_id))
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
        )
        return item_id

    def add_stack_to_experiment(
        self, stack: ImageStack, folder_id: str | None = None
    ) -> str:
        item = self.experiment.add_stack(stack, parent_id=folder_id)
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
        self._show_new_name(item)
        backup = self.experiment.backup_for(item.item_id)
        if backup is not None:  # renamed along
            self._show_new_name(backup)
        self._refresh_browser(select_id=item.item_id)
        self.statusBar().showMessage(
            f"Renamed dataset to {item.name}. Source metadata is unchanged."
        )

    def _show_new_name(self, item: ExperimentItem) -> None:
        """A dataset renamed, or moved to a folder that holds its name: its
        windows, its open profiles, the mark of a saved profile and the panel
        say the new one."""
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
        if self._linked_views:
            self._refresh_linked_badges()  # their tooltips name the partner
        display = (
            self._active_stack_display_window
            if self._active_stack_display_window in displays
            else self.stack_display_windows.get(item.item_id)
        )
        for profile_viewer in self._saved_profile_viewers_for_item(
            item.item_id
        ):
            profile_viewer.set_profile_name(item.name)
        self._refresh_added_curves(item)  # under its name on other graphs
        # Tool windows work on the dataset by its id: only the name they
        # show was the old one.
        for window in [
            *self._tool_windows_for_item(item.item_id),
            *(w for w in self.fft_filter_windows if w.item_id == item.item_id),
        ]:
            if not sip.isdeleted(window) and hasattr(window, "set_dataset_name"):
                window.set_dataset_name(item.name)
        metadata_window = self.metadata_windows.get(item.item_id)
        if metadata_window is not None and not sip.isdeleted(metadata_window):
            metadata_window.update_item(item)
        if self.active_window_id == item.item_id:
            self.processing.set_active_target(
                item,
                display.current_index if display is not None else None,
                backup_available=(
                    self.experiment.backup_for(item.item_id) is not None
                ),
            )
        # Its open profiles say the name, and save it.
        self._replot_live_profiles({item.item_id})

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
            "items": [(item.item_id, previous_parent, previous_name, item.name)],
        }
        if item.name != previous_name:
            self._show_new_name(item)
        if not self.workspace.move_dataset_node(
            item,
            folder.folder_id,
            self.active_window_id,
        ):
            self._refresh_browser(select_id=item.item_id)
        self._schedule_modified_marker()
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
        previous_locations: list[tuple[str, str, str, str]] = []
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
            previous_locations.append(
                (item.item_id, previous_parent, previous_name, item.name)
            )
            if item.name != previous_name:
                self._show_new_name(item)
            moved.append((item, previous_name))
        if not moved:
            return
        self._move_undo = {
            "type": "datasets",
            "items": previous_locations,
        }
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
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Moved data folder to "
            f"{self.experiment.folder_path(folder.folder_id)}"
        )

    def undo_last_move(self) -> None:
        move = self._move_undo
        self._move_undo = None
        if not isinstance(move, dict):
            return
        if move.get("type") == "datasets":
            restored = 0
            # A dataset that may not move now (it got a backup since) stays,
            # and so does its undo, while the others go back.
            refused: list = []
            reasons: list[str] = []
            for entry in move.get("items", []):
                item_id, parent_id, name, moved_name = entry
                item = self.experiment.get(item_id)
                if (
                    item is not None
                    and self.experiment.get_folder(parent_id) is not None
                ):
                    # A number the move gave it goes; a new name stays.
                    shown_name = item.name
                    try:
                        self.experiment.move_item(
                            item_id,
                            parent_id,
                            name=name if shown_name == moved_name else None,
                        )
                    except ValueError as exc:
                        refused.append(entry)
                        reasons.append(f"{item.name} stays: {exc}")
                        continue
                    if item.name != shown_name:
                        self._show_new_name(item)
                    restored += 1
            if refused:
                self._move_undo = {"type": "datasets", "items": refused}
            self._refresh_browser(
                select_id=(
                    move.get("items", [[""]])[-1][0]
                    if move.get("items")
                    else None
                )
            )
            message = f"Restored {restored} dataset move(s)."
            if reasons:
                message += " " + " ".join(reasons)
            self.notify(message)
        elif move.get("type") == "folder":
            folder_id = str(move.get("folder_id", ""))
            parent_id = str(move.get("parent_id", ""))
            if (
                self.experiment.get_folder(folder_id) is None
                or self.experiment.get_folder(parent_id) is None
            ):
                self.notify("The folder move can no longer be undone.")
                return
            try:
                self.experiment.move_folder(folder_id, parent_id)
            except ValueError as exc:
                self._move_undo = move
                QMessageBox.warning(self, "Cannot undo move", str(exc))
                return
            self._refresh_browser(select_id=folder_id)
            self.notify("Restored the folder move.")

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

    def _say_dataset_gone(self, title: str) -> None:
        """A window that stayed open is to save for a dataset removed since."""
        self.notify(
            f"{title}: the dataset is no longer in the experiment; nothing was saved.",
            8000,
        )

    def save_dataset_note(self, item_id: str, text: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            self._say_dataset_gone("Dataset note")
            return
        dialog = self.metadata_windows.get(item.item_id)
        if not self._may_replace_note(item, dialog):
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
        if dialog is not None:
            dialog.update_item(item)
        self._refresh_browser_preview()
        self._schedule_modified_marker()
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

    def _may_replace_note(self, owner, dialog) -> bool:
        """Asks when the note of ``owner`` (a dataset or a folder) was
        changed elsewhere (the console) while it was edited in ``dialog``."""
        if dialog is None or stored_note(owner) == dialog.loaded_note:
            return True
        answer = QMessageBox.question(
            self,
            "Folder note changed" if dialog in self.folder_note_windows.values() else "Dataset note changed",
            f"The note of {owner.name} was changed elsewhere after you "
            "started editing it. Replace it with your text?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def save_folder_note(self, folder_id: str, text: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        dialog = self.folder_note_windows.get(folder.folder_id)
        if not self._may_replace_note(folder, dialog):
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
                    getattr(dialog, "close_without_asking", dialog.close)()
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
            window.title_edit.textChanged.connect(self._window_view_changed)
            window.text_edit.textChanged.connect(self._window_view_changed)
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

    def _typed_notes(self) -> list[tuple]:
        """Dataset and folder notes typed in their windows and not saved
        yet: the dataset or folder, its window and the text."""
        typed = []
        for windows, find in (
            (self.metadata_windows, self.experiment.get),
            (self.folder_note_windows, self.experiment.get_folder),
        ):
            for owner_id, window in windows.items():
                owner = None if sip.isdeleted(window) else find(owner_id)
                text = window.typed_note() if owner is not None else None
                if text is not None:
                    typed.append((owner, window, text))
        return typed

    def _commit_open_notes(self, *, ask: bool = True) -> None:
        """Store the notes typed in open windows, as Save note does. One
        changed elsewhere meanwhile asks before it is replaced, or is left
        alone (``ask`` False: autosave)."""
        for owner, window, text in self._typed_notes():
            if ask or stored_note(owner) == window.loaded_note:
                window.note_saved.emit(
                    owner.item_id if isinstance(owner, ExperimentItem) else owner.folder_id, text
                )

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
        layout: bool = True,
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
        if layout:
            metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = (
                self._current_workspace_layout_state()
            )
        else:
            metadata.pop(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY, None)
            # Of the spaces only their names: not which window is in which.
            spaces = metadata.pop(WORKPLACE_SPACES_METADATA_KEY, None) or {}
            add_json(spaces.get("spaces") or [{"name": "Main"}])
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
        for owner, _window, text in self._typed_notes():
            add_json(("typed note", owner.name, text))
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

    def _empty_experiment_fingerprint(self) -> str | None:
        """What a new experiment without datasets holds besides its windows
        (folders, notes, notebooks, spaces, settings); None for another."""
        if self.project_path is not None or self.experiment.items():
            return None
        return self._digest_experiment(include_arrays=False, pool=None, layout=False)

    def _nothing_to_save(self) -> bool:
        """A new experiment nothing was done in: athina's panels opened (the
        Operations Panel does at the start) or moved are no reason to ask."""
        return (
            not self._experiment_data_dirty
            and self._new_experiment_fingerprint is not None
            and self._empty_experiment_fingerprint() == self._new_experiment_fingerprint
        )

    def _experiment_has_unsaved_changes(self) -> bool:
        """Return whether current persistable state differs from last save."""
        if self._nothing_to_save():
            return False
        if (
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
            or self._typed_notes()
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

    def _window_view_changed(self, *_args) -> None:
        """A layer, zoom, levels or colors of an image window, or the text
        of a notebook: once the title bar shows a change, the steps of a
        slider that follow cost nothing."""
        if not self.isWindowModified():
            self._schedule_modified_marker()

    def _update_modified_marker(self) -> None:
        """Show whether the experiment has unsaved changes (cheap: flags,
        else a comparison without the data values)."""
        saved = getattr(self, "_saved_experiment_light_fingerprint", None)
        modified = not self._nothing_to_save() and bool(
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
        self._new_experiment_fingerprint = self._empty_experiment_fingerprint()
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
            action = add_menu_entry(self.notebooks_menu, notebook.title)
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
                axis_ranges={axis: values for axis, values in ranges.items() if values is not None},
                axis_labels=labels,
                axis_units=units,
                # Shown mirrored along these since.
                reversed_axes=reversed_axes(item.full_stack, scaled_stack),
            )
            # The drawing and the marks stay on their pixels.
            old_xy = self._stack_xy_values(item.full_stack)
            new_xy = self._stack_xy_values(scaled_stack)
            self._drawing_to_new_axes(item.item_id, scaled_stack, old_xy, new_xy)
            item = self.experiment.update_stack(
                item.item_id,
                scaled_stack,
                update_name=False,
                whole=True,
            )
            self._windows_to_new_axes(item, old_xy, new_xy)
            self._forget_drawing_undo(item.item_id)
            # The open profiles follow when the Data Browser is refreshed.
        else:
            assert item.profile is not None
            profile = item.profile.copy(deep=True)
            axis = profile.dims[0]
            size = int(profile.sizes[axis])
            if ranges[axis] is None:  # not edited: its points stay
                values = np.asarray(profile[axis].values)
            else:
                # One point: its start.
                values = np.linspace(*ranges[axis], size, dtype=np.float64)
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
                    x_unit=self._profile_x_unit(profile),
                )
            self._refresh_added_curves(item)
            self._refresh_data_editor(item)
            self._refresh_profile_overviews({item.item_id})
        self._refresh_browser(select_id=item.item_id)
        notes = "".join(map(self._unlike_curves_note, self._graphs_with_curves_of(item.item_id)))
        self.statusBar().showMessage(f"Updated scaling for {item.name}{notes}")

    def _drawing_to_new_axes(self, item_id: str, stack: ImageStack, old_xy, new_xy) -> None:
        """The x and y values of an image change from ``old_xy`` to
        ``new_xy`` (same pixels): the drawing and the marks in ``stack``'s
        metadata, and its saved profiles' geometry, stay on their pixels."""
        moved = rescaled_drawing(
            stack.data_array.attrs,
            old_xy,
            new_xy,
            mark_units(stack.axis_units("x"), stack.axis_units("y")),
        )
        if moved is not None:
            stack.data_array.attrs = moved
        self._rescale_saved_geometry(
            item_id,
            old_xy,
            new_xy,
            {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
        )

    def _windows_to_new_axes(self, item: ExperimentItem, old_xy, new_xy) -> None:
        """After _drawing_to_new_axes, with the new stack stored: every
        window of the image shows it, with what it holds on the same pixels."""
        windows = self._stack_displays_for_item(item.item_id)
        zoomed = [window.viewer.zoomed_area() for window in windows]
        self._refresh_views_of_item(item)  # every window of the image
        for window, area in zip(windows, zoomed):
            window.rescale_measurement(old_xy, new_xy)  # Measure too
            window.rescale_own_drawing(old_xy, new_xy)  # a second window's
            window.rescale_selections(old_xy, new_xy, area)
        self._rescale_xps_scale(item.item_id, old_xy, new_xy)

    def _forget_drawing_undo(self, item_id: str) -> None:
        """The pixels or layers of an image moved: no drawing undo step of
        its windows crosses that (it would bring an object back at the old
        place), as when the drawing shown changes."""
        for window in self._stack_displays_for_item(item_id):
            window.viewer.drawing_layer.forget_undo()

    def _drawing_lost_its_place(self, item_id: str, attrs: dict | None) -> None:
        """The pixels of an image move (turned, axes swapped, rows taken
        out): text, shapes and marks would stay at their old places while
        their features move. Of the drawing in ``attrs`` (the new image's)
        and of the windows that draw apart, only the scale bars and color
        wheels stay; a backup keeps the rest."""
        if attrs is not None:
            keep_drawing_keys(attrs)
        self._forget_drawing_undo(item_id)
        for window in self._stack_displays_for_item(item_id):
            if window.own_drawing is not None:
                window.use_own_drawing(
                    [
                        record
                        for record in window.own_drawing
                        if record.get("kind") in DRAWING_KEY_KINDS
                    ]
                )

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

    def _create_backup(self, item_id: str) -> ExperimentItem:
        """The ``_undo`` backup of a dataset, with the drawing of each of its
        windows that draws apart (by display id): the backup's data keep
        only the image's own, and Restore gives both back when the pixels
        moved since."""
        backup = self.experiment.create_backup(item_id)
        self._backup_window_state[backup.item_id] = {
            "drawings": {
                self._display_key_for_window(window): window.drawing_records()
                for window in self._stack_displays_for_item(item_id)
                if window.own_drawing is not None
            }
        }
        return backup

    def _keep_view_for_restore(self, item: ExperimentItem) -> None:
        """Remove chunks and Swap z ↔ t show the same image at another chunk
        and layer: Restore from backup shows the chunk and layers shown
        before the first of them since the backup."""
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            return
        self._backup_window_state.setdefault(backup.item_id, {}).setdefault(
            "view",
            (
                item.current_chunk,
                {
                    self._display_key_for_window(window): window.current_index
                    for window in self._stack_displays_for_item(item.item_id)
                },
            ),
        )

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
            backup = self._create_backup(item.item_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot create backup", str(exc))
            return
        self._refresh_browser(select_id=backup.item_id)
        if self.active_window_id == item.item_id:
            _item, display = self._target_for_id(item.item_id)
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
        # Set scaling since the backup, and nothing else that moved pixels:
        # what is placed on the image goes back to the old axes, as the
        # console's Undo of SetScale does.
        before = source.full_stack
        then = operation_names(backup.full_stack)
        now = operation_names(before)
        rescaled_only = now[: len(then)] == then and set(now[len(then) :]) <= (
            VALUES_ONLY_OPERATIONS | {"set_dataset_scaling"}
        )
        try:
            source, backup = self.experiment.restore_from_backup(
                selected.item_id
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot restore backup", str(exc))
            return
        change = image_axes_change(before, source.full_stack) if rescaled_only else None
        kept = self._backup_window_state.pop(backup.item_id, {})
        drawing_kept = getattr(self.experiment, "restored_drawing_kept", True)
        if not drawing_kept:
            # The image's own drawing is the backup's; a window that draws
            # apart kept what was drawn on the moved pixels.
            self._drawing_lost_its_place(source.item_id, None)
        # Every window of the backup, which is gone: a second one stayed open.
        self._close_tool_windows_for_item(backup.item_id)
        for backup_window in self._stack_displays_for_item(backup.item_id):
            backup_window.close()
        if "view" in kept and source.is_4d:
            # The chunk and layers shown before Remove chunks or Swap z ↔ t
            # moved them to keep the image on screen.
            chunk, layers = kept["view"]
            if chunk < source.full_stack.n_chunks:
                source.chunk_index = chunk
            for window in self._stack_displays_for_item(source.item_id):
                layer = layers.get(self._display_key_for_window(window))
                if layer is not None and layer < source.stack.n_images:
                    window.current_index = layer
        if change is not None and change[1] is not None:
            old_xy, new_xy = change
            stack = source.full_stack
            self._rescale_saved_geometry(
                source.item_id,
                old_xy,
                new_xy,
                {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
            )
            self._windows_to_new_axes(source, old_xy, new_xy)
        else:
            self._show_stack_in_windows(source)
        if not drawing_kept:
            # A window that drew apart at the backup gets its drawing of
            # then back, as the image does (on the backup's axes already).
            drawings = kept.get("drawings", {})
            for window in self._stack_displays_for_item(source.item_id):
                records = drawings.get(self._display_key_for_window(window))
                if records is not None and window.own_drawing is not None:
                    window.use_own_drawing(records)
        for display in self._stack_displays_for_item(source.item_id):
            display.set_frame(display.current_index)
            # Locked levels stay, as after the operation it undoes.
            display._update_visible_contrast()
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
        _item, display = self._target_for_id(source.item_id)
        self._manual_drift_states.pop(source.item_id, None)
        self._refresh_browser(select_id=source.item_id)
        if self.active_window_id == source.item_id and display is not None:
            self.processing.set_active_target(
                source,
                display.current_index,
                backup_available=False,
            )
            # "Undo rotation" stayed on the button, which then turned again.
            self.processing.set_metadata_rotation_applied(False)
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
        self.make_experiment_copies([item_id])

    def make_experiment_copies(self, item_ids: list[str]) -> None:
        """Data Browser > Duplicate (⌘D) or Make a copy: an independent copy
        of each dataset, beside it; the copies are selected after. Backups
        are left out (a backup can only restore its source)."""
        copies: list[ExperimentItem] = []
        refused: list[str] = []
        for item_id in item_ids:
            try:
                copied = self.experiment.make_copy(str(item_id))
            except (KeyError, ValueError) as exc:
                refused.append(str(exc))
                continue
            # A copy of a saved profile does not mark the image a second
            # time over the original's mark: its On image starts off.
            resolved = self._analysis_annotation(copied)
            if resolved is not None and resolved[1].get("shown", False):
                metadata, annotation = resolved
                annotation["shown"] = False
                self._store_analysis_metadata(copied, metadata)
            copies.append(copied)
        if not copies:
            if refused:
                QMessageBox.warning(self, "Cannot make copy", refused[0])
            return
        self._mark_experiment_dirty("make_copy")
        self._refresh_browser(select_id=copies[-1].item_id)
        self.workspace.select_datasets([copied.item_id for copied in copies])
        message = (
            f"Created independent copy {copies[0].name}."
            if len(copies) == 1
            else f"Created {len(copies)} independent copies."
        )
        if refused:
            message = message[:-1] + f"; {len(refused)} left out: {refused[0]}"
        self.statusBar().showMessage(message)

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
        context = self._active_context(complex_ok=True)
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
        context = self._active_context(complex_ok=True)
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

        QApplication.setOverrideCursor(wait_cursor())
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
        context = self._active_context(complex_ok=True)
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
        if self._alignment_running and item.item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before averaging and "
                "deleting this stack.",
            )
            return
        backup = self.experiment.backup_for(item.item_id)
        edits = (
            f"\n\nEdit data holds changes to '{item.name}' that are not applied: "
            "the average is made without them, and they are dropped."
            if self._has_unapplied_edits(item)
            else ""
        )
        answer = QMessageBox.question(
            self,
            "Average and delete stack",
            (
                f"Average '{item.name}', save the result in the same folder, "
                "then delete the stack"
                f"{' and its backup' if backup is not None else ''}?{edits}"
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        assert item.stack is not None
        labels = layer_labels(item.stack, source_name=item.name)
        try:
            result = self._per_chunk(
                item,
                lambda stack: average_stack(stack),
                all_chunks=True,
                source_goes=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Average and delete stack", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "average_delete_stack",
            function_name="average_stack",
            source_layers=list(range(item.stack.n_images)),
            source_layer_names=labels,
            deleted_source=True,
            deleted_backup=backup is not None,
            **circular_mean_record(item.stack),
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
            self._close_tool_windows_for_item(source_id)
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
            "Grayscale to RGB false color",
            "Color map (display/export only):",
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
                "Cannot apply color map",
                f"The color map '{selected}' is not available.",
            )
            return
        display.viewer.hist.gradient.showTicks(False)
        self.statusBar().showMessage(
            f"Applied {selected} false color; numerical data is unchanged."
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
        try:
            result = self._per_chunk(
                item,
                lambda stack: average_stack(stack),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Average stack", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "average_stack",
            source_layers=list(range(item.stack.n_images)),
            source_layer_names=labels,
            **circular_mean_record(item.stack),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_avg",
            kind="average",
        )
        self.statusBar().showMessage(
            f"Averaged {item.stack.n_images} layer(s) as {saved.name}{self._angles_note(item.stack)}."
        )

    @staticmethod
    def _angles_note(stack: ImageStack) -> str:
        """What a status message says of an average of a map of angles."""
        period = period_text(stack)
        return f"; a map of angles: circular means over {period}" if period else ""

    def flip_active_stack(self) -> None:
        context = self._active_context(complex_ok=True)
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
        try:
            # The chunks share one z axis, and the names of the layers: every
            # chunk is turned over, or the others' layers would be mislabelled.
            result = self._per_chunk(
                item,
                lambda stack: reverse_stack(stack, source_name=item.name),
                in_place=True,
                all_chunks=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Flip stack", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "flip_stack",
            function_name="reverse_stack",
            source_layers=list(range(item.stack.n_images)),
            result_layers=list(range(item.stack.n_images - 1, -1, -1)),
        )
        self._replace_active_processed_stack(
            item, display, result, layers=list(range(item.stack.n_images - 1, -1, -1))
        )
        self.statusBar().showMessage(
            f"Reversed the layer order of {'every chunk of ' if item.is_4d else ''}{item.name}."
        )

    def rotate_active_axes(self) -> None:
        context = self._active_context(complex_ok=True)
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
        try:
            # Every chunk: they share the axes.
            result = self._per_chunk(
                item,
                lambda stack: rotate_axes(stack, permutation),
                in_place=True,
                all_chunks=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Rotate axes", str(exc))
            return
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
        # The drawing stays as it is: no backup is made here that would keep
        # it, and the same rotation again puts it back on its features.
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Rotated axes of {item.name} to {permutation}."
        )

    def rotate_active_image_from_metadata(self) -> None:
        context = self._active_context(complex_ok=True)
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

        frame = image_frame(item.stack)
        to_lab = False
        try:
            # Nothing to ask without one, or when the chunks of 4D data differ.
            fov_rotation = fov_rotation_from_metadata(item.full_stack)
            # What would be left to the lab after the command: nothing, for
            # an image that lies as the camera took it.
            left = None if frame is None else turn_to_lab(frame.then(fov_rotation, flip_y=True), fov_rotation)
            to_lab = left is not None and not left[1] and abs(left[0]) < NEGLIGIBLE_TURN
            if not to_lab and not self._turn_again(item, left):
                return
            result = self._per_chunk(item, rotate, in_place=True, all_chunks=True)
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
            turned_as_seen=True,
            metadata_key="FoVRot / FOV Rotation",
            metadata_rotation_degrees=metadata_rotation,
            applied_rotation_degrees=applied_rotation,
            vertical_flip=True,
            interpolation=interpolation_for(item.stack),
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
        # Drawn on the image as it lay (see _overwrite_with_rotation).
        self._drawing_lost_its_place(item.item_id, result.data_array.attrs)
        self._replace_active_processed_stack(item, display, result)
        angles = " (a map of angles: each pixel its nearest pixel's angle)" if is_angle_map(item.stack) else ""
        self.statusBar().showMessage(
            f"Turned {item.name} {'to the lab' if to_lab else 'by its FoVRot'}: vertical axis "
            f"flipped, then turned {metadata_rotation:g}° counter-clockwise{angles}."
        )

    def _turn_again(self, item: ExperimentItem, left: tuple[float, bool] | None) -> bool:
        """Ask before Rotate by FoVRot turns an image that does not lie as
        the camera took it, so that it would not end in the lab: ``left`` is
        what would be left to it (turn_to_lab), None when the history does
        not say how the image lies."""
        if left is None:
            what, then = f"The history of {item.name} does not say how its images lie.", ""
        elif left[1]:
            # It is on the lab's side now (a stack Fit XMLD map turned, its
            # maps) and would go back to the camera's.
            what, then = f"{item.name} was turned already.", " An image that is in the lab would leave it."
            now = turn_left(item.stack)
            if now is not None and now[0]:  # flipped only
                what = (
                    f"{item.name} was flipped already: only a turn by {round(now[0], 2) + 0.0:g}° is left "
                    "to the lab (Image > Rotate Image…)."
                )
                then = " This one would flip it back."
        else:
            missed = f"{round(abs(left[0]), 2) + 0.0:g}"
            what, then = f"{item.name} was rotated before.", f" This one would miss the lab by {missed}°."
        answer = QMessageBox.question(
            self,
            "Turned already",
            f"{what}\n\nRotate by FoVRot is for images as the camera took them."
            f"{then} Turn it anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _active_measurement_window(self) -> StackDisplayWindow | None:
        context = self._active_context(complex_ok=True)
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

    def _measure_on_plane(self) -> bool:
        """Whether the Measure controls are the plane profile's (it was used
        after the images), not the front image window's."""
        return (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        )

    def _sync_measurement_panel(self) -> None:
        """Each window keeps its Measure cursors and settings; the panel
        shows those of the one in front."""
        mode = None
        if self._measure_on_plane():
            window = self.line_slice_window
            if window.distance_measurement_active():
                mode = "distance"
        else:
            _item, window = self._target_for_id(self.active_window_id)
            if not isinstance(window, StackDisplayWindow):
                self.processing.show_measurement_state(None, False, False)
                return
            if window.viewer.measurement_targets[0].isVisible():
                mode = window._measurement_mode
        self.processing.show_measurement_state(
            mode, window._measurement_reciprocal, window._measurement_two_pi
        )

    def start_active_measurement(self, mode: str) -> None:
        display = self._active_measurement_window()
        if display is None:
            self._sync_measurement_panel()  # the button is not on after all
            return
        report = display.measurement_report
        if str(mode).casefold() == "distance" and self._measure_on_plane():
            # The plane profile's values are shown in the image's report.
            if self._plane_measurement_report is not report:
                self._stop_plane_measurement()
            display.stop_measurement()
            self._plane_measurement_report = report
            self.line_slice_window.start_distance_measurement()
            if not report.isVisible():
                report.show()
                report.raise_()
        else:
            if self._plane_measurement_report is report:
                self._stop_plane_measurement(hide_report=False)
            display.start_measurement(mode)
            self._last_measurement_surface = "image"
        self._sync_measurement_panel()

    def _stop_plane_measurement(self, *, hide_report: bool = True) -> None:
        report, self._plane_measurement_report = self._plane_measurement_report, None
        if self.line_slice_window is not None:
            self.line_slice_window.stop_distance_measurement()
        if report is not None and hide_report:
            report.hide()

    def stop_active_measurement(self) -> None:
        display = self._active_stack_display_window
        if self._measure_on_plane():
            self._stop_plane_measurement()
        elif display is not None:
            display.stop_measurement()
            if display.measurement_report is not self._plane_measurement_report:
                display.measurement_report.hide()
        self._sync_measurement_panel()

    def _measurement_report_closed(self, window: StackDisplayWindow) -> None:
        if window.measurement_report is self._plane_measurement_report:
            self._stop_plane_measurement(hide_report=False)
        self._sync_measurement_panel()

    def _ask_measurement_distance(self, between: str, current: float) -> float | None:
        """Set scale…: the distance between two cursors (None: cancelled),
        with the decimals a small one needs (axes in m)."""
        current = max(float(current), 1e-12)
        value, accepted = QInputDialog.getDouble(
            self,
            "Set measurement scale",
            f"Distance between the two main {between}:",
            current,
            1e-12,
            1e300,
            length_decimals(current),
        )
        return float(value) if accepted else None

    def set_active_measurement_scale(self) -> None:
        if self._measure_on_plane():
            window, between = self.line_slice_window, "cursors"
            current = window.distance_measurement_values()["raw_distance"]
        else:
            window, between = self._active_measurement_window(), "crosshairs"
            if window is None:
                return
            window.start_measurement(window._measurement_mode)
            current = window.measurement_values()["raw_distance"]
        value = self._ask_measurement_distance(between, current)
        if value is None:
            return
        try:
            window.set_measurement_scale(value)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot set scale", str(exc))

    def set_active_measurement_reciprocal(self, enabled: bool) -> None:
        self._set_active_measurement_space(enabled, self.processing.chk_inverse_two_pi.isChecked())

    def set_active_measurement_two_pi(self, enabled: bool) -> None:
        self._set_active_measurement_space(
            self.processing.chk_reciprocal_measurement.isChecked(), enabled
        )

    def _set_active_measurement_space(self, reciprocal: bool, two_pi: bool) -> None:
        window = (
            self.line_slice_window
            if self._measure_on_plane()
            else self._active_measurement_window()
        )
        if window is not None:
            window.set_measurement_reciprocal(reciprocal, two_pi=two_pi)

    def mark_active_measurement(self, mode: str) -> None:
        if self._measure_on_plane():
            self.notify("Marks are kept on images, not on a plane profile.")
            return
        display = self._active_measurement_window()
        if display is None:
            return
        # Only what its cursors show: hidden ones stand anywhere.
        first, _second, corner = display.viewer.measurement_targets
        angle = str(mode).casefold() == "angle"
        if not first.isVisible() or (angle and not corner.isVisible()):
            what, button = ("angle", "Angle") if angle else ("distance", "Distance")
            self.notify(f"No {what} is measured on this image: press {button} first.")
            return
        display.save_measurement_mark(mode)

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

    def _save_image_measurement(self, item_id: str, record, window=None) -> None:
        """A mark was made (the drawing already saved it: with the image,
        or with a window that draws apart)."""
        item = self.experiment.get(str(item_id))
        if item is None or not isinstance(record, dict):
            return
        kind = record.get("type", "measurement")
        if window is not None and not window.shows_image_drawing:
            self.statusBar().showMessage(
                f"Saved {kind} marking in this window's own drawing of {item.name}."
            )
            return
        self.statusBar().showMessage(f"Saved {kind} marking in {item.name} metadata.")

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

    @staticmethod
    def _stack_xy_values(stack: ImageStack) -> tuple[np.ndarray, np.ndarray]:
        coords = stack.data_array.coords
        return np.asarray(coords["x"].values), np.asarray(coords["y"].values)

    def bin_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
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
        period = angle_period(item.stack)  # a map of angles: circular means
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
            # Layers, rows and columns binned (of each chunk: a 4D result
            # has the chunks first).
            trimmed_shape=tuple(
                target_shape[-3:][index] * factors[index]
                for index in range(3)
            ),
            **({"mean": "circular", "angle_period": period} if period is not None else {}),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_px",
            kind="binned image",
        )
        angles = (
            f"; a map of angles: circular means over {period_text(item.stack)}"
            if period is not None
            else ""
        )
        self.statusBar().showMessage(
            f"Binned {item.name} as {saved.name} ({target_shape}{angles})."
        )

    def resample_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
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
            interpolation=interpolation_for(item.stack, method),
            # The method chosen (a map of angles gets nearest pixels):
            # Repeat Processing repeats it on other datasets.
            requested_interpolation=method,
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
        angles = "; a map of angles: nearest pixels" if is_angle_map(item.stack) else ""
        self.statusBar().showMessage(
            f"Resampled {item.name} as {saved.name} ({target_shape}{angles})."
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
        context = self._active_context(complex_ok=True)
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
        # Read here: the chunks may run in a worker thread.
        reference_for, every_chunk = self._partner_chunks(reference, item)
        try:
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_image(stack, reference_for(stack)),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by image", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "normalise_by_image",
            function_name="normalize_stack_by_image",
            reference={
                **source_metadata(
                    reference,
                    data_browser_path=self.experiment.item_path(
                        reference.item_id
                    ),
                ),
                **self._chunks_used(reference, every_chunk),
            },
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_img",
            kind="normalised image stack",
            # With the result selected the next image was divided by it.
            select_id=reference.item_id,
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} as {saved.name}."
        )

    def _line_normalization_values(
        self,
        reference: ExperimentItem,
        stack: ImageStack,
    ) -> np.ndarray:
        """The reference's values, one for each layer of ``stack``."""
        if reference.profile is not None:
            values = self._profile_values(reference)
            axis = reference.profile.coords.get(reference.profile.dims[0])
        elif reference.stack is not None:
            # Of complex data the part its window shows, as of a curve.
            line = self._values_stack(reference).data_array.squeeze()
            if line.ndim != 1:
                raise ValueError(
                    "Line normalization reference must be a saved profile "
                    "or an image dataset that squeezes to one dimension."
                )
            values = np.asarray(line.values, dtype=np.float64)
            axis = line.coords[line.dims[0]]
        else:
            raise ValueError("The selected reference has no numeric data.")
        if axis is not None and scanned_oppositely(
            axis.values, axis.attrs.get("units", ""), stack.z_coords, stack.axis_units("z")
        ):
            return values[::-1]
        return values

    def normalize_active_stack_by_line(self) -> None:
        context = self._active_context(complex_ok=True)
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
            values = self._line_normalization_values(reference, item.stack)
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
        part = self._shown_part(reference) or self._profile_part(reference)
        if part is not None:
            reference_metadata["complex_part"] = part.record()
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
            # As after Normalise by image.
            select_id=reference.item_id,
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} as {saved.name}."
        )

    def normalize_active_stack_by_stack(self) -> None:
        """Igor athina "Stack with stack": divide the active stack by the
        stack selected in the Data Browser, layer by layer, by one of its
        layers, or by the average of a range of its layers."""
        title = "Normalise by stack"
        context = self._active_context(complex_ok=True)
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
        # Read here: the chunks may run in a worker thread.
        reference_for, every_chunk = self._partner_chunks(reference, item)
        try:
            layers = parse_reference_layers(text, reference.stack.n_images)
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_stack(
                    stack, reference_for(stack), layers=layers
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
            reference={
                **source_metadata(
                    reference,
                    data_browser_path=self.experiment.item_path(
                        reference.item_id
                    ),
                ),
                **self._chunks_used(reference, every_chunk),
            },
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
        about zero. Complex data: the part the window shows, into a new
        dataset."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._shown_part(item, display) is not None:
            # The shifts as for real data (none were recorded): filled in
            # while the part runs, recorded after it.
            part_shifts: list = []
            part_unfitted: list = []
            # As below: by chunk index (the shown chunk runs first), one
            # chunk's as a flat list.
            every = item.is_4d and item.all_chunks
            part_by_chunk: dict[int, tuple[list, list]] = {}

            def centre_part(stack: ImageStack) -> ImageStack:
                result, layer_shifts, failed = centre_stack_histograms(stack)
                info = stack.chunk_info
                part_by_chunk[info.index if info is not None else 0] = (
                    list(layer_shifts), list(failed)
                )
                order = sorted(part_by_chunk)
                part_shifts[:] = (
                    [part_by_chunk[i][0] for i in order] if every else list(layer_shifts)
                )
                part_unfitted[:] = (
                    [part_by_chunk[i][1] for i in order] if every else list(failed)
                )
                return result

            self._run_on_shown_part(
                item, display,
                centre_part,
                title="Centre histogram", suffix="centred", kind="processed",
                record="centre_histogram",
                details={
                    "function_name": "centre_stack_histograms",
                    "method": "subtract the centre of a Gaussian fitted to a 256-bin "
                    "histogram of each layer",
                    "shifts": part_shifts,
                    "unfitted_layers": part_unfitted,
                },
            )
            return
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
        # Complex data: the part the window shows, into a new dataset.
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = BackgroundRemovalDialog(
            self._values_stack(item, display),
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

        layer = display.current_index  # read here: the chunks may run in a worker thread
        empty = EmptyLayers(item.full_stack.n_chunks if item.all_chunks else 1)

        def run(stack: ImageStack) -> ImageStack:
            return empty.run(
                remove_background,
                stack,
                method=method,
                order=order,
                line_points=line_points,
                apply_all_layers=apply_all,
                current_index=layer,
                fit_roi=fit_roi_pixel,
            )

        details = {
            "method": method,
            "polynomial_order": order,
            "apply_to": (
                "all_layers" if apply_all else "current_layer"
            ),
            "current_layer": int(layer),
        }
        if line_details is not None:
            details["line_roi"] = line_details
        if fit_roi_pixel is not None and fit_roi_physical is not None:
            details["fit_roi"] = rectangular_roi_metadata(
                item,
                fit_roi_physical,
                fit_roi_pixel,
            )
        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Remove background", suffix="bgr",
                kind="processed", record="remove_background",
                details={"function_name": "remove_background", **details},
                note=empty.note,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True)
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot remove background",
                str(exc),
            )
            return
        if not self._ensure_processing_backup(item, display):
            return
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
                with signals_blocked(self.processing.chk_line_roi):
                    self.processing.chk_line_roi.setChecked(False)
        self.statusBar().showMessage(
            f"Removed background from {item.name}{empty.note()}{self._backup_note(item)}."
        )

    def flatten_active_background(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = FlattenBackgroundDialog(self._values_stack(item, display), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        size = dialog.array_size()
        passes = dialog.pass_count()
        method = dialog.flattening_method()
        kind = dialog.flattening_kind()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack) -> ImageStack:
            return remove_background_by_flattening(
                stack,
                size=size,
                passes=passes,
                method=method,
                apply_all_layers=apply_all,
                current_index=layer,
                kind=kind,
            )

        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Flatten background",
                suffix="flat", kind="processed",
                record="remove_background_by_flattening",
                details={
                    "function_name": "remove_background_by_flattening",
                    "method": method,
                    "kind": kind,
                    "array_size": size,
                    "passes": passes,
                    "apply_to": "all_layers" if apply_all else "current_layer",
                    "current_layer": int(layer),
                },
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True)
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
            kind=kind,
            array_size=size,
            passes=passes,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Flattened background in {item.name}"
            f"{' (divided by it)' if kind == 'multiplicative' else ''}{self._backup_note(item)}."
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
        if item is not None and self._refuse_complex([item], "Spectral PCA"):
            return
        if item is None or item.stack.n_images < 2:
            QMessageBox.information(
                self,
                "Select a spectral stack",
                "Click an image window, or select a dataset in the Data "
                "Browser, holding a stack with at least two layers.",
            )
            return
        _item, display = self._target_for_id(item.item_id)
        mask = geometry = None
        if display is not None:
            geometry = display.viewer.selection_geometry()
            if geometry is not None and geometry.get("type") != "line":
                mask = display.viewer.selection_mask()
        metadata = source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
        metadata["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        metadata.update(image_frame_record(item.stack))
        if item.is_4d:
            # The chunk analysed, as every other analysis records it.
            metadata["chunks"] = [int(item.current_chunk)]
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
        if item is not None and self._refuse_complex([item], "Robust PCA background"):
            return
        if item is None:
            QMessageBox.information(
                self,
                "Select an image stack",
                "Click an image window, or select an image stack in the Data "
                "Browser, first.",
            )
            return
        _item, display = self._target_for_id(item.item_id)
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
        if item.is_4d:
            # The chunk analysed (the window keeps it), not the one shown at Save.
            chunk = [int(item.current_chunk)]
            window.save_requested.connect(
                lambda source_id, result_type, result, parameters, chunk=chunk: (
                    self._save_pca_background_result(
                        source_id,
                        result_type,
                        result,
                        {**parameters, "chunks": chunk}
                        if isinstance(parameters, dict)
                        else parameters,
                    )
                )
            )
        else:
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
        if source is None:
            self._say_dataset_gone("PCA background")
            return
        if (
            source.stack is None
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
        _item, display = self._target_for_id(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        # Complex data: the part its window shows.
        window = ParticleAnalysisWindow(
            item.item_id,
            self._values_stack(item, display),
            initial_layer=initial_layer,
            parent=self,
        )
        # The part of complex data analysed, for the result's name.
        source_name = self._part_name(item, display)
        part_details = self._part_details(item, display)
        if item.is_4d:
            # The chunk analysed (the window keeps it): the one shown at
            # Save was recorded.
            part_details = {**(part_details or {}), "chunks": [int(item.current_chunk)]}
        window.save_requested.connect(
            lambda source_id, result, metadata, name=source_name, details=part_details: (
                self._save_particle_analysis(
                    source_id, result, metadata, source_name=name, details=details
                )
            )
        )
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
        *,
        source_name: str | None = None,
        details: dict | None = None,
    ) -> None:
        """Save a particle label map and calibrated table with provenance
        (``source_name``: the source's name, with the part of complex data
        analysed)."""
        source = self.experiment.get(str(source_id))
        if source is None:
            self._say_dataset_gone("Particle analysis")
            return
        if (
            source.stack is None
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
            **(details or {}),
        )
        saved = self.experiment.add_stack(
            result,
            name=f"{source_name or source.name}_particles",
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
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ImageFilterDialog(self._values_stack(item, display), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.filter_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        sigma = dialog.sigma()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack) -> ImageStack:
            return apply_image_filter(
                stack,
                method=method,
                size=size,
                passes=passes,
                sigma=sigma,
                apply_all_layers=apply_all,
                current_index=layer,
            )

        details = {
            "function_name": "apply_image_filter",
            "method": method,
            "matrix_size": size,
            "passes": passes,
            **({"sigma": sigma} if method in {"bilateral", "unsharp"} else {}),
            "apply_to": "all_layers" if apply_all else "current_layer",
            "current_layer": int(layer),
        }
        if (
            method not in LINEAR_IMAGE_FILTERS
            and self._shown_part(item, display) is not None
        ):
            # Median and bilateral need real values; the linear filters
            # work on complex values (both parts) in place.
            self._run_on_shown_part(
                item, display, run, title=f"{method.capitalize()} filter",
                suffix=method, kind="filtered", record="apply_image_filter",
                details=details,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True)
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
            # Only the filters that sigma sets: the Gaussian's width
            # follows from the matrix size.
            **({"sigma": sigma} if method in {"bilateral", "unsharp"} else {}),
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
            **(circular_mean_record(item.stack) if method in AVERAGING_IMAGE_FILTERS else {}),
        )
        angles = self._angles_note(item.stack) if method in AVERAGING_IMAGE_FILTERS else ""
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} filter to {item.name}{angles}{self._backup_note(item)}."
        )

    def threshold_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ThresholdDialog(self._values_stack(item, display), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.threshold_method()
        threshold = dialog.threshold_value()
        polarity = dialog.polarity()
        output = dialog.output_mode()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread
        empty = EmptyLayers(item.full_stack.n_chunks if item.all_chunks else 1)

        def run(stack: ImageStack) -> ImageStack:
            return empty.run(
                threshold_image_stack,
                stack,
                method=method,
                threshold=threshold,
                polarity=polarity,
                output=output,
                apply_all_layers=apply_all,
                current_index=layer,
            )

        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Threshold", suffix="threshold",
                kind="threshold", record="threshold_image",
                details={
                    "function_name": "threshold_image_stack",
                    "method": method,
                    # The Manual field only for Manual (greyed out, it was
                    # recorded as the threshold of Otsu, Mean, Median).
                    **({"threshold": threshold} if method == "manual" else {}),
                    "polarity": polarity,
                    "output": output,
                    "apply_to": "all_layers" if apply_all else "current_layer",
                    "current_layer": int(layer),
                },
                note=empty.note,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True)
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
            **({"threshold": threshold} if method == "manual" else {}),
            polarity=polarity,
            output=output,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} threshold to {item.name}{empty.note()}{self._backup_note(item)}."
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
        if self._refuse_complex([item], "FFT filtering"):
            return
        _item, display = self._target_for_id(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        window = FFTFilterWindow(
            item.item_id,
            item.stack,
            initial_layer=initial_layer,
            parent=self,
        )
        if item.is_4d:
            # The chunk filtered (the window keeps it), not the one shown at Save.
            chunk = [int(item.current_chunk)]
            window.save_requested.connect(
                lambda source_id, result, details, chunk=chunk: self._save_fft_filtered_image(
                    source_id, result, {**details, "chunks": chunk} if isinstance(details, dict) else details
                )
            )
        else:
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
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._refuse_preview(item, "Rotate image"):
            return
        existing = self.image_rotation_windows.get(item.item_id)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        try:
            rotated_shape(item.stack, 0.0)
        except ValueError as exc:  # an axis that is not evenly spaced
            QMessageBox.warning(self, "Cannot rotate image", str(exc))
            return
        levels = colormap = None
        try:
            levels = tuple(float(v) for v in display.viewer.hist.getLevels())
            colormap = gradient_colormap(display.viewer.hist.gradient)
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
                all_chunks=True if in_place else None,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rotate image", str(exc))
            return None
        self._record_image_operation(
            result,
            item,
            "rotate_image",
            function_name="rotate_stack",
            turned_as_seen=True,
            angle_degrees_counterclockwise=float(angle),
            vertical_flip=bool(flip_y),
            interpolation=interpolation_for(item.stack),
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
        # Text, shapes and marks were drawn on the image as it lay: they would
        # stay at their old places while their features move (the backup
        # keeps them; color wheels and scale bars turn or stay).
        self._drawing_lost_its_place(item.item_id, result.data_array.attrs)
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
        if source is None:
            self._say_dataset_gone("FFT filter")
            return
        if (
            source.stack is None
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
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = EdgeDetectionDialog(self._values_stack(item, display), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.edge_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        low, high = dialog.thresholds()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack) -> ImageStack:
            return detect_image_edges(
                stack,
                method=method,
                size=size,
                passes=passes,
                threshold_low=low,
                threshold_high=high,
                apply_all_layers=apply_all,
                current_index=layer,
            )

        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Edge detection", suffix="edges",
                kind="edges", record="detect_image_edges",
                details={
                    "function_name": "detect_image_edges",
                    "method": method,
                    "matrix_size": size,
                    "passes": passes,
                    # Canny's thresholds for Canny only.
                    **({"thresholds": {"low": low, "high": high}} if method == "canny" else {}),
                    "apply_to": "all_layers" if apply_all else "current_layer",
                    "current_layer": int(layer),
                },
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True)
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
            **({"thresholds": {"low": low, "high": high}} if method == "canny" else {}),
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} edge detection to {item.name}{self._backup_note(item)}."
        )

    def insert_selected_images(self) -> None:
        self._add_selected_images_to_active(append=False)

    def append_selected_images(self) -> None:
        self._add_selected_images_to_active(append=True)

    def _add_selected_images_to_active(self, *, append: bool) -> None:
        context = self._active_context(complex_ok=True)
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
            lie = image_frame_record(candidate.stack)
            added_sources.extend({**source, **lie} for source in sources)
        # The stack's own metadata of its images goes with the insertion.
        lie = image_frame_record(target.stack)
        target_sources = [{**lie, **source} for source in target_sources]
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
        other = next(
            (candidate for candidate in selected if loses_z_values(target.stack, candidate.stack)),
            None,
        )
        if other is not None:
            verb = "Append" if append else "Insert"
            ends = dict.fromkeys(f"{target.stack.z_coords[end]:.6g}" for end in (0, -1))
            answer = QMessageBox.question(
                self,
                verb,
                f"The z axis of {other.name} is “{other.stack.axis_label('z')}”, "
                f"that of {target.name} “{target.stack.axis_label('z')}”, {' to '.join(ends)}. "
                f"All layers would be numbered 0, 1, 2, …, and the z values of "
                f"{target.name} would be lost.\n\n{verb} anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        operation = "append_images" if append else "insert_images"
        remember_raw_files(result, [target, *selected])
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
            # The chunk each 4D dataset gave (its layer names did not say).
            **(
                {"inserted_chunks": {
                    candidate.item_id: int(candidate.current_chunk)
                    for candidate in selected if candidate.is_4d
                }}
                if any(candidate.is_4d for candidate in selected)
                else {}
            ),
            # How all the images lie now, or that they do not lie alike.
            **image_frame_record(target.stack, *additions),
        )
        layers = list(range(target.stack.n_images))
        layers[insertion_index:insertion_index] = [-1] * (
            result.n_images - target.stack.n_images
        )
        self._replace_active_processed_stack(target, display, result, layers=layers)
        self.statusBar().showMessage(
            f"{'Appended' if append else 'Inserted'} "
            f"{len(added_labels)} layer(s) in {target.name}."
        )

    def unpack_active_stack_to_sources(self) -> None:
        # Complex stacks too: each source takes its layers as they are, and a
        # real source given complex layers becomes complex (Igor athina's
        # UnpackLayersToSources duplicates the layer over the source).
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        stack_item, _ = context
        assert stack_item.stack is not None
        try:
            assignments = self._validated_unpack_assignments(stack_item)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot unpack to source", str(exc))
            return
        turning_complex = [
            target.name
            for target_id in assignments
            if (target := self.experiment.get(target_id)) is not None
            and complex_data.is_complex(stack_item.stack.data)
            and not complex_data.is_complex(target.stack.data)
        ]
        complex_note = (
            f"\n\n{len(turning_complex)} source(s) hold real values and become "
            "complex, as the stack's layers are."
            if turning_complex
            else ""
        )
        # Which ones, with their folders: a name can be there twice.
        paths = [self.experiment.item_path(target_id) for target_id in assignments]
        if len(paths) > 8:
            paths[8:] = [f"and {len(paths) - 8} more"]
        overwritten = "\n".join(paths)
        answer = QMessageBox.question(
            self,
            "Unpack to source",
            (
                f"Overwrite {len(assignments)} source dataset(s) using "
                f"{stack_item.stack.n_images} layer(s) from "
                f"'{stack_item.name}'?\n\n{overwritten}\n\n"
                "Each source keeps its own x and y axes. "
                "This operation does not create backups and cannot be undone."
                f"{complex_note}"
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
            whole = target.full_stack
            dtype = np.result_type(
                whole.data.dtype,
                stack_item.stack.data.dtype,
            )
            data = np.asarray(whole.data, dtype=dtype).copy()
            layers = stack_item.stack.along(whole).data
            for source_layer, place in layer_assignments:
                data[place] = layers[source_layer]
            # A new array of that type (complex layers into a real source):
            # the source's axes and metadata stay.
            result = ImageStack.from_xarray(
                whole.data_array.copy(deep=True, data=data),
                name=whole.name,
                source_path=whole.source_path,
            )
            chunks = sorted({place[0] for _layer, place in layer_assignments}) if whole.is_4d else []
            # The layers written lie as the stack did; with others left, all
            # must lie alike to be known.
            frames = [settled_frame(stack_item.stack)]
            if len(layer_assignments) < target.stack.n_images * max(1, len(chunks)):
                frames.append(settled_frame(whole))
            self._record_image_operation(
                result,
                stack_item,
                "unpack_to_source",
                function_name="unpack_to_source",
                **frame_record(common_frame(frames)),
                **({"chunks": chunks} if chunks else {}),
                target_item_id=target.item_id,
                layer_mapping=[
                    {
                        "stack_layer": source_layer,
                        "target_layer": place[-1],
                        **({"target_chunk": place[0]} if chunks else {}),
                    }
                    for source_layer, place in layer_assignments
                ],
            )
            updated = self.experiment.update_stack(
                target.item_id,
                result,
                update_name=False,
                whole=True,
            )
            updated.kind = "processed"
            self._show_stack_in_windows(updated)
        self._refresh_browser(select_id=stack_item.item_id)
        self._sync_processing_target()
        self.statusBar().showMessage(
            f"Unpacked {stack_item.stack.n_images} layer(s) to "
            f"{len(assignments)} source dataset(s)."
        )

    def _validated_unpack_assignments(
        self,
        stack_item: ExperimentItem,
    ) -> dict[str, list[tuple[int, tuple[int, ...]]]]:
        """For every source dataset, the layers of the stack it gets and
        where they go: (layer,), or (chunk, layer) of 4D data."""
        assert stack_item.stack is not None
        attrs = stack_item.stack.data_array.attrs
        if not layers_known(attrs):
            raise ValueError(
                f"athina cannot tell which images the layers of {stack_item.name} are: it is, or was "
                "made from, 4D data, or a console command may have moved its layers."
            )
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

        assignments: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
        used_targets: set[tuple[str, tuple[int, ...]]] = set()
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
            if target.kind == "backup":
                raise ValueError(
                    f"Layer {stack_layer} came from the backup '{target.name}', "
                    "which is protected and cannot be overwritten."
                )
            assert target.stack is not None
            target_layer = int(source.get("source_layer", 0))
            if target_layer < 0 or target_layer >= target.stack.n_images:
                raise ValueError(
                    f"Layer {stack_layer} refers to an invalid source layer "
                    f"in '{target.name}'."
                )
            chunk = source.get("source_chunk")
            if (chunk is not None) != target.is_4d or not 0 <= int(chunk or 0) < target.full_stack.n_chunks:
                raise ValueError(
                    f"athina cannot tell which chunk of '{target.name}' layer {stack_layer} came from."
                )
            place = (int(chunk), target_layer) if target.is_4d else (target_layer,)
            target_key = (target.item_id, place)
            if target_key in used_targets:
                raise ValueError(
                    f"More than one stack layer points to "
                    f"'{target.name}' layer {target_layer}."
                )
            used_targets.add(target_key)
            # The layer goes back pixel for pixel; the source keeps its own x
            # and y axes, as in Igor athina (UnpackLayersToSources copies the
            # source's scaling). A stack takes the axes of its first image,
            # so sources with other axes (scans at other positions) refused
            # to unpack when the axes had to match.
            if target.stack.shape2d != stack_item.stack.shape2d:
                raise ValueError(
                    f"Source '{target.name}' has incompatible lateral "
                    "dimensions."
                )
            assignments.setdefault(target.item_id, []).append(
                (stack_layer, place)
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
                self._create_backup(item.item_id)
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

    def _backup_note(self, item: ExperimentItem) -> str:
        """The end of a message about processing ``item`` in place: an
        interactive window's preview has no backup."""
        return "; backup retained" if self.experiment.backup_for(item.item_id) else ""

    # ------------------------------------------------------------ 4D chunks
    def _per_chunk(
        self,
        item: ExperimentItem,
        operation: Callable[[ImageStack], ImageStack],
        *,
        in_place: bool = False,
        all_chunks: bool | None = None,
        source_goes: bool = False,
    ) -> ImageStack:
        """Run a 3D image operation on a dataset.

        3D data go to ``operation`` as they are. For 4D data it gets the
        current chunk, or every chunk (a 4D result) when the dataset's "All
        chunks" switch is on or ``all_chunks`` says so. A result of another
        size cannot replace one chunk in place (all chunks share one size),
        so such an in-place operation runs on every chunk. Cancelling the
        progress dialog raises :class:`ChunkRunCancelled` (a ValueError).
        On every chunk, ``operation`` runs in a worker thread
        (:meth:`_map_chunks_with_progress`): it must not touch Qt, so read
        what it needs from windows and dialogs before (the shown layer, a
        selection), as tests/test_background_run.py checks. A dataset
        changed during such a run (a drift correction that ends) keeps the
        change: a result to replace it (``in_place``), or made before it is
        deleted (``source_goes``), raises a ValueError.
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
        result = self._map_chunks_with_progress(
            full, operation, primary=item.current_chunk, first=first
        )
        if (in_place or source_goes) and item.full_stack is not full:
            raise ValueError(
                f"{item.name} was changed while its chunks were processed; "
                "the result was not applied. Run the command again."
            )
        return result

    @staticmethod
    def _partner_chunks(
        partner: ExperimentItem,
        item: ExperimentItem,
    ) -> tuple[Callable[[ImageStack], ImageStack], bool]:
        """Which stack of ``partner`` goes with each chunk of ``item`` in an
        operation on both (:meth:`_per_chunk`), and whether that is all its
        chunks: with All chunks on, a 4D partner with as many chunks gives
        the one of the same number; else the one it shows serves every
        chunk, as a 3D partner does."""
        full, shown = partner.full_stack, partner.stack
        every = (
            item.is_4d and item.all_chunks
            and partner.is_4d and full.n_chunks == item.full_stack.n_chunks
        )
        if every:
            return lambda chunk: full.chunk(chunk.chunk_info.index), True
        return lambda _chunk: shown, False

    @staticmethod
    def _chunks_used(partner: ExperimentItem, every: bool) -> dict:
        """What a record says of the chunks of a second dataset."""
        if not partner.is_4d:
            return {}
        return {"chunks": "all" if every else [int(partner.current_chunk)]}

    def _map_chunks_with_progress(
        self,
        full: ImageStack,
        operation: Callable[[ImageStack], ImageStack],
        *,
        primary: int = 0,
        first: ImageStack | None = None,
    ) -> ImageStack:
        """``full.map_chunks`` in a worker thread, behind a progress dialog
        that can cancel (:func:`pyathina.background_run.run_with_progress`;
        a run shorter than its GRACE_S shows none): the windows keep
        responding while a chunk is worked on, and none takes clicks or keys
        until the run has ended. ``operation`` must not touch Qt. Autosave
        and closing athina wait meanwhile."""
        total = full.n_chunks
        dialog = WorkProgressDialog(
            f"Processing {total} chunks of {full.name}…",
            total,
            self,
            stopping_text="Stopping after this chunk…",
        )
        dialog.setWindowTitle("All chunks")

        def run(chunk: ImageStack) -> ImageStack:
            if first is not None and chunk.chunk_info is not None and chunk.chunk_info.index == primary:
                return first
            return operation(chunk)

        def cancelled(done: int, count: int) -> ChunkRunCancelled:
            return ChunkRunCancelled(
                f"Cancelled after {done} of {count} chunks; "
                f"{full.name} is unchanged."
            )

        QApplication.setOverrideCursor(wait_cursor())
        self._chunk_runs += 1
        try:
            return run_with_progress(
                lambda progress: full.map_chunks(run, primary=primary, progress=progress),
                dialog,
                cancelled,
            )
        finally:
            self._chunk_runs -= 1
            QApplication.restoreOverrideCursor()
            dialog.finish()

    def _replace_active_processed_stack(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        result: ImageStack,
        *,
        whole: bool = False,
        layers: list[int] | None = None,
    ) -> None:
        """Store a processing result; ``whole`` replaces a 4D dataset with
        ``result`` (whatever its dimensions) instead of one chunk.
        ``layers``: the old number of each layer the stack has now (-1: a
        new one), when their order or number changed."""
        if layers is not None:
            # The image's own marks went with their layers in the result; a
            # window that draws apart keeps its own.
            for window in self._stack_displays_for_item(item.item_id):
                window.renumber_own_layers(layers)
        names = operation_names(result)
        if layers is not None or (names and names[-1] not in VALUES_ONLY_OPERATIONS):
            self._forget_drawing_undo(item.item_id)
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
        self._show_stack_in_windows(updated)
        self._refresh_browser(select_id=updated.item_id)
        self._sync_processing_target()

    def _show_stack_in_windows(self, item: ExperimentItem) -> None:
        """Give every window of ``item`` its stack; only then the profiles
        follow. They read the window in front, which had the old image still
        when another one reported its frame first. Its own layer comes last:
        the z profile's cursor stays there."""
        windows = self._stack_displays_for_item(item.item_id)
        windows.sort(key=lambda window: window is self._active_stack_display_window)
        for window in windows:  # before one hands its new view to the other
            self._unlink_other_units(self._display_key_for_window(window))
        self._windows_get_new_stack = True
        try:
            for window in windows:
                window.set_stack(item.stack, item.name)
        finally:
            self._windows_get_new_stack = False
        for window in windows:
            window.frame_changed.emit(window.item_id, window.current_index)
        self._refresh_data_editor(item)

    def remove_active_images(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Remove image(s)",
            (
                # "2" on layer 4 removed layers 4 and 5, not layer 2.
                f"Enter a count of layers from the one shown (layer "
                f"{display.current_index}) on, or 0-based layers/ranges "
                "such as 0,3,5-8 (one layer alone: 2-2):"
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
        gone = {int(index) for index in indices}
        self._replace_active_processed_stack(
            item,
            display,
            result,
            layers=[index for index in range(item.stack.n_images) if index not in gone],
        )
        named = ", ".join(str(name) for name in removed_names[:6])
        more = ", …" if len(removed_names) > 6 else ""
        self.statusBar().showMessage(
            f"Removed {len(indices)} layer(s) from {item.name}: {named}{more}."
        )

    def extract_active_images(self) -> None:
        context = self._active_context(complex_ok=True)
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
        context = self._active_context(complex_ok=True)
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
            result = self._per_chunk(
                item,
                lambda stack: select_stack_layers(
                    stack,
                    [index],
                    source_name=item.name,
                ),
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
        context = self._active_context(complex_ok=True)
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
        every = item.is_4d and item.all_chunks
        images: dict[int, list[ImageStack]] = {}  # of each chunk (0: the one shown)

        def extract(stack: ImageStack) -> ImageStack:
            chunk = stack.chunk_info.index if every else 0
            images[chunk] = [
                select_stack_layers(stack, [index], source_name=item.name) for index in indices
            ]
            return images[chunk][0]  # only ``images`` is wanted

        try:
            indices = parse_layer_selection(value, item.stack.n_images)
            labels = layer_labels(item.stack, source_name=item.name)
            self._per_chunk(item, extract)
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
        width = max(3, len(str(max(images))))  # as Split to folder names chunks
        for chunk in sorted(images):
            for index, result in zip(indices, images[chunk]):
                self._record_image_operation(
                    result,
                    item,
                    "extract_image_to_folder",
                    function_name="select_stack_layers",
                    source_layers=[index],
                    source_layer_names=[labels[index]],
                    extract_folder=folder.name,
                    **({"chunks": [chunk]} if every else {}),
                )
                of_chunk = f"_t{chunk:0{width}d}" if every else ""
                result.name = f"{item.name}{of_chunk}_extract_{index}"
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
            f"Extracted {len(indices)} layer(s) "
            f"{f'of each of {len(images)} chunks ' if every else ''}to {folder.name}."
        )

    def partition_active_stack(self) -> None:
        self._partition_active_region(current_layer_only=False)

    def partition_active_image(self) -> None:
        self._partition_active_region(current_layer_only=True)

    def _partition_active_region(self, *, current_layer_only: bool) -> None:
        """Partition wave / Partition layer: the marquee, else the ROI."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if self._refuse_preview(item, "Partition"):
            return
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
        if source_record is None:
            source_record = source_metadata(
                source_item,
                data_browser_path=self.experiment.item_path(source_item.item_id),
            )
        images = source_item.stack
        if source_item.is_4d:
            # Which chunks of the 4D source the operation used.
            shown = [int(source_item.current_chunk)]
            if details.setdefault("chunks", "all" if stack.is_4d else shown) != shown:
                images = source_item.full_stack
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
                # With how its images lay, which the result's metadata may
                # not say (pyathina.image_frame).
                "source": {
                    **image_frame_record(images),
                    **deepcopy(source_record),
                },
                **details,
            }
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
        item, pair, (w1_source, w2_source) = self._chunk_pairs(w1_item, w2_item)
        try:
            result = self._per_chunk(
                item,
                lambda stack: calculate_xmcd_stack(*pair(stack), name=result_name),
            )
        except ValueError as exc:  # a cancelled All chunks run
            QMessageBox.warning(self, "Calculate XMC(L)D", str(exc))
            return
        self._record_xmcd_operation(
            result,
            operation="xmcd",
            function_name="calculate_xmcd_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula="(w1-w2)/(w1+w2)",
            factor=1.0,
            **({"chunks": "all"} if result.is_4d else {}),
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
            drawn_on=w1_item,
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
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    stack,
                    [0],
                    [1],
                    name=result_name,
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Calculate XMC(L)D", str(exc))
            return True
        w1, w2 = (
            self._xmcd_layer_details(source, [layer]) for layer in (0, 1)
        )
        self._record_image_operation(
            result,
            source,
            "two_layer_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(w1-w2)/(w1+w2)",
            w1=w1,
            w2=w2,
            source_layer_count=source.stack.n_images,
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
            drawn_on=source,
        )
        images = "" if result.is_4d else f": w1 = {w1['images'][0]}, w2 = {w2['images'][0]}"
        self.statusBar().showMessage(f"Calculated XMCD of {source.name} as {saved.name}{images}.")
        return True

    def segment_active_domains(self) -> None:
        # Complex data: the part the window shows (the name says which).
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        source = self._values_stack(item, display)
        source_name = self._part_name(item, display)
        dialog = DomainSegmentationDialog(source, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        method = dialog.threshold_method()
        mode = dialog.segmentation_mode()
        threshold = dialog.threshold_value()
        sigma = dialog.smoothing_sigma()
        min_size = dialog.minimum_size()
        fill_holes = dialog.fill_holes()
        apply_all = dialog.apply_all_layers()
        empty = EmptyLayers()
        try:
            result = empty.run(
                segment_domains,
                source,
                method=method,
                mode=mode,
                manual_threshold=threshold,
                smoothing_sigma=sigma,
                min_size=min_size,
                fill_holes=fill_holes,
                apply_all_layers=apply_all,
                current_index=display.current_index,
                name=f"{source_name}_domains",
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
            **self._part_details(item, display),
        )
        saved = self._save_derived_image(
            result,
            name=f"{source_name}_domains",
            kind="domain segmentation",
            drawn_on=item,
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved domain segmentation as {saved.name}{empty.note()}."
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
        if self._refuse_complex([angle_item, radius_item], "Domain polar plot"):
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
                radius_item.stack.along(angle_item.stack, layers=True).data,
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
                # The active image may be complex: the histogram counts what
                # its window shows. Maps for Only where are real images.
                item_for=lambda item_id: self.experiment.get(item_id),
                image_items=lambda: [
                    item for item in self.experiment.items()
                    if self._real_image_item(item.item_id) is not None
                ],
                selected_items=lambda: [
                    item
                    for item in (
                        self._real_image_item(item_id)
                        for item_id in self.workspace.selected_item_ids()
                    )
                    if item is not None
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

    def _on_datasets_changed(self, item_ids: list) -> None:
        """Datasets whose data or metadata were replaced (processing, edits,
        Set scaling): windows that show them, and do not follow an image
        window's signals, look again."""
        changed = {str(item_id) for item_id in item_ids}
        self._refresh_arrow_maps(changed)
        self._refresh_slice_viewers(changed)
        self._replot_live_profiles(changed)
        window = self.rgb_composite_window
        if (
            window is not None
            and window.isVisible()
            and changed.intersection(window.channel_ids())
        ):
            window.data_changed(changed)

    def _rgb_composite_layer(self, item) -> int:
        """The layer the image window of ``item`` shows (0 if none)."""
        _item, window = self._target_for_id(item.item_id)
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
        if self._refuse_complex(items, "RGB composite"):
            return
        window = self.rgb_composite_window
        if window is None:
            window = RGBCompositeWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                image_items=lambda: [
                    item for item in self.experiment.items()
                    if self._real_image_item(item.item_id) is not None
                ],
                item_for=self._real_image_item,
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
            window.experiment_changed()  # since it was closed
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
                self._profile_values(reference),
                None if coords is None else coords.values,
                "" if coords is None else str(coords.attrs.get("units", "")),
                target.stack,
            )
        elif reference.stack is not None and not reference.is_4d:
            # Read a layer at a time, not copied.
            values = reference.stack.along(target.stack, layers=True).data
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
        context = self._active_context(show_message=show_errors, complex_ok=True)
        if context is None:
            return None
        item, display = context
        if self._refuse_complex_intensity(item, "Optical density", show_errors):
            return None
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
            # Each chunk's I₀ from the ROI, by chunk index (every chunk of
            # 4D data runs the shown one first).
            values_by_chunk: dict[int, list[float]] = {}

            def operation(stack: ImageStack) -> ImageStack:
                record = dict(i0_record)
                reference = i0
                if mask is not None:
                    reference = i0_from_mask(stack.data, mask)
                    record["values"] = [float(value) for value in reference]
                    info = stack.chunk_info
                    values_by_chunk[info.index if info is not None else 0] = record["values"]
                result, bad = od_stack(stack, reference, i0_record=record)
                without_value[0] += bad
                return result

            result = self._per_chunk(item, operation)
            if result.is_4d:
                # The chunks' results keep one chunk's record: give it every
                # chunk's I₀ values (by chunk) and pixels without a value.
                od_record = dict(result.data_array.attrs[STXM_METADATA_KEY])
                od_record["i0"] = dict(od_record["i0"])
                if values_by_chunk:
                    od_record["i0"]["values"] = [
                        values_by_chunk[index] for index in sorted(values_by_chunk)
                    ]
                od_record["pixels_without_value"] = int(without_value[0])
                result.data_array.attrs[STXM_METADATA_KEY] = od_record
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
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(message)
        return saved

    def stxm_element_map(self) -> ExperimentItem | None:
        """OD(on-edge) − OD(pre-edge) of the target (or −ln(I_on/I_pre) of
        intensities), with the layers set in the STXM tab; saved as
        ``<name>_map`` and shown."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return None
        item, _display = context
        if self._refuse_complex_intensity(item, "Element map"):
            return None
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
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved the element map of {item.name} as {saved.name}."
        )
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
        if self._refuse_complex_intensity(source, operation_name):
            return None
        return source

    @staticmethod
    def _xmcd_layer_details(
        source: ExperimentItem,
        indices: list[int],
    ) -> dict:
        """w1 or w2 of an XMC(L)D calculated within the stack ``source``:
        the image it is, or those averaged, by name and by where they came
        from (when the stack says), and their layers."""
        stack = source.stack
        assert stack is not None
        named = layer_images(stack, source_name=source.name)
        paths = [named[index][1] for index in indices]
        return {
            "images": [named[index][0] for index in indices],
            **({"paths": paths} if any(paths) else {}),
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
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    stack,
                    w1_indices,
                    w2_indices,
                    name=f"{source.name}_split_xmcd",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Split stack XMC(L)D", str(exc))
            return
        self._record_image_operation(
            result,
            source,
            "split_stack_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(mean(w1)-mean(w2))/(mean(w1)+mean(w2))",
            split_method="sequential_array_split",
            w1=self._xmcd_layer_details(source, w1_indices),
            w2=self._xmcd_layer_details(source, w2_indices),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            overlap_indices=[],
            source_layer_count=source.stack.n_images,
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_split_xmcd",
            kind="split stack xmcd",
            drawn_on=source,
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
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    stack,
                    w1_indices,
                    w2_indices,
                    name=f"{source.name}_random_xmcd",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Random sample XMC(L)D", str(exc))
            return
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
            w1=self._xmcd_layer_details(source, w1_indices),
            w2=self._xmcd_layer_details(source, w2_indices),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            overlap_indices=overlap,
            overlap_count=len(overlap),
            source_layer_count=source.stack.n_images,
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_random_xmcd",
            kind="random sample xmcd",
            drawn_on=source,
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
        if self._refuse_complex_intensity(source, "XMC(L)D combinations"):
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
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_xmcd_combinations(
                    stack,
                    name="xmcdcomb3d",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "XMC(L)D combinations", str(exc))
            return
        self._record_image_operation(
            result,
            source,
            "xmcd_combinations",
            function_name="calculate_xmcd_combinations",
            formula="(w1-w2)/(w1+w2)",
            pair_count=int(pair_count),
            pair_metadata_key=XMCD_COMBINATION_PAIRS_METADATA_KEY,
            # The images by layer: each pair keeps the layers of w1 and w2.
            layers=self._xmcd_layer_details(source, list(range(source.stack.n_images))),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
        )
        saved = self._save_derived_image(
            result,
            name="xmcdcomb3d",
            kind="xmcd combinations",
            drawn_on=source,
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
        item, pair, (w1_source, w2_source) = self._chunk_pairs(w1_item, w2_item)
        try:
            result = self._per_chunk(
                item,
                lambda stack: calculate_image_expression_stack(
                    *pair(stack),
                    expression=expression,
                    name="calculateW",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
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
            w1_source=w1_source,
            w2_source=w2_source,
            formula=expression,
            factor=1.0,
            **({"chunks": "all"} if result.is_4d else {}),
        )
        saved = self._save_derived_image(
            result,
            name="calculateW",
            kind="image calculation",
            drawn_on=w1_item,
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
        self._replot_live_profiles({item.item_id})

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
            drawn_on=self.experiment.get(str(w1_source.get("item_id", ""))),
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
        if not window.calculated():
            # The window shows the result of the formula before, and why.
            self.notify("Not saved: the formula cannot be calculated.")
            return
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
            drawn_on=self.experiment.get(str(w1_source.get("item_id", ""))),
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
        if any(self._refuse_complex_intensity(item, "XMCD") for item in items):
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

    def _xmcd_source_metadata(self, item: ExperimentItem, *, every_chunk: bool = False) -> dict:
        """The record of w1 or w2, with how its images lie: the result has
        none of their metadata, and Fit XMLD map asks for the FoVRot."""
        return {
            **source_metadata(
                item,
                data_browser_path=self.experiment.item_path(item.item_id),
            ),
            **image_frame_record(item.full_stack if every_chunk else item.stack),
        }

    def _chunk_pairs(
        self,
        w1_item: ExperimentItem,
        w2_item: ExperimentItem,
    ) -> tuple[ExperimentItem, Callable[[ImageStack], tuple[ImageStack, ImageStack]], list[dict]]:
        """w1 and w2 chunk by chunk, where All chunks is on for one of them:
        the dataset whose chunks are gone through (:meth:`_per_chunk`), what
        gives w1 and w2 for each of them, and what the record keeps of both."""
        over_w2 = (
            w2_item.is_4d and w2_item.all_chunks
            and not (w1_item.is_4d and w1_item.all_chunks)
        )
        item, partner = (w2_item, w1_item) if over_w2 else (w1_item, w2_item)
        partner_for, partner_every = self._partner_chunks(partner, item)
        item_every = item.is_4d and item.all_chunks
        every = (partner_every, item_every) if over_w2 else (item_every, partner_every)
        sources = [
            {
                **self._xmcd_source_metadata(entry, every_chunk=used),
                **self._chunks_used(entry, used),
            }
            for entry, used in zip((w1_item, w2_item), every)
        ]

        def pair(stack: ImageStack) -> tuple[ImageStack, ImageStack]:
            other = partner_for(stack)
            return (other, stack) if over_w2 else (stack, other)

        return item, pair, sources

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
        # First: the steps recorded already were made on its result, the
        # preview of an interactive window.
        names = attrs[LIST_OF_OPERATIONS_METADATA_KEY]
        names.insert(0, names.pop())
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        history = list(history)
        history.insert(
            0,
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
        select_id: str | None = None,
        drawn_on: ExperimentItem | None = None,
    ) -> ExperimentItem:
        """A new dataset of a result, selected in the Data Browser (or the
        dataset ``select_id`` instead). ``drawn_on``: the source of a result
        that has none of its metadata (w1 of XMC(L)D); its scale bars and
        color wheels come along when the rows and columns are the same."""
        if drawn_on is not None and drawn_on.stack is not None:
            source = drawn_on.stack.data_array
            if all(
                np.array_equal(stack.data_array.coords[axis].values, source.coords[axis].values)
                for axis in ("y", "x")
            ):
                for key in (DRAWING_METADATA_KEY, LEGACY_SCALE_BAR_KEY, LEGACY_COLOR_WHEEL_KEY):
                    if key in source.attrs:
                        stack.data_array.attrs[key] = deepcopy(source.attrs[key])
        stack.name = name
        item = self.experiment.add_stack(
            stack,
            name=name,
            kind=kind,
            derived=True,
            parent_id=self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=select_id or item.item_id)
        return item

    def display_experiment_item(
        self, item_id: str, *, display_id: str | None = None
    ) -> StackDisplayWindow | None:
        """Open a new independent graph window for an experiment dataset;
        the image window it opened (None for a saved profile). The first
        window open on an image shows the image's drawing; another one
        opened beside it starts with a drawing of its own. ``display_id``:
        the id a second window had (an experiment's layout restores it)."""
        item = self.experiment.get(item_id)
        if item is None:
            return None
        if item.profile is not None:
            self.display_saved_profile(item)
            return None
        assert item.stack is not None
        if item.stack.is_empty:
            self.notify(f"{item.name} has no pixels to display.")
            return None
        shown_elsewhere = any(
            other.shows_image_drawing
            for other in self._stack_displays_for_item(item.item_id)
        )
        window = StackDisplayWindow(
            item.item_id,
            item.stack,
            item.name,
            self,
            own_drawing=[] if shown_elsewhere else None,
        )
        window.viewer.set_xps_trace_changed_callback(
            lambda x, y, target=window: (
                self._on_xps_trace_marker_moved(target, x, y)
            )
        )
        wanted_id = str(display_id or "")
        if item.item_id not in self.stack_display_windows:
            display_id = item.item_id
        elif (
            wanted_id.startswith(f"{item.item_id}:display:")
            and wanted_id not in self.additional_stack_display_windows
        ):
            display_id = wanted_id
        else:
            display_id = f"{item.item_id}:display:{uuid.uuid4().hex}"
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
        for changed in (
            window.frame_changed,
            window.viewer.plot.vb.sigRangeChanged,
            window.viewer.hist.sigLevelsChanged,
            window.viewer.hist.gradient.sigGradientChanged,
        ):
            changed.connect(self._window_view_changed)
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(
            lambda item_id, target=window: (
                self._on_display_line_finished(item_id, drawn_in=target)
            )
        )
        window.source_geometry_requested.connect(
            self.show_analysis_geometry
        )
        window.profile_overview_requested.connect(
            self.show_saved_profiles_overview
        )
        window.measurement_saved.connect(
            lambda saved_item_id, record, target=window: (
                self._save_image_measurement(saved_item_id, record, window=target)
            )
        )
        window.close_and_remove_requested.connect(self.close_and_remove_dataset)
        window.save_graph_requested.connect(
            lambda _item_id, target=window: self.save_graph(target)
        )
        window.extract_complex_requested.connect(
            lambda _item_id, target=window: self.extract_complex_parts(target)
        )
        window.phase_ramp_requested.connect(
            lambda _item_id, target=window: self.remove_phase_ramp(target)
        )
        self._install_region_menus(window, item.item_id)
        # Click-to-drift owns left clicks: keep the marquee menu closed.
        window.viewer.marquee.menu_blocked = lambda item_id=item.item_id: bool(
            self._manual_drift_states.get(item_id, {}).get("click_mode")
        )
        window.measurement_mode_changed.connect(
            lambda _item_id, _mode: self._sync_measurement_panel()
        )
        window.measurement_report.closed.connect(
            lambda target=window: self._measurement_report_closed(target)
        )
        window.drawing_changed.connect(
            lambda changed_item_id, records, target=window: (
                self._save_drawing_state(changed_item_id, records, window=target)
            )
        )
        window.drawing_stopped.connect(self._on_display_drawing_stopped)
        window.signals.left_clicked.connect(
            lambda x, y, target=window: (
                self._on_display_left_clicked(target.item_id, x, y, target)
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
        window.source_files = self._source_data_paths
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
        return window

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
        slices = self.slice_viewer_windows.get(item_id)
        if slices is not None and not sip.isdeleted(slices):
            windows.append(slices)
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
        self._remove_added_curves(item_id)

    def _remove_added_curves(self, item_id: str) -> None:
        """Curves of a dataset being removed, added to other graphs, go."""
        for window in QApplication.topLevelWidgets():
            entries = getattr(window, "_dropped_profiles", None)
            if not entries:
                continue
            indices = [
                index for index, entry in enumerate(entries)
                if entry.get("item_id") == str(item_id)
            ]
            for index in reversed(indices):
                window.remove_dropped_profile(index)
            if indices:
                self._refresh_1d_operations_target(window)

    # ---------------------------------------------------- cleanup experiment
    def _dataset_displayed(self, item_id: str) -> bool:
        """In a window, or its backup is, which is deleted with it."""
        backup = self.experiment.backup_for(item_id)
        return bool(
            self._stack_displays_for_item(item_id)
            or self._saved_profile_viewers_for_item(item_id)
            or self._tool_windows_for_item(item_id)
            or (backup is not None and self._dataset_displayed(backup.item_id))
        )

    def cleanup_experiment(self) -> None:
        """File > Clean Up Experiment…: list large datasets and delete the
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
        listed = [self.experiment.get(entry["item_id"]) for entry in candidates]
        total_mb = arrays_nbytes(map(arrays_in_memory, listed)) / 1e6
        dialog = CleanupExperimentDialog(candidates, threshold, self, total_mb=total_mb)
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

        def backups_of(going: list) -> list:
            """The backups of these datasets, which can restore nothing else
            and go with them."""
            ids = {item.item_id for item in going}
            backups = [self.experiment.backup_for(item.item_id) for item in going]
            return [b for b in backups if b is not None and b.item_id not in ids]

        backups = backups_of(items if force else [item for item in items if item not in displayed])
        with_backups = f", with {len(backups)} backup(s)" if backups else ""
        total_mb = self.experiment.nbytes_freed(items + backups) / 1e6
        details = (
            f"{len(displayed)} of them are displayed: their windows will be "
            "closed and they will be deleted."
            if force
            else f"{len(displayed)} of them are displayed and will be kept."
        ) if displayed else ""
        answer = QMessageBox.question(
            self,
            "Delete datasets",
            f"Are you sure you want to delete {len(items)} dataset(s){with_backups} "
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
        backups = backups_of(to_delete)
        freed_mb = self.experiment.nbytes_freed(to_delete + backups) / 1e6
        if to_delete:
            self._remove_items_now(to_delete + backups)

        def names(kept: list) -> str:
            return ", ".join(item.name for item in kept[:5]) + ("…" if len(kept) > 5 else "")

        with_backups = f" with {len(backups)} backup(s)" if backups else ""
        message = f"Cleanup: deleted {len(to_delete)} dataset(s){with_backups}, {freed_mb:.1f} MB."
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
            self._close_tool_windows_for_item(item.item_id)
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
                self._remap_space_key(f"image_instance:{replacement_id}", f"image:{item_id}")
                arrow_dialog = self._arrow_map_dialogs.pop(replacement_id, None)
                if arrow_dialog is not None:
                    self._arrow_map_dialogs[item_id] = arrow_dialog
                # What Restore gives back to the window, under its new key.
                for kept in self._backup_window_state.values():
                    drawings = kept.get("drawings", {})
                    drawings.pop(item_id, None)
                    if replacement_id in drawings:
                        drawings[item_id] = drawings.pop(replacement_id)
                    layers = kept.get("view", (None, {}))[1]
                    layers.pop(item_id, None)
                    if replacement_id in layers:
                        layers[item_id] = layers.pop(replacement_id)
        if self._active_stack_display_window is window:
            self._active_stack_display_window = None
        if self._stack_displays_for_item(item_id):
            if self.active_window_id == item_id:
                replacement = self.stack_display_windows.get(item_id)
                if replacement is not None:
                    self._set_active_window(item_id, replacement)
            return
        # What waited for an ROI or a line here is off: one drawn after the
        # image was opened again ran a background removal given up before.
        self._pending_profile_after_draw.pop(item_id, None)
        if (self._pending_background_removal or {}).get("item_id") == item_id:
            self._pending_background_removal = None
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
        # A transient stack goes with its last window, as long as it keeps
        # its generated name (renamed, it is kept), processed or not: drift
        # correction made it "processed" and it, and its backup, stayed. A
        # copy of it (Duplicate) is not transient and stays. One that drift
        # correction is still working on stays too.
        remove_transient = (
            auto_delete_pending
            and item is not None
            and self._is_transient_generated_name(item.name)
            and not (
                getattr(self, "_alignment_running", False)
                and getattr(self, "_alignment_target_id", None) == item_id
            )
        )
        if remove_transient and not self._drop_transient_edits(item):
            # Kept with the typed values; it goes with its next last window.
            self._transient_auto_delete_pending.add(item_id)
            self.statusBar().showMessage(
                f"Kept transient stack {item.name}: Edit data holds changes."
            )
            remove_transient = False
        if remove_transient:
            backup = self.experiment.backup_for(item_id)
            # As Remove does: the windows working on it close with it.
            self._close_tool_windows_for_item(item_id)
            removed = self.experiment.remove(item_id)
            if backup is not None:
                self._transient_auto_delete_pending.discard(backup.item_id)
                for backup_window in self._stack_displays_for_item(backup.item_id):
                    backup_window.close()
                self._close_tool_windows_for_item(backup.item_id)
                self.experiment.remove(backup.item_id)
            if self.active_window_id == item_id:
                self.active_window_id = None
                self.processing.set_active_target(None, None)
            else:
                self._sync_processing_target()
            self._refresh_browser()
            if removed is not None:
                with_backup = " and its backup" if backup is not None else ""
                self.statusBar().showMessage(
                    f"Deleted transient stack {removed.name}{with_backup}."
                )
            return
        if self.active_window_id == item_id:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
            self._refresh_browser()

    def _has_unapplied_edits(self, item: ExperimentItem) -> bool:
        """Whether Edit data holds values for it that are not applied, one
        still being typed among them."""
        editor = self._data_editors.get(item.item_id)
        if editor is None or sip.isdeleted(editor):
            return False
        editor.commit_pending_edit()
        return editor.has_changes()

    def _drop_transient_edits(self, item: ExperimentItem) -> bool:
        """Before a transient stack goes with its last window: True when
        Edit data holds no unapplied values for it, or the user lets them
        go; False keeps the stack."""
        if not self._has_unapplied_edits(item):
            return True
        answer = QMessageBox.question(
            self,
            "Delete transient stack",
            f"Edit data holds changes to '{item.name}' that are not "
            "applied. Delete the transient stack and drop them?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    @staticmethod
    def _is_transient_generated_name(name: str) -> bool:
        return re.fullmatch(r"ath_tr_stack(?:_\d+)?", str(name)) is not None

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
            self._sync_measurement_panel()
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
        self._sync_measurement_panel()
        self.processing.set_metadata_rotation_applied(
            metadata_rotation_applied
        )
        if item.item_id in self._interactive_xmcd_items:
            # The drift tools are off for it: no crosshair may stay there.
            self._end_manual_drift_on(item.item_id, window)
            self._sync_manual_drift_controls(None, None)
        else:
            self._sync_manual_drift_controls(item, window)
        if self._alignment_running:
            self.processing.set_alignment_running(True)

    def _metadata_rotation_can_undo(self, item: ExperimentItem) -> bool:
        """Whether restoring the backup undoes Rotate by FoVRot and nothing
        else: the backup, from before the first change, has all the steps of
        the dataset but the rotation, its last one."""
        backup = self.experiment.backup_for(item.item_id)
        if item.stack is None or backup is None:
            return False
        steps = operation_history(item.stack)
        if not steps or steps[-1].get("operation") != "rotate_image_from_metadata":
            return False
        # As text: a NaN or an array in a record is not equal to its copy.
        return json.dumps(steps[:-1], default=str) == json.dumps(
            operation_history(backup.stack), default=str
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
        already = self.active_window_id == item_id and self._active_stack_display_window is window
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
            self._sync_measurement_panel()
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
        self._sync_measurement_panel()
        self.processing.set_metadata_rotation_applied(
            self._metadata_rotation_can_undo(item)
        )
        if item.item_id in self._interactive_xmcd_items:
            # The drift tools are off for it: no crosshair may stay there.
            self._end_manual_drift_on(item.item_id, window)
            self._sync_manual_drift_controls(None, None)
        else:
            self._sync_manual_drift_controls(item, window)
        if self._alignment_running:
            self.processing.set_alignment_running(True)

        if self.processing.chk_alignment_roi.isChecked():
            window.show_roi(True)
        with signals_blocked(self.processing.chk_profile_roi):
            self.processing.chk_profile_roi.setChecked(window.viewer.has_roi())
        with signals_blocked(self.processing.chk_operations_roi):
            self.processing.chk_operations_roi.setChecked(
                window.viewer.has_roi()
            )
        with signals_blocked(self.processing.chk_line_roi):
            self.processing.chk_line_roi.setChecked(
                window.viewer.has_line_profile_roi()
            )
        if item.item_id not in self._interactive_xmcd_items:
            self._update_browser_active_item(item_id)
        if not already:
            # (A new window tells of itself again as it comes to the front:
            # that wiped out what its tool had to say.)
            self.statusBar().showMessage(f"Operations target: {item.name}")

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
        complex_ok: bool = False,
    ) -> tuple[
        ExperimentItem,
        StackDisplayWindow | InteractiveXMCDWindow,
    ] | None:
        """The active image and its window, or None (with a message unless
        ``show_message`` is False). A complex dataset counts only where
        ``complex_ok`` says the caller takes complex values (its window,
        views and geometry); the other tools work on real values for now."""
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
        if not complex_ok and self._refuse_complex(
            [item], show_message=show_message
        ):
            return None
        return item, window

    def _refuse_complex(
        self,
        items,
        title: str = "Complex data",
        *,
        show_message: bool = True,
    ) -> bool:
        """True, after telling the user (unless ``show_message`` is False),
        when one of ``items`` (experiment items or stacks) holds complex
        values: the tool asking works on real values only for now."""
        for item in items:
            if item is None:
                continue
            stack = item if isinstance(item, ImageStack) else item.stack
            if stack is None or not complex_data.is_complex(stack.data):
                continue
            if show_message:
                QMessageBox.information(
                    self,
                    title,
                    complex_data.REAL_ONLY_MESSAGE.format(name=getattr(item, "name", "")),
                )
            return True
        return False

    def _shown_part(self, item, display=None) -> complex_data.ShownPart | None:
        """None for real data. For complex data, the part a tool that works
        on real values takes: the one ``display`` shows (else the item's
        first image window; the magnitude without one)."""
        stack = getattr(item, "stack", None)
        if stack is None or not complex_data.is_complex(stack.data):
            return None
        if not isinstance(display, StackDisplayWindow):
            windows = self._stack_displays_for_item(item.item_id)
            display = windows[0] if windows else None
        if display is None:
            return complex_data.ShownPart("magnitude")
        return complex_data.ShownPart.of_view(
            display.complex_view,
            degrees=display.phase_degrees,
            unwrap=display.unwrap_phase,
        )

    def _console_complex_view(self, item, kind: str, view: str) -> int:
        """Igor's ModifyImage imCmplxMode (``kind`` "image") and ModifyGraph
        cmplxMode ("curve") from the console: the windows of ``item`` (a
        curve's: without one, the front curve window) show its complex
        values as ``view``. Returns how many windows show it."""
        if QThread.currentThread() is not self.thread():
            raise RuntimeError("Showing complex values needs the athina window's thread.")
        if kind == "image":
            if item is None:
                return 0
            windows = self._stack_displays_for_item(item.item_id)
            for window in windows:
                # Igor's modes show the phase in radians, wrapped.
                window.set_phase_degrees(False)
                window.set_unwrap_phase(False)
                window.set_complex_view(view)
            return len(windows)
        if item is not None:
            windows = self._saved_profile_viewers_for_item(item.item_id)
        else:
            target = self._one_d_operations_target
            windows = [target] if isinstance(target, SavedProfileWindow) else []
        for window in windows:
            window.set_curve_view(view)
        return len(windows)

    def _profile_part(self, item, window=None) -> complex_data.ShownPart | None:
        """None for a real curve. For complex values, the part a tool that
        works on real values takes: the one ``window`` shows (else the
        curve's first window; the real part without one, as a curve shows
        the real part first)."""
        profile = getattr(item, "profile", None)
        if profile is None or not complex_data.is_complex(profile):
            return None
        if window is None or not callable(getattr(window, "shown_part", None)):
            window = self._saved_profile_viewer_for_item(item.item_id)
        part = window.shown_part() if window is not None else None
        return part if part is not None else complex_data.ShownPart("real")

    def _profile_values(self, item, window=None) -> np.ndarray:
        """A curve's values (float64) for a tool that works on real values:
        for complex values the part :meth:`_profile_part` names."""
        part = self._profile_part(item, window)
        if part is None:
            return np.asarray(item.profile.values, dtype=np.float64)
        return np.asarray(part.values(item.profile.values), dtype=np.float64)

    def _profile_part_name(self, item, window=None) -> str:
        """A curve's name, with the part a real-valued tool took of complex
        values (``wave_real``), for the names of its results."""
        part = self._profile_part(item, window)
        return item.name if part is None else f"{item.name}_{part.suffix()}"

    def _values_stack(self, item, display=None) -> ImageStack:
        """The stack a tool that works on real values reads: the item's
        own, or for complex data the part its window shows (kept while it
        stays the same, for the profiles that follow the mouse)."""
        part = self._shown_part(item, display)
        if part is None:
            return item.stack
        key = (id(item.stack), id(item.stack.data), part.key())
        cache = self.__dict__.setdefault("_values_stack_cache", {})
        cached = cache.get(item.item_id)
        if cached is not None and cached[0] == key:
            return cached[2]
        stack = part.stack(item.stack)
        # The source is kept with its part, so that its ids cannot be
        # those of other data later.
        cache[item.item_id] = (key, (item.stack, item.stack.data), stack)
        while len(cache) > 4:  # a few images at most
            cache.pop(next(iter(cache)))
        return stack

    def _part_name(self, item, display=None) -> str:
        """The item's name, with the part a real-valued tool took of complex
        data (``obj_phase``), for the names of its results."""
        part = self._shown_part(item, display)
        return item.name if part is None else f"{item.name}_{part.suffix()}"

    def _part_details(self, item, display=None) -> dict:
        """What a result's record says of the part of complex data used."""
        part = self._shown_part(item, display)
        return {} if part is None else {"complex_part": part.record()}

    def _run_on_shown_part(
        self,
        item: ExperimentItem,
        display,
        operation: Callable[[ImageStack], ImageStack],
        *,
        title: str,
        suffix: str,
        kind: str,
        record: str,
        details: dict | None = None,
        note: Callable[[], str] | None = None,
    ) -> ExperimentItem | None:
        """A tool that changes real data in place, run on complex data: on
        the part ``display`` shows, into a new dataset
        ``<name>_<part>_<suffix>`` opened in its own window. The complex
        dataset stays as it is (its imaginary part is never dropped).
        ``note``: what the status line says besides, asked after the run."""
        part = self._shown_part(item, display)
        assert part is not None
        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = self._per_chunk(item, lambda stack: operation(part.stack(stack)))
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            record,
            **(details or {}),
            complex_part=part.record(),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_{part.suffix()}_{suffix}",
            kind=kind,
        )
        self._mark_experiment_dirty(record)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"{title}: applied to the {part.text()} of {item.name} as "
            f"{saved.name}{note() if note else ''}; {item.name} stays complex."
        )
        return saved

    def _refuse_complex_intensity(self, item, title: str, show_message: bool = True) -> bool:
        """True, after saying so, for complex data in a tool that needs
        intensities (optical density, XMCD): the magnitude of a
        ptychography object is the amplitude, whose square is the intensity,
        so which part to use is the user's to choose."""
        if item is None or item.stack is None or not complex_data.is_complex(item.stack.data):
            return False
        if show_message:
            QMessageBox.information(
                self,
                title,
                f"{item.name} holds complex values. {title} needs "
                "intensities: for a ptychography object, the transmitted "
                "intensity is its magnitude squared |z|² (not the magnitude, "
                "which would give half the optical density). Make it with "
                "Extract to dataset… in the Show as box, then use that "
                "dataset.",
            )
        return True

    def _real_image_item(self, item_id) -> ExperimentItem | None:
        """The image dataset ``item_id`` when it holds real values (for the
        windows that list images to work on), else None."""
        item = self.experiment.get(str(item_id or ""))
        if (
            item is None
            or not item.is_image
            or (item.stack is not None and complex_data.is_complex(item.stack.data))
        ):
            return None
        return item

    @contextmanager
    def one_browser_refresh(self):
        """Save many datasets in a row with one refresh of the Data Browser
        (and of what follows it) at the end, not one per dataset."""
        self._browser_hold += 1
        try:
            yield
        finally:
            self._browser_hold -= 1
            held = self._browser_held
            if not self._browser_hold and held is not None:
                self._browser_held = None
                self._refresh_browser(select_id=held[0])

    def _refresh_browser(self, select_id: str | None = None) -> None:
        if self._browser_hold:  # once, at the end (the last selection asked for)
            if select_id is not None or self._browser_held is None:
                self._browser_held = [select_id]
            return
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
        self._refresh_spectrum_sets()
        self._refresh_quantify()
        self._reference_fit_experiment_changed()
        self._arrow_map_experiment_changed()
        self._refresh_slice_viewers()
        self._refresh_profile_comparisons()
        composite = self.rgb_composite_window
        if composite is not None and composite.isVisible():
            composite.experiment_changed()

    def _refresh_browser_preview(self) -> None:
        self.workspace._update_preview()
        self._update_waves_target()

    def _rebind_script_session(self) -> None:
        self.script_session.experiment = self.experiment
        # Backups kept for an Undo of the experiment before (no longer possible).
        self.script_session._removed_backups.clear()
        self.script_session.project_path = self.project_path
        if self.python_console_window is not None:
            # Undo there would bring waves of the experiment before into this one.
            self.python_console_window.console.forget_undo()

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
            # The Slice viewer stayed open on data that were gone.
            self._close_tool_windows_for_item(item.item_id)
            metadata = get_analysis_metadata(item)
            if metadata is not None:  # a saved profile: its image forgets it
                self._refresh_profile_overview_for_metadata(metadata)
        elif item is not None:
            self._script_image_to_new_axes(item)
        if item is not None:
            self.script_session.axes_before.pop(item.item_id, None)
        self._refresh_browser(
            select_id=item.item_id if item is not None and not removed else None
        )
        if item is not None:
            self.statusBar().showMessage(
                f"Console {'removed' if removed else 'updated'} {item.name}"
            )

    def _script_image_to_new_axes(self, item: ExperimentItem) -> None:
        """The console or a script changed ``item``: its windows show it.
        When its x and y values changed on the same pixels (SetScale; the
        session moved the image's own drawing), what the windows hold and
        its saved profiles' geometry move too, as after Data > Set scaling;
        with other rows or columns a window's own text, shapes and marks
        have no place any more."""
        stack = item.full_stack
        windows = self._stack_displays_for_item(item.item_id)
        change = self.script_session.axes_before.get(item.item_id)
        if change is None and windows and stack is not None:
            # Undo in the console puts the old image back as it was (a window
            # shows one chunk of a 4D dataset).
            change = image_axes_change(windows[0].stack, item.stack)
        if change is None:
            self._refresh_views_of_item(item)
            return
        old_xy, new_xy = change
        if new_xy is None:
            self._drawing_lost_its_place(item.item_id, None)
            self._refresh_views_of_item(item)
        else:
            self._rescale_saved_geometry(
                item.item_id,
                old_xy,
                new_xy,
                {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
            )
            self._windows_to_new_axes(item, old_xy, new_xy)

    def _refresh_views_of_item(self, item: ExperimentItem) -> None:
        """A dataset changed in place: open windows show the new values."""
        if item.stack is not None and item.stack.is_empty:
            # Emptied from the console: there is nothing to show.
            for window in self._stack_displays_for_item(item.item_id):
                window.close()
        elif item.stack is not None:
            self._show_stack_in_windows(item)
            self._on_datasets_changed([item.item_id])
        elif item.profile is not None:
            self._show_profile_in_windows(item)
        self._refresh_data_editor(item)
        if self.active_window_id == item.item_id:
            self._sync_processing_target()

    def _show_profile_in_windows(self, item: ExperimentItem) -> None:
        """A saved profile changed: its windows show the new values and keep
        what they hold (they were closed and one opened anew, without the
        second window, the added curves, the zoom and the place), and so do
        the graphs it was added to."""
        profile = item.profile
        viewers = self._saved_profile_viewers_for_item(item.item_id)
        if profile.ndim != 1:
            for viewer in viewers:
                viewer.close()
            if viewers:
                self.display_saved_profile(item)
            return
        x = np.asarray(profile.coords[profile.dims[0]].values, dtype=np.float64)
        x_unit = self._profile_x_unit(profile)
        record = get_analysis_metadata(item) or {}
        result = record.get("result", {})
        x_label = str(result.get("x_label", self._profile_axis_label(profile)))
        if x_unit and axis_unit(x_label).strip() not in ("", x_unit):
            # Rescaled in the console (SetScale): its axis, and the record as
            # after Set scaling, still named the old unit.
            x_label = result["x_label"] = self._profile_axis_label(profile)
            profile.attrs = {**profile.attrs, ANALYSIS_METADATA_KEY: record}
        for viewer in viewers:
            box = viewer.plot_widget.getPlotItem().getViewBox()
            (left, right), (bottom, top) = box.viewRange()
            x_auto, y_auto = (bool(flag) for flag in box.autoRangeEnabled())
            # A window's auto range is off from its start (and after
            # Autoscale): a view that showed the whole curve was not zoomed.
            old_x, old_y = np.asarray(viewer._x), np.asarray(viewer._y)
            seen = np.isfinite(old_x) & np.isfinite(old_y)
            whole = not seen.any() or (
                left <= float(old_x[seen].min()) and right >= float(old_x[seen].max())
                and bottom <= float(old_y[seen].min()) and top >= float(old_y[seen].max())
            )
            viewer.set_profile(x, profile.values, x_label=x_label, x_unit=x_unit)
            viewer.set_profile_name(item.name)
            # The zoom of the user stays while it still shows points; a view
            # left to fit the data fits the new values (y stayed at -0.05 to
            # 1.05 after prof = prof*1000 + 500: the curve was off screen).
            finite = x[np.isfinite(x)]
            if x_auto or whole or not (
                finite.size and left <= float(finite.max()) and right >= float(finite.min())
            ):
                continue
            box.setRange(xRange=(left, right), padding=0.0)
            values = np.asarray(viewer._y, dtype=np.float64)  # as drawn (complex: the part shown)
            shown = values[(x >= left) & (x <= right) & np.isfinite(values)]
            if (
                not y_auto
                and shown.size
                and bottom <= float(np.max(shown))
                and top >= float(np.min(shown))
            ):
                box.setRange(yRange=(bottom, top), padding=0.0)
            else:
                box.enableAutoRange(axis="y")
        self._refresh_added_curves(item)
        self._refresh_profile_overviews({item.item_id})

    def _graphs_with_curves_of(self, item_id: str) -> list:
        """The graphs with added curves whose own curve, or one of the added
        ones, is of a dataset."""
        return [
            window
            for window in QApplication.topLevelWidgets()
            if getattr(window, "_dropped_profiles", None)
            and (
                item_id in (str(getattr(window, "item_id", "")), self._profile_window_source_id(window))
                or any(entry["item_id"] == item_id for entry in window._dropped_profiles)
            )
        ]

    def _refresh_added_curves(self, item: ExperimentItem) -> None:
        """Curves of ``item`` added to other graphs take its values as they
        are now: w1 / w2 there divided by those of when it was added, under
        the dataset's name."""
        if item.profile is None or item.profile.ndim != 1:
            return
        for window in self._graphs_with_curves_of(item.item_id):
            if not any(entry.get("item_id") == item.item_id for entry in window._dropped_profiles):
                continue
            x, x_unit = self._added_curve_x(item.profile)
            window.update_dropped_profile(
                item.item_id,
                self._profile_part_name(item),
                x,
                self._profile_values(item),
                **x_unit,
            )
            self._refresh_1d_operations_target(window)

    def _refresh_data_editor(self, item: ExperimentItem) -> None:
        """Edit data of a dataset that changed elsewhere shows the new
        axes, and the new numbers while nothing typed in it waits to be
        applied (then Apply asks, as before, or Revert shows them)."""
        editor = self._data_editors.get(item.item_id)
        if editor is None:
            return
        try:
            stack = item.stack
            if stack is not None:
                chunk = getattr(editor, "chunk", None)
                if chunk is not None:
                    if not item.is_4d or chunk >= item.full_stack.n_chunks:
                        return
                    stack = item.full_stack.chunk(chunk)
                values = np.asarray(stack.data)
            elif item.profile is not None:
                values = np.asarray(item.profile.values)
            else:
                return
            if np.iscomplexobj(values) or tuple(values.shape) != editor.shape:
                return
            editor.show_axes(self._data_editor_axes(item, stack))
            if editor._edits:
                return
            editor.show_values(values)
            editor.signature_box[0] = item.change_signature()
            editor.signature_box[1] = chunk_ops.chunk_layout(item.full_stack)
        except RuntimeError:  # closed meanwhile
            self._data_editors.pop(item.item_id, None)

    # -------------------------------------------------------------- edit data
    @staticmethod
    def _data_editor_axes(item: ExperimentItem, stack: ImageStack | None) -> dict[str, np.ndarray]:
        """The axis values in Edit data's headers: of ``stack`` (one chunk of
        a 4D dataset), or of the profile."""
        if stack is not None:
            return {
                axis: np.asarray(stack.data_array.coords[axis].values)
                for axis in ("z", "y", "x")
            }
        return {"x": np.asarray(item.profile[item.profile.dims[0]].values)}

    def show_data_editor(self, item_id: str) -> None:
        """Data Browser > Edit data...: a table of the dataset's values."""
        item = self.experiment.get(str(item_id))
        if item is None or (item.stack is None and item.profile is None):
            return
        if item.stack is not None and item.stack.is_empty:
            # A wave without points (made in the console): its table raised
            # at every repaint.
            QMessageBox.information(self, "Edit data", f"{item.name} has no points to edit.")
            return
        existing = self._data_editors.get(item.item_id)
        chunk = item.current_chunk if item.is_4d else None
        layout = chunk_ops.chunk_layout(item.full_stack)
        if existing is not None:
            try:
                # 4D data: a table of another chunk gives way to the chunk
                # shown; closing it asks about values typed there.
                same = existing.chunk == chunk and existing.signature_box[1] == layout
                if same or not existing.close():
                    existing.show()
                    existing.raise_()
                    existing.activateWindow()
                    return
            except RuntimeError:
                self._data_editors.pop(item.item_id, None)
        if item.stack is not None:
            values = np.asarray(item.stack.data)
            _item, display = self._target_for_id(item.item_id)
            start_layer = int(display.current_index) if display is not None else 0
        else:
            values = np.asarray(item.profile.values)
            start_layer = 0
        if np.iscomplexobj(values):
            QMessageBox.information(
                self,
                "Edit data",
                f"{item.name} holds complex values, which Edit data cannot show.",
            )
            return
        signature_box = [item.change_signature(), layout]
        # 4D data: the editor shows (and Apply writes) the current chunk.
        title = item.name if chunk is None else f"{item.name} (chunk {chunk})"
        editor = DataEditorWindow(
            title,
            values,
            self._data_editor_axes(item, item.stack),
            lambda edited, changed, key=item.item_id, box=signature_box, chunk=chunk: (
                self._apply_data_edits(key, edited, changed, box, chunk=chunk)
            ),
            start_layer=start_layer,
            parent=self,
        )
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.signature_box, editor.chunk = signature_box, chunk
        # A bound method on "closed" (not a lambda on "destroyed", which
        # could run during teardown after self is gone).
        editor.closed.connect(self._forget_data_editor)
        editor.reverted.connect(self._show_present_data_in_editor)
        self._data_editors[item.item_id] = editor
        place_beside(editor, self)
        editor.show()

    def _forget_data_editor(self, editor) -> None:
        for item_id, value in list(self._data_editors.items()):
            if value is editor:
                self._data_editors.pop(item_id, None)

    def _show_present_data_in_editor(self, editor) -> None:
        """Revert: the dataset may have changed while something was typed."""
        for item_id, value in list(self._data_editors.items()):
            item = self.experiment.get(item_id) if value is editor else None
            if item is not None:
                self._refresh_data_editor(item)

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
        layout = chunk_ops.chunk_layout(item.full_stack)
        if layout != signature_box[1] or (chunk is None) != (layout is None):
            # The values would go over another chunk.
            QMessageBox.warning(
                self,
                "Edit data",
                f"The chunks of {item.name} changed since the editor opened: "
                "its values may belong to another chunk now. Close Edit data "
                "and open it again to edit the new data.",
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
        if chunk is not None:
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

    # ------------------------------------------------- Waves (Data menu)
    def _console_window(self) -> PythonConsoleWindow:
        """The console window, made (not shown) when needed: the Waves
        dialogs run their commands in its Igor console."""
        if self.python_console_window is None:
            self.python_console_window = PythonConsoleWindow(self.script_session, self)
        return self.python_console_window

    def _waves_context(self) -> WavesContext:
        window = self._console_window()
        return WavesContext(
            experiment=self.experiment,
            runtime=window.console.igor,
            run=self._run_waves_command,
            to_console=self._waves_command_to_console,
            help=self._waves_help,
            selected_ids=lambda: list(self.workspace.selected_item_ids()),
        )

    def _run_waves_command(self, text: str) -> str | None:
        """Run a Waves dialog's command in the Igor console; its error
        (Igor's message), or None."""
        captured = self._console_window().run_igor_command(text)
        errors = [
            line[len("error:"):].strip()
            for line in captured.splitlines()
            if line.startswith("error:")
        ]
        if errors:
            return "\n".join(errors)
        self.statusBar().showMessage(f"Ran {text}")
        return None

    def _waves_command_to_console(self, text: str) -> None:
        window = self._console_window()
        self.show_python_console()
        window.put_igor_command(text)

    def _waves_help(self, term: str) -> None:
        window = self._console_window()
        self.show_python_console()
        window.show_guide_for(term)

    def open_waves_dialog(self, key: str) -> bool:
        """The Make/Edit data tab: open the dialog of Igor's Data-menu operation
        ``key`` (waves_dialogs.DIALOGS), or athina's scaling dialog for
        Change scaling…. True when it was accepted."""
        if key == "scaling":
            # The wave the tab's line names: the first selected, else the
            # active window's.
            selected = list(self.workspace.selected_item_ids())
            item = self.experiment.get(selected[0] if selected else self.active_window_id or "")
            if item is None:
                QMessageBox.information(
                    self,
                    "Change scaling",
                    "Select a wave (dataset) in the Data Browser, or bring its "
                    "window to the front, first.",
                )
                return False
            self.set_item_scaling(item.item_id)
            return True
        dialog_class = WAVE_DIALOGS.get(str(key))
        if dialog_class is None:
            return False
        dialog = dialog_class(self._waves_context(), self)
        return dialog.exec() == QDialog.DialogCode.Accepted

    def _update_waves_target(self, *_args) -> None:
        """The Make/Edit data tab's line: the current data folder and the waves
        selected in the Data Browser."""
        processing = getattr(self, "processing", None)
        if processing is None or not hasattr(processing, "set_waves_target"):
            return
        folder = self.experiment.folder_path(self.experiment.current_folder_id) or "root"
        folder_text = ":".join(part for part in folder.split("/") if part) + ":"
        names = [
            item.name
            for item in (self.experiment.get(i) for i in self.workspace.selected_item_ids())
            if item is not None
        ]
        text = f"Data folder: {folder_text}"
        if names:
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            text += f"  ·  selected: {shown}"
        processing.set_waves_target(text)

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
        ended = self.jupyter_kernel.stop()
        self.action_start_jupyter.setEnabled(True)
        self.action_copy_jupyter_command.setEnabled(False)
        self.action_stop_jupyter.setEnabled(False)
        self.statusBar().showMessage(
            "Stopped Jupyter kernel"
            if ended
            else "The Jupyter kernel stops when its running command has ended"
        )

    def show_active_roi(self, visible: bool) -> None:
        context = self._active_context(show_message=visible, complex_ok=True)
        if context is None:
            if visible:
                with signals_blocked(self.processing.chk_profile_roi):
                    self.processing.chk_profile_roi.setChecked(False)
                with signals_blocked(self.processing.chk_operations_roi):
                    self.processing.chk_operations_roi.setChecked(False)
            return
        _, window = context
        window.show_roi(visible)
        for checkbox in (
            self.processing.chk_profile_roi,
            self.processing.chk_operations_roi,
        ):
            with signals_blocked(checkbox):
                checkbox.setChecked(visible)
        if not visible and self.processing.chk_alignment_roi.isChecked():
            with signals_blocked(self.processing.chk_alignment_roi):
                self.processing.chk_alignment_roi.setChecked(False)
        elif visible and not self.processing.chk_alignment_roi.isChecked():
            with signals_blocked(self.processing.chk_alignment_roi):
                self.processing.chk_alignment_roi.setChecked(True)

    def save_active_roi_view(self) -> None:
        context = self._active_context(complex_ok=True)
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
        self._schedule_modified_marker()
        self.processing.set_roi_view_saved(True)
        self.statusBar().showMessage(
            f"Saved view from {item.name}: "
            f"x={x_range}, y={y_range}."
        )

    def _json_setting(self, key: str) -> dict:
        """A dictionary kept as JSON in the settings ({} when missing or
        unreadable)."""
        value = self.settings.value(key, "")
        if isinstance(value, dict):
            return dict(value)
        if not isinstance(value, str) or not value:
            return {}
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(decoded) if isinstance(decoded, dict) else {}

    def _image_display_defaults(self) -> dict:
        """Load the persisted image-window display preferences."""
        return self._json_setting(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)

    def _grabbed_display_settings(self) -> dict:
        """What Grab default kept for Apply settings ({} before any grab)."""
        return self._json_setting(GRABBED_DISPLAY_SETTINGS_KEY)

    def grab_active_display_settings(self) -> None:
        """Grab default: keep the active image window's display range
        (H_low, H_high) with its Lock tick, its colormap, 1:1 and Tight, for
        Apply settings. New windows are not changed by it."""
        context = self._active_context(complex_ok=True)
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
        grabbed = display.grab_display_settings()
        name = item.name if item is not None else "the active image"
        grabbed["source_name"] = name
        self.settings.setValue(
            GRABBED_DISPLAY_SETTINGS_KEY,
            json.dumps(grabbed, sort_keys=True),
        )
        self.settings.sync()
        self.processing.set_image_display_defaults_available(True)
        self.notify(f"Grabbed the range, Lock, colormap, 1:1 and Tight of {name}.")

    def _visible_stack_display_windows(self) -> list[StackDisplayWindow]:
        displays = []
        for _display_id, window in self._all_stack_display_entries():
            try:
                if window.isVisible():
                    displays.append(window)
            except RuntimeError:
                continue
        return displays

    def apply_grabbed_display_settings(self, all_visible: bool = False) -> None:
        """Apply settings (⇧C): give the active image window, whatever image
        it shows, what Grab default kept. ``all_visible`` (Shift-click on the
        button): every visible image window."""
        grabbed = self._grabbed_display_settings()
        if not grabbed:
            QMessageBox.information(
                self,
                "No grabbed settings",
                "Grab the settings of an image window (Grab default) "
                "before applying them.",
            )
            return
        if all_visible:
            displays = self._visible_stack_display_windows()
            if not displays:
                QMessageBox.information(
                    self,
                    "No visible image windows",
                    "There are no visible image windows to update.",
                )
                return
        else:
            context = self._active_context(complex_ok=True)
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
            display.apply_grabbed_display_settings(grabbed)
        if all_visible:
            self.notify(
                f"Applied the grabbed settings to {len(displays)} visible "
                "image window(s)."
            )
        else:
            item = self.experiment.get(str(displays[0].item_id))
            self.notify(
                "Applied the grabbed settings to "
                f"{item.name if item is not None else 'the active image'}."
            )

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
        context = self._active_context(complex_ok=True)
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
        interactive = [
            window for window in self.interactive_xmcd_windows if window.isVisible()
        ]
        for display in [*self._visible_stack_display_windows(), *interactive]:
            item = self.experiment.get(str(display.item_id)) or self._interactive_xmcd_items.get(
                str(display.item_id)
            )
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
                        f"{window.own_title or item.name}  "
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
        # Two windows of one image: one text for both linked the last.
        labels = [
            f"{label}  (window {labels[:index + 1].count(label)})" if labels.count(label) > 1 else label
            for index, label in enumerate(labels)
        ]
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
        target_id = candidates[labels.index(selected)][1]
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
        self._refresh_linked_badges()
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
        self._refresh_linked_badges()

    def _unlink_other_units(self, key: str) -> None:
        """Only images with the same x and y units can be linked: when one
        gets others (Set scaling, SetScale), the link ends, or the other
        window went to places its image does not have."""
        pair = []
        for linked_key in (key, self._linked_views.get(key, "")):
            window = self._stack_display_for_key(linked_key)
            item = self.experiment.get(str(window.item_id)) if window is not None else None
            if item is None or item.stack is None:
                return
            pair.append(item)
        first, second = pair
        if all(first.stack.axis_units(axis) == second.stack.axis_units(axis) for axis in ("x", "y")):
            return
        self._unlink_view(key)
        message = f"Unlinked the views of {first.name} and {second.name}: their axes are in different units now."
        # After the message of what changed the units.
        defer_call(self, lambda: self.notify(message, 8000), 0)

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
        self._refresh_linked_badges()

    def _clear_all_linked_views(self) -> None:
        for item_id in list(self._linked_views):
            self._unlink_view(item_id)
        self._linked_views.clear()
        self.processing.set_linked_view_active(False)

    def _refresh_linked_badges(self) -> None:
        """Each image window's badge says whether its view is linked:
        "Active/L" on the active window, "L" on the others."""
        for key, window in self._all_stack_display_entries():
            partner = self._stack_display_for_key(self._linked_views.get(str(key), ""))
            item = (
                self.experiment.get(str(partner.item_id))
                if partner is not None
                else None
            )
            window.set_linked_indicator(item.name if item is not None else None)

    def _on_linked_view_range_changed(self, source_id: str) -> None:
        if self._syncing_linked_view:
            return
        target_id = self._linked_views.get(str(source_id))
        source = self._stack_display_for_key(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if source is None or target is None:
            return
        if getattr(source, "is_exporting_figure", False):
            return  # laid out at an export size for a moment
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

    def show_active_line_roi(self, visible: bool) -> None:
        context = self._active_line_profile_source(show_message=visible)
        if context is None:
            if visible:
                with signals_blocked(self.processing.chk_line_roi):
                    self.processing.chk_line_roi.setChecked(False)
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
        context = self._active_context(show_message=show_message, complex_ok=True)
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

    @staticmethod
    def _distance_axis_attrs(item: ExperimentItem, start_xy=None, end_xy=None) -> dict:
        return {"long_name": "distance", "units": item.stack.distance_units(start_xy, end_xy)}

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
            lambda rect, i=item_id, t=window: self._show_region_statistics(i, rect, t),
            first=True,
        )
        viewer.marquee.add_action(
            "Apply saved ROI",
            lambda _rect, i=item_id, t=window: self._apply_saved_rect_roi(i, t),
            first=True,
            enabled=self._has_saved_rect_roi,
        )
        viewer.add_rect_action(
            "Save ROI",
            lambda rect, i=item_id, t=window: self._save_rect_roi(i, rect, t),
            first=True,
        )
        viewer.add_region_action(
            "Z-profile",
            lambda i=item_id, t=window: self._z_profile_for_window(i, t),
            first=True,
        )
        viewer.add_context_action(
            "Save current view",
            lambda i=item_id, t=window: self._save_current_view(i, t),
        )
        viewer.add_context_action(
            "Apply saved ROI",
            lambda i=item_id, t=window: self._apply_saved_rect_roi(i, t),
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
        # Igor's Show source data: the dataset, selected in the Data Browser.
        viewer.add_context_action(
            "Show source data",
            lambda i=item_id: self.show_source_data(i),
        )
        viewer.add_context_action(
            "Slice viewer",
            lambda i=item_id: self.open_slice_viewer([i]),
            update=lambda action, i=item_id: action.setVisible(
                bool(self.workspace.stacks_among([i]))
            ),
        )
        # Igor's Export Graphics, in place of pyqtgraph's Export…, which
        # exported at the window's size in screen pixels.
        viewer.add_context_action(
            "Export graphics…",
            lambda target=window: self.export_graphics(target),
            update=lambda action: show_shortcut_hint(
                action,
                self._effective_command_shortcuts().get("export_graphics", ""),
            ),
        )
        # Complex data only (hidden for real images): Show as ▸ Extract to
        # dataset… of this window.
        viewer.add_context_action(
            "Extract to dataset…",
            lambda target=window: self.extract_complex_parts(target),
            update=lambda action, target=window: action.setVisible(
                bool(getattr(target, "is_complex", False))
            ),
        )
        viewer.add_context_action(
            "Remove phase ramp…",
            lambda target=window: self.remove_phase_ramp(target),
            update=lambda action, target=window: action.setVisible(
                bool(getattr(target, "is_complex", False))
            ),
        )
        viewer.scene().contextMenu = []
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

    # ----------------------------------------------------------- complex data
    def _complex_target(self, window=None):
        """The complex dataset to extract from and its image window: the
        window given, else the active one."""
        if window is None:
            context = self._active_context(show_message=False, complex_ok=True)
            window = context[1] if context is not None else None
        item = (
            self.experiment.get(str(window.item_id))
            if isinstance(window, StackDisplayWindow)
            else None
        )
        if item is None or item.stack is None or not complex_data.is_complex(item.stack.data):
            return None
        return item, window

    def extract_complex_parts(self, window=None) -> list[ExperimentItem]:
        """Show as ▸ Extract to dataset…: real datasets of the magnitude,
        magnitude squared, real or imaginary part, or phase of a complex
        dataset (the window's, else the active one), with its axes; 4D data
        as other operations (the chunk shown, or All chunks). Returns the
        datasets made."""
        title = "Extract to dataset"
        target = self._complex_target(window)
        if target is None:
            QMessageBox.information(
                self,
                title,
                "Bring the image window of a complex dataset to the front first.",
            )
            return []
        item, display = target
        if item.kind == "backup":
            QMessageBox.information(
                self, "Backup is protected", "Make a copy of regular data for processing."
            )
            return []
        dialog = ExtractComplexDialog(
            item.name,
            selected=complex_data.selected_components(display.complex_view),
            degrees=display.phase_degrees,
            unwrap=display.unwrap_phase,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return []
        degrees, unwrap = dialog.degrees(), dialog.unwrap()
        made: list[ExperimentItem] = []
        QApplication.setOverrideCursor(wait_cursor())
        try:
            for part in dialog.parts():
                result = self._per_chunk(
                    item,
                    lambda stack, part=part: complex_data.extract_stack(
                        stack, part, degrees=degrees, unwrap=unwrap,
                        source_name=item.name,
                    ),
                )
                details = {"part": part}
                if part == "phase":
                    details["phase_units"] = complex_data.phase_units(degrees)
                    details["unwrapped"] = bool(unwrap)
                self._record_image_operation(
                    result,
                    item,
                    "extract_complex_part",
                    function_name="complex_data.extract_stack",
                    **details,
                )
                # 4D data (All chunks) come back under the source's name.
                name = complex_data.extract_name(
                    item.name, part, degrees=degrees, unwrap=unwrap
                )
                made.append(
                    self._save_derived_image(result, name=name, kind="Complex part")
                )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
        finally:
            QApplication.restoreOverrideCursor()
        if made:
            self._mark_experiment_dirty("extract_complex_parts")
            for saved in made:
                self.display_experiment_item(saved.item_id)
            self.statusBar().showMessage(
                f"Extracted {', '.join(saved.name for saved in made)} from {item.name}."
            )
        return made

    def remove_phase_ramp(self, window=None) -> bool:
        """Show as ▸ Remove phase ramp…: multiply each layer of a complex
        dataset (the window's, else the active one) by e^(−iφ), φ the phase
        ramp a·x + b·y + c (or the offset c only) fitted to it, in place
        with a backup. True when it was removed."""
        title = "Remove phase ramp"
        target = self._complex_target(window)
        if target is None:
            QMessageBox.information(
                self,
                title,
                "Bring the image window of a complex dataset to the front first.",
            )
            return False
        item, display = target
        if item.kind == "backup":
            QMessageBox.information(
                self, "Backup is protected", "Make a copy of regular data for processing."
            )
            return False
        dialog = PhaseRampDialog(
            item.name, roi_available=display.viewer.has_roi(), parent=self
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        plane, weighted, all_layers = dialog.plane(), dialog.weighted(), dialog.all_layers()
        region = (
            item.stack.physical_roi_to_pixel(display.viewer.get_roi_bounds())
            if dialog.use_roi()
            else None
        )
        fits_by_chunk: dict[int, list[dict]] = {}

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack) -> ImageStack:
            result, fits = complex_data.remove_phase_ramp_stack(
                stack,
                plane=plane,
                weighted=weighted,
                region=region,
                apply_all_layers=all_layers,
                current_index=layer,
            )
            info = stack.chunk_info
            fits_by_chunk[info.index if info is not None else 0] = fits
            return result

        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = self._per_chunk(item, run, in_place=True)
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
            return False
        finally:
            QApplication.restoreOverrideCursor()
        if not self._ensure_processing_backup(item, display):
            return False
        fits = [fits_by_chunk[index] for index in sorted(fits_by_chunk)]
        self._record_image_operation(
            result,
            item,
            "remove_phase_ramp",
            function_name="complex_data.remove_phase_ramp_stack",
            removed="ramp and offset" if plane else "offset",
            weighted_by_magnitude=weighted,
            fit_region_px=list(region) if region is not None else "whole image",
            apply_to="all_layers" if all_layers else "current_layer",
            current_layer=int(layer),
            fits=fits[0] if len(fits) == 1 else fits,
        )
        self._replace_active_processed_stack(item, display, result)
        shown = fits[0][0] if fits and fits[0] else None
        if shown is not None and len(fits) == 1 and len(fits[0]) == 1:
            detail = (
                f": a = {shown['a_rad_per_px']:.4g}, b = {shown['b_rad_per_px']:.4g} "
                f"rad/px, offset {shown['offset_rad']:.4g} rad"
                if plane
                else f": offset {shown['offset_rad']:.4g} rad"
            )
        else:
            detail = " layer by layer (the fits are in the History)"
        self.statusBar().showMessage(
            f"Removed the phase {'ramp' if plane else 'offset'} of {item.name}"
            f"{detail}{self._backup_note(item)}."
        )
        return True

    def combine_selected_as_complex(self, item_ids=None) -> ExperimentItem | None:
        """Combine as complex…: one complex dataset from two real image
        datasets of the same size and axes selected in the Data Browser,
        as real + i · imaginary or magnitude · e^(i · phase)."""
        title = "Combine as complex"
        if not isinstance(item_ids, (list, tuple)):
            item_ids = self.workspace.selected_item_ids()
        items = [
            item
            for item in (self.experiment.get(str(item_id)) for item_id in item_ids)
            if item is not None and item.is_image and item.stack is not None
        ]
        if len(items) != 2 or len(item_ids) != 2:
            QMessageBox.information(
                self,
                title,
                "Select exactly two image datasets in the Data Browser: the "
                "real and imaginary parts, or the magnitude and the phase.",
            )
            return None
        for item in items:
            if complex_data.is_complex(item.stack.data):
                QMessageBox.information(
                    self, title, f"{item.name} already holds complex values."
                )
                return None
        dialog = CombineComplexDialog(items, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        first_id, second_id = dialog.item_ids()
        if first_id == second_id:
            QMessageBox.warning(
                self, title, "Choose two different datasets."
            )
            return None
        by_id = {item.item_id: item for item in items}
        first, second = by_id[first_id], by_id[second_id]
        mode, degrees = dialog.mode(), dialog.degrees()
        first_stack, second_stack = first.full_stack, second.full_stack
        if mode == "magnitude_phase":
            negatives = complex_data.negative_count(first_stack.data)
            if negatives:
                answer = QMessageBox.question(
                    self,
                    title,
                    f"{first.name} has {negatives} negative value(s). A "
                    "negative magnitude turns the phase by π. Combine anyway?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return None
        try:
            result = complex_data.combine_stacks(
                first_stack, second_stack, mode,
                degrees=degrees, name=dialog.name() or None,
            )
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return None
        details = {
            "mode": mode,
            "second": source_metadata(
                second,
                data_browser_path=self.experiment.item_path(second.item_id),
            ),
        }
        if mode == "magnitude_phase":
            details["phase_units"] = complex_data.phase_units(degrees)
        self._record_image_operation(
            result,
            first,
            "combine_as_complex",
            function_name="complex_data.combine_stacks",
            **details,
        )
        remember_raw_files(result, [first, second])
        saved = self._save_derived_image(result, name=result.name, kind="Complex")
        self._mark_experiment_dirty("combine_as_complex")
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Combined {first.name} and {second.name} as {saved.name}."
        )
        return saved

    def show_source_data(self, item_id: str) -> None:
        """Igor's Show source data: the Data Browser comes to the front
        (shown again if minimized) with the image's dataset selected, the
        folders on the way to it expanded and its row scrolled into view."""
        item = self.experiment.get(str(item_id))
        if item is None:
            self.statusBar().showMessage(
                "This image's dataset is no longer in the experiment."
            )
            return
        if not self.isVisible():
            self.show()
        self._bring_window_to_front(self)
        if not self.workspace.show_dataset(item.item_id):
            self._refresh_browser()  # no row yet: build the tree again
            if not self.workspace.show_dataset(item.item_id):
                return
        self.statusBar().showMessage(
            f"Selected {self.experiment.item_path(item.item_id)} in the "
            "Data Browser."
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

    def _region_target(self, item_id: str, window=None):
        """The dataset and its image window: ``window``, the one whose menu
        asks, else the active one when it shows the dataset, or its first."""
        item = self.experiment.get(str(item_id))
        display = window if window is not None else self._target_for_id(item_id)[1]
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

    def _save_rect_roi(self, item_id: str, rect, window=None) -> None:
        """Make the rectangle this image's ROI and remember it app-wide."""
        target = self._region_target(item_id, window)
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

    def _apply_saved_rect_roi(self, item_id: str, window=None) -> None:
        saved = self.experiment.metadata.get(SAVED_RECT_ROI_METADATA_KEY)
        target = self._region_target(item_id, window)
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

    def _show_region_statistics(self, item_id: str, rect, window=None) -> None:
        """Igor's Print ROI stats: WaveStats of the region on the shown layer."""
        target = self._region_target(item_id, window)
        if target is None or rect is None:
            return
        item, display = target
        try:
            # Complex data: of the part the window shows (named so).
            stats = region_statistics(
                self._values_stack(item, display),
                self._rect_tuple(rect),
                int(display.current_index),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "ROI stats", str(exc))
            return
        text = format_region_statistics(stats, self._part_name(item, display))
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
            # The pixels kept, after the trim to even sizes or a square (the
            # region drawn alone did not say which).
            "kept_pixels": {
                axis: [
                    int(np.argmin(np.abs(np.asarray(getattr(item.stack, f"{axis}_coords")) - value)))
                    for value in (float(getattr(result, f"{axis}_coords")[0]), float(getattr(result, f"{axis}_coords")[-1]))
                ]
                for axis in ("x", "y")
            },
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

    def _save_current_view(self, item_id: str, window=None):
        """Save the visible part of the image (all layers) as a new image."""
        target = self._region_target(item_id, window)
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
            # The pixels the analysis takes: those whose centres lie in the
            # rectangle (the record named every pixel the rectangle touches).
            roi_px = mask_pixel_bounds(mask) or item.stack.physical_roi_to_pixel(roi_phys)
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
        parent_id: str | None = None,
    ) -> ExperimentItem:
        """Save a profile in the current folder (or ``parent_id``)."""
        item = self.experiment.add_profile(
            profile,
            name=name,
            kind=kind,
            parent_id=parent_id or self.experiment.current_folder_id,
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
        self._show_stack_in_windows(item)
        self._refresh_slice_viewers({item.item_id})
        # Arrows on another map's window that take this one as their angles.
        self._refresh_arrow_maps({item.item_id})
        self._sum_rules_follow_sources()
        if item.item_id == self.active_window_id:
            self._sync_processing_target()
        # Its own profiles follow, whichever image is in front (the others
        # follow the frame changes sent there).
        for window, plot in (
            (self.z_profile_window, self.plot_z_profile),
            (self.line_slice_window, self.plot_line_slice),
        ):
            if (
                window is not None
                and window.isVisible()
                and self._profile_window_source_id(window) == item.item_id
            ):
                display = self._display_for_profile_window(window)
                if display is not None:
                    plot(show_errors=False, bring_to_front=False, source_display=display)
        self._refresh_profile_comparisons({item.item_id})
        self._refresh_profile_overviews({item.item_id})

    # ------------------------------- 4D: the 4D data processing panel
    def _active_4d_context(self, title: str):
        """The active 4D dataset and its window, or None (with a message)."""
        context = self._active_context(complex_ok=True)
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
        self._keep_view_for_restore(item)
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
        self._keep_view_for_restore(item)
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
        QApplication.setOverrideCursor(wait_cursor())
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
            **(circular_mean_record(item.stack) if how == "mean" else {}),
        )
        suffix = "tavg" if how == "mean" else "tsum"
        saved = self._save_derived_image(
            result, name=f"{item.name}_{suffix}", kind=title.lower()
        )
        angles = self._angles_note(item.stack) if how == "mean" else ""
        self.statusBar().showMessage(f"{title} of {item.name} as {saved.name}{angles}.")

    def _selection_region(
        self, item: ExperimentItem, display, title: str, *, quiet: bool = False, off_image: bool = False
    ):
        """(mask, geometry metadata, physical bounds) of the image window's
        selection, or None (with a message unless ``quiet``); of one without
        pixels only where ``off_image`` allows it."""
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
        if geometry is None or not (np.any(mask) or off_image):
            if not quiet:
                QMessageBox.information(self, title, "The selection contains no pixels.")
            return None
        if selection_type == "rectangle":
            roi_phys = display.viewer.get_roi_bounds()
            roi_px = mask_pixel_bounds(mask) or item.stack.physical_roi_to_pixel(roi_phys)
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
        QApplication.setOverrideCursor(wait_cursor())
        # Complex data: of the part the window shows (the name says which).
        part = self._shown_part(item, display)
        try:
            result = chunk_ops.tz_map(item.full_stack, mask, statistic=mode, part=part)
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
            **self._part_details(item, display),
        )
        saved = self._save_derived_image(
            result, name=f"{self._part_name(item, display)}_tz", kind="t-z map"
        )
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
        remember_raw_files(result, items)
        self._record_image_operation(
            result,
            items[0],
            "combine_stacks",
            function_name="combine_stacks",
            # Each with how its images lie, as the chunks' history is the
            # first stack's.
            sources=[
                {
                    **source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id)),
                    **image_frame_record(item.stack),
                }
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
        differing = result.data_array.attrs[chunk_ops.CHUNKS_METADATA_KEY][-1]["axes_from_first"]
        axes = f", with the {', '.join(differing)} values of {items[0].name}" if differing else ""
        self.statusBar().showMessage(
            f"Combined {count} stacks into the 4D dataset {saved.name}{axes}."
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
        if self._windows_get_new_stack:
            return  # sent again when all have it: _show_stack_in_windows
        self._sync_linked_frame(source_display_id or item_id, index)
        self._live_profiles_follow_layer(str(item_id))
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

    def _on_display_roi_changed(self, item_id: str) -> None:
        item_key = str(item_id)
        self._schedule_sum_rules_update(item_key)
        self._reference_fit_roi_changed(item_key)
        if item_id == self.active_window_id:
            _, display = self._target_for_id(item_id)
            if display is not None:
                visible = display.viewer.has_roi()
                for checkbox in (
                    self.processing.chk_profile_roi,
                    self.processing.chk_operations_roi,
                ):
                    with signals_blocked(checkbox):
                        checkbox.setChecked(visible)
                if (
                    not visible
                    and self.processing.chk_alignment_roi.isChecked()
                ):
                    with signals_blocked(self.processing.chk_alignment_roi):
                        self.processing.chk_alignment_roi.setChecked(False)
                elif (
                    visible
                    and not self.processing.chk_alignment_roi.isChecked()
                ):
                    with signals_blocked(self.processing.chk_alignment_roi):
                        self.processing.chk_alignment_roi.setChecked(True)
                pending = self._pending_profile_after_draw.get(item_key)
                if (
                    pending in {"z", "stxm_od", "stxm_fit"}
                    and not bool(getattr(display.viewer, "_draw_drag_active", False))
                    and display.viewer.drawing_mode() is None
                ):
                    self._pending_profile_after_draw.pop(item_key, None)
                    if pending == "stxm_fit":
                        # The Reference fit window follows the ROI itself.
                        return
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

    def _on_display_line_finished(
        self,
        item_id: str,
        drawn_in: StackDisplayWindow | None = None,
    ) -> None:
        """A line is drawn in an image window (``drawn_in``, where it can be
        one of several of the image).

        The window is given, not asked of ``self.sender()``: PyQt keeps the
        sender of a slot in one place for all threads, and a calculation
        that ended meanwhile left an older one there, of a dialog that was
        deleted since: Python crashed (found 2026-12-14)."""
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
        if drawn_in is not None and drawn_in.item_id == item_id:
            display = drawn_in  # of two windows of the image, the one with the line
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

    def restore_original_stack(self) -> None:
        context = self._active_context(complex_ok=True)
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
        if self._saving or self._chunk_runs:  # behind its own dialog
            event.ignore()
            return
        # A PCA window closes only when its run has stopped: the others were
        # gone then, and athina went on without any.
        pca_windows = (*self.spectral_pca_windows, *self.pca_background_windows)
        if (self._alignment_running or self._xmld_fit_thread is not None
                or any(window.is_running for window in pca_windows)):
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction, XMLD fitting or a PCA to finish, or cancel it, "
                "before closing athina.",
            )
            event.ignore()
            return
        # Fit maps, moment maps, a reference fit… still working: quitting
        # dropped their results without a word.
        running = list(self._background_calls)  # taken out when each ends
        if running and not self._suppress_close_save_prompt:
            answer = QMessageBox.question(
                self,
                "Work still running",
                f"{len(running)} task(s) still running in the background (see "
                "Window > Background Tasks) will be lost. Quit anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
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
        self._updates_on_close()
