"""The main window of athina, the Data Browser: it holds the experiment and
opens every other window.

This file builds the window (its state, panels and menus, what each button of
the panels starts, the Preferences), keeps track of the image windows (which
one is active, opening and closing them) and shows everywhere that a dataset
changed. What most menus and buttons start is in the parts below: MainWindow
takes their methods, so ``self`` is the main window in all of them. No name may
stand in two parts (tests/test_source_checks.py).

Experiments and files:

- app_experiment_files: New, Open, Browse, Revert, Save, autosave
- app_unsaved_changes: whether anything is unsaved, and asking before it is lost
- app_layout: the windows an experiment is saved with
- app_loading: loading data files, files dropped, downloads from a cloud drive
- app_scans: the scan list (File > Scan List…), importing a scan as a stack
- app_export: File > Export
- app_updates: new versions of athina

Datasets and folders:

- app_data_browser: making, renaming, moving, duplicating and removing them
- app_browser_window: closing the Data Browser and opening it again (⌘B)
- app_notes: metadata, notes and notebooks
- app_user_data: UserData, the folder for what the user writes
- app_scan_notes: the experiment's copy of the notes on scans
- app_data_editor: Edit data
- app_scaling: Set Dataset Scaling, and what follows an image to new axes
- app_lateral_size: Set Equal Lateral Dimensions
- app_backups: the backup before processing, and Restore from backup
- app_consoles: the Python and Igor consoles, Make/Edit data, Jupyter

Images and stacks:

- app_processing: how every operation runs, and how its result is kept
- app_image_operations: average, rotate, bin, normalise, filter…
- app_repeat_processing: the steps of one dataset repeated on others
- app_stack_editing: making stacks, inserting, extracting, removing layers
- app_chunks: 4D data
- app_complex_data: complex data
- app_alignment: drift correction
- app_image_tools: PCA, particles, FFT filter, Rotate, angle histogram, RGB
- app_band_tools: second derivative and curvature, angles to k
- app_slice_viewer: the Slice Viewer
- app_overlay: two images on each other
- app_stitch_images: images of neighbouring regions as one large map

Image windows:

- app_image_views: Save and Apply view, Grab default and Apply settings
- app_linked_views: two windows with one zoom and one cursor
- app_regions: areas and lines on images, and the marquee's menu
- app_measurement: Measure, and cursor A
- app_drawing: the drawing tools
- app_saved_graphs: Save Graph and Saved Graphs
- app_figures: New Figure and Figures, the pages for a paper

Profiles and spectra:

- app_profiles: the live line, plane, Z and T profiles
- app_xps_profiles: XPS profiles and their energy scale
- app_profile_curves: other curves on a profile's graph, and Compare
- app_profile_results: what the 1D operations make of a profile
- app_saved_profiles: saved profiles, and their marks on the image
- app_peak_fit: Peak fitting, Quantify, Calibrate, Fit maps
- app_sets: sets of spectra
- app_stitch: Stitch Spectra, overlapping spectra as one

Magnetism and STXM:

- app_xmcd: XMC(L)D, calculations with two images, domains
- app_xmld: XMLD fitting
- app_magnetization: the magnetization map of a stack of XMCD images
- app_arrow_map: the arrow map
- app_sum_rules: the XMCD sum rules
- app_moment_fit: the fit of one pixel of moment maps
- app_stxm, app_stxm_fit: optical density, element map, reference fit

Windows, menus and commands:

- app_subject_menus, app_window_menus, app_menu_arrangement: the menus
- app_commands: Search Commands (⌘K) and the keyboard shortcuts
- app_macros: the user's own functions, in the Macros menu
- app_operations_windows: the windows of the operation panels
- app_spaces: Spaces
- app_edit_undo: Edit > Undo and Redo
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import re
import uuid
import weakref

import numpy as np
from PyQt6.QtCore import QEvent, Qt, QTimer, pyqtSignal
from PyQt6 import sip
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMenu, QMessageBox

from pyathina.app_subject_menus import SubjectMenusMixin
from pyathina.app_menu_arrangement import MenuArrangementMixin
from pyathina.app_lateral_size import LateralSizeMixin
from pyathina.app_repeat_processing import RepeatProcessingMixin
from pyathina.formatting import axis_unit
from pyathina.analysis import (
    ANALYSIS_ANNOTATION_KEY,
    ANALYSIS_METADATA_KEY,
    get_analysis_metadata,
)
from pyathina.experiment import Experiment, ExperimentItem
from pyathina.angle_histogram import AngleHistogramWindow
from pyathina.rgb_composite import RGBCompositeWindow
from pyathina.domain_polar import DomainPolarPlotWindow
from pyathina.experiment_versions import FileVersion
from pyathina.fft_filter import FFTFilterWindow
from pyathina.file_checks import is_folder
from pyathina.image_rotation import ImageRotationWindow
from pyathina.info_cursor import log_axes
from pyathina.pca_background import PCABackgroundWindow
from pyathina.figure_clipboard import install_figure_copy_shortcut
from pyathina.qt_exit import install_application_event_filter
from pyathina import complex_data, graph_dialogs, number_boxes, plain_text, qt_gc
from pyathina.app_arrow_map import ArrowMapMixin
from pyathina.app_drawing import DrawingMixin
from pyathina.app_edit_undo import EditUndoMixin
from pyathina.app_magnetization import MagnetizationMixin
from pyathina.app_peak_fit import PeakFitMixin
from pyathina.app_sets import SetsMixin
from pyathina.app_slice_viewer import SliceViewerMixin
from pyathina.app_stitch import StitchMixin
from pyathina.app_stxm_fit import STXMFitMixin
from pyathina.app_moment_fit import MomentFitMixin
from pyathina.app_sum_rules import SumRulesMixin
from pyathina.app_updates import UpdatesMixin
from pyathina.app_window_menus import MENU_CONTEXT_EVENTS, WindowMenusMixin
from pyathina.app_xmld import XMLDFitMixin
from pyathina.ui_features import defer_call
from pyathina.settings import app_settings
from pyathina.plot_defaults import set_plot_defaults
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.theme import apply_appearance
from pyathina.window_placement import (
    fit_on_screen,
    install_dialog_placement,
    place_beside,
    show_remembered,
)
from pyathina.shortcut_cheatsheet import ShortcutCheatsheet
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.window_titles import OwnTitle
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from pyathina.notebook_window import NotebookWindow
from pyathina.particle_analysis import ParticleAnalysisWindow
from pyathina.app_band_tools import BandToolsMixin
from pyathina.processing import available_worker_count
from pyathina.profileviewer import SavedProfileWindow
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.saved_profile_registry import SavedProfileWindowRegistry
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import (
    JupyterKernelController,
    PythonConsoleWindow,
    SessionChangeBridge,
)
from pyathina.theme import configure_plot_theme
from pyathina.ui_features import TaskCenterWindow, ToastLabel
from pyathina.cloud_files import BackgroundDownload
from pyathina.workers import BackgroundCall
from pyathina.workspace import (
    ExperimentBrowserWindow,
    IndividualProcessingWindow,
    FolderNoteDialog,
    MetadataDialog,
    OneDOperationsPanel,
    OneDOperationsWindow,
    FourDProcessingWindow,
    ProcessingPanel,
    ProcessingWindow,
    StackDisplayWindow,
    WorkspaceDock,
)
from pyathina.xmcd import InteractiveXMCDWindow
from pyathina.xps_periodic_table import XPSPeriodicTableWindow
from pyathina.qt_signals import signals_blocked
from pyathina.app_spaces import SPACE_UTILITY_WINDOW_KEYS, SpacesMixin
from pyathina.app_alignment import AlignmentMixin
from pyathina.app_profiles import LiveProfilesMixin
from pyathina.app_figures import FiguresMixin
from pyathina.app_saved_graphs import SavedGraphsMixin
from pyathina.app_saved_profiles import SavedProfilesMixin
from pyathina.app_commands import CommandsMixin
from pyathina.app_layout import WindowLayoutMixin
from pyathina.app_operations_windows import OperationsWindowsMixin
from pyathina.app_unsaved_changes import UnsavedChangesMixin
from pyathina.app_experiment_files import RECENT_EXPERIMENTS_SETTINGS_KEY, ExperimentFilesMixin
from pyathina.app_loading import LoadingMixin
from pyathina.app_macros import MacrosMixin
from pyathina.app_scans import ScansMixin
from pyathina.app_export import ExportMixin
from pyathina.app_browser_window import BrowserWindowMixin
from pyathina.app_data_browser import DataBrowserMixin
from pyathina.app_notes import NotesMixin
from pyathina.app_scan_notes import ScanNotesMixin
from pyathina.app_user_data import UserDataMixin
from pyathina.app_scaling import ScalingMixin
from pyathina.app_backups import BackupsMixin
from pyathina.app_processing import ProcessingMixin
from pyathina.app_complex_data import ComplexDataMixin
from pyathina.app_image_operations import ImageOperationsMixin
from pyathina.app_stack_editing import StackEditingMixin
from pyathina.app_chunks import ChunksMixin
from pyathina.app_measurement import MeasurementMixin
from pyathina.app_regions import RegionsMixin
from pyathina.app_image_views import IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY, ImageViewsMixin
from pyathina.app_linked_views import LinkedViewsMixin
from pyathina.app_image_tools import ImageToolsMixin
from pyathina.app_xmcd import XMCDMixin
from pyathina.app_stxm import STXMMixin
from pyathina.app_data_editor import DataEditorMixin
from pyathina.app_consoles import ConsolesMixin
from pyathina.app_overlay import OverlayMixin
from pyathina.app_stitch_images import StitchImagesMixin
from pyathina.app_xps_profiles import XPSProfilesMixin
from pyathina.app_profile_curves import ProfileCurvesMixin
from pyathina.app_profile_results import ProfileResultsMixin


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
    OverlayMixin,
    StitchImagesMixin,
    BandToolsMixin,
    PeakFitMixin,
    STXMFitMixin,
    UpdatesMixin,
    SetsMixin,
    SumRulesMixin,
    MomentFitMixin,
    DrawingMixin,
    WindowMenusMixin,
    BrowserWindowMixin,
    EditUndoMixin,
    XMLDFitMixin,
    MagnetizationMixin,
    SpacesMixin,
    AlignmentMixin,
    LiveProfilesMixin,
    SavedProfilesMixin,
    SavedGraphsMixin,
    FiguresMixin,
    CommandsMixin,
    WindowLayoutMixin,
    OperationsWindowsMixin,
    UnsavedChangesMixin,
    ExperimentFilesMixin,
    LoadingMixin,
    ScansMixin,
    ExportMixin,
    DataBrowserMixin,
    NotesMixin,
    UserDataMixin,
    ScanNotesMixin,
    ScalingMixin,
    BackupsMixin,
    ProcessingMixin,
    ComplexDataMixin,
    ImageOperationsMixin,
    StackEditingMixin,
    ChunksMixin,
    MeasurementMixin,
    StitchMixin,
    RegionsMixin,
    ImageViewsMixin,
    LinkedViewsMixin,
    ImageToolsMixin,
    XMCDMixin,
    STXMMixin,
    DataEditorMixin,
    ConsolesMixin,
    MacrosMixin,
    XPSProfilesMixin,
    ProfileCurvesMixin,
    ProfileResultsMixin,
    QMainWindow,
):
    """Compact experiment controller for independent image windows."""

    # The list of the experiment's figures is another one: one was made,
    # renamed or deleted.
    figures_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        configure_plot_theme()
        self.setWindowTitle("athina Data Browser[*]")
        self.resize(580, 820)
        # On a laptop's screen the status bar was below the edge.
        fit_on_screen(self)

        self.settings = app_settings()
        # Preferences > Plots: what new graphs start with.
        set_plot_defaults(Preferences.load(self.settings))
        # Cmd/Ctrl+C copies the frontmost graph or image (idempotent).
        install_figure_copy_shortcut()
        install_dialog_placement()
        number_boxes.install()
        plain_text.install()
        graph_dialogs.install()
        self._init_browser_window()
        self._init_experiment_state()
        self._init_scripting()
        self._init_window_registries()
        self._init_live_profiles()
        self._init_alignment()
        self._init_xmld_fit()
        self._init_magnetization()
        self._init_arrow_map()
        self._init_slice_viewers()
        self._init_overlays()
        self._init_stitching()
        self._init_view_state()
        self._init_commands()
        self._init_macros()
        self._init_figures()
        self._init_scans()
        self._init_scan_notes()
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
        # Macros, Utilities, Window, Help. Where the menu bar is part of the window
        # (Windows, Linux) the subject menus have a row of their own below it.
        self._create_file_menu()
        self._create_edit_menu()
        # Data, Image, Drift, View, Profiles, Magnetism, STXM, Analysis.
        self._create_subject_menus()
        self._create_macros_menu()
        self._create_utilities_menu()
        self._build_command_registry()
        self._install_command_shortcuts()
        self._create_window_and_help_menus()
        for menu in self.menu_bar_menus():  # no mouse press in the Mac's own
            # A name typed in its row, or a cell, stays open for Edit: "Undo
            # Typing" there is of that.
            pressed = menu if menu is self.edit_menu else None
            menu.aboutToShow.connect(lambda pressed=pressed: number_boxes.take_typed(pressed))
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
        self._in_close_event = False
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
        self._init_windows_settle()
        self.project_path: Path | None = None
        # The version of each experiment file last read or saved here.
        self._versions_seen: dict[Path, FileVersion] = {}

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
        self.script_session.between_actions = self._script_change_bridge.in_gui_thread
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
        self.script_session.long_work = self._console_long_work
        self.script_session.files_needed = self._console_files_needed
        self.script_session.import_profile = self._active_hdf5_import_profile
        self.script_session.interpolation_order = (
            lambda: Preferences.load(self.settings).interpolation_order
        )
        self.script_session.before_saving = self._prepare_script_save
        self.script_session.file_saved = self._note_experiment_version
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
        self._init_moment_fit()
        self._init_stitch()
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
        # By w1: where the reference of Warp was set last.
        self._warp_memories: dict[str, dict] = {}
        self._interactive_xmcd_windows: dict[
            str,
            InteractiveXMCDWindow,
        ] = {}
        self._linked_views: dict[str, str] = {}
        # The image window or graph that was in front last (a weakref).
        self._last_titled_window = None
        self._init_menu_context()
        self._syncing_linked_view = False
        self._syncing_linked_frame = False
        self._windows_get_new_stack = False
        self._combination_metadata_visible = False
        self._move_undo: dict | None = None
        # By backup id: what Restore from backup gives back that the backup's
        # data do not hold (see app_backups.py).
        self._backup_window_state: dict[str, dict] = {}
        # By image: what the console took off windows that draw apart (see
        # app_consoles.py), for its Undo.
        self._own_drawings_before: dict[str, list[tuple]] = {}
        # A moment after images closed or datasets were removed, once for
        # many (see _free_memory).
        self._free_memory_timer = QTimer(self)
        self._free_memory_timer.setSingleShot(True)
        self._free_memory_timer.setInterval(300)
        self._free_memory_timer.timeout.connect(self._free_memory)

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
        if not is_folder(root_path):  # out of reach now: it stays remembered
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
            # Grab default of athina until 1.16.1 wrote over them.
            self._store_image_display_defaults(preferences)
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
        self.action_open_example = file_menu.addAction("Open Example Experiment")
        self.action_open_example.triggered.connect(self.open_example)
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
        # While they are being measured: the scans of a data folder, with notes.
        self.action_scan_list = file_menu.addAction("Scan List…")
        self.action_scan_list.triggered.connect(self.show_scan_list)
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
        self.action_load_hdf5_folder = load_hdf5_folder
        self.action_hdf_import_profile = set_hdf_import_profile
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
        # (Qt's own standard key is ⌘, on the Mac and none elsewhere.)
        self.action_preferences.setShortcut(QKeySequence("Ctrl+,"))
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
            "Search Commands…"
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
        self.favorites_menu.aboutToShow.connect(self._fill_favorites_menu)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)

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
        # (Its place before it is shown: on a narrow Data Browser at the edge
        # of the screen its window was first made beyond the screen.)
        place_beside(dialog, self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _store_image_display_defaults(self, preferences: Preferences) -> None:
        """What new image windows open with, as the Preferences say."""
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
        if self.scan_window is not None:
            self.scan_window.set_look_seconds(preferences.scan_look_seconds)
            self.scan_window.set_rules(preferences.scan_rules)
        self.autosave.configure(
            preferences.autosave_enabled, preferences.autosave_minutes
        )
        apply_appearance(
            preferences.appearance,
            plots_white=preferences.plots_white,
        )
        self._store_image_display_defaults(preferences)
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
        self.workspace.data_tree.typing_ended.connect(self._refresh_held_browser)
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
        self._init_user_data()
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
        self.workspace.message_requested.connect(self.notify)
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
        self.one_d_operations.stitch_requested.connect(self.open_stitch_spectra)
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
        self.processing.magnetization_map_requested.connect(self.open_magnetization_map)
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
        self.processing.overlay_requested.connect(self.show_overlay)
        self.processing.stitch_requested.connect(self.stitch_images)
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
        kind = event.type()
        if kind in MENU_CONTEXT_EVENTS and watched.isWidgetType():
            self._follow_front_window(watched, kind)
        if kind == QEvent.Type.KeyPress:
            line_slice = getattr(self, "line_slice_window", None)
            if line_slice is not None and line_slice.isVisible():
                try:
                    watched_window = watched.window()
                except AttributeError:
                    watched_window = None
                if (
                    watched_window is line_slice
                    and not self._key_is_typed(event)
                    and line_slice._handle_histogram_shortcut_event(event)
                ):
                    return True
            if self._handle_histogram_shortcut_for_window(watched, event):
                return True
            if self._handle_command_shortcut(watched, event):
                return True
        elif kind == QEvent.Type.WindowActivate:
            self._maybe_set_1d_operations_target(watched)
            self._note_window_used(watched)
            if isinstance(watched, (SavedProfileWindow, StackDisplayWindow)):
                self._profile_in_front = weakref.ref(watched) if isinstance(watched, SavedProfileWindow) else None
                self._select_image_in_front()
            if isinstance(watched, OwnTitle):  # for Window Title…
                self._last_titled_window = weakref.ref(watched)
                self._note_drawing_window(watched)
            if watched not in {self, self.spaces_panel}:
                key = self._space_key_for_window(watched)
                if key is not None and key not in SPACE_UTILITY_WINDOW_KEYS:
                    self._spaces_last_window = watched
                    self.spaces_panel.set_top_window(watched.windowTitle())
        elif kind == QEvent.Type.Show and watched is not self.spaces_panel:
            if watched is not self._spaces_view_shows and not event.spontaneous():
                # Opened anew: it joins the selected space (a live profile, used
                # again for the next image, stayed in that of the one before),
                # and closed now, it is closed by the user: no view brings it back.
                self._spaces_known_windows.discard(watched)
                if getattr(watched, "_hidden_by_spaces_view", False):
                    watched._hidden_by_spaces_view = False
            defer_call(watched, lambda target=watched: self._register_space_window(target), 0)
            self._mark_window_layout_dirty(watched)
        elif kind == QEvent.Type.Hide:
            self._mark_window_layout_dirty(watched)
            if not event.spontaneous():
                self._forget_drawing_window(watched)
            # Any window: one that closed has left the lists already.
            if watched.isWidgetType() and watched.isWindow():
                self._schedule_spaces_orphan_update()
        elif kind == QEvent.Type.WindowTitleChange and watched is self._spaces_last_window:
            self.spaces_panel.set_top_window(watched.windowTitle())
            self._retarget_drawing_palette()  # it says the title
        elif kind in {
            QEvent.Type.Move,
            QEvent.Type.Resize,
            QEvent.Type.WindowStateChange,
        }:
            self._mark_window_layout_dirty(watched)
        elif kind == QEvent.Type.Quit and not self._close_to_quit():
            event.ignore()
            return True
        try:
            return super().eventFilter(watched, event)
        except RuntimeError:  # the watched object was deleted meanwhile
            return False

    def _handle_histogram_shortcut_for_window(self, watched, event) -> bool:
        if event.isAutoRepeat() or self._key_is_typed(event):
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

    def notify(self, message: str, timeout_ms: int = 3500) -> None:
        self.statusBar().showMessage(str(message), timeout_ms)
        self.toast.show_message(str(message), timeout_ms)

    def _front_window(self):
        """The active window; for a command palette command, the one that
        was active before the palette opened; for an entry of the Data
        Browser's own menu bar, the one before the click on the bar."""
        if self._command_context is not None:
            front = self._command_context[0]
            if front is None or not sip.isdeleted(front):
                return front
        front = QApplication.activeWindow()
        if front is None or front is self or isinstance(front, QMenu):
            return self._window_before_menu_bar() or front
        return front

    def _focused_widget(self):
        """Like :meth:`_front_window`, for the keyboard focus."""
        if self._command_context is not None:
            focus = self._command_context[1]
            if focus is None or not sip.isdeleted(focus):
                return focus
        front = self._front_window()
        if front is not None and front is not QApplication.activeWindow():
            return front.focusWidget()
        return QApplication.focusWidget()

    def _on_datasets_changed(self, item_ids: list) -> None:
        """Datasets whose data or metadata were replaced (processing, edits,
        Set scaling): windows that show them, and do not follow an image
        window's signals, look again."""
        changed = {str(item_id) for item_id in item_ids}
        self._refresh_arrow_maps(changed)
        self._refresh_slice_viewers(changed)
        self._refresh_overlays(changed)
        self._refresh_stitching(changed)
        self._magnetization_sources_changed(changed)
        self._replot_live_profiles(changed)
        window = self.rgb_composite_window
        if (
            window is not None
            and window.isVisible()
            and changed.intersection(window.channel_ids())
        ):
            window.data_changed(changed)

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
            window.viewer.look.changed,
            window.chk_lock_levels.toggled,
            window.chk_tight_area.toggled,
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
        window.signals.drawing_started.connect(
            lambda item_id=item.item_id: self._sync_roi_ticks(item_id)
        )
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

    def activate_experiment_item(self, item_id: str) -> None:
        """Backward-compatible alias: display and activate the dataset."""
        self.display_experiment_item(item_id)

    def _on_display_closed(self, item_id: str) -> None:
        window = self.stack_display_windows.get(str(item_id))
        if window is not None:
            self._on_display_instance_closed(window)

    def _on_display_instance_closed(
        self,
        window: StackDisplayWindow,
    ) -> None:
        """Unregister one display without affecting sibling instances."""
        self._free_memory_timer.start()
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
                # The one in front stays active when another one, in the
                # background, was closed.
                replacement = (
                    self._active_stack_display_window or self.stack_display_windows.get(item_id)
                )
                if replacement is not None:
                    self._set_active_window(item_id, replacement)
            # A profile measured in the closed one goes on with the others:
            # with their layer, and their line or area where they have one.
            self._replot_live_profiles({item_id})
            return
        # What waited for an ROI or a line here is off: one drawn after the
        # image was opened again ran a background removal given up before.
        self._pending_profile_after_draw.pop(item_id, None)
        self._give_up_waiting_background(item_id)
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
            # Not shown again, whatever hid it: another image has its own.
            self._clear_1d_operations_target_if(xps_window)
            xps_window.deleteLater()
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

    def _free_memory(self) -> None:
        """Closed image windows kept their stacks in memory, removed or of an
        experiment closed since, until the garbage collector came to them:
        after many minutes of work, and never while athina was idle. (So do
        lines of the Igor console the waves they changed.) Not during a
        save, a dialog or a drag, but a moment after it."""
        if self._saving or not qt_gc.collect_all():
            self._free_memory_timer.start()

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
        # (With a drift reference typed the layer above is None: Shown put
        # that of the image's other window.)
        self.processing.set_stxm_frame(window.current_index)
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
            self.statusBar().show_here(f"Viewing protected backup: {item.name}")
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
        # (With a drift reference typed the layer above is None: Shown put
        # that of the image's other window.)
        self.processing.set_stxm_frame(window.current_index)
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
        # (None in the Data Browser while an interactive window's preview is
        # active: the image active before stayed marked there.)
        self._update_browser_active_item(item_id)
        if not already:
            # (A new window tells of itself again as it comes to the front:
            # that wiped out what its tool had to say.)
            self.statusBar().show_here(f"Operations target: {item.name}")

    def _update_browser_active_item(self, item_id: str) -> None:
        """Update active styling without touching accessible selection state."""
        if self.workspace.naming_a_row_of(self.experiment):
            self._refresh_browser()  # waits, and marks the row then
        else:
            self.workspace.set_active_item(item_id)
        self._select_image_in_front()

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

    @contextmanager
    def one_browser_refresh(self):
        """Save many datasets in a row with one refresh of the Data Browser
        (and of what follows it) at the end, not one per dataset."""
        self._browser_hold += 1
        try:
            yield
        finally:
            self._browser_hold -= 1
            self._refresh_held_browser()

    def _refresh_held_browser(self) -> None:
        """The refresh that waited for the end of :meth:`one_browser_refresh`,
        or of a name typed in its row."""
        held = self._browser_held
        if not self._browser_hold and held is not None:
            self._browser_held = None
            self._refresh_browser(select_id=held[0])

    def _refresh_browser(self, select_id: str | None = None) -> None:
        naming = self.workspace.naming_a_row_of(self.experiment)
        if naming:
            # Its row stays the selected one: a command given next is about it,
            # not about what a load that ended meanwhile brought.
            select_id = None
        # Once, at the end (the last selection asked for).
        if self._browser_hold or naming:
            if select_id is not None or self._browser_held is None:
                self._browser_held = [select_id]
            return
        with self.workspace.preview_drawn_later():
            self.workspace.refresh_experiment(
                self.experiment,
                self.active_window_id,
            )
            if select_id is not None:
                if not self.workspace.reveal_node("dataset", select_id):
                    self.workspace.reveal_node("folder", select_id)
            self._select_image_in_front()
        self._refresh_browser_preview()
        self._sync_folder_note_windows()
        self._sync_metadata_windows()
        self._schedule_modified_marker()
        self._update_saved_drift_selection()
        self._refresh_dataset_lists()

    def _refresh_dataset_lists(self) -> None:
        """The open windows that list datasets: which there are now, their
        names, and the folders of those with one name."""
        self._refresh_sum_rule_sources()
        self._refresh_spectrum_sets()
        self._refresh_quantify()
        self._reference_fit_experiment_changed()
        self._arrow_map_experiment_changed()
        self._refresh_slice_viewers()
        self._refresh_overlays()
        self._refresh_stitching()
        self._magnetization_sources_changed()
        self._refresh_profile_comparisons()
        composite = self.rgb_composite_window
        if composite is not None and composite.isVisible():
            composite.experiment_changed()
        self._follow_saved_profiles()
        self._check_kept_curves()
        self._schedule_spaces_orphan_update()  # one removed was hidden, perhaps
        self._scans_experiment_changed()
        if self.python_console_window is not None:
            self.python_console_window.console.forget_removed()
            self.python_console_window.follow_folder()

    def _refresh_browser_preview(self) -> None:
        self.workspace._update_preview()
        self._update_waves_target()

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
            # Autoscale): a view that showed the whole curve, or what the
            # typed ends of the axes leave of it, was not zoomed.
            with np.errstate(divide="ignore", invalid="ignore"):
                old = [
                    np.log10(values) if log else values
                    for values, log in zip((viewer._x, viewer._y), log_axes(viewer.plot_widget.getPlotItem()))
                ]
            seen = np.isfinite(old[0]) & np.isfinite(old[1])
            whole = not seen.any() or all(
                viewer.graph_look.shows_whole(number, ends, (float(values[seen].min()), float(values[seen].max())))
                for number, (ends, values) in enumerate(zip(box.viewRange(), old))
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

    def _on_display_frame_changed(
        self,
        item_id: str,
        index: int,
        *,
        source_display_id: str | None = None,
    ) -> None:
        if self._windows_get_new_stack:
            return  # sent again when all have it (app_processing.py)
        self._sync_linked_frame(source_display_id or item_id, index)
        self._live_profiles_follow_layer(str(item_id))
        if item_id != self.active_window_id:
            return
        active = self._active_stack_display_window
        if (
            active is not None
            and source_display_id is not None
            and source_display_id != self._display_key_for_window(active)
        ):
            return  # a second window behind it: the wheel turns that one too
        self.processing.set_stxm_frame(index)
        item, _ = self._target_for_id(item_id)
        if item is None:
            return
        self.processing.spin_reference.setMaximum(
            max(0, item.stack.n_images - 1)
        )
        self._sync_alignment_reference_to_frame(item.item_id, index)

    def _close_to_quit(self) -> bool:
        """Close this window because athina is asked to quit (⌘Q, the Dock,
        a log-out); False: athina stays open.

        Qt asks every window to close, in an order that changes from run to
        run, until one refuses. Image windows could go before this one asked
        whether to save, and the experiment was saved without them, their
        drawings and the transient stacks that go with a window; a PCA was
        cancelled; an operation panel, which only hides, ended the quitting.
        So this window is asked before all others: it asks with everything
        still open, and closes the rest itself."""
        if self._in_close_event:
            return False
        if not self._is_blocked():
            return self._close_for_good()
        # Its close button does nothing then. macOS holds a quit back by
        # itself while a question or a progress window is open, but not for a
        # message with OK only or the Open window: that one closes first.
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QFileDialog) or (
            isinstance(dialog, QMessageBox) and len(dialog.buttons()) == 1
        ):
            dialog.close()
            QTimer.singleShot(0, QApplication.quit)
        return False

    def _is_blocked(self) -> bool:
        """Whether an open dialog blocks this window, by Qt's rule: one of
        the whole program does, one of a single window when it belongs to
        this one (the color dialog of a histogram belongs to none)."""
        for dialog in QApplication.topLevelWidgets():
            if not dialog.isModal() or not dialog.isVisible():
                continue
            if dialog.windowModality() == Qt.WindowModality.ApplicationModal:
                return True
            owner = dialog.parentWidget()
            while owner is not None and owner is not self:
                owner = owner.parentWidget()
            if owner is self:
                return True
        return False

    def closeEvent(self, event) -> None:
        if not self._closes_for_good and self._goes_on_without_browser():
            event.ignore()
            self.close_data_browser()
            return
        self._in_close_event = True
        try:
            self._answer_close(event)
        finally:
            self._in_close_event = False

    def _answer_close(self, event) -> None:
        if self._saving or self._chunk_runs:  # behind its own dialog
            event.ignore()
            return
        if self._console_is_busy():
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
        # Fit maps, moment maps, a reference fit, a download… still working:
        # quitting dropped their results without a word. (Files downloaded for
        # an experiment that has been replaced are not loaded anyway.)
        running = list(self._background_calls)  # taken out when each ends
        running += [
            job for job in self._downloads
            if job.experiment is None or job.experiment is self.experiment
        ]
        if self._update_install is not None and not self._update_install.stopped:
            running.append(self._update_install)
        lost = []
        if running:
            lost.append(
                f"{len(running)} task(s) still running in the background (see "
                "Window > Background Tasks)"
            )
        if self.jupyter_kernel.busy:
            lost.append("a cell still running in the Jupyter kernel")
        if lost and not self._suppress_close_save_prompt:
            text = " and ".join(lost)
            answer = QMessageBox.question(
                self,
                "Work still running",
                f"{text[0].upper()}{text[1:]} will be lost. Quit anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        # My Macros: what was typed in the last half second.
        if self.macros_window is not None and not self.macros_window.settle():
            event.ignore()
            return
        # The scan list: a note that is being typed, or is saved nowhere yet.
        if self.scan_window is not None and not self.scan_window.settle(quitting=True):
            event.ignore()
            return
        # Unapplied Edit data changes first (they would be lost silently:
        # the editors are destroyed with this window).
        if not self._suppress_close_save_prompt and not self._settle_data_editors():
            event.ignore()
            return
        self._settle_figures()  # and what is being typed in a figure
        if (
            not self._suppress_close_save_prompt
            and self._experiment_has_unsaved_changes()
            and not self._confirm_close_with_unsaved_changes()
        ):
            event.ignore()
            return
        # (A drift correction has just ended, and its thread not yet: deleted
        # with this window it would be a crash.)
        self._cleanup_alignment_thread()
        self._close_data_windows()
        for window in list(self.experiment_browser_windows):
            window.close()
        self.experiment_browser_windows.clear()
        # A plot of matplotlib belongs to no window (made in the console, or by
        # "Matplotlib Window" of a graph's Export…): on Windows and Linux
        # athina went on running with it alone.
        for window in QApplication.topLevelWidgets():
            if type(window).__module__.partition(".")[0] in ("matplotlib", "pyqtgraph") and window.isVisible():
                window.close()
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
