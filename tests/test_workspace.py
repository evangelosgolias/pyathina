from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.theme import tokens as theme_tokens, widget_role
from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import h5py
import tifffile
import xarray as xr
from PyQt6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QMimeData,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
)
from PyQt6.QtGui import QCloseEvent, QDropEvent, QKeySequence, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QGroupBox,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
)

from pyathina.analysis import analysis_tag, get_analysis_metadata
from pyathina.app import (
    ALIGNMENT_EXPERIMENT_METADATA_KEY,
    ALIGNMENT_SETTINGS_KEY,
    COMMAND_SHORTCUTS_SETTINGS_KEY,
    IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
    PINNED_SPACE_TAG,
    RECENT_EXPERIMENTS_SETTINGS_KEY,
    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
    WORKPLACE_SPACES_METADATA_KEY,
    MainWindow,
)
from pyathina.settings import app_settings
from pyathina.ui_features import ShortcutEditorDialog, UserCommand
from pyathina.experiment import (
    COPY_METADATA_KEY,
    SAVED_ROI_VIEW_METADATA_KEY,
    SAVED_XPS_PROFILE_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    USER_NOTE_METADATA_KEY,
    Experiment,
    dataset_nbytes,
    format_size,
)
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    STACKED_DATA_METADATA_KEY,
    rotate_stack,
)
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_rotation import ImageRotationWindow
from pyathina.pca_background import (
    PCABackgroundModel,
    PCABackgroundWindow,
    robust_pca_decompose,
)
from pyathina.particle_analysis import (
    PARTICLE_ANALYSIS_METADATA_KEY,
    ParticleAnalysisWindow,
    analyze_particles,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.processing import apply_warp, line_slice_from_stack
from pyathina.region_operations import partition_stack
from pyathina.profile_sampling import sample_line_profile_from_surface
from pyathina.profileviewer import SavedProfileWindow
from pyathina.project_io import save_experiment_hdf5
from pyathina.drawing import DRAWING_METADATA_KEY, PROFILE_KIND
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.viewer import LINE_END_COLOR, LINE_START_COLOR
from pyathina.workspace import (
    RegionStatisticsDialog,
    BackgroundRemovalDialog,
    DatasetScalingDialog,
    DatasetImageExportDialog,
    DisplayImageExportDialog,
    ExperimentSourceTree,
    FlattenBackgroundDialog,
    MEASUREMENT_METADATA_KEY,
    ThumbnailLabel,
    XMLDFitDialog,
)
from pyathina.xmcd import XMCD_COMBINATION_PAIRS_METADATA_KEY
from pyathina.xmld import fit_xmld_map
from pyathina.zprofile import ZProfileScaleDialog
from tests.qt_cleanup import dispose


def _profile_marks(display, *, shown_only: bool = True) -> dict:
    """The saved-profile marks on an image window (drawing objects), by the
    saved profile's item id."""
    return {
        item.record["source"]: item
        for item in display.viewer.drawing_layer.items()
        if item.kind == PROFILE_KIND and (item.isVisible() or not shown_only)
    }


def _pixel_aspect(display) -> float:
    """Screen length of one x unit relative to that of one y unit."""
    plot = display.viewer.plot.vb.sceneBoundingRect()
    (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
    return (plot.width() / (x1 - x0)) / (plot.height() / (y1 - y0))


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        settings = app_settings()
        self._saved_image_defaults = settings.value(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            None,
        )
        self._saved_hdf_profiles = settings.value(
            HDF5ImportProfileDialog.SETTINGS_KEY,
            None,
        )
        self._saved_active_hdf_profile = settings.value(
            HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
            None,
        )
        self._saved_hdf_profile_directory = settings.value(
            HDF5ImportProfileDialog.PROFILE_FILE_DIRECTORY_KEY,
            None,
        )
        self._saved_recent_experiments = settings.value(
            RECENT_EXPERIMENTS_SETTINGS_KEY,
            None,
        )
        self._saved_shortcuts = settings.value(
            COMMAND_SHORTCUTS_SETTINGS_KEY,
            None,
        )
        self._saved_alignment_settings = settings.value(
            ALIGNMENT_SETTINGS_KEY,
            None,
        )
        settings.remove(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)
        settings.remove(HDF5ImportProfileDialog.SETTINGS_KEY)
        settings.remove(HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY)
        settings.remove(HDF5ImportProfileDialog.PROFILE_FILE_DIRECTORY_KEY)
        settings.remove(RECENT_EXPERIMENTS_SETTINGS_KEY)
        settings.remove(COMMAND_SHORTCUTS_SETTINGS_KEY)
        settings.remove(ALIGNMENT_SETTINGS_KEY)
        self.window = MainWindow()

    def tearDown(self) -> None:
        self.window._suppress_close_save_prompt = True
        for popup in (
            self.window.z_profile_window,
            self.window.line_profile_window,
            self.window.xps_profile_window,
            self.window.line_slice_window,
        ):
            if popup is not None:
                popup.close()
        for popup in list(self.window.xps_profile_windows.values()):
            popup.close()
        for _item_id, display in list(
            self.window._all_stack_display_entries()
        ):
            display.close()
        for _profile_id, viewer in list(
            self.window._all_saved_profile_entries()
        ):
            viewer.close()
        dispose(self.window)
        settings = app_settings()
        if self._saved_image_defaults is None:
            settings.remove(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)
        else:
            settings.setValue(
                IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
                self._saved_image_defaults,
            )
        if self._saved_hdf_profiles is None:
            settings.remove(HDF5ImportProfileDialog.SETTINGS_KEY)
        else:
            settings.setValue(
                HDF5ImportProfileDialog.SETTINGS_KEY,
                self._saved_hdf_profiles,
            )
        if self._saved_active_hdf_profile is None:
            settings.remove(HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY)
        else:
            settings.setValue(
                HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
                self._saved_active_hdf_profile,
            )
        if self._saved_recent_experiments is None:
            settings.remove(RECENT_EXPERIMENTS_SETTINGS_KEY)
        else:
            settings.setValue(
                RECENT_EXPERIMENTS_SETTINGS_KEY,
                self._saved_recent_experiments,
            )
        if self._saved_shortcuts is None:
            settings.remove(COMMAND_SHORTCUTS_SETTINGS_KEY)
        else:
            settings.setValue(
                COMMAND_SHORTCUTS_SETTINGS_KEY,
                self._saved_shortcuts,
            )
        if self._saved_alignment_settings is None:
            settings.remove(ALIGNMENT_SETTINGS_KEY)
        else:
            settings.setValue(
                ALIGNMENT_SETTINGS_KEY,
                self._saved_alignment_settings,
            )
        if self._saved_hdf_profile_directory is None:
            settings.remove(
                HDF5ImportProfileDialog.PROFILE_FILE_DIRECTORY_KEY
            )
        else:
            settings.setValue(
                HDF5ImportProfileDialog.PROFILE_FILE_DIRECTORY_KEY,
                self._saved_hdf_profile_directory,
            )

    def test_browser_and_processing_are_separate_panels(self) -> None:
        workspace = self.window.workspace
        processing_tabs = self.window.processing.tabs
        # The Data Browser stands alone; loading lives in the Import window.
        self.assertFalse(hasattr(workspace, "tabs"))
        self.assertTrue(workspace.data_browser_page.isAncestorOf(workspace.data_tree))
        self.assertTrue(workspace.import_window.isAncestorOf(workspace.file_tree))
        self.assertEqual(workspace.import_window.windowTitle(), "Import")
        self.assertEqual(
            [
                processing_tabs.tabText(index)
                for index in range(processing_tabs.count())
            ],
            [
                "Profilers",
                "Drift",
                "Processing",
                "Explore",
                "Magnetism",
                "STXM",
            ],
        )
        self.assertEqual(
            self.window.processing_window.windowTitle(),
            "athina Operations Panel",
        )

        self.assertIs(self.window.centralWidget(), self.window.workspace)
        self.assertIs(
            self.window.processing_window.centralWidget(),
            self.window.processing,
        )
        self.assertEqual(
            self.window.processing.chk_alignment_roi.text(),
            "Use ROI",
        )
        self.assertEqual(
            self.window.processing.btn_align.text(),
            "Drift",
        )
        self.assertEqual(
            self.window.processing.btn_align.property("base_tooltip"),
            "Drift correction",
        )
        self.assertEqual(
            self.window.processing.btn_auto_align.text(),
            "Auto drift",
        )
        self.assertEqual(widget_role(self.window.processing.btn_align), "primary")
        self.assertEqual(
            self.window.processing.btn_apply_saved_drift.text(),
            "Apply saved",
        )
        self.assertEqual(self.window.processing.spin_auto_roi_count.value(), 5)

    def test_data_browser_supports_compact_width_and_collapsible_details(self) -> None:
        workspace = self.window.workspace

        self.assertLessEqual(workspace.minimumWidth(), 300)
        self.assertTrue(workspace.details_tabs.isHidden())
        workspace.btn_details.setChecked(True)
        self.assertFalse(workspace.details_tabs.isHidden())
        workspace.btn_details.setChecked(False)
        self.assertTrue(workspace.details_tabs.isHidden())

        self.assertFalse(hasattr(workspace, "cmb_data_sort"))
        # The buttons sit at the top, right under the current-folder line.
        layout = workspace.data_tree.parentWidget().layout()
        rows = [layout.itemAt(i) for i in range(layout.count())]
        buttons = next(i for i, row in enumerate(rows)
                       if row.layout() is not None
                       and row.layout().indexOf(workspace.btn_display) >= 0)
        tree = next(i for i, row in enumerate(rows) if row.widget() is workspace.data_tree)
        self.assertLess(buttons, tree)
        self.assertFalse(workspace.btn_folder_menu.isHidden())
        self.assertFalse(workspace.btn_actions_menu.isHidden())
        self.assertTrue(workspace.btn_make_stack.isHidden())
        self.assertTrue(workspace.btn_metadata.isHidden())

    def test_loader_help_is_tooltip_not_large_visible_text(self) -> None:
        workspace = self.window.workspace

        self.assertFalse(workspace.loader_help_text.isVisible())
        self.assertIn("Load:", workspace.loader_page.toolTip())
        self.assertIn("Load as stack:", workspace.file_tree.toolTip())
        self.assertEqual(workspace.btn_load_selected.text(), "Load")
        self.assertEqual(workspace.btn_load_stack.text(), "Load as stack")
        self.assertEqual(workspace.btn_load_id_stack.text(), "Load ID…")
        self.assertEqual(workspace.btn_browse_experiment.text(), "Browse…")
        self.assertFalse(workspace.btn_loader_back.icon().isNull())
        self.assertFalse(workspace.btn_loader_forward.icon().isNull())
        self.assertEqual(workspace.btn_loader_back.accessibleName(), "Go back")
        self.assertIn("Set root:", workspace.loader_page.toolTip())
        # One root button: "Set root" took over "Use as root".
        self.assertEqual(workspace.btn_set_root.text(), "Set root")
        root_buttons = [
            button.text()
            for button in workspace.loader_page.findChildren(QPushButton)
            if "root" in button.text().casefold()
        ]
        self.assertEqual(root_buttons, ["Set root"])

    def test_data_browser_inline_rename_dataset_and_folder(self) -> None:
        folder = self.window.experiment.create_folder("old folder")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="old dataset")
        )
        self.window._refresh_browser(select_id=item_id)

        item_node = self.window.workspace._browser_items[item_id]
        item_node.setText(0, "new dataset")
        self.app.processEvents()
        self.assertEqual(
            self.window.experiment.get(item_id).name,
            "new dataset",
        )

        folder_node = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        folder_node.setText(0, "new folder")
        self.app.processEvents()
        self.assertEqual(
            self.window.experiment.get_folder(folder.folder_id).name,
            "new folder",
        )

    def test_command_shortcuts_have_athina_defaults(self) -> None:
        shortcuts = self.window._effective_command_shortcuts()

        self.assertEqual(shortcuts["average"], "A")
        self.assertEqual(shortcuts["background"], "B")
        self.assertEqual(shortcuts["auto_drift"], "D")
        self.assertEqual(shortcuts["manual_drift"], "Shift+D")
        self.assertEqual(shortcuts["z_profile"], "Z")
        self.assertEqual(shortcuts["line_profile"], "L")
        self.assertEqual(shortcuts["range_panel"], "R")
        self.assertEqual(shortcuts["save_view"], "S")
        self.assertEqual(shortcuts["apply_view"], "Shift+S")
        self.assertNotIn("save_display_defaults", shortcuts)
        self.assertEqual(shortcuts["unpack_to_sources"], "Ctrl+Shift+U")
        self.assertEqual(
            self.window._shortcut_to_command["D"],
            "auto_drift",
        )

    def test_command_shortcuts_persist_custom_and_cleared_values(self) -> None:
        self.window._command_shortcuts = {
            "average": "Alt+A",
            "background": "",
        }
        self.window._save_command_shortcuts()

        settings = app_settings()
        stored = json.loads(
            str(settings.value(COMMAND_SHORTCUTS_SETTINGS_KEY))
        )

        self.assertEqual(stored["average"], "Alt+A")
        self.assertEqual(stored["background"], "")
        loaded = self.window._load_command_shortcuts()
        self.assertEqual(loaded["average"], "Alt+A")
        self.assertEqual(loaded["background"], "")

    def _shortcut_editor(self) -> ShortcutEditorDialog:
        return ShortcutEditorDialog(
            list(self.window._commands.values()),
            self.window._effective_command_shortcuts(),
            self.window._command_default_shortcuts(),
            self.window,
        )

    def test_shortcut_editor_accepts_the_defaults(self) -> None:
        # ⌘I is athina's for two commands that work in different places:
        # the metadata in the Data Browser, cursor A in other windows.
        dialog = self._shortcut_editor()
        with patch("pyathina.ui_features.QMessageBox.warning") as warning:
            dialog._accept_if_valid()
        warning.assert_not_called()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        # A key the user gives two commands is still a conflict.
        dialog = self._shortcut_editor()
        dialog._editors["fft"].setKeySequence(QKeySequence("Ctrl+I"))
        with patch("pyathina.ui_features.QMessageBox.warning") as warning:
            dialog._accept_if_valid()
        warning.assert_called_once()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_a_users_key_stays_theirs_over_a_new_default(self) -> None:
        # Bound before ⌘T opened the drawing tools: the user's key wins.
        self.window._command_shortcuts = {"fft": "Ctrl+T"}
        self.window._install_command_shortcuts()
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual(shortcuts["fft"], "Ctrl+T")
        self.assertNotIn("drawing_tools", shortcuts)
        self.assertEqual(self.window._shortcut_to_commands["Ctrl+T"], ["fft"])
        # Once the editor saved every key, the user's choices stand as they are.
        self.window._command_shortcuts = {"fft": "Shift+F", "drawing_tools": "Ctrl+T"}
        self.assertEqual(
            self.window._effective_command_shortcuts()["drawing_tools"], "Ctrl+T"
        )

    def test_command_shortcut_triggers_registered_callback(self) -> None:
        called = []
        self.window._commands["test_shortcut"] = UserCommand(
            "test_shortcut",
            "Test shortcut",
            lambda: called.append(True),
            "Tests",
            None,
            "Alt+T",
        )
        self.window._install_command_shortcuts()

        QTest.keyClick(
            self.window,
            Qt.Key.Key_T,
            Qt.KeyboardModifier.AltModifier,
        )

        self.assertEqual(called, [True])

    def test_display_imported_profile_without_analysis_metadata(self) -> None:
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0]),
            dims=("x",),
            coords={
                "x": xr.DataArray(
                    np.array([40.0, 40.5, 41.0]),
                    dims=("x",),
                    attrs={"long_name": "Kinetic Energy", "units": "eV"},
                ),
            },
            attrs={"units": "ct"},
            name="Clean_Prof1",
        )
        item = self.window.experiment.add_profile(
            profile,
            name="Clean_Prof1",
            kind="Igor wave",
        )

        self.window.display_experiment_item(item.item_id)

        viewers = self.window._saved_profile_viewers_for_item(item.item_id)
        self.assertEqual(len(viewers), 1)
        self.assertTrue(viewers[0].isVisible())
        self.assertIn("Clean_Prof1", viewers[0].windowTitle())

    def test_profile_spacing_toggle_returns_to_measure_mode(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.linspace(0.0, 10.0, 11),
            np.linspace(1.0, 2.0, 11),
            0.0,
            "stack",
            ((0.0, 0.0), (1.0, 1.0)),
            1,
        )

        window.btn_measure.setChecked(True)
        window.btn_measure_avg.setChecked(True)
        self.assertFalse(window.btn_set_scale.isEnabled())
        self.assertFalse(window.btn_mark_distance.isEnabled())
        window.btn_measure_avg.setChecked(False)

        self.assertTrue(window.btn_measure.isChecked())
        self.assertFalse(window.btn_measure_avg.isChecked())
        self.assertTrue(window.btn_mark_distance.isEnabled())
        self.assertIn("Δx", window.measurement_label.text())

    def test_saved_profile_window_has_measure_controls(self) -> None:
        window = SavedProfileWindow(
            "profile-id",
            "imported",
            np.linspace(0.0, 4.0, 5),
            np.array([1.0, 2.0, 4.0, 3.0, 2.0]),
            x_label="distance (um)",
            y_label="Signal",
            profile_type="Igor wave",
            source_name="imported",
        )
        self.addCleanup(window.close)

        window.btn_measure.setChecked(True)
        window.btn_measure_avg.setChecked(True)
        self.assertFalse(window.btn_set_scale.isEnabled())
        self.assertFalse(window.btn_mark_distance.isEnabled())
        window.btn_measure_avg.setChecked(False)

        self.assertTrue(window.btn_measure.isChecked())
        self.assertFalse(window.btn_measure_avg.isChecked())
        self.assertTrue(window.btn_set_scale.isEnabled())
        self.assertTrue(window.btn_mark_distance.isEnabled())
        self.assertIn("Δx", window.measurement_label.text())

    def test_1d_measurement_handles_clamp_to_visible_edge_without_moving(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.linspace(0.0, 100.0, 101),
            np.linspace(0.0, 1.0, 101),
            0.0,
            "stack",
            ((0.0, 0.0), (1.0, 1.0)),
            1,
        )
        window.btn_measure.setChecked(True)
        window._move_crosshair(0, 80.0, 0.8)
        window.plot_widget.setXRange(0.0, 10.0, padding=0.0)
        window.plot_widget.setYRange(0.0, 0.2, padding=0.0)
        self.app.processEvents()

        self.assertEqual(window._measure_points_raw[0], (80.0, 0.8))
        target = window._measure_crosshairs[0]["target"]
        self.assertLessEqual(float(target.pos().x()), 10.0)
        self.assertLessEqual(float(target.pos().y()), 0.2)
        self.assertGreaterEqual(float(target.pos().x()), 0.0)
        self.assertGreaterEqual(float(target.pos().y()), 0.0)

    def test_image_measurement_handles_clamp_to_visible_edge_without_moving(self) -> None:
        stack = ImageStack(
            np.zeros((1, 101, 101)),
            name="edge-measure",
        ).with_linear_axis_ranges(
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.start_measurement("distance")
        display.viewer.measurement_targets[0].setPos(80.0, 80.0)
        display.viewer.plot.setXRange(0.0, 10.0, padding=0.0)
        display.viewer.plot.setYRange(0.0, 10.0, padding=0.0)
        self.app.processEvents()

        self.assertEqual(display.viewer.measurement_points()[0], (80.0, 80.0))
        target = display.viewer.measurement_targets[0]
        self.assertLessEqual(float(target.pos().x()), 10.0)
        self.assertLessEqual(float(target.pos().y()), 10.0)
        self.assertGreaterEqual(float(target.pos().x()), 0.0)
        self.assertGreaterEqual(float(target.pos().y()), 0.0)

    def test_d_shortcut_opens_drift_options_panel(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.run_command("auto_drift")

        panel = self.window.individual_processing_windows.get("drift")
        self.assertIsNotNone(panel)
        self.assertTrue(panel.isVisible())
        self.assertFalse(self.window._alignment_running)

    def test_wave_console_updates_open_viewers_and_closes_killed_waves(self) -> None:
        from pyathina.wave_console import WaveConsole

        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="w1")
        )
        console = WaveConsole(self.window.script_session, mode="igor")
        console.push("Display w1")
        QApplication.processEvents()
        displays = self.window._stack_displays_for_item(item_id)
        self.assertEqual(len(displays), 1)

        console.push("w1 *= 3")
        QApplication.processEvents()
        np.testing.assert_array_equal(displays[0].stack.data, 3)

        console.push("Edit w1")
        QApplication.processEvents()
        self.assertIn(item_id, self.window._data_editors)

        console.push("KillWaves w1")
        QApplication.processEvents()
        self.assertIsNone(self.window.experiment.get(item_id))
        self.assertEqual(self.window._stack_displays_for_item(item_id), [])

    def test_fft_button_and_shift_f_make_name_fft(self) -> None:
        defaults = self.window._command_default_shortcuts()
        self.assertEqual(defaults["fft"], "Shift+F")
        self.assertFalse(defaults.get("fft_filter"))  # it had ⇧F before
        self.assertEqual(self.window._shortcut_to_command.get("Shift+F"), "fft")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.default_rng(0).random((2, 4, 6)), name="ring")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertTrue(self.window.processing.btn_fft.isEnabled())
        self.window.processing.btn_fft.click()
        saved = [item for item in self.window.experiment.items() if item.name == "ring_fft"]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].kind, "FFT")
        self.assertEqual(saved[0].full_stack.data.shape, (2, 4, 6))
        self.assertIsNotNone(self.window.stack_display_windows.get(saved[0].item_id))
        records = saved[0].full_stack.data_array.attrs["pyathina_image_operations"]
        self.assertEqual(records[-1]["operation"], "fft")

    def test_shift_x_opens_interactive_xmcd_for_two_selected_datasets(self) -> None:
        self.assertEqual(
            self.window._command_default_shortcuts()["interactive_xmcd"],
            "Shift+X",
        )
        self.assertEqual(
            self.window._shortcut_to_command.get("Shift+X"),
            "interactive_xmcd",
        )
        first = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="first")
        )
        second = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="second")
        )
        command = self.window._commands["interactive_xmcd"]
        with patch.object(
            self.window.workspace, "selected_item_ids", return_value=[first]
        ):
            self.assertFalse(command.is_enabled())
        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[first, second],
        ), patch.object(self.window, "open_interactive_xmcd") as open_xmcd:
            self.assertTrue(command.is_enabled())
            self.window._commands["interactive_xmcd"] = replace(
                command, callback=open_xmcd
            )
            self.window.run_command("interactive_xmcd")
        open_xmcd.assert_called_once()

    def test_x_shortcut_calculates_xmcd_from_two_layer_top_graph(self) -> None:
        data = np.array(
            [
                [[3.0, 0.0], [2.0, 4.0]],
                [[1.0, 0.0], [2.0, 2.0]],
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="pair")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertEqual(
            self.window._shortcut_to_command.get("X"),
            "xmcd",
        )
        before = {item.item_id for item in self.window.experiment.items()}

        with patch.object(QMessageBox, "information") as information:
            self.window.run_command("xmcd")

        information.assert_not_called()
        created = [
            item
            for item in self.window.experiment.items()
            if item.item_id not in before
        ]
        self.assertEqual(len(created), 1)
        result = created[0]
        self.assertEqual(result.name, "pair_xmcd")
        assert result.stack is not None
        np.testing.assert_allclose(
            result.stack.data[0],
            [[0.5, np.nan], [0.0, 1.0 / 3.0]],
        )
        history = result.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual(history[-1]["operation"], "two_layer_xmcd")
        self.assertEqual(history[-1]["w1"]["indices"], [0])
        self.assertEqual(history[-1]["w2"]["indices"], [1])

    def test_import_browse_uses_selected_file_without_file_dialog(self) -> None:
        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            experiment_file = Path(directory) / "other.h5"
            experiment_file.write_bytes(b"")
            igor_file = Path(directory) / "igor.h5xp"
            igor_file.write_bytes(b"")
            image_file = Path(directory) / "image.npy"
            np.save(image_file, np.zeros((2, 2)))
            browsed = []
            workspace.browse_paths_requested.disconnect()
            workspace.browse_paths_requested.connect(browsed.append)
            loaded = []
            workspace.load_paths_requested.disconnect()
            workspace.load_paths_requested.connect(loaded.append)

            with patch(
                "pyathina.app.QFileDialog.getOpenFileNames"
            ) as file_dialog:
                with patch.object(
                    workspace, "_selected_paths", return_value=[str(image_file)]
                ):
                    workspace._update_loader_selection_actions()
                    self.assertFalse(workspace.btn_browse_experiment.isEnabled())
                with patch.object(
                    workspace,
                    "_selected_paths",
                    return_value=[str(experiment_file)],
                ):
                    workspace._update_loader_selection_actions()
                    self.assertTrue(workspace.btn_browse_experiment.isEnabled())
                    workspace.btn_browse_experiment.click()
                # Load with an Igor .h5xp selected browses it instead.
                with patch.object(
                    workspace,
                    "_selected_paths",
                    return_value=[str(igor_file), str(image_file)],
                ):
                    workspace.btn_load_selected.click()
            file_dialog.assert_not_called()
            self.assertEqual(
                browsed,
                [[str(experiment_file)], [str(igor_file)]],
            )
            self.assertEqual(loaded, [[str(image_file)]])
            self.assertIn("*.h5xp", workspace.file_model.nameFilters())

    def test_import_window_opens_from_db_button_and_window_menu(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.import_window.isVisible())
        workspace.btn_import.click()
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()
        self.assertFalse(workspace.import_window.isVisible())
        self.window.action_show_import.trigger()
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()
        # Import sits beside the keyboard-shortcut icon in the DB.
        from PyQt6.QtWidgets import QHBoxLayout

        row = next(
            layout
            for layout in workspace.btn_shortcuts.parentWidget()
            .layout()
            .findChildren(QHBoxLayout)
            if layout.indexOf(workspace.btn_shortcuts) >= 0
        )
        # Order: Import, console, Spaces (layout icon), keyboard shortcuts.
        self.assertEqual(
            [
                row.indexOf(workspace.btn_import),
                row.indexOf(workspace.btn_console),
                row.indexOf(workspace.btn_spaces),
            ],
            [
                row.indexOf(workspace.btn_shortcuts) - 3,
                row.indexOf(workspace.btn_shortcuts) - 2,
                row.indexOf(workspace.btn_shortcuts) - 1,
            ],
        )

    def test_console_icon_toggles_python_console(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.btn_console.icon().isNull())
        workspace.btn_console.click()
        self.assertTrue(self.window.python_console_window.isVisible())
        workspace.btn_console.click()
        self.assertFalse(self.window.python_console_window.isVisible())

    def test_spaces_icon_toggles_spaces_panel(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.btn_spaces.icon().isNull())
        workspace.btn_spaces.click()
        self.assertTrue(self.window.spaces_panel.isVisible())
        workspace.btn_spaces.click()
        self.assertFalse(self.window.spaces_panel.isVisible())

    def test_drift_method_is_called_registration(self) -> None:
        self.assertEqual(
            self.window.processing.radio_registration.text(),
            "Registration",
        )

    def test_shortcut_cheatsheet_opens_from_db_button_and_lists_shortcuts(self) -> None:
        from pyathina.shortcut_cheatsheet import native_shortcut_text

        self.assertEqual(
            self.window._command_default_shortcuts()["shortcut_cheatsheet"],
            "Ctrl+Shift+H",
        )
        self.assertEqual(
            self.window._shortcut_to_command.get("Ctrl+/"),
            "shortcut_cheatsheet",
        )
        self.window.workspace.btn_shortcuts.click()
        panel = self.window.shortcut_cheatsheet
        self.assertTrue(panel.isVisible())
        entries = {(entry.keys, entry.description) for entry in panel.entries()}
        self.assertIn(
            (native_shortcut_text("Ctrl+R"), "Rename selected item"),
            entries,
        )
        self.assertIn(
            (native_shortcut_text("Ctrl+K"), "Search and run any command"),
            entries,
        )
        self.assertIn(("Scroll", "Step through the layers of a stack"), entries)
        self.assertEqual(panel.tree.topLevelItem(0).text(0), "Data Browser")

        panel.filter_edit.setText("drift")
        shown = panel.visible_descriptions()
        self.assertTrue(any("drift" in text.casefold() for text in shown))
        self.assertNotIn("Rename selected item", shown)

        self.window.toggle_shortcut_cheatsheet()
        self.assertFalse(panel.isVisible())

    def test_cmd_slash_works_however_the_layout_types_the_slash(self) -> None:
        from PyQt6.QtGui import QKeyEvent

        control = Qt.KeyboardModifier.ControlModifier
        shift = Qt.KeyboardModifier.ShiftModifier
        option = Qt.KeyboardModifier.AltModifier
        cases = (
            (Qt.Key.Key_Slash, control, "/"),  # US layout
            (Qt.Key.Key_Slash, control | shift, "/"),  # Swedish: Shift+7
            (Qt.Key.Key_7, control | shift, "/"),  # physical key reported
            (Qt.Key.Key_Slash, control | option, "/"),  # Option layouts
            (Qt.Key.Key_H, control | shift, "H"),  # letter fallback
        )
        for key, modifiers, text in cases:
            event = QKeyEvent(QEvent.Type.KeyPress, key, modifiers, text)
            self.assertIn(
                "shortcut_cheatsheet",
                [
                    self.window._shortcut_to_command.get(sequence)
                    for sequence in self.window._shortcut_candidates_from_event(event)
                ],
                (key, modifiers, text),
            )
        # Letters keep their exact meaning: Shift+D is not D.
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_D, shift, "D")
        self.assertEqual(
            self.window._shortcut_candidates_from_event(event),
            ["Shift+D"],
        )

    def test_shortcut_cheatsheet_shows_customised_shortcuts(self) -> None:
        from pyathina.shortcut_cheatsheet import native_shortcut_text

        self.window._command_shortcuts["browser_rename"] = "Ctrl+Shift+R"
        self.window._install_command_shortcuts()
        self.window.toggle_shortcut_cheatsheet()
        panel = self.window.shortcut_cheatsheet
        keys = {
            entry.description: entry.keys for entry in panel.entries()
        }
        self.assertEqual(
            keys["Rename selected item"],
            native_shortcut_text("Ctrl+Shift+R"),
        )
        with patch.object(self.window, "show_shortcut_editor") as editor:
            panel.edit_requested.disconnect()
            panel.edit_requested.connect(editor)
            panel.btn_edit.click()
        editor.assert_called_once()

    def test_data_browser_shortcut_defaults(self) -> None:
        defaults = self.window._command_default_shortcuts()
        expected = {
            "browser_display": "Return",
            "browser_rename": "Ctrl+R",
            "browser_remove": "Ctrl+Backspace",
            "browser_new_folder": "Ctrl+Shift+N",
            "browser_info": "Ctrl+I",
            "browser_details": "Space",
            "current_data_folder": "Ctrl+F",
            "browser_filter": "Ctrl+Shift+F",
            "browser_duplicate": "Ctrl+D",
            "browser_make_stack": "Ctrl+Shift+M",
        }
        for command_id, shortcut in expected.items():
            self.assertEqual(defaults[command_id], shortcut, command_id)
        self.assertEqual(
            self.window._shortcut_to_command.get("Del"),
            "browser_remove",
        )
        self.assertNotIn("F", self.window._shortcut_to_command)
        self.assertEqual(
            self.window.workspace.action_rename.shortcut().toString(),
            "Ctrl+R",
        )

    def test_data_browser_keys_only_act_while_browser_has_focus(self) -> None:
        first = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="first")
        )
        second = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first])
        self.window.workspace._browser_items[second].setSelected(True)
        shown = []
        self.window.workspace.display_requested.connect(shown.append)

        with patch.object(
            self.window.workspace, "data_tree_has_focus", return_value=False
        ):
            self.assertFalse(self.window._commands["browser_display"].is_enabled())
        with patch.object(
            self.window.workspace, "data_tree_has_focus", return_value=True
        ):
            self.window.run_command("browser_display")
        self.assertEqual(sorted(shown), sorted([first, second]))

    def test_cmd_f_sets_selected_folder_or_parent_of_selected_item(self) -> None:
        folder = self.window.experiment.create_folder("scans")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="inside")
        )
        self.window.experiment.move_item(item_id, folder.folder_id)
        self.window._refresh_browser(select_id=item_id)
        self.window.workspace.reveal_node("dataset", item_id)

        self.window.run_command("current_data_folder")

        self.assertEqual(self.window.experiment.current_folder_id, folder.folder_id)
        self.window.workspace.data_tree.clearSelection()
        self.window.workspace.data_tree.setCurrentItem(None)
        with patch.object(self.window, "set_current_data_folder") as set_folder:
            self.window.run_command("current_data_folder")
        set_folder.assert_not_called()

    def test_data_browser_filter_narrows_tree_by_name(self) -> None:
        folder = self.window.experiment.create_folder("Fe edge")
        keep = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="Fe_L3")
        )
        self.window.experiment.move_item(keep, folder.folder_id)
        hide = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="Ni_L3")
        )
        self.window._refresh_browser()
        workspace = self.window.workspace

        workspace.show_tree_filter()
        self.assertFalse(workspace.edit_tree_filter.isHidden())
        workspace.edit_tree_filter.setText("fe_")
        self.assertFalse(workspace._browser_items[keep].isHidden())
        self.assertTrue(workspace._browser_items[hide].isHidden())
        self.assertFalse(
            workspace._browser_nodes[("folder", folder.folder_id)].isHidden()
        )
        # The filter survives a browser refresh.
        self.window._refresh_browser()
        self.assertTrue(workspace._browser_items[hide].isHidden())
        workspace.hide_tree_filter()
        self.assertTrue(workspace.edit_tree_filter.isHidden())
        self.assertFalse(workspace._browser_items[hide].isHidden())

    def _start_fake_alignment(self, item_id: str) -> None:
        item = self.window.experiment.get(item_id)
        self.window._alignment_running = True
        self.window._alignment_target_id = item_id
        self.window._alignment_source_stack = item.stack
        self.window._alignment_operation_details = {}
        self.window.processing.set_alignment_running(True)

    def _stop_fake_alignment(self) -> None:
        self.window._alignment_running = False
        self.window._alignment_source_stack = None

    def test_data_edit_commands_are_unavailable_for_the_drift_target(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(4, 8, 10), name="aligning")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertTrue(self.window._commands["rotate"].is_enabled())
        self._start_fake_alignment(item_id)

        self.assertFalse(self.window._commands["rotate"].is_enabled())
        self.assertFalse(self.window._commands["background"].is_enabled())
        self.assertTrue(self.window._commands["z_profile"].is_enabled())
        before = self.window.experiment.get(item_id).stack
        try:
            self.window.run_command("rotate")
            self.assertIs(self.window.experiment.get(item_id).stack, before)
        finally:
            self._stop_fake_alignment()

    def test_drift_result_never_overwrites_a_dataset_changed_meanwhile(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(4, 8, 10), name="edited")
        )
        self.window.display_experiment_item(item_id)
        start = self.window.experiment.get(item_id).stack.data.copy()
        self._start_fake_alignment(item_id)
        # An edit that changes the shape arrives while drift is running.
        rotated = ImageStack(np.random.rand(8, 4, 10), name="edited")
        self.window.experiment.update_stack(item_id, rotated, update_name=False)

        with patch.object(QMessageBox, "information") as information:
            self.window._on_alignment_finished(
                start,
                np.zeros((4, 2)),
                np.tile(np.eye(3), (4, 1, 1)),
                ["translation"] * 4,
            )

        information.assert_called_once()
        self.assertFalse(self.window._alignment_running)
        self.assertEqual(
            self.window.experiment.get(item_id).stack.data.shape,
            (8, 4, 10),
        )
        drift = next(
            item
            for item in self.window.experiment.items()
            if item.name == "edited_drift"
        )
        np.testing.assert_allclose(drift.stack.data, start)

    def test_drift_reports_layers_that_could_not_be_aligned(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(3, 6, 6), name="partly")
        )
        data = self.window.experiment.get(item_id).stack.data.copy()
        self._start_fake_alignment(item_id)
        with patch.object(self.window, "notify") as notify:
            self.window._on_alignment_finished(
                data,
                np.zeros((3, 2)),
                np.tile(np.eye(3), (3, 1, 1)),
                ["translation", "translation [fallback]", "translation"],
            )
        message = notify.call_args.args[0]
        self.assertIn("1 layer(s) could not be aligned", message)
        self.assertIn(": 1.", message)
        history = self.window.experiment.get(item_id).stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ]
        self.assertEqual(history[-1]["unaligned_layers"], [1])

    def test_drift_finish_always_clears_running_state(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(2, 4, 4), name="boom")
        )
        self._start_fake_alignment(item_id)
        with patch.object(
            self.window,
            "_apply_alignment_result",
            side_effect=RuntimeError("boom"),
        ), patch.object(QMessageBox, "critical") as critical:
            self.window._on_alignment_finished(None, None, None, [])
        critical.assert_called_once()
        self.assertFalse(self.window._alignment_running)

    def test_manual_drift_tools_appear_only_while_manual_drift_is_on(self) -> None:
        processing = self.window.processing
        processing.btn_manual_drift.setEnabled(True)
        processing.set_manual_drift_state(enabled=False, anchor_set=False, linear_pending=False)
        self.assertTrue(processing.manual_tools.isHidden())
        self.assertFalse(processing.lbl_manual_hint.isHidden())
        processing.set_manual_drift_state(enabled=True, anchor_set=False, linear_pending=False)
        self.assertFalse(processing.manual_tools.isHidden())
        self.assertTrue(processing.lbl_manual_hint.isHidden())

    def test_transform_options_show_only_for_registration_methods(self) -> None:
        processing = self.window.processing
        processing.radio_feature_registration.setChecked(True)
        self.assertFalse(processing.chk_allow_rotation.isHidden())
        for radio in processing.findChildren(QRadioButton):
            if radio.text() == "Correlation":
                radio.setChecked(True)
        self.assertTrue(processing.chk_allow_rotation.isHidden())
        self.assertTrue(processing.chk_allow_skew.isHidden())

    def test_search_commands_button_opens_command_palette(self) -> None:
        self.assertIn("Search commands", self.window.processing.btn_search_commands.text())
        with patch.object(self.window, "show_command_palette") as show:
            self.window.processing.command_palette_requested.disconnect()
            self.window.processing.command_palette_requested.connect(show)
            self.window.processing.btn_search_commands.click()
        show.assert_called_once()

    def test_xmcd_button_uses_two_layer_front_graph(self) -> None:
        data = np.array([[[3.0, 2.0]], [[1.0, 2.0]]])
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="button-pair")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch.object(QMessageBox, "information") as information:
            self.window.processing.btn_calculate_xmcd.click()

        information.assert_not_called()
        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "button-pair_xmcd"
        )
        np.testing.assert_allclose(saved.stack.data[0], [[0.5, 0.0]])

    def test_xmcd_button_prefers_two_selected_images_over_front_stack(self) -> None:
        stack_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 2, 2)), name="front-pair")
        )
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 2, 2), 3.0), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 2, 2), 1.0), name="second")
        )
        self.window.display_experiment_item(stack_id)
        self.window._set_active_window(stack_id)
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)
        with patch("pyathina.app.XMCDSourceDialog", return_value=dialog):
            self.window.processing.btn_calculate_xmcd.click()

        names = [item.name for item in self.window.experiment.items()]
        self.assertNotIn("front-pair_xmcd", names)
        saved = next(
            item for item in self.window.experiment.items() if item.name == "xmcd"
        )
        np.testing.assert_allclose(saved.stack.data, 0.5)

    def test_xmcd_button_explains_sources_for_other_front_graphs(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 2, 2)), name="three-layers")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        before = len(self.window.experiment.items())

        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[item_id],
        ), patch.object(QMessageBox, "information") as information:
            self.window.processing.btn_calculate_xmcd.click()

        information.assert_called_once()
        self.assertIn("two-layer stack", information.call_args.args[2])
        self.assertEqual(len(self.window.experiment.items()), before)

    def test_shift_d_opens_manual_drift_panel_and_enables_crosshair(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-manual-drift")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.run_command("manual_drift")

        panel = self.window.individual_processing_windows.get("drift")
        self.assertIsNotNone(panel)
        self.assertTrue(panel.isVisible())
        self.assertTrue(self.window.processing.btn_manual_drift.isChecked())
        self.assertTrue(display.viewer.crosshair_target.isVisible())

    def test_closing_manual_drift_panel_clears_overlays_and_keeps_corrections(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="manual-close"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.run_command("manual_drift")
        display.viewer.set_crosshair_position(3., 4.)
        self.window.set_manual_drift_anchor()
        self.window.save_global_drift_reference()
        reference = dict(self.window._global_drift_reference)
        display.set_frame(1)
        display.viewer.set_crosshair_position(7., 8.)
        self.window.drift_current_image_manually()
        corrected = self.window.experiment.get(item_id).stack.data.copy()
        self.assertEqual(np.unravel_index(np.argmax(corrected[1]), corrected[1].shape), (4, 3))
        self.window.set_click_to_drift(True)
        self.window.linear_manual_drift()
        self.assertTrue(display.viewer.anchor_marker.isVisible())
        self.assertTrue(display.viewer.global_reference_marker.isVisible())
        self.assertTrue(display.viewer.linear_reference_vline.isVisible())

        self.window.individual_processing_windows["drift"].close()

        self.assertFalse(self.window.processing.btn_manual_drift.isChecked())
        self.assertFalse(self.window.processing.chk_click_drift.isChecked())
        for overlay in (
            display.viewer.vline, display.viewer.hline, display.viewer.crosshair_target,
            display.viewer.anchor_marker, display.viewer.global_reference_marker,
            display.viewer.linear_reference_vline, display.viewer.linear_reference_hline,
        ):
            self.assertFalse(overlay.isVisible())
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, corrected)
        self.assertEqual(self.window._global_drift_reference, reference)
        display.set_frame(0)
        self.window._set_active_window(item_id)
        self.window._on_display_left_clicked(item_id, 6., 6.)
        self.assertEqual(display.current_index, 0)
        self.assertFalse(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, corrected)
        self.window.run_command("manual_drift")
        self.assertTrue(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())

    def test_closing_operations_panel_stops_embedded_manual_drift(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 6, 8))))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window._show_processing_window("drift")
        self.window.set_manual_drift_enabled(True)
        self.window.set_manual_drift_anchor()
        display = self.window.stack_display_windows[item_id]
        self.window.processing_window.close()
        self.assertFalse(self.window.processing.btn_manual_drift.isChecked())
        self.assertFalse(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())

    def test_closing_drift_panel_clears_inactive_images_too(self) -> None:
        displays = []
        for name in ("first", "second"):
            item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 6, 8)), name=name))
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            self.window.run_command("manual_drift")
            self.window.set_manual_drift_anchor()
            displays.append((item_id, self.window.stack_display_windows[item_id]))
        self.window.processing_window.close()
        self.assertTrue(self.window.processing.btn_manual_drift.isChecked())
        self.window.individual_processing_windows["drift"].close()
        for item_id, display in displays:
            self.window._set_active_window(item_id)
            self.assertFalse(display.viewer.crosshair_target.isVisible())
            self.assertFalse(display.viewer.anchor_marker.isVisible())
            self.assertFalse(self.window._manual_drift_state(item_id)["enabled"])

    def test_l_shortcut_opens_profile_window_and_starts_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-line")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_window:
            self.window.run_command("line_profile")

        self.assertIsNotNone(self.window.line_profile_window)
        self.assertTrue(self.window.line_profile_window.isVisible())
        show_window.assert_called_once()
        self.assertIs(show_window.call_args.args[1], display)
        self.assertTrue(self.window.processing.chk_line_roi.isChecked())
        self.assertTrue(display.viewer._line_draw_mode)

    def test_graph_linked_window_geometry_avoids_source_display(self) -> None:
        available = QRect(0, 0, 1000, 700)
        window_size = QSize(260, 240)

        display = QRect(100, 80, 420, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertGreaterEqual(rect.left(), display.right() + 10)
        self.assertFalse(rect.intersects(display))

        display = QRect(720, 80, 260, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertLessEqual(rect.right(), display.left() - 10)
        self.assertFalse(rect.intersects(display))

        display = QRect(120, 40, 760, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertGreaterEqual(rect.top(), display.bottom() + 10)
        self.assertFalse(rect.intersects(display))

    def test_displayed_image_window_starts_on_known_screen(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="placed-display")
        )

        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        screen = display.screen() or QApplication.primaryScreen()
        self.assertIsNotNone(screen)
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        frame = display.frameGeometry()
        self.assertGreaterEqual(frame.left(), available.left())
        self.assertGreaterEqual(frame.top(), available.top())
        self.assertLessEqual(frame.right(), available.right())
        self.assertLessEqual(frame.bottom(), available.bottom())

    def test_recent_experiment_menu_keeps_ten_existing_h5_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                Path(directory) / f"experiment_{index}.h5"
                for index in range(12)
            ]
            for path in paths:
                path.touch()
                self.window._remember_recent_experiment(path)
            self.assertEqual(len(self.window._recent_experiment_paths), 10)
            self.assertEqual(
                self.window._recent_experiment_paths[0],
                str(paths[-1].resolve()),
            )
            self.window._remember_recent_experiment(paths[5])
            self.assertEqual(len(self.window._recent_experiment_paths), 10)
            self.assertEqual(
                self.window._recent_experiment_paths[0],
                str(paths[5].resolve()),
            )
            self.window._rebuild_recent_experiments_menu()
            actions = self.window.recent_experiments_menu.actions()
            self.assertIn("experiment_5.h5", actions[0].text())
            self.assertEqual(actions[0].toolTip(), str(paths[5].resolve()))
            paths[5].unlink()
            self.window._rebuild_recent_experiments_menu()
            self.assertNotIn(
                str(paths[5].resolve()),
                self.window._recent_experiment_paths,
            )

    def test_analysis_tools_are_direct_operations_menu_entries(self) -> None:
        self.assertFalse(hasattr(self.window, "experimental_window"))
        texts = [action.text() for action in self.window.analysis_tool_actions]
        self.assertEqual(
            texts,
            ["Spectral PCA / clusters", "Robust PCA background", "Particle analysis"],
        )
        menu = self.window.operations_menu.actions()
        first = menu.index(self.window.analysis_tool_actions[0])
        last = menu.index(self.window.analysis_tool_actions[-1])
        self.assertTrue(menu[first - 1].isSeparator())
        self.assertTrue(menu[last + 1].isSeparator())

    def test_operations_tabs_can_launch_as_individual_panels(self) -> None:
        page, title = self.window.processing.tab_pages["xmcd"]
        callback = MagicMock()
        self.window.processing.combination_metadata_toggled.connect(
            callback
        )

        self.window._show_individual_processing_window("xmcd")

        individual = self.window.individual_processing_windows[
            "xmcd"
        ]
        self.assertTrue(individual.isVisible())
        self.assertEqual(
            individual.windowTitle(),
            f"athina {title} Panel",
        )
        self.assertIs(individual.centralWidget(), page)
        self.assertIs(page.parent(), individual)
        self.assertTrue(page.isVisible())
        self.assertGreater(page.size().width(), 0)
        self.assertGreater(page.size().height(), 0)
        self.assertEqual(self.window.processing.tabs.indexOf(page), -1)
        self.window.processing.btn_toggle_comb_metadata.click()
        callback.assert_called_once_with(True)

        self.window._show_processing_window()

        self.assertFalse(individual.isVisible())
        self.assertEqual(self.window.processing.tabs.count(), 6)
        self.assertEqual(
            [
                self.window.processing.tabs.tabText(index)
                for index in range(self.window.processing.tabs.count())
            ],
            [
                "Profilers",
                "Drift",
                "Processing",
                "Explore",
                "Magnetism",
                "STXM",
            ],
        )

    def test_explore_images_is_an_individual_panel_with_view_controls(
        self,
    ) -> None:
        page, title = self.window.processing.tab_pages["explore_images"]
        image_page = self.window.processing.tab_pages["image_processing"][0]

        self.assertEqual(title, "Explore")
        for button in (
            self.window.processing.btn_save_roi_view,
            self.window.processing.btn_apply_roi_view,
            self.window.processing.btn_linked_view,
            self.window.processing.btn_rotate_image_from_metadata,
        ):
            self.assertTrue(page.isAncestorOf(button))
            self.assertFalse(image_page.isAncestorOf(button))

        self.window._show_individual_processing_window("explore_images")
        individual = self.window.individual_processing_windows[
            "explore_images"
        ]
        self.assertTrue(individual.isVisible())
        self.assertEqual(
            individual.windowTitle(),
            "athina Explore Panel",
        )
        self.assertIs(individual.centralWidget(), page)

    def test_operations_panels_fit_smaller_monitors_and_scroll(self) -> None:
        for page, _title in self.window.processing.tab_pages.values():
            self.assertIsInstance(page, QScrollArea)
            self.assertTrue(page.widgetResizable())
            self.assertEqual(page.minimumSize().width(), 0)
            self.assertEqual(page.minimumSize().height(), 0)
            self.assertIsNotNone(page.widget())

        panel_window = self.window.processing_window
        panel_window.show()
        self.app.processEvents()
        available = QRect(80, 60, 380, 440)
        panel_window._fit_to_available_geometry(available)
        self.app.processEvents()

        self.assertLessEqual(panel_window.frameGeometry().width(), 380)
        self.assertLessEqual(panel_window.frameGeometry().height(), 440)
        self.assertGreaterEqual(panel_window.frameGeometry().left(), 80)
        self.assertGreaterEqual(panel_window.frameGeometry().top(), 60)
        self.assertLessEqual(panel_window.frameGeometry().right(), 459)
        self.assertLessEqual(panel_window.frameGeometry().bottom(), 499)

        for panel_id in self.window.processing.tab_pages:
            self.window._show_individual_processing_window(panel_id)
            individual = self.window.individual_processing_windows[panel_id]
            individual._fit_to_available_geometry(available)
            self.app.processEvents()
            self.assertLessEqual(individual.frameGeometry().width(), 380)
            self.assertLessEqual(individual.frameGeometry().height(), 440)
            individual.hide()
            self.window.processing.attach_tab(panel_id)

        one_d = self.window.one_d_operations_window
        one_d.show()
        self.app.processEvents()
        one_d._fit_to_available_geometry(QRect(20, 30, 300, 360))
        self.app.processEvents()
        self.assertLessEqual(one_d.frameGeometry().width(), 300)
        self.assertLessEqual(one_d.frameGeometry().height(), 360)
        self.assertEqual(
            self.window.one_d_operations.btn_baseline.text(),
            "Baseline...",
        )
        self.assertEqual(
            self.window.one_d_operations.btn_background.text(),
            "Background...",
        )

        for spin in (
            self.window.processing.spin_reference,
            self.window.processing.spin_upsample,
            self.window.processing.spin_workers,
        ):
            self.assertLessEqual(spin.width(), 86)
            self.assertIn(theme_tokens().disabled_text, spin.styleSheet())
        self.assertEqual(
            self.window.processing.btn_manual_drift.text(),
            "Manual drift",
        )
        self.assertEqual(
            self.window.processing.btn_set_manual_anchor.text(),
            "Anchor",
        )
        self.assertEqual(
            self.window.processing.btn_apply_saved_drift.text(),
            "Apply saved",
        )
        self.assertEqual(
            self.window.processing.btn_apply_saved_drift.toolTip(),
            "Apply saved drift correction",
        )
        for button in (
            self.window.processing.btn_apply_saved_drift,
            self.window.processing.btn_restore,
            self.window.processing.btn_operations_restore,
            self.window.processing.btn_save_roi_view,
            self.window.processing.btn_apply_roi_view,
        ):
            self.assertGreater(button.maximumWidth(), 10000)
            self.assertEqual(button.maximumHeight(), 32)
        for button in (
            self.window.processing.btn_apply_saved_drift,
            self.window.processing.btn_restore,
            self.window.processing.btn_operations_restore,
            self.window.processing.btn_save_roi_view,
        ):
            self.assertIn("border-radius: 6px", button.styleSheet())
            self.assertIn("padding: 2px 8px", button.styleSheet())

    def test_measurement_window_saves_angle_undo_and_clear(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        from pyathina.workspace import MEASUREMENT_METADATA_KEY

        stack = ImageStack(np.zeros((1, 11, 11)), name="marked").with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.start_active_measurement("distance")
        report = display.measurement_report
        self.assertTrue(report.btn_save.isEnabled())
        self.assertFalse(report.btn_undo.isEnabled())
        first, second, corner = display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)

        report.btn_save.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance"])
        self.assertIn("5", records[0]["label"])
        self.assertTrue(report.btn_undo.isEnabled())

        # Angle: a toggle that adds the corner cursor; Save stores the angle.
        report.btn_angle.click()
        self.assertTrue(report.btn_angle.isChecked())
        self.assertTrue(corner.isVisible())
        self.assertTrue(self.window.processing.btn_measure_angle.isChecked())
        corner.setPos(1.0, 6.0)
        report.btn_save.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance", "angle"])
        self.assertIn("90°", records[1]["label"])
        report.btn_angle.click()
        self.assertFalse(corner.isVisible())
        self.assertTrue(self.window.processing.btn_measure_distance.isChecked())

        report.btn_undo.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance"])

        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
        ):
            report.btn_clear.click()
        self.assertEqual(len(display.measurement_marks()), 1)
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            report.btn_clear.click()
        self.assertEqual(display.measurement_marks(), [])
        self.assertEqual(
            self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY], []
        )
        self.assertFalse(report.btn_clear.isEnabled())
        report.close()

    def test_distance_label_follows_the_line_on_screen(self) -> None:
        stack = ImageStack(np.zeros((1, 11, 21)), name="tilted").with_linear_axis_ranges(
            x_range=(0.0, 20.0), y_range=(0.0, 10.0)
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        from pyathina.measurement_marks import mark_to_drawing

        display.viewer.drawing_layer.add_record(mark_to_drawing(
            {"id": "a", "type": "distance", "points": [[2.0, 2.0], [12.0, 8.0]]}
        ))
        QApplication.processEvents()
        mark = display.viewer.drawing_layer.item("a")
        view = display.viewer.plot.vb
        start = view.mapViewToScene(QPointF(2.0, 2.0))
        end = view.mapViewToScene(QPointF(12.0, 8.0))
        import math

        expected = math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x()))
        if abs(expected) > 90:
            expected -= math.copysign(180, expected)
        self.assertAlmostEqual(mark.label_angle(), expected, delta=0.5)
        self.assertLess(abs(mark.label_angle()), 90)  # upright text
        self.assertEqual(mark.label_text(), "D = 11.6619 px")

    def test_image_measurements_scale_reciprocal_angle_and_persist(
        self,
    ) -> None:
        stack = ImageStack(
            np.zeros((1, 11, 11)),
            name="measured",
        ).with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertFalse(self.window.processing.btn_mark_distance.isEnabled())
        self.window.processing.btn_measure_distance.click()
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertTrue(
            self.window.processing.btn_mark_angle.isEnabled()
        )
        self.assertTrue(self.window.processing.btn_mark_distance.isEnabled())
        report_pos = QPoint(123, 157)
        display.measurement_report.move(report_pos)
        self.window.start_active_measurement("distance")
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertEqual(display.measurement_report.pos(), report_pos)
        first, second, corner = display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        position_report = display.measurement_report.lbl_positions.text()
        self.assertIn("Cursor 1", position_report)
        self.assertIn("x=1", position_report)
        self.assertIn("y=2", position_report)
        self.assertIn("#d32f2f", position_report)
        self.assertIn("Cursor 2", position_report)
        self.assertIn("x=4", position_report)
        self.assertIn("y=6", position_report)
        self.assertIn("#1976d2", position_report)
        values = display.measurement_values()
        self.assertEqual(values["raw_dx"], 3.0)
        self.assertEqual(values["raw_dy"], 4.0)
        self.assertEqual(values["raw_distance"], 5.0)
        report_text = display.measurement_report.lbl_values.text()
        self.assertLess(
            report_text.index("distance = 5"),
            report_text.index("Δx = 3"),
        )
        display.measurement_report.close()
        self.assertFalse(first.isVisible())
        self.assertFalse(second.isVisible())
        self.window.processing.btn_measure_distance.click()
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.window.processing.btn_measure_distance.click()
        self.assertFalse(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertFalse(first.isVisible())
        self.window.start_active_measurement("distance")
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            first.setPos(2.0, 3.0)
        self.assertEqual(tuple(second.pos()), (5.0, 7.0))
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)

        display.set_measurement_scale(10.0)
        values = display.measurement_values()
        self.assertEqual(values["scaled_distance"], 10.0)
        display.set_measurement_reciprocal(True, two_pi=False)
        self.assertAlmostEqual(
            display.measurement_values()["reciprocal_distance"],
            0.1,
        )
        display.set_measurement_reciprocal(True, two_pi=True)
        self.assertAlmostEqual(
            display.measurement_values()["reciprocal_distance"],
            2.0 * np.pi / 10.0,
        )

        self.window.processing.btn_measure_angle.click()
        first.setPos(2.0, 1.0)
        second.setPos(1.0, 2.0)
        corner.setPos(1.0, 1.0)
        self.assertAlmostEqual(
            display.measurement_values()["angle_degrees"],
            90.0,
        )
        self.window.processing.btn_mark_angle.click()

        records = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[MEASUREMENT_METADATA_KEY]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["type"], "angle")
        self.assertEqual(records[0]["note"], "")
        self.assertIn("90", records[0]["label"])
        layer = display.viewer.drawing_layer
        mark = layer.item(records[0]["id"])
        self.assertIsNotNone(mark)
        # Without the drawing tools a click on the mark is the image's.
        click_event = MagicMock()
        mark.mouseClickEvent(click_event)
        click_event.ignore.assert_called_once()
        # Edit opens the drawing tools: marks select and relabel there.
        self.window.processing.btn_edit_measurement_markings.click()
        self.assertTrue(layer.is_active())
        self.assertEqual(layer.tool(), "select")
        with patch.object(
            QInputDialog,
            "getText",
            return_value=("A", True),
        ):
            layer.edit_object(records[0]["id"])
        records = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[MEASUREMENT_METADATA_KEY]
        self.assertEqual(records[0]["name"], "A")
        self.assertEqual(records[0]["note"], "")
        self.assertTrue(records[0]["label"].startswith("A ="))
        self.window.processing.btn_edit_measurement_markings.click()
        self.assertFalse(layer.is_active())

        display.close()
        self.app.processEvents()
        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        layer = reopened.viewer.drawing_layer
        self.assertIsNotNone(layer.item(records[0]["id"]))
        self.assertEqual(
            layer.item(records[0]["id"]).label_text(), records[0]["label"]
        )
        layer.select([records[0]["id"]])
        self.assertTrue(layer.delete_selected())
        self.assertEqual(
            self.window.experiment.get(item_id).stack.data_array.attrs[
                MEASUREMENT_METADATA_KEY
            ],
            [],
        )

    def test_scale_bar_tracks_view_and_persists(self) -> None:
        from pyathina.drawing import DRAWING_METADATA_KEY

        stack = ImageStack(
            np.zeros((1, 11, 11)),
            name="calibrated",
        ).with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.run_command("drawing_tools")
        layer = display.viewer.drawing_layer

        with patch.object(
            QInputDialog,
            "getDouble",
            return_value=(2.0, True),
        ):
            self.window.drawing_palette.btn_add_scale_bar.click()

        [record] = layer.records()
        item = layer.item(record["id"])
        self.assertEqual(item.label(), "2 um")

        def length_in_data() -> float:
            vb = display.viewer.plot.vb
            left, right = (vb.mapToView(point) for point in item.handle_points())
            self.assertAlmostEqual(float(left.y()), float(right.y()))
            return float(right.x() - left.x())

        self.assertAlmostEqual(length_in_data(), 2.0)
        [saved] = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual((saved["kind"], saved["length"]), ("scalebar", 2.0))

        # Zooming: the same length in data, the same place in the window.
        right = item.handle_points()[1]
        display.viewer.plot.vb.setRange(
            xRange=(2.0, 6.0),
            yRange=(1.0, 5.0),
            padding=0.0,
        )
        self.app.processEvents()
        self.assertAlmostEqual(length_in_data(), 2.0)
        self.assertAlmostEqual(item.handle_points()[1].x(), right.x(), delta=1.0)

        # Reopened, the dataset shows it again.
        display.close()
        self.app.processEvents()
        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        [record] = reopened.viewer.drawing_layer.records()
        self.assertEqual((record["kind"], record["length"]), ("scalebar", 2.0))

    def test_image_wheel_changes_layer_and_shift_reserves_zoom(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="wheel-stack")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)

        layer_event = MagicMock()
        layer_event.type.return_value = QEvent.Type.Wheel
        layer_event.modifiers.return_value = Qt.KeyboardModifier.NoModifier
        layer_event.angleDelta.return_value = QPoint(0, 120)
        layer_event.pixelDelta.return_value = QPoint()

        consumed = display.viewer.eventFilter(
            display.viewer.viewport(),
            layer_event,
        )

        self.assertTrue(consumed)
        self.assertEqual(display.current_index, 2)
        self.assertEqual(display.slider.value(), 2)
        layer_event.accept.assert_called_once()

        zoom_event = MagicMock()
        zoom_event.type.return_value = QEvent.Type.Wheel
        zoom_event.modifiers.return_value = (
            Qt.KeyboardModifier.ShiftModifier
        )

        consumed = display.viewer.eventFilter(
            display.viewer.viewport(),
            zoom_event,
        )

        self.assertFalse(consumed)
        self.assertEqual(display.current_index, 2)
        zoom_event.accept.assert_not_called()

    def test_dataset_details_tabs_show_metadata_and_history(self) -> None:
        stack = ImageStack(
            np.zeros((2, 3, 4)),
            name="tracked",
            source_path="/data/original.h5",
        )
        stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {
                "operation": "image_binning",
                "function": "bin_stack",
                "factors": {"x": 2, "y": 2, "z": 1},
            }
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.reveal_node("dataset", item_id)
        self.window.workspace._update_preview()

        self.assertEqual(self.window.workspace.details_tabs.count(), 3)
        self.assertIn(
            "/data/original.h5",
            self.window.workspace.inspector_view.toPlainText(),
        )
        history = self.window.workspace.history_text.toPlainText()
        self.assertIn("image_binning", history)
        self.assertIn("bin_stack", history)

    def test_metadata_windows_are_non_modal_and_multiple(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="first-meta")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="second-meta")
        )

        self.window.show_item_metadata(first_id)
        first_window = self.window.metadata_windows[first_id]
        self.assertTrue(first_window.isVisible())
        self.assertFalse(first_window.isModal())

        self.window.show_item_metadata(second_id)
        self.window.display_experiment_item(second_id)
        self.app.processEvents()

        self.assertEqual(
            set(self.window.metadata_windows),
            {first_id, second_id},
        )
        self.assertTrue(first_window.isVisible())
        self.assertTrue(
            self.window.metadata_windows[second_id].isVisible()
        )
        self.assertIn(second_id, self.window.stack_display_windows)

    def test_closed_metadata_window_is_removed_before_shutdown(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="close-meta")
        )
        self.window.show_item_metadata(item_id)
        dialog = self.window.metadata_windows[item_id]

        dialog.reject()
        self.app.processEvents()

        self.assertNotIn(item_id, self.window.metadata_windows)
        self.window._close_data_windows()

    def test_embedded_console_can_create_a_dataset(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 3, 4)), name="console-source")
        )
        self.window.show_python_console()
        console = self.window.python_console_window

        console.input.setText(
            f"session.apply('average', '{item_id}', name='console-average')"
        )
        console.execute_current()
        self.app.processEvents()

        self.assertEqual(len(self.window.experiment), 2)
        self.assertIn(
            "console-average",
            [item.name for item in self.window.experiment.items()],
        )
        self.assertIn("ExperimentItem", console.output.toPlainText())

    def test_dataset_note_is_saved_from_metadata_window(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="noted")
        )
        self.window.show_item_metadata(item_id)
        dialog = self.window.metadata_windows[item_id]

        dialog.note_edit.setPlainText("Feature appears after alignment.")
        dialog.btn_save_note.click()

        note = self.window.experiment.get(item_id).metadata[
            USER_NOTE_METADATA_KEY
        ]
        self.assertEqual(note["text"], "Feature appears after alignment.")
        self.assertIn("created_utc", note)
        self.assertIn("modified_utc", note)
        self.assertIn(
            "Feature appears after alignment.",
            dialog.metadata_view.toPlainText(),
        )

    def test_notebook_editor_updates_model_and_menu(self) -> None:
        notebook = self.window.experiment.add_notebook("Analysis")
        self.window.show_notebook(notebook.notebook_id)
        editor = self.window.notebook_windows[notebook.notebook_id]
        editor.text_edit.setPlainText("Compared XMCD before and after drift.")
        editor.btn_save.click()

        restored = self.window.experiment.get_notebook(
            notebook.notebook_id
        )
        self.assertEqual(
            restored.text,
            "Compared XMCD before and after drift.",
        )
        self.window._rebuild_notebooks_menu()
        self.assertIn(
            "Analysis",
            [action.text() for action in self.window.notebooks_menu.actions()],
        )

    def test_utility_menus_are_grouped_under_utilities(self) -> None:
        top_level = [
            action.text()
            for action in self.window.menuBar().actions()
            if action.text()
        ]
        self.assertIn("Utilities", top_level)
        for title in ("Notebooks", "Scripting", "Commands"):
            self.assertNotIn(title, top_level)

        utilities_menu = next(
            action.menu()
            for action in self.window.menuBar().actions()
            if action.text() == "Utilities"
        )
        # The photoemission database comes first, not in a submenu.
        first = utilities_menu.actions()[0]
        self.assertIs(first, self.window.action_xps_reference)
        self.assertEqual(first.text(), "Photoemission database...")
        self.assertIsNone(first.menu())
        utility_titles = [
            action.text()
            for action in utilities_menu.actions()
            if action.menu() is not None
        ]
        self.assertEqual(utility_titles, ["Notebooks", "Scripting", "Commands"])
        self.assertIs(self.window.notebooks_menu.parent(), utilities_menu)
        self.assertIs(self.window.scripting_menu.parent(), utilities_menu)
        self.assertIs(self.window.commands_menu.parent(), utilities_menu)

    def test_commands_track_favorites_and_recent_usage(self) -> None:
        self.window.set_command_favorite("tasks", True)
        self.window.run_command("tasks")

        self.assertIn("tasks", self.window._favorite_commands)
        self.assertEqual(self.window._recent_commands[0], "tasks")
        self.assertTrue(self.window.task_center.isVisible())

    def test_dataset_move_can_be_undone(self) -> None:
        destination = self.window.experiment.create_folder("Destination")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="movable")
        )
        original_parent = self.window.experiment.get(item_id).parent_id

        self.window.move_experiment_item(item_id, destination.folder_id)
        self.assertEqual(
            self.window.experiment.get(item_id).parent_id,
            destination.folder_id,
        )
        with patch.object(self.window, "_front_window", return_value=self.window):
            self.window.edit_menu.aboutToShow.emit()
            self.assertEqual(self.window.action_undo.text(), "Undo Move")
            self.assertTrue(self.window.action_undo.isEnabled())
            self.window.action_undo.trigger()
            self.assertEqual(
                self.window.experiment.get(item_id).parent_id,
                original_parent,
            )
            self.window.edit_menu.aboutToShow.emit()
            self.assertEqual(self.window.action_undo.text(), "Undo")
            self.assertFalse(self.window.action_undo.isEnabled())

    def test_workplace_spaces_assign_and_pin_windows(self) -> None:
        self.window.show_workplace_spaces()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="space-image")
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(20)
        display = self.window.stack_display_windows[item_id]
        state = self.window.experiment.metadata[
            WORKPLACE_SPACES_METADATA_KEY
        ]
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("Review", True),
        ):
            self.window.create_workplace_space()
        self.assertFalse(display.isVisible())

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(
            state["assignments"][f"image:{item_id}"],
            "Review",
        )
        self.assertTrue(display.isVisible())

        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.AltModifier,
        )
        self.assertEqual(
            state["assignments"][f"image:{item_id}"],
            PINNED_SPACE_TAG,
        )
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.NoModifier,
        )
        self.assertTrue(display.isVisible())
        self.assertTrue(self.window.processing_window.isVisible())

    def test_workplace_spaces_is_independent_window_menu_panel(self) -> None:
        # Named workplace layouts were removed; Spaces manages windows.
        self.assertFalse(hasattr(self.window, "layout_menu"))
        self.assertNotIn("save_layout", self.window._commands)
        self.window.action_workplace_spaces.trigger()
        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertEqual(
            self.window.spaces_panel.windowTitle(),
            "athina Spaces",
        )
        self.assertNotIn(
            self.window.spaces_panel,
            [
                page
                for page, _title in self.window.processing.tab_pages.values()
            ],
        )

    def test_workplace_spaces_do_not_show_utility_panels(self) -> None:
        self.window.one_d_operations_window.hide()
        self.window.task_center.hide()
        self.window._spaces_last_window = self.window.one_d_operations_window

        self.window.show_workplace_spaces()
        self.app.processEvents()

        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())
        self.assertEqual(
            self.window.spaces_panel.lbl_window.text(),
            "Top window: none",
        )

        self.window.set_workplace_space_mode("all")
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())

        self.window._show_task_center()
        self.app.processEvents()
        self.assertTrue(self.window.task_center.isVisible())
        self.window.task_center.hide()
        self.window._workplace_spaces_state()["mode"] = "space"
        self.window.set_workplace_space_mode("all")
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.assertFalse(self.window.task_center.isVisible())

    def test_workplace_spaces_move_linked_view_windows_together(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 6, 7)), name="space-linked-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 6, 7)), name="space-linked-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        self.window._link_views(first_id, second_id)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{first_id}": "Main",
            f"image:{second_id}": "Main",
        }
        self.window._spaces_last_window = first

        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.assertEqual(state["assignments"][f"image:{first_id}"], "Review")
        self.assertEqual(state["assignments"][f"image:{second_id}"], "Review")

    def test_workplace_spaces_unlinked_views_move_independently(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 6, 7)), name="space-unlinked-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 6, 7)), name="space-unlinked-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        self.window._link_views(first_id, second_id)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{first_id}": "Main",
            f"image:{second_id}": "Main",
        }
        self.window._spaces_last_window = first
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.window._unlink_view(first_id)
        self.window._spaces_last_window = first
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.ShiftModifier,
        )

        self.assertNotIn(first_id, self.window._linked_views)
        self.assertNotIn(second_id, self.window._linked_views)
        self.assertEqual(state["assignments"][f"image:{first_id}"], "Main")
        self.assertEqual(
            state["assignments"][f"image:{second_id}"],
            "Review",
        )

    def test_workplace_spaces_move_profile_and_source_together(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-source",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        self.assertIsNotNone(profile)

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Review")
        self.assertEqual(state["assignments"]["live_profile:line"], "Review")

        self.window._spaces_last_window = profile
        self.window._workplace_space_row_clicked(
            0,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.assertEqual(state["assignments"]["live_profile:line"], "Main")

    def test_workplace_spaces_hide_preserves_live_line_profile_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-hide",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 1
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }
        self.window._apply_workplace_space_visibility()
        self.app.processEvents()

        self.assertFalse(display.isVisible())
        self.assertFalse(self.window.line_profile_window.isVisible())
        self.assertFalse(
            getattr(
                self.window.line_profile_window,
                "_suppress_hidden_signal_once",
                False,
            )
        )
        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.line_roi.isVisible())

        state["active_index"] = 0
        self.window._apply_workplace_space_visibility()
        self.app.processEvents()

        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.line_roi.isVisible())

    def test_closed_source_does_not_reopen_live_profile_with_spaces(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-reopen",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()
        self.assertTrue(self.window.line_profile_window.isVisible())

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        display.close()
        self.app.processEvents()

        self.assertNotIn("live_profile:line", state["assignments"])
        self.assertFalse(self.window.line_profile_window.isVisible())
        self.assertEqual(
            getattr(self.window.line_profile_window, "_source_display_item_id", ""),
            "",
        )

        self.window.display_experiment_item(item_id)
        self.app.processEvents()

        self.assertIn(item_id, self.window.stack_display_windows)
        self.assertFalse(self.window.line_profile_window.isVisible())

    def test_hidden_live_profile_does_not_move_or_reopen_with_source(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="space-profile-hidden-move",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        profile = self.window.line_profile_window
        self.assertTrue(profile.isVisible())

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{item_id}": "Main",
            "live_profile:line": "Main",
        }

        profile.close()
        self.app.processEvents()
        self.assertFalse(profile.isVisible())

        self.window._spaces_last_window = display
        self.window._workplace_space_row_clicked(
            1,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.app.processEvents()

        self.assertEqual(state["assignments"][f"image:{item_id}"], "Review")
        self.assertNotEqual(
            state["assignments"].get("live_profile:line"),
            "Review",
        )
        self.assertFalse(profile.isVisible())

    def test_operations_menu_lists_every_window_without_panel(self) -> None:
        titles = [action.text() for action in self.window.menuBar().actions()]
        self.assertIn("Operations", titles)
        menu = next(
            action.menu()
            for action in self.window.menuBar().actions()
            if action.text() == "Operations"
        )
        entries = [
            "-" if action.isSeparator() else action.text()
            for action in menu.actions()
        ]
        self.assertEqual(
            entries,
            [
                "Import...", "-",
                "Operations window (all tabs)", "1D data processing",
                "4D data processing", "-",
                "Profilers", "Drift correction", "Image processing",
                "Explore datasets", "Magnetism", "STXM", "-",
                "Spectral PCA / clusters", "Robust PCA background",
                "Particle analysis", "-",
                "Cleanup experiment...",
            ],
        )

    def test_space_double_click_requests_rename(self) -> None:
        self.window.show_workplace_spaces()
        viewport = self.window.spaces_panel.list_spaces.viewport()
        item_rect = self.window.spaces_panel.list_spaces.visualItemRect(
            self.window.spaces_panel.list_spaces.item(0)
        )
        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("Renamed", True),
        ):
            QTest.mouseDClick(
                viewport,
                Qt.MouseButton.LeftButton,
                pos=item_rect.center(),
            )
        self.assertEqual(
            self.window._workplace_spaces_state()["spaces"][0]["name"],
            "Renamed",
        )

    # ------------------------------------------------ Spaces: who joins where
    def _space_image(self, name: str) -> str:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name=name)
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(20)
        return item_id

    def _two_spaces(self, active: int = 0) -> dict:
        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Review"}]
        state["active_index"] = active
        state["mode"] = "space"
        return state

    def test_window_opened_while_spaces_closed_joins_the_selected_space(self) -> None:
        self.assertFalse(self.window.spaces_panel.isVisible())
        item_id = self._space_image("joins-main")
        state = self.window._workplace_spaces_state()
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.window.show_workplace_spaces()
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())

    def test_reopened_window_from_a_hidden_space_moves_and_shows(self) -> None:
        state = self._two_spaces(active=0)
        self.window.show_workplace_spaces()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="was-in-review")
        )
        state["assignments"][f"image:{item_id}"] = "Review"
        with patch.object(self.window, "notify") as notify:
            self.window.display_experiment_item(item_id)
            QTest.qWait(20)
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")
        self.assertIn("Review", notify.call_args.args[0])

    def test_reopening_an_experiment_keeps_window_spaces(self) -> None:
        main_id = self._space_image("in-main")
        review_id = self._space_image("in-review")
        state = self._two_spaces(active=0)
        state["assignments"][f"image:{review_id}"] = "Review"
        saved = dict(state["assignments"])
        path = Path(tempfile.mkdtemp()) / "spaces.h5"
        self.addCleanup(lambda: path.parent.exists() and __import__("shutil").rmtree(path.parent))
        self.assertTrue(self.window.save_experiment_file(path))
        for panel_open in (False, True):
            if panel_open:
                self.window.show_workplace_spaces()
            else:
                self.window.spaces_panel.close()
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            QTest.qWait(50)
            state = self.window._workplace_spaces_state()
            self.assertEqual(state["assignments"], saved, f"panel open: {panel_open}")
        # With Spaces open, the saved view applies: Review windows are hidden.
        self.assertTrue(self.window.stack_display_windows[main_id].isVisible())
        self.assertFalse(self.window.stack_display_windows[review_id].isVisible())

    def test_opening_spaces_keeps_visible_windows_without_a_space(self) -> None:
        item_id = self._space_image("legacy")
        state = self.window._workplace_spaces_state()
        state["assignments"].clear()  # e.g. an older experiment file
        self.window.show_workplace_spaces()
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())
        self.assertEqual(state["assignments"][f"image:{item_id}"], "Main")

    def test_opening_spaces_does_not_reopen_a_closed_console(self) -> None:
        # The console joins the selected space when it opens. Closed, it
        # stays there (hidden), and opening Spaces used to show it again.
        workspace = self.window.workspace
        workspace.btn_console.click()
        QTest.qWait(20)
        console = self.window.python_console_window
        state = self.window._workplace_spaces_state()
        self.assertEqual(state["assignments"]["python_console"], "Main")
        workspace.btn_console.click()  # closed by the user
        workspace.btn_spaces.click()
        self.assertTrue(self.window.spaces_panel.isVisible())
        self.assertFalse(console.isVisible())
        self.window.set_workplace_space_mode("all")  # every open window
        self.assertFalse(console.isVisible())

    def test_a_window_a_space_hid_then_closed_by_the_user_stays_closed(self) -> None:
        state = self._two_spaces(active=1)
        self.window.show_workplace_spaces()
        self.window.workspace.btn_console.click()  # opens in "Review"
        QTest.qWait(20)
        console = self.window.python_console_window
        self.assertEqual(state["assignments"]["python_console"], "Review")
        no_keys = Qt.KeyboardModifier.NoModifier
        self.window._workplace_space_row_clicked(0, no_keys)  # "Main" hides it
        self.assertFalse(console.isVisible())
        self.window.workspace.btn_console.click()  # opened here by the user
        self.assertTrue(console.isVisible())
        self.window.workspace.btn_console.click()  # and closed
        self.window._workplace_space_row_clicked(1, no_keys)  # back to "Review"
        self.assertFalse(console.isVisible())

    def test_orphans_button_counts_and_stands_out_while_hidden(self) -> None:
        from pyathina.theme import ROLE_PROPERTY

        kept_id = self._space_image("kept")
        orphan_id = self._space_image("orphan")
        state = self._two_spaces(active=1)
        state["assignments"][f"image:{kept_id}"] = "Main"
        state["assignments"][f"image:{orphan_id}"] = "Review"
        self.window.show_workplace_spaces()
        button = self.window.spaces_panel.btn_orphans
        self.assertEqual(button.text(), "Orphans")
        self.assertEqual(button.property(ROLE_PROPERTY), "neutral")
        # Deleting "Review" leaves its window in no space, hidden.
        with patch("pyathina.app.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes):
            self.window.delete_active_workplace_space()
        orphan = self.window.stack_display_windows[orphan_id]
        self.assertFalse(orphan.isVisible())
        self.assertEqual(button.text(), "Orphans (1)")
        self.assertEqual(button.property(ROLE_PROPERTY), "attention")
        self.assertIn("hidden", button.toolTip())
        # Showing the orphans: no longer hidden, so no alert.
        self.window.set_workplace_space_mode("orphans")
        self.assertTrue(orphan.isVisible())
        self.assertEqual(button.text(), "Orphans (1) ✓")
        self.assertEqual(button.property(ROLE_PROPERTY), "neutral")
        # Closing the orphan window clears the count.
        orphan.close()
        QTest.qWait(30)
        self.assertEqual(button.text(), "Orphans ✓")

    def test_same_dataset_can_open_in_multiple_independent_graphs(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="multiple-graphs")
        )
        self.window.display_experiment_item(item_id)
        first = self.window.stack_display_windows[item_id]
        first.set_frame(1)
        self.window.display_experiment_item(item_id)
        second = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == item_id
        )
        second.set_frame(2)

        self.assertIsNot(first, second)
        self.assertEqual(first.current_index, 1)
        self.assertEqual(second.current_index, 2)
        self.window._set_active_window(item_id, first)
        self.assertIs(
            self.window._active_context()[1],
            first,
        )
        self.window._set_active_window(item_id, second)
        self.assertIs(
            self.window._active_context()[1],
            second,
        )

        first.close()
        self.app.processEvents()
        self.assertIs(
            self.window.stack_display_windows[item_id],
            second,
        )
        self.assertEqual(len(self.window._stack_displays_for_item(item_id)), 1)

    def test_image_activation_does_not_reset_browser_model(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="first-image")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="second-image")
        )
        first_tree_item = self.window.workspace._browser_items[first_id]
        self.window.workspace.data_tree.setCurrentItem(first_tree_item)

        with patch.object(
            self.window.workspace,
            "refresh_experiment",
            wraps=self.window.workspace.refresh_experiment,
        ) as refresh:
            self.window.display_experiment_item(first_id)
            self.window.display_experiment_item(second_id)
            self.app.processEvents()

        refresh.assert_not_called()
        first_item = self.window.workspace._browser_items[first_id]
        second_item = self.window.workspace._browser_items[second_id]
        self.assertEqual(first_item.text(0), "first-image")
        self.assertFalse(first_item.font(0).bold())
        self.assertEqual(second_item.text(0), "second-image")
        self.assertTrue(second_item.font(0).bold())
        self.assertIs(
            self.window.workspace.data_tree.currentItem(),
            first_tree_item,
        )

    def test_control_labels_and_menu_structure(self) -> None:
        self.assertEqual(
            self.window.processing.chk_profile_roi.text(),
            "Set Rectangular ROI",
        )
        self.assertEqual(
            self.window.processing.chk_line_roi.text(),
            "Set Line ROI",
        )
        self.assertFalse(hasattr(self.window.processing, "spin_line_width"))
        self.assertTrue(hasattr(self.window.processing, "btn_draw_line"))
        self.assertTrue(hasattr(self.window.processing, "btn_draw_rectangle"))
        self.assertEqual(
            self.window.processing.chk_operations_roi.text(),
            "Set Rectangular ROI",
        )
        self.assertEqual(
            self.window.processing.btn_save_roi_view.text(),
            "Save view",
        )
        self.assertEqual(
            self.window.processing.btn_apply_roi_view.text(),
            "Apply view",
        )
        self.assertFalse(
            hasattr(self.window.workspace, "btn_load_folder_elsewhere")
        )
        self.assertFalse(
            hasattr(self.window.workspace, "btn_load_elsewhere")
        )
        self.assertEqual(
            self.window.workspace.btn_load_selected.text(),
            "Load",
        )
        self.assertEqual(
            self.window.workspace.btn_browse_experiment.text(),
            "Browse…",
        )
        self.assertEqual(
            self.window.workspace.btn_load_stack.text(),
            "Load as stack",
        )
        self.assertEqual(
            self.window.workspace.btn_load_id_stack.text(),
            "Load ID…",
        )
        root_item = self.window.workspace.data_tree.topLevelItem(0)
        self.assertEqual(root_item.text(0), "root")
        self.assertTrue(root_item.font(0).bold())
        menu_names = [
            action.text()
            for action in self.window.menuBar().actions()
            if action.menu() is not None
        ]
        self.assertEqual(
            menu_names[:5], ["File", "Edit", "Operations", "Plot", "Utilities"]
        )
        file_menu = self.window.menuBar().actions()[0].menu()
        self.assertEqual(
            [action.text() for action in file_menu.actions() if action.text()],
            [
                "New Experiment",
                "Open Experiment...",
                "Open Recent .h5 experiment...",
                "Open Igor Pro .h5xp ...",
                "Full HDF5 import...",
                "Set HDF Import Profile...",
                "Save Experiment",
                "Save Experiment As...",
                "Revert Changes...",
                "Export",
            ],
        )
        self.assertEqual(
            [
                action.text()
                for action in self.window.export_menu.actions()
            ],
            ["Image/stack...", "Profile as TXT..."],
        )

    def test_background_dialogs_default_to_all_stack_layers(self) -> None:
        stack = ImageStack(np.zeros((3, 8, 9)), name="scope")
        background = BackgroundRemovalDialog(stack)
        background_with_roi = BackgroundRemovalDialog(
            stack,
            roi_available=True,
        )
        flatten = FlattenBackgroundDialog(stack)
        try:
            self.assertTrue(background.apply_all_layers())
            self.assertFalse(background.use_roi())
            self.assertTrue(background_with_roi.use_roi())
            self.assertTrue(flatten.apply_all_layers())
            self.assertEqual(background.polynomial_order(), 1)
            self.assertEqual(flatten.array_size(), 15)
            self.assertEqual(flatten.pass_count(), 1)
        finally:
            background.close()
            background_with_roi.close()
            flatten.close()

    def test_export_menu_writes_selected_image_and_profile(self) -> None:
        image_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
                name="image export",
            )
        )
        self.window.workspace.reveal_node("dataset", image_id)
        self.window._update_export_actions()
        self.assertTrue(self.window.action_export_image_tiff.isEnabled())
        self.assertFalse(self.window.action_export_profile_txt.isEnabled())

        profile = xr.DataArray(
            [1.0, 2.0],
            dims=("distance",),
            coords={"distance": [0.0, 1.0]},
            name="signal",
        )
        profile_item = self.window.experiment.add_profile(
            profile,
            name="saved profile",
            kind="line profile",
        )

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "image-output.tiff"
            image_dialog = MagicMock()
            image_dialog.exec.return_value = QDialog.DialogCode.Accepted
            image_dialog.export_settings.return_value = (
                image_path,
                "TIFF",
                "stack",
                300,
            )
            with patch(
                "pyathina.app.DatasetImageExportDialog",
                return_value=image_dialog,
            ):
                self.assertTrue(self.window.export_image_dialog())
            self.assertTrue(image_path.is_file())
            np.testing.assert_array_equal(
                tifffile.imread(image_path),
                self.window.experiment.get(image_id).stack.data,
            )

            self.window._refresh_browser(select_id=profile_item.item_id)
            self.window._update_export_actions()
            self.assertFalse(self.window.action_export_image_tiff.isEnabled())
            self.assertTrue(self.window.action_export_profile_txt.isEnabled())
            profile_path = Path(directory) / "profile-output.txt"
            with patch(
                "pyathina.app.QFileDialog.getSaveFileName",
                return_value=(str(profile_path), "Text files (*.txt)"),
            ):
                self.assertTrue(self.window.export_profile_txt_dialog())
            self.assertIn(
                "distance\tsignal",
                profile_path.read_text(encoding="utf-8"),
            )

    def test_display_window_exports_and_copies_rendered_view(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 10, dtype=np.float64).reshape(
                    2, 8, 10
                ),
                name="rendered view",
                source_path="/data/rendered.h5",
            ).with_linear_axis_ranges(
                x_range=(0.0, 9.0),
                y_range=(0.0, 7.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)
        display.viewer.set_roi(2.0, 2.0, 4.0, 3.0)
        display.viewer.show_roi(True)

        image = display._render_displayed_image(1200)
        self.assertEqual(image.width(), 1200)
        self.assertGreater(image.height(), 0)
        self.assertEqual(image.text("Software"), "athina")
        self.assertEqual(image.text("ItemId"), item_id)
        self.assertEqual(image.text("DisplayedLayer"), "1")
        self.assertEqual(image.text("SourcePath"), "/data/rendered.h5")

        axes_only_image = display._render_displayed_image(
            1200,
            image_axes_only=True,
        )
        axes_only_pixels = display._qimage_rgb_array(axes_only_image)
        border = 6
        self.assertTrue(np.all(axes_only_pixels[:border] == 255))
        self.assertTrue(np.all(axes_only_pixels[-border:] == 255))
        self.assertTrue(np.all(axes_only_pixels[:, :border] == 255))
        self.assertTrue(np.all(axes_only_pixels[:, -border:] == 255))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rendered.png"
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.export_settings.return_value = (path, "PNG", 300)
            with patch(
                "pyathina.workspace.DisplayImageExportDialog",
                return_value=dialog,
            ):
                self.assertTrue(display.save_displayed_image())
            self.assertTrue(path.is_file())
            exported = QPixmap(str(path))
            self.assertGreater(exported.width(), display.viewer.width())
            self.assertGreater(exported.height(), 0)
            tiff_path = Path(directory) / "rendered.tiff"
            tiff_dialog = MagicMock()
            tiff_dialog.exec.return_value = QDialog.DialogCode.Accepted
            tiff_dialog.export_settings.return_value = (
                tiff_path,
                "TIFF",
                300,
            )
            with patch(
                "pyathina.workspace.DisplayImageExportDialog",
                return_value=tiff_dialog,
            ) as tiff_dialog_class, patch(
                "pyathina.workspace.tifffile.imwrite",
                wraps=tifffile.imwrite,
            ) as tiff_writer:
                self.assertTrue(display.save_displayed_image())
            tiff_writer.assert_called_once()
            remembered_path = Path(tiff_dialog_class.call_args.args[0])
            self.assertEqual(remembered_path.parent, Path(directory))
            self.assertTrue(tiff_path.is_file())
            tiff_view = tifffile.imread(tiff_path)
            self.assertGreater(tiff_view.shape[1], display.viewer.width())

            for format_name, suffix, signature in (
                ("PDF", ".pdf", b"%PDF"),
                ("SVG", ".svg", b"<?xml"),
            ):
                vector_path = Path(directory) / f"rendered{suffix}"
                vector_dialog = MagicMock()
                vector_dialog.exec.return_value = (
                    QDialog.DialogCode.Accepted
                )
                vector_dialog.export_settings.return_value = (
                    vector_path,
                    format_name,
                    300,
                    True,
                )
                with patch(
                    "pyathina.workspace.DisplayImageExportDialog",
                    return_value=vector_dialog,
                ):
                    self.assertTrue(display.save_displayed_image())
                self.assertTrue(vector_path.is_file())
                self.assertTrue(
                    vector_path.read_bytes().lstrip().startswith(signature)
                )

            self.assertIs(
                display._display_export_target(True),
                display.viewer.plot,
            )
            self.assertIs(
                display._display_export_target(False),
                display.viewer.scene(),
            )

        self.assertTrue(display.copy_displayed_image_to_clipboard())
        clipboard_image = QApplication.clipboard().image()
        self.assertFalse(clipboard_image.isNull())
        self.assertGreaterEqual(clipboard_image.width(), 1600)

    def test_display_export_dialog_defaults_to_tiff(self) -> None:
        dialog = DisplayImageExportDialog(Path.home() / "view")
        try:
            screen = dialog.screen() or QApplication.primaryScreen()
            self.assertIsNotNone(screen)
            available = screen.availableGeometry().adjusted(
                12, 12, -12, -12
            )
            self.assertTrue(available.contains(dialog.geometry()))
            path, format_name, dpi, image_axes_only = (
                dialog.export_settings()
            )
            self.assertEqual(path.suffix, ".tiff")
            self.assertEqual(format_name, "TIFF")
            self.assertEqual(dpi, 300)
            self.assertTrue(image_axes_only)
            self.assertGreaterEqual(dialog.edit_path.minimumWidth(), 560)
            dialog.cmb_format.setCurrentText("JPEG")
            path, format_name, _, _ = dialog.export_settings()
            self.assertEqual(path.suffix, ".jpg")
            self.assertEqual(format_name, "JPEG")
        finally:
            dialog.close()

    def test_dataset_export_dialog_filters_formats_by_scope(self) -> None:
        dialog = DatasetImageExportDialog(
            Path.home() / "stack",
            stack_size=4,
            current_index=2,
        )
        try:
            self.assertEqual(dialog.cmb_scope.currentData(), "stack")
            self.assertEqual(
                [
                    dialog.cmb_format.itemText(index)
                    for index in range(dialog.cmb_format.count())
                ],
                ["TIFF", "PDF", "GIF", "WebP"],
            )
            self.assertEqual(dialog.spin_dpi.value(), 300)

            dialog.cmb_scope.setCurrentIndex(1)

            self.assertEqual(dialog.cmb_scope.currentData(), "image")
            self.assertEqual(
                [
                    dialog.cmb_format.itemText(index)
                    for index in range(dialog.cmb_format.count())
                ],
                ["TIFF", "PNG", "JPEG", "PDF", "WebP", "BMP"],
            )
            dialog.cmb_format.setCurrentText("PNG")
            path, format_name, scope, dpi = dialog.export_settings()
            self.assertEqual(path.suffix, ".png")
            self.assertEqual(format_name, "PNG")
            self.assertEqual(scope, "image")
            self.assertEqual(dpi, 300)
        finally:
            dialog.close()

    def test_double_clicking_loader_folder_does_not_request_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dat_folder = root / "run_01"
            dat_folder.mkdir()
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(dat_folder))
            self.assertTrue(index.isValid())
            requested = []
            self.window.workspace.load_paths_requested.disconnect(
                self.window.load_workspace_paths
            )
            self.window.workspace.load_paths_requested.connect(
                lambda paths: requested.extend(paths)
            )

            self.window.workspace.file_tree.doubleClicked.emit(index)

            self.assertEqual(requested, [])
            self.assertTrue(
                self.window.workspace.file_tree.expandsOnDoubleClick()
            )

    def test_double_clicking_loader_file_requests_single_file_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_file = root / "frame.dat"
            image_file.write_bytes(b"test")
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(image_file))
            self.assertTrue(index.isValid())
            requested = []
            self.window.workspace.load_paths_requested.disconnect(
                self.window.load_workspace_paths
            )
            self.window.workspace.load_paths_requested.connect(
                lambda paths: requested.append(paths)
            )

            self.window.workspace.file_tree.doubleClicked.emit(index)

            self.assertEqual(requested, [[str(image_file)]])

    def test_loader_back_forward_and_up_navigate_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / "child"
            child.mkdir()

            self.window.workspace.set_root_path(root)
            self.window.workspace.set_root_path(child)
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                child.resolve(),
            )
            self.assertTrue(self.window.workspace.btn_loader_back.isEnabled())

            self.window.workspace.btn_loader_back.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                root.resolve(),
            )
            self.assertTrue(
                self.window.workspace.btn_loader_forward.isEnabled()
            )

            self.window.workspace.btn_loader_forward.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                child.resolve(),
            )

            self.window.workspace.btn_loader_up.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                root.resolve(),
            )

    def test_loader_set_root_button_uses_selected_folder_without_dialog(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / "selected"
            selected.mkdir()
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(selected))
            self.assertTrue(index.isValid())
            self.window.workspace.file_tree.selectionModel().select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.app.processEvents()
            self.assertTrue(self.window.workspace.btn_set_root.isEnabled())

            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
            ) as choose_directory:
                self.window.workspace.btn_set_root.click()

            choose_directory.assert_not_called()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                selected.resolve(),
            )

    def test_set_root_without_selected_folder_asks_for_a_folder(self) -> None:
        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "root"
            chosen = Path(directory) / "chosen"
            root.mkdir()
            chosen.mkdir()
            data_file = root / "image.npy"
            np.save(data_file, np.zeros((3, 4), dtype=np.float32))
            workspace.set_root_path(root)
            self.app.processEvents()
            selection = workspace.file_tree.selectionModel()

            # Nothing selected: the dialog opens at the current root.
            selection.clearSelection()
            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
                return_value=str(chosen),
            ) as choose_directory:
                workspace.btn_set_root.click()
            choose_directory.assert_called_once()
            self.assertEqual(
                Path(choose_directory.call_args.args[2]), root.resolve()
            )
            self.assertEqual(Path(workspace.root_edit.text()), chosen.resolve())

            # A file selected, not a folder: the dialog too; Cancel keeps
            # the root.
            workspace.set_root_path(root)
            self.app.processEvents()
            index = workspace.file_model.index(str(data_file))
            self.assertTrue(index.isValid())
            selection.select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
                return_value="",
            ) as choose_directory:
                workspace.btn_set_root.click()
            choose_directory.assert_called_once()
            self.assertEqual(Path(workspace.root_edit.text()), root.resolve())

    def test_import_list_shows_other_files_greyed_and_unloadable(self) -> None:
        workspace = self.window.workspace
        model = workspace.file_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            data = root / "scan.npy"
            np.save(data, np.zeros((3, 4), dtype=np.float32))
            other = root / "MAXIV_R1_ID.json"
            other.write_text("{}")
            workspace.set_root_path(root)
            root_index = model.index(str(root))
            self.assertTrue(self._wait_until(lambda: model.rowCount(root_index) == 2))
            other_index = model.index(str(other))
            data_index = model.index(str(data))

            # Listed, not hidden, but greyed: a folder never looks empty.
            self.assertTrue(other_index.isValid())
            self.assertFalse(model.flags(other_index) & Qt.ItemFlag.ItemIsEnabled)
            self.assertTrue(model.flags(data_index) & Qt.ItemFlag.ItemIsEnabled)
            kind = model.index(other_index.row(), 2, other_index.parent())
            self.assertTrue(self._wait_until(lambda: model.data(kind) == "JSON file"))

            # Neither Select all nor a double-click loads it.
            workspace.file_tree.selectAll()
            self.assertEqual(workspace._selected_paths(), [str(data)])
            requested: list = []
            workspace.load_paths_requested.connect(requested.append)
            workspace._load_double_clicked_file(other_index)
            self.assertEqual(requested, [])
            workspace._load_double_clicked_file(data_index)
            self.assertEqual(requested, [[str(data)]])

    def test_import_list_offers_pictures_in_any_letter_case(self) -> None:
        workspace = self.window.workspace
        model = workspace.file_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            names = {"PHOTO.JPG": "JPEG", "scan.png": "PNG", "movie.gif": "GIF"}
            for name in names:
                (root / name).write_bytes(b"")
            workspace.set_root_path(root)
            root_index = model.index(str(root))
            self.assertTrue(self._wait_until(lambda: model.rowCount(root_index) == 3))
            for name, kind_name in names.items():
                index = model.index(str(root / name))
                self.assertTrue(model.flags(index) & Qt.ItemFlag.ItemIsEnabled, name)
                kind = model.index(index.row(), 2, index.parent())
                self.assertTrue(
                    self._wait_until(lambda: model.data(kind) == kind_name), name
                )

    def _simulate_online_only(self, *names: str) -> threading.Event:
        """Treat the files with these names as kept online only; their
        download waits until the returned event is set."""
        release = threading.Event()

        def online_only(paths):
            return [Path(path) for path in paths if Path(path).name in names]

        def held_download(paths, *, progress=None, cancelled=None, download=None):
            files = [Path(path) for path in paths]
            if progress is not None:
                progress(0, len(files), files[0])
            release.wait(5)
            if progress is not None:
                progress(len(files), len(files), None)
            return True

        for target, fake in (
            ("pyathina.app.online_only_files", online_only),
            ("pyathina.cloud_files.download_files", held_download),
        ):
            patcher = patch(target, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        return release

    def _wait_until(self, condition, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            QTest.qWait(10)
        return bool(condition())

    def test_online_only_file_loads_after_a_background_download(self) -> None:
        experiment = self.window.experiment
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")

            self.window.load_workspace_paths([str(path)])  # double-click, Load

            # Back at once: athina stays usable while the file downloads.
            self.assertEqual(experiment.items(), [])
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Downloading cloud.npy from the cloud (176 B)…",
            )
            release.set()
            self.assertTrue(self._wait_until(lambda: experiment.items()))
            self.assertEqual(experiment.items()[0].name, "cloud.npy")
            self.assertEqual(self.window._downloads, [])
            titles = [title.text() for title, _bar in self.window.task_center._rows.values()]
            self.assertIn("Downloading cloud.npy from the cloud · finished", titles)

    def test_dropped_online_only_files_land_in_the_drop_folder(self) -> None:
        experiment = self.window.experiment
        folder = experiment.create_folder("Drops")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")
            release.set()

            self.window.import_dropped_files([str(path)], folder.folder_id)

            self.assertTrue(self._wait_until(lambda: experiment.items()))
            self.assertEqual(experiment.items()[0].parent_id, folder.folder_id)

    def test_open_experiment_downloads_first_and_recent_keeps_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.h5"
            source = Experiment()
            source.add_stack(ImageStack(np.ones((1, 3, 4)), name="saved"))
            save_experiment_hdf5(source, path)
            release = self._simulate_online_only("cloud.h5")
            release.set()

            self.assertTrue(
                self.window.open_experiment_file(path, confirm_unsaved=False)
            )
            self.assertEqual(
                [item.name for item in self.window.experiment.items()], ["saved"]
            )

            # A failed download is not a broken file: Open Recent keeps it.
            self.window._remember_recent_experiment(path)
            with patch(
                "pyathina.cloud_files.download_files",
                side_effect=OSError("The network went away"),
            ), patch("pyathina.app.QMessageBox.critical") as critical, patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window._open_recent_experiment(str(path))
            critical.assert_called_once()
            self.assertIn("The network went away", critical.call_args.args[2])
            self.assertTrue(self.window._last_open_refused)
            self.assertIn(
                str(path.resolve()),
                [str(Path(p).resolve()) for p in self.window._recent_experiment_paths],
            )

    def test_download_for_a_replaced_experiment_is_not_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")
            self.window.load_workspace_paths([str(path)])

            # Another experiment opens while the file downloads.
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window.create_new_experiment()
            opened = self.window.experiment
            release.set()

            self.assertTrue(self._wait_until(lambda: not self.window._downloads))
            self.assertEqual(opened.items(), [])
            self.assertIn(
                "another experiment is open now",
                self.window.statusBar().currentMessage(),
            )
            # Background tasks says so too, rather than "finished".
            titles = [
                title.text()
                for title, _bar in self.window.task_center._rows.values()
            ]
            self.assertIn(
                "Downloading cloud.npy from the cloud: not loaded, another "
                "experiment is open · cancelled",
                titles,
            )

    def test_subfolder_search_for_a_replaced_experiment_loads_nothing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "sub").mkdir()
            np.save(root / "sub" / "img-0042-001.npy", np.ones((3, 4), np.float32))
            self.window.workspace.set_root_path(root)
            from pyathina.io import find_files_matching as search

            release = threading.Event()

            def held_search(*args, **kwargs):
                release.wait(5)
                return search(*args, **kwargs)

            with patch("pyathina.app.find_files_matching", side_effect=held_search):
                self.assertIsNone(
                    self.window.load_pattern_stack_from_root(
                        "*-0042-*", include_subfolders=True
                    )
                )
                with patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=True,
                ):
                    self.window.create_new_experiment()
                opened = self.window.experiment
                release.set()
                self.assertTrue(
                    self._wait_until(lambda: not self.window._background_calls)
                )
            self.assertEqual(opened.items(), [])
            titles = [
                title.text()
                for title, _bar in self.window.task_center._rows.values()
            ]
            self.assertTrue(
                any(
                    "not loaded, another experiment is open · cancelled" in text
                    for text in titles
                ),
                titles,
            )

    def test_open_recent_keeps_an_experiment_it_could_not_open_yet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kept.h5"
            save_experiment_hdf5(Experiment(), path)
            self.window._remember_recent_experiment(path)

            def recent() -> list[str]:
                return [
                    str(Path(p).resolve())
                    for p in self.window._recent_experiment_paths
                ]

            # Busy with an XMLD fit: refused, and the file stays listed.
            self.window._xmld_fit_thread = object()
            try:
                with patch("pyathina.app.QMessageBox.information") as information:
                    self.window._open_recent_experiment(str(path))
            finally:
                self.window._xmld_fit_thread = None
            information.assert_called_once()
            self.assertIn(str(path.resolve()), recent())

            # A file that cannot be read does leave the list.
            path.write_bytes(b"not an experiment")
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ), patch("pyathina.app.QMessageBox.critical") as critical:
                self.window._open_recent_experiment(str(path))
            critical.assert_called_once()
            self.assertNotIn(str(path.resolve()), recent())

    def test_load_selected_imports_files_individually_and_stays_on_loader(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.npy"
            second = Path(directory) / "second.npy"
            np.save(first, np.zeros((3, 4), dtype=np.float32))
            np.save(second, np.ones((3, 4), dtype=np.float32))
            self.window.workspace.show_import_window()

            self.window.load_workspace_paths([str(first), str(second)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 2)
            self.assertEqual(
                [item.stack.n_images for item in items],
                [1, 1],
            )
            # The Import window stays open for further loading.
            self.assertTrue(self.window.workspace.import_window.isVisible())
            self.window.workspace.import_window.close()

    def test_load_igor_binary_waves_adds_profile_and_image(self) -> None:
        from tests.test_igor_io import _write_test_ibw

        with tempfile.TemporaryDirectory() as directory:
            line = Path(directory) / "line.ibw"
            image = Path(directory) / "image.ibw"
            image_data = np.arange(6, dtype=np.float32).reshape(2, 3)
            _write_test_ibw(
                line,
                np.array([1.0, 4.0, 9.0], np.float32),
                name="line",
                sf_a=[0.5],
                sf_b=[2.0],
                dim_units=["eV"],
            )
            _write_test_ibw(image, image_data, name="image")

            with patch("pyathina.app.QMessageBox.critical") as error:
                self.window.load_workspace_paths([str(line), str(image)])

            error.assert_not_called()
            profile_item, image_item = self.window.experiment.items()
            self.assertEqual(profile_item.name, "line")
            self.assertEqual(profile_item.kind, "Igor wave")
            np.testing.assert_allclose(profile_item.profile.values, [1.0, 4.0, 9.0])
            np.testing.assert_allclose(
                profile_item.profile.coords["x"].values, [2.0, 2.5, 3.0]
            )
            self.assertEqual(image_item.name, "image")
            np.testing.assert_array_equal(image_item.stack.data[0], image_data.T)
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Added 1 dataset(s) and 1 profile(s) separately",
            )

    def test_load_selected_hdf5_without_active_profile_imports_whole_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))
                h5.create_dataset("metadata/temperature", data=83.5)

            self.window.load_workspace_paths([str(path)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 2)
            self.assertEqual(
                [item.stack.data.shape for item in items],
                [(2, 3, 4), (1, 3, 4)],
            )
            self.assertEqual(
                [item.stack.data_array.attrs["h5_dataset_path"] for item in items],
                ["/first", "/nested/second"],
            )

    def test_load_selected_hdf5_uses_active_profile(self) -> None:
        settings = app_settings()
        profile = {
            "name": "Only nested",
            "data_path": "/nested/second",
            "axes": {},
            "metadata": [],
        }
        settings.setValue(
            HDF5ImportProfileDialog.SETTINGS_KEY,
            json.dumps([profile]),
        )
        settings.setValue(
            HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
            "Only nested",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))

            self.window.load_workspace_paths([str(path)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(
                items[0].stack.data_array.attrs["h5_dataset_path"],
                "/nested/second",
            )
            self.assertEqual(items[0].stack.data.shape, (1, 3, 4))

    def test_full_hdf5_import_folder_ignores_active_profile(self) -> None:
        settings = app_settings()
        profile = {
            "name": "Only first",
            "data_path": "/first",
            "axes": {},
            "metadata": [],
        }
        settings.setValue(
            HDF5ImportProfileDialog.SETTINGS_KEY,
            json.dumps([profile]),
        )
        settings.setValue(
            HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
            "Only first",
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first_file = folder / "first-file.h5"
            second_file = folder / "second-file.h5"
            with h5py.File(first_file, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))
            with h5py.File(second_file, "w") as h5:
                h5.create_dataset("third", data=np.full((3, 4), 2.0))

            self.window._load_hdf5_folder(folder)

            items = self.window.experiment.items()
            self.assertEqual(len(items), 3)
            self.assertEqual(
                [item.name for item in items],
                ["first-file.h5", "first-file.h5_0", "second-file.h5"],
            )
            self.assertEqual(
                [item.stack.data_array.attrs["h5_dataset_path"] for item in items],
                ["/first", "/nested/second", "/third"],
            )

    def test_full_hdf5_import_dialog_selects_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))

            with patch(
                "pyathina.app.QFileDialog.getOpenFileNames",
                return_value=([str(path)], "All files (*)"),
            ) as get_files:
                self.window.load_hdf5_folder_dialog()

            get_files.assert_called_once()
            args, _kwargs = get_files.call_args
            self.assertEqual(args[1], "Select HDF5 files for full import")
            self.assertTrue(str(args[3]).startswith("All files"))
            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].name, "full.h5")
            self.assertEqual(
                items[0].stack.data_array.attrs["h5_dataset_path"],
                "/first",
            )

    def test_hdf5_profile_dialog_sets_active_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("entry/data", data=np.zeros((2, 3, 4)))

            dialog = HDF5ImportProfileDialog(path, self.window)
            try:
                dialog.profile_name.setText("Beamline A")
                dialog.data_path.setText("/entry/data")
                dialog._save_current_profile()
                dialog._set_current_profile_active()

                self.assertEqual(
                    HDF5ImportProfileDialog.active_profile_name(),
                    "Beamline A",
                )
                self.assertEqual(
                    HDF5ImportProfileDialog.active_profile()["data_path"],
                    "/entry/data",
                )
            finally:
                dialog.close()

    def test_hdf5_profile_dialog_loads_json_profile_specification(self) -> None:
        profile = {
            "name": "Imported beamline",
            "data_path": "/entry/detector/data",
            "axes": {
                "z": {"path": "/entry/z", "label": "Energy", "units": "eV"},
                "y": {"path": "/entry/y", "label": "Y", "units": "um"},
                "x": {"path": "/entry/x", "label": "X", "units": "um"},
            },
            "metadata": [
                {
                    "path": "/entry/temperature",
                    "label": "Temperature",
                    "units": "K",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "beamline-profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            dialog = HDF5ImportProfileDialog(parent=self.window)
            try:
                with patch(
                    "pyathina.hdf5_profile_dialog.QFileDialog.getOpenFileName",
                    return_value=(str(path), "HDF import profiles (*.json)"),
                ):
                    dialog.btn_load_profile.click()
                self.assertEqual(dialog.profile_name.text(), "Imported beamline")
                self.assertEqual(
                    dialog.data_path.text(),
                    "/entry/detector/data",
                )
                self.assertEqual(
                    dialog.axis_fields["z"][2].text(),
                    "eV",
                )
                self.assertEqual(
                    dialog._table_text(0, 1),
                    "Temperature",
                )
                self.assertEqual(dialog._profiles, [])
            finally:
                dialog.close()

    def test_set_hdf_import_profile_does_not_open_file_picker(self) -> None:
        with (
            patch("pyathina.app.QFileDialog.getOpenFileName") as open_file,
            patch.object(HDF5ImportProfileDialog, "exec", return_value=QDialog.DialogCode.Accepted),
        ):
            self.window.set_hdf_import_profile_dialog()

        open_file.assert_not_called()

    def test_load_stack_combines_selected_files_and_stays_on_loader(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.npy"
            second = Path(directory) / "second.npy"
            np.save(first, np.zeros((3, 4), dtype=np.float32))
            np.save(second, np.ones((3, 4), dtype=np.float32))
            self.window.workspace.show_import_window()

            self.window.load_workspace_stack_paths(
                [str(first), str(second)]
            )

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].stack.n_images, 2)
            # The Import window stays open for further loading.
            self.assertTrue(self.window.workspace.import_window.isVisible())
            self.window.workspace.import_window.close()

    def test_load_id_to_stack_searches_only_current_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            later = root / "image-7206-10.npy"
            earlier = root / "image-7206-2.npy"
            unrelated = root / "image-9999-1.npy"
            nested_match = nested / "image-7206-1.npy"
            np.save(later, np.full((3, 4), 10.0, dtype=np.float32))
            np.save(earlier, np.full((3, 4), 2.0, dtype=np.float32))
            np.save(unrelated, np.full((3, 4), 99.0, dtype=np.float32))
            np.save(nested_match, np.full((3, 4), 1.0, dtype=np.float32))
            self.window.workspace.set_root_path(root)

            with patch(
                "pyathina.app.QInputDialog.getText",
                return_value=("7206", True),
            ):
                self.window.workspace.btn_load_id_stack.click()

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            stack = items[0].stack
            self.assertEqual(stack.name, "w7206")
            self.assertEqual(stack.n_images, 2)
            np.testing.assert_array_equal(stack.data[:, 0, 0], [2.0, 10.0])
            self.assertEqual(
                [
                    str(Path(path).resolve())
                    for path in stack.data_array.attrs["source_files"]
                ],
                [str(earlier.resolve()), str(later.resolve())],
            )
            self.assertEqual(stack.data_array.attrs["load_id"], "7206")
            self.assertEqual(
                stack.data_array.attrs["load_id_search_scope"],
                "root_only",
            )

    def test_load_files_matching_a_pattern_from_the_import_section(self) -> None:
        workspace = self.window.workspace
        self.assertEqual(workspace.pattern_group.title(), "Load files by name")
        self.assertEqual(workspace.btn_load_pattern_stack.text(), "Load matching")
        self.assertIn("Load matching:", workspace.loader_page.toolTip())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub").mkdir()
            for name, value in (
                ("img-0042-10.npy", 10.0),
                ("img-0042-2.npy", 2.0),
                ("img-0043-1.npy", 99.0),
                ("sub/img-0042-1.npy", 1.0),
            ):
                np.save(root / name, np.full((3, 4), value, dtype=np.float32))
            workspace.set_root_path(root)
            workspace.pattern_edit.setText("*-0042-*")
            workspace.btn_load_pattern_stack.click()
            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].name, "w0042")
            stack = items[0].stack
            np.testing.assert_array_equal(stack.data[:, 0, 0], [2.0, 10.0])
            attrs = stack.data_array.attrs
            self.assertEqual(attrs["load_pattern"], "*-0042-*")
            self.assertEqual(attrs["load_pattern_search_scope"], "root_only")
            self.assertEqual(
                attrs["load_pattern_search_root"], str(root.resolve())
            )

            # Subfolders too; Return in the field loads. Walking the folders
            # runs in the background, with athina usable meanwhile.
            workspace.chk_pattern_subfolders.setChecked(True)
            QTest.keyClick(workspace.pattern_edit, Qt.Key.Key_Return)
            self.assertTrue(
                self._wait_until(lambda: len(self.window.experiment.items()) == 2)
            )
            self.assertEqual(self.window._background_calls, [])
            deep = [
                item for item in self.window.experiment.items()
                if item.stack.data_array.attrs.get("load_pattern_search_scope")
                == "subfolders"
            ]
            self.assertEqual(len(deep), 1)
            np.testing.assert_array_equal(
                deep[0].stack.data[:, 0, 0], [1.0, 2.0, 10.0]
            )

            with patch("pyathina.app.QMessageBox.information") as information:
                workspace.pattern_edit.setText("*-9999-*")
                workspace.btn_load_pattern_stack.click()
                self.assertTrue(self._wait_until(lambda: information.called))
            information.assert_called_once()
            self.assertEqual(len(self.window.experiment.items()), 2)

        # The command opens the Import window at the pattern.
        self.window.run_command("load_matching_files")
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()

    def test_rotate_image_window_previews_saves_a_copy_and_overwrites(self) -> None:
        values = np.random.default_rng(1).random((2, 8, 10))
        item_id = self.window.add_stack_to_experiment(
            ImageStack(values, name="tilt")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        processing = self.window.processing
        self.assertEqual(processing.btn_rotate_image.text(), "Rotate image…")
        self.assertTrue(processing.btn_rotate_image.isEnabled())
        processing.btn_rotate_image.click()
        window = self.window.image_rotation_windows[item_id]
        self.assertIsInstance(window, ImageRotationWindow)

        window.slider.setValue(900)
        self.assertEqual(window.angle(), 90.0)
        window.update_preview()
        self.assertEqual(window.image_item.image.shape, (10, 8))
        window.spin_angle.setValue(30.0)
        self.assertEqual(window.slider.value(), 300)
        window.chk_flip.setChecked(True)
        window.chk_flip.setChecked(False)

        window.btn_save_copy.click()
        copies = [i for i in self.window.experiment.items() if i.name == "tilt_rot"]
        self.assertEqual(len(copies), 1)
        expected = rotate_stack(ImageStack(values, name="tilt"), 30.0)
        np.testing.assert_allclose(
            copies[0].stack.data, expected.data, equal_nan=True
        )
        record = copies[0].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "rotate_image")
        self.assertEqual(record["angle_degrees_counterclockwise"], 30.0)
        self.assertFalse(record["vertical_flip"])
        self.assertIsNotNone(
            self.window.stack_display_windows.get(copies[0].item_id)
        )

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            window.btn_overwrite.click()
        item = self.window.experiment.get(item_id)
        self.assertEqual(item.stack.data.shape, expected.data.shape)
        np.testing.assert_allclose(item.stack.data, expected.data, equal_nan=True)
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))
        self.assertEqual(window.angle(), 0.0)
        self.assertEqual(window.stack.data.shape, expected.data.shape)

        # A second launch brings the same window forward; closing forgets it.
        self.window._set_active_window(item_id, display)
        processing.btn_rotate_image.click()
        self.assertIs(self.window.image_rotation_windows[item_id], window)
        window.close()
        QApplication.processEvents()
        self.assertNotIn(item_id, self.window.image_rotation_windows)

    def test_rotate_window_follows_replaced_data_and_closes_with_its_dataset(
        self,
    ) -> None:
        values = np.random.default_rng(2).random((1, 8, 10))
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="tilt"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.open_image_rotation()
        window = self.window.image_rotation_windows[item_id]
        window.set_angle(20.0)
        requests: list = []
        window.save_copy_requested.connect(lambda *args: requests.append(args))

        # The data are replaced, as by Restore from backup: the window shows
        # them from 0° before it acts on an angle chosen for the old data.
        item = self.window.experiment.get(item_id)
        item.stack = ImageStack(values * 2.0, name="tilt")
        window.btn_save_copy.click()
        self.assertEqual(requests, [])
        self.assertIs(window.stack, item.stack)
        self.assertEqual(window.angle(), 0.0)
        self.assertIn("The dataset changed", window.status.text())
        window.btn_save_copy.click()
        self.assertEqual(len(requests), 1)

        # More layers in the replaced data: the Layer field appears, and
        # disappears again with a single layer.
        self.assertTrue(window.layer_field.isHidden())
        item.stack = ImageStack(np.repeat(values, 3, axis=0), name="tilt")
        self.assertTrue(window.refresh_source())
        self.assertFalse(window.layer_field.isHidden())
        item.stack = ImageStack(values, name="tilt")
        self.assertTrue(window.refresh_source())
        self.assertTrue(window.layer_field.isHidden())

        # Removing the dataset closes the window, which holds its data.
        with patch.object(self.window, "_confirm_removal", return_value=True):
            self.window.close_and_remove_dataset(item_id)
        QApplication.processEvents()
        self.assertNotIn(item_id, self.window.image_rotation_windows)
        self.assertIsNone(self.window.experiment.get(item_id))

    def test_fft_button_is_off_during_drift_correction(self) -> None:
        processing = self.window.processing
        processing.set_alignment_running(True)
        try:
            self.assertFalse(processing.btn_fft.isEnabled())
            self.assertFalse(processing.btn_rotate_image.isEnabled())
        finally:
            processing.set_alignment_running(False)

    def test_centre_histogram_shifts_each_layer_in_place_with_a_backup(self) -> None:
        rng = np.random.default_rng(5)
        values = np.stack(
            [rng.normal(0.3, 0.05, (40, 40)), rng.normal(-0.1, 0.05, (40, 40))]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(values, name="xmcd")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.assertTrue(self.window.processing.btn_centre_histogram.isEnabled())
        self.window.processing.btn_centre_histogram.click()
        item = self.window.experiment.get(item_id)
        record = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "centre_histogram")
        self.assertAlmostEqual(record["shifts"][0], 0.3, delta=0.02)
        self.assertAlmostEqual(record["shifts"][1], -0.1, delta=0.02)
        self.assertEqual(record["unfitted_layers"], [])
        np.testing.assert_allclose(
            item.stack.data,
            values - np.reshape(record["shifts"], (2, 1, 1)),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))

    def test_normalise_by_stack_uses_the_selected_stack_and_layers(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((3, 4, 5), 6.0), name="signal")
        )
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.stack([np.full((4, 5), value) for value in (2.0, 3.0, 6.0)]),
                name="flat",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id, display)
        button = self.window.processing.btn_normalize_by_stack
        self.assertTrue(button.isEnabled())

        def run(text: str) -> None:
            with patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[reference_id],
            ), patch(
                "pyathina.app.QInputDialog.getText", return_value=(text, True)
            ):
                button.click()

        def results() -> list:
            return [
                item for item in self.window.experiment.items()
                if item.name.startswith("signal_norm_stack")
            ]

        run("")
        self.assertEqual(len(results()), 1)
        np.testing.assert_allclose(results()[0].stack.data[:, 0, 0], [3.0, 2.0, 1.0])
        record = results()[0].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "normalise_by_stack")
        self.assertIsNone(record["reference_layers"])
        self.assertEqual(record["reference"]["name"], "flat")

        run("0-1")
        averaged = [
            item for item in results()
            if item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1][
                "reference_layers"
            ] == [0, 1]
        ]
        self.assertEqual(len(averaged), 1)
        np.testing.assert_allclose(averaged[0].stack.data, 6.0 / 2.5)

        with patch("pyathina.app.QMessageBox.warning") as warning:
            run("7")
        warning.assert_called_once()
        self.assertEqual(len(results()), 2)

    def test_xps_profiles_from_saved_settings_for_selected_images(self) -> None:
        def image(name: str, start_voltage: float) -> str:
            data = np.broadcast_to(
                start_voltage + np.arange(12, dtype=np.float64), (1, 8, 12)
            ).copy()
            stack = ImageStack(data, name=name)
            stack.data_array.attrs["Start Voltage"] = {
                "value": start_voltage,
                "units": "V",
            }
            stack.data_array.attrs["Photon Energy"] = {
                "value": 100.0,
                "units": "eV",
            }
            return self.window.add_stack_to_experiment(stack)

        first = image("spec_a", 10.0)
        second = image("spec_b", 30.0)
        layered = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 12)), name="layers")
        )
        provider = self.window.workspace.xps_saved_settings_provider
        self.assertFalse(provider())
        with patch("pyathina.app.QMessageBox.information") as information:
            self.assertEqual(
                self.window.xps_profiles_from_saved_settings([first]), []
            )
        information.assert_called_once()

        self.window.display_experiment_item(first)
        display = self.window.stack_display_windows[first]
        self.window._set_active_window(first, display)
        display.viewer._set_line_roi_points(QPointF(2.0, 2.0), QPointF(6.0, 2.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        xps_window = self.window.xps_profile_window
        display.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        xps_window.spin_epp.setValue(0.25)
        self.window.set_xps_scale_from_markers(xps_window)
        self.window.save_xps_profile_parameters(xps_window)
        self.assertTrue(provider())
        saved = self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]
        np.testing.assert_allclose(saved["line_points"], [[2.0, 2.0], [6.0, 2.0]])
        json.dumps(saved)  # kept in the experiment file as JSON

        with patch("pyathina.app.QMessageBox.information") as information:
            made = self.window.xps_profiles_from_saved_settings(
                [first, second, layered]
            )
        information.assert_called_once()  # the stack was skipped
        self.assertIn("layers", information.call_args.args[2])
        profiles = [self.window.experiment.get(item_id) for item_id in made]
        self.assertEqual([item.name for item in profiles], ["spec_a_xps", "spec_b_xps"])
        for item, start_voltage in zip(profiles, (10.0, 30.0)):
            energy = item.profile.coords[item.profile.dims[0]].values
            np.testing.assert_allclose(
                energy,
                np.linspace(start_voltage - 0.5, start_voltage + 0.5, energy.size),
            )
            np.testing.assert_allclose(
                item.profile.values,
                start_voltage + np.linspace(2.0, 6.0, energy.size),
            )
            metadata = get_analysis_metadata(item)
            self.assertTrue(metadata["parameters"]["saved_settings"])

        # A line reaching the image's outer edge (half a pixel beyond the
        # first and last pixel centres, 0 and 11) is on the image.
        saved["line_points"] = [[-0.5, 2.0], [11.5, 2.0]]
        with patch("pyathina.app.QMessageBox.information") as information:
            made = self.window.xps_profiles_from_saved_settings([first])
        information.assert_not_called()
        self.assertEqual(len(made), 1)
        saved["line_points"] = [[-0.5, 2.0], [12.5, 2.0]]
        with patch("pyathina.app.QMessageBox.information") as information:
            self.assertEqual(self.window.xps_profiles_from_saved_settings([first]), [])
        self.assertIn("outside this image", information.call_args.args[2])

    def test_loader_folder_expansion_uses_natural_dat_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            later = folder / "frame10.dat"
            earlier = folder / "frame2.dat"
            later.write_bytes(b"")
            earlier.write_bytes(b"")

            expanded = self.window._expand_loader_paths([folder])

            self.assertEqual(
                [path.name for path in expanded],
                ["frame2.dat", "frame10.dat"],
            )

    def _folder_menu_texts(self, folder_id: str) -> list[str]:
        workspace = self.window.workspace
        node = workspace._browser_nodes[("folder", folder_id)]
        workspace.data_tree.setCurrentItem(node)
        self.app.processEvents()
        captured: list[str] = []

        def capture_actions(menu, *_args, **_kwargs) -> None:
            captured.extend(action.text() for action in menu.actions())

        with patch.object(QMenu, "exec", new=capture_actions):
            workspace._show_data_context_menu(
                workspace.data_tree.visualItemRect(node).center()
            )
        return captured

    def test_folder_note_written_from_the_data_browser(self) -> None:
        workspace = self.window.workspace
        experiment = self.window.experiment
        folder = experiment.create_folder("Sample A")
        self.window._refresh_browser(select_id=folder.folder_id)
        self.window.show()
        self.app.processEvents()

        # Every folder, root too, has Folder note… in its menu.
        self.assertIn("Folder note…", self._folder_menu_texts(folder.folder_id))
        self.assertIn(
            "Folder note…",
            self._folder_menu_texts(experiment.root_folder_id),
        )

        # Show metadata on a folder opens its note window.
        node = workspace._browser_nodes[("folder", folder.folder_id)]
        workspace.data_tree.setCurrentItem(node)
        self.app.processEvents()
        self.assertTrue(workspace.btn_metadata.isEnabled())
        workspace.btn_metadata.click()
        dialog = self.window.folder_note_windows[folder.folder_id]
        self.assertEqual(dialog.windowTitle(), "Folder note - Sample A")
        self.assertEqual(dialog.path_label.text(), "root/Sample A")
        self.assertEqual(dialog.note_edit.toPlainText(), "")

        self.window._experiment_dirty = False
        dialog.note_edit.setPlainText("Fe/Ni bilayer\nannealed at 300 °C")
        dialog.btn_save_note.click()

        self.assertEqual(folder.note, "Fe/Ni bilayer\nannealed at 300 °C")
        self.assertTrue(self.window._experiment_dirty)
        self.assertEqual(
            node.toolTip(0),
            "Data folder\n\nNote:\nFe/Ni bilayer\nannealed at 300 °C",
        )
        # The selection stays; details and Inspector show the note.
        self.assertEqual(
            workspace.selected_node(), ("folder", folder.folder_id)
        )
        self.assertIn(
            "Note: Fe/Ni bilayer …", workspace.preview_details.text()
        )
        self.assertEqual(
            workspace.inspector_view._metadata["Note"], folder.note
        )
        # The same window comes back.
        self.window.show_folder_note(folder.folder_id)
        self.assertIs(self.window.folder_note_windows[folder.folder_id], dialog)

    def test_folder_note_window_follows_the_folder(self) -> None:
        experiment = self.window.experiment
        parent = experiment.create_folder("Beamtime")
        folder = experiment.create_folder("Sample A", parent_id=parent.folder_id)
        self.window._refresh_browser(select_id=folder.folder_id)
        self.window.show_folder_note(folder.folder_id)
        dialog = self.window.folder_note_windows[folder.folder_id]

        self.window.rename_experiment_folder(folder.folder_id, "Sample B")
        self.assertEqual(dialog.windowTitle(), "Folder note - Sample B")
        self.assertEqual(dialog.path_label.text(), "root/Beamtime/Sample B")

        self.window.remove_experiment_folder(folder.folder_id)
        self.assertNotIn(folder.folder_id, self.window.folder_note_windows)

    def test_folder_note_window_and_notes_changed_elsewhere(self) -> None:
        experiment = self.window.experiment
        folder = experiment.create_folder("Sample A")
        self.window._refresh_browser(select_id=folder.folder_id)
        self.window.show_folder_note(folder.folder_id)
        dialog = self.window.folder_note_windows[folder.folder_id]
        yes = QMessageBox.StandardButton.Yes

        # Changed elsewhere (the console refreshes the browser), not edited
        # here: the window shows the new note.
        experiment.set_folder_note(folder.folder_id, "annealed")
        self.window._refresh_browser()
        self.assertEqual(dialog.note_edit.toPlainText(), "annealed")

        # Edited here, then changed elsewhere: the edit stays, and Save note
        # asks before replacing the newer note.
        dialog.note_edit.setPlainText("my text")
        experiment.set_folder_note(folder.folder_id, "console text")
        self.window._refresh_browser()
        self.assertEqual(dialog.note_edit.toPlainText(), "my text")
        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            dialog.btn_save_note.click()
        question.assert_called_once()
        self.assertEqual(folder.note, "console text")
        with patch("pyathina.app.QMessageBox.question", return_value=yes):
            dialog.btn_save_note.click()
        self.assertEqual(folder.note, "my text")
        with patch("pyathina.app.QMessageBox.question") as question:
            dialog.note_edit.setPlainText("my text, later")
            dialog.btn_save_note.click()
        question.assert_not_called()
        self.assertEqual(folder.note, "my text, later")

        # A whitespace-only note (from a file written elsewhere) is no note.
        folder.note = "  \n "
        self.window.workspace._update_preview()
        self.assertNotIn("Note:", self.window.workspace.preview_details.text())

    def test_folder_note_counts_as_an_unsaved_change(self) -> None:
        folder = self.window.experiment.create_folder("Sample A")
        before = self.window._experiment_fingerprint(include_arrays=False)
        self.window.experiment.set_folder_note(folder.folder_id, "annealed")
        self.assertNotEqual(
            before, self.window._experiment_fingerprint(include_arrays=False)
        )

    def test_imported_and_browsed_folders_show_their_notes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.h5"
            source = Experiment()
            sample = source.create_folder("Sample A")
            source.set_folder_note(sample.folder_id, "Fe/Ni bilayer")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="scan"),
                parent_id=sample.folder_id,
            )
            save_experiment_hdf5(source, path)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()
            browser = self.window.experiment_browser_windows[0]
            browsed = browser.tree.topLevelItem(0).child(0)
            self.assertEqual(browsed.text(0), "Sample A")
            self.assertIn("Fe/Ni bilayer", browsed.toolTip(0))

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [{"type": "folder", "id": sample.folder_id}],
                },
                self.window.experiment.root_folder_id,
            )

        imported = next(
            folder
            for folder in self.window.experiment.folders()
            if folder.name == "Sample A"
        )
        self.assertEqual(imported.note, "Fe/Ni bilayer")

    def test_browse_experiment_opens_separate_source_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.h5"
            source = Experiment()
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="browsed")
            )
            save_experiment_hdf5(source, path)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            self.assertEqual(
                len(self.window.experiment_browser_windows),
                1,
            )
            browser = self.window.experiment_browser_windows[0]
            self.assertEqual(browser.source_path, path.resolve())
            root = browser.tree.topLevelItem(0)
            self.assertEqual(root.text(0), "root")
            self.assertEqual(root.child(0).text(0), "browsed")

    def test_browse_h5xp_and_drop_igor_wave_into_data_browser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igor.h5xp"
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            with h5py.File(path, "w") as h5:
                folder = h5.create_group("Igor folder")
                wave = folder.create_dataset("wave", data=source_data)
                wave.attrs["sfA"] = [0.5, 2.0]
                wave.attrs["sfB"] = [10.0, -4.0]
                wave.attrs["dimUnits"] = ["um", "um"]

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            source_folder = root.child(0)
            source_wave = source_folder.child(0)
            node = source_wave.data(0, Qt.ItemDataRole.UserRole)
            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [node],
                },
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            np.testing.assert_array_equal(
                imported.stack.data[0],
                source_data.T,
            )
            np.testing.assert_allclose(
                imported.stack.x_coords,
                [10.0, 10.5, 11.0],
            )
            self.assertEqual(imported.stack.source_path, str(path.resolve()))
            self.assertNotIn("ParentExperiment", imported.metadata)

    def test_load_pxp_browses_it_and_drops_igor_wave_into_data_browser(
        self,
    ) -> None:
        from tests.test_igor_io import (
            _PXP_FOLDER_END,
            _PXP_FOLDER_START,
            _PXP_WAVE,
            _test_ibw_bytes,
            _write_test_pxp,
        )

        workspace = self.window.workspace
        self.assertIn("*.pxp", workspace.file_model.nameFilters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igor.pxp"
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            _write_test_pxp(
                path,
                [
                    (_PXP_FOLDER_START, b"Igor folder"),
                    (
                        _PXP_WAVE,
                        _test_ibw_bytes(
                            source_data,
                            name="wave",
                            sf_a=[0.5, 2.0],
                            sf_b=[10.0, -4.0],
                            dim_units=["um", "um"],
                        ),
                    ),
                    (_PXP_WAVE, _test_ibw_bytes(np.array(["a"]), name="names")),
                    (_PXP_FOLDER_END, b""),
                ],
            )

            # Load, like a double-click, browses an Igor experiment.
            with patch.object(
                workspace, "_selected_paths", return_value=[str(path)]
            ):
                workspace._update_loader_selection_actions()
                self.assertTrue(workspace.btn_browse_experiment.isEnabled())
                workspace.btn_load_selected.click()

            self.assertEqual(self.window.experiment.items(), [])
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Browsing experiment igor.pxp (not imported: 1 text wave)",
            )
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            source_folder = root.child(0)
            self.assertEqual(source_folder.text(0), "Igor folder")
            source_wave = source_folder.child(0)
            node = source_wave.data(0, Qt.ItemDataRole.UserRole)
            self.window.import_experiment_nodes(
                {"source_path": str(path), "nodes": [node]},
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            self.assertEqual(imported.name, "wave")
            np.testing.assert_array_equal(imported.stack.data[0], source_data.T)
            np.testing.assert_allclose(imported.stack.x_coords, [10.0, 10.5, 11.0])
            self.assertEqual(imported.stack.axis_units("y"), "um")
            self.assertEqual(imported.stack.source_path, str(path.resolve()))

    def test_browse_hdf5_file_and_import_selected_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generic.h5"
            source_data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
            with h5py.File(path, "w") as h5:
                entry = h5.create_group("entry")
                entry.create_dataset("data", data=source_data)
                entry.create_dataset("temperature", data=83.5)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            entry_item = root.child(0)
            dataset_item = entry_item.child(0)
            self.assertEqual(entry_item.text(0), "entry")
            self.assertEqual(dataset_item.text(0), "data")
            node = dataset_item.data(0, Qt.ItemDataRole.UserRole)

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [node],
                },
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            self.assertEqual(imported.name, "data")
            self.assertEqual(imported.kind, "HDF5 dataset")
            np.testing.assert_array_equal(imported.stack.data, source_data)
            self.assertEqual(
                imported.stack.data_array.attrs["h5_dataset_path"],
                "/entry/data",
            )

    def test_open_igor_h5xp_imports_packed_data_without_project_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igor.h5xp"
            outside = np.full((3, 4), 7.0, dtype=np.float32)
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            with h5py.File(path, "w") as h5:
                h5.create_dataset("outside_wave", data=outside)
                packed = h5.create_group("Packed Data")
                wave = packed.create_dataset("packed_wave", data=source_data)
                wave.attrs["sfA"] = [0.5, 2.0]
                wave.attrs["sfB"] = [10.0, -4.0]
                packages = packed.create_group("Packages")
                packages.create_dataset("ignored_wave", data=outside)

            with patch(
                "pyathina.app.QFileDialog.getOpenFileName",
                return_value=(
                    str(path),
                    "Igor Pro experiments (*.h5xp)",
                ),
            ):
                actions = self.window.menuBar().actions()[0].menu().actions()
                next(
                    action
                    for action in actions
                    if action.text() == "Open Igor Pro .h5xp ..."
                ).trigger()

            self.assertIsNone(self.window.project_path)
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            self.assertEqual(
                [item.name for item in self.window.experiment.items()],
                ["packed_wave"],
            )
            imported = self.window.experiment.items()[0]
            np.testing.assert_array_equal(
                imported.stack.data[0],
                source_data.T,
            )
            self.assertEqual(imported.stack.source_path, str(path.resolve()))
            self.assertIn(path.resolve(), self.window._source_data_paths())

    def test_import_experiment_preserves_tree_and_resolves_conflicts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parent.h5"
            source = Experiment()
            source_root_item = source.add_stack(
                ImageStack(np.zeros((1, 3, 4)), name="scan")
            )
            processed = source_root_item.stack.copy(deep=True)
            processed.data[:] = 5.0
            source.update_stack(source_root_item.item_id, processed)
            analysis = source.create_folder("Analysis")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="scan"),
                parent_id=analysis.folder_id,
            )
            profile = xr.DataArray(
                [1.0, 2.0],
                dims=("distance",),
                coords={"distance": [0.0, 1.0]},
                attrs={"existing": "metadata"},
            )
            source.add_profile(
                profile,
                name="profile",
                kind="line profile",
                parent_id=analysis.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window.experiment.set_current_folder(destination.folder_id)
            self.window.experiment.add_stack(
                ImageStack(np.full((1, 3, 4), 9.0), name="scan")
            )
            self.window.experiment.create_folder(
                "Analysis",
                parent_id=destination.folder_id,
            )

            payload = {
                "source_path": str(path),
                "nodes": [
                    {"type": "folder", "id": source.root_folder_id}
                ],
            }
            self.window.import_experiment_nodes(
                payload,
                destination.folder_id,
            )
            self.window.import_experiment_nodes(
                payload,
                destination.folder_id,
            )

            root_items = self.window.experiment.items(destination.folder_id)
            self.assertEqual(
                [item.name for item in root_items],
                ["scan", "scan_0", "scan_1"],
            )
            imported_root = root_items[1]
            np.testing.assert_array_equal(imported_root.stack.data, 5.0)
            np.testing.assert_array_equal(
                imported_root.original_stack.data,
                0.0,
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_root.stack.data_array.attrs,
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_root.original_stack.data_array.attrs,
            )

            child_folders = self.window.experiment.folders(
                destination.folder_id
            )
            self.assertEqual(
                [folder.name for folder in child_folders],
                ["Analysis", "Analysis_0", "Analysis_1"],
            )
            first_import_folder = child_folders[1]
            imported_children = self.window.experiment.items(
                first_import_folder.folder_id
            )
            self.assertEqual(
                [item.name for item in imported_children],
                ["scan", "profile"],
            )
            imported_profile = imported_children[1]
            self.assertEqual(
                imported_profile.profile.attrs["existing"],
                "metadata",
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_profile.profile.attrs,
            )

    def test_dropping_source_folder_into_data_browser_imports_subtree(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dropped.hdf5"
            source = Experiment()
            source.add_stack(
                ImageStack(np.zeros((1, 3, 4)), name="not-dropped")
            )
            source_folder = source.create_folder("Imported folder")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="dropped"),
                parent_id=source_folder.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window._refresh_browser(select_id=destination.folder_id)
            tree = self.window.workspace.data_tree
            target = self.window.workspace._browser_nodes[
                ("folder", destination.folder_id)
            ]
            self.window.show()
            self.app.processEvents()
            mime_data = QMimeData()
            mime_data.setData(
                ExperimentSourceTree.MIME_TYPE,
                json.dumps(
                    {
                        "source_path": str(path),
                        "nodes": [
                            {
                                "type": "folder",
                                "id": source_folder.folder_id,
                            }
                        ],
                    }
                ).encode("utf-8"),
            )
            event = QDropEvent(
                QPointF(tree.visualItemRect(target).center()),
                Qt.DropAction.CopyAction,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            tree.dropEvent(event)
            self.app.processEvents()

            self.assertTrue(event.isAccepted())
            self.assertEqual(
                self.window.experiment.items(destination.folder_id),
                [],
            )
            imported_folder = self.window.experiment.folders(
                destination.folder_id
            )[0]
            self.assertEqual(imported_folder.name, "Imported folder")
            self.assertEqual(
                [
                    item.name
                    for item in self.window.experiment.items(
                        imported_folder.folder_id
                    )
                ],
                ["dropped"],
            )

    def test_import_experiment_remaps_copy_source_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "copy-source.h5"
            source = Experiment()
            original = source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="source")
            )
            source.make_copy(original.item_id)
            save_experiment_hdf5(source, path)

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [
                        {"type": "folder", "id": source.root_folder_id}
                    ],
                },
                self.window.experiment.root_folder_id,
            )

            imported_source, imported_copy = self.window.experiment.items()
            self.assertEqual(
                imported_copy.stack.data_array.attrs[COPY_METADATA_KEY][
                    "source_item_id"
                ],
                imported_source.item_id,
            )

    def test_dropping_source_dataset_imports_into_current_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "single-item.h5"
            source = Experiment()
            source_folder = source.create_folder("Source folder")
            source_item = source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="single"),
                parent_id=source_folder.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window.set_current_data_folder(destination.folder_id)
            tree = self.window.workspace.data_tree
            self.window.show()
            self.app.processEvents()
            mime_data = QMimeData()
            mime_data.setData(
                ExperimentSourceTree.MIME_TYPE,
                json.dumps(
                    {
                        "source_path": str(path),
                        "nodes": [
                            {
                                "type": "dataset",
                                "id": source_item.item_id,
                            }
                        ],
                    }
                ).encode("utf-8"),
            )
            event = QDropEvent(
                QPointF(5.0, float(tree.viewport().height() - 2)),
                Qt.DropAction.CopyAction,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )

            tree.dropEvent(event)
            self.app.processEvents()

            self.assertTrue(event.isAccepted())
            imported = self.window.experiment.items(destination.folder_id)
            self.assertEqual([item.name for item in imported], ["single"])
            self.assertNotIn("ParentExperiment", imported[0].metadata)

    def test_browser_places_new_data_in_current_folder(self) -> None:
        folder = self.window.experiment.create_folder("Session")
        self.window.set_current_data_folder(folder.folder_id)

        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="scan")
        )

        item = self.window.experiment.get(item_id)
        self.assertEqual(item.parent_id, folder.folder_id)
        tree_item = self.window.workspace._browser_items[item_id]
        self.assertEqual(
            tree_item.parent().data(0, Qt.ItemDataRole.UserRole),
            folder.folder_id,
        )
        self.assertTrue(tree_item.parent().isExpanded())
        self.assertFalse(tree_item.isHidden())
        folder_item = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        self.assertFalse(folder_item.icon(0).isNull())

    def test_folder_double_click_toggles_expansion(self) -> None:
        folder = self.window.experiment.create_folder("Expandable")
        self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((2, 8, 9)),
                name="inside",
            )
        )
        self.window._refresh_browser(select_id=folder.folder_id)
        folder_item = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        folder_item.setExpanded(False)

        self.window.workspace._handle_data_double_click(folder_item, 0)

        self.assertTrue(folder_item.isExpanded())
        self.assertEqual(
            folder_item.childIndicatorPolicy(),
            folder_item.ChildIndicatorPolicy.ShowIndicator,
        )

    def test_browser_move_signal_moves_dataset_to_folder(self) -> None:
        folder = self.window.experiment.create_folder("Destination")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="scan")
        )
        original_parent = self.window.workspace._browser_items[item_id].parent()

        self.window.workspace.move_item_requested.emit(
            item_id,
            folder.folder_id,
        )

        item = self.window.experiment.get(item_id)
        self.assertEqual(item.parent_id, folder.folder_id)
        tree_item = self.window.workspace._browser_items[item_id]
        self.assertEqual(
            tree_item.parent().data(0, Qt.ItemDataRole.UserRole),
            folder.folder_id,
        )
        self.assertTrue(tree_item.parent().isExpanded())
        self.assertIs(self.window.workspace.data_tree.currentItem(), tree_item)
        self.assertNotIn(
            item_id,
            [
                original_parent.child(index).data(
                    0,
                    Qt.ItemDataRole.UserRole,
                )
                for index in range(original_parent.childCount())
            ],
        )

    def test_remove_button_removes_all_selected_with_one_warning(self) -> None:
        item_ids = [
            self.window.add_stack_to_experiment(
                ImageStack(
                    np.full((1, 3, 4), value, dtype=np.float64),
                    name=f"selected_{value}",
                )
            )
            for value in range(3)
        ]
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[item_ids[0]])
        for item_id in item_ids[1:]:
            self.window.workspace._browser_items[item_id].setSelected(True)
        self.assertEqual(
            self.window.workspace.selected_item_ids(),
            item_ids,
        )

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.workspace.btn_remove.click()

        question.assert_called_once()
        prompt = question.call_args.args[2]
        self.assertEqual(
            prompt,
            "You are about to remove 3 datasets from this experiment. "
            "Do you want to proceed?",
        )
        self.assertNotIn("selected_0", prompt)
        self.assertNotIn("selected_1", prompt)
        self.assertNotIn("selected_2", prompt)
        for item_id in item_ids:
            self.assertIsNone(self.window.experiment.get(item_id))

    def test_bulk_remove_prompt_stays_compact_for_long_names(self) -> None:
        item_ids = [
            self.window.add_stack_to_experiment(
                ImageStack(
                    np.zeros((1, 2, 2)),
                    name=f"dataset_{index}_" + ("very_long_name_" * 20),
                )
            )
            for index in range(25)
        ]

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.remove_experiment_items(item_ids)

        question.assert_called_once()
        prompt = question.call_args.args[2]
        self.assertEqual(
            prompt,
            "You are about to remove 25 datasets from this experiment. "
            "Do you want to proceed?",
        )
        self.assertLess(len(prompt), 100)
        self.assertNotIn("very_long_name", prompt)
        for item_id in item_ids:
            self.assertIsNotNone(self.window.experiment.get(item_id))

    def test_data_browser_remove_takes_the_backup_along(self) -> None:
        experiment = self.window.experiment
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="scan")
        )
        other_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="other")
        )
        yes = QMessageBox.StandardButton.Yes

        # Removing the backup alone keeps its source.
        backup = experiment.create_backup(item_id)
        with patch("pyathina.app.QMessageBox.question", return_value=yes):
            self.window.remove_experiment_items([backup.item_id])
        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNotNone(experiment.get(item_id))

        # A backup can only restore its source: it goes with it.
        backup = experiment.create_backup(item_id)
        with patch(
            "pyathina.app.QMessageBox.question", return_value=yes
        ) as question:
            self.window.remove_experiment_items([item_id])
        self.assertEqual(
            question.call_args.args[2],
            "Remove 'scan' from this experiment? Its backup 'scan_undo' is "
            "removed too.",
        )
        self.assertIsNone(experiment.get(item_id))
        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNotNone(experiment.get(other_id))

        third_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="third")
        )
        experiment.create_backup(third_id)
        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.remove_experiment_items([other_id, third_id])
        self.assertEqual(
            question.call_args.args[2],
            "You are about to remove 2 datasets from this experiment, with "
            "1 backup(s). Do you want to proceed?",
        )

    def _image_menu(self, item_id: str):
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        menu = display.viewer.marquee.view_box.menu
        menu.aboutToShow.emit()
        return display, menu

    def test_image_menu_removes_the_backup(self) -> None:
        experiment = self.window.experiment
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="scan")
        )
        _display, menu = self._image_menu(item_id)
        actions = menu.actions()
        entries = ["----" if a.isSeparator() else a.text() for a in actions]
        start = entries.index("Drawing tools")
        self.assertEqual(
            entries[start + 1 : start + 4],
            ["----", "Remove backup", "Close and remove dataset…"],
        )
        remove_backup, close_remove = actions[start + 2], actions[start + 3]
        self.assertFalse(remove_backup.isEnabled())  # no backup yet
        self.assertEqual(close_remove.shortcut().toString(), "Ctrl+Backspace")

        backup = experiment.create_backup(item_id)
        menu.aboutToShow.emit()
        self.assertTrue(remove_backup.isEnabled())
        self.assertEqual(remove_backup.text(), "Remove backup (scan_undo, 96 B)")

        remove_backup.trigger()  # no question: only the backup goes

        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNotNone(experiment.get(item_id))
        self.assertIn(item_id, self.window.stack_display_windows)
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Removed backup scan_undo (96 B).",
        )
        menu.aboutToShow.emit()
        self.assertFalse(remove_backup.isEnabled())

    def test_close_and_remove_dataset_asks_and_takes_the_backup(self) -> None:
        experiment = self.window.experiment
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="scan")
        )
        backup = experiment.create_backup(item_id)
        display, menu = self._image_menu(item_id)
        close_remove = next(
            action
            for action in menu.actions()
            if action.text() == "Close and remove dataset…"
        )

        with patch.object(
            self.window, "_confirm_removal", return_value=False
        ) as confirm:
            close_remove.trigger()
        _title, text, details = confirm.call_args.args
        self.assertEqual(
            text, "Remove 'scan' from this experiment and close its window?"
        )
        self.assertIn("Its backup 'scan_undo' (96 B) is removed too", details)
        self.assertIsNotNone(experiment.get(item_id))
        self.assertIn(item_id, self.window.stack_display_windows)

        # ⌘⌫ in the image window: a window shortcut, so the Data Browser's
        # ⌘⌫ and Delete keep their meaning.
        action = display.action_close_and_remove
        self.assertEqual(action.shortcut().toString(), "Ctrl+Backspace")
        self.assertEqual(
            action.shortcutContext(), Qt.ShortcutContext.WindowShortcut
        )
        with patch.object(self.window, "_confirm_removal", return_value=True):
            action.trigger()

        self.assertIsNone(experiment.get(item_id))
        self.assertIsNone(experiment.get(backup.item_id))
        self.assertNotIn(item_id, self.window.stack_display_windows)
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Removed scan and its backup from the experiment.",
        )

    def test_cmd_backspace_in_an_image_window_asks_to_remove_it(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 8)), name="scan")
        )
        display, _menu = self._image_menu(item_id)
        for _attempt in range(3):
            display.raise_()
            display.activateWindow()
            QTest.qWait(50)
        if QApplication.activeWindow() is not display:
            self.skipTest("This platform cannot bring the image window to front.")
        display.viewer.setFocus()

        with patch.object(
            self.window, "_confirm_removal", return_value=False
        ) as confirm, patch.object(
            self.window.workspace, "remove_selected"
        ) as browser_remove:
            QTest.keyClick(
                display.viewer,
                Qt.Key.Key_Backspace,
                Qt.KeyboardModifier.ControlModifier,
            )
            # Plain Delete stays with the image (measurement marks).
            QTest.keyClick(display.viewer, Qt.Key.Key_Delete)

        confirm.assert_called_once()
        browser_remove.assert_not_called()
        self.assertIsNotNone(self.window.experiment.get(item_id))

    def test_data_browser_type_uses_data_dimensionality(self) -> None:
        image_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="image-data")
        )
        stack_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 4)), name="stack-data")
        )
        profile = xr.DataArray(
            [1.0, 2.0, 3.0],
            dims=("distance",),
            coords={"distance": [0.0, 1.0, 2.0]},
        )
        line_item = self.window.experiment.add_profile(
            profile,
            name="line-data",
            kind="line profile",
        )
        self.window._refresh_browser()

        self.assertEqual(
            self.window.workspace._browser_items[image_id].text(3),
            "image",
        )
        self.assertEqual(
            self.window.workspace._browser_items[stack_id].text(3),
            "stack",
        )
        self.assertEqual(
            self.window.workspace._browser_items[line_item.item_id].text(3),
            "line",
        )
        self.assertEqual(self.window.experiment.get(image_id).kind, "loaded")
        self.assertEqual(self.window.experiment.get(stack_id).kind, "loaded")

    def test_xmcd_uses_selected_source_order_and_unique_names(self) -> None:
        first_data = np.full((2, 3, 4), 6.0)
        second_data = np.full((2, 3, 4), 2.0)
        first_id = self.window.add_stack_to_experiment(
            ImageStack(first_data, name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(second_data, name="second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (second_id, first_id)
        with patch(
            "pyathina.app.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "xmcd3d"
        )
        np.testing.assert_allclose(saved.stack.data, -0.5)
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "xmcd")
        self.assertEqual(operation["sources"]["w1"]["name"], "second")
        self.assertEqual(operation["sources"]["w2"]["name"], "first")
        self.assertEqual(operation["formula"], "(w1-w2)/(w1+w2)")

        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog.source_ids.return_value = (first_id, second_id)
        with patch(
            "pyathina.app.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()
        self.assertIsNotNone(
            next(
                (
                    item
                    for item in self.window.experiment.items()
                    if item.name == "xmcd3d_0"
                ),
                None,
            )
        )

    def test_single_image_xmcd_keeps_xmcd_name(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 6.0), name="image-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="image-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()

        self.assertIsNotNone(
            next(
                (
                    item
                    for item in self.window.experiment.items()
                    if item.name == "xmcd"
                ),
                None,
            )
        )

    def test_interactive_xmcd_is_non_destructive_and_saves_state(self) -> None:
        first_data = np.full((1, 7, 9), 5.0)
        second_data = np.zeros((1, 7, 9))
        second_data[0, 3, 2] = 2.0
        first_id = self.window.add_stack_to_experiment(
            ImageStack(first_data, name="ix-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(second_data, name="ix-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_interactive_xmcd.click()

        interactive = self.window.interactive_xmcd_windows[-1]
        interactive.show()
        interactive.activateWindow()
        interactive.setFocus()
        self.app.processEvents()
        self.assertFalse(interactive.btn_hist.isChecked())
        QTest.keyClick(interactive, Qt.Key.Key_R)
        self.app.processEvents()
        self.assertTrue(interactive.btn_hist.isChecked())
        self.assertFalse(interactive.chk_lock_levels.isHidden())
        interactive.spin_factor.setValue(2.0)
        interactive.spin_drift.setValue(2)
        QTest.keyClick(interactive, Qt.Key.Key_Right)
        QTest.keyClick(interactive, Qt.Key.Key_Down)
        self.assertEqual(interactive.drift_yx, (2.0, 2.0))
        self.assertEqual(
            self.window.active_window_id,
            interactive.item_id,
        )
        self.assertTrue(self.window.processing.btn_filter_image.isEnabled())
        self.assertTrue(self.window.processing.btn_line_profile.isEnabled())
        self.assertFalse(self.window.processing.btn_align.isEnabled())

        before_filter = interactive.result_stack().data.copy()
        with patch("pyathina.app.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "gaussian"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_filter_image.click()
        self.assertFalse(
            np.array_equal(
                interactive.result_stack().data,
                before_filter,
                equal_nan=True,
            )
        )
        self.assertEqual(
            interactive.result_stack().data_array.attrs[
                IMAGE_OPERATIONS_METADATA_KEY
            ][-1]["operation"],
            "apply_image_filter",
        )

        interactive.viewer._set_line_roi_points(
            QPointF(1.0, 3.0),
            QPointF(7.0, 3.0),
        )
        interactive.viewer.set_line_profile_defined(True)
        interactive.viewer.line_roi.show()
        interactive.viewer._update_line_profile_band()
        profile_window = self.window._ensure_line_profile_window()
        profile_window.show()
        self.window._on_display_line_changed(interactive.item_id)
        self.assertIsNotNone(self.window.line_profile_window)
        self.assertGreater(self.window.line_profile_window._y.size, 0)
        first_profile = self.window.line_profile_window._y.copy()
        interactive.viewer._set_line_roi_points(
            QPointF(1.0, 5.0),
            QPointF(7.0, 5.0),
        )
        interactive.viewer.set_line_profile_defined(True)
        interactive.viewer.line_roi.show()
        interactive.viewer._update_line_profile_band()
        self.window._on_display_line_changed(interactive.item_id)
        self.assertFalse(
            np.array_equal(
                self.window.line_profile_window._y,
                first_profile,
                equal_nan=True,
            )
        )
        np.testing.assert_array_equal(
            self.window.experiment.get(first_id).stack.data,
            first_data,
        )
        np.testing.assert_array_equal(
            self.window.experiment.get(second_id).stack.data,
            second_data,
        )

        interactive.btn_save.click()
        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "iXMCD"
        )
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "interactive_xmcd")
        self.assertEqual(operation["factor"], 2.0)
        self.assertEqual(operation["drift_yx_px"], (2.0, 2.0))
        self.assertIn("warp", operation)
        self.assertEqual(
            operation["warp"]["affine_matrix_xy"],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        self.assertEqual(operation["statistics"]["scope"], "full image")
        self.assertEqual(operation["statistics"]["factor"], 2.0)
        self.assertIn("w1", operation["statistics"])
        self.assertIn("w2_scaled", operation["statistics"])
        self.assertIn("xmcd", operation["statistics"])
        self.assertEqual(operation["sources"]["w1"]["name"], "ix-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "ix-second")

        interactive.btn_restore.click()
        self.assertEqual(interactive.factor, 1.0)
        self.assertEqual(interactive.spin_drift.value(), 1)
        self.assertEqual(interactive.drift_yx, (0.0, 0.0))

    def test_interactive_image_calculation_saves_formula(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 4, 5), 5.0), name="calc-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 4, 5), np.e), name="calc-second")
        )
        self.window.processing.set_active_target(None, None)
        self.assertTrue(
            self.window.processing.btn_interactive_image_calculation.isEnabled()
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_interactive_image_calculation.click()

        interactive = self.window.interactive_xmcd_windows[-1]
        interactive.edit_expression.setText("w1-2*log(w2)")
        interactive.recalculate()
        np.testing.assert_allclose(interactive.result_stack().data, 3.0)

        interactive.btn_save.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "iCalc"
        )
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "interactive_image_calculation")
        self.assertEqual(operation["formula"], "w1-2*log(w2)")
        self.assertEqual(operation["sources"]["w1"]["name"], "calc-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "calc-second")

    def test_image_calculation_dialog_saves_formula(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 5.0), name="calcw-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), np.e), name="calcw-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)
        dialog.expression.return_value = "w1-2*log(w2)"

        with patch("pyathina.app.ImageCalculationDialog", return_value=dialog):
            self.window.processing.btn_image_calculation.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "calculateW"
        )
        np.testing.assert_allclose(saved.stack.data, 3.0)
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "image_calculation")
        self.assertEqual(operation["formula"], "w1-2*log(w2)")
        self.assertEqual(operation["sources"]["w1"]["name"], "calcw-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "calcw-second")

    def test_interactive_image_calculation_prompts_without_two_images(self) -> None:
        self.window.processing.set_active_target(None, None)
        self.assertTrue(
            self.window.processing.btn_interactive_image_calculation.isEnabled()
        )

        with patch("pyathina.app.QMessageBox.information") as information:
            self.window.processing.btn_interactive_image_calculation.click()

        information.assert_called_once()
        self.assertEqual(self.window.interactive_xmcd_windows, [])

    def test_xmcd_validates_dimensions_and_interactive_single_images(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 4)), name="xmcd-stack")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 5)), name="xmcd-mismatch")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        with patch("pyathina.app.QMessageBox.warning") as warning:
            self.window.processing.btn_calculate_xmcd.click()
        self.assertIn("identical dimensions", warning.call_args.args[2])
        self.assertFalse(
            any(
                item.name.startswith("xmcd")
                and item.item_id not in {first_id, second_id}
                for item in self.window.experiment.items()
            )
        )

        matching_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 4)), name="xmcd-stack-2")
        )
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[matching_id].setSelected(True)
        with patch("pyathina.app.QMessageBox.warning") as warning:
            self.window.processing.btn_interactive_xmcd.click()
        self.assertIn("two single images", warning.call_args.args[2])
        self.assertEqual(self.window.interactive_xmcd_windows, [])

    def test_xmcd_combinations_save_pairs_and_toggle_display(self) -> None:
        data = np.stack(
            [
                np.full((3, 4), 6.0),
                np.full((3, 4), 2.0),
                np.full((3, 4), 3.0),
            ]
        )
        stack = ImageStack.from_xarray(
            xr.DataArray(
                data,
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [500.0, 502.0, 505.0],
                        dims=("z",),
                        attrs={"units": "eV"},
                    ),
                    "y": np.arange(3, dtype=np.float64),
                    "x": np.arange(4, dtype=np.float64),
                },
            ),
            name="comb-source",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        self.window.processing.btn_xmcd_combinations.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.name == "xmcdcomb3d"
        )
        self.assertEqual(result.stack.n_images, 3)
        pairs = result.stack.data_array.attrs[
            XMCD_COMBINATION_PAIRS_METADATA_KEY
        ]
        self.assertEqual(
            [pair["z_values"] for pair in pairs],
            [(500.0, 502.0), (500.0, 505.0), (502.0, 505.0)],
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "xmcd_combinations")
        self.assertEqual(operation["pair_count"], 3)
        self.assertEqual(operation["source"]["name"], "comb-source")

        self.window.display_experiment_item(result.item_id)
        display = self.window.stack_display_windows[result.item_id]
        self.assertTrue(display.lbl_combination_pair.isHidden())
        self.window.processing.btn_toggle_comb_metadata.click()
        self.assertFalse(display.lbl_combination_pair.isHidden())
        self.assertEqual(
            display.lbl_combination_pair.text(),
            "XMC(L)D pair: (500, 502) eV",
        )
        display.set_frame(2)
        self.assertEqual(
            display.lbl_combination_pair.text(),
            "XMC(L)D pair: (502, 505) eV",
        )
        self.window.processing.btn_toggle_comb_metadata.click()
        self.assertTrue(display.lbl_combination_pair.isHidden())

    def test_split_stack_xmcd_saves_layer_provenance(self) -> None:
        stack = ImageStack.from_xarray(
            xr.DataArray(
                np.stack(
                    [
                        np.full((2, 3), value, dtype=np.float64)
                        for value in (8.0, 10.0, 12.0, 2.0, 4.0)
                    ]
                ),
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [100.0, 110.0, 120.0, 130.0, 140.0],
                        dims=("z",),
                        attrs={"units": "eV"},
                    ),
                    "y": np.arange(2, dtype=np.float64),
                    "x": np.arange(3, dtype=np.float64),
                },
            ),
            name="split-source",
            source_path="/data/split.h5",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        self.window.processing.btn_split_stack_xmcd.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "split stack xmcd"
        )
        np.testing.assert_allclose(
            result.stack.data,
            (10.0 - 3.0) / 13.0,
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "split_stack_xmcd")
        self.assertEqual(operation["source"]["item_id"], source_id)
        self.assertEqual(operation["w1"]["indices"], [0, 1, 2])
        self.assertEqual(operation["w2"]["indices"], [3, 4])
        self.assertEqual(operation["w1"]["z_values"], [100.0, 110.0, 120.0])
        self.assertEqual(operation["w2"]["z_values"], [130.0, 140.0])
        self.assertEqual(operation["overlap_indices"], [])

    def test_random_sample_xmcd_records_seed_samples_and_overlap(self) -> None:
        stack = ImageStack(
            np.arange(10 * 2 * 3, dtype=np.float64).reshape(10, 2, 3),
            name="random-source",
            source_path="/data/random.h5",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )
        with patch(
            "pyathina.app.QInputDialog.getInt",
            return_value=(6, True),
        ), patch(
            "pyathina.app.random_sample_xmcd_indices",
            return_value=(
                [0, 1, 2, 3, 4, 5],
                [4, 5, 6, 7, 8, 9],
                12345,
            ),
        ):
            self.window.processing.btn_random_sample_xmcd.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "random sample xmcd"
        )
        expected_w1 = np.mean(stack.data[[0, 1, 2, 3, 4, 5]], axis=0)
        expected_w2 = np.mean(stack.data[[4, 5, 6, 7, 8, 9]], axis=0)
        expected = (expected_w1 - expected_w2) / (
            expected_w1 + expected_w2
        )
        np.testing.assert_allclose(result.stack.data[0], expected)
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "random_sample_xmcd")
        self.assertEqual(operation["sample_size"], 6)
        self.assertEqual(operation["random_seed"], 12345)
        self.assertEqual(
            operation["sampling_mode"],
            "independent_without_replacement",
        )
        self.assertEqual(operation["overlap_indices"], [4, 5])
        self.assertEqual(operation["overlap_count"], 2)
        self.assertEqual(operation["w1"]["count"], 6)
        self.assertEqual(operation["w2"]["count"], 6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "random-xmcd.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "random sample xmcd"
        )
        restored_operation = restored.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["random_seed"], 12345)
        self.assertEqual(restored_operation["overlap_indices"], [4, 5])
        self.assertEqual(
            restored_operation["source"]["system_path"],
            "/data/random.h5",
        )

    def test_xmcd_combinations_warns_above_one_hundred_layers(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((16, 2, 3)), name="large-combinations")
        )
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.processing.btn_xmcd_combinations.click()

        question.assert_called_once()
        self.assertIn("120 layers", question.call_args.args[2])
        self.assertFalse(
            any(
                item.kind == "xmcd combinations"
                for item in self.window.experiment.items()
            )
        )

    def test_xmld_fit_can_be_aborted_without_creating_maps(self) -> None:
        rng = np.random.default_rng(2)
        data = 3.0 + rng.normal(0.0, 0.1, (13, 60, 60))
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slow-angular-series")
        )
        before = len(self.window.experiment.items())
        settings = {
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 15.0,
            "fit_function": "K0 + K1*cos(x + K2)",  # iterative path
            "constraints": "K1>1e-3",
            "multiple_initial_values": False,
            "initial_guesses_text": "0",
            "num_workers": 2,
        }
        with (
            patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[source_id],
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.exec",
                return_value=QDialog.DialogCode.Accepted,
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.settings",
                return_value=settings,
            ),
        ):
            self.window.fit_selected_xmld_map()
        progress = self.window._xmld_fit_progress
        self.assertIsNotNone(progress)
        abort_button = progress.findChild(QPushButton)
        self.assertEqual(abort_button.text(), "Abort")
        abort_button.click()
        self.assertTrue(self.window._xmld_fit_worker.cancel_requested)
        deadline = time.monotonic() + 30.0
        while (
            self.window._xmld_fit_thread is not None
            and time.monotonic() < deadline
        ):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.window._xmld_fit_thread)
        self.assertEqual(len(self.window.experiment.items()), before)
        self.assertTrue(self.window.processing.btn_fit_xmld.isEnabled())
        self.assertIn("aborted", self.window.statusBar().currentMessage())

    def test_closing_progress_after_success_is_not_an_abort(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [np.full((4, 4), 2.0 + np.sin(2.0 * (a + 0.1))) for a in angles]
        )
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="quick-angular-series")
        )
        settings = {
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 30.0,
            "fit_function": "K0 + K1*sin(2*(x + K2))",
            "constraints": "K1>1e-3\nK2>-pi/2\nK2<=pi/2",
            "multiple_initial_values": False,
            "initial_guesses_text": "0",
            "num_workers": 1,
        }
        with (
            patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[source_id],
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.exec",
                return_value=QDialog.DialogCode.Accepted,
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.settings",
                return_value=settings,
            ),
        ):
            self.window.fit_selected_xmld_map()
        deadline = time.monotonic() + 30.0
        while (
            self.window._xmld_fit_thread is not None
            and time.monotonic() < deadline
        ):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.window._xmld_fit_thread)
        self.assertNotIn("Abort", self.window.statusBar().currentMessage())
        self.assertTrue(
            any(
                item.name == "quick-angular-series_xmld_phase"
                for item in self.window.experiment.items()
            )
        )
        for window in list(self.window.xmld_inspection_windows):
            window.close()

    def test_xmld_fit_saves_linked_maps_and_provenance(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [
                np.full((2, 3), 5.0 + 1.5 * np.sin(2.0 * (angle + 0.25)))
                for angle in angles
            ]
        )
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="angular-series", source_path="/data/xmld.h5")
        )
        result = fit_xmld_map(data, angles, num_workers=2)
        self.window._capture_xmld_fit_source(self.window.experiment.get(source_id))
        self.window._xmld_fit_settings = {
            "fit_function": "K0 + K1*sin(2*(x + K2))",
            "constraints": "K1>1e-3\nK2>-pi/2\nK2<=pi/2",
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 30.0,
            "angles_degrees": np.rad2deg(angles).tolist(),
            "multiple_initial_values": True,
            "initial_guesses": [-np.pi / 4, 0.0, np.pi / 4],
            "initial_guesses_text": "-pi/4, 0, pi/4",
            "num_workers": 2,
            "fit_id": "fit-123",
        }

        self.window._on_xmld_fit_finished(result)

        outputs = [
            item
            for item in self.window.experiment.items()
            if item.kind in {"xmld fit map", "xmld fit quality"}
        ]
        self.assertEqual(len(outputs), 5)
        self.assertEqual(
            {item.name for item in outputs},
            {
                "angular-series_xmld_offset",
                "angular-series_xmld_amplitude",
                "angular-series_xmld_phase",
                "angular-series_xmld_chisq",
                "angular-series_xmld_success",
            },
        )
        operations = [
            item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            for item in outputs
        ]
        self.assertTrue(
            all(operation["fit_id"] == "fit-123" for operation in operations)
        )
        self.assertTrue(
            all(
                operation["source"]["item_id"] == source_id
                for operation in operations
            )
        )
        phase = next(
            item
            for item in outputs
            if item.name.endswith("_xmld_phase")
        )
        np.testing.assert_allclose(phase.stack.data, np.rad2deg(0.25), atol=1e-5)
        self.assertEqual(phase.stack.data_array.attrs["units"], "deg")
        # Inspection opens only on request, via "Inspect XMLD fit".
        self.assertEqual(len(self.window.xmld_inspection_windows), 0)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[phase.item_id]
        )
        self.window.processing.btn_inspect_xmld.click()
        self.assertEqual(len(self.window.xmld_inspection_windows), 1)
        reopened = self.window.xmld_inspection_windows[0]
        self.assertEqual(reopened.lbl_map.text(), f"{phase.name} (deg)")
        np.testing.assert_allclose(reopened.phase_map, phase.stack.data[0])
        self.assertIn("Inspect XMLD fit", reopened.windowTitle())
        self.assertIn("K2=", reopened.lbl_pixel.text())
        reopened.close()
        self.app.processEvents()

        self.window.workspace.data_tree.clearSelection()
        with patch(
            "pyathina.app.QInputDialog.getItem",
            return_value=(
                "angular-series | fit fit-123 | "
                "K0 + K1*sin(2*(x + K2))",
                True,
            ),
        ) as chooser:
            self.window.processing.btn_inspect_xmld.click()
        chooser.assert_called_once()
        self.assertEqual(len(self.window.xmld_inspection_windows), 1)
        reopened_from_browser = self.window.xmld_inspection_windows[0]
        self.assertEqual(
            reopened_from_browser.lbl_map.text(), f"{phase.name} (deg)"
        )
        reopened_from_browser.close()
        self.app.processEvents()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xmld-fit.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored_phase = next(
            item
            for item in self.window.experiment.items()
            if item.name == "angular-series_xmld_phase"
        )
        restored_operation = restored_phase.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["fit_id"], "fit-123")
        self.assertEqual(
            restored_operation["fit_function"],
            "K0 + K1*sin(2*(x + K2))",
        )
        self.assertTrue(restored_operation["multiple_initial_values"])
        np.testing.assert_allclose(
            restored_operation["initial_guesses"],
            [-np.pi / 4, 0.0, np.pi / 4],
        )
        self.assertEqual(
            restored_operation["source"]["system_path"],
            "/data/xmld.h5",
        )
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[restored_phase.item_id]
        )
        self.window.processing.btn_inspect_xmld.click()
        self.assertEqual(len(self.window.xmld_inspection_windows), 1)
        self.assertIn(
            "K2=",
            self.window.xmld_inspection_windows[0].lbl_pixel.text(),
        )

    def test_xmld_dialog_defaults_to_one_initial_value(self) -> None:
        dialog = XMLDFitDialog(
            ImageStack(np.ones((7, 2, 3)), name="angles")
        )
        try:
            self.assertFalse(
                dialog.chk_multiple_initial_values.isChecked()
            )
            self.assertFalse(dialog.edit_initial_guesses.isEnabled())
            dialog.chk_multiple_initial_values.setChecked(True)
            self.assertTrue(dialog.edit_initial_guesses.isEnabled())
            dialog.edit_initial_guesses.setText("-pi/3, 0, pi/3")
            settings = dialog.settings()
            self.assertTrue(settings["multiple_initial_values"])
            self.assertEqual(
                settings["initial_guesses_text"],
                "-pi/3, 0, pi/3",
            )
        finally:
            dialog.close()

    def test_browser_make_stack_uses_selection_order_and_current_folder(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Stacks")
        self.window.set_current_data_folder(folder.folder_id)
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 1.0), name="first")
        )
        prior = ImageStack(np.full((2, 3, 4), 2.0), name="prior")
        prior.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "second",
            "third",
        ]
        prior_id = self.window.add_stack_to_experiment(prior)
        tree = self.window.workspace.data_tree
        prior_node = self.window.workspace._browser_items[prior_id]
        first_node = self.window.workspace._browser_items[first_id]

        tree.setCurrentItem(prior_node)
        first_node.setSelected(True)
        self.assertEqual(
            self.window.workspace.selected_item_ids(),
            [prior_id, first_id],
        )
        self.assertTrue(self.window.workspace.btn_make_stack.isEnabled())

        self.window.workspace.btn_make_stack.click()

        stacked = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "ath_stack"
        )
        self.assertEqual(stacked.kind, "stack")
        np.testing.assert_array_equal(stacked.stack.data[:2], 2.0)
        np.testing.assert_array_equal(stacked.stack.data[2:], 1.0)
        self.assertEqual(
            stacked.stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY],
            ["second", "third", "first"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stacked.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "ath_stack"
        )
        self.assertEqual(
            restored.stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY],
            ["second", "third", "first"],
        )
        self.assertEqual(
            len(
                restored.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            restored.stack.n_images,
        )

    def test_browser_make_stack_reports_lateral_dimension_mismatch(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 4)), name="second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        with patch("pyathina.app.QMessageBox.critical") as critical:
            self.window.workspace.btn_make_stack.click()

        critical.assert_called_once()
        self.assertIn(
            "same lateral dimensions",
            critical.call_args.args[2],
        )
        self.assertEqual(len(self.window.experiment), 2)

    def test_stack_context_menu_uses_short_and_transient_names(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="second")
        )
        tree = self.window.workspace.data_tree
        first_node = self.window.workspace._browser_items[first_id]
        second_node = self.window.workspace._browser_items[second_id]
        tree.setCurrentItem(first_node)
        second_node.setSelected(True)
        self.window.show()
        self.app.processEvents()
        captured: list[str] = []

        def capture_actions(menu, *_args, **_kwargs) -> None:
            captured.extend(action.text() for action in menu.actions())

        with patch.object(QMenu, "exec", new=capture_actions):
            self.window.workspace._show_data_context_menu(
                tree.visualItemRect(first_node).center()
            )

        self.assertIn("Make stack", captured)
        self.assertIn("Make transient stack", captured)
        self.assertNotIn("Make stack from selected", captured)

    def test_transient_stack_is_displayed_and_deleted_on_close(self) -> None:
        self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="ath_tr_stack")
        )
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="second")
        )

        self.window.make_transient_stack_from_selected(
            [first_id, second_id]
        )

        transient = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "transient stack"
        )
        self.assertEqual(transient.name, "ath_tr_stack_0")
        self.assertIn(
            transient.item_id,
            self.window.stack_display_windows,
        )
        display = self.window.stack_display_windows[transient.item_id]

        display.close()
        self.app.processEvents()

        self.assertIsNone(self.window.experiment.get(transient.item_id))
        self.assertNotIn(
            transient.item_id,
            self.window.stack_display_windows,
        )

    def test_renamed_transient_stack_survives_display_close(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="second")
        )
        self.window.make_transient_stack_from_selected(
            [first_id, second_id]
        )
        transient = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "transient stack"
        )

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("kept_stack", True),
        ):
            self.window.rename_experiment_item(transient.item_id)
        self.window.stack_display_windows[transient.item_id].close()
        self.app.processEvents()

        kept = self.window.experiment.get(transient.item_id)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.name, "kept_stack")

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("ath_tr_stack", True),
        ):
            self.window.rename_experiment_item(transient.item_id)
        self.window.display_experiment_item(transient.item_id)
        self.window.stack_display_windows[transient.item_id].close()
        self.app.processEvents()

        kept = self.window.experiment.get(transient.item_id)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.name, "ath_tr_stack")

    def test_transient_renamed_away_and_back_before_close_survives(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="second")
        )
        self.window.make_transient_stack_from_selected(
            [first_id, second_id]
        )
        transient = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "transient stack"
        )
        for name in ("ath_tr_stack_donotdelete", "ath_tr_stack"):
            with patch(
                "pyathina.app.QInputDialog.getText",
                return_value=(name, True),
            ):
                self.window.rename_experiment_item(transient.item_id)

        self.window.stack_display_windows[transient.item_id].close()
        self.app.processEvents()

        kept = self.window.experiment.get(transient.item_id)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.name, "ath_tr_stack")

    def test_average_single_image_does_nothing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="single")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        before_ids = [
            item.item_id for item in self.window.experiment.items()
        ]

        self.assertFalse(
            self.window.processing.btn_average_stack.isEnabled()
        )
        self.window.average_experiment_item(item_id)

        self.assertEqual(
            [item.item_id for item in self.window.experiment.items()],
            before_ids,
        )

    def test_average_stack_saves_image_and_provenance(self) -> None:
        folder = self.window.experiment.create_folder("Averages")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 2 * 4, dtype=np.float64).reshape(3, 2, 4),
            name="scan",
            source_path="/source/scan.dat",
        )
        stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "first",
            "second",
            "third",
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)

        self.window.processing.btn_average_stack.click()
        self.window.workspace.average_item_requested.emit(source_id)

        averages = [
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "average"
        ]
        self.assertEqual(
            [item.name for item in averages],
            ["scan_avg", "scan_avg_0"],
        )
        np.testing.assert_allclose(
            averages[0].stack.data[0],
            np.mean(stack.data, axis=0),
        )
        self.assertEqual(
            averages[0].stack.data_array.attrs[
                STACKED_IMAGES_METADATA_KEY
            ],
            ["first", "second", "third"],
        )
        operation = averages[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "average_stack")
        self.assertEqual(operation["source"]["item_id"], source_id)
        self.assertEqual(
            operation["source"]["data_browser_path"],
            "root/Averages/scan",
        )
        self.assertEqual(
            averages[0].stack.data_array.attrs[
                LIST_OF_OPERATIONS_METADATA_KEY
            ],
            ["average_stack"],
        )

    def test_flip_stack_is_in_place_and_reverses_layer_metadata(self) -> None:
        stack = ImageStack(
            np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3),
            name="flip",
        ).with_linear_axis_ranges(z_range=(10.0, 40.0))
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "first",
            "second",
            "third",
            "fourth",
        ]
        stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY] = [
            "previous_operation"
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.processing.btn_flip_stack.click()

        self.assertEqual(len(self.window.experiment), 1)
        item = self.window.experiment.get(item_id)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        np.testing.assert_array_equal(item.stack.data, stack.data[::-1])
        np.testing.assert_allclose(item.stack.z_coords, stack.z_coords[::-1])
        self.assertEqual(
            item.stack.data_array.attrs[STACKED_DATA_METADATA_KEY],
            ["fourth", "third", "second", "first"],
        )
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["previous_operation", "reverse_stack"],
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["function"], "reverse_stack")

    def test_rotate_axes_is_in_place_and_records_provenance(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
            name="volume",
            source_path="/source/volume.h5",
        ).with_linear_axis_ranges(
            x_range=(10.0, 13.0),
            y_range=(20.0, 24.0),
            z_range=(100.0, 110.0),
            axis_labels={"x": "sample x", "y": "sample y", "z": "energy"},
            axis_units={"x": "um", "y": "nm", "z": "eV"},
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "layer 0",
            "layer 1",
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch(
            "pyathina.app.QInputDialog.getItem",
            return_value=("XZY  (new X=X, Y=Z, Z=Y)", True),
        ):
            self.window.processing.btn_rotate_axes.click()

        item = self.window.experiment.get(item_id)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        np.testing.assert_array_equal(
            item.stack.data,
            stack.data.transpose(1, 0, 2),
        )
        np.testing.assert_allclose(item.stack.x_coords, stack.x_coords)
        np.testing.assert_allclose(item.stack.y_coords, stack.z_coords)
        np.testing.assert_allclose(item.stack.z_coords, stack.y_coords)
        self.assertEqual(item.stack.axis_units("y"), "eV")
        self.assertEqual(item.stack.axis_units("z"), "nm")
        self.assertNotIn(
            STACKED_DATA_METADATA_KEY,
            item.stack.data_array.attrs,
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "rotate_axes")
        self.assertEqual(operation["permutation"], "XZY")
        self.assertEqual(
            operation["mapping"],
            {"new_x": "x", "new_y": "z", "new_z": "y"},
        )
        self.assertEqual(operation["source_shape"], [2, 3, 4])
        self.assertEqual(operation["result_shape"], [3, 2, 4])
        self.assertEqual(
            operation["archived_source_layer_metadata"][
                STACKED_DATA_METADATA_KEY
            ],
            ["layer 0", "layer 1"],
        )
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["rotate_axes"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotated.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = next(
            candidate
            for candidate in self.window.experiment.items()
            if candidate.name == "volume" and candidate.kind == "processed"
        )
        restored_operation = restored.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["permutation"], "XZY")
        self.assertEqual(
            restored_operation["archived_source_layer_metadata"][
                STACKED_DATA_METADATA_KEY
            ],
            ["layer 0", "layer 1"],
        )

    def test_rotate_image_from_metadata_is_in_place_and_tracked(self) -> None:
        stack = ImageStack(
            np.arange(1 * 3 * 5, dtype=np.float64).reshape(1, 3, 5),
            name="fov-rotation",
            source_path="/source/fov.dat",
        ).with_linear_axis_ranges(
            x_range=(0.0, 8.0),
            y_range=(0.0, 6.0),
            axis_units={"x": "um", "y": "um"},
        )
        stack.data_array.attrs["FOV Rotation"] = {
            "value": 90.0,
            "units": "degree",
        }
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.processing.btn_rotate_image_from_metadata.click()

        item = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, stack.data)
        self.assertEqual(item.kind, "processed")
        self.assertEqual(item.stack.data.shape, (1, 4, 4))
        np.testing.assert_allclose(np.diff(item.stack.x_coords), 2.0)
        np.testing.assert_allclose(np.diff(item.stack.y_coords), 3.0)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "rotate_image_from_metadata",
        )
        self.assertEqual(operation["metadata_rotation_degrees"], 90.0)
        self.assertEqual(operation["applied_rotation_degrees"], -90.0)
        self.assertTrue(operation["vertical_flip"])
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["rotate_image_from_metadata"],
        )

    def test_image_binning_dialog_saves_px_dataset(self) -> None:
        stack = ImageStack(
            np.arange(4 * 6 * 8, dtype=np.float64).reshape(4, 6, 8),
            name="pixels",
        )
        stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY] = [
            "previous_operation"
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app.BinningDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.factors.return_value = (2, 3, 4)
            self.window.processing.btn_bin_image.click()

        binned = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "binned image"
        )
        self.assertEqual(binned.name, "pixels_px")
        self.assertEqual(binned.stack.data.shape, (2, 2, 2))
        self.assertEqual(
            binned.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["previous_operation", "bin_stack"],
        )
        operation = binned.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["factors"], {"x": 4, "y": 3, "z": 2})

    def test_image_resampling_dialog_saves_resampled_dataset(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
            name="sample",
        ).with_linear_axis_ranges(
            x_range=(1.0, 4.0),
            y_range=(2.0, 6.0),
            z_range=(10.0, 20.0),
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app.ResamplingDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.target_shape.return_value = (3, 5, 7)
            dialog.interpolation_method.return_value = "cubic"
            self.window.processing.btn_resample_image.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "resampled image"
        )
        self.assertEqual(result.name, "sample_resampled")
        self.assertEqual(result.stack.data.shape, (3, 5, 7))
        self.assertEqual(
            result.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["resample_stack"],
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["interpolation"], "cubic")
        np.testing.assert_allclose(
            [result.stack.x_coords[0], result.stack.x_coords[-1]],
            [1.0, 4.0],
        )

    def test_remove_background_updates_source_and_creates_backup(self) -> None:
        y_grid, x_grid = np.indices((8, 10), dtype=np.float64)
        original = np.stack(
            [
                4.0 + x_grid + 2.0 * y_grid,
                9.0 - 0.5 * x_grid + y_grid,
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="background")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app.BackgroundRemovalDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "surface"
            dialog.polynomial_order.return_value = 1
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = False
            self.window.processing.btn_remove_background.click()

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "background_undo")
        np.testing.assert_array_equal(backup.stack.data, original)
        np.testing.assert_allclose(source.stack.data, 0.0, atol=1e-10)
        self.assertEqual(source.kind, "processed")
        self.assertEqual(
            source.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["remove_background"],
        )
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "surface")
        self.assertEqual(operation["polynomial_order"], 1)
        self.assertEqual(operation["apply_to"], "all_layers")
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.assertTrue(
            self.window.processing.btn_operations_restore.isEnabled()
        )
        self.assertEqual(widget_role(self.window.processing.btn_restore), "danger")
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "danger")

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.processing.btn_operations_restore.click()
        question.assert_not_called()
        np.testing.assert_array_equal(source.stack.data, original)
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "neutral")

    def test_remove_background_can_fit_only_active_roi(self) -> None:
        y_grid, x_grid = np.indices((9, 11), dtype=np.float64)
        plane = 7.0 + 2.5 * x_grid - 1.25 * y_grid
        image = plane.copy()
        image[:, :2] += 1000.0
        stack = ImageStack(image[np.newaxis, ...], name="roi-background")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        roi_pixel = (2, 1, 7, 7)
        roi_physical = stack.pixel_roi_to_physical(roi_pixel)
        display.show_roi(True)
        display.viewer.set_roi(*roi_physical)

        with patch("pyathina.app.BackgroundRemovalDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "surface"
            dialog.polynomial_order.return_value = 1
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = True
            self.window.processing.btn_remove_background.click()

        source = self.window.experiment.get(item_id)
        np.testing.assert_allclose(
            source.stack.data[0, 1:8, 2:9],
            0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            source.stack.data[0, :, :2],
            1000.0,
            atol=1e-10,
        )
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["fit_roi"]["pixel"], roi_pixel)

    def test_flatten_background_current_layer_creates_backup(self) -> None:
        original = np.stack(
            [
                np.full((7, 9), 2.0),
                np.full((7, 9), 5.0),
                np.full((7, 9), 8.0),
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="flatten")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)
        self.window._set_active_window(item_id)

        with patch("pyathina.app.FlattenBackgroundDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.array_size.return_value = 3
            dialog.pass_count.return_value = 2
            dialog.flattening_method.return_value = "median"
            dialog.apply_all_layers.return_value = False
            self.window.processing.btn_flatten_background.click()

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        np.testing.assert_array_equal(source.stack.data[0], original[0])
        np.testing.assert_allclose(source.stack.data[1], 0.0)
        np.testing.assert_array_equal(source.stack.data[2], original[2])
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "median")
        self.assertEqual(operation["array_size"], 3)
        self.assertEqual(operation["passes"], 2)
        self.assertEqual(operation["apply_to"], "current_layer")
        self.assertEqual(operation["current_layer"], 1)

    def test_drawn_background_runs_when_line_is_finished(self) -> None:
        x_profile = np.linspace(1.0, 4.0, 13) ** 2
        original = np.broadcast_to(x_profile, (2, 8, 13)).copy()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="drawn-background")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        with (
            patch("pyathina.app.BackgroundRemovalDialog") as dialog_type,
            patch("pyathina.app.QMessageBox.information"),
        ):
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "drawn_profile"
            dialog.polynomial_order.return_value = 2
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = False
            self.window.processing.btn_remove_background.click()

        self.assertIsNotNone(self.window._pending_background_removal)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        display.viewer._set_line_roi_points(
            QPointF(0.0, 3.0),
            QPointF(12.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window._on_display_line_finished(item_id)

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNone(self.window._pending_background_removal)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        self.assertLess(float(np.max(np.abs(source.stack.data))), 1e-9)
        self.assertFalse(np.array_equal(source.stack.data, original))
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "drawn_profile")
        self.assertEqual(operation["line_roi"]["type"], "line_roi")
        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_is_defined())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_fft_filter_removes_selected_frequency_and_saves_provenance(
        self,
    ) -> None:
        data = np.full((1, 16, 16), 7.0, dtype=np.float64)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="fft-source").with_linear_axis_ranges(
                x_range=(0.0, 15.0),
                y_range=(0.0, 15.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.processing.btn_fft_filter.click()
        self.app.processEvents()

        editor = self.window.fft_filter_windows[-1]
        self.assertIsInstance(editor, FFTFilterWindow)
        self.assertEqual(editor.current_layer, 0)
        self.assertIn("1/um", editor.fft_plot.getAxis("top").labelText)
        frequency_step = abs(editor._frequency_x[1] - editor._frequency_x[0])
        editor._shapes.append(
            {
                "type": "circle",
                "center": [0.0, 0.0],
                "radius": 0.25 * frequency_step,
            }
        )
        filtered = editor.apply_filtering()
        self.assertLess(float(np.max(np.abs(filtered))), 1e-10)

        editor.save_image()
        self.app.processEvents()
        editor.close()
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "FFT filtered image"
        ]
        self.assertEqual(len(saved), 1)
        np.testing.assert_allclose(saved[0].stack.data[0], filtered)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "fft_filtering")
        self.assertEqual(operation["source_layer"], 0)
        self.assertEqual(operation["mask_effect"], "remove")
        self.assertTrue(operation["conjugate_symmetric"])
        self.assertEqual(operation["shapes"][0]["type"], "circle")
        for _item_id, display in list(
            self.window._all_stack_display_entries()
        ):
            display.close()
        self.app.processEvents()

    def test_robust_pca_decomposes_low_rank_and_sparse_matrix(
        self,
    ) -> None:
        row = np.linspace(-1.0, 1.0, 12)[:, None]
        column = np.linspace(0.5, 2.0, 20)[None, :]
        low_rank_expected = row @ column
        sparse_expected = np.zeros_like(low_rank_expected)
        sparse_expected[1, 3] = 8.0
        sparse_expected[8, 15] = -7.0

        low_rank, sparse, diagnostics = robust_pca_decompose(
            low_rank_expected + sparse_expected,
            tolerance=1e-7,
            max_iterations=1000,
        )

        np.testing.assert_allclose(
            low_rank,
            low_rank_expected,
            atol=2e-4,
        )
        np.testing.assert_allclose(
            sparse,
            sparse_expected,
            atol=2e-4,
        )
        self.assertTrue(diagnostics["converged"])
        self.assertEqual(diagnostics["rank"], 1)

    def test_robust_pca_single_image_uses_patch_matrix(self) -> None:
        y, x = np.indices((24, 28), dtype=np.float64)
        background_expected = 2.0 + 0.05 * x + 0.03 * y
        image = background_expected.copy()
        image[8:11, 17:20] += 12.0
        model = PCABackgroundModel(
            ImageStack(image[np.newaxis], name="single-rpca")
        )

        background, foreground = model.reconstruct(
            patch_size=8,
            patch_stride=4,
            tolerance=1e-6,
            max_iterations=500,
        )

        self.assertEqual(
            model.last_diagnostics["matrix_mode"],
            "overlapping_image_patches",
        )
        self.assertEqual(background.shape, (1, 24, 28))
        self.assertEqual(foreground.shape, (1, 24, 28))
        self.assertGreater(float(np.max(foreground[0, 8:11, 17:20])), 5.0)
        self.assertLess(
            float(np.mean(np.abs(foreground[0, :5, :5]))),
            0.5,
        )

    def test_rpca_background_panel_saves_foreground_with_provenance(
        self,
    ) -> None:
        y, x = np.indices((12, 14), dtype=np.float64)
        base = 3.0 + 0.1 * x + 0.05 * y
        data = np.broadcast_to(base, (5, 12, 14)).copy()
        data[0, 3:5, 4:6] += 9.0
        data[3, 8:10, 9:11] -= 8.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="rpca-source")
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.analysis_tool_actions[1].trigger()
        self.app.processEvents()

        editor = self.window.pca_background_windows[-1]
        self.assertIsInstance(editor, PCABackgroundWindow)
        self.assertIsNone(editor._background)
        self.assertIsNone(editor._thread)
        editor.spin_tolerance.setValue(1e-7)
        editor.spin_iterations.setValue(1000)
        editor.update_preview_synchronously()
        self.assertEqual(
            editor.model.last_diagnostics["matrix_mode"],
            "stack_layers_by_pixels",
        )

        editor.save_result("corrected")
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "RPCA sparse foreground"
        ]
        self.assertEqual(len(saved), 1)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "robust_pca_background_extraction",
        )
        self.assertEqual(
            operation["method"],
            "robust_pca_principal_component_pursuit",
        )
        self.assertEqual(
            operation["algorithm"],
            "inexact_augmented_lagrange_multiplier",
        )
        self.assertEqual(operation["output"], "background_corrected")
        self.assertEqual(operation["source_layers"], [0, 1, 2, 3, 4])

    def test_rpca_panel_runs_decomposition_in_worker_thread(self) -> None:
        image = np.arange(20 * 24, dtype=np.float64).reshape(20, 24)
        editor = PCABackgroundWindow(
            "rpca-worker",
            ImageStack(image[np.newaxis], name="rpca-worker"),
        )
        self.addCleanup(editor.close)
        editor.spin_iterations.setValue(5)

        editor.update_preview()

        self.assertIsNotNone(editor._thread)
        self.assertFalse(editor.btn_preview.isEnabled())
        for _ in range(200):
            if editor._thread is None:
                break
            QTest.qWait(10)
        self.assertIsNone(editor._thread)
        self.assertIsNotNone(editor._background)
        self.assertTrue(editor.btn_preview.isEnabled())

    def test_particle_analysis_separates_touching_particles_and_calibrates(
        self,
    ) -> None:
        y, x = np.indices((80, 90))
        image = np.zeros((80, 90), dtype=np.float64)
        image[(x - 36) ** 2 + (y - 40) ** 2 <= 14**2] = 10.0
        image[(x - 54) ** 2 + (y - 40) ** 2 <= 14**2] = 10.0
        result = analyze_particles(
            image,
            x_coords=np.arange(90, dtype=float) * 2.0,
            y_coords=np.arange(80, dtype=float) * 3.0,
            threshold_method="manual",
            manual_threshold=5.0,
            gaussian_sigma=0.0,
            min_area=50,
            exclude_border=True,
            watershed_enabled=True,
            peak_distance=10,
        )

        self.assertEqual(len(result.measurements), 2)
        self.assertEqual(int(np.max(result.labels)), 2)
        for record in result.measurements:
            self.assertAlmostEqual(
                record["area"],
                record["area_px"] * 6.0,
            )
            self.assertGreater(record["equivalent_diameter"], 0.0)
            self.assertGreater(record["circularity"], 0.7)

    def test_particle_analysis_panel_saves_label_map_and_table(self) -> None:
        y, x = np.indices((50, 60))
        image = np.zeros((1, 50, 60), dtype=np.float64)
        image[0, (x - 20) ** 2 + (y - 20) ** 2 <= 7**2] = 8.0
        image[0, (x - 42) ** 2 + (y - 31) ** 2 <= 6**2] = 12.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image, name="particles").with_linear_axis_ranges(
                x_range=(0.0, 11.8),
                y_range=(0.0, 9.8),
                axis_units={"x": "um", "y": "um"},
            )
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.analysis_tool_actions[2].trigger()
        self.app.processEvents()

        editor = self.window.particle_analysis_windows[-1]
        self.assertIsInstance(editor, ParticleAnalysisWindow)
        editor.cmb_threshold.setCurrentText("Manual")
        editor.spin_manual.setValue(4.0)
        editor.spin_sigma.setValue(0.0)
        editor.chk_watershed.setChecked(False)
        editor.spin_min_area.setValue(20)
        editor.update_analysis()
        self.assertEqual(len(editor.result.measurements), 2)
        self.assertEqual(editor.table.rowCount(), 2)

        editor.save_particle_map()
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "particle label map"
        ]
        self.assertEqual(len(saved), 1)
        metadata = saved[0].stack.data_array.attrs[
            PARTICLE_ANALYSIS_METADATA_KEY
        ]
        self.assertEqual(len(metadata["measurements"]), 2)
        self.assertEqual(metadata["source_layer"], 0)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "particle_analysis")
        self.assertEqual(operation["particle_count"], 2)
        self.assertEqual(
            operation["source"]["item_id"],
            item_id,
        )

    def test_fft_allow_mask_is_conjugate_symmetric(self) -> None:
        y, x = np.indices((15, 17))
        image = np.cos(2.0 * np.pi * 3.0 * x / 17.0)[None, :, :]
        editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="frequency-pair"),
        )
        try:
            editor.cmb_effect.setCurrentIndex(1)
            target_x = float(editor._frequency_x[-4])
            target_y = 0.0
            radius = 0.4 * abs(
                editor._frequency_x[1] - editor._frequency_x[0]
            )
            editor._shapes.append(
                {
                    "type": "circle",
                    "center": [target_x, target_y],
                    "radius": radius,
                }
            )
            editor._rebuild_mask()
            shifted = np.fft.ifftshift(editor._allowed_mask)
            y_indices = (-np.arange(shifted.shape[0])) % shifted.shape[0]
            x_indices = (-np.arange(shifted.shape[1])) % shifted.shape[1]
            np.testing.assert_array_equal(
                shifted,
                shifted[np.ix_(y_indices, x_indices)],
            )
            reconstructed = editor.apply_filtering()
            self.assertLess(
                float(np.max(np.abs(np.imag(reconstructed)))),
                1e-12,
            )
        finally:
            editor.close()

    def test_fft_shape_items_move_and_update_mask_geometry(self) -> None:
        y, x = np.indices((15, 17))
        image = np.cos(2.0 * np.pi * 3.0 * x / 17.0)[None, :, :]
        editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="movable-frequency-mask"),
        )
        try:
            frequency_step = abs(
                editor._frequency_x[1] - editor._frequency_x[0]
            )
            editor._add_shape(
                {
                    "type": "circle",
                    "center": [float(editor._frequency_x[-5]), 0.0],
                    "radius": 0.45 * frequency_step,
                }
            )
            self.assertEqual(len(editor._shape_items), 1)
            editor._refresh_mask_after_shape_edit()
            original_mask = editor._allowed_mask.copy()

            item = editor._shape_items[0]
            item.setPos(item.pos().x() + 2.0 * frequency_step, item.pos().y())
            editor._shape_item_changed(item, immediate=True)

            self.assertAlmostEqual(
                editor._shapes[0]["center"][0],
                float(editor._frequency_x[-5]) + 2.0 * frequency_step,
            )
            self.assertFalse(np.array_equal(original_mask, editor._allowed_mask))
            self.assertFalse(editor.btn_save.isEnabled())
        finally:
            editor.close()

    def test_filter_and_edge_operations_create_and_reuse_backup(self) -> None:
        original = np.zeros((2, 9, 11), dtype=np.float64)
        original[:, 4, 5] = 100.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="filtered")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "gaussian"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_filter_image.click()

        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        filtered = self.window.experiment.get(item_id)
        self.assertLess(filtered.stack.data[0, 4, 5], 100.0)

        with patch("pyathina.app.ThresholdDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.threshold_method.return_value = "manual"
            dialog.threshold_value.return_value = 10.0
            dialog.polarity.return_value = "bright"
            dialog.output_mode.return_value = "binary"
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_threshold_image.click()

        self.assertIs(
            self.window.experiment.backup_for(item_id),
            backup,
        )
        thresholded = self.window.experiment.get(item_id)
        self.assertEqual(float(np.nanmax(thresholded.stack.data)), 1.0)

        with patch("pyathina.app.EdgeDetectionDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.edge_method.return_value = "sobel"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.thresholds.return_value = (50.0, 150.0)
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_detect_edges.click()

        self.assertIs(
            self.window.experiment.backup_for(item_id),
            backup,
        )
        operation_names = filtered.stack.data_array.attrs[
            LIST_OF_OPERATIONS_METADATA_KEY
        ]
        self.assertEqual(
            operation_names,
            [
                "apply_image_filter",
                "threshold_image_stack",
                "detect_image_edges",
            ],
        )

    def test_insert_and_append_selected_images_update_provenance(self) -> None:
        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.stack(
                    [
                        np.full((3, 4), 1.0),
                        np.full((3, 4), 2.0),
                    ]
                ),
                name="target",
            )
        )
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 3.0), name="first")
        )
        second_stack = ImageStack(
            np.stack(
                [
                    np.full((3, 4), 4.0),
                    np.full((3, 4), 5.0),
                ]
            ),
            name="second",
        )
        second_stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "second 0",
            "second 1",
        ]
        second_id = self.window.add_stack_to_experiment(second_stack)
        self.window.display_experiment_item(target_id)
        display = self.window.stack_display_windows[target_id]
        display.set_frame(1)
        self.window._set_active_window(target_id)

        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        self.window.processing.btn_insert_images.click()

        target = self.window.experiment.get(target_id)
        np.testing.assert_allclose(
            target.stack.data[:, 0, 0],
            [1.0, 3.0, 4.0, 5.0, 2.0],
        )
        self.assertEqual(
            target.stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY],
            ["target[0]", "first", "second 0", "second 1", "target[1]"],
        )
        self.assertEqual(
            len(
                target.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            5,
        )
        self.assertIsNone(self.window.experiment.backup_for(target_id))

        tree.clearSelection()
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        self.window.processing.btn_append_images.click()
        np.testing.assert_allclose(
            target.stack.data[:, 0, 0],
            [1.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0],
        )
        self.assertEqual(
            len(
                target.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            target.stack.n_images,
        )

    def test_unpack_to_source_overwrites_referenced_layers(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 1.0), name="source one")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="source two")
        )
        stacked = self.window.experiment.stack_items(
            [first_id, second_id],
            name="for unpack",
        )
        stacked.stack.data[:] = np.stack(
            [
                np.full((3, 4), 10.0),
                np.full((3, 4), 20.0),
            ]
        )
        self.window._refresh_browser(select_id=stacked.item_id)
        self.window.display_experiment_item(stacked.item_id)
        self.window._set_active_window(stacked.item_id)

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            self.window.processing.btn_unpack_to_source.click()

        np.testing.assert_allclose(
            self.window.experiment.get(first_id).stack.data,
            10.0,
        )
        np.testing.assert_allclose(
            self.window.experiment.get(second_id).stack.data,
            20.0,
        )
        self.assertIsNone(self.window.experiment.backup_for(first_id))
        self.assertEqual(
            self.window.experiment.get(first_id).stack.data_array.attrs[
                LIST_OF_OPERATIONS_METADATA_KEY
            ][-1],
            "unpack_to_source",
        )

    def test_remove_and_extract_images_update_provenance(self) -> None:
        data = np.stack(
            [
                np.full((2, 3), value, dtype=np.float64)
                for value in range(6)
            ]
        )
        stack = ImageStack(data, name="layers")
        stack.data_array.attrs["LoadedData"] = [
            (index, f"/source/layer_{index + 1}.dat")
            for index in range(6)
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.slider.setValue(2)

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("2", True),
        ):
            self.window.processing.btn_remove_images.click()

        source = self.window.experiment.get(source_id)
        backup = self.window.experiment.backup_for(source_id)
        self.assertIsNone(backup)
        np.testing.assert_allclose(
            source.stack.data[:, 0, 0],
            [0.0, 1.0, 4.0, 5.0],
        )
        self.assertEqual(
            source.stack.data_array.attrs["LoadedData"],
            [
                (0, "/source/layer_1.dat"),
                (1, "/source/layer_2.dat"),
                (2, "/source/layer_5.dat"),
                (3, "/source/layer_6.dat"),
            ],
        )
        self.assertEqual(
            source.stack.data_array.attrs[
                IMAGE_OPERATIONS_METADATA_KEY
            ][-1]["removed_layers"],
            [2, 3],
        )

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("1,3", True),
        ):
            self.window.processing.btn_extract_images.click()

        extracted = next(
            item
            for item in self.window.experiment.items(
                self.window.experiment.current_folder_id
            )
            if item.name == "layers_stck"
        )
        np.testing.assert_allclose(
            extracted.stack.data[:, 0, 0],
            [1.0, 5.0],
        )
        self.assertEqual(
            extracted.stack.data_array.attrs["LoadedData"],
            [
                (0, "/source/layer_2.dat"),
                (1, "/source/layer_6.dat"),
            ],
        )

    def test_save_layer_saves_current_layer_in_source_folder(self) -> None:
        folder = self.window.experiment.create_folder("Layer saves")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3),
            name="sample",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.slider.setValue(2)

        self.window.processing.btn_save_layer.click()

        saved = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "sample_layer_2"
        )
        self.assertEqual(saved.kind, "saved layer")
        np.testing.assert_allclose(saved.stack.data, stack.data[[2]])
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "save_layer")
        self.assertEqual(operation["source_layers"], [2])

    def test_extract_images_to_folder_saves_layers_individually(self) -> None:
        folder = self.window.experiment.create_folder("Extract parent")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(5 * 2 * 3, dtype=np.float64).reshape(5, 2, 3),
            name="scan",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("1,3", True),
        ):
            self.window.processing.btn_extract_images_to_folder.click()

        extract_folder = next(
            child
            for child in self.window.experiment.folders(folder.folder_id)
            if child.name == "scan_extract"
        )
        extracted = self.window.experiment.items(extract_folder.folder_id)
        self.assertEqual(
            [item.name for item in extracted],
            ["scan_extract_1", "scan_extract_3"],
        )
        np.testing.assert_allclose(extracted[0].stack.data, stack.data[[1]])
        np.testing.assert_allclose(extracted[1].stack.data, stack.data[[3]])
        operation = extracted[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "extract_image_to_folder")
        self.assertEqual(operation["source_layers"], [1])

    def test_average_delete_stack_saves_average_and_removes_source_backup(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Avg delete")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 2 * 4, dtype=np.float64).reshape(3, 2, 4),
            name="stacky",
        )
        # A mark and a text on layer 2; a mark, a text and a scale bar on
        # every layer.
        stack.data_array.attrs[MEASUREMENT_METADATA_KEY] = [
            {"type": "distance", "points": [[0.5, 0.5], [1.5, 0.5]], "layer": 2},
            {"type": "distance", "points": [[0.5, 1.0], [2.5, 1.0]]},
        ]
        stack.data_array.attrs[DRAWING_METADATA_KEY] = [
            {"id": "t1", "kind": "text", "text": "here", "layer": 2},
            {"id": "t2", "kind": "text", "text": "everywhere"},
            {"id": "s1", "kind": "scalebar"},
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        backup = self.window.experiment.create_backup(source_id)
        self.window._refresh_browser(select_id=source_id)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            self.window.processing.btn_average_delete_stack.click()
        self.app.processEvents()

        self.assertIsNone(self.window.experiment.get(source_id))
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertNotIn(source_id, self.window.stack_display_windows)
        saved = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "stacky_avg"
        )
        self.assertEqual(saved.kind, "average")
        np.testing.assert_allclose(saved.stack.data[0], np.mean(stack.data, axis=0))
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "average_delete_stack")
        self.assertTrue(operation["deleted_backup"])
        # The stack is gone: what was drawn on every layer stays with the
        # average, what was on one layer has no place on it.
        attrs = saved.stack.data_array.attrs
        self.assertEqual(
            [mark["points"] for mark in attrs[MEASUREMENT_METADATA_KEY]],
            [[[0.5, 1.0], [2.5, 1.0]]],
        )
        self.assertEqual(
            [record["id"] for record in attrs[DRAWING_METADATA_KEY]], ["t2", "s1"]
        )

    def test_partition_roi_preserves_coordinates_and_trace_metadata(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Partitions")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 6 * 8, dtype=np.float64).reshape(3, 6, 8),
            name="mapped",
        ).with_linear_axis_ranges(
            x_range=(10.0, 24.0),
            y_range=(20.0, 35.0),
            z_range=(100.0, 120.0),
            axis_units={"x": "um", "y": "um", "z": "eV"},
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "layer one",
            "layer two",
            "layer three",
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(13.0, 23.0, 7.0, 8.0)
        display.slider.setValue(1)
        roi_physical = display.viewer.get_roi_bounds()
        roi_pixel = stack.physical_roi_to_pixel(roi_physical)
        x0, y0, width, height = roi_pixel
        # Igor partition trims to an even number of columns and rows.
        width -= width % 2
        height -= height % 2
        roi_pixel = (x0, y0, width, height)

        self.assertIsNone(display.viewer.marquee.marquee())  # uses the ROI
        self.window.processing.btn_partition_stack.click()
        self.window.processing.btn_partition_image.click()

        partition = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "mapped_PART"
        )
        current = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "mapped_PART_L1"
        )
        np.testing.assert_allclose(
            partition.stack.x_coords,
            stack.x_coords[x0 : x0 + width],
        )
        np.testing.assert_allclose(
            partition.stack.y_coords,
            stack.y_coords[y0 : y0 + height],
        )
        self.assertEqual(partition.stack.n_images, 3)
        self.assertEqual(current.stack.n_images, 1)
        np.testing.assert_allclose(current.stack.z_coords, [stack.z_coords[1]])
        self.assertEqual(
            current.stack.data_array.attrs[STACKED_DATA_METADATA_KEY],
            ["layer two"],
        )
        operation = current.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "partition_layer")
        self.assertEqual(operation["source_layer"], 1)
        self.assertEqual(operation["roi"]["pixel"], roi_pixel)

    def test_data_browser_lists_dataset_sizes_and_sorts_by_size(self) -> None:
        tree = self.window.workspace.data_tree
        self.assertEqual(
            [tree.headerItem().text(i) for i in range(tree.columnCount())][:4],
            ["Name", "Shape", "Size", "Type"],
        )
        big = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((25, 250, 260), dtype=np.float64), name="big")
        )
        small = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 10, 10), dtype=np.float32), name="small")
        )
        items = self.window.workspace._browser_items
        # 25*250*260*8 B = 13 MB; the separate original copy is in the tooltip.
        self.assertEqual(items[big].text(2), "13 MB")
        self.assertIn("26 MB", items[big].toolTip(2))
        self.assertEqual(items[small].text(2), "400 B")
        self.assertEqual(items[big].text(3), "stack")
        workspace = self.window.workspace
        header = workspace.data_tree.header()
        workspace._header_clicked(2)  # Size, ascending
        workspace._header_clicked(2)  # again: descending, largest first
        self.assertTrue(workspace._sort_descending)
        self.assertEqual(header.sortIndicatorSection(), 2)
        self.assertEqual(header.sortIndicatorOrder(), Qt.SortOrder.DescendingOrder)
        self.assertEqual(workspace._sort_mode, "size")
        parent = workspace._browser_items[big].parent()
        order = [parent.child(i).text(0) for i in range(parent.childCount())]
        self.assertLess(order.index("big"), order.index("small"))
        workspace._header_clicked(0)  # back to Name, ascending
        self.assertFalse(workspace._sort_descending)
        self.assertEqual(header.sortIndicatorSection(), 0)

    def test_folder_rows_add_up_what_they_hold(self) -> None:
        workspace = self.window.workspace
        root = workspace._browser_nodes[("folder", "root")]
        self.assertEqual(root.text(2), "")  # nothing in it yet
        folder = self.window.experiment.create_folder("scans")
        big = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((25, 250, 260), dtype=np.float64), name="big")
        )
        small = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 10, 10), dtype=np.float32), name="small")
        )
        self.window.experiment.move_item(big, folder.folder_id)
        self.window._refresh_browser()
        root = workspace._browser_nodes[("folder", "root")]
        scans = workspace._browser_nodes[("folder", folder.folder_id)]
        # 13 MB of data and its original copy kept for Restore: 26 MB in memory.
        self.assertEqual(scans.text(2), "26 MB")
        self.assertEqual(scans.toolTip(2).splitlines()[0], "1 dataset, 26 MB in memory")
        self.assertIn("original copies kept for Restore 13 MB", scans.toolTip(2))
        self.assertEqual(root.text(2), "26 MB")  # the whole experiment
        self.assertTrue(root.toolTip(2).startswith("2 datasets"))
        # A move changes both folders at once.
        self.window.move_experiment_item(big, "root")
        self.assertEqual(scans.text(2), "")
        self.assertEqual(root.text(2), "26 MB")
        backup = self.window.experiment.create_backup(small)
        self.window._refresh_browser()
        root = workspace._browser_nodes[("folder", "root")]
        self.assertIn(f"{format_size(dataset_nbytes(backup))} of it backups", root.toolTip(2))

    def test_data_browser_columns_can_be_chosen_from_the_header(self) -> None:
        from pyathina.workspace import DATA_BROWSER_COLUMNS

        workspace = self.window.workspace
        tree = workspace.data_tree
        self.assertEqual(
            [tree.headerItem().text(i) for i in range(tree.columnCount())],
            list(DATA_BROWSER_COLUMNS),
        )
        self.assertEqual(
            list(DATA_BROWSER_COLUMNS),
            ["Name", "Shape", "Size", "Type", "Created", "Modified"],
        )
        menu = workspace.build_column_menu()
        actions = {
            action.text(): action for action in menu.actions()
            if action.text() in DATA_BROWSER_COLUMNS and action.data() is None
        }
        self.assertEqual(list(actions), list(DATA_BROWSER_COLUMNS))
        self.assertFalse(actions["Name"].isEnabled())
        self.assertTrue(actions["Name"].isChecked())

        from pyathina.workspace import DATA_BROWSER_HIDDEN_COLUMNS_KEY

        settings = app_settings()
        saved = settings.value(DATA_BROWSER_HIDDEN_COLUMNS_KEY, None)
        self.addCleanup(
            lambda: settings.remove(DATA_BROWSER_HIDDEN_COLUMNS_KEY)
            if saved is None
            else settings.setValue(DATA_BROWSER_HIDDEN_COLUMNS_KEY, saved)
        )
        actions["Modified"].setChecked(True)
        actions["Shape"].setChecked(False)
        self.assertFalse(tree.isColumnHidden(5))
        self.assertTrue(tree.isColumnHidden(1))
        # Remembered: a new menu (and a new session) shows the same choice.
        self.assertEqual(workspace._load_hidden_columns(), workspace.hidden_columns())
        again = {
            a.text(): a.isChecked() for a in workspace.build_column_menu().actions()
            if a.data() is None
        }
        self.assertTrue(again["Modified"])
        self.assertFalse(again["Shape"])
        workspace.set_column_visible("Name", False)  # ignored
        self.assertFalse(tree.isColumnHidden(0))

    def test_created_and_modified_columns(self) -> None:
        from pyathina.image_operations import bin_stack

        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 8)), name="timed")
        )
        item = self.window.experiment.get(item_id)
        row = self.window.workspace._browser_items[item_id]
        self.assertTrue(row.text(4))
        self.assertEqual(row.text(5), row.text(4))  # never changed yet
        self.assertEqual(item.modified_utc, "")

        self.window.display_experiment_item(item_id)
        self.window._refresh_browser()
        self.assertEqual(item.modified_utc, "")  # displaying is not a change

        item.added_utc = "2020-01-01T00:00:00+00:00"
        self.window.experiment.update_stack(
            item_id, bin_stack(item.stack, (1, 2, 2), source_name="timed"),
            update_name=False,
        )
        self.window._refresh_browser()
        row = self.window.workspace._browser_items[item_id]
        self.assertTrue(row.text(4).startswith("20"))
        self.assertNotEqual(row.text(5), row.text(4))

        # A metadata change made by replacing attrs is detected too.
        stamp = item.modified_utc
        item.modified_utc = "2021-01-01T00:00:00+00:00"
        item.stack.data_array.attrs = dict(item.stack.data_array.attrs, note="x")
        self.window._refresh_browser()
        self.assertGreater(item.modified_utc, "2021-01-01T00:00:01")
        self.assertGreaterEqual(item.modified_utc, stamp[:10])

    def test_header_menu_is_deleted_after_use(self) -> None:
        workspace = self.window.workspace
        before = len(workspace.findChildren(QMenu))
        with patch.object(QMenu, "exec", lambda menu, *args: None):
            for _ in range(3):
                workspace._show_column_menu(QPoint(5, 5))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertEqual(len(workspace.findChildren(QMenu)), before)

    def test_analysis_tools_use_the_front_window_or_the_selection(self) -> None:
        first = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 4)), name="first")
        )
        second = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 4)), name="second")
        )
        self.window.display_experiment_item(second)
        display = self.window.stack_display_windows[second]
        self.window._set_active_window(second, display)
        self.window._refresh_browser(select_id=first)
        self.assertEqual(self.window.workspace.selected_item_id(), first)
        with patch("pyathina.app.QApplication.activeWindow", return_value=display):
            self.assertEqual(self.window._analysis_tool_item().item_id, second)
        with patch("pyathina.app.QApplication.activeWindow", return_value=self.window):
            self.assertEqual(self.window._analysis_tool_item().item_id, first)

    def test_header_menu_lists_every_sort_order(self) -> None:
        from pyathina.workspace import DATA_BROWSER_SORT_ORDERS

        workspace = self.window.workspace

        def sort_actions():
            return {
                action.data(): action
                for action in workspace.build_column_menu().actions()
                if action.data() in dict(DATA_BROWSER_SORT_ORDERS)
            }

        actions = sort_actions()
        self.assertEqual(list(actions), [mode for mode, _ in DATA_BROWSER_SORT_ORDERS])
        self.assertTrue(actions["name"].isChecked())
        self.assertIn("▲", actions["name"].text())
        actions["acquisition"].trigger()
        self.assertEqual(workspace._sort_mode, "acquisition")
        self.assertFalse(workspace._sort_descending)
        self.assertFalse(workspace.data_tree.header().isSortIndicatorShown())
        sort_actions()["acquisition"].trigger()  # same order again: flip
        self.assertTrue(workspace._sort_descending)
        self.assertIn("▼", sort_actions()["acquisition"].text())
        sort_actions()["size"].trigger()  # another order: ascending, header follows
        self.assertFalse(workspace._sort_descending)
        self.assertEqual(workspace.data_tree.header().sortIndicatorSection(), 2)
        descending = next(a for a in workspace.build_column_menu().actions()
                          if a.text() == "Descending")
        self.assertFalse(descending.isChecked())
        descending.trigger()
        self.assertEqual((workspace._sort_mode, workspace._sort_descending), ("size", True))
        workspace.set_sort("name")

    def test_data_browser_sort_controls_sort_each_folder(self) -> None:
        folder = self.window.experiment.create_folder("Sorted")
        self.window.set_current_data_folder(folder.folder_id)
        scan_10_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 5, 4)), name="scan_10")
        )
        scan_2_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="scan_2")
        )
        alpha_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 4)), name="alpha")
        )
        items = {
            item_id: self.window.experiment.get(item_id)
            for item_id in (scan_10_id, scan_2_id, alpha_id)
        }
        items[scan_10_id].added_utc = "2026-01-03T00:00:00+00:00"
        items[scan_2_id].added_utc = "2026-01-01T00:00:00+00:00"
        items[alpha_id].added_utc = "2026-01-02T00:00:00+00:00"
        items[scan_10_id].kind = "zeta"
        items[scan_2_id].kind = "alpha"
        items[alpha_id].kind = "middle"
        items[scan_10_id].stack.data_array.attrs["timestamp"] = {
            "value": "2025-01-02T00:00:00+00:00",
            "units": "",
        }
        items[alpha_id].stack.data_array.attrs["timestamp"] = {
            "value": "2025-01-01T00:00:00+00:00",
            "units": "",
        }
        self.window._refresh_browser(select_id=folder.folder_id)

        def names() -> list[str]:
            node = self.window.workspace._browser_nodes[
                ("folder", folder.folder_id)
            ]
            return [node.child(index).text(0) for index in range(node.childCount())]

        self.assertEqual(names(), ["alpha", "scan_2", "scan_10"])
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[scan_10_id])
        self.window.workspace._browser_items[alpha_id].setSelected(True)
        self.assertEqual(
            self.window.workspace.selected_item_ids(),
            [scan_10_id, alpha_id],
        )

        self.window.workspace.set_sort("acquisition")
        self.assertEqual(names(), ["alpha", "scan_10", "scan_2"])
        self.assertEqual(
            self.window.workspace.selected_item_ids(),
            [scan_10_id, alpha_id],
        )

        self.window.workspace.set_sort("added")
        self.assertEqual(names(), ["scan_2", "alpha", "scan_10"])

        self.window.workspace.set_sort("type")
        self.assertEqual(names(), ["scan_2", "alpha", "scan_10"])

        self.window.workspace.set_sort("frames")
        self.assertEqual(names(), ["scan_2", "alpha", "scan_10"])

        self.window.workspace.set_sort("shape")
        self.assertEqual(names(), ["scan_2", "alpha", "scan_10"])

        self.window.workspace.set_sort("insertion")
        self.assertEqual(names(), ["scan_10", "scan_2", "alpha"])
        self.window.workspace.set_sort("insertion", descending=True)
        self.assertEqual(names(), ["alpha", "scan_2", "scan_10"])
        self.assertTrue(self.window.workspace._sort_descending)
        # No column for insertion order: no header arrow.
        self.assertFalse(
            self.window.workspace.data_tree.header().isSortIndicatorShown()
        )

    def test_deferred_drop_refreshes_destination_after_drop_event(self) -> None:
        folder = self.window.experiment.create_folder("Drop target")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="dropped")
        )

        self.window.workspace.data_tree._schedule_dataset_drop(
            item_id,
            folder.folder_id,
        )
        self.assertEqual(
            self.window.experiment.get(item_id).parent_id,
            self.window.experiment.root_folder_id,
        )
        self.app.processEvents()

        item = self.window.experiment.get(item_id)
        tree_item = self.window.workspace._browser_items[item_id]
        self.assertEqual(item.parent_id, folder.folder_id)
        self.assertEqual(
            tree_item.parent().data(0, Qt.ItemDataRole.UserRole),
            folder.folder_id,
        )
        self.assertTrue(tree_item.parent().isExpanded())
        self.assertIs(self.window.workspace.data_tree.currentItem(), tree_item)

    def test_repeated_moves_update_non_current_folder_lists(self) -> None:
        first = self.window.experiment.create_folder("First")
        second = self.window.experiment.create_folder("Second")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="traveller")
        )

        self.window.move_experiment_item(item_id, first.folder_id)
        first_tree = self.window.workspace._browser_nodes[
            ("folder", first.folder_id)
        ]
        second_tree = self.window.workspace._browser_nodes[
            ("folder", second.folder_id)
        ]
        self.assertEqual(first_tree.childCount(), 1)
        self.assertEqual(second_tree.childCount(), 0)

        self.window.move_experiment_item(item_id, second.folder_id)

        self.assertEqual(first_tree.childCount(), 0)
        self.assertEqual(second_tree.childCount(), 1)
        self.assertEqual(
            second_tree.child(0).data(0, Qt.ItemDataRole.UserRole),
            item_id,
        )
        self.assertTrue(second_tree.isExpanded())
        self.assertEqual(
            self.window.experiment.current_folder_id,
            self.window.experiment.root_folder_id,
        )

    def test_folder_drop_moves_whole_subtree(self) -> None:
        source = self.window.experiment.create_folder("Source")
        child = self.window.experiment.create_folder(
            "Child",
            parent_id=source.folder_id,
        )
        target = self.window.experiment.create_folder("Target")
        self.window.experiment.set_current_folder(child.folder_id)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="nested")
        )
        self.window._refresh_browser(select_id=source.folder_id)
        tree = self.window.workspace.data_tree
        source_node = self.window.workspace._browser_nodes[
            ("folder", source.folder_id)
        ]
        target_node = self.window.workspace._browser_nodes[
            ("folder", target.folder_id)
        ]
        self.window.show()
        self.app.processEvents()
        target_rect = tree.visualItemRect(target_node)
        mime_data = QMimeData()
        mime_data.setData(
            tree.FOLDER_MIME_TYPE,
            source.folder_id.encode("utf-8"),
        )
        event = QDropEvent(
            QPointF(target_rect.center()),
            Qt.DropAction.MoveAction,
            mime_data,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

        tree.dropEvent(event)
        self.app.processEvents()

        self.assertEqual(source.parent_id, target.folder_id)
        self.assertEqual(child.parent_id, source.folder_id)
        self.assertEqual(
            self.window.experiment.get(item_id).parent_id,
            child.folder_id,
        )
        moved_source = self.window.workspace._browser_nodes[
            ("folder", source.folder_id)
        ]
        self.assertEqual(
            moved_source.parent().data(0, Qt.ItemDataRole.UserRole),
            target.folder_id,
        )
        self.assertEqual(
            moved_source.child(0).data(0, Qt.ItemDataRole.UserRole),
            child.folder_id,
        )
        self.assertEqual(
            self.window.experiment.current_folder_id,
            child.folder_id,
        )

    def test_physical_drop_event_updates_destination_list(self) -> None:
        folder = self.window.experiment.create_folder("Physical drop")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="mouse moved")
        )
        tree = self.window.workspace.data_tree
        source_item = self.window.workspace._browser_items[item_id]
        target_item = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        self.window.show()
        self.app.processEvents()
        tree.setCurrentItem(source_item)
        target_rect = tree.visualItemRect(target_item)
        self.assertFalse(target_rect.isEmpty())
        mime_data = QMimeData()
        mime_data.setData(
            tree.DATASET_MIME_TYPE,
            item_id.encode("utf-8"),
        )
        event = QDropEvent(
            QPointF(target_rect.center()),
            Qt.DropAction.MoveAction,
            mime_data,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

        tree.dropEvent(event)
        self.app.processEvents()

        self.assertEqual(
            self.window.experiment.get(item_id).parent_id,
            folder.folder_id,
        )
        target_item = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        self.assertEqual(target_item.childCount(), 1)
        self.assertEqual(
            target_item.child(0).data(0, Qt.ItemDataRole.UserRole),
            item_id,
        )
        self.assertTrue(target_item.isExpanded())

    def test_start_drag_uses_dataset_id_payload(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="dragged by mouse")
        )
        tree = self.window.workspace.data_tree
        source_item = self.window.workspace._browser_items[item_id]
        tree.setCurrentItem(source_item)
        captured = {}

        class FakeDrag:
            def __init__(self, source) -> None:
                captured["source"] = source

            def setMimeData(self, mime_data) -> None:
                captured["mime_data"] = mime_data

            def setPixmap(self, pixmap) -> None:
                captured["pixmap"] = pixmap

            def exec(self, action) -> None:
                captured["action"] = action

        with patch("pyathina.workspace.QDrag", FakeDrag):
            tree.startDrag(Qt.DropAction.MoveAction)

        mime_data = captured["mime_data"]
        self.assertTrue(mime_data.hasFormat(tree.DATASET_MIME_TYPE))
        self.assertEqual(
            json.loads(
                bytes(
                    mime_data.data(tree.DATASET_MIME_TYPE)
                ).decode("utf-8")
            ),
            [item_id],
        )
        self.assertEqual(
            captured["action"],
            Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
        )

    def test_dragging_multiple_selected_datasets_moves_them_together(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Batch drop")
        item_ids = [
            self.window.add_stack_to_experiment(
                ImageStack(
                    np.full((1, 3, 4), value, dtype=np.float64),
                    name=f"item_{value}",
                )
            )
            for value in range(3)
        ]
        tree = self.window.workspace.data_tree
        source = self.window.workspace._browser_items[item_ids[0]]
        target = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        tree.setCurrentItem(source)
        for item_id in item_ids[1:]:
            self.window.workspace._browser_items[item_id].setSelected(True)
        self.window.show()
        self.app.processEvents()
        captured = {}

        class FakeDrag:
            def __init__(self, _source) -> None:
                pass

            def setMimeData(self, mime_data) -> None:
                captured["mime_data"] = mime_data

            def setPixmap(self, _pixmap) -> None:
                pass

            def exec(self, _action) -> None:
                pass

        with patch("pyathina.workspace.QDrag", FakeDrag):
            tree.startDrag(Qt.DropAction.MoveAction)

        payload = json.loads(
            bytes(
                captured["mime_data"].data(tree.DATASET_MIME_TYPE)
            ).decode("utf-8")
        )
        self.assertEqual(payload, item_ids)
        event = QDropEvent(
            QPointF(tree.visualItemRect(target).center()),
            Qt.DropAction.MoveAction,
            captured["mime_data"],
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

        tree.dropEvent(event)
        self.app.processEvents()

        self.assertEqual(
            [
                self.window.experiment.get(item_id).parent_id
                for item_id in item_ids
            ],
            [folder.folder_id] * 3,
        )
        moved_folder = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        self.assertEqual(moved_folder.childCount(), 3)

    def test_start_drag_uses_folder_id_payload_except_for_root(self) -> None:
        folder = self.window.experiment.create_folder("Dragged folder")
        self.window._refresh_browser(select_id=folder.folder_id)
        tree = self.window.workspace.data_tree
        folder_item = self.window.workspace._browser_nodes[
            ("folder", folder.folder_id)
        ]
        tree.setCurrentItem(folder_item)
        captured = {}

        class FakeDrag:
            def __init__(self, source) -> None:
                captured["source"] = source

            def setMimeData(self, mime_data) -> None:
                captured["mime_data"] = mime_data

            def setPixmap(self, pixmap) -> None:
                captured["pixmap"] = pixmap

            def exec(self, action) -> None:
                captured["action"] = action

        with patch("pyathina.workspace.QDrag", FakeDrag):
            tree.startDrag(Qt.DropAction.MoveAction)

        mime_data = captured["mime_data"]
        self.assertTrue(mime_data.hasFormat(tree.FOLDER_MIME_TYPE))
        self.assertEqual(
            bytes(mime_data.data(tree.FOLDER_MIME_TYPE)).decode("utf-8"),
            folder.folder_id,
        )
        root_item = self.window.workspace._browser_nodes[
            ("folder", self.window.experiment.root_folder_id)
        ]
        self.assertFalse(
            bool(root_item.flags() & Qt.ItemFlag.ItemIsDragEnabled)
        )

    def test_sort_keeps_folders_before_datasets_in_both_directions(
        self,
    ) -> None:
        parent = self.window.experiment.create_folder("Mixed")
        self.window.experiment.create_folder(
            "folder_2",
            parent_id=parent.folder_id,
        )
        self.window.experiment.create_folder(
            "folder_10",
            parent_id=parent.folder_id,
        )
        self.window.experiment.set_current_folder(parent.folder_id)
        self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="data_2")
        )
        self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="data_10")
        )

        def child_types() -> list[str]:
            node = self.window.workspace._browser_nodes[
                ("folder", parent.folder_id)
            ]
            return [
                node.child(index).data(
                    0,
                    Qt.ItemDataRole.UserRole + 1,
                )
                for index in range(node.childCount())
            ]

        self.window._refresh_browser(select_id=parent.folder_id)
        self.assertEqual(
            child_types(),
            ["folder", "folder", "dataset", "dataset"],
        )
        self.window.workspace._header_clicked(0)  # Name again: descending
        self.assertTrue(self.window.workspace._sort_descending)
        self.assertEqual(
            child_types(),
            ["folder", "folder", "dataset", "dataset"],
        )
        self.window.workspace._header_clicked(0)  # back to ascending

    def test_main_window_saves_and_reopens_experiment(self) -> None:
        folder = self.window.experiment.create_folder("Saved")
        self.window.set_current_data_folder(folder.folder_id)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 8, 9)), name="stored")
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "project.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.experiment.remove(item_id)
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ) as confirm:
                self.assertTrue(self.window.open_experiment_file(path))
            confirm.assert_called_once_with("reloading this experiment")

        restored = self.window.experiment.get(item_id)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.parent_id, folder.folder_id)
        np.testing.assert_array_equal(restored.stack.data, 1.0)
        self.assertEqual(self.window.project_path.name, "project.h5")

    def test_open_experiment_cancel_keeps_unsaved_work(self) -> None:
        current_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="keep-me")
        )
        target = Experiment()
        target_item = target.add_stack(
            ImageStack(np.zeros((1, 3, 4)), name="target")
        )
        target_id = target_item.item_id

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.h5"
            save_experiment_hdf5(target, path)
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=False,
            ) as confirm:
                self.assertFalse(self.window.open_experiment_file(path))

        confirm.assert_called_once_with("opening another experiment")
        self.assertIsNotNone(self.window.experiment.get(current_id))
        self.assertIsNone(self.window.experiment.get(target_id))
        self.assertIsNone(self.window.project_path)

    def test_open_recent_cancel_keeps_recent_entry_and_unsaved_work(
        self,
    ) -> None:
        current_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="recent-keep")
        )
        target = Experiment()
        target.add_stack(ImageStack(np.zeros((1, 3, 4)), name="recent-target"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recent.h5"
            save_experiment_hdf5(target, path)
            self.window._remember_recent_experiment(path)
            recent_path = str(path.resolve())
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

            confirm.assert_called_once_with("opening another experiment")
            open_file.assert_not_called()
            self.assertIn(recent_path, self.window._recent_experiment_paths)

        self.assertIsNotNone(self.window.experiment.get(current_id))
        self.assertIsNone(self.window.project_path)

    def test_open_recent_same_experiment_cancel_keeps_unsaved_work(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="saved")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "same.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            unsaved_id = self.window.add_stack_to_experiment(
                ImageStack(2.0 * np.ones((1, 3, 4)), name="unsaved")
            )
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

        confirm.assert_called_once_with("reloading this experiment")
        open_file.assert_not_called()
        self.assertIsNotNone(self.window.experiment.get(item_id))
        self.assertIsNotNone(self.window.experiment.get(unsaved_id))
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_unsaved_experiment_changes_cancel_main_window_close(
        self,
    ) -> None:
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="unsaved")
        )
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        event = QCloseEvent()
        with (
            patch.object(
                self.window,
                "_confirm_close_with_unsaved_changes",
                return_value=False,
            ) as confirm,
            patch.object(self.window, "_close_data_windows") as close_data,
        ):
            self.window.closeEvent(event)

        confirm.assert_called_once()
        close_data.assert_not_called()
        self.assertFalse(event.isAccepted())

    def test_successful_save_resets_unsaved_experiment_state(self) -> None:
        self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="save-state")
        )
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved-state.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())
            self.window.experiment.create_folder("After save")
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_displaying_dataset_counts_as_unsaved_workspace_change(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 4, 5)), name="display-dirty")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "display-dirty.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window.display_experiment_item(item_id)
            self.app.processEvents()
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

        confirm.assert_called_once_with("reloading this experiment")
        open_file.assert_not_called()
        self.assertIn(item_id, self.window.stack_display_windows)

    def test_save_experiment_persists_current_display_workspace(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 4, 5)), name="display-save")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "display-save.h5"
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.set_frame(2)
            display.chk_lock_aspect.setChecked(True)
            display.btn_hist.setChecked(True)
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            display.close()
            self.app.processEvents()
            self.assertNotIn(item_id, self.window.stack_display_windows)
            self.assertTrue(
                self.window.open_experiment_file(
                    path,
                    confirm_unsaved=False,
                )
            )

        restored = self.window.stack_display_windows[item_id]
        self.assertEqual(restored.current_index, 2)
        self.assertTrue(restored.chk_lock_aspect.isChecked())
        self.assertTrue(restored.btn_hist.isChecked())
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_current_experiment_layout_does_not_auto_show_1d_operations_panel(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="ops-layout")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ops-layout.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window._show_1d_operations_window()
            self.app.processEvents()
            self.assertTrue(self.window.one_d_operations_window.isVisible())
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window.one_d_operations_window.hide()
            self.app.processEvents()
            self.assertTrue(
                self.window.open_experiment_file(
                    path,
                    confirm_unsaved=False,
                )
            )

        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window._show_1d_operations_window()
        self.app.processEvents()
        self.assertTrue(self.window.one_d_operations_window.isVisible())
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.window.one_d_operations_window.close()
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())

    def test_1d_operations_panel_has_inline_smoothing_controls(self) -> None:
        panel = self.window.one_d_operations
        self.assertTrue(panel.operations_bar.btn_smoothing.isHidden())
        self.assertFalse(panel.btn_apply_smoothing.isEnabled())
        self.assertFalse(panel.btn_background.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("loess")
        )
        self.assertTrue(panel.spin_smoothing_span.isEnabled())
        self.assertTrue(panel.spin_smoothing_robust.isEnabled())
        self.assertFalse(panel.spin_smoothing_window.isEnabled())
        self.assertFalse(panel.edit_smoothing_coefficients.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("savitzky_golay")
        )
        self.assertTrue(panel.spin_smoothing_window.isEnabled())
        self.assertTrue(panel.spin_smoothing_polynomial.isEnabled())
        self.assertFalse(panel.spin_smoothing_sigma.isEnabled())

        panel.cmb_smoothing_algorithm.setCurrentIndex(
            panel.cmb_smoothing_algorithm.findData("custom")
        )
        self.assertTrue(panel.edit_smoothing_coefficients.isEnabled())
        self.assertFalse(panel.spin_smoothing_window.isEnabled())

        class DummyProfile:
            def __init__(self) -> None:
                self.plot_widget = QGroupBox()

            def _operation_profile_data(self):
                return np.arange(5), np.arange(5), []

        dummy = DummyProfile()
        self.addCleanup(dummy.plot_widget.close)
        panel.set_profile_target(dummy, label="dummy")
        self.assertTrue(panel.btn_apply_smoothing.isEnabled())
        self.assertTrue(panel.btn_background.isEnabled())

    def test_revert_experiment_changes_reloads_saved_state(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="saved")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "revert.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(
                self.window.action_revert_experiment.isEnabled()
            )
            unsaved_id = self.window.add_stack_to_experiment(
                ImageStack(2.0 * np.ones((1, 3, 4)), name="unsaved")
            )
            with patch(
                "pyathina.app.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Cancel,
            ) as question:
                self.assertFalse(self.window.revert_experiment_changes())
            question.assert_called_once()
            self.assertIsNotNone(self.window.experiment.get(unsaved_id))

            with patch(
                "pyathina.app.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Ok,
            ) as question:
                self.assertTrue(self.window.revert_experiment_changes())

        question.assert_called_once()
        self.assertIsNotNone(self.window.experiment.get(item_id))
        self.assertIsNone(self.window.experiment.get(unsaved_id))
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_create_new_experiment_resets_project_and_display_state(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Old data")
        self.window.experiment.set_current_folder(folder.folder_id)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 8, 9)), name="old")
        )
        self.window.display_experiment_item(item_id)
        self.window.project_path = Path("/tmp/old-experiment.h5")
        self.window._saved_roi_view = {
            "x_range": (1.0, 2.0),
            "y_range": (3.0, 4.0),
            "axis_units": {"x": "px", "y": "px"},
        }
        self.window.processing.set_roi_view_saved(True)
        self.window._global_drift_reference = {
            "point_physical": (1.0, 2.0),
        }
        self.window._manual_drift_states[item_id] = {"anchor": (1.0, 2.0)}

        file_menu = self.window.menuBar().actions()[0].menu()
        with patch.object(
            self.window,
            "_confirm_replace_experiment_with_unsaved_changes",
            return_value=True,
        ) as confirm:
            file_menu.actions()[0].trigger()
        self.app.processEvents()
        confirm.assert_called_once_with("creating a new experiment")

        self.assertEqual(self.window.experiment.items(), [])
        self.assertEqual(
            [folder.name for folder in self.window.experiment.folders()],
            ["root"],
        )
        self.assertIsNone(self.window.project_path)
        self.assertIsNone(self.window.active_window_id)
        self.assertEqual(self.window.stack_display_windows, {})
        self.assertEqual(self.window._manual_drift_states, {})
        self.assertIsNone(self.window._global_drift_reference)
        self.assertIsNone(self.window._saved_roi_view)
        self.assertFalse(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )
        self.assertEqual(
            self.window.windowTitle(),
            "athina Data Browser[*]",
        )
        self.assertFalse(self.window.isWindowModified())
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Created a new experiment.",
        )
        self.assertFalse(self.window.action_revert_experiment.isEnabled())

    def test_rename_dataset_preserves_source_metadata(self) -> None:
        loaded_data = [
            (0, "/source/frame_0.dat"),
            (1, "/source/frame_1.dat"),
        ]
        stack = ImageStack(
            np.ones((2, 8, 9)),
            name="source-name",
            source_path="/source",
        )
        stack.data_array.attrs["LoadedData"] = loaded_data
        stack.data_array.attrs["source_files"] = [
            path for _, path in loaded_data
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        item = self.window.experiment.get(item_id)
        original_attrs = dict(item.stack.data_array.attrs)

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("experiment alias", True),
        ):
            self.window.rename_experiment_item(item_id)

        item = self.window.experiment.get(item_id)
        self.assertEqual(item.name, "experiment alias")
        self.assertEqual(item.stack.source_path, "/source")
        self.assertEqual(item.stack.data_array.attrs, original_attrs)
        self.assertEqual(
            self.window.workspace._browser_items[item_id].text(0),
            "experiment alias",
        )

    def test_browser_backup_restore_and_copy_workflow(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((2, 8, 9), dtype=np.float32),
                name="scan",
                source_path="/source/scan.dat",
            )
        )
        self.window.display_experiment_item(item_id)
        source = self.window.experiment.get(item_id)
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "neutral")
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "neutral")

        self.window.workspace.backup_item_requested.emit(item_id)

        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "scan_undo")
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "danger")
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "danger")
        backup_tree_item = self.window.workspace._browser_items[
            backup.item_id
        ]
        self.assertFalse(
            bool(backup_tree_item.flags() & Qt.ItemFlag.ItemIsDragEnabled)
        )
        self.window.workspace.data_tree.setCurrentItem(backup_tree_item)
        self.window.workspace._update_preview()
        self.assertFalse(self.window.workspace.btn_rename.isEnabled())
        self.assertFalse(self.window.workspace.btn_scaling.isEnabled())
        self.window.display_experiment_item(backup.item_id)
        self.assertIn(
            backup.item_id,
            self.window.stack_display_windows,
        )
        self.assertFalse(self.window.processing.btn_align.isEnabled())
        self.assertFalse(self.window.processing.btn_restore.isEnabled())

        source.stack.data[:] = 7.0
        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.workspace.restore_backup_requested.emit(
                backup.item_id
            )
        question.assert_not_called()

        np.testing.assert_array_equal(source.stack.data, 1.0)
        self.assertEqual(source.name, "scan")
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertNotIn(
            backup.item_id,
            self.window.stack_display_windows,
        )
        self.assertNotIn(
            backup.item_id,
            self.window.workspace._browser_items,
        )
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "neutral")
        self.window.workspace.make_copy_requested.emit(item_id)
        self.window.workspace.make_copy_requested.emit(item_id)
        copies = [
            item
            for item in self.window.experiment.items()
            if item.kind == "copy"
        ]
        self.assertEqual([item.name for item in copies], ["scan_0", "scan_1"])
        source.stack.data[:] = 3.0
        np.testing.assert_array_equal(copies[0].stack.data, 1.0)

    def test_context_menu_make_copy_supports_saved_profiles(self) -> None:
        profile = xr.DataArray(
            np.array([2.0, 5.0, 3.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 1.0, 2.0],
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "xps_profile",
                    "source": {"name": "source"},
                    "result": {"x_label": "Kinetic Energy (eV)"},
                }
            },
        )
        source = self.window.experiment.add_profile(
            profile,
            name="xps profile",
            kind="xps profile",
        )
        self.window._refresh_browser(select_id=source.item_id)
        tree = self.window.workspace.data_tree
        tree_item = self.window.workspace._browser_items[source.item_id]
        tree.setCurrentItem(tree_item)
        self.window.show()
        self.app.processEvents()

        captured_enabled: list[bool] = []

        def capture_actions(menu, *_args, **_kwargs) -> None:
            copy_action = next(
                action
                for action in menu.actions()
                if action.text() == "Make a copy"
            )
            captured_enabled.append(copy_action.isEnabled())
            copy_action.trigger()

        with patch.object(QMenu, "exec", new=capture_actions):
            self.window.workspace._show_data_context_menu(
                tree.visualItemRect(tree_item).center()
            )

        self.assertEqual(captured_enabled, [True])
        copies = [
            item
            for item in self.window.experiment.items()
            if item.kind == "copy" and item.profile is not None
        ]
        self.assertEqual(len(copies), 1)
        copied = copies[0]
        self.assertEqual(copied.name, "xps profile_0")
        assert copied.profile is not None
        np.testing.assert_array_equal(copied.profile.values, [2.0, 5.0, 3.0])
        self.assertEqual(
            copied.profile.attrs[COPY_METADATA_KEY]["source_item_id"],
            source.item_id,
        )
        assert source.profile is not None
        source.profile.values[:] = 9.0
        np.testing.assert_array_equal(copied.profile.values, [2.0, 5.0, 3.0])

    def test_rename_folder_updates_browser_path(self) -> None:
        folder = self.window.experiment.create_folder("Before")
        self.window._refresh_browser(select_id=folder.folder_id)

        with patch(
            "pyathina.app.QInputDialog.getText",
            return_value=("After", True),
        ):
            self.window.rename_experiment_folder(folder.folder_id)

        self.assertEqual(folder.name, "After")
        self.assertEqual(
            self.window.experiment.folder_path(folder.folder_id),
            "root/After",
        )
        self.assertEqual(
            self.window.workspace._browser_nodes[
                ("folder", folder.folder_id)
            ].text(0),
            "After",
        )

    def test_experiment_cannot_overwrite_imported_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.h5"
            source.write_bytes(b"original source bytes")
            stack = ImageStack(
                np.ones((1, 3, 4)),
                name="source",
                source_path=str(source),
            )
            self.window.add_stack_to_experiment(stack)

            with patch("pyathina.app.QMessageBox.critical") as critical:
                saved = self.window.save_experiment_file(source)

            self.assertFalse(saved)
            self.assertEqual(source.read_bytes(), b"original source bytes")
            critical.assert_called_once()

    def test_dataset_scaling_changes_coords_and_labels_only(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
            name="scaled",
        )

        scaled = stack.with_linear_axis_ranges(
            x_range=(-2.0, 2.0),
            y_range=(10.0, 20.0),
            z_range=(100.0, 200.0),
            axis_labels={"x": "position", "y": "height", "z": "energy"},
            axis_units={"x": "um", "y": "nm", "z": "eV"},
        )

        np.testing.assert_array_equal(scaled.data, stack.data)
        np.testing.assert_allclose(scaled.x_coords, [-2.0, -2 / 3, 2 / 3, 2.0])
        np.testing.assert_allclose(scaled.y_coords, [10.0, 15.0, 20.0])
        np.testing.assert_allclose(scaled.z_coords, [100.0, 200.0])
        self.assertEqual(scaled.axis_label("x"), "position (um)")
        self.assertEqual(scaled.axis_label("z"), "energy (eV)")

    def test_dataset_scaling_dialog_opens_for_image_stack(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling dialog")
        )
        try:
            self.assertEqual(set(dialog._rows), {"z", "y", "x"})
            self.assertEqual(dialog._axis_calculated_field("x"), "step")
            self.assertFalse(dialog._rows["x"]["step"].isEnabled())
        finally:
            dialog.close()

    def test_dataset_scaling_dialog_calculates_step_from_start_end(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling step")
        )
        try:
            dialog._rows["x"]["start"].setText("-2")
            dialog._rows["x"]["end"].setText("2")
            dialog._update_axis_calculated("x")

            self.assertAlmostEqual(
                float(dialog._rows["x"]["step"].text()),
                4.0 / 3.0,
            )
            ranges, _labels, _units = dialog.scaling()
            self.assertEqual(ranges["x"], (-2.0, 2.0))
        finally:
            dialog.close()

    def test_dataset_scaling_dialog_can_calculate_end_or_start(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling alternate")
        )
        try:
            x_calc = dialog._rows["x"]["calculated"]
            x_calc.setCurrentIndex(x_calc.findData("end"))
            dialog._rows["x"]["start"].setText("10")
            dialog._rows["x"]["step"].setText("0.5")
            dialog._update_axis_calculated("x")

            self.assertFalse(dialog._rows["x"]["end"].isEnabled())
            self.assertAlmostEqual(float(dialog._rows["x"]["end"].text()), 11.5)

            y_calc = dialog._rows["y"]["calculated"]
            y_calc.setCurrentIndex(y_calc.findData("start"))
            dialog._rows["y"]["step"].setText("2")
            dialog._rows["y"]["end"].setText("14")
            dialog._update_axis_calculated("y")

            self.assertFalse(dialog._rows["y"]["start"].isEnabled())
            self.assertAlmostEqual(float(dialog._rows["y"]["start"].text()), 10.0)
        finally:
            dialog.close()

    def test_dataset_scaling_button_updates_selected_image(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
                name="image scaling",
            )
        )
        item = self.window.experiment.get(item_id)
        original = item.stack.data.copy()
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)
        self.window.workspace._update_preview()
        self.assertTrue(self.window.workspace.btn_scaling.isEnabled())

        with patch("pyathina.app.DatasetScalingDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {
                    "x": (-2.0, 2.0),
                    "y": (10.0, 20.0),
                    "z": (100.0, 200.0),
                },
                {"x": "position", "y": "height", "z": "energy"},
                {"x": "um", "y": "nm", "z": "eV"},
            )
            self.window.workspace.btn_scaling.click()

        np.testing.assert_array_equal(item.stack.data, original)
        np.testing.assert_allclose(item.stack.x_coords, [-2.0, -2 / 3, 2 / 3, 2.0])
        self.assertEqual(item.stack.axis_label("x"), "position (um)")
        self.assertIn(
            "with_linear_axis_ranges",
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
        )

    def test_dataset_scaling_button_updates_selected_profile(self) -> None:
        profile = xr.DataArray(
            np.array([2.0, 4.0, 6.0]),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 1.0, 2.0],
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {"x_label": "distance (px)"},
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="saved profile",
            kind="line profile",
        )
        self.window._refresh_browser(select_id=item.item_id)
        self.window.display_experiment_item(item.item_id)
        viewer = self.window.saved_profile_windows[item.item_id]
        tree_item = self.window.workspace._browser_items[item.item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)
        self.window.workspace._update_preview()
        self.assertTrue(self.window.workspace.btn_scaling.isEnabled())

        with patch("pyathina.app.DatasetScalingDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"distance": (-1.0, 1.0)},
                {"distance": "position"},
                {"distance": "um"},
            )
            self.window.workspace.btn_scaling.click()

        np.testing.assert_array_equal(item.profile.values, [2.0, 4.0, 6.0])
        np.testing.assert_allclose(
            item.profile.coords["distance"].values,
            [-1.0, 0.0, 1.0],
        )
        np.testing.assert_allclose(viewer._x, [-1.0, 0.0, 1.0])
        self.assertIn(
            "set_dataset_scaling",
            item.profile.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
        )
        self.assertEqual(
            get_analysis_metadata(item)["result"]["x_label"],
            "position (um)",
        )

    def test_profile_can_be_appended_to_open_saved_profile_graph(self) -> None:
        def make_profile(name: str, values) -> str:
            x = np.arange(len(values), dtype=np.float64)
            profile = xr.DataArray(
                np.asarray(values, dtype=np.float64),
                dims=("distance",),
                coords={
                    "distance": xr.DataArray(
                        x,
                        dims=("distance",),
                        attrs={"long_name": "distance", "units": "px"},
                    )
                },
                attrs={
                    "pyathina_analysis": {
                        "analysis_type": "line_profile",
                        "source": {"name": "source"},
                        "result": {
                            "x_label": "distance (px)",
                            "y_label": "Signal",
                        },
                    }
                },
            )
            item = self.window.experiment.add_profile(
                profile,
                name=name,
                kind="line profile",
            )
            return item.item_id

        first_id = make_profile("graph A", [1.0, 2.0, 3.0])
        drop_id = make_profile("drop B", [3.0, 2.0, 1.0])
        menu_id = make_profile("menu C", [2.0, 2.5, 3.0])
        self.window._refresh_browser(select_id=first_id)
        self.window.display_experiment_item(first_id)
        viewer = self.window.saved_profile_windows[first_id]

        viewer.profiles_dropped.emit([drop_id])
        self.assertEqual(len(viewer._dropped_profiles), 1)
        self.assertEqual(viewer._dropped_profiles[0]["name"], "drop B")
        self.assertFalse(viewer.legend.isVisible())
        self.assertFalse(hasattr(viewer, "btn_legend"))
        self.assertFalse(hasattr(viewer, "btn_cycle_colors"))
        self.assertEqual(
            viewer._dropped_profiles[0]["curve"].opts["pen"].color().name(),
            "#1976d2",
        )
        viewer._show_profile_style_panel()
        self.assertTrue(viewer._profile_style_panel.chk_legend.isEnabled())
        viewer._profile_style_panel.chk_legend.setChecked(True)
        self.assertTrue(viewer.legend.isVisible())
        _x, _y, extra_profiles = viewer._operation_profile_data()
        self.assertEqual([profile[0] for profile in extra_profiles], ["drop B"])

        self.window._refresh_browser(select_id=menu_id)
        tree = self.window.workspace.data_tree
        tree_item = self.window.workspace._browser_items[menu_id]
        tree.setCurrentItem(tree_item)
        self.window.show()
        self.app.processEvents()

        captured_targets: list[str] = []

        def capture_actions(menu, *_args, **_kwargs) -> None:
            append_action = next(
                action
                for action in menu.actions()
                if action.text() == "Append to graph"
            )
            submenu = append_action.menu()
            self.assertIsNotNone(submenu)
            enabled_actions = [
                action for action in submenu.actions() if action.isEnabled()
            ]
            captured_targets.extend(action.text() for action in enabled_actions)
            self.assertEqual(len(enabled_actions), 1)
            enabled_actions[0].trigger()

        with patch.object(QMenu, "exec", new=capture_actions):
            self.window.workspace._show_data_context_menu(
                tree.visualItemRect(tree_item).center()
            )

        self.assertIn("Saved profile - graph A", captured_targets)
        self.assertEqual(
            [entry["name"] for entry in viewer._dropped_profiles],
            ["drop B", "menu C"],
        )
        colors = [
            entry["curve"].opts["pen"].color().name()
            for entry in viewer._dropped_profiles
        ]
        self.assertEqual(colors, ["#1976d2", "#43a047"])
        viewer.set_profile_curve_style_state("dropped:1", {"color": "#8e24aa"})
        self.assertEqual(
            viewer._dropped_profiles[1]["curve"].opts["pen"].color().name(),
            "#8e24aa",
        )

    def test_saved_profile_can_open_multiple_graph_windows(self) -> None:
        x = np.arange(4, dtype=np.float64)
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    x,
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {
                        "x_label": "distance (px)",
                        "y_label": "Signal",
                    },
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="repeatable line",
            kind="line profile",
        )

        self.window.display_experiment_item(item.item_id)
        first = self.window.saved_profile_windows[item.item_id]
        self.window.display_experiment_item(item.item_id)
        viewers = self.window._saved_profile_viewers_for_item(item.item_id)

        self.assertEqual(len(viewers), 2)
        self.assertIs(viewers[0], first)
        self.assertIsNot(viewers[0], viewers[1])
        self.assertEqual(len(self.window.additional_saved_profile_windows), 1)
        target_windows = [
            window
            for label, window in self.window._profile_append_graph_targets()
            if label.startswith("Saved profile - repeatable line")
        ]
        self.assertEqual(len(target_windows), 2)
        target_labels = [
            label
            for label, window in self.window._profile_append_graph_targets()
            if window in target_windows
        ]
        self.assertEqual(
            target_labels,
            [
                "Saved profile - repeatable line (window 1)",
                "Saved profile - repeatable line (window 2)",
            ],
        )

        second = viewers[1]
        first.close()
        self.app.processEvents()

        self.assertIs(self.window.saved_profile_windows[item.item_id], second)
        self.assertEqual(
            self.window._saved_profile_viewers_for_item(item.item_id),
            [second],
        )
        self.assertEqual(self.window.additional_saved_profile_windows, {})

    def test_saved_profile_layout_restore_preserves_duplicate_window_ids(self) -> None:
        x = np.arange(4, dtype=np.float64)
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    x,
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {
                        "x_label": "distance (px)",
                        "y_label": "Signal",
                    },
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="restored line",
            kind="line profile",
        )
        duplicate_id = f"{item.item_id}:profile-window-2"
        layout = {
            "profile_windows": {
                item.item_id: {
                    "item_id": item.item_id,
                    "profile_display_id": item.item_id,
                    "view_range": [[0.0, 1.0], [0.0, 1.0]],
                },
                duplicate_id: {
                    "item_id": item.item_id,
                    "profile_display_id": duplicate_id,
                    "view_range": [[0.0, 1.0], [0.0, 1.0]],
                },
            }
        }

        self.window._restore_saved_profile_layouts(layout)

        self.assertIn(item.item_id, self.window.saved_profile_windows)
        self.assertIn(duplicate_id, self.window.additional_saved_profile_windows)
        duplicate = self.window.additional_saved_profile_windows[duplicate_id]
        self.assertEqual(duplicate.profile_display_id, duplicate_id)

    def test_image_processing_normalise_by_image_saves_derived_stack(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.array(
                    [
                        [[2.0, 6.0], [8.0, 10.0]],
                        [[4.0, 12.0], [16.0, 20.0]],
                    ]
                ),
                name="norm-source",
            )
        )
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(np.array([[[2.0, 3.0], [4.0, 5.0]]]), name="flat")
        )
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[reference_id]
        )

        self.window.processing.btn_normalize_by_image.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "norm-source_norm_img"
        )
        np.testing.assert_allclose(saved.stack.data, np.array(
            [[[1.0, 2.0], [2.0, 2.0]], [[2.0, 4.0], [4.0, 4.0]]]
        ))
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "normalise_by_image")
        self.assertEqual(operation["reference"]["name"], "flat")

    def test_image_processing_normalise_by_line_uses_profile_points(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.array([[[2.0, 4.0]], [[9.0, 12.0]], [[8.0, 16.0]]]),
                name="line-source",
            )
        )
        profile = xr.DataArray(
            np.array([2.0, 3.0, 4.0]),
            dims=("z",),
            coords={"z": np.arange(3, dtype=np.float64)},
        )
        profile_item = self.window.experiment.add_profile(
            profile,
            name="line-normaliser",
            kind="line profile",
        )
        self.window._refresh_browser(select_id=profile_item.item_id)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[profile_item.item_id]
        )

        self.window.processing.btn_normalize_by_line.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "line-source_norm_line"
        )
        np.testing.assert_allclose(
            saved.stack.data,
            np.array([[[1.0, 2.0]], [[3.0, 4.0]], [[2.0, 4.0]]]),
        )
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "normalise_by_line")
        self.assertEqual(operation["reference"]["points"], 3)

    def test_image_display_starts_without_aspect_or_tight_and_restores_fit(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((2, 20, 40)),
                name="tight",
            ).with_linear_axis_ranges(
                x_range=(0.0, 10.0),
                y_range=(0.0, 5.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        self.assertFalse(display.chk_lock_aspect.isChecked())
        self.assertFalse(display.chk_tight_area.isChecked())
        self.assertEqual(display.chk_lock_levels.text(), "Lock")
        for button, name in (
            (display.chk_lock_aspect, "1:1"),
            (display.chk_tight_area, "Tight"),
        ):
            # Icon toggles: a square for 1:1, a filled square for Tight.
            self.assertTrue(button.isCheckable())
            self.assertFalse(button.icon().isNull())
            self.assertEqual(button.accessibleName(), name)
            self.assertIn(name, button.toolTip())
        self.assertIn("Lock contrast", display.chk_lock_levels.toolTip())
        self.assertIn("Resize", display.chk_tight_area.toolTip())
        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
        self.assertGreaterEqual(
            display.chk_lock_levels.minimumWidth(),
            display.chk_lock_levels.sizeHint().width(),
        )
        # Auto and µ±3σ sit in the histogram row, shown while Hist is on.
        display.show()
        self.app.processEvents()
        # The toolbar: Hist, 1:1, Tight, then Copy, all of the same height.
        buttons = (
            display.btn_hist,
            display.chk_lock_aspect,
            display.chk_tight_area,
            display.btn_copy_display,
        )
        corners = [button.mapTo(display, button.rect().topLeft()) for button in buttons]
        self.assertEqual([c.x() for c in corners], sorted(c.x() for c in corners))
        self.assertEqual(len({c.y() for c in corners}), 1)
        for button in buttons[1:]:
            self.assertEqual(button.height(), display.btn_hist.height())
        for button in (display.btn_auto_contrast, display.btn_hist_mean_sigma):
            self.assertIs(button.parentWidget(), display.histogram_row)
            self.assertFalse(button.isVisible())
        display.btn_hist.click()
        self.assertTrue(display.btn_auto_contrast.isVisible())
        self.assertTrue(display.btn_hist_mean_sigma.isVisible())
        display.btn_hist.click()
        self.assertTrue(display.histogram_row.isHidden())
        rect = display.viewer._image_rect()
        expected_x = [rect.left(), rect.right()]
        expected_y = [rect.top(), rect.bottom()]
        view_x, view_y = display.viewer.plot.vb.viewRange()
        self.assertLessEqual(view_x[0], expected_x[0])
        self.assertGreaterEqual(view_x[1], expected_x[1])
        self.assertLessEqual(view_y[0], expected_y[0])
        self.assertGreaterEqual(view_y[1], expected_y[1])
        display.viewer.plot.vb.setRange(
            xRange=(-10.0, 20.0),
            yRange=(-10.0, 20.0),
            padding=0.0,
        )
        display.viewer.fit_image_tight()
        self.app.processEvents()

        view_x, view_y = display.viewer.plot.vb.viewRange()
        self.assertLessEqual(view_x[0], expected_x[0])
        self.assertGreaterEqual(view_x[1], expected_x[1])
        self.assertLessEqual(view_y[0], expected_y[0])
        self.assertGreaterEqual(view_y[1], expected_y[1])
        self.assertLess(view_x[1] - view_x[0], 30.0)
        self.assertLess(view_y[1] - view_y[0], 30.0)

    def test_image_aspect_lock_can_be_disabled(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 20, 40)), name="aspect")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.chk_lock_aspect.setChecked(False)
        self.app.processEvents()

        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
        rect = display.viewer._image_rect()
        view_x, view_y = display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(
            view_x,
            [rect.left(), rect.right()],
        )
        np.testing.assert_allclose(
            view_y,
            [rect.top(), rect.bottom()],
        )

    def test_tight_area_tracks_image_aspect_when_window_resizes(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 20, 40)),
                name="tight-resize",
            ).with_linear_axis_ranges(
                x_range=(0.0, 10.0),
                y_range=(0.0, 5.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show()
        QTest.qWait(340)
        display.chk_tight_area.setChecked(True)

        display.resize(700, 700)
        for _ in range(14):
            QTest.qWait(20)

        plot_rect = display.viewer.plot.vb.sceneBoundingRect()
        plot_ratio = plot_rect.width() / plot_rect.height()
        image_rect = display.viewer._image_rect()
        image_ratio = image_rect.width() / image_rect.height()
        self.assertLess(abs(plot_ratio / image_ratio - 1.0), 0.12)

        display.chk_tight_area.setChecked(False)
        size = display.size()
        display.resize(size.width(), size.height() + 120)
        QTest.qWait(40)
        self.assertEqual(display.height(), size.height() + 120)

    def test_image_display_defaults_grab_apply_and_new_windows(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 20, 30)), name="defaults-source")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((5, 20, 30)), name="defaults-open-stack")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]
        first.resize(760, 610)
        self.app.processEvents()
        source_viewer_size = (
            first.viewer.width(),
            first.viewer.height(),
        )
        first.chk_lock_levels.setChecked(True)
        first.chk_lock_aspect.setChecked(False)
        first.chk_tight_area.setChecked(False)
        first._contrast_mode = "auto"
        self.window._set_active_window(first_id)
        self.assertFalse(
            self.window.processing.btn_apply_image_display_defaults.isEnabled()
        )

        self.window.processing.btn_save_image_display_defaults.click()
        QTest.qWait(20)
        self.assertTrue(
            self.window.processing.btn_apply_image_display_defaults.isEnabled()
        )

        self.assertNotEqual(
            (second.viewer.width(), second.viewer.height()),
            source_viewer_size,
        )
        self.assertFalse(second.chk_lock_levels.isChecked())
        self.assertNotEqual(second._contrast_mode, "auto")
        stored = json.loads(
            str(
                self.window.settings.value(
                    IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY
                )
            )
        )
        self.assertEqual(stored["width"], 760)
        self.assertEqual(stored["height"], 610)
        self.assertEqual(stored["viewer_width"], source_viewer_size[0])
        self.assertEqual(stored["viewer_height"], source_viewer_size[1])

        self.window.processing.set_active_target(None, None)
        self.assertTrue(
            self.window.processing.btn_apply_image_display_defaults.isEnabled()
        )
        self.window._set_active_window(second_id)
        self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(20)
        self.assertTrue(
            self.window.processing.btn_apply_image_display_defaults.isEnabled()
        )
        self.assertIsNotNone(
            self.window.settings.value(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)
        )

        self.assertEqual(
            (second.viewer.width(), second.viewer.height()),
            source_viewer_size,
        )
        self.assertTrue(second.chk_lock_levels.isChecked())
        self.assertFalse(second.chk_lock_aspect.isChecked())
        self.assertFalse(second.chk_tight_area.isChecked())
        self.assertEqual(second._contrast_mode, "auto")

        third_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 20, 30)), name="defaults-new-stack")
        )
        self.window.display_experiment_item(third_id)
        QTest.qWait(20)
        third = self.window.stack_display_windows[third_id]
        # New windows fit their image (square pixels) inside the saved canvas.
        self.assertEqual(third.viewer.width(), source_viewer_size[0])
        self.assertLessEqual(third.viewer.height(), source_viewer_size[1])
        self.assertAlmostEqual(_pixel_aspect(third), 1.0, delta=0.02)
        self.assertTrue(third.chk_lock_levels.isChecked())
        self.assertFalse(third.chk_lock_aspect.isChecked())
        self.assertFalse(third.chk_tight_area.isChecked())
        self.assertEqual(third._contrast_mode, "auto")

    def test_shift_apply_window_settings_updates_visible_space_windows_only(
        self,
    ) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 20, 30)), name="space-defaults-source")
        )
        visible_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 20, 30)), name="space-defaults-visible")
        )
        hidden_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 20, 30)), name="space-defaults-hidden")
        )
        for item_id in (source_id, visible_id, hidden_id):
            self.window.display_experiment_item(item_id)
        source = self.window.stack_display_windows[source_id]
        visible = self.window.stack_display_windows[visible_id]
        hidden = self.window.stack_display_windows[hidden_id]
        source.resize(740, 600)
        source.chk_lock_levels.setChecked(True)
        source._contrast_mode = "auto"
        visible.chk_lock_levels.setChecked(False)
        hidden.chk_lock_levels.setChecked(False)
        visible._contrast_mode = "mean_sigma"
        hidden._contrast_mode = "mean_sigma"
        self.window._set_active_window(source_id)
        self.window.processing.btn_save_image_display_defaults.click()

        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Other"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{source_id}": "Main",
            f"image:{visible_id}": "Main",
            f"image:{hidden_id}": "Other",
        }
        self.window._apply_workplace_space_visibility()
        self.assertTrue(visible.isVisible())
        self.assertFalse(hidden.isVisible())

        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(20)

        self.assertTrue(visible.chk_lock_levels.isChecked())
        self.assertEqual(visible._contrast_mode, "auto")
        self.assertFalse(hidden.chk_lock_levels.isChecked())
        self.assertEqual(hidden._contrast_mode, "mean_sigma")

    def _open_image(
        self, name, shape, x_range, y_range, units=("µm", "µm")
    ):
        stack = ImageStack(np.zeros((1, *shape)), name=name).with_linear_axis_ranges(
            x_range=x_range, y_range=y_range
        )
        for axis, unit in zip(("x", "y"), units):
            stack.data_array.coords[axis].attrs["units"] = unit
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        QTest.qWait(250)
        return self.window.stack_display_windows[item_id]

    def test_autoscale_button_is_top_left_and_works_like_cmd_a(self) -> None:
        self.window.show()
        display = self._open_image("button", (40, 40), (0.0, 10.0), (0.0, 10.0))
        plot = display.viewer.plot
        rect = display.viewer._image_rect()

        self.assertEqual((plot.autoBtn.pos().x(), plot.autoBtn.pos().y()), (0.0, 0.0))
        plot.vb.setRange(xRange=(2.0, 4.0), yRange=(2.0, 4.0), padding=0.0)
        plot.autoBtn.clicked.emit(plot.autoBtn)
        self.app.processEvents()

        view_x, view_y = plot.vb.viewRange()
        np.testing.assert_allclose(view_x, (rect.left(), rect.right()))
        np.testing.assert_allclose(view_y, (rect.top(), rect.bottom()))
        self.assertEqual(plot.vb.autoRangeEnabled(), [False, False])
        self.assertTrue(display.viewer.marquee.previous_view())  # ⌘Z
        np.testing.assert_allclose(plot.vb.viewRange()[0], (2.0, 4.0))

    def test_profile_tags_are_short_and_stay_inside_the_image(self) -> None:
        self.window.show()
        display = self._open_image("scan_0020", (100, 100), (0.0, 10.0), (0.0, 10.0))
        item_id, viewer = display.item_id, display.viewer

        def save_line(start, end) -> None:
            self.window._set_active_window(item_id)
            viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
            viewer.set_line_profile_defined(True)
            viewer.line_roi.show()
            self.window.plot_line_profile()
            self.window.line_profile_window.btn_save_profile.click()
            self.app.processEvents()

        save_line((2.0, 2.0), (6.0, 7.0))
        # Both start in the top right corner, at the same point.
        save_line((9.9, 0.1), (8.0, 3.0))
        save_line((9.9, 0.1), (6.0, 0.6))

        def tag_boxes() -> list:
            return [
                (text, mark.mapRectToScene(rect))
                for mark in _profile_marks(display).values()
                for text, rect in mark.tags()
            ]

        def check() -> None:
            area = viewer.plot.vb.sceneBoundingRect().adjusted(-1, -1, 1, 1)
            boxes = tag_boxes()
            for index, (label, box) in enumerate(boxes):
                self.assertTrue(area.contains(box), label)
                for other_label, other in boxes[index + 1:]:
                    common = box.intersected(other)
                    self.assertLess(
                        min(common.width(), common.height()), 1.0,
                        (label, other_label),
                    )

        self.assertEqual(
            [label for label, _box in tag_boxes()], ["lprof", "lprof_0", "lprof_1"]
        )
        check()
        # After zooming, a tag near the new right edge turns to the left.
        viewer.plot.vb.setRange(xRange=(0.0, 2.1), yRange=(1.0, 5.0), padding=0.0)
        self.app.processEvents()
        first = viewer.plot.vb.sceneBoundingRect()
        label, box = tag_boxes()[0]
        self.assertTrue(first.adjusted(-1, -1, 1, 1).contains(box), label)

    def test_analysis_tags_drop_the_source_name(self) -> None:
        self.assertEqual(analysis_tag("scan_lprof_0", ["scan"]), "lprof_0")
        self.assertEqual(analysis_tag("scan_zprof", ["renamed", "scan"]), "zprof")
        self.assertEqual(analysis_tag("scan_norm_lprof", ["scan"]), "norm_lprof")
        self.assertEqual(analysis_tag("domain wall", ["scan"]), "domain wall")
        self.assertEqual(analysis_tag("scan_", ["scan"]), "scan_")
        self.assertEqual(analysis_tag("scan", ["", "scan"]), "scan")

    def test_image_views_have_the_x_axis_on_top(self) -> None:
        display = self._open_image("axis", (20, 30), (0.0, 3.0), (0.0, 2.0))
        plot = display.viewer.plot

        def check(label: str) -> None:
            self.assertTrue(plot.getAxis("top").isVisible())
            self.assertFalse(plot.getAxis("bottom").isVisible())
            self.assertIn(label, plot.getAxis("top").labelText)

        check("µm")
        display.viewer.set_image(np.zeros((4, 5)), axis_labels={"x": "kx"})
        check("kx")
        display.viewer.clear_image()
        check("x")

    def test_new_image_windows_open_square_and_tight_but_unticked(self) -> None:
        self.window.show()
        for name, shape, x_range, y_range in (
            ("square", (40, 40), (0.0, 10.0), (0.0, 10.0)),
            ("wide", (30, 90), (0.0, 30.0), (0.0, 10.0)),
            # Narrow enough for the toolbar to wrap onto a second row.
            ("tall", (90, 36), (0.0, 4.0), (0.0, 10.0)),
        ):
            with self.subTest(name):
                display = self._open_image(name, shape, x_range, y_range)

                self.assertFalse(display.chk_lock_aspect.isChecked())
                self.assertFalse(display.chk_tight_area.isChecked())
                self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
                self.assertAlmostEqual(_pixel_aspect(display), 1.0, delta=0.02)
                # Tight: the view is the image, without margins.
                rect = display.viewer._image_rect()
                view_x, view_y = display.viewer.plot.vb.viewRange()
                self.assertAlmostEqual(view_x[1] - view_x[0], rect.width(), delta=0.02 * rect.width())
                self.assertAlmostEqual(view_y[1] - view_y[0], rect.height(), delta=0.02 * rect.height())
                # Not locked: the window resizes freely afterwards.
                size = display.size()
                display.resize(size.width() + 60, size.height())
                QTest.qWait(250)
                self.assertEqual(display.width(), size.width() + 60)
                self.assertEqual(display.height(), size.height())

    def test_new_image_windows_fill_the_window_when_square_pixels_do_not_fit(
        self,
    ) -> None:
        self.window.show()
        for name, x_range, units in (
            ("mixed units", (0.0, 30.0), ("eV", "µm")),
            ("very elongated", (0.0, 100.0), ("µm", "µm")),
        ):
            with self.subTest(name):
                display = self._open_image(name, (30, 90), x_range, (0.0, 10.0), units)

                self.assertGreater(display.height(), 600)
                rect = display.viewer._image_rect()
                view_x, view_y = display.viewer.plot.vb.viewRange()
                self.assertAlmostEqual(view_x[1] - view_x[0], rect.width())
                self.assertAlmostEqual(view_y[1] - view_y[0], rect.height())

    def test_restored_window_geometry_wins_over_saved_window_settings(self) -> None:
        self.window.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps({"viewer_width": 600, "viewer_height": 500}),
        )
        display = self._open_image("restore", (40, 40), (0.0, 10.0), (0.0, 10.0))
        item_id = display.item_id
        display.resize(520, 430)
        geometry = bytes(display.saveGeometry().toHex()).decode()
        display.close()
        QTest.qWait(20)

        self.window._restore_stack_display_layouts(
            {"windows": {item_id: {"geometry": geometry}}}
        )
        QTest.qWait(60)

        restored = self.window.stack_display_windows[item_id]
        self.assertEqual((restored.width(), restored.height()), (520, 430))

    def test_old_saved_settings_cannot_enable_aspect_or_tight_by_default(
        self,
    ) -> None:
        self.window.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps(
                {
                    "width": 1080,
                    "height": 720,
                    "viewer_width": 1040,
                    "viewer_height": 560,
                    "lock_contrast": False,
                    "aspect_1_to_1": True,
                    "tight_area": True,
                    "contrast_mode": "mean_sigma",
                }
            ),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 100, 100)), name="tight-saved-size")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        QTest.qWait(220)

        self.assertFalse(display.chk_lock_aspect.isChecked())
        self.assertFalse(display.chk_tight_area.isChecked())
        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])

    def test_histogram_mean_three_sigma_button_sets_levels(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        QTest.qWait(60)

        display.btn_hist_mean_sigma.click()

        visible = image[:, :4]
        mean = float(np.mean(visible))
        sigma = float(np.std(visible))
        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            visible,
        )

    def test_histogram_level_inputs_are_bidirectional(self) -> None:
        image = np.arange(25, dtype=np.float64).reshape(5, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="hist-inputs")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.edit_hist_low.setText("2.5")
        display.edit_hist_high.setText("18")
        display.edit_hist_low.editingFinished.emit()
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [2.5, 18])
        self.assertFalse(display.chk_lock_levels.isChecked())

        display.viewer.hist.setLevels(1.25, 20.5)
        self.assertEqual(display.edit_hist_low.text(), "1.25")
        self.assertEqual(display.edit_hist_high.text(), "20.5")

        display.viewer.hist.setLevels(5.0255132, 143.742001)
        self.assertEqual(display.edit_hist_low.text(), "5.02551")
        self.assertEqual(display.edit_hist_high.text(), "143.742")
        self.assertEqual(display.edit_hist_low.cursorPosition(), 0)
        self.assertEqual(display.edit_hist_high.cursorPosition(), 0)

    def _wait_for_view_contrast(self, display) -> None:
        # The contrast follows the view 30 ms after it changes. Wait for
        # that timer, not a fixed time: a slow event due before it (a
        # collection of the GUI-thread garbage collector) could end a fixed
        # wait before the timer fired.
        self.assertTrue(
            self._wait_until(
                lambda: not display._contrast_update_timer.isActive()
            )
        )

    def test_contrast_ignores_the_roi(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="roi-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.btn_hist.setChecked(False)
        display.show_roi(True)
        display.viewer.set_roi(-0.5, -0.5, 4.0, 4.0)
        QTest.qWait(60)
        display.btn_auto_contrast.click()
        # The whole visible image is used, not the ROI's left half.
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [0.0, 103.0])
        levels = tuple(display.viewer.hist.getLevels())
        display.viewer.set_roi(3.5, -0.5, 4.0, 4.0)
        QTest.qWait(60)
        self.assertEqual(tuple(display.viewer.hist.getLevels()), levels)

        # Zooming recalculates Auto from the visible area even with an ROI.
        display.viewer.plot.vb.setRange(
            xRange=(3.5, 7.5), yRange=(-0.5, 3.5), padding=0.0
        )
        self._wait_for_view_contrast(display)
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [100.0, 103.0])
        self.assertNotIn(
            "Auto contrast",
            [a.text() for a in display.viewer.build_roi_menu().actions()],
        )

    def test_aspect_toggle_keeps_typed_levels_when_the_view_shows_the_same_pixels(
        self,
    ) -> None:
        image = np.linspace(-200.0, 200.0, 20 * 40).reshape(1, 20, 40)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image, name="typed-levels")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.btn_hist.setChecked(True)
        display.chk_lock_aspect.setChecked(False)
        QTest.qWait(80)
        self.assertFalse(display.chk_lock_levels.isChecked())
        display.edit_hist_low.setText("-90")
        display.edit_hist_high.setText("90")
        display.edit_hist_low.editingFinished.emit()
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [-90, 90])

        display.chk_lock_aspect.setChecked(True)
        QTest.qWait(80)
        display.chk_lock_aspect.setChecked(False)
        QTest.qWait(80)

        # The whole image stayed in view, so the typed levels stay.
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [-90, 90])
        # Showing other pixels still takes new levels.
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 9.5), yRange=(-0.5, 4.5), padding=0.0
        )
        self._wait_for_view_contrast(display)
        self.assertFalse(
            np.allclose(display.viewer.hist.getLevels(), [-90, 90])
        )

    def _marquee_test_display(self, name: str):
        data = np.arange(3 * 10 * 10, dtype=float).reshape(3, 10, 10)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return item_id, display

    @staticmethod
    def _menu_texts(menu) -> list[str]:
        return [action.text() for action in menu.actions() if action.text()]

    @staticmethod
    def _trigger(menu, text: str) -> None:
        next(action for action in menu.actions() if action.text() == text).trigger()

    def test_shift_drag_draws_roi_and_shift_click_outside_removes_any_roi(
        self,
    ) -> None:
        _item_id, display = self._marquee_test_display("shift-roi")
        viewer = display.viewer
        viewport = viewer.viewport()
        shift = Qt.KeyboardModifier.ShiftModifier

        def point(x: float, y: float):
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        def shift_drag(start, end):
            QTest.mousePress(viewport, Qt.MouseButton.LeftButton, shift, start)
            for step in range(1, 6):
                QTest.mouseMove(viewport, start + (end - start) * step / 5, delay=10)
            QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, shift, end)
            self.app.processEvents()

        def shift_click(at):
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, shift, at)
            self.app.processEvents()

        view_before = viewer.plot.vb.viewRange()
        shift_drag(point(1.0, 1.0), point(6.0, 5.0))
        self.assertTrue(viewer.has_roi())
        self.assertIsNone(viewer.marquee.marquee())
        np.testing.assert_allclose(viewer.plot.vb.viewRange(), view_before)
        np.testing.assert_allclose(viewer.get_roi_bounds(), [1.0, 1.0, 5.0, 4.0], atol=0.2)
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())

        shift_click(point(3.0, 3.0))  # inside: kept
        self.assertTrue(viewer.has_roi())
        shift_click(point(8.5, 8.5))  # outside: removed
        self.assertFalse(viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())

        # Any shape: an ellipse goes the same way.
        viewer.start_drawing("ellipse")
        viewer._set_area_selection_from_points("ellipse", QPointF(2.0, 2.0), QPointF(7.0, 7.0))
        viewer._draw_mode = None
        self.assertTrue(viewer.ellipse_roi.isVisible())
        shift_click(point(4.5, 4.5))
        self.assertTrue(viewer.ellipse_roi.isVisible())
        shift_click(point(0.5, 8.5))
        self.assertFalse(viewer.ellipse_roi.isVisible())
        self.assertFalse(viewer.has_area_selection())

    def test_marquee_menu_z_profile_makes_roi_and_plots(self) -> None:
        _item_id, display = self._marquee_test_display("marquee-z")
        marquee = display.viewer.marquee
        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        menu = marquee.build_menu()
        texts = self._menu_texts(menu)
        self.assertEqual(
            texts[-7:],
            [
                "Z-profile",
                "Save ROI",
                "Apply saved ROI",
                "ROI stats",
                "Partition region",
                "Partition square region",
                "Auto contrast here",
            ],
        )
        self.assertNotIn("Save current view", texts)  # in the right-click menu
        self._trigger(menu, "Z-profile")
        self.app.processEvents()
        self.assertTrue(display.viewer.has_roi())
        self.assertIsNone(marquee.marquee())
        np.testing.assert_allclose(
            display.viewer.get_roi_bounds(), [1.0, 1.0, 5.0, 4.0], atol=0.1
        )
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())
        z_window = self.window.z_profile_window
        self.assertIsNotNone(z_window)
        self.assertTrue(z_window.isVisible())

    def test_marquee_partition_stats_and_save_current_view(self) -> None:
        item_id, display = self._marquee_test_display("igor-marquee")
        source = self.window.experiment.get(item_id)
        marquee = display.viewer.marquee

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        self._trigger(marquee.build_menu(), "Partition region")
        part = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_PART")
        self.assertEqual(part.stack.n_images, 3)
        self.assertEqual([n % 2 for n in part.stack.data.shape[1:]], [0, 0])
        self.assertFalse(display.viewer.has_roi())  # no side effect on the ROI

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        self._trigger(marquee.build_menu(), "Partition square region")
        square = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_PART_0")
        self.assertEqual(square.stack.data.shape[1], square.stack.data.shape[2])

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        with patch("pyathina.app.RegionStatisticsDialog") as dialog:
            self._trigger(marquee.build_menu(), "ROI stats")
        text = dialog.call_args[0][0]
        self.assertIn("Statistics of igor-marquee", text)
        self.assertIn("V_avg", text)

        display.viewer.plot.vb.setRange(xRange=(2.0, 6.0), yRange=(3.0, 7.0), padding=0.0)
        marquee.set_marquee(QRectF(1.0, 1.0, 2.0, 2.0))
        # Save current view is in the right-click menu, not the marquee's.
        context_menu = display.viewer.plot.vb.menu
        texts = self._menu_texts(context_menu)
        self.assertEqual(
            texts[: texts.index("Apply saved ROI") + 1],
            ["Autoscale", "Previous view", "Save current view", "Apply saved ROI"],
        )
        self._trigger(context_menu, "Save current view")
        view = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_view")
        self.assertEqual(view.stack.n_images, source.stack.n_images)
        self.assertLess(view.stack.data.shape[2], source.stack.data.shape[2])
        self.assertIsNotNone(marquee.marquee())  # the marquee is left alone

    def test_fft_of_the_marquee_region(self) -> None:
        item_id, display = self._marquee_test_display("fft-marquee")
        marquee = display.viewer.marquee
        marquee.set_marquee(QRectF(1.0, 2.0, 5.0, 3.0))
        self.window.fft_active_stack()
        fft = next(i for i in self.window.experiment.items() if i.name == "fft-marquee_fft")
        # The marked region, cropped to even sizes as Partition region does.
        part = partition_stack(
            self.window.experiment.get(item_id).stack,
            (1.0, 2.0, 5.0, 3.0),
            source_name="fft-marquee",
        )
        self.assertEqual(fft.stack.data.shape, part.data.shape)
        self.assertEqual([n % 2 for n in fft.stack.data.shape[1:]], [0, 0])
        np.testing.assert_allclose(
            fft.stack.data[2],
            np.abs(np.fft.fftshift(np.fft.fft2(part.data[2].astype(np.float64)))),
            rtol=1e-5,
        )
        self.assertEqual(fft.stack.data_array.attrs["fft"]["region"], [1.0, 2.0, 5.0, 3.0])
        record = fft.stack.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(record["operation"], "fft")
        self.assertIn("roi", record)
        self.assertIsNotNone(marquee.marquee())  # kept, as athina's FFT keeps it
        # Without a marquee: the whole image.
        marquee.clear_marquee()
        self.window._set_active_window(item_id)
        self.window.fft_active_stack()
        whole = [i for i in self.window.experiment.items() if i.name.startswith("fft-marquee_fft")]
        self.assertEqual(whole[-1].stack.data.shape, (3, 10, 10))

    def test_roi_stats_works_again_after_closing_its_window(self) -> None:
        item_id, display = self._marquee_test_display("stats-twice")
        marquee = display.viewer.marquee
        for _ in range(2):
            marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
            self._trigger(marquee.build_menu(), "ROI stats")
            dialogs = [
                widget
                for widget in display.findChildren(RegionStatisticsDialog)
                if widget.isVisible()
            ]
            self.assertEqual(len(dialogs), 1)
            dialogs[0].close()
            QTest.qWait(30)

    def test_save_roi_and_apply_it_to_another_image(self) -> None:
        from pyathina.experiment import SAVED_RECT_ROI_METADATA_KEY

        _first_id, first = self._marquee_test_display("roi-source")
        apply_enabled = lambda: next(
            a for a in first.viewer.marquee.build_menu().actions()
            if a.text() == "Apply saved ROI"
        ).isEnabled()
        first.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 4.0, 2.0))
        self.assertFalse(apply_enabled())
        self._trigger(first.viewer.marquee.build_menu(), "Save ROI")
        self.assertTrue(first.viewer.has_roi())
        saved = self.window.experiment.metadata[SAVED_RECT_ROI_METADATA_KEY]
        np.testing.assert_allclose(saved["region"], [2.0, 3.0, 4.0, 2.0])

        _second_id, second = self._marquee_test_display("roi-target")
        self.assertFalse(second.viewer.has_roi())
        second.viewer.marquee.set_marquee(QRectF(0.0, 0.0, 1.0, 1.0))
        self.assertTrue(apply_enabled())
        self._trigger(second.viewer.marquee.build_menu(), "Apply saved ROI")
        np.testing.assert_allclose(
            second.viewer.get_roi_bounds(), [2.0, 3.0, 4.0, 2.0], atol=1e-6
        )
        self.assertIsNone(second.viewer.marquee.marquee())
        actions = second.viewer.plot.vb.menu.actions()
        texts = [a.text() for a in actions]
        # Our commands first, then one line, then pyqtgraph's items.
        self.assertEqual(
            texts[:4],
            ["Autoscale", "Previous view", "Save current view", "Apply saved ROI"],
        )
        # The drawing tools, then the remove items, between lines of
        # their own.
        self.assertTrue(actions[4].isSeparator())
        self.assertEqual(texts[5], "Drawing tools")
        self.assertTrue(actions[6].isSeparator())
        self.assertEqual(
            texts[7:9], ["Remove backup", "Close and remove dataset…"]
        )
        self.assertTrue(actions[9].isSeparator())
        self.assertEqual(texts[10], "View All")

    def test_partition_buttons_prefer_the_marquee(self) -> None:
        item_id, display = self._marquee_test_display("button-part")
        display.viewer.set_rectangle_roi(QRectF(0.0, 0.0, 8.0, 8.0))
        display.viewer.marquee.set_marquee(QRectF(1.0, 1.0, 3.0, 3.0))
        display.slider.setValue(2)
        self.assertEqual(self.window.processing.btn_partition_stack.text(), "Partition wave")
        self.assertEqual(self.window.processing.btn_partition_image.text(), "Partition layer")
        self.window.processing.btn_partition_stack.click()
        self.window.processing.btn_partition_image.click()
        names = {i.name: i for i in self.window.experiment.items()}
        wave = names["button-part_PART"]
        layer = names["button-part_PART_L2"]
        self.assertLessEqual(wave.stack.data.shape[2], 4)  # marquee, not ROI
        self.assertEqual(layer.stack.n_images, 1)
        np.testing.assert_array_equal(layer.stack.data[0], wave.stack.data[2])

    def test_roi_menu_offers_region_actions_and_remove(self) -> None:
        _item_id, display = self._marquee_test_display("roi-menu")
        display.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 4.0, 4.0))
        self.assertTrue(display.viewer.has_roi())
        menu = display.viewer.build_roi_menu()
        self.assertEqual(
            self._menu_texts(menu),
            [
                "Z-profile",
                "Save ROI",
                "ROI stats",
                "Partition region",
                "Partition square region",
                "Remove ROI",
            ],
        )
        self._trigger(menu, "Remove ROI")
        self.app.processEvents()
        self.assertFalse(display.viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())
        self.assertFalse(self.window.processing.chk_operations_roi.isChecked())

    def test_hist_on_auto_and_mean_sigma_use_the_marquee(self) -> None:
        _item_id, display = self._marquee_test_display("hist-marquee")
        image = display.viewer.current_image
        display.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 3.0, 2.0))
        region = display.viewer.image_data_in_rect(2.0, 3.0, 3.0, 2.0)
        self.assertLess(region.size, image.size)

        # Hist off: the marquee is ignored.
        display.btn_hist.setChecked(False)
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(image.min()))
        self.assertAlmostEqual(high, float(image.max()))

        display.btn_hist.setChecked(True)
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(region.min()))
        self.assertAlmostEqual(high, float(region.max()))

        display.btn_hist_mean_sigma.click()
        low, high = display.viewer.hist.getLevels()
        mean, sigma = float(region.mean()), float(region.std())
        self.assertAlmostEqual(low, mean - 3 * sigma)
        self.assertAlmostEqual(high, mean + 3 * sigma)
        # Levels apply to the whole image; the marquee stays.
        self.assertIsNotNone(display.viewer.marquee.marquee())

        # Without a marquee, Hist on falls back to the visible image.
        display.viewer.marquee.clear_marquee()
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(image.min()))
        display.btn_hist.setChecked(False)

    def test_auto_contrast_here_uses_marquee_pixels_and_locks(self) -> None:
        _item_id, display = self._marquee_test_display("contrast-here")
        display.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 2.0, 2.0))
        menu = display.viewer.marquee.build_menu()
        self._trigger(menu, "Auto contrast here")
        image = display.viewer.current_image
        region = display.viewer.image_data_in_rect(2.0, 3.0, 2.0, 2.0)
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(region.min()))
        self.assertAlmostEqual(high, float(region.max()))
        self.assertLess(region.size, image.size)
        self.assertTrue(display.chk_lock_levels.isChecked())
        self.assertFalse(display.viewer.has_roi())

    def test_saved_view_applies_visible_ranges_to_another_stack(
        self,
    ) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 12, 16)),
                name="roi-source",
            ).with_linear_axis_ranges(
                x_range=(0.0, 30.0),
                y_range=(10.0, 32.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        source_display.chk_tight_area.setChecked(False)
        source_display.chk_lock_aspect.setChecked(False)
        source_display.viewer.plot.vb.setRange(
            xRange=(4.0, 13.0),
            yRange=(14.0, 21.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.assertFalse(source_display.viewer.has_roi())

        self.assertEqual(widget_role(self.window.processing.btn_save_roi_view), "neutral")
        self.window.processing.btn_save_roi_view.click()

        saved = self.window.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ]
        np.testing.assert_allclose(saved["x_range"], [4.0, 13.0])
        np.testing.assert_allclose(saved["y_range"], [14.0, 21.0])
        self.assertEqual(saved["axis_units"], {"x": "um", "y": "um"})
        self.assertEqual(widget_role(self.window.processing.btn_save_roi_view), "on")

        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((3, 20, 24)),
                name="roi-target",
            ).with_linear_axis_ranges(
                x_range=(-20.0, 50.0),
                y_range=(-10.0, 45.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)
        target_display.viewer.hist.setLevels(0.2, 0.8)
        self.assertTrue(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )

        self.window.processing.btn_apply_roi_view.click()
        QTest.qWait(60)

        self.assertFalse(target_display.viewer.has_roi())
        view_x, view_y = target_display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(view_x, [4.0, 13.0])
        np.testing.assert_allclose(view_y, [14.0, 21.0])
        np.testing.assert_allclose(
            target_display.viewer.hist.getLevels(),
            [0.2, 0.8],
        )
        self.assertFalse(
            self.window.processing.chk_operations_roi.isChecked()
        )
        self.assertFalse(
            self.window.processing.chk_profile_roi.isChecked()
        )

        target_display.viewer.plot.vb.setRange(
            xRange=(6.0, 8.0),
            yRange=(16.0, 19.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()
        replacement = self.window.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ]
        np.testing.assert_allclose(replacement["x_range"], [6.0, 8.0])
        np.testing.assert_allclose(replacement["y_range"], [16.0, 19.0])

    def test_saved_roi_view_rejects_different_axis_units(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="physical-roi",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        source_display.viewer.plot.vb.setRange(
            xRange=(1.0, 4.0),
            yRange=(2.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()

        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="pixel-roi",
            ).with_linear_axis_ranges(
                axis_units={"x": "px", "y": "px"},
            )
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)

        with patch.object(QMessageBox, "warning") as warning:
            self.window.processing.btn_apply_roi_view.click()

        warning.assert_called_once()
        self.assertFalse(target_display.viewer.has_roi())

    def test_shift_apply_view_updates_compatible_visible_windows_only(
        self,
    ) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="view-source",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        source_display.chk_tight_area.setChecked(False)
        source_display.chk_lock_aspect.setChecked(False)
        source_display.viewer.plot.vb.setRange(
            xRange=(1.0, 4.0),
            yRange=(2.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()

        compatible_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-compatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        incompatible_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-incompatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "px", "y": "px"},
            )
        )
        hidden_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-hidden-compatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(compatible_id)
        self.window.display_experiment_item(incompatible_id)
        self.window.display_experiment_item(hidden_id)
        compatible_display = self.window.stack_display_windows[compatible_id]
        incompatible_display = self.window.stack_display_windows[
            incompatible_id
        ]
        hidden_display = self.window.stack_display_windows[hidden_id]
        for display in (source_display, compatible_display):
            display.viewer.plot.vb.setRange(
                xRange=(5.0, 7.0),
                yRange=(7.0, 9.0),
                padding=0.0,
                disableAutoRange=True,
            )
        incompatible_display.chk_tight_area.setChecked(False)
        incompatible_display.chk_lock_aspect.setChecked(False)
        for display in (incompatible_display, hidden_display):
            display.chk_tight_area.setChecked(False)
            display.chk_lock_aspect.setChecked(False)
        incompatible_display.viewer.plot.vb.setRange(
            xRange=(3.0, 5.0),
            yRange=(4.0, 8.0),
            padding=0.0,
            disableAutoRange=True,
        )
        hidden_display.viewer.plot.vb.setRange(
            xRange=(8.0, 9.0),
            yRange=(10.0, 11.0),
            padding=0.0,
            disableAutoRange=True,
        )
        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Other"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{source_id}": "Main",
            f"image:{compatible_id}": "Main",
            f"image:{incompatible_id}": "Main",
            f"image:{hidden_id}": "Other",
        }
        self.window._apply_workplace_space_visibility()
        self.assertFalse(hidden_display.isVisible())

        self.assertTrue(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )
        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            self.window.processing.btn_apply_roi_view.click()

        for display in (source_display, compatible_display):
            view_x, view_y = display.viewer.plot.vb.viewRange()
            np.testing.assert_allclose(view_x, [1.0, 4.0])
            np.testing.assert_allclose(view_y, [2.0, 6.0])
            self.assertFalse(display.viewer.has_roi())
        incompatible_x, incompatible_y = (
            incompatible_display.viewer.plot.vb.viewRange()
        )
        np.testing.assert_allclose(incompatible_x, [3.0, 5.0])
        np.testing.assert_allclose(incompatible_y, [4.0, 8.0])
        hidden_x, hidden_y = hidden_display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(hidden_x, [8.0, 9.0])
        np.testing.assert_allclose(hidden_y, [10.0, 11.0])
        self.assertIn(
            "Applied saved view to 2 visible window(s).",
            self.window.statusBar().currentMessage(),
        )
        self.assertIn(
            "Skipped 1 with incompatible axis units.",
            self.window.statusBar().currentMessage(),
        )

    def test_linked_view_synchronizes_physical_ranges_both_ways(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((3, 10, 12)),
                name="linked-first",
            ).with_linear_axis_ranges(
                x_range=(0.0, 11.0),
                y_range=(10.0, 19.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 20, 24)),
                name="linked-second",
            ).with_linear_axis_ranges(
                x_range=(-5.0, 18.0),
                y_range=(0.0, 29.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        self.window._link_views(first_id, second_id)
        first.viewer.plot.vb.setRange(
            xRange=(2.0, 7.0),
            yRange=(12.0, 17.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        second_x, second_y = second.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(second_x, [2.0, 7.0])
        np.testing.assert_allclose(second_y, [12.0, 17.0])

        second.viewer.plot.vb.setRange(
            xRange=(-1.0, 4.0),
            yRange=(5.0, 11.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        first_x, first_y = first.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(first_x, [-1.0, 4.0])
        np.testing.assert_allclose(first_y, [5.0, 11.0])

        first.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(second.current_index, 2)
        second.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(first.current_index, 1)

    def test_linked_view_uses_the_active_display_instance(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="linked-duplicate")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 10, 12)), name="linked-target")
        )
        self.window.display_experiment_item(first_id)
        primary = self.window.stack_display_windows[first_id]
        self.window.display_experiment_item(first_id)
        duplicate = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == first_id
        )
        self.window.display_experiment_item(second_id)
        target = self.window.stack_display_windows[second_id]

        duplicate_key = duplicate.display_id
        self.window._set_active_window(first_id, duplicate)
        self.window._link_views(duplicate_key, second_id)

        self.assertIn(duplicate_key, self.window._linked_views)
        self.assertNotIn(first_id, self.window._linked_views)
        duplicate.viewer.plot.vb.setRange(
            xRange=(2.0, 7.0),
            yRange=(1.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        target_x, target_y = target.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(target_x, [2.0, 7.0])
        np.testing.assert_allclose(target_y, [1.0, 6.0])

        duplicate.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(target.current_index, 2)
        self.assertEqual(primary.current_index, 0)
        target.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(duplicate.current_index, 1)
        self.assertEqual(primary.current_index, 0)

        primary.viewer.plot.vb.setRange(
            xRange=(-5.0, -1.0),
            yRange=(-4.0, -2.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        target_x, target_y = target.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(target_x, [2.0, 7.0])
        np.testing.assert_allclose(target_y, [1.0, 6.0])

    def test_linked_cursor_uses_axis_position_and_unlink_clears_marker(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="cursor-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="cursor-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]
        self.window._link_views(first_id, second_id)

        first.signals.linked_cursor_moved.emit(2.25, 3.75)

        self.assertTrue(second.viewer.linked_view_marker.isVisible())
        marker_x, marker_y = second.viewer.linked_view_marker.getData()
        np.testing.assert_allclose(marker_x, [2.25])
        np.testing.assert_allclose(marker_y, [3.75])

        second.signals.linked_cursor_moved.emit(1.5, 2.75)

        self.assertTrue(first.viewer.linked_view_marker.isVisible())
        parent_x, parent_y = first.viewer.linked_view_marker.getData()
        np.testing.assert_allclose(parent_x, [1.5])
        np.testing.assert_allclose(parent_y, [2.75])
        self.window._unlink_view(first_id)
        self.assertFalse(first.viewer.linked_view_marker.isVisible())
        self.assertFalse(second.viewer.linked_view_marker.isVisible())
        self.assertNotIn(first_id, self.window._linked_views)
        self.assertNotIn(second_id, self.window._linked_views)

    def test_shift_mouse_move_emits_linked_axis_coordinates(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="shift-cursor")
        )
        self.window.display_experiment_item(item_id)
        viewer = self.window.stack_display_windows[item_id].viewer
        callback = MagicMock()
        viewer.signals.linked_cursor_moved.connect(callback)
        scene_position = viewer.plot.vb.mapViewToScene(QPointF(2.5, 3.5))

        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            viewer._mouse_moved((scene_position,))

        callback.assert_called_once()
        x, y = callback.call_args.args
        self.assertAlmostEqual(x, 2.5)
        self.assertAlmostEqual(y, 3.5)

    def test_releasing_shift_clears_both_linked_markers(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="release-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="release-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]
        self.window._link_views(first_id, second_id)
        first.viewer.set_linked_view_marker(1.0, 2.0)
        second.viewer.set_linked_view_marker(1.0, 2.0)
        first.viewer._shift_mouse_active = True

        QTest.keyRelease(first.viewer.viewport(), Qt.Key.Key_Shift)
        self.app.processEvents()

        self.assertFalse(first.viewer.linked_view_marker.isVisible())
        self.assertFalse(second.viewer.linked_view_marker.isVisible())

    def test_linked_view_button_prompts_for_compatible_display(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 5, 6)), name="link-source")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 5, 6)), name="link-target")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        self.window._set_active_window(first_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        with patch.object(
            QInputDialog,
            "getItem",
            return_value=("link-target  [root/link-target]", True),
        ):
            self.window.processing.btn_linked_view.click()

        self.assertEqual(self.window._linked_views[first_id], second_id)
        self.assertEqual(self.window._linked_views[second_id], first_id)
        self.assertEqual(
            self.window.processing.btn_linked_view.text(),
            "Unlink view",
        )
        self.assertEqual(widget_role(self.window.processing.btn_linked_view), "on")
        second.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(first.current_index, 2)
        first.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(second.current_index, 1)

    def test_histogram_gradient_ticks_have_dark_outlines(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 5)), name="gradient-handles")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertEqual(len(display.viewer.hist.gradient.ticks), 2)
        for tick in display.viewer.hist.gradient.ticks:
            self.assertEqual(tick.pen.color().name(), "#202020")
            self.assertGreaterEqual(tick.pen.widthF(), 1.5)

    def test_display_defaults_to_unlocked_mean_three_sigma_contrast(self) -> None:
        image = np.arange(20, dtype=np.float64).reshape(4, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="default-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.chk_lock_levels.isChecked())
        self.assertEqual(display._contrast_mode, "mean_sigma")
        mean = float(np.mean(image))
        sigma = float(np.std(image))
        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )

    def test_auto_contrast_follows_visible_image_range(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="auto-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.btn_auto_contrast.click()
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        self._wait_for_view_contrast(display)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [0.0, 3.0],
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            image[:, :4],
        )

    def test_locked_contrast_preserves_levels_while_histogram_updates(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="locked-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        QTest.qWait(60)
        display.btn_hist_mean_sigma.click()
        locked_levels = display.viewer.hist.getLevels()
        display.chk_lock_levels.setChecked(True)

        display.viewer.plot.vb.setRange(
            xRange=(3.5, 7.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        self._wait_for_view_contrast(display)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            locked_levels,
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            image[:, 4:],
        )

    def test_unlocking_contrast_keeps_current_histogram_levels(self) -> None:
        image = np.arange(25, dtype=np.float64).reshape(5, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="unlock-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.viewer.hist.setLevels(2.5, 18.0)
        display.chk_lock_levels.setChecked(True)
        display.chk_lock_levels.setChecked(False)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [2.5, 18.0],
        )

    def test_line_profile_window_controls_average_width(self) -> None:
        data = np.arange(2 * 12 * 14, dtype=np.float64).reshape(2, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-width")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        profile_window.spin_profile_width.setValue(5)
        self.app.processEvents()

        self.assertFalse(hasattr(profile_window, "chk_grid"))
        self.assertFalse(hasattr(profile_window, "chk_symbols"))
        self.assertEqual(self.window.line_profile_width, 5)
        self.assertEqual(display.viewer.line_profile_width_px, 5)
        self.assertEqual(profile_window._profile_width, 5)
        self.assertTrue(display.viewer.line_profile_band.isVisible())
        color = display.viewer.line_profile_band.brush().color()
        self.assertEqual((color.red(), color.green(), color.blue()), (255, 0, 0))
        self.assertLess(color.alpha(), 255)

    def test_moving_source_line_preserves_profiler_window_geometry(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="stable-profiler-geometry")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        self.window.plot_line_slice()
        line_window = self.window.line_profile_window
        plane_window = self.window.line_slice_window
        line_window.setGeometry(25, 90, 620, 430)
        plane_window.setGeometry(710, 110, 640, 420)
        self.app.processEvents()
        line_geometry = QRect(line_window.geometry())
        plane_geometry = QRect(plane_window.geometry())

        display.viewer._set_line_roi_points(
            QPointF(3.0, 4.0),
            QPointF(11.0, 6.0),
        )
        self.window._on_display_line_changed(item_id)
        self.app.processEvents()

        self.assertEqual(line_window.geometry(), line_geometry)
        self.assertEqual(plane_window.geometry(), plane_geometry)
        np.testing.assert_allclose(line_window._line_points[0], (3.0, 4.0))
        np.testing.assert_allclose(plane_window._line_points[1], (11.0, 6.0))
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in plane_window.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

    def test_line_profile_colors_endpoints_and_reverses_direction(self) -> None:
        data = np.broadcast_to(
            np.arange(14, dtype=np.float64),
            (1, 12, 14),
        ).copy()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-direction")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.assertFalse(hasattr(display.viewer, "line_start_label"))
        self.assertFalse(hasattr(display.viewer, "line_end_label"))
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in display.viewer.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        self.assertGreaterEqual(profile_window._y.size, 9)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(2.0, 10.0, profile_window._y.size),
        )
        profile_window.move(25, 103)
        profile_window.resize(620, 430)
        self.app.processEvents()
        original_geometry = QRect(profile_window.geometry())

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            profile_window.spin_profile_width.setValue(3)
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(display, "raise_") as display_raise,
        ):
            profile_window.btn_reverse_line.click()
            self.app.processEvents()
            display_raise.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        start, end = display.viewer.get_line_profile_points()
        np.testing.assert_allclose(start, (10.0, 3.0))
        np.testing.assert_allclose(end, (2.0, 3.0))
        # Reversed profile runs 10 → 2 (sample count depends on view size).
        self.assertGreaterEqual(profile_window._y.size, 9)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(10.0, 2.0, profile_window._y.size),
        )
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in display.viewer.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

        profile_window.btn_save_profile.click()
        saved = [
            item
            for item in self.window.experiment.items()
            if item.name == "line-direction_lprof"
        ]
        self.assertEqual(len(saved), 1)
        mark = _profile_marks(display)[saved[0].item_id]
        self.assertEqual(mark.record["shape"], "line")
        annotation_texts = [text for text, _rect in mark.tags()]
        self.assertNotIn("Start", annotation_texts)
        self.assertNotIn("End", annotation_texts)
        self.assertEqual(mark.record["ends"], [LINE_START_COLOR, LINE_END_COLOR])

    def test_xps_profile_sets_scale_extracts_energy_axis_and_saves(self) -> None:
        data = np.stack(
            [
                np.broadcast_to(
                    layer * 100.0 + np.arange(14, dtype=np.float64),
                    (12, 14),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        stack = ImageStack(data, name="xps-source")
        stack.data_array.attrs["Start Voltage"] = {
            "value": 100.0,
            "units": "V",
        }
        stack.data_array.attrs["Photon Energy"] = {
            "value": 150.0,
            "units": "eV",
        }
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.launch_xps_profile()
        profile_window = self.window.xps_profile_window
        self.assertIsNotNone(profile_window)
        self.assertTrue(display.viewer.xps_scale_markers_visible())
        self.assertFalse(hasattr(profile_window, "btn_edit_xps_scale"))
        self.assertFalse(profile_window.btn_reverse_line.isVisible())
        self.assertFalse(hasattr(display.viewer, "line_start_label"))
        self.assertFalse(hasattr(display.viewer, "line_end_label"))
        self.assertTrue(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_primary")
        self.assertAlmostEqual(profile_window.spin_stv.value(), 100.0)
        self.assertAlmostEqual(profile_window.spin_hv.value(), 150.0)
        self.assertEqual(profile_window.spin_hv.minimum(), 0.0)
        self.assertEqual(profile_window.spin_wf.minimum(), 0.0)
        self.assertEqual(profile_window.spin_hv.cleanText(), "150")
        self.assertEqual(profile_window.spin_layer.maximum(), 2)

        display.viewer.show_xps_scale_markers((2.0, 3.0), (10.0, 3.0))
        connector = display.viewer._xps_marker_items[0]
        np.testing.assert_allclose(connector.xData, [2.0, 10.0])
        np.testing.assert_allclose(connector.yData, [3.0, 3.0])
        display.viewer._xps_marker_targets[0].setPos(1.0, 2.0)
        np.testing.assert_allclose(connector.xData, [1.0, 10.0])
        np.testing.assert_allclose(connector.yData, [2.0, 3.0])
        display.viewer._xps_marker_targets[0].setPos(2.0, 3.0)
        profile_window.spin_epp.setValue(0.5)
        profile_window.spin_wf.setValue(4.0)
        self.assertEqual(profile_window.spin_wf.cleanText(), "4")
        self.assertEqual(profile_window.spin_epp.cleanText(), "0.5")
        self.window.set_xps_scale_from_markers()

        # Energy runs 98 → 102 eV over the line (sample count depends on
        # the on-screen view size, so check the shape, not the count).
        samples = profile_window._x.size
        self.assertGreaterEqual(samples, 9)
        np.testing.assert_allclose(
            profile_window._x,
            np.linspace(98.0, 102.0, samples),
        )
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(2.0, 10.0, samples),
        )
        self.assertFalse(display.viewer.xps_scale_markers_visible())
        self.assertFalse(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_on")
        profile_window.btn_set_xps_scale.click()
        self.assertTrue(display.viewer.xps_scale_markers_visible())
        self.assertTrue(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_primary")
        profile_window.btn_set_xps_scale.click()
        self.assertFalse(display.viewer.xps_scale_markers_visible())
        self.assertFalse(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_on")
        self.assertEqual(len(display.viewer._xps_guide_items), 6)
        guide = display.viewer._xps_guide_items[0]
        tick_length = np.hypot(
            guide.xData[1] - guide.xData[0],
            guide.yData[1] - guide.yData[0],
        )
        self.assertAlmostEqual(tick_length, 32.0)
        self.assertAlmostEqual(guide.opts["pen"].widthF(), 4.0)
        metadata = profile_window._analysis_metadata
        self.assertEqual(metadata["analysis_type"], "xps_profile")
        self.assertIn("xps_scale", metadata["geometry"])
        self.assertEqual(metadata["parameters"]["xps_scale"]["mode"], "KE")

        with patch.object(self.window, "_show_graph_linked_window") as linked:
            display.viewer._set_line_roi_points(
                QPointF(3.0, 3.0),
                QPointF(11.0, 3.0),
            )
            display.viewer.set_line_profile_defined(True)
            display.viewer.line_roi.show()
            self.window._on_display_line_changed(item_id)
            linked.assert_not_called()
        expected_ke = np.linspace(98.5, 102.5, profile_window._x.size)
        np.testing.assert_allclose(profile_window._x, expected_ke)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(3.0, 11.0, profile_window._y.size),
        )
        display.viewer._set_line_roi_points(
            QPointF(11.0, 3.0),
            QPointF(3.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window._on_display_line_changed(item_id)
        np.testing.assert_allclose(profile_window._x, expected_ke)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(3.0, 11.0, profile_window._y.size),
        )
        oriented_start, oriented_end = profile_window._line_points
        np.testing.assert_allclose(oriented_start, (3.0, 3.0))
        np.testing.assert_allclose(oriented_end, (11.0, 3.0))

        profile_window.btn_trace_dispersion.setChecked(True)
        self.assertTrue(display.viewer.xps_trace_marker.isVisible())
        trace_position = display.viewer.xps_trace_marker_position()
        self.assertIsNotNone(trace_position)
        np.testing.assert_allclose(trace_position, (7.0, 3.0))
        self.assertAlmostEqual(profile_window._trace_line.value(), 100.5)

        profile_window._trace_line.setPos(float(expected_ke[-1]))
        self.app.processEvents()
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (11.0, 3.0),
        )

        display.viewer.xps_trace_marker.setPos(5.0, 3.0)
        self.app.processEvents()
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (5.0, 3.0),
        )
        self.assertAlmostEqual(profile_window.trace_fraction(), 0.25)
        self.assertAlmostEqual(profile_window._trace_line.value(), 99.5)

        profile_window.spin_layer.setValue(2)
        self.app.processEvents()
        self.assertEqual(display.current_index, 2)
        np.testing.assert_allclose(
            profile_window._y,
            200.0 + np.linspace(3.0, 11.0, profile_window._y.size),
        )
        expected_ke = np.linspace(98.5, 102.5, profile_window._x.size)

        profile_window.cmb_energy_mode.setCurrentIndex(
            profile_window.cmb_energy_mode.findData("BE")
        )
        np.testing.assert_allclose(
            profile_window._x,
            150.0 - expected_ke - 4.0,
        )
        self.assertAlmostEqual(profile_window._trace_line.value(), 46.5)
        profile_window.spin_hv.setValue(160.0)
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - expected_ke - 4.0,
        )
        profile_window.spin_wf.setValue(5.0)
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - expected_ke - 5.0,
        )
        profile_window.spin_stv.setValue(101.0)
        shifted_ke = expected_ke + 1.0
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - shifted_ke - 5.0,
        )
        be_axis = 160.0 - shifted_ke - 5.0
        self.assertAlmostEqual(profile_window._trace_line.value(), 54.5)
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (5.0, 3.0),
        )
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "BE",
        )
        np.testing.assert_allclose(profile_window._x, be_axis)
        np.testing.assert_allclose(
            profile_window._y,
            200.0 + np.linspace(3.0, 11.0, profile_window._y.size),
        )

        profile_window.spin_hv.setValue(99.0)
        shallow_negative_be = 99.0 - shifted_ke - 5.0
        np.testing.assert_allclose(profile_window._x, shallow_negative_be)
        self.assertEqual(profile_window.cmb_energy_mode.currentData(), "BE")
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "BE",
        )

        profile_window.spin_hv.setValue(1.0)
        np.testing.assert_allclose(profile_window._x, shifted_ke)
        self.assertEqual(profile_window.cmb_energy_mode.currentData(), "KE")
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "KE",
        )
        self.assertEqual(
            profile_window._analysis_metadata["result"]["x_label"],
            "Kinetic Energy (eV)",
        )

        profile_window.btn_save_profile.click()
        saved = [
            item
            for item in self.window.experiment.items()
            if item.name == "xps-source_xps"
        ]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].profile.attrs["analysis_type"], "xps_profile")
        saved_metadata = get_analysis_metadata(saved[0])
        self.assertEqual(saved_metadata["analysis_type"], "xps_profile")
        self.assertNotIn(saved[0].item_id, _profile_marks(display))
        self.assertFalse(saved_metadata["annotation"]["shown"])
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        overview_items = overview.image_viewer.analysis_annotation_items(
            saved_metadata["annotation"]["id"]
        )
        overview_texts = [
            item.textItem.toPlainText()
            for item in overview_items
            if hasattr(item, "textItem")
        ]
        self.assertIn("Low KE", overview_texts)
        self.assertIn("STV", overview_texts)
        self.assertIn("High KE", overview_texts)
        self.assertNotIn("Start", overview_texts)
        self.assertNotIn("End", overview_texts)

        display.close()
        self.app.processEvents()

        self.assertFalse(profile_window.isVisible())
        self.assertNotIn(item_id, self.window.stack_display_windows)
        self.assertFalse(
            get_analysis_metadata(saved[0])["annotation"]["shown"]
        )

        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        hidden = _profile_marks(reopened, shown_only=False)[saved[0].item_id]
        self.assertTrue(hidden.record["hidden"])
        self.assertFalse(hidden.isVisible())

        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        overview_items = overview.image_viewer.analysis_annotation_items(
            saved_metadata["annotation"]["id"]
        )
        overview_texts = [
            item.textItem.toPlainText()
            for item in overview_items
            if hasattr(item, "textItem")
        ]
        self.assertIn("Low KE", overview_texts)
        self.assertIn("STV", overview_texts)
        self.assertIn("High KE", overview_texts)

    def test_xps_profiles_are_independent_per_source_dataset(self) -> None:
        data_a = np.broadcast_to(
            np.arange(12, dtype=np.float64),
            (1, 8, 12),
        )
        data_b = np.broadcast_to(
            1000.0 + 2.0 * np.arange(12, dtype=np.float64),
            (1, 8, 12),
        )
        stack_a = ImageStack(data_a, name="xps-a")
        stack_b = ImageStack(data_b, name="xps-b")
        stack_a.data_array.attrs["Start Voltage"] = {
            "value": 10.0,
            "units": "V",
        }
        stack_b.data_array.attrs["Start Voltage"] = {
            "value": 20.0,
            "units": "V",
        }
        item_a = self.window.add_stack_to_experiment(stack_a)
        item_b = self.window.add_stack_to_experiment(stack_b)
        self.window.display_experiment_item(item_a)
        self.window.display_experiment_item(item_b)
        display_a = self.window.stack_display_windows[item_a]
        display_b = self.window.stack_display_windows[item_b]

        self.window._set_active_window(item_a, display_a)
        display_a.viewer._set_line_roi_points(
            QPointF(2.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        display_a.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_a = self.window.xps_profile_window
        self.assertIsNotNone(window_a)
        display_a.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        window_a.spin_epp.setValue(0.5)
        self.window.set_xps_scale_from_markers(window_a)
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.0, 11.0, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(2.0, 6.0, window_a._y.size),
        )

        self.window._set_active_window(item_b, display_b)
        display_b.viewer._set_line_roi_points(
            QPointF(5.0, 2.0),
            QPointF(1.0, 2.0),
        )
        display_b.viewer.set_line_profile_defined(True)
        display_b.viewer.line_roi.show()
        display_b.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_b = self.window.xps_profile_window
        self.assertIsNot(window_b, window_a)
        self.assertIs(self.window.xps_profile_windows[item_a], window_a)
        self.assertIs(self.window.xps_profile_windows[item_b], window_b)
        display_b.viewer.show_xps_scale_markers((1.0, 2.0), (5.0, 2.0))
        window_b.spin_epp.setValue(1.0)
        self.window.set_xps_scale_from_markers(window_b)
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(18.0, 22.0, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            1000.0 + 2.0 * np.linspace(1.0, 5.0, window_b._y.size),
        )
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.0, 11.0, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(2.0, 6.0, window_a._y.size),
        )

        display_a.viewer._set_line_roi_points(
            QPointF(3.0, 2.0),
            QPointF(7.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        self.window._on_display_line_changed(item_a)
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.5, 11.5, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(3.0, 7.0, window_a._y.size),
        )
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(18.0, 22.0, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            1000.0 + 2.0 * np.linspace(1.0, 5.0, window_b._y.size),
        )

    def test_restore_xps_parameters_applies_geometry_to_active_dataset(
        self,
    ) -> None:
        data_a = np.stack(
            [
                np.broadcast_to(
                    layer * 100.0 + np.arange(12, dtype=np.float64),
                    (8, 12),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        data_b = np.stack(
            [
                np.broadcast_to(
                    layer * 1000.0 + 10.0 * np.arange(12, dtype=np.float64),
                    (8, 12),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        stack_a = ImageStack(data_a, name="xps-restore-a")
        stack_b = ImageStack(data_b, name="xps-restore-b")
        stack_a.data_array.attrs["Start Voltage"] = {
            "value": 10.0,
            "units": "V",
        }
        stack_a.data_array.attrs["Photon Energy"] = {
            "value": 100.0,
            "units": "eV",
        }
        stack_b.data_array.attrs["Start Voltage"] = {
            "value": 30.0,
            "units": "V",
        }
        stack_b.data_array.attrs["Photon Energy"] = {
            "value": 200.0,
            "units": "eV",
        }
        item_a = self.window.add_stack_to_experiment(stack_a)
        item_b = self.window.add_stack_to_experiment(stack_b)
        self.window.display_experiment_item(item_a)
        self.window.display_experiment_item(item_b)
        display_a = self.window.stack_display_windows[item_a]
        display_b = self.window.stack_display_windows[item_b]

        self.window._set_active_window(item_a, display_a)
        display_a.slider.setValue(1)
        display_a.viewer._set_line_roi_points(
            QPointF(2.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        display_a.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_a = self.window.xps_profile_window
        display_a.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        window_a.spin_epp.setValue(0.25)
        window_a.spin_wf.setValue(5.5)
        self.window.set_xps_scale_from_markers(window_a)
        self.window.save_xps_profile_parameters(window_a)

        self.window._set_active_window(item_b, display_b)
        display_b.slider.setValue(2)
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self.window.active_window_id, item_b)
        self.assertEqual(display_b.current_index, 2)
        window_b = self.window.xps_profile_window
        self.assertIs(self.window.xps_profile_windows[item_b], window_b)
        self.assertIsNot(window_b, window_a)
        self.assertAlmostEqual(window_b.spin_stv.value(), 30.0)
        self.assertAlmostEqual(window_b.spin_hv.value(), 200.0)
        self.assertAlmostEqual(window_b.spin_epp.value(), 0.25)
        self.assertAlmostEqual(window_b.spin_wf.value(), 5.5)
        self.assertEqual(window_b.cmb_energy_mode.currentData(), "KE")
        np.testing.assert_allclose(
            display_b.viewer.get_line_profile_points()[0],
            (2.0, 2.0),
        )
        np.testing.assert_allclose(
            display_b.viewer.get_line_profile_points()[1],
            (6.0, 2.0),
        )
        self.assertEqual(display_b.viewer.line_profile_width_px, 1)
        scale = window_b.xps_scale()
        self.assertIsNotNone(scale)
        np.testing.assert_allclose(scale.low_ke_xy, (2.0, 2.0))
        np.testing.assert_allclose(scale.high_ke_xy, (6.0, 2.0))
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(29.5, 30.5, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            2000.0 + 10.0 * np.linspace(2.0, 6.0, window_b._y.size),
        )

    def test_closing_line_profile_clears_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="line-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.window.line_profile_window.close()
        self.app.processEvents()

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_minimizing_line_profile_keeps_source_line_roi(self) -> None:
        # Minimized (⌘M, the yellow button), the window is still open. Its
        # line used to go, and was still gone when the window came back.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="line-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()
        profile = self.window.line_profile_window

        profile.showMinimized()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        profile.showNormal()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.assertTrue(display.viewer.line_profile_band.isVisible())
        profile.close()  # closed, it still takes its line along
        self.app.processEvents()
        self.assertFalse(display.viewer.has_line_profile_roi())

    def test_z_profile_can_compare_dataset_and_restore_parameters(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((3, 8, 9), dtype=np.float64),
                name="z-source",
            )
        )
        compare_id = self.window.add_stack_to_experiment(
            ImageStack(
                10.0 * np.ones((3, 8, 9), dtype=np.float64),
                name="z-compare",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        z_window.edit_compare_path.setText(
            self.window.experiment.item_path(compare_id)
        )
        z_window.chk_compare_profile.setChecked(True)

        self.assertGreater(z_window._comparison_y.size, 0)
        np.testing.assert_allclose(z_window._comparison_y, 10.0)
        z_window.btn_save_parameters.click()
        display.viewer.set_roi(0.0, 0.0, 1.0, 1.0)
        z_window.btn_restore_parameters.click()

        np.testing.assert_allclose(
            display.viewer.get_roi_bounds(),
            (1.0, 2.0, 3.0, 4.0),
        )

    def test_closing_z_profile_clears_source_area_selection(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9), dtype=np.float64), name="z-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        self.assertEqual(display.viewer.active_selection_type(), "rectangle")
        self.window.z_profile_window.close()
        self.app.processEvents()

        self.assertIsNone(display.viewer.active_selection_type())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())
        self.assertFalse(self.window.processing.chk_operations_roi.isChecked())
        self.assertFalse(self.window.processing.chk_alignment_roi.isChecked())

    def test_minimizing_z_profile_keeps_source_area_selection(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9), dtype=np.float64), name="z-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        self.window.plot_z_profile()
        profile = self.window.z_profile_window

        profile.showMinimized()
        self.app.processEvents()
        profile.showNormal()
        self.app.processEvents()
        self.assertEqual(display.viewer.active_selection_type(), "rectangle")
        profile.close()
        self.app.processEvents()
        self.assertIsNone(display.viewer.active_selection_type())

    def test_z_profile_scale_dialog_calculates_third_value(self) -> None:
        dialog = ZProfileScaleDialog(
            point_count=4,
            start=10.0,
            step=2.0,
            end=99.0,
            calculated="end",
        )
        try:
            self.assertEqual(dialog.spin_end.value(), 16.0)
            self.assertEqual(dialog.spin_start.text(), "10")
            self.assertEqual(dialog.spin_step.text(), "2")
            self.assertEqual(dialog.spin_end.text(), "16")

            index = dialog.cmb_calculated.findData("step")
            dialog.cmb_calculated.setCurrentIndex(index)
            dialog.spin_end.setValue(40.0)

            self.assertAlmostEqual(dialog.spin_step.value(), 10.0)
            self.assertEqual(dialog.scale_values()["calculated"], "step")
        finally:
            dialog.close()

    def test_z_profile_display_scale_updates_marker_without_source_change(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 8, 9), dtype=np.float64),
                name="z-scale-source",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        source = self.window.experiment.get(item_id)
        source_z = np.asarray(source.stack.z_coords).copy()

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.assertEqual(z_window.btn_set_z_scale.text(), "Set scale")
        z_window.set_z_display_scale(
            start=100.0,
            step=2.5,
            end=107.5,
            calculated="end",
        )

        np.testing.assert_allclose(
            z_window._x,
            np.array([100.0, 102.5, 105.0, 107.5]),
        )
        np.testing.assert_allclose(source.stack.z_coords, source_z)
        self.assertIn("start=100", z_window.z_scale_note.text())
        self.assertIn(
            "display_z_scale",
            z_window._analysis_metadata["parameters"],
        )

        display.slider.setValue(2)
        self.app.processEvents()

        self.assertAlmostEqual(z_window.current_index_line.value(), 105.0)
        self.assertTrue(z_window.current_value_text.isVisible())
        self.assertEqual(
            z_window.current_value_text.textItem.toPlainText(),
            "105",
        )
        z_window.autoscale()
        _x_range, y_range = z_window.plot_widget.getViewBox().viewRange()
        self.assertLess(float(y_range[1] - y_range[0]), 5.0)

    def test_dragging_z_profile_marker_changes_source_layer(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 8, 9), dtype=np.float64),
                name="z-marker-drag",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        z_window.set_z_display_scale(
            start=100.0,
            step=2.5,
            end=107.5,
            calculated="end",
        )

        self.assertTrue(z_window.current_index_line.movable)
        z_window.current_index_line.setPos(106.8)
        z_window._current_marker_dragged(z_window.current_index_line)
        z_window._current_marker_drag_finished(z_window.current_index_line)
        self.app.processEvents()

        self.assertEqual(display.current_index, 3)
        self.assertEqual(display.slider.value(), 3)
        self.assertAlmostEqual(z_window.current_index_line.value(), 107.5)
        self.assertEqual(
            z_window.current_value_text.textItem.toPlainText(),
            "107.5",
        )

    def test_line_profile_can_compare_dataset_and_restore_parameters(self) -> None:
        data = np.zeros((2, 12, 14), dtype=np.float64)
        compare = np.broadcast_to(
            np.arange(14, dtype=np.float64),
            (2, 12, 14),
        ).copy()
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-source")
        )
        compare_id = self.window.add_stack_to_experiment(
            ImageStack(compare, name="line-compare")
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.line_profile_width = 3

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        profile_window.edit_compare_path.setText(
            self.window.experiment.item_path(compare_id)
        )
        profile_window.chk_compare_profile.setChecked(True)

        self.assertGreater(profile_window._comparison_y.size, 0)
        self.assertAlmostEqual(profile_window._comparison_y[0], 2.0)
        self.assertAlmostEqual(profile_window._comparison_y[-1], 10.0)
        profile_window.btn_save_parameters.click()
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(4.0, 1.0),
        )
        self.window.line_profile_width = 1
        profile_window.btn_restore_parameters.click()

        start, end = display.viewer.get_line_profile_points()
        np.testing.assert_allclose(start, (2.0, 3.0))
        np.testing.assert_allclose(end, (10.0, 3.0))
        self.assertEqual(self.window.line_profile_width, 3)

    def test_save_line_profile_uses_current_folder_and_unique_name(self) -> None:
        folder = self.window.experiment.create_folder("Profiles")
        self.window.set_current_data_folder(folder.folder_id)
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 12 * 14, dtype=np.float64).reshape(
                    2, 12, 14
                ),
                name="source",
                source_path="/source/run",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.line_profile_width = 5
        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        self.assertEqual(
            profile_window.plot_widget.backgroundBrush().color().name(),
            "#ffffff",
        )
        self.assertEqual(
            profile_window.curve.opts["pen"].color().name(),
            "#000000",
        )

        self.assertEqual(profile_window.btn_save_profile.text(), "Save")
        self.assertFalse(hasattr(profile_window, "btn_export_txt"))
        self.assertFalse(hasattr(profile_window, "btn_export_png"))
        profile_window.btn_save_profile.click()
        profile_window.btn_save_profile.click()
        self.assertEqual(
            profile_window.curve.opts["pen"].color().name(),
            "#000000",
        )

        saved = [
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "line profile"
        ]
        self.assertEqual(
            [item.name for item in saved],
            ["source_lprof", "source_lprof_0"],
        )
        metadata = get_analysis_metadata(saved[0])
        second_metadata = get_analysis_metadata(saved[1])
        self.assertEqual(metadata["analysis_type"], "line_profile")
        self.assertEqual(metadata["schema_version"], 2)
        self.assertEqual(metadata["source"]["item_id"], source_id)
        self.assertEqual(
            metadata["source"],
            {
                "item_id": source_id,
                "name": "source",
                "data_browser_path": "root/Profiles/source",
                "system_path": "/source/run",
            },
        )
        self.assertEqual(metadata["geometry"]["type"], "line_roi")
        self.assertEqual(metadata["geometry"]["width_px"], 5)
        self.assertEqual(metadata["parameters"]["frame_index"], 0)
        self.assertNotEqual(
            metadata["annotation"]["color"],
            second_metadata["annotation"]["color"],
        )
        self.assertEqual(
            metadata["annotation"]["label"],
            "source_lprof",
        )
        self.assertEqual(
            second_metadata["annotation"]["label"],
            "source_lprof_0",
        )
        self.assertEqual(len(_profile_marks(display)), 2)
        self.window.display_experiment_item(source_id)
        redisplayed = next(
            window
            for window in self.window._stack_displays_for_item(source_id)
            if window is not display
        )
        self.assertEqual(len(_profile_marks(redisplayed)), 2)
        redisplayed.close()
        self.app.processEvents()
        self.window.show_saved_profiles_overview(source_id)
        overview = self.window.saved_profile_overview_windows[source_id]
        overview_curves = overview.curve_plots["line_profile"].listDataItems()
        self.assertEqual(len(overview_curves), 2)
        self.assertEqual(
            [curve.opts["pen"].color().name() for curve in overview_curves],
            [
                metadata["annotation"]["color"],
                second_metadata["annotation"]["color"],
            ],
        )
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            2,
        )
        self.assertIsNone(saved[0].stack)
        self.assertEqual(saved[0].profile.dims, ("distance",))
        np.testing.assert_allclose(
            saved[0].profile.values,
            profile_window._y,
        )
        browser_item = self.window.workspace._browser_items[
            saved[0].item_id
        ]
        self.assertEqual(browser_item.text(1), f"{saved[0].profile.size} points")

        self.window.display_experiment_item(saved[0].item_id)

        viewer = self.window.saved_profile_windows[saved[0].item_id]
        self.assertIsInstance(viewer, SavedProfileWindow)
        self.assertFalse(hasattr(viewer, "btn_save_profile"))
        self.assertFalse(hasattr(viewer, "spin_profile_width"))
        self.assertEqual(
            viewer.plot_widget.backgroundBrush().color().name(),
            "#ffffff",
        )
        self.assertEqual(
            viewer.curve.opts["pen"].color().name(),
            metadata["annotation"]["color"],
        )
        self.assertTrue(viewer.chk_show_source.isChecked())
        self.assertIn(saved[0].item_id, _profile_marks(display))
        viewer.chk_show_source.setChecked(False)
        self.assertNotIn(saved[0].item_id, _profile_marks(display))
        viewer.chk_show_source.setChecked(True)
        self.assertIn(saved[0].item_id, _profile_marks(display))
        np.testing.assert_allclose(
            viewer._x,
            saved[0].profile.coords["distance"].values,
        )
        np.testing.assert_allclose(
            viewer._y,
            saved[0].profile.values,
        )
        static_profile = viewer._y.copy()
        display.slider.setValue(1)
        self.app.processEvents()
        np.testing.assert_allclose(viewer._y, static_profile)

        self.window._set_1d_operations_target(viewer)
        saved_operations = self.window.one_d_operations.operations_bar
        self.assertTrue(saved_operations.isEnabled())
        self.assertTrue(saved_operations.btn_remove_profile.isHidden())
        viewer.close()
        self.app.processEvents()
        self.assertIsNone(self.window._one_d_operations_target)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.isEnabled()
        )

        selector = overview.operation_selectors["line_profile"]
        self.assertEqual(selector.count(), 2)
        selector.setCurrentIndex(1)
        operation_x, operation_y, operation_extras = (
            overview._operation_profile_data("line_profile")
        )
        np.testing.assert_allclose(operation_y, saved[1].profile.values)
        self.assertEqual(operation_extras[0][0], saved[0].name)

        self.window._set_1d_operations_target(overview)
        operations = self.window.one_d_operations.operations_bar
        self.assertEqual(operations.btn_operations.text(), "Operations")
        self.assertTrue(operations.isEnabled())
        self.assertTrue(operations.btn_remove_profile.isHidden())
        self.window._save_1d_profile_operation(
            overview,
            "line",
            operation_x,
            2.0 * operation_y,
            "double",
            {"operation": "expression", "expression": "2*w1"},
        )
        derived = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name.startswith(f"{saved[1].name}_double")
        )
        np.testing.assert_allclose(derived.profile.values, 2.0 * operation_y)
        derived_metadata = get_analysis_metadata(derived)
        self.assertEqual(
            derived_metadata["parameters"]["profile_operation"][
                "input_profiles"
            ][0]["item_id"],
            saved[1].item_id,
        )

    def test_line_operation_result_is_saved_with_provenance(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="operation-source",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(7.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        expected = profile_window._y / np.max(profile_window._y)

        profile_window.operation_result_requested.emit(
            profile_window._x.copy(),
            expected,
            "norm_max",
            {
                "operation": "normalize",
                "statistic": "max",
                "region": [float(profile_window._x[0]), float(profile_window._x[-1])],
                "reference_value": float(np.max(profile_window._y)),
            },
        )

        saved = [
            item
            for item in self.window.experiment.items()
            if item.name.startswith("operation-source_norm_max_lprof")
        ]
        self.assertEqual(len(saved), 1)
        np.testing.assert_allclose(saved[0].profile.values, expected)
        metadata = get_analysis_metadata(saved[0])
        self.assertEqual(
            metadata["parameters"]["profile_operation"]["statistic"],
            "max",
        )
        saved_viewer = self.window.saved_profile_windows.get(
            saved[0].item_id
        )
        if saved_viewer is not None:
            saved_viewer.close()
            self.app.processEvents()
        self.window._set_1d_operations_target(profile_window)
        self.window._add_dropped_profiles(
            profile_window,
            [saved[0].item_id],
        )
        self.assertEqual(len(profile_window._dropped_profiles), 1)
        self.assertIs(self.window._one_d_operations_target, profile_window)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.btn_remove_profile.isHidden()
        )
        self.assertEqual(
            profile_window._dropped_profiles[0]["name"],
            saved[0].name,
        )
        profile_window.close()
        self.app.processEvents()
        self.assertIsNone(self.window._one_d_operations_target)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.isEnabled()
        )

    def test_save_z_and_plane_profiles_preserves_geometry_in_hdf5(self) -> None:
        folder = self.window.experiment.create_folder("Analysis")
        self.window.set_current_data_folder(folder.folder_id)
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float64).reshape(
                    3, 12, 14
                ),
                name="scan",
                source_path="/source/scan.dat",
            ).with_linear_axis_ranges(
                x_range=(0.0, 13.0),
                y_range=(0.0, 11.0),
                z_range=(100.0, 120.0),
                axis_units={"x": "um", "y": "um", "z": "eV"},
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)

        display.show_roi(True)
        display.viewer.set_roi(2.0, 3.0, 5.0, 4.0)
        source_item = self.window.experiment.get(source_id)
        expected_roi_px = source_item.stack.physical_roi_to_pixel(
            (2.0, 3.0, 5.0, 4.0)
        )
        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.assertFalse(hasattr(z_window, "btn_export_txt"))
        self.assertFalse(hasattr(z_window, "btn_export_png"))
        z_window.btn_save_profile.click()

        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 7.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        # The plane profile uses its own width box.
        plane_window.spin_profile_width.setValue(3)
        self.app.processEvents()
        self.assertFalse(hasattr(plane_window, "btn_export_txt"))
        self.assertFalse(hasattr(plane_window, "btn_export_png"))
        plane_window.btn_save_profile.click()

        saved = self.window.experiment.items(folder.folder_id)
        z_item = next(item for item in saved if item.kind == "z profile")
        plane_item = next(
            item for item in saved if item.kind == "plane profile"
        )
        self.assertEqual(z_item.name, "scan_zprof")
        self.assertEqual(plane_item.name, "scan_pprof")
        self.assertEqual(
            get_analysis_metadata(z_item)["geometry"]["physical"],
            (2.0, 3.0, 5.0, 4.0),
        )
        self.assertNotEqual(
            get_analysis_metadata(z_item)["annotation"]["color"],
            get_analysis_metadata(plane_item)["annotation"]["color"],
        )
        self.assertEqual(
            plane_window.current_index_line.pen.color().name(),
            "#000000",
        )
        self.assertEqual(len(_profile_marks(display)), 2)
        self.window.display_experiment_item(source_id)
        redisplayed = next(
            window
            for window in self.window._stack_displays_for_item(source_id)
            if window is not display
        )
        self.assertEqual(len(_profile_marks(redisplayed)), 2)
        redisplayed.close()
        self.app.processEvents()
        self.window.show_saved_profiles_overview(source_id)
        overview = self.window.saved_profile_overview_windows[source_id]
        z_curves = overview.curve_plots["z_profile"].listDataItems()
        self.assertEqual(len(z_curves), 1)
        self.assertEqual(
            z_curves[0].opts["pen"].color().name(),
            get_analysis_metadata(z_item)["annotation"]["color"],
        )
        self.assertEqual(
            [item.item_id for item in overview.plane_items],
            [plane_item.item_id],
        )
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            2,
        )
        self.assertEqual(
            get_analysis_metadata(plane_item)["geometry"]["width_px"],
            3,
        )
        self.assertIsNone(z_item.stack)
        self.assertEqual(z_item.profile.dims, ("z",))
        self.assertEqual(plane_item.stack.n_images, 1)
        self.assertEqual(
            plane_item.stack.shape2d,
            plane_window._slice_image.shape,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))

        restored_z = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "z profile"
        )
        restored_plane = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "plane profile"
        )
        z_metadata = get_analysis_metadata(restored_z)
        plane_metadata = get_analysis_metadata(restored_plane)
        self.assertEqual(
            z_metadata["geometry"]["pixel"],
            expected_roi_px,
        )
        np.testing.assert_allclose(
            plane_metadata["geometry"]["start_physical"],
            (2.0, 3.0),
        )
        self.assertEqual(
            plane_metadata["geometry"]["axis_units"]["x"],
            "um",
        )
        self.assertEqual(
            plane_metadata["source"]["data_browser_path"],
            "root/Analysis/scan",
        )
        self.assertEqual(
            plane_metadata["source"]["system_path"],
            "/source/scan.dat",
        )
        self.assertNotIn("axes", plane_metadata["source"])
        self.assertNotIn("attrs", plane_metadata["source"])
        self.assertIn("annotation", z_metadata)
        self.assertIn("annotation", plane_metadata)
        self.window.display_experiment_item(restored_z.item_id)
        viewer = self.window.saved_profile_windows[restored_z.item_id]
        self.assertIsInstance(viewer, SavedProfileWindow)
        self.assertFalse(hasattr(viewer, "btn_save_profile"))
        self.assertFalse(hasattr(viewer, "current_index_line"))
        self.assertEqual(
            viewer.curve.opts["pen"].color().name(),
            z_metadata["annotation"]["color"],
        )
        np.testing.assert_allclose(viewer._y, restored_z.profile.values)
        self.window.display_experiment_item(restored_plane.item_id)
        plane_display = self.window.stack_display_windows[
            restored_plane.item_id
        ]
        self.assertTrue(plane_display.btn_show_acquisition.isVisible())
        plane_display.btn_show_acquisition.click()
        source_display = self.window.stack_display_windows[
            plane_metadata["source"]["item_id"]
        ]
        self.assertIn(restored_plane.item_id, _profile_marks(source_display))

    def test_profile_widths_are_per_window_and_not_defaults(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="widths")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(QPointF(2.0, 3.0), QPointF(10.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        line_window = self.window.line_profile_window
        line_window.spin_profile_width.setValue(6)
        self.app.processEvents()
        self.assertEqual(self.window.line_profile_width, 6)

        # A new plane profile starts at 1 px, not at the line-profile width.
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        self.assertEqual(plane_window.spin_profile_width.value(), 1)
        plane_window.spin_profile_width.setValue(4)
        self.app.processEvents()
        # ...and changing it leaves the line profile alone.
        self.assertEqual(line_window.spin_profile_width.value(), 6)
        self.assertEqual(self.window.line_profile_width, 6)

    def test_line_slice_window_controls_averaging_width(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slice-width")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        slice_window = self.window.line_slice_window
        slice_window.setGeometry(35, 80, 640, 420)
        self.app.processEvents()
        original_geometry = QRect(slice_window.geometry())
        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            slice_window.spin_profile_width.setValue(5)
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(slice_window.geometry(), original_geometry)

        item = self.window.experiment.get(item_id)
        start_xy, end_xy = slice_window._line_points
        start_px, end_px = item.stack.physical_line_to_pixel(
            start_xy,
            end_xy,
        )
        _, expected = line_slice_from_stack(
            data,
            start_px,
            end_px,
            width_px=5,
        )
        self.assertEqual(slice_window.spin_profile_width.value(), 5)
        self.assertEqual(slice_window._profile_width, 5)
        # The plane-profile width is not shared with the line profile.
        self.assertEqual(self.window.line_profile_width, 1)
        self.assertEqual(display.viewer.line_profile_width_px, 5)
        np.testing.assert_allclose(slice_window._slice_image, expected)

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            slice_window.btn_reverse_line.click()
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(slice_window.geometry(), original_geometry)
        reversed_start_xy, reversed_end_xy = slice_window._line_points
        reversed_start_px, reversed_end_px = item.stack.physical_line_to_pixel(
            reversed_start_xy,
            reversed_end_xy,
        )
        _, expected_reversed = line_slice_from_stack(
            data,
            reversed_start_px,
            reversed_end_px,
            width_px=5,
        )
        np.testing.assert_allclose(reversed_start_xy, end_xy)
        np.testing.assert_allclose(reversed_end_xy, start_xy)
        np.testing.assert_allclose(slice_window._slice_image, expected_reversed)

    def test_line_slice_window_has_image_controls_and_histogram_shortcut(
        self,
    ) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slice-controls")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        slice_window = self.window.line_slice_window
        self.assertEqual(slice_window.btn_auto_contrast.text(), "Auto")
        self.assertEqual(slice_window.btn_hist_mean_sigma.text(), "µ±3σ")
        for button in (slice_window.btn_auto_contrast, slice_window.btn_hist_mean_sigma):
            self.assertIs(button.parentWidget(), slice_window.histogram_row)
        self.assertTrue(slice_window.histogram_row.isHidden())
        self.assertEqual(slice_window.btn_hist.text(), "Hist")
        self.assertFalse(hasattr(slice_window, "btn_save_display"))
        self.assertEqual(slice_window.btn_copy_display.text(), "Copy")
        self.assertEqual(slice_window.btn_save_profile.text(), "Save")
        self.assertEqual(slice_window.lbl_profile_width.text(), "Width")
        self.assertFalse(slice_window.btn_hist.isChecked())
        self.assertEqual(slice_window.chk_lock_levels.text(), "Lock")
        self.assertTrue(slice_window.chk_lock_levels.isHidden())
        self.assertFalse(display.btn_hist.isChecked())

        slice_window.show()
        slice_window.raise_()
        slice_window.activateWindow()
        slice_window.graphics.viewport().setFocus()
        self.app.processEvents()
        QTest.keyClick(slice_window.graphics.viewport(), Qt.Key.Key_R)
        self.app.processEvents()

        self.assertTrue(slice_window.btn_hist.isChecked())
        self.assertTrue(slice_window.hist.isVisible())
        self.assertFalse(slice_window.chk_lock_levels.isHidden())
        self.assertTrue(slice_window.lbl_hist_low.isVisible())
        self.assertTrue(slice_window.edit_hist_low.isVisible())
        self.assertIn("sub", slice_window.lbl_hist_low.text())
        self.assertFalse(display.btn_hist.isChecked())

        visible = slice_window.update_histogram_from_visible_image()
        slice_window.btn_hist_mean_sigma.click()
        finite = visible[np.isfinite(visible)]
        mean = float(np.mean(finite))
        sigma = float(np.std(finite))
        np.testing.assert_allclose(
            slice_window.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )

        self.assertTrue(slice_window.copy_displayed_image_to_clipboard())
        self.assertFalse(QApplication.clipboard().image().isNull())

    def test_line_profile_can_use_plane_profile_window_as_source(self) -> None:
        data = np.arange(4 * 8 * 10, dtype=np.float64).reshape(4, 8, 10)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="plane-line-source").with_linear_axis_ranges(
                x_range=(0.0, 9.0),
                y_range=(0.0, 7.0),
                z_range=(40.0, 43.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(8.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.show()
        plane_window.raise_()
        plane_window.activateWindow()
        plane_window.graphics.viewport().setFocus()
        self.app.processEvents()

        self.window.launch_line_profile_shortcut()
        self.assertTrue(plane_window._line_draw_mode)
        profile_window = self.window.line_profile_window
        plane_window._set_line_roi_points(
            QPointF(
                float(plane_window._distance[1]),
                float(plane_window._z_values[0]),
            ),
            QPointF(
                float(plane_window._distance[-2]),
                float(plane_window._z_values[-1]),
            ),
        )
        plane_window.set_line_profile_defined(True)
        with patch.object(profile_window, "raise_") as graph_raise:
            plane_window._emit_line_profile_finished()
            graph_raise.assert_not_called()
        self.app.processEvents()

        self.assertIs(
            self.window._display_for_profile_window(profile_window),
            plane_window,
        )
        profile_window.move(25, 91)
        profile_window.resize(620, 430)
        self.app.processEvents()
        original_geometry = QRect(profile_window.geometry())
        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(profile_window, "raise_") as graph_raise,
            patch.object(plane_window, "raise_") as plane_raise,
            patch.object(plane_window, "activateWindow") as plane_activate,
        ):
            profile_window.spin_profile_width.setValue(3)
            self.app.processEvents()
            graph_raise.assert_not_called()
            plane_raise.assert_not_called()
            plane_activate.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(profile_window, "raise_") as graph_raise,
            patch.object(plane_window, "raise_") as plane_raise,
            patch.object(plane_window, "activateWindow") as plane_activate,
        ):
            profile_window.btn_reverse_line.click()
            self.app.processEvents()
            graph_raise.assert_not_called()
            plane_raise.assert_not_called()
            plane_activate.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        plane_item = self.window._plane_profile_item_for_window(plane_window)
        expected = sample_line_profile_from_surface(
            plane_item.stack,
            plane_window,
            width_px=self.window.line_profile_width,
        )
        np.testing.assert_allclose(profile_window._x, expected.distance)
        np.testing.assert_allclose(profile_window._y, expected.profile)
        self.assertEqual(
            profile_window._analysis_metadata["source"]["item_id"],
            plane_window.item_id,
        )

    def test_closing_plane_profile_clears_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="plane-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.window.line_slice_window.close()
        self.app.processEvents()

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_minimizing_plane_profile_keeps_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="plane-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_slice()
        profile = self.window.line_slice_window

        profile.showMinimized()
        self.app.processEvents()
        profile.showNormal()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        profile.close()
        self.app.processEvents()
        self.assertFalse(display.viewer.has_line_profile_roi())

    def test_line_shared_by_line_and_plane_profiles_stays_until_both_close(
        self,
    ) -> None:
        # The line and plane profiles of an image draw from one line:
        # closing one of them removed it under the other.
        for first in ("line", "plane"):
            with self.subTest(closing_first=first):
                item_id = self.window.add_stack_to_experiment(
                    ImageStack(np.zeros((3, 12, 14)), name=f"shared-{first}")
                )
                self.window.display_experiment_item(item_id)
                display = self.window.stack_display_windows[item_id]
                self.window._set_active_window(item_id)
                display.viewer._set_line_roi_points(
                    QPointF(2.0, 3.0),
                    QPointF(10.0, 3.0),
                )
                display.viewer.set_line_profile_defined(True)
                display.viewer.line_roi.show()
                display.viewer._update_line_profile_band()
                self.window.plot_line_profile()
                self.window.plot_line_slice()
                windows = {
                    "line": self.window.line_profile_window,
                    "plane": self.window.line_slice_window,
                }
                other = windows["plane" if first == "line" else "line"]

                windows[first].close()
                self.app.processEvents()
                self.assertTrue(other.isVisible())
                self.assertTrue(display.viewer.has_line_profile_roi())
                self.assertTrue(self.window.processing.chk_line_roi.isChecked())

                other.close()
                self.app.processEvents()
                self.assertFalse(display.viewer.has_line_profile_roi())
                self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_closing_xps_profile_of_a_closed_image_keeps_other_markers(
        self,
    ) -> None:
        # Its image closed, an XPS profile window cleared the XPS markers
        # of the image in front instead.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="xps-front")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer.show_xps_scale_markers()
        self.assertEqual(len(display.viewer._xps_marker_targets), 2)
        orphan = SimpleNamespace(
            _source_display_item_id="closed-image",
            _source_display_id="closed-image",
        )

        self.window._clear_xps_profile_overlay(orphan)

        self.assertEqual(len(display.viewer._xps_marker_targets), 2)

    def test_line_roi_checkbox_starts_and_hides_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="line-roi")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.processing.chk_line_roi.setChecked(True)
        self.assertTrue(display.viewer._line_draw_mode)

        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.processing.chk_line_roi.setChecked(False)

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())

    def test_draw_button_line_starts_a_replacement_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 10, 10)), name="draw-line")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()

        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(2.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.processing.btn_draw_line.click()

        self.assertTrue(display.viewer._line_draw_mode)
        self.assertFalse(display.viewer.line_roi.isVisible())
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())
        self.assertIn(
            "background-color",
            self.window.processing.btn_draw_line.styleSheet(),
        )

        def viewport_point(x: float, y: float):
            scene = display.viewer.plot.vb.mapViewToScene(QPointF(x, y))
            return display.viewer.mapFromScene(scene)

        start = viewport_point(2.0, 2.0)
        end = viewport_point(8.0, 6.0)
        QTest.mousePress(
            display.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            start,
        )
        QTest.mouseMove(display.viewer.viewport(), end, delay=20)
        QTest.mouseRelease(
            display.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            end,
        )
        self.app.processEvents()
        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.has_line_profile_roi())

    def test_ellipse_and_point_selections_create_z_profiles(self) -> None:
        data = np.arange(2 * 10 * 10, dtype=np.float64).reshape(2, 10, 10)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="draw-area")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()

        display.viewer.start_drawing("ellipse")
        display.viewer._set_area_selection_from_points(
            "ellipse",
            QPointF(2.0, 2.0),
            QPointF(7.0, 7.0),
        )
        display.viewer._selection_type = "ellipse"
        ellipse_mask = display.viewer.selection_mask()
        self.assertGreater(np.count_nonzero(ellipse_mask), 0)
        self.assertLess(np.count_nonzero(ellipse_mask), 36)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, ellipse_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("point")
        display.viewer.point_selection.setPos(4.0, 5.0)
        display.viewer.point_selection.show()
        display.viewer._selection_type = "point"
        point_mask = display.viewer.selection_mask()
        self.assertEqual(np.count_nonzero(point_mask), 1)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, point_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("polygon")
        display.viewer._polygon_points = [
            QPointF(1.0, 1.0),
            QPointF(8.0, 1.0),
            QPointF(4.0, 8.0),
        ]
        display.viewer._finish_polygon_selection()
        polygon_mask = display.viewer.selection_mask()
        self.assertEqual(display.viewer.active_selection_type(), "polygon")
        self.assertGreater(np.count_nonzero(polygon_mask), 1)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, polygon_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("circle")
        display.viewer._set_area_selection_from_points(
            "circle",
            QPointF(2.0, 2.0),
            QPointF(7.0, 5.0),
        )
        display.viewer._selection_type = "circle"
        circle_geometry = display.viewer.selection_geometry()
        self.assertEqual(circle_geometry["type"], "circle")
        self.assertAlmostEqual(
            circle_geometry["bounds"][2],
            circle_geometry["bounds"][3],
        )
        circle_mask = display.viewer.selection_mask()
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, circle_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        saved_profiles = [
            item
            for item in self.window.experiment.items()
            if item.kind == "z profile"
        ]
        self.assertEqual(
            {
                get_analysis_metadata(item)["geometry"]["type"]
                for item in saved_profiles
            },
            {"ellipse", "point", "polygon", "circle"},
        )
        self.assertEqual(len(_profile_marks(display)), 4)
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            4,
        )

    def test_drift_use_roi_creates_and_removes_active_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertFalse(display.viewer.has_roi())
        self.window.processing.chk_alignment_roi.setChecked(True)
        self.assertTrue(display.viewer.has_roi())
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())

        self.window.processing.chk_alignment_roi.setChecked(False)
        self.assertFalse(display.viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())

    def test_drift_use_roi_defaults_to_active_existing_roi(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi-second")
        )
        self.window.display_experiment_item(first_id)
        first_display = self.window.stack_display_windows[first_id]
        first_display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        first_display.viewer.show_roi(True)

        self.window._set_active_window(first_id)
        self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())

        self.window.display_experiment_item(second_id)
        second_display = self.window.stack_display_windows[second_id]
        self.assertFalse(second_display.viewer.has_roi())
        self.window._set_active_window(second_id)
        self.assertFalse(self.window.processing.chk_alignment_roi.isChecked())
        self.assertFalse(second_display.viewer.has_roi())

    def test_drift_tab_splits_automatic_and_manual_sections(self) -> None:
        titles = {
            group.title()
            for group in self.window.processing.findChildren(QGroupBox)
        }
        self.assertIn("Automatic drift correction", titles)
        self.assertIn("Manual drift correction", titles)
        self.assertIn("Backup recovery", titles)
        self.assertIn("Stacks", titles)
        self.assertIn("Stack/image operations", titles)
        self.assertIn("Unpack", titles)
        self.assertIn("Dichroism Calculation", titles)
        self.assertIn("Stack sampling XMC(L)D", titles)
        self.assertIn("Domains", titles)
        self.assertEqual(
            self.window.processing.btn_interactive_xmcd.text(),
            "iXMC(L)D",
        )
        self.assertEqual(
            self.window.processing.btn_xmcd_combinations.text(),
            "Combinations",
        )
        self.assertEqual(
            self.window.processing.btn_image_calculation.text(),
            "Calculate",
        )
        self.assertEqual(
            self.window.processing.btn_interactive_image_calculation.text(),
            "Interactive",
        )
        self.assertEqual(
            self.window.processing.btn_domain_segmentation.text(),
            "Segment",
        )
        self.assertEqual(
            self.window.processing.btn_domain_polar_plot.text(),
            "Polar plot",
        )
        for button in (
            self.window.processing.btn_calculate_xmcd,
            self.window.processing.btn_interactive_xmcd,
            self.window.processing.btn_xmcd_combinations,
            self.window.processing.btn_toggle_comb_metadata,
            self.window.processing.btn_split_stack_xmcd,
            self.window.processing.btn_random_sample_xmcd,
            self.window.processing.btn_domain_segmentation,
            self.window.processing.btn_domain_polar_plot,
            self.window.processing.btn_fit_xmld,
            self.window.processing.btn_inspect_xmld,
        ):
            self.assertEqual(button.maximumHeight(), 32)
            self.assertGreater(button.maximumWidth(), 10000)
        self.assertEqual(
            self.window.processing.btn_restore.text(),
            "Restore from backup",
        )
        self.assertEqual(
            self.window.processing.btn_operations_restore.text(),
            "Restore from backup",
        )
        self.assertEqual(
            widget_role(self.window.processing.btn_average_delete_stack),
            "danger",
        )
        self.assertEqual(
            self.window.processing.btn_bin_image.text(),
            "Binning",
        )
        self.assertEqual(
            self.window.processing.btn_resample_image.text(),
            "Resampling",
        )
        self.assertEqual(widget_role(self.window.processing.chk_cumulative_alignment), "heading")
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Linear drift",
        )
        self.assertTrue(
            self.window.processing.chk_manual_subpixel.isChecked()
        )
        drift_page, _title = self.window.processing.tab_pages["drift"]
        drift_tab_index = self.window.processing.tabs.indexOf(drift_page)
        self.assertIn(
            "With Use ROI enabled",
            self.window.processing.tabs.tabToolTip(drift_tab_index),
        )
        self.assertIn(
            "Manual mode",
            self.window.processing.tabs.tabToolTip(drift_tab_index),
        )
        visible_help_texts = [
            label.text()
            for label in self.window.processing.findChildren(QLabel)
            if label.isVisible()
        ]
        self.assertFalse(
            any("With Use ROI enabled" in text for text in visible_help_texts)
        )
        self.assertFalse(
            any("Enable manual mode" in text for text in visible_help_texts)
        )
        self.assertLessEqual(
            self.window.processing.btn_align.maximumHeight(),
            32,
        )

    def test_alignment_defaults_to_correlation_for_new_experiment(self) -> None:
        settings = app_settings()
        settings.setValue(
            ALIGNMENT_SETTINGS_KEY,
            json.dumps(
                {
                    "method": "phase_correlation",
                    "reference_mode": "frame_to_frame_cumulative",
                    "upsample_factor": 17,
                    "workers": 2,
                    "auto_roi_count": 7,
                    "allow_rotation": True,
                    "allow_scale": True,
                    "allow_skew": True,
                    "save_metadata": False,
                    "manual_subpixel": False,
                    "global_drift_scope": "image",
                },
                sort_keys=True,
            ),
        )

        restored = MainWindow()
        restored._suppress_close_save_prompt = True
        try:
            self.assertTrue(restored.processing.radio_correlation.isChecked())
            self.assertFalse(
                restored.processing.chk_cumulative_alignment.isChecked()
            )
            self.assertNotEqual(restored.processing.spin_upsample.value(), 17)
        finally:
            dispose(restored)

    def test_alignment_options_are_restored_from_experiment(self) -> None:
        self.window.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = {
            "method": "phase_correlation",
            "reference_mode": "frame_to_frame_cumulative",
            "upsample_factor": 17,
            "workers": 2,
            "auto_roi_count": 7,
            "allow_rotation": True,
            "allow_scale": True,
            "allow_skew": True,
            "save_metadata": False,
            "manual_subpixel": False,
            "global_drift_scope": "image",
        }

        self.window._restore_alignment_settings(from_experiment=True)

        self.assertTrue(self.window.processing.radio_phase.isChecked())
        self.assertTrue(
            self.window.processing.chk_cumulative_alignment.isChecked()
        )
        self.assertEqual(self.window.processing.spin_upsample.value(), 17)
        self.assertEqual(self.window.processing.spin_workers.value(), 2)
        self.assertEqual(
            self.window.processing.spin_auto_roi_count.value(),
            7,
        )
        self.assertTrue(self.window.processing.chk_allow_rotation.isChecked())
        self.assertTrue(self.window.processing.chk_allow_scale.isChecked())
        self.assertTrue(self.window.processing.chk_allow_skew.isChecked())
        self.assertFalse(
            self.window.processing.chk_save_drift_metadata.isChecked()
        )
        self.assertFalse(
            self.window.processing.chk_manual_subpixel.isChecked()
        )
        self.assertEqual(self.window.processing.global_drift_scope(), "image")

    def test_alignment_options_are_saved_to_experiment_metadata(self) -> None:
        self.window.processing.radio_phase.setChecked(True)
        self.window.processing.spin_upsample.setValue(17)

        payload = self.window.experiment.metadata[
            ALIGNMENT_EXPERIMENT_METADATA_KEY
        ]

        self.assertEqual(payload["method"], "phase_correlation")
        self.assertEqual(payload["upsample_factor"], 17)

    def test_domain_polar_plot_uses_prompted_equal_shape_datasets(self) -> None:
        angles = np.arange(20, dtype=float).reshape(1, 4, 5)
        radii = np.linspace(1.0, 2.0, 20).reshape(1, 4, 5)
        angle_id = self.window.add_stack_to_experiment(
            ImageStack(angles, name="angle-map")
        )
        radius_id = self.window.add_stack_to_experiment(
            ImageStack(radii, name="radius-map")
        )
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = {
            "angle_item_id": angle_id,
            "radius_item_id": radius_id,
            "periodicity": 180,
            "angle_unit": "degrees",
            "direction": "ccw",
            "zero_location": "E",
            "bins": 180,
            "bin_width_degrees": 1.0,
            "statistic": "mean",
            "smoothing": 1,
            "absolute_radius": True,
            "normalize": False,
            "fill": True,
            "show_points": False,
            "color": "#1565c0",
            "title": "Domain polar plot",
        }
        with patch("pyathina.app.DomainPolarDialog", return_value=dialog):
            self.window.make_domain_polar_plot()

        self.assertEqual(len(self.window.domain_polar_windows), 1)
        polar_window = self.window.domain_polar_windows[0]
        self.assertEqual(polar_window.settings["periodicity"], 180)
        self.assertEqual(polar_window.profile.base_theta_degrees.size, 180)

    def test_manual_subpixel_mode_controls_shift_rounding(self) -> None:
        self.assertTrue(
            self.window.processing.manual_subpixel_enabled()
        )
        np.testing.assert_allclose(
            self.window._manual_shift_yx(
                reference_pixel=(2.0, 3.0),
                selected_pixel=(3.25, 4.5),
            ),
            (-1.5, -1.25),
        )

        self.window.processing.chk_manual_subpixel.setChecked(False)
        self.assertFalse(
            self.window.processing.manual_subpixel_enabled()
        )
        np.testing.assert_allclose(
            self.window._manual_shift_yx(
                reference_pixel=(2.0, 3.0),
                selected_pixel=(3.25, 4.5),
            ),
            (-2.0, -1.0),
        )

    def test_manual_anchor_and_current_image_drift(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="manual")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.processing.btn_manual_drift.click()
        self.assertTrue(display.viewer.vline.isVisible())
        self.assertTrue(display.viewer.crosshair_target.isVisible())
        self.assertEqual(widget_role(self.window.processing.btn_manual_drift), "on")
        display.viewer.set_crosshair_position(3.0, 4.0)
        display.viewer.vline.setPos(4.0)
        self.assertEqual(display.viewer.crosshair_target.pos().x(), 4.0)
        self.assertEqual(display.viewer.crosshair_target.pos().y(), 4.0)
        display.viewer.crosshair_target.setPos(3.0, 4.0)
        self.assertEqual(display.viewer.vline.value(), 3.0)
        self.assertEqual(display.viewer.hline.value(), 4.0)
        self.assertEqual(
            display.viewer.vline.pen.color().name(),
            "#d32f2f",
        )
        self.assertGreater(display.viewer.vline.pen.widthF(), 1.0)
        self.window.processing.btn_set_manual_anchor.click()
        self.assertTrue(display.viewer.anchor_marker.isVisible())
        self.assertEqual(widget_role(self.window.processing.btn_set_manual_anchor), "on")

        display.set_frame(1)
        display.viewer.set_crosshair_position(7.0, 8.0)
        self.window.processing.btn_drift_image.click()

        item = self.window.experiment.get(item_id)
        moved_y, moved_x = np.unravel_index(
            np.argmax(item.stack.data[1]),
            item.stack.data[1].shape,
        )
        self.assertEqual((moved_x, moved_y), (3, 4))
        np.testing.assert_array_equal(item.stack.data[0], data[0])
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, data)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "manual_drift_image")
        self.assertTrue(operation["subpixel_correction"])
        self.assertEqual(operation["shifts"][0]["layer"], 1)
        np.testing.assert_allclose(
            operation["shifts"][0]["shift_yx"],
            [-4.0, -4.0],
        )

    def test_manual_cascade_and_click_to_advance(self) -> None:
        data = np.zeros((4, 7, 9), dtype=np.float64)
        data[:, 3, 4] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="cascade")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_set_manual_anchor.click()

        display.set_frame(1)
        display.viewer.set_crosshair_position(4.0, 3.0)
        self.window.processing.btn_cascade_drift.click()
        item = self.window.experiment.get(item_id)
        self.assertEqual(int(np.argmax(item.stack.data[0])), 3 * 9 + 4)
        for layer in range(1, 4):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )

        self.window.processing.chk_click_drift.setChecked(True)
        display.set_frame(0)
        self.window._on_display_left_clicked(item_id, 4.0, 3.0)
        self.assertEqual(display.current_index, 1)
        self.assertEqual(
            int(np.argmax(item.stack.data[0])),
            3 * 9 + 2,
        )
        self.window.processing.chk_click_drift.setChecked(False)
        current = display.current_index
        self.window._on_display_left_clicked(item_id, 2.0, 3.0)
        self.assertEqual(display.current_index, current)

    def test_manual_quick_click_moves_selected_spot_to_anchor(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="quick-click-anchor")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(3.0, 4.0)
        self.window.processing.btn_set_manual_anchor.click()
        self.window.processing.chk_click_drift.setChecked(True)

        display.set_frame(1)
        self.window._on_display_left_clicked(item_id, 7.0, 8.0)

        item = self.window.experiment.get(item_id)
        moved_y, moved_x = np.unravel_index(
            np.argmax(item.stack.data[1]),
            item.stack.data[1].shape,
        )
        self.assertEqual((moved_x, moved_y), (3, 4))
        self.assertEqual(
            display.viewer.get_crosshair_position(),
            (3.0, 4.0),
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "manual_click_drift")
        np.testing.assert_allclose(
            operation["shifts"][0]["shift_yx"],
            [-4.0, -4.0],
        )

    def test_linear_manual_drift_resets_button_after_correction(self) -> None:
        data = np.zeros((3, 7, 9), dtype=np.float64)
        data[0, 3, 2] = 1.0
        data[1, 3, 3] = 1.0
        data[2, 3, 4] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="linear-manual")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)

        self.window.processing.btn_linear_drift.click()
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Set final",
        )
        self.assertEqual(
            self.window.processing.btn_linear_drift.toolTip(),
            "Set the final position/layer",
        )
        self.assertTrue(
            display.viewer.linear_reference_vline.isVisible()
        )

        display.set_frame(2)
        display.viewer.set_crosshair_position(4.0, 3.0)
        self.window.processing.btn_linear_drift.click()

        item = self.window.experiment.get(item_id)
        for layer in range(3):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Linear drift",
        )
        self.assertFalse(
            display.viewer.linear_reference_vline.isVisible()
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "linear_drift_correction",
        )

    def test_global_reference_drifts_another_whole_stack(self) -> None:
        reference_data = np.zeros((1, 7, 9), dtype=np.float64)
        reference_data[0, 3, 2] = 1.0
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(reference_data, name="global-reference")
        )
        self.window.display_experiment_item(reference_id)
        reference_display = self.window.stack_display_windows[reference_id]
        self.window._set_active_window(reference_id)
        self.window.processing.btn_manual_drift.click()
        reference_display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_save_global_reference.click()

        self.assertTrue(
            reference_display.viewer.global_reference_marker.isVisible()
        )
        self.assertTrue(
            self.window.processing.btn_show_global_reference.isChecked()
        )

        target_data = np.zeros((2, 7, 9), dtype=np.float64)
        target_data[:, 3, 5] = 1.0
        target_id = self.window.add_stack_to_experiment(
            ImageStack(target_data, name="global-target")
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)
        self.window.processing.btn_manual_drift.click()
        target_display.viewer.set_crosshair_position(5.0, 3.0)
        self.assertEqual(
            self.window.processing.global_drift_scope(),
            "stack",
        )
        self.window.processing.btn_global_reference_drift.click()

        item = self.window.experiment.get(target_id)
        for layer in range(2):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )
        self.assertIsNotNone(self.window.experiment.backup_for(target_id))
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "global_reference_drift")
        self.assertEqual(operation["scope"], "whole stack")
        self.assertEqual(
            operation["global_reference"]["source_name"],
            "global-reference",
        )

    def test_global_reference_can_drift_only_current_image(self) -> None:
        data = np.zeros((2, 7, 9), dtype=np.float64)
        data[:, 3, 5] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="global-current-image")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_save_global_reference.click()

        display.set_frame(1)
        display.viewer.set_crosshair_position(5.0, 3.0)
        scope_index = self.window.processing.cmb_global_drift_scope.findData(
            "image"
        )
        self.window.processing.cmb_global_drift_scope.setCurrentIndex(
            scope_index
        )
        self.window.processing.btn_global_reference_drift.click()

        item = self.window.experiment.get(item_id)
        self.assertEqual(int(np.argmax(item.stack.data[0])), 3 * 9 + 5)
        self.assertEqual(int(np.argmax(item.stack.data[1])), 3 * 9 + 2)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["scope"], "current image")
        self.assertEqual(operation["shifts"][0]["layer"], 1)

    def test_drift_correction_creates_backup_and_enables_restore(self) -> None:
        original = np.arange(
            2 * 12 * 14,
            dtype=np.float64,
        ).reshape(2, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="drift")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.assertFalse(self.window.processing.btn_restore.isEnabled())

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ),
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "drift_undo")
        np.testing.assert_array_equal(backup.stack.data, original)
        self.assertTrue(self.window._alignment_running)
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        fake_thread.start.assert_called_once()

        aligned = original + 100.0
        self.window._on_alignment_finished(
            aligned,
            np.zeros((2, 2), dtype=np.float64),
            np.repeat(np.eye(3)[np.newaxis, ...], 2, axis=0),
            ["translation", "translation"],
        )

        source = self.window.experiment.get(item_id)
        np.testing.assert_array_equal(source.stack.data, aligned)
        self.assertEqual(source.name, "drift")
        self.assertEqual(
            source.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["align_stack_to_reference"],
        )
        self.assertEqual(source.kind, "processed")
        saved_corrections = source.stack.data_array.attrs[
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY
        ]
        self.assertEqual(saved_corrections["reference_index"], 0)
        self.assertEqual(
            saved_corrections["reference_mode"],
            "global_reference",
        )
        self.assertEqual(saved_corrections["source_shape"], [2, 12, 14])
        self.assertEqual(
            saved_corrections["models"],
            ["translation", "translation"],
        )
        self.assertEqual(len(saved_corrections["transforms"]), 2)
        self.assertEqual(len(saved_corrections["shifts_yx"]), 2)
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "danger")

        with patch(
            "pyathina.app.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.restore_original_stack()
        question.assert_not_called()

        np.testing.assert_array_equal(source.stack.data, original)
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "neutral")
        self.window._cleanup_alignment_thread()

    def test_feature_cumulative_alignment_options_reach_worker(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="feature-cumulative")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.processing.radio_feature_registration.setChecked(True)
        self.window.processing.chk_cumulative_alignment.setChecked(True)
        self.window.processing.chk_allow_rotation.setChecked(True)
        self.window.processing.chk_allow_scale.setChecked(True)

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ) as worker_factory,
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        _args, kwargs = worker_factory.call_args
        self.assertEqual(kwargs["method"], "feature_registration")
        self.assertEqual(
            kwargs["reference_mode"],
            "frame_to_frame_cumulative",
        )
        self.assertTrue(kwargs["allow_rotation"])
        self.assertTrue(kwargs["allow_scale"])
        self.assertEqual(
            self.window._alignment_operation_details["method"],
            "feature_registration",
        )
        self.assertEqual(
            self.window._alignment_operation_details["reference_mode"],
            "frame_to_frame_cumulative",
        )
        self.window._alignment_running = False
        self.window._alignment_thread = None
        self.window._alignment_worker = None

    def test_auto_drift_selects_roi_and_reaches_worker(self) -> None:
        reference = np.zeros((96, 112), dtype=np.float32)
        reference[28:36, 44:52] = 1.0
        reference[40:48, 66:82] = 0.8
        reference[58:72, 54:64] = 0.65
        stack = np.stack([reference, reference.copy()])
        item_id = self.window.add_stack_to_experiment(
            ImageStack(stack, name="auto-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ) as worker_factory,
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment(auto_roi=True)

        _args, kwargs = worker_factory.call_args
        self.assertIsNotNone(kwargs["roi"])
        self.assertEqual(len(kwargs["roi"]), 4)
        self.assertIsNotNone(kwargs["rois"])
        self.assertGreaterEqual(len(kwargs["rois"]), 2)
        self.assertEqual(kwargs["method"], "correlation")
        self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())
        self.assertTrue(
            self.window._alignment_operation_details["auto_roi"]
        )
        self.assertGreaterEqual(
            len(self.window._alignment_operation_details["rois_pixel"]),
            2,
        )
        self.assertEqual(
            self.window._alignment_operation_details["auto_roi_details"][
                "method"
            ],
            "auto_feature_roi_v1",
        )
        fake_thread.start.assert_called_once()
        self.window._alignment_running = False
        self.window._alignment_thread = None
        self.window._alignment_worker = None

    def test_drift_metadata_can_be_disabled(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 5)), name="no-saved-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._alignment_target_id = item_id
        self.window._alignment_running = True
        self.window._alignment_operation_details = {
            "method": "phase_correlation",
            "reference_index": 0,
        }
        self.window.processing.chk_save_drift_metadata.setChecked(False)

        self.window._on_alignment_finished(
            np.ones((2, 4, 5)),
            np.zeros((2, 2)),
            np.repeat(np.eye(3)[None, :, :], 2, axis=0),
            ["translation", "translation"],
        )

        attrs = self.window.experiment.get(item_id).stack.data_array.attrs
        self.assertNotIn(SAVED_DRIFT_CORRECTIONS_METADATA_KEY, attrs)
        self.assertNotIn("alignment_transforms", attrs)

    def test_selected_saved_drift_turns_button_green_and_applies(self) -> None:
        source = ImageStack(np.zeros((2, 5, 6)), name="corrections")
        transforms = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
        transforms[1, 0, 2] = 1.0
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 1,
            "method": "image_registration",
            "reference_index": 0,
            "source_shape": [2, 5, 6],
            "shifts_yx": [[0.0, 0.0], [0.0, 1.0]],
            "transforms": transforms.tolist(),
            "models": ["translation", "euclidean"],
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_data = np.zeros((2, 5, 6), dtype=np.float64)
        target_data[:, 2, 3] = 1.0
        target_id = self.window.add_stack_to_experiment(
            ImageStack(target_data, name="target")
        )
        self.window.display_experiment_item(target_id)
        self.app.processEvents()
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()

        self.assertTrue(
            self.window.processing.btn_apply_saved_drift.isEnabled()
        )
        self.assertEqual(widget_role(self.window.processing.btn_apply_saved_drift), "on")
        expected = np.stack(
            [
                apply_warp(target_data[index], transforms[index])
                for index in range(2)
            ]
        )

        self.window.processing.btn_apply_saved_drift.click()

        target = self.window.experiment.get(target_id)
        np.testing.assert_allclose(target.stack.data, expected)
        self.assertIsNotNone(
            self.window.experiment.backup_for(target_id)
        )
        operation = target.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "apply_saved_drift_corrections",
        )
        self.assertEqual(
            operation["correction_source"]["item_id"],
            source_id,
        )

    def test_alignment_worker_count_is_bounded_by_memory(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((3, 8, 9), dtype=np.float64),
                name="memory-bounded-drift",
            )
        )
        item = self.window.experiment.get(item_id)
        current_bytes = self.window._experiment_image_storage_bytes()
        output_bytes = item.stack.data.nbytes
        frame_cost = 3 * item.stack.data[0].nbytes
        total_memory = int(
            (current_bytes + output_bytes + frame_cost + 1) / 0.75
        )

        with patch.object(
            self.window,
            "_total_physical_memory_bytes",
            return_value=total_memory,
        ):
            workers = self.window._bounded_alignment_workers(item, 8)

        self.assertEqual(workers, 1)

    def test_alignment_refuses_when_output_exceeds_memory_budget(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((2, 8, 9), dtype=np.float64),
                name="too-large-for-budget",
            )
        )
        item = self.window.experiment.get(item_id)

        with (
            patch.object(
                self.window,
                "_total_physical_memory_bytes",
                return_value=1,
            ),
            self.assertRaisesRegex(
                MemoryError,
                "too large for an in-memory correction",
            ),
        ):
            self.window._bounded_alignment_workers(item, 8)

    def test_drift_correction_reuses_existing_backup(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="repeat-drift")
        )
        self.window.display_experiment_item(item_id)
        existing = self.window.experiment.create_backup(item_id)
        self.window._set_active_window(item_id)
        fake_worker = MagicMock()
        fake_thread = MagicMock()

        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ),
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        backups = [
            item
            for item in self.window.experiment.items()
            if item.kind == "backup"
        ]
        self.assertEqual([item.item_id for item in backups], [existing.item_id])
        with patch("pyathina.app.QMessageBox.critical"):
            self.window._on_alignment_failed("test failure")
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.window._cleanup_alignment_thread()

    def test_image_window_can_shrink_horizontally(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 20, 40)), name="resizable")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        self.assertLess(display.minimumSizeHint().width(), 400)
        display.chk_tight_area.setChecked(False)
        display.resize(320, 500)
        self.app.processEvents()

        self.assertLessEqual(display.width(), 340)

    def test_image_histogram_is_hidden_and_toggled_by_hist_button(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="hist-toggle")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.btn_hist.isChecked())
        self.assertFalse(display.viewer.hist.isVisible())
        self.assertFalse(display.lbl_hist_low.isVisible())
        self.assertFalse(display.edit_hist_low.isVisible())
        self.assertFalse(display.chk_lock_levels.isVisible())
        self.assertFalse(display.lbl_hist_high.isVisible())
        self.assertFalse(display.edit_hist_high.isVisible())
        self.assertIn("sub", display.lbl_hist_low.text())
        self.assertIn("low/high", display.btn_hist.toolTip())
        self.assertEqual(widget_role(display.btn_hist), "toggle")
        visible_texts = [
            label.text()
            for label in display.findChildren(QLabel)
            if label.isVisible()
        ]
        self.assertFalse(
            any("Auto contrast and Hist" in text for text in visible_texts)
        )

        display.btn_hist.click()
        self.assertTrue(display.btn_hist.isChecked())
        self.assertTrue(display.viewer.hist.isVisible())
        self.assertTrue(display.lbl_hist_low.isVisible())
        self.assertTrue(display.edit_hist_low.isVisible())
        self.assertTrue(display.chk_lock_levels.isVisible())
        self.assertTrue(display.lbl_hist_high.isVisible())
        self.assertTrue(display.edit_hist_high.isVisible())
        self.assertEqual(widget_role(display.btn_hist), "toggle")

        display.btn_hist.click()
        self.assertFalse(display.viewer.hist.isVisible())
        self.assertFalse(display.lbl_hist_low.isVisible())
        self.assertFalse(display.edit_hist_low.isVisible())
        self.assertFalse(display.chk_lock_levels.isVisible())
        self.assertFalse(display.lbl_hist_high.isVisible())
        self.assertFalse(display.edit_hist_high.isVisible())

        display.chk_tight_area.setChecked(True)
        with patch.object(
            display,
            "_schedule_tight_area_resize",
        ) as schedule:
            display.btn_hist.click()
            self.app.processEvents()
        schedule.assert_called_with("width")

    def test_thumbnail_label_uses_compact_preview_size(self) -> None:
        label = ThumbnailLabel()
        label.show()
        label.set_preview(QPixmap(200, 100))
        self.app.processEvents()

        self.assertEqual(label.width(), 260)
        self.assertEqual(label.height(), 130)
        self.assertEqual(label.pixmap().size(), label.size())
        label.close()

    def test_last_activated_image_is_operation_target(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9)), name="second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)

        self.window._set_active_window(first_id)
        self.assertEqual(self.window.active_window_id, first_id)
        self.assertEqual(
            self.window.processing.lbl_profile_target.text(),
            "Target: first",
        )

        self.window._set_active_window(second_id)
        self.assertEqual(self.window.active_window_id, second_id)
        self.assertEqual(
            self.window.processing.lbl_drift_target.text(),
            "Target: second",
        )
        self.assertEqual(self.window.processing.spin_reference.maximum(), 2)

    def test_alignment_reference_follows_displayed_layer_until_manual_override(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="drift-reference-follow")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertEqual(self.window.processing.spin_reference.value(), 0)
        display.slider.setValue(2)
        self.assertEqual(display.current_index, 2)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)

        self.window.processing.spin_reference.setValue(1)
        display.slider.setValue(3)

        self.assertEqual(display.current_index, 3)
        self.assertEqual(self.window.processing.spin_reference.value(), 1)

    def test_alignment_reference_auto_follow_resets_for_new_target(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="manual-reference")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9)), name="auto-reference")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        self.window._set_active_window(first_id)
        first.slider.setValue(2)
        self.window.processing.spin_reference.setValue(1)
        first.slider.setValue(3)
        self.assertEqual(self.window.processing.spin_reference.value(), 1)

        self.window._set_active_window(second_id)
        self.assertEqual(self.window.processing.spin_reference.value(), 0)
        second.slider.setValue(2)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)

    def test_stack_layer_number_control_is_zero_based_and_synchronized(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((4, 8, 9)),
                name="numbered",
            ).with_linear_axis_ranges(z_range=(0.0, 0.25))
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.layer_controls.isHidden())
        # The layer slider sits under the toolbar, above the image.
        self.assertLess(
            display.layer_controls.mapTo(display, display.layer_controls.rect().topLeft()).y(),
            display.viewer.mapTo(display, display.viewer.rect().topLeft()).y(),
        )
        self.assertEqual(display.spin_layer.minimum(), 0)
        self.assertEqual(display.spin_layer.maximum(), 3)
        self.assertEqual(display.spin_layer.value(), 0)
        display.spin_layer.setValue(3)
        self.assertEqual(display.current_index, 3)
        self.assertEqual(display.slider.value(), 3)
        self.assertEqual(display.spin_layer.text(), "3/3")  # last of 4 layers
        self.assertEqual(display.lbl_layer_info.text(), "0.25")
        display.slider.setValue(1)
        self.assertEqual(display.current_index, 1)
        self.assertEqual(display.spin_layer.value(), 1)
        self.assertEqual(display.spin_layer.text(), "1/3")
        self.assertEqual(display.lbl_layer_info.text(), "0.0833333")

    def test_single_image_hides_layer_controls(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="single-image")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertTrue(display.layer_controls.isHidden())
        self.assertTrue(display.lbl_frame.isHidden())

    def test_z_profile_uses_active_display_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="profile",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 3.0, 3.0)

        self.assertEqual(
            self.window.processing.cmb_zprofile_stat.currentData(),
            "mean",
        )
        self.assertEqual(
            self.window.processing.cmb_zprofile_stat.currentText(),
            "Mean value",
        )
        self.assertEqual(
            self.window.processing.btn_z_profile.text(),
            "Plot z-profile",
        )
        self.window.processing.select_draw_mode("rectangle")
        self.assertTrue(self.window.processing.btn_draw_rectangle.isChecked())

        self.window.plot_z_profile()

        self.assertIsNotNone(self.window.z_profile_window)
        self.assertEqual(self.window.z_profile_window._y.size, 3)
        self.assertFalse(self.window.processing.btn_draw_rectangle.isChecked())
        self.assertFalse(hasattr(self.window.z_profile_window, "chk_grid"))
        self.assertFalse(hasattr(self.window.z_profile_window, "chk_symbols"))

        z_window = self.window.z_profile_window
        with (
            patch.object(z_window, "show") as show_mock,
            patch.object(z_window, "raise_") as raise_mock,
        ):
            display.viewer.set_roi(7.0, 7.0, 3.0, 3.0)
        show_mock.assert_not_called()
        raise_mock.assert_not_called()

        selected_values = np.asarray(display.stack.data)[
            :, display.viewer.selection_mask()
        ]
        expected = selected_values.mean(axis=1)
        np.testing.assert_allclose(z_window._y, expected)

    def test_z_profile_without_selection_arms_rectangle_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14), dtype=np.float32), name="z-arm")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.plot_z_profile()

        self.assertEqual(display.viewer.drawing_mode(), "rectangle")
        self.assertTrue(self.window.processing.btn_draw_rectangle.isChecked())
        self.assertEqual(
            self.window._pending_profile_after_draw.get(item_id),
            "z",
        )

    def test_plane_profile_without_line_arms_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14), dtype=np.float32), name="plane-arm")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        try:
            with patch("pyathina.app.QMessageBox.information") as information:
                self.window.plot_line_slice()
            information.assert_not_called()
            self.assertTrue(display.viewer._line_draw_mode)
            self.assertTrue(self.window.processing.btn_draw_line.isChecked())
            self.assertFalse(self.window.processing.btn_draw_rectangle.isChecked())
            self.assertEqual(
                self.window._pending_profile_after_draw.get(item_id),
                "plane",
            )
        finally:
            display.viewer.clear_drawing_selection()
            self.window.processing.select_draw_mode("", emit=False)
            self.window._pending_profile_after_draw.clear()

    def test_plane_profile_clears_draw_button_after_plotting(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-clear",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.processing.select_draw_mode("line")
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())

        self.window.plot_line_slice()

        self.assertIsNotNone(self.window.line_slice_window)
        self.assertFalse(self.window.processing.btn_draw_line.isChecked())

    def test_draw_line_button_targets_active_plane_profile_window(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-draw-target",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.clear_line_profile_roi()
        self.window._last_measurement_surface = "plane"

        self.window.processing.btn_draw_line.click()

        self.assertTrue(plane_window._line_draw_mode)
        self.assertFalse(display.viewer._line_draw_mode)
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())

    def test_line_profile_from_plane_profile_arms_plane_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-line-profile",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.clear_line_profile_roi()
        self.window._last_measurement_surface = "plane"

        self.window.plot_line_profile()

        self.assertTrue(plane_window._line_draw_mode)
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())
        self.assertEqual(
            self.window._pending_profile_after_draw.get(plane_window.item_id),
            "line",
        )


    def test_spectral_pca_opens_selected_snapshot_and_saves_new_folder(self) -> None:
        from tests.test_spectral_pca import mixture
        from pyathina.spectral_pca import fit_spectral_pca, pca_outputs

        item = self.window.experiment.add_stack(mixture())
        self.window._refresh_browser(select_id=item.item_id)
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        display.viewer.set_roi(.3, -.8, 1., .6)
        display.viewer.show_roi(True)
        original = item.stack.data.copy()
        self.window.analysis_tool_actions[0].trigger()
        self.assertEqual(len(self.window.spectral_pca_windows), 1)
        popup = self.window.spectral_pca_windows[0]
        self.assertIsNotNone(popup.mask)
        self.assertTrue(popup.mask.any())
        item.stack.data[:] = -10
        result = fit_spectral_pca(popup.source)
        outputs = pca_outputs(result, 2, source_metadata=popup.source_metadata, reconstruction=True)
        popup.save_requested.emit(item.item_id, outputs)
        popup.save_requested.emit(item.item_id, outputs)
        folders = self.window.experiment.folders(item.parent_id)
        pca_folders = [folder for folder in folders if folder.name.startswith("Mixture PCA")]
        self.assertEqual(len(pca_folders), 2)
        saved = self.window.experiment.items(pca_folders[0].folder_id)
        reconstructed = next(value for value in saved if value.name == "PCA reconstruction")
        np.testing.assert_allclose(reconstructed.stack.data, original, atol=1e-12)
        np.testing.assert_allclose(item.stack.data, -10)
        self.assertIs(self.window.stack_display_windows[item.item_id], display)
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        popup.close()
        self.app.processEvents()
        self.assertEqual(self.window.spectral_pca_windows, [])

    def test_experiment_replacement_retains_cancelling_analysis_windows(self) -> None:
        from threading import Event
        import time
        from tests.test_spectral_pca import mixture
        from pyathina.spectral_pca_window import SpectralPCAWindow

        gate = Event()
        popup = SpectralPCAWindow("source", mixture(), parent=self.window)
        popup.closed.connect(self.window._remove_spectral_pca_window)
        self.window.spectral_pca_windows.append(popup)
        popup._start_task(lambda cancelled: gate.wait(5), lambda value: None, "Working")
        try:
            with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
                self.window.create_new_experiment()
            self.assertIn(popup, self.window.spectral_pca_windows)
            self.assertTrue(popup.is_running)
            event = QCloseEvent()
            with patch("pyathina.app.QMessageBox.information"):
                self.window.closeEvent(event)
            self.assertFalse(event.isAccepted())
        finally:
            gate.set()
            deadline = time.monotonic() + 6
            while popup in self.window.spectral_pca_windows and time.monotonic() < deadline:
                QTest.qWait(10)
        self.assertNotIn(popup, self.window.spectral_pca_windows)

    def test_xml_d_blocks_experiment_replacement_while_fitting(self) -> None:
        original = self.window.experiment
        self.window._xmld_fit_thread = object()
        try:
            with patch("pyathina.app.QMessageBox.information") as information:
                self.window.create_new_experiment()
                self.assertFalse(self.window.open_experiment_file("/nonexistent.h5"))
                self.assertFalse(self.window.open_igor_h5xp_file("/nonexistent.h5xp"))
            self.assertEqual(information.call_count, 3)
            self.assertIs(self.window.experiment, original)
        finally:
            self.window._xmld_fit_thread = None

    def test_xmld_completion_uses_snapshot_after_source_changes(self) -> None:
        from pyathina.xmld import DEFAULT_XMLD_CONSTRAINTS, DEFAULT_XMLD_FIT_FUNCTION
        angles = np.linspace(-np.pi / 2, np.pi / 2, 7)
        data = np.array([np.full((2, 3), 5 + np.cos(2 * a)) for a in angles])
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="original"))
        source = self.window.experiment.get(source_id)
        source.stack.data_array.attrs["acquisition"] = "captured"
        self.window._capture_xmld_fit_source(source)
        snapshot = self.window._xmld_fit_source_snapshot.stack
        result = fit_xmld_map(snapshot.data, angles)
        self.window._xmld_fit_settings = {
            "fit_function": DEFAULT_XMLD_FIT_FUNCTION, "constraints": DEFAULT_XMLD_CONSTRAINTS,
            "first_angle_degrees": -90., "angle_step_degrees": 30.,
            "angles_degrees": np.rad2deg(angles).tolist(), "multiple_initial_values": False,
            "initial_guesses": [0.], "initial_guesses_text": "0", "num_workers": 1, "fit_id": "snapshot-test",
        }
        source.name = "changed"
        source.stack = ImageStack(np.zeros((3, 4, 5)), name="changed")
        source.stack.data_array.attrs["acquisition"] = "changed"
        self.window._on_xmld_fit_finished(result)
        outputs = [item for item in self.window.experiment.items() if item.kind == "xmld fit map"]
        self.assertEqual(len(outputs), 3)
        for item in outputs:
            np.testing.assert_array_equal(item.stack.x_coords, snapshot.x_coords)
            np.testing.assert_array_equal(item.stack.y_coords, snapshot.y_coords)
            self.assertEqual(item.stack.shape2d, (2, 3))
            operation = item.metadata[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(operation["source"]["name"], "original")
            self.assertEqual(operation["source"]["snapshot_attrs"]["acquisition"], "captured")
        entry = self.window._available_xmld_fits()["snapshot-test"]
        with self.assertRaisesRegex(ValueError, "changed"):
            self.window._open_saved_xmld_fit(entry)
        # A different experiment must reject even a source with the same ID.
        self.window._xmld_fit_experiment = Experiment()
        with patch.object(self.window, "_on_xmld_fit_failed") as failed:
            self.window._on_xmld_fit_finished(result)
        failed.assert_called_once()
        self.window._cleanup_xmld_fit()
        for popup in list(self.window.xmld_inspection_windows):
            popup.close()
        self.app.processEvents()

    def test_main_close_waits_for_spectral_analysis_worker(self) -> None:
        busy = MagicMock()
        busy.is_running = True
        self.window.spectral_pca_windows.append(busy)
        try:
            event = QCloseEvent()
            with patch("pyathina.app.QMessageBox.information") as information:
                self.window.closeEvent(event)
            self.assertFalse(event.isAccepted())
            information.assert_called_once()
            busy.close.assert_not_called()
        finally:
            self.window.spectral_pca_windows.remove(busy)


if __name__ == "__main__":
    unittest.main()
