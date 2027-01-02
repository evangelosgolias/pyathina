from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.theme import widget_role
from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
from PyQt6.QtGui import QDragMoveEvent, QDropEvent, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QMessageBox

from pyathina.settings import app_settings
from pyathina.experiment import (
    COPY_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    USER_NOTE_METADATA_KEY,
    dataset_nbytes,
    format_size,
)
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.workspace import DatasetImageExportDialog, ThumbnailLabel
from tests.main_window_case import MainWindowTestCase


class WorkspaceTests(MainWindowTestCase):
    """The Data Browser: its tree, columns, sorting, drag and drop, folders
    and notes, removing, copies and backups, and the windows of a dataset."""

    def test_browser_and_processing_are_separate_panels(self) -> None:
        workspace = self.window.workspace
        processing_tabs = self.window.processing.tabs
        # The Data Browser stands alone; loading lives in the Import window.
        self.assertFalse(hasattr(workspace, "tabs"))
        self.assertTrue(workspace.data_browser_page.isAncestorOf(workspace.data_tree))
        self.assertTrue(workspace.import_window.isAncestorOf(workspace.file_tree))
        self.assertEqual(workspace.import_window.windowTitle(), "Import")
        # STXM opens on its own unless chosen in Preferences > Workspace.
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
                "Make/Edit data",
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
        buttons = next(i for i, row in enumerate(rows) if row.widget() is workspace.action_row)
        self.assertGreaterEqual(workspace.action_row.layout().indexOf(workspace.btn_display), 0)
        tree = next(i for i, row in enumerate(rows) if row.widget() is workspace.data_tree)
        self.assertLess(buttons, tree)
        self.assertFalse(workspace.btn_folder_menu.isHidden())
        self.assertFalse(workspace.btn_actions_menu.isHidden())
        self.assertTrue(workspace.btn_make_stack.isHidden())
        self.assertTrue(workspace.btn_metadata.isHidden())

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
        self.window.workspace.display_requested.connect(shown.extend)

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
        # Made on another dataset: which one; on itself: nothing to say.
        item = self.window.experiment.get(item_id)
        item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {"operation": "two_layer_xmcd", "source": {"item_id": "other", "data_browser_path": "root/a/pair"}},
            {"operation": "flip", "source": {"item_id": item_id, "data_browser_path": "root/itself"}},
        ]
        self.window.workspace._update_preview()
        history = self.window.workspace.history_text.toPlainText()
        self.assertIn("1. two_layer_xmcd of root/a/pair", history)
        self.assertIn("2. flip", history)
        self.assertNotIn("itself", history)

    def test_a_step_draws_the_preview_once(self) -> None:
        # Three times, each with the whole history: a step took ever longer.
        workspace = self.window.workspace
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="Fe"))
        other_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="Co"))
        for select_id, name in ((item_id, "Fe"), (item_id, "Fe"), (other_id, "Co"), (None, "Co")):
            with patch.object(workspace, "update_preview", wraps=workspace.update_preview) as drawn:
                self.window._refresh_browser(select_id=select_id)
            self.assertEqual([call.args[0].name for call in drawn.call_args_list], [name])
            self.assertIn(f"Dataset: {name}", workspace.history_text.toPlainText())
            self.assertTrue(workspace.btn_display.isEnabled())
        with patch.object(workspace, "update_preview", wraps=workspace.update_preview) as drawn:
            workspace.reveal_node("dataset", item_id)
        self.assertEqual(drawn.call_count, 1)  # a click draws as before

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

    def test_an_image_emptied_from_the_console_closes_its_window(self) -> None:
        """Waves may have 0 points, as in Igor. A window showing one was an
        uncaught error, and so was its preview or opening it."""
        self.window.show()
        self.window.show_python_console()
        console = self.window.python_console_window
        failed = []
        hook = patch.object(sys, "excepthook", lambda *error: failed.append(error[1]))
        for mode, command in (
            ("igor", "Make/O/N=(0, 5) w9"),
            ("igor", "Redimension/N=(0, 5) w9"),
            ("python", "w9 = np.zeros((0, 4, 5))"),
            ("python", "w9 = np.zeros((3, 4, 0))"),
            ("python", "w9 = np.zeros((2, 3, 0, 5))"),
        ):
            with self.subTest(command), hook:
                item_id = self.window.add_stack_to_experiment(
                    ImageStack(np.ones((3, 4, 5)), name="w9")
                )
                self.window.display_experiment_item(item_id)
                self.app.processEvents()
                console.set_mode(mode)
                console.input.setText(command)
                console.execute_current()
                self.app.processEvents()
                item = self.window.experiment.get(item_id)
                self.assertTrue(item.stack.is_empty, item.full_stack.data.shape)
                self.assertEqual(self.window._stack_displays_for_item(item_id), [])
                self.assertIsNone(self.window.display_experiment_item(item_id))
                self.assertIn("w9 has no pixels", self.window.statusBar().currentMessage())
                self.assertEqual(failed, [])
                self.window.experiment.remove(item_id)
                self.window._refresh_browser()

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
        self.assertFalse(self.window.action_export_profiles.isEnabled())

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
                "pyathina.app_export.DatasetImageExportDialog",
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
            self.assertTrue(self.window.action_export_profiles.isEnabled())
            profile_path = Path(directory) / "profile-output.txt"
            def type_the_name(dialog) -> int:
                dialog.folder = profile_path.parent
                dialog.edit_name.setText(profile_path.stem)
                dialog.btn_export.click()
                return dialog.result()

            with patch("pyathina.export_profiles.ExportProfilesDialog.exec", type_the_name):
                self.assertTrue(self.window.export_profiles())
            self.assertEqual(
                profile_path.read_text(encoding="utf-8"),
                "distance\tsaved profile\n0\t1\n1\t2\n",
            )

    def test_layers_joined_in_an_animated_picture_are_told(self) -> None:
        # A GIF or WebP file holds layers in a row that look alike as one
        # frame: the numbers of those after them were others, without a word.
        values = np.zeros((5, 8, 8), np.float32)
        for layer, value in enumerate((0.0, 1.0, 1.0, 2.0, 3.0)):
            values[layer, 2:5, 2:5] = value
        item = self.window.experiment.add_stack(ImageStack(values, name="Co"), name="Co")
        self.window._refresh_browser(select_id=item.item_id)
        told = "; layers in a row that look alike are one frame: 4 frames for 5 layers"
        with tempfile.TemporaryDirectory() as directory:
            for form, scope, said in (
                ("GIF", "stack", told), ("WebP", "stack", told), ("PDF", "stack", ""),
                ("TIFF", "stack", ""), ("GIF", "image", ""), ("PNG", "image", ""),
            ):
                with self.subTest(form, scope=scope):
                    path = Path(directory) / f"{scope}.{form.lower()}"
                    dialog = MagicMock()
                    dialog.exec.return_value = QDialog.DialogCode.Accepted
                    dialog.export_settings.return_value = (path, form, scope, 300)
                    with patch("pyathina.app_export.DatasetImageExportDialog", return_value=dialog):
                        self.assertTrue(self.window.export_image_dialog())
                    message = self.window.statusBar().currentMessage()
                    self.assertTrue(message.startswith(f"Exported Co to {path.name}"), message)
                    self.assertEqual(message.partition(";")[1] + message.partition(";")[2], said)

    def test_an_export_asks_before_it_replaces_a_file(self) -> None:
        # Two datasets of one name: the second export replaced the first.
        with tempfile.TemporaryDirectory() as directory:
            self._export_from(directory)
            written = Path(directory) / "xmcd.tiff"
            for folder, value in (("sample A", 1.0), ("sample B", 2.0)):
                item = self.window.experiment.add_stack(
                    ImageStack(np.full((1, 4, 5), value), name="xmcd"),
                    parent_id=self.window.experiment.create_folder(folder).folder_id,
                )
                self.window._refresh_browser(select_id=item.item_id)
                with patch.object(DatasetImageExportDialog, "exec", self._press_save), patch(
                    "pyathina.export_dialogs.ask_replace_file", return_value=False
                ) as asked:
                    self.assertEqual(self.window.export_image_dialog(), value == 1.0)
                self.assertEqual(asked.call_count, int(value == 2.0))
                self.assertEqual(tifffile.imread(written).max(), 1.0)
            with patch.object(DatasetImageExportDialog, "exec", self._press_save), patch(
                "pyathina.export_dialogs.ask_replace_file", return_value=True
            ):
                self.assertTrue(self.window.export_image_dialog())
            self.assertEqual(tifffile.imread(written).max(), 2.0)

            # Not again when the system's Save dialog has asked already.
            dialog = DatasetImageExportDialog(Path(directory) / "other", stack_size=1)
            self.addCleanup(dialog.deleteLater)
            with patch(
                "pyathina.export_dialogs.QFileDialog.getSaveFileName",
                return_value=(str(written), ""),
            ), patch("pyathina.export_dialogs.ask_replace_file") as asked:
                dialog.btn_browse.click()
                dialog.accept()
                asked.assert_not_called()
                # With the suffix athina added it is another file.
                (Path(directory) / "Co_778.1eV.tiff").write_bytes(b"x")
                dialog.edit_path.setText(str(Path(directory) / "Co_778.1eV"))
                dialog.accept()
                asked.assert_called_once()
                self.assertEqual(asked.call_args.args[1].name, "Co_778.1eV.tiff")

    def test_an_export_under_a_name_too_long_says_so(self) -> None:
        # It ended in an uncaught error: looking whether the file is there
        # fails for such a name.
        with tempfile.TemporaryDirectory() as directory:
            self._export_from(directory)
            item = self.window.experiment.add_stack(ImageStack(np.ones((1, 4, 5)), name="x" * 300))
            self.window._refresh_browser(select_id=item.item_id)
            with patch.object(DatasetImageExportDialog, "exec", self._press_save), patch(
                "PyQt6.QtWidgets.QMessageBox.critical"
            ) as critical, self.assertLogs("pyathina", level="ERROR"):
                self.assertFalse(self.window.export_image_dialog())
            critical.assert_called_once()
            self.assertEqual(os.listdir(directory), [])

    @staticmethod
    def _press_save(dialog) -> int:
        dialog.accept()
        return dialog.result()

    def _export_from(self, directory) -> None:
        """Exports start in this folder (the setting is put back after)."""
        settings = self.window.settings
        previous = settings.value("export/last_directory", None)
        self.addCleanup(
            lambda: settings.remove("export/last_directory")
            if previous is None
            else settings.setValue("export/last_directory", previous)
        )
        settings.setValue("export/last_directory", str(directory))

    def test_an_export_never_replaces_the_data_files(self) -> None:
        raw = (np.arange(2 * 4 * 5).reshape(2, 4, 5) * 1000).astype(np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            self._export_from(directory)
            scan = Path(directory).resolve() / "scan.tiff"
            tifffile.imwrite(scan, raw, photometric="minisblack")
            spectrum = scan.with_name("xas.txt")
            spectrum.write_text("700 1\n701 2\n", encoding="utf-8")
            contents = [scan.read_bytes(), spectrum.read_bytes()]
            self.window.load_workspace_paths([str(scan), str(spectrum)])
            stack_item, line_item = self.window.experiment.items()

            def type_the_raw_file(dialog) -> int:
                self.assertEqual(Path(dialog.edit_path.text()).name, "scan_export.tiff")
                dialog.cmb_scope.setCurrentIndex(1)
                dialog.cmb_format.setCurrentText("PNG")
                self.assertEqual(Path(dialog.edit_path.text()).name, "scan_export.png")
                dialog.cmb_format.setCurrentText("TIFF")
                dialog.edit_path.setText(str(scan))
                return self._press_save(dialog)

            self.window._refresh_browser(select_id=stack_item.item_id)
            with patch.object(DatasetImageExportDialog, "exec", type_the_raw_file), patch(
                "pyathina.export_dialogs.QMessageBox.warning"
            ) as warning:
                self.assertFalse(self.window.export_image_dialog())
                self.assertIn("were loaded from scan.tiff", warning.call_args.args[2])

            # A text spectrum: its file was not among the data's files.
            self.window._refresh_browser(select_id=line_item.item_id)

            def type_the_spectrum(dialog) -> int:
                self.assertEqual(dialog.edit_name.text(), "xas_export")
                dialog.edit_name.setText("xas")
                dialog.btn_export.click()
                return dialog.result()

            with patch(
                "pyathina.export_profiles.ExportProfilesDialog.exec", type_the_spectrum
            ), patch("pyathina.export_dialogs.QMessageBox.warning") as warning:
                self.assertFalse(self.window.export_profiles())
                self.assertIn("were loaded from xas.txt", warning.call_args.args[2])
            self.assertEqual([scan.read_bytes(), spectrum.read_bytes()], contents)
            if scan.with_name("SCAN.tiff").exists():  # the Mac and Windows ignore case
                from pyathina.export_dialogs import is_source_file

                self.assertTrue(is_source_file(scan.with_name("SCAN.tiff"), {scan}))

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
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            dialog.btn_save_note.click()
        question.assert_called_once()
        self.assertEqual(folder.note, "console text")
        with patch("PyQt6.QtWidgets.QMessageBox.question", return_value=yes):
            dialog.btn_save_note.click()
        self.assertEqual(folder.note, "my text")
        with patch("PyQt6.QtWidgets.QMessageBox.question") as question:
            dialog.note_edit.setPlainText("my text, later")
            dialog.btn_save_note.click()
        question.assert_not_called()
        self.assertEqual(folder.note, "my text, later")

        # A whitespace-only note (from a file written elsewhere) is no note.
        folder.note = "  \n "
        self.window.workspace._update_preview()
        self.assertNotIn("Note:", self.window.workspace.preview_details.text())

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
        original_parent = self.window.workspace._browser_nodes[("folder", "root")]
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

    def test_moving_to_a_folder_that_holds_the_name(self) -> None:
        # The tree took the new name of the row for the user's renaming: an
        # "Unexpected error" box.
        folder = self.window.experiment.create_folder("Destination")
        errors, ids, names = [], [], []
        with patch("sys.excepthook", lambda *error: errors.append(error)):
            for _ in range(2):
                ids.append(self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 8, 9)), name="scan")))
                names.append(self.window.experiment.get(ids[-1]).name)
                self.window.workspace.move_item_requested.emit(ids[-1], folder.folder_id)
                self.app.processEvents()
        self.assertEqual((errors, names), ([], ["scan", "scan"]))
        first, second = ids
        names = [self.window.experiment.get(item_id).name for item_id in ids]
        self.assertEqual(len(set(names)), 2)
        for item_id, name in zip((first, second), names):
            row = self.window.workspace._browser_items[item_id]
            self.assertEqual((row.text(0), row.parent().data(0, Qt.ItemDataRole.UserRole)), (name, folder.folder_id))

    def test_a_dataset_renamed_by_its_move_shows_the_new_name(self) -> None:
        # Its row kept the old name behind the new one: the filter did not
        # find it, and the next click on its image was taken for the user's
        # renaming, with an "Unexpected error" box. A second window and a
        # saved profile's window kept the old title (2026-12-13).
        experiment, workspace = self.window.experiment, self.window.workspace
        folder = experiment.create_folder("Destination")
        line = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
        ids = []
        for parent_id in (folder.folder_id, experiment.root_folder_id):
            images = [
                experiment.add_stack(
                    ImageStack(np.zeros((1, 8, 9)), name=name), parent_id=parent_id
                ).item_id
                for name in ("scan", "map")
            ]
            profile = experiment.add_profile(line, name="line", kind="Line", parent_id=parent_id)
            ids = [*images, profile.item_id]
        scan, other, profile = ids
        self.window._refresh_browser()
        first, second = (self.window.display_experiment_item(scan) for _ in range(2))
        front = self.window.display_experiment_item(other)
        self.window.display_experiment_item(profile)
        [viewer] = self.window._saved_profile_viewers_for_item(profile)
        self.app.processEvents()  # the windows shown, each the active one in turn
        self.window._set_active_window(other, front)
        errors, asked = [], []
        workspace.rename_item_to_requested.connect(lambda *args: asked.append(args))

        with patch("sys.excepthook", lambda *error: errors.append(error)):
            workspace.move_item_requested.emit(scan, folder.folder_id)
            workspace.data_tree.itemChanged.connect(lambda *args: asked.append(args))
            self.window._set_active_window(scan, second)

        self.assertEqual((errors, asked), ([], []))
        self.assertEqual([first.windowTitle(), second.windowTitle()], ["scan_0", "scan_0"])
        for item_id, name, active in ((scan, "scan_0", True), (other, "map", False)):
            row = workspace._browser_items[item_id]
            self.assertEqual((row.text(0), row.font(0).bold()), (name, active))
        workspace.edit_tree_filter.setText("scan_0")
        self.assertFalse(workspace._browser_items[scan].isHidden())
        workspace.edit_tree_filter.clear()

        # Several at once.
        self.window.move_experiment_items([other, profile], folder.folder_id)
        self.assertEqual(front.windowTitle(), "map_0")
        self.assertIn("line_0", viewer.windowTitle())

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
            "PyQt6.QtWidgets.QMessageBox.question",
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
            "PyQt6.QtWidgets.QMessageBox.question",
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
        with patch("PyQt6.QtWidgets.QMessageBox.question", return_value=yes):
            self.window.remove_experiment_items([backup.item_id])
        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNotNone(experiment.get(item_id))

        # A backup can only restore its source: it goes with it.
        backup = experiment.create_backup(item_id)
        with patch(
            "PyQt6.QtWidgets.QMessageBox.question", return_value=yes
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
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.remove_experiment_items([other_id, third_id])
        self.assertEqual(
            question.call_args.args[2],
            "You are about to remove 2 datasets from this experiment, with "
            "1 backup(s). Do you want to proceed?",
        )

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

    def test_a_range_is_in_the_lists_order_and_single_clicks_in_theirs(self) -> None:
        workspace = self.window.workspace
        tree = workspace.data_tree
        ids = {
            str(n): self.window.add_stack_to_experiment(
                ImageStack(np.full((1, 3, 4), float(n)), name=f"scan_{n}")
            )
            for n in range(1, 6)
        }
        self.window.show()
        QApplication.processEvents()
        shift = Qt.KeyboardModifier.ShiftModifier
        control = Qt.KeyboardModifier.ControlModifier  # ⌘ on a Mac

        def order(*steps) -> str:
            """The names selected after the steps: "3" clicks scan_3, "s3"
            Shift-clicks and "c3" ⌘-clicks it."""
            tree.clearSelection()
            for step in steps:
                if step == "all":
                    QTest.keyClick(tree, Qt.Key.Key_A, control)
                elif step == "up":
                    QTest.keyClick(tree, Qt.Key.Key_Up, shift)
                elif step == "refresh":
                    self.window._refresh_browser()
                else:
                    row = workspace._browser_items[ids[step[-1]]]
                    tree.scrollToItem(row)
                    modifier = {"s": shift, "c": control}.get(step[0], Qt.KeyboardModifier.NoModifier)
                    QTest.mouseClick(
                        tree.viewport(),
                        Qt.MouseButton.LeftButton,
                        modifier,
                        tree.visualItemRect(row).center(),
                    )
            QTest.keyRelease(tree, Qt.Key.Key_Shift)
            return "".join(
                self.window.experiment.get(item_id).name[-1] for item_id in workspace.selected_item_ids()
            )

        for steps, right in (
            (("1", "s5"), "12345"),
            (("5", "s1"), "12345"),
            # Of two, the one clicked first stays first: it is w1 of an
            # XMC(L)D, whose sign the list's order would turn.
            (("2", "s1"), "21"),
            (("1", "s2"), "12"),
            (("4", "up"), "43"),
            (("5", "s1", "s4"), "54"),
            (("2", "s5", "s1"), "21"),
            (("3", "s5", "s1"), "123"),
            (("4", "up", "up"), "234"),
            # Clicked one by one: in the order of the clicks.
            (("5", "c2", "c1", "c4"), "5214"),
            (("2", "c1"), "21"),
            # A range from 2 to 4 after a click on 5.
            (("5", "c2", "s4"), "5234"),
            # The same with a row ⌘-clicked off again before the range, and
            # with the list drawn anew (an operation ended) meanwhile.
            (("5", "c2", "c4", "c4", "s3"), "5234"),
            (("5", "c2", "refresh", "s4"), "5234"),
            (("3", "all"), "12345"),
            (("5", "c4", "c3", "c2", "all"), "12345"),
        ):
            with self.subTest(steps=steps):
                self.assertEqual(order(*steps), right)

        self.assertEqual(order("5", "s1"), "12345")
        workspace.btn_make_stack.click()
        made = next(item for item in self.window.experiment.items() if item.kind == "stack")
        np.testing.assert_array_equal(made.stack.data[:, 0, 0], [1, 2, 3, 4, 5])
        # The copies are selected as their originals were.
        told: list[str] = []
        workspace.selection_changed.connect(
            lambda item_ids: told.append("".join(self.window.experiment.get(i).name[5] for i in item_ids))
        )
        for steps in (("1", "s3"), ("4", "c1", "c5")):
            right = order(*steps)
            workspace.duplicate_selected()
            copies = [self.window.experiment.get(i) for i in workspace.selected_item_ids()]
            self.assertEqual({copy.kind for copy in copies}, {"copy"})
            self.assertEqual("".join(copy.name[5] for copy in copies), right)
            self.assertEqual(told[-1], right)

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

        with patch("PyQt6.QtWidgets.QMessageBox.critical") as critical:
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

    def test_transient_stack_takes_its_tool_windows_and_asks_for_edits(self) -> None:
        from PyQt6 import sip

        ids = [
            self.window.add_stack_to_experiment(
                ImageStack(np.full((1, 3, 4), float(n)), name=f"img{n}")
            )
            for n in range(2)
        ]
        self.window.make_transient_stack_from_selected(ids)
        transient = next(
            i for i in self.window.experiment.items() if i.kind == "transient stack"
        )
        tid = transient.item_id
        self.window.open_slice_viewer([tid])
        self.window.show_data_editor(tid)
        slices = self.window.slice_viewer_windows[tid]
        editor = self.window._data_editors[tid]
        editor.model.setData(editor.model.index(0, 0), "99")
        self.assertTrue(editor.has_changes())

        def gone(window) -> bool:
            return sip.isdeleted(window) or not window.isVisible()

        # Cancel: the stack, the typed value and the windows stay.
        with patch.object(
            QMessageBox, "question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.stack_display_windows[tid].close()
            self.app.processEvents()
        self.assertEqual(question.call_count, 1)
        self.assertIn("not applied", question.call_args.args[2])
        self.assertIsNotNone(self.window.experiment.get(tid))
        self.assertTrue(editor.has_changes())
        self.assertFalse(gone(editor) or gone(slices))
        self.assertIn("Kept transient stack", self.window.statusBar().currentMessage())

        # Its next last window: Yes deletes it with its tool windows.
        self.window.display_experiment_item(tid)
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            self.window.stack_display_windows[tid].close()
            self.app.processEvents()
        self.assertIsNone(self.window.experiment.get(tid))
        self.assertTrue(gone(editor))
        self.assertTrue(gone(slices))
        self.assertNotIn(tid, self.window.slice_viewer_windows)

    def test_processed_transient_stack_goes_with_its_backup_copies_stay(self) -> None:
        # Drift correction made the stack "processed" and kept an _undo
        # backup: neither went when the window closed.
        first_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 4)), name="first"))
        second_id = self.window.add_stack_to_experiment(ImageStack(np.full((1, 3, 4), 2.0), name="second"))
        self.window.make_transient_stack_from_selected([first_id, second_id])
        transient = next(i for i in self.window.experiment.items() if i.kind == "transient stack")
        display = self.window.stack_display_windows[transient.item_id]
        self.assertTrue(self.window._ensure_processing_backup(transient, display))
        transient.kind = "processed"
        backup = self.window.experiment.backup_for(transient.item_id)
        self.assertIsNotNone(backup)
        # A copy (Duplicate) is no transient stack: it stays.
        self.window.make_experiment_copies([transient.item_id])
        copy = next(i for i in self.window.experiment.items() if i.kind == "copy")
        display.close()
        self.app.processEvents()
        self.assertIsNone(self.window.experiment.get(transient.item_id))
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertIn("and its backup", self.window.statusBar().currentMessage())
        self.assertIsNotNone(self.window.experiment.get(copy.item_id))
        self.window.display_experiment_item(copy.item_id)
        self.window.stack_display_windows[copy.item_id].close()
        self.app.processEvents()
        self.assertIsNotNone(self.window.experiment.get(copy.item_id))

    def test_a_processed_transient_stack_is_kept_by_renaming_it(self) -> None:
        # Its backup refused the rename, and both went with the window.
        ids = [
            self.window.add_stack_to_experiment(ImageStack(np.full((1, 3, 4), float(n)), name=f"img{n}"))
            for n in range(2)
        ]
        self.window.make_transient_stack_from_selected(ids)
        transient = next(i for i in self.window.experiment.items() if i.kind == "transient stack")
        display = self.window.stack_display_windows[transient.item_id]
        self.assertTrue(self.window._ensure_processing_backup(transient, display))
        transient.stack.data[:] = 7.0
        backup = self.window.experiment.backup_for(transient.item_id)
        self.window.display_experiment_item(backup.item_id)
        with patch.object(QMessageBox, "warning") as warned:
            self.window.rename_experiment_item(transient.item_id, "aligned")
        warned.assert_not_called()
        self.assertEqual((transient.name, backup.name), ("aligned", "aligned_undo"))
        self.assertEqual(self.window.stack_display_windows[backup.item_id].windowTitle(), "aligned_undo")
        console = self.window._console_window().console
        for command, title in (("MoveWave aligned, root:moved", "moved_undo"), (None, "aligned_undo")):
            if command is None:
                console._undo(console._undo_stack.pop())
            else:
                console.run_igor_line(command)
            self.assertEqual(self.window.stack_display_windows[backup.item_id].windowTitle(), title)
        self.assertIn("aligned_undo", self.window.workspace._browser_items[backup.item_id].text(0))
        display.close()
        self.app.processEvents()
        self.assertIsNotNone(self.window.experiment.get(transient.item_id))
        self.window.restore_experiment_backup(transient.item_id)
        np.testing.assert_array_equal(transient.stack.data[:, 0, 0], [0.0, 1.0])
        self.assertIsNone(self.window.experiment.get(backup.item_id))

    def test_duplicate_copies_every_selected_dataset(self) -> None:
        ids = [
            self.window.add_stack_to_experiment(ImageStack(np.full((1, 3, 4), float(n)), name=f"scan_{n}"))
            for n in range(3)
        ]
        display_id = ids[0]
        self.window.display_experiment_item(display_id)
        display = self.window.stack_display_windows[display_id]
        self.window._ensure_processing_backup(self.window.experiment.get(display_id), display)
        backup = self.window.experiment.backup_for(display_id)
        self.window._refresh_browser()
        workspace = self.window.workspace
        workspace.select_datasets([*ids, backup.item_id])
        self.assertEqual(set(workspace.selected_item_ids()), {*ids, backup.item_id})
        # The menu says how many.
        tree = workspace.data_tree
        captured: list[str] = []
        with patch.object(QMenu, "exec", new=lambda menu, *_a, **_k: captured.extend(a.text() for a in menu.actions())):
            workspace._show_data_context_menu(tree.visualItemRect(workspace._browser_items[ids[0]]).center())
        self.assertIn("Make 3 copies", captured)
        workspace.duplicate_selected()  # ⌘D
        copies = [i for i in self.window.experiment.items() if i.kind == "copy"]
        self.assertEqual(len(copies), 3)
        self.assertEqual(sorted(float(c.stack.data[0, 0, 0]) for c in copies), [0.0, 1.0, 2.0])
        self.assertEqual(set(workspace.selected_item_ids()), {c.item_id for c in copies})
        message = self.window.statusBar().currentMessage()
        self.assertIn("Created 3 independent copies", message)
        self.assertIn("1 left out", message)  # the backup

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
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("kept_stack", True),
        ):
            self.window.rename_experiment_item(transient.item_id)
        self.window.stack_display_windows[transient.item_id].close()
        self.app.processEvents()

        kept = self.window.experiment.get(transient.item_id)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.name, "kept_stack")

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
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
                "PyQt6.QtWidgets.QInputDialog.getText",
                return_value=(name, True),
            ):
                self.window.rename_experiment_item(transient.item_id)

        self.window.stack_display_windows[transient.item_id].close()
        self.app.processEvents()

        kept = self.window.experiment.get(transient.item_id)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.name, "ath_tr_stack")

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

    def test_a_name_with_a_superscript_after_a_number_is_listed(self) -> None:
        # "²" counts as a digit, but int("²") fails: such a name left the
        # Data Browser without any row.
        self.window.experiment.create_folder("10²")
        for name in ("flux 10²", "flux 9", "flux 10"):
            self.window.add_stack_to_experiment(ImageStack(np.ones((1, 2, 2)), name=name))
        root = self.window.workspace._browser_nodes[("folder", "root")]
        self.assertEqual(
            [root.child(i).text(0) for i in range(root.childCount())],
            ["10²", "flux 9", "flux 10", "flux 10²"],
        )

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
        root = workspace._browser_nodes[("folder", "root")]
        scans = workspace._browser_nodes[("folder", folder.folder_id)]
        self.assertEqual(scans.text(2), "")
        self.assertEqual(root.text(2), "26 MB")
        backup = self.window.experiment.create_backup(small)
        self.window._refresh_browser()
        root = workspace._browser_nodes[("folder", "root")]
        self.assertIn(f"{format_size(dataset_nbytes(backup))} of it backups", root.toolTip(2))
        # 13 MB of data, its original, and the backup, which is that original.
        self.window.experiment.create_backup(big)
        self.window._refresh_browser()
        self.assertEqual(workspace._browser_nodes[("folder", "root")].text(2), "26 MB")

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

        def rows():
            nodes = self.window.workspace._browser_nodes
            return nodes[("folder", first.folder_id)], nodes[("folder", second.folder_id)]

        self.window.move_experiment_item(item_id, first.folder_id)
        first_tree, second_tree = rows()
        self.assertEqual(first_tree.childCount(), 1)
        self.assertEqual(second_tree.childCount(), 0)

        self.window.move_experiment_item(item_id, second.folder_id)

        first_tree, second_tree = rows()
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

    def _drop_into_root(self, where: str) -> None:
        """Datasets dragged out of a folder go back to root on root's row,
        on a dataset in root, or on the empty area below the list."""
        experiment = self.window.experiment
        in_root = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 4)), name="w33")
        )
        folder = experiment.create_folder("Fresh import")
        moved = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 4)), name="ath_tr_stack")
        )
        experiment.move_item(moved, folder.folder_id)
        self.window._refresh_browser(select_id=moved)
        self.window.show()
        self.app.processEvents()
        tree = self.window.workspace.data_tree
        if where == "root row":
            point = tree.visualItemRect(
                self.window.workspace._browser_nodes[("folder", experiment.root_folder_id)]
            ).center()
        elif where == "dataset in root":
            point = tree.visualItemRect(self.window.workspace._browser_items[in_root]).center()
        else:
            point = QPoint(40, tree.viewport().height() - 10)
            self.assertIsNone(tree.itemAt(point))
        mime_data = QMimeData()
        mime_data.setData(tree.DATASET_MIME_TYPE, json.dumps([moved]).encode("utf-8"))
        hover = QDragMoveEvent(
            point, Qt.DropAction.MoveAction, mime_data,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        tree.dragMoveEvent(hover)
        self.assertTrue(hover.isAccepted())
        event = QDropEvent(
            QPointF(point), Qt.DropAction.MoveAction, mime_data,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        tree.dropEvent(event)
        self.app.processEvents()
        self.assertEqual(experiment.get(moved).parent_id, experiment.root_folder_id)

    def test_drop_on_root_row_moves_back_to_root(self) -> None:
        self._drop_into_root("root row")

    def test_drop_on_a_dataset_in_root_moves_back_to_root(self) -> None:
        self._drop_into_root("dataset in root")

    def test_drop_on_the_empty_area_moves_back_to_root(self) -> None:
        self._drop_into_root("empty area")

    def test_folder_dropped_on_the_empty_area_moves_to_root(self) -> None:
        experiment = self.window.experiment
        outer = experiment.create_folder("outer")
        inner = experiment.create_folder("inner", parent_id=outer.folder_id)
        self.window._refresh_browser()
        self.window.show()
        self.app.processEvents()
        tree = self.window.workspace.data_tree
        point = QPoint(40, tree.viewport().height() - 10)
        mime_data = QMimeData()
        mime_data.setData(tree.FOLDER_MIME_TYPE, inner.folder_id.encode("utf-8"))
        event = QDropEvent(
            QPointF(point), Qt.DropAction.MoveAction, mime_data,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        tree.dropEvent(event)
        self.app.processEvents()
        self.assertEqual(experiment.get_folder(inner.folder_id).parent_id, experiment.root_folder_id)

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

        with patch("pyathina.browser_tree.QDrag", FakeDrag):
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

        with patch("pyathina.browser_tree.QDrag", FakeDrag):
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

        with patch("pyathina.browser_tree.QDrag", FakeDrag):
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
            "PyQt6.QtWidgets.QInputDialog.getText",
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

    def test_the_buttons_keep_their_labels_in_a_narrow_window(self) -> None:
        # They were squeezed together: "Details" read "eta" (2026-12-13).
        self.window.show()
        workspace = self.window.workspace
        buttons = [
            workspace.btn_display, workspace.btn_folder_menu, workspace.btn_actions_menu,
            workspace.btn_details, workspace.btn_import, workspace.btn_console,
            workspace.btn_spaces, workspace.btn_shortcuts,
        ]
        for width in (700, 420, 320):
            self.window.resize(width, 500)
            self.app.processEvents()
            with self.subTest(width=width):
                row = workspace.action_row
                for button in buttons:
                    if button.text():  # the others are icons of a fixed width
                        self.assertGreaterEqual(button.width(), button.sizeHint().width(), button.text())
                    self.assertTrue(row.rect().contains(button.geometry()), button.text())
                second_row = max(button.y() for button in buttons) > workspace.btn_import.height()
                self.assertEqual(second_row, width < 500)

    def test_restoring_a_backup_closes_every_window_of_it(self) -> None:
        # A second window of the backup stayed open, of no dataset (2026-12-13).
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((2, 8, 9)), name="scan"))
        self.window.display_experiment_item(item_id)
        self.window.workspace.backup_item_requested.emit(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.window.display_experiment_item(backup.item_id)
        self.window.display_experiment_item(backup.item_id)  # a second one
        windows = self.window._stack_displays_for_item(backup.item_id)
        self.assertEqual(len(windows), 2)
        self.window.workspace.restore_backup_requested.emit(backup.item_id)
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertEqual(self.window._stack_displays_for_item(backup.item_id), [])
        self.assertFalse(any(window.isVisible() for window in windows))
        self.assertEqual(len(self.window._stack_displays_for_item(item_id)), 1)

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
            "PyQt6.QtWidgets.QMessageBox.question",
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
            "PyQt6.QtWidgets.QInputDialog.getText",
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

    def test_thumbnail_label_uses_compact_preview_size(self) -> None:
        label = ThumbnailLabel()
        label.show()
        label.set_preview(QPixmap(200, 100))
        self.app.processEvents()

        self.assertEqual(label.width(), 260)
        self.assertEqual(label.height(), 130)
        self.assertEqual(label.pixmap().size(), label.size())
        label.close()

if __name__ == "__main__":
    unittest.main()
