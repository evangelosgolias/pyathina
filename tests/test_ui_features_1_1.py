"""Command palette context, drag-and-drop import, layer keys, metadata table,
Import window columns and the profile scale hint."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox

from pyathina.metadata_view import MetadataView
from pyathina.models import ImageStack
from pyathina.ui_features import CommandPaletteDialog, UserCommand
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class _WindowTest(MainWindowTestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        # A prompt nobody expects would hang the test: fail instead.
        unexpected = patch.object(
            QMessageBox, "exec", side_effect=AssertionError("unexpected dialog")
        )
        unexpected.start()
        self.addCleanup(unexpected.stop)
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.window.show()
        QTest.qWait(100)  # let startup windows open (they change the layout)

    def add(self, name: str, layers: int = 1) -> str:
        return self.window.add_stack_to_experiment(
            ImageStack(np.zeros((layers, 8, 8)), name=name)
        )


class CommandPaletteTests(_WindowTest):
    def test_availability_is_judged_when_the_palette_opens(self) -> None:
        state = {"browser_focused": True}
        command = UserCommand(
            "rename", "Rename selected item", lambda: None, "Data Browser",
            lambda: state["browser_focused"],
        )
        dialog = CommandPaletteDialog([command], set(), [])
        self.addCleanup(dispose, dialog)
        state["browser_focused"] = False  # the palette has the focus now
        dialog.search.setText("rename")
        item = dialog.results.item(0)
        self.assertTrue(item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def test_enter_in_the_list_runs_and_does_not_pin(self) -> None:
        commands = [UserCommand("tasks", "Show background tasks", lambda: None, "Workspace")]
        dialog = CommandPaletteDialog(commands, set(), [])
        self.addCleanup(dispose, dialog)
        ran = []
        dialog.command_triggered.connect(ran.append)
        dialog.show()
        dialog.results.setCurrentRow(0)
        dialog.results.setFocus()
        # Enter presses the dialog's default button: it was Pin.
        self.assertTrue(dialog.btn_run.isDefault())
        self.assertFalse(dialog.btn_pin.autoDefault())
        QTest.keyClick(dialog.results, Qt.Key.Key_Return)
        self.assertEqual((ran, dialog.chosen_command, dialog._favorites), (["tasks"], "tasks", set()))
        # From the search field Enter reaches Run twice; the command runs once.
        dialog._run()
        self.assertEqual(ran, ["tasks"])

    def test_command_runs_after_the_palette_closes_in_its_context(self) -> None:
        selected = self.add("selected")
        active = self.add("front image")
        self.window.display_experiment_item(active)
        self.window._set_active_window(active, self.window.stack_display_windows[active])
        self.window._refresh_browser(select_id=selected)

        def choose(dialog):
            dialog.chosen_command = "particle_analysis"
            return 1

        # The Data Browser is in front when the palette opens; the palette
        # (another window) is in front while the command is chosen.
        with patch.object(CommandPaletteDialog, "exec", choose), \
                patch("PyQt6.QtWidgets.QApplication.activeWindow", return_value=self.window):
            self.window.show_command_palette()
        windows = self.window.particle_analysis_windows
        self.assertEqual([w.item_id for w in windows], [selected])
        self.assertIsNone(self.window._command_context)

    def test_data_browser_commands_run_from_the_palette(self) -> None:
        item_id = self.add("old name")
        self.window._refresh_browser(select_id=item_id)
        called = []

        def choose(dialog):
            dialog.chosen_command = "browser_rename"
            return 1

        with patch.object(CommandPaletteDialog, "exec", choose), \
                patch.object(self.window.workspace, "rename_item_requested") as signal:
            signal.emit.side_effect = called.append
            self.window.show_command_palette()
        self.assertEqual(called, [item_id])


class DropImportTests(_WindowTest):
    def setUp(self) -> None:
        super().setUp()
        for index in range(2):
            np.save(self.root / f"scan_{index}.npy", np.full((8, 8), index))
        (self.root / "notes.txt").write_text("text")
        self.folder = self.window.experiment.create_folder("XAS")
        self.window._refresh_browser()

    def drop(self, widget, names, position, choice=None) -> list:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(self.root / name)) for name in names])
        actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
        enter = QDragEnterEvent(
            position, actions, mime, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(widget, enter)
        event = QDropEvent(
            QPointF(position), actions, mime, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        menus = []

        def pick(menu, *args):
            menus.append([a.text() for a in menu.actions() if a.text()])
            return next((a for a in menu.actions() if a.text() == choice), None)

        with patch.object(QMenu, "exec", pick):
            QApplication.sendEvent(widget, event)
            QTest.qWait(50)
        self.assertTrue(event.isAccepted())
        self.assertEqual(event.dropAction(), Qt.DropAction.CopyAction)  # never move
        return menus

    def folder_position(self) -> QPoint:
        tree = self.window.workspace.data_tree
        node = self.window.workspace._browser_nodes[("folder", self.folder.folder_id)]
        return tree.visualItemRect(node).center()

    def names(self, folder_id: str) -> list[str]:
        return [item.name for item in self.window.experiment.items(folder_id)]

    def test_files_dropped_on_a_folder_go_into_it(self) -> None:
        viewport = self.window.workspace.data_tree.viewport()
        menus = self.drop(
            viewport, ["scan_0.npy", "scan_1.npy"], self.folder_position(),
            choice="Import as separate datasets",
        )
        self.assertEqual(
            menus, [["Import as separate datasets", "Import as one stack", "Cancel"]]
        )
        self.assertEqual(self.names(self.folder.folder_id), ["scan_0.npy", "scan_1.npy"])
        self.assertTrue((self.root / "scan_0.npy").exists())

    def test_one_file_imports_without_a_menu_and_cancel_imports_nothing(self) -> None:
        menus = self.drop(self.window, ["scan_0.npy"], QPoint(200, 10))
        self.assertEqual(menus, [])
        self.assertEqual(self.names("root"), ["scan_0.npy"])
        self.drop(self.window, ["scan_0.npy", "scan_1.npy"], QPoint(200, 10), choice="Cancel")
        self.assertEqual(len(self.window.experiment.items()), 1)

    def test_files_as_one_stack_and_unsupported_files(self) -> None:
        viewport = self.window.workspace.data_tree.viewport()
        self.drop(
            viewport, ["scan_0.npy", "scan_1.npy", "notes.txt"], self.folder_position(),
            choice="Import as one stack",
        )
        items = self.window.experiment.items(self.folder.folder_id)
        self.assertEqual([item.stack.n_images for item in items], [2])

    def test_an_experiment_file_can_be_opened(self) -> None:
        self.add("saved data")
        self.assertTrue(self.window.save_experiment_file(self.root / "saved.h5"))
        self.window.create_new_experiment()
        menus = self.drop(
            self.window, ["saved.h5"], QPoint(200, 10), choice="Open this experiment"
        )
        self.assertEqual(menus[0][:2], ["Open this experiment", "Browse its datasets…"])
        self.assertEqual(self.window.project_path, (self.root / "saved.h5").resolve())
        self.assertIn("saved data", [item.name for item in self.window.experiment.items()])


class LayerKeyTests(_WindowTest):
    def test_arrow_keys_step_through_the_layers(self) -> None:
        item_id = self.add("stack", layers=21)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        shortcuts = {
            shortcut.key().toString(QKeySequence.SequenceFormat.PortableText): shortcut
            for shortcut in display.findChildren(QShortcut)
        }
        seen = []
        for key in ("Right", "Shift+Right", "Shift+Right", "Left", "Shift+Left", "Left"):
            shortcuts[key].activated.emit()
            seen.append(display.current_index)
        self.assertEqual(seen, [1, 11, 20, 19, 9, 8])
        self.assertEqual(display.spin_layer.value(), 8)


class MetadataViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.view = MetadataView()
        self.addCleanup(dispose, self.view)
        self.view.set_metadata(
            {
                "name": "Fe_L3",
                "added_utc": "2026-11-29T10:00:00+00:00",
                "shape": (21, 150, 200),
                "coordinates": {"z": {"attrs": {"units": "eV"}}},
            }
        )

    def rows(self) -> dict:
        result = {}

        def visit(item, path):
            name = path + item.text(0)
            result[name] = item
            for index in range(item.childCount()):
                visit(item.child(index), name + "/")

        root = self.view.tree.invisibleRootItem()
        for index in range(root.childCount()):
            visit(root.child(index), "")
        return result

    def test_entries_times_and_copy(self) -> None:
        from datetime import datetime

        rows = self.rows()
        self.assertEqual(rows["shape"].text(1), "(21, 150, 200)")
        self.assertEqual(rows["coordinates/z/attrs/units"].text(1), "eV")
        local = datetime.fromisoformat("2026-11-29T10:00:00+00:00").astimezone()
        self.assertEqual(rows["added"].text(1), local.strftime("%Y-%m-%d %H:%M:%S"))
        self.view.tree.setCurrentItem(rows["added"])
        rows["added"].setSelected(True)
        self.view.copy_selection()
        self.assertEqual(QApplication.clipboard().text(), "2026-11-29T10:00:00+00:00")
        self.assertIn("added_utc", self.view.toPlainText())

    def test_search_shows_matches_with_their_parents(self) -> None:
        self.view.search.setText("eV")
        rows = self.rows()
        self.assertFalse(rows["coordinates"].isHidden())
        self.assertTrue(rows["coordinates"].isExpanded())
        self.assertFalse(rows["coordinates/z/attrs/units"].isHidden())
        self.assertTrue(rows["name"].isHidden())
        self.view.search.setText("")
        self.assertFalse(rows["name"].isHidden())


class SmallUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_import_window_shows_readable_kinds_and_decimal_sizes(self) -> None:
        from pyathina.workspace import ImportFileModel

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "a.dat").write_bytes(b"x" * 2_000_000)
            Path(directory, "b.tif").write_bytes(b"x")
            model = ImportFileModel()
            self.addCleanup(dispose, model)
            loaded = []
            model.directoryLoaded.connect(loaded.append)
            model.setRootPath(directory)
            for _ in range(100):
                if loaded:
                    break
                QTest.qWait(20)
            dat = model.index(str(Path(directory, "a.dat")))
            tif = model.index(str(Path(directory, "b.tif")))
            self.assertEqual(dat.siblingAtColumn(1).data(), "2.0 MB")
            self.assertEqual(dat.siblingAtColumn(2).data(), "Elmitec DAT")
            self.assertEqual(tif.siblingAtColumn(2).data(), "TIFF")

    def test_wrapped_labels_grow_in_height_but_never_widen(self) -> None:
        from PyQt6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

        from pyathina.ui_features import wrap_without_widening

        holder = QWidget()
        layout = QVBoxLayout(holder)
        label = wrap_without_widening(QLabel("a long dataset name " * 12))
        layout.addWidget(label)
        policy = label.sizePolicy()
        self.assertEqual(policy.horizontalPolicy(), QSizePolicy.Policy.Ignored)
        self.assertTrue(policy.hasHeightForWidth())
        holder.resize(160, 40)
        holder.show()
        QApplication.processEvents()
        self.assertLessEqual(holder.width(), 160)
        self.assertGreater(label.heightForWidth(150), label.fontMetrics().height() * 2)
        dispose(holder)

    def test_profile_scale_hint_names_the_axis_units(self) -> None:
        from pyathina.zprofile import ZProfileWindow

        window = ZProfileWindow()
        self.addCleanup(dispose, window)
        window.plot_widget.setLabel("bottom", "Photon energy (eV)")
        window._refresh_scale_hint()
        self.assertEqual(
            window.scale_status_label.text(),
            "Measurements in eV (axis units); no manual scale set.",
        )


if __name__ == "__main__":
    unittest.main()
