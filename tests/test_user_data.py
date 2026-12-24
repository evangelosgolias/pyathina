"""root:UserData in the Data Browser: notebooks and what else the user wrote."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QItemSelectionModel, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QInputDialog, QLineEdit, QMenu, QMessageBox

from pyathina import app_user_data
from pyathina.app_user_data import RemoveUserDataDialog, UserDataRow, counted_text
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def row(kind: str, counted: str = "") -> UserDataRow:
    return UserDataRow(kind, kind, kind, "page", open=lambda: None, remove=lambda: None, counted=counted)


class UserDataTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.tree = self.window.workspace.data_tree
        self.item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 5, 6)), name="a"))

    def notebook(self, title: str, text: str = ""):
        made = self.window.experiment.add_notebook(title)
        made.text = text
        self.window._user_data_changed()
        return made

    def node(self, name: str = "UserData"):
        return next(iter(self.tree.findItems(name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)), None)

    def names(self) -> list[str]:
        root = self.tree.topLevelItem(0)
        return [root.child(index).text(0) for index in range(root.childCount())]

    def test_it_is_there_as_long_as_it_holds_something(self) -> None:
        self.assertNotIn("UserData", self.names())
        with patch.object(QInputDialog, "getText", return_value=("Beamtime", True)):
            self.window.create_notebook()
        self.assertEqual(self.names()[0], "UserData")  # before the data
        self.assertEqual([self.node().child(0).text(column) for column in (0, 3)], ["Beamtime", "notebook"])
        self.window._refresh_browser()
        self.assertEqual(self.names().count("UserData"), 1)
        self.assertFalse(self.node().icon(0).isNull())
        self.window._remove_notebook(self.window.experiment.notebooks()[0].notebook_id)
        self.window._user_data_changed()
        self.assertNotIn("UserData", self.names())

    def test_open_and_rename(self) -> None:
        made = self.notebook("One", "text")
        self.tree.itemDoubleClicked.emit(self.node("One"), 0)
        self.assertTrue(self.window.notebook_windows[made.notebook_id].isVisible())
        self.window.notebook_windows[made.notebook_id].text_edit.setPlainText("typed, not saved")
        self.node("One").setText(0, "Two")
        self.assertTrue(self._wait_until(lambda: made.title == "Two"))
        self.assertEqual((made.text, self.window.notebook_windows[made.notebook_id].editor_values()[0]), ("typed, not saved", "Two"))
        self.assertIsNotNone(self.node("Two"))
        self.window.save_notebook(made.notebook_id, "Three", "x")
        self.assertIsNotNone(self.node("Three"))

    def test_removed_by_typing_its_name_only(self) -> None:
        self.notebook("One")
        self.notebook("Two")
        seen = []

        def answer(text: str):
            def use(dialog) -> bool:
                seen.append(dialog.windowTitle())
                QTest.keyClicks(dialog.edit, text)
                enabled = dialog.btn_remove.isEnabled()
                self.assertFalse(dialog.btn_remove.isDefault())
                return enabled
            return patch.object(app_user_data, "run_dialog", use)

        self.tree.setCurrentItem(self.node())
        for text in ("", "userdata", "UserDat", "yes"):
            with answer(text):
                self.window.workspace.remove_selected()
            self.assertEqual(len(self.window.experiment.notebooks()), 2, text)
        with answer("UserData"):
            self.window.workspace.remove_selected()
        self.assertEqual((self.window.experiment.notebooks(), seen), ([], ["Remove UserData"] * 5))
        self.assertIsNotNone(self.window.experiment.get(self.item_id))
        self.assertNotIn("UserData", self.names())
        self.assertNotEqual(self.window.workspace.preview_details.text(), "UserData\nyour notes")

    def test_one_row_is_removed_after_a_question(self) -> None:
        made = self.notebook("One")
        self.notebook("Two")
        self.window.show_notebook(made.notebook_id)
        for answer, left in ((QMessageBox.StandardButton.Cancel, 2), (QMessageBox.StandardButton.Yes, 1)):
            self.tree.setCurrentItem(self.node("One"))
            with patch.object(QMessageBox, "question", return_value=answer) as asked:
                self.window.workspace.remove_selected()
            self.assertIn("Remove the notebook 'One'?", asked.call_args.args[2])
            self.assertEqual(len(self.window.experiment.notebooks()), left)
        self.assertNotIn(made.notebook_id, self.window.notebook_windows)

    def test_no_command_can_remove_it(self) -> None:
        self.notebook("One")
        console = self.window._console_window().console
        for line in ("KillDataFolder('UserData')", "rm -r UserData", "session.remove('UserData')", "KillWaves('One')"):
            with patch("sys.stdout"), patch("sys.stderr"):
                console.push(line)
        self.assertEqual(len(self.window.experiment.notebooks()), 1)

    def test_it_is_no_place_for_data(self) -> None:
        self.notebook("One")
        node = self.node()
        self.assertFalse(node.flags() & (Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled | Qt.ItemFlag.ItemIsEditable))
        root = self.window.experiment.root_folder_id
        self.assertEqual(self.tree._external_drop_folder_id(node), root)
        self.assertEqual(self.tree._move_drop_folder_id(self.node("One")), root)
        self.tree.selectAll()
        self.assertEqual(self.window.workspace.selected_item_ids(), [self.item_id])
        self.tree.clearSelection()
        self.tree.setCurrentItem(self.node("One"))
        workspace = self.window.workspace
        self.assertEqual((workspace.selected_item_ids(), workspace.selected_item_id()), ([], None))
        self.assertTrue(workspace.btn_remove.isEnabled())
        self.assertTrue(workspace.btn_display.isEnabled() and workspace.btn_rename.isEnabled())
        self.assertFalse(workspace.btn_metadata.isEnabled())

    def test_open_or_closed_and_the_filter(self) -> None:
        self.notebook("One")
        self.assertTrue(self.node().isExpanded())
        self.node().setExpanded(False)
        self.window._refresh_browser()
        self.assertFalse(self.node().isExpanded())
        self.window.workspace.edit_tree_filter.setText("one")
        self.assertFalse(self.node().isHidden())
        self.assertTrue(self.node().isExpanded())

    def test_its_menu(self) -> None:
        self.notebook("One")
        menus = []
        with patch.object(QMenu, "exec", lambda menu, *_: menus.append([action.text() for action in menu.actions() if action.text()])):
            for name in ("UserData", "One"):
                self.tree.scrollToItem(self.node(name))
                self.window.workspace._show_data_context_menu(self.tree.visualItemRect(self.node(name)).center())
        self.assertEqual(menus, [["Remove UserData…"], ["Open", "Rename", "Remove…"]])

    def test_another_experiment(self) -> None:
        self.notebook("One")
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
            self.window.create_new_experiment()
        self.assertNotIn("UserData", self.names())


class AsAPersonWouldTests(UserDataTests):
    """With real clicks and keys."""

    def shown(self) -> None:
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()

    def at(self, name: str):
        self.tree.scrollToItem(self.node(name))
        return self.tree.visualItemRect(self.node(name)).center()

    def test_a_double_click_opens_and_closes_a_folder(self) -> None:
        self.notebook("One")
        self.window._refresh_browser()
        self.shown()
        before = self.node().isExpanded()
        for expected in (not before, before):
            port = self.tree.viewport()
            QTest.mouseClick(port, Qt.MouseButton.LeftButton, pos=self.at("UserData"))
            QTest.mouseDClick(port, Qt.MouseButton.LeftButton, pos=self.at("UserData"))
            self.app.processEvents()
            self.assertEqual(self.node().isExpanded(), expected)

    def test_tab_from_a_name_to_the_next_one(self) -> None:
        first, second = self.notebook("One"), self.notebook("Two")
        self.shown()
        self.tree.setFocus()
        self.tree.setCurrentItem(self.node("One"))
        self.window.workspace.rename_selected()
        editor = self.tree.findChild(QLineEdit)
        self.assertIsNotNone(editor)
        editor.setText("Uno")
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        QTest.qWait(50)
        self.assertEqual(first.title, "Uno")
        if self.tree.row_being_named() is not None:  # the editor of the next row goes on
            editor = next(one for one in self.tree.findChildren(QLineEdit) if one.isVisible())
            editor.setText("Due")
            QTest.keyClick(editor, Qt.Key.Key_Return)
            self.assertTrue(self._wait_until(lambda: second.title == "Due"))
        self.assertTrue(self._wait_until(lambda: self.node(first.title) is not None and self.node(second.title) is not None))

    def test_a_title_typed_in_its_window(self) -> None:
        made = self.notebook("One")
        self.window.show_notebook(made.notebook_id)
        self.window.notebook_windows[made.notebook_id].title_edit.setText("Beamtime May")
        self.window._commit_open_notebooks()
        self.assertIsNotNone(self.node("Beamtime May"))

    def test_the_order_that_the_column_titles_show(self) -> None:
        for title in ("Zeta", "Alpha", "Mid 10", "Mid 2"):
            self.notebook(title)
        names = lambda: [self.node().child(row).text(0) for row in range(4)]  # noqa: E731
        workspace = self.window.workspace
        for mode, descending, expected in (
            ("name", False, ["Alpha", "Mid 2", "Mid 10", "Zeta"]), ("name", True, ["Zeta", "Mid 10", "Mid 2", "Alpha"]),
            ("added", False, ["Zeta", "Alpha", "Mid 10", "Mid 2"]), ("insertion", False, ["Zeta", "Alpha", "Mid 10", "Mid 2"]),
        ):
            workspace.set_sort(mode, descending)
            self.assertEqual(names(), expected, mode)

    def test_several_rows_and_the_datasets_beside_them(self) -> None:
        made = [self.notebook(title) for title in ("One", "Two", "Three")]
        told = []
        self.window.workspace.selection_changed.connect(told.append)
        self.tree.clearSelection()
        self.tree.setCurrentItem(self.node("Two"))
        self.window.workspace._browser_items[self.item_id].setSelected(True)
        self.window.save_notebook(made[0].notebook_id, "One", "x")
        self.assertEqual(self.window.workspace.selected_item_ids(), [self.item_id])
        self.assertTrue(self.node("Two").isSelected())
        self.tree.clearSelection()
        for name in ("Two", "Three"):
            self.node(name).setSelected(True)
        self.tree.setCurrentItem(self.node("Three"), 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as asked:
            self.window.workspace.remove_selected()
        self.assertIn("2 notebooks: Three, Two", asked.call_args.args[2].replace("Two, Three", "Three, Two"))
        self.assertEqual([one.title for one in self.window.experiment.notebooks()], ["One"])

    def test_all_rows_chosen_is_the_whole_folder(self) -> None:
        for title in ("One", "Two"):
            self.notebook(title)
        for name in ("One", "Two"):
            self.node(name).setSelected(True)
        self.tree.setCurrentItem(self.node("Two"), 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        with patch.object(app_user_data, "run_dialog", return_value=False) as asked:
            self.window.workspace.remove_selected()
        self.assertEqual((asked.call_count, len(self.window.experiment.notebooks())), (1, 2))

    def test_return_opens_and_the_menu_after_a_new_list(self) -> None:
        made = self.notebook("One")
        self.tree.setCurrentItem(self.node("One"))
        self.window.workspace.display_selected_items()
        self.assertTrue(self.window.notebook_windows[made.notebook_id].isVisible())
        with patch.object(QMenu, "exec", lambda menu, *_: (
            self.window._refresh_browser(), next(one for one in menu.actions() if one.text() == "Rename").trigger()
        )):
            self.window.workspace._show_data_context_menu(self.at("One"))
        self.assertIsNotNone(self.tree.row_being_named())

    def test_as_it_was_when_the_data_browser_comes_back(self) -> None:
        self.notebook("One")
        self.tree.setCurrentItem(self.node("One"))
        self.window._selected_before = (self.window.workspace.selected_node(), self.window.workspace.selected_item_ids())
        self.window.workspace.select_datasets([self.item_id])
        self.window.show_data_browser()
        self.assertEqual(self.window.workspace.selected_node()[0], "userdata_row")

    def test_a_whole_experiment_brings_its_notebooks(self) -> None:
        other = Experiment()
        other.add_stack(ImageStack(np.ones((1, 5, 6)), name="b"), name="b")
        other.add_notebook("Theirs", "text").created_utc = "2025-01-02T03:04:05+00:00"
        experiment = self.window.experiment
        self.window._merge_imported_experiment_nodes(
            other, source_path=Path("x.h5"), target_folder_id=experiment.root_folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
        )
        self.assertEqual([(one.title, one.text, one.created_utc[:4]) for one in experiment.notebooks()], [("Theirs", "text", "2025")])

    def test_a_whole_experiment_brings_the_note_of_its_top_folder(self) -> None:
        other, experiment = Experiment(), self.window.experiment
        other.set_folder_note(other.root_folder_id, "ring current was low")
        root = experiment.get_folder(experiment.root_folder_id)
        experiment.set_folder_note(root.folder_id, "mine")
        for _twice in range(2):
            self.window._merge_imported_experiment_nodes(
                other, source_path=Path("x.h5"), target_folder_id=root.folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
            )
        self.assertEqual(root.note, "mine\n\nring current was low")


# (The others run in UserDataTests.)
for _name in [name for name in dir(UserDataTests) if name.startswith("test_")]:
    setattr(AsAPersonWouldTests, _name, vars(AsAPersonWouldTests).get(_name))


class FigureRowTests(UserDataTests):
    def test_figures_are_rows_too(self) -> None:
        figure = self.window.experiment.add_figure("Figure 1", {"panels": []})
        self.window.figures_changed.emit()
        self.assertEqual([self.node().child(0).text(column) for column in (0, 3)], ["Figure 1", "figure"])
        self.node("Figure 1").setText(0, "Domains")
        self.assertTrue(self._wait_until(lambda: self.window.experiment.get_figure(figure.figure_id).title == "Domains"))
        self.assertTrue(self._wait_until(lambda: self.node("Domains") is not None))
        self.tree.itemDoubleClicked.emit(self.node("Domains"), 0)
        self.assertTrue(self.window.figure_windows[figure.figure_id].isVisible())
        self.tree.setCurrentItem(self.node("Domains"))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as asked:
            self.window.workspace.remove_selected()
        self.assertEqual(asked.call_count, 1)
        self.assertIn("Remove the figure 'Domains'?", asked.call_args.args[2])
        self.assertEqual(self.window.experiment.figures(), [])
        self.assertNotIn("UserData", self.names())

    def test_a_whole_experiment_brings_its_figures(self) -> None:
        other = Experiment()
        item = other.add_stack(ImageStack(np.ones((1, 5, 6)), name="b"), name="b")
        other.add_figure("Theirs", {"panels": [{"item_id": item.item_id}]})
        experiment = self.window.experiment
        self.window._merge_imported_experiment_nodes(
            other, source_path=Path("x.h5"), target_folder_id=experiment.root_folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
        )
        brought = next(one for one in experiment.items() if one.name == "b")
        self.assertEqual(experiment.figures()[0].record["panels"][0]["item_id"], brought.item_id)


for _name in [name for name in dir(UserDataTests) if name.startswith("test_")]:
    setattr(FigureRowTests, _name, None)


class TextTests(unittest.TestCase):
    def test_what_would_be_lost(self) -> None:
        notebook, figure = row("notebook"), row("figure")
        for rows, text in (
            ([notebook], "1 notebook"), ([notebook] * 2 + [figure], "2 notebooks and 1 figure"),
            ([row("scan notes", "12 scan notes"), notebook, figure, figure], "12 scan notes, 1 notebook and 2 figures"),
        ):
            self.assertEqual(counted_text(rows), text)

    def test_the_dialog(self) -> None:
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        dialog = RemoveUserDataDialog("2 notebooks", "ScanNotes.csv stays.")
        self.assertTrue(dialog.btn_cancel.isDefault())
        dialog.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
