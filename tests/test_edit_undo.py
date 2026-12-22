"""Edit > Undo and Redo act on the window in front: the typing in a text
field, the drawing, Peak fitting, the XMCD sum rules, the view of an image
or graph, or the Data Browser's last move. The entries name what they
would undo while the menu is open, and hold ⌘Z and ⇧⌘Z for every window
while it is closed."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLineEdit, QMessageBox, QVBoxLayout, QWidget

from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.sum_rules_window import SumRulesWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_peak_fit import au4f
from tests.test_sum_rules import fe_spectra


class EditUndoTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.others: list[QWidget] = []

    def tearDown(self) -> None:
        dispose(*self.others)
        super().tearDown()

    def front(self, window, focus=None):
        return patch.multiple(
            self.window,
            _front_window=lambda: window,
            _focused_widget=lambda: focus,
        )

    def entries(self, window, focus=None) -> tuple[str, str]:
        """Undo and Redo as the open menu shows them ('(off)': greyed)."""
        with self.front(window, focus):
            self.window.edit_menu.aboutToShow.emit()
            shown = tuple(
                action.text() + ("" if action.isEnabled() else " (off)")
                for action in (self.window.action_undo, self.window.action_redo)
            )
            self.window.edit_menu.aboutToHide.emit()
        return shown

    def undo(self, window, focus=None) -> None:
        with self.front(window, focus):
            self.window.action_undo.trigger()

    def redo(self, window, focus=None) -> None:
        with self.front(window, focus):
            self.window.action_redo.trigger()

    def show_image(self):
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.linspace(0.0, 1.0, 40 * 60).reshape(1, 40, 60), name="image")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return item_id, display

    def peak_fit_window(self) -> PeakFitWindow:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        self.others.append(window)
        return window

    def test_the_entries_and_their_keys(self) -> None:
        texts = [
            "-" if action.isSeparator() else action.text()
            for action in self.window.edit_menu.actions()
        ]
        self.assertEqual(texts[:3], ["Undo", "Redo", "-"])
        self.assertEqual(
            self.window.action_undo.shortcut(),
            QKeySequence(QKeySequence.StandardKey.Undo),
        )
        self.assertEqual(
            self.window.action_redo.shortcut(),
            QKeySequence(QKeySequence.StandardKey.Redo),
        )
        # Nothing in front: greyed while the menu is open, and the keys are
        # free again once it closes.
        self.assertEqual(self.entries(None), ("Undo (off)", "Redo (off)"))
        self.assertTrue(self.window.action_undo.isEnabled())
        self.assertTrue(self.window.action_redo.isEnabled())
        plain = QWidget()
        self.others.append(plain)
        self.assertEqual(self.entries(plain), ("Undo (off)", "Redo (off)"))
        self.undo(plain)  # nothing happens

    def test_the_data_browser_undoes_its_last_move(self) -> None:
        destination = self.window.experiment.create_folder("Destination")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="movable")
        )
        parent = self.window.experiment.get(item_id).parent_id
        self.window.move_experiment_item(item_id, destination.folder_id)
        self.assertEqual(self.entries(self.window), ("Undo Move", "Redo (off)"))
        self.undo(self.window)
        self.assertEqual(self.window.experiment.get(item_id).parent_id, parent)
        self.assertEqual(self.entries(self.window), ("Undo (off)", "Redo (off)"))

    def test_undoing_a_move_gives_the_old_names_back(self) -> None:
        experiment = self.window.experiment
        first = experiment.create_folder("A").folder_id
        second = experiment.create_folder("B").folder_id

        def add(name: str, folder_id: str) -> str:
            return experiment.add_stack(
                ImageStack(np.zeros((1, 2, 2)), name=name), parent_id=folder_id
            ).item_id

        moved = [add(name, first) for name in ("xmcd", "xas", "xmld")]
        for name in ("xmcd", "xas", "xmld"):
            add(name, second)
        self.window._refresh_browser()
        display = self.window.display_experiment_item(moved[0])

        def paths() -> list[str]:
            return [experiment.item_path(item_id) for item_id in moved]

        self.window.move_experiment_item(moved[0], second)
        self.assertEqual(paths()[0], "root/B/xmcd_0")
        self.undo(self.window)
        self.assertEqual(paths()[0], "root/A/xmcd")
        self.assertEqual(display.windowTitle(), "xmcd")

        # Several; one renamed since, and the old name of another one taken.
        self.window.move_experiment_items(moved, second)
        self.assertEqual(paths(), ["root/B/xmcd_0", "root/B/xas_0", "root/B/xmld_0"])
        experiment.rename_item(moved[1], "good one")
        add("xmld", first)
        self.undo(self.window)
        self.assertEqual(paths(), ["root/A/xmcd", "root/A/good one", "root/A/xmld_0"])

    def test_undo_move_goes_on_past_a_dataset_that_may_not_move(self) -> None:
        experiment = self.window.experiment
        folder = experiment.create_folder("F").folder_id
        ids = {
            name: self.window.add_stack_to_experiment(
                ImageStack(np.zeros((1, 2, 2)), name=name)
            )
            for name in ("A", "B", "C")
        }
        self.window.move_experiment_items(list(ids.values()), folder)
        experiment.create_backup(ids["B"])  # B may not move while it has one
        self.window._refresh_browser()
        with patch.object(QMessageBox, "warning") as warning:
            self.undo(self.window)
        warning.assert_not_called()  # said in the status bar
        paths = {name: experiment.item_path(i) for name, i in ids.items()}
        self.assertEqual(paths, {"A": "root/A", "B": "root/F/B", "C": "root/C"})
        message = self.window.statusBar().currentMessage()
        self.assertIn("Restored 2 dataset move(s).", message)
        self.assertIn("B stays: Remove the dataset backup", message)
        # The Data Browser shows A and C back in root.
        tree = self.window.workspace.data_tree
        top_names = [tree.topLevelItem(0).child(i).text(0).split("  ")[0]
                     for i in range(tree.topLevelItem(0).childCount())]
        self.assertIn("A", top_names)
        self.assertIn("C", top_names)
        # B's move can still be undone, once its backup is gone.
        self.assertEqual(self.entries(self.window)[0], "Undo Move")
        experiment.remove(experiment.backup_for(ids["B"]).item_id)
        self.undo(self.window)
        self.assertEqual(experiment.item_path(ids["B"]), "root/B")
        self.assertEqual(self.entries(self.window)[0], "Undo (off)")

    def test_undo_move_of_a_folder_removed_since(self) -> None:
        experiment = self.window.experiment
        for removed in ("moved", "new parent", "old parent"):
            old_parent = experiment.create_folder("P").folder_id
            moved = experiment.create_folder("F", parent_id=old_parent).folder_id
            new_parent = experiment.create_folder("G").folder_id
            self.window._refresh_browser()
            self.window.move_experiment_folder(moved, new_parent)
            experiment.remove_folder(
                {"moved": moved, "new parent": new_parent,
                 "old parent": old_parent}[removed]
            )
            self.window._refresh_browser()
            self.window.undo_last_move()  # raised KeyError
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "The folder move can no longer be undone.",
                removed,
            )
            self.assertEqual(self.entries(self.window)[0], "Undo (off)")
            for folder_id in (old_parent, new_parent):
                if experiment.get_folder(folder_id) is not None:
                    experiment.remove_folder(folder_id)

    def test_a_new_experiment_forgets_the_last_move(self) -> None:
        destination = self.window.experiment.create_folder("Destination")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="movable")
        )
        self.window.move_experiment_item(item_id, destination.folder_id)
        self.assertEqual(self.entries(self.window)[0], "Undo Move")
        with patch.object(
            self.window, "_confirm_replace_experiment_with_unsaved_changes",
            return_value=True,
        ):
            self.window.create_new_experiment()
        self.assertEqual(self.entries(self.window), ("Undo (off)", "Redo (off)"))

    def test_peak_fitting_in_front_gets_undo_not_a_waiting_move(self) -> None:
        destination = self.window.experiment.create_folder("Destination")
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 2, 2)), name="movable")
        )
        self.window.move_experiment_item(item_id, destination.folder_id)
        fit = self.peak_fit_window()
        self.assertIsNotNone(fit.add_element_line("Au", "4f"))
        self.assertEqual(len(fit.model.components), 1)
        self.assertEqual(self.entries(fit), ("Undo Fit Change", "Redo (off)"))
        self.undo(fit)
        self.assertEqual(len(fit.model.components), 0)
        self.assertEqual(  # the move waits for the Data Browser
            self.window.experiment.get(item_id).parent_id, destination.folder_id
        )
        self.assertEqual(self.entries(fit), ("Undo (off)", "Redo Fit Change"))
        self.redo(fit)
        self.assertEqual(len(fit.model.components), 1)

    def test_the_sum_rules_undo_their_own_steps(self) -> None:
        app_settings().remove("sum_rules")
        self.addCleanup(app_settings().remove, "sum_rules")
        rules = SumRulesWindow()
        self.others.append(rules)
        rules.set_sources(
            [("a", "Fe_plus"), ("b", "Fe_minus")], "a", "b",
            [("image", "Whole image")], "image",
        )
        x, w1, w2 = fe_spectra(noise=0.004, seed=2)
        rules.set_spectra(x, w1, w2, names=("Fe_plus", "Fe_minus"), region_text="")
        post = rules.settings.steps.post
        rules.set_point(3, post - 1.5)
        rules.refresh()
        self.assertEqual(self.entries(rules)[0], "Undo Sum Rules Change")
        self.undo(rules)
        self.assertAlmostEqual(rules.settings.steps.post, post)
        self.assertEqual(self.entries(rules)[1], "Redo Sum Rules Change")
        self.redo(rules)
        self.assertAlmostEqual(rules.settings.steps.post, post - 1.5)

    def test_drawing_while_the_drawing_tools_are_open(self) -> None:
        _item_id, display = self.show_image()
        layer = display.viewer.drawing_layer
        self.window.run_command("drawing_tools")
        palette = self.window.drawing_palette
        self.assertTrue(palette.isVisible())
        layer.add_record(
            {"kind": "rectangle", "pin": "window", "points": [[0.4, 0.4], [0.6, 0.6]]}
        )
        self.assertEqual(len(layer.records()), 1)
        for front in (display, palette):  # the image, or the tools' panel
            self.assertEqual(self.entries(front), ("Undo Drawing", "Redo (off)"))
        self.undo(palette)
        self.assertEqual(layer.records(), [])
        self.assertEqual(self.entries(display), ("Undo (off)", "Redo Drawing"))
        self.redo(display)
        self.assertEqual(len(layer.records()), 1)

    def test_an_image_or_graph_goes_back_to_its_previous_view(self) -> None:
        _item_id, display = self.show_image()
        controller = display.viewer.marquee
        view_box = controller.view_box
        before = view_box.viewRange()
        controller.push_history()
        view_box.setRange(xRange=(5, 15), yRange=(5, 15), padding=0)
        self.assertEqual(self.entries(display), ("Undo View Change", "Redo (off)"))
        self.undo(display)
        np.testing.assert_allclose(view_box.viewRange(), before, atol=1e-6)
        self.assertEqual(self.entries(display), ("Undo (off)", "Redo (off)"))

    def test_typing_in_a_text_field_of_the_front_window(self) -> None:
        form = QWidget()
        self.others.append(form)
        edit = QLineEdit(form)
        QVBoxLayout(form).addWidget(edit)
        form.show()
        QTest.keyClicks(edit, "Fe")
        self.assertEqual(self.entries(form, edit), ("Undo Typing", "Redo (off)"))
        self.undo(form, edit)
        self.assertNotEqual(edit.text(), "Fe")
        self.redo(form, edit)
        self.assertEqual(edit.text(), "Fe")
        # A field of another window is not the front window's typing.
        self.assertEqual(self.entries(QWidget(), edit), ("Undo (off)", "Redo (off)"))


if __name__ == "__main__":
    unittest.main()
