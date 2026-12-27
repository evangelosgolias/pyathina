"""The macros in the Scripts menu, the window a macro's arguments make, runs for many files
and My Macros (pyathina.app_macros, pyathina.macro_windows)."""

from __future__ import annotations

import signal
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QMimeData, QPointF, Qt, QTimer, QUrl
from PyQt6.QtGui import QDropEvent, QTextCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from pyathina import app_macros
from pyathina.experiment import Experiment
from pyathina.image_export import export_image_item
from pyathina.macro_windows import CodeEditor, MacroDialog, PythonHighlighter, summary
from pyathina.macros import FIRST_TEXT, Dataset, Outcome, arguments_of
from pyathina.ui_features import CommandPaletteDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_console_steps import SHIFTS, frames, stack_of

TEXT = '''
def averaged(file, method="Correlation", reference=0):
    """Load a stack, correct its drift and keep the average."""
    return Average(Drift(Load(file), method, reference))

def ratio(first, second, gain=2.0, offset=None):
    """gain * first / second

    gain: how much."""
    return gain * first / second + (offset or 0)

def plus_one(stack):
    return stack + 1

def pair(plus_file, minus_file, flat_file=None):
    return XMCD(Load(plus_file), Load(minus_file))

def region_mean(stack, x, y, width, height):
    return Spectrum(stack, x, y, width, height)

def nothing():
    print("done it")

def endless(stack):
    while True:
        try:
            n = 1
        except Exception:
            pass

def broken(stack):
    n = 1
    return n / 0
'''


class MacroCase(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.window.macro_file.path = self.folder / "macros.py"
        self.window.macro_file._seen = None
        self.window.macro_file.write(TEXT)
        self.addCleanup(self._close_macros)

    def _close_macros(self) -> None:
        for window in [*self.window.macro_results_windows, self.window.macros_window]:
            if window is not None:
                window.close()

    def add(self, name: str, values=None):
        values = np.arange(24.0).reshape(2, 3, 4) + 1 if values is None else values
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack_of(values, name)))

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def asked(self, name: str, **values):
        """The macro's window, filled and Run pressed."""
        def fill(dialog) -> bool:
            for key, value in values.items():
                dialog.fields[key].set_value(value)
            self.missing = dialog.missing()
            self.button, self.note, self.call = dialog.btn_run.text(), dialog.note.text(), ""
            if not self.missing:
                self.call = dialog.call()
            return not self.missing

        self.boxes = []
        with patch.object(app_macros, "run_dialog", fill), patch.object(
            QMessageBox, "exec", lambda box: self.boxes.append((box.text(), box.informativeText())) or 0
        ):
            return self.window.run_macro(name)

    def file(self, name: str, shifts=SHIFTS) -> Path:
        path = self.folder / name
        item = Experiment().add_stack(stack_of(frames(shifts), path.stem))
        export_image_item(item, path, format_name="TIFF", scope="stack")
        return path

    def said(self) -> str:
        return self.window.statusBar().currentMessage()


class MenuTests(MacroCase):
    def entries(self) -> list[str]:
        """What the Scripts menu has between its two lines."""
        self.window.scripts_menu.aboutToShow.emit()
        texts = ["-" if action.isSeparator() else action.text() for action in self.window.scripts_menu.actions() if action.isVisible()]
        self.assertEqual(texts[:4], ["Notebooks", "My Macros…", "From History…", "-"])
        self.assertEqual(texts[-2:], ["Python Console", "Jupyter Kernel"])
        between = texts[4:-2]
        self.assertEqual(between[-1:], ["-"] if between else [])
        return between[:-1]

    def test_the_macros_are_the_entries_as_the_file_is_now(self) -> None:
        macros = ["averaged…", "ratio…", "plus_one…", "pair…", "region_mean…", "nothing", "endless…", "broken…"]
        self.assertEqual(self.entries(), macros)
        self.window.macro_file.write("def other(): pass\n")
        self.assertEqual(self.entries(), ["other"])
        self.window.macro_file.write("def other(: pass\n")
        entries = self.entries()
        self.assertTrue(entries[0].startswith("macros.py has a mistake, line 1:"), entries)
        self.window.macro_file.path.unlink()
        self.assertEqual(self.entries(), [])  # (and no file is made for a look)
        self.assertFalse(self.window.macro_file.exists())

    def test_search_commands_finds_them_and_runs_them(self) -> None:
        dialog = CommandPaletteDialog(self.window._commands_to_search(), set(), [], self.window)
        self.addCleanup(dialog.deleteLater)

        def first(query: str) -> str:
            dialog.search.setText(query)
            return dialog._id(dialog.results.topLevelItem(0))

        self.assertEqual(first("averaged"), "macro:averaged")
        self.assertEqual(first("plus one"), "macro:plus_one")
        self.assertEqual(first("average"), "average")  # athina's own
        self.assertEqual(first("macro"), "action_my_macros")
        self.assertEqual(first("batch processing"), "action_my_macros")
        with patch.object(self.window, "run_macro") as run:
            self.window.run_command("macro:ratio")
        run.assert_called_once_with("ratio")
        self.window.macro_file.write("")
        self.window.run_command("macro:ratio")  # no longer there: nothing happens
        self.window._rebuild_command_menus()  # (it is among the recent ones)

    def test_a_macro_without_arguments_runs_at_once(self) -> None:
        with patch.object(app_macros, "run_dialog", side_effect=AssertionError("asked")):
            self.assertTrue(self.window.run_macro("nothing"))
        self.assertEqual(self.said(), "nothing: done (done it)")


class DialogTests(MacroCase):
    def dialog(self, name: str, before=None) -> MacroDialog:
        file = self.window.macro_file
        dialog = MacroDialog(file.macro(name), arguments_of(file.function(name)), self.window._macro_context(), before)
        self.addCleanup(dispose, dialog)
        return dialog

    def test_files_are_added_taken_out_and_dropped(self) -> None:
        dialog = self.dialog("averaged")
        self.assertFalse(dialog.btn_run.isEnabled())
        self.assertEqual(dialog.note.text(), "file: choose a file.")
        files = dialog.fields["file"]
        with patch.object(QFileDialog, "getOpenFileNames", return_value=(["/a/1.tif", "/a/2.tif"], "")):
            files.btn_browse.click()
            files.btn_browse.click()  # the same again: once each
        self.assertEqual(files.paths(), [str(Path("/a/1.tif")), str(Path("/a/2.tif"))])
        self.assertEqual(dialog.btn_run.text(), "Run for 2 Files")
        self.assertIn("listed at the end", dialog.note.text())
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(self.folder / "3.tif")), QUrl("https://example.org/4.tif")])
        files.dropEvent(QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        ))
        self.assertEqual([Path(path).name for path in files.paths()], ["1.tif", "2.tif", "3.tif"])
        files.list.item(1).setSelected(True)
        dialog.show()
        files.list.setFocus()
        QTest.keyClick(files.list, Qt.Key.Key_Backspace)
        self.assertEqual([Path(path).name for path in files.paths()], ["1.tif", "3.tif"])
        runs = dialog.runs()
        self.assertEqual([values["file"].name for _label, values in runs], ["1.tif", "3.tif"])
        self.assertEqual(runs[0][1]["method"], "Correlation")
        files.btn_clear.click()
        self.assertFalse(dialog.btn_run.isEnabled())

    def test_two_files_of_one_run(self) -> None:
        plus, minus = self.file("a.tif"), self.file("b.tif", SHIFTS[::-1])
        self.assertTrue(self.asked("pair", plus_file=[plus], minus_file=minus))
        self.assertEqual((self.boxes, self.names()), ([], ["a_pair"]))
        self.assertEqual(self.call, f"Run('pair', {str(plus)!r}, {str(minus)!r})")
        first, second = (frames(shifts).astype(float) for shifts in (SHIFTS, SHIFTS[::-1]))
        np.testing.assert_allclose(
            self.window.experiment.items()[0].stack.data, (first - second) / (first + second), atol=1e-6
        )
        self.asked("pair", plus_file=[plus])
        self.assertEqual(self.missing, "minus_file: choose a file.")

    def test_lists_of_files_go_together_pair_by_pair(self) -> None:
        files = {name: self.file(name, shifts) for name, shifts in (
            ("p2.tif", SHIFTS), ("p10.tif", SHIFTS / 2), ("m2.tif", SHIFTS / 3), ("m10.tif", SHIFTS / 4),
        )}
        dialog = self.dialog("pair")
        dialog.fields["plus_file"].add([files["p10.tif"], files["p2.tif"]])  # (2 comes before 10)
        dialog.fields["minus_file"].add([files["m2.tif"]])
        self.assertEqual(dialog.btn_run.text(), "Run for 2 Pairs")  # one for all
        self.assertTrue(dialog.note.text().startswith("p2.tif with m2.tif, p10.tif with m2.tif."), dialog.note.text())
        self.assertEqual(
            dialog.call(), f"Run('pair', [{str(files['p2.tif'])!r}, {str(files['p10.tif'])!r}], {str(files['m2.tif'])!r})"
        )
        dialog.fields["minus_file"].add([files["m10.tif"]])
        self.assertTrue(dialog.note.text().startswith("p2.tif with m2.tif, p10.tif with m10.tif."), dialog.note.text())
        self.assertRegex(dialog.call(), r"^Run\('pair', \[.*\], \[.*\]\)$")
        self.asked("pair", **{name: dialog.fields[name].value() for name in ("plus_file", "minus_file")})
        self.assertEqual(self.names(), ["p2_pair", "p10_pair"])
        for item, (one, other) in zip(self.window.experiment.items(), ((SHIFTS, SHIFTS / 3), (SHIFTS / 2, SHIFTS / 4))):
            first, second = frames(one).astype(float), frames(other).astype(float)
            np.testing.assert_allclose(item.stack.data, (first - second) / (first + second), atol=1e-6)
        dialog.fields["plus_file"].add([self.folder / "p11.tif"])
        self.assertFalse(dialog.btn_run.isEnabled())
        self.assertEqual(dialog.note.text(), "They go together one by one: there are 3 in plus_file and 2 in minus_file.")

    def test_datasets_come_from_the_selection_in_its_order(self) -> None:
        a, b, c = (self.add(name) for name in ("a", "b 1", "c"))
        self.window.workspace.select_datasets([c.item_id, a.item_id])
        dialog = self.dialog("ratio")
        values = dialog.values()
        self.assertEqual((values["first"].name, values["second"].name), ("c", "a"))
        self.assertEqual((values["gain"], values["offset"]), (2.0, None))
        self.assertEqual(dialog.call(), "Run('ratio', c, a)")
        # One dataset wanted and three selected: a run for each.
        self.window.workspace.select_datasets([a.item_id, b.item_id, c.item_id])
        dialog = self.dialog("plus_one")
        self.assertEqual(dialog.btn_run.text(), "Run for 3 Datasets")
        self.assertEqual(dialog.call(), "Run('plus_one', [a, W('b 1'), c])")
        dialog.fields["stack"].box.setCurrentIndex(2)
        self.assertEqual((dialog.btn_run.text(), dialog.runs()[0][1]["stack"].name), ("Run", "b 1"))

    def test_a_value_can_be_typed(self) -> None:
        self.add("a")
        dialog = self.dialog("ratio")
        box = dialog.fields["second"].box
        for typed, value in (("3.5", 3.5), ("a", "a"), ("A", "a"), ("'text'", "text"), ("[1, 2]", [1, 2])):
            box.setEditText(typed)
            found = dialog.fields["second"].value()
            self.assertEqual(found.name if isinstance(found, Dataset) else found, value)
        box.setEditText("nowhere")
        self.assertIn("there is no dataset nowhere", dialog.missing())
        self.assertFalse(dialog.btn_run.isEnabled())
        box.setEditText("")
        self.assertIn("second: choose a dataset", dialog.missing())

    def test_the_region_drawn_on_the_image(self) -> None:
        values = frames()
        item = self.add("w", values)
        self.assertFalse(self.dialog("region_mean").btn_region.isEnabled())
        self.window.display_experiment_item(item.item_id)
        self.window._set_active_window(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        # (0.05 µm a pixel: columns 20 to 39, rows 30 to 59)
        display.viewer.set_roi(20 * 0.05 - 0.025, 30 * 0.05 - 0.025, 20 * 0.05, 30 * 0.05)
        display.viewer.show_roi(True)
        dialog = self.dialog("region_mean")
        self.assertEqual([one.kind for one in dialog.arguments], ["dataset", "whole", "whole", "whole", "whole"])
        self.assertEqual(dialog.btn_region.text(), "Take the Region of w")
        dialog.btn_region.click()
        given = dialog.values()
        self.assertEqual([given[name] for name in ("x", "y", "width", "height")], [20, 30, 20, 30])
        self.asked("region_mean", **{name: given[name] for name in ("x", "y", "width", "height")})
        curve = self.window.experiment.items()[-1]
        np.testing.assert_allclose(curve.profile.values, values[:, 30:60, 20:40].mean(axis=(1, 2), dtype=float), rtol=1e-6)
        self.assertIsNone(self.dialog("ratio").btn_region)

    def test_numbers_are_as_they_are_typed(self) -> None:
        box = self.dialog("ratio").fields["gain"].box
        self.assertEqual(box.text(), "2.0")
        for typed, value in (("778.1", 778.1), ("1e-12", 1e-12), ("-0.000123456789", -0.000123456789), ("3", 3.0)):
            box.selectAll()
            QTest.keyClicks(box.lineEdit(), typed)
            box.interpretText()
            self.assertEqual((box.value(), float(box.text())), (value, value))

    def test_what_was_given_is_there_the_next_time(self) -> None:
        self.add("a")
        self.window.workspace.select_datasets([self.window.experiment.items()[0].item_id])
        self.asked("ratio", second=4, gain=7.5)
        seen = []

        def look(dialog) -> bool:
            seen.append((dialog.fields["gain"].given(), dialog.fields["offset"].given(), dialog.missing()))
            return False

        with patch.object(app_macros, "run_dialog", look):
            self.window.run_macro("ratio")
            # A default that was changed in the file since counts.
            self.window.macro_file.write(TEXT.replace("gain=2.0", "gain=3.0"))
            self.window.run_macro("ratio")
        self.assertEqual(seen, [(7.5, None, "second: choose a dataset."), (3.0, None, "second: choose a dataset.")])

    def test_to_console_puts_the_call_on_the_command_line(self) -> None:
        self.add("a")
        dialog = self.dialog("plus_one", {"stack": 5})
        console = self.window._console_window()
        with patch.object(self.window, "show_python_console"):
            dialog.btn_console.click()
        self.assertIn("Run('plus_one', 5)", console.input.text() + (console.ipython.input_buffer if console.ipython else ""))


class RunTests(MacroCase):
    def test_four_files_of_which_one_drifted_wildly(self) -> None:
        wild = np.array([(0.0, 0.0), (1.0, 1.0), (20.0, -2.0)])
        files = [self.file("1_CL.tif"), self.file("2_CR.tif", SHIFTS / 2), self.file("3_CL.tif", wild), self.file("4_CR.tif")]
        self.add("before")
        self.assertTrue(self.asked("averaged", file=files, method="Phase"))
        self.assertEqual((self.button, self.boxes), ("Run for 4 Files", []))
        self.assertEqual(self.names(), ["before", "1_CL_averaged", "2_CR_averaged", "4_CR_averaged"])
        self.assertEqual(self.said(), "averaged: 3 of 4 done. 1 not: the drift looks too large.")
        self.assertEqual(
            [self.window.experiment.get(one).name for one in self.window.workspace.selected_item_ids()], self.names()[1:]
        )
        window = self.window.macro_results_windows[-1]
        rows = [line.split("\t") for line in window.text().splitlines()]
        self.assertEqual([row[:2] for row in rows[1:]], [
            ["3_CL.tif", "left out"], ["1_CL.tif", "1_CL_averaged"], ["2_CR.tif", "2_CR_averaged"], ["4_CR.tif", "4_CR_averaged"],
        ])
        self.assertRegex(rows[1][2], r"^the drift found looks wrong, 20\.1 px in layer 2")
        self.assertRegex(rows[2][2], r"^largest shift 6\.\d* px \(layer 4\)$")
        # Those that were left out once more: the file and the values are there.
        seen = {}

        def look(dialog) -> bool:
            seen.update(dialog.values())
            return False

        with patch.object(app_macros, "run_dialog", look):
            window.btn_again.click()
        self.assertEqual(([path.name for path in seen["file"]], seen["method"]), (["3_CL.tif"], "Phase"))
        self.assertIsNone(self.window._macro_progress)
        self.assertEqual(self.window._chunk_runs, 0)

    def test_a_loop_without_an_end_can_be_cancelled(self) -> None:
        item = self.add("a")
        self.window.workspace.select_datasets([item.item_id])
        before = signal.getsignal(signal.SIGINT)
        said = []

        def press() -> None:
            progress = self.window._macro_progress
            if progress is None or not progress.isVisible():
                QTimer.singleShot(50, press)
                return
            said.append(progress.labelText())
            progress.request_stop()

        QTimer.singleShot(50, press)
        begun = time.monotonic()
        self.asked("endless")
        self.assertLess(time.monotonic() - begun, 15)
        self.assertEqual((said, self.said()), (["endless"], "endless: cancelled, nothing was changed."))
        self.assertIs(signal.getsignal(signal.SIGINT), before)
        self.assertEqual(self.names(), ["a"])
        self.assertFalse(self.window._console_window().busy)

    def test_cancel_leaves_the_rest_of_the_files(self) -> None:
        files = [self.file(f"{number}.tif") for number in range(3)]
        real, seen = app_macros.run, []

        def once(console, file, name, values, label, **options):
            seen.append(label.name)
            outcome = real(console, file, name, values, label, **options)
            self.window._macro_progress.request_stop()
            return outcome

        with patch.object(app_macros, "run", once):
            self.asked("averaged", file=files)
        self.assertEqual((seen, self.names()), (["0.tif"], ["0_averaged"]))
        self.assertEqual(self.said(), "averaged: 1 of 3 done. 2 not run: cancelled.")

    def test_an_error_says_its_line_and_leads_there(self) -> None:
        item = self.add("a")
        self.window.workspace.select_datasets([item.item_id])
        self.asked("broken")
        self.assertEqual(self.boxes, [("broken did not run to its end.", "Line 33: ZeroDivisionError: division by zero")])
        self.assertEqual(self.said(), "broken: not done, nothing was changed.")
        self.window.macro_file.write("def f(:\n")
        self.asked("f")
        self.assertIn("cannot be read", self.boxes[0][1])
        self.window.show_macros_window(1)
        self.assertEqual(self.window.macros_window.editor.textCursor().blockNumber(), 0)

    def test_no_macro_runs_beside_another_or_a_command(self) -> None:
        self.window._macro_progress = object()
        self.assertFalse(self.window.run_macro("nothing"))
        self.window._macro_progress = None
        self.window._console_window().console._running = True
        with patch.object(QMessageBox, "information") as told:
            self.assertFalse(self.window.run_macro("nothing"))
        told.assert_called_once()
        self.window._console_window().console._running = False

    def test_files_that_cannot_be_brought_stop_the_run_at_its_start(self) -> None:
        with patch.object(self.window, "_console_files_needed", side_effect=OSError("w1.tif could not be downloaded")):
            self.asked("averaged", file=[self.folder / "w1.tif"])
        self.assertEqual(self.boxes, [("averaged did not run.", "w1.tif could not be downloaded")])

    def test_the_stack_and_its_backup_go_and_only_the_average_stays(self) -> None:
        self.window.macro_file.write(
            "def average_and_delete(stack):\n    average = Average(Drift(stack))\n    KillWaves(stack)\n    return average\n"
            "def fails(stack):\n    KillWaves(stack)\n    NewDataFolder('made')\n    return 1 / 0\n"
        )
        for name in ("a", "b"):
            self.window._create_backup(self.add(name, frames()).item_id)
        both = [item.item_id for item in self.window.experiment.items() if item.kind != "backup"]
        before = [(item.name, item.kind, item.item_id) for item in self.window.experiment.items()]
        self.assertEqual(len(before), 4)
        self.window.workspace.select_datasets(both)
        self.asked("fails")
        self.assertEqual(self.said(), "fails: 0 of 2 done. 2 not: an error.")
        self.assertEqual([(item.name, item.kind, item.item_id) for item in self.window.experiment.items()], before)
        self.assertEqual([folder.name for folder in self.window.experiment.folders()], ["root"])
        self.window.workspace.select_datasets(both)
        self.asked("average_and_delete")
        self.assertEqual(self.names(), ["a_average_and_delete", "b_average_and_delete"])
        undo = self.window._console_window().console._helpers["undo"]
        undo()
        undo()
        self.assertEqual(sorted((item.name, item.item_id) for item in self.window.experiment.items()), sorted((name, item_id) for name, _kind, item_id in before))
        self.assertTrue(all(self.window.experiment.backup_for(item_id) is not None for item_id in both))

    def test_after_another_experiment_was_opened(self) -> None:
        """The console and its commands are new then; those of the macros too."""
        self.window.macro_file.write("def both(file):\n    Keep(Load(file), 'raw')\n    return Average(Load(file))\n")
        path = self.file("a.tif")
        self.asked("both", file=[path])
        self.assertEqual(self.names(), ["raw", "a_both"])
        self.window._confirm_replace_experiment_with_unsaved_changes = lambda *_: True
        self.window.create_new_experiment()
        self.assertEqual(self.names(), [])
        self.asked("both", file=[path])
        self.assertEqual((self.boxes, self.names()), ([], ["raw", "a_both"]))
        step = self.window.experiment.items()[1].stack.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(step["parameters"]["files"], [str(path)])
        self.window._console_window().console._helpers["undo"]()
        self.assertEqual(self.names(), [])

    def test_the_sentence_at_the_end(self) -> None:
        good, wild = Outcome("a"), Outcome("b", error="too far", refused=True)
        wrong, not_run = Outcome("c", error="x"), Outcome("d", error="Cancelled.", cancelled=True)
        self.assertEqual(summary([good, good]), "All 2 done.")
        self.assertEqual(
            summary([good, wild, wrong, not_run]),
            "1 of 4 done. 1 not: the drift looks too large. 1 not: an error. 1 not run: cancelled.",
        )


class MyMacrosTests(MacroCase):
    def open(self):
        self.window.show_macros_window()
        window = self.window.macros_window
        self.assertTrue(window.isVisible())
        return window

    def test_the_first_time_there_are_examples(self) -> None:
        self.window.macro_file.path.unlink()
        window = self.open()
        self.assertEqual(self.window.macro_file.path.read_text(encoding="utf-8"), FIRST_TEXT)
        names = [window.names.item(row).text() for row in range(window.names.count())]
        self.assertEqual(names, ["averaged", "spectrum_of_region", "xmcd_from_files", "xmcd_of_stacks"])
        self.assertIn("4 macros", window.lbl_state.text())

    def test_what_is_typed_is_saved_and_the_file_of_before_is_kept(self) -> None:
        window = self.open()
        self.type_into(window.editor)
        window.editor.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(window.editor, "x = 1")
        self.assertTrue(self._wait_until(lambda: self.window.macro_file.path.read_text().endswith("x = 1")))
        self.assertEqual(self.window.macro_file.path.with_suffix(".py.bak").read_text(), TEXT)
        QTest.keyClicks(window.editor, "2")
        window.close()  # at once
        self.assertTrue(self.window.macro_file.path.read_text().endswith("x = 12"))
        self.assertEqual(self.window.macro_file.path.with_suffix(".py.bak").read_text(), TEXT)

    def test_a_mistake_is_marked_and_told(self) -> None:
        window = self.open()
        window.editor.setPlainText("def one(): return 1\n\ndef two(:\n")
        window.save()
        self.assertEqual(window.editor.problem_line, 3)
        self.assertTrue(window.lbl_state.text().startswith("Line 3: "))
        self.assertFalse(window.btn_run.isEnabled())
        self.assertEqual(len(window.editor.extraSelections()), 1)
        window.editor.setPlainText("def Average(w): return w\n")
        window.save()
        self.assertIn("Average is a command of athina", window.lbl_state.text())
        self.assertEqual(window.editor.extraSelections(), [])

    def test_a_new_macro_and_the_list(self) -> None:
        window = self.open()
        window.btn_new.click()
        window.btn_new.click()
        names = [window.names.item(row).text() for row in range(window.names.count())]
        self.assertEqual(names[-2:], ["my_macro", "my_macro_2"])
        self.assertEqual(window.editor.textCursor().selectedText(), "my_macro_2")  # to be typed over
        window.names.itemClicked.emit(window.names.item(1))
        self.assertEqual(window.editor.textCursor().block().text().split("(")[0], "def ratio")
        self.assertEqual(window.current_macro(), "ratio")
        with patch.object(window, "_run") as run:
            window.btn_run.click()
        run.assert_called_once_with("ratio")

    def test_a_file_changed_by_another_program(self) -> None:
        window = self.open()
        time.sleep(0.01)
        self.window.macro_file.path.write_text("def other(): pass\n")
        window.reload()
        self.assertEqual(window.editor.toPlainText(), "def other(): pass\n")
        # Changed in both: the user is asked, and nothing is lost unasked.
        window.editor.setPlainText("def mine(): pass\n")
        time.sleep(0.01)
        self.window.macro_file.path.write_text("def theirs(): pass\n")
        with patch.object(window, "_mine_over_theirs", return_value=False) as asked:
            window.save()
        asked.assert_called_once()
        self.assertEqual(window.editor.toPlainText(), "def theirs(): pass\n")

    def type_into(self, editor) -> None:
        """Give it the keyboard: athina's one-letter keys leave it alone then."""
        window = editor.window()
        window.show()
        window.activateWindow()
        QApplication.setActiveWindow(window)
        editor.setFocus()
        self.assertTrue(self._wait_until(lambda: QApplication.focusWidget() is editor))

    def test_what_was_typed_is_not_lost_when_the_file_cannot_be_written(self) -> None:
        window = self.open()
        window.editor.setPlainText("def mine(): return 1\n")
        asked = []

        def press(button: str):
            def answer(box) -> int:
                asked.append(box.text())
                next(one for one in box.buttons() if one.text() == button).click()
                return 0

            return patch.object(QMessageBox, "exec", answer)

        with patch.object(self.window.macro_file, "write", side_effect=OSError("disk full")):
            with press("Keep Open"):
                self.assertFalse(window.close())
                self.assertFalse(self.window.close())  # nor does athina quit
            self.assertTrue(window.isVisible())
            self.assertIn("Not saved: disk full", window.lbl_state.text())
            with press("Close Without Saving"):
                self.assertTrue(window.close())
        self.assertEqual(asked, ["macros.py could not be saved."] * 3)

    def test_quitting_saves_the_last_letters(self) -> None:
        window = self.open()
        window.editor.setPlainText("def mine(): return 1\n")
        self.window._suppress_close_save_prompt = True
        self.window._closes_for_good = True
        self.window.close()
        self.assertEqual(self.window.macro_file.path.read_text(), "def mine(): return 1\n")

    def test_a_file_taken_away_leaves_the_text_in_the_window(self) -> None:
        window = self.open()
        self.window.macro_file.path.unlink()
        window.reload()  # as when the window comes to the front
        self.assertEqual(window.editor.toPlainText(), TEXT)
        self.assertIn("no longer there", window.lbl_state.text())
        self.assertFalse(self.window.macro_file.exists())
        window.editor.moveCursor(QTextCursor.MoveOperation.End)
        window.editor.insertPlainText("x = 1\n")
        window.save()
        self.assertEqual(self.window.macro_file.path.read_text(), TEXT + "x = 1\n")

    def test_the_keys_of_the_editor(self) -> None:
        editor = CodeEditor()
        self.addCleanup(dispose, editor)
        self.type_into(editor)
        QTest.keyClicks(editor, "def f(x):")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClicks(editor, "if x:  # why")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClicks(editor, "y = 1")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClick(editor, Qt.Key.Key_Backtab)
        QTest.keyClicks(editor, "return y")
        self.assertEqual(editor.toPlainText(), "def f(x):\n    if x:  # why\n        y = 1\n    return y")
        editor.selectAll()
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        self.assertEqual(editor.toPlainText().splitlines()[0], "    def f(x):")
        self.assertEqual(editor.toPlainText().splitlines()[2], "            y = 1")
        QTest.keyClick(editor, Qt.Key.Key_Backtab)
        self.assertEqual(editor.toPlainText().splitlines()[0], "def f(x):")
        editor.setPlainText("ab")
        editor.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        self.assertEqual(editor.toPlainText(), "ab  ")

    def test_the_colors_of_python(self) -> None:
        editor = CodeEditor()
        self.addCleanup(dispose, editor)
        highlighter = PythonHighlighter(editor.document(), ["Load", "Drift"])
        editor.setPlainText('def f(x):\n    """one\n    two"""\n    return Load("a#b", 12)  # Drift(3)\n')
        named = {form.foreground().color().name(): name for name, form in highlighter._formats.items()}

        def colors(line: int) -> dict[str, str]:
            block = editor.document().findBlockByNumber(line)
            found = {}
            for part in block.layout().formats():
                found[block.text()[part.start : part.start + part.length]] = named[part.format.foreground().color().name()]
            return found

        self.assertEqual(colors(0), {"def": "keyword"})
        self.assertEqual(colors(1), {'"""one': "text"})
        self.assertEqual(colors(2), {'    two"""': "text"})
        self.assertEqual(colors(3), {
            "return": "keyword", "Load": "command", '"a#b"': "text", "12": "number", "# Drift(3)": "comment",
        })
