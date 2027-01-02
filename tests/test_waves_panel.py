"""The Make/Edit data tab (Igor's Data menu): the console operations it needs
(complex Make and Redimension, Unwrap, SplitWave, Test), the commands its
dialogs build, and how Do It, To Console and Help reach the console.
Expected values follow Igor's documentation and its examples, worked out
here by hand or with numpy."""

from __future__ import annotations

import math
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QMessageBox

from pyathina import waves_dialogs as wd
from pyathina.experiment import Experiment
from pyathina.igor_runtime import IgorError
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase


class _Console(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.session = PyAthinaSession(self.experiment)
        self.console = WaveConsole(self.session, mode="igor")

    def run_lines(self, *lines: str) -> str:
        stream = StringIO()
        with redirect_stdout(stream):
            for line in lines:
                self.console.push(line)
        return stream.getvalue()

    def item(self, name: str, folder: str | None = None):
        return next(
            item for item in self.experiment.items(folder) if item.name == name
        )

    def igor(self, name: str, folder: str | None = None) -> np.ndarray:
        """Values in Igor's order: [row][column][layer][chunk]."""
        item = self.item(name, folder)
        if item.profile is not None:
            return np.asarray(item.profile.values)
        values = np.asarray(item.full_stack.data)
        if values.ndim == 4:
            return values.transpose(3, 2, 1, 0)
        if values.shape[0] == 1:
            return values[0].T
        return values.transpose(2, 1, 0)


class ComplexMakeRedimensionTests(_Console):
    def test_make_complex(self) -> None:
        self.assertEqual(self.run_lines("Make/C/N=(4,3) z = cmplx(p, -q)"), "")
        values = self.igor("z")
        self.assertEqual(values.dtype, np.complex64)
        rows, columns = np.indices((4, 3))
        np.testing.assert_array_equal(values, rows - 1j * columns)
        self.run_lines("Make/C/D/N=(2,2) zd")
        self.assertEqual(self.igor("zd").dtype, np.complex128)
        self.assertIn("complex integer waves", self.run_lines("Make/C/I/N=(2,2) zi"))
        # Complex curves (1D waves) too.
        self.assertEqual(self.run_lines("Make/C/N=5 line = cmplx(p, 2*p)"), "")
        line = self.igor("line")
        self.assertEqual(line.dtype, np.complex64)
        np.testing.assert_array_equal(line, np.arange(5) * (1 + 2j))
        self.assertEqual([item.name for item in self.experiment.items()], ["z", "zd", "line"])
        self.run_lines("Redimension/R line")
        np.testing.assert_array_equal(self.igor("line"), np.arange(5))
        self.run_lines("Redimension/C/D line", "line = cmplx(0, p)")
        np.testing.assert_array_equal(self.igor("line"), 1j * np.arange(5))
        self.assertEqual(self.igor("line").dtype, np.complex128)

    def test_redimension_between_real_and_complex(self) -> None:
        self.run_lines("Make/N=(3,2) a = p + 10*q", "Redimension/C a")
        values = self.igor("a")
        self.assertEqual(values.dtype, np.complex64)
        np.testing.assert_array_equal(values, np.add.outer(np.arange(3), 10 * np.arange(2)))
        self.run_lines("a = cmplx(p, q)", "Redimension/D a")
        self.assertEqual(self.igor("a").dtype, np.complex128)  # stays complex
        self.run_lines("Redimension/R a")  # Igor drops the imaginary part
        values = self.igor("a")
        self.assertEqual(values.dtype, np.float64)
        np.testing.assert_array_equal(values, np.add.outer(np.arange(3), 0 * np.arange(2)))
        self.assertIn("complex integer", self.run_lines("Redimension/C a", "Redimension/I a"))
        self.assertIn("not both", self.run_lines("Redimension/C/R a"))
        self.run_lines("Make/W/N=(2,2) small = 7", "Redimension/C small")
        self.assertEqual(self.igor("small").dtype, np.complex64)


class NamesWithColonsTests(_Console):
    """athina names may hold ":" (datasets named after an HDF5 path); Igor
    reads ":" as a folder separator, so a quoted name or $ string with
    ":" means the object called so when there is one, else a path."""

    def setUp(self) -> None:
        super().setUp()
        self.name = "scan.ptyr:/content/obj/S00/data"
        values = (np.arange(12.0).reshape(1, 3, 4) * (1 + 1j)).astype(np.complex64)
        self.experiment.add_stack(ImageStack(values, name=self.name), name=self.name, kind="HDF5 dataset")

    def test_commands_expressions_and_dollar_strings(self) -> None:
        quoted = f"'{self.name}'"
        self.assertEqual(self.run_lines(f"Redimension/N=(5,3) {quoted}"), "")
        self.assertEqual(self.igor(self.name).shape, (5, 3))
        self.assertEqual(self.run_lines(f"Duplicate/O {quoted}, copy1", f"copy1 = {quoted} * 2"), "")
        np.testing.assert_array_equal(self.igor("copy1"), 2 * self.igor(self.name))
        self.assertIn("1", self.run_lines(f'Print WaveExists($"{self.name}")'))
        self.assertEqual(self.run_lines(f'Redimension/N=(2,2) $"{self.name}"'), "")
        self.assertEqual(self.igor(self.name).shape, (2, 2))
        self.assertIn("no wave named 'nosuch:thing'", self.run_lines("Print 'nosuch:thing'[0]"))

    def test_a_quoted_path_still_reaches_a_folder(self) -> None:
        # The athina shortcut 'folder:wave' when no object has the whole name.
        self.assertEqual(self.run_lines("NewDataFolder sub", "Make/O 'sub:made' = 3"), "")
        self.assertEqual([item.name for item in self.experiment.items(self.experiment.folders(self.experiment.root_folder_id)[0].folder_id)], ["made"])


class UnwrapTests(_Console):
    def test_unwraps_a_wrapped_ramp(self) -> None:
        # Igor's example: a phase known modulo 2π.
        self.run_lines("Make/D/N=60 phase = mod(0.37*p, 2*pi)", "Unwrap 2*pi, phase")
        np.testing.assert_allclose(self.igor("phase"), 0.37 * np.arange(60), atol=1e-12)
        # A falling ramp and a modulus given negative.
        self.run_lines("Make/D/N=40 down = mod(-0.9*p, 2*pi)", "Unwrap -2*pi, down")
        np.testing.assert_allclose(self.igor("down"), -0.9 * np.arange(40), atol=1e-12)

    def test_missing_points_stay_and_do_not_break_the_rest(self) -> None:
        self.run_lines("Make/D/N=10 w = mod(1.5*p, 2*pi)", "w[4] = NaN", "Unwrap 2*pi, w")
        expected = 1.5 * np.arange(10)
        expected[4] = np.nan
        np.testing.assert_allclose(self.igor("w"), expected, atol=1e-12)

    def test_refusals(self) -> None:
        self.run_lines("Make/N=(3,3) image", "Make/C/N=(3,1) z", "Make/N=3 ok")
        self.assertIn("1D waves only", self.run_lines("Unwrap 2*pi, image"))
        self.assertIn("other than 0", self.run_lines("Unwrap 0, ok"))


class SplitWaveTests(_Console):
    def setUp(self) -> None:
        super().setUp()
        # Igor's example wave.
        self.run_lines("Make/N=(5,4,3,2) wave1 = p + 10*q + 100*r + 1000*s")
        p, q, r, s = np.indices((5, 4, 3, 2))
        self.expected = p + 10 * q + 100 * r + 1000 * s

    def folder(self, name: str) -> str:
        return next(folder.folder_id for folder in self.experiment.folders() if folder.name == name)

    def test_igor_examples(self) -> None:
        self.assertEqual(
            self.run_lines(
                "SplitWave/DDF=Chunks/N=chunk wave1",
                "SplitWave/DDF=Layers/N=Layers/SDIM=2 wave1",
                "SplitWave/DDF=Columns/N=Columns/SDIM=1 wave1",
            ),
            "",
        )
        chunks = self.folder("Chunks")
        self.assertEqual([item.name for item in self.experiment.items(chunks)], ["chunk0", "chunk1"])
        for index in range(2):
            np.testing.assert_array_equal(self.igor(f"chunk{index}", chunks), self.expected[..., index])
        layers = self.folder("Layers")
        self.assertEqual(len(self.experiment.items(layers)), 6)
        # In Igor's memory order: the layers of chunk 0, then of chunk 1.
        for index in range(6):
            np.testing.assert_array_equal(
                self.igor(f"Layers{index}", layers), self.expected[:, :, index % 3, index // 3]
            )
        columns = self.folder("Columns")
        self.assertEqual(len(self.experiment.items(columns)), 24)
        for index in (0, 7, 13, 23):
            np.testing.assert_array_equal(
                self.igor(f"Columns{index}", columns),
                self.expected[:, index % 4, (index // 4) % 3, index // 12],
            )
        self.assertEqual(
            self.console.locals["S_waveNames"], "".join(f"Columns{i};" for i in range(24))
        )

    def test_names_overwrite_and_scaling(self) -> None:
        self.assertIn("/N=baseName", self.run_lines("SplitWave wave1"))
        self.assertIn("gives 1 name for 2 waves", self.run_lines('SplitWave/NAME="a;" wave1'))
        self.run_lines('SplitWave/NAME="first;second;" wave1')
        np.testing.assert_array_equal(self.igor("second"), self.expected[..., 1])
        self.assertIn("already exists", self.run_lines('SplitWave/NAME="first;second;" wave1'))
        self.run_lines(
            'SetScale/P x, 2, 0.5, "µm", wave1',
            'SplitWave/O/NAME="first;second;"/SCL=1 wave1',
        )
        first = self.item("first").full_stack
        np.testing.assert_allclose(first.x_coords, 2 + 0.5 * np.arange(5))
        self.assertEqual(first.axis_units("x"), "µm")
        self.run_lines('SplitWave/O/NAME="first;second;" wave1')
        np.testing.assert_allclose(self.item("first").full_stack.x_coords, np.arange(5))

    def test_refusals(self) -> None:
        self.run_lines("Make/N=5 line")
        self.assertIn("two or more dimensions", self.run_lines("SplitWave/N=a line"))
        self.assertIn("/SDIM must be", self.run_lines("SplitWave/N=a/SDIM=4 wave1"))
        self.assertIn("free waves", self.run_lines("SplitWave/FREE/N=a wave1"))


class TestPreviewTests(_Console):
    def test_preview_stores_nothing(self) -> None:
        self.run_lines("Make/N=(4,3) a = p", "Variable v = 2")
        name, values = self.console.igor.preview_assignment("a = p + 10*q")
        self.assertEqual(name, "a")
        np.testing.assert_array_equal(
            values[0].T, np.add.outer(np.arange(4), 10 * np.arange(3))
        )
        np.testing.assert_array_equal(self.igor("a"), np.add.outer(np.arange(4), 0 * np.arange(3)))
        self.assertEqual(self.console.igor.preview_assignment("a += 1")[1][0, 0, 3], 4.0)
        self.assertEqual(self.console.igor.preview_assignment("v *= 3"), ("v", 6.0))
        self.assertEqual(self.console.locals["v"], 2.0)
        with self.assertRaises(IgorError):
            self.console.igor.preview_assignment("a = nosuch")
        with self.assertRaises(IgorError):
            self.console.igor.preview_assignment("Make/N=3 b")

    def test_variables_and_strings_as_the_command_would_set_them(self) -> None:
        self.run_lines("Make/N=5 a = p", "Variable v = 2", 'String s = "hello"')
        preview = self.console.igor.preview_assignment
        before = dict(self.console.locals)
        # Test showed "5 values" and "3", and a string of the two characters.
        for command, message in (
            ("Variable new = a*2", "needs a single number"), ("String new = 3", "must be text"),
            ("Variable a = 1", "is a wave"), ("v = a*2", "assign a single number"),
            ("v[0] = 1", "not a wave"), ('v = "text"', "assign a number"), ("new[0] = 1", "no wave"),
        ):
            with self.subTest(command=command):
                with self.assertRaisesRegex(IgorError, message):
                    preview(command)
                self.assertIn(message, self.run_lines(command))  # as the command itself
        self.assertEqual(preview('s[0,1] = "JE"'), ("s", "JEllo"))
        self.assertEqual(preview('s += "!"'), ("s", "hello!"))
        self.assertEqual(preview("Variable new = mean(a)"), ("new", 2.0))
        self.assertEqual(preview('String new = s + "!"'), ("new", "hello!"))
        self.assertEqual(dict(self.console.locals), before)

    def test_a_list_of_values_is_refused_not_stored(self) -> None:
        # Test stored it: a held 1, 2 and 3, and Undo did not know of it.
        self.run_lines("Make/N=6 a = p + 10; Make/N=2 where = p + 1; Make/N=2 new = p")
        for statement in ("a = {1, 2, 3}", "a[8] = {1, 2}"):
            with self.subTest(statement=statement):
                with self.assertRaisesRegex(IgorError, "not lists of values"):
                    self.console.igor.preview_assignment(statement)
                np.testing.assert_array_equal(self.igor("a"), np.arange(10, 16))
        self.assertEqual(self.run_lines("a = {1, 2, 3}"), "")  # a command still takes it
        np.testing.assert_array_equal(self.igor("a"), [1, 2, 3])
        # The points an index wave lists keep the size: Test shows them.
        np.testing.assert_array_equal(self.console.igor.preview_assignment("a[where] = {new}")[1], [1, 0, 1])
        np.testing.assert_array_equal(self.igor("a"), [1, 2, 3])


class WaveDialogTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.ff = self.window.add_stack_to_experiment(
            ImageStack(np.arange(240, dtype=np.float32).reshape(12, 5, 4), name="ff")
        )
        self.spaced = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 2), dtype=np.float32), name="my wave")
        )
        self.window.workspace.selected_item_ids = lambda: []
        # To Console and Help switch the console to Igor mode, which it
        # remembers: put the setting back for the tests after these.
        from pyathina.scripting_ui import CONSOLE_GUIDE_KEY, CONSOLE_MODE_KEY
        from pyathina.settings import app_settings

        settings = app_settings()
        for key in (CONSOLE_MODE_KEY, CONSOLE_GUIDE_KEY):
            saved = settings.value(key, None)
            self.addCleanup(
                lambda key=key, saved=saved: settings.remove(key)
                if saved is None
                else settings.setValue(key, saved)
            )
        self.context = self.window._waves_context()
        self.messages = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(
                QMessageBox, kind,
                side_effect=lambda *args, kind=kind, **_kw: self.messages.append((kind, *args[1:3])),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def item(self, name):
        return next(item for item in self.window.experiment.items() if item.name == name)

    def dialog(self, key):
        dialog = wd.DIALOGS[key](self.context, self.window)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_make_command(self) -> None:
        dialog = self.dialog("make")
        self.assertFalse(dialog.btn_do.isEnabled())  # no name yet
        dialog.names[0].setText("img")
        dialog.names[1].setText("second one")
        dialog.cmb_dims.setCurrentIndex(dialog.cmb_dims.findData(3))
        for spin, value in zip(dialog.sizes, (8, 6, 4)):
            spin.setValue(value)
        dialog.cmb_type.setCurrentIndex(1)  # double
        dialog.chk_complex.setChecked(True)
        dialog.chk_overwrite.setChecked(True)
        dialog.edit_values.setText("cmplx(x, y)")
        self.assertEqual(
            dialog.command(),
            "Make/O/N=(8,6,4)/D/C img = cmplx(x, y), 'second one' = cmplx(x, y)",
        )
        dialog.cmb_dims.setCurrentIndex(dialog.cmb_dims.findData(1))
        self.assertTrue(dialog.chk_complex.isEnabled())  # complex curves too
        self.assertEqual(
            dialog.command(),
            "Make/O/N=8/D/C img = cmplx(x, y), 'second one' = cmplx(x, y)",
        )
        dialog.cmb_type.setCurrentIndex(9)
        self.assertEqual(dialog.command(), "Make/O/N=8/B/U img = cmplx(x, y), 'second one' = cmplx(x, y)")

    def test_make_runs_in_the_console(self) -> None:
        dialog = self.dialog("make")
        dialog.names[0].setText("img")
        dialog.sizes[0].setValue(4)
        dialog.sizes[1].setValue(3)
        dialog.edit_values.setText("p + 10*q")
        dialog.do_it()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        values = np.asarray(self.item("img").stack.data)
        np.testing.assert_array_equal(values[0].T, np.add.outer(np.arange(4), 10 * np.arange(3)))
        history = self.window._console_window().output.toPlainText()
        self.assertIn("• Make/N=(4,3) img = p + 10*q", history)

    def test_a_dataset_named_after_an_hdf5_path(self) -> None:
        # PtyPy datasets loaded one by one are named "file.ptyr:/content/…":
        # Do It said "no data folder named 'file.ptyr'" (the ":" read as a
        # folder separator).
        name = "rec_scan_000034_DM_cupy_0500.ptyr:/content/obj/Sscan00G00/data"
        values = (np.arange(12.0).reshape(1, 3, 4) * (1 + 1j)).astype(np.complex64)
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name=name))
        dialog = self.dialog("redimension")
        dialog.waves.select_ids([item_id])
        dialog.add(dialog.waves.items())
        row = dialog.rows[0]
        self.assertEqual(dialog.table.item(0, 0).toolTip(), name)
        self.assertFalse(dialog.table.wordWrap())
        row["sizes"][0].setValue(2)
        self.assertEqual(dialog.command(), f"Redimension/N=(2,3) '{name}'")
        dialog.do_it()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted, dialog.lbl_error.text())
        data = np.asarray(self.window.experiment.get(item_id).stack.data)
        self.assertEqual(data.shape, (1, 3, 2))
        np.testing.assert_array_equal(data, values[:, :, :2])
        self.assertTrue(np.iscomplexobj(data))

    def test_an_error_keeps_the_dialog_open(self) -> None:
        dialog = self.dialog("make")
        dialog.names[0].setText("ff")
        dialog.do_it()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertIn("already exists", dialog.lbl_error.text())
        self.assertFalse(dialog.lbl_error.isHidden())

    def test_redimension_command_has_only_the_changes(self) -> None:
        dialog = self.dialog("redimension")
        dialog.waves.select_ids([self.ff])
        dialog.add(dialog.waves.items())
        row = dialog.rows[0]
        self.assertEqual([spin.value() for spin in row["sizes"]], [4, 5, 12, 0])
        self.assertFalse(dialog.btn_do.isEnabled())  # nothing changed yet
        row["sizes"][2].setValue(6)
        self.assertEqual(dialog.command(), "Redimension/N=(4,5,6) ff")
        row["type"].setCurrentIndex(1)
        row["precision"].setCurrentIndex(1)
        self.assertEqual(dialog.command(), "Redimension/N=(4,5,6)/D/C ff")
        dialog.do_it()
        values = np.asarray(self.item("ff").stack.data)
        self.assertEqual(values.dtype, np.complex128)
        np.testing.assert_array_equal(values, np.arange(240, dtype=np.float64).reshape(12, 5, 4)[:6])
        self.assertEqual(dialog.btn_all_rows.text(), "Set all rows to 4")

    def test_points_rotate_unwrap_concatenate_split_rename_kill_duplicate(self) -> None:
        insert = self.dialog("insert_points")
        insert.waves.select_ids([self.ff, self.spaced])
        insert.cmb_dim.setCurrentIndex(2)
        insert.spin_first.setValue(3)
        insert.spin_count.setValue(2)
        insert.edit_value.setText("NaN")
        self.assertEqual(insert.command(), "InsertPoints/M=2/V=(NaN) 3, 2, ff, 'my wave'")
        insert.edit_value.setText("2*pi")
        self.assertEqual(insert.command(), "InsertPoints/M=2/V=(2*pi) 3, 2, ff, 'my wave'")
        delete = self.dialog("delete_points")
        delete.waves.select_ids([self.ff])
        self.assertEqual(delete.command(), "DeletePoints 0, 1, ff")
        rotate = self.dialog("rotate")
        rotate.waves.select_ids([self.ff])
        rotate.spin_points.setValue(-3)
        self.assertEqual(rotate.command(), "Rotate -3, ff")
        concatenate = self.dialog("concatenate")
        concatenate.waves.select_ids([self.ff, self.spaced])
        concatenate.chk_promote.setChecked(True)
        self.assertEqual(concatenate.command(), "Concatenate/O/NP {ff, 'my wave'}, joined")
        split = self.dialog("split")
        split.waves.select_ids([self.ff])
        self.assertEqual(split.command(), "SplitWave/N=ff_/SCL=1 ff")
        split.cmb_dims.setCurrentIndex(split.cmb_dims.findData(1))
        split._dims_chosen = True
        split.edit_folder.setText("parts")
        self.assertEqual(split.command(), "SplitWave/N=ff_/SDIM=1/SCL=1/DDF=parts ff")
        rename = self.dialog("rename")
        rename.waves.select_ids([self.spaced])
        rename.edit_name.setText("plain")
        self.assertEqual(rename.command(), "Rename 'my wave', plain")
        kill = self.dialog("kill")
        kill.waves.select_ids([self.ff, self.spaced])
        self.assertEqual(kill.command(), "KillWaves ff, 'my wave'")
        duplicate = self.dialog("duplicate")
        duplicate.waves.select_ids([self.ff])
        self.assertEqual(duplicate.command(), "Duplicate ff, ff_copy")
        unwrap = self.dialog("unwrap")
        self.assertEqual(unwrap.waves.list.count(), 0)  # 1D waves only

    def test_inserted_points_can_be_nan_or_inf(self) -> None:
        # /V=NaN was refused: "/V needs a number".
        for text, value in (("NaN", np.nan), ("-inf", -np.inf), ("1.5", 1.5)):
            with self.subTest(text=text):
                insert = self.dialog("insert_points")
                insert.waves.select_ids([self.spaced])
                insert.edit_value.setText(text)
                insert.do_it()
                self.assertEqual(insert.result(), QDialog.DialogCode.Accepted, insert.lbl_error.text())
                np.testing.assert_array_equal(np.asarray(self.item("my wave").stack.data)[0, :, 0], value)

    def test_names_that_igor_reads_otherwise(self) -> None:
        # An apostrophe ended the quoted name, and x was the destination's x.
        experiment = self.window.experiment
        folder = experiment.create_folder("Tom's")
        for name, parent, command in (
            ("John's sample", None, "Rotate 1, $\"John's sample\""),
            ('say "it\'s"', None, "Rotate 1, $\"say \\\"it's\\\"\""),
            ("x", None, "Rotate 1, 'x'"),
            ("S", None, "Rotate 1, 'S'"),
            ("far", folder.folder_id, "Rotate 1, $\"root:'Tom's':far\""),
            ("z", folder.folder_id, "Rotate 1, $\"root:'Tom's':z\""),
        ):
            with self.subTest(name=name):
                item = experiment.add_stack(
                    ImageStack(np.arange(6.0).reshape(1, 2, 3), name=name), name=name, parent_id=parent
                )
                self.assertEqual(item.name, name)
                rotate = self.dialog("rotate")
                rotate.waves.select_ids([item.item_id])
                self.assertEqual(rotate.command(), command)
                rotate.do_it()
                self.assertEqual(rotate.result(), QDialog.DialogCode.Accepted, rotate.lbl_error.text())
                self.assertEqual(np.asarray(experiment.get(item.item_id).stack.data)[0, 0, 0], 5)
        # Compose expression made a variable x instead of changing the dataset.
        compose = self.dialog("compose")
        for name, expression in (("'x'", "p"), ("$\"John's sample\"", "'x'[p][q] + 1")):
            self.assertIn(name, [compose.cmb_destination.itemText(i) for i in range(compose.cmb_destination.count())])
            compose.cmb_destination.setCurrentText(name)
            compose.edit_expression.setText(expression)
            compose.do_it()
        np.testing.assert_array_equal(np.asarray(self.item("x").stack.data)[0, 0], [0, 1, 2])
        np.testing.assert_array_equal(np.asarray(self.item("John's sample").stack.data)[0, 0], [1, 2, 3])
        # A new name is not completed to a wave that starts with it (typed
        # w1 became w10, and w10 was overwritten).
        self.assertIsNone(compose.cmb_destination.completer())
        # Inserted from the Wave menu it stands in brackets: $"…" + 2 read
        # as a string joined to a number.
        menu = QMenu()
        compose._fill_menu(menu, "Wave")
        compose.cmb_destination.setCurrentText("'x'")
        compose.edit_expression.clear()
        next(action for action in menu.actions() if action.text() == "John's sample").trigger()
        compose.edit_expression.insert(" + 2")
        self.assertEqual(compose.edit_expression.text(), "($\"John's sample\") + 2")
        compose.do_it()
        np.testing.assert_array_equal(np.asarray(self.item("x").stack.data)[0, 0], [3, 4, 5])

    def test_split_wave_quotes_its_base_name(self) -> None:
        # /N=240512_12_ is a number to Igor; "Å" ended in an error.
        for name in ("240512_12", "Fe_Å"):
            with self.subTest(name=name):
                item = self.window.add_stack_to_experiment(ImageStack(np.zeros((3, 2, 2)), name=name))
                split = self.dialog("split")
                split.waves.select_ids([item])
                self.assertEqual(split.command(), f"SplitWave/N='{name}_'/SCL=1 '{name}'")
                split.do_it()
                self.assertEqual(split.lbl_error.text(), "")
                names = [item.name for item in self.window.experiment.items()]
                self.assertEqual([f"{name}_{index}" in names for index in range(4)], [True] * 3 + [False])

    def test_waves_in_another_folder_get_their_path(self) -> None:
        folder = self.window.experiment.create_folder("Sample A")
        other = self.window.experiment.add_stack(
            ImageStack(np.zeros((1, 2, 2)), name="far"), parent_id=folder.folder_id
        )
        dialog = self.dialog("kill")
        dialog.waves.select_ids([other.item_id])
        self.assertEqual(dialog.command(), "KillWaves root:'Sample A':far")

    def test_compose_expression(self) -> None:
        dialog = self.dialog("compose")
        dialog.cmb_destination.setCurrentText("ff")
        dialog.edit_expression.setText("p*q")
        dialog.op_buttons["+="].setChecked(True)
        self.assertEqual(dialog.command(), "ff += p*q")
        dialog.test()
        self.assertIn("4 × 5 × 12 values", dialog.lbl_test.text())
        self.assertIn("not stored", dialog.lbl_test.text())
        np.testing.assert_array_equal(  # Test stored nothing
            np.asarray(self.item("ff").stack.data), np.arange(240).reshape(12, 5, 4)
        )
        dialog.do_it()
        values = np.asarray(self.item("ff").stack.data)
        p, q = np.arange(4), np.arange(5)
        np.testing.assert_array_equal(
            values, np.arange(240).reshape(12, 5, 4) + np.multiply.outer(q, p)[np.newaxis]
        )
        variable = self.dialog("compose")
        variable.kind_buttons["Variable"].setChecked(True)
        variable.cmb_destination.setCurrentText("scale")
        variable.edit_expression.setText("2*pi")
        self.assertEqual(variable.command(), "Variable scale = 2*pi")
        variable.do_it()
        self.assertAlmostEqual(self.window._console_window().console.locals["scale"], 2 * math.pi)
        menu = variable.insert_buttons["Function"].menu()
        menu.aboutToShow.emit()
        groups = [action.text() for action in menu.actions()]
        self.assertIn("Complex numbers", groups)

    def test_compose_expression_tests_what_do_it_runs(self) -> None:
        self.window._console_window().console.run_igor_line('String s = "hello"')
        dialog = self.dialog("compose")
        dialog.kind_buttons["String"].setChecked(True)
        dialog.cmb_destination.setCurrentText("s[0,1]")
        dialog.edit_expression.setText('"JE"')
        self.assertEqual(dialog.command(), 's[0,1] = "JE"')
        dialog.test()
        self.assertEqual(dialog.lbl_test.text(), 'Test: s = "JEllo" (not stored)')
        dialog.do_it()
        self.assertEqual(self.window._console_window().console.locals["s"], "JEllo")
        dialog = self.dialog("compose")
        dialog.kind_buttons["Variable"].setChecked(True)
        dialog.cmb_destination.setCurrentText("new")
        dialog.edit_expression.setText("ff*2")
        dialog.test()
        self.assertEqual(dialog.lbl_test.text(), "Test: Variable new: needs a single number")
        dialog.btn_help.click()
        guide = self.window._console_window().guide.browser.toPlainText()
        self.assertNotIn("Nothing matches", guide)
        self.assertIn("p  q  r  s", guide)

    def test_to_console_and_help(self) -> None:
        dialog = self.dialog("rotate")
        dialog.waves.select_ids([self.ff])
        dialog.send_to_console()
        console = self.window._console_window()
        self.assertEqual(console.console.mode, "igor")
        self.assertEqual(console.input.text(), "Rotate 1, ff")
        dialog = self.dialog("unwrap")
        dialog.btn_help.click()
        self.assertEqual(console.guide.search.text(), "Unwrap")
        self.assertTrue(console.guide.isVisible())

    def test_killing_a_folder_closes_the_windows_of_its_datasets(self) -> None:
        run = self.window._console_window().console.run_igor_line
        run("NewDataFolder sub; Make/N=(4,4) root:sub:img = p; Display root:sub:img, ff")
        open_ids = [item_id for item_id, _window in self.window._all_stack_display_entries()]
        self.assertEqual(len(open_ids), 2)
        run("KillDataFolder sub")
        self.assertEqual([item_id for item_id, _window in self.window._all_stack_display_entries()], [self.ff])

    def test_the_waves_tab(self) -> None:
        processing = self.window.processing
        self.assertIn("waves", processing.tab_pages)
        self.assertEqual(
            set(processing.waves_buttons),
            {"make", "duplicate", "concatenate", "split", "redimension", "rotate",
             "insert_points", "delete_points", "compose", "unwrap", "scaling", "rename", "kill"},
        )
        opened = []
        with patch.object(wd.MakeWavesDialog, "exec", lambda dialog: opened.append(dialog) or QDialog.DialogCode.Rejected):
            processing.waves_buttons["make"].click()
        self.assertEqual(len(opened), 1)
        self.window.workspace.selected_item_ids = lambda: [self.ff]
        self.window._update_waves_target()
        self.assertEqual(processing.lbl_waves_target.text(), "Data folder: root:  ·  selected: ff")
        # Change Scaling takes no dataset by itself, not even the one selected.
        with patch("pyathina.app_scaling.run_dialog", return_value=False) as asked:
            processing.waves_buttons["scaling"].click()
        self.assertEqual(asked.call_args.args[0].waves.items(), [])


if __name__ == "__main__":
    unittest.main()
