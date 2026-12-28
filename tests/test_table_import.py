"""File > Import > Table… and LoadTable (pyathina.table_import, table_dialog):
the numbers read are the numbers written, whatever stands between them."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from pyathina.experiment import Experiment
from pyathina.history_macro import Words, tried, written
from pyathina.macros import MacroFile, names_for
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.source_files import source_data_paths
from pyathina.table_dialog import OUT, TableImportDialog, X, Y
from pyathina.table_import import (
    FILE_NUMBERS_KEY,
    NO_EXCEL,
    Reading,
    Wanted,
    found_reading,
    json_tables,
    load_table,
    made_of as made_of_file,
    open_table,
    read_table,
    read_text_table,
)
from pyathina.text_spectra import TABLE_CALL, TEXT_SPECTRUM_KEY, load_text_spectra
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

LOOP = """Hysteresis loop of Fe

Field (mT);Signal (V);Error (V);Temp (K);Comment
-50,0;1,204;0,012;295,1;ok
-40,0;1,187;0,011;295,1;
-30,0;1,020;0,012;295,2;
-20,0;0,311;0,013;295,2;jump
-10,0;-0,644;0,012;295,1;
"""
FIELD = [-50.0, -40.0, -30.0, -20.0, -10.0]
SIGNAL = [1.204, 1.187, 1.020, 0.311, -0.644]
TEMP = [295.1, 295.1, 295.2, 295.2, 295.1]
SCANS = {
    "sample": "Fe", "temperature": 300,
    "energy": [700, 701, 702], "signal": [1.5, None, "bad"],
    "scan": {"dwell": 0.5, "data": [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]},
}


class _Files(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def file(self, name: str, text: str) -> Path:
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path


def same(one, other) -> None:
    np.testing.assert_array_equal(np.asarray(one, dtype=float), np.asarray(other, dtype=float))


class ReadingTests(_Files):
    def test_random_tables_come_back(self) -> None:
        random = np.random.default_rng(12)
        for trial in range(400):
            separator, decimal = random.choice(["\t", ",", ";", " "]), random.choice([".", ","])
            rows, columns = int(random.integers(3, 9)), int(random.integers(2, 6))
            values = np.round(random.normal(0, 300, (rows, columns)), 2)
            text_column = int(random.integers(columns)) if columns > 2 and random.random() < 0.4 else -1
            empty = separator != " " and random.random() < 0.4
            lines, wanted = [], values.copy()
            for row in range(rows):
                cells = []
                for column in range(columns):
                    if column == text_column:
                        cells.append(str(random.choice(["ok", "jump", "12:30:01", "n/a", "Fe_2"])))
                        wanted[row, column] = np.nan
                    elif empty and column and random.random() < 0.2:
                        cells.append("")
                        wanted[row, column] = np.nan
                    else:
                        cell = f"{values[row, column]:.2f}".replace(".", decimal)
                        cells.append(f'"{cell}"' if decimal == separator else cell)
                lines.append(separator.join(cells))
            names = [f"c{column}" for column in range(columns)]
            named, title = random.random() < 0.6, random.random() < 0.5
            units = separator != " " and named
            above = ["Loop of Co"] * title + [separator.join(f"{name} (V)" if units else name for name in names)] * named
            text = "\n".join([*above, *lines]) + "\n"
            with self.subTest(trial=trial, text=text):
                how = Reading(str(separator), str(decimal), len(above) if named else 0, len(above) + 1)
                for reading in (how, Reading(how.separator, "", how.names, how.first)):
                    table = read_text_table(text.splitlines(), reading)
                    same(table.values, wanted)
                    self.assertEqual(table.lines, list(range(how.first, how.first + rows)))
                    if named:
                        self.assertEqual(table.labels, [f"{name} (V)" if units else name for name in names])
                self.assertEqual(int(table.no_number.sum()), rows if text_column >= 0 else 0)

    def test_what_is_found_is_what_load_reads(self) -> None:
        random = np.random.default_rng(5)
        for trial in range(200):
            separator, decimal = random.choice(["\t", ",", ";", " "]), random.choice([".", ","])
            values = np.round(np.cumsum(random.uniform(0.1, 900, (6, 3)), axis=0), 3)
            apart = bool(random.random() < 0.4) and separator != " "
            thousands = {".": ",", ",": "."}[str(decimal)]

            def cell(value: float) -> str:
                text = f"{value:,.3f}" if apart else f"{value:.3f}"
                text = text.translate(str.maketrans({",": thousands, ".": str(decimal)}))
                return f'"{text}"' if separator in text else text

            head = random.choice(["", "Energy (eV){0}TEY{0}FY/V\n", "a title\n# Energy{0}TEY{0}FY\n"]).format(separator)
            path = self.file("t.csv", head + "\n".join(separator.join(map(cell, row)) for row in values) + "\n")
            with self.subTest(trial=trial, text=path.read_text(encoding="utf-8")):
                loaded, table = load_text_spectra(path), load_table(path)
                self.assertEqual([one.name for one in table], [one.name for one in loaded])
                for one, other in zip(table, loaded):
                    same(one.values, other.values)
                    same(one.x.values, other.x.values)
                    self.assertEqual(dict(one.x.attrs), dict(other.x.attrs))
                    self.assertEqual(one.attrs["units"], other.attrs["units"])
                    self.assertEqual(one.attrs["long_name"], other.attrs["long_name"])

    def test_thousands_beside_a_column_of_text(self) -> None:
        text = "when;a;b\nx1;1 600;1.600,5\nx2;980;1.700,5\nx3;1 700;\nend of it\n"
        first, second = load_table(self.file("t.csv", text), x=None)
        same(first.values, [1600, 980, 1700])
        same(second.values, [1600.5, 1700.5, np.nan])

    def test_the_decimal_sign_said_by_the_user_decides(self) -> None:
        path = self.file("t.txt", "1\t1.600\n2\t1.700\n3\t1.800\n")
        for decimal, wanted in ((None, [1.6, 1.7, 1.8]), (".", [1.6, 1.7, 1.8]), ("comma", [1600, 1700, 1800])):
            with self.subTest(decimal):
                same(load_table(path, decimal=decimal)[0].values, wanted)

    def test_what_is_no_number_is_empty_and_said(self) -> None:
        text = "a;b\n1;2\n#N/A;3\n4;--\n\n# note 5\n6;7\nsum of all\n"
        table = read_text_table(text.splitlines(), Reading(";", "", 1, 2))
        same(table.values, [[1, 2], [np.nan, 3], [4, np.nan], [6, 7]])
        self.assertEqual(table.lines, [2, 3, 4, 7])
        (wave,) = load_table(self.file("t.csv", text), separator=";", names=1, first=2)
        same(wave.x.values, [1, 4, 6])
        self.assertEqual(
            wave.attrs["import_note"],
            "t.csv: 2 cell(s) hold no number and are empty now (line 3, 4); 1 line(s) without an x left out (line 3)",
        )

    def test_numbers_above_the_first_line_are_said(self) -> None:
        rows = [f"{700 + index},{index}.5" for index in range(12)]
        for between, count in (("# a pause", 4), ("a pause", 4), ("706", 4), ("706,1,2", 5)):
            with self.subTest(between):
                text = "\n".join(["energy,signal", *rows[:4], between, *rows[4:]]) + "\n"
                (wave,) = load_table(self.file("t.csv", text))
                same(wave.x.values, range(704, 712))
                said = f"t.csv: {count} line(s) with numbers above line 7 are not among the values (line 2, 3, 4…)"
                self.assertEqual(wave.attrs["import_note"], said)
        # A header with a number is none of them.
        (wave,) = load_table(self.file("t.csv", "\n".join(["Fe,300", "dwell,2", "energy,100", *rows]) + "\n"))
        self.assertNotIn("import_note", wave.attrs)
        # Nor where the user says which line is the first.
        (wave,) = load_table(self.file("t.csv", "\n".join(["energy,signal", *rows]) + "\n"), first=4)
        same(wave.x.values, range(702, 712))
        self.assertNotIn("import_note", wave.attrs)

    def test_a_signal_without_a_number_is_said(self) -> None:
        # The energies came back as the curve.
        for name, text in (
            ("t.csv", "energy (eV),polarization\n700,12.5%\n701,13.1%\n"),
            ("t.csv", "energy (eV),polarization\n700,\n701,\n"),
            ("t.json", '{"energy": [700, 701], "polarization": ["1.5", "1.7"]}'),
        ):
            with self.subTest(text):
                (wave,) = load_table(self.file(name, text))
                same(wave.values, [700, 701])
                self.assertIn("no numbers in polarization: the values are those of energy", wave.attrs["import_note"])
        (wave,) = load_table(self.file("t.csv", "1.5;good\n1.7;bad\n"))
        same(wave.values, [1.5, 1.7])
        self.assertIn("no numbers in column 2: the values are those of column 1", wave.attrs["import_note"])
        (wave,) = load_table(self.file("t.csv", "I0\n1.5\n1.7\n"))
        same(wave.values, [1.5, 1.7])
        self.assertNotIn("import_note", wave.attrs)

    def test_the_lines_that_are_found(self) -> None:
        for text, wanted in (
            (LOOP, Reading(";", "", 3, 4)),
            ("10:01,1.5,2\n10:02,1.6,3\n10:03,1.7,4\n", Reading(",", "", 0, 1)),
            ("Temperature\t300\nE\tI\n1\t2\n2\t3\n3\t4\n", Reading("\t", "", 2, 3)),
            ("# energy norm nbkg\n1 2 3\n2 3 4\n", Reading(" ", "", 1, 2)),
            ("\n".join(["a word"] * 300) + "\n1 2\n3 4\n", Reading(" ", "", 0, 301)),
        ):
            with self.subTest(text[:20]):
                found = found_reading(text.splitlines())[0]
                self.assertEqual((found.separator, found.first), (wanted.separator, wanted.first))
                if wanted.names:
                    self.assertEqual(found.names, wanted.names)

    def test_numbers_in_a_long_header_are_not_the_table(self) -> None:
        # Only the first 200 lines were looked at: 10 and 30 were points of the curve.
        text = "\n".join(["10\t20", "30\t40", *["a word"] * 250, *(f"{x}\t{x * 2}" for x in range(700, 720))]) + "\n"
        path = self.file("t.txt", text)
        (wave,), (loaded,) = load_table(path), load_text_spectra(path)
        same(wave.x.values, range(700, 720))
        same(wave.values, loaded.values)

    def test_a_decimal_comma_beside_a_word_between_blanks(self) -> None:
        # It was read as 1 and 975, with the comma between two columns.
        first, second = load_table(self.file("t.txt", "a b c\n1,5 ok 4,975\n2,5 ok 5,161\n"), x=None)
        same([first.values, second.values], [[1.5, 2.5], [4.975, 5.161]])
        same(load_table(self.file("t.csv", "1,300 K,5\n2,301 K,6\n"))[0].values, [5, 6])

    def test_a_file_that_ends_within_its_last_number(self) -> None:
        path = self.file("t.txt", "1 2.5\n2 3.5")
        self.assertIn("may be cut off", load_table(path)[0].attrs["import_note"])


class JsonTests(_Files):
    def tables(self, data) -> dict:
        return {table.path: (table.labels, table.table().values.tolist()) for table in json_tables(data)}

    def test_the_shapes(self) -> None:
        for data, wanted in (
            ({"a": [1, 2], "b": [3, 4]}, {"a": (["a", "b"], [[1, 3], [2, 4]])}),
            ([{"a": 1, "b": 3}, {"a": 2, "b": 4}], {"": (["a", "b"], [[1, 3], [2, 4]])}),
            ([[1, 3], [2, 4]], {"": (["", ""], [[1, 3], [2, 4]])}),
            ({"s": {"d": {"a": [1, 2], "b": [3, 4]}}}, {"s/d": (["a", "b"], [[1, 3], [2, 4]])}),
            ({"s": {"d": [[1, 3], [2, 4]]}}, {"s/d": (["", ""], [[1, 3], [2, 4]])}),
            ({"a": [1, 2], "b": [1, 2, 3]}, {"a": (["a"], [[1], [2]]), "b": (["b"], [[1], [2], [3]])}),
            # Nothing else: no numbers, one list without a name, deeper lists.
            ({"a": ["x", "y"]}, {}), ([1, 2, 3], {}), ([[[1, 2], [3, 4]]], {}), ({"a": 1}, {}), ([], {}), ("a", {}),
        ):
            with self.subTest(data):
                self.assertEqual(self.tables(data), wanted)

    def test_null_text_true_and_missing_are_nan(self) -> None:
        ((_labels, rows),) = self.tables([{"a": 1, "b": None}, {"a": "x"}, {"a": True, "b": 10**400}, {"b": 2}]).values()
        same(rows, [[1, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, 2]])

    def test_a_file_with_several_tables(self) -> None:
        path = self.file("s.json", json.dumps(SCANS))
        self.assertEqual([table.path for table in open_table(path).tables], ["energy", "scan/data"])
        (wave,) = load_table(path, table="energy")
        same(wave.values, [1.5, np.nan, np.nan])
        same(wave.x.values, [700, 701, 702])
        self.assertEqual(wave.name, "s")
        self.assertEqual(wave.x.attrs["long_name"], "energy")
        self.assertEqual(wave.attrs[FILE_NUMBERS_KEY], {"temperature": 300.0})
        self.assertIn("1 cell(s) hold no number and are empty now (row 2)", wave.attrs["import_note"])
        (image,) = load_table(path, as_image=True)  # the longest
        same(image.data[0], SCANS["scan"]["data"])
        self.assertEqual(image.data_array.attrs[FILE_NUMBERS_KEY], {"dwell": 0.5})
        with self.assertRaisesRegex(ValueError, 's.json: there is no table "x": "energy", "scan/data"'):
            load_table(path, table="x")

    def test_what_cannot_be_read_is_said(self) -> None:
        for name, text, why in (
            ("a.json", '{"a": [1, 2', "a.json is no JSON file, or it is cut off"),
            ("a.json", '{"a": 1}', "a.json holds no table"),
            ("a.json", '{"a":' * 3000 + "[1, 2]" + "}" * 3000, "a.json is no JSON file"),
            ("a.xlsx", "PK", "save the sheet as CSV first"),
            ("a.csv", "", "a.csv is empty"),
            ("a.csv", "a;b\nc;d\n", "a.csv: no numbers from line 1 on"),
            ("a.csv", "a\n1 2\nb c\n", "a.csv: there are fewer than two lines of numbers"),
        ):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                load_table(self.file(name, text))


class LoadTableTests(_Files):
    def setUp(self) -> None:
        super().setUp()
        self.session = PyAthinaSession(Experiment())
        self.console = WaveConsole(self.session)
        self.path = self.file("loop.csv", LOOP)

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue()

    def item(self, name: str):
        return next(item for item in self.session.experiment.items() if item.name == name)

    def test_columns_by_name_and_number(self) -> None:
        file = f"LoadTable({str(self.path)!r}"
        for arguments, x, y in (
            (', "Field", "Signal")', FIELD, SIGNAL), (", 0, 1)", FIELD, SIGNAL), (', x="temp", y="Signal (V)")', TEMP, SIGNAL),
            (", None, 3)", range(5), TEMP), (', y="s", names=["f", "s"])', FIELD, SIGNAL),
            (", y=1, separator='semicolon', decimal=',', names=0, first=4)", FIELD, SIGNAL),
            (", y=1, first=6)", FIELD[2:], SIGNAL[2:]),
        ):
            with self.subTest(arguments):
                self.assertEqual(self.line(f"w = {file}{arguments}"), "")
                same(self.item("w").profile.values, y)
                same(self.item("w").profile.x.values, x)
        self.line(f"_all = {file})")
        self.line("a, b, c = _all")
        same(self.item("c").profile.values, TEMP)
        self.assertEqual(self.item("c").profile.attrs["units"], "K")
        self.line(f"m = {file}, y=[0, 1, 3], as_image=True)")
        same(self.item("m").stack.data[0], np.transpose([FIELD, SIGNAL, TEMP]))
        self.assertEqual(source_data_paths(self.session.experiment), {self.path.resolve()})

    def test_refusals_change_nothing(self) -> None:
        for arguments, why in (
            ('"nothing.csv"', "There is no file"), (f"{str(self.path)!r}, x=9", "there is no column 9: they are 0 to 4"),
            (f"{str(self.path)!r}, x='Comment'", "the column 4 Comment holds no numbers"),
            (f"{str(self.path)!r}, y='nothing'", "no column is called nothing: 0 Field, 1 Signal"),
            (f"{str(self.path)!r}, separator='|'", "separator is one of 'tab', 'comma', 'semicolon', 'blanks'"),
            (f"{str(self.path)!r}, first=0", "first is the number of a line, from 1"),
            (f"{str(self.folder)!r}", "LoadTable reads one file"),
        ):
            with self.subTest(arguments):
                self.assertIn(why, self.line(f"w = LoadTable({arguments})"))
                self.assertEqual(list(self.session.experiment.items()), [])

    def test_typed_names_do_not_bring_the_line_of_names_back(self) -> None:
        # Names that are numbers: LoadTable, given the typed ones, read their line as a row.
        for text, how in (
            ("0 100 200\n1 2 3\n2 3 4\n", Reading(" ", "", 1, 1)),
            # And here athina finds names below the line that the user says.
            ("t 1\n1 2\na b\n2 3\n3 4\n4 5\n", Reading(" ", "", 0, 2)),
        ):
            with self.subTest(text):
                file = open_table(self.file("t.txt", text))
                (made,) = made_of_file(file, read_table(file, how), Wanted((1,), names=((1, "signal (V)"),)))
                call = made.attrs[TEXT_SPECTRUM_KEY][TABLE_CALL]
                (again,) = eval(f"load_table(file.path, {call})")
                same(again.values, made.values)
                self.assertEqual((again.attrs["long_name"], again.attrs["units"]), ("signal", "V"))

    def test_the_macro_from_the_history_reads_it_alike(self) -> None:
        # Load would read other columns, or ask.
        self.line(f"w = LoadTable({str(self.path)!r}, 'Temp', 'Signal')")
        self.line("v = w * 2")
        image = load_table(self.path, y=[1, 3], as_image=True)[0]
        item = self.session.experiment.add_stack(image)
        self.line(f"n = Smooth({item.name}, 3)")
        names = names_for(self.console)
        words = Words({name.casefold(): name for name, value in names.items() if callable(value)}, frozenset(names), {})
        for made_of, text in (("v", "LoadTable(file, 'Temp', 'Signal')"), ("n", "LoadTable(file, y=[1, 3], as_image=True, ")):
            with self.subTest(made_of):
                made = written(self.session.experiment, self.item(made_of), words)
                self.assertIn(text, made.text)
                macros = MacroFile(self.folder / "macros.py", lambda: names)
                macros.write(made.text)
                self.assertTrue(tried(self.console, macros, made, self.item(made_of))[0], made.text)


class WindowTests(_Files, MainWindowTestCase):
    def dialog(self, *files: tuple[str, str]) -> TableImportDialog:
        dialog = TableImportDialog()
        self.addCleanup(dispose, dialog)
        dialog.setModal(True)  # as exec() makes it: no key is a command of athina
        dialog.show()
        if files:
            self.choose(dialog, [self.file(*one) for one in files])
        return dialog

    def choose(self, dialog, paths) -> None:
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path) for path in paths], "")):
            QTest.mouseClick(dialog.btn_files, Qt.MouseButton.LeftButton)

    @staticmethod
    def click_line(dialog, line: int, entry: str) -> None:
        header = dialog.view.verticalHeader()
        dialog.view.scrollTo(dialog.lines.index(line, 0))
        place = QPoint(5, header.sectionViewportPosition(line) + 5)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=place)
        action = next(one for one in dialog.line_menu.actions() if one.text() == entry)
        QTest.mouseClick(dialog.line_menu, Qt.MouseButton.LeftButton, pos=dialog.line_menu.actionGeometry(action).center())

    @staticmethod
    def type_name(dialog, column: int, name: str, key=Qt.Key.Key_Return) -> None:
        header = dialog.view.horizontalHeader()
        place = QPoint(header.sectionViewportPosition(column) + 20, 5)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=place)
        QTest.mouseDClick(header.viewport(), Qt.MouseButton.LeftButton, pos=place)
        QTest.keyClicks(dialog._name_edit, name)
        QTest.keyClick(dialog._name_edit, key)

    @staticmethod
    def use(dialog, column: int, use: str) -> None:
        combo = dialog.use_list(column)
        combo.setFocus()
        combo.setCurrentIndex([X, Y, OUT].index(use))
        combo.activated.emit(combo.currentIndex())

    def uses(self, dialog) -> list[str]:
        return [dialog.use_list(column).currentText() for column in range(len(dialog.lines.headers))]

    def colour(self, dialog, line: int, column: int):
        return dialog.lines.data(dialog.lines.index(line, column), Qt.ItemDataRole.ForegroundRole)

    def test_without_a_file_it_says_what_it_reads(self) -> None:
        dialog = self.dialog()
        self.assertIn(NO_EXCEL, dialog.lbl_comes.text())
        self.assertFalse(dialog.btn_import.isEnabled())

    def test_a_file_as_it_is_found(self) -> None:
        dialog = self.dialog(("loop.csv", LOOP))
        self.assertEqual(dialog.cmb_separator.currentText(), "Semicolon (found)")
        self.assertEqual(dialog.cmb_decimal.currentText(), "Comma (found)")
        self.assertEqual((dialog.spin_names.value(), dialog.spin_first.value()), (3, 4))
        self.assertEqual(self.uses(dialog), [X, Y, Y, Y, OUT])
        self.assertEqual(dialog.lines.headers, ["Field (mT)", "Signal (V)", "Error (V)", "Temp (K)", "Comment"])
        self.assertEqual(dialog.lbl_comes.text(), "3 curves of 5 points: loop_Signal, loop_Error, loop_Temp")
        lines = dialog.lines
        self.assertEqual(lines.data(lines.index(1, 0)), "Hysteresis loop of Fe")
        self.assertEqual(lines.headerData(4, Qt.Orientation.Vertical), "4")
        self.assertEqual(lines.data(lines.index(4, 0)), "-50,0")
        self.assertTrue(lines.data(lines.index(3, 0), Qt.ItemDataRole.FontRole).bold())
        self.assertIsNone(lines.data(lines.index(4, 0), Qt.ItemDataRole.FontRole))
        self.assertIsNone(self.colour(dialog, 4, 1))
        for line, column in ((1, 0), (4, 4)):  # not read
            self.assertIsNotNone(self.colour(dialog, line, column))

    def test_one_x_at_most(self) -> None:
        dialog = self.dialog(("loop.csv", LOOP))
        combo = dialog.use_list(3)
        combo.setFocus()
        QTest.keyClick(combo, Qt.Key.Key_Up)
        self.assertEqual(self.uses(dialog), [Y, Y, Y, X, OUT])
        self.assertEqual(dialog.wanted().x, 3)
        QTest.keyClick(combo, Qt.Key.Key_Down)
        self.assertEqual(self.uses(dialog), [Y, Y, Y, Y, OUT])
        self.assertIn("over the point number", dialog.lbl_comes.text())
        self.use(dialog, 4, Y)
        self.assertFalse(dialog.btn_import.isEnabled())
        self.assertIn("Comment: no numbers in this column", dialog.lbl_comes.text())
        for column in range(5):
            self.use(dialog, column, OUT)
        self.assertEqual(dialog.lbl_comes.text(), "No column is used as Y.")

    def test_the_lines_of_the_names_and_the_numbers_by_a_click(self) -> None:
        text = "field;signal\nmT;V\n1;2\n3;4\n5;6\n"
        dialog = self.dialog(("t.csv", text))
        self.assertEqual(dialog.spin_names.value(), 2)
        self.click_line(dialog, 1, "Names in this line")
        self.assertEqual((dialog.spin_names.value(), dialog.spin_first.value()), (1, 3))
        self.assertEqual(dialog.lines.headers, ["field", "signal"])
        self.click_line(dialog, 4, "Numbers from this line")
        self.assertEqual(dialog.spin_first.value(), 4)
        self.assertIsNotNone(self.colour(dialog, 3, 0))
        self.assertEqual(dialog.lbl_comes.text(), "1 curve of 2 points: t")
        dialog.spin_names.setValue(0)
        self.assertEqual(dialog.lines.headers, ["x", "y"])

    def test_names_typed_over(self) -> None:
        dialog = self.dialog(("loop.csv", LOOP))
        self.type_name(dialog, 1, "XMCD (%)")
        self.assertTrue(dialog.isVisible())  # Return was the field's
        self.assertEqual(dialog.lines.headers[1], "XMCD (%)")
        self.type_name(dialog, 3, "nothing", Qt.Key.Key_Escape)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.lines.headers[3], "Temp (K)")
        dialog.spin_first.setValue(5)  # it holds
        self.assertEqual(dialog.lines.headers[1], "XMCD (%)")
        self.assertIn("loop_XMCD", dialog.lbl_comes.text())
        dialog.spin_names.setValue(0)
        self.assertEqual(dialog.lines.headers[1], "y1")

    def test_another_separator(self) -> None:
        dialog = self.dialog(("loop.csv", LOOP))
        dialog.cmb_separator.setFocus()
        for _press in range(2):  # Tab, Comma
            QTest.keyClick(dialog.cmb_separator, Qt.Key.Key_Down)
        self.assertEqual(dialog.reading().separator, ",")
        self.assertEqual(dialog.lines.data(dialog.lines.index(4, 1)), "0;1")
        QTest.keyClick(dialog.cmb_separator, Qt.Key.Key_Home)
        self.assertEqual(self.uses(dialog), [X, Y, Y, Y, OUT])

    def test_a_file_that_cannot_be_read_leaves_the_one_before(self) -> None:
        dialog = self.dialog(("loop.csv", LOOP))
        self.choose(dialog, [self.file("a.xlsx", "PK")])
        self.assertIn(NO_EXCEL, dialog.lbl_comes.text())
        self.assertEqual(dialog.files, [self.folder / "loop.csv"])
        self.assertTrue(dialog.btn_import.isEnabled())

    def test_a_long_file_shows_its_first_lines(self) -> None:
        text = "a,b\n" + "".join(f"{row},{row * 2}\n" for row in range(20000))
        dialog = self.dialog(("long.csv", text))
        self.assertEqual(dialog.lines.rowCount(), 201)
        self.assertEqual(dialog.lbl_comes.text(), "1 curve of up to 20000 points: long")
        dialog.spin_first.setValue(5000)
        self.assertEqual(dialog.lbl_comes.text(), "1 curve of up to 15002 points: long")

    def test_a_json_file(self) -> None:
        dialog = self.dialog(("s.json", json.dumps(SCANS)))
        for widget in (dialog.cmb_separator, dialog.cmb_decimal, dialog.spin_names, dialog.spin_first):
            self.assertFalse(widget.isEnabled())
        self.assertEqual([dialog.cmb_table.itemText(index) for index in range(2)], ["energy", "scan/data"])
        self.assertEqual(dialog.cmb_table.currentText(), "scan/data")
        dialog.cmb_table.setFocus()
        QTest.keyClick(dialog.cmb_table, Qt.Key.Key_Up)
        self.assertEqual(dialog.lines.headers, ["energy", "signal"])
        self.assertEqual(self.uses(dialog), [X, Y])

    def test_it_fits_a_small_screen_with_large_letters(self) -> None:
        before = self.app.font()
        self.addCleanup(self.app.setFont, before)
        for points in (13, 16, 20):
            font = self.app.font()
            font.setPointSize(points)
            self.app.setFont(font)
            dialog = self.dialog(("loop.csv", LOOP))
            dialog.resize(1326, 708)
            with self.subTest(points):
                self.assertLessEqual(dialog.minimumSizeHint().width(), 1326)
                self.assertLessEqual(dialog.minimumSizeHint().height(), 708)
                self.app.processEvents()
                for button in (dialog.btn_import, dialog.btn_files, dialog.spin_first):
                    corner = button.mapTo(dialog, button.rect().bottomRight())
                    self.assertTrue(dialog.rect().contains(corner))

    # .......................................................... from the menu
    def run_import(self, paths, act=lambda dialog: None) -> None:
        """File > Import > Table…, the files chosen, ``act``, Import."""
        def use(dialog) -> int:
            dialog.setModal(True)
            dialog.show()
            self.choose(dialog, paths)
            act(dialog)
            QTest.mouseClick(dialog.btn_import, Qt.MouseButton.LeftButton)
            return dialog.result()

        with patch.object(QDialog, "exec", use):
            self.window.action_import_table.trigger()

    def items(self):
        return list(self.window.experiment.items())

    def test_curves_into_the_current_folder(self) -> None:
        window = self.window
        folder = window.experiment.create_folder("loops")
        window.experiment.set_current_folder(folder.folder_id)

        def act(dialog) -> None:
            self.use(dialog, 2, OUT)
            self.type_name(dialog, 1, "MCD (V)")
            dialog.edit_name.selectAll()
            QTest.keyClicks(dialog.edit_name, "Fe")

        path = self.file("loop.csv", LOOP)
        self.run_import([path], act)
        self.assertEqual([item.name for item in self.items()], ["Fe_MCD", "Fe_Temp"])
        for item, values, unit in zip(self.items(), (SIGNAL, TEMP), "VK"):
            same(item.profile.values, values)
            same(item.profile.x.values, FIELD)
            self.assertEqual((item.profile.attrs["units"], item.profile.x.attrs["units"]), (unit, "mT"))
            self.assertEqual(item.parent_id, folder.folder_id)
        record = self.items()[0].profile.attrs[TEXT_SPECTRUM_KEY]
        self.assertEqual((record["names_line"], record["first_line"], record["separator"]), (3, 4, "semicolon"))
        self.assertEqual(set(window.workspace.selected_item_ids()), {item.item_id for item in self.items()})
        self.assertEqual(window.statusBar().currentMessage(), "Added 2 dataset(s) from loop.csv")
        self.assertTrue(window._experiment_dirty)
        self.assertIn(path.resolve(), source_data_paths(window.experiment))

    def test_several_files_with_one_that_does_not_fit(self) -> None:
        paths = [self.file(f"r{index}.csv", LOOP.replace("1,204", f"{index},5")) for index in range(3)]
        paths.append(self.file("other.csv", "a\n1\n2\n3\n4\n5\n"))

        def act(dialog) -> None:
            self.assertFalse(dialog.edit_name.isEnabled())
            self.assertIn("from the first of 4 files", dialog.lbl_comes.text())

        self.run_import(paths, act)
        self.assertEqual([item.name for item in self.items()][:4], ["r0_Signal", "r0_Error", "r0_Temp", "r1_Signal"])
        self.assertEqual([item.profile.values[0] for item in self.items()[::3]], [0.5, 1.5, 2.5])
        said = self.window.statusBar().currentMessage()
        self.assertTrue(said.startswith("Added 9 dataset(s) from 3 files; not imported: other.csv: "), said)

    def test_a_file_with_a_shorter_header_is_named(self) -> None:
        rows = "".join(f"{700 + index},{index + 1}\n" for index in range(12))
        first = self.file("a.csv", f"made up\nsample Fe\n\nenergy,signal\n{rows}")
        self.run_import([first, self.file("b.csv", f"made up\nenergy,signal\n{rows}")])
        self.assertEqual([item.profile.size for item in self.items()], [12, 10])
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Added 2 dataset(s) from 2 files; b.csv: 2 line(s) with numbers above line 5 are not among the values (line 3, 4)",
        )

    def test_waves_and_an_image(self) -> None:
        path = self.file("loop.csv", LOOP)
        for form, count in (("waves", 4), ("image", 1)):
            self.run_import([path], lambda dialog, form=form: QTest.mouseClick(
                dialog.form_buttons[form], Qt.MouseButton.LeftButton, pos=QPoint(8, dialog.form_buttons[form].height() // 2)))
            with self.subTest(form):
                made = self.items()[-count:]
                self.assertEqual(len(made), count)
                if form == "waves":
                    same(made[0].profile.values, FIELD)
                    same(made[0].profile.x.values, range(5))
                else:
                    self.assertIsInstance(made[0].stack, ImageStack)
                    self.assertEqual(made[0].name, "loop")
                    # The first line is the row 0, which every window has at the top.
                    same(made[0].stack.data[0, :, :2], np.transpose([FIELD, SIGNAL]))

    def test_nothing_changes_when_nothing_is_read(self) -> None:
        path = self.file("loop.csv", LOOP)
        with patch.object(QMessageBox, "critical") as told:
            self.run_import([path], lambda dialog: path.write_text("gone\n", encoding="utf-8"))
        self.assertIn("loop.csv: no numbers from line 4 on", told.call_args.args[2])
        self.assertEqual(self.items(), [])
        self.assertFalse(self.window._experiment_dirty)

    def test_search_leads_here(self) -> None:
        from pyathina import command_search

        commands = self.window._commands_to_search()
        for words in ("csv", "json", "text", "columns", "excel"):
            with self.subTest(words):
                found = command_search.find(words, [command.search for command in commands]).fitting
                best = sorted(found, key=lambda one: (one.rank, one.more))[:3]
                self.assertIn("action_import_table", [commands[one.index].command_id for one in best])


if __name__ == "__main__":
    unittest.main()
