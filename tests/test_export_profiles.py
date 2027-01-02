"""File > Export > Export Profiles…: 1D datasets as text, one or several in a
file, by clicks in the real window, and read back."""

from __future__ import annotations

import csv
import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QModelIndex, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QStyle, QStyleOptionButton, QStyleOptionViewItem

from pyathina.experiment import Experiment
from pyathina.export_profiles import ExportProfilesDialog, file_paths, file_stem, made_different
from pyathina.stxm_fit import read_reference_file
from pyathina.text_export import Curve, TextFormat, export_profile_item_txt, write_curves
from pyathina.text_spectra import load_text_spectra
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

ENERGY = {"long_name": "Energy", "units": "eV"}


def profile(values, x=None, units: str = "counts", axis=ENERGY, **attrs) -> xr.DataArray:
    values = np.asarray(values)
    x = 700.0 + 0.5 * np.arange(values.size) if x is None else np.asarray(x)
    return xr.DataArray(
        values, dims=("energy",), coords={"energy": xr.DataArray(x, dims=("energy",), attrs=dict(axis))},
        attrs={"units": units, **attrs}, name="signal",
    )


def rows(path: Path, separator: str = "\t") -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter=separator))


class WriterTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def read_back(self, curves, form: TextFormat):
        path = self.folder / f"out{form.suffix}"
        write_curves([(path, curves)], form)
        back = load_text_spectra(path)
        wanted = [
            (name, curve.units, curve.x_name, curve.x_units, curve.numbers()[0], values)
            for curve in curves for name, values in zip(curve.value_names(), curve.numbers()[1:])
        ]
        self.assertEqual(
            [(one.attrs["long_name"], one.attrs["units"], one.x.attrs["long_name"], one.x.attrs["units"]) for one in back],
            [one[:4] for one in wanted],
        )
        for one, (*_names, x, values) in zip(back, wanted):
            np.testing.assert_array_equal(one.x.values, x)
            np.testing.assert_array_equal(one.values, values)
            self.assertNotIn("import_note", one.attrs)
        return path

    def test_any_curves_come_back_as_they_were(self) -> None:
        random = np.random.default_rng(14)
        names = [
            "Fe", "Fe (20 min)", "300", "nan", "Größe µ", "Fe, clean", '5" wafer, "a"b', "I/eV", "BE/eV", "TEY (+)", "a;b",
            "# shots", "Fe (", "Fe ()", "700,5", "1 600", "Fe clean", "Fe.real", "Co",
        ]
        units = ["", "counts", "a.u.", "µA", "counts (a.u.)", "1/(s A)", "%", "Å⁻¹"]

        def values(size: int) -> np.ndarray:
            kind, plain = random.integers(7), random.normal(size=size)
            if kind == 0:
                return plain.astype(np.float32)
            if kind == 1:
                return random.integers(-2**62, 2**62, size)
            if kind == 2:
                return random.integers(0, 2**64 - 1, size, dtype=np.uint64)
            if kind == 3:
                return plain + 1j * random.normal(size=size)
            if kind == 4:  # 978 and 1.125: nothing tells that this is not 1125
                return np.where(plain > 0, 978.0, np.round(random.uniform(1, 9, size), 3))
            if kind == 5:
                plain[random.random(size) < 0.2] = np.nan
                plain[random.random(size) < 0.1] = -np.inf
            return plain * 10.0 ** random.integers(-300, 300, size)

        def axis(size: int) -> np.ndarray:
            return [
                700 + 0.1 * np.arange(size), 700 - 0.125 * np.arange(size), np.cumsum(random.uniform(0.01, 1, size)),
                np.arange(size), random.normal(size=size), np.linspace(0, 1e-6, size).astype(np.float32),
            ][random.integers(6)]

        for turn in range(300):
            form = TextFormat(pairs=turn % 2 == 0, csv=turn % 4 < 2, metadata=turn % 3 == 0)
            size = int(random.integers(2, 12))
            x, about = axis(size), {"long_name": "Ένταση (kin.)", "units": "eV"}
            curves = []
            for name in random.permutation(names)[: int(random.integers(1, len(names) + 1))]:
                if form.pairs and curves:
                    size = int(random.integers(1, 12))
                    x, about = axis(size), {"long_name": str(random.choice(["Energy", "x y"])), "units": str(random.choice(units))}
                curves.append(Curve(str(name), profile(values(size), x, str(random.choice(units)), about, note='1\u2028700 2\t"')))
            with self.subTest(turn=turn, form=form):
                self.read_back(curves, form)

    def test_one_point_and_many(self) -> None:
        one = Curve("Fe", profile([3.0], [700.0]))
        self.read_back([Curve("Co", profile(np.arange(3.0))), one], TextFormat(pairs=True))
        path = self.folder / "one.txt"
        write_curves([(path, [one])], TextFormat())
        self.assertEqual(path.read_text(encoding="utf-8"), "Energy (eV)\tFe (counts)\n700\t3\n")
        x = np.linspace(700, 710, 100_000)
        path = self.read_back([Curve("Fe", profile(np.sin(x), x)), Curve("Co", profile(np.cos(x), x))], TextFormat())
        self.assertEqual(path.read_text(encoding="utf-8").count("\n"), 100_001)

    def test_the_longer_curve_is_not_taken_for_the_first(self) -> None:
        # Its last lines begin with empty cells: as a reference spectrum the
        # numbers of the second curve went on from those of the first.
        path = self.read_back(
            [Curve("Fe", profile([1.5, 2.5])), Curve("Co", profile(np.arange(5.0), 770 + np.arange(5.0)))], TextFormat(pairs=True),
        )
        self.assertEqual(rows(path)[3:], [["", "", "772", "2"], ["", "", "773", "3"], ["", "", "774", "4"]])
        np.testing.assert_array_equal(read_reference_file(path), [[700.0, 700.5], [1.5, 2.5]])

    def test_names_like_those_of_pairs_are_no_pairs(self) -> None:
        # TEY stood over the values of TEY raw.
        path = self.folder / "scan_014.csv"
        path.write_text("Energy set (eV),Energy (eV),TEY raw,TEY\n700,700.01,1520,1.52\n701,701.02,1610,1.61\n", encoding="utf-8")
        for spectrum in load_text_spectra(path):
            np.testing.assert_array_equal(spectrum.x.values, [700.0, 701.0])
        axis = {"long_name": "Fe L3 energy", "units": "eV"}
        curves = [Curve(name, profile(np.arange(3.0) + place, axis=axis)) for place, name in enumerate(("Fe", "Co clean", "Co"))]
        for form in (TextFormat(), TextFormat(csv=True), TextFormat(metadata=True), TextFormat(pairs=True)):
            self.read_back(curves, form)

    def test_other_x_values_are_refused_and_not_interpolated(self) -> None:
        first = Curve("Fe", profile([1.0, 2.0, 3.0]))
        path = self.folder / "a.txt"
        kinetic = {"long_name": "Kinetic energy", "units": "eV"}
        for other, said in (
            (profile([1.0, 2.0, 3.0], [700.0, 700.5, 701.1]), "Co has other x values than Fe"),
            (profile([1.0, 2.0]), "Co has other x values than Fe"),
            (profile([3.0, 2.0, 1.0], [701.0, 700.5, 700.0]), "Co has other x values than Fe"),
            (profile([1.0, 2.0, 3.0], axis={"units": "nm"}), "Co has its x in nm, Fe in eV"),
        ):
            with self.subTest(said), self.assertRaisesRegex(ValueError, said):
                write_curves([(path, [first, Curve("Co", other)])], TextFormat())
        binding = Curve("Fe", profile([1.0, 2.0, 3.0], axis={"long_name": "Binding energy", "units": "eV"}))
        with self.assertRaisesRegex(ValueError, "Co is over the kinetic energy, Fe over the binding energy"):
            write_curves([(path, [binding, Curve("Co", profile([1.0, 2.0, 3.0], axis=kinetic))])], TextFormat())
        self.assertFalse(path.exists())
        # What only the rounding of single precision makes other is the same.
        x = 700.1 + 0.1 * np.arange(3)
        curves = [Curve("Fe", profile([1.0, 2.0, 3.0], x)), Curve("Co", profile([4.0, 5.0, 6.0], x.astype(np.float32)))]
        write_curves([(path, curves)], TextFormat())
        self.assertEqual([row[1:] for row in rows(path)[1:]], [["1", "4"], ["2", "5"], ["3", "6"]])

    def test_a_curve_alone_with_metadata_is_the_file_of_the_console(self) -> None:
        item = Experiment().add_profile(profile([1 + 2j, 0.1, 3.0]), name="Fe (2)", kind="z profile")
        export_profile_item_txt(item, self.folder / "console.txt")
        curve = Curve("signal", item.profile, dataset=item.name, kind=item.kind)
        write_curves([(self.folder / "window.txt", [curve])], TextFormat(metadata=True))
        text = (self.folder / "console.txt").read_text(encoding="utf-8")
        self.assertEqual((self.folder / "window.txt").read_text(encoding="utf-8"), text)
        self.assertTrue(text.startswith('# pyathina_text_export: 1\n# data_type: "profile"\n# name: "Fe (2)"\n'))
        self.assertTrue(text.endswith("\n700\t1\t2\n700.5\t0.10000000000000001\t0\n701\t3\t0\n"), text)
        # Without the units or the names, the header still says them.
        for form in (TextFormat(metadata=True, units=False), TextFormat(metadata=True, names=False)):
            write_curves([(self.folder / "window.txt", [curve])], form)
            real, imaginary = load_text_spectra(self.folder / "window.txt")
            self.assertEqual((real.attrs["units"], real.x.attrs["units"]), ("counts", "eV"))
            np.testing.assert_array_equal(imaginary.values, [2.0, 0.0, 0.0])

    def test_names_of_files(self) -> None:
        self.assertEqual(made_different(["Fe", "Fe", "Fe_2", "Fe"]), ["Fe", "Fe_3", "Fe_2", "Fe_4"])
        self.assertEqual([file_stem(name) for name in ("Fe/Co: 1", "con", "COM1.x", "Fe\ud800")], ["Fe_Co_ 1", "_con", "_COM1.x", "Fe\ufffd"])
        self.assertLessEqual(len(file_stem("µ" * 300).encode()), 200)
        source = self.folder / "Co.txt"
        source.touch()
        paths = file_paths(["Fe", "FE", "a/b", "a:b", "Co"], self.folder, ".txt", {source})
        self.assertEqual([path.name for path in paths], ["Fe.txt", "FE_2.txt", "a_b.txt", "a_b_2.txt", "Co_export.txt"])


class WindowTests(unittest.TestCase):
    """The window alone."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def window(self, curves=None, **options) -> ExportProfilesDialog:
        if curves is None:
            curves = [Curve(name, profile(np.arange(9.0) + place)) for place, name in enumerate(("Fe_clean", "Fe_2min", "Fe_20min"))]
            curves.append(Curve("Co_ref", profile(np.arange(12.0))))
        dialog = ExportProfilesDialog(curves, folder=self.folder, **options)
        self.addCleanup(dispose, dialog)
        dialog.show()
        QApplication.processEvents()
        return dialog

    @staticmethod
    def click(button) -> None:
        """On its box, or in the middle of a push button."""
        option = QStyleOptionButton()
        option.initFrom(button)
        element = {
            "QCheckBox": QStyle.SubElement.SE_CheckBoxIndicator, "QRadioButton": QStyle.SubElement.SE_RadioButtonIndicator,
        }.get(type(button).__name__)
        place = button.rect() if element is None else button.style().subElementRect(element, option, button)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=place.center())

    @staticmethod
    def click_row(dialog, row: int, *, on_box: bool) -> None:
        view, item = dialog.list, dialog.list.item(row)
        place = view.visualItemRect(item)
        if on_box:
            option = QStyleOptionViewItem()
            view.initViewItemOption(option)
            option.rect = place
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
            place = view.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, view)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=place.center())

    def test_as_drawn(self) -> None:
        dialog = self.window()
        self.assertEqual(dialog.windowTitle(), "Export Profiles (1D data)")
        self.assertFalse(dialog.btn_export.isEnabled())
        self.assertEqual(
            dialog.lbl_said.text(), "Co_ref has other x values than Fe_clean: untick it, or write x and y for each dataset."
        )
        self.assertEqual(dialog.list.item(3).text().split(maxsplit=1), ["Co_ref", "12 points, other x values"])
        self.click_row(dialog, 3, on_box=True)
        self.assertEqual(dialog.lbl_said.text(), "3 datasets, 9 lines")
        self.assertEqual((dialog.edit_name.text(), dialog.lbl_suffix.text()), ("Fe_series", ".txt"))
        self.assertEqual(
            dialog.preview.toPlainText().splitlines()[:2],
            ["Energy (eV)\tFe_clean (counts)\tFe_2min (counts)\tFe_20min (counts)", "700\t0\t1\t2"],
        )
        self.assertEqual(dialog.preview.toPlainText().splitlines()[-1], "…")
        shown = dialog.preview.toPlainText().splitlines()[:-1]
        self.click(dialog.btn_export)
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
        self.assertEqual(dialog.written, [self.folder / "Fe_series.txt"])
        text = dialog.written[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(text[: len(shown)], shown)
        self.assertEqual(len(text), 10)

    def test_every_choice_changes_the_preview_and_the_file(self) -> None:
        dialog = self.window()
        self.click_row(dialog, 1, on_box=False)
        self.click_row(dialog, 2, on_box=True)
        self.click(dialog.rad_pairs)
        self.assertNotIn("other x", dialog.list.item(3).text())
        self.click(dialog.chk_csv)
        self.assertEqual(dialog.preview.toPlainText().splitlines()[0], "Fe_clean: Energy (eV),Fe_clean (counts),Co_ref: Energy (eV),Co_ref (counts)")
        self.assertEqual(dialog.lbl_said.text(), "2 datasets, 12 lines")
        self.click(dialog.chk_units)
        self.assertEqual(dialog.preview.toPlainText().splitlines()[0], "Fe_clean: Energy,Fe_clean,Co_ref: Energy,Co_ref")
        self.click(dialog.chk_metadata)
        self.assertEqual(dialog.preview.toPlainText().splitlines()[0], "# pyathina_text_export: 2")
        self.click(dialog.chk_names)
        self.assertFalse(dialog.chk_units.isEnabled())
        self.assertEqual(dialog.preview.toPlainText().splitlines()[3], "700,0,700,0")
        dialog.edit_name.selectAll()
        QTest.keyClicks(dialog.edit_name, "a/b")
        self.assertIn("a/b is written as a_b.csv", dialog.lbl_said.text())
        self.click(dialog.btn_export)
        self.assertEqual(rows(self.folder / "a_b.csv", ",")[-1], ["", "", "705.5", "11"])

    def test_nothing_to_write_is_said(self) -> None:
        dialog = self.window([Curve("Fe", profile([1.0, 2.0])), Curve("none", profile([]))])
        self.click(dialog.rad_pairs)
        self.assertEqual(dialog.lbl_said.text(), "none has no points: untick it.")
        self.click_row(dialog, 1, on_box=True)
        dialog.edit_name.selectAll()
        QTest.keyClick(dialog.edit_name, Qt.Key.Key_Backspace)
        self.assertEqual(dialog.lbl_said.text(), "Type a name for the file.")
        self.click_row(dialog, 0, on_box=True)
        self.assertEqual(dialog.lbl_said.text(), "Tick at least one dataset.")
        self.assertFalse(dialog.btn_export.isEnabled())

    def test_one_x_for_datasets_with_and_without_a_unit(self) -> None:
        fe, co = Curve("Fe", profile([1.0, 2.0])), Curve("Co", profile([1.0, 2.0], axis={"long_name": "Energy"}))
        self.assertIn("Co has no unit of x: the file gives eV for all.", self.window([fe, co]).lbl_said.text())
        dialog = self.window([co, fe])
        self.assertIn("Co has no unit of x: the file gives none for all.", dialog.lbl_said.text())
        self.click(dialog.rad_pairs)
        self.assertNotIn("unit of x", dialog.lbl_said.text())

    def test_dragged_into_another_order(self) -> None:
        dialog = self.window([Curve(name, profile(np.arange(4.0))) for name in "abc"])
        view = dialog.list
        self.assertEqual(view.dragDropMode(), view.DragDropMode.InternalMove)
        for row in range(3):  # between two rows, and not onto one, whose place it took
            self.assertTrue(view.item(row).flags() & Qt.ItemFlag.ItemIsDragEnabled)
            self.assertFalse(view.item(row).flags() & Qt.ItemFlag.ItemIsDropEnabled)
        # (Off screen Qt has no drag; this is what its list does at the drop.)
        self.assertTrue(view.model().moveRow(QModelIndex(), 2, QModelIndex(), 0))
        self.assertEqual([curve.name for curve in dialog.chosen()], ["c", "a", "b"])
        self.assertEqual(dialog.preview.toPlainText().splitlines()[0], "Energy (eV)\tc (counts)\ta (counts)\tb (counts)")

    def test_files_that_are_there_are_asked_about_once(self) -> None:
        for name in ("Fe.txt", "Co.txt"):
            (self.folder / name).write_text("earlier", encoding="utf-8")
        curves = [Curve(name, profile(np.arange(4.0))) for name in ("Fe", "Co", "Ni")]
        dialog = self.window(curves)
        self.click(dialog.rad_files)
        self.assertFalse(dialog.edit_name.isEnabled())
        self.assertEqual(dialog.lbl_said.text(), "3 datasets, 3 files")
        with patch("pyathina.export_profiles.ask_replace_file", return_value=False) as asked:
            self.click(dialog.btn_export)
        asked.assert_called_once_with(dialog, self.folder / "Fe.txt", self.folder / "Co.txt")
        self.assertTrue(dialog.isVisible())
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["Co.txt", "Fe.txt"])
        self.assertEqual((self.folder / "Fe.txt").read_text(encoding="utf-8"), "earlier")

        texts = []

        def replace(box) -> int:
            texts.append(box.text())
            next(button for button in box.buttons() if button.text() == "Replace").click()
            return 0

        with patch.object(QMessageBox, "exec", replace):
            self.click(dialog.btn_export)
        (text,) = texts
        self.assertIn("2 files already exist", text)
        self.assertIn("Fe.txt, Co.txt", text)
        self.assertEqual([path.name for path in dialog.written], ["Fe.txt", "Co.txt", "Ni.txt"])
        for path in dialog.written:
            self.assertEqual(load_text_spectra(path)[0].values.tolist(), [0.0, 1.0, 2.0, 3.0])

    def test_all_files_or_none(self) -> None:
        (self.folder / "Fe.txt").write_text("earlier", encoding="utf-8")
        dialog = self.window([Curve(name, profile(np.arange(4.0))) for name in ("Fe", "Co")])
        self.click(dialog.rad_files)
        from pyathina.text_export import curve_lines

        def full_disk(curves, form, rows=None):
            lines = curve_lines(curves, form, rows)
            yield next(lines)
            if curves[0].name == "Co":
                raise OSError(errno.ENOSPC, "No space left on device")
            yield from lines

        with (
            patch("pyathina.text_export.curve_lines", full_disk),
            patch("pyathina.export_profiles.ask_replace_file", return_value=True),
            patch.object(QMessageBox, "warning") as told,
            self.assertLogs("pyathina.export_profiles", "ERROR"),
        ):
            self.click(dialog.btn_export)
        self.assertIn("No space left on device. None of the files was written.", told.call_args.args[2])
        self.assertTrue(dialog.isVisible())
        self.assertEqual([path.name for path in self.folder.iterdir()], ["Fe.txt"])
        self.assertEqual((self.folder / "Fe.txt").read_text(encoding="utf-8"), "earlier")

    def test_a_folder_that_cannot_be_written(self) -> None:
        folder = self.folder / "locked"
        folder.mkdir()
        other = self.folder / "other"
        other.mkdir()
        dialog = self.window([Curve("Fe", profile([1.0, 2.0]))])
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
            self.click(dialog.btn_folder)
        self.assertEqual((dialog.lbl_folder.text(), dialog.lbl_folder.toolTip()), ("Folder: locked", str(folder)))
        folder.chmod(0o555)
        self.addCleanup(folder.chmod, 0o755)
        if sys.platform == "win32" or os.access(folder, os.W_OK):
            self.skipTest("this user may write every folder")
        with patch.object(QMessageBox, "warning") as told, self.assertLogs("pyathina.export_profiles", "ERROR"):
            self.click(dialog.btn_export)
        self.assertIn("Fe.txt could not be written", told.call_args.args[2])
        self.assertTrue(dialog.isVisible())
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(other)):
            self.click(dialog.btn_folder)
        self.click(dialog.btn_export)
        self.assertEqual(dialog.written, [other / "Fe.txt"])


class MainWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        settings, key = self.window.settings, "export/last_directory"
        before = settings.value(key, None)
        self.addCleanup(lambda: settings.remove(key) if before is None else settings.setValue(key, before))
        settings.setValue(key, str(self.folder))

    def add(self, name: str, values, **options):
        item = self.window.experiment.add_profile(profile(values, **options), name=name, kind="z profile")
        self.window._refresh_browser()
        return item

    def export(self, run, act=lambda dialog: None) -> list:
        """What ``run`` has in its window; ``act`` sets it before Export."""
        opened = []

        def use(dialog) -> int:
            opened.append([curve.name for curve in dialog.chosen()])
            act(dialog)
            WindowTests.click(dialog.btn_export)
            return dialog.result()

        with patch.object(ExportProfilesDialog, "exec", use):
            run()
        self.assertEqual(len(opened), 1)
        return opened[0]

    def test_the_selected_datasets_are_exported(self) -> None:
        window = self.window
        items = [self.add(name, [1.0, 2.0, 3.0]) for name in ("Fe", "Co", "Ni")]
        window.workspace.select_datasets([items[2].item_id, items[0].item_id])
        window._update_export_actions()
        self.assertEqual(window.action_export_profiles.text(), "Export Profiles…")
        names = self.export(window.action_export_profiles.trigger)
        self.assertEqual(sorted(names), ["Fe", "Ni"])
        self.assertEqual(rows(self.folder / "profiles.txt")[0], ["Energy (eV)", *(f"{name} (counts)" for name in names)])
        self.assertIn("Exported 2 datasets to profiles.txt", window.statusBar().currentMessage())

        # File > Import reads the file as the two spectra it holds.
        window._load_files_separately([self.folder / "profiles.txt"], window.experiment.current_folder_id)
        loaded = [item for item in window.experiment.items() if item.name.startswith("profiles_")]
        self.assertEqual(sorted(item.name for item in loaded), ["profiles_Fe", "profiles_Ni"])
        # And is not written over, now that data came from it.
        window.workspace.select_datasets([loaded[0].item_id])

        def onto_its_source(dialog) -> None:
            dialog.edit_name.selectAll()
            QTest.keyClicks(dialog.edit_name, "profiles")

        before = (self.folder / "profiles.txt").read_bytes()
        with patch("pyathina.export_dialogs.QMessageBox.warning") as told:
            self.export(window.export_profiles, onto_its_source)
        self.assertIn("were loaded from profiles.txt", told.call_args.args[2])
        self.assertEqual((self.folder / "profiles.txt").read_bytes(), before)

    def test_the_right_click_menu_of_the_data_browser(self) -> None:
        window = self.window
        item = self.add("Fe", [1.0, 2.0])
        tree = window.workspace.data_tree
        window.workspace.select_datasets([item.item_id])
        row = tree.selectedItems()[0]
        chosen = []

        def choose(menu, *_args) -> None:
            entry = next(action for action in menu.actions() if action.text() == "Export Profiles…")
            chosen.append(entry.isEnabled())
            entry.trigger()

        with patch.object(QMenu, "exec", choose):
            names = self.export(lambda: window.workspace._show_data_context_menu(tree.visualItemRect(row).center()))
        self.assertEqual((names, chosen), (["Fe"], [True]))
        self.assertEqual(rows(self.folder / "Fe.txt"), [["Energy (eV)", "Fe (counts)"], ["700", "1"], ["700.5", "2"]])

    def test_a_graph_gives_the_names_of_its_legend(self) -> None:
        window = self.window
        first, second = self.add("scan_014", [1.0, 2.0]), self.add("scan_015", [3.0, 4.0])
        other = self.add("scan_016", [5.0, 6.0])
        window.display_experiment_item(first.item_id)
        graph = window.saved_profile_windows[first.item_id]
        window._add_dropped_profiles(graph, [second.item_id, other.item_id])
        graph.graph_look.names[second.item_id] = "Fe_{2}O_{3}, \\mu"
        graph._set_dropped_profile_visible(1, False)
        window.workspace.select_datasets([other.item_id])
        entry = next(
            action for action in graph.plot_widget.getPlotItem().getViewBox().menu.actions() if action.text() == "Export Profiles…"
        )
        # Its own right-click menu: what is selected in the Data Browser does not matter.
        self.assertEqual(self.export(entry.trigger), ["scan_014", "Fe2O3, µ"])
        # From File, with nothing selected there, the graph in front.
        window.workspace.data_tree.clearSelection()
        window.workspace.data_tree.setCurrentItem(None)
        self.assertEqual(window.workspace.selected_profile_item_ids(), [])
        window.experiment.get(first.item_id).profile.values[:] = [7.0, 8.0]
        with patch.object(window, "_front_window", return_value=graph):
            self.assertTrue(window._can_export_profiles())
            with patch("pyathina.export_dialogs.ask_replace_file", return_value=True):
                self.export(window.export_profiles, lambda dialog: WindowTests.click(dialog.chk_csv))
        self.assertEqual(
            rows(self.folder / "profiles.csv", ","),
            [["Energy (eV)", "scan_014 (counts)", "Fe2O3, µ (counts)"], ["700", "7", "3"], ["700.5", "8", "4"]],
        )

    def test_with_the_data_browser_closed(self) -> None:
        window = self.window
        first, second = self.add("scan_014", [1.0, 2.0]), self.add("scan_015", [3.0, 4.0])
        graph = window.display_saved_profile(first)
        window._add_dropped_profiles(graph, [second.item_id])
        window.workspace.select_datasets([first.item_id])  # as the graph in front is, then
        with patch.object(window, "_front_window", return_value=graph), patch.object(window, "_browser_closed", True):
            self.assertEqual(self.export(window.export_profiles), ["scan_014", "scan_015"])

    def test_datasets_of_one_name(self) -> None:
        window = self.window
        items = [self.add("Fe", [1.0, 2.0])]
        folder = window.experiment.create_folder("second")
        items.append(window.experiment.add_profile(profile([3.0, 4.0]), name="Fe", kind="z profile", parent_id=folder.folder_id))
        names = self.export(
            lambda: window.export_profiles([item.item_id for item in items]), lambda dialog: WindowTests.click(dialog.rad_files)
        )
        self.assertEqual(names, ["Fe", "Fe_2"])
        self.assertEqual(rows(self.folder / "Fe_2.txt")[1], ["700", "3"])
        self.assertIn("to 2 files", window.statusBar().currentMessage())

    def test_nothing_to_export_is_said(self) -> None:
        with patch.object(QMessageBox, "information") as told:
            self.assertFalse(self.window.export_profiles())
        self.assertIn("Select 1D datasets in the Data Browser", told.call_args.args[2])
        self.window._update_export_actions()
        self.assertFalse(self.window.action_export_profiles.isEnabled())

    def test_the_old_words_find_it(self) -> None:
        command = self.window._menu_commands()["action_export_profiles"]
        self.assertEqual(command.label.rstrip("…"), "Export Profiles")
        self.assertIn("profile as TXT", command.search.others)


if __name__ == "__main__":
    unittest.main()
