"""The window Change Scaling: start, step, end, units and labels of the axes of
one dataset or of several together. Clicked and typed as a user does."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from tests.main_window_case import (
    MainWindowTestCase, change_scaling, click_box, type_scaling,
)
from pyathina.analysis import IMAGE_OPERATIONS_METADATA_KEY, get_analysis_metadata
from pyathina.dataset_scaling import START_AND_STEP, AxisTyped, axes_now, new_numbers, number_text
from pyathina.models import ImageStack
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.waves_dialogs import ChangeScalingDialog
from tests.test_axis_dialog import graph_menu


class ScalingCase(MainWindowTestCase):
    def curve(self, name: str, x=None, *, units: str = "", label: str = "", folder=None, values=None):
        x = 700.0 + 0.5 * np.arange(11) if x is None else np.asarray(x, dtype=float)
        attrs = {key: text for key, text in (("units", units), ("long_name", label)) if text}
        profile = xr.DataArray(
            np.arange(float(x.size)) if values is None else values, dims=("energy",), coords={"energy": ("energy", x, attrs)},
        )
        return self.window.experiment.add_profile(profile, name=name, kind="line profile", parent_id=folder)

    def image(self, name: str, shape=(1, 5, 7), *, units: str = "px", data=None, **coords):
        data = np.arange(float(np.prod(shape))).reshape(shape) if data is None else data
        dims = ("t", "z", "y", "x")[-data.ndim:]
        places = {
            axis: (axis, np.asarray(coords.get(axis, np.arange(float(size)))), {"units": units if axis in "xy" else "", "long_name": axis})
            for axis, size in zip(dims, data.shape)
        }
        stack = ImageStack.from_xarray(xr.DataArray(data, dims=dims, coords=places), name=name)
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack))

    def scale(self, items, fill, **opening) -> None:
        self.assertTrue(change_scaling(self.window, [item.item_id for item in items], fill, **opening))

    def look(self, items, fill, **opening) -> None:
        """The window with these datasets, closed again without Do It."""
        def used(dialog) -> int:
            dialog.setModal(True)
            dialog.show()
            fill(dialog)
            dialog.reject()
            return 0

        with patch.object(ChangeScalingDialog, "exec", used):
            self.window.open_change_scaling([item.item_id for item in items], **opening)

    @staticmethod
    def x_of(item) -> np.ndarray:
        return item.profile["energy"].values if item.full_stack is None else item.full_stack.x_coords

    def choose_type(self, dialog, text: str) -> None:
        """In the list Type, with the keys."""
        dialog.cmb_type.setFocus()
        for _ in range(3):
            QTest.keyClick(dialog.cmb_type, Qt.Key.Key_Up)
        while dialog.cmb_type.currentText() != text:
            QTest.keyClick(dialog.cmb_type, Qt.Key.Key_Down)

    def click_names(self, dialog, *names: str) -> None:
        """Click datasets in the list, the second and later ones with ⌘ (Ctrl)."""
        listed = dialog.waves.list
        for number, name in enumerate(names):
            [entry] = [listed.item(row) for row in range(listed.count()) if listed.item(row).text() == name]
            listed.scrollToItem(entry)
            QTest.mouseClick(
                listed.viewport(), Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.ControlModifier if number else Qt.KeyboardModifier.NoModifier,
                listed.visualItemRect(entry).center(),
            )


class SeveralDatasetsTests(ScalingCase):
    def test_four_spectra_at_once(self) -> None:
        names = [f"Fe_L3_{number:02d}" for number in range(1, 5)]
        items = [self.curve(name) for name in names]
        other = self.curve("Co_L3")
        seen = []

        def typed(dialog) -> None:
            self.assertEqual(dialog.waves.items(), [])
            self.assertFalse(dialog.btn_do.isEnabled())
            self.assertIn("No dataset selected", dialog.lbl_count.text())
            self.click_names(dialog, *names)
            self.assertEqual(dialog.lbl_count.text(), "4 datasets selected, 11 points each")
            self.assertEqual(dialog.rows["x"].edits["start"].text(), "700")
            self.assertIn("Y, Z and T are grey", dialog.lbl_axes.text())
            self.assertFalse(dialog.btn_do.isEnabled())  # nothing is ticked
            type_scaling(dialog, "x", start="20", step="0.05", units="eV", label="Kinetic energy")
            self.assertEqual(dialog.rows["x"].edits["end"].text(), "20.5")
            self.assertFalse(dialog.rows["x"].edits["end"].isEnabled())
            seen.append(dialog.preview.toPlainText())

        self.scale([], typed)
        self.assertEqual(seen[0].splitlines()[0], 'SetScale/P x 20, 0.05, "eV", Fe_L3_01, Fe_L3_02, Fe_L3_03, Fe_L3_04')
        self.assertTrue(seen[0].splitlines()[1].startswith('// label of x: "Kinetic energy"'))
        for item in items:
            np.testing.assert_allclose(self.x_of(item), 20.0 + 0.05 * np.arange(11), rtol=1e-14)
            self.assertEqual(item.profile["energy"].attrs, {"units": "eV", "long_name": "Kinetic energy"})
            np.testing.assert_array_equal(item.profile.values, np.arange(11.0))
        np.testing.assert_array_equal(self.x_of(other), 700.0 + 0.5 * np.arange(11))
        self.assertIn("4 datasets", self.window.statusBar().currentMessage())

    def test_what_differs_says_so_and_stays_unless_typed(self) -> None:
        uneven = np.array([1.0, 2.0, 4.0, 8.0])
        first, second, third = self.curve("a", [0.0, 1.0, 2.0]), self.curve("b", [5.0, 7.0, 9.0], label="Field"), self.curve("c", uneven)

        def typed(dialog) -> None:
            click_box(dialog.rows["x"].check)
            for key in ("start", "step", "end", "label"):
                edit = dialog.rows["x"].edits[key]
                self.assertEqual((edit.text(), edit.placeholderText()), ("", "different"), key)
            self.assertEqual(dialog.lbl_count.text(), "3 datasets selected, 3 to 4 points")
            type_scaling(dialog, "x", units="mT")

        self.scale([first, second, third], typed)
        for item, x in ((first, [0.0, 1.0, 2.0]), (second, [5.0, 7.0, 9.0]), (third, uneven)):
            np.testing.assert_array_equal(self.x_of(item), x)
            self.assertEqual(item.profile["energy"].attrs["units"], "mT")
        self.assertEqual(second.profile["energy"].attrs["long_name"], "Field")
        self.assertNotIn("long_name", first.profile["energy"].attrs)

        # One number typed: the other is each dataset's own.
        self.scale([first, second], lambda dialog: type_scaling(dialog, "x", step="0.5"))
        np.testing.assert_allclose(self.x_of(first), [0.0, 0.5, 1.0])
        np.testing.assert_allclose(self.x_of(second), [5.0, 5.5, 6.0])
        np.testing.assert_array_equal(self.x_of(third), uneven)

    def test_each_size_gets_its_own_end_or_step(self) -> None:
        small, large = self.image("small"), self.image("large", (1, 9, 21))

        def steps(dialog) -> None:
            self.assertIn("different sizes", dialog.lbl_count.text())
            type_scaling(dialog, "x", start="0", step="0.05", units="µm")
            self.assertEqual(dialog.rows["x"].edits["end"].placeholderText(), "different")
            type_scaling(dialog, "y", start="1", step="-0.05", units="µm")

        self.scale([small, large], steps)
        for item in (small, large):
            np.testing.assert_allclose(item.stack.x_coords, 0.05 * np.arange(item.stack.x_coords.size), atol=1e-14)
            np.testing.assert_allclose(item.stack.y_coords, 1.0 - 0.05 * np.arange(item.stack.y_coords.size), atol=1e-14)
            self.assertEqual(item.stack.axis_units("x"), "µm")

        def ends(dialog) -> None:
            self.choose_type(dialog, "Start and end")
            type_scaling(dialog, "x", start="-5", end="5")
            self.assertFalse(dialog.rows["x"].edits["step"].isEnabled())

        self.scale([small, large], ends)
        for item in (small, large):
            np.testing.assert_allclose(item.stack.x_coords, np.linspace(-5.0, 5.0, item.stack.x_coords.size))

        def last(dialog) -> None:
            self.choose_type(dialog, "Step and end")
            type_scaling(dialog, "x", step="2", end="100")

        self.scale([small, large], last)
        for item in (small, large):
            np.testing.assert_allclose(np.diff(item.stack.x_coords), 2.0)
            self.assertAlmostEqual(item.stack.x_coords[-1], 100.0)

    def test_an_axis_that_only_some_have(self) -> None:
        curve, image = self.curve("line"), self.image("img")

        def typed(dialog) -> None:
            type_scaling(dialog, "y", start="0", step="3")
            self.assertIn("Y changes in 1 of the 2: the others have none.", dialog.lbl_axes.text())
            self.assertNotIn("line", dialog.preview.toPlainText())

        before = self.x_of(curve).copy()
        self.scale([curve, image], typed)
        np.testing.assert_array_equal(image.stack.y_coords, 3.0 * np.arange(5))
        np.testing.assert_array_equal(self.x_of(curve), before)
        self.assertNotIn("pyathina_list_of_operations", curve.profile.attrs)

    def test_folders_the_filter_and_names_that_need_quotes(self) -> None:
        folder = self.window.experiment.create_folder("raw data")
        here, there = self.curve("Fe 1"), self.curve("it's", folder=folder.folder_id)

        def listed(dialog) -> list[str]:
            return [dialog.waves.list.item(row).text() for row in range(dialog.waves.list.count())]

        def chosen_of_two_folders(dialog) -> None:
            self.assertEqual(listed(dialog), ["root:Fe 1", "root:'raw data':it's"])
            self.assertEqual(len(dialog.waves.items()), 2)
            type_scaling(dialog, "x", start="1", step="2", units='a"b')

        self.scale([here, there], chosen_of_two_folders)
        for item in (here, there):
            np.testing.assert_array_equal(self.x_of(item), 1.0 + 2.0 * np.arange(11))
            self.assertEqual(item.profile["energy"].attrs["units"], 'a"b')

        def by_hand(dialog) -> None:
            self.assertEqual(listed(dialog), ["Fe 1"])
            dialog.waves.cmb_folder.setCurrentIndex(dialog.waves.cmb_folder.findData(folder.folder_id))
            self.assertEqual(listed(dialog), ["it's"])
            QTest.keyClicks(dialog.waves.edit_filter, "nothing")
            self.assertEqual(listed(dialog), [])

        self.look([], by_hand)

    def test_what_was_typed_stays_when_other_datasets_are_chosen(self) -> None:
        self.curve("a", [0.0, 1.0, 2.0]), self.curve("b", [5.0, 7.0, 9.0])

        def typed(dialog) -> None:
            row = dialog.rows["x"]
            self.click_names(dialog, "a")
            type_scaling(dialog, "x", step="3")
            self.assertEqual(row.edits["end"].text(), "6")
            self.click_names(dialog, "b")
            self.assertEqual([row.edits[key].text() for key in ("start", "step", "end")], ["5", "3", "11"])
            # Typed back as it was: nothing is typed.
            type_scaling(dialog, "x", step="2")
            self.assertFalse(dialog.btn_do.isEnabled())
            self.assertIn("Type what is to change", dialog.preview.toPlainText())
            # The other two are typed now: what was shown stays.
            type_scaling(dialog, "x", step="3")
            self.choose_type(dialog, "Start and end")
            self.assertEqual([row.edits[key].text() for key in ("start", "step", "end")], ["5", "3", "11"])
            type_scaling(dialog, "x", end="5.5")
            self.assertEqual(row.edits["step"].text(), "0.25")

        self.look([], typed)

    def test_a_number_typed_that_one_of_them_has_already(self) -> None:
        a, b = self.curve("a", [0.0, 1.0, 2.0], units="eV"), self.curve("b", [10.0, 11.0, 12.0], units="nm")

        def typed(dialog) -> None:
            self.click_names(dialog, "a")
            type_scaling(dialog, "x", start="0", step="0.5", units="eV")
            self.click_names(dialog, "a", "b")

        self.scale([], typed)
        for item in (a, b):
            np.testing.assert_allclose(self.x_of(item), [0.0, 0.5, 1.0])
            self.assertEqual(item.profile["energy"].attrs["units"], "eV")

    def test_a_number_that_is_none_or_missing(self) -> None:
        item = self.curve("a")

        def typed(dialog) -> None:
            for text, said in (("", "Type a number for X start."), ("abc", "X start must be a number, not abc."), ("inf", "finite")):
                type_scaling(dialog, "x", start=text)
                self.assertIn(said, dialog.preview.toPlainText())
                self.assertFalse(dialog.btn_do.isEnabled())
                self.assertFalse(dialog.btn_console.isEnabled())
            type_scaling(dialog, "x", start="0,5", step="0,05")  # a decimal comma
            self.assertEqual(dialog.rows["x"].edits["end"].text(), "1")
            type_scaling(dialog, "x", step="0")
            self.assertIn("the 11 points of a would lie on one place", dialog.preview.toPlainText())
            self.assertFalse(dialog.btn_do.isEnabled())

        self.look([item], typed)

    def test_units_of_the_values(self) -> None:
        curve, image = self.curve("line"), self.image("img", (3, 4, 5))

        def typed(dialog) -> None:
            click_box(dialog.chk_values)
            QTest.keyClicks(dialog.edit_values, "counts")
            self.assertEqual(dialog.preview.toPlainText(), 'SetScale d 0, 0, "counts", line, img')

        x = self.x_of(curve).copy()
        self.scale([curve, image], typed)
        self.assertEqual(curve.profile.attrs["units"], "counts")
        self.assertEqual(image.full_stack.data_array.attrs["units"], "counts")
        np.testing.assert_array_equal(self.x_of(curve), x)
        self.assertEqual(image.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["operation"], "set_value_units")
        # Said again: the field shows it, and emptied it takes it away.
        def emptied(dialog) -> None:
            self.assertEqual(dialog.edit_values.text(), "counts")
            click_box(dialog.chk_values)
            dialog.edit_values.selectAll()
            QTest.keyClick(dialog.edit_values, Qt.Key.Key_Backspace)

        self.scale([curve, image], emptied)
        self.assertEqual(curve.profile.attrs["units"], "")

    def test_what_cannot_be_changed_stops_all_of_them(self) -> None:
        stack, curve = self.image("scan", (4, 6, 6)), self.curve("line")
        self.window._alignment_running, self.window._alignment_target_id = True, stack.item_id
        self.addCleanup(setattr, self.window, "_alignment_running", False)
        before = self.x_of(curve).copy()

        def typed(dialog) -> None:
            type_scaling(dialog, "x", start="3")
            QTest.mouseClick(dialog.btn_do, Qt.MouseButton.LeftButton)
            self.assertIn("drift correction of scan", dialog.lbl_error.text())
            self.assertIn("Nothing was changed.", dialog.lbl_error.text())

        self.look([curve, stack], typed)
        np.testing.assert_array_equal(self.x_of(curve), before)
        np.testing.assert_array_equal(stack.stack.x_coords, np.arange(6.0))

    def test_backups_are_left_out_and_named(self) -> None:
        item = self.image("img")
        self.scale([item], lambda dialog: type_scaling(dialog, "x", step="2"))
        self.window.backup_experiment_item(item.item_id)
        [backup] = [one for one in self.window.experiment.items() if one.kind == "backup"]

        def seen(dialog) -> None:
            self.assertEqual([one.name for one in dialog.waves.items()], ["img"])
            self.assertIn(f"Left out: {backup.name} is a backup", dialog.lbl_error.text())

        self.look([item, backup], seen)
        said = self.window.scale_datasets({backup.item_id: SimpleNamespace()})
        self.assertIn("is a backup", said)


class OneDatasetTests(ScalingCase):
    """Every kind of dataset: against numbers worked out by hand."""

    def test_every_axis_of_4d_data_with_integers_and_complex_values(self) -> None:
        for number, kind in enumerate((np.uint16, np.float32, np.complex128)):
            with self.subTest(kind=kind):
                data = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5).astype(kind)
                item = self.image(f"w{number}", data=data)

                def typed(dialog) -> None:
                    self.assertEqual(dialog.lbl_count.text(), "1 dataset selected, 5 × 4 × 3 × 2 points")
                    type_scaling(dialog, "x", start="8", step="-2")
                    type_scaling(dialog, "y", start="-1e-7", step="1e-9", units="m")
                    type_scaling(dialog, "z", start="700", step="0.1", units="eV", label="Photon energy")
                    type_scaling(dialog, "t", start="5", step="60", units="s")

                self.scale([item], typed)
                stack = item.full_stack
                np.testing.assert_allclose(stack.x_coords, [8, 6, 4, 2, 0])
                np.testing.assert_allclose(stack.y_coords, [-1e-7, -0.99e-7, -0.98e-7, -0.97e-7], rtol=1e-12)
                np.testing.assert_allclose(stack.z_coords, [700, 700.1, 700.2], rtol=1e-15)
                np.testing.assert_allclose(stack.data_array["t"].values, [5, 65])
                self.assertEqual(stack.axis_label("z"), "Photon energy (eV)")
                self.assertEqual(stack.data_array.dtype, kind)
                np.testing.assert_array_equal(stack.data_array.values, data)

    def test_uneven_and_falling_axes(self) -> None:
        energies = [690.0, 700.0, 706.0, 706.5, 720.0]
        item = self.image("xas", (5, 3, 4), z=energies, y=[2.0, 1.0, 0.0])

        def units(dialog) -> None:
            type_scaling(dialog, "z", units="eV")
            self.assertIn("uneven points, which stay", dialog.preview.toPlainText())
            self.assertFalse(dialog.btn_console.isEnabled())  # SetScale would make them even
            type_scaling(dialog, "y", units="µm")
            self.assertIn('SetScale/P y 2, -1, "µm", xas', dialog.preview.toPlainText())

        self.scale([item], units)
        np.testing.assert_array_equal(item.stack.z_coords, energies)
        np.testing.assert_array_equal(item.stack.y_coords, [2.0, 1.0, 0.0])

        def first(dialog) -> None:
            self.choose_type(dialog, "Start and end")
            type_scaling(dialog, "z", start="691")
            self.assertIn("become even", dialog.preview.toPlainText())

        self.scale([item], first)
        np.testing.assert_allclose(item.stack.z_coords, np.linspace(691.0, 720.0, 5))

    def test_one_layer_one_column_and_no_point(self) -> None:
        item, column = self.image("img"), self.image("column", (1, 4, 1))
        empty = self.curve("nothing", np.empty(0))

        def layer(dialog) -> None:
            type_scaling(dialog, "z", start="708.5")
            self.assertEqual(dialog.rows["z"].edits["end"].text(), "708.5")
            self.assertFalse(dialog.rows["z"].edits["step"].isEnabled())

        self.scale([item], layer)
        np.testing.assert_array_equal(item.stack.z_coords, [708.5])
        self.scale([column], lambda dialog: type_scaling(dialog, "x", start="3"))
        np.testing.assert_array_equal(column.stack.x_coords, [3.0])
        self.scale([empty], lambda dialog: type_scaling(dialog, "x", units="eV"))
        self.assertEqual(empty.profile["energy"].attrs["units"], "eV")

        # Layers measured again at one energy are possible, pixels on one place are not.
        stack = self.image("again", (3, 4, 5))

        def one_energy(dialog) -> None:
            type_scaling(dialog, "z", start="708.5", step="0")
            self.assertIn("one value for all points", dialog.preview.toPlainText())

        self.scale([stack], one_energy)
        np.testing.assert_array_equal(stack.stack.z_coords, [708.5] * 3)

    def test_an_axis_that_ends_at_zero(self) -> None:
        for columns in (512, 1000, 1024, 2048):
            item = self.image(f"w{columns}", (1, 2, columns))
            for start, end in (("-50", "0"), ("-5", "0"), ("0", "-50"), ("0", "50"), ("-1e-7", "0")):
                with self.subTest(columns=columns, start=start, end=end):
                    def typed(dialog) -> None:
                        self.choose_type(dialog, "Start and end")
                        type_scaling(dialog, "x", start=start, end=end)
                        given = dialog.scalings()[item.item_id].ranges["x"]
                        self.assertEqual(given, (float(start), float(end)))
                        # Calculated from the step instead: the same axis.
                        self.choose_type(dialog, "Start and step")
                        np.testing.assert_allclose(
                            dialog.scalings()[item.item_id].ranges["x"], given, atol=1e-12 * abs(given[1] - given[0])
                        )

                    self.look([item], typed)

    def test_numbers_are_shown_as_they_are(self) -> None:
        now = axes_now(self.curve("w", 0.1 * np.arange(4)))["x"]
        self.assertEqual([number_text(value) for value in (now.start, now.step, now.end)], ["0", "0.1", "0.3"])
        self.assertEqual(number_text(1486.123456789012), "1486.123456789012")
        self.assertEqual(new_numbers(now, AxisTyped(start=1.0, step=0.1, numbers=True), START_AND_STEP), (1.0, 0.1, 1.3))


class CommandTests(ScalingCase):
    def test_the_lines_do_in_the_console_what_do_it_does(self) -> None:
        """Each kind of dataset twice: Do It on one, its lines on the twin."""
        cases = (
            ("curves", lambda name: [self.curve(name), self.curve(name + " 2", [5.0, 3.0, 1.0])], "x"),
            ("images", lambda name: [self.image(name), self.image(name + "b", (3, 4, 9))], "xyz"),
            ("4D", lambda name: [self.image(name, (2, 3, 4, 5))], "xyzt"),
        )
        for kind, made, letters in cases:
            for type_ in ("Start and step", "Start and end", "Step and end"):
                with self.subTest(kind=kind, type=type_):
                    base = f"{kind}{type_}".replace(" ", "")
                    ours, twins = made(base), made(base + "_twin")
                    lines = []

                    def typed(dialog) -> None:
                        self.choose_type(dialog, type_)
                        for letter in letters:
                            texts = {"start": "-2.5", "step": "0.3", "end": "77"}
                            row = dialog.rows[letter]
                            type_scaling(dialog, letter, units="µm", **{
                                key: text for key, text in texts.items() if key != row.calculated(dialog.cmb_type.currentData())
                            })
                        click_box(dialog.chk_values)
                        QTest.keyClicks(dialog.edit_values, "counts")
                        lines.append(dialog.preview.toPlainText())

                    self.look(twins, typed)
                    self.scale(ours, typed)
                    console = self.window._console_window()
                    for line in lines[0].splitlines():
                        console.run_igor_command(line)
                    for item, twin in zip(ours, twins):
                        twin = self.window.experiment.get(twin.item_id)
                        for (letter, one), other in zip(axes_now(item).items(), axes_now(twin).values()):
                            np.testing.assert_allclose(
                                (one.start, one.end), (other.start, other.end), rtol=1e-12, atol=1e-12, err_msg=letter
                            )
                            self.assertEqual(one.units, other.units)
                        one, other = (each.profile if each.full_stack is None else each.full_stack.data_array for each in (item, twin))
                        self.assertEqual(one.attrs["units"], other.attrs["units"])

    def test_to_console_and_copy(self) -> None:
        item = self.image("img")
        sent = []

        def typed(dialog) -> None:
            type_scaling(dialog, "x", step="2", label="Place")
            type_scaling(dialog, "y", step="3")
            dialog.context.to_console = sent.append
            QTest.mouseClick(dialog.btn_console, Qt.MouseButton.LeftButton)

        self.look([item], typed)
        [line] = sent
        self.assertNotIn("\n", line)
        self.assertEqual(
            line.split(" // ")[0], 'SetScale/P x 0, 2, "px", img; SetScale/P y 0, 3, "px", img'
        )
        self.window._console_window().run_igor_command(line)
        item = self.window.experiment.get(item.item_id)
        np.testing.assert_array_equal(item.stack.x_coords, 2.0 * np.arange(7))
        np.testing.assert_array_equal(item.stack.y_coords, 3.0 * np.arange(5))

        def label_only(dialog) -> None:
            type_scaling(dialog, "x", label="Place")
            self.assertFalse(dialog.btn_console.isEnabled() or dialog.btn_copy.isEnabled())
            self.assertTrue(dialog.btn_do.isEnabled())

        self.scale([item], label_only)
        self.assertEqual(item.stack.axis_label("x"), "Place (px)")


class WaysToItTests(ScalingCase):
    def opened(self, act) -> ChangeScalingDialog:
        seen = []

        def used(dialog) -> int:
            seen.append((dialog.waves.items(), dialog.chk_graph.isChecked(), dialog.chk_graph.isEnabled(), list(dialog._graph)))
            return 0

        with patch.object(ChangeScalingDialog, "exec", used):
            act()
        [found] = seen
        return SimpleNamespace(names=[item.name for item in found[0]], only=found[1], can=found[2], graph=found[3])

    @staticmethod
    def entry(menu):
        [action] = [action for action in menu.actions() if action.text() == "Change Scaling…"]
        return action

    def menu_entry(self):
        """Data > Change Scaling… in the menu bar."""
        [data] = [action.menu() for action in self.window.menuBar().actions() if action.text() == "Data"]
        return self.entry(data)

    def test_the_menu_takes_nothing_by_itself(self) -> None:
        item = self.image("img")
        self.window.display_experiment_item(item.item_id)
        self.window.workspace.select_datasets([item.item_id])
        found = self.opened(self.menu_entry().trigger)
        self.assertEqual((found.names, found.only), ([], False))

    def test_right_click_in_the_data_browser(self) -> None:
        items = [self.curve("a"), self.image("b"), self.curve("c")]
        self.window._refresh_browser()
        workspace = self.window.workspace
        workspace.select_datasets([items[0].item_id, items[2].item_id])
        menus = []
        with patch("PyQt6.QtWidgets.QMenu.exec", lambda menu, *_args: menus.append(menu)):
            tree_item = workspace._browser_items[items[2].item_id]
            workspace._show_data_context_menu(workspace.data_tree.visualItemRect(tree_item).center())
        found = self.opened(self.entry(menus[-1]).trigger)
        self.assertEqual(found.names, ["a", "c"])

    def test_right_click_on_an_image_a_profile_and_a_graph_of_several(self) -> None:
        image, one, two = self.image("img"), self.curve("one"), self.curve("two")
        self.window._refresh_browser()
        self.window.display_experiment_item(image.item_id)
        shown = self.window.stack_display_windows[image.item_id]
        graph = self.window.display_saved_profile(one)
        self.window._add_dropped_profiles(graph, [two.item_id])
        for look, names in ((shown.viewer.look, ["img"]), (graph.graph_look, ["one", "two"])):
            with self.subTest(names=names):
                look.window.raise_()
                QApplication.processEvents()
                menu = graph_menu(look)
                entry = self.entry(menu)
                menu.close()
                found = self.opened(entry.trigger)
                self.assertEqual((found.names, found.only, found.can), (names, True, True))

    def test_right_click_on_one_graph_of_the_saved_profiles_of_an_image(self) -> None:
        image = self.image("img", (1, 20, 30))
        self.window.display_experiment_item(image.item_id)
        display = self.window.stack_display_windows[image.item_id]
        for row in (2.0, 9.0):
            display.viewer._set_line_roi_points(QPointF(5.0, row), QPointF(20.0, row))
            display.viewer.set_line_profile_defined(True)
            display.viewer.line_roi.show()
            self.window._set_active_window(image.item_id, display)
            self.window.plot_line_profile()
            self.window.line_profile_window.btn_save_profile.click()
        self.window.show_saved_profiles_overview(image.item_id)
        [overview] = [one for one in QApplication.topLevelWidgets() if isinstance(one, SavedProfilesOverviewWindow) and one.isVisible()]
        saved = [item.name for item in self.window.experiment.items() if item.kind == "line profile"]
        [look] = overview.graph_looks.values()
        QApplication.processEvents()
        menu = graph_menu(look)
        entry = self.entry(menu)
        menu.close()
        self.assertEqual(sorted(self.opened(entry.trigger).names), sorted(saved))

    def test_a_live_profile_has_only_the_curves_added_to_it(self) -> None:
        image, saved = self.image("img", (4, 6, 6)), self.curve("saved", np.arange(4.0))
        self.window.display_experiment_item(image.item_id)
        display = self.window.stack_display_windows[image.item_id]
        display.show_roi(True)
        self.window._set_active_window(image.item_id, display)
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        self.assertEqual(self.window._datasets_of_graph(profile), [])
        self.window._add_dropped_profiles(profile, [saved.item_id])
        self.assertEqual(self.window._datasets_of_graph(profile), [saved.item_id])

    def test_the_slice_viewer(self) -> None:
        item = self.image("cube", (5, 6, 7))
        self.window._show_slice_viewer(item)
        [viewer] = self.window.slice_viewer_windows.values()
        menus = []
        with patch("PyQt6.QtWidgets.QMenu.popup", lambda menu, *_args: menus.append(menu)), \
                patch("PyQt6.QtWidgets.QMenu.exec", lambda menu, *_args: menus.append(menu)):
            viewer._view_menu(next(iter(viewer.views.values())), None)
        found = self.opened(self.entry(menus[-1]).trigger)
        self.assertEqual((found.names, found.only), (["cube"], True))
        self.scale([item], lambda dialog: type_scaling(dialog, "z", start="700", units="eV"))
        np.testing.assert_array_equal(viewer.dataset.z_coords, 700.0 + np.arange(5))


class WhatFollowsTests(ScalingCase):
    def test_restore_from_backup_goes_back_for_each(self) -> None:
        items = [self.image("a"), self.image("b", (1, 4, 9))]
        for item in items:
            self.window.backup_experiment_item(item.item_id)
        self.scale(items, lambda dialog: type_scaling(dialog, "x", start="9", step="0.5", units="µm"))
        self.window.restore_experiment_backup(items[0].item_id)
        np.testing.assert_array_equal(items[0].stack.x_coords, np.arange(7.0))
        self.assertEqual(items[0].stack.axis_units("x"), "px")
        np.testing.assert_allclose(items[1].stack.x_coords, 9.0 + 0.5 * np.arange(9))

    def test_marks_zoom_and_profiles_follow_each_image(self) -> None:
        items = [self.image(name, (1, 20, 30)) for name in ("a", "b")]
        displays = []
        for item in items:
            self.window.display_experiment_item(item.item_id)
            display = self.window.stack_display_windows[item.item_id]
            display.viewer.drawing_layer.add_record({"kind": "ellipse", "pin": "image", "points": [[2.0, 4.0], [6.0, 8.0]]})
            display.viewer._set_line_roi_points(QPointF(5.0, 2.0), QPointF(20.0, 2.0))
            display.viewer.set_line_profile_defined(True)
            display.viewer.line_roi.show()
            self.window._set_active_window(item.item_id, display)
            self.window.plot_line_profile()
            self.window.line_profile_window.btn_save_profile.click()
            display.viewer.plot.vb.setRange(xRange=(10.0, 20.0), yRange=(5.0, 10.0), padding=0.0)
            displays.append(display)
        profiles = [item for item in self.window.experiment.items() if item.kind == "line profile"]
        self.assertEqual(len(profiles), 2)

        def typed(dialog) -> None:
            for letter in "xy":
                type_scaling(dialog, letter, start="100", step="0.1", units="µm")

        self.scale(items, typed)
        QApplication.processEvents()
        for display, profile in zip(displays, profiles):
            [record] = [one for one in display.viewer.drawing_layer.records() if one["kind"] == "ellipse"]
            np.testing.assert_allclose(record["points"], [[100.2, 100.4], [100.6, 100.8]])
            np.testing.assert_allclose(get_analysis_metadata(profile)["geometry"]["start_physical"], (100.5, 100.2), atol=0.06)
            left, right = display.viewer.plot.vb.viewRange()[0]
            self.assertAlmostEqual((left + right) / 2, 101.5, places=6)

    def test_a_graph_with_several_curves_is_drawn_once_all_have_their_scale(self) -> None:
        one, two = self.curve("one", units="eV"), self.curve("two", units="eV")
        graph = self.window.display_saved_profile(one)
        self.window._add_dropped_profiles(graph, [two.item_id])
        self.scale([one, two], lambda dialog: type_scaling(dialog, "x", start="0", step="0.1", units="nm"))
        np.testing.assert_allclose(graph._x, 0.1 * np.arange(11), atol=1e-14)
        np.testing.assert_allclose(graph._dropped_profiles[0]["x"], 0.1 * np.arange(11), atol=1e-14)
        self.assertNotIn("the graph's in", self.window.statusBar().currentMessage())
        graph.close()

    def test_a_graph_shows_its_curves_at_their_new_places(self) -> None:
        places = lambda item: (item.profile["energy"].values[0], item.profile["energy"].values[-1])
        for changed in ("both", "the added one"):
            with self.subTest(changed):
                one, two = self.curve("one", np.arange(31.0), units="eV"), self.curve("two", np.linspace(0.0, 30.0, 61), units="eV")
                graph = self.window.display_saved_profile(one)
                self.window._add_dropped_profiles(graph, [two.item_id])
                items = [one, two] if changed == "both" else [two]
                self.scale(items, lambda dialog: type_scaling(dialog, "x", start="700", step="2"))
                first, last = zip(places(one), places(two))
                low, high = graph.plot_widget.viewRange()[0]
                margin = 0.1 * (max(last) - min(first))
                self.assertTrue(min(first) - margin < low <= min(first) and max(last) <= high < max(last) + margin, (low, high))
                # Zoomed by the user it stays there.
                graph.plot_widget.setXRange(710.0, 720.0, padding=0)
                self.scale([two], lambda dialog: type_scaling(dialog, "x", step="3"))
                np.testing.assert_allclose(graph.plot_widget.viewRange()[0], (710.0, 720.0))
                graph.close()

    def test_a_line_in_two_windows_stays_on_its_pixels(self) -> None:
        image = self.image("Fe", (1, 30, 40))  # the values count the pixels
        for _ in range(2):
            display = self.window.display_experiment_item(image.item_id)
            self.window._set_active_window(image.item_id, display)
            display.viewer._set_line_roi_points(QPointF(3.0, 10.0), QPointF(33.0, 10.0))
            display.viewer.set_line_profile_defined(True)
        self.assertEqual(len(self.window._stack_displays_for_item(image.item_id)), 2)
        self.window.plot_line_profile(source_display=display)
        profile = self.window.line_profile_window
        for step in ("0.5", "3", "-0.1"):
            self.scale([image], lambda dialog: type_scaling(dialog, "x", step=step))
            QApplication.processEvents()
            np.testing.assert_allclose(profile._y[[0, -1]], (403.0, 433.0), atol=1e-6)
            self.assertAlmostEqual(profile._x[-1], 30.0 * abs(float(step)))
            for window in self.window._stack_displays_for_item(image.item_id):
                ends = np.array(window.viewer.get_line_profile_points())
                np.testing.assert_allclose(ends[:, 0], np.array([3.0, 33.0]) * float(step), atol=1e-6)

    def test_saved_and_opened_again(self) -> None:
        curve, image = self.curve("line"), self.image("img", (3, 4, 5))

        def typed(dialog) -> None:
            type_scaling(dialog, "x", start="7", step="-0.1", units="Å", label="Place")
            click_box(dialog.chk_values)
            QTest.keyClicks(dialog.edit_values, "counts")

        self.scale([curve, image], typed)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scaled.pye"
            save_experiment_hdf5(self.window.experiment, path)
            again = load_experiment_hdf5(path)
        for item in (curve, image):
            other = next(one for one in again.items() if one.name == item.name)
            self.assertEqual(axes_now(other)["x"], axes_now(item)["x"])
            attrs = (other.profile if other.full_stack is None else other.full_stack.data_array).attrs
            self.assertEqual(attrs["units"], "counts")

    def test_the_window_is_gone_once_it_has_closed(self) -> None:
        self.look([self.curve("a")], lambda _dialog: None)
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        self.assertEqual(self.window.findChildren(ChangeScalingDialog), [])

    def test_long_names_do_not_widen_it(self) -> None:
        widths = []
        self.window.experiment.create_folder("raw_data_" * 20)
        for name in ("a", "Co_L3_scan_014_" + "and_much_more_" * 12):
            self.look([self.curve(name)], lambda dialog: (widths.append(dialog.minimumSizeHint().width()), type_scaling(dialog, "x", step="2")))
        self.assertEqual(widths[0], widths[1])


if __name__ == "__main__":
    unittest.main()
