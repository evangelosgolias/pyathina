"""Image > Filters > Second Derivative… and Data >
Convert Angles to k… in the main window (the user's picks 1A and 2A of 2026-12-19)."""

from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.band_sharpen_dialog import SharpenDialog
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.k_conversion import K_PER_ROOT_EV
from pyathina.k_conversion_dialog import KConversionDialog
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase

ENERGY = 42.0 + 0.5 * np.arange(9)
THETA = np.linspace(-14.0, 16.0, 31)


def parabola_map() -> ImageStack:
    values = np.broadcast_to((ENERGY**2)[:, None, None], (9, 6, 8)).copy() + np.arange(8.0)[None, None, :]
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": ENERGY, "y": np.arange(6.0), "x": np.arange(8.0)})
    da.coords["z"].attrs.update(long_name="Energy", units="eV")
    da.coords["x"].attrs.update(long_name="kx", units="1/Å")
    return ImageStack.from_xarray(da, name="bands")


def angle_scan() -> ImageStack:
    values = np.broadcast_to(THETA[None, None, :], (5, 3, 31)).copy()
    energy = np.linspace(40.0, 44.0, 5)
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": energy, "y": np.arange(3.0), "x": THETA})
    da.coords["z"].attrs.update(long_name="Energy", units="eV")
    da.coords["x"].attrs.update(long_name="theta", units="deg")
    return ImageStack.from_xarray(da, name="scan")


class BandToolsTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("band_sharpen", "k_conversion")

    def test_the_waiting_cursor_goes_also_without_memory(self) -> None:
        self.show(angle_scan())
        with (
            patch.object(KConversionDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch("pyathina.app_band_tools.convert", side_effect=MemoryError("Unable to allocate 1 GiB")),
            self.assertRaises(MemoryError),
        ):
            self.window.convert_angles_to_k()
        waiting = QApplication.overrideCursor() is not None
        while QApplication.overrideCursor() is not None:  # (for the tests after this one)
            QApplication.restoreOverrideCursor()
        self.assertFalse(waiting)

    def show(self, stack: ImageStack):
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id, display)
        return display

    def names(self) -> dict:
        return {item.name: item for item in self.window.experiment.items()}

    # ------------------------------------------------ second derivative
    def test_the_dialog_offers_what_fits_the_data(self) -> None:
        dialog = SharpenDialog(parabola_map(), 2)
        self.addCleanup(dialog.deleteLater)
        along = lambda: [dialog.cmb_along.itemText(i) for i in range(dialog.cmb_along.count())]  # noqa: E731
        self.assertEqual(along(), ["kx", "y", "Energy (layers)"])
        self.assertFalse(dialog.spin_factor.isEnabled())  # of the curvature only
        dialog.cmb_along.setCurrentIndex(2)
        dialog.update_preview()
        np.testing.assert_allclose(dialog.image.image, -2.0)  # −d²(E²)/dE², bands bright
        self.assertEqual(dialog.result_name(), "bands_d2")
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature2d"))
        self.assertEqual(along(), ["kx and y (each layer)", "kx and Energy", "y and Energy"])
        self.assertTrue(dialog.spin_factor.isEnabled())
        self.assertEqual(dialog.result_name(), "bands_curv2d")
        # A single image has no layers to go along.
        single = SharpenDialog(ImageStack(np.zeros((1, 4, 5)), name="one"))
        self.addCleanup(single.deleteLater)
        self.assertEqual(single.cmb_along.count(), 2)
        # A flat plane has no curvature: the preview says so, and Apply does.
        single.cmb_method.setCurrentIndex(single.cmb_method.findData("curvature"))
        single.update_preview()
        self.assertTrue(single.btn_apply.isEnabled())
        self.assertIn("no curvature", single.lbl_preview.text())

    def test_the_preview_draws_uneven_energies_at_their_places(self) -> None:
        # 0.1 eV steps far below E_F, 0.01 eV near it; a flat band at −1.2 eV
        # (layer 8). Drawn evenly, it stood near −1.78 eV on the preview's axis.
        energies = np.r_[np.arange(-2.0, -0.4, 0.1), np.arange(-0.4, 0.1001, 0.01)]
        data = np.exp(-((energies - energies[8]) ** 2) / (2 * 0.08**2))[:, None, None] * np.ones((1, 5, 9))
        da = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": energies, "y": np.arange(5.0), "x": np.arange(9.0)})
        da.coords["z"].attrs.update(long_name="Energy", units="eV")
        dialog = SharpenDialog(ImageStack.from_xarray(da, name="fine"), 0)
        self.addCleanup(dialog.deleteLater)
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("second"))
        dialog.cmb_along.setCurrentIndex(dialog._index_of(("z",)))
        dialog.update_preview()
        image = dialog.image
        self.assertEqual(int(np.argmax(image.image[:, 4])), 8)  # the band's own row
        painted = image._grid  # the rows painted, evenly, for the uneven energies
        self.assertIsNotNone(painted)
        rect = image.mapRectToParent(image.boundingRect())
        for index in (8, 20, 40):  # each energy lies in the rows of its own layer
            fraction = (energies[index] - rect.top()) / rect.height()
            row = int(fraction * painted[0].shape[0])
            self.assertEqual(int(np.ravel(painted[0])[row]), index)

    def test_the_preview_through_the_layers_has_the_dataset_s_c0(self) -> None:
        # f = a E², the middle ky (row 3, the preview's cut) ten times dimmer.
        # The result takes C₀ = 0.05 × the largest f′² of the whole dataset:
        # at a = 1 the last, one-sided step, (46 + 45.5)². The preview took
        # the dim plane's own, a hundred times smaller: other line widths.
        dim = np.array([1.0, 1.0, 1.0, 0.1, 1.0, 1.0])
        values = dim[None, :, None] * (ENERGY**2)[:, None, None] * np.ones((9, 6, 8))
        da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": ENERGY, "y": np.arange(6.0), "x": np.arange(8.0)})
        stack = ImageStack.from_xarray(da, name="dim")
        dialog = SharpenDialog(stack, 2)
        self.addCleanup(dialog.deleteLater)
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature"))
        dialog.cmb_along.setCurrentIndex(dialog._index_of(("z",)))
        dialog.update_preview()
        self.assertEqual(dialog.lbl_preview.text(), "y 3")
        c0 = 0.05 * (46.0 + 45.5) ** 2
        inner = ENERGY[1:-1, None]  # f′ = 0.2 E, f″ = 0.2 there; bands bright: −C
        expected = -0.2 / (c0 + (0.2 * inner) ** 2) ** 1.5 * np.ones((1, 8))
        np.testing.assert_allclose(dialog.image.image[1:-1], expected, rtol=1e-12)
        # And so the preview is the result's plane, also of the 2D curvature.
        from pyathina.band_sharpen import sharpen_stack

        np.testing.assert_allclose(dialog.image.image, sharpen_stack(stack, "curvature", ("z",)).data[:, 3], rtol=1e-12)
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature2d"))
        dialog.cmb_along.setCurrentIndex(dialog._index_of(("x", "z")))
        dialog.update_preview()
        np.testing.assert_allclose(dialog.image.image, sharpen_stack(stack, "curvature2d", ("x", "z")).data[:, 3], rtol=1e-12)

    def test_the_preview_says_why_an_axis_cannot_be_taken(self) -> None:
        energy = ENERGY.copy()
        energy[4] = energy[3]  # one energy twice
        da = parabola_map().data_array.assign_coords(z=energy)
        dialog = SharpenDialog(ImageStack.from_xarray(da, name="twice"), 2)
        self.addCleanup(dialog.deleteLater)
        dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature"))
        dialog.cmb_along.setCurrentIndex(dialog._index_of(("z",)))
        dialog.update_preview()
        self.assertIn("43.5 twice (points 3 and 4)", dialog.lbl_preview.text())
        self.assertFalse(dialog.btn_apply.isEnabled())

    def run_sharpen(self, **choices) -> None:
        def answer(dialog) -> QDialog.DialogCode:
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData(choices.get("method", "second")))
            dialog.cmb_along.setCurrentIndex(dialog._index_of(choices.get("axes", ("z",))))
            dialog.spin_width.setValue(choices.get("width", 1))
            dialog.cmb_result.setCurrentIndex(dialog.cmb_result.findData(choices.get("result", "new")))
            return QDialog.DialogCode.Accepted

        with patch.object(SharpenDialog, "exec", answer):
            self.window.run_command("second_derivative")

    def test_an_empty_layer_in_the_window_does_not_stop_the_others(self) -> None:
        """Apply was gray where the layer shown was empty; the calculation
        gives 0 for that one, and refuses a dataset that is empty altogether."""
        def pressed(dialog) -> QDialog.DialogCode:
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData(method))
            dialog.cmb_along.setCurrentIndex(dialog._index_of(axes))
            dialog.update_preview()
            self.assertIn("no curvature", dialog.lbl_preview.text())
            self.assertTrue(dialog.btn_apply.isEnabled())
            dialog.btn_apply.click()
            return QDialog.DialogCode(dialog.result())

        rows = np.arange(12.0)[:, None]
        values = np.zeros((2, 12, 9)) + np.exp(-((rows - 5.0 - 0.1 * np.arange(9.0)) ** 2) / 4.0)
        values[0] = 0.0  # no beam
        for method, axes, suffix in (("curvature", ("y",), "curv"), ("curvature2d", ("x", "y"), "curv2d")):
            for name, data, works in ((f"half_{suffix}", values, True), (f"empty_{suffix}", values * 0.0, False)):
                with self.subTest(method=method, name=name):
                    self.show(ImageStack(data, name=name))
                    warnings: list[str] = []
                    with patch.object(SharpenDialog, "exec", pressed), patch.object(
                        QMessageBox, "warning", lambda *args: warnings.append(args[2])
                    ):
                        self.window.run_command("second_derivative")
                    made = self.names().get(f"{name}_{suffix}")
                    self.assertEqual((made is not None, len(warnings)), (works, not works))
                    if works:
                        np.testing.assert_array_equal(made.stack.data[0], 0.0)
                        self.assertGreater(made.stack.data[1].max(), 0.01)
                    else:
                        self.assertIn("no curvature to scale", warnings[0])

    def test_a_new_dataset_or_in_place_with_a_backup(self) -> None:
        self.show(parabola_map())
        self.run_sharpen()
        saved = self.names()["bands_d2"]
        np.testing.assert_allclose(saved.stack.data, -2.0)
        np.testing.assert_array_equal(saved.stack.z_coords, ENERGY)
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["method"], record["axes"]), ("second_derivative", "second", ["z"]))
        self.assertEqual(record["source"]["item_id"], self.item_id)
        self.assertEqual(record["derivatives"], "per axis unit")
        self.assertIn(saved.item_id, self.window.stack_display_windows)  # shown at once
        # The map itself is as it was.
        source = self.window.experiment.get(self.item_id)
        np.testing.assert_allclose(source.stack.data[:, 0, 0], ENERGY**2)
        # In place: the dataset changes and keeps a backup.
        self.window._set_active_window(self.item_id, self.window.stack_display_windows[self.item_id])
        self.run_sharpen(axes=("x",), result="replace")
        np.testing.assert_allclose(source.stack.data, 0.0, atol=1e-9)  # linear along kx
        self.assertIsNotNone(self.window.experiment.backup_for(self.item_id))

    def test_points_that_are_averaged_are_told_once(self) -> None:
        # Also of 4D data, of which each chunk says it.
        energy = np.r_[ENERGY[:4], ENERGY[3] + 0.001, ENERGY[4:]]
        values = np.random.default_rng(1).normal(size=(3, 10, 6, 8))
        da = xr.DataArray(values, dims=("t", "z", "y", "x"), coords={"t": np.arange(3.0), "z": energy, "y": np.arange(6.0), "x": np.arange(8.0)})
        for data, name in ((da.isel(t=0, drop=True), "bands"), (da, "chunks")):
            self.show(ImageStack.from_xarray(data, name=name))
            self.window.experiment.get(self.item_id).all_chunks = name == "chunks"
            self.run_sharpen(method="laplacian", axes=("x", "z"))
            told = "10 points along an axis are 9 different places"
            self.assertEqual(self.window.statusBar().currentMessage().count(told), 1)
            saved = self.names()[f"{name}_lap"]
            self.assertEqual(saved.is_4d, name == "chunks")
            record = (saved.full_stack if saved.is_4d else saved.stack).data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(record["remark"].count(told), 1)

    # ------------------------------------------------------- angles to k
    def test_the_k_dialog_guesses_the_axes(self) -> None:
        dialog = KConversionDialog(angle_scan())
        self.addCleanup(dialog.deleteLater)
        settings = dialog.settings()
        self.assertEqual((settings.energy_axis, settings.angle_axis, settings.second), ("z", "x", None))
        self.assertFalse(dialog.spin_photon.isEnabled())  # kinetic energies need no hν
        dialog.cmb_kind.setCurrentIndex(dialog.cmb_kind.findData("binding"))
        self.assertTrue(dialog.spin_photon.isEnabled() and dialog.spin_work.isEnabled())
        dialog.cmb_second.setCurrentIndex(dialog.cmb_second.findData("photon"))
        self.assertFalse(dialog.spin_photon.isEnabled())  # it is an axis now
        self.assertFalse(dialog.spin_inner.isHidden())
        self.assertEqual(dialog.settings().second_axis, "y")
        self.assertEqual(dialog.result_name(), "scan_k")
        # What it reads and gives shows before converting; doubts in words.
        dialog.cmb_second.setCurrentIndex(dialog.cmb_second.findData("deflector"))
        self.assertEqual((dialog.settings().second, dialog.settings().geometry), ("angle", "deflector"))
        self.assertIn("angles -14° to 16°", dialog.lbl_reads.text())
        self.assertIn("Check: the second angle's axis has the unit 'px'", dialog.lbl_reads.text())
        dialog.cmb_second.setCurrentIndex(0)
        self.assertNotIn("Check", dialog.lbl_reads.text())
        dialog.spin_zero.setValue(-80.0)
        self.assertIn("90°", dialog.lbl_reads.text())
        self.assertFalse(dialog.btn_convert.isEnabled())
        dialog.spin_zero.setValue(0.0)
        self.assertTrue(dialog.btn_convert.isEnabled())
        # An image (energy against angle) has no third axis for a second one.
        image = angle_scan().data_array.isel(y=[0]).transpose("y", "z", "x").data
        da = xr.DataArray(image, dims=("z", "y", "x"), coords={"z": [0.0], "y": np.linspace(40, 44, 5), "x": THETA})
        da.coords["y"].attrs["units"] = "eV"
        da.coords["x"].attrs["units"] = "deg"
        flat = KConversionDialog(ImageStack.from_xarray(da, name="cut"))
        self.addCleanup(flat.deleteLater)
        self.assertEqual((flat.settings().energy_axis, flat.settings().angle_axis), ("y", "x"))
        self.assertEqual(flat.cmb_second.count(), 1)

    def test_the_k_dialog_doubts_energies_above_the_fermi_level(self) -> None:
        stack = angle_scan()
        # Of a window around the Fermi level it cannot be told, and k is the same to a thousandth.
        for unit, ends, told in (("eV", (-6.0, 0.2), True), ("meV", (-300.0, 100.0), True), ("meV", (-48.0, 52.0), False)):
            energy = np.linspace(*ends, 5)
            for values, right, wrong in ((energy, "fermi", "binding"), (-energy, "binding", "fermi")):
                scan = stack.data_array.assign_coords(z=("z", values, {"long_name": "Energy", "units": unit}))
                dialog = KConversionDialog(ImageStack.from_xarray(scan, name="scan"))
                self.addCleanup(dialog.deleteLater)
                dialog.spin_photon.setValue(21.22)
                dialog.cmb_kind.setCurrentIndex(dialog.cmb_kind.findData(right))
                self.assertNotIn("Check", dialog.lbl_reads.text())
                calm = dialog.lbl_reads.styleSheet()
                dialog.cmb_kind.setCurrentIndex(dialog.cmb_kind.findData(wrong))
                self.assertEqual("counted the other way?" in dialog.lbl_reads.text(), told)
                self.assertEqual(dialog.lbl_reads.styleSheet() != calm, told)
                self.assertTrue(dialog.btn_convert.isEnabled())  # only a doubt

    def test_the_k_dialog_counts_the_energies_above_the_fermi_level(self) -> None:
        # Nine points on one side and one farther off on the other: the one
        # decided (told for one above, silent for nine).
        near, far = np.linspace(0.1, 0.9, 9), -10.0
        for values, above_as_fermi in ((np.r_[far, near], True), (np.sort(-np.r_[far, near]), False)):
            scan = angle_scan().data_array.isel(z=[0] * 10).assign_coords(z=("z", values, {"long_name": "Energy", "units": "eV"}))
            dialog = KConversionDialog(ImageStack.from_xarray(scan, name="scan"))
            self.addCleanup(dialog.deleteLater)
            for kind, told in (("fermi", above_as_fermi), ("binding", not above_as_fermi)):
                dialog.cmb_kind.setCurrentIndex(dialog.cmb_kind.findData(kind))
                self.assertEqual("counted the other way?" in dialog.lbl_reads.text(), told)

    def test_the_k_dialog_offers_only_what_can_be_converted(self) -> None:
        dialog = KConversionDialog(angle_scan())
        self.addCleanup(dialog.deleteLater)

        def choose(box, data) -> None:
            box.setCurrentIndex(box.findData(data))

        def refused(words: str) -> None:
            self.assertFalse(dialog.btn_convert.isEnabled())
            self.assertRegex(dialog.lbl_reads.text(), words)

        choose(dialog.cmb_angle, "z")  # as the energy
        refused("an axis each")
        choose(dialog.cmb_angle, "x")
        self.assertTrue(dialog.btn_convert.isEnabled())
        choose(dialog.cmb_second, "photon")  # the energies are kinetic ones
        refused("kinetic energy does not say")
        choose(dialog.cmb_second, "tilt")
        self.assertTrue(dialog.btn_convert.isEnabled())
        dialog.spin_second_zero.setValue(-89.0)  # 0 to 2 become 89 to 91
        refused("second axis")
        # Each angle below 90°, the two of a deflector together above it.
        dialog.spin_second_zero.setValue(-80.0)
        dialog.spin_zero.setValue(-60.0)
        self.assertTrue(dialog.btn_convert.isEnabled())
        choose(dialog.cmb_second, "deflector")
        refused("from normal emission everywhere")
        # A part below 90°: converted, and the rest is told.
        dialog.spin_zero.setValue(-15.0)
        dialog.spin_second_zero.setValue(-85.0)
        self.assertTrue(dialog.btn_convert.isEnabled())
        self.assertRegex(dialog.lbl_reads.text(), r"Check: .*\d % of the directions are 90° or more")
        # The range of k by the deflector's own formula.
        dialog.spin_second_zero.setValue(-40.0)
        dialog.spin_zero.setValue(0.0)
        eta = np.radians(np.hypot(16.0, 40.0))
        k = K_PER_ROOT_EV * np.sqrt(44.0) * np.radians(16.0) * np.sin(eta) / eta
        self.assertIn(f"to {k:.3g} 1/Å.", dialog.lbl_reads.text())
        dialog.spin_points.setValue(1)
        refused("One point cannot hold k")
        dialog.spin_points.setValue(2)
        self.assertTrue(dialog.btn_convert.isEnabled())

    def test_convert_makes_a_dataset_on_k(self) -> None:
        self.show(angle_scan())
        answers = iter([-80.0, 1.0])  # first a normal emission that cannot be, then a good one
        warnings = []

        def answer(dialog) -> QDialog.DialogCode:
            dialog.spin_zero.setValue(next(answers))
            return QDialog.DialogCode.Accepted

        with patch.object(KConversionDialog, "exec", answer), patch.object(
            QMessageBox, "warning", lambda *args: warnings.append(args[2])
        ):
            self.window.run_command("convert_angles_to_k")
        self.assertEqual(len(warnings), 1)  # said, and asked again
        self.assertIn("90°", warnings[0])
        saved = self.names()["scan_k"]
        k = saved.stack.x_coords
        self.assertEqual(saved.stack.axis_units("x"), "1/Å")
        for layer, e_kin in enumerate(saved.stack.z_coords):
            with np.errstate(invalid="ignore"):
                expected = np.degrees(np.arcsin(k / (K_PER_ROOT_EV * np.sqrt(e_kin)))) + 1.0
            inside = (expected >= THETA[0]) & (expected <= THETA[-1])
            np.testing.assert_allclose(saved.stack.data[layer, 1, inside], expected[inside], atol=1e-5)
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["angle_axis"], record["normal_emission"]), ("convert_angles_to_k", "x", 1.0))
        self.assertEqual(record["energy_kind"], "Kinetic energy")
        self.assertNotIn("photon_energy_eV", record)
        # The scan itself stays in angles.
        self.assertEqual(self.window.experiment.get(self.item_id).stack.axis_units("x"), "deg")

    def test_a_map_partly_beyond_90_degrees_is_told(self) -> None:
        wide = angle_scan().data_array.assign_coords(y=("y", [-70.0, 0.0, 70.0], {"units": "deg"}), x=("x", 5.0 * THETA, {"units": "deg"}))
        self.show(ImageStack.from_xarray(wide, name="scan"))

        def answer(dialog) -> QDialog.DialogCode:
            dialog.cmb_second.setCurrentIndex(dialog.cmb_second.findData("deflector"))
            return QDialog.DialogCode.Accepted

        with patch.object(KConversionDialog, "exec", answer):
            self.window.run_command("convert_angles_to_k")
        self.assertRegex(self.window.statusBar().currentMessage(), r"as scan_k\. [\d.]+ % of the directions are 90° or more .* stay empty\.$")
        record = self.names()["scan_k"].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertIn("stay empty", record["remark"])

    def test_the_preview_has_rows_up_and_complex_data_are_refused_in_words(self) -> None:
        # A flat band (the same in every column) must preview as a level line.
        dialog = SharpenDialog(parabola_map(), 2)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.image.axisOrder, "row-major")
        dialog.cmb_along.setCurrentIndex(2)  # along the energy: the plane is energy × kx
        dialog.update_preview()
        self.assertEqual(dialog.image.image.shape, (9, 8))
        self.assertAlmostEqual(dialog.image.boundingRect().width(), 8.0)  # kx across
        # Convert Angles to k of complex data: said before the dialog, once.
        self.show(ImageStack(np.ones((3, 4, 5)) * (1 + 1j), name="obj"))
        said = []
        with patch.object(QMessageBox, "information", lambda *args: said.append(args[2])), patch.object(
            KConversionDialog, "exec", side_effect=AssertionError("the dialog must not open")
        ):
            self.window.run_command("convert_angles_to_k")
        self.assertEqual(len(said), 1)
        self.assertIn("Extract", said[0])

    def test_empty_datasets_and_failed_opens_are_said_in_words(self) -> None:
        # A wave without points (the console can make one).
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((0, 4, 5)), name="w7"))
        said = []
        with patch.object(QMessageBox, "information", lambda *args: said.append(args[2])):
            self.window.show_data_editor(item_id)
        self.assertEqual(said, ["w7 has no points to edit."])
        self.assertNotIn(item_id, self.window._data_editors)
        self.window.workspace.select_dataset_ids([item_id]) if hasattr(self.window.workspace, "select_dataset_ids") else None
        # A file that cannot be opened: the status bar stops saying "Opening …".
        import tempfile
        from pathlib import Path

        broken = Path(tempfile.mkdtemp()) / "broken.h5"
        broken.write_bytes(b"not an experiment")
        with patch.object(QMessageBox, "critical", lambda *args: None):
            self.window._browse_experiment_path(broken)
        self.assertEqual(self.window.statusBar().currentMessage(), "")

    def test_the_menus_hold_the_two_commands(self) -> None:
        texts = lambda menu: [action.text().split("\t")[0] for action in menu.actions()]  # noqa: E731
        menus = {action.text(): action.menu() for action in self.window.subject_menus["Image"].actions()}
        self.assertIn("Convert Angles to k…", texts(self.window.subject_menus["Data"]))
        self.assertIn("Second Derivative…", texts(menus["Filters"]))
