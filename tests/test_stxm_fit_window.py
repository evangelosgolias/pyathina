"""The STXM Reference fit window: references from files, the ROI and saved
spectra, the try on the ROI, Fit all in the background and the maps it
saves, and a map bringing its fit back."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtWidgets import QMessageBox

from pyathina.dataset_drops import dataset_mime
from pyathina.models import ImageStack
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.stxm import OD_KIND, STXM_METADATA_KEY
from pyathina.stxm_fit import REFERENCE_FIT_KIND
from pyathina.stxm_fit_window import guess_kind, in_stack_units
from pyathina.theme import DARK, apply_appearance
from tests.main_window_case import MainWindowTestCase
from tests.test_dataset_drops import drop

E = np.linspace(700.0, 720.0, 41)
FINE = np.linspace(690.0, 730.0, 401)  # the files' energies: E on the grid
DENSITY = 5.24
YY, XX = np.mgrid[0:12, 0:16].astype(float)
T1 = np.where(XX < 10, 20.0, 0.0)  # FeO on the left (nm)
T2 = np.where(XX >= 6, 12.0, 0.0)  # Fe2O3 on the right, over it from 6 to 9


def spectrum(center: float, energies=E) -> np.ndarray:
    """The OD of 1 nm: an edge with a white line."""
    edge = 0.002 * (0.5 + np.arctan((energies - center) / 0.6) / np.pi)
    return 0.001 + edge + 0.006 * np.exp(-0.5 * ((energies - center - 0.8) / 1.2) ** 2)


FEO, FE2O3 = spectrum(707.0), spectrum(709.0)
OD = FEO[:, None, None] * T1 + FE2O3[:, None, None] * T2


def od_stack(name: str = "Fe_od", energies=E, units: str = "eV") -> ImageStack:
    array = xr.DataArray(
        OD.astype(np.float32),
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                np.asarray(energies, dtype=float), dims=("z",),
                attrs={"long_name": "Photon energy", "units": units},
            ),
            "y": np.arange(12.0),
            "x": np.arange(16.0),
        },
    )
    array.attrs[STXM_METADATA_KEY] = {"kind": OD_KIND}
    return ImageStack.from_xarray(array, name=name)


class HelperTests(MainWindowTestCase):
    def test_kind_and_units(self) -> None:
        self.assertEqual(guess_kind(FEO), "od1")
        self.assertEqual(guess_kind(FE2O3 * 1e7 / DENSITY), "mass")
        self.assertEqual(guess_kind(OD[:, 0, 8]), "od")
        self.assertEqual(guess_kind([np.nan]), "od")
        np.testing.assert_allclose(in_stack_units([0.7, 0.71], "keV", "eV", "x"), [700.0, 710.0])
        np.testing.assert_allclose(in_stack_units([700.0], "", "eV", "x"), [700.0])
        with self.assertRaisesRegex(ValueError, "x: its energies are in nm, the stack's in eV"):
            in_stack_units([1.0], "nm", "eV", "x")


class ReferenceFitWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stxm_fit",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.item_id = self.window.add_stack_to_experiment(od_stack())
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.activate(self.item_id)
        self.panel = self.window.processing
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.feo_file = self.folder / "FeO_od1.txt"
        self.feo_file.write_text(
            "# FeO, the OD of 1 nm\nenergy od\n"
            + "".join(f"{e:.4f} {v:.9e}\n" for e, v in zip(FINE, spectrum(707.0, FINE))),
            encoding="utf-8",
        )
        self.fe2o3_file = self.folder / "Fe2O3_mu.csv"
        self.fe2o3_file.write_text(
            "Energy (eV),mu/rho (cm2/g)\n"
            + "".join(f"{e:.4f},{v:.9e}\n" for e, v in zip(FINE, spectrum(709.0, FINE) * 1e7 / DENSITY)),
            encoding="utf-8",
        )

    def activate(self, item_id: str) -> None:
        self.app.processEvents()
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])

    def open(self):
        self.panel.btn_stxm_fit.click()
        self.app.processEvents()
        return self.window.reference_fit_window

    def open_with_references(self):
        window = self.open()
        window.add_files([self.feo_file, self.fe2o3_file])
        window.table.cellWidget(1, 2).setValue(DENSITY)
        return window

    def draw_roi(self, rect: QRectF) -> np.ndarray:
        viewer = self.display.viewer
        viewer.start_drawing("select")  # a drawing asked for ends with this rectangle
        viewer.set_rectangle_roi(rect)
        self.app.processEvents()
        return np.asarray(viewer.selection_mask(), dtype=bool)

    def test_the_try_follows_the_chunk(self) -> None:
        # The window said "A × 1" of chunk 0 while the image, and Fit all, had
        # chunk 1 with three times as much.
        spectrum = 0.1 + np.exp(-((E - E.mean()) ** 2))
        chunk = np.ones((E.size, 6, 7)) * spectrum[:, None, None]
        stack = ImageStack(np.stack([chunk, 3.0 * chunk]), name="series")
        stack.data_array = stack.data_array.assign_coords(z=("z", E, {"units": "eV"}))
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.activate(item_id)
        window = self.open()
        window.add_reference("A", E, spectrum, kind="od")
        viewer = self.window.stack_display_windows[item_id].viewer
        viewer.set_rectangle_roi(QRectF(1, 1, 3, 3))
        viewer.show_roi(True)
        self.assertTrue(self._wait_until(lambda: "A × 1;" in window.lbl_try.text()), window.lbl_try.text())
        self.window.set_item_chunk(item_id, 1)
        self.assertTrue(self._wait_until(lambda: "A × 3;" in window.lbl_try.text()), window.lbl_try.text())

    def test_the_try_leaves_out_pixels_without_light_at_the_peak(self) -> None:
        # The mean at the peak was that of the thin pixels alone, the other
        # energies had them all: the ROI's peak was too low.
        spectrum = 0.1 + np.exp(-((E - E.mean()) ** 2))
        od = spectrum[:, None, None] * np.where(np.arange(8) < 4, 1.0, 2.0) * np.ones((E.size, 6, 8))
        peak = int(np.argmax(spectrum))
        od[peak, :, 4:] = np.nan
        od[0] = np.nan  # an energy without any value leaves no pixel out
        stack = ImageStack(od, name="film_od")
        stack.data_array = stack.data_array.assign_coords(z=("z", E, {"units": "eV"}))
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.activate(item_id)
        viewer = self.window.stack_display_windows[item_id].viewer
        viewer.set_rectangle_roi(QRectF(-0.5, -0.5, 8, 6))
        values, info = self.window._reference_fit_roi(item_id)
        np.testing.assert_allclose(values[1:], spectrum[1:])
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(info["pixels"], 24)
        # Only thick pixels: no value at the peak, the mean of all elsewhere.
        viewer.set_rectangle_roi(QRectF(4.5, 0.5, 2, 3))
        values, info = self.window._reference_fit_roi(item_id)
        self.assertEqual(np.flatnonzero(np.isnan(values)).tolist(), [0, peak])
        self.assertEqual(info["pixels"], int(viewer.selection_mask().sum()))

    def test_the_try_follows_the_appearance_at_its_zoom(self) -> None:
        self.addCleanup(apply_appearance, "system")
        apply_appearance("light")
        window = self.open_with_references()
        self.draw_roi(QRectF(1, 1, 5, 5))
        window.refresh_try()
        plot = window.plot_widget.getPlotItem()
        plot.setXRange(705.0, 712.0, padding=0)
        plot.setYRange(0.0, 0.1, padding=0)
        apply_appearance("dark")
        points, fit = plot.listDataItems()[0], plot.listDataItems()[-1]
        self.assertEqual(points.scatter.opts["brush"].color().name(), DARK.plot_fg.lower())
        self.assertEqual(fit.opts["pen"].color().name(), DARK.plot_fg.lower())
        np.testing.assert_allclose(plot.viewRange(), [[705.0, 712.0], [0.0, 0.1]])

    def test_a_hidden_line_is_no_roi(self) -> None:
        """A line kept to be shown again (Line ROI unticked, its plane
        profile closed) is no selection: the window draws the references
        (before, drawing its try raised "Line ROI is not visible")."""
        from pyathina.angle_histogram import area_selection

        viewer = self.display.viewer
        viewer._set_line_roi_points(QPointF(1.0, 1.0), QPointF(12.0, 9.0))
        viewer.set_line_profile_defined(True)
        viewer.hide_line_profile_roi()
        self.assertEqual(viewer.active_selection_type(), "line")
        self.assertIsNone(viewer.selection_geometry())
        self.assertFalse(np.asarray(viewer.selection_mask()).any())
        self.assertIsNone(area_selection(viewer))

        window = self.open_with_references()
        window.refresh_try()
        self.assertIsNone(self.window._reference_fit_roi(self.item_id))
        self.assertIn("Draw an ROI", window.lbl_try.text())

        viewer.show_line_profile_roi()  # shown again, it is the selection
        self.assertEqual(viewer.selection_geometry()["type"], "line")

    def fit_all(self, window) -> list:
        before = {folder.folder_id for folder in self.window.experiment.folders("root")}
        window.btn_fit.click()
        end = time.monotonic() + 30.0
        while time.monotonic() < end:
            self.app.processEvents()
            new = [f for f in self.window.experiment.folders("root") if f.folder_id not in before]
            if new:
                return new
            time.sleep(0.01)
        self.fail("the maps were not saved")

    def test_the_tab_opens_the_window_on_the_od_stack(self) -> None:
        self.assertTrue(self.panel.btn_stxm_fit.isEnabled())
        window = self.open()
        self.assertTrue(window.isVisible())
        self.assertEqual(window.target_id, self.item_id)
        self.assertEqual(
            window.lbl_target.text(),
            "Target: Fe_od — optical density, 41 energies (700–720 eV), 16 × 12 pixels",
        )
        self.assertEqual(window.folder_name(), "Fe_od reference fit")
        self.assertIsNone(window.energy_range())
        self.assertFalse(window.btn_fit.isEnabled())  # no reference yet
        self.assertIn("Add the spectra", window.lbl_maps.text())
        self.assertIn("stxm_reference_fit", self.window._commands)
        # Opened again on another stack: the references stay.
        window.add_files([self.feo_file])
        other = self.window.add_stack_to_experiment(od_stack("Other_od"))
        self.window.display_experiment_item(other)
        self.activate(other)
        self.open()
        self.assertEqual(window.target_id, other)
        self.assertEqual(window.folder_name(), "Other_od reference fit")
        self.assertEqual([row.name for row in window.rows()], ["FeO_od1"])
        # A folder name typed stays.
        window.edit_folder.setText("mine")
        window.edit_folder.textEdited.emit("mine")
        self.activate(self.item_id)
        self.open()
        self.assertEqual(window.folder_name(), "mine")

    def test_references_from_files(self) -> None:
        window = self.open()
        bad = self.folder / "notes.txt"
        bad.write_text("nothing here\n", encoding="utf-8")
        rows = window.add_files([self.feo_file, self.fe2o3_file, bad])
        self.assertEqual([row.name for row in rows], ["FeO_od1", "Fe2O3_mu"])
        self.assertEqual([row.kind for row in window.rows()], ["od1", "mass"])
        self.assertIn("notes.txt holds no spectrum", window.lbl_status.text())
        self.assertFalse(window.lbl_status.isHidden())
        density = window.table.cellWidget(1, 2)
        self.assertTrue(density.isEnabled())
        self.assertEqual(density.text(), "—")
        self.assertFalse(window.table.cellWidget(0, 2).isEnabled())
        with self.assertRaisesRegex(ValueError, "Fe2O3_mu: give the density"):
            window.references()
        density.setValue(DENSITY)
        references = window.references()
        np.testing.assert_allclose(references[0].at(E), FEO, rtol=1e-6)
        np.testing.assert_allclose(references[1].at(E), FE2O3, rtol=1e-6)  # μ/ρ × ρ: per nm
        self.assertTrue(window.btn_fit.isEnabled())
        self.assertIn("Maps of FeO_od1 and Fe2O3_mu (thickness, nm)", window.lbl_maps.text())
        # Another kind: no density.
        kind = window.table.cellWidget(1, 1)
        kind.setCurrentIndex(kind.findData("od"))
        self.assertEqual(window.rows()[1].kind, "od")
        self.assertFalse(density.isEnabled())
        self.assertIn("Fe2O3_mu (amount)", window.lbl_maps.text())
        kind.setCurrentIndex(kind.findData("mass"))
        # Unticked: left out. Two of one name: explained.
        name = window.table.item(0, 0)
        name.setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual([r.name for r in window.references()], ["Fe2O3_mu"])
        name.setCheckState(Qt.CheckState.Checked)
        name.setText("Fe2O3_mu")
        with self.assertRaisesRegex(ValueError, "Two references are named Fe2O3_mu"):
            window.references()
        name.setText("")  # an empty name: the last one stays
        self.assertEqual(window.rows()[0].name, "Fe2O3_mu")
        name.setText("FeO")
        self.assertEqual([r.name for r in window.references()], ["FeO", "Fe2O3_mu"])
        # The shift: shown and typed with its sign; the energies follow.
        shift = window.table.cellWidget(0, 3)
        self.assertEqual(shift.text(), "+0.00 eV")
        shift.lineEdit().setText("+0.40 eV")
        shift.interpretText()
        self.assertAlmostEqual(window.rows()[0].shift, 0.4)
        self.assertEqual(window.table.item(0, 4).text(), "690.4–730.4 eV")
        shift.setValue(-0.25)
        self.assertEqual(shift.text(), "-0.25 eV")
        # Remove.
        window.table.selectRow(1)
        self.assertTrue(window.btn_remove.isEnabled())
        window.btn_remove.click()
        self.assertEqual([row.name for row in window.rows()], ["FeO"])
        self.assertEqual(window.table.rowCount(), 1)

    def test_references_from_the_roi_and_saved_spectra(self) -> None:
        window = self.open()
        # No ROI: drawing one starts, and the window says why.
        self.assertIsNone(window.add_from_roi())
        self.assertEqual(self.window._pending_profile_after_draw.get(self.item_id), "stxm_fit")
        self.assertIn("Draw an ROI on Fe_od first", window.lbl_status.text())
        mask = self.draw_roi(QRectF(1.2, 2.2, 2.6, 2.6))
        self.assertNotIn(self.item_id, self.window._pending_profile_after_draw)
        row = window.add_from_roi()
        self.assertEqual((row.name, row.kind), ("Area 1", "od"))
        self.assertEqual(row.source, f"ROI on Fe_od ({int(mask.sum())} pixels)")
        np.testing.assert_allclose(row.values, OD[:, mask].mean(axis=1), rtol=1e-5)
        self.assertEqual(window.add_from_roi().name, "Area 2")
        # Saved spectra: keV is turned into eV, other units are refused.
        in_kev = xr.DataArray(
            FEO, dims=("energy",),
            coords={"energy": xr.DataArray(E / 1000.0, dims=("energy",), attrs={"units": "keV"})},
        )
        saved = self.window.experiment.add_profile(in_kev, name="FeO saved", kind="z profile")
        in_nm = xr.DataArray(
            FEO, dims=("x",), coords={"x": xr.DataArray(E, dims=("x",), attrs={"units": "nm"})}
        )
        wrong = self.window.experiment.add_profile(in_nm, name="profile", kind="line profile")
        self.window._refresh_browser()
        self.assertEqual(
            window._droppable([saved.item_id, self.item_id, wrong.item_id]),
            [saved.item_id, wrong.item_id],  # spectra, not the stack
        )
        menu = window.dataset_menu()
        self.assertEqual(
            [action.text() for action in menu.actions()],
            [self.window.experiment.item_path(saved.item_id), self.window.experiment.item_path(wrong.item_id)],
        )
        with patch.object(window, "_spectra", return_value=[("root/XAS&XMCD", saved.item_id)]):
            [action] = window.dataset_menu().actions()
        self.assertEqual(action.text(), "root/XAS&&XMCD")  # shown with one &
        rows = window.add_datasets([saved.item_id, wrong.item_id])
        self.assertEqual([r.name for r in rows], ["FeO saved"])
        self.assertEqual(rows[0].kind, "od1")
        np.testing.assert_allclose(rows[0].energies, E)
        self.assertIn("profile: its energies are in nm, the stack's in eV", window.lbl_status.text())
        # Dragged from the Data Browser onto the list.
        self.assertTrue(drop(window.table.viewport(), dataset_mime([self.item_id, saved.item_id])))
        self.assertEqual(window.rows()[-1].name, "FeO saved 2")

    def test_the_try_follows_the_roi(self) -> None:
        window = self.open_with_references()
        window.refresh_try()
        plot = window.plot_widget.getPlotItem()
        self.assertIn("Draw an ROI on Fe_od (Try ROI)", window.lbl_try.text())
        self.assertEqual(len(plot.listDataItems()), 2)  # the references, scaled
        # Try ROI with no ROI: draw one.
        window.btn_try.click()
        self.assertEqual(self.window._pending_profile_after_draw.get(self.item_id), "stxm_fit")
        mask = self.draw_roi(QRectF(6.6, 3.2, 2.6, 2.6))  # FeO and Fe2O3 both
        self.assertTrue(np.all((XX[mask] >= 6) & (XX[mask] < 10)))
        self.assertTrue(window._timer.isActive())  # the ROI moved: drawn again soon
        window.refresh_try()
        text = window.lbl_try.text()
        self.assertTrue(text.startswith(f"ROI, {int(mask.sum())} pixels: FeO_od1 20 nm, Fe2O3_mu 12 nm;"), text)
        self.assertEqual(len(plot.listDataItems()), 4)  # the ROI, two parts, the fit
        # With the offset: its line too.
        window.chk_offset.setChecked(True)
        window.refresh_try()
        self.assertIn("offset", window.lbl_try.text())
        self.assertEqual(len(plot.listDataItems()), 5)
        window.chk_offset.setChecked(False)
        # Elsewhere, only FeO.
        mask = self.draw_roi(QRectF(1.2, 3.2, 2.6, 2.6))
        window.refresh_try()
        self.assertIn("FeO_od1 20 nm, Fe2O3_mu 0 nm", window.lbl_try.text())
        # A reference that cannot be fitted says why.
        window.spin_low.setValue(705.0)
        window.spin_high.setValue(705.4)
        window.refresh_try()
        self.assertIn("more energies than unknowns", window.lbl_try.text())
        # The ROI's fit fixed the ranges (room for the legend); without an
        # ROI the references are drawn in ranges that follow them again.
        window.use_all_energies()
        window.refresh_try()
        self.assertFalse(any(plot.vb.autoRangeEnabled()))
        self.display.viewer.clear_roi()
        window.refresh_try()
        self.assertIn("Draw an ROI on Fe_od", window.lbl_try.text())
        self.assertTrue(all(plot.vb.autoRangeEnabled()))

    def test_fit_all_saves_the_maps_in_a_new_folder(self) -> None:
        window = self.open_with_references()
        (folder,) = self.fit_all(window)
        self.assertEqual(folder.name, "Fe_od reference fit")
        saved = {item.name: item for item in self.window.experiment.items(folder.folder_id)}
        self.assertEqual(sorted(saved), ["Fe2O3_mu", "FeO_od1", "residual"])
        np.testing.assert_allclose(saved["FeO_od1"].stack.data[0], T1, atol=2e-3)
        np.testing.assert_allclose(saved["Fe2O3_mu"].stack.data[0], T2, atol=2e-3)
        self.assertLess(float(np.nanmax(saved["residual"].stack.data[0])), 1e-4)
        feo = saved["FeO_od1"]
        self.assertEqual(feo.kind, "reference fit map")
        attrs = feo.stack.data_array.attrs
        self.assertEqual((attrs["units"], attrs["long_name"]), ("nm", "thickness"))
        record = attrs[STXM_METADATA_KEY]
        self.assertEqual(record["kind"], REFERENCE_FIT_KIND)
        self.assertEqual(record["map"], "FeO_od1")
        self.assertEqual(record["source"]["item_id"], self.item_id)
        self.assertEqual(record["references"][1]["density_g_cm3"], DENSITY)
        self.assertEqual(len(record["references"][0]["spectrum"]["values"]), FINE.size)
        self.assertTrue(record["nonnegative"])
        self.assertFalse(record["offset"])
        history = attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((history["operation"], history["map"]), ("reference_fit", "FeO_od1"))
        self.assertEqual(history["source"]["name"], "Fe_od")
        self.assertEqual(window.btn_fit.text(), "Fit all")
        self.assertTrue(window.btn_fit.isEnabled())
        self.assertTrue(window.lbl_maps.text().startswith("Saved 3 maps of Fe_od in"))
        rows = self.window.task_center._rows
        self.assertTrue(any(bar.format() == "Finished" for _title, bar in rows.values()))
        # Again, with the offset: a second folder, an offset map.
        window.chk_offset.setChecked(True)
        (second,) = self.fit_all(window)
        self.assertEqual(second.name, "Fe_od reference fit 2")
        names = sorted(item.name for item in self.window.experiment.items(second.folder_id))
        self.assertEqual(names, ["Fe2O3_mu", "FeO_od1", "offset", "residual"])

    def test_a_map_brings_its_fit_back(self) -> None:
        window = self.open_with_references()
        window.table.cellWidget(1, 3).setValue(0.3)
        window.spin_low.setValue(702.0)
        window.chk_offset.setChecked(True)
        (folder,) = self.fit_all(window)
        maps = {item.name: item for item in self.window.experiment.items(folder.folder_id)}
        window.clear_references()
        window.chk_nonnegative.setChecked(False)
        window.chk_offset.setChecked(False)
        window.use_all_energies()
        window.set_target(None)  # as a new window, or one on another stack
        self.window.display_experiment_item(maps["Fe2O3_mu"].item_id)
        self.activate(maps["Fe2O3_mu"].item_id)
        self.assertTrue(self.panel.btn_stxm_fit.isEnabled())  # one layer, but a map of a fit
        self.open()
        rows = window.rows()
        self.assertEqual([row.name for row in rows], ["FeO_od1", "Fe2O3_mu"])
        self.assertEqual([row.kind for row in rows], ["od1", "mass"])
        self.assertEqual(rows[1].density, DENSITY)
        self.assertAlmostEqual(rows[1].shift, 0.3)
        self.assertEqual(window.table.cellWidget(1, 2).value(), DENSITY)
        self.assertTrue(window.chk_nonnegative.isChecked())
        self.assertTrue(window.chk_offset.isChecked())
        self.assertIn(", the offset and the residual", window.lbl_maps.text())
        self.assertAlmostEqual(window.spin_low.value(), 702.0)
        self.assertEqual(window.target_id, self.item_id)
        # Its OD stack gone: the references still come back, and it says so.
        self.window.experiment.remove(self.item_id)
        window.clear_references()
        self.window.display_experiment_item(maps["FeO_od1"].item_id)
        self.activate(maps["FeO_od1"].item_id)
        self.open()
        self.assertEqual(len(window.rows()), 2)
        self.assertIn("Fe_od it was fitted on is no longer in the experiment", window.lbl_status.text())
        self.assertFalse(window.btn_fit.isEnabled())

    def test_a_map_of_all_energies_brings_all_back(self) -> None:
        # It brought the energies that the references covered then, as if they had been chosen.
        short = self.folder / "short.txt"
        short.write_text("".join(f"{e} {v:.9e}\n" for e, v in zip(E[:31], FEO[:31])), encoding="utf-8")
        for chosen in (None, (702.0, 712.0)):
            with self.subTest(chosen=chosen):
                window = self.open()
                window.clear_references()
                window.add_files([short, self.fe2o3_file])
                window.table.cellWidget(1, 2).setValue(DENSITY)
                window.use_all_energies()
                if chosen:
                    window.spin_low.setValue(chosen[0])
                    window.spin_high.setValue(chosen[1])
                (folder,) = self.fit_all(window)
                saved = self.window.experiment.items(folder.folder_id)[0]
                fitted = saved.stack.data_array.attrs[STXM_METADATA_KEY]["energy_range"]
                self.assertEqual(tuple(fitted), chosen or (700.0, 715.0))
                window.clear_references()
                window.spin_low.setValue(705.0)
                window.set_target(None)
                self.window.display_experiment_item(saved.item_id)
                self.activate(saved.item_id)
                self.open()
                back = window.energy_range()
                self.assertEqual(back and tuple(round(end, 2) for end in back), chosen)

    def test_a_map_brings_back_the_energies_at_its_ends(self) -> None:
        # Read back with more decimals than the boxes show. A map of 1.81.7 says only which were fitted.
        energies = np.round(E + 0.0101 * np.sin(np.arange(E.size)) + 0.0057, 4)
        item_id = self.window.add_stack_to_experiment(od_stack("read_back", energies))
        self.window.display_experiment_item(item_id)
        self.activate(item_id)
        for chosen in (None, (energies[5], energies[30])):
            for old in (False, True):
                with self.subTest(chosen=chosen, old=old):
                    self.activate(item_id)
                    window = self.open_with_references()
                    window.use_all_energies()
                    if chosen:
                        window.spin_low.setValue(chosen[0])
                        window.spin_high.setValue(chosen[1])
                    before = window.energy_range()
                    (folder,) = self.fit_all(window)
                    saved = self.window.experiment.items(folder.folder_id)[0]
                    record = saved.stack.data_array.attrs[STXM_METADATA_KEY]
                    self.assertEqual(record["energies_fitted"], 26 if chosen else 41)
                    if old:
                        del record["energies_chosen"]
                    window.clear_references()
                    window.spin_low.setValue(705.0)
                    self.window.display_experiment_item(saved.item_id)
                    self.activate(saved.item_id)
                    self.open()
                    self.assertEqual(window.energy_range(), before)
                    window.clear_references()

    def test_a_reference_with_a_gap_is_said_and_fitted_without_it(self) -> None:
        holed = self.folder / "holed.txt"
        holed.write_text(
            "".join(f"{e} {'nan' if e == 708.0 else format(v, '.9e')}\n" for e, v in zip(E, FEO)), encoding="utf-8"
        )
        window = self.open()
        window.add_files([holed, self.fe2o3_file])
        window.table.cellWidget(1, 2).setValue(DENSITY)
        said = "holed has no value at 708 eV: left out of the fit."
        self.assertIn(said, window.lbl_status.text())
        (folder,) = self.fit_all(window)
        saved = {item.name: item for item in self.window.experiment.items(folder.folder_id)}
        np.testing.assert_allclose(saved["holed"].stack.data[0], T1, atol=2e-3)
        # Its map brings the gap back, too.
        window.clear_references()
        self.window.display_experiment_item(saved["holed"].item_id)
        self.activate(saved["holed"].item_id)
        self.open()
        self.assertEqual(window.references()[0].missing.tolist(), [708.0])

    def test_a_layer_without_a_value_in_the_roi_is_a_gap(self) -> None:
        stack = od_stack("holed")
        stack.data_array.values[16, :, :8] = np.nan
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.display = self.window.stack_display_windows[item_id]
        self.activate(item_id)
        window = self.open()
        self.draw_roi(QRectF(0.5, 0.5, 4.0, 6.0))
        window.btn_from_roi.click()
        self.assertIn("has no value at 708 eV: left out of the fit.", window.lbl_status.text())
        reference = window.references()[0]
        self.assertEqual(np.flatnonzero(np.isnan(reference.at(E))).tolist(), [16])

    def test_maps_that_cannot_be_saved_are_said(self) -> None:
        window = self.open_with_references()
        failing = patch.object(
            type(self.window), "_save_reference_fit", side_effect=RuntimeError("no room")
        )
        with failing, patch.object(QMessageBox, "warning") as warning:
            window.btn_fit.click()
            end = time.monotonic() + 30.0
            while not warning.called and time.monotonic() < end:
                self.app.processEvents()
                time.sleep(0.01)
        self.assertIn("The maps were not saved:\nno room", warning.call_args.args[2])
        rows = self.window.task_center._rows
        self.assertTrue(any(bar.format() == "Failed" for _title, bar in rows.values()))
        self.assertEqual(window.btn_fit.text(), "Fit all")

    def test_what_stops_a_fit_is_said_before_it_runs(self) -> None:
        window = self.open_with_references()
        window.spin_low.setValue(705.0)
        window.spin_high.setValue(705.4)
        with patch.object(QMessageBox, "warning") as warning:
            window.btn_fit.click()
        self.assertIn("more energies than unknowns", warning.call_args.args[2])
        self.assertEqual(self.window._reference_fit_runs, 0)
        window.use_all_energies()
        window.table.cellWidget(1, 2).setValue(0.0)  # no density
        with patch.object(QMessageBox, "warning") as warning:
            window.btn_fit.click()
        self.assertIn("give the density", warning.call_args.args[2])
        self.assertEqual(self.window._reference_fit_runs, 0)

    def test_energies_shown_rounded_count_as_all(self) -> None:
        energies = 700.1264 + 0.5 * np.arange(41)
        item_id = self.window.add_stack_to_experiment(od_stack("odd", energies))
        self.window.display_experiment_item(item_id)
        self.activate(item_id)
        window = self.open()
        self.assertIsNone(window.energy_range())
        window.spin_low.setValue(window.spin_low.minimum() + 0.5)
        low, high = window.energy_range()
        self.assertLess(low, energies[1])
        self.assertGreater(high, energies[-1])

    def test_all_energies_stay_all_when_the_energies_change(self) -> None:
        window = self.open_with_references()
        self.assertIsNone(window.energy_range())
        console = self.window._console_window()
        # Calibrated by +0.5 eV: the boxes read 700.5 to 720 before, and
        # 720.5 eV was left out of the fit.
        console.run_igor_command('SetScale/P z 700.5,0.5,"eV", Fe_od')
        self.app.processEvents()
        self.assertAlmostEqual(window.spin_low.value(), 700.5)
        self.assertAlmostEqual(window.spin_high.value(), 720.5)
        self.assertIsNone(window.energy_range())
        # A range the user chose is kept, within the new energies.
        window.spin_low.setValue(705.0)
        console.run_igor_command('SetScale/P z 699.5,0.5,"eV", Fe_od')
        self.app.processEvents()
        self.assertAlmostEqual(window.spin_low.value(), 705.0)
        self.assertAlmostEqual(window.spin_high.value(), 719.5)

    def test_a_file_in_ev_on_a_stack_in_kev(self) -> None:
        # Tables are in eV: on a stack in keV the file's 690-730 were taken
        # as keV, and no energy of the stack was in its range.
        kev = self.window.add_stack_to_experiment(od_stack("Fe_keV", E / 1000.0, "keV"))
        self.window.display_experiment_item(kev)
        self.activate(kev)
        window = self.open()
        (row,) = window.add_files([self.feo_file])
        self.assertEqual(row.units, "eV")
        self.assertEqual(window.table.item(0, 4).text(), "690–730 eV")
        self.assertIn("FeO_od1: energies taken in eV", window.lbl_status.text())
        (feo,) = window.references()
        np.testing.assert_allclose(feo.at(E / 1000.0), FEO, rtol=1e-6)
        # The same values in keV on a stack in eV, the other way round.
        window.clear_references()
        in_kev = self.folder / "FeO_keV.txt"
        in_kev.write_text(
            "".join(f"{e / 1000.0:.7f} {v:.9e}\n" for e, v in zip(FINE, spectrum(707.0, FINE))),
            encoding="utf-8",
        )
        window.set_target(self.item_id)
        (row,) = window.add_files([in_kev])
        self.assertEqual(row.units, "keV")
        np.testing.assert_allclose(window.references()[0].at(E), FEO, rtol=1e-6)
        # A file that meets the stack as it is keeps the stack's units.
        window.clear_references()
        (row,) = window.add_files([self.feo_file])
        self.assertEqual(row.units, "eV")
        self.assertEqual(window.lbl_status.text(), "")

    def test_a_shift_given_before_there_is_a_stack_is_in_ev(self) -> None:
        # +0.50 eV became +0.05 keV, the largest shift, with a stack in keV,
        # and the fit went on with it.
        kev = self.window.add_stack_to_experiment(od_stack("Fe_keV", E / 1000.0, "keV"))
        window = self.open()
        window.set_target(None)
        window.add_reference("FeO", E / 1000.0, FEO)
        shift = window.table.cellWidget(0, 3)
        shift.setValue(0.5)
        self.assertEqual(shift.text(), "+0.50 eV")
        window.set_target(kev)
        self.assertEqual(shift.text(), "+0.00050 keV")
        self.assertAlmostEqual(window.references()[0].shift, 0.0005)
        window.set_target(self.item_id)  # and back
        self.assertEqual(shift.text(), "+0.50 eV")
        self.assertAlmostEqual(window.references()[0].shift, 0.5)

    def test_references_keep_their_units(self) -> None:
        # A reference's energies and shift are in the units of the stack it
        # was added on; another stack in keV takes them converted, and the
        # boxes keep 1 meV.
        window = self.open_with_references()
        window.table.cellWidget(0, 3).setValue(0.4)
        kev = self.window.add_stack_to_experiment(od_stack("Fe_keV", E / 1000.0, "keV"))
        self.window.display_experiment_item(kev)
        self.activate(kev)
        self.open()
        self.assertEqual(window.target_id, kev)
        self.assertEqual(window.spin_low.decimals(), 6)
        self.assertAlmostEqual(window.spin_low.value(), 0.7)
        shift = window.table.cellWidget(0, 3)
        self.assertEqual(shift.text(), "+0.40 eV")  # as it was added
        self.assertEqual(window.table.item(0, 4).text(), "690.4–730.4 eV")
        feo, fe2o3 = window.references()
        self.assertAlmostEqual(feo.shift, 0.0004)
        np.testing.assert_allclose(feo.at(E / 1000.0), spectrum(707.4), rtol=1e-6)
        np.testing.assert_allclose(fe2o3.at(E / 1000.0), FE2O3, rtol=1e-6)
        window.refresh_try()
        self.assertEqual(len(window.plot_widget.getPlotItem().listDataItems()), 2)
        # A spectrum added on the keV stack: in keV, its shift to 0.01 meV.
        row = window.add_reference("keV spectrum", E / 1000.0, FEO)
        self.assertEqual(row.units, "keV")
        self.assertEqual(window.table.cellWidget(2, 3).text(), "+0.00000 keV")
        # One energy fewer, to 1 meV: the energy just below is left out.
        window.spin_low.setValue(E[1] / 1000.0)
        low, _high = window.energy_range()
        self.assertGreater(low, E[0] / 1000.0)
        self.assertLess(low, E[1] / 1000.0)
