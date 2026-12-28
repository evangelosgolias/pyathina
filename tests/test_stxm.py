"""STXM: optical density with I₀ from an ROI, a value or a dataset, and
element maps."""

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
import xarray as xr
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication

from PyQt6.QtWidgets import QInputDialog

from pyathina.measurement_marks import mark_to_drawing
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.stxm import (
    STXM_METADATA_KEY,
    broadcast_i0,
    element_map,
    i0_from_mask,
    is_optical_density,
    layer_range,
    match_i0_spectrum,
    optical_density,
)
from tests.main_window_case import MainWindowTestCase

ENERGY = np.linspace(700.0, 720.0, 11)
I0 = 1000.0 * (1 + 0.01 * (ENERGY - 700.0))
YY, XX = np.mgrid[0:30, 0:40].astype(float)
PARTICLE = ((XX - 25) ** 2 + (YY - 15) ** 2 < 8 ** 2).astype(float)
# Absorption jumps from 0.2 to 1.0 at the 708 eV edge; a membrane absorbs 0.1.
MU = np.where(ENERGY >= 708.0, 1.0, 0.2)
INTENSITY = np.array(
    [I0[k] * np.exp(-0.5 * PARTICLE * MU[k] - 0.1) for k in range(ENERGY.size)]
)


def stxm_stack(name: str = "Fe_stack") -> ImageStack:
    data_array = xr.DataArray(
        INTENSITY.astype(np.float32),
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(ENERGY, dims=("z",), attrs={"long_name": "Photon energy", "units": "eV"}),
            "y": xr.DataArray(np.linspace(0, 2.9, 30), dims=("y",), attrs={"units": "µm"}),
            "x": xr.DataArray(np.linspace(0, 3.9, 40), dims=("x",), attrs={"units": "µm"}),
        },
    )
    return ImageStack.from_xarray(data_array, name=name)


class FunctionTests(unittest.TestCase):
    def test_i0_of_another_shape_is_refused(self) -> None:
        # A stack of 4 energies and one row was taken as an image of 4 rows,
        # and an image of 3 pixels as a spectrum of 3 energies.
        for shape in ((4, 1, 5), (4, 5, 1), (1, 1, 3), (1, 3, 1), (3, 1), (1, 3), (3, 1, 5), (3, 4, 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "has the shape"):
                broadcast_i0(np.ones(shape), (3, 4, 5))
        for shape in ((3,), (3, 1, 1), (4, 5), (1, 4, 5), (3, 4, 5)):
            self.assertEqual(broadcast_i0(np.ones(shape), (3, 4, 5)).shape, (3, 4, 5))

    def _over(self, energies) -> ImageStack:
        values = np.ones((len(energies), 2, 2))
        coords = {"z": ("z", np.asarray(energies, dtype=float), {"units": "eV"})}
        return ImageStack.from_xarray(xr.DataArray(values, dims=("z", "y", "x"), coords=coords), name="Fe")

    def test_a_missing_energy_is_told(self) -> None:
        # Nothing was compared then: an I₀ that ran the other way was not
        # turned round.
        nan = np.nan
        for energies, layers, told in (
            ([703, nan, 701, 700], [700, 701, 702, 703], "I₀ spectrum has no energy for layer 1"),
            ([703, 702, 701, 700], [700, 701, nan, 703], "The stack has no energy for layer 2"),
        ):
            with self.assertRaisesRegex(ValueError, told):
                match_i0_spectrum([1, 2, 3, 4], energies, "eV", self._over(layers))
        # Two images at each energy: plus stays before minus.
        pairs = self._over([700, 700, 701, 701, 702, 702])
        np.testing.assert_array_equal(
            match_i0_spectrum([1, 2, 3, 4, 5, 6], [702, 702, 701, 701, 700, 700], "eV", pairs), [5, 6, 3, 4, 1, 2]
        )

    def test_half_a_step_off_is_refused(self) -> None:
        # As the manual says: it is as near to the next energy.
        for step in (1.0, 0.1):
            energies = 700.0 + step * np.arange(6)
            stack = self._over(energies)
            np.testing.assert_array_equal(match_i0_spectrum(np.arange(6), energies + 0.49 * step, "eV", stack), np.arange(6))
            for off in (0.5, -0.5):
                with self.assertRaisesRegex(ValueError, "energies"):
                    match_i0_spectrum(np.arange(6), energies + off * step, "eV", stack)

    def test_broadcast_i0(self) -> None:
        shape = (3, 2, 4)
        self.assertTrue(np.all(broadcast_i0(5.0, shape) == 5.0))
        spectrum = broadcast_i0([1.0, 2.0, 3.0], shape)
        self.assertEqual(spectrum.shape, shape)
        self.assertEqual(spectrum[2, 1, 3], 3.0)
        image = broadcast_i0(np.arange(8.0).reshape(2, 4), shape)
        self.assertEqual(image[1, 1, 2], 6.0)
        stack = np.ones(shape)
        self.assertIs(broadcast_i0(stack, shape), stack)
        # A one-layer image stack serves every layer.
        self.assertEqual(broadcast_i0(np.ones((1, 2, 4)), shape).shape, shape)
        with self.assertRaisesRegex(ValueError, "3 values"):
            broadcast_i0([1.0, 2.0], shape)
        # No copy of a whole stack: a value is broadcast, a stack read as it is.
        self.assertEqual(broadcast_i0(5.0, shape).strides, (0, 0, 0))
        single = np.ones(shape, dtype=np.float32)
        self.assertIs(broadcast_i0(single, shape), single)

    def test_the_i0_image_of_a_line_scan_is_no_spectrum(self) -> None:
        # An image of one row (column) with as many pixels as the stack has
        # energies was divided out by energy, with others it was refused.
        for layers in (5, 6):
            for rows, columns in ((1, 6), (6, 1)):
                image = np.linspace(100.0, 900.0, 6).reshape(rows, columns)
                for given in (image, image[None]):
                    with self.subTest(layers=layers, rows=rows, shape=given.shape):
                        reference = broadcast_i0(given, (layers, rows, columns))
                        np.testing.assert_array_equal(reference, np.repeat(image[None], layers, axis=0))
        spectrum = np.arange(1.0, 7.0)
        for given in (spectrum, spectrum[:, None, None]):
            np.testing.assert_array_equal(broadcast_i0(given, (6, 1, 6))[:, 0, 3], spectrum)

    def test_an_i0_spectrum_follows_the_stack_energies(self) -> None:
        stack = stxm_stack()
        values = np.arange(ENERGY.size, dtype=float)
        np.testing.assert_array_equal(
            match_i0_spectrum(values, ENERGY, "eV", stack), values
        )
        # Recorded from high to low energy: reversed to the stack's order.
        np.testing.assert_array_equal(
            match_i0_spectrum(values, ENERGY[::-1], "eV", stack), values[::-1]
        )
        with self.assertRaisesRegex(ValueError, "stack's energies"):
            match_i0_spectrum(values, ENERGY + 5.0, "eV", stack)
        # In keV: the same energies (they were not compared).
        np.testing.assert_array_equal(match_i0_spectrum(values, ENERGY / 1000.0, "keV", stack), values)
        np.testing.assert_array_equal(
            match_i0_spectrum(values, ENERGY[::-1] / 1000.0, "keV", stack), values[::-1]
        )
        np.testing.assert_array_equal(
            match_i0_spectrum(values, ENERGY[::-1] * 1000.0, "meV", stack), values[::-1]
        )
        with self.assertRaisesRegex(ValueError, "from 0.705 to 0.725 keV, the stack from 700 to 720 eV"):
            match_i0_spectrum(values, ENERGY / 1000.0 + 0.005, "keV", stack)
        # Without energies in the same unit the values go in order.
        np.testing.assert_array_equal(
            match_i0_spectrum(values, np.arange(ENERGY.size), "", stack), values
        )
        np.testing.assert_array_equal(match_i0_spectrum(values, None, "", stack), values)

    def test_an_i0_spectrum_one_fine_step_off_is_refused(self) -> None:
        # 1e-4 of 700 eV is more than a step of 0.05 eV: the I0 of the next
        # layer passed as that of this one.
        def scan(energies):
            coords = {"z": xr.DataArray(energies, dims=("z",), attrs={"units": "eV"})}
            return ImageStack.from_xarray(
                xr.DataArray(np.ones((energies.size, 2, 2)), dims=("z", "y", "x"), coords=coords), name="scan"
            )

        fine = 700.0 + 0.05 * np.arange(41)
        values = np.arange(fine.size, dtype=float)
        for off in (0.05, -0.05):
            with self.assertRaisesRegex(ValueError, "stack's energies"):
                match_i0_spectrum(values, fine + off, "eV", scan(fine))
        # Energies as they are read back are the same ones.
        read_back = fine + 0.01 * np.cos(values)
        np.testing.assert_array_equal(match_i0_spectrum(values, read_back, "eV", scan(fine)), values)
        np.testing.assert_array_equal(match_i0_spectrum(values, read_back[::-1], "eV", scan(fine)), values[::-1])
        # A short, fine scan recorded the other way is turned round.
        short = 700.0 + 0.02 * np.arange(5)
        np.testing.assert_array_equal(
            match_i0_spectrum(values[:5], short[::-1], "eV", scan(short)), values[:5][::-1]
        )
        # Energies measured twice, and one energy: read back 0.01 eV apart.
        twice = np.repeat([700.0, 701.0, 702.0, 703.0], 2)
        for energies in (twice, np.full(8, 700.0), 700.0 + 0.005 * np.sin(np.arange(8.0))):
            others = energies + 0.01 * np.cos(np.arange(8.0))
            np.testing.assert_array_equal(match_i0_spectrum(values[:8], others, "eV", scan(energies)), values[:8])
        with self.assertRaisesRegex(ValueError, "stack's energies"):
            match_i0_spectrum(values[:8], np.roll(twice, 1), "eV", scan(twice))
        # Plus and minus at each energy of a scan the other way: plus with plus.
        np.testing.assert_array_equal(match_i0_spectrum(values[:8], twice[::-1], "eV", scan(twice)), [6, 7, 4, 5, 2, 3, 0, 1])

    def test_an_i0_spectrum_a_fine_step_off_is_refused_among_coarse_steps(self) -> None:
        # Half the median step was five of the fine steps over the edge.
        def energies(begin):
            fine = begin + 0.1 * np.arange(21)
            return np.concatenate([265.0 + np.arange(20), fine, 288.0 + np.arange(25)])

        def scan(z, name="Energy"):
            z = xr.DataArray(z, dims=("z",), attrs={"units": "eV", "long_name": name})
            return ImageStack.from_xarray(
                xr.DataArray(np.ones((z.size, 2, 2)), dims=("z", "y", "x"), coords={"z": z}), name="scan"
            )

        layers = energies(284.4)
        values = np.arange(layers.size, dtype=float)
        for off in (0.1, 0.2, 0.4):
            for i0 in (energies(284.4 + off), energies(284.4 + off)[::-1]):
                with self.assertRaisesRegex(ValueError, "stack's energies"):
                    match_i0_spectrum(values, i0, "eV", scan(layers))
        read_back = layers + 0.03 * np.cos(values)
        np.testing.assert_array_equal(match_i0_spectrum(values, read_back, "eV", scan(layers)), values)
        np.testing.assert_array_equal(match_i0_spectrum(values, read_back[::-1], "eV", scan(layers)), values[::-1])
        # Energies measured three times among them, read back a little apart.
        thrice = np.repeat(layers, 3)
        numbers = np.arange(thrice.size, dtype=float)
        here, there = (thrice + 0.004 * np.sin(phase + numbers) for phase in (0.0, 2.0))
        np.testing.assert_array_equal(match_i0_spectrum(numbers, there, "eV", scan(here)), numbers)
        # Each lacks another energy: the layer beside the gap is one step off.
        for step in (1.0, 0.1, 0.02):
            whole = 700.0 + step * np.arange(12)
            with self.assertRaisesRegex(ValueError, "stack's energies"):
                match_i0_spectrum(values[:11], np.delete(whole, 6), "eV", scan(np.delete(whole, 7)))
        # Binding energies are no kinetic ones, though the numbers are the same.
        kinetic = np.arange(94.0, 107.0)
        for i0 in (kinetic, kinetic[::-1]):
            with self.assertRaisesRegex(ValueError, "over binding energy, the stack over kinetic energy"):
                match_i0_spectrum(values[:13], i0, "eV", scan(kinetic, "Kinetic energy"), name="Binding energy")

    def test_an_i0_stack_in_kev_follows_the_stack_energies(self) -> None:
        stack = stxm_stack()
        kev = stack.data_array.isel(z=slice(None, None, -1))
        kev = kev.assign_coords(z=xr.DataArray(ENERGY[::-1] / 1000.0, dims=("z",), attrs={"units": "keV"}))
        turned = ImageStack.from_xarray(kev, name="kev").along(stack, layers=True)
        np.testing.assert_array_equal(turned.data, stack.data)
        # Energies in another unit do not tell.
        kev = kev.assign_coords(z=xr.DataArray(ENERGY[::-1], dims=("z",), attrs={"units": "nm"}))
        same = ImageStack.from_xarray(kev, name="nm").along(stack, layers=True)
        np.testing.assert_array_equal(same.data, stack.data[::-1])

    def test_optical_density(self) -> None:
        od, bad = optical_density(INTENSITY, I0)
        self.assertEqual(od.dtype, np.float32)
        self.assertAlmostEqual(float(od[0, 0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(od[0, 15, 25]), 0.2, places=5)
        self.assertAlmostEqual(float(od[10, 15, 25]), 0.6, places=5)
        self.assertEqual(bad, 0)
        # Not positive: no OD.
        data = np.array([[[100.0, 0.0, -1.0, np.nan]]])
        od, bad = optical_density(data, 100.0)
        self.assertEqual(float(od[0, 0, 0]), 0.0)
        self.assertTrue(np.isnan(od[0, 0, 1:]).all())
        self.assertEqual(bad, 2)  # NaN pixels had no value anyway
        od, bad = optical_density(np.ones((1, 1, 2)), [0.0])
        self.assertEqual(bad, 2)

    def test_i0_from_an_empty_area(self) -> None:
        mask = np.zeros((30, 40), dtype=bool)
        mask[:, :5] = True
        np.testing.assert_allclose(i0_from_mask(INTENSITY, mask), I0 * np.exp(-0.1))
        with self.assertRaisesRegex(ValueError, "no pixels"):
            i0_from_mask(INTENSITY, np.zeros((30, 40), dtype=bool))
        with self.assertRaisesRegex(ValueError, "another size"):
            i0_from_mask(INTENSITY, np.ones((3, 4), dtype=bool))

    def test_element_map(self) -> None:
        od, _bad = optical_density(INTENSITY, I0)
        values = element_map(od, 2, 8, width=1)
        self.assertAlmostEqual(float(values[15, 25]), 0.4, places=5)
        self.assertAlmostEqual(float(values[0, 0]), 0.0, places=5)
        # From intensities: the same jump up to a constant, the I₀ ratio.
        raw = element_map(INTENSITY, 2, 8, width=1, intensities=True)
        offset = np.log(I0[7:10].mean() / I0[1:4].mean())
        self.assertAlmostEqual(float(raw[15, 25]), 0.4 - offset, places=3)
        self.assertAlmostEqual(float(raw[0, 0]), -offset, places=3)
        self.assertEqual(layer_range(0, 2, 11), (0, 2))
        self.assertEqual(layer_range(10, 2, 11), (8, 10))
        with self.assertRaisesRegex(ValueError, "different layers"):
            element_map(od, 3, 3)
        with self.assertRaisesRegex(ValueError, "outside"):
            element_map(od, 0, 11)
        with self.assertRaisesRegex(ValueError, "two layers"):
            element_map(od[:1], 0, 0)
        # Windows that share layers would subtract them from themselves.
        with self.assertRaisesRegex(ValueError, r"\(1–3\).*\(3–5\) overlap"):
            element_map(od, 2, 4, width=1)
        self.assertEqual(element_map(od, 2, 5, width=1).shape, od.shape[1:])

    def test_element_map_of_a_pixel_without_light_at_the_peak(self) -> None:
        # Where the film is twice as thick no light came through at the peak:
        # the mean of the layers beside it made it look hardly thicker.
        line = np.array([0.25, 0.25, 0.25, 0.25, 1.5, 4.0, 1.5])
        od = line[:, None, None] * np.array([[1.0, 2.0]])
        od[5, 0, 1] = np.nan
        for width in (0, 1):
            with self.subTest(width):
                values = element_map(od, 1, 5, width=width)
                expected = line[5 - width:6 + width].mean() - 0.25
                self.assertAlmostEqual(float(values[0, 0]), expected, places=5)
                self.assertTrue(np.isnan(values[0, 1]))
        self.assertTrue(np.isnan(element_map(np.exp(-od), 1, 5, width=1, intensities=True)[0, 1]))


class STXMPanelTests(MainWindowTestCase):
    def test_an_i0_stack_of_plus_and_minus_the_other_way_round(self) -> None:
        # Two images at each energy: plus stays before minus.
        def stack(name: str, levels, energies) -> str:
            values = np.broadcast_to(np.asarray(levels, dtype=float)[:, None, None], (6, 4, 5)).copy()
            coords = {"z": ("z", np.asarray(energies, dtype=float), {"units": "eV"})}
            return self.window.add_stack_to_experiment(
                ImageStack.from_xarray(xr.DataArray(values, dims=("z", "y", "x"), coords=coords), name=name)
            )

        levels = np.array([200.0, 400.0, 300.0, 600.0, 400.0, 800.0])
        target = self.window.experiment.get(stack("Fe", np.full(6, 100.0), [700, 700, 701, 701, 702, 702]))
        reference = stack("I0", levels, [702, 702, 701, 701, 700, 700])
        with patch.object(self.window.processing, "stxm_i0_dataset_id", return_value=reference):
            values, _record = self.window._stxm_i0_from_dataset(target)
        np.testing.assert_array_equal(np.asarray(values)[:, 0, 0], [400, 800, 300, 600, 200, 400])

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.item_id = self.window.add_stack_to_experiment(stxm_stack())
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.activate()
        self.panel = self.window.processing

    def activate(self, item_id: str | None = None) -> None:
        self.app.processEvents()
        item_id = item_id or self.item_id
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)

    def items_named(self, suffix: str) -> list:
        return [item for item in self.window.experiment.items() if item.name.endswith(suffix)]

    def test_tab_follows_the_target(self) -> None:
        # Operations > STXM: on its own, as it is not a tab of the
        # Operations window unless chosen in Preferences > Workspace.
        self.assertFalse(self.panel.is_tab("stxm"))
        self.assertEqual(self.panel.tab_pages["stxm"][1], "STXM")
        self.assertEqual(
            self.panel.lbl_stxm_target.text(),
            "Target: Fe_stack (11 layers, 700 eV – 720 eV)",
        )
        self.assertEqual(self.panel.stxm_layers(), (0, 10, 0))
        self.assertEqual(self.panel.lbl_stxm_on.text(), "720 eV")
        self.assertEqual(self.panel.stxm_map_source(), "intensities")
        self.assertTrue(self.panel.btn_stxm_map.isEnabled())
        # Shown: the layer the window shows.
        self.display.set_frame(4)
        self.panel.btn_stxm_on_shown.click()
        self.assertEqual(self.panel.spin_stxm_on.value(), 4)
        self.assertEqual(self.panel.lbl_stxm_on.text(), "708 eV")

    def test_layers_follow_a_target_that_grows_or_shrinks(self) -> None:
        # 700, 702, … 720 eV; the same image window all along.
        self.panel.spin_stxm_pre.setValue(3)
        more = self.window.add_stack_to_experiment(stxm_stack())
        self.window.workspace.selected_item_ids = lambda: [more]
        self.window.append_selected_images()
        self.assertEqual(self.window.experiment.get(self.item_id).stack.n_images, 22)
        self.assertEqual(self.panel.stxm_layers(), (3, 10, 0))
        self.display.set_frame(15)
        self.panel.btn_stxm_on_shown.click()  # took layer 10, the last there was
        self.assertEqual(self.panel.spin_stxm_on.value(), 15)
        self.assertEqual(self.panel.lbl_stxm_on.text(), "708 eV")
        # Fewer layers: the last one left.
        with patch.object(QInputDialog, "getText", return_value=("5-21", True)):
            self.window.remove_active_images()
        self.assertEqual(self.window.experiment.get(self.item_id).stack.n_images, 5)
        self.assertEqual(self.panel.stxm_layers(), (3, 4, 0))
        self.assertEqual(self.panel.lbl_stxm_on.text(), "708 eV")

    def test_od_from_an_roi_drawn_after_pressing(self) -> None:
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("roi"))
        # No ROI yet: drawing starts, the OD waits for it.
        self.assertIsNone(self.window.stxm_optical_density())
        self.assertEqual(
            self.window._pending_profile_after_draw.get(self.item_id), "stxm_od"
        )
        viewer = self.display.viewer
        viewer.start_drawing("select")  # the drawing ends with this rectangle
        viewer.set_rectangle_roi(QRectF(0.05, 0.05, 0.3, 2.5))
        self.app.processEvents()
        saved = self.items_named("_od")
        self.assertEqual([item.name for item in saved], ["Fe_stack_od"])
        od = saved[0].stack
        self.assertTrue(is_optical_density(od))
        self.assertAlmostEqual(float(od.data[0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(od.data[10, 15, 25]), 0.5, places=5)
        record = od.data_array.attrs[STXM_METADATA_KEY]
        self.assertEqual(record["i0"]["source"], "roi")
        np.testing.assert_allclose(record["i0"]["values"], I0 * np.exp(-0.1), rtol=1e-6)
        # The OD stack opens and becomes the target.
        self.assertIn(saved[0].item_id, self.window.stack_display_windows)

    def test_od_from_a_value_and_from_a_spectrum(self) -> None:
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("value"))
        self.panel.spin_stxm_i0.setValue(1000.0)
        saved = self.window.stxm_optical_density()
        self.assertAlmostEqual(float(saved.stack.data[0, 0, 0]), 0.1, places=5)

        spectrum = xr.DataArray(I0, dims=("energy",), coords={"energy": ENERGY})
        profile = self.window.experiment.add_profile(spectrum, name="I0", kind="z profile")
        self.activate()
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("dataset"))
        self.panel._fill_stxm_datasets()
        combo = self.panel.cmb_stxm_i0_dataset
        combo.setCurrentIndex(combo.findData(profile.item_id))
        saved = self.window.stxm_optical_density()
        self.assertAlmostEqual(float(saved.stack.data[10, 0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(saved.stack.data[10, 15, 25]), 0.6, places=5)
        record = saved.stack.data_array.attrs[STXM_METADATA_KEY]["i0"]
        self.assertEqual(record["name"], "I0")

    def test_what_the_tools_say_stays_in_the_status_bar(self) -> None:
        # "Operations target: …" of the new window took its place at once.
        stack = self.window.experiment.get(self.item_id).stack
        stack.data[3, 5, 5:9] = 0.0  # four values without an OD
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("value"))
        self.panel.spin_stxm_i0.setValue(1000.0)
        bar = self.window.statusBar()
        od = self.window.stxm_optical_density()
        QApplication.processEvents()  # the new window comes to the front
        self.assertIn("4 pixel values", bar.currentMessage())
        self.activate(od.item_id)
        element = self.window.stxm_element_map()
        QApplication.processEvents()
        self.assertEqual(
            bar.currentMessage(), f"Saved the element map of {od.name} as {element.name}."
        )
        self.activate()  # another target is told of
        self.assertEqual(bar.currentMessage(), "Operations target: Fe_stack")

    def test_an_element_map_tells_of_its_empty_pixels(self) -> None:
        od = np.ones((12, 6, 7)) * np.arange(12.0)[:, None, None]
        od[8, :2, 0] = np.nan
        item_id = self.window.add_stack_to_experiment(ImageStack(od, name="film_od"))
        self.window.display_experiment_item(item_id)
        self.activate(item_id)
        self.panel.spin_stxm_pre.setValue(2)
        self.panel.spin_stxm_on.setValue(7)
        self.panel.spin_stxm_width.setValue(1)
        element = self.window.stxm_element_map()
        self.assertEqual(int(np.isnan(element.stack.data).sum()), 2)
        self.assertIn(" 2 pixels are empty", self.window.statusBar().currentMessage())

    def test_element_maps(self) -> None:
        # I₀ from the empty area follows the energy: the OD jump is exact.
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("roi"))
        self.display.viewer.set_rectangle_roi(QRectF(0.05, 0.05, 0.3, 2.5))
        # A mark on layer 8 of the source: it stays with the source.
        self.display.viewer.drawing_layer.add_record(mark_to_drawing(
            {"type": "distance", "points": [[0.5, 0.5], [1.5, 0.5]], "layer": 8}
        ))
        source_attrs = self.window.experiment.get(self.item_id).stack.data_array.attrs
        self.assertEqual(len(source_attrs["pyathina_measurements"]), 1)
        od = self.window.stxm_optical_density()
        self.assertNotIn("pyathina_measurements", od.stack.data_array.attrs)
        self.activate(od.item_id)
        self.assertEqual(self.panel.stxm_map_source(), "od")
        self.assertTrue(self.panel.lbl_stxm_target.text().endswith("· OD"))
        self.panel.spin_stxm_pre.setValue(2)
        self.panel.spin_stxm_on.setValue(8)
        self.panel.spin_stxm_width.setValue(1)
        self.assertEqual(self.panel.spin_stxm_width.suffix(), " layer")
        element = self.window.stxm_element_map()
        self.assertEqual(element.name, "Fe_stack_od_map")
        self.assertEqual(element.stack.data.shape, (1, 30, 40))
        self.assertAlmostEqual(element.stack.z_value(0), 716.0)
        self.assertAlmostEqual(float(element.stack.data[0, 15, 25]), 0.4, places=4)
        record = element.stack.data_array.attrs[STXM_METADATA_KEY]
        self.assertEqual(record["pre_edge"]["layers"], [1, 3])
        self.assertNotIn("pyathina_measurements", element.stack.data_array.attrs)
        self.assertEqual(record["source"], "od")
        # Each target keeps its own layers (and the width says layer or
        # layers as it comes back).
        self.activate()
        self.assertEqual(self.panel.stxm_layers(), (0, 10, 0))
        self.assertEqual(self.panel.spin_stxm_width.suffix(), " layers")
        self.activate(od.item_id)
        self.assertEqual(self.panel.stxm_layers(), (2, 8, 1))
        self.assertEqual(self.panel.spin_stxm_width.suffix(), " layer")

    def test_record_survives_a_project_file(self) -> None:
        self.panel.cmb_stxm_i0.setCurrentIndex(self.panel.cmb_stxm_i0.findData("roi"))
        self.display.viewer.set_rectangle_roi(QRectF(0.05, 0.05, 0.3, 2.5))
        saved = self.window.stxm_optical_density()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stxm.h5"
            save_experiment_hdf5(self.window.experiment, path)
            restored = load_experiment_hdf5(path)
        record = restored.get(saved.item_id).stack.data_array.attrs[STXM_METADATA_KEY]
        self.assertEqual(record["kind"], "optical density")
        self.assertEqual(record["i0"]["source"], "roi")
        self.assertEqual(len(record["i0"]["values"]), 11)


if __name__ == "__main__":
    unittest.main()
