"""The STXM reference fit (pyathina.stxm_fit): maps of known spectra in an
OD stack, non-negative or not, with an offset, thickness from OD1 spectra
and mass absorption, references read from text files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from scipy.optimize import lsq_linear, nnls

from pyathina import stxm_fit as sf
from pyathina.models import ImageStack
from pyathina.stxm import STXM_METADATA_KEY

E = np.linspace(700.0, 720.0, 81)


def peak(center: float, width: float = 1.2, energies=E) -> np.ndarray:
    """An edge with a white line, per nm of material (small ODs)."""
    edge = 0.002 * (0.5 + np.arctan((energies - center) / 0.6) / np.pi)
    return 0.001 + edge + 0.006 * np.exp(-0.5 * ((energies - center - 0.8) / width) ** 2)


R1 = sf.Reference("FeO", E, peak(707.0), kind="od1")
R2 = sf.Reference("Fe2O3", E, peak(709.0), kind="od1")


def od_stack(t1, t2, offset=0.0, noise=0.0, seed=1) -> np.ndarray:
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    od = R1.values[:, None, None] * t1 + R2.values[:, None, None] * t2 + offset
    if noise:
        od = od + np.random.default_rng(seed).normal(0.0, noise, od.shape)
    return od


class FitTests(unittest.TestCase):
    def test_thickness_of_each_material(self) -> None:
        t1 = np.array([[10.0, 0.0, 25.0], [5.0, 40.0, 0.0]])
        t2 = np.array([[0.0, 30.0, 25.0], [15.0, 0.0, 0.0]])
        fit = sf.fit_references(od_stack(t1, t2), E, [R1, R2])
        np.testing.assert_allclose(fit.maps[0], t1, atol=1e-8)
        np.testing.assert_allclose(fit.maps[1], t2, atol=1e-8)
        np.testing.assert_allclose(fit.residual, 0.0, atol=1e-10)
        self.assertIsNone(fit.offset)
        self.assertTrue(np.all(fit.used))

    def test_amounts_are_not_negative_unless_asked(self) -> None:
        rng = np.random.default_rng(3)
        t1 = rng.uniform(0.0, 20.0, (6, 7))
        t2 = rng.uniform(-6.0, 6.0, (6, 7))  # some pixels below zero
        od = od_stack(t1, t2, noise=0.002)
        free = sf.fit_references(od, E, [R1, R2], nonnegative=False)
        self.assertTrue(np.any(free.maps < 0))
        fit = sf.fit_references(od, E, [R1, R2])
        self.assertTrue(np.all(fit.maps >= 0))
        design = np.column_stack([R1.values, R2.values])
        for row, col in np.ndindex(6, 7):
            expected = nnls(design, od[:, row, col])[0]
            np.testing.assert_allclose(fit.maps[:, row, col], expected, atol=1e-7)
        # Many references: pixel by pixel (scipy), the same amounts.
        with patch.object(sf, "SUBSET_LIMIT", 0):
            again = sf.fit_references(od, E, [R1, R2])
        np.testing.assert_allclose(again.maps, fit.maps, atol=1e-7)

    def test_an_offset_is_free(self) -> None:
        t1 = np.full((2, 2), 12.0)
        t2 = np.array([[0.0, 8.0], [3.0, 20.0]])
        for shift in (0.05, -0.04):
            od = od_stack(t1, t2, offset=shift)
            fit = sf.fit_references(od, E, [R1, R2], offset=True)
            np.testing.assert_allclose(fit.offset, shift, atol=1e-9)
            np.testing.assert_allclose(fit.maps[0], t1, atol=1e-6)
            np.testing.assert_allclose(fit.maps[1], t2, atol=1e-6)

    def test_not_negative_with_a_free_offset(self) -> None:
        rng = np.random.default_rng(5)
        t1 = rng.uniform(-5.0, 15.0, (5, 4))
        t2 = rng.uniform(-8.0, 10.0, (5, 4))
        od = od_stack(t1, t2, offset=-0.03, noise=0.001)
        fit = sf.fit_references(od, E, [R1, R2], offset=True)
        self.assertTrue(np.all(fit.maps >= 0))
        design = np.column_stack([R1.values, R2.values, np.ones(E.size)])
        bounds = ([0.0, 0.0, -np.inf], np.inf)
        for row, col in np.ndindex(5, 4):
            expected = lsq_linear(design, od[:, row, col], bounds=bounds, method="bvls", tol=1e-12).x
            np.testing.assert_allclose(fit.maps[:, row, col], expected[:2], atol=1e-6)
            np.testing.assert_allclose(fit.offset[row, col], expected[2], atol=1e-8)
        with patch.object(sf, "SUBSET_LIMIT", 0):  # scipy's NNLS, offset up and down
            again = sf.fit_references(od, E, [R1, R2], offset=True)
        np.testing.assert_allclose(again.maps, fit.maps, atol=1e-6)
        np.testing.assert_allclose(again.offset, fit.offset, atol=1e-8)
        # When scipy's NNLS runs out of steps, the bounded solver.
        with patch.object(sf, "SUBSET_LIMIT", 0), patch("scipy.optimize.nnls", side_effect=RuntimeError):
            third = sf.fit_references(od, E, [R1, R2], offset=True)
        np.testing.assert_allclose(third.maps, fit.maps, atol=1e-6)

    def test_mass_absorption_gives_nanometres(self) -> None:
        density = 5.2  # g/cm³
        mass = sf.Reference("Fe3O4", E, R1.values / density * sf.NM_PER_CM, kind="mass", density=density)
        fit = sf.fit_references(od_stack(np.full((1, 2), 30.0), 0.0), E, [mass])
        np.testing.assert_allclose(fit.maps[0], 30.0)
        self.assertEqual(mass.units, "nm")
        self.assertEqual(sf.Reference("area", E, R1.values).units, "")
        with self.assertRaisesRegex(ValueError, "density"):
            sf.Reference("x", E, R1.values, kind="mass")

    def test_energies_outside_a_reference_are_left_out(self) -> None:
        inside = (E >= 702.0) & (E <= 718.0)
        short = sf.Reference("FeO", E[inside], R1.values[inside], kind="od1")
        od = od_stack(np.full((1, 1), 10.0), np.full((1, 1), 4.0))
        od[~inside] = 99.0  # no reference there: not fitted
        fit = sf.fit_references(od, E, [short, R2])
        np.testing.assert_array_equal(fit.used, inside)
        np.testing.assert_allclose(fit.maps[:, 0, 0], [10.0, 4.0], atol=1e-8)
        fit = sf.fit_references(od, E, [short, R2], energy_range=(705.0, 712.0))
        self.assertEqual(int(fit.used.sum()), int(np.count_nonzero((E >= 705) & (E <= 712))))

    def test_a_reference_shifted_in_energy(self) -> None:
        fine = np.linspace(699.0, 719.5, 4101)
        measured = sf.Reference("FeO", fine, peak(706.6, energies=fine), kind="od1")  # 0.4 eV low
        od = od_stack(np.full((1, 1), 10.0), np.full((1, 1), 4.0))
        off = sf.fit_references(od, E, [measured, R2])
        self.assertGreater(float(off.residual[0, 0]), 1e-3)
        measured.shift = 0.4
        fit = sf.fit_references(od, E, [measured, R2])
        np.testing.assert_allclose(fit.maps[:, 0, 0], [10.0, 4.0], atol=2e-3)
        self.assertFalse(fit.used[-1])  # 720 eV − 0.4 lies beyond its range
        self.assertTrue(fit.used[-2])
        self.assertEqual(measured.record()["shift"], 0.4)
        # Records written before (the shift as "shift_eV") are read too.
        older = {key: value for key, value in measured.record().items() if key != "shift"}
        older["shift_eV"] = 0.4
        self.assertEqual(sf.Reference.from_record(older).shift, 0.4)
        with self.assertRaisesRegex(ValueError, "shift"):
            sf.Reference("x", E, R1.values, shift=float("nan"))

    def test_the_ends_of_a_reference_count_in_spite_of_rounding(self) -> None:
        # 708.2 - 0.3 is 1e-13 above 707.9: the energy of the peak was left out.
        energies = np.array([700.0, 705.0, 708.2])
        values = np.array([0.002, 0.0021, 0.03])
        shifted = sf.Reference("A", [699.7, 704.7, 707.9], values, shift=0.3)
        np.testing.assert_allclose(shifted.at(energies), values)
        grid = np.linspace(700.0, 730.0, 301)
        spectrum = 1.0 + np.arange(grid.size)
        in_kev = sf.Reference("A", np.array([float(f"{e:.1f}") for e in grid]) / 1000.0, spectrum)
        np.testing.assert_allclose(in_kev.at(grid * 1e-3), spectrum, rtol=1e-6)
        single = sf.Reference("A", energies.astype(np.float32), values)
        np.testing.assert_allclose(single.at(energies), values, rtol=1e-4)
        self.assertTrue(np.isnan(shifted.at([699.99, 708.21])).all())  # outside it stays

    def test_a_missing_reading_is_no_straight_line(self) -> None:
        # A line over a gap at the peak made two and a half times the thickness of it.
        t1, t2 = np.full((2, 3), 12.0), np.full((2, 3), 4.0)
        od = od_stack(t1, t2)
        for gone in ([31], [30, 31, 32, 33], list(range(25, 45)), [3]):
            with self.subTest(gone=gone):
                values = R1.values.copy()
                values[gone] = np.nan
                holed = sf.Reference("FeO", E, values, kind="od1", shift=0.0)
                np.testing.assert_array_equal(np.isnan(holed.at(E)), np.isnan(values))
                # Between the readings beside the gap, whatever the steps of the stack.
                between = holed.at([E[gone[0]] - 0.1, E[gone[-1]] + 0.1, E[gone[0] - 1], E[gone[-1] + 1]])
                self.assertEqual(np.isnan(between).tolist(), [True, True, False, False])
                fit = sf.fit_references(od, E, [holed, R2])
                np.testing.assert_allclose(fit.maps[0], t1, atol=1e-8)
                np.testing.assert_allclose(fit.maps[1], t2, atol=1e-8)
                self.assertEqual(np.flatnonzero(~fit.used).tolist(), gone)
                self.assertIn("FeO has no value at ", holed.missing_text("eV"))
                # As it is kept with the maps, and given again.
                record = holed.record()["spectrum"]
                again = sf.Reference("FeO", record["energies"], np.array(record["values"], dtype=float), kind="od1")
                np.testing.assert_array_equal(again.at(E), holed.at(E))
        self.assertEqual(R1.missing_text("eV"), "")
        # Read a second time at that energy, or missing beyond the ends: nothing is missing.
        for energies, values in (([*E, 708.0], [*R1.values, np.nan]), ([*E, 730.0, 690.0], [*R1.values, np.nan, np.nan])):
            whole = sf.Reference("FeO", energies, values, kind="od1")
            self.assertEqual(whole.missing.size, 0)
            np.testing.assert_array_equal(whole.at(E), R1.at(E))
        shifted = sf.Reference("FeO", [700, 701, 702, 703], [1, np.nan, 2, 3], shift=0.5)
        self.assertEqual(shifted.missing_text("eV"), "FeO has no value at 701.5 eV: left out of the fit.")
        np.testing.assert_array_equal(np.isnan(shifted.at([700.5, 701, 702, 702.5, 703])), [False, True, True, False, False])

    def test_pixels_without_a_value(self) -> None:
        od = od_stack(np.full((2, 2), 10.0), np.full((2, 2), 4.0))
        od[3, 0, 1] = np.nan
        fit = sf.fit_references(od, E, [R1, R2])
        self.assertTrue(np.all(np.isnan(fit.maps[:, 0, 1])))
        self.assertTrue(np.isnan(fit.residual[0, 1]))
        self.assertEqual(fit.pixels_without_value, 1)
        np.testing.assert_allclose(fit.maps[0, 1, 1], 10.0)

    def test_bad_input_is_explained(self) -> None:
        od = od_stack(np.ones((1, 1)), np.ones((1, 1)))
        with self.assertRaisesRegex(ValueError, "at least one reference"):
            sf.fit_references(od, E, [])
        with self.assertRaisesRegex(ValueError, "too much alike"):
            twice = sf.Reference("FeO x2", E, 2.0 * R1.values, kind="od1")
            sf.fit_references(od, E, [R1, twice])
        with self.assertRaisesRegex(ValueError, "more energies than unknowns"):
            sf.fit_references(od, E, [R1, R2], energy_range=(707.0, 707.3))
        with self.assertRaisesRegex(ValueError, "one energy per layer"):
            sf.fit_references(od, E[:-1], [R1])
        with self.assertRaisesRegex(ValueError, "two energies"):
            sf.Reference("one", [700.0], [1.0])

    def test_a_run_can_stop_and_reports_progress(self) -> None:
        od = od_stack(np.ones((3, 3)), np.ones((3, 3)))
        seen = []
        sf.fit_references(od, E, [R1, R2], progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(seen[-1], (9, 9))
        with self.assertRaises(InterruptedError):
            sf.fit_references(od, E, [R1, R2], cancelled=lambda: True)


class FileTests(unittest.TestCase):
    def write(self, text: str, name: str = "ref.txt") -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_two_columns_with_titles_and_any_separator(self) -> None:
        path = self.write(
            "# Fe L3 reference\nEnergy (eV)\tOD\n"
            "712.0, 0.5\n700.0;0.1\n706.0\t0.3  extra\n706.0 0.5\n\n"
        )
        energies, values = sf.read_reference_file(path)
        self.assertEqual(len(energies), 4)
        reference = sf.reference_from_file(path, kind="od1")
        np.testing.assert_allclose(reference.energies, [700.0, 706.0, 712.0])
        np.testing.assert_allclose(reference.values, [0.1, 0.4, 0.5])  # 706 averaged
        self.assertEqual(reference.name, "ref")
        self.assertEqual(reference.source, str(path))

    def test_decimal_commas(self) -> None:
        path = self.write("Energi;OD\n700,5;0,12\n701,0\t0,25\n701,5 1,5e-1\n702,3\n703, 4\n")
        energies, values = sf.read_reference_file(path)
        np.testing.assert_allclose(energies, [700.5, 701.0, 701.5, 702.0, 703.0])
        np.testing.assert_allclose(values, [0.12, 0.25, 0.15, 3.0, 4.0])

    def test_thousands_apart(self) -> None:
        # 1.600 was 1.6 and 1 600,0 was 1; −0,5 was left out, and so was
        # every row of a CSV with its numbers in quotes.
        for text in (
            "707,5;950\n708,0;1.600\n708,5;-0,5\n",
            "707,5\t950,0\n708,0\t1\u00a0600,0\n708,5\t\u22120,5\n",
            '707.5,950\n708.0,"1,600"\n708.5,\u22120.5\n',
            "707.5,950\n708.0,1'600\n708.5,-0.5\n",
            '"707,5";"950,0"\n"708,0";"1.600,0"\n"708,5";"-0,5"\n',
        ):
            with self.subTest(text=text):
                energies, values = sf.read_reference_file(self.write(text))
                np.testing.assert_array_equal(energies, [707.5, 708.0, 708.5])
                np.testing.assert_array_equal(values, [950.0, 1600.0, -0.5])
        # A decimal comma beside a space, in a file that reads as comma-separated.
        energies, values = sf.read_reference_file(self.write("3,142e+00  ,460\n7,331e+00  ,214\n"))
        np.testing.assert_array_equal(energies, [3.142, 7.331])
        np.testing.assert_array_equal(values, [0.46, 0.214])

    def test_files_of_windows_programs(self) -> None:
        # A mark at the start of the file hid its first row, a Windows-1252
        # no-break space (1 600,0) its row; UTF-16 was refused.
        for encoding in ("utf-8-sig", "cp1252", "utf-16"):
            path = self.write("")
            path.write_bytes("707,5;950,5\n708,0;1\u00a0600,0\n".encode(encoding))
            with self.subTest(encoding=encoding):
                energies, values = sf.read_reference_file(path)
                np.testing.assert_array_equal(energies, [707.5, 708.0])
                np.testing.assert_array_equal(values, [950.5, 1600.0])

    def test_a_line_without_a_value_keeps_its_energy(self) -> None:
        for text in ("700,5;1,0\n701,5;N/A\n702,5;3,0\n", "700.5,1.0\n701.5,\n702.5,3.0\n", "700.5 1.0\n701.5 nan\n702.5 3.0\n"):
            with self.subTest(text=text):
                energies, values = sf.read_reference_file(self.write(text))
                np.testing.assert_array_equal(energies, [700.5, 701.5, 702.5])
                np.testing.assert_array_equal(values, [1.0, np.nan, 3.0])

    def test_no_spectrum(self) -> None:
        with self.assertRaisesRegex(ValueError, "holds no spectrum"):
            sf.read_reference_file(self.write("energy value\n700 1\n"))
        with self.assertRaisesRegex(ValueError, "missing.txt"):
            sf.read_reference_file(Path(tempfile.gettempdir()) / "missing.txt")


class StackTests(unittest.TestCase):
    def test_maps_as_datasets_remember_the_fit(self) -> None:
        od = od_stack(np.full((2, 3), 10.0), np.full((2, 3), 4.0), offset=0.01)
        array = xr.DataArray(
            od, dims=("z", "y", "x"),
            coords={"z": E, "y": np.arange(2.0), "x": np.arange(3.0)},
        )
        array.coords["z"].attrs.update(units="eV")
        stack = ImageStack.from_xarray(array, name="Fe_od")
        fit = sf.fit_references(stack.data, stack.z_coords, [R1, R2], offset=True)
        maps = sf.reference_fit_stacks(stack, fit)
        self.assertEqual([m.name for m in maps], ["FeO", "Fe2O3", "offset", "residual"])
        first = maps[0].data_array
        self.assertEqual(first.attrs["units"], "nm")
        self.assertEqual(first.attrs["long_name"], "thickness")
        np.testing.assert_allclose(maps[0].data[0], 10.0, atol=1e-4)
        record = first.attrs[STXM_METADATA_KEY]
        self.assertEqual(record["kind"], sf.REFERENCE_FIT_KIND)
        self.assertEqual(record["map"], "FeO")
        self.assertEqual([r["name"] for r in record["references"]], ["FeO", "Fe2O3"])
        self.assertTrue(record["offset"])
        self.assertEqual(record["energies_fitted"], E.size)
        self.assertEqual(maps[-1].data_array.attrs[STXM_METADATA_KEY]["map"], "residual")

    def test_map_names_are_not_repeated(self) -> None:
        stack = ImageStack.from_xarray(
            xr.DataArray(od_stack(np.ones((1, 1)), np.ones((1, 1))), dims=("z", "y", "x"),
                         coords={"z": E, "y": [0.0], "x": [0.0]}),
            name="od",
        )
        again = sf.Reference("FeO", E, R2.values)  # a name twice
        residual = sf.Reference("residual", E, peak(712.0))  # the residual map's name
        fit = sf.fit_references(stack.data, E, [R1, again, residual])
        names = [m.name for m in sf.reference_fit_stacks(stack, fit)]
        self.assertEqual(names, ["FeO", "FeO_2", "residual_2", "residual"])
        fit = sf.fit_references(stack.data, E, [sf.Reference("offset", E, R1.values)])
        self.assertEqual([m.name for m in sf.reference_fit_stacks(stack, fit)], ["offset", "residual"])
        fit = sf.fit_references(stack.data, E, [sf.Reference("offset", E, R1.values)], offset=True)
        self.assertEqual(
            [m.name for m in sf.reference_fit_stacks(stack, fit)], ["offset_2", "offset", "residual"]
        )
        # α and γ were left out: -Fe2O3 and -Fe2O3_2.
        phases = [sf.Reference(name, E, r.values) for name, r in (("α-Fe2O3", R1), ("γ-Fe2O3", R2))]
        fit = sf.fit_references(stack.data, E, phases)
        names = [m.name for m in sf.reference_fit_stacks(stack, fit)]
        self.assertEqual(names, ["α-Fe2O3", "γ-Fe2O3", "residual"])


if __name__ == "__main__":
    unittest.main()
