"""Rows of a text file that go over several lines, or hold no value; Loess of
very small x and of angles; and x values converted from another unit."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.io import IMPORT_NOTE_KEY
from pyathina.profile_operations import on_same_points, repeat_operation, smooth_profile
from pyathina.stxm_fit import read_reference_file
from pyathina.table_import import load_table
from pyathina.text_spectra import load_text_spectra

NAN = float("nan")


class FileCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "scan_014.csv"

    def write(self, text: str) -> Path:
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def write_rows(self, rows, **how) -> Path:
        with self.path.open("w", newline="", encoding="utf-8") as out:
            csv.writer(out, **how).writerows(rows)
        return self.path


class RowsOverSeveralLinesTests(FileCase):
    def test_a_line_within_a_note_is_no_point(self) -> None:
        # The note's second line, 701,99,Co, was a peak at 701.
        for note in ("Fe\n701,99,Co", "Fe\n701,99,Co\nFe", "Fe\n\n# 701,99\n", 'the "Fe"\n701,99,""Co'):
            for sign in ",;\t":
                self.write_rows([["Energy", "Counts", "Note"], [700, 10, note], [702, 20, "Fe"], [703, 30, "Co"]], delimiter=sign)
                name = {",": "comma", ";": "semicolon", "\t": "tab"}[sign]
                for settings in ({}, {"separator": name, "decimal": ".", "names": 1, "first": 2}):
                    with self.subTest(note=note, sign=sign, settings=settings):
                        [curve] = load_table(self.path, x=0, y=1, **settings)
                        np.testing.assert_array_equal(curve.x, [700, 702, 703])
                        np.testing.assert_array_equal(curve, [10, 20, 30])
                        # (Ditto marks in two rows would look the same.)
                        self.assertIn("1 line(s) in quotes", curve.attrs.get(IMPORT_NOTE_KEY, "1 line(s) in quotes"))

    def test_load_takes_no_point_from_a_note(self) -> None:
        # Load took the two lines within the note for the spectrum.
        self.write_rows([["E", "I", "Note"], [700, 10, "x\n701,99,5\n701.5,98,5\ny"], [702, 20, ""], [703, 30, ""]])
        [curve] = load_text_spectra(self.path)
        np.testing.assert_array_equal(curve.x, [702, 703])
        np.testing.assert_array_equal(curve, [20, 30])

    def test_the_lines_keep_their_numbers(self) -> None:
        self.write('E,I,Note\n700,10,"a\nb\nc"\n701,--,\n702,20,\n')
        [curve] = load_table(self.path, x=0, y=1)
        self.assertIn("(line 5)", curve.attrs[IMPORT_NOTE_KEY])

    def test_a_name_over_two_lines(self) -> None:
        self.write('"Energy\n(eV)","Total\nyield"\n700,10\n701,20\n')
        for curve in (*load_table(self.path), *load_text_spectra(self.path)):
            self.assertEqual((curve.x.attrs["long_name"], curve.x.attrs["units"]), ("Energy", "eV"))
            self.assertEqual(curve.attrs["long_name"], "Total yield")

    def test_a_quote_that_does_not_end_takes_no_rows(self) -> None:
        for text in ('"Fe', '"Fe" 5" tube'):
            self.write(f"E,I,Note\n700,10,{text}\n701,20,\n702,30,Co\n")
            [curve] = load_table(self.path, x=0, y=1)
            np.testing.assert_array_equal(curve, [10, 20, 30])
            self.assertIn("quote that does not end", curve.attrs[IMPORT_NOTE_KEY])
            self.assertIn("(line 2)", curve.attrs[IMPORT_NOTE_KEY])

    def test_inches_are_no_quotes(self) -> None:
        self.write('E,I,Note\n700,10,5" tube\n701,20,\n702,30,5" tube\n')
        [curve] = load_table(self.path, x=0, y=1)
        np.testing.assert_array_equal(curve, [10, 20, 30])
        self.assertNotIn(IMPORT_NOTE_KEY, curve.attrs)

    def test_lines_with_numbers_in_quotes_are_said(self) -> None:
        # Ditto marks: the second row is within the quotes of the first.
        self.write('E,I,Note\n700,1,Fe\n701,2,"\n702,3,"\n703,4,Co\n')
        [curve] = load_table(self.path, x=0, y=1)
        np.testing.assert_array_equal(curve.x, [700, 701, 703])
        self.assertIn("1 line(s) in quotes that began above", curve.attrs[IMPORT_NOTE_KEY])
        self.assertIn("(line 4)", curve.attrs[IMPORT_NOTE_KEY])
        self.write('Film,E,I,Note\nFe,700,1,\nFe,701,2,"\nFe,702,3,"\nFe,703,4,\n')
        self.assertIn("(line 4)", load_table(self.path, x=1, y=2)[0].attrs[IMPORT_NOTE_KEY])
        self.write('E,I,Note\n700,1,"Fe\nannealed"\n701,2,\n702,3,\n')
        self.assertNotIn(IMPORT_NOTE_KEY, load_table(self.path, x=0, y=1)[0].attrs)

    def test_tabs_beside_a_text_in_quotes(self) -> None:
        # Words in quotes as one cell let blanks win, and the title became a row.
        self.write('Scan 14 finished\n"Energy (eV)"\tTEY\tNote\n700.5\t1.25\t"Fe film"\n701\t2.5\t"Fe film"\n702\t2.75\t"Fe film"\n')
        wave = load_table(self.path, x=None)[1]
        self.assertEqual(wave.attrs["long_name"], "TEY")
        np.testing.assert_array_equal(wave, [1.25, 2.5, 2.75])

    def test_two_lines_in_a_cell_are_no_two_columns(self) -> None:
        self.write_rows([["E", "I", "Note"], *([700 + n, 10 * n, f"{n}\n{n + 5}"] for n in range(4))], delimiter="\t")
        with self.assertRaises(ValueError):
            load_text_spectra(self.path)
        [curve] = load_table(self.path, x=0, y=1)
        np.testing.assert_array_equal(curve.x, [700, 701, 702, 703])
        np.testing.assert_array_equal(curve, [0, 10, 20, 30])

    def test_whole_lines_in_quotes(self) -> None:
        for between in (" ", "\t"):
            self.write("".join(f'"{700 + n}{between}{n + 1}.5"\n' for n in range(4)))
            for [curve] in (load_text_spectra(self.path), load_table(self.path)):
                np.testing.assert_array_equal(curve.x, [700, 701, 702, 703])
                np.testing.assert_array_equal(curve, [1.5, 2.5, 3.5, 4.5])

    def test_a_reference_takes_no_point_from_a_note(self) -> None:
        for sign in ",\t;":
            self.write_rows([["Energy", "TEY", "Note"], [700, 1, f"Fe\n701{sign}99{sign}Co"], [701, 2, "ok"], [702, 3, "ok"]], delimiter=sign)
            energies, values = read_reference_file(self.path)
            np.testing.assert_array_equal(energies, [700, 701, 702])
            np.testing.assert_array_equal(values, [1, 2, 3])

    def test_a_note_across_the_first_lines_looked_at(self) -> None:
        for note in ("\n".join(f"{n},5" for n in range(10)), "\n".join(map(str, range(10)))):
            for at in (195, 196, 197, 198):
                rows = [["E", "I", "Note"], *([700 + n, n, note if n == at else "ok"] for n in range(400))]
                [curve] = load_table(self.write_rows(rows), x=0, y=1)
                np.testing.assert_array_equal(curve, np.arange(400))

    def test_a_quote_above_the_first_line_takes_none_below(self) -> None:
        self.write('"Fe film, 5 nm\n700,1\n701,2\nwafer 2"\n')
        [curve] = load_table(self.path, separator="comma", names=0, first=2)
        np.testing.assert_array_equal(curve, [1, 2])


class RowsWithoutValuesTests(FileCase):
    def test_a_row_of_empty_cells_stays(self) -> None:
        # ",," was left out, and the rows below moved up; '"","",""' was not.
        for sign, name in ((",", "comma"), (";", "semicolon"), ("\t", "tab")):
            for cell in ("", '""', " "):
                with self.subTest(sign=sign, cell=cell):
                    self.write(f"1{sign}2\n{sign.join([cell] * 2)}\n7{sign}8\n10{sign}11\n")
                    how = {"separator": name, "decimal": ".", "names": 0, "first": 1}
                    [image] = load_table(self.path, as_image=True, **how)
                    np.testing.assert_array_equal(image.data_array.values[0], [[1, 2], [NAN, NAN], [7, 8], [10, 11]])
                    wave = load_table(self.path, x=None, **how)[1]
                    np.testing.assert_array_equal(wave, [2, NAN, 8, 11])

    def test_empty_lines_and_rows_below_the_table_are_none(self) -> None:
        self.write("1,2\n\n7,8\n10,11\n,\n,\n")
        [image] = load_table(self.path, as_image=True, names=0, first=1)
        np.testing.assert_array_equal(image.data_array.values[0], [[1, 2], [7, 8], [10, 11]])

    def test_load_counts_the_points_of_one_column(self) -> None:
        for text in ("1,\n,\n3,\n4,\n", '1\n""\n3\n4\n'):
            [curve] = load_text_spectra(self.write(text))
            np.testing.assert_array_equal(curve, [1, NAN, 3, 4])
            np.testing.assert_array_equal(curve.x, [0, 1, 2, 3])
        [curve] = load_text_spectra(self.write("1\n\n3\n4\n"))
        np.testing.assert_array_equal(curve, [1, 3, 4])

    def test_an_empty_row_cuts_no_spectrum(self) -> None:
        [curve] = load_text_spectra(self.write('1,10\n2,20\n"",""\n3,30\n4,40\n5,50\n'))
        np.testing.assert_array_equal(curve, [10, 20, 30, 40, 50])


class LoessOfSmallXTests(unittest.TestCase):
    def test_a_line_stays_one_in_any_unit(self) -> None:
        # Delays of fs in s: the line came out flat, 28 instead of 3 at its start.
        x = np.arange(41.0)
        for scale in (1.0, 1e-3, 1e-15, 1e-30, 1e12):
            for passes in (0, 2):
                smooth, _details = smooth_profile(
                    scale * x, 2.0 * x + 3.0, algorithm="loess", span_percent=60.0, robust_iterations=passes
                )
                np.testing.assert_allclose(smooth, 2.0 * x + 3.0, rtol=1e-9)

    def test_a_far_point_flattens_no_group_of_near_ones(self) -> None:
        x = np.array([0.0, 1e-17, 2e-17, 3e-17, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0, 3.0, 9.0, 9.0])
        smooth, _details = smooth_profile(x, y, algorithm="loess", span_percent=80.0, robust_iterations=0)
        np.testing.assert_allclose(smooth[:4], [0, 1, 2, 3], atol=1e-9)


class LoessOfAnglesTests(unittest.TestCase):
    def smooth(self, angles, period: float, passes: int = 2, span: float = 75.0) -> np.ndarray:
        return smooth_profile(
            None, angles, algorithm="loess", span_percent=span, robust_iterations=passes, angle_period=period
        )[0]

    def test_the_result_turns_with_the_angles(self) -> None:
        # By up to 2.6° it depended on where 0° is.
        noise = np.random.default_rng(4).normal(0.0, 12.0, 25)
        noise[9] += 80.0
        for period in (180.0, 360.0):
            for step in (3.0, 15.0, 30.0):
                angles = (np.arange(25) * step + noise) * period / 360.0 + 10.0 * period
                for turn in (period / 8.0, 0.2 * period, 0.5 * period):
                    for span in (30.0, 75.0):
                        here, there = self.smooth(angles, period, span=span), self.smooth(angles + turn, period, span=span)
                        apart = (there - here - turn + 0.5 * period) % period - 0.5 * period
                        np.testing.assert_allclose(apart, 0.0, atol=1e-6)

    def test_a_wrong_angle_is_set_aside(self) -> None:
        angles = 20.0 + 1.5 * np.arange(21.0) + np.random.default_rng(2).normal(0.0, 0.2, 21)
        angles[10] += 70.0
        self.assertGreater(np.max(np.abs(self.smooth(angles, 360.0, passes=0) - 20.0 - 1.5 * np.arange(21.0))), 5.0)
        np.testing.assert_allclose(self.smooth(angles, 360.0), 20.0 + 1.5 * np.arange(21.0), atol=0.4)


class ConvertedXTests(unittest.TestCase):
    def test_a_region_takes_no_point_beside_it(self) -> None:
        # A time in s since 1970, on a curve in ms: the point 1 ms before the
        # region was in it, and the curve divided by 100 instead of 4.
        for start in (0.0, 1.6e9):
            region = {
                "kind": "region", "operation": "normalize", "statistic": "max",
                "region": [start + 1.0, start + 2.0], "x_label": "Time (s)",
            }
            for step, unit in ((1000.0, "ms"), (1e6, "µs")):
                x = (start + np.arange(4.0)) * step
                for order in (1, -1):
                    result, _name, record = repeat_operation(region, x[::order], np.array([100.0, 2, 4, 8])[::order], f"Time ({unit})")
                    self.assertEqual(record["reference_value"], 4.0)
                    np.testing.assert_allclose(result[::order], [25.0, 0.5, 1.0, 2.0])

    def test_a_region_keeps_the_points_at_its_ends(self) -> None:
        x = np.round(np.arange(0.70, 0.72, 0.0001), 4)  # keV
        for first, last in ((3, 50), (17, 121), (0, len(x) - 1)):
            region = {
                "kind": "region", "operation": "offset", "x_label": "Energy (eV)",
                "region": [float(np.round(1000.0 * x[first], 1)), float(np.round(1000.0 * x[last], 1))],
            }
            y = np.arange(len(x), dtype=float) ** 2
            _result, _name, record = repeat_operation(region, x, y, "Energy (keV)")
            self.assertAlmostEqual(record["reference_value"], np.mean(y[first:last + 1]))

    def test_a_zero_taken_off_leaves_more_rounding(self) -> None:
        # x − 700 has the rounding of 700: the end of the region was left out.
        ev = np.round(np.arange(699.6, 700.45, 0.1), 1) - 700.0
        mev = np.round(1000.0 * ev)
        np.testing.assert_array_equal(on_same_points(1000.0 * ev, mev), mev)
        region = {
            "kind": "region", "operation": "normalize", "statistic": "max",
            "region": [float(ev[2]), float(ev[6])], "x_label": "Energy (eV)",
        }
        for peak in (2, 6):
            y = np.ones(len(mev))
            y[peak] = 10.0
            self.assertEqual(repeat_operation(region, mev, y, "Energy (meV)")[2]["reference_value"], 10.0)

    def test_a_gap_or_a_coarse_axis_draws_no_points(self) -> None:
        regions = np.concatenate((np.arange(6900, 7001), np.arange(8000, 8101))) / 10.0  # eV
        fine = np.arange(690000.0, 810000.0, 50.0) / 1000.0
        coarse, quarters = np.arange(10.0), np.arange(40.0) * 250.0 / 1000.0
        for own, other in ((regions, fine), (coarse, quarters), (10.0 ** np.arange(-3, 4), np.arange(1.0, 1000.0, 0.5))):
            np.testing.assert_allclose(on_same_points(other, own), other, rtol=1e-12)
        region = {"kind": "region", "operation": "normalize", "statistic": "max", "region": [690000.0, 799950.0], "x_label": "E (meV)"}
        y = np.where(regions == 800.0, 50.0, 1.0)
        self.assertEqual(repeat_operation(region, regions, y, "E (eV)")[2]["reference_value"], 1.0)

    def test_energies_measured_twice_keep_their_ends(self) -> None:
        up = 700.0 + 0.1 * np.arange(11)
        own = np.concatenate((up, 701.0 - 0.1 * np.arange(11)))  # some differ in the last digit
        placed = on_same_points(1000.0 * up / 1000.0, own)
        self.assertTrue(np.all(np.isin(placed, own)))

    def test_points_of_their_own_stay_where_they_are(self) -> None:
        # Points 1 ms beside those of w1 went onto them.
        own = 1.6e12 + np.array([1.0, 5.0, 7.0])
        placed = (1.6e12 + np.array([0.0, 4.0, 8.0])) / 1000.0 * 1000.0
        np.testing.assert_allclose(on_same_points(placed, own) - 1.6e12, [0.0, 4.0, 8.0], atol=0.001)
        np.testing.assert_array_equal(on_same_points(own / 1000.0 * 1000.0, own), own)
        np.testing.assert_array_equal(on_same_points(np.array([0.3, np.nan]), np.array([0.1 * 3])), [0.1 * 3, np.nan])


if __name__ == "__main__":
    unittest.main()
