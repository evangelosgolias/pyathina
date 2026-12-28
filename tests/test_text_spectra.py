"""Spectra in text files (pyathina.text_spectra): the numbers read are the
numbers written, in columns, with names and units from the file alone."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyathina import text_spectra
from pyathina.io import import_remarks
from pyathina.stxm_fit import read_reference_file
from pyathina.text_spectra import (
    TEXT_SPECTRUM_KEY,
    is_elmitec_dat,
    load_text_spectra,
    read_text_spectra,
)


class TextSpectraTests(unittest.TestCase):
    def test_a_last_line_without_an_end_is_said(self) -> None:
        # Loaded while it is written, or cut off in copying: the last number,
        # 1.25 here, came in as 1.2 without a word.
        whole = "Energy (eV)\tTEY\n700.0\t1.05\n700.5\t1.15\n701.0\t1.25\n"
        said = "; scan.txt: the last line has no end, it may be cut off"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.txt"
            for text, points, remark in (
                (whole, 3, ""),
                (whole[:-2], 3, said),  # in its last number
                (whole[:-8], 2, said),  # before it: no point
                (whole + "# end of scan", 3, ""),
            ):
                path.write_text(text, encoding="utf-8")
                (spectrum,) = load_text_spectra(path)
                with self.subTest(text[-12:]):
                    self.assertEqual(spectrum.size, points)
                    self.assertEqual(import_remarks([spectrum]), remark)

    def test_a_last_line_without_an_end_in_other_languages(self) -> None:
        for lines in (
            ("1.100,5;1.600", "1.100,6;1.650"),
            ("1.100,5;1.600", "1.100,6;1.650", "1.100,7"),
            ("\u22120,1196\t1,5", "\u22120,0997\t2,5"),
            ("1\u00a0100,5\t1\u00a0600", "1\u00a0100,6\t1\u00a0650"),
            ('"1,100.5","1,600"', '"1,100.6","1,650"'),
        ):
            with self.subTest(lines):
                whole = "\n".join(lines)
                self.assertTrue(read_text_spectra(self.file("s.csv", whole)).last_line_open)
                self.assertFalse(read_text_spectra(self.file("s.csv", whole + "\n")).last_line_open)

    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.folder = Path(self._folder.name)

    def tearDown(self) -> None:
        self._folder.cleanup()

    def file(self, name: str, text: str | bytes) -> Path:
        path = self.folder / name
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
        return path

    def test_csv_with_names_and_units(self) -> None:
        path = self.file("xas.csv", "Energy (eV),TEY,FY [a.u.]\n700.0,1.0,0.5\n700.5,1.25,0.6\n701.0,1.5,0.75\n")
        spectra = read_text_spectra(path)
        self.assertEqual(spectra.separator, "comma")
        np.testing.assert_array_equal(spectra.x, [700.0, 700.5, 701.0])
        self.assertEqual((spectra.x_name, spectra.x_units), ("Energy", "eV"))
        self.assertEqual([(name, units) for name, units, _ in spectra.columns], [("TEY", ""), ("FY", "a.u.")])
        np.testing.assert_array_equal(spectra.columns[1][2], [0.5, 0.6, 0.75])

    def test_athena_style_comment_header(self) -> None:
        path = self.file(
            "fe.nor",
            "# Athena export\n# sample: Fe film\n#------\n#  energy  norm  nbkg\n"
            "7100.0  0.01  0.0\n7101.0  0.02  0.0\n\n7102.0  0.05  0.1\n",
        )
        spectra = read_text_spectra(path)
        self.assertEqual(spectra.x_name, "energy")
        self.assertEqual([name for name, _, _ in spectra.columns], ["norm", "nbkg"])
        np.testing.assert_array_equal(spectra.x, [7100.0, 7101.0, 7102.0])  # the blank line is skipped
        self.assertEqual(spectra.header[0], "# Athena export")

    def test_semicolons_and_decimal_commas(self) -> None:
        path = self.file("euro.txt", "Energie [eV];Intensität\n700,5;1,25\n701,0;1,50\n701,5;1,75\n")
        spectra = read_text_spectra(path)
        self.assertEqual((spectra.separator, spectra.decimal_comma), ("semicolon", True))
        np.testing.assert_array_equal(spectra.x, [700.5, 701.0, 701.5])
        np.testing.assert_array_equal(spectra.columns[0][2], [1.25, 1.5, 1.75])
        self.assertEqual(spectra.columns[0][0], "Intensität")

    def test_spaces_with_decimal_commas_and_tabs(self) -> None:
        spaces = read_text_spectra(self.file("a.asc", "1,5 2,5\n3,5 4,5\n"))
        np.testing.assert_array_equal(spaces.x, [1.5, 3.5])
        tabs = read_text_spectra(self.file("b.txt", "BE/eV\tCounts\n285.0\t100\n284.5\t150\n"))
        self.assertEqual((tabs.separator, tabs.x_name, tabs.x_units), ("tab", "BE", "eV"))
        np.testing.assert_array_equal(tabs.x, [285.0, 284.5])  # the file's order is kept

    def numbers(self, *lines: str) -> list[list[float]]:
        """The columns read from ``lines``, x first."""
        spectra = read_text_spectra(self.file("s.txt", "\n".join(lines) + "\n"))
        return [spectra.x.tolist(), *(values.tolist() for _name, _units, values in spectra.columns)]

    def test_the_files_other_numbers_say_what_1_600_is(self) -> None:
        # German: 1.600 was 1.6 beside 889, without a word.
        self.assertEqual(self.numbers("E;I", "707,5;889", "708,0;1.600", "708,5;1.234.567"),
                         [[707.5, 708.0, 708.5], [889.0, 1600.0, 1234567.0]])
        # English, tab separated.
        self.assertEqual(self.numbers("707.5\t889", "708.0\t1,600"), [[707.5, 708.0], [889.0, 1600.0]])
        # 1.234,5 says it too, with whole energies.
        self.assertEqual(self.numbers("707;1.234,5", "708;1.600"), [[707.0, 708.0], [1234.5, 1600.0]])
        # Beside 889 it is no 1.6, also where no number has a decimal sign.
        self.assertEqual(self.numbers("707;889", "708;1.600"), [[707.0, 708.0], [889.0, 1600.0]])
        self.assertEqual(self.numbers("707;889", "708;1,600"), [[707.0, 708.0], [889.0, 1600.0]])
        # Nothing says it, or both are there: the sign is the decimal one.
        self.assertEqual(self.numbers("707;1", "708;1.125", "709;2"), [[707.0, 708.0, 709.0], [1.0, 1.125, 2.0]])
        self.assertEqual(self.numbers("707;1600", "708;1.600"), [[707.0, 708.0], [1600.0, 1.6]])
        self.assertEqual(self.numbers("707;1.600", "708;1.650"), [[707.0, 708.0], [1.6, 1.65]])
        self.assertEqual(self.numbers("707.5;0,25", "708.0;1,600"), [[707.5, 708.0], [0.25, 1.6]])

    def test_the_text_of_an_instrument_beside_numbers_in_the_computers_language(self) -> None:
        # A monochromator answers 700.100; the program writes its own numbers
        # as a German or Swedish computer has them.
        for text in ("700.100\t1,950E-09\n700.200\t1,144E-09\n", "700.100;300,85\n700.200;300,59\n"):
            with self.subTest(text):
                (spectrum,) = load_text_spectra(self.file("log.txt", text))
                self.assertEqual(spectrum.x.values.tolist(), [700.1, 700.2])
                self.assertEqual(
                    import_remarks([spectrum]), "; log.txt: 700.100 was read as 700.1, not 700100: "
                    "its column does not tell, others have a decimal comma",
                )

    def test_a_number_with_both_signs_tells_for_the_other_columns(self) -> None:
        # 1,009.5 shows how the program writes thousands: 5,964 is no 5.964.
        for lines, last in (
            (("1,009.5\t5,964", "1,010\t4,776"), [5964.0, 4776.0]),
            (("0,5;1.725,927;2.930", "0,6;1.033,166;5.083"), [2930.0, 5083.0]),
            (("7,5;1.234.567;1.600", "8,5;2.234.567;1.650"), [1600.0, 1650.0]),
            (("0.5;1,009.5;1.125", "0.6;1,010.5;1.250"), [1.125, 1.25]),  # its decimal sign
            (("0.5;1,009.5;1600", "0.6;1,010.5;1,650"), [1600.0, 1.65]),  # not parted here
        ):
            with self.subTest(lines):
                self.assertEqual(self.numbers(*lines)[-1], last)

    def test_an_instrument_that_leaves_out_zeros_at_the_end(self) -> None:
        # 700 beside 700.625 is no 700625, whatever sign the other columns have.
        for lines, x in (
            (("700\t1,950E-09", "700.625\t1,144E-09"), [700.0, 700.625]),
            (("100;0,25", "133.333;0,5", "166.667;0,75", "200;1,25"), [100.0, 133.333, 166.667, 200.0]),
            (("1\t700.5", "1,001\t700.6", "1,002\t700.7"), [1.0, 1.001, 1.002]),
        ):
            with self.subTest(lines):
                self.assertEqual(self.numbers(*lines)[0], x)
        # Beside another sign 978 still tells that 1.050 is 1050.
        self.assertEqual(self.numbers("0,5;978", "1,5;1.050"), [[0.5, 1.5], [978.0, 1050.0]])

    def test_a_number_in_doubt_is_decided_by_its_own_table(self) -> None:
        # Beamline programs write a dwell time as the computer's language has
        # it (0,5) and the table with decimal points: 700.500 is not 700500.
        points = ("700.500\t1.234", "700.600\t1.250", "700.700\t1.300")
        commas = tuple(line.replace(".", ",") for line in points)
        read = [[700.5, 700.6, 700.7], [1.234, 1.25, 1.3]]
        for title, lines in (
            ("a comma above", ("0,5", *points)),
            ("a comma below", (*points, "", "0,5")),
            ("a table with commas below", (*points, "", "temperature", "0,5\t1,25", "0,6\t1,30")),
            ("a point above", ("0.5", *commas)),
        ):
            with self.subTest(title):
                self.assertEqual(self.numbers(*lines), read)
        # In the first row of the table itself, too (that row is a point then).
        for first, lines in (("0,5\t1,25", points), ("0.5\t1.25", commas)):
            with self.subTest(first):
                self.assertEqual(self.numbers(first, *lines), [[0.5, *read[0]], [1.25, *read[1]]])

    def test_a_number_that_others_decided_is_said(self) -> None:
        for text, value, said in (
            ("708,0;1.600\n708,5;950\n", 1600.0, "; s.txt: 1.600 was read as 1600, not 1.6"),
            ("708.0\t1,600\n708.5\t950\n", 1600.0, "; s.txt: 1,600 was read as 1600, not 1.6"),
            ("708;1.600\n709;950\n", 1600.0, "; s.txt: 1.600 was read as 1600, not 1.6"),
            ("708;1.600\n709;1.650\n", 1.6, ""),
            # Every number can be both: of one with a point and one with a comma.
            ("704.250\t5,016\n704.500\t4,995\n", 5.016,
             "; s.txt: 704.250 was read as 704.25, not 704250; 5,016 was read as 5.016, not 5016"),
            ('"700,500",5018\n"700,600",5017\n', 5018.0, "; s.txt: 700,500 was read as 700500, not 700.5"),
            ('700.500,"5,016"\n700.600,"4,995"\n', 5016.0, ""),
            ("700.500,1.234\n700.600,1.250\n", 1.234, ""),
            ("708,0;1.600,5\n708,5;950\n", 1600.5, ""),  # no doubt
            ("708,0;1 600\n708,5;950\n", 1600.0, ""),
        ):
            with self.subTest(text):
                path = self.file("s.txt", text)
                (spectrum,) = load_text_spectra(path)
                self.assertEqual(spectrum.values[0], value)
                self.assertEqual(import_remarks([spectrum]), said)

    def test_one_sign_read_in_two_ways_is_said_of_both(self) -> None:
        # Only 1.250 was named: all points seemed to be thousands.
        for first, second in ((0, 1), (1, 0)):
            rows = [("1.250", "32.668")[::1 - 2 * first], ("889", "36.427")[::1 - 2 * first]]
            spectra = load_text_spectra(self.file("s.txt", "".join(f"{708 + n},0;{';'.join(row)}\n" for n, row in enumerate(rows))))
            self.assertEqual(spectra[first].values.tolist(), [1250.0, 889.0])
            self.assertEqual(spectra[second].values.tolist(), [32.668, 36.427])
            said = import_remarks(spectra)
            self.assertIn("1.250 was read as 1250, not 1.25", said)
            self.assertIn("32.668 was read as 32.668, not 32668", said)

    def test_numbers_in_quotes(self) -> None:
        # Excel's CSV: cut inside its quotes, TEY became two spectra, 1 and 200.
        path = self.file("e.csv", 'Energy (eV),"TEY, normalised"\n700.0,"1,200.5"\n700.5,980.0\n701.0,"1,600.0"\n')
        spectra = read_text_spectra(path)
        self.assertEqual((spectra.x_name, spectra.x_units, spectra.separator), ("Energy", "eV", "comma"))
        self.assertEqual([name for name, _, _ in spectra.columns], ["TEY, normalised"])
        np.testing.assert_array_equal(spectra.columns[0][2], [1200.5, 980.0, 1600.0])
        self.assertEqual(self.numbers('700,"1,200"', '701,"1,600"'), [[700.0, 701.0], [1200.0, 1600.0]])
        # A German Google table: commas between the cells, and in the numbers.
        self.assertEqual(self.numbers('"700,5","1,200"', '"701,0","0,5"'), [[700.5, 701.0], [1.2, 0.5]])
        # Beside other decimal commas, one in quotes is one with three digits, too.
        self.assertEqual(self.numbers('"700,500","1,3271"', '"700,600","1,3282"'), [[700.5, 700.6], [1.3271, 1.3282]])
        # One title in quotes names no two columns.
        self.assertEqual(read_text_spectra(self.file("t.csv", '"Fe, 300 K"\n1,2\n3,4\n')).x_name, "x")

    def test_thousands_apart_by_spaces_and_a_real_minus(self) -> None:
        # Rows with 1 600,0 or −0,12 were left out: the edge was missing.
        for space in (" ", "\u00a0", "\u202f", "'", "\u2019"):
            for separator in ("\t", ";"):
                with self.subTest(space=space, separator=separator):
                    self.assertEqual(
                        self.numbers(f"707,5{separator}950,5", f"708,0{separator}\u22121{space}600,25",
                                     f"708,5{separator}12{space}345{space}678,5"),
                        [[707.5, 708.0, 708.5], [950.5, -1600.25, 12345678.5]],
                    )
        # An empty cell behind the tab.
        self.assertEqual(self.numbers("999,5\t5", "1 000,5\t", "1 001,5\t6")[0], [999.5, 1000.5, 1001.5])
        # No row below 1000: beside a tab, 050 is no number of its own.
        self.assertEqual(self.numbers("707,5\t1 050,5", "708,0\t1 060,5"), [[707.5, 708.0], [1050.5, 1060.5]])
        self.assertEqual(self.numbers("707,5\t1\u00a0650,5", "708,0\t1\u00a0660,5"), [[707.5, 708.0], [1650.5, 1660.5]])

    def test_thousands_apart_by_spaces_in_every_line_beside_tabs(self) -> None:
        # They were cut in two columns, unless one of the numbers was below 1000.
        self.assertEqual(self.numbers("700.5\t120 137", "701.5\t121 188"), [[700.5, 701.5], [120137.0, 121188.0]])
        self.assertEqual(self.numbers("1 196.0\t1201", "1 197.0\t1202"), [[1196.0, 1197.0], [1201.0, 1202.0]])
        # Behind thousands that rise with every line, too: 000 is no number of its own.
        self.assertEqual(self.numbers("1 000\t5.2", "2 000\t5.3", "3 000\t5.1"), [[1000.0, 2000.0, 3000.0], [5.2, 5.3, 5.1]])
        self.assertEqual(self.numbers("-1 750\t5.2", "-2 000\t5.3"), [[-1750.0, -2000.0], [5.2, 5.3]])
        self.assertEqual(self.numbers("1 700.5\t5.2", "2 701.0\t5.3"), [[1.0, 2.0], [700.5, 701.0], [5.2, 5.3]])
        self.assertEqual(self.numbers("1\t1 196,5\t0,1", "2\t1 197,5\t0,2"), [[1.0, 2.0], [1196.5, 1197.5], [0.1, 0.2]])
        # Whatever stands above: with a line of as many numbers the blanks read one line more.
        for above in ("3 5 7", "12 0.5 3", "Fe L3"):
            with self.subTest(above):
                self.assertEqual(self.numbers(above, "1 000\t32.8", "2 000\t31.3", "3 000\t38.4"), [[1000.0, 2000.0, 3000.0], [32.8, 31.3, 38.4]])
                self.assertEqual(self.numbers(above, "1\t1 692,3", "2\t1 014,2"), [[1.0, 2.0], [1692.3, 1014.2]])
        # Tabs in some lines and blanks in others part the same columns.
        self.assertEqual(self.numbers("700\t5", "701 6", "702\t7", "703 8"), [[700.0, 701.0, 702.0, 703.0], [5.0, 6.0, 7.0, 8.0]])
        energies, values = read_reference_file(self.file("r.txt", "E\tI\n700.5\t120 137\n701.5\t121 188\n"))
        self.assertEqual((energies.tolist(), values.tolist()), ([700.5, 701.5], [120137.0, 121188.0]))

    def test_spaces_and_commas_that_part_columns(self) -> None:
        self.assertEqual(self.numbers("700,1 600", "700,2 612"), [[700.1, 700.2], [600.0, 612.0]])
        self.assertEqual(self.numbers("700 120 130", "701 140 150"), [[700.0, 701.0], [120.0, 140.0], [130.0, 150.0]])
        self.assertEqual(self.numbers("1 700.5\t0.1", "2 701.0\t0.2"), [[1.0, 2.0], [700.5, 701.0], [0.1, 0.2]])
        self.assertEqual(self.numbers("1.5\u00a0600", "2.5\u00a0700"), [[1.5, 2.5], [600.0, 700.0]])
        self.assertEqual(self.numbers("100 050 7.5\t", "101 060 8.5\t"), [[100.0, 101.0], [50.0, 60.0], [7.5, 8.5]])
        self.assertEqual(self.numbers("100 500.3\t", "101 612.5\t"), [[100.0, 101.0], [500.3, 612.5]])
        self.assertEqual(self.numbers("E\tI\t", "100 500.3\t", "101 612.5\t"), [[100.0, 101.0], [500.3, 612.5]])
        self.assertEqual(self.numbers("700.500,160\t", "701.000,165\t"), [[700.5, 701.0], [160.0, 165.0]])
        # Two regions of one file, with other numbers of columns.
        self.assertEqual(self.numbers("700 120", "701 130", "700 120 300", "701 130 310", "702 140 320")[0],
                         [700.0, 701.0, 702.0])

    def test_one_column_is_over_its_point_numbers(self) -> None:
        spectra = read_text_spectra(self.file("i0.txt", "1.0\n2.0\n4.0\n"))
        self.assertTrue(spectra.x_is_index)
        np.testing.assert_array_equal(spectra.x, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(spectra.columns[0][2], [1.0, 2.0, 4.0])

    def test_one_column_with_decimal_commas(self) -> None:
        # 0,95 can be the numbers 0 and 95, too: x would be 0, 0, 0, 1.
        for name in ("", "I0\n"):
            with self.subTest(name):
                (spectrum,) = load_text_spectra(self.file("i0.txt", f"{name}0,953\n0,961\n0,982\n1,021\n"))
                self.assertEqual(spectrum.x.values.tolist(), [0.0, 1.0, 2.0, 3.0])
                self.assertEqual(spectrum.values.tolist(), [0.953, 0.961, 0.982, 1.021])
                self.assertEqual(import_remarks([spectrum]), "; i0.txt: 0,953 was read as one number, not two")
        # A field that goes up and down: columns, with a word that it can be otherwise.
        (loop,) = load_text_spectra(self.file("loop.txt", "0,51\n1,58\n2,62\n1,60\n0,52\n"))
        self.assertEqual((loop.x.values.tolist(), loop.values.tolist()), ([0, 1, 2, 1, 0], [51, 58, 62, 60, 52]))
        self.assertEqual(
            import_remarks([loop]), "; loop.txt: 0,51 was read as two numbers, not one with a decimal comma"
        )
        # Several readings at each energy, as before.
        (several,) = load_text_spectra(self.file("several.txt", "700,5018\n700,5020\n700,5019\n701,5118\n701,5121\n"))
        self.assertEqual(
            (several.x.values.tolist(), several.values.tolist()), ([700, 700, 700, 701, 701], [5018, 5020, 5019, 5118, 5121])
        )
        # No doubt: an x that runs one way, or a name for each column.
        for text, x in (("700,51\n701,58\n702,62\n", [700, 701, 702]), ("t,I\n0,51\n0,58\n1,62\n", [0, 0, 1])):
            with self.subTest(text):
                (spectrum,) = load_text_spectra(self.file("s.txt", text))
                self.assertEqual(spectrum.x.values.tolist(), x)
                self.assertEqual(import_remarks([spectrum]), "")

    def test_names_without_a_header_and_units_not_guessed(self) -> None:
        two = read_text_spectra(self.file("two.txt", "1 10\n2 20\n"))
        self.assertEqual((two.x_name, two.x_units, two.columns[0][0]), ("x", "", "y"))
        three = read_text_spectra(self.file("three.txt", "1 10 100\n2 20 200\n"))
        self.assertEqual([name for name, _, _ in three.columns], ["y1", "y2"])
        # I/I0 is a ratio, not I in units of I0.
        ratio = read_text_spectra(self.file("r.txt", "E I/I0\n1 2\n3 4\n"))
        self.assertEqual((ratio.columns[0][0], ratio.columns[0][1]), ("I/I0", ""))

    def test_empty_cells_fortran_exponents_and_rows_without_x(self) -> None:
        spectra = read_text_spectra(self.file("c.csv", "x,y\n1,1.0D+02\n2,\n,5\n4,7\n"))
        np.testing.assert_array_equal(spectra.x, [1.0, 2.0, 4.0])  # no x: left out
        np.testing.assert_array_equal(spectra.columns[0][2], [100.0, np.nan, 7.0])

    def test_a_separator_ending_every_line(self) -> None:
        spectra = read_text_spectra(self.file("t.csv", "E,I,\n1,2,\n3,4,\n"))
        self.assertEqual([name for name, _, _ in spectra.columns], ["I"])
        np.testing.assert_array_equal(spectra.columns[0][2], [2.0, 4.0])

    def test_the_longest_block_is_read_and_the_others_counted(self) -> None:
        spectra = read_text_spectra(self.file("regions.txt", "Region 1\n1 10\n2 20\n3 30\nRegion 2\n10 1\n11 2\n"))
        np.testing.assert_array_equal(spectra.x, [1.0, 2.0, 3.0])
        self.assertEqual(spectra.other_blocks, 1)

    def test_lines_of_numbers_left_out_are_said(self) -> None:
        # One bad cell ended the run of numbers: its line, a single line cut
        # off by it and the columns' names were gone without a word.
        for text, x, columns, said in (
            ("Energy\tTEY\n700.0\t1.0\n700.1\t#DIV/0!\n700.2\t1.2\n700.3\t1.3\n700.4\t1.4\n",
             [700.2, 700.3, 700.4], ["Energy", "TEY"], "2 line(s) with numbers left out (line 2, 3)"),
            ("Energy\tTEY\n700.0\t1.0\n700.1\t1.1\n700.2\t1.2\n700.3\t--\n700.4\t1.4\n",
             [700.0, 700.1, 700.2], ["Energy", "TEY"], "2 line(s) with numbers left out (line 5, 6)"),
            ("Energy\tTEY\n700.0\t--\n700.1\t1.1\n700.2\t1.2\n",
             [700.1, 700.2], ["Energy", "TEY"], "1 line(s) with numbers left out (line 2)"),
            ("E A B\n700 1 2\n701 1\n702 1 2\n703 1 2\n",
             [702.0, 703.0], ["E", "A", "B"], "2 line(s) with numbers left out (line 2, 3)"),
            ("E A\n700.0 -1.5\n701.0-10.5\n702.0 -1.5\n703.0 -1.0\n",
             [702.0, 703.0], ["E", "A"], "2 line(s) with numbers left out (line 2, 3)"),
            ("E,A\n700,1\n701,2\n702,x\n703,\n704,x\n705,3\n706,x\n",
             [700.0, 701.0], ["E", "A"], "5 line(s) with numbers left out (line 4, 5, 6…)"),
        ):
            with self.subTest(text):
                spectra = load_text_spectra(self.file("Fe.txt", text))
                self.assertEqual(spectra[0]["x"].values.tolist(), x)
                self.assertEqual(spectra[0].attrs[TEXT_SPECTRUM_KEY]["columns"], columns)
                self.assertEqual(import_remarks(spectra), f"; Fe.txt: {said}")

    def test_titles_and_counted_runs_are_no_lines_left_out(self) -> None:
        for text in (
            "# 5 points\nFe L\n700 eV\n3\nE A\n1 10\n2 20\n\n3 30\n# 4 40\nend of 5\n",
            "Region 1\n1 10\n2 20\n3 30\nRegion 2\n10 1\n11 2\n",
            "E;A\n1;2\n;;\n;5\n2;\n3;4\n",
        ):
            with self.subTest(text):
                self.assertEqual(import_remarks(load_text_spectra(self.file("Fe.txt", text))), "")
        # The numbers under a title of their own get no other's names.
        spectra = read_text_spectra(self.file("two.txt", "E A\n1 10\n2 20\nSecond region here\n5 1\n6 2\n7 3\n"))
        self.assertEqual((spectra.x_name, spectra.x.tolist()), ("x", [5.0, 6.0, 7.0]))

    def test_dates_and_ranges_name_the_columns(self) -> None:
        # They were taken for a line of numbers left out: the names were gone.
        for text, x, columns in (
            ("2026-01-05\t2026-01-06\n1\t2\n3\t4\n5\t6\n", [1.0, 3.0, 5.0], ["2026-01-05", "2026-01-06"]),
            # These were a point of the spectrum: Python reads 12_1 as 121.
            ("12_1\t12_2\n1\t2\n3\t4\n5\t6\n", [1.0, 3.0, 5.0], ["12_1", "12_2"]),
            ("0-10 10-20 20-30\n1 2 3\n3 4 5\n", [1.0, 3.0], ["0-10", "10-20", "20-30"]),
            ("E A\n1 2\n3 4\n0-10 10-20\n5 1\n6 2\n7 3\n", [5.0, 6.0, 7.0], ["0-10", "10-20"]),
        ):
            with self.subTest(text):
                spectra = read_text_spectra(self.file("Fe.txt", text))
                self.assertEqual([spectra.x_name, *(name for name, _, _ in spectra.columns)], columns)
                self.assertEqual((spectra.x.tolist(), spectra.left_out), (x, []))

    def test_a_long_cell_of_digits_beside_the_table(self) -> None:
        # Whether it is a number was asked in a time that grew with the square
        # of its length (20 s for 40 000 signs): this one would not end.
        long = "1," * 150_000 + "Fe"
        spectra = read_text_spectra(self.file("Fe.txt", f"E\tA\n700\t1\n701\t2\n702\t3\n{long}\n-{long}\n"))
        self.assertEqual((spectra.x.tolist(), spectra.left_out), ([700.0, 701.0, 702.0], []))
        for cell, numeric in (
            ("701.0-10.5", True), (".5", True), ("1,5", True), ("1.600,5", True), ("-1e-3", True), ("1D+03", True),
            ("+.5e3-2,5", True), (",", False), ("..", False), ("-", False), ("e5", False), ("5eV", False), ("", True),
        ):
            with self.subTest(cell):
                self.assertEqual(text_spectra._is_numeric(cell), numeric)

    def test_files_without_spectra(self) -> None:
        with self.assertRaisesRegex(ValueError, "holds no spectrum"):
            read_text_spectra(self.file("notes.txt", "Beamtime notes\nall fine\n"))
        with self.assertRaisesRegex(ValueError, "holds no spectrum"):
            read_text_spectra(self.file("one_row.txt", "x y\n1 2\n"))
        # Labels are no numbers: 12_1 was read as 121.
        for first, second in (("12-1", "12-2"), ("12_1", "12_2"), ("2026_01_02", "2026_01_03")):
            for text in (f"{first}\t1.5\n{second}\t2.5\n", f"E\tscan\tI\n700\t{first}\t1.5\n701\t{second}\t2.5\n"):
                with self.subTest(text), self.assertRaisesRegex(ValueError, "holds no spectrum"):
                    read_text_spectra(self.file("labels.txt", text))
        with self.assertRaisesRegex(ValueError, "not a text file"):
            read_text_spectra(self.file("image.txt", b"\x00\x01\x02binary"))

    def test_datasets_one_per_column(self) -> None:
        path = self.file("xas.csv", "Energy (eV),TEY,FY\n700,1,5\n701,2,6\n")
        arrays = load_text_spectra(path)
        self.assertEqual([array.name for array in arrays], ["xas_TEY", "xas_FY"])
        first = arrays[0]
        self.assertEqual(first.dims, ("x",))
        np.testing.assert_array_equal(first["x"].values, [700.0, 701.0])
        self.assertEqual(first["x"].attrs, {"long_name": "Energy", "units": "eV"})
        self.assertEqual(first.attrs["long_name"], "TEY")
        record = first.attrs[TEXT_SPECTRUM_KEY]
        self.assertEqual((record["column"], record["x_column"]), ("TEY", "Energy"))
        self.assertEqual(record["columns"], ["Energy", "TEY", "FY"])
        self.assertEqual(Path(record["file"]).name, "xas.csv")
        single = load_text_spectra(self.file("only.txt", "1 2\n3 4\n"))
        self.assertEqual([array.name for array in single], ["only"])

    def test_a_lone_number_above_or_below_a_comma_file(self) -> None:
        # The number of points on top: 700.500,1600 was one number, 700500.16,
        # and the whole lines had a row more than the two columns.
        rows = ("700.500,1600", "701.000,1650", "701.500,950")
        for lines in (("3", *rows), (*rows, "0"), ("Fe L", "3", *rows)):
            with self.subTest(lines):
                self.assertEqual(self.numbers(*lines), [[700.5, 701.0, 701.5], [1600.0, 1650.0, 950.0]])
        self.assertEqual(self.numbers("2", "700,500.5", "701,612.25"), [[700.0, 701.0], [500.5, 612.25]])
        self.assertEqual(self.numbers("2", "123,456,789", "124,457,790"), [[123.0, 124.0], [456.0, 457.0], [789.0, 790.0]])
        self.assertEqual(self.numbers('"1.234,5"', '"950,0"'), [[0.0, 1.0], [1234.5, 950.0]])

    def names(self, *columns: str) -> list[str]:
        cells = "\t".join("1" for _column in columns)
        header = "\t".join(("Energy (eV)", *columns))
        path = self.file("Fe.txt", f"{header}\n700\t{cells}\n701\t{cells}\n")
        return [array.name for array in load_text_spectra(path)]

    def test_datasets_told_apart_by_the_columns_names(self) -> None:
        # µ+ and µ− were Fe_y and Fe_y_0, I+ and I- Fe_I and Fe_I_0.
        for plus, minus, name in (
            ("µ+", "µ-", "µ"), ("σ+", "σ\u2212", "σ"), ("I+", "I-", "I"), ("TEY (+)", "TEY (-)", "TEY"),
            ("I\u207a", "I\u207b", "I"),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.names(plus, minus), [f"Fe_{name}_plus", f"Fe_{name}_minus"])
        self.assertEqual(self.names("α-Fe2O3", "γ-Fe₂O₃"), ["Fe_α_Fe2O3", "Fe_γ_Fe2O3"])
        self.assertEqual(self.names("Ένταση", "Intensität"), ["Fe_Ένταση", "Fe_Intensität"])
        self.assertEqual(self.names("C-O", "C=O"), ["Fe_C-O", "Fe_C=O"])
        # As before where the names differ.
        self.assertEqual(self.names("I+", "norm", "I/I0"), ["Fe_I", "Fe_norm", "Fe_I_I0"])
        self.assertEqual(self.names("Fe2+", "Fe3+", "C-C"), ["Fe_Fe2", "Fe_Fe3", "Fe_C_C"])
        self.assertEqual(self.names("TEY", "TEY"), ["Fe_TEY", "Fe_TEY"])  # the Data Browser numbers them

    def test_elmitec_images_are_told_from_text(self) -> None:
        self.assertTrue(is_elmitec_dat(self.file("image.dat", b"UKSOFT2001" + b"\x00" * 200)))
        self.assertFalse(is_elmitec_dat(self.file("spectrum.dat", "700 1\n701 2\n")))


if __name__ == "__main__":
    unittest.main()
