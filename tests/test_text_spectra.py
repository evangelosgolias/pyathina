"""Spectra in text files (pyathina.text_spectra): the numbers read are the
numbers written, in columns, with names and units from the file alone."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyathina.text_spectra import (
    TEXT_SPECTRUM_KEY,
    is_elmitec_dat,
    load_text_spectra,
    read_text_spectra,
)


class TextSpectraTests(unittest.TestCase):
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

    def test_one_column_is_over_its_point_numbers(self) -> None:
        spectra = read_text_spectra(self.file("i0.txt", "1.0\n2.0\n4.0\n"))
        self.assertTrue(spectra.x_is_index)
        np.testing.assert_array_equal(spectra.x, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(spectra.columns[0][2], [1.0, 2.0, 4.0])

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

    def test_files_without_spectra(self) -> None:
        with self.assertRaisesRegex(ValueError, "holds no spectrum"):
            read_text_spectra(self.file("notes.txt", "Beamtime notes\nall fine\n"))
        with self.assertRaisesRegex(ValueError, "holds no spectrum"):
            read_text_spectra(self.file("one_row.txt", "x y\n1 2\n"))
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

    def test_elmitec_images_are_told_from_text(self) -> None:
        self.assertTrue(is_elmitec_dat(self.file("image.dat", b"UKSOFT2001" + b"\x00" * 200)))
        self.assertFalse(is_elmitec_dat(self.file("spectrum.dat", "700 1\n701 2\n")))


if __name__ == "__main__":
    unittest.main()
