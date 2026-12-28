from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unicodedata import normalize

import numpy as np
import tifffile

from pyathina.io import (
    filename_pattern_regex,
    find_files_matching,
    load_stacks_from_files,
    stack_name_from_pattern,
    with_files_read_along,
)


class FilenamePatternTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for name in (
            "Img-0042-001.dat",
            "img-0042-010.dat",
            "img-0042-002.DAT",
            "img-0043-001.dat",
            "notes-0042-.txt",
            "sub/img-0042-003.dat",
        ):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"x")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def names(self, paths) -> list[str]:
        return [path.relative_to(self.root).as_posix() for path in paths]

    def test_wildcards_case_and_natural_order(self) -> None:
        self.assertEqual(
            self.names(find_files_matching(self.root, "*-0042-*")),
            ["Img-0042-001.dat", "img-0042-002.DAT", "img-0042-010.dat"],
        )
        self.assertEqual(
            self.names(find_files_matching(self.root, "img-004?-001.dat")),
            ["Img-0042-001.dat", "img-0043-001.dat"],
        )
        # Without wildcards: names that contain the text. Only image files.
        self.assertEqual(
            self.names(find_files_matching(self.root, "0042")),
            ["Img-0042-001.dat", "img-0042-002.DAT", "img-0042-010.dat"],
        )

    def test_images_of_a_series_of_energies_or_voltages(self) -> None:
        for name, values in (("Fe {} eV.tif", (700, 700.25, 700.5, 700.75, 701)), ("Co SV={}.tif", (-2, -1, 0, 1))):
            paths = [self.root / name.format(value) for value in reversed(values)]
            for path, value in zip(paths, reversed(values)):
                tifffile.imwrite(path, np.full((4, 4), value, np.float32))
            for files in (paths, find_files_matching(self.root, name.format("*"))):
                stack = load_stacks_from_files(files)
                self.assertEqual(np.asarray(stack.data)[:, 0, 0].tolist(), list(values))

    def test_subfolders_come_after_the_folder_itself(self) -> None:
        self.assertEqual(
            self.names(
                find_files_matching(self.root, "*-0042-*", include_subfolders=True)
            ),
            [
                "Img-0042-001.dat",
                "img-0042-002.DAT",
                "img-0042-010.dat",
                "sub/img-0042-003.dat",
            ],
        )

    def test_folder_names_with_a_superscript(self) -> None:
        # "²" is a digit, but no number for int().
        for name in ("10²/img-0042-004.dat", "9/img-0042-005.dat"):
            path = self.root / name
            path.parent.mkdir()
            path.write_bytes(b"x")
        self.assertEqual(
            self.names(find_files_matching(self.root, "*-0042-00[45]*", include_subfolders=True)),
            ["9/img-0042-005.dat", "10²/img-0042-004.dat"],
        )

    def test_pictures_beside_data_files_are_left_out(self) -> None:
        # A PNG beside a DAT file is mostly a snapshot of it; pictures
        # alone are loaded.
        for name in ("img-0042-001.png", "shot-0050-001.png", "shot-0050-002.JPG"):
            (self.root / name).write_bytes(b"x")
        self.assertEqual(
            self.names(find_files_matching(self.root, "*-0042-*")),
            ["Img-0042-001.dat", "img-0042-002.DAT", "img-0042-010.dat"],
        )
        self.assertEqual(
            self.names(find_files_matching(self.root, "*-0042-*.png")),
            ["img-0042-001.png"],
        )
        self.assertEqual(
            self.names(find_files_matching(self.root, "shot-0050")),
            ["shot-0050-001.png", "shot-0050-002.JPG"],
        )

    def test_accents_stored_as_a_letter_and_an_accent(self) -> None:
        # So the Mac's own programs store ö: files renamed there were left
        # out of the stack, and would have come before the others.
        for number in range(6):
            name = f"prov_ö_{number}.dat"
            (self.root / (normalize("NFD", name) if number > 2 else name)).write_bytes(b"x")
        for pattern in ("prov_ö_*", normalize("NFD", "prov_ö_*"), "PROV_Ö"):
            with self.subTest(pattern=ascii(pattern)):
                found = find_files_matching(self.root, pattern)
                self.assertEqual(
                    [normalize("NFC", path.name) for path in found],
                    [f"prov_ö_{number}.dat" for number in range(6)],
                )
                self.assertTrue(all(path.is_file() for path in found))  # names as stored
        header, image = self.root / "å.hdr", self.root / normalize("NFD", "å_a000.xim")
        for path in (header, image):
            path.write_bytes(b"x")
        along = with_files_read_along([header])
        self.assertEqual([normalize("NFC", path.name) for path in along], ["å.hdr", "å_a000.xim"])

    def test_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "Enter a filename pattern"):
            filename_pattern_regex("  ")
        with self.assertRaisesRegex(ValueError, "Not a folder"):
            find_files_matching(self.root / "missing", "*")

    def test_dataset_name_from_the_pattern(self) -> None:
        for pattern, expected in (
            ("*-0042-*", "w0042"),
            ("*-0042-*.dat", "w0042"),
            ("Ni_L3_*", "Ni_L3"),
            ("scan_??.tif", "scan"),
            ("prov_ö_*", "prov_ö"),  # as "prov_å_*", it was "prov"
            (normalize("NFD", "prov_ö_*"), "prov_ö"),
            ("*-Fe₂O₃-*", "Fe2O3"),
            ("*.dat", "Beamtime_2026"),
            ("[ab]*", "Beamtime_2026"),
        ):
            self.assertEqual(
                stack_name_from_pattern(pattern, "Beamtime_2026"), expected
            )


if __name__ == "__main__":
    unittest.main()
