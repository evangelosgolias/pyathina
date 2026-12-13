from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pyathina.io import (
    filename_pattern_regex,
    find_files_matching,
    stack_name_from_pattern,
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
            ("*.dat", "Beamtime_2026"),
            ("[ab]*", "Beamtime_2026"),
        ):
            self.assertEqual(
                stack_name_from_pattern(pattern, "Beamtime_2026"), expected
            )


if __name__ == "__main__":
    unittest.main()
