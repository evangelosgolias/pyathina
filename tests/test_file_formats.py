"""The one list of the files athina reads (pyathina.file_formats): every
other list comes from it, and the manual's table too."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from pyathina import file_formats as ff


class FileFormatListTests(unittest.TestCase):
    def test_the_old_lists_come_from_it(self) -> None:
        from pyathina import browser_items, import_list, io

        self.assertEqual(io._SUPPORTED_STACK_EXTENSIONS, ff.STACK_SUFFIXES)
        self.assertEqual(io.HDF5_FILE_EXTENSIONS, ff.HDF5_SUFFIXES)
        self.assertEqual(io.PICTURE_FILE_EXTENSIONS, ff.PICTURE_SUFFIXES)
        self.assertEqual(io.MATCHABLE_IMAGE_SUFFIXES, ff.MATCHABLE_SUFFIXES)
        self.assertEqual(browser_items.IMPORTABLE_SUFFIXES, ff.IMPORTABLE_SUFFIXES)
        self.assertEqual(browser_items.BROWSABLE_SUFFIXES, ff.BROWSABLE_SUFFIXES)
        self.assertEqual(browser_items.BROWSE_ONLY_SUFFIXES, ff.BROWSE_ONLY_SUFFIXES)
        self.assertEqual(import_list.IMPORT_FILE_KINDS, ff.KIND_NAMES)

    def test_what_it_holds(self) -> None:
        # What athina read before the list, and NeXus, which the HDF import
        # profiles already took but the Import window did not show.
        before = {
            ".npy", ".h5", ".hdf5", ".hdf", ".ptyr", ".tif", ".tiff", ".dat",
            ".ibw", ".png", ".jpg", ".jpeg", ".gif", ".hdr",
        }
        spectra = {".txt", ".csv", ".tsv", ".asc", ".xas", ".xmu", ".nor", ".ref"}
        self.assertEqual(ff.STACK_SUFFIXES, before | {".nxs"})
        self.assertEqual(ff.SPECTRUM_FILE_SUFFIXES, spectra)
        self.assertEqual(ff.LOADABLE_SUFFIXES, before | {".nxs"} | spectra)
        self.assertEqual(ff.IMPORTABLE_SUFFIXES, before | {".nxs", ".pxp", ".h5xp"} | spectra)
        self.assertEqual(ff.BROWSE_ONLY_SUFFIXES, {".pxp", ".h5xp"})
        self.assertEqual(ff.HDF5_SUFFIXES, {".h5", ".hdf5", ".hdf", ".nxs", ".ptyr"})
        # Igor waves may be spectra: Load matching leaves them out.
        self.assertNotIn(".ibw", ff.MATCHABLE_SUFFIXES)
        self.assertEqual(ff.MATCHABLE_SUFFIXES, ff.STACK_SUFFIXES - {".ibw"})
        # File > Open Experiment: athina's own and Igor's experiments.
        self.assertEqual(ff.EXPERIMENT_SUFFIXES, {".h5", ".hdf5", ".pxp", ".h5xp"})
        self.assertEqual(ff.IGOR_EXPERIMENT_SUFFIXES, {".pxp", ".h5xp"})

    def test_every_listed_file_has_a_kind_and_a_pattern(self) -> None:
        for suffix in ff.IMPORTABLE_SUFFIXES:
            with self.subTest(suffix=suffix):
                self.assertTrue(ff.KIND_NAMES.get(suffix))
                self.assertIn(f"*{suffix}", ff.IMPORT_NAME_FILTERS)
                self.assertIn(f"*{suffix.upper()}", ff.IMPORT_NAME_FILTERS)
        self.assertEqual(ff.kind_name(".hdr"), "STXM scan")  # it had none
        self.assertEqual(ff.kind_name("DAT"), "Elmitec DAT")
        self.assertEqual(ff.kind_name(".h5"), "HDF5")  # not told apart by name
        self.assertEqual(ff.kind_name(".txt"), "Spectrum (text)")
        self.assertEqual(ff.kind_name(".dat"), "Elmitec DAT")  # by name; text .dat loads as spectra
        self.assertIsNone(ff.kind_name(".docx"))

    def test_dialog_filters_hold_every_extension(self) -> None:
        browse = ff.browse_dialog_filter(all_files="first")
        self.assertTrue(browse.startswith("All files (*);;Browsable files ("))
        for suffix in ff.BROWSABLE_SUFFIXES:
            self.assertIn(f"*{suffix}", browse.split(";;")[1])  # .ibw had been left out
        load = ff.import_dialog_filter()
        for suffix in ff.LOADABLE_SUFFIXES:
            self.assertIn(f"*{suffix}", load.split(";;")[0])
        self.assertTrue(load.endswith(";;All files (*)"))
        self.assertEqual(
            ff.spectrum_dialog_filter(),
            "Spectra (*.txt *.csv *.tsv *.asc *.xas *.xmu *.nor *.ref *.dat);;All files (*)",
        )
        self.assertEqual(ff.save_experiment_dialog_filter(), "athina experiment (*.h5 *.hdf5);;All files (*)")
        self.assertEqual(
            ff.open_experiment_dialog_filter(),
            "Experiments (*.h5 *.hdf5 *.pxp *.h5xp);;athina experiment (*.h5 *.hdf5);;"
            "Igor experiment (*.pxp *.h5xp);;All files (*)",
        )

    def test_the_import_note_texts(self) -> None:
        stxm = ff.format_for(".hdr")
        self.assertEqual(ff.brief(stxm), "STXM_Control scan or energy stack: the header with its .xim images")
        self.assertEqual(
            ff.how_opened(stxm, short=True),
            "Load, Load as stack; Load matching; a folder of them is one stack",
        )
        self.assertEqual(ff.brief(ff.format_for(".h5")), "2D to 4D datasets: the largest, or the one chosen")
        self.assertIs(ff.companion_of(".XIM"), stxm)
        self.assertIsNone(ff.companion_of(".docx"))

    def test_a_nexus_file_opens_as_hdf5(self) -> None:
        from pyathina.io import load_stack_auto

        values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan_0001.nxs"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("entry/data/data", data=values)
            stack = load_stack_auto(path)
        np.testing.assert_array_equal(np.asarray(stack.data), values)

    def test_the_manual_shows_the_table(self) -> None:
        lines = ff.manual_table_lines()
        text = "\n".join(lines)
        for file_format in ff.FORMATS:
            with self.subTest(format=file_format.name):
                self.assertIn(f"     - {file_format.name}", text)
                self.assertIn(ff.how_opened(file_format), text)
        page = Path(__file__).resolve().parents[1] / "docs" / "file_formats.rst"
        self.assertIn(".. athina-formats::", page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
