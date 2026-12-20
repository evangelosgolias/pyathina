"""Files in and out: what the hunt of 19 December 2026 found."""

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
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import export_dialogs
from pyathina.experiment import Experiment
from pyathina.image_export import export_image_item
from pyathina.io import load_stack_auto
from pyathina.models import ImageStack
from pyathina.text_spectra import read_text_spectra


class TextSpectraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())

    def write(self, name: str, text: str, encoding: str = "utf-8") -> Path:
        path = self.folder / name
        path.write_text(text, encoding=encoding)
        return path

    def test_an_empty_spreadsheet_row_does_not_cut_the_spectrum(self) -> None:
        # Excel writes an empty row as ";;": the run ended there and the
        # shorter part was lost, with the column names when it came first.
        energies = np.arange(700.0, 721.0)
        for separator in (";", ",", "\t"):
            rows = [separator.join(("Energy (eV)", "TEY", "FY"))]
            for index, energy in enumerate(energies):
                if index == 3:
                    rows.append(separator * 2)
                rows.append(separator.join(f"{value:g}" for value in (energy, 2.0 * energy, 3.0 * energy)))
            spectra = read_text_spectra(self.write("s.csv", "\n".join(rows) + "\n"))
            with self.subTest(separator=separator):
                np.testing.assert_array_equal(spectra.x, energies)
                self.assertEqual((spectra.x_name, spectra.x_units), ("Energy", "eV"))
                np.testing.assert_array_equal(spectra.columns[1][2], 3.0 * energies)

    def test_utf16_is_text(self) -> None:
        text = "Energy (eV)\tI\n" + "".join(f"{700 + i}\t{i * 1.5}\n" for i in range(5))
        for encoding in ("utf-16", "utf-16-le"):
            path = self.write("s.txt", text, encoding="utf-16")  # with its mark, as Excel writes it
            spectra = read_text_spectra(path)
            np.testing.assert_array_equal(spectra.x, 700.0 + np.arange(5))
            np.testing.assert_array_equal(spectra.columns[0][2], 1.5 * np.arange(5))


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_csv_is_added_to_the_whole_name_and_asks_before_replacing(self) -> None:
        folder = Path(tempfile.mkdtemp())
        # "Co_778.9eV" was cut at its last dot: Co_778.csv, replaced unasked.
        self.assertEqual(export_dialogs.csv_destination(None, folder / "Co_778.9eV"), folder / "Co_778.9eV.csv")
        self.assertEqual(export_dialogs.csv_destination(None, folder / "table.CSV"), folder / "table.CSV")
        (folder / "Co_778.9eV.csv").write_text("old")
        with patch.object(export_dialogs, "ask_replace_file", return_value=False) as asked:
            self.assertIsNone(export_dialogs.csv_destination(None, folder / "Co_778.9eV"))
        asked.assert_called_once()
        with patch.object(export_dialogs, "ask_replace_file", return_value=True):
            self.assertEqual(export_dialogs.csv_destination(None, folder / "Co_778.9eV"), folder / "Co_778.9eV.csv")

    def test_a_4d_export_with_one_layer_in_each_chunk_loads_as_4d(self) -> None:
        folder = Path(tempfile.mkdtemp())
        for shape in ((5, 1, 4, 6), (5, 2, 4, 6), (3, 4, 6)):  # (one chunk is a 3D dataset in athina)
            values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            item = Experiment().add_stack(ImageStack(values, name="series"), name="series")
            path = folder / f"series_{'_'.join(map(str, shape))}.tiff"
            export_image_item(item, path, format_name="TIFF", scope="stack")
            back = load_stack_auto(path)
            with self.subTest(shape=shape):
                self.assertEqual(tuple(back.data.shape) if len(shape) == 4 else tuple(back.data.shape), shape)
                np.testing.assert_array_equal(np.asarray(back.data), values)


class RandomUseTests(unittest.TestCase):
    """What 60 runs of random use ran into."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_gradient_switched_to_hsv_has_a_colour_map(self) -> None:
        import pyqtgraph as pg

        from pyathina.colormaps import gradient_colormap

        gradient = pg.GradientEditorItem()
        gradient.loadPreset("thermal")
        plain = gradient_colormap(gradient)
        np.testing.assert_array_equal(plain.getLookupTable(nPts=16), gradient.colorMap().getLookupTable(nPts=16))
        gradient.setColorMode("hsv")  # its right-click menu; colorMap() raises then
        with self.assertRaises(NotImplementedError):
            gradient.colorMap()
        colours = gradient_colormap(gradient).getLookupTable(nPts=256)
        np.testing.assert_allclose(colours[:, :3], gradient.getLookupTable(256, alpha=False), atol=1)

    def test_a_long_wave_counts_its_scaling(self) -> None:
        from pyathina import igor_runtime

        with patch.object(igor_runtime, "physical_memory", return_value=16 * 2**30):
            igor_runtime.check_wave_size(2e9, 1)  # 2 GB of bytes
            igor_runtime.check_wave_size(1000 * 1000 * 2000, 1, along=4000)
            # ...in one row: 32 GB more for the positions along it.
            with self.assertRaises(igor_runtime.IgorError):
                igor_runtime.check_wave_size(2e9, 1, along=2e9)

    def test_insert_points_and_redimension_count_the_scaling_too(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from pyathina import igor_runtime
        from pyathina.scripting import PyAthinaSession
        from pyathina.wave_console import WaveConsole

        experiment = Experiment()
        console = WaveConsole(PyAthinaSession(experiment), mode="igor")
        stream = io.StringIO()
        with patch.object(igor_runtime, "physical_memory", return_value=32 * 2**30), redirect_stdout(stream), redirect_stderr(stream):
            console.push("Make/B/N=4 w = p")
            console.push("InsertPoints 0, 1e9, w")  # 1 GB of bytes: 8 GB while made, 16 GB of positions
            console.push("Redimension/N=1.5e9 w")  # 1.5 GB of bytes, 24 GB of positions
        self.assertEqual(stream.getvalue().count("does not fit in memory"), 2, stream.getvalue())
        self.assertEqual(next(i for i in experiment.items() if i.name == "w").profile.size, 4)

    def test_particle_analysis_paints_a_layer_without_values(self) -> None:
        from pyathina.particle_analysis import ParticleAnalysisWindow
        from tests.qt_cleanup import dispose

        image = np.zeros((32, 32))
        image[8:14, 8:14] = 1.0
        stack = ImageStack(np.stack([image, np.full_like(image, np.nan)]), name="layers")
        window = ParticleAnalysisWindow("layers", stack)
        self.addCleanup(dispose, window)
        with patch.object(QMessageBox, "warning"):  # no finite pixel to threshold
            window._layer_changed(1)
        self.assertTrue(np.all(np.isfinite(window.image_item.levels)))
        window.image_item.render()  # "levels argument is required for float input types"


if __name__ == "__main__":
    unittest.main()
