"""What a second review of the console's cells, waves and notebook names found
(December 2026)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.experiment import Experiment
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import ipython_available
from pyathina.wave_console import Wave, WaveConsole, WavesByName

STACK = np.random.default_rng(0).uniform(1.0, 2.0, (3, 4, 5))


def experiment() -> Experiment:
    made = Experiment()
    PyAthinaSession(made).add(
        xr.DataArray(STACK.copy(), dims=("z", "y", "x"), coords={"z": [700.0, 705.0, 710.0]}), name="w1"
    )
    return made


def values_of(made: Experiment, name: str) -> np.ndarray:
    return np.asarray(next(item for item in made.items() if item.name == name).full_stack.data)


@unittest.skipUnless(ipython_available(), "needs IPython")
class TimedCellInACellTests(unittest.TestCase):
    def test_capture_above_time_gives_the_numbers_of_the_cell(self) -> None:
        from traitlets.config import Config

        from pyathina.ipython_shell import _Manager, _Stop

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        lines = "_bg = w1[0]\n_bg /= _bg.mean()\nnorm = w1 / _bg"
        for cell in (f"%%capture\n%%time\n{lines}", f"get_ipython().run_cell({'%%time' + chr(10) + lines!r})"):
            with self.subTest(cell):
                made = experiment()
                settings = Config()
                settings.HistoryManager.hist_file = ":memory:"
                manager = _Manager(config=settings)
                manager.console = WaveConsole(PyAthinaSession(made))
                manager.start_kernel()
                self.addCleanup(_Stop(manager, manager.client()))
                manager.kernel.shell.run_cell(cell).raise_error()
                np.testing.assert_allclose(values_of(made, "w1"), STACK)  # was divided too
                np.testing.assert_allclose(values_of(made, "norm"), STACK / (STACK[0] / STACK[0].mean()))


class NotebookNamesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = PyAthinaSession(experiment())
        self.console = WaveConsole(self.session)
        self.names = WavesByName(self.console)
        self.names["told"] = self.told = []

    def cell(self, text: str) -> None:
        self.names.end_cell()
        exec(text, self.names)
        self.names.end_cell()

    def test_a_dataset_replaced_while_a_cell_reads_it(self) -> None:
        """athina's windows have a thread of their own: they replaced w1 after
        the cell had its copy, and the old values were the notebook's for good."""
        find, session = self.console._wave_for, self.session

        def slowly(item):
            wave = find(item)
            session.replace(item, STACK + 10)
            return wave

        self.console._wave_for = slowly
        self.cell("told.append(float(w1.min()))")
        self.console._wave_for = find
        self.cell("told.append(float(w1.min()))")
        np.testing.assert_allclose(self.told, [STACK.min(), STACK.min() + 10])
        self.assertNotIn("w1", self.names)

    def test_axes_and_notes_changed_in_place_last_too(self) -> None:
        self.cell("w1.xr.coords['z'] = w1.xr.coords['z'] + 0.5; w1.attrs['sample'] = 'A'")
        self.cell("told.append((float(w1.coords['z'][0]), w1.attrs['sample']))")
        self.assertEqual(self.told, [(700.5, "A")])  # 700 and no sample, without a word

    def test_a_change_after_a_command_wrote_the_dataset_lasts(self) -> None:
        self.cell("told.append(w1.shape); Duplicate(w1 * 2, 'w1'); w1[0] = 0")
        self.cell("told.append(float(w1[0].max()))")
        self.assertEqual(self.told[1], 0.0)


class ReductionIntoAnArrayTests(unittest.TestCase):
    def test_out_of_another_size_or_kind_is_refused(self) -> None:
        wave = Wave(xr.DataArray(STACK.copy(), dims=("z", "y", "x")))
        for out in (np.zeros((3, 4, 5)), np.zeros((4, 5), dtype=int), Wave(xr.DataArray(np.zeros((3, 4, 5))))):
            with self.subTest(str(np.shape(out))), self.assertRaises((ValueError, TypeError)):
                np.sum(wave, axis=0, out=out)
            self.assertFalse(np.asarray(out).any())  # was the sum three times, or cut to whole numbers
        counts = Wave(xr.DataArray((STACK * 100).astype(np.uint16), dims=("z", "y", "x")))
        total = np.zeros((4, 5), dtype=int)
        np.sum(counts, axis=0, out=total)
        np.testing.assert_array_equal(total, (STACK * 100).astype(np.uint16).sum(axis=0))


class TransposedWaveTests(unittest.TestCase):
    def test_a_change_of_the_transposed_wave_is_one_of_the_wave(self) -> None:
        for dtype in (np.float64, np.uint16):
            with self.subTest(dtype.__name__):
                counts = (STACK * 100).astype(dtype)
                wave, array = Wave(xr.DataArray(counts.copy(), dims=("z", "y", "x"))), counts.astype(np.float64)
                for one in (wave, array):
                    turned = one.T
                    turned *= 1.5  # was lost without a word; with transpose() it was not
                    one[0].T[1] = 0.5
                np.testing.assert_allclose(np.asarray(wave), array)
                self.assertEqual(wave.T.dims, ("x", "y", "z"))


if __name__ == "__main__":
    unittest.main()
