"""What a review of numpy's methods on waves, IPython in the console and
datasets by name in notebooks found (December 2026)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.experiment import Experiment
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import JupyterKernelController, ipython_available
from pyathina.wave_console import Wave, WaveConsole, WavesByName

STACK = np.random.default_rng(0).uniform(1.0, 2.0, (3, 4, 5))
COUNTS = np.random.default_rng(1).integers(100, 65535, (3, 4, 5)).astype(np.uint16)


def data(values) -> xr.DataArray:
    return xr.DataArray(
        np.array(values), dims=("z", "y", "x"),
        coords={"z": [700.0, 705.0, 710.0], "y": np.arange(4) * 0.05, "x": np.arange(5) * 0.05},
    )


def experiment() -> Experiment:
    made = Experiment()
    session = PyAthinaSession(made)
    session.add(data(STACK), name="w1")
    session.add(data(COUNTS), name="u16")
    return made


def values_of(made: Experiment, name: str) -> np.ndarray:
    return np.asarray(next(item for item in made.items() if item.name == name).full_stack.data)


class WavesAsArraysTests(unittest.TestCase):
    def test_nan_counts_for_nothing_in_argmax_as_in_max(self) -> None:
        values = STACK.copy()
        values[1, 2, 3] = np.nan
        w = Wave(data(values))
        self.assertEqual(w.argmax(), np.nanargmax(values))  # was 33, the NaN
        self.assertEqual(w.argmin(), np.nanargmin(values))
        self.assertEqual(np.argmax(w), np.nanargmax(values))
        np.testing.assert_allclose(np.asarray(w.cumsum(axis=0)), np.nancumsum(values, axis=0))

    def test_axes_by_number(self) -> None:
        w = Wave(data(STACK))
        for name in ("mean", "sum", "max", "min", "std", "var", "prod"):
            with self.subTest(name):
                np.testing.assert_allclose(np.asarray(getattr(w, name)(0)), getattr(STACK, name)(0))
                np.testing.assert_allclose(np.asarray(getattr(w, name)((1, 2))), getattr(STACK, name)((1, 2)))
        self.assertEqual(w[:1].squeeze(0).shape, (4, 5))
        np.testing.assert_allclose(np.asarray(w.cumsum(axis=(0, 1))), STACK.cumsum(0).cumsum(1))

    def test_the_layer_of_the_maximum_has_the_scale_of_the_image(self) -> None:
        w = Wave(data(STACK))
        for made in (w.argmax(axis=0), w.argmin(0), np.argmax(w, axis=0), w.argmax(axis=0, keepdims=True)):
            self.assertAlmostEqual(float(made.xr.coords["x"][1]), 0.05)
        np.testing.assert_array_equal(np.asarray(w.argmax(axis=-1)), STACK.argmax(axis=-1))
        self.assertEqual(w.argmax(axis=-1).dims, ("z", "y"))
        self.assertEqual(float(np.argsort(w, axis=0).xr.coords["z"][1]), 705.0)

    def test_the_largest_count_is_exact(self) -> None:
        largest = Wave(data(COUNTS)).max()
        self.assertEqual(largest**5, int(COUNTS.max()) ** 5)  # wrapped around
        self.assertEqual((repr(largest), json.dumps(largest)), (str(COUNTS.max()),) * 2)
        self.assertEqual(largest.astype(np.float64), float(COUNTS.max()))  # scikit-image asks for it

    def test_a_change_through_a_view_reaches_the_wave(self) -> None:
        for values in (STACK, COUNTS):
            for name, see in {
                "np.reshape": lambda w: np.reshape(w, (3, -1)), "reshape": lambda w: w.reshape(3, -1),
                "ravel": lambda w: w.ravel(), "np.swapaxes": lambda w: np.swapaxes(w, 0, 1), "T": lambda w: w.transpose(2, 1, 0),
            }.items():
                with self.subTest(name, dtype=str(values.dtype)):
                    w, array = Wave(data(values)), values.astype(np.float64)
                    see(w)[0] = 0.5
                    see(array)[0] = 0.5
                    np.testing.assert_allclose(np.asarray(w), array)
                    seen, seen_array = see(w), see(array)
                    seen -= 1.25
                    seen_array -= 1.25
                    np.testing.assert_allclose(np.asarray(w), array)

    def test_where_and_out(self) -> None:
        w, out = Wave(data(STACK)), np.zeros((4, 5))
        np.testing.assert_allclose(np.sum(w, where=STACK > 1.5), STACK[STACK > 1.5].sum())
        np.testing.assert_allclose(np.asarray(w.max(axis=0, initial=1.9)), STACK.max(axis=0, initial=1.9))
        np.sum(w, axis=0, out=out)
        np.testing.assert_allclose(out, STACK.sum(axis=0))

    def test_dot_by_the_names_of_the_axes(self) -> None:
        w = Wave(data(STACK))
        np.testing.assert_allclose(w.dot(w.xr), (STACK * STACK).sum())
        np.testing.assert_allclose(np.asarray(w[0].dot(STACK[1].T)), STACK[0] @ STACK[1].T)


@unittest.skipUnless(ipython_available(), "needs IPython")
class CellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from traitlets.config import Config

        from pyathina.ipython_shell import _Manager, _Stop

        self.experiment = experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.told: list = []
        dict.__setitem__(self.console.locals, "told", self.told)
        settings = Config()
        settings.HistoryManager.hist_file = ":memory:"
        manager = _Manager(config=settings)
        manager.console = self.console
        manager.start_kernel()
        self.addCleanup(_Stop(manager, manager.client()))
        self.shell = manager.kernel.shell

    def cell(self, *lines: str) -> None:
        self.shell.run_cell("\n".join(lines)).raise_error()

    def test_a_part_with_a_name_is_a_copy_on_the_next_line(self) -> None:
        background = STACK[0] / STACK[0].mean()
        for first in ((), ("%%time",)):
            with self.subTest(first):
                self.cell(*first, "_bg = w1[0]", "_bg /= _bg.mean()", "_all = np.asarray(w1)", "_all[1] = 0", "norm = w1 / _bg")
                np.testing.assert_allclose(values_of(self.experiment, "w1"), STACK)  # was divided too
                np.testing.assert_allclose(values_of(self.experiment, "norm"), STACK / background)

    def test_what_a_line_changed_is_there_for_the_next(self) -> None:
        self.cell("w1[0] = 0", "told.append(float(np.asarray(data['w1'])[0].max()))")
        self.cell("%%time", "w1[1] = 0", "told.append(float(np.asarray(data['w1'])[1].max()))")
        self.assertEqual(self.told, [0.0, 0.0])
        self.cell("Undo()")
        np.testing.assert_allclose(values_of(self.experiment, "w1")[1:], STACK[1:])  # one step a cell

    def test_undo_as_a_line_of_a_cell(self) -> None:
        self.cell("w1 = w1 * 2")
        self.cell("w1 += 1", "a = w1 * 1", "Undo()")
        np.testing.assert_allclose(values_of(self.experiment, "w1"), STACK * 2)  # took both back
        self.cell("Undo()")
        np.testing.assert_allclose(values_of(self.experiment, "w1"), STACK)

    def test_pythons_own_print_and_bin(self) -> None:
        self.cell("import io", "_said = io.StringIO()", "print('a', 'b', sep='|', end='.', file=_said)", "told.append(_said.getvalue())")
        self.cell("told.append(bin(5))", "told.append(bin(w1, 1).shape)")
        self.assertEqual(self.told, ["a|b.", "0b101", (3, 4, 5)])


class NotebookNamesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = PyAthinaSession(experiment())
        self.names = WavesByName(WaveConsole(self.session))

    def cell(self, text: str) -> None:
        self.names.end_cell()  # as before and after every cell
        exec(text, self.names)
        self.names.end_cell()

    def test_pythons_names_come_first(self) -> None:
        self.session.add(data(STACK), name="Sum")
        self.names["told"] = told = []
        self.cell("told.append((sum([1, 2]), bin(5), print, w1.shape))")
        self.assertEqual(told, [(3, "0b101", print, (3, 4, 5))])

    def test_a_change_in_place_lasts(self) -> None:
        self.names["told"] = told = []
        self.cell("w1[0] = 0; told.append(float(w1[0].max()))")
        self.cell("told.append(float(w1[0].max())); u16.max()")
        self.assertEqual(told, [0.0, 0.0])  # the next cell had the old values
        np.testing.assert_allclose(values_of(self.session.experiment, "w1"), STACK)  # athina's stays
        self.assertNotIn("u16", self.names)  # only read: it follows athina

    def test_undo_takes_back_a_cell(self) -> None:
        self.cell("Duplicate(w1, 'a'); KillWaves('u16')")
        self.cell("Make('b', 5)")
        self.cell("Undo()")
        self.assertEqual({item.name for item in self.session.experiment.items()}, {"w1", "a"})
        self.cell("Undo()")
        self.assertEqual({item.name for item in self.session.experiment.items()}, {"w1", "u16"})

    def test_undo_brings_nothing_into_another_experiment(self) -> None:
        self.cell("KillWaves('u16')")
        self.session.experiment = Experiment()
        self.cell("Undo()")
        self.assertEqual(self.session.experiment.items(), [])

    @unittest.skipUnless(JupyterKernelController.available() and ipython_available(), "needs ipykernel")
    def test_an_existing_notebook(self) -> None:
        """Through the kernel: print, display, cat and cp as with 1.51.2."""
        from jupyter_client import BlockingKernelClient

        controller = JupyterKernelController(self.session)
        self.addCleanup(controller.stop)
        folders = ("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
            patch.dict(os.environ, {folder: directory for folder in folders}),
        ):
            client = BlockingKernelClient(connection_file=str(controller.start()))
            client.load_connection_file()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=20)
                for cell in (
                    "print('a', end='|', flush=True)", "display(3)", "from IPython.display import HTML; display(HTML('x'))",
                    "assert bin(5) == '0b101'", "pwd", "cd .", "%who", "load_ext autoreload",
                    "import sys\nrun = get_ipython().prefilter_manager.prefilter_lines\nassert run('cat a') != 'cat a' or sys.platform == 'win32'",
                    "assert run('cp a b') != 'cp a b' or sys.platform == 'win32'", "ls()", "assert w1.shape == (3, 4, 5)",
                ):
                    reply = client.execute_interactive(cell, timeout=20, output_hook=lambda _message: None)
                    with self.subTest(cell):
                        self.assertEqual(reply["content"]["status"], "ok", reply["content"].get("evalue"))
            finally:
                client.stop_channels()
            self.assertTrue(controller.stop())


if __name__ == "__main__":
    unittest.main()
