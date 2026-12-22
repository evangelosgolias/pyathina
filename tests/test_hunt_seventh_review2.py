"""Second review of the seventh hunt's fixes (22 December 2026): each test
failed on the fixes alone."""

from __future__ import annotations

import importlib.util
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.complex_data import install_cast_guard
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole

install_cast_guard()  # as the app does


# It writes the Igor files of a few tests; athina does not need it.
needs_igorwriter = unittest.skipUnless(
    importlib.util.find_spec("igorwriter"), "igorwriter is not installed"
)


class ConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment, changed=lambda item: None), mode="python")

    def run_lines(self, *lines: str) -> str:
        said = StringIO()
        with redirect_stdout(said), redirect_stderr(said):
            for line in lines:
                self.console.push(line)
        return said.getvalue()

    def values(self, name: str) -> np.ndarray:
        item = next(item for item in self.experiment.items() if item.name == name)
        return np.asarray(item.full_stack.data if item.full_stack is not None else item.profile)

    def test_a_product_of_comparisons_still_picks_points(self) -> None:
        # Made numbers, (p > 20) * (p < 90) took points 0 and 1 of p.
        profile = xr.DataArray(np.arange(10.0) * 10, dims=("x",), coords={"x": np.arange(10.0)})
        self.experiment.add_profile(profile, name="p", kind="profile")
        said = self.run_lines("print(mean(p[(p > 20) * (p < 90)]))", "q = p * 1", "q[(p > 20) * (p < 90)] = -1")
        self.assertEqual(said.split(), ["55.0"], said)
        np.testing.assert_array_equal(self.values("q"), [0, 10, 20, -1, -1, -1, -1, -1, -1, 90])

    def test_a_reduction_with_where_and_out(self) -> None:
        profile = xr.DataArray(np.arange(10.0) * 10, dims=("x",), coords={"x": np.arange(10.0)})
        self.experiment.add_profile(profile, name="p", kind="profile")
        said = self.run_lines("a = np.zeros(())", "_ = np.add.reduce(p, out=a, where=np.asarray(p) > 40)", "print(float(a))")
        self.assertEqual(said.split(), ["350.0"], said)

    def test_a_folder_path_before_a_name_with_a_colon(self) -> None:
        # root:sub:a gave root's "sub:a" instead of sub's a.
        sub = self.experiment.create_folder("sub")
        self.experiment.add_stack(ImageStack(np.full((1, 2, 2), 5.0), name="sub:a"), name="sub:a")
        self.experiment.add_stack(ImageStack(np.full((1, 2, 2), 2.0), name="a"), name="a", parent_id=sub.folder_id)
        self.assertEqual(self.run_lines("print(W('root:sub:a')[0, 0, 0])").split(), ["2.0"])


class AddTests(unittest.TestCase):
    def test_a_layer_with_a_label_is_added(self) -> None:
        # s.sel(z="cp") of an xarray with labelled layers: refused since the
        # layer's z went back as a number.
        session = PyAthinaSession(Experiment(), changed=lambda item: None)
        stack = xr.DataArray(np.ones((2, 3, 4)), dims=("z", "y", "x"), coords={"z": ["cp", "cm"]})
        item = session.add(stack.sel(z="cp"), name="cp")
        self.assertEqual(item.full_stack.data.shape, (1, 3, 4))


class PackagesTests(unittest.TestCase):
    @needs_igorwriter
    def test_text_waves_of_packages_are_not_counted_when_it_is_left_out(self) -> None:
        import igorwriter

        from pyathina.igor_io import load_pxp_experiment, skipped_waves_summary

        folder = Path(tempfile.mkdtemp())

        def record(kind: int, body: bytes) -> bytes:
            return struct.pack("<HHi", kind, 0, len(body)) + body

        def wave(name: str, values) -> bytes:
            path = folder / f"{name}.ibw"
            igorwriter.IgorWave(values, name=name).save(str(path))
            return record(3, path.read_bytes())

        data = (
            wave("img", np.ones((3, 4), np.float32))
            + record(9, b"Packages".ljust(32, b"\0"))
            + wave("names", np.array(["a", "b"]))
            + record(10, b"")
        )
        path = folder / "packages.pxp"
        path.write_bytes(data)
        self.assertEqual(skipped_waves_summary(load_pxp_experiment(path, skip_packages=True)), "")
        self.assertEqual(skipped_waves_summary(load_pxp_experiment(path)), "not imported: 1 text wave")


if __name__ == "__main__":
    unittest.main()
