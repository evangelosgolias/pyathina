"""The console's Load, Drift, Normalise … (pyathina.console_steps): the same
numbers as the buttons, on frames with a known drift."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QInputDialog
from scipy.ndimage import gaussian_filter, shift as moved

from pyathina import console_steps, drift
from pyathina.experiment import Experiment
from pyathina.hdf5_profile_guess import guess_import_profile
from pyathina.image_export import export_image_item
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    apply_image_filter,
    average_stack,
    rearrange_layers,
    remove_background_by_flattening,
)
from pyathina.models import ImageStack
from pyathina.processing import apply_shift, available_worker_count
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests import nexus_files
from tests.main_window_case import MainWindowTestCase

SHIFTS = np.array([(0.0, 0.0), (1.5, -2.25), (3.0, 1.0), (-2.0, 4.5), (5.25, -3.0)])


def frames(shifts=SHIFTS, size: int = 128, seed: int = 4) -> np.ndarray:
    """A pattern of blobs, moved by ``shifts`` (dy, dx) and measured with noise."""
    rng = np.random.default_rng(seed)
    pattern = gaussian_filter(rng.normal(size=(size + 40, size + 40)), 3.0) * 400 + 1000
    layers = [moved(pattern, one, order=3, mode="nearest")[20:-20, 20:-20] for one in shifts]
    return (np.stack(layers) + rng.normal(0, 4, (len(shifts), size, size))).astype(np.float32)


def stack_of(values, name: str, z=None, z_units: str = "index") -> ImageStack:
    values = np.asarray(values)
    z = np.arange(values.shape[0], dtype=float) if z is None else np.asarray(z, dtype=float)
    rows, columns = values.shape[1:]
    return ImageStack.from_xarray(xr.DataArray(
        values, dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(z, dims=("z",), attrs={"long_name": "energy", "units": z_units}),
            "y": xr.DataArray(np.arange(rows) * 0.05, dims=("y",), attrs={"long_name": "y", "units": "µm"}),
            "x": xr.DataArray(np.arange(columns) * 0.05, dims=("x",), attrs={"long_name": "x", "units": "µm"}),
        },
    ), name=name)


class _Console:
    """A console on an experiment of its own, without windows."""

    def setUp(self) -> None:
        super().setUp()
        self.experiment = Experiment()
        self.session = PyAthinaSession(self.experiment)
        self.console = WaveConsole(self.session)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(os.path.realpath(folder.name))

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue().strip()

    def data(self, name: str) -> np.ndarray:
        item = self.console.find_wave(name)
        self.assertIsNotNone(item, name)
        return np.asarray(item.full_stack.data if item.full_stack is not None else item.profile.values)

    def tiff(self, values, name: str) -> Path:
        path = self.folder / name
        item = Experiment().add_stack(stack_of(values, Path(name).stem))
        export_image_item(item, path, format_name="TIFF", scope="stack")
        return path


class LoadTests(_Console, unittest.TestCase):
    def test_a_stack_with_its_axes_and_its_file(self) -> None:
        values = frames()
        path = self.tiff(values, "w034.tif")
        self.assertEqual(self.line(f"w = Load({str(path)!r})"), "")
        np.testing.assert_array_equal(self.data("w"), values)
        item = self.console.find_wave("w")
        self.assertEqual(item.full_stack.axis_units("x"), "µm")
        self.assertAlmostEqual(float(item.full_stack.x_coords[-1]), 127 * 0.05)
        record = item.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["parameters"]["files"], [str(path)])
        # An export refuses to write over it, and so does File > Export.
        self.assertIn("were loaded from it", self.line(f"Export(w, {str(path)!r}, overwrite=True)"))
        from pyathina.source_files import source_data_paths

        self.assertIn(path.resolve(), {one.resolve() for one in source_data_paths(self.experiment)})

    def test_several_files_a_pattern_and_a_list_are_one_stack(self) -> None:
        values = frames()
        paths = [self.tiff(values[k : k + 1], f"run_{k}.tif") for k in (0, 1, 2)]
        paths.append(self.tiff(values[3:4], "run_10.tif"))  # after 2, not after 1
        self.tiff(values[4:5], "other.tif")
        self.line(f"a = Load({str(self.folder / 'run_*.tif')!r})")
        np.testing.assert_array_equal(self.data("a"), values[:4])
        # A list is a list: plus, minus stay in the order they are typed.
        self.line(f"b = Load({[str(path) for path in reversed(paths)]!r})")
        np.testing.assert_array_equal(self.data("b"), values[:4][::-1])
        step = self.console.find_wave("b").full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(step["parameters"]["files"], [str(path) for path in reversed(paths)])
        # A file that is named twice is read once.
        self.line(f"c = Load([{str(paths[1])!r}, {str(self.folder / 'run_*.tif')!r}])")
        np.testing.assert_array_equal(self.data("c"), values[[1, 0, 2, 3]])

    def test_what_cannot_be_loaded_is_told_in_a_line(self) -> None:
        none = self.folder / "none.tif"
        self.assertIn(f"There is no file {none}", self.line(f"Load({str(none)!r})").splitlines()[-1])
        pattern = str(self.folder / "x*.tif")
        self.assertIn("fits x*.tif", self.line(f"Load({pattern!r})").splitlines()[-1])
        self.assertIn('Load("', self.line(f"Load({str(self.folder)!r})").splitlines()[-1])  # a pattern helps
        bad = self.folder / "bad.tif"
        bad.write_bytes(b"no picture")
        said = self.line(f"Load({str(bad)!r})")
        self.assertIn("bad.tif", said.splitlines()[-1])
        self.assertLess(len(said.splitlines()), 8)  # not the way through athina's code
        self.assertEqual(self.experiment.items(), [])

    def test_a_spectrum_and_a_file_with_several(self) -> None:
        path = self.folder / "scan.txt"
        path.write_text("energy (eV)\tTEY\tI0\n" + "".join(f"{700 + k}\t{k * 2}\t{k * 3}\n" for k in range(6)))
        self.assertIn('"', self.line(f"Load({str(path)!r})").splitlines()[-1])  # which are there
        self.line(f"tey = Load({str(path)!r}, 'TEY')")
        self.line(f"i0 = Load({str(path)!r}, 1)")
        np.testing.assert_array_equal(self.data("tey"), np.arange(6) * 2)
        np.testing.assert_array_equal(self.data("i0"), np.arange(6) * 3)
        np.testing.assert_array_equal(self.console.find_wave("tey").profile.coords["x"].values, np.arange(700, 706))

    def test_an_hdf5_file_with_two_images_says_which_it_read(self) -> None:
        path = self.folder / "two.h5"
        first, second = frames()[:2]
        with h5py.File(path, "w") as h5:
            h5["entry/detector/data"] = np.stack([first, second])
            h5["entry/other/picture"] = second[None]
        said = self.line(f"w = Load({str(path)!r})")
        self.assertIn("entry/other/picture", said)
        np.testing.assert_array_equal(self.data("w"), np.stack([first, second]))
        self.line(f"p = Load({str(path)!r}, 'picture')")
        np.testing.assert_array_equal(self.data("p")[0], second)
        self.assertIn("say which", self.line(f"Load({str(path)!r}, 'nothing')").splitlines()[-1])

    def test_a_part_is_read_with_the_import_profile_in_use(self) -> None:
        paths = [self.folder / f"scan_{number}.nxs" for number in range(2)]
        for path in paths:
            nexus_files.nxmpes_arpes(path)
        profile = guess_import_profile(paths[0])
        self.session.import_profile = lambda: profile
        self.line(f"whole = Load({str(paths[0])!r})")
        self.line(f"part = Load({str(paths[0])!r}, 'data/data')")
        self.line(f"both = Load({[str(path) for path in paths]!r}, 'data/data')")
        self.assertEqual(self.data("part").shape, (5, 7, 13))
        np.testing.assert_array_equal(self.data("part"), self.data("whole"))
        np.testing.assert_array_equal(self.data("both")[:5], self.data("part"))
        axes = [self.console.find_wave(name).full_stack.data_array.coords["x"] for name in ("part", "whole")]
        np.testing.assert_array_equal(*(axis.values for axis in axes))
        self.assertEqual(axes[0].attrs["units"], "eV")
        # Without one the layers are the energies.
        self.session.import_profile = lambda: None
        said = self.line(f"turned = Load({str(paths[0])!r}, 'data/data')")
        self.assertEqual(self.data("turned").shape, (13, 5, 7))
        # A macro of athina 1.71 counts the layers and pixels of the array as it is in the file.
        told = "its layers are dimension 3 of the array in the file"
        self.assertIn(f"scan_0.nxs: {told}", said)
        self.assertIn(told, self.line(f"Load({str(paths[0])!r})"))
        self.assertIn(told, self.line(f"Load({[str(path) for path in paths]!r}, 'data/data')"))
        self.session.import_profile = lambda: profile
        self.assertNotIn("dimension", self.line(f"Load({str(paths[0])!r}, 'data/data')"))

    def test_the_layers_are_told_only_where_they_are_another_dimension_than_before(self) -> None:
        for number, (shape, told) in enumerate({
            (5, 7, 13): "dimension 3 of the array in the file (dimension 1 in",
            (1, 5, 7, 13): "dimension 4 of the array in the file (dimension 2 in",  # one temperature
            (1, 7, 13): "",  # one image over angle and energy, read as before
            (1, 1, 7, 13): "",
        }.items()):
            path = self.folder / f"cut_{number}.nxs"
            values = np.random.default_rng(number).random(shape)
            names = ["temperature", "tilt", "angle", "energy"][-len(shape):]
            with nexus_files.writing(path) as h5:
                data = nexus_files.group(nexus_files.entry(h5), "data", "NXdata", signal="data", axes=names)
                nexus_files.field(data, "data", values)
                for name, size, units in zip(names, shape, ["K", "degree", "degree", "eV"][-len(shape):]):
                    nexus_files.field(data, name, np.arange(1.0, size + 1), units)
            with self.subTest(shape=shape):
                said = self.line(f"cut_{number} = Load({str(path)!r})")
                if told:
                    self.assertIn(told, said)
                    np.testing.assert_allclose(self.data(f"cut_{number}")[2], values[..., 2].reshape(5, 7), rtol=1e-6)
                else:
                    self.assertNotIn("dimension", said)
                    np.testing.assert_allclose(self.data(f"cut_{number}"), values.reshape(1, 7, 13), rtol=1e-6)

    def test_the_numbers_of_parts_are_those_of_one_file_and_of_several(self) -> None:
        paths = [str(self.folder / f"scan_{number}.nxs") for number in range(2)]
        for path in paths:
            with nexus_files.writing(Path(path)) as h5:
                entry = nexus_files.entry(h5)
                for name, values in (("image", np.ones((4, 6))), ("sum", np.arange(5.0))):
                    group = nexus_files.group(entry, name, "NXdata", signal="data")
                    nexus_files.field(group, "data", values)
                nexus_files.field(nexus_files.group(entry, "detector", "NXdetector"), "dark", np.full((4, 6), -1.0))
        self.assertIn("read /entry/sum/data", self.line(f"one = Load({paths[0]!r}, 1)"))
        self.assertIn("/entry/sum/data in scan_0.nxs is a spectrum", self.line(f"both = Load({paths!r}, 1)"))
        self.assertIsNone(self.console.find_wave("both"))
        self.line(f"dark = Load({paths[0]!r}, 2)")
        self.line(f"darks = Load({paths!r}, 2)")
        self.assertEqual((float(self.data("dark").max()), self.data("darks").shape), (-1.0, (2, 4, 6)))
        self.assertEqual(float(self.data("darks").max()), -1.0)
        # A name that a spectrum ends with too is that of the only images, as before there were spectra.
        self.line(f"image = Load({paths[0]!r}, 'data')")
        self.line(f"images = Load({paths!r}, 'data')")
        self.assertEqual((self.data("image").shape, self.data("images").shape), ((1, 4, 6), (2, 4, 6)))

    def test_files_of_a_cloud_drive_are_asked_for_before_one_is_opened(self) -> None:
        for name in ("run_1.tif", "run_2.tif", "beside.tif"):
            (self.folder / name).write_bytes(b"not read")
        asked = []

        def bring(paths) -> None:
            asked.extend(paths)
            raise OSError("no network")

        self.session.files_needed = bring
        with patch.object(console_steps, "load", side_effect=AssertionError("opened")):
            self.assertIn("no network", self.line(f"Load({str(self.folder / 'run_*.tif')!r})"))
        self.assertEqual([path.name for path in asked], ["run_1.tif", "run_2.tif"])


class DriftTests(_Console, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.experiment.add_stack(stack_of(frames(), "w"))

    def drift_of(self, name: str) -> np.ndarray:
        return np.asarray(self.console.find_wave(name).full_stack.data_array.attrs["alignment_shifts"])

    def test_the_drift_that_was_put_in_is_found(self) -> None:
        for method, within in (("Correlation", 0.06), ("Phase", 0.11), ("Registration", 0.1)):
            with self.subTest(method=method):
                said = self.line(f"m = Drift(w, {method!r})")
                self.assertRegex(said, r"^w: largest shift 6\.\d\d px \(layer 4\)$")
                np.testing.assert_allclose(self.drift_of("m"), -SHIFTS, atol=within)
        self.line("m = Drift(w, 'corr', reference=2)")
        np.testing.assert_allclose(self.drift_of("m"), SHIFTS[2] - SHIFTS, atol=0.06)
        self.line("m = Drift(w, 'corr', reference=-1)")
        np.testing.assert_allclose(self.drift_of("m"), SHIFTS[-1] - SHIFTS, atol=0.06)

    def test_a_region_whole_pixels_and_step_by_step(self) -> None:
        self.line("m = Drift(w, region=(20, 20, 80, 80))")
        np.testing.assert_allclose(self.drift_of("m"), -SHIFTS, atol=0.1)
        self.line("m = Drift(w, step_by_step=True)")
        np.testing.assert_allclose(self.drift_of("m"), -SHIFTS, atol=0.15)
        self.line("m = Drift(w, whole_pixels=True)")
        shifts = self.drift_of("m")
        np.testing.assert_array_equal(shifts, np.round(shifts))
        self.assertTrue(np.isin(self.data("m")[1], self.data("w")[1]).all())  # no value is between two

    def test_a_drift_that_is_none_is_an_error_and_nothing_is_stored(self) -> None:
        wild = frames(np.array([(0.0, 0.0), (1.0, 1.0), (20.0, -2.0)]))  # the limit is 12.8 px here
        self.experiment.add_stack(stack_of(wild, "wild"))
        said = self.line("m = Drift(wild)").splitlines()[-1]
        self.assertRegex(said, r"DriftTooLarge: wild: the drift found looks wrong, 20\.?\d* px in layer 2 \(more than a tenth")
        self.assertIsNone(self.console.find_wave("m"))
        self.line("m = Drift(wild, largest=25)")
        np.testing.assert_allclose(self.drift_of("m")[2], (-20.0, 2.0), atol=0.1)
        self.assertIn("more than the 3 px allowed", self.line("Drift(w, largest=3)"))
        self.assertIn("in layer 4 and too much in 2 others", self.line("Drift(w, largest=3)"))

    def test_what_it_was_asked_wrongly(self) -> None:
        for call, said in (
            ("Drift(w, 'magic')", "use Correlation, Phase, Registration, Feature"),
            ("Drift(w, reference=9)", "There is no layer 9: w has 5 (0 to 4)"),
            ("Drift(w, region=(0, 0, 500, 10))", "is not inside the image of 128 × 128 pixels"),
            ("Drift(3)", "Drift needs a wave"),
            ("Drift()", "Drift() missing 1 required positional argument"),
        ):
            self.assertIn(said, self.line(call).splitlines()[-1], call)

    def test_onto_another_image(self) -> None:
        """The average of one stack is laid onto that of another, which began
        3 px lower and 4 px further left."""
        self.experiment.add_stack(stack_of(frames(SHIFTS + (3.0, -4.0), seed=4), "other"))
        self.line("a = Average(Drift(w))")
        self.line("b = Average(Drift(other))")
        said = self.line("c = Drift(b, 'Phase', reference=a)")
        self.assertRegex(said, r"^b: largest shift (4\.9\d|5\.0\d) px \(layer 0\)$")
        np.testing.assert_allclose(self.drift_of("c"), [(-3.0, 4.0)], atol=0.11)
        inside = (0, slice(16, -16), slice(16, -16))
        self.assertLess(np.std(self.data("c")[inside] - self.data("a")[inside]), 5)
        self.assertGreater(np.std(self.data("b")[inside] - self.data("a")[inside]), 30)
        step = self.console.find_wave("c").full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-2]
        self.assertEqual((step["operation"], step["reference"]["name"]), ("drift_correction", "a"))
        # A whole stack onto an image; whole numbers become decimals between them.
        self.session.add(self.data("other").astype(np.uint16), name="whole")
        self.line("d = Drift(whole, reference=a)")
        np.testing.assert_allclose(self.drift_of("d"), -(SHIFTS + (3.0, -4.0)), atol=0.1)
        self.assertEqual(self.data("d").dtype, np.float32)
        self.assertEqual(self.data("d").shape, self.data("whole").shape)
        self.assertIn("a layer's number or one image", self.line("Drift(b, reference=w)"))
        self.assertIn("The reference image has 10 × 12 pixels", self.line("Drift(b, reference=Crop(a, 0, 0, 10, 12))"))

    def test_every_chunk_of_4d_data(self) -> None:
        both = np.stack([frames(), frames(SHIFTS * 0.5, seed=5)])
        self.line("import numpy as np")
        self.session.add(both, name="ts")
        self.line("m = Drift(ts)")
        np.testing.assert_allclose(self.drift_of("m"), np.stack([-SHIFTS, -SHIFTS * 0.5]), atol=0.08)
        self.assertEqual(self.data("m").shape, both.shape)
        self.assertNotIn(drift.SAVED_DRIFT_CORRECTIONS_METADATA_KEY, self.console.find_wave("m").full_stack.data_array.attrs)

    def test_the_whole_chain_is_one_line_and_one_undo(self) -> None:
        path = self.tiff(frames(), "raw.tif")
        self.line(f"avg = Average(Drift(Load({str(path)!r})))")
        self.assertEqual([item.name for item in self.experiment.items()], ["w", "avg"])
        history = self.console.find_wave("avg").full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual([step["operation"] for step in history], ["drift_correction", "console"])
        self.assertEqual(history[0]["method"], "correlation")
        self.assertEqual(np.shape(history[0]["shifts_yx"]), (5, 2))
        self.assertEqual(self.line("Undo()"), "Undid: avg")
        self.assertEqual([item.name for item in self.experiment.items()], ["w"])


class OtherStepsTests(_Console, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(8)
        self.values = rng.uniform(50, 100, (4, 30, 40))
        self.energies = np.array([700.0, 701.0, 702.5, 704.0])
        self.experiment.add_stack(stack_of(self.values, "w", self.energies, "eV"))
        self.flat = rng.uniform(0.5, 1.5, (1, 30, 40))
        self.flat[0, 3, 4] = 0.0
        self.experiment.add_stack(stack_of(self.flat, "flat"))
        self.experiment.add_stack(stack_of(self.values[::-1].copy() * 2, "v", self.energies[::-1], "eV"))

    def test_normalise_by_an_image_a_stack_and_a_spectrum(self) -> None:
        self.line("n = Normalise(w, flat)")
        with np.errstate(divide="ignore"):
            wanted = np.where(self.flat == 0, np.nan, self.values / self.flat)
        np.testing.assert_array_equal(self.data("n"), wanted)
        self.line("n = Normalise(w, w, layers=1)")
        np.testing.assert_array_equal(self.data("n"), self.values / self.values[1])
        self.line("n = Normalize(w, w, layers=(0, 2))")
        np.testing.assert_allclose(self.data("n"), self.values / self.values[:3].mean(axis=0), rtol=1e-14)
        # The other stack was scanned downwards: layer by layer is by energy.
        self.line("n = Normalise(w, v)")
        np.testing.assert_array_equal(self.data("n"), np.full(self.values.shape, 0.5))
        self.line("i0 = Spectrum(v, 5, 6, 10, 8)")
        self.line("n = Normalise(w, i0)")
        means = 2 * self.values[:, 6:14, 5:15].mean(axis=(1, 2))
        np.testing.assert_allclose(self.data("n"), self.values / means[:, None, None], rtol=1e-12)
        # So is a spectrum over a field, also when one field was measured twice.
        fields = np.array([-1.0, 0.0, 0.0, 2.0])
        for name, values, axis in (("up", self.values, fields), ("down", self.values[::-1].copy(), fields[::-1])):
            self.experiment.add_stack(stack_of(values, name, axis, "T"))
        self.line("i1 = Spectrum(down, 5, 6, 10, 8)")
        self.line("n = Normalise(up, i1)")
        np.testing.assert_allclose(self.data("n"), 2 * self.values / means[[0, 2, 1, 3], None, None], rtol=1e-12)
        self.line("n = Normalise(w, [1, 2, 4, 8])")
        np.testing.assert_array_equal(self.data("n")[3], self.values[3] / 8)
        self.assertIn("one value per stack layer", self.line("Normalise(w, [1, 2])"))
        far = self.console.find_wave("i0")
        far.profile = far.profile.assign_coords(z=xr.DataArray(self.energies + 50, dims="z", attrs={"units": "eV"}))
        self.assertIn("use one recorded at the stack's energies", self.line("Normalise(w, i0)"))

    def test_the_spectrum_of_a_region(self) -> None:
        self.line("s = Spectrum(w, 5, 6, 10, 8)")
        np.testing.assert_allclose(self.data("s"), self.values[:, 6:14, 5:15].mean(axis=(1, 2)), rtol=1e-14)
        profile = self.console.find_wave("s").profile
        np.testing.assert_array_equal(profile.coords["z"].values, self.energies)
        self.assertEqual(profile.coords["z"].attrs["units"], "eV")
        self.line("s = Spectrum(w)")
        np.testing.assert_allclose(self.data("s"), self.values.mean(axis=(1, 2)), rtol=1e-14)
        self.assertIn("not inside the image of 40 × 30", self.line("Spectrum(w, 35, 0, 10, 5)"))
        # Of angles the circular mean, as the Z profile: 179 and -179 are 2 apart.
        angles = np.where(np.arange(40) < 20, 179.0, -179.0) * np.ones((4, 30, 1))
        self.experiment.add_stack(stack_of(angles, "a", self.energies, "eV"))
        self.console.find_wave("a").stack.data_array.attrs["units"] = "deg"
        self.line("s = Spectrum(a)")
        np.testing.assert_allclose(np.abs(self.data("s")), np.full(4, 180.0))
        self.assertIn("or none of them", self.line("Spectrum(w, 3)"))

    def test_the_spectrum_of_a_map_of_angles_is_circular(self) -> None:
        """As the Z profile: 179° and -179° average to 180°, not to 0°."""
        turned = np.array([0.0, 30.0, 60.0, 90.0])
        self.line("a = w * 0")
        angles = self.console.find_wave("a").stack
        angles.data_array.attrs["units"] = "deg"
        angles.data[..., ::2] = (179.0 + turned[:, None, None] + 180.0) % 360.0 - 180.0
        angles.data[..., 1::2] = (-179.0 + turned[:, None, None] + 180.0) % 360.0 - 180.0
        self.line("s = Spectrum(a, 5, 6, 10, 8)")
        np.testing.assert_allclose((self.data("s") - turned) % 360.0, 180.0, atol=1e-9)

    def test_xmcd_flatten_background_and_rotation(self) -> None:
        self.line("m = XMCD(w, flat)")
        self.assertIsNone(self.console.find_wave("m"))  # not of the same size
        self.line("m = XMCD(w, w * 3)")
        np.testing.assert_allclose(self.data("m"), np.full(self.values.shape, -0.5), rtol=1e-14)
        self.line("f = Flatten(w, 9, divide=True)")
        self.line("b = Background(w, 1)")
        rows, columns = np.mgrid[:30, :40]
        plane = np.column_stack([np.ones(rows.size), rows.ravel(), columns.ravel()])
        first = self.values[0].ravel()
        fitted = plane @ np.linalg.lstsq(plane, first, rcond=None)[0]
        np.testing.assert_allclose(self.data("b")[0].ravel(), first - fitted, atol=1e-9)
        self.line("r = RotateImage(w, 90)")
        self.assertEqual(self.data("r").shape, (4, 40, 30))
        np.testing.assert_allclose(self.data("r")[0], np.rot90(self.values[0]), rtol=1e-12)
        steps = [
            self.console.find_wave(name).full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][0]["operation"]
            for name in "mfbr"
        ]
        self.assertEqual(steps, ["xmcd", "remove_background_by_flattening", "remove_background", "rotate_image"])

    def test_export_tells_of_layers_joined_in_a_gif(self) -> None:
        self.line("alike = w * 0")
        layers = len(self.data("alike"))
        self.assertGreater(layers, 1)
        said = self.line(f"Export(alike, {str(self.folder / 'alike.gif')!r})")
        self.assertIn(f"look alike are one frame: 1 frame for {layers} layers", said)
        self.assertNotIn("alike are", self.line(f"Export(alike, {str(self.folder / 'alike.tif')!r})"))

    def test_export_writes_what_load_reads(self) -> None:
        tif, txt = self.folder / "w.tif", self.folder / "s.txt"
        self.assertIn("written to", self.line(f"Export(w, {str(tif)!r})"))
        self.line(f"back = Load({str(tif)!r})")
        np.testing.assert_allclose(self.data("back"), self.values, rtol=1e-6)
        self.assertIn("is there already", self.line(f"Export(w, {str(tif)!r})"))
        self.line("s = Spectrum(w)")
        self.line(f"Export(s, {str(txt)!r})")
        self.line(f"t = Load({str(txt)!r})")
        np.testing.assert_array_equal(self.data("t"), self.data("s"))
        table = self.folder / "s.csv"  # with the names, without the metadata
        self.line(f"Export(s, {str(table)!r})")
        self.assertRegex(table.read_text(encoding="utf-8").splitlines()[0], r"^[^#\t]+,s\b")
        self.line(f"c = Load({str(table)!r})")
        np.testing.assert_array_equal(self.data("c"), self.data("s"))
        for call, said in (
            (f"Export(w, {str(self.folder / 'a.png')!r})", "A stack cannot be a PNG"),
            (f"Export(s, {str(self.folder / 'a.tif')!r})", "ending in .txt or .csv"),
            (f"Export(w, {str(self.folder / 'no' / 'a.tif')!r})", "There is no folder"),
            (f"Export(w, {str(self.folder / 'a.xyz')!r})", "not .xyz"),
        ):
            self.assertIn(said, self.line(call).splitlines()[-1], call)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["s.csv", "s.txt", "w.tif"])

    def test_4d_data_are_exported_whole(self) -> None:
        values = np.random.default_rng(3).uniform(size=(2, 3, 8, 9)).astype(np.float32)
        self.session.add(values, name="ts")
        path = self.folder / "ts.tif"
        self.line(f"Export(ts, {str(path)!r})")
        self.line(f"back = Load({str(path)!r})")
        np.testing.assert_array_equal(self.data("back"), values)
        self.assertIn("chunk by chunk", self.line(f"Export(ts, {str(self.folder / 'ts.pdf')!r})"))

    def test_a_dataset_with_the_name_of_a_command_keeps_it(self) -> None:
        self.line("m = XMCD(w, w * 3)")
        self.line("XMCD = m * 100")  # as it was before there was the command
        self.assertAlmostEqual(float(self.data("XMCD").mean()), -50.0)
        self.assertIn("-50", self.line("float(XMCD.mean())"))
        self.line("KillWaves(XMCD)")
        self.line("again = XMCD(w, w * 3)")  # the command is back
        self.assertAlmostEqual(float(self.data("again").mean()), -0.5)

    def test_keep_in_a_function(self) -> None:
        self.line("def both(w):")
        self.line("    Keep(w * 2, 'twice')")
        self.line("    return w * 3")
        self.line("")
        self.line("r = both(w)")
        np.testing.assert_array_equal(self.data("twice"), self.values * 2)
        self.line("Keep(w * 5, 'twice')")  # another one: nothing is written over
        np.testing.assert_array_equal(self.data("twice"), self.values * 2)
        self.assertEqual(sum(item.name.startswith("twice") for item in self.experiment.items()), 2)


class SameAsTheButtonsTests(MainWindowTestCase):
    """The button in the main window and the command give the same values, bit
    by bit, and the same step in the history."""

    def setUp(self) -> None:
        super().setUp()
        self.console = self.window._console_window().console

    def add(self, values, name: str, **axes):
        item_id = self.window.add_stack_to_experiment(stack_of(values, name, **axes))
        return self.window.experiment.get(item_id)

    def show(self, item, *select) -> None:
        self.window.display_experiment_item(item.item_id)
        self.window._set_active_window(item.item_id)
        if select:
            self.window.workspace.select_datasets([one.item_id for one in select])

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue().strip()

    def result(self, name: str):
        item = self.console.find_wave(name)
        self.assertIsNotNone(item, name)
        return item

    def assert_same(self, button, command) -> dict:
        """The same values, axes and step; gives the button's step."""
        np.testing.assert_array_equal(np.asarray(button.full_stack.data), np.asarray(command.full_stack.data))
        for axis in "zyx":
            np.testing.assert_array_equal(
                button.full_stack.data_array.coords[axis].values, command.full_stack.data_array.coords[axis].values
            )
        first = button.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        second = command.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-2]  # (then the line itself)
        self.assertEqual(first["operation"], second["operation"])
        self.assertEqual(first["function"], second["function"])
        for key in set(first) & set(second) - {"source", "sources", "reference", "num_workers"}:
            self.assertEqual(str(first[key]), str(second[key]), key)
        return first

    def test_auto_drift(self) -> None:
        for method, button in (("Correlation", "radio_correlation"), ("Phase", "radio_phase")):
            with self.subTest(method=method):
                item = self.add(frames(), f"w_{method}")
                self.show(item)
                self.line(f"by_line_{method} = Drift(w_{method}, {method!r}, reference=1)")
                getattr(self.window.processing, button).setChecked(True)
                self.window.processing.spin_reference.setValue(1)
                self.window.run_alignment(auto_roi=True)
                end = time.monotonic() + 30
                while self.window._alignment_running and time.monotonic() < end:
                    QTest.qWait(10)
                self.assertFalse(self.window._alignment_running)
                item = self.window.experiment.get(item.item_id)
                command = self.result(f"by_line_{method}")
                step = self.assert_same(item, command)
                self.assertGreater(np.abs(step["shifts_yx"]).max(), 3)
                for key in ("alignment_shifts", "alignment_transforms"):
                    np.testing.assert_array_equal(
                        item.stack.data_array.attrs[key], command.stack.data_array.attrs[key]
                    )
                saved = drift.SAVED_DRIFT_CORRECTIONS_METADATA_KEY
                self.assertEqual(item.stack.data_array.attrs[saved], command.stack.data_array.attrs[saved])

    def test_auto_drift_of_every_chunk(self) -> None:
        """4D data whose chunks have their features at different places: the
        button measured all of them where the chunk shown has some."""
        size = 128
        rows, columns = np.mgrid[:size, :size]
        chunks, places = [], []
        for number, corner in enumerate((0, 1)):
            values = frames(SHIFTS * (0.6 if number else 1.0), seed=20 + number)
            half = columns < size // 2 if corner == 0 else columns >= size // 2
            flat = np.where(half, values, 1000.0 + np.random.default_rng(number).normal(0, 4, values.shape))
            chunks.append(flat.astype(np.float32))
            places.append(half)
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(xr.DataArray(np.stack(chunks), dims=("t", "z", "y", "x")), name="ts"))
        item = self.window.experiment.get(item_id)
        self.show(item)
        self.line("by_line = Drift(ts)")
        item.all_chunks = True
        self.window.run_alignment(auto_roi=True)
        end = time.monotonic() + 40
        while self.window._alignment_running and time.monotonic() < end:
            QTest.qWait(10)
        self.assertFalse(self.window._alignment_running)
        button, command = self.window.experiment.get(item_id), self.result("by_line")
        np.testing.assert_array_equal(np.asarray(button.full_stack.data), np.asarray(command.full_stack.data))
        first = button.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        second = command.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-2]
        np.testing.assert_allclose(first["chunk_shifts_yx"], [-SHIFTS, -SHIFTS * 0.6], atol=0.35)
        for key in ("chunk_shifts_yx", "chunk_models", "rois_pixel"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(
            [one["rois_pixel"] for one in first["chunk_regions"]], [one["rois_pixel"] for one in second["chunk_regions"]]
        )

    def test_normalise_and_xmcd(self) -> None:
        rng = np.random.default_rng(2)
        energies = [700.0, 701.0, 702.0]
        w = self.add(rng.uniform(1, 2, (3, 20, 24)), "w", z=energies, z_units="eV")
        flat = self.add(rng.uniform(1, 2, (1, 20, 24)), "flat")
        v = self.add(rng.uniform(1, 2, (3, 20, 24)), "v", z=energies[::-1], z_units="eV")
        self.show(w, flat)
        self.window.workspace.select_datasets([flat.item_id])
        self.window.normalize_active_stack_by_image()
        self.line("a = Normalise(w, flat)")
        self.assert_same(self.result("w_norm_img"), self.result("a"))
        for typed, layers, name in (("", "", "b"), ("1", ", layers=1", "c"), ("0-1", ", layers=(0, 1)", "d")):
            self.window.workspace.select_datasets([v.item_id])
            self.window._set_active_window(w.item_id)
            before = {item.item_id for item in self.window.experiment.items()}
            with patch.object(QInputDialog, "getText", return_value=(typed, True)):
                self.window.normalize_active_stack_by_stack()
            made = next(item for item in self.window.experiment.items() if item.item_id not in before)
            self.line(f"{name} = Normalise(w, v{layers})")
            self.assert_same(made, self.result(name))
        self.window.workspace.select_datasets([w.item_id, v.item_id])
        with patch.object(self.window, "_select_xmcd_sources", return_value=(w, v)):  # (it asks which is w1)
            self.window.calculate_selected_xmcd()
        self.line("m = XMCD(w, v)")
        button = self.result("xmcd3d")
        np.testing.assert_array_equal(np.asarray(button.stack.data), np.asarray(self.result("m").stack.data))

    def test_long_work_shows_a_window_whose_cancel_ends_the_line(self) -> None:
        self.add(np.zeros((3, 20, 24)), "w")
        stopped = []

        def slow(stack, **_options):
            progress = _options["progress"]
            for step in range(1500):
                progress(step, 1500)
                time.sleep(0.01)
            raise AssertionError("it was not cancelled")

        def press() -> None:
            dialogs = [one for one in self.app.topLevelWidgets() if one.windowTitle() == "athina console" and one.isVisible()]
            if not dialogs:
                QTest.qWait(1)
                return
            stopped.append((dialogs[0].labelText(), dialogs[0].maximum()))
            dialogs[0].request_stop()

        from PyQt6.QtCore import QTimer

        timer = QTimer()
        timer.setInterval(600)
        timer.timeout.connect(press)
        timer.start()
        begun = time.monotonic()
        with patch.object(drift, "corrected", side_effect=slow):
            said = self.line("m = Drift(w)")
        timer.stop()
        self.assertEqual(said, "Cancelled.")
        self.assertLess(time.monotonic() - begun, 12)  # (all of it would take 15 s)
        self.assertEqual(stopped[0], ("Drift correction: w", 1500))
        self.assertIsNone(self.console.find_wave("m"))
        self.assertEqual(self.window._chunk_runs, 0)
        self.assertEqual(self.line("print(1)"), "1")  # the console goes on


class ProgressTests(unittest.TestCase):
    def test_slow_filters_tell_after_each_layer_how_far_they_are(self) -> None:
        stack = stack_of(np.random.default_rng(1).uniform(size=(4, 12, 14)), "w")
        for function, options in (
            (apply_image_filter, {"method": "median", "size": 3, "passes": 1}),
            (remove_background_by_flattening, {"method": "median", "size": 3, "passes": 1}),
        ):
            with self.subTest(function.__name__):
                told = []
                with_it = function(stack, **options, progress=lambda done, total: told.append((done, total)))
                np.testing.assert_array_equal(with_it.data, function(stack, **options).data)
                self.assertEqual(({total for _done, total in told}, len(told)), ({4}, 4))

                def cancel(done, _total) -> None:
                    if done == 2:
                        raise console_steps.Stopped()

                with self.assertRaises(console_steps.Stopped):
                    function(stack, **options, progress=cancel)

    def test_the_console_hands_it_on(self) -> None:
        console = WaveConsole(PyAthinaSession(Experiment()))
        console.experiment.add_stack(stack_of(np.random.default_rng(1).uniform(size=(4, 12, 14)), "w"))
        told = []
        console.session.long_work = lambda text, work: work(lambda done, total: told.append((text, done, total)))
        with patch("pyathina.wave_console.DONE_AT_ONCE", 100):  # (a small wave is done at once)
            for line, last in (
                ("a = Smooth(w, 3)", ("Smooth: w", 4, 4)), ("b = Flatten(w, 3)", ("Flatten: w", 3, 4)), ("c = Bin(w, 2)", None),
            ):
                told.clear()
                console.push(line)
                self.assertEqual(told[-1] if told else None, last)
        self.assertIsNone(console._layer_progress)
        self.assertEqual(len(console.experiment.items()), 4)


class CorrectedTests(unittest.TestCase):
    def test_the_names_of_the_methods(self) -> None:
        for typed, name in (("Phase", "Phase"), ("phase", "Phase"), ("reg", "Registration"), ("ecc", None), ("", None)):
            if name is None and typed == "":
                with self.assertRaises(ValueError):
                    drift.method_named(typed)
            elif name is None:
                self.assertIn(drift.method_named(drift.METHODS["Registration"]), ("Registration",))
            else:
                self.assertEqual(drift.method_named(typed), name)

    def test_one_worker_or_many_give_the_same(self) -> None:
        stack = stack_of(frames(), "w")
        many = drift.corrected(stack)
        with patch.object(drift, "available_worker_count", return_value=1):
            one = drift.corrected(stack)
        self.assertGreaterEqual(available_worker_count(), 1)
        np.testing.assert_array_equal(many.stack.data, one.stack.data)
        np.testing.assert_array_equal(average_stack(many.stack).data, average_stack(one.stack).data)


class DriftOfAnotherTests(_Console, unittest.TestCase):
    def test_applydrift_after_applydrift_moves_by_all(self) -> None:
        # The second one moved by what came after the first alone.
        values = frames(size=64)
        for name in ("a", "b"):
            self.experiment.add_stack(stack_of(values, name))
        layers = len(values)
        self.line(f"ac = Shift(a, {{1: (-2, 1), {layers - 1}: (-4, 0)}})")
        self.line(f"b1 = ApplyDrift(b, ac); b2 = Shift(b1, {{{layers - 1}: (0, -3)}})")
        self.assertEqual(self.line("c = ApplyDrift(b, b2)"), "")
        self.assertFalse(np.array_equal(self.data("b2")[1], values[1]))
        np.testing.assert_array_equal(self.data("c")[:, 8:-8, 8:-8], self.data("b2")[:, 8:-8, 8:-8])

    def test_corrections_saved_without_the_names_of_their_models(self) -> None:
        # Saved corrections can be read without them; kept with those that the
        # other stack had, they ended in an error of the program.
        values = frames(size=64)
        for name in ("a", "b"):
            self.experiment.add_stack(stack_of(values, name))
        self.line("ac = Shift(a, {1: (-2, 1)}); b0 = Shift(b, {1: (3, -1), 2: (0, 2)})")
        attrs = self.console.find_wave("ac").full_stack.data_array.attrs
        del attrs["alignment_models"], attrs[drift.SAVED_DRIFT_CORRECTIONS_METADATA_KEY]["models"]
        self.assertEqual(self.line("b1 = ApplyDrift(b0, ac)"), "")
        moved_stack = self.console.find_wave("b1").full_stack
        saved = drift.saved_drift_in(moved_stack.data_array.attrs, moved_stack.data.shape)
        np.testing.assert_allclose(saved["shifts_yx"][1:3], [[1.0, 0.0], [0.0, 2.0]], atol=1e-12)
        self.assertEqual(len(saved["models"]), len(values))
        self.assertEqual(self.line("c = ApplyDrift(b, b1)"), "")
        np.testing.assert_array_equal(self.data("c")[:, 8:-8, 8:-8], self.data("b1")[:, 8:-8, 8:-8])


    def test_images_that_had_another_size_since(self) -> None:
        # Cropped and resampled to the old size: a later correction went on
        # from the old one, in pixels of another width.
        for name in ("a", "b"):
            self.experiment.add_stack(stack_of(frames(size=64), name))
        self.line("s = Shift(a, 0, 1)")
        for text in ("s[:, :, 8:40]", "s.isel(x=slice(8, 40))", "s[:, 4:]"):
            with self.subTest(text):
                self.assertEqual(self.line(f"c = {text}; r = Resample(c, 5, 64, 64); e = Shift(r, 0, 1)").count("Traceback"), 0)
                stack = self.console.find_wave("e").full_stack
                self.assertIsNone(drift.saved_drift_in(stack.data_array.attrs, stack.data.shape))
                # Applied to a stack of that size it is said: the size does not tell whose pixels they are.
                self.assertIn("cropped, binned or resampled since", self.line("d = ApplyDrift(b, r)"))
        self.assertEqual(self.line("d = ApplyDrift(b, s)"), "")
        self.assertEqual(self.line("d = ApplyDrift(b, c)"), "")  # (of another size: b has the old pixels)
        # A name used again: s was never cropped.
        self.assertEqual(self.line("c = a[:, 4:]; c = Shift(a, 0, 1); d = ApplyDrift(b, c)"), "")
        self.assertEqual(self.line("c = s[:, 4:]; c = s; d = ApplyDrift(b, c)"), "")


class MapsOfNumbersMovedTests(_Console, unittest.TestCase):
    def test_a_map_of_domains_gets_no_numbers_of_others(self) -> None:
        # Between 0 (none) and 2 (a positive domain) came a rim of 1, a
        # negative one, that is not there.
        values = np.zeros((2, 64, 64), dtype=np.float32)
        values[:, 20:40, 24:44] = 2.0
        numbers = stack_of(values, "dom")
        numbers.data_array.attrs["DomainSegmentation"] = {"method": "threshold"}
        self.experiment.add_stack(numbers)
        self.experiment.add_stack(stack_of(frames(((0.0, 0.0), (1.5, -2.5)), size=64), "img"))
        for line in (
            "r = ApplyDrift(dom, Drift(img))", "r = ApplyDrift(dom, Drift(img, method='Registration', allow='rotation'))",
            "r = Shift(dom, 0.5, 0)", "r = Warp(dom, [[1, 0, 0.4], [0, 1, 0]])", "r = Warp(dom, [[1, 0.1, 0], [0, 1, 0]])",
            "r = Drift(dom, reference=1, region='all')",
        ):
            with self.subTest(line):
                self.assertNotIn("Error", self.line(line))
                self.assertEqual(np.unique(self.data("r")).tolist(), [0.0, 2.0])
        self.line("r = Shift(dom, 0.4, 1)")
        np.testing.assert_array_equal(self.data("r")[:, 1:, 1:], values[:, 1:, :-1])
        # Counts are interpolated as before.
        self.line("r = Warp(img, [[1, 0, 0.5], [0, 1, 0]])")
        counts = self.data("img").astype(np.float64)
        np.testing.assert_allclose(self.data("r")[:, :, 1:], (counts[:, :, 1:] + counts[:, :, :-1]) / 2, rtol=1e-5)


    def test_onto_another_image(self) -> None:
        # A third class came between the two of the map, while the history said "nearest pixel".
        pattern = 2.0 * (gaussian_filter(np.random.default_rng(42).normal(size=(128, 128)), 4) > -0.02)
        onto = stack_of(moved(pattern, (0.4, 1.4), order=1, mode="nearest")[None], "ref")
        for kind in (np.uint8, np.float64):
            for order in (0, 1, 3):
                with self.subTest(kind=kind, order=order):
                    numbers = stack_of(pattern[None].astype(kind), "dom")
                    numbers.data_array.attrs["DomainSegmentation"] = {"method": "threshold"}
                    done = drift.corrected(numbers, reference=onto, interpolation_order=order)
                    np.testing.assert_allclose(done.shifts, [[0.4, 1.4]], atol=0.05)
                    np.testing.assert_array_equal(done.stack.data[0, :, 1:], pattern[:, :-1])
                    saved = drift.saved_drift_in(done.stack.data_array.attrs, done.stack.data.shape)
                    np.testing.assert_allclose(saved["shifts_yx"], done.shifts)
                    self.assertEqual(saved[drift.MOVED_BY], [[[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])


class CopiedByWholePixelsTests(_Console, unittest.TestCase):
    """A shift by whole pixels is a copy, and one to the nearest pixel is one by whole pixels."""

    def test_a_partner_moves_as_far_to_the_nearest_pixels(self) -> None:
        # Two shifts by 0.4 pixels left the one where it was, and moved its partner by one.
        values = np.zeros((2, 12, 24))
        values[:, 6, 10] = 1.0
        self.experiment.add_stack(stack_of(values, "a"))
        self.experiment.add_stack(stack_of(values, "b"))
        for steps, place in (
            ((0.4,), 10), ((0.4, 0.4), 10), ((0.6, 0.6), 12), ((-0.4, -0.4), 10), ((1, 1), 12), ((0.4, 0.4, 0.6), 11),
            ((0.50000001,), 11), ((-0.49999999,), 10), ((10.5000001,), 21),
        ):
            with self.subTest(steps):
                self.line("c = a.copy()")
                for step in steps:
                    self.assertEqual(self.line(f"c = Shift(c, 0, {step}, order=0)"), "")
                self.assertEqual(self.line("d = ApplyDrift(b, c, order=0); e = ApplyDrift(b, d, order=0)"), "")
                for name in "cde":
                    self.assertEqual(int(np.argmax(self.data(name)[0, 6])), place, name)

    def test_a_partner_of_a_drift_to_the_nearest_pixels(self) -> None:
        values = frames(size=96)
        for name in ("a", "b"):
            self.experiment.add_stack(stack_of(values, name))
        for options in ("region='all'", "method='Phase', step_by_step=True", "reference=a[0]"):
            with self.subTest(options):
                self.line(f"c = Drift(a, order=0, {options}); d = Shift(c, 0.4, 0.4, order=0); e = ApplyDrift(b, d, order=0)")
                np.testing.assert_array_equal(self.data("e"), self.data("c"))

    def saved(self, name: str) -> dict:
        stack = self.console.find_wave(name).full_stack
        return drift.saved_drift_in(stack.data_array.attrs, stack.data.shape)

    def test_images_go_by_the_shifts_measured_on_their_map(self) -> None:
        # Moved by the whole pixels of the map, they stood up to half a pixel beside their place.
        true = np.array([(0, 0), (-1.45, 2.4), (-3.3, -0.45)])
        pattern = gaussian_filter(np.random.default_rng(1).normal(size=(168, 168)), 5)
        images = np.stack([moved(pattern / pattern.std(), -shift, order=3)[20:-20, 20:-20] for shift in true])
        numbers = stack_of(np.where(images > 0, 2.0, 0.0), "map")
        numbers.data_array.attrs["DomainSegmentation"] = {"method": "threshold"}
        self.experiment.add_stack(numbers)
        self.experiment.add_stack(stack_of(images, "images"))
        for steps in (
            "d = Drift(map, region='all')",
            "d = Drift(map, region='all'); d = Drift(d, region='all')",  # the second finds the parts of a pixel left
            "d = Drift(images, region='all', order=0)",
            "d = Drift(images, region='all', order=0); d = Drift(d, region='all', order=0)",
            "d = Drift(images, region='all', order=0); d = Drift(d, region='all', order=1)",
            "d = Shift(images, 2, 1, order=0); d = Shift(d, -2, -1, order=0); d = Drift(d, region='all', order=0)",
        ):
            for order in (1, 3):
                with self.subTest(steps, order=order):
                    self.line(f"{steps}; e = ApplyDrift(images, d, order={order}); f = ApplyDrift(images, e, order={order})")
                    np.testing.assert_allclose(self.saved("d")["shifts_yx"], true, atol=0.12)
                    self.assertNotIn(drift.MOVED_BY, self.saved("e"))
                    done = self.data("e")[:, 10:-10, 10:-10]
                    self.assertLess(float((done - done[0]).std(axis=(1, 2)).max()), 0.03)  # (whole pixels: 0.09)
                    np.testing.assert_array_equal(self.data("f"), self.data("e"))

    def test_both_shifts_are_kept_on_the_way(self) -> None:
        values = frames(size=64)
        for name in ("a", "b"):
            self.experiment.add_stack(stack_of(values, name))
        shifts = "{1: (0.4, 1.6), 2: (-1.7, 0.3)}"
        self.line(f"c = Shift(a, {shifts}, order=0)")
        # By a stack moved to the nearest pixels too: it hands on both.
        self.line("n = ApplyDrift(b, c, order=0); e = ApplyDrift(b, n, order=1); g = ApplyDrift(b, n, order=0)")
        np.testing.assert_allclose(self.data("e")[1], apply_shift(values[1], (0.4, 1.6), order=1), atol=1e-4)
        np.testing.assert_allclose(self.data("e")[2], apply_shift(values[2], (-1.7, 0.3), order=1), atol=1e-4)
        np.testing.assert_array_equal(self.data("g"), self.data("c"))
        # An interpolated step starts where the layers really lay, and then there is one shift again.
        self.line("h = Shift(c, 0, 0.5, order=1)")
        np.testing.assert_allclose(self.saved("h")["shifts_yx"][1:3], [(0, 2.5), (-2, 0.5)], atol=1e-6)
        self.assertNotIn(drift.MOVED_BY, self.saved("h"))
        # Undo, an experiment file, and layers in another order.
        self.line("c = Shift(c, 0.6, 0.6, order=0)")
        twice = self.saved("c")
        self.line("Undo()")
        self.assertNotEqual(self.saved("c"), twice)
        before = self.saved("c")
        path = self.folder / "kept.h5"
        save_experiment_hdf5(self.experiment, path)
        loaded = load_experiment_hdf5(path)
        loaded = loaded[0] if isinstance(loaded, tuple) else loaded
        stack = next(item.full_stack for item in loaded.items() if item.name == "c")
        self.assertEqual(drift.saved_drift_in(stack.data_array.attrs, stack.data.shape), before)
        turned = rearrange_layers(self.console.find_wave("c").full_stack.data_array.attrs, [2, 0, 1], n_images=len(values))
        kept = drift.saved_drift_in(turned, (3, 64, 64))
        self.assertEqual(kept[drift.MOVED_BY], [before[drift.MOVED_BY][index] for index in (2, 0, 1)])
        # A file of an earlier version has the shifts alone: they are rounded where they are applied.
        del self.console.find_wave("c").full_stack.data_array.attrs[drift.SAVED_DRIFT_CORRECTIONS_METADATA_KEY][drift.MOVED_BY]
        self.assertEqual(self.line("o = ApplyDrift(b, c, order=0)"), "")
        np.testing.assert_array_equal(self.data("o"), self.data("c"))

    def test_counts_beyond_double_precision(self) -> None:
        for start in (2**32, 2**53, 2**63):
            counts = np.arange(48, dtype=np.uint64).reshape(2, 4, 6) + np.uint64(start)
            self.experiment.add_stack(stack_of(counts, f"n{start}"))
            for order in (0, 1, 3):
                with self.subTest(start=start, order=order):
                    self.assertEqual(self.line(f"c = Shift(n{start}, 1, -2, order={order}); d = ApplyDrift(n{start}, c, order={order})"), "")
                    for name in "cd":
                        self.assertEqual(self.data(name).dtype, np.uint64)
                        np.testing.assert_array_equal(self.data(name)[:, 1:, :-2], counts[:, :-1, 2:])
                        np.testing.assert_array_equal(self.data(name)[:, 0, -1], counts[:, 0, -1])  # the edge goes on

    def test_a_peak_beside_a_missing_pixel(self) -> None:
        # With the cubic spline the gap grew to 9 pixels, 25 on the way back, over the peak.
        values = np.full((2, 15, 15), 10.0)
        values[0, 7, 7], values[0, 7, 8] = np.nan, 100.0
        self.experiment.add_stack(stack_of(values, "a"))
        for order in (0, 1, 3):
            with self.subTest(order):
                self.line(f"c = Shift(a, 2, 1, order={order}); d = Shift(c, -2, -1, order={order}); e = ApplyDrift(a, c, order={order})")
                np.testing.assert_array_equal(self.data("d"), values)
                for name in "ce":
                    self.assertEqual(np.argwhere(np.isnan(self.data(name))).tolist(), [[0, 9, 8]])
                    self.assertEqual(self.data(name)[0, 9, 9], 100.0)


if __name__ == "__main__":
    unittest.main()
