"""Faults an independent review found in the console of 1.81.4: histograms added up, one layer of a 4D wave,
one point integrated in points, spectra of a region, averages beside a very bright pixel."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.experiment import Experiment
from pyathina.image_operations import apply_image_filter, local_average, remove_background_by_flattening
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xpsprofile import photon_energy_from_metadata


class ConsoleCase(unittest.TestCase):
    def setUp(self) -> None:
        self.start(Experiment())

    def start(self, experiment: Experiment) -> None:
        self.experiment = experiment
        self.session = PyAthinaSession(experiment)
        self.console = WaveConsole(self.session, mode="igor")

    def do(self, *lines: str) -> str:
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for line in lines:
                self.console.push(line)
        return stream.getvalue()

    def item(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name)

    def curve(self, name: str) -> tuple[list, list]:
        profile = self.item(name).profile
        return profile.values.tolist(), profile.coords["x"].values.tolist()


class AddedHistograms(ConsoleCase):
    """/A adds to the counts of the wave the result goes to, bin by bin."""

    def setUp(self) -> None:
        super().setUp()
        self.do("Make/D/N=4 w=0.1+p")

    def test_the_destination_named_either_way(self) -> None:
        for where in ("Histogram/A{} w, h", "Histogram/A{}/DEST=h w"):
            for bins in ("", "/B=2", "/B={0,1,4}"):
                with self.subTest(where=where, bins=bins):
                    self.do("KillWaves/A/Z", "Make/O/D/N=4 w=0.1+p", "Histogram/B={0,1,4}/DEST=h w")
                    self.assertEqual(self.do(where.format(bins), where.format(bins)), "")
                    self.assertEqual(self.curve("h"), ([3, 3, 3, 3], [0, 1, 2, 3]))
        self.do("Histogram/B={0,1,4} w", "Histogram/A w")  # neither: W_Histogram
        self.assertEqual(self.curve("W_Histogram")[0], [2, 2, 2, 2])

    def test_the_bins_of_one_wave_the_counts_of_another(self) -> None:
        self.do("Make/D/N=2 bins", "SetScale/P x 0,2,bins", "Histogram/B={0,2,2}/DEST=h w")
        self.do("Histogram/A/DEST=h w, bins")
        self.assertEqual(self.curve("h"), ([4, 4], [0, 2]))
        self.assertEqual(self.curve("bins")[0], [0, 0])

    def test_other_bins_are_refused_and_the_counts_stay(self) -> None:
        self.do("Histogram/B={0,1,4} w, h")
        for bins in ("/B={1,1,4}", "/B={0,1,3}", "/B={0,2,4}", "/B={0,1.01,4}", "/B=1", "/B=3", "/B=4"):
            with self.subTest(bins=bins):
                self.assertIn("Histogram: 'h' has other bins (4 from 0, each 1 wide)", self.do(f"Histogram/A{bins} w, h"))
                self.assertEqual(self.curve("h"), ([1, 1, 1, 1], [0, 1, 2, 3]))
        self.assertIn("/P makes them a density", self.do("Histogram/A/P w, h"))
        self.assertEqual(self.curve("h")[0], [1, 1, 1, 1])

    def test_many_bins_far_from_zero_are_the_same_bins(self) -> None:
        bins = "/B={70000,0.01,200000}"
        for flags in ("", "/C"):
            self.do("Make/O/D/N=4 far=70000.005+500*p", f"Histogram{flags}{bins}/DEST=h far", f"Histogram/A{bins}/DEST=h far")
            counts = np.array(self.curve("h")[0])
            self.assertEqual((counts.max(), counts.sum()), (2, 8))

    def test_a_first_histogram_has_nothing_to_add_to(self) -> None:
        self.do("Histogram/A/B={0,1,4} w, new", "Make/D/N=9 empty", "Histogram/A/B={0,1,4} w, empty")
        for name in ("new", "empty"):
            self.assertEqual(self.curve(name), ([1, 1, 1, 1], [0, 1, 2, 3]))

    def test_centres_and_edges(self) -> None:
        centres = [0.5, 1.5, 2.5, 3.5]
        for flags in ("/C", "", "/C/B={0,1,4}", "/B={0,1,4}", "/B=2"):
            with self.subTest(flags=flags):
                self.do("Histogram/C/B={0,1,4}/DEST=h w", f"Histogram/A{flags} w, h", f"Histogram/A{flags} w, h")
                self.assertEqual(self.curve("h"), ([3, 3, 3, 3], centres))
        # Edges first, centres asked for later.
        self.do("Histogram/B={0,1,4}/DEST=h w", "Histogram/A/C w, h", "Histogram/A/C w, h")
        self.assertEqual(self.curve("h"), ([3, 3, 3, 3], centres))
        # A copy knows it too; a new scale gives edges again, as Igor takes it.
        self.do("Duplicate h, g", "Histogram/A w, g", "h=0", "SetScale/P x 0,1,h", "Histogram/A w, h")
        self.assertEqual(self.curve("g"), ([4, 4, 4, 4], centres))
        self.assertEqual(self.curve("h"), ([1, 1, 1, 1], [0, 1, 2, 3]))

    def test_centres_of_narrow_bins_at_large_times(self) -> None:
        # Seconds since 1970 in bins of 10 ms: X is rounded by 1e-7 s.
        self.do("Make/D/N=8 t=1.7e9+0.0025+0.005*p")
        for flags in ("", "/C/B={1.7e9,0.01,4}"):
            with self.subTest(flags=flags):
                self.do("Histogram/C/B={1.7e9,0.01,4}/DEST=ht t", f"Histogram/A{flags} t, ht")
                self.assertEqual(self.curve("ht")[0], [4, 4, 4, 4])

    def test_centres_stay_without_counts(self) -> None:
        self.do("Histogram/C/B={0,1,4}/DEST=h w", "h = 0", "Histogram/A w, h")
        self.assertEqual(self.curve("h"), ([1, 1, 1, 1], [0.5, 1.5, 2.5, 3.5]))

    def test_centres_after_saving(self) -> None:
        self.do("Histogram/C/B={0,1,4}/DEST=h w")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan_014.nxs"
            save_experiment_hdf5(self.experiment, path)
            self.start(load_experiment_hdf5(path))
        self.do("Histogram/A w, h")
        self.assertEqual(self.curve("h"), ([2, 2, 2, 2], [0.5, 1.5, 2.5, 3.5]))

    def test_one_bin_keeps_its_width(self) -> None:
        for flags in ("", "/C"):
            self.do(f"Histogram{flags}/B={{0,4,1}}/DEST=h w", "Histogram/A w, h")
            self.assertEqual(self.curve("h")[0], [8])


class OneLayerFlipped(ConsoleCase):
    def test_only_the_layer_asked_for_or_none(self) -> None:
        for shape, layer, right in (
            ("3,2", 0, True), ("3,2", 1, False), ("3,2,2", 0, True), ("3,2,2", 1, True), ("3,2,2", 9, False),
            ("3,2,2", -1, False), ("3,2,2,2", 0, False), ("3,2,2,2", 9, False),
        ):
            for how, axis in (("flipRows", -1), ("flipCols", -2)):
                with self.subTest(shape=shape, layer=layer, how=how):
                    self.do(f"Make/O/D/N=({shape}) Fe=p+10*q+100*r+1000*s")
                    expected = self.item("Fe").full_stack.data.copy()
                    said = self.do(f"ImageTransform/P={layer} {how} Fe")
                    if right:
                        expected[layer] = np.flip(expected[layer], axis)
                    self.assertEqual("ImageTransform" in said, not right)
                    np.testing.assert_array_equal(self.item("Fe").full_stack.data, expected)

    def test_without_a_layer_all_of_them(self) -> None:
        for shape in ("3,2", "3,2,2", "3,2,2,2"):
            for how, axis in (("flipRows", -1), ("flipCols", -2)):
                with self.subTest(shape=shape, how=how):
                    self.do(f"Make/O/D/N=({shape}) Fe=p+10*q+100*r+1000*s")
                    before = self.item("Fe").full_stack.data.copy()
                    self.assertEqual(self.do(f"ImageTransform {how} Fe"), "")
                    np.testing.assert_array_equal(self.item("Fe").full_stack.data, np.flip(before, axis))


class OnePoint(ConsoleCase):
    def test_in_points_it_is_one_wide(self) -> None:
        for step in (1, 5, -2):
            self.do("Make/O/D/N=1 w=3", f'SetScale/P x 10,{step},"eV",w')
            for flags, right in (("/P", [3]), ("/P/METH=2", [0, 3]), ("", [3 * step]), ("/METH=2", [0, 3 * step])):
                with self.subTest(step=step, flags=flags):
                    self.do(f"Integrate{flags} w/D=sum1")
                    self.assertEqual(self.curve("sum1")[0], right)


class SpectraOfARegion(ConsoleCase):
    def test_they_are_the_statistics_of_each_layer(self) -> None:
        self.session.add(np.array([[0, 0, 1], [0, 0, 1]]), name="mask")
        for bad in (np.nan, np.inf, -np.inf):
            layers = [[[1, 3, 100], [bad, 5, 100]], [[2, 4, 100], [6, bad, 100]], [[bad, bad, 1], [bad, bad, 1]]]
            self.session.add(np.array(layers, dtype=float), name="Fe")
            for region in ("/R=mask", "/G={0,1,0,1}"):
                with self.subTest(bad=bad, region=region):
                    self.do(f"ImageStats/BEAM{region} Fe")
                    for name, right in (("Avg", [3, 4, np.nan]), ("Max", [5, 6, np.nan]), ("Min", [1, 2, np.nan])):
                        np.testing.assert_array_equal(self.item(f"W_ISBeam{name}").profile.values, right)
            self.do("KillWaves Fe")


class AveragesBesideABrightPixel(ConsoleCase):
    def test_a_window_knows_only_its_own_pixels(self) -> None:
        for size in (3, 5):
            for place in ((2, 2), (2, 8), (8, 2), (8, 8)):
                image = np.ones((11, 11))
                image[place] = 1e20
                rows, columns = np.indices(image.shape)
                near = np.maximum(abs(rows - place[0]), abs(columns - place[1])) <= size // 2
                with self.subTest(size=size, place=place):
                    self.session.add(image.copy(), name="Fe")
                    self.do(f"MatrixFilter/N={size} avg Fe")
                    stack = ImageStack(image[None], name="Co")
                    average = apply_image_filter(stack, method="average", size=size, passes=1).data[0]
                    flat = remove_background_by_flattening(stack, size=size, passes=1, method="average").data[0]
                    np.testing.assert_allclose(self.item("Fe").full_stack.data[0][~near], 1.0, rtol=1e-12)
                    np.testing.assert_allclose(average[~near], 1.0, rtol=1e-12)
                    np.testing.assert_allclose(flat[~near], 0.0, atol=1e-12)
                    self.do("KillWaves Fe")

    def test_it_is_the_mean_of_the_window(self) -> None:
        image = np.random.default_rng(2).normal(1000.0, 30.0, (9, 12))
        for size in (1, 2, 3, 4, 7, 31):
            before = size // 2
            padded = np.pad(image, (before, size - 1 - before), mode="edge")
            right = [[padded[y : y + size, x : x + size].mean() for x in range(12)] for y in range(9)]
            np.testing.assert_allclose(local_average(image, size), right, rtol=1e-12)


class LayersKeepWhatIsTheirs(ConsoleCase):
    """Energies and exposures go with the images they were recorded with."""

    def scan(self) -> None:
        stack = ImageStack(np.arange(4.0)[:, None, None] * np.ones((4, 6, 8)), name="Fe")
        stack.data_array.attrs.update({
            "Camera Exposure": {"value": [1.0, 2.0, 3.0, 4.0], "units": "s"},
            "user_metadata": {"Photon Energy": {"value": [700.0, 710.0, 720.0, 730.0], "units": "eV"}},
        })
        self.start(Experiment())
        self.experiment.add_stack(stack)

    def recorded(self, name: str = "Fe") -> tuple[list, list | None]:
        stack = self.item(name).full_stack
        attrs = stack.data_array.attrs
        return (
            [photon_energy_from_metadata(attrs, (index, stack.n_images)) for index in range(stack.n_images)],
            attrs.get("Camera Exposure", {}).get("value"),
        )

    def test_points_inserted_none(self) -> None:
        for command in ("InsertPoints/M=2 1,0,", "InsertPoints/M=2 9,0,", "InsertPoints 1,-2,", "DeletePoints/M=2 1,0,"):
            with self.subTest(command):
                self.scan()
                self.assertEqual(self.do(f"{command} Fe"), "")
                self.assertEqual(self.recorded(), ([700.0, 710.0, 720.0, 730.0], [1.0, 2.0, 3.0, 4.0]))
                self.assertEqual(self.item("Fe").full_stack.data.shape, (4, 6, 8))

    def test_layers_reshaped_out_of_others(self) -> None:
        # Half the pixels a layer: the last one holds pixels of the second image, and was still said to be at 730 eV.
        for size, kept in (("(4,6,4)", False), ("(6,6,4)", False), ("(6,8,4)", True), ("(8,6,4)", True)):
            with self.subTest(size):
                self.scan()
                said = self.do(f"Redimension/E=1/N={size} Fe")
                self.assertEqual(self.recorded(), ([700.0, 710.0, 720.0, 730.0], [1.0, 2.0, 3.0, 4.0]) if kept else ([None] * 4, None))
                self.assertEqual("have pixels of other layers now" in said, not kept)
        self.scan()
        self.do("Redimension/N=(4,6,4) Fe")  # cut, not reshaped
        self.assertEqual(self.recorded()[1], [1.0, 2.0, 3.0, 4.0])

    def test_scans_of_4d_data_joined_along_the_energies(self) -> None:
        # The second scan was labelled by going on with the steps of the first: 715 eV was called 703.
        for start, step in ((703, 1), (710, 2), (715, -2)):
            with self.subTest(start=start):
                self.start(Experiment())
                for name, first, delta in (("Fe", 700, 1), ("Co", start, step)):
                    self.do(f"Make/D/N=(4,3,3,2) {name}={first}+({delta})*r+1000*s", f'SetScale/P z {first},{delta},"eV",{name}')
                    self.item(name).full_stack.data_array.attrs["Camera Exposure"] = {"value": [start, 2.0, 3.0], "units": "s"}
                self.assertEqual(self.do("Concatenate/NP=2 {Fe,Co}, joined"), "")
                joined = self.item("joined").full_stack
                energies = [700.0, 701.0, 702.0, *(start + step * np.arange(3.0))]
                self.assertEqual(joined.z_coords.tolist(), energies)
                self.assertEqual(joined.axis_units("z"), "eV")
                np.testing.assert_array_equal(joined.data[:, :, 0, 0], [energies, np.add(energies, 1000)])
                self.assertEqual(joined.data_array.attrs["Camera Exposure"]["value"], [start, 2.0, 3.0] * 2)

    def test_chunks_that_follow_as_layers(self) -> None:
        # With other numbers of layers the chunks come one after the other, and each has the energies of its wave.
        for first, chunks in (("(4,3,3,2)", 2), ("(4,3,3)", 1)):
            for command in ("Concatenate", "Concatenate/NP"):
                with self.subTest(first=first, command=command):
                    self.start(Experiment())
                    for name, size, start, step in (("Fe", first, 700, 1), ("Co", "(4,3,5,2)", 715, -2)):
                        self.do(f"Make/D/N={size} {name}={start}+({step})*r", f'SetScale/P z {start},{step},"eV",{name}')
                        layers = self.item(name).full_stack.n_images
                        self.item(name).full_stack.data_array.attrs["Camera Exposure"] = {
                            "value": [start + step * layer for layer in range(layers)], "units": "s",
                        }
                    self.assertEqual(self.do(f"{command} {{Fe,Co}}, joined"), "")
                    joined = self.item("joined").full_stack
                    energies = [700, 701, 702] * chunks + [715, 713, 711, 709, 707] * 2
                    self.assertEqual(joined.data[:, 0, 0].tolist(), energies)
                    self.assertEqual(joined.z_coords.tolist(), energies)
                    self.assertEqual(joined.data_array.attrs["Camera Exposure"]["value"], energies)

    def test_two_new_waves_of_one_name(self) -> None:
        for names in ("a;b;a;d;", "a;b;A;d;"):
            with self.subTest(names):
                self.scan()
                self.assertIn("one name twice", self.do(f'SplitWave/NAME="{names}" Fe'))
                self.assertEqual([item.name for item in self.experiment.items()], ["Fe"])
        self.assertEqual(self.do('SplitWave/NAME="a;b;c;d;a;" Fe'), "")  # the fifth is not needed
        self.assertEqual([item.name for item in self.experiment.items()], ["Fe", "a", "b", "c", "d"])


class SlopesAndOrders(ConsoleCase):
    """Differentiate where X turns back, Sort by very large whole numbers."""

    def slopes(self, x: list, command: str) -> tuple[list, str]:
        self.start(Experiment())
        y = 10 + 3 * np.array(x, dtype=float)
        y[3] += 0.01
        for name, values in (("Fe", y), ("field", np.array(x, dtype=float))):
            self.experiment.add_profile(xr.DataArray(values, dims=("x",)), name=name, kind="line profile")
        said = self.do(f"{command}/X=field/D=slope")
        return self.item("slope").profile.values.round(3).tolist(), said

    def test_no_slope_where_x_turns_back(self) -> None:
        nan = np.nan
        for x, command, wanted in (
            ([0, 1, 2, 1.00001, 0], "Differentiate Fe", [3, 3, nan, 3, 3.01]),  # (-997 at the turn)
            ([0, 1, 2, 1, 0], "Differentiate Fe", [3, 3, nan, 3, 3.01]),
            ([0, 1, 2, 2, 3], "Differentiate Fe", [3, 3, nan, nan, 2.99]),
            ([0, 1, 2, 2, 3], "Differentiate/METH=1 Fe", [3, 3, nan, 2.99, 2.99]),
            ([0, 1, 2, 2, 3], "Differentiate/METH=2 Fe", [3, 3, 3, nan, 2.99]),
            ([0, 1, 2, 1, 0], "Differentiate/METH=1 Fe", [3, 3, 2.99, 3.01, 3.01]),  # from a point to the next there is one
        ):
            with self.subTest(x=x, command=command):
                found, said = self.slopes(x, command)
                np.testing.assert_allclose(found, wanted, atol=1e-9)
                count = int(np.isnan(wanted).sum())
                self.assertEqual(said.count(f"no derivative (NaN) at {count} of the 5 X values of 'Fe'"), 1 if count else 0)
        for x in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [0, 1, 3, 3.5, 9]):
            found, said = self.slopes(x, "Differentiate Fe")
            self.assertEqual((said, np.isnan(found).any()), ("", False))

    def test_times_in_nanoseconds_as_keys(self) -> None:
        # In double precision all of them were the same, and the waves stayed as they were.
        offsets = [3, 1, 0, 2]
        for kind in (np.int64, np.uint64):
            for origin in (0, 2**53, 1_700_000_000_000_000_000):
                with self.subTest(kind=kind, origin=origin):
                    self.start(Experiment())
                    times = np.array([origin + offset for offset in offsets], dtype=kind)
                    for name, values in (("time", times), ("counts", np.array(offsets) * 10.0), ("second", np.arange(4.0))):
                        self.experiment.add_profile(xr.DataArray(values, dims=("x",)), name=name, kind="line profile")
                    self.assertEqual(self.do(
                        "Duplicate counts, rising, falling, byindex", "Sort {time,second}, rising", "Sort/R time, falling",
                        "MakeIndex time, order", "IndexSort order, byindex",
                    ), "")
                    self.assertEqual(self.curve("rising")[0], [0, 10, 20, 30])
                    self.assertEqual(self.curve("byindex")[0], [0, 10, 20, 30])
                    self.assertEqual(self.curve("falling")[0], [30, 20, 10, 0])


if __name__ == "__main__":
    unittest.main()
