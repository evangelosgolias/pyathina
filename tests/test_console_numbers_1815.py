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

from pyathina.experiment import Experiment
from pyathina.image_operations import apply_image_filter, local_average, remove_background_by_flattening
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole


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


if __name__ == "__main__":
    unittest.main()
