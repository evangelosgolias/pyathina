"""Maps of angles joined, parts of an area, references and stray pixels: from a review of 1.81.6."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina import chunks
from pyathina.complex_data import part_stack
from pyathina.experiment import Experiment
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    EmptyLayers,
    angle_period,
    average_layers,
    average_stack,
    centre_stack_histograms,
    histogram_has_two_peaks,
    insert_stack_data,
    normalize_stack_by_stack,
    one_turn_note,
    unlike_values,
)
from pyathina.io import import_remarks, load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.stxm import match_i0_spectrum
from tests.test_4d import AppUITests as _AppUITests
from tests.test_console_steps import _Console, stack_of
from tests.test_xy_curves import ConsoleTests as _CurveConsole


def row(values, name="a", units="deg") -> ImageStack:
    """One image, each of its three rows ``values``."""
    stack = ImageStack(np.tile(np.asarray(values, dtype=np.float64), (1, 3, 1)), name=name)
    stack.data_array.attrs["units"] = units
    return stack


def unwrapped(values) -> ImageStack:
    waves = ImageStack(np.exp(1j * np.zeros((1, 3, len(values)))), name="w")
    phase = part_stack(waves, "phase", degrees=False, unwrap=True)
    return ImageStack.from_xarray(phase.data_array.copy(data=np.tile(np.asarray(values, float), (1, 3, 1))), name="u")


def made(stacks) -> ImageStack:
    experiment = Experiment()
    return experiment.stack_items(
        [experiment.add_stack(stack, name=f"n{i}").item_id for i, stack in enumerate(stacks)], name="made"
    ).stack


def around(test, values, wanted, period=360.0) -> None:
    apart = np.abs((np.asarray(values) - np.asarray(wanted) + period / 2) % period - period / 2)
    test.assertLess(float(apart.max()), 1e-9 * period, values)


class JoinedAnglesTests(unittest.TestCase):
    def test_a_map_to_180_beside_one_to_360(self) -> None:
        # 179° and -179° averaged to 0° because another column held 359°.
        for units, scale in (("deg", 1.0), ("rad", np.pi / 180)):
            for other in (-1.0, 359.0, 358.0):
                first, second = (row(np.multiply(v, scale), units=units) for v in ([179.0, other], [-179.0, -1.0]))
                wanted = np.multiply([180.0, (other + -1.0 - (360.0 if other > 0 else 0.0)) / 2], scale)
                for pair in ([first, second], [second, first]):
                    with self.subTest(units=units, other=other, first=pair[0] is first):
                        labels = {"stacked_images": ["a", "b"], "stacked_sources": [{}, {}]}
                        for mean in (
                            chunks.reduce_chunks(chunks.combine_stacks(pair, name="c")),
                            average_stack(made(pair)),
                            average_stack(insert_stack_data(pair[0], [pair[1]], index=1, **labels)),
                        ):
                            around(self, mean.data[0, 0], wanted, 360.0 * scale)
        turned = made([row([179.0, 359.0]), row([-179.0, -1.0])])
        np.testing.assert_allclose(turned.data[:, 0], [[179.0, 359.0], [181.0, 359.0]])
        self.assertEqual(one_turn_note([row([179.0, 359.0]), row([-179.0])]), ", all angles from 0 to 360°")
        self.assertEqual(
            one_turn_note([row([-3.0], units="rad"), row([6.0], units="rad")]), ", all angles from -π to π"
        )

    def test_what_stays_as_it_is(self) -> None:
        # Maps in one range, a phase that goes on from image to image, other values.
        for first, second, units in (
            ([-179.0, 20.0], [179.0, 3.0], "deg"), ([0.0, 360.0], [10.0, np.nan], "deg"),
            ([0.0, 300.0], [290.0, 600.0], "deg"), ([30.0, 380.0], [-20.0, 5.0], "deg"), ([-5.0, 900.0], [3.0, 4.0], "A"),
        ):
            with self.subTest(first=first, units=units):
                pair = [row(first, units=units), row(second, units=units)]
                self.assertEqual(one_turn_note(pair), "")
                np.testing.assert_array_equal(made(pair).data[:, 0], [first, second])
                np.testing.assert_array_equal(chunks.combine_stacks(pair, name="c").data[:, 0, 0], [first, second])

    def test_unwrapped_phases(self) -> None:
        # Joined they are still amounts: 0.3 and 5.9 rad averaged to 6.24 rad.
        pair = [unwrapped([0.3, 0.4]), unwrapped([5.9, 6.0])]
        for joined in (made(pair), made([made(pair), pair[0], pair[1]])):
            self.assertIsNone(angle_period(joined))
            np.testing.assert_allclose(average_stack(joined).data[0, 0], [3.1, 3.2])
        # Beside angles that wrap no mean suits both, and the order must not choose one.
        mixed = [unwrapped([3.1, 3.1]), row([-3.1, -3.1], units="rad")]
        for pair in (mixed, mixed[::-1]):
            self.assertIn("unwrapped phase", unlike_values(pair))
            for joined, mean in (
                (combined := chunks.combine_stacks(pair, name="c"), chunks.reduce_chunks(combined)),
                (stack := made(pair), average_stack(stack)),
            ):
                self.assertFalse(joined.data_array.attrs.get("units"))
                np.testing.assert_allclose(mean.data, 0.0, atol=1e-12)


class ChunkStatusTests(_AppUITests):
    def test_the_status_says_what_mean_it_was(self) -> None:
        w = self.window
        w._suppress_close_save_prompt = True
        # Each chunk stays within one turn, all together do not: an ordinary mean.
        for name, second, circular in (("Fe", -179.0, True), ("Co", 600.0, False)):
            stack = ImageStack.from_chunks([row([179.0, 100.0]), row([second, second])], name=name)
            item = w.add_stack_to_experiment(stack)
            w.display_experiment_item(item)
            w._set_active_window(item)
            w.reduce_active_chunks("mean")
            result = self.items_named(f"{name}_tavg")[0].full_stack
            record = result.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual("circular" in w.statusBar().currentMessage(), circular)
            self.assertEqual(record.get("mean") == "circular", circular)
            around(self, result.data[0, 0, 0], 180.0 if circular else 389.5)


    def test_the_ways_that_join_say_it(self) -> None:
        w = self.window
        w._suppress_close_save_prompt = True

        def added(values, name):
            item = w.experiment.get(w.add_stack_to_experiment(row(values, name)))
            w.display_experiment_item(item)
            w._set_active_window(item)
            return item

        first, second = added([179.0, 359.0], "A"), added([-179.0, -1.0], "B")
        w.make_transient_stack_from_selected([first.item_id, second.item_id])
        self.assertIn("all angles from 0 to 360°", w.statusBar().currentMessage())
        # Unpack: each source keeps its own range.
        w._set_active_window(self.items_named("ath_tr_stack")[0])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            w.unpack_active_stack_to_sources()
        self.assertIn("the angles in the range of each source", w.statusBar().currentMessage())
        np.testing.assert_allclose(first.stack.data[0, 0], [179.0, 359.0])
        np.testing.assert_allclose(second.stack.data[0, 0], [-179.0, -1.0])

    def test_files_opened_as_one_stack(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for wrapped in (True, False):
                files = [Path(folder, f"scan_{wrapped}_{number}.h5") for number in (1, 2)]
                pair = [row([179.0, 359.0]), row([-179.0, -1.0] if wrapped else [181.0, 3.0])]
                with patch("pyathina.io.load_stack_auto", side_effect=pair):
                    for file in files:
                        file.touch()
                    stack = load_stacks_from_files(files)
                np.testing.assert_allclose(stack.data[1, 0], [181.0, 359.0 if wrapped else 3.0])
                self.assertEqual("the angles of all files are now from 0 to 360°" in import_remarks([stack]), wrapped)

    def test_one_i0_image(self) -> None:
        # One image is I₀ for every layer, whatever energy it was taken at: for a stack and for an image.
        w = self.window
        w._suppress_close_save_prompt = True
        i0 = w.experiment.get(w.add_stack_to_experiment(stack_of(np.full((1, 3, 4), 100.0), "I0", [704.8], "eV")))
        for energies in ([705.0], [705.0, 706.0]):
            data = stack_of(np.full((len(energies), 3, 4), 50.0), "Fe", energies, "eV")
            item = w.experiment.get(w.add_stack_to_experiment(data))
            with patch.object(w.processing, "stxm_i0_dataset_id", return_value=i0.item_id):
                np.testing.assert_array_equal(w._stxm_i0_from_dataset(item)[0], i0.stack.data)


class PartsOfAnAreaTests(_CurveConsole):
    def test_two_parts_are_the_whole(self) -> None:
        for name, x, y in (
            ("up_down", [700, 701, 703, 701, 700], [0, 8, 0, 12, 0]), ("down_first", [700, 701, 703, 701, 700], [0, 12, 0, 8, 0]),
            ("twice", [700, 700, 701, 701, 703, 703], [1, -1, 8, 12, 0, 0]),  # plus and minus at each energy
            ("twice_down", [703, 703, 701, 701, 700, 700], [0, 0, 12, 8, 1, -1]),
            ("four", [700, 701, 703, 701, 700, 701, 703], [0, 6, 0, 14, 0, 10, 0]),
        ):
            axis = xr.DataArray(np.array(x, float), dims="x", attrs={"units": "eV", "long_name": "Energy"})
            self.experiment.add_profile(
                xr.DataArray(np.array(y, float), dims="x", coords={"x": axis}), name=name, kind="Text spectrum"
            )
            for place in (700.25, 701, 702.9):
                with self.subTest(name, place=place):
                    said = self.run_lines(
                        f"Print area({name}), faverage({name}), area({name},700,{place})+area({name},{place},703)"
                    )
                    np.testing.assert_allclose([float(one) for one in said.split()], [15.0, 5.0, 15.0], rtol=1e-6)


    def test_a_step_in_a_curve_that_goes_one_way(self) -> None:
        # Two values at one x are no mean there: the box had 1.5.
        for name, x, y, whole in (
            ("box", [0, 1, 1, 2, 2, 5], [0, 0, 1, 1, 0, 0], 1.0), ("step", [0, 1, 1, 3], [0, 0, 1, 1], 2.0),
            ("meet", [0, 1, 1, 3], [0, 8, 12, 0], 16.0), ("three", [0, 1, 1, 1, 3], [0, 8, 99, 12, 0], 16.0),
        ):
            for units, label in (("eV", "Energy"), ("s", "time")):
                for way in (1, -1):
                    axis = xr.DataArray(np.array(x, float)[::way], dims="x", attrs={"units": units, "long_name": label})
                    curve = f"{name}{units}{'back' if way < 0 else ''}"
                    self.experiment.add_profile(
                        xr.DataArray(np.array(y, float)[::way], dims="x", coords={"x": axis}), name=curve, kind="Text spectrum"
                    )
                    for place in (0.5, 1, 2):
                        with self.subTest(curve, place=place):
                            said = self.run_lines(f"Print area({curve}), area({curve},0,{place})+area({curve},{place},{x[-1]})")
                            np.testing.assert_allclose([float(one) for one in said.split()], [whole, whole], rtol=1e-6)


class ReferenceTests(_Console, unittest.TestCase):
    def test_a_range_of_layers_is_their_average(self) -> None:
        random = np.random.default_rng(3)
        source = ImageStack(np.full((2, 3, 4), 90.0), name="Fe")
        for units in ("", "deg", "rad"):
            values = random.uniform(80.0, 100.0, (4, 3, 4)) if not units else random.uniform(-3.0, 3.0, (4, 3, 4))
            values[1, 0, 0] = np.nan  # a pixel missing, and a layer without any value
            values[2] = np.nan
            reference = ImageStack(values, name="ref")
            reference.data_array.attrs["units"] = units
            empty = EmptyLayers()
            got = normalize_stack_by_stack(source, reference, layers=(0, 3), empty=empty).data
            np.testing.assert_allclose(got, 90.0 / np.broadcast_to(average_layers(reference).data, got.shape))
            self.assertTrue(np.isnan(got[:, 0, 0]).all())
            self.assertEqual(np.count_nonzero(np.isnan(got)), 2)
            self.assertEqual(empty.note(), "; layer 2 has no values")
        # Named by their own numbers, and once for all chunks.
        names = EmptyLayers()
        for _chunk in range(3):
            normalize_stack_by_stack(source, reference, layers=(1, 3), empty=names)
        self.assertEqual(names.note(), "; layer 2 has no values")
        # 179° and -179° divided by 0°.
        reference = stack_of(np.stack([np.full((3, 4), 179.0), np.full((3, 4), -179.0)]), "ref")
        reference.data_array.attrs["units"] = "deg"
        np.testing.assert_allclose(normalize_stack_by_stack(source, reference, layers=(0, 1)).data, 0.5)

    def test_the_console_names_the_layers_left_out(self) -> None:
        self.experiment.add_stack(stack_of(np.full((2, 3, 4), 90.0), "Fe"))
        self.experiment.add_stack(stack_of(np.stack([np.full((3, 4), 45.0), np.full((3, 4), np.nan)]), "ref"))
        for name, values in (("a", 179.0), ("b", -179.0), ("c", 359.0)):
            image = stack_of(np.full((1, 3, 4), values), name)
            image.data_array.attrs["units"] = "deg"
            self.experiment.add_stack(image)
        self.assertIn("MakeStack: all angles from -180 to 180°.", self.line("joined = MakeStack([b, a, c])"))
        np.testing.assert_allclose(self.data("joined")[:, 0, 0], [-179.0, 179.0, -1.0])
        self.assertIn("Normalise: layer 1 has no values in ref.", self.line("ratio = Normalise(Fe, ref, layers=(0, 1))"))
        np.testing.assert_allclose(self.data("ratio"), 2.0)

    def test_one_image_and_a_spectrum_of_one_energy(self) -> None:
        image = stack_of(np.full((1, 3, 4), 100.0), "Fe", np.array([700.0]), "eV")
        for energy, units, right in (
            (700.0, "eV", True), (700.05, "eV", True), (0.7, "keV", True), (900.0, "eV", False), (0.9, "keV", False),
            (701.0, "eV", False),
        ):
            with self.subTest(energy=energy, units=units):
                if right:
                    np.testing.assert_array_equal(match_i0_spectrum([200.0], [energy], units, image), [200.0])
                else:
                    with self.assertRaisesRegex(ValueError, "use one recorded at the image's energy"):
                        match_i0_spectrum([200.0], [energy], units, image)
        image.data_array.coords["z"].attrs["long_name"] = "Kinetic energy"
        with self.assertRaisesRegex(ValueError, "use one over the stack's energies"):
            match_i0_spectrum([200.0], [700.0], "eV", image, name="Binding energy")
        # Times are never the same twice, and go by number.
        timed = stack_of(np.ones((1, 3, 4)), "t", np.array([5.0]), "s")
        np.testing.assert_array_equal(match_i0_spectrum([200.0], [900.0], "s", timed), [200.0])


class HistogramTests(unittest.TestCase):
    def test_an_even_image_with_stray_pixels(self) -> None:
        # One saturated pixel moved an image of 100 counts by 159.6.
        for beside in (0, 1, 40):  # pixels at 99, and as many at 101
            for strays in (0, 1, 2, 60):
                for stray in (65535.0, 0.0, 1e9):
                    with self.subTest(beside=beside, strays=strays, stray=stray):
                        image = np.full((128, 128), 100.0)
                        image.flat[:beside], image.flat[beside : 2 * beside] = 99.0, 101.0
                        image.flat[-strays or image.size :] = stray
                        _result, [shift], _failed = centre_stack_histograms(ImageStack(image[None]))
                        self.assertAlmostEqual(shift, 100.0, delta=0.05)

    def test_even_up_to_rounding(self) -> None:
        image = np.where(np.random.default_rng(0).random((64, 64)) > 0.5, 1.0, np.nextafter(1.0, 2.0))
        image[3, 3] = 65535.0
        self.assertAlmostEqual(centre_stack_histograms(ImageStack(image[None]))[1][0], 1.0, places=9)

    def test_two_peaks_do_not_depend_on_the_direction(self) -> None:
        # Of a large image only every second column was looked at.
        noise = np.random.default_rng(42).normal(size=(768, 1024))
        stripes = noise + np.where(np.arange(1024) % 2, -5.0, 5.0)
        for image, two in ((stripes, True), (stripes.T, True), (noise, False), (noise.T, False)):
            self.assertEqual(histogram_has_two_peaks(image), two)


def load_tests(loader, _tests, _pattern):
    """Only the tests of this file, not those of the classes they build on."""
    suite = unittest.TestSuite()
    for case in (
        JoinedAnglesTests, ChunkStatusTests, PartsOfAnAreaTests, ReferenceTests, HistogramTests,
    ):
        suite.addTests(case(name) for name in vars(case) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
