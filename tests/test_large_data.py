"""Large data: what a step works with stays small beside its result, and an
experiment of many datasets is copied without building each one again. (Time
is not measured here: only what is read, copied and compared.)"""

from __future__ import annotations

import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

from pyathina import image_operations, layer_places
from pyathina.analysis import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.band_sharpen import sharpen_array, sharpen_stack
from pyathina.experiment import Experiment
from pyathina.image_operations import apply_image_filter, bin_stack, resample_stack, reverse_stack
from pyathina.models import ImageStack
from pyathina.processing import line_profile_from_image, line_slice_from_stack
from pyathina.profile_operations import _loess_smooth
from pyathina.slice_profiles import area_curve


def noise(shape, dtype=np.float32) -> np.ndarray:
    return np.random.default_rng(4).normal(100.0, 10.0, shape).astype(dtype)


def peak_of(function) -> int:
    """The most memory ``function`` takes at once, its result included."""
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class MemoryTests(unittest.TestCase):
    def test_the_curve_of_a_large_area(self) -> None:
        # The area's pixels on all layers were copied at each step of a drag.
        stack = ImageStack(noise((32, 512, 512)), name="s")
        whole = (-0.5, -0.5, 512.0, 512.0)
        self.assertLess(peak_of(lambda: area_curve(stack, "z", "x", "y", whole)), stack.data.nbytes)
        np.testing.assert_allclose(
            area_curve(stack, "z", "x", "y", whole), stack.data.mean(axis=(1, 2), dtype=np.float64), rtol=1e-12
        )

    def test_the_plane_along_a_line(self) -> None:
        # Each layer was taken as float64 for the few pixels under the line.
        values = noise((2, 1024, 1024))
        start, end = (100.0, 60.0), (900.0, 1000.0)
        self.assertLess(peak_of(lambda: line_slice_from_stack(values, start, end, width_px=5)), values[0].nbytes)

    def test_a_long_line_is_the_same_as_its_pieces(self) -> None:
        # A plane is interpolated exactly, wherever on it a piece begins, and
        # what has no value is left out there as at the start of the line.
        y, x = np.mgrid[:700, :900].astype(np.float64)
        image = 3.0 * x - 2.0 * y
        image[400:403, 500:503] = np.nan
        distance, profile = line_profile_from_image(image, (-20.0, 0.0), (880.0, 720.0), width_px=1)
        along = distance / distance[-1]
        at_x, at_y = -20.0 + 900.0 * along, 720.0 * along
        inside = (at_x >= -0.5) & (at_x <= 899.5) & (at_y >= -0.5) & (at_y <= 699.5)
        np.testing.assert_array_equal(np.isnan(profile), ~inside)
        well = inside & (at_x >= 0.0) & (at_y <= 699.0)
        np.testing.assert_allclose(profile[well], (3.0 * at_x - 2.0 * at_y)[well], atol=1e-9)
        _distance, over = line_profile_from_image(image, (300.0, 401.0), (800.0, 401.0))
        self.assertEqual(np.flatnonzero(np.isnan(over)).tolist(), [200, 201, 202])

    def test_binning(self) -> None:
        stack = ImageStack(noise((40, 256, 256)), name="s")
        size = 2 * stack.data.nbytes  # as float64
        self.assertLess(peak_of(lambda: bin_stack(stack, (2, 2, 2), source_name="s")), 0.5 * size)

    def test_resampling(self) -> None:
        # The layers were made many more before each was made smaller.
        few = ImageStack(noise((5, 256, 256)), name="s")
        size = 2 * few.data.nbytes
        for method in ("nearest", "linear", "cubic"):
            with self.subTest(method):
                self.assertLess(
                    peak_of(lambda method=method: resample_stack(few, (100, 32, 32), method=method, source_name="s")),
                    8.0 * size,
                )

    def test_second_derivative_and_curvature(self) -> None:
        stack = ImageStack(noise((40, 512, 512)), name="s")
        size = 2 * stack.data.nbytes  # of the result
        for method, axes in (("second", ("x",)), ("curvature2d", ("x", "y")), ("second", ("z",))):
            # (The slabs of larger data, for data of 80 MB.)
            with self.subTest(method, axes=axes), patch.object(image_operations, "SLAB_BYTES", 2**22):
                self.assertLess(peak_of(lambda method=method, axes=axes: sharpen_stack(stack, method, axes)), 3.2 * size)


class SameNumbersTests(unittest.TestCase):
    def test_the_order_of_the_axes_changes_no_resampled_value(self) -> None:
        stack = ImageStack(noise((6, 40, 50), np.float64), name="s")
        for method in ("nearest", "linear", "cubic"):
            with self.subTest(method):
                at_once = resample_stack(stack, (11, 23, 80), method=method, source_name="s").data
                step = stack
                for shape in ((11, 40, 50), (11, 23, 50), (11, 23, 80)):
                    step = resample_stack(step, shape, method=method, source_name="s")
                np.testing.assert_allclose(at_once, step.data, rtol=1e-12)

    def test_each_layer_has_its_own_curvature(self) -> None:
        # Layer by layer: a flat layer stays 0, a dim one is not scaled by a bright one.
        bright = noise((1, 30, 40), np.float64)[0]
        stack = np.stack([bright, 0.01 * bright, np.full((30, 40), 7.0)])
        for method, axes in (("curvature", (2,)), ("curvature2d", (2, 1))):
            with self.subTest(method):
                result = sharpen_array(stack, method, axes)
                for layer in (0, 1):
                    np.testing.assert_array_equal(result[layer], sharpen_array(stack[layer], method, tuple(axis - 1 for axis in axes)))
                np.testing.assert_array_equal(result[2], np.zeros((30, 40)))

    def test_a_filter_of_complex_layers_says_how_far_it_is(self) -> None:
        values = noise((3, 12, 16), np.float64)
        told = []
        result = apply_image_filter(
            ImageStack(values + 1j * values[::-1], name="s"), method="average", size=3, passes=1,
            progress=lambda done, total: told.append((done, total)),
        )
        self.assertEqual(told, [(0, 3), (1, 3), (1, 3), (2, 3), (2, 3), (3, 3)])
        real = apply_image_filter(ImageStack(values, name="s"), method="average", size=3, passes=1).data
        np.testing.assert_array_equal(result.data, real + 1j * real[::-1])


class WhatIsReadTests(unittest.TestCase):
    def test_loess_looks_at_the_points_near_each_point_only(self) -> None:
        x = np.linspace(0.0, 10.0, 400)
        sizes = []
        real = np.partition

        def partition(values, *args, **kwargs):
            sizes.append(np.size(values))
            return real(values, *args, **kwargs)

        with patch.object(np, "partition", partition):
            smooth = _loess_smooth(x, 3.0 * x + 1.0, span_percent=5.0, robust_iterations=0)
        np.testing.assert_allclose(smooth, 3.0 * x + 1.0, atol=1e-9)
        self.assertLessEqual(max(sizes), 2 * 20)  # 5 % of 400 to each side

    def test_a_flipped_stack_is_compared_up_to_the_first_layer(self) -> None:
        def with_energies(stack: ImageStack, energies) -> ImageStack:
            array = stack.data_array.assign_coords(z=("z", np.asarray(energies), {"units": "eV"}))
            array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = []
            return ImageStack.from_xarray(array, name="s")

        energies = np.arange(700.0, 710.0)
        before = with_energies(ImageStack(noise((10, 8, 9)), name="s"), energies)
        sizes = []
        real = np.array_equal

        def array_equal(one, other, **kwargs):
            sizes.append(np.size(one))
            return real(one, other, **kwargs)

        for after, rescaled in (
            (reverse_stack(before, source_name="s"), False),  # the values went with their layers
            (with_energies(before, energies[::-1]), True),  # the axis was typed the other way round
        ):
            after.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "a step"}]
            with patch.object(np, "array_equal", array_equal):
                layer_places.keep_scale_change(before, after)
            self.assertEqual(layer_places.RESCALED_KEY in layer_places.history(after)[-1], rescaled)
        self.assertEqual(set(sizes), {8 * 9})
        self.assertEqual(len(sizes), 1 + 10)

    def test_a_copy_for_saving_builds_no_dataset_again(self) -> None:
        # 2000 datasets stopped the window for 5 s at every autosave.
        experiment = Experiment()
        items = [experiment.add_stack(ImageStack(noise((3, 4, 5)), name=f"image {index}")) for index in range(4)]
        items[1].stack.data_array.attrs["note"] = {"text": ["first"]}
        items[2].stack.data_array.coords["z"].attrs["units"] = "eV"
        built = []
        real = ImageStack.__post_init__

        def post_init(stack) -> None:
            built.append(stack)
            real(stack)

        for copy_arrays in (True, False):
            with self.subTest(copy_arrays=copy_arrays), patch.object(ImageStack, "__post_init__", post_init):
                snapshot = experiment.snapshot(copy_arrays=copy_arrays)
                self.assertEqual(built, [])
                for item in items:
                    copy = snapshot.get(item.item_id)
                    for old, new in ((item.stack, copy.stack), (item.original_stack, copy.original_stack)):
                        self.assertTrue(new.data_array.identical(old.data_array))
                        self.assertEqual((new.name, new.source_path, new.chunk_info), (old.name, old.source_path, None))
                        self.assertIs(new.data, new.data_array.data)
                        self.assertEqual(np.shares_memory(new.data, old.data), not copy_arrays)
                # What is written then does not change with the open experiment.
                copy = snapshot.get(items[1].item_id).stack.data_array
                items[1].stack.data_array.attrs["note"]["text"].append("second")
                self.assertEqual(copy.attrs["note"], {"text": ["first"]})
                items[1].stack.data_array.attrs["note"]["text"].pop()

    def test_a_copy_has_the_attributes_of_its_axes_to_itself(self) -> None:
        # Those inside others (a list of a file's own) were one with the source's.
        stack = ImageStack(noise((3, 4, 5)), name="image")
        stack.data_array.coords["z"].attrs["points"] = {"measured": [700.0]}
        kept = stack.data.copy()
        kept.setflags(write=False)
        for name, copy in (
            ("copy", stack.copy()), ("owned_copy", stack.owned_copy()), ("of other values", stack.owned_copy(values=kept)),
        ):
            with self.subTest(name):
                self.assertTrue(copy.data_array.identical(stack.data_array))
                copy.data_array.coords["z"].attrs["points"]["measured"].append(701.0)
                self.assertEqual(stack.data_array.coords["z"].attrs["points"], {"measured": [700.0]})
                copy = getattr(stack, name)() if name != "of other values" else stack.owned_copy(values=kept)
                stack.data_array.coords["z"].attrs["points"]["measured"].append(702.0)
                self.assertEqual(copy.data_array.coords["z"].attrs["points"], {"measured": [700.0]})
                stack.data_array.coords["z"].attrs["points"]["measured"].pop()


if __name__ == "__main__":
    unittest.main()
