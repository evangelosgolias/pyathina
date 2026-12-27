"""Set Equal Lateral Dimensions without Qt: what each dataset loses, and
the crop itself (values, coordinates, layers, chunks, metadata), checked
against values worked out by hand."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.lateral_size import (
    BOTH,
    END,
    START,
    LateralCrop,
    common_lateral_size,
    crop_as_stored,
    crop_laterally,
    lateral_crops,
    lateral_size,
    split_excess,
)
from pyathina.models import ImageStack


def stack_with_coords(values: np.ndarray, name: str = "s") -> ImageStack:
    """x = 10, 10.5, 11, …; y = -3, -1, 1, …; z = 0, 1, …; t = 0, 1, …"""
    dims = ("t", "z", "y", "x")[-values.ndim:]
    coords = {
        "x": 10 + 0.5 * np.arange(values.shape[-1]),
        "y": -3 + 2.0 * np.arange(values.shape[-2]),
        "z": np.arange(values.shape[-3], dtype=float),
    }
    if values.ndim == 4:
        coords["t"] = np.arange(values.shape[0], dtype=float)
    da = xr.DataArray(values, dims=dims, coords=coords, attrs={"units": "counts"})
    da.coords["x"].attrs["units"] = "µm"
    da.coords["y"].attrs["units"] = "µm"
    return ImageStack.from_xarray(da, name=name, source_path="/data/s.h5")


class SplitTests(unittest.TestCase):
    def test_start_end_and_both_ends(self) -> None:
        self.assertEqual(split_excess(5, START), (5, 0))
        self.assertEqual(split_excess(5, END), (0, 5))
        self.assertEqual(split_excess(5, BOTH), (2, 3))  # the odd one at the end
        self.assertEqual(split_excess(4, BOTH), (2, 2))
        self.assertEqual(split_excess(1, BOTH), (0, 1))
        for where in (START, END, BOTH):
            self.assertEqual(split_excess(0, where), (0, 0))
        with self.assertRaises(ValueError):
            split_excess(-1, START)
        with self.assertRaises(ValueError):
            split_excess(3, "middle")

    def test_each_dataset_loses_down_to_the_fewest_x_and_the_fewest_y(self) -> None:
        # (x, y): the fewest x is 500 (second), the fewest y 508 (third).
        sizes = [(512, 510), (500, 512), (506, 508)]
        self.assertEqual(common_lateral_size(sizes), (500, 508))
        target, crops = lateral_crops(sizes, BOTH)
        self.assertEqual(target, (500, 508))
        self.assertEqual(
            crops,
            [
                LateralCrop(x=(6, 6), y=(1, 1)),
                LateralCrop(x=(0, 0), y=(2, 2)),
                LateralCrop(x=(3, 3), y=(0, 0)),
            ],
        )
        self.assertEqual([crop.removed for crop in crops], [(12, 2), (0, 4), (6, 0)])
        _target, at_start = lateral_crops(sizes, START)
        self.assertEqual(at_start[0], LateralCrop(x=(12, 0), y=(2, 0)))
        _target, at_end = lateral_crops(sizes, END)
        self.assertEqual(at_end[1], LateralCrop(x=(0, 0), y=(0, 4)))
        with self.assertRaises(ValueError):
            common_lateral_size([])


class CropTests(unittest.TestCase):
    def test_a_stack_keeps_its_layers_and_its_pixels_keep_x_and_y(self) -> None:
        values = np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5)  # z, y, x
        stack = stack_with_coords(values)
        self.assertEqual(lateral_size(stack), (5, 4))
        cropped = crop_laterally(stack, LateralCrop(x=(1, 2), y=(1, 0)))
        # x: columns 1 and 2 of 0…4 stay; y: rows 1…3 of 0…3.
        np.testing.assert_array_equal(cropped.data, values[:, 1:4, 1:3])
        self.assertEqual(lateral_size(cropped), (2, 3))
        self.assertEqual(cropped.n_images, 2)
        np.testing.assert_allclose(cropped.x_coords, [10.5, 11.0])  # start moves, step kept
        np.testing.assert_allclose(cropped.y_coords, [-1.0, 1.0, 3.0])
        da = cropped.data_array
        self.assertEqual(da.coords["x"].attrs["units"], "µm")
        self.assertEqual(da.attrs["units"], "counts")
        self.assertEqual((cropped.name, cropped.source_path), ("s", "/data/s.h5"))
        # The source is not touched.
        np.testing.assert_array_equal(stack.data, values)
        np.testing.assert_allclose(stack.x_coords, [10, 10.5, 11, 11.5, 12])

    def test_the_same_places_go_from_a_dataset_stored_from_high_to_low(self) -> None:
        stack = stack_with_coords(np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5))
        turned = ImageStack.from_xarray(stack.data_array.isel(x=slice(None, None, -1), y=slice(None, None, -1)), name="t")
        for crop in (LateralCrop(x=(2, 0), y=(1, 0)), LateralCrop(x=(0, 1), y=(0, 2)), LateralCrop(x=(1, 2), y=(0, 1))):
            one, two = crop_laterally(stack, crop), crop_laterally(turned, crop).along(stack)
            np.testing.assert_array_equal(two.x_coords, one.x_coords)
            np.testing.assert_array_equal(two.y_coords, one.y_coords)
            np.testing.assert_array_equal(two.data, one.data)
        # In the order they are stored in, for the record.
        self.assertEqual(crop_as_stored(turned, LateralCrop(x=(1, 2), y=(0, 1))), LateralCrop(x=(2, 1), y=(1, 0)))
        self.assertEqual(crop_as_stored(stack, LateralCrop(x=(1, 2), y=(0, 1))), LateralCrop(x=(1, 2), y=(0, 1)))

    def test_a_2d_image_and_nothing_to_remove(self) -> None:
        values = np.arange(4 * 5, dtype=float).reshape(1, 4, 5)
        stack = stack_with_coords(values)
        same = crop_laterally(stack, LateralCrop(x=(0, 0), y=(0, 0)))
        np.testing.assert_array_equal(same.data, values)
        self.assertIsNot(same.data, stack.data)  # a copy, never shared
        end = crop_laterally(stack, LateralCrop(x=(0, 1), y=(0, 3)))
        np.testing.assert_array_equal(end.data, values[:, :1, :4])
        np.testing.assert_allclose(end.y_coords, [-3.0])

    def test_every_chunk_of_4d_data_is_cropped_alike(self) -> None:
        values = np.arange(3 * 2 * 4 * 5).reshape(3, 2, 4, 5)  # t, z, y, x
        stack = stack_with_coords(values)
        self.assertTrue(stack.is_4d)
        cropped = crop_laterally(stack, LateralCrop(x=(2, 0), y=(1, 1)))
        self.assertTrue(cropped.is_4d)
        np.testing.assert_array_equal(cropped.data, values[:, :, 1:3, 2:5])
        np.testing.assert_allclose(cropped.x_coords, [11.0, 11.5, 12.0])

    def test_complex_values_stay_complex(self) -> None:
        values = (np.arange(12) + 1j * np.arange(12)).reshape(1, 3, 4)
        cropped = crop_laterally(stack_with_coords(values), LateralCrop(x=(1, 1), y=(0, 1)))
        self.assertTrue(np.iscomplexobj(cropped.data))
        np.testing.assert_array_equal(cropped.data, values[:, :2, 1:3])

    def test_no_crop_removes_every_pixel(self) -> None:
        stack = stack_with_coords(np.zeros((1, 4, 5)))
        with self.assertRaises(ValueError):
            crop_laterally(stack, LateralCrop(x=(3, 2), y=(0, 0)))
        with self.assertRaises(ValueError):
            crop_laterally(stack, LateralCrop(x=(0, 0), y=(-1, 0)))


if __name__ == "__main__":
    unittest.main()
