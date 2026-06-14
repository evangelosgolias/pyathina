from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import xarray as xr

from pyAthina.experiment import Experiment
from pyAthina.models import ImageStack
from pyAthina.text_export import export_profile_item_txt
from pyAthina.tiff_export import export_image_item_tiff


class TextExportTests(unittest.TestCase):
    def test_exports_lossless_tiff_stack_with_metadata(self) -> None:
        original = np.arange(
            2 * 2 * 3,
            dtype=np.uint16,
        ).reshape(2, 2, 3)
        data_array = xr.DataArray(
            original,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    [10.0, 20.0],
                    dims=("z",),
                    attrs={"long_name": "energy", "units": "eV"},
                ),
                "y": xr.DataArray(
                    [1.0, 2.0],
                    dims=("y",),
                    attrs={"long_name": "height", "units": "um"},
                ),
                "x": xr.DataArray(
                    [-1.0, 0.0, 1.0],
                    dims=("x",),
                    attrs={"long_name": "position", "units": "um"},
                ),
            },
            attrs={"calibration": np.array([1.5, 2.5])},
            name="intensity",
        )
        experiment = Experiment()
        item = experiment.add_stack(
            ImageStack.from_xarray(
                data_array,
                name="scan",
                source_path="/source/scan.dat",
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.tiff"
            export_image_item_tiff(item, path)
            restored = tifffile.imread(path)
            with tifffile.TiffFile(path) as tiff:
                self.assertEqual(len(tiff.pages), 2)
                metadata = json.loads(tiff.pages[0].description)

        np.testing.assert_array_equal(restored, original)
        self.assertEqual(restored.dtype, original.dtype)
        self.assertEqual(metadata["axes"], "ZYX")
        self.assertEqual(metadata["source_path"], "/source/scan.dat")
        self.assertEqual(metadata["attrs"]["calibration"], [1.5, 2.5])
        self.assertEqual(
            metadata["coordinates"]["x"]["values"],
            [-1.0, 0.0, 1.0],
        )

    def test_exports_profile_as_axis_value_columns(self) -> None:
        profile = xr.DataArray(
            [4.0, 5.0, 6.0],
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 0.5, 1.0],
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "um"},
                )
            },
            attrs={"analysis_type": "line_profile"},
            name="signal",
        )
        experiment = Experiment()
        item = experiment.add_profile(
            profile,
            name="scan_lprof",
            kind="line profile",
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.txt"
            export_profile_item_txt(item, path)
            text = path.read_text(encoding="utf-8")

        self.assertIn('# data_type: "profile"', text)
        self.assertIn('# name: "scan_lprof"', text)
        self.assertIn("distance (um)\tsignal", text)
        self.assertIn("0.5\t5", text)


if __name__ == "__main__":
    unittest.main()
