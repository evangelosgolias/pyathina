"""athina against Igor athina on real measurements.

The data are private and not in the repository, nor is anything here that says
whose they are: they live beside the Igor comparison kit, and these tests run
where that folder is (set ATHINA_REAL_DATA to it elsewhere); otherwise they are
skipped.

* xmcd/: a cut of averaged PEEM images, and Igor athina's XMCD and Interactive
  XMCD of them;
* xmld/: a cut of a stack with 19 light angles from -90 to 90 degrees, and Igor
  athina's 4 x 4 binning of it. Igor's fit maps were not saved; the fit is
  checked against per-pixel linear least squares (and Igor athina's XMLD fit is
  known to be wrong where the two differ, 7 December 2026).
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina import image_operations, xmcd, xmld
from pyathina.models import ImageStack

REAL = Path(
    os.environ.get(
        "ATHINA_REAL_DATA",
        Path(__file__).resolve().parents[2] / "athina-igor-check" / "real",
    )
)


def _load(kind: str) -> tuple[dict, dict]:
    import h5py

    path = next(iter(sorted((REAL / kind).glob(f"real_{kind}_*.h5"))), None)
    if path is None:
        raise unittest.SkipTest(f"no real {kind} data here")
    with h5py.File(path, "r") as handle:
        return {name: np.asarray(handle[name]) for name in handle}, json.loads(handle.attrs["source"])


class RealXMCDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data, cls.source = _load("xmcd")

    def xmcd(self, first: str, second: str) -> np.ndarray:
        stacks = [ImageStack(self.data[name][np.newaxis], name=name) for name in (first, second)]
        return np.asarray(xmcd.calculate_xmcd_stack(*stacks).data[0], dtype=np.float64)

    def test_xmcd_of_two_real_images_as_igor_athina(self) -> None:
        # Igor athina gave the same to float32 rounding (5.7e-8 on the whole
        # 1024 x 1024 images, 21 December 2026).
        found = self.xmcd("cl_649_0", "cr_649_0")
        np.testing.assert_allclose(found, self.data["igor_xmcd"], rtol=0, atol=2e-7)
        a, b = (self.data[name].astype(np.float64) for name in ("cl_649_0", "cr_649_0"))
        np.testing.assert_array_equal(found, (a - b) / (a + b))  # the definition

    def test_interactive_xmcd_of_real_images_as_igor_athina(self) -> None:
        found = self.xmcd("cl_649_0", "cl_649_6")
        np.testing.assert_allclose(found, self.data["igor_ixmcd"], rtol=0, atol=2e-7)


class RealXMLDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data, cls.source = _load("xmld")
        cls.angles = np.deg2rad(cls.data["angles_deg"])

    def binned(self) -> np.ndarray:
        stack = ImageStack(self.data["stack"], name="xmld")
        return np.asarray(image_operations.bin_stack(stack, (1, 4, 4), source_name="xmld").data, dtype=np.float64)

    def least_squares(self, values: np.ndarray, *, fourfold: bool = False):
        """Per pixel, values = a + p cos 2x + q sin 2x (+ r cos 4x): the
        offset, the amplitude hypot(p, q) and the angle of the largest
        signal atan2(q, p)/2, independently of athina."""
        columns = [np.ones_like(self.angles), np.cos(2 * self.angles), np.sin(2 * self.angles)]
        if fourfold:
            columns.append(np.cos(4 * self.angles))
        shape = values.shape[1:]
        solved = np.linalg.lstsq(np.column_stack(columns), values.reshape(len(self.angles), -1), rcond=None)[0]
        a, p, q = (part.reshape(shape) for part in solved[:3])
        return a, np.hypot(p, q), 0.5 * np.arctan2(q, p)

    @staticmethod
    def angle_off(found, reference) -> np.ndarray:
        return np.degrees(np.abs((np.asarray(found) - reference + np.pi / 2) % np.pi - np.pi / 2))

    def test_binning_as_igor_athina(self) -> None:
        binned = self.binned()
        np.testing.assert_allclose(binned, self.data["igor_binned"], rtol=0, atol=1e-7)
        by_hand = self.data["stack"].astype(np.float64)
        by_hand = by_hand.reshape(by_hand.shape[0], -1, 4, by_hand.shape[2] // 4, 4).mean(axis=(2, 4))
        np.testing.assert_array_equal(binned, by_hand)

    def test_the_xmld_map_fit_is_the_least_squares_fit(self) -> None:
        values = self.binned()
        fit = xmld.fit_xmld_map(values, self.angles)
        offset, amplitude, angle = fit.coefficients
        a, k1, k2 = self.least_squares(values)
        np.testing.assert_allclose(offset, a, rtol=0, atol=1e-12)
        np.testing.assert_allclose(amplitude, k1, rtol=0, atol=1e-12)
        self.assertLess(float(self.angle_off(angle, k2).max()), 1e-9)
        self.assertTrue(np.all(fit.success))

    def test_an_iterative_fit_of_a_real_map(self) -> None:
        # A model solved pixel by pixel by the iterative fitter.
        values = self.binned()[:, :12, :12]
        fit = xmld.fit_xmld_map(
            values,
            self.angles,
            fit_function="K0 + K1*cos(2*(x - K2)) + K3*cos(4*x)",
            constraints="K1 >= 0\nK2 > -pi/2\nK2 <= pi/2",
        )
        _a, k1, k2 = self.least_squares(values, fourfold=True)
        np.testing.assert_allclose(fit.coefficients[1], k1, rtol=1e-5, atol=1e-7)
        self.assertLess(float(self.angle_off(fit.coefficients[2], k2).max()), 0.1)


if __name__ == "__main__":
    unittest.main()
