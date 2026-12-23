"""A wave in the Python console does what a numpy array does, and with the same
numbers: numpy's methods, and functions of numpy, scipy and scikit-image given
the wave itself."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import xarray as xr

from pyathina.wave_console import Wave

IMAGE = np.random.default_rng(0).random((20, 30))
SPECTRUM = np.exp(-np.linspace(-3.0, 3.0, 50) ** 2)
COUNTS = (np.random.default_rng(1).random((40, 40)) * 200).astype(np.uint8)


def wave(values, dims=None) -> Wave:
    return Wave(xr.DataArray(np.array(values), dims=dims), name="w")


def equal(got, want) -> bool:
    if isinstance(want, (tuple, list)):
        return len(got) == len(want) and all(equal(g, w) for g, w in zip(got, want))
    got, want = np.asarray(got), np.asarray(want)
    return got.shape == want.shape and (
        np.allclose(got, want, equal_nan=True) if want.dtype.kind in "biufc" else bool(np.all(got == want))
    )


class MethodsTests(unittest.TestCase):
    CALLS = {
        "reshape": (-1,), "flatten": (), "ravel": (), "argsort": (), "argmax": (), "argmin": (), "max": (), "min": (),
        "mean": (), "std": (), "var": (), "sum": (), "prod": (), "cumsum": (), "cumprod": (), "any": (), "all": (),
        "round": (1,), "clip": (0.2, 0.6), "repeat": (2,), "take": ([0, 3],), "swapaxes": (0, 1), "transpose": (1, 0),
        "squeeze": (), "diagonal": (), "trace": (), "nonzero": (), "tolist": (), "tobytes": (), "astype": (np.float32,),
        "copy": (), "item": (3,), "conj": (), "dot": (np.ones(30),), "argpartition": (3,), "compress": ([True, False],),
    }

    def test_every_method_gives_numpys_numbers(self) -> None:
        for name, args in self.CALLS.items():
            with self.subTest(name):
                self.assertTrue(equal(getattr(wave(IMAGE), name)(*args), getattr(IMAGE, name)(*args)))
        for name in ("max", "min", "mean", "std", "var", "sum", "prod", "cumsum", "cumprod", "any", "all", "argmax", "argmin", "argsort"):
            for axis in (None, 0, 1, -1):
                with self.subTest(name, axis=axis):
                    self.assertTrue(equal(getattr(wave(IMAGE), name)(axis=axis), getattr(IMAGE, name)(axis=axis)))

    def test_none_is_missing(self) -> None:
        public = {name for name in dir(np.ndarray) if not name.startswith("_")}
        w = wave(IMAGE)
        self.assertEqual({name for name in public if not hasattr(w, name)}, {"resize", "setfield", "setflags"})
        self.assertLessEqual(public - {"resize", "setfield", "setflags"}, set(dir(w)))  # Tab offers them
        with self.assertRaisesRegex(AttributeError, "a wave has no 'nonsense'"):
            w.nonsense

    def test_those_in_place_change_the_wave(self) -> None:
        for name, args in (("sort", ()), ("partition", (3,)), ("fill", (2.0,)), ("put", ([0, 5], [7.0, 8.0]))):
            with self.subTest(name):
                w, values = wave(IMAGE), IMAGE.copy()
                self.assertIsNone(getattr(w, name)(*args))
                getattr(values, name)(*args)
                np.testing.assert_array_equal(np.asarray(w), values)
                w, values = wave(IMAGE), IMAGE.copy()  # and a part its wave
                getattr(w[1], name)(*args)
                getattr(values[1], name)(*args)
                np.testing.assert_array_equal(np.asarray(w), values)

    def test_counts_do_not_wrap_around(self) -> None:
        w = wave(np.array([200, 100], np.uint8))
        for made in (w, w.reshape(2, 1), w.ravel(), w.flatten(), w.repeat(1), w.take([0, 1])):
            np.testing.assert_array_equal(np.ravel(made * 2), [400, 200])
        np.testing.assert_array_equal(np.asarray(w.cumsum()), [200, 300])
        self.assertEqual(w.max() + 100, 300)

    def test_axes_are_kept_where_the_points_stay(self) -> None:
        w = Wave(xr.DataArray(IMAGE[:20, :20], dims=("y", "x"), coords={"y": np.arange(20) * 2.0, "x": np.arange(20) * 3.0}))
        self.assertEqual(w.cumsum(axis=0).xr.coords["x"][1], 3.0)
        for turned in (w.T, w.swapaxes(0, 1), w.transpose(1, 0), np.transpose(w), np.swapaxes(w, 0, 1)):
            self.assertEqual(turned.dims, ("x", "y"))  # a square image, the axes with their values
        self.assertEqual(w.take(np.arange(20)[::-1], axis=0).xr.coords, {})  # rows elsewhere: no axes

    def test_by_the_name_of_an_axis_it_is_xarrays(self) -> None:
        w = wave(IMAGE, dims=("y", "x"))
        np.testing.assert_allclose(np.asarray(w.cumsum("y")), IMAGE.cumsum(axis=0))
        np.testing.assert_allclose(np.asarray(w.argmax(dim="x")), IMAGE.argmax(axis=1))


class FunctionsTests(unittest.TestCase):
    def _same(self, function, values) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertTrue(equal(function(wave(values)), function(np.array(values))))

    def test_numpy(self) -> None:
        for name in ("sort", "ravel", "cumsum", "diff", "argsort", "std", "var", "transpose", "ptp", "median", "rot90", "gradient", "prod"):
            with self.subTest(name):
                self._same(getattr(np, name), IMAGE)
        for name in ("polyfit", "convolve", "dot", "interp"):
            with self.subTest(name):
                self._same(lambda x: getattr(np, name)(*((x, x, 1) if name == "polyfit" else (1, x, x) if name == "interp" else (x, x))), SPECTRUM)

    def test_scipy_and_scikit_image(self) -> None:
        from scipy import ndimage, signal
        from skimage import exposure, feature, filters, transform

        for name, function, values in (
            ("gaussian_filter", lambda x: ndimage.gaussian_filter(x, 1.0), IMAGE),
            ("zoom", lambda x: ndimage.zoom(x, 2), IMAGE),
            ("savgol_filter", lambda x: signal.savgol_filter(x, 5, 2), SPECTRUM),
            ("find_peaks", lambda x: signal.find_peaks(x)[0], SPECTRUM),
            ("threshold_otsu of counts", filters.threshold_otsu, COUNTS),
            ("threshold_otsu", filters.threshold_otsu, IMAGE),
            ("equalize_hist", exposure.equalize_hist, IMAGE),
            ("canny", feature.canny, IMAGE),
            ("resize", lambda x: transform.resize(x, (10, 10)), IMAGE),
        ):
            with self.subTest(name):
                self._same(function, values)


if __name__ == "__main__":
    unittest.main()
