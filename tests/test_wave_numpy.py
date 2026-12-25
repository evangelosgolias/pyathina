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

    # Functions that multiply or subtract in the number type of what they get.
    ON_COUNTS = {
        "one": (lambda f, x: f(x), "diff ediff1d unwrap ptp trapezoid prod nanprod cumprod nancumprod "
                "subtract.reduce multiply.reduce subtract.accumulate multiply.accumulate"),
        "two": (lambda f, x: f(x[0], x[1]), "dot inner vdot outer kron tensordot cross matmul linalg.cross "
                "linalg.tensordot subtract.outer multiply.outer"),
        "rows": (lambda f, x: f(x[0, 0], x[1, 1]), "convolve correlate polyadd polysub polymul polyval linalg.outer"),
        "row": (lambda f, x: f(x[0, 0], 9), "vander"),
        "power": (lambda f, x: f(x[0], 5), "linalg.matrix_power"),
        "list": (lambda f, x: f([x[0], x[1], x[2]]), "linalg.multi_dot"),
        "einsum": (lambda f, x: f("ijk,ijk->i", x, x), "einsum"),
        "part": (lambda f, x: f(x, 0.37, axis=0), "quantile nanquantile percentile nanpercentile"),
        "each": (lambda f, x: f(lambda row: row[0] - row[1], 0, x), "apply_along_axis"),
        "parts": (lambda f, x: f(x, [0, 1]), "subtract.reduceat multiply.reduceat"),
    }

    @staticmethod
    def _counts(kind: str) -> np.ndarray:
        limits = np.iinfo(kind)
        return np.random.default_rng(3).integers(limits.min, limits.max, (3, 3, 3), dtype=kind, endpoint=True)

    def test_numpy_works_counts_out_in_double(self) -> None:
        # np.diff of a stack of camera counts gave 65436 for -100, without a word.
        for kind in ("uint8", "int16", "uint16"):
            counts = self._counts(kind)
            for call, names in self.ON_COUNTS.values():
                for name in names.split():
                    function = np
                    for part in name.split("."):
                        function = getattr(function, part, None)
                    if function is None:  # not in this numpy
                        continue
                    with self.subTest(name, kind=kind), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        got, want = call(function, wave(counts)), call(function, counts.astype(float))
                        np.testing.assert_allclose(np.asarray(got, dtype=float), want, rtol=1e-9)

    def test_the_methods_of_a_wave_do_so_too(self) -> None:
        for kind in ("uint8", "int16", "uint16"):
            values = self._counts(kind)
            counts, right = wave(values, ("z", "y", "x")), wave(values.astype(float), ("z", "y", "x"))
            for name, call in {
                "diff": lambda w: w.diff("z"),
                "integrate": lambda w: w.integrate("z"),
                "cumulative_integrate": lambda w: w.cumulative_integrate("z"),
                "prod": lambda w: w.prod(),
                "prod of an axis": lambda w: w.prod(0),
                "quantile": lambda w: w.quantile(0.37),
                "dot": lambda w: w[0].dot(w[1]),
                "dot of a mask": lambda w: (w[0] > -1).dot(w[1]),
                "dot by names": lambda w: w.dot(w.xr),
                "reduce": lambda w: w.reduce(np.ptp, "z"),
                "groupby": lambda w: w.groupby("y").prod(...),
                "coarsen": lambda w: w.coarsen(z=3).prod(),
            }.items():
                with self.subTest(name, kind=kind):
                    np.testing.assert_allclose(np.asarray(call(counts), dtype=float), np.asarray(call(right)), rtol=1e-9)

    def test_so_do_those_that_were_forgotten(self) -> None:
        values = np.random.default_rng(4).integers(40000, 65535, (6, 3, 3), dtype=np.uint16)
        counts, right = wave(values, ("z", "y", "x")), wave(values.astype(float), ("z", "y", "x"))
        weights = xr.DataArray(np.array([300, 300, 300, 60000, 60000, 60000], np.uint16), dims="z")
        def less(part):
            return part.isel(z=0) - part.isel(z=1)
        days = np.array(["2020-01-01", "2020-01-02"], "datetime64[ns]").repeat(3)
        for name, call in {
            "cumprod by name": lambda w: w.cumprod("z"),
            "cumprod of dim": lambda w: w.cumprod(dim="z"),
            "cumprod of axes": lambda w: w.cumprod(axis=(0,)),
            "groupby_bins": lambda w: w.assign_coords(z=np.arange(6.0)).groupby_bins("z", 2).map(less),
            "resample": lambda w: w.assign_coords(z=days).resample(z="1D").map(less),
            "rolling": lambda w: w.rolling(z=2).construct("n", fill_value=0).diff("n"),
            "piecewise": lambda w: np.piecewise(w, [values > 50000], [lambda part: part * 2, 1]),
            "apply_over_axes": lambda w: np.apply_over_axes(np.prod, w, [0]),
            **({"cumulative_prod": lambda w: np.cumulative_prod(w, axis=0)} if hasattr(np, "cumulative_prod") else {}),
        }.items():
            with self.subTest(name):
                np.testing.assert_allclose(np.asarray(call(counts), dtype=float), np.asarray(call(right)), rtol=1e-9)
        sums = np.tensordot(weights.values.astype(float), values.astype(float), 1)
        for w in (counts, right):  # the weights alone wrapped around in the mean of a double wave
            with self.subTest("weighted", kind=w.dtype):
                np.testing.assert_allclose(w.weighted(weights).sum("z"), sums)
                np.testing.assert_allclose(w.weighted(weights=weights).mean("z"), sums / 180900)

    def test_counts_keep_their_axes_and_fill_what_is_given(self) -> None:
        values = self._counts("uint16")
        counts = wave(values, ("z", "y", "x"))
        double = values.astype(float)
        for function, dims in ((np.prod, ("y", "x")), (np.cumprod, ("z", "y", "x"))):
            made = function(counts, axis=0)
            self.assertIsInstance(made, Wave)
            self.assertEqual((made.dims, made.name), (dims, counts.name))
        self.assertIsInstance(np.ptp(counts, axis=0), Wave)
        spread = np.ptp(double, axis=0)
        for kind in (np.uint16, float):
            for target in (np.zeros((3, 3), kind), wave(np.zeros((3, 3), kind), ("y", "x"))):
                for call in (lambda out: np.ptp(counts, 0, out), lambda out: np.ptp(counts, 0, out=out)):
                    with self.subTest(kind=kind, target=type(target).__name__):
                        target[...] = 0
                        call(target)
                        np.testing.assert_array_equal(np.asarray(target), spread)
        target = wave(np.zeros((3, 3), np.uint16), ("y", "x"))
        np.quantile(counts, 0.5, 0, target)
        np.testing.assert_allclose(np.asarray(target), np.quantile(double, 0.5, 0))
        products, target = np.outer(double[0, 0], double[1, 1]), np.zeros((3, 3))
        np.outer(counts[0, 0], counts[1, 1], out=target)
        np.testing.assert_array_equal(target, products)
        large = wave(np.array([2**53 + 1, 1]))
        self.assertEqual(int(np.prod(large, None, np.int64)), 2**53 + 1)

    def test_numbers_put_among_counts_stay_as_given(self) -> None:
        # -1 among 16-bit counts became 65535, and 70000 became 4464.
        values = np.array([[[100, 200], [300, 60000]], [[200, 100], [300, 50000]]], np.uint16)
        for dtype in (np.uint8, np.uint16, np.int16):
            counts = values.astype(dtype)
            u, double = wave(counts, ("z", "y", "x")), counts.astype(float)
            mask = double > 100
            for number in (-1, 70000, 0.5, 7, -1.0, np.int64(-1), 2**70):
                for name, got, want in (
                    ("np.where", lambda: np.where(u > 100, u, number), np.where(mask, double, number)),
                    ("np.where, the other way", lambda: np.where(u > 100, number, u), np.where(mask, number, double)),
                    ("np.select", lambda: np.select([u > 100], [u], number), np.where(mask, double, number)),
                    ("np.select by name", lambda: np.select([u > 100], [u], default=number), np.where(mask, double, number)),
                    ("np.choose", lambda: np.choose(u > 100, [number, u]), np.where(mask, double, number)),
                    ("np.pad", lambda: np.pad(u, 1, constant_values=number), np.pad(double, 1, constant_values=number)),
                    ("np.insert", lambda: np.insert(u, 0, number, axis=0), np.insert(double, 0, number, axis=0)),
                    ("np.full_like", lambda: np.full_like(u, number), np.full_like(double, number)),
                    ("where", lambda: u.where(u > 100, number), np.where(mask, double, number)),
                    ("where by name", lambda: u.where(u > 100, other=number), np.where(mask, double, number)),
                    ("shift", lambda: u.shift(z=1, fill_value=number), np.concatenate([np.full((1, 2, 2), float(number)), double[:1]])),
                    ("pad", lambda: u.pad(x=1, constant_values=number), np.pad(double, ((0, 0), (0, 0), (1, 1)), constant_values=number)),
                ):
                    with self.subTest(name, dtype=dtype, number=number):
                        np.testing.assert_array_equal(np.asarray(got()).astype(float), want)
            total, plain = np.zeros_like(u[0]), np.zeros_like(double[0])
            for layer, right in zip(u, double):
                total -= layer
                plain -= right
            np.testing.assert_array_equal(total, plain)
            # What fits stays whole numbers, and so does what is asked for.
            for kept in (np.where(u > 100, u, 7), np.pad(u, 1), u.where(u > 100, 0), np.zeros_like(u, dtype)):
                self.assertEqual(np.asarray(kept).dtype, dtype)
            np.testing.assert_array_equal(np.choose(wave(np.array([1, 0], dtype)), [-1, wave(counts[0, 0])]), [double[0, 0, 0], -1])

    def test_counts_without_a_sign_are_not_copied_where_nothing_wraps(self) -> None:
        # np.percentile(w1, 99) of a 16-bit stack took eight times its memory,
        # np.zeros_like(w1) copied the stack in double to learn its shape.
        import tracemalloc

        counts = np.random.default_rng(5).integers(0, 65535, (10, 200, 200), dtype=np.uint16, endpoint=True)
        w = wave(counts, ("z", "y", "x"))

        def most(call) -> float:
            tracemalloc.start()
            try:
                call()
                return tracemalloc.get_traced_memory()[1] / counts.nbytes
            finally:
                tracemalloc.stop()

        for name, call, limit in (
            ("np.percentile", lambda: np.percentile(w, 99), 2.5),
            ("np.nanquantile", lambda: np.nanquantile(w, [0.01, 0.99]), 2.5),
            ("quantile", lambda: w.quantile(0.5), 2.5),
            ("np.zeros_like", lambda: np.zeros_like(w), 4.5),  # (what it gives is double: four times)
            ("np.full_like", lambda: np.full_like(w, 3), 4.5),
        ):
            with self.subTest(name):
                self.assertLess(most(call), limit)
        # The numbers are those of double, for every way of numpy's, and go on as double.
        double = counts.astype(float)
        for kind in ("uint8", "uint16", "int16"):
            edges = wave(np.array([np.iinfo(kind).min, np.iinfo(kind).max, np.iinfo(kind).max], kind))
            for method in ("linear", "midpoint", "hazen", "median_unbiased", "lower", "higher", "nearest", "inverted_cdf"):
                with self.subTest(kind, method=method):
                    got = np.percentile(edges, [25, 40], method=method)
                    np.testing.assert_allclose(got, np.percentile(np.asarray(edges).astype(float), [25, 40], method=method))
                    self.assertEqual(got.dtype, np.float64)
                    self.assertEqual(np.quantile(edges, 0.4, method=method).dtype, np.float64)
        np.testing.assert_allclose(np.percentile(w, [1, 50, 99.5], axis=0), np.percentile(double, [1, 50, 99.5], axis=0))
        self.assertEqual(w.quantile(0.37), np.quantile(double, 0.37))
        for made in (np.zeros_like(w), np.zeros_like(w, None), np.ones_like(w, dtype=None), np.full_like(w, 0.5), np.full_like(w, 3, None)):
            self.assertEqual((made.dtype, made.shape), (np.float64, counts.shape))
        self.assertEqual(np.zeros_like(w, shape=(2,)).shape, (2,))

    def test_a_number_given_without_its_name_stays_the_number(self) -> None:
        # w1.shift({"z": 1}, -1) of 16-bit counts stored 65535.
        counts = np.array([[100, 200, 300], [400, 65000, 600]], np.uint16)
        u, double = wave(counts, ("y", "x")), counts.astype(float)
        np.testing.assert_array_equal(u.shift({"x": 1}, -1), [[-1, 100, 200], [-1, 400, 65000]])
        np.testing.assert_array_equal(u.pad({"x": 1}, "constant", None, -1), np.pad(double, ((0, 0), (1, 1)), constant_values=-1))
        self.assertEqual(u.shift({"x": 1}, 7).dtype, np.uint16)

    def test_what_needs_whole_numbers_still_gets_them(self) -> None:
        # A function for each column that takes whole numbers only: it stopped, cannot cast float64.
        labels = wave(np.array([[1, 2, 3], [0, 1, 2]], np.uint8), ("y", "x"))
        np.testing.assert_array_equal(
            np.apply_along_axis(np.bincount, 0, labels, minlength=4), [[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]]
        )
        np.testing.assert_array_equal(np.apply_along_axis(lambda column: column[0] - column[1], 0, labels), [1.0, 1.0, 1.0])
        w, mask = wave(np.array([3, 1, 3], np.uint8)), wave(np.array([True, True, False]))
        self.assertEqual(np.asarray(w).dtype, np.uint8)
        np.testing.assert_array_equal(np.bincount(w), [0, 1, 0, 2])
        np.testing.assert_array_equal(np.arange(5)[np.asarray(w)], [3, 1, 3])
        np.testing.assert_array_equal(np.diff(mask), [False, True])  # a mask stays one
        self.assertEqual(np.sum(w), 7)
        self.assertEqual(np.prod(w, dtype=np.int64), 9)
        self.assertEqual(np.concatenate([w, w]).dtype, np.uint8)
        # xarray takes the values of a wave, not the wave itself.
        self.assertIs(type(xr.DataArray(w).variable._data), np.ndarray)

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
