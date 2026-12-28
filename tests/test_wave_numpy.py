"""A wave in the Python console does what a numpy array does, and with the same
numbers: numpy's methods, and functions of numpy, scipy and scikit-image given
the wave itself."""

from __future__ import annotations

import io
import unittest
import warnings
from contextlib import redirect_stdout

import numpy as np
import xarray as xr

from pyathina.drift import DRIFT_NOT_KNOWN
from pyathina.experiment import Experiment
from pyathina.image_frame import IMAGE_FRAME_KEY
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import Wave, WaveConsole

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

    def test_counts_handed_on_do_not_wrap_around(self) -> None:
        values = np.array([[[10, 11], [12, 13]], [[300, 301], [302, 303]]], np.uint16)
        double = values.astype(float)
        calls = {
            "concatenate": lambda a: np.concatenate([a, a]), "clip": lambda a: np.clip(a, 0, 200), "where": lambda a: np.where(a > 11, a, 0),
            "nan_to_num": np.nan_to_num, "nanmax": lambda a: np.nanmax(a, axis=0), "nanmax of all": np.nanmax, "sort": lambda a: np.sort(a, axis=0),
            "stack": lambda a: np.stack([a[0], a[1]]), "pad": lambda a: np.pad(a, 1), "rot90": lambda a: np.rot90(a[0]), "copy": np.copy,
            "ravel": np.ravel, "unique": np.unique, "nansum": lambda a: np.nansum(a, axis=0), "split": lambda a: np.array_split(a, 2)[0],
            "unique with places": lambda a: np.unique(a, return_index=True)[0],
        }
        for name, call in calls.items():
            with self.subTest(name):
                np.testing.assert_array_equal(np.asarray(call(wave(values)) - 1000), call(double) - 1000)
                np.testing.assert_array_equal(np.asarray(call(wave(values)) * 300), call(double) * 300)
        # The counts are kept as they are, and as an array of numpy's they have no axes.
        stack = Wave(xr.DataArray(values, dims=("z", "y", "x"), coords={"z": [700.0, 705.0]}))
        clipped = np.sort(np.clip(stack, 0, 200), axis=0)  # (they are in order)
        self.assertEqual((clipped.dtype, repr(clipped)), (np.uint16, repr(np.clip(values, 0, 200))))
        for made in (clipped - stack, clipped * 2.0 - stack, clipped - stack.xr, stack.xr - clipped, xr.where(stack.xr > 11, clipped, 0)):
            self.assertEqual((made.dims, made.shape), (("z", "y", "x"), values.shape))
            np.testing.assert_array_equal(made.coords["z"], [700.0, 705.0])
        np.testing.assert_array_equal(np.asarray(clipped - stack.xr), np.clip(double, 0, 200) - double)
        np.testing.assert_array_equal(np.arange(500.0)[clipped], np.clip(double, 0, 200))
        # A part of such a wave is one too: a layer went by the names dim_1
        # and dim_2 with xarray's (3 x 4 points became 3 x 4 x 3 x 4), and
        # was printed without its numbers.
        layer = clipped[0]
        self.assertEqual((repr(layer), str(clipped[0, 0])), (repr(np.clip(values, 0, 200)[0]), "[10 11]"))
        for made in (stack.xr[0] - layer, xr.where(stack.xr[0] > 11, layer, 0)):
            self.assertEqual((made.dims, made.shape), (("y", "x"), (2, 2)))
        np.testing.assert_array_equal(stack.xr[1] - clipped[1], double[1] - 200)
        self.assertEqual([value - 11 for value in clipped[0, 1]], [1, 2])
        flat = np.ravel(stack)
        flat -= 104  # a view: in place it is a change of the wave
        np.testing.assert_array_equal(np.asarray(stack), double - 104)
        self.assertEqual([value - 11 for value in np.unique(wave(values[0]))], [-1, 0, 1, 2])
        inside = np.apply_along_axis(lambda _column: np.clip(wave(values)[0, 0], 0, 11) - 100, 0, wave(values[0]))
        np.testing.assert_array_equal(inside, [[-90, -90], [-89, -89]])
        # What is made in a number type that was asked for is numpy's.
        self.assertIs(type(np.zeros_like(wave(values), np.uint16)), np.ndarray)
        self.assertIs(type(np.concatenate([wave(values)], dtype=np.uint16)), np.ndarray)

    def test_where_clip_and_nan_to_num_keep_the_axes(self) -> None:
        # Stored, np.where(w > 0, w, 0) counted its pixels, and Normalise
        # turned it upside down when the y axis of w runs down.
        axes = {"z": [700.0, 705.0], "y": [5.0, 0.0, -5.0], "x": [1.0, 3.0]}
        values = np.arange(12.0).reshape(2, 3, 2)
        for kind in (float, np.uint16, np.complex128):
            w = Wave(xr.DataArray(values.astype(kind), dims=("z", "y", "x"), coords=axes, attrs={"units": "counts"}))
            mask = Wave(xr.DataArray(np.ones((2, 3, 2)), dims=("z", "y", "x")))
            for name, made in {
                "where": np.where(w != 3, w, 0), "where, the other way": np.where(w == 3, 0, w), "nan_to_num": np.nan_to_num(w),
                "the values' axes, not the mask's": np.where(mask, w, 0), **({} if kind is np.complex128 else {"clip": np.clip(w, 1, 9)}),
            }.items():
                with self.subTest(name, kind=kind):
                    self.assertEqual((made.dims, made.attrs), (("z", "y", "x"), {"units": "counts"}))
                    np.testing.assert_array_equal(made.coords["y"], axes["y"])
            np.testing.assert_array_equal(np.asarray(np.where(w != 3, w, 0)), np.where(values != 3, values, 0))
        self.assertIsInstance(np.where(w != 3), tuple)

    def test_the_unit_stays_only_where_the_values_do(self) -> None:
        # A phase was labelled in volts, a mask made of angles in degrees.
        axes = {"y": [5.0, 0.0, -5.0], "x": [1.0, 3.0]}
        def made_of(values, unit):
            return Wave(xr.DataArray(values, dims=("y", "x"), coords=axes, attrs={"units": unit}))
        turns, counts = made_of(np.arange(6.0).reshape(3, 2) * 60.0, "deg"), made_of(np.arange(6.0).reshape(3, 2), "counts")
        field = made_of(np.exp(1j * counts.values), "V")
        mask = np.where(turns > 90, 1.0, 0.0)
        for name, made, unit in (
            ("angle", np.angle(field), None), ("interp", np.interp(counts, [0, 9], [0, 5]), None),
            ("digitize", np.digitize(turns, [90, 180]), None), ("searchsorted", np.searchsorted([1, 2], counts), None),
            ("isclose", np.isclose(counts, 3), None), ("isin", np.isin(counts, [3]), None), ("where", mask, None),
            ("select", np.select([turns > 90], [1.0], 0.0), None), ("choose", np.choose(turns > 90, [0, 1]), None),
            ("where of values", np.where(turns > 90, counts, 0.0), "counts"), ("real", np.real(field), "V"),
            ("where the other way", np.where(counts > 3, 0.0, turns), "deg"), ("round", np.round(turns), "deg"),
            ("select of values", np.select([turns > 90], [counts], 0.0), "counts"),
            ("values without a unit", np.where(counts > 3, np.sort(turns), 0.0), None),
            ("mask times image", mask * counts, "counts"), ("image times mask", counts * mask, "counts"),
            # Yes and no are no quantity either: a comparison was labelled in degrees, and the image under it.
            ("comparison", turns > 90, None), ("isnan", np.isnan(counts), None), ("both", (turns > 90) & (counts > 1), None),
            ("comparison times image", (turns > 90) * counts, "counts"), ("as numbers", (turns > 90) * 1.0 * counts, "counts"),
            ("image times comparison", counts * (turns > 90), "counts"),
            ("numbers added", mask + counts, "counts"), ("numbers less an image", mask - counts, "counts"),
            ("numbers by an image", mask / (counts + 1.0), None), ("of plain numbers", mask * mask, None),
        ):
            with self.subTest(name):
                self.assertEqual((made.attrs.get("units"), made.dims), (unit, ("y", "x")))
                np.testing.assert_array_equal(made.coords["y"], axes["y"])
        self.assertEqual([wave.attrs["units"] for wave in (turns, counts, field)], ["deg", "counts", "V"])
        # The product of a wave's own values is not counts times a mask.
        self.assertNotIn("units", np.multiply.reduce(counts, axis=0).attrs)
        # A single point is a number, as before: it has no unit to take.
        point = Wave(xr.DataArray(3.0, attrs={"units": "V"}))
        self.assertEqual((np.where(True, point, 0.0), bool(np.isin(point, [3.0]))), (3.0, True))

    def test_all_functions_that_work_point_by_point_keep_the_axes(self) -> None:
        # All of numpy's that take one array: each point is worked out from
        # itself alone when points in another order give the same in that order.
        axes = {"y": [5.0, 0.0, -5.0], "x": [1.0, 3.0, 4.0, 6.0]}
        order = np.random.default_rng(0).permutation(12)
        asked_for_an_array = ("copy", "block", "stack", "_1d", "_2d", "_3d", "_like")
        found = set()
        for name, function in vars(np).items():
            if not hasattr(function, "_implementation") or name.startswith("save") or name.endswith(asked_for_an_array):
                continue
            values = np.arange(12.0).reshape(3, 4) - 4.3
            try:
                plain, moved = function(values), function(values.ravel()[order].reshape(3, 4))
            except Exception:  # (it takes more than an array, or no such numbers)
                continue
            if type(plain) is not np.ndarray or plain.shape != (3, 4) or not np.array_equal(plain.ravel()[order], moved.ravel()):
                continue
            found.add(name)
            with self.subTest(name):
                made = function(Wave(xr.DataArray(values, dims=("y", "x"), coords=axes)))
                self.assertIsInstance(made, Wave)
                np.testing.assert_array_equal(made.coords["y"], axes["y"])
                np.testing.assert_array_equal(np.asarray(made), plain)
        self.assertLessEqual({"round", "fix", "real", "imag", "angle", "sinc", "i0", "iscomplex", "nan_to_num"}, found)

    def test_functions_of_several_arrays_that_work_point_by_point(self) -> None:
        axes = {"z": [700.0, 705.0], "y": [5.0, 0.0, -5.0], "x": [1.0, 3.0]}
        for kind in (float, np.uint16):
            values = np.arange(12).reshape(2, 3, 2).astype(kind)
            w = Wave(xr.DataArray(values, dims=("z", "y", "x"), coords=axes, attrs={"FoVRot": 20.0}))
            for name, call in {
                "select": lambda w: np.select([w > 8, w > 3], [w, w * 2], 0), "choose": lambda w: np.choose(w > 3, [w, 0]),
                "isclose": lambda w: np.isclose(3, w), "isin": lambda w: np.isin(w, [3, 4]), "digitize": lambda w: np.digitize(w, [3, 8]),
                "interp": lambda w: np.interp(w, [0, 11], [0, 1]), "searchsorted": lambda w: np.searchsorted([3, 8], w),
                "clip": lambda w: np.clip(w, a_min=2, a_max=5), "where": lambda w: np.where(np.asarray(w) > 3, 1, w),
            }.items():
                with self.subTest(name, kind=kind):
                    made = call(w)
                    self.assertEqual((made.dims, made.attrs), (("z", "y", "x"), {"FoVRot": 20.0}))
                    np.testing.assert_array_equal(made.coords["y"], axes["y"])
                    np.testing.assert_array_equal(np.asarray(made), call(values))
        # Of the curve that np.interp looks up nothing is taken, though it has as many points.
        curve = Wave(xr.DataArray([1.0, 2.0, 4.0], dims=("x",), coords={"x": [700.0, 701.0, 702.0]}))
        self.assertIs(type(np.interp([0.5, 1.5, 2.0], np.arange(3.0), curve)), np.ndarray)
        # What is written into the result in place is written into the wave, where numpy does so.
        w = Wave(xr.DataArray(np.arange(4.0), dims=("x",)))
        same = np.nan_to_num(w, copy=False)
        same += 1
        np.testing.assert_array_equal(np.asarray(w), np.arange(4.0) + 1)

    def test_a_single_image_counts_as_a_stack_of_one_layer(self) -> None:
        # w[1] - dark had the unit and FoVRot of the dark image.
        w = Wave(xr.DataArray(
            np.arange(24.0).reshape(2, 3, 4), dims=("z", "y", "x"), attrs={"FoVRot": 20.0},
            coords={"z": ("z", [700.0, 705.0], {"units": "eV"}), "y": [2.0, 1.0, 0.0], "x": np.arange(4.0)},
        ))
        dark = Wave(xr.DataArray(
            np.ones((1, 3, 4)), dims=("z", "y", "x"), attrs={"FoVRot": -35.0},
            coords={"z": ("z", [3.0], {"units": "s"}), "y": np.arange(3.0), "x": np.arange(4.0)},
        ))
        for made, rotation, layer, unit, first in (
            (w[1] - dark, 20.0, 705.0, "eV", 2.0), (dark - w[1], -35.0, 3.0, "s", 0.0), (w.mean(axis=0) / dark, 20.0, 3.0, "s", 2.0),
        ):
            self.assertEqual((made.shape, made.dims, made.attrs["FoVRot"]), ((1, 3, 4), ("z", "y", "x"), rotation))
            z = made.coords["z"]
            self.assertEqual((float(z[0]), z.attrs["units"], float(made.coords["y"][0])), (layer, unit, first))
        np.testing.assert_array_equal(np.asarray(w[1] - dark), np.asarray(w)[1:] - 1)
        row = w[1, 0] - np.ones((1, 3, 4))  # (a row is no image)
        self.assertEqual(row.shape, (1, 3, 4))

    def test_counts_handed_on_are_changed_as_an_array_is(self) -> None:
        # Through a part they were refused, and by np.putmask and the like.
        w1 = wave(COUNTS)
        for fill in (
            lambda a: np.putmask(a, a > 100, 0), lambda a: np.copyto(a, 0, where=a > 100),
            lambda a: np.place(a, a > 100, [1, 2]), lambda a: np.putmask(a[3], a[3] > 9, a[4]),
        ):
            got, want = np.copy(w1), np.copy(COUNTS)
            fill(got)
            fill(want)
            self.assertEqual(got.dtype, np.uint8)
            np.testing.assert_array_equal(np.asarray(got), want)
            np.putmask(got, got == 7, -7)
            np.testing.assert_array_equal(np.asarray(got), np.where(want == 7, -7, want.astype(int)))
        for make in (lambda w: np.clip(w, 0, 150), lambda w: np.concatenate([w, w]), lambda w: np.sort(w, axis=0)):
            got, want = make(w1), make(COUNTS)
            for rows in (got, want):
                for row in rows:
                    row[row > 100] = 0
                rows[1][5] = 7
                part = rows[2:4]
                part[:] = 9.0
                rows[[4, 5]][0, 0] = 200  # (of a copy: rows stays)
                rows[6] = 3
            self.assertEqual(got.dtype, np.uint8)  # as it was: all fits
            np.testing.assert_array_equal(np.asarray(got), want)
            got[0][0] = -4
            got[1][1] = 0.5
            self.assertEqual((got[0, 0], got[1, 1]), (-4, 0.5))
        self.assertEqual(w1[0, 0], COUNTS[0, 0])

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


class LayersAndPixelsOfXarraysMethods(unittest.TestCase):
    """What is recorded of the layers and the energy per pixel go with the
    layers and pixels that xarray's own methods take, move and make."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        stack = ImageStack.from_xarray(xr.DataArray(
            np.random.default_rng(1).normal(size=(4, 20, 24)), dims=("z", "y", "x"),
            coords={"z": [700.0, 701.0, 703.0, 706.0], "y": np.arange(20) * 0.05, "x": np.arange(24) * 0.05},
        ), name="w")
        stack.data_array.attrs.update(
            EPP={"value": 0.005, "units": "eV"}, Current={"value": 10.0, "per_frame": [10.0, 11.0, 12.0, 13.0], "units": "mA"}
        )
        self.experiment.add_stack(stack)

    def attrs(self, made: str) -> dict:
        with redirect_stdout(io.StringIO()) as said:
            self.console.push(f"r = {made}")
        item = self.console.find_wave("r")
        self.assertIsNotNone(item, said.getvalue())
        return item.full_stack.data_array.attrs

    def test_the_layers(self) -> None:
        for made, layers in (
            ("w.roll(z=1)", [3, 0, 1, 2]), ("w.roll({'z': 1}, roll_coords=True)", [3, 0, 1, 2]),
            ("w[[2, 0]].roll(z=1)", [0, 2]), ("w.roll(x=3)", [0, 1, 2, 3]), ("w.shift(x=3)", [0, 1, 2, 3]),
            ("w.reindex(z=[706.0, 703.0, 701.0, 700.0])", [3, 2, 1, 0]), ("w.reindex(z=[706.0, 701.0])", [3, 1]),
            ("w.interp(z=[706.0, 703.0])", [3, 2]), ("w.isel(z=[3, 1])", [3, 1]), ("w.isel(x=slice(4))", [0, 1, 2, 3]),
            ("w.coarsen(x=2, y=2).mean()", [0, 1, 2, 3]),
            ("w.loc[::-1]", [3, 2, 1, 0]), ("w.loc[[706.0, 700.0]]", [3, 0]), ("w.loc[703.0]", [2]),
            ("w[::-1].loc[703.0:700.0]", [2, 1, 0]), ("w.where(w.xr.z > 702, drop=True)", [2, 3]),
            ("w.pipe(lambda d: d[::-1])", [3, 2, 1, 0]), ("w.pipe(lambda d: d - d[0])", [0, 1, 2, 3]),
            # With layers that were none before, nothing is known of any.
            ("w.shift(z=1)", None), ("w.interp(z=[700.5, 703.0, 704.0, 705.0])", None), ("w.coarsen(z=2).mean()", None),
            ("w.reindex(z=[701.0, 999.0])", None), ("w.reindex(z=[701.0, 999.0], fill_value=0)", None),
        ):
            with self.subTest(made):
                current = self.attrs(made).get("Current", {}).get("per_frame")
                self.assertEqual(current, None if layers is None else [10.0 + layer for layer in layers])

    def test_the_energy_per_pixel(self) -> None:
        for made, factor in (
            ("w[:, ::2, ::2]", 2), ("w.isel(y=slice(None, None, 2), x=slice(None, None, 2))", 2), ("w.thin(x=2, y=2)", 2),
            ("w.coarsen(x=2, y=2).mean()", 2), ("w.thin(x=2, y=2).coarsen(x=2, y=2).mean()", 4), ("w[:, ::2, ::2].thin(x=2, y=2)", 4),
            ("w.interp(x=np.arange(0, 1.0, 0.025), y=np.arange(0, 0.9, 0.025))", 0.5),
            ("w.loc[:, ::2, ::2]", 2), ("w.pipe(lambda d: d[:, ::2, ::2])", 2),
            ("w.isel(x=slice(3, 9))", 1), ("w.sortby('x', ascending=False)", 1), ("w.roll(x=3)", 1), ("w.roll(z=1)", 1),
            # A pixel that is none of the image's, and stands for a fill value, is at no distance.
            ("w.reindex(x=[0.0, 99.0], fill_value=0)", 1), ("w.reindex(x=[99.0, 0.0], fill_value=1e6)", 1),
            ("w.reindex(x=[0.0, 0.05, 99.0], fill_value=0)", 1),
            ("w.reindex(x=[0.0, 0.1, 0.2, 99.0], y=[99.0, 0.0, 0.1], fill_value=0)", 2),
        ):
            with self.subTest(made):
                self.assertAlmostEqual(self.attrs(made)["EPP"]["value"], 0.005 * factor, places=9)

    def test_loc_still_changes_the_wave(self) -> None:
        with redirect_stdout(io.StringIO()):
            self.console.push("w.loc[701.0] = 7.0")
            self.console.push("w.loc[701.0] -= 3.0")
        values = np.asarray(self.console.find_wave("w").full_stack.data)
        np.testing.assert_array_equal(values[1], 4.0)
        self.assertFalse(np.any(values[0] == 4.0))

    def test_the_drift_of_a_mirrored_stack_is_not_that_of_the_image(self) -> None:
        shifts = [[0.0, -3.0 * layer] for layer in range(4)]
        self.console.find_wave("w").full_stack.data_array.attrs["alignment_shifts"] = shifts
        for made in (
            "w[:, :, ::-1]", "w.isel(x=slice(None, None, -1))", "w.sortby('x', ascending=False)", "w.loc[:, ::-1]",
            "w.isel(y=slice(None, None, -1))", "w.reindex(x=w.xr.x[::-1])",
        ):
            with self.subTest(made):
                attrs = self.attrs(made)
                self.assertNotIn("alignment_shifts", attrs)
                self.assertTrue(attrs[DRIFT_NOT_KNOWN])
        for made, layers in (("w.isel(x=slice(3, 9))", [0, 1, 2, 3]), ("w.isel(z=slice(None, None, -1))", [3, 2, 1, 0]), ("w.roll(x=1)", [0, 1, 2, 3])):
            with self.subTest(made):
                self.assertEqual([list(one) for one in self.attrs(made)["alignment_shifts"]], [shifts[layer] for layer in layers])

    def test_the_drift_of_a_chunk_taken_is_not_that_of_another(self) -> None:
        # It is of the first chunk: ApplyDrift moved another stack by it.
        values = np.random.default_rng(4).normal(size=(2, 4, 6, 7))
        self.experiment.add_stack(ImageStack.from_xarray(xr.DataArray(values, dims=("t", "z", "y", "x"), attrs={
            "alignment_shifts": [[0.0, -3.0 * layer] for layer in range(4)],
            IMAGE_OPERATIONS_METADATA_KEY: [{"operation": "drift_correction", "chunks": [0]}],
        }), name="ts"))
        for made in ("ts[1]", "ts.isel(t=1)", "ts.sel(t=1.0)", "ts.loc[1.0]", "ts.pipe(lambda d: d[1])", "ts.isel(t=[1, 0])", "ts.pipe(lambda d: d.mean('t'))"):
            with self.subTest(made):
                self.assertNotIn("alignment_shifts", self.attrs(made))
        for made in ("ts[0]", "ts.isel(t=0)", "ts.loc[0.0]", "ts.isel(z=slice(None))", "ts.pipe(lambda d: d - d[0])"):
            with self.subTest(made):
                self.assertIn("alignment_shifts", self.attrs(made))

    def test_what_a_piped_function_gives_beside_data(self) -> None:
        # The numbers that follow its layers are none of the user's.
        said = io.StringIO()
        with redirect_stdout(said):
            self.console.push("print(list(w.pipe(lambda d: {'a': d})['a'].coords))")
            self.console.push("print(list(w.pipe(lambda d: d.to_dataset(name='a')).coords))")
            self.console.push("print(list(w.pipe(lambda d: d.to_dataframe('a')).columns))")
            self.console.push("print(*[list(part.coords) for part in w.pipe(lambda d: (d[:2], d[2:]))])")
        self.assertEqual(said.getvalue().splitlines(), ["['z', 'y', 'x']"] * 2 + ["['a']", "['z', 'y', 'x'] ['z', 'y', 'x']"])

    def test_what_a_piped_function_changes_in_the_wave(self) -> None:
        with redirect_stdout(io.StringIO()):
            self.console.push("w.pipe(lambda d: d.attrs.update(units='nm'))")
            self.console.push("w.pipe(lambda d: d.coords.update({'z': [1.0, 2.0, 3.0, 4.0]}))")
        data = self.console.find_wave("w").full_stack.data_array
        self.assertEqual((data.attrs["units"], data.z.values.tolist(), list(data.coords)), ("nm", [1.0, 2.0, 3.0, 4.0], ["z", "y", "x"]))


class ExchangedAxes(unittest.TestCase):
    """A dataset has the rows, columns and layers that the expression showed:
    its axes were put back by their names, and w.T was a copy of w."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.values = np.random.default_rng(2).normal(size=(3, 4, 6))
        self.experiment.add_stack(self.stack("w", self.values))

    @staticmethod
    def stack(name: str, values: np.ndarray) -> ImageStack:
        axes = ("t", "z", "y", "x")[-values.ndim:]
        starts = {"t": 0.0, "z": 700.0, "y": 5.0, "x": 20.0}
        return ImageStack.from_xarray(xr.DataArray(
            values, dims=axes,
            coords={axis: starts[axis] + np.arange(size) * 0.5 for axis, size in zip(axes, values.shape)},
            attrs={"units": "counts", "EPP x": 0.02, "EPP y": 0.01, "alignment_shifts": [[0.0, 1.0]] * values.shape[-3]},
        ), name=name)

    def made(self, line: str) -> xr.DataArray:
        with redirect_stdout(io.StringIO()) as said:
            self.console.push(f"r = {line}")
        item = self.console.find_wave("r")
        self.assertIsNotNone(item, said.getvalue())
        self.assertEqual(said.getvalue(), "")
        return item.full_stack.data_array

    def test_rows_and_columns(self) -> None:
        right = self.made("RotateAxes(w, 'YXZ')")
        for line in (
            "w.swapaxes(1, 2)", "np.swapaxes(w, 1, 2)", "np.transpose(w, (0, 2, 1))", "w.transpose(0, 2, 1)",
            "w.transpose('z', 'x', 'y')", "w.swapaxes(1, 2) * 1", "w[:].swapaxes(1, 2)",
        ):
            with self.subTest(line):
                got = self.made(line)
                np.testing.assert_array_equal(got.values, self.values.swapaxes(1, 2))
                for axis in "zyx":
                    np.testing.assert_array_equal(got.coords[axis], right.coords[axis])
                self.assertEqual((got.attrs["units"], got.attrs["EPP x"], got.attrs["EPP y"]), ("counts", 0.01, 0.02))
                self.assertNotIn("alignment_shifts", got.attrs)

    def test_layers_and_single_images(self) -> None:
        for line, right in (
            ("w.T", self.values.T), ("np.moveaxis(w, 0, -1)", np.moveaxis(self.values, 0, -1)), ("w[1].T", self.values[1:2].swapaxes(1, 2)),
            ("w.swapaxes(1, 2).swapaxes(1, 2)", self.values), ("Average(w.swapaxes(1, 2))", self.values.mean(axis=0, keepdims=True).swapaxes(1, 2)),
        ):
            with self.subTest(line):
                np.testing.assert_allclose(self.made(line).values, right)
        self.assertEqual(self.made("w[1].T").coords["z"].values.tolist(), [700.5])

    def test_a_mask(self) -> None:
        for line, right in (("(w > 0).swapaxes(1, 2)", self.values.swapaxes(1, 2) > 0), ("(w > 0).T", self.values.T > 0), ("(w[1] > 0).T", self.values[1:2].swapaxes(1, 2) > 0)):
            with self.subTest(line):
                np.testing.assert_array_equal(self.made(line).values, right.astype(float))

    def test_the_transpose_minus_the_image(self) -> None:
        image = self.values[:1, :, :4]
        self.experiment.add_stack(self.stack("img", image))
        np.testing.assert_allclose(self.made("img.swapaxes(1, 2) - img").values, image.swapaxes(1, 2) - image)
        np.testing.assert_allclose(self.made("img - img.swapaxes(1, 2)").values, image - image.swapaxes(1, 2))

    def test_a_series_of_stacks(self) -> None:
        values = np.random.default_rng(3).normal(size=(2, 3, 4, 6))
        self.experiment.add_stack(self.stack("ts", values))
        got = self.made("ts.swapaxes(2, 3)")
        np.testing.assert_array_equal(got.values, values.swapaxes(2, 3))
        self.assertEqual((got.coords["t"].values[1], got.coords["z"].values[1], got.coords["y"].values[1]), (0.5, 700.5, 20.5))
        np.testing.assert_array_equal(self.made("ts.T").values, values.T)
        np.testing.assert_array_equal(self.made("ts.swapaxes(0, 1)").values, values.swapaxes(0, 1))

    def test_how_the_images_lie_is_not_known_after_it(self) -> None:
        def frame(line: str):
            return self.made(line).attrs[IMAGE_OPERATIONS_METADATA_KEY][-2]["source"][IMAGE_FRAME_KEY]

        self.assertIsNotNone(frame("RotateImage(w, 90)"))
        self.assertIsNone(frame("RotateImage(w.swapaxes(1, 2), 90)"))

    def test_undo_brings_the_dataset_back(self) -> None:
        with redirect_stdout(io.StringIO()):
            self.console.push("w = w.swapaxes(1, 2)")
            self.assertEqual(self.console.find_wave("w").full_stack.data.shape, (3, 6, 4))
            self.console.push("Undo()")
        np.testing.assert_array_equal(self.console.find_wave("w").full_stack.data, self.values)


if __name__ == "__main__":
    unittest.main()
