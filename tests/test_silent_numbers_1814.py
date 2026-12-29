"""Numbers that came out wrong without a word, found by an independent review of
1.81.4: calculations with a known answer, without windows."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import xarray as xr

from pyathina import (
    arrow_map, band_sharpen, complex_data, peak_fit, plot_options, region_operations, spectral_pca, stitch_spectra,
    stxm, stxm_fit, table_import, xas_edges, xmcd,
)
from pyathina.experiment import Experiment
from pyathina.image_operations import resample_stack
from pyathina.io import IMPORT_NOTE_KEY, load_all_from_h5, load_stack_auto
from pyathina.magnetization_map import _kept
from pyathina.models import ImageStack, place_in_pixels, steps_differ
from pyathina.scripting import PyAthinaSession
from pyathina.text_export import export_profile_item_txt
from pyathina.text_spectra import load_text_spectra
from pyathina.wave_console import WaveConsole
from tests import nexus_files as nx
from tests.test_picture_import import write_png


class FolderCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class DatasetsOfScripts(unittest.TestCase):
    def setUp(self) -> None:
        self.session = PyAthinaSession(Experiment())

    def test_a_masked_array_given_can_be_used_again(self) -> None:
        for shape in ((5,), (2, 3), (3, 2, 3), (2, 3, 2, 3)):
            for mask in (np.ma.nomask, np.zeros(shape, bool)):
                with self.subTest(shape=shape, mask=np.ndim(mask)):
                    key = self.session.add(np.zeros(shape), name="Fe")
                    given = np.ma.array(np.ones(shape), mask=mask)
                    self.session.replace(key, given)
                    given[...] = 7.0
                    np.testing.assert_array_equal(np.ravel(self.session.get(key).values), 1.0)

    def test_a_copy_shares_no_list_of_an_axis(self) -> None:
        for shape in ((3,), (2, 3), (2, 2, 3), (2, 2, 2, 3)):
            with self.subTest(shape=shape):
                dims = ("t", "z", "y", "x")[-len(shape):]
                axis = {"calibration": {"points": [1.0, 2.0]}}
                data = xr.DataArray(np.zeros(shape), dims=dims, coords={"x": ("x", [1.0, 2.0, 3.0], axis)})
                key = self.session.add(data, name="Fe")
                data.coords["x"].attrs["calibration"]["points"][0] = 9.0
                copy = self.session.get(key)
                copy.coords["x"].attrs["calibration"]["points"][1] = 9.0
                self.assertEqual(self.session.get(key).coords["x"].attrs["calibration"]["points"], [1.0, 2.0])

    def test_a_monitor_with_the_name_of_an_axis_leaves_the_axes(self) -> None:
        energies = [700.0, 702.0, 704.0]
        for dim in ("energy", "z"):
            for beside in {"monitor", "z", "x", "y"} - {dim}:
                with self.subTest(dim=dim, beside=beside), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    data = xr.DataArray(
                        np.arange(12.0).reshape(3, 2, 2), dims=(dim, "row", "col"),
                        coords={
                            dim: (dim, energies, {"units": "eV"}), "row": ("row", [4.0, 8.0], {"units": "nm"}),
                            "col": ("col", [20.0, 25.0]), beside: (dim, [100.0, 98.0, 102.0]),
                        },
                    )
                    saved = self.session.get(self.session.add(data, name="Co"))
                    np.testing.assert_array_equal(saved.coords["z"], energies)
                    self.assertEqual(saved.coords["z"].attrs["units"], "eV")
                    np.testing.assert_array_equal(saved.coords["y"], [4.0, 8.0])
                    np.testing.assert_array_equal(saved.coords["x"], [20.0, 25.0])

    def test_labels_that_are_no_numbers_leave_the_other_axes(self) -> None:
        data = xr.DataArray(np.zeros((2, 3)), dims=("pol", "col"), coords={"pol": ["cp", "cm"], "col": [5.0, 6.0, 8.0]})
        saved = self.session.get(self.session.add(data, name="Co"))
        np.testing.assert_array_equal(saved.coords["x"], [5.0, 6.0, 8.0])
        data = xr.DataArray(np.zeros((2, 2, 3)), dims=("z", "y", "x"), coords={"z": ["cp", "cm"], "x": [5.0, 6.0, 8.0]})
        saved = self.session.get(self.session.add(data, name="Co"))
        self.assertEqual((saved.coords["z"].values.tolist(), saved.coords["x"].values.tolist()), ([0.0, 1.0], [5.0, 6.0, 8.0]))
        days = np.array(["2026-01-01", "2026-01-02"], dtype="M8[ns]")
        data = xr.DataArray(np.zeros((2, 2, 3)), dims=("day", "y", "x"), coords={"day": days})
        saved = self.session.get(self.session.add(data, name="Co"))
        np.testing.assert_array_equal(saved.coords["z"], days.astype(float))


class ElementMaps(unittest.TestCase):
    def test_a_pixel_without_light_on_one_layer_has_no_value(self) -> None:
        data = np.full((9, 1, 5), 100.0)
        data[6:9] = 50.0
        data[7, 0, :3] = [0.0, -10.0, np.nan]  # beside the peak: the means stay above 0
        data[1, 0, 3] = 0.0
        found = stxm.element_map(data, 1, 7, 1, intensities=True)
        np.testing.assert_allclose(found[0], [np.nan] * 4 + [np.log(2.0)], rtol=1e-6)

    def test_an_optical_density_of_zero_is_a_value(self) -> None:
        data = np.zeros((9, 1, 2))
        data[6:9] = [[[1.0, -0.5]]]
        np.testing.assert_allclose(stxm.element_map(data, 1, 7, 1), [[1.0, -0.5]])


class CubicResampling(unittest.TestCase):
    def test_a_gap_takes_nothing_from_the_pixel_beside_it(self) -> None:
        for axis in range(3):
            data = np.full((9, 9, 9), 4.0)
            data[:, 5, 5] = data[5, :, 5] = data[5, 5, :] = 1004.0
            data[tuple(4 if a == axis else slice(4, 5) for a in range(3))] = np.nan
            line = [slice(4, 5)] * 3
            line[axis] = slice(None)
            self.assertEqual(np.nanmax(data[tuple(line)]), 4.0)
            shape = tuple(17 if a == axis else 9 for a in range(3))
            with self.subTest(axis=axis):
                found = resample_stack(ImageStack(data), shape, method="cubic", source_name="Fe").data[tuple(line)].ravel()
                np.testing.assert_allclose(found[np.isfinite(found)], 4.0, rtol=1e-6)
                self.assertEqual(np.flatnonzero(np.isnan(found)).tolist(), list(range(5, 12)))

    def test_a_smooth_field_with_gaps_is_met(self) -> None:
        def field(z, y, x):
            return 3.0 + np.sin(z / 3.0) * np.cos(y / 4.0) + 0.05 * x

        for falling in (False, True):
            z = np.linspace(0.0, 12.0, 13)[::-1 if falling else 1]
            data = field(*np.meshgrid(z, np.arange(12.0), np.arange(11.0), indexing="ij"))
            data[np.random.default_rng(1).random(data.shape) < 0.02] = np.nan
            stack = ImageStack(data)
            stack = ImageStack.from_xarray(stack.data_array.assign_coords(z=z))
            found = resample_stack(stack, (25, 23, 21), method="cubic", source_name="Fe").data
            true = field(*np.meshgrid(
                np.linspace(z[0], z[-1], 25), np.linspace(0.0, 11.0, 23), np.linspace(0.0, 10.0, 21), indexing="ij"
            ))
            self.assertLess(np.nanmax(np.abs(found - true)), 2e-3)


class CalculationsAlongAnAxis(unittest.TestCase):
    X = np.arange(21.0)

    def test_steps_that_differ_a_little_are_steps_that_differ(self) -> None:
        for off in (0.0, 0.004, 0.019, 0.021, 0.05):
            x = self.X.copy()
            x[10] += off
            with self.subTest(off=off):
                self.assertEqual(steps_differ(x), off > 0.0)
                phase = 2.7 * x + 0.1 * np.arange(6.0)[:, None]
                stack = ImageStack(np.exp(1j * phase)[None])
                stack = ImageStack.from_xarray(stack.data_array.assign_coords(x=x))
                left = complex_data.remove_phase_ramp_stack(stack)[0].data
                self.assertLess(np.max(np.abs(np.angle(left))), 1e-6)
                line = np.tile(3.0 * x + 1.0, (5, 1))
                second = band_sharpen.sharpen_array(line, "second", (1,), coords=(x,), width=3)
                self.assertLess(np.max(np.abs(second[:, 3:-3])), 1e-9)

    def test_the_rounding_of_single_precision_is_no_difference(self) -> None:
        for first, step in ((700.0, 0.05), (0.0, 0.1), (-5.0, 0.01), (28000.0, 1.0)):
            self.assertFalse(steps_differ((first + step * np.arange(200)).astype(np.float32)))

    def test_no_derivative_where_the_axis_turns_back(self) -> None:
        for x in ([0.0, 1, 2, 3, 2, 1, 0], [0.0, 1, 2, 3, 2.000001, 1, 0], [0.0, 1, 2, 3, 2.5, 1.5, 0.5]):
            for method in ("second", "curvature"):
                values = np.tile(3.0 * np.square(x), (4, 1))
                with self.subTest(x=x, method=method), self.assertRaisesRegex(ValueError, "turns back at 3 "):
                    band_sharpen.sharpen_array(values, method, (1,), coords=(np.array(x),))
        # Three readings at one setting, the one in the middle a little higher.
        x = np.array([0.0, 1, 2, 3, 3.05, 3, 4, 5, 6])
        for along in (x, -x):
            with self.assertRaisesRegex(ValueError, "turns back at -?3.05 "):
                band_sharpen.sharpen_array(np.tile(x, (4, 1)), "second", (1,), coords=(along,))
        # An energy read back a meV lower is no turn.
        x = np.array([0.0, 1, 2, 3, 2.999, 4, 5])
        band_sharpen.sharpen_array(np.tile(x, (4, 1)), "second", (1,), coords=(x,))

    def test_the_level_beside_a_repeated_energy_does_not_depend_on_the_order(self) -> None:
        x, y = np.array([700.0, 702, 702, 704]), np.array([1.0, 2, 4, 5])
        swapped = xas_edges.point_level(x, y[[0, 2, 1, 3]], 703.0, 0.02)
        self.assertAlmostEqual(xas_edges.point_level(x, y, 703.0, 0.02), 4.0)
        self.assertAlmostEqual(swapped, 4.0)

    def test_a_place_beside_an_image_of_one_row_is_beside_it(self) -> None:
        self.assertEqual(place_in_pixels([3.0], 8.0, extrapolate=True), 5.0)
        self.assertEqual(place_in_pixels([3.0], 8.0), 0.0)
        for falling in (False, True):
            coords = np.array([1.0, 2.0, 4.0])[::-1 if falling else 1]
            for value, pixel in ((0.0, -1.0), (1.0, 0.0), (3.0, 1.5), (5.0, 2.5)):
                expected = 2.0 - pixel if falling else pixel
                self.assertAlmostEqual(place_in_pixels(coords, value, extrapolate=True), expected)
                self.assertAlmostEqual(place_in_pixels(coords, value), min(max(expected, 0.0), 2.0))


class RangesInTheConsole(unittest.TestCase):
    def made(self, command: str) -> tuple[str, dict]:
        """What the console says, and the waves it made, for w = 1, 2 … 12 at 100, 101 … eV."""
        experiment = Experiment()
        console = WaveConsole(PyAthinaSession(experiment), mode="igor")
        said = ""
        for line in ("Make/D/N=12 w=1+p", 'SetScale/P x 100,1,"eV",w', command):
            answer = console.push(line)
            said = answer if isinstance(answer, str) else str(answer)
        return said, {item.name: np.asarray(item.profile.values) for item in experiment.items() if item.name != "w"}

    def test_a_range_beside_the_wave_holds_no_point(self) -> None:
        beside = ("[-6,-3]", "[-3,-6]", "[-1,-1]", "[-9,-1]", "[20,23]", "[12,15]", "(94,97)", "(97,94)", "(120,123)")
        for span in beside:
            with self.subTest(span=span):
                flag = "RP" if span[0] == "[" else "RX"
                self.assertEqual(self.made(f"FFT/{flag}={span}/DEST=f w")[1], {})
                self.assertEqual(self.made(f"Histogram/R={span}/B={{0,1,14}}/DEST=h w")[1]["h"].sum(), 0)

    def test_a_range_partly_on_the_wave_takes_its_points_there(self) -> None:
        # The sum of the points is the FFT's first value.
        for span, points in (("[0,3]", (1, 4)), ("[-2,3]", (1, 4)), ("[3,-2]", (1, 4)), ("[8,20]", (9, 12)),
                             ("[-5,40]", (1, 12)), ("(98,103)", (1, 4)), ("(108,140)", (9, 12))):
            with self.subTest(span=span):
                values = np.arange(points[0], points[1] + 1)
                flag = "RP" if span[0] == "[" else "RX"
                spectrum = self.made(f"FFT/{flag}={span}/DEST=f w")[1]["f"].ravel()
                self.assertAlmostEqual(abs(spectrum[0]), values.sum(), places=9)
                self.assertEqual(spectrum.size, values.size // 2 + 1)
                counts = self.made(f"Histogram/R={span}/B={{0.5,1,14}}/DEST=h w")[1]["h"].ravel()
                self.assertEqual((np.flatnonzero(counts) + 1).tolist(), values.tolist())


class StitchedReadings(unittest.TestCase):
    def test_a_missing_reading_of_a_repeated_energy_opens_no_gap(self) -> None:
        x = np.arange(0.0, 11.0)
        for bad_first in (True, False):
            energy = np.insert(x, 5, 5.0)
            values = 2.0 * energy + 1.0
            values[5 if bad_first else 6] = np.nan
            window = stitch_spectra.Window(energy, values, position=np.linspace(-1.0, 1.0, energy.size))
            np.testing.assert_allclose(window.values, 2.0 * x + 1.0)
            self.assertFalse(window.broken.any())
            self.assertEqual(window.position.size, x.size)
        values = np.where(energy == 5.0, np.nan, energy)
        window = stitch_spectra.Window(energy, values)
        self.assertEqual(window.energy.tolist(), [0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
        self.assertEqual(np.flatnonzero(window.broken).tolist(), [4])


class ReferenceFitErrors(unittest.TestCase):
    def test_the_error_is_that_of_the_fit_without_a_limit(self) -> None:
        energies = np.linspace(700.0, 710.0, 11)
        references = [
            stxm_fit.Reference(name, energies, 1.0 + np.exp(-((energies - at) ** 2)), kind="od")
            for name, at in (("Fe", 703.0), ("Co", 707.0))
        ]
        columns, _used = stxm_fit.design_matrix(energies, references)
        amounts = np.array([[0.2, -0.1, -0.5], [0.3, 0.3, 0.6]])
        od = columns @ amounts + 1e-3 * np.random.default_rng(3).normal(size=(11, 3))
        limited, free = (
            stxm_fit.fit_references(od[:, None], energies, references, nonnegative=limit, errors=True)
            for limit in (True, False)
        )
        self.assertEqual(limited.maps[0, 0, 1:].tolist(), [0.0, 0.0])
        np.testing.assert_allclose(limited.errors, free.errors)


class Regions(unittest.TestCase):
    def of(self, values) -> dict:
        data = np.array(values, dtype=float).reshape(1, 1, -1)
        return region_operations.region_statistics(ImageStack(data), (-0.5, -0.5, data.size, 1.0), 0)

    def test_one_value_has_no_spread(self) -> None:
        for values in ([7.0], [np.nan, 7.0, np.nan]):
            found = self.of(values)
            self.assertEqual(found["avg"], 7.0)
            self.assertTrue(math.isnan(found["sdev"]) and math.isnan(found["sem"]))
            self.assertRegex(region_operations.format_region_statistics(found, "Fe"), r"V_sdev\s+= nan")
        self.assertEqual(self.of([7.0, 7.0])["sdev"], 0.0)

    def test_skew_and_kurtosis_do_not_depend_on_the_unit(self) -> None:
        for scale in (1.0, 1e-110, 1e-85, 1e80, 1e110):
            found = self.of(scale * np.array([1.0, 2.0, 3.0, 5.0]))
            self.assertAlmostEqual(found["skew"], 0.282314, places=5)
            self.assertAlmostEqual(found["kurt"], -1.961786, places=5)


class SpectralPCA(unittest.TestCase):
    def test_a_constant_image_has_no_component(self) -> None:
        for value in (0.1, 0.2, 0.125, 1e6 / 3.0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "no signal"):
                spectral_pca.fit_spectral_pca(ImageStack(np.full((3, 50, 50), value)), preprocessing="raw", center=True)

    def test_a_small_variation_is_all_of_the_variance(self) -> None:
        for size in (1e-4, 1e-14):
            data = np.full((3, 20, 20), 0.1)
            data[0] += size * np.where(np.arange(400).reshape(20, 20) % 2, 1.0, -1.0)
            found = spectral_pca.fit_spectral_pca(ImageStack(data), preprocessing="raw", center=True)
            true = np.sum((data[0] - 0.1) ** 2)
            self.assertAlmostEqual(found.eigenvalues.sum() / true, 1.0, places=2)
            np.testing.assert_allclose(np.abs(found.components[0]), [1.0, 0.0, 0.0], atol=1e-6)


class Domains(unittest.TestCase):
    def signed(self, image, **changed) -> np.ndarray:
        how = {
            "method": "manual", "mode": "signed", "manual_threshold": 0.0, "smoothing_sigma": 0.0, "min_size": 1,
            "fill_holes": False, **changed,
        }
        return xmcd._segment_domain_image(np.asarray(image, dtype=float), **how)[0]

    def test_zero_has_no_sign(self) -> None:
        image = np.zeros((9, 9))
        for method in ("manual", "otsu"):
            self.assertFalse(self.signed(image, method=method).any())
        image[2, 2], image[6, 6] = -1.0, 1.0
        labels = self.signed(image)
        self.assertEqual((labels[2, 2], labels[6, 6], np.count_nonzero(labels)), (1, 2, 2))
        self.assertFalse(self.signed(image, min_size=4).any())

    def test_a_pixel_between_two_holes_counts_for_both(self) -> None:
        # A hole with five negative and three positive pixels round it; the
        # other hole shares some of these.
        for sign in (1.0, -1.0):
            for mirrored in (False, True):
                image = np.full((9, 9), -1.0)
                image[3:6, 4] = 1.0
                image[4, 3] = image[4, 5] = 0.0
                if mirrored:
                    image = image[:, ::-1]
                labels = self.signed(sign * image, manual_threshold=0.5, fill_holes=True)
                self.assertEqual(labels[4, 3], 1 if sign > 0 else 2)
                self.assertEqual(labels[4, 5], 1 if sign > 0 else 2)


class Directions(unittest.TestCase):
    def test_a_neighbour_at_the_corner_counts_once(self) -> None:
        for corner in ((0, 0), (0, 39), (39, 0), (39, 39)):
            error = np.full((40, 40), 90.0)
            inner = tuple(1 if at == 0 else 38 for at in corner)
            error[corner] = error[inner] = 1.0
            self.assertFalse(_kept(error, np.zeros_like(error), 15.0).any())
            error[corner[0], inner[1]] = 1.0  # two of three
            self.assertTrue(_kept(error, np.zeros_like(error), 15.0)[corner])
        for shape in ((40, 40), (1, 40), (40, 1), (2, 2)):
            self.assertTrue(_kept(np.zeros(shape), np.zeros(shape), 15.0).all())

    def test_a_block_whose_angles_cancel_has_no_direction(self) -> None:
        for period, other in ((360, 180.0), (360, -180.0), (180, 90.0), (180, -90.0)):
            angles = np.zeros((4, 8))
            angles[:, 2:4] = other
            blocks = arrow_map.block_field(angles, period=period, block=4)
            self.assertTrue(np.isnan(blocks.angle[0, 0]))
            self.assertEqual(blocks.angle[0, 1], 0.0)
            shown = arrow_map.arrows_of(blocks, arrow_map.ArrowMapSettings(hide=False, length_mode="fixed"), pixel=1.0)
            self.assertEqual(shown.count, 1)
        angles[:, 2:4] = 178.0
        self.assertAlmostEqual(arrow_map.block_field(angles, period=360, block=4).angle[0, 0], 89.0)


class ThinnedCurves(unittest.TestCase):
    def test_a_missing_x_in_the_middle_hides_no_peak(self) -> None:
        x, y = np.arange(1.0, 11.0), np.ones(10)
        y[1], x[2] = 100.0, np.nan
        places, values = plot_options.thinned(x, y, 5, "peak")
        self.assertEqual((places[:2].tolist(), values[:2].tolist()), ([2.0, 2.0], [100.0, 1.0]))
        places, values = plot_options.thinned(x, y, 5, "mean")
        self.assertAlmostEqual(values[0], 103.0 / 4.0)
        self.assertTrue(np.isfinite(places).all())

    def test_a_log_axis_takes_no_point_from_beside_it(self) -> None:
        x, y = np.arange(-1.0, 9.0), np.ones(10)
        y[0], y[3] = 100.0, 30.0
        places, values = plot_options.thinned(x, y, 5, "peak", log_x=True)
        self.assertEqual((places[0], values[0]), (1.0, 30.0))
        places, values = plot_options.thinned(x, y, 5, "peak")
        self.assertEqual((places[0], values[0]), (1.0, 100.0))


class NarrowLines(unittest.TestCase):
    def test_the_area_of_a_narrow_lorentzian_with_its_tails(self) -> None:
        for width in (5.0, 0.3, 0.015, 0.001):
            for centre in (700.05, 700.2, 1190.0):
                line = peak_fit.Component(name="Fe 2p", shape="lorentzian")
                line.fwhm_l.value, line.position.value, line.height.value = width, centre, 1.0
                model = peak_fit.FitModel(components=[line], background="none", fit_range=(0.0, 1200.0))
                grid = peak_fit.area_grid(model)
                found = peak_fit.trapezoid(grid, peak_fit.lorentzian(grid, centre, 1.0, width))
                true = width / 2.0 * (math.atan(2.0 * (1200.0 - centre) / width) + math.atan(2.0 * centre / width))
                with self.subTest(width=width, centre=centre):
                    self.assertLess(abs(found / true - 1.0), 2e-4)


class Files(FolderCase):
    def test_scaled_counts_are_scaled_before_they_are_cut_to_single(self) -> None:
        path = self.folder / "scan_014.nxs"
        for kind, base, offset in ((np.uint32, 100_000_000, -100_000_000.0), (np.float64, 1000.0, -999.99999)):
            steps = np.arange(4) * (1 if kind is np.uint32 else 1e-5)
            row = (base + steps).astype(kind)
            with h5py.File(path, "w") as file:
                group = nx.group(nx.entry(file), "image", "NXdata", signal="counts", axes=["y", "x"])
                nx.field(group, "counts", np.tile(row, (3, 1)))
                nx.field(group, "counts_offset", offset)
                nx.field(group, "counts_scaling_factor", 2.0)
                nx.field(group, "x", np.arange(4.0), "um")
                nx.field(group, "y", np.arange(3.0), "um")
            for dtype in (np.float32, np.float64, np.int32):
                (image,) = load_all_from_h5(path, dtype=dtype, everything=False)
                self.assertEqual(image.data.dtype, np.float64 if dtype is np.int32 else dtype)
                np.testing.assert_allclose(image.data[0, 1], (row.astype(float) + offset) * 2.0, rtol=1e-6)

    def test_an_animated_png_of_16_bits_says_that_it_lost_some(self) -> None:
        def chunk(kind: bytes, body: bytes) -> bytes:
            return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

        path = self.folder / "scan_014.png"
        write_png(path, np.repeat(np.array([[1000, 1001, 1024]], np.uint16)[..., None], 3, axis=2), 2)
        one = load_stack_auto(path)
        self.assertEqual(one.data[0, 0].tolist(), [1000, 1001, 1024])
        self.assertNotIn(IMPORT_NOTE_KEY, one.data_array.attrs)
        raw = path.read_bytes()
        body = raw[41 : 41 + struct.unpack(">I", raw[33:37])[0]]
        frames = [chunk(b"fcTL", struct.pack(">IIIIIHHBB", i, 3, 1, 0, 0, 1, 1, 0, 0)) for i in (0, 1)]
        path.write_bytes(
            raw[:33] + chunk(b"acTL", struct.pack(">II", 2, 0)) + frames[0] + chunk(b"IDAT", body)
            + frames[1] + chunk(b"fdAT", struct.pack(">I", 2) + body) + chunk(b"IEND", b"")
        )
        both = load_stack_auto(path)
        self.assertEqual(both.n_images, 2)
        self.assertIn("upper 8", both.data_array.attrs[IMPORT_NOTE_KEY])

    def test_whole_numbers_of_64_bits_as_text_and_back(self) -> None:
        experiment = Experiment()
        for kind, first in ((np.uint32, 2**30), (np.uint64, 2**53), (np.uint64, 2**64 - 4), (np.int64, -(2**60))):
            counts = np.array([first + i for i in range(4)], dtype=kind)
            item = experiment.add_profile(xr.DataArray(counts, dims="x", coords={"x": np.arange(4) + 0.5}), name="Fe", kind="profile")
            path = self.folder / "scan_014.txt"
            export_profile_item_txt(item, path)
            written = [line.split("\t")[1] for line in path.read_text(encoding="utf-8").splitlines()[-4:]]
            self.assertEqual(written, [str(count) for count in counts.tolist()])
            (back,) = load_text_spectra(path)
            self.assertEqual([int(count) for count in back.values], counts.tolist())
            np.testing.assert_array_equal(back.coords["x"], np.arange(4) + 0.5)

    def test_every_table_of_a_json_file_can_be_chosen(self) -> None:
        def lists(count: int) -> dict:
            return {"E": list(range(count)), "I": [count] * count}

        tables = table_import.json_tables({"scan/data": lists(2), "scan": {"data": lists(3)}, "": [1, 2, 3, 4]})
        self.assertEqual([table.path for table in tables], ["/", "scan/data", "scan/data (2)"])
        file = table_import.TableFile(self.folder / "scan_014.json", tables=tables)
        self.assertEqual([len(file.json_table(table.path).rows) for table in tables], [4, 2, 3])
        # A name that the file gives stays.
        tables = table_import.json_tables({"s/d": lists(2), "s": {"d": lists(3)}, "s/d (2)": lists(4)})
        self.assertEqual([table.path for table in tables], ["s/d", "s/d (3)", "s/d (2)"])

    def test_a_reference_file_can_say_what_is_missing(self) -> None:
        path = self.folder / "scan_014.txt"
        for text in (
            "Energy I0\n280 100\n285 nan\n290 -INF\n300 90\n", "201\nE,I0\n280,100\n285,\n290,N/A\n300,90\n",
            "E;I0;w\n280,0;100;1\n285,0;;1\n290,0;nan;1\n300,0;90;1\n", "E\tI0\n280\t100\n285\t\n290\n300\t90\n",
            'E,I0\n"280","100"\n"285",""\n"290","null"\n"300","90"\n',
        ):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                energies, values = stxm_fit.read_reference_file(path, missing=True)
                self.assertEqual(energies.tolist(), [280.0, 285.0, 290.0, 300.0])
                np.testing.assert_array_equal(values, [100.0, np.nan, np.nan, 90.0])
        # Nothing is missing here.
        for text in ("E I0\n280,5 100\n285,5 -90\n", "3 scans\n280.5,100\n285.5,-90\n", "E;I0\n280,5;100,0\n285,5;-90\n",
                     "E,I0,\n280.5,100,\n285.5,-90,\n", "E;I0;\n280,5;100;\n285,5;-90;\n", "E\tI0\n280,5\t100\t\n285,5\t-90\t\n"):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                for missing in (False, True):
                    energies, values = stxm_fit.read_reference_file(path, missing=missing)
                    self.assertEqual((energies.tolist(), values.tolist()), ([280.5, 285.5], [100.0, -90.0]))
        path.write_text("280,100,\n285,90,\n", encoding="utf-8")
        self.assertEqual(stxm_fit.read_reference_file(path, missing=True)[1].tolist(), [100.0, 90.0])


if __name__ == "__main__":
    unittest.main()
