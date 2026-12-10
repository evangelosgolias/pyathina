"""Sets of spectra: which spectra make a set (the saved areas of an image,
the spectra of a folder), the set bar (choose, step, keep up with the Data
Browser), its table of results, and the three tools that use it: Peak
fitting (a spectrum of the set, Fit all with this model, Results of the
set, Save fit beside the spectrum shown), the sum rules (each area averaged
in w1 and w2, Sum rules of all) and the 1D operations (Apply to all: the
last operation on every spectrum, in a new folder)."""

from __future__ import annotations

import csv
import math
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import peak_fit as pf
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.analysis import (
    ANALYSIS_METADATA_KEY,
    PROFILE_OPERATION_METADATA_KEY,
    area_mask,
    area_statistic,
    get_analysis_metadata,
    z_profile_data_array,
)
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.profile_operations import ProfileOperationsBar, operation_label, repeat_operation
from pyathina.set_bar import SetBar, SetResultsWindow, run_over_set
from pyathina.spectrum_sets import SpectrumSet, find_sets, natural_key
from tests.main_window_case import MainWindowTestCase

X = np.linspace(80.0, 92.0, 160)


def gaussian(name: str, position: float, height: float) -> pf.Component:
    component = pf.Component(name=name, shape="gaussian")
    component.position.value = position
    component.height.value = height
    component.fwhm_g.value = 0.9
    return component


def doublet_model(first: float, second: float) -> pf.FitModel:
    model = pf.FitModel(
        components=[gaussian("A", 84.0, first), gaussian("B", 87.7, second)],
        background="linear",
        binding_energy=True,
    )
    model.offset.value = 100.0
    return model


def peak_stack() -> ImageStack:
    """Two peaks in every pixel; the first grows to the right."""
    rng = np.random.default_rng(1)
    data = np.empty((X.size, 6, 8), dtype=np.float64)
    for row in range(6):
        for column in range(8):
            model = doublet_model(800.0 + 40.0 * column, 600.0 + 30.0 * row)
            data[:, row, column] = pf.evaluate(model, X).total + rng.normal(0.0, 5.0, X.size)
    array = xr.DataArray(
        data, dims=("z", "y", "x"),
        coords={"z": X, "y": np.arange(6.0), "x": np.arange(8.0)},
    )
    array.coords["z"].attrs.update(long_name="Binding energy", units="eV")
    return ImageStack.from_xarray(array, name="Au4f")


def area_profile(image_id: str, geometry: dict, values, *, operation: dict | None = None):
    """A Z profile saved from an area of an image."""
    parameters = {"statistic": "mean"}
    if operation is not None:
        parameters["profile_operation"] = operation
    metadata = {
        "analysis_type": "z_profile",
        "source": {"item_id": image_id},
        "geometry": geometry,
        "parameters": parameters,
        "result": {"x_label": "Binding energy (eV)", "y_label": "Mean value"},
    }
    return z_profile_data_array(X, values, metadata=metadata, z_attrs={"units": "eV"})


def wave(values, *, attrs: dict | None = None, dim: str = "energy") -> xr.DataArray:
    profile = xr.DataArray(np.asarray(values, dtype=float), dims=(dim,), coords={dim: X})
    profile.attrs.update(attrs or {})
    return profile


class SetModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        stack = peak_stack()
        self.image = self.experiment.add_stack(stack, name="Au4f", kind="loaded")
        rect = {"type": "rectangular_roi", "physical": (0.0, 0.0, 1.0, 1.0)}
        self.areas = [
            self.experiment.add_profile(
                area_profile(self.image.item_id, rect, np.full(X.size, float(k))),
                name=f"ROI {k}", kind="z profile",
            )
            for k in (10, 2, 1)
        ]

    def test_the_areas_of_an_image_in_name_order(self) -> None:
        sets = find_sets(self.experiment)
        areas = next(s for s in sets if s.kind == "areas")
        self.assertEqual(areas.name, "Au4f · 3 areas")
        self.assertEqual(areas.names, ("ROI 1", "ROI 2", "ROI 10"))
        self.assertEqual(areas.source_id, self.image.item_id)
        self.assertEqual(areas.index(self.areas[0].item_id), 2)
        self.assertEqual(areas.name_of(self.areas[2].item_id), "ROI 1")
        self.assertEqual(areas.index("nothing"), -1)

    def test_what_is_left_out(self) -> None:
        # A result of an operation on an area is not an area of the set,
        # but it is a spectrum of its folder.
        rect = {"type": "rectangular_roi", "physical": (0.0, 0.0, 1.0, 1.0)}
        derived = self.experiment.add_profile(
            area_profile(self.image.item_id, rect, np.ones(X.size), operation={"operation": "normalize"}),
            name="ROI 1_norm", kind="z profile",
        )
        # A line across the image, the curves of a fit and of the sum rules:
        # never spectra of a set.
        line = self.experiment.add_profile(
            wave(np.ones(X.size), attrs={ANALYSIS_METADATA_KEY: {"analysis_type": "line_profile"}},
                 dim="distance"),
            name="line", kind="line profile",
        )
        fit = self.experiment.add_profile(
            wave(np.ones(X.size), attrs={PROFILE_OPERATION_METADATA_KEY: {
                "operation": "peak_fit", "curve": "fit", pf.PEAK_FIT_METADATA_KEY: {}}}),
            name="fit", kind="Igor wave",
        )
        rules = self.experiment.add_profile(
            wave(np.ones(X.size), attrs={PROFILE_OPERATION_METADATA_KEY: {"operation": "xmcd_sum_rules"}}),
            name="sr_xmcd", kind="Igor wave",
        )
        sets = {s.kind: s for s in find_sets(self.experiment)}
        self.assertNotIn(derived.item_id, sets["areas"].members)
        folder = sets["folder"]
        self.assertEqual(folder.name, "root · 4 spectra")
        self.assertIn(derived.item_id, folder.members)
        for item in (line, fit, rules):
            self.assertNotIn(item.item_id, folder.members)

    def test_a_set_needs_two_spectra(self) -> None:
        folder = self.experiment.create_folder("Fe")
        one = self.experiment.add_profile(wave(np.ones(X.size)), name="a", kind="Igor wave",
                                          parent_id=folder.folder_id)
        keys = {s.key for s in find_sets(self.experiment)}
        self.assertNotIn(f"folder:{folder.folder_id}", keys)
        self.experiment.add_profile(wave(np.ones(X.size)), name="b", kind="Igor wave",
                                    parent_id=folder.folder_id)
        fe = next(s for s in find_sets(self.experiment) if s.key == f"folder:{folder.folder_id}")
        self.assertEqual(fe.name, "root/Fe · 2 spectra")
        self.assertEqual(fe.members[0], one.item_id)
        for area in self.areas[1:]:
            self.experiment.remove(area.item_id)
        self.assertFalse([s for s in find_sets(self.experiment) if s.kind == "areas"])

    def test_natural_order(self) -> None:
        names = ["ROI 10", "ROI 2", "roi 1", "ROI 1b"]
        self.assertEqual(sorted(names, key=natural_key), ["roi 1", "ROI 1b", "ROI 2", "ROI 10"])

    def test_area_masks(self) -> None:
        x = np.arange(8.0) * 0.5
        y = np.arange(6.0) * 0.5
        rect = area_mask({"type": "rectangular_roi", "physical": (0.5, 1.0, 1.0, 0.5)}, x, y)
        self.assertEqual(rect.shape, (6, 8))
        self.assertEqual(sorted(zip(*np.nonzero(rect))), [(r, c) for r in (2, 3) for c in (1, 2, 3)])
        same = area_mask({"type": "rectangle", "bounds": [0.5, 1.0, 1.0, 0.5]}, x, y)
        np.testing.assert_array_equal(rect, same)
        point = area_mask({"type": "point", "point": [1.2, 0.9]}, x, y)
        self.assertEqual(list(zip(*np.nonzero(point))), [(2, 2)])
        ellipse = area_mask({"type": "ellipse", "bounds": [0.0, 0.0, 3.5, 2.5]}, x, y)
        self.assertTrue(ellipse[2, 3] and not ellipse[0, 0])
        triangle = area_mask({"type": "polygon", "points": [[0, 0], [3.5, 0], [0, 2.5]]}, x, y)
        self.assertTrue(triangle[1, 1] and not triangle[5, 7])
        with self.assertRaises(ValueError):
            area_mask({"type": "line_roi"}, x, y)

    def test_a_rectangle_takes_every_pixel_it_touches(self) -> None:
        # The pixels of ROI stats, Crop and Partition (ImageStack.
        # physical_roi_to_pixel, its own code): a pixel counts when the
        # rectangle overlaps it, not when it only meets its edge.
        rng = np.random.default_rng(11)
        for y_range in ((0.0, 2.75), (2.75, 0.0)):  # y up and y down
            stack = ImageStack(np.zeros((1, 12, 16)), name="grid").with_linear_axis_ranges(
                x_range=(0.0, 3.75), y_range=y_range
            )
            x, y = stack.x_coords, stack.y_coords
            rectangles = [
                tuple(rng.uniform(-0.6, 4.0, 4) * (1.0, 0.75, 0.5, 0.5)) for _ in range(300)
            ] + [
                (0.125, 0.375, 0.5, 0.25),  # on pixel edges
                (0.375, 0.125, 0.0, 0.0),  # a point on an edge
                (1.0, 1.0, 0.05, 0.05),  # inside one pixel
                (-2.0, -2.0, 1.0, 1.0),  # outside
                (-1.0, -1.0, 9.0, 9.0),  # around the image
            ]
            for rect in rectangles:
                with self.subTest(y_range=y_range, rect=rect):
                    mask = area_mask({"type": "rectangle", "bounds": list(rect)}, x, y)
                    x0, y0, width, height = stack.physical_roi_to_pixel(rect)
                    expected = np.zeros_like(mask)
                    expected[y0:y0 + height, x0:x0 + width] = True
                    np.testing.assert_array_equal(mask, expected)

    def test_area_statistic_skips_nan_pixels(self) -> None:
        rng = np.random.default_rng(4)
        values = rng.normal(size=(6, 9))
        values[1, 2] = values[1, 7] = np.nan  # two pixels without a value
        values[3] = np.nan  # a layer with none
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no 'mean of empty slice'
            mean = area_statistic(values, "mean")
            total = area_statistic(values, "sum")
            complex_mean = area_statistic(values * (1.0 + 2.0j), "mean")
        kept = [0, 1, 2, 4, 5]
        np.testing.assert_allclose(mean[kept], [np.mean(row[~np.isnan(row)]) for row in values[kept]])
        np.testing.assert_allclose(total[kept], [np.sum(row[~np.isnan(row)]) for row in values[kept]])
        self.assertTrue(np.isnan(mean[3]) and np.isnan(total[3]))
        self.assertTrue(np.iscomplexobj(complex_mean))
        np.testing.assert_allclose(complex_mean[kept], mean[kept] * (1.0 + 2.0j))
        self.assertTrue(np.isnan(complex_mean[3]))
        # Integers: summed in float64, no overflow.
        big = np.full((1, 4), 2**62, dtype=np.int64)
        self.assertEqual(area_statistic(big, "sum")[0], 4.0 * 2**62)


class RepeatTests(unittest.TestCase):
    """An operation made again on another spectrum gives what the 1D
    operations gave on it."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def made(self, run, y):
        bar = ProfileOperationsBar(None, lambda: (X, y, []))
        results = []
        bar.result_ready.connect(lambda *args: results.append(args))
        run(bar)
        (x, values, name, details), = results
        return bar.last_operation, values, name, details

    def test_each_operation_again(self) -> None:
        rng = np.random.default_rng(3)
        first = 50.0 + rng.normal(0.0, 1.0, X.size) + 20.0 * np.exp(-((X - 84.0) / 0.8) ** 2)
        second = 2.0 * first + 7.0
        runs = (
            lambda bar: bar._apply_whole_line_mean("normalize"),
            lambda bar: bar._apply_whole_line_mean("zero"),
            lambda bar: bar.normalize_in_range("mean", 83.0, 85.0),
            lambda bar: bar.normalize_in_range("max", 83.0, 85.0),
            lambda bar: bar.offset_to_zero_in_range(88.0, 90.0),
            lambda bar: bar.apply_smoothing({"algorithm": "savitzky_golay", "window": 7, "polynomial_order": 2}),
        )
        for run in runs:
            operation, _values, _name, _details = self.made(run, first)
            self.assertTrue(operation_label(operation))
            _same, values, name, details = self.made(run, second)
            again = repeat_operation(operation, X, second)
            np.testing.assert_allclose(again[0], values)
            self.assertEqual(again[1], name)
            self.assertEqual(again[2], details)

    def test_what_cannot_be_made(self) -> None:
        region = {"kind": "region", "operation": "normalize", "statistic": "mean", "region": [83.0, 85.0]}
        with self.assertRaisesRegex(ValueError, "no data between"):
            repeat_operation(region, X + 100.0, np.ones(X.size))
        with self.assertRaisesRegex(ValueError, "zero"):
            repeat_operation(region, X, np.zeros(X.size))
        with self.assertRaisesRegex(ValueError, "cannot be made again"):
            repeat_operation({"kind": "baseline"}, X, np.ones(X.size))
        expression = {"kind": "expression", "expression": "w1 * 2", "name": "double"}
        values, name, details = repeat_operation(expression, X, np.ones(X.size))
        np.testing.assert_allclose(values, 2.0)
        self.assertEqual((name, details["expression"]), ("double", "w1 * 2"))
        self.assertEqual(operation_label(expression), "double = w1 * 2")
        self.assertEqual(operation_label(region), "Region mean = 1 (83 – 85)")


def make_set(key: str, members: tuple[str, ...]) -> SpectrumSet:
    return SpectrumSet(key, f"{key} · {len(members)}", members, tuple(f"name {m}" for m in members), "folder", key)


class SetBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.bar = SetBar()
        self.sets: list = []
        self.members: list = []
        self.bar.set_changed.connect(self.sets.append)
        self.bar.member_changed.connect(self.members.append)

    def test_no_set(self) -> None:
        self.assertIsNone(self.bar.current_set())
        self.assertIsNone(self.bar.current_member())
        self.assertIn("No sets yet", self.bar.lbl_member.text())
        self.assertTrue(self.bar.btn_next.isHidden())
        self.bar.set_sets([make_set("a", ("1", "2"))])
        self.assertEqual(self.bar.cmb_set.count(), 2)
        self.assertNotIn("No sets yet", self.bar.lbl_member.text())

    def test_choose_and_step(self) -> None:
        self.bar.set_sets([make_set("a", ("1", "2", "3")), make_set("b", ("4", "5"))])
        self.bar.preferred_member = "2"
        self.assertTrue(self.bar.choose("a"))
        self.assertEqual(self.sets[-1].key, "a")
        self.assertEqual(self.members, ["2"])  # starts at the spectrum shown
        self.assertEqual(self.bar.lbl_position.text(), "2 of 3")
        self.bar.step(1)
        self.assertEqual(self.bar.current_member(), "3")
        self.assertFalse(self.bar.btn_next.isEnabled())
        self.bar.step(1)  # past the end: stays
        self.assertEqual(self.members, ["2", "3"])
        self.bar.show_member(0)
        self.assertFalse(self.bar.btn_previous.isEnabled())
        self.assertTrue(self.bar.show_item("2"))
        self.assertFalse(self.bar.show_item("4"))
        self.bar.choose("b")
        self.assertEqual(self.members[-1], "4")
        self.assertFalse(self.bar.choose("nothing"))
        self.bar.choose(None)
        self.assertIsNone(self.sets[-1])

    def test_following_the_data_browser(self) -> None:
        self.bar.set_sets([make_set("a", ("1", "2", "3"))])
        self.bar.choose("a")
        self.bar.show_member(1)
        del self.members[:]
        # A spectrum added: the one shown stays.
        self.bar.set_sets([make_set("a", ("1", "2", "3", "4"))])
        self.assertEqual((self.bar.current_member(), self.members), ("2", []))
        self.assertEqual(self.bar.lbl_position.text(), "2 of 4")
        # The one shown is gone: the one at its place.
        self.bar.set_sets([make_set("a", ("1", "3", "4"))])
        self.assertEqual(self.members, ["3"])
        # The set is gone.
        self.bar.set_sets([make_set("b", ("5", "6"))])
        self.assertIsNone(self.bar.current_set())
        self.assertIsNone(self.sets[-1])

    def test_busy(self) -> None:
        self.bar.set_sets([make_set("a", ("1", "2"))])
        self.bar.choose("a")
        self.bar.set_busy(True)
        self.assertFalse(self.bar.cmb_set.isEnabled())
        self.bar.set_busy(False)
        self.assertTrue(self.bar.cmb_set.isEnabled())
        self.assertFalse(self.bar.btn_previous.isEnabled())  # at the first

    def test_sets_given_during_a_run_wait_for_its_end(self) -> None:
        self.bar.set_sets([make_set("a", ("1", "2", "3"))])
        self.bar.choose("a")
        self.bar.show_member(1)
        del self.members[:]
        self.bar.set_busy(True)
        # The Data Browser changes in the middle of the run: the spectrum
        # shown stays, and nothing can be chosen.
        self.bar.set_sets([make_set("a", ("1", "3"))])
        self.assertEqual((self.bar.current_member(), self.members), ("2", []))
        self.assertFalse(self.bar.btn_next.isEnabled())
        self.bar.set_busy(False)
        self.assertEqual(self.members, ["3"])
        self.assertEqual(self.bar.lbl_position.text(), "2 of 2")

    def test_results_window(self) -> None:
        def rows(exact: bool):
            value = "1.234567891" if exact else "1.235"
            return ["Spectrum", "Value"], [("1", ["first", value]), ("2", ["second", ""])]

        window = SetResultsWindow("Results", rows, file_name="r.csv")
        self.assertEqual(window.table.rowCount(), 2)
        self.assertEqual(window.table.item(0, 1).text(), "1.235")
        requested = []
        window.member_requested.connect(requested.append)
        window.table.cellDoubleClicked.emit(1, 0)
        self.assertEqual(requested, ["2"])
        window.set_current("1")
        self.assertTrue(window.table.item(0, 0).font().bold())
        window.copy_table()
        self.assertEqual(QApplication.clipboard().text(), "Spectrum\tValue\nfirst\t1.235\nsecond\t")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.csv"
            window.export_csv(path)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "# Results")
        self.assertEqual(next(csv.reader(lines[2:])), ["first", "1.234567891"])


class AppTestCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        for window in list(self.window.peak_fit_windows):
            window.close()
        if self.window.sum_rules_window is not None:
            self.window.sum_rules_window.close()
        super().tearDown()

    def save_areas(self, item_id: str, rectangles) -> list[str]:
        """Z profiles saved from rectangles of an image; their ids."""
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        display.show_roi(True)
        saved = []
        for rectangle in rectangles:
            before = {item.item_id for item in self.window.experiment.items()}
            display.viewer.set_roi(*rectangle)
            self.window.plot_z_profile()
            self.window.save_z_profile()
            saved += [item.item_id for item in self.window.experiment.items() if item.item_id not in before]
        return saved

    def area_set(self, image_id: str) -> SpectrumSet:
        return next(s for s in find_sets(self.window.experiment) if s.key == f"areas:{image_id}")


class PeakFitSetTests(AppTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.image_id = self.window.add_stack_to_experiment(peak_stack())
        self.areas = self.save_areas(
            self.image_id, [(x0, 1.0, 1.0, 2.0) for x0 in (0.0, 3.0, 6.0)]
        )
        self.window._maybe_set_1d_operations_target(self.window.z_profile_window)
        self.window.open_peak_fit()
        self.fit = self.window.peak_fit_windows[-1]
        fit = self.fit
        fit.set_background("linear")
        for position, height in ((84.0, 900.0), (87.7, 700.0)):
            component = fit.add_component("gaussian")
            component.position.value = position
            component.height.value = height
            component.fwhm_g.value = 0.9
        fit.range_region.setRegion((80.5, 91.5))

    def spectrum(self, item_id: str) -> np.ndarray:
        return np.asarray(self.window.experiment.get(item_id).profile.values, dtype=float)

    def test_the_sets_and_a_spectrum_of_one(self) -> None:
        fit = self.fit
        texts = [fit.set_bar.cmb_set.itemText(i) for i in range(fit.set_bar.cmb_set.count())]
        self.assertEqual(texts[:2], ["No set", "Au4f · 3 areas"])
        spectrum_set = self.area_set(self.image_id)
        start = fit.model.copy()
        fit.set_bar.choose(spectrum_set.key)
        first = spectrum_set.members[0]
        self.assertEqual(fit.member_id, first)
        self.assertEqual(fit.dataset_id, first)
        name = self.window.experiment.get(first).name
        self.assertEqual(fit.source_name, name)
        self.assertEqual(fit.windowTitle(), f"Peak fitting — {name}")
        np.testing.assert_allclose(fit._y_raw, self.spectrum(first))
        self.assertIsNone(fit.result)  # the model shown is its start
        self.assertEqual(
            [c.position.value for c in fit.model.components],
            [c.position.value for c in start.components],
        )
        self.assertFalse(fit.can_undo())  # Undo belongs to the spectrum left

    def test_fit_all_with_this_model(self) -> None:
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        start = fit.model.copy()
        start.fit_range = tuple(sorted(fit.range_region.getRegion()))
        self.assertEqual(fit.fit_set(), 3)
        results = fit._set_results_window
        self.assertIsNotNone(results)
        self.assertEqual(results.table.rowCount(), 3)
        header, rows = fit.set_results(exact=True)
        names = [c.name for c in start.components]
        self.assertEqual(header[1:6], [f"{names[0]} position", "±", f"{names[0]} FWHM",
                                       f"{names[0]} area", f"{names[0]} area %"])
        for item_id, cells in rows:
            expected = pf.fit_model(start, X, self.spectrum(item_id))
            table = pf.component_table(expected.model)
            self.assertAlmostEqual(float(cells[1]), table[0]["position"], places=6)
            self.assertAlmostEqual(float(cells[4]), table[0]["area"], places=3)
            self.assertEqual(cells[-1], "")
        areas = [float(cells[4]) for _id, cells in rows]
        self.assertLess(areas[0], areas[1])  # the first line grows to the right
        self.assertLess(areas[1], areas[2])
        # The spectrum shown has its fit as one step: Undo takes it back.
        self.assertTrue(fit._fitted)
        self.assertTrue(fit.can_undo())
        fit.undo()
        self.assertIsNone(fit.result)
        # Another spectrum: its own fit comes back.
        fit.set_bar.show_member(2)
        third = spectrum_set.members[2]
        self.assertIs(fit.result, fit._set_fits[third].result)
        self.assertTrue(fit.btn_set_results.isVisible() or fit.btn_set_results.isVisibleTo(fit))
        # A double-click in the table shows that spectrum.
        results.table.cellDoubleClicked.emit(0, 0)
        self.assertEqual(fit.member_id, spectrum_set.members[0])

    def test_two_lines_of_one_name_in_the_results(self) -> None:
        fit = self.fit
        for component in fit.model.components:
            component.name = "Au 4f7/2"  # two chemical states, one name
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        self.assertEqual(fit.fit_set(), 3)
        header, rows = fit.set_results(exact=True)
        self.assertIn("Au 4f7/2 position", header)
        self.assertIn("Au 4f7/2 (2) position", header)
        second = header.index("Au 4f7/2 (2) position")
        for _item_id, cells in rows:
            self.assertAlmostEqual(float(cells[1]), 84.0, delta=0.5)
            self.assertAlmostEqual(float(cells[second]), 87.7, delta=0.5)

    def test_the_data_browser_changing_during_fit_all(self) -> None:
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        shown = fit.member_id
        fewer = SpectrumSet(
            spectrum_set.key, spectrum_set.name, spectrum_set.members[1:],
            spectrum_set.names[1:], spectrum_set.kind, spectrum_set.source_id,
        )
        seen = []
        original = run_over_set

        def run(parent, title, members, work):
            fit.set_sets([fewer])  # the shown spectrum left the set
            seen.append(fit.member_id)
            return original(parent, title, members, work)

        with patch("pyathina.peak_fit_window.run_over_set", run):
            fit.fit_set()
        self.assertEqual(seen, [shown])  # it stayed during the run
        self.assertEqual(fit.member_id, fewer.members[0])  # then the set moved on
        self.assertIs(fit.result, fit._set_fits[fewer.members[0]].result)

    def test_run_fit_fills_its_row(self) -> None:
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        fit.set_bar.show_member(1)
        fit.show_set_results()
        fit.run_fit()
        _header, rows = fit.set_results()
        self.assertEqual([cells[-1] for _id, cells in rows], ["not fitted", "", "not fitted"])
        self.assertTrue(fit._set_results_window.table.item(1, 0).font().bold())

    def test_save_fit_beside_the_spectrum_shown(self) -> None:
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        fit.set_bar.show_member(1)
        second = spectrum_set.members[1]
        fit.run_fit()
        before = {item.item_id for item in self.window.experiment.items()}
        fit.save_fit()
        saved = [item for item in self.window.experiment.items() if item.item_id not in before]
        self.assertTrue(saved)
        for item in saved:
            operation = get_analysis_metadata(item)["parameters"]["profile_operation"]
            self.assertEqual(operation["input_profiles"][0]["item_id"], second)
        record = operation[pf.PEAK_FIT_METADATA_KEY]
        self.assertEqual(record["source"], self.window.experiment.get(second).name)

    def test_save_fit_refreshes_the_data_browser_twice(self) -> None:
        fit = self.fit
        fit.run_fit()
        workspace = self.window.workspace
        with patch.object(workspace, "refresh_experiment", wraps=workspace.refresh_experiment) as refresh:
            fit.save_fit()
        # The fit (it is shown), then its background and lines together.
        self.assertEqual(refresh.call_count, 2)

    def test_the_set_follows_the_data_browser(self) -> None:
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        fit.set_bar.choose(spectrum_set.key)
        fit.set_bar.show_member(2)
        self.window.experiment.remove(spectrum_set.members[2])
        self.window._refresh_browser()
        self.assertEqual(len(fit.set_bar.current_set()), 2)
        self.assertEqual(fit.member_id, spectrum_set.members[1])  # the one at its place
        self.window.experiment.remove(spectrum_set.members[1])
        self.window._refresh_browser()
        self.assertIsNone(fit.set_bar.current_set())  # one area left: no set


def fe_stack(sign: float, name: str, shape=(6, 8)) -> ImageStack:
    """Fe L₂,₃: the left half of the image (x < 4) has the XMCD with
    ``sign``, the right half none."""
    x = np.round(np.arange(698.0, 738.0001, 0.25), 4)
    steps = xe.EdgeSteps(pre=700.5, edges=(707.0, 720.0), post=735.0, edge_set="l23")

    def gauss(centre: float, fwhm: float, area: float = 1.0) -> np.ndarray:
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        return area * np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))

    mean = 0.2 + xe.step_sum(x, steps) + gauss(708.0, 2.0, 3.0) + gauss(721.0, 2.4, 1.5)
    xmcd = -0.6 * gauss(707.8, 1.8) + 0.3 * gauss(720.6, 2.2)
    left = np.zeros(shape, dtype=bool)
    left[:, :4] = True
    data = np.empty((x.size, *shape), dtype=np.float64)
    for k in range(x.size):
        data[k] = 1000.0 + 300.0 * mean[k] + np.where(left, sign * 150.0 * xmcd[k], 0.0)
    array = xr.DataArray(
        data, dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(x, dims=("z",), attrs={"long_name": "Photon energy", "units": "eV"}),
            "y": np.arange(float(shape[0])),
            "x": np.arange(float(shape[1])),
        },
    )
    return ImageStack.from_xarray(array, name=name)


class SumRulesSetTests(AppTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.plus = self.window.add_stack_to_experiment(fe_stack(1.0, "Fe_plus"))
        self.minus = self.window.add_stack_to_experiment(fe_stack(-1.0, "Fe_minus"))
        # Two areas on the left (with XMCD), one on the right (none).
        self.areas = self.save_areas(self.plus, [(0.0, 0.0, 1.0, 2.0), (2.0, 2.0, 1.0, 2.0), (5.0, 1.0, 2.0, 2.0)])
        self.window.workspace.data_tree.clearSelection()
        self.window.open_sum_rules()
        self.rules = self.window.sum_rules_window
        self.rules.cmb_w1.setCurrentIndex(self.rules.cmb_w1.findData(self.plus))
        self.rules.cmb_w2.setCurrentIndex(self.rules.cmb_w2.findData(self.minus))
        self.rules.cmb_region.setCurrentIndex(self.rules.cmb_region.findData("image"))
        self.window._update_sum_rules_spectra()

    def area_means(self, area_id: str):
        experiment = self.window.experiment
        geometry = get_analysis_metadata(experiment.get(area_id))["geometry"]
        plus = experiment.get(self.plus).stack
        mask = area_mask(geometry, plus.x_coords, plus.y_coords)
        means = [np.asarray(experiment.get(i).stack.data)[:, mask].mean(axis=1) for i in (self.plus, self.minus)]
        return plus.z_coords, means, int(mask.sum())

    def test_an_area_of_the_set(self) -> None:
        rules = self.rules
        spectrum_set = self.area_set(self.plus)
        self.assertEqual([s.key for s in rules.set_bar.sets()], [spectrum_set.key])
        rules.set_bar.choose(spectrum_set.key)
        self.window._update_sum_rules_spectra()
        first = spectrum_set.members[0]
        self.assertEqual(rules.region(), f"area:{first}")
        self.assertFalse(rules.cmb_region.isEnabled())
        x, (plus, minus), pixels = self.area_means(first)
        np.testing.assert_allclose(rules._w1, plus)
        np.testing.assert_allclose(rules._w2, minus)
        self.assertIn(f"{pixels} px", rules.lbl_region.text())
        self.assertEqual(self.window._sum_rules_inputs["region"], f"area:{first}")
        rules.set_bar.choose(None)
        self.window._update_sum_rules_spectra()
        self.assertEqual(rules.region(), "image")
        self.assertTrue(rules.cmb_region.isEnabled())

    def test_sum_rules_of_all(self) -> None:
        rules = self.rules
        spectrum_set = self.area_set(self.plus)
        rules.set_bar.choose(spectrum_set.key)
        self.window._update_sum_rules_spectra()
        settings = rules.settings
        self.assertEqual(rules.run_set(), 3)
        header, rows = rules.set_results(exact=True)
        self.assertEqual(header[:4], ["Area", "Pixels", "Edge step", "m_orb (μB/atom)"])
        for item_id, cells in rows:
            x, (plus, minus), pixels = self.area_means(item_id)
            xs, first, second = sr.common_grid(x, plus, x, minus)
            expected = sr.analyse(xs, first, second, settings)
            self.assertEqual(cells[1], str(pixels))
            self.assertAlmostEqual(float(cells[3]), expected.moments["orbital"], places=9)
            self.assertAlmostEqual(float(cells[4]), expected.moments["spin"], places=9)
        spins = {item_id: float(cells[4]) for item_id, cells in rows}
        self.assertGreater(abs(spins[self.areas[0]]), 0.1)
        self.assertLess(abs(spins[self.areas[2]]), 1e-6)  # the right half: no XMCD
        self.assertEqual(rules._set_results_window.table.rowCount(), 3)

    def test_sets_need_two_stacks_of_one_size(self) -> None:
        rules = self.rules
        self.assertTrue(rules.set_bar.sets())
        other = self.window.add_stack_to_experiment(fe_stack(1.0, "small", shape=(4, 4)))
        rules.set_sources(rules.source_entries() + [(other, "small")], self.plus, other, [("roi", "Area"), ("image", "Whole image")], "image")
        self.window._update_sum_rules_spectra()
        self.assertEqual(rules.set_bar.sets(), [])


class OperationsSetTests(AppTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.image_id = self.window.add_stack_to_experiment(peak_stack())
        self.areas = self.save_areas(self.image_id, [(x0, 1.0, 1.0, 2.0) for x0 in (0.0, 3.0, 6.0)])
        self.panel = self.window.one_d_operations

    def test_a_spectrum_of_the_set_is_the_target(self) -> None:
        spectrum_set = self.area_set(self.image_id)
        self.panel.set_bar.choose(spectrum_set.key)
        self.panel.set_bar.show_member(1)
        second = spectrum_set.members[1]
        target = self.window._one_d_operations_target
        self.assertEqual(getattr(target, "item_id", None), second)
        self.panel.set_bar.show_member(0)
        self.panel.set_bar.show_member(1)  # its window again, not a new one
        self.assertEqual(len(self.window._saved_profile_viewers_for_item(second)), 1)

    def test_apply_to_all(self) -> None:
        spectrum_set = self.area_set(self.image_id)
        panel = self.panel
        panel.set_bar.choose(spectrum_set.key)
        self.assertFalse(panel.btn_set_apply.isEnabled())  # nothing made yet
        self.assertTrue(panel.operations_bar.normalize_in_range("max", 83.0, 85.0))
        self.assertTrue(panel.btn_set_apply.isEnabled())
        self.assertIn("Region maximum = 1", panel.lbl_set_operation.text())
        current = self.window.experiment.current_folder_id
        panel.btn_set_apply.click()
        folder = next(f for f in self.window.experiment.folders(current) if f.name == "Au4f norm_max")
        saved = self.window.experiment.items(folder.folder_id)
        self.assertEqual(len(saved), 3)
        for item in saved:
            operation = get_analysis_metadata(item)["parameters"]["profile_operation"]
            source = self.window.experiment.get(operation["input_profiles"][0]["item_id"])
            values = np.asarray(source.profile.values, dtype=float)
            inside = (X >= 83.0) & (X <= 85.0)
            np.testing.assert_allclose(item.profile.values, values / values[inside].max())
            self.assertEqual(operation["set"]["kind"], "areas")
        # The new folder is a set of its own.
        keys = {s.key for s in find_sets(self.window.experiment)}
        self.assertIn(f"folder:{folder.folder_id}", keys)

    def test_apply_to_all_refreshes_the_data_browser_once(self) -> None:
        spectrum_set = self.area_set(self.image_id)
        operation = {"kind": "whole_line_mean", "operation": "normalize"}
        workspace = self.window.workspace
        with patch.object(workspace, "refresh_experiment", wraps=workspace.refresh_experiment) as refresh:
            saved = self.window.apply_operation_to_set(spectrum_set, operation)
        self.assertEqual(len(saved), 3)
        self.assertEqual(refresh.call_count, 1)
        folder = self.window.experiment.get(saved[0].item_id).parent_id
        self.assertEqual(self.window.workspace.selected_folder_id(), folder)

    def test_apply_to_all_says_what_failed(self) -> None:
        spectrum_set = self.area_set(self.image_id)
        operation = {"kind": "region", "operation": "normalize", "statistic": "max", "region": [200.0, 210.0]}
        with patch.object(QMessageBox, "information") as information:
            saved = self.window.apply_operation_to_set(spectrum_set, operation)
        self.assertEqual(saved, [])
        self.assertIn("on 0 of 3 spectra", information.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
