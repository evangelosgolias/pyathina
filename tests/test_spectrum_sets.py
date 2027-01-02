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
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6 import sip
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
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profile_operations import ProfileOperationsBar, operation_label, repeat_operation
from pyathina.set_bar import SetBar, SetResultsWindow, run_over_set
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet, find_sets, in_name_order
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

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
        names = ["ROI 10²", "ROI 10", "ROI 2", "roi 1", "ROI 1b"]  # "²": a digit, but no number
        items = [SimpleNamespace(name=name) for name in names]
        self.assertEqual([item.name for item in in_name_order(items)], ["roi 1", "ROI 1b", "ROI 2", "ROI 10", "ROI 10²"])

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

    def test_a_region_in_the_unit_of_each_spectrum(self) -> None:
        # -1 to 2 eV was taken as -1 to 2 meV and keV, without a word.
        x = np.linspace(-5.0, 5.0, 101)
        y = 2.0 + 0.5 * x
        region = {
            "kind": "region", "operation": "normalize", "statistic": "mean",
            "region": [-1.0, 2.0], "x_label": "Binding energy (eV)",
        }
        expected, _name, details = repeat_operation(region, x, y, "Binding energy (eV)")
        self.assertEqual(details["region"], [-1.0, 2.0])
        for scale, unit in ((1000.0, "meV"), (0.001, "keV")):
            values, _name, details = repeat_operation(region, x * scale, y, f"Binding energy ({unit})")
            np.testing.assert_allclose(values, expected, rtol=1e-12)
            np.testing.assert_allclose(details["region"], [-scale, 2.0 * scale])
        # Without a unit by its numbers; other quantities are refused.
        np.testing.assert_allclose(repeat_operation(region, x, y, "x")[0], expected)
        with self.assertRaisesRegex(ValueError, "in nm, the region in eV"):
            repeat_operation(region, x, y, "distance (nm)")
        with self.assertRaisesRegex(ValueError, "kinetic energy, the region is of a binding"):
            repeat_operation(region, x, y, "Kinetic energy (eV)")

    def test_a_region_on_a_scaled_line_profile(self) -> None:
        # Its curve stays in µm; the axis, and what is saved of it, are in nm.
        window = LineProfileWindow()
        self.addCleanup(dispose, window)
        x, y = np.arange(11.0), 2.0 + np.arange(11.0)
        window.set_profile(x, y, 0.0, "Fe", ((0.0, 0.0), (10.0, 0.0)), 1, x_label="distance (µm)")
        window.scale_to_line_length(25.0, "nm")
        bar = window.operations_bar
        self.assertTrue(bar.normalize_in_range("mean", 2.0, 4.0))
        for scale, label in ((2.5, "distance (nm)"), (0.0025, "distance (µm)")):
            values, _name, _details = repeat_operation(bar.last_operation, scale * x, y, label)
            np.testing.assert_allclose(values, y / 5.0)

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


class PeakFitMemberTests(unittest.TestCase):
    """What belongs to each spectrum of a set in Peak fitting: one spectrum
    showed with the axis, the normalization, the energies and, without data
    in the fit range, the results of another (2026-12-13)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def open(self, spectra: dict, x_label: str, watch=None) -> PeakFitWindow:
        """Peak fitting on the first of ``spectra`` (name: x, y), with all
        of them as its set. ``watch``: gives of a name what tells whether
        its values were changed since."""
        names = tuple(spectra)
        window = PeakFitWindow(*spectra[names[0]], source_name=names[0], x_label=x_label)
        self.addCleanup(dispose, window)
        window.dataset_id = names[0]
        if watch is not None:
            window.watch_dataset(watch(names[0]))
        window.spectrum_source = lambda name: SetSpectrum(
            name, name, *spectra[name], x_label=x_label, changed=watch(name) if watch is not None else None
        )
        self.set = SpectrumSet("folder:f", "f", names, names, "folder", "f")
        window.set_sets([self.set])
        window.set_bar.choose(self.set.key)
        return window

    def show(self, window: PeakFitWindow, name: str) -> None:
        window.set_bar.show_member(self.set.members.index(name))
        self.assertEqual(window.source_name, name)

    def xas(self) -> dict:
        """Fe L₂,₃ in counts, with edge steps of 1000, 500 and 800 counts
        (the points on them see 2.5 % less: the steps have long tails)."""
        x = np.round(np.arange(698.0, 738.01, 0.25), 3)
        steps = xe.EdgeSteps(pre=700.5, edges=(707.0, 720.0), post=735.0, edge_set="l23")
        mean = 0.2 + xe.step_sum(x, steps) + pf.gaussian(x, 708.0, 3.0, 2.0) + pf.gaussian(x, 721.0, 1.2, 2.4)
        return {"A": (x, 1000.0 * mean), "B": (x, 500.0 * mean), "C": (x, 800.0 * mean)}

    def test_the_normalization_belongs_to_each(self) -> None:
        spectra = self.xas()
        window = self.open(spectra, "Photon energy (eV)")
        window.apply_template("l23_edge")
        window.run_fit()
        counts = window.model.components[0].height.value
        self.assertGreater(counts, 2000.0)
        self.show(window, "B")
        window.set_normalized(True)
        window.run_fit()
        share = window.model.components[0].height.value
        self.assertAlmostEqual(share / (counts / 1000.0), 1.0, delta=0.05)
        # A was fitted as measured. (Its fit in counts came back on the
        # normalized data, and Save fit saved both.)
        self.show(window, "A")
        self.assertFalse(window.chk_normalize.isChecked())
        np.testing.assert_array_equal(window._y, spectra["A"][1])
        self.assertAlmostEqual(window.model.components[0].height.value, counts)
        saved = []
        window.result_ready.connect(saved.extend)
        window.save_fit()
        self.assertNotIn("fit_normalized", [name for _x, _y, name, _details in saved])
        self.assertIsNone(saved[0][3][pf.PEAK_FIT_METADATA_KEY].get("normalization"))
        self.show(window, "B")
        self.assertTrue(window.chk_normalize.isChecked())
        self.assertAlmostEqual(float(np.ptp(window._y)), float(np.ptp(spectra["B"][1])) / 500.0, delta=0.1)
        self.assertAlmostEqual(window.model.components[0].height.value, share)

    def test_a_spectrum_that_ends_before_the_post_edge_point(self) -> None:
        x, y = self.xas()["A"]
        spectra = {
            "A": (x, y), "B": (x, np.where(x > 721.0, np.nan, y)), "C": (x, np.where(x == 735.0, np.nan, y)),
            "D": (x, np.where(x < 707.0, np.nan, y)),
        }
        window = self.open(spectra, "Photon energy (eV)")
        window.apply_template("l23_edge")
        window.model.edge_steps.average = 0.02
        window.model.edge_steps.pre, window.model.edge_steps.post = 700.5, 735.0
        window.set_normalized(True)
        window.range_region.setRegion((704.0, 712.0))
        window.fit_set()
        fits = window._set_fits
        # B was normalized by its white line at 721, and came out at half the height.
        self.assertEqual([name for name in spectra if fits[name].result is None], ["B", "D"])
        self.assertIn("no level at 735", fits["B"].error)
        self.assertIn("no level at 700.5", fits["D"].error)
        whole, gap = (fits[name].result.model.components[0].height.value for name in "AC")
        self.assertAlmostEqual(gap / whole, 1.0, places=3)

    def test_the_ones_after_a_spectrum_too_short_are_normalized(self) -> None:
        spectra = self.xas()
        x, y = spectra["B"]
        spectra["B"] = x[x <= 733.5], y[x <= 733.5]  # on the flat part, before the post-edge point
        for background in ("edge_steps", "linear"):
            window = self.open(spectra, "Photon energy (eV)")
            window.apply_template("l23_edge")
            window.model.edge_steps.pre, window.model.edge_steps.post = 700.5, 735.0
            if background == "linear":
                window.set_background("linear")
                window._norm_regions = {"pre": (698.0, 703.0), "post": (734.0, 738.0)}
            window.set_normalized(True)
            window.run_fit()
            height = window.model.components[0].height.value
            with self.subTest(background=background):
                self.show(window, "B")
                reason = window.lbl_norm.text()
                self.assertFalse(window.chk_normalize.isChecked())
                np.testing.assert_array_equal(window._y, spectra["B"][1])
                self.assertNotIn("Edge step", reason)
                window.run_fit()  # (without a level there are no edge steps to fit on)
                self.assertEqual(window._fitted, background == "linear")
                if background == "linear":
                    notes = window.set_results()[1][1][1][-1]
                    self.assertIn("as measured: " + reason.rstrip("."), notes)
                self.show(window, "A")
                self.show(window, "B")  # as it was left
                self.assertEqual((window.lbl_norm.text(), window._fitted), (reason, background == "linear"))
                self.show(window, "C")
                self.assertTrue(window.chk_normalize.isChecked())
                self.assertNotIn(reason, window.lbl_norm.text())
                window.run_fit()
                self.assertAlmostEqual(window.model.components[0].height.value / height, 1.0, delta=0.01)
                for shown in "CB":
                    self.show(window, shown)
                    self.assertEqual(window.fit_set(), 2)
                    fits = window._set_fits
                    self.assertEqual((fits["B"].result, fits["B"].error), (None, reason))
                    for name in "AC":
                        self.assertTrue(fits[name].normalized)
                        found = fits[name].result.model.components[0].height.value
                        self.assertAlmostEqual(found / height, 1.0, delta=0.01)
                # With its point moved onto B, B is fitted with the others.
                if background == "edge_steps":
                    window.model.edge_steps.post = 733.0
                    self.assertEqual(window.fit_set(), 3)
                    self.assertTrue(window.chk_normalize.isChecked())
                    found = window.model.components[0].height.value
                    self.assertAlmostEqual(found / height, 1.0, delta=0.01)

    def test_normalize_taken_off_stays_off_after_a_spectrum_too_short(self) -> None:
        spectra = self.xas()
        x, y = spectra["B"]
        spectra |= {"B": (x[x <= 730.0], y[x <= 730.0]), "D": spectra["A"]}
        window = self.open(spectra, "Photon energy (eV)")
        window.apply_template("l23_edge")
        window.model.edge_steps.pre, window.model.edge_steps.post = 700.5, 735.0
        self.show(window, "C")  # as measured
        self.show(window, "A")
        window.set_normalized(True)
        self.show(window, "B")
        self.assertIn("no level at 735", window.lbl_norm.text())
        self.show(window, "C")  # as it was left: not asked for
        self.assertTrue(window.lbl_norm.text().startswith("Off:"))
        self.show(window, "D")
        self.assertFalse(window.chk_normalize.isChecked())
        self.assertTrue(window.lbl_norm.text().startswith("Off:"))
        self.assertEqual(window.fit_set(), 3)  # (B ends before the edge steps, too)
        self.assertFalse(any(fit.normalized for fit in window._set_fits.values()))

    def test_normalize_refused_after_a_click_is_off_for_all(self) -> None:
        spectra = self.xas()
        x, y = spectra["B"]
        spectra = {"B": (x[x <= 731.0], y[x <= 731.0]), "A": spectra["A"], "C": spectra["C"]}
        window = self.open(spectra, "Photon energy (eV)")
        window.apply_template("l23_edge")
        window.set_background("linear")
        window._norm_regions = {"pre": (699.0, 703.0), "post": (733.0, 737.0)}
        for _click in range(2):
            window.chk_normalize.click()
            self.assertFalse(window.chk_normalize.isChecked())
            self.assertIn("733 – 737 holds fewer", window.lbl_norm.text())
        self.assertEqual(window.fit_set(), 3)
        self.assertFalse(any(fit.normalized for fit in window._set_fits.values()))
        self.assertIn("733 – 737 holds fewer", window.lbl_norm.text())
        # The reason goes with the region; the box stays as it was left.
        window.post_region.setRegion((728.0, 730.5))
        window._normalization_regions_changed()
        self.assertTrue(window.lbl_norm.text().startswith("Off:"))
        self.assertEqual(window.fit_set(), 3)
        self.assertFalse(any(fit.normalized for fit in window._set_fits.values()))
        window.chk_normalize.click()
        self.assertTrue(window.chk_normalize.isChecked())

    def test_a_point_moved_onto_a_spectrum_too_short_normalizes_it(self) -> None:
        for clicked in (False, True):
            spectra = self.xas()
            x, y = spectra["B"]
            spectra["B"] = x[x <= 731.0], y[x <= 731.0]
            window = self.open(spectra, "Photon energy (eV)")
            window.apply_template("l23_edge")
            window.model.edge_steps.pre, window.model.edge_steps.post = 700.5, 735.0
            window.set_normalized(True)
            window.run_fit()
            height = window.model.components[0].height.value
            self.show(window, "B")
            self.assertIn("no level at 735", window.lbl_norm.text())
            if clicked:  # here: the empty box is the user's then
                window.chk_normalize.click()
                self.assertIn("no level at 735", window.lbl_norm.text())
            window._move_edge_point(3, 730.0)
            with self.subTest(clicked=clicked):
                self.assertNotIn("no level", window.lbl_norm.text())
                self.assertEqual(window.chk_normalize.isChecked(), not clicked)
                self.assertEqual(window.fit_set(), 3)
                self.assertEqual({fit.normalized for fit in window._set_fits.values()}, {not clicked})
                if not clicked:
                    found = window.model.components[0].height.value
                    self.assertAlmostEqual(found / height, 1.0, delta=0.03)

    def test_one_shown_but_not_fitted_is_on_its_own_normalization(self) -> None:
        window = self.open(self.xas(), "Photon energy (eV)")
        window.apply_template("l23_edge")
        self.show(window, "C")  # new: as measured, like A
        self.assertFalse(window.chk_normalize.isChecked())
        self.show(window, "B")
        window.set_normalized(True)
        window.run_fit()
        share = window.model.components[0].height.value
        # The model goes along, its heights in the unit C is shown in.
        self.show(window, "C")
        self.assertFalse(window.chk_normalize.isChecked())
        self.assertAlmostEqual(window.model.components[0].height.value / share, 800.0, delta=24.0)
        self.assertEqual(window.fit_set(), 3)  # Fit all: as C is shown
        self.show(window, "B")
        self.assertFalse(window.chk_normalize.isChecked())

    def test_an_undetermined_position_in_the_results(self) -> None:
        y = pf.evaluate(doublet_model(900.0, 700.0), X).total + np.random.default_rng(4).normal(0.0, 5.0, X.size)
        window = self.open({"A": (X, y), "B": (X, y)}, "Binding energy (eV)")
        window.set_background("linear")
        for position in (84.0, 87.7, 90.0):
            component = window.add_component("gaussian")
            component.position.value, component.fwhm_g.value = position, 0.9
        component.height.value, component.height.fixed = 0.0, True  # no line
        self.assertEqual(window.fit_set(), 2)
        for exact in (False, True):
            _header, rows = window.set_results(exact=exact)
            for _name, cells in rows:
                self.assertGreater(float(cells[2]), 0.0)
                self.assertEqual(cells[12], "—")
        _header, ((_name, cells), _row) = window.set_results()
        row = pf.component_table(window._set_fits["A"].result.model)[0]
        self.assertEqual(cells[1:3], [f"{row['position']:.4f}", f"{row['position_error']:.4f}"])  # ± 0.0025

    def test_the_regions_belong_to_each(self) -> None:
        window = self.open(self.xas(), "Photon energy (eV)")
        window.set_background("constant")  # normalized by the regions
        window.pre_region.setRegion((698.0, 703.0))
        window._normalization_regions_changed()
        self.show(window, "B")
        window.pre_region.setRegion((699.0, 705.0))
        window._normalization_regions_changed()
        for name, region in (("A", (698.0, 703.0)), ("B", (699.0, 705.0)), ("C", (699.0, 705.0))):
            self.show(window, name)
            self.assertEqual(window._norm_regions["pre"], region, name)
            self.assertEqual(window.pre_region.getRegion(), region, name)

    def test_the_axis_belongs_to_each(self) -> None:
        x = np.linspace(390.0, 410.0, 201)
        model = pf.FitModel(background="shirley", binding_energy=False, fit_range=(390.0, 410.0))
        model.components.append(gaussian("N 1s", 400.0, 1000.0))
        model.offset.value, model.shirley.value = 100.0, 0.25
        y = pf.evaluate(model, x).total
        window = self.open({"A": (x, y), "B": (x, 0.8 * y), "C": (x, 0.6 * y)}, "Energy (eV)")
        window.add_component("gaussian")
        window.run_fit()  # on binding energies, as the name of the axis says nothing
        self.show(window, "B")
        window.set_axis_mode("kinetic")
        window.run_fit()
        self.assertGreater(window.result.r_squared, 0.99999)
        for name, mode in (("A", "binding"), ("B", "kinetic"), ("C", "kinetic"), ("A", "binding")):
            self.show(window, name)
            self.assertEqual(window.cmb_axis.currentData(), mode, name)
            self.assertEqual(window.model.binding_energy, mode == "binding", name)
        # (The box said kinetic for A too, but Run fit had the step fall to
        # the other side, and choosing kinetic again changed nothing.)
        window.set_axis_mode("kinetic")
        window.run_fit()
        self.assertGreater(window.result.r_squared, 0.99999)

    def test_the_energy_shift_belongs_to_each(self) -> None:
        y = pf.evaluate(doublet_model(900.0, 700.0), X).total
        window = self.open({"A": (X, y), "B": (X, 0.5 * y)}, "Binding energy (eV)")
        window.shift_energies(-0.25)  # A alone, without a fit
        self.show(window, "B")
        self.assertEqual(window.energy_shift(), 0.0)
        np.testing.assert_array_equal(window._x, X)
        self.show(window, "A")
        self.assertEqual(window.energy_shift(), -0.25)
        np.testing.assert_allclose(window._x, X - 0.25)
        # Fitted, then changed and shifted on: its fit comes back, where the
        # spectrum is now.
        for position in (83.75, 87.45):
            component = window.add_component("gaussian")
            component.position.value, component.fwhm_g.value = position, 0.9
        window.set_background("linear")
        window.run_fit()
        window.model.components[0].height.value = 1.0
        window._model_edited()
        window.shift_energies(0.5)
        self.show(window, "B")
        self.show(window, "A")
        self.assertEqual(window.energy_shift(), 0.25)
        self.assertAlmostEqual(window.model.components[0].position.value, 84.25, places=6)
        self.assertAlmostEqual(window.model.components[0].height.value, 900.0, places=3)

    def test_a_kept_fit_follows_the_calibration_of_its_dataset(self) -> None:
        # The axis of A is calibrated elsewhere while B is shown: its fit
        # came back beside the line, with its old R².
        y = pf.evaluate(doublet_model(900.0, 0.0), X).total
        energies = {"A": X, "B": X}
        shifts = {"A": 0.0, "B": 0.0}
        window = self.open({"A": (X, y), "B": (X, y)}, "Binding energy (eV)")
        window.spectrum_source = lambda name: SetSpectrum(name, name, energies[name] + shifts[name], y)
        window.follow_dataset_axis(shifts.get)
        window.set_background("linear")
        window.add_component("gaussian")
        window.run_fit()
        self.show(window, "B")
        shifts["A"] = -0.3
        self.assertAlmostEqual(float(window.set_results(exact=True)[1][0][1][1]), 83.7, places=6)
        self.show(window, "A")
        self.assertEqual(window.energy_shift(), 0.0)  # it is the dataset's
        self.assertAlmostEqual(float(window._x[0]), 79.7)
        self.assertAlmostEqual(window.model.components[0].position.value, 83.7, places=6)
        np.testing.assert_allclose(window._evaluation.total, y, rtol=1e-6)
        # Calibrated here, after a change of the model, and back.
        window.model.components[0].height.value = 1.0
        window._model_edited()
        shifts["A"] = -0.5
        window.shift_energies(-0.2)
        self.assertAlmostEqual(float(window.set_results(exact=True)[1][0][1][1]), 83.5, places=6)
        self.show(window, "B")
        self.show(window, "A")
        self.assertAlmostEqual(window.spectrum_offset(), 0.0)
        self.assertAlmostEqual(window.model.components[0].position.value, 83.5, places=6)
        np.testing.assert_allclose(window._evaluation.total, y, rtol=1e-6)

    def test_a_calibration_taken_back_elsewhere_leaves_the_fit_shown(self) -> None:
        # The other window's Undo moves the dataset's axis back, not this
        # window: its table of the set gave the fit another position than its
        # graph, until another spectrum was shown.
        y = pf.evaluate(doublet_model(900.0, 0.0), X).total
        shifts = {"A": 0.0, "B": 0.0}
        window = self.open({"A": (X, y), "B": (X, y)}, "Binding energy (eV)")
        window.spectrum_source = lambda name: SetSpectrum(name, name, X + shifts[name], y)
        window.follow_dataset_axis(shifts.get)
        window.set_background("linear")
        window.add_component("gaussian")
        window.run_fit()

        def in_the_table() -> float:
            return float(window.set_results(exact=True)[1][0][1][1])

        shifts["A"] = 0.5
        window.shift_energies(0.5)
        self.assertAlmostEqual(in_the_table(), 84.5, places=6)
        shifts["A"] = 0.0
        self.assertAlmostEqual(window.line_positions()[0][1], 84.5, places=6)
        self.assertAlmostEqual(in_the_table(), 84.5, places=6)
        self.show(window, "B")
        self.assertAlmostEqual(in_the_table(), 84.5, places=6)
        self.show(window, "A")
        self.assertAlmostEqual(in_the_table(), 84.5, places=6)
        window.shift_energies(-0.5)
        self.assertAlmostEqual(in_the_table(), 84.0, places=6)

    def test_without_data_in_the_fit_range_the_table_is_empty(self) -> None:
        xo, xc = np.linspace(525.0, 537.0, 121), np.linspace(280.0, 292.0, 121)
        window = self.open(
            {
                "O1s": (xo, 100.0 + pf.gaussian(xo, 530.0, 1000.0, 1.2)),
                "C1s": (xc, 80.0 + pf.gaussian(xc, 285.0, 500.0, 1.2)),
            },
            "Binding energy (eV)",
        )
        window.set_background("constant")
        window.add_component("gaussian").name = "O 1s"
        window.run_fit()
        self.assertIn("530", window.table_rows()[1][1])
        self.show(window, "C1s")  # the fit range goes along: no data of C 1s in it
        self.assertEqual(len(window.table_rows()), 1)  # it held the O 1s fit
        self.assertEqual(window.curves(), [])
        self.assertNotIn("R²", window.lbl_stats.text())
        self.assertIn("fit range", window.lbl_stats.text())
        for curve, _fill, _label in window._line_items:
            self.assertEqual(len(curve.getData()[0]) if curve.getData()[0] is not None else 0, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.csv"
            window.export_csv(path)
            self.assertNotIn("O 1s", path.read_text(encoding="utf-8"))
        self.show(window, "O1s")
        self.assertIn("530", window.table_rows()[1][1])
        self.assertIn("R²", window.lbl_stats.text())

    def test_two_doublets_of_one_name_keep_four_columns(self) -> None:
        # The second state's "Au 4f" became "Au 4f (2)", the name of the
        # first state's partner, and took its column (hunt of 22 Dec).
        x = np.arange(80.0, 95.0, 0.05)
        lines = ((84.0, 1000.0), (87.67, 750.0), (85.0, 400.0), (88.67, 300.0))
        y = 100.0 + sum(pf.gaussian(x, p, h, 0.8) for p, h in lines)
        window = self.open({"A": (x, y), "B": (x, 1.1 * y)}, "Binding energy (eV)")
        window.set_background("linear")
        for position, height in ((84.0, 1000.0), (85.0, 400.0)):
            component = window.add_component("gaussian")
            component.position.value, component.height.value, component.fwhm_g.value = position, height, 0.8
            component.name = "Au 4f"  # the partner's name left empty: "Au 4f (2)"
            component.doublet, component.splitting.value, component.ratio.value = True, 3.67, 0.75
        self.assertEqual(window.fit_set(), 2)
        header, rows = window.set_results(exact=True)
        labels = ["Au 4f", "Au 4f (2)", "Au 4f (3)", "Au 4f (2) (2)"]
        self.assertEqual([h[: -len(" position")] for h in header if h.endswith(" position")], labels)
        self.show(window, "A")
        table = pf.component_table(window.result.model)
        cells = dict(zip(header, rows[0][1]))
        for label, row in zip(labels, table):  # as the window's table lists them
            self.assertAlmostEqual(float(cells[f"{label} position"]), row["position"], places=6)
            self.assertAlmostEqual(float(cells[f"{label} area"]), row["area"], places=6)
        self.assertAlmostEqual(float(cells["Au 4f (2) position"]), 87.67, delta=0.01)

    def two_states(self, spectra: dict, watch=None) -> PeakFitWindow:
        """A window on ``spectra`` with two lines of one name in its model."""
        window = self.open(spectra, "Binding energy (eV)", watch)
        window.set_background("constant")
        for position, height in ((284.8, 1000.0), (287.0, 300.0)):
            component = window.add_component("gaussian")
            component.name = "C 1s"
            component.position.value, component.height.value, component.fwhm_g.value = position, height, 1.0
        window._rebuild_cards()
        return window

    @staticmethod
    def c1s(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        x = np.linspace(280.0, 292.0, 241)
        return x, scale * (100.0 + pf.gaussian(x, 284.8, 1000.0, 1.0) + pf.gaussian(x, 287.0, 300.0, 1.2))

    def test_the_note_of_a_changed_spectrum_stays_with_it(self) -> None:
        # Shown again, the old fit lost its note, and stood in the window as
        # the fit of the new values on the second visit; or the note went to
        # the spectrum shown next (2026-12-27).
        spectra = {name: self.c1s(scale) for name, scale in (("A", 1.0), ("B", 1.1), ("C", 1.2))}
        changed = dict.fromkeys(spectra, False)

        def watch(name: str):
            """As the main window's: whether it was changed since now."""
            then = changed[name]
            return lambda: changed[name] != then

        window = self.two_states(spectra, watch)
        self.assertEqual(window.fit_set(), 3)

        def noted() -> list[str]:
            return [item_id for item_id, cells in window.set_results()[1] if "changed" in cells[-1]]

        self.assertEqual(noted(), [])
        spectra["C"] = self.c1s(2.4)
        changed["C"] = True
        for name in ("C", "A", "C", "B"):
            self.show(window, name)
            self.assertEqual(noted(), ["C"], name)
            self.assertEqual(window._fitted, name != "C", name)
        # The one shown is changed, then another shown: it alone has the note.
        changed["B"] = True
        self.show(window, "A")
        self.assertEqual(noted(), ["B", "C"])
        self.show(window, "C")
        window.run_fit()
        self.assertEqual(noted(), ["B"])
        header, rows = window.set_results(exact=True)
        area = float(dict(zip(header, rows[2][1]))["C 1s area"])
        self.assertAlmostEqual(area, 2.4 * 1000.0 * math.sqrt(math.pi / (4.0 * math.log(2.0))), delta=0.5)

    def test_a_line_keeps_its_column_without_the_other_of_its_name(self) -> None:
        window = self.two_states({"A": self.c1s(), "B": self.c1s(1.1), "C": self.c1s(1.2)})
        self.assertEqual(window.fit_set(), 3)
        for name in ("A", "B"):  # also the first of the table
            self.show(window, name)
            window.remove_component(window.model.components[0].uid)
            window.run_fit()
            header, rows = window.set_results(exact=True)
            cells = dict(zip(header, dict(rows)[name]))
            self.assertEqual(cells["C 1s position"], "", name)
            self.assertAlmostEqual(float(cells["C 1s (2) position"]), 287.0, delta=0.5)
        # A line put in its place stands where C has that line.
        component = window.add_component("gaussian")
        component.name, component.position.value = "C 1s", 284.8
        window.run_fit()
        header, rows = window.set_results(exact=True)
        both = [dict(zip(header, dict(rows)[name])) for name in "BC"]
        for label in ("C 1s", "C 1s (2)"):
            first, second = (float(cells[f"{label} position"]) for cells in both)
            self.assertAlmostEqual(first, second, delta=0.01)

    def test_rows_in_ev_and_kev_say_so(self) -> None:
        x, y = self.c1s()
        window = self.two_states({"A": (x, y), "B": (x, 1.1 * y), "K": (x / 1000.0, y)})
        source = window.spectrum_source
        window.spectrum_source = lambda item_id: (
            replace(source(item_id), x_label="Binding energy (keV)") if item_id == "K" else source(item_id)
        )
        window.fit_set()
        # The model is for the energies, whatever their unit.
        fits = {name: window._set_fits[name].result.model.components for name in ("A", "K")}
        for own, other in zip(*fits.values()):
            for key in ("position", "fwhm_g"):
                self.assertAlmostEqual(1000.0 * getattr(other, key).value, getattr(own, key).value, places=4)
            self.assertAlmostEqual(other.height.value / own.height.value, 1.0, places=4)
        self.show(window, "K")
        self.assertAlmostEqual(window.model.components[0].position.value, fits["K"][0].position.value)
        window.run_fit()
        self.assertAlmostEqual(window.model.components[0].position.value, fits["K"][0].position.value, places=6)
        notes = {name: cells[-1] for name, cells in window.set_results()[1]}
        for name, unit in (("A", "eV"), ("B", "eV"), ("K", "keV")):
            self.assertIn(f"position, FWHM and area in {unit}", notes[name])

    def test_the_model_goes_along_in_the_unit_of_the_spectrum_shown(self) -> None:
        x, y = self.c1s()
        factors = {"A": 1.0, "K": 1e-3, "M": 1e3, "B": 1.0}
        for unnamed in (False, True):  # an axis that names no unit is in eV
            labels = {"A": "Binding energy (eV)", "K": "Binding energy (keV)", "M": "Binding energy (meV)"}
            labels["B"] = "Binding energy" if unnamed else labels["A"]
            window = self.two_states({name: (x * factor, y) for name, factor in factors.items()})
            source = window.spectrum_source
            window.spectrum_source = lambda item_id: replace(source(item_id), x_label=labels[item_id])
            places = [component.position.value for component in window.model.components]
            for shown in ("K", "M", "B"):
                self.show(window, shown)
                found = [component.position.value / factors[shown] for component in window.model.components]
                np.testing.assert_allclose(found, places, rtol=1e-9)
                low, high = window.range_region.getRegion()
                self.assertTrue(x[0] - 1.0 <= low / factors[shown] < high / factors[shown] <= x[-1] + 1.0)
            window.fit_set()
            fits = {name: window._set_fits[name].result.model.components for name in factors}
            for name, factor in factors.items():
                for own, other in zip(fits["A"], fits[name]):
                    self.assertAlmostEqual(other.position.value / factor, own.position.value, places=4)
                    self.assertAlmostEqual(other.height.value / own.height.value, 1.0, places=4)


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
        # The heading over the controls kept the first spectrum's name.
        self.assertEqual((fit.lbl_source.text(), fit.lbl_source.toolTip()), (name, name))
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

    def test_fit_all_with_spectra_of_other_intensities(self) -> None:
        # One four times brighter or more got its second line elsewhere.
        fit = self.fit
        spectrum_set = self.area_set(self.image_id)
        for item_id, scale in zip(spectrum_set.members, (1.0, 10.0, 1000.0)):
            profile = self.window.experiment.get(item_id).profile
            profile.values = scale * np.asarray(profile.values, dtype=float)
        fit.set_bar.choose(spectrum_set.key)
        self.assertEqual(fit.fit_set(), 3)
        for _item_id, cells in fit.set_results(exact=True)[1]:
            self.assertAlmostEqual(float(cells[1]), 84.0, delta=0.05)
            self.assertAlmostEqual(float(cells[6]), 87.7, delta=0.05)
            self.assertEqual(cells[-1], "")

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

    def test_the_table_closes_with_its_window(self) -> None:
        """Closed, the window is only hidden: the table stayed on the screen,
        and a double click on a row showed that area nowhere. New Experiment
        left it empty."""
        rules = self.rules
        rules.set_bar.choose(self.area_set(self.plus).key)
        self.window._update_sum_rules_spectra()
        for close in (rules.close, self.window._close_data_windows):
            rules.show()
            rules.show_set_results()
            table = rules._set_results_window
            self.assertTrue(table.isVisible())
            close()
            self.assertIsNone(rules._set_results_window)
            self.assertTrue(sip.isdeleted(table) or not table.isVisible())

    def test_the_results_belong_to_their_w1_and_w2(self) -> None:
        # With another w2 the table still had the moments of the old one
        # (2026-12-13).
        other = self.window.add_stack_to_experiment(fe_stack(-0.3, "Fe_other"))
        self.window._refresh_browser()
        rules = self.rules
        spectrum_set = self.area_set(self.plus)
        rules.set_bar.choose(spectrum_set.key)
        self.window._update_sum_rules_spectra()
        rules.run_set()
        table = rules._set_results_window.table

        def shown() -> list[str]:
            return [table.item(row, 4).text() or table.item(row, 10).text() for row in range(table.rowCount())]

        first = shown()
        self.assertNotIn("not made", first)
        rules.cmb_w2.setCurrentIndex(rules.cmb_w2.findData(other))
        self.assertEqual(shown(), ["not made"] * 3)
        self.window._update_sum_rules_spectra()
        rules.run_set()
        self.assertNotIn("not made", shown())
        self.assertNotEqual(shown(), first)
        rules.cmb_w2.setCurrentIndex(rules.cmb_w2.findData(self.minus))
        self.assertEqual(shown(), ["not made"] * 3)

    def change(self, item_id: str, array: xr.DataArray) -> None:
        self.window.experiment.update_stack(item_id, ImageStack.from_xarray(array), update_name=False)
        self.window._update_sum_rules_spectra()

    def result_texts(self) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
        """The table of the set as shown, as copied and as exported."""
        window = self.rules._set_results_window
        table = window.table
        columns = range(table.columnCount())
        shown = [[table.horizontalHeaderItem(column).text() for column in columns]]
        shown += [[table.item(row, column).text() for column in columns] for row in range(table.rowCount())]
        with patch("pyathina.set_bar.QApplication.clipboard") as clipboard:
            window.copy_table()
        copied = clipboard.return_value.setText.call_args.args[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "set.csv"
            window.export_csv(path)
            text = path.read_text(encoding="utf-8-sig")
        lines = [line for line in text.splitlines() if not line.startswith("#")]
        return shown, [line.split("\t") for line in copied.splitlines()], list(csv.reader(lines))

    def test_the_results_keep_the_unit_they_were_made_in(self) -> None:
        # Copy table and Export wrote p of the eV under "p (keV)" (2026-12-27).
        rules = self.rules
        rules.set_bar.choose(self.area_set(self.plus).key)
        self.window._update_sum_rules_spectra()
        rules.run_set()
        before = self.result_texts()
        self.assertEqual(before[0][0][7], "p (eV)")
        for item_id in (self.plus, self.minus):
            array = self.window.experiment.get(item_id).stack.data_array
            energies = xr.DataArray(
                array["z"].values / 1000.0, dims=("z",), attrs={**array["z"].attrs, "units": "keV"}
            )
            self.change(item_id, array.assign_coords(z=energies))
        self.assertEqual(rules._x_unit(), "keV")
        for then, now in zip(before, self.result_texts()):
            self.assertEqual([row[:10] for row in now], [row[:10] for row in then])
            self.assertTrue(all("other values or energies" in row[10] for row in now[1:]))
        rules.run_set()
        for then, now in zip(before, self.result_texts()):
            self.assertEqual(now[0][7:10], ["p (keV)", "q (keV)", "r (keV)"])
            for old, new in zip(then[1:3], now[1:3]):
                self.assertEqual(new[10], "")
                self.assertAlmostEqual(float(new[7]) / (0.001 * float(old[7])), 1.0, places=3)

    def test_results_of_other_values_say_so(self) -> None:
        rules = self.rules
        rules.set_bar.choose(self.area_set(self.plus).key)
        self.window._update_sum_rules_spectra()
        rules.run_set()

        def noted() -> list[bool]:
            return ["other values" in row[10] for text in self.result_texts() for row in text[1:]]

        self.assertEqual(noted(), [False] * 9)
        first = self.window.experiment.get(self.plus).stack.data_array
        self.change(self.plus, first.copy(data=1.5 * first.values))
        self.assertEqual(noted(), [True] * 9)
        self.change(self.plus, first.copy())  # Restore from Backup
        self.assertEqual(noted(), [False] * 9)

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

    def test_apply_to_all_on_spectra_in_other_units(self) -> None:
        window = self.window
        folder = window.experiment.create_folder("units").folder_id
        x = np.linspace(-5.0, 5.0, 101)
        ids = [
            window.experiment.add_profile(
                xr.DataArray(2.0 + 0.5 * x, dims=("energy",), coords={"energy": ("energy", x * scale, attrs)}),
                name=name, kind="x", parent_id=folder,
            ).item_id
            for name, scale, attrs in (
                ("a", 1.0, {"units": "eV"}), ("b", 1000.0, {"units": "meV"}), ("c", 1.0, {}), ("d", 1.0, {"units": "nm"})
            )
        ]
        window._show_set_member(ids[0])
        self.assertTrue(self.panel.operations_bar.normalize_in_range("mean", -1.0, 2.0))
        spectrum_set = next(s for s in find_sets(window.experiment) if s.key == f"folder:{folder}")
        operation = self.panel.operations_bar.last_operation
        with patch.object(QMessageBox, "information") as information:
            saved = window.apply_operation_to_set(spectrum_set, operation)
        for item in saved[:3]:
            np.testing.assert_allclose(item.profile.values, (2.0 + 0.5 * x) / 2.25)
        self.assertIn("in nm, the region in eV", information.call_args.args[2])
        said = window.statusBar().currentMessage()
        self.assertIn("by its numbers: c", said)

    def test_apply_to_all_says_what_failed(self) -> None:
        spectrum_set = self.area_set(self.image_id)
        operation = {"kind": "region", "operation": "normalize", "statistic": "max", "region": [200.0, 210.0]}
        with patch.object(QMessageBox, "information") as information:
            saved = self.window.apply_operation_to_set(spectrum_set, operation)
        self.assertEqual(saved, [])
        self.assertIn("on 0 of 3 spectra", information.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
