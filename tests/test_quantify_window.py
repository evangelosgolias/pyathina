"""The Quantify window of Peak fitting: one row per fitted line of every open
or saved fit, σ from athina's XPS table (each fit's photon energy, else the
one typed), typed σ and ÷ I₀, lines left out, the element totals, Copy and
Export; and the main window giving it the fits."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import scipy.optimize
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import peak_fit as pf
from pyathina import quantify as qn
from pyathina.app_peak_fit import saved_fit_record
from pyathina.models import ImageStack
from pyathina.quantify_window import (
    AMOUNT,
    AREA,
    FACTOR,
    FIT,
    LINE,
    NO_FITS,
    PERCENT,
    SIGMA,
    FitEntry,
    QuantifyWindow,
)
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def component(name: str, position: float, height: float, *, doublet=None) -> pf.Component:
    item = pf.Component(name=name, shape="gaussian")
    item.position.value = position
    item.height.value = height
    item.fwhm_g.value = 1.2
    if doublet is not None:
        item.doublet = True
        item.partner, item.splitting.value, item.ratio.value = doublet
    return item


def model_of(*components) -> pf.FitModel:
    model = pf.FitModel(components=list(components), background="none")
    model.fit_range = (200.0, 760.0)
    return model


def entries() -> list[FitEntry]:
    return [
        FitEntry("fe", "Fe 2p", model_of(component("Fe 2p3/2", 707.0, 100.0, doublet=("Fe 2p1/2", 13.1, 0.5))), 900.0),
        FitEntry("o", "O 1s", model_of(component("O 1s (lattice)", 530.0, 60.0), component("O 1s (OH)", 531.5, 15.0))),
        FitEntry("c", "C 1s", model_of(component("C 1s", 285.0, 20.0)), 900.0),
    ]


def expected(fits: list[FitEntry], *, photon_energy: float, source: str = "yeh_lindau") -> qn.Quantification:
    populations = []
    for entry in fits:
        populations.extend(
            qn.populations_from_model(entry.model, entry.name, photon_energy=entry.photon_energy)
        )
    return qn.atomic_percent(populations, source=source, photon_energy=photon_energy)


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("quantify")
        self.fits = entries()
        self.window = QuantifyWindow(lambda: self.fits)
        self.addCleanup(dispose, self.window)
        self.window.set_source("yeh_lindau")
        self.window.spin_hv.setValue(1000.0)
        self.window.refresh_fits()

    def tearDown(self) -> None:
        app_settings().remove("quantify")

    def cell(self, row: int, column: int) -> str:
        return self.window.table.item(row, column).text()

    def test_rows_and_atomic_percent_as_the_engine_gives_them(self) -> None:
        table = self.window.table
        self.assertEqual(table.rowCount(), 4)
        self.assertEqual(table.horizontalHeaderItem(SIGMA).text(), "σ (Mb)")
        self.assertEqual((self.cell(0, FIT), self.cell(0, LINE)), ("Fe 2p", "Fe 2p3/2 + 2p1/2"))
        self.assertEqual(self.cell(2, LINE), "O 1s (OH)")
        truth = expected(self.fits, photon_energy=1000.0)
        for index, row in enumerate(truth.rows):
            self.assertEqual(self.cell(index, PERCENT), f"{row.percent:.1f}")
        self.assertEqual(self.window.quantification.elements, truth.elements)
        self.assertAlmostEqual(sum(truth.elements.values()), 100.0)
        # Fe and C have their own 900 eV; O takes the field's 1000 eV.
        self.assertAlmostEqual(
            self.window.quantification.rows[0].sigma,
            qn.table_sigma("Fe", ("2p3/2", "2p1/2"), source="yeh_lindau", photon_energy=900.0),
        )
        self.assertAlmostEqual(
            self.window.quantification.rows[1].sigma,
            qn.table_sigma("O", ("1s",), source="yeh_lindau", photon_energy=1000.0),
        )
        totals = self.window.lbl_totals.text()
        self.assertIn("<b>Fe</b>", totals)
        self.assertLess(totals.index("<b>O</b>"), totals.index("<b>C</b>"))  # largest first
        self.assertTrue(self.window.lbl_warnings.isHidden())
        # Another photon energy changes O's σ only, and is remembered.
        self.window.spin_hv.setValue(600.0)
        self.assertEqual(self.window.quantification.elements, expected(self.fits, photon_energy=600.0).elements)
        self.assertEqual(float(app_settings().value("quantify/photon_energy")), 600.0)

    def test_typed_sigma_and_factor_and_lines_left_out(self) -> None:
        table = self.window.table
        table.item(3, SIGMA).setText("0,5")  # C 1s, typed with a decimal comma
        self.app.processEvents()
        self.assertEqual(self.window.quantification.rows[3].sigma, 0.5)
        self.assertTrue(table.item(3, SIGMA).font().bold())
        area = self.window.quantification.rows[3].population.area
        self.assertAlmostEqual(self.window.quantification.rows[3].amount, area / 0.5)
        table.item(3, SIGMA).setText("")  # the table's again
        self.app.processEvents()
        self.assertNotEqual(self.window.quantification.rows[3].sigma, 0.5)
        self.assertFalse(table.item(3, SIGMA).font().bold())
        # ÷ I₀ divides every line of that spectrum.
        before = [row.amount for row in self.window.quantification.rows]
        table.item(1, FACTOR).setText("4")
        self.app.processEvents()
        rows = self.window.quantification.rows
        self.assertAlmostEqual(rows[1].amount, before[1] / 4)
        self.assertAlmostEqual(rows[2].amount, before[2] / 4)
        self.assertAlmostEqual(rows[0].amount, before[0])
        self.assertEqual(self.cell(2, FACTOR), "4")
        # Untick a line: it is not counted.
        table.item(2, LINE).setCheckState(Qt.CheckState.Unchecked)
        self.app.processEvents()
        rows = self.window.quantification.rows
        self.assertIsNone(rows[2].percent)
        self.assertEqual(self.cell(2, PERCENT), "—")
        self.assertAlmostEqual(sum(row.percent for row in rows if row.percent is not None), 100.0)
        self.assertEqual(table.item(2, LINE).checkState(), Qt.CheckState.Unchecked)
        # A fit that goes takes its typed values with it.
        self.fits = self.fits[:1] + self.fits[2:]
        self.window.refresh_fits()
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual(self.window._factors, {})
        self.assertEqual(self.window._left_out, set())

    def test_a_large_number_can_be_changed_in_its_cell(self) -> None:
        # The cell showed 12000 as 12,000; changed to 12,500 it was 12.5
        # (2026-12-13), as a comma is the decimal point there.
        table = self.window.table
        table.item(3, FACTOR).setText("12000")
        table.item(0, SIGMA).setText("2500.4")
        self.app.processEvents()
        self.assertEqual((self.cell(3, FACTOR), self.cell(0, SIGMA)), ("12000", "2500"))
        table.item(3, FACTOR).setText(self.cell(3, FACTOR).replace("0", "5", 1))
        self.app.processEvents()
        self.assertEqual(self.window.quantification.rows[3].population.factor, 12500.0)

    def test_typed_values_go_along_with_a_fit(self) -> None:
        # Closing a fit's window dropped what was typed for it, though the
        # fit saved from it was listed on (2026-12-13).
        def entry(key: str, fit_id: str) -> FitEntry:
            fit = entries_by_id[fit_id]
            return FitEntry(key, key, fit.model, fit.photon_energy, fit_id)

        entries_by_id = {"A": self.fits[0], "B": self.fits[2]}
        iron, carbon = (fit.model.components[0].uid for fit in entries_by_id.values())
        self.fits = [entry("window A", "A"), entry("window B", "B")]
        self.window.refresh_fits()
        self.window.set_sigma("window A", iron, 0.5)
        self.window.set_factor("window A", 3.0)
        self.window.set_included("window B", carbon, False)

        def typed() -> list:
            return [
                (row.population.source, row.population.sigma, row.population.factor, row.population.include)
                for row in self.window.quantification.rows
            ]

        # The window of A closed: two fits saved from it take its place.
        self.fits = [entry("window B", "B"), entry("saved 1", "A"), entry("saved 2", "A")]
        self.window.refresh_fits()
        self.assertEqual(
            typed(),
            [("window B", None, 1.0, False), ("saved 1", 0.5, 3.0, True), ("saved 2", 0.5, 3.0, True)],
        )
        # ... each with its own from then on.
        self.window.set_factor("saved 1", None)
        self.assertEqual([row[2] for row in typed()], [1.0, 1.0, 3.0])
        # A window that shows the fit again, and a fit that is gone.
        self.fits = [entry("window C", "A")]
        self.window.refresh_fits()
        self.assertEqual(typed(), [("window C", 0.5, 3.0, True)])
        self.fits = [entry("window B", "B")]
        self.window.refresh_fits()
        self.assertEqual(typed(), [("window B", None, 1.0, True)])

    def test_two_lines_of_one_name_are_two_rows(self) -> None:
        # Two chemical states both called Fe 2p3/2 (Add element line twice).
        self.fits = [
            FitEntry("fe", "Fe 2p", model_of(
                component("Fe 2p3/2", 707.0, 100.0), component("Fe 2p3/2", 710.0, 40.0),
            ), 900.0),
            FitEntry("c", "C 1s", model_of(component("C 1s", 285.0, 20.0)), 900.0),
        ]
        self.window.refresh_fits()
        table = self.window.table
        self.assertEqual(table.rowCount(), 3)
        table.item(1, LINE).setCheckState(Qt.CheckState.Unchecked)
        self.app.processEvents()
        rows = self.window.quantification.rows
        self.assertTrue(rows[0].population.include)
        self.assertFalse(rows[1].population.include)
        self.assertIsNotNone(rows[0].percent)
        table.item(0, SIGMA).setText("2")
        self.app.processEvents()
        rows = self.window.quantification.rows
        self.assertEqual(rows[0].sigma, 2.0)
        self.assertNotEqual(rows[1].sigma, 2.0)

    def test_al_ka_factors(self) -> None:
        self.window.set_source("al_ka")
        self.assertFalse(self.window.spin_hv.isEnabled())
        self.assertEqual(self.window.table.horizontalHeaderItem(SIGMA).text(), "σ (C 1s = 1)")
        self.assertEqual(
            self.window.quantification.elements,
            expected(self.fits, photon_energy=1000.0, source="al_ka").elements,
        )
        self.assertEqual(app_settings().value("quantify/source"), "al_ka")

    def test_a_line_without_sigma_is_pointed_out(self) -> None:
        self.fits.append(FitEntry("s", "satellite", model_of(component("satellite", 715.0, 5.0))))
        self.window.refresh_fits()
        self.assertEqual(self.cell(4, SIGMA), "—")
        self.assertEqual(self.cell(4, AMOUNT), "—")
        self.assertFalse(self.window.lbl_warnings.isHidden())
        self.assertIn("satellite", self.window.lbl_warnings.text())

    def test_numbers_from_1000_on(self) -> None:
        # Copied as 18,519, an area was 18.519 in a Swedish spreadsheet, and
        # ÷ I₀ typed as 1.234,5 was 1.2345.
        self.fits = [FitEntry("fe", "Fe 2p", model_of(component("Fe 2p3/2", 707.0, 14500.0)), 900.0)]
        self.window.refresh_fits()
        area = self.window.quantification.rows[0].population.area
        self.assertEqual(self.cell(0, AREA), f"{area:,.0f}")
        self.window.copy_table()
        self.assertEqual(QApplication.clipboard().text().splitlines()[1].split("\t")[2], f"{area:.0f}")
        table = self.window.table
        self.window.show()
        self.window.activateWindow()
        table.setFocus()
        self.app.processEvents()
        table.setCurrentCell(0, AREA)
        QApplication.clipboard().clear()
        QTest.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(QApplication.clipboard().text(), f"{area:.0f}")
        for text, factor in (("1.234,5", 1234.5), ("1,234.5", 1234.5), ("1,5", 1.5), ("1.234.567", 1.0)):
            table.item(0, FACTOR).setText(text)
            self.app.processEvents()
            self.assertEqual(self.window.quantification.rows[0].population.factor, factor, text)

    def test_copy_and_export(self) -> None:
        self.window.copy_table()
        lines = QApplication.clipboard().text().splitlines()
        self.assertEqual(lines[0].split("\t"), ["Fit", "Line", "Area", "σ (Mb)", "÷ I₀", "Area / σ", "At %"])
        self.assertEqual(lines[1].split("\t")[:2], ["Fe 2p", "Fe 2p3/2 + 2p1/2"])
        self.assertIn("Element\tAt %", lines)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "atomic.csv"
            self.window.export_csv(path)
            text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Atomic % from the peak areas; cross sections: Yeh–Lindau"))
        rows = list(csv.reader(text.splitlines()[1:]))
        self.assertAlmostEqual(float(rows[1][6]), self.window.quantification.rows[0].percent, places=10)
        elements = {row[0]: float(row[1]) for row in rows[rows.index(["Element", "At %"]) + 1:]}
        for element, percent in self.window.quantification.elements.items():
            self.assertAlmostEqual(elements[element], percent, places=10)

    def test_no_fits(self) -> None:
        window = QuantifyWindow(lambda: [])
        self.addCleanup(dispose, window)
        window.refresh_fits()
        self.assertEqual(window.table.rowCount(), 0)
        self.assertEqual(window.lbl_totals.text(), NO_FITS)


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("quantify",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        if self.window.quantify_window is not None:
            self.window.quantify_window.close()
        super().tearDown()

    def au4f_profile(self):
        x = np.linspace(80.0, 92.0, 241)
        truth = pf.FitModel(background="shirley", binding_energy=True, fit_range=(80.0, 92.0))
        truth.components.append(
            pf.Component(
                name="Au 4f7/2", shape="voigt",
                position=pf.Parameter(84.0), height=pf.Parameter(1000.0),
                fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.3),
                doublet=True, partner="Au 4f5/2",
                splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True),
            )
        )
        truth.offset.value = 100.0
        truth.shirley.value = 0.08
        y = pf.evaluate(truth, x).total
        energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        wave = xr.DataArray(
            y, dims=("energy",), coords={"energy": energy}, name="Au4f",
            attrs={"Photon Energy": 900.0},
        )
        return self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")

    def test_the_fits_of_xas_spectra_are_not_counted(self) -> None:
        # The area of a white line was divided by a photoionisation cross
        # section: a line of XPS and one of XAS shared the 100 %.
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        fit_window.run_fit()
        self.window.open_quantify()
        quantify = self.window.quantify_window
        self.assertEqual(quantify.table.rowCount(), 1)
        fit_window.set_axis_mode("xas")  # at once, not only with the next fit
        self.assertEqual((quantify.fits, quantify.lbl_totals.text()), ([], NO_FITS))
        fit_window.set_axis_mode("binding")
        self.assertEqual(quantify.table.rowCount(), 1)
        fit_window.set_axis_mode("xas")
        fit_window.run_fit()
        self.assertEqual((quantify.fits, quantify.lbl_totals.text()), ([], NO_FITS))
        fit_window.save_fit()
        fit_window.close()
        self.app.processEvents()
        self.assertEqual(quantify.fits, [])  # the saved one, by its record
        saved, = (i for i in self.window.experiment.items() if saved_fit_record(i) is not None)
        record = saved_fit_record(saved)
        self.assertEqual(record.pop("axis"), "xas")
        # A record made before the axis was in it: by the name of the axis.
        for name, count in (("Binding energy", 1), ("Photon energy", 0), ("Kinetic energy", 1)):
            with self.subTest(name=name), mock.patch.object(
                self.window, "_profile_axis_label", return_value=f"{name} (eV)"
            ), mock.patch("pyathina.app_peak_fit.saved_fit_record", side_effect=lambda i: record if i is saved else None):
                self.assertEqual(len(self.window._quantify_fits()), count)

    def test_open_and_saved_fits_are_listed_once(self) -> None:
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        self.assertEqual(fit_window.photon_energy, 900.0)  # from the profile's metadata
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        fit_window.btn_quantify.click()
        quantify = self.window.quantify_window
        self.assertTrue(quantify.isVisible())
        self.assertEqual(quantify.table.rowCount(), 0)  # not fitted yet
        self.assertEqual(quantify.lbl_totals.text(), NO_FITS)
        fit_window.run_fit()  # the window follows the fit
        self.assertEqual(quantify.table.rowCount(), 1)
        self.assertEqual(quantify.table.item(0, FIT).text(), fit_window.source_name)
        self.assertEqual(quantify.table.item(0, LINE).text(), "Au 4f7/2 + 4f5/2")
        self.assertEqual(quantify.fits[0].photon_energy, 900.0)
        self.assertEqual(quantify.quantification.elements, {"Au": 100.0})
        area = quantify.quantification.rows[0].population.area
        # Saved: still one fit, the open window's.
        fit_window.save_fit()
        self.assertEqual(len(quantify.fits), 1)
        self.assertEqual(quantify.fits[0].key, f"window:{fit_window.fit_key()}")
        saved = [i for i in self.window.experiment.items() if saved_fit_record(i) is not None]
        self.assertEqual([i.name for i in saved], ["Au4f_fit"])  # not its background or lines
        self.assertEqual(saved_fit_record(saved[0])["photon_energy"], 900.0)
        # Closed: the saved fit takes its place.
        fit_window.close()
        self.app.processEvents()
        self.assertEqual([entry.name for entry in quantify.fits], ["Au4f_fit"])
        self.assertEqual(quantify.fits[0].photon_energy, 900.0)
        self.assertAlmostEqual(quantify.quantification.rows[0].population.area, area)
        # Removing the saved fit empties the list.
        self.window._remove_items_now([saved[0]])
        self.window._refresh_browser()
        self.assertEqual(quantify.fits, [])

    def test_a_fit_that_did_not_converge_is_pointed_out_also_when_it_is_saved(self) -> None:
        # Only its own window said so: once that was closed, atomic % of an
        # area far off stood there without a word (2026-12-26).
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        self.window.open_quantify()
        quantify = self.window.quantify_window

        whole = scipy.optimize.least_squares

        def stopped(*args, **kwargs):
            return whole(*args, **{**kwargs, "max_nfev": 1})

        with mock.patch("scipy.optimize.least_squares", stopped):
            fit_window.run_fit()
        self.assertFalse(fit_window.result.success)
        self.assertFalse(quantify.lbl_warnings.isHidden())
        self.assertIn(f"The fit {fit_window.source_name} did not converge", quantify.lbl_warnings.text())
        fit_window.save_fit()
        fit_window.close()
        self.app.processEvents()
        self.assertEqual([entry.name for entry in quantify.fits], ["Au4f_fit"])
        self.assertIn("The fit Au4f_fit did not converge", quantify.lbl_warnings.text())
        # A line that is not counted needs no word; a record that does not say
        # whether its fit converged gives none.
        quantify.table.item(0, LINE).setCheckState(Qt.CheckState.Unchecked)
        self.app.processEvents()
        self.assertTrue(quantify.lbl_warnings.isHidden())
        quantify.table.item(0, LINE).setCheckState(Qt.CheckState.Checked)
        self.app.processEvents()
        self.assertFalse(quantify.lbl_warnings.isHidden())
        saved = next(i for i in self.window.experiment.items() if saved_fit_record(i) is not None)
        saved_fit_record(saved)["statistics"] = None
        quantify.refresh_fits()
        self.assertTrue(quantify.lbl_warnings.isHidden())

    def test_a_saved_fit_run_again_is_listed_once(self) -> None:
        # It was counted twice: its element's share was too high (2026-12-13).
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        fit_window.run_fit()
        self.window.open_quantify()
        quantify = self.window.quantify_window
        fit_window.save_fit()
        fit_window.range_region.setRegion((82.0, 90.0))
        fit_window.run_fit()
        quantify.refresh_fits()
        self.assertEqual([entry.name for entry in quantify.fits], [fit_window.source_name])
        quantify.set_factor(quantify.fits[0].key, 2.0)
        # Without the id, as in experiments saved before: by its model.
        saved, = (i for i in self.window.experiment.items() if saved_fit_record(i) is not None)
        saved_fit_record(saved).pop("fit_id")
        quantify.refresh_fits()
        self.assertEqual(len(quantify.fits), 2)
        fit_window.save_fit()
        saved_fit_record(
            next(i for i in self.window.experiment.items()
                 if saved_fit_record(i) is not None and i is not saved)
        ).pop("fit_id")
        quantify.refresh_fits()
        self.assertEqual(len(quantify.fits), 2)

    def test_a_fit_saved_twice_counts_once_when_its_window_is_closed(self) -> None:
        # Fitted again with another background and saved again, gold counted
        # twice as soon as the fit's window was closed (2026-12-22).
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        fit_window.run_fit()
        fit_window.save_fit()
        fit_window.model.background = "linear"
        fit_window.run_fit()
        fit_window.save_fit()
        self.window.open_quantify()
        quantify = self.window.quantify_window
        amount = quantify.quantification.rows[0].amount
        fit_window.close()
        self.app.processEvents()
        # The one saved last, as the window had it.
        self.assertEqual([entry.name for entry in quantify.fits], ["Au4f_fit_0"])
        self.assertAlmostEqual(quantify.quantification.rows[0].amount, amount)
        self.assertEqual(quantify.quantification.warnings, [])
        # That one removed: the fit saved before it.
        last = next(i for i in self.window.experiment.items() if i.name == "Au4f_fit_0")
        self.window._remove_items_now([last])
        self.window._refresh_browser()
        self.assertEqual([entry.name for entry in quantify.fits], ["Au4f_fit"])

    def test_typed_values_stay_when_the_window_of_a_fit_is_closed(self) -> None:
        item = self.au4f_profile()
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        fit_window.run_fit()
        self.window.open_quantify()
        quantify = self.window.quantify_window
        quantify.set_factor(quantify.fits[0].key, 2.0)
        quantify.set_sigma(quantify.fits[0].key, fit_window.model.components[0].uid, 0.5)
        fit_window.save_fit()
        fit_window.close()
        self.app.processEvents()
        self.assertEqual([entry.name for entry in quantify.fits], ["Au4f_fit"])
        population = quantify.quantification.rows[0].population
        self.assertEqual((population.factor, population.sigma), (2.0, 0.5))

    def test_photon_energy_from_the_xps_scale_or_the_source_image(self) -> None:
        self.assertEqual(
            self.window._photon_energy_in({"parameters": {"xps_scale": {"photon_energy": 650.0}}}),
            650.0,
        )
        stack = ImageStack(np.zeros((1, 4, 4), dtype=np.float32), name="image")
        stack.data_array.attrs["hv"] = 400.0
        item_id = self.window.add_stack_to_experiment(stack)
        self.assertEqual(self.window._photon_energy_in({"source": {"item_id": item_id}}), 400.0)
        self.assertIsNone(self.window._photon_energy_in({"source": {"item_id": "gone"}}))
        self.assertEqual(self.window._photon_energy_in(None, {"photon_energy": 120.0}), 120.0)
        self.assertIsNone(self.window._photon_energy_in(None, {"photon_energy": 0.0}))

    def test_the_command(self) -> None:
        command = self.window._commands["quantify"]
        self.assertTrue(command.is_enabled())
        command.callback()
        self.assertTrue(self.window.quantify_window.isVisible())
        self.assertEqual(self.window.quantify_window.lbl_totals.text(), NO_FITS)


if __name__ == "__main__":
    unittest.main()
