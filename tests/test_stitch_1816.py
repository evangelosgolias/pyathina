"""Stitch Spectra with holes in the windows, windows that end together, a
detector curve that is only noise, and what the window says of the ticked ones."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import stitch_spectra as st
from pyathina.stitch_window import StitchSource, StitchWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class HolesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.energy = np.arange(121.0)
        self.bright = (self.energy // 15) % 2 == 1
        self.truth = (100.0 + 0.1 * self.energy + np.sin(self.energy / 5.0)) * np.where(self.bright, 2.0, 1.0)

    def stitched(self, first, second, **options) -> st.Stitched:
        return st.stitch([st.Window(self.energy, first, "A"), st.Window(self.energy, second, "B")], **options)

    def test_windows_without_a_common_point_are_not_matched(self) -> None:
        # The bright bands of the one only, the others of the other: half the signal was gone.
        first = np.where(self.bright, np.nan, self.truth)
        second = np.where(self.bright, 2.0 * self.truth, np.nan)
        for match in ("factor", "both", "offset"):
            result = self.stitched(first, second, match=match)
            np.testing.assert_array_equal(result.factors, 1.0)
            self.assertEqual(len(result.parts), 2)
            good, said = st.agreement(result)
            self.assertFalse(good)
            self.assertIn("fewer than 8 points where both windows have values", said[0])
            self.assertNotIn("agree", " ".join(said))

    def test_only_common_points_make_the_factor(self) -> None:
        # Common up to 29, then in bands that only one of them measured.
        late = self.energy >= 30.0
        first = np.where(late & self.bright, np.nan, self.truth)
        second = np.where(late & ~self.bright, np.nan, 2.0 * self.truth)
        result = self.stitched(first, second, fixed=0)
        np.testing.assert_allclose(result.factors, [1.0, 0.5], rtol=2e-3)
        np.testing.assert_allclose(result.values, self.truth, rtol=2e-3)

    def test_points_missing_here_and_there(self) -> None:
        # Also with grids that lie between each other, and with a shift found after.
        def shape(energy):
            return 500.0 + 300.0 * np.exp(-((energy - 5.0) ** 2) / 0.1) + 200.0 * np.exp(-((energy - 6.2) ** 2) / 0.3)

        grid = np.arange(0.0, 10.0, 0.05)
        for seed in range(4):
            random = np.random.default_rng(seed)
            for moved, dead, shifted in ((0.025, 0.0, 0.0), (0.0, 0.3, 0.12), (0.025, 0.3, 0.12), (0.0, 0.4, 0.12)):
                second = grid + moved
                values = [shape(grid), 2.0 * shape(second + shifted)]
                values = [one + random.normal(0.0, 2.0, one.size) for one in values]
                for one in values:
                    one[random.random(one.size) < dead] = np.nan
                if not dead:  # measured in turn: every second point of each
                    values[0][::2], values[1][1::2] = np.nan, np.nan
                windows = [st.Window(grid, values[0], "A"), st.Window(second, values[1], "B")]
                result = st.stitch(windows, fixed=0, correct_shifts=bool(shifted))
                self.assertEqual(len(result.parts), 1)
                self.assertAlmostEqual(result.factors[1], 0.5, delta=0.004)
                self.assertGreaterEqual(result.overlaps[0].difference.size, 8)
                if result.shift_states[1] == "found":
                    self.assertAlmostEqual(result.shifts[1], shifted, delta=0.02)

    def test_one_point_missing_on_a_sharp_line(self) -> None:
        # The line that the other had measured there made the factor 9 % too small.
        energy = np.arange(700.0, 704.0, 0.05)
        for missing in (1, 2):
            factors = []
            for seed in range(40):
                random = np.random.default_rng(seed)
                line = 50.0 + 1000.0 * np.exp(-((energy - 702.0) ** 2) / (2.0 * 0.05**2))
                first, second = random.poisson(line).astype(float), random.poisson(line).astype(float)
                first[40 : 40 + missing] = np.nan
                windows = [st.Window(energy, first, "A"), st.Window(energy, second, "B")]
                result = st.stitch(windows, fixed=0)
                factors.append(result.factors[1])
            self.assertAlmostEqual(float(np.mean(factors)), 1.0, delta=0.03)

    def test_a_window_that_loses_the_next_one_when_it_is_moved(self) -> None:
        # It ended in "min() iterable argument is empty".
        def shape(energy):
            return 500.0 + 400.0 * np.exp(-((energy - 10.0) ** 2) / 0.1)

        random = np.random.default_rng(1)
        windows = []
        for low, high, shifted in ((5.0, 12.0, 0.0), (8.0, 16.0, -0.3), (15.4, 22.0, 0.0)):
            energy = np.arange(low, high, 0.05)
            windows.append(st.Window(energy, shape(energy + shifted) + random.normal(0.0, 3.0, energy.size)))
        result = st.stitch(windows, fixed=0, correct_shifts=True)
        self.assertAlmostEqual(result.shifts[1], -0.3, delta=0.02)
        self.assertEqual(result.parts, [[0, 1], [2]])
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("not matched to each other", " ".join(said))

    def test_a_window_moved_to_a_new_one_does_not_join_it(self) -> None:
        # The last one, 0.25 eV off itself, was then "matched" without a word on its shift.
        def shape(energy):
            return 200.0 + 300.0 * (np.exp(-((energy - 10.0) ** 2) / 0.05) + np.exp(-((energy - 20.0) ** 2) / 0.05))

        random = np.random.default_rng(1)
        windows = []
        for low, high, shifted in ((5.0, 12.0, 0.0), (8.0, 16.0, 0.3), (15.8, 22.0, -0.25)):
            energy = np.arange(low, high, 0.05)
            windows.append(st.Window(energy, shape(energy + shifted) + random.normal(0.0, 2.0, energy.size)))
        result = st.stitch(windows, fixed=0, correct_shifts=True)
        self.assertAlmostEqual(result.shifts[1], 0.3, delta=0.02)
        self.assertEqual(result.parts, [[0, 1], [2]])
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("not matched to each other", " ".join(said))

    def test_many_points_missing_beside_a_sharp_line(self) -> None:
        # Just under a third of them made the curve too stiff for the line: 7 % off.
        energy = np.arange(700.0, 704.0, 0.05)
        line = 50.0 + 1000.0 * np.exp(-((energy - 702.0) ** 2) / (2.0 * 0.1**2))
        away = np.flatnonzero(np.abs(energy - 702.0) > 0.35)[::2]
        for missing in (0, 24, 25, 26, 27, 28):
            factors = []
            for seed in range(20):
                random = np.random.default_rng(seed)
                first, second = random.poisson(line).astype(float), random.poisson(line).astype(float)
                first[away[:missing]] = np.nan
                windows = [st.Window(energy, first, "A"), st.Window(energy, second, "B")]
                factors.append(st.stitch(windows, fixed=0).factors[1])
            self.assertAlmostEqual(float(np.mean(factors)), 1.0, delta=0.025, msg=str(missing))

    def test_windows_that_touch(self) -> None:
        windows = [st.Window(np.arange(low, low + 20.0), 100.0 + np.arange(20.0)) for low in (0.0, 20.0)]
        result = st.stitch(windows)
        self.assertEqual(result.gaps, [])
        self.assertEqual(
            st.agreement(result), (False, ["The parts at 0.0–19.0 and 20.0–39.0 eV are not matched to each other."])
        )

    def test_a_gap_in_all_windows_is_told(self) -> None:
        hole = (self.energy >= 50.0) & (self.energy <= 70.0)
        first, second = np.where(hole, np.nan, self.truth), np.where(hole, np.nan, 2.0 * self.truth)
        result = self.stitched(first, second)
        self.assertEqual(result.gaps, [(49.0, 71.0)])
        self.assertEqual(int(np.isnan(result.values).sum()), 21)
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("Nothing was measured from 49.00 to 71.00 eV", " ".join(said))
        for one_only in (self.stitched(first, 2.0 * self.truth), self.stitched(self.truth, second)):
            self.assertEqual(one_only.gaps, [])
            self.assertTrue(st.agreement(one_only)[0])

    def test_many_gaps_make_one_sentence(self) -> None:
        values = self.truth.copy()
        values[10::20] = np.nan
        result = self.stitched(values, 2.0 * values)
        self.assertEqual(len(result.gaps), 6)
        said = " ".join(st.agreement(result)[1])
        self.assertIn("from 9.00 to 11.00 eV and from 29.00 to 31.00 eV and at 4 more places", said)


class MiddleTests(unittest.TestCase):
    @staticmethod
    def window(low: float, high: float, added: float) -> st.Window:
        energy = np.arange(low, high + 0.5)
        return st.Window(energy, energy + added)

    def used(self, *ranges, order=None) -> list[int]:
        """Which window each energy is taken from."""
        order = list(range(len(ranges))) if order is None else order
        windows = [self.window(*ranges[k], 100.0 * (k + 1)) for k in order]
        result = st.stitch(windows, match="nothing", join="middle")
        return np.round((result.values - result.energy) / 100.0).astype(int).tolist()

    def test_windows_that_begin_or_end_together(self) -> None:
        for order in ([0, 1], [1, 0]):
            for end in (19, 20, 21):  # the overlap is from 6 to 19 or 20
                middle = 13 if end > 19 else 12
                used = self.used((0, 20), (6, end), order=order)
                self.assertEqual(used[:end], [1] * (middle + 1) + [2] * (end - middle - 1))
            self.assertEqual(self.used((0, 14), (0, 20), order=order), [1] * 8 + [2] * 13)

    def test_one_inside_another_and_three_in_a_row(self) -> None:
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            self.assertEqual(self.used((0, 30), (10, 14), (24, 40), order=order), [1] * 28 + [3] * 13)
            self.assertEqual(self.used((0, 10), (6, 20), (16, 30), order=order), [1] * 9 + [2] * 10 + [3] * 12)


class SensitivityTests(unittest.TestCase):
    @staticmethod
    def windows(seed: int, step: float, uneven: float = 0.0) -> list[st.Window]:
        noise, place, windows = np.random.default_rng(seed), np.linspace(-1.0, 1.0, 201), []
        for index in range(3):
            energy = 3.0 * place + index * step
            values = (100.0 + 20.0 * np.exp(-energy**2)) * (1.0 - uneven * place**2)
            windows.append(st.Window(energy, values + noise.normal(0.0, 1.0, place.size), str(index), place))
        return windows

    def test_an_even_detector_is_not_called_uneven(self) -> None:
        # Moved by a third of a pixel, the noise made a sensitivity from 0.86 to 1.53.
        # (And at nearly the same place it came out as any number.)
        for step in (0.0, 0.0003, 0.001, 0.005, 0.5):
            for seed in range(8):
                self.assertIsNone(st.stitch(self.windows(seed, step)).uneven)

    def test_a_correction_that_may_be_noise_is_told(self) -> None:
        result = st.stitch(self.windows(1, 0.005), correct_sensitivity=True)
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("cannot be told from the noise", " ".join(said))
        self.assertTrue(st.agreement(st.stitch(self.windows(1, 0.5), correct_sensitivity=True))[0])

    def test_an_uneven_detector_is_still_told(self) -> None:
        for seed in range(6):
            windows = self.windows(seed, 0.5, uneven=0.08)
            low, high = st.stitch(windows).uneven
            self.assertAlmostEqual(high - low, 0.08, delta=0.025)
            corrected = st.stitch(windows, correct_sensitivity=True)
            self.assertIsNone(corrected.unsure)
            self.assertTrue(st.agreement(corrected)[0])


class StitchedInTheWindowTests(MainWindowTestCase):
    def opened(self, source) -> tuple[StitchWindow, list]:
        saved: list = []

        def save(_source, result, record) -> str:
            saved.append((result, record))
            return "saved"

        window = StitchWindow(source, save)
        self.addCleanup(dispose, window)
        window.show()
        return window, saved

    def test_a_value_that_became_a_gap_is_not_saved(self) -> None:
        # The same numbers, but the missing one has an energy of its own now.
        energy = np.arange(700.0, 711.0)
        values = 14.0 + energy
        values[1] = np.nan
        beside = np.r_[energy[0], 702.0, energy[2:]]
        second = st.Window(np.arange(705.0, 716.0), 14.0 + np.arange(705.0, 716.0), "B")
        at = [beside]
        window, saved = self.opened(
            lambda: StitchSource("two", [st.Window(at[0], values, "A"), second], "Kinetic Energy (eV)")
        )
        self.assertEqual(float(window.result.values[1]), 715.0)
        at[0] = energy
        window.btn_save.click()
        self.assertEqual(saved, [])
        self.assertTrue(np.isnan(window.result.values[1]))
        window.btn_save.click()
        self.assertTrue(np.isnan(saved[0][0].values[1]))

    def test_spectra_in_other_units_are_told(self) -> None:
        energy = np.arange(700.0, 713.0, 0.1)
        ids = []
        for name, part, unit in (("A", energy[:60], "pA"), ("B", energy[40:100], "pA"), ("C", energy[80:], "nA")):
            curve = xr.DataArray(
                100.0 + 50.0 * np.exp(-((part - 706.0) ** 2) / 4.0), dims=("x",),
                coords={"x": ("x", part, {"long_name": "Photon energy", "units": "eV"})}, attrs={"units": unit},
            )
            ids.append(self.window.experiment.add_profile(curve, name=name, kind="profile").item_id)
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
            self.window.open_stitch_spectra()
        window = self.window.stitch_windows[-1]
        said = "The spectra have different units (pA, nA): their values are not converted."
        self.assertIn(said, window.lbl_agreement.text())
        window.table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertNotIn("units", window.lbl_agreement.text())
        window.table.item(2, 0).setCheckState(Qt.CheckState.Checked)
        for unit in ("pA", "", "a.u."):
            self.window.experiment.get(ids[2]).profile.attrs["units"] = unit
            window.refresh()
            self.assertNotIn("units", window.lbl_agreement.text())

    def test_the_photon_energies_are_those_of_the_ticked_spectra(self) -> None:
        energy = np.arange(60.0)
        values = 100.0 + 50.0 * np.exp(-((energy - 30.0) ** 2) / 20.0)
        windows = [st.Window(energy, factor * values, name) for factor, name in ((1.0, "A"), (2.0, "B"), (3.0, "C"))]
        window, saved = self.opened(
            lambda: StitchSource("three", windows, "Kinetic Energy (eV)", photon=[1000.0, 1000.0, 1001.0])
        )
        said = "The spectra have different photon energies"
        self.assertIn(said, window.lbl_agreement.text())
        window.btn_save.click()
        window.table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertNotIn(said, window.lbl_agreement.text())
        window.btn_save.click()
        for (_result, record), warned in zip(saved, (True, False), strict=True):
            self.assertEqual(said in " ".join(record["remarks"]), warned)
            self.assertEqual(record["without_a_warning"], not warned)


if __name__ == "__main__":
    unittest.main()
