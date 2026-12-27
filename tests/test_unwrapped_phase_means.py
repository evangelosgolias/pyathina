"""An unwrapped phase goes on beyond one turn: its means are ordinary ones.
Binning, Average stack and the filters took every dataset in degrees or
radians for directions and folded a ramp of several turns back into a
sawtooth (hunt of 19 Dec)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyathina import complex_data
from pyathina.analysis import area_statistic
from pyathina.experiment import Experiment
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, angle_period, average_stack, bin_stack
from pyathina.io import load_stack_auto
from pyathina.models import ImageStack
from pyathina.region_operations import region_statistics
from pyathina.tiff_export import export_image_item_tiff


def stack_of(values, units: str) -> ImageStack:
    stack = ImageStack(np.asarray(values, dtype=np.float64), name="phase")
    stack.data_array.attrs["units"] = units
    return stack


class UnwrappedPhaseTests(unittest.TestCase):
    def test_beyond_one_turn_is_no_map_of_directions(self) -> None:
        ramp = np.linspace(0.0, 22.7, 4 * 6 * 8).reshape(4, 6, 8)  # 3.6 turns
        self.assertIsNone(angle_period(stack_of(ramp, "rad")))
        self.assertIsNone(angle_period(stack_of(np.degrees(ramp), "deg")))
        np.testing.assert_allclose(average_stack(stack_of(ramp, "rad")).data[0], ramp.mean(axis=0))

    def test_within_one_turn_it_stays_circular(self) -> None:
        for values, units, period in (
            (np.full((2, 3, 3), 3.0), "rad", 2.0 * np.pi),
            (np.linspace(-179.0, 179.0, 18).reshape(2, 3, 3), "deg", 360.0),
            (np.linspace(0.0, 359.0, 18).reshape(2, 3, 3), "deg", 360.0),
        ):
            self.assertAlmostEqual(angle_period(stack_of(values, units)), period)
        opposite = np.zeros((2, 2, 2))
        opposite[0], opposite[1] = 179.0, -179.0
        np.testing.assert_allclose(np.abs(average_stack(stack_of(opposite, "deg")).data), 180.0)

    def test_an_extracted_unwrapped_phase_within_one_turn_is_an_amount(self) -> None:
        # A slope from 0.3 up to 5.9 rad: within one turn, but no directions.
        # The mean of the image is 2.52 rad; as directions the two levels
        # are 0.68 rad apart, and the mean came out at 0.06 rad.
        column = np.indices((16, 24))[1]
        true = np.where(column < 12, 0.3, 0.3 + 5.6 * np.clip((column - 11) / 6.0, 0.0, 1.0))
        psi = ImageStack(np.stack([np.exp(1j * true)] * 2), name="psi")
        flat = complex_data.extract_stack(psi, "phase", unwrap=True)
        # (Unwrapping leaves whole turns open: which one depends on the computer.)
        true = true + 2.0 * np.pi * np.round((flat.data[0, 0, 0] - true[0, 0]) / (2.0 * np.pi))
        np.testing.assert_allclose(flat.data, np.stack([true] * 2), atol=1e-9)
        period = angle_period(flat)
        self.assertIsNone(period)
        stats = region_statistics(flat, (-0.5, -0.5, 24.0, 16.0), 0)
        self.assertAlmostEqual(stats["avg"], float(true.mean()))
        self.assertNotIn("angles", stats)
        np.testing.assert_allclose(area_statistic(flat.data.reshape(2, -1), period=period), true.mean())
        np.testing.assert_allclose(average_stack(flat).data[0], true, atol=1e-9)
        # The phase as it was measured is one of directions.
        wrapped = complex_data.extract_stack(psi, "phase")
        self.assertAlmostEqual(angle_period(wrapped), 2.0 * np.pi)
        self.assertAlmostEqual(angle_period(complex_data.extract_stack(psi, "phase", degrees=True)), 360.0)
        # The same of the phase the window of complex data shows.
        self.assertIsNone(angle_period(complex_data.part_stack(psi, "phase", unwrap=True)))
        self.assertAlmostEqual(angle_period(complex_data.part_stack(psi, "phase")), 2.0 * np.pi)

    def test_a_tiff_of_the_unwrapped_phase_shown_is_an_amount(self) -> None:
        # Opened again it was a map of directions: the mean came out at 6.25
        # rad in place of 3.04.
        true = 0.3 + 5.6 / (1.0 + np.exp(-(np.arange(48) - 24) / 3.0)) * np.ones((1, 12, 1))
        item = Experiment().add_stack(ImageStack(np.exp(1j * true), name="psi"), name="psi")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "psi.tif"
            for part, period in (
                (complex_data.ShownPart("phase", unwrap=True), None),
                (complex_data.ShownPart("phase"), 2.0 * np.pi),
            ):
                export_image_item_tiff(item, path, part=part)
                back = load_stack_auto(path)
                self.assertEqual(back.data_array.attrs["units"], "rad")
                self.assertEqual(angle_period(back), period)
                if period is None:
                    mean = bin_stack(back, (1, 12, 48), source_name="psi").data
                    np.testing.assert_allclose(mean, back.data.mean(), rtol=1e-6)

    def test_a_phase_wrapped_again_in_the_console_is_one_of_directions(self) -> None:
        # Its record still said unwrapped: 3.1 and -3.1 rad averaged to 0.
        def after(*lines) -> float | None:
            true = np.linspace(-2.0, 3.5, 24) * np.ones((2, 16, 1))
            flat = complex_data.extract_stack(ImageStack(np.exp(1j * true), name="psi"), "phase", unwrap=True)
            flat.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                {"operation": "console", "parameters": {"command": "psi = psi * np.exp(1j)"}},
                {"operation": "extract_complex_part"},
                *({"operation": "console", "parameters": {"command": line}} for line in lines),
            ]
            return angle_period(flat)

        for line in (
            "p = (p + np.pi) % (2 * np.pi) - np.pi", "p = np.arctan2(np.sin(p), np.cos(p))", "p[p > 3.14] -= 2 * np.pi",
            "p = mod(p, 2 * pi)", "p = p - 2 * np.pi * np.round(p / (2 * np.pi))", "p = np.where(p > 3, p - 6.28, p)",
        ):
            with self.subTest(line):
                self.assertAlmostEqual(after("p = p * 1", line), 2.0 * np.pi)
        for line in ("p = p * 0.5", "p -= np.mean(p)", "p = p - ramp", "Smooth 3, p", "p = Bin(p, 2)"):
            with self.subTest(line):
                self.assertIsNone(after(line))

    def test_directions_kept_in_another_window_stay_directions(self) -> None:
        # −180…180 with 30° added: one turn all the same. 1.42.2 asked for
        # −180…180 or 0…360 and averaged this map as plain numbers, so the
        # mean of 209° and −149° (2° apart) came out opposite, at 30°.
        values = np.zeros((2, 2, 2))
        values[0], values[1] = 209.0, -149.0
        stack = stack_of(values, "deg")
        self.assertEqual(angle_period(stack), 360.0)
        mean = average_stack(stack).data[0]
        np.testing.assert_allclose(np.mod(mean, 360.0), 210.0)
        self.assertEqual(angle_period(stack_of(np.linspace(30.0, 389.0, 8).reshape(2, 2, 2), "deg")), 360.0)
        self.assertIsNone(angle_period(stack_of(np.linspace(30.0, 391.0, 8).reshape(2, 2, 2), "deg")))

    def test_the_answer_follows_new_values(self) -> None:
        stack = stack_of(np.linspace(0.0, 6.0, 8).reshape(2, 2, 2), "rad")
        self.assertIsNotNone(angle_period(stack))
        longer = ImageStack(np.linspace(0.0, 60.0, 8).reshape(2, 2, 2), name="phase")
        longer.data_array.attrs["units"] = "rad"
        self.assertIsNone(angle_period(longer))


if __name__ == "__main__":
    unittest.main()
