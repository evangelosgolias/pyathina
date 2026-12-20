"""An unwrapped phase goes on beyond one turn: its means are ordinary ones.
Binning, Average stack and the filters took every dataset in degrees or
radians for directions and folded a ramp of several turns back into a
sawtooth (hunt of 19 Dec)."""

from __future__ import annotations

import unittest

import numpy as np

from pyathina.image_operations import angle_period, average_stack
from pyathina.models import ImageStack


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
