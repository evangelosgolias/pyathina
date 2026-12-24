"""athina's results against frozen references: its own of 21 December 2026,
the right answers where the data were made to have them, and Igor athina's
where the two programs agreed (see tests/reference_kit.py).

A failure here means a number athina gives has moved. Before the reference
is ever rebuilt, the change must be explained: which side is right, by an
independent calculation."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from tests import reference_kit as kit


class ReferenceKitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inputs, cls.frozen, cls.igor, cls.rules = kit.load()
        cls.athina, _values = kit.athina_results(cls.inputs)
        cls.truth, _truth_values = kit.truths(cls.inputs)

    def test_the_inputs_are_those_of_the_kit(self) -> None:
        # Made again from the seed: the frozen ones are what both programs read.
        made = kit.make_inputs()
        for name, array in self.inputs.items():
            with self.subTest(input=name):
                if array.dtype.kind != "f":
                    np.testing.assert_array_equal(made[name], array)
                    continue
                # Another processor's sin and exp may differ in the last digit.
                room = 64 * np.finfo(array.dtype).eps
                np.testing.assert_allclose(
                    made[name], array, rtol=room, atol=room * np.abs(array).max()
                )

    def test_every_result_is_the_frozen_one(self) -> None:
        self.assertEqual(sorted(self.athina), sorted(self.frozen))
        for name, frozen in self.frozen.items():
            with self.subTest(result=name):
                found = np.asarray(self.athina[name])
                self.assertEqual(found.shape, frozen.shape)
                # Bit for bit on the machine that froze them; a little room for
                # another numpy or BLAS (sums in another order). The centre of
                # the histogram is a fit that stops within about 1e-8: a change
                # in the last digit of the pixels moves it by up to 8e-10
                # (3.5e-10 on Windows), the same for every pixel.
                atol = 1e-8 if name == "histogram_centre" else 1e-12
                # A drift is found in single precision: on another processor its last
                # digit is another one, and that of the values moved by it.
                rtol = 1e-6 if name.startswith("drift_real") else 1e-9
                np.testing.assert_allclose(found, frozen, rtol=rtol, atol=atol, equal_nan=True)

    def test_the_right_answers(self) -> None:
        rules = [rule for rule in self.rules if rule["against"] == "truth"]
        self.assertGreaterEqual(len(rules), 15)
        for rule in rules:
            with self.subTest(case=rule["case"], result=rule["athina"]):
                found, reference = kit.compared(rule, self.athina, self.truth, "truth")
                holds, text = kit.worst(found, reference, rule, rule["border"])
                self.assertTrue(holds, text)

    def test_igor_athinas_results_where_they_agreed(self) -> None:
        rules = [rule for rule in self.rules if rule["against"] == "igor"]
        self.assertGreaterEqual(len(rules), 20)
        for rule in rules:
            with self.subTest(case=rule["case"], result=rule["athina"], border=rule["border"]):
                found, reference = kit.compared(rule, self.athina, self.igor, "igor")
                holds, text = kit.worst(found, reference, rule, rule["border"])
                self.assertTrue(holds, text)


if __name__ == "__main__":
    unittest.main()
