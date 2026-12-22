from __future__ import annotations

import unittest

from pyathina.formatting import parse_finite_range, plain_digits


class ParseFiniteRangeTests(unittest.TestCase):
    def test_accepts_finite_increasing_values(self) -> None:
        self.assertEqual(parse_finite_range(" -1.5 ", "2"), (-1.5, 2.0))

    def test_a_comma_is_the_decimal_point(self) -> None:
        self.assertEqual(parse_finite_range("-1,5", "20,5"), (-1.5, 20.5))
        self.assertIsNone(parse_finite_range("0", "1,234.5"))  # not a guess

    def test_rejects_invalid_or_non_increasing_values(self) -> None:
        for low, high in (
            ("invalid", "2"),
            ("1", "nan"),
            ("-inf", "2"),
            ("2", "2"),
            ("3", "2"),
        ):
            with self.subTest(low=low, high=high):
                self.assertIsNone(parse_finite_range(low, high))


class PlainDigitTests(unittest.TestCase):
    def test_subscripts_and_superscripts(self) -> None:
        self.assertEqual(plain_digits("L₃ and L₂, 10⁻¹² m²"), "L3 and L2, 10⁻12 m2")
        self.assertEqual(plain_digits("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹"), 2 * "0123456789")


if __name__ == "__main__":
    unittest.main()
