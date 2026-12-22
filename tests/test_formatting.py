from __future__ import annotations

import re
import unittest

from pyathina.formatting import name_part, parse_finite, parse_finite_range, plain_digits, plain_number, typed_list


class ParseFiniteRangeTests(unittest.TestCase):
    def test_accepts_finite_increasing_values(self) -> None:
        self.assertEqual(parse_finite_range(" -1.5 ", "2"), (-1.5, 2.0))

    def test_a_comma_is_the_decimal_point(self) -> None:
        self.assertEqual(parse_finite_range("-1,5", "20,5"), (-1.5, 20.5))
        self.assertEqual(parse_finite_range("0", "1,234.5"), (0.0, 1234.5))
        self.assertIsNone(parse_finite_range("0", "1,234,567"))  # not a guess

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


class TypedNumberTests(unittest.TestCase):
    def test_read_as_the_number_boxes_read_them(self) -> None:
        for text, number in (
            ("1,5", 1.5), (" 1.5", 1.5), ("1.234,5", 1234.5), ("1,234.5", 1234.5), ("1.234.567,25", 1234567.25),
            ("1 234", 1234.0), ("1\u202f234,5", 1234.5), ("12'345.5", 12345.5), ("\u22122,5e-3", -0.0025),
            ("1,600", 1.6), ("1.600", 1.6),  # one sign alone is the decimal one, as before
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_finite(text), number)
        for text in ("1.234.567", "1,234,567", "12,34.5", "1.2345,6", "0.123,4", "1,2,3", "12 13", "1 23", "", "eV"):
            with self.subTest(text=text):
                self.assertIsNone(parse_finite(text))
                self.assertEqual(plain_number(text), text)

    def test_lists(self) -> None:
        for text, numbers in (
            ("0,5; 1; 0,5", [0.5, 1.0, 0.5]), ("0.5; 1; 0.5;", [0.5, 1.0, 0.5]), ("1.234,5;\u22122", [1234.5, -2.0]),
            ("1, 2, 3", [1.0, 2.0, 3.0]), ("1,2,3", [1.0, 2.0, 3.0]), ("0.5 1 0.5", [0.5, 1.0, 0.5]), (" ", []),
        ):
            with self.subTest(text=text):
                self.assertEqual([float(number) for number in typed_list(text)], numbers)
        with self.assertRaises(ValueError):  # no guess
            [float(number) for number in typed_list("1, 2; 3")]


class PlainDigitTests(unittest.TestCase):
    def test_subscripts_and_superscripts(self) -> None:
        self.assertEqual(plain_digits("L₃ and L₂, 10⁻¹² m²"), "L3 and L2, 10⁻12 m2")
        self.assertEqual(plain_digits("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹"), 2 * "0123456789")


class NamePartTests(unittest.TestCase):
    def test_letters_of_any_alphabet_stay(self) -> None:
        for text, name in (
            ("α-Fe₂O₃", "α-Fe2O3"), ("fit_γ-Fe2O3", "fit_γ-Fe2O3"), ("Intensität (a.u.)", "Intensität_a.u."),
            ("fit_σ+", "fit_σ"), ("fit_σ\u2212", "fit_σ-"), ("I\u207b", "I-"), ("…", ""),
        ):
            with self.subTest(text=text):
                self.assertEqual(name_part(text), name)

    def test_plain_names_as_before(self) -> None:
        for text in ("fit_background", "Fe 2p3/2, sat.", "C=O", "C-O", "I+", "I-", "w1/w2", " a  b_", "_x_", "50 %", ""):
            with self.subTest(text=text):
                self.assertEqual(name_part(text), re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_"))


if __name__ == "__main__":
    unittest.main()
