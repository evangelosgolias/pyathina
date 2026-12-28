"""Formulas typed by the user: a power of a power without brackets is
refused wherever a formula is read (Igor and Python read it differently)."""

from __future__ import annotations

import ast
import unittest

import numpy as np

from pyathina.formulas import POWER_CHAIN_MESSAGE, refuse_power_chains
from pyathina.profile_operations import evaluate_profile_expression
from pyathina.xmcd import evaluate_image_expression
from pyathina.xmld import compile_fit_function, parse_constraints


class PowerChainTests(unittest.TestCase):
    def test_which_formulas_are_chains(self) -> None:
        chains = (
            "a**b**c", "a ** b ** c", "a**-b**c", "a**+-b**c", "-a**b**c", "a**b**c**d",
            "1 + a**b**c*2", "(a)**b**c", "a**(b)**c", "f(x)**b**c", "a**f(b)**c",
            "a**(b**c)**d", "(a**b**c)", "a**(b**c**d)", "é**b**c",
        )
        clear = (
            "a**b", "-a**b", "a**-b", "a**(b**c)", "(a**b)**c", "a**-(b**c)", "a**(-b**c)",
            "a**( b ** c )", "a**b*c**d", "a**b/c**d", "a**b + c**d", "f(a**b)**c",
            "a**f(b**c)", "((a**b)**c)**d", "a**((b**c)**d)", "é**(b**c)",
        )
        for source in chains:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "needs brackets"):
                refuse_power_chains(ast.parse(source, mode="eval"), source)
        for source in clear:
            with self.subTest(source=source):
                refuse_power_chains(ast.parse(source, mode="eval"), source)

    def test_an_image_formula_with_a_power_of_a_power(self) -> None:
        # 2^3^2: (2^3)^2 = 64 in Igor, 2^(3^2) = 512 in Python. It gave 512
        # without a word.
        w1, w2 = np.array([2.0]), np.array([3.0])
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            evaluate_image_expression("w1^w2^2", w1, w2)
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            evaluate_image_expression("2^-w2^2", w1, w2)
        np.testing.assert_array_equal(evaluate_image_expression("(w1^w2)^2", w1, w2), [64.0])
        np.testing.assert_array_equal(evaluate_image_expression("w1^(w2^2)", w1, w2), [512.0])
        # One power, and a power under a minus, as in Igor: -(2^2).
        np.testing.assert_array_equal(evaluate_image_expression("-w1^2", w1, w2), [-4.0])
        np.testing.assert_allclose(evaluate_image_expression("sqrt(w1^2 + w2**2)", w1, w2), [13.0**0.5])
        np.testing.assert_allclose(evaluate_image_expression("(w1-w2)/(w1+w2)", w1, w2), [-0.2])

    def test_a_fit_function_and_its_constraints(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            compile_fit_function("K0 + K1*x^2^3")
        model, names = compile_fit_function("K0 + K1*(x^2)^3")
        self.assertEqual(names, ("K0", "K1"))
        np.testing.assert_array_equal(model(np.array([2.0]), np.array([1.0, 1.0])), [65.0])
        model, _names = compile_fit_function("K0 + K1*sin(2*(x + K2))^2")
        np.testing.assert_allclose(
            model(np.array([0.3]), np.array([1.0, 2.0, 0.1])), [1.0 + 2.0 * np.sin(0.8) ** 2]
        )
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            parse_constraints("K1 > 2^3^2", ("K0", "K1"))
        lower, _upper = parse_constraints("K1 > (2^3)^2", ("K0", "K1"))
        self.assertEqual(lower[1], 64.0)

    def test_a_profile_expression(self) -> None:
        w1 = np.array([2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            evaluate_profile_expression("w1**2**3", w1)
        with self.assertRaisesRegex(ValueError, "needs brackets"):
            evaluate_profile_expression("w1^2^3", w1)
        np.testing.assert_array_equal(evaluate_profile_expression("(w1**2)**3", w1), [64.0, 729.0])
        # ^ is a power here too, as in the image formulas (it was refused:
        # "That operator is not supported.").
        np.testing.assert_array_equal(evaluate_profile_expression("w1^2 + 1", w1), [5.0, 10.0])
        np.testing.assert_array_equal(evaluate_profile_expression("-w1^2", w1), [-4.0, -9.0])

    def test_log_is_base_10_and_ln_natural_as_in_igor(self) -> None:
        # (log was the natural one in these three, and base 10 in the Igor
        # console: the user, 2026-12-28.)
        w1, w2 = np.array([np.e**2]), np.array([1000.0])
        for evaluate in (evaluate_image_expression, evaluate_profile_expression):
            np.testing.assert_allclose(evaluate("ln(w1)", w1, w2), [2.0])
            np.testing.assert_allclose(evaluate("log(w2)", w1, w2), [3.0])
            with self.assertRaises(ValueError):  # one name for it
                evaluate("log10(w2)", w1, w2)
        model, _names = compile_fit_function("K0*ln(x) + K0*Log(10*x)")
        np.testing.assert_allclose(model(np.array([1.0]), np.array([3.0])), [3.0])
        np.testing.assert_allclose(model(np.array([10.0]), np.array([1.0])), [np.log(10.0) + 2.0])

    def test_the_message_says_how_each_reads_it(self) -> None:
        self.assertIn("(a^b)^c", POWER_CHAIN_MESSAGE)
        self.assertIn("a^(b^c)", POWER_CHAIN_MESSAGE)


if __name__ == "__main__":
    unittest.main()
