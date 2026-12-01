from __future__ import annotations

import unittest

from pyathina.formatting import parse_finite_range


class ParseFiniteRangeTests(unittest.TestCase):
    def test_accepts_finite_increasing_values(self) -> None:
        self.assertEqual(parse_finite_range(" -1.5 ", "2"), (-1.5, 2.0))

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


if __name__ == "__main__":
    unittest.main()
