from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def compact_number(value: float, significant_digits: int = 10) -> str:
    """Return a human-readable number without padded trailing zeroes."""
    number = float(value)
    if not math.isfinite(number):
        return str(number)
    digits = max(1, int(significant_digits))
    text = f"{number:.{digits}g}"
    if "e" in text or "E" in text:
        mantissa, exponent = text.lower().split("e", 1)
        mantissa = mantissa.rstrip("0").rstrip(".")
        sign = ""
        if exponent.startswith(("+", "-")):
            sign, exponent = exponent[0], exponent[1:]
        exponent = exponent.lstrip("0") or "0"
        return f"{mantissa}e{sign if sign == '-' else ''}{exponent}"
    return text.rstrip("0").rstrip(".") if "." in text else text


_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def plain_digits(text: str) -> str:
    """``text`` with its subscript and superscript digits as plain ones: L₃
    and L₂ were both "L" in the names of datasets, which keep no others."""
    return str(text).translate(_DIGITS)


def axis_unit(label: str) -> str:
    """The unit of an axis label like "distance (µm)", with a leading space;
    "" when the label names no unit."""
    match = re.search(r"\(([^()]+)\)\s*$", str(label))
    return f" {match.group(1)}" if match else ""


def parse_finite(text: str) -> float | None:
    """A typed finite number, else None. A comma is the decimal point, as in
    the number boxes."""
    text = str(text).strip()
    if text.count(",") == 1 and "." not in text:
        text = text.replace(",", ".")
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_finite_range(
    low_text: str,
    high_text: str,
) -> tuple[float, float] | None:
    """Parse a finite, increasing numeric range from display fields."""
    low, high = parse_finite(low_text), parse_finite(high_text)
    if low is None or high is None or high <= low:
        return None
    return low, high


def compact_metadata_value(value: Any, significant_digits: int = 10) -> Any:
    """Return metadata with numeric scalars formatted for display only."""
    if isinstance(value, np.generic):
        return compact_metadata_value(value.item(), significant_digits)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return compact_number(value, significant_digits)
    if isinstance(value, dict):
        return {
            str(key): compact_metadata_value(item, significant_digits)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            compact_metadata_value(item, significant_digits)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            compact_metadata_value(item, significant_digits)
            for item in value
        )
    return value
