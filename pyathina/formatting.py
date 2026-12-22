from __future__ import annotations

import math
import re
import unicodedata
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


def attrs_unit(attrs: dict) -> str:
    """The unit of an axis from its attributes; imported data can have it in
    the name only."""
    return str(attrs.get("units") or "").strip() or axis_unit(attrs.get("long_name", "")).strip()


# What the units of one quantity count, as powers of ten of its own unit
# (m, eV, s), and other spellings of one unit; µ and Å as NFKC writes them.
_UNITS = {
    "pm": ("length", -12), "\u00c5": ("length", -10), "nm": ("length", -9),
    "\u03bcm": ("length", -6), "um": ("length", -6), "mm": ("length", -3), "m": ("length", 0),
    "meV": ("energy", -3), "mev": ("energy", -3),
    **dict.fromkeys(("eV", "ev", "EV"), ("energy", 0)),
    **dict.fromkeys(("keV", "KeV", "kev", "KEV"), ("energy", 3)),
    "fs": ("time", -15), "ps": ("time", -12), "ns": ("time", -9),
    "\u03bcs": ("time", -6), "us": ("time", -6), "ms": ("time", -3), "s": ("time", 0),
    **dict.fromkeys(("px", "pixel", "pixels"), ("pixels", 0)),
    **dict.fromkeys(("deg", "degree", "degrees", "°"), ("degrees", 0)),
    **dict.fromkeys(("rad", "radian", "radians"), ("radians", 0)),
}


def in_units(values, unit: str, wanted: str):
    """``values`` in ``unit`` as numbers of ``wanted``, by the exact power of
    ten between two units of one quantity (nm and µm, meV and eV); the same
    unit: ``values`` themselves. None where one is not to be had from the
    other: µm and eV, px and µm, a unit and none."""
    unit, wanted = (unicodedata.normalize("NFKC", str(text or "")).strip() for text in (unit, wanted))
    if unit == wanted:
        return values
    quantity, power = _UNITS.get(unit, ("", 0))
    other_quantity, other_power = _UNITS.get(wanted, ("", 0))
    if not quantity or quantity != other_quantity:
        return None
    if power == other_power:
        return values
    values = np.asarray(values, dtype=np.float64)
    # 0.001 is no exact number, 1000 is.
    return values * 10.0 ** (power - other_power) if power > other_power else values / 10.0 ** (other_power - power)


def no_unit(unit: str) -> bool:
    """A blank unit, or the "index" of an axis that nobody gave one."""
    return str(unit or "").strip().casefold() in {"", "index"}


def same_unit(unit: str, other: str) -> bool:
    """Two spellings of one unit (the two characters µ, um; deg and °). An
    axis without a unit is in pixels."""
    if no_unit(unit) and no_unit(other):
        return True
    unit, other = ("px" if no_unit(text) else text for text in (unit, other))
    factor = in_units(1.0, unit, other)
    return factor is not None and float(factor) == 1.0


def one_unit_missing(unit: str, wanted: str) -> bool:
    """One of two axes has a unit, the other none (spectra from text files
    often have none): their numbers are taken as they are, and it is said."""
    return no_unit(unit) != no_unit(wanted)


def unlike_units_text(unit: str, wanted: str) -> str:
    """Why a curve cannot be put on a graph's axis, for the user."""
    return f"its x axis is in {unit}, the graph's in {wanted}"


def missing_unit_text(unit: str, wanted: str) -> str:
    """How a curve is put on a graph's axis where one of them has no unit."""
    if no_unit(unit):
        return f"its x axis has no unit; taken in the graph's ({wanted})"
    return f"its x axis is in {unit}, the graph's has no unit; taken by its numbers"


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
