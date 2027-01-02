from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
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


def pixels_and_share(count: int, size: int) -> str:
    """"1234 pixels (5.6 %)", of ``size`` pixels."""
    percent = 100.0 * count / size
    share = "under 0.01" if percent < 0.01 else f"{percent:.0f}" if percent >= 9.95 else f"{percent:.2g}"
    return f"{count} pixel{'s' if count != 1 else ''} ({share} %)"


def short_number(value: float) -> str:
    """To three digits, and above 1000 as a whole number: not 1.23e+03."""
    return f"{value:.0f}" if 1000 <= abs(value) < 1e6 else f"{value:.3g}"


def composed(text: str) -> str:
    """``text`` with å as one character, as it is typed: programs on the Mac
    write the names of files with an a and a ring."""
    return unicodedata.normalize("NFC", str(text))


def storable(text: str) -> str:
    """``text`` as a file can hold it: a byte of a file's name that is no
    UTF-8 (old disks on Linux; Python has half a character for it) as �."""
    return re.sub("[\ud800-\udfff]", "\ufffd", str(text))


_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def plain_digits(text: str) -> str:
    """``text`` with its subscript and superscript digits as plain ones: L₃
    and L₂ were both "L" in the names of datasets, which keep no others."""
    return composed(text).translate(_DIGITS)


# Signs that end the names of two of a kind: µ⁺ and µ−.
PLUS_SIGNS, MINUS_SIGNS = "+\u207a\u208a", "-\u2212\u207b\u208b"


def name_part(text: str) -> str:
    """``text`` as a part of a dataset's name ("" when nothing is left):
    letters of any alphabet, digits, ".", "-" and "_". α-Fe2O3 and γ-Fe2O3
    were both "-Fe2O3"."""
    text = plain_digits(text).strip()
    if text.endswith(tuple(MINUS_SIGNS)):
        text = text[:-1] + "-"
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def axis_unit(label: str) -> str:
    """The unit of an axis label like "distance (µm)", with a leading space;
    "" when the label names no unit."""
    match = re.search(r"\(([^()]+)\)\s*$", str(label))
    return f" {match.group(1)}" if match else ""


# A number without its thousands apart: 1600, 1,5, .5, 2,5e-3 (or D, Fortran's).
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*|,\d+)?|[.,]\d+)(?:[eEdD][+-]?\d+)?")
# One in groups of three digits with the same sign between them, and perhaps a
# fraction after another sign: 1 600, 1.234.567 and 1.234,5.
_GROUPED_NUMBER = re.compile(
    r"([+-]?)([1-9]\d{0,2}([ \u00a0\u2009\u202f'\u2019.,])\d{3}(?:\3\d{3})*)(?:(?!\3)([.,])(\d+))?"
)


def number_forms(text: str) -> dict[str, str]:
    """The number ``text`` holds, as Python writes it, by the decimal sign it
    can have: 1,5 and 1.234,5 only a comma, 1.600 a point (1.6) or a comma
    (1600). A number without a sign is the same with both; {}: no number."""
    text = str(text).strip().replace("\u2212", "-")
    forms = {}
    if _NUMBER.fullmatch(text):
        plain = re.sub("[dD]", "e", text).replace(",", ".")
        forms = {sign: plain for sign, other in ((".", ","), (",", ".")) if other not in text}
    if found := _GROUPED_NUMBER.fullmatch(text):
        minus, whole, apart, decimal, fraction = found.groups()
        plain = minus + re.sub(r"\D", "", whole) + (f".{fraction}" if fraction else "")
        forms.update({sign: plain for sign in ".," if sign != apart and decimal in (None, sign)})
    return forms


def plain_number(text: str) -> str:
    """A typed number as Python writes it, read as the number boxes read it:
    a comma is the decimal point, and with the thousands apart (1.234,5,
    1,234.5, 1 234) the last sign is. What is no number stays as it is."""
    text = str(text).strip().replace("\u2212", "-")
    # Not 1.600 and 1,600 (1.6), nor 1.234.567: only one sign of the two.
    if _GROUPED_NUMBER.fullmatch(text) and set(re.sub(r"[\d+-]", "", text)) not in ({"."}, {","}):
        return number_forms(text).popitem()[1]
    return text.replace(",", ".") if text.count(",") == 1 and "." not in text else text


def typed_list(text: str) -> list[str]:
    """The numbers of a typed list as Python writes them (plain_number),
    between commas, blanks or semicolons. With a semicolon only those part
    them, and a comma is the decimal point: 0,5; 1; 0,5."""
    text = str(text)
    parts = text.split(";") if ";" in text else re.split(r"[,\s]+", text)
    return [plain_number(part) for part in parts if part.strip()]


def parse_finite(text: str) -> float | None:
    """A typed finite number (:func:`plain_number`), else None."""
    try:
        number = float(plain_number(text))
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


def unit_known(unit: str) -> bool:
    """Whether ``unit`` is one that :func:`in_units` counts with (eV, ev, radians)."""
    return unicodedata.normalize("NFKC", str(unit or "")).strip() in _UNITS


def no_unit(unit: str) -> bool:
    """A blank unit, or the "index" of an axis that nobody gave one."""
    return str(unit or "").strip().casefold() in {"", "index"}


_INVERSE_UNIT = re.compile(r"1\s*/\s*(?:\(([^()]+)\)|([^()/]+))|([^()/^⁻\s]+)\s*(?:⁻¹|\^\s*\(?[-−]1\)?)")


def unit_inverted(unit: str) -> str:
    """The unit that ``unit`` is one over: Å of 1/Å, Å⁻¹ and Å^-1; "" for a
    unit that is not written as an inverse. One over a distance in 1/Å is a
    length in Å: it was called 1/1/Å, and 1/Å⁻¹ on an image."""
    match = _INVERSE_UNIT.fullmatch(str(unit or "").strip())
    return next(part for part in match.groups() if part).strip() if match else ""


def same_unit(unit: str, other: str) -> bool:
    """Two spellings of one unit (the two characters µ, um; deg and °). An
    axis without a unit is in pixels."""
    if no_unit(unit) and no_unit(other):
        return True
    unit, other = ("px" if no_unit(text) else text for text in (unit, other))
    factor = in_units(1.0, unit, other)
    return factor is not None and float(factor) == 1.0


def same_units(units: dict, others: dict) -> bool:
    """:func:`same_unit` for the x and the y axis of an image."""
    return all(same_unit(units.get(axis, ""), others.get(axis, "")) for axis in "xy")


def unlike_units(units) -> list[str]:
    """The ``units`` of signals that are put together, when they are not one;
    [] when they are. None, and an arbitrary one, do not tell."""
    named = [unit for unit in units if not no_unit(unit) and not re.match(r"arb|a\.?\s?u\.?$", unit.strip().casefold())]
    return [] if all(same_unit(unit, named[0]) for unit in named) else list(dict.fromkeys(named))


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


def python_scalar(value: np.generic) -> Any:
    """A NumPy number as Python's own. ``item()`` of a long double is a long
    double again: what asked until it is none never came to an end."""
    plain = value.item()
    if isinstance(plain, np.generic):
        return complex(plain) if isinstance(plain, np.complexfloating) else float(plain)
    return plain


def compact_metadata_value(value: Any, significant_digits: int = 10) -> Any:
    """Return metadata with numeric scalars formatted for display only."""
    if isinstance(value, np.generic):
        return compact_metadata_value(python_scalar(value), significant_digits)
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


MOST_DECIMALS = 4  # after the first digit of a number with a power of ten
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def power_of_ten(exponent: int) -> str:
    return "10" + str(exponent).translate(_SUPERSCRIPT)


def digits_after_the_first(largest: float, step: float) -> int:
    """How many digits after its first one tell ``largest`` from the next
    number ``step`` away."""
    if not (step > 0 and largest > 0):
        return 0
    return math.floor(math.log10(largest) + 1e-12) - math.floor(math.log10(step) + 1e-9)


def number_texts(values: Sequence[float], step: float) -> list[str]:
    """The numbers of an axis with ticks every ``step``, each with the digits
    that tell it from the next one, and a minus sign (not a hyphen)."""
    places = max(0, math.ceil(-math.log10(step) - 1e-9)) if step > 0 else 0
    # (A step of 0.25 needs one digit more than its size says.)
    while places < 15 and step > 0 and abs(step * 10.0**places - round(step * 10.0**places)) > 1e-6 * step * 10.0**places:
        places += 1
    # With a power of ten only where that is shorter: 1000001, not
    # 1.000001×10⁶, and never ×10⁰.
    largest = max(map(abs, values), default=0.0)
    powers = largest < 1e-3 if places > 5 else digits_after_the_first(largest, step) <= MOST_DECIMALS
    texts = []
    for value in values:
        if abs(value) < 1e-6 * step or value == 0:
            texts.append("0")
        elif powers and (abs(value) >= 0.9999995e6 or places > 5):
            exponent = math.floor(math.log10(abs(value)) + 1e-12)
            digits = max(0, places + exponent)
            mantissa = f"{value / 10.0**exponent:.{digits}f}"
            mantissa = mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa
            power = power_of_ten(exponent)
            texts.append(power if mantissa == "1" else f"-{power}" if mantissa == "-1" else f"{mantissa}×{power}")
        else:
            texts.append(f"{value:.{places}f}")
    return [text.replace("-", "−") for text in texts]
