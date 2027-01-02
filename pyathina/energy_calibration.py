"""Energy calibration of XPS spectra: the shift that puts a fitted line (or
the Fermi edge of a metal) where it belongs.

The shift is added to every energy: reference − fitted. Reference energies
come from athina's XPS table (binding energies); a lab that uses other
values types its own. The Fermi edge is fitted with a step broadened by a
Gaussian (the resolution and the temperature together) on a sloping
density of states:

    y = c + (a + b·(x − E_F)) · S(x),  S = ½ erfc(∓(x − E_F) / (√2 σ)),

rising toward high binding energy (falling toward high kinetic energy); on a
binding-energy axis it then belongs at 0 eV.

A curve without a fit (Process ▾ > Calibrate energy… of a profile window)
gets its lines from :func:`find_line`: one Voigt on a sloping background
fitted to the most prominent peak within ± 3 eV of a reference energy (or
anywhere, for the strongest peak).
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from pyathina import peak_fit as pf
from pyathina.formatting import axis_unit, no_unit
from pyathina.models import ev_in, fit_unit, within

# Lines often used to calibrate (their energies come from the XPS table).
REFERENCE_LINES = (("Au", "4f7/2"), ("Ag", "3d5/2"), ("Cu", "2p3/2"), ("C", "1s"))
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
# How far from its reference energy a line of a curve is looked for (eV).
SEARCH_EV = 3.0
# How much better an edge must describe a curve than a sloping line, in standard
# deviations of its noise. (Noise alone reaches 4 in 4 of 100 curves of 12
# points, in 1 of 100 of 30, and in none of 400 of 80 or more.)
_EDGE_OVER_NOISE = 4.0
# The name of the strongest peak of a curve among its lines.
STRONGEST = "Strongest peak"
# Words in the name of an energy axis, in English, German, Swedish and Greek
# (without_accents). PEEM spectra over the start voltage (STV) are on a kinetic
# scale.
_BINDING_WORDS = ("binding", "bindungsenerg", "bindningsenerg", "συνδεσησ", "δεσμευσησ")
_KINETIC_WORDS = (
    "kinetic", "kinetisch", "kinetisk", "rorelseenerg", "κινητικ", "start voltage", "stv", "start energy",
)
_PHOTON_WORDS = ("photon", "foton", "φωτονι", "hv", "hν")
# Short names: whole words with these capitals, so that "Be 1s", "beam" and
# "make" are none.
_BINDING_NAME = re.compile(r"\b(?:BE|(?<!\.)B\. ?E|E_?[Bb]|E_?[Bb]ind?)\b")
_KINETIC_NAME = re.compile(r"\b(?:KE|(?<!\.)K\. ?E|E_?[Kk]|E_?[Kk]in)\b")
# A setting of the measurement in the name of an axis: "KE, hv = 1500 eV".
_ONE_ENERGY = re.compile(
    r"(?<![A-Za-z])(?:(?:photon|kinetic|binding)[ _]energy|h[vν]|[BK]E|E_?(?:B|K|kin|bin))"
    r"(?:\s*=\s*[-−]?\d[\d.]*(?:\s*[mk]?eV\b)?|\s+[-−]?\d[\d.]*\s*[mk]?eV\b)",
    re.IGNORECASE,
)
_FROM_FERMI_LEVEL = re.compile(r"\bE(?:nergy)?\s*[-\u2212\u2013]\s*E_?\{?[Ff]")


def without_accents(label: str) -> str:
    """The name of an axis to look for words in: small letters, without
    accents (Ενέργεια Σύνδεσης also comes as ΕΝΕΡΓΕΙΑ ΣΥΝΔΕΣΗΣ), and the words
    of a field's name in a file (start_voltage) apart."""
    letters = unicodedata.normalize("NFD", str(label or "").casefold()).replace("_", " ")
    return "".join(letter for letter in letters if not unicodedata.combining(letter))


def energy_axis_kind(label: str) -> str | None:
    """The energies of an axis by its name: "binding", "kinetic", "xas"
    (photon energy), or None when the name does not say. Of two the one named
    first: "BE at fixed hv"."""
    text = str(label or "")
    text = _ONE_ENERGY.sub("", text).strip(" ,;:") or text
    folded = without_accents(text)
    places = [
        (folded.find(word), kind)
        for kind, words in (("binding", _BINDING_WORDS), ("kinetic", _KINETIC_WORDS), ("xas", _PHOTON_WORDS))
        for word in words
    ] + [
        (found.start(), kind)
        for kind, name in (("binding", _BINDING_NAME), ("kinetic", _KINETIC_NAME)) for found in name.finditer(text)
    ]
    return min((one for one in places if one[0] >= 0), default=(0, None))[1]


def from_fermi_level(label: str) -> bool:
    """Whether an axis is named "E − E_F": energies counted upwards from the
    Fermi level, the occupied states below 0."""
    return bool(_FROM_FERMI_LEVEL.search(str(label or "")))


def unlike_energies(label: str, other: str) -> tuple[str, str] | None:
    """The quantities of two axes when one has binding and the other kinetic
    energies: both are in eV, but run against each other. Else None."""
    kinds = energy_axis_kind(label), energy_axis_kind(other)
    if set(kinds) != {"binding", "kinetic"}:
        return None
    return f"{kinds[0]} energy", f"{kinds[1]} energy"


def ev_per_unit(label: str) -> float:
    """eV in one unit of an energy axis named ``label`` ("Photon energy
    (keV)"): 1000 in keV, 0.001 in meV, 1 where it names no unit of energy."""
    text = str(label or "")
    unit = text[text.rfind("(") + 1 : -1].strip() if "(" in text and text.endswith(")") else ""
    return ev_in(unit) or 1.0


def unnamed_energies(label: str) -> bool:
    """Whether an axis can have energies, and its name does not say which:
    "Energy (eV)", or "x"."""
    unit = axis_unit(label).strip()
    return energy_axis_kind(label) is None and bool(no_unit(unit) or unit == "V" or ev_in(unit))


def background_rise(x, y) -> tuple[float, float]:
    """How much higher a curve is at its high end than at its low end (of
    each, a twentieth of its points), and the standard error of that."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    known = np.isfinite(x) & np.isfinite(y)
    values = y[known][np.argsort(x[known], kind="stable")]
    count = max(3, values.size // 20)
    if values.size < 2 * count:
        return 0.0, 0.0
    low, high = values[:count], values[-count:]
    return float(high.mean() - low.mean()), math.hypot(low.std(), high.std()) / math.sqrt(count)


def kinetic_by_background(label: str, x, y) -> bool:
    """Whether Background… takes an axis for kinetic energies where its
    **Energy axis** is Automatic: by the name (every axis but one of binding
    energies), or, where that does not say, by the spectrum: electrons that
    lost energy raise the background on the low side of a line in kinetic
    energy, and on the high side in binding energy. (Not for Peak fitting,
    which has XAS too: the yield of a thin film falls with the photon energy.)"""
    if unnamed_energies(label):
        return background_rise(x, y)[0] <= 0.0
    return energy_axis_kind(label) != "binding"


def reference_energy(element: str, line: str) -> float | None:
    """The binding energy of ``line`` of ``element`` in the XPS table."""
    from pyathina.xps_database import xps_element_map

    found = xps_element_map().get(str(element).strip().capitalize())
    if found is None:
        return None
    for core in found.core_lines:
        if core.transition == line and core.binding_energy_ev is not None:
            return float(core.binding_energy_ev)
    return None


def calibration_shift(reference: float, fitted: float) -> float:
    """What to add to every energy so that ``fitted`` lands on
    ``reference``."""
    shift = float(reference) - float(fitted)
    if not math.isfinite(shift):
        raise ValueError("The reference and the fitted energy must be numbers.")
    return shift


def shift_model(model: pf.FitModel, shift: float) -> pf.FitModel:
    """A copy of ``model`` on energies moved by ``shift``: the positions,
    the fit range, the reference of a linear background and the edge-step
    points move; widths, heights and splittings stay."""
    shift = float(shift)
    moved = model.copy()
    for component in moved.components:
        component.position.value = float(component.position.value) + shift
    if moved.fit_range is not None:
        moved.fit_range = tuple(float(v) + shift for v in moved.fit_range)
    if moved.x_reference is not None:
        moved.x_reference = float(moved.x_reference) + shift
    if moved.edge_steps is not None:
        steps = moved.edge_steps
        steps.pre = float(steps.pre) + shift
        steps.edges = tuple(float(e) + shift for e in steps.edges)
        steps.post = float(steps.post) + shift
    return moved


def model_in_unit(model: pf.FitModel, per_unit: float) -> pf.FitModel:
    """A copy of ``model`` for the same energies in another unit, of
    ``per_unit`` eV: a line at 708 eV is at 0.708 keV."""
    factor = float(model.ev_per_unit) / float(per_unit)
    changed = model.copy()
    changed.ev_per_unit = float(per_unit)
    if factor == 1.0:
        return changed
    for component in changed.components:
        for parameter in (component.position, component.fwhm_g, component.fwhm_l, component.splitting):
            parameter.value = float(parameter.value) * factor
    for parameter in (changed.slope, changed.shirley):  # per unit of energy
        parameter.value = float(parameter.value) / factor
    if changed.fit_range is not None:
        changed.fit_range = tuple(float(v) * factor for v in changed.fit_range)
    if changed.x_reference is not None:
        changed.x_reference = float(changed.x_reference) * factor
    if changed.edge_steps is not None:
        steps = changed.edge_steps
        for name in ("pre", "post", "width", "average"):
            setattr(steps, name, float(getattr(steps, name)) * factor)
        steps.edges = tuple(float(e) * factor for e in steps.edges)
    return changed


@dataclass
class FermiEdge:
    position: float
    position_error: float | None
    fwhm: float  # of the Gaussian that broadens the step
    curve: np.ndarray  # the fit at the data's energies
    doubt: str = ""  # why the error is too small, as the residuals tell

    def shift(self) -> float:
        """The shift that puts the edge at 0 eV binding energy."""
        return -float(self.position)


def _step(x, position: float, sigma: float, *, binding_energy: bool) -> np.ndarray:
    sign = -1.0 if binding_energy else 1.0
    return 0.5 * erfc(sign * (x - position) / (math.sqrt(2.0) * max(sigma, 1e-9)))


def fermi_edge(x, y, *, binding_energy: bool = True, sure: bool = True, fit_range=None) -> FermiEdge:
    """Fit the Fermi edge of a metal in the data (within ``fit_range``).
    ``binding_energy``: the occupied side is the high end. Not ``sure`` of
    that, as the axis' name does not say it: the end with clearly more
    intensity is the occupied side. (Ends that differ by less than three
    standard errors say nothing: a band just below the edge, dark on both
    sides, was fitted on its other flank every second time.)"""
    from scipy.optimize import least_squares  # here: loading scipy takes ~0.5 s
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if fit_range is not None:
        low, high = sorted(float(v) for v in fit_range)
        keep &= within(x, low, high)
    xs, ys = x[keep], y[keep]
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    if xs.size < 8:
        raise ValueError("The Fermi edge needs at least eight points.")
    if not sure:
        rise, error = background_rise(xs, ys)
        if abs(rise) > 3.0 * error:
            binding_energy = rise > 0.0
    # Where to start: the steepest place, on even steps of the energy. (An
    # energy measured twice, or two that nearly agree, as in a spectrum
    # scanned up and down, had an endless slope there, and the fit no end.)
    once, mean = each_energy_once(xs, ys)
    if once.size < 5:
        raise ValueError("The Fermi edge needs at least five different energies.")
    kernel = np.ones(5) / 5.0
    smooth = np.convolve(np.pad(mean, 2, mode="edge"), kernel, mode="valid")
    even = np.linspace(once[0], once[-1], min(once.size, 101))
    slope = np.gradient(np.interp(even, once, smooth), even)
    steepest = int(np.argmax(slope if binding_energy else -slope))
    edge = float(even[steepest])
    span = float(xs[-1] - xs[0])
    step = float(np.median(np.diff(once)))
    no_edge = "No Fermi edge found: the curve has no step there that stands out of its noise."
    tenth = max(xs.size // 10, 2)
    low_side, high_side = float(np.mean(ys[:tenth])), float(np.mean(ys[-tenth:]))
    occupied, empty = (high_side, low_side) if binding_energy else (low_side, high_side)
    start = np.array([edge, max(3.0 * step, span / 50.0), occupied - empty, 0.0, empty])

    def model(values) -> np.ndarray:
        position, sigma, height, tilt, base = values
        return base + (height + tilt * (xs - position)) * _step(
            xs, position, sigma, binding_energy=binding_energy
        )

    lower = [xs[0], step / 10.0, -np.inf, -np.inf, -np.inf]
    upper = [xs[-1], span, np.inf, np.inf, np.inf]
    start = np.clip(start, lower, upper)
    unit = fit_unit(ys)
    units = np.array([1.0, 1.0, unit, unit, unit])
    result = least_squares(
        lambda v: (model(v * units) - ys) / unit,
        start / units,
        bounds=(np.divide(lower, units), np.divide(upper, units)),
        x_scale="jac",
    )
    if not result.success:
        raise ValueError(f"The Fermi edge could not be fitted: {result.message}")
    dof = max(xs.size - start.size, 1)
    variance = 2.0 * float(result.cost) / dof
    # An edge has to say more than a sloping line does. (On a flat curve, or
    # noise alone, the fit put one somewhere, which the energies were moved by.)
    level = np.max(np.abs(ys), initial=0.0)
    line = np.polynomial.Polynomial.fit(xs, ys / unit, 1)
    without = float(np.sum((ys / unit - line(xs)) ** 2))
    rounding = xs.size * (1e-12 * level / unit) ** 2
    if without - 2.0 * float(result.cost) <= max(_EDGE_OVER_NOISE**2 * variance, rounding):
        raise ValueError(no_edge)
    try:
        # As in Peak fitting: from 40 points on, the noise at each point (that
        # of counts is larger on the occupied side), where that is more.
        found = pf.error_covariances(result.jac, result.fun, variance)
        error = float(math.sqrt(max(float(each[0, 0]) for each in found)))
    except ValueError:
        error = None
    position, sigma, height, tilt, base = (float(v) for v in result.x * units)
    # A smooth slope, as of a background, has its steepest place at an end, or
    # is a "step" wider than all of the curve.
    if not once[1] <= position <= once[-2] or sigma * _FWHM_PER_SIGMA > span:
        raise ValueError(no_edge)
    full = base + (height + tilt * (x - position)) * _step(
        x, position, sigma, binding_energy=binding_energy
    )
    doubt = ""
    if error is not None and math.sqrt(variance) * unit > 1e-4 * float(np.ptp(ys)):  # (else no noise to speak of)
        step_height = np.abs(model(result.x * units) - base)
        # ("Above the edge" would be the dark side on a kinetic energy axis.)
        doubt = pf.doubt_of_errors(
            xs, result.fun, step_height, larger="on the occupied side of the edge than in the dark beyond it"
        )
        if len(found) > 1 and pf.on_single_points(result.jac):
            doubt = f"{doubt} {pf.ON_SINGLE_POINTS}".strip()
    return FermiEdge(position, error, sigma * _FWHM_PER_SIGMA, full, doubt)


@dataclass
class FoundLine:
    """A peak found and fitted in a curve."""

    position: float
    position_error: float | None
    fwhm: float


def _sorted_curve(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("x and y differ in length.")
    keep = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[keep], kind="stable")
    return x[keep][order], y[keep][order]


def each_energy_once(xs, ys) -> tuple[np.ndarray, np.ndarray]:
    """A curve in order of its energies with each of them once, at the mean of
    its values: a spectrum scanned up and down has each twice."""
    once, first, counts = np.unique(xs, return_index=True, return_counts=True)
    return once, np.add.reduceat(ys, first) / counts


def find_line(
    x,
    y,
    near: float | None = None,
    *,
    search: float = SEARCH_EV,
    binding_energy: bool | None = None,
) -> FoundLine:
    """The position of a line in a curve without a fit: one Voigt fitted
    to the most prominent peak within ± ``search`` of ``near`` (anywhere
    when ``near`` is None), over about three times its width, on a Shirley
    background (rising toward high binding energy, or toward low kinetic
    energy when ``binding_energy`` is False) or, when ``binding_energy`` is
    None (XAS), on a sloping line. ValueError when there is no peak
    there."""
    from scipy.signal import find_peaks, peak_widths  # here: loading scipy takes ~0.5 s
    xs, ys = _sorted_curve(x, y)
    if xs.size < 5:
        raise ValueError("The curve needs at least five points to find a peak.")
    # The peak and its width are looked for with each energy once (twice, their
    # median step was 0, taken as 1 eV, and one line was fitted over both of a
    # doublet); the fit has all points.
    once, mean = each_energy_once(xs, ys)
    if once.size < 5:
        raise ValueError("The curve needs at least five points to find a peak.")
    smooth = pf.smooth3(mean)
    peaks, properties = find_peaks(smooth, prominence=0.0)
    prominences = properties["prominences"]
    where = "in the curve" if near is None else f"within ± {float(search):g} eV of {float(near):.2f} eV"
    # Not a peak of the noise (those stay below about 4.5 σ): σ from the
    # point-to-point steps.
    noise = 1.4826 * float(np.median(np.abs(np.diff(mean)))) / math.sqrt(2.0)
    strong = prominences > 6.0 * noise
    peaks, prominences = peaks[strong], prominences[strong]
    if peaks.size:
        _widths, _heights, left, right = peak_widths(smooth, peaks, rel_height=0.5)
        indices = np.arange(once.size, dtype=np.float64)
        widths = np.interp(right, indices, once) - np.interp(left, indices, once)
        widths = np.maximum(widths, 3.0 * float(np.median(np.diff(once))))
    for place in np.argsort(-prominences, kind="stable"):
        top, fwhm = int(peaks[place]), float(widths[place])
        # The centre says whether a peak is in the search range. Its highest
        # point can be on the other side of the end: up to half its width.
        apart = 0.0 if near is None else abs(float(once[top]) - float(near)) - float(search)
        if apart > fwhm / 2.0:
            continue
        try:
            line = _line_at(xs, ys, once, smooth, top, fwhm, float(prominences[place]), binding_energy)
        except ValueError:
            if apart > 0.0:
                continue
            raise
        if near is None or abs(line.position - float(near)) <= float(search):
            return line
    raise ValueError(f"No peak {where}.")


def _line_at(
    xs, ys, once, smooth, top: int, fwhm: float, prominence: float, binding_energy: bool | None
) -> FoundLine:
    """The line whose highest point is ``once[top]``, fitted (find_line)."""
    center = float(once[top])
    low, high = center - 1.5 * fwhm, center + 1.5 * fwhm
    if np.count_nonzero((once >= low) & (once <= high)) < 7:  # at least seven energies
        first, last = max(top - 3, 0), min(top + 3, once.size - 1)
        low, high = min(low, float(once[first])), max(high, float(once[last]))
    line_model = pf.FitModel(background="linear", fit_range=(low, high))
    pf.initialize_background(line_model, xs, ys)
    base = line_model.offset.value + line_model.slope.value * (center - low)
    model = (
        line_model
        if binding_energy is None
        else pf.FitModel(
            background="shirley", binding_energy=bool(binding_energy), fit_range=(low, high)
        )
    )
    model.components.append(
        pf.Component(
            name="line", shape="voigt",
            position=pf.Parameter(center),
            height=pf.Parameter(max(float(smooth[top]) - base, prominence / 2.0)),
            fwhm_g=pf.Parameter(0.9 * fwhm), fwhm_l=pf.Parameter(0.15 * fwhm),
        )
    )
    if model is not line_model:
        pf.initialize_background(model, xs, ys)  # the Shirley step from the peak
    try:
        result = pf.fit_model(model, xs, ys, position_window=fwhm)
    except ValueError as exc:
        raise ValueError(f"The peak at {center:.2f} eV could not be fitted: {exc}") from exc
    line = result.model.components[0]
    position = float(line.position.value)
    # (That of a shoulder slides toward the line beside it, to where none is.)
    if not abs(position - center) <= fwhm / 2.0 or line.height.value <= 0:
        raise ValueError(f"The peak at {center:.2f} eV could not be fitted.")
    error = line.position.error
    error = float(error) if error is not None and math.isfinite(error) else None
    return FoundLine(position, error, fwhm)


def data_lines(
    x, y, axis: str = "binding", *, search: float = SEARCH_EV
) -> list[tuple[str, float, float | None]]:
    """The lines of a curve without a fit, as (name, position, error): on a
    binding-energy axis each calibration line of the XPS table that is
    found within ± ``search`` of its energy, then the strongest peak of the
    curve (unless it is one of those). ``axis``: "binding", "kinetic" or
    "xas" (no Shirley background)."""
    xs, ys = _sorted_curve(x, y)
    if xs.size < 5:
        return []
    shirley = {"binding": True, "kinetic": False}.get(axis)
    lines: list[tuple[str, float, float | None]] = []
    if axis == "binding":
        for element, name in REFERENCE_LINES:
            energy = reference_energy(element, name)
            if energy is None or not xs[0] - search <= energy <= xs[-1] + search:
                continue
            try:
                found = find_line(xs, ys, energy, search=search, binding_energy=shirley)
            except ValueError:
                continue
            lines.append((f"{element} {name}", found.position, found.position_error))
    try:
        strongest = find_line(xs, ys, binding_energy=shirley)
    except ValueError:
        return lines
    if not any(abs(position - strongest.position) < strongest.fwhm / 2.0 for _n, position, _e in lines):
        lines.append((STRONGEST, strongest.position, strongest.position_error))
    return lines
