"""Atomic % from the areas of fitted XPS lines.

Each fitted component is a population of atoms of one element in one
chemical state; its lines (a doublet's two) together give its area A. The
number of atoms goes as A / (σ · n), with

* σ: the photoionisation cross section of the lines the component covers
  (both lines of a doublet: the whole subshell; one line: that line), from
  athina's XPS table: Yeh and Lindau at the photon energy (synchrotron
  light), or the relative sensitivity factors for Al Kα (lab sources);
* n: a factor of the spectrum the user gives (the photon flux I₀ or the
  dwell time it was taken with), 1 by default.

The atomic % of an element is the sum of its populations over the sum of
all. The transmission of the analyser and the mean free path of the
electrons are not included: type a σ that includes them when they matter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pyathina import peak_fit as pf

SOURCES = {
    "yeh_lindau": "Yeh–Lindau (photon energy)",
    "al_ka": "Al Kα table (relative to C 1s)",
}
SIGMA_UNITS = {"yeh_lindau": "Mb", "al_ka": "C 1s = 1"}

_LINE = re.compile(r"^\s*([A-Z][a-z]?)\s*(\d)\s*([spdf])\s*(\d+/2)?")


def parse_line(name: str) -> tuple[str, str] | None:
    """The element and core level of a line name: "Fe 2p3/2" → ("Fe",
    "2p3/2"), "O 1s (OH)" → ("O", "1s"), "Au 4f" → ("Au", "4f")."""
    match = _LINE.match(str(name))
    if match is None:
        return None
    element, shell, letter, j = match.groups()
    return element, f"{shell}{letter}{j or ''}"


@dataclass
class Population:
    """One fitted component: its element, the lines it covers and their
    area; ``sigma`` (typed) replaces the table's, ``factor`` divides."""

    source: str
    name: str
    element: str
    lines: tuple[str, ...]
    area: float
    photon_energy: float | None = None
    factor: float = 1.0
    sigma: float | None = None
    include: bool = True
    uid: str = ""  # the component's: names can repeat (two chemical states)
    fit: str = ""  # its fit's key: two fits can have one name
    converged: bool = True  # False: its fit stopped before it got to the end


@dataclass
class Row:
    population: Population
    sigma: float | None
    amount: float | None  # area / (σ · factor)
    percent: float | None  # of all included amounts


@dataclass
class Quantification:
    rows: list[Row]
    elements: dict[str, float] = field(default_factory=dict)  # element → at %
    warnings: list[str] = field(default_factory=list)


def table_sigma(element: str, lines, *, source: str, photon_energy: float | None) -> float | None:
    """σ of ``lines`` (summed) from athina's XPS table; None when the table
    has no value (or no photon energy is known for Yeh–Lindau)."""
    from pyathina.xps_database import photoionization_cross_section, xps_element_map

    total = 0.0
    for line in lines:
        if source == "yeh_lindau":
            if photon_energy is None:
                return None
            value = photoionization_cross_section(element, line, float(photon_energy))
        elif source == "al_ka":
            value = _al_ka_sensitivity(xps_element_map().get(element), line)
        else:
            raise ValueError(f"Unknown cross sections: {source!r}")
        if value is None:
            return None
        total += float(value)
    return total if total > 0 else None


def _al_ka_sensitivity(element, line: str) -> float | None:
    """The Al Kα factor of a line; a whole subshell ("2p") adds its lines."""
    if element is None:
        return None
    found = [
        float(core.relative_sensitivity)
        for core in element.core_lines
        if core.relative_sensitivity is not None
        and (core.transition == line or (line[-1] in "pdf" and core.transition.startswith(line)))
    ]
    return sum(found) if found else None


def populations_from_model(
    model: pf.FitModel, source: str, *, photon_energy: float | None = None
) -> list[Population]:
    """One population per fitted line component (steps have no area). A line
    whose position lies outside the fit range is left out (its tail there is
    no measure of it), and a doublet with one such line is the other line:
    the areas are those in the range, in eV whatever the axis is in (a line
    on an axis in keV counted 1000 times less than one in eV)."""
    areas = {
        (row["component"], row["partner"]): float(row["area"]) * float(model.ev_per_unit)
        for row in pf.component_table(model)
        if row["area"] is not None and row["component"]
    }
    populations = []
    for component in model.components:
        if component.is_step or (component.uid, False) not in areas:
            continue
        found = parse_line(component.name)
        element, line = found if found else ("", "")
        lines: tuple[str, ...] = (line,) if line else ()
        name = component.name
        low, high = sorted(model.fit_range)
        inside = [low <= centre <= high for centre in pf.line_centres(model, component)]
        if not any(inside):
            continue
        # The lines there, whatever their names say: these are for the σ.
        area = sum(areas[component.uid, partner] for partner, there in zip((False, True), inside) if there)
        if component.doublet:
            partner = parse_line(component.partner_name())
            own_level = bool(line and partner and partner[0] == element and partner[1] != line)
            levels = (line, partner[1]) if own_level else _doublet_levels(line)
            if not inside[0]:  # the partner alone
                name, lines = component.partner_name(), (levels[1],) if levels else lines
            elif not inside[1]:  # the main line alone
                lines = (levels[0],) if levels else lines
            elif own_level:
                lines = levels  # Fe 2p3/2 and Fe 2p1/2
            elif line:
                lines = (_subshell(line),)  # a partner without its own level
        populations.append(
            Population(
                source=source,
                name=name,
                element=element,
                lines=lines,
                area=area,
                photon_energy=photon_energy,
                uid=component.uid,
            )
        )
    return populations


def _subshell(line: str) -> str:
    return line[:2]


def _doublet_levels(line: str) -> tuple[str, str] | None:
    """The levels of a doublet's main line and partner when only the main
    line's name gives one ("Fe 2p", or "Fe 2p3/2" with the partner "Fe 2p3/2
    (2)"): the main line is the l+½ level unless its name gives its j, the
    partner the other one. One line alone was divided by the σ of the whole
    subshell: 2/3 or 1/3 of its amount."""
    if len(line) < 2 or line[1] not in "pdf":
        return None
    l = "spdf".index(line[1])
    upper, lower = f"{2 * l + 1}/2", f"{2 * l - 1}/2"
    j = line[2:] or upper
    return _subshell(line) + j, _subshell(line) + (lower if j == upper else upper)


def main_level(component: pf.Component) -> tuple[str, str] | None:
    """The element and core level of the line at the component's position: of
    a doublet named by its subshell ("Fe 2p") the 2p3/2, else as named."""
    found = parse_line(component.name)
    levels = _doublet_levels(found[1]) if found and component.doublet else None
    return (found[0], levels[0]) if levels else found


def _single_lines(line: str) -> tuple[str, ...]:
    """The lines a name stands for: both of a doublet for "2p"."""
    return (_doublet_levels(line) or (line,)) if len(line) == 2 else (line,)


def _named(names: list[str]) -> str:
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more


def atomic_percent(
    populations: list[Population], *, source: str = "yeh_lindau", photon_energy: float | None = None
) -> Quantification:
    """The amount of each population and the atomic % of each element.
    ``photon_energy`` is used where a population has none of its own."""
    rows: list[Row] = []
    warnings: list[str] = []
    for population in populations:
        sigma = population.sigma
        if sigma is None and population.element and population.lines:
            sigma = table_sigma(
                population.element, population.lines, source=source,
                photon_energy=population.photon_energy if population.photon_energy is not None else photon_energy,
            )
        amount = None
        if sigma is not None and sigma > 0 and population.factor > 0:
            amount = float(population.area) / (float(sigma) * float(population.factor))
        elif population.include:
            warnings.append(
                f"{population.name} ({population.source}): no σ; type one to count it."
            )
        rows.append(Row(population, sigma, amount, None))
    counted = [row for row in rows if row.population.include and row.amount is not None]
    total = sum(row.amount for row in counted)
    elements: dict[str, float] = {}
    below = [row.population.name for row in counted if row.amount < 0]
    if below:
        # (One of -40 beside one of 100 gave 167 % and -67 %.)
        warnings.append(
            f"The area of {_named(below)} is below 0, which is no amount of atoms: no atomic % is given. Start "
            f"{'its height' if len(below) == 1 else 'their heights'} above 0 and fit again, or leave "
            f"{'the line' if len(below) == 1 else 'the lines'} out."
        )
    if total > 0 and not below:
        amounts: dict[str, float] = {}
        for row in counted:
            # The fraction first, so that an element alone is exactly 100 %
            # (100 · a / a can be 99.99999999999999).
            row.percent = 100.0 * (row.amount / total)
            key = row.population.element or row.population.name
            amounts[key] = amounts.get(key, 0.0) + row.amount
        elements = {key: 100.0 * (amount / total) for key, amount in amounts.items()}
    # A fit that stopped on the way has areas of no meaning (R² 0.07 gave 14 %
    # Fe for Fe2O3), and only its own window said so.
    stopped = {
        row.population.fit or row.population.source: row.population.source
        for row in counted if not row.population.converged
    }
    if stopped:
        one = len(stopped) == 1
        warnings.append(
            f"The {'fit' if one else 'fits'} {_named(list(stopped.values()))} did not converge: "
            f"the areas can be far off. Fit again, or leave {'its' if one else 'their'} lines out."
        )
    lines_seen: dict[str, set[str]] = {}
    for row in counted:
        lines_seen.setdefault(row.population.element, set()).add(_subshell(row.population.lines[0]) if row.population.lines else "")
    for element, levels in lines_seen.items():
        if element and len(levels) > 1:
            warnings.append(
                f"{element} is counted from {len(levels)} core levels ({', '.join(sorted(levels))}): "
                "leave all but one out."
            )
    # The two lines of a doublet, fitted as a component each: either gives all
    # the atoms, and together they counted them twice (Fe2O3: 57 % Fe, not 40).
    # Not with a σ typed for them, which may be the whole level's.
    levels_seen: dict[tuple[str, str, str], list[frozenset[str]]] = {}
    for row in counted:
        population = row.population
        if population.element and population.lines and population.sigma is None:
            level = (population.element, _subshell(population.lines[0]), population.fit or population.source)
            levels_seen.setdefault(level, []).append(
                frozenset(line for name in population.lines for line in _single_lines(name))
            )
    for (element, level, _fit), covered in levels_seen.items():
        if any(not first & second for first in covered for second in covered):
            lines = ", ".join(sorted(frozenset().union(*covered), reverse=True))
            warnings.append(
                f"{element} {level} is counted twice, once from each of its lines ({lines}): "
                "leave one of the two lines out."
            )
    # One level in several fits (two samples, a spectrum fitted anew) counts as
    # often: its element came out twice as large as it is.
    fits_seen: dict[tuple[str, str], dict[str, str]] = {}  # (element, level) → fit → its name
    for row in counted:
        population = row.population
        if population.element and population.lines:
            level = (population.element, _subshell(population.lines[0]))
            fits_seen.setdefault(level, {})[population.fit or population.source] = population.source
    for (element, level), fits in fits_seen.items():
        if len(fits) > 1:
            warnings.append(
                f"{element} {level} is counted from {len(fits)} fits ({_named(list(fits.values()))}): "
                "leave all but one out."
            )
    return Quantification(rows, elements, warnings)
