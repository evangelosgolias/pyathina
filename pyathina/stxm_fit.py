"""STXM: maps of known spectra in an OD stack (a reference fit, as the stack
fit of aXis2000).

The OD spectrum of each pixel is fitted as a sum of reference spectra,

    OD(E) = Σ c_k R_k(E)  (+ a constant, if asked),

by least squares, the amounts c_k not negative unless asked otherwise. The
result is one map per reference (its c_k) and a map of the residual (the
root mean square of OD − fit over the energies fitted).

What a map means depends on its reference:

* ``od1``: the OD of 1 nm of the material (aXis2000's OD1 spectra): the
  map is the thickness in nm;
* ``mass``: the mass absorption coefficient μ/ρ in cm²/g (tables such as
  CXRO's), with the density ρ in g/cm³: the OD of 1 nm is μ/ρ · ρ · 10⁻⁷,
  so the map is again the thickness in nm;
* ``od``: any OD spectrum, such as the OD spectrum of an area of the stack
  with only that material: the map is how much of it there is (1 = as much
  as in that area).

References are read from text files (two columns: energy and value) or
taken from 1D datasets, and may be shifted in energy (a reference measured
on another beamline is often off by a few tenths of an eV). They are
interpolated at the stack's energies; energies outside the range of a
reference are left out of the fit, and so are those beside an energy at which
it has no reading: a line over the gap took the peak away.
Pixels with no value at an energy fitted (a border left by drift
correction) have no value in the maps.
"""

from __future__ import annotations

import itertools
import re
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import xarray as xr

from pyathina.formatting import name_part
from pyathina.models import ImageStack
from pyathina.stxm import STXM_METADATA_KEY
from pyathina.text_spectra import (
    WRITTEN_OUT,
    find_columns,
    own_export,
    plain_signs,
    read_lines,
    read_text_spectra,
    whole_records,
)

REFERENCE_FIT_KIND = "reference fit"
REFERENCE_KINDS = {
    "od1": "OD of 1 nm",
    "mass": "μ/ρ (cm²/g) and density",
    "od": "OD spectrum",
}
NM_PER_CM = 1e7
# Up to this many references the non-negative fit tries every set of
# references at once, for all pixels together (exact, and fast); with more,
# the pixels that need it are fitted one by one.
SUBSET_LIMIT = 6
PIXELS_PER_BLOCK = 16384

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
# A line with an energy whose reading is missing: "285,", "285 nan", "285;N/A;3".
_NO_READING = "[+-]?nan|[+-]?inf(?:inity)?|n/?a|null|none|-+"
# (280,100, is a pair with a comma behind it, not 280.1 without a value.)
_ENERGY = r"""["']?([+-]?\d+(?:\.\d+|,\d+(?!["']?\s*,))?(?:[eE][+-]?\d+)?)["']?"""
_MISSING = re.compile(
    _ENERGY +
    rf"""(?:(?:\s*[,;\t]\s*|\s+)["']?(?:{_NO_READING})["']?(?:[\s,;].*)?|\s*[,;\t]\s*(?:["']{{2}})?\s*(?:[,;].*)?)""",
    re.IGNORECASE,
)


@dataclass(eq=False)
class Reference:
    """A known spectrum: ``values`` at ``energies`` (eV, as the stack). Given
    with values that are not finite, it keeps their energies as ``missing``."""

    name: str
    energies: np.ndarray
    values: np.ndarray
    kind: str = "od"
    density: float | None = None  # g/cm³, for "mass"
    source: str = ""  # the file or the dataset it came from
    shift: float = 0.0  # eV added to its energies
    missing: np.ndarray = field(init=False)  # energies between the others without a reading

    def __post_init__(self) -> None:
        self.energies, self.values, self.missing = _clean_spectrum(self.energies, self.values)
        if self.kind not in REFERENCE_KINDS:
            raise ValueError(f"Unknown kind of reference: {self.kind!r}")
        self.shift = float(self.shift)
        if not np.isfinite(self.shift):
            raise ValueError(f"{self.name}: the energy shift is not a number.")
        if self.kind == "mass":
            density = float(self.density) if self.density is not None else float("nan")
            if not (np.isfinite(density) and density > 0.0):
                raise ValueError(f"{self.name}: give the density (g/cm³) of the material.")
            self.density = density

    @property
    def units(self) -> str:
        """The units of its map: nm, or none for an OD spectrum."""
        return "nm" if self.kind in ("od1", "mass") else ""

    def od_values(self) -> np.ndarray:
        """The OD the map's unit gives (per nm, or the spectrum itself)."""
        if self.kind == "mass":
            return self.values * float(self.density) / NM_PER_CM
        return self.values

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """Its energies and values as given, with nan where a reading is missing."""
        energies = np.append(self.energies, self.missing)
        values = np.append(self.values, np.full(self.missing.size, np.nan))
        order = np.argsort(energies)
        return energies[order], values[order]

    def missing_text(self, units: str = "") -> str:
        """What to say of its missing readings; "" without one."""
        if not self.missing.size:
            return ""
        shown = [f"{value:g}" for value in self.missing + self.shift]
        where = ", ".join(shown) if len(shown) < 4 else f"{len(shown)} energies from {shown[0]} to {shown[-1]}"
        return f"{self.name} has no value at {where}{f' {units}' if units else ''}: left out of the fit."

    def at(self, energies) -> np.ndarray:
        """Its OD at ``energies`` (with its shift); NaN outside its range and
        beside a missing reading."""
        energies = np.asarray(energies, dtype=np.float64) - self.shift
        known, values = self.energies, self.od_values()
        result = np.interp(energies, known, values)
        # 708.2 − 0.3 is above 707.9 by the rounding of the computer: such an
        # end is in the range (also when a file holds it in single precision).
        first, last = float(known[0]), float(known[-1])
        rounding = 1e-7 * max(abs(first), abs(last))
        outside = (energies < first - rounding) | (energies > last + rounding)
        if self.missing.size:
            above = np.clip(np.searchsorted(known, energies), 1, known.size - 1)
            low, high = known[above - 1], known[above]
            gap = np.searchsorted(self.missing, high) > np.searchsorted(self.missing, low)
            outside |= gap & (energies > low + rounding) & (energies < high - rounding)
        result[outside] = np.nan
        return result

    def record(self) -> dict:
        """What a map remembers of it, its spectrum too (as given, before
        the shift), so that the fit can be made again."""
        record = {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "energy_range": [float(self.energies[0]), float(self.energies[-1])],
            "points": int(self.energies.size),
            # In the unit of the energies (the map's z_units): "shift_eV"
            # held a keV stack's shift in keV.
            "shift": self.shift,
        }
        if self.kind == "mass":
            record["density_g_cm3"] = float(self.density)
        energies, values = self.points()
        record["spectrum"] = {
            "energies": [float(value) for value in energies],
            "values": [float(value) if np.isfinite(value) else None for value in values],
        }
        return record

    @classmethod
    def from_record(cls, record: dict) -> Reference:
        """The reference a map's record describes (``record()``)."""
        spectrum = record.get("spectrum") or {}
        return cls(
            name=str(record.get("name") or "reference"),
            energies=np.asarray(spectrum.get("energies", []), dtype=np.float64),
            values=np.asarray(spectrum.get("values", []), dtype=np.float64),
            kind=str(record.get("kind") or "od"),
            density=record.get("density_g_cm3"),
            source=str(record.get("source") or ""),
            shift=float(record.get("shift", record.get("shift_eV")) or 0.0),
        )


def _clean_spectrum(energies, values) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite points in rising energy (repeated energies averaged), and the
    energies between them that have no value."""
    x = np.asarray(energies, dtype=np.float64).reshape(-1)
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("A reference needs one value per energy.")
    keep = np.isfinite(x) & np.isfinite(y)
    empty = np.unique(x[np.isfinite(x) & ~keep])
    x, y = x[keep], y[keep]
    unique, inverse = np.unique(x, return_inverse=True)
    if unique.size < 2:
        raise ValueError("A reference needs at least two energies.")
    if unique.size != x.size:
        y = np.bincount(inverse, weights=y) / np.bincount(inverse)
    else:
        y = y[np.argsort(x, kind="stable")]
    empty = empty[(empty > unique[0]) & (empty < unique[-1]) & ~np.isin(empty, unique)]
    return unique, y, empty


def _two_numbers(line: str, cells: list[str]) -> tuple[float, float] | None:
    """The first two numbers of a line, or None: of its ``cells``, where the
    columns of the file are known, or else by itself. Between them spaces,
    tabs, commas or semicolons; with spaces, tabs or semicolons the numbers
    may have a decimal comma (``700,5;0,12``, as spreadsheets in many
    countries save them)."""
    line = plain_signs(line).strip()
    for parts in (
        [cell.strip("\"'").replace(",", ".") for cell in cells if cell],
        [part.replace(",", ".") for part in re.split(r"[\s;]+", line) if part],
        [part for part in re.split(r"[\s,;]+", line) if part],
    ):
        if len(parts) >= 2 and _NUMBER.match(parts[0]) and _NUMBER.match(parts[1]):
            return float(parts[0]), float(parts[1])
    return None


def read_reference_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The energies and values of a reference spectrum in a text file: the
    first two numbers of each line (``_two_numbers``); lines that do not
    start with two numbers (titles, column names, comments) are left out.
    Whether 1.600 is 1.6 or 1600 is for the whole file to say
    (text_spectra.find_columns). Lines with an energy but no value (empty,
    nan, N/A) are kept, with nan for it: in 700,5;N/A the decimal comma would
    part 700 from 5. ValueError when there are not two lines with both."""
    path = Path(path)
    own = own_export(path)
    if own is not None:
        x, y = own.x, own.columns[0][2]
        if np.count_nonzero(np.isfinite(y)) >= 2:
            return x, y
    with suppress(ValueError):
        # A column of energies for each spectrum: the first of them, and not
        # the next one's numbers where that one is longer.
        spectra = read_text_spectra(path)
        if spectra.own_x:
            return spectra.x, spectra.columns[0][2]
    lines = whole_records(read_lines(path)).lines
    found = find_columns(lines)
    energies, values = [], []
    for index, line in enumerate(lines):
        cells = []
        # (Not by commas without quotes: here they can be decimal commas.)
        if found and ('"' in line or (found.separator != "," and WRITTEN_OUT.search(line))):
            cells = found.cells[index]
        text = plain_signs(line).strip(" \r\n")
        empty = _MISSING.fullmatch(text)
        numbers = _two_numbers(line, cells) if empty is None else None
        if numbers is None and energies:  # (above the first it can say how many follow)
            empty = empty or re.fullmatch(_ENERGY, text)
        if empty:
            numbers = float(empty.group(1).replace(",", ".")), np.nan
        if numbers is not None:
            energies.append(numbers[0])
            values.append(numbers[1])
    if np.count_nonzero(np.isfinite(values)) < 2:
        raise ValueError(f"{path.name} holds no spectrum: two numbers per line (energy, value).")
    return np.asarray(energies), np.asarray(values)


def reference_from_file(path: str | Path, *, kind: str = "od", density=None, name: str = "") -> Reference:
    path = Path(path)
    energies, values = read_reference_file(path)
    return Reference(
        name=name or path.stem, energies=energies, values=values,
        kind=kind, density=density, source=str(path),
    )


@dataclass(eq=False)
class ReferenceFit:
    """The result: one map per reference, the offset (with ``offset``) and
    the residual, rows × columns each."""

    maps: np.ndarray  # references × rows × columns
    residual: np.ndarray
    offset: np.ndarray | None
    used: np.ndarray  # the stack's energies fitted (bool)
    references: list[Reference] = field(default_factory=list)
    nonnegative: bool = True
    pixels_without_value: int = 0
    errors: np.ndarray | None = None  # as maps: the standard error of each amount
    energies_chosen: tuple[float, float] | None = None  # None: all


def design_matrix(energies, references: list[Reference]) -> tuple[np.ndarray, np.ndarray]:
    """The references at the stack's energies (energies × references) and
    which energies all of them cover."""
    if not references:
        raise ValueError("Add at least one reference spectrum.")
    energies = np.asarray(energies, dtype=np.float64)
    columns = np.column_stack([reference.at(energies) for reference in references])
    used = np.all(np.isfinite(columns), axis=1) & np.isfinite(energies)
    return columns, used


def fit_design(
    energies,
    references: list[Reference],
    *,
    offset: bool = False,
    energy_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The matrix of the fit (the references at the energies fitted, and a
    column of ones with ``offset``) and which of ``energies`` are fitted;
    ValueError, saying why, when the references cannot be fitted there."""
    energies = np.asarray(energies, dtype=np.float64).reshape(-1)
    columns, used = design_matrix(energies, references)
    if energy_range is not None:
        low, high = sorted(float(value) for value in energy_range)
        used &= (energies >= low) & (energies <= high)
    count = len(references) + (1 if offset else 0)
    if np.count_nonzero(used) <= count:
        raise ValueError(
            f"The fit needs more energies than unknowns ({count}): "
            f"{np.count_nonzero(used)} of the stack's energies lie in the range of every reference"
            + (" and in the energies chosen." if energy_range is not None else ".")
        )
    design = columns[used]
    if offset:
        design = np.column_stack([design, np.ones(design.shape[0])])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError(
            "The references are too much alike at these energies to tell them apart "
            "(one is a multiple or a sum of others"
            + (", or of the offset)." if offset else ").")
        )
    return design, used


def fit_references(
    od,
    energies,
    references: list[Reference],
    *,
    nonnegative: bool = True,
    offset: bool = False,
    energy_range: tuple[float, float] | None = None,
    energies_chosen: tuple[float, float] | None = None,
    errors: bool = False,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ReferenceFit:
    """Fit every pixel of ``od`` (energies × rows × columns) with the
    references (see the module). ``energy_range`` limits the energies
    fitted; ``energies_chosen`` are its ends as the maps keep them, without what
    the window adds for its boxes' rounding. ``errors`` adds the standard error of each amount
    (:func:`amount_errors`). ``progress(done, total)`` follows the pixels;
    ``cancelled()`` true stops the work (InterruptedError)."""
    stack = np.asarray(od)
    if stack.ndim != 3:
        raise ValueError("The OD stack needs energies, rows and columns.")
    energies = np.asarray(energies, dtype=np.float64).reshape(-1)
    if energies.size != stack.shape[0]:
        raise ValueError("The stack needs one energy per layer.")
    design, used = fit_design(energies, references, offset=offset, energy_range=energy_range)
    _layers, rows, cols = stack.shape
    pixels = rows * cols
    flat = stack.reshape(stack.shape[0], pixels)
    layers = np.flatnonzero(used)
    amounts = np.full((design.shape[1], pixels), np.nan)
    residual = np.full(pixels, np.nan)
    uncertain = np.full((len(references), pixels), np.nan) if errors else None
    without_value = 0
    for start in range(0, pixels, PIXELS_PER_BLOCK):
        if cancelled is not None and cancelled():
            raise InterruptedError("The reference fit was stopped.")
        stop = min(start + PIXELS_PER_BLOCK, pixels)
        values = flat[layers, start:stop].astype(np.float64)
        good = np.all(np.isfinite(values), axis=0)
        without_value += int(np.count_nonzero(~good))
        if np.any(good):
            block = values[:, good]
            if nonnegative:
                solved = _nonnegative(design, block, free_last=offset)
            else:
                solved = np.linalg.lstsq(design, block, rcond=None)[0]
            amounts[:, start:stop][:, good] = solved
            residual[start:stop][good] = np.sqrt(np.mean((design @ solved - block) ** 2, axis=0))
            if uncertain is not None:
                uncertain[:, start:stop][:, good] = amount_errors(design, block)[: len(references)]
        if progress is not None:
            progress(stop, pixels)
    maps = amounts[: len(references)].reshape(len(references), rows, cols)
    return ReferenceFit(
        maps=maps,
        residual=residual.reshape(rows, cols),
        offset=amounts[-1].reshape(rows, cols) if offset else None,
        used=used,
        references=list(references),
        nonnegative=bool(nonnegative),
        pixels_without_value=without_value,
        errors=None if uncertain is None else uncertain.reshape(len(references), rows, cols),
        energies_chosen=energies_chosen or energy_range,
    )


def amount_errors(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The standard errors of the amounts fitted to ``values`` (spectra in
    columns), from how far the points lie from the fit. Counted light has a
    noise that grows with the OD, its variance as e^OD: the noise at each energy is taken in that proportion.
    (As even as least squares takes it, the errors came out up to 2.7 times too
    small at a strong edge.) Of the fit without a limit at 0: how far noise
    alone moves an amount, one cut to 0 too. (From a fit that a limit holds off
    the points, the misfit was no noise: up to twice the error.)"""
    inverse = np.linalg.pinv(design)
    left = np.clip(1.0 - np.einsum("ij,ji->i", design, inverse), 0.0, None)
    fitted = design @ (inverse @ values)
    share = np.exp(fitted - fitted.max(axis=0))
    scale = np.sum((fitted - values) ** 2, axis=0) / (left @ share)
    return np.sqrt(scale * (inverse**2 @ share))


def _nonnegative(design: np.ndarray, values: np.ndarray, *, free_last: bool) -> np.ndarray:
    """Least squares with the amounts ≥ 0 (the last one free with
    ``free_last``: the offset), for many spectra (columns of ``values``)."""
    count = design.shape[1]
    constrained = count - 1 if free_last else count
    solved = np.linalg.lstsq(design, values, rcond=None)[0]
    feasible = np.all(solved[:constrained] >= 0.0, axis=0)
    if np.all(feasible):
        return solved
    todo = np.flatnonzero(~feasible)
    if constrained <= SUBSET_LIMIT:
        # The non-negative solution is the least-squares one of the
        # references it uses: try every set, keep the best that is not
        # negative.
        part = values[:, todo]
        best = np.zeros((count, todo.size))
        best_misfit = np.full(todo.size, np.inf)
        free = [count - 1] if free_last else []
        for size in range(0, constrained):
            for subset in itertools.combinations(range(constrained), size):
                chosen = list(subset) + free
                trial = np.zeros((count, todo.size))
                if chosen:
                    trial[chosen] = np.linalg.lstsq(design[:, chosen], part, rcond=None)[0]
                ok = np.all(trial[:constrained] >= 0.0, axis=0)
                misfit = np.sum((design @ trial - part) ** 2, axis=0)
                better = ok & (misfit < best_misfit)
                best[:, better] = trial[:, better]
                best_misfit[better] = misfit[better]
        solved[:, todo] = best
        return solved
    for index in todo:
        solved[:, index] = _nonnegative_one(design, values[:, index], free_last=free_last)
    return solved


def _nonnegative_one(design: np.ndarray, values: np.ndarray, *, free_last: bool) -> np.ndarray:
    """``_nonnegative`` for one spectrum (scipy's NNLS; the offset as two
    amounts ≥ 0, up and down)."""
    from scipy.optimize import lsq_linear, nnls

    matrix = np.column_stack([design, -design[:, -1]]) if free_last else design
    try:
        found = nnls(matrix, values, maxiter=50 * matrix.shape[1])[0]
    except RuntimeError:  # out of iterations: the bounded solver instead
        low = np.zeros(design.shape[1])
        if free_last:
            low[-1] = -np.inf
        return lsq_linear(design, values, bounds=(low, np.inf), method="bvls").x
    if free_last:
        return np.append(found[:-2], found[-2] - found[-1])
    return found


def _map_names(fit: ReferenceFit) -> list[str]:
    """A dataset name per reference, none twice and none the name of the
    offset or residual map."""
    return _free_names([_map_name(reference.name) for reference in fit.references], _other_names(fit))


def _error_names(fit: ReferenceFit) -> list[str]:
    """A dataset name per map of errors: ``<map>_error``, or with a number
    where a map has that name."""
    names = _map_names(fit)
    return _free_names([f"{name}_error" for name in names], _other_names(fit) | set(names))


def _other_names(fit: ReferenceFit) -> set[str]:
    return {"residual"} | ({"offset"} if fit.offset is not None else set())


def _free_names(bases: list[str], taken: set[str]) -> list[str]:
    """``bases`` with a number where a name is taken, none twice."""
    taken, names = set(taken), []
    for base in bases:
        name, number = base, 2
        while name in taken:
            name, number = f"{base}_{number}", number + 1
        taken.add(name)
        names.append(name)
    return names


def _map_name(name: str) -> str:
    return name_part(name) or "reference"


def _long_name(reference: Reference) -> str:
    return "thickness" if reference.units == "nm" else f"amount of {reference.name}"


def reference_fit_stacks(
    stack: ImageStack, fit: ReferenceFit, *, source: dict | None = None
) -> list[ImageStack]:
    """The maps as one-layer stacks: one per reference (``<name>``, in nm
    or as a share of the reference), its error (``<name>_error``) when the
    fit has them, the offset, and ``residual``; each remembers the fit under
    ``STXM_METADATA_KEY`` (``source``: what the OD stack was, by default its
    name)."""
    energies = np.asarray(stack.z_coords, dtype=np.float64)
    fitted = energies[fit.used]
    record = {
        "kind": REFERENCE_FIT_KIND,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": dict(source) if source else {"name": stack.name},
        "references": [reference.record() for reference in fit.references],
        "nonnegative": fit.nonnegative,
        "offset": fit.offset is not None,
        "errors": fit.errors is not None,
        "energies_fitted": int(fit.used.sum()),
        "energy_range": [float(fitted.min()), float(fitted.max())],
        # Not the same: of "all" only those that every reference covers are fitted.
        "energies_chosen": None if fit.energies_chosen is None else [float(end) for end in fit.energies_chosen],
        "z_units": str(stack.axis_units("z") or ""),
        "pixels_without_value": int(fit.pixels_without_value),
    }
    data = stack.data_array
    z = data.coords["z"]
    z_value = float(fitted.max())

    def one(values, name: str, long_name: str, units: str, what: str) -> ImageStack:
        attrs = dict(data.attrs)
        attrs.update(long_name=long_name, units=units)
        attrs[STXM_METADATA_KEY] = dict(record, map=what)
        data_array = xr.DataArray(
            np.asarray(values, dtype=np.float32)[None],
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(np.array([z_value]), dims=("z",), attrs=dict(z.attrs)),
                "y": data.coords["y"].copy(deep=True),
                "x": data.coords["x"].copy(deep=True),
            },
            attrs=attrs,
            name=data.name,
        )
        return ImageStack.from_xarray(data_array, name=name)

    stacks = []
    for reference, values, name in zip(fit.references, fit.maps, _map_names(fit)):
        stacks.append(one(values, name, _long_name(reference), reference.units, reference.name))
    if fit.errors is not None:
        for reference, values, name in zip(fit.references, fit.errors, _error_names(fit)):
            stacks.append(one(
                values, name, f"standard error of the {_long_name(reference)}", reference.units,
                f"error of {reference.name}",
            ))
    if fit.offset is not None:
        stacks.append(one(fit.offset, "offset", "OD offset", "", "offset"))
    stacks.append(one(fit.residual, "residual", "OD residual (RMS)", "", "residual"))
    return stacks
