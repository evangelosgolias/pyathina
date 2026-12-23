"""Online-source XPS reference data used by the periodic-table interface."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib import resources
from functools import lru_cache
import re
import struct
from typing import Iterable

import numpy as np

from pyathina.xps_reference import (
    AUGER_XPS_LINES,
    CORE_LEVEL_OVERRIDES,
    MISSING_CORE_LINES,
    REFERENCE_SOURCES,
    YEH_LINDAU_FIRST_POINTS,
    resolve_core_level_energy,
)


LG4X_SOURCE_KEY = "lg4x_elementdata"
"""Runtime data source for the first athina XPS periodic-table interface."""


@dataclass(frozen=True)
class XPSLine:
    """Single XPS core-level or Auger reference line."""

    element: str
    transition: str
    kind: str
    binding_energy_ev: float | None
    kinetic_energy_ev: float | None
    relative_sensitivity: float | None
    source_key: str
    note: str = ""
    # Auger lines: the binding energy of the core hole that starts them (a
    # photon of less energy cannot excite the line).
    initial_binding_energy_ev: float | None = None

    def display_energy(
        self,
        *,
        kinetic_mode: bool,
        photon_energy_ev: float,
        work_function_ev: float,
    ) -> float | None:
        """Return this line in the currently requested energy convention."""

        if self.kind == "core":
            if self.binding_energy_ev is None:
                return None
            if not kinetic_mode:
                return self.binding_energy_ev
            value = photon_energy_ev - self.binding_energy_ev - work_function_ev
            return value if value >= 0.0 else None
        if self.kinetic_energy_ev is None:
            return None
        if (
            self.initial_binding_energy_ev is not None
            and self.initial_binding_energy_ev > photon_energy_ev
        ):
            return None  # its core hole is beyond the photons
        # XPS Auger energies are relative to the Fermi level: on the binding
        # scale hν − KE; the analyser measures KE − φ, as for core levels.
        if kinetic_mode:
            value = self.kinetic_energy_ev - work_function_ev
        else:
            value = photon_energy_ev - self.kinetic_energy_ev
        return value if value >= 0.0 else None

    def photoionization_cross_section(
        self, photon_energy_ev: float
    ) -> float | None:
        """Return the interpolated photoionisation cross section if available."""

        if self.kind != "core":
            return None
        return photoionization_cross_section(
            self.element,
            self.transition,
            photon_energy_ev,
        )


@dataclass(frozen=True)
class XPSElement:
    """Reference data for one chemical element."""

    symbol: str
    atomic_number: int
    core_lines: tuple[XPSLine, ...]
    auger_lines: tuple[XPSLine, ...]

    @property
    def line_count(self) -> int:
        return len(self.core_lines) + len(self.auger_lines)


def _sensitivity(factor) -> float | None:
    """A sensitivity factor of LG4X's table. It writes 0.0001 for a line that
    Al Kα cannot excite, which is none: with hard X-rays Quantify divided a Si
    1s area by it, and found 99.99 % silicon."""
    factor = float(factor)
    return None if factor == 0.0001 else factor


def _source_label(source_key: str) -> str:
    source = REFERENCE_SOURCES.get(source_key)
    return source.label if source is not None else source_key


@lru_cache(maxsize=1)
def load_xps_elements() -> tuple[XPSElement, ...]:
    """Load the bundled online LG4X XPS table.

    The source file is packaged as Python because the upstream reference is
    itself a Python table. The first two upstream pseudo-entries, ``Refresh``
    and ``Clear``, are skipped.
    """

    module = import_module("pyathina.xps_sources.elementdata_lg4x")
    raw_entries = module.ElementData().xps
    elements: list[XPSElement] = []
    atomic_number = 0
    for entry in raw_entries:
        symbol = str(entry.get("symbol", "")).strip()
        if not symbol or symbol in {"Refresh", "Clear"}:
            continue
        atomic_number += 1

        core_lines: list[XPSLine] = []
        alka = entry.get("alka", {})
        for transition, be, rsf in zip(
            alka.get("trans", []),
            alka.get("be", []),
            alka.get("rsf", []),
        ):
            resolved = resolve_core_level_energy(symbol, str(transition), float(be))
            override = CORE_LEVEL_OVERRIDES.get((symbol, str(transition)))
            source_key = override.source_key if override else LG4X_SOURCE_KEY
            note = override.note if override else _source_label(LG4X_SOURCE_KEY)
            core_lines.append(
                XPSLine(
                    element=symbol,
                    transition=str(transition),
                    kind="core",
                    binding_energy_ev=float(resolved) if resolved is not None else None,
                    kinetic_energy_ev=None,
                    relative_sensitivity=_sensitivity(rsf),
                    source_key=source_key,
                    note=note,
                )
            )

        missing = MISSING_CORE_LINES.get(symbol)
        if missing is not None:
            partner = next(
                index for index, line in enumerate(core_lines)
                if line.transition[:2] == missing.orbital[:2]
            )
            if missing.orbital > core_lines[partner].transition:
                partner += 1  # 4d5/2 after 4d3/2, as the others
            core_lines.insert(
                partner,
                XPSLine(
                    element=symbol,
                    transition=missing.orbital,
                    kind="core",
                    binding_energy_ev=missing.value_ev,
                    kinetic_energy_ev=None,
                    relative_sensitivity=missing.relative_sensitivity,
                    source_key=missing.source_key,
                    note=missing.note,
                ),
            )

        auger_lines: list[XPSLine] = []
        aes = entry.get("aes", {})
        core_energies = {line.transition: line.binding_energy_ev for line in core_lines}
        lg4x_families = {str(transition) for transition in aes.get("trans", [])}
        for transition, ke, rsf in zip(
            aes.get("trans", []),
            aes.get("ke", []),
            aes.get("rsf", []),
        ):
            measured = AUGER_XPS_LINES.get((symbol, str(transition)))
            if measured:
                # LG4X's sensitivity belongs to the one line it lists (Ag MNN at
                # 351 eV is M5N45N45): only the measured line nearest to it keeps it.
                nearest = min(measured, key=lambda line: abs(line.kinetic_energy_ev - float(ke)))
                for line in measured:
                    auger_lines.append(
                        _measured_auger_line(
                            symbol, line, _sensitivity(rsf) if line is nearest else None, core_energies
                        )
                    )
                continue
            auger_lines.append(
                XPSLine(
                    element=symbol,
                    transition=f"{transition} (AES)",
                    kind="auger",
                    binding_energy_ev=None,
                    kinetic_energy_ev=float(ke),
                    relative_sensitivity=_sensitivity(rsf),
                    source_key=LG4X_SOURCE_KEY,
                    note=(
                        "Electron-beam AES energy (derivative spectrum, vacuum level; "
                        "Mroczkowski and Lichtman 1985, via LG4X): approximate, a few eV "
                        "from the XPS peak; no XPS value was found."
                    ),
                    initial_binding_energy_ev=_initial_hole_energy(
                        str(transition), core_energies, float(ke)
                    ),
                )
            )
        # Measured lines LG4X has no family for (Au N67VV, Pb and Bi N6O45O45).
        for (key_symbol, family), measured in AUGER_XPS_LINES.items():
            if key_symbol == symbol and family not in lg4x_families:
                for line in measured:
                    auger_lines.append(_measured_auger_line(symbol, line, None, core_energies))

        elements.append(
            XPSElement(
                symbol=symbol,
                atomic_number=atomic_number,
                core_lines=tuple(core_lines),
                auger_lines=tuple(auger_lines),
            )
        )
    return tuple(elements)


@lru_cache(maxsize=1)
def xps_element_map() -> dict[str, XPSElement]:
    """Return XPS elements keyed by chemical symbol."""

    return {element.symbol: element for element in load_xps_elements()}


def selected_xps_lines(
    symbols: Iterable[str],
    *,
    include_core: bool = True,
    include_auger: bool = True,
) -> list[XPSLine]:
    """Return all requested XPS lines for the selected element symbols."""

    elements = xps_element_map()
    lines: list[XPSLine] = []
    for symbol in symbols:
        element = elements.get(str(symbol))
        if element is None:
            continue
        if include_core:
            lines.extend(element.core_lines)
        if include_auger:
            lines.extend(element.auger_lines)
    return lines


@dataclass(frozen=True)
class PhotoionizationCurve:
    """Photon-energy dependent photoionisation cross-section curve."""

    element: str
    orbital: str
    photon_energy_ev: np.ndarray
    cross_section: np.ndarray
    source_key: str = "yeh_lindau_1985"


class _IBWTable:
    """Minimal Igor Binary Wave reader for bundled numeric XPS tables."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        header = struct.unpack("<hh15i", data[:64])
        ints = header[2:]
        self.wfm_size = ints[0]
        self.formula_size = ints[1]
        self.note_size = ints[2]
        self.data_units_size = ints[3]
        self.dim_units_sizes = ints[4:8]
        self.dim_label_sizes = ints[8:12]
        wave_offset = 64
        self.npnts = struct.unpack(
            "<i", data[wave_offset + 12 : wave_offset + 16]
        )[0]
        self.wave_type = struct.unpack(
            "<h", data[wave_offset + 16 : wave_offset + 18]
        )[0]
        raw_dims = struct.unpack("<6i", data[wave_offset + 56 : wave_offset + 80])
        positives = [value for value in raw_dims if value > 0]
        self.shape = ()
        for start in range(len(positives)):
            candidate = tuple(positives[start:])
            if candidate and int(np.prod(candidate)) == self.npnts:
                self.shape = candidate
                break
        if not self.shape:
            raise ValueError("Could not determine Igor wave shape.")

    def array(self) -> np.ndarray:
        dtype = {2: "<f4", 4: "<f8"}.get(self.wave_type)
        if dtype is None:
            raise ValueError(f"Unsupported Igor numeric wave type {self.wave_type}.")
        return np.frombuffer(
            self.data,
            dtype=dtype,
            count=self.npnts,
            offset=64 + 320,
        ).copy().reshape(self.shape, order="F")

    def dim_labels(self, dimension: int) -> list[str]:
        offset = (
            64
            + self.wfm_size
            + self.formula_size
            + self.note_size
            + self.data_units_size
            + sum(self.dim_units_sizes)
        )
        blocks: list[list[str]] = []
        for size in self.dim_label_sizes:
            if size:
                labels = [
                    self.data[offset + idx : offset + idx + 32]
                    .split(b"\0")[0]
                    .decode("latin1", "replace")
                    .strip()
                    for idx in range(0, size, 32)
                ]
                blocks.append(labels)
                offset += size
            else:
                blocks.append([])
        labels = blocks[dimension]
        return labels[1 : 1 + self.shape[dimension]] if labels else []


def _subshell_from_transition(transition: str) -> tuple[str, float]:
    transition = str(transition).strip()
    factors = (
        ("p1/2", "p", 1.0 / 3.0),
        ("p3/2", "p", 2.0 / 3.0),
        ("d3/2", "d", 2.0 / 5.0),
        ("d5/2", "d", 3.0 / 5.0),
        ("f5/2", "f", 3.0 / 7.0),
        ("f7/2", "f", 4.0 / 7.0),
    )
    for suffix, replacement, factor in factors:
        if transition.endswith(suffix):
            return transition[: -len(suffix)] + replacement, factor
    return transition, 1.0


@lru_cache(maxsize=1)
def photoionization_curves() -> dict[tuple[str, str], PhotoionizationCurve]:
    """Load bundled Yeh-Lindau photoionisation cross-section curves."""

    path = resources.files("pyathina.xps_sources").joinpath(
        "ATH_PhCrossSectionTable.ibw"
    )
    table = _IBWTable(path.read_bytes())
    values = table.array()
    labels = table.dim_labels(1)
    curves: dict[tuple[str, str], PhotoionizationCurve] = {}
    label_to_index = {label: idx for idx, label in enumerate(labels)}
    for label in labels:
        if not label.endswith("_E"):
            continue
        base = label[:-2]
        cs_label = f"{base}_CS"
        cs_index = label_to_index.get(cs_label)
        if cs_index is None:
            continue
        split_at = next(
            (idx for idx, char in enumerate(base) if char.isdigit()),
            len(base),
        )
        element = base[:split_at]
        orbital = base[split_at:]
        energy = values[:, label_to_index[label]].astype(float)
        cross_section = values[:, cs_index].astype(float)
        valid = np.isfinite(energy) & np.isfinite(cross_section) & (energy > 0)
        if not np.any(valid):
            continue
        energy, cross_section = energy[valid], cross_section[valid]
        first = YEH_LINDAU_FIRST_POINTS.get((element, orbital))
        if first is not None:  # in place of the table's first value
            energy, cross_section = (
                np.concatenate([column, rest[1:]])
                for column, rest in zip(zip(*first), (energy, cross_section))
            )
        curves[(element, orbital)] = PhotoionizationCurve(
            element=element,
            orbital=orbital,
            photon_energy_ev=energy,
            cross_section=cross_section,
        )
    return curves


def photoionization_curve(
    element: str, transition: str
) -> tuple[PhotoionizationCurve, float] | None:
    """Return the source curve and spin-orbit factor for a core transition."""

    orbital, factor = _subshell_from_transition(transition)
    curve = photoionization_curves().get((str(element), orbital))
    if curve is None:
        return None
    return curve, factor


def photoionization_cross_section(
    element: str,
    transition: str,
    photon_energy_ev: float,
) -> float | None:
    """Interpolate the photoionisation cross section for a core transition."""

    result = photoionization_curve(element, transition)
    if result is None:
        return None
    curve, factor = result
    energies = curve.photon_energy_ev
    if photon_energy_ev < float(np.nanmin(energies)) or photon_energy_ev > float(
        np.nanmax(energies)
    ):
        return None
    return float(np.interp(photon_energy_ev, energies, curve.cross_section) * factor)


__all__ = [
    "LG4X_SOURCE_KEY",
    "XPSElement",
    "XPSLine",
    "load_xps_elements",
    "PhotoionizationCurve",
    "photoionization_cross_section",
    "photoionization_curve",
    "photoionization_curves",
    "selected_xps_lines",
    "xps_element_map",
]


_SUBSHELLS = {
    "K": ("1s",),
    "L": ("2s", "2p1/2", "2p3/2"),
    "M": ("3s", "3p1/2", "3p3/2", "3d3/2", "3d5/2"),
    "N": ("4s", "4p1/2", "4p3/2", "4d3/2", "4d5/2", "4f5/2", "4f7/2"),
    "O": ("5s", "5p1/2", "5p3/2", "5d3/2", "5d5/2"),
}


def _measured_auger_line(symbol: str, line, rsf: float | None, core_energies: dict) -> XPSLine:
    return XPSLine(
        element=symbol,
        transition=line.transition,
        kind="auger",
        binding_energy_ev=None,
        kinetic_energy_ev=float(line.kinetic_energy_ev),
        relative_sensitivity=rsf,
        source_key=line.source_key,
        note=f"XPS, Fermi level: {line.state} ({line.url})",
        initial_binding_energy_ev=_initial_hole_energy(
            line.transition, core_energies, float(line.kinetic_energy_ev)
        ),
    )


def _initial_hole_energy(
    transition: str, core_energies: dict, kinetic_energy_ev: float | None = None
) -> float | None:
    """The binding energy of the core hole an Auger transition starts from
    ("L3M45M45" → 2p3/2; "M45N23V" → the lower of 3d3/2 and 3d5/2; "KLL" →
    1s; "MNN" → the shell's lowest level), or None when the table lacks it.

    An Auger electron leaves with less energy than its initial hole's binding
    energy (both relative to the Fermi level), so only levels deeper than
    ``kinetic_energy_ev`` can start it: LG4X's lanthanide "NOO" lines start
    from 4d, not 4f, and its Au to Pb "NOO" lines at 239 to 249 eV need a
    4d hole."""
    match = re.match(r"([KLMNO])(\d*)", str(transition).strip())
    if match is None:
        return None
    shell = _SUBSHELLS[match.group(1)]
    digits = match.group(2)
    chosen = [shell[int(d) - 1] for d in digits if 0 < int(d) <= len(shell)] if digits else list(shell)
    energies = [core_energies.get(level) for level in chosen]
    energies = [float(value) for value in energies if value is not None]
    if kinetic_energy_ev is not None:
        energies = [value for value in energies if value > kinetic_energy_ev]
    return min(energies) if energies else None
