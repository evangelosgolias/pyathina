"""Reference-source policy for XPS element data.

The ATH XPS Igor datasets remain the primary local source for the future
periodic-table interface, but audited discrepancies are resolved in favour of
the online Python reference source from LG4X:

https://github.com/hidecode221b/LG4X/blob/master/Python/elementdata.py

The ATH binding-energy table carries the note ``https://xdb.lbl.gov``. The ATH
photoionisation cross-section table is attributed in the Igor wave note to
J. J. Yeh and I. Lindau, Atomic Data and Nuclear Data Tables 32, 1-155 (1985).

Only confirmed differences outside numerical roundoff are listed here. Small
differences within :data:`CORE_LEVEL_NUMERICAL_TOLERANCE_EV` are treated as the
same value. When a future importer encounters one of these entries, the online
value should replace the local ATH value while preserving provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


CORE_LEVEL_NUMERICAL_TOLERANCE_EV = 0.2
"""Tolerance used during ATH-vs-online core-level consistency checks."""


@dataclass(frozen=True)
class ReferenceSource:
    """Bibliographic or online source used for XPS reference data."""

    key: str
    label: str
    url: str
    note: str


@dataclass(frozen=True)
class CoreLevelOverride:
    """A binding-energy value where the audited online source supersedes ATH."""

    element: str
    orbital: str
    value_ev: float
    supersedes_ev: float
    source_key: str
    note: str

    @property
    def difference_ev(self) -> float:
        """Return ``value_ev - supersedes_ev`` for audit displays."""

        return self.value_ev - self.supersedes_ev


REFERENCE_SOURCES: Mapping[str, ReferenceSource] = {
    "ath_xdb": ReferenceSource(
        key="ath_xdb",
        label="ATH ElectronBindingEnergies Igor wave note",
        url="https://xdb.lbl.gov",
        note="Primary local ATH binding-energy source embedded in the Igor data.",
    ),
    "lg4x_elementdata": ReferenceSource(
        key="lg4x_elementdata",
        label="LG4X Python elementdata.py",
        url="https://github.com/hidecode221b/LG4X/blob/master/Python/elementdata.py",
        note=(
            "Online Python table used to resolve audited binding-energy "
            "discrepancies."
        ),
    ),
    "yeh_lindau_1985": ReferenceSource(
        key="yeh_lindau_1985",
        label="Yeh and Lindau photoionisation cross sections",
        url="https://doi.org/10.1016/0092-640X(85)90016-6",
        note=(
            "Source cited by the ATH photoionisation cross-section Igor wave: "
            "Atomic Data and Nuclear Data Tables 32, 1-155 (1985)."
        ),
    ),
}


CORE_LEVEL_OVERRIDES: Mapping[tuple[str, str], CoreLevelOverride] = {
    ("C", "1s"): CoreLevelOverride(
        element="C",
        orbital="1s",
        value_ev=284.2,
        supersedes_ev=286.0,
        source_key="lg4x_elementdata",
        note="LG4X value replaces the discrepant ATH C 1s entry.",
    ),
    # The X-ray Data Booklet's O 1s 543.1 and O 2s 41.6 eV are of O2 gas,
    # relative to the vacuum level; binding energies here are of solids,
    # relative to the Fermi level (an oxide's O 1s fitted at 530 eV was
    # calibrated by +13.1 eV against 543.1). The ATH values are those.
    ("O", "1s"): CoreLevelOverride(
        element="O",
        orbital="1s",
        value_ev=531.0,
        supersedes_ev=543.1,
        source_key="ath_xdb",
        note="Solid-state value (ATH); the XDB value 543.1 eV is O2 gas, vacuum level.",
    ),
    ("O", "2s"): CoreLevelOverride(
        element="O",
        orbital="2s",
        value_ev=23.0,
        supersedes_ev=41.6,
        source_key="ath_xdb",
        note="Solid-state value (ATH); the XDB value 41.6 eV is O2 gas, vacuum level.",
    ),
    ("Cd", "4d5/2"): CoreLevelOverride(
        element="Cd",
        orbital="4d5/2",
        value_ev=10.7,
        supersedes_ev=0.7,
        source_key="lg4x_elementdata",
        note="LG4X value replaces the discrepant ATH Cd 4d5/2 entry.",
    ),
}
"""Audited ATH core-level values that should be replaced by online values."""


def core_level_override(element: str, orbital: str) -> CoreLevelOverride | None:
    """Return the audited online override for ``element``/``orbital`` if any."""

    return CORE_LEVEL_OVERRIDES.get((element, orbital))


def resolve_core_level_energy(
    element: str, orbital: str, local_value_ev: float | None = None
) -> float | None:
    """Return the recommended core-level binding energy in eV.

    The online override is returned for audited discrepancies. Otherwise the
    caller's local value is returned unchanged, allowing an ATH importer to
    apply the policy without duplicating the full table in code.
    """

    override = core_level_override(element, orbital)
    if override is not None:
        return override.value_ev
    return local_value_ev


__all__ = [
    "CORE_LEVEL_NUMERICAL_TOLERANCE_EV",
    "CORE_LEVEL_OVERRIDES",
    "CoreLevelOverride",
    "REFERENCE_SOURCES",
    "ReferenceSource",
    "core_level_override",
    "resolve_core_level_energy",
]
