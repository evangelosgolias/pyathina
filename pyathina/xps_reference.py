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
    "thermo_xps": ReferenceSource(
        key="thermo_xps",
        label="Thermo Fisher XPS reference table (element pages and poster)",
        url="https://www.thermofisher.com/us/en/home/materials-science/learning-center/periodic-table.html",
        note="Representative solid-state binding energies and spin-orbit splittings (Δ).",
    ),
    "nist_srd20": ReferenceSource(
        key="nist_srd20",
        label="NIST X-ray Photoelectron Spectroscopy Database (SRD 20)",
        url="https://srdata.nist.gov/xps/",
        note="Measured binding energies and doublet separations, each with its publication.",
    ),
    "xpsdatabase": ReferenceSource(
        key="xpsdatabase",
        label="The XPS Library (xpsdatabase.com)",
        url="https://xpsdatabase.com",
        note="Binding energies of implanted rare gases (Kr, Xe in graphite).",
    ),
    "scofield_1976": ReferenceSource(
        key="scofield_1976",
        label="Scofield, Hartree-Slater subshell photoionization cross-sections at 1254 and 1487 eV",
        url="https://doi.org/10.1016/0368-2048(76)80015-1",
        note=(
            "J. Electron Spectrosc. Relat. Phenom. 8, 129 (1976): Table 2, relative to "
            "C 1s, holds LG4X's Al Kα sensitivity factors and the four LG4X lacks."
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
    # The X-ray Data Booklet gives the gas elements (N2, F2, the rare gases)
    # against the vacuum level, 7–11 eV above the Fermi-level energies of
    # solids used here; the rare gases are seen in solids implanted (argon
    # from sputter cleaning). Their lines without a measured solid value
    # (Ne 2s/2p, Ar 1s/3s/3p, Kr 4s/4p, Xe 5s/5p, the deep levels) are
    # still the gas values. Cl 2p (200 eV) is already a solid's value.
    ("N", "1s"): CoreLevelOverride(
        element="N",
        orbital="1s",
        value_ev=399.0,
        supersedes_ev=409.9,
        source_key="thermo_xps",
        note="Solid-state value (Thermo Fisher XPS elements poster: N 1s 399 eV; nitrides 396.5–397, organic N ~400); XDB 409.9 eV is N2 gas, vacuum level.",
    ),
    ("N", "2s"): CoreLevelOverride(
        element="N",
        orbital="2s",
        value_ev=19.0,
        supersedes_ev=37.3,
        source_key="xpsdatabase",
        note="Solid-state value (xpsdatabase.com, N 2s 19 eV; one source); XDB 37.3 eV is N2 gas, vacuum level.",
    ),
    ("F", "1s"): CoreLevelOverride(
        element="F",
        orbital="1s",
        value_ev=686.0,
        supersedes_ev=696.7,
        source_key="thermo_xps",
        note="Solid-state value (Thermo Fisher XPS elements poster: F 1s 686 eV; metal fluorides 684–685.5, organic F 688–689); XDB 696.7 eV is F2 gas, vacuum level.",
    ),
    ("Ne", "1s"): CoreLevelOverride(
        element="Ne",
        orbital="1s",
        value_ev=862.3,
        supersedes_ev=870.2,
        source_key="nist_srd20",
        note="Ne implanted in solids (NIST SRD 20: 861.6–863.4 eV, median of four); XDB 870.2 eV is the gas, vacuum level.",
    ),
    ("Ar", "2p3/2"): CoreLevelOverride(
        element="Ar",
        orbital="2p3/2",
        value_ev=241.8,
        supersedes_ev=248.4,
        source_key="nist_srd20",
        note="Ar implanted by sputtering (NIST SRD 20, Crist 1992, Ar in graphite: 241.79 eV; 240.3–242.2 in other hosts); XDB 248.4 eV is the gas, vacuum level.",
    ),
    ("Ar", "2p1/2"): CoreLevelOverride(
        element="Ar",
        orbital="2p1/2",
        value_ev=243.9,
        supersedes_ev=250.6,
        source_key="nist_srd20",
        note="Ar implanted (NIST SRD 20, Crist 1992: 243.93 eV); XDB 250.6 eV is the gas, vacuum level.",
    ),
    ("Ar", "2s"): CoreLevelOverride(
        element="Ar",
        orbital="2s",
        value_ev=319.6,
        supersedes_ev=326.3,
        source_key="nist_srd20",
        note="Ar implanted (NIST SRD 20, Crist 1992: 319.59 eV); XDB 326.3 eV is the gas, vacuum level.",
    ),
    ("Kr", "3d5/2"): CoreLevelOverride(
        element="Kr",
        orbital="3d5/2",
        value_ev=86.85,
        supersedes_ev=93.8,
        source_key="xpsdatabase",
        note="Kr implanted in graphite (xpsdatabase.com: 86.85 eV); XDB 93.8 eV is the gas, vacuum level.",
    ),
    ("Kr", "3d3/2"): CoreLevelOverride(
        element="Kr",
        orbital="3d3/2",
        value_ev=88.05,
        supersedes_ev=95.0,
        source_key="xpsdatabase",
        note="Kr implanted: 3d5/2 86.85 eV + measured splitting 1.2 eV (xpsdatabase.com); XDB 95.0 eV is the gas, vacuum level.",
    ),
    ("Kr", "3p3/2"): CoreLevelOverride(
        element="Kr",
        orbital="3p3/2",
        value_ev=207.4,
        supersedes_ev=214.4,
        source_key="nist_srd20",
        note="Kr implanted in Cu and Ag (207.27, 207.60 eV; Citrin and Hamann, NIST SRD 20); XDB 214.4 eV is the gas, vacuum level.",
    ),
    ("Kr", "3p1/2"): CoreLevelOverride(
        element="Kr",
        orbital="3p1/2",
        value_ev=215.2,
        supersedes_ev=222.2,
        source_key="nist_srd20",
        note="Kr implanted: 3p3/2 207.4 eV + the table's splitting 7.8 eV (moved with its partner); XDB 222.2 eV is the gas, vacuum level.",
    ),
    ("Xe", "3p3/2"): CoreLevelOverride(
        element="Xe",
        orbital="3p3/2",
        value_ev=934.0,
        supersedes_ev=940.6,
        source_key="xpsdatabase",
        note="Xe implanted (xpsdatabase.com: 934 eV); XDB 940.6 eV is the gas, vacuum level.",
    ),
    ("Xe", "3p1/2"): CoreLevelOverride(
        element="Xe",
        orbital="3p1/2",
        value_ev=995.0,
        supersedes_ev=1002.1,
        source_key="xpsdatabase",
        note="Xe implanted (xpsdatabase.com: 995 eV); XDB 1002.1 eV is the gas, vacuum level.",
    ),
    ("Xe", "3d5/2"): CoreLevelOverride(
        element="Xe",
        orbital="3d5/2",
        value_ev=669.5,
        supersedes_ev=676.4,
        source_key="xpsdatabase",
        note="Xe implanted in graphite (xpsdatabase.com: 669.48 eV; NIST SRD 20 median 669.6); XDB 676.4 eV is the gas, vacuum level.",
    ),
    ("Xe", "3d3/2"): CoreLevelOverride(
        element="Xe",
        orbital="3d3/2",
        value_ev=682.1,
        supersedes_ev=689.0,
        source_key="xpsdatabase",
        note="Xe implanted in graphite (xpsdatabase.com: 682.13 eV); XDB 689.0 eV is the gas, vacuum level.",
    ),
    ("Xe", "4p3/2"): CoreLevelOverride(
        element="Xe",
        orbital="4p3/2",
        value_ev=139.7,
        supersedes_ev=145.5,
        source_key="nist_srd20",
        note="Xe implanted in Ag (NIST SRD 20: 139.70 eV; xpsdatabase.com: Xe 4p 139 eV); XDB 145.5 eV is the gas, vacuum level.",
    ),
    ("Xe", "4p1/2"): CoreLevelOverride(
        element="Xe",
        orbital="4p1/2",
        value_ev=140.9,
        supersedes_ev=146.7,
        source_key="nist_srd20",
        note="Xe implanted: 4p3/2 139.7 eV + the table's splitting 1.2 eV (moved with its partner); XDB 146.7 eV is the gas, vacuum level.",
    ),
    ("Xe", "4s"): CoreLevelOverride(
        element="Xe",
        orbital="4s",
        value_ev=206.0,
        supersedes_ev=213.2,
        source_key="xpsdatabase",
        note="Xe implanted (xpsdatabase.com: 206 eV); XDB 213.2 eV is the gas, vacuum level.",
    ),
    ("Xe", "4d5/2"): CoreLevelOverride(
        element="Xe",
        orbital="4d5/2",
        value_ev=61.4,
        supersedes_ev=67.5,
        source_key="nist_srd20",
        note="Xe implanted in Ag (NIST SRD 20: 61.40 eV); XDB 67.5 eV is the gas, vacuum level.",
    ),
    ("Xe", "4d3/2"): CoreLevelOverride(
        element="Xe",
        orbital="4d3/2",
        value_ev=63.3,
        supersedes_ev=69.5,
        source_key="nist_srd20",
        note="Xe implanted in Ag (NIST SRD 20: 63.30 eV); XDB 69.5 eV is the gas, vacuum level.",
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


# Yeh and Lindau's first value of four levels, just above the threshold they
# calculate, cannot be: 1.77e6 Mbarn for V 3d at 10.2 eV, 4.04 at 15 (358 000
# for Ru 4d, 828 for Ne 2p at 20 eV, 672 for Tl 4f at 150). It is so in the
# tables themselves; the bundled table, on steps of some 7 eV, runs from it to
# the next energy, and V 3d had 233 000 Mbarn at 16.7 eV. These are the next
# energies (eV) and cross sections (Mbarn) of the tables up to that step, which
# the curves begin with instead: below them there is no value.
YEH_LINDAU_FIRST_POINTS: Mapping[tuple[str, str], tuple[tuple[float, float], ...]] = {
    # https://vuo.elettra.eu/services/elements/data/v3d.txt, ru4d.txt, …
    ("V", "3d"): ((15.0, 4.043), (16.7, 4.598)),
    ("Ru", "4d"): ((15.0, 16.83), (16.7, 19.25)),
    ("Ne", "2p"): ((21.22, 6.514), (25.0, 8.108), (26.86, 8.544)),
    ("Tl", "4f"): ((155.0, 0.3852),),
}


@dataclass(frozen=True)
class MissingCoreLine:
    """A core line LG4X's table leaves out."""

    orbital: str
    value_ev: float
    relative_sensitivity: float
    source_key: str
    note: str


# Where the X-ray Data Booklet has one energy for both lines of a doublet, LG4X
# lists one line with its own sensitivity factor: Gd 4d as a whole counted with
# 6.14 for 10.40, and gadolinium came out 1.69 times too high in Quantify. The
# other line's factor is from the table LG4X's are from; its energy is the one
# of the doublet, as LG4X has it for both lines of Pr 4d or Tb 4d.
MISSING_CORE_LINES: Mapping[str, MissingCoreLine] = {
    symbol: MissingCoreLine(
        orbital, value_ev, factor, "scofield_1976",
        f"Scofield 1976, Table 2 (1487 eV, C 1s = 1); the booklet's energy of {symbol} {orbital[:2]}.",
    )
    for symbol, orbital, value_ev, factor in (
        ("Ce", "4d5/2", 109.0, 4.09),
        ("Gd", "4d3/2", 142.6, 4.26),
        ("Er", "4f5/2", 4.7, 1.69),
        ("Tm", "4f5/2", 4.6, 2.05),
    )
}


@dataclass(frozen=True)
class SpinOrbitSplitting:
    """A measured spin-orbit splitting of a doublet (the low-j line above the
    high-j one, in eV). ``fixed``: it does not depend on the chemical state,
    so a fit may keep it; else it is a start (the metal's, unless the note
    says) that the fit frees."""

    element: str
    orbital: str
    value_ev: float
    fixed: bool
    note: str = ""
    source: str = "Thermo Fisher XPS reference table; NIST SRD 20 doublet separations"


SPIN_ORBIT_SPLITTINGS: Mapping[tuple[str, str], SpinOrbitSplitting] = {
    ("Al", "2p"): SpinOrbitSplitting("Al", "2p", 0.42, True),
    ("Si", "2p"): SpinOrbitSplitting("Si", "2p", 0.61, True, "Thermo 0.63, NIST 0.60–0.62 for Si"),
    ("P", "2p"): SpinOrbitSplitting("P", "2p", 0.86, True),
    ("S", "2p"): SpinOrbitSplitting("S", "2p", 1.18, True),
    ("Cl", "2p"): SpinOrbitSplitting("Cl", "2p", 1.6, True),
    ("Ar", "2p"): SpinOrbitSplitting("Ar", "2p", 2.15, True, "NIST SRD 20 implanted Ar 243.93 − 241.79 = 2.14; gas 2.15; Thermo 2.2 (rounded)"),
    ("K", "2p"): SpinOrbitSplitting("K", "2p", 2.8, True, "compounds; metal 2.7"),
    ("Ca", "2p"): SpinOrbitSplitting("Ca", "2p", 3.5, True, "compounds; metal 3.7"),
    ("Sc", "2p"): SpinOrbitSplitting("Sc", "2p", 4.85, False, "metal; Sc2O3 4.3"),
    ("Ti", "2p"): SpinOrbitSplitting("Ti", "2p", 6.1, False, "metal; TiN 5.95, TiO2 5.7"),
    ("V", "2p"): SpinOrbitSplitting("V", "2p", 7.6, False, "metal; V2O5 7.45"),
    ("Cr", "2p"): SpinOrbitSplitting("Cr", "2p", 9.25, False, "metal; Cr2O3 9.8, chromates 9.2"),
    ("Mn", "2p"): SpinOrbitSplitting("Mn", "2p", 11.2, False, "metal; oxides 11.7"),
    ("Fe", "2p"): SpinOrbitSplitting("Fe", "2p", 13.1, False, "metal; oxides 13.5"),
    ("Co", "2p"): SpinOrbitSplitting("Co", "2p", 15.0, False, "metal; Co3O4 15.1, Co(II) 16.0"),
    ("Ni", "2p"): SpinOrbitSplitting("Ni", "2p", 17.25, False, "metal; NiO 18.0"),
    ("Cu", "2p"): SpinOrbitSplitting("Cu", "2p", 19.8, False, "metal; Cu2O 20.0"),
    ("Zn", "2p"): SpinOrbitSplitting("Zn", "2p", 23.1, True),
    ("Zn", "3p"): SpinOrbitSplitting("Zn", "3p", 2.6, True),
    ("Ga", "2p"): SpinOrbitSplitting("Ga", "2p", 26.95, True),
    ("Ga", "3d"): SpinOrbitSplitting("Ga", "3d", 0.45, True),
    ("Ge", "2p"): SpinOrbitSplitting("Ge", "2p", 31.05, True),
    ("Ge", "3d"): SpinOrbitSplitting("Ge", "3d", 0.58, True),
    ("As", "3d"): SpinOrbitSplitting("As", "3d", 0.69, True),
    ("Se", "3d"): SpinOrbitSplitting("Se", "3d", 0.85, True),
    ("Br", "3d"): SpinOrbitSplitting("Br", "3d", 1.04, True, "Thermo only"),
    ("Sr", "3d"): SpinOrbitSplitting("Sr", "3d", 1.75, True),
    ("Zr", "3d"): SpinOrbitSplitting("Zr", "3d", 2.4, True),
    ("Nb", "3d"): SpinOrbitSplitting("Nb", "3d", 2.78, True),
    ("Mo", "3d"): SpinOrbitSplitting("Mo", "3d", 3.15, True),
    ("Ru", "3d"): SpinOrbitSplitting("Ru", "3d", 4.17, True),
    ("Rh", "3d"): SpinOrbitSplitting("Rh", "3d", 4.74, True),
    ("Pd", "3d"): SpinOrbitSplitting("Pd", "3d", 5.26, True),
    ("Ag", "3d"): SpinOrbitSplitting("Ag", "3d", 6.0, True),
    ("Cd", "3d"): SpinOrbitSplitting("Cd", "3d", 6.75, True),
    ("In", "3d"): SpinOrbitSplitting("In", "3d", 7.57, True),
    ("In", "4d"): SpinOrbitSplitting("In", "4d", 0.86, True),
    ("Sn", "3d"): SpinOrbitSplitting("Sn", "3d", 8.41, True),
    ("Sn", "4d"): SpinOrbitSplitting("Sn", "4d", 1.06, True),
    ("Sb", "3d"): SpinOrbitSplitting("Sb", "3d", 9.38, True),
    ("Sb", "4d"): SpinOrbitSplitting("Sb", "4d", 1.25, True),
    ("Te", "3d"): SpinOrbitSplitting("Te", "3d", 10.4, True),
    ("Te", "4d"): SpinOrbitSplitting("Te", "4d", 1.48, True),
    ("I", "3d"): SpinOrbitSplitting("I", "3d", 11.5, True),
    ("Cs", "3d"): SpinOrbitSplitting("Cs", "3d", 14.0, True),
    ("Ba", "3d"): SpinOrbitSplitting("Ba", "3d", 15.3, True),
    ("Ce", "3d"): SpinOrbitSplitting("Ce", "3d", 18.6, False, "oxides; metal 18.3"),
    ("Hf", "4f"): SpinOrbitSplitting("Hf", "4f", 1.68, True),
    ("Ta", "4f"): SpinOrbitSplitting("Ta", "4f", 1.92, True),
    ("W", "4f"): SpinOrbitSplitting("W", "4f", 2.17, True),
    ("Re", "4f"): SpinOrbitSplitting("Re", "4f", 2.42, True),
    ("Ir", "4f"): SpinOrbitSplitting("Ir", "4f", 2.95, True, "NIST 2.90–3.01 metal, 2.90 IrO2; Thermo 3.2 the outlier"),
    ("Pt", "4f"): SpinOrbitSplitting("Pt", "4f", 3.33, True),
    ("Au", "4f"): SpinOrbitSplitting("Au", "4f", 3.67, True),
    ("Hg", "4f"): SpinOrbitSplitting("Hg", "4f", 4.05, True),
    ("Hg", "5d"): SpinOrbitSplitting("Hg", "5d", 1.81, True),
    ("Tl", "5d"): SpinOrbitSplitting("Tl", "5d", 2.24, True),
    ("Pb", "4f"): SpinOrbitSplitting("Pb", "4f", 4.88, True),
    ("Pb", "5d"): SpinOrbitSplitting("Pb", "5d", 2.62, True),
    ("Bi", "4f"): SpinOrbitSplitting("Bi", "4f", 5.31, True),
    ("Bi", "5d"): SpinOrbitSplitting("Bi", "5d", 3.1, True),
}
"""Measured splittings (Thermo Fisher's element pages and NIST SRD 20 doublet
separations, within 0.05 eV of each other, or the middle of two within
0.1 eV). The differences of the X-ray Data Booklet's rounded energies were
up to 0.45 eV off (Si 2p 0.40 for 0.61, Ag 3d 5.7 for 6.0); doublets not
listed keep them."""


def spin_orbit_splitting(element: str, orbital: str) -> SpinOrbitSplitting | None:
    """The measured splitting of ``element``'s ``orbital`` ("2p"), if known."""

    return SPIN_ORBIT_SPLITTINGS.get((element, orbital))


@dataclass(frozen=True)
class AugerLine:
    """An Auger line as XPS measures it: the kinetic energy of the N(E)
    peak, relative to the Fermi level (on the binding-energy scale it lies
    at hν − KE)."""

    transition: str
    kinetic_energy_ev: float
    state: str
    url: str

    @property
    def source_key(self) -> str:
        return "thermo_xps" if "thermofisher" in self.url else "nist_srd20"


AUGER_XPS_LINES: Mapping[tuple[str, str], tuple[AugerLine, ...]] = {
    ("Li", "KLL"): (
        AugerLine("KVV", 52.9, "Li metal", "https://srdata.nist.gov/xps/SpectralByElm/Li"),
    ),
    ("Be", "KLL"): (
        AugerLine("KVV", 102.5, "Be metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("B", "KLL"): (
        AugerLine("KVV", 176.6, "B element", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("C", "KLL"): (
        AugerLine("KVV", 266.8, "C element (graphite)", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("N", "KLL"): (
        AugerLine("KVV", 379.2, "BN", "https://srdata.nist.gov/xps/SpectralByElm/N"),
    ),
    ("O", "KLL"): (
        AugerLine("KL23L23", 512.0, "transition-metal oxides (Cr2O3 512.0, Fe2O3 512.4; SiO2 506.7)", "https://srdata.nist.gov/Xps/XPSSummaryPage/32603"),
    ),
    ("F", "KLL"): (
        AugerLine("KL23L23(1D)", 655.5, "metal fluorides (CaF2 655.4, MgF2 654.4, NiF2 655.4-655.6, MnF2 655.5)", "https://srdata.nist.gov/xps/SpectralByElm/F"),
    ),
    ("Ne", "KLL"): (
        AugerLine("KL23L23(1D)", 818.0, "Ne (implanted/solid)", "https://srdata.nist.gov/xps/SpectralByElm/Ne"),
    ),
    ("Na", "KLL"): (
        AugerLine("KL23L23(1D)", 989.6, "Na compounds", "https://www.thermofisher.com/us/en/home/materials-science/learning-center/periodic-table/alkali-metal/sodium.html"),
    ),
    ("Mg", "KLL"): (
        AugerLine("KL23L23(1D)", 1185.2, "Mg metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Al", "KLL"): (
        AugerLine("KL23L23(1D)", 1393.09, "Al metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Al", "LMM"): (
        AugerLine("L23VV", 67.2, "Al metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Si", "KLL"): (
        AugerLine("KL23L23(1D)", 1615.5, "Si element", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Si", "LMM"): (
        AugerLine("L23VV", 92.9, "Si element", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("P", "KLL"): (
        AugerLine("KL23L23(1D)", 1857.2, "P element", "https://srdata.nist.gov/xps/SpectralByElm/P"),
    ),
    ("S", "KLL"): (
        AugerLine("KL23L23(1D)", 2116.1, "S element", "https://srdata.nist.gov/xps/SpectralByElm/S"),
    ),
    ("Ar", "LMM"): (
        AugerLine("L3M23M23(1D)", 211.0, "Ar implanted in Be", "https://srdata.nist.gov/xps/SpectralByElm/Ar"),
        AugerLine("L3M23M23(3P)", 212.8, "Ar implanted in Be", "https://srdata.nist.gov/xps/SpectralByElm/Ar"),
    ),
    ("Sc", "LMM"): (
        AugerLine("L23M23M23", 337.1, "Sc metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Ti", "LMM"): (
        AugerLine("L23M23V", 418.9, "Ti metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("V", "LMM"): (
        AugerLine("L23M23V", 471.8, "V metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Cr", "LMM"): (
        AugerLine("L23M23V", 527.3, "Cr metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Mn", "LMM"): (
        AugerLine("L23M23V", 586.2, "Mn metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Fe", "LMM"): (
        AugerLine("L3VV", 702.7, "Fe metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Co", "LMM"): (
        AugerLine("L3VV", 773.4, "Co metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Co", "MNN"): (
        AugerLine("M23VV", 53.6, "Co metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Ni", "LMM"): (
        AugerLine("L3VV", 846.1, "Ni metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Ni", "MNN"): (
        AugerLine("M23VV", 59.7, "Ni metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Cu", "LMM"): (
        AugerLine("L3M45M45(1G)", 918.69, "Cu metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Cu", "MNN"): (
        AugerLine("M23VV", 62.37, "Cu metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Zn", "LMM"): (
        AugerLine("L3M45M45(1G)", 992.4, "Zn metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Zn", "MNN"): (
        AugerLine("M23VV", 59.9, "Zn metal", "https://srdata.nist.gov/XPS/Recommend"),
    ),
    ("Ga", "LMM"): (
        AugerLine("L3M45M45(1G)", 1067.9, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-78"),
    ),
    ("Ga", "MNN"): (
        AugerLine("M23VV", 56.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-79"),
    ),
    ("Ge", "LMM"): (
        AugerLine("L3M45M45(1G)", 1145.5, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-80"),
    ),
    ("As", "LMM"): (
        AugerLine("L3M45M45(1G)", 1224.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-81"),
    ),
    ("Se", "LMM"): (
        AugerLine("L3M45M45(1G)", 1306.7, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-82"),
    ),
    ("Y", "LMM"): (
        AugerLine("L3M45M45(1G)", 1733.6, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-83"),
    ),
    ("Y", "MNN"): (
        AugerLine("M45N23V", 130.6, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-84"),
    ),
    ("Zr", "LMM"): (
        AugerLine("L3M45M45(1G)", 1837.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-85"),
    ),
    ("Zr", "MNN"): (
        AugerLine("M45N23V", 148.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-86"),
    ),
    ("Nb", "LMM"): (
        AugerLine("L3M45M45(1G)", 1937.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-87"),
    ),
    ("Nb", "MNN"): (
        AugerLine("M45N23V", 167.7, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-88"),
    ),
    ("Mo", "LMM"): (
        AugerLine("L3M45M45(1G)", 2037.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-89"),
    ),
    ("Mo", "MNN"): (
        AugerLine("M45N23V", 187.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-90"),
    ),
    ("Ru", "MNN"): (
        AugerLine("M45N45N45", 274.3, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-91"),
    ),
    ("Rh", "MNN"): (
        AugerLine("M45N45N45", 301.4, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-92"),
    ),
    ("Pd", "MNN"): (
        AugerLine("M5N45N45(1G)", 327.4, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-93"),
    ),
    ("Ag", "MNN"): (
        AugerLine("M4N45N45", 357.88, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-94"),
        AugerLine("M5N45N45", 351.8, "Ag metal (records 351.6–351.9)", "https://srdata.nist.gov/xps/QueryByElmType/Ag/A"),
    ),
    ("Cd", "MNN"): (
        AugerLine("M4N45N45", 383.6, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-95"),
    ),
    ("In", "MNN"): (
        AugerLine("M4N45N45", 410.2, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-96"),
        AugerLine("M5N45N45", 402.6, "In metal", "https://srdata.nist.gov/xps/QueryByElmType/In/A"),
    ),
    ("Sn", "MNN"): (
        AugerLine("M4N45N45", 437.2, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-97"),
        AugerLine("M5N45N45", 428.9, "Sn metal (records 428.85–429.0)", "https://srdata.nist.gov/xps/QueryByElmType/Sn/A"),
    ),
    ("Sb", "MNN"): (
        AugerLine("M4N45N45", 464.0, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-98"),
        AugerLine("M5N45N45", 455.1, "Sb metal", "https://srdata.nist.gov/xps/QueryByElmType/Sb/A"),
    ),
    ("Te", "MNN"): (
        AugerLine("M4N45N45", 491.9, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-99"),
    ),
    ("Xe", "MNN"): (
        AugerLine("M4N45N45", 545.0, "Xe in a solid (records 544.8, 545.2)", "https://srdata.nist.gov/xps/QueryByElmType/Xe/A"),
    ),
    ("Cs", "NOO"): (
        AugerLine("N5O23O23", 46.3, "Cs metal (one record)", "https://srdata.nist.gov/xps/QueryByElmType/Cs/A"),
    ),
    ("Ba", "MNN"): (
        AugerLine("M4N45N45", 601.9, "Ba metal (records 601.0-602.0)", "https://srdata.nist.gov/xps/QueryByElmType/Ba/A"),
    ),
    ("Nd", "MNN"): (
        AugerLine("M45N45N45", 724.9, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-100"),
    ),
    ("Gd", "MNN"): (
        AugerLine("M45N45N45", 883.5, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-101"),
    ),
    ("Gd", "NOO"): (
        AugerLine("N45VV", 139.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-102"),
    ),
    ("Hf", "MNN"): (
        AugerLine("M5N67N67", 1617.5, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-103"),
    ),
    ("Hf", "NOO"): (
        AugerLine("N5N67N67", 170.0, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-104"),
    ),
    ("Ta", "MNN"): (
        AugerLine("M5N67N67", 1674.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-105"),
    ),
    ("Ta", "NOO"): (
        AugerLine("N5N67N67", 168.2, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-106"),
    ),
    ("W", "MNN"): (
        AugerLine("M5N67N67", 1730.5, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-107"),
    ),
    ("W", "NOO"): (
        AugerLine("N5N67N67", 166.5, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-108"),
    ),
    ("Re", "MNN"): (
        AugerLine("M5N67N67", 1785.0, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-109"),
    ),
    ("Re", "NOO"): (
        AugerLine("N5N67N67", 163.9, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-110"),
    ),
    ("Os", "NOO"): (
        AugerLine("N4N67N67", 175.1, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-111"),
    ),
    ("Ir", "MNN"): (
        AugerLine("M5N67N67", 1900.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-112"),
    ),
    ("Ir", "NOO"): (
        AugerLine("N4N67N67", 172.2, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-113"),
    ),
    ("Pt", "MNN"): (
        AugerLine("M5N67N67", 1961.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-114"),
    ),
    ("Pt", "NOO"): (
        AugerLine("N4N67N67", 169.7, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-115"),
    ),
    ("Au", "MNN"): (
        AugerLine("M5N67N67", 2015.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-116"),
    ),
    ("Au", "N67VV"): (
        AugerLine("N67VV", 71.23, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-117"),
    ),
    ("Hg", "M4N67N67"): (  # beside LG4X's M5 line, kept as "(AES)"
        AugerLine("M4N67N67", 2159.8, "Hg (one record)", "https://srdata.nist.gov/xps/QueryByElmType/Hg/A"),
    ),
    ("Pb", "MNN"): (
        AugerLine("M5N67N67", 2180.5, "Pb metal (one record)", "https://srdata.nist.gov/xps/QueryByElmType/Pb/A"),
    ),
    ("Pb", "N6O45O45"): (
        AugerLine("N6O45O45", 95.8, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-118"),
    ),
    ("Bi", "MNN"): (
        AugerLine("M5N67N67", 2229.3, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-119"),
    ),
    ("Bi", "N6O45O45"): (
        AugerLine("N6O45O45", 103.6, "elemental solid (NIST recommended)", "https://srdata.nist.gov/xps/ElmRefPopup/R-120"),
    ),
}
"""Auger energies measured by XPS (NIST SRD 20: Powell's recommended values
for the elements, J. Electron Spectrosc. 182, 11 (2010), Seah 1998 for Cu,
Ag and Au, and records of compounds where the element is seen so; Thermo
Fisher for Na), by the family of the LG4X table they replace; a key that is no LG4X
family (Au N67VV, Pb and Bi N6O45O45) adds its lines. The LG4X
energies are electron-beam AES values (derivative spectra, vacuum level;
Mroczkowski and Lichtman 1985), several eV from an XPS peak: those without
a measured XPS value are kept, marked "(AES)"."""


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
    "MISSING_CORE_LINES",
    "MissingCoreLine",
    "REFERENCE_SOURCES",
    "ReferenceSource",
    "core_level_override",
    "resolve_core_level_energy",
    "AUGER_XPS_LINES",
    "AugerLine",
    "SPIN_ORBIT_SPLITTINGS",
    "YEH_LINDAU_FIRST_POINTS",
    "SpinOrbitSplitting",
    "spin_orbit_splitting",
]
