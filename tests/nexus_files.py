"""Small made-up NeXus files, in the form the definitions of the NeXus manual
ask for and in older ones. Each function writes one."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

ENERGY = np.linspace(720.0, 700.0, 41)  # binding energies, falling
COUNTS = 100.0 + 900.0 * np.exp(-(((ENERGY - 707.0) / 1.5) ** 2))
PHOTON = np.linspace(700.0, 730.0, 31)
KINETIC = np.linspace(95.0, 101.0, 13)
ANGLES, TILTS = np.linspace(-3.0, 3.0, 7), np.linspace(-1.0, 1.0, 5)
START = "2026-01-02T10:20:30+01:00"


@contextmanager
def writing(path: Path):
    with h5py.File(path, "w") as h5:
        yield h5


def group(parent: h5py.Group, name: str, nx_class: str, **attrs) -> h5py.Group:
    made = parent.create_group(name)
    made.attrs["NX_class"] = nx_class
    made.attrs.update(attrs)
    return made


def field(parent: h5py.Group, name: str, value, units: str = "", **attrs) -> h5py.Dataset:
    made = parent.create_dataset(name, data=value)
    if units:
        made.attrs["units"] = units
    made.attrs.update(attrs)
    return made


def entry(h5: h5py.File, name: str = "entry", definition: str = "", **fields) -> h5py.Group:
    made = group(h5, name, "NXentry")
    for key, value in ({"definition": definition} if definition else {}).items() | fields.items():
        made[key] = value
    return made


def photoemission(one: h5py.Group, photon=1486.6, units: str = "eV") -> None:
    """The instrument of NXmpes: the light and the analyser."""
    instrument = group(one, "instrument", "NXinstrument")
    instrument["name"] = "Spectrometer"
    field(group(instrument, "beam_probe", "NXbeam"), "incident_energy", photon, units)
    analyser = group(instrument, "electronanalyzer", "NXelectronanalyzer")
    field(analyser, "work_function", 4.5, "eV")
    sent = group(analyser, "transmission_function", "NXdata", signal="data", axes=["energy"])
    field(sent, "data", np.ones(9))
    field(sent, "energy", np.arange(9.0), "eV")
    field(group(analyser, "detector", "NXdetector"), "raw", np.ones((6, 20, 30), np.uint16))
    group(one, "sample", "NXsample")["name"] = "Fe on Co"


def nxxps(path: Path) -> None:
    with writing(path) as h5:
        one = entry(h5, "fe2p", "NXxps", title="Fe 2p", start_time=START, method="XPS")
        photoemission(one)
        data = group(one, "data", "NXdata", signal="data", axes=["energy"], energy_indices=[0])
        field(data, "data", COUNTS, "counts_per_second", long_name="Intensity")
        field(data, "data_errors", np.sqrt(COUNTS))
        field(data, "energy", ENERGY, "eV", type="binding")
        fit = group(group(one, "fit", "NXfit"), "data", "NXdata", signal="fit_sum")
        field(fit, "fit_sum", COUNTS)


def nxmpes_arpes(path: Path) -> np.ndarray:
    """(angle, angle, energy), brightest at tilt 0.5, angle -1, 98.5 eV."""
    values = np.random.default_rng(2).random((TILTS.size, ANGLES.size, KINETIC.size))
    values[3, 2, 7] = 50.0
    with writing(path) as h5:
        one = entry(h5, "entry", "NXmpes_arpes", title="Map", start_time=START)
        photoemission(one, 105.0)
        data = group(one, "data", "NXdata", signal="data", axes=["angular1", "angular0", "energy"])
        field(data, "data", values)
        field(data, "angular1", TILTS, "degree", long_name="Tilt")
        field(data, "angular0", ANGLES, "degree")
        field(data, "energy", KINETIC, "eV", type="kinetic")
    return values


def nxxas(path: Path) -> None:
    """As the definition has it: links, and no word on the signal."""
    with writing(path) as h5:
        one = entry(h5, "scan", "NXxas", title="Fe L edge", start_time=START)
        instrument = group(one, "instrument", "NXinstrument")
        field(group(instrument, "monochromator", "NXmonochromator"), "energy", PHOTON, "eV")
        for name, values in (("incoming_beam", np.full(31, 1e6)), ("absorbed_beam", np.arange(31) * 10.0)):
            field(group(instrument, name, "NXdetector"), "data", values)
        data = group(one, "data", "NXdata")
        data["mode"] = "Total Electron Yield"
        data["energy"] = h5py.SoftLink("/scan/instrument/monochromator/energy")
        data["absorbed_beam"] = h5py.SoftLink("/scan/instrument/absorbed_beam/data")


def nxstxm(path: Path) -> np.ndarray:
    """An image stack, its axes marked in the old way."""
    values = np.random.default_rng(3).random((4, 5, 6))
    with writing(path) as h5:
        one = entry(h5, "entry1", "NXstxm", title="stack")
        data = group(one, "counter0", "NXdata")
        data["stxm_scan_type"] = "sample image stack"
        field(data, "data", values, signal=1)
        field(data, "energy", [700.0, 705.0, 708.0, 712.0], "eV", axis=1)
        field(data, "sample_y", np.arange(5) * 0.5, "um", axis=2)
        field(data, "sample_x", np.arange(6) * 0.25, "um", axis=3)
        field(data, "count_time", np.full(4, 0.01), "s")
    return values


def many(path: Path, count: int) -> None:
    """``count`` scans, each with a spectrum, an image and a few numbers."""
    with writing(path) as h5:
        for number in range(1, count + 1):
            one = entry(h5, f"{number}.1", title=f"scan {number}")
            data = group(one, "data", "NXdata", signal="counts", axes=["energy"])
            field(data, "counts", np.arange(5.0))
            field(data, "energy", np.arange(5.0) + number, "eV")
            field(group(one, "detector", "NXdetector"), "image", np.ones((4, 5)))
            for motor in range(5):
                field(one, f"motor_{motor}", float(number))
