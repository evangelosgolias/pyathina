"""File > Open Example Experiment: a made-up experiment to learn athina with.

It has a folder for each kind of work, with data whose answers are known because
they were put in (:class:`Truth`): images of a magnetic pattern with the drift,
the detector's pattern and the noise of a measurement, energy stacks with chosen
moments, an XMLD series with three directions, an XPS line, an STXM stack with
its reference spectra, a band map, and images of two magnetic squares at five
azimuths. The notebook **Start here** gives the steps and what should come out.

The data are calculated when the example is opened (a fraction of a second), so
athina carries no file for them. ``tests/test_example_experiment.py`` makes the
same steps with athina's own functions and compares the results with the truth:
the example is a check of the whole way from raw data to a number, too.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.special import voigt_profile

from pyathina import xas_edges as xe
from pyathina.experiment import Experiment, ExperimentNotebook
from pyathina.stxm import OD_KIND, STXM_METADATA_KEY
from pyathina.models import ImageStack

NOTEBOOK = "Start here"
MADE_UP = "Made-up data: athina's example experiment"  # in every dataset
METADATA_KEY = "pyathina_example"  # in the experiment's metadata: Save As offers example.h5
FOLDERS = ("1 XMCD image", "2 Sum rules", "3 XMLD map", "4 XPS", "5 STXM", "6 Band map", "7 Magnetization map")


class Truth:
    """What was put into the data."""

    # 1: the XMCD of the squares' bright and dark domains, and the drift.
    ASYMMETRY = 0.080
    FRAMES = 12
    # 2: moments in µB per atom of iron, with the 3d holes they are for.
    ORBITAL = 0.090
    SPIN = 1.980
    HOLES = 3.390
    # 3: directions of the spin axis in degrees; how much the signal changes.
    AXES = (0.0, 60.0, -60.0)
    XMLD = 0.06
    # 4: Au 4f7/2, metal and a second component, in eV; its share of the area.
    AU_4F, AU_SHIFT, AU_SHARE = 84.00, 1.10, 0.20
    # 5: thickness in nm.
    FEO, FE2O3 = 30.0, 20.0
    # 6: the top of the sharp band in eV, and its mass in units of the electron's.
    BAND_TOP, BAND_MASS = -0.30, -0.80
    # 7: the XMCD of what points along the light, and the light's angle to the surface.
    MAGNETIZATION, GRAZING = 0.060, 16.0


FE_ENERGY = np.round(np.arange(698.0, 736.01, 0.25), 3)
FE_LINES = ((708.0, 2.1, 2.6), (721.0, 2.6, 1.3))  # L3, L2: centre, width, area above the steps
# The edges are where athina finds them in this very spectrum, on its steepest
# rises. (0.1 eV beside them, and the spin moment comes out 3 % off.)
FE_STEPS = xe.EdgeSteps(pre=700.0, edges=(707.037, 719.839), post=734.0, width=1.0)
LIGHT = np.arange(-90.0, 91.0, 15.0)
AZIMUTHS = np.arange(0.0, 359.0, 72.0)
_HBAR2_OVER_2M = 3.80998  # eV Å²


def fill(experiment: Experiment) -> ExperimentNotebook:
    """Put the example into an empty experiment; gives its notebook."""
    rng = np.random.default_rng(2026)
    root = experiment.root_folder_id
    makers = (_xmcd_image, _sum_rules, _xmld_map, _xps, _stxm, _band_map, _azimuth_series)
    for name, maker in zip(FOLDERS, makers):
        folder = experiment.create_folder(name, parent_id=root)
        for data in maker(rng):
            if isinstance(data, ImageStack):
                experiment.add_stack(data, name=data.name, parent_id=folder.folder_id)
            else:
                experiment.add_profile(data, name=str(data.name), kind="Text spectrum", parent_id=folder.folder_id)
        experiment.set_folder_note(folder.folder_id, section(name))
    experiment.metadata[METADATA_KEY] = True
    return experiment.add_notebook(NOTEBOOK, text())


# ---------------------------------------------------------------- the samples
def _pixels(rows: int, columns: int, width: float) -> tuple[np.ndarray, np.ndarray]:
    """x and y of every pixel, for an image ``width`` µm wide."""
    step = width / columns
    y, x = np.mgrid[0:rows, 0:columns].astype(float) * step
    return x, y


def _smooth(distance: np.ndarray, width: float) -> np.ndarray:
    """0 to 1 across an edge."""
    return 0.5 * (1.0 + np.tanh(distance / width))


# (centre x, centre y, half a side in µm, which way it turns)
_SQUARES = ((5.6, 5.4, 3.0, 1), (14.4, 5.4, 3.0, -1), (5.6, 14.4, 3.0, -1), (14.4, 14.4, 3.0, 1))
_DUST = ((10.0, 2.2, 0.45), (1.6, 10.0, 0.35), (10.3, 9.8, 0.55), (18.3, 10.4, 0.40), (9.8, 17.9, 0.35))


def squares(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four magnetic squares, each with a flux closed in four triangles (a
    Landau pattern): where the squares are, and the part of their magnetization
    along the light, from -1 to 1."""
    where, along = np.zeros_like(x), np.zeros_like(x)
    for centre_x, centre_y, half, turn in _SQUARES:
        u, v = x - centre_x, y - centre_y
        inside = _smooth(half - np.abs(u), 0.06) * _smooth(half - np.abs(v), 0.06)
        where += inside
        along += inside * turn * (_smooth(v - np.abs(u), 0.15) - _smooth(-v - np.abs(u), 0.15))
    return where, along


def _dust(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Specks that let little light through: what a drift is seen by."""
    result = np.ones_like(x)
    for centre_x, centre_y, radius in _DUST:
        result *= 1.0 - 0.75 * _smooth(radius - np.hypot(x - centre_x, y - centre_y), 0.08)
    return result


def _dataset(
    name: str, values, z=None, z_label="layer", z_units="index", *, x=None, y=None, unit="µm", labels=("x", "y"), comment="", **attrs
) -> ImageStack:
    values = np.asarray(values, dtype=np.float32)
    z = np.arange(values.shape[0], dtype=float) if z is None else z
    attrs["comment"] = f"{MADE_UP}. {comment}" if comment else MADE_UP
    array = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": z, "y": y, "x": x}, attrs=attrs)
    for axis, label, units in (("x", labels[0], unit), ("y", labels[1], unit), ("z", z_label, z_units)):
        array.coords[axis].attrs.update(long_name=label, units=units)
    return ImageStack.from_xarray(array, name=name)


def _spectrum(name: str, x, values, x_label: str, y_label: str) -> xr.DataArray:
    array = xr.DataArray(np.asarray(values, dtype=float), dims=("x",), coords={"x": x}, name=name, attrs={"long_name": y_label, "comment": MADE_UP})
    array.coords["x"].attrs.update(long_name=x_label, units="eV")
    return array


# ---------------------------------------------------------------- 1 XMCD image
def drift(frames: int, turn: float) -> np.ndarray:
    """How far (x, y) in µm the sample has moved in each frame."""
    t = np.arange(frames) / max(1, frames - 1)
    return np.stack([0.55 * t + 0.12 * np.sin(5.0 * t + turn), -0.40 * t + 0.10 * np.sin(4.0 * t + 2.0 * turn)], axis=1)


def _xmcd_image(rng) -> list[ImageStack]:
    size, width, counts = 256, 20.0, 2500.0
    x, y = _pixels(size, size, width)
    axis = x[0]
    # What the detector does to every image: less at the rim, a mottled
    # channelplate, and two scratches.
    radius = np.hypot(x - width / 2, y - width / 2) / width
    mottle = sum(
        np.cos(2 * np.pi * (x * np.cos(angle) + y * np.sin(angle)) / period + phase)
        for angle, period, phase in zip(rng.uniform(0, np.pi, 14), rng.uniform(0.7, 2.4, 14), rng.uniform(0, 6.28, 14))
    ) / 14
    gain = (1.0 - 0.55 * radius**2) * (1.0 + 0.16 * mottle)
    gain *= 1.0 - 0.20 * np.exp(-(((y - 0.35 * x - 3.0) / 0.07) ** 2)) - 0.15 * np.exp(-(((y + 0.8 * x - 24.0) / 0.06) ** 2))

    def stack(name: str, sign: float, turn: float) -> ImageStack:
        images = []
        for shift_x, shift_y in drift(Truth.FRAMES, turn):
            where, along = squares(x - shift_x, y - shift_y)
            # 1 ± the asymmetry on a square, and half as bright beside it. At
            # the L3 edge of iron, where the difference is negative (iron()).
            sample = 0.5 + 0.5 * where - sign * Truth.ASYMMETRY * along
            expected = counts * gain * sample * _dust(x - shift_x, y - shift_y)
            images.append(expected + rng.normal(0.0, 1.0, expected.shape) * np.sqrt(expected))
        return _dataset(name, images, z_label="frame", x=axis, y=axis, polarization="C+" if sign > 0 else "C-")

    flat = counts * gain + rng.normal(0.0, 1.0, gain.shape) * np.sqrt(counts * gain / 64)
    return [
        stack("CL_raw", 1.0, 0.0), stack("CR_raw", -1.0, 1.3),
        _dataset("flat_field", flat[np.newaxis], x=axis, y=axis, comment="Strongly defocused, so that only the detector is seen"),
    ]


# ----------------------------------------------------------------- 2 sum rules
def _gauss(x, centre, fwhm, area):
    sigma = fwhm / 2.354820045
    return area * np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def iron(sign: float, projection=1.0) -> np.ndarray:
    """The absorption of iron at its L edges for one circular polarization,
    with an edge step of 1: made so that the sum rules give Truth's moments."""
    r = 2.0 * sum(area for _centre, _width, area in FE_LINES)
    q = -3.0 * Truth.ORBITAL * r / (4.0 * Truth.HOLES)
    p = (4.0 * q - Truth.SPIN * r / Truth.HOLES) / 6.0
    e = FE_ENERGY
    mean = 0.2 + xe.step_sum(e, FE_STEPS) + sum(_gauss(e, *line) for line in FE_LINES)
    difference = _gauss(e, 707.9, 1.9, p) + _gauss(e, 720.8, 2.3, q - p)
    projection = np.asarray(projection)[np.newaxis]
    shape = (e.size,) + (1,) * (projection.ndim - 1)
    return mean.reshape(shape) + sign * 0.5 * projection * difference.reshape(shape)


def _sum_rules(rng) -> list[ImageStack]:
    """One of the squares, 7.5 µm wide, through the L edges."""
    size = 64
    x, y = _pixels(size, size, 7.5)
    where, along = squares(x + 5.6 - 3.75, y + 5.4 - 3.75)
    result = []
    for name, sign, polarization in (("Fe_plus", 1.0, "C+"), ("Fe_minus", -1.0, "C-")):
        # Off the square: a layer that covers the iron, no edge.
        signal = 1500.0 + 1200.0 * where * iron(sign, along)
        data = signal + rng.normal(0.0, 4.0, signal.shape)
        result.append(_dataset(name, data, FE_ENERGY, "Photon energy", "eV", x=x[0], y=x[0], polarization=polarization))
    return result


# ------------------------------------------------------------------ 3 XMLD map
def xmld_domains(rows: int, columns: int) -> np.ndarray:
    """Which of the three directions each pixel has: patches around points."""
    rng = np.random.default_rng(7)
    points = rng.uniform(0.0, 1.0, (26, 2)) * (rows, columns)
    y, x = np.mgrid[0:rows, 0:columns]
    nearest = np.argmin((y[..., None] - points[:, 0]) ** 2 + (x[..., None] - points[:, 1]) ** 2, axis=-1)
    return (np.arange(26) % 3)[nearest]


def _xmld_map(rng) -> list[ImageStack]:
    size = 160
    axes = np.asarray(Truth.AXES)[xmld_domains(size, size)]
    signal = 1.0 + Truth.XMLD * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - axes))
    data = 800.0 * signal + rng.normal(0.0, 9.0, signal.shape)
    axis = np.arange(size) * 0.03
    return [_dataset("XMLD_stack", data, LIGHT, "Light angle", "deg", x=axis, y=axis, FoVRot=0.0)]


# ----------------------------------------------------------------------- 4 XPS
def _xps(rng) -> list[xr.DataArray]:
    """Au 4f: each line a Voigt profile (0.31 eV of Lorentz, 0.55 eV of Gauss)
    with its partner 3.67 eV higher and 3/4 as large, on the steps of electrons
    that lost energy."""
    energy = np.round(np.arange(80.0, 92.001, 0.05), 3)
    peaks = np.zeros_like(energy)
    for position, share in ((Truth.AU_4F, 1.0 - Truth.AU_SHARE), (Truth.AU_4F + Truth.AU_SHIFT, Truth.AU_SHARE)):
        for shift, part in ((0.0, 1.0), (3.67, 0.75)):
            peaks += 6000.0 * share * part * voigt_profile(energy - position - shift, 0.55 / 2.354820045, 0.31 / 2.0)
    counts = 180.0 + peaks + 0.012 * np.cumsum(peaks)
    counts += rng.normal(0.0, 1.0, energy.size) * np.sqrt(counts)
    return [_spectrum("Au_4f", energy, counts, "Binding energy", "Counts")]


# ---------------------------------------------------------------------- 5 STXM
def oxide(centre: float, energy: np.ndarray) -> np.ndarray:
    """The optical density of 1 nm of an iron oxide at the L3 edge: about as the
    tables have it before and after the edge, with a white line of 0.03."""
    jump = 0.003 * (0.5 + np.arctan((energy - centre) / 0.6) / np.pi)
    return 0.0024 + jump + 0.030 * np.exp(-0.5 * ((energy - centre - 0.8) / 1.2) ** 2)


def _stxm(rng) -> list:
    energy = np.arange(700.0, 720.01, 0.5)
    x, y = _pixels(100, 130, 2.6)
    feo = Truth.FEO * _smooth(0.55 - np.hypot(x - 0.85, y - 1.0), 0.02)
    fe2o3 = Truth.FE2O3 * _smooth(0.55 - np.hypot(x - 1.65, y - 1.0), 0.02)
    density = oxide(707.0, energy)[:, None, None] * feo + oxide(709.0, energy)[:, None, None] * fe2o3
    density += rng.normal(0.0, 0.015, density.shape)
    stack = _dataset("oxides_OD", density, energy, "Photon energy", "eV", x=x[0], y=y[:, 0])
    stack.data_array.attrs[STXM_METADATA_KEY] = {"kind": OD_KIND}
    fine = np.arange(695.0, 725.01, 0.25)
    return [
        stack,
        _spectrum("FeO_1nm", fine, oxide(707.0, fine), "Photon energy", "OD of 1 nm"),
        _spectrum("Fe2O3_1nm", fine, oxide(709.0, fine), "Photon energy", "OD of 1 nm"),
    ]


# ------------------------------------------------------------------ 6 band map
def _band_map(rng) -> list[ImageStack]:
    energy = np.round(np.arange(-2.0, 0.201, 0.025), 3)
    k = np.round(np.linspace(-1.2, 1.2, 81), 4)
    e, ky, kx = np.meshgrid(energy, k, k, indexing="ij")
    centre = Truth.BAND_TOP + _HBAR2_OVER_2M * (kx**2 + ky**2) / Truth.BAND_MASS
    band = np.exp(-(((e - centre) / 0.09) ** 2)) + 0.25 * np.exp(-(((e + 1.3 - 0.15 * np.cos(2.6 * kx) * np.cos(2.6 * ky)) / 0.18) ** 2))
    filled = 1.0 / (np.exp(e / 0.025) + 1.0)
    data = 400.0 * (0.08 + band) * filled
    data += rng.normal(0.0, 1.0, data.shape) * np.sqrt(data + 4.0)
    return [_dataset("band_map", data, energy, "E - EF", "eV", x=k, y=k, unit="1/Å", labels=("kx", "ky"))]


# ----------------------------------------------------------- 7 magnetization map
# (centre x, centre y, half a side in µm, which way it turns: 1 is anticlockwise), from the middle, y up
_TWO_SQUARES = ((-2.0, 0.7, 1.5, 1), (2.1, -0.7, 1.5, -1))
_MARKS = ((-0.1, 2.7, 0.16), (0.4, -3.1, 0.13), (-3.9, -1.5, 0.14), (3.6, 1.9, 0.17), (0.2, 0.3, 0.12), (-1.6, -2.4, 0.13), (1.9, 3.4, 0.12))


def two_squares(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two magnetic squares with a closed flux: (where they are, m along x, m along y), y up."""
    where, along, up = (np.zeros_like(x) for _ in range(3))
    for centre_x, centre_y, half, turn in _TWO_SQUARES:
        u, v = x - centre_x, y - centre_y
        inside = _smooth(half - np.abs(u), 0.06) * _smooth(half - np.abs(v), 0.06)
        part = lambda one, other: _smooth(one - np.abs(other), 0.08)
        where += inside
        along += inside * turn * (part(-v, u) - part(v, u))
        up += inside * turn * (part(u, v) - part(-u, v))
    return where, along, up


def _azimuth_series(rng) -> list[ImageStack]:
    """The light goes to the right in the lab, and the sample is turned under
    it, anticlockwise. The camera shows the lab upside down (as image_frame has it)."""
    size, width, counts = 224, 10.0, 12000.0
    x, y = _pixels(size, size, width)
    lab_x, lab_y = x - x.mean(), y - y.mean()  # (the first row is the lowest one of the lab)
    grains = list(zip(rng.uniform(0, np.pi, 24), rng.uniform(0.25, 0.7, 24), rng.uniform(0, 6.28, 24)))  # of the film
    plus, minus = [], []
    for azimuth in AZIMUTHS:
        turn = np.deg2rad(azimuth + (rng.normal(0.0, 0.4) if azimuth else 0.0))
        shift = rng.uniform(-0.25, 0.25, 2) if azimuth else np.zeros(2)

        def on_sample(px, py):
            px, py = px - shift[0], py - shift[1]
            return px * np.cos(turn) + py * np.sin(turn), py * np.cos(turn) - px * np.sin(turn)

        def marks(px, py):
            px, py = on_sample(px, py)
            return sum(_smooth(radius - np.hypot(px - a, py - b), 0.04) for a, b, radius in _MARKS)

        u, v = on_sample(lab_x, lab_y)
        where, along, up = two_squares(u, v)
        film = 1.0 + 0.01 * sum(np.cos(2 * np.pi * (u * np.cos(a) + v * np.sin(a)) / period + phase) for a, period, phase in grains)
        xmcd = Truth.MAGNETIZATION * np.cos(np.deg2rad(Truth.GRAZING)) * (along * np.cos(turn) - up * np.sin(turn))
        # Behind each mark lies its shadow, along the light.
        shadow = np.max([marks(lab_x - step, lab_y) for step in np.arange(0.08, 0.41, 0.08)], axis=0)
        bright = counts * film * (0.6 + 0.4 * where) * (1.0 - 0.25 * shadow) * (1.0 - 0.6 * marks(lab_x, lab_y))
        for images, sign, flux in ((plus, 1.0, 1.0), (minus, -1.0, 1.0 + rng.normal(0.0, 0.01))):
            expected = flux * bright * (1.0 + sign * xmcd)
            images.append(expected + rng.normal(0.0, 1.0, expected.shape) * np.sqrt(expected))
    return [
        _dataset(name, images, AZIMUTHS, "Azimuth", "deg", x=x[0], y=x[0], polarization=polarization, FoVRot=0.0)
        for name, images, polarization in (("Co_plus", plus, "C+"), ("Co_minus", minus, "C-"))
    ]


# ------------------------------------------------------------------- the notebook
_SECTIONS: dict[str, str] = {
    FOLDERS[0]: f"""From raw images to an XMCD image. CL_raw and CR_raw are {Truth.FRAMES} frames each, taken with left and right circular light at the L3 edge of iron, and the sample drifts. flat_field shows only the detector.

a) Double-click CL_raw: the detector lays a mottled pattern and two scratches over the four squares. Select flat_field in the Data Browser, then Image > Normalise > By Image.
b) Double-click the new CL_raw_norm_img: pattern and scratches are gone. Choose Drift > Auto Drift, then press A for the average of the frames.
c) The same with CR_raw.
d) Click the average of CL, then ⌘-click the average of CR (Ctrl-click on Windows and Linux); their names end in _avg. Press Shift+X, Interactive XMC(L)D: w1 is CL, w2 is CR. Press Align, click the same speck of dust in both images, then Apply shift. Save XMCD keeps the result.
e) Double-click the result, hold Shift and drag a rectangle inside a triangle. Click inside it and choose ROI stats: V_avg, the mean, is the answer.

Answer: +{Truth.ASYMMETRY:.2f} in the bright triangles, -{Truth.ASYMMETRY:.2f} in the dark ones, 0 in the others and beside the squares.""",
    FOLDERS[1]: f"""Magnetic moments from XMCD spectra. Fe_plus and Fe_minus are images of one square at {FE_ENERGY.size} energies over the L edges of iron, one stack for each circular polarization.

a) Double-click Fe_plus and move the slider to about 708 eV: four triangles appear. Hold Shift and drag a rectangle inside the lower one. (Z shows its spectrum.)
b) Magnetism > XMCD Sum Rules… takes the same area in Fe_minus and finds the element and the edges.

Answer: orbital moment {Truth.ORBITAL:.2f} and spin moment {Truth.SPIN:.2f} µB per atom, with {Truth.HOLES} holes and for fully circular light along the magnetization. In the upper triangle, magnetized the other way, both are negative.""",
    FOLDERS[2]: f"""Which way the spins lie. XMLD_stack has {LIGHT.size} images; from one to the next the linear polarization of the light was turned by 15 degrees, from -90 to 90. In this sample the spins lie along the polarization at which a patch is brightest.

a) Select XMLD_stack, then Magnetism > Fit XMLD Map… with First angle -90 and Angle step 15.
b) Double-click the new map whose name ends in xmld_angle, then Magnetism > Arrow Map…

Answer: patches with three directions, {', '.join(f'{one:.0f}' for one in Truth.AXES)} degrees. (The map is the stack upside down: athina flips it to how the light sees the sample.)""",
    FOLDERS[3]: f"""A core level with two components: Au_4f.

a) Double-click Au_4f, then Analysis > Peak Fitting…
b) Press + Element… and choose Au 4f. Do it twice. Drag the circle of the second one onto the top of the small peak at about {Truth.AU_4F + 1:.0f} eV.
c) Run fit.

Answer: 4f7/2 at {Truth.AU_4F:.2f} and {Truth.AU_4F + Truth.AU_SHIFT:.2f} eV, and {100 * Truth.AU_SHARE:.0f} % of the area is in the second (its two lines together).""",
    FOLDERS[4]: f"""How much of each oxide. oxides_OD is a stack of optical densities; FeO_1nm and Fe2O3_1nm are the spectra of 1 nm of each oxide.

a) Double-click oxides_OD, then STXM > Reference Fit…
b) From Data Browser: add FeO_1nm, then Fe2O3_1nm (each once: the list keeps them from the last time). Press Fit all.
c) The maps are in the new folder oxides_OD reference fit. Double-click the two named after the oxides: their values are nanometres.

Answer: {Truth.FEO:.0f} nm of FeO in the left disc and {Truth.FE2O3:.0f} nm of Fe2O3 in the right one. Where the discs overlap there is both.""",
    FOLDERS[5]: f"""A band map: band_map holds the intensity over energy and the two momenta, kx and ky.

a) Double-click band_map, then View > Slice Viewer. Drag the lines in the three pictures: the cuts follow.
b) Draw path makes a cut along any line.

Answer: a sharp band that opens downwards, with its top at {Truth.BAND_TOP:.2f} eV; the Fermi level is at 0. (A second, broad band lies deeper.)""",
    FOLDERS[6]: f"""The direction of the magnetization in every pixel, from XMCD images at {AZIMUTHS.size} azimuths of the sample. Co_plus and Co_minus hold the images of the two helicities, one layer for each azimuth. The light comes in {Truth.GRAZING:.0f} degrees above the surface and goes to the right.

a) Click Co_plus, then ⌘-click Co_minus (Ctrl-click on Windows and Linux), and choose Magnetism > Magnetization Map… w1 is Co_plus.
b) Step through the images with the arrow keys: the sample stands still, and only the light turns. The orange arrow lies along the shadows of the dark specks.
c) Hold Shift and drag a rectangle beside the two squares, where nothing is magnetic, then a second one on the other side of them. All four answers have a green tick now. Save Maps.
d) Double-click Co_plus_m_angle in the new folder, then Magnetism > Arrow Map…

Answer: in both squares the magnetization goes round, anticlockwise in the left one and clockwise in the right one. In the left square it points to 0 degrees in the lowest triangle, to 90 in the right, to 180 in the uppermost and to -90 in the left one. Co_plus_m_inplane is {Truth.MAGNETIZATION:.2f} there.""",
}


def section(name: str) -> str:
    """The steps of one folder: its note, and its part of the notebook."""
    return _SECTIONS[name]


def text() -> str:
    """The notebook "Start here"."""
    parts = [
        "This is a made-up experiment to try athina with. Every folder is one kind of work. The right answer is known, because it was put into the data.",
        "",
        "Nothing here can break. File > Open Example Experiment gives a fresh copy at any time; File > Save Experiment As… keeps yours.",
        "",
        "What you make appears below the folders. This notebook is in UserData, at the top.",
        "",
        "One thing that helps everywhere: ⌘K (Ctrl+K on Windows and Linux) finds a command by what you want to do.",
    ]
    for name in FOLDERS:
        parts += ["", "", name.upper(), "", section(name)]
    return "\n".join(parts) + "\n"
