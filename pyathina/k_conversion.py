"""Angles to momentum (Data > Convert Angles to k…, the user's pick 2A of
2026-12-19): photoemission data measured against one or two emission angles
(and, for kz, against the photon energy) put on axes of k in 1/Å.

For a free electron in the vacuum, ``k = K · √Ekin`` with
``K = √(2 mₑ) / ħ = 0.5123167 Å⁻¹ eV^-½``. α is the angle along the
analyser's slit and β the second angle, both from normal emission:

* one angle: ``k = K √Ekin sin α``;
* two angles, the second a **tilt** of the sample about the slit's
  direction (a manipulator scan): ``k₁ = K √Ekin sin α``,
  ``k₂ = K √Ekin cos α sin β``;
* two angles, the second set by the analyser's **deflector** (a Scienta
  DA30 map): ``k₁ = K √Ekin α sinc η``, ``k₂ = K √Ekin β sinc η`` with
  ``η = √(α² + β²)`` and ``sinc η = sin η / η`` (Y. Ishida and S. Shin,
  Rev. Sci. Instrum. 89, 043903 (2018));
* a photon-energy scan (kz): ``k∥ = K √Ekin sin α``,
  ``kz = K √(Ekin cos² α + V₀)`` with the inner potential V₀.

The tilt and deflector forms and the kz one are those of erlabpy's momentum
conversion (its Type 1/2 and DA configurations at zero offsets, signs left
aside); the constant is also PyARPES's. Checked against both on 2026-12-19:
athina's first two-angle form had the cosine on the other axis.

The kinetic energy comes from the energy axis: itself, or
``hν − φ − E_B`` for a binding energy counted positive below the Fermi
level, or ``hν − φ + (E − E_F)``.

The result has an even k grid for all energies. Each of its points is looked
up at the angles (and photon energy) it came from, between the measured
values linearly; outside them it is empty (NaN). Intensities are not
rescaled by the change of the axes (no Jacobian).
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina import complex_data
from pyathina.experiment import forget_scale_bars
from pyathina.image_operations import LAYER_METADATA_KEYS, RADIAN_UNITS, forget_layer_values, forget_saved_drift
from pyathina.models import ImageStack, ev_in
from pyathina.resampling import _GAP_WEIGHT

# √(2 mₑ · 1 eV) / ħ in 1/Å (CODATA 2018).
K_PER_ROOT_EV = math.sqrt(2.0 * 9.1093837015e-31 * 1.602176634e-19) / 1.054571817e-34 * 1e-10
ENERGY_KINDS = {
    "kinetic": "Kinetic energy",
    "binding": "Binding energy (positive below E_F)",
    "fermi": "E − E_F",
}
_DIMENSION = {"z": 0, "y": 1, "x": 2}
# Angles (rad) and k (in K √Ekin) that differ by less are the same but for
# rounding, also of a file in single precision.
_ROUNDING = 1e-6


@dataclass(frozen=True)
class KSettings:
    """What the axes are. ``second`` is None (one angle), "angle" (a second
    angle on ``second_axis``) or "photon" (photon energies on it: kz)."""

    energy_axis: str
    angle_axis: str
    energy_kind: str = "kinetic"
    photon_energy: float = 0.0
    work_function: float = 0.0
    angle_zero: float = 0.0
    second: str | None = None
    second_axis: str | None = None
    second_zero: float = 0.0
    inner_potential: float = 0.0
    geometry: str = "tilt"  # of two angles: "tilt" or "deflector"
    points: int | None = None  # of the first k axis; None: as many as angles
    second_points: int | None = None


def kinetic_energy(energy, kind: str, photon_energy=0.0, work_function: float = 0.0):
    """The kinetic energy for values of the energy axis."""
    energy = np.asarray(energy, dtype=np.float64)
    if kind == "kinetic":
        return energy + 0.0 * np.asarray(photon_energy, dtype=np.float64)
    if kind == "binding":
        return photon_energy - work_function - energy
    if kind == "fermi":
        return photon_energy - work_function + energy
    raise ValueError(f"Unknown kind of energy {kind!r}.")


def energy_values(stack: ImageStack, axis: str) -> np.ndarray:
    """The axis' energies in eV: an axis in meV or keV is scaled (it was
    read as eV: −10 to 5 meV gave kinetic energies 15 eV apart)."""
    values = np.asarray(getattr(stack, f"{axis}_coords"), dtype=np.float64)
    return values * (ev_in(stack.axis_units(axis)) or 1.0)


def _radians(stack: ImageStack, axis: str, zero: float) -> np.ndarray:
    """The axis' angles from normal emission, in radians (the axis is in
    degrees unless its unit says radians). ``zero``, the angle of normal
    emission, is in degrees whatever the axis is in, as the dialog asks it."""
    values = np.asarray(getattr(stack, f"{axis}_coords"), dtype=np.float64)
    if stack.axis_units(axis).strip().casefold() in RADIAN_UNITS:
        return values - np.radians(float(zero))
    return np.radians(values - float(zero))


def _pixel(values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Where ``wanted`` lies among the axis' ``values`` (ascending or
    descending), as a fractional index; NaN outside them."""
    values = np.asarray(values, dtype=np.float64)
    index = np.arange(values.size, dtype=np.float64)
    if values.size > 1 and values[0] > values[-1]:
        values, index = values[::-1], index[::-1]
    # The k axis ends at the outermost angles: worked back from k, one came
    # out a rounding error further out, and the last measured point was empty.
    first, last = values[0], values[-1]
    slack = 1e-9 * (last - first) if values.size > 1 else _ROUNDING
    wanted = np.where((wanted < first) & (wanted >= first - slack), first, wanted)
    wanted = np.where((wanted > last) & (wanted <= last + slack), last, wanted)
    return np.interp(wanted, values, index, left=np.nan, right=np.nan)


def two_angles_to_k(alpha, beta, geometry: str):
    """(k₁, k₂) / (K √Ekin) for the angles α along the slit and β (radians,
    from normal emission), see the module's text."""
    if geometry == "tilt":
        return np.sin(alpha) * np.ones_like(beta), np.cos(alpha) * np.sin(beta)
    if geometry == "deflector":
        scale = np.sinc(np.hypot(alpha, beta) / np.pi)  # sin η / η
        return alpha * scale, beta * scale
    raise ValueError(f"Unknown geometry {geometry!r}.")


def k_to_two_angles(k1, k2, geometry: str):
    """The angles (α, β) in radians of ``k₁`` and ``k₂``, both already
    divided by K √Ekin; NaN where no electron of that energy has such a k."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if geometry == "tilt":
            alpha = np.arcsin(k1)
            return alpha, np.arcsin(k2 / np.cos(alpha))
        if geometry == "deflector":
            across = np.hypot(k1, k2)
            eta = np.arctan2(across, np.sqrt(1.0 - k1**2 - k2**2))
            scale = np.where(across > 0.0, eta / np.where(across > 0.0, across, 1.0), 1.0)
            return k1 * scale, k2 * scale
    raise ValueError(f"Unknown geometry {geometry!r}.")


def _with_normal(angles: np.ndarray) -> np.ndarray:
    """The angles with normal emission among them when it lies between two: a
    k can be largest there. (Over the measured angles alone the k axis ended
    too early without one at 0°, and the column at k = 0 was empty.)"""
    return np.union1d(angles, 0.0) if np.min(angles) < 0.0 < np.max(angles) else angles


def _k_axis(reach: np.ndarray, largest: float, measured: int, points: int | None) -> np.ndarray:
    """The even axis over all k of ``reach``: of ``points``, or of as many as
    were ``measured``. ``largest`` is the k of 90°, for the rounding."""
    low, high = float(np.min(reach)), float(np.max(reach))
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError("No k could be worked out: check the energies and the angles.")
    count = int(points or measured)
    if high - low <= _ROUNDING * largest:
        # (Angles averaged to one give 1e-16° for 0°.)
        low = 0.0 if abs(low) <= _ROUNDING * largest else low
        if count > 1:
            raise ValueError(f"All the data are at one k ({low:.4g} 1/Å): {count} points along k cannot be made of them.")
        return np.array([low])
    if measured == 1:
        raise ValueError(
            f"An axis with a single value cannot become one of k: over the other axes its k runs from {low:.4g} "
            f"to {high:.4g} 1/Å, with nothing measured between."
        )
    if count < 2:
        raise ValueError(f"One point cannot hold k from {low:.4g} to {high:.4g} 1/Å: take two points along k or more.")
    return np.linspace(low, high, count)


@dataclass(frozen=True)
class _Reading:
    """What the settings read from a stack: the energies as they are in eV and
    as kinetic ones (for a photon-energy scan of each energy and photon
    energy), the angles in radians from normal emission, and the k axes."""

    energy: np.ndarray
    kinetic: np.ndarray
    alpha: np.ndarray
    second: np.ndarray | None  # the second angles in radians, or the photon energies in eV
    k1: np.ndarray
    k2: np.ndarray | None
    # Where the two angles of a deflector map together are 90° or more.
    beyond: np.ndarray | None


def _read(stack: ImageStack, settings: KSettings) -> _Reading:
    """All that a conversion needs besides the data, or the ValueError that
    says why there can be none. For the dialog and the conversion alike: the
    dialog showed a range of k for choices that the conversion refused."""
    if complex_data.is_complex(stack.data):
        raise ValueError("Complex data: choose a part to show first (Show as).")
    axes = [settings.energy_axis, settings.angle_axis] + ([settings.second_axis] if settings.second else [])
    if len(set(axes)) != len(axes) or any(axis not in _DIMENSION for axis in axes):
        raise ValueError("The energy and the angles need an axis each.")
    if settings.second not in (None, "angle", "photon"):
        raise ValueError(f"Unknown second axis {settings.second!r}.")
    if settings.second == "photon" and settings.energy_kind == "kinetic":
        raise ValueError(
            "kz from a photon-energy scan needs binding energies (or E − E_F): "
            "a kinetic energy does not say which state it came from."
        )
    energy = energy_values(stack, settings.energy_axis)
    alpha = _radians(stack, settings.angle_axis, settings.angle_zero)
    if np.any(np.abs(alpha) >= np.pi / 2.0):
        raise ValueError("Angles of 90° or more from normal emission: check the normal-emission angle and the axis' unit.")
    second = None
    if settings.second == "angle":
        second = _radians(stack, settings.second_axis, settings.second_zero)
        if np.any(np.abs(second) >= np.pi / 2.0):
            raise ValueError("Angles of 90° or more from normal emission on the second axis.")
        if settings.geometry == "deflector" and np.hypot(np.abs(alpha).min(), np.abs(second).min()) >= np.pi / 2.0:
            raise ValueError(
                "The two angles together are 90° or more from normal emission everywhere: "
                "check the normal-emission angles and the axes' units."
            )
    elif settings.second == "photon":
        second = energy_values(stack, settings.second_axis)
    for values in (alpha, second):
        if values is not None and values.size > 1 and np.any(np.diff(values) * np.sign(values[-1] - values[0]) <= 0.0):
            raise ValueError("An axis to convert must rise or fall all the way.")
    photon_scan = settings.second == "photon"
    kinetic = kinetic_energy(
        energy[:, None] if photon_scan else energy, settings.energy_kind,
        second[None, :] if photon_scan else settings.photon_energy, settings.work_function,
    )
    if not np.all(kinetic > 0.0):
        raise ValueError(
            "The kinetic energy is not positive everywhere: check the photon energy, "
            "the work function and the kind of the energy axis."
        )
    # All that was measured: with the angles on one side of normal emission
    # the lowest energy holds the smallest k (taking both ends from the
    # highest cut 23 % off a 60 eV row).
    e_ends = np.array([np.min(kinetic), np.max(kinetic)])
    roots = K_PER_ROOT_EV * np.sqrt(e_ends)
    a = _with_normal(alpha)
    reach2 = beyond = None
    if settings.second == "angle":
        b = _with_normal(second)
        units = two_angles_to_k(a[None, :], b[:, None], settings.geometry)
        if settings.geometry == "deflector":
            # The two angles make one from normal emission, η, and no
            # electron leaves the sample at 90° or more: the formula gives
            # such a pair the k of another one at 180° − η.
            below = np.hypot(a[None, :], b[:, None]) < np.pi / 2.0
            units = tuple(unit[below] for unit in units)
            beyond = np.hypot(alpha[None, :], second[:, None]) >= np.pi / 2.0
        reach1, reach2 = (np.multiply.outer(roots, [unit.min(), unit.max()]) for unit in units)
    else:
        reach1 = np.multiply.outer(roots, np.sin(a))
        if photon_scan:
            reach2 = K_PER_ROOT_EV * np.sqrt(np.multiply.outer(e_ends, np.cos(a) ** 2) + float(settings.inner_potential))
    largest = float(roots[1])
    return _Reading(
        energy, kinetic, alpha, second, _k_axis(reach1, largest, alpha.size, settings.points),
        None if reach2 is None else _k_axis(reach2, largest, second.size, settings.second_points), beyond,
    )


def _k_attrs(name: str) -> dict:
    return {"long_name": name, "units": "1/Å"}


def convert(stack: ImageStack, settings: KSettings) -> ImageStack:
    """``stack`` on axes of k (see the module's text)."""
    read = _read(stack, settings)
    data = np.asarray(stack.data, dtype=np.float64)
    alpha = read.alpha
    da = stack.data_array
    names = {"x": "kx", "y": "ky", "z": "k"}
    e_dim, a_dim = _DIMENSION[settings.energy_axis], _DIMENSION[settings.angle_axis]
    new_coords = {axis: da.coords[axis].copy(deep=True) for axis in da.dims}

    if settings.second is None:
        k = read.k1
        other = next(d for d in range(3) if d not in (e_dim, a_dim))
        moved = np.transpose(data, (other, e_dim, a_dim))
        # Pixels without a value are filled to interpolate, and what they
        # reach is emptied after it: NaN counted 0 times is NaN, and k = 0
        # lost the value measured at normal emission beside one.
        gaps = ~np.isfinite(moved)
        any_gap = bool(gaps.any())
        if any_gap:
            moved = np.where(gaps, 0.0, moved)
        result = np.full((moved.shape[0], read.energy.size, k.size), np.nan)
        for j, root in enumerate(K_PER_ROOT_EV * np.sqrt(read.kinetic)):
            with np.errstate(invalid="ignore"):
                position = _pixel(alpha, np.arcsin(k / root))
            inside = np.isfinite(position)
            low = np.clip(np.floor(position[inside]).astype(int), 0, max(alpha.size - 2, 0))
            weight = position[inside] - low
            high = np.minimum(low + 1, alpha.size - 1)
            line = moved[:, j, :]
            values = line[:, low] * (1.0 - weight) + line[:, high] * weight
            if any_gap:
                empty = gaps[:, j, :]
                values[empty[:, low] * (1.0 - weight) + empty[:, high] * weight > _GAP_WEIGHT] = np.nan
            result[:, j, inside] = values
        result = np.transpose(result, np.argsort((other, e_dim, a_dim)))
        new_coords[settings.angle_axis] = xr.DataArray(k, dims=(settings.angle_axis,), attrs=_k_attrs(names[settings.angle_axis]))
    else:
        s_dim = _DIMENSION[settings.second_axis]
        moved = np.transpose(data, (e_dim, s_dim, a_dim))  # energy, second, first angle
        k1, k2 = read.k1, read.k2
        result = np.full((read.energy.size, k2.size, k1.size), np.nan)
        if settings.second == "angle":
            if read.beyond is not None and read.beyond.any():
                moved = np.where(read.beyond, np.nan, moved)
            for j, root in enumerate(K_PER_ROOT_EV * np.sqrt(read.kinetic)):
                a, b = k_to_two_angles(k1[None, :] / root, k2[:, None] / root, settings.geometry)
                result[j] = _bilinear(moved[j], _pixel(read.second, b), _pixel(alpha, a))
            second_name = names[settings.second_axis]
        else:
            v0 = float(settings.inner_potential)
            for j, value in enumerate(read.energy):
                with np.errstate(invalid="ignore"):
                    across = (k2[:, None] / K_PER_ROOT_EV) ** 2 - v0  # Ekin cos² α
                    along = (k1[None, :] / K_PER_ROOT_EV) ** 2  # Ekin sin² α
                    e_k = across + along
                    a = np.arctan2(np.sign(k1[None, :]) * np.sqrt(along), np.sqrt(across))
                # The photon energy that gives this kinetic energy at this state.
                h = e_k + settings.work_function + (value if settings.energy_kind == "binding" else -value)
                result[j] = _bilinear(moved[j], _pixel(read.second, h), _pixel(alpha, a))
            second_name = "kz"
        result = np.transpose(result, np.argsort((e_dim, s_dim, a_dim)))
        first_name = names[settings.angle_axis] if settings.second == "angle" else "k"
        if first_name == second_name:
            first_name = "k"
        new_coords[settings.angle_axis] = xr.DataArray(k1, dims=(settings.angle_axis,), attrs=_k_attrs(first_name))
        new_coords[settings.second_axis] = xr.DataArray(k2, dims=(settings.second_axis,), attrs=_k_attrs(second_name))

    attrs = deepcopy(dict(da.attrs))
    if "x" in (settings.angle_axis, settings.second_axis):
        forget_scale_bars(attrs)
    if "z" in (settings.angle_axis, settings.second_axis):
        # The layers are planes of k now, each mixed from several of the
        # source's: the names and metadata of those are not theirs.
        for key in LAYER_METADATA_KEYS:
            attrs.pop(key, None)
        forget_layer_values(attrs, stack.n_images)
    # Shifts in the pixels of angles are none in those of k.
    forget_saved_drift(attrs)
    converted = xr.DataArray(result, dims=da.dims, coords=new_coords, attrs=attrs, name=da.name)
    return ImageStack.from_xarray(converted, name=stack.name, source_path=stack.source_path)


def _bilinear(plane: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """``plane`` at fractional (rows, columns), linearly between its
    pixels; NaN where either is NaN (outside the measured values), and where
    a pixel without a value counts."""
    outside = ~(np.isfinite(rows) & np.isfinite(columns))
    places = [np.where(outside, 0.0, rows), np.where(outside, 0.0, columns)]
    gaps = ~np.isfinite(plane)
    result = ndimage.map_coordinates(np.where(gaps, 0.0, plane), places, order=1, mode="nearest")
    if gaps.any():
        result[ndimage.map_coordinates(gaps.astype(np.float64), places, order=1, mode="nearest") > _GAP_WEIGHT] = np.nan
    result[outside] = np.nan
    return result


def k_extent(stack: ImageStack, settings: KSettings) -> dict:
    """What a conversion would read and give, without converting: the
    angles of the first axis in degrees, the kinetic energies, and the k
    range of the first axis over them. For the dialog, so that a
    wrong axis or unit shows before the conversion. ``beyond`` is the part of
    a deflector map that has no k. ValueError as :func:`convert`."""
    read = _read(stack, settings)
    return {
        "angles_deg": (float(np.degrees(read.alpha.min())), float(np.degrees(read.alpha.max()))),
        "kinetic_eV": (float(np.min(read.kinetic)), float(np.max(read.kinetic))),
        "k": (float(read.k1[0]), float(read.k1[-1])),
        "beyond": 0.0 if read.beyond is None else float(read.beyond.mean()),
    }


def beyond_remark(extent: dict) -> str:
    """A word when a part of a deflector map has no k ("" when all has)."""
    if not extent["beyond"]:
        return ""
    return f"{100.0 * extent['beyond']:.3g} % of the directions are 90° or more from normal emission and stay empty"
