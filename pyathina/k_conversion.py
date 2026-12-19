"""Angles to momentum (Data > Convert Angles to k…, the user's pick 2A of
2026-12-19): photoemission data measured against one or two emission angles
(and, for kz, against the photon energy) put on axes of k in 1/Å.

For a free electron in the vacuum, ``k = K · √Ekin`` with
``K = √(2 mₑ) / ħ = 0.5123167 Å⁻¹ eV^-½``. With the first angle α (along
the analyser's slit) and the second β (the tilt across it), both from normal
emission, the electron leaves along
``(sin α cos β, sin β, cos α cos β)``:

* one angle: ``k = K √Ekin sin α``;
* two angles: ``k₁ = K √Ekin sin α cos β``, ``k₂ = K √Ekin sin β``;
* a photon-energy scan (kz): ``k∥ = K √Ekin sin α``,
  ``kz = K √(Ekin cos² α + V₀)`` with the inner potential V₀.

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
from pyathina.image_operations import RADIAN_UNITS
from pyathina.models import ImageStack

# √(2 mₑ · 1 eV) / ħ in 1/Å (CODATA 2018).
K_PER_ROOT_EV = math.sqrt(2.0 * 9.1093837015e-31 * 1.602176634e-19) / 1.054571817e-34 * 1e-10
ENERGY_KINDS = {
    "kinetic": "Kinetic energy",
    "binding": "Binding energy (positive below E_F)",
    "fermi": "E − E_F",
}
_DIMENSION = {"z": 0, "y": 1, "x": 2}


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


def _radians(stack: ImageStack, axis: str, zero: float) -> np.ndarray:
    """The axis' angles from normal emission, in radians (the axis is in
    degrees unless its unit says radians)."""
    values = np.asarray(getattr(stack, f"{axis}_coords"), dtype=np.float64) - float(zero)
    if stack.axis_units(axis).strip().casefold() in RADIAN_UNITS:
        return values
    return np.radians(values)


def _pixel(values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Where ``wanted`` lies among the axis' ``values`` (ascending or
    descending), as a fractional index; NaN outside them."""
    values = np.asarray(values, dtype=np.float64)
    index = np.arange(values.size, dtype=np.float64)
    if values.size > 1 and values[0] > values[-1]:
        values, index = values[::-1], index[::-1]
    if values.size > 1 and np.any(np.diff(values) <= 0.0):
        raise ValueError("An axis to convert must rise or fall all the way.")
    return np.interp(wanted, values, index, left=np.nan, right=np.nan)


def _even(low: float, high: float, count: int) -> np.ndarray:
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError("No k could be worked out: check the energies and the angles.")
    return np.linspace(low, high, max(2, int(count)))


def _k_attrs(name: str) -> dict:
    return {"long_name": name, "units": "1/Å"}


def convert(stack: ImageStack, settings: KSettings) -> ImageStack:
    """``stack`` on axes of k (see the module's text)."""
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
    data = np.asarray(stack.data, dtype=np.float64)
    energy = np.asarray(getattr(stack, f"{settings.energy_axis}_coords"), dtype=np.float64)
    alpha = _radians(stack, settings.angle_axis, settings.angle_zero)
    if np.any(np.abs(alpha) >= np.pi / 2.0):
        raise ValueError("Angles of 90° or more from normal emission: check the normal-emission angle and the axis' unit.")
    count = settings.points or alpha.size
    da = stack.data_array
    names = {"x": "kx", "y": "ky", "z": "k"}

    def kinetic(photon=settings.photon_energy):
        values = kinetic_energy(energy, settings.energy_kind, photon, settings.work_function)
        if not np.all(values > 0.0):
            raise ValueError(
                "The kinetic energy is not positive everywhere: check the photon energy, "
                "the work function and the kind of the energy axis."
            )
        return values

    e_dim, a_dim = _DIMENSION[settings.energy_axis], _DIMENSION[settings.angle_axis]
    new_coords = {axis: da.coords[axis].copy(deep=True) for axis in da.dims}

    if settings.second is None:
        e_kin = kinetic()
        reach = K_PER_ROOT_EV * np.sqrt(e_kin)[:, None] * np.sin(alpha)[None, :]
        k = _even(float(reach.min()), float(reach.max()), count)
        other = next(d for d in range(3) if d not in (e_dim, a_dim))
        moved = np.transpose(data, (other, e_dim, a_dim))
        result = np.full((moved.shape[0], energy.size, k.size), np.nan)
        for j, root in enumerate(K_PER_ROOT_EV * np.sqrt(e_kin)):
            with np.errstate(invalid="ignore"):
                position = _pixel(alpha, np.arcsin(k / root))
            inside = np.isfinite(position)
            low = np.clip(np.floor(position[inside]).astype(int), 0, max(alpha.size - 2, 0))
            weight = position[inside] - low
            high = np.minimum(low + 1, alpha.size - 1)
            line = moved[:, j, :]
            result[:, j, inside] = line[:, low] * (1.0 - weight) + line[:, high] * weight
        result = np.transpose(result, np.argsort((other, e_dim, a_dim)))
        new_coords[settings.angle_axis] = xr.DataArray(k, dims=(settings.angle_axis,), attrs=_k_attrs(names[settings.angle_axis]))
    else:
        s_dim = _DIMENSION[settings.second_axis]
        moved = np.transpose(data, (e_dim, s_dim, a_dim))  # energy, second, first angle
        if settings.second == "angle":
            beta = _radians(stack, settings.second_axis, settings.second_zero)
            if np.any(np.abs(beta) >= np.pi / 2.0):
                raise ValueError("Angles of 90° or more from normal emission on the second axis.")
            roots = K_PER_ROOT_EV * np.sqrt(kinetic())
            reach1 = roots[:, None, None] * np.sin(alpha)[None, None, :] * np.cos(beta)[None, :, None]
            reach2 = roots[:, None] * np.sin(beta)[None, :]
            k1 = _even(float(reach1.min()), float(reach1.max()), count)
            k2 = _even(float(reach2.min()), float(reach2.max()), settings.second_points or beta.size)
            result = np.full((energy.size, k2.size, k1.size), np.nan)
            for j, root in enumerate(roots):
                with np.errstate(invalid="ignore", divide="ignore"):
                    sin_beta = k2 / root
                    b = np.arcsin(sin_beta)
                    a = np.arcsin(k1[None, :] / (root * np.cos(b)[:, None]))
                rows = np.broadcast_to(_pixel(beta, b)[:, None], a.shape)
                columns = _pixel(alpha, a)
                result[j] = _bilinear(moved[j], rows, columns)
            second_name = names[settings.second_axis]
        else:
            photon = np.asarray(getattr(stack, f"{settings.second_axis}_coords"), dtype=np.float64)
            v0 = float(settings.inner_potential)
            e_kin = kinetic_energy(energy[:, None], settings.energy_kind, photon[None, :], settings.work_function)
            if not np.all(e_kin > 0.0):
                raise ValueError(
                    "The kinetic energy is not positive everywhere: check the work function "
                    "and the kind of the energy axis."
                )
            reach1 = K_PER_ROOT_EV * np.sqrt(e_kin)[:, :, None] * np.sin(alpha)[None, None, :]
            reach2 = K_PER_ROOT_EV * np.sqrt(e_kin[:, :, None] * np.cos(alpha)[None, None, :] ** 2 + v0)
            k1 = _even(float(reach1.min()), float(reach1.max()), count)
            k2 = _even(float(reach2.min()), float(reach2.max()), settings.second_points or photon.size)
            result = np.full((energy.size, k2.size, k1.size), np.nan)
            for j, value in enumerate(energy):
                with np.errstate(invalid="ignore"):
                    across = (k2[:, None] / K_PER_ROOT_EV) ** 2 - v0  # Ekin cos² α
                    along = (k1[None, :] / K_PER_ROOT_EV) ** 2  # Ekin sin² α
                    e_k = across + along
                    a = np.arctan2(np.sign(k1[None, :]) * np.sqrt(along), np.sqrt(across))
                # The photon energy that gives this kinetic energy at this state.
                h = e_k + settings.work_function + (value if settings.energy_kind == "binding" else -value)
                result[j] = _bilinear(moved[j], _pixel(photon, h), _pixel(alpha, a))
            second_name = "kz"
        result = np.transpose(result, np.argsort((e_dim, s_dim, a_dim)))
        first_name = names[settings.angle_axis] if settings.second == "angle" else "k"
        if first_name == second_name:
            first_name = "k"
        new_coords[settings.angle_axis] = xr.DataArray(k1, dims=(settings.angle_axis,), attrs=_k_attrs(first_name))
        new_coords[settings.second_axis] = xr.DataArray(k2, dims=(settings.second_axis,), attrs=_k_attrs(second_name))

    converted = xr.DataArray(result, dims=da.dims, coords=new_coords, attrs=deepcopy(dict(da.attrs)), name=da.name)
    return ImageStack.from_xarray(converted, name=stack.name, source_path=stack.source_path)


def _bilinear(plane: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """``plane`` at fractional (rows, columns), linearly between its
    pixels; NaN where either is NaN (outside the measured values)."""
    outside = ~(np.isfinite(rows) & np.isfinite(columns))
    result = ndimage.map_coordinates(
        plane, [np.where(outside, 0.0, rows), np.where(outside, 0.0, columns)], order=1, mode="nearest"
    )
    result[outside] = np.nan
    return result
