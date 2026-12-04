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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc

from pyathina import peak_fit as pf

# Lines often used to calibrate (their energies come from the XPS table).
REFERENCE_LINES = (("Au", "4f7/2"), ("Ag", "3d5/2"), ("Cu", "2p3/2"), ("C", "1s"))
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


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


@dataclass
class FermiEdge:
    position: float
    position_error: float | None
    fwhm: float  # of the Gaussian that broadens the step
    curve: np.ndarray  # the fit at the data's energies

    def shift(self) -> float:
        """The shift that puts the edge at 0 eV binding energy."""
        return -float(self.position)


def _step(x, position: float, sigma: float, *, binding_energy: bool) -> np.ndarray:
    sign = -1.0 if binding_energy else 1.0
    return 0.5 * erfc(sign * (x - position) / (math.sqrt(2.0) * max(sigma, 1e-9)))


def fermi_edge(x, y, *, binding_energy: bool = True, fit_range=None) -> FermiEdge:
    """Fit the Fermi edge of a metal in the data (within ``fit_range``)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if fit_range is not None:
        low, high = sorted(float(v) for v in fit_range)
        keep &= (x >= low) & (x <= high)
    xs, ys = x[keep], y[keep]
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    if xs.size < 8:
        raise ValueError("The Fermi edge needs at least eight points.")
    kernel = np.ones(5) / 5.0
    smooth = np.convolve(np.pad(ys, 2, mode="edge"), kernel, mode="valid")
    slope = np.gradient(smooth, xs)
    steepest = int(np.argmax(slope if binding_energy else -slope))
    edge = float(xs[steepest])
    span = float(xs[-1] - xs[0])
    step = float(np.median(np.diff(xs)))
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
    result = least_squares(lambda v: model(v) - ys, start, bounds=(lower, upper), x_scale="jac")
    if not result.success:
        raise ValueError(f"The Fermi edge could not be fitted: {result.message}")
    dof = max(xs.size - start.size, 1)
    variance = 2.0 * float(result.cost) / dof
    try:
        covariance = np.linalg.pinv(result.jac.T @ result.jac) * variance
        error = float(math.sqrt(max(covariance[0, 0], 0.0)))
    except (np.linalg.LinAlgError, ValueError):
        error = None
    position, sigma, height, tilt, base = (float(v) for v in result.x)
    full = base + (height + tilt * (x - position)) * _step(
        x, position, sigma, binding_energy=binding_energy
    )
    return FermiEdge(position, error, sigma * _FWHM_PER_SIGMA, full)
