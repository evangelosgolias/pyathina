"""Fit maps: the model of a Peak fitting window fitted in every pixel of a
stack (energies × rows × columns).

Each pixel starts from the window's fit; only what the options free may
change there (by default the heights and the background). The maps: the
area of each component (its lines together, over the fit range), its share
of the area of all peaks, its position (when positions are free) and the
residual standard error of the fit.

When neither positions nor widths are free (and a Shirley background keeps
its k), the model is linear in what is free, so all pixels are solved at
once by linear least squares: fast, and the same as fitting each pixel (a
pixel whose heights cross the fit's bounds is solved again within them). A
background that comes from the data (Shirley or Tougaard of the data, the
edge steps through points) is made for each pixel from its own spectrum.
Otherwise each pixel is fitted on its own (:func:`peak_fit.fit_spectrum`),
positions within a window around the window's fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from pyathina import peak_fit as pf
from pyathina import xas_edges as xe
from pyathina.models import within
from pyathina.moment_maps import bin_stack, changing_bins

VALUES_PER_BLOCK = 2_000_000


@dataclass
class FitMapOptions:
    heights: bool = True
    background: bool = True  # its parameters (offset, slope, Shirley k)
    positions: bool = False
    position_window: float = 0.3
    widths: bool = False
    binning: int = 1
    leave_out: float = 0.05  # pixels whose mean signal is below this of the brightest


@dataclass
class FitMaps:
    maps: dict[str, np.ndarray]  # "<component> area", "… area %", "… position", "residual"
    kept: np.ndarray
    binning: int
    linear: bool
    failed: int = 0
    labels: dict[str, str] = field(default_factory=dict)
    at_end: int = 0  # pixels with a position (left empty) or width at an end of what it may be
    position_window: float = 0.0
    unsure_background: int = 0  # pixels whose background from the data cannot be trusted
    undetermined: int = 0  # pixels whose data do not tell a line, or where it is (left empty)
    both_signs: int = 0  # pixels with lines above and below 0: no area %
    changing: int = 0  # binned pixels that are not of the same camera pixels at all energies

    def remarks(self, unit: str = "eV") -> list[str]:
        """What to say of the pixels that were fitted, but not well."""
        said = []
        if self.failed:
            said.append(f"{self.failed} did not converge or had too few points")
        if self.at_end and self.position_window:
            said.append(
                f"in {self.at_end} a position reached the end of its ± {self.position_window:g} {unit} "
                "window (left empty) or a width its limit"
            )
        elif self.at_end:
            said.append(f"in {self.at_end} a width reached its limit")
        if self.undetermined:
            place = f" or its position within ± {self.position_window:g} {unit}" if self.position_window else ""
            said.append(f"in {self.undetermined} the data do not determine a line{place} (left empty)")
        if self.both_signs:
            said.append(f"in {self.both_signs} a line is below 0: no area %")
        if self.unsure_background:
            said.append(f"in {self.unsure_background} the background from the data hangs on noise")
        if self.changing:
            said.append(f"{self.changing} {'is' if self.changing == 1 else 'are'} not of the same camera pixels at all energies")
        return said


def pixel_template(model: pf.FitModel, options: FitMapOptions) -> pf.FitModel:
    """The model each pixel starts from, with what may change there free."""
    template = model.copy()
    if template.fit_range is None:
        raise ValueError("Fit the window's spectrum first: the model has no fit range.")
    # (What is fixed in the window, a position from a reference, stays so.)
    for component in template.components:
        component.position.fixed |= not options.positions
        component.height.fixed |= not options.heights
        for name in pf.WIDTH_PARAMETERS:
            getattr(component, name).fixed |= not options.widths
        component.splitting.fixed = True
        component.ratio.fixed = True
    for name in pf.BACKGROUND_PARAMETERS.get(template.background, ()):
        getattr(template, name).fixed |= not options.background
    return template


# At less than this part of the most it has in the fit range a line is not seen:
# under the noise of a pixel.
_SEEN = 1e-3
# A pixel whose energies leave the height of a line this many times as unsure
# as all energies do has only its far tail: that of a Lorentzian is never 0.
_UNSURE = 10.0


def _not_determined(template: pf.FitModel, xs, inside: set[str], grid) -> set[tuple[str, str]]:
    """What the energies ``xs`` do not determine, (parameter, uid), of the
    lines of the components ``inside`` the fit range (``grid`` runs over it):
    the least squares gave one of many solutions, with a residual of 0, or as
    good as that of a right fit, and nothing said. A width is that of every
    line that uses it, wherever the component lies that holds it."""
    least = {c.uid: _SEEN * np.max(np.abs(_unit_lines(template, c, grid))) for c in template.components}
    matrix, keys = _design(template, xs, lines_only=True)
    matrix = np.where(np.abs(matrix) < [least.get(uid, 0.0) for _kind, uid in keys], 0.0, matrix)
    moved, moved_keys = _design_of_shapes(template, xs, least)
    matrix, keys = np.hstack([matrix, moved]), keys + moved_keys
    lost = {key for key, error in zip(keys, _errors(matrix)) if not np.isfinite(error)}
    return {
        (name, component.uid) for component in template.components if component.uid in inside
        for name in component.parameter_names() if (name, pf.owner(template, component, name).uid) in lost
    }


def _errors(matrix) -> np.ndarray:
    """How unsure each column's value is, for noise of 1 (NaN: open)."""
    # (Rows of zeros say nothing, but with fewer energies than free values
    # covariance_of sees only then which of them are open.)
    padded = np.vstack([matrix, np.zeros((matrix.shape[1],) * 2)])
    return np.sqrt(np.diag(pf.covariance_of(padded, 1.0)))


def _height_errors(template: pf.FitModel, xs) -> dict[str, float]:
    """How unsure ``xs`` leave the height of each line of this shape."""
    matrix, keys = _design(template, xs, lines_only=True)
    return {uid: error for (kind, uid), error in zip(keys, _errors(matrix)) if kind == "height"}


def _lost_lines(template: pf.FitModel, xs, inside: set[str], grid, with_all: dict[str, float]) -> set[str]:
    """The lines ``inside`` the fit range of which the energies ``xs``, those
    with a value in a pixel, do not tell enough. ``with_all``: how unsure all
    energies of the stack leave the heights (:func:`_height_errors`)."""
    return {uid for _parameter, uid in _not_determined(template, xs, inside, grid)} | {
        uid for uid, error in _height_errors(template, xs).items()
        if uid in inside and not error <= _UNSURE * with_all[uid]
    }


def _check_energies(template: pf.FitModel, xs, inside: set[str], grid) -> None:
    """Refuse the energies of a stack that do not determine the lines."""
    lost = _not_determined(template, xs, inside, grid)
    if lost:
        kinds = [
            word for word, names in (("height", ("height",)), ("position", ("position",)), ("width", pf.WIDTH_PARAMETERS))
            if any(kind in names for kind, _uid in lost)
        ]
        names = [name for uid, name in _component_names(template).items() if any(uid == other for _kind, other in lost)]
        raise ValueError(
            f"The {xs.size} energies of the stack in the fit range do not determine the {' and '.join(kinds)} of "
            f"{', '.join(names)}: they are too few for what is free, none lies on the line, or another line has the "
            "same place and shape."
        )


def is_linear(template: pf.FitModel) -> bool:
    """Whether the free parameters enter the model linearly."""
    for component in template.components:
        for name in component.parameter_names():
            if name != "height" and not getattr(pf.owner(template, component, name), name).fixed:
                return False
    return not (template.background == "shirley" and not template.shirley.fixed)


def _unit_lines(template: pf.FitModel, component: pf.Component, x) -> np.ndarray:
    """The lines of ``component`` (with its partner) at height 1."""
    unit = template.copy()
    found = unit.find(component.uid)
    found.height.value = 1.0
    return sum(curve for _label, curve in pf.component_lines(unit, found, x))


def _area_grid(template: pf.FitModel) -> np.ndarray:
    """Where the areas of the lines are taken: as the fit's own table, so a
    map shows the area the table shows for that pixel's fit."""
    return pf.area_grid(template)


def _signal(data) -> np.ndarray:
    """The mean of each pixel's spectrum (NaN for a pixel without data)."""
    counts = np.sum(np.isfinite(data), axis=0)
    sums = np.nansum(data, axis=0)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def kept_pixels(signal, leave_out: float) -> np.ndarray:
    """The pixels with enough signal: finite and at least ``leave_out`` of
    the brightest; every finite pixel when none is above zero (a share of
    the brightest means nothing in a stack of negative values). A hot pixel
    is not the brightest: one more than twice as bright as 99.5 % of the
    pixels stay below, which is taken instead."""
    signal = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(signal)
    if not np.any(finite):
        return finite
    brightest = float(np.max(signal[finite]))
    if brightest <= 0:
        return finite
    most = float(np.percentile(signal[finite], 99.5))
    if 0 < most < 0.5 * brightest:  # (0: a small spot on nothing)
        brightest = most
    return finite & (signal >= float(leave_out) * brightest)


def fit_maps(
    model: pf.FitModel,
    x,
    stack,
    options: FitMapOptions | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> FitMaps:
    """Fit ``model`` (a fitted Peak fitting model) in every pixel of
    ``stack`` at the energies ``x`` (the same convention as the model's)."""
    options = options or FitMapOptions()
    template = pixel_template(model, options)
    x = np.asarray(x, dtype=np.float64)
    data = bin_stack(stack, options.binning)
    if data.shape[0] != x.size:
        raise ValueError("The stack needs one energy per layer.")
    low, high = sorted(float(v) for v in template.fit_range)
    inside = np.flatnonzero(np.isfinite(x) & within(x, low, high))
    if inside.size < 3:
        raise ValueError("The fit range holds fewer than three energies of the stack.")
    inside = inside[np.argsort(x[inside], kind="stable")]
    xs = x[inside]
    _layers, rows, columns = data.shape
    pixels = rows * columns
    flat = data.reshape(data.shape[0], pixels)
    peaks = [c for c in template.components if not c.is_step]
    names = _component_names(template)

    # Which pixels hold enough signal.
    signal = np.full(pixels, np.nan)
    block = max(64, VALUES_PER_BLOCK // inside.size)
    for start in range(0, pixels, block):
        stop = min(start + block, pixels)
        signal[start:stop] = _signal(flat[inside, start:stop].astype(np.float64))
    kept = kept_pixels(signal, options.leave_out)

    heights = {c.uid: np.full(pixels, np.nan) for c in template.components}
    positions = {c.uid: np.full(pixels, np.nan) for c in template.components}
    residual = np.full(pixels, np.nan)
    areas = {c.uid: np.full(pixels, np.nan) for c in peaks}
    linear = is_linear(template)
    failed = 0
    flags = {name: np.zeros(pixels, dtype=bool) for name in ("at_end", "unsure", "undetermined")}
    grid = _area_grid(template)
    unit_areas = {c.uid: pf.trapezoid(grid, _unit_lines(template, c, grid)) for c in peaks}
    # (A line outside the fit range has no area there, and needs no energy.)
    reach = 1e-6 * float(np.ptp(xs))
    in_range = {uid for uid, area in unit_areas.items() if area > reach}
    _check_energies(template, xs, in_range, grid)
    common = (residual, flags, grid, in_range, progress, cancelled)
    if linear:
        failed = _linear_fit(template, x, flat, inside, kept, heights, positions, block, *common)
        for component in peaks:
            areas[component.uid] = heights[component.uid] * unit_areas[component.uid]
    else:
        failed = _pixel_fits(template, options, x, xs, flat, kept, heights, positions, areas, *common)
    # (One area not known: neither are the shares. A line with a fixed height
    # had 100 % where the fit had failed.)
    total = pf.area_total([areas[c.uid] for c in peaks]) if peaks else np.full(pixels, np.nan)
    known = np.all([np.isfinite(areas[c.uid]) for c in peaks], axis=0) if peaks else np.zeros(pixels, dtype=bool)
    both_signs = kept & known & np.isnan(total) & np.any([areas[c.uid] < 0 for c in peaks], axis=0) if peaks else known
    maps: dict[str, np.ndarray] = {}
    labels: dict[str, str] = {}
    for component in peaks:
        name = names[component.uid]
        maps[f"{name} area"] = areas[component.uid]
        labels[f"{name} area"] = f"Area of {name}"
        with np.errstate(divide="ignore", invalid="ignore"):
            maps[f"{name} area %"] = np.where(kept, 100.0 * areas[component.uid] / total, np.nan)
        labels[f"{name} area %"] = f"Area % of {name}"
        if options.positions:
            maps[f"{name} position"] = positions[component.uid]
            labels[f"{name} position"] = f"Position of {name}"
    maps["residual"] = residual
    labels["residual"] = "Residual standard error"
    shaped = {key: np.where(kept, values, np.nan).reshape(rows, columns) for key, values in maps.items()}
    return FitMaps(
        shaped, kept.reshape(rows, columns), max(int(options.binning), 1), linear, failed, labels,
        at_end=int(np.count_nonzero(flags["at_end"])),
        position_window=float(options.position_window) if options.positions else 0.0,
        unsure_background=int(np.count_nonzero(flags["unsure"])),
        undetermined=int(np.count_nonzero(flags["undetermined"])),
        both_signs=int(np.count_nonzero(both_signs)),
        changing=int(np.count_nonzero(changing_bins(stack, options.binning, inside).ravel() & kept)),
    )


def _component_names(template: pf.FitModel) -> dict[str, str]:
    """Unique names (a repeated name gets the next number not taken: the
    second "A" took the place of a component named "A (2)")."""
    names: dict[str, str] = {}
    for component in template.components:
        base = name = component.name.strip() or "C"
        count = 1
        while name in names.values():
            count += 1
            name = f"{base} ({count})"
        names[component.uid] = name
    return names


def _fixed_part(template: pf.FitModel, xs) -> np.ndarray:
    """The model with every free height at 0 (and a free background at 0):
    what does not change from pixel to pixel."""
    fixed = template.copy()
    for component in fixed.components:
        if not component.height.fixed:
            component.height.value = 0.0
    for name in pf.BACKGROUND_PARAMETERS.get(fixed.background, ()):
        if not getattr(fixed, name).fixed:
            getattr(fixed, name).value = 0.0
    evaluation = pf.evaluate(fixed, xs, None)
    if _background_per_pixel(fixed):
        return evaluation.total - evaluation.background  # made for each pixel
    return evaluation.total


def _background_per_pixel(template: pf.FitModel) -> bool:
    return template.background in pf.DATA_BACKGROUNDS or template.background == "edge_steps"


def _design(template: pf.FitModel, xs, *, lines_only: bool = False) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """The columns of the linear problem: each free height's lines (with
    their share of an active Shirley background), then the free offset and
    slope. ``lines_only``: without that share, which goes on beside a line and
    is no reading of it."""
    columns, keys = [], []
    at = pf.integral_energies(template, xs)
    for component in template.components:
        if component.height.fixed:
            continue
        unit = _unit_lines(template, component, at)
        if template.background == "shirley" and not component.is_step and not lines_only:
            unit = unit + float(template.shirley.value) * pf.cumulative_integral(
                at, unit, from_low_x=template.binding_energy
            )
        columns.append(unit[:xs.size])
        keys.append(("height", component.uid))
    free = [n for n in pf.BACKGROUND_PARAMETERS.get(template.background, ()) if not getattr(template, n).fixed]
    if "offset" in free:
        columns.append(np.ones(xs.size))
        keys.append(("offset", ""))
    if "slope" in free:
        columns.append(xs - pf._x_left(template, xs))
        keys.append(("slope", ""))
    matrix = np.column_stack(columns) if columns else np.zeros((xs.size, 0))
    return matrix, keys


def _design_of_shapes(template: pf.FitModel, xs, least: dict[str, float]) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """The columns that free positions and widths add to :func:`_design`: how
    the lines (at height 1) change with each, in line widths, where they have
    at ``least`` so much."""
    columns, keys = [np.zeros((xs.size, 0))], []
    for holder, name in pf._free_entries(template):
        if name != "position" and name not in pf.WIDTH_PARAMETERS:
            continue
        change = np.zeros(xs.size)
        for component in template.components:
            if name not in component.parameter_names() or pf.owner(template, component, name) is not holder:
                continue
            moved = template.copy()
            step = 1e-3 * (1.0 if name == "asymmetry" else pf.line_width(template, component))
            getattr(moved.find(holder.uid), name).value += step
            line = _unit_lines(template, component, xs)
            moved_line = _unit_lines(moved, moved.find(component.uid), xs)
            change += np.where(np.abs(line) < least[component.uid], 0.0, moved_line - line) / 1e-3
        columns.append(change[:, None])
        keys.append((name, holder.uid))
    return np.hstack(columns), keys


def _data_backgrounds(template: pf.FitModel, x, xs, inside, spectra) -> tuple[np.ndarray, list[dict]]:
    """The background of each pixel's own spectrum (columns of ``spectra``,
    all energies ``x``) on ``xs`` (the energies ``inside`` the fit range),
    as :func:`peak_fit.fit_model` makes it, and how each was found (empty
    for edge steps)."""
    result = np.zeros((xs.size, spectra.shape[1]))
    found: list[dict] = [{} for _ in range(spectra.shape[1])]
    if template.background == "edge_steps":
        steps = template.edge_steps
        if steps is None:
            raise ValueError("Place the edge-step points first.")
        for index in range(spectra.shape[1]):
            try:
                levels = xe.levels_from_data(x, spectra[:, index], steps)  # all energies
            except ValueError:  # no value at one of the points
                result[:, index] = np.nan
                continue
            result[:, index] = xe.edge_step_curve(xs, steps, levels)
        return result, found
    for index in range(spectra.shape[1]):
        in_range = spectra[inside, index]
        if np.all(np.isfinite(in_range)):
            background, found[index] = pf.data_background_details(template, xs, in_range)
            if background is not None:
                result[:, index] = background
    return result, found


def _linear_fit(
    template, x, flat, inside, kept, heights, positions, block, residual, flags, grid, in_range,
    progress, cancelled,
) -> int:
    """Every kept pixel, those with a value at the same energies at once (one
    NaN in the product made the whole pixel NaN, and a layer of NaN every
    pixel). Returns how many have too few energies for what is free."""
    failed = 0
    with_all = _height_errors(template, x[inside])
    # (Not the height of a line outside the fit range: nothing there depends on it.)
    free = sum(
        holder is template or holder.is_step or holder.uid in in_range
        for holder, _name in pf._free_entries(template)
    )
    pixels = flat.shape[1]
    for start in range(0, pixels, block):
        stop = min(start + block, pixels)
        chosen = np.flatnonzero(kept[start:stop]) + start
        finite = np.isfinite(flat[np.ix_(inside, chosen)])
        # (Eight energies in a byte: with one in each, this took longer than the fit.)
        _packed, first, which = np.unique(
            np.packbits(finite, axis=0), axis=1, return_index=True, return_inverse=True
        )
        which = np.reshape(which, -1)
        for index, pattern in enumerate(finite[:, first].T):
            if cancelled is not None and cancelled():
                raise InterruptedError("Fit maps cancelled.")
            alike, energies = chosen[which == index], inside[pattern]
            if energies.size < max(free, 3):
                failed += alike.size
                continue
            lost = set() if pattern.all() else _lost_lines(template, x[energies], in_range, grid, with_all)
            flags["undetermined"][alike] = bool(lost)
            found, known = _solve_alike(template, x, flat, energies, alike, residual, flags)
            failed += int(np.count_nonzero(~known))
            for component in template.components:
                if component.uid not in lost:
                    height = found.get(component.uid, float(component.height.value))
                    heights[component.uid][alike] = np.where(known, height, np.nan)
                    positions[component.uid][alike] = np.where(known, float(component.position.value), np.nan)
        if progress is not None:
            progress(stop, pixels)
    return failed


def _solve_alike(template, x, flat, energies, chosen, residual, flags) -> tuple[dict, np.ndarray]:
    """The free heights, by uid, in the pixels ``chosen``, which all have a
    value at ``energies``; and which pixels have a background (none without a
    level for the edge steps)."""
    xs = x[energies]
    matrix, keys = _design(template, xs)
    free = matrix.shape[1]
    pseudo = np.linalg.pinv(matrix) if free else np.zeros((0, xs.size))
    # The bounds of the window's fit (peak_fit._bounds): a height stays on
    # the side of 0 it starts on; the offset and slope are free.
    lower = np.full(free, -np.inf)
    upper = np.full(free, np.inf)
    for row, (kind, uid) in enumerate(keys):
        if kind == "height":
            if float(template.find(uid).height.value) >= 0:
                lower[row] = 0.0
            else:
                upper[row] = 0.0
    target = flat[np.ix_(energies, chosen)].astype(np.float64) - _fixed_part(template, xs)[:, None]
    if _background_per_pixel(template):
        spectra = flat[:, chosen].astype(np.float64)
        backgrounds, found = _data_backgrounds(template, x, xs, energies, spectra)
        target = target - backgrounds
    coefficients = pseudo @ target
    crossed = np.flatnonzero(
        np.any((coefficients < lower[:, None]) | (coefficients > upper[:, None]), axis=0)
    )
    if crossed.size:
        # A state missing there came out negative (area % above 100)
        # where the window's fit gives 0: solved again within the bounds.
        from scipy.optimize import lsq_linear  # here: loading scipy is slow
        for column in crossed:
            coefficients[:, column] = lsq_linear(
                matrix, target[:, column], bounds=(lower, upper), method="bvls"
            ).x
    remainder = target - matrix @ coefficients
    if xs.size > free:  # else the model goes through every point: a 0 that says nothing of the fit
        residual[chosen] = np.sqrt(np.sum(remainder**2, axis=0) / (xs.size - free))
    if template.background in pf.DATA_BACKGROUNDS:
        peaks = np.array([kind == "height" and not template.find(uid).is_step for kind, uid in keys], dtype=bool)
        held_lines = sum(
            float(component.height.value) * _unit_lines(template, component, xs)
            for component in template.components if component.height.fixed and not component.is_step
        )
        shares = pf.area_shares(xs)
        areas = np.abs(shares @ matrix[:, peaks] @ coefficients[peaks] + np.sum(shares * held_lines))
        # A height at its limit stays there, as in the window's fit.
        held = (coefficients == lower[:, None]) | (coefficients == upper[:, None])
        limits, which = np.unique(held, axis=1, return_inverse=True)
        felt = [pf.area_response(xs, matrix[:, ~at], peaks[~at]) for at in limits.T]
        for pixel, area, details, at in zip(chosen, areas, found, np.reshape(which, -1)):
            details["area_uncertainty"] = pf.area_uncertainty(details, felt[at], area)
            flags["unsure"][pixel] = pf.background_unsure(details)
    solved = {uid: coefficients[row] for row, (kind, uid) in enumerate(keys) if kind == "height"}
    return solved, np.all(np.isfinite(target), axis=0)


def _pixel_fits(
    template, options, x, xs, flat, kept, heights, positions, areas, residual, flags, grid, in_range,
    progress, cancelled,
) -> int:
    """Each pixel of ``kept`` from its own finite points; what these do not
    determine stays empty (the starting value came out as a measurement).
    Returns how many failed. ``xs``: the energies the whole stack has. ``in_range``: the lines the fit range holds."""
    failed = 0
    lost: dict[bytes, set[str]] = {}  # by the energies with a value
    with_all = _height_errors(template, xs)
    chosen = np.flatnonzero(kept)
    window = float(options.position_window) if options.positions else None
    moving = bool(options.positions or options.widths)
    low, high = template.fit_range
    inside = np.isfinite(x) & within(x, min(low, high), max(low, high))
    # Ten times brighter than the window's spectrum, a pixel's widths and
    # positions went astray (heights alone cannot).
    fit = pf.fit_spectrum if moving else pf.fit_model
    for count, pixel in enumerate(chosen):
        if cancelled is not None and cancelled():
            raise InterruptedError("Fit maps cancelled.")
        # The whole spectrum, as in the window: edge steps take their levels
        # from all of it; the fit itself keeps to the fit range.
        y = flat[:, pixel].astype(np.float64)
        try:
            result = fit(template, x, y, max_evaluations=400, position_window=window)
        except (ValueError, np.linalg.LinAlgError):
            failed += 1
            continue
        if not result.success:
            failed += 1
        with_value = inside & np.isfinite(y)
        # The limit of this pixel's own fit, from the energies it has.
        widest = 0.999 * pf._bounds("fwhm_g", 0.0, float(x[with_value].min()), float(x[with_value].max()))[1]
        key = with_value.tobytes()
        if key not in lost:
            lost[key] = _lost_lines(template, np.sort(x[with_value]), in_range, grid, with_all)
        residual[pixel] = result.rse
        flags["unsure"][pixel] = pf.background_unsure(result.background_details)
        for component in result.model.components:
            if component.uid in lost[key]:
                flags["undetermined"][pixel] = True
                continue
            heights[component.uid][pixel] = float(component.height.value)
            positions[component.uid][pixel] = float(component.position.value)
            if window is not None and not component.position.fixed:
                start = float(template.find(component.uid).position.value)
                if abs(component.position.value - start) >= 0.999 * window:
                    # It ran to the end of its window: no line found there.
                    flags["at_end"][pixel] = True
                    positions[component.uid][pixel] = np.nan
                elif not np.isfinite(component.position.error):
                    # No line there to have a place: that of the start came out.
                    flags["undetermined"][pixel] = True
                    positions[component.uid][pixel] = np.nan
            # (A line that takes its widths from another has some of its own, unused.)
            widths = (
                getattr(pf.owner(result.model, component, name), name)
                for name in ("fwhm_g", "fwhm_l") if name in component.parameter_names()
            )
            if any(not width.fixed and width.value >= widest for width in widths):
                flags["at_end"][pixel] = True
            if component.uid in areas:
                # The lines of this pixel may be elsewhere, or narrower.
                own_grid = pf.area_grid(result.model) if moving else grid
                curve = sum(c for _label, c in pf.component_lines(result.model, component, own_grid))
                areas[component.uid][pixel] = pf.trapezoid(own_grid, curve)
        if progress is not None and (count % 16 == 15 or count == chosen.size - 1):
            progress(count + 1, chosen.size)
    return failed
