"""The data of the comparison of athina with Igor athina (7 December 2026),
as reference tests: the same inputs, the same calculations and the right
answers where the data were made to have them.

The kit itself (make_kit.py, cases.json, Igor's results) lives outside the
repository, in athina-igor-check; this module holds its inputs and its
calculations, and ``reference_data/igor_kit.h5`` the frozen results:

* ``inputs/``: the data both programs started from (athina's order);
* ``athina/``: athina's results, frozen on 21 December 2026 (1.42.8; equal
  bit for bit to those of 7 December but the XMLD angle, whose meaning
  changed in 1.34: K2 = pi/4 - phi). The stacks aligned by correlation are
  those of 1.63.0, which finds the true shifts to 0.03 px (0.14 px before);
* ``igor/``: Igor athina's results where they agreed with athina (Igor 9.05,
  Igor athina 4685099), in athina's order;
* the attribute ``rules``: how each result is compared (cases.json).

Rebuild (only to add cases; a change of numbers must be explained first):

    QT_QPA_PLATFORM=offscreen python -m tests.reference_kit <athina-igor-check folder>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "reference_data" / "igor_kit.h5"
SEED = 20261207
NX, NY, NZ = 64, 48, 6  # images 64 (x) by 48 (y), stacks of 6 layers
PC = 64  # phase correlation and drift: 64 by 64
XMLD_ANGLES_DEG = -90.0 + 15.0 * np.arange(12)
DRIFT_DXDY = [(0, 0), (2, -1), (-3, 2), (4, 3), (-1, -4)]  # content moved by (dx, dy)
# Drift as in a measurement: windows of a larger image, so content leaves at
# one edge and new content comes in at the other (no wrapping around).
DRIFT_SUB_DXDY = [(0.0, 0.0), (1.5, -0.7), (-2.3, 1.2), (3.6, 2.4), (-0.8, -3.1)]
BIG, MARGIN = 96, 16
ZROI = dict(x=10, y=5, w=20, h=20)  # x 10..29, y 5..24
LINE = dict(x0=5.0, y0=10.0, x1=55.0, y1=37.0)
RAMP = dict(a=0.5, b=2.0, c=10.0)  # ramp_img = a*x + b*y + c


def igor_order(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 1:
        return array
    if array.ndim == 2:  # (y, x) -> (x, y)
        return np.ascontiguousarray(array.T)
    if array.ndim == 3:  # (z, y, x) -> (x, y, z)
        return np.ascontiguousarray(array.transpose(2, 1, 0))
    raise ValueError("one to three dimensions")


def _probe_points(igor_array: np.ndarray) -> list[dict]:
    """Points that tell the axes apart: index in Igor's order -> value."""
    shape = igor_array.shape
    points = {tuple(0 for _ in shape), tuple(size - 1 for size in shape)}
    points.add(tuple(1 if axis == 0 else 0 for axis in range(len(shape))))
    if len(shape) > 1:
        points.add(tuple(1 if axis == 1 else 0 for axis in range(len(shape))))
    points.add(tuple((size * (axis + 2)) // 7 for axis, size in enumerate(shape)))
    return [
        {"index": [int(i) for i in index], "value": float(igor_array[index])}
        for index in sorted(points)
    ]


def blobs(rng, count, amplitude, width, ny=NY, nx=NX):
    y, x = np.mgrid[0:ny, 0:nx].astype(np.float64)
    out = np.zeros((ny, nx))
    for _ in range(count):
        cy, cx = rng.uniform(0, ny), rng.uniform(0, nx)
        sigma, height = rng.uniform(*width), rng.uniform(*amplitude)
        out += height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma * sigma))
    return out


def fourier_shift(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Move the content by (dy, dx), periodically (as np.roll for whole pixels)."""
    ny, nx = image.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    spectrum = np.fft.fft2(image) * np.exp(-2j * np.pi * (ky * dy + kx * dx))
    return np.real(np.fft.ifft2(spectrum))


def make_inputs() -> dict[str, np.ndarray]:
    """All inputs in athina's order: images (y, x), stacks (z, y, x)."""
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float64)
    data: dict[str, np.ndarray] = {}
    blob = 100 + 0.3 * xx + 0.2 * yy + blobs(rng, 6, (20, 60), (3, 8))
    data["blob_img"] = blob.astype(np.float32)
    a = 1000 + 3 * blobs(rng, 8, (20, 80), (3, 7)) + rng.normal(0, 5, (NY, NX))
    m = 0.05 * np.tanh((xx - 32) / 4)  # a domain wall
    b = a * (1 - m) / (1 + m)  # so that (a - b) / (a + b) = m
    data["xmcd_a32"] = a.astype(np.float32)
    data["xmcd_b32"] = b.astype(np.float32)
    data["xmcd_a16"] = np.round(a).astype(np.uint16)
    data["xmcd_b16"] = np.round(b).astype(np.uint16)
    data["stack_a"] = np.stack(
        [blob * (1 + 0.1 * k) + rng.normal(0, 1, (NY, NX)) for k in range(NZ)]
    ).astype(np.float32)
    data["stack_b"] = np.stack(
        [500 + 50 * np.sin(xx / 7 + k) * np.cos(yy / 9) for k in range(NZ)]
    ).astype(np.float32)
    data["flat_img"] = (
        0.8 + 0.4 * (xx / NX) * (yy / NY) + 0.1 * np.cos(xx / 10)
    ).astype(np.float32)
    data["prof_6"] = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95])
    data["noise_img"] = rng.normal(5.0, 0.5, (NY, NX)).astype(np.float32)
    data["ramp_img"] = (RAMP["a"] * xx + RAMP["b"] * yy + RAMP["c"]).astype(np.float32)
    surface = 50 + 0.8 * xx - 0.5 * yy + 0.01 * xx**2 - 0.005 * xx * yy + 0.02 * yy**2
    data["bg_img"] = (surface + blobs(rng, 4, (5, 15), (2, 4))).astype(np.float32)
    texture = 100 + blobs(rng, 25, (10, 40), (1.5, 4), PC, PC) + rng.normal(0, 1, (PC, PC))
    data["pc_ref"] = texture
    data["pc_moved_int"] = np.roll(texture, shift=(-3, 5), axis=(0, 1))  # dy -3, dx +5
    data["pc_moved_sub"] = fourier_shift(texture, dy=-1.6, dx=2.4)
    data["drift_stack"] = np.stack(
        [np.roll(texture, shift=(dy, dx), axis=(0, 1)) for dx, dy in DRIFT_DXDY]
    ).astype(np.float32)
    big = 100 + blobs(rng, 55, (10, 40), (1.5, 4), BIG, BIG) + rng.normal(0, 1, (BIG, BIG))

    def window(dx: float, dy: float) -> np.ndarray:
        # The big image moved by (dx, dy), seen through the same 64 x 64
        # window, far from its edges.
        moved = fourier_shift(big, dy=dy, dx=dx) if (dx % 1 or dy % 1) else np.roll(big, (int(dy), int(dx)), (0, 1))
        return moved[MARGIN : MARGIN + PC, MARGIN : MARGIN + PC]

    data["drift_crop"] = np.stack([window(dx, dy) for dx, dy in DRIFT_DXDY]).astype(np.float32)
    data["drift_crop_sub"] = np.stack([window(dx, dy) for dx, dy in DRIFT_SUB_DXDY]).astype(np.float32)
    data["pc_crop_ref"] = window(0.0, 0.0)
    data["pc_crop_moved"] = window(2.4, -1.6)
    theta = np.deg2rad(XMLD_ANGLES_DEG)[:, None, None]
    offset = 100 + 10 * xx / NX
    amplitude = 5 + 3 * yy / NY
    phase = np.deg2rad(-60 + 120 * xx / (NX - 1))
    clean = offset + amplitude * np.sin(2 * (theta + phase))
    data["xmld_stack"] = clean.astype(np.float32)
    data["xmld_noisy"] = (clean + rng.normal(0, 0.2, clean.shape)).astype(np.float32)
    data["_xmld_truth"] = np.stack([offset, amplitude, phase])
    return data


def athina_results(data: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """athina's results: arrays (athina's order) and values."""
    from pyathina import image_operations as ops
    from pyathina import processing, xmcd, xmld
    from pyathina.models import ImageStack

    def stack(array, name):
        array = np.asarray(array)
        return ImageStack(array[np.newaxis] if array.ndim == 2 else array, name=name)

    arrays: dict[str, np.ndarray] = {}
    values: dict[str, object] = {}
    for kind in ("32", "16"):
        result = xmcd.calculate_xmcd_stack(
            stack(data["xmcd_a" + kind], "a"), stack(data["xmcd_b" + kind], "b")
        )
        arrays[f"xmcd_{'float32' if kind == '32' else 'uint16'}"] = result.data[0]
    stack_a = stack(data["stack_a"], "stack_a")
    arrays["normalise_by_image"] = ops.normalize_stack_by_image(
        stack_a, stack(data["flat_img"], "flat_img")
    ).data
    arrays["normalise_by_stack"] = ops.normalize_stack_by_stack(
        stack_a, stack(data["stack_b"], "stack_b")
    ).data
    arrays["normalise_by_profile"] = ops.normalize_stack_by_line(stack_a, data["prof_6"]).data
    chosen = ops.select_stack_layers(stack_a, [2, 3, 4], source_name="stack_a")
    arrays["average_layers_2_4"] = ops.average_stack(chosen).data[0]
    centre, fitted = ops.gaussian_histogram_centre(np.asarray(data["noise_img"], dtype=np.float64))
    values["histogram_centre"] = {"shift": centre, "fitted": bool(fitted)}
    centred, shifts, _failed = ops.centre_stack_histograms(stack(data["noise_img"], "noise_img"))
    arrays["histogram_centre"] = centred.data[0]
    values["histogram_centre"]["shift_of_layer"] = float(shifts[0])
    ramp = stack(data["ramp_img"], "ramp_img")
    arrays["bin_image_3x3"] = ops.bin_stack(ramp, (1, 3, 3), source_name="ramp_img").data[0]
    arrays["bin_image_2x2"] = ops.bin_stack(ramp, (1, 2, 2), source_name="ramp_img").data[0]
    arrays["bin_stack_2x2x2"] = ops.bin_stack(stack_a, (2, 2, 2), source_name="stack_a").data
    bg = stack(data["bg_img"], "bg_img")
    for order in (1, 2):
        arrays[f"remove_background_order{order}"] = ops.remove_background(
            bg, method="surface", order=order
        ).data[0]
    for method, key in (("gaussian", "gauss"), ("average", "avg"), ("median", "median")):
        arrays[f"filter_{key}_3"] = ops.apply_image_filter(
            stack_a, method=method, size=3, passes=1
        ).data
    arrays["flatten_gauss_9x3"] = ops.remove_background_by_flattening(
        bg, size=9, passes=3, method="gaussian"
    ).data[0]
    arrays["rotate_30"] = ops.rotate_stack(stack(data["blob_img"], "blob_img"), 30.0).data[0]
    arrays["fft_magnitude"] = ops.fft_magnitude_stack(
        stack(data["blob_img"], "blob_img"), source_name="blob_img"
    ).data[0]
    for key, (reference, moving) in {
        "int": ("pc_ref", "pc_moved_int"),
        "sub": ("pc_ref", "pc_moved_sub"),
        "crop": ("pc_crop_ref", "pc_crop_moved"),
    }.items():
        (dy, dx), error, _phase = processing.estimate_shift_phase_correlation(
            data[reference], data[moving]
        )
        values[f"phase_correlation_{key}"] = {
            "registering_shift_dx_dy": [round(float(dx), 4), round(float(dy), 4)],
            "error": round(float(error), 4),
        }
    for source, suffix in (("drift_stack", ""), ("drift_crop", "_crop"), ("drift_crop_sub", "_crop_sub")):
        drift = np.asarray(data[source], dtype=np.float32)
        for method, align in (
            ("drift_phase", processing.align_stack_phase_correlation),
            ("drift_real", processing.align_stack_correlation),
        ):
            name = method + suffix
            aligned, shifts, _transforms, _models = align(drift, 0)
            arrays[f"{name}_aligned"] = aligned
            values[name] = {
                "registering_shift_dx_dy": [[round(float(s[1]), 4), round(float(s[0]), 4)] for s in shifts]
            }
    angles = np.deg2rad(XMLD_ANGLES_DEG)
    for name in ("xmld_stack", "xmld_noisy"):
        fit = xmld.fit_xmld_map(np.asarray(data[name], dtype=np.float64), angles)
        k0, k1, k2 = fit.coefficients
        arrays[f"{name}_offset"], arrays[f"{name}_amplitude"], arrays[f"{name}_phase"] = k0, k1, k2
        values[name] = {"parameters": list(fit.parameter_names), "failed_pixels": int(np.count_nonzero(~fit.success))}
    distance, profile = processing.line_profile_from_image(
        data["ramp_img"], (LINE["x0"], LINE["y0"]), (LINE["x1"], LINE["y1"]), width_px=5
    )
    arrays["line_profile"] = profile
    arrays["line_profile_distance"] = distance
    roi = (ZROI["x"], ZROI["y"], ZROI["w"], ZROI["h"])
    mean = processing.roi_mean_signal(np.asarray(data["stack_a"]), roi)
    arrays["z_profile_mean"] = mean
    return arrays, values


def truths(data: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Right answers, in float64 from the inputs as stored (athina's order)."""
    f64 = {name: np.asarray(value, dtype=np.float64) for name, value in data.items()}
    arrays: dict[str, np.ndarray] = {}
    values: dict[str, object] = {}
    for kind, key in (("32", "xmcd_float32"), ("16", "xmcd_uint16")):
        a, b = f64["xmcd_a" + kind], f64["xmcd_b" + kind]
        arrays[key] = (a - b) / (a + b)
    arrays["normalise_by_image"] = f64["stack_a"] / f64["flat_img"][None]
    arrays["normalise_by_stack"] = f64["stack_a"] / f64["stack_b"]
    arrays["normalise_by_profile"] = f64["stack_a"] / f64["prof_6"][:, None, None]
    arrays["average_layers_2_4"] = f64["stack_a"][2:5].mean(axis=0)
    values["histogram_centre"] = {"generating_mean": 5.0, "note": "the noise was drawn around 5.0; a fitted centre is near it, not exactly"}

    def block_mean(array, fz, fy, fx):
        nz, ny, nx = array.shape
        array = array[: nz - nz % fz, : ny - ny % fy, : nx - nx % fx]
        return array.reshape(array.shape[0] // fz, fz, array.shape[1] // fy, fy, array.shape[2] // fx, fx).mean(axis=(1, 3, 5))

    arrays["bin_image_3x3"] = block_mean(f64["ramp_img"][None], 1, 3, 3)[0]
    arrays["bin_image_2x2"] = block_mean(f64["ramp_img"][None], 1, 2, 2)[0]
    arrays["bin_stack_2x2x2"] = block_mean(f64["stack_a"], 2, 2, 2)
    yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float64)
    for order in (1, 2):  # least squares over all pixels, terms x^i y^j with i + j <= order
        terms = [xx**i * yy**j for i in range(order + 1) for j in range(order + 1 - i)]
        design = np.stack([t.ravel() for t in terms], axis=1)
        coef, *_ = np.linalg.lstsq(design, f64["bg_img"].ravel(), rcond=None)
        arrays[f"remove_background_order{order}"] = f64["bg_img"] - (design @ coef).reshape(NY, NX)
    arrays["fft_magnitude"] = np.abs(np.fft.fftshift(np.fft.fft2(f64["blob_img"])))
    values["phase_correlation_int"] = {"content_moved_dx_dy": [5.0, -3.0]}
    values["phase_correlation_sub"] = {"content_moved_dx_dy": [2.4, -1.6]}
    values["phase_correlation_crop"] = {"content_moved_dx_dy": [2.4, -1.6]}
    values["drift"] = {"content_moved_dx_dy": [[float(dx), float(dy)] for dx, dy in DRIFT_DXDY]}
    values["drift_sub"] = {"content_moved_dx_dy": [[float(dx), float(dy)] for dx, dy in DRIFT_SUB_DXDY]}
    offset, amplitude, phase = data["_xmld_truth"]
    arrays["xmld_offset"], arrays["xmld_amplitude"], arrays["xmld_phase"] = offset, amplitude, phase
    x, y, w, h = ZROI["x"], ZROI["y"], ZROI["w"], ZROI["h"]
    box = f64["stack_a"][:, y : y + h, x : x + w]
    arrays["z_profile_mean"] = box.mean(axis=(1, 2))
    arrays["z_profile_sum"] = box.sum(axis=(1, 2))
    return arrays, values




# --------------------------------------------------------------- comparing
def athina_order(igor_array: np.ndarray) -> np.ndarray:
    """The inverse of :func:`igor_order`."""
    array = np.asarray(igor_array)
    if array.ndim == 2:
        return np.ascontiguousarray(array.T)
    if array.ndim == 3:
        return np.ascontiguousarray(array.transpose(2, 1, 0))
    return array


def xmld_phi(k2: np.ndarray) -> np.ndarray:
    """athina's K2 (since 1.34: the light's angle of the largest signal, in
    K0 + K1*cos(2*(x - K2))) as the kit's phi of offset + B*sin(2*(x + phi))."""
    return np.pi / 4 - np.asarray(k2, dtype=np.float64)


def canonical_xmld(amplitude, phase):
    """B > 0 and phi in (-pi/2, pi/2]: the same curve as B < 0, phi + pi/2."""
    amplitude = np.asarray(amplitude, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)
    negative = amplitude < 0
    amplitude = np.where(negative, -amplitude, amplitude)
    phase = np.where(negative, phase + np.pi / 2, phase)
    return amplitude, np.pi / 2 - np.mod(np.pi / 2 - phase, np.pi)


def worst(found, reference, rule: dict, border: int = 0) -> tuple[bool, str]:
    """Whether ``found`` is ``reference`` within the rule's tolerances (and
    NaN where it is NaN), and how far off it is."""
    found = np.asarray(found, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if found.shape != reference.shape:
        return False, f"size {found.shape} against {reference.shape}"
    if border and found.ndim >= 2:
        index = (Ellipsis, slice(border, -border), slice(border, -border))
        found, reference = found[index], reference[index]
    both = np.isfinite(found) & np.isfinite(reference)
    if np.any(np.isfinite(found) ^ np.isfinite(reference)) or not both.any():
        return False, "NaN in other places"
    difference = np.abs(found[both] - reference[both])
    allowed = rule["atol"] + rule["rtol"] * np.abs(reference[both])
    bad = int(np.count_nonzero(difference > allowed))
    return bad == 0, f"max |d| {float(difference.max()):.3g}, {bad} of {both.sum()} beyond"


def compared(rule: dict, athina: dict, other: dict, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """athina's result and the other one (``kind``: "truth" or "igor") of a
    rule, both in athina's order and canonical form."""
    name = rule["athina"]
    found = np.asarray(athina[name], dtype=np.float64) * float(rule.get("athina_scale", 1.0))
    reference = np.asarray(other[rule["truth"] if kind == "truth" else rule["file"]], dtype=np.float64)
    if rule.get("canonical"):
        stem = name.rsplit("_", 1)[0]
        amplitude = np.asarray(athina[f"{stem}_amplitude"], dtype=np.float64)
        phase = xmld_phi(athina[f"{stem}_phase"])
        amplitude, phase = canonical_xmld(amplitude, phase)
        found = phase if name.endswith("_phase") else amplitude
        if kind == "truth":
            ref_amplitude, ref_phase = canonical_xmld(other["xmld_amplitude"], other["xmld_phase"])
        else:
            prefix = rule["file"].rsplit("_", 1)[0]
            # Igor athina writes its phase map in degrees.
            ref_amplitude, ref_phase = canonical_xmld(
                other[f"{prefix}_amplitude.ibw"], np.deg2rad(other[f"{prefix}_phase.ibw"])
            )
        reference = ref_phase if name.endswith("_phase") else ref_amplitude
    return found, reference


# ----------------------------------------------------------------- building
def build(kit: Path) -> None:
    """Freeze the inputs, today's results, Igor athina's results and the
    rules that hold now (each comparison that passes) into DATA."""
    import h5py
    from igor2 import binarywave

    data = make_inputs()
    athina, _values = athina_results(data)
    truth, _truth_values = truths(data)
    cases = json.loads((kit / "cases.json").read_text(encoding="utf-8"))["cases"]
    igor = {}
    for path in sorted((kit / "igor").glob("*.ibw")):
        igor[path.name] = athina_order(np.asarray(binarywave.load(str(path))["wave"]["wData"]))
    rules = []
    for case in cases:
        for rule in case.get("compare", []):
            rule = dict(rule)
            if rule.get("athina") not in athina:
                continue
            borders = [int(rule.get("border", 0))]
            if rule.get("also_border"):
                borders.append(int(rule["also_border"]))
            for kind, source in (("truth", truth), ("igor", igor)):
                if kind == "truth" and rule.get("truth") not in truth:
                    continue
                if kind == "igor" and rule["file"] not in igor:
                    continue
                for border in borders:
                    found, reference = compared(rule, athina, source, kind)
                    holds, text = worst(found, reference, rule, border)
                    print(f"{case['id']:24s} {rule['athina']:28s} {kind:5s} border {border}: {'PASS' if holds else 'FAIL'} {text}")
                    if holds:
                        rules.append({**rule, "against": kind, "border": border, "case": case["id"]})
    used_igor = sorted({rule["file"] for rule in rules if rule["against"] == "igor"})
    used_igor += sorted(
        {f"{rule['file'].rsplit('_', 1)[0]}_{part}.ibw" for rule in rules
         if rule["against"] == "igor" and rule.get("canonical") for part in ("amplitude", "phase")}
    )
    DATA.parent.mkdir(exist_ok=True)
    with h5py.File(DATA, "w") as handle:
        handle.attrs["rules"] = json.dumps(rules)
        for group, arrays in (("inputs", data), ("athina", athina), ("igor", {k: igor[k] for k in set(used_igor)})):
            for name, array in sorted(arrays.items()):
                handle.create_dataset(
                    f"{group}/{name}", data=np.asarray(array), compression="gzip", compression_opts=9, shuffle=True
                )


def load() -> tuple[dict, dict, dict, list[dict]]:
    """(inputs, athina's frozen results, Igor's results, rules) from DATA."""
    import h5py

    with h5py.File(DATA, "r") as handle:
        groups = {
            group: {name: np.asarray(handle[group][name]) for name in handle[group]}
            for group in ("inputs", "athina", "igor")
        }
        rules = json.loads(handle.attrs["rules"])
    return groups["inputs"], groups["athina"], groups["igor"], rules


if __name__ == "__main__":
    build(Path(sys.argv[1]).expanduser())
