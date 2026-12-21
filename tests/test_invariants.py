"""Invariants of the image operations: the same data stored another way
must give the same physical result. Each operation behind the menus runs on
a physical test stack and again on

* the same values as float32, uint16, int32 and int16;
* x, y or z stored descending (reversed values and coordinates);
* x and y swapped (with the parameters swapped);
* x and y in nm for µm, z shifted by 1000;
* the values times 4, times 1e-9, plus 1000 (where the operation is linear,
  scale-free or a ratio);
* one layer alone, and the layers in another order (per-layer operations);

and the results, put back in order, must agree. The few invariants an
operation breaks on purpose are listed in KNOWN with the reason; any other
break fails. (The harness of the bug hunt of 21 December 2026.)
"""

from __future__ import annotations

import os
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina import image_operations as io
from pyathina.models import ImageStack

def base_data(nz=5, ny=40, nx=48, seed=1):
    """Integer counts 200..50000: domains, a gradient, a few particles, noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    out = []
    for k in range(nz):
        img = 8000 + 60 * x + 35 * y + 1.5 * x * y / 4
        img += 3000 * np.tanh((x - 20 - 0.5 * k + 0.3 * y) / 2.5) * (1 + 0.2 * k)
        img += 9000 * np.exp(-((x - 33) ** 2 + (y - 11) ** 2) / 14)
        img += 6000 * np.exp(-((x - 9) ** 2 + (y - 29) ** 2) / 30)
        img += rng.normal(0, 150, img.shape)
        out.append(img * (1 + 0.15 * np.sin(k)))
    return np.rint(np.array(out)).astype(np.float64)


def make(data, x=None, y=None, z=None, units=("µm", "µm", "eV"), attrs=None, name="s"):
    data = np.asarray(data)
    nz, ny, nx = data.shape
    x = 0.5 + 0.1 * np.arange(nx) if x is None else np.asarray(x, float)
    y = 2.0 + 0.2 * np.arange(ny) if y is None else np.asarray(y, float)
    z = 700.0 + 0.5 * np.arange(nz) if z is None else np.asarray(z, float)
    da = xr.DataArray(
        data, dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(z, dims=("z",), attrs={"units": units[2]}),
            "y": xr.DataArray(y, dims=("y",), attrs={"units": units[1]}),
            "x": xr.DataArray(x, dims=("x",), attrs={"units": units[0]}),
        }, attrs=dict(attrs or {}))
    return ImageStack.from_xarray(da, name=name)


def remake(s, data=None, x=None, y=None, z=None):
    da = s.data_array
    return make(
        s.data if data is None else data,
        s.x_coords if x is None else x, s.y_coords if y is None else y, s.z_coords if z is None else z,
        units=(s.axis_units("x"), s.axis_units("y"), s.axis_units("z")), attrs=dict(da.attrs), name=s.name)


def rev(s, axis):
    i = {"z": 0, "y": 1, "x": 2}[axis]
    d = np.flip(s.data, axis=i).copy()
    kw = {axis: getattr(s, axis + "_coords")[::-1].copy()}
    return remake(s, d, **kw)


def transpose(s):
    da = s.data_array
    out = make(np.ascontiguousarray(s.data.transpose(0, 2, 1)), s.y_coords, s.x_coords, s.z_coords,
               units=(s.axis_units("y"), s.axis_units("x"), s.axis_units("z")), attrs=dict(da.attrs), name=s.name)
    return out


def canon(s):
    """(data, x, y, z) with all axes ascending."""
    d = np.asarray(s.data)
    c = {}
    for i, a in ((0, "z"), (1, "y"), (2, "x")):
        v = np.asarray(getattr(s, a + "_coords"), float)
        if v.size > 1 and v[0] > v[-1]:
            v = v[::-1]
            d = np.flip(d, axis=i)
        c[a] = v
    return d, c["x"], c["y"], c["z"]


def diff(a, b, rtol=1e-9):
    """None if equal, else a short text."""
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a = a.astype(complex); b = b.astype(complex)
    else:
        a = a.astype(float); b = b.astype(float)
    na, nb = ~np.isfinite(a), ~np.isfinite(b)
    if (na != nb).any():
        return f"non-finite pattern differs at {(na != nb).sum()} of {a.size}"
    ok = ~na
    if not ok.any():
        return None
    scale = max(np.abs(a[ok]).max(), np.abs(b[ok]).max(), 1e-300)
    d = np.abs(a[ok] - b[ok]).max()
    if d > rtol * scale:
        return f"max diff {d:.3g} (scale {scale:.3g}, rel {d/scale:.2g}), {(np.abs(a-b)[ok] > rtol*scale).sum()} of {a.size} differ"
    return None


def cmp_stacks(r0, r1, rtol=1e-9, coords=True, coord_map=None):
    d0, x0, y0, z0 = canon(r0)
    d1, x1, y1, z1 = canon(r1)
    msgs = []
    m = diff(d0, d1, rtol)
    if m:
        msgs.append("data: " + m)
    if coords:
        for n, a, b in (("x", x0, x1), ("y", y0, y1), ("z", z0, z1)):
            if coord_map and n in coord_map:
                b = coord_map[n](b)
            m = diff(a, b, 1e-9)
            if m:
                msgs.append(f"{n}: {m} [{a[:2]}..{a[-1:]} vs {b[:2]}..{b[-1:]}]")
    return "; ".join(msgs) or None


# physical ROI (x, y, w, h) and line, in base units
PROI = (1.2, 3.0, 2.0, 3.5)


def P(s, tr):
    """pixel roi for the physical ROI (transposed: swap)."""
    roi = PROI if not tr else (PROI[1], PROI[0], PROI[3], PROI[2])
    k = UNIT.get("k", 1.0)
    roi = tuple(v * k for v in roi)
    return s.physical_roi_to_pixel(roi)


UNIT = {}

OPS = {
    "average": (lambda s, tr: io.average_stack(s), "lin"),
    "bin(1,2,3)": (lambda s, tr: io.bin_stack(s, (1, 3, 2) if tr else (1, 2, 3), source_name="s"), "lin"),
    "bin(2,2,2)": (lambda s, tr: io.bin_stack(s, (2, 2, 2), source_name="s"), "lin"),
    "resample lin": (lambda s, tr: io.resample_stack(s, (5, 70, 31) if tr else (5, 31, 70), method="linear", source_name="s"), "lin"),
    "resample cubic": (lambda s, tr: io.resample_stack(s, (7, 70, 31) if tr else (7, 31, 70), method="cubic", source_name="s"), "lin"),
    "resample nearest": (lambda s, tr: io.resample_stack(s, (5, 70, 31) if tr else (5, 31, 70), method="nearest", source_name="s"), "lin"),
    "fft": (lambda s, tr: io.fft_magnitude_stack(s, source_name="s"), "scale"),
    "bg surface1": (lambda s, tr: io.remove_background(s, method="surface", order=1), "lin0"),
    "bg surface2": (lambda s, tr: io.remove_background(s, method="surface", order=2), "lin0"),
    "bg surface1 roi": (lambda s, tr: io.remove_background(s, method="surface", order=1, fit_roi=P(s, tr)), "lin0"),
    "bg xprofile": (lambda s, tr: io.remove_background(s, method="y_profile" if tr else "x_profile", order=2), "lin0"),
    "bg yprofile roi": (lambda s, tr: io.remove_background(s, method="x_profile" if tr else "y_profile", order=1, fit_roi=P(s, tr)), "lin0"),
    "flatten gauss": (lambda s, tr: io.remove_background_by_flattening(s, size=9, passes=2, method="gaussian"), "lin0"),
    "flatten avg mult": (lambda s, tr: io.remove_background_by_flattening(s, size=7, passes=1, method="average", kind="multiplicative"), "ratio"),
    "flatten median": (lambda s, tr: io.remove_background_by_flattening(s, size=5, passes=1, method="median"), "lin0"),
    "filter average": (lambda s, tr: io.apply_image_filter(s, method="average", size=3, passes=1), "lin"),
    "filter gaussian": (lambda s, tr: io.apply_image_filter(s, method="gaussian", size=5, passes=2), "lin"),
    "filter median": (lambda s, tr: io.apply_image_filter(s, method="median", size=3, passes=1), "lin"),
    "filter bilateral": (lambda s, tr: io.apply_image_filter(s, method="bilateral", size=5, passes=1, sigma=1.5), "?"),
    "filter unsharp": (lambda s, tr: io.apply_image_filter(s, method="unsharp", size=5, passes=1, sigma=1.5), "lin"),
    "edges sobel": (lambda s, tr: io.detect_image_edges(s, method="sobel"), "scale0"),
    "edges scharr": (lambda s, tr: io.detect_image_edges(s, method="scharr"), "scale0"),
    "edges laplacian": (lambda s, tr: io.detect_image_edges(s, method="laplacian"), "scale0"),
    "edges canny": (lambda s, tr: io.detect_image_edges(s, method="canny"), "?"),
    "thr otsu": (lambda s, tr: io.threshold_image_stack(s, method="otsu"), "inv"),
    "thr mean": (lambda s, tr: io.threshold_image_stack(s, method="mean"), "inv"),
    "thr median zero_below": (lambda s, tr: io.threshold_image_stack(s, method="median", output="zero_below"), "?"),
    "centre hist": (lambda s, tr: io.centre_stack_histograms(s)[0], "?"),
    "rotate 30": (lambda s, tr: io.rotate_stack(s, -30.0 if tr else 30.0), "lin"),
    "rotate 90": (lambda s, tr: io.rotate_stack(s, -90.0 if tr else 90.0), "lin"),
    "rotate 30 cubic": (lambda s, tr: io.rotate_stack(s, -30.0 if tr else 30.0, interpolation="cubic"), "lin"),
    "norm by image": (lambda s, tr: io.normalize_stack_by_image(s, io.average_stack(s)), "ratio"),
    "norm by stack l1": (lambda s, tr: io.normalize_stack_by_stack(s, s, layers=1), "ratio"),
    "crop": (lambda s, tr: io.crop_stack_to_roi(s, P(s, tr), source_name="s"), "lin"),
}


BREAKS: list = []
base = None

def run(name, variant, fn, r0, back=None, rtol=1e-9, coords=True, coord_map=None, tr=False):
    global BREAKS
    op = OPS[name][0]
    try:
        r1 = fn(op)
    except Exception as e:
        BREAKS.append((name, variant, f"EXC {type(e).__name__}: {e}"))
        return
    if back:
        r1 = back(r1)
    m = cmp_stacks(r0, r1, rtol, coords, coord_map)
    if m:
        BREAKS.append((name, variant, m))


def main():
  global base
  base = make(base_data())
  for name, (op, kind) in OPS.items():
      try:
          r0 = op(base, False)
      except Exception as e:
          BREAKS.append((name, "base", f"EXC {type(e).__name__}: {e}"))
          continue
      for dt, tol in ((np.float32, 2e-5), (np.uint16, 1e-9), (np.int32, 1e-9), (np.int16, 1e-9)):
          d = base.data.astype(dt) if dt != np.int16 else (base.data // 2).astype(dt)
          if dt == np.int16:
              ref = op(remake(base, base.data // 2), False)
              run(name, "int16", lambda o: o(remake(base, d), False), ref, rtol=tol)
          else:
              run(name, dt.__name__, lambda o: o(remake(base, d), False), r0, rtol=tol)
      for ax in "xyz":
          run(name, "rev" + ax, lambda o: o(rev(base, ax), False), r0)
      run(name, "revxyz", lambda o: o(rev(rev(rev(base, "x"), "y"), "z"), False), r0)
      run(name, "transpose", lambda o: o(transpose(base), True), r0, back=transpose)
      UNIT["k"] = 1000.0
      su = remake(base, x=base.x_coords * 1000, y=base.y_coords * 1000)
      run(name, "nm", lambda o: o(su, False), r0, coord_map={"x": lambda v: v / 1000 if name != "fft" else v * 1000, "y": lambda v: v / 1000 if name != "fft" else v * 1000})
      UNIT["k"] = 1.0
      run(name, "z+1000", lambda o: o(remake(base, z=base.z_coords + 1000), False), r0, coord_map={"z": lambda v: v - 1000})
      # value scaling
      if kind in ("lin", "lin0", "scale", "scale0"):
          run(name, "x4", lambda o: o(remake(base, base.data * 4), False), r0, back=lambda r: remake(r, r.data / 4))
          run(name, "x1e-9", lambda o: o(remake(base, base.data * 1e-9), False), r0, back=lambda r: remake(r, r.data / 1e-9), rtol=1e-7)
      if kind in ("ratio", "inv"):
          run(name, "x4", lambda o: o(remake(base, base.data * 4), False), r0)
          run(name, "x1e-9", lambda o: o(remake(base, base.data * 1e-9), False), r0, rtol=1e-7)
      if kind == "lin":
          run(name, "+1000", lambda o: o(remake(base, base.data + 1000), False), r0, back=lambda r: remake(r, r.data - 1000))
      if kind in ("lin0", "scale0", "inv"):
          run(name, "+1000", lambda o: o(remake(base, base.data + 1000), False), r0)
      # single layer and permuted layers (per-layer operations)
      if name not in ("average", "bin(2,2,2)", "resample cubic", "norm by image", "norm by stack l1"):
          one = remake(base, base.data[2:3], z=base.z_coords[2:3])
          try:
              r1 = op(one, False)
              m = diff(r0.data[2], r1.data[0])
              if m:
                  BREAKS.append((name, "single", m))
          except Exception as e:
              BREAKS.append((name, "single", f"EXC {type(e).__name__}: {e}"))
          perm = [3, 0, 4, 1, 2]
          try:
              r1 = op(remake(base, base.data[perm], z=base.z_coords[perm]), False)
              m = diff(r0.data[perm], r1.data)
              if m:
                  BREAKS.append((name, "permuted", m))
          except Exception as e:
              BREAKS.append((name, "permuted", f"EXC {type(e).__name__}: {e}"))



# Broken on purpose: (operation, variant) -> why.
KNOWN = {
    ("bin(2,2,2)", "revz"): "an odd layer count drops the last layer: another one when z runs the other way",
    ("bin(2,2,2)", "revxyz"): "the same",
    ("resample lin", "single"): "a single image is not resampled along z (refused in words)",
    ("resample nearest", "single"): "the same",
    ("resample nearest", "revy"): "nearest neighbour: points half-way between two take the other one",
    ("resample nearest", "revxyz"): "the same",
    ("fft", "uint16"): "rounding of the integer FFT input (1 in 2.7e7)",
    ("fft", "int32"): "the same",
    ("fft", "int16"): "the same",
    ("fft", "revx"): "the magnitude of a mirrored image is mirrored in frequency, about the zero bin of fftshift",
    ("fft", "revy"): "the same",
    ("fft", "revxyz"): "the same",
    ("flatten avg mult", "x4"): "its result is in the data's unit (x4 gives x4), not a ratio as the harness assumes",
    ("flatten avg mult", "x1e-9"): "the same",
    ("filter bilateral", "revx"): "OpenCV works in float32 (1e-7)",
    ("filter bilateral", "revy"): "the same",
    ("filter bilateral", "revxyz"): "the same",
    ("filter bilateral", "transpose"): "the same",
    ("edges canny", "revx"): "Canny's hysteresis follows the scan direction at ties",
    ("edges canny", "revy"): "the same",
    ("edges canny", "revxyz"): "the same",
    ("norm by stack l1", "revz"): "layers=1 is a layer number: another layer when z runs the other way",
    ("norm by stack l1", "revxyz"): "the same",
}


class InvariantTests(unittest.TestCase):
    def test_the_image_operations_keep_their_invariants(self) -> None:
        BREAKS.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            main()
        unexpected = [
            f"{name} / {variant}: {message}"
            for name, variant, message in BREAKS
            if (name, variant) not in KNOWN
        ]
        self.assertEqual(unexpected, [], "\n".join(unexpected))


if __name__ == "__main__":
    unittest.main()
