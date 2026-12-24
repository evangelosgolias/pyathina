"""Operations on a rectangular image region (marquee or ROI).

Ports of the Igor athina marquee functions:

* :func:`partition_stack` — ``ATH_WaveOp#WavePartition`` (Partition region /
  Partition square region): crop every layer (or one layer) to the region,
  optionally trimming to an even number of rows and columns, or to an even
  square.
* :func:`region_statistics` — ``ATH_Marquee#GetMarqueeWaveStats`` (Print ROI
  stats): Igor ``WaveStats`` of the region on one layer.

Regions are ``(x, y, width, height)`` in calibrated (data) coordinates.
"""

from __future__ import annotations

import numpy as np

from pyathina.image_operations import crop_stack_to_roi
from pyathina.models import ImageStack

Region = tuple[float, float, float, float]


def region_pixels(stack: ImageStack, region: Region) -> tuple[int, int, int, int]:
    """Pixel bounds ``(x0, y0, width, height)`` of a calibrated region."""
    x0, y0, width, height = stack.physical_roi_to_pixel(tuple(float(v) for v in region))
    if width <= 0 or height <= 0:
        raise ValueError("The region does not cover any image pixels.")
    return x0, y0, width, height


def partition_pixels(
    width: int,
    height: int,
    *,
    even: bool = True,
    square: bool = False,
) -> tuple[int, int]:
    """Partition size, trimmed from the far edges as in Igor.

    ``square`` uses the shorter side made even (and implies even);
    ``even`` drops one column/row when the count is odd.
    """
    width, height = int(width), int(height)
    if square:
        side = min(width, height)
        side -= side % 2
        width = height = side
    elif even:
        width -= width % 2
        height -= height % 2
    if width <= 0 or height <= 0:
        raise ValueError("The region is too small to partition.")
    return width, height


def partition_stack(
    stack: ImageStack,
    region: Region,
    *,
    source_name: str,
    even: bool = True,
    square: bool = False,
    layer: int | None = None,
) -> ImageStack:
    """Crop to ``region`` (all layers, or only ``layer``), Igor style."""
    x0, y0, width, height = region_pixels(stack, region)
    width, height = partition_pixels(width, height, even=even, square=square)
    return crop_stack_to_roi(
        stack,
        (x0, y0, width, height),
        source_name=source_name,
        frame_index=layer,
    )


def region_statistics(stack: ImageStack, region: Region, layer: int) -> dict:
    """Igor ``WaveStats`` of the region on one layer.

    Keys follow Igor: ``npnts``, ``numNaNs``, ``numINFs``, ``avg``, ``sum``,
    ``sdev``, ``sem``, ``rms``, ``adev``, ``skew``, ``kurt``, ``min``,
    ``max`` and the calibrated ``minloc`` / ``maxloc`` (x, y), plus the pixel
    ``bounds`` and the calibrated ``region``.
    """
    x0, y0, width, height = region_pixels(stack, region)
    layer = int(np.clip(int(layer), 0, stack.n_images - 1))
    values = np.asarray(
        stack.data[layer, y0:y0 + height, x0:x0 + width], dtype=np.float64
    )
    nans = int(np.count_nonzero(np.isnan(values)))
    infs = int(np.count_nonzero(np.isinf(values)))
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    n = int(finite.size)
    x_coords = stack.x_coords[x0:x0 + width]
    y_coords = stack.y_coords[y0:y0 + height]
    stats = {
        "layer": layer,
        "bounds": (x0, y0, width, height),
        "region": tuple(float(v) for v in region),
        "npnts": n,
        "numNaNs": nans,
        "numINFs": infs,
    }
    if n == 0:
        return stats
    mean = float(np.mean(finite))
    deviations = finite - mean
    sdev = float(np.std(finite, ddof=1)) if n > 1 else 0.0
    # Igor: skew and kurtosis use the sample standard deviation.
    skew = float(np.mean(deviations**3) / sdev**3) if sdev > 0 else float("nan")
    kurt = float(np.mean(deviations**4) / sdev**4 - 3.0) if sdev > 0 else float("nan")
    masked = np.where(finite_mask, values, np.nan)
    min_row, min_col = np.unravel_index(np.nanargmin(masked), masked.shape)
    max_row, max_col = np.unravel_index(np.nanargmax(masked), masked.shape)
    stats.update(
        {
            "avg": mean,
            "sum": float(np.sum(finite)),
            "sdev": sdev,
            "sem": sdev / np.sqrt(n) if n > 1 else 0.0,
            "rms": float(np.sqrt(np.mean(finite**2))),
            "adev": float(np.mean(np.abs(deviations))),
            "skew": skew,
            "kurt": kurt,
            "min": float(values[min_row, min_col]),
            "minloc": (float(x_coords[min_col]), float(y_coords[min_row])),
            "max": float(values[max_row, max_col]),
            "maxloc": (float(x_coords[max_col]), float(y_coords[max_row])),
        }
    )
    return stats


def format_region_statistics(stats: dict, name: str) -> str:
    """Text report of :func:`region_statistics`, in Igor's order."""
    x, y, width, height = stats["region"]
    lines = [
        f"Statistics of {name}",
        f"Region: left = {x:.6g}; right = {x + width:.6g}; "
        f"top = {y:.6g}; bottom = {y + height:.6g}; layer = {stats['layer']}",
        "",
        f"  V_npnts   = {stats['npnts']}",
        f"  V_numNaNs = {stats['numNaNs']}",
        f"  V_numINFs = {stats['numINFs']}",
    ]
    if stats["npnts"]:
        for key in ("avg", "sum", "sdev", "sem", "rms", "adev", "skew", "kurt"):
            # Camera pixels share light with their neighbours: the mean's true
            # error is larger, and only repeated images show it.
            only = "  (for independent pixels)" if key == "sem" else ""
            lines.append(f"  V_{key:<7} = {stats[key]:.7g}{only}")
        min_x, min_y = stats["minloc"]
        max_x, max_y = stats["maxloc"]
        lines.append(f"  V_min     = {stats['min']:.7g}  at x = {min_x:.6g}, y = {min_y:.6g}")
        lines.append(f"  V_max     = {stats['max']:.7g}  at x = {max_x:.6g}, y = {max_y:.6g}")
    return "\n".join(lines)
