"""RGB composite: three maps of one area in one image, and where they overlap.

Pick up to three maps of the same area (element maps, say) and see them
together, in two ways:

* **RGB composite.** Each map lights one color between its own low and high
  level (and with its gamma): red, green and blue, or, for color-blind eyes,
  orange, sky blue and reddish purple. Where maps overlap the colors add:
  red + green = yellow, red + blue = magenta, green + blue = cyan, all three
  white, none black.
* **Overlap classes.** Above its threshold (set by hand, by Otsu's method or
  at the map's low level) a map counts as present. That gives eight classes,
  from none to all three, each in its own color: the eight Okabe–Ito colors,
  which color-blind eyes tell apart too. The table gives the pixels and the
  area of each class.

The composite saves as a three-layer dataset that remembers its maps, levels
and thresholds (``COMPOSITE_METADATA_KEY``), so it opens here again as it
was. The class map saves as a dataset of class numbers (0 none … 7 all three,
``CLASS_METADATA_KEY``) that the image window shows in the class colors; each
class saves as a mask too (1 in the class, 0 elsewhere).

A map can be one layer of a stack: the Layer box picks which (at first the
layer its image window shows). The maps must have the same size: align them
first (Drift correction).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.dataset_drops import accept_dataset_drops
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.formatting import compact_number, same_unit
from pyathina.image_operations import COMPOSITE_METADATA_KEY
from pyathina.layer_places import LayersSeen
from pyathina.models import ImageStack, even_grid, is_flat, is_uneven
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.ui_features import (
    CompactDoubleSpinBox,
    menu_text,
    RefreshingComboBox,
    wrap_without_widening,
)
from pyathina.viewer import image_axis_items
from pyathina.qt_signals import signals_blocked

CLASS_METADATA_KEY = "pyathina_overlap_classes"
CHANNELS = 3
_SETTINGS_PREFIX = "rgb_composite"


def _hex_rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


@dataclass(frozen=True)
class Palette:
    """The color each channel lights at full level, and how bright: the
    color-blind triad mixes at 65 % so that overlaps stay apart."""

    name: str
    colors: tuple[str, str, str]
    scale: float = 1.0

    def rgb(self) -> np.ndarray:
        return np.array([_hex_rgb(color) for color in self.colors]) * self.scale


PALETTES = {
    "rgb": Palette("Red, green, blue", ("#ff0000", "#00ff00", "#0000ff")),
    # Okabe–Ito orange, sky blue and reddish purple. At 65 % every overlap
    # stays apart (ΔE ≥ 12) for normal, protan, deutan and tritan vision;
    # at full brightness two overlaps would both be white.
    "cvd": Palette("Color-blind safe", ("#e69f00", "#56b4e9", "#cc79a7"), 0.65),
}
# The eight classes, by code: bit 1 = first map present, 2 = second, 4 =
# third. The Okabe–Ito colors, in the spirit of RGB: a single map in a red,
# a green or a blue, two in what their mix gives, all three in orange.
CLASS_COLORS = (
    "#000000",  # 0 none
    "#d55e00",  # 1 first (vermillion)
    "#009e73",  # 2 second (bluish green)
    "#f0e442",  # 3 first + second (yellow)
    "#0072b2",  # 4 third (blue)
    "#cc79a7",  # 5 first + third (reddish purple)
    "#56b4e9",  # 6 second + third (sky blue)
    "#e69f00",  # 7 all three (orange)
)
NO_DATA_COLOR = "#9e9e9e"
METHODS = ("otsu", "manual", "low")
METHOD_LABELS = {"otsu": "Otsu", "manual": "Manual", "low": "Low level"}


# ------------------------------------------------------------- functions
def channel_intensity(image, low: float, high: float, gamma: float = 1.0) -> np.ndarray:
    """0 at ``low``, 1 at ``high`` (clipped), raised to 1/``gamma``; NaN
    counts as 0."""
    values = np.asarray(image, dtype=np.float64)
    span = float(high) - float(low)
    if not np.isfinite(span) or span == 0.0:
        scaled = (values > float(low)).astype(np.float64)
    else:
        scaled = (values - float(low)) / span
    scaled = np.clip(np.nan_to_num(scaled, nan=0.0), 0.0, 1.0)
    gamma = float(gamma) if np.isfinite(gamma) and gamma > 0 else 1.0
    return scaled if gamma == 1.0 else scaled ** (1.0 / gamma)


def compose_rgb(images, levels, gammas=None, palette: str = "rgb") -> np.ndarray:
    """The composite as an (rows, columns, 3) uint8 image. ``images`` holds
    up to three maps (None: an empty channel); ``levels`` their (low,
    high)."""
    shape = next(np.shape(image) for image in images if image is not None)
    colors = PALETTES.get(palette, PALETTES["rgb"]).rgb()
    gammas = list(gammas or [1.0] * len(images))
    total = np.zeros((*shape, 3), dtype=np.float64)
    for index, image in enumerate(images[:CHANNELS]):
        if image is None:
            continue
        low, high = levels[index]
        intensity = channel_intensity(image, low, high, gammas[index])
        total += intensity[..., None] * colors[index]
    return np.round(np.clip(total, 0.0, 1.0) * 255.0).astype(np.uint8)


def auto_levels(image, low_percent: float = 1.0, high_percent: float = 99.0) -> tuple[float, float]:
    """Levels that clip the darkest and brightest percent of the pixels."""
    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(values, [low_percent, high_percent])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def otsu_threshold(image, bins: int = 256) -> float:
    """The level that best splits the pixels into two groups (Otsu).

    A handful of hot or dead pixels far out would take the split for
    themselves, the rest squeezed into a few of the histogram's bins: then
    they count at the edge of the rest and the split is made again. A rare
    signal keeps its split: more than a handful of pixels, not that far
    out, or a particle (3 × 3 pixels or more)."""
    data = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(data)
    values = data[finite]
    if values.size == 0:
        return 0.0
    low, high = float(values.min()), float(values.max())
    if is_flat(low, high):
        return low
    level = _otsu_split(values, low, high, bins)
    few = max(3, values.size // 10000)
    for _ in range(3):  # hot and dead pixels, at several levels: one at a time
        above = values >= level
        count = int(np.count_nonzero(above))
        if 0 < count <= few:  # hot pixels?
            side, rest = finite & (data >= level), values[~above]
        elif 0 < values.size - count <= few:  # dead pixels?
            side, rest = finite & (data < level), values[above]
        else:
            break
        # The spread of the rest without the strays at its other end.
        core_low, core_high = (float(v) for v in np.percentile(rest, [0.05, 99.95]))
        if not core_low < core_high or 64.0 * (core_high - core_low) >= high - low:
            break  # nothing left to split, or the rest is not squeezed
        if _holds_object(side):
            break
        low, high = float(rest.min()), float(rest.max())
        data = np.clip(data, low, high)  # NaN stay NaN
        values = data[finite]
        level = _otsu_split(values, low, high, bins)
    return level


def _same_image(stack, layer: int, other, other_layer: int) -> bool:
    """Whether layer ``layer`` of ``stack`` holds the values of layer
    ``other_layer`` of ``other``."""
    if not (0 <= layer < stack.n_images and 0 <= other_layer < other.n_images):
        return False
    # As the composite keeps its maps: in its rows and columns, in its precision.
    first = np.asarray(stack.along(other).data[layer])
    second = np.asarray(other.data[other_layer])
    return first.shape == second.shape and bool(
        np.array_equal(first.astype(second.dtype), second, equal_nan=True)
    )


def _same_classes(stack, layer: int, class_map, bit: int, threshold) -> bool:
    """Whether layer ``layer`` of ``stack`` is at or above ``threshold``
    where ``class_map`` says its map ``bit`` is, and nowhere else."""
    values = np.asarray(stack.along(class_map).data)
    codes = np.asarray(class_map.data[0], dtype=np.float64)
    if not 0 <= layer < len(values) or values[layer].shape != codes.shape:
        return False
    counted = np.isfinite(codes)  # not where a map had no value
    values = np.asarray(values[layer][counted], dtype=np.float64)
    present = (codes[counted].astype(np.int64) >> bit) & 1 == 1
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        return False
    with np.errstate(invalid="ignore"):
        return bool(np.isfinite(values).all() and np.array_equal(values >= threshold, present))


def _holds_object(mask: np.ndarray) -> bool:
    """Whether pixels of ``mask`` (an image) form an object 3 × 3 pixels
    across or more: a particle, not hot or dead pixels (spread over 2 × 2 at
    most by resampling) or a bad row or column."""
    if mask.ndim != 2:
        return False
    rows, columns = np.nonzero(mask)  # a handful
    left = set(zip(rows.tolist(), columns.tolist()))
    while left:
        group = [left.pop()]
        top = bottom = group[0][0]
        first = last = group[0][1]
        while group:  # the pixels touching this one, corners too
            row, column = group.pop()
            top, bottom = min(top, row), max(bottom, row)
            first, last = min(first, column), max(last, column)
            for step in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                pixel = (row + step[0], column + step[1])
                if pixel in left:
                    left.remove(pixel)
                    group.append(pixel)
        if bottom - top >= 2 and last - first >= 2:
            return True
    return False


def _otsu_split(values: np.ndarray, low: float, high: float, bins: int) -> float:
    """Otsu's level for ``values`` in a histogram from ``low`` to ``high``."""
    try:
        counts, edges = np.histogram(values, bins=bins, range=(low, high))
    except ValueError:
        # A range too narrow for its size (1e30 to 1e30 + a little) has no
        # bins: there is nothing to split.
        return 0.5 * low + 0.5 * high
    centers = 0.5 * (edges[:-1] + edges[1:])
    weights = counts.astype(np.float64)
    below = np.cumsum(weights)
    above = below[-1] - below
    sums = np.cumsum(weights * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_below = sums / below
        mean_above = (sums[-1] - sums) / above
        between = below * above * (mean_below - mean_above) ** 2
    between = np.nan_to_num(between, nan=-1.0)
    # Between two well separated groups every level in the gap splits them
    # alike: take the middle of that flat top, not its edge.
    first = int(np.argmax(between))
    best = between[first]
    last = first
    while last + 1 < between.size and between[last + 1] >= best * (1.0 - 1e-9):
        last += 1
    return float(edges[(first + last) // 2 + 1])


def in_two_groups(image, level: float) -> bool:
    """Whether the pixels lie in two groups with ``level`` between them, or
    ``level`` far beyond the noise of the one they lie in (particles whose
    thickness runs down to nothing).

    Otsu's method splits every map, also one of noise alone: in halves. The
    histogram has a dip at the level only where there are two groups. (How
    far apart the means are, against the noise, does not tell: it grows when
    the noise is smoothed.) A map of a few pixels, or of one or two values,
    counts as two groups: nothing can be said of it."""
    from scipy.ndimage import gaussian_filter1d  # here: loading scipy is slow

    values = np.asarray(image, dtype=np.float64)
    step = max(1, int(np.sqrt(values.size / 1e6)))
    values = values[::step, ::step]  # a million pixels tell as much
    values = values[np.isfinite(values)]
    above = values >= level
    if values.size < 500 or above.all() or not above.any():
        return True
    # Without the farthest pixels of either group: hot and dead ones.
    low = float(np.percentile(values[~above], 0.1))
    high = float(np.percentile(values[above], 99.9))
    if is_flat(low, high):
        return True
    # Counts and other round numbers leave bins empty between them, which are
    # no dip: spread evenly, each over its step.
    some = np.unique(values[:: max(1, values.size // 10000)])
    some = some[(some >= low) & (some <= high)]
    if some.size < 3:
        return True
    apart = float(np.diff(some).min())
    if apart > (high - low) / 64:
        values = values + apart * (np.random.default_rng(0).random(values.size) - 0.5)
    counts, edges = np.histogram(values, bins=64, range=(low, high))
    counts = gaussian_filter1d(counts.astype(np.float64), 1.5)
    split = int(np.clip(np.searchsorted(edges, level) - 1, 1, 62))
    # A dip: the histogram rises again beyond it. Measured on maps of known
    # shares: 0.63 to 0.99 where noise gave a wrong share, 0.5 at most where
    # the share was right.
    first = max(0, split - 4)
    dip = first + int(np.argmin(counts[first:split + 5]))
    if counts[dip] <= 0.6 * min(counts[:dip + 1].max(), counts[dip:].max()):
        return True
    # The noise of the largest group: its half width at half maximum, on the
    # side of the level. (Amounts cut at zero are no group without noise.)
    lowest = values == values.min()
    if np.count_nonzero(lowest) > 0.05 * values.size:
        counts = np.histogram(values[~lowest], bins=64, range=(low, high))[0].astype(np.float64)
        counts = gaussian_filter1d(counts, 1.5)
    peak = int(np.argmax(counts))
    side = counts[peak:] if split > peak else counts[peak::-1]
    width = int(np.argmax(side < 0.5 * counts[peak]))
    return bool(width and abs(split - peak) > 3 * width)


def overlap_codes(images, thresholds) -> np.ndarray:
    """The class of each pixel: bit 1 when the first map is at or above its
    threshold, 2 the second, 4 the third; -1 where a map has no value."""
    shape = next(np.shape(image) for image in images if image is not None)
    codes = np.zeros(shape, dtype=np.int16)
    valid = np.ones(shape, dtype=bool)
    for index, image in enumerate(images[:CHANNELS]):
        if image is None:
            continue
        values = np.asarray(image, dtype=np.float64)
        finite = np.isfinite(values)
        valid &= finite
        with np.errstate(invalid="ignore"):
            present = finite & (values >= float(thresholds[index]))
        codes |= (present.astype(np.int16) << index)
    codes[~valid] = -1
    return codes


def class_names(channel_names) -> list[str]:
    """The names of the eight classes: none, A, B, A + B, C, A + C, …"""
    names = [str(name or f"map {index + 1}") for index, name in enumerate(channel_names)]
    names += [f"map {index + 1}" for index in range(len(names), CHANNELS)]
    result = []
    for code in range(2 ** CHANNELS):
        parts = [names[index] for index in range(CHANNELS) if code & (1 << index)]
        result.append(" + ".join(parts) if parts else "none")
    return result


def class_counts(codes) -> np.ndarray:
    """Pixels per class (no-data pixels left out)."""
    codes = np.asarray(codes)
    return np.bincount(codes[codes >= 0].ravel(), minlength=2 ** CHANNELS)[: 2 ** CHANNELS]


def class_rgb(codes) -> np.ndarray:
    """The class map in the class colors, (rows, columns, 3) uint8."""
    table = np.array(
        [_hex_rgb(color) for color in (*CLASS_COLORS, NO_DATA_COLOR)]
    )
    table = np.round(table * 255.0).astype(np.uint8)
    codes = np.asarray(codes)
    return table[np.where(codes >= 0, codes, len(CLASS_COLORS))]


def class_colormap() -> pg.ColorMap:
    """A colormap that shows class numbers 0–7 in the class colors over
    levels −0.5 to 7.5 (for the image window)."""
    positions, colors = [], []
    count = len(CLASS_COLORS)
    for code, color in enumerate(CLASS_COLORS):
        rgb = tuple(int(round(value * 255)) for value in _hex_rgb(color))
        start, stop = code / count, (code + 1) / count
        positions += [start + (1e-4 if code else 0.0), stop - (1e-4 if code < count - 1 else 0.0)]
        colors += [rgb, rgb]
    return pg.ColorMap(np.array(positions), np.array(colors, dtype=np.ubyte))


def apply_class_colors(window) -> bool:
    """Show a class map (``CLASS_METADATA_KEY``) in an image window in the
    class colors, with the levels locked. False when it is no class map."""
    stack = getattr(window, "stack", None)
    if stack is None or not isinstance(stack.data_array.attrs.get(CLASS_METADATA_KEY), dict):
        return False
    viewer = window.viewer
    viewer.hist.gradient.setColorMap(class_colormap())
    viewer.hist.gradient.showTicks(False)
    lock = getattr(window, "chk_lock_levels", None)
    if lock is not None and not lock.isChecked():
        lock.setChecked(True)
    viewer.hist.setLevels(-0.5, len(CLASS_COLORS) - 0.5)
    if hasattr(window, "_has_contrast_levels"):
        window._has_contrast_levels = True  # no automatic levels later
    update_fields = getattr(window, "_update_histogram_level_fields", None)
    if callable(update_fields):
        update_fields()
    return True


def venn_disks(size: int = 140) -> list[np.ndarray]:
    """Three overlapping disks (1 inside, 0 outside), for the legend; the
    margin above and below holds the names."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    radius = 0.24 * size
    centers = (
        (0.38 * size, 0.40 * size),
        (0.62 * size, 0.40 * size),
        (0.50 * size, 0.61 * size),
    )
    return [
        ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2).astype(np.float64)
        for cx, cy in centers
    ]


def _rgb_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    rows, columns, _ = rgb.shape
    image = QImage(rgb.data, columns, rows, 3 * columns, QImage.Format.Format_RGB888)
    return image.copy()


def legend_pixmap(mode: str, palette: str, names, present=(True, True, True), size: int = 140) -> QPixmap:
    """The Venn legend: three disks in the channel colors (their overlaps
    mixed), or in the class colors."""
    disks = venn_disks(size)
    disks = [disk if shown else None for disk, shown in zip(disks, present)]
    if not any(shown for shown in present):
        disks = venn_disks(size)
    if mode == "classes":
        rgb = class_rgb(overlap_codes(disks, (0.5, 0.5, 0.5)))
    else:
        rgb = compose_rgb(disks, [(0.0, 1.0)] * CHANNELS, palette=palette)
    # White outside the disks reads better beside the controls than black.
    outside = np.ones((size, size), dtype=bool)
    for disk in venn_disks(size):
        outside &= disk == 0
    rgb[outside] = 255
    pixmap = QPixmap.fromImage(_rgb_qimage(rgb))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    font = QFont()
    font.setPixelSize(10)
    font.setBold(True)
    painter.setFont(font)
    # The names sit outside the disks: the first two above, the third below.
    spots = ((0.27, 0.065), (0.73, 0.065), (0.5, 0.935))
    for (fx, fy), text, shown in zip(spots, _legend_names(names), present):
        if not shown:
            continue
        rect = QRectF(fx * size - 0.25 * size, fy * size - 7, 0.5 * size, 14)
        painter.setPen(QPen(QColor("#202020")))
        painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
    painter.end()
    return pixmap


def _composite_channels(item) -> list:
    """The channels a saved composite's record lists (else [])."""
    stack = getattr(item, "stack", None)
    record = stack.data_array.attrs.get(COMPOSITE_METADATA_KEY) if stack is not None else None
    if isinstance(record, dict) and isinstance(record.get("channels"), list):
        return record["channels"]
    return []


def _composite_layer_name(item, layer: int) -> str:
    """For a layer of a saved composite, the name of the map it holds
    (else empty)."""
    channels = _composite_channels(item)
    if 0 <= int(layer) < len(channels) and isinstance(channels[int(layer)], dict):
        return str(channels[int(layer)].get("name") or "")
    return ""


def _composite_shown_name(item, layer: int) -> str:
    """For a layer of a saved composite, its map's name as it was shown
    (else empty): the layers of one stack keep their energies or numbers."""
    channels = _composite_channels(item)
    if not (0 <= int(layer) < len(channels) and isinstance(channels[int(layer)], dict)):
        return ""
    entry = channels[int(layer)]
    name = str(entry.get("name") or "")
    shown = str(entry.get("shown") or "")
    if shown or not name:
        return shown
    # Saved before the names were kept: tell layers of one stack apart.
    alike = sum(isinstance(other, dict) and other.get("name") == name for other in channels)
    return f"{name} layer {_int_or(entry.get('layer'), 0)}" if alike > 1 else name


def _layer_name(item, layer: int) -> str:
    """A map's name: the dataset's, or for a layer of a saved composite the
    name of the map it holds (as the record stores it: a map is found
    again by this name)."""
    return _composite_layer_name(item, layer) or str(getattr(item, "name", ""))


def _shown_name(item, layer: int) -> str:
    """A map's name as the legend, the classes and the masks show it: a
    layer of a stack of more than one also by its energy or number."""
    name = _composite_shown_name(item, layer)
    if name:
        return name
    stack = getattr(item, "stack", None)
    if stack is not None and stack.n_images > 1:
        units = str(stack.axis_units("z") or "").strip()
        z = stack.z_coords
        value = z[int(layer)] if 0 <= int(layer) < z.size else np.nan
        # By its number where the energy does not tell it apart.
        if units in {"", "index"} or not np.isfinite(value) or np.count_nonzero(z == value) > 1:
            return f"{item.name} layer {int(layer)}"
        return f"{item.name} {value:.6g} {units}"
    return str(getattr(item, "name", ""))


def _legend_names(names) -> list[str]:
    """The names cut to fit the legend (12 characters): from the end,
    unless that leaves two alike, then in the middle."""
    names = [str(name or "") for name in names]
    cut = [name if len(name) <= 12 else name[:11] + "…" for name in names]
    return [
        short if cut.count(short) < 2 or len(name) <= 12 else name[:5] + "…" + name[-6:]
        for name, short in zip(names, cut)
    ]


def _system_path(item) -> str:
    """The file a map came from, if it is known."""
    stack = getattr(item, "stack", None)
    path = getattr(stack, "source_path", None) if stack is not None else None
    if not path and stack is not None:
        path = stack.data_array.attrs.get("source_filepath")
    return str(path or "")


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def composite_record(channels: list[dict], *, mode: str, palette: str) -> dict:
    """What a saved composite remembers (``COMPOSITE_METADATA_KEY``)."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": str(mode),
        "palette": str(palette),
        "channels": [dict(channel) for channel in channels],
    }


# ---------------------------------------------------------------- window
class _LevelSpinBox(CompactDoubleSpinBox):
    """A level or a threshold of a map, kept as it was worked out or typed and
    shown with five digits: what the box rounded, or cut off at its range, put
    pixels on the wrong side. Only a step of its arrows is rounded (0.1 + 0.2)."""

    def __init__(self) -> None:
        super().__init__(significant_digits=5)
        self.setRange(-1e99, 1e99)
        self.setDecimals(60)  # Qt rounds the number to them, not only its text
        self.step_decimals = 9

    def stepBy(self, steps: int) -> None:  # noqa: N802 (Qt API)
        with signals_blocked(self):
            before = self.value()
            super().stepBy(steps)
            value = round(self.value(), self.step_decimals)
            self.setValue(before)
        self.setValue(value)


@dataclass
class _Row:
    chip: QLabel
    combo: RefreshingComboBox
    layer: QSpinBox
    low: _LevelSpinBox
    high: _LevelSpinBox
    gamma: QDoubleSpinBox
    method: QComboBox
    threshold: _LevelSpinBox
    levels_typed: bool = False  # by the user, or a saved composite's: not worked out from the map


class RGBCompositeWindow(QMainWindow):
    """Three maps as one RGB image, and their overlap classes."""

    def __init__(
        self,
        parent=None,
        *,
        image_items: Callable[[], list],
        item_for: Callable[[str], Any],
        layer_for: Callable[[Any], int],
        save_stack: Callable[[ImageStack, str], Any],
        item_path: Callable[[Any], str] | None = None,
        list_names: Callable[[list], list[str]] | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("RGB composite")
        self._image_items = image_items
        self._item_for = item_for
        self._layer_for = layer_for
        self._save_stack = save_stack
        self._item_path = item_path or (lambda item: str(item.name))
        self._list_names = list_names or (lambda items: [str(item.name) for item in items])
        self._codes: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self._present: tuple[bool, ...] = (False,) * CHANNELS
        self._shown_names: list[str] = []
        self._layers_seen = tuple(LayersSeen() for _channel in range(CHANNELS))
        self._gone_note = ""  # maps a reopened class map no longer finds, or as others
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self.refresh)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        top = QHBoxLayout()
        self.radio_rgb = QRadioButton("RGB composite")
        self.radio_classes = QRadioButton("Overlap classes")
        self.radio_rgb.setToolTip(
            "Each map lights its color between its low and high level; "
            "overlaps mix (red + green = yellow …)."
        )
        self.radio_classes.setToolTip(
            "Each map is present above its threshold: eight classes, from "
            "none to all three."
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.radio_rgb)
        self._mode_group.addButton(self.radio_classes)
        self.radio_rgb.setChecked(True)
        self.cmb_palette = QComboBox()
        for key, palette in PALETTES.items():
            self.cmb_palette.addItem(palette.name, key)
        self.cmb_palette.setToolTip(
            "Color-blind safe: orange, sky blue and reddish purple, a little "
            "darker so that every overlap keeps its own color."
        )
        top.addWidget(self.radio_rgb)
        top.addWidget(self.radio_classes)
        top.addStretch()
        self.lbl_palette = QLabel("Colors")
        top.addWidget(self.lbl_palette)
        top.addWidget(self.cmb_palette)
        layout.addLayout(top)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        self.lbl_layer = QLabel("Layer")
        self.lbl_layer.hide()
        self.lbl_low = QLabel("Low")
        self.lbl_high = QLabel("High")
        self.lbl_gamma = QLabel("γ")
        self.lbl_threshold = QLabel("Present at or above")
        grid.addWidget(QLabel("Map"), 0, 1)
        grid.addWidget(self.lbl_layer, 0, 2)
        grid.addWidget(self.lbl_low, 0, 3)
        grid.addWidget(self.lbl_high, 0, 4)
        grid.addWidget(self.lbl_gamma, 0, 5)
        grid.addWidget(self.lbl_threshold, 0, 6, 1, 2)
        self.rows: list[_Row] = []
        for index in range(CHANNELS):
            chip = QLabel()
            chip.setFixedSize(16, 16)
            combo = RefreshingComboBox(lambda i=index: self._fill_combo(i))
            combo.setMinimumWidth(170)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(12)  # under the 170 px minimum
            low, high, threshold = (_LevelSpinBox() for _ in range(3))
            for spin in (low, high, threshold):
                spin.setKeyboardTracking(False)
                spin.setMinimumWidth(92)
            gamma = QDoubleSpinBox()
            gamma.setRange(0.1, 5.0)
            gamma.setSingleStep(0.1)
            gamma.setDecimals(2)
            gamma.setValue(1.0)
            gamma.setKeyboardTracking(False)
            gamma.setToolTip("Above 1 brightens the faint parts of the map")
            method = QComboBox()
            for key in METHODS:
                method.addItem(METHOD_LABELS[key], key)
            method.setToolTip(
                "Otsu: the level that best splits the map in two. Manual: "
                "type it. Low level: the map's low level."
            )
            layer = QSpinBox()
            layer.setRange(0, 0)
            layer.setKeyboardTracking(False)
            layer.setToolTip("Which layer of the stack (from 0)")
            layer.hide()
            row = _Row(chip, combo, layer, low, high, gamma, method, threshold)
            self.rows.append(row)
            for column, widget in enumerate(
                (chip, combo, layer, low, high, gamma, method, threshold)
            ):
                grid.addWidget(widget, index + 1, column)
            combo.currentIndexChanged.connect(
                lambda _index, i=index: self._channel_changed(i)
            )
            layer.valueChanged.connect(
                lambda value, i=index: self._channel_changed(i, layer=value)
            )
            for spin in (low, high, gamma, threshold):
                spin.valueChanged.connect(self.schedule_refresh)
            for spin in (low, high):  # (by the user: _set_spin blocks the signals)
                spin.valueChanged.connect(lambda _value, i=index: self._levels_changed(i))
            method.currentIndexChanged.connect(
                lambda _index, i=index: self._method_changed(i)
            )
        # Maps dragged from the Data Browser; several fill red, green, blue.
        accept_dataset_drops(*(row.combo for row in self.rows))
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        body = QHBoxLayout()
        self.plot_widget = pg.PlotWidget(
            axisItems=image_axis_items("left", "bottom")
        )
        apply_plot_theme(self.plot_widget)
        add_corner_copy_button(self.plot_widget)
        self.plot_widget.setMinimumSize(320, 260)
        plot = self.plot_widget.getPlotItem()
        plot.invertY(True)
        plot.setAspectLocked(True)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        plot.addItem(self.image_item)
        body.addWidget(self.plot_widget, stretch=1)

        side = QVBoxLayout()
        self.lbl_legend = QLabel()
        self.lbl_legend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(self.lbl_legend)
        self.table = QTableWidget(len(CLASS_COLORS), 3)
        self.table.setHorizontalHeaderLabels(["Class", "Pixels", "Area"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setWordWrap(True)  # long names break at " + "
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumWidth(290)
        side.addWidget(self.table)
        side.addStretch()
        body.addLayout(side)
        layout.addLayout(body, stretch=1)

        self.lbl_status = plain_label()
        self.lbl_status.setWordWrap(True)
        set_label_role(self.lbl_status, "hint")
        layout.addWidget(self.lbl_status)
        self.lbl_error = plain_label()
        self.lbl_error.setWordWrap(True)
        set_label_role(self.lbl_error, "warning")
        self.lbl_error.hide()
        layout.addWidget(self.lbl_error)
        for label in (self.lbl_status, self.lbl_error):
            wrap_without_widening(label)  # the tooltip has the whole line

        buttons = QHBoxLayout()
        self.btn_auto = QPushButton("Auto levels")
        self.btn_auto.setToolTip("Levels from the 1st to the 99th percentile of each map")
        self.btn_save_composite = QPushButton("Save composite")
        self.btn_save_composite.setToolTip(
            "Save the three maps as one dataset that opens here again, with "
            "its levels and thresholds"
        )
        self.btn_save_classes = QPushButton("Save class map")
        self.btn_save_classes.setToolTip(
            "Save the class of each pixel (0 none … 7 all three) as a dataset"
        )
        self.btn_masks = QPushButton("Save class mask")
        self.btn_masks.setToolTip("Save one class as a mask: 1 in the class, 0 elsewhere")
        self._mask_menu = QMenu(self.btn_masks)
        self._mask_menu.aboutToShow.connect(self._fill_mask_menu)
        self.btn_masks.setMenu(self._mask_menu)
        for button in (self.btn_auto, self.btn_save_composite, self.btn_save_classes, self.btn_masks):
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.setCentralWidget(central)

        self._restore_settings()
        self.radio_rgb.toggled.connect(self._mode_changed)
        self.cmb_palette.currentIndexChanged.connect(self._palette_changed)
        self.btn_auto.clicked.connect(self.auto_levels)
        self.btn_save_composite.clicked.connect(lambda _checked=False: self.save_composite())
        self.btn_save_classes.clicked.connect(lambda _checked=False: self.save_class_map())
        for index in range(CHANNELS):
            self._fill_combo(index)
        self._update_mode_widgets()
        self.resize(940, 640)
        self.refresh()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            # The maps may have changed meanwhile (filtered, aligned,
            # removed, another file opened …).
            for index in range(CHANNELS):
                self._fill_combo(index)
            self.schedule_refresh()

    # ------------------------------------------------------------ settings
    def _restore_settings(self) -> None:
        settings = app_settings()
        mode = str(settings.value(f"{_SETTINGS_PREFIX}/mode", "rgb"))
        palette = str(settings.value(f"{_SETTINGS_PREFIX}/palette", "rgb"))
        self.radio_classes.setChecked(mode == "classes")
        self.radio_rgb.setChecked(mode != "classes")
        index = self.cmb_palette.findData(palette)
        self.cmb_palette.setCurrentIndex(max(0, index))

    def _store_settings(self) -> None:
        settings = app_settings()
        settings.setValue(f"{_SETTINGS_PREFIX}/mode", self.mode)
        settings.setValue(f"{_SETTINGS_PREFIX}/palette", self.palette)

    @property
    def mode(self) -> str:
        return "classes" if self.radio_classes.isChecked() else "rgb"

    def set_mode(self, mode: str) -> None:
        (self.radio_classes if mode == "classes" else self.radio_rgb).setChecked(True)

    @property
    def palette(self) -> str:
        return str(self.cmb_palette.currentData() or "rgb")

    def set_palette(self, palette: str) -> None:
        index = self.cmb_palette.findData(palette)
        if index >= 0:
            self.cmb_palette.setCurrentIndex(index)

    def _mode_changed(self, *_args) -> None:
        self._update_mode_widgets()
        self._store_settings()
        self.schedule_refresh()

    def _palette_changed(self, *_args) -> None:
        self._update_mode_widgets()
        self._store_settings()
        self.schedule_refresh()

    def _update_mode_widgets(self) -> None:
        classes = self.mode == "classes"
        for widget in (self.lbl_low, self.lbl_high, self.lbl_gamma, self.lbl_palette, self.cmb_palette):
            widget.setVisible(not classes)
        self.lbl_threshold.setVisible(classes)
        self.table.setVisible(classes)
        for index, row in enumerate(self.rows):
            for widget in (row.low, row.high, row.gamma):
                widget.setVisible(not classes)
            row.method.setVisible(classes)
            row.threshold.setVisible(classes)
            row.threshold.setReadOnly(row.method.currentData() != "manual")
            color = (
                CLASS_COLORS[1 << index]
                if classes
                else PALETTES[self.palette].colors[index]
            )
            row.chip.setStyleSheet(
                f"background: {color}; border-radius: 8px; border: 1px solid #00000040;"
            )

    # ------------------------------------------------------------ channels
    def _candidates(self) -> list:
        return [
            item
            for item in self._image_items()
            if item.stack is not None and not item.is_4d
        ]

    def _fill_combo(self, index: int) -> None:
        combo = self.rows[index].combo
        current = str(combo.currentData() or "")
        with signals_blocked(combo):
            combo.clear()
            combo.addItem("(none)", "")
            candidates = self._candidates()
            for item, name in zip(candidates, self._list_names(candidates)):
                combo.addItem(name, str(item.item_id))
            found = combo.findData(current)
            combo.setCurrentIndex(max(0, found))
        if current and found < 0:  # the dataset went away
            self._channel_changed(index)

    def experiment_changed(self) -> None:
        """Datasets were added, renamed or removed, or another experiment is
        open: the lists offer what there is now, and a map that went away
        leaves the image (Save made a class map without it, another one than
        the image shown, or failed)."""
        for index in range(CHANNELS):
            self._fill_combo(index)
        if self.channel_names() != self._shown_names:
            self.refresh()

    def data_changed(self, item_ids) -> None:
        """Maps whose values changed in place: what athina worked out from them
        is worked out again, Otsu's threshold (a map divided by a reference
        kept the one of before) and the levels (a map centred about zero was
        black all over). What was typed stays."""
        self._follow_layers()
        for index, item_id in enumerate(self.channel_ids()):
            channel = self._channel_image(index) if item_id in item_ids else None
            if channel is None:
                continue
            if not self.rows[index].levels_typed:
                self._auto_levels_of(index, channel[2])
            if self.rows[index].method.currentData() == "otsu":
                self._update_threshold(index, channel[2])
        self.schedule_refresh()

    def _follow_layers(self) -> None:
        """Each channel stays on its image when layers of its stack were
        removed, inserted or turned round: the levels and the threshold were
        set for that one."""
        for index, item_id in enumerate(self.channel_ids()):
            item = self._item_for(item_id) if item_id else None
            if item is None or item.stack is None or item.stack.is_empty:
                continue
            row = self.rows[index]
            [(layer, there)] = self._layers_seen[index].follow(item, [row.layer.value()])
            if there:
                with signals_blocked(row.layer):
                    row.layer.setMaximum(max(0, item.stack.n_images - 1))
                    row.layer.setValue(layer)
            else:
                self._channel_changed(index, refresh=False, layer=layer)
                self._gone_note = f"The layer shown of {item.name} is gone: this is the nearest one."

    def channel_ids(self) -> list[str]:
        return [str(row.combo.currentData() or "") for row in self.rows]

    def set_channels(self, item_ids, layers=None) -> None:
        """Show these datasets (up to three, "" for none), with auto levels;
        ``layers``: which layer of each (None: the one its window shows)."""
        ids = [str(value or "") for value in list(item_ids)[:CHANNELS]]
        ids += [""] * (CHANNELS - len(ids))
        layers = list(layers or [])
        for index, item_id in enumerate(ids):
            self._fill_combo(index)
            combo = self.rows[index].combo
            with signals_blocked(combo):
                combo.setCurrentIndex(max(0, combo.findData(item_id)))
            layer = layers[index] if index < len(layers) else None
            self._channel_changed(index, refresh=False, layer=layer)
        self.refresh()

    def channel_layers(self) -> list[int]:
        return [int(row.layer.value()) for row in self.rows]

    def _channel_image(self, index: int):
        """(item, layer, image) of a channel, or None."""
        item_id = self.channel_ids()[index]
        item = self._item_for(item_id) if item_id else None
        if item is None or item.stack is None or item.stack.is_empty:
            return None
        # In the rows and columns of the first map, whose axes the image has.
        first = next(
            other.stack
            for other in (self._item_for(key) for key in self.channel_ids() if key)
            if other is not None and other.stack is not None and not other.stack.is_empty
        )
        stack = item.stack.along(first)
        layer = 0
        if stack.n_images > 1:
            layer = max(0, min(int(self.rows[index].layer.value()), stack.n_images - 1))
        return item, layer, np.asarray(stack.data[layer], dtype=np.float64)

    def _default_layer(self, item) -> int:
        try:
            return int(self._layer_for(item))
        except (TypeError, ValueError, RuntimeError):
            return 0

    def _channel_changed(
        self, index: int, *, refresh: bool = True, layer: int | None = None
    ) -> None:
        """A row shows another map (or layer): its levels and threshold
        start again from that image."""
        self._gone_note = ""
        row = self.rows[index]
        item_id = self.channel_ids()[index]
        item = self._item_for(item_id) if item_id else None
        count = item.stack.n_images if item is not None and item.stack is not None else 1
        if layer is None:
            layer = self._default_layer(item) if count > 1 else 0
        with signals_blocked(row.layer):
            row.layer.setRange(0, max(0, count - 1))
            row.layer.setValue(max(0, min(int(layer), count - 1)))
        if item is not None and item.stack is not None:
            self._layers_seen[index].follow(item, [0])  # picked in the stack as it is now
        self._update_layer_widgets()
        channel = self._channel_image(index)
        if channel is not None:
            self._auto_levels_of(index, channel[2])
            self._update_threshold(index, channel[2])
        if refresh:
            self.refresh()

    @staticmethod
    def _set_steps(row: _Row, span: float) -> None:
        """Arrow steps of about a hundredth of the map's range."""
        span = abs(float(span))
        step = 10.0 ** np.floor(np.log10(span / 100.0)) if np.isfinite(span) and span > 0 else 1.0
        decimals = 4 - int(np.floor(np.log10(step)))
        for spin in (row.low, row.high, row.threshold):
            spin.setSingleStep(float(step))
            spin.step_decimals = max(9, decimals)

    def _fit_layer_boxes(self, channels) -> None:
        """A stack that lost layers since it was picked, or got some: the
        box said 5 of a stack whose layer 2, now its last, was shown."""
        for row, channel in zip(self.rows, channels):
            last = channel[0].stack.n_images - 1 if channel is not None else row.layer.maximum()
            if row.layer.maximum() != last:
                with signals_blocked(row.layer):
                    row.layer.setMaximum(last)
        self._update_layer_widgets()

    def _update_layer_widgets(self) -> None:
        shown = [row.layer.maximum() > 0 for row in self.rows]
        for row, visible in zip(self.rows, shown):
            row.layer.setVisible(visible)
        self.lbl_layer.setVisible(any(shown))

    @staticmethod
    def _set_spin(spin, value: float) -> None:
        with signals_blocked(spin):
            spin.setValue(float(value))

    def _method_changed(self, index: int) -> None:
        channel = self._channel_image(index)
        if channel is not None:
            self._update_threshold(index, channel[2])
        self._update_mode_widgets()
        self.schedule_refresh()

    def _levels_changed(self, index: int) -> None:
        row = self.rows[index]
        row.levels_typed = True
        if row.method.currentData() == "low":
            self._set_spin(row.threshold, row.low.value())

    def _update_threshold(self, index: int, image) -> None:
        row = self.rows[index]
        method = row.method.currentData()
        if method == "otsu":
            low, high = auto_levels(image)  # the map can have got other values in place
            self._set_steps(row, high - low)
            self._set_spin(row.threshold, otsu_threshold(image))
        elif method == "low":
            self._set_spin(row.threshold, row.low.value())

    def auto_levels(self) -> None:
        for index in range(CHANNELS):
            channel = self._channel_image(index)
            if channel is not None:
                self._auto_levels_of(index, channel[2])
        self.refresh()

    def _auto_levels_of(self, index: int, image) -> None:
        row = self.rows[index]
        low, high = auto_levels(image)
        row.levels_typed = False
        self._set_steps(row, high - low)
        self._set_spin(row.low, low)
        self._set_spin(row.high, high)
        if row.method.currentData() == "low":
            self._set_spin(row.threshold, low)

    def levels(self, index: int) -> tuple[float, float]:
        row = self.rows[index]
        return float(row.low.value()), float(row.high.value())

    def set_levels(self, index: int, low: float, high: float) -> None:
        row = self.rows[index]
        row.levels_typed = True
        self._set_spin(row.low, low)
        self._set_spin(row.high, high)
        if row.method.currentData() == "low":
            self._set_spin(row.threshold, low)
        self.schedule_refresh()

    def threshold(self, index: int) -> float:
        return float(self.rows[index].threshold.value())

    def set_threshold(self, index: int, value: float, method: str = "manual") -> None:
        row = self.rows[index]
        with signals_blocked(row.method):
            row.method.setCurrentIndex(max(0, row.method.findData(method)))
        self._set_spin(row.threshold, value)
        self._update_mode_widgets()
        self.schedule_refresh()

    # ------------------------------------------------------------ drawing
    def schedule_refresh(self, *_args) -> None:
        self._timer.start()

    def _channels(self):
        return [self._channel_image(index) for index in range(CHANNELS)]

    def channel_names(self) -> list[str]:
        """The maps' names as the legend, the classes and the masks show
        them (see _shown_name)."""
        names = []
        for channel in self._channels():
            names.append(_shown_name(*channel[:2]) if channel is not None else "")
        return names

    def _show_error(self, text: str) -> None:
        self.lbl_error.setText(text)
        self.lbl_error.setToolTip(text)
        self.lbl_error.setVisible(bool(text))

    def refresh(self) -> None:
        self._timer.stop()
        self._follow_layers()
        channels = self._channels()
        self._fit_layer_boxes(channels)
        present = tuple(channel is not None for channel in channels)
        self._shown_names = self.channel_names()
        names = class_names(self._shown_names)
        self.lbl_legend.setPixmap(
            legend_pixmap(
                self.mode, self.palette,
                [name or "" for name in self.channel_names()], present,
            )
        )
        self._update_mode_widgets()
        self._rgb = None
        self._codes = None
        self._present = present
        if not any(present):
            self.image_item.clear()
            self._fill_table(None, names)
            self._show_error(self._gone_note)
            self.lbl_status.setText("Pick up to three maps of one area.")
            self._update_buttons()
            return
        # By row, not by name: maps in two folders may share a name.
        shapes = [
            (self._item_path(channel[0]) or channel[0].name, channel[2].shape)
            for channel in channels
            if channel is not None
        ]
        if len({shape for _name, shape in shapes}) > 1:
            sizes = ", ".join(
                f"{name} {shape[1]} × {shape[0]}" for name, shape in shapes
            )
            self.image_item.clear()
            self._fill_table(None, names)
            self._show_error(f"The maps differ in size ({sizes}): align them first.")
            self.lbl_status.setText("")
            self._update_buttons()
            return
        self._show_error(self._gone_note)
        images = [channel[2] if channel is not None else None for channel in channels]
        first = next(channel for channel in channels if channel is not None)
        stack = first[0].stack
        if self.mode == "classes":
            thresholds = [self.threshold(index) for index in range(CHANNELS)]
            self._codes = overlap_codes(images, thresholds)
            rgb = class_rgb(self._codes)
            self._fill_table(self._codes, names)
            self._show_error(" ".join(filter(None, (self._gone_note, self._one_group_note(images)))))
        else:
            rgb = compose_rgb(
                images,
                [self.levels(index) for index in range(CHANNELS)],
                [float(row.gamma.value()) for row in self.rows],
                palette=self.palette,
            )
            self._fill_table(None, names)
        self._rgb = rgb
        x, y = stack.x_coords, stack.y_coords
        if is_uneven(x) or is_uneven(y):
            # Drawn with each pixel as wide as its cell, as the image window's.
            rgb = rgb[np.ix_(even_grid(y), even_grid(x))]
        self.image_item.setImage(rgb, autoLevels=False, levels=(0, 255))
        self.image_item.setRect(self._image_rect(stack))
        plot = self.plot_widget.getPlotItem()
        plot.setLabel("bottom", stack.axis_label("x"))
        plot.setLabel("left", stack.axis_label("y"))
        parts = []
        for channel in channels:
            if channel is None:
                continue
            item, layer, image = channel
            text = _composite_layer_name(item, layer)
            if text:  # a layer of a saved composite
                text += f" ({item.name}, layer {layer})"
            elif item.stack.n_images > 1:
                text = f"{item.name} (layer {layer})"
            else:
                text = str(item.name)
            parts.append(text)
        rows, columns = first[2].shape
        self.lbl_status.setText(f"{columns} × {rows} px · " + " · ".join(parts))
        self.lbl_status.setToolTip(self.lbl_status.text())
        self._update_buttons()

    def _one_group_note(self, images) -> str:
        """What the table's shares are worth where Otsu had no two groups to
        split."""
        names = [
            self._shown_names[index]
            for index, image in enumerate(images)
            if image is not None
            and self.rows[index].method.currentData() == "otsu"
            and not in_two_groups(image, self.threshold(index))
        ]
        if not names:
            return ""
        several = len(names) > 1
        return (
            f"{', '.join(names)}: the pixels do not fall into two groups. The "
            f"share{'s' if several else ''} in the table depend{'' if several else 's'} on the "
            "threshold and may be noise. Smooth or bin the "
            f"map{'s' if several else ''}, or set the threshold by hand."
        )

    @staticmethod
    def _image_rect(stack: ImageStack) -> QRectF:
        x_edges = stack.axis_edges("x")
        y_edges = stack.axis_edges("y")
        return QRectF(
            float(x_edges[0]), float(y_edges[0]),
            float(x_edges[-1] - x_edges[0]), float(y_edges[-1] - y_edges[0]),
        )

    def _pixel_areas(self) -> tuple[np.ndarray, str] | None:
        """The area of every pixel: on an uneven axis they are of different
        widths, and a mean one gave a class of narrow pixels too much."""
        channels = [channel for channel in self._channels() if channel is not None]
        if not channels:
            return None
        stack = channels[0][0].stack
        units_x, units_y = stack.axis_units("x"), stack.axis_units("y")
        x, y = stack.x_coords, stack.y_coords
        if len(x) < 2 or len(y) < 2 or not same_unit(units_x, units_y) or same_unit(units_x, "px"):
            return None
        widths, heights = (np.abs(np.diff(stack.axis_edges(axis))) for axis in "xy")
        return np.outer(heights, widths), f"{units_x}²"

    def _fill_table(self, codes, names) -> None:
        counts = class_counts(codes) if codes is not None else np.zeros(len(CLASS_COLORS), int)
        total = int(counts.sum())
        areas = self._pixel_areas() if codes is not None else None
        if areas is not None:
            shown = codes >= 0
            sums = np.bincount(codes[shown], weights=areas[0][shown], minlength=len(CLASS_COLORS))
        for code in range(len(CLASS_COLORS)):
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(CLASS_COLORS[code]))
            name_item = QTableWidgetItem(names[code])
            name_item.setIcon(QIcon(swatch))
            name_item.setToolTip(names[code])
            self.table.setItem(code, 0, name_item)
            count = int(counts[code])
            share = 100.0 * count / total if total else 0.0
            self.table.setItem(code, 1, QTableWidgetItem(f"{count} ({share:.1f} %)" if codes is not None else ""))
            area_text = ""
            if areas is not None:
                area_text = f"{compact_number(float(sums[code]), 4)} {areas[1]}"
            self.table.setItem(code, 2, QTableWidgetItem(area_text))
            missing = any(
                code & (1 << index) and not shown
                for index, shown in enumerate(self._present)
            )
            self.table.setRowHidden(code, missing)
        # Tall enough for every class (no scrolling for eight rows), with at
        # most a line per map of the class: longer names are cut (the
        # tooltip has them), so they never make the window taller.
        self.table.setWordWrap(False)
        self.table.resizeRowsToContents()
        one_line = self.table.rowHeight(0)
        self.table.setWordWrap(True)  # long names break at " + "
        self.table.resizeRowsToContents()
        line = self.table.fontMetrics().lineSpacing()
        for code in range(len(CLASS_COLORS)):
            most = one_line + (max(1, code.bit_count()) - 1) * line
            if self.table.rowHeight(code) > most:
                self.table.setRowHeight(code, most)
        height = self.table.horizontalHeader().height() + 2 * self.table.frameWidth()
        height += sum(
            self.table.rowHeight(code)
            for code in range(len(CLASS_COLORS))
            if not self.table.isRowHidden(code)
        )
        self.table.setFixedHeight(height + 2)

    def _update_buttons(self) -> None:
        ready = self._rgb is not None
        self.btn_save_composite.setEnabled(ready)
        self.btn_save_classes.setEnabled(ready)
        self.btn_masks.setEnabled(ready)

    # ---------------------------------------------------------- results
    def composite_rgb(self) -> np.ndarray | None:
        """The image shown: the RGB composite or the class map, uint8."""
        return self._rgb

    def class_codes(self) -> np.ndarray:
        """The class of each pixel (−1: no data) with the thresholds set."""
        channels = self._channels()
        images = [channel[2] if channel is not None else None for channel in channels]
        if not any(image is not None for image in images):
            raise ValueError("Pick at least one map.")
        return overlap_codes(images, [self.threshold(index) for index in range(CHANNELS)])

    def settings_record(self) -> dict:
        channels = []
        for index, channel in enumerate(self._channels()):
            row = self.rows[index]
            entry = {
                "item_id": "",
                "name": "",
                "data_browser_path": "",
                "layer": 0,
                "levels": list(self.levels(index)),
                "gamma": float(row.gamma.value()),
                "threshold": self.threshold(index),
                "threshold_method": str(row.method.currentData()),
            }
            if channel is not None:
                item, layer, _image = channel
                entry.update(
                    item_id=str(item.item_id),
                    name=_layer_name(item, layer),
                    shown=_shown_name(item, layer),
                    data_browser_path=str(self._item_path(item)),
                    system_path=_system_path(item),
                    layer=int(layer),
                )
            channels.append(entry)
        return composite_record(channels, mode=self.mode, palette=self.palette)

    def _base_name(self) -> str:
        names = [name for name in self.channel_names() if name]
        return "_".join(names[:3]) or "composite"

    def _first_stack(self) -> ImageStack:
        channel = next(channel for channel in self._channels() if channel is not None)
        return channel[0].stack

    def _result_stack(self, data: np.ndarray, name: str, z_label: str, attrs: dict) -> ImageStack:
        source = self._first_stack().data_array
        layers = data.shape[0]
        data_array = xr.DataArray(
            data,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    np.arange(layers, dtype=np.float64), dims=("z",),
                    attrs={"long_name": z_label, "units": ""},
                ),
                "y": source.coords["y"].copy(deep=True),
                "x": source.coords["x"].copy(deep=True),
            },
            attrs=attrs,
        )
        return ImageStack.from_xarray(data_array, name=name)

    def _maps_dtype(self) -> np.dtype:
        """What holds the values of every map picked, single precision at least."""
        items = [self._item_for(item_id) for item_id in self.channel_ids() if item_id]
        return np.result_type(
            np.float32, *(item.stack.data.dtype for item in items if item is not None and item.stack is not None)
        )

    def save_composite(self):
        """Save the maps as one three-layer dataset that remembers how the
        composite was made."""
        channels = self._channels()
        if self._rgb is None or not any(channel is not None for channel in channels):
            return None
        shape = next(channel[2].shape for channel in channels if channel is not None)
        layers = [
            channel[2] if channel is not None else np.full(shape, np.nan)
            for channel in channels
        ]
        record = self.settings_record()
        stack = self._result_stack(
            # In the maps' own precision: 0.7 in single precision is below a
            # threshold of 0.7, and the pixels on it changed their class.
            np.stack(layers).astype(self._maps_dtype()),
            f"{self._base_name()}_rgb",
            "map",
            {COMPOSITE_METADATA_KEY: record, "long_name": "RGB composite"},
        )
        return self._save_stack(stack, "RGB composite")

    def save_class_map(self):
        """Save the class of each pixel (0 none … 7 all three; NaN where a
        map has no value)."""
        if self._timer.isActive():
            # A change waits to be shown: the picture (and the menu of
            # classes) were of the maps before it, of other sizes maybe.
            self.refresh()
        if self._rgb is None:
            return None
        codes = self.class_codes()
        data = codes.astype(np.float32)
        data[codes < 0] = np.nan
        record = self.settings_record()
        record["mode"] = "classes"
        record["names"] = class_names(self.channel_names())
        record["colors"] = list(CLASS_COLORS)
        stack = self._result_stack(
            data[None],
            f"{self._base_name()}_classes",
            "class map",
            {CLASS_METADATA_KEY: record, "long_name": "overlap class"},
        )
        return self._save_stack(stack, "class map")

    def save_class_mask(self, code: int):
        """Save one class as a mask: 1 in it, 0 elsewhere (NaN: no data)."""
        if self._timer.isActive():
            # A change waits to be shown: the picture (and the menu of
            # classes) were of the maps before it, of other sizes maybe.
            self.refresh()
        if self._rgb is None:
            return None
        codes = self.class_codes()
        mask = (codes == int(code)).astype(np.float32)
        mask[codes < 0] = np.nan
        names = class_names(self.channel_names())
        label = names[int(code)].replace(" + ", "+").replace(" ", "_")
        record = self.settings_record()
        record["class"] = {"code": int(code), "name": names[int(code)]}
        stack = self._result_stack(
            mask[None],
            f"{self._base_name()}_mask_{label}",
            "mask",
            {CLASS_METADATA_KEY + "_mask": record, "long_name": f"mask: {names[int(code)]}"},
        )
        return self._save_stack(stack, "class mask")

    def _fill_mask_menu(self) -> None:
        """The classes that can occur: none that needs an absent map."""
        self._mask_menu.clear()
        present = [channel is not None for channel in self._channels()]
        names = class_names(self.channel_names())
        for code, name in enumerate(names):
            if any(code & (1 << index) and not shown for index, shown in enumerate(present)):
                continue
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(CLASS_COLORS[code]))
            action = self._mask_menu.addAction(menu_text(name))
            action.setIcon(QIcon(swatch))
            action.triggered.connect(lambda _checked=False, c=code: self.save_class_mask(c))

    # ------------------------------------------------------------- reopen
    def load_composite(self, item) -> bool:
        """Show a saved composite (or class map) again as it was made."""
        stack = getattr(item, "stack", None)
        if stack is None:
            return False
        attrs = stack.data_array.attrs
        record = attrs.get(COMPOSITE_METADATA_KEY) or attrs.get(CLASS_METADATA_KEY)
        if not isinstance(record, dict):
            return False
        channels = record.get("channels") if isinstance(record.get("channels"), list) else []
        own_layers = COMPOSITE_METADATA_KEY in attrs and stack.n_images >= len(channels[:CHANNELS])
        ids, layers, gone, changed = [], [], [], []
        for index, entry in enumerate(channels[:CHANNELS]):
            entry = entry if isinstance(entry, dict) else {}
            item_id = str(entry.get("item_id") or "")
            name = str(entry.get("name") or "")
            layer = _int_or(entry.get("layer"), 0)
            known = self._item_for(item_id) if item_id else None
            if known is not None and own_layers:
                if not _same_image(known.stack, layer, stack, index):
                    # Processed since: at the levels of then it could be all
                    # black. The composite holds the map as it was.
                    item_id, layer = str(item.item_id), index
            elif known is not None:
                if CLASS_METADATA_KEY in attrs and not _same_classes(
                    known.stack, layer, stack, index, entry.get("threshold")
                ):
                    changed.append(str(self._item_path(known)) or name)
            else:
                # Opened from a file: find the map by its name. Another
                # dataset can have that name (run2/Fe for the deleted
                # run1/Fe): a composite that holds its maps takes only one
                # with the values it was made of, a class map (it holds no
                # maps) only one that gives its classes.
                path = str(entry.get("data_browser_path") or "")
                named = [candidate for candidate in self._candidates() if name and candidate.name == name]
                if own_layers:
                    named = [
                        candidate
                        for candidate in named
                        if _same_image(candidate.stack, layer, stack, index)
                    ]
                elif CLASS_METADATA_KEY in attrs:
                    named = [
                        candidate
                        for candidate in named
                        if _same_classes(candidate.stack, layer, stack, index, entry.get("threshold"))
                    ]
                else:
                    named = [candidate for candidate in named if str(self._item_path(candidate)) == path]
                named.sort(key=lambda candidate: str(self._item_path(candidate)) != path)
                match = named[0] if named else None
                item_id = str(match.item_id) if match is not None else ""
                if not item_id and name and own_layers:
                    # The map is gone: the composite holds it as a layer.
                    item_id, layer = str(item.item_id), index
                elif not item_id and name:
                    gone.append(path or name)
            ids.append(item_id)
            layers.append(layer)
        self.set_palette(str(record.get("palette", "rgb")))
        self.set_mode(str(record.get("mode", "rgb")))
        self.set_channels(ids, layers)
        notes = []
        if gone:
            notes.append("Not found in the experiment: " + ", ".join(gone) + ".")
        if changed:
            notes.append("Changed since the class map was saved: " + ", ".join(changed) + ".")
        if CLASS_METADATA_KEY in attrs and not gone and not changed and any(ids):
            # Which map a pixel without a class had no value in, it does not say.
            maps = [self._item_for(one).stack.along(stack).data[layer] for one, layer in zip(ids, layers) if one]
            if np.any(np.isfinite(maps).all(axis=0) & ~np.isfinite(np.asarray(stack.data[0]))):
                notes.append("Pixels that had no value when the class map was saved have one now: one of its maps was changed.")
        if notes:
            self._gone_note = " ".join(notes)
        for index, entry in enumerate(channels[:CHANNELS]):
            if not isinstance(entry, dict):
                continue
            try:
                low, high = (float(value) for value in entry.get("levels", ()))
                self.set_levels(index, low, high)
            except (TypeError, ValueError):
                pass
            try:
                self.rows[index].gamma.setValue(float(entry.get("gamma", 1.0)))
            except (TypeError, ValueError):
                pass
            method = str(entry.get("threshold_method", "otsu"))
            if method in METHODS:
                try:
                    self.set_threshold(index, float(entry.get("threshold")), method)
                except (TypeError, ValueError):
                    pass
        self.refresh()
        return True
