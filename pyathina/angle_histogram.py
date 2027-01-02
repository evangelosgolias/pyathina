"""Angle histogram: how many pixels of an angle map point each way.

A rose plot, one wedge per angular bin, that follows the active image
window: its layer, its ROI, its colormap and levels. Angles count
anticlockwise from the right, as on the color wheel, and each wedge has the
color its angle has on the image (on the image's color wheel, if it has one).
The rose shows the angles of the map as they are: a wheel's Colorwheel
rotation does not turn it. A series puts one rose per layer, or per dataset,
side by side on one scale.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, gcd, sqrt
from pathlib import Path
import re
from typing import Any

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsItem,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.analysis import (
    ANALYSIS_METADATA_KEY,
    analysis_metadata,
    area_mask,
    mask_pixel_bounds,
    rectangular_roi_metadata,
)
from pyathina.color_wheel import lut_colors, wheel_values
from pyathina.direction_maps import calculation_of, is_direction_map, is_map_of, maps_lie_alike, partner_of
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.export_dialogs import save_csv
from pyathina.image_operations import DEGREE_UNITS, IMAGE_OPERATIONS_METADATA_KEY, RADIAN_UNITS
from pyathina.settings import app_settings
from pyathina.stxm import layers_apart
from pyathina.theme import apply_plot_theme, set_label_role, tokens
from pyathina.dataset_drops import accept_dataset_drops
from pyathina.plain_text import html_text, plain_label
from pyathina.ui_features import RefreshingComboBox, say_in_window, set_spin_box_width, wrap_without_widening
from pyathina.window_titles import OwnTitle
from pyathina.qt_signals import signals_blocked

PERIODS = (360, 180, 90)
DEFAULT_BIN_WIDTH = 5.0
DEGREE_LABELS = tuple(f"{angle}°" for angle in range(0, 360, 45))
_SETTINGS_PREFIX = "angle_histogram"
_LIMIT = 1.45  # view half-width: the rose has radius 1, labels sit at 1.2
# The map of an XMLD fit (Fit XMLD Map) that says where noise alone makes the wave.
SIGNIFICANCE = "XMLD significance"


@dataclass(frozen=True)
class AngleHistogram:
    """Pixels per angular bin over one period, in degrees from 0."""

    counts: np.ndarray
    period: int
    # The lowest and the highest angle counted, in degrees as the map has them.
    lowest: float = float("nan")
    highest: float = float("nan")

    @property
    def bins(self) -> int:
        return int(len(self.counts))

    @property
    def bin_width(self) -> float:
        return float(self.period) / self.bins

    @property
    def centers(self) -> np.ndarray:
        return (np.arange(self.bins) + 0.5) * self.bin_width

    @property
    def total(self) -> int:
        return int(np.sum(self.counts))

    @property
    def percent(self) -> np.ndarray:
        total = self.total
        if not total:
            return np.zeros(self.bins, dtype=np.float64)
        return np.asarray(self.counts, dtype=np.float64) * (100.0 / total)

    def values(self, radius: str) -> np.ndarray:
        """Wedge values: ``"percent"`` of the pixels counted, or ``"pixels"``."""
        if radius == "pixels":
            return np.asarray(self.counts, dtype=np.float64)
        return self.percent


def fit_of(stack) -> str:
    """The id of the XMLD fit whose map ``stack`` is, unchanged since, or ""."""
    records = stack.data_array.attrs.get(IMAGE_OPERATIONS_METADATA_KEY)
    last = records[-1] if isinstance(records, (list, tuple)) and records else None
    return str(last.get("fit_id") or "") if isinstance(last, dict) and last.get("operation") == "xmld_map_fit" else ""


def bins_round(period: int, bin_width: float) -> int:
    """How many bins of about ``bin_width`` degrees one ``period`` has."""
    return max(1, int(round(period / bin_width)))


def count_angles(
    angles,
    *,
    period: int = 180,
    bin_width: float = DEFAULT_BIN_WIDTH,
    unit: str = "degrees",
    mask=None,
) -> AngleHistogram:
    """Count the finite values of an angle map (inside ``mask``, if given)
    in bins of about ``bin_width`` degrees over one ``period``. Angles a
    period apart count in the same bin: with 180°, θ and θ + 180°."""
    period = int(period)
    if period not in PERIODS:
        raise ValueError("The symmetry must be 360°, 180° or 90°.")
    width = float(bin_width)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("The bin width must be above 0°.")
    bins = bins_round(period, width)
    given = np.asarray(angles)
    values = given.astype(np.float64)
    selected = np.isfinite(values)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError("The mask must have the image's size.")
        selected &= mask
    values = values[selected]
    # A little below a border is on it: 45° in radians is no round number, nor
    # is what single precision makes of it, and -172.8° comes out as
    # 7.199999999999989°. (One axis filled two wedges.)
    single = given.dtype.kind == "f" and given.dtype.itemsize <= 4
    rounding = 720.0 * float(np.finfo(np.float32 if single else np.float64).eps)
    if str(unit).casefold() in {"radians", "radian", "rad"}:
        values = np.degrees(values)
    folded = np.mod(values, float(period))
    index = np.minimum((folded * (bins / period)).astype(np.int64), bins - 1)
    index = np.where((index + 1) * (period / bins) - folded <= rounding, (index + 1) % bins, index)
    counts = np.bincount(index, minlength=bins).astype(np.int64)
    if not values.size:
        return AngleHistogram(counts=counts, period=period)
    return AngleHistogram(counts, period, lowest=float(values.min()), highest=float(values.max()))


def guess_angle_unit(values, units: str = "") -> str:
    """``"radians"`` or ``"degrees"`` for an angle map: from its units, else
    from its values (radians when they all lie within ±2π and spread over
    more than half a radian). Those of a stack are read layer by layer, to the
    first that no angle in radians has: a long one takes no time and memory."""
    text = str(units or "").strip().casefold()
    if text in {"rad", "radian", "radians"}:
        return "radians"
    if text in {"deg", "degree", "degrees", "°"}:
        return "degrees"
    # 2π stored as float32 is 6.2831855, above 2π in float64: a map of
    # atan2 + π with one pixel at 2π was read as degrees.
    turn = 2.0 * np.pi * (1.0 + 1e-6)
    values = np.asarray(values)
    low, high = np.inf, -np.inf
    for layer in values.reshape(-1, *values.shape[-2:]) if values.ndim > 2 and values.size else [values]:
        finite = np.asarray(layer, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            low, high = min(low, float(finite.min())), max(high, float(finite.max()))
        if low < -turn or high > turn:
            return "degrees"
    return "radians" if high - low > 0.5 else "degrees"


def one_degree(levels, units: str = "") -> float:
    """One degree in the unit of a map's values, for its color wheel: on a map
    in radians every direction had the color of an end. Without a unit from the
    ``levels``: a wheel needs those of a map in degrees to span many of them."""
    unit = str(units or "").strip().casefold()
    if unit in {"mrad", "milliradian", "milliradians"}:
        return 1000.0 * np.pi / 180.0
    return np.pi / 180.0 if guess_angle_unit(levels, unit) == "radians" else 1.0


def map_values(
    directions, lowest: float, highest: float, period: int = 180, *, axes: bool = True
) -> np.ndarray:
    """The value that a map of angles from ``lowest`` to ``highest`` has for
    each direction (all in degrees): the direction itself, give or take whole
    turns, else its other end, 180° on, as on a map of axes (-90…90 has -30
    for 150°); counted with a ``period`` of 90°, also a quarter turn on. Of a
    direction that the map does not have, the nearest value. A map of
    directions (``axes`` False) has no other end: 180° on is the opposite."""
    directions = np.asarray(directions, dtype=np.float64)
    if not axes and period == 360:
        ends = (0.0,)
    else:
        ends = (0.0, 180.0, 90.0, 270.0) if period == 90 else (0.0, 180.0)
    values = np.stack([lowest + np.mod(directions + end - lowest, 360.0) for end in ends])
    values = np.concatenate([values, values - 360.0])
    beside = np.maximum(np.maximum(lowest - values, values - highest), 0.0)
    nearest = np.take_along_axis(values, np.argmin(beside, axis=0)[np.newaxis], axis=0)[0]
    return np.clip(nearest, lowest, highest)


def direction_colors(
    directions,
    color_source,
    *,
    unit: str = "degrees",
    wheel_range: tuple[float, float] | None = None,
    value_range: tuple[float, float] | None = None,
    period: int = 180,
    axes: bool = True,
) -> np.ndarray:
    """RGB (uint8) of directions (degrees, anticlockwise from the right) as
    the image shows them. A direction takes the color of the value it
    stands for: on the image's color wheel (``wheel_range``, in degrees),
    else in the map, whose values go from the lowest to the highest of
    ``value_range`` (degrees; without it, those of the image's levels).
    ``axes``: as for map_values."""
    directions = np.asarray(directions, dtype=np.float64)
    radians = str(unit).casefold().startswith("rad")
    if color_source is None:
        return lut_colors(None, np.mod(directions, 360.0))
    if wheel_range is not None:
        values = wheel_values(directions, *(float(value) for value in wheel_range))
    else:
        # Not folded by the span of the levels: µ ± 3σ is no period.
        if value_range is None:
            value_range = color_source.getLevels()
            value_range = np.degrees(value_range) if radians else value_range
        values = map_values(directions, *(float(value) for value in value_range), period, axes=axes)
    if radians:
        values = np.radians(values)
    return lut_colors(color_source, values)


# ------------------------------------------------------------ crystal labels

def parse_direction(text: str) -> tuple[int, ...]:
    """Miller indices from text such as ``[1-10]``, ``[-1 1 0]`` or ``110``."""
    body = str(text).strip().strip("[]<>()").strip()
    if not body:
        raise ValueError("Enter a direction, such as [100].")
    try:
        if re.search(r"[\s,]", body):
            indices = tuple(int(part) for part in re.split(r"[\s,]+", body) if part)
        elif re.fullmatch(r"(-?\d)+", body):
            indices = tuple(int(part) for part in re.findall(r"-?\d", body))
        else:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"{text!r} is not a direction. Write it as [1-10] or [1 -1 0]."
        ) from None
    if not 2 <= len(indices) <= 4:
        raise ValueError(f"{text!r} needs two to four indices.")
    if not any(indices):
        raise ValueError("A direction can't be all zeros.")
    return indices


def _reduced(vector: tuple[int, ...]) -> tuple[int, ...]:
    divisor = 0
    for value in vector:
        divisor = gcd(divisor, abs(value))
    return tuple(value // divisor for value in vector) if divisor else vector


def direction_html(indices: tuple[int, ...]) -> str:
    """``[1̄10]`` as rich text: a negative index has a bar over it."""
    separator = " " if any(abs(value) > 9 for value in indices) else ""
    parts = [
        f'<span style="text-decoration: overline">{abs(value)}</span>'
        if value < 0
        else str(value)
        for value in indices
    ]
    return "[" + separator.join(parts) + "]"


def crystal_direction_labels(first: str, second: str) -> list[str]:
    """Rich-text labels for 0°, 45°, …, 315°: ``first`` at 0° and ``second``
    at 90°. The diagonals are the directions between them when the two are
    perpendicular and equally long (as [100] and [010] are), else blank."""
    a, b = parse_direction(first), parse_direction(second)
    if len(a) != len(b):
        raise ValueError("Both directions need the same number of indices.")

    def plus(u, v):
        return tuple(x + y for x, y in zip(u, v))

    def minus(u):
        return tuple(-x for x in u)

    labels: list[tuple[int, ...] | None] = [a, None, b, None, minus(a), None, minus(b), None]
    if sum(x * x for x in a) == sum(x * x for x in b) and not sum(
        x * y for x, y in zip(a, b)
    ):
        labels[1] = _reduced(plus(a, b))
        labels[3] = _reduced(plus(b, minus(a)))
        labels[5] = _reduced(minus(plus(a, b)))
        labels[7] = _reduced(plus(a, minus(b)))
    return [direction_html(label) if label is not None else "" for label in labels]


# ---------------------------------------------------------------- drawing

def _wedge_path(start_degrees: float, width_degrees: float, radius: float) -> QPainterPath:
    steps = max(2, int(ceil(width_degrees / 2.0)))
    angles = np.radians(np.linspace(start_degrees, start_degrees + width_degrees, steps + 1))
    polygon = QPolygonF([QPointF(0.0, 0.0)])
    for angle in angles:
        polygon.append(QPointF(radius * np.cos(angle), radius * np.sin(angle)))
    path = QPainterPath()
    path.addPolygon(polygon)
    path.closeSubpath()
    return path


class _RoseItem(QGraphicsItem):
    """The wedges, spokes and rings of a rose, painted in one item (view
    coordinates: the rose has radius 1, y up)."""

    def __init__(self) -> None:
        super().__init__()
        self._wedges: list[tuple[QPainterPath, QColor]] = []
        self._rings: list[float] = []
        self._guide = QColor("#9aa1aa")
        self._gap: QColor | None = None

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(-1.05, -1.05, 2.1, 2.1)

    def set_content(self, wedges, rings, *, guide: QColor, gap: QColor | None) -> None:
        self._wedges = list(wedges)
        self._rings = list(rings)
        self._guide = QColor(guide)
        self._gap = QColor(gap) if gap is not None else None
        self.update()

    def paint(self, painter, _option, _widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        faint = QColor(self._guide)
        faint.setAlphaF(0.45)
        guide_pen = QPen(faint)
        guide_pen.setCosmetic(True)
        guide_pen.setWidthF(0.8)
        painter.setPen(guide_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for angle in np.radians(np.arange(0, 360, 45)):
            painter.drawLine(QPointF(0.0, 0.0), QPointF(np.cos(angle), np.sin(angle)))
        for radius in self._rings[:-1]:
            painter.drawEllipse(QPointF(0.0, 0.0), radius, radius)
        if self._gap is not None:
            gap_pen = QPen(self._gap)
            gap_pen.setCosmetic(True)
            gap_pen.setWidthF(0.7)
            painter.setPen(gap_pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        for path, color in self._wedges:
            painter.setBrush(color)
            painter.drawPath(path)
        outline = QPen(self._guide)
        outline.setCosmetic(True)
        outline.setWidthF(1.0)
        painter.setPen(outline)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._rings:
            painter.drawEllipse(QPointF(0.0, 0.0), self._rings[-1], self._rings[-1])


def _format_value(value: float, radius: str) -> str:
    if radius == "pixels":
        return f"{int(round(value)):,}"
    return f"{value:.3g}%"


class RoseCanvas:
    """Draws an angle histogram as a rose in a pyqtgraph PlotItem."""

    def __init__(self, plot: pg.PlotItem) -> None:
        self.plot = plot
        plot.setAspectLocked(True)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.setMouseEnabled(x=False, y=False)
        plot.setMenuEnabled(False)
        plot.hideButtons()
        plot.vb.disableAutoRange()
        plot.vb.setRange(xRange=(-_LIMIT, _LIMIT), yRange=(-_LIMIT, _LIMIT), padding=0)
        self.rose = _RoseItem()
        plot.addItem(self.rose)
        self._texts: list[pg.TextItem] = []

    def _text(self, html: str, x: float, y: float, anchor, *, fill=None) -> None:
        item = pg.TextItem(html=html, anchor=anchor, fill=fill)
        item.setPos(x, y)
        item.setZValue(10)
        self.plot.addItem(item)
        self._texts.append(item)

    def draw(
        self,
        histogram: AngleHistogram | None,
        colors: np.ndarray | None = None,
        *,
        radius: str = "percent",
        area_true: bool = False,
        labels=DEGREE_LABELS,
        scale: float | None = None,
        caption: str = "",
        message: str = "",
    ) -> None:
        """Draw ``histogram`` (None: guides only). ``colors`` holds the RGB
        of each wedge around the full circle; ``scale`` is the value at the
        outer ring (default: the largest)."""
        for item in self._texts:
            self.plot.removeItem(item)
        self._texts = []
        theme = tokens()
        foreground, muted = theme.plot_fg, theme.muted
        wedges = []
        rings = [1.0]
        if histogram is not None and histogram.total:
            values = histogram.values(radius)
            top = float(scale) if scale else float(np.max(values))
            if top > 0.0:
                repeats = 360 // histogram.period
                width = histogram.bin_width
                for index in range(histogram.bins * repeats):
                    fraction = min(1.0, float(values[index % histogram.bins]) / top)
                    if fraction <= 0.0:
                        continue
                    length = sqrt(fraction) if area_true else fraction
                    if colors is not None:
                        red, green, blue = (int(c) for c in colors[index][:3])
                        color = QColor(red, green, blue)
                    else:
                        color = QColor(theme.accent)
                    wedges.append((_wedge_path(index * width, width, length), color))
                half = sqrt(0.5) if area_true else 0.5
                rings = [half, 1.0]
                background = QColor(theme.plot_bg)
                background.setAlpha(190)
                for ring, value in ((half, top / 2.0), (1.0, top)):
                    angle = np.radians(67.5)
                    self._text(
                        f'<span style="color:{muted}">{_format_value(value, radius)}</span>',
                        ring * np.cos(angle),
                        ring * np.sin(angle),
                        (0.0, 1.0),
                        fill=pg.mkBrush(background),
                    )
        gap = QColor(theme.plot_bg) if histogram is not None and histogram.bin_width >= 3.0 else None
        self.rose.set_content(wedges, rings, guide=QColor(muted), gap=gap)
        for index, label in enumerate(labels):
            if not label:
                continue
            angle = np.radians(45.0 * index)
            self._text(
                f'<span style="color:{foreground}">{label}</span>',
                1.2 * np.cos(angle),
                1.2 * np.sin(angle),
                (0.5, 0.5),
            )
        if caption:
            self._text(
                f'<span style="color:{foreground}">{html_text(caption)}</span>',
                -_LIMIT + 0.04,
                -_LIMIT + 0.04,
                (0.0, 1.0),
            )
        if message:
            self._text(f'<span style="color:{muted}">{message}</span>', 0.0, 0.0, (0.5, 0.5))


# ----------------------------------------------------------------- windows

def area_selection(viewer) -> dict | None:
    """The image's visible area selection (rectangle, ellipse or polygon),
    or None: a line or a point is no area to count in."""
    geometry = viewer.selection_geometry()
    kind = (geometry or {}).get("type")
    polygon = getattr(viewer, "polygon_roi", None)
    visible = {
        "rectangle": viewer.roi.isVisible(),
        "circle": viewer.ellipse_roi.isVisible(),
        "ellipse": viewer.ellipse_roi.isVisible(),
        "polygon": polygon is not None and polygon.isVisible(),
    }
    return geometry if visible.get(kind, False) else None


def area_record(item, geometry: dict) -> dict:
    """An area of ``item`` as saved analyses keep it (as a saved
    z-profile does): a rectangle with its physical and pixel bounds, other
    shapes as drawn, in physical coordinates, with the axis units."""
    stack = item.stack
    if geometry.get("type") == "rectangle":
        bounds = tuple(float(value) for value in geometry["bounds"])
        # The pixels counted: every pixel the rectangle touches (area_mask).
        pixels = mask_pixel_bounds(area_mask(geometry, stack.x_coords, stack.y_coords))
        return rectangular_roi_metadata(
            item, bounds, pixels or stack.physical_roi_to_pixel(bounds)
        )
    return {
        **geometry,
        "coordinate_space": "physical",
        "axis_units": {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
    }


def _layer_label(stack, index: int) -> str:
    """A layer's z value and unit (``1.6 nm``), or its number."""
    units = str(stack.axis_units("z") or "").strip()
    if units in {"", "index"}:
        return f"layer {index}"
    return f"{stack.z_value(index):.6g} {units}"


def _write_csv(path: Path, entries: list[tuple[str, AngleHistogram]]) -> None:
    first = entries[0][1]
    header = ["angle_deg"]
    for name, _ in entries:
        prefix = f"{name} " if len(entries) > 1 else ""
        header += [f"{prefix}count", f"{prefix}percent"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, center in enumerate(first.centers):
            row = [f"{center:.6g}"]
            for _, histogram in entries:
                row += [int(histogram.counts[index]), f"{histogram.percent[index]:.6g}"]
            writer.writerow(row)


class AngleHistogramWindow(OwnTitle, QMainWindow):
    """Pixels per angle of the active image window, as a rose plot that
    follows its layer, ROI, colormap and levels."""

    def __init__(
        self,
        parent=None,
        *,
        item_for: Callable[[str], Any],
        image_items: Callable[[], list],
        selected_items: Callable[[], list],
        save_profile: Callable[[xr.DataArray, str], Any],
        item_path: Callable[[Any], str] | None = None,
        list_names: Callable[[list], list[str]] | None = None,
        layer_shown: Callable[[Any], int] = lambda _item: 0,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Angle histogram")
        self._layer_shown = layer_shown
        self._item_for = item_for
        self._item_path = item_path
        self._list_names = list_names or (lambda items: [str(item.name) for item in items])
        self._image_items = image_items
        self._selected_items = selected_items
        self._save_profile = save_profile
        self._target = None
        self._counts_directions = False  # the active image is a map of directions
        self._connections: list[tuple[Any, Callable]] = []
        self.histogram: AngleHistogram | None = None
        self._pixel_note = ""
        # Of Only where, while a significance is chosen: the number before.
        self._threshold_before: float | None = None
        # The significance was chosen as that of the fit in front: with another
        # fit in front, or in a series, it is that one's (by the first fit's
        # another series showed the angles of noise), and after a look at the
        # map itself it is chosen again.
        self._own_significance = False
        # The map chosen under Only where. It stays the choice while the image
        # in front cannot take it, as that very map.
        self._only_chosen = ""
        self._units_read: str | None = None  # the units Angles in was set from
        self.series_windows: list[AngleSeriesWindow] = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self.refresh)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self.lbl_target = plain_label()
        self.lbl_target.setWordWrap(True)
        layout.addWidget(self.lbl_target)

        form = QFormLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        self.cmb_pixels = QComboBox()
        self.cmb_pixels.addItem("Whole image", "all")
        self.cmb_pixels.addItem("Inside the ROI", "roi")
        form.addRow("Pixels", self.cmb_pixels)

        self.cmb_only = RefreshingComboBox(self._fill_only_where)
        accept_dataset_drops(self.cmb_only)
        # Long dataset names never widen the window.
        self.cmb_only.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_only.setMinimumContentsLength(4)  # it stretches to the row
        self.cmb_only.addItem("All pixels", "")
        self.cmb_only.setToolTip(
            "Count only pixels where another map (an amplitude, say) is at "
            "least the value given: angles in weak pixels are mostly noise. "
            "4D datasets are not listed: extract the chunk first."
        )
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(-1e12, 1e12)
        self.spin_threshold.setDecimals(4)
        self.spin_threshold.setSingleStep(0.01)
        self.spin_threshold.setKeyboardTracking(False)
        only_row = QHBoxLayout()
        only_row.addWidget(self.cmb_only, stretch=1)
        only_row.addWidget(QLabel("≥"))
        only_row.addWidget(self.spin_threshold)
        form.addRow("Only where", only_row)

        self.cmb_unit = QComboBox()
        self.cmb_unit.addItem("Degrees", "degrees")
        self.cmb_unit.addItem("Radians", "radians")
        form.addRow("Angles in", self.cmb_unit)

        self.spin_bin = QDoubleSpinBox()
        self.spin_bin.setRange(1.0, 30.0)
        self.spin_bin.setDecimals(1)
        self.spin_bin.setSingleStep(1.0)
        self.spin_bin.setSuffix("°")
        self.spin_bin.setKeyboardTracking(False)
        self.cmb_period = QComboBox()
        for period in PERIODS:
            self.cmb_period.addItem(f"{period}°", period)
        self.cmb_period.setToolTip(
            "360°: every direction apart. 180°: θ and θ + 180° count as one "
            "axis. 90°: fourfold."
        )
        bin_row = QHBoxLayout()
        bin_row.addWidget(self.spin_bin)
        bin_row.addSpacing(10)
        bin_row.addWidget(QLabel("Symmetry"))
        bin_row.addWidget(self.cmb_period)
        bin_row.addStretch()
        form.addRow("Bin width", bin_row)

        self.cmb_radius = QComboBox()
        self.cmb_radius.addItem("% of pixels", "percent")
        self.cmb_radius.addItem("Pixels", "pixels")
        self.chk_area = QCheckBox("Area-true")
        self.chk_area.setToolTip(
            "Wedge area, not length, in proportion to the pixels: lengths "
            "grow as the square root."
        )
        radius_row = QHBoxLayout()
        radius_row.addWidget(self.cmb_radius)
        radius_row.addWidget(self.chk_area)
        radius_row.addStretch()
        form.addRow("Wedge length", radius_row)

        self.cmb_labels = QComboBox()
        self.cmb_labels.addItem("Degrees", "degrees")
        self.cmb_labels.addItem("Crystal directions", "crystal")
        self.edit_first = QLineEdit()
        self.edit_second = QLineEdit()
        for edit in (self.edit_first, self.edit_second):
            edit.setMaximumWidth(70)
            edit.setToolTip("A direction such as [100] or [1-10]; -1 is drawn as 1̄.")
        self.lbl_first = QLabel("0°")
        self.lbl_second = QLabel("90°")
        labels_row = QHBoxLayout()
        labels_row.addWidget(self.cmb_labels)
        for widget in (self.lbl_first, self.edit_first, self.lbl_second, self.edit_second):
            labels_row.addWidget(widget)
        labels_row.addStretch()
        form.addRow("Labels", labels_row)
        layout.addLayout(form)

        self.plot_widget = pg.PlotWidget()
        apply_plot_theme(self.plot_widget)
        add_corner_copy_button(self.plot_widget)
        self.plot_widget.setMinimumSize(300, 300)
        self.canvas = RoseCanvas(self.plot_widget.getPlotItem())
        layout.addWidget(self.plot_widget, stretch=1)
        self.lbl_count = QLabel()
        self.lbl_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_count)
        self.lbl_error = plain_label()
        self.lbl_error.setWordWrap(True)
        set_label_role(self.lbl_error, "warning")
        self.lbl_error.hide()
        layout.addWidget(self.lbl_error)
        for label in (self.lbl_target, self.lbl_count, self.lbl_error):
            wrap_without_widening(label)  # the tooltip has the whole line

        buttons = QHBoxLayout()
        self.btn_series = QPushButton("Series")
        series_menu = QMenu(self.btn_series)
        self.act_series_layers = series_menu.addAction("One rose per layer")
        self.act_series_layers.triggered.connect(
            lambda _checked=False: self.show_layer_series()
        )
        self.act_series_datasets = series_menu.addAction(
            "One rose per selected dataset"
        )
        self.act_series_datasets.triggered.connect(
            lambda _checked=False: self.show_dataset_series()
        )
        self.btn_series.setMenu(series_menu)
        self.btn_save_data = QPushButton("Save data…")
        self.btn_save_profile = QPushButton("Save as profile")
        for button in (self.btn_series, self.btn_save_data, self.btn_save_profile):
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.setCentralWidget(central)

        self._restore_settings()
        self.cmb_only.currentIndexChanged.connect(self._only_where_chosen)
        self.cmb_only.activated.connect(self._only_where_picked)  # All pixels, where it is shown already
        for combo in (self.cmb_pixels, self.cmb_only, self.cmb_unit, self.cmb_period,
                      self.cmb_radius, self.cmb_labels):
            combo.currentIndexChanged.connect(self._options_changed)
        for spin in (self.spin_threshold, self.spin_bin):
            spin.valueChanged.connect(self._options_changed)
        self.spin_bin.editingFinished.connect(self._snap_bin_width)
        self.cmb_period.currentIndexChanged.connect(self._snap_bin_width)
        self.chk_area.toggled.connect(self._options_changed)
        for edit in (self.edit_first, self.edit_second):
            edit.editingFinished.connect(self._options_changed)
        self.btn_save_data.clicked.connect(self.save_data)
        self.btn_save_profile.clicked.connect(self.save_as_profile)
        self._update_option_visibility()
        self.resize(400, 640)
        self.refresh()

    # ------------------------------------------------------------ settings
    def _restore_settings(self) -> None:
        settings = app_settings()
        key = _SETTINGS_PREFIX
        try:
            bin_width = float(settings.value(f"{key}/bin_width", DEFAULT_BIN_WIDTH))
        except (TypeError, ValueError):
            bin_width = DEFAULT_BIN_WIDTH
        self.spin_bin.setValue(bin_width)
        self._select(self.cmb_period, settings.value(f"{key}/period", 180), int)
        self._snap_bin_width()
        self._select(self.cmb_radius, settings.value(f"{key}/radius", "percent"), str)
        self.chk_area.setChecked(settings.value(f"{key}/area_true", False, type=bool))
        self._select(self.cmb_labels, settings.value(f"{key}/labels", "degrees"), str)
        self.edit_first.setText(str(settings.value(f"{key}/first", "[100]")))
        self.edit_second.setText(str(settings.value(f"{key}/second", "[010]")))

    @staticmethod
    def _select(combo: QComboBox, value, kind) -> None:
        try:
            index = combo.findData(kind(value))
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            combo.setCurrentIndex(index)

    def _store_settings(self) -> None:
        settings = app_settings()
        key = _SETTINGS_PREFIX
        settings.setValue(f"{key}/bin_width", float(self.spin_bin.value()))
        if not self._counts_directions:  # there it is the map's, not a choice for the next one
            settings.setValue(f"{key}/period", int(self.cmb_period.currentData()))
        settings.setValue(f"{key}/radius", str(self.cmb_radius.currentData()))
        settings.setValue(f"{key}/area_true", bool(self.chk_area.isChecked()))
        settings.setValue(f"{key}/labels", str(self.cmb_labels.currentData()))
        settings.setValue(f"{key}/first", self.edit_first.text().strip())
        settings.setValue(f"{key}/second", self.edit_second.text().strip())

    def _keep_only_where(self, *_args) -> None:
        self._only_chosen = str(self.cmb_only.currentData() or "")

    def _only_where_picked(self, *_args) -> None:
        """By hand, also the entry that is shown already: All pixels, picked
        while the chosen map is in front, ends the fit's own significance too."""
        if self.cmb_only.currentData():
            self._keep_only_where()
        else:
            self._only_where_chosen()

    def _only_where_chosen(self, *_args) -> None:
        """The significance of an XMLD fit starts at 99 % (0 keeps every
        pixel); the next map has the number again that was there before."""
        self._keep_only_where()
        item = self._item_for(self._only_chosen)
        chosen = item is not None and item.stack is not None and is_map_of(item.stack, SIGNIFICANCE)
        window = self.target
        self._own_significance = (
            chosen and window is not None and calculation_of(item.stack) == calculation_of(window.stack)
        )
        with signals_blocked(self.spin_threshold):
            if chosen:
                if self._threshold_before is None:
                    self._threshold_before = self.spin_threshold.value()
                self.spin_threshold.setValue(99.0)
            elif self._threshold_before is not None:
                self.spin_threshold.setValue(self._threshold_before)
                self._threshold_before = None

    def _options_changed(self, *_args) -> None:
        self._update_option_visibility()
        self._store_settings()
        self.schedule_refresh()

    def _update_option_visibility(self) -> None:
        crystal = self.cmb_labels.currentData() == "crystal"
        for widget in (self.lbl_first, self.edit_first, self.lbl_second, self.edit_second):
            widget.setVisible(crystal)
        self.spin_threshold.setEnabled(bool(self.cmb_only.currentData()))
        self._fit_threshold_decimals()
        # As wide as its number: the names of the maps need the room.
        number = self.spin_threshold.fontMetrics().horizontalAdvance(self.spin_threshold.text())
        set_spin_box_width(self.spin_threshold, max(110, number + 30))

    def _fit_threshold_decimals(self) -> None:
        """Decimals that show a millionth of the Only where map's range (four
        turned a threshold of 5e-6 into 0). Never fewer: they would round a
        threshold typed already."""
        item = self._item_for(str(self.cmb_only.currentData() or ""))
        if item is None or item.stack is None or complex_data.is_complex(item.stack.data):
            return
        values = np.asarray(item.stack.data)
        with np.errstate(invalid="ignore"):
            low, high = np.fmin.reduce(values, axis=None), np.fmax.reduce(values, axis=None)
            if np.isinf(low) or np.isinf(high):  # an infinite value never counts
                values = np.where(np.isfinite(values), values, np.nan)
                low, high = np.fmin.reduce(values, axis=None), np.fmax.reduce(values, axis=None)
        span = float(high) - float(low) or abs(float(high))
        if not np.isfinite(span) or span <= 0.0:
            return
        step = 10.0 ** np.floor(np.log10(span / 100.0))
        decimals = min(4 - int(np.floor(np.log10(step))), 15)
        self.spin_threshold.setSingleStep(float(step))
        if decimals > self.spin_threshold.decimals():
            self.spin_threshold.blockSignals(True)
            self.spin_threshold.setDecimals(decimals)
            self.spin_threshold.blockSignals(False)

    # -------------------------------------------------------------- target
    @property
    def target(self):
        """The image window followed, or None."""
        window = self._target
        if window is None:
            return None
        try:
            window.isVisible()
        except RuntimeError:  # its window was deleted
            self._target = None
            self._connections = []
            return None
        return window

    def set_target(self, window) -> None:
        """Follow ``window`` (an image window), or nothing."""
        if window is self._target:
            self.schedule_refresh()
            return
        self._disconnect()
        self._target = window
        if window is not None:
            viewer = window.viewer
            self._connect(viewer.image_item.sigImageChanged, self.schedule_refresh)
            self._connect(viewer.signals.roi_changed, self.schedule_refresh)
            self._connect(viewer.hist.sigLevelsChanged, self.schedule_refresh)
            self._connect(viewer.hist.sigLookupTableChanged, self.schedule_refresh)
            self._connect(window.frame_changed, self.schedule_refresh)
            self._connect(viewer.drawing_layer.changed, self.schedule_refresh)
            self._connect(window.windowTitleChanged, self.schedule_refresh)  # renamed
            self._guess_unit()
        self._fill_only_where()
        self.schedule_refresh()

    def forget(self, window) -> None:
        """``window`` is closing: stop following it."""
        if window is self._target:
            self.set_target(None)

    def _connect(self, signal, slot) -> None:
        signal.connect(slot)
        self._connections.append((signal, slot))

    def _disconnect(self) -> None:
        for signal, slot in self._connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._connections = []

    def _target_item(self):
        window = self.target
        return self._item_for(str(window.item_id)) if window is not None else None

    @staticmethod
    def _units_of(item) -> str:
        return "" if item is None or item.stack is None else str(item.stack.data_array.attrs.get("units", "") or "")

    def _guess_unit(self) -> None:
        window = self.target
        item = self._target_item()
        if window is None or window.viewer.current_image is None:
            return
        units = self._units_read = self._units_of(item)
        unit = guess_angle_unit(window.viewer.current_image, units)
        with signals_blocked(self.cmb_unit):
            self.cmb_unit.setCurrentIndex(self.cmb_unit.findData(unit))

    def _follow_directions(self) -> None:
        """A map of directions is counted over 360°: with 180° opposite
        directions were added up. The next map of axes gets the symmetry back
        that was chosen for those."""
        item = self._target_item()
        directions = item is not None and item.stack is not None and is_direction_map(item.stack)
        if directions == self._counts_directions:
            return
        self._counts_directions = directions
        with signals_blocked(self.cmb_period, self.spin_bin):
            if directions:
                self._select(self.cmb_period, 360, int)
            else:
                self.cmb_period.setCurrentIndex(self.cmb_period.findData(180))
                self._select(self.cmb_period, app_settings().value(f"{_SETTINGS_PREFIX}/period", 180), int)
            self._snap_bin_width()

    def _snap_bin_width(self, *_args) -> None:
        """Show the bin width that is used, as the Domain Polar Plot does: a
        whole number of bins goes round (90° in bins of 20°: 22.5°)."""
        self.spin_bin.setValue(self.period / bins_round(self.period, self.spin_bin.value()))

    def _significance_for(self, item) -> tuple[object | None, str]:
        """The significance that picks the pixels of ``item``, a map of an XMLD
        fit, and "": the one chosen while it is of that fit, else the one that
        belongs to ``item``; or None and why there is none."""
        chosen = self._item_for(self._only_chosen)
        fits = (
            chosen is not None and chosen.stack is not None and chosen.stack.shape2d == item.stack.shape2d
            and calculation_of(chosen.stack) == calculation_of(item.stack)
        )
        if fits and maps_lie_alike(item.stack, chosen.stack) is not False:
            return chosen, ""
        found, why = partner_of(item, SIGNIFICANCE, self._image_items())
        return (chosen, "") if found is None and fits else (found, why)  # (that it lies turned is said)

    def _takes_own_significance(self, item) -> bool:
        """Whether ``item`` is counted by the significance of its own fit."""
        return (
            self._own_significance and item is not None and item.stack is not None
            and item.item_id != self._only_chosen and bool(calculation_of(item.stack))
        )

    def _only_where_id(self) -> str | None:
        """The dataset to choose for the image in front; None for none."""
        target = self._target_item()
        if not self._takes_own_significance(target):
            return self._only_chosen
        found = self._significance_for(target)[0]
        return None if found is None else found.item_id

    def _fill_only_where(self) -> None:
        """The maps that can pick pixels: same size as the image, one layer
        or as many layers as it has."""
        window = self.target
        current = self._only_where_id()
        candidates = []
        if window is not None and window.viewer.current_image is not None:
            shape = tuple(window.viewer.current_image.shape)
            layers = window.stack.n_images
            for item in self._image_items():
                stack = item.stack
                if (
                    stack is None
                    or item.item_id == window.item_id
                    or item.is_4d
                    or tuple(stack.shape2d) != shape
                    or stack.n_images not in {1, layers}
                ):
                    continue
                candidates.append(item)
        # The other maps of this map's XMLD fit first, by what they are: their
        # names begin alike, and only the end tells them apart.
        fit = fit_of(window.stack) if candidates else ""
        own = [item for item in candidates if fit and fit_of(item.stack) == fit]
        candidates = [*own, *(item for item in candidates if not any(item is one for one in own))]
        names = self._list_names(candidates)
        kinds = [str(item.stack.data_array.attrs.get("quantity") or "") for item in own]
        for index, kind in enumerate(kinds):
            if kind and kinds.count(kind) == 1:  # a map and its copy have their names
                names[index] = kind
        with signals_blocked(self.cmb_only):
            self.cmb_only.clear()
            self.cmb_only.addItem("All pixels", "")
            for item, name in zip(candidates, names):
                self.cmb_only.addItem(name, item.item_id)
            index = -1 if current is None else self.cmb_only.findData(current)
            # Without the fit's own none is chosen (_only_where_item says why);
            # without another map all pixels count (_only_where_note says so).
            own = self._takes_own_significance(self._target_item())
            self.cmb_only.setCurrentIndex(index if own else max(0, index))
        self._update_option_visibility()

    # -------------------------------------------------------------- counting
    def schedule_refresh(self, *_args) -> None:
        self._timer.start()

    @property
    def unit(self) -> str:
        return str(self.cmb_unit.currentData())

    @property
    def period(self) -> int:
        return int(self.cmb_period.currentData())

    @property
    def radius(self) -> str:
        return str(self.cmb_radius.currentData())

    def refresh_look(self) -> None:
        """The rose is drawn in the current appearance's colours."""
        self.schedule_refresh()

    def _labels(self) -> list[str]:
        if self.cmb_labels.currentData() != "crystal":
            return list(DEGREE_LABELS)
        try:
            labels = crystal_direction_labels(self.edit_first.text(), self.edit_second.text())
        except ValueError as exc:
            self._show_error(str(exc))
            return list(DEGREE_LABELS)
        return labels

    def _show_error(self, text: str) -> None:
        self.lbl_error.setText(text)
        self.lbl_error.setToolTip(text)
        self.lbl_error.setVisible(bool(text))

    def _only_where_item(self, counted=None):
        """The dataset whose values pick the pixels (None: all count) of the
        map shown, or of ``counted``, a dataset of a series."""
        item_id = str(self.cmb_only.currentData() or "")
        if self.cmb_only.currentIndex() < 0:
            item_id = self._only_chosen
        if not item_id:
            return None
        counted = self._target_item() if counted is None else counted
        if self._takes_own_significance(counted):
            item, why = self._significance_for(counted)
            if item is None:
                raise LookupError({
                    "none": f"{counted.name} has no map of its significance: fit its stack again, "
                            "or choose another map for Only where.",
                    "size": f"The significance of {counted.name} has more or fewer pixels: crop or bin both "
                            "alike, or choose another map for Only where.",
                    "turned": f"The significance of {counted.name} lies turned against it: turn or flip both "
                              "alike, or choose another map for Only where.",
                    "several": f"{counted.name} has more than one map of its significance: choose one for Only where.",
                }[why])
            return item
        item = self._item_for(item_id)
        if item is None or item.stack is None:
            raise LookupError("The map for Only where is no longer in the experiment.")
        return item

    def _only_where_note(self, stack, counted=None) -> str:
        """That the map chosen for Only where cannot pick pixels of the image
        in front, so that all count; or that it lies turned against ``stack``,
        by their histories. "" when neither is so, or not known. (No refusal:
        an image turned outside athina, as the user said in the fit's dialog,
        has a history that is wrong.)"""
        item = self._only_where_item(counted)
        if item is None:
            if not self._only_chosen or counted is not None:
                return ""
            chosen = self._item_for(self._only_chosen)
            if chosen is None or chosen.stack is None:
                return "The map for Only where is no longer in the experiment: all pixels count."
            if chosen is self._target_item():
                return f"{chosen.name} does not pick its own pixels: all count."
            return f"{chosen.name} has other pixels or layers than this image: all pixels count."
        if maps_lie_alike(stack, item.stack) is not False:
            return ""
        image = "this image" if counted is None else counted.name
        return (
            f"⚠ {item.name} lies turned against {image}, by their histories: "
            "Only where picks the wrong pixels. Turn or flip both alike."
        )

    def _layers_note(self, stack, name: str, counted=None) -> str:
        """That the map for Only where has its layers at other places than
        ``stack``, or in units that do not pair them."""
        item = self._only_where_item(counted)
        apart = "" if item is None else layers_apart(stack, item.stack, (name, item.name))
        return f"⚠ Only where: {apart}." if apart else ""

    def _pixel_mask(self, window, shape, layer: int, counted=None):
        """Which pixels count on one layer of the image (None: all), and a
        note when none can: no ROI, a map of another size. ``counted``: the
        dataset of a series the image is of."""
        mask = None
        if self.cmb_pixels.currentData() == "roi":
            viewer = window.viewer
            if area_selection(viewer) is None:
                raise LookupError(
                    "No ROI on the image. Draw one with ROI Draw in the "
                    "Profilers tab."
                )
            mask = np.asarray(viewer.selection_mask(), dtype=bool)
            if mask.shape != tuple(shape):
                raise LookupError("The ROI belongs to an image of another size.")
        item = self._only_where_item(counted)
        if item is not None:
            # Its layers as those of the image (at the same field or energy),
            # its rows and columns as the window's.
            scanned = window.stack if counted is None else counted.stack
            stack = item.stack.along(scanned, layers=True).along(window.stack)
            if tuple(stack.shape2d) != tuple(shape):
                raise LookupError(f"{item.name} has another size than the image.")
            if layer >= stack.n_images > 1:  # another dataset of a series, or layers removed since
                image = "this image" if counted is None else counted.name
                raise LookupError(f"{item.name} has only {stack.n_images} layers, none for layer {layer} of {image}.")
            values = np.asarray(stack.data[layer if stack.n_images > 1 else 0])
            threshold = float(self.spin_threshold.value())
            with np.errstate(invalid="ignore"):
                keep = np.isfinite(values) & (values >= threshold)
            mask = keep if mask is None else mask & keep
        return mask

    def _wedge_colors(
        self, histogram: AngleHistogram, shown: AngleHistogram | None = None
    ) -> np.ndarray | None:
        """The colors of a histogram's wedges. ``shown``: the histogram of the
        window's image, when the other is of another dataset: a direction has
        the color it has on that image (it may go from -90 to 90, the other
        dataset from 0 to 180), and that of its own angle where the image has
        no such angle."""
        window = self.target
        if window is None:
            return None
        viewer = window.viewer
        wheels = [
            item.record
            for item in viewer.drawing_layer.items()
            if item.kind == "colorwheel"
            # On a map in radians, one of athina 1.50 or before does not
            # show its colors.
            and (item.record.get("unit") == "image" or self.unit != "radians")
        ]
        first = shown if shown is not None and shown.total else histogram
        wheel = (float(wheels[-1]["first"]), float(wheels[-1]["last"])) if wheels else None
        if wheel is not None and (first.lowest < wheel[0] - 1e-3 or first.highest > wheel[1] + 1e-3):
            wheel = None  # not this map's: -90 to 90 on a map from 0 to 180
        repeats = 360 // histogram.period
        directions = (np.arange(histogram.bins * repeats) + 0.5) * histogram.bin_width

        def colors(of: AngleHistogram) -> np.ndarray:
            return direction_colors(
                directions, viewer.hist, unit=self.unit, wheel_range=wheel,
                value_range=(of.lowest, of.highest) if of.total else None, period=histogram.period,
                axes=not self._counts_directions,
            )

        if first is histogram or wheel is not None:
            return colors(first)
        half = 0.5 * histogram.period
        there = map_values(
            directions, first.lowest, first.highest, histogram.period, axes=not self._counts_directions
        ) - directions
        on_image = np.abs(np.mod(there + half, 2.0 * half) - half) <= 0.5 * histogram.bin_width + 1e-6
        return np.where(on_image[:, np.newaxis], colors(first), colors(histogram))

    def _dataset_unit(self, item, image) -> str:
        """The unit of ``item``'s angles (``image``: those counted): the one
        its units name, else the window's. Units as the active map's are read
        as that map is, also where Angles in was changed by hand. Beside a
        phase, in the unit its window shows, a map without units is read by its values."""
        units, shown = (
            str(entry.stack.data_array.attrs.get("units", "") or "").strip().casefold()
            for entry in (item, self._target_item())
        )
        if self.target.complex_view == "phase":
            return guess_angle_unit(image, units)
        if units == shown or units not in DEGREE_UNITS | RADIAN_UNITS:
            return self.unit
        named = guess_angle_unit([], units)
        if shown in DEGREE_UNITS | RADIAN_UNITS and guess_angle_unit([], shown) == named:
            return self.unit  # "°" and "deg" are one unit
        return named

    def count(self, image, window, layer: int, unit: str | None = None, counted=None) -> AngleHistogram:
        """The histogram of one layer's image, counted as the window says
        (``unit``: in this unit instead of the window's; ``counted``: the
        dataset, of a series of them)."""
        mask = self._pixel_mask(window, np.shape(image), layer, counted)
        return count_angles(
            image,
            period=self.period,
            bin_width=float(self.spin_bin.value()),
            unit=unit or self.unit,
            mask=mask,
        )

    def refresh(self) -> None:
        """Count the active image's pixels again and redraw."""
        self._timer.stop()
        self._show_error("")
        self._follow_directions()
        if self.cmb_only.currentIndex() < 0 or (
            self._own_significance and self.cmb_only.currentData() != self._only_where_id()
        ):
            self._fill_only_where()  # the map's own significance may be there by now, or be another
        labels = self._labels()
        window = self.target
        item = self._target_item()
        if window is None or item is None or window.viewer.current_image is None:
            self.histogram = None
            self.lbl_target.setText("No image window is active.")
            self.lbl_count.setText("")
            self.canvas.draw(None, labels=labels, message="Click an image window")
            return
        if self._units_of(item) != self._units_read:
            self._guess_unit()  # changed since, as from rad to deg in the console
        if window.complex_view == "phase":
            # Its unit is known, and can change while this window is open.
            unit = "degrees" if window.phase_degrees else "radians"
            with signals_blocked(self.cmb_unit):
                self.cmb_unit.setCurrentIndex(self.cmb_unit.findData(unit))
        stack = window.stack
        layer = int(window.current_index)
        text = item.name
        if stack.n_images > 1:
            text += f" · layer {layer}/{stack.n_images - 1}"
        self.lbl_target.setText(text)
        self.lbl_target.setToolTip(text)
        try:
            histogram = self.count(window.viewer.current_image, window, layer)
        except LookupError as exc:
            self.histogram = None
            self.lbl_count.setText("")
            self.canvas.draw(None, labels=labels)
            self._show_error(str(exc))
            return
        self.histogram = histogram
        if notes := list(filter(None, (self._only_where_note(stack), self._layers_note(stack, item.name)))):
            self._show_error("\n".join(notes))  # else what is said of the labels stays
        where = " inside the ROI" if self.cmb_pixels.currentData() == "roi" else ""
        self.lbl_count.setText(f"{histogram.total:,} pixels counted{where}")
        self.canvas.draw(
            histogram,
            self._wedge_colors(histogram),
            radius=self.radius,
            area_true=self.chk_area.isChecked(),
            labels=labels,
            message="" if histogram.total else "No pixels to count",
        )

    # ---------------------------------------------------------------- output
    def _finish_refresh(self) -> None:
        """Count a change made just before now: its histogram is saved."""
        if self._timer.isActive():
            self.refresh()

    def save_data(self) -> None:
        self._finish_refresh()
        item = self._target_item()
        if self.histogram is None or item is None:
            return
        entries = [(item.name, self.histogram)]
        destination = save_csv(
            self, "Save angle histogram", f"{item.name}_angles",
            lambda path: _write_csv(path, entries),
        )
        if destination is not None:
            say_in_window(self, f"Saved {destination.name}")

    def profile_array(self) -> xr.DataArray | None:
        """The histogram shown, as a profile: wedge values against angle,
        with where it came from."""
        window = self.target
        item = self._target_item()
        histogram = self.histogram
        if histogram is None or window is None or item is None or item.stack is None:
            return None
        geometry = {"type": "whole_image"}
        if self.cmb_pixels.currentData() == "roi":
            area = area_selection(window.viewer)
            if area is not None:
                geometry = area_record(item, area)
        only_id = str(self.cmb_only.currentData() or "")
        only = self._item_for(only_id) if only_id else None
        parameters = {
            "layer": int(window.current_index),
            "angle_unit": self.unit,
            "symmetry_degrees": histogram.period,
            "bin_width_degrees": histogram.bin_width,
            "radius": self.radius,
            "only_where": (
                {"name": only.name, "item_id": only.item_id,
                 "minimum": float(self.spin_threshold.value())}
                if only is not None else None
            ),
        }
        if item.is_4d:  # the window shows one chunk of it
            parameters["chunk"] = int(window.current_chunk)
        metadata = analysis_metadata(
            "angle_histogram",
            item,
            geometry,
            data_browser_path=(
                self._item_path(item) if self._item_path is not None else None
            ),
            parameters=parameters,
            result={
                "pixels_counted": histogram.total,
                "counts": [int(value) for value in histogram.counts],
            },
        )
        units = "%" if self.radius == "percent" else "pixels"
        return xr.DataArray(
            histogram.values(self.radius),
            dims=("angle",),
            coords={
                "angle": xr.DataArray(
                    histogram.centers,
                    dims=("angle",),
                    attrs={"long_name": "angle", "units": "deg"},
                )
            },
            attrs={
                "analysis_type": "angle_histogram",
                "long_name": "pixels" if units == "pixels" else "share of pixels",
                "units": units,
                ANALYSIS_METADATA_KEY: metadata,
            },
            name="signal",
        )

    def save_as_profile(self) -> None:
        self._finish_refresh()
        item = self._target_item()
        profile = self.profile_array()
        if profile is None or item is None:
            return
        self._save_profile(profile, f"{item.name}_angles")

    # ---------------------------------------------------------------- series
    @staticmethod
    def _part_shown(images: np.ndarray, window) -> np.ndarray:
        """Of complex images the part ``window`` shows; real ones as they are."""
        if not complex_data.is_complex(images):
            return images
        return complex_data.view_image(
            images, window.complex_view, degrees=window.phase_degrees, unwrap=window.unwrap_phase
        )

    def show_layer_series(self) -> None:
        """One rose per layer of the active image, on one scale."""
        self._finish_refresh()  # a change made just before now: the unit, say
        window = self.target
        item = self._target_item()
        if window is None or item is None:
            QMessageBox.information(
                self,
                "Angle histogram series",
                "Display an image and bring its window to the front first.",
            )
            return
        stack = window.stack
        if stack.n_images < 2:
            QMessageBox.information(
                self, "Angle histogram series", "The active image has one layer."
            )
            return
        if stack.n_images > MAX_SERIES_ROSES:
            QMessageBox.information(
                self,
                "Angle histogram series",
                f"{item.name} has {stack.n_images} layers; a series shows up to "
                f"{MAX_SERIES_ROSES} roses. Extract the layers to compare first.",
            )
            return
        images = self._part_shown(np.asarray(stack.data), window)
        entries = []
        try:
            for layer in range(stack.n_images):
                histogram = self.count(images[layer], window, layer)
                entries.append((_layer_label(stack, layer), histogram))
        except LookupError as exc:
            QMessageBox.information(self, "Angle histogram series", str(exc))
            return
        self._open_series(entries, f"{item.name}: angles per layer")

    def show_dataset_series(self) -> None:
        """One rose per dataset selected in the Data Browser (the layers
        that their windows show), counted as the window counts, each in its
        own unit, on one scale."""
        self._finish_refresh()
        window = self.target
        selected = [item for item in self._selected_items() if item.stack is not None]
        items = [item for item in selected if not item.is_4d]
        left_out = len(selected) - len(items)
        if window is None or len(items) < 2:
            text = (
                "Select two or more angle maps in the Data Browser, and keep "
                "one of them, or a map like them, as the active image."
            )
            if left_out:
                text += " 4D datasets are left out: extract their chunks first."
            QMessageBox.information(self, "Angle histogram series", text)
            return
        kinds = {is_direction_map(item.stack) for item in items}
        if kinds != {self._counts_directions} and (len(kinds) > 1 or self.period != 360):
            QMessageBox.information(
                self,
                "Angle histogram series",
                "Maps of directions (360°) and maps of axes (180°) cannot be counted together. "
                "Select maps of one kind, and click one of them.",
            )
            return
        if len(items) > MAX_SERIES_ROSES:
            QMessageBox.information(
                self,
                "Angle histogram series",
                f"{len(items)} datasets are selected; a series shows up to "
                f"{MAX_SERIES_ROSES} roses.",
            )
            return
        entries, turned, apart = [], [], []
        try:
            for item, name in zip(items, self._list_names(items)):
                # In the window's rows and columns: the ROI and the Only
                # where map are places on the sample, and a dataset stored
                # from high y to low was counted in other pixels.
                layer = self._layer_shown(item)
                image = np.asarray(item.stack.along(window.stack).data[layer])
                if complex_data.is_complex(image):
                    if not window.is_complex:  # it shows no part to take
                        raise LookupError(complex_data.REAL_ONLY_MESSAGE.format(name=item.name))
                    image, unit = self._part_shown(image, window), self.unit
                else:
                    unit = self._dataset_unit(item, image)
                entries.append((name, self.count(image, window, layer, unit, item)))
                turned.append(self._only_where_note(item.stack, item))
                apart.append(self._layers_note(item.stack, name, item))
            shown = self.count(window.viewer.current_image, window, int(window.current_index))
        except LookupError as exc:
            QMessageBox.information(self, "Angle histogram series", str(exc))
            return
        if any(apart):
            self._show_error("\n".join(filter(None, apart)))
        if any(turned):
            QMessageBox.information(self, "Angle histogram series", "\n\n".join(filter(None, turned)))
        self._open_series(
            entries,
            "Angles per dataset" + (" (4D datasets left out)" if left_out else ""),
            shown,
        )

    def _open_series(self, entries, title: str, shown: AngleHistogram | None = None) -> None:
        # Each rose its own: one map can go from -90 to 90, the next to 180.
        colors = [self._wedge_colors(histogram, shown) for _name, histogram in entries]
        series = AngleSeriesWindow(
            entries,
            colors=colors,
            radius=self.radius,
            area_true=self.chk_area.isChecked(),
            labels=self._labels(),
            title=title,
            parent=self,
        )
        self.series_windows.append(series)
        series.destroyed.connect(
            lambda *_args, w=series: self.series_windows.remove(w)
            if w in self.series_windows else None
        )
        series.show()
        series.raise_()

    def close_series(self) -> None:
        for series in list(self.series_windows):
            series.close()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._timer.stop()
        self._own_significance = False
        self._only_chosen = ""
        self.set_target(None)
        self.set_own_title("")  # this window is shown again
        super().closeEvent(event)


# A rose is a plot of its own: hundreds of them take minutes to lay out.
MAX_SERIES_ROSES = 100


class AngleSeriesWindow(OwnTitle, QMainWindow):
    """Several angle histograms side by side, on one scale (a figure)."""

    def __init__(
        self,
        entries: list[tuple[str, AngleHistogram]],
        *,
        colors,
        radius: str,
        area_true: bool,
        labels,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.entries = list(entries)
        # Of each histogram those of its own wedges; None: one color for all.
        self._colors = [None] * len(entries) if colors is None else list(colors)
        self._radius = radius
        self._area_true = bool(area_true)
        self._labels = list(labels)
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 6, 8, 8)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Layout"))
        self.cmb_layout = QComboBox()
        for text, value in (("Column", "column"), ("Row", "row"), ("Grid", "grid")):
            self.cmb_layout.addItem(text, value)
        self.cmb_layout.setCurrentIndex(0 if len(self.entries) <= 3 else 2)
        controls.addWidget(self.cmb_layout)
        self.btn_save_data = QPushButton("Save data…")
        controls.addWidget(self.btn_save_data)
        controls.addStretch()
        layout.addLayout(controls)
        self.view = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.view)
        add_corner_copy_button(self.view)
        layout.addWidget(self.view, stretch=1)
        self.setCentralWidget(central)
        self.canvases: list[RoseCanvas] = []
        self.cmb_layout.currentIndexChanged.connect(self._arrange)
        self.btn_save_data.clicked.connect(self._save_data)
        self._arrange()

    @property
    def scale(self) -> float:
        """The value at every rose's outer ring: the largest of them all."""
        values = [float(np.max(h.values(self._radius))) for _, h in self.entries if h.total]
        return max(values) if values else 0.0

    def _columns(self) -> int:
        mode = self.cmb_layout.currentData()
        count = len(self.entries)
        if mode == "row":
            return count
        if mode == "grid":
            return max(1, int(ceil(sqrt(count))))
        return 1

    def _arrange(self, *_args) -> None:
        self.view.clear()
        self.canvases = []
        columns = self._columns()
        for index in range(len(self.entries)):
            plot = self.view.addPlot(row=index // columns, col=index % columns)
            self.canvases.append(RoseCanvas(plot))
        self.refresh_look()
        rows = int(ceil(len(self.entries) / columns))
        cell = 240
        screen = self.screen().availableGeometry() if self.screen() is not None else None
        width, height = columns * cell + 30, rows * cell + 60
        if screen is not None:
            width, height = min(width, screen.width() - 40), min(height, screen.height() - 60)
        self.resize(max(width, 300), max(height, 300))

    def refresh_look(self) -> None:
        """Draw the roses, in the current appearance's colours."""
        scale = self.scale or None
        for canvas, colors, (name, histogram) in zip(self.canvases, self._colors, self.entries):
            canvas.draw(
                histogram,
                colors,
                radius=self._radius,
                area_true=self._area_true,
                labels=self._labels,
                scale=scale,
                caption=name,
            )

    def _save_data(self) -> None:
        destination = save_csv(
            self, "Save angle histograms", "angle_histograms",
            lambda path: _write_csv(path, self.entries),
        )
        if destination is not None:
            say_in_window(self, f"Saved {destination.name}")
