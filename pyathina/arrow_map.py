"""Arrow map: block-averaged arrows of an angle map over an image window
(Analysis > Magnetism > Domains > Arrow Map…).

The angle map (degrees or radians) is cut into blocks of N × N pixels,
from the top-left corner; the last pixels at the right and bottom, fewer
than a block, get no arrow, so the blocks form a regular grid. Each block
gets the circular mean of its angles: with the period P (360° for
directions, 180° for axes such as the XMLD angle), an angle θ becomes the
unit vector at 360°·θ/P, the vectors (weighted, optionally) are added, and
the mean angle is the sum's direction times P/360°. An ordinary mean goes
wrong where the angles wrap: 179° and −179° are 180° apart by it, not 2°.

The length of the sum over the total weight is the block's *uniformity*:
1 when every pixel has the same angle, near 0 on a domain wall or in
noise. Arrows may take it as their length, and blocks below a threshold
get none.

Angles are measured from +x, anticlockwise as the image shows them (as the
angle histogram reads them); an offset and the sense turn them. 360° maps
get arrows, 180° maps double arrows. The arrows are drawn in data
coordinates, a block wide at most, and their lines keep their width in
screen pixels.
"""

from __future__ import annotations

import html
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PyQt6.QtWidgets import (
    QButtonGroup,
    QGraphicsItem,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.models import NO_DIRECTION
from pyathina.number_boxes import being_typed
from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_label_role

PERIODS = (180, 360)
LENGTH_MODES = ("uniformity", "fixed", "weight")
LENGTH_TEXT = {"uniformity": "By uniformity", "fixed": "Fixed", "weight": "By weight"}
COLOUR_MODES = ("angle", "single")
COLOUR_TEXT = {"angle": "By angle (cyclic)", "single": "One color"}
BLOCK_PRESETS = (4, 8, 16, 32)
# More arrows than this are not drawn (the status says to take larger
# blocks): 4 px blocks of a 2048 × 2048 image (262 144) still are; painting
# them all takes about a second.
MAX_ARROWS = 300_000
# Copy to drawing layer makes one drawing object per arrow.
MAX_DRAWING_ARROWS = 3_000
# A block needs this share of valid (finite) pixels.
MIN_VALID_FRACTION = 0.5
# Colours by angle: hues in this many steps (one path per colour drawn).
COLOUR_BINS = 64
# Arrows per path drawn (paths of a colour are cut in chunks of this many).
PATH_ARROWS = 1024
# Heads smaller than this on the screen (px) are filled without smoothing.
SMOOTH_HEAD_PX = 5.0
# Lines the dialog's status always has room for.
STATUS_LINES = 4


@dataclass
class ArrowMapSettings:
    """What the arrow map of a window draws (kept with saved graphs and the
    experiment's layout)."""

    angle_item_id: str = ""
    weight_item_id: str = ""  # "" for none
    period: int = 360
    block: int = 16
    length_mode: str = "uniformity"
    hide: bool = True
    threshold: float = 0.5
    colour_mode: str = "angle"
    colour: str = "#ffffff"
    scale: float = 0.9
    line_width: float = 2.0
    offset: float = 0.0
    anticlockwise: bool = True
    # Where the blocks start (px from the first column and row as stored:
    # the top-left corner of the image, except on an axis from high to low,
    # which the dialog turns round), or centred: the pixels left over split
    # between the sides (grid_origin).
    grid_x: int = 0
    grid_y: int = 0
    grid_centred: bool = False
    show_grid: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "ArrowMapSettings":
        settings = cls()
        if not isinstance(data, dict):
            return settings
        for key, default in asdict(settings).items():
            if key not in data:
                continue
            value = data[key]
            try:
                if isinstance(default, bool):
                    value = bool(value)
                elif isinstance(default, int):
                    value = int(value)
                elif isinstance(default, float):
                    value = float(value)
                else:
                    value = str(value)
            except (TypeError, ValueError):
                continue
            setattr(settings, key, value)
        if settings.period not in PERIODS:
            settings.period = 360
        settings.block = max(1, settings.block)
        settings.grid_x = max(0, settings.grid_x)
        settings.grid_y = max(0, settings.grid_y)
        if settings.length_mode not in LENGTH_MODES:
            settings.length_mode = "uniformity"
        if settings.colour_mode not in COLOUR_MODES:
            settings.colour_mode = "angle"
        return settings


@dataclass
class BlockField:
    """The circular means of an angle map's blocks: arrays of
    ``(rows, columns)``, NaN where a block has too few valid pixels."""

    angle: np.ndarray  # degrees, (−P/2, P/2]
    uniformity: np.ndarray  # 0…1
    weight: np.ndarray  # mean weight of the valid pixels
    count: np.ndarray  # valid pixels
    x: np.ndarray  # block centres along x (axis units), (columns,)
    y: np.ndarray  # along y, (rows,)
    period: int
    block: int
    left_out: tuple[int, int] = (0, 0)  # pixels at the right and bottom
    offset: tuple[int, int] = (0, 0)  # where the grid starts: px at the left and top
    # Block borders (axis units, at pixel edges): columns + 1 and rows + 1.
    x_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def rows(self) -> int:
        return int(self.angle.shape[0])

    @property
    def columns(self) -> int:
        return int(self.angle.shape[1])


def to_degrees(values, unit: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.degrees(values) if str(unit).casefold().startswith("rad") else values


def grid_origin(settings: ArrowMapSettings, shape) -> tuple[int, int]:
    """Where the grid of blocks starts, (x, y) in px from the top-left
    corner of an image of ``shape`` (rows, columns): centred, the pixels
    left over split between the sides (the odd one at the right or
    bottom), or as set, less than a block (a block more is the same grid,
    a row or column fewer)."""
    rows, columns = (int(value) for value in shape[-2:])
    block = max(1, int(settings.block))
    if settings.grid_centred:
        return (columns % block) // 2, (rows % block) // 2
    return (
        min(max(int(settings.grid_x), 0), block - 1),
        min(max(int(settings.grid_y), 0), block - 1),
    )


def _coordinates_at(values, positions) -> np.ndarray:
    """Axis values at fractional pixel positions; outside the first and
    last pixel by the step there (a pixel's edges lie half a step out)."""
    values = np.asarray(values, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    result = np.interp(positions, np.arange(values.size), values)
    if values.size >= 2:
        low = positions < 0
        result[low] = values[0] + positions[low] * (values[1] - values[0])
        high = positions > values.size - 1
        result[high] = values[-1] + (positions[high] - (values.size - 1)) * (values[-1] - values[-2])
    return result


def block_field(
    angles_degrees,
    *,
    period: int,
    block: int,
    weight=None,
    x_coords=None,
    y_coords=None,
    offset=(0, 0),
    min_valid_fraction: float = MIN_VALID_FRACTION,
) -> BlockField:
    """Circular mean, uniformity and mean weight of each ``block`` ×
    ``block`` block of an angle map (degrees), the grid starting ``offset``
    (x, y) pixels from the top-left corner. Pixels whose angle is not
    finite take no part; a weight that is not finite, or negative, counts
    as 0. A block needs ``min_valid_fraction`` of its pixels valid; one whose
    angles cancel has no angle."""
    values = np.asarray(angles_degrees, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("An angle map is one image.")
    period = int(period)
    if period not in PERIODS:
        raise ValueError("The period is 180° or 360°.")
    block = int(block)
    if block < 1:
        raise ValueError("A block is one pixel or more.")
    offset_x, offset_y = (int(value) for value in offset)
    if offset_x < 0 or offset_y < 0:
        raise ValueError("The grid starts 0 px or more from the corner.")
    ny, nx = values.shape
    rows, columns = max(ny - offset_y, 0) // block, max(nx - offset_x, 0) // block
    if rows < 1 or columns < 1:
        shifted = " after the grid's offset" if offset_x or offset_y else ""
        raise ValueError(f"The image ({nx} × {ny} px) is smaller than a block of {block} px{shifted}.")
    window = (slice(offset_y, offset_y + rows * block), slice(offset_x, offset_x + columns * block))
    values = values[window]
    if weight is None:
        weights = np.ones_like(values)
    else:
        weights = np.asarray(weight, dtype=np.float64)
        if weights.shape != (ny, nx):
            raise ValueError("The weight map must have the angle map's pixels.")
        weights = weights[window]
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    valid = np.isfinite(values)
    weights = np.where(valid, weights, 0.0)
    radians = np.where(valid, values, 0.0) * (2.0 * np.pi / period)

    def per_block(array):
        return array.reshape(rows, block, columns, block).sum(axis=(1, 3))

    c = per_block(weights * np.cos(radians))
    s = per_block(weights * np.sin(radians))
    total = per_block(weights)
    count = per_block(valid.astype(np.float64))
    enough = (count >= min_valid_fraction * block * block) & (total > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        known = enough & (np.hypot(c, s) > NO_DIRECTION * total)
        angle = np.where(known, np.arctan2(s, c) * (period / (2.0 * np.pi)), np.nan)
        uniformity = np.where(enough, np.hypot(c, s) / total, np.nan)
        mean_weight = np.where(enough, total / count, np.nan)
    # (−P/2, P/2]: atan2 gives −π for a vector straight along −x.
    angle = np.where(angle <= -period / 2.0, angle + period, angle)
    x_values = np.arange(nx, dtype=np.float64) if x_coords is None else np.asarray(x_coords, dtype=np.float64)
    y_values = np.arange(ny, dtype=np.float64) if y_coords is None else np.asarray(y_coords, dtype=np.float64)
    # Centres and borders as pixel positions (a border is a pixel edge).
    centres_x = offset_x + np.arange(columns) * block + (block - 1) / 2.0
    centres_y = offset_y + np.arange(rows) * block + (block - 1) / 2.0
    edges_x = offset_x + np.arange(columns + 1) * block - 0.5
    edges_y = offset_y + np.arange(rows + 1) * block - 0.5
    return BlockField(
        angle=angle,
        uniformity=np.clip(uniformity, 0.0, 1.0),
        weight=mean_weight,
        count=count.astype(np.int64),
        x=_coordinates_at(x_values, centres_x),
        y=_coordinates_at(y_values, centres_y),
        period=period,
        block=block,
        left_out=(nx - offset_x - columns * block, ny - offset_y - rows * block),
        offset=(offset_x, offset_y),
        x_edges=_coordinates_at(x_values, edges_x),
        y_edges=_coordinates_at(y_values, edges_y),
    )


def pixel_size(x_coords, y_coords) -> float:
    """The smaller pixel step of the two axes (axis units)."""
    steps = []
    for values in (x_coords, y_coords):
        values = np.asarray(values, dtype=np.float64)
        if values.size >= 2:
            step = float(np.median(np.abs(np.diff(values))))
            if np.isfinite(step) and step > 0:
                steps.append(step)
    return min(steps) if steps else 1.0


@dataclass
class Arrows:
    """Arrows to draw: centres, unit directions (data coordinates), lengths
    (axis units) and colours (an index into ``palette`` per arrow), for the
    blocks shown."""

    x: np.ndarray
    y: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    length: np.ndarray
    colour_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    palette: list = field(default_factory=list)  # QColor
    double: bool = False
    full: float = 0.0  # a full arrow's length (axis units)
    hidden: int = 0  # blocks left out (threshold, no valid pixels)

    @property
    def count(self) -> int:
        return int(self.x.size)

    @property
    def colours(self) -> list[QColor]:
        """The colour of each arrow."""
        return [self.palette[int(index)] for index in self.colour_index]


def screen_angle(angle_degrees, settings: ArrowMapSettings) -> np.ndarray:
    """The direction drawn (degrees from +x, anticlockwise as seen)."""
    angle = np.asarray(angle_degrees, dtype=np.float64)
    sense = 1.0 if settings.anticlockwise else -1.0
    return sense * angle + float(settings.offset)


def angle_colours(angle_degrees, period: int, *, as_map: bool = False) -> tuple[np.ndarray, list[QColor]]:
    """Hue by angle over one period (0° red, then green and blue), in
    COLOUR_BINS steps: (the bin of each angle, the colour of each bin).
    ``as_map``: the colors that a map of directions opens with, "cyclic" from
    -180° to 180° (0° cyan, 90° green): one color code in a figure."""
    angles = np.asarray(angle_degrees, dtype=np.float64)
    hues = np.mod(180.0 - angles if as_map else angles, float(period)) / float(period)
    index = np.rint(hues * COLOUR_BINS).astype(np.int64) % COLOUR_BINS
    palette = [QColor.fromHsvF(bin_ / COLOUR_BINS, 0.9, 1.0) for bin_ in range(COLOUR_BINS)]
    return index, palette


def arrows_of(
    blocks: BlockField,
    settings: ArrowMapSettings,
    *,
    pixel: float,
    y_down: bool = True,
    x_right: bool = True,
    as_map: bool = False,
) -> Arrows:
    """The arrows of a block field as ``settings`` draws them. ``y_down``:
    the view's y axis grows downward (athina's images), so up on the
    screen is −y in data coordinates. ``as_map``: angle_colours."""
    shown = np.isfinite(blocks.angle) & np.isfinite(blocks.uniformity)
    if settings.hide:
        shown &= blocks.uniformity >= float(settings.threshold)
    hidden = int(blocks.angle.size - np.count_nonzero(shown))
    rows, columns = np.nonzero(shown)
    angle = blocks.angle[rows, columns]
    if settings.length_mode == "fixed":
        factor = np.ones(angle.size)
    elif settings.length_mode == "weight":
        weights = blocks.weight[rows, columns]
        top = float(np.nanmax(blocks.weight)) if np.isfinite(blocks.weight).any() else 0.0
        factor = weights / top if top > 0 else np.ones(angle.size)
    else:
        factor = blocks.uniformity[rows, columns]
    full = float(settings.scale) * blocks.block * float(pixel)
    drawn = np.deg2rad(screen_angle(angle, settings))
    ux = np.cos(drawn) * (1.0 if x_right else -1.0)
    uy = np.sin(drawn) * (-1.0 if y_down else 1.0)
    if settings.colour_mode == "angle":
        colour_index, palette = angle_colours(angle, blocks.period, as_map=as_map)
    else:
        colour_index, palette = np.zeros(angle.size, dtype=np.int64), [QColor(settings.colour)]
    return Arrows(
        x=blocks.x[columns],
        y=blocks.y[rows],
        ux=ux,
        uy=uy,
        length=full * np.clip(factor, 0.0, 1.0),
        colour_index=colour_index,
        palette=palette,
        double=int(blocks.period) == 180,
        full=full,
        hidden=hidden,
    )


def head_lengths(arrows: Arrows) -> np.ndarray:
    """A head is a third of a full arrow, smaller on shorter ones but not
    below 60 % of that, so that short arrows still show their heads; and
    at most half (double arrows) or 0.8 of the arrow."""
    if not arrows.full > 0:
        return np.zeros(arrows.count)
    length = np.asarray(arrows.length, dtype=np.float64)
    head = 0.32 * arrows.full * np.maximum(length / arrows.full, 0.6)
    return np.minimum(head, (0.5 if arrows.double else 0.8) * length)


def arrow_outlines(arrows: Arrows, keep=None):
    """The shafts and heads of the arrows (those of ``keep``, a mask), as
    point arrays for pyqtgraph's arrayToQPath: shafts in pairs, each head a
    closed triangle (tip, two base corners, tip). Arrows of no length are
    left out."""
    keep = np.asarray(arrows.length > 0) if keep is None else keep & (arrows.length > 0)
    x, y = arrows.x[keep], arrows.y[keep]
    ux, uy = arrows.ux[keep], arrows.uy[keep]
    half = 0.5 * arrows.length[keep]
    head = head_lengths(arrows)[keep]
    nx, ny = -uy, ux
    tip_x, tip_y = x + half * ux, y + half * uy
    tail_x, tail_y = x - half * ux, y - half * uy
    shafts_x = np.column_stack((tail_x, tip_x)).ravel()
    shafts_y = np.column_stack((tail_y, tip_y)).ravel()
    ends = [(tip_x, tip_y, 1.0)]
    if arrows.double:
        ends.append((tail_x, tail_y, -1.0))
    heads_x, heads_y = [], []
    for point_x, point_y, sign in ends:
        base_x = point_x - sign * head * ux
        base_y = point_y - sign * head * uy
        heads_x.append(np.column_stack((point_x, base_x + 0.42 * head * nx, base_x - 0.42 * head * nx, point_x)))
        heads_y.append(np.column_stack((point_y, base_y + 0.42 * head * ny, base_y - 0.42 * head * ny, point_y)))
    heads_x = np.concatenate(heads_x).ravel()
    heads_y = np.concatenate(heads_y).ravel()
    connect = np.tile(np.array([1, 1, 1, 0], dtype=np.int32), heads_x.size // 4)
    return shafts_x, shafts_y, heads_x, heads_y, connect


class ArrowMapItem(pg.GraphicsObject):
    """The arrows of an image window, in chunks of PATH_ARROWS arrows per
    colour: a path of shafts, drawn with lines of a fixed width on screen,
    and a path of heads, filled. Mouse clicks go through it.

    Painting tens of thousands of arrows is quick only so: Qt's time grows
    faster than the size of a path (hence the chunks), round line ends and
    stroked heads are several times slower than flat ends and filled heads,
    and heads only a few pixels across fill fastest without smoothing (it
    does not show at that size)."""

    def __init__(self) -> None:
        super().__init__()
        # (colour, shafts, heads, heads enlarged for the edge or None).
        self._chunks: list[tuple[QColor, QPainterPath, QPainterPath, QPainterPath | None]] = []
        self.arrow_count = 0
        self._outline: QColor | None = None
        self._width = 2.0
        self._figure_scale = 1.0  # of the lines, in a figure (setExportMode)
        self._head = 0.0  # a full arrow's head (axis units)
        self._grid: QPainterPath | None = None  # block borders (Show grid)
        self._bounds = QRectF()
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(12)
        # Kept as pixels while the view stands still: cursors and ROIs moving
        # over many arrows do not paint them again. (A pan or zoom starts a
        # fresh picture: viewTransformChanged.)
        self.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def viewTransformChanged(self) -> None:  # noqa: N802 (pyqtgraph API)
        """The view moved or zoomed: a fresh picture. Qt scrolls the cached
        one when only part of the item is in view, and that scrolled picture
        came out wrong after a few pans."""
        super().viewTransformChanged()
        self._fresh_cache()

    def setExportMode(self, export, opts=None) -> None:  # noqa: N802 (pyqtgraph API)
        """Exported figures (PDF, SVG, bitmaps) paint the arrows anew, as
        vectors, not from the cached pixels. Their lines are scaled with the
        image, as the arrows are: 2 points wide beside arrows of 7 (512
        pixels, 8 cm), they covered the heads, and a figure showed bars."""
        super().setExportMode(export, opts)
        self._figure_scale = float((opts or {}).get("image_scale", 1.0)) if export else 1.0
        self.setCacheMode(
            QGraphicsItem.CacheMode.NoCache if export else QGraphicsItem.CacheMode.DeviceCoordinateCache
        )

    def _fresh_cache(self) -> None:
        """Qt's device-coordinate cache, when only part of the item is in
        view, kept its old picture, shifted, once the item's bounds changed
        (new arrows, Show grid): arrows moved and turned and the grid did
        not show. A new picture starts a new cache."""
        if self.cacheMode() != QGraphicsItem.CacheMode.NoCache:
            self.setCacheMode(QGraphicsItem.CacheMode.NoCache)
            self.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def set_arrows(self, arrows: Arrows, *, line_width: float, outline: bool, grid=None) -> None:
        """Draw ``arrows``; ``grid``: the block borders (x and y, axis
        units) to show under them, or None."""
        self.prepareGeometryChange()
        self._fresh_cache()
        chunks = []
        low_x = low_y = np.inf
        high_x = high_y = -np.inf
        self._grid = None
        if grid is not None:
            edges_x, edges_y = (np.asarray(values, dtype=np.float64) for values in grid)
            if edges_x.size >= 2 and edges_y.size >= 2:
                # Vertical then horizontal lines, each its own segment.
                lines_x = np.concatenate(
                    (np.repeat(edges_x, 2), np.tile([edges_x[0], edges_x[-1]], edges_y.size))
                )
                lines_y = np.concatenate(
                    (np.tile([edges_y[0], edges_y[-1]], edges_x.size), np.repeat(edges_y, 2))
                )
                self._grid = pg.arrayToQPath(lines_x, lines_y, connect="pairs")
                low_x, high_x = float(edges_x.min()), float(edges_x.max())
                low_y, high_y = float(edges_y.min()), float(edges_y.max())
        for index in np.unique(arrows.colour_index):
            members = np.flatnonzero(arrows.colour_index == index)
            colour = QColor(arrows.palette[int(index)])
            for start in range(0, members.size, PATH_ARROWS):
                keep = np.zeros(arrows.count, dtype=bool)
                keep[members[start : start + PATH_ARROWS]] = True
                shafts_x, shafts_y, heads_x, heads_y, connect = arrow_outlines(arrows, keep)
                if shafts_x.size == 0:
                    continue
                enlarged = None
                if outline:
                    corners_x, corners_y = heads_x.reshape(-1, 4), heads_y.reshape(-1, 4)
                    centre_x = corners_x[:, :3].mean(axis=1, keepdims=True)
                    centre_y = corners_y[:, :3].mean(axis=1, keepdims=True)
                    enlarged = pg.arrayToQPath(
                        (centre_x + 1.35 * (corners_x - centre_x)).ravel(),
                        (centre_y + 1.35 * (corners_y - centre_y)).ravel(),
                        connect=connect,
                    )
                chunks.append(
                    (
                        colour,
                        pg.arrayToQPath(shafts_x, shafts_y, connect="pairs"),
                        pg.arrayToQPath(heads_x, heads_y, connect=connect),
                        enlarged,
                    )
                )
                low_x = min(low_x, float(shafts_x.min()), float(heads_x.min()))
                high_x = max(high_x, float(shafts_x.max()), float(heads_x.max()))
                low_y = min(low_y, float(shafts_y.min()), float(heads_y.min()))
                high_y = max(high_y, float(shafts_y.max()), float(heads_y.max()))
        self._chunks = chunks
        self.arrow_count = int(arrows.count)
        self._width = float(line_width)
        self._head = 0.32 * float(arrows.full)
        # A light colour gets a dark edge, a dark one a light edge.
        self._outline = None
        if outline and chunks:
            lightness = chunks[0][0].lightnessF()
            self._outline = QColor(0, 0, 0, 160) if lightness >= 0.5 else QColor(255, 255, 255, 170)
        if chunks or self._grid is not None:
            bounds = QRectF(low_x, low_y, high_x - low_x, high_y - low_y)
            margin = 0.05 * max(bounds.width(), bounds.height(), 1e-12)
            self._bounds = bounds.adjusted(-margin, -margin, margin, margin)
        else:
            self._bounds = QRectF()
        self.update()

    def clear(self) -> None:
        self.prepareGeometryChange()
        self._fresh_cache()
        self._chunks = []
        self._grid = None
        self.arrow_count = 0
        self._bounds = QRectF()
        self.update()

    def path_count(self) -> int:
        """Paths of shafts drawn: one per colour and chunk."""
        return len(self._chunks)

    def grid_lines(self) -> int:
        """Block borders drawn (Show grid), 0 when none."""
        return 0 if self._grid is None else self._grid.elementCount() // 2

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return self._bounds

    def _pen(self, colour: QColor, width: float) -> QPen:
        pen = QPen(colour, width * self._figure_scale)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        return pen

    def paint(self, painter: QPainter, *_args) -> None:
        if not self._chunks and self._grid is None:
            return
        smooth = painter.testRenderHint(QPainter.RenderHint.Antialiasing)
        # Screen pixels per axis unit: heads smaller than SMOOTH_HEAD_PX are
        # filled without smoothing.
        scale = math.sqrt(abs(painter.worldTransform().determinant()))
        self._paint_arrows(painter, self._chunks, self._grid, self._pen, self._head * scale >= SMOOTH_HEAD_PX)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, smooth)

    def copied(self) -> ArrowMapItem:
        """The same arrows for a figure page, which keeps them when this
        window closes."""
        copy = ArrowMapItem()
        for name in ("_chunks", "arrow_count", "_outline", "_width", "_head", "_grid"):
            setattr(copy, name, getattr(self, name))
        return copy

    def paint_on_figure(self, painter, place: QTransform, pixel: float, least_line: float) -> None:
        """The arrows on a figure page. ``place`` takes the axes' units to the
        page's, ``pixel`` is a pixel of the window there; no line is thinner
        than ``least_line``, or than a third of a head where the heads are so
        small that it would cover them."""
        scale = math.sqrt(abs(place.determinant()))
        least = min(least_line, 0.3 * self._head * scale)

        def pen(colour: QColor, width: float) -> QPen:
            wide = max(least, min(width, self._width) * pixel)
            if width > self._width:  # the edge, beside the line on both sides
                wide += max(least, (width - self._width) * pixel)
            pen = QPen(colour, wide)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            return pen

        chunks = [
            (colour, place.map(shafts), place.map(heads), None if enlarged is None else place.map(enlarged))
            for colour, shafts, heads, enlarged in self._chunks
        ]
        self._paint_arrows(painter, chunks, None if self._grid is None else place.map(self._grid), pen, True)

    def _paint_arrows(self, painter, chunks, grid, pen_of, smooth_heads: bool) -> None:
        if grid is not None:  # under the arrows, 1 px, faint
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(pen_of(QColor(255, 255, 255, 110), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(grid)
        if self._outline is not None:  # One colour: an edge first.
            painter.setPen(pen_of(self._outline, self._width + 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for _colour, shafts, _heads, _enlarged in chunks:
                painter.drawPath(shafts)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(self._outline))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, smooth_heads)
            for _colour, _shafts, _heads, enlarged in chunks:
                if enlarged is not None:
                    painter.drawPath(enlarged)
        for colour, shafts, heads, _enlarged in chunks:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(pen_of(colour, self._width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shafts)
            painter.setBrush(QBrush(colour))
            if smooth_heads:
                # Filled and edged with the line (the edge makes them stand
                # out from the shaft); heads this large leave room for few
                # arrows on the screen, so it costs little.
                pen = pen_of(colour, self._width)
                pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
                painter.setPen(pen)
            else:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(heads)


def drawing_records(arrows: Arrows, settings: ArrowMapSettings) -> list[dict]:
    """The arrows as drawing objects (lines with heads, pinned to the
    image) for Copy to drawing layer."""
    records = []
    for index in range(arrows.count):
        half = 0.5 * float(arrows.length[index])
        if not half > 0:
            continue
        x, y = float(arrows.x[index]), float(arrows.y[index])
        ux, uy = float(arrows.ux[index]), float(arrows.uy[index])
        records.append(
            {
                "kind": "line",
                "pin": "image",
                "points": [[x - half * ux, y - half * uy], [x + half * ux, y + half * uy]],
                "style": {
                    "line_color": arrows.colours[index].name(),
                    "line_width": float(settings.line_width),
                    "arrow_end": True,
                    "arrow_start": bool(arrows.double),
                },
            }
        )
    return records


def csv_text(blocks: BlockField, settings: ArrowMapSettings, *, x_units: str, y_units: str) -> str:
    """The block field as comma-separated values: one line per block, with
    whether it gets an arrow and in which direction that is drawn (as the
    angles between −P/2 and P/2): with an offset, or clockwise, that is not the
    angle of the map."""
    shown = np.isfinite(blocks.angle) & np.isfinite(blocks.uniformity)
    if settings.hide:
        shown &= blocks.uniformity >= float(settings.threshold)
    lines = [
        f"x ({x_units}),y ({y_units}),angle (deg),uniformity,mean weight,pixels,arrow,direction drawn (deg)",
    ]
    half = 0.5 * blocks.period
    drawn = half - np.mod(half - screen_angle(blocks.angle, settings), blocks.period)
    for row in range(blocks.rows):
        for column in range(blocks.columns):
            values = (
                blocks.x[column],
                blocks.y[row],
                blocks.angle[row, column],
                blocks.uniformity[row, column],
                blocks.weight[row, column],
            )
            text = ",".join("" if not math.isfinite(float(v)) else f"{float(v):.10g}" for v in values)
            direction = f"{float(drawn[row, column]):.10g}" if shown[row, column] else ""
            lines.append(
                f"{text},{int(blocks.count[row, column])},{int(bool(shown[row, column]))},{direction}"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ dialog
def colour_chip(colour: QColor, size: QSize) -> QIcon:
    """A swatch of ``colour`` with a thin edge, as a button's icon."""
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QPen(QColor(0, 0, 0, 110), 1.0))
    painter.setBrush(QBrush(colour))
    painter.drawRoundedRect(QRectF(0.5, 0.5, size.width() - 1.0, size.height() - 1.0), 3.0, 3.0)
    painter.end()
    return QIcon(pixmap)


class ArrowMapDialog(QDialog):
    """The arrow map of one image window: every change redraws at once
    (layout A, opened from Analysis > Magnetism > Domains > Arrow Map…)."""

    changed = pyqtSignal(object)  # ArrowMapSettings
    # The status's link: give the arrows the directions it speaks of.
    match_wheel_requested = pyqtSignal()
    save_requested = pyqtSignal()
    csv_requested = pyqtSignal()
    copy_requested = pyqtSignal()
    remove_requested = pyqtSignal()

    def __init__(
        self,
        target_name: str,
        angle_choices: list[tuple[str, str]],
        weight_choices: list[tuple[str, str]],
        settings: ArrowMapSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowTitle(f"Arrow map — {target_name}")
        self._updating = False
        self._image_shape: tuple[int, int] | None = None  # (rows, columns)
        self._turned = (False, False)  # x and y from high to low?
        outer = QVBoxLayout(self)
        form = QFormLayout()
        # Rows as wide as the dialog. (On the Mac a form keeps each row at
        # its size hint, and a check box at the end of a row draws a few
        # pixels past its layout size there: "Show grid" lost its "d".)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.cmb_angles = QComboBox()
        self.cmb_angles.setToolTip(
            "The angle map (degrees or radians, from its units or values); it "
            "needs the window's image size in pixels."
        )
        form.addRow("Angles", self.cmb_angles)

        period_row = QWidget()
        layout = QHBoxLayout(period_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.radio_180 = QRadioButton("180°  ↔ axes")
        self.radio_360 = QRadioButton("360°  → directions")
        self.radio_180.setToolTip("θ and θ + 180° are the same axis: double arrows")
        self.radio_360.setToolTip("Directions: arrows")
        layout.addWidget(self.radio_180)
        layout.addWidget(self.radio_360)
        layout.addStretch()
        form.addRow("Period", period_row)

        block_row = QWidget()
        layout = QHBoxLayout(block_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_block = QSpinBox()
        self.spin_block.setRange(1, 512)
        self.spin_block.setSuffix(" px")
        self.spin_block.setKeyboardTracking(False)
        self.spin_block.setToolTip("Each arrow is the circular mean of a block of this many pixels square")
        layout.addWidget(self.spin_block)
        self.block_buttons = QButtonGroup(self)
        self.block_buttons.setExclusive(False)
        for size in BLOCK_PRESETS:
            button = QPushButton(str(size))
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _checked=False, size=size: self.spin_block.setValue(size))
            self.block_buttons.addButton(button, size)
            layout.addWidget(button)
        # One width for all, the widest any needs (a fixed 44 px was too
        # narrow for the Mac's buttons).
        widest = max(button.sizeHint().width() for button in self.block_buttons.buttons())
        for button in self.block_buttons.buttons():
            button.setFixedWidth(widest)
        layout.addStretch()
        form.addRow("Block", block_row)

        grid_row = QWidget()
        layout = QHBoxLayout(grid_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_grid_x = QSpinBox()
        self.spin_grid_y = QSpinBox()
        for spin, axis in ((self.spin_grid_x, "left"), (self.spin_grid_y, "top")):
            spin.setRange(0, 511)
            spin.setSuffix(" px")
            spin.setKeyboardTracking(False)
            spin.setToolTip(
                f"The blocks start this many pixels from the {axis} edge "
                "(less than a block)"
            )
        self.btn_grid_centre = QPushButton("Centre")
        self.btn_grid_centre.setToolTip(
            "Set the offsets that centre the grid: the pixels left over, fewer "
            "than a block, split evenly between the sides (the offsets stay "
            "editable)"
        )
        self.btn_grid_centre.clicked.connect(self._centre_grid)
        self.chk_show_grid = QCheckBox("Show grid")
        self.chk_show_grid.setToolTip("Faint lines at the block borders on the image")
        layout.addWidget(QLabel("Offset x"))
        layout.addWidget(self.spin_grid_x)
        layout.addWidget(QLabel("y"))
        layout.addWidget(self.spin_grid_y)
        layout.addWidget(self.btn_grid_centre)
        layout.addWidget(self.chk_show_grid)
        layout.addStretch()
        form.addRow("Grid", grid_row)

        self.cmb_weight = QComboBox()
        self.cmb_weight.setToolTip(
            "Pixels count in the mean by this map's value (e.g. the XMLD "
            "amplitude, or the size that belongs to a map of directions): "
            "weak, noisy pixels count less"
        )
        form.addRow("Weight", self.cmb_weight)

        self.cmb_length = QComboBox()
        for mode in LENGTH_MODES:
            self.cmb_length.addItem(LENGTH_TEXT[mode], mode)
        self.cmb_length.setToolTip(
            "By uniformity: a block of one angle gets a full arrow, a wall a "
            "short one. By weight: the block's mean weight over the largest."
        )
        form.addRow("Length", self.cmb_length)

        hide_row = QWidget()
        layout = QHBoxLayout(hide_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.chk_hide = QCheckBox("Hide blocks with uniformity below")
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0.0, 1.0)
        self.spin_threshold.setSingleStep(0.05)
        self.spin_threshold.setDecimals(2)
        self.spin_threshold.setKeyboardTracking(False)
        layout.addWidget(self.chk_hide)
        layout.addWidget(self.spin_threshold)
        layout.addStretch()
        form.addRow("", hide_row)

        colour_row = QWidget()
        layout = QHBoxLayout(colour_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.cmb_colour = QComboBox()
        for mode in COLOUR_MODES:
            self.cmb_colour.addItem(COLOUR_TEXT[mode], mode)
        # A colour chip on an ordinary button (a style sheet background
        # showed as an empty box on the Mac).
        self.btn_colour = QPushButton()
        self.btn_colour.setIconSize(QSize(26, 14))
        self.btn_colour.setToolTip("The color of the arrows (One color)")
        self.btn_colour.clicked.connect(self._choose_colour)
        layout.addWidget(self.cmb_colour)
        layout.addWidget(self.btn_colour)
        layout.addStretch()
        form.addRow("Color", colour_row)

        size_row = QWidget()
        layout = QHBoxLayout(size_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.1, 3.0)
        self.spin_scale.setSingleStep(0.1)
        self.spin_scale.setDecimals(2)
        self.spin_scale.setKeyboardTracking(False)
        self.spin_scale.setToolTip("A full arrow's length, in blocks")
        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(0.5, 10.0)
        self.spin_width.setSingleStep(0.5)
        self.spin_width.setSuffix(" px")
        self.spin_width.setKeyboardTracking(False)
        layout.addWidget(QLabel("Length ×"))
        layout.addWidget(self.spin_scale)
        layout.addWidget(QLabel("Line"))
        layout.addWidget(self.spin_width)
        layout.addStretch()
        form.addRow("Size", size_row)

        angle_row = QWidget()
        layout = QHBoxLayout(angle_row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_offset = QDoubleSpinBox()
        self.spin_offset.setRange(-360.0, 360.0)
        self.spin_offset.setDecimals(2)
        self.spin_offset.setSuffix("°")
        self.spin_offset.setKeyboardTracking(False)
        self.spin_offset.setToolTip("Added to every angle: the direction of 0° on the image")
        self.chk_anticlockwise = QCheckBox("Anticlockwise")
        self.chk_anticlockwise.setToolTip(
            "Angles grow anticlockwise as the image shows them (else clockwise)"
        )
        layout.addWidget(QLabel("0° at +x, offset"))
        layout.addWidget(self.spin_offset)
        layout.addWidget(self.chk_anticlockwise)
        layout.addStretch()
        form.addRow("Angle", angle_row)
        outer.addLayout(form)

        # The status and the hint wrap. Qt counts too little height for
        # wrapping text in a padded box, and the controls above were
        # squeezed for it (small spin boxes, flat buttons on the Mac). So
        # they get fixed room: the status STATUS_LINES short lines (its full
        # text is also its tooltip), the hint what it takes at a width
        # narrower than the dialog's least.
        self.lbl_status = QLabel()
        self.status_lines: list[str] = []  # the status, before a note on the color wheel
        self.status_wheel_note = False  # may the note follow (arrows are drawn)?
        self.status_link = ""
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        set_label_role(self.lbl_status, "panel")
        self.lbl_status.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.lbl_status.linkActivated.connect(lambda _link: self.match_wheel_requested.emit())
        self.lbl_status.setFixedHeight(
            STATUS_LINES * self.lbl_status.fontMetrics().lineSpacing() + 2 * (8 + 1) + 4
        )
        outer.addWidget(self.lbl_status)
        hint = QLabel(
            "An arrow is the circular mean of its block (weighted, if a weight "
            "is chosen). Uniformity: 1 inside a domain, near 0 on a wall."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        hint.setMinimumHeight(hint.heightForWidth(360))
        outer.addWidget(hint)
        buttons = QGridLayout()
        self.btn_save = QPushButton("Save as datasets…")
        self.btn_save.setToolTip("The block means and their uniformity as two small images")
        self.btn_csv = QPushButton("Export CSV…")
        self.btn_csv.setToolTip("x, y, angle, uniformity, mean weight and pixels of every block")
        self.btn_copy = QPushButton("Copy to drawing layer")
        self.btn_copy.setToolTip(
            "The arrows as drawing objects of the image, to edit one by one "
            f"(at most {MAX_DRAWING_ARROWS}); the arrow map is removed"
        )
        self.btn_remove = QPushButton("Remove arrows")
        for index, button in enumerate((self.btn_save, self.btn_csv, self.btn_copy, self.btn_remove)):
            buttons.addWidget(button, index // 2, index % 2)
        outer.addLayout(buttons)
        outer.addStretch(1)
        close_row = QHBoxLayout()
        close_row.addStretch()
        self.btn_close = QPushButton("Close")
        self.btn_close.setToolTip("Close this window; the arrows stay")
        close_row.addWidget(self.btn_close)
        outer.addLayout(close_row)
        # Text is never cut. On the Mac, layouts place check boxes and radio
        # buttons by a rectangle narrower than the one they draw their text
        # in, so a row's least width left the end of "Show grid" out: they
        # are laid out by their whole rectangle, and keep their text's width.
        for widget in [*self.findChildren(QCheckBox), *self.findChildren(QRadioButton)]:
            widget.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            widget.setMinimumWidth(widget.sizeHint().width())
        self.btn_grid_centre.setMinimumWidth(self.btn_grid_centre.sizeHint().width())
        # Enter in a field only sets its value: no button is the default.
        # (Qt made the colour swatch, the first button in the focus chain,
        # the default, so Enter opened the colour dialog.)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)

        self.set_choices(angle_choices, weight_choices)
        self.set_settings(settings)
        for combo in (self.cmb_angles, self.cmb_weight, self.cmb_length, self.cmb_colour):
            combo.currentIndexChanged.connect(self._emit_changed)
        for radio in (self.radio_180, self.radio_360):
            radio.toggled.connect(self._period_toggled)
        for spin in (
            self.spin_block,
            self.spin_grid_x,
            self.spin_grid_y,
            self.spin_threshold,
            self.spin_scale,
            self.spin_width,
            self.spin_offset,
        ):
            spin.valueChanged.connect(self._emit_changed)
        for check in (self.chk_hide, self.chk_anticlockwise, self.chk_show_grid):
            check.toggled.connect(self._emit_changed)
        self.btn_save.clicked.connect(self.save_requested)
        self.btn_csv.clicked.connect(self.csv_requested)
        self.btn_copy.clicked.connect(self.copy_requested)
        self.btn_remove.clicked.connect(self.remove_requested)
        self.btn_close.clicked.connect(self.close)
        self.resize(480, 560)

    # ----------------------------------------------------------- state
    def set_choices(self, angle_choices, weight_choices) -> None:
        """The datasets offered: (item id, label) pairs."""
        angle_id = self.cmb_angles.currentData()
        weight_id = self.cmb_weight.currentData()
        with signals_blocked(self.cmb_angles, self.cmb_weight):
            self.cmb_angles.clear()
            for item_id, label in angle_choices:
                self.cmb_angles.addItem(label, item_id)
            self.cmb_weight.clear()
            self.cmb_weight.addItem("None", "")
            for item_id, label in weight_choices:
                self.cmb_weight.addItem(label, item_id)
            for combo, value in ((self.cmb_angles, angle_id), (self.cmb_weight, weight_id)):
                index = combo.findData(value)
                if index >= 0:
                    combo.setCurrentIndex(index)

    def set_settings(self, settings: ArrowMapSettings) -> None:
        self._updating = True
        grid_x, grid_y = self._other_corner(settings.grid_x, settings.grid_y, settings.block)
        try:
            for combo, value in (
                (self.cmb_angles, settings.angle_item_id),
                (self.cmb_weight, settings.weight_item_id),
                (self.cmb_length, settings.length_mode),
                (self.cmb_colour, settings.colour_mode),
            ):
                index = combo.findData(value)
                if index >= 0:
                    with signals_blocked(combo):
                        combo.setCurrentIndex(index)
            with signals_blocked(self.radio_180, self.radio_360):
                self.radio_180.setChecked(settings.period == 180)
                self.radio_360.setChecked(settings.period != 180)
            for spin in (self.spin_grid_x, self.spin_grid_y):
                with signals_blocked(spin):
                    spin.setMaximum(max(0, int(settings.block) - 1))
            for spin, value in (
                (self.spin_block, settings.block),
                (self.spin_grid_x, grid_x),
                (self.spin_grid_y, grid_y),
                (self.spin_threshold, settings.threshold),
                (self.spin_scale, settings.scale),
                (self.spin_width, settings.line_width),
                (self.spin_offset, settings.offset),
            ):
                if being_typed(spin):
                    continue  # the number typed there counts, when it is taken
                with signals_blocked(spin):
                    spin.setValue(value)
            with signals_blocked(self.chk_hide, self.chk_anticlockwise, self.chk_show_grid):
                self.chk_hide.setChecked(settings.hide)
                self.chk_anticlockwise.setChecked(settings.anticlockwise)
                self.chk_show_grid.setChecked(settings.show_grid)
            self._colour = QColor(settings.colour)
            self._sync_controls()
        finally:
            self._updating = False

    def settings(self) -> ArrowMapSettings:
        grid_x, grid_y = self._other_corner(
            self.spin_grid_x.value(), self.spin_grid_y.value(), self.spin_block.value()
        )
        return ArrowMapSettings(
            angle_item_id=str(self.cmb_angles.currentData() or ""),
            weight_item_id=str(self.cmb_weight.currentData() or ""),
            period=180 if self.radio_180.isChecked() else 360,
            block=int(self.spin_block.value()),
            length_mode=str(self.cmb_length.currentData() or "uniformity"),
            hide=self.chk_hide.isChecked(),
            threshold=float(self.spin_threshold.value()),
            colour_mode=str(self.cmb_colour.currentData() or "angle"),
            colour=self._colour.name(),
            scale=float(self.spin_scale.value()),
            line_width=float(self.spin_width.value()),
            offset=float(self.spin_offset.value()),
            anticlockwise=self.chk_anticlockwise.isChecked(),
            grid_x=grid_x,
            grid_y=grid_y,
            show_grid=self.chk_show_grid.isChecked(),
        )

    def set_status(self, text: str, link: str = "") -> None:
        """``text`` (plain lines), ending with the words of the link that
        sets the arrows right when ``link`` is given."""
        if link:
            self.lbl_status.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_status.setText(
                html.escape(text).replace("\n", "<br>")
                + f' <a href="match-wheel">{html.escape(link)}</a>'
            )
        else:
            self.lbl_status.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_status.setText(text)
        self.lbl_status.setToolTip(text)
        self.status_link = link

    def show_message(self, text: str) -> None:
        """A status of its own (an error, the arrows gone): no note on the
        color wheel, and it stays when the drawing changes."""
        self.status_lines = [text]
        self.status_wheel_note = False
        self.set_status(text)

    def set_image_shape(self, rows: int, columns: int, turned=(False, False)) -> None:
        """The image's size in pixels, and whether its x and y run from high
        to low: the window shows the first column stored at the right, the
        first row at the bottom."""
        self._image_shape = (int(rows), int(columns))
        self._turned = tuple(bool(value) for value in turned)

    def _other_corner(self, x: int, y: int, block: int) -> tuple[int, int]:
        """The grid's offsets from the top-left corner, as the fields give
        them, for those from the first pixel stored, as the settings keep
        them, and the other way round: the same grid."""
        if self._image_shape is None:
            return int(x), int(y)
        rows, columns = self._image_shape
        block = max(1, int(block))
        x, y = (
            (size - min(int(value), block - 1)) % block if turned else int(value)
            for value, size, turned in zip((x, y), (columns, rows), self._turned)
        )
        return x, y

    def _centre_grid(self) -> None:
        """Offsets that split the pixels left over between the sides."""
        if self._image_shape is None:
            return
        x, y = grid_origin(
            ArrowMapSettings(block=int(self.spin_block.value()), grid_centred=True),
            self._image_shape,
        )
        self.show_grid_origin(*self._other_corner(x, y, self.spin_block.value()))
        self._emit_changed()

    def show_grid_origin(self, x: int, y: int) -> None:
        """The offset the grid takes (centred: worked out for the image)."""
        for spin, value in ((self.spin_grid_x, x), (self.spin_grid_y, y)):
            with signals_blocked(spin):
                spin.setValue(int(value))

    def _sync_controls(self) -> None:
        size = int(self.spin_block.value())
        for button in self.block_buttons.buttons():
            button.setChecked(self.block_buttons.id(button) == size)
        self.btn_colour.setEnabled(self.cmb_colour.currentData() == "single")
        self.btn_colour.setIcon(colour_chip(self._colour, self.btn_colour.iconSize()))
        self.spin_threshold.setEnabled(self.chk_hide.isChecked())
        # An offset of a block or more is the same grid: less than a block.
        for spin in (self.spin_grid_x, self.spin_grid_y):
            with signals_blocked(spin):
                spin.setMaximum(max(0, size - 1))

    def _period_toggled(self, checked: bool) -> None:
        if checked:
            self._emit_changed()

    def _emit_changed(self, *_args) -> None:
        self._sync_controls()
        if not self._updating:
            self.changed.emit(self.settings())

    def _choose_colour(self) -> None:
        colour = QColorDialog.getColor(self._colour, self, "Arrow color")
        if colour.isValid():
            self._colour = colour
            self._emit_changed()
