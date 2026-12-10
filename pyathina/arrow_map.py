"""Arrow map: block-averaged arrows of an angle map over an image window
(Operations > Magnetism > Arrow map).

The angle map (degrees or radians) is cut into blocks of N × N pixels,
from the top-left corner; the last pixels at the right and bottom, fewer
than a block, get no arrow, so the blocks form a regular grid. Each block
gets the circular mean of its angles: with the period P (360° for
directions, 180° for axes such as the XMLD phase), an angle θ becomes the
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

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QButtonGroup,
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

from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_label_role

PERIODS = (180, 360)
LENGTH_MODES = ("uniformity", "fixed", "weight")
LENGTH_TEXT = {"uniformity": "By uniformity", "fixed": "Fixed", "weight": "By weight"}
COLOUR_MODES = ("angle", "single")
COLOUR_TEXT = {"angle": "By angle (cyclic)", "single": "One colour"}
BLOCK_PRESETS = (4, 8, 16, 32)
# More arrows than this are not drawn (the status says to take larger
# blocks): beyond it they are too small to read, and slow.
MAX_ARROWS = 40_000
# Copy to drawing layer makes one drawing object per arrow.
MAX_DRAWING_ARROWS = 3_000
# A block needs this share of valid (finite) pixels.
MIN_VALID_FRACTION = 0.5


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

    @property
    def rows(self) -> int:
        return int(self.angle.shape[0])

    @property
    def columns(self) -> int:
        return int(self.angle.shape[1])


def to_degrees(values, unit: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.degrees(values) if str(unit).casefold().startswith("rad") else values


def block_field(
    angles_degrees,
    *,
    period: int,
    block: int,
    weight=None,
    x_coords=None,
    y_coords=None,
    min_valid_fraction: float = MIN_VALID_FRACTION,
) -> BlockField:
    """Circular mean, uniformity and mean weight of each ``block`` ×
    ``block`` block of an angle map (degrees). Pixels whose angle is not
    finite take no part; a weight that is not finite, or negative, counts
    as 0. A block needs ``min_valid_fraction`` of its pixels valid."""
    values = np.asarray(angles_degrees, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("An angle map is one image.")
    period = int(period)
    if period not in PERIODS:
        raise ValueError("The period is 180° or 360°.")
    block = int(block)
    if block < 1:
        raise ValueError("A block is one pixel or more.")
    ny, nx = values.shape
    rows, columns = ny // block, nx // block
    if rows < 1 or columns < 1:
        raise ValueError(f"The image ({nx} × {ny} px) is smaller than a block of {block} px.")
    values = values[: rows * block, : columns * block]
    if weight is None:
        weights = np.ones_like(values)
    else:
        weights = np.asarray(weight, dtype=np.float64)
        if weights.shape != (ny, nx):
            raise ValueError("The weight map must have the angle map's pixels.")
        weights = weights[: rows * block, : columns * block]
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
        angle = np.where(enough, np.arctan2(s, c) * (period / (2.0 * np.pi)), np.nan)
        uniformity = np.where(enough, np.hypot(c, s) / total, np.nan)
        mean_weight = np.where(enough, total / count, np.nan)
    # (−P/2, P/2]: atan2 gives −π for a vector straight along −x.
    angle = np.where(angle <= -period / 2.0, angle + period, angle)
    centres_x = np.arange(columns) * block + (block - 1) / 2.0
    centres_y = np.arange(rows) * block + (block - 1) / 2.0
    x_values = np.arange(nx, dtype=np.float64) if x_coords is None else np.asarray(x_coords, dtype=np.float64)
    y_values = np.arange(ny, dtype=np.float64) if y_coords is None else np.asarray(y_coords, dtype=np.float64)
    return BlockField(
        angle=angle,
        uniformity=np.clip(uniformity, 0.0, 1.0),
        weight=mean_weight,
        count=count.astype(np.int64),
        x=np.interp(centres_x, np.arange(nx), x_values),
        y=np.interp(centres_y, np.arange(ny), y_values),
        period=period,
        block=block,
        left_out=(nx - columns * block, ny - rows * block),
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
    (axis units) and colours, for the blocks shown."""

    x: np.ndarray
    y: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    length: np.ndarray
    colours: list = field(default_factory=list)  # QColor per arrow
    double: bool = False
    full: float = 0.0  # a full arrow's length (axis units)
    hidden: int = 0  # blocks left out (threshold, no valid pixels)

    @property
    def count(self) -> int:
        return int(self.x.size)


def screen_angle(angle_degrees, settings: ArrowMapSettings) -> np.ndarray:
    """The direction drawn (degrees from +x, anticlockwise as seen)."""
    angle = np.asarray(angle_degrees, dtype=np.float64)
    sense = 1.0 if settings.anticlockwise else -1.0
    return sense * angle + float(settings.offset)


def angle_colours(angle_degrees, period: int) -> list[QColor]:
    """Hue by angle over one period (0° red, then green and blue)."""
    hues = np.mod(np.asarray(angle_degrees, dtype=np.float64), float(period)) / float(period)
    return [QColor.fromHsvF(float(hue), 0.9, 1.0) for hue in hues]


def arrows_of(
    blocks: BlockField,
    settings: ArrowMapSettings,
    *,
    pixel: float,
    y_down: bool = True,
    x_right: bool = True,
) -> Arrows:
    """The arrows of a block field as ``settings`` draws them. ``y_down``:
    the view's y axis grows downward (athina's images), so up on the
    screen is −y in data coordinates."""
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
    colours = (
        angle_colours(angle, blocks.period)
        if settings.colour_mode == "angle"
        else [QColor(settings.colour)] * int(angle.size)
    )
    return Arrows(
        x=blocks.x[columns],
        y=blocks.y[rows],
        ux=ux,
        uy=uy,
        length=full * np.clip(factor, 0.0, 1.0),
        colours=colours,
        double=int(blocks.period) == 180,
        full=full,
        hidden=hidden,
    )


def head_length(arrows: Arrows, index: int) -> float:
    """A head is a third of a full arrow, smaller on shorter ones but not
    below 60 % of that, so that short arrows still show their heads."""
    if not arrows.full > 0:
        return 0.0
    factor = float(arrows.length[index]) / arrows.full
    return 0.32 * arrows.full * max(factor, 0.6)


def _arrow_path(path: QPainterPath, x, y, ux, uy, length, head, double) -> None:
    """Add one arrow (its shaft and filled heads) to ``path``."""
    if not length > 0:
        return
    head = min(head, 0.5 * length if double else 0.8 * length)
    nx, ny = -uy, ux
    tip = QPointF(x + 0.5 * length * ux, y + 0.5 * length * uy)
    tail = QPointF(x - 0.5 * length * ux, y - 0.5 * length * uy)
    path.moveTo(tail)
    path.lineTo(tip)
    ends = ((tip, 1.0), (tail, -1.0)) if double else ((tip, 1.0),)
    for point, sign in ends:
        base_x = point.x() - sign * head * ux
        base_y = point.y() - sign * head * uy
        path.addPolygon(
            QPolygonF(
                [
                    point,
                    QPointF(base_x + 0.42 * head * nx, base_y + 0.42 * head * ny),
                    QPointF(base_x - 0.42 * head * nx, base_y - 0.42 * head * ny),
                ]
            )
        )
        path.closeSubpath()


class ArrowMapItem(pg.GraphicsObject):
    """The arrows of an image window: one path per colour, lines of a
    fixed width on screen, heads filled. Mouse clicks go through it."""

    def __init__(self) -> None:
        super().__init__()
        self._groups: list[tuple[QColor, QPainterPath]] = []
        self.arrow_count = 0
        self._outline: QColor | None = None
        self._width = 2.0
        self._bounds = QRectF()
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(12)

    def set_arrows(self, arrows: Arrows, *, line_width: float, outline: bool) -> None:
        self.prepareGeometryChange()
        paths: dict[int, tuple[QColor, QPainterPath]] = {}
        for index in range(arrows.count):
            colour = arrows.colours[index]
            key = colour.rgba()
            entry = paths.get(key)
            if entry is None:
                entry = paths[key] = (QColor(colour), QPainterPath())
            _arrow_path(
                entry[1],
                float(arrows.x[index]),
                float(arrows.y[index]),
                float(arrows.ux[index]),
                float(arrows.uy[index]),
                float(arrows.length[index]),
                head_length(arrows, index),
                arrows.double,
            )
        self._groups = list(paths.values())
        self.arrow_count = int(arrows.count)
        self._width = float(line_width)
        # A light colour gets a dark edge, a dark one a light edge.
        self._outline = None
        if outline and self._groups:
            lightness = self._groups[0][0].lightnessF()
            self._outline = QColor(0, 0, 0, 160) if lightness >= 0.5 else QColor(255, 255, 255, 170)
        bounds = QRectF()
        for _colour, path in self._groups:
            bounds = bounds.united(path.boundingRect())
        margin = 0.05 * max(bounds.width(), bounds.height(), 1e-12)
        self._bounds = bounds.adjusted(-margin, -margin, margin, margin)
        self.update()

    def clear(self) -> None:
        self.prepareGeometryChange()
        self._groups = []
        self.arrow_count = 0
        self._bounds = QRectF()
        self.update()

    def path_count(self) -> int:
        return len(self._groups)

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return self._bounds

    def paint(self, painter: QPainter, *_args) -> None:
        if not self._groups:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._outline is not None:
            pen = QPen(self._outline, self._width + 2.5)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(QBrush(self._outline))
            for _colour, path in self._groups:
                painter.drawPath(path)
        for colour, path in self._groups:
            pen = QPen(colour, self._width)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(QBrush(colour))
            painter.drawPath(path)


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
    whether it gets an arrow."""
    shown = np.isfinite(blocks.angle) & np.isfinite(blocks.uniformity)
    if settings.hide:
        shown &= blocks.uniformity >= float(settings.threshold)
    lines = [
        f"x ({x_units}),y ({y_units}),angle (deg),uniformity,mean weight,pixels,arrow",
    ]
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
            lines.append(f"{text},{int(blocks.count[row, column])},{int(bool(shown[row, column]))}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ dialog
class ArrowMapDialog(QDialog):
    """The arrow map of one image window: every change redraws at once
    (layout A, opened from Operations > Magnetism > Arrow map)."""

    changed = pyqtSignal(object)  # ArrowMapSettings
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
        outer = QVBoxLayout(self)
        form = QFormLayout()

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
            button.setFixedWidth(44)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _checked=False, size=size: self.spin_block.setValue(size))
            self.block_buttons.addButton(button, size)
            layout.addWidget(button)
        layout.addStretch()
        form.addRow("Block", block_row)

        self.cmb_weight = QComboBox()
        self.cmb_weight.setToolTip(
            "Pixels count in the mean by this map's value (e.g. the XMLD "
            "amplitude): weak, noisy pixels count less"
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
        self.btn_colour = QPushButton()
        self.btn_colour.setFixedWidth(40)
        self.btn_colour.setToolTip("The colour of the arrows (One colour)")
        self.btn_colour.clicked.connect(self._choose_colour)
        layout.addWidget(self.cmb_colour)
        layout.addWidget(self.btn_colour)
        layout.addStretch()
        form.addRow("Colour", colour_row)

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

        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        set_label_role(self.lbl_status, "panel")
        outer.addWidget(self.lbl_status)
        hint = QLabel(
            "Each arrow is the circular mean of its block (weighted, if a "
            "weight is chosen); its uniformity is 1 inside a domain and near 0 "
            "on a wall."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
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

        self.set_choices(angle_choices, weight_choices)
        self.set_settings(settings)
        for combo in (self.cmb_angles, self.cmb_weight, self.cmb_length, self.cmb_colour):
            combo.currentIndexChanged.connect(self._emit_changed)
        for radio in (self.radio_180, self.radio_360):
            radio.toggled.connect(self._period_toggled)
        for spin in (self.spin_block, self.spin_threshold, self.spin_scale, self.spin_width, self.spin_offset):
            spin.valueChanged.connect(self._emit_changed)
        for check in (self.chk_hide, self.chk_anticlockwise):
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
            for spin, value in (
                (self.spin_block, settings.block),
                (self.spin_threshold, settings.threshold),
                (self.spin_scale, settings.scale),
                (self.spin_width, settings.line_width),
                (self.spin_offset, settings.offset),
            ):
                with signals_blocked(spin):
                    spin.setValue(value)
            with signals_blocked(self.chk_hide, self.chk_anticlockwise):
                self.chk_hide.setChecked(settings.hide)
                self.chk_anticlockwise.setChecked(settings.anticlockwise)
            self._colour = QColor(settings.colour)
            self._sync_controls()
        finally:
            self._updating = False

    def settings(self) -> ArrowMapSettings:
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
        )

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(text)

    def _sync_controls(self) -> None:
        size = int(self.spin_block.value())
        for button in self.block_buttons.buttons():
            button.setChecked(self.block_buttons.id(button) == size)
        single = self.cmb_colour.currentData() == "single"
        self.btn_colour.setEnabled(single)
        self.btn_colour.setStyleSheet(f"background: {self._colour.name()};" if single else "")
        self.spin_threshold.setEnabled(self.chk_hide.isChecked())

    def _period_toggled(self, checked: bool) -> None:
        if checked:
            self._emit_changed()

    def _emit_changed(self, *_args) -> None:
        self._sync_controls()
        if not self._updating:
            self.changed.emit(self.settings())

    def _choose_colour(self) -> None:
        colour = QColorDialog.getColor(self._colour, self, "Arrow colour")
        if colour.isValid():
            self._colour = colour
            self._emit_changed()
