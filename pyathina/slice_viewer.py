"""Graph > Slice Viewer: a stack cut along its rows, columns and layers.

Three linked views side by side (layout A, the user's pick of 2026-12-16,
after their Igor window for band maps): the layers against x, the layers
against y, and one layer. With the energy along the layers it points up in
the first two. Every cut has a colour: its view's frame, and the line in the
other two views that shows where it is taken. Dragging a line, clicking in a
view, the wheel, the arrow keys and the boxes above the views move the cuts.

:func:`slice_values` is what a view shows and :func:`slice_stack` the dataset
saved of it: the same numbers, with the axes and metadata of the stack.
"""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QIcon, QImage, QImageWriter, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QGraphicsPathItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.colormaps import gradient_colormap
from pyathina.direction_maps import whole_turn_levels
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.export_dialogs import export_folder, file_name, may_export_to
from pyathina.figure_clipboard import displayed_picture
from pyathina.figure_export import picture_file, write_whole
from pyathina.formatting import compact_number, in_units, no_unit, parse_finite, unit_inverted
from pyathina.graph_look import ImageLook
from pyathina.icons import icon
from pyathina.image_operations import (
    angle_period,
    average_stack,
    circular_block_mean,
    circular_mean_record,
    rotate_axes,
    select_stack_layers,
)
from pyathina.image_rois import AreaOnImage, PathOnImage
from pyathina.info_cursor import ImageReadout, InfoCursor, insert_bar_after
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY
from pyathina.models import ImageStack, layers_counted, pixel_places, place_on_image
from pyathina.number_boxes import being_typed
from pyathina.settings import app_settings
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.slice_profile_panel import LINE_COLOUR, SliceProfilesPanel
from pyathina.slice_profiles import (
    area_curve,
    averaged_range,
    axis_attrs,
    box_profile,
    distinct_points,
    path_bands,
    path_plane,
    path_vectors,
    row_mean,
    slices_band,
    vectors_mean,
)
from pyathina.theme import apply_plot_theme, tokens
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.ui_features import ElidedLabel, set_spin_box_width
from pyathina.viewer import (
    HistogramLevelControls,
    LookImageAxis,
    VisibleHistogramImageItem,
    build_histogram_row,
    contrast_levels,
    install_layer_wheel_control,
    style_histogram_gradient_ticks,
)

Y_UP_KEY = "slice_viewer/y_up"
# Looks a new viewer starts with. Average and Line width are not among them:
# they change the numbers, which a new dataset should not meet unasked.
PROFILES_KEY = "slice_viewer/profiles"
HISTOGRAMS_KEY = "slice_viewer/histograms"
SAME_CONTRAST_KEY = "slice_viewer/same_contrast"
SIZE_KEY = "slice_viewer/size"
MAX_LINE_WIDTH = 999
MAX_AVERAGE = 999


@dataclass(frozen=True)
class Cut:
    """One view: the axis it is taken across, and the two it shows."""

    axis: str
    across: str  # its horizontal axis
    up: str  # its vertical axis
    colour: str
    # rotate_axes' order that brings the cut's axis to the layers.
    order: str


CUTS = (
    Cut("y", "x", "z", "#2a9d63", "XZY"),
    Cut("x", "y", "z", "#d1495b", "YZX"),
    Cut("z", "x", "y", "#3b7be8", "XYZ"),
)
CUT_OF = {cut.axis: cut for cut in CUTS}
_DIMENSION = {"z": 0, "y": 1, "x": 2}


# ------------------------------------------------------------- the numbers
def slice_values(stack: ImageStack, axis: str, index: int, width: int = 1) -> np.ndarray:
    """The cut across ``axis`` at ``index``, averaged over ``width`` slices:
    rows along the view's vertical axis, columns along its horizontal one.
    Averages are those of Average Stack (of angles the circular mean)."""
    dimension = _DIMENSION[axis]
    data = np.asarray(stack.data)
    first, last = averaged_range(index, width, data.shape[dimension])
    part = np.moveaxis(data, dimension, 0)[first : last + 1]
    if part.shape[0] == 1:
        return part[0]
    period = angle_period(stack)
    if period is not None:
        return circular_block_mean(part, (part.shape[0], 1, 1), period)[0]
    return np.mean(part, axis=0, dtype=complex_data.working_dtype(part.dtype))


def slice_stack(stack: ImageStack, axis: str, index: int, width: int = 1) -> ImageStack:
    """The cut of :func:`slice_values` as a dataset of one image. Its layer
    coordinate is where the cut was taken (the mean of those averaged)."""
    cut = CUT_OF[axis]
    size = stack.data.shape[_DIMENSION[axis]]
    first, last = averaged_range(index, width, size)
    if axis == "z":
        part = select_stack_layers(stack, list(range(first, last + 1)), source_name=stack.name)
    else:
        # Only the slices needed: the whole stack may not fit twice. Its
        # layers are rows then, counted where the views count them.
        few = drawn_stack(stack).data_array.isel({axis: slice(first, last + 1)})
        few = xr.DataArray(
            few.data,
            dims=few.dims,
            coords=few.coords,
            attrs={
                key: value
                for key, value in stack.data_array.attrs.items()
                # Drawn on the layers, not on a cut through them.
                if key not in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY)
            },
        )
        part = rotate_axes(ImageStack.from_xarray(few, name=stack.name, source_path=stack.source_path), cut.order)
        # An axis without a name would take that of its new place.
        for new, old in (("x", cut.across), ("y", cut.up), ("z", axis)):
            attrs = part.data_array.coords[new].attrs
            if not str(attrs.get("long_name", "") or "").strip():
                attrs["long_name"] = axis_name(stack, old)
    if last > first:
        return average_stack(part, whole=stack)
    # Its own copy: part may look into the stack's values.
    result = part.data_array.copy(data=np.array(part.data))
    result.attrs = deepcopy(dict(part.data_array.attrs))
    return ImageStack.from_xarray(result, name=stack.name, source_path=stack.source_path)


def slice_record(stack: ImageStack, axis: str, index: int, width: int) -> dict:
    """What the history keeps of a saved slice."""
    coords = getattr(stack, f"{axis}_coords")
    first, last = averaged_range(index, width, coords.size)
    return {
        "axis": axis,
        "axis_name": axis_name(stack, axis),
        "index": int(index),
        "coordinate": float(coords[int(index)]),
        "axis_units": stack.axis_units(axis),
        "slices": [first, last],
        "slices_averaged": last - first + 1,
        "coordinate_range": [float(coords[first]), float(coords[last])],
        **({} if axis == "z" else counted_layers(stack)),
    }


def counted_layers(stack: ImageStack) -> dict:
    """For the record of what has the layers of ``stack`` along a side of an
    image: their values, where :func:`drawn_stack` counts them."""
    if drawn_stack(stack) is stack:
        return {}
    return {"layer_values": stack.z_coords.tolist(), "layer_values_label": axis_label(stack, "z")}


def drawn_stack(stack: ImageStack) -> ImageStack:
    """``stack`` with the axes its views have. Layers whose z turns back (a
    field run up and down, energies in no order) or is one value count
    there (models.layers_counted). Its
    first and last values bounded the views, with most layers beside values
    that are not theirs; of a loop that closes nothing was seen."""
    if not layers_counted(stack.z_coords):
        return stack
    numbers = xr.DataArray(np.arange(stack.n_images, dtype=np.float64), dims=("z",), attrs={"units": "index", "long_name": "layer"})
    return ImageStack.from_xarray(
        stack.data_array.assign_coords(z=numbers), name=stack.name, source_path=stack.source_path
    )


def axis_name(stack: ImageStack, axis: str) -> str:
    """"kx", "Energy"; "layer" for layers that have no name of their own."""
    name = str(stack.data_array.coords[axis].attrs.get("long_name", "") or "").strip()
    return name or ("layer" if axis == "z" else axis)


def axis_label(stack: ImageStack, axis: str) -> str:
    """"Energy (eV)"."""
    unit = stack.axis_units(axis)
    return f"{axis_name(stack, axis)} ({unit})" if unit else axis_name(stack, axis)


def _decimals(coords: np.ndarray) -> int:
    """Decimals that tell one slice from the next: a tenth of the smallest
    step, below 0 before the decimal point. (Of steps that are not the
    rounding of the numbers.)"""
    steps = np.abs(np.diff(coords))
    largest = np.max(np.abs(coords[np.isfinite(coords)]), initial=0.0)
    steps = steps[np.isfinite(steps) & (steps > 8.0 * np.spacing(largest))]
    if steps.size == 0:
        return 3
    return math.ceil(-math.log10(float(np.min(steps)))) + 1


def coordinate_text(coords: np.ndarray, index: int, unit: str = "") -> str:
    value = float(coords[int(index)])
    largest = float(np.max(np.abs(coords[np.isfinite(coords)]), initial=0.0))
    decimals = _decimals(coords)
    if largest and not 1e-4 <= largest < 1e7:
        # As many digits as tell the slices apart (times of 1.7e9 s, 25 ms apart).
        text = compact_number(value, max(6, math.floor(math.log10(largest)) + 1 + decimals))
    else:
        text = f"{value:.{min(max(0, decimals), 9)}f}"  # (more show where two scans joined differ by rounding)
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        text = "0" if text == "-0" else text
    return f"{text} {unit}".strip()


def number_in(text: str, unit: str = "") -> float | None:
    """The number a value box holds, in ``unit``, that of its axis; behind it
    can stand this unit or another of the same quantity (-300 meV on an axis
    in eV)."""
    words = str(text).split()
    for count in range(len(words), 0, -1):  # 1 234,5 eV
        value = parse_finite(" ".join(words[:count]))
        if value is not None:
            behind = words[count:]
            if behind and parse_finite(behind[0]) is not None:  # another number (1 23)
                return None
            if not behind or no_unit(unit):  # by its number, as a curve without a unit is
                return value
            typed = " ".join(behind)
            if unit_inverted(typed) and unit_inverted(unit):  # 1 1/nm in 1/Å is 1 Å in nm
                value = in_units(value, unit_inverted(unit), unit_inverted(typed))
            else:
                value = in_units(value, typed, unit)
            return None if value is None else float(value)
    return None


# -------------------------------------------------------------- one view
def _dot_icon(colour: str) -> QIcon:
    """The view's dot in its colour; when on, a curve in that colour."""
    result = QIcon()
    for state, size in ((QIcon.State.Off, 16), (QIcon.State.On, 16)):
        pixmap = QPixmap(size * 2, size * 2)
        pixmap.setDevicePixelRatio(2.0)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if state == QIcon.State.Off:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawEllipse(QRectF(2.5, 2.5, 11.0, 11.0))
        else:
            painter.drawPixmap(0, 0, icon("profile", colour, size=size).pixmap(size, size))
        painter.end()
        result.addPixmap(pixmap, QIcon.Mode.Normal, state)
    return result


class _Graphics(pg.GraphicsLayoutWidget):
    """A view's plot; the arrow keys and Page Up/Down belong to the viewer."""

    stepped = pyqtSignal(str, int)
    drawing_key = pyqtSignal(int)  # Esc, ⌫ or Delete

    _KEYS = {
        Qt.Key.Key_Left: ("across", -1),
        Qt.Key.Key_Right: ("across", 1),
        Qt.Key.Key_Up: ("up", 1),
        Qt.Key.Key_Down: ("up", -1),
        Qt.Key.Key_PageUp: ("cut", 1),
        Qt.Key.Key_PageDown: ("cut", -1),
    }

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        keys = (Qt.Key.Key_Escape, Qt.Key.Key_Backspace, Qt.Key.Key_Delete, Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if event.key() in keys and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier):
            self.drawing_key.emit(int(event.key()))
            event.accept()
            return
        step = self._KEYS.get(Qt.Key(event.key()))
        if step is None or event.modifiers() & Qt.KeyboardModifier.AltModifier:
            super().keyPressEvent(event)  # ⌥ and the arrows: cursor A's
            return
        ten = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.stepped.emit(step[0], step[1] * (10 if ten else 1))
        event.accept()


class _DrawingSheet(pg.GraphicsObject):
    """Over a view while something is drawn in it: takes the mouse from all
    that lies there. A drag from where the cuts cross (Γ, say) moved a cut, a
    click on a line drawn before added a point to it."""

    def __init__(self, box: pg.ViewBox, dragged: Callable) -> None:
        super().__init__(box)
        self._dragged = dragged
        self.setZValue(1000)
        self.hide()
        box.sigResized.connect(lambda *_args: self.prepareGeometryChange())

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return self.parentItem().rect()

    def paint(self, *_args) -> None:
        pass

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if not event.isExit():
            event.acceptDrags(Qt.MouseButton.LeftButton)
            # Not accepted when they come: SliceView._mouse_clicked has them.
            event.acceptClicks(Qt.MouseButton.LeftButton)
            event.acceptClicks(Qt.MouseButton.RightButton)

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self._dragged(event)

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        pass


class SliceView(QWidget):
    """One cut: its boxes above, the picture, and its histogram below."""

    index_chosen = pyqtSignal(str, int)  # axis, slice
    value_chosen = pyqtSignal(str, float)  # axis, coordinate in the view
    value_typed = pyqtSignal(str, float)  # axis, value of the dataset's axis
    clicked = pyqtSignal(object, QPointF)
    drawn = pyqtSignal(object, str, QPointF, QPointF, bool)  # view, kind, start, end, done
    path_clicked = pyqtSignal(object, QPointF, bool)  # view, where, a double-click
    hovered = pyqtSignal(object, object)  # this view, a point or None
    range_changed = pyqtSignal(object)
    levels_moved = pyqtSignal(object)
    colours_changed = pyqtSignal(object)
    stepped = pyqtSignal(object, str, int)
    whole_wanted = pyqtSignal()
    menu_wanted = pyqtSignal(object, object)  # this view, where on the screen
    drawing_key = pyqtSignal(int)

    def __init__(self, cut: Cut, side: str | None, parent=None) -> None:
        super().__init__(parent)
        self.cut = cut
        self.side = side  # where its vertical axis is, or None
        self._syncing = False
        self._titles = ("", "", "")
        self.unit = ""  # of the values typed into its box
        self.manual_levels = False  # moved by the user: kept for new slices
        self.values = np.zeros((0, 0))

        # The view's dot: a click docks the profiles along its two lines to
        # it (one view at a time); then it shows a curve.
        self.btn_profile = QToolButton()
        self.btn_profile.setCheckable(True)
        self.btn_profile.setAutoRaise(True)
        self.btn_profile.setIcon(_dot_icon(cut.colour))
        self.btn_profile.setIconSize(QSize(16, 16))
        self.btn_profile.setFixedSize(22, 22)
        self.btn_profile.setToolTip(
            "Click: profiles along this view's two lines, above it and at its side"
        )
        self.title = ElidedLabel("")
        self.title.setMinimumWidth(0)
        self.spin = QSpinBox()
        self.spin.setKeyboardTracking(False)
        set_spin_box_width(self.spin, 66)
        self.edit = QLineEdit()
        # Narrower when room is short: the window never grows for it.
        self.edit.setMinimumWidth(56)
        self.edit.setMaximumWidth(92)
        strip = QHBoxLayout()
        strip.setContentsMargins(2, 0, 2, 0)
        strip.setSpacing(6)
        strip.addWidget(self.btn_profile)
        strip.addWidget(self.title, 100)  # no wider than its text (set_title)
        strip.addWidget(self.spin)
        strip.addWidget(self.edit)
        strip.addStretch(1)

        self.graphics = _Graphics()
        self.graphics.setMinimumSize(120, 140)
        apply_plot_theme(self.graphics)
        self.graphics.ci.layout.setContentsMargins(2, 6, 6, 2)
        sides = ("bottom",) if side is None else (side, "bottom")
        self.plot = self.graphics.addPlot(row=0, col=0, axisItems={name: LookImageAxis(name) for name in sides})
        for name in ("left", "right", "top", "bottom"):
            self.plot.showAxis(name, name in sides)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.box = self.plot.getViewBox()
        self.box.setBorder(pg.mkPen(cut.colour, width=2))
        self._image_rect = QRectF()
        self.look = ImageLook(
            self, self.plot, self.whole_wanted.emit, lambda: self._image_rect, sides=("bottom",) if side is None else ("bottom", side)
        )
        self.look.begin()
        self.image = VisibleHistogramImageItem()
        self.plot.addItem(self.image)
        self.lines: dict[str, pg.InfiniteLine] = {}
        for axis, angle in ((cut.across, 90), (cut.up, 0)):
            colour = CUT_OF[axis].colour
            line = pg.InfiniteLine(
                angle=angle,
                movable=True,
                pen=pg.mkPen(colour, width=2),
                hoverPen=pg.mkPen(colour, width=4),
            )
            line.setZValue(20)
            self.plot.addItem(line)
            line.sigDragged.connect(lambda moved, axis=axis: self._line_dragged(axis, moved))
            self.lines[axis] = line
        # Around each line, filled: the slices averaged in the view cut there
        # (Average); two dashed lines: those a profile along it averages
        # (Line width).
        self.average_bands: dict[str, pg.LinearRegionItem] = {}
        self.width_bands: dict[str, pg.LinearRegionItem] = {}
        for axis, orientation in ((cut.across, "vertical"), (cut.up, "horizontal")):
            colour = QColor(CUT_OF[axis].colour)
            edges = pg.mkPen(colour, width=1.5, dash=[4, 4])
            colour.setAlpha(55)
            for bands, brush, pen in (
                (self.average_bands, pg.mkBrush(colour), pg.mkPen(None)),
                (self.width_bands, pg.mkBrush(None), edges),
            ):
                band = pg.LinearRegionItem(orientation=orientation, movable=False, brush=brush, pen=pen)
                band.setZValue(15)
                band.hide()
                self.plot.addItem(band, ignoreBounds=True)
                bands[axis] = band

        self.hist = pg.HistogramLUTItem(orientation="horizontal")
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image)
        self.hist.setMaximumHeight(98)
        self.graphics.addItem(self.hist, row=1, col=0)
        self.hist.hide()
        self.docked = False
        self.top: pg.PlotItem | None = None  # the docked profiles
        self.dock_side: pg.PlotItem | None = None
        self.drawing: str | None = None  # "line", "path" or "area" while one is drawn
        self.sheet = _DrawingSheet(self.box, self._dragged)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)
        outer.addLayout(strip)
        outer.addWidget(self.graphics, 1)
        self._read_labels: dict = {}

        self.spin.valueChanged.connect(self._spin_changed)
        self.edit.editingFinished.connect(self._value_entered)
        self.graphics.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.graphics.scene().sigMouseMoved.connect(self._mouse_moved)
        self.graphics.stepped.connect(lambda what, by: self.stepped.emit(self, what, by))
        self.graphics.drawing_key.connect(self.drawing_key)
        self._wheel = install_layer_wheel_control(
            self.graphics, lambda by: self.stepped.emit(self, "cut", by)
        )
        self.box.sigRangeChanged.connect(lambda *_args: self._range_moved())
        self.box.sigStateChanged.connect(self._orient_dock)
        self.hist.sigLevelsChanged.connect(lambda *_args: self._levels_changed())
        self.hist.gradient.sigGradientChanged.connect(lambda *_args: self._colours_changed())

    # ---------------------------------------------------------- what moved
    def _line_dragged(self, axis: str, line) -> None:
        if not self._syncing:
            self.value_chosen.emit(axis, float(line.value()))

    def _spin_changed(self, index: int) -> None:
        if not self._syncing:
            self.index_chosen.emit(self.cut.axis, int(index))

    def _value_entered(self) -> None:
        # Also when only left: a value that was not typed stays.
        if self._syncing or not self.edit.isModified():
            return
        self.edit.setModified(False)
        value = number_in(self.edit.text(), self.unit)
        # No number: the box shows the slice again.
        self.value_typed.emit(self.cut.axis, math.nan if value is None else value)

    def _mouse_clicked(self, event) -> None:
        if event.isAccepted():
            # A click the drawn path took (a point added on a segment, the
            # menu of one of its points): the cuts stay, and one menu opens.
            return
        if event.button() == Qt.MouseButton.RightButton:
            if self.box.sceneBoundingRect().contains(event.scenePos()):
                event.accept()
                self.menu_wanted.emit(self, event.screenPos().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.box.sceneBoundingRect().contains(event.scenePos()):
            event.accept()
            if self.drawing == "path":  # one of its points; the cuts stay
                self.path_clicked.emit(self, self.box.mapSceneToView(event.scenePos()), bool(event.double()))
            elif event.double():
                self.whole_wanted.emit()
            else:
                self.clicked.emit(self, self.box.mapSceneToView(event.scenePos()))

    def _mouse_moved(self, position) -> None:
        inside = self.box.sceneBoundingRect().contains(position)
        self.hovered.emit(self, self.box.mapSceneToView(position) if inside else None)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.hovered.emit(self, None)
        super().leaveEvent(event)

    def _range_moved(self) -> None:
        if not self._syncing:
            self.range_changed.emit(self)

    def _levels_changed(self) -> None:
        if not self._syncing:
            self.levels_moved.emit(self)

    def _colours_changed(self) -> None:
        if not self._syncing:
            self.colours_changed.emit(self)

    # ------------------------------------------------------- drawing
    SLOW_CLICK = 5  # pixels of the screen

    def set_drawing(self, tool: str | None) -> None:
        self.drawing = tool
        self.sheet.setVisible(tool is not None)
        # It keeps who takes the next click: asked anew, also when the mouse
        # does not move before it.
        self.graphics.scene().lastHoverEvent = None

    def _dragged(self, event) -> None:
        """A drag while drawing: a line or an area from end to end."""
        start = self.box.mapSceneToView(event.buttonDownScenePos())
        if self.drawing == "path":
            # Only clicks set its points. A slow click of an unsteady hand
            # comes as a drag of a few pixels: it was lost.
            moved = event.scenePos() - event.buttonDownScenePos()
            if event.isFinish() and moved.manhattanLength() <= self.SLOW_CLICK:
                self.path_clicked.emit(self, start, False)
            return
        end = self.box.mapSceneToView(event.scenePos())
        self.drawn.emit(self, self.drawing, start, end, bool(event.isFinish()))

    # ------------------------------------------------- the docked profiles
    DOCK = 96  # the docked graphs' height (above) and width (at the side)
    AXIS = 50  # the width of the axes beside the picture and the graph above
    BOTTOM = 46  # the height of the axes under the picture and the side graph

    def outer_side(self) -> str:
        """Where the side graph goes: outside the axis of the view."""
        return "left" if self.side == "left" else "right"

    def _dock_graphs(self) -> None:
        if self.top is not None:
            return
        self.top, self.dock_side = pg.PlotItem(), pg.PlotItem()
        for graph in (self.top, self.dock_side):
            graph.hideButtons()
            graph.setMenuEnabled(False)
            for name in ("left", "right", "top", "bottom"):
                graph.showAxis(name, False)
        self.top.setXLink(self.plot)
        self.dock_side.setYLink(self.plot)
        pen = pg.mkPen(tokens().plot_fg, width=1.2)
        self.top_curve = self.top.plot([], [], pen=pen)
        self.side_curve = self.dock_side.plot([], [], pen=pen)
        self.top_mark = pg.InfiniteLine(angle=90, movable=False)
        self.side_mark = pg.InfiniteLine(angle=0, movable=False)
        self.top.addItem(self.top_mark, ignoreBounds=True)
        self.dock_side.addItem(self.side_mark, ignoreBounds=True)
        self.top.setFixedHeight(self.DOCK)
        self.dock_side.setFixedWidth(self.DOCK)
        value_side = self.side or "right"
        self.top.showAxis(value_side, True)
        self.top.getAxis(value_side).setWidth(self.AXIS)
        self.dock_side.showAxis("bottom", True)
        self.dock_side.getAxis("bottom").setHeight(self.BOTTOM)
        # Too narrow for numbers: the shape, its values in the column and the views.
        self.dock_side.getAxis("bottom").setStyle(showValues=False)
        self.top.getAxis(value_side).setTickDensity(0.6)
        self.dock_side.invertX(self.outer_side() == "left")
        self.box.sigResized.connect(lambda *_args: self._even_docked())

    def refresh_look(self) -> None:
        """Colours of the current appearance for the docked curves."""
        if self.top is not None:
            pen = pg.mkPen(tokens().plot_fg, width=1.2)
            self.top_curve.setPen(pen)
            self.side_curve.setPen(pen)

    def set_docked(self, docked: bool) -> None:
        """Show or take away the two profiles docked to the view; the
        picture gives up the room."""
        docked = bool(docked)
        if docked == self.docked:
            return
        self.docked = docked
        ci = self.graphics.ci
        for item in (self.plot, self.hist, self.top, self.dock_side):
            if item is not None and item in ci.items:
                ci.removeItem(item)
        value_side = self.side or "right"
        if docked:
            self._dock_graphs()
            if self.side is None:  # an empty axis as wide as the top graph's
                self.plot.showAxis("right", True)
                self.plot.getAxis("right").setStyle(showValues=False)
            self.plot.getAxis(value_side).setWidth(self.AXIS)
            self.plot.getAxis("bottom").setHeight(self.BOTTOM)
            self._orient_dock()
            picture = 1 if self.outer_side() == "left" else 0
            ci.addItem(self.top, row=0, col=picture)
            ci.addItem(self.plot, row=1, col=picture)
            ci.addItem(self.dock_side, row=1, col=1 - picture)
            ci.addItem(self.hist, row=2, col=0, colspan=2)
            self._even_docked()
        else:
            if self.side is None:
                self.plot.showAxis("right", False)
            self.plot.getAxis(value_side).setWidth(None)
            self.plot.getAxis("bottom").setHeight(None)
            ci.addItem(self.plot, row=0, col=0)
            ci.addItem(self.hist, row=1, col=0)

    def _even_docked(self) -> None:
        """The docked graphs end where the picture does, whose numbers may
        have more room (the Axis dialog): else a curve lay beside other rows."""
        if not self.docked:
            return
        left, top, right, below = self.plot.layout.getContentsMargins()
        self.top.layout.setContentsMargins(left, 1, right, 1)
        self.dock_side.layout.setContentsMargins(1, top, 1, below)
        value_side = self.side or "right"
        self.top.getAxis(value_side).setWidth(self.plot.getAxis(value_side).maximumWidth())
        self.dock_side.getAxis("bottom").setHeight(self.plot.getAxis("bottom").maximumHeight())

    def show_docked(self, top, side, *, top_mark, side_mark) -> None:
        """The curves: ``top`` = (x, values) along the horizontal line,
        ``side`` = (y, values) along the vertical one; each mark (value,
        colour) is where the other line crosses."""
        if self.top is None:
            return
        self.top_curve.setData(*(np.asarray(part, dtype=np.float64) for part in top))
        values, ys = (np.asarray(part, dtype=np.float64) for part in (side[1], side[0]))
        self.side_curve.setData(values, ys)
        for line, graph, (value, colour), border in (
            (self.top_mark, self.top, top_mark, side_mark[1]),
            (self.side_mark, self.dock_side, side_mark, top_mark[1]),
        ):
            line.setPen(pg.mkPen(colour, width=1.5))
            line.setValue(float(value))
            # The frame in the colour of the line the curve runs along.
            graph.getViewBox().setBorder(pg.mkPen(border, width=1.5))
        self.top.enableAutoRange(axis="y")
        self.dock_side.enableAutoRange(axis="x")

    @staticmethod
    def show_band(band: pg.LinearRegionItem, span: tuple[float, float] | None) -> None:
        """Show ``band`` over the slices ``span``, or not at all."""
        band.setVisible(span is not None)
        if span is not None:
            band.setRegion(span)

    def _orient_dock(self, *_args) -> None:
        """The docked graphs run as the picture does."""
        if self.top is not None:
            self.top.invertX(self.box.xInverted())
            self.dock_side.invertY(self.box.yInverted())

    # --------------------------------------------------------- what is shown
    def set_title(self, shown: str, where: str) -> None:
        """"Energy–kx at ky", or where there is little room "at ky" or "ky":
        what the view shows is on its axes too."""
        self._titles = (f"{shown} at {where}", f"at {where}", where)
        self.title.setToolTip(self._titles[0])
        self._fit_title()

    def _fit_title(self) -> None:
        room = self.width() - self.spin.width() - self.edit.width() - self.btn_profile.width() - 4 * 6 - 4
        for text in self._titles:
            width = self.title.fontMetrics().horizontalAdvance(text) + 4
            if width <= room:
                break
        self.title.setMaximumWidth(width)
        self.title.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit_title()

    def show_image(self, values: np.ndarray, across: np.ndarray, up: np.ndarray, rect: QRectF) -> None:
        self._syncing = True
        try:
            self.values = values
            levels = self.image.getLevels()
            # With levels: without, pyqtgraph sets its own.
            self.image.setImage(
                values, autoLevels=False, levels=(0.0, 1.0) if levels is None else tuple(levels)
            )
            self.image.setRect(rect)
            self.image.set_axes(across, up)
            self._image_rect, self._coords = QRectF(rect), (across, up)
        finally:
            self._syncing = False
        self.look.image_changed()

    def make_cursor(self) -> InfoCursor:
        """Cursor A on this view, in the view's colour: the lines in it have
        the colours of the other two."""
        cursor = InfoCursor(
            self.plot,
            image_source=self._readout,
            keys_widget=self,
            bar_parent=self,
            color=self.cut.colour,
        )
        insert_bar_after(self.layout(), self.graphics, cursor.bar)
        self.image.sigImageChanged.connect(cursor.schedule_refresh)
        return cursor

    def _readout(self) -> ImageReadout | None:
        if self.values.size == 0:
            return None
        across, up = self._coords
        return ImageReadout(
            image=self.values, x=across, y=up, rect=self._image_rect,
            extra=[f"{self._titles[1]} {self.edit.text()}"], short_digits=5, value_alone=True, **self._read_labels,
        )

    def set_levels(self, low: float, high: float) -> None:
        self._syncing = True
        try:
            self.hist.setLevels(low, high)
        finally:
            self._syncing = False

    def set_colours(self, colormap: pg.ColorMap) -> None:
        self._syncing = True
        try:
            self.hist.gradient.setColorMap(colormap)
        finally:
            self._syncing = False

    def set_range(self, axis: str, low: float, high: float) -> None:
        self._syncing = True
        try:
            if axis == self.cut.across:
                self.box.setXRange(low, high, padding=0)
            elif axis == self.cut.up:
                self.box.setYRange(low, high, padding=0)
        finally:
            self._syncing = False

    def shown_range(self, axis: str) -> tuple[float, float]:
        ranges = self.box.viewRange()
        low, high = ranges[0] if axis == self.cut.across else ranges[1]
        return float(low), float(high)

    def side_width(self) -> int:
        """Room beside the picture: its axis, and the docked side graph."""
        width = 0 if self.side is None else int(self.plot.getAxis(self.side).width())
        if self.docked:
            width += self.DOCK + int(self.graphics.ci.layout.horizontalSpacing())
            if self.side is None:
                width += int(self.plot.getAxis("right").width())
        return width


class SliceCursors(QObject):
    """⌘I in the Slice Viewer: a cursor A on each view, shown and hidden
    together. They read the slices and leave the cuts where they are."""

    def __init__(self, views, parent=None, graphs=()) -> None:
        super().__init__(parent)
        self.cursors = {view.cut.axis: view.make_cursor() for view in views}
        # And one on each curve of the Profiles column.
        for number, (graph, page) in enumerate(graphs):
            cursor = InfoCursor(graph.getPlotItem(), keys_widget=graph, bar_parent=page)
            insert_bar_after(page.layout(), graph, cursor.bar)
            self.cursors[f"graph{number}"] = cursor
        for cursor in self.cursors.values():
            cursor.hidden.connect(self.hide)  # the × of any bar

    def is_shown(self) -> bool:
        return any(cursor.is_shown() for cursor in self.cursors.values())

    def show(self) -> None:
        for cursor in self.cursors.values():
            cursor.show()

    def hide(self) -> None:
        for cursor in self.cursors.values():
            cursor.hide()

    def toggle(self) -> None:
        self.hide() if self.is_shown() else self.show()


# ------------------------------------------------------------- the window
class SliceViewerWindow(QMainWindow):
    """A stack in three linked cuts. One window for each dataset."""

    save_requested = pyqtSignal(str, list, int)  # item, [(axis, index)], width
    profile_save_requested = pyqtSignal(str, str)  # item, which profile (profile_data)
    scaling_requested = pyqtSignal(str)
    closed = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        name: str = "",
        layer: int = 0,
        colormap: pg.ColorMap | None = None,
        mean_sigma: bool = True,
        source: Callable[[], tuple[str, ImageStack] | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.name = str(name or stack.name)
        # The dataset's stack, and as the views draw it (drawn_stack): the
        # same one but for layers whose z turns back.
        self.dataset = self.stack = stack
        # The dataset as it is now (its name and data), None when it is gone.
        self._source = source
        # The files the experiment's data were loaded from (the main window
        # says which): Export graphics never writes onto one.
        self.source_files: Callable[[], list] = lambda: []
        self._mean_sigma = bool(mean_sigma)
        self._busy = False
        self.indices = {"x": stack.data.shape[2] // 2, "y": stack.data.shape[1] // 2, "z": int(layer)}
        size = app_settings().value(SIZE_KEY, None)
        try:
            width, height = (int(value) for value in str(size).split("x"))
        except ValueError:
            width, height = 1180, 600
        self.resize(max(600, min(width, 6000)), max(360, min(height, 4000)))

        self.btn_hist = ToolButton(
            "Hist", "histogram", checkable=True,
            tooltip="Show the histogram, color map and levels of each view",
        )
        self.spin_average = QSpinBox()
        self.spin_average.setRange(1, MAX_AVERAGE)
        self.spin_average.setKeyboardTracking(False)
        self.spin_average.setToolTip(
            "How many neighbouring slices each view averages, around the one\n"
            "chosen (1: that slice alone). The colored bands show them."
        )
        self.chk_same = QCheckBox("Same contrast in all")
        self.chk_same.setToolTip(
            "One pair of levels for the three views, so that their greys compare"
        )
        self.chk_y_up = QCheckBox("y up")
        self.chk_y_up.setChecked(app_settings().value(Y_UP_KEY, False, type=bool))
        self.btn_profiles = ToolButton(
            "Profiles", "profile", checkable=True,
            tooltip="The Profiles column: curves where the cuts cross, along a line, over an area",
        )
        # "Draw …": the column's pages are called Line and Area too.
        back = native_shortcut_text("Backspace")
        leave = (
            "\nEsc leaves drawing and keeps what is there; this button again,\n"
            f"{back} or the trash button of the column removes it"
        )
        self.btn_line = ToolButton(
            "Draw line", "line", checkable=True,
            tooltip="Drag in a view for a straight line: the profile along it, and\n"
            f"the plane under it.{leave}",
        )
        self.btn_path = ToolButton(
            "Draw path", "path", checkable=True,
            tooltip="Click the points of a path in a view, and double-click (or press\n"
            f"Return) at its end; {back} takes the last point back. Then: the profile\n"
            f"along it, and the plane under it.{leave}",
        )
        self.btn_area = ToolButton(
            "Draw area", "rectangle", checkable=True,
            tooltip="Drag in a view for an area: its mean along the view's cut axis."
            f"{leave}",
        )
        self.draw_buttons = {"line": self.btn_line, "path": self.btn_path, "area": self.btn_area}
        self.spin_line_width = QSpinBox()
        self.spin_line_width.setRange(1, MAX_LINE_WIDTH)
        self.spin_line_width.setSuffix(" px")
        self.spin_line_width.setKeyboardTracking(False)
        self.spin_line_width.setToolTip(
            "How many pixels across each profile line are averaged: of a line or\n"
            "path drawn, of a view's profiles and of the crossing curves.\n"
            "(The views themselves have Average.)"
        )
        self.btn_copy = ToolButton(
            "Copy", "copy",
            tooltip="Copy the three views as a picture, with the Profiles column when it shows "
            f"({native_shortcut_text('Ctrl+C')})",
        )
        self.btn_save = ToolButton(
            "Save", "save", primary=True,
            tooltip="Save a slice or a profile as a dataset of its own, with its axes",
        )
        self.save_menu = QMenu(self.btn_save)
        self.btn_save.set_menu(self.save_menu)
        self.save_menu.aboutToShow.connect(self._fill_save_menu)
        toolbar = Toolbar()
        toolbar.add_group(self.btn_hist)
        toolbar.add_group(captioned(self.spin_average, "Average"))
        toolbar.add_group(self.chk_same)
        toolbar.add_group(self.chk_y_up)
        toolbar.add_group(self.btn_profiles)
        toolbar.add_group(*self.draw_buttons.values(), captioned(self.spin_line_width, "Line width"))
        toolbar.add_end(self.btn_copy, self.btn_save)
        self.toolbar = toolbar

        self.views = {
            "y": SliceView(CUT_OF["y"], "left"),
            "x": SliceView(CUT_OF["x"], None),
            "z": SliceView(CUT_OF["z"], "right"),
        }
        self.btn_auto = QPushButton("Auto")
        self.btn_auto.setToolTip("Levels from the lowest to the highest value of each slice")
        self.btn_sigma = QPushButton("µ±3σ")
        self.btn_sigma.setToolTip("Levels at the mean ± three sigma of each slice")
        # Shown while the three share their levels, which they then are.
        self.level_controls = HistogramLevelControls(
            *(view.hist for view in self.views.values()),
            parent=self,
            on_apply=lambda *_levels: self._levels_typed(),
            together=lambda: True,
        )
        controls = self.level_controls
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_auto, self.btn_sigma),
            low=(controls.lbl_low, controls.edit_low),
            high=(controls.lbl_high, controls.edit_high),
        )
        self._columns = QHBoxLayout()
        self._columns.setSpacing(8)
        for view in self.views.values():
            self._columns.addWidget(view, 1)
        self.panel = SliceProfilesPanel()
        self.panel.hide()
        self._columns.addWidget(self.panel, 0)
        # What is drawn: the view it is in and its ROI; and what came of it.
        self.line_roi: pg.LineSegmentROI | None = None
        self.area_roi: pg.RectROI | None = None
        self.line_view: SliceView | None = None
        self.line_band: QGraphicsPathItem | None = None  # its width
        self.band_corners: list = []  # of each segment, as drawn
        self._pending: list[tuple[float, float]] = []  # a path being clicked
        self._first_point: pg.ScatterPlotItem | None = None  # while it is the only one
        self._path_begun = False  # the line shown is the path being clicked
        self.path_names: list[str] = []
        self._named_points: list[tuple[float, float]] = []  # the path's, when last seen
        self._pending_view: SliceView | None = None
        self._path_labels: list = []
        self.area_view: SliceView | None = None
        self._line: tuple | None = None  # line_plane's result
        self._line_vectors: np.ndarray | None = None  # of a map of angles
        self._area: np.ndarray | None = None
        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 4)
        outer.setSpacing(5)
        outer.addWidget(toolbar)
        outer.addWidget(self.histogram_row)
        outer.addLayout(self._columns, 1)
        self.readout = ElidedLabel("")
        self.readout.setMinimumWidth(0)
        outer.addWidget(self.readout)
        self.setCentralWidget(central)
        # Equally wide pictures, whatever room the numbers beside two take.
        self._even_timer = QTimer(self)
        self._even_timer.setSingleShot(True)
        self._even_timer.setInterval(0)
        self._even_timer.timeout.connect(self._even_out)

        for view in self.views.values():
            view.index_chosen.connect(self.set_index)
            view.value_chosen.connect(self.set_value)
            view.value_typed.connect(self.set_own_value)
            view.clicked.connect(self._view_clicked)
            view.hovered.connect(self._view_hovered)
            view.range_changed.connect(self._view_ranged)
            view.levels_moved.connect(self._view_levels_moved)
            view.colours_changed.connect(self._view_colours_changed)
            view.stepped.connect(self._view_stepped)
            view.whole_wanted.connect(self.show_everything)
            view.look.changed.connect(self._even_timer.start)
            view.drawn.connect(self._drawn)
            view.path_clicked.connect(self._path_clicked)
            view.menu_wanted.connect(self._view_menu)
            view.drawing_key.connect(self.drawing_key)
            view.btn_profile.toggled.connect(lambda on, view=view: self._dock_toggled(view, on))
        self.btn_profiles.toggled.connect(self._show_panel)
        for tool, button in self.draw_buttons.items():
            button.toggled.connect(lambda on, tool=tool: self._draw_toggled(tool, on))
            button.clicked.connect(lambda on, tool=tool: self._draw_pressed(tool, on))
        self.spin_line_width.valueChanged.connect(lambda _width: self._width_changed())
        self.panel.mode_chosen.connect(self._mode_chosen)
        self.panel.cut_dragged.connect(self.set_own_value)
        self.panel.plane_dragged.connect(self.set_value)
        self.panel.remove_requested.connect(self.remove_drawn)
        self.panel.names_changed.connect(self._names_changed)
        self.btn_hist.toggled.connect(self._show_histograms)
        self.btn_auto.clicked.connect(lambda: self.auto_contrast(mean_sigma=False))
        self.btn_sigma.clicked.connect(lambda: self.auto_contrast(mean_sigma=True))
        self.spin_average.valueChanged.connect(lambda _width: self._show_slices())
        self.chk_same.toggled.connect(self._same_contrast_toggled)
        self.chk_y_up.toggled.connect(self._y_up_toggled)
        self.btn_copy.clicked.connect(self.copy_views)
        if colormap is not None:
            for view in self.views.values():
                view.set_colours(colormap)
        self._take_stack(stack, self.name)
        # As the viewer before was left.
        settings = app_settings()
        self.chk_same.setChecked(settings.value(SAME_CONTRAST_KEY, False, type=bool))
        self.btn_hist.setChecked(settings.value(HISTOGRAMS_KEY, False, type=bool))
        self.btn_profiles.setChecked(settings.value(PROFILES_KEY, False, type=bool))
        self.chk_same.toggled.connect(lambda on: app_settings().setValue(SAME_CONTRAST_KEY, bool(on)))
        self.btn_hist.toggled.connect(lambda on: app_settings().setValue(HISTOGRAMS_KEY, bool(on)))
        self.btn_profiles.toggled.connect(lambda on: app_settings().setValue(PROFILES_KEY, bool(on)))

    # ------------------------------------------------------------ the data
    def _take_stack(self, stack: ImageStack, name: str) -> None:
        """Show ``stack`` from now on: the slices stay where they are, as far
        as it has them."""
        before, drawn_before = self.dataset, self.stack
        self.dataset, self.name = stack, str(name)
        self.stack = stack = drawn_stack(stack)
        self.setWindowTitle(f"Slice viewer — {self.name}")
        names = {axis: axis_name(stack, axis) for axis in "xyz"}
        self.chk_y_up.setText(f"{names['y']} up")
        self.chk_y_up.setToolTip(
            f"{names['y']} grows upwards in the third view; without it downwards, "
            "as in the image windows"
        )
        for axis, view in self.views.items():
            cut = view.cut
            size = stack.data.shape[_DIMENSION[axis]]
            self.indices[axis] = int(np.clip(self.indices[axis], 0, size - 1))
            view._syncing = True
            view.spin.setRange(0, size - 1)
            view._syncing = False
            view.spin.setToolTip(f"Slice along {names[axis]}: 0 to {size - 1}")
            view.edit.setToolTip(f"{axis_label(self.dataset, axis)}: type a value for the nearest slice")
            view.unit = self.dataset.axis_units(axis)
            view.set_title(f"{names[cut.up]}–{names[cut.across]}", axis_name(self.dataset, axis))
            view.plot.setLabel("bottom", axis_label(stack, cut.across))
            view._read_labels = {
                "x_label": names[cut.across],
                "x_units": stack.axis_units(cut.across),
                "y_label": names[cut.up],
                "y_units": stack.axis_units(cut.up),
                "value_label": "|value|" if complex_data.is_complex(stack.data) else "value",
                "value_units": str(stack.data_array.attrs.get("units", "") or ""),
            }
            if view.side is not None:
                view.plot.setLabel(view.side, axis_label(stack, cut.up))
        self._orient()
        other_data = before is not self.dataset
        changed = {
            axis for axis in "xyz"
            if other_data
            and not np.array_equal(getattr(drawn_before, f"{axis}_coords"), getattr(stack, f"{axis}_coords"))
        }
        same_axes = other_data and not changed
        self._line = self._area = self._line_vectors = None  # of the data before
        for view, remove in (
            (self.line_view, self._remove_line),
            (self._pending_view, self._forget_path_begun),
            (self.area_view, lambda: self.remove_drawn("area")),
        ):
            # Drawn on the axes before (Change Scaling, a crop): at those
            # numbers the line would lie somewhere else, or nowhere. Energies
            # calibrated, or layers taken out, leave a path through kx and ky
            # where it is: it went with the names typed for its points.
            if changed and (view is None or changed & {view.cut.across, view.cut.up}):
                remove()
        self._show_slices()
        if not same_axes:
            self.show_everything()

    def refresh_source(self) -> None:
        """The dataset was renamed or its data replaced (processing, another
        chunk of 4D data): show it as it is now."""
        current = self._source() if self._source is not None else None
        if current is None:
            return
        name, stack = current
        if stack is self.dataset:
            # Renamed only: the data, their axes and the zoom stay (taking
            # the stack again showed every axis whole).
            if name != self.name:
                self.name = str(name)
                self.setWindowTitle(f"Slice viewer — {self.name}")
            return
        if stack is None or stack.is_empty:
            self.close()
            return
        self._take_stack(stack, name)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh_source()

    def average_width(self) -> int:
        return int(self.spin_average.value())

    # ------------------------------------------------------- where the cuts are
    def set_index(self, axis: str, index: int) -> None:
        size = self.stack.data.shape[_DIMENSION[axis]]
        index = int(np.clip(int(index), 0, size - 1))
        changed = index != self.indices[axis]
        self.indices[axis] = index
        if changed:
            self._show_slice(axis)
        self._show_positions()

    def set_value(self, axis: str, value: float) -> None:
        """The slice nearest to ``value`` (a line lies on its slice)."""
        if math.isfinite(value):
            self.set_index(axis, self.stack.coord_to_nearest_index(axis, value))
        else:
            self._show_positions()

    def set_own_value(self, axis: str, value: float) -> None:
        """The slice nearest to ``value`` of the dataset's own axis: typed, or
        of a mark dragged on a curve. Of a field run up and down, or an energy
        measured with circular plus and minus, two layers can have it: the
        one nearer to the slice shown."""
        coords = self._own_coords(axis)
        if not math.isfinite(value) or not np.isfinite(coords).any():
            self.set_value(axis, value)
            return
        nearest = np.flatnonzero(coords == coords[np.nanargmin(np.abs(coords - value))])
        self.set_index(axis, int(nearest[np.argmin(np.abs(nearest - self.indices[axis]))]))

    def _view_clicked(self, view: SliceView, point: QPointF) -> None:
        self.set_value(view.cut.across, float(point.x()))
        self.set_value(view.cut.up, float(point.y()))

    def _view_stepped(self, view: SliceView, what: str, by: int) -> None:
        axis = {"across": view.cut.across, "up": view.cut.up, "cut": view.cut.axis}[what]
        coords = getattr(self.stack, f"{axis}_coords")
        if what != "cut":  # the way it goes on the screen
            if coords[0] > coords[-1]:
                by = -by
            if view.box.yInverted() if what == "up" else view.box.xInverted():
                by = -by
        self.set_index(axis, self.indices[axis] + by)

    def _show_positions(self) -> None:
        self._show_profiles()
        for axis, view in self.views.items():
            index = self.indices[axis]
            view._syncing = True
            try:
                if not being_typed(view.spin):
                    view.spin.setValue(index)
                if not being_typed(view.edit):
                    view.edit.setText(
                        coordinate_text(self._own_coords(axis), index, self.dataset.axis_units(axis))
                    )
                    view.edit.setModified(False)
                    view.edit.setCursorPosition(0)
                for other, line in view.lines.items():
                    line.setValue(float(pixel_places(getattr(self.stack, f"{other}_coords"))[self.indices[other]]))
            finally:
                view._syncing = False
        self._view_hovered(None, None)

    def _view_hovered(self, view: SliceView | None, point) -> None:
        """The line below the views: while drawing, what to do; else the
        value under the mouse, or the one where the lines cross."""
        if self.drawing() is not None:
            self.readout.setText(self._drawing_hint())
            return
        at = dict(self.indices)
        if view is not None and point is not None:
            for axis, value in ((view.cut.across, point.x()), (view.cut.up, point.y())):
                at[axis] = self.stack.coord_to_nearest_index(axis, float(value))
        names = [
            f"{axis_name(self.dataset, axis)} "
            + coordinate_text(self._own_coords(axis), at[axis], self.dataset.axis_units(axis))
            for axis in "xyz"
        ]
        value = np.asarray(self.stack.data)[at["z"], at["y"], at["x"]]
        magnitude = np.iscomplexobj(value)
        if view is not None and point is not None:
            # Under the mouse: what the picture shows there (the mean of the
            # slices it averages; of complex data, its magnitude).
            row, column = at[view.cut.up], at[view.cut.across]
            if row < view.values.shape[0] and column < view.values.shape[1]:
                value = view.values[row, column]
        if magnitude:
            text = f"|value| {compact_number(abs(value), 6)}"
        else:
            text = f"value {compact_number(float(value), 6)}"
        where = "" if view is not None and point is not None else "Where the lines cross: "
        self.readout.setText(f"{where}{',  '.join(names)}:  {text}")

    # ------------------------------------------------------------ the pictures
    def _show_slices(self) -> None:
        for axis in self.views:
            self._show_slice(axis, levels=False)
        self._new_levels(list(self.views))
        self._show_positions()

    def _show_slice(self, axis: str, *, levels: bool = True) -> None:
        view, stack = self.views[axis], self.stack
        values = slice_values(stack, axis, self.indices[axis], self.average_width())
        if np.iscomplexobj(values):
            values = np.abs(values)
        across, up = stack.axis_edges(view.cut.across), stack.axis_edges(view.cut.up)
        rect = QRectF(float(across[0]), float(up[0]), float(across[-1] - across[0]), float(up[-1] - up[0]))
        view.show_image(
            values, getattr(stack, f"{view.cut.across}_coords"), getattr(stack, f"{view.cut.up}_coords"), rect
        )
        if levels:
            self._new_levels([axis])

    def _new_levels(self, axes: list[str]) -> None:
        """Contrast for new slices: each view's own, or one for all; levels
        the user set are kept."""
        if self.chk_same.isChecked():
            if any(view.manual_levels for view in self.views.values()):
                return
            groups = [list(self.views)]
        else:
            groups = [[axis] for axis in axes if not self.views[axis].manual_levels]
        for group in groups:
            values = np.concatenate([self.views[axis].values.ravel() for axis in group])
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue
            low, high = whole_turn_levels(self.stack) or contrast_levels(finite, mean_sigma=self._mean_sigma)
            for axis in group:
                self.views[axis].set_levels(low, high)
        self.level_controls.update_fields()

    def auto_contrast(self, *, mean_sigma: bool) -> None:
        """Levels from every new slice again, after the user moved them."""
        self._mean_sigma = bool(mean_sigma)
        for view in self.views.values():
            view.manual_levels = False
        self._new_levels(list(self.views))

    def _levels_typed(self) -> None:
        for view in self.views.values():
            view.manual_levels = True

    def _view_levels_moved(self, view: SliceView) -> None:
        view.manual_levels = True
        if self.chk_same.isChecked():
            low, high = view.hist.getLevels()
            for other in self.views.values():
                other.manual_levels = True
                if other is not view:
                    other.set_levels(low, high)

    def _same_contrast_toggled(self, _on: bool) -> None:
        for view in self.views.values():
            view.manual_levels = False
        self._new_levels(list(self.views))
        self.level_controls.set_visible(self.btn_hist.isChecked() and self.chk_same.isChecked())

    def _view_colours_changed(self, view: SliceView) -> None:
        colormap = gradient_colormap(view.hist.gradient)
        for other in self.views.values():
            if other is not view:
                other.set_colours(colormap)

    def _show_histograms(self, shown: bool) -> None:
        for view in self.views.values():
            view.hist.setVisible(bool(shown))
        self.level_controls.set_visible(bool(shown) and self.chk_same.isChecked())
        self.histogram_row.setVisible(bool(shown))
        self._even_timer.start()

    def make_info_cursor(self) -> SliceCursors:
        """⌘I (see pyathina.info_cursor): on the views and on the curves of
        the Profiles column."""
        return SliceCursors(self.views.values(), self, self.panel.curve_graphs())

    # -------------------------------------------------------------- the axes
    def _orient(self) -> None:
        self.views["z"].look.set_usually_turned(1, not self.chk_y_up.isChecked())

    def _y_up_toggled(self, up: bool) -> None:
        app_settings().setValue(Y_UP_KEY, bool(up))
        self._orient()

    def show_everything(self) -> None:
        """The whole of every axis, in all views."""
        for axis in "xyz":
            edges = self.stack.axis_edges(axis)
            low, high = float(min(edges[0], edges[-1])), float(max(edges[0], edges[-1]))
            for view in self.views.values():
                view.set_range(axis, low, high)
        for view in self.views.values():
            view.look.put_ranges()  # (the other views follow)
        self._even_timer.start()

    def _view_ranged(self, view: SliceView) -> None:
        """Zoomed or moved: the same part of an axis in every view."""
        if self._busy:
            return
        self._busy = True
        try:
            for axis in (view.cut.across, view.cut.up):
                low, high = view.shown_range(axis)
                for other in self.views.values():
                    if other is not view and axis in (other.cut.across, other.cut.up):
                        other.set_range(axis, low, high)
        finally:
            self._busy = False
        self._even_timer.start()

    def _even_out(self) -> None:
        # The column takes a quarter of the window at most: the views keep room.
        self.panel.setMaximumWidth(int(np.clip(0.24 * self.width(), self.panel.minimumWidth(), 360)))
        sides = {axis: view.side_width() for axis, view in self.views.items()}
        room = sum(view.width() for view in self.views.values()) - sum(sides.values())
        picture = max(40, room // 3)
        for position, axis in enumerate(self.views):
            stretch = picture + sides[axis]
            if abs(self._columns.stretch(position) - stretch) > 2:
                self._columns.setStretch(position, stretch)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._even_timer.start()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._even_timer.start()

    # ----------------------------------------------------------- the profiles
    def line_width(self) -> int:
        return int(self.spin_line_width.value())

    def _range(self, axis: str, width: int) -> tuple[int, int]:
        """The slices of ``axis`` that ``width`` around its cut takes."""
        return averaged_range(self.indices[axis], width, self.stack.data.shape[_DIMENSION[axis]])

    def _coords(self, axis: str) -> np.ndarray:
        return getattr(self.stack, f"{axis}_coords")

    def _coord(self, axis: str) -> float:
        return float(self._coords(axis)[self.indices[axis]])

    def _own_coords(self, axis: str) -> np.ndarray:
        """The dataset's own values: a curve can be drawn over a z that turns
        back (a loop), the views count its layers."""
        return getattr(self.dataset, f"{axis}_coords")

    def _own_coord(self, axis: str) -> float:
        return float(self._own_coords(axis)[self.indices[axis]])

    def _where(self, axes, *, units: bool = True) -> str:
        """"kx -0.34 1/Å, ky 0.1 1/Å"; without units where room is short."""
        return ", ".join(
            f"{axis_name(self.dataset, axis)} "
            + coordinate_text(self._own_coords(axis), self.indices[axis], self.dataset.axis_units(axis) if units else "")
            for axis in axes
        )

    @staticmethod
    def _shown(values: np.ndarray) -> np.ndarray:
        return np.abs(values) if np.iscomplexobj(values) else values

    @staticmethod
    def _label(attrs: dict) -> str:
        name, unit = str(attrs.get("long_name") or ""), str(attrs.get("units") or "")
        return f"{name} ({unit})" if unit else name

    def _show_profiles(self) -> None:
        self._show_bands()
        self._show_docked()
        if self.panel.isHidden():
            return
        mode = self.panel.mode()
        if mode == "crossing":
            self._show_crossing()
        elif mode == "line":
            self._show_line()
        else:
            self._show_area()

    def _show_bands(self) -> None:
        """What is averaged, on the lines. Filled: the Average slices of the
        view that is cut there. Dashed: the Line width of the profiles along
        the lines (the docked view's two, or all of them for the crossing
        curves). And the band of a drawn line."""
        average, width = self.average_width(), self.line_width()
        crossing = not self.panel.isHidden() and self.panel.mode() == "crossing"
        for view in self.views.values():
            for axis in view.lines:
                for band, count, used in (
                    (view.average_bands[axis], average, True),
                    (view.width_bands[axis], width, view.docked or crossing),
                ):
                    span = slices_band(self.stack, axis, *self._range(axis, count)) if used and count > 1 else None
                    view.show_band(band, span)
        self._show_line_band()

    def _show_drawn(self) -> None:
        """What is drawn shows while the Profiles column does, which has what
        came of it."""
        for roi in (self.line_roi, self.area_roi):
            if roi is not None:
                roi.setVisible(not self.panel.isHidden())

    def _show_line_band(self) -> None:
        if self.line_band is None:
            return
        width = self.line_width()
        self.line_band.setVisible(width > 1 and not self.panel.isHidden())
        self.band_corners = []
        if width > 1:
            cut = self.line_view.cut
            self.band_corners = path_bands(self.stack, cut.across, cut.up, self.line_points(), width)
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            for corners in self.band_corners:
                path.addPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
                path.closeSubpath()
            self.line_band.setPath(path)
        self._show_path_labels()

    def _show_path_labels(self) -> None:
        """The points of a path, numbered or by the names given; a plain
        line has none."""
        for label in self._path_labels:
            if label.scene() is not None:
                label.scene().removeItem(label)
        self._path_labels = []
        if self.line_roi is None or self.panel.isHidden():
            return
        points = self.line_points()
        names = self.point_names(len(points))
        if len(points) == 2 and not self.path_names:
            return
        for (x, y), name in zip(points, names):
            label = pg.TextItem(name, color=LINE_COLOUR, anchor=(1.2, 1.1))
            label.setZValue(31)
            self.line_view.plot.addItem(label, ignoreBounds=True)
            label.setPos(x, y)
            self._path_labels.append(label)

    def point_names(self, count: int) -> list[str]:
        """The names of a path's points: those typed in the column, the
        rest numbered."""
        return [self.path_names[i] if i < len(self.path_names) else str(i + 1) for i in range(count)]

    def _names_changed(self, names: list) -> None:
        self.path_names = [str(name) for name in names]
        self._show_path_labels()
        if not self.panel.isHidden() and self.panel.mode() == "line":
            self._show_line()

    # Docked to one view: along its two lines.
    def docked_view(self) -> SliceView | None:
        return next((view for view in self.views.values() if view.docked), None)

    def _dock_toggled(self, view: SliceView, on: bool) -> None:
        if on:
            for other in self.views.values():
                if other is not view and other.btn_profile.isChecked():
                    other.btn_profile.setChecked(False)
        view.set_docked(on)
        self._show_bands()
        self._show_docked()
        self._even_timer.start()

    def docked_profiles(self, view: SliceView) -> dict[str, np.ndarray]:
        """Along the view's horizontal line (its across axis) and its
        vertical one (its up axis): as the view, the Average slices of its
        cut; Line width slices across each line."""
        cut, width = view.cut, self.line_width()
        average = self._range(cut.axis, self.average_width())
        return {
            cut.across: box_profile(self.stack, cut.across, {cut.axis: average, cut.up: self._range(cut.up, width)}),
            cut.up: box_profile(self.stack, cut.up, {cut.axis: average, cut.across: self._range(cut.across, width)}),
        }

    def _show_docked(self) -> None:
        view = self.docked_view()
        if view is None:
            return
        cut, curves = view.cut, self.docked_profiles(view)
        view.show_docked(
            (self._coords(cut.across), self._shown(curves[cut.across])),
            (self._coords(cut.up), self._shown(curves[cut.up])),
            top_mark=(self._coord(cut.across), CUT_OF[cut.across].colour),
            side_mark=(self._coord(cut.up), CUT_OF[cut.up].colour),
        )

    # The Profiles column.
    def _show_panel(self, shown: bool) -> None:
        self.panel.setVisible(bool(shown))
        if not shown:
            self._stop_drawing()
        self._show_drawn()
        self._show_profiles()
        self._even_timer.start()

    def _mode_chosen(self, mode: str) -> None:
        self.panel.set_mode(mode)
        self._show_profiles()

    def crossing_profiles(self) -> dict[str, np.ndarray]:
        """Along each axis where the cuts cross: Line width slices of each
        other axis."""
        width = self.line_width()
        return {
            axis: box_profile(self.stack, axis, {other: self._range(other, width) for other in "xyz" if other != axis})
            for axis in ("z", "x", "y")
        }

    def _show_crossing(self) -> None:
        for axis, values in self.crossing_profiles().items():
            others = [other for other in "xyz" if other != axis]
            self.panel.crossing[axis].show(
                self._own_coords(axis),
                self._shown(values),
                self._own_coord(axis),
                title=f"at {self._where(others, units=False)}",
                tip=f"Along {axis_name(self.dataset, axis)} at {self._where(others)}",
                label=axis_label(self.dataset, axis),
                colour=CUT_OF[axis].colour,
            )

    # Drawn: a line and an area, in any view.
    def drawing(self) -> str | None:
        """"line", "path" or "area" while its button is on."""
        return next((tool for tool, button in self.draw_buttons.items() if button.isChecked()), None)

    def _draw_toggled(self, tool: str, on: bool) -> None:
        if on:
            for other, button in self.draw_buttons.items():
                if other != tool:
                    button.setChecked(False)
            self.btn_profiles.setChecked(True)
            self._mode_chosen("area" if tool == "area" else "line")
            self._path_begun = False
        drawing = self.drawing()
        for view in self.views.values():
            view.set_drawing(drawing)
        self._set_pending([])  # points clicked and left: not part of the next path

    def _draw_pressed(self, tool: str, on: bool) -> None:
        """Its button pressed again, and nothing new was drawn: that takes
        away the one there was (Esc keeps it)."""
        if not on and not self._path_begun:
            self.remove_drawn("area" if tool == "area" else "line")

    def _stop_drawing(self) -> None:
        for button in self.draw_buttons.values():
            button.setChecked(False)

    def _drawing_hint(self) -> str:
        """What to do now, for the line below the views."""
        tool = self.drawing()
        old = self.area_roi if tool == "area" else self.line_roi
        how = {
            "line": "Draw line: drag in a view from end to end.",
            "path": "Draw path: click its points, double-click or Return ends it",
            "area": "Draw area: drag in a view from corner to corner.",
        }[tool]
        if tool == "path":
            if self._pending or old is None:
                return f"{how}, {native_shortcut_text('Backspace')} takes the last point back, Esc leaves."
            how += "."
        if old is None:
            return f"{how} Esc leaves."
        name = "area" if tool == "area" else self._line_kind()
        return f"{how} Esc keeps the {name} that is there, the button again removes it."

    def _line_kind(self) -> str:
        return "path" if len(self.line_points()) > 2 else "line"

    def _view_axes(self, view: SliceView) -> tuple[np.ndarray, np.ndarray]:
        return self._coords(view.cut.across), self._coords(view.cut.up)

    def _on_view(self, view: SliceView, point: QPointF, beyond: float = 0.0) -> QPointF:
        """The point, or where on the view one beside it is drawn (image_rois)."""
        return QPointF(*place_on_image(*self._view_axes(view), point.x(), point.y(), beyond))

    def _drawn(self, view: SliceView, kind: str, start: QPointF, end: QPointF, done: bool) -> None:
        # (The corners of an area reach to the edges, as in the image windows.)
        start, end = (self._on_view(view, point, 0.5 if kind == "area" else 0.0) for point in (start, end))
        if kind == "line":
            self._forget_names()
            self._set_path(view, [(start.x(), start.y()), (end.x(), end.y())])
        else:
            if self.area_view is not view:
                self.remove_drawn("area")
            corner = QPointF(min(start.x(), end.x()), min(start.y(), end.y()))
            size = QPointF(abs(end.x() - start.x()), abs(end.y() - start.y()))
            if self.area_roi is None:
                roi = AreaOnImage(
                    corner, size, axes=lambda: self._view_axes(view), rotatable=False,
                    pen=pg.mkPen(LINE_COLOUR, width=2), hoverPen=pg.mkPen(LINE_COLOUR, width=3),
                )
                roi.setZValue(30)
                view.plot.addItem(roi)
                roi.sigRegionChanged.connect(lambda *_args: self._drawn_moved("area"))
                self.area_roi, self.area_view = roi, view
                self._show_drawn()
                self._drawn_moved("area")
            else:
                self.area_roi.setPos(corner, update=False)
                self.area_roi.setSize(size)
        if done:
            self._stop_drawing()
            self.btn_profiles.setChecked(True)  # what came of it
            self._mode_chosen(kind)

    def _set_path(self, view: SliceView, points) -> None:
        """Show the path through ``points`` (across, up) in ``view``, in
        place of the one there was."""
        points = [(float(x), float(y)) for x, y in points]
        if self.line_view is not view:
            self._remove_line()
        if self.line_roi is None:
            roi = PathOnImage(
                points, axes=lambda: self._view_axes(view), closed=False,
                pen=pg.mkPen(LINE_COLOUR, width=2.5),
                hoverPen=pg.mkPen(LINE_COLOUR, width=4),
                handlePen=pg.mkPen(LINE_COLOUR),
            )
            roi.setZValue(30)
            view.plot.addItem(roi)
            roi.sigRegionChanged.connect(lambda *_args: self._drawn_moved("line"))
            self.line_roi, self.line_view = roi, view
            colour = QColor(LINE_COLOUR)
            colour.setAlpha(70)
            self.line_band = QGraphicsPathItem(view.box.childGroup)
            self.line_band.setBrush(QBrush(colour))
            self.line_band.setPen(QPen(Qt.PenStyle.NoPen))
            self.line_band.setZValue(25)
            self._show_drawn()
        else:
            self.line_roi.blockSignals(True)
            self.line_roi.setAngle(0.0, update=False)  # Option-drag had turned it
            self.line_roi.setPos(0.0, 0.0)
            self.line_roi.setPoints(points)
            self.line_roi.blockSignals(False)
        self._drawn_moved("line")

    def _path_clicked(self, view: SliceView, point: QPointF, double: bool) -> None:
        """Draw path is on and a view was clicked: the next point of the
        path; a double-click is its last."""
        if double:  # (it comes after the click that set its point)
            self.finish_path()
            return
        point = self._on_view(view, point)
        place = (float(point.x()), float(point.y()))
        pending = self._pending if self._pending_view is view else []  # a path lies in one view
        if pending:
            reach = self._click_reach(view)
            if all(abs(new - old) <= near for new, old, near in zip(place, pending[-1], reach)):
                return  # the same place again (a slow double-click): one point
        self._pending_view = view
        self._set_pending([*pending, place])
        if len(self._pending) == 2:
            self._forget_names()  # those of the path this one replaces
        if len(self._pending) >= 2:
            self._set_path(view, self._pending)
            self._path_begun = True

    def _set_pending(self, points: list) -> None:
        """The points clicked so far. The first has no line yet: a square
        shows it."""
        if self._first_point is not None:
            self._first_point.getViewBox().removeItem(self._first_point)
            self._first_point = None
        self._pending = points
        if len(points) == 1:
            self._first_point = pg.ScatterPlotItem(
                *zip(*points), symbol="s", size=9, pen=pg.mkPen(LINE_COLOUR, width=1.5), brush=pg.mkBrush(None)
            )
            self._first_point.setZValue(31)
            self._pending_view.box.addItem(self._first_point, ignoreBounds=True)
        self._view_hovered(None, None)

    def _take_point_back(self) -> None:
        """⌫ while a path is clicked. With no point left it does nothing: one
        ⌫ too many would remove what was drawn before."""
        before, points = self._pending, self._pending[:-1]
        if len(points) >= 2:
            self._set_path(self._pending_view, points)
        elif len(before) == 2:
            self._remove_line()
            self._path_begun = False
        self._set_pending(points)

    @staticmethod
    def _click_reach(view: SliceView) -> tuple[float, float]:
        """How near two clicks are one place: a pixel of the screen, across
        and up (the two axes may be metres and eV)."""
        size = view.box.viewPixelSize()
        return (abs(float(size[0])), abs(float(size[1]))) if size else (0.0, 0.0)

    def _forget_names(self) -> None:
        """A new line or path starts without the names of the one before."""
        self.path_names = []
        self._named_points = []
        self.panel.set_names([])

    def finish_path(self) -> None:
        """End the path being clicked (a double-click, Return); one point is
        none yet."""
        if len(self._pending) >= 2:
            self._stop_drawing()

    def draw_line(self, axis: str, start, end) -> None:
        """A line from ``start`` to ``end`` (across, up) in the view cut
        across ``axis``, as if drawn there."""
        self._drawn(self.views[axis], "line", QPointF(*start), QPointF(*end), True)

    def draw_path(self, axis: str, points) -> None:
        """A path through ``points`` (across, up) in the view cut across
        ``axis``, as if clicked there."""
        view = self.views[axis]
        points = [self._on_view(view, QPointF(*point)) for point in points]
        self._stop_drawing()
        self._forget_names()
        self._set_path(view, [(point.x(), point.y()) for point in points])
        self.btn_profiles.setChecked(True)
        self._mode_chosen("line")

    def draw_area(self, axis: str, corner, size) -> None:
        """An area from ``corner`` (across, up), ``size`` wide and high."""
        x, y = corner
        self._drawn(self.views[axis], "area", QPointF(x, y), QPointF(x + size[0], y + size[1]), True)

    def _names_follow_points(self) -> None:
        """A point added to a named path or removed from it: the names stay
        with their points (the new one gets a "?" to type over)."""
        points = self.line_points() if self.line_roi is not None else []
        before, self._named_points = self._named_points, points
        if not self.path_names or abs(len(points) - len(before)) != 1 or not before:
            return
        longer, shorter = (points, before) if len(points) > len(before) else (before, points)
        # The point without which the longer list is the shorter one. (Each axis
        # by its own span: 1e-8 m can be the whole path, beside 700 eV.)
        span = np.ptp(longer, axis=0)
        span[span == 0.0] = 1.0
        off = [np.sum(np.abs(np.delete(longer, i, axis=0) - shorter) / span) for i in range(len(longer))]
        at = len(off) - 1 - int(np.argmin(off[::-1]))
        names = list(self.path_names)
        if at <= len(names):
            if len(points) > len(before):
                names.insert(at, "?")
            elif at < len(names):
                del names[at]
            self.path_names = names
            self.panel.set_names(names)
            self._show_path_labels()

    def _drawn_moved(self, kind: str) -> None:
        if kind == "line":
            self._names_follow_points()
            self._line = self._line_vectors = None
            self._show_line_band()
            if not self.panel.isHidden() and self.panel.mode() == "line":
                self._show_line()
        else:
            self._area = None
            if not self.panel.isHidden() and self.panel.mode() == "area":
                self._show_area()

    def remove_drawn(self, kind: str) -> None:
        if kind == "line":
            self._remove_line()
            self._forget_path_begun()
            return
        if self.area_roi is not None:
            self.area_view.plot.removeItem(self.area_roi)
        self.area_roi = self.area_view = self._area = None
        self.panel.clear_area()
        self._view_hovered(None, None)

    def _forget_path_begun(self) -> None:
        self._path_begun = False
        self._set_pending([])

    def _remove_line(self) -> None:
        if self.line_roi is not None:
            self.line_view.plot.removeItem(self.line_roi)
            self.line_band.scene().removeItem(self.line_band)
        self.line_roi = self.line_view = self._line = self._line_vectors = self.line_band = None
        self.band_corners = []
        self._forget_names()
        self._show_path_labels()
        self.panel.clear_line()

    def line_points(self) -> list[tuple[float, float]]:
        """The points of the drawn line or path (across, up), in order."""
        places = [self.line_roi.mapToParent(position) for _name, position in self.line_roi.getLocalHandlePositions()]
        return [(float(place.x()), float(place.y())) for place in places]

    def area_bounds(self) -> tuple[float, float, float, float]:
        corner, size = self.area_roi.pos(), self.area_roi.size()
        return float(corner.x()), float(corner.y()), float(size.x()), float(size.y())

    def line_result(self) -> tuple | None:
        """(cut, points, dimension, positions, plane, attrs, marks) of the
        line or path, None without one (or with a path of no length). Of two
        points dragged onto each other, the first."""
        if self.line_roi is None:
            return None
        if self._line is None:
            cut = self.line_view.cut
            points = self.line_points()
            points = [points[i] for i in distinct_points(points)]
            try:
                self._line = (cut, points, *path_plane(self.stack, cut.axis, cut.across, cut.up, points, self.line_width()))
            except ValueError:  # every point at one place
                return None
        return self._line

    def _line_names(self) -> list[str]:
        """The names of the points of :meth:`line_result`."""
        points = self.line_points()
        names = self.point_names(len(points))
        return [names[i] for i in distinct_points(points)]

    def line_profile(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Along the line, what its view shows: the mean of the plane's rows
        of the slices the view averages."""
        result = self.line_result()
        if result is None:
            return None
        cut, points, positions, plane = result[0], result[1], result[3], result[4]
        first, last = self._range(cut.axis, self.average_width())
        period = angle_period(self.stack)
        if period is not None and last > first and self.line_width() > 1:
            # Angles over the width and over the slices: one circular mean
            # of all of them, not a mean of each slice's mean angle.
            if self._line_vectors is None:
                self._line_vectors = path_vectors(
                    self.stack, cut.axis, cut.across, cut.up, points, self.line_width()
                )
            return positions, vectors_mean(self._line_vectors, plane, first, last, period)
        return positions, row_mean(plane, first, last, period)

    def _show_line(self) -> None:
        result = self.line_result()
        if result is None:
            self.panel.clear_line()
            return
        cut, points, _dimension, positions, plane, attrs, marks = result
        _positions, profile = self.line_profile()
        first, last = self._range(cut.axis, self.average_width())
        averaged = f", {last - first + 1} slices" if last > first else ""
        self.panel.show_line(
            positions, self._shown(profile), cut.axis,
            title=f"line at {self._where([cut.axis], units=False)}{averaged}",
            tip=f"Along the line at {self._where([cut.axis])}{averaged}",
            label=self._label(attrs),
        )
        shown = self._shown(plane)
        finite = shown[np.isfinite(shown)]
        levels = contrast_levels(finite, mean_sigma=self._mean_sigma) if finite.size else (0.0, 1.0)
        turn = whole_turn_levels(self.stack)
        self.panel.show_plane(
            positions, shown, self._coords(cut.axis), self._coord(cut.axis),
            axis=cut.axis, colour=cut.colour, label=self._label(attrs),
            cut_label=axis_label(self.stack, cut.axis), levels=turn or levels,
            colours=self.line_view.hist.getLookupTable(n=512, alpha=False) if turn else None,
        )
        # The corners of a path on both graphs; named points label the axis.
        path = len(points) > 2 or bool(self.path_names)
        self.panel.show_marks(marks if path else [], self._line_names() if self.path_names else [])

    def area_result(self) -> tuple | None:
        """(cut, bounds, curve) of the area, None without one."""
        if self.area_roi is None:
            return None
        if self._area is None:
            cut, bounds = self.area_view.cut, self.area_bounds()
            self._area = (cut, bounds, area_curve(self.stack, cut.axis, cut.across, cut.up, bounds))
        return self._area

    def _show_area(self) -> None:
        result = self.area_result()
        if result is None:
            self.panel.clear_area()
            return
        cut, _bounds, curve = result
        self.panel.show_area(
            self._own_coords(cut.axis), self._shown(curve), self._own_coord(cut.axis),
            axis=cut.axis, colour=cut.colour,
            title="mean over the area",
            tip=f"The mean over the area, along {axis_name(self.dataset, cut.axis)}",
            label=axis_label(self.dataset, cut.axis),
        )

    def _width_changed(self) -> None:
        self._line = self._line_vectors = None
        self._show_profiles()

    # What Save offers, and what it saves.
    def profile_entries(self) -> list[tuple[str, str]]:
        """(key, menu text) of the profiles that can be saved now."""
        entries = []
        view = self.docked_view()
        if view is not None:
            for along in (view.cut.across, view.cut.up):
                entries.append((f"dock:{view.cut.axis}:{along}", f"Along {axis_name(self.dataset, along)} in {view.title.toolTip()}"))
        if not self.panel.isHidden() and self.panel.mode() == "crossing":
            for axis in ("z", "x", "y"):
                entries.append((f"cross:{axis}", f"Along {axis_name(self.dataset, axis)} Where the Cuts Cross"))
        # What is drawn, while it shows. (A path without length has no profile.)
        shown = not self.panel.isHidden()
        if shown and self.line_result() is not None:
            entries += [("line", "Line Profile"), ("plane", "Plane under the Line")]
        if shown and self.area_roi is not None:
            entries.append(("area", "Mean over the Area"))
        return entries

    def profile_data(self, key: str) -> dict:
        """What a saved profile holds: its kind, positions, values and their
        attributes, the name's ending, and where it was taken."""
        width, average = self.line_width(), self.average_width()
        place = {
            axis: {"index": int(self.indices[axis]), "coordinate": self._own_coord(axis), "axis_name": axis_name(self.dataset, axis)}
            for axis in "xyz"
        }
        common = {"cuts": place, "average": average, "line_width_px": width, **circular_mean_record(self.stack)}
        counted = counted_layers(self.dataset)

        def along(axis: str, values, geometry: dict) -> dict:
            kind = "z profile" if axis == "z" else "line profile"
            return {
                "kind": kind, "analysis_type": kind.replace(" ", "_"), "dimension": axis,
                "positions": self._own_coords(axis), "values": values, "attrs": axis_attrs(self.dataset, axis),
                "suffix": f"{axis}prof", "geometry": geometry, "parameters": common,
            }

        if key.startswith("dock:"):
            _dock, axis, along_axis = key.split(":")
            view = self.views[axis]
            curves = self.docked_profiles(view)
            cut = view.cut
            other = cut.up if along_axis == cut.across else cut.across
            first, last = self._range(cut.axis, average)
            low, high = self._range(other, width)
            geometry = {
                "type": "slice_viewer_line", "view": axis, "along": along_axis,
                "slices": {cut.axis: [first, last], other: [low, high]},
            }
            return along(along_axis, curves[along_axis], geometry)
        if key.startswith("cross:"):
            axis = key.split(":")[1]
            slices = {other: list(self._range(other, width)) for other in "xyz" if other != axis}
            return along(axis, self.crossing_profiles()[axis], {"type": "slice_viewer_crossing", "along": axis, "slices": slices})
        if key in ("line", "plane"):
            cut, points, dimension, positions, plane, attrs, marks = self.line_result()
            geometry = {
                "type": "slice_viewer_drawn_line", "view": cut.axis, "across": cut.across, "up": cut.up,
                "start": list(points[0]), "end": list(points[-1]), "width_px": width,
                "points": [list(point) for point in points],
                "point_positions": [float(mark) for mark in marks],
                **({"point_names": self._line_names()} if self.path_names else {}),
            }
            if key == "plane":
                return {
                    "kind": "plane profile", "analysis_type": "plane_profile", "dimension": dimension,
                    "positions": positions, "values": plane, "attrs": attrs, "suffix": "pprof",
                    "cut_coords": self._coords(cut.axis), "cut_attrs": axis_attrs(self.stack, cut.axis),
                    "geometry": geometry, "parameters": {**common, **counted},
                }
            first, last = self._range(cut.axis, average)
            geometry["slices"] = {cut.axis: [first, last]}
            return {
                "kind": "line profile", "analysis_type": "line_profile", "dimension": dimension,
                "positions": positions, "values": self.line_profile()[1], "attrs": attrs, "suffix": "lprof",
                "geometry": geometry, "parameters": {**common, **counted},
            }
        if key == "area":
            cut, bounds, curve = self.area_result()
            geometry = {"type": "slice_viewer_area", "view": cut.axis, "across": cut.across, "up": cut.up, "bounds": list(bounds)}
            data = along(cut.axis, curve, geometry)
            data["suffix"] = f"{cut.axis}area"
            data["parameters"] = {**common, "statistic": "mean", "empty_pixels": "left out"}
            return data
        raise KeyError(key)

    def save_profile(self, key: str) -> None:
        self.refresh_source()  # never save of data that were replaced
        self.profile_save_requested.emit(self.item_id, key)

    # ---------------------------------------------------------- what it gives
    def _fill_save_menu(self) -> None:
        self.save_menu.clear()
        for axis, view in self.views.items():
            where = view.edit.text() if not view.edit.isModified() else ""
            action = self.save_menu.addAction(f"{view.title.toolTip()} {where}".rstrip())
            action.triggered.connect(lambda _checked=False, axis=axis: self.save_slices([axis]))
        self.save_menu.addSeparator()
        action = self.save_menu.addAction("All Three")
        action.triggered.connect(lambda _checked=False: self.save_slices(list(self.views)))
        entries = self.profile_entries()
        if entries:
            self.save_menu.addSeparator()
            for key, text in entries:
                action = self.save_menu.addAction(text)
                action.triggered.connect(lambda _checked=False, key=key: self.save_profile(key))

    def save_slices(self, axes: list[str]) -> None:
        self.refresh_source()  # never save of data that were replaced
        self.save_requested.emit(
            self.item_id, [(axis, self.indices[axis]) for axis in axes], self.average_width()
        )

    @staticmethod
    def _picture(graphics, scale: float) -> QImage:
        return displayed_picture(graphics, int(graphics.width() * scale))

    def rendered(self, scale: float = 2.0, *, profiles: bool | None = None) -> QImage:
        """The three views beside each other, as they are shown; with the
        graphs of the Profiles column at their right when it shows (or
        ``profiles`` says so)."""
        pictures = [self._picture(view.graphics, scale) for view in self.views.values()]
        gap = int(self._columns.spacing() * scale)
        width = sum(picture.width() for picture in pictures) + gap * (len(pictures) - 1)
        height = max(p.height() for p in pictures)
        if profiles is None:
            profiles = not self.panel.isHidden()
        column = [self._picture(graph, scale) for graph in self.panel.shown_graphs()] if profiles else []
        if column:
            width += gap + max(picture.width() for picture in column)
            height = max(height, sum(picture.height() for picture in column) + gap * (len(column) - 1))
        whole = QImage(width, height, QImage.Format.Format_ARGB32)
        whole.fill(QColor(tokens().plot_bg))
        painter = QPainter(whole)
        x = 0
        for picture in pictures:
            painter.drawImage(x, 0, picture)
            x += picture.width() + gap
        y = 0
        for picture in column:
            painter.drawImage(x, y, picture)
            y += picture.height() + gap
        painter.end()
        whole.setText("Software", "athina")
        whole.setText("Source", self.name)
        return whole

    def _copied_text(self) -> str:
        return "the three views" + ("" if self.panel.isHidden() else " and the profiles")

    def copy_views(self) -> None:
        image = self.rendered()
        QApplication.clipboard().setImage(image)
        self.readout.setText(f"Copied {self._copied_text()}, {image.width()} × {image.height()} px.")

    def copy_view(self, view: SliceView) -> None:
        image = self._picture(view.graphics, 2.0)
        QApplication.clipboard().setImage(image)
        self.readout.setText(f"Copied {view.title.toolTip()}, {image.width()} × {image.height()} px.")

    def export_graphics(self) -> bool:
        """⇧⌘E, File > Export > Graphics…: the picture Copy makes, as a file."""
        name = file_name(self.name, "slices")
        path, chosen = QFileDialog.getSaveFileName(
            self, "Export graphics", str(export_folder() / f"{name}_slices.png"),
            "PNG (*.png);;TIFF (*.tif *.tiff);;JPEG (*.jpg *.jpeg)",
        )
        if not path:
            return False
        destination = Path(path)
        asked = destination
        if destination.suffix.lower().lstrip(".").encode() not in QImageWriter.supportedImageFormats():
            # No ending, or a dot in the name (my.scan): the type chosen.
            ending = next((end for end in (".tif", ".jpg") if f"*{end}" in chosen), ".png")
            destination = destination.with_name(destination.name + ending)
        # Never onto a file the data came from (the raw stack was replaced
        # by a picture of the views), and another only on a yes.
        if not may_export_to(self, destination, self.source_files(), asked=asked):
            return False
        try:
            write_whole(destination, picture_file(self.rendered(), destination.suffix.lstrip(".")))
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export graphics", f"Could not write {destination.name}: {exc}")
            return False
        app_settings().setValue("export/last_directory", str(destination.parent))
        self.readout.setText(f"Exported {self._copied_text()} to {destination.name}.")
        return True

    # ------------------------------------------------------- keys and menus
    def drawing_key(self, key: int) -> None:
        """Esc leaves drawing. ⌫ or Delete takes back the last point of a
        path being clicked; else it removes what is drawn and shows: of the
        page the column shows, else the line, else the area."""
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_path()
            return
        if key == Qt.Key.Key_Escape:
            self._stop_drawing()
            return
        if self.drawing() == "path":
            self._take_point_back()
            return
        if self.panel.isHidden():
            return
        drawn = {"line": self.line_roi, "area": self.area_roi}
        for kind in sorted(drawn, key=lambda kind: kind != self.panel.mode()):
            if drawn[kind] is not None:
                self.remove_drawn(kind)
                return

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        keys = (Qt.Key.Key_Escape, Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
        if self._pending:
            keys += (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if event.key() in keys and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier):
            self.drawing_key(int(event.key()))
            event.accept()
            return
        super().keyPressEvent(event)

    def _view_menu(self, view: SliceView, where) -> None:
        """Right-click in a view: what the toolbar does, for this view."""
        menu = QMenu(self)
        menu.addAction("Save this slice", lambda: self.save_slices([view.cut.axis]))
        menu.addAction("Copy this view", lambda: self.copy_view(view))
        profiles = menu.addAction("Profiles along its lines")
        profiles.setCheckable(True)
        profiles.setChecked(view.docked)
        profiles.triggered.connect(view.btn_profile.setChecked)
        menu.addSeparator()
        for button in self.draw_buttons.values():
            menu.addAction(button.text(), lambda button=button: button.setChecked(True))
        shown = not self.panel.isHidden()
        if shown and self.line_view is view:
            menu.addAction(f"Remove the {self._line_kind()}", lambda: self.remove_drawn("line"))
        if shown and self.area_view is view:
            menu.addAction("Remove the area", lambda: self.remove_drawn("area"))
        menu.addSeparator()
        menu.addAction("Axis…", view.look.open_dialog)
        menu.addAction("Text…", view.look.open_text_dialog)
        menu.addAction("Change Scaling…", lambda: self.scaling_requested.emit(self.item_id))
        menu.addAction("Show everything", self.show_everything)
        menu.exec(where)

    def copy_figure(self, _preferred=None) -> bool:
        """⌘C: the three views, as the Copy button (it copied one view and
        gave the window a status bar that stayed)."""
        self.copy_views()
        return True

    def refresh_look(self) -> None:
        for view in self.views.values():
            view.refresh_look()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not (self.isMaximized() or self.isFullScreen()):
            app_settings().setValue(SIZE_KEY, f"{self.width()}x{self.height()}")
        self._even_timer.stop()
        self.closed.emit(self)
        super().closeEvent(event)
