"""Image > Stitch Images: images of neighbouring regions as one large map.

The layout the user approved on 2026-12-24: the pieces in a table on the left,
the map on the right. Place All finds the places from what the pieces show;
where that fails they are moved by hand, on the picture or in the table. The
pictures are reduced ones, so that a piece follows the mouse; the numbers are
in :mod:`pyathina.stitching`, and Save Image works on the images themselves.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGraphicsRectItem,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.chunks import ChunkRunCancelled
from pyathina.cursors import wait_cursor
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.formatting import compact_number, no_unit
from pyathina.layer_places import LayersSeen
from pyathina.models import ImageStack
from pyathina.overlay import layer_of, shades
from pyathina.overlay_window import _blue_white_red, _Graph, _ramp
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.settings import app_settings
from pyathina.stitching import (
    ANGLES,
    FACTOR,
    LIGHT,
    LINEAR,
    MEAN,
    MEASURED,
    OFFSET,
    SEARCHED,
    SHARP,
    SIGNED,
    SOFT,
    WAYS,
    Agreement,
    Brightness,
    Layout,
    Match,
    NotStitched,
    Pieces,
    Place,
    Placed,
    Searched,
    agreement,
    brightness,
    checked,
    comparable,
    difference,
    field_of_view,
    layers_side_by_side,
    kind_of,
    misses,
    overlapping,
    pieces_of,
    place_all,
    reduced,
    same_pixels,
    snapped,
    step_for,
    stitched,
    upon_each_other,
    without,
)
from pyathina.theme import apply_plot_theme, set_button_role, set_label_role
from pyathina.ui_features import RefreshingComboBox, wrap_without_widening, show_tick_boxes
from pyathina.viewer import contrast_levels, image_axis_items

_SETTINGS_PREFIX = "stitch_images"
STITCHED, PIECES, DIFFERENCE = VIEWS = ("stitched", "pieces", "difference")
_VIEW_TIPS = {
    STITCHED: "The map as Save Image makes it, reduced where it has more pixels than the screen.",
    PIECES: "Every piece with its number and frame. The selected one lies on top, half transparent; drag it.",
    DIFFERENCE: (
        "Where pieces overlap: the one with the lower number minus the other one. White: they are equal; "
        "red: the first one is higher; blue: the other one."
    ),
}
_WAYS = {
    FACTOR: "One factor for each piece",
    LINEAR: "Factor and offset",
    OFFSET: "One offset for each piece",
    MEASURED: "As measured",
}
_BLENDS = {SOFT: "Soft blend", SHARP: "Sharp seam", MEAN: "Mean"}
PIECE, X, Y, BY, UP, PIN = range(6)
_SHOWN = 700  # pixels of a piece's picture along its longer side
_SHOWN_MAP = 1500  # and of the map's
_UNEVEN = 0.01  # so much of the mean the overlaps may differ from one part to another
_STEPS = 1.0  # per cent: a difference between two sets' factors that is told
_CLOSE = 6.0  # pixels: so near a place, what was measured of it still tells how far off it is


@dataclass(frozen=True)
class Source:
    """A piece: a dataset and which layer of it."""

    item_id: str
    layer: int


@dataclass(frozen=True)
class OtherSet:
    """What else can be stitched with the same places: the same number of
    pieces, or (None) every layer of the pieces themselves."""

    title: str
    sources: tuple[Source, ...] | None


@dataclass(frozen=True)
class Request:
    """A map to be saved."""

    sources: tuple[Source, ...]
    every_layer: bool
    places: tuple[Place, ...]
    settings: dict  # of pyathina.stitching.map_of
    agreement: str  # how well the overlaps agree, as the window says it


@dataclass(frozen=True)
class Start:
    """What the window begins with, when a saved map is opened again."""

    places: tuple[Place, ...]
    way: str
    blend: str
    origin: Place | None  # the values of the axes at the place (0, 0); None: the first piece's own


class _View(pg.ViewBox):
    """The graph's area; dragging a piece moves it."""

    piece_dragged = pyqtSignal(QPointF, bool)  # from where it began, in the graph's units; the first step
    grab: Callable[[QPointF], bool] = staticmethod(lambda _place: False)  # whether a piece is there to be moved
    _moving = False

    def mouseDragEvent(self, event, axis=None) -> None:  # noqa: N802 (pyqtgraph API)
        if event.isStart():
            self._moving = (
                axis is None and event.button() == Qt.MouseButton.LeftButton
                and self.grab(self.mapToView(event.buttonDownPos()))
            )
        if self._moving:
            event.accept()
            moved = self.mapToView(event.pos()) - self.mapToView(event.buttonDownPos())
            self.piece_dragged.emit(moved, event.isStart())
            return
        super().mouseDragEvent(event, axis=axis)

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() == Qt.MouseButton.LeftButton and self.grab(self.mapToView(event.pos())):
            event.accept()
            return
        super().mouseClickEvent(event)


@dataclass
class _Drawn:
    """A piece on the graph."""

    picture: pg.ImageItem
    frame: QGraphicsRectItem
    number: pg.TextItem
    values: np.ndarray  # reduced
    step: int


class StitchImagesWindow(QMainWindow):
    """Pieces of one large map, and the map."""

    closed = pyqtSignal(object)

    def __init__(
        self,
        sources: Sequence[Source],
        parent=None,
        *,
        item_for: Callable[[str], object | None],
        names_for: Callable[[Sequence[Source]], list[str]],
        other_sets: Callable[[Sequence[Source]], list[OtherSet]],
        run: Callable[[Callable, str], object],
        mean_sigma: Callable[[], bool],
        save: Callable[[list[Request]], str],
        order: Callable[[], int],
        start: Start | None = None,
    ) -> None:
        """Raises :class:`~pyathina.stitching.NotStitched` when the pieces do
        not fit together. ``run(work, title)``: the result of
        ``work(progress)``, which takes a while. ``save``: saves these maps
        and says what became of them. ``order``: of the interpolation;
        ``mean_sigma``: whether an automatic contrast is µ ± 3σ."""
        self.sources = tuple(sources)
        self._item_for, self._names_for, self._other_sets = item_for, names_for, other_sets
        self._layers_seen: dict[str, LayersSeen] = {}
        self._follow_layers()
        pieces = self._read(self.sources)
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Stitch Images")
        self._run, self._save, self._order, self._mean_sigma = run, save, order, mean_sigma
        self._about_other = ""  # what is said of the other set
        self._pieces = pieces
        self._broken = ""  # why the pieces cannot be saved any more
        self.places: list[Place] = list(pieces.places if start is None else start.places)
        if start is not None and start.origin is not None:  # here the first piece's own axes count
            by = [(a - b) / size for a, b, size in zip(start.origin, pieces.first_pixel(0), pieces.pixel)]
            self.places = [(round(x + by[0], 2) + 0.0, round(y + by[1], 2) + 0.0) for x, y in self.places]
        # Where the first piece lies when its first pixel has its own values on the axes of the map.
        self._first_at: Place = (0.0, 0.0) if start is None else self.places[0]
        self._map_from: Place = (0.0, 0.0)  # how far the map's axes are from those of the view Pieces
        self.used, self.pinned = set(range(len(self.sources))), set()
        self._undo: list[tuple] = []
        self._redo: list[tuple] = []
        self._matches: dict[tuple[int, int], Match] = {}  # measured on the images themselves
        self._checks: dict[tuple[int, int], tuple[Place, Match | None]] = {}  # on reduced ones, for a shift
        self._contradicting: tuple[Match, ...] = ()
        self._message: tuple[str, bool] = ("", False)  # and whether it is a warning
        self._drag_from: Place = (0.0, 0.0)
        self._selected = 0
        self._others: list[OtherSet] = []
        self.bright = Brightness.as_measured(len(self.sources))
        self.agreement: Agreement | None = None
        self._later = QTimer(self)  # what takes some time, when the pieces lie still
        self._later.setSingleShot(True)
        self._later.setInterval(120)
        self._later.timeout.connect(self.settle)
        self._build()
        self._fill_others()
        self._take(pieces, start)
        self._show_whole()

    # -------------------------------------------------------------- the widgets
    def _build(self) -> None:
        central = QWidget(self)
        across = QHBoxLayout(central)
        across.setContentsMargins(10, 8, 10, 8)
        across.setSpacing(8)
        left_side = QWidget()
        left_side.setFixedWidth(345)
        left = QVBoxLayout(left_side)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)

        self.table = QTableWidget(len(self.sources), 6)
        show_tick_boxes(self.table)
        self.table.setHorizontalHeaderLabels(["Piece", "x (px)", "y (px)", "Factor", "Offset", "Pin"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setToolTip(
            "Untick a piece to leave it out. Double-click a number to type another place. Pin: Place All leaves "
            "this piece where it is."
        )
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(30)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(PIECE, QHeaderView.ResizeMode.Stretch)
        for row in range(len(self.sources)):
            for column in range(6):
                item = QTableWidgetItem("")
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if column in (PIECE, PIN):
                    item.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if column == PIECE else Qt.CheckState.Unchecked)
                else:
                    item.setFlags(flags | Qt.ItemFlag.ItemIsEditable if column in (X, Y) else flags)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.itemChanged.connect(self._table_changed)
        self.table.itemSelectionChanged.connect(self._table_selected)
        # A row clicked: the arrow keys move its piece.
        self.table.clicked.connect(lambda _index: self.graph.setFocus())
        left.addWidget(self.table, stretch=1)

        buttons = QHBoxLayout()
        self.btn_place, self.btn_snap, self.btn_undo, self.btn_redo = (
            QPushButton(text) for text in ("Place All", "Snap This", "Undo", "Redo")
        )
        self.btn_place.setToolTip(
            "Find the places of all pieces from what they show where they overlap, best 15 % or more. Pinned pieces "
            "stay. "
            "A piece that matches no other one stays where it is, and the line below names it."
        )
        self.btn_snap.setToolTip("Put the selected piece on its best place near where it lies now. The others stay.")
        for button, slot in (
            (self.btn_place, self.place_all), (self.btn_snap, self.snap),
            (self.btn_undo, self.undo), (self.btn_redo, self.redo),
        ):
            set_button_role(button, "neutral")
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.clicked.connect(lambda _checked=False, call=slot: call())
            buttons.addWidget(button)
        buttons.addStretch(1)
        left.addLayout(buttons)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)

        choices = QGridLayout()
        choices.setHorizontalSpacing(6)
        choices.setVerticalSpacing(6)
        self.cmb_way, self.cmb_blend, self.cmb_own = QComboBox(), QComboBox(), QComboBox()
        self.cmb_same = RefreshingComboBox(self._fill_others)
        self.cmb_same.setToolTip(
            "Stitch another set with exactly the same places: the other helicity, another energy. A stack with as many "
            "layers as there are pieces, the datasets that are selected in the Data Browser now (as many as pieces, in "
            "the order of their names), or every layer of the pieces themselves."
        )
        self.cmb_own.addItem("The same as above", False)
        self.cmb_own.addItem("Its own, from its overlaps", True)
        self.cmb_own.setToolTip(
            "The same: in each piece the ratio of the two sets stays as it was measured, so an XMCD image of the two "
            "maps "
            "has the values that the pieces have. Its own: when the light changed between the two sets; the line below "
            "says how much this changes."
        )
        self.lbl_own = QLabel("Its factors")
        for row, (label, combo) in enumerate((
            (QLabel("Brightness"), self.cmb_way), (QLabel("Overlap"), self.cmb_blend),
            (QLabel("Same places for"), self.cmb_same), (self.lbl_own, self.cmb_own),
        )):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.activated.connect(lambda _index: self._choices_changed())
            choices.addWidget(label, row, 0)
            choices.addWidget(combo, row, 1)
        choices.setColumnStretch(1, 1)
        left.addLayout(choices)
        self.chk_rim = QCheckBox("Leave out the dark rim")
        self.chk_rim.setToolTip(
            "All pieces have the same dark surroundings, those of a round field of view. Left out, they darken no "
            "other "
            "piece and pull no piece onto another."
        )
        self.chk_rim.toggled.connect(lambda _on: self._rim_changed())
        left.addWidget(self.chk_rim)

        self.lbl_agree, self.lbl_note = plain_label(), plain_label()
        set_label_role(self.lbl_note, "hint")
        for label in (self.lbl_agree, self.lbl_note):
            left.addWidget(wrap_without_widening(label))
        last = QHBoxLayout()
        last.addStretch(1)
        self.btn_save = QPushButton("Save Image")
        self.btn_save.setToolTip("Save the map as a new dataset; with Same places for, one more of the other set.")
        self.btn_save.clicked.connect(lambda _checked=False: self.save())
        set_button_role(self.btn_save, "primary")
        last.addWidget(self.btn_save)
        left.addLayout(last)
        across.addWidget(left_side)

        right = QVBoxLayout()
        right.setSpacing(6)
        top = QHBoxLayout()
        self._view_group = QButtonGroup(self)
        self.view_buttons: dict[str, QPushButton] = {}
        for view in VIEWS:
            button = QPushButton(view.capitalize())
            button.setCheckable(True)
            button.setToolTip(_VIEW_TIPS[view])
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            set_button_role(button, "toggle")
            button.clicked.connect(lambda _checked=False, v=view: self.set_view(v))
            self._view_group.addButton(button)
            self.view_buttons[view] = button
            top.addWidget(button)
        top.addStretch(1)
        self.lbl_opacity, self.lbl_percent = QLabel("Selected piece"), QLabel("60 %")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(60)
        self.slider.setMinimumWidth(50)
        self.slider.setMaximumWidth(110)
        self.slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.slider.setToolTip("How opaque the selected piece is, on top of the others")
        self.slider.valueChanged.connect(lambda _value: self._show_selected())
        self.lbl_percent.setMinimumWidth(self.lbl_percent.fontMetrics().horizontalAdvance("100 %") + 2)
        for widget in (self.lbl_opacity, self.slider, self.lbl_percent):
            top.addWidget(widget)
        right.addLayout(top)

        self.view = _View()
        self.view.grab = self._grabbed
        self.graph = _Graph(viewBox=self.view, axisItems=image_axis_items("left", "bottom"))
        self.graph.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        apply_plot_theme(self.graph)
        add_corner_copy_button(self.graph)
        self.graph.setMinimumSize(240, 200)
        self.graph.getPlotItem().layout.setContentsMargins(1, 8, 8, 1)
        self.view.invertY(True)
        self.view.setAspectLocked(True)
        self.view.piece_dragged.connect(self._dragged)
        self.map_picture = pg.ImageItem(axisOrder="row-major")
        self.map_picture.setZValue(500)
        self.view.addItem(self.map_picture)
        self._drawn: list[_Drawn] = []
        right.addWidget(self.graph, stretch=1)
        self.lbl_hint = plain_label()
        set_label_role(self.lbl_hint, "hint")
        right.addWidget(wrap_without_widening(self.lbl_hint))
        across.addLayout(right, stretch=1)
        self.setCentralWidget(central)
        self.setMinimumHeight(470)  # room for what the lines below the table say

        settings = app_settings()
        try:
            width, height = (int(value) for value in str(settings.value(f"{_SETTINGS_PREFIX}/size", "")).split("x"))
        except ValueError:
            width, height = 1010, 640
        self.resize(max(640, min(width, 6000)), max(420, min(height, 4000)))
        self._view_name = PIECES
        self.view_buttons[PIECES].setChecked(True)

    # --------------------------------------------------------------- the pieces
    def _stack_for(self, item_id: str) -> ImageStack | None:
        item = self._item_for(item_id)
        return None if item is None else item.stack

    def _follow_layers(self) -> None:
        """Each piece stays its image when layers of its stack were removed,
        inserted or turned round. Raises NotStitched when one is gone."""
        gone = ""
        for item_id in dict.fromkeys(source.item_id for source in self.sources):
            item = self._item_for(item_id)
            if item is None or item.stack is None or item.stack.is_empty:
                continue  # as _read says
            layers = list(dict.fromkeys(source.layer for source in self.sources if source.item_id == item_id))
            found = self._layers_seen.setdefault(item_id, LayersSeen()).follow(item, layers, keep_when_gone=True)
            if all(there for _layer, there in found):
                now = {layer: place for layer, (place, _there) in zip(layers, found)}
                self.sources = tuple(
                    Source(item_id, now[source.layer]) if source.item_id == item_id else source for source in self.sources
                )
            else:
                gone = gone or f"The layer of {item.name} that is a piece is no longer there."
        if gone:
            raise NotStitched(gone)

    def _read(self, sources: Sequence[Source]) -> Pieces:
        stacks = [self._stack_for(source.item_id) for source in sources]
        names = self._names_for(sources)
        for stack, source, name in zip(stacks, sources, names):
            if stack is None or stack.is_empty or source.layer >= stack.n_images:
                raise NotStitched(f"{name} is no longer there.")
        return pieces_of(stacks, [source.layer for source in sources], names)

    def _take(self, pieces: Pieces, start: Start | None = None) -> None:
        """Pieces as they are now: their pictures, and what can be chosen for
        their kind of values."""
        self._pieces = pieces
        self.kind = kind_of(pieces.images, pieces.period)
        self._rim = field_of_view(pieces.images) if self.kind == LIGHT else None
        self.chk_rim.setVisible(self._rim is not None)
        with signals_blocked(self.chk_rim, self.cmb_way, self.cmb_blend):
            self.chk_rim.setChecked(self._rim is not None)
            way, blend = self.cmb_way.currentData(), self.cmb_blend.currentData()
            if start is not None:
                way, blend = start.way, start.blend
            self.cmb_way.clear()
            for one in WAYS[self.kind]:
                self.cmb_way.addItem(_WAYS[one], one)
            self.cmb_way.setCurrentIndex(max(0, self.cmb_way.findData(way)))
            self.cmb_way.setEnabled(self.cmb_way.count() > 1)
            self.cmb_way.setToolTip({
                LIGHT: "One factor makes each piece as bright as its neighbours where they overlap, all pieces "
                       "together; "
                       "the product of the factors is 1. With an offset also the contrast is fitted: for a background "
                       "that "
                       "differs. As measured: the values as they are.",
                SIGNED: "Values around zero, as of XMCD: a factor from them says nothing. As measured keeps the zero; "
                        "an "
                        "offset for each piece makes the overlaps equal and moves the zero by what the table shows.",
                ANGLES: "Angles are taken as measured.",
            }[self.kind])
            self.cmb_blend.clear()
            for one in (SHARP, MEAN) if self.kind == ANGLES else (SOFT, SHARP, MEAN):
                text = "Mean of directions" if self.kind == ANGLES and one == MEAN else _BLENDS[one]
                self.cmb_blend.addItem(text, one)
            self.cmb_blend.setCurrentIndex(max(0, self.cmb_blend.findData(blend)))
            self.cmb_blend.setToolTip(
                "Soft blend: each piece counts less towards its edge, so no seam shows; the overlap is a mean, and a "
                "small "
                "error of the places blurs it. Sharp seam: each pixel from the piece whose edge is farthest, its "
                "nearest "
                "pixel: only values that were measured. Mean: all pieces count the same."
            )
        self._make_ready()
        self._show_names()
        self._show_places()
        self._changed()

    def _make_ready(self) -> None:
        """The images without their rim, and what is made of them once."""
        images = self._pieces.images
        rim = self._rim if self.chk_rim.isChecked() else None
        self.images = images if rim is None else [without(image, rim) for image in images]
        step = step_for([image.shape for image in images], SEARCHED)
        self._searched = [
            Searched(comparable(image, self._pieces.period), self.kind == LIGHT, step) for image in self.images
        ]
        self._small = [reduced(image, step) for image in self.images]
        self._shown_step = step_for([image.shape for image in images], _SHOWN)
        self._matches, self._checks, self._contradicting = {}, {}, ()
        for drawn in self._drawn:
            for item in (drawn.picture, drawn.frame, drawn.number):
                self.view.removeItem(item)
        self._drawn = []
        for index, image in enumerate(self.images):
            picture = pg.ImageItem(axisOrder="row-major")
            picture.setLookupTable(_ramp(1, 1, 1))
            frame = QGraphicsRectItem()
            number = pg.TextItem(str(index + 1), color="w", fill=pg.mkBrush(0, 0, 0, 160))
            self.view.addItem(picture)
            self.view.addItem(frame, ignoreBounds=True)
            self.view.addItem(number, ignoreBounds=True)
            # (Angles: a pixel, no mean of several.)
            step = self._shown_step
            if self._pieces.period is None:
                small = reduced(image, step)
            else:
                small = np.asarray(image[::step, ::step], dtype=np.float32)
            self._drawn.append(_Drawn(picture, frame, number, small, step))
        self._shade()
        self._place_pictures()

    def _rim_changed(self) -> None:
        self._make_ready()
        self._changed()

    def _show_names(self) -> None:
        with signals_blocked(self.table):
            for row, name in enumerate(self._names_for(self.sources)):
                item = self.table.item(row, PIECE)
                item.setText(f"{row + 1}  {name}")
                item.setToolTip(name)

    def experiment_changed(self) -> None:
        """Datasets were added, renamed or removed."""
        self.data_changed(None)

    def data_changed(self, item_ids) -> None:
        """The values or the axes of these datasets (None: perhaps some) were changed."""
        if item_ids is not None and not {source.item_id for source in self.sources} & set(item_ids):
            return
        try:
            self._follow_layers()
            self._show_names()
            pieces = self._read(self.sources)
        except NotStitched as error:
            self._show_names()
            self._broken = str(error)
            self._show_state()
            return
        if [one.values.shape for one in pieces.layers] != [one.values.shape for one in self._pieces.layers]:
            self._broken = "The pieces have another size now: open Stitch Images again."
            self._show_state()
            return
        self._broken = ""
        if item_ids is not None or any(
            new.values is not old.values and not np.may_share_memory(new.values, old.values)
            for new, old in zip(pieces.layers, self._pieces.layers)
        ):
            self._take(pieces)
        else:
            self._show_state()

    # ------------------------------------------------------------ on the graph
    def _on_axes(self, x: float, y: float, columns: float, rows: float) -> QRectF:
        """A rectangle of pixels, by the places of its first one, in the units of the graph."""
        (left, top), (across, down) = self._pieces.first_pixel(0), self._pieces.pixel
        return QRectF(left + (x - 0.5) * across, top + (y - 0.5) * down, columns * across, rows * down)

    def _moved_axes(self, pieces: Pieces) -> Place:
        """How far the axes of the map go the other way when the first piece
        was moved: its pixels keep their own x and y. (One that is left out may
        lie anywhere: it moves no axes.)"""
        if 0 not in self.used:
            return 0.0, 0.0
        (x, y), (x0, y0), (across, down) = self.places[0], self._first_at, pieces.pixel
        return (x0 - x) * across, (y0 - y) * down

    def _frame(self, index: int) -> QRectF:
        rows, columns = self.images[index].shape
        return self._on_axes(*self.places[index], columns, rows)

    def _place_pictures(self) -> None:
        for index, drawn in enumerate(self._drawn):
            rows, columns = drawn.values.shape
            drawn.picture.setRect(self._on_axes(*self.places[index], columns * drawn.step, rows * drawn.step))
            frame = self._frame(index)
            drawn.frame.setRect(frame)
            drawn.number.setPos(frame.topLeft())
        self._show_selected()

    def _shade(self) -> None:
        """The pictures of the pieces, all with one contrast."""
        by, up = self.bright.factors, self.bright.offsets
        some = [drawn.values[::4, ::4] * by[i] + up[i] for i, drawn in enumerate(self._drawn) if i in self.used]
        values = np.concatenate([one[np.isfinite(one)] for one in some]) if some else np.empty(0)
        self._levels = contrast_levels(values, mean_sigma=self._mean_sigma()) if values.size else (0.0, 1.0)
        for index, drawn in enumerate(self._drawn):
            low, high = ((level - up[index]) / by[index] for level in self._levels)
            drawn.picture.setImage(shades(drawn.values, low, high), autoLevels=False, levels=(0, 255))

    def _show_selected(self) -> None:
        """What of the pieces is seen: the selected one on top, half transparent."""
        pieces = self._view_name == PIECES
        opacity = self.slider.value() / 100
        self.lbl_percent.setText(f"{self.slider.value()} %")
        for index, drawn in enumerate(self._drawn):
            chosen = index == self._selected
            for item in (drawn.picture, drawn.frame, drawn.number):
                item.setVisible(pieces and index in self.used)
            drawn.picture.setOpacity(opacity if chosen else 1.0)
            drawn.picture.setZValue(100 if chosen else index)
            drawn.frame.setZValue(210 if chosen else 200)
            drawn.number.setZValue(220)
            drawn.frame.setPen(pg.mkPen("#D97706", width=3) if chosen else pg.mkPen(255, 255, 255, 170, width=1))
        for widget in (self.lbl_opacity, self.slider, self.lbl_percent):
            widget.setEnabled(pieces)
        self.map_picture.setVisible(not pieces)

    def _show_whole(self) -> None:
        """Zoom to all pieces."""
        whole = QRectF()
        for index in self.used:
            whole = whole.united(self._frame(index))
        if not whole.isEmpty():
            self.view.setRange(whole.translated(*self._map_from), padding=0.03)
        labels = self._pieces.layers[0].labels
        self.graph.setLabel("bottom", labels[0])
        self.graph.setLabel("left", labels[1])

    def view_name(self) -> str:
        return self._view_name

    def set_view(self, view: str) -> None:
        self._view_name = view
        self.view_buttons[view].setChecked(True)
        self._show_selected()
        self._show_map()
        self._show_state()
        self.graph.setFocus()

    def _layout_of(self, step: int = 1) -> Layout:
        used = tuple(sorted(self.used))
        images = [drawn.values for drawn in self._drawn] if step > 1 else self.images
        return Layout(
            tuple(image.shape for image in images), tuple((x / step, y / step) for x, y in self.places), used,
            self.blend(), self._pieces.period, self._order() if step == 1 else 1,
        )

    def _show_map(self) -> None:
        """The map or the difference, of the reduced pieces."""
        self._strongest, self._too_large = 0.0, False
        self.map_picture.clear()
        # (The map has its own axes; what is seen stays where it is.)
        before, self._map_from = self._map_from, (
            (0.0, 0.0) if self._view_name == PIECES else self._moved_axes(self._pieces)
        )
        if self._map_from != before:
            self.view.translateBy(x=self._map_from[0] - before[0], y=self._map_from[1] - before[1])
        if self._view_name == PIECES or not self.used:
            return
        step = self._shown_step
        images = [drawn.values for drawn in self._drawn]
        try:
            layout = self._layout_of(step) if step > 1 else self._layout_of()
            if max(layout.shape) > 6 * _SHOWN_MAP:
                self._too_large = True  # a piece far away
                return
            if self._view_name == STITCHED:
                values, (low, high), table = stitched(images, layout, self.bright), self._levels, _ramp(1, 1, 1)
            else:
                values, table = difference(images, layout, self.bright), _blue_white_red()
                known = np.abs(values[np.isfinite(values)])
                self._strongest = high = float(np.percentile(known, 99.5)) if known.size else 0.0
                high, low = high or 1.0, -(high or 1.0)
        except NotStitched:
            self._too_large = True
            return
        self.map_picture.setImage(shades(values, low, high), autoLevels=False, levels=(0, 255), lut=table)
        left, top, *_ = layout.rect
        rows, columns = values.shape
        # (The first of the reduced pixels has its middle beside that of the first pixel.)
        rect = self._on_axes(left * step, top * step, columns * step, rows * step)
        self.map_picture.setRect(rect.translated(*self._map_from))

    # ---------------------------------------------------------- moving the pieces
    def selected(self) -> int:
        return self._selected

    def select(self, index: int) -> None:
        self._selected = index
        with signals_blocked(self.table):
            self.table.selectRow(index)
        self._show_selected()
        self._show_state()

    def _table_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._selected = rows[0].row()
            self._show_selected()
            self._show_state()

    def _grabbed(self, place: QPointF) -> bool:
        """Select the piece at a place of the graph, the selected one first;
        whether there is one."""
        if self._view_name != PIECES:
            return False
        order = [self._selected, *(index for index in reversed(range(len(self.sources))) if index != self._selected)]
        found = next((index for index in order if index in self.used and self._frame(index).contains(place)), None)
        if found is None:
            return False
        self.select(found)
        return True

    def _state(self) -> tuple:
        return tuple(self.places), frozenset(self.used), frozenset(self.pinned)

    def _remember(self) -> None:
        """Before a change: what Undo brings back."""
        self._undo.append(self._state())
        del self._undo[:-200]
        self._redo.clear()

    def undo(self) -> None:
        self._go_back(self._undo, self._redo)

    def redo(self) -> None:
        self._go_back(self._redo, self._undo)

    def _go_back(self, states: list, others: list) -> None:
        if not states:
            return
        others.append(self._state())
        places, used, pinned = states.pop()
        self.places, self.used, self.pinned = list(places), set(used), set(pinned)
        self._message = ("", False)
        self._show_places()
        self._changed()

    def move_piece(self, index: int, x: float, y: float) -> None:
        """Put a piece at a place, as one step of Undo."""
        self._remember()
        self._put(index, x, y)

    def _put(self, index: int, x: float, y: float) -> None:
        self.places[index] = round(float(x), 2) + 0.0, round(float(y), 2) + 0.0
        self._message = ("", False)
        self._show_places()
        self._changed()

    def _dragged(self, moved: QPointF, begins: bool) -> None:
        if begins:
            self._remember()
            self._drag_from = self.places[self._selected]
        (x, y), (across, down) = self._drag_from, self._pieces.pixel
        self._put(self._selected, round(x + moved.x() / across), round(y + moved.y() / down))

    def _show_places(self) -> None:
        with signals_blocked(self.table):
            for row, (x, y) in enumerate(self.places):
                self.table.item(row, X).setText(f"{x:.2f}")
                self.table.item(row, Y).setText(f"{y:.2f}")
                for column, those in ((PIECE, self.used), (PIN, self.pinned)):
                    self.table.item(row, column).setCheckState(
                        Qt.CheckState.Checked if row in those else Qt.CheckState.Unchecked
                    )
        self._place_pictures()

    def _table_changed(self, item: QTableWidgetItem) -> None:
        row, column = item.row(), item.column()
        if column in (PIECE, PIN):
            those = self.used if column == PIECE else self.pinned
            if (item.checkState() == Qt.CheckState.Checked) != (row in those):
                self._remember()
                those.symmetric_difference_update({row})
                self._message = ("", False)
                self._show_selected()
                self._changed()
            return
        try:
            number = float(item.text().strip().replace(",", ".").replace("−", "-"))
        except ValueError:
            number = np.nan
        if not abs(number) < 1e6:
            self._show_places()
            return
        place = list(self.places[row])
        if round(place[column - X], 2) == round(number, 2):
            self._show_places()
            return
        place[column - X] = number
        self.move_piece(row, *place)

    def _searchable(self) -> bool:
        return not self._broken and len(self.used) > 1

    def place_all(self) -> None:
        if not self._searchable():
            return
        try:
            found: Placed = self._run(
                lambda progress: place_all(
                    self._searched, tuple(self.places), used=sorted(self.used), pinned=sorted(self.pinned),
                    by_axes=self._pieces.by_axes, progress=progress,
                ), "Place All",
            )
        except ChunkRunCancelled:
            self._say("Cancelled. Nothing was moved.")
            return
        self._remember()
        self.places = [
            (round(place[0], 2) + 0.0, round(place[1], 2) + 0.0) if index in self.used - self.pinned else place
            for index, place in enumerate(found.places)
        ]
        self._matches = {(match.first, match.second): match for match in found.matches}
        self._contradicting = found.contradicting
        self._message = ("", False)
        self._show_places()
        self._show_whole()
        self.settle()

    def snap(self) -> None:
        """The selected piece on its best place nearby."""
        index = self._selected
        if not self._searchable() or index not in self.used:
            return
        QApplication.setOverrideCursor(wait_cursor())
        try:
            found = snapped(self._searched, self.places, index, sorted(self.used - {index}))
        finally:
            QApplication.restoreOverrideCursor()
        if found is None:
            self._say(f"Piece {index + 1} was not moved: near its place it matches no other piece.", warning=True)
            return
        self.move_piece(index, *found.places[index])
        for match in found.matches:
            first, second = match.first, match.second
            if first > second:
                match = Match(second, first, (-match.shift[0], -match.shift[1]), match.error, match.score)
            self._matches[match.first, match.second] = match
        self.settle()

    # ------------------------------------------------------ brightness and seams
    def way(self) -> str:
        return str(self.cmb_way.currentData())

    def blend(self) -> str:
        return str(self.cmb_blend.currentData())

    def set_way(self, way: str) -> None:
        self.cmb_way.setCurrentIndex(self.cmb_way.findData(way))
        self._choices_changed()

    def set_blend(self, blend: str) -> None:
        self.cmb_blend.setCurrentIndex(self.cmb_blend.findData(blend))
        self._choices_changed()

    def _choices_changed(self) -> None:
        self._message = ("", False)
        self.settle()
        self.graph.setFocus()

    def _bright(self, small: Sequence[np.ndarray], way: str) -> Brightness:
        """The factors and offsets of images at the places they have, from the
        reduced ones."""
        step = self._searched[0].step
        return brightness(
            small, [(x / step, y / step) for x, y in self.places], sorted(self.used), way,
            () if self.agreement is None else self.agreement.unlike,
        )

    # ------------------------------------------------------------- another set
    def _fill_others(self) -> None:
        current = self.other_set()
        self._others = self._other_sets(self.sources)
        with signals_blocked(self.cmb_same):
            self.cmb_same.clear()
            self.cmb_same.addItem("(none)")
            for one in self._others:
                self.cmb_same.addItem(one.title)
            if current is not None:
                index = next((n for n, one in enumerate(self._others) if one.sources == current.sources), None)
                if index is None:  # (the datasets selected now are others)
                    self._others.append(current)
                    self.cmb_same.addItem(current.title)
                    index = len(self._others) - 1
                self.cmb_same.setCurrentIndex(index + 1)

    def other_set(self) -> OtherSet | None:
        index = self.cmb_same.currentIndex()
        return self._others[index - 1] if 0 < index <= len(self._others) else None

    def choose_other(self, sources: tuple[Source, ...] | None) -> None:
        """Another set by its pieces; None: every layer of the pieces."""
        self._fill_others()
        self.cmb_same.setCurrentIndex(1 + next(n for n, one in enumerate(self._others) if one.sources == sources))
        self._choices_changed()

    def _other_brightness(self, other: OtherSet) -> tuple[str, np.ndarray, np.ndarray, str]:
        """What is wrong with another set, the factors and the offsets of its
        pieces (of every layer: a row for each), and what is said of them."""
        way, own = self.way(), bool(self.cmb_own.currentData())
        used = sorted(self.used)
        same = np.array(self.bright.factors), np.array(self.bright.offsets)
        neutral = np.ones(len(self.sources)), np.zeros(len(self.sources))
        try:
            if other.sources is None:
                # (As the map takes them, whose first piece is the first one used.)
                rows = layers_side_by_side([self._stack_for(source.item_id) for source in self.sources], min(used, default=0))
                sets = [tuple(Source(source.item_id, layer) for source, layer in zip(self.sources, row)) for row in rows]
            else:
                sets = [other.sources]
            factors, offsets, said, most = [], [], "", 0.0
            for sources in sets if own or other.sources is not None else sets[:1]:
                pieces = self._read(sources)
                for number, (one, mine) in enumerate(zip(pieces.layers, self._pieces.layers)):
                    if one.values.shape != mine.values.shape:
                        return f"Piece {number + 1} of the other set has another size.", *neutral, ""
                if not same_pixels(pieces, self._pieces):
                    return "The pixels of the other set have another size: these places do not fit it.", *neutral, ""
                images = pieces.images
                if way != MEASURED and kind_of(images, pieces.period) != self.kind:
                    said = "The other set has another kind of values: it is taken as measured."
                    by, up = neutral
                elif own and way != MEASURED:
                    by, up = self._from_overlaps(images, way)
                else:
                    by, up = same
                    if way == FACTOR and other.sources is not None:
                        ratio = self._from_overlaps(images, way)[0][used] / by[used]
                        most = 100 * float(ratio.max() / ratio.min() - 1)
                factors.append(by)
                offsets.append(up)
        except (NotStitched, AttributeError) as error:
            return str(error) if isinstance(error, NotStitched) else "The other set is no longer there.", *neutral, ""
        by, up = np.array(factors), np.array(offsets)
        if own and way in (FACTOR, LINEAR) and not said:
            ratio = by[:, used] / same[0][used]
            most = 100 * float(np.max(np.abs(ratio / ratio.mean(axis=1, keepdims=True) - 1)))
            said = (
                f"Its own factors differ from those above by up to {most:.2g} %, from piece to piece: an XMCD image "
                "of the two maps "
                f"then differs from that of the pieces by up to {most / 200:.2g}."
            )
        elif own and way == OFFSET:
            said = "Its own offsets: its zero moves by another amount in each piece."
        elif way != MEASURED and not said:
            said = "The other set takes the same factors: in each piece the ratio of the two stays as measured."
            if way == LINEAR:
                said = "The other set takes the same factors and offsets."
            elif way == OFFSET:
                said = "The other set takes the same offsets."
            elif most > _STEPS:
                said += (
                    f" But its overlaps say that its light changed by up to {most:.2g} % from piece to piece: an XMCD "
                    f"image of the two maps then has steps of up to {most / 200:.2g} at the seams. Its own factors "
                    "take them away."
                )
        return "", by, up, said

    def _from_overlaps(self, images: Sequence[np.ndarray], way: str) -> tuple[np.ndarray, np.ndarray]:
        """The factors and offsets that the overlaps of another set give."""
        if self._rim is not None and self.chk_rim.isChecked():
            images = [without(image, self._rim) for image in images]
        found = self._bright([reduced(image, self._searched[0].step) for image in images], way)
        return np.array(found.factors), np.array(found.offsets)

    # ------------------------------------------------------- when all lies still
    def _changed(self) -> None:
        """Pieces moved: the rest follows when they lie still."""
        self.agreement = None
        self._show_state()
        self._later.start()

    def settle(self) -> None:
        """How well the overlaps agree, the brightness and the map now."""
        self._later.stop()
        self.agreement = self._agree() if len(self.used) > 1 else None
        self.bright = self._bright(self._small, self.way())
        with signals_blocked(self.table):
            for row, (by, up) in enumerate(zip(self.bright.factors, self.bright.offsets)):
                self.table.item(row, BY).setText(f"{by:.3f}")
                self.table.item(row, UP).setText(compact_number(up, 4))
                alone = "No overlap says how bright it is: as measured." if row in self.bright.unknown else ""
                for column in (BY, UP):
                    self.table.item(row, column).setToolTip(alone)
        self.table.setColumnHidden(BY, self.kind != LIGHT)
        self.table.setColumnHidden(UP, self.way() not in (LINEAR, OFFSET))
        other = self.other_set()
        self._about_other = ""
        if other is not None and other.sources is None and self.cmb_own.currentData() and self.way() != MEASURED:
            # (To measure them all takes time: when the map is saved.)
            self._about_other = (
                "Each layer gets its own values: the ratio of two layers (a spectrum, XMCD) then changes from piece "
                "to piece. "
                "The history of the map lists them."
            )
        elif other is not None:
            wrong, *_, about = self._other_brightness(other)
            self._about_other = wrong or about
        self._shade()
        self._show_map()
        self._show_state()

    def _agree(self) -> Agreement:
        """Of each overlap, from the match measured or from a quick look at the
        reduced images where the pieces lie now."""
        shapes = [image.shape for image in self.images]
        large = set(overlapping(shapes, self.places, self.used, 0.1))
        found: dict[tuple[int, int], Match | None] = {}
        rough = []
        for pair in overlapping(shapes, self.places, self.used):
            match = self._matches.get(pair)
            if match is None or misses(self.places, match) > _CLOSE:
                (x0, y0), (x1, y1) = (self.places[index] for index in pair)
                shift = x1 - x0, y1 - y0
                kept = self._checks.get(pair)
                if kept is None or kept[0] != shift:
                    match = checked(*(self._searched[index] for index in pair), shift)
                    if match is not None:
                        match = Match(*pair, match.shift, match.error, match.score)
                    self._checks[pair] = kept = shift, match
                match = kept[1]
                rough.append(pair)
            if match is not None or pair in large:  # (a small corner may show nothing)
                found[pair] = match
        return agreement(self.places, sorted(self.used), found, rough)

    # ---------------------------------------------------------------- the texts
    def _say(self, text: str, *, warning: bool = False) -> None:
        self._message = (text, warning)
        self._show_state()

    def verdict(self) -> tuple[str, str]:
        """How well the overlaps agree, and the role of its label."""
        def listed(pieces) -> str:
            names = [str(index + 1) for index in pieces]
            return f"piece {names[0]}" if len(names) == 1 else f"pieces {', '.join(names[:-1])} and {names[-1]}"

        now = self.agreement
        if len(self.used) < 2:
            return "Tick two or more pieces.", "hint"
        if now is None:
            return "…", "hint"
        if not now.overlaps and not now.unlike and not self._matches:
            return "The pieces do not overlap yet. Place All finds their places, or drag them.", "hint"
        said, good = [], True
        if now.overlaps:
            good = now.within <= 1
            many = "1 overlap agrees" if now.overlaps == 1 else f"{now.overlaps} overlaps agree"
            said.append(f"{many} within {max(now.within, 0.05):.1f} px.")
            if now.overlaps > 1 and now.worst is not None:
                said[-1] = f"{said[-1][:-1]}; the worst is piece {now.worst + 1}."
        if now.unlike:
            good = False
            pairs = ", ".join(f"{a + 1} and {b + 1}" for a, b in now.unlike[:4])
            said.append(f"Do not match where they lie: {pairs}{' …' if len(now.unlike) > 4 else ''}.")
        upon = upon_each_other([image.shape for image in self.images], self.places, self.used) - set(now.unlike)
        if upon:
            good = False
            pairs = ", ".join(f"{a + 1} and {b + 1}" for a, b in sorted(upon)[:4])
            said.append(
                f"Nearly completely on each other: {pairs}{' …' if len(upon) > 4 else ''}. There the pattern of the "
                "camera agrees even when the pieces do not: check by eye."
            )
        if now.alone:
            good = False
            hang = "hangs" if len(now.alone) == 1 else "hang"
            said.append(f"{listed(now.alone).capitalize()} {hang} on no other piece: check by eye.")
        if self._contradicting:
            pairs = ", ".join(f"{match.first + 1} and {match.second + 1}" for match in self._contradicting[:4])
            said.append(f"Left out, because it contradicts the others: the match of {pairs}.")
        if self.bright.uneven > _UNEVEN:
            good = False
            said.append(
                f"Uneven light: the overlaps differ by {100 * self.bright.uneven:.2g} % from one part to another, and "
                "the "
                "factors can be wrong by ten times as much. Normalize the images first, or take them as measured."
            )
        return ("✓ " if good else "") + " ".join(said), "success" if good else "warning"

    def _show_state(self) -> None:
        text, role = (self._broken, "warning") if self._broken else self.verdict()
        if self._message[0]:
            text, role = f"{self._message[0]} {text}", "warning" if self._message[1] else role
        set_label_role(self.lbl_agree, role)
        self.lbl_agree.setText(text)
        self.lbl_agree.setToolTip(text)
        other = self.other_set()
        ways = self.way() != MEASURED
        for widget in (self.lbl_own, self.cmb_own):
            widget.setVisible(other is not None and ways)
        self.lbl_own.setText("Its offsets" if self.way() == OFFSET else "Its factors")
        note = self._note(other)
        self.lbl_note.setText(note)
        self.lbl_note.setToolTip(note)
        self.lbl_note.setVisible(bool(note))
        self.lbl_hint.setText(self._hint())
        self.btn_place.setEnabled(self._searchable())
        self.btn_snap.setEnabled(self._searchable() and self._selected in self.used)
        self.btn_undo.setEnabled(bool(self._undo))
        self.btn_redo.setEnabled(bool(self._redo))
        self.btn_save.setEnabled(not self._broken and bool(self.used))

    def _hint(self) -> str:
        if self._view_name == PIECES:
            return (
                "Drag a piece, or move it with the arrow keys (Shift: ten pixels). A pinned piece stays in Place All. "
                "Drag beside the pieces to move the view."
            )
        if self._too_large:
            return "The map is too large to draw: a piece lies far away from the others."
        if self._view_name == STITCHED:
            step = self._shown_step
            fewer = f" Here {step} × {step} pixels are drawn as one." if step > 1 else ""
            return f"The map as Save Image makes it.{fewer}"
        if not self._strongest:
            return "No pixel lies on two pieces."
        stack = self._stack_for(self.sources[0].item_id)
        unit = "" if stack is None else str(stack.data_array.attrs.get("units", "") or "")
        share = ""
        if self.kind == LIGHT:
            mean = np.nanmean([np.nanmean(self._drawn[index].values) for index in self.used])
            share = f", {100 * self._strongest / max(float(mean), 1e-30):.2g} % of the mean"
        return (
            "The piece with the lower number minus the other one: white where they are equal, red where the first is "
            "higher. "
            f"Full color: {compact_number(self._strongest, 3)}{'' if no_unit(unit) else ' ' + unit}{share}."
        )

    def _note(self, other: OtherSet | None) -> str:
        said = []
        if self.kind == SIGNED:
            said.append("Values around zero: no factor is taken from them.")
        elif self.kind == ANGLES:
            said.append("Angles: the values as measured, from the nearest pixel.")
        ids = [source.item_id for source in self.sources]
        stacks = [stack for stack in map(self._stack_for, dict.fromkeys(ids)) if stack is not None]
        if any(np.iscomplexobj(stack.data) for stack in stacks):
            said.append("Complex values: the amplitude.")
        every_layer = other is not None and other.sources is None
        if len(set(ids)) == len(ids) and any(stack.n_images > 1 for stack in stacks) and not every_layer:
            layers = sorted({source.layer for source in self.sources})
            one = f"layer {layers[0]}" if len(layers) == 1 else "the layer its window showed"
            said.append(f"Of each stack {one}.")
        if other is not None:
            said.append(self._about_other)
        return " ".join(filter(None, said))

    # -------------------------------------------------------------------- saving
    def _origin(self, sources: Sequence[Source], pieces: Pieces) -> Place | None:
        """The axes of a map of these at the place (0, 0), in the unit of the
        first piece that is ticked: the map has that one. None: its own."""
        number = min(self.used)
        source = sources[number]
        stack = self._stack_for(source.item_id)
        if stack is None:  # it went and the window was not told
            raise NotStitched("A piece is no longer in the experiment.")
        shown = layer_of(stack, source.layer)
        pieces = replace(pieces, layers=tuple(layer.on_axes_of(shown) or layer for layer in pieces.layers))
        first = tuple(place + by for place, by in zip(pieces.first_pixel(0), self._moved_axes(pieces)))
        own = pieces.first_pixel(number)
        return None if np.allclose(first, own, rtol=1e-12, atol=0) else first

    def _requests(self) -> list[Request]:
        used = sorted(self.used)
        settings = {
            "blend": self.blend(), "order": 0 if self.blend() == SHARP or self.kind == ANGLES else self._order(),
            "without_rim": self._rim is not None and self.chk_rim.isChecked(),
        }

        def request(sources, every_layer: bool, factors, offsets) -> Request:
            by, up = (np.asarray(one)[..., used] for one in (factors, offsets))
            origin = self._origin(sources, self._pieces if sources is self.sources else self._read(sources))
            return Request(
                tuple(sources[index] for index in used), every_layer, tuple(self.places[index] for index in used),
                {**settings, "origin": origin, "factors": by.tolist(), "offsets": up.tolist()},
                self.verdict()[0].removeprefix("✓ "),
            )

        other = self.other_set()
        if other is None:
            return [request(self.sources, False, self.bright.factors, self.bright.offsets)]
        wrong, by, up, _about = self._other_brightness(other)
        if wrong:
            raise NotStitched(wrong)
        if other.sources is None:
            return [request(self.sources, True, by if len(by) > 1 else by[0], up if len(up) > 1 else up[0])]
        return [
            request(self.sources, False, self.bright.factors, self.bright.offsets),
            request(other.sources, False, by[0], up[0]),
        ]

    def save(self) -> None:
        """The map as a new dataset, and that of the other set."""
        self.settle()
        if self._broken or not self.used:
            return
        try:
            QApplication.setOverrideCursor(wait_cursor())
            try:
                requests = self._requests()
            finally:
                QApplication.restoreOverrideCursor()
            said = self._save(requests)
        except ChunkRunCancelled:
            self._say("Cancelled. Nothing was saved.")
            return
        except NotStitched as error:
            self._say(str(error), warning=True)
            return
        self._say(said)

    # -------------------------------------------------------------------- keys
    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        step = {
            Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1),
        }.get(Qt.Key(event.key()))
        if (
            step is None or modifiers & ~Qt.KeyboardModifier.ShiftModifier or self._view_name != PIECES
            or self._selected not in self.used
        ):
            super().keyPressEvent(event)
            return
        by = 10 if modifiers else 1
        if not event.isAutoRepeat():  # a key held down is one step of Undo
            self._remember()
        x, y = self.places[self._selected]
        self._put(self._selected, x + by * step[0], y + by * step[1])
        event.accept()

    def refresh_look(self) -> None:
        """Another theme."""
        apply_plot_theme(self.graph)
        self._show_state()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not (self.isMaximized() or self.isFullScreen()):
            app_settings().setValue(f"{_SETTINGS_PREFIX}/size", f"{self.width()}x{self.height()}")
        self._later.stop()
        self.closed.emit(self)
        super().closeEvent(event)
