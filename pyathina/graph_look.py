"""How a graph of curves is drawn: the titles, ranges, ticks and numbers of its
axes, a frame, the names in its legend, as the user typed them, and what is drawn
over it with the drawing tools (:mod:`pyathina.drawing`).

Only the look: the real titles, units and names of the curves stay what they are
(:mod:`pyathina.graph_axis`). A panel of a figure takes the look of its window
(:class:`pyathina.figure_window.PanelAxes` has what is typed on the page).
The axes beside an image have the same, without frame and legend
(:class:`ImageLook`).

Double-click the numbers of an axis for the Axis dialog (:mod:`pyathina.axis_dialog`),
a title or a name in the legend to type over it (:mod:`pyathina.graph_text` has the
codes for small letters and signs); the legend can be dragged. When an axis comes to
show something else (a scale, another unit, a Plot Option), what was typed for it is
forgotten.

:meth:`GraphLook.state` is what an experiment keeps of it::

    {"typed": {"bottom": {"title", "from", "to", "step", "minor", "ticks", "decimals", "size", "of"}},
     "frame": True, "names": {curve: name}, "legend_shown": True, "legend": [x, y], "drawing": [record, …]}

with only what was typed or chosen; ``of`` is what the axis showed, and for an
axis that shows something else the look is not taken back. Save default keeps the same
in the settings, for each kind of graph, without titles, ranges, steps, names and
drawing. What is drawn stays at its numbers when an axis comes to show something
else.

The graphs of the tools (Peak fitting, Sum rules and others) have a look of no
kind: it lasts while the window is open. There a window can have its x axis from
high to low, and two graphs can share one.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QPen
from PyQt6.QtWidgets import QApplication, QLineEdit, QMenu, QWidget

from pyathina.axis_dialog import AxisDialog
from pyathina.drawing import DrawingLayer, overlay_group
from pyathina.graph_axis import GRAPH_AXES, KEYS, LookAxis, shown_now, taken, usual_size, usual_title
from pyathina.graph_text import typed_html
from pyathina.info_cursor import label_parts, log_axes, to_view
from pyathina.plain_text import html_text
from pyathina.plot_options import boxes, modes_on
from pyathina.settings import app_settings
from pyathina.ui_features import say_in_window

DEFAULTS_KEY = "profiles/graph_look_default"
_KEPT_AS_DEFAULT = ("minor", "ticks", "decimals", "size")


def _defaults() -> dict:
    """What Save default kept, by the kind of graph."""
    try:
        kept = json.loads(str(app_settings().value(DEFAULTS_KEY, "") or "{}"))
    except ValueError:
        kept = {}
    return kept if isinstance(kept, dict) else {}


def look_state(look: AxesLook, *, options: bool = False) -> dict:
    """What a window's state keeps of the look of its graph, if anything."""
    return {"graph_look": state} if (state := look.state(options=options)) else {}


def _part(state, key: str) -> dict:
    """A part of a state, which may come from a file: empty where it is none."""
    found = state.get(key) if isinstance(state, dict) else None
    return found if isinstance(found, dict) else {}


class _TypeOver(QLineEdit):
    """A word of a graph, typed over where it stands: Return or a click
    elsewhere takes it, Escape does not."""

    def __init__(self, view: QWidget, text: str, place: QRectF, done: Callable[[str], None]) -> None:
        super().__init__(text, view)
        self._done: Callable[[str], None] | None = done
        self.setFixedSize(200, self.sizeHint().height())
        middle = place.center()
        self.move(
            int(min(max(middle.x() - self.width() / 2, 2), max(2, view.width() - self.width() - 2))),
            int(min(max(middle.y() - self.height() / 2, 2), max(2, view.height() - self.height() - 2))),
        )
        self.selectAll()
        self.editingFinished.connect(self.end)
        self.show()
        self.setFocus()

    def end(self, *, keep: bool = True) -> None:
        done, self._done = self._done, None
        if done is None:
            return
        self.hide()
        self.deleteLater()
        if keep:
            done(self.text())

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self.end(keep=False)
        else:
            super().keyPressEvent(event)


def end_typing_over() -> None:
    """Take the title or name that is being typed, as a click elsewhere does."""
    if isinstance(field := QApplication.focusWidget(), _TypeOver):
        field.end()


class AxesLook(QObject):
    """The look of the axes of one plot of ``window``: the only place that
    changes how they are drawn. :class:`GraphLook` and :class:`ImageLook` say
    what they can show."""

    changed = pyqtSignal()
    drawn_anew = pyqtSignal()  # an axis with other ticks or numbers
    on_image = False
    keys = KEYS  # what can be typed in the Axis dialog

    def __init__(
        self, window: QWidget, kind: str | None, plot: pg.PlotItem, autoscale: Callable[[], None], sides: Sequence[str]
    ) -> None:
        """``kind``: those of one kind share a default; None: there is none.
        ``autoscale`` shows all there is; ``sides``: where the axes are, x
        before y."""
        super().__init__(plot.getViewWidget())
        self.window, self.kind, self.plot, self.autoscale = window, kind, plot, autoscale
        self.axes: dict[str, LookAxis] = {side: plot.getAxis(side) for side in sides}
        for axis in self.axes.values():
            axis.look = self
        self._default: dict = {}  # what an axis begins with
        self.dialog: AxisDialog | None = None
        self.editor: _TypeOver | None = None

    def is_drawing(self) -> bool:
        """Whether the mouse is the drawing tools'."""
        raise NotImplementedError

    def put_ranges(self, chosen: Sequence[bool] = (True, True)) -> None:
        """The typed ends of x and y (those ``chosen``) in place of the
        automatic ones."""
        raise NotImplementedError

    def show_all(self, name: str) -> None:
        """All along one axis, or up to its typed ends; the zoom of the other
        one stays."""
        raise NotImplementedError

    def _make_room(self, x: int, y: int = 1) -> None:
        """Beside the plot, for the numbers at the ends of its axes."""
        raise NotImplementedError

    def framed(self) -> bool:
        return False

    def axis_painted(self, axis: LookAxis, ticks: list) -> None:
        """An axis was painted with these ticks."""

    # ............................................................ the menu
    def _take_menu(self, menu: QMenu) -> None:
        """The entries of :meth:`add_to_menu` stand after View All."""
        actions, view_all = menu.actions(), getattr(menu, "viewAll", None)
        after = actions.index(view_all) + 1 if view_all in actions else len(actions)
        self._menu_place = menu, actions[after] if after < len(actions) else None

    def add_to_menu(self, text: str, clicked: Callable[[], None], update: Callable[[QAction], None] = lambda action: None) -> None:
        """An entry in the right-click menu; ``update`` is called each time the
        menu opens."""
        menu, before = self._menu_place
        action = QAction(text, menu)
        action.triggered.connect(lambda _checked=False: clicked())
        menu.aboutToShow.connect(lambda: update(action))
        menu.insertAction(before, action)

    # ............................................................ the axes
    def there(self) -> bool:
        """Whether it is still there: a panel of a figure can be taken away."""
        return True

    def typed(self, name: str) -> dict:
        return self.axes[name].own

    def usual(self, name: str) -> str:
        """The title without a typed one."""
        return usual_title(self.axes[name])

    def unit(self, name: str) -> str:
        axis = self.axes[name]
        return "" if any(modes_on(self.plot).values()) else axis.labelUnits or label_parts(axis.labelText)[1]

    def shows(self, name: str):
        """What an axis shows: its look was typed for that, and for nothing
        else."""
        return self.usual(name)

    def _seen(self, axis: LookAxis) -> Sequence[float]:
        """The ends of an axis in the window."""
        return self.plot.vb.viewRange()[0 if axis.level else 1]

    def now(self, name: str) -> dict:
        """What is seen of an axis, whoever chose it."""
        axis = self.axes[name]
        marks, numbers = axis.drawn
        length = max(1.0, axis.size().width() if axis.level else axis.size().height())
        return {
            **shown_now(self._seen(axis), axis.scale, axis.logMode, marks, numbers, length),
            "title": self.usual(name), "ticks": axis.side(), "size": usual_size(),
        }

    def automatic(self, name: str) -> None:
        self._put(name, {})
        self.changed.emit()

    def set(self, name: str, key: str, value) -> None:
        """Take what was typed for an axis; None: automatic again."""
        own = self.axes[name].own
        if value is None:
            own.pop(key, None)
        else:
            own[key] = value
        self._draw(name, ranged=key in ("from", "to"))

    def forget(self, axis: LookAxis) -> None:
        """An axis shows something else now: as in a new window."""
        self._put(axis.orientation, self._default.get(axis.orientation, {}))

    def _put(self, name: str, own: dict) -> None:
        """All of what is typed for an axis, in place of what was."""
        axis = self.axes[name]
        if own != axis.own:
            ranged = any(end in one for one in (own, axis.own) for end in ("from", "to"))
            axis.own = dict(own)
            self._draw(name, ranged=ranged)

    def _draw(self, name: str, *, ranged: bool) -> None:
        self.axes[name].show_own()
        self._make_room(*(axis.room if axis.typed_numbers() else 1 for axis in self.axes.values()))
        if ranged:
            self.show_all(name)
        self.changed.emit()

    def _then_typed_ranges(self, ranges: Callable, *, always: bool = False) -> Callable:
        """``ranges`` of pyqtgraph's view, after which the typed ends hold."""

        def call(*args, **kwargs) -> None:
            # (pyqtgraph also looks for a new range where none is automatic:
            # a zoom went back to the typed ends at once.)
            chosen = [always or auto is not False for auto in self.plot.vb.state["autoRange"]]
            ranges(*args, **kwargs)
            self.put_ranges(chosen)

        return call

    # ............................................. typing over words, the dialog
    def _edit(self, text: str, item, done: Callable[[str], None]) -> None:
        if self.editor is not None:
            self.editor.end()
        view = self.plot.getViewWidget()
        place = QRectF(view.mapFromScene(item.sceneBoundingRect()).boundingRect())
        self.editor = _TypeOver(view, text, place, done)

    def edit_title(self, axis: LookAxis) -> None:
        usual = usual_title(axis)

        def done(text: str) -> None:
            self.set(axis.orientation, "title", None if text == usual else taken("title", text))

        self._edit(axis.own.get("title", usual), axis.label, done)

    def open_dialog(self, name: str = "") -> None:
        """For an axis, or the one it was open for."""
        if self.dialog is None:
            self.dialog = AxisDialog(self)
            self.drawn_anew.connect(self.dialog.drawn_anew, Qt.ConnectionType.QueuedConnection)
            self.plot.vb.sigRangeChanged.connect(self.dialog.drawn_anew)
        self.dialog.open_for(name or self.dialog.axis)

    def close_dialog(self) -> None:
        dialog, self.dialog = self.dialog, None
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()

    # ................................................... kept with the window
    def state(self, *, options: bool = False) -> dict:
        """What was typed. (An experiment does not keep Plot Options, so
        neither what was typed for the axes of what they draw. A figure keeps
        them: ``options``.)"""
        if not options and any(modes_on(self.plot).values()):
            return {}
        typed = {name: {**axis.own, "of": self.shows(name)} for name, axis in self.axes.items() if axis.own}
        return {"typed": typed} if typed else {}

    def restore(self, state) -> list[str]:
        """The look that :meth:`state` kept; the usual one without. The axes
        that show something else since, and had a range."""
        forgotten, self._default = [], {}
        for name in self.axes:
            typed = _part(_part(state, "typed"), name)
            if typed.get("of", self.shows(name)) != self.shows(name):
                if "from" in typed or "to" in typed:
                    forgotten.append(name)
                typed = {}
            self._put(name, {key: value for key in KEYS if (value := taken(key, typed.get(key))) is not None})
        self.changed.emit()
        return forgotten

    def begin(self) -> None:
        """As a new one: with the default of its kind, if there is one."""
        default = _defaults().get(self.kind)
        typed = _part(default, "typed")
        self.restore({**default, "typed": {name: typed.get(self._kept_as(name)) for name in self.axes}} if typed else default)
        self._default = {name: dict(axis.own) for name, axis in self.axes.items()}

    def _kept_as(self, name: str) -> str:
        """The name of an axis in what Save default keeps."""
        return name

    def _style(self) -> dict:
        """What Save default keeps beside the axes."""
        return {}

    def save_default(self) -> None:
        """New ones of this kind begin like this one."""
        default = self._style()
        typed = {
            self._kept_as(name): style for name, axis in self.axes.items()
            if (style := {key: axis.own[key] for key in _KEPT_AS_DEFAULT if key in axis.own})
        }
        defaults = {kind: one for kind, one in _defaults().items() if kind != self.kind}
        if typed:
            default["typed"] = typed
        if default:
            defaults[self.kind] = default
        settings = app_settings()
        if defaults:
            settings.setValue(DEFAULTS_KEY, json.dumps(defaults, sort_keys=True))
        else:
            settings.remove(DEFAULTS_KEY)
        settings.sync()
        say_in_window(self.window, f"New {'images' if self.on_image else 'graphs of this kind'} begin like this one.")


def _lined_up(view: pg.ViewBox) -> Callable:
    """``view.linkedViewChanged``, also for x axes from high to low: where the
    right ends of two graphs differ, pyqtgraph moves the lower one the wrong way."""
    usual = view.linkedViewChanged

    def changed(other: pg.ViewBox | None, axis: int) -> None:
        usual(other, axis)
        if other is None or axis != view.XAxis or not view.xInverted() or view.linksBlocked:
            return
        here, there, (low, high) = view.screenGeometry(), other.screenGeometry(), other.viewRange()[0]
        if here is None or not there.width():
            return
        pixel = (high - low) / there.width()
        low += (there.right() - here.right()) * pixel
        other.blockLink(True)
        try:
            view.setXRange(low, low + here.width() * pixel, padding=0)
        finally:
            other.blockLink(False)

    return changed


class _Frame(pg.GraphicsObject):
    """The lines above and at the right of a graph, with the ticks inside of
    the axes opposite. (Compare has an axis of its own at the right.)"""

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.plot = plot
        self._ticks: dict[str, list] = {}
        self.setZValue(1.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        plot.vb.sigResized.connect(self._resized)
        self.hide()

    def _resized(self, *_args) -> None:
        self.prepareGeometryChange()
        self.update()

    def set_ticks(self, axis: LookAxis, specs: list) -> None:
        along = 0 if axis.orientation == "bottom" else 1
        # (Of grid lines, or ticks outside: none.)
        inside = axis.grid is False and axis.style["tickLength"] < 0
        ticks = [(pen, start[along], abs((end - start)[1 - along])) for pen, start, end in specs] if inside else []
        if ticks != self._ticks.get(axis.orientation):
            self._ticks[axis.orientation] = ticks
            self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return self.plot.vb.geometry().adjusted(-2, -2, 2, 2)

    def paint(self, p, *_args) -> None:
        p.setRenderHint(p.RenderHint.Antialiasing, False)
        area = self.plot.vb.geometry()
        p.setPen(QPen(self.plot.getAxis("bottom").pen()))
        p.drawLine(area.topLeft(), area.topRight())
        for pen, x, length in self._ticks.get("bottom", ()):
            p.setPen(pen)
            p.drawLine(QPointF(area.left() + x, area.top()), QPointF(area.left() + x, area.top() + length))
        if self.plot.getAxis("right").isVisible():
            return
        p.setPen(QPen(self.plot.getAxis("left").pen()))
        p.drawLine(area.topRight(), area.bottomRight())
        for pen, y, length in self._ticks.get("left", ()):
            p.setPen(pen)
            p.drawLine(QPointF(area.right(), area.top() + y), QPointF(area.right() - length, area.top() + y))


class GraphLook(AxesLook):
    """The look of a graph of curves, with its frame, its legend and what is
    drawn over it."""

    def __init__(
        self,
        window: QWidget,
        plot: pg.PlotItem,
        kind: str | None = None,
        autoscale: Callable[[], None] | None = None,
        *,
        legend: pg.LegendItem | None = None,
        legend_usual: Callable[[], bool] = lambda: True,
        curve_clicked: Callable[[QPointF], bool] | None = None,
        shares_x: GraphLook | None = None,
    ) -> None:
        """``kind``: "line", "z", "t", "plane", "xps" or "saved"; None: a graph
        of a tool, whose look lasts while its window is open. ``autoscale``
        shows all of the graph, as pyqtgraph does without it; ``legend_usual``
        says whether it has a legend while nobody chose; ``curve_clicked`` is
        told of a double-click on the plot and says whether a curve was there;
        ``shares_x``: the graph over this one, that its x axis is linked to."""
        super().__init__(window, kind, plot, autoscale or plot.autoRange, GRAPH_AXES)
        view = plot.vb
        # A typed end holds wherever pyqtgraph chooses the range.
        view.autoRange = self._then_typed_ranges(view.autoRange, always=True)
        view.updateAutoRange = self._then_typed_ranges(self._typed_at_once(view.updateAutoRange))
        self.x_mate = shares_x
        if shares_x is not None:
            shares_x.x_mate = self
            for one in (view, shares_x.plot.vb):
                one.linkedViewChanged = _lined_up(one)
        self._take_legend(legend, legend_usual)
        if curve_clicked is not None:
            self._tell_of_double_clicks(curve_clicked)
        menu = view.menu
        if menu is None:  # (a small graph, without pyqtgraph's)
            menu, view.mouseClickEvent = QMenu(plot.getViewWidget()), self._open_small_menu
        self._take_menu(menu)
        if legend is not None:
            self.add_to_menu("Legend", lambda: self.set_legend(not self.has_legend()), self._tick_legend)
        self.add_to_menu("Axis…", self.open_dialog)
        self.frame = _Frame(plot)
        for mode, box in boxes(plot).items():
            box.toggled.connect(lambda _on, mode=mode: self._option_toggled(mode))
        self._make_drawing()

    def _open_small_menu(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            self._menu_place[0].popup(event.screenPos().toPoint())

    def _tell_of_double_clicks(self, curve_clicked: Callable[[QPointF], bool]) -> None:
        view = self.plot.vb
        clicked = view.mouseClickEvent

        def click(event) -> None:
            if event.double() and event.button() == Qt.MouseButton.LeftButton and curve_clicked(event.scenePos()):
                event.accept()
            else:
                clicked(event)

        view.mouseClickEvent = click

    # ......................................................... the drawing tools
    def _make_drawing(self) -> None:
        """Text and shapes over the graph, as on an image."""
        view, widget = self.plot.vb, self.plot.getViewWidget()
        self.drawing = DrawingLayer(view, parent=widget)
        self.drawing.on_graph = self.kind != "plane"
        if self.drawing.on_graph:  # (Plot Options do not move the image of a plane)
            self.drawing.log_axes = lambda: log_axes(self.plot)
        self.drawing.changed.connect(self.changed)
        self.drawing.active_changed.connect(self._drawing_active_changed)
        self._overlay = overlay_group(view), overlay_group(view).zValue()
        self._marquee = getattr(widget, "marquee", None)
        if self._marquee is not None:
            self._marquee.shortcut_handler = self.drawing_shortcut
        widget.installEventFilter(self)

    def is_drawing(self) -> bool:
        return self.drawing.is_active()

    def _drawing_active_changed(self, active: bool) -> None:
        """While the drawing tools are open the mouse is theirs: the cursors and
        lines of the graph, whatever their depth, come after the drawing."""
        group, usual = self._overlay
        self.plot.vb.childGroup.setZValue(-1000.0 if active else 0.0)
        group.setZValue(-1000.0 if active else usual)
        if self.legend is not None:  # (it takes double-clicks from Qt itself)
            self.legend.setAcceptedMouseButtons(Qt.MouseButton.NoButton if active else Qt.MouseButton.AllButtons)
        if active and self._marquee is not None:
            self._marquee.clear_marquee()

    def drawing_shortcut(self, command: str, run: bool) -> bool:
        """⌘A, ⌘Z and ⇧⌘Z ("autoscale", "back", "redo" of the marquee) are the
        drawing's while its tools are open here."""
        step = {"autoscale": "select_all", "back": "undo", "redo": "redo"}.get(command)
        if step is None or not self.drawing.is_active():
            return False
        if run:
            getattr(self.drawing, step)()
        return True

    def eventFilter(self, _view, event) -> bool:  # noqa: N802 (Qt API)
        """The keys of the drawing while its tools are open: not a window's
        shortcut."""
        if event.type() not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) or not self.drawing.is_active():
            return False
        run, keys = event.type() == QEvent.Type.KeyPress, QKeySequence.StandardKey
        # (Where the graph has a marquee, these came to it before.)
        commands = {keys.SelectAll: "autoscale", keys.Undo: "back", keys.Redo: "redo"}
        command = next((command for key, command in commands.items() if event.matches(key)), "")
        if self.drawing_shortcut(command, run) or (self.drawing.handle_key(event) if run else self.drawing.wants_key(event)):
            event.accept()
            return True
        return False

    # ............................................................ the axes
    def _seen(self, axis: LookAxis) -> Sequence[float]:
        view, ends = self.plot.vb, super()._seen(axis)
        return ends[::-1] if (view.xInverted() if axis.level else view.yInverted()) else ends

    def automatic(self, name: str) -> None:
        self._put(name, {})
        self.set_frame(False)

    def _sharing(self, name: str) -> list[GraphLook]:
        """The graphs that have this axis: of two with one x axis both, the
        other one first. (The lower one is lined up when the upper one turns.)"""
        return [self.x_mate, self] if name == "bottom" and self.x_mate is not None else [self]

    def forget(self, axis: LookAxis) -> None:
        name = axis.orientation
        for look in self._sharing(name):
            look._put(name, look._default.get(name, {}))

    def _draw(self, name: str, *, ranged: bool) -> None:
        if ranged and name == "bottom" and self.x_mate is not None:
            self.x_mate._take_ends(self.axes[name].own)
        super()._draw(name, ranged=ranged)

    def _take_ends(self, own: dict) -> None:
        """What was typed for the range of the x axis that two graphs share."""
        axis = self.axes["bottom"]
        axis.own = {key: value for key, value in axis.own.items() if key not in ("from", "to")}
        axis.own |= {key: own[key] for key in ("from", "to") if key in own}
        self._draw("bottom", ranged=False)

    def _make_room(self, x: int, y: int = 1) -> None:
        # (A title stands 5 pixels out: subscripts of a large one were cut there.)
        below = 5 if "size" in self.axes["bottom"].own else 1
        self.plot.layout.setContentsMargins(1, max(1, y // 2), x, below)

    def show_all(self, name: str) -> None:
        view, mate, leading = self.plot.vb, self.x_mate, self._leading(name)
        if leading is not self:
            leading.show_all(name)
            return
        kept, follows = view.viewRange(), list(view.state["autoRange"])
        if name == "left" and mate is not None:
            mate.plot.vb.blockLink(True)
        self.autoscale()
        self.put_ranges()
        if name == "bottom":
            view.setRange(yRange=kept[1], padding=0.0, disableAutoRange=False)
        else:
            view.setRange(xRange=kept[0], padding=0.0, disableAutoRange=False)
            if mate is not None:
                mate.plot.vb.blockLink(False)
        # (pyqtgraph's autoRange ends it: new values are still followed.)
        view.state["autoRange"] = [was or now for was, now in zip(follows, view.state["autoRange"])]

    def _option_toggled(self, mode: str) -> None:
        self.forget(self.axes["left"])
        if mode in ("fftMode", "phasemapMode"):
            self.forget(self.axes["bottom"])

    def _typed_at_once(self, update: Callable) -> Callable:
        """``update`` of the view, that sets the typed ends with the range it
        finds. Not all of the graph first: what is drawn at a size of the
        screen then asked for another range, at every paint."""
        view = self.plot.vb
        set_range = view.setRange

        def set_typed(**found) -> None:
            for number, key in enumerate(("xRange", "yRange")):
                if key in found:
                    found[key] = self.with_typed_ends(number, found[key])
            view.setRange = set_range
            set_range(**found)

        def call() -> None:
            view.setRange = set_typed
            try:
                update()
            finally:
                view.setRange = set_range

        return call

    def _usually_turned(self, number: int) -> bool:
        """Whether the window itself has x (0) or y (1) from high to low, as
        binding energies."""
        view, before = self.plot.vb, self.axes[GRAPH_AXES[number]].turned_before
        return (view.yInverted() if number else view.xInverted()) if before is None else before

    def _leading(self, name: str) -> GraphLook:
        """The graph that this axis is lined up with: the upper one of two with
        one x axis, else this one."""
        mate = self.x_mate
        return mate if name == "bottom" and mate is not None and self.plot.vb.linkedView(0) is mate.plot.vb else self

    def _typed_range(self, number: int, now: Sequence[float]) -> tuple[bool, list[float] | None]:
        """Whether an axis runs from high to low, and its range with the typed
        ends in place of those it has ``now``; None: none is typed."""
        axis = self.axes[GRAPH_AXES[number]]
        ends = [axis.own.get(key) for key in ("from", "to")]
        typed = [None if end is None else to_view(end / axis.scale, axis.logMode) for end in ends]
        typed = [None if end is None or not math.isfinite(end) else end for end in typed]
        both = None not in typed and typed[0] != typed[1]
        turned = typed[0] > typed[1] if both else self._leading(GRAPH_AXES[number])._usually_turned(number)
        first, last = (now if end is None else end for end, now in zip(typed, now[::-1] if turned else now))
        fits = typed != [None, None] and (both or first != last and (first > last) == turned)
        return turned, sorted((first, last)) if fits else None

    def with_typed_ends(self, number: int, ends: Sequence[float]) -> Sequence[float]:
        """A range of x (0) or y (1), as the view has it, with the typed ends."""
        return self._typed_range(number, ends)[1] or ends

    def shows_whole(self, number: int, seen: Sequence[float], values: Sequence[float]) -> bool:
        """Whether the range ``seen`` of x (0) or y (1) has all of the curves,
        which reach over ``values``, or what the typed ends leave of them: not
        zoomed."""
        all_of_it = min(seen[0], values[0]), max(seen[1], values[1])
        ends = self.with_typed_ends(number, all_of_it)
        return all(abs(one - end) <= 1e-6 * (ends[1] - ends[0]) for one, end in zip(seen, ends))

    def put_ranges(self, chosen: Sequence[bool] = (True, True)) -> None:
        view = self.plot.vb
        for number, key in enumerate(("xRange", "yRange")):
            if chosen[number]:
                turned, ends = self._typed_range(number, view.viewRange()[number])
                for look in self._sharing(GRAPH_AXES[number]):
                    # (Invert Axis of the menu is of one graph, a typed range of both.)
                    look._turn(number, look._usually_turned(number) if ends is None else turned)
                if ends is not None:
                    view.setRange(**{key: ends}, padding=0.0, disableAutoRange=False)

    def _turn(self, number: int, turned: bool) -> None:
        view, usual = self.plot.vb, self._usually_turned(number)
        self.axes[GRAPH_AXES[number]].turned_before = None if turned == usual else usual
        (view.invertY if number else view.invertX)(turned)

    def turn_x(self, turned: bool) -> None:
        """The window has its x axis from high to low now, or no more."""
        others = [look for look in self._sharing("bottom") if look._usually_turned(0) != turned]
        for look in others:
            look.axes["bottom"].turned_before = None
            look.plot.vb.invertX(turned)
        if others:
            self.put_ranges((True, False))

    # ........................................................... the frame
    def framed(self) -> bool:
        return self.frame.isVisibleTo(self.plot)

    def set_frame(self, shown: bool) -> None:
        self.frame.setVisible(bool(shown))
        self.changed.emit()

    def axis_painted(self, axis: LookAxis, ticks: list) -> None:
        self.frame.set_ticks(axis, ticks)

    # ........................................................... the legend
    def _take_legend(self, legend: pg.LegendItem | None, usual: Callable[[], bool]) -> None:
        self.legend, self._legend_usual = legend, usual
        self.names: dict[str, str] = {}  # typed, by the key of the curve
        self._curves_of: dict[str, str] = {}  # the dataset that a curve shows
        self._names_of: dict[tuple[str, str], str] = {}  # typed for the datasets shown before
        self.legend_shown: bool | None = None  # as the user chose; None: as usual
        self.legend_place: list[float] | None = None
        # (curve, key, usual name) of each row
        self.rows: list[tuple] = [(sample.item, label.text, label.text) for sample, label in getattr(legend, "items", ())]
        if legend is not None:
            legend.mouseDragEvent = self._drag_legend
            legend.sigDoubleClicked.connect(self._legend_double_clicked)
            if self.rows:
                legend.setVisible(self.has_legend())

    def names_follow(self, datasets: dict[str, str]) -> bool:
        """The dataset that a curve shows now, by its key, where the same curve
        shows one after the other. A typed name goes and comes with its dataset:
        the spectrum of C- had the name typed for that of C+. Whether one of
        them is another dataset than before."""
        others = {key: one for key, one in datasets.items() if self._curves_of.get(key, one) != one}
        for key, dataset in others.items():
            if key in self.names:
                self._names_of[key, self._curves_of[key]] = self.names.pop(key)
            if (name := self._names_of.pop((key, dataset), None)) is not None:
                self.names[key] = name
        self._curves_of |= datasets
        return bool(others)

    def curves_of(self, datasets: dict[str, str]) -> None:
        """The graph is about to show these datasets (:meth:`names_follow`).
        What was typed for the axes and drawn stays, and that is said."""
        if not self.names_follow(datasets):
            return
        self.show_legend(self.rows)
        own = [axis.own for axis in self.axes.values()]
        kept = [
            word for word, there in (
                ("titles", any("title" in one for one in own)),
                ("ranges", any("from" in one or "to" in one for one in own)),
                ("drawing", bool(self.drawing.records())),
            ) if there
        ]
        if kept:
            say_in_window(self.window, f"Another dataset. Kept from the one before: {', '.join(kept)}.", 8000)

    def show_legend(self, rows: list[tuple]) -> None:
        """Fill the legend: (curve, key, usual name) of each row."""
        self.rows = list(rows)
        self.legend.clear()
        for curve, key, usual in self.rows:
            name = self.names.get(key)
            self.legend.addItem(curve, html_text(usual) if name is None else typed_html(name))
        self._place_legend()
        self.legend.setVisible(self.has_legend())

    def has_legend(self) -> bool:
        return bool(self.rows) and (self._legend_usual() if self.legend_shown is None else self.legend_shown)

    def set_legend(self, shown: bool | None) -> None:
        """Show or hide it; None: as usual."""
        self.legend_shown = shown
        self.legend.setVisible(self.has_legend())
        self.changed.emit()

    def _tick_legend(self, action: QAction) -> None:
        action.setCheckable(True)
        action.setChecked(self.has_legend())

    def _place_legend(self) -> None:
        if self.legend_place is not None:
            self.legend.anchor(self.legend_place, self.legend_place)

    def _drag_legend(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        event.accept()
        legend = self.legend
        place, room = legend.pos() + event.pos() - event.lastPos(), legend.parentItem().boundingRect()
        self.legend_place = [
            min(1.0, max(0.0, float(at) / free)) if free > 0 else 0.0
            for at, free in ((place.x(), room.width() - legend.width()), (place.y(), room.height() - legend.height()))
        ]
        self._place_legend()
        if event.isFinish():
            self.changed.emit()

    def _legend_double_clicked(self, _legend, event) -> None:
        for (_curve, key, usual), (_sample, label) in zip(self.rows, self.legend.items):
            if label.sceneBoundingRect().contains(event.scenePos()):

                def done(text: str, key=key, usual=usual) -> None:
                    if text.strip() and text != usual:
                        self.names[key] = text
                    else:
                        self.names.pop(key, None)
                    self.show_legend(self.rows)
                    self.changed.emit()

                self._edit(self.names.get(key, usual), label, done)
                return

    # ................................................... kept with the window
    def state(self, *, options: bool = False) -> dict:
        state = {
            **super().state(options=options), "frame": self.framed(), "names": dict(self.names),
            "legend_shown": self.legend_shown, "legend": list(self.legend_place or ()), "drawing": self.drawing.records(),
        }
        return {key: value for key, value in state.items() if value or value is False and key == "legend_shown"}

    def _style(self) -> dict:
        # (A legend that is as usual anyway is none to keep.)
        shown = self.legend_shown is not None and self.legend_shown != self._legend_usual()
        kept = {"frame": True, "legend_shown": shown, "legend": self.legend is not None and self.has_legend()}
        return {key: value for key, value in self.state().items() if kept.get(key)}

    def restore(self, state) -> list[str]:
        forgotten = super().restore(state)
        state = state if isinstance(state, dict) else {}
        self.names = {str(key): name for key, name in _part(state, "names").items() if taken("title", name)}
        self._names_of = {}
        place = state.get("legend")
        if isinstance(place, (list, tuple)) and len(place) == 2 and all(taken("from", one) is not None for one in place):
            self.legend_place = [min(1.0, max(0.0, float(one))) for one in place]
        elif self.legend_place is not None:
            self.legend_place = None
            self.legend.anchor((0, 0), (0, 0), self.legend.opts["offset"])
        shown = state.get("legend_shown")
        self.legend_shown = shown if isinstance(shown, bool) else None
        if self.legend is not None:
            self.show_legend(self.rows)
        self.drawing.set_records(state.get("drawing"))
        self.set_frame(state.get("frame") is True)
        return forgotten


class ImageLook(AxesLook):
    """The look of the axes beside an image. Its layers share it; what is drawn
    on the image is kept with the image. A typed range says which part of the
    axis is seen, in either order: it turns no image over."""

    on_image = True

    def __init__(
        self,
        window: QWidget,
        plot: pg.PlotItem,
        show_image: Callable[[], None],
        image_rect: Callable[[], QRectF],
        *,
        sides: Sequence[str] = ("top", "left"),
        is_drawing: Callable[[], bool] = lambda: False,
    ) -> None:
        """``show_image`` shows all of the image, which lies in ``image_rect``,
        and then calls :meth:`put_ranges`; ``is_drawing`` says whether the mouse
        is the drawing tools'."""
        super().__init__(window, "image", plot, show_image, sides)
        self._image_rect, self._is_drawing = image_rect, is_drawing
        self._usual_room = plot.layout.getContentsMargins()
        self._shown = {name: self.shows(name) for name in self.axes}
        view = plot.vb
        view.autoRange = self._then_typed_ranges(view.autoRange, always=True)
        view.updateAutoRange = self._then_typed_ranges(view.updateAutoRange)
        if view.menu is not None:
            self._take_menu(view.menu)
            self.add_to_menu("Axis…", self.open_dialog)

    def is_drawing(self) -> bool:
        return self._is_drawing()

    def _edges(self, axis: LookAxis) -> tuple[float, float]:
        """Of the image, from its first pixel to its last."""
        rect = self._image_rect()
        return (rect.left(), rect.right()) if axis.level else (rect.top(), rect.bottom())

    def shows(self, name: str) -> list:
        # (Without the rounding of the last digits, as of binned pixels.)
        return [self.usual(name), *(float(f"{end:.9g}") for end in self._edges(self.axes[name]))]

    def image_changed(self) -> None:
        """Another image is shown: what was typed for other numbers goes."""
        before, self._shown = self._shown, {name: self.shows(name) for name in self.axes}
        for name, axis in self.axes.items():
            if self._shown[name] != before[name]:
                self.forget(axis)

    def _kept_as(self, name: str) -> str:
        return "top" if self.axes[name].level else "left"  # (the Slice viewer has them on other sides)

    def _make_room(self, x: int, y: int = 1) -> None:
        left, top, right, below = self._usual_room
        if "left" not in self.axes:
            left = max(left, x)
        if "right" not in self.axes:
            right = max(right, x)
        self.plot.layout.setContentsMargins(left, top if "top" in self.axes else max(top, y // 2), right, max(below, y // 2))

    def _ends(self, axis: LookAxis) -> list[float] | None:
        """The typed range, up to the edge of the image where one end is typed."""
        typed = [axis.own.get(key) for key in ("from", "to")]
        if typed == [None, None]:
            return None
        ends = [edge if end is None else end for end, edge in zip(typed, sorted(self._edges(axis)))]
        if None not in typed:
            ends.sort()
        return ends if ends[0] < ends[1] else None

    def _draw(self, name: str, *, ranged: bool) -> None:
        # (With 1:1 the room that the numbers take decides what is seen.)
        super()._draw(name, ranged=ranged or bool(self.plot.vb.state["aspectLocked"]) and self.at_home())

    def put_ranges(self, chosen: Sequence[bool] = (True, True)) -> None:
        self._show({name: ends for wanted, (name, axis) in zip(chosen, self.axes.items()) if wanted and (ends := self._ends(axis))})

    def show_all(self, name: str) -> None:
        ranges = {one: ends for one, axis in self.axes.items() if (ends := self._ends(axis))}
        if not self.plot.vb.state["aspectLocked"]:
            self._show({name: ranges.get(name) or sorted(self._edges(self.axes[name]))})
        elif name in ranges:
            self._show(ranges)
        else:
            self.autoscale()

    def _show(self, ranges: dict[str, list[float]]) -> None:
        if not ranges:
            return
        view = self.plot.vb
        asked = {("xRange" if self.axes[name].level else "yRange"): ends for name, ends in ranges.items()}
        view.setRange(**asked, padding=0.0)
        if len(asked) == 1 and view.state["aspectLocked"]:
            # With 1:1 this end to end, and of the other axis what has room
            # beside it. (Asked for still, all of it would come back.)
            for _round in range(3):  # the numbers there are now may leave the plot another size
                x, y = view.viewRange()
                view.setRange(xRange=x, yRange=y, padding=0.0)
                self.plot.getViewWidget().settle_axis_sizes()
                view.setRange(**asked, padding=0.0)
            x, y = view.viewRange()
            view.setRange(xRange=x, yRange=y, padding=0.0)

    def at_home(self) -> bool:
        """Whether the image, or what was typed of it, is seen: not zoomed."""
        asked, ends = self.plot.vb.state["targetRange"], [self._ends(axis) for axis in self.axes.values()]
        for axis, typed, other, (low, high) in zip(self.axes.values(), ends, ends[::-1], asked):
            first, last = typed or sorted(self._edges(axis))
            slack = 1e-6 * (last - first)
            if not typed and other and self.plot.vb.state["aspectLocked"]:
                continue
            if low > first + slack or high < last - slack or typed and (low < first - slack or high > last + slack):
                return False
        return True
