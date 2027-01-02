"""How a graph of curves is drawn: the titles, ranges, ticks and numbers of its
axes, a frame, the names in its legend, as the user typed them, the style of its
texts, and what is drawn over it with the drawing tools (:mod:`pyathina.drawing`).

Only the look: the real titles, units and names of the curves stay what they are
(:mod:`pyathina.graph_axis`). A panel of a figure takes the look of its window
(:class:`pyathina.figure_window.PanelAxes` has what is typed on the page).
The axes beside an image have the same, without frame and legend
(:class:`ImageLook`).

Double-click the numbers of an axis for the Axis dialog (:mod:`pyathina.axis_dialog`),
a title or a name in the legend to type over it (:mod:`pyathina.graph_text` has the
codes for small letters, signs and styles); the legend can be dragged. Right-click >
Text… sets the font, size and color of each text (:mod:`pyathina.text_dialog`). When an axis comes to
show something else (a scale, another unit, Show as), what was typed for it is
forgotten.

:meth:`GraphLook.state` is what an experiment keeps of it::

    {"typed": {"bottom": {"title", "from", "to", "reverse", "step", "minor", "ticks", "labels", "decimals",
                          "title_style", "numbers_style", "of"}},
     "frame": True, "title": "…", "title_style": {…}, "title_shown": False, "names": {curve: name},
     "legend_style": {…}, "name_styles": {curve: {…}}, "legend_order": [curve, …],
     "legend_shown": True, "legend": [x, y], "drawing": [record, …]}

with only what was typed or chosen; ``of`` is what the axis showed, and for an
axis that shows something else the look is not taken back. ``from`` of a graph is
the end that is seen first; ``reverse`` of a graph is True where the axis runs from
high to low, and of an image where it runs the other way than athina draws it.
The style of a name goes before that of the legend, which a new name begins with.
Save default keeps the same in the settings, for each kind of graph, without
titles, ranges, reverse, steps, names, their own styles and drawing. What is drawn stays at its
numbers when an axis comes to show something else.

The graphs of the tools (Peak fitting, Sum rules and others) have a look of no
kind: it lasts while the window is open. There a window can have its x axis from
high to low, and two graphs can share one.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Sequence

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QPen, QTextDocumentFragment
from PyQt6.QtWidgets import QApplication, QGraphicsRectItem, QLineEdit, QMenu, QWidget

from pyathina.axis_dialog import AxisDialog
from pyathina.drawing import DrawingLayer, overlay_group
from pyathina.graph_axis import (
    FOR_ALL,
    GRAPH_AXES,
    KEYS,
    STYLES,
    RIGHT,
    LookAxis,
    low_to_high,
    own_of,
    shown_now,
    taken,
    typed_range,
    usual_size,
    usual_title,
)
from pyathina.graph_menu import OF_AXIS, OF_GRAPH, OrderedMenu, show_as_menu, tick
from pyathina.graph_text import styled_html, taken_style, typed_html, typed_plain
from pyathina.info_cursor import label_parts, log_axes, to_view
from pyathina.plain_text import html_text
from pyathina.plot_options import boxes, modes_on
from pyathina.right_axis import RightAxis
from pyathina.settings import app_settings
from pyathina.text_dialog import TextDialog
from pyathina.theme import tokens
from pyathina.ui_features import say_in_window

DEFAULTS_KEY = "profiles/graph_look_default"
BESIDE = 20.0  # pixels beside the legend that are still in it, for a name that is dragged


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


def added_curve_keys(item_ids: Sequence[str], *before: str) -> list[str]:
    """Of the names typed in the legend for the added curves, by their datasets.
    One dataset can be there twice, with a name typed for each. ``before``:
    datasets that are counted already."""
    keys, seen = [], dict.fromkeys(before, 1)
    for item_id in item_ids:
        count = seen[item_id] = seen.get(item_id, 0) + 1
        keys.append(f"{item_id}:{count}" if count > 1 else item_id)
    return keys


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
    has_scales = False  # whether its axes can be logarithmic
    has_autoscale = True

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
        self.text_dialog: TextDialog | None = None
        self.clicked = QPointF()  # where in the scene, for the right-click menus
        self._axis_menu: OrderedMenu | None = None
        self._axis_clicked = ""
        plot.scene().sigMouseClicked.connect(self._note_click)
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
        self.menu = OrderedMenu(menu, OF_GRAPH)
        self.add_to_menu = self.menu.add

    def open_axis_menu(self, axis: LookAxis, event) -> None:
        """The right-click menu of an axis."""
        if self._axis_menu is None:
            self._axis_menu = self._make_axis_menu()
        self._axis_clicked, self.clicked = axis.orientation, event.scenePos()
        self._axis_menu.menu.popup(event.screenPos().toPoint())

    def _make_axis_menu(self) -> OrderedMenu:
        menu = OrderedMenu(QMenu(self.plot.getViewWidget()), OF_AXIS)
        now = lambda: self._axis_clicked  # noqa: E731
        menu.add("Axis…", lambda: self.open_dialog(now()))
        menu.add("Text…", lambda: self.open_text_dialog(self.text_at(self.clicked) or f"{now()} numbers"))
        ticked = {
            "Log": (lambda: self.axes[now()].logMode, lambda on: self.set_log(now(), on)),
            "Grid": (lambda: self.axes[now()].side() == "grid", lambda on: self.set_grid([now()], on)),
            "Reverse": (lambda: self.turned(now())[0], lambda on: self.set_reverse(now(), on)),
        }
        if self.on_image:
            del ticked["Grid"]
        if not self.has_scales:
            del ticked["Log"]
        for text, (is_on, choose) in ticked.items():
            menu.add(text, lambda is_on=is_on, choose=choose: choose(not is_on()), lambda action, is_on=is_on: tick(action, is_on()))
        return menu

    def _note_click(self, event) -> None:
        self.clicked = event.scenePos()

    def _add_dialogs_to_menu(self) -> None:
        self.add_to_menu("Axis…", self.open_dialog)
        self.add_to_menu("Text…", lambda: self.open_text_dialog(self.text_at(self.clicked)))

    # ............................................................ the axes
    def there(self) -> bool:
        """Whether it is still there: a panel of a figure can be taken away."""
        return True

    def turned(self, name: str) -> tuple[bool, bool]:
        """Whether an axis is reversed (the box Reverse), and whether it is
        while nobody changed that."""
        raise NotImplementedError

    def _turn_as_typed(self, name: str) -> None:
        raise NotImplementedError

    def typed(self, name: str) -> dict:
        """What was typed for an axis, its range from low to high."""
        now, usual = self.turned(name)
        typed = low_to_high(self.axes[name].own, now, self.on_image)
        typed.pop("reverse", None)
        return typed if now == usual else {**typed, "reverse": now}

    def usual(self, name: str) -> str:
        """The title without a typed one."""
        return usual_title(self.axes[name])

    def unit(self, name: str) -> str:
        axis = self.axes[name]
        if axis.named is not None:
            return label_parts(axis.named)[1]
        return "" if any(modes_on(self.plot).values()) else axis.labelUnits or label_parts(axis.labelText)[1]

    def shows(self, name: str):
        """What an axis shows: its look was typed for that, and for nothing
        else."""
        return self.usual(name)

    def axis_names(self) -> list[str]:
        """The axes that are there now."""
        return list(self.axes)

    def view_of(self, name: str) -> pg.ViewBox:
        """The view that an axis is of."""
        return self.plot.vb

    def _seen(self, axis: LookAxis) -> Sequence[float]:
        """The ends of an axis in the window."""
        return self.view_of(axis.orientation).viewRange()[0 if axis.level else 1]

    def now(self, name: str) -> dict:
        """What is seen of an axis, whoever chose it."""
        axis = self.axes[name]
        length = max(1.0, axis.size().width() if axis.level else axis.size().height())
        marks, numbers = axis.places(length)
        return {
            **shown_now(self._seen(axis), axis.scale, axis.logMode, marks, numbers, length),
            "title": self.usual(name), "ticks": axis.side(), "reverse": self.turned(name)[0],
            "labels": axis.labels,
        }

    def automatic(self, name: str) -> None:
        """All that the Axis dialog sets."""
        own = self.axes[name].own
        self._put(name, {key: own[key] for key in STYLES if key in own})
        self.changed.emit()

    def all_automatic(self) -> None:
        """All axes, but for what belongs to one of them."""
        for key in FOR_ALL:
            self.set_all(key, None)

    def set(self, name: str, key: str, value) -> None:
        """Take what was typed for an axis; None: automatic again."""
        self._take(name, {key: value})
        self._draw(name, ranged=key in ("from", "to"))

    def set_all(self, key: str, value) -> None:
        """:meth:`set`, for every axis that is there. (One that comes later with
        a curve would bring back what was made automatic in the meantime.)"""
        for name in self.axis_names():
            self.set(name, key, value)

    def _take(self, name: str, typed: dict) -> None:
        own = self.axes[name].own
        for key, value in typed.items():
            if value is None:
                own.pop(key, None)
            else:
                own[key] = value

    def set_range(self, name: str, low: float | None, high: float | None, reverse: bool, *, box: str = "") -> None:
        """The range of an axis as the Axis dialog has it. Reverse alone turns
        it round where it is: a zoom stays. ``box``: the one that is typed in
        (a figure counts its steps by it)."""
        before = self.typed(name)
        self._take(name, typed_range(low, high, reverse, self.turned(name)[1], self.on_image))
        self._turn_as_typed(name)
        after = self.typed(name)
        self._draw(name, ranged=any(before.get(key) != after.get(key) for key in ("from", "to")))

    def set_reverse(self, name: str, reverse: bool) -> None:
        typed = self.typed(name)
        self.set_range(name, typed.get("from"), typed.get("to"), reverse)

    def autoscale_axis(self, name: str) -> None:
        """All along one axis, also where a range was typed for it."""
        self.set_range(name, None, None, self.turned(name)[0])
        self.show_all(name)
        self.changed.emit()

    def axes_now(self) -> dict:
        """What the Axis dialog can change, for :meth:`put_axes`."""
        return {
            "typed": {name: {key: own[key] for key in KEYS if key in own} for name in self.axis_names() for own in (self.axes[name].own,)},
            "of": {name: self._typed_of(name) for name in self.axis_names()},
            "frame": self.framed(), "view": self._view_now(),
        }

    def _typed_of(self, name: str) -> tuple:
        return self.shows(name), modes_on(self.plot)

    def put_axes(self, before: dict, *, ranges: bool) -> None:
        """The axes as they were; not one that shows something else since.
        ``ranges``: what is seen of them, too. Without, a zoom stays."""
        view = before["view"] if ranges else self._view_now()
        still = [name for name in self.axis_names() if before["of"].get(name) == self._typed_of(name)]
        for name in still:
            own = self.axes[name].own
            self._put(name, {**{key: own[key] for key in STYLES if key in own}, **before["typed"][name]})
        if before["frame"] != self.framed():
            self.set_frame(before["frame"])
        self._put_view(view, still)
        self.changed.emit()

    def _view_now(self):
        raise NotImplementedError

    def _put_view(self, view, names: Sequence[str]) -> None:
        raise NotImplementedError

    def set_grid(self, names: Sequence[str], shown: bool) -> None:
        """Lines across the graph, in place of the ticks of these axes."""
        for name in names:
            self.set(name, "ticks", "grid" if shown else None)
            if not shown and self.axes[name].side() == "grid":  # (Preferences have them)
                self.set(name, "ticks", "inside")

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
        self._turn_as_typed(name)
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
            for view in {self.view_of(name) for name in self.axes}:
                view.sigRangeChanged.connect(self.dialog.drawn_anew)
        self.dialog.open_for(name or self.dialog.axis)

    def close_dialog(self) -> None:
        if self.dialog is not None:
            self.dialog.leave()
        dialogs, self.dialog, self.text_dialog = (self.dialog, self.text_dialog), None, None
        for dialog in dialogs:
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()

    # ............................................................ its texts
    def open_text_dialog(self, text: str = "") -> None:
        """For one of :meth:`texts`, or the one it was open for."""
        if self.text_dialog is None:
            self.text_dialog = TextDialog(self)
        self.text_dialog.open_for(text)

    def texts(self) -> dict[str, str]:
        """Its texts, by what the Text window calls them."""
        return {
            f"{name} {part}": f"{name.capitalize()} axis, {part}" for name in self.axis_names() for part in ("title", "numbers")
        }

    def text_at(self, place: QPointF) -> str:
        """The text at a place of the scene; empty: none."""
        for name, axis in self.axes.items():
            if axis.label.isVisible() and axis.label.sceneBoundingRect().contains(place):
                return f"{name} title"
            # (With grid lines its own rectangle has the whole plot.)
            if axis.isVisible() and self.plot.mapRectToScene(axis.geometry()).contains(place):
                return f"{name} numbers"
        return ""

    def style_of(self, text: str) -> dict:
        """What was chosen for a text."""
        name, _, part = text.partition(" ")
        return self.axes[name].own.get(f"{part}_style", {})

    def usual_style(self, text: str) -> dict:
        """The size and color of a text for which none was chosen."""
        axis, _, part = text.partition(" ")
        axis = self.axes[axis]
        color = axis.labelStyle.get("color") if part == "title" else pg.AxisItem.textPen(axis).color().name()
        return {"size": usual_size(), "color": color}

    def put_styles(self, styles: dict[str, dict]) -> None:
        """Styles in place of those the texts have."""
        for text, style in styles.items():
            name, _, part = text.partition(" ")
            self.set(name, f"{part}_style", style or None)

    def words_of(self, text: str) -> tuple[str | None, str] | None:
        """What was typed for a text, and what it says without that; None for
        one that is not typed, as the numbers."""
        name, _, part = text.partition(" ")
        return (self.axes[name].own.get("title"), self.usual(name)) if part == "title" else None

    def put_words(self, text: str, words: str | None) -> None:
        """Words typed for a text; None: as usual."""
        self.set(text.partition(" ")[0], "title", words)

    # ................................................... kept with the window
    def state(self, *, options: bool = False) -> dict:
        """What was typed. (An experiment does not keep Show as, so
        neither what was typed for the axes of what it draws. A figure keeps
        it: ``options``.)"""
        if not options and any(modes_on(self.plot).values()):
            return {}
        there = self.axis_names()
        typed = {
            name: {**axis.own, "of": self.shows(name)} for name, axis in self.axes.items()
            if axis.own and (name in there or axis.own != self._default.get(name))
        }
        return {"typed": typed} if typed else {}

    def restore(self, state) -> list[str]:
        """The look that :meth:`state` kept; the usual one without. The axes
        that show something else since, and had a range or Reverse."""
        forgotten, self._default = [], {}
        for name in self.axes:
            typed = _part(_part(state, "typed"), name)
            if typed.get("of", self.shows(name)) != self.shows(name):
                if typed.keys() & {"from", "to", "reverse"}:
                    forgotten.append(name)
                typed = {}
            self._put(name, own_of(typed))
        self.changed.emit()
        return forgotten

    def begin(self) -> None:
        """As a new one: with the default of its kind, if there is one. The
        right axis of a graph is as the left one while none was kept for it."""
        default = _part(_defaults(), self.kind)
        typed = {"right": _part(default, "typed").get("left"), **_part(default, "typed")}
        typed = {name: typed.get(self._kept_as(name)) for name in self.axes}
        self.restore({**default, "typed": typed})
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
        defaults = _defaults()
        # (What was kept for an axis that is not there now stays.)
        typed = {**_part(defaults.pop(self.kind, None), "typed"), **{
            self._kept_as(name): {key: self.axes[name].own[key] for key in (*FOR_ALL, *STYLES) if key in self.axes[name].own}
            for name in self.axis_names()
        }}
        typed = {name: style for name, style in typed.items() if style}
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
    """The lines of a graph where it has no axis: above, and at the right or
    the left, with the ticks inside of the axes opposite."""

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
        ends = {"left": (area.topLeft(), area.bottomLeft(), 1.0), RIGHT: (area.topRight(), area.bottomRight(), -1.0)}
        for name, opposite in (("left", RIGHT), (RIGHT, "left")):
            if self.plot.getAxis(name).isVisible():
                continue
            start, end, inwards = ends[name]
            p.setPen(QPen(self.plot.getAxis(opposite).pen()))
            p.drawLine(start, end)
            for pen, y, length in self._ticks.get(opposite, ()):
                p.setPen(pen)
                p.drawLine(QPointF(start.x(), area.top() + y), QPointF(start.x() + inwards * length, area.top() + y))


class _LegendGrip(QGraphicsRectItem):
    """The legend for a mouse that drags, where a range lies over it (XPS
    background). Nothing is seen of it. Only the inside of a range gives way:
    it has room beside the legend, a line or a point under it has none."""

    def __init__(self, legend: pg.LegendItem, drag: Callable) -> None:
        super().__init__(legend)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setZValue(2000.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.mouseDragEvent = drag
        legend.geometryChanged.connect(self._fit)
        self._fit()

    def _fit(self) -> None:
        self.setRect(self.parentItem().boundingRect())

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.exit:
            return
        others = [item for item in self.scene().itemsNearEvent(event, hoverable=True) if item is not self]
        if others and isinstance(others[0], pg.LinearRegionItem):
            event.acceptDrags(Qt.MouseButton.LeftButton)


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
        curve_menu: Callable[[QPointF], QMenu | None] = lambda place: None,
        shares_x: GraphLook | None = None,
        right: RightAxis | None = None,
        scales: bool = True,
    ) -> None:
        """``kind``: "line", "z", "t", "plane", "xps" or "saved"; None: a graph
        of a tool, whose look lasts while its window is open. ``autoscale``
        shows all of the graph, as pyqtgraph does without it; ``legend_usual``
        says whether it has a legend while nobody chose; ``curve_clicked`` is
        told of a double-click on the plot and says whether a curve was there;
        ``curve_menu``: the right-click menu of the curve at a place, if any;
        ``shares_x``: the graph over this one, that its x axis is linked to;
        ``right``: its other y axis; ``scales`` False: no log axes, as what it
        shows would not go along with them."""
        self.right = right
        super().__init__(window, kind, plot, autoscale or plot.autoRange, GRAPH_AXES if right is None else (*GRAPH_AXES, RIGHT))
        view = plot.vb
        # A typed end holds wherever pyqtgraph chooses the range.
        show_all = self._then_typed_ranges(view.autoRange, always=True)
        view.autoRange = show_all
        view.updateAutoRange = self._then_typed_ranges(self._typed_at_once(view, GRAPH_AXES))
        if right is not None:
            beside = right.view
            whole = beside.autoRange

            def all_of_it(*args, **kwargs) -> None:
                whole(*args, **kwargs)
                self._put_range(RIGHT)

            def all_of_both(*args, **kwargs) -> None:
                show_all(*args, **kwargs)
                all_of_it()

            beside.autoRange, view.autoRange = all_of_it, all_of_both
            beside.updateAutoRange = self._typed_at_once(beside, (None, RIGHT))
        self.x_mate = shares_x
        if shares_x is not None:
            shares_x.x_mate = self
            for one in (view, shares_x.plot.vb):
                one.linkedViewChanged = _lined_up(one)
        self._take_title()
        self._take_legend(legend, legend_usual)
        menu = view.menu
        self.has_scales = scales and menu is not None and kind != "plane"  # (that is an image)
        if menu is None:  # (a small graph, without pyqtgraph's)
            menu, view.mouseClickEvent = QMenu(plot.getViewWidget()), self._open_small_menu
        self._tell_of_clicks(curve_clicked, curve_menu)
        self._take_menu(menu)
        self.add_to_menu("Title", self._title_ticked, lambda action: tick(action, self.has_title()))
        if legend is not None:
            self.add_to_menu("Legend", lambda: self.set_legend(not self.has_legend()), lambda action: tick(action, self.has_legend()))
        self._add_dialogs_to_menu()
        if self.has_scales:
            self.menu.put("Show as", show_as_menu(plot, menu).menuAction())
        for action in plot.scene().contextMenu:  # (pyqtgraph's own, which it adds to the menu that is there)
            action.setText("Export…")
            self.menu.put("Export…", action)
        self.frame = _Frame(plot)
        for mode, box in boxes(plot).items():
            box.toggled.connect(lambda _on, mode=mode: self._option_toggled(mode))
        self._make_drawing()

    def _open_small_menu(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            self.menu.menu.popup(event.screenPos().toPoint())

    def _tell_of_clicks(self, curve_clicked: Callable[[QPointF], bool] | None, curve_menu: Callable[[QPointF], QMenu | None]) -> None:
        view = self.plot.vb
        clicked = view.mouseClickEvent

        def click(event) -> None:
            self.clicked = event.scenePos()  # (for the menu, which opens before the scene tells of the click)
            if curve_clicked is not None and event.double() and event.button() == Qt.MouseButton.LeftButton and curve_clicked(event.scenePos()):
                event.accept()
            elif event.button() == Qt.MouseButton.RightButton and (menu := curve_menu(event.scenePos())) is not None:
                event.accept()
                menu.popup(event.screenPos().toPoint())
            else:
                clicked(event)

        view.mouseClickEvent = click

    # ......................................................... the drawing tools
    def _make_drawing(self) -> None:
        """Text and shapes over the graph, as on an image."""
        view, widget = self.plot.vb, self.plot.getViewWidget()
        self.drawing = DrawingLayer(view, parent=widget)
        self.drawing.on_graph = self.kind != "plane"
        if self.drawing.on_graph:  # (the image of a plane has no log axes)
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
            self._grip.setVisible(not active)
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
    def axis_names(self) -> list[str]:
        return [name for name, axis in self.axes.items() if axis.isVisible() or name == "bottom"]

    def view_of(self, name: str) -> pg.ViewBox:
        return self.plot.vb if name in GRAPH_AXES else self.right.view

    def turned(self, name: str) -> tuple[bool, bool]:
        return self._is_turned(name), self._usually_turned(name)

    def _is_turned(self, name: str) -> bool:
        view = self.view_of(name)
        return view.xInverted() if name == "bottom" else view.yInverted()

    def automatic(self, name: str) -> None:
        super().automatic(name)
        self.set_frame(False)

    def all_automatic(self) -> None:
        super().all_automatic()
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
        if name == "bottom" and self.x_mate is not None:
            self.x_mate._take_ends(self.axes[name].own)
        super()._draw(name, ranged=ranged)

    def _take_ends(self, own: dict) -> None:
        """What was typed for the range of the x axis that two graphs share."""
        ends = {key: own.get(key) for key in ("from", "to", "reverse")}
        if ends != {key: self.axes["bottom"].own.get(key) for key in ends}:
            self._take("bottom", ends)
            self._draw("bottom", ranged=False)

    def _make_room(self, x: int, *y: int) -> None:
        # (A title stands 5 pixels out: subscripts of a large one were cut there.)
        below = 5 if self.axes["bottom"].large_title else 1
        self.plot.layout.setContentsMargins(1, max(1, max(y) // 2), x, below)

    def show_all(self, name: str) -> None:
        view, mate, leading = self.plot.vb, self.x_mate, self._leading(name)
        if leading is not self:
            leading.show_all(name)
            return
        if name == RIGHT:  # (the autoscale of the window moves the other axes, too)
            view = self.right.view
            follows = view.state["autoRange"][1]
            view.autoRange()
            view.state["autoRange"][1] = follows
            return
        kept, follows = view.viewRange(), list(view.state["autoRange"])
        beside = None if self.right is None else (self.right.view.viewRange()[1], self.right.view.state["autoRange"][1])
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
        if beside is not None and not self.right.left_is_empty:
            self.right.view.setRange(yRange=beside[0], padding=0.0, disableAutoRange=False)
            self.right.view.state["autoRange"][1] = beside[1]

    def axis_is_back(self, name: str) -> None:
        """A curve came to an axis that was not there."""
        self._turn_as_typed(name)
        self.show_all(name)

    def axes_now(self) -> dict:
        return {**super().axes_now(), "log": {name: self.is_log(name) for name in self.axis_names()}}

    def put_axes(self, before: dict, *, ranges: bool) -> None:
        for name in self.axis_names():
            if before["log"].get(name, self.is_log(name)) != self.is_log(name):
                self.set_log(name, before["log"][name])
        super().put_axes(before, ranges=ranges)

    def _view_now(self) -> dict[str, tuple]:
        """The range of each axis, and whether it follows new values."""
        found = {}
        for name in self.axis_names():
            view, number = self._leading(name).view_of(name), 0 if name == "bottom" else 1
            found[name] = view.viewRange()[number], view.state["autoRange"][number]
        return found

    def _put_view(self, view: dict[str, tuple], names: Sequence[str]) -> None:
        for name in names:
            if name in view:
                its, number = self._leading(name).view_of(name), 0 if name == "bottom" else 1
                ends, follows = view[name]
                its.setRange(**{("xRange", "yRange")[number]: ends}, padding=0.0, disableAutoRange=False)
                its.state["autoRange"][number] = follows

    def is_log(self, name: str) -> bool:
        return self.axes[name].logMode

    def set_log(self, name: str, log: bool) -> None:
        right = self.right
        if name == RIGHT:
            right.set_log(log)
        else:
            if name == "left" and right is not None and right.axis.isVisible():
                right.set_log(right.log)  # (it went with the left one until now)
            for look in self._sharing(name):
                (look.plot.ctrl.logXCheck if name == "bottom" else look.plot.ctrl.logYCheck).setChecked(log)
        self.changed.emit()

    def _option_toggled(self, mode: str) -> None:
        for name in ("left", RIGHT) if self.right is not None else ("left",):
            self.forget(self.axes[name])
        if mode in ("fftMode", "phasemapMode"):
            self.forget(self.axes["bottom"])

    def _typed_at_once(self, view: pg.ViewBox, names: Sequence[str | None]) -> Callable:
        """``updateAutoRange`` of ``view``, that sets the typed ends of its axes,
        ``names``, with the range it finds. Not all of the graph first: what is
        drawn at a size of the screen then asked for another range, at every
        paint."""
        update, set_range = view.updateAutoRange, view.setRange

        def set_typed(**found) -> None:
            for name, key in zip(names, ("xRange", "yRange")):
                if key in found and name is not None:
                    found[key] = self.with_typed_ends(name, found[key])
            view.setRange = set_range
            set_range(**found)

        def call() -> None:
            view.setRange = set_typed
            try:
                update()
            finally:
                view.setRange = set_range

        return call

    def _usually_turned(self, name: str) -> bool:
        """Whether the window itself has an axis from high to low, as binding
        energies."""
        before = self.axes[name].turned_before
        return self._is_turned(name) if before is None else before

    def _asked_turned(self, name: str) -> bool:
        """Whether an axis whose two ends are not both typed runs from high to
        low: as the user wants it, else as the window has it."""
        return self.axes[name].own.get("reverse", self._usually_turned(name))

    def _turn_as_typed(self, name: str) -> None:
        turned, ends = self._typed_range(name, self._seen(self.axes[name]))
        self._turn(name, self._asked_turned(name) if ends is None else turned)

    def _leading(self, name: str) -> GraphLook:
        """The graph that this axis is lined up with: the upper one of two with
        one x axis, else this one."""
        mate = self.x_mate
        return mate if name == "bottom" and mate is not None and self.plot.vb.linkedView(0) is mate.plot.vb else self

    def _typed_range(self, name: str, now: Sequence[float]) -> tuple[bool, list[float] | None]:
        """Whether an axis runs from high to low, and its range with the typed
        ends in place of those it has ``now``; None: none is typed."""
        axis = self.axes[name]
        ends = [axis.own.get(key) for key in ("from", "to")]
        typed = [None if end is None else to_view(end / axis.scale, axis.logMode) for end in ends]
        typed = [None if end is None or not math.isfinite(end) else end for end in typed]
        both = None not in typed and typed[0] != typed[1]
        turned = typed[0] > typed[1] if both else self._leading(name)._asked_turned(name)
        first, last = (now if end is None else end for end, now in zip(typed, now[::-1] if turned else now))
        fits = typed != [None, None] and (both or first != last and (first > last) == turned)
        return turned, sorted((first, last)) if fits else None

    def with_typed_ends(self, name: str, ends: Sequence[float]) -> Sequence[float]:
        """A range of an axis, as the view has it, with the typed ends."""
        return self._typed_range(name, ends)[1] or ends

    def shows_whole(self, name: str, seen: Sequence[float], values: Sequence[float]) -> bool:
        """Whether the range ``seen`` of an axis has all of its curves, which
        reach over ``values``, or what the typed ends leave of them: not
        zoomed."""
        all_of_it = min(seen[0], values[0]), max(seen[1], values[1])
        ends = self.with_typed_ends(name, all_of_it)
        return all(abs(one - end) <= 1e-6 * (ends[1] - ends[0]) for one, end in zip(seen, ends))

    def put_ranges(self, chosen: Sequence[bool] = (True, True)) -> None:
        for name, wanted in zip(GRAPH_AXES, chosen):
            if wanted and (name == "bottom" or self.axes[name].isVisible()):
                self._put_range(name)

    def _put_range(self, name: str) -> None:
        turned, ends = self._typed_range(name, self._seen(self.axes[name]))
        for look in self._sharing(name):
            look._turn(name, look._asked_turned(name) if ends is None else turned)
        if ends is not None:
            self.view_of(name).setRange(**{"xRange" if name == "bottom" else "yRange": ends}, padding=0.0, disableAutoRange=False)

    def _turn(self, name: str, turned: bool) -> None:
        if name == "left" and self.right is not None and self.right.left_is_empty:
            return  # the view follows the right axis; turned as it was typed when it comes back
        view, usual = self.view_of(name), self._usually_turned(name)
        self.axes[name].turned_before = None if turned == usual else usual
        (view.invertX if name == "bottom" else view.invertY)(turned)

    def turn_x(self, turned: bool) -> None:
        """The window has its x axis from high to low now, or no more. So has
        an axis with a typed range, unless Reverse was ticked for it."""
        others = [look for look in self._sharing("bottom") if look._usually_turned("bottom") != turned]
        for look in others:
            typed = look.typed("bottom")
            look.axes["bottom"].turned_before = None
            look.plot.vb.invertX(turned)
            look._take("bottom", typed_range(
                typed.get("from"), typed.get("to"), typed.get("reverse", turned), turned, look.on_image
            ))
        if others:
            self.put_ranges((True, False))
        for look in others:
            look.changed.emit()

    # ........................................................... the frame
    def framed(self) -> bool:
        return self.frame.isVisibleTo(self.plot)

    def set_frame(self, shown: bool) -> None:
        self.frame.setVisible(bool(shown))
        self.changed.emit()

    def axis_painted(self, axis: LookAxis, ticks: list) -> None:
        self.frame.set_ticks(axis, ticks)

    # ............................................................ the title
    def _take_title(self) -> None:
        """The title above the graph: the one of its window, which goes on
        setting it, or a typed one in its place."""
        label = self.plot.titleLabel
        self._usual_title = label.text if label.isVisible() else None  # (HTML)
        self.title: str | None = None  # typed
        self.title_style: dict = {}  # as the user chose it
        self.title_shown = True
        self._title_of: dict = {}  # its size and color, where the window gives it others
        self._set_title = self.plot.setTitle
        self.plot.setTitle = self._title_of_window
        label.mouseClickEvent = self._title_clicked
        fit = label.updateMin

        def no_wider() -> None:  # (a title longer than the window pushed the plot out of it)
            fit()
            label.setMinimumWidth(0.0)

        label.updateMin = no_wider
        no_wider()

    def _title_of_window(self, title: str | None = None, **style) -> None:
        self._usual_title = title
        self._title_of |= style
        self._show_title()

    def _show_title(self) -> None:
        title = self._usual_title if self.title is None else typed_html(self.title)
        if title is None or not self.title_shown:
            self._set_title(None)  # takes no room
        else:
            self._set_title(styled_html(title, self.title_style), **self._title_of)
            # (pyqtgraph gives every title 30 pixels.)
            label = self.plot.titleLabel
            height = max(30.0, label.itemRect().height())
            label.setMaximumHeight(height)
            self.plot.layout.setRowFixedHeight(0, height)

    def has_title(self) -> bool:
        return self.title_shown and bool(self._usual_title if self.title is None else self.title)

    def set_title(self, title: str | None, shown: bool = True) -> None:
        """A typed title above the graph, None: as usual."""
        self.title, self.title_shown = title, shown
        self._show_title()
        self.changed.emit()

    def _title_ticked(self) -> None:
        if self.has_title():
            self.set_title(self.title, shown=False)
            return
        self.set_title(self.title)
        if not self.has_title():
            self.edit_graph_title()  # there is none to bring back

    def _title_clicked(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.plot.vb.mouseClickEvent(event)
        elif event.double() and event.button() == Qt.MouseButton.LeftButton and not self.is_drawing():
            event.accept()
            self.edit_graph_title()
        else:
            event.ignore()

    def _usual_words(self) -> str:
        return QTextDocumentFragment.fromHtml(self._usual_title or "").toPlainText()

    def edit_graph_title(self) -> None:
        usual = self._usual_words()

        def done(text: str) -> None:
            if text == usual:
                self.set_title(None, shown=bool(usual))
            else:
                self.set_title(taken("title", text), shown=bool(text.strip()))

        self._edit(usual if self.title is None else self.title, self.plot.titleLabel, done)

    # ........................................................... the legend
    def _take_legend(self, legend: pg.LegendItem | None, usual: Callable[[], bool]) -> None:
        self.legend, self._legend_usual = legend, usual
        self.names: dict[str, str] = {}  # typed, by the key of the curve
        self.legend_style: dict = {}
        self.name_styles: dict[str, dict] = {}  # of names that have another
        self._curves_of: dict[str, str] = {}  # the dataset that a curve shows
        self._names_of: dict[tuple[str, str], str] = {}  # typed for the datasets shown before
        self.legend_shown: bool | None = None  # as the user chose; None: as usual
        self.legend_place: list[float] | None = None
        self.legend_order: list[str] = []  # keys, as the user put them; others follow
        self._carried: str | None = None  # the key of the name that is dragged
        # (curve, key, usual name) of each row
        self.rows: list[tuple] = [(sample.item, label.text, label.text) for sample, label in getattr(legend, "items", ())]
        if legend is not None:
            self._grip = _LegendGrip(legend, self._drag_legend)
            self._goes_here = QGraphicsRectItem(legend)
            self._goes_here.setPen(QPen(Qt.PenStyle.NoPen))
            self._goes_here.hide()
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
                ("the title above it", self.title is not None),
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
        for curve, key, usual in self.rows_in_order():
            name = self.names.get(key)
            name = html_text(usual) if name is None else typed_html(name)
            self.legend.addItem(curve, styled_html(name, self.name_styles.get(key, self.legend_style)))
        self._place_legend()
        self.legend.setVisible(self.has_legend())
        if self.text_dialog is not None:
            self.text_dialog.refill()  # a curve came or went

    def place_of(self, key: str) -> int:
        """Of a curve in the legend; a new one comes after all others."""
        return self.legend_order.index(key) if key in self.legend_order else len(self.legend_order)

    def called(self) -> dict[int, tuple[str, str]]:
        """The w of each curve in the legend, and the name typed for it there
        as plain text, by the id of its item."""
        return {
            id(item): (usual.split(" · ")[0], typed_plain(self.names.get(key, ""))) for item, key, usual in self.rows
        }

    def rows_in_order(self) -> list[tuple]:
        return sorted(self.rows, key=lambda row: self.place_of(row[1]))

    def curves_gone(self, gone: Collection[str], renamed: Sequence[tuple[str, str]] = ()) -> None:
        """Curves were taken away, and the others of their dataset have other
        keys now (before, now): what was typed and chosen for them stays. The
        place of those gone is free: added again, they come last."""
        for kept in (self.names, self.name_styles):
            for before, now in renamed:
                kept.pop(now, None)
                if before in kept:
                    kept[now] = kept.pop(before)
        keys = dict(renamed)
        self.legend_order = [keys.get(key, key) for key in self.legend_order if key not in gone]

    def has_legend(self) -> bool:
        return bool(self.rows) and (self._legend_usual() if self.legend_shown is None else self.legend_shown)

    def set_legend(self, shown: bool | None) -> None:
        """Show or hide it; None: as usual."""
        self.legend_shown = shown
        self.legend.setVisible(self.has_legend())
        self.changed.emit()

    def _place_legend(self) -> None:
        if self.legend_place is not None:
            self.legend.anchor(self.legend_place, self.legend_place)

    def _drag_legend(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        event.accept()
        legend, before = self.legend, event.lastPos()
        if event.isStart():
            self._carried = self._name_at(event.buttonDownScenePos()) if len(self.rows) > 1 else None
        if self._carried is not None:
            if legend.boundingRect().adjusted(-BESIDE, -BESIDE, BESIDE, BESIDE).contains(event.pos()):
                self._carry_name(event)
                return
            # Out of the legend: it comes along.
            self._carried, before = None, event.buttonDownPos()
            self._goes_here.hide()
        place, room = legend.pos() + event.pos() - before, legend.parentItem().boundingRect()
        self.legend_place = [
            min(1.0, max(0.0, float(at) / free)) if free > 0 else 0.0
            for at, free in ((place.x(), room.width() - legend.width()), (place.y(), room.height() - legend.height()))
        ]
        self._place_legend()
        if event.isFinish():
            self.changed.emit()

    def _name_at(self, at: QPointF) -> str | None:
        """The key of the name that is there in the scene."""
        named = zip(self.rows_in_order(), self.legend.items)
        return next((key for (_curve, key, _usual), (_sample, label) in named if label.sceneBoundingRect().contains(at)), None)

    def _carry_name(self, event) -> None:
        """Another place for the name under the mouse: a line shows where."""
        legend, keys = self.legend, [key for _curve, key, _usual in self.rows_in_order()]
        if self._carried not in keys:  # its curve went meanwhile
            self._goes_here.hide()
            return
        names = [legend.mapRectFromItem(label, label.rect()) for _sample, label in legend.items]
        place = sum(name.center().y() < event.pos().y() for name in names)
        moves = place - keys.index(self._carried) not in (0, 1)
        between = [names[0].top(), *(0.5 * (one.bottom() + other.top()) for one, other in zip(names, names[1:])), names[-1].bottom()]
        self._goes_here.setBrush(pg.mkBrush(tokens().accent))
        self._goes_here.setRect(QRectF(0.0, between[place] - 1.0, legend.width(), 2.0))
        self._goes_here.setVisible(moves and not event.isFinish())
        if event.isFinish() and moves:
            self._move_name(self._carried, keys, place)

    def _move_name(self, name: str, keys: list[str], place: int) -> None:
        """``keys``: of the names in the legend. Those of hidden curves keep
        their places between them."""
        others = [key for key in keys if key != name]
        before = place - (keys.index(name) < place)  # of how many of the others
        order = [*self.legend_order, *(key for key in keys if key not in self.legend_order)]
        order.remove(name)
        order.insert(order.index(others[before]) if before < len(others) else order.index(others[-1]) + 1, name)
        self.legend_order = order
        self.show_legend(self.rows)
        self.changed.emit()

    def set_name(self, key: str, name: str | None) -> None:
        """A typed name in the legend, None: as usual."""
        if name is None:
            self.names.pop(key, None)
        else:
            self.names[key] = name
        self.show_legend(self.rows)
        self.changed.emit()

    def _legend_double_clicked(self, _legend, event) -> None:
        for (_curve, key, usual), (_sample, label) in zip(self.rows_in_order(), self.legend.items):
            if label.sceneBoundingRect().contains(event.scenePos()):

                def done(text: str, key=key, usual=usual) -> None:
                    self.set_name(key, None if text == usual else taken("title", text))

                self._edit(self.names.get(key, usual), label, done)
                return

    # ............................................................ its texts
    def texts(self) -> dict[str, str]:
        texts = {"title": "Title", **super().texts()}
        if self.has_legend():
            texts["legend"] = "Legend, all names"
            for _curve, key, usual in self.rows_in_order():
                name = typed_plain(self.names[key]) if key in self.names else usual
                texts[f"name {key}"] = f"Legend, {' '.join(name.split())}"
        return texts

    def name_of(self, curve) -> str:
        """Its name in the legend, as a text; empty: it is not there."""
        keys = [key for item, key, _usual in self.rows if item is curve]
        return f"name {keys[0]}" if keys and self.has_legend() else ""

    def text_at(self, place: QPointF) -> str:
        label = self.plot.titleLabel
        if label.isVisible() and label.sceneBoundingRect().contains(place):
            return "title"
        if self.has_legend() and (key := self._name_at(place)) is not None:
            return f"name {key}"
        return super().text_at(place)

    def style_of(self, text: str) -> dict:
        if text in ("title", "legend"):
            return self.title_style if text == "title" else self.legend_style
        if text.startswith("name "):
            return self.name_styles.get(text[5:], self.legend_style)
        return super().style_of(text)

    def usual_style(self, text: str) -> dict:
        if text == "title":
            size, color = (self.plot.titleLabel.opts.get(key) for key in ("size", "color"))
        elif text == "legend" or text.startswith("name "):
            size, color = self.legend.labelTextSize(), self.legend.labelTextColor()
        else:
            return super().usual_style(text)
        return {"size": float(size.removesuffix("pt")), "color": pg.mkColor(color or tokens().plot_fg).name()}

    def put_styles(self, styles: dict[str, dict]) -> None:
        others = dict(styles)
        self.title_style = others.pop("title", self.title_style)
        self.legend_style = others.pop("legend", self.legend_style)
        names = {text[5:]: others.pop(text) for text in styles if text.startswith("name ")}
        self._take_name_styles({**self.name_styles, **names})
        self._show_title()
        if self.legend is not None:
            self.show_legend(self.rows)
        super().put_styles(others)
        self.changed.emit()

    def _take_name_styles(self, styles: dict[str, dict]) -> None:
        self.name_styles = {key: style for key, style in styles.items() if style != self.legend_style}

    def words_of(self, text: str) -> tuple[str | None, str] | None:
        if text == "title":
            return self.title, self._usual_words()
        if text.startswith("name "):
            return self.names.get(text[5:]), next(usual for _curve, key, usual in self.rows if key == text[5:])
        return None if text == "legend" else super().words_of(text)

    def put_words(self, text: str, words: str | None) -> None:
        if text == "title":
            self.set_title(words)
        elif text.startswith("name "):
            self.set_name(text[5:], words)
        else:
            super().put_words(text, words)

    # ................................................... kept with the window
    def state(self, *, options: bool = False) -> dict:
        state = {
            **super().state(options=options), "frame": self.framed(), "names": dict(self.names),
            "title": self.title, "title_style": dict(self.title_style), "legend_style": dict(self.legend_style),
            "name_styles": dict(self.name_styles), "legend_order": list(self.legend_order),
            "legend_shown": self.legend_shown, "legend": list(self.legend_place or ()), "drawing": self.drawing.records(),
        }
        if not self.title_shown:
            state["title_shown"] = False
        return {key: value for key, value in state.items() if value or value is False and key in ("legend_shown", "title_shown")}

    def _style(self) -> dict:
        # (A legend that is as usual anyway is none to keep.)
        shown = self.legend_shown is not None and self.legend_shown != self._legend_usual()
        kept = {
            "frame": True, "legend_shown": shown, "legend": self.legend is not None and self.has_legend(),
            "title_style": True, "legend_style": True,
        }
        return {key: value for key, value in self.state().items() if kept.get(key)}

    def restore(self, state) -> list[str]:
        forgotten = super().restore(state)
        state = state if isinstance(state, dict) else {}
        self.names = {str(key): name for key, name in _part(state, "names").items() if taken("title", name)}
        self._names_of = {}
        self.legend_style = taken_style(state.get("legend_style"))
        self._take_name_styles({str(key): taken_style(style) for key, style in _part(state, "name_styles").items()})
        self.title_style = taken_style(state.get("title_style"))
        self.title, self.title_shown = taken("title", state.get("title")), state.get("title_shown") is not False
        self._show_title()
        order = state.get("legend_order")
        self.legend_order = list(dict.fromkeys(map(str, order))) if isinstance(order, (list, tuple)) else []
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
    on the image is kept with the image. Reverse turns the picture over, with all
    that lies on it, against the way athina draws it."""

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
        self.usually_turned = [view.xInverted(), view.yInverted()]  # as athina draws it
        view.autoRange = self._then_typed_ranges(view.autoRange, always=True)
        view.updateAutoRange = self._then_typed_ranges(view.updateAutoRange)
        if view.menu is not None:
            self._take_menu(view.menu)
            self._add_dialogs_to_menu()

    def is_drawing(self) -> bool:
        return self._is_drawing()

    def _number(self, name: str) -> int:
        return 0 if self.axes[name].level else 1

    def turned(self, name: str) -> tuple[bool, bool]:
        return self.axes[name].own.get("reverse", False), False

    def reversed(self) -> tuple[bool, bool]:
        """Whether x and y run the other way than athina draws them."""
        found = {self._number(name): self.turned(name)[0] for name in self.axes}
        return found.get(0, False), found.get(1, False)

    def _turn_as_typed(self, name: str) -> None:
        self._turn(self._number(name))

    def _turn(self, number: int) -> None:
        view = self.plot.vb
        (view.invertY if number else view.invertX)(self.usually_turned[number] != self.reversed()[number])

    def set_usually_turned(self, number: int, turned: bool) -> None:
        """The window draws x (0) or y (1) the other way round now."""
        self.usually_turned[number] = turned
        self._turn(number)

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

    def _view_now(self) -> list | None:
        """What is seen of a zoomed image."""
        return None if self.at_home() else self.plot.vb.viewRange()

    def _put_view(self, view: list | None, names: Sequence[str]) -> None:
        if view is None:
            self.autoscale()
        elif names:
            self.plot.getViewWidget().settle_axis_sizes()
            self.plot.vb.setRange(xRange=view[0], yRange=view[1], padding=0.0)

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
