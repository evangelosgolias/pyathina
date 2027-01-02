"""The right-click menus of graphs and images: a short one for what is under the
mouse, a curve, an axis or the rest of the graph.

pyqtgraph's own, "X axis", "Y axis", "Mouse Mode" and "Plot Options", are in no
menu any more: what athina has of them is in the Axis and the Curves window and
in Show as ▸. Its boxes are still what the plot goes by.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pyqtgraph.graphicsItems.PlotItem import PlotItem
from pyqtgraph.graphicsItems.ViewBox.ViewBoxMenu import ViewBoxMenu
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu

from pyathina import plot_options

# The entries of each menu from above, None: a line. Each part of the program
# adds its own, in any order.
OF_GRAPH = (
    "Axis…", "Curves…", "Text…", "Title", "Legend", "Drawing tools", "Clear drawings", None,
    "Show as", None,
    "Copy values", "Change Scaling…", "Export Profiles…", "Export…",
)
OF_CURVE = (
    "Curves…", "Text…", None,
    "Move to Right Axis", "Remove Offset", None,
    "Bring to Front", "Send to Back", "Hide",
)
OF_AXIS = ("Axis…", "Text…", None, "Log", "Grid", "Reverse")


class OrderedMenu:
    """A menu with its entries in the order of a list, after those that it has."""

    def __init__(self, menu: QMenu, order: Sequence[str | None]) -> None:
        self.menu, self._order = menu, order
        self._there: dict[int, QAction] = {}
        for place, text in enumerate(order):
            if text is None:  # (Qt draws no line beside another, nor at an end)
                line = QAction(menu)
                line.setSeparator(True)
                self._put(place, line)

    def _put(self, place: int, action: QAction) -> None:
        after = min((other for other in self._there if other > place), default=None)
        self.menu.insertAction(self._there.get(after), action)
        self._there[place] = action

    def put(self, text: str, action: QAction) -> None:
        """An action that is there already as the entry ``text``."""
        self._put(self._order.index(text), action)

    def add(self, text: str, clicked: Callable[[], None], update: Callable[[QAction], None] = lambda action: None) -> QAction:
        """``update`` is called each time the menu opens."""
        action = QAction(text, self.menu)
        action.triggered.connect(lambda _checked=False: clicked())
        self.menu.aboutToShow.connect(lambda: update(action))
        self.put(text, action)
        return action


def tick(action: QAction, on: bool) -> None:
    action.setCheckable(True)
    action.setChecked(on)


def show_as_menu(plot: PlotItem, parent: QMenu) -> QMenu:
    """Show as ▸: what is drawn of the curves of a graph. The first are one or
    the other; a graph saved before 1.83 can have two of them."""
    menu = QMenu("Show as", parent)
    entries = {}
    for name in plot_options.SHOWN_AS:
        entries[name] = menu.addAction(name)
        entries[name].triggered.connect(lambda _checked=False, name=name: plot_options.show_as(plot, name))
    menu.addSeparator()
    boxes = {"Subtract Mean": plot_options.boxes(plot).get("subtractMeanMode"), "Average Curve": plot.ctrl.averageGroup}
    for name, box in boxes.items():
        if box is not None:  # (pyqtgraph 0.13 can have no Subtract Mean)
            menu.addAction(name).triggered.connect(lambda _checked=False, box=box: box.setChecked(not box.isChecked()))

    def update() -> None:
        now = plot_options.shown_as(plot)
        for action in menu.actions():
            box = boxes.get(action.text())
            if not action.isSeparator():
                tick(action, action.text() in now if box is None else box.isChecked())

    menu.aboutToShow.connect(update)
    return menu


_make_view_menu = ViewBoxMenu.__init__


def _only_view_all(menu: ViewBoxMenu, view) -> None:
    _make_view_menu(menu, view)
    for action in menu.actions():
        if action is not menu.viewAll:
            menu.removeAction(action)


def install() -> None:
    """From now on, for the graphs that are made after this."""
    ViewBoxMenu.__init__ = _only_view_all
    PlotItem.getContextMenus = lambda _plot, _event: None
