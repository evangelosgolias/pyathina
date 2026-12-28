"""A figure page (Graph > New Figure): what it is made of, where its panels go
and how large each is. This module knows no windows and no Qt; lengths are
millimetres on paper.

A page has rows; a row has cells side by side; a cell is one panel, or several
under each other (:class:`Page`). The user has to know none of these rules:

* windows that lie beside each other on the screen keep their places; otherwise
  the rows are filled in the order of the windows (:func:`start_rows`);
* an image keeps its shape, and a graph takes the room that is left;
* the plots of a row are equally high, and the row fills the page;
* rows of images alike stand in columns, their edges in line (:func:`solve`).

A figure is kept in the experiment as plain values (:meth:`Page.record`).
"""

from __future__ import annotations

import itertools
import math
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from pyathina.journals import JOURNALS, WIDTHS_MM, Journal, journal_from

RECORD_VERSION = 1
GRAPH_SHAPE = 1.5  # width over height a graph likes best
GRAPH_LEAST_WIDE = 20.0  # what a graph's plot gets at least beside images
GRAPH_HIGHEST = 60.0
ROW_LIKED = 45.0  # the height of a row's plots that reads well
START_LEAST = 25.0  # a page that begins with smaller plots is filled anew
IMAGE_LEAST = 10.0  # the longer side of an image; less is no panel
GRAPH_LEAST = (15.0, 10.0)
MOST_AT_START = 8  # panels
OTHER_WIDTH = 0.1  # a page a tenth wider or narrower is arranged anew
SCALES = ("auto", "bar", "axes", "none")
KINDS = ("image", "graph")
LEFT, TOP, RIGHT, BOTTOM = range(4)

Where = tuple  # ("row", r) | ("beside", r, c) | ("under", r, c, k): see :func:`rows_with`


# ------------------------------------------------------------------ the page
@dataclass
class Panel:
    """One panel: the dataset it shows, how its window last showed it
    (``look``, see :mod:`pyathina.app_figures`) and what the user chose for
    it in the figure."""

    kind: str
    item_id: str
    name: str = ""  # of its dataset, when that was last there
    look: dict = field(default_factory=dict)
    key: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    scale: str = "auto"
    bar_length: float | None = None  # of the scale bar, as typed
    color_bar: bool | None = None  # None: as athina chooses
    legend: bool | None = None
    legend_place: tuple[float, float] | None = None  # 0 to 1 of the free room
    words: dict[str, str] = field(default_factory=dict)  # typed over the data's
    frame: tuple[float, float, float, float] | None = None  # of its window, at the start
    graph: str = ""  # the saved graph it was made from
    window: str = ""  # the window it followed last, by its key in Spaces
    apart: bool = False  # that window looks different (after Undo): not followed until Show Window
    bar_unit: str = ""  # of the typed length ("": the image's own)
    typed_for: dict[str, str] = field(default_factory=dict)  # what the data said when a title was typed
    typed_after: dict[str, list] = field(default_factory=dict)  # the turns of the image when it was typed
    axes: dict = field(default_factory=dict)  # typed on the page: see figure_window.PanelAxes
    rest: dict = field(default_factory=dict)  # what a newer athina keeps here

    def record(self) -> dict:
        return {
            **deepcopy(self.rest),
            "key": self.key,
            "kind": self.kind,
            "item_id": self.item_id,
            "name": self.name,
            "look": deepcopy(self.look),
            "scale": self.scale,
            "bar_length": self.bar_length,
            "color_bar": self.color_bar,
            "legend": self.legend,
            "legend_place": None if self.legend_place is None else [float(value) for value in self.legend_place],
            "words": dict(self.words),
            "frame": None if self.frame is None else [float(value) for value in self.frame],
            "graph": self.graph,
            "window": self.window,
            "apart": self.apart,
            "bar_unit": self.bar_unit,
            "typed_for": dict(self.typed_for),
            "typed_after": deepcopy(self.typed_after),
            "axes": deepcopy(self.axes),
        }


_PANEL_KEYS = frozenset(Panel("image", "").record())


@dataclass
class Row:
    cells: list[list[Panel]]
    height: float | None = None  # of its plots, once the user dragged its edge

    def panels(self) -> list[Panel]:
        return [panel for cell in self.cells for panel in cell]


@dataclass
class Page:
    """A figure. ``by_hand``: the user moved a panel. ``other_widths``: how the
    panels stood at another width, to go back to."""

    journal: Journal = JOURNALS[0]
    width: float = JOURNALS[0].widths[0].mm
    rows: list[Row] = field(default_factory=list)
    by_hand: bool = False
    other_widths: list[dict] = field(default_factory=list)
    exported: dict | None = None  # the last file: see app_figures
    rest: dict = field(default_factory=dict)

    def panels(self) -> list[Panel]:
        """In the order of their letters."""
        return [panel for row in self.rows for panel in row.panels()]

    def panel(self, key: str) -> Panel | None:
        return next((panel for panel in self.panels() if panel.key == key), None)

    def letters(self) -> dict[str, str]:
        """The letter of each panel by its key; a single panel has none."""
        panels = self.panels()
        if len(panels) < 2 or not self.journal.letters:
            return {panel.key: "" for panel in panels}
        return {panel.key: letter(number, self.journal.letters) for number, panel in enumerate(panels)}

    def record(self) -> dict:
        return {
            **deepcopy(self.rest),
            "version": RECORD_VERSION,
            "journal": self.journal.record(),
            "width": float(self.width),
            "rows": [
                {"cells": [[panel.record() for panel in cell] for cell in row.cells], "height": row.height}
                for row in self.rows
            ],
            "by_hand": self.by_hand,
            "other_widths": deepcopy(self.other_widths),
            "exported": deepcopy(self.exported),
        }


_PAGE_KEYS = frozenset(Page().record())


def letter(number: int, style: str = "(a)") -> str:
    """The letter of panel ``number`` (from 0): (a), a or A; aa after z."""
    text = ""
    number += 1
    while number > 0:
        number, last = divmod(number - 1, 26)
        text = chr(ord("a") + last) + text
    return {"(a)": f"({text})", "A": text.upper(), "": ""}.get(style, text)


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def _numbers(values, count: int) -> tuple | None:
    if not isinstance(values, (list, tuple)) or len(values) != count:
        return None
    try:
        numbers = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return None
    return numbers if all(map(math.isfinite, numbers)) else None


def _panel_from(value) -> Panel | None:
    if not isinstance(value, dict) or value.get("kind") not in KINDS:
        return None
    look, place, axes = value.get("look"), _numbers(value.get("legend_place"), 2), value.get("axes")
    typed_after = value.get("typed_after")
    words, typed_for = (
        {str(key): str(word) for key, word in one.items()} if isinstance(one, dict) else {}
        for one in (value.get("words"), value.get("typed_for"))
    )
    return Panel(
        value["kind"],
        str(value.get("item_id") or ""),
        str(value.get("name") or ""),
        deepcopy(look) if isinstance(look, dict) else {},
        str(value.get("key") or uuid.uuid4().hex[:12]),
        value.get("scale") if value.get("scale") in SCALES else "auto",
        _positive(value.get("bar_length")),
        value.get("color_bar") if isinstance(value.get("color_bar"), bool) else None,
        value.get("legend") if isinstance(value.get("legend"), bool) else None,
        None if place is None else tuple(min(1.0, max(0.0, one)) for one in place),
        words,
        _numbers(value.get("frame"), 4),
        str(value.get("graph") or ""),
        str(value.get("window") or ""),
        value.get("apart") is True,
        str(value.get("bar_unit") or ""),
        typed_for,
        {str(key): deepcopy(one) for key, one in typed_after.items() if isinstance(one, list)} if isinstance(typed_after, dict) else {},
        deepcopy(axes) if isinstance(axes, dict) else {},
        {key: deepcopy(one) for key, one in value.items() if key not in _PANEL_KEYS},
    )


def page_from(value) -> Page:
    """A page from what an experiment kept. What cannot be read of it is left
    out, and never an error: one damaged entry must not take the others along."""
    value = value if isinstance(value, dict) else {}
    page = Page(journal=journal_from(value.get("journal")) or JOURNALS[0])
    width = _positive(value.get("width"))
    page.width = min(max(width, WIDTHS_MM[0]), WIDTHS_MM[1]) if width else page.journal.widths[0].mm
    seen: set[str] = set()
    for entry in value.get("rows") if isinstance(value.get("rows"), (list, tuple)) else ():
        cells = entry.get("cells") if isinstance(entry, dict) else None
        row = Row([], _positive(entry.get("height")) if isinstance(entry, dict) else None)
        for cell in cells if isinstance(cells, (list, tuple)) else ():
            panels = [_panel_from(one) for one in cell] if isinstance(cell, (list, tuple)) else []
            panels = [panel for panel in panels if panel is not None]
            for panel in panels:
                if panel.key in seen:
                    panel.key = uuid.uuid4().hex[:12]
                seen.add(panel.key)
            if panels:
                row.cells.append(panels)
        if row.cells:
            page.rows.append(row)
    page.by_hand = bool(value.get("by_hand"))
    others = value.get("other_widths")
    page.other_widths = [
        deepcopy(one) for one in (others if isinstance(others, list) else [])
        if isinstance(one, dict) and _positive(one.get("width")) and isinstance(one.get("rows"), list)
    ]
    page.exported = deepcopy(value["exported"]) if isinstance(value.get("exported"), dict) else None
    page.rest = {key: deepcopy(one) for key, one in value.items() if key not in _PAGE_KEYS}
    return page


# ------------------------------------------------------- the size of the plots
@dataclass
class Box:
    """What the page needs to know of a panel: the shape of its plot (width
    over height; None: a graph, which takes any) and the room it needs around
    the plot (left, top, right, bottom). ``place``: its plot on the page (x, y,
    width, height), from :func:`solve`."""

    shape: float | None
    room: tuple[float, float, float, float] = (0.0, 4.0, 0.0, 0.0)
    place: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @property
    def area(self) -> tuple[float, float, float, float]:
        """All of it, with the room: x, y, width, height."""
        (x, y, wide, high), room = self.place, self.room
        return x - room[LEFT], y - room[TOP], wide + room[LEFT] + room[RIGHT], high + room[TOP] + room[BOTTOM]

    def large_enough(self) -> bool:
        _x, _y, wide, high = self.place
        if self.shape is None:
            return wide >= GRAPH_LEAST[0] and high >= GRAPH_LEAST[1]
        return min(wide, high) > 0.0 and max(wide, high) >= IMAGE_LEAST


Cell = Sequence[Box]
Cells = Sequence[Cell]  # one row


def _between(cell: Cell, gap: float) -> float:
    """What lies between the plots of a cell, one under the other."""
    return sum(above.room[BOTTOM] + gap + below.room[TOP] for above, below in zip(cell, cell[1:]))


def _side(cell: Cell, side: int) -> float:
    return max(box.room[side] for box in cell)


def _wide_per_high(cell: Cell) -> float:
    """How much wider a cell gets for each mm of height."""
    return 1.0 / sum(1.0 / (box.shape or GRAPH_SHAPE) for box in cell)


def _has_graph(cell: Cell) -> bool:
    return any(box.shape is None for box in cell)


def _rows_alike(rows: Sequence[Cells], heights: Sequence[float | None]) -> list[Cells]:
    """The rows that stand in columns: of images only, one in each cell, with
    the same shapes from left to right. The kind there are most of; one row
    alone gives the rows with graphs a height to go by."""
    kinds: list[list[Cells]] = []
    for row, height in zip(rows, heights):
        if height is not None or len(row) < 2 or any(len(cell) > 1 or _has_graph(cell) for cell in row):
            continue
        shapes = [cell[0].shape for cell in row]
        for kind in kinds:
            others = [cell[0].shape for cell in kind[0]]
            if len(others) == len(shapes) and all(abs(a / b - 1.0) <= 0.02 for a, b in zip(shapes, others)):
                kind.append(row)
                break
        else:
            kinds.append([row])
    return max(kinds, key=len, default=[])


def _row_height(row: Cells, wanted: float | None, free: float, gap: float, common: float | None, others: bool) -> float:
    """The height of a row's plots. ``free``: the width of all its plots
    together; ``common``: the height of the rows in columns; ``others``: it is
    not the only row."""
    slopes, between = [_wide_per_high(cell) for cell in row], [_between(cell, gap) for cell in row]
    # All cells filled, each graph in the shape it likes.
    natural = (free + sum(slope * one for slope, one in zip(slopes, between))) / sum(slopes)
    graphs = [cell for cell in row if _has_graph(cell)]
    if not graphs:
        if wanted is not None:
            return min(wanted, natural)
        if len(row) == 1 and others and common is not None:
            return min(natural, 1.5 * common)  # one image left over need not fill the page
        if len(row) == 1 and free > 120.0:
            return min(natural, 0.5 * free / max(1.0, slopes[0]))
        return natural
    fixed = [(slope, one) for cell, slope, one in zip(row, slopes, between) if not _has_graph(cell)]
    # At most what leaves the graphs their least width beside the images.
    room = math.inf
    if fixed:
        images = sum(slope * one for slope, one in fixed)
        room = (free + images - GRAPH_LEAST_WIDE * len(graphs)) / sum(slope for slope, _one in fixed)
    if wanted is not None:
        return min(wanted, room)
    if common is not None and fixed and common <= room and all(len(cell) == 1 for cell in row):
        return common  # its images as large as those of the other rows
    highest = max(
        math.inf if any(box.shape for box in cell) else _between(cell, gap) + GRAPH_HIGHEST * len(cell)
        for cell in graphs
    )
    return min(natural, highest)


def solve(rows: Sequence[Cells], heights: Sequence[float | None], width: float, gap: float) -> float:
    """Give every box its place on a page ``width`` wide; the page's height.
    (Whether the plots are large enough is another question:
    :meth:`Box.large_enough`.)"""
    alike = _rows_alike(rows, heights)
    lefts, rights, common = [], [], None
    if alike:
        columns = range(len(alike[0]))
        lefts = [max(row[c][0].room[LEFT] for row in alike) for c in columns]
        rights = [max(row[c][0].room[RIGHT] for row in alike) for c in columns]
        plots = width - sum(lefts) - sum(rights) - gap * (len(columns) - 1)
        common = plots / sum(cell[0].shape for cell in alike[0])
    top = 0.0
    for row, wanted in zip(rows, heights):
        in_columns = any(row is one for one in alike)
        left = lefts if in_columns else [_side(cell, LEFT) for cell in row]
        right = rights if in_columns else [_side(cell, RIGHT) for cell in row]
        free = width - sum(left) - sum(right) - gap * (len(row) - 1)
        high = _row_height(row, wanted, free, gap, common, len(rows) > 1)
        widths = [_wide_per_high(cell) * (high - _between(cell, gap)) for cell in row]
        rest = free - sum(widths)
        # What is left goes to the graphs (of one under an image, only where
        # there is no other: that image would grow with it).
        takers = [n for n, cell in enumerate(row) if all(box.shape is None for box in cell)]
        takers = takers or [n for n, cell in enumerate(row) if _has_graph(cell)]
        for n in takers:
            widths[n] += rest / len(takers)
        above, below = max(cell[0].room[TOP] for cell in row), max(cell[-1].room[BOTTOM] for cell in row)
        x = 0.0 if takers or in_columns else 0.5 * max(0.0, rest)  # one that does not fill the page stands in its middle
        for number, (cell, wide) in enumerate(zip(row, widths)):
            x += left[number]
            images = sum(wide / box.shape for box in cell if box.shape)
            graph_high = (high - _between(cell, gap) - images) / max(1, sum(box.shape is None for box in cell))
            y = top + above
            for box, next_box in itertools.zip_longest(cell, cell[1:]):
                box_high = wide / box.shape if box.shape else graph_high
                box.place = (x, y, wide, box_high)
                y += box_high + box.room[BOTTOM] + gap + (next_box.room[TOP] if next_box is not None else 0.0)
            x += wide + right[number] + gap
        top += above + high + below + gap
    return max(0.0, top - gap)


def boxes_of(rows: Iterable[Row], boxes: Mapping[str, Box]) -> list[list[list[Box]]]:
    return [[[boxes[panel.key] for panel in cell] for cell in row.cells] for row in rows]


def fits(rows: Sequence[Row], boxes: Mapping[str, Box], width: float, gap: float) -> bool:
    """Whether every plot is large enough when the panels stand so."""
    copies = {panel.key: Box(boxes[panel.key].shape, boxes[panel.key].room) for row in rows for panel in row.panels()}
    solve(boxes_of(rows, copies), [row.height for row in rows], width, gap)
    return all(box.large_enough() for box in copies.values())


# --------------------------------------------------- where the panels go first
def _overlap(a, b) -> float:
    """The part of the smaller window that the other one covers."""
    wide = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    high = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return wide * high / min(a[2] * a[3], b[2] * b[3]) if wide > 0 and high > 0 else 0.0


def _cut(numbers: Iterable[int], frames, axis: int) -> list[list[int]]:
    """The windows in groups that follow each other along x (0) or y (1); one
    may reach a quarter of its size into the next group."""
    groups: list[list[int]] = []
    end = -math.inf
    for number in sorted(numbers, key=lambda n: frames[n][axis]):
        start, size = frames[number][axis], frames[number][axis + 2]
        if groups and start < end - 0.25 * size:
            groups[-1].append(number)
        else:
            groups.append([number])
        end = max(end, start + size)
    return groups


def rows_on_screen(frames: Sequence[tuple]) -> list[list[list[int]]] | None:
    """The windows' numbers in rows of cells, as they lie on the screen; None
    when they cover each other or lie in no such order: their places say
    nothing then."""
    if any(frame is None or min(frame[2:]) <= 0 for frame in frames):
        return None
    if any(_overlap(a, b) > 0.25 for a, b in itertools.combinations(frames, 2)):
        return None
    rows = []
    for row in _cut(range(len(frames)), frames, 1):
        cells = []
        for cell in _cut(row, frames, 0):
            under = _cut(cell, frames, 1)
            if any(len(group) > 1 for group in under):
                return None
            cells.append([number for group in under for number in group])
        rows.append(cells)
    return rows


def _cost(rows: list[list[list[Box]]], width: float, gap: float, highest: float) -> float:
    """How far rows are from a page that reads well; the least is the best."""
    height = solve(rows, [None] * len(rows), width, gap)
    cost = 0.0
    for row in rows:
        for box in (box for cell in row for box in cell):
            if not box.large_enough():
                cost += 100.0
        cost += math.log(max(1.0, row[0][0].place[3]) / ROW_LIKED) ** 2
    if len(rows) > 1:  # rows alike look better
        sizes = [len(row) for row in rows]
        cost += 0.08 * (max(sizes) - min(sizes))
    if height > highest:
        cost += 10.0 * (height / highest - 1.0)
    return cost


def _breaks(count: int) -> Iterable[list[int]]:
    """The rows to try for ``count`` panels in their order, as sizes: all there
    are, or of many panels only rows of one size."""
    if count > 9:
        for size in range(1, 9):
            yield [size] * (count // size) + ([count % size] if count % size else [])
        return
    for broken in itertools.product((False, True), repeat=max(0, count - 1)):
        sizes = [1]
        for new_row in broken:
            if new_row:
                sizes.append(1)
            else:
                sizes[-1] += 1
        yield sizes


def best_rows(boxes: Sequence[Box], width: float, gap: float, highest: float) -> list[int]:
    """The panels in their order in rows of a good height: how many in each."""
    best, least = [len(boxes)] if boxes else [], math.inf
    for sizes in _breaks(len(boxes)) if boxes else ():
        order = iter(Box(box.shape, box.room) for box in boxes)
        cost = _cost([[[next(order)] for _n in range(size)] for size in sizes], width, gap, highest)
        if cost < least - 1e-9:
            best, least = sizes, cost
    return best


def filled(panels: Sequence[Panel], boxes: Mapping[str, Box], width: float, gap: float, highest: float) -> list[Row]:
    """The panels in their order, in rows of a good height."""
    order, rows = iter(panels), []
    for size in best_rows([boxes[panel.key] for panel in panels], width, gap, highest):
        rows.append(Row([[next(order)] for _number in range(size)]))
    return rows


def start_rows(panels: Sequence[Panel], boxes: Mapping[str, Box], width: float, gap: float, highest: float) -> list[Row]:
    """The page as athina arranges it: as the windows lie on the screen, where
    that gives plots of at least 25 mm; else filled from the top left."""
    frames = [panel.frame for panel in panels]
    numbers = rows_on_screen(frames) if panels else None
    if numbers is not None:
        rows = [Row([[panels[n] for n in cell] for cell in row]) for row in numbers]
        trial = {panel.key: Box(boxes[panel.key].shape, boxes[panel.key].room) for panel in panels}
        height = solve(boxes_of(rows, trial), [None] * len(rows), width, gap)
        if height <= highest and all(max(box.place[2:]) >= START_LEAST and box.large_enough() for box in trial.values()):
            return rows
    if panels and all(frame is not None for frame in frames):  # rows of the screen, a cascade as it was opened
        panels = sorted(panels, key=lambda panel: (round(panel.frame[1] / 100.0), panel.frame[0]))
    return filled(panels, boxes, width, gap, highest)


# --------------------------------------------------------- moving the panels
def rows_with(rows: Sequence[Row], panel: Panel, where: Where) -> list[Row]:
    """The rows with ``panel`` (there already, or new) put ``where``: in a row
    of its own before row ``r`` (``("row", r)``), in a cell of its own before
    cell ``c`` of row ``r`` (``("beside", r, c)``), or in cell ``c`` before its
    panel ``k`` (``("under", r, c, k)``). The numbers count the rows as they
    are now, with the panel still in its old place."""
    kind, r, *inside = where
    new = [([list(cell) for cell in row.cells], row.height) for row in rows]
    # Emptied places stay until the panel is in its new one, so that the
    # numbers of ``where`` hold.
    for cells, _height in new:
        for cell in cells:
            for number, other in enumerate(cell):
                if other.key == panel.key:
                    cell[number] = None
    if kind == "row":
        new.insert(r, ([[panel]], None))
    elif kind == "beside":
        new[r][0].insert(inside[0], [panel])
    else:
        new[r][0][inside[0]].insert(inside[1], panel)
    return _without_gaps(([[one for one in cell if one is not None] for cell in cells], height) for cells, height in new)


def rows_without(rows: Sequence[Row], key: str) -> list[Row]:
    return _without_gaps(([[panel for panel in cell if panel.key != key] for cell in row.cells], row.height) for row in rows)


def _without_gaps(rows: Iterable[tuple[list[list[Panel]], float | None]]) -> list[Row]:
    """The rows that have panels left. (Without a graph a row has the height of
    its images again.)"""
    result = []
    for cells, height in rows:
        row = Row([cell for cell in cells if cell], height)
        if not any(panel.kind == "graph" for panel in row.panels()):
            row.height = None
        if row.cells:
            result.append(row)
    return result


def same_rows(one: Sequence[Row], other: Sequence[Row]) -> bool:
    return keys_of(one) == keys_of(other)


def keys_of(rows: Sequence[Row]) -> list[list[list[str]]]:
    return [[[panel.key for panel in cell] for cell in row.cells] for row in rows]


def appended(rows: Sequence[Row], panel: Panel, large_enough: Callable[[list[Row]], bool]) -> list[Row]:
    """One more panel on a page the user arranged: at the end of the last row
    where there is room, else in a row of its own."""
    if rows:
        beside = rows_with(rows, panel, ("beside", len(rows) - 1, len(rows[-1].cells)))
        if large_enough(beside):
            return beside
    return rows_with(rows, panel, ("row", len(rows)))


def arrangement(page: Page) -> dict:
    """How the panels stand now, to be put back at this width."""
    return {
        "width": float(page.width), "rows": keys_of(page.rows), "heights": [row.height for row in page.rows],
        "by_hand": page.by_hand,
    }


def rearranged(kept: dict, panels: Sequence[Panel], large_enough: Callable[[list[Row]], bool]) -> list[Row]:
    """The panels as :func:`arrangement` kept them; those that came since stand
    after the others."""
    left = {panel.key: panel for panel in panels}
    rows = []
    heights = kept.get("heights") if isinstance(kept.get("heights"), list) else []
    for number, cells in enumerate(kept.get("rows") or []):
        cells = [
            [left.pop(key) for key in cell if key in left] if isinstance(cell, list) else []
            for cell in (cells if isinstance(cells, list) else [])
        ]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(Row(cells, _positive(heights[number]) if number < len(heights) else None))
    for panel in [panel for panel in panels if panel.key in left]:
        rows = appended(rows, panel, large_enough)
    return rows


def change_width(page: Page, width: float) -> dict | None:
    """Set the page's width and remember how the panels stood at the old one.
    What to put back, when the page was this wide before; None when it is to be
    arranged by athina, and an empty dict when it stays as it is."""
    before = arrangement(page)
    nearly = abs(width / page.width - 1.0) <= OTHER_WIDTH
    page.width = float(width)
    if nearly or not page.rows:
        return {}
    others = [one for one in page.other_widths if abs(one["width"] / before["width"] - 1.0) > OTHER_WIDTH]
    kept = next((one for one in others if abs(one["width"] / width - 1.0) <= OTHER_WIDTH), None)
    # Only the user's own rows are kept: athina makes its own again, in the
    # order the panels have by then.
    page.other_widths = [one for one in others if one is not kept] + ([before] if page.by_hand else [])
    return kept
