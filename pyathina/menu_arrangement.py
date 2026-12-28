"""Where the menus sit where the menu bar is part of the Data Browser
(Windows, Linux): the user's pick B of the mockups, 2026-12-11.

File and Edit open the top row and Window and Help close it; the menus
between them (Data, Image, Profiles, Analysis, Graph) can be moved along the top row, to
the second row, or onto the Hidden shelf. A hidden menu's commands keep
their keys and stay in the command palette and the panels.

This module is the arrangement itself, without Qt: what is where, how it is
saved, and how a top row that does not fit hands menus on to the second row.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

FIXED_START = ("File", "Edit")
FIXED_END = ("Window", "Help")
FIXED = frozenset(FIXED_START + FIXED_END)
TOP, SECOND, HIDDEN = "top", "second", "hidden"
ROWS = (TOP, SECOND, HIDDEN)
SETTINGS_KEY = "menus/arrangement"
# The menus that took in commands of others since an arrangement was saved:
# (a menu that only the arrangements of that time name, who took from whom).
# There were 14 menus until 2026-12-27, and 7 until 2026-12-28.
TOOK_FROM = (
    ("Drift", {
        "Data": {"Analysis"}, "Image": {"Data", "Analysis", "Drift", "View"}, "Analysis": {"STXM", "Utilities", "Magnetism"},
    }),
    ("View", {"Image": {"View"}}),
)
# Graph took from View, and from Window, which cannot be hidden: it has the
# place of View, and shows where View was hidden.
RENAMED = {"View": "Graph"}


@dataclass
class MenuArrangement:
    """The menus that can move, by row: ``top`` (between Edit and Window),
    ``second`` and ``hidden``, each in its order. As athina comes, all of them
    are in the top row."""

    top: list[str] = field(default_factory=list)
    second: list[str] = field(default_factory=list)
    hidden: list[str] = field(default_factory=list)

    def copy(self) -> MenuArrangement:
        return MenuArrangement(list(self.top), list(self.second), list(self.hidden))

    def row(self, name: str) -> list[str]:
        return {TOP: self.top, SECOND: self.second, HIDDEN: self.hidden}[name]

    def titles(self) -> list[str]:
        return self.top + self.second + self.hidden

    def where(self, title: str | None) -> tuple[str, int] | None:
        """(row, index) of a menu that can move; None for File, Edit,
        Window, Help and anything unknown."""
        for name in ROWS:
            items = self.row(name)
            if title in items:
                return name, items.index(title)
        return None

    def move(self, title: str, row: str, index: int | None = None) -> None:
        """Put ``title`` at ``index`` of ``row``, counted without it (the
        end of the row when ``index`` is None or past it)."""
        place = self.where(title)
        if place is None:
            raise KeyError(title)
        self.row(place[0]).remove(title)
        items = self.row(row)
        if index is None or index > len(items):
            index = len(items)
        items.insert(max(0, index), title)

    def to_json(self) -> str:
        return json.dumps({TOP: self.top, SECOND: self.second, HIDDEN: self.hidden})

    @classmethod
    def from_json(cls, text: object, default: MenuArrangement) -> MenuArrangement:
        """A saved arrangement, cleaned: menus it names that athina no longer
        has, or names twice, are left out; menus it does not name (new ones)
        go where the default puts them. Anything unreadable: the default."""
        try:
            data = json.loads(text) if isinstance(text, str) and text else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return default.copy()
        rows = {name: data[name] if isinstance(data.get(name), list) else [] for name in ROWS}
        known = set(default.titles())
        shown = rows[TOP] + rows[SECOND]
        took = next((took for title, took in TOOK_FROM if title in shown + rows[HIDDEN]), {})
        # A hidden menu that took in commands of one that was not hidden shows
        # again.
        known -= {title for title, others in took.items() if title in rows[HIDDEN] and any(other in shown for other in others)}
        for name in (TOP, SECOND):
            rows[name] = [RENAMED.get(title, title) if isinstance(title, str) else title for title in rows[name]]
        seen: set[str] = set()
        result = cls()
        for name in ROWS:
            for title in rows[name]:
                if isinstance(title, str) and title in known and title not in seen:
                    result.row(name).append(title)
                    seen.add(title)
        for name in ROWS:
            for index, title in enumerate(default.row(name)):
                if title not in seen:
                    items = result.row(name)
                    items.insert(min(index, len(items)), title)
                    seen.add(title)
        return result


def top_row(movable: Sequence[str]) -> list[str]:
    """The whole top row: File, Edit, ``movable``, Window, Help."""
    return [*FIXED_START, *movable, *FIXED_END]


def display_rows(
    arrangement: MenuArrangement, fits: Callable[[list[str]], bool]
) -> tuple[list[str], list[str]]:
    """The two rows as shown. ``fits(row)`` says whether a whole top row
    fits the Browser's width; the movable menus that do not fit go, in
    their order, to the start of the second row, so that none ends up
    behind the menu bar's ». The arrangement itself is not changed: they go
    back up when the Browser is wide enough."""
    movable = list(arrangement.top)
    handed_on: list[str] = []
    while movable and not fits(top_row(movable)):
        handed_on.insert(0, movable.pop())
    return top_row(movable), handed_on + list(arrangement.second)
