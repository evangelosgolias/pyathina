"""What journals ask of a figure (Graph > New Figure): its widths, its greatest
height, the size of its text and how the letters (a), (b) … are written.

The numbers are from the journals' own pages, read on the day in
:data:`READ`. They change, and some of them contradict each other, so the user
adds entries of his own (Other… in the figure window), which are kept in
athina's settings. A figure keeps the numbers it was made with: a later change
of the list, or a new athina, leaves it as it is.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

from pyathina.settings import app_settings

READ = "23 Dec 2026"
OWN_JOURNALS_KEY = "figure/journals"  # the user's entries (JSON)
LAST_JOURNAL_KEY = "figure/journal"  # the name of the one used last …
LAST_WIDTH_KEY = "figure/width"  # … and the width, mm
LETTERS = ("(a)", "a", "A", "")  # "": none
# What a figure may be: from a thumbnail to a poster.
WIDTHS_MM = (30.0, 1200.0)
TEXTS_PT = (4.0, 60.0)
# Without a word from the journal: a page of 297 mm, its margins and a caption.
PAGE_HIGHEST_MM = 240.0


@dataclass(frozen=True)
class Width:
    """One of a journal's widths; ``highest``: the greatest height, mm (None:
    the journal gives none)."""

    name: str
    mm: float
    highest: float | None = None

    def text(self) -> str:
        return f"{self.name}, {self.mm:g} mm" if self.name else f"{self.mm:g} mm"


@dataclass(frozen=True)
class Journal:
    name: str
    widths: tuple[Width, ...]
    text: float = 8.0  # points
    letters: str = "(a)"
    curve: float = 1.0  # points, the width of a curve of the usual width
    gap: float = 3.0  # mm between panels
    about: str = ""  # what the page says besides, for the tooltip
    read: str = READ

    @property
    def letter_size(self) -> float:
        """Points: (a) as large as the text, a bold letter a little larger."""
        return self.text if self.letters == "(a)" else max(8.0, self.text + 1.0)

    @property
    def bold_letters(self) -> bool:
        return self.letters != "(a)"

    @property
    def least_line(self) -> float:
        """Points: no line is thinner."""
        return 0.5 * max(1.0, self.curve)

    def nearest(self, mm: float) -> Width:
        """The width of the list that is nearest to ``mm``."""
        return min(self.widths, key=lambda width: abs(width.mm - mm))

    def highest(self, mm: float) -> float:
        """The greatest height of a figure ``mm`` wide."""
        return self.nearest(mm).highest or PAGE_HIGHEST_MM

    def said(self) -> str:
        """Its name in a sentence: "Fits Physical Review", "Fits a slide"."""
        return "a slide" if self.name == SLIDE else self.name.removesuffix("…").rstrip()

    def record(self) -> dict:
        """As plain values, for the experiment and the settings."""
        return {
            "name": self.name,
            "widths": [[width.name, width.mm, width.highest] for width in self.widths],
            "text": self.text,
            "letters": self.letters,
            "curve": self.curve,
            "gap": self.gap,
            "about": self.about,
            "read": self.read,
        }


SLIDE = "Slide"
JOURNALS: tuple[Journal, ...] = (
    Journal(
        "Physical Review", (Width("1 column", 86.0, 220.0), Width("2 columns", 179.0, 220.0)), 8.0, "(a)",
        about="Capitals and digits at least 2 mm high (8 pt in Arial), lines at least 0.5 pt. It gives no height: "
        "220 mm leaves room for a caption. (journals.aps.org/authors/style-basics)",
    ),
    Journal(
        "Nature", (Width("1 column", 89.0, 170.0), Width("2 columns", 183.0, 170.0)), 7.0, "a",
        about="Text of 5 to 7 pt, letters 8 pt bold. PDF or SVG with its text as text; no TIFF or PNG. "
        "(research-figure-guide.nature.com)",
    ),
    Journal(
        "Nature Physics, Nature Materials…", (Width("1 column", 88.0, 180.0), Width("2 columns", 180.0, 185.0)), 7.0, "a",
        about="Text of 5 to 7 pt. The heights are for a caption of up to 150 words (1 column) or 300 (2 columns). "
        "(nature.com, NRJs guide to preparing final artwork)",
    ),
    Journal(
        "Science", (Width("1 column", 57.0), Width("2 columns", 121.0), Width("3 columns", 184.0)), 7.0, "A",
        about="Text of 6 to 9 pt, never below 5 pt; every micrograph with a scale bar. Newer guides of the Science "
        "family list 90 and 184 mm only: check before you submit. (science.org, preparing a revised manuscript)",
    ),
    Journal(
        "Science Advances", (Width("1 column", 90.0, 199.0), Width("2 columns", 184.0, 199.0)), 8.0, "A",
        about="Text of 8 pt, never below 6 pt; letters 9 pt bold. (science.org, Science Advances 2026 guide)",
    ),
    Journal(
        "ACS", (Width("1 column", 84.0, 220.0), Width("2 columns", 177.0, 220.0)), 7.0, "a",
        about="Up to 233 mm high with the caption. ACS Nano: Arial of at least 6 pt, lines at least 0.5 pt. "
        "(researcher-resources.acs.org)",
    ),
    Journal(
        "Applied Physics Letters", (Width("1 column", 85.0, 210.0), Width("2 columns", 170.0, 210.0)), 8.0, "(a)",
        about="Text of at least 8 pt, lines at least 0.5 pt. As in most journals of AIP. (pubs.aip.org)",
    ),
    Journal(
        "IOP", (Width("Small", 85.0), Width("Large", 150.0)), 8.0, "(a)",
        about="Text of 8 to 12 pt; micrographs with a scale bar. (publishingsupport.iopscience.iop.org)",
    ),
    Journal(
        "Elsevier", (Width("1 column", 90.0), Width("1.5 columns", 140.0), Width("Full width", 190.0)), 7.0, "(a)",
        about="Text of about 7 pt, superscripts not below 6 pt. Also for Ultramicroscopy. (elsevier.com, artwork sizing)",
    ),
    Journal(
        "J. Synchrotron Radiation", (Width("1 column", 88.5), Width("2 columns", 180.0)), 8.0, "(a)",
        about="Text of about 8 pt; the wide figure in special cases only. (journals.iucr.org)",
    ),
    Journal(
        SLIDE, (Width("Half a slide", 150.0, 160.0), Width("Whole slide", 300.0, 160.0)), 16.0, "", 2.0, 6.0,
        about="For a slide of 339 × 191 mm (16:9), with room for a title.", read="",
    ),
)


def _number(value, low: float, high: float) -> float | None:
    """``value`` when it is a number from ``low`` to ``high``, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and low <= number <= high else None


def journal_from(value) -> Journal | None:
    """The entry a figure or the settings kept (:meth:`Journal.record`); None
    when it cannot be used."""
    if not isinstance(value, dict):
        return None
    widths = []
    for entry in value.get("widths") if isinstance(value.get("widths"), (list, tuple)) else ():
        name, mm, highest = (*entry, None, None, None)[:3] if isinstance(entry, (list, tuple)) else ("", None, None)
        mm = _number(mm, *WIDTHS_MM)
        if mm is not None:
            widths.append(Width(str(name or ""), mm, _number(highest, 1.0, 10_000.0)))
    name, text = str(value.get("name") or "").strip(), _number(value.get("text"), *TEXTS_PT)
    if not (name and widths and text):
        return None
    letters = value.get("letters")
    return Journal(
        name, tuple(widths), text, letters if letters in LETTERS else "(a)",
        _number(value.get("curve"), 0.1, 20.0) or 1.0, _number(value.get("gap"), 0.0, 50.0) or 3.0,
        str(value.get("about") or ""), str(value.get("read") or ""),
    )


# ------------------------------------------------------------ in the settings
def _key(name: str) -> str:
    return " ".join(str(name).split()).casefold()


def own_journals() -> list[Journal]:
    """The entries the user made."""
    try:
        values = json.loads(str(app_settings().value(OWN_JOURNALS_KEY, "") or "[]"))
    except ValueError:
        values = []
    found = [journal_from(value) for value in values] if isinstance(values, list) else []
    return [journal for journal in found if journal is not None]


def all_journals() -> list[Journal]:
    """The list of the figure window: an entry of the user stands in the place
    of athina's of the same name, the others follow it."""
    own = {_key(journal.name): journal for journal in own_journals()}
    listed = [own.pop(_key(journal.name), journal) for journal in JOURNALS]
    return [*listed, *own.values()]


def is_own(name: str) -> bool:
    return any(_key(journal.name) == _key(name) for journal in own_journals())


def _store(journals: list[Journal]) -> None:
    settings = app_settings()
    settings.setValue(OWN_JOURNALS_KEY, json.dumps([journal.record() for journal in journals]))
    settings.sync()


def keep_journal(journal: Journal) -> None:
    """Add an entry of the user; one of the same name is replaced."""
    _store([one for one in own_journals() if _key(one.name) != _key(journal.name)] + [replace(journal, read="")])


def forget_journal(name: str) -> None:
    _store([one for one in own_journals() if _key(one.name) != _key(name)])


def find_journal(name: str) -> Journal | None:
    return next((journal for journal in all_journals() if _key(journal.name) == _key(name)), None)


def last_choice() -> tuple[Journal, float]:
    """The journal and the width used last; at first Physical Review, one
    column."""
    settings = app_settings()
    journal = find_journal(str(settings.value(LAST_JOURNAL_KEY, "") or "")) or JOURNALS[0]
    width = _number(settings.value(LAST_WIDTH_KEY, None), *WIDTHS_MM)
    return journal, width or journal.widths[0].mm


def remember_choice(journal: Journal, width: float) -> None:
    settings = app_settings()
    settings.setValue(LAST_JOURNAL_KEY, journal.name)
    settings.setValue(LAST_WIDTH_KEY, float(width))
