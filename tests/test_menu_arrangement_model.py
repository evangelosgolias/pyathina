"""The menu arrangement (Windows, Linux) without Qt: moves, saving and the
top row handing menus on when it does not fit."""

from __future__ import annotations

import json
import unittest

from pyathina.menu_arrangement import (
    HIDDEN,
    SECOND,
    TOOK_FROM,
    TOP,
    MenuArrangement,
    display_rows,
    top_row,
)

SUBJECTS = ["Graph", "Image", "Analysis"]


def default() -> MenuArrangement:
    return MenuArrangement(list(SUBJECTS))


class MenuArrangementTests(unittest.TestCase):
    def test_the_default_is_one_row(self) -> None:
        self.assertEqual((default().second, default().hidden), ([], []))
        self.assertEqual(top_row(default().top), ["File", "Edit", "Graph", "Image", "Analysis", "Window", "Help"])

    def test_where_names_row_and_index_of_movable_menus_only(self) -> None:
        arrangement = MenuArrangement(["Graph"], ["Image", "Analysis"])
        self.assertEqual(arrangement.where("Analysis"), (SECOND, 1))
        self.assertEqual(arrangement.where("Graph"), (TOP, 0))
        for fixed in ("File", "Edit", "Window", "Help", None, "Nothing"):
            self.assertIsNone(arrangement.where(fixed))

    def test_move_counts_the_index_without_the_menu_moved(self) -> None:
        arrangement = default()
        arrangement.move("Image", TOP, 0)  # one to the left, past Graph
        self.assertEqual(arrangement.top, ["Image", "Graph", "Analysis"])
        arrangement.move("Image", TOP, 2)  # right after Analysis
        self.assertEqual(arrangement.top, ["Graph", "Analysis", "Image"])
        arrangement.move("Analysis", SECOND)
        arrangement.move("Graph", SECOND, 0)
        self.assertEqual((arrangement.top, arrangement.second), (["Image"], ["Graph", "Analysis"]))
        arrangement.move("Graph", HIDDEN)  # the end of the row
        arrangement.move("Image", HIDDEN, 99)
        self.assertEqual(arrangement.hidden, ["Graph", "Image"])
        self.assertEqual(sorted(arrangement.titles()), sorted(SUBJECTS))
        with self.assertRaises(KeyError):
            arrangement.move("File", TOP)

    def test_a_saved_arrangement_comes_back_as_it_was(self) -> None:
        arrangement = default()
        arrangement.move("Image", SECOND)
        arrangement.move("Analysis", HIDDEN)
        again = MenuArrangement.from_json(arrangement.to_json(), default())
        self.assertEqual(again, arrangement)

    def test_reading_a_saved_arrangement_cleans_it(self) -> None:
        saved = json.dumps({TOP: ["Analysis", "Gone", "Analysis", 3], SECOND: ["Image"], HIDDEN: []})
        # Unknown and repeated names are left out; the menus it does not
        # name go where the default has them (Graph first in the top row).
        self.assertEqual(MenuArrangement.from_json(saved, default()), MenuArrangement(["Graph", "Analysis"], ["Image"]))

    def test_an_arrangement_of_the_14_menus(self) -> None:
        """What still fits is kept. A hidden menu that took in commands of a
        menu that was not hidden shows again."""
        old = ["Data", "Image", "Drift", "View", "Profiles", "Magnetism", "STXM", "Analysis", "Macros", "Utilities"]
        read = lambda *hidden: self.read(old, "Analysis", *hidden)  # noqa: E731
        self.assertEqual(read(), MenuArrangement(["Analysis"], ["Data", "Image", "Graph", "Profiles"]))
        self.assertEqual(read("Profiles", "Drift").hidden, ["Profiles"])  # Profiles took in nothing
        for title, others in TOOK_FROM[0][1].items():
            for other in others:  # one of them shown is enough
                self.assertEqual(read(title, *(others - {other}) - {"Data", "Image", "Analysis"}).hidden, [], (title, other))
            self.assertIn(title, read(title, *others).hidden)

    def test_an_arrangement_of_the_7_menus(self) -> None:
        """Graph has the place of View. It has commands of Window, too, which
        nobody can hide: so it shows where View was hidden."""
        old = ["View", "Image", "Analysis"]
        self.assertEqual(self.read(old, "View"), MenuArrangement(["Data", "Graph", "Profiles"], ["Image", "Analysis"]))
        self.assertEqual(self.read(old, "Image", "View"), MenuArrangement(["Data", "Image", "Profiles", "Graph"], ["Analysis"]))
        self.assertEqual(self.read(old, "Analysis", "Image").hidden, [])  # Image has Stitch Images of View
        self.assertEqual(self.read(old, "View", "Image", "View").hidden, ["Image"])
        self.assertEqual(self.read(old, "View", "Analysis").hidden, ["Analysis"])  # took in nothing

    def read(self, old: list[str], on_top: str, *hidden: str) -> MenuArrangement:
        saved = {TOP: [on_top], SECOND: [title for title in old if title != on_top], HIDDEN: []}
        saved = {row: [title for title in titles if title not in hidden] for row, titles in saved.items()}
        return MenuArrangement.from_json(
            json.dumps({**saved, HIDDEN: list(hidden)}), MenuArrangement(["Data", "Image", "Profiles", "Analysis", "Graph"])
        )

    def test_anything_unreadable_gives_the_default(self) -> None:
        for text in ("", "not json", "[1, 2]", None, 7, json.dumps({TOP: "Image"}), json.dumps({TOP: [["Data"], 3], HIDDEN: None})):
            self.assertEqual(MenuArrangement.from_json(text, default()), default(), text)

    def test_a_top_row_that_does_not_fit_hands_its_last_menus_on(self) -> None:
        arrangement = MenuArrangement(["Image", "Analysis"], ["Graph"])
        # Room for File, Edit, Window, Help and one more menu.
        top, second = display_rows(arrangement, lambda row: len(row) <= 5)
        self.assertEqual(top, ["File", "Edit", "Image", "Window", "Help"])
        # Analysis, which did not fit, opens the second row.
        self.assertEqual(second, ["Analysis", "Graph"])
        # The arrangement itself is kept, for a wider Browser.
        self.assertEqual(arrangement.top, ["Image", "Analysis"])
        self.assertEqual(
            display_rows(arrangement, lambda row: True)[0],
            ["File", "Edit", "Image", "Analysis", "Window", "Help"],
        )
        # No room at all: every movable menu goes down, in its order.
        top, second = display_rows(arrangement, lambda row: len(row) <= 4)
        self.assertEqual(top, ["File", "Edit", "Window", "Help"])
        self.assertEqual(second, ["Image", "Analysis", "Graph"])


if __name__ == "__main__":
    unittest.main()
