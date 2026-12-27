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

SUBJECTS = ["View", "Image", "Analysis"]


def default() -> MenuArrangement:
    return MenuArrangement(list(SUBJECTS))


class MenuArrangementTests(unittest.TestCase):
    def test_the_default_is_one_row(self) -> None:
        self.assertEqual((default().second, default().hidden), ([], []))
        self.assertEqual(top_row(default().top), ["File", "Edit", "View", "Image", "Analysis", "Window", "Help"])

    def test_where_names_row_and_index_of_movable_menus_only(self) -> None:
        arrangement = MenuArrangement(["View"], ["Image", "Analysis"])
        self.assertEqual(arrangement.where("Analysis"), (SECOND, 1))
        self.assertEqual(arrangement.where("View"), (TOP, 0))
        for fixed in ("File", "Edit", "Window", "Help", None, "Nothing"):
            self.assertIsNone(arrangement.where(fixed))

    def test_move_counts_the_index_without_the_menu_moved(self) -> None:
        arrangement = default()
        arrangement.move("Image", TOP, 0)  # one to the left, past View
        self.assertEqual(arrangement.top, ["Image", "View", "Analysis"])
        arrangement.move("Image", TOP, 2)  # right after Analysis
        self.assertEqual(arrangement.top, ["View", "Analysis", "Image"])
        arrangement.move("Analysis", SECOND)
        arrangement.move("View", SECOND, 0)
        self.assertEqual((arrangement.top, arrangement.second), (["Image"], ["View", "Analysis"]))
        arrangement.move("View", HIDDEN)  # the end of the row
        arrangement.move("Image", HIDDEN, 99)
        self.assertEqual(arrangement.hidden, ["View", "Image"])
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
        # name go where the default has them (View first in the top row).
        self.assertEqual(MenuArrangement.from_json(saved, default()), MenuArrangement(["View", "Analysis"], ["Image"]))

    def test_an_arrangement_of_the_14_menus(self) -> None:
        """What still fits is kept. A hidden menu that took in commands of a
        menu that was not hidden shows again."""
        def read(*hidden: str) -> MenuArrangement:
            old = ["Data", "Image", "Drift", "View", "Profiles", "Magnetism", "STXM", "Analysis", "Macros", "Utilities"]
            saved = {TOP: ["Analysis"], SECOND: [title for title in old if title != "Analysis"], HIDDEN: []}
            saved = {row: [title for title in titles if title not in hidden] for row, titles in saved.items()}
            return MenuArrangement.from_json(json.dumps({**saved, HIDDEN: list(hidden)}), default())

        self.assertEqual(read(), MenuArrangement(["Analysis"], ["Image", "View"]))
        self.assertEqual(read("View", "Drift").hidden, ["View"])  # View took in nothing
        for title, others in TOOK_FROM.items():
            for other in others:  # one of them shown is enough
                self.assertEqual(read(title, *(others - {other})).hidden, [], (title, other))
            self.assertIn(title, read(title, *others).hidden)
        self.assertEqual(read("Macros", "Utilities", "Data").hidden, [])

    def test_anything_unreadable_gives_the_default(self) -> None:
        for text in ("", "not json", "[1, 2]", None, 7, json.dumps({TOP: "Image"}), json.dumps({TOP: [["Data"], 3], HIDDEN: None})):
            self.assertEqual(MenuArrangement.from_json(text, default()), default(), text)

    def test_a_top_row_that_does_not_fit_hands_its_last_menus_on(self) -> None:
        arrangement = MenuArrangement(["Image", "Analysis"], ["View"])
        # Room for File, Edit, Window, Help and one more menu.
        top, second = display_rows(arrangement, lambda row: len(row) <= 5)
        self.assertEqual(top, ["File", "Edit", "Image", "Window", "Help"])
        # Analysis, which did not fit, opens the second row.
        self.assertEqual(second, ["Analysis", "View"])
        # The arrangement itself is kept, for a wider Browser.
        self.assertEqual(arrangement.top, ["Image", "Analysis"])
        self.assertEqual(
            display_rows(arrangement, lambda row: True)[0],
            ["File", "Edit", "Image", "Analysis", "Window", "Help"],
        )
        # No room at all: every movable menu goes down, in its order.
        top, second = display_rows(arrangement, lambda row: len(row) <= 4)
        self.assertEqual(top, ["File", "Edit", "Window", "Help"])
        self.assertEqual(second, ["Image", "Analysis", "View"])


if __name__ == "__main__":
    unittest.main()
