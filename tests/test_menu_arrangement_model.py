"""The menu arrangement (Windows, Linux) without Qt: moves, saving and the
top row handing menus on when it does not fit."""

from __future__ import annotations

import json
import unittest

from pyathina.menu_arrangement import (
    HIDDEN,
    SECOND,
    TOP,
    MenuArrangement,
    display_rows,
    top_row,
)

SUBJECTS = ["Data", "Image", "Drift", "View", "Profiles", "Magnetism", "STXM", "Analysis"]


def default() -> MenuArrangement:
    return MenuArrangement.default(SUBJECTS)


class MenuArrangementTests(unittest.TestCase):
    def test_the_default_is_the_layout_athina_comes_with(self) -> None:
        arrangement = default()
        self.assertEqual(arrangement.top, ["Utilities"])
        self.assertEqual(arrangement.second, SUBJECTS)
        self.assertEqual(arrangement.hidden, [])
        self.assertEqual(
            top_row(arrangement.top), ["File", "Edit", "Utilities", "Window", "Help"]
        )

    def test_where_names_row_and_index_of_movable_menus_only(self) -> None:
        arrangement = default()
        self.assertEqual(arrangement.where("Magnetism"), (SECOND, 5))
        self.assertEqual(arrangement.where("Utilities"), (TOP, 0))
        for fixed in ("File", "Edit", "Window", "Help", None, "Nothing"):
            self.assertIsNone(arrangement.where(fixed))

    def test_move_counts_the_index_without_the_menu_moved(self) -> None:
        arrangement = default()
        arrangement.move("Image", SECOND, 0)  # one to the left, past Data
        self.assertEqual(arrangement.second[:3], ["Image", "Data", "Drift"])
        arrangement.move("Image", SECOND, 2)  # right after Drift
        self.assertEqual(arrangement.second[:3], ["Data", "Drift", "Image"])
        arrangement.move("Magnetism", TOP, 0)  # first after Edit
        self.assertEqual(arrangement.top, ["Magnetism", "Utilities"])
        arrangement.move("STXM", HIDDEN)  # the end of the row
        arrangement.move("Data", HIDDEN, 99)
        self.assertEqual(arrangement.hidden, ["STXM", "Data"])
        self.assertEqual(sorted(arrangement.titles()), sorted(SUBJECTS + ["Utilities"]))
        with self.assertRaises(KeyError):
            arrangement.move("File", TOP)

    def test_a_saved_arrangement_comes_back_as_it_was(self) -> None:
        arrangement = default()
        arrangement.move("Magnetism", TOP, 0)
        arrangement.move("STXM", HIDDEN)
        again = MenuArrangement.from_json(arrangement.to_json(), default())
        self.assertEqual(again, arrangement)

    def test_reading_a_saved_arrangement_cleans_it(self) -> None:
        saved = json.dumps(
            {
                TOP: ["Magnetism", "Gone", "Magnetism", 3],
                SECOND: ["Image", "Data"],
                HIDDEN: ["STXM"],
            }
        )
        arrangement = MenuArrangement.from_json(saved, default())
        # Unknown and repeated names are left out; the menus it does not
        # name go where the default has them (Utilities first in the top
        # row; Drift, View, Profiles, Analysis at their default places).
        self.assertEqual(arrangement.top, ["Utilities", "Magnetism"])
        self.assertEqual(
            arrangement.second,
            ["Image", "Data", "Drift", "View", "Profiles", "Analysis"],
        )
        self.assertEqual(arrangement.hidden, ["STXM"])
        self.assertEqual(sorted(arrangement.titles()), sorted(SUBJECTS + ["Utilities"]))

    def test_anything_unreadable_gives_the_default(self) -> None:
        for text in ("", "not json", "[1, 2]", None, 7, json.dumps({TOP: "Image"})):
            self.assertEqual(MenuArrangement.from_json(text, default()), default(), text)

    def test_a_top_row_that_does_not_fit_hands_its_last_menus_on(self) -> None:
        arrangement = default()
        arrangement.move("Image", TOP, 0)
        arrangement.move("Drift", TOP, 1)
        # Room for File, Edit, Window, Help and two more menus.
        fits = lambda row: len(row) <= 6  # noqa: E731
        top, second = display_rows(arrangement, fits)
        self.assertEqual(top, ["File", "Edit", "Image", "Drift", "Window", "Help"])
        # Utilities, which did not fit, opens the second row.
        self.assertEqual(second[:2], ["Utilities", "Data"])
        # The arrangement itself is kept, for a wider Browser.
        self.assertEqual(arrangement.top, ["Image", "Drift", "Utilities"])
        self.assertEqual(
            display_rows(arrangement, lambda row: True)[0],
            ["File", "Edit", "Image", "Drift", "Utilities", "Window", "Help"],
        )
        # No room at all: every movable menu goes down, in its order.
        top, second = display_rows(arrangement, lambda row: len(row) <= 4)
        self.assertEqual(top, ["File", "Edit", "Window", "Help"])
        self.assertEqual(second[:4], ["Image", "Drift", "Utilities", "Data"])


if __name__ == "__main__":
    unittest.main()
