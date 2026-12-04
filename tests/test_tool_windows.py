"""Every tool window of the Data Browser is listed in pyathina.tool_windows,
and those showing the experiment's data close with it."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QWidget

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina.app import MainWindow  # noqa: E402
from pyathina.tool_windows import (  # noqa: E402
    CLOSED_WITH,
    CLOSES,
    STAY_LISTED,
    STAYS,
    TOOL_WINDOWS,
    kinds_closing_with_experiment,
)


class FakeWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.close_count = 0

    def close(self) -> bool:  # noqa: D102 - counts the calls
        self.close_count += 1
        return super().close()


def _window_attributes(window) -> list[str]:
    return sorted(
        name
        for name in vars(window)
        if not name.startswith("_") and name.endswith(("_window", "_windows"))
    )


class ToolWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        QApplication.processEvents()

    def test_every_window_attribute_is_listed(self) -> None:
        listed = set(TOOL_WINDOWS) | set(CLOSED_WITH)
        missing = [name for name in _window_attributes(self.window) if name not in listed]
        self.assertEqual(
            missing,
            [],
            "List these in pyathina.tool_windows.TOOL_WINDOWS: CLOSES if they "
            "show the open experiment's data, else STAYS.",
        )
        unknown = [name for name in sorted(listed) if not hasattr(self.window, name)]
        self.assertEqual(unknown, [], "Listed but not an attribute of MainWindow.")
        self.assertTrue(set(TOOL_WINDOWS.values()) <= {CLOSES, STAYS})
        for partner in CLOSED_WITH.values():
            self.assertEqual(TOOL_WINDOWS[partner], CLOSES)
        self.assertTrue(STAY_LISTED <= set(kinds_closing_with_experiment()))

    def test_closing_the_experiment_closes_and_forgets_its_windows(self) -> None:
        main = self.window
        fakes: dict[str, FakeWindow] = {}

        def put(kind: str) -> None:
            fake = FakeWindow()
            fakes[kind] = fake
            value = getattr(main, kind)
            if isinstance(value, dict):
                value[f"{kind}-key"] = fake
            elif isinstance(value, list):
                value.append(fake)
            else:
                self.assertIsNone(value, kind)
                setattr(main, kind, fake)

        closing = kinds_closing_with_experiment() + list(CLOSED_WITH)
        for kind in closing:
            put(kind)
        staying = [
            kind
            for kind, closes in TOOL_WINDOWS.items()
            if closes == STAYS and getattr(main, kind) is None
        ]
        for kind in staying:
            put(kind)

        main._close_data_windows()

        for kind in closing:
            if kind == "xps_profile_windows":
                continue  # each closes with its image window
            self.assertGreaterEqual(fakes[kind].close_count, 1, kind)
            value = getattr(main, kind)
            if kind in STAY_LISTED:
                self.assertIn(fakes[kind], value, kind)
            elif isinstance(value, (dict, list)):
                self.assertEqual(len(value), 0, kind)
            else:
                self.assertIsNone(value, kind)
        for kind in staying:
            self.assertEqual(fakes[kind].close_count, 0, kind)
            self.assertIs(getattr(main, kind), fakes[kind], kind)
            setattr(main, kind, None)
        main.spectral_pca_windows.clear()
        main.xps_profile_windows.clear()
        self.assertIsNone(main._active_stack_display_window)


if __name__ == "__main__":
    unittest.main()
