"""Every tool window of the Data Browser is listed in pyathina.tool_windows,
and those showing the experiment's data close with it."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QMessageBox, QWidget

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina.models import ImageStack  # noqa: E402
from pyathina.tool_windows import (  # noqa: E402
    CLOSED_WITH,
    CLOSES,
    STAY_LISTED,
    STAYS,
    TOOL_WINDOWS,
    kinds_closing_with_experiment,
)
from tests.main_window_case import MainWindowTestCase


class FakeWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.close_count = 0

    def close(self) -> bool:  # noqa: D102 - counts the calls
        self.close_count += 1
        return super().close()

    def shut_down(self) -> None:  # the console's: IPython's threads
        pass

    close_series = close_set_results = shut_down  # the angle histogram's, the sum rules'


def _window_attributes(window) -> list[str]:
    return sorted(
        name
        for name in vars(window)
        if not name.startswith("_") and name.endswith(("_window", "_windows"))
    )


class ToolWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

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

    def test_tool_windows_close_with_their_dataset(self) -> None:
        # They stayed open for a dataset gone with its folder, or by Average
        # and delete (2026-12-13).
        main = self.window
        folder = main.experiment.create_folder("Sample")
        for remove in (
            main.average_and_delete_active_stack,
            lambda: main.remove_experiment_folder(folder.folder_id),
        ):
            item_id = main.experiment.add_stack(
                ImageStack(np.ones((2, 8, 8)), name="scan"), parent_id=folder.folder_id
            ).item_id
            main._refresh_browser()
            main._set_active_window(item_id, main.display_experiment_item(item_id))
            main.open_image_rotation()
            main.show_data_editor(item_id)
            editor = main._data_editors[item_id]
            editor.model.setData(editor.model.index(0, 0), "5")  # not applied
            opened = main._tool_windows_for_item(item_id)
            self.assertEqual(len(opened), 2)
            with patch(
                "PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes
            ) as question:
                remove()
            question.assert_called_once()  # about the removal, not the edit
            self.assertIsNone(main.experiment.get(item_id))
            self.assertFalse(any(window.isVisible() for window in opened))

    def test_saving_for_a_removed_dataset_says_so(self) -> None:
        # The note and the filtered image were lost without a word
        # (2026-12-13).
        main = self.window
        item_id = main.add_stack_to_experiment(ImageStack(np.ones((1, 8, 8)), name="scan"))
        main._refresh_browser(select_id=item_id)
        main.open_fft_filter()
        [fft] = main.fft_filter_windows
        main.show_item_metadata(item_id)
        metadata = main.metadata_windows[item_id]
        main._remove_items_now([main.experiment.get(item_id)])
        metadata.note_edit.setPlainText("seen at 83 K")
        fft.btn_apply.click()
        self.assertTrue(fft.btn_save.isEnabled())
        image = ImageStack(np.ones((1, 8, 8)), name="result")

        for title, save in (
            ("Dataset note", metadata.btn_save_note.click),
            ("FFT filter", fft.btn_save.click),
            ("PCA background", lambda: main._save_pca_background_result(item_id, "background", image, {})),
            ("Particle analysis", lambda: main._save_particle_analysis(item_id, image, {})),
        ):
            main.statusBar().clearMessage()
            save()
            self.assertEqual(
                main.statusBar().currentMessage(),
                f"{title}: the dataset is no longer in the experiment; nothing was saved.",
            )
        self.assertEqual(main.experiment.items(), [])

    def test_tool_windows_say_the_new_name_of_their_dataset(self) -> None:
        # Renamed "A_old" (another dataset then called "A"), the windows
        # said "A" while they worked on A_old.
        main = self.window
        item_id = main.add_stack_to_experiment(
            ImageStack(np.random.default_rng(1).random((5, 16, 16)), name="A")
        )
        display = main.display_experiment_item(item_id)
        main._refresh_browser(select_id=item_id)
        for open_window in (
            lambda: main.show_data_editor(item_id),
            main.open_fft_filter,
            main.open_image_rotation,
            lambda: main.show_item_metadata(item_id),
            main.open_particle_analysis,
            main.open_pca_background,
            main.open_spectral_pca,
        ):
            main._set_active_window(item_id, display)
            open_window()
        windows = [
            *main._tool_windows_for_item(item_id),
            main.metadata_windows[item_id],
        ]
        self.assertEqual(len(windows), 7)
        self.assertTrue(all(w.windowTitle().endswith(" A") for w in windows))
        main.rename_experiment_item(item_id, "A_old")
        self.assertEqual(
            sorted(w.windowTitle() for w in windows),
            [
                "Edit data – A_old",
                "FFT filtering - A_old",
                "Metadata - A_old",
                "Particle analysis - A_old",
                "Robust PCA background extraction - A_old",
                "Rotate image - A_old",
                "Spectral PCA / clusters — A_old",
            ],
        )
        editor = main._data_editors[item_id]
        editor.model.setData(editor.model.index(0, 0), "42")
        self.assertEqual(editor.windowTitle(), "Edit data – A_old *")
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard
        ) as question:
            editor.close()
        self.assertIn("to A_old before closing", question.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
