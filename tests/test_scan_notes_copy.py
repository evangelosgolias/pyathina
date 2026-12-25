"""The experiment's copy of the scan notes, a row of UserData."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from pyathina import app_user_data
from pyathina.app_scan_notes import ScanNotesDialog, keep_scan_notes, kept_scan_notes
from pyathina.experiment import Experiment
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests import test_scan_window
from tests.main_window_case import place_asked_for
from tests.test_scan_window import write_scan


class ScanNotesTests(test_scan_window.ScanCase):
    def setUp(self) -> None:
        super().setUp()
        self.raw = write_scan(self.root / "a", "0390", 3)
        write_scan(self.root / "b", "0391", 3, minutes=5)

    def kept(self) -> dict[str, list[str]]:
        return {Path(folder).name: [note["text"] for note in notes] for folder, notes in kept_scan_notes(self.window.experiment).items()}

    def rows(self) -> list[tuple[str, str]]:
        found = self.window.workspace.data_tree.findItems("UserData", Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)
        return [(found[0].child(row).text(0), found[0].child(row).text(3)) for row in range(found[0].childCount())] if found else []

    def test_it_begins_with_a_note_and_follows_the_file(self) -> None:
        (self.root / "ScanNotes.csv").write_text("Session,ScanID,Path,Notes\n20260610,0391,b,from Excel\n", encoding="utf-8")
        self.open()
        self.assertEqual((self.kept(), self.rows()), ({}, []))  # looking leaves nothing in the experiment
        self.type("0390", "good")
        self.assertEqual((self.kept(), self.rows()), ({"20260610": ["good", "from Excel"]}, [("20260610", "scan notes")]))
        text = (self.root / "ScanNotes.csv").read_text("utf-8-sig")
        (self.root / "ScanNotes.csv").write_text(text.replace("from Excel", "drifts"), encoding="utf-8-sig")
        self.look()
        self.assertEqual(self.kept(), {"20260610": ["good", "drifts"]})
        # The file is gone: that is when the copy is wanted.
        with patch.object(self.scans.notes, "all", return_value=[]):
            self.scans.tell_notes()
        self.assertEqual(self.kept(), {"20260610": ["good", "drifts"]})

    def test_the_copy_opens_on_the_screen_of_a_narrow_data_browser(self) -> None:
        """Wider than the Data Browser at the left edge of the screen, it was
        first made centred on it: beyond the screen, as Qt said on the Mac."""
        window, folder = self.window, str(self.root)
        window.resize(300, 500)
        window.move(0, 40)
        window.show()
        note = {"scan_id": "0390", "started": "2026-06-10 10:00:00", "path": "a", "text": "good", "marked": ""}
        keep_scan_notes(window.experiment, folder, [note])
        asked = []
        with patch.object(ScanNotesDialog, "show", lambda dialog: asked.append(place_asked_for(dialog))):
            window.show_scan_notes(folder)
        self.assertLess(window.width(), asked[0].width())
        screen = window.screen().availableGeometry()
        self.assertTrue(screen.contains(asked[0]), (asked[0], screen))

    def test_an_import_brings_the_notes(self) -> None:
        self.open()
        self.type("0391", "")  # (nothing yet)
        self.assertEqual(self.kept(), {})
        self.choose("0390")
        self.scans.import_chosen()
        self.assertEqual(self.kept(), {})
        self.scans.close()
        (self.root / "ScanNotes.csv").write_text("Session,ScanID,Path,Notes\n20260610,0391,b,from Excel\n", encoding="utf-8")
        self.open()
        self.look()
        self.choose("0391")
        self.scans.import_chosen()
        self.until(lambda: self.kept() == {"20260610": ["from Excel"]})

    def test_read_without_the_data_and_kept_in_the_file(self) -> None:
        self.open()
        self.type("0390", "good, small drift")
        path = Path(self.root).parent / "experiment.h5"
        save_experiment_hdf5(self.window.experiment, path)
        loaded = load_experiment_hdf5(path)
        self.assertEqual(kept_scan_notes(loaded), kept_scan_notes(self.window.experiment))
        folder = next(iter(kept_scan_notes(self.window.experiment)))
        self.window.open_user_data(f"scans:{folder}")
        dialog = self.window._scan_notes_dialogs[folder]
        row = dialog.table.topLevelItem(0)
        self.assertEqual([row.text(column) for column in range(4)], ["0390", "2026-06-12 10:15", "a", "good, small drift"])
        self.scans.set_folder("")
        dialog.btn_list.click()
        self.assertEqual(self.scans.notes.folder, folder)

    def test_removed_until_the_next_note(self) -> None:
        self.open()
        self.type("0390", "good")
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(tree.findItems("20260610", Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)[0])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as asked:
            self.window.workspace.remove_selected()
        self.assertIn("Remove the scan notes '20260610'?", asked.call_args.args[2])
        self.assertIn("ScanNotes.csv in the data folder stays", asked.call_args.args[2])
        self.look()
        self.assertEqual((self.kept(), self.rows()), ({}, []))
        self.assertIn("good", (self.root / "ScanNotes.csv").read_text("utf-8-sig"))
        self.type("0391", "too dark")
        self.assertEqual(self.kept(), {"20260610": ["good", "too dark"]})
        said = []
        with patch.object(app_user_data, "run_dialog", lambda dialog: said.append(dialog.heading.text()) or False):
            self.window.remove_user_data("")
        self.assertEqual(said, ["UserData holds what you wrote: 2 scan notes."])

    def test_a_whole_experiment_brings_them(self) -> None:
        self.open()
        self.type("0390", "good")
        other, theirs = Experiment(), self.window.experiment.metadata["pyathina_scan_notes"]
        other.metadata["pyathina_scan_notes"] = [{**theirs[0], "folder": "/other/beamtime"}]
        self.window._merge_imported_experiment_nodes(
            other, source_path=Path("x.h5"), target_folder_id=self.window.experiment.root_folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
        )
        self.assertEqual(self.kept(), {"20260610": ["good"], "beamtime": ["good"]})
        # Of a folder that both have, those that are not here yet.
        [own] = theirs[0]["notes"]
        other.metadata["pyathina_scan_notes"] = [
            {**theirs[0], "notes": [{**own, "text": "of last week"}, {**own, "scan_id": "0385", "started": "2026-05-20 10:00:00", "text": "drifts"}]}
        ]
        self.window._merge_imported_experiment_nodes(
            other, source_path=Path("x.h5"), target_folder_id=self.window.experiment.root_folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
        )
        self.assertEqual(self.kept(), {"20260610": ["drifts", "good"], "beamtime": ["good"]})

    def test_what_a_damaged_file_says(self) -> None:
        for damaged in (None, 3, "x", [1, {"folder": "a"}, {"notes": []}, {"folder": "b", "notes": [None, {"text": "t"}]}]):
            experiment = Experiment()
            experiment.metadata["pyathina_scan_notes"] = damaged
            self.assertIn(len(kept_scan_notes(experiment)), (0, 1))


if __name__ == "__main__":
    unittest.main()
