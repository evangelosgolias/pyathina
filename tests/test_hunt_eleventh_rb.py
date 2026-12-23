"""What the independent review (RB) of the eleventh search's fixes found:
data files, experiments, fitting spectra and baselines."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import peak_fit as pf
from pyathina.baseline import BaselineSubtractionWindow
from pyathina import xas_edges as xe
from pyathina.elmitec import _parse_fov
from pyathina.experiment import Experiment
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.io import IMPORT_NOTE_KEY, load_stack_from_h5
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def setUpModule() -> None:
    global app
    app = QApplication.instance() or QApplication([])


class MetalsKeepTheirEdgesTests(unittest.TestCase):
    """An element's two edges count where the spectrum rises at them; that
    rise was compared with the largest one, whatever made it."""

    def film(self) -> tuple[np.ndarray, np.ndarray]:
        """Fe L2,3 of a film: lines of 6 % and 3 % on a level of 1."""
        x = np.arange(695.0, 745.0, 0.25)
        y = 1.0 + pf.gaussian(x, 708.5, 0.06, 2.0) + pf.gaussian(x, 721.5, 0.03, 2.6)
        return x, y

    def test_a_thin_film_with_a_bad_start_or_a_bad_point(self) -> None:
        x, good = self.film()
        starts = {"good": good}
        starts["first point 0"] = np.where(np.arange(x.size) == 0, 0.0, good)
        starts["settling"] = good * (1.0 - 0.3 * np.exp(-np.arange(x.size) / 3.0))
        starts["a point without light"] = np.where(np.arange(x.size) == 150, 0.0, good)
        starts["a spike"] = np.where(np.arange(x.size) == 150, 1.5, good)
        for name, y in starts.items():
            with self.subTest(name):
                guess = xe.guess_edges(x, y)
                self.assertEqual((guess.edge_set, guess.symbol), ("l23", "Fe"))

    def test_the_lines_of_the_rare_earths_lie_below_their_levels(self) -> None:
        # M5 and M4 lines as measured in absorption (eV): the levels in the
        # table are those of photoemission.
        for symbol, first, second in (
            ("Sm", 1080.0, 1106.0), ("Gd", 1186.0, 1217.0), ("Er", 1405.0, 1448.0),
            ("Tm", 1463.0, 1508.0), ("Yb", 1520.5, 1568.0),
        ):
            x = np.arange(first - 15.0, second + 20.0, 0.25)
            y = 1.0 + pf.gaussian(x, first, 1.0, 2.0) + pf.gaussian(x, second, 0.2, 2.0)
            with self.subTest(symbol):
                guess = xe.guess_edges(x, y)
                self.assertEqual((guess.edge_set, guess.symbol), ("m45", symbol))

    def test_the_sum_rules_start_with_the_element_measured(self) -> None:
        # After cobalt was looked at: a film of iron whose first image was
        # dark got Co and its number of holes (2.49, not 3.39).
        from pyathina.sum_rules_window import SumRulesWindow

        self.addCleanup(app_settings().remove, "sum_rules")
        settings = app_settings()
        for key, value in {"edge": "l23", "element": "Co", "holes": 2.49}.items():
            settings.setValue(f"sum_rules/{key}", value)
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        x, y = self.film()
        y[0] = 0.0
        dichroism = pf.gaussian(x, 708.5, 0.02, 2.0) - pf.gaussian(x, 721.5, 0.008, 2.6)
        window.set_spectra(x, y - dichroism / 2, y + dichroism / 2)
        self.assertEqual((window.settings.element, window.settings.holes), ("Fe", 3.39))


class FieldOfViewTests(unittest.TestCase):
    def test_a_comma_that_parts_a_word_from_the_number(self) -> None:
        # The preset's name in a DAT file: 10 um became 0.1, 100 um pixels.
        for text, expected in {
            "LEEM,10um": (10.0, "um"), "PEEM,100 \u00b5m": (100.0, "um"), "MEM, 50um": (50.0, "um"),
            "2,5 \u00b5m": (2.5, "um"), "FoV 7,5um": (7.5, "um"), "0,125 um": (0.125, "um"),
            "1,000 nm": (None, ""), "12,500 nm": (None, ""),
        }.items():
            with self.subTest(text):
                self.assertEqual(_parse_fov(text), expected)


class EdgePointsByHandTests(unittest.TestCase):
    def test_they_stay_with_the_range_on_the_pre_edge_peaks(self) -> None:
        # O K: a step of 1 at 535 eV and a pre-edge peak of 0.3 at 529.5.
        x = np.arange(520.0, 560.0, 0.1)
        y = 0.2 + xe.unit_step(x, 535.0, 1.0) + pf.gaussian(x, 529.5, 0.3, 1.0)
        window = PeakFitWindow(x, y, source_name="O K", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        points = [522.0, 535.0, 555.0]
        for index, point in enumerate(points):
            window.edge_editor.spin_for(index).setValue(point)
        window.edge_editor.spin_width.setValue(1.0)
        window.range_region.setRegion((526.0, 532.0))
        window._handle_released()
        window.set_background("constant")
        window.set_background("edge_steps")
        np.testing.assert_allclose(window.model.edge_steps.points(), points, atol=1e-6)
        window.set_normalized(True)
        window.add_component("gaussian")
        np.testing.assert_allclose(window.model.edge_steps.points(), points, atol=1e-6)
        rows = pf.component_table(window.run_fit().model)
        [area] = [row["area"] for row in rows if row["area"] is not None]
        # Its area over the jump between the two points: the arctan step is
        # 0.0122 high at 522 eV and 0.9920 at 555.
        self.assertAlmostEqual(area, 0.3 * 1.0645 / 0.9798, delta=0.003)


class FolderCase(unittest.TestCase):
    """A folder of its own for each test."""

    def setUp(self) -> None:
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)


class LoneBackupInAFileTests(FolderCase):
    def test_one_that_an_older_version_saved_is_an_ordinary_dataset(self) -> None:
        # athina until 1.51 copied a backup alone and saved it so: nothing
        # could be done with it, nor after the file was opened again.
        experiment = Experiment()
        raw = np.arange(24.0, dtype=np.float32).reshape(2, 3, 4)
        for name in ("A", "B"):
            item = experiment.add_stack(ImageStack(raw, name=name), name=name)
            experiment.create_backup(item.item_id)
        experiment.remove(item.item_id)  # B: its backup is alone
        path = save_experiment_hdf5(experiment, self.folder / "work.h5")
        read = {item.name: item for item in load_experiment_hdf5(path).items()}
        self.assertEqual({name: item.kind for name, item in read.items()},
                         {"A": "loaded", "A_undo": "backup", "B_undo": "loaded"})
        experiment = load_experiment_hdf5(path)
        items = {item.name: item for item in experiment.items()}
        self.assertEqual(experiment.rename_item(items["B_undo"].item_id, "raw").name, "raw")
        self.assertEqual(experiment.backup_for(items["A"].item_id).name, "A_undo")
        np.testing.assert_array_equal(items["B_undo"].stack.data, raw)


class HDF5FileTests(FolderCase):
    def test_a_growing_dataset_whose_last_part_is_one_block_without_an_end(self) -> None:
        # Four images of the file that is there, then a block without an end
        # (count 1) of one that is not.
        with h5py.File(self.folder / "first.h5", "w") as h5:
            h5["data"] = np.arange(4.0)[:, None, None] * np.ones((4, 3, 5))
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        endless = h5py.h5s.UNLIMITED
        for start, block, name in ((0, 4, "first.h5"), (4, endless, "gone.h5")):
            here = h5py.h5s.create_simple((8, 3, 5), (endless, 3, 5))
            here.select_hyperslab((start, 0, 0), (1, 1, 1), (1, 1, 1), (block, 3, 5))
            there = h5py.h5s.create_simple((4, 3, 5), (endless, 3, 5))
            there.select_hyperslab((0, 0, 0), (1, 1, 1), (1, 1, 1), (block, 3, 5))
            plist.set_virtual(here, name.encode(), b"data", there)
        with h5py.File(self.folder / "scan.h5", "w", libver="latest") as h5:
            space = h5py.h5s.create_simple((8, 3, 5), (endless, 3, 5))
            h5py.h5d.create(h5.id, b"images", h5py.h5t.NATIVE_FLOAT, space, plist)
        stack = load_stack_from_h5(self.folder / "scan.h5")
        self.assertEqual(stack.data[:4, 0, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertIn("gone.h5 is not there", stack.data_array.attrs[IMPORT_NOTE_KEY])

    def test_a_profile_path_that_leads_round_in_a_circle(self) -> None:
        # As one that leads nowhere: the images load, numbered.
        with h5py.File(self.folder / "scan.h5", "w") as h5:
            h5["images"] = np.zeros((3, 4, 5))
            h5["circle"] = h5py.SoftLink("/circle")
        profile = {
            "data_path": "/images", "axes": {"z": {"path": "/circle"}},
            "metadata": [{"path": "/circle", "label": "none"}],
        }
        stack = load_stack_from_h5(self.folder / "scan.h5", import_profile=profile)
        self.assertEqual(stack.data.shape, (3, 4, 5))
        problem = stack.data_array.attrs["h5_axis_info"]["z"]["problem"]
        self.assertEqual(problem, "/circle not found")


class NewImportProfileTests(unittest.TestCase):
    """New profile empties the name; what is typed then was lost with OK,
    or took the place of another one without a name."""

    def setUp(self) -> None:
        app_settings().remove(HDF5ImportProfileDialog.SETTINGS_KEY)
        self.addCleanup(app_settings().remove, HDF5ImportProfileDialog.SETTINGS_KEY)
        self.dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, self.dialog)
        self.dialog.profile_name.setText("Beamline")
        self.dialog.data_path.setText("/entry/data")
        self.dialog._save_current_profile()

    def stored(self) -> dict[str, str]:
        return {profile["name"]: profile["data_path"] for profile in self.dialog._load_profiles()}

    def test_ok_keeps_what_was_typed(self) -> None:
        self.dialog.profile_combo.setCurrentIndex(0)  # New profile
        self.dialog.data_path.setText("/entry/other")
        self.dialog.accept()
        self.assertEqual(self.stored(), {"Beamline": "/entry/data", "HDF5 profile": "/entry/other"})

    def test_two_without_a_name_are_two(self) -> None:
        for path in ("/one", "/two"):
            self.dialog.profile_combo.setCurrentIndex(0)
            self.dialog.data_path.setText(path)
            self.dialog._save_current_profile()
        self.dialog.data_path.setText("/two/changed")  # the same one, saved again
        self.dialog._save_current_profile()
        self.assertEqual(
            self.stored(),
            {"Beamline": "/entry/data", "HDF5 profile": "/one", "HDF5 profile 2": "/two/changed"},
        )

    def test_ok_does_not_store_one_that_was_only_looked_at_or_deleted(self) -> None:
        self.dialog.profile_combo.setCurrentIndex(0)
        self.dialog.accept()
        self.assertEqual(self.stored(), {"Beamline": "/entry/data"})
        self.dialog.profile_combo.setCurrentIndex(1)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.dialog._delete_selected_profile()
        self.dialog.accept()
        self.assertEqual(self.stored(), {})


class UndoOfANameTests(unittest.TestCase):
    def test_undo_takes_back_the_name_still_being_typed(self) -> None:
        # The button leaves the cursor in the box: Undo took back the change
        # before, and left nothing to redo.
        x = np.linspace(80.0, 92.0, 121)
        y = 100.0 + pf.gaussian(x, 84.0, 500.0, 1.2)
        window = PeakFitWindow(x, y, source_name="Au", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("constant")
        window.add_component("gaussian")
        window.set_background("linear")
        steps = []
        window.show()
        box = next(iter(window.cards.values())).edit_name
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, "Au 4f")
        for button in ("undo", "undo", "redo", "redo"):
            getattr(window, f"btn_{button}").click()
            [name] = [component.name for component in window.model.components]
            steps.append((window.model.background, name))
        self.assertEqual(
            steps, [("linear", "C1"), ("constant", "C1"), ("linear", "C1"), ("linear", "Au 4f")]
        )


class PeakShapedBaselineTests(unittest.TestCase):
    """Baseline, Manual, gauss and lor: Fit starts on the top of the points
    that it fits, not on the peak that a mask leaves out."""

    X = np.linspace(0.0, 100.0, 401)

    def window(self, truth: np.ndarray) -> BaselineSubtractionWindow:
        peak = pf.gaussian(self.X, 80.0, 400.0, 3.0)
        noise = np.random.default_rng(5).normal(0.0, 1.0, self.X.size)
        window = BaselineSubtractionWindow(self.X, truth + peak + noise, source_name="c")
        self.addCleanup(dispose, window)
        return window

    @staticmethod
    def leave_out_the_peak(window) -> None:
        window.btn_add_mask.click()
        window._mask_regions[0].setRegion((70.0, 90.0))

    def test_the_hump_beside_a_masked_peak(self) -> None:
        for kind, hump in (
            ("gauss", np.exp(-(((self.X - 30.0) / 6.0) ** 2))),
            ("lor", 1.0 / (1.0 + ((self.X - 30.0) / 6.0) ** 2)),
        ):
            for height in (50.0, -15.0):
                for masked_first in (True, False):
                    with self.subTest(kind=kind, height=height, masked_first=masked_first):
                        truth = 20.0 + height * hump
                        window = self.window(truth)
                        if masked_first:
                            self.leave_out_the_peak(window)
                        window.mode_tabs.setCurrentIndex(1)  # Manual
                        window.cmb_manual_type.setCurrentText(kind)
                        if not masked_first:
                            self.leave_out_the_peak(window)
                        window.btn_fit_manual.click()
                        rms = np.sqrt(np.mean((window._baseline - truth) ** 2))
                        self.assertLess(rms, 0.5)

    def test_fit_starts_from_a_node_that_was_dragged(self) -> None:
        window = self.window(20.0 + 50.0 * np.exp(-(((self.X - 30.0) / 6.0) ** 2)))
        self.leave_out_the_peak(window)
        window.mode_tabs.setCurrentIndex(1)
        window.cmb_manual_type.setCurrentText("gauss")
        window._node_items[1].setPos(27.0, 60.0)
        window.btn_fit_manual.click()
        self.assertEqual(window._nodes[1].tolist(), [27.0, 60.0])


if __name__ == "__main__":
    unittest.main()
