"""The seventh hunt (21 December 2026). Each test was written first and seen
to fail on 1.42.9 before its fix."""

from __future__ import annotations

import importlib.util
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.models import ImageStack


def _stack(values: np.ndarray, name: str = "s") -> ImageStack:
    layers, rows, columns = values.shape
    array = xr.DataArray(
        values.astype(np.float32),
        dims=("z", "y", "x"),
        coords={
            "z": np.arange(layers, dtype=float),
            "y": np.arange(rows, dtype=float),
            "x": np.arange(columns, dtype=float),
        },
    )
    return ImageStack.from_xarray(array, name=name)


# It writes the Igor files of a few tests; athina does not need it.
needs_igorwriter = unittest.skipUnless(
    importlib.util.find_spec("igorwriter"), "igorwriter is not installed"
)


class RobustPCABorderTests(unittest.TestCase):
    def test_smoothing_beside_an_empty_border_takes_no_median_in(self) -> None:
        # The empty pixels held the image's median while the background was
        # smoothed: beside them it came out 2952 for 2380.
        from pyathina.pca_background import RobustPCABackgroundModel

        rng = np.random.default_rng(1)
        layers, rows, columns = 12, 48, 64
        yy, xx = np.mgrid[0:rows, 0:columns].astype(float)
        illumination = 2000.0 + 30.0 * xx + 10.0 * yy
        data = np.array([(1.0 + 0.05 * k) * illumination for k in range(layers)])
        for k in range(layers):
            y, x = rng.integers(8, rows - 8), rng.integers(8, columns - 8)
            data[k, y - 2 : y + 3, x - 2 : x + 3] += 800.0
        bordered = data.copy()
        bordered[:, :, :6] = np.nan
        bordered[:, :, -6:] = np.nan
        inner = (slice(None), slice(None), slice(6, columns - 6))
        cropped, _ = RobustPCABackgroundModel(_stack(data[inner])).reconstruct(smoothing_sigma=3.0)
        found, _ = RobustPCABackgroundModel(_stack(bordered)).reconstruct(smoothing_sigma=3.0)
        truth = np.array([(1.0 + 0.05 * k) * illumination for k in range(layers)])[inner]
        self.assertTrue(np.isnan(found[:, :, :6]).all())
        # As good as the same stack without its border (73.5 there; 1144 was found).
        self.assertLess(float(np.max(np.abs(found[inner] - truth))), 1.2 * float(np.max(np.abs(cropped - truth))))



class SavedDriftFollowsTheLayersTests(unittest.TestCase):
    SAVED = "pyathina_saved_drift_corrections"

    def stack_with_saved_drift(self) -> ImageStack:
        stack = _stack(np.random.default_rng(2).normal(size=(4, 16, 16)))
        shifts = [[float(k), 0.0] for k in range(4)]
        transforms = [[[1.0, 0.0, 0.0], [0.0, 1.0, float(k)], [0.0, 0.0, 1.0]] for k in range(4)]
        stack.data_array.attrs["alignment_shifts"] = np.asarray(shifts)
        stack.data_array.attrs[self.SAVED] = {
            "version": 2, "method": "correlation", "reference_mode": "fixed", "reference_index": 0,
            "source_shape": [4, 16, 16], "shifts_yx": shifts, "transforms": transforms,
            "models": ["translation"] * 4,
        }
        return stack

    def test_flip_stack_reorders_the_saved_corrections(self) -> None:
        # alignment_shifts followed the layers; the saved corrections, which
        # Apply saved uses, stayed in the old order.
        from pyathina.image_operations import reverse_stack, select_stack_layers

        flipped = reverse_stack(self.stack_with_saved_drift(), source_name="s").data_array.attrs
        saved = flipped[self.SAVED]
        self.assertEqual([dy for dy, _dx in saved["shifts_yx"]], [3.0, 2.0, 1.0, 0.0])
        self.assertEqual([m[1][2] for m in saved["transforms"]], [3.0, 2.0, 1.0, 0.0])
        self.assertEqual(saved["source_shape"], [4, 16, 16])
        self.assertEqual(saved["reference_index"], 3)  # the same layer, now last
        kept = select_stack_layers(self.stack_with_saved_drift(), [1, 3], source_name="s").data_array.attrs[self.SAVED]
        self.assertEqual([dy for dy, _dx in kept["shifts_yx"]], [1.0, 3.0])
        self.assertEqual(kept["source_shape"], [2, 16, 16])

    def test_rotate_image_drops_the_drift_measured_on_other_rows(self) -> None:
        # Kept unturned: applied to the partner stack it doubled the drift.
        from pyathina.image_operations import rotate_stack

        for angle, flip in ((90.0, False), (0.0, True), (30.0, False)):
            with self.subTest(angle=angle, flip=flip):
                attrs = rotate_stack(self.stack_with_saved_drift(), angle, flip_y=flip).data_array.attrs
                self.assertNotIn(self.SAVED, attrs)
                self.assertNotIn("alignment_shifts", attrs)
        kept = rotate_stack(self.stack_with_saved_drift(), 0.0).data_array.attrs
        self.assertIn(self.SAVED, kept)

    def test_rotate_axes_drops_the_drift_of_other_axes(self) -> None:
        # A drift along y stayed saved as dy after x and y were swapped.
        from pyathina.image_operations import rotate_axes

        attrs = rotate_axes(self.stack_with_saved_drift(), "YXZ").data_array.attrs
        self.assertNotIn(self.SAVED, attrs)
        self.assertNotIn("alignment_shifts", attrs)
        same = rotate_axes(self.stack_with_saved_drift(), "XYZ").data_array.attrs
        self.assertIn(self.SAVED, same)


class DriftRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_each_drift_correction_records_its_shifts(self) -> None:
        # Twice run, the records held no shifts: nothing in the dataset
        # still said what the first run did.
        from unittest.mock import MagicMock, patch

        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        data = np.random.default_rng(0).normal(size=(3, 40, 50))
        item_id = window.add_stack_to_experiment(ImageStack(data, name="drift"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        transforms = np.repeat(np.eye(3)[None], 3, axis=0)
        for shifts in ([[0.0, 0.0], [8.0, 2.0], [1.0, 1.0]], [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]):
            with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
                "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
            ):
                window.run_alignment()
            stack = window.experiment.get(item_id).stack
            window._on_alignment_finished(stack.data + 1.0, np.asarray(shifts), transforms, ["translation"] * 3)
        history = window.experiment.get(item_id).stack.data_array.attrs["pyathina_image_operations"]
        records = [record for record in history if record["operation"] == "drift_correction"]
        self.assertEqual([record["shifts_yx"] for record in records], [
            [[0.0, 0.0], [8.0, 2.0], [1.0, 1.0]], [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]
        ])
        self.assertEqual(records[0]["models"], ["translation"] * 3)


class RecordsSayWhatWasUsedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def run_dialog(self, command: str, dialog_class: str, values: dict):
        from unittest.mock import patch

        from PyQt6.QtWidgets import QDialog

        from pyathina import operation_dialogs
        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        data = np.random.default_rng(3).normal(100.0, 5.0, size=(2, 30, 30))
        item_id = window.add_stack_to_experiment(ImageStack(data, name="img"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        dialog = getattr(operation_dialogs, dialog_class)
        patches = [patch.object(dialog, "exec", return_value=QDialog.DialogCode.Accepted)]
        patches += [patch.object(dialog, name, return_value=value) for name, value in values.items()]
        for active in patches:
            active.start()
            self.addCleanup(active.stop)
        getattr(window, command)()
        return window.experiment.get(item_id).stack.data_array.attrs["pyathina_image_operations"][-1]

    def test_an_automatic_threshold_records_no_manual_value(self) -> None:
        # It recorded the greyed-out Manual field (50) as "threshold".
        record = self.run_dialog(
            "threshold_active_image", "ThresholdDialog",
            {"threshold_method": "otsu", "threshold_value": 50.0},
        )
        self.assertEqual(record["method"], "otsu")
        self.assertNotIn("threshold", record)
        manual = self.run_dialog(
            "threshold_active_image", "ThresholdDialog",
            {"threshold_method": "manual", "threshold_value": 101.0},
        )
        self.assertEqual(manual["threshold"], 101.0)

    def test_edges_record_thresholds_for_canny_only(self) -> None:
        record = self.run_dialog("detect_active_edges", "EdgeDetectionDialog", {"edge_method": "sobel"})
        self.assertNotIn("thresholds", record)


class KernelThreadTests(unittest.TestCase):
    def test_a_snapshot_while_another_thread_adds_datasets(self) -> None:
        # The Jupyter kernel's thread added datasets while autosave and Save
        # copied the experiment: "OrderedDict mutated during iteration".
        import threading

        from pyathina.experiment import Experiment

        experiment = Experiment()
        for number in range(30):
            experiment.add_stack(ImageStack(np.zeros((4, 64, 64), np.float32), name=f"d{number}"))
        stop = threading.Event()

        def cell() -> None:
            number = 0
            while not stop.is_set() and number < 2000:
                experiment.add_stack(ImageStack(np.zeros((1, 2, 2), np.float32), name=f"nb{number}"))
                number += 1

        thread = threading.Thread(target=cell)
        thread.start()
        try:
            for _ in range(30):
                experiment.snapshot()
                list(experiment.items())
        finally:
            stop.set()
            thread.join()


class MapsWhileTheStackChangesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_fit_maps_of_a_stack_cropped_meanwhile(self) -> None:
        # Cropped while the maps ran: the save raised, an empty folder was
        # left and the task stayed "running".
        import time
        from unittest.mock import patch

        from PyQt6.QtWidgets import QApplication, QDialog

        from pyathina import fit_maps as fm
        from pyathina.app import MainWindow
        from pyathina.fit_maps_dialog import FitMapsChoice, FitMapsDialog
        from tests.test_fit_maps_ui import X, stack_data

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        array = xr.DataArray(
            stack_data(4, 4), dims=("z", "y", "x"),
            coords={"z": X, "y": np.arange(4.0) * 0.5, "x": np.arange(4.0) * 0.5},
        )
        array.coords["z"].attrs.update(long_name="Binding energy", units="eV")
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="peaks"))
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(0, 0, 1, 1)
        window.plot_z_profile()
        window._maybe_set_1d_operations_target(window.z_profile_window)
        window.open_peak_fit()
        fit = window.peak_fit_windows[-1]
        fit.set_background("linear")
        for position, height in ((10.0, 80.0), (14.0, 50.0)):
            component = fit.add_component("gaussian")
            component.position.value, component.height.value, component.fwhm_g.value = position, height, 1.3
        fit.range_region.setRegion((5.0, 20.0))
        fit.run_fit()
        real = fm.fit_maps

        def slow(*args, **kwargs):
            time.sleep(0.5)
            return real(*args, **kwargs)

        before = {folder.folder_id for folder in window.experiment.folders("root")}
        choice = FitMapsChoice(item_id, fm.FitMapOptions(leave_out=0.0), ("area",), "maps")
        with patch.object(fm, "fit_maps", slow), patch.object(
            FitMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted
        ), patch.object(FitMapsDialog, "choice", return_value=choice):
            fit.btn_fit_maps.click()
            window.show_python_console()
            window.python_console_window.run_igor_command("DeletePoints/M=1 0, 2, peaks")
            end = time.monotonic() + 20
            while time.monotonic() < end and not window.task_center._rows["fit_maps_1"][0].text().endswith(("finished", "failed")):
                QApplication.processEvents()
                time.sleep(0.01)
        self.assertTrue(window.task_center._rows["fit_maps_1"][0].text().endswith("finished"))
        [folder] = [f for f in window.experiment.folders("root") if f.folder_id not in before]
        maps = window.experiment.items(folder.folder_id)
        self.assertTrue(maps)
        # On the rows the maps were made of.
        np.testing.assert_array_equal(maps[0].stack.data_array.coords["y"].values, np.arange(4.0) * 0.5)


class QuitWhileWorkRunsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_quitting_asks_while_background_work_runs(self) -> None:
        # Quitting during Fit maps lost them without a word.
        from unittest.mock import MagicMock, patch

        from PyQt6.QtGui import QCloseEvent
        from PyQt6.QtWidgets import QMessageBox

        from pyathina.app import MainWindow

        window = MainWindow()
        self.addCleanup(window.deleteLater)
        # A download from a cloud drive is background work too.
        for work in (window._background_calls, window._downloads):
            work.append(MagicMock())
            event = QCloseEvent()
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as asked:
                window.closeEvent(event)
            asked.assert_called_once()
            self.assertFalse(event.isAccepted())
            work.clear()
        window._suppress_close_save_prompt = True
        window.close()


class KillWhileDriftRunsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_the_console_cannot_remove_the_dataset_being_drift_corrected(self) -> None:
        from unittest.mock import MagicMock, patch

        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        item_id = window.add_stack_to_experiment(ImageStack(np.random.default_rng(0).normal(size=(3, 20, 20)), name="img"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
            "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
        ):
            window.run_alignment()
        try:
            said = window._console_window().run_igor_command("KillWaves img")
        finally:
            window._alignment_running = False  # closing would wait for it
        self.assertIn("drift corrected", str(said))
        self.assertIsNotNone(window.experiment.get(item_id))


class CalibrationUndoOnAProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_undo_takes_the_step_out_of_the_profiles_history(self) -> None:
        # The axis was back at 700 eV, the history said "1. energy_calibration
        # 2. energy_calibration".
        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        energies = np.linspace(700, 720, 81)
        profile = xr.DataArray(np.exp(-((energies - 710) / 2) ** 2), dims=("energy",), coords={"energy": energies}, name="xas")
        profile.attrs["ListOfOperations"] = ["smoothing"]
        item_id = window.experiment.add_profile(profile, name="spec", kind="z profile").item_id
        window._calibration_count += 1
        number = window._calibration_count
        record = {"id": "c1", "shift": 2.0, "method": "test"}
        window._calibrations[number] = {
            "delta": 2.0, "record": record, "actions": [("axis", item_id), ("note", item_id)], "applied": False,
        }
        window._step_calibration(number, undo=False)
        self.assertEqual(window.experiment.get(item_id).profile.attrs["ListOfOperations"], ["smoothing", "energy_calibration"])
        window._step_calibration(number, undo=True)
        profile = window.experiment.get(item_id).profile
        self.assertEqual(float(profile.energy[0]), 700.0)
        self.assertEqual(profile.attrs["ListOfOperations"], ["smoothing"])


class MoreRecordsTests(unittest.TestCase):
    """Records that left out what was done."""

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from pyathina.app import MainWindow

        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(self.window.close)

    def made(self, shape, name, seed=0, values=None):
        rng = np.random.default_rng(seed)
        data = rng.normal(100.0, 10.0, size=shape).astype(np.float32) if values is None else values
        dims = ("t", "z", "y", "x")[-len(shape):]
        coords = {"x": 5 + 0.25 * np.arange(shape[-1]), "y": -2 + 0.5 * np.arange(shape[-2]), "z": np.arange(shape[-3], dtype=float)}
        if len(shape) == 4:
            coords["t"] = np.arange(shape[0], dtype=float)
        return self.window.add_stack_to_experiment(ImageStack.from_xarray(xr.DataArray(data, dims=dims, coords=coords), name=name))

    def shown(self, item_id):
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return display

    def last(self, item_id):
        return self.window.experiment.get(item_id).full_stack.data_array.attrs["pyathina_image_operations"][-1]

    def test_centre_histogram_of_a_complex_part_records_its_shifts(self) -> None:
        from pyathina.image_operations import centre_stack_histograms

        rng = np.random.default_rng(0)
        values = (rng.normal(3, 1, (2, 16, 16)) + 1j * rng.normal(0, 1, (2, 16, 16))).astype(np.complex64)
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="cz"))
        self.shown(item_id).set_complex_view("real")
        self.window.centre_active_histogram()
        [made] = [item for item in self.window.experiment.items() if item.name.startswith("cz_") and item.item_id != item_id]
        _result, shifts, _failed = centre_stack_histograms(ImageStack(np.real(values).astype(np.float32), name="re"))
        np.testing.assert_allclose(self.last(made.item_id)["shifts"], shifts, rtol=1e-6)

    def test_partition_records_the_pixels_kept(self) -> None:
        from PyQt6.QtCore import QRectF

        item_id = self.made((2, 20, 20), "P", seed=1)
        self.shown(item_id)
        stack = self.window.experiment.get(item_id).stack
        x, y = stack.x_coords, stack.y_coords
        rect = QRectF(float(x[3]), float(y[2]), float(x[9] - x[3]), float(y[8] - y[2]))  # 7 x 7 pixels
        saved = self.window._partition_region(item_id, rect, square=False, even=True)
        self.assertEqual(saved.full_stack.data.shape[1:], (6, 6))
        self.assertEqual(self.last(saved.item_id)["kept_pixels"], {"x": [3, 8], "y": [2, 7]})

    def test_append_records_the_chunk_of_a_4d_dataset(self) -> None:
        from unittest.mock import patch

        target = self.made((2, 8, 8), "T", seed=1)
        four = self.made((3, 2, 8, 8), "H4", seed=5)
        self.window.set_item_chunk(four, 2)
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[four]):
            self.shown(target)
            self.window.append_selected_images()
        self.assertEqual(self.last(target)["inserted_chunks"], {four: 2})


class IgorFilesTests(unittest.TestCase):
    """Igor's own metadata of waves (the user's real experiments read right
    in every value; these cases are in metadata they do not carry)."""

    def setUp(self) -> None:
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        from pathlib import Path

        self.folder = Path(folder.name)

    def packed(self, waves: dict) -> "Path":
        import struct

        import igorwriter

        data = b""
        for name, wave in waves.items():
            path = self.folder / f"{name}.ibw"
            wave.save(str(path))
            body = path.read_bytes()
            data += struct.pack("<HHi", 3, 0, len(body)) + body
        path = self.folder / "experiment.pxp"
        path.write_bytes(data)
        return path

    @needs_igorwriter
    def test_an_image_keeps_its_data_units(self) -> None:
        # A map in degrees lost "deg" (1D waves kept it): no map of angles.
        import h5py
        import igorwriter

        from pyathina.igor_io import load_h5xp_experiment, load_ibw, load_pxp_experiment
        from pyathina.image_operations import is_angle_map

        image = np.arange(12, dtype=np.float32).reshape(3, 4) * 10
        wave = igorwriter.IgorWave(image, name="phase")
        wave.set_datascale("deg")
        wave.save(str(self.folder / "phase.ibw"))
        self.assertEqual(load_ibw(self.folder / "phase.ibw").data_array.attrs.get("units"), "deg")
        wave = igorwriter.IgorWave(image, name="phase")
        wave.set_datascale("deg")
        [item] = load_pxp_experiment(self.packed({"phase": wave})).items()
        self.assertEqual(item.full_stack.data_array.attrs.get("units"), "deg")
        self.assertTrue(is_angle_map(item.full_stack))
        with h5py.File(self.folder / "units.h5xp", "w") as handle:
            dataset = handle.create_group("Packed Data").create_dataset("phase", data=image)
            dataset.attrs["IGORWaveType"] = np.int32(2)
            dataset.attrs["IGORWaveUnits"] = np.array([b"deg", b"", b""], dtype="S4")
            dataset.attrs["IGORWaveScaling"] = np.array([[0, 0], [1, 0], [1, 0]], dtype=float)
        [item] = load_h5xp_experiment(self.folder / "units.h5xp").items()
        self.assertEqual(item.full_stack.data_array.attrs.get("units"), "deg")

    @needs_igorwriter
    def test_open_leaves_out_igors_packages_folder_as_for_h5xp(self) -> None:
        import struct

        import igorwriter

        from pyathina.igor_io import load_pxp_experiment

        def record(kind: int, body: bytes) -> bytes:
            return struct.pack("<HHi", kind, 0, len(body)) + body

        def folder(name: str) -> bytes:  # a data-folder-start record (type 9)
            return record(9, name.encode().ljust(32, b"\0"))

        def wave(name: str) -> bytes:
            path = self.folder / f"{name}.ibw"
            igorwriter.IgorWave(np.ones((3, 4), np.float32), name=name).save(str(path))
            return record(3, path.read_bytes())

        data = wave("img") + folder("Packages") + wave("wZLineProfileWave") + record(10, b"")
        path = self.folder / "packages.pxp"
        path.write_bytes(data)
        self.assertEqual(sorted(item.name for item in load_pxp_experiment(path).items()), ["img", "wZLineProfileWave"])
        self.assertEqual([item.name for item in load_pxp_experiment(path, skip_packages=True).items()], ["img"])

    @needs_igorwriter
    def test_scaled_layers_without_units_are_no_layer_numbers(self) -> None:
        # SetScale/P z 700,0.5,"": read with units "index", so Make stack
        # numbered the layers and the energies were gone.
        import igorwriter

        from pyathina.igor_io import load_pxp_experiment

        waves = {}
        for name, start in (("lowE", 700.0), ("highE", 702.0)):
            wave = igorwriter.IgorWave(np.random.default_rng(0).random((4, 3, 4)).astype(np.float32), name=name)
            wave.set_dimscale("z", start, 0.5, "")
            waves[name] = wave
        unscaled = igorwriter.IgorWave(np.zeros((4, 3, 2), np.float32), name="plain")
        waves["plain"] = unscaled
        experiment = load_pxp_experiment(self.packed(waves))
        items = {item.name: item for item in experiment.items()}
        self.assertEqual(items["lowE"].stack.data_array.z.attrs["units"], "")
        self.assertEqual(items["plain"].stack.data_array.z.attrs["units"], "index")
        made = experiment.stack_items([items["lowE"].item_id, items["highE"].item_id], name="both")
        np.testing.assert_array_equal(made.stack.z_coords, np.r_[700 + 0.5 * np.arange(4), 702 + 0.5 * np.arange(4)])


class ChunkOfTheToolWindowsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_particle_analysis_records_the_chunk_it_analysed(self) -> None:
        # Opened on chunk 1, saved after stepping to chunk 0: recorded [0].
        from PyQt6.QtWidgets import QApplication

        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        rows, columns = 40, 50
        yy, xx = np.mgrid[0:rows, 0:columns]

        def image(count: int) -> np.ndarray:
            values = np.full((rows, columns), 10.0)
            for k in range(count):
                values[((yy - 20) ** 2 + (xx - 6 - 10 * k) ** 2) <= 9] = 50.0
            return values

        data = np.stack([np.stack([image(1), image(1)]), np.stack([image(4), image(4)])])
        array = xr.DataArray(
            data, dims=("t", "z", "y", "x"),
            coords={"t": [0.0, 1.0], "z": [0.0, 1.0], "y": np.arange(rows) * 1.0, "x": np.arange(columns) * 1.0},
        )
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="series"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id, window.stack_display_windows[item_id])
        window.set_item_chunk(item_id, 1)
        window.open_particle_analysis()
        analysis = window.particle_analysis_windows[-1]
        analysis.chk_watershed.setChecked(False)
        analysis.spin_min_area.setValue(5)
        analysis.update_analysis()
        window.set_item_chunk(item_id, 0)
        QApplication.processEvents()
        analysis.save_particle_map()
        [saved] = [item for item in window.experiment.items() if item.name.endswith("_particles")]
        record = saved.stack.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(int(np.nanmax(saved.stack.data)), 4)
        self.assertEqual(record["chunks"], [1])


class ParticlesAtAnEmptyBorderTests(unittest.TestCase):
    def test_a_particle_cut_by_an_empty_border_is_left_out(self) -> None:
        # Drift correction leaves the border empty (NaN): a disc cut by it
        # was kept with 85 of its 113 pixels. A NaN hole inside stays inside.
        from pyathina.particle_analysis import analyze_particles

        rows, columns, empty = 60, 80, 8
        yy, xx = np.mgrid[0:rows, 0:columns]
        image = np.full((rows, columns), 100.0)
        for cy, cx in ((30, 10), (30, 40), (15, 65)):
            image[((yy - cy) ** 2 + (xx - cx) ** 2) <= 36] = 250.0
        image[45, 40] = np.nan  # a lone empty pixel inside, beside no particle
        with_border = image.copy()
        with_border[:, :empty] = np.nan
        x = np.arange(columns) * 0.1
        y = np.arange(rows) * 0.1
        options = dict(gaussian_sigma=0.0, watershed_enabled=False, exclude_border=True, min_area=10)
        bordered = analyze_particles(with_border, x_coords=x, y_coords=y, **options)
        cropped = analyze_particles(with_border[:, empty:], x_coords=x[empty:], y_coords=y, **options)
        self.assertEqual(
            sorted(int(m["area_px"]) for m in bordered.measurements),
            sorted(int(m["area_px"]) for m in cropped.measurements),
        )
        self.assertEqual(len(bordered.measurements), 2)
        # An empty pixel touching a particle inside the image does not count as border.
        inside = image.copy()
        inside[30, 47] = np.nan
        kept = analyze_particles(inside, x_coords=x, y_coords=y, **options)
        self.assertEqual(len(kept.measurements), 3)


class SpectraWithRepeatedEnergiesTests(unittest.TestCase):
    def test_w2_point_by_point_on_the_same_energies(self) -> None:
        # A region scan measures 705 eV twice: w1 / w2 gave 3.75 at one.
        from pyathina.profile_operations import aligned_profile_values

        energies = np.array([701, 702, 703, 704, 705, 705, 706, 707.0])
        i0 = np.array([10, 10, 10, 10, 10, 8, 8, 8.0])
        np.testing.assert_array_equal(aligned_profile_values(energies, energies, i0), i0)
        # Other energies: a repeated one counts as the mean of its values.
        np.testing.assert_allclose(
            aligned_profile_values(np.array([704.5, 705.0, 705.5]), energies, i0), [9.5, 9.0, 8.5]
        )
        # Outside w2's energies: no value.
        self.assertTrue(np.isnan(aligned_profile_values(np.array([700.0]), energies, i0)).all())

    def test_loess_gives_repeated_energies_their_mean(self) -> None:
        # The fallback bandwidth was the whole range: a fit of everything.
        from pyathina.profile_operations import _loess_smooth

        x = np.repeat(np.arange(100.0), 2)
        y = np.where(np.abs(x - 50) < 1, 5.0, 1.0) + np.tile([0.1, -0.1], 100)
        smoothed = _loess_smooth(x, y, span_percent=1.0, robust_iterations=0)
        np.testing.assert_allclose(smoothed[x == 50], 5.0)
        np.testing.assert_allclose(smoothed[x == 10], 1.0)

    def test_loess_robust_pass_with_neighbours_at_one_energy(self) -> None:
        # A robust pass left a point out and its neighbours with weight all
        # lay at one (repeated) energy: lstsq's minimum-norm line gave
        # mean / (1 + distance²), so the end of this spectrum came out 0.035
        # on eV, 0.002 with x × 4 and 0.92 on keV. A local fit does not
        # depend on the axis' unit: x × 4 and x / 1024 are exact in binary.
        from pyathina.profile_operations import _loess_smooth

        x = np.array([
            1.5, 1.5, 2.0, 2.5, 3.0, 3.5, 3.5, 4.0, 5.5, 6.0, 6.5, 6.5, 7.5,
            9.0, 9.0, 9.0, 10.5, 12.0, 12.5, 12.5, 14.5, 14.5, 17.0, 17.5, 19.0, 20.0,
        ])
        y = np.array([
            1.057, 1.136, 0.727, 0.595, 0.129, -0.371, -0.302, -0.826, -0.731,
            -0.307, 0.012, 0.144, 0.866, 0.409, 0.344, 0.394, -1.1, -0.605,
            -0.07, -0.025, 1.053, 1.153, -0.894, -0.974, 5.31, 0.921,
        ])
        in_ev = _loess_smooth(x, y, span_percent=30.0, robust_iterations=2)
        for scale in (4.0, 1.0 / 1024.0):
            np.testing.assert_allclose(
                _loess_smooth(x * scale, y, span_percent=30.0, robust_iterations=2),
                in_ev, rtol=0, atol=1e-9,
            )
        self.assertGreater(in_ev[-1], 0.5)  # its data: 0.92, and 1.05 and 1.15 at 14.5

    def test_tougaard_meets_the_edge_average(self) -> None:
        # The scaled end met one point, not the mean of "Edge average".
        from pyathina.xps_background import tougaard_xps_background

        x = np.linspace(280.0, 300.0, 201)
        y = 100.0 + 50.0 * np.exp(-((x - 290.0) / 1.5) ** 2) + 20.0 * (x > 290.0)
        y_noisy = y.copy()
        y_noisy[0] += 10.0  # one noisy point at the end it is scaled to
        background, _details = tougaard_xps_background(x, y_noisy, edge_points=11, auto_scale=True)
        self.assertAlmostEqual(float(background[0]), float(np.mean(y_noisy[:11])), places=6)
        self.assertAlmostEqual(float(background[-1]), float(np.mean(y_noisy[-11:])), places=6)


class PeakFitInKeVTests(unittest.TestCase):
    def test_edge_steps_of_a_kev_spectrum_are_those_in_ev(self) -> None:
        # In keV the guess found no L3/L2 pair and drew one step: the white
        # line areas came out 17 and 21 % low.
        from pyathina import peak_fit as pf
        from tests.test_peak_fit import fe_l23

        e, mu = fe_l23()
        in_ev = pf.FitModel(background="edge_steps", fit_range=(700.0, 730.0), binding_energy=False)
        pf.initialize_edge_steps(in_ev, e, mu)
        in_kev = pf.FitModel(background="edge_steps", fit_range=(0.7, 0.73), binding_energy=False)
        pf.initialize_edge_steps(in_kev, e / 1000.0, mu, ev_per_unit=1000.0)
        self.assertEqual(in_kev.edge_steps.edge_set, in_ev.edge_steps.edge_set)
        np.testing.assert_allclose(
            np.asarray(in_kev.edge_steps.points()) * 1000.0, in_ev.edge_steps.points(), rtol=0, atol=1e-6
        )


class SumRulesInKeVTests(unittest.TestCase):
    """Energies in keV: the same results as in eV, with keV units."""

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def window_for(self, scale: float, unit: str):
        from PyQt6.QtWidgets import QApplication
        from pyathina.app import MainWindow
        from tests.test_moment_maps_ui import fe_stack

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        ids = []
        for sign, name in ((1.0, "plus"), (-1.0, "minus")):
            array = fe_stack(sign, name).data_array.copy(deep=True)
            array = array.assign_coords(
                z=xr.DataArray(
                    array.coords["z"].values / scale, dims=("z",),
                    attrs={"long_name": "Photon energy", "units": unit},
                )
            )
            ids.append(window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name)))
        window.workspace.data_tree.clearSelection()
        window.open_sum_rules()
        rules = window.sum_rules_window
        rules.cmb_region.setCurrentIndex(rules.cmb_region.findData("image"))
        rules.cmb_w1.setCurrentIndex(rules.cmb_w1.findData(ids[0]))
        rules.cmb_w2.setCurrentIndex(rules.cmb_w2.findData(ids[1]))
        rules.sources_changed.emit()
        QApplication.processEvents()
        rules.refresh()
        return window, rules, ids

    def test_the_element_the_moments_and_the_stability_line(self) -> None:
        self.compare_with_ev(1000.0, "keV")

    def test_in_mev_too(self) -> None:
        self.compare_with_ev(0.001, "meV")

    def compare_with_ev(self, scale: float, unit: str) -> None:
        _w, in_ev, _ids = self.window_for(1.0, "eV")
        _w, in_kev, _ids = self.window_for(scale, unit)
        self.assertEqual((in_kev.settings.edge, in_kev.settings.element), (in_ev.settings.edge, in_ev.settings.element))
        self.assertEqual(in_kev.settings.holes, in_ev.settings.holes)
        for key, value in in_ev.result.moments.items():
            self.assertAlmostEqual(in_kev.result.moments[key], value, places=6, msg=key)
        self.assertIsNotNone(in_kev.stable)
        self.assertAlmostEqual(in_kev.stable["shift"] * scale, in_ev.stable["shift"], places=9)

    def test_moment_maps_are_in_the_energy_unit_of_the_stacks(self) -> None:
        from unittest.mock import patch
        from PyQt6.QtWidgets import QDialog
        from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog

        window, rules, ids = self.window_for(1000.0, "keV")
        seen = {}

        def options(dialog):
            seen["split"] = dialog.findChildren(__import__("PyQt6.QtWidgets").QtWidgets.QLabel)
            return MomentMapOptions(1, 0.2, ("orbital", "spin", "p"), "maps")

        texts = []
        original = MomentMapsDialog.__init__

        def remember(dialog, names, shape, split_text, *args, **kwargs):
            texts.append(split_text)
            original(dialog, names, shape, split_text, *args, **kwargs)

        before = {folder.folder_id for folder in window.experiment.folders("root")}
        with patch.object(MomentMapsDialog, "__init__", remember), patch.object(
            MomentMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted
        ), patch.object(MomentMapsDialog, "options", lambda dialog: MomentMapOptions(1, 0.2, ("orbital", "spin", "p"), "maps")):
            rules.btn_maps.click()
        import time
        from PyQt6.QtWidgets import QApplication

        end, new = time.monotonic() + 30, []
        while time.monotonic() < end and not (new and window.experiment.items(new[0].folder_id)):
            QApplication.processEvents()
            new = [f for f in window.experiment.folders("root") if f.folder_id not in before]
            time.sleep(0.01)
        self.assertTrue(texts and "keV" in texts[0], texts)
        maps = {item.name: item for item in window.experiment.items(new[0].folder_id)}
        self.assertIn("p", maps, sorted(maps))
        self.assertEqual(maps["p"].stack.data_array.attrs["units"], "keV")
        self.assertEqual(maps["m_spin_eff"].stack.data_array.attrs["units"], "μB/atom")


if __name__ == "__main__":
    unittest.main()
