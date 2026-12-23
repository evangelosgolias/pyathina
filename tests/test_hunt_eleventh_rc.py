"""What the review of the eleventh hunt found in the fixes to drift correction,
the command line, particle analysis and the Slice viewer (reviewer C)."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter

from pyathina import batch_align, models
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.particle_analysis import ParticleAnalysisWindow, analyze_particles
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class EnergiesMeasuredTwice(MainWindowTestCase):
    """Circular plus and minus at 706, 708 and 720 eV: neighbours with one
    energy, drawn one after the other. Layer k holds 100 k + x."""

    CLEAR_SETTINGS = ("slice_viewer",)

    def open(self, energies):
        layer, _y, x = np.indices((len(energies), 3, 4))
        data = xr.DataArray(
            100.0 * layer + x, dims=("z", "y", "x"), coords={"z": ("z", np.asarray(energies), {"units": "eV"})}
        )
        item = self.window.experiment.add_stack(ImageStack.from_xarray(data, name="pairs"), name="pairs")
        self.window._refresh_browser()
        self.window.open_slice_viewer([item.item_id])
        return self.window.slice_viewer_windows[item.item_id]

    def test_an_energy_typed_takes_the_nearer_of_its_two_layers(self) -> None:
        # It always went to the first of them, also from the second.
        viewer = self.open(np.repeat([706.0, 708.0, 720.0], 2))
        for start, energy, wanted in ((5, "706", 1), (0, "706", 0), (1, "706", 1), (0, "708", 2), (5, "708.4 eV", 3)):
            viewer.set_index("z", start)
            edit = viewer.views["z"].edit
            edit.setText(energy)
            edit.setModified(True)
            viewer.views["z"]._value_entered()
            self.assertEqual(viewer.indices["z"], wanted)

    def test_read_back_a_few_mev_apart(self) -> None:
        # Plus and minus lie either way round then: the nearer energy was that
        # of the other one nearly everywhere, and the last row had no room.
        energies = np.array([706.0, 705.996, 706.25, 706.252, 706.5, 706.497])
        edges = np.linspace(705.875, 706.625, 7)
        for values, borders in ((energies, edges), (-energies, -edges)):
            middles = 0.5 * (borders[1:] + borders[:-1])
            np.testing.assert_allclose(models._coord_edges(values), borders, atol=1e-9)
            np.testing.assert_allclose(models.pixel_places(values), middles, atol=1e-9)
            self.assertEqual([models.nearest_pixel(values, value) for value in middles], list(range(6)))
            self.assertGreater(np.bincount(models.even_grid(values), minlength=6).min(), 2)  # all are painted
        viewer = self.open(energies)
        view = viewer.views["y"]
        for number, energy in enumerate(0.5 * (edges[1:] + edges[:-1])):
            viewer._view_hovered(view, QPointF(1.0, energy))
            self.assertTrue(viewer.readout.text().endswith(f"value {100 * number + 1}"), viewer.readout.text())
            viewer._view_clicked(view, QPointF(1.0, energy))
            self.assertEqual(viewer.indices["z"], number)
        # Steps that all go one way are no noise, however fine.
        fine = np.array([706.0, 706.001, 706.002, 707.0, 708.0])
        np.testing.assert_allclose(models._coord_edges(fine), [705.9995, 706.0005, 706.0015, 706.501, 707.5, 708.5])
        self.assertEqual([models.nearest_pixel(fine, value) for value in (706.0009, 706.4, 706.6)], [1, 2, 3])


class SavedDriftOfAChunk(MainWindowTestCase):
    def test_the_chunk_it_was_made_on_is_not_moved_again(self) -> None:
        # Apply saved lights up after Drift: pressed with that chunk still
        # shown, or with All chunks, it moved its layers as far again.
        window = self.window
        scene = gaussian_filter(np.random.default_rng(1).normal(size=(70, 80)), 2)
        drifting = np.stack([np.roll(scene, 2 * layer, axis=1)[12:58, 14:66] for layer in range(3)])
        data = xr.DataArray(np.stack([drifting, drifting]), dims=("t", "z", "y", "x"))
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(data, name="scan"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        window._set_alignment_method("correlation")
        window.run_alignment()
        self.assertTrue(self._wait_until(lambda: not window._alignment_running, 30.0))
        inside = (slice(None), slice(None), slice(8, -8), slice(12, -12))

        def chunks() -> np.ndarray:
            return window.experiment.get(item_id).full_stack.data.copy()

        still = np.stack([drifting[0]] * 3)[None][inside][0]
        corrected = chunks()
        np.testing.assert_allclose(corrected[inside][0], still, atol=0.01)
        window.apply_selected_saved_drift()
        np.testing.assert_array_equal(chunks(), corrected)
        self.assertIn("Chunk 0 of scan has these corrections already", window.statusBar().currentMessage())
        # With All chunks the others take them, and this one stays.
        window.set_item_all_chunks(item_id, True)
        window.apply_selected_saved_drift()
        both = chunks()
        np.testing.assert_array_equal(both[0], corrected[0])
        np.testing.assert_allclose(both[inside][1], still, atol=0.01)
        self.assertIn("to the other chunks of scan", window.statusBar().currentMessage())
        # Chunks that were given other numbers since: not known any more.
        item = window.experiment.get(item_id)
        self.assertEqual(window._chunk_with_saved_drift(item), 0)
        attrs = item.full_stack.data_array.attrs
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = attrs[IMAGE_OPERATIONS_METADATA_KEY] + [{"operation": "remove_chunks"}]
        self.assertIsNone(window._chunk_with_saved_drift(item))


class ManualThresholdOfParticles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def open(self, image: np.ndarray) -> ParticleAnalysisWindow:
        window = ParticleAnalysisWindow("item", ImageStack(image[None], name="spots"))
        self.addCleanup(dispose, window)
        return window

    @staticmethod
    def use(window: ParticleAnalysisWindow, method: str) -> None:
        window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData(method))
        window.update_analysis()

    def test_a_level_typed_stays_while_another_method_is_tried(self) -> None:
        # Otsu tried for a comparison put its own level over the one typed.
        image = np.zeros((40, 40))
        image[5:12, 5:12], image[20:30, 20:30] = 100.0, 40.0
        window = self.open(image)
        self.use(window, "manual")
        window.spin_manual.setValue(70.0)
        for method in ("otsu", "local", "manual"):
            self.use(window, method)
            self.assertEqual(window.spin_manual.value(), 70.0)
        self.assertEqual(len(window.result.measurements), 1)

    def test_manual_starts_from_what_the_rolling_ball_left_after_local_too(self) -> None:
        # Local has a level for each pixel: Manual started from that of the
        # image with its background, far above all that is left of it.
        _rows, columns = np.mgrid[:60, :60]
        image = 3.0 * columns
        for row, column in ((15, 15), (15, 45), (45, 15), (45, 45)):
            image[row - 3 : row + 4, column - 3 : column + 4] += 50.0
        window = self.open(image)
        window.spin_background.setValue(10)
        self.use(window, "local")
        self.assertLess(window.spin_manual.value(), 50.0)  # the image goes to 200 and more
        self.use(window, "manual")
        self.assertEqual(len(window.result.measurements), 4)


class PerimeterOfParticles(unittest.TestCase):
    def test_positions_as_measured_have_one(self) -> None:
        # A disk of radius 10 on positions a twentieth of a step off, or
        # rounded to 0.01 where a step is 0.0417: no perimeter, no circularity.
        rows, columns = np.mgrid[:60, :60]
        disk = np.where((rows - 30.0) ** 2 + (columns - 30.0) ** 2 <= 100.0, 1.0, 0.0)
        even = np.arange(60.0)
        measured = even + 0.05 * np.sin(2.0 * even)
        rounded = np.round(0.0417 * even, 2) / 0.0417
        for name, x, given in (
            ("measured", measured, True), ("rounded", rounded, True), ("finer in one half", np.cumsum(np.repeat([2.0, 4.0], 30)) / 3.0, False),
        ):
            with self.subTest(name):
                [row] = analyze_particles(
                    disk, x_coords=x, y_coords=even, threshold_method="manual", manual_threshold=0.5,
                    gaussian_sigma=0.0, watershed_enabled=False,
                ).measurements
                if given:
                    self.assertAlmostEqual(row["perimeter"], 20.0 * np.pi, delta=0.04 * 20.0 * np.pi)
                    self.assertAlmostEqual(row["circularity"], 1.0, delta=0.08)
                else:
                    self.assertTrue(np.isnan(row["perimeter"]) and np.isnan(row["circularity"]))


class HeadlessAlignment(unittest.TestCase):
    def test_two_results_named_alike_but_for_their_capitals(self) -> None:
        # One file on most Macs and on Windows: the shifts replaced the stack.
        with tempfile.TemporaryDirectory() as folder:
            scan = Path(folder, "scan.npy")
            np.save(scan, np.zeros((2, 8, 8), dtype=np.float32))
            said = io.StringIO()
            with contextlib.redirect_stderr(said), self.assertRaises(SystemExit) as end:
                batch_align.main([str(scan), str(Path(folder, "out.npy")), "--save-shifts", str(Path(folder, "OUT"))])
            self.assertEqual(end.exception.code, 2)
            self.assertIn("is given for two results", said.getvalue())
            self.assertEqual([path.name for path in Path(folder).iterdir()], ["scan.npy"])


if __name__ == "__main__":
    unittest.main()
