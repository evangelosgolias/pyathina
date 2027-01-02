"""RGB composite: three maps in one image, and their eight overlap classes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.rgb_composite import (
    CLASS_COLORS,
    CLASS_METADATA_KEY,
    COMPOSITE_METADATA_KEY,
    PALETTES,
    auto_levels,
    channel_intensity,
    class_colormap,
    class_counts,
    class_names,
    class_rgb,
    compose_rgb,
    otsu_threshold,
    overlap_codes,
)
from tests.main_window_case import MainWindowTestCase


def _hex(color: str) -> list[int]:
    return [int(color[i:i + 2], 16) for i in (1, 3, 5)]


class FunctionTests(unittest.TestCase):
    def test_channel_intensity_levels_gamma_and_nan(self) -> None:
        values = np.array([0.0, 5.0, 10.0, 20.0, np.nan])
        np.testing.assert_allclose(
            channel_intensity(values, 0.0, 10.0), [0.0, 0.5, 1.0, 1.0, 0.0]
        )
        np.testing.assert_allclose(
            channel_intensity(values, 0.0, 10.0, gamma=2.0)[1], 0.5 ** 0.5
        )
        # Equal levels: a step at the level.
        np.testing.assert_allclose(
            channel_intensity(values, 5.0, 5.0), [0.0, 0.0, 1.0, 1.0, 0.0]
        )

    def test_overlaps_mix_additively(self) -> None:
        on, off = np.ones((1, 1)), np.zeros((1, 1))
        levels = [(0.0, 1.0)] * 3

        def mix(*present):
            images = [on if flag else off for flag in present]
            return compose_rgb(images, levels)[0, 0].tolist()

        self.assertEqual(mix(1, 0, 0), [255, 0, 0])
        self.assertEqual(mix(1, 1, 0), [255, 255, 0])  # yellow
        self.assertEqual(mix(1, 0, 1), [255, 0, 255])  # magenta
        self.assertEqual(mix(0, 1, 1), [0, 255, 255])  # cyan
        self.assertEqual(mix(1, 1, 1), [255, 255, 255])
        self.assertEqual(mix(0, 0, 0), [0, 0, 0])
        # An empty channel is left out.
        self.assertEqual(
            compose_rgb([on, None, on], levels)[0, 0].tolist(), [255, 0, 255]
        )

    def test_color_blind_palette_keeps_every_overlap_apart(self) -> None:
        on, off = np.ones((1, 1)), np.zeros((1, 1))
        colors = set()
        for code in range(8):
            images = [on if code & (1 << index) else off for index in range(3)]
            colors.add(tuple(compose_rgb(images, [(0, 1)] * 3, palette="cvd")[0, 0]))
        self.assertEqual(len(colors), 8)
        self.assertEqual(PALETTES["cvd"].scale, 0.65)

    def test_auto_levels_and_otsu(self) -> None:
        values = np.arange(101, dtype=float)
        self.assertEqual(auto_levels(values), (1.0, 99.0))
        self.assertEqual(auto_levels(np.full(5, 3.0)), (3.0, 4.0))
        self.assertEqual(auto_levels(np.full(5, np.nan)), (0.0, 1.0))
        rng = np.random.default_rng(0)
        bimodal = np.concatenate([rng.normal(10, 1, 500), rng.normal(30, 1, 500)])
        self.assertTrue(14.0 < otsu_threshold(bimodal) < 26.0)
        self.assertEqual(otsu_threshold(np.full(4, 2.0)), 2.0)
        # A few hot pixels do not squeeze the two groups into one bin.
        hot = np.concatenate([bimodal, np.full(3, 1e6)])
        self.assertTrue(14.0 < otsu_threshold(hot) < 26.0)
        # Two levels, one of them rare, are still split.
        rare = np.concatenate([np.zeros(996), np.ones(4)])
        self.assertTrue(0.0 < otsu_threshold(rare) <= 1.0)

    def test_otsu_keeps_rare_signals_and_leaves_out_stray_pixels(self) -> None:
        from pyathina.rgb_composite import _otsu_split

        rng = np.random.default_rng(1)
        shape = (256, 256)

        def present(image) -> float:
            return float(np.mean(image >= otsu_threshold(image)))

        # A signal on 0.3 % of the pixels (under the top 0.5 %) is found.
        image = rng.normal(10.0, 1.0, shape)
        signal = np.zeros(shape, dtype=bool)
        signal.flat[rng.choice(signal.size, 196, replace=False)] = True
        image[signal] = rng.normal(30.0, 1.0, 196)
        self.assertEqual(present(image), 196 / signal.size)
        # A small particle far out in a quiet map is a particle.
        quiet = rng.normal(0.0, 0.001, (512, 512))
        quiet[100:105, 200:205] = 2.0
        self.assertEqual(present(quiet), 25 / quiet.size)
        # Hot and dead pixels (single, a bad row, spread over 2 × 2, at both
        # ends) do not take the split from the two groups.
        bimodal = np.where(
            rng.random(shape) < 0.5, rng.normal(10, 1, shape), rng.normal(30, 1, shape)
        )
        for strays in (
            {(0, slice(0, 5)): 1e6},
            {(slice(50, 52), slice(60, 62)): 1e6},
            {(7, 9): 1e6, (100, 3): 1e4, (200, 200): -1e6, (30, 30): -1e6},
        ):
            spoiled = bimodal.copy()
            for where, value in strays.items():
                spoiled[where] = value
            self.assertTrue(14.0 < otsu_threshold(spoiled) < 26.0, strays)
        # Without strays the split is Otsu's own (a long tail included).
        tail = rng.lognormal(0.0, 1.0, shape)
        self.assertEqual(otsu_threshold(tail), _otsu_split(tail.ravel(), tail.min(), tail.max(), 256))

    def test_overlap_codes_bits_and_no_data(self) -> None:
        first = np.array([[0.0, 1.0], [1.0, np.nan]])
        second = np.array([[0.0, 0.0], [1.0, 1.0]])
        third = np.array([[1.0, 0.0], [1.0, 0.0]])
        codes = overlap_codes([first, second, third], (0.5, 0.5, 0.5))
        self.assertEqual(codes.tolist(), [[4, 1], [7, -1]])
        self.assertEqual(class_counts(codes).tolist(), [0, 1, 0, 0, 1, 0, 0, 1])
        # Without the second map its bit is never set.
        codes = overlap_codes([first, None, third], (0.5, 0.5, 0.5))
        self.assertEqual(codes.tolist(), [[4, 1], [5, -1]])
        rgb = class_rgb(codes)
        self.assertEqual(rgb[0, 0].tolist(), _hex(CLASS_COLORS[4]))
        self.assertEqual(rgb[1, 1].tolist(), [0x9E, 0x9E, 0x9E])  # no data

    def test_class_names(self) -> None:
        self.assertEqual(
            class_names(["Fe", "Co", "Ni"]),
            ["none", "Fe", "Co", "Fe + Co", "Ni", "Fe + Ni", "Co + Ni", "Fe + Co + Ni"],
        )
        self.assertEqual(class_names(["Fe"])[2], "map 2")

    def test_class_colormap_steps(self) -> None:
        colormap = class_colormap()
        for code, color in enumerate(CLASS_COLORS):
            # Level code (of −0.5 … 7.5) sits in the middle of its step.
            position = (code + 0.5) / len(CLASS_COLORS)
            mapped = colormap.map(np.array([position]), mode="byte")[0][:3]
            self.assertEqual(list(mapped), _hex(color), code)


class CompositeWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        yy, xx = np.mgrid[0:20, 0:30].astype(float)
        self.maps = {
            "Fe": np.where(xx < 15, 100.0, 10.0),
            "Co": np.where(yy < 10, 50.0, 5.0),
            "Ni": np.where((xx >= 10) & (xx < 20), 80.0, 0.0),
        }
        self.ids = []
        for name, data in self.maps.items():
            stack = ImageStack(data[None].astype(np.float32), name=name)
            stack = stack.with_linear_axis_ranges(
                x_range=(0.0, 2.9), y_range=(0.0, 1.9),
                axis_units={"x": "µm", "y": "µm"},
            )
            self.ids.append(self.window.add_stack_to_experiment(stack))
        self.window._refresh_browser()
        self.app.processEvents()

    def tearDown(self) -> None:
        composite = self.window.rgb_composite_window
        if composite is not None:
            composite.close()
        super().tearDown()

    def open(self, ids=None):
        self.window.show_rgb_composite(self.ids if ids is None else ids)
        return self.window.rgb_composite_window

    def test_the_computed_threshold_decides(self) -> None:
        """Not its rounded text in the box, nor the end of the box: maps of
        1e-12 beside one bright pixel, and of 1e16, lost a whole class."""
        for size, bright in ((1.0, None), (1e16, None), (-1e16, None), (1e-12, 1.0), (1e-12, None), (1.2345678, None)):
            with self.subTest(size=size, bright=bright):
                values = np.tile(np.r_[np.ones(10), np.full(10, 3.0)], (20, 1)) * size
                if bright is not None:
                    values = values[:8, ::3].copy()
                    values[0, 0] = bright
                composite = self.open([self.window.add_stack_to_experiment(ImageStack(values[None], name="Fe"))])
                composite.set_mode("classes")
                composite.refresh()
                level = otsu_threshold(values)
                np.testing.assert_allclose(composite.threshold(0), level, rtol=1e-12)
                self.assertEqual(np.count_nonzero(composite.class_codes()), np.count_nonzero(values >= level))

    def test_a_map_that_is_removed_leaves_the_composite(self) -> None:
        # It stayed in the image while Save class map went on without it: the
        # dataset saved was another than the one shown (2026-12-13).
        composite = self.open()
        composite.set_mode("classes")
        composite.refresh()
        with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([self.ids[2]])
        self.assertEqual(composite.channel_names(), ["Fe", "Co", ""])
        self.assertNotIn("Ni", composite.lbl_status.text())
        np.testing.assert_array_equal(composite._codes, composite.class_codes())
        self.assertEqual(int(composite._codes.max()), 3)  # no class with Ni

    def test_another_experiment_empties_the_composite(self) -> None:
        # Save class map ended in an error nobody caught.
        composite = self.open()
        with mock.patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
            self.window.create_new_experiment()
        self.assertIsNone(composite.composite_rgb())
        self.assertFalse(composite.btn_save_classes.isEnabled())
        self.assertIsNone(composite.save_class_map())

    def test_the_composite_follows_names_and_console_changes(self) -> None:
        composite = self.open()
        self.window.experiment.rename_item(self.ids[0], "Iron")
        self.window._refresh_browser()
        self.assertIn("Iron", composite.lbl_status.text())
        composite.set_mode("rgb")
        composite.set_levels(1, 0.0, 100.0)
        composite.refresh()
        before = composite.composite_rgb().copy()
        item = self.window.experiment.get(self.ids[1])
        item.stack.data[...] *= 2  # in place, as the console does
        self.window._on_script_dataset_changed(item)
        self.assertTrue(self._wait_until(lambda: not np.array_equal(composite.composite_rgb(), before)))

    def test_revert_draws_the_composite_of_the_saved_maps(self) -> None:
        # Revert reloads the same ids and names: the composite went on
        # showing (and exporting) the values from before it.
        composite = self.open()
        composite.set_mode("rgb")
        for index in range(3):
            composite.set_levels(index, 0.0, 100.0)
        composite.refresh()
        at_save = composite.composite_rgb().copy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revert.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            item = self.window.experiment.get(self.ids[1])
            item.stack.data[...] *= 2  # in place, as the console does
            self.window._on_script_dataset_changed(item)
            self.assertTrue(self._wait_until(
                lambda: not np.array_equal(composite.composite_rgb(), at_save)
            ))
            self.assertTrue(self.window.open_experiment_file(
                path, confirm_unsaved=False, remember=False
            ))
        self.assertEqual(composite.channel_ids(), self.ids)
        self.assertTrue(self._wait_until(
            lambda: np.array_equal(composite.composite_rgb(), at_save), timeout=1.0
        ))

    def test_revert_with_the_composite_closed(self) -> None:
        composite = self.open()
        composite.set_mode("classes")
        composite.refresh()
        levels, threshold, codes = composite.levels(0), composite.threshold(0), composite._codes.copy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revert.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            item = self.window.experiment.get(self.ids[0])
            item.stack.data[...] *= 1000  # in place, as the console does
            self.window._on_script_dataset_changed(item)
            self.assertGreater(composite.threshold(0), 1000.0)
            composite.close()
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False, remember=False))
        self.window.show_rgb_composite([])
        self.assertTrue(self._wait_until(lambda: not composite._timer.isActive()))
        self.assertEqual((composite.levels(0), composite.threshold(0)), (levels, threshold))
        np.testing.assert_array_equal(composite._codes, codes)

    def test_composite_of_three_maps(self) -> None:
        composite = self.open()
        self.assertEqual(composite.channel_names(), ["Fe", "Co", "Ni"])
        composite.set_mode("rgb")
        composite.set_palette("rgb")
        for index, (low, high) in enumerate(((10, 100), (5, 50), (0, 80))):
            composite.set_levels(index, low, high)
        composite.refresh()
        rgb = composite.composite_rgb()
        self.assertEqual(rgb.shape, (20, 30, 3))
        self.assertEqual(rgb[0, 0].tolist(), [255, 255, 0])  # Fe + Co
        self.assertEqual(rgb[0, 12].tolist(), [255, 255, 255])  # all three
        self.assertEqual(rgb[15, 25].tolist(), [0, 0, 0])  # none
        self.assertEqual(rgb[15, 17].tolist(), [0, 0, 255])  # Ni only
        self.assertIn("30 × 20 px", composite.lbl_status.text())

    def test_composite_follows_a_map_that_changes(self) -> None:
        composite = self.open()
        composite.set_mode("rgb")
        composite.set_palette("rgb")
        for index, (low, high) in enumerate(((10, 100), (5, 50), (0, 80))):
            composite.set_levels(index, low, high)
        composite.refresh()
        self.assertEqual(composite.composite_rgb()[15, 5].tolist(), [255, 0, 0])
        # Fe processed in place: its left half is now low.
        item = self.window.experiment.get(self.ids[0])
        stack = item.stack
        self.window.experiment.update_stack(
            item.item_id,
            ImageStack(np.full_like(stack.data, 10.0), name="Fe"),
            update_name=False,
        )
        self.window._refresh_views_of_item(item)
        self.window._refresh_browser(select_id=item.item_id)
        self.assertTrue(composite._timer.isActive())
        composite.refresh()  # as the timer would
        self.assertEqual(composite.composite_rgb()[15, 5].tolist(), [0, 0, 0])
        # Other datasets changing leave it alone.
        composite._timer.stop()
        other = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 5, 5), dtype=np.float32), name="other")
        )
        other_item = self.window.experiment.get(other)
        self.window._refresh_browser()
        self.window.experiment.update_stack(
            other, ImageStack(np.zeros((1, 5, 5), dtype=np.float32), name="other"),
            update_name=False,
        )
        self.window._refresh_views_of_item(other_item)
        self.window._refresh_browser()
        self.assertFalse(composite._timer.isActive())

    def test_otsu_follows_a_map_that_changes(self) -> None:
        # Divided by 1000, Fe kept the threshold of before: no pixel had it.
        composite = self.open()
        composite.set_mode("classes")
        composite.set_threshold(1, 20.0)  # typed: stays
        codes = composite.class_codes()
        item = self.window.experiment.get(self.ids[0])
        self.window.display_experiment_item(self.ids[0])
        result = ImageStack(item.stack.data / 1000.0, name="Fe")
        self.window._replace_active_processed_stack(
            item, self.window.stack_display_windows[self.ids[0]], result
        )
        self.assertEqual(composite.rows[0].method.currentData(), "otsu")
        self.assertTrue(0.01 < composite.threshold(0) < 0.1)  # between its two values
        self.assertEqual(composite.threshold(1), 20.0)
        np.testing.assert_array_equal(composite.class_codes(), codes)

    def test_a_closed_composite_follows_its_maps(self) -> None:
        # Opened again with no map selected, it had the levels and Otsu's
        # threshold of the values before: a class was lost (2026-12-28).
        composite = self.open()
        composite.set_mode("classes")
        composite.set_levels(1, 0.0, 60.0)  # typed: stays
        codes = composite.class_codes()
        low, high = composite.levels(0)
        composite.close()
        item = self.window.experiment.get(self.ids[0])
        self.window.display_experiment_item(self.ids[0])
        self.window._replace_active_processed_stack(
            item, self.window.stack_display_windows[self.ids[0]],
            ImageStack(item.stack.data * 1000.0, name="Fe"),
        )
        self.window.show_rgb_composite([])
        self.assertTrue(composite.isVisible())
        composite.refresh()
        np.testing.assert_allclose(composite.levels(0), (1000.0 * low, 1000.0 * high), rtol=1e-4)
        self.assertTrue(1e4 < composite.threshold(0) < 1e5)  # between its two values
        self.assertEqual(composite.levels(1), (0.0, 60.0))
        np.testing.assert_array_equal(composite.class_codes(), codes)

    def test_a_map_that_was_emptied_is_no_map(self) -> None:
        # Emptied in the console while the window was closed: the next change
        # of another map ended in an error (2026-12-28).
        composite = self.open()
        composite.set_mode("classes")
        composite.close()
        for item_id, stack in (
            (self.ids[0], ImageStack(np.zeros((0, 20, 30)), name="Fe")),
            (self.ids[1], ImageStack(self.maps["Co"][None] * 10.0, name="Co")),
        ):
            self.window.experiment.update_stack(item_id, stack, update_name=False)
            self.window._refresh_views_of_item(self.window.experiment.get(item_id))
            composite.refresh()  # as the timer would
        self.window.show_rgb_composite([])
        self.assertEqual(composite.channel_names(), ["", "Co", "Ni"])
        self.assertTrue(50.0 < composite.threshold(1) < 500.0)

    def test_overlap_classes_table_and_area(self) -> None:
        composite = self.open()
        composite.set_mode("classes")
        for index in range(3):
            self.assertEqual(composite.rows[index].method.currentData(), "otsu")
        composite.refresh()
        codes = composite.class_codes()
        self.assertEqual(int(codes[0, 0]), 3)  # Fe + Co
        self.assertEqual(int(codes[0, 12]), 7)
        self.assertEqual(int(codes[15, 25]), 0)
        counts = class_counts(codes)
        self.assertEqual(int(counts.sum()), 600)
        self.assertEqual(int(counts[7]), 50)  # x 10–14, y 0–9
        self.assertEqual(composite.table.item(7, 1).text(), "50 (8.3 %)")
        # Pixels of 0.1 µm × 0.1 µm.
        self.assertEqual(composite.table.item(7, 2).text(), "0.5 µm²")
        self.assertEqual(composite.table.item(7, 0).text(), "Fe + Co + Ni")

    def test_a_map_stored_from_high_to_low_y_lies_on_the_others(self) -> None:
        # The same Co, its rows the other way round: it was laid on mirrored.
        turned = ImageStack(self.maps["Co"][None, ::-1], name="Co turned").with_linear_axis_ranges(
            x_range=(0.0, 2.9), y_range=(1.9, 0.0), axis_units={"x": "µm", "y": "µm"}
        )
        turned_id = self.window.add_stack_to_experiment(turned)
        composite = self.open([self.ids[0], turned_id])
        composite.set_mode("classes")
        codes = composite.class_codes()
        self.assertEqual(int(codes[0, 0]), 3)  # Fe + Co at low y
        self.assertEqual(int(codes[19, 0]), 1)  # Fe alone at high y
        saved = composite.save_composite()
        np.testing.assert_array_equal(saved.stack.data[1], self.maps["Co"])
        # It comes first: all in its rows, whose axes the image has.
        composite = self.open([turned_id, self.ids[0]])
        codes = composite.class_codes()
        self.assertEqual((int(codes[19, 0]), int(codes[0, 0])), (3, 2))

    def test_manual_and_low_level_thresholds(self) -> None:
        composite = self.open()
        composite.set_mode("classes")
        composite.set_threshold(0, 200.0)  # Fe nowhere present
        self.assertTrue(composite.rows[0].threshold.isEnabled())
        self.assertFalse(composite.rows[0].threshold.isReadOnly())
        composite.refresh()
        self.assertFalse(np.any(composite.class_codes() & 1))
        row = composite.rows[1]
        row.method.setCurrentIndex(row.method.findData("low"))
        self.assertTrue(row.threshold.isReadOnly())
        row.low.setValue(40.0)
        self.assertEqual(composite.threshold(1), 40.0)

    def test_maps_of_tiny_numbers(self) -> None:
        # Drain currents of 1e-10 A: levels and thresholds were 0, all present.
        ids = [
            self.window.add_stack_to_experiment(ImageStack(data[None] * 1e-12, name=f"{name} in A"))
            for name, data in self.maps.items()
        ]
        composite = self.open(self.ids)
        composite.set_mode("rgb")
        composite.refresh()
        picture = composite.composite_rgb().copy()
        composite.set_mode("classes")
        codes = composite.class_codes()
        composite.set_channels(ids)
        np.testing.assert_array_equal(composite.class_codes(), codes)
        np.testing.assert_allclose(composite.levels(0), (1e-11, 1e-10), rtol=1e-5)
        composite.set_mode("rgb")
        composite.refresh()
        difference = composite.composite_rgb().astype(int) - picture
        self.assertLessEqual(np.abs(difference).max(), 1)

    def test_a_typed_threshold_outlasts_the_layers(self) -> None:
        fe = self.maps["Fe"] * 1e-12
        stack = ImageStack(np.stack([fe, np.ones_like(fe), 1e14 * fe]), name="layers")
        composite = self.open([self.window.add_stack_to_experiment(stack)])
        composite.set_mode("classes")
        composite.rows[0].layer.setValue(0)
        composite.set_threshold(0, 4.5e-11)
        for layer in (1, 2, 0):
            composite.rows[0].layer.setValue(layer)
            self.assertEqual(composite.threshold(0), 4.5e-11)
        np.testing.assert_array_equal(composite.class_codes() & 1, fe > 4.5e-11)

    def test_two_maps_hide_the_classes_of_the_third(self) -> None:
        composite = self.open(self.ids[:2])
        composite.set_mode("classes")
        composite.refresh()
        hidden = [composite.table.isRowHidden(code) for code in range(8)]
        self.assertEqual(hidden, [False, False, False, False, True, True, True, True])

    def test_maps_of_different_size(self) -> None:
        other = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 5), np.float32), name="small")
        )
        composite = self.open([self.ids[0], other])
        self.assertIn("differ in size", composite.lbl_error.text())
        self.assertIsNone(composite.composite_rgb())
        self.assertFalse(composite.btn_save_composite.isEnabled())

    def test_maps_of_one_name_and_different_size(self) -> None:
        folder = self.window.experiment.create_folder("sample B")
        small = ImageStack(np.zeros((1, 5, 5), np.float32), name="Fe")
        item = self.window.experiment.add_stack(small, parent_id=folder.folder_id)
        self.assertEqual(item.name, "Fe")  # the same name, another folder
        composite = self.open([self.ids[0], item.item_id])
        self.assertIn("differ in size", composite.lbl_error.text())
        self.assertIsNone(composite.composite_rgb())

    def test_the_layers_of_a_saved_composite_keep_their_names(self) -> None:
        # Save layer of Ni was called Fe, and after Flip Stack Fe was Ni.
        composite = self.open()
        saved = composite.save_composite()
        self.window.display_experiment_item(saved.item_id)
        display = self.window.stack_display_windows[saved.item_id]
        self.window._set_active_window(saved.item_id, display)
        display.set_frame(2)
        known = {item.item_id for item in self.window.experiment.items()}
        self.window.save_active_layer()
        layer = next(item for item in self.window.experiment.items() if item.item_id not in known)
        np.testing.assert_array_equal(layer.stack.data[0], self.maps["Ni"])
        self.open([layer.item_id, self.ids[0]])
        self.assertEqual(composite.channel_names(), ["Ni", "Fe", ""])
        self.window._set_active_window(saved.item_id, display)
        self.window.flip_active_stack()
        self.open([saved.item_id])
        self.assertEqual(composite.channel_names(), ["Ni", "Co", "Fe"])
        for channel, name in zip(composite._channels(), ("Ni", "Co", "Fe")):
            np.testing.assert_array_equal(channel[2], self.maps[name])

    def test_save_composite_class_map_and_mask(self) -> None:
        composite = self.open()
        composite.set_mode("classes")
        composite.refresh()
        saved = composite.save_composite()
        self.assertEqual(saved.name, "Fe_Co_Ni_rgb")
        self.assertEqual(saved.stack.n_images, 3)
        np.testing.assert_allclose(saved.stack.data[2], self.maps["Ni"])
        record = saved.stack.data_array.attrs[COMPOSITE_METADATA_KEY]
        self.assertEqual([c["name"] for c in record["channels"]], ["Fe", "Co", "Ni"])
        self.assertEqual(record["mode"], "classes")

        class_map = composite.save_class_map()
        self.assertEqual(class_map.name, "Fe_Co_Ni_classes")
        self.assertEqual(float(class_map.stack.data[0, 0, 12]), 7.0)
        record = class_map.stack.data_array.attrs[CLASS_METADATA_KEY]
        self.assertEqual(record["names"][7], "Fe + Co + Ni")
        self.assertEqual(record["colors"], list(CLASS_COLORS))

        mask = composite.save_class_mask(7)
        self.assertEqual(mask.name, "Fe_Co_Ni_mask_Fe+Co+Ni")
        self.assertEqual(int(np.nansum(mask.stack.data)), 50)

        # The class map shows in the class colors, its levels locked.
        self.window.display_experiment_item(class_map.item_id)
        display = self.window.stack_display_windows[class_map.item_id]
        self.app.processEvents()
        self.assertTrue(display.chk_lock_levels.isChecked())
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (-0.5, 7.5))
        lut = display.viewer.hist.gradient.colorMap().map(
            np.array([(4 + 0.5) / 8]), mode="byte"
        )
        self.assertEqual(list(lut[0][:3]), _hex(CLASS_COLORS[4]))

    def test_reopen_a_saved_composite(self) -> None:
        composite = self.open()
        composite.set_mode("rgb")
        composite.set_palette("cvd")
        composite.set_levels(1, 0.0, 70.0)
        composite.rows[2].gamma.setValue(1.5)
        composite.refresh()
        saved = composite.save_composite()
        composite.set_channels([])
        composite.set_palette("rgb")
        self.window.show_rgb_composite([saved.item_id])
        self.assertEqual(composite.channel_ids(), self.ids)
        self.assertEqual(composite.palette, "cvd")
        self.assertEqual(composite.levels(1), (0.0, 70.0))
        self.assertAlmostEqual(composite.rows[2].gamma.value(), 1.5)

        # The maps are gone: the composite holds them as its layers.
        for item_id in self.ids:
            self.window.experiment.remove(item_id)
        composite.set_channels([])
        self.window.show_rgb_composite([saved.item_id])
        self.assertEqual(composite.channel_ids(), [saved.item_id] * 3)
        self.assertEqual(composite.channel_layers(), [0, 1, 2])
        self.assertEqual(composite.channel_names(), ["Fe", "Co", "Ni"])
        self.assertEqual(composite.levels(1), (0.0, 70.0))

    def test_a_composite_whose_maps_are_gone_keeps_its_classes(self) -> None:
        # It held them in single precision, where 0.7 is below a threshold of
        # 0.7: the pixels on the threshold changed their class.
        steps = np.arange(20 * 30).reshape(1, 20, 30)
        maps = {"A": (steps % 11) / 10.0, "B": (steps // 7 % 11) / 10.0}
        ids = [self.window.add_stack_to_experiment(ImageStack(one, name=name)) for name, one in maps.items()]
        composite = self.open(ids)
        composite.set_mode("classes")
        for index in (0, 1):
            composite.set_threshold(index, 0.7)
        composite.refresh()
        codes = composite.class_codes().copy()
        np.testing.assert_array_equal(codes, (maps["A"][0] >= 0.7) + 2 * (maps["B"][0] >= 0.7))
        saved = composite.save_composite()
        for item_id in ids:
            self.window.experiment.remove(item_id)
        composite = self.open([saved.item_id])
        np.testing.assert_array_equal(composite.class_codes(), codes)

    def test_record_survives_a_project_file(self) -> None:
        composite = self.open()
        composite.refresh()
        saved = composite.save_composite()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "composite.h5"
            save_experiment_hdf5(self.window.experiment, path)
            restored = load_experiment_hdf5(path)
        attrs = restored.get(saved.item_id).stack.data_array.attrs
        record = attrs[COMPOSITE_METADATA_KEY]
        self.assertIsInstance(record, dict)
        self.assertEqual(record["channels"][0]["name"], "Fe")

    def test_one_stack_of_three_maps(self) -> None:
        data = np.stack(list(self.maps.values())).astype(np.float32)
        stack_id = self.window.add_stack_to_experiment(ImageStack(data, name="maps"))
        composite = self.open([stack_id])
        self.assertEqual(composite.channel_ids(), [stack_id] * 3)
        self.assertEqual(composite.channel_layers(), [0, 1, 2])
        self.assertTrue(composite.rows[0].layer.isVisibleTo(composite))
        self.assertIn("maps (layer 2)", composite.lbl_status.text())
        # The layers keep apart in the legend, the classes and the masks;
        # the record keeps the dataset's name (a map is found by it).
        self.assertEqual(
            composite.channel_names(), ["maps layer 0", "maps layer 1", "maps layer 2"]
        )
        self.assertEqual(
            class_names(composite.channel_names())[3], "maps layer 0 + maps layer 1"
        )
        record = composite.settings_record()
        self.assertEqual([entry["name"] for entry in record["channels"]], ["maps"] * 3)
        # Reopened by its own layers (the stack gone), it still tells them
        # apart; so does a composite saved before the shown names were kept.
        saved = composite.save_composite()
        self.window.experiment.remove(stack_id)
        composite.set_channels(["", "", ""])
        composite.load_composite(saved)
        self.assertEqual(composite.channel_ids(), [saved.item_id] * 3)
        names = ["maps layer 0", "maps layer 1", "maps layer 2"]
        self.assertEqual(composite.channel_names(), names)
        for entry in saved.stack.data_array.attrs[COMPOSITE_METADATA_KEY]["channels"]:
            entry.pop("shown")
        self.assertEqual(composite.channel_names(), names)

    def test_layers_of_one_energy_go_by_their_numbers(self) -> None:
        data = np.stack(list(self.maps.values())).astype(np.float32)
        stack = ImageStack(data, name="scan")
        stack.data_array.coords["z"] = ("z", np.array([707.5, 707.5, 720.0]))
        stack.data_array.coords["z"].attrs.update(units="eV")
        stack_id = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(stack.data_array, name="scan")
        )
        composite = self.open([stack_id])
        self.assertEqual(
            composite.channel_names(), ["scan layer 0", "scan layer 1", "scan 720 eV"]
        )

    def test_the_mask_menu_offers_only_classes_that_can_occur(self) -> None:
        composite = self.open(self.ids[:2])
        composite.set_mode("classes")
        composite.refresh()
        composite._fill_mask_menu()
        self.assertEqual(
            [action.text() for action in composite._mask_menu.actions()],
            ["none", "Fe", "Co", "Fe + Co"],
        )
        with mock.patch.object(composite, "channel_names", return_value=["Fe&Ni", "Co", ""]):
            composite._fill_mask_menu()
        self.assertEqual(composite._mask_menu.actions()[1].text(), "Fe&&Ni")  # shown as Fe&Ni

    def test_long_names_never_resize_the_window(self) -> None:
        long = "a_rather_long_dataset_name_from_the_beamline_scan_0042_" * 3
        ids = [
            self.window.add_stack_to_experiment(
                ImageStack(data[None].astype(np.float32), name=long + name)
            )
            for name, data in self.maps.items()
        ]
        composite = self.open()
        composite.set_mode("classes")
        composite.show()
        composite.refresh()
        self.app.processEvents()
        size = composite.size()
        composite.set_channels(ids, [0, 0, 0])
        composite.refresh()
        self.app.processEvents()
        self.assertEqual(composite.size(), size)
        self.assertIn(long, composite.lbl_status.toolTip())

    def test_the_levels_follow_the_map_unless_they_were_typed(self) -> None:
        """A map centred about zero was black all over."""
        rng = np.random.default_rng(3)
        values = rng.normal(1000.0, 50.0, (3, 20, 30)).astype(np.float32)
        values[:, 4, 4] = 2000.0  # centred, this one lies between the old levels
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="raw"))
        composite = self.open([item_id, self.ids[0]])
        composite.set_levels(1, 20.0, 60.0)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.centre_active_histogram()
        image = self.window.experiment.get(item_id).stack.data[composite.channel_layers()[0]]
        self.assertLess(np.median(image), 500.0)
        np.testing.assert_allclose(composite.levels(0), auto_levels(image), rtol=1e-4)
        self.assertEqual(composite.levels(1), (20.0, 60.0))  # this map stayed as it was
        # Typed, they stay, until Auto levels.
        for type_them in (lambda: composite.set_levels(0, -20.0, 30.0), lambda: composite.rows[0].high.setValue(25.0)):
            type_them()
            typed = composite.levels(0)
            image = image * 0.5
            self.window.experiment.update_stack(item_id, ImageStack(image[None], name="raw"))
            self.window._on_datasets_changed([item_id])
            self.assertEqual(composite.levels(0), typed)
            composite.auto_levels()
            self.window.experiment.update_stack(item_id, ImageStack(image[None] + 7.0, name="raw"))
            self.window._on_datasets_changed([item_id])
            np.testing.assert_allclose(composite.levels(0), auto_levels(image + 7.0), rtol=1e-3)

    def test_4d_datasets_are_not_offered(self) -> None:
        hyper = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 20, 30), np.float32), name="hyper")
        )
        self.assertTrue(self.window.experiment.get(hyper).is_4d)
        composite = self.open()
        self.assertNotIn(hyper, [item.item_id for item in composite._candidates()])

    def test_data_browser_entry(self) -> None:
        workspace = self.window.workspace
        received = []
        workspace.rgb_composite_requested.connect(received.append)
        selection = list(self.ids)
        workspace.selected_item_ids = lambda: list(selection)
        self.assertEqual(workspace._rgb_composite_item_ids(), self.ids)
        workspace._emit_rgb_composite_selected()
        self.assertEqual(received, [self.ids])
        fourth = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 20, 30), np.float32), name="fourth")
        )
        selection.append(fourth)
        self.assertEqual(workspace._rgb_composite_item_ids(), [])
        selection[:] = [self.ids[0]]
        self.assertEqual(workspace._rgb_composite_item_ids(), [self.ids[0]])


if __name__ == "__main__":
    unittest.main()
