"""What was picked or typed for a layer or a curve stays with it when others
are removed, turned round or put in its place: Linear drift, the drift
reference, the STXM boxes, Stitch Images, the RGB composite, Overlay, and the
names typed in a legend."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.layer_places import LayersSeen
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase

ENERGIES = [700.0, 705.0, 707.0, 709.0, 712.0, 720.0]


def energy_stack(data, name: str, energies=ENERGIES) -> ImageStack:
    array = ImageStack(np.asarray(data, dtype=float), name=name).data_array
    if energies is not None:
        array = array.assign_coords(z=("z", np.array(energies), {"long_name": "Energy", "units": "eV"}))
    return ImageStack.from_xarray(array, name=name)


class LayersSeenTest(unittest.TestCase):
    """One look, then another one at the stack as it is by then."""

    def followed(self, energies, now, numbers=(3,), change=lambda data: data):
        data = np.random.default_rng(1).random((6, 8, 8))
        item = SimpleNamespace(item_id="one", name="Fe", is_4d=False, stack=energy_stack(data, "Fe", energies))
        seen = LayersSeen()
        self.assertEqual(seen.follow(item, numbers), [(number, True) for number in numbers])
        item.stack = energy_stack(
            change(data[now]), "Fe", None if energies is None else np.asarray(energies)[now]
        )
        return seen.follow(item, numbers)

    def test_layers_without_energies_are_told_by_their_values(self) -> None:
        self.assertEqual(self.followed(None, [1, 2, 3, 4, 5]), [(2, True)])
        self.assertEqual(self.followed(None, [5, 4, 3, 2, 1, 0], (1, 3)), [(4, True), (2, True)])

    def test_layers_with_other_values_are_told_by_their_energies(self) -> None:
        self.assertEqual(self.followed(ENERGIES, [1, 2, 3, 4, 5], change=lambda data: 2 * data + 1), [(2, True)])

    def test_a_layer_that_is_gone_is_said(self) -> None:
        self.assertEqual(self.followed(ENERGIES, [0, 1, 2, 4, 5]), [(2, False)])  # 707 eV is the nearest
        self.assertEqual(self.followed(None, [2, 3, 4, 5], (1, 3)), [(0, False), (1, True)])

    def test_the_same_layers_with_other_values_keep_their_numbers(self) -> None:
        self.assertEqual(self.followed(None, [0, 1, 2, 3, 4, 5], change=lambda data: data[::1] ** 2), [(3, True)])


class PickedLayersFollowTest(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def shown(self, data, name: str = "Fe_scan"):
        item = self.window.experiment.add_stack(energy_stack(data, name), name=name)
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        return item, self.window._active_stack_display_window

    def bring(self, item) -> None:
        self.window.display_experiment_item(item.item_id)
        QApplication.processEvents()

    def remove(self, layers: str) -> None:
        with patch("pyathina.app_stack_editing.QInputDialog.getText", return_value=(layers, True)):
            self.window.remove_active_images()
        QApplication.processEvents()

    # ------------------------------------------------------------ Linear drift
    def drifting(self):
        """A spot that goes two pixels to the right with each layer."""
        y, x = np.mgrid[:32, :40]
        data = [np.exp(-((x - 10 - 2 * layer) ** 2 + (y - 16) ** 2) / 8) for layer in range(6)]
        item, display = self.shown(data)
        self.window.set_manual_drift_enabled(True)
        return item, display

    def mark(self, display, layer: int, x: float) -> None:
        display.set_frame(layer)
        display.viewer.set_crosshair_position(x, 16.0)
        self.window.linear_manual_drift()

    def spots(self, item) -> list[int]:
        return [int(np.nanargmax(image[16])) for image in item.stack.data]

    def test_linear_drift_with_a_layer_removed_after_its_start(self) -> None:
        item, display = self.drifting()
        self.mark(display, 2, 14.0)
        self.remove("0-0")
        self.mark(display, 4, 20.0)
        self.assertEqual(self.spots(item), [12, 14, 14, 14, 14])

    def test_linear_drift_with_the_stack_turned_after_its_start(self) -> None:
        item, display = self.drifting()
        self.mark(display, 1, 12.0)  # 705 eV
        self.window.flip_active_stack()
        self.mark(display, 0, 20.0)  # 720 eV
        self.assertEqual(self.spots(item), [12, 12, 12, 12, 12, 10])

    def test_the_start_of_linear_drift_goes_with_its_layer(self) -> None:
        item, display = self.drifting()
        self.mark(display, 2, 14.0)
        with patch.object(self.window, "notify") as said:
            self.remove("2-2")
        self.assertIsNone(self.window._manual_drift_state(item.item_id)["linear_start"])
        self.assertIn("start of Linear drift is gone", said.call_args.args[0])

    def test_the_typed_reference_of_drift_correction(self) -> None:
        self.shown(np.random.default_rng(2).random((6, 16, 16)))
        self.window.processing.spin_reference.setValue(3)
        self.remove("0-0")
        self.assertEqual(self.window.processing.spin_reference.value(), 2)

    # -------------------------------------------------------------------- STXM
    def test_the_element_map_after_a_layer_was_removed_and_the_stack_turned(self) -> None:
        data = np.full((6, 16, 16), 0.2) + np.arange(6)[:, None, None] * 0.01
        data[3, :, 8:] += 1.0  # the element, at 709 eV
        item, _display = self.shown(data)
        panel = self.window.processing
        panel.spin_stxm_pre.setValue(1)
        panel.spin_stxm_on.setValue(3)
        self.remove("0-0")
        self.assertEqual(panel.stxm_layers()[:2], (0, 2))
        panel.cmb_stxm_map_from.setCurrentIndex(panel.cmb_stxm_map_from.findData("od"))
        panel.btn_stxm_map.click()
        made = np.asarray(self.window.experiment.items()[-1].stack.data)[0, 8]
        np.testing.assert_allclose(made[[2, 12]], [0.02, 1.02], atol=1e-6)
        self.bring(item)
        self.window.flip_active_stack()
        self.assertEqual(panel.stxm_layers()[:2], (4, 2))
        self.remove("2-2")
        self.assertIn("The layer picked for On-edge is gone", panel.lbl_stxm_target.text())
        panel.spin_stxm_on.setValue(0)
        self.window._sync_processing_target()
        self.assertNotIn("is gone", panel.lbl_stxm_target.text())
        # Nobody picked a layer: the first and the last are the new ones.
        self.shown(data, "other")
        self.remove("0-0")
        self.remove("4-4")
        self.assertEqual(panel.stxm_layers()[:2], (0, 3))
        self.assertNotIn("is gone", panel.lbl_stxm_target.text())

    # ------------------------------------------------------------------ Stitch
    def pieces(self):
        whole = np.random.default_rng(3).random((64, 112)) + 5.0
        items = [
            self.shown([whole[:, at:at + 64] * (1 + layer) for layer in range(6)], name)[0]
            for name, at in (("left", 0), ("right", 48))
        ]
        for item in items:
            self.window._stack_displays_for_item(item.item_id)[0].set_frame(3)
        return items

    def stitched(self, items):
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[item.item_id for item in items]):
            self.window.stitch_images()
        return self.window.stitch_images_windows[-1]

    def test_the_pieces_of_a_map_stay_their_images(self) -> None:
        items = self.pieces()
        stitch = self.stitched(items)
        before = [np.array(image) for image in stitch.images]
        stitch.save()
        saved = self.window.experiment.items()[-1]
        self.bring(items[0])
        self.remove("0-0")
        self.assertEqual([source.layer for source in stitch.sources], [2, 3])
        for image, then in zip(stitch.images, before):
            np.testing.assert_array_equal(image, then)
        stitch.close()
        again = self.stitched([saved])  # the map saved before, as it lay
        self.assertEqual([source.layer for source in again.sources], [2, 3])
        self.remove("2-2")
        self.assertIn("no longer there", again._broken)
        again.close()

    # --------------------------------------------------------- RGB and Overlay
    def test_a_channel_of_the_composite_stays_on_its_image(self) -> None:
        data = np.ones((6, 20, 20)) + np.arange(6)[:, None, None] * 0.01
        data[3, :, :5] = 9.0
        data[4, :, 12:] = 9.0
        item, _display = self.shown(data)
        self.window.show_rgb_composite([item.item_id])
        composite = self.window.rgb_composite_window
        composite.set_mode("classes")
        composite.rows[0].layer.setValue(3)
        composite.set_threshold(0, 5.0)
        self.bring(item)
        self.remove("0-0")
        composite.refresh()
        self.assertEqual(composite.channel_layers()[0], 2)
        self.assertEqual(composite.rows[0].threshold.value(), 5.0)
        np.testing.assert_array_equal(np.flatnonzero(composite._codes.any(axis=0)), range(5))
        self.remove("2-2")
        composite.refresh()
        self.assertIn("The layer shown of Fe_scan is gone", composite.lbl_error.text())

    def test_the_overlay_keeps_its_image(self) -> None:
        item, _display = self.shown(np.ones((6, 16, 16)) * np.arange(6)[:, None, None])
        other, _display = self.shown(np.ones((6, 16, 16)), "other")
        with patch.object(self.window, "_overlay_ids", return_value=[other.item_id, item.item_id]):
            self.window.show_overlay()
        overlay = self.window.overlay_windows[-1]
        overlay.rows[1].layer.setValue(3)
        overlay.set_shift(2.0, 1.0)
        self.bring(item)
        self.window.flip_active_stack()
        self.assertEqual((overlay.rows[1].layer.value(), overlay.shift()), (2, (2.0, 1.0)))
        self.assertEqual(float(overlay._shown[1].layer.values.mean()), 3.0)
        self.remove("2-2")
        self.assertIn("is gone", overlay._message[0])
        overlay.close()

    # ------------------------------------------------------------------ legend
    def test_a_name_typed_in_the_legend_goes_with_its_dataset(self) -> None:
        for folder, value in (("run1", 5), ("run2", 9)):
            compared, _display = self.shown(np.ones((6, 16, 16)) * value, "Fe")
            self.window.experiment.move_item(
                compared.item_id, self.window.experiment.create_folder(folder).folder_id
            )
        self.window._refresh_browser()
        displays = [self.shown(np.ones((6, 16, 16)) * value, name) for name, value in (("sampleA", 1), ("sampleB", 2))]

        def z_profile_of(which: int):
            self.bring(displays[which][0])
            display = self.window._active_stack_display_window
            display.viewer.set_roi(4, 4, 8, 8)
            display.show_roi(True)
            self.window.plot_z_profile()
            return self.window.z_profile_window

        def compare(path: str) -> None:
            graph.edit_compare_path.setText(path)
            graph.edit_compare_path.returnPressed.emit()

        def names() -> list[str]:
            return [label.text for _sample, label in graph.graph_look.legend.items]

        graph = z_profile_of(0)
        graph.chk_compare_profile.setChecked(True)
        compare("root/run1/Fe")
        graph.graph_look.names.update({"main": "as grown", f"comparison:{graph._comparison_label}": "before annealing"})
        graph._refresh_profile_legend()
        self.assertEqual(names(), ["as grown", "before annealing"])
        compare("root/run2/Fe")
        self.assertEqual(float(graph._comparison_y[0]), 9.0)
        self.assertEqual(names()[0], "as grown")
        self.assertNotIn("before annealing", names())
        self.assertIs(z_profile_of(1), graph)
        self.assertNotIn("as grown", names())
        z_profile_of(0)
        compare("root/run1/Fe")
        self.assertEqual(names(), ["as grown", "before annealing"])  # they come back with theirs

    def test_a_curve_added_twice_comes_back_twice(self) -> None:
        x = np.arange(20.0)
        first, twice = (
            self.window.experiment.add_profile(
                xr.DataArray(x * slope, dims=("z",), coords={"z": ("z", x, {"units": "eV"})}), name=name, kind="z profile"
            )
            for name, slope in (("up", 1), ("down", 2))
        )
        graph = self.window.display_saved_profile(first)
        for _time in range(2):
            self.window._add_dropped_profiles(graph, [twice.item_id])
        graph._set_dropped_profile_color(0, "#ff0000")
        graph._set_dropped_profile_color(1, "#0000ff")
        graph._set_dropped_profile_visible(0, False)
        graph.graph_look.names.update(zip(graph._added_curve_keys(), ("first copy", "second copy")))

        def look(graph) -> list[tuple]:
            return [
                (graph.profile_curve_style_state(f"dropped:{index}")["color"], bool(entry["visible"]), graph.graph_look.names[key])
                for index, (entry, key) in enumerate(zip(graph._dropped_profiles, graph._added_curve_keys()))
            ]

        before = look(graph)
        self.assertEqual(before, [("#ff0000", False, "first copy"), ("#0000ff", True, "second copy")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.open_experiment_file(path)
            [(_id, graph)] = self.window._all_saved_profile_entries()
            self.assertEqual(look(graph), before)
