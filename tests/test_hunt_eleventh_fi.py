"""Eleventh hunt, FI: one experiment from the first file to the figures, over
several days: saved, opened, copied, imported, drawn and exported."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def stack_of(images, name: str, z, *, unit: str = "eV", pixel: float = 0.1, t=None) -> ImageStack:
    """Images on x and y in µm, their layers at ``z``."""
    images = np.asarray(images, dtype=float)
    stack = ImageStack(images, name=name)
    coords = stack.data_array.coords
    for axis, values in (("x", pixel * np.arange(images.shape[-1])), ("y", pixel * np.arange(images.shape[-2])), ("z", z), ("t", t)):
        if values is None:
            continue
        attrs = dict(coords[axis].attrs)
        stack.data_array = stack.data_array.assign_coords({axis: np.asarray(values, dtype=float)})
        coords = stack.data_array.coords
        coords[axis].attrs.update(attrs)
    coords["x"].attrs["units"] = coords["y"].attrs["units"] = "µm"
    coords["z"].attrs.update(units=unit, long_name="energy")
    if t is not None:
        coords["t"].attrs.update(units="mT", long_name="field")
    return stack


def numbered(layers: int, *, rows: int = 6, columns: int = 8) -> np.ndarray:
    """Images whose pixels hold the number of their layer."""
    return np.arange(layers, dtype=float)[:, None, None] * np.ones((rows, columns))


class SavedGraphTests(MainWindowTestCase):
    """A saved graph opens as it was saved, also when the dataset has other
    layers by now."""

    def open_stack(self, stack: ImageStack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        return item_id, self.window.stack_display_windows[item_id]

    def save_graph(self, window, name: str) -> dict:
        with patch("pyathina.saved_graphs.ask_graph_name", return_value=name):
            return self.window.save_graph(window)

    def shown(self, window) -> tuple[int, float, float]:
        """Its layer, that layer's z value and the number in its pixels."""
        layer = window.current_index
        return layer, float(window.stack.z_coords[layer]), float(window.viewer.current_image[0, 0])

    def recreate(self, name: str, choice=None):
        with patch("pyathina.saved_graphs.ask_drawing_choice", return_value=choice) as asked:
            window = self.window.recreate_saved_graph(name)
        self.app.processEvents()
        return window, asked.called

    def test_a_graph_finds_its_layer_after_others_were_removed(self) -> None:
        # Saved at 703 eV; with the first three images removed it showed the
        # one at 704.5 eV, and the mark of 703 eV on it.
        item_id, window = self.open_stack(stack_of(numbered(10), "a", 700 + 0.5 * np.arange(10)))
        window.set_frame(6)
        window.viewer.drawing_layer.add_record(
            {"kind": "distance", "points": [[0.1, 0.1], [0.4, 0.3]], "layer": 6, "label": "D"}
        )
        self.save_graph(window, "Fig 1")
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-2", True)):
            self.window._set_active_window(item_id, window)
            self.window.remove_active_images()
        window.close()
        again, asked = self.recreate("Fig 1")
        self.assertFalse(asked)  # the drawing is the dataset's, on its layer
        self.assertEqual(self.shown(again), (3, 703.0, 6.0))
        self.assertEqual([record["layer"] for record in again.drawing_records()], [3])
        # Its own layer removed too: the nearest, and a word about it.
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("3-3", True)):
            self.window._set_active_window(item_id, again)
            self.window.remove_active_images()
        again.close()
        again, _asked = self.recreate("Fig 1", "keep")
        self.assertEqual(again.current_index, 2)
        self.assertIn("no longer in a", self.window.statusBar().currentMessage())

    def test_a_graph_finds_its_layer_in_a_stack_turned_round(self) -> None:
        item_id, window = self.open_stack(stack_of(numbered(10), "a", 700 + 0.5 * np.arange(10)))
        window.set_frame(2)
        self.save_graph(window, "Fig 1")
        self.window._set_active_window(item_id, window)
        self.window.flip_active_stack()
        window.close()
        again, _asked = self.recreate("Fig 1")
        self.assertEqual(self.shown(again), (7, 701.0, 2.0))

    def test_a_graph_keeps_its_layer_number_when_the_energies_are_calibrated(self) -> None:
        item_id, window = self.open_stack(stack_of(numbered(10), "a", 700 + 0.5 * np.arange(10)))
        window.set_frame(6)
        self.save_graph(window, "Fig 1")
        window.close()
        # Two steps up: the old 703 eV is now the value of another image.
        moved = stack_of(numbered(10), "a", 701 + 0.5 * np.arange(10))
        self.window.experiment.update_stack(item_id, moved)
        again, _asked = self.recreate("Fig 1")
        self.assertEqual(self.shown(again), (6, 704.0, 6.0))
        again.close()
        # A graph of an earlier athina does not know its energies.
        record = self.window.experiment.metadata["pyathina_saved_graphs"][0]
        record.pop("layers")
        self.window.experiment.update_stack(item_id, stack_of(numbered(10)[3:], "a", 701.5 + 0.5 * np.arange(7)))
        again, _asked = self.recreate("Fig 1")
        self.assertEqual(again.current_index, 6)

    def test_a_graph_of_4d_data_finds_its_chunk(self) -> None:
        fields = [-50.0, 0.0, 50.0, 100.0]
        images = np.stack([numbered(3) + 100 * k for k in range(4)])
        item_id, window = self.open_stack(stack_of(images, "loop", [706, 708, 710], t=fields))
        self.window.set_item_chunk(item_id, 2)
        self.app.processEvents()
        window.set_frame(1)
        self.save_graph(window, "Fig 2")
        window.close()
        self.window.experiment.update_stack(
            item_id, stack_of(images[1:], "loop", [706, 708, 710], t=fields[1:])
        )
        again, _asked = self.recreate("Fig 2")
        self.assertEqual(self.window.experiment.get(item_id).current_chunk, 1)
        self.assertEqual(self.shown(again), (1, 708.0, 201.0))


if __name__ == "__main__":
    unittest.main()
