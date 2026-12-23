"""Eleventh hunt, what the readers left to decide: each with values worked
out by hand."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.image_operations import average_stack, bin_stack
from pyathina.models import ImageStack
from pyathina.xpsprofile import start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase


def layers(values, name: str) -> ImageStack:
    """A stack of even images, one value each."""
    return ImageStack(np.array(values, dtype=float)[:, None, None] * np.ones((1, 4, 5)), name=name)


class RecordedValuesOfAnAverageTests(unittest.TestCase):
    def test_the_average_has_the_mean_of_what_was_recorded_for_its_layers(self) -> None:
        stack = layers([1, 2, 6], "xps")
        stack.data_array.attrs["Start Voltage"] = {"value": [10.0, 12.0, 17.0], "units": "V"}
        stack.data_array.attrs["Photon Energy"] = {"value": 400.0, "units": "eV"}
        average = average_stack(stack)
        self.assertEqual(average.data[0, 0, 0], 3.0)
        # 13 V, as Binning by 3 says; it was the first layer's 10 V.
        self.assertEqual(start_voltage_from_metadata(average.data_array.attrs, (0, 1)), 13.0)
        binned = bin_stack(stack, (3, 1, 1), source_name="xps")
        self.assertEqual(average.data_array.attrs["Start Voltage"], binned.data_array.attrs["Start Voltage"])
        # One value for the whole stack stays as it is, and so does the source.
        self.assertEqual(average.data_array.attrs["Photon Energy"], {"value": 400.0, "units": "eV"})
        self.assertEqual(stack.data_array.attrs["Start Voltage"]["value"], [10.0, 12.0, 17.0])


class AppendToTwoStacksTests(MainWindowTestCase):
    def test_a_stack_given_images_is_not_what_the_next_one_gets(self) -> None:
        window = self.window
        one, two = (window.add_stack_to_experiment(layers([value] * 3, name)) for value, name in ((1, "one"), (2, "two")))
        dark = window.add_stack_to_experiment(layers([9], "dark"))
        for item_id in (one, two):
            window.display_experiment_item(item_id)
        window._refresh_browser(select_id=dark)
        window._set_active_window(one)
        window.append_selected_images()
        self.assertEqual(window.experiment.get(one).stack.data[:, 0, 0].tolist(), [1, 1, 1, 9])

        window._set_active_window(two)
        with patch.object(QMessageBox, "information") as told:
            window.append_selected_images()
        self.assertIn("Select one or more image datasets", told.call_args.args[2])
        self.assertEqual(window.experiment.get(two).stack.data[:, 0, 0].tolist(), [2, 2, 2])

        window._refresh_browser(select_id=dark)
        window.insert_selected_images()
        self.assertEqual(sorted(window.experiment.get(two).stack.data[:, 0, 0].tolist()), [2, 2, 2, 9])


if __name__ == "__main__":
    unittest.main()
