"""Ninth hunt, BI: what the manual promises of the magnetism results."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QDialog, QInputDialog

from pyathina.experiment import DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class DichroismKeepsTheScaleBarTests(MainWindowTestCase):
    """XMC(L)D, Calculate and Segment are worked out from the values alone:
    their results came without the scale bar and the color wheel, which the
    manual says an operation's result keeps."""

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        for name in ("DomainSegmentationDialog", "ImageCalculationDialog", "XMCDSourceDialog"):
            accept = patch(f"pyathina.app_xmcd.{name}.exec", return_value=QDialog.DialogCode.Accepted)
            accept.start()
            self.addCleanup(accept.stop)

    def image(self, name: str, *, layers: int = 1, drawn: bool = True, last_x: float = 4.9):
        rng = np.random.default_rng(1)
        stack = ImageStack(rng.uniform(1.0, 2.0, (layers, 40, 50)), name=name)
        stack = stack.with_linear_axis_ranges(
            x_range=(0.0, last_x), y_range=(0.0, 3.9), axis_units={"x": "µm", "y": "µm"}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        if drawn:
            layer = self.window.stack_display_windows[item_id].viewer.drawing_layer
            layer.replace_records([
                {"kind": "text", "text": "a", "points": [[1.0, 1.0]]},
                {"kind": "scalebar", "length": 1.25, "points": [[0.9, 0.9]]},
                {"kind": "colorwheel", "points": [[0.1, 0.1]]},
                {"kind": "distance", "points": [[1.0, 1.0], [2.0, 2.0]]},
            ])
            attrs = self.window.experiment.get(item_id).stack.data_array.attrs
            self.assertIn(MEASUREMENT_METADATA_KEY, attrs)
        return item_id

    def select(self, *item_ids) -> None:
        # In this order: the first is w1.
        self.window.workspace.select_datasets(list(item_ids))
        self.app.processEvents()

    def result_of(self, command, *selected) -> ImageStack:
        window = self.window
        window.stack_display_windows[selected[0]].activateWindow()
        self.app.processEvents()
        window._set_active_window(selected[0])
        self.select(*selected)
        before = {item.item_id for item in window.experiment.items()}
        command()
        (made,) = [item for item in window.experiment.items() if item.item_id not in before]
        return made.stack

    def drawn(self, stack: ImageStack) -> list:
        attrs = stack.data_array.attrs
        self.assertNotIn(MEASUREMENT_METADATA_KEY, attrs)
        return [(record["kind"], record.get("length")) for record in attrs.get(DRAWING_METADATA_KEY, [])]

    def test_results_keep_the_scale_bar_and_the_wheel_of_w1(self) -> None:
        window = self.window
        pair, plain = self.image("a_pair", layers=2), self.image("b_plain", layers=2, drawn=False)
        kept = [("scalebar", 1.25), ("colorwheel", None)]
        with patch.object(QInputDialog, "getInt", return_value=(1, True)):
            for command, sources in (
                (window.calculate_selected_xmcd, (pair,)),
                (window.calculate_split_stack_xmcd, (pair,)),
                (window.calculate_random_sample_xmcd, (pair,)),
                (window.calculate_xmcd_combinations, (pair,)),
                (window.segment_active_domains, (pair,)),
            ):
                with self.subTest(command=command.__name__):
                    self.assertEqual(self.drawn(self.result_of(command, *sources)), kept)
            for command in (window.calculate_selected_xmcd, window.calculate_selected_image_expression):
                with self.subTest(command=command.__name__):
                    result = self.result_of(command, pair, plain)
                    source = window.experiment.get(pair).stack
                    np.testing.assert_array_equal(result.x_coords, source.x_coords)
                    self.assertEqual(self.drawn(result), kept)
        # w1 keeps all that is drawn on it.
        kinds = [r["kind"] for r in window.experiment.get(pair).stack.data_array.attrs[DRAWING_METADATA_KEY]]
        self.assertEqual(kinds, ["text", "scalebar", "colorwheel"])

    def test_interactive_results_keep_them_while_w1_has_the_same_axes(self) -> None:
        window = self.window
        first, second = self.image("a"), self.image("b", drawn=False)
        for open_it in (window.open_interactive_xmcd, window.open_interactive_image_calculation):
            with self.subTest(window=open_it.__name__):
                self.select(first, second)
                open_it()
                interactive = window.interactive_xmcd_windows[-1]
                saved = self.result_of(interactive.save_requested.emit, first)
                self.assertEqual(self.drawn(saved), [("scalebar", 1.25), ("colorwheel", None)])
        # Given other axes since: a bar of 1.25 of these is not true there.
        item = window.experiment.get(first)
        item.stack = item.stack.with_linear_axis_ranges(x_range=(0.0, 490.0))
        self.assertEqual(self.drawn(self.result_of(interactive.save_requested.emit, first)), [])
        # Nor when w1 is gone.
        window.experiment.remove(first)
        before = len(window.experiment.items())
        interactive.save_requested.emit()
        self.assertEqual(self.drawn(window.experiment.items()[-1].stack), [])
        self.assertEqual(len(window.experiment.items()), before + 1)


if __name__ == "__main__":
    unittest.main()
