"""Series over time, temperature and field, from the files to the loop: faults
of the eleventh bug hunt (23 December 2026) in what happens between the parts."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.image_operations import average_stack, recorded_layer_values, select_stack_layers
from pyathina.io import load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.profile_operations import aligned_profile_values, smooth_profile, there_and_back
from tests.main_window_case import MainWindowTestCase
from tests.test_elmitec import _file_header, _image_header


def write_dat(path: Path, voltages) -> Path:
    """An Elmitec file of one image for each start voltage, 2 x 3 pixels."""
    with path.open("wb") as handle:
        handle.write(_file_header(width=3, height=2, images=len(voltages)))
        for voltage in voltages:
            handle.write(_image_header(start_voltage=voltage))
            handle.write(struct.pack("<6H", *[int(voltage)] * 6))
    return path


def on_temperature(stack: ImageStack) -> ImageStack:
    """The series as its user has it: z is no longer the start voltage."""
    return stack.with_linear_axis_ranges(
        z_range=(300.0, 400.0), axis_labels={"z": "Temperature"}, axis_units={"z": "K"}
    )


class RecordedValuesOfFilesTests(MainWindowTestCase):
    """Files loaded as one stack: each layer has the values of its own file
    (an XPS profile took the last file's start voltage for every layer)."""

    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def voltages(self, stack: ImageStack) -> list:
        item = self.window.experiment.add_stack(stack)
        return [self.window._default_xps_start_voltage(item, layer) for layer in range(stack.n_images)]

    def test_one_file_a_layer(self) -> None:
        files = [write_dat(self.folder / f"a{k}.dat", [40.0 + k]) for k in range(3)]
        stack = on_temperature(load_stacks_from_files(files))
        self.assertEqual(self.voltages(stack), [40.0, 41.0, 42.0])
        # One of an experiment saved before has them in its files' metadata.
        for name in recorded_layer_values(stack.data_array.attrs, 3):
            stack.data_array.attrs.pop(name)
        self.assertEqual(self.voltages(stack), [40.0, 41.0, 42.0])

    def test_files_of_several_images_and_layers_taken_out(self) -> None:
        files = [write_dat(self.folder / "a.dat", [10.0, 11.0, 12.0]), write_dat(self.folder / "b.dat", [20.0, 21.0, 22.0])]
        stack = on_temperature(load_stacks_from_files(files))
        self.assertEqual(self.voltages(stack), [10.0, 11.0, 12.0, 20.0, 21.0, 22.0])
        # As many layers left as there are files.
        left = select_stack_layers(stack, [4, 1], source_name="s")
        self.assertEqual(self.voltages(left), [21.0, 11.0])
        self.assertEqual(self.voltages(average_stack(stack)), [16.0])

    def test_make_stack_keeps_the_values_of_its_images(self) -> None:
        for voltage in (30.0, 35.0):
            self.window.load_workspace_paths([str(write_dat(self.folder / f"v{voltage:g}.dat", [voltage]))])
        items = self.window.experiment.items()
        self.window.make_stack_from_selected([item.item_id for item in items])
        made = next(item for item in self.window.experiment.items() if item.name == "ath_stack")
        self.assertEqual(self.voltages(on_temperature(made.stack)), [30.0, 35.0])


def field_loop() -> tuple[np.ndarray, np.ndarray]:
    """100, 80 … -100 … 80, 100 mT, and a loop that switches at -30 and 30 mT."""
    field = np.concatenate([np.arange(100.0, -101.0, -20.0), np.arange(-80.0, 101.0, 20.0)])
    switches_at = np.where(np.arange(field.size) <= 10, -30.0, 30.0)
    return field, np.where(field > switches_at, 1.0, -1.0)


class TwoLoopsTests(unittest.TestCase):
    """Curves over a field that is run down and up again: the two branches
    have the same fields, and were taken for neighbours."""

    def test_what_is_a_loop(self) -> None:
        field, _loop = field_loop()
        noise = np.random.default_rng(0).normal(0.0, 1.0, field.size)
        for name, axis, wanted in (
            ("closed loop", field, True),
            ("read back", field + noise, True),
            ("temperature down and up", [300.0, 200.0, 100.0, 200.0, 300.0], True),
            ("one way", np.arange(10.0), False),
            ("three images a temperature, read back", np.repeat([300.0, 200.0, 100.0], 3) + noise[:9], False),
            ("two regions that overlap", np.r_[np.arange(700.0, 713.0), np.arange(708.0, 731.0)], False),
            ("energies in no order", [700.0, 712.0, 704.0, 720.0, 708.0, 716.0, 702.0, 718.0], False),
            ("one value", [5.0, 5.0, 5.0], False),
        ):
            with self.subTest(name):
                self.assertEqual(there_and_back(axis), wanted)

    def test_loops_over_the_same_fields_go_point_by_point(self) -> None:
        field, loop = field_loop()
        noise = np.random.default_rng(1).normal(0.0, 0.5, field.size)
        np.testing.assert_array_equal(aligned_profile_values(field, field + noise, loop), loop)

    def test_a_loop_over_other_fields_is_refused(self) -> None:
        field, loop = field_loop()
        for other in (-field, field[:11]):  # the other way round; one branch of it
            with self.assertRaisesRegex(ValueError, "go up and down again"):
                aligned_profile_values(other, field, loop)
        # The other way round it can be told: one value at each field.
        np.testing.assert_allclose(aligned_profile_values(field, field[:11], field[:11]), field)
        # A spectrum scanned up and down has no branches.
        np.testing.assert_allclose(
            aligned_profile_values([10.0, 30.0], field, np.abs(field), energies=True), [10.0, 30.0]
        )

    def test_loess_keeps_the_branches_apart(self) -> None:
        field, loop = field_loop()
        smooth, _details = smooth_profile(field, loop, algorithm="loess", span_percent=15.0, robust_iterations=0)
        self.assertGreater(smooth[10 - 5] - smooth[10 + 5], 1.5)  # at 0 mT: 1 and -1
        # One way, as before: the same whichever way the points are listed.
        one_way = smooth_profile(field[:11], loop[:11], algorithm="loess", span_percent=30.0)[0]
        turned = smooth_profile(field[10::-1], loop[10::-1], algorithm="loess", span_percent=30.0)[0]
        np.testing.assert_allclose(one_way, turned[::-1], atol=1e-12)


class MarkerOnALoopTests(MainWindowTestCase):
    def test_the_layer_marker_follows_the_loop(self) -> None:
        """Dragged, the dashed line took the first of the layers at a field:
        the second half of the loop could not be reached, and with fields read
        back it jumped between the branches."""
        field, _loop = field_loop()
        for name, noise in (("exact", 0.0), ("read back", 1.0)):
            with self.subTest(name):
                values = field + np.random.default_rng(2).normal(0.0, noise, field.size)
                stack = ImageStack(np.random.default_rng(0).normal(size=(field.size, 6, 7)), name=name)
                stack.data_array.coords["z"] = ("z", values, {"long_name": "Field", "units": "mT"})
                item = self.window.experiment.add_stack(stack)
                self.window.display_experiment_item(item.item_id)
                display = self.window.stack_display_windows[item.item_id]
                display.viewer.set_roi(1, 1, 3, 3)
                display.show_roi(True)
                self.window.plot_z_profile(bring_to_front=False)
                line = self.window.z_profile_window.current_index_line
                shown = []
                for value in field:
                    line.setValue(float(value))
                    line.sigDragged.emit(line)
                    shown.append(display.current_index)
                self.assertEqual(shown, list(range(field.size)))


if __name__ == "__main__":
    unittest.main()
