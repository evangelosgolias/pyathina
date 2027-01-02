"""Two datasets of one size whose axes say different things (other energies,
pixels of another size, z axes that are not one): what is put together with
what is right by the axes, refused, or said."""

from __future__ import annotations

import os
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication, QDialog, QInputDialog

from pyathina import complex_data
from pyathina.complex_dialogs import CombineComplexDialog
from pyathina.experiment import Experiment
from pyathina.image_operations import by_number_note, only_numbered_note
from pyathina.models import ImageStack
from pyathina.stitching import energies_note, layers_side_by_side
from pyathina.stxm import layers_apart
from pyathina.wave_console import PyAthinaSession, WaveConsole
from pyathina.xmcd import calculate_image_expression_stack, calculate_xmcd_stack
from tests.main_window_case import MainWindowTestCase

ENERGIES = np.arange(700.0, 720.0)
ONE_LOST = np.append(np.delete(ENERGIES, 7), 720.0)  # no image at 707 eV, one more at the end


def dataset(z=None, *, name="w", unit="eV", label="Energy", pixel=0.1, pixel_unit="µm") -> ImageStack:
    """Images whose values are 1 + the energy above 690 eV: any two images at
    one energy have the ratio 1."""
    z = np.zeros(1) if z is None else np.asarray(z, dtype=float)
    level = 1.0 + (z * {"keV": 1000.0}.get(unit, 1.0) - 690.0 if z.size > 1 else z)
    values = np.broadcast_to(level[:, None, None], (z.size, 6, 8)).copy()
    axis = {"long_name": label, "units": unit} if z.size > 1 else {"long_name": "layer", "units": "index"}
    coords = {"z": ("z", z, axis)}
    coords |= {key: (key, np.arange(size) * pixel, {"units": pixel_unit}) for key, size in (("y", 6), ("x", 8))}
    return ImageStack.from_xarray(xr.DataArray(values, dims=("z", "y", "x"), coords=coords), name=name)


class AxesTests(unittest.TestCase):
    def test_xmcd_and_stitch_of_other_energies_go_on_and_say_it(self) -> None:
        # The energies of the two helicities are often read back 0.1 eV apart.
        plus = dataset(ENERGIES)
        for other in (ONE_LOST, ENERGIES + 1, (ENERGIES + 1)[::-1], 700 + 0.5 * np.arange(20), ENERGIES + 100):
            with self.subTest(other=other[:2]):
                minus = dataset(other)
                by_number = minus.data[::-1] if other[0] > other[-1] else minus.data
                np.testing.assert_allclose(
                    calculate_xmcd_stack(plus, minus).data, (plus.data - by_number) / (plus.data + by_number), atol=1e-6
                )
                for note in (by_number_note(plus, minus, ("a", "b")), energies_note([plus, plus, minus], ("a", "c", "b"))):
                    self.assertRegex(note, r"^ Note: layer \d+ is at \d+ eV in a and at [\d.]+ eV in b\.$")
        self.assertEqual(energies_note([plus, dataset(ENERGIES[::-1] + 0.1)], ("a", "b")), "")
        self.assertEqual(
            layers_apart(plus, dataset(ONE_LOST), ("plus", "minus")), "layer 7 is at 707 eV in plus and at 708 eV in minus"
        )
        self.assertEqual(
            layers_apart(plus, dataset((ENERGIES + 1)[::-1] / 1000, unit="keV"), ("a", "b")),
            "layer 0 is at 700 eV in a and at 0.701 keV in b",
        )

    def test_the_layer_named_is_the_first_that_is_apart(self) -> None:
        # Steps of 1 eV before an edge and of 0.1 eV over it: an image lost at
        # the edge, and before it an energy read back 0.03 eV higher (the same).
        scan = np.concatenate([np.arange(700.0, 705.0), 705.0 + 0.1 * np.arange(30), np.arange(708.0, 713.0)])
        other = np.append(np.delete(scan, 20), 713.0)
        other[2] += 0.03
        self.assertEqual(
            layers_apart(dataset(scan), dataset(other), ("a", "b")), "layer 20 is at 706.5 eV in a and at 706.6 eV in b"
        )

    def test_the_same_energies_are_put_together_as_ever(self) -> None:
        plus = dataset(ENERGIES)
        scatter = np.random.default_rng(3).normal(0.0, 0.02, 20)
        for other, unit in ((ENERGIES, "eV"), (ENERGIES[::-1], "eV"), (ENERGIES / 1000, "keV"), (ENERGIES + scatter, "eV")):
            minus = dataset(other, unit=unit)
            np.testing.assert_allclose(calculate_xmcd_stack(plus, minus).data, 0.0, atol=0.005)
            self.assertEqual(by_number_note(plus, minus, ("a", "b")), "")
            layers_side_by_side([plus, minus])

    def test_axes_that_do_not_tell_say_nothing(self) -> None:
        plus = dataset(ENERGIES)
        for one, other in (
            (dataset(np.full(20, 707.0)), dataset(np.full(20, 700.0))),  # at an edge, and before it
            (plus, dataset(np.arange(20.0), unit="index", label="layer")),
            (dataset(ENERGIES, unit="s"), dataset(ENERGIES * 1.05, unit="s")),  # times are never the same twice
            (dataset(ENERGIES, label="Kinetic energy"), dataset(ENERGIES[::-1] - 5, label="Binding energy")),
        ):
            self.assertEqual(by_number_note(one, other, ("a", "b")), "")
            self.assertEqual(calculate_xmcd_stack(one, other).data.shape, (20, 6, 8))

    def test_layers_whose_units_do_not_go_together(self) -> None:
        field = np.array([10.0, 20.0, 30.0, 40.0])
        one = dataset(field, unit="mT", label="Field")
        said = " Note: the layers are in mT in a and in T in b, and are paired by their number."
        self.assertEqual(by_number_note(one, dataset(field[::-1] / 1000, unit="T", label="Field"), ("a", "b")), said)
        for other in (
            dataset(field[::-1], unit="mT", label="Field"), dataset(field, unit="", label="Field"),
            dataset(field, unit="index", label="layer"), dataset(),
        ):
            self.assertEqual(by_number_note(one, other, ("a", "b")), "")
        self.assertEqual(by_number_note(dataset(field, unit="deg"), dataset(field[::-1], unit="°"), ("a", "b")), "")

    def test_a_calculation_goes_on_and_says_it(self) -> None:
        # A formula may well be meant for other energies: one scan less another.
        one, late = dataset(ENERGIES), dataset(ONE_LOST)
        self.assertEqual(calculate_image_expression_stack(one, late, expression="w1/w2").n_images, 20)
        self.assertEqual(
            by_number_note(one, late, ("a", "b")),
            " Note: layer 7 is at 707 eV in a and at 708 eV in b.",
        )
        self.assertEqual(by_number_note(one, late, ("a", "b"), layers=False), "")

    def test_pixels_of_another_size_are_said(self) -> None:
        one = dataset()
        self.assertEqual(
            by_number_note(one, dataset(pixel=200.0, pixel_unit="nm"), ("a", "b")),
            " Note: the pixels are of 0.1 µm in a and of 200 nm in b.",
        )
        for same in (dataset(pixel=100.0, pixel_unit="nm"), dataset(pixel=1.0, pixel_unit="index"), dataset(pixel=0.1001)):
            self.assertEqual(by_number_note(one, same, ("a", "b")), "")

    def test_the_sizes_said_are_not_the_same_number(self) -> None:
        # Over 512 pixels 0.1 and 0.1004 µm are two pixels apart: "0.1 µm" twice said nothing.
        def wide(pixel: float, unit: str) -> ImageStack:
            coords = {"x": ("x", np.arange(512) * pixel, {"units": unit}), "y": ("y", np.arange(4) * pixel, {"units": unit})}
            return ImageStack.from_xarray(xr.DataArray(np.ones((1, 4, 512)), dims=("z", "y", "x"), coords=coords), name="w")

        self.assertEqual(
            by_number_note(wide(0.1, "µm"), wide(0.1004, "µm"), ("a", "b")),
            " Note: the pixels are of 0.1 µm in a and of 0.1004 µm in b.",
        )
        self.assertEqual(
            by_number_note(wide(0.1, "µm"), wide(100.4, "nm"), ("a", "b")),
            " Note: the pixels are of 0.1 µm in a and of 100.4 nm in b.",
        )

    def test_a_complex_dataset_of_axes_in_nm_and_um(self) -> None:
        one = dataset(name="magnitude")
        made = complex_data.combine_stacks(one, dataset(pixel=100.0, pixel_unit="nm", name="phase"), "magnitude_phase")
        np.testing.assert_array_equal(made.x_coords, one.x_coords)
        for pixel, unit, why in ((100.0, "µm", "same pixels"), (200.0, "nm", "same pixels"), (0.1, "s", "do not go together")):
            with self.assertRaisesRegex(ValueError, why):
                complex_data.combine_stacks(one, dataset(pixel=pixel, pixel_unit=unit, name="phase"), "magnitude_phase")

    def test_a_stack_whose_layers_are_only_numbered(self) -> None:
        first = dataset(ENERGIES)
        said = ", its layers only numbered: the z axes are not all Energy (eV)"
        for other in (dataset(ENERGIES / 1000, unit="keV"), dataset(ENERGIES, label="Photon energy"), dataset()):
            self.assertEqual(only_numbered_note([first, other]), said)
        self.assertEqual(only_numbered_note([first, dataset(ENERGIES + 20)]), "")
        self.assertEqual(only_numbered_note([dataset(), dataset()]), "")


class WindowTests(MainWindowTestCase):
    def said_after(self, command, *stacks) -> str:
        """What the status line says after a command on these datasets."""
        ids = [self.window.add_stack_to_experiment(stack) for stack in stacks]
        self.window.display_experiment_item(ids[0])
        self.app.processEvents()
        chosen = ids[1:] if command.__name__.startswith("normalize") else ids
        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=chosen),
            patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(QInputDialog, "getText", return_value=("", True)),
        ):
            command(ids) if command.__name__.startswith("make") else command()
        return self.window.statusBar().currentMessage()

    def test_the_status_line_says_it(self) -> None:
        window = self.window
        wide, scan, late = (lambda: dataset(pixel=0.2)), (lambda: dataset(ENERGIES)), (lambda: dataset(ONE_LOST))
        for command in (window.calculate_selected_xmcd, window.calculate_selected_image_expression, window.normalize_active_stack_by_image):
            self.assertIn("the pixels are of 0.1 µm", self.said_after(command, dataset(), wide()))
            self.assertNotIn("ote: ", self.said_after(command, dataset(), dataset()))
        for command in (
            window.calculate_selected_xmcd, window.calculate_selected_image_expression, window.normalize_active_stack_by_stack,
        ):
            self.assertIn("layer 7 is at 707 eV", self.said_after(command, scan(), late()))
            self.assertNotIn("ote: ", self.said_after(command, scan(), scan()))
        self.assertIn(
            "its layers only numbered",
            self.said_after(window.make_stack_from_selected, scan(), dataset(ENERGIES / 1000, unit="keV")),
        )

    def test_signals_in_other_units_are_said(self) -> None:
        window = self.window

        def signal(unit: str) -> ImageStack:
            stack = dataset()
            stack.data_array.attrs["units"] = unit
            return stack

        def combined(ids):
            with patch.object(CombineComplexDialog, "mode", return_value=mode):
                window.combine_selected_as_complex()

        combined.__name__ = "make_complex"
        told = re.compile(r"Note: the values are in nA in w\S* and in pA in w\S*, and are not converted\.$")
        for mode in ("real_imaginary", "magnitude_phase"):
            commands = [combined] if mode == "magnitude_phase" else [
                combined, window.calculate_selected_xmcd, window.normalize_active_stack_by_stack, window.open_interactive_xmcd,
            ]
            for command in commands:
                with self.subTest(command=command.__name__, mode=mode):
                    wanted = self.assertRegex if mode == "real_imaginary" else self.assertNotRegex
                    wanted(self.said_after(command, signal("nA"), signal("pA")), told)
                    for units in (("nA", "nA"), ("nA", ""), ("", ""), ("nA", "a.u."), ("µm", "um")):
                        self.assertNotIn("ote: ", self.said_after(command, *map(signal, units)))
        # A formula may divide by a current: nothing to say.
        self.assertNotIn("ote: ", self.said_after(window.calculate_selected_image_expression, signal("counts"), signal("nA")))

    def test_an_interactive_window_says_it_and_it_stays(self) -> None:
        # The window tells of itself once more as it comes to the front: that
        # wiped the sentence out at once.
        window = self.window
        for command in (window.open_interactive_xmcd, window.open_interactive_image_calculation):
            for pixel, wanted in ((0.2, "the pixels are of 0.1 µm"), (0.1, "Operations target: ")):
                with self.subTest(command=command.__name__, pixel=pixel):
                    self.said_after(command, dataset(), dataset(pixel=pixel))
                    shown = window.interactive_xmcd_windows[-1]
                    QApplication.sendEvent(shown, QEvent(QEvent.Type.WindowActivate))
                    self.app.processEvents()
                    self.assertIn(wanted, window.statusBar().currentMessage())
                    shown.close()

    def test_a_curve_over_another(self) -> None:
        def curve(x, name):
            made = xr.DataArray(np.arange(20.0), dims=("x",), coords={"x": ("x", x, {"units": "eV"})})
            return self.window.experiment.add_profile(made, name=name, kind="spectrum").item_id

        first = curve(ENERGIES, "Fe")
        for x, wanted in ((ENERGIES, ""), (ENERGIES[::-1], "point 0 is at 719 eV in Co_0 and at 700 eV in Fe"), (ENERGIES + 5, "at 705 eV")):
            self.window.plot_y_vs_x(curve(x, "Co"), first)
            said = self.window.statusBar().currentMessage()
            self.assertIn(wanted, said) if wanted else self.assertNotIn("ote: ", said)


class ConsoleTests(unittest.TestCase):
    def test_the_console_says_it(self) -> None:
        experiment = Experiment()
        for name, stack in (
            ("plus", dataset(ENERGIES)), ("late", dataset(ONE_LOST)), ("kev", dataset(ENERGIES / 1000, unit="keV")),
            ("one", dataset()), ("wide", dataset(pixel=0.2)),
        ):
            experiment.add_stack(stack, name=name)
        for name, unit in (("nano", "nA"), ("pico", "pA")):
            stack = dataset()
            stack.data_array.attrs["units"] = unit
            experiment.add_stack(stack, name=name)
        console = WaveConsole(PyAthinaSession(experiment))
        for line, wanted in (
            ("a = Normalise(plus, late)", "layer 7 is at 707 eV in plus and at 708 eV in late"),
            ("a = Normalise(plus, late, layers=2)", ""),
            ("a = Normalise(one, wide)", "the pixels are of 0.1 µm in one and of 0.2 µm in wide"),
            ("a = XMCD(plus, late)", "layer 7 is at 707 eV in plus and at 708 eV in late"),
            ("a = Stitch([plus, late], [(0, 0), (4, 0)])", "Stitch: Note: layer 7 is at 707 eV"),
            ("a = XMCD(plus, kev)", ""),
            ("a = XMCD(nano, pico)", "the values are in nA in nano and in pA in pico, and are not converted"),
            ("a = Normalise(nano, pico)", "the values are in nA in nano and in pA in pico, and are not converted"),
            ("a = XMCD(nano, one)", ""),
            ('a = Formula("w1 / w2", nano, pico)', ""),
            ('a = Formula("w1 - w2", plus, late)', "layer 7 is at 707 eV"),
            ("a = MakeStack([plus, kev])", "MakeStack: its layers only numbered: the z axes are not all Energy (eV)."),
            ("a = MakeStack([plus, plus])", ""),
        ):
            with self.subTest(line=line):
                said = StringIO()
                with redirect_stdout(said), redirect_stderr(said):
                    console.push(line)
                self.assertIn(wanted, said.getvalue()) if wanted else self.assertEqual(said.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
