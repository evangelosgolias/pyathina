"""Faults of the eleventh bug hunt (reader EL): drift correction, the command
line and the session, Repeat Processing, Quantify and STXM."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import batch_align, cli
from pyathina import peak_fit as pf
from pyathina.app_alignment import SAVED_DRIFT_CORRECTIONS_METADATA_KEY
from pyathina.experiment import Experiment
from pyathina.image_frame import image_frame, lie_alike
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, apply_image_filter
from pyathina.models import ImageStack
from pyathina.preferences import Preferences
from pyathina.project_io import load_experiment_hdf5
from pyathina.quantify import Population, atomic_percent
from pyathina.quantify_window import SIGMA, FitEntry, QuantifyWindow
from pyathina.scripting import PyAthinaSession
from pyathina.stxm_fit import fit_references, reference_fit_stacks
from pyathina.xps_database import load_xps_elements, photoionization_cross_section
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def said_by(main, *arguments) -> tuple[object, str]:
    """The exit code of a command line, and what it said."""
    said = io.StringIO()
    with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
        try:
            code = main([str(argument) for argument in arguments])
        except SystemExit as exc:
            code = exc.code
    return code, said.getvalue()


class HeadlessAlignment(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        base = gaussian_filter(np.random.default_rng(1).normal(size=(60, 64)), 2)
        self.stack = np.stack([base, np.roll(base, (3, -2), axis=(0, 1))]).astype(np.float32)
        np.save(self.folder / "scan.npy", self.stack)

    def align(self, output: str, *options: str) -> tuple[object, str]:
        return said_by(
            batch_align.main, self.folder / "scan.npy", self.folder / output,
            "--method", "correlation", "--workers", "1", *options,
        )

    def test_a_result_named_without_its_ending_leaves_the_input(self) -> None:
        # numpy adds .npy to the name: the measured shifts replaced the data.
        for option in ("--save-shifts", "--save-transforms"):
            code, said = self.align("out.tif", option, str(self.folder / "scan"))
            self.assertEqual(code, 2)
            self.assertIn("is the input, which stays as it is", said)
        np.testing.assert_array_equal(np.load(self.folder / "scan.npy"), self.stack)
        # Without the ending the shifts are written where numpy puts them.
        self.assertEqual(self.align("out.tif", "--save-shifts", str(self.folder / "shifts"))[0], 0)
        np.testing.assert_allclose(np.load(self.folder / "shifts.npy"), [[0, 0], [-3, 2]], atol=0.2)

    def test_regions_are_searched_on_the_magnitude(self) -> None:
        # On the real part, which these images do not have: no region found.
        np.save(self.folder / "scan.npy", (1j * (self.stack + 5.0)).astype(np.complex64))
        code, _said = self.align("out.npy", "--auto-roi", "--save-shifts", str(self.folder / "shifts.npy"))
        self.assertEqual(code, 0)
        np.testing.assert_allclose(np.load(self.folder / "shifts.npy"), [[0, 0], [-3, 2]], atol=0.2)
        np.testing.assert_allclose(
            np.load(self.folder / "out.npy")[1, 6:-6, 6:-6], 1j * (self.stack[0, 6:-6, 6:-6] + 5.0), atol=0.05
        )

    def test_two_results_do_not_share_a_file(self) -> None:
        code, said = self.align("out.npy", "--save-shifts", str(self.folder / "out"))
        self.assertEqual(code, 2)
        self.assertIn("is given for two results", said)
        self.assertEqual([path.name for path in self.folder.iterdir()], ["scan.npy"])


class CommandLine(unittest.TestCase):
    def test_false_as_python_writes_it(self) -> None:
        # "False" was a text, which counts as true: every layer was filtered.
        with tempfile.TemporaryDirectory() as folder:
            data = np.random.default_rng(1).normal(size=(3, 8, 9)).astype(np.float32)
            np.save(Path(folder, "im.npy"), data)
            experiment = Path(folder, "e.h5")
            self.assertEqual(said_by(cli.main, "new", experiment)[0], 0)
            self.assertEqual(said_by(cli.main, "import", experiment, Path(folder, "im.npy"), "--name", "im")[0], 0)
            for number, word in enumerate(("false", "False")):
                parameters = ("method=average", "size=3", "passes=1", f"apply_all_layers={word}", "current_index=1")
                options = [part for parameter in parameters for part in ("--param", parameter)]
                code, said = said_by(cli.main, "apply", experiment, "filter", "im", "--name", f"out{number}", *options)
                self.assertEqual((code, said), (0, ""))
                made = {item.name: item.stack.data for item in load_experiment_hdf5(experiment).items()}
                np.testing.assert_array_equal(made[f"out{number}"][[0, 2]], data[[0, 2]])
                # The middle pixel is the mean of the 3 x 3 pixels around it.
                self.assertAlmostEqual(
                    float(made[f"out{number}"][1, 4, 4]), float(data[1, 3:6, 3:6].mean()), places=5
                )


class AtomicPercent(unittest.TestCase):
    """Fe2O3: 2 Fe to 3 O, 40 and 60 %; areas as many atoms as that give."""

    def rows(self, *lines, sigma=None) -> list[Population]:
        return [
            Population(
                "Fe fit", f"Fe {'+'.join(names)}", "Fe", names,
                2.0 * sum(photoionization_cross_section("Fe", name, 1000.0) for name in names),
                1000.0, sigma=sigma,
            )
            for names in lines
        ] + [Population("O fit", "O 1s", "O", ("1s",), 3.0 * photoionization_cross_section("O", "1s", 1000.0), 1000.0)]

    def test_the_lines_of_a_doublet_fitted_one_by_one_are_pointed_out(self) -> None:
        # Each of them gives all the iron: 57 % came out without a word.
        both = atomic_percent(self.rows(("2p3/2",), ("2p1/2",)))
        self.assertEqual(len(both.warnings), 1)
        self.assertIn("Fe 2p is counted twice, once from each of its lines (2p3/2, 2p1/2)", both.warnings[0])
        populations = self.rows(("2p3/2",), ("2p1/2",))
        populations[1].include = False  # one line unticked, as it says
        for right in (atomic_percent(populations), atomic_percent(self.rows(("2p3/2", "2p1/2")))):
            self.assertAlmostEqual(right.elements["Fe"], 40.0)
            self.assertAlmostEqual(right.elements["O"], 60.0)
            self.assertEqual(right.warnings, [])

    def test_chemical_states_are_not(self) -> None:
        for lines in (
            [("2p3/2",), ("2p3/2",)],  # one line of two states
            [("2p3/2", "2p1/2"), ("2p3/2",)],  # one with its partner outside the range
            [("2p",), ("2p3/2",)],  # a doublet not resolved, and one line
        ):
            with self.subTest(lines=lines):
                self.assertEqual(atomic_percent(self.rows(*lines)).warnings, [])
        # A σ typed for each: perhaps the whole level's, which is right.
        self.assertEqual(atomic_percent(self.rows(("2p3/2",), ("2p1/2",), sigma=0.2)).warnings, [])

    def test_a_level_al_ka_cannot_excite_has_no_factor(self) -> None:
        # The source writes 0.0001 there: Si 1s with hard X-rays was 99.99 %.
        rows = [Population("fit", "Si 1s", "Si", ("1s",), 1000.0), Population("fit", "O 1s", "O", ("1s",), 2000.0)]
        result = atomic_percent(rows, source="al_ka")
        self.assertEqual(result.elements, {"O": 100.0})
        self.assertEqual(result.warnings, ["Si 1s (fit): no σ; type one to count it."])
        lines = [line for element in load_xps_elements() for line in element.core_lines]
        for line in lines:
            if line.binding_energy_ev > 1515.0:  # Al Kα has 1486.6 eV
                self.assertIsNone(line.relative_sensitivity, line)
            elif line.binding_energy_ev < 1486.6:
                self.assertGreater(line.relative_sensitivity, 0.00019, line)  # H 1s has the least


class QuantifyWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("quantify",)

    def test_a_typed_cross_section_stays_with_its_unit(self) -> None:
        # 0.04 Mb typed for C 1s was its factor in the Al Kα table too, where
        # C 1s is 1: carbon went from 59 to 97 %.
        fits = []
        for name, position, height in (("O 1s", 531.0, 100.0), ("C 1s", 285.0, 50.0)):
            line = pf.Component(name=name, shape="gaussian")
            line.position.value, line.height.value, line.fwhm_g.value = position, height, 1.5
            model = pf.FitModel(components=[line], fit_range=(position - 10.0, position + 10.0))
            fits.append(FitEntry(name, name, model, 1000.0, fit_id=name))
        window = QuantifyWindow(lambda: fits)
        self.addCleanup(dispose, window)
        window.refresh_fits()
        carbon = fits[1].model.components[0].uid
        window.set_source("yeh_lindau")
        window.set_sigma("C 1s", carbon, 0.04)
        self.assertEqual(window.quantification.rows[1].sigma, 0.04)
        window.set_source("al_ka")
        self.assertEqual([row.sigma for row in window.quantification.rows], [2.93, 1.0])  # Scofield's
        self.assertFalse(window.table.item(1, SIGMA).font().bold())
        # O : C = 100/2.93 : 50/1, as the lines have one width.
        self.assertAlmostEqual(window.quantification.elements["C"], 100.0 * 50.0 / (100.0 / 2.93 + 50.0), places=3)
        window.set_sigma("C 1s", carbon, 1.2)
        # Typed for either, both go along with the fit and come back.
        fits[1] = FitEntry("saved", "C 1s", fits[1].model, 1000.0, fit_id="C 1s")
        window.refresh_fits()
        self.assertEqual(window.quantification.rows[1].sigma, 1.2)
        window.set_source("yeh_lindau")
        self.assertEqual(window.quantification.rows[1].sigma, 0.04)


class SessionTests(unittest.TestCase):
    def test_a_new_image_leaves_the_marks_with_its_source(self) -> None:
        # The mark on layer 3 of 6 stayed on layer 3 of the 3 layers binned in
        # pairs, and the text at its place on an image with other axes.
        drawing = [
            {"kind": "text", "pin": "image", "points": [[2.0, 2.0]], "text": "defect"},
            {"kind": "scalebar", "pin": "window", "points": [[0.9, 0.9]], "length": 2.0},
        ]
        marks = [{"type": "distance", "points": [[1.0, 1.0], [3.0, 1.0]], "layer": 3}]
        stack = ImageStack(np.arange(6.0 * 8 * 10).reshape(6, 8, 10), name="s")
        stack.data_array.attrs.update(pyathina_drawing=drawing, pyathina_measurements=marks)
        session = PyAthinaSession(Experiment())
        source = session.add(stack, name="s")
        for operation, parameters in (
            ("average", {}), ("bin", {"z": 2}), ("rotate_axes", {"permutation": "ZYX"}), ("crop", {"roi": [4, 4, 3, 3]}),
        ):
            with self.subTest(operation=operation):
                attrs = session.apply(operation, "s", **parameters).stack.data_array.attrs
                self.assertEqual([record["kind"] for record in attrs["pyathina_drawing"]], ["scalebar"])
                self.assertNotIn("pyathina_measurements", attrs)
        kept = source.stack.data_array.attrs
        self.assertEqual((kept["pyathina_drawing"], kept["pyathina_measurements"]), (drawing, marks))

    def test_saved_drift_goes_with_rows_turned_round(self) -> None:
        # Kept, Apply saved moved a partner stack the other way by it.
        session = PyAthinaSession(Experiment())
        stack = ImageStack(np.arange(2.0 * 3 * 4).reshape(2, 3, 4), name="s")
        stack.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {"version": 2, "source_shape": [2, 3, 4]}
        stack.data_array.attrs["alignment_shifts"] = np.array([[0.0, 0.0], [1.0, 2.0]])
        for name, change, kept in (
            ("values", lambda data: data * 2.0, True),
            ("other y values on the same rows", lambda data: data.assign_coords(y=data.y.values[::-1]), True),
            ("rows turned round", lambda data: data.isel(y=slice(None, None, -1)), False),
            ("columns turned round", lambda data: data.isel(x=slice(None, None, -1)), False),
        ):
            with self.subTest(name):
                item = session.add(stack, name=name)
                attrs = session.replace(item, change(session.get(item))).stack.data_array.attrs
                self.assertEqual(SAVED_DRIFT_CORRECTIONS_METADATA_KEY in attrs, kept)
                self.assertEqual("alignment_shifts" in attrs, kept)


class ReferenceFitWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stxm_fit",)

    def test_the_energies_chosen_follow_a_new_unit(self) -> None:
        # 704 to 716 eV became the last energy of the stack, 0.72 keV, twice:
        # nothing was left to fit.
        energies = np.arange(700.0, 721.0)
        spectrum = 0.1 + np.exp(-((energies - 710.0) ** 2) / 4.0)
        stack = ImageStack(np.ones((21, 4, 5)) * spectrum[:, None, None], name="od")
        stack.data_array = stack.data_array.assign_coords(z=("z", energies, {"units": "eV"}))
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        window = self.window.open_reference_fit()
        self.addCleanup(window.close)
        window.add_reference("A", energies, spectrum, kind="od")
        window.spin_low.setValue(704.0)
        window.spin_high.setValue(716.0)
        fit = fit_references(stack.data, energies, window.references(), **window.fit_options())
        self.assertEqual(int(fit.used.sum()), 13)
        source = {"item_id": item_id, "name": "od"}
        fit_map = self.window.add_stack_to_experiment(reference_fit_stacks(stack, fit, source=source)[0])

        item = self.window.experiment.get(item_id)
        self.window.script_session.replace(
            item, item.stack.data_array.assign_coords(z=("z", energies / 1000.0, {"units": "keV"}))
        )
        window.refresh_target()
        for _way in ("the window left open", "a map's fit brought back"):
            np.testing.assert_allclose((window.spin_low.value(), window.spin_high.value()), (0.704, 0.716))
            again = fit_references(stack.data, energies / 1000.0, window.references(), **window.fit_options())
            np.testing.assert_array_equal(again.used, fit.used)
            np.testing.assert_allclose(again.maps, 1.0, rtol=1e-6)
            window.use_all_energies()
            self.window.display_experiment_item(fit_map)
            self.window._set_active_window(fit_map)
            self.window.open_reference_fit()


class ReferenceFrame(MainWindowTestCase):
    """The Reference frame of the Drift panel follows the layer shown until
    the user chooses another, which then stays."""

    def open_layers(self, layers: int) -> tuple[str, object]:
        scene = gaussian_filter(np.random.default_rng(1).normal(size=(60, 64)), 2)
        drifting = np.stack([np.roll(scene, layer, axis=1)[8:52, 8:56] for layer in range(layers)])
        item_id = self.window.add_stack_to_experiment(ImageStack(drifting, name=f"{layers} layers"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        return item_id, self.window.stack_display_windows[item_id]

    def test_it_follows_after_a_stack_with_more_layers(self) -> None:
        # The box fell to the last layer of the shorter stack, which counted
        # as the user's choice: it stayed at the layer shown first.
        box = self.window.processing.spin_reference
        for layers, shown in ((6, 5), (3, 1), (3, 2)):
            _item_id, display = self.open_layers(layers)
            display.set_frame(shown)
            self.assertEqual(box.value(), shown)
        item_id, display = self.open_layers(5)
        display.set_frame(4)
        self.window.script_session.replace(self.window.experiment.get(item_id), np.zeros((3, 44, 48)))
        display.set_frame(1)  # so too when the stack itself lost layers
        self.assertEqual(box.value(), 1)

    def test_the_users_choice_stays(self) -> None:
        # Each of these put the layer shown (0) back, and the next run took it.
        box = self.window.processing.spin_reference
        item_id, display = self.open_layers(5)
        box.setValue(3)
        self.window.set_manual_drift_enabled(True)
        self.window.set_manual_drift_anchor()
        self.window.drift_current_image_manually()
        self.assertEqual(box.value(), 3)
        self.window.rename_experiment_item(item_id, "renamed")
        self.window._set_alignment_method("correlation")
        self.window.run_alignment()
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
        history = self.window.experiment.get(item_id).stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual((history[-1]["operation"], history[-1]["reference_index"]), ("drift_correction", 3))
        self.assertEqual(box.value(), 3)
        self.window.restore_experiment_backup(item_id)
        self.assertEqual(box.value(), 3)
        display.set_frame(1)
        self.window._sync_processing_target()
        self.assertEqual(box.value(), 3)
        self.window.processing.btn_stxm_on_shown.click()  # the layer shown, for the STXM tab
        self.assertEqual(self.window.processing.spin_stxm_on.value(), 1)
        _other, other = self.open_layers(4)  # another stack: the layer shown again
        other.set_frame(2)
        self.assertEqual(box.value(), 2)


class ManualDrift(MainWindowTestCase):
    """A bright pixel in each layer, at (row, column) PLACES, on pixels of
    0.1 µm."""

    PLACES = ((10, 15), (12, 12), (14, 9), (16, 6))

    def open_spots(self) -> tuple[str, object]:
        data = np.zeros((4, 24, 30))
        for layer, (row, column) in enumerate(self.PLACES):
            data[layer, row, column] = 1.0
        stack = ImageStack(data, name="spots").with_linear_axis_ranges(x_range=(0.0, 2.9), y_range=(0.0, 2.3))
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.set_manual_drift_enabled(True)
        return item_id, self.window.stack_display_windows[item_id]

    def point_at_spot(self, item_id: str, display, layer: int) -> None:
        stack = self.window.experiment.get(item_id).stack
        row, column = self.PLACES[layer]
        display.set_frame(layer)
        display.viewer.set_crosshair_position(float(stack.x_coords[column]), float(stack.y_coords[row]))

    def places(self, item_id: str) -> list[tuple[int, int]]:
        layers = self.window.experiment.get(item_id).stack.data
        return [tuple(int(v) for v in np.unravel_index(np.argmax(layer), layer.shape)) for layer in layers]

    def in_nm(self, item_id: str) -> None:
        item = self.window.experiment.get(item_id)
        self.window.script_session.replace(
            item, item.stack.with_linear_axis_ranges(x_range=(500.0, 3400.0), y_range=(2300.0, 0.0))
        )

    def test_the_points_stay_on_their_pixels_with_other_axes(self) -> None:
        # The anchor at x = 1.5, y = 1.0 µm was read in the new nm: the layer
        # was drifted out of the picture.
        item_id, display = self.open_spots()
        self.point_at_spot(item_id, display, 0)
        self.window.set_manual_drift_anchor()
        self.in_nm(item_id)
        self.point_at_spot(item_id, display, 1)
        self.window.drift_current_image_manually()
        self.assertEqual(self.places(item_id), [(10, 15), (10, 15), (14, 9), (16, 6)])
        np.testing.assert_allclose(self.window._manual_drift_state(item_id)["anchor_physical"], (2000.0, 1300.0))

    def test_an_axis_turned_round(self) -> None:
        # Set scaling says that the rows are the same: the anchor of row 10
        # follows to y = 1.3. Seen from the axis alone, the rows may have been
        # turned with it, and the anchor is given up.
        item_id, display = self.open_spots()
        self.point_at_spot(item_id, display, 0)
        self.window.set_manual_drift_anchor()
        stack = self.window.experiment.get(item_id).stack
        old = (stack.x_coords.copy(), stack.y_coords.copy())
        for new_axes in ((old[0], old[1][::-1]), old):  # and back; told twice, it moves once
            for _time in range(2):
                self.window._rescale_manual_drift(item_id, old, new_axes)
            anchor = self.window._manual_drift_states[item_id]["anchor_physical"]
            np.testing.assert_allclose(anchor, (1.5, 1.3 if new_axes is not old else 1.0))
        turned = stack.data_array.assign_coords(y=old[1][::-1])
        self.window.experiment.update_stack(item_id, ImageStack.from_xarray(turned, name="spots"), update_name=False)
        self.assertIsNone(self.window._manual_drift_state(item_id)["anchor_physical"])

    def test_so_does_the_start_of_linear_drift(self) -> None:
        item_id, display = self.open_spots()
        self.point_at_spot(item_id, display, 0)
        self.window.linear_manual_drift()
        self.in_nm(item_id)
        self.point_at_spot(item_id, display, 3)
        self.window.linear_manual_drift()
        self.assertEqual(self.places(item_id), [(10, 15)] * 4)

    def test_a_start_on_a_layer_that_is_gone_is_given_up(self) -> None:
        # The second press ended in an error: "outside the stack".
        item_id, display = self.open_spots()
        self.point_at_spot(item_id, display, 3)
        self.window.linear_manual_drift()
        item = self.window.experiment.get(item_id)
        self.window.script_session.replace(item, item.stack.data_array.isel(z=slice(0, 3)))
        for layer in (0, 2):  # the start anew, and the end
            self.point_at_spot(item_id, display, layer)
            self.window.linear_manual_drift()
        self.assertEqual(self.places(item_id), [(10, 15)] * 3)


class SavedDrift(MainWindowTestCase):
    def test_a_stack_is_not_moved_by_its_own_corrections_again(self) -> None:
        # Apply saved lights up after Drift, for the stack just corrected:
        # pressed, it moved every layer as far again.
        window = self.window
        scene = gaussian_filter(np.random.default_rng(1).normal(size=(60, 64)), 2)
        drifting = np.stack([np.roll(scene, 2 * layer, axis=1)[8:52, 8:56] for layer in range(3)])
        ids = [window.add_stack_to_experiment(ImageStack(drifting, name=name)) for name in ("cp", "cm")]
        window.display_experiment_item(ids[0])
        window._set_active_window(ids[0])
        window.run_alignment()
        self.assertTrue(self._wait_until(lambda: not window._alignment_running))
        corrected = window.experiment.get(ids[0]).stack.data.copy()
        self.assertTrue(window.processing.btn_apply_saved_drift.isEnabled())
        window.processing.btn_apply_saved_drift.click()
        np.testing.assert_array_equal(window.experiment.get(ids[0]).stack.data, corrected)
        self.assertIn("cp has these corrections already", window.statusBar().currentMessage())
        # Its partner takes them.
        window.display_experiment_item(ids[1])
        window._set_active_window(ids[1])
        window.workspace.reveal_node("dataset", ids[0])
        window.processing.btn_apply_saved_drift.click()
        np.testing.assert_allclose(
            window.experiment.get(ids[1]).stack.data[:, 4:-4, 8:-8], np.stack([drifting[0]] * 3)[:, 4:-4, 8:-8], atol=0.01
        )

    def test_the_history_names_the_interpolation_of_a_turn(self) -> None:
        # Preferences say cubic, for shifts; a turn is always linear, and the
        # history of Apply saved said 3.
        window = self.window
        Preferences(interpolation="cubic").save(window.settings)
        self.addCleanup(Preferences().save, window.settings)
        quarter = [[0.0, -1.0, 7.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # of an image of 8 x 8, exact
        for matrix, order in ((quarter, 1), ([[1.0, 0.0, -2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 3)):
            source = ImageStack(np.zeros((2, 8, 8)), name="source")
            source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
                "version": 2, "method": "correlation", "source_shape": [2, 8, 8],
                "shifts_yx": [[0.0, 0.0], [0.0, 2.0]], "transforms": [np.eye(3).tolist(), matrix],
                "models": ["translation", "translation"],
            }
            source_id = window.add_stack_to_experiment(source)
            data = np.random.default_rng(2).normal(size=(2, 8, 8)).astype(np.float32)
            target_id = window.add_stack_to_experiment(ImageStack(data, name="target"))
            window.display_experiment_item(target_id)
            window._set_active_window(target_id)
            with patch.object(window, "_selected_saved_drift_source", lambda i=source_id: window.experiment.get(i)):
                window.apply_selected_saved_drift()
            result = window.experiment.get(target_id).stack
            record = result.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(record["interpolation_order"], order)
            # Whole pixels both: each value where the matrix takes it from.
            expected = np.rot90(data[1], 1) if order == 1 else data[1][:, np.clip(np.arange(8) - 2, 0, 7)]
            np.testing.assert_allclose(result.data[1], expected, atol=1e-5)
            np.testing.assert_array_equal(result.data[0], data[0])


class RepeatProcessingTests(MainWindowTestCase):
    def turned_and_filtered(self, name: str, angle: float) -> str:
        """An image without FoVRot, turned and then filtered by the commands."""
        window = self.window
        raw = window.experiment.get(window.add_stack_to_experiment(self.image(name)))
        turned = window._save_derived_image(
            window._rotated_stack(raw, angle, False, in_place=False), name=f"{name}_rot", kind="rotated image"
        )
        settings = {"method": "average", "passes": 1}
        result = apply_image_filter(turned.stack, size=3, **settings)
        window._record_image_operation(
            result, turned, "apply_image_filter", matrix_size=3, apply_to="all_layers", current_layer=0, **settings
        )
        return window.experiment.update_stack(turned.item_id, result, update_name=False).item_id

    @staticmethod
    def image(name: str) -> ImageStack:
        return ImageStack(np.random.default_rng(0).normal(size=(1, 20, 30)), name=name)

    def test_repeated_images_lie_as_those_made_by_hand(self) -> None:
        # The second step was recorded as made on the images as they lay
        # before the first: the turn was forgotten, and Arrow map did not say
        # that two such images lie differently.
        repeated = []
        for name, angle in (("a", 30.0), ("b", 60.0)):
            source_id = self.turned_and_filtered(name, angle)
            raw_id = self.window.add_stack_to_experiment(self.image(f"{name}2"))
            made = self.window.repeat_steps(source_id, [0, 1], [raw_id])
            by_hand, again = (self.window.experiment.get(i).stack for i in (source_id, made[0]))
            np.testing.assert_allclose(again.data, by_hand.data, rtol=1e-6)
            for stack in (by_hand, again):
                self.assertAlmostEqual(image_frame(stack).turn, angle)
            repeated.append(again)
        self.assertIs(lie_alike(*repeated), False)


if __name__ == "__main__":
    unittest.main()
