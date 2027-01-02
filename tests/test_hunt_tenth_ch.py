"""Tenth hunt, CH: what the earlier hunts had not reached. Lists of datasets
that hold one name twice, the button Return presses, letters typed where no
field is, and tools whose dataset changed under them; each with values worked
out by hand."""

from __future__ import annotations

import ast
import os
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPoint, QRectF, Qt, QTimer
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProxyStyle,
    QPushButton,
    QStyle,
)

import pyathina
from pyathina import peak_fit as pf
from pyathina.arrow_map import ArrowMapSettings
from pyathina.calibrate_dialog import Calibration
from pyathina.figure_export import FigureLayout
from pyathina.fit_maps_dialog import StackChoice
from pyathina.history_macro import Written
from pyathina.macro_windows import HistoryContext
from pyathina.journals import JOURNALS
from pyathina.macros import Argument, Macro, Outcome
from pyathina.models import ImageStack
from pyathina.preferences import Preferences
from pyathina.profileviewer import SavedProfileWindow
from pyathina.text_export import Curve
from pyathina.ui_features import UserCommand
from pyathina.waves_dialogs import RedimensionDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def shown(combo: QComboBox) -> list[str]:
    return [combo.itemText(index) for index in range(combo.count())]


class SameNamesTests(MainWindowTestCase):
    """Folders run1 and run2 hold an image Fe each, run1 one called Co too."""

    def setUp(self) -> None:
        super().setUp()
        experiment = self.window.experiment
        self.folders = [experiment.create_folder(name) for name in ("run1", "run2")]
        self.fe1, self.co, self.fe2 = (
            self._add(name, folder) for name, folder in (("Fe", 0), ("Co", 0), ("Fe", 1))
        )
        self.window._refresh_browser()

    def _add(self, name: str, folder: int, data=None) -> str:
        data = np.arange(80.0).reshape(1, 8, 10) if data is None else data
        return self.window.experiment.add_stack(
            ImageStack(data, name=name), name=name, parent_id=self.folders[folder].folder_id
        ).item_id

    def _lists_of(self, command, *ids) -> list[list[str]]:
        """The lists of the dialog a command opens with ``ids`` selected."""
        lists: list[list[str]] = []

        def look(dialog) -> int:
            lists.extend(shown(combo) for combo in dialog.findChildren(QComboBox))
            return 0

        self.window.workspace.select_datasets(list(ids))
        with patch.object(QDialog, "exec", look):
            command()
        return lists

    def test_the_dialogs_that_ask_for_two_datasets(self) -> None:
        window, both = self.window, ["Fe [run1]", "Fe [run2]"]
        for command in (window.calculate_selected_xmcd, window.calculate_selected_image_expression,
                        window.combine_selected_as_complex):
            with self.subTest(command.__name__):
                self.assertEqual(self._lists_of(command, self.fe1, self.fe2)[:2], [both, both])
                self.assertEqual(self._lists_of(command, self.fe1, self.co)[:2], [["Fe", "Co"]] * 2)
        polar = self._lists_of(window.make_domain_polar_plot, self.fe1, self.fe2)[:2]
        self.assertEqual(
            polar, [["Fe [run1]  (1, 8, 10)", "Co  (1, 8, 10)", "Fe [run2]  (1, 8, 10)"]] * 2
        )

    def test_a_complex_dataset_is_named_after_the_datasets_alone(self) -> None:
        names = []
        self.window.workspace.select_datasets([self.fe1, self.fe2])
        with patch.object(QDialog, "exec", lambda dialog: names.append(dialog.name()) or 0):
            self.window.combine_selected_as_complex()
        self.assertEqual(len(names), 1)
        self.assertNotIn("[", names[0])

    def test_the_lists_of_the_windows(self) -> None:
        window = self.window
        window.show_rgb_composite([])
        composite = window.rgb_composite_window
        self.assertEqual(shown(composite.rows[0].combo), ["(none)", "Fe [run1]", "Co", "Fe [run2]"])
        choices = window._stxm_dataset_choices()
        self.assertEqual(choices, [("Fe [run1]", self.fe1), ("Co", self.co), ("Fe [run2]", self.fe2)])
        window.display_experiment_item(self.co)
        display = window.stack_display_windows[self.co]
        for listed in window._arrow_map_choices(display):
            self.assertEqual([name for _id, name in listed], ["Fe [run1]", "Co", "Fe [run2]"])
        window._set_active_window(self.co, display)
        window.show_angle_histogram()
        self.assertEqual(
            shown(window.angle_histogram_window.cmb_only), ["All pixels", "Fe [run1]", "Fe [run2]"]
        )
        window.display_experiment_item(self.fe1)
        window.display_experiment_item(self.fe2)
        window._refresh_window_menu()
        listed = [action.text() for action in window.window_menu.actions()]
        self.assertEqual([listed.count(name) for name in ("Co", "Fe [run1]", "Fe [run2]", "Fe")], [1, 1, 1, 0])
        # A dataset moved to another folder: its folder in the lists too.
        window.move_experiment_item(self.fe2, window.experiment.root_folder_id)
        self.assertEqual(shown(composite.rows[0].combo), ["(none)", "Fe [run1]", "Co", "Fe [root]"])
        # One of the two renamed: the names alone, as before.
        window.rename_experiment_item(self.fe2, "Fe2")
        self.assertEqual(shown(composite.rows[0].combo), ["(none)", "Fe", "Co", "Fe2"])

    def test_datasets_named_in_tables_and_messages(self) -> None:
        window = self.window
        small = self._add("Fe small", 1, np.zeros((1, 6, 7)))
        rows = []

        def look(dialog) -> int:
            rows.extend(dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount()))
            return 0

        with patch.object(QDialog, "exec", look):
            window.set_equal_lateral_dimensions([self.fe1, self.fe2, small])
        self.assertEqual(rows, ["Fe [run1]", "Fe [run2]", "Fe small"])
        texts = []
        with patch.object(
            QDialog, "exec",
            lambda dialog: texts.append((dialog.layout().itemAt(0).widget().text(), dialog.edit_name.text())) or 0,
        ):
            window.combine_stacks_to_4d([self.fe1, self.fe2])
        self.assertIn("Fe [run1], Fe [run2]", texts[0][0])
        self.assertEqual(texts[0][1], "Fe_4D")  # named after the dataset

    def test_saved_profiles_of_one_name(self) -> None:
        # One image's profile saved in both folders: the overview's lists and
        # the graphs offered by Append to graph.
        window = self.window
        window.display_experiment_item(self.co)
        display = window.stack_display_windows[self.co]
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (1.0, 1.0, 3.0, 3.0)})
        window._set_active_window(self.co, display)
        window.plot_z_profile(source_display=display)
        for folder in self.folders:
            window.experiment.set_current_folder(folder.folder_id)
            window.z_profile_window.btn_save_profile.click()
        saved = [item for item in window.experiment.items() if item.profile is not None]
        self.assertEqual([item.name for item in saved], ["Co_zprof", "Co_zprof"])
        window.show_saved_profiles_overview(self.co)
        overview = window.saved_profile_overview_windows[self.co]
        selector = overview.operation_selectors["z_profile"]
        self.assertEqual(shown(selector), ["Co_zprof [run1]", "Co_zprof [run2]"])
        for item in saved:
            window.display_experiment_item(item.item_id)
        graphs = [label for label, _window in window._profile_append_graph_targets()]
        for folder in ("run1", "run2"):
            self.assertIn(f"Saved profile - Co_zprof [{folder}]", graphs)
        # One of them moved: the open overview says so.
        window.move_experiment_item(saved[1].item_id, window.experiment.root_folder_id)
        self.assertEqual(
            shown(overview.operation_selectors["z_profile"]), ["Co_zprof [run1]", "Co_zprof [root]"]
        )

    def test_the_waves_of_redimension(self) -> None:
        dialog = RedimensionDialog(self.window._waves_context())
        self.addCleanup(dispose, dialog)
        dialog.add([self.window.experiment.get(item_id) for item_id in (self.fe1, self.co, self.fe2)])
        names = [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())]
        self.assertEqual(names, ["Fe [run1]", "Co", "Fe [run2]"])

    def test_sets_and_stacks_for_fit_maps(self) -> None:
        window = self.window
        for folder in (0, 1):
            cube = self._add("cube", folder, np.ones((9, 8, 10)))
            for x0 in (1.0, 4.0):
                window.display_experiment_item(cube)
                display = window.stack_display_windows[cube]
                display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (x0, 1.0, 2.0, 2.0)})
                window._set_active_window(cube, display)
                window.plot_z_profile(source_display=display)
                window.z_profile_window.btn_save_profile.click()
        areas = [entry.name for entry in window._spectrum_sets() if entry.kind == "areas"]
        self.assertEqual(areas, ["cube [run1] · 2 areas", "cube [run2] · 2 areas"])
        model = pf.FitModel()
        model.fit_range = (-1.0, 20.0)
        with patch.object(window, "_fit_map_energies", lambda _window, item: item.stack.z_coords):
            stacks = window._fit_map_stacks(SimpleNamespace(_x_label=""), model)  # a fit on no energies by name
        self.assertEqual([stack.label for stack in stacks], ["cube [run1]", "cube [run2]"])
        self.assertEqual([stack.name for stack in stacks], ["cube", "cube"])  # names the maps' folder

    def test_saved_fits_of_one_name(self) -> None:
        # Quantify lists the fits by the names of their datasets.
        energy = xr.DataArray(np.linspace(280.0, 290.0, 51), dims=("energy",), attrs={"units": "eV"})
        model = pf.FitModel(background="none")
        model.fit_range = (280.0, 290.0)
        for folder in self.folders:
            record = {"kind": pf.FIT_KIND, "model": pf.model_to_record(model), "fit_id": folder.name}
            wave = xr.DataArray(np.ones(51), dims=("energy",), coords={"energy": energy})
            wave.attrs["pyathina_profile_operation"] = {
                "operation": "peak_fit", "curve": "fit", pf.PEAK_FIT_METADATA_KEY: record,
            }
            self.window.experiment.add_profile(wave, name="C1s_fit", kind="line profile", parent_id=folder.folder_id)
        self.assertEqual(
            [entry.name for entry in self.window._quantify_fits()], ["C1s_fit [run1]", "C1s_fit [run2]"]
        )


def dialog_classes() -> dict[str, str]:
    """Every dialog class of athina, with its module, read from the source: a
    class that only other dialogs are made from is none."""
    bases: dict[str, tuple[str, list[str]]] = {}
    for path in sorted(Path(pyathina.__file__).parent.glob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef):
                bases[node.name] = (path.stem, [ast.unparse(base) for base in node.bases])

    def is_dialog(name: str) -> bool:
        return name == "QDialog" or name in bases and any(is_dialog(base) for base in bases[name][1])

    made_from = {base for _module, names in bases.values() for base in names}
    return {
        name: module for name, (module, _bases) in bases.items()
        if is_dialog(name) and name not in made_from
    }


class ButtonOrder(QProxyStyle):
    """The style of a platform whose dialogs have their buttons in another
    order (Cancel before OK on the Mac): the default button hangs on it."""

    def __init__(self, layout: QDialogButtonBox.ButtonLayout) -> None:
        super().__init__("fusion")
        self._layout = layout.value

    def styleHint(self, hint, option=None, widget=None, returnData=None) -> int:  # noqa: N802, N803
        if hint == QStyle.StyleHint.SH_DialogButtonLayout:
            return self._layout
        return super().styleHint(hint, option, widget, returnData)


class DefaultButtonTests(MainWindowTestCase):
    """The button Return presses, while a field has the keys, is the one that
    does what the dialog is for. In five dialogs it was Cancel, and in Clean Up
    Experiment "Tick all" (2026-12-22)."""

    # Dialogs whose fields are live or where Return is the field's: none.
    NO_DEFAULT = {"ArrowMapDialog", "MarkdownGuide", "MeasurementPanel", "MetadataDialog", "PatternGuide", "SaveProgressDialog"}
    # They change or remove what is there: Return leaves it.
    CANCEL = {"LateralSizeDialog", "RemoveUserDataDialog"}

    def _arguments(self) -> dict[str, tuple[tuple, dict]]:
        """What each dialog is made with; those not named take a stack."""
        window = self.window
        ids = [
            window.add_stack_to_experiment(ImageStack(np.arange(960.0).reshape(12, 8, 10), name=name))
            for name in ("s", "s2")
        ]
        items = [window.experiment.get(item_id) for item_id in ids]
        stack = items[0].stack
        model = pf.FitModel(components=[pf.Component(name="C 1s", shape="gaussian")])
        commands = list(window._commands.values())
        waves = (window._waves_context(),)
        profile = xr.DataArray(np.ones(9), dims=("energy",))
        shown = window.display_experiment_item(ids[0])
        graph = SavedProfileWindow(
            "p", "p", [0.0, 1.0], [0.0, 1.0], x_label="x", y_label="y", profile_type="z profile", source_name="s"
        )
        self.addCleanup(dispose, graph)
        graph.show_curves_dialog("main")
        return {
            "AxisDialog": ((graph.graph_look,), {}),
            "CurvesDialog": ((graph,), {}),
            "ErrorBarsDialog": ((graph.curves_dialog,), {}),
            "TextDialog": ((graph.graph_look,), {}),
            "ImageCalculationDialog": (tuple(items), {}),
            "ArrowMapDialog": (("s", [("a", "s")], [("a", "s")], ArrowMapSettings(angle_item_id="a")), {}),
            "ChoiceDialog": (("Partition", "Of", (("Every layer", True), ("Only the layer shown", True))), {}),
            "CalibrateDialog": (("C1s", [("C 1s", 285.2, 0.01)]), {"dataset_name": "C1s"}),
            "ExtractComplexDialog": (("s",), {}),
            "CombineComplexDialog": ((items,), {}),
            "PhaseRampDialog": (("s",), {}),
            "MarkdownGuide": ((), {}),
            "PatternGuide": ((), {}),
            "PictureDialog": (("![Picture 1](picture-1.png)",), {}),
            "MetadataDialog": ((items[0],), {}),
            "FolderNoteDialog": ((window.experiment.create_folder("scan"), "root/scan"), {}),
            "DomainPolarDialog": ((items,), {}),
            "SaveProgressDialog": (("s.h5",), {}),
            "CleanupExperimentDialog": (
                ([{"name": "s", "path": "root/s", "size_mb": 2.0, "shape": "8", "displayed": False, "item_id": "a"}], 1.0),
                {},
            ),
            "DatasetImageExportDialog": ((Path("s"),), {"stack_size": 12}),
            "ExportFigureDialog": ((Path("s"),), {"title": "Figure 1", "size_mm": (86.0, 80.0)}),
            "ExportProfilesDialog": (([Curve("s", profile)],), {"folder": Path("s")}),
            "JournalDialog": ((JOURNALS[0], 86.0), {}),
            "FigureNameDialog": (("Figure 1", []), {}),
            "ExportGraphicsDialog": ((Path("s"),), {
                "window_size_pt": (400.0, 300.0), "window_font_pt": 12.0, "square_pixels": True,
                "measure": lambda _settings: FigureLayout(
                    400.0, 300.0, QRectF(0, 0, 400, 300), QRectF(50, 10, 340, 250), 96.0
                ),
            }),
            "FitMapsDialog": ((model, [StackChoice("a", "s", (12, 8, 10))]), {"trial": lambda *_args: ""}),
            "HDF5ImportProfileDialog": ((), {}),
            "LateralSizeDialog": (([("s", (10, 8)), ("s2", (9, 8))],), {}),
            "LineCalibrationDialog": ((1.0,), {}),
            "DistanceCalibrationDialog": ((1.0, 1.0), {}),
            "MomentMapsDialog": ((("cp", "cm"), (64, 64), "split"), {"folder": "maps"}),
            "CombineChunksDialog": ((["s", "s2"],), {}),
            "XMCDSourceDialog": ((items,), {"title": "XMC(L)D"}),
            "ElementLineDialog": ((), {}),
            "PreferencesDialog": ((Preferences(),), {}),
            "FormulaDialog": (([("w1", "a"), ("w2", "b")],), {}),
            "SmoothingDialog": ((), {}),
            "ReportDialog": ((), {}),
            "TableImportDialog": ((), {}),
            "RepeatProcessingDialog": (([("a", "s", [])], [("b", "s2")]), {}),
            "SaveGraphDialog": (((), "s"), {}),
            "RegionStatisticsDialog": (("mean 1",), {}),
            "MeasurementPanel": ((), {}),
            "CommandPaletteDialog": ((commands, set(), []), {}),
            "MacroDialog": (
                (Macro("f", 1, "What it does.", "f(n=1)", "def f(n=1): pass\n"), [Argument("n", "whole", 1)], window._macro_context()),
                {},
            ),
            "HistoryDialog": ((
                HistoryContext(
                    [("a", "s")], "a", lambda *_: Written("f", "def f(): pass\n", []), lambda *_: (True, ""), lambda _name: "",
                ),
                ["f"],
            ), {}),
            "StartVoltagesDialog": ((3, [702.0, 706.0, 710.0]), {}),
            "RemoveUserDataDialog": (("2 notebooks",), {}),
            "ScanNotesDialog": (("/data/beamtime", []), {}),
            "MacroResults": (
                ("f", [Outcome("a"), Outcome("b", error="no")]), dict.fromkeys(("show_dataset", "show_line", "again"), print),
            ),
            "ShortcutEditorDialog": ((commands[:3], {}, {}), {}),
            "UpdateWindow": ((), {}),
            "WindowTitleDialog": ((shown,), {}),
            "ZProfileScaleDialog": ((), {"point_count": 9, "start": 0.0, "step": 1.0, "end": 8.0}),
            "ChangeScalingDialog": ((*waves, [], lambda _scalings: ""), {}),
            **dict.fromkeys(
                (
                    "MakeWavesDialog", "DuplicateWavesDialog", "ConcatenateDialog", "SplitWaveDialog",
                    "RedimensionDialog", "InsertPointsDialog", "DeletePointsDialog", "RotateWavesDialog",
                    "UnwrapWavesDialog", "RenameWaveDialog", "KillWavesDialog", "ComposeExpressionDialog",
                ),
                (waves, {}),
            ),
            "": ((stack,), {}),
        }

    # The words on those buttons; "Close" where a window only shows something.
    DOES_IT = (
        "OK", "Save", "Apply", "Do It", "Shift", "Convert", "Fit all", "Make maps", "Extract", "Combine",
        "Remove", "Run", "Proceed", "Repeat on", "Save note", "Copy", "Close", "Add to My Macros",
        "Send E-mail", "Import", "Export",
    )

    def _check_every_dialog(self, order: QDialogButtonBox.ButtonLayout) -> None:
        arguments = self._arguments()
        self.addCleanup(self.app.setStyle, self.app.style().objectName())
        self.app.setStyle(ButtonOrder(order))
        for name, module in dialog_classes().items():
            with self.subTest(name):
                made_with, options = arguments.get(name, arguments[""])
                dialog = getattr(import_module(f"pyathina.{module}"), name)(*made_with, **options)
                self.addCleanup(dispose, dialog)
                if name == "UpdateWindow":
                    dialog.show_check_failed("No network.")
                dialog.show()
                default = [
                    button.text().replace("&", "") for button in dialog.findChildren(QPushButton)
                    if button.isDefault() and button.isVisible()
                ]
                dialog.done(0)
                if name in self.NO_DEFAULT:
                    self.assertEqual(default, [])
                elif name in self.CANCEL:
                    self.assertEqual(default, ["Cancel"])
                else:
                    self.assertEqual(len(default), 1)
                    self.assertTrue(default[0].startswith(self.DOES_IT + ("Try again",)), default)

    def test_return_presses_the_button_that_does_it_on_the_mac(self) -> None:
        self._check_every_dialog(QDialogButtonBox.ButtonLayout.MacLayout)

    def test_return_presses_the_button_that_does_it_on_windows(self) -> None:
        self._check_every_dialog(QDialogButtonBox.ButtonLayout.WinLayout)

    def test_a_typed_reference_and_return_calibrate(self) -> None:
        # The key itself, in the dialog's own loop.
        arguments, options = self._arguments()["CalibrateDialog"]
        dialog = import_module("pyathina.calibrate_dialog").CalibrateDialog(*arguments, **options)
        self.addCleanup(dispose, dialog)

        def type_it() -> None:
            dialog.spin_reference.setFocus()
            dialog.spin_reference.selectAll()
            QTest.keyClicks(dialog.spin_reference, "284.6")
            QTest.keyClick(dialog.spin_reference, Qt.Key.Key_Return)
            if dialog.isVisible():
                dialog.reject()

        QTimer.singleShot(0, type_it)
        self.assertEqual(dialog.exec(), QDialog.DialogCode.Accepted)
        self.assertAlmostEqual(dialog.shift(), 284.6 - 285.2)

    def test_return_in_the_clean_up_leaves_the_ticks(self) -> None:
        arguments, _options = self._arguments()["CleanupExperimentDialog"]
        entry = arguments[0][0]
        entries = [dict(entry, item_id=item_id, name=item_id) for item_id in ("keep", "old")]
        dialog = import_module("pyathina.experiment_dialogs").CleanupExperimentDialog(entries, 1.0)
        self.addCleanup(dispose, dialog)
        dialog.show()
        dialog.tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
        dialog.tree.setFocus()
        QTest.keyClick(dialog.tree, Qt.Key.Key_Return)
        self.assertEqual(dialog.checked_ids(), ["old"])

    def test_return_in_the_search_of_the_metadata_saves_no_note(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 4, 5)), name="s"))
        self.window.show_item_metadata(item_id)
        dialog = self.window.metadata_windows[item_id]
        dialog.metadata_view.search.setFocus()
        QTest.keyClicks(dialog.metadata_view.search, "shape")
        QTest.keyClick(dialog.metadata_view.search, Qt.Key.Key_Return)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(self.window.experiment.get(item_id).metadata, {})
        dialog.close_without_asking()


def islands(*places, size=(40, 50)) -> np.ndarray:
    """An image of 0 with squares of 8 x 8 px of 100 at (row, column)."""
    image = np.zeros(size)
    for row, column in places:
        image[row : row + 8, column : column + 8] = 100.0
    return image


class ChangedDatasetTests(MainWindowTestCase):
    """The dataset of a tool window is changed while the window is open."""

    def _add(self, data, name: str, *, z=None) -> str:
        array = ImageStack(np.asarray(data, dtype=float), name=name).data_array
        if z is not None:
            array = array.assign_coords(
                z=xr.DataArray(z, dims=("z",), attrs={"long_name": "Binding energy", "units": "eV"})
            )
        return self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))

    def _change(self, item_id: str, data, **coords) -> None:
        """Other values in the same dataset, as an operation in place gives."""
        window = self.window
        item = window.experiment.get(item_id)
        if item.profile is not None:
            item.profile = item.profile.copy(data=np.asarray(data))
        else:
            old = item.full_stack.data_array
            array = xr.DataArray(
                np.asarray(data, dtype=float), dims=old.dims, attrs=dict(old.attrs),
                coords={axis: old[axis] for axis in old.dims if old.sizes[axis] == np.shape(data)[old.dims.index(axis)]},
            ).assign_coords({axis: (axis, values) for axis, values in coords.items()})
            item = window.experiment.update_stack(
                item_id, ImageStack.from_xarray(array, name=item.name), update_name=False, whole=True
            )
        window._refresh_views_of_item(item)
        window._refresh_browser()

    def _new(self, before: set) -> list:
        return [item for item in self.window.experiment.items() if item.item_id not in before]

    def _ids(self) -> set:
        return {item.item_id for item in self.window.experiment.items()}

    # ------------------------------------------------- the image tools
    def test_particles_are_those_of_the_present_values(self) -> None:
        # Flattened after the window was opened, the image had 4 particles;
        # Update went on finding the 1 of before (2026-12-22).
        window = self.window
        one, three = islands((6, 6)), islands((6, 6), (6, 30), (25, 18))
        item_id = self._add([one, one], "img")
        window.display_experiment_item(item_id)
        window._set_active_window(item_id, window.stack_display_windows[item_id])
        window.open_particle_analysis()
        tool = window.particle_analysis_windows[0]
        tool.spin_layer.setValue(1)
        self.assertEqual(len(tool.result.measurements), 1)
        self._change(item_id, [one, three])
        tool.btn_update.click()
        self.assertEqual([row["area_px"] for row in tool.result.measurements], [64] * 3)
        self.assertIn("The dataset changed", tool.status.text())
        # Save alone takes them too, also of fewer layers, under the name the
        # dataset has now.
        self._change(item_id, [islands((6, 6), (25, 18))])
        window.rename_experiment_item(item_id, "img2")
        before = self._ids()
        tool.btn_save.click()
        saved, = self._new(before)
        self.assertEqual(saved.name, "img2_particles")
        self.assertEqual(int(np.max(saved.stack.data)), 2)
        self.assertEqual(tool.spin_layer.maximum(), 0)
        # Complex by now: no longer what the window works on.
        with patch.object(QMessageBox, "warning") as warned:
            self._change_to_complex(item_id)
            tool.btn_update.click()
        self.assertIn("open it on the dataset again", warned.call_args[0][2])
        self.assertIsNone(tool.result)

    def _change_to_complex(self, item_id: str) -> None:
        item = self.window.experiment.get(item_id)
        array = item.full_stack.data_array.copy(data=item.full_stack.data + 1j)
        self.window.experiment.update_stack(
            item_id, ImageStack.from_xarray(array, name=item.name), update_name=False, whole=True
        )

    def test_a_tool_stays_on_its_chunk(self) -> None:
        window = self.window
        one, two = islands((6, 6)), islands((6, 6), (6, 30))
        item_id = self._add(np.stack([[one], [two], [one]]), "four")
        window.experiment.get(item_id).chunk_index = 1
        window.workspace.select_datasets([item_id])
        window.open_particle_analysis()
        tool = window.particle_analysis_windows[0]
        self.assertEqual(len(tool.result.measurements), 2)
        window.experiment.get(item_id).chunk_index = 0  # another one is shown
        tool.btn_update.click()
        self.assertEqual(len(tool.result.measurements), 2)
        self._change(item_id, np.stack([[one], [islands((6, 6), (6, 30), (25, 18))], [one]]))
        tool.btn_update.click()
        self.assertEqual(len(tool.result.measurements), 3)

    def test_the_background_is_that_of_the_present_values(self) -> None:
        window = self.window
        rng = np.random.default_rng(0)
        data = 100.0 + np.outer(np.arange(4.0), np.ones(80)).reshape(4, 8, 10) + rng.normal(0, 0.1, (4, 8, 10))
        item_id = self._add(data, "img")
        window.workspace.select_datasets([item_id])
        window.open_pca_background()
        tool = window.pca_background_windows[0]
        tool.update_preview_synchronously()
        self._change(item_id, data + 1000.0)
        before = self._ids()
        tool.btn_save_background.click()  # of the old values: nothing saved
        self.assertEqual(self._new(before), [])
        self.assertIn("Nothing saved: the dataset changed", tool.status.text())
        self.assertFalse(tool.btn_save_background.isEnabled())
        np.testing.assert_allclose(tool.source_item.image, data[tool.current_layer] + 1000.0)
        tool.update_preview_synchronously()
        tool.btn_save_background.click()
        tool.btn_save_corrected.click()
        parts = {item.name: item.stack.data for item in self._new(before)}
        self.assertEqual(sorted(parts), ["img_rpca_background", "img_rpca_foreground"])
        # Background and foreground are the parts of the image it is now.
        np.testing.assert_allclose(sum(parts.values()), data + 1000.0, atol=1e-2)

    def test_the_filtered_image_is_that_of_the_present_values(self) -> None:
        window = self.window
        rows = np.cos(2 * np.pi * 4 * np.arange(32.0) / 32)[:, None] * np.ones(48)
        item_id = self._add([10.0 + rows], "img")
        window.workspace.select_datasets([item_id])
        window.open_fft_filter()
        tool = window.fft_filter_windows[0]
        # The mask takes away the period of 8 px (0.125 per px) along y.
        tool._finish_shape({"type": "rectangle", "bounds": [-0.01, 0.11, 0.01, 0.14]})
        tool.btn_apply.click()
        self._change(item_id, [500.0 + 3.0 * rows])
        before = self._ids()
        tool.btn_save.click()
        saved, = self._new(before)
        np.testing.assert_allclose(saved.stack.data, 500.0, atol=1e-9)
        self.assertEqual(len(tool._shapes), 1)
        # With other axes the mask lies on other frequencies: to draw again.
        self._change(item_id, [500.0 + 3.0 * rows], y=0.05 * np.arange(32.0))
        before = self._ids()
        tool.btn_apply.click()
        self.assertIn("Draw the mask again", tool.status.text())
        self.assertFalse(tool.btn_save.isEnabled())
        self.assertEqual((tool._shapes, self._new(before)), ([], []))

    # ------------------------------------------- the windows that keep it
    def _curve(self, name: str, folder=None, height: float = 1000.0) -> str:
        energy = xr.DataArray(
            np.linspace(280.0, 290.0, 101), dims=("energy",), attrs={"long_name": "Binding energy", "units": "eV"}
        )
        profile = xr.DataArray(
            100.0 + height * np.exp(-((energy.values - 285.0) / 0.6) ** 2),
            dims=("energy",), coords={"energy": energy}, attrs={"units": "counts"},
        )
        item = self.window.experiment.add_profile(
            profile, name=name, kind="spectrum",
            parent_id=folder.folder_id if folder is not None else self.window.experiment.root_folder_id,
        )
        self.window._refresh_browser()
        return item.item_id

    def _tools_on(self, graph) -> tuple:
        window = self.window
        window.open_peak_fit(graph, "line")
        window.open_profile_baseline_subtraction(graph, "line")
        window.open_xps_background_subtraction(graph, "line")
        return window.peak_fit_windows[-1], window.profile_baseline_windows[-1], window.xps_background_windows[-1]

    def _say_changed(self, tools) -> list[bool]:
        return [tool.lbl_changed.isVisibleTo(tool) for tool in tools]

    def test_fits_and_baselines_say_that_the_spectrum_was_changed(self) -> None:
        window = self.window
        item_id = self._curve("C1s")
        window.display_experiment_item(item_id)
        tools = fit, baseline, background = self._tools_on(window._saved_profile_viewers_for_item(item_id)[0])
        # A note, another name or another folder are no other values.
        window.save_dataset_note(item_id, "sample A")
        window.rename_experiment_item(item_id, "C1s_a")
        window.move_experiment_item(item_id, window.experiment.create_folder("scan").folder_id)
        self.assertEqual(self._say_changed(tools), [False] * 3)
        old = np.array(window.experiment.get(item_id).profile.values)
        self._change(item_id, 2.0 * old)
        self.assertEqual(self._say_changed(tools), [True] * 3)
        for tool, name in zip(tools, ("Peak fitting", "Baseline", "Background")):
            self.assertIn(f"open {name} on it again", tool.lbl_changed.text())
        np.testing.assert_array_equal(fit._y, old)  # what is worked on stays
        # The record of what they save says so.
        fit.add_component("gaussian")
        before = self._ids()
        fit.save_fit()
        baseline._emit_subtracted()
        background._emit_subtracted()
        records = [item.profile.attrs["pyathina_profile_operation"] for item in self._new(before)]
        self.assertGreaterEqual(len(records), 4)
        for record in records:
            self.assertEqual(record["source_values"], "those the dataset had before it was changed")
        # The old values again (Restore from Backup): nothing to say.
        self._change(item_id, old.copy())
        self.assertEqual(self._say_changed(tools), [False] * 3)
        before = self._ids()
        baseline._emit_subtracted()
        self.assertNotIn(
            "source_values", self._new(before)[0].profile.attrs["pyathina_profile_operation"]
        )
        for tool in tools:
            tool.close()

    def test_a_curve_of_an_image_is_of_its_values_then(self) -> None:
        window = self.window
        energy = np.linspace(280.0, 290.0, 21)
        data = (100.0 + 1000.0 * np.exp(-((energy - 285.0) / 0.8) ** 2))[:, None, None] * np.ones((21, 12, 14))
        item_id = self._add(data, "stack", z=energy)
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        window._set_active_window(item_id, display)
        window.plot_z_profile(source_display=display)
        tools = fit, _baseline, _background = self._tools_on(window.z_profile_window)
        # Calibrated from the fit, the fit moves along; the others do not.
        calibration = Calibration(
            shift=0.4, reference="C 1s", reference_energy=285.4, line="C 1s", fitted_energy=285.0,
            apply_to="dataset", keep=True,
        )
        window.apply_calibration(fit, calibration)
        self.assertEqual(self._say_changed(tools), [False, True, True])
        fit.undo()
        self.assertEqual(self._say_changed(tools), [False] * 3)
        self._change(item_id, 0.5 * data)
        self.assertEqual(self._say_changed(tools), [True] * 3)
        self._change(item_id, data.copy())
        self.assertEqual(self._say_changed(tools), [False] * 3)
        for tool in tools:
            tool.close()

    def test_a_spectrum_of_a_set_shown_again_has_the_new_values(self) -> None:
        window = self.window
        folder = window.experiment.create_folder("scan")
        first, second = (self._curve(name, folder) for name in ("a", "b"))
        window.display_experiment_item(first)
        window.open_peak_fit(window._saved_profile_viewers_for_item(first)[0], "line")
        fit = window.peak_fit_windows[-1]
        self.addCleanup(fit.close)
        self.assertTrue(fit.set_bar.choose(f"folder:{folder.folder_id}"))
        self.assertEqual(fit.member_id, first)
        fit.add_component("gaussian")
        fit.run_fit()
        height = fit.model.components[0].height.value
        self._change(first, 2.0 * np.array(window.experiment.get(first).profile.values))
        self.assertIn("show another spectrum of the set", fit.lbl_changed.text())
        notes = {row[0]: row[1][-1] for row in fit.set_results()[1]}
        self.assertEqual(notes[first], "fitted before the spectrum was changed")
        fit.set_bar.show_item(second)
        self.assertEqual(self._say_changed([fit]), [False])
        # Back: its new values, and the fit of the old as the start only.
        fit.set_bar.show_item(first)
        self.assertEqual(self._say_changed([fit]), [False])
        self.assertAlmostEqual(float(fit._y.max()), 2200.0)
        self.assertFalse(fit._fitted)
        self.assertAlmostEqual(fit.model.components[0].height.value, height)
        fit.run_fit()
        self.assertEqual({row[0]: row[1][-1] for row in fit.set_results()[1]}[first], "")


class LetterKeyTests(MainWindowTestCase):
    """The letters of the manual's list of shortcuts run commands on images,
    graphs and in the Data Browser, and are typed where something takes
    letters: "nan" over a cell of Edit data averaged the stack and turned
    Square image on and off (2026-12-22)."""

    # docs/basics/shortcuts.rst
    LETTERS = "ZXLPIADBRSN"
    SHIFTED = "XDBRFEOSLC"

    def setUp(self) -> None:
        super().setUp()
        self.window.show()
        self.item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((3, 8, 10)), name="s"))
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.ran: list[str] = []
        for patched in (
            patch.object(self.window, "run_command", lambda command_id: self.ran.append(command_id)),
            patch.object(UserCommand, "is_enabled", lambda _command: True),
        ):
            patched.start()
            self.addCleanup(patched.stop)

    def _type(self, widget, keys: str, modifier=Qt.KeyboardModifier.NoModifier) -> list[str]:
        """The commands run by keys pressed while ``widget`` has the focus."""
        def has_the_keys() -> bool:
            widget.window().activateWindow()
            widget.setFocus()
            return QApplication.focusWidget() is widget

        self.assertTrue(self._wait_until(has_the_keys), QApplication.focusWidget())
        self.ran.clear()
        for key in keys:
            text = key if modifier == Qt.KeyboardModifier.ShiftModifier else key.lower()
            QApplication.sendEvent(
                widget, QKeyEvent(QEvent.Type.KeyPress, Qt.Key[f"Key_{key}"].value, modifier, text)
            )
        return list(self.ran)

    def test_the_letters_of_the_manual_run_on_images_and_in_the_data_browser(self) -> None:
        shift = Qt.KeyboardModifier.ShiftModifier
        by_key = self.window._shortcut_to_commands
        wanted = [by_key[key][0] for key in self.LETTERS], [by_key[f"Shift+{key}"][0] for key in self.SHIFTED]
        # R shows and hides the image's own contrast panel, without a command.
        on_image = [command for command in wanted[0] if command != "range_panel"]
        view = self.display.viewer
        view.set_selection_geometry({"type": "rectangle", "bounds": (1.0, 1.0, 3.0, 2.0)})
        panel = self.display.btn_hist.isChecked()
        self.assertEqual((self._type(view, self.LETTERS), self._type(view, self.SHIFTED, shift)), (on_image, wanted[1]))
        self.assertNotEqual(self.display.btn_hist.isChecked(), panel)
        self.window.plot_z_profile(source_display=self.display)
        for widget in (self.window.z_profile_window.plot_widget, self.window.workspace.data_tree):
            self.assertEqual((self._type(widget, self.LETTERS), self._type(widget, self.SHIFTED, shift)), wanted)

    def test_letters_are_typed_into_tables_lists_and_menus(self) -> None:
        window = self.window
        window.show_data_editor(self.item_id)
        editor = window._data_editors[self.item_id]
        table = editor.table
        table.setCurrentIndex(table.model().index(0, 0))
        self.assertEqual(self._type(table, "N"), [])
        typing = QApplication.focusWidget()
        self.assertIsInstance(typing, QLineEdit)  # the cell is being edited
        self.assertEqual(self._type(typing, "AN"), [])
        QTest.keyClick(typing, Qt.Key.Key_Escape)  # nothing to ask on closing
        editor.close()
        window.show_item_metadata(self.item_id)
        dialog = window.metadata_windows[self.item_id]
        self.assertEqual(self._type(dialog.metadata_view.tree, self.LETTERS), [])
        # ⌘ keys are commands there as everywhere.
        self.assertEqual(
            self._type(dialog.metadata_view.tree, "M", Qt.KeyboardModifier.ControlModifier),
            ["minimize_window"],
        )
        dialog.close_without_asking()

    def test_no_command_runs_behind_an_open_menu(self) -> None:
        menu = QMenu(self.display)
        menu.addAction("Zoom")
        self.addCleanup(dispose, menu)
        menu.popup(self.display.mapToGlobal(QPoint(20, 20)))
        self.assertTrue(self._wait_until(lambda: QApplication.activePopupWidget() is menu))
        self.ran.clear()
        for key in "ABN":
            QTest.keyClick(menu, Qt.Key[f"Key_{key}"])
        self.assertEqual(self.ran, [])
        menu.close()


class ZProfileTitleTests(MainWindowTestCase):
    def test_the_title_says_mean_or_sum(self) -> None:
        # It said "summed ROI intensity" of a mean too (2026-12-22).
        window = self.window
        item_id = window.add_stack_to_experiment(
            ImageStack(np.arange(3.0)[:, None, None] * np.ones((3, 8, 10)), name="s")
        )
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (1.0, 1.0, 3.0, 2.0)})
        window._set_active_window(item_id, display)
        combo = window.processing.cmb_zprofile_stat
        combo.setCurrentIndex(combo.findData("mean"))
        window.plot_z_profile(source_display=display)
        graph = window.z_profile_window

        def listed() -> list[str]:
            window._refresh_window_menu()
            return [action.text() for action in window.window_menu.actions() if "Z profile" in action.text()]

        # The last layer is 2, the area x 1 to 4 and y 1 to 3: 12 pixels.
        for statistic, last in (("mean", 2.0), ("sum", 24.0), ("mean", 2.0)):
            combo.setCurrentIndex(combo.findData(statistic))
            self.assertAlmostEqual(float(graph._y[-1]), last)
            title = f"Z profile ({statistic})"
            self.assertEqual((graph.windowTitle(), listed()), (title, [title]))
        # A title of the user's own stays; a curve kept without its record
        # (an older experiment) has no word for it.
        graph.set_own_title("Fe edge")
        combo.setCurrentIndex(combo.findData("sum"))
        self.assertEqual((graph.windowTitle(), graph.usual_title), ("Fe edge", "Z profile (sum)"))
        graph.set_own_title("")
        graph.set_profile([1.0, 2.0], [0.0, 1.0], (0.0, 0.0, 1.0, 1.0), "s")
        self.assertEqual(graph.windowTitle(), "Z profile")


if __name__ == "__main__":
    unittest.main()
