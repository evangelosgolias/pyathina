"""Other languages, number formats, names and texts (the tenth hunt,
22 December 2026)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unicodedata import normalize
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QPoint, QRectF, Qt
from PyQt6.QtGui import QTextDocument
from PyQt6.QtWidgets import QInputDialog, QLabel, QMessageBox, QProgressDialog, QToolTip

from pyathina.energy_calibration import energy_axis_kind
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.peak_fit_window import guess_axis_mode
from pyathina.plain_text import html_text, plain_label
from pyathina.ui_features import ElidedLabel, FormNoteLabel, ToastLabel
from pyathina.scripting import PyAthinaSession
from pyathina.source_files import without_repeats
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase
from tests.test_elmitec import _write_single_frame


class AccentTests(MainWindowTestCase):
    """The Mac's own programs store the å of a file name as an a and a ring."""

    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def image(self, name: str) -> Path:
        path = self.folder / name
        _write_single_frame(path, start_voltage=700.0, values=np.full((4, 5), 7))
        return path

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def test_load_id_finds_them(self) -> None:
        for number in range(4):
            name = f"PEEM-å7-{number}.dat"
            self.image(normalize("NFD", name) if number % 2 else name)
        self.window.workspace.root_edit.setText(str(self.folder))
        with patch("pyathina.app_loading.QInputDialog.getText", return_value=("å7", True)):
            self.window.load_id_stack_from_root()
        [item] = self.window.experiment.items()
        self.assertEqual(item.stack.n_images, 4)

    def test_a_dataset_named_after_such_a_file(self) -> None:
        path = self.image(normalize("NFD", "prov_å.dat"))
        self.window.load_workspace_paths([str(path)])
        self.window.load_workspace_paths([str(path)])
        self.assertEqual(self.names(), ["prov_å", "prov_å_0"])  # not one name twice
        workspace = self.window.workspace
        for typed in ("prov_å", normalize("NFD", "prov_å")):  # typed, or pasted from the Finder
            workspace.edit_tree_filter.setText(typed)
            shown = [
                item.name for item in self.window.experiment.items()
                if not workspace._browser_items[item.item_id].isHidden()
            ]
            self.assertEqual(shown, self.names())
        console = WaveConsole(PyAthinaSession(self.window.experiment), mode="igor")
        said = StringIO()
        with redirect_stdout(said):
            console.push("Print DimSize('prov_å', 0)")
        self.assertEqual(said.getvalue().split(), ["5"])

    def test_one_file_under_both_names_is_one(self) -> None:
        path = self.image("prov_å.dat")
        other = path.with_name(normalize("NFD", path.name))
        self.assertEqual(
            without_repeats([path, other, path]),
            [path] if other.exists() else [path, other],  # Linux tells the two apart
        )


class EnergyAxisNameTests(MainWindowTestCase):
    NAMES = {
        "binding": (
            "Bindungsenergie (eV)", "bindungsenergie", "Bindningsenergi (eV)", "Ενέργεια σύνδεσης (eV)",
            "ΕΝΕΡΓΕΙΑ ΣΥΝΔΕΣΗΣ", "Ενέργεια δέσμευσης (eV)", "B.E. (eV)", "B.E", "B. E. (eV)",
        ),
        "kinetic": (
            "Kinetische Energie (eV)", "Kinetisk energi (eV)", "Rörelseenergi (eV)", "Κινητική ενέργεια (eV)",
            "K.E. (eV)", "K. E. (eV)",
        ),
        "xas": ("Photonenergie (eV)", "Fotonenergi (eV)", "Ενέργεια φωτονίων (eV)"),
    }

    def test_german_swedish_and_greek(self) -> None:
        for kind, names in self.NAMES.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertEqual(energy_axis_kind(name), kind)
                    self.assertEqual(guess_axis_mode(name), kind)
        for name in ("Energie (eV)", "Energi (eV)", "Ενέργεια (eV)", "Bindungslänge (Å)", "b.e. (eV)", "N.B.E."):
            with self.subTest(name=name):  # say nothing, as "Energy (eV)"
                self.assertIsNone(energy_axis_kind(name))

    def test_background_starts_from_the_right_side(self) -> None:
        # A Tougaard background comes from the lines at lower binding energy:
        # with an axis named in German, from those at higher.
        energies = np.arange(80.0, 100.0, 0.25)
        values = 1.0 / (1.0 + (energies - 88.0) ** 2)
        found = []
        for name in ("Binding energy", "Bindungsenergie"):
            curve = xr.DataArray(
                values, dims=("x",), name=name,
                coords={"x": xr.DataArray(energies, dims=("x",), attrs={"long_name": name, "units": "eV"})},
            )
            item = self.window.experiment.add_profile(curve, name=name, kind="Text spectrum")
            self.window._refresh_browser()
            self.window.display_experiment_item(item.item_id)
            viewer = self.window._saved_profile_viewers_for_item(item.item_id)[0]
            self.assertTrue(self.window._is_xps_curve(viewer))  # Background… is in Process ▾
            self.window.open_xps_background_subtraction(viewer)
            background = self.window.xps_background_windows[-1]
            self.addCleanup(background.close)
            background.cmb_method.setCurrentIndex(background.cmb_method.findData("tougaard"))
            background._finish_refresh()
            self.assertIn("lower x", background.status_label.text())
            found.append(background._background)
        np.testing.assert_array_equal(*found)

    def test_calibrate_energy_is_offered(self) -> None:
        for name in ("Energie", "Energi", "Ενέργεια"):
            curve = xr.DataArray(
                np.arange(9.0), dims=("x",),
                coords={"x": xr.DataArray(np.arange(9.0), dims=("x",), attrs={"long_name": name})},
            )
            item = self.window.experiment.add_profile(curve, name=name, kind="Text spectrum")
            self.window._refresh_browser()
            self.window.display_experiment_item(item.item_id)
            [viewer] = self.window._saved_profile_viewers_for_item(item.item_id)
            self.assertTrue(self.window._is_energy_curve(viewer), name)


class ResultNameTests(MainWindowTestCase):
    def test_saved_curves_keep_greek_letters(self) -> None:
        # Two phases of a fit were saved as fit_-Fe2O3 and fit_-Fe2O3_0.
        x = np.linspace(700.0, 720.0, 21)
        curve = xr.DataArray(np.ones(21), dims=("x",), coords={"x": x}, name="Fe 2p")
        item = self.window.experiment.add_profile(curve, name="Fe 2p", kind="Text spectrum")
        self.window._refresh_browser()
        for name in ("fit_α-Fe2O3", "fit_γ-Fe2O3", "fit_background"):
            saved = self.window._save_saved_profile_operation(
                SimpleNamespace(item_id=item.item_id), x, np.ones(21), name, {"operation": "peak_fit"}, display=False,
            )
            self.assertEqual(saved.name, f"Fe 2p_{name}")


def shown(label: QLabel) -> str:
    """What a label shows of its text."""
    text, form = label.text(), label.textFormat()
    if form == Qt.TextFormat.PlainText or (form == Qt.TextFormat.AutoText and not Qt.mightBeRichText(text)):
        return text
    document = QTextDocument()
    document.setHtml(text)
    return document.toPlainText()


class PlainNameTests(MainWindowTestCase):
    # <I>, <s> and <b> are HTML; "T<TN" was cut off in titles and legends.
    NAMES = ("<I> 300 K", "R&D T<TN", "a<b>c", "Co &amp; Fe")

    def shown_in(self, window) -> str:
        return " | ".join(shown(label) for label in window.findChildren(QLabel))

    def test_graphs(self) -> None:
        x = np.linspace(700.0, 720.0, 21)
        items = []
        for name in self.NAMES:
            axis = xr.DataArray(x, dims=("x",), attrs={"long_name": name, "units": "a&b"})
            curve = xr.DataArray(np.sin(x), dims=("x",), coords={"x": axis}, attrs={"long_name": name}, name=name)
            items.append(self.window.experiment.add_profile(curve, name=name, kind="Text spectrum"))
        self.window._refresh_browser()
        for item, other in zip(items, items[1:] + items[:1]):
            self.window.display_experiment_item(item.item_id)
            viewer = self.window._saved_profile_viewers_for_item(item.item_id)[0]
            viewer.add_dropped_profile(other.item_id, other.name, x, np.cos(x))
            plot = viewer.plot_widget.getPlotItem()
            with self.subTest(name=item.name):
                self.assertEqual(plot.titleLabel.item.toPlainText(), item.name)
                self.assertEqual(
                    [label.item.toPlainText() for _sample, label in viewer.legend.items],
                    [f"w1 · {item.name}", f"w2 · {other.name}"],
                )
                axis = plot.getAxis("bottom")
                self.assertEqual(axis.label.toPlainText().strip(), f"{item.name} (a&b)")
                self.assertEqual(axis.labelText, f"{item.name} (a&b)")  # as the readers of it need it
                self.assertIn(f"Source: {item.name} |", shown(viewer.info_label))

    def test_panels_and_data_browser(self) -> None:
        for name in self.NAMES:
            values = np.arange(24.0).reshape(2, 3, 4)
            item_id = self.window.add_stack_to_experiment(ImageStack(values, name=name))
            self.window.display_experiment_item(item_id)
            tree = self.window.workspace.data_tree
            tree.setCurrentItem(self.window.workspace._browser_items[item_id])
            self.app.processEvents()
            with self.subTest(name=name):
                self.assertIn(f"Target: {name}", self.shown_in(self.window.processing))
                self.assertIn(f"selected: {name}", self.shown_in(self.window.processing))
                self.assertIn(f"{name}\n2 frame(s)", shown(self.window.workspace.preview_details))
                self.assertIn(f"Top window: {name}", self.shown_in(self.window.spaces_panel))

    def test_the_curves_menu(self) -> None:
        x = np.arange(5.0)
        curve = xr.DataArray(x, dims=("x",), coords={"x": x}, name="a")
        item = self.window.experiment.add_profile(curve, name="a", kind="Text spectrum")
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        [viewer] = self.window._saved_profile_viewers_for_item(item.item_id)
        viewer.add_dropped_profile("b", "XAS&XMCD", x, x)
        viewer._rebuild_profile_curve_menu()
        self.assertEqual([action.text() for action in viewer.curve_menu.actions()], ["w2 · XAS&&XMCD"])

    def test_a_question_where_qt_was_looked_into_before(self) -> None:
        # A script of the user's that had used Qt before it started athina:
        # Qt.mightBeRichText was missing then; every box raised an error and
        # showed the name without its <I>.
        script = (
            "from PyQt6.QtCore import Qt; Qt.Key\n"
            "from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox\n"
            "from pyathina import plain_text\n"
            "app = QApplication([]); plain_text.install(app)\n"
            "box = QMessageBox(QMessageBox.Icon.Question, 'athina', 'Delete <I> 300 K?')\n"
            "box.show(); app.processEvents()\n"
            "[text] = [w for w in box.findChildren(QLabel) if '<I>' in w.text()]\n"
            "print(text.textFormat().name)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
            cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual((done.returncode, done.stdout.split()), (0, ["PlainText"]), done.stderr[-2000:])

    def test_questions_and_tooltips(self) -> None:
        # Average and Delete Stack asked "Average ' 300 K', …".
        for name in self.NAMES:
            text = f"Average '{name}', then delete the stack?"
            boxes = (
                QMessageBox(QMessageBox.Icon.Question, "Average", text, QMessageBox.StandardButton.Yes, self.window),
                QInputDialog(self.window),
                QProgressDialog(text, "Stop", 0, 2, self.window),
            )
            boxes[1].setLabelText(text)
            for box in boxes:
                box.show()
                self.app.processEvents()
                with self.subTest(name=name, box=type(box).__name__):
                    self.assertIn(text, self.shown_in(box))
                box.close()
                box.deleteLater()
            QToolTip.showText(self.window.mapToGlobal(QPoint(5, 5)), name, self.window)
            [tip] = [widget for widget in self.app.topLevelWidgets() if widget.inherits("QTipLabel") and widget.isVisible()]
            self.assertEqual(shown(tip), name)
            QToolTip.hideText()
            tip.close()

    def test_text_written_as_html_stays_so(self) -> None:
        box = QMessageBox(QMessageBox.Icon.Information, "Sum rules", "m<sub>s</sub>", QMessageBox.StandardButton.Ok, self.window)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.show()
        self.app.processEvents()
        self.assertIn("ms", self.shown_in(box))
        box.close()
        box.deleteLater()

    def test_labels_for_names(self) -> None:
        for name in (*self.NAMES, "Ni L3 300 K"):
            labels = [plain_label(name), ElidedLabel(name), FormNoteLabel(name), ToastLabel()]
            labels[1].resize(500, 20)
            labels[3].show_message(name)
            for label in labels:
                self.assertEqual(shown(label), name)
                label.deleteLater()
            document = QTextDocument()
            document.setHtml(html_text(name))
            self.assertEqual(document.toPlainText(), name)
        self.assertEqual(html_text("Ni L₃ \"300 K\""), "Ni L₃ \"300 K\"")  # as it was

    def test_axis_label_with_a_style(self) -> None:
        axis = pg.AxisItem("left")
        axis.setLabel("I<sub>0</sub> & x", units="V", color="#ff0000")
        self.assertIn("color: #ff0000", axis.labelString())
        self.assertEqual(axis.label.toPlainText().strip(), "I<sub>0</sub> & x (V)")
        self.assertEqual((axis.labelText, axis.labelUnits), ("I<sub>0</sub> & x", "V"))
        axis.setLabel("Energy")
        self.assertEqual(axis.label.toPlainText().strip(), "Energy")


class MicrometreTests(MainWindowTestCase):
    """µ of a file (U+00B5) and μ of a Greek keyboard (U+03BC)."""

    def image(self, name: str, x_units: str, y_units: str) -> str:
        stack = ImageStack(np.random.default_rng(1).random((1, 12, 16)), name=name).with_linear_axis_ranges(
            x_range=(0.0, 8.0), y_range=(0.0, 6.0), axis_units={"x": x_units, "y": y_units}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        return item_id

    def test_places_go_from_one_image_to_the_other(self) -> None:
        window = self.window
        first, second = self.image("loaded", "µm", "µm"), self.image("typed", "μm", "um")
        displays = [window.stack_display_windows[item_id] for item_id in (first, second)]
        with patch.object(QMessageBox, "warning") as warning, patch.object(QMessageBox, "information") as information:
            window._set_active_window(first, displays[0])
            displays[0].viewer.plot.vb.setRange(xRange=(1.0, 3.0), yRange=(1.0, 2.5), padding=0.0)
            window.save_active_roi_view()
            window._set_active_window(second, displays[1])
            window.apply_saved_roi_view()
            self.assertIn("Applied saved view to typed", window.statusBar().currentMessage())
            window.apply_saved_roi_view(visible_only=True)
            self.assertIn("to 2 visible", window.statusBar().currentMessage())
            window._save_rect_roi(first, QRectF(1.0, 1.0, 3.0, 2.0), displays[0])
            window._apply_saved_rect_roi(second, displays[1])
            window._global_drift_reference = {"axis_units": {"x": "µm", "y": "µm"}, "point_physical": (2.0, 2.0)}
            self.assertIsNone(window._global_reference_compatibility_error(window.experiment.get(second)))
            window._link_views(first, second)
            window._unlink_other_units(first)  # as after Set scaling
            self.assertTrue(window._linked_views)
        warning.assert_not_called()
        information.assert_not_called()

    def test_other_units_are_still_refused(self) -> None:
        first, second = self.image("a", "µm", "µm"), self.image("b", "nm", "nm")
        self.window._set_active_window(first, self.window.stack_display_windows[first])
        self.window.save_active_roi_view()
        self.window._set_active_window(second, self.window.stack_display_windows[second])
        with patch.object(QMessageBox, "warning") as warning:
            self.window.apply_saved_roi_view()
        warning.assert_called_once()
