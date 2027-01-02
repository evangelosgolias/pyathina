"""Search Commands (⌘K) finds a command by what people in the field call it,
and Return runs only what was meant."""

from __future__ import annotations

import os
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit

from pyathina import command_search
from pyathina.app import MainWindow
from pyathina.app_commands import MENU_ACTIONS
from pyathina.app_subject_menus import Cmd, places
from pyathina.command_search import Entry
from pyathina.models import ImageStack
from pyathina.ui_features import CommandPaletteDialog, UserCommand, returns_count, returns_wait
from tests.main_window_case import MainWindowTestCase, place_asked_for
from tests.qt_cleanup import dispose

P = "button:processing."
SPECTRA = "button:one_d_operations."
# What people type with an image in front, and what Return runs.
QUERIES = {
    "flat field": P + "btn_normalize_by_image", "flat fields": P + "btn_normalize_by_image", "flatfield": P + "btn_normalize_by_image",
    "MCP": P + "btn_normalize_by_image", "normalize": P + "btn_normalize_by_image", "normalisation": P + "btn_normalize_by_image",
    "normalise by image": P + "btn_normalize_by_image", "I0": P + "btn_normalize_by_line", "I zero": P + "btn_normalize_by_line",
    "dark image": P + "btn_image_calculation", "subtract two images": P + "btn_image_calculation", "calculate": P + "btn_image_calculation",
    "divide": P + "btn_image_calculation", "background": "background", "background subtraction": "background", "drift": "auto_drift",
    "drift correction": "auto_drift", "align": "auto_drift", "alignment": "auto_drift", "aligned": "auto_drift", "registration": "auto_drift",
    "crop": P + "btn_partition_stack", "cropping": P + "btn_partition_stack", "spectrum": "z_profile", "XAS": "z_profile", "XANES": "z_profile",
    "IV curve": "z_profile", "z profiles": "z_profile", "zprofile": "z_profile", "XPS": "xps_profile", "xps profile": "xps_profile",
    "line profile": "line_profile", "line scan": "line_profile", "cross section": "line_profile", "dichroism": "xmcd", "XMCD": "xmcd",
    "XMC(L)D": "xmcd", "asymmetry": "xmcd", "XMLD": "xmld", "Néel vector": "xmld", "neel vector": "xmld", "domains": "domain_segmentation",
    "scale bar": "drawing_tools", "scalebar": "drawing_tools", "scale bars": "drawing_tools", "export figure": "export_graphics",
    "save as tiff": "action_export_image", "movie": "action_export_image", "average": "average", "averaging": "average", "averages": "average",
    "merge": P + "waves_buttons.concatenate", "denoise": "filter", "smoothing": "filter", "median": "filter", "hot pixels": "filter",
    "flip": "rotate_image", "mirror image": "rotate_image", "rotate": "rotate_image", "rotated": "rotate_image", "mask": "threshold",
    "optical density": "stxm_od", "thickness": "stxm_reference_fit", "particles": "particle_analysis", "vector map": "arrow_map",
    "mosaic": "stitch_images", "panorama": "stitch_images", "large map": "stitch_images", "tile": "stitch_images",
    "azimuth": "magnetization_map", "magnetization direction": "magnetization_map", "magnetization map": "magnetization_map",
    "dark mode": "action_preferences", "terminal": "action_python_console", "k-means": "spectral_pca", "kspace": "convert_angles_to_k",
    "ARPES": "convert_angles_to_k", "open example experiment": "action_open_example", "composite": "rgb_composite", "OD": "stxm_od",
    "crop to ROI": P + "btn_partition_stack", "image histogram": "range_panel", "FOV": "scaling", "μm per pixel": "scaling",
    "image profile": "line_profile", "make backup": "tip:backup", "zoom in": "tip:zoom", "zoom": "tip:zoom", "auto scale": "tip:autoscale",
    "change colormap": "tip:colormap", "grey scale": P + "btn_rgb_to_grayscale", "µm per pixel": "scaling", "pixel size": P + "waves_buttons.scaling",
    "tick marks": "tip:axis", "axis title": "graph_axes", "legend": "tip:axis",
    "superscript": "tip:axis", "greek letters": "tip:axis", "font size": "graph_text", "bold": "graph_text", "text color": "graph_text",
    "calibration": "tip:calibrate", "save": "action_save_experiment", "save as": "action_save_experiment_as", "open": "action_open_experiment",
    "import": "action_show_import", "load stack": "action_show_import", "history": "metadata", "ROI": P + "btn_draw_rectangle",
    "manual": "manual", "help": "manual", "sort by date": "tip:sort",
    "RGB": "rgb_composite", "trace": "z_profile", "image range": "range_panel",
    "graph": "tip:axis", "graph sliders": "linked_view", "link or unlink graph sliders": "linked_view", "same layer": "linked_view",
    "get settings": "save_display_defaults", "grab default": "save_display_defaults", "grab display range": "save_display_defaults",
    "set settings": "apply_display_settings", "apply settings": "apply_display_settings",
    "display selected datasets": "display",
}
# With a graph in front the same words are about its spectrum.
AT_A_GRAPH = {
    "smooth": SPECTRA + "operations_bar.btn_smoothing", "background": SPECTRA + "btn_background", "noise": SPECTRA + "operations_bar.btn_smoothing",
    "normalize": SPECTRA + "operations_bar.btn_normalize_average", "fit": "peak_fit", "peak fit": "peak_fit", "Fermi edge": "peak_fit",
    "crop": P + "btn_partition_stack", "average": "average", "save": "action_save_experiment", "calibrate": "tip:calibrate",
    "legend": "graph_legend", "axis range": "graph_axes", "axis title": "graph_axes", "limits": "graph_axes", "RGB": "rgb_composite",
    "trace": "z_profile", "savitzky golay": SPECTRA + "operations_bar.btn_smoothing",
}


class WordsTests(unittest.TestCase):
    def test_the_manual_has_the_places_that_tips_open(self) -> None:
        docs = Path(__file__).resolve().parents[1] / "docs"
        for tip, _text, address, _words in command_search.TIPS:
            page, _, label = address.partition("#")
            text = (docs / page.replace(".html", ".rst")).read_text(encoding="utf-8")
            self.assertIn(f".. _{label}:" if label else "", text, tip)

    ENTRIES = [
        Entry(("Average active stack", "Average Stack"), "Image", ("mean image",)),
        Entry(("Normalise: By Image",), "Image > Normalise", ("flat field", "detector gain")),
        Entry(("Centre histogram",), "Image"),
        Entry(("Plot z-profile", "Z-profile"), "Profiles", ("spectrum",)),
        Entry(("Flatten",), "Image", ("flat field stack",)),
    ]

    def names(self, query: str) -> list[str]:
        fitting = sorted(command_search.find(query, self.ENTRIES).fitting, key=lambda one: (one.rank, one.more))
        return [self.ENTRIES[one.index].names[0] for one in fitting]

    def test_how_it_reads(self) -> None:
        for query, first in (
            ("average", "Average active stack"), ("average stack", "Average active stack"), ("stack average", "Average active stack"),
            ("AVER", "Average active stack"), ("averaged", "Average active stack"), ("averaging a stack", "Average active stack"),
            ("average of the stack", "Average active stack"), ("flat field", "Normalise: By Image"), ("flat-field", "Normalise: By Image"),
            ("flatfield", "Normalise: By Image"), ("flat fields", "Normalise: By Image"), ("flatfie", "Normalise: By Image"),
            ("field flat", "Normalise: By Image"), ("normalize image", "Normalise: By Image"), ("nois", ""), ("normalis", "Normalise: By Image"),
            ("normaliz", "Normalise: By Image"), ("center", "Centre histogram"), ("centr", "Centre histogram"), ("centred", "Centre histogram"),
            ("zprofile", "Plot z-profile"), ("z profile", "Plot z-profile"), ("spectra", "Plot z-profile"),
        ):
            with self.subTest(query):
                self.assertEqual((self.names(query) or [""])[0], first)
        self.assertEqual(len(self.names("")), len(self.ENTRIES))
        self.assertEqual(self.names("   "), self.names(""))
        self.assertEqual(self.names("stitching"), [])

    def test_forms_of_a_word(self) -> None:
        def stem(word: str) -> str:
            return command_search.words(word)[0].stem

        for forms in (
            ("normalise", "normalize", "normalizing", "normalised", "normalization", "normalisations"), ("calibrate", "calibration", "calibrating"),
            ("rotate", "rotating", "rotation", "rotated"), ("crop", "cropping", "cropped", "crops"), ("fit", "fits", "fitting", "fitted"),
            ("map", "maps", "mapping"), ("analyse", "analyze", "analysis", "analysing"), ("axis", "axes"), ("measure", "measurement", "measuring"),
            ("image", "images"), ("interpolate", "interpolation"), ("smooth", "smoothing", "smoothed"), ("colour", "color", "colors"),
            ("metre", "meter", "metres"), ("centred", "centered", "centre", "center"), ("binarise", "binarization"), ("µm", "μm", "um"),
        ):
            self.assertEqual({stem(word) for word in forms}, {stem(forms[0])}, forms)
        for one, other in (("image", "imaginary"), ("moment", "momentum"), ("form", "formula"), ("section", "second"), ("region", "registration"), ("composite", "composition")):
            self.assertNotEqual(stem(one), stem(other))

    def test_the_word_it_was_found_by_is_told(self) -> None:
        self.assertEqual(command_search.find("detector", self.ENTRIES).fitting[0].word, "detector gain")
        self.assertEqual(command_search.find("average", self.ENTRIES).fitting[0].word, "")

    def test_a_slip_of_the_keyboard_is_put_right_but_not_sure(self) -> None:
        for typed in ("spectrm", "spectruum", "spetcrum", "spectrom"):
            answer = command_search.find(typed, self.ENTRIES)
            self.assertEqual((self.names(typed), answer.sure, answer.words), (["Plot z-profile"], False, "spectrum"), typed)
            self.assertIn(typed, answer.note)
        self.assertEqual(command_search.find("Detecter gain", self.ENTRIES).words, "detector gain")

    def test_another_word_is_no_slip(self) -> None:
        entries = [Entry(("Zero",)), Entry(("Revert",)), Entry(("Front",)), Entry(("Linked view",)), Entry(("LEED",)), Entry(("Percent",))]
        for typed in ("izero", "recover", "font", "aligned", "legend", "recent", "hero"):
            self.assertEqual(command_search.find(typed, entries).fitting, (), typed)

    def test_plain_words_are_left_out_before_giving_up(self) -> None:
        for typed, first in (("average all layers", "Average active stack"), ("make a flat field image", "Normalise: By Image"), ("plot the spectrum", "Plot z-profile")):
            answer = command_search.find(typed, self.ENTRIES)
            self.assertEqual(self.names(typed)[0], first, typed)
            self.assertFalse(answer.sure and "all" in typed)

    def test_any_text(self) -> None:
        letters = np.array(list("aä(é)µ-_ .*[\\?+^$|/1²'\"שلا漢"))
        rng = np.random.default_rng(1)
        for _ in range(400):
            command_search.find("".join(rng.choice(letters, int(rng.integers(0, 9)))), self.ENTRIES)
        command_search.find("flat field " * 300, self.ENTRIES)


class InAthinaTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.item_id = self.window.add_stack_to_experiment(ImageStack(np.random.default_rng(0).random((3, 12, 12)), name="img"))
        self.window.display_experiment_item(self.item_id)

    def palette(self, favorites=(), recent=()) -> CommandPaletteDialog:
        dialog = CommandPaletteDialog(self.window._commands_to_search(), set(favorites), list(recent), self.window)
        self.addCleanup(dialog.deleteLater)
        return dialog

    @staticmethod
    def rows(dialog: CommandPaletteDialog) -> list[tuple[str, bool]]:
        """(command, whether it applies) of each row but the manual's."""
        items = [dialog.results.topLevelItem(row) for row in range(dialog.results.topLevelItemCount())]
        found = [(dialog._id(item), not item.isDisabled()) for item in items]
        return [one for one in found if not one[0].startswith("manual:")]

    def graph(self) -> None:
        """A saved profile's window comes to the front."""
        curve = xr.DataArray(np.arange(30.0), dims=("x",), coords={"x": np.arange(30.0)}, name="curve")
        item = self.window.experiment.add_profile(curve, name="curve", kind="Text spectrum")
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        shown = next(iter(self.window.saved_profile_windows.values()))
        for _ in range(3):  # (the Operations panel opens a moment later, in front)
            self.app.processEvents()
            shown.activateWindow()
            QApplication.setActiveWindow(shown)
        self.assertIs(self.window._front_window(), shown)

    def test_what_return_runs(self) -> None:
        dialog = self.palette()
        for query, command_id in QUERIES.items():
            with self.subTest(query):
                dialog.search.setText(query)
                self.assertEqual(dialog._selected_id(), command_id)
        dialog.search.setText("")
        self.graph()
        dialog = self.palette()
        for query, command_id in AT_A_GRAPH.items():
            with self.subTest(query, front="graph"):
                dialog.search.setText(query)
                self.assertEqual(dialog._selected_id(), command_id)

    def test_every_entry_of_the_menus_is_found_by_its_name(self) -> None:
        dialog = self.palette()
        listed = {command.command_id for command in dialog._list}
        for entry, place, group in places():
            wanted = entry.command_id if isinstance(entry, Cmd) else f"button:{entry.path}"
            wanted = command_search.TWINS.get(wanted.rpartition(".")[2], wanted)
            self.assertIn(wanted, listed)
            query = (entry.name or f"{group if group != entry.text else ''} {entry.text}").strip().rstrip("…")
            with self.subTest(query, place=place):
                dialog.search.setText(query)
                self.assertIn(wanted, [one for one, _applies in self.rows(dialog)][:3])

    def test_no_entry_of_the_other_menus_is_forgotten(self) -> None:
        """File, Edit and Scripts: each is in MENU_ACTIONS or a command."""
        window = self.window
        known = {getattr(window, name) for name, _place in MENU_ACTIONS}
        known |= {window.action_export_graphics, *window.subject_actions.values()}
        lists = {window.recent_experiments_menu}  # of what there is just now

        def walk(menu) -> None:
            for action in menu.actions():
                if action.menu() is not None and action.menu() not in lists:
                    walk(action.menu())
                elif action.menu() is None and not action.isSeparator():
                    self.assertIn(action, known, action.text())

        for menu in (window.file_menu, window.edit_menu, window.scripts_menu):
            walk(menu)

    def test_the_words_belong_to_commands(self) -> None:
        ids = {command.command_id for command in self.window._commands_to_search()} | set(command_search.TWINS)
        ids |= {f"waves.{one.rpartition('.')[2]}" if "waves_buttons" in one else one.rpartition(".")[2] for one in ids if one.startswith("button:")}
        for table in (command_search.WORDS, command_search.FIRST_FOR, command_search.AT_ONCE, command_search.PLACES, command_search.NAMES):
            self.assertEqual(sorted(set(table) - ids), [])
        self.assertLessEqual(set(command_search.TWINS.values()), ids)

    # ...................................................... what is not run
    def test_what_changes_the_data_at_once_takes_a_second_return(self) -> None:
        dialog = self.palette()
        for query in ("flip stack", "auto drift", "append", "layers insert", "merge stacks", "centre histogram"):
            with self.subTest(query):
                dialog.search.setText(query)
                self.assertIsNone(dialog._selected_id())
                self.assertIn("changes the data at once", dialog.hint.text())
        for keys_in in ("search", "results"):
            with self.subTest(keys_in=keys_in):
                dialog = self.palette()
                dialog.search.setText("flip stack")
                dialog.show()
                getattr(dialog, keys_in).setFocus()
                QTest.keyClick(getattr(dialog, keys_in), Qt.Key.Key_Return)
                self.assertEqual((dialog.chosen_command, dialog._selected_id()), (None, P + "btn_flip_stack"))
                QTest.keyClick(getattr(dialog, keys_in), Qt.Key.Key_Return)
                self.assertEqual(dialog.chosen_command, P + "btn_flip_stack")

    def test_return_counts_when_it_is_let_go(self) -> None:
        dialog = self.palette()
        dialog.search.setText("average")
        dialog.show()
        dialog.search.setFocus()
        QTest.keyRelease(dialog.search, Qt.Key.Key_Return)  # of the menu entry that opened it
        self.assertIsNone(dialog.chosen_command)
        QTest.keyPress(dialog.search, Qt.Key.Key_Return)
        self.assertIsNone(dialog.chosen_command)
        QTest.keyRelease(dialog.search, Qt.Key.Key_Return)
        self.assertEqual(dialog.chosen_command, "average")

    def test_a_second_return_is_not_for_what_opens_next(self) -> None:
        """"delete", Return, Return removed a dataset: the second one pressed
        Do It in the window that Kill opened. What else is typed belongs to
        that window from the start."""
        def later(seconds: float) -> None:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                self.app.processEvents()
                time.sleep(0.005)

        returns_wait(1.5)  # (long, for slow machines)
        later(0.1)
        opened = QDialog()
        self.addCleanup(dispose, opened)
        field = QLineEdit(opened)
        answered = []
        field.returnPressed.connect(lambda: answered.append(field.text()))
        opened.show()
        for wait in (0.0, 0.6, 0.6, 0.6):  # each one taken starts the time again
            later(wait)
            QTest.keyClick(field, Qt.Key.Key_Return)
        QTest.keyClicks(field, "Ab")
        self.assertEqual((answered, field.text()), ([], "Ab"))
        QTest.keyClick(field, Qt.Key.Key_Return)  # after them it is meant for this one
        self.assertEqual(answered, ["Ab"])
        returns_wait(0.5)
        QTest.keyClick(field, Qt.Key.Key_Return)
        later(0.9)
        QTest.keyClick(field, Qt.Key.Key_Return)  # and so it is a moment later
        self.assertEqual(answered, ["Ab", "Ab"])

    def test_the_command_does_not_wait(self) -> None:
        """In a pause before it, what was typed next went to the window
        behind, as single-key commands."""
        self.addCleanup(returns_count)
        started = time.monotonic()
        returns_wait(30.0)
        self.assertLess(time.monotonic() - started, 10.0)
        with patch.object(self.window, "run_command") as run:
            self.choose("average")
        run.assert_called_once()

    def test_what_replaces_or_writes_the_experiment_takes_its_name(self) -> None:
        dialog = self.palette()
        for query in ("sampling", "samples", "sample data", "test", "example", "saved", "store", "new", "close"):
            with self.subTest(query):
                dialog.search.setText(query)
                self.assertNotIn(dialog._selected_id(), command_search.BY_NAME)
        for query, command_id in (("save", "action_save_experiment"), ("save experiment", "action_save_experiment"), ("New Experiment", "action_new_experiment")):
            dialog.search.setText(query)
            self.assertEqual(dialog._selected_id(), command_id)

    def test_a_double_click_on_a_greyed_row_runs_nothing(self) -> None:
        dialog = self.palette()
        dialog.search.setText("background")
        grey = next(item for item in (dialog.results.topLevelItem(row) for row in range(4)) if item.isDisabled())
        dialog.results.itemDoubleClicked.emit(grey, 0)
        self.assertIsNone(dialog.chosen_command)
        dialog.results.itemDoubleClicked.emit(dialog.results.currentItem(), 0)
        self.assertEqual(dialog.chosen_command, "background")

    def test_these_are_all_that_change_the_data_at_once(self) -> None:
        """Every command that applies, run on a stack: what changes its data
        without a question is in AT_ONCE. (Those that open a window, a file
        dialog or a web page, or end something, are left out.)"""
        window = self.window
        window.add_stack_to_experiment(ImageStack(np.random.default_rng(1).random((12, 12))[None], name="other"))
        in_place = [P + name for name in ("btn_flip_stack", "btn_insert_images", "btn_append_images", "btn_rotate_image_from_metadata")] + ["centre_histogram"]
        for command_id in (*in_place, "average", "square_image", "fft", P + "btn_save_layer", P + "btn_partition_stack", "copy_active_image"):
            with self.subTest(command_id):
                command = next(one for one in window._commands_to_search() if one.command_id == command_id)
                self.assertEqual(command.at_once, command_id in in_place)

    def test_the_command_meant_is_greyed_out(self) -> None:
        """"peak fit" with an image in front: Return ran Quantify."""
        dialog = self.palette()
        for query, needs in (("peak fit", "a graph in front"), ("save spectrum", "a saved profile"), ("stack images", "the Data Browser in front")):
            with self.subTest(query):
                dialog.search.setText(query)
                self.assertIsNone(dialog._selected_id())
                self.assertIn(needs, dialog.hint.text())
                self.assertIn("needs", dialog.results.topLevelItem(0).toolTip(0))

    def test_a_slip_or_a_vague_word_chooses_nothing(self) -> None:
        dialog = self.palette()
        for query in ("spectrm", "crop stack", "images", "frames", "C+ C-"):
            with self.subTest(query):
                dialog.search.setText(query)
                self.assertGreater(len(self.rows(dialog)), 0)
                self.assertIsNone(dialog._selected_id())
        dialog.search.setText("spectrm")
        manual = dialog.results.topLevelItem(dialog.results.topLevelItemCount() - 1).text(0)
        self.assertIn(manual, ("Search the manual for “spectrum”", "Search the manual for “spectra”"))

    def test_the_arrow_keys_and_return_held_down(self) -> None:
        dialog = self.palette()
        dialog.show()
        dialog.search.setFocus()
        dialog.search.setText("average")
        first = dialog._selected_id()
        QTest.keyClick(dialog.search, Qt.Key.Key_Down)
        self.assertNotEqual(dialog._selected_id(), first)
        QTest.keyClick(dialog.search, Qt.Key.Key_Up)
        self.assertEqual(dialog._selected_id(), first)
        self.assertEqual(dialog.search.text(), "average")

    # ............................................... places, needs and looks
    def test_place_word_and_key_are_shown(self) -> None:
        dialog = self.palette(favorites=["average"])
        dialog.search.setText("flat field")
        item = dialog.results.topLevelItem(0)
        self.assertEqual([item.text(column) for column in range(3)], ["Normalise: By Image", "flat field", "Image > Normalise and Background"])
        dialog.search.setText("average active")
        item = dialog.results.topLevelItem(0)
        self.assertEqual([item.text(column) for column in range(4)], ["★ Average active stack", "", "Image > Average Stack…", "A"])

    def test_no_text_widens_the_window(self) -> None:
        dialog = self.palette()
        dialog.show()
        self.app.processEvents()
        width = dialog.width()
        for query in ("spectrm " * 40, "<b>bold</b> flat", "x" * 300, "crop " + "stack " * 60):
            dialog.search.setText(query)
            self.app.processEvents()
            self.assertEqual((dialog.width(), dialog.minimumSizeHint().width() <= width), (width, True), query[:20])
        self.assertEqual(dialog.hint.textFormat(), Qt.TextFormat.PlainText)

    def test_the_names_keep_their_room_in_a_narrow_window(self) -> None:
        """What they need, or two thirds of what the keys leave ("Shift+E" is
        longer than "⇧E")."""
        dialog = self.palette()
        dialog.show()
        dialog.search.setText("crop")
        for width in (720, 400, 300):
            dialog.resize(width, 400)
            self.app.processEvents()
            header, viewport = dialog.results.header(), dialog.results.viewport().width()
            names = [dialog.results.topLevelItem(row).text(0) for row in range(dialog.results.topLevelItemCount())]
            needed = max(dialog.results.fontMetrics().horizontalAdvance(name) for name in names)
            left = viewport - header.sectionSize(3) - header.sectionSize(4)
            self.assertGreaterEqual(header.sectionSize(0), min(needed, left * 2 // 3) - 1, width)
            self.assertLessEqual(sum(header.sectionSize(column) for column in range(5)), viewport + 1)

    def test_a_tip_has_the_whole_width_and_opens_the_manual(self) -> None:
        dialog = self.palette()
        dialog.show()
        dialog.search.setText("save")  # with "Back up a dataset: right-click it…"
        self.app.processEvents()
        tips = [item for item in (dialog.results.topLevelItem(row) for row in range(dialog.results.topLevelItemCount())) if dialog._id(item).startswith("tip:")]
        self.assertTrue(tips and all(item.isFirstColumnSpanned() for item in tips))
        dialog.results.setCurrentItem(tips[0])
        self.assertIn("opens this in the online manual", dialog.hint.text())

    def test_what_a_greyed_command_needs(self) -> None:
        window = self.window
        dialog = self.palette()
        waits = {command.command_id: dialog._waits_for(command_search.Found(index, 0)) for index, command in enumerate(dialog._list)}
        for command_id, needs in (
            ("restore_drift_backup", "a backup"), (P + "btn_drift_image", "an anchor"),
            ("background", "an image window"), ("action_stop_jupyter", "a running Jupyter kernel"), ("chunks_combine", "two or more stacks"),
        ):
            self.assertIn(f"needs {needs}", waits[command_id])
        with patch.object(window, "_alignment_running", True):
            busy = {command.command_id: command.needs for command in window._commands_to_search()}
        self.assertEqual(busy[P + "btn_flip_stack"], "the drift correction to end")
        # A profile waits for nothing: its commands are in a menu of their own.
        self.assertEqual((busy["z_profile"], busy["line_profile"]), ("an image window", "an image window"))

    def test_an_export_works_after_its_menu_greyed_it(self) -> None:
        window = self.window
        window.action_export_image.setEnabled(False)  # nothing was selected when File > Export was open
        window._refresh_browser(select_id=self.item_id)
        ran = []
        window.action_export_image.triggered.disconnect()  # (its dialog)
        window.action_export_image.triggered.connect(lambda: ran.append(True))
        with patch.object(window, "_image_export_item", return_value=window.experiment.get(self.item_id)):
            window.run_command("action_export_image")
        self.assertEqual(ran, [True])

    def test_undo_is_greyed_out_when_there_is_nothing_to_take_back(self) -> None:
        self.window.action_undo.setText("Undo Rename")  # as its menu shows it
        command = self.window._command("action_undo")
        self.assertEqual((command.label, command.is_enabled()), ("Undo", False))

    # ............................................................ running
    def choose(self, query: str, *, times: int = 1) -> None:
        """⌘K, the words, and Return."""
        def exec_(dialog) -> int:
            dialog.search.setText(query)
            for _ in range(times):
                dialog._run()
            return 1

        with patch.object(CommandPaletteDialog, "exec", exec_):
            self.window.show_command_palette()

    def test_it_opens_on_the_screen_of_a_narrow_data_browser(self) -> None:
        """Wider than the Data Browser at the left edge of the screen, it was
        first made centred on it: beyond the screen, as Qt said on the Mac."""
        window = self.window
        window.resize(300, 500)
        window.move(0, 40)
        window.show()
        asked = []
        with patch.object(CommandPaletteDialog, "exec", lambda dialog: asked.append(place_asked_for(dialog))):
            window.show_command_palette()
        self.assertLess(window.width(), asked[0].width())
        screen = window.screen().availableGeometry()
        self.assertTrue(screen.contains(asked[0]), (asked[0], screen))

    def test_a_panel_button_runs_and_can_be_a_favorite(self) -> None:
        window = self.window
        before = window.experiment.get(self.item_id).stack.data.copy()
        self.choose("reverse order of layers")
        np.testing.assert_array_equal(window.experiment.get(self.item_id).stack.data, before)
        self.choose("reverse order of layers", times=2)
        np.testing.assert_array_equal(window.experiment.get(self.item_id).stack.data, before[::-1])
        command_id = P + "btn_flip_stack"
        self.assertEqual(window._recent_commands[0], command_id)
        window.set_command_favorite(command_id, True)
        self.addCleanup(window.set_command_favorite, command_id, False)
        self.assertIn("Flip Stack", [action.text() for action in window.favorites_menu.actions()])

    def test_pinned_the_same_one_stays_chosen(self) -> None:
        dialog = self.palette()
        dialog.search.setText("drift")
        wanted = next(item for item in (dialog.results.topLevelItem(row) for row in range(9)) if dialog._id(item) == "manual_drift")
        dialog.results.setCurrentItem(wanted)
        dialog._toggle_pin()
        self.assertEqual(dialog._selected_id(), "manual_drift")
        self.assertEqual(dialog.btn_pin.text(), "Unpin")

    def test_it_works_after_the_notebooks_menu_was_opened(self) -> None:
        window = self.window
        self.palette()
        window._rebuild_notebooks_menu()
        self.app.processEvents()
        with patch.object(window, "create_notebook") as created:
            window._rebuild_notebooks_menu()
            self.app.processEvents()
            self.choose("new notebook")
        created.assert_called_once()

    def test_favorites_follow_the_window_in_front(self) -> None:
        window = self.window
        window.set_command_favorite("average", True)
        self.addCleanup(window.set_command_favorite, "average", False)
        for shown in list(window.stack_display_windows.values()):
            shown.close()
        self.app.processEvents()
        window.favorites_menu.aboutToShow.emit()
        self.assertFalse(next(one for one in window.favorites_menu.actions() if one.text().startswith("Average")).isEnabled())
        window.display_experiment_item(self.item_id)
        window.favorites_menu.aboutToShow.emit()
        self.assertTrue(next(one for one in window.favorites_menu.actions() if one.text().startswith("Average")).isEnabled())

    def test_a_pinned_menu_entry_is_there_at_the_next_start(self) -> None:
        ids = (P + "btn_flip_stack", "action_python_console", "no_longer_there")
        for command_id in ids:
            self.window.set_command_favorite(command_id, True)
            self.addCleanup(self.window.set_command_favorite, command_id, False)
        again = MainWindow()
        again._suppress_close_save_prompt = True
        self.addCleanup(dispose, again)
        self.assertEqual({action.text() for action in again.favorites_menu.actions()}, {"Flip Stack", "Python Console"})

    def test_the_manual_is_the_last_row(self) -> None:
        dialog = self.palette()
        dialog.search.setText("skyrmion lattice")
        self.assertEqual((self.rows(dialog), dialog._selected_id()), ([], "manual:skyrmion lattice"))
        self.assertFalse(dialog.btn_pin.isEnabled())
        with patch.object(self.window, "_open_url") as opened:
            self.choose("skyrmion & µ")
        opened.assert_called_once_with("https://evangelosgolias.github.io/pyathina/search.html?q=skyrmion%20%26%20%C2%B5")


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_commands_without_words_of_their_own(self) -> None:
        dialog = CommandPaletteDialog([UserCommand("one", "Average", lambda: None, "Image"), UserCommand("two", "Crop", lambda: None)], set(), ["two"])
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog._selected_id(), "two")  # used last
        dialog.search.setText("aver")
        self.assertEqual(dialog._selected_id(), "one")


if __name__ == "__main__":
    unittest.main()
