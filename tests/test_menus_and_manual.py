"""Every menu of the main window: the entries as the user ordered them (9 menus
since 2026-12-28), no command lost or in two places, and every path the manual
and the program name ("Image > Filters > Edges…") leads to an entry."""

from __future__ import annotations

import ast
import io
import os
import re
import tokenize
import unittest
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QMessageBox, QTabWidget

from pyathina import app_image_operations, app_stack_editing, command_search
from pyathina.app_subject_menus import Ask, Button, Cmd, places
from pyathina.app_window_menus import WINDOW_MENU
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ChoiceDialog
from pyathina.preferences import Preferences, PreferencesDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

ROOT = Path(__file__).resolve().parents[1]
# The whole menu bar, but for File and Help and what changes with the experiment.
ORDERED = {
    "Edit": "Undo | Redo | - | Preferences...",
    "Data": "Make… | Duplicate… | Concatenate… | Split… | - | Redimension… | Rotate… | Insert Points… | Delete Points… | - | "
            "Compose Expression… | Unwrap… | - | Change Scaling… | Convert Angles to k… | - | Rename… | Kill… | - | 4D Data ▸",
    "Data > 4D Data": "Swap z ↔ t | Average Chunks | Sum Chunks | - | Extract Chunks… | Split Chunks to Folder | Remove Chunks… | - | t Profile | "
                      "t–z Map | - | Combine Stacks → 4D",
    "Image": "Layers ▸ | Geometry ▸ | Normalise and Background ▸ | Drift Correction ▸ | Filters ▸ | Convert ▸ | - | Make Copy | "
             "Average Stack… | Calculate… | Interactive Calculation… | - | Stitch Images | RGB Composite… | - | Repeat Processing… | "
             "Restore from Backup",
    "Image > Geometry": "Flip Stack | Rotate Axes | Rotate Image… | Rotate by FoVRot | - | Binning… | Resampling… | Partition… | Equal Lateral Dimensions…",
    "Image > Normalise and Background": "By Image | By Line | By Stack | Centre Histogram | - | Background… | Flatten… | Robust PCA Background…",
    "Image > Drift Correction": "Drift Correction Panel… | - | Drift | Auto Drift | Apply Saved Drift",
    "Image > Filters": "Filter… | Threshold… | Edges… | Second Derivative… | - | FFT | FFT Filtering…",
    "Image > Convert": "RGB → Gray | Gray → RGB | - | Extract Parts… | Remove Phase Ramp… | Combine as Complex…",
    "Profiles": "Z-profile | Line Profile | Plane Profile | XPS Profile | XPS Profiles from Saved Settings | Saved Profiles of This Image | - | "
                "Draw ROI ▸",
    "Profiles > Draw ROI": "Line | Rectangle | Circle | Ellipse | Polygon | - | Clear",
    "Analysis": "Magnetism ▸ | Spectra ▸ | - | Peak Fitting… | Quantify… | Photoemission Database… | - | Spectral PCA / Clusters… | "
                "Particle Analysis… | - | STXM ▸",
    "Analysis > Magnetism": "XMC(L)D | Interactive XMC(L)D… | Split Stack | Random Sample | Combinations | Pair Labels | - | XMCD Sum Rules… | "
                            "Inspect Moment Maps | - | Fit XMLD Map… | Inspect XMLD Fit | Magnetization Map… | - | Domains ▸",
    "Analysis > Magnetism > Domains": "Segment Domains… | Domain Polar Plot… | Angle Histogram | Arrow Map…",
    "Graph": "Plot Y vs X… | - | Axes… | Legend | - | Contrast Panel | Display Settings ▸ | - | Info Cursor | Drawing Tools | Measure ▸ | - | "
             "Linked View | Overlay | Slice Viewer | - | New Figure | Figures ▸ | - | Duplicate Graph | Save Graph… | Saved Graphs ▸",
    "Graph > Display Settings": "Save View | Apply View | - | Grab Display Range | Apply Display Settings | - | Square Image",
    "Window": "Close Window | Minimize | Zoom | Window Title… | - | Spaces | Background Tasks | - | "
              "Data Browser | Operations Panel | Panels ▸ | Scripts ▸ | - | Bring All to Front",
    "Window > Scripts": "Notebooks ▸ | My Macros… | From History… | - | Python Console | Jupyter Kernel ▸",
}
# What the subject menus and Utilities had when there were 14 of them.
COMMANDS_OF_1_71 = """
    waves.make waves.duplicate waves.concatenate waves.split waves.redimension equal_lateral_dimensions waves.rotate
    waves.insert_points waves.delete_points waves.compose waves.unwrap waves.scaling convert_angles_to_k waves.rename
    waves.kill btn_insert_images btn_append_images extract_layers btn_extract_images_to_folder btn_save_layer
    btn_remove_images unpack_to_sources copy_active_image average btn_average_delete_stack btn_flip_stack rotate
    rotate_image btn_rotate_image_from_metadata bin resample btn_partition_stack btn_partition_image
    btn_normalize_by_image btn_normalize_by_line normalise_by_stack centre_histogram btn_image_calculation
    btn_interactive_image_calculation background btn_flatten_background filter threshold edges second_derivative fft
    fft_filter btn_rgb_to_grayscale btn_grayscale_to_rgb complex_extract complex_phase_ramp complex_combine
    repeat_processing auto_drift btn_align btn_auto_align btn_apply_saved_drift manual_drift
    btn_set_manual_anchor btn_drift_image btn_cascade_drift btn_linear_drift btn_save_global_reference
    btn_show_global_reference btn_global_reference_drift restore_drift_backup save_view apply_view save_display_defaults
    apply_display_settings range_panel square_image info_cursor drawing_tools linked_view overlay stitch_images
    rgb_composite slice_viewer new_figure btn_measure_distance btn_measure_angle btn_mark_distance btn_mark_angle
    btn_edit_measurement_markings btn_clear_measurement_markings btn_set_measurement_scale z_profile line_profile
    line_slice xps_profile xps_from_saved_settings saved_profiles_overview btn_draw_line btn_draw_rectangle
    btn_draw_circle btn_draw_ellipse btn_draw_polygon btn_draw_clear save_graph xmcd interactive_xmcd
    btn_xmcd_combinations btn_toggle_comb_metadata btn_split_stack_xmcd btn_random_sample_xmcd sum_rules
    inspect_moment_maps domain_segmentation domain_polar angle_histogram arrow_map xmld btn_inspect_xmld
    magnetization_map stxm_od stxm_map stxm_reference_fit stxm_spectrum btn_stxm_composite btn_formula
    btn_normalize_average btn_zero_average btn_normalize_mean btn_normalize_max btn_smoothing btn_baseline
    btn_background stitch_spectra peak_fit quantify spectral_pca pca_background particle_analysis chunks_swap
    chunks_average chunks_sum chunks_extract chunks_split chunks_remove chunks_t_profile chunks_tz_map chunks_combine
    xps_reference
""".split()
# The manual steps are in the drift panel only, and in Search Commands.
IN_THE_PANEL = {
    "manual_drift", "btn_set_manual_anchor", "btn_drift_image", "btn_cascade_drift", "btn_linear_drift", "btn_save_global_reference",
    "btn_show_global_reference", "btn_global_reference_drift",
}
# Their entries change with the experiment, or with what was used.
LISTS = {"Open Recent", "Notebooks", "Figures", "Saved Graphs", "Favorites", "Recent"}
GONE = ("View", "Drift", "Magnetism", "STXM", "Scripts", "Macros", "Utilities", "Commands", "Scripting", "Operations", "Plot")


def short(entry: Cmd | Button) -> str:
    """A command's id, or its button's name (waves.make for Make…)."""
    if isinstance(entry, Cmd):
        return entry.command_id
    *_, above, name = entry.path.split(".")
    return f"waves.{name}" if above == "waves_buttons" else name


class MenusCase(MainWindowTestCase):
    maxDiff = None

    def setUp(self) -> None:
        # No macros of another test, whose names or mistakes stand in Scripts.
        own = patch.dict(os.environ, {"PYATHINA_MACROS_FILE": os.path.join(self.enterContext(TemporaryDirectory()), "macros.py")})
        own.start()
        self.addCleanup(own.stop)
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def menus(self) -> dict[str, list[str]]:
        """Each menu by its path ("Image > Filters"): the texts of its
        entries, "-" for a line and "Filters ▸" for a menu."""
        found = {}

        def walk(menu, path: str) -> None:
            menu.aboutToShow.emit()
            texts = found[path] = []
            for action in menu.actions():
                if not action.isVisible():
                    continue
                text = action.text().partition("\t")[0].replace("&&", "&")
                texts.append("-" if action.isSeparator() else f"{text} ▸" if action.menu() is not None else text)
                if action.menu() is not None:
                    walk(action.menu(), f"{path} > {text}")

        for menu in self.window.menu_bar_menus():
            walk(menu, menu.title())
        return found


class MenuTests(MenusCase):
    def test_the_menus_are_as_ordered(self) -> None:
        menus = self.menus()
        self.assertEqual(
            [path for path in menus if " > " not in path],
            ["File", "Edit", "Data", "Image", "Profiles", "Analysis", "Graph", "Window", "Help"],
        )
        for path, entries in ORDERED.items():
            with self.subTest(path):
                self.assertEqual(" | ".join(menus[path]), entries)

    def test_no_command_is_lost_or_in_two_menus(self) -> None:
        count = Counter(short(entry) for entry, _place, _group in places())
        in_window = [entry[0] for entry in WINDOW_MENU if isinstance(entry, tuple)]
        count.update(in_window)
        self.assertEqual({command: count[command] for command in COMMANDS_OF_1_71}, dict.fromkeys(COMMANDS_OF_1_71, 1))
        self.assertEqual([command for command, times in count.items() if times > 1], [])
        panel = {short(entry) for entry, place, _group in places() if place.startswith("Drift Correction panel")}
        self.assertEqual(panel, IN_THE_PANEL)
        # Each entry of the menus stands for commands of its own: an entry
        # that asks for the two it names.
        in_menus = [short(one) for _action, entry in self.window._subject_entries for one in (entry.of if isinstance(entry, Ask) else (entry,))]
        self.assertEqual(sorted(in_menus), sorted(set(count) - IN_THE_PANEL - set(in_window)))
        # The names of the other menus' entries, too, are there once.
        entries = Counter(
            text.rstrip("….") for path, texts in self.menus().items() for text in texts
            if text != "-" and not text.endswith(" ▸") and path.rpartition(" > ")[2] not in LISTS
        )
        self.assertEqual(
            {name for name, times in entries.items() if times > 1},
            # (Background: of an image, and of a spectrum. RGB Composite: of
            # any maps, and of the element maps of a STXM stack.)
            {"Background", "RGB Composite"},
        )
        for entry, _place, _group in places():  # each has its command or its button
            if isinstance(entry, Cmd):
                self.assertIn(entry.command_id, self.window._commands)
            else:
                self.assertIsNotNone(self.window._subject_button(entry.path), entry)

    def test_old_names_find_their_commands(self) -> None:
        listed = self.window._commands_to_search()
        for name, command_id in {
            "Average Stack": "average", "Average and Delete Stack": "button:processing.btn_average_delete_stack",
            "Partition: Every Layer": "button:processing.btn_partition_stack", "Partition: Layer Shown": "button:processing.btn_partition_image",
            "Second Derivative and Curvature": "second_derivative", "Set Equal Lateral Dimensions": "equal_lateral_dimensions",
            "Split Stack XMC(L)D": "button:processing.btn_split_stack_xmcd", "Random Sample XMC(L)D": "button:processing.btn_random_sample_xmcd",
            "Color: RGB → Gray": "button:processing.btn_rgb_to_grayscale", "Color: Gray → RGB": "button:processing.btn_grayscale_to_rgb",
            "Manual Drift: Set Anchor": "button:processing.btn_set_manual_anchor", "Drift to Reference": "button:processing.btn_global_reference_drift",
            "STXM Panel": "panel:stxm", "Photoemission database": "xps_reference", "Keyboard shortcuts": "shortcuts",
            "Normalise: By Stack": "normalise_by_stack", "Set Scale": "button:processing.btn_set_measurement_scale",
        }.items():
            with self.subTest(name):
                fitting = command_search.find(name, [command.search for command in listed]).fitting
                best = sorted(fitting, key=lambda one: (one.rank, one.more))[:2]
                self.assertIn(command_id, [listed[one.index].command_id for one in best])


class AskTests(MenusCase):
    """The two entries that stand for two commands each."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id = self.window.add_stack_to_experiment(ImageStack(np.random.default_rng(0).random((3, 12, 14)), name="stack"))
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id, self.display)

    def choose(self, method: str, choice: int | None) -> ChoiceDialog:
        """The menu's entry, and an answer in its dialog (None: Cancel)."""
        seen = []

        def answer(dialog: ChoiceDialog) -> bool:
            seen.append((dialog.windowTitle(), [(one.text(), one.isEnabled(), one.isChecked()) for one in dialog.buttons]))
            if choice is not None:
                dialog.buttons[choice].setChecked(True)
            self.addCleanup(dispose, dialog)
            return choice is not None

        action = self.window.subject_actions[method]
        self.window._refresh_subject_menus()
        self.assertTrue(action.isEnabled())
        with patch("pyathina.operation_dialogs.run_dialog", answer), patch.object(QMessageBox, "question") as question:
            action.trigger()
        question.assert_not_called()  # one dialog, no second question
        return seen

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def test_average_stack_keeps_the_stack_unless_told(self) -> None:
        [(title, choices)] = self.choose("ask_average_stack", None)
        self.assertEqual((title, choices), ("Average Stack", [("Keep the stack (key A)", True, True), ("Delete the stack", True, False)]))
        self.assertEqual(self.names(), ["stack"])
        self.choose("ask_average_stack", 0)
        self.assertEqual(self.names(), ["stack", "stack_avg"])
        self.assertEqual(self.window._recent_commands[0], "average")

    def test_average_stack_deletes_it_with_its_backup(self) -> None:
        self.window.processing.btn_flip_stack.click()  # in place: it makes the backup
        backup = self.window.experiment.backup_for(self.item_id)
        [(_title, choices)] = self.choose("ask_average_stack", 1)
        self.assertEqual(choices[1][0], "Delete the stack" + (" and its backup" if backup is not None else ""))
        self.assertEqual(self.names(), ["stack_avg"])

    def test_its_key_averages_at_once(self) -> None:
        """The entry shows no key: on the Mac it would open the dialog."""
        self.assertEqual(self.window.subject_actions["ask_average_stack"].text(), "Average Stack…")
        self.assertEqual(self.window._effective_command_shortcuts()["average"], "A")
        with patch.object(app_image_operations, "ask_choice") as asked:
            self.window.run_command("average")
        asked.assert_not_called()
        self.assertEqual(self.names(), ["stack", "stack_avg"])

    def test_partition_asks_for_every_layer_or_the_one_shown(self) -> None:
        with patch.object(QMessageBox, "information") as told, patch.object(app_stack_editing, "ask_choice") as asked:
            self.window._refresh_subject_menus()
            self.window.subject_actions["ask_partition"].trigger()  # no region yet
        told.assert_called_once()
        asked.assert_not_called()
        self.display.viewer.set_rectangle_roi(QRectF(1, 1, 6, 4))
        [(title, choices)] = self.choose("ask_partition", None)
        self.assertEqual((title, choices), ("Partition", [("Every layer", True, True), ("Only the layer shown", True, False)]))
        self.choose("ask_partition", 0)
        self.choose("ask_partition", 1)
        layers = {item.name: item.stack.n_images for item in self.window.experiment.items()}
        self.assertEqual(sorted(layers.values()), [1, 3, 3], layers)

    def test_they_are_greyed_as_their_commands(self) -> None:
        one = self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 6, 8)), name="one"))
        self.window.display_experiment_item(one)
        self.window._set_active_window(one, self.window.stack_display_windows[one])
        self.window._refresh_subject_menus()
        self.assertFalse(self.window.subject_actions["ask_average_stack"].isEnabled())
        self.assertTrue(self.window.subject_actions["ask_partition"].isEnabled())


class PathTests(MenusCase):
    """The paths that the manual and the program name."""

    @staticmethod
    def texts() -> Iterator[tuple[str, str]]:
        """(where, text), on one line: the manual without the notes of older
        releases, and every text and comment of the program and of the
        scripts of the manual."""
        pages = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.rst"))]
        for page in pages:
            text = page.read_text(encoding="utf-8")
            if page.name == "whats_new.rst":
                text = re.split(r"\n\d+\.\d+[^\n]* — [^\n]*\n-+\n", text)[0]
            yield page.name, re.sub(r"\s+", " ", text.replace("*", ""))
        # (docs/tools: the scripts that take the manual's pictures.)
        for module in sorted([*(ROOT / "pyathina").rglob("*.py"), *(ROOT / "docs").rglob("*.py")]):
            source = module.read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.JoinedStr):
                    text = "".join(str(one.value) if isinstance(one, ast.Constant) else "{}" for one in node.values)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    text = node.value
                else:
                    continue
                yield f"{module.name}:{node.lineno}", re.sub(r"\s+", " ", text)
            comments = [
                token.string.lstrip("# ") for token in tokenize.generate_tokens(io.StringIO(source).readline)
                if token.type == tokenize.COMMENT
            ]
            yield f"{module.name}, a comment", " ".join(comments)

    def test_every_path_leads_to_an_entry(self) -> None:
        known: dict[str, list[str]] = {}
        for path, texts in self.menus().items():
            if path.rpartition(" > ")[2] in LISTS:
                continue
            known[path] = sorted((text.removesuffix(" ▸").rstrip("….") for text in texts if text != "-"), key=len, reverse=True)
        roots = [path for path in known if " > " not in path]
        start = re.compile(rf"(?<!> )(?<!Igor's )\b({'|'.join([*roots, *GONE])}) (>|▸) ")
        wrong, checked = [], 0
        for where, text in self.texts():
            end = 0
            for found in start.finditer(text):
                if found.start() < end:
                    continue  # "Data > t Profile" of Data > 4D Data > t Profile
                path, rest = found[1], text[found.start(2):]
                # (Preferences > Plots goes on in its window.)
                while (sign := re.match(r" ?(>|▸) ", rest)) is not None and (path in known or path in GONE):
                    rest = rest[sign.end():]
                    entry = next((one for one in known.get(path, ()) if re.match(rf"{re.escape(one)}(?!\w)", rest)), None)
                    if entry is None:
                        wrong.append(f"{where}: {path} > {rest[:40]}")
                        break
                    path, rest = f"{path} > {entry}", re.sub(r"^(…|\.\.\.)", "", rest[len(entry):])
                end = len(text) - len(rest)
                checked += 1
        self.assertGreater(checked, 150)
        self.assertEqual(wrong, [])

    def test_no_text_names_a_menu_that_is_gone(self) -> None:
        gone = re.compile(r"(?<!Igor's )(?<!Igor Pro's )\b(View|Rotate|Drift|Magnetism|STXM|Scripts|Macros|Utilities)\W* menu\b")
        self.assertEqual([f"{where}: …{text[max(0, found.start() - 30):found.end()]}" for where, text in self.texts() for found in gone.finditer(text)], [])

    def test_the_manual_names_the_tabs_of_preferences(self) -> None:
        # It spoke of six and had the check for updates in another one (2026-12-28).
        dialog = PreferencesDialog(Preferences())
        self.addCleanup(dispose, dialog)
        tabs = dialog.findChild(QTabWidget)
        page = (ROOT / "docs/how_to_display_export.rst").read_text(encoding="utf-8")
        section = page.split("Application preferences\n---", 1)[1].split("**Apply**", 1)[0]
        self.assertEqual(re.findall(r"^\* \*\*(.+?):\*\*", section, re.M), [tabs.tabText(index) for index in range(tabs.count())])
        general = next(tabs.widget(index) for index in range(tabs.count()) if tabs.tabText(index) == "General")
        self.assertTrue(general.isAncestorOf(dialog.check_updates))


if __name__ == "__main__":
    unittest.main()
