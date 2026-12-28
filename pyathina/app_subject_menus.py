"""The subject menus of the menu bar, between Edit and Window: Data, Image,
Profiles, Analysis and Graph. (The user's choice of 2026-12-28. 14 menus had
become 7 the day before, and things were hard to find in them: what is used
every day is at most one submenu deep, XMC(L)D as well.)

Every entry is one of three kinds, so a menu and a panel always do the same:

* :class:`Cmd`, a command of the registry: it runs the command, shows the
  command's shortcut and is greyed out when the command does not apply;
* :class:`Button`, a button of a panel: it clicks the button (the panel's
  own code runs, with the panel's settings) and is enabled, and checked, as
  the button is;
* :class:`Ask`, one entry for two of these: a small dialog asks which.

The panels themselves (buttons and settings) open from the Window menu:
Operations Panel with its tabs, and Window > Panels each on its own.
Entries are made with :func:`ui_features.add_menu_entry`, so that on the Mac
none moves to the application menu (an entry starting with "Setting", say).

Where the menu bar is part of the Data Browser window (Windows, Linux) the user
can move these menus (:mod:`pyathina.app_menu_arrangement`).
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu

from pyathina import number_boxes
from pyathina.ui_features import add_menu_entry, menu_text


@dataclass(frozen=True)
class Cmd:
    """A command of the registry. ``name``: its name in Search Commands where
    ``text`` says too little without its menu ("By Stack")."""

    command_id: str
    text: str
    checkable: bool = False
    tooltip: str = ""
    name: str = ""


@dataclass(frozen=True)
class Button:
    """A panel button, by its path from the main window
    (``processing.btn_bin_image``; a dictionary's key after a dot:
    ``processing.waves_buttons.make``). ``name`` as :class:`Cmd`'s."""

    path: str
    text: str
    name: str = ""


@dataclass(frozen=True)
class Ask:
    """An entry that asks which of the commands ``of`` is meant: ``method`` of
    the main window does. Search Commands has each of them by its own name."""

    method: str
    text: str
    of: tuple


@dataclass(frozen=True)
class Sub:
    """A submenu. ``prefix``: Search Commands puts its name before those of
    its entries ("Layers: Insert")."""

    text: str
    entries: tuple
    prefix: bool = False


FIGURES = "figures"  # Graph > Figures (app_figures): those of the experiment
SAVED_GRAPHS = "saved graphs"  # Graph > Saved Graphs (app_saved_graphs), the same
_P = "processing."
_WAVES = "processing.waves_buttons."
_BAR = "one_d_operations.operations_bar."

SUBJECT_MENUS: tuple[tuple[str, tuple], ...] = (
    # Igor's Data menu, and athina's 4D data.
    ("Data", (
        Button(_WAVES + "make", "Make…"),
        Button(_WAVES + "duplicate", "Duplicate…"),
        Button(_WAVES + "concatenate", "Concatenate…"),
        Button(_WAVES + "split", "Split…"),
        None,
        Button(_WAVES + "redimension", "Redimension…"),
        Button(_WAVES + "rotate", "Rotate…"),
        Button(_WAVES + "insert_points", "Insert Points…"),
        Button(_WAVES + "delete_points", "Delete Points…"),
        None,
        Button(_WAVES + "compose", "Compose Expression…"),
        Button(_WAVES + "unwrap", "Unwrap…"),
        None,
        Button(_WAVES + "scaling", "Change Scaling…"),
        Cmd("convert_angles_to_k", "Convert Angles to k…"),
        None,
        Button(_WAVES + "rename", "Rename…"),
        Button(_WAVES + "kill", "Kill…"),
        None,
        Sub("4D Data", (
            Cmd("chunks_swap", "Swap z ↔ t"),
            Cmd("chunks_average", "Average Chunks"),
            Cmd("chunks_sum", "Sum Chunks"),
            None,
            Cmd("chunks_extract", "Extract Chunks…"),
            Cmd("chunks_split", "Split Chunks to Folder"),
            Cmd("chunks_remove", "Remove Chunks…"),
            None,
            Cmd("chunks_t_profile", "t Profile"),
            Cmd("chunks_tz_map", "t–z Map"),
            None,
            Cmd("chunks_combine", "Combine Stacks → 4D"),
        ), prefix=True),
    )),
    ("Image", (
        Sub("Layers", (
            Button(_P + "btn_insert_images", "Insert…"),
            Button(_P + "btn_append_images", "Append…"),
            Cmd("extract_layers", "Extract Range…"),
            Button(_P + "btn_extract_images_to_folder", "Extract to Folder…"),
            Button(_P + "btn_save_layer", "Save Layer…"),
            Button(_P + "btn_remove_images", "Remove…"),
            None,
            Cmd("unpack_to_sources", "Unpack to Source"),
        ), prefix=True),
        Sub("Geometry", (
            Button(_P + "btn_flip_stack", "Flip Stack"),
            Cmd("rotate", "Rotate Axes"),
            Cmd("rotate_image", "Rotate Image…"),
            Button(_P + "btn_rotate_image_from_metadata", "Rotate by FoVRot"),
            None,
            Cmd("bin", "Binning…"),
            Cmd("resample", "Resampling…"),
            Ask("ask_partition", "Partition…", (
                Button(_P + "btn_partition_stack", "Every Layer", name="Partition: Every Layer"),
                Button(_P + "btn_partition_image", "Layer Shown", name="Partition: Layer Shown"),
            )),
            Cmd("equal_lateral_dimensions", "Equal Lateral Dimensions…"),
        )),
        Sub("Normalise and Background", (
            Button(_P + "btn_normalize_by_image", "By Image", name="Normalise: By Image"),
            Button(_P + "btn_normalize_by_line", "By Line", name="Normalise: By Line"),
            Cmd("normalise_by_stack", "By Stack", name="Normalise: By Stack"),
            Cmd("centre_histogram", "Centre Histogram"),
            None,
            Cmd("background", "Background…"),
            Button(_P + "btn_flatten_background", "Flatten…"),
            Cmd("pca_background", "Robust PCA Background…", tooltip=(
                "Separate a low-rank background from a sparse foreground. Uses the front image window, or the Data Browser selection.")),
        )),
        Sub("Drift Correction", (
            Cmd("auto_drift", "Drift Correction Panel…"),
            None,
            Button(_P + "btn_align", "Drift"),
            Button(_P + "btn_auto_align", "Auto Drift"),
            Button(_P + "btn_apply_saved_drift", "Apply Saved Drift"),
        )),
        Sub("Filters", (
            Cmd("filter", "Filter…"),
            Cmd("threshold", "Threshold…"),
            Cmd("edges", "Edges…"),
            Cmd("second_derivative", "Second Derivative…"),
            None,
            Cmd("fft", "FFT"),
            Cmd("fft_filter", "FFT Filtering…"),
        )),
        Sub("Convert", (
            Button(_P + "btn_rgb_to_grayscale", "RGB → Gray"),
            Button(_P + "btn_grayscale_to_rgb", "Gray → RGB"),
            None,
            Cmd("complex_extract", "Extract Parts…"),
            Cmd("complex_phase_ramp", "Remove Phase Ramp…"),
            Cmd("complex_combine", "Combine as Complex…"),
        ), prefix=True),
        None,
        Cmd("copy_active_image", "Make Copy"),
        # Without its key: A averages at once, and in the Mac's menu bar the
        # key of an entry chooses that entry.
        Ask("ask_average_stack", "Average Stack…", (
            Cmd("average", "Average Stack"),
            Button(_P + "btn_average_delete_stack", "Average and Delete Stack"),
        )),
        Button(_P + "btn_image_calculation", "Calculate…"),
        Button(_P + "btn_interactive_image_calculation", "Interactive Calculation…"),
        None,
        Cmd("stitch_images", "Stitch Images"),
        Cmd("rgb_composite", "RGB Composite…"),
        None,
        Cmd("repeat_processing", "Repeat Processing…"),
        Cmd("restore_drift_backup", "Restore from Backup"),
    )),
    ("Profiles", (
        Cmd("z_profile", "Z-profile"),
        Cmd("line_profile", "Line Profile"),
        Cmd("line_slice", "Plane Profile"),
        Cmd("xps_profile", "XPS Profile"),
        Cmd("xps_from_saved_settings", "XPS Profiles from Saved Settings"),
        Cmd("saved_profiles_overview", "Saved Profiles of This Image"),
        None,
        Sub("Draw ROI", (
            Button(_P + "btn_draw_line", "Line"),
            Button(_P + "btn_draw_rectangle", "Rectangle"),
            Button(_P + "btn_draw_circle", "Circle"),
            Button(_P + "btn_draw_ellipse", "Ellipse"),
            Button(_P + "btn_draw_polygon", "Polygon"),
            None,
            Button(_P + "btn_draw_clear", "Clear"),
        ), prefix=True),
    )),
    ("Analysis", (
        Sub("Magnetism", (
            Cmd("xmcd", "XMC(L)D"),
            Cmd("interactive_xmcd", "Interactive XMC(L)D…"),
            Button(_P + "btn_split_stack_xmcd", "Split Stack", name="XMC(L)D: Split Stack"),
            Button(_P + "btn_random_sample_xmcd", "Random Sample", name="XMC(L)D: Random Sample"),
            Button(_P + "btn_xmcd_combinations", "Combinations", name="XMC(L)D: Combinations"),
            Button(_P + "btn_toggle_comb_metadata", "Pair Labels", name="XMC(L)D: Pair Labels"),
            None,
            Cmd("sum_rules", "XMCD Sum Rules…"),
            Cmd("inspect_moment_maps", "Inspect Moment Maps"),
            None,
            Cmd("xmld", "Fit XMLD Map…"),
            Button(_P + "btn_inspect_xmld", "Inspect XMLD Fit"),
            Cmd("magnetization_map", "Magnetization Map…"),
            None,
            Sub("Domains", (
                Cmd("domain_segmentation", "Segment Domains…"),
                Cmd("domain_polar", "Domain Polar Plot…"),
                Cmd("angle_histogram", "Angle Histogram"),
                Cmd("arrow_map", "Arrow Map…"),
            )),
        )),
        Sub("Spectra", (
            Button(_BAR + "btn_formula", "Expression…"),
            Button(_BAR + "btn_normalize_average", "Mean = 1"),
            Button(_BAR + "btn_zero_average", "Mean = 0"),
            Button(_BAR + "btn_normalize_mean", "Region Mean"),
            Button(_BAR + "btn_normalize_max", "Region Max"),
            None,
            Button(_BAR + "btn_smoothing", "Smooth…"),
            Button("one_d_operations.btn_baseline", "Baseline…"),
            Button("one_d_operations.btn_background", "Background…"),
            None,
            Cmd("stitch_spectra", "Stitch Spectra…", tooltip=(
                "One wide spectrum from spectra whose energies overlap: those selected in the Data Browser, or "
                "the layers of the XPS profile in front.")),
        ), prefix=True),
        None,
        Cmd("peak_fit", "Peak Fitting…"),
        Cmd("quantify", "Quantify…"),
        Cmd("xps_reference", "Photoemission Database…"),
        None,
        Cmd("spectral_pca", "Spectral PCA / Clusters…", tooltip=(
            "Eigenimages, eigenspectra and scree; reconstruct spectra and "
            "classify pixels. Uses the front image window, or the Data Browser selection.")),
        Cmd("particle_analysis", "Particle Analysis…", tooltip=(
            "Thresholding, watershed separation and calibrated particle "
            "measurements. Uses the front image window, or the Data Browser selection.")),
        None,
        Sub("STXM", (
            Cmd("stxm_od", "Calculate OD"),
            Cmd("stxm_map", "Make Element Map"),
            Cmd("stxm_reference_fit", "Reference Fit…"),
            None,
            Cmd("stxm_spectrum", "OD Spectrum"),
            Button(_P + "btn_stxm_composite", "RGB Composite…"),
        )),
    )),
    ("Graph", (
        Cmd("plot_y_vs_x", "Plot Y vs X…"),
        None,
        Cmd("graph_axes", "Axes…"),
        Cmd("graph_legend", "Legend", checkable=True),
        None,
        Cmd("range_panel", "Contrast Panel"),
        Sub("Display Settings", (
            Cmd("save_view", "Save View"),
            Cmd("apply_view", "Apply View"),
            None,
            Cmd("save_display_defaults", "Grab Display Range"),
            Cmd("apply_display_settings", "Apply Display Settings"),
            None,
            Cmd("square_image", "Square Image"),
        )),
        None,
        Cmd("info_cursor", "Info Cursor"),
        Cmd("drawing_tools", "Drawing Tools"),
        Sub("Measure", (
            Button(_P + "btn_measure_distance", "Distance"),
            Button(_P + "btn_measure_angle", "Angle"),
            Button(_P + "btn_mark_distance", "Mark Distance"),
            Button(_P + "btn_mark_angle", "Mark Angle"),
            None,
            Button(_P + "btn_edit_measurement_markings", "Edit Marks"),
            Button(_P + "btn_clear_measurement_markings", "Clear Marks"),
            None,
            Button(_P + "btn_set_measurement_scale", "Set Scale…"),
        ), prefix=True),
        None,
        Cmd("linked_view", "Linked View", checkable=True),
        Cmd("overlay", "Overlay"),
        Cmd("slice_viewer", "Slice Viewer"),
        None,
        Cmd("new_figure", "New Figure"),
        FIGURES,
        None,
        Cmd("duplicate_graph", "Duplicate Graph"),
        Cmd("save_graph", "Save Graph…"),
        SAVED_GRAPHS,
    )),
)

# The steps of manual drift: in the drift panel and in Search Commands, in no
# menu.
PANEL_COMMANDS: tuple[tuple[str, tuple], ...] = (
    ("Drift Correction panel", (
        Sub("Manual Drift", (
            Cmd("manual_drift", "Manual Drift…"),
            Button(_P + "btn_set_manual_anchor", "Set Anchor"),
            Button(_P + "btn_drift_image", "Drift Image"),
            Button(_P + "btn_cascade_drift", "Cascade"),
            Button(_P + "btn_linear_drift", "Linear Drift"),
            Button(_P + "btn_save_global_reference", "Save Reference"),
            Button(_P + "btn_show_global_reference", "Show Reference"),
            Button(_P + "btn_global_reference_drift", "Drift to Reference"),
        ), prefix=True),
    )),
)

# Window > Panels: (panel, text), each panel on its own (Window > Operations
# Panel opens the panel with its tabs). The panels hold the same commands as
# buttons, and the settings (Drift, STXM, Profilers).
PANELS_MENU: tuple[tuple[str, str], ...] = (
    ("profilers", "Profilers"),
    ("drift", "Drift Correction"),
    ("image_processing", "Image Processing"),
    ("explore_images", "Explore"),
    ("xmcd", "Magnetism"),
    ("stxm", "STXM"),
    ("waves", "Make/Edit Data"),
    ("one_d", "1D Data Processing"),
    ("four_d", "4D Data Processing"),
)


def places():
    """(entry, its menu as "Image > Filters", the name of its submenu if that
    goes before its own, or "") of every command of the subject menus and of
    the drift panel's manual steps. The commands an entry asks for have that
    entry as their place."""
    for title, entries in (*SUBJECT_MENUS, *PANEL_COMMANDS):
        yield from _places(entries, title, "")


def _places(entries, place: str, group: str):
    for entry in entries:
        if isinstance(entry, Sub):
            yield from _places(entry.entries, f"{place} > {entry.text}", entry.text if entry.prefix else "")
        elif isinstance(entry, Ask):
            yield from _places(entry.of, f"{place} > {entry.text}", group)
        elif entry not in (None, FIGURES, SAVED_GRAPHS):
            yield entry, place, group


class SubjectMenusMixin:
    """The subject menus and Window > Panels for the main window."""

    def _init_subject_entries(self) -> None:
        # (action, entry) of every entry; command id, button path or the
        # method that asks → action.
        self._subject_entries: list[tuple[QAction, object]] = []
        self.subject_actions: dict[str, QAction] = {}

    def _create_subject_menus(self) -> None:
        self.subject_menus: dict[str, QMenu] = {}
        for title, entries in SUBJECT_MENUS:
            # The window's, not the menu bar's: the second row's style sheet
            # stays off the menus moved there.
            menu = QMenu(title, self)
            # Only entries given a tooltip show one (the analysis tools).
            menu.setToolTipsVisible(True)
            self.menuBar().addMenu(menu)
            self.subject_menus[title] = menu
            self._add_subject_entries(menu, entries)
            menu.aboutToShow.connect(self._refresh_subject_menus)
        # The analysis tools, as the tests and the palette name them.
        self.analysis_tool_actions = [
            self.subject_actions[command_id]
            for command_id in ("spectral_pca", "pca_background", "particle_analysis")
        ]

    def menu_bar_menus(self) -> list[QMenu]:
        """Every menu of the menu bar in athina's own order (File, Edit, the
        subject menus, Window, Help), wherever it shows: also where the user
        moved it, or hidden (app_menu_arrangement)."""
        return list(self._menus_by_title.values())

    def _add_subject_entries(self, menu: QMenu, entries) -> None:
        for entry in entries:
            if entry is None:
                menu.addSeparator()
            elif entry == FIGURES:
                self._create_figures_menu(menu)
            elif entry == SAVED_GRAPHS:
                self._create_saved_graphs_menu(menu)
            elif isinstance(entry, Sub):
                submenu = self._add_submenu(menu, entry.text)
                self._add_subject_entries(submenu, entry.entries)
            else:
                action = add_menu_entry(menu, entry.text)
                if isinstance(entry, Cmd):
                    action.setCheckable(entry.checkable)
                    if entry.tooltip:
                        action.setToolTip(entry.tooltip)
                    action.triggered.connect(
                        lambda _checked=False, value=entry.command_id: self.run_menu_command(value)
                    )
                    self.subject_actions[entry.command_id] = action
                elif isinstance(entry, Button):
                    button = self._subject_button(entry.path)
                    action.setCheckable(bool(button is not None and button.isCheckable()))
                    action.triggered.connect(
                        lambda _checked=False, value=entry.path: self._click_subject_button(value)
                    )
                    self.subject_actions[entry.path] = action
                elif isinstance(entry, Ask):
                    action.triggered.connect(lambda _checked=False, value=entry.method: getattr(self, value)())
                    self.subject_actions[entry.method] = action
                self._subject_entries.append((action, entry))

    @staticmethod
    def _add_submenu(menu: QMenu, text: str) -> QMenu:
        """A submenu that stays in its menu on the Mac (no role, set before
        it joins, as add_menu_entry does for entries)."""
        submenu = QMenu(menu_text(text), menu)
        submenu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        submenu.setToolTipsVisible(True)
        menu.addMenu(submenu)
        return submenu

    def _subject_button(self, path: str):
        """The panel button at ``path`` (see :class:`Button`), or None."""
        target = self
        for part in path.split("."):
            target = target.get(part) if isinstance(target, dict) else getattr(target, part, None)
            if target is None:
                return None
        return target

    def _click_subject_button(self, path: str) -> None:
        if not number_boxes.take_typed():  # (opening Edit leaves it to Undo Typing)
            return
        button = self._subject_button(path)
        if button is not None and button.isEnabled():
            button.click()
        # The entry toggled itself: it shows what the button does, also
        # when the button took no click.
        action = self.subject_actions.get(path)
        if action is not None and action.isCheckable():
            action.setChecked(bool(button is not None and button.isChecked()))

    def _subject_entry_applies(self, entry: Cmd | Button) -> bool:
        if isinstance(entry, Cmd):
            command = self._commands.get(entry.command_id)
            return command is not None and command.is_enabled()
        button = self._subject_button(entry.path)
        return bool(button is not None and button.isEnabled())

    def show_panel(self, panel: str) -> None:
        """Open a panel: all of Operations, one of its tabs, or the 1D or
        4D panel."""
        if panel == "processing":
            self._show_processing_window()
        elif panel == "one_d":
            self._show_1d_operations_window()
        elif panel == "four_d":
            self._show_4d_processing_window()
        else:
            self._show_individual_processing_window(panel)

    def _refresh_subject_menus(self) -> None:
        """Shortcuts as they are now; entries greyed out when their command
        does not apply or their button is off; toggles as they are."""
        entries = getattr(self, "_subject_entries", None)
        if not entries:
            return
        shortcuts = self._effective_command_shortcuts()
        for action, entry in entries:
            if isinstance(entry, Cmd):
                shortcut = shortcuts.get(entry.command_id, "")
                text = menu_text(entry.text)
                action.setText(f"{text}\t{shortcut}" if shortcut else text)
                action.setEnabled(self._subject_entry_applies(entry))
            elif isinstance(entry, Button):
                button = self._subject_button(entry.path)
                action.setEnabled(self._subject_entry_applies(entry))
                if action.isCheckable() and button is not None:
                    action.setChecked(button.isChecked())
            elif isinstance(entry, Ask):
                action.setEnabled(any(self._subject_entry_applies(one) for one in entry.of))
        for command_id, is_on in (("linked_view", self._active_view_is_linked), ("graph_legend", self._legend_is_shown)):
            if command_id in self.subject_actions:
                self.subject_actions[command_id].setChecked(is_on())
        self._refresh_figures_menu()
        self._refresh_saved_graphs_menu()

    def _create_panels_menu(self, window_menu: QMenu) -> None:
        """Window > Panels: the panels, each of which holds buttons for the
        commands of the menus, and their settings."""
        self.panels_menu = self._add_submenu(window_menu, "Panels")
        self.panel_actions: dict[str, QAction] = {}
        for panel, text in PANELS_MENU:
            if panel == "one_d":
                self.panels_menu.addSeparator()
            action = add_menu_entry(self.panels_menu, text)
            action.triggered.connect(
                lambda _checked=False, value=panel: self.show_panel(value)
            )
            self.panel_actions[panel] = action
        # Names older code and tests use.
        self.individual_panel_actions = [
            self.panel_actions[panel]
            for panel in ("profilers", "drift", "image_processing", "explore_images", "xmcd", "stxm", "waves")
        ]
        self.action_show_4d_processing = self.panel_actions["four_d"]
