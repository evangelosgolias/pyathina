"""The subject menus of the menu bar, between Edit and Utilities: Data, Image,
Drift, View, Profiles, Magnetism, STXM and Analysis (the user's pick A, on
2026-12-11, of the mockups: menus in the menu bar, not a row in the Data
Browser). They took the place of the Operations and Plot menus.

Every entry is one of three kinds, so a menu and a panel always do the same:

* :class:`Cmd`, a command of the registry: it runs the command, shows the
  command's shortcut and is greyed out when the command does not apply;
* :class:`Button`, a button of a panel: it clicks the button (the panel's
  own code runs, with the panel's settings) and is enabled, and checked, as
  the button is;
* :class:`Panel`, a panel to open.

The panels themselves (buttons and settings) open from the Window menu:
Operations Panel with its tabs, and Window > Panels each on its own;
Drift Correction Panel… and STXM Panel… open the two that hold settings.
Entries are made with :func:`ui_features.add_menu_entry`, so that on the Mac
none moves to the application menu (an entry starting with "Setting", say).

Where the menu bar is part of the Data Browser window (Windows, Linux), the
subject menus have a row of their own below it, at the top of the Browser
(the user's pick A of the Windows mockups, 2026-12-11): the Windows 11 style
pads each title by about 34 px, so the thirteen menus needed about 865 px in
one row while the Browser opens 580 px wide. Where the menu bar is the
system's (the Mac's, a Linux desktop's global menu) they stay in it.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QMenuBar

from pyathina.ui_features import add_menu_entry, menu_text


@dataclass(frozen=True)
class Cmd:
    """A command of the registry."""

    command_id: str
    text: str
    checkable: bool = False
    tooltip: str = ""


@dataclass(frozen=True)
class Button:
    """A panel button, by its path from the main window
    (``processing.btn_bin_image``; a dictionary's key after a dot:
    ``processing.waves_buttons.make``)."""

    path: str
    text: str


@dataclass(frozen=True)
class Panel:
    """A panel to open: ``processing`` (all tabs), a tab of it
    (``drift``…), ``one_d`` or ``four_d``."""

    panel: str
    text: str


@dataclass(frozen=True)
class Sub:
    """A submenu."""

    text: str
    entries: tuple


SAVED_GRAPHS = "saved_graphs"  # Profiles > Saved Graphs (app_saved_graphs)
FIGURES = "figures"  # View > Figures (app_figures)
LISTS = (SAVED_GRAPHS, FIGURES)  # menus of what the experiment keeps
_P = "processing."
_WAVES = "processing.waves_buttons."
_BAR = "one_d_operations.operations_bar."

SUBJECT_MENUS: tuple[tuple[str, tuple], ...] = (
    ("Data", (
        Button(_WAVES + "make", "Make…"),
        Button(_WAVES + "duplicate", "Duplicate…"),
        Button(_WAVES + "concatenate", "Concatenate…"),
        Button(_WAVES + "split", "Split…"),
        None,
        Button(_WAVES + "redimension", "Redimension…"),
        Cmd("equal_lateral_dimensions", "Set Equal Lateral Dimensions…"),
        Button(_WAVES + "rotate", "Rotate…"),
        Button(_WAVES + "insert_points", "Insert Points…"),
        Button(_WAVES + "delete_points", "Delete Points…"),
        None,
        Button(_WAVES + "compose", "Compose Expression…"),
        Button(_WAVES + "unwrap", "Unwrap…"),
        Button(_WAVES + "scaling", "Change Scaling…"),
        Cmd("convert_angles_to_k", "Convert Angles to k…"),
        None,
        Button(_WAVES + "rename", "Rename…"),
        Button(_WAVES + "kill", "Kill…"),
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
        )),
        Cmd("copy_active_image", "Make Copy"),
        None,
        Cmd("average", "Average Stack"),
        Button(_P + "btn_average_delete_stack", "Average and Delete Stack"),
        None,
        Button(_P + "btn_flip_stack", "Flip Stack"),
        Cmd("rotate", "Rotate Axes"),
        Cmd("rotate_image", "Rotate Image…"),
        Button(_P + "btn_rotate_image_from_metadata", "Rotate by FoVRot"),
        None,
        Cmd("bin", "Binning…"),
        Cmd("resample", "Resampling…"),
        Sub("Partition", (
            Button(_P + "btn_partition_stack", "Every Layer"),
            Button(_P + "btn_partition_image", "Layer Shown"),
        )),
        None,
        Sub("Normalise", (
            Button(_P + "btn_normalize_by_image", "By Image"),
            Button(_P + "btn_normalize_by_line", "By Line"),
            Cmd("normalise_by_stack", "By Stack"),
        )),
        Cmd("centre_histogram", "Centre Histogram"),
        None,
        Button(_P + "btn_image_calculation", "Calculate…"),
        Button(_P + "btn_interactive_image_calculation", "Interactive Calculation…"),
        None,
        Cmd("background", "Background…"),
        Button(_P + "btn_flatten_background", "Flatten…"),
        Cmd("filter", "Filter…"),
        Cmd("threshold", "Threshold…"),
        Cmd("edges", "Edges…"),
        Cmd("second_derivative", "Second Derivative and Curvature…"),
        None,
        Cmd("fft", "FFT"),
        Cmd("fft_filter", "FFT Filtering…"),
        None,
        Sub("Color", (
            Button(_P + "btn_rgb_to_grayscale", "RGB → Gray"),
            Button(_P + "btn_grayscale_to_rgb", "Gray → RGB"),
        )),
        Sub("Complex", (
            Cmd("complex_extract", "Extract Parts…"),
            Cmd("complex_phase_ramp", "Remove Phase Ramp…"),
            Cmd("complex_combine", "Combine as Complex…"),
        )),
        None,
        Cmd("repeat_processing", "Repeat Processing…"),
        Button(_P + "btn_operations_restore", "Restore from Backup"),
    )),
    ("Drift", (
        Cmd("auto_drift", "Drift Correction Panel…"),
        None,
        Button(_P + "btn_align", "Drift"),
        Button(_P + "btn_auto_align", "Auto Drift"),
        Button(_P + "btn_apply_saved_drift", "Apply Saved Drift"),
        None,
        Sub("Manual Drift", (
            Cmd("manual_drift", "Manual Drift…"),
            None,
            Button(_P + "btn_set_manual_anchor", "Set Anchor"),
            Button(_P + "btn_drift_image", "Drift Image"),
            Button(_P + "btn_cascade_drift", "Cascade"),
            Button(_P + "btn_linear_drift", "Linear Drift"),
            None,
            Button(_P + "btn_save_global_reference", "Save Reference"),
            Button(_P + "btn_show_global_reference", "Show Reference"),
            Button(_P + "btn_global_reference_drift", "Drift to Reference"),
        )),
        None,
        Cmd("restore_drift_backup", "Restore from Backup"),
    )),
    ("View", (
        Cmd("save_view", "Save View"),
        Cmd("apply_view", "Apply View"),
        Cmd("save_display_defaults", "Grab Display Range"),
        Cmd("apply_display_settings", "Apply Display Settings"),
        None,
        Cmd("range_panel", "Contrast Panel"),
        Cmd("square_image", "Square Image"),
        Cmd("info_cursor", "Info Cursor"),
        Cmd("drawing_tools", "Drawing Tools"),
        None,
        Cmd("linked_view", "Linked View", checkable=True),
        Cmd("overlay", "Overlay"),
        Cmd("stitch_images", "Stitch Images"),
        Cmd("rgb_composite", "RGB Composite…"),
        Cmd("slice_viewer", "Slice Viewer"),
        None,
        Cmd("new_figure", "New Figure"),
        FIGURES,
        None,
        Sub("Measure", (
            Button(_P + "btn_measure_distance", "Distance"),
            Button(_P + "btn_measure_angle", "Angle"),
            Button(_P + "btn_mark_distance", "Mark Distance"),
            Button(_P + "btn_mark_angle", "Mark Angle"),
            None,
            Button(_P + "btn_edit_measurement_markings", "Edit Marks"),
            Button(_P + "btn_clear_measurement_markings", "Clear Marks"),
        )),
        Button(_P + "btn_set_measurement_scale", "Set Scale…"),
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
        )),
        None,
        Cmd("save_graph", "Save Graph…"),
        SAVED_GRAPHS,
    )),
    ("Magnetism", (
        Cmd("xmcd", "XMC(L)D"),
        Cmd("interactive_xmcd", "Interactive XMC(L)D…"),
        Button(_P + "btn_xmcd_combinations", "Combinations"),
        Button(_P + "btn_toggle_comb_metadata", "Pair Labels"),
        None,
        Button(_P + "btn_split_stack_xmcd", "Split Stack XMC(L)D"),
        Button(_P + "btn_random_sample_xmcd", "Random Sample XMC(L)D"),
        None,
        Cmd("sum_rules", "XMCD Sum Rules…"),
        Cmd("inspect_moment_maps", "Inspect Moment Maps"),
        None,
        Cmd("domain_segmentation", "Segment Domains…"),
        Cmd("domain_polar", "Domain Polar Plot…"),
        Cmd("angle_histogram", "Angle Histogram"),
        Cmd("arrow_map", "Arrow Map…"),
        None,
        Cmd("xmld", "Fit XMLD Map…"),
        Button(_P + "btn_inspect_xmld", "Inspect XMLD Fit"),
        Cmd("magnetization_map", "Magnetization Map…"),
    )),
    ("STXM", (
        Panel("stxm", "STXM Panel…"),
        None,
        Cmd("stxm_od", "Calculate OD"),
        Cmd("stxm_map", "Make Element Map"),
        Cmd("stxm_reference_fit", "Reference Fit…"),
        None,
        Cmd("stxm_spectrum", "OD Spectrum"),
        Button(_P + "btn_stxm_composite", "RGB Composite…"),
    )),
    ("Analysis", (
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
        )),
        Cmd("peak_fit", "Peak Fitting…"),
        Cmd("quantify", "Quantify…"),
        None,
        Cmd("spectral_pca", "Spectral PCA / Clusters…", tooltip=(
            "Eigenimages, eigenspectra and scree; reconstruct spectra and "
            "classify pixels. Uses the front image window, or the Data Browser selection.")),
        Cmd("pca_background", "Robust PCA Background…", tooltip=(
            "Separate a low-rank background from a sparse foreground. Uses the front image window, or the Data Browser selection.")),
        Cmd("particle_analysis", "Particle Analysis…", tooltip=(
            "Thresholding, watershed separation and calibrated particle "
            "measurements. Uses the front image window, or the Data Browser selection.")),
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
        )),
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


def subject_entries():
    """Every entry of the subject menus (submenus' entries too), in order."""
    for _title, entries in SUBJECT_MENUS:
        yield from _walk(entries)


def _walk(items):
    for entry in items:
        if isinstance(entry, Sub):
            yield from _walk(entry.entries)
        elif entry is not None and entry not in LISTS:
            yield entry


def places():
    """(entry, its menu as "Image > Normalise", the submenu or "") of every
    entry of the subject menus."""
    for title, entries in SUBJECT_MENUS:
        for entry in entries:
            if isinstance(entry, Sub):
                yield from ((one, f"{title} > {entry.text}", entry.text) for one in _walk(entry.entries))
            elif entry is not None and entry not in LISTS:
                yield entry, title, ""


# The subject menus' own row leaves the Alt key to the window's menu bar, so
# that Alt goes to File, as on Windows (a style hint: no Python event filter,
# which PyQt's clean-up at exit could call; see qt_exit).
SUBJECT_ROW_STYLE = "QMenuBar { menubar-altkey-navigation: 0; }"


class SubjectMenusMixin:
    """The subject menus and Window > Panels for the main window."""

    def _create_subject_menus(self) -> None:
        self.subject_menus: dict[str, QMenu] = {}
        # (action, entry) of every entry; command id or button path → action.
        self._subject_entries: list[tuple[QAction, object]] = []
        self.subject_actions: dict[str, QAction] = {}
        self.subject_menu_bar = self._subject_menu_row()
        bar = self.subject_menu_bar or self.menuBar()
        for title, entries in SUBJECT_MENUS:
            # The window's, not the row's: the row's style sheet stays off
            # the menus.
            menu = QMenu(title, self)
            # Only entries given a tooltip show one (the analysis tools).
            menu.setToolTipsVisible(True)
            bar.addMenu(menu)
            self.subject_menus[title] = menu
            self._add_subject_entries(menu, entries)
            menu.aboutToShow.connect(self._refresh_subject_menus)
        self.profiles_menu = self.subject_menus["Profiles"]
        # The analysis tools, as the tests and the palette name them.
        self.analysis_tool_actions = [
            self.subject_actions[command_id]
            for command_id in ("spectral_pca", "pca_background", "particle_analysis")
        ]

    def _subject_menu_row(self) -> QMenuBar | None:
        """The subject menus' own row, at the top of the Data Browser,
        where the menu bar is part of the window; None where the menu bar is
        the system's, which holds them between Edit and Utilities."""
        if self.menuBar().isNativeMenuBar():
            return None
        row = QMenuBar(self.workspace)
        row.setObjectName("subject_menu_row")
        row.setNativeMenuBar(False)
        row.setStyleSheet(SUBJECT_ROW_STYLE)
        # Above the Browser's contents, outside their margins, full width.
        self.workspace.layout().setMenuBar(row)
        return row

    def menu_bar_menus(self) -> list[QMenu]:
        """Every menu of the menu bar in athina's own order (File, Edit,
        the subject menus, Utilities, Window, Help), wherever it shows:
        on the subject menus' row, where the user moved it, or hidden
        (app_menu_arrangement)."""
        by_title = getattr(self, "_menus_by_title", None)
        if self.subject_menu_bar is None or by_title is None:
            menus = [
                action.menu()
                for action in self.menuBar().actions()
                if action.menu() is not None
            ]
            if self.subject_menu_bar is None:
                return menus
            after_edit = menus.index(self.edit_menu) + 1
            return menus[:after_edit] + list(self.subject_menus.values()) + menus[after_edit:]
        order = ["File", "Edit", *self.subject_menus, "Macros", "Utilities", "Window", "Help"]
        return [by_title[title] for title in order if title in by_title]

    def _add_subject_entries(self, menu: QMenu, entries) -> None:
        for entry in entries:
            if entry is None:
                menu.addSeparator()
            elif entry == SAVED_GRAPHS:
                self._create_saved_graphs_menu(menu)
            elif entry == FIGURES:
                self._create_figures_menu(menu)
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
                elif isinstance(entry, Panel):
                    action.triggered.connect(
                        lambda _checked=False, value=entry.panel: self.show_panel(value)
                    )
                self._subject_entries.append((action, entry))

    @staticmethod
    def _add_submenu(menu: QMenu, text: str) -> QMenu:
        """A submenu that stays in its menu on the Mac (no role, set before
        it joins, as add_menu_entry does for entries)."""
        submenu = QMenu(menu_text(text), menu)
        submenu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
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
        button = self._subject_button(path)
        if button is not None and button.isEnabled():
            button.click()
        # The entry toggled itself: it shows what the button does, also
        # when the button took no click.
        action = self.subject_actions.get(path)
        if action is not None and action.isCheckable():
            action.setChecked(bool(button is not None and button.isChecked()))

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
                command = self._commands.get(entry.command_id)
                shortcut = shortcuts.get(entry.command_id, "")
                text = menu_text(entry.text)
                action.setText(f"{text}\t{shortcut}" if shortcut else text)
                action.setEnabled(command is not None and command.is_enabled())
            elif isinstance(entry, Button):
                button = self._subject_button(entry.path)
                action.setEnabled(bool(button is not None and button.isEnabled()))
                if action.isCheckable() and button is not None:
                    action.setChecked(button.isChecked())
        linked = self.subject_actions.get("linked_view")
        if linked is not None:
            linked.setChecked(self._active_view_is_linked())
        self._refresh_saved_graphs_menu()
        self._refresh_figures_menu()

    def _add_panels_menu(self, window_menu: QMenu, before: QAction) -> None:
        """Window > Panels, before ``before``: the panels, each of which
        holds buttons for the commands of the menus, and their settings."""
        self.panels_menu = QMenu("Panels", window_menu)
        self.panels_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        self.panel_actions: dict[str, QAction] = {}
        for panel, text in PANELS_MENU:
            if panel == "one_d":
                self.panels_menu.addSeparator()
            action = add_menu_entry(self.panels_menu, text)
            action.triggered.connect(
                lambda _checked=False, value=panel: self.show_panel(value)
            )
            self.panel_actions[panel] = action
        window_menu.insertMenu(before, self.panels_menu)
        window_menu.insertSeparator(before)
        # Names older code and tests use.
        self.individual_panel_actions = [
            self.panel_actions[panel]
            for panel in ("profilers", "drift", "image_processing", "explore_images", "xmcd", "stxm", "waves")
        ]
        self.action_show_4d_processing = self.panel_actions["four_d"]
