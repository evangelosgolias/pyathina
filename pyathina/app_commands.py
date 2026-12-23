"""Commands and their keys: the list of every command (its id, name,
category, when it applies and its default key), the Command Palette (⌘K),
the keyboard shortcuts (the editor, the keys saved in the settings, the
keys that run commands in any window, the cheat sheet) and the Favorites and
Recent menus. MainWindow takes these methods from :class:`CommandsMixin`.
"""

from __future__ import annotations

import json
from dataclasses import replace

from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QKeySequenceEdit,
    QLineEdit,
    QMenuBar,
    QPlainTextEdit,
    QTextEdit,
)

from pyathina import number_boxes
from pyathina.shortcut_cheatsheet import (
    command_entries,
    general_entries,
    native_shortcut_text,
    ShortcutCheatsheet,
)
from pyathina.ui_features import (
    add_menu_entry,
    CommandPaletteDialog,
    ShortcutEditorDialog,
    UserCommand,
)
from pyathina.window_placement import show_remembered

COMMAND_SHORTCUTS_SETTINGS_KEY = "commands/shortcuts"
# Commands that replace or rewrite the active dataset's data.
DATA_EDIT_COMMANDS = frozenset(
    {
        "rotate",
        "bin",
        "resample",
        "background",
        "filter",
        "threshold",
        "edges",
        "second_derivative",
        "unpack_to_sources",
        "restore_drift_backup",
    }
)
# Export graphics of the active image (Igor's Save Graphics): ⇧⌘E.
EXPORT_GRAPHICS_SHORTCUT = "Ctrl+Shift+E"
# Additional keys for commands that keep their default shortcut.
COMMAND_SHORTCUT_ALIASES = {
    "browser_remove": ("Del",),
    "browser_display": ("Enter",),
    # ⌘/ is the common "shortcuts" key on US-style layouts; the default
    # ⇧⌘H uses a letter, so it works on every keyboard layout.
    "shortcut_cheatsheet": ("Ctrl+/",),
}


class CommandsMixin:
    """The command methods of MainWindow (``self`` is the main window)."""

    @staticmethod
    def _shortcut_text_from_event(event) -> str:
        key = int(event.key())
        modifier_keys = {
            int(Qt.Key.Key_Shift),
            int(Qt.Key.Key_Control),
            int(Qt.Key.Key_Alt),
            int(Qt.Key.Key_Meta),
        }
        if key in modifier_keys:
            return ""
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        modifier_value = (
            int(modifiers.value)
            if hasattr(modifiers, "value")
            else int(modifiers)
        )
        return QKeySequence(modifier_value | key).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    @classmethod
    def _shortcut_candidates_from_event(cls, event) -> list[str]:
        """Key sequences an event may stand for, across keyboard layouts.

        Symbols such as "/" need Shift (Swedish: Shift+7) or Option on many
        layouts, and macOS may report the physical key instead of the
        symbol. Besides the literal sequence, also try the typed character
        with only Cmd/Ctrl, so "⌘/" matches however the "/" was produced.
        """
        candidates = [cls._shortcut_text_from_event(event)]
        key = int(event.key())
        modifiers = event.modifiers()
        command_modifiers = modifiers & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        command_value = (
            int(command_modifiers.value)
            if hasattr(command_modifiers, "value")
            else int(command_modifiers)
        )
        symbol_keys = []
        text = event.text()
        if len(text) == 1 and text.isprintable() and not text.isalnum():
            symbol_keys.append(ord(text))
        is_letter = int(Qt.Key.Key_A) <= key <= int(Qt.Key.Key_Z)
        if not is_letter and 0x20 < key < 0x7F and not chr(key).isalnum():
            symbol_keys.append(key)
        for symbol in symbol_keys:
            candidates.append(
                QKeySequence(command_value | symbol).toString(
                    QKeySequence.SequenceFormat.PortableText
                )
            )
        return [value for value in dict.fromkeys(candidates) if value]

    @staticmethod
    def _shortcut_text_from_string(value: str) -> str:
        return QKeySequence(str(value)).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    @staticmethod
    def _shortcut_focus_is_editing(widget) -> bool:
        if widget is None:
            return False
        editing_types = (
            QAbstractSpinBox,
            QComboBox,
            QKeySequenceEdit,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
        )
        return isinstance(widget, editing_types)

    def _key_is_typed(self, event) -> bool:
        """Whether a key belongs to what has the keyboard, and is no
        command: in a field, an open menu or list, and for letters in a
        table, list or tree, where they start to edit a cell or jump to a
        name ("nan" typed over a cell of Edit data made two datasets). The
        letters of the Data Browser's list are commands."""
        focus = QApplication.focusWidget()
        if QApplication.activePopupWidget() is not None or self._shortcut_focus_is_editing(focus):
            return True
        commanded = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        return (
            isinstance(focus, (QAbstractItemView, QMenuBar))
            and not self.workspace.data_tree_has_focus()
            and not commanded
            and len(event.text()) == 1
            and event.text().isprintable()
        )

    def _handle_command_shortcut(self, watched, event) -> bool:
        if event.isAutoRepeat():
            return False
        if QApplication.activeModalWidget() is not None:
            # The application's event filter sees the keys of a dialog too:
            # "A" in a message box, or during an All chunks run, would start
            # a command behind it.
            return False
        if self._key_is_typed(event):
            return False
        for sequence in self._shortcut_candidates_from_event(event):
            for command_id in self._shortcut_to_commands.get(sequence, []):
                command = self._commands.get(command_id)
                if command is not None and command.is_enabled():
                    self.run_command(command_id)
                    return True
        return False

    def _build_command_registry(self) -> None:
        has_active = lambda: self._active_context(show_message=False, complex_ok=True) is not None
        has_histogram_target = (
            lambda: self._active_histogram_target() is not None
        )
        has_selection = lambda: self.workspace.selected_item_id() is not None

        def can_edit_selected(*, image: bool = False) -> bool:
            """For what changes the dataset selected in the Data Browser,
            whichever image is active."""
            item = self.experiment.get(self.workspace.selected_item_id() or "")
            return (
                item is not None
                and item.kind != "backup"
                and (item.is_image or not image)
                and not (self._alignment_running and item.item_id == self._alignment_target_id)
            )

        def has_active_stack() -> bool:  # as the panel's Average stack
            context = self._active_context(show_message=False, complex_ok=True)
            return context is not None and context[0].stack.n_images > 1

        def has_active_4d() -> bool:
            context = self._active_context(show_message=False, complex_ok=True)
            return context is not None and context[0].is_4d

        def image_count() -> int:
            return sum(1 for item in self.experiment.items() if item.is_image)

        # Interactive XMCD needs exactly two datasets selected in the browser.
        two_selected = lambda: len(self.workspace.selected_item_ids()) == 2
        # Data Browser shortcuts act only while the browser has focus, so
        # keys such as Return, Space and Delete keep their usual meaning
        # everywhere else.
        browser_focus = lambda: (
            self._window_before_menu_bar() is None and self.workspace.data_tree_has_focus()
        )
        browser_active = lambda: self.workspace.data_browser_is_active()
        commands = [
            UserCommand(
                "display",
                "Display selected dataset",
                lambda: self.workspace._emit_display_selected(),
                "Data",
                has_selection,
            ),
            UserCommand(
                "repeat_processing",
                "Repeat processing on other datasets",
                self.repeat_processing,
                "Image processing",
                self.can_repeat_processing,
            ),
            UserCommand(
                "equal_lateral_dimensions",
                "Set equal lateral dimensions",
                self.set_equal_lateral_dimensions,
                "Data",
                self.can_set_equal_lateral_dimensions,
            ),
            UserCommand(
                "metadata",
                "Show selected metadata",
                lambda: self.workspace._emit_metadata_selected(),
                "Data",
                has_selection,
            ),
            UserCommand(
                "scaling",
                "Set dataset scaling",
                lambda: self.workspace._emit_scaling_selected(),
                "Data",
                can_edit_selected,
            ),
            UserCommand(
                "average",
                "Average active stack",
                self.average_active_stack,
                "Image processing",
                has_active_stack,
                "A",
            ),
            UserCommand(
                "rotate",
                "Rotate axes",
                self.rotate_active_axes,
                "Image processing",
                has_active,
            ),
            *(
                UserCommand(
                    command_id,
                    label,
                    callback,
                    "4D data processing",
                    has_active_4d,
                )
                for command_id, label, callback in (
                    ("chunks_extract", "Extract chunk", self.extract_active_chunks),
                    ("chunks_split", "Split chunks to folder", self.split_active_chunks_to_folder),
                    ("chunks_remove", "Remove chunks", self.remove_active_chunks),
                    ("chunks_swap", "Swap layers and chunks (z ↔ t)", self.swap_active_layers_and_chunks),
                    ("chunks_average", "Average chunks", lambda: self.reduce_active_chunks("mean")),
                    ("chunks_sum", "Sum chunks", lambda: self.reduce_active_chunks("sum")),
                )
            ),
            *(
                UserCommand(command_id, label, callback, "Plot", has_active_4d)
                for command_id, label, callback in (
                    ("chunks_t_profile", "t profile (4D)", self.plot_t_profile),
                    ("chunks_tz_map", "t–z map (4D)", self.make_active_tz_map),
                )
            ),
            UserCommand(
                "complex_extract",
                "Extract parts of complex data to datasets",
                self.extract_complex_parts,
                "Image processing",
                lambda: self._complex_target() is not None,
            ),
            UserCommand(
                "complex_phase_ramp",
                "Remove phase ramp of complex data",
                self.remove_phase_ramp,
                "Image processing",
                lambda: self._complex_target() is not None,
            ),
            UserCommand(
                "complex_combine",
                "Combine two datasets as complex",
                self.combine_selected_as_complex,
                "Image processing",
                two_selected,
            ),
            UserCommand(
                "chunks_combine",
                "Combine selected stacks into 4D",
                lambda: self.combine_stacks_to_4d(self.workspace.selected_item_ids()),
                "4D data processing",
                lambda: len(self.workspace.selected_item_ids()) >= 2,
            ),
            UserCommand(
                "bin",
                "Image binning",
                self.bin_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "resample",
                "Image resampling",
                self.resample_active_image,
                "Image processing",
                has_active,
                "Shift+R",
            ),
            UserCommand(
                "background",
                "Remove background",
                self.remove_active_background,
                "Image processing",
                has_active,
                "B",
            ),
            UserCommand(
                "filter",
                "Apply image filter",
                self.filter_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "threshold",
                "Apply image threshold",
                self.threshold_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "edges",
                "Detect image edges",
                self.detect_active_edges,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "convert_angles_to_k",
                "Convert angles to k (photoemission: momentum in 1/Å)",
                self.convert_angles_to_k,
                "Data",
                self.can_convert_angles_to_k,
            ),
            UserCommand(
                "second_derivative",
                "Second derivative and curvature (sharpen bands)",
                self.second_derivative_active_image,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "z_profile",
                "Plot z-profile",
                self.plot_z_profile,
                "Plot",
                has_active,
                "Z",
            ),
            UserCommand(
                "line_profile",
                "Plot line profile",
                self.launch_line_profile_shortcut,
                "Plot",
                has_active,
                "L",
            ),
            UserCommand(
                "xps_profile",
                "Plot XPS profile",
                self.launch_xps_profile,
                "Plot",
                has_active,
            ),
            UserCommand(
                "xps_from_saved_settings",
                "XPS profiles from saved settings",
                self.xps_profiles_from_saved_settings,
                "Profilers",
                has_selection,
            ),
            UserCommand(
                "line_slice",
                "Plot plane profile",
                self.plot_line_slice,
                "Plot",
                has_active,
                "P",
            ),
            UserCommand(
                "xmcd",
                "Calculate XMC(L)D",
                self.calculate_selected_xmcd,
                "Magnetism/FE",
                None,
                "X",
            ),
            UserCommand(
                "interactive_xmcd",
                "Interactive XMCD",
                self.open_interactive_xmcd,
                "Magnetism/FE",
                two_selected,
                "Shift+X",
            ),
            UserCommand(
                "xmld",
                "Fit XMLD map",
                self.fit_selected_xmld_map,
                "Magnetism/FE",
            ),
            UserCommand(
                "domain_segmentation",
                "Domain segmentation",
                self.segment_active_domains,
                "Magnetism/FE",
                has_active,
            ),
            UserCommand(
                "domain_polar",
                "Make domain polar plot",
                self.make_domain_polar_plot,
                "Plot",
                lambda: image_count() >= 2,  # an angle map and a radius map
            ),
            UserCommand(
                "angle_histogram",
                "Angle histogram",
                self.show_angle_histogram,
                "Plot",
                lambda: image_count() >= 1,
            ),
            UserCommand(
                "arrow_map",
                "Arrow map of an angle map",
                self.open_arrow_map_dialog,
                "Magnetism/FE",
                has_active,
            ),
            UserCommand(
                "rgb_composite",
                "RGB composite of three maps",
                self.show_rgb_composite,
                "Plot",
                lambda: image_count() >= 1,
            ),
            UserCommand(
                "slice_viewer",
                "Slice viewer: a stack along rows, columns and layers",
                self.open_slice_viewer,
                "View",
                self.can_view_slices,
            ),
            UserCommand(
                "saved_profiles_overview",
                "Saved profiles of the active image",
                self.show_active_saved_profiles,
                "Plot",
                self._active_has_saved_profiles,
            ),
            UserCommand(
                "save_graph",
                "Save graph of the active image (Profiles > Saved Graphs recreates it)",
                self.save_graph,
                "Plot",
                lambda: self._graph_target() is not None,
            ),
            UserCommand(
                "export_graphics",
                "Export graphics of the active image (size, resolution, PDF/SVG)",
                self.export_graphics,
                "Plot",
                self._can_export_graphics,
                EXPORT_GRAPHICS_SHORTCUT,
            ),
            UserCommand(
                "stxm_spectrum",
                "OD spectrum of the ROI (STXM)",
                self.stxm_spectrum,
                "Plot",
                has_active,
            ),
            UserCommand(
                "sum_rules",
                "XMCD sum rules (orbital and spin moments)",
                self.open_sum_rules,
                "Plot",
                lambda: len(self._sum_rule_sources()) >= 2,
            ),
            UserCommand(
                "stxm_od",
                "Optical density (STXM)",
                self.stxm_optical_density,
                "STXM",
                has_active,
            ),
            UserCommand(
                "stxm_map",
                "Element map (STXM)",
                self.stxm_element_map,
                "STXM",
                has_active,
            ),
            UserCommand(
                "stxm_reference_fit",
                "Reference fit: maps of known spectra (STXM)",
                self.open_reference_fit,
                "STXM",
            ),
            UserCommand(
                "peak_fit",
                "Peak fitting (XPS/XAS) of the active 1D profile",
                self.open_peak_fit,
                "Profilers",
                lambda: self._one_d_operations_target is not None,
            ),
            UserCommand(
                "quantify",
                "Atomic % from the peak fits (Quantify)",
                self.open_quantify,
                "Profilers",
            ),
            UserCommand(
                "xps_reference",
                "Photoemission database (XPS reference data)",
                self.show_xps_reference,
                "References",
            ),
            # Applying is the frequent one, so it has the plain key; saving
            # replaces the saved view, so it takes Shift.
            UserCommand(
                "save_view",
                "Save active view",
                self.save_active_roi_view,
                "View",
                has_active,
                "Shift+S",
            ),
            UserCommand(
                "apply_view",
                "Apply saved view to active window",
                self.apply_saved_roi_view,
                "View",
                has_active,
                "S",
            ),
            UserCommand(
                "range_panel",
                "Show contrast/range panel",
                self.toggle_active_histogram,
                "View",
                has_histogram_target,
                "R",
            ),
            UserCommand(
                "square_image",
                "Toggle square image",
                self.toggle_active_square_image,
                "View",
                has_active,
                "N",
            ),
            # The command id stays: saved keys, Favorites and Recent use it.
            UserCommand(
                "save_display_defaults",
                "Grab window settings (range and Lock, colormap, 1:1, Tight)",
                self.grab_active_display_settings,
                "View",
                has_active,
            ),
            UserCommand(
                "apply_display_settings",
                "Apply grabbed settings to active window",
                self.apply_grabbed_display_settings,
                "View",
                has_active,
                "Shift+C",
            ),
            UserCommand(
                "auto_drift",
                "Automatic drift correction panel",
                self.show_auto_drift_panel,
                "Drift correction",
                has_active,
                "D",
            ),
            UserCommand(
                "manual_drift",
                "Manual drift correction panel",
                self.show_manual_drift_panel,
                "Drift correction",
                has_active,
                "Shift+D",
            ),
            UserCommand(
                "restore_drift_backup",
                "Restore image from backup",
                self.restore_original_stack,
                "Drift correction",
                has_active,
                "Shift+B",
            ),
            UserCommand(
                "measure_distance",
                "Measure distance",
                lambda: self.start_active_measurement("distance"),
                "Measurements",
                has_active,
                "I",
            ),
            UserCommand(
                "drawing_tools",
                "Drawing tools (text, arrows, shapes)",
                self.toggle_drawing_tools,
                "View",
                None,
                "Ctrl+T",
            ),
            UserCommand(
                "info_cursor",
                "Show info: cursor A on the image or graph",
                self.toggle_info_cursor,
                "View",
                lambda: not browser_focus()
                and self._info_cursor_window() is not None,
                "Ctrl+I",
            ),
            UserCommand(
                "extract_layers",
                "Extract stack layers",
                self.extract_active_images,
                "Image processing",
                has_active,
                "Shift+E",
            ),
            UserCommand(
                "fft",
                "FFT of image or stack",
                self.fft_active_stack,
                "Image processing",
                has_active,
                "Shift+F",
            ),
            UserCommand(
                "fft_filter",
                "FFT filtering (interactive)",
                self.open_fft_filter,
                "Image processing",
                lambda: can_edit_selected(image=True),
            ),
            UserCommand(
                "rotate_image",
                "Rotate image (interactive)",
                self.open_image_rotation,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "centre_histogram",
                "Centre histogram (Gaussian fit)",
                self.centre_active_histogram,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "normalise_by_stack",
                "Normalise by stack",
                self.normalize_active_stack_by_stack,
                "Image processing",
                has_active,
            ),
            UserCommand(
                "load_matching_files",
                "Load files matching a pattern",
                self.show_pattern_loader,
                "Data",
            ),
            UserCommand(
                "linked_view",
                "Link or unlink graph sliders",
                self.toggle_linked_view,
                "View",
                has_active,
                "Shift+L",
            ),
            UserCommand(
                "copy_active_image",
                "Make copy of active image",
                self.copy_active_image_shortcut,
                "Data",
                has_active,
                "Shift+O",
            ),
            UserCommand(
                "unpack_to_sources",
                "Unpack stack layers to source waves",
                self.unpack_active_stack_to_sources,
                "Image processing",
                has_active,
                "Ctrl+Shift+U",
            ),
            UserCommand(
                "current_data_folder",
                "Set current data folder",
                self.set_shortcut_current_data_folder,
                "Data Browser",
                None,
                "Ctrl+F",
            ),
            UserCommand(
                "shortcut_cheatsheet",
                "Show keyboard shortcuts",
                self.toggle_shortcut_cheatsheet,
                "Workspace",
                None,
                "Ctrl+Shift+H",
            ),
            UserCommand(
                "browser_display",
                "Display selected datasets",
                self.workspace.display_selected_items,
                "Data Browser",
                browser_focus,
                "Return",
            ),
            UserCommand(
                "browser_rename",
                "Rename selected item",
                self.workspace.rename_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+R",
            ),
            UserCommand(
                "browser_remove",
                "Remove selected items",
                self.workspace.remove_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+Backspace",
            ),
            UserCommand(
                "browser_new_folder",
                "New data folder",
                self.workspace.create_folder,
                "Data Browser",
                browser_active,
                "Ctrl+Shift+N",
            ),
            UserCommand(
                "browser_info",
                "Show metadata",
                self.workspace.show_selected_metadata,
                "Data Browser",
                browser_focus,
                "Ctrl+I",
            ),
            UserCommand(
                "browser_details",
                "Show or hide details",
                self.workspace.toggle_details,
                "Data Browser",
                browser_focus,
                "Space",
            ),
            UserCommand(
                "browser_filter",
                "Filter Data Browser by name",
                self.workspace.show_tree_filter,
                "Data Browser",
                browser_active,
                "Ctrl+Shift+F",
            ),
            UserCommand(
                "browser_duplicate",
                "Duplicate selected datasets",
                self.workspace.duplicate_selected,
                "Data Browser",
                browser_focus,
                "Ctrl+D",
            ),
            UserCommand(
                "browser_make_stack",
                "Make stack from selected images",
                self.workspace.make_stack_from_selection,
                "Data Browser",
                browser_focus,
                "Ctrl+Shift+M",
            ),
            UserCommand(
                "workplace_spaces",
                "Show Spaces",
                self.show_workplace_spaces,
                "Workspace",
            ),
            UserCommand(
                "tasks",
                "Show background tasks",
                self._show_task_center,
                "Workspace",
            ),
            UserCommand(
                "processing",
                "Show Operations",
                self._show_processing_window,
                "Workspace",
            ),
            UserCommand(
                "spectral_pca",
                "Spectral PCA / clusters",
                self.open_spectral_pca,
                "Workspace",
            ),
            UserCommand(
                "pca_background",
                "Robust PCA background",
                self.open_pca_background,
                "Workspace",
            ),
            UserCommand(
                "particle_analysis",
                "Particle analysis",
                self.open_particle_analysis,
                "Workspace",
            ),
            UserCommand(
                "shortcuts",
                "Keyboard shortcuts",
                self.show_shortcut_editor,
                "Workspace",
            ),
            *self._window_and_help_commands(),
            *self._update_commands(),
        ]
        # Commands that change the active dataset's data are unavailable for
        # the dataset that drift correction is still working on.
        editable = lambda: (
            has_active() and not self._active_item_is_aligning()
        )
        commands = [
            replace(command, enabled=editable)
            if command.command_id in DATA_EDIT_COMMANDS
            else command
            for command in commands
        ]
        self._commands = {command.command_id: command for command in commands}

    def toggle_shortcut_cheatsheet(self) -> None:
        """Show or hide the floating keyboard-shortcut cheatsheet."""
        panel = self.shortcut_cheatsheet
        if panel is not None and panel.isVisible():
            panel.close()
            return
        if panel is None:
            panel = ShortcutCheatsheet(self)
            panel.edit_requested.connect(self.show_shortcut_editor)
            self.shortcut_cheatsheet = panel
        shortcuts = self._effective_command_shortcuts()
        panel.set_entries(
            command_entries(self._commands.values(), shortcuts)
            + general_entries(),
            toggle_keys=self._cheatsheet_keys_text(shortcuts),
        )
        show_remembered(panel, "shortcut_cheatsheet", self, activate=True)
        panel.filter_edit.setFocus()

    def _cheatsheet_keys_text(self, shortcuts: dict[str, str]) -> str:
        keys = [shortcuts.get("shortcut_cheatsheet", "")]
        if keys[0] == self._command_default_shortcuts().get("shortcut_cheatsheet"):
            keys.extend(COMMAND_SHORTCUT_ALIASES.get("shortcut_cheatsheet", ()))
        shown = [native_shortcut_text(key) for key in keys if key]
        return " or ".join(shown)

    def show_command_palette(self) -> None:
        # Where the user was: the palette takes the focus while it is open,
        # but which commands apply, and to what, depends on it.
        front = self._front_window()
        focus = self._focused_widget()
        dialog = CommandPaletteDialog(
            list(self._commands.values()),
            self._favorite_commands,
            self._recent_commands,
            self,
        )
        dialog.favorite_toggled.connect(self.set_command_favorite)
        dialog.exec()
        command_id = dialog.chosen_command
        dialog.deleteLater()
        if command_id is None:
            return
        self._command_context = (front, focus)
        try:
            if front is not None and not sip.isdeleted(front):
                front.activateWindow()
                front.raise_()
            if focus is not None and not sip.isdeleted(focus):
                focus.setFocus()
            QApplication.processEvents()
            # Availability was checked when the palette opened.
            self.run_command(command_id, check_enabled=False)
        finally:
            self._command_context = None

    def run_command(self, command_id: str, *, check_enabled: bool = True) -> None:
        command = self._commands.get(str(command_id))
        if command is None or (check_enabled and not command.is_enabled()):
            return
        command.callback()
        self._recent_commands = [
            command.command_id,
            *(
                value
                for value in self._recent_commands
                if value != command.command_id
            ),
        ][:10]
        self.settings.setValue("commands/recent", self._recent_commands)
        self._rebuild_command_menus()

    def run_menu_command(self, command_id: str) -> None:
        """What a menu's entry does: run its command. On the Mac the entry's
        key comes here too (the menu bar takes it before the window in front),
        and the entry is on or greyed out as of the last time the menus were
        refreshed. So where its command does not apply, another one of the
        same key may: ⌘I is Info Cursor in the View menu, and Show metadata
        in the Data Browser."""
        # (The Mac's menu bar is no menu that opens, for a key.)
        if not number_boxes.take_typed():
            return
        command = self._commands.get(command_id)
        if command is not None and not command.is_enabled():
            key = self._effective_command_shortcuts().get(command_id, "")
            command_id = next(
                (
                    other
                    for other in self._shortcut_to_commands.get(key, [])
                    if self._commands[other].is_enabled()
                ),
                command_id,
            )
        self.run_command(command_id)

    def _command_default_shortcuts(self) -> dict[str, str]:
        return {
            command_id: self._shortcut_text_from_string(
                command.default_shortcut
            )
            for command_id, command in self._commands.items()
            if command.default_shortcut
        }

    def _load_command_shortcuts(self) -> dict[str, str]:
        raw = self.settings.value(COMMAND_SHORTCUTS_SETTINGS_KEY, "")
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        if not isinstance(decoded, dict):
            return {}
        return {
            str(command_id): self._shortcut_text_from_string(str(shortcut))
            for command_id, shortcut in decoded.items()
        }

    def _save_command_shortcuts(self) -> None:
        defaults = self._command_default_shortcuts()
        overrides = {
            command_id: shortcut
            for command_id, shortcut in self._command_shortcuts.items()
            if shortcut != defaults.get(command_id, "")
        }
        self.settings.setValue(
            COMMAND_SHORTCUTS_SETTINGS_KEY,
            json.dumps(overrides, sort_keys=True),
        )
        self.settings.sync()

    def _effective_command_shortcuts(self) -> dict[str, str]:
        defaults = self._command_default_shortcuts()
        chosen = self._command_shortcuts
        # A key the user gave a command stays theirs: a default that is the
        # same key (of a command added by an update, say) gives way.
        taken = {
            shortcut
            for command_id, shortcut in chosen.items()
            if shortcut and shortcut != defaults.get(command_id, "")
        }
        shortcuts = {
            command_id: shortcut
            for command_id, shortcut in defaults.items()
            if command_id in chosen or shortcut not in taken
        }
        shortcuts.update(chosen)
        return {
            command_id: shortcut
            for command_id, shortcut in shortcuts.items()
            if command_id in self._commands and shortcut
        }

    def _install_command_shortcuts(self) -> None:
        shortcuts = self._effective_command_shortcuts()
        self._shortcut_to_command = {}
        self._shortcut_to_commands = {}
        for command_id, shortcut in shortcuts.items():
            if shortcut not in self._shortcut_to_command:
                self._shortcut_to_command[shortcut] = command_id
            self._shortcut_to_commands.setdefault(shortcut, []).append(command_id)
        # Extra keys that run a command when it keeps its default shortcut.
        defaults = self._command_default_shortcuts()
        for command_id, aliases in COMMAND_SHORTCUT_ALIASES.items():
            if shortcuts.get(command_id) != defaults.get(command_id):
                continue
            for alias in aliases:
                alias = self._shortcut_text_from_string(alias)
                self._shortcut_to_command.setdefault(alias, command_id)
                commands = self._shortcut_to_commands.setdefault(alias, [])
                if command_id not in commands:
                    commands.append(command_id)
        self.workspace.set_shortcut_hints(
            {
                command_id: shortcut
                for command_id, shortcut in shortcuts.items()
                if shortcut
            }
        )
        if getattr(self, "line_slice_window", None) is not None:
            self.line_slice_window.set_histogram_shortcut(
                shortcuts.get("range_panel", "")
            )

    def show_shortcut_editor(self) -> None:
        defaults = self._command_default_shortcuts()
        shortcuts = self._effective_command_shortcuts()
        # Keys the menus hold (⌘S, ⌘Z, ⌘K…), unless a command shares one
        # by default (⌘⌫: Remove in the Data Browser).
        reserved = {
            entry.sequence: entry.description
            for entry in general_entries()
            if entry.sequence
            and self._shortcut_text_from_string(entry.sequence) not in defaults.values()
        }
        dialog = ShortcutEditorDialog(
            list(self._commands.values()),
            shortcuts,
            defaults,
            self,
            reserved=reserved,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._command_shortcuts = {
            command_id: self._shortcut_text_from_string(shortcut)
            for command_id, shortcut in dialog.shortcuts().items()
        }
        self._save_command_shortcuts()
        self._install_command_shortcuts()
        self._rebuild_command_menus()
        self.notify("Keyboard shortcuts saved.")

    def set_command_favorite(self, command_id: str, pinned: bool) -> None:
        if pinned:
            self._favorite_commands.add(str(command_id))
        else:
            self._favorite_commands.discard(str(command_id))
        self.settings.setValue(
            "commands/favorites",
            sorted(self._favorite_commands),
        )
        self._rebuild_command_menus()

    def _rebuild_command_menus(self) -> None:
        self._refresh_subject_menus()
        self._refresh_window_and_help_menus()
        shortcuts = self._effective_command_shortcuts()
        for menu, ids in (
            (self.favorites_menu, sorted(self._favorite_commands)),
            (self.recent_menu, self._recent_commands),
        ):
            menu.clear()
            for command_id in ids:
                command = self._commands.get(command_id)
                if command is None:
                    continue
                shortcut = shortcuts.get(command_id, "")
                label = (
                    f"{command.label}\t{shortcut}"
                    if shortcut
                    else command.label
                )
                action = add_menu_entry(menu, label)
                action.setEnabled(command.is_enabled())
                action.triggered.connect(
                    lambda _checked=False, value=command_id: self.run_menu_command(value)
                )
            if not menu.actions():
                empty = menu.addAction("None")
                empty.setEnabled(False)

    def _init_commands(self) -> None:
        """The commands and their keys (filled by _build_command_registry
        and _install_command_shortcuts), favorites and recent commands."""
        self._commands: dict[str, UserCommand] = {}
        self._shortcut_to_command: dict[str, str] = {}
        # A key may serve several commands; the first one that applies
        # where you are runs (⌘I: metadata in the Data Browser, cursor A
        # on an image or graph).
        self._shortcut_to_commands: dict[str, list[str]] = {}
        self._command_shortcuts: dict[str, str] = (
            self._load_command_shortcuts()
        )
        self._favorite_commands = set(
            self.settings.value("commands/favorites", [], type=list) or []
        )
        self._recent_commands = list(
            self.settings.value("commands/recent", [], type=list) or []
        )
