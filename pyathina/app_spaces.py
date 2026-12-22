"""Spaces: named groups of windows (Window > Spaces). Each window has a key
(an image window, a profile, a tool window…); a space lists the keys it
holds, the views show one space, the windows in none (orphans) or all, and
windows a view hid come back with it. MainWindow takes these methods from
:class:`SpacesMixin`; the panel is :mod:`pyathina.spaces`.
"""

from __future__ import annotations

import weakref

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina.analysis import get_analysis_metadata
from pyathina.panel_windows import IndividualProcessingWindow
from pyathina.ui_features import defer_call
from pyathina.window_placement import show_remembered
from pyathina.spaces import SpacesPanel

WORKPLACE_SPACES_METADATA_KEY = "pyathina_workplace_spaces"
PINNED_SPACE_TAG = "__pinned__"
SPACE_UTILITY_WINDOW_KEYS = {
    "operations",
    "one_d_operations",
    "four_d_processing",
    "tasks",
}


class SpacesMixin:
    """The Spaces methods of MainWindow (``self`` is the main window)."""

    def _connect_spaces_panel(self) -> None:
        """Connect the independent Spaces controller."""
        self.spaces_panel.new_requested.connect(self.create_workplace_space)
        self.spaces_panel.delete_requested.connect(
            self.delete_active_workplace_space
        )
        self.spaces_panel.show_all_requested.connect(
            lambda: self.set_workplace_space_mode("all")
        )
        self.spaces_panel.show_orphans_requested.connect(
            lambda: self.set_workplace_space_mode("orphans")
        )
        self.spaces_panel.row_clicked.connect(
            self._workplace_space_row_clicked
        )
        self.spaces_panel.rename_requested.connect(
            self.rename_workplace_space
        )

    def _workplace_spaces_state(self) -> dict:
        """Return a normalized, experiment-persistent Spaces state."""
        state = self.experiment.metadata.get(WORKPLACE_SPACES_METADATA_KEY)
        if not isinstance(state, dict):
            state = {}
            self.experiment.metadata[WORKPLACE_SPACES_METADATA_KEY] = state
        spaces = state.get("spaces")
        if not isinstance(spaces, list) or not spaces:
            spaces = [{"name": "Main"}]
            state["spaces"] = spaces
        normalized = []
        seen = set()
        for entry in spaces:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            if not name or name.casefold() in seen:
                continue
            seen.add(name.casefold())
            normalized.append({"name": name})
        if not normalized:
            normalized = [{"name": "Main"}]
        state["spaces"] = normalized
        state["active_index"] = max(
            0,
            min(int(state.get("active_index", 0)), len(normalized) - 1),
        )
        if state.get("mode") not in {"space", "all", "orphans"}:
            state["mode"] = "space"
        if not isinstance(state.get("assignments"), dict):
            state["assignments"] = {}
        return state

    def _space_window_entries(self) -> list[tuple[str, object]]:
        """Return currently existing windows with stable assignment keys."""
        entries = [
            ("operations", self.processing_window),
            ("one_d_operations", self.one_d_operations_window),
            ("four_d_processing", self.four_d_processing_window),
            ("tasks", self.task_center),
        ]
        if self.python_console_window is not None:
            entries.append(("python_console", self.python_console_window))
        entries.extend(
            (f"operation_panel:{panel_id}", window)
            for panel_id, window in self.individual_processing_windows.items()
        )
        entries.extend(
            (f"image:{item_id}", window)
            for item_id, window in self.stack_display_windows.items()
        )
        entries.extend(
            (f"image_instance:{display_id}", window)
            for display_id, window
            in self.additional_stack_display_windows.items()
        )
        entries.extend(
            (f"profile:{profile_id}", window)
            for profile_id, window in self._all_saved_profile_entries()
        )
        entries.extend(
            (f"metadata:{item_id}", window)
            for item_id, window in self.metadata_windows.items()
        )
        entries.extend(
            (f"folder_note:{folder_id}", window)
            for folder_id, window in self.folder_note_windows.items()
        )
        entries.extend(
            (f"notebook:{notebook_id}", window)
            for notebook_id, window in self.notebook_windows.items()
        )
        entries.extend(
            (f"profile_overview:{source_id}", window)
            for source_id, window in self.saved_profile_overview_windows.items()
        )
        for key, attribute in (
            ("live_profile:z", "z_profile_window"),
            ("live_profile:t", "t_profile_window"),
            ("live_profile:line", "line_profile_window"),
            ("live_profile:plane", "line_slice_window"),
        ):
            window = getattr(self, attribute)
            if window is not None:
                entries.append((key, window))
        seen_xps_windows = set()
        for source_id, window in self.xps_profile_windows.items():
            if window is None:
                continue
            seen_xps_windows.add(id(window))
            entries.append((f"live_profile:xps:{source_id}", window))
        if (
            self.xps_profile_window is not None
            and id(self.xps_profile_window) not in seen_xps_windows
        ):
            source_id = (
                self._profile_window_source_id(self.xps_profile_window)
                or "active"
            )
            entries.append(
                (f"live_profile:xps:{source_id}", self.xps_profile_window)
            )
        return entries

    def _space_key_for_window(self, target) -> str | None:
        for key, window in self._space_window_entries():
            if window is target:
                return key
        return None

    def _remap_space_key(self, old_key: str, new_key: str) -> None:
        """A window's key changes to that of one that was closed: it keeps
        its own space (or none), not the other's."""
        state = self.experiment.metadata.get(WORKPLACE_SPACES_METADATA_KEY)
        assignments = state.get("assignments") if isinstance(state, dict) else None
        if not isinstance(assignments, dict):
            return
        assignments.pop(new_key, None)
        if old_key in assignments:
            assignments[new_key] = assignments.pop(old_key)

    def _space_key_for_display_key(self, display_key: str) -> str | None:
        key = str(display_key or "")
        if not key:
            return None
        if key in self.stack_display_windows:
            return f"image:{key}"
        if key in self.additional_stack_display_windows:
            return f"image_instance:{key}"
        if (
            self.line_slice_window is not None
            and key == str(getattr(self.line_slice_window, "display_id", ""))
        ):
            return "live_profile:plane"
        return None

    @staticmethod
    def _space_key_is_image_like(key: str) -> bool:
        return (
            str(key).startswith("image:")
            or str(key).startswith("image_instance:")
            or str(key) == "live_profile:plane"
        )

    @staticmethod
    def _space_key_is_profile_like(key: str) -> bool:
        return (
            str(key).startswith("live_profile:")
            or str(key).startswith("profile:")
            or str(key).startswith("profile_overview:")
        )

    def _space_display_key_for_entry(self, key: str, window) -> str:
        if self._space_key_is_image_like(key):
            return str(getattr(window, "display_id", "") or "")
        return ""

    def _space_source_item_id_for_entry(self, key: str, window) -> str:
        if str(key).startswith("image:") or str(key).startswith(
            "image_instance:"
        ):
            return str(getattr(window, "item_id", "") or "")
        if str(key).startswith("profile_overview:"):
            return str(key).split(":", 1)[1]
        if str(key).startswith("profile:"):
            item = self.experiment.get(str(getattr(window, "item_id", "")))
            metadata = get_analysis_metadata(item) if item is not None else None
            source = metadata.get("source", {}) if isinstance(metadata, dict) else {}
            if isinstance(source, dict):
                return str(source.get("item_id", "") or "")
            return ""
        if str(key).startswith("live_profile:xps:"):
            source_id = self._profile_window_source_id(window)
            if source_id:
                return source_id
            fallback = str(key).rsplit(":", 1)[-1]
            return "" if fallback == "active" else fallback
        if str(key).startswith("live_profile:"):
            return self._profile_window_source_id(window)
        return ""

    def _space_directly_linked_window_keys(
        self,
        seed_key: str,
    ) -> set[str]:
        entries = dict(self._space_window_entries())
        seed_window = entries.get(seed_key)
        if seed_window is None or seed_key in SPACE_UTILITY_WINDOW_KEYS:
            return set()
        seed_display_key = self._space_display_key_for_entry(
            seed_key,
            seed_window,
        )
        seed_source_display_key = str(
            getattr(seed_window, "_source_display_id", "") or ""
        )
        seed_source_item_id = self._space_source_item_id_for_entry(
            seed_key,
            seed_window,
        )
        seed_is_image_like = self._space_key_is_image_like(seed_key)
        seed_is_profile_like = self._space_key_is_profile_like(seed_key)

        linked_keys = set()
        linked_display_key = self._linked_views.get(seed_display_key)
        if (
            seed_display_key
            and linked_display_key
            and self._linked_views.get(str(linked_display_key))
            == seed_display_key
        ):
            linked_space_key = self._space_key_for_display_key(
                str(linked_display_key)
            )
            if linked_space_key is not None:
                linked_keys.add(linked_space_key)

        for candidate_key, candidate_window in entries.items():
            if (
                candidate_key == seed_key
                or candidate_key in SPACE_UTILITY_WINDOW_KEYS
            ):
                continue
            candidate_display_key = self._space_display_key_for_entry(
                candidate_key,
                candidate_window,
            )
            candidate_source_display_key = str(
                getattr(candidate_window, "_source_display_id", "") or ""
            )
            candidate_source_item_id = self._space_source_item_id_for_entry(
                candidate_key,
                candidate_window,
            )
            candidate_is_image_like = self._space_key_is_image_like(
                candidate_key
            )
            candidate_is_profile_like = self._space_key_is_profile_like(
                candidate_key
            )
            if candidate_is_profile_like and not candidate_window.isVisible():
                continue

            if (
                seed_display_key
                and candidate_source_display_key == seed_display_key
            ):
                linked_keys.add(candidate_key)
                continue
            if (
                candidate_display_key
                and seed_source_display_key == candidate_display_key
            ):
                linked_keys.add(candidate_key)
                continue
            if (
                seed_source_item_id
                and candidate_source_item_id == seed_source_item_id
                and (
                    (seed_is_image_like and candidate_is_profile_like)
                    or (seed_is_profile_like and candidate_is_image_like)
                )
            ):
                linked_keys.add(candidate_key)
        return linked_keys

    def _space_linked_window_group_keys(self, key: str) -> set[str]:
        group = {str(key)}
        pending = [str(key)]
        while pending:
            current = pending.pop()
            for linked_key in self._space_directly_linked_window_keys(current):
                if linked_key in group:
                    continue
                group.add(linked_key)
                pending.append(linked_key)
        return group

    def _register_space_window(self, window) -> None:
        """A window the user opens joins the selected space, with the Spaces
        panel open or not, so no new window is left without a space; while
        the orphans are shown it is one of them (given to a space that is not
        shown, it was gone when the experiment was opened again).

        A window that belonged to another space moves to the selected one
        (it is on screen now; that space is hidden), and a pinned window
        stays pinned. Windows restored with an experiment are marked known
        before they show, so they keep the space saved with it.
        """
        key = self._space_key_for_window(window)
        if key is None or key in SPACE_UTILITY_WINDOW_KEYS:
            return
        if window in self._spaces_known_windows:
            return
        if not window.isVisible():
            return  # closed again before this ran: it registers when shown
        self._spaces_known_windows.add(window)
        state = self._workplace_spaces_state()
        active_name = state["spaces"][state["active_index"]]["name"]
        orphans = state["mode"] == "orphans"
        previous = state["assignments"].get(key)
        if previous not in {None if orphans else active_name, PINNED_SPACE_TAG}:
            if orphans:
                state["assignments"].pop(key)
            else:
                state["assignments"][key] = active_name
            if previous and any(space["name"] == previous for space in state["spaces"]):
                self.notify(
                    f"Moved {window.windowTitle()} from space \u201c{previous}\u201d to "
                    + ("the orphans." if orphans else f"\u201c{active_name}\u201d."),
                    6000,
                )
        self._schedule_spaces_orphan_update()

    def _mark_space_windows_known(self) -> None:
        """Windows open now are not new to Spaces: they keep their space."""
        self._spaces_known_windows = weakref.WeakSet(
            window for _key, window in self._space_window_entries()
        )

    def _adopt_visible_orphans(self) -> list[str]:
        """Windows on screen that belong to no space join the selected one,
        so nothing disappears when a space view is applied. Orphans that are
        out of sight (e.g. from a deleted space) stay orphans."""
        state = self._workplace_spaces_state()
        active_name = state["spaces"][state["active_index"]]["name"]
        adopted = []
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS or state["assignments"].get(key):
                continue
            try:
                visible = window.isVisible()
            except RuntimeError:
                continue
            if visible:
                state["assignments"][key] = active_name
                adopted.append(key)
        return adopted

    # ----------------------------------------------------- orphan indicator
    @staticmethod
    def _space_window_is_open(window) -> bool:
        """On screen, or hidden by the Spaces view (not closed by the user)."""
        try:
            return bool(
                window.isVisible()
                or getattr(window, "_hidden_by_spaces_view", False)
            )
        except RuntimeError:
            return False

    def _spaces_orphan_counts(self) -> tuple[int, int]:
        """(open windows in no space, how many of them the view hides)."""
        state = self.experiment.metadata.get(WORKPLACE_SPACES_METADATA_KEY)
        assignments = state.get("assignments") if isinstance(state, dict) else None
        if not isinstance(assignments, dict):
            assignments = {}
        count = hidden = 0
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS or assignments.get(key):
                continue
            if not self._space_window_is_open(window):
                continue
            count += 1
            try:
                hidden += not window.isVisible()
            except RuntimeError:
                pass
        return count, hidden

    def _update_spaces_orphan_indicator(self) -> None:
        self._spaces_orphan_update_pending = False
        self.spaces_panel.set_orphans(*self._spaces_orphan_counts())

    def _schedule_spaces_orphan_update(self) -> None:
        if self._spaces_orphan_update_pending or not self.spaces_panel.isVisible():
            return
        self._spaces_orphan_update_pending = True
        defer_call(self, self._update_spaces_orphan_indicator, 0)

    def toggle_workplace_spaces(self) -> None:
        """Show the Spaces panel, or close it when it is already open."""
        if self.spaces_panel.isVisible():
            self.spaces_panel.close()
            return
        self.show_workplace_spaces()

    def show_workplace_spaces(self) -> None:
        """Launch the independent Spaces panel. Windows the user closed stay
        closed, the Operations panel too (it was shown here since the days
        it was athina's main window; the user reported it, 2026-12-11)."""
        state = self._workplace_spaces_state()
        self._mark_space_windows_known()
        if state["mode"] == "space":
            # Windows on screen without a space join the selected one, so
            # opening Spaces never makes them disappear.
            self._adopt_visible_orphans()
        self._refresh_spaces_panel()
        show_remembered(self.spaces_panel, "spaces", self, activate=True)
        if state["mode"] != "all":
            self._apply_workplace_space_visibility()

    def _refresh_spaces_panel(self) -> None:
        self._schedule_modified_marker()  # the spaces are saved too
        state = self._workplace_spaces_state()
        self.spaces_panel.set_spaces(
            state["spaces"],
            state["active_index"],
            mode=state["mode"],
        )
        self.spaces_panel.set_orphans(*self._spaces_orphan_counts())
        if self._spaces_last_window is not None:
            try:
                key = self._space_key_for_window(self._spaces_last_window)
                if (
                    key is None
                    or key in SPACE_UTILITY_WINDOW_KEYS
                ):
                    self._spaces_last_window = None
                    self.spaces_panel.set_top_window(None)
                else:
                    self.spaces_panel.set_top_window(
                        self._spaces_last_window.windowTitle()
                    )
            except RuntimeError:
                self._spaces_last_window = None
                self.spaces_panel.set_top_window(None)
        else:
            self.spaces_panel.set_top_window(None)  # it was closed

    def _unique_space_name(self, proposed: str, ignore_index=None) -> bool:
        name = str(proposed).strip()
        if not name:
            return False
        spaces = self._workplace_spaces_state()["spaces"]
        return all(
            index == ignore_index
            or str(space["name"]).casefold() != name.casefold()
            for index, space in enumerate(spaces)
        )

    def _current_layout_space_keys(self) -> set[str]:
        """Return visible window keys that should travel with a layout."""
        keys = set()
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS:
                continue
            try:
                if window.isVisible():
                    keys.add(key)
            except RuntimeError:
                continue
        return keys

    def create_workplace_space(self) -> None:
        state = self._workplace_spaces_state()
        while True:
            name, accepted = QInputDialog.getText(
                self,
                "New Workplace Space",
                "Unique space name:",
            )
            if not accepted:
                return
            name = str(name).strip()
            if self._unique_space_name(name):
                break
            QMessageBox.warning(
                self,
                "Invalid space name",
                "Enter a non-empty name that is not already in use.",
            )
        index = state["active_index"] + 1
        state["spaces"].insert(index, {"name": name})
        state["active_index"] = index
        state["mode"] = "space"
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def delete_active_workplace_space(self) -> None:
        state = self._workplace_spaces_state()
        if not state["spaces"]:
            return
        index = state["active_index"]
        name = state["spaces"][index]["name"]
        answer = QMessageBox.question(
            self,
            "Delete Workplace Space",
            f"Delete '{name}'? Its windows will become unassigned.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        state["spaces"].pop(index)
        for key, assignment in list(state["assignments"].items()):
            if assignment == name:
                state["assignments"].pop(key, None)
        if not state["spaces"]:
            state["spaces"] = [{"name": "Main"}]
        state["active_index"] = min(index, len(state["spaces"]) - 1)
        state["mode"] = "space"
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def rename_workplace_space(self, index: int) -> None:
        state = self._workplace_spaces_state()
        if not 0 <= index < len(state["spaces"]):
            return
        old_name = state["spaces"][index]["name"]
        while True:
            name, accepted = QInputDialog.getText(
                self,
                "Rename Workplace Space",
                "New name:",
                text=old_name,
            )
            if not accepted:
                return
            name = str(name).strip()
            if self._unique_space_name(name, ignore_index=index):
                break
            QMessageBox.warning(
                self,
                "Invalid space name",
                "Enter a non-empty name that is not already in use.",
            )
        state["spaces"][index]["name"] = name
        for key, assignment in list(state["assignments"].items()):
            if assignment == old_name:
                state["assignments"][key] = name
        self._refresh_spaces_panel()

    def _workplace_space_row_clicked(
        self,
        index: int,
        modifiers,
    ) -> None:
        state = self._workplace_spaces_state()
        if not 0 <= index < len(state["spaces"]):
            return
        state["active_index"] = index
        state["mode"] = "space"
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        if alt:
            self._assign_top_window_to_space(PINNED_SPACE_TAG)
        elif shift:
            self._assign_top_window_to_space(
                state["spaces"][index]["name"]
            )
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def _assign_top_window_to_space(self, assignment: str | None) -> None:
        window = self._spaces_last_window
        key = self._space_key_for_window(window)
        if key is None:
            self.notify("Activate an athina window before assigning it.")
            return
        if key in SPACE_UTILITY_WINDOW_KEYS:
            self.notify(f"{window.windowTitle()} is visible in every Space.")
            return
        assignments = self._workplace_spaces_state()["assignments"]
        linked_keys = self._space_linked_window_group_keys(key)
        if assignment is None:
            for linked_key in linked_keys:
                assignments.pop(linked_key, None)
            message = f"Made {window.windowTitle()} an orphan."
        else:
            for linked_key in linked_keys:
                assignments[linked_key] = assignment
            message = (
                f"Pinned {window.windowTitle()} to all spaces."
                if assignment == PINNED_SPACE_TAG
                else f"Moved {window.windowTitle()} to {assignment}."
            )
        self._schedule_modified_marker()
        if len(linked_keys) > 1:
            message += f" Also moved {len(linked_keys) - 1} linked window(s)."
        self.notify(message)

    def set_workplace_space_mode(self, mode: str) -> None:
        state = self._workplace_spaces_state()
        state["mode"] = "space" if state["mode"] == mode else mode
        self._refresh_spaces_panel()
        self._apply_workplace_space_visibility()

    def _apply_workplace_space_visibility(self) -> None:
        state = self._workplace_spaces_state()
        mode = state["mode"]
        active_name = state["spaces"][state["active_index"]]["name"]
        shown_again = set()  # the images of the profiles that come back
        for key, window in self._space_window_entries():
            if key in SPACE_UTILITY_WINDOW_KEYS:
                continue
            assignment = state["assignments"].get(key)
            if mode == "all":
                visible = True
            elif mode == "orphans":
                visible = assignment in {None, "", PINNED_SPACE_TAG}
            else:
                visible = assignment in {active_name, PINNED_SPACE_TAG}
            try:
                if (
                    visible
                    and isinstance(window, IndividualProcessingWindow)
                    and window.centralWidget() is None
                ):
                    # Its tab went back to the Operations window while a
                    # view hid it (Operations window (all tabs)): showing
                    # it again would show an empty window.
                    setattr(window, "_hidden_by_spaces_view", False)
                    continue
                if (
                    not visible
                    and window.isVisible()
                    and self._space_key_is_profile_like(key)
                ):
                    setattr(window, "_suppress_hidden_signal_once", True)
                    setattr(window, "_hidden_by_workplace_space", True)
                if (
                    visible
                    and self._space_key_is_profile_like(key)
                    and not window.isVisible()
                    and not getattr(window, "_hidden_by_workplace_space", False)
                ):
                    setattr(window, "_hidden_by_spaces_view", False)
                    continue
                if (
                    visible
                    and not window.isVisible()
                    and not getattr(window, "_hidden_by_spaces_view", False)
                ):
                    # Closed by the user (the Python console, an operations
                    # panel, a note…): a view shows again only what a view
                    # hid, so opening Spaces does not reopen it.
                    continue
                # Remember what this view hides, as opposed to windows the
                # user closed (for the Orphans count).
                hidden_by_view = not visible and (
                    window.isVisible()
                    or getattr(window, "_hidden_by_spaces_view", False)
                )
                if visible and not window.isVisible() and self._space_key_is_profile_like(key):
                    shown_again.add(self._profile_window_source_id(window))
                self._spaces_view_shows = window  # not opened by the user
                window.setVisible(visible)
                setattr(window, "_hidden_by_spaces_view", hidden_by_view)
                if visible and self._space_key_is_profile_like(key):
                    setattr(window, "_hidden_by_workplace_space", False)
            except RuntimeError:
                continue
            finally:
                self._spaces_view_shows = None
        shown_again.discard("")
        if shown_again:  # not plotted while hidden: the data may have changed
            self._replot_live_profiles(shown_again)
        self._update_spaces_orphan_indicator()

    @property
    def _spaces_last_window(self):
        """The window that was in front last, held weakly: an image that was
        closed stayed in memory with its data until another came to the
        front."""
        return None if self._spaces_last is None else self._spaces_last()

    @_spaces_last_window.setter
    def _spaces_last_window(self, window) -> None:
        self._spaces_last = None if window is None else weakref.ref(window)

    def _init_spaces(self) -> None:
        """The Spaces panel; no window seen yet."""
        self.spaces_panel = SpacesPanel(self)
        self._spaces_last_window = None
        # Windows Spaces has already seen (weak: closed windows drop out, and
        # a new window can never be mistaken for an old one).
        self._spaces_known_windows: weakref.WeakSet = weakref.WeakSet()
        self._spaces_view_shows = None  # the window a view shows or hides now
        self._spaces_orphan_update_pending = False
