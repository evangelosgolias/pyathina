"""The window layout an experiment is saved with: which image, profile and panel
windows were open, where, and what they showed; and putting them back after
Open, on a screen that is there. MainWindow takes these methods from
:class:`WindowLayoutMixin`.
"""

from __future__ import annotations

from PyQt6.QtCore import QByteArray, QTimer
from PyQt6.QtWidgets import QApplication

from pyathina.graph_look import look_state
from pyathina.plot_options import range_to_keep
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import stays_where_it_is_put
from pyathina.window_titles import title_state
from pyathina.workspace_layout import WorkspaceLayoutController

CURRENT_WORKSPACE_LAYOUT_METADATA_KEY = "pyathina_current_workspace_layout"


class WindowLayoutMixin:
    """The windows of an experiment, kept with it and put back at Open."""

    @staticmethod
    def _view_range_state(view_range) -> list[list[float]]:
        return WorkspaceLayoutController.view_range_state(view_range)

    def _layout_window_state(self, window: StackDisplayWindow) -> dict:
        """An image window in an experiment's layout: its state, and its
        own drawing when it draws apart from the image."""
        state = self._image_window_state(window)
        if not window.shows_image_drawing:
            state["own_drawing"] = window.drawing_records()
        return state

    @staticmethod
    def _keep_in_layout(window: StackDisplayWindow) -> bool:
        """An open image window goes into the layout, also one a space hides:
        windows keep their space when the experiment is opened again (one in
        a space not selected at saving never came back)."""
        return window.isVisible() or bool(getattr(window, "_hidden_by_spaces_view", False))

    def _current_workspace_layout_state(self) -> dict:
        windows = {}
        for item_id, window in self.stack_display_windows.items():
            if not self._keep_in_layout(window):
                continue
            windows[str(item_id)] = self._layout_window_state(window)
        # The other windows of images (a second window of one image).
        more_windows = [
            {
                "item_id": str(window.item_id),
                "display_id": str(display_id),
                **self._layout_window_state(window),
            }
            for display_id, window in self.additional_stack_display_windows.items()
            if self._keep_in_layout(window)
        ]
        profile_windows = {
            profile_id: {
                "item_id": str(window.item_id),
                "profile_display_id": str(profile_id),
                "graph": self._graph_window_state(window),
                # What athina 1.81.7 and earlier read of it.
                "geometry": self._geometry_text(window),
                **title_state(window),
                # (Without log axes and transforms, so without their range.)
                "view_range": self._view_range_state(range_to_keep(window.plot_widget.plotItem)),
                # Complex curves: what the window shows of them.
                **({"curve_view": window.curve_view} if window.is_complex else {}),
                # Saved profiles dropped onto its graph, as more curves.
                "dropped": [str(entry["item_id"]) for entry in window._dropped_profiles],
                **self._curve_styles_state(window),
                **look_state(window.graph_look),
            }
            for profile_id, window in self._all_saved_profile_entries()
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False)
        }
        overview_windows = {
            source_id: {
                "geometry": self._geometry_text(window),
                **title_state(window),
                "layer": int(window.spin_layer.value()),
                "tab": int(window.tabs.currentIndex()),
                **window.look_state(),
            }
            for source_id, window in self.saved_profile_overview_windows.items()
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False)
        }
        state = {
            "schema_version": 1,
            "active_item_id": self.active_window_id,
            "windows": windows,
            "more_windows": more_windows,
            "profile_windows": profile_windows,
            "profile_overviews": overview_windows,
            "live_profiles": self._live_profile_layout_state(),
            "figures": self._figure_layout_state(),
            "notebooks": self._notebook_layout_state(),
            "processing_visible": self.processing_window.isVisible(),
            "one_d_operations_visible": (
                self.one_d_operations_window.isVisible()
            ),
            "one_d_operations_geometry": self._geometry_text(
                self.one_d_operations_window
            ),
            "four_d_processing_visible": (
                self.four_d_processing_window.isVisible()
            ),
            "four_d_processing_geometry": self._geometry_text(
                self.four_d_processing_window
            ),
            "individual_processing_panels": {
                panel_id: {
                    "visible": window.isVisible(),
                    "geometry": self._geometry_text(window),
                }
                for panel_id, window in self.individual_processing_windows.items()
            },
            "space_window_keys": sorted(self._current_layout_space_keys()),
        }
        return state

    def _store_current_workspace_layout(self) -> None:
        self.experiment.metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = (
            self._current_workspace_layout_state()
        )
        self._store_backup_state()

    def _restore_stack_display_layouts(self, layout: dict) -> None:
        window_states = layout.get("windows", {})
        if not isinstance(window_states, dict):
            return
        for item_id, state in window_states.items():
            if self.experiment.get(item_id) is None:
                continue
            if item_id not in self.stack_display_windows:
                self.display_experiment_item(item_id)
            window = self.stack_display_windows.get(item_id)
            if window is None or not isinstance(state, dict):
                continue
            self._restore_image_window_state(window, state)
            self._restore_window_drawing(window, state)
        more_windows = layout.get("more_windows", [])
        for state in more_windows if isinstance(more_windows, list) else []:
            if not isinstance(state, dict):
                continue
            item = self.experiment.get(str(state.get("item_id", "")))
            if item is None or item.stack is None:
                continue
            window = self.display_experiment_item(
                item.item_id, display_id=state.get("display_id")
            )
            if window is None:
                continue
            self._restore_image_window_state(window, state)
            self._restore_window_drawing(window, state)

    def _restore_window_drawing(self, window: StackDisplayWindow, state: dict) -> None:
        """Give a restored window the drawing it had: its own, or the
        image's (unless another window of the image shows that already)."""
        own = state.get("own_drawing")
        if isinstance(own, list):
            window.use_own_drawing(own)
        elif not window.shows_image_drawing and not any(
            other.shows_image_drawing
            for other in self._stack_displays_for_item(window.item_id)
            if other is not window
        ):
            window.use_image_drawing()

    def _restore_current_workspace_layout(self) -> None:
        layout = self.experiment.metadata.get(
            CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
        )
        if not isinstance(layout, dict):
            return
        self._windows_put_back = True
        self._restore_stack_display_layouts(layout)
        self._restore_saved_profile_layouts(layout)
        self._restore_live_profile_layouts(layout.get("live_profiles", {}))
        if layout.get("processing_visible", True):
            self._show_processing_window()
        else:
            self.processing_window.hide()
        if layout.get("one_d_operations_visible", False):
            self._restore_geometry_text(
                self.one_d_operations_window,
                layout.get("one_d_operations_geometry"),
            )
        self._close_operations_panel_window("one_d")
        if layout.get("four_d_processing_visible", False):
            self._show_4d_processing_window()
            self._restore_geometry_text(
                self.four_d_processing_window,
                layout.get("four_d_processing_geometry"),
            )
        else:
            self._close_operations_panel_window("four_d")
        panel_states = layout.get("individual_processing_panels", {})
        if isinstance(panel_states, dict):
            for panel_id, state in panel_states.items():
                if not isinstance(state, dict) or not state.get("visible"):
                    continue
                self._show_individual_processing_window(panel_id)
                window = self.individual_processing_windows.get(panel_id)
                if window is not None:
                    self._restore_geometry_text(
                        window,
                        state.get("geometry"),
                    )
        self._restore_figure_layouts(layout.get("figures"))
        active_id = str(layout.get("active_item_id", ""))
        if active_id in self.stack_display_windows:
            self._set_active_window(active_id)
            # Each window opened sends its own activation a moment later: the
            # last one restored became the active one, and the experiment
            # counted as changed at once.
            QTimer.singleShot(0, lambda: self._front_restored_window(active_id))

    def _front_restored_window(self, item_id: str) -> None:
        # Of several windows of the image one that is on screen: with the
        # first in a space that is not shown, another image became active.
        windows = self._stack_displays_for_item(item_id)
        window = next(
            (shown for shown in windows if shown.isVisible()), windows[0] if windows else None
        )
        layout = self.experiment.metadata.get(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY)
        if (
            window is None
            or not isinstance(layout, dict)
            or str(layout.get("active_item_id", "")) != item_id
        ):
            return  # another experiment by now
        if window.isVisible():
            window.raise_()
            window.activateWindow()
        self._set_active_window(item_id, window)

    @staticmethod
    def _geometry_text(window) -> str:
        return bytes(window.saveGeometry().toHex()).decode("ascii")

    def _restore_geometry_text(self, window, value) -> None:
        text = str(value or "")
        if text:
            stays_where_it_is_put(window)
            window.restoreGeometry(QByteArray.fromHex(text.encode()))
        self._place_window_on_available_screen(window)

    def _place_window_on_available_screen(
        self,
        window,
        *,
        force: bool = False,
    ) -> None:
        screens = QApplication.screens()
        frame = window.frameGeometry()
        if not force and any(
            screen.availableGeometry().intersects(frame)
            for screen in screens
        ):
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        if available.isEmpty():
            return
        width = max(1, min(window.width(), available.width()))
        height = max(1, min(window.height(), available.height()))
        window.resize(width, height)
        frame = window.frameGeometry()
        parent_center = self.frameGeometry().center()
        left = min(
            max(parent_center.x() - frame.width() // 2, available.left()),
            max(available.left(), available.right() - frame.width() + 1),
        )
        top = min(
            max(parent_center.y() - frame.height() // 2, available.top()),
            max(available.top(), available.bottom() - frame.height() + 1),
        )
        # Calling move explicitly before show prevents Qt from attempting to
        # centre a large profiler over a narrow side panel off-screen.
        self._move_window_frame_inside_available(
            window,
            available,
            frame_left=left,
            frame_top=top,
        )

    @staticmethod
    def _restore_plot_range(plot, state: dict) -> None:
        view_range = state.get("view_range")
        if (
            isinstance(view_range, (list, tuple))
            and len(view_range) == 2
        ):
            plot.setXRange(*view_range[0], padding=0)
            plot.setYRange(*view_range[1], padding=0)
