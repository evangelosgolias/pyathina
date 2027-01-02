"""The windows of the operation panels: the Operations Panel, a panel of it in
its own window, 1D and 4D Data Processing; where a window opens beside the
image it belongs to; and the profile the 1D operations work on (also a profile
window's Process menu). MainWindow takes these methods from
:class:`OperationsWindowsMixin`.
"""

from __future__ import annotations

from PyQt6.QtCore import QRect, QSize, QTimer, Qt
from PyQt6.QtWidgets import QApplication

from pyathina.energy_calibration import energy_axis_kind
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.panel_windows import IndividualProcessingWindow
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.ui_features import defer_call
from pyathina.window_placement import place_beside, show_remembered
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.zprofile import ZProfileWindow


class OperationsWindowsMixin:
    """The panels of the operations, in their windows, and the 1D operations' target."""

    def _operations_panel_window(self, panel_id: str):
        """The window a panel of the Operations window opens in on its own
        (None for a tab not yet opened on its own)."""
        if panel_id == "one_d":
            return self.one_d_operations_window
        if panel_id == "four_d":
            return self.four_d_processing_window
        return self.individual_processing_windows.get(panel_id)

    def _apply_operations_window_panels(self, panel_ids) -> None:
        """Preferences > Workspace > Tabs in the Operations window: the
        panels chosen are its tabs (one open on its own comes back when its
        window closes); the others leave it, and open on their own from
        Window > Panels."""
        processing = self.processing
        processing.set_included_panels(panel_ids)
        for panel_id in processing.panel_order():
            page = processing.panel_page(panel_id)
            window = self._operations_panel_window(panel_id)
            in_window = window is not None and window.centralWidget() is page
            if panel_id in processing.included_panels:
                if in_window and window.isVisible():
                    continue  # back in the Operations window once closed
                if in_window:
                    window.take_panel_widget()
                processing.attach_tab(panel_id)
            elif panel_id in ("one_d", "four_d") and not in_window:
                # Out of the Operations window: in its own (hidden) window.
                window.set_panel_widget(page)

    def _panel_in_its_own_window(self, panel_id: str) -> None:
        """Window > Panels > 1D Data Processing, or 4D: the panel in its own
        window, out of the Operations window if it is a tab there."""
        window = self._operations_panel_window(panel_id)
        page = self.processing.detach_tab(panel_id)
        if window is not None and page is not None:
            window.set_panel_widget(page)

    def _close_operations_panel_window(self, panel_id: str) -> None:
        """A layout restore closes a panel's own window: as when the user
        closes it, the panel goes back to the Operations window if it is
        one of its tabs (hide() alone left it in the hidden window)."""
        window = self._operations_panel_window(panel_id)
        if window is None:
            return
        window.hide()
        self._panel_back_to_operations_window(panel_id)

    def _panel_back_to_operations_window(self, panel_id: str) -> None:
        """A panel's own window was closed: back to the Operations window,
        if the panel is one of its tabs."""
        if panel_id not in self.processing.included_panels:
            return
        window = self._operations_panel_window(panel_id)
        if window is not None and window.centralWidget() is self.processing.panel_page(panel_id):
            window.take_panel_widget()
        self.processing.attach_tab(panel_id)

    def _show_processing_window(self, panel_id: str | None = None) -> None:
        self._reattach_all_processing_tabs()
        if not isinstance(panel_id, str):
            panel_id = None
        if panel_id is not None:
            self.processing.select_tab(panel_id)
        show_remembered(self.processing_window, "operations_panel", self)

    def _show_1d_operations_window(
        self,
        _checked: bool = False,
        *,
        user_requested: bool = True,
    ) -> None:
        if user_requested:
            self._one_d_operations_user_hidden = False
        elif self._one_d_operations_user_hidden:
            self.one_d_operations_window.hide()
            return
        self._panel_in_its_own_window("one_d")
        show_remembered(
            self.one_d_operations_window,
            "operations_1d_panel",
            self,
        )

    def _show_4d_processing_window(self, _checked: bool = False) -> None:
        """Window > Panels > 4D Data Processing."""
        self._panel_in_its_own_window("four_d")
        show_remembered(
            self.four_d_processing_window,
            "operations_4d_panel",
            self,
        )

    def _one_d_operations_window_user_hidden(self) -> None:
        self._one_d_operations_user_hidden = True
        self._panel_back_to_operations_window("one_d")
        self._mark_experiment_layout_dirty("one_d_operations_hidden")

    def _four_d_processing_window_user_hidden(self) -> None:
        self._panel_back_to_operations_window("four_d")
        self._mark_experiment_layout_dirty("four_d_processing_hidden")

    def _show_1d_operations_for(self, target, section: str | None = None) -> None:
        """Open 1D data processing on ``target``'s curve, at ``section``
        ("operations", "smoothing", "baseline" or "fitting"): its tab, if it
        is one in the Operations window, or else its own window."""
        self._set_1d_operations_target(target)
        if self.processing.is_tab("one_d"):
            show_remembered(self.processing_window, "operations_panel", self)
            self.processing.select_tab("one_d")
        else:
            self._show_1d_operations_window()
        if section:
            # After the panel's layout has settled, so the scroll is right.
            QTimer.singleShot(0, lambda: self.one_d_operations.show_section(section))

    def _connect_process_menu(self, window) -> None:
        """A profile window's Process ▾ menu works on that window's curve,
        whichever profile is the 1D data processing target."""
        actions = getattr(window, "process_actions", None)
        if not actions:
            return

        def kind() -> str:
            return self._profile_target_type(window)

        actions["peak_fit"].triggered.connect(
            lambda: self.open_peak_fit(window, kind())
        )
        actions["baseline"].triggered.connect(
            lambda: self.open_profile_baseline_subtraction(window, kind())
        )
        actions["background"].triggered.connect(
            lambda: self.open_xps_background_subtraction(window, kind())
        )
        actions["smooth"].triggered.connect(
            lambda: self._show_1d_operations_for(window, "smoothing")
        )
        actions["normalize"].triggered.connect(
            lambda: self._show_1d_operations_for(window, "operations")
        )
        actions["panel"].triggered.connect(
            lambda: self._show_1d_operations_for(window)
        )
        actions["calibrate"].triggered.connect(
            lambda: self.open_profile_calibration(window)
        )

        def about_to_show() -> None:
            actions["background"].setVisible(self._is_xps_curve(window))
            calibrate = actions["calibrate"]
            calibrate.setVisible(self._is_energy_curve(window))
            if calibrate.isVisible():
                dataset_id, note = self._profile_target_dataset(window)
                calibrate.setEnabled(dataset_id is not None)
                calibrate.setToolTip(
                    "Shift the energy axis so a line or the Fermi edge sits at "
                    "its reference energy" if dataset_id is not None else note
                )

        window.process_menu.aboutToShow.connect(about_to_show)
        self._watch_graph_zoom(window)

    def _is_xps_curve(self, target) -> bool:
        """An XPS spectrum: from an XPS profile, or on an electron-energy
        axis (Shirley and Tougaard backgrounds belong to these only)."""
        if isinstance(target, XPSProfileWindow):
            return True
        if "xps" in str(getattr(target, "profile_type", "") or "").lower():
            return True
        labels = [self._profile_target_axis_labels(target)[0]]
        plot_widget = getattr(target, "plot_widget", None)
        if plot_widget is not None:  # the axis name the graph shows
            labels.append(plot_widget.getPlotItem().getAxis("bottom").labelText)
        return any(energy_axis_kind(label) in ("binding", "kinetic") for label in labels)

    def _profile_target_type(self, target) -> str:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            return "z" if analysis_type in {"z_profile", "t_profile"} else "line"
        return "z" if isinstance(target, ZProfileWindow) else "line"

    def _profile_target_label(self, target) -> str:
        if isinstance(target, SavedProfilesOverviewWindow):
            analysis_type = target.current_operation_analysis_type()
            title = (
                target.tabs.tabText(target.tabs.currentIndex())
                if target.tabs.currentIndex() >= 0
                else "Saved profiles"
            )
            return f"{target.windowTitle()} | {title or analysis_type}"
        name = (
            getattr(target, "_source_name", "")
            or getattr(target, "_profile_name", "")
            or target.windowTitle()
        )
        return f"{target.windowTitle()} | {name}"

    def _maybe_set_1d_operations_target(self, target) -> None:
        if isinstance(
            target,
            (
                LineProfileWindow,
                ZProfileWindow,
                XPSProfileWindow,
                SavedProfileWindow,
                SavedProfilesOverviewWindow,
            ),
        ) and target.isVisible():
            # (The system activates the next window as one closes, and that is
            # told later: New had closed it by then, and it is deleted.)
            self._set_1d_operations_target(target)

    def _set_1d_operations_target(self, target) -> None:
        if target is None:
            self._one_d_operations_target = None
            self._one_d_operations_profile_type = "line"
            self.one_d_operations.set_profile_target(None)
            return
        self._one_d_operations_target = target
        self._one_d_operations_profile_type = self._profile_target_type(target)
        self.one_d_operations.set_profile_target(
            target,
            label=self._profile_target_label(target),
            profile_type=self._one_d_operations_profile_type,
        )

    def _clear_1d_operations_target_if(self, target) -> None:
        if target is not None and self._one_d_operations_target is target:
            self._set_1d_operations_target(None)

    def _refresh_1d_operations_target(self, target=None) -> None:
        target = target or self._one_d_operations_target
        if target is None:
            self._set_1d_operations_target(None)
            return
        if target is self._one_d_operations_target:
            self._set_1d_operations_target(target)

    def _individual_processing_window(
        self,
        panel_id: str,
    ) -> IndividualProcessingWindow | None:
        entry = self.processing.tab_pages.get(str(panel_id))
        if entry is None:
            return None
        window = self.individual_processing_windows.get(str(panel_id))
        if window is None:
            _page, title = entry
            window = IndividualProcessingWindow(panel_id, title, self)
            window.reattach_requested.connect(
                self._reattach_processing_tab
            )
            self.individual_processing_windows[str(panel_id)] = window
        return window

    def _show_individual_processing_window(
        self,
        panel_id: str,
    ) -> IndividualProcessingWindow | None:
        window = self._individual_processing_window(panel_id)
        page = self.processing.detach_tab(panel_id)
        if window is None or page is None:
            return None
        window.set_panel_widget(page)
        if not window.isVisible():
            place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        return window

    @staticmethod
    def _clamp_rect_to_available(
        left: int,
        top: int,
        width: int,
        height: int,
        available: QRect,
    ) -> QRect:
        width = max(1, min(int(width), available.width()))
        height = max(1, min(int(height), available.height()))
        max_left = available.right() - width + 1
        max_top = available.bottom() - height + 1
        left = min(max(int(left), available.left()), max_left)
        top = min(max(int(top), available.top()), max_top)
        return QRect(left, top, width, height)

    @staticmethod
    def _move_window_frame_inside_available(
        window,
        available: QRect,
        *,
        frame_left: int,
        frame_top: int,
    ) -> None:
        if available.isEmpty():
            return
        frame = window.frameGeometry()
        extra_width = max(0, frame.width() - window.width())
        extra_height = max(0, frame.height() - window.height())
        frame_safety = 12
        max_content_width = max(
            1,
            available.width() - extra_width - frame_safety,
        )
        max_content_height = max(
            1,
            available.height() - extra_height - frame_safety,
        )
        content_width = min(max(1, window.width()), max_content_width)
        content_height = min(max(1, window.height()), max_content_height)
        if (
            content_width != window.width()
            or content_height != window.height()
        ):
            window.resize(content_width, content_height)
            frame = window.frameGeometry()

        frame_offset = window.pos() - frame.topLeft()
        max_left = max(
            available.left(),
            available.right() - frame.width() + 1,
        )
        max_top = max(
            available.top(),
            available.bottom() - frame.height() + 1,
        )
        left = min(max(int(frame_left), available.left()), max_left)
        top = min(max(int(frame_top), available.top()), max_top)
        window.move(left + frame_offset.x(), top + frame_offset.y())

    @classmethod
    def _sidecar_rect_for_frame(
        cls,
        *,
        display_frame: QRect,
        available: QRect,
        window_size: QSize,
        minimum_size: QSize | None = None,
        gap: int = 10,
    ) -> QRect:
        desired_width = max(1, min(int(window_size.width()), available.width()))
        desired_height = max(
            1,
            min(int(window_size.height()), available.height()),
        )
        if minimum_size is None:
            minimum_size = QSize(0, 0)
        min_width = min(
            desired_width,
            max(320, min(int(minimum_size.width()), desired_width)),
        )
        min_height = min(
            desired_height,
            max(240, min(int(minimum_size.height()), desired_height)),
        )

        def vertical_top(height: int) -> int:
            return min(
                max(display_frame.top(), available.top()),
                available.bottom() - int(height) + 1,
            )

        def horizontal_left(width: int) -> int:
            return min(
                max(display_frame.left(), available.left()),
                available.right() - int(width) + 1,
            )

        right_left = display_frame.right() + gap
        right_space = available.right() - right_left + 1
        if right_space >= min_width and available.height() >= min_height:
            width = min(desired_width, right_space)
            height = min(desired_height, available.height())
            return cls._clamp_rect_to_available(
                right_left,
                vertical_top(height),
                width,
                height,
                available,
            )

        left_space = display_frame.left() - gap - available.left()
        if left_space >= min_width and available.height() >= min_height:
            width = min(desired_width, left_space)
            height = min(desired_height, available.height())
            return cls._clamp_rect_to_available(
                display_frame.left() - gap - width,
                vertical_top(height),
                width,
                height,
                available,
            )

        below_top = display_frame.bottom() + gap
        below_space = available.bottom() - below_top + 1
        if available.width() >= min_width and below_space >= min_height:
            width = min(desired_width, available.width())
            height = min(desired_height, below_space)
            return cls._clamp_rect_to_available(
                horizontal_left(width),
                below_top,
                width,
                height,
                available,
            )

        above_space = display_frame.top() - gap - available.top()
        if available.width() >= min_width and above_space >= min_height:
            width = min(desired_width, available.width())
            height = min(desired_height, above_space)
            return cls._clamp_rect_to_available(
                horizontal_left(width),
                display_frame.top() - gap - height,
                width,
                height,
                available,
            )

        return cls._clamp_rect_to_available(
            display_frame.center().x() - desired_width // 2,
            display_frame.center().y() - desired_height // 2,
            desired_width,
            desired_height,
            available,
        )

    def _place_window_beside_display(self, window, display) -> None:
        if display is None:
            self._place_window_on_available_screen(window)
            return
        screen = (
            display.screen()
            or self.screen()
            or QApplication.primaryScreen()
        )
        if screen is None:
            return
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        rect = self._sidecar_rect_for_frame(
            display_frame=display.frameGeometry(),
            available=available,
            window_size=window.size(),
            minimum_size=window.minimumSizeHint(),
        )
        window.resize(rect.size())
        self._move_window_frame_inside_available(
            window,
            available,
            frame_left=rect.left(),
            frame_top=rect.top(),
        )

    def _place_window_beside_active_display(self, window) -> None:
        context = self._active_context(show_message=False, complex_ok=True)
        if context is None:
            self._place_window_on_available_screen(window)
            return
        _item, display = context
        self._place_window_beside_display(window, display)

    def _placement_anchor(self):
        """Window new tools open beside: the active image, else this one."""
        context = self._active_context(show_message=False, complex_ok=True)
        if context is not None:
            return context[1]
        return self

    def _browse_anchor(self):
        """Experiment browsers open beside the Import window when it is open."""
        import_window = self.workspace.import_window
        return import_window if import_window.isVisible() else self

    def _show_graph_linked_window(
        self,
        window,
        display,
        *,
        activate: bool = False,
        raise_window: bool = True,
        place: bool = True,
    ) -> None:
        self._link_graph_window(window, display)
        was_visible = window.isVisible()
        if place:
            self._place_window_beside_display(window, display)
        if not was_visible:
            window.show()
        if raise_window:
            window.raise_()
        if activate and raise_window:
            window.activateWindow()

    def _link_graph_window(self, window, display) -> None:
        """Note which image window a profile window shows a profile of, and
        show where on it."""
        self._watch_graph_zoom(window)
        window._source_display_item_id = str(display.item_id)
        window._source_display_id = str(
            getattr(display, "display_id", display.item_id)
        )
        self._show_places(window, display)

    def _watch_graph_zoom(self, window) -> None:
        """A graph's zoom is saved with it: the title bar shows that it
        changed, as it does for an image (quitting asked to save, unmarked)."""
        if getattr(window, "_zoom_is_watched", False):
            return
        window._zoom_is_watched = True
        plot = window.plot if isinstance(window, LineSliceWindow) else window.plot_widget.plotItem
        plot.vb.sigRangeChanged.connect(self._window_view_changed)
        window.graph_look.changed.connect(self._window_view_changed)
        self._offer_in_graph_menu(window.graph_look)
        # Not in the Width box, where a Mac began: ⌘T and the letters are typed there.
        plot.getViewWidget().setFocus()

    def _show_processing_panel_sidecar(
        self,
        panel_id: str,
        *,
        focus_widget=None,
    ) -> IndividualProcessingWindow | None:
        window = self._show_individual_processing_window(panel_id)
        if window is None:
            self._show_processing_window(panel_id)
            return None
        self._place_window_beside_active_display(window)
        if focus_widget is not None:
            defer_call(focus_widget, lambda widget=focus_widget: widget.setFocus(
                    Qt.FocusReason.ShortcutFocusReason
                ), 0)
        return window

    def _reattach_processing_tab(self, panel_id: str) -> None:
        if str(panel_id) == "drift":
            self._stop_manual_drift_session()
        window = self.individual_processing_windows.get(str(panel_id))
        if window is not None and window.centralWidget() is not None:
            window.take_panel_widget()
        self.processing.attach_tab(panel_id)

    def _processing_panel_closed(self) -> None:
        drift_panel = self.individual_processing_windows.get("drift")
        if drift_panel is None or not drift_panel.isVisible():
            self._stop_manual_drift_session()

    def _reattach_all_processing_tabs(self) -> None:
        """Window > Operations Panel: each of its tabs that
        is open on its own comes back; a panel that is not one of its tabs
        (Preferences > Workspace) stays where it is."""
        for panel_id in self.processing.panel_order():
            if panel_id not in self.processing.included_panels:
                continue
            window = self._operations_panel_window(panel_id)
            if window is not None:
                if window.centralWidget() is self.processing.panel_page(panel_id):
                    window.take_panel_widget()
                window.hide()
            self.processing.attach_tab(panel_id)
