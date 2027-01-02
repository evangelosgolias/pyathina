"""Saved profiles and their marks on the image they were made from: the
windows of saved profiles (one per dataset, more on request), the overview
of all profiles of an image, the marks (line, area) and tags of saved
analyses on their source image, their On image buttons and colors, and the
windows' layout kept with the experiment. The live profile windows are in
:mod:`pyathina.app_profiles` and :mod:`pyathina.app_xps_profiles`. MainWindow
takes these methods from :class:`SavedProfilesMixin`.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina import complex_data
from pyathina.analysis import (
    add_analysis_annotation,
    free_color,
    ANALYSIS_ANNOTATION_COLORS,
    ANALYSIS_ANNOTATION_KEY,
    ANALYSIS_METADATA_KEY,
    analysis_tag,
    get_analysis_metadata,
    history_in,
    line_profile_data_array,
    mark_has_place,
    PIXELS_MOVED_KEY,
    stored_analysis_metadata,
    z_profile_data_array,
)
from pyathina.experiment import ExperimentItem
from pyathina.formatting import name_part
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.qt_signals import signals_blocked
from pyathina.spectrum_sets import curve_angle_period, with_quantity, with_step_named
from pyathina.window_placement import place_beside
from pyathina.window_titles import restore_title


class SavedProfilesMixin:
    """The saved profile methods of MainWindow (``self`` is the main
    window)."""

    # By image: its saved profiles with their records, at the last look.
    _saved_profiles_seen: dict = {}

    def _all_saved_profile_entries(
        self,
    ) -> list[tuple[str, SavedProfileWindow]]:
        """Return primary and extra saved-profile graph windows."""
        return self.saved_profile_registry.entries()

    def _saved_profile_viewers_for_item(
        self,
        item_id: str,
    ) -> list[SavedProfileWindow]:
        return self.saved_profile_registry.viewers_for_item(item_id)

    def _saved_profile_viewer_for_item(
        self,
        item_id: str,
    ) -> SavedProfileWindow | None:
        return self.saved_profile_registry.first_for_item(item_id)

    def _active_has_saved_profiles(self) -> bool:
        context = self._active_context(show_message=False, complex_ok=True)
        return context is not None and bool(
            self._saved_analyses_for_source(context[0].item_id)
        )

    def show_active_saved_profiles(self) -> None:
        """The saved profiles of the active image, drawn over it (as Show
        saved profiles in its window)."""
        context = self._active_context(complex_ok=True)
        if context is not None:
            self.show_saved_profiles_overview(context[0].item_id)

    @staticmethod
    def _curve_styles_state(window) -> dict:
        """How a graph draws its curves, by Style and the legend: {"styles":
        {item_id: {"style": ..., "visible": ...}}, "legend": ...}. A dataset
        added once more has ":2" behind its id, as in the legend."""
        styles, keys = {}, window._added_curve_keys()
        for target in window._profile_graph_style_targets():
            if target["id"] == "main":
                styles[str(window.item_id)] = {"style": target["style"], "visible": window.curve_shown("main")}
            elif target["id"].startswith("dropped:"):  # (Compare's curve is not kept)
                index = int(target["id"].partition(":")[2])
                entry = window._dropped_profiles[index]
                shown = {"style": target["style"], "visible": bool(entry.get("visible", True))}
                styles.setdefault(keys[index], shown)
        legend = {"legend": bool(window._profile_legend_visible)} if window._has_profile_legend_entries() else {}
        return {"styles": styles, **legend}

    @staticmethod
    def _restore_curve_styles(window, styles) -> None:
        for index, item_id in enumerate([window.item_id, *window._added_curve_keys()]):
            shown = styles.get(str(item_id)) if isinstance(styles, dict) else None
            if not isinstance(shown, dict) or index and str(item_id) == str(window.item_id):
                continue
            if isinstance(shown.get("style"), dict):
                window.set_profile_curve_style_state(f"dropped:{index - 1}" if index else "main", shown["style"])
            if shown.get("visible") is False:
                window.show_curves([f"dropped:{index - 1}" if index else "main"], False)

    def _restore_saved_profile_layouts(self, layout: dict) -> None:
        states = layout.get("profile_windows", {})
        if isinstance(states, dict):
            for profile_id, state in states.items():
                if isinstance(state, dict):
                    item_id = str(state.get("item_id", profile_id))
                else:
                    item_id = str(profile_id)
                item = self.experiment.get(item_id)
                if item is None or item.profile is None:
                    continue
                display_id = (
                    str(state.get("profile_display_id", profile_id))
                    if isinstance(state, dict)
                    else str(profile_id)
                )
                window = self.display_saved_profile(
                    item,
                    profile_display_id=display_id,
                )
                if window is None or not isinstance(state, dict):
                    continue
                if isinstance(state.get("graph"), dict):
                    self._restore_graph_window_state(window, state["graph"])
                    continue
                # Saved with athina 1.81.7 or earlier.
                restore_title(window, state)
                self._restore_geometry_text(window, state.get("geometry"))
                view = state.get("curve_view")
                if window.is_complex and view in complex_data.CURVE_VIEWS:
                    window.set_curve_view(view)
                dropped = state.get("dropped")
                # Only curves whose saved profiles are still there.
                dropped = [
                    other.item_id
                    for other in (
                        self.experiment.get(str(other_id))
                        for other_id in (dropped if isinstance(dropped, list) else [])
                    )
                    if other is not None and other.profile is not None and other.profile.ndim == 1
                ]
                if dropped:
                    self._add_dropped_profiles(window, dropped, repeats=True)
                self._restore_curve_styles(window, state.get("styles"))
                window.graph_look.restore(state.get("graph_look"))
                if isinstance(state.get("legend"), bool) and window.graph_look.legend_shown is None:
                    # Shown or not as it was, by the preference of then: nobody
                    # chose it here, and a figure keeps its own usual.
                    window._profile_legend_default = state["legend"]
                    window.graph_look.set_legend(None)
                self._restore_plot_range(window.plot_widget, state)
        overviews = layout.get("profile_overviews", {})
        if isinstance(overviews, dict):
            for source_id, state in overviews.items():
                source = self.experiment.get(source_id)
                if source is None or source.stack is None:
                    continue
                self.show_saved_profiles_overview(source_id)
                window = self.saved_profile_overview_windows.get(source_id)
                if window is None or not isinstance(state, dict):
                    continue
                restore_title(window, state)
                self._restore_geometry_text(window, state.get("geometry"))
                window.spin_layer.setValue(int(state.get("layer", 0)))
                window.tabs.setCurrentIndex(int(state.get("tab", 0)))
                looks = state.get("graph_looks")
                # (Without one: as athina draws it, not with the default of new graphs.)
                window.restore_looks({**dict.fromkeys(window.graph_looks), **(looks if isinstance(looks, dict) else {})})

    def _close_saved_profile_windows(self) -> None:
        for _profile_id, window in list(self._all_saved_profile_entries()):
            window.close()
        self.saved_profile_windows.clear()
        self.additional_saved_profile_windows.clear()

    def _save_overview_profile_operation(
        self,
        analysis_type: str,
        source_profile_id: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        source_profile = self.experiment.get(str(source_profile_id))
        if source_profile is None:
            self._say_dataset_gone("1D Data Processing")
            return None
        if source_profile.profile is None:
            return None
        metadata = get_analysis_metadata(source_profile)
        if not isinstance(metadata, dict):
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save profile operation",
                "The calculated profile has an invalid shape.",
            )
            return
        derived_metadata = deepcopy(metadata)
        parameters = dict(derived_metadata.get("parameters", {}))
        parameters["profile_operation"] = with_quantity(deepcopy(dict(details)), source_profile)
        parameters["operation_source_profile"] = {
            "item_id": source_profile.item_id,
            "name": source_profile.name,
        }
        derived_metadata["parameters"] = parameters
        result_metadata = dict(derived_metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "saved_profiles_overview"
        derived_metadata["result"] = result_metadata

        safe_name = name_part(result_name) or "operation"
        source_axis = source_profile.profile.dims[0]
        axis_attrs = dict(source_profile.profile.coords[source_axis].attrs)
        if str(analysis_type) in {"line_profile", "xps_profile"}:
            profile = line_profile_data_array(
                x,
                values,
                metadata=derived_metadata,
                distance_attrs=axis_attrs,
            )
            kind = "line profile"
        else:
            axis = "t" if str(analysis_type) == "t_profile" else "z"
            profile = z_profile_data_array(
                x,
                values,
                metadata=derived_metadata,
                z_attrs=axis_attrs,
                axis=axis,
            )
            kind = f"{axis} profile"
        with_step_named(profile, source_profile, parameters["profile_operation"])
        item = self._save_line_analysis(
            profile,
            name=f"{source_profile.name}_{safe_name}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            item, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(item.item_id)
        return item

    def display_saved_profile(
        self,
        item: ExperimentItem,
        *,
        profile_display_id: str | None = None,
    ) -> SavedProfileWindow | None:
        if item.profile is None:
            return None
        window = self._make_saved_profile_window(item, self)
        display_id = self.saved_profile_registry.register(
            window,
            item.item_id,
            display_id=profile_display_id,
        )
        window.profile_display_id = display_id
        self._connect_process_menu(window)
        window.closed.connect(
            lambda _item_id, target=window: (
                self._on_saved_profile_instance_closed(target)
            )
        )
        window.closed.connect(
            lambda _item_id, target=window: (
                self._clear_1d_operations_target_if(target)
            )
        )
        window.source_geometry_toggled.connect(
            self.set_analysis_geometry_visible
        )
        window.show_all_requested.connect(
            self.show_saved_profiles_overview
        )
        window.btn_save_graph.clicked.connect(
            lambda _checked=False, target=window: self.save_graph(target)
        )
        window.profiles_dropped.connect(
            lambda item_ids, w=window: self._add_dropped_profiles(
                w,
                item_ids,
            )
        )
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_1d_operations_target(window)
        return window

    @staticmethod
    def _profile_value_label(profile, metadata: dict) -> str:
        """What the y axis of a saved profile is called."""
        label = str(metadata.get("result", {}).get("y_label", "")).strip()
        units = str(profile.attrs.get("units", "")).strip()
        return label or (f"Signal ({units})" if units else "Signal")

    def _make_saved_profile_window(self, item: ExperimentItem, parent) -> SavedProfileWindow:
        """The window of a saved profile, not yet one of the open ones."""
        profile, metadata = item.profile, get_analysis_metadata(item) or {}
        axis_name = profile.dims[0]
        result = metadata.get("result", {})
        source = metadata.get("source", {})
        profile_type = str(
            metadata.get("analysis_type", item.kind)
        ).replace("_", " ")
        window = SavedProfileWindow(
            item.item_id,
            item.name,
            profile.coords[axis_name].values,
            profile.values,
            x_label=str(result.get("x_label", self._profile_axis_label(profile))),
            y_label=self._profile_value_label(profile, metadata),
            profile_type=profile_type,
            source_name=str(source.get("name", item.name)),
            # As the curve is when it is asked for: a line of the console may
            # have made a cosine of its angles while the window is open.
            angle_period=lambda item_id=item.item_id: curve_angle_period(self.experiment.get(item_id)),
            annotation_color=str(
                metadata.get(ANALYSIS_ANNOTATION_KEY, {}).get(
                    "color",
                    "#000000",
                )
            ),
            annotation_visible=self._profile_mark_shown(item),
            x_unit=self._profile_x_unit(profile),
            parent=parent,
        )
        window.find_errors_in(lambda: self.experiment)
        return window

    def _saved_analyses_for_source(
        self,
        source_item_id: str,
    ) -> list[ExperimentItem]:
        result = []
        for item in self.experiment.items():
            if item.kind == "backup":
                continue
            # Read only, so no copy (the menus ask after every command).
            metadata = stored_analysis_metadata(item)
            if not isinstance(metadata, dict):
                continue
            source = metadata.get("source", {})
            if (
                isinstance(source, dict)
                and str(source.get("item_id", ""))
                == str(source_item_id)
                and isinstance(
                    metadata.get(ANALYSIS_ANNOTATION_KEY),
                    dict,
                )
            ):
                result.append(item)
        return result

    def show_saved_profiles_overview(self, item_id: str) -> None:
        item = self.experiment.get(str(item_id))
        if item is None:
            return
        metadata = get_analysis_metadata(item)
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            source_id = (
                str(source.get("item_id", ""))
                if isinstance(source, dict)
                else ""
            )
        else:
            source_id = item.item_id if item.stack is not None else ""
        source_item = self.experiment.get(source_id)
        if source_item is None or source_item.stack is None:
            QMessageBox.information(
                self,
                "Source image unavailable",
                "The source dataset is no longer present in the experiment.",
            )
            return
        analyses = self._saved_analyses_for_source(source_id)
        if not analyses:
            QMessageBox.information(
                self,
                "No saved profiles",
                "No saved profiles are linked to this source image.",
            )
            return
        window = self.saved_profile_overview_windows.get(source_id)
        if window is not None:
            window.show_source(source_item, self._values_stack(source_item))
            window.show_analyses(analyses)
            window.show()
            window.raise_()
            window.activateWindow()
            self._set_1d_operations_target(window)
            return
        window = SavedProfilesOverviewWindow(
            source_item,
            analyses,
            parent=self,
            source_stack=self._values_stack(source_item),
            list_names=lambda items: self.experiment.list_names(items),
            graph_made=self._offer_in_graph_menu,
        )
        window.closed.connect(
            lambda closed_id: self.saved_profile_overview_windows.pop(
                closed_id,
                None,
            )
        )
        window.closed.connect(
            lambda _closed_id, target=window: (
                self._clear_1d_operations_target_if(target)
            )
        )
        window.operation_target_changed.connect(
            lambda target=window: self._refresh_1d_operations_target(target)
        )
        window.operation_target_changed.connect(self._retarget_drawing_palette)
        for changed in (window.spin_layer.valueChanged, window.tabs.currentChanged, window.look_changed):
            changed.connect(self._window_view_changed)  # both are saved
        self.saved_profile_overview_windows[source_id] = window
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_1d_operations_target(window)

    def _refresh_profile_overviews(self, item_ids) -> None:
        """The overviews of images that changed, were renamed or show another
        chunk, or whose saved profiles did: they drew the old values, while
        their operations took the new ones. And the On image buttons, when
        the pixels of an image moved or came back."""
        for item_id in item_ids:
            for item in self._saved_analyses_for_source(item_id):
                self._sync_source_buttons(item.item_id, self._profile_mark_shown(item))
        for source_id, window in list(self.saved_profile_overview_windows.items()):
            source = self.experiment.get(source_id)
            if source is None or source.stack is None or source.stack.is_empty:
                continue
            if source_id in item_ids:
                window.show_source(source, self._values_stack(source))
            if any(item.item_id in item_ids for item in window.analyses):
                window.show_analyses(self._saved_analyses_for_source(source_id))

    def _analysis_annotation(
        self,
        item: ExperimentItem,
    ) -> tuple[dict, dict] | None:
        metadata = get_analysis_metadata(item)
        if not isinstance(metadata, dict):
            return None
        annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
        geometry = metadata.get("geometry")
        if not isinstance(annotation, dict) or not isinstance(geometry, dict):
            return None
        return metadata, annotation

    def _analysis_tag(self, metadata: dict, label: str) -> str:
        """``label`` without the source dataset's name, for its image."""
        source = metadata.get("source", {})
        if not isinstance(source, dict):
            return label
        item = self.experiment.get(str(source.get("item_id", "")))
        names = [item.name] if item is not None else []
        names.append(str(source.get("name", "")))
        return analysis_tag(label, names)

    def _refresh_source_annotations(self, source_item_id: str) -> None:
        """Show the marks of an image's saved profiles as they are now, in
        every window of the image (on its drawing layer)."""
        for display in self._stack_displays_for_item(str(source_item_id)):
            display.load_drawing()

    @staticmethod
    def _stored_analysis_metadata(item: ExperimentItem) -> dict | None:
        """An item's analysis metadata as kept, not a copy: only read it
        (get_analysis_metadata gives a copy to change)."""
        if item.profile is not None:
            metadata = item.profile.attrs.get(ANALYSIS_METADATA_KEY)
        elif item.stack is not None:
            metadata = item.stack.data_array.attrs.get(ANALYSIS_METADATA_KEY)
        else:
            return None
        return metadata if isinstance(metadata, dict) else None

    def _profile_mark_shown(self, item: ExperimentItem) -> bool:
        """Whether a saved profile's mark shows on its image (never when
        the image is gone or its pixels moved, nor for a backup)."""
        resolved = None if item.kind == "backup" else self._analysis_annotation(item)
        if resolved is None or not resolved[1].get("shown", False):
            return False
        source = resolved[0].get("source")
        source_item = (
            self.experiment.get(str(source.get("item_id", "")))
            if isinstance(source, dict)
            else None
        )
        return (
            source_item is not None
            and source_item.stack is not None
            and mark_has_place(resolved[1], source_item.full_stack.data_array.attrs)
        )

    def _marks_off_note(self, source_id: str) -> str:
        """For the status bar after a step that moved the pixels of an image,
        or changed the steps of its axes unevenly: the marks of its saved
        profiles that went off it."""
        attrs = self.experiment.get(source_id).metadata
        last = len(history_in(attrs))
        count = 0
        for item in self._saved_analyses_for_source(source_id):
            annotation = self._stored_analysis_metadata(item)[ANALYSIS_ANNOTATION_KEY]
            moved = annotation.get(PIXELS_MOVED_KEY) or {}
            count += bool(annotation.get("shown")) and moved.get("step") == last and not mark_has_place(annotation, attrs)
        if not count:
            return ""
        why = "its pixels moved" if history_in(attrs)[-1].get(PIXELS_MOVED_KEY) else "its steps changed unevenly"
        return f"; {why}, so the mark{'s' * (count > 1)} of {count} saved profile{'s' * (count > 1)} went off the image"

    @staticmethod
    def _store_analysis_metadata(item: ExperimentItem, metadata: dict) -> None:
        if item.profile is not None:
            item.profile.attrs[ANALYSIS_METADATA_KEY] = metadata
        elif item.stack is not None:
            item.stack.data_array.attrs[ANALYSIS_METADATA_KEY] = metadata

    def _sync_source_buttons(self, item_id: str, shown: bool) -> None:
        """The On image buttons of a saved profile's windows."""
        for profile_window in self._saved_profile_viewers_for_item(str(item_id)):
            if profile_window.chk_show_source.isChecked() != bool(shown):
                with signals_blocked(profile_window.chk_show_source):
                    profile_window.chk_show_source.setChecked(bool(shown))

    def _recolor_saved_profile(self, item: ExperimentItem, color: str) -> None:
        """A saved profile's curve takes the new color of its mark: in its
        windows and in the saved-profiles overview of its image."""
        for profile_window in self._saved_profile_viewers_for_item(item.item_id):
            profile_window._profile_graph_set_target_color("main", color)
        for display in self._stack_displays_for_item(item.item_id):
            display.set_analysis_annotation(available=True, color=color)
        metadata = get_analysis_metadata(item) or {}
        source = metadata.get("source", {})
        overview = self.saved_profile_overview_windows.get(
            str(source.get("item_id", "")) if isinstance(source, dict) else ""
        )
        if overview is not None:
            overview.set_profile_color(item.item_id, color)

    def show_analysis_geometry(self, item_id: str) -> None:
        self.set_analysis_geometry_visible(item_id, True)

    def set_analysis_geometry_visible(
        self,
        item_id: str,
        visible: bool,
    ) -> None:
        """Show a saved profile's mark on its image (opening the image) or
        hide it; the saved profile keeps which."""
        analysis_item = self.experiment.get(str(item_id))
        if analysis_item is None:
            return
        resolved = self._analysis_annotation(analysis_item)
        if resolved is None:
            return
        if analysis_item.kind == "backup":
            self._sync_source_buttons(analysis_item.item_id, False)
            self.statusBar().showMessage(
                f"{analysis_item.name} is a backup: the mark on the image is that of its dataset."
            )
            return
        metadata, annotation = resolved
        source = metadata.get("source", {})
        source_id = (
            str(source.get("item_id", ""))
            if isinstance(source, dict)
            else ""
        )
        source_item = self.experiment.get(source_id)
        if source_item is None or source_item.stack is None:
            if visible:
                QMessageBox.information(
                    self,
                    "Source image unavailable",
                    "The source dataset for this profile is no longer "
                    "present in the experiment.",
                )
            self._sync_source_buttons(analysis_item.item_id, False)
            return
        if visible and not mark_has_place(annotation, source_item.full_stack.data_array.attrs):
            self._sync_source_buttons(analysis_item.item_id, False)
            self.statusBar().showMessage(
                f"The pixels of {source_item.name} moved, or its steps changed unevenly, since "
                f"{analysis_item.name} was measured: "
                "its mark has no place on the image."
            )
            return
        if bool(annotation.get("shown", False)) != bool(visible):
            annotation["shown"] = bool(visible)
            self._store_analysis_metadata(analysis_item, metadata)
            self._mark_experiment_dirty("profile_marks")
        if visible and source_id not in self.stack_display_windows:
            self.display_experiment_item(source_id)
        self._refresh_source_annotations(source_id)
        self._sync_source_buttons(analysis_item.item_id, visible)
        if visible:
            display = self.stack_display_windows.get(source_id)
            if display is not None:
                display.raise_()
            self.statusBar().showMessage(
                f"Showing acquisition geometry for {analysis_item.name}."
            )

    def _on_saved_profile_instance_closed(
        self,
        window: SavedProfileWindow,
    ) -> None:
        self.saved_profile_registry.unregister(window)

    def _annotate_saved_analysis(
        self,
        item: ExperimentItem,
        *,
        show_on_source: bool = True,
    ) -> dict:
        metadata = get_analysis_metadata(item)
        if metadata is None:
            return {}
        source = metadata.get("source", {})
        source_id = str(source.get("item_id", "")) if isinstance(source, dict) else ""
        # One that no other profile saved from this image has: the first of
        # any image is red.
        used = [
            str(stored_analysis_metadata(other)[ANALYSIS_ANNOTATION_KEY].get("color", ""))
            for other in self._saved_analyses_for_source(source_id)
            if other.item_id != item.item_id
        ]
        metadata = add_analysis_annotation(
            metadata,
            label=item.name,
            color=free_color(ANALYSIS_ANNOTATION_COLORS, used),
        )
        if self.experiment.get(source_id) is None:
            # An interactive XMC(L)D result was never in the experiment (the
            # message was that the source is "no longer present").
            show_on_source = False
        metadata[ANALYSIS_ANNOTATION_KEY]["shown"] = bool(show_on_source)
        self._store_analysis_metadata(item, metadata)
        if show_on_source:
            self.set_analysis_geometry_visible(item.item_id, True)
        else:
            self._refresh_source_annotations(source_id)
        return metadata

    def _refresh_profile_overview_for_metadata(
        self,
        metadata: dict,
    ) -> None:
        source = metadata.get("source", {})
        source_id = (
            str(source.get("item_id", ""))
            if isinstance(source, dict)
            else ""
        )
        self._refresh_saved_profiles_for_source(source_id)

    def _follow_saved_profiles(self) -> None:
        """Datasets came, went or were overwritten, saved profiles among them
        (from the console, its Undo, a result that keeps the record of the
        profile it was made from): the open images mark those there are now,
        and the Saved profiles windows list them. (An old mark on the image
        took the Undo of the next object drawn with it, as it was mended.)"""
        now: dict[str, list] = {}
        for item in self.experiment.items():
            metadata = stored_analysis_metadata(item) if item.kind != "backup" else None
            source = metadata.get("source") if isinstance(metadata, dict) else None
            if isinstance(source, dict) and isinstance(metadata.get(ANALYSIS_ANNOTATION_KEY), dict):
                now.setdefault(str(source.get("item_id", "")), []).append((item.item_id, metadata))
        before, self._saved_profiles_seen = self._saved_profiles_seen, now
        for source_id in before.keys() | now.keys():
            old, new = before.get(source_id, []), now.get(source_id, [])
            if len(old) != len(new) or any(
                a != b or was is not is_now for (a, was), (b, is_now) in zip(old, new)
            ):
                self._refresh_source_annotations(source_id)
                for display in self._stack_displays_for_item(source_id):
                    display.set_saved_profiles_available(source_id in now)
        for source_id, window in list(self.saved_profile_overview_windows.items()):
            listed = [item_id for item_id, _metadata in now.get(source_id, [])]
            if self.experiment.get(source_id) is None or listed != [
                item.item_id for item in window.analyses
            ]:
                self._refresh_saved_profiles_for_source(source_id)
            else:
                window.refresh_names()

    def _refresh_saved_profiles_for_source(self, source_id: str) -> None:
        source_id = str(source_id)
        self._refresh_source_annotations(source_id)
        analyses = self._saved_analyses_for_source(source_id)
        for display in self._stack_displays_for_item(source_id):
            display.set_saved_profiles_available(bool(analyses))
        window = self.saved_profile_overview_windows.get(source_id)
        if window is not None:
            if analyses and self.experiment.get(source_id) is not None:
                # In place: a new window came to the front, with its first
                # curve as the target of the 1D operations.
                window.show_analyses(analyses)
            else:
                self.saved_profile_overview_windows.pop(source_id)
                window.close()
