"""Drift correction of image stacks: automatic alignment (cross-correlation
and the other methods, run layer chunk by layer chunk in a worker thread),
manual drift (a crosshair placed on a feature, click to drift, linear and
cascaded shifts), the global drift reference and saved drift corrections
applied to other stacks, and the alignment settings kept with the
experiment. MainWindow takes these methods from :class:`AlignmentMixin`.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import ondemand
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.drawing import coordinate_map
from pyathina.drift import (
    DRIFT_KEYS,
    NOT_SAVED,
    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
    add_to_saved_drift,
    applied_in_own_rows,
    chunk_with_saved_drift,
    copy_in_decimals,
    corrections_in_own_rows,
    corrections_to_apply,
    implausible_limit_text,
    implausible_shifts,
    layers_text,
    moved_before_text,
    layers_where,
    moved_as_saved,
    other_pixels_text,
    repaired_saved_drift_transforms,
    saved_drift_in,
    saved_drift_ranks,
    store_saved_drift,
    turned_axes,
    turned_axes_text,
    uneven_text,
    without_drift_of_others,
)
from pyathina.experiment import (
    ExperimentItem,
    GLOBAL_DRIFT_REFERENCE_METADATA_KEY,
)
from pyathina.formatting import same_units
from pyathina.image_operations import angles_wrap, is_numbered_map
from pyathina.layer_places import LayersSeen
from pyathina.models import ImageStack, physical_memory
from pyathina.operands import operand_metadata
from pyathina.preferences import Preferences
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_METHOD_PHASE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    WARP_MODEL_TRANSLATION,
    apply_shift,
    apply_warp,
    available_worker_count,
    drift_by_phase_correlation,
    drift_measured,
    drift_uncertain,
    nearest_pixel_corrections,
    normalize_alignment_roi,
    suggest_alignment_rois,
    translation_transform_from_shift,
    whole_pixel_shifts_from_transforms,
)
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import keys_wait
from pyathina.workers import AlignmentWorker, create_alignment_thread
from pyathina.workspace import StackDisplayWindow

ALIGNMENT_SETTINGS_KEY = "alignment/options"
ALIGNMENT_EXPERIMENT_METADATA_KEY = "pyathina_alignment_options"
logger = logging.getLogger(__name__)


class _SearchCancelled(Exception):
    """Cancel during the search for drift ROIs; nothing was changed."""


class AlignmentMixin:
    """The drift correction methods of MainWindow (``self`` is the main
    window)."""

    def show_drift_panel(self) -> None:
        """The panel for both ways (D). A manual drift that is on goes on: only
        its button and closing the panel end it."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        self._save_alignment_settings()
        self._show_processing_panel_sidecar(
            "drift",
            focus_widget=self.processing.btn_auto_align,
        )
        self.notify(
            "Choose drift options, then press Auto drift correction, or switch Manual drift on."
        )

    def _refuse_manual_drift_on_preview(self, item, display) -> bool:
        """True, after saying so, for an Interactive XMCD window: it moves
        w2 with its own drift (the arrow keys), and the Drift panel's tools
        are off for it, so a crosshair placed there could not be removed."""
        if item.item_id not in self._interactive_xmcd_items:
            return False
        self._end_manual_drift_on(item.item_id, display)
        self.notify(
            "Interactive XMCD has its own drift: the arrow keys move w2 by "
            "Drift px. Manual drift works on datasets."
        )
        return True

    def _end_manual_drift_on(self, item_id: str, display) -> None:
        """No manual drift crosshair or markers on ``display``, when manual
        drift had a session there (an Interactive XMCD window's Align mode
        has crosshairs of its own, which stay)."""
        state = self._manual_drift_states.pop(str(item_id), None)
        if display is None or state is None:
            return
        display.viewer.show_crosshair(False, reset_position=False)
        display.viewer.set_anchor_marker(None)
        display.viewer.set_linear_reference(None)
        display.viewer.set_global_reference_marker(None)

    def show_manual_drift_panel(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if self._refuse_manual_drift_on_preview(item, display):
            return
        self._save_alignment_settings()
        self._show_processing_panel_sidecar(
            "drift",
            focus_widget=self.processing.btn_set_manual_anchor,
        )
        self.set_manual_drift_enabled(True)
        display.raise_()
        display.activateWindow()
        self._set_active_window(item.item_id, display)
        self.notify(
            "Manual drift ready: place the crosshair on a feature, "
            "then set the anchor."
        )

    def _alignment_method_buttons(self) -> dict[str, object]:
        return {
            ALIGNMENT_METHOD_ECC: self.processing.radio_registration,
            ALIGNMENT_METHOD_FEATURE: (
                self.processing.radio_feature_registration
            ),
            ALIGNMENT_METHOD_CORRELATION: self.processing.radio_correlation,
            ALIGNMENT_METHOD_PHASE: self.processing.radio_phase,
        }

    def _set_alignment_method(self, method: str) -> None:
        button = self._alignment_method_buttons().get(str(method))
        if button is None:
            button = self.processing.radio_correlation
        with signals_blocked(*self._alignment_method_buttons().values()):
            button.setChecked(True)
        self.processing._update_registration_controls()

    def _alignment_settings_payload(self) -> dict:
        return {
            "method": self._current_alignment_method(),
            "reference_mode": self._current_alignment_reference_mode(),
            "upsample_factor": int(self.processing.spin_upsample.value()),
            "workers": int(self.processing.spin_workers.value()),
            "auto_roi_count": int(
                self.processing.spin_auto_roi_count.value()
            ),
            "allow_rotation": self.processing.chk_allow_rotation.isChecked(),
            "allow_scale": self.processing.chk_allow_scale.isChecked(),
            "allow_skew": self.processing.chk_allow_skew.isChecked(),
            "save_metadata": (
                self.processing.chk_save_drift_metadata.isChecked()
            ),
            "whole_pixels": self.processing.whole_pixels_enabled(),
            "global_drift_scope": self.processing.global_drift_scope(),
        }

    def _restore_alignment_settings(
        self,
        *,
        from_experiment: bool = False,
    ) -> None:
        settings = None
        if from_experiment:
            raw_experiment = self.experiment.metadata.get(
                ALIGNMENT_EXPERIMENT_METADATA_KEY
            )
            if isinstance(raw_experiment, dict):
                settings = raw_experiment
        if settings is None:
            raw = self.settings.value(ALIGNMENT_SETTINGS_KEY, "")
            if not isinstance(raw, str) or not raw:
                return
            try:
                settings = json.loads(raw)
            except (TypeError, ValueError):
                return
        if not isinstance(settings, dict):
            return

        self._set_alignment_method(str(settings.get("method", "")))
        reference_mode = str(settings.get("reference_mode", ""))
        self.processing.chk_cumulative_alignment.setChecked(
            reference_mode == ALIGNMENT_REFERENCE_CUMULATIVE
        )
        for key, widget in (
            ("upsample_factor", self.processing.spin_upsample),
            ("workers", self.processing.spin_workers),
            ("auto_roi_count", self.processing.spin_auto_roi_count),
        ):
            try:
                value = int(settings[key])
            except (KeyError, TypeError, ValueError):
                continue
            widget.setValue(
                max(widget.minimum(), min(value, widget.maximum()))
            )
        for key, widget in (
            ("allow_rotation", self.processing.chk_allow_rotation),
            ("allow_scale", self.processing.chk_allow_scale),
            ("allow_skew", self.processing.chk_allow_skew),
            ("save_metadata", self.processing.chk_save_drift_metadata),
        ):
            if key in settings:
                widget.setChecked(bool(settings[key]))
        if "whole_pixels" in settings:
            self.processing.chk_whole_pixels.setChecked(
                bool(settings["whole_pixels"])
            )
        elif "manual_subpixel" in settings:
            # athina 1.26 and older: manual drift's Subpixel correction,
            # unticked for whole pixels; Whole pixels took its place.
            self.processing.chk_whole_pixels.setChecked(
                not bool(settings["manual_subpixel"])
            )
        scope = str(settings.get("global_drift_scope", ""))
        index = self.processing.cmb_global_drift_scope.findData(scope)
        if index >= 0:
            self.processing.cmb_global_drift_scope.setCurrentIndex(index)
        self.processing._update_registration_controls()

    def _connect_alignment_settings_persistence(self) -> None:
        for button in self._alignment_method_buttons().values():
            button.toggled.connect(self._save_alignment_settings)
        for spin in (
            self.processing.spin_upsample,
            self.processing.spin_workers,
            self.processing.spin_auto_roi_count,
        ):
            spin.valueChanged.connect(self._save_alignment_settings)
        for checkbox in (
            self.processing.chk_cumulative_alignment,
            self.processing.chk_allow_rotation,
            self.processing.chk_allow_scale,
            self.processing.chk_allow_skew,
            self.processing.chk_save_drift_metadata,
            self.processing.chk_whole_pixels,
        ):
            checkbox.toggled.connect(self._save_alignment_settings)
        self.processing.cmb_global_drift_scope.currentIndexChanged.connect(
            self._save_alignment_settings
        )

    def _save_alignment_settings(self, *_args) -> None:
        payload = self._alignment_settings_payload()
        self.settings.setValue(
            ALIGNMENT_SETTINGS_KEY,
            json.dumps(payload, sort_keys=True),
        )
        self.settings.sync()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = payload
        self._schedule_modified_marker()  # quitting asks about it

    def _active_item_is_aligning(self) -> bool:
        if not self._alignment_running:
            return False
        context = self._active_context(show_message=False, complex_ok=True)
        return (
            context is not None
            and context[0].item_id == self._alignment_target_id
        )

    def _is_aligning(self, item) -> bool:
        return self._alignment_running and item.item_id == self._alignment_target_id

    def _refuse_while_aligning(self, item, before_what: str) -> bool:
        """True, after telling the user, for the dataset that drift correction
        is still working on: changed, it could not take the result."""
        if not self._is_aligning(item):
            return False
        QMessageBox.information(
            self, "Alignment running", f"Wait for drift correction to finish before {before_what}."
        )
        return True

    def _mark_alignment_reference_user_set(self, *_args) -> None:
        self._alignment_reference_user_set = True

    def _alignment_reference_frame_for_target(
        self,
        item_id: str,
        current_index: int,
    ) -> int | None:
        if self._alignment_reference_target_id != str(item_id):
            self._alignment_reference_target_id = str(item_id)
            self._alignment_reference_user_set = False
        if self._alignment_reference_user_set:
            return None
        return int(current_index)

    def _sync_alignment_reference_to_frame(
        self,
        item_id: str,
        current_index: int,
    ) -> None:
        reference_frame = self._alignment_reference_frame_for_target(
            item_id,
            current_index,
        )
        if reference_frame is None:
            return
        with signals_blocked(self.processing.spin_reference):
            self.processing.spin_reference.setValue(
                max(
                    self.processing.spin_reference.minimum(),
                    min(
                        int(reference_frame),
                        self.processing.spin_reference.maximum(),
                    ),
                )
            )

    def show_alignment_roi(self, visible: bool) -> None:
        context = self._active_context(show_message=visible, complex_ok=True)
        if context is None:
            if visible:
                with signals_blocked(self.processing.chk_alignment_roi):
                    self.processing.chk_alignment_roi.setChecked(False)
            return
        _, window = context
        window.show_roi(visible)
        with signals_blocked(self.processing.chk_profile_roi):
            self.processing.chk_profile_roi.setChecked(visible)
        with signals_blocked(self.processing.chk_operations_roi):
            self.processing.chk_operations_roi.setChecked(visible)

    def _manual_drift_state(self, item_id: str) -> dict:
        state = self._manual_drift_states.setdefault(
            str(item_id),
            {
                "enabled": False,
                "anchor_physical": None,
                "anchor_layer": None,
                "click_mode": False,
                "linear_start": None,
                "axes": None,  # the x and y values the points are given in
                "layers": LayersSeen(),
            },
        )
        item = self.experiment.get(str(item_id))
        if item is not None and item.stack is not None:
            self._manual_points_follow(state, item)
        return state

    def _manual_points_follow(self, state: dict, item: ExperimentItem) -> None:
        """The anchor and the start of Linear drift stay on their pixels when
        the image has other x and y values since they were set: an anchor set
        in µm was read in nm, and drifted the layer out of the picture. The
        start goes with its layer when others were removed, inserted or
        turned round; on a layer that is gone it is given up."""
        stack, start = item.stack, state["linear_start"]
        numbers = [int(start["layer"]) if start is not None else 0, int(state["anchor_layer"] or 0)]
        (layer, there), (anchor_layer, _there) = state["layers"].follow(item, numbers)
        if state["anchor_layer"] is not None:
            state["anchor_layer"] = anchor_layer
        if start is not None and there:
            start["layer"] = layer
        elif start is not None:
            state["linear_start"] = None
            self.notify("The layer with the start of Linear drift is gone: set the start again.", 6000)
        self._manual_points_to_axes(state, (stack.x_coords, stack.y_coords))

    def _rescale_manual_drift(self, item_id: str, old_axes, new_axes) -> None:
        """The same, told by Set scaling: only the values of the axes changed
        (``old_axes`` to ``new_axes``, each (x values, y values))."""
        state = self._manual_drift_states.get(str(item_id))
        if state is not None and state.get("axes") is not None:
            self._manual_points_to_axes(state, new_axes, rescaled=True)
        reference = self._global_drift_reference
        if reference is not None and reference.get("source_item_id") == str(item_id):
            self._global_reference_follows(old_axes, new_axes)

    def _global_reference_follows(self, old_axes=None, new_axes=None) -> None:
        """The global reference stays on its pixel of the image it was saved
        from when that has other x and y values since, as the anchor does
        (:meth:`_manual_points_follow`): Drift to ref moved a stack beside
        its place. ``old_axes``, ``new_axes``: told by Set scaling."""
        reference = self._global_drift_reference
        item = None if reference is None else self.experiment.get(str(reference.get("source_item_id") or ""))
        if item is None or item.stack is None:
            return
        now = (item.stack.x_coords, item.stack.y_coords)
        state = self._global_reference_state
        if state is None or state["of"] is not reference:  # just saved, or read from a file
            first = now if old_axes is None else old_axes
            state = {
                "of": reference, "axes": tuple(np.array(values, dtype=np.float64) for values in first),
                "anchor_physical": tuple(reference["point_physical"]), "linear_start": None, "click_mode": False,
            }
            self._global_reference_state = state
        self._manual_points_to_axes(state, now if new_axes is None else new_axes, rescaled=new_axes is not None)
        point = state["anchor_physical"]
        if point == tuple(reference["point_physical"]):
            return
        if point is None:  # its rows or columns may have been turned round
            self._global_drift_reference = None
            self.experiment.metadata.pop(GLOBAL_DRIFT_REFERENCE_METADATA_KEY, None)
            self.notify(f"The axes of {item.name} were turned round: save the global drift reference again.", 6000)
            return
        state["of"] = self._global_drift_reference = {
            **reference,
            "point_physical": point,
            "axis_units": {axis: item.stack.axis_units(axis) for axis in "xy"},
        }
        self.experiment.metadata[GLOBAL_DRIFT_REFERENCE_METADATA_KEY] = dict(self._global_drift_reference)

    @staticmethod
    def _manual_points_to_axes(state: dict, axes, *, rescaled: bool = False) -> None:
        """The points of ``state`` in the values of ``axes``, on their pixels.
        They are given up where they cannot follow: with an axis turned round,
        unless it is ``rescaled``, its rows may have been turned with it."""
        axes = tuple(np.array(values, dtype=np.float64) for values in axes)
        before, state["axes"] = state.get("axes"), axes
        anchor, start = state["anchor_physical"], state["linear_start"]
        if (
            before is None
            or (anchor is None and start is None)
            or all(np.array_equal(old, new) for old, new in zip(before, axes))
            or any(old.size != new.size for old, new in zip(before, axes))  # cropped: the rest as it was
        ):
            return
        maps = [
            None if not rescaled and old.size > 1 and np.array_equal(old[::-1], new) else coordinate_map(old, new)
            for old, new in zip(before, axes)
        ]

        def moved(point):
            return None if None in maps else tuple(to_new(value) for to_new, value in zip(maps, point))

        state["anchor_physical"] = None if anchor is None else moved(anchor)
        state["click_mode"] = bool(state["click_mode"] and state["anchor_physical"] is not None)
        if start is not None:
            point = moved(start["point_physical"])
            state["linear_start"] = None if point is None else {**start, "point_physical": point}

    def _stop_manual_drift_session(self) -> None:
        """End manual correction and remove its temporary image overlays."""
        self._manual_drift_states.clear()
        self._global_reference_visible = False
        for _item_id, display in self._all_stack_display_entries():
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
            display.viewer.set_global_reference_marker(None)
        self.processing.set_manual_drift_state(
            enabled=False,
            anchor_set=False,
            linear_pending=False,
            click_mode=False,
            global_reference_set=self._global_drift_reference is not None,
            global_reference_visible=False,
        )

    def _sync_manual_drift_controls(
        self,
        item: ExperimentItem | None,
        display: StackDisplayWindow | None,
    ) -> None:
        if item is None or display is None or item.kind == "backup":
            self.processing.set_manual_drift_state(
                enabled=False,
                anchor_set=False,
                linear_pending=False,
                click_mode=False,
                global_reference_set=(
                    self._global_drift_reference is not None
                ),
                global_reference_visible=False,
            )
            return
        state = self._manual_drift_state(item.item_id)
        enabled = bool(state["enabled"])
        anchor = state["anchor_physical"]
        linear_start = state["linear_start"]
        display.viewer.show_crosshair(
            enabled,
            reset_position=False,
        )
        display.viewer.set_anchor_marker(
            anchor if enabled else None
        )
        display.viewer.set_linear_reference(
            (
                linear_start["point_physical"]
                if enabled and linear_start is not None
                else None
            )
        )
        global_point = (
            self._visible_global_reference_point(item)
            if enabled
            else None
        )
        for _item_id, window in self._all_stack_display_entries():
            if window is not display:
                window.viewer.set_global_reference_marker(None)
        display.viewer.set_global_reference_marker(global_point)
        self.processing.set_manual_drift_state(
            enabled=enabled,
            anchor_set=anchor is not None,
            linear_pending=linear_start is not None,
            click_mode=bool(state["click_mode"]),
            global_reference_set=(
                self._global_drift_reference is not None
            ),
            global_reference_visible=(
                global_point is not None
                and self._global_reference_visible
            ),
        )

    def set_manual_drift_enabled(self, enabled: bool) -> None:
        context = self._active_context(show_message=enabled, complex_ok=True)
        if context is None:
            self.processing.set_manual_drift_state(
                enabled=False,
                anchor_set=False,
                linear_pending=False,
                click_mode=False,
                global_reference_set=(
                    self._global_drift_reference is not None
                ),
                global_reference_visible=False,
            )
            return
        item, display = context
        if enabled and self._refuse_manual_drift_on_preview(item, display):
            self._sync_manual_drift_controls(None, None)
            return
        state = self._manual_drift_state(item.item_id)
        state["enabled"] = bool(enabled)
        if enabled:
            display.viewer.show_crosshair(True, reset_position=True)
        else:
            state["click_mode"] = False
            state["linear_start"] = None
            self._global_reference_visible = False
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
            display.viewer.set_global_reference_marker(None)
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            (
                "Manual drift correction enabled."
                if enabled
                else "Manual drift correction disabled."
            )
        )

    def set_manual_drift_anchor(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = display.viewer.get_crosshair_position()
        state["anchor_physical"] = point
        state["anchor_layer"] = int(display.current_index)
        display.viewer.set_anchor_marker(point)
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            f"Manual drift anchor set on layer {display.current_index}."
        )

    def save_global_drift_reference(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = tuple(
            float(value)
            for value in display.viewer.get_crosshair_position()
        )
        self._global_drift_reference = {
            "point_physical": point,
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
            "source_layer": int(display.current_index),
        }
        self._global_reference_follows()
        self.experiment.metadata[
            GLOBAL_DRIFT_REFERENCE_METADATA_KEY
        ] = dict(self._global_drift_reference)
        self._schedule_modified_marker()
        self._global_reference_visible = True
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            f"Global drift reference saved from {item.name}, "
            f"layer {display.current_index}."
        )

    def show_global_drift_reference(self, visible: bool) -> None:
        context = self._active_context(show_message=visible, complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        self._global_reference_visible = bool(
            visible
            and state["enabled"]
            and self._global_drift_reference is not None
        )
        self._sync_manual_drift_controls(item, display)

    def drift_wrt_global_reference(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        self._global_reference_follows()
        reference = self._global_drift_reference
        if not state["enabled"] or reference is None:
            QMessageBox.information(
                self,
                "Global reference required",
                "Enable manual drift correction and save a global "
                "reference first.",
            )
            return
        error = self._global_reference_compatibility_error(item)
        if error is not None:
            QMessageBox.warning(
                self,
                "Incompatible global reference",
                error,
            )
            return
        target = tuple(reference["point_physical"])
        current = display.viewer.get_crosshair_position()
        target_pixel = self._physical_point_to_pixel(item.stack, target)
        current_pixel = self._physical_point_to_pixel(item.stack, current)
        shift_yx = self._manual_shift_yx(
            reference_pixel=target_pixel,
            selected_pixel=current_pixel,
        )
        if self.processing.global_drift_scope() == "image":
            layers = [int(display.current_index)]
            scope = "current image"
        else:
            layers = list(range(item.stack.n_images))
            scope = "whole stack"
        corrected = self._apply_manual_drift_shifts(
            item,
            display,
            {layer: shift_yx for layer in layers},
            operation="global_reference_drift",
            details={
                "global_reference": dict(reference),
                "selected_point": {
                    "physical": tuple(float(value) for value in current),
                    "pixel": current_pixel,
                    "layer": int(display.current_index),
                },
                "scope": scope,
            },
            crosshair_target=target,
        )
        if corrected:
            self._global_reference_visible = True
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage(
                f"Drifted {scope} relative to the global reference{self._moved_angles_note(item.full_stack)}."
                + self._manual_drift_note
            )

    def _visible_global_reference_point(
        self,
        item: ExperimentItem,
    ) -> tuple[float, float] | None:
        if not self._global_reference_visible:
            return None
        self._global_reference_follows()
        if self._global_reference_compatibility_error(item) is not None:
            return None
        assert self._global_drift_reference is not None
        return tuple(self._global_drift_reference["point_physical"])

    def _global_reference_compatibility_error(
        self,
        item: ExperimentItem,
    ) -> str | None:
        reference = self._global_drift_reference
        if reference is None:
            return "No global drift reference has been saved."
        expected_units = reference["axis_units"]
        actual_units = {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        }
        if not same_units(actual_units, expected_units):
            return (
                "The target axes use different units from the saved "
                f"reference ({actual_units!r} instead of "
                f"{expected_units!r})."
            )
        point = tuple(reference["point_physical"])
        if not self._point_inside_stack(item.stack, point):
            return (
                "The saved global reference lies outside the target "
                "image coordinates."
            )
        return None

    def set_click_to_drift(self, enabled: bool) -> None:
        context = self._active_context(show_message=enabled, complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        state["click_mode"] = bool(
            enabled
            and state["enabled"]
            and state["anchor_physical"] is not None
        )
        self._sync_manual_drift_controls(item, display)
        self.statusBar().showMessage(
            (
                "Click-to-drift enabled: click the feature in each layer."
                if state["click_mode"]
                else "Click-to-drift disabled."
            )
        )

    def drift_current_image_manually(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        self._manual_drift_from_crosshair(
            item,
            display,
            layers=[int(display.current_index)],
            operation="manual_drift_image",
        )

    def cascade_manual_drift(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        first = int(display.current_index)
        self._manual_drift_from_crosshair(
            item,
            display,
            layers=list(range(first, item.stack.n_images)),
            operation="manual_cascade_drift",
        )

    def _manual_drift_from_crosshair(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        *,
        layers: list[int],
        operation: str,
    ) -> bool:
        state = self._manual_drift_state(item.item_id)
        anchor = state["anchor_physical"]
        if not state["enabled"] or anchor is None:
            QMessageBox.information(
                self,
                "Manual drift anchor required",
                "Enable manual drift correction and set an anchor first.",
            )
            return False
        current = display.viewer.get_crosshair_position()
        anchor_pixel = self._physical_point_to_pixel(item.stack, anchor)
        current_pixel = self._physical_point_to_pixel(item.stack, current)
        shift_yx = self._manual_shift_yx(
            reference_pixel=anchor_pixel,
            selected_pixel=current_pixel,
        )
        shifts = {int(layer): shift_yx for layer in layers}
        return self._apply_manual_drift_shifts(
            item,
            display,
            shifts,
            operation=operation,
            details={
                "anchor": {
                    "physical": tuple(float(value) for value in anchor),
                    "pixel": anchor_pixel,
                    "layer": int(state["anchor_layer"]),
                },
                "selected_point": {
                    "physical": tuple(float(value) for value in current),
                    "pixel": current_pixel,
                    "layer": int(display.current_index),
                },
            },
            crosshair_target=anchor,
        )

    def _on_display_left_clicked(
        self,
        item_id: str,
        x: float,
        y: float,
        window: StackDisplayWindow | None = None,
    ) -> None:
        """A click in an image window, ``window``: with Click + advance it
        drifts the layer shown there."""
        if item_id != self.active_window_id:
            return
        item = self.experiment.get(item_id)
        display = window if window is not None else self._target_for_id(item_id)[1]
        if item is None or display is None:
            return
        state = self._manual_drift_state(item_id)
        if not (
            state["enabled"]
            and state["click_mode"]
            and state["anchor_physical"] is not None
        ):
            return
        if not self._point_inside_stack(item.stack, (x, y)):
            return
        display.viewer.set_crosshair_position(x, y)
        corrected = self._manual_drift_from_crosshair(
            item,
            display,
            layers=[int(display.current_index)],
            operation="manual_click_drift",
        )
        if corrected and display.current_index < item.stack.n_images - 1:
            display.set_frame(display.current_index + 1)

    def linear_manual_drift(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        state = self._manual_drift_state(item.item_id)
        if not state["enabled"]:
            return
        point = display.viewer.get_crosshair_position()
        layer = int(display.current_index)
        start = state["linear_start"]
        if start is None:
            state["linear_start"] = {
                "point_physical": point,
                "layer": layer,
            }
            display.viewer.set_linear_reference(point)
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage(
                "Linear drift start set. Select the final layer and position."
            )
            return
        if layer == int(start["layer"]):
            QMessageBox.information(
                self,
                "Final layer required",
                "Select a different final layer for linear drift correction.",
            )
            return

        start_point = tuple(start["point_physical"])
        start_layer = int(start["layer"])
        start_pixel = self._physical_point_to_pixel(
            item.stack,
            start_point,
        )
        final_pixel = self._physical_point_to_pixel(item.stack, point)
        first = min(start_layer, layer)
        last = max(start_layer, layer)
        denominator = float(layer - start_layer)
        shifts = {}
        for index in range(first, last + 1):
            fraction = (index - start_layer) / denominator
            expected_x = start_pixel[0] + fraction * (
                final_pixel[0] - start_pixel[0]
            )
            expected_y = start_pixel[1] + fraction * (
                final_pixel[1] - start_pixel[1]
            )
            shifts[index] = self._manual_shift_yx(
                reference_pixel=start_pixel,
                selected_pixel=(expected_x, expected_y),
            )
        corrected = self._apply_manual_drift_shifts(
            item,
            display,
            shifts,
            operation="linear_drift_correction",
            details={
                "start": {
                    "physical": start_point,
                    "pixel": start_pixel,
                    "layer": start_layer,
                },
                "final": {
                    "physical": tuple(float(value) for value in point),
                    "pixel": final_pixel,
                    "layer": layer,
                },
                "interpolation": "linear by layer index",
            },
            crosshair_target=start_point,
        )
        if corrected:
            state["linear_start"] = None
            display.viewer.set_linear_reference(None)
            self._sync_manual_drift_controls(item, display)
            self.statusBar().showMessage(
                f"Linear drift correction applied{self._moved_angles_note(item.full_stack)}.{self._manual_drift_note}"
            )

    def _moved_angles_note(self, stack: ImageStack) -> str:
        """For the message of a correction that moves a map of angles by parts
        of a pixel: as Rotate, it takes the nearest pixel's angle, since the
        numbers between 179° and -179° are no angles between them; else "".
        Phases that stay far from the wrap are interpolated: half a pixel is
        much for two images to be subtracted. A map of numbered domains or
        particles gets no numbers of others. ``stack``: every chunk."""
        if self.processing.whole_pixels_enabled():
            return ""
        if angles_wrap(stack):
            return " (a map of angles: each pixel its nearest pixel's angle)"
        return " (a map of numbers: each pixel its nearest pixel's number)" if is_numbered_map(stack) else ""

    def _apply_manual_drift_shifts(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        shifts: dict[int, tuple[float, float]],
        *,
        operation: str,
        details: dict,
        crosshair_target: tuple[float, float],
    ) -> bool:
        assert item.stack is not None
        whole_pixels = self.processing.whole_pixels_enabled()
        # Whole pixels: the shifts are whole (_manual_shift_yx), and values
        # are copied (order 0), never interpolated. Angles are too.
        angles = self._moved_angles_note(item.full_stack)
        order = 0 if whole_pixels or angles else 1
        if any(layer < 0 or layer >= item.stack.n_images for layer in shifts):
            raise ValueError("Manual drift layer is outside the stack.")

        def moved(stack: ImageStack) -> ImageStack:
            result = copy_in_decimals(stack) if order else stack.copy(deep=True)
            for layer, shift_yx in shifts.items():
                result.data[layer] = apply_shift(
                    result.data[layer],
                    shift_yx,
                    order=order,
                    mode="nearest",
                )
            return result

        try:
            result = self._per_chunk(item, moved, in_place=True)
        except ValueError as exc:  # a cancelled All chunks run
            self.notify(str(exc))
            return False
        if not self._ensure_processing_backup(item, display):
            return False
        serialized_shifts = [
            {
                "layer": int(layer),
                "shift_yx": tuple(float(value) for value in shift_yx),
            }
            for layer, shift_yx in sorted(shifts.items())
        ]
        # Saved with the stack's other drift corrections, so that Apply
        # saved moves a partner stack by all of them.
        moved_by = np.zeros((result.n_images, 2))
        for layer, shift_yx in shifts.items():
            moved_by[layer] = shift_yx
        transforms = np.stack([translation_transform_from_shift(shift) for shift in moved_by])
        not_saved = self._add_to_saved_drift(
            item,
            result,
            moved_by,
            transforms,
            [WARP_MODEL_TRANSLATION] * result.n_images,
            {"method": operation},
            applied=None if order else nearest_pixel_corrections(moved_by, transforms)[1],
        )
        details = dict(details)
        details["subpixel_correction"] = not whole_pixels
        details["whole_pixels"] = whole_pixels
        self._record_image_operation(
            result,
            item,
            operation,
            function_name=operation,
            shifts=serialized_shifts,
            interpolation_order=order,
            boundary_mode="nearest",
            **details,
        )
        self._replace_active_processed_stack(item, display, result)
        display.viewer.set_crosshair_position(*crosshair_target)
        uneven = uneven_text(result, list(shifts.values()))
        self._manual_drift_note = (f" {uneven}." if uneven else "") + not_saved
        if angles or self._manual_drift_note:
            self.notify(f"Drift corrected{angles}.{self._manual_drift_note}")
        return True

    @staticmethod
    def _physical_point_to_pixel(
        stack: ImageStack,
        point: tuple[float, float],
    ) -> tuple[float, float]:
        start, _ = stack.physical_line_to_pixel(point, point)
        return tuple(float(value) for value in start)

    def _manual_shift_yx(
        self,
        *,
        reference_pixel: tuple[float, float],
        selected_pixel: tuple[float, float],
    ) -> tuple[float, float]:
        """Translate the selected image point exactly onto the reference."""
        shift = (
            float(reference_pixel[1] - selected_pixel[1]),
            float(reference_pixel[0] - selected_pixel[0]),
        )
        if self.processing.manual_subpixel_enabled():
            return shift

        def nearest_pixel(value: float) -> float:
            return float(
                np.copysign(np.floor(abs(value) + 0.5), value)
            )

        return tuple(nearest_pixel(value) for value in shift)

    @staticmethod
    def _point_inside_stack(
        stack: ImageStack,
        point: tuple[float, float],
    ) -> bool:
        x, y = (float(value) for value in point)
        return (
            float(np.min(stack.x_coords))
            <= x
            <= float(np.max(stack.x_coords))
            and float(np.min(stack.y_coords))
            <= y
            <= float(np.max(stack.y_coords))
        )

    def _current_alignment_method(self) -> str:
        if self.processing.radio_registration.isChecked():
            return ALIGNMENT_METHOD_ECC
        if self.processing.radio_feature_registration.isChecked():
            return ALIGNMENT_METHOD_FEATURE
        if self.processing.radio_correlation.isChecked():
            return ALIGNMENT_METHOD_CORRELATION
        return ALIGNMENT_METHOD_PHASE

    def _current_alignment_reference_mode(self) -> str:
        if self.processing.chk_cumulative_alignment.isChecked():
            return ALIGNMENT_REFERENCE_CUMULATIVE
        return ALIGNMENT_REFERENCE_GLOBAL

    @staticmethod
    def _saved_drift_metadata(
        item: ExperimentItem | None,
    ) -> dict | None:
        if item is None or item.stack is None:
            return None
        return saved_drift_in(item.stack.data_array.attrs, item.stack.data.shape)

    def _add_to_saved_drift(
        self, item: ExperimentItem, result: ImageStack, *correction, applied=None, stays: int | None = None
    ) -> str:
        """The images of ``item`` were moved by hand or as others were, to
        ``result``: the ``correction`` (shifts, matrices, models, details) goes
        after its saved ones, with Save drift metadata ticked (``applied``: see
        :func:`store_saved_drift`). ``stays``: a chunk that was not moved.
        Returns what to say where none are saved."""
        moved = None
        if item.is_4d:
            moved = set(range(item.full_stack.n_chunks) if item.all_chunks else [item.current_chunk]) - {stays}
        attrs = dict(result.data_array.attrs)
        wanted = self.processing.chk_save_drift_metadata.isChecked()
        saved = add_to_saved_drift(attrs, result.data.shape[-3:], *correction, applied=applied, moved=moved, wanted=wanted)
        result.data_array.attrs = attrs
        return "" if saved or not wanted else f" {NOT_SAVED}."

    @staticmethod
    def _chunk_with_saved_drift(item: ExperimentItem) -> int | None:
        return chunk_with_saved_drift(item.full_stack.data_array.attrs)

    def _selected_saved_drift_source(self) -> ExperimentItem | None:
        current = self.experiment.get(
            self.workspace.selected_item_id() or ""
        )
        if self._saved_drift_metadata(current) is not None:
            return current
        selected_ids = self.workspace.selected_item_ids()
        candidates = [
            item
            for item_id in selected_ids
            if (item := self.experiment.get(item_id)) is not None
            and self._saved_drift_metadata(item) is not None
        ]
        return candidates[0] if len(candidates) == 1 else None

    def _update_saved_drift_selection(self, *_args) -> None:
        self.processing.set_saved_drift_available(
            self._selected_saved_drift_source() is not None
        )

    def apply_selected_saved_drift(self) -> None:
        source = self._selected_saved_drift_source()
        if source is None:
            QMessageBox.information(
                self,
                "Saved drift corrections required",
                "Select exactly one dataset containing saved drift "
                "corrections in the Data Browser.",
            )
            self._update_saved_drift_selection()
            return
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        target, display = context
        assert target.stack is not None
        # The button lights up after every run, for the stack just corrected:
        # pressed, it moved the layers as far again. A chunk of 4D data can
        # take another one's; the one they were made on has them.
        done = None
        if source.item_id == target.item_id and target.is_4d:
            done = self._chunk_with_saved_drift(target)
            if done == target.current_chunk and not target.all_chunks:
                self.notify(
                    f"Chunk {done} of {target.name} has these corrections already: "
                    "show the chunk to correct."
                )
                return
        elif source.item_id == target.item_id:
            self.notify(
                f"{target.name} has these corrections already: bring the stack to correct "
                f"to the front, and select {source.name} in the Data Browser."
            )
            return
        # Those of a chunk corrected twice hold both: a chunk that took the
        # first one already gets it again, which is said.
        again = "" if done is None else moved_before_text(
            target.full_stack.data_array.attrs,
            [
                chunk
                for chunk in (range(target.full_stack.n_chunks) if target.all_chunks else [target.current_chunk])
                if chunk != done
            ],
        )
        metadata = self._saved_drift_metadata(source)
        assert metadata is not None
        try:
            transforms = np.asarray(
                metadata["transforms"],
                dtype=np.float32,
            )
            shifts = np.asarray(
                metadata.get("shifts_yx", []),
                dtype=np.float64,
            )
            models = list(metadata.get("models", []))
            transforms = repaired_saved_drift_transforms(
                metadata, transforms, shifts, models
            )
        except (KeyError, TypeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Invalid saved drift corrections",
                str(exc),
            )
            return
        expected_shape = tuple(metadata.get("source_shape", ()))
        actual_shape = tuple(int(value) for value in target.stack.data.shape)
        if (
            transforms.shape != (target.stack.n_images, 3, 3)
            or (
                expected_shape
                and (
                    len(expected_shape) != 3
                    or tuple(expected_shape) != actual_shape
                )
            )
        ):
            QMessageBox.warning(
                self,
                "Incompatible saved drift corrections",
                "The selected corrections require the same number of layers "
                "and image dimensions as the active target.",
            )
            return
        whole_pixels = self.processing.whole_pixels_enabled()
        ranks = saved_drift_ranks(metadata, transforms, models)
        angles = self._moved_angles_note(target.full_stack)
        order = 0 if angles else Preferences.load(self.settings).interpolation_order
        measured = transforms
        shifts, transforms = corrections_to_apply(metadata, measured, shifts, ranks, order, whole_pixels or bool(angles))
        # Whole pixels: each saved shift rounded, values copied (order 0);
        # corrections that turn, scale or skew a layer cannot be applied so.
        if whole_pixels:
            try:
                whole_shifts = whole_pixel_shifts_from_transforms(transforms)
            except ValueError as exc:
                QMessageBox.warning(self, "Apply saved drift corrections", str(exc))
                return

        measured_on = source.stack

        def corrected(stack: ImageStack) -> ImageStack:
            if done is not None and stack.chunk_info is not None and stack.chunk_info.index == done:
                return stack.copy(deep=True)  # All chunks: it has them
            return moved_as_saved(
                stack, transforms, ranks, measured_on=measured_on, whole_shifts=whole_shifts if whole_pixels else None,
                interpolation_order=order, angles=bool(angles),
            )

        try:
            result = self._per_chunk(target, corrected, in_place=True)
        except ValueError as exc:  # a cancelled All chunks run
            self.notify(str(exc))
            return
        if not self._ensure_processing_backup(target, display):
            return
        if whole_pixels:
            applied_shifts = whole_shifts
            applied_transforms = np.stack(
                [translation_transform_from_shift(shift) for shift in whole_shifts]
            )
        else:
            applied_shifts = shifts
            applied_transforms = transforms
        applied_models = [WARP_MODEL_TRANSLATION] * len(applied_transforms) if whole_pixels else models
        turned = turned_axes(result, measured_on)
        own_shifts, own_transforms = corrections_in_own_rows(result, measured_on, applied_transforms)
        own = corrections_in_own_rows(result, measured_on, applied_transforms if whole_pixels else measured)
        moved_by = None if whole_pixels else applied_in_own_rows(
            result, measured_on, applied_transforms, ranks, order, bool(angles)
        )
        if turned:  # in the rows and columns of the stack that was moved
            applied_shifts, applied_transforms = own_shifts, own_transforms
        # Its own saved corrections from now on, after those it had.
        not_saved = self._add_to_saved_drift(
            target,
            result,
            *own,
            applied_models,
            {"method": "shift" if whole_pixels else str(metadata.get("method", ""))},
            applied=moved_by,
            stays=done,
        )
        self._record_image_operation(
            result,
            target,
            "apply_saved_drift_corrections",
            function_name=(
                "apply_shift" if whole_pixels or max(ranks, default=0) < 2
                else "apply_warp"
            ),
            # A warp is linear, whatever Preferences say.
            interpolation_order=(
                0 if whole_pixels or angles else 1 if max(ranks, default=0) == 2 else order
            ),
            correction_source=operand_metadata(
                source,
                data_browser_path=self.experiment.item_path(
                    source.item_id
                ),
            ),
            saved_method=str(metadata.get("method", "")),
            shifts_yx=np.asarray(applied_shifts).tolist(),
            transforms=np.asarray(applied_transforms).tolist(),
            transform_models=applied_models,
            whole_pixels=whole_pixels,
            **({"chunk_left_as_it_was": done} if done is not None and result.is_4d else {}),
        )
        self._replace_active_processed_stack(target, display, result)
        opposite = measured_on is not None and measured_on.scanned_opposite_to(result)
        chunks = "" if not result.is_4d else "every chunk of " if done is None else "the other chunks of "
        self.notify(
            f"Applied saved drift corrections from {source.name} to {chunks}{target.name}{angles}."
            + (" Their z values run opposite ways: layers were paired by number." if opposite else "")
            + (f" {turned_axes_text(turned, source.name)}" if turned else "")
            + (f" {other}" if (other := other_pixels_text(measured_on, target.stack.data.shape, source.name)) else "")
            + (f" {uneven}." if (uneven := uneven_text(result, applied_shifts)) else "")
            + not_saved
            + (f" {again}" if again else "")
        )

    def run_alignment(self, auto_roi: bool = False) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        self._save_alignment_settings()
        if self._alignment_running:
            QMessageBox.information(
                self,
                "Alignment running",
                "An alignment job is already running.",
            )
            return
        if self.processing.chk_alignment_roi.isChecked() and not context[1].viewer.has_roi():
            QMessageBox.warning(
                self, "Drift correction",
                "Use ROI is ticked, but the image shows no rectangular ROI: draw one, or untick Use ROI.",
            )
            return
        # From here on: events are handled while it starts, and a second
        # click on Auto drift started another run inside the first.
        self._alignment_running = True
        started, bar = False, self.processing.progress_align
        value, text = bar.value(), bar.format()
        try:
            started = self._start_alignment(*context, auto_roi=auto_roi)
        finally:
            if not started and self._alignment_running:
                self._cleanup_alignment_thread()
                self._end_alignment()
                bar.setValue(value)  # it said "Aligning..." with the flag
                bar.setFormat(text)

    def _start_alignment(self, item, display, *, auto_roi: bool) -> bool:
        """Start drift correction of ``item``, shown in ``display``; False
        when it does not start (a message said why)."""
        if not auto_roi and self.processing.chk_alignment_roi.isChecked():
            _x, _y, width, height = item.stack.physical_roi_to_pixel(display.viewer.get_roi_bounds())
            if width == 0 or height == 0:
                # The whole image was used instead, without saying so.
                QMessageBox.warning(self, "Drift correction", "The ROI does not overlap the image.")
                return False
            if width == 1 or height == 1:  # as in normalize_alignment_roi
                QMessageBox.warning(
                    self, "Drift correction",
                    f"The ROI covers only one {'column' if width == 1 else 'row'} of pixels of the image: "
                    "draw a larger one.",
                )
                return False
        manual_state = self._manual_drift_state(item.item_id)
        if manual_state["enabled"]:
            self.set_manual_drift_enabled(False)
        requested_workers = int(self.processing.spin_workers.value())
        try:
            num_workers = self._bounded_alignment_workers(
                item,
                requested_workers,
            )
        except MemoryError as exc:
            QMessageBox.critical(
                self,
                "Not enough memory for drift correction",
                str(exc),
            )
            return False
        reference_index = max(
            0,
            min(
                int(self.processing.spin_reference.value()),
                item.stack.n_images - 1,
            ),
        )
        roi = None
        auto_rois = None
        auto_roi_details = None
        alignment_method = self._current_alignment_method()
        self._alignment_method_note = ""
        if auto_roi:
            auto_roi_count = int(self.processing.spin_auto_roi_count.value())
            self.statusBar().showMessage(
                f"Searching automatic drift ROIs for {item.name}..."
            )
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            try:
                auto_rois, auto_roi_details = self._search_alignment_rois(
                    # Complex data: their magnitude, as the drift itself.
                    np.abs(item.stack.data)
                    if np.iscomplexobj(item.stack.data)
                    else item.stack.data,
                    reference_index=reference_index,
                    roi_count=auto_roi_count,
                )
            except _SearchCancelled:
                self.statusBar().showMessage(f"Drift correction of {item.name} cancelled.")
                return False
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Automatic drift ROIs not found",
                    str(exc),
                )
                return False
            if self.experiment.get(item.item_id) is None:  # a notebook removed it
                self.statusBar().showMessage(f"{item.name} was removed: no drift correction.")
                return False
            roi = auto_rois[0]
            physical_roi = item.stack.pixel_roi_to_physical(roi)
            display.viewer.set_roi(*physical_roi)
            display.viewer.show_roi(True)
            if alignment_method not in (
                ALIGNMENT_METHOD_CORRELATION,
                ALIGNMENT_METHOD_PHASE,
            ):
                chosen = self._alignment_method_buttons()[alignment_method].text()
                self._alignment_method_note = (
                    f" Auto drift only shifts the layers: Correlation is used, not {chosen}."
                )
                alignment_method = ALIGNMENT_METHOD_CORRELATION
        backup = self.experiment.backup_for(item.item_id)
        self._alignment_made_backup = None
        if backup is None:
            try:
                backup = self._create_backup(item.item_id)
                # Taken away again when the user declines the result.
                self._alignment_made_backup = backup.item_id
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Cannot create drift backup",
                    str(exc),
                )
                return False
            self._refresh_browser(select_id=item.item_id)
        self.processing.set_active_target(
            item,
            display.current_index,
            backup_available=True,
            roi_available=display.viewer.has_roi(),
        )
        self.processing.spin_reference.setValue(reference_index)
        if auto_roi:
            with signals_blocked(self.processing.chk_alignment_roi):
                self.processing.chk_alignment_roi.setChecked(True)
            with signals_blocked(self.processing.chk_profile_roi):
                self.processing.chk_profile_roi.setChecked(True)
            with signals_blocked(self.processing.chk_operations_roi):
                self.processing.chk_operations_roi.setChecked(True)
        elif self.processing.chk_alignment_roi.isChecked():
            display.show_roi(True)
            with signals_blocked(self.processing.chk_profile_roi):
                self.processing.chk_profile_roi.setChecked(True)
            with signals_blocked(self.processing.chk_operations_roi):
                self.processing.chk_operations_roi.setChecked(True)
            roi = item.stack.physical_roi_to_pixel(
                display.viewer.get_roi_bounds()
            )
        roi = normalize_alignment_roi(roi, item.stack.data.shape[1:])

        # Whole pixels: shifts only (rotation, scale and skew need
        # interpolation), rounded, and values copied (order 0).
        whole_pixels = self.processing.whole_pixels_enabled()
        allow_rotation = self.processing.chk_allow_rotation.isChecked() and not whole_pixels
        allow_scale = self.processing.chk_allow_scale.isChecked() and not whole_pixels
        allow_skew = self.processing.chk_allow_skew.isChecked() and not whole_pixels
        angles = self._moved_angles_note(item.full_stack)
        if angles:
            kind, one = ("angles", "angle") if angles_wrap(item.full_stack) else ("numbers", "number")
            self._alignment_method_note += f" A map of {kind}: each pixel gets its nearest pixel's {one}."
        interpolation_order = (
            0 if whole_pixels or angles
            # Registrations warp, which is always linear.
            else 1 if alignment_method in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE)
            else Preferences.load(self.settings).interpolation_order
        )
        self._alignment_target_id = item.item_id
        self._alignment_folder_id = self.experiment.current_folder_id
        self._alignment_operation_details = {
            "method": alignment_method,
            "source_shape": [int(size) for size in item.full_stack.data.shape],
            "reference_mode": self._current_alignment_reference_mode(),
            "reference_index": reference_index,
            "roi_pixel": roi,
            "rois_pixel": (
                None
                if auto_rois is None
                else [[int(value) for value in roi_i] for roi_i in auto_rois]
            ),
            "auto_roi": bool(auto_roi),
            "auto_roi_count": int(
                self.processing.spin_auto_roi_count.value()
            ),
            "auto_roi_details": auto_roi_details,
            "upsample_factor": int(self.processing.spin_upsample.value()),
            "allow_rotation": allow_rotation,
            "allow_scale": allow_scale,
            "allow_skew": allow_skew,
            "num_workers": num_workers,
            "requested_workers": requested_workers,
            "interpolation_order": interpolation_order,
            "whole_pixels": whole_pixels,
        }
        self.processing.set_alignment_running(True)
        # The result is only applied if the dataset is still this exact stack.
        self._alignment_source_stack = item.stack
        # 4D data: the chunk being corrected, or (All chunks) every chunk in
        # turn, the shown one first.
        self._alignment_source_full = item.full_stack if item.is_4d else None
        self._alignment_source_chunk = item.current_chunk
        worker_options = dict(
            reference_index=reference_index,
            roi=roi,
            method=alignment_method,
            upsample_factor=int(self.processing.spin_upsample.value()),
            rois=auto_rois,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            num_workers=num_workers,
            interpolation_order=Preferences.load(self.settings).interpolation_order,
            reference_mode=self._current_alignment_reference_mode(),
            whole_pixels=whole_pixels,
            nearest_pixels=bool(angles),
        )
        if item.is_4d and item.all_chunks:
            current = item.current_chunk
            self._alignment_chunk_run = {
                "order": [current] + [
                    index
                    for index in range(item.full_stack.n_chunks)
                    if index != current
                ],
                "results": {},
                "options": worker_options,
            }
            self._alignment_operation_details["chunks"] = "all"
        else:
            self._alignment_chunk_run = None
            if item.is_4d:
                self._alignment_operation_details["chunks"] = [item.current_chunk]
        self._start_alignment_worker(item.stack.data, worker_options)
        self.task_center.update_task(
            "alignment",
            f"Drift correction: {item.name}",
            0,
            max(1, item.stack.n_images - 1),
        )
        worker_note = (
            f" using {num_workers} workers"
            if num_workers != requested_workers
            else ""
        )
        self.statusBar().showMessage(
            f"Drift correction started for {item.name}{worker_note}."
            f"{self._alignment_method_note}"
        )
        return True

    def _search_alignment_rois(self, data, **options) -> tuple[list, dict]:
        """:func:`suggest_alignment_rois` in a worker thread, behind a
        progress dialog with Cancel: athina stood still during it, 7 s for
        images of 1024 x 1024 and 26 s for 2048 x 2048."""
        dialog = WorkProgressDialog("Searching automatic drift ROIs…", 100, self)
        dialog.setWindowTitle("Drift correction")
        self._chunk_runs += 1  # autosave and closing athina wait, as for All chunks
        try:
            return run_with_progress(
                lambda progress: suggest_alignment_rois(
                    data,
                    progress_callback=lambda done, total: progress(100 * done // total, 100),
                    **options,
                ),
                dialog,
                lambda _done, _total: _SearchCancelled(),
            )
        finally:
            self._chunk_runs -= 1
            dialog.finish()

    def _start_alignment_worker(self, data, options: dict) -> None:
        self._alignment_worker = AlignmentWorker(stack=data, **options)
        self._alignment_thread = create_alignment_thread(
            self._alignment_worker
        )
        self._alignment_worker.progress.connect(self._on_alignment_progress)
        self._alignment_worker.finished.connect(self._on_alignment_finished)
        self._alignment_worker.failed.connect(self._on_alignment_failed)
        self._alignment_worker.finished.connect(self._cleanup_alignment_thread)
        self._alignment_worker.failed.connect(self._cleanup_alignment_thread)
        self._alignment_thread.finished.connect(
            self._alignment_thread.deleteLater
        )
        self._alignment_thread.start()

    def _start_next_alignment_chunk(self) -> None:
        """All chunks: correct the next chunk, unless the data changed."""
        run = self._alignment_chunk_run
        source_full = self._alignment_source_full
        item = self.experiment.get(self._alignment_chunk_item_id or "")
        if run is None or source_full is None:
            return
        if item is None or item.full_stack is not source_full:
            self._alignment_chunk_run = None
            self._on_alignment_failed(
                "The dataset was changed or removed while its chunks were "
                "being drift corrected; it was left as it is."
            )
            return
        index = run["order"][len(run["results"])]
        self._alignment_target_id = item.item_id
        options = run["options"]
        if options["rois"] is not None:
            # Auto drift: in regions of its own. Those of the chunk shown may
            # hold no feature here.
            options = {**options, "search_regions": int(self._alignment_operation_details["auto_roi_count"])}
        try:
            self._start_alignment_worker(source_full.chunk(index).data, options)
        except Exception as exc:  # no memory, a file read on demand gone
            logger.exception("Drift correction of the next chunk did not start")
            self._on_alignment_failed(str(exc) or type(exc).__name__)

    def _bounded_alignment_workers(
        self,
        item: ExperimentItem,
        requested_workers: int,
    ) -> int:
        assert item.stack is not None
        requested = max(1, int(requested_workers))
        total_memory = self._total_physical_memory_bytes()
        if total_memory is None:
            return min(requested, item.stack.n_images)

        current_bytes = self._experiment_image_storage_bytes()
        output_bytes = int(item.stack.data.nbytes)
        if item.is_4d:
            # The corrected chunk goes back into the whole dataset, which is
            # then held in memory: every corrected chunk (All chunks), or the
            # copy of all chunks that replacing one chunk makes. Data read on
            # demand are not in current_bytes, so this is the real cost.
            output_bytes += int(np.asarray(item.full_stack.data).nbytes)
        frame_bytes = int(item.stack.data[0].nbytes)
        memory_budget = int(total_memory * Preferences.load(self.settings).memory_percent / 100)
        base_peak = current_bytes + output_bytes
        per_worker = max(1, 3 * frame_bytes)
        available_for_workers = memory_budget - base_peak
        if available_for_workers < per_worker:
            raise MemoryError(
                "The selected stack is too large for an in-memory correction "
                "with the current experiment contents.\n\n"
                f"Experiment image buffers: "
                f"{self._format_memory_size(current_bytes)}\n"
                f"Required alignment output: "
                f"{self._format_memory_size(output_bytes)}\n"
                f"Conservative RAM budget: "
                f"{self._format_memory_size(memory_budget)}\n\n"
                "The ROI reduces registration work, but the corrected result "
                "still contains every full-size image. Close other datasets, "
                "save and reopen a smaller experiment, or bin/crop the stack."
            )
        memory_workers = max(1, available_for_workers // per_worker)
        return min(
            requested,
            int(memory_workers),
            max(1, item.stack.n_images - 1),
        )

    def _experiment_image_storage_bytes(self) -> int:
        seen: set[tuple[int, int]] = set()
        total = 0
        for item in self.experiment.items():
            for stack in (item.full_stack, item.original_stack):
                if stack is None:
                    continue
                array = np.asarray(stack.data)
                if ondemand.is_on_demand(stack.data):
                    continue  # in a file, read on demand: not in memory
                root = array
                while isinstance(root.base, np.ndarray):
                    root = root.base
                key = (
                    int(root.__array_interface__["data"][0]),
                    int(root.nbytes),
                )
                if key in seen:
                    continue
                seen.add(key)
                total += int(root.nbytes)
        return total

    @staticmethod
    def _total_physical_memory_bytes() -> int | None:
        return physical_memory()

    @staticmethod
    def _format_memory_size(size: int) -> str:
        return f"{int(size) / (1024 ** 3):.2f} GiB"

    def _on_alignment_progress(self, done: int, total: int) -> None:
        percent = int(round(100 * done / total)) if total else 0
        self.processing.progress_align.setValue(percent)
        item = self.experiment.get(self._alignment_target_id or "")
        run = self._alignment_chunk_run
        chunk_text = (
            f" (chunk {len(run['results']) + 1} of {len(run['order'])})"
            if run is not None
            else ""
        )
        self.task_center.update_task(
            "alignment",
            (
                f"Drift correction: {item.name}{chunk_text}"
                if item is not None
                else f"Drift correction{chunk_text}"
            ),
            done,
            total,
        )
        self.statusBar().show_here(f"Drift correction{chunk_text}: {done}/{total}")

    @keys_wait()
    def _on_alignment_finished(
        self,
        aligned_data,
        shifts,
        transforms,
        transform_models,
    ) -> None:
        run = getattr(self, "_alignment_chunk_run", None)
        if run is not None:
            try:
                self._keep_aligned_chunk(
                    run, aligned_data, shifts, transforms, transform_models, getattr(self, "_alignment_worker", None)
                )
            except Exception as exc:  # no memory for the result of all chunks
                logger.exception("Keeping a drift-corrected chunk failed")
                self._on_alignment_failed(str(exc) or type(exc).__name__)
                return
            del aligned_data
            if len(run["results"]) < len(run["order"]):
                # The clean-up of this worker's thread starts the next one. (A
                # timer could come before it: the thread was thrown away while
                # it ran, and Qt ended athina.)
                self._alignment_chunk_item_id = self._alignment_target_id
                done = len(run["results"])
                self.statusBar().show_here(f"Drift correction: chunk {done + 1} of {len(run['order'])}")
                self._alignment_chunk_waits = True
                return
            self._alignment_chunk_run = None
            order = sorted(run["results"])
            aligned_data = run["aligned"]
            self._alignment_operation_details["chunk_shifts_yx"] = [
                run["results"][i][0].tolist() for i in order
            ]
            details = self._alignment_operation_details
            if run.get("regions") and details.get("rois_pixel") is not None:
                shown = details["rois_pixel"], details["auto_roi_details"]
                details["chunk_regions"] = [
                    {"rois_pixel": [[int(value) for value in one] for one in rois], "auto_roi_details": found}
                    for rois, found in (run["regions"].get(i, shown) for i in order)
                ]
            shifts = np.stack([run["results"][i][0] for i in order])
            transforms = np.stack([run["results"][i][1] for i in order])
            transform_models = [run["results"][i][2] for i in order]
            details["chunk_models"] = [[str(model) for model in models] for models in transform_models]
        self._use_alignment_result(self._alignment_target_id, aligned_data, shifts, transforms, transform_models)

    @keys_wait()
    def _use_alignment_result(self, target_id: str | None, aligned_data, shifts, transforms, transform_models) -> None:
        """Put the corrected images into the dataset, once no line of the
        console and no macro is at work: one that has read the dataset takes
        what is new in it for a change of its own at its end, and wrote the
        raw images back."""
        console = self.python_console_window
        if console is not None and console.busy:
            QTimer.singleShot(50, lambda: self._use_alignment_result(
                target_id, aligned_data, shifts, transforms, transform_models
            ))
            return
        # The question below runs its own event loop, in which the thread's
        # queued clean-up forgets the dataset (Apply then applied nothing).
        try:
            if not self._accept_alignment_shifts(shifts, np.shape(aligned_data)[-2:]):
                self._decline_alignment_result(target_id)
                return
            self._alignment_target_id = target_id
            self._apply_alignment_result(
                aligned_data,
                shifts,
                transforms,
                transform_models,
            )
        except Exception:
            logger.exception("Applying the drift correction result failed")
            self.processing.progress_align.setFormat("Failed")
            self.task_center.update_task("alignment", "Drift correction", 0, 1, state="failed")
            QMessageBox.critical(
                self,
                "Drift correction",
                "The drift correction result could not be applied. "
                "The dataset was left unchanged.",
            )
        finally:
            if self._alignment_thread is None:
                # The clean-up ran meanwhile (in the question's event loop):
                # the dataset was held only for this result.
                self._alignment_target_id = None
            self._end_alignment()

    @staticmethod
    def _keep_aligned_chunk(run: dict, aligned_data, shifts, transforms, models, worker=None) -> None:
        """The chunk just corrected, for the result of all chunks."""
        index = run["order"][len(run["results"])]
        if getattr(worker, "region_details", None) is not None:  # searched in it
            run.setdefault("regions", {})[index] = worker.rois, worker.region_details
        values = np.asarray(aligned_data)
        if "aligned" not in run:
            # One 4D result, filled chunk by chunk (no second copy).
            run["aligned"] = np.empty(
                (len(run["order"]), *values.shape), dtype=values.dtype
            )
        run["aligned"][index] = values
        run["results"][index] = (np.asarray(shifts), np.asarray(transforms), list(models))

    def _end_alignment(self) -> None:
        """No drift correction runs any more, however it ended: left on,
        athina could not be quit."""
        self._alignment_chunk_run = None
        self._alignment_source_stack = None
        self._alignment_source_full = None
        self._alignment_running = False
        self._sync_processing_target()
        self.processing.set_alignment_running(False)

    def _drop_alignment_backup(self, target_id: str | None) -> None:
        """No result: the dataset as it was, without the backup this run made."""
        made = getattr(self, "_alignment_made_backup", None)
        self._alignment_made_backup = None
        backup = self.experiment.backup_for(target_id) if target_id else None
        item = self.experiment.get(target_id or "")
        # Changed meanwhile (the console, a menu): the backup now also
        # serves that change, and stays.
        source_full = getattr(self, "_alignment_source_full", None)
        unchanged = item is not None and (
            item.full_stack is source_full
            if source_full is not None
            else item.stack is getattr(self, "_alignment_source_stack", None)
        )
        if made is not None and unchanged and backup is not None and backup.item_id == made:
            self.experiment.remove(made)
            self._mark_experiment_dirty("drift_correction")
            self._refresh_browser(select_id=target_id)

    def _decline_alignment_result(self, target_id: str | None) -> None:
        """Cancel in the question: the dataset as it was, and the task marked
        as cancelled."""
        self._drop_alignment_backup(target_id)
        item = self.experiment.get(target_id or "")
        self.task_center.update_task(
            "alignment",
            f"Drift correction: {item.name}" if item is not None else "Drift correction",
            0,
            1,
            state="cancelled",
        )
        self.statusBar().showMessage("Drift correction not applied: the dataset is as it was.")
        self.processing.progress_align.setValue(0)
        self.processing.progress_align.setFormat("Cancelled")

    def _accept_alignment_shifts(self, shifts, image_shape) -> bool:
        """Whether to apply a drift correction: yes, unless some layer would
        move by more than a tenth of the image, which drift hardly ever does
        (images too different to compare give a false peak: on XMLD images
        of other light angles shifts of 200 to 550 px came back). Then the
        user is asked; Cancel is the default."""
        suspect = implausible_shifts(shifts, image_shape)
        if not suspect:
            return True
        sizes = [size for _label, size in suspect]
        labels = [label for label, _size in suspect]
        shown = ", ".join(labels[:8]) + (", …" if len(labels) > 8 else "")
        span = (
            f"{min(sizes):.0f} px" if round(min(sizes)) == round(max(sizes))
            else f"{min(sizes):.0f} to {max(sizes):.0f} px"
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Drift correction")
        box.setText(
            f"Some shifts look wrong: {'layer' if len(labels) == 1 else 'layers'} "
            f"{shown} would move by {span} (more than {implausible_limit_text(image_shape)})."
        )
        box.setInformativeText(
            "The images may differ too much to compare (another contrast, a "
            "weak feature). Draw a region on a feature that all layers share, "
            "or use another method.\n\nApply the correction anyway?"
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Apply
        )
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        try:
            return box.exec() == QMessageBox.StandardButton.Apply
        finally:
            box.deleteLater()

    def _apply_alignment_result(
        self,
        aligned_data,
        shifts,
        transforms,
        transform_models,
    ) -> None:
        item_id = self._alignment_target_id
        item = self.experiment.get(item_id or "")
        source = getattr(self, "_alignment_source_stack", None)
        source_full = getattr(self, "_alignment_source_full", None)
        all_chunks = np.ndim(aligned_data) == 4
        if item is not None and source_full is not None:
            # 4D data: moving to another chunk meanwhile is no change.
            changed_meanwhile = item.full_stack is not source_full
            if all_chunks:
                source = source_full
        else:
            changed_meanwhile = (
                item is not None
                and source is not None
                and item.stack is not source
            )
        if changed_meanwhile or all_chunks:
            # The dataset was edited while drift ran: keep the edit and
            # store the drift result separately instead of overwriting it.
            # (Every chunk corrected: the 4D data it came from.)
            base_stack = source
        else:
            base_stack = item.stack if item is not None else None
        if item is not None and base_stack is not None:
            attrs = dict(base_stack.data_array.attrs)
            if all_chunks:
                # One correction per chunk: kept per chunk, not as a saved
                # drift that could be applied to another 3D stack.
                for key in DRIFT_KEYS:
                    attrs.pop(key, None)
                if self.processing.chk_save_drift_metadata.isChecked():
                    attrs["alignment_shifts"] = np.asarray(shifts)
                    attrs["alignment_models"] = [list(models) for models in transform_models]
            else:
                details = self._alignment_operation_details
                chunk = None if source_full is None else int(self._alignment_source_chunk)
                if chunk is not None and changed_meanwhile:  # kept as a stack of its own
                    attrs, chunk = dict(without_drift_of_others(attrs, chunk)), None
                wanted = self.processing.chk_save_drift_metadata.isChecked()
                by_nearest = details.get("interpolation_order") == 0
                if not store_saved_drift(
                    attrs,
                    base_stack.data.shape,
                    shifts,
                    transforms,
                    list(transform_models),
                    {
                        "method": str(details.get("method", "")),
                        "reference_mode": str(details.get("reference_mode", "")),
                        "reference_index": int(details.get("reference_index", 0)),
                    },
                    applied=nearest_pixel_corrections(shifts, transforms)[1] if by_nearest else None,
                    chunk=chunk,
                    wanted=wanted,
                ) and wanted:
                    self._alignment_method_note += f" {NOT_SAVED}."
                auto_roi_details = details.get("auto_roi_details")
                if (
                    auto_roi_details is not None
                    and SAVED_DRIFT_CORRECTIONS_METADATA_KEY in attrs
                ):
                    attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY][
                        "auto_roi"
                    ] = dict(auto_roi_details)
            if uneven := uneven_text(base_stack, shifts):
                self._alignment_method_note += f" {uneven}."
            aligned_da = xr.DataArray(
                np.asarray(aligned_data),
                dims=base_stack.data_array.dims,
                coords=base_stack.data_array.coords,
                attrs=attrs,
                name=base_stack.data_array.name,
            )
            aligned_stack = ImageStack.from_xarray(
                aligned_da,
                name=item.name,
                source_path=base_stack.source_path,
            )
            unaligned = layers_where(
                list(transform_models), lambda model: not drift_measured(model)
            )
            by_phase = layers_where(list(transform_models), drift_by_phase_correlation)
            uncertain = layers_where(list(transform_models), drift_uncertain)
            self._record_image_operation(
                aligned_stack,
                item,
                "drift_correction",
                function_name="align_stack_to_reference",
                unaligned_layers=unaligned,
                **({"layers_by_phase_correlation": by_phase} if by_phase else {}),
                **({"uncertain_layers": uncertain} if uncertain else {}),
                # What this run did: alignment_shifts and the saved
                # corrections hold all runs together.
                **(
                    {}
                    if "chunk_shifts_yx" in self._alignment_operation_details
                    else {
                        "shifts_yx": np.asarray(shifts, dtype=np.float64).tolist(),
                        "models": [str(model) for model in transform_models],
                    }
                ),
                **self._alignment_operation_details,
            )
            if changed_meanwhile:
                saved = self._save_derived_image(
                    aligned_stack,
                    name=f"{item.name}_drift",
                    kind="processed",
                    parent_id=self._folder_of_start(self._alignment_folder_id),
                )
                self._mark_experiment_dirty("drift_correction")
                QMessageBox.information(
                    self,
                    "Drift correction",
                    f"{item.name} was changed while drift correction was "
                    f"running, so it was left as it is. The drift-corrected "
                    f"result was saved as {saved.name}.",
                )
                self._finish_alignment_feedback(unaligned, by_phase, uncertain)
                return
            if source_full is not None and not aligned_stack.is_4d:
                # Back into the chunk it came from, whichever is shown now.
                item = self.experiment.update_stack(
                    item.item_id,
                    source_full.with_chunk(
                        self._alignment_source_chunk, aligned_stack
                    ),
                    update_name=False,
                    whole=True,
                )
            else:
                item = self.experiment.update_stack(
                    item.item_id,
                    aligned_stack,
                    update_name=False,
                    whole=aligned_stack.is_4d,
                )
            item.kind = "processed"
            self._mark_experiment_dirty("drift_correction")
            self._show_stack_in_windows(item)
            _item, display = self._target_for_id(item.item_id)
            self._refresh_browser(select_id=item.item_id)
            self._update_saved_drift_selection()
            if self.active_window_id == item.item_id and display is not None:
                self.processing.set_active_target(
                    item,
                    display.current_index,
                    backup_available=(
                        self.experiment.backup_for(item.item_id) is not None
                    ),
                )
            self._finish_alignment_feedback(unaligned, by_phase, uncertain)
            return
        self._finish_alignment_feedback([], [])

    def _finish_alignment_feedback(self, unaligned: list, by_phase: list, uncertain: list = ()) -> None:
        """Say that drift correction is done, and of which layers
        (:func:`layers_where`) it was not done as asked, or may be wrong."""
        self.processing.progress_align.setValue(100)
        self.processing.progress_align.setFormat("Done")
        self.task_center.update_task(
            "alignment",
            "Drift correction",
            1,
            1,
            state="finished",
        )
        # Again at the end: the progress wrote over it at once.
        method_note = getattr(self, "_alignment_method_note", "")
        notes = []
        if unaligned:
            count, names = layers_text(unaligned)
            cumulative = (
                self._alignment_operation_details.get("reference_mode")
                == ALIGNMENT_REFERENCE_CUMULATIVE
            )
            notes.append(
                f"{count} layer(s) could not be aligned and were "
                f"{'moved like their neighbour' if cumulative else 'left unshifted'}: {names}"
            )
        if by_phase:
            count, names = layers_text(by_phase)
            notes.append(
                f"{count} layer(s) could not be registered and were only "
                f"shifted, by phase correlation: {names}"
            )
        if uncertain:
            count, names = layers_text(uncertain)
            notes.append(f"the shift of {count} layer(s) is uncertain, it may be wrong by a pixel or more: {names}")
        if notes:
            self.notify(
                f"Drift correction finished, but {'; '.join(notes)}.{method_note}",
                timeout_ms=12000,
            )
            return
        self.notify(f"Drift correction finished.{method_note}")

    @keys_wait()
    def _on_alignment_failed(self, message: str) -> None:
        self._drop_alignment_backup(self._alignment_target_id)
        self._end_alignment()
        self.processing.progress_align.setValue(0)
        self.processing.progress_align.setFormat("Failed")
        self.task_center.update_task(
            "alignment",
            "Drift correction",
            0,
            1,
            state="failed",
        )
        self.statusBar().showMessage("Drift correction failed.")  # (it went on saying "started")
        QMessageBox.critical(self, "Alignment error", message)

    def _cleanup_alignment_thread(self, *_) -> None:
        if self._alignment_thread is not None:
            self._alignment_thread.quit()
            self._alignment_thread.wait()
            self._alignment_thread = None
        self._alignment_worker = None
        self._alignment_target_id = None
        if self._alignment_chunk_waits:
            self._alignment_chunk_waits = False
            self._start_next_alignment_chunk()
            return
        if hasattr(self, "_pending_preference_workers"):
            workers = self._pending_preference_workers or available_worker_count()
            self.processing.spin_workers.setValue(min(workers, self.processing.spin_workers.maximum()))
            del self._pending_preference_workers

    def _init_alignment(self) -> None:
        """No drift correction running; manual drift and the global
        reference unset."""
        self._alignment_thread = None
        self._alignment_worker = None
        self._alignment_target_id: str | None = None
        self._alignment_folder_id: str | None = None
        self._alignment_running = False
        # 4D drift correction: the source data and chunk, and the queue of
        # chunks when every chunk is corrected.
        self._alignment_source_full: ImageStack | None = None
        self._alignment_source_chunk = 0
        self._alignment_chunk_run: dict | None = None
        self._alignment_chunk_waits = False  # the next one, for the clean-up of the last thread
        self._alignment_chunk_item_id: str | None = None
        self._alignment_operation_details: dict = {}
        self._global_reference_state: dict | None = None  # the axes its point is given in
        self._manual_drift_note = ""  # what to say of the last correction by hand
        self._alignment_reference_target_id: str | None = None
        self._alignment_reference_user_set = False
        self._manual_drift_states: dict[str, dict] = {}
        self._global_drift_reference: dict | None = None
        self._global_reference_visible = False
