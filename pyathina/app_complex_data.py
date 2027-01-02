"""Complex data in the main window: which part (magnitude, phase, …) a tool for
real values takes, the one the window shows; refusing where that makes no
sense; and Extract to dataset, Remove phase ramp and Combine as complex.
MainWindow takes these methods from :class:`ComplexDataMixin`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import complex_data
from pyathina.analysis import source_metadata
from pyathina.complex_dialogs import CombineComplexDialog, ExtractComplexDialog, PhaseRampDialog
from pyathina.cursors import wait_cursor
from pyathina.experiment import ExperimentItem
from pyathina.image_operations import values_apart
from pyathina.models import ImageStack, is_uneven
from pyathina.profileviewer import SavedProfileWindow
from pyathina.source_files import remember_raw_files
from pyathina.spectrum_sets import curve_angle_period
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import run_dialog


class ComplexDataMixin:
    """Complex datasets: the part shown, and the tools made for them."""

    # ----------------------------------- complex data in the other tools
    def _refuse_complex(
        self,
        items,
        title: str = "Complex data",
        *,
        show_message: bool = True,
    ) -> bool:
        """True, after telling the user (unless ``show_message`` is False),
        when one of ``items`` (experiment items or stacks) holds complex
        values: the tool asking works on real values only for now."""
        for item in items:
            if item is None:
                continue
            stack = item if isinstance(item, ImageStack) else item.stack
            if stack is None or not complex_data.is_complex(stack.data):
                continue
            if show_message:
                QMessageBox.information(
                    self,
                    title,
                    complex_data.REAL_ONLY_MESSAGE.format(name=getattr(item, "name", "")),
                )
            return True
        return False

    def _shown_part(self, item, display=None) -> complex_data.ShownPart | None:
        """None for real data. For complex data, the part a tool that works
        on real values takes: the one ``display`` shows (else the item's
        first image window; the magnitude without one)."""
        stack = getattr(item, "stack", None)
        if stack is None or not complex_data.is_complex(stack.data):
            return None
        if not isinstance(display, StackDisplayWindow):
            windows = self._stack_displays_for_item(item.item_id)
            display = windows[0] if windows else None
        if display is None:
            return complex_data.ShownPart("magnitude")
        return complex_data.ShownPart.of_view(
            display.complex_view,
            degrees=display.phase_degrees,
            unwrap=display.unwrap_phase,
        )

    def _console_complex_view(self, item, kind: str, view: str) -> int:
        """Igor's ModifyImage imCmplxMode (``kind`` "image") and ModifyGraph
        cmplxMode ("curve") from the console: the windows of ``item`` (a
        curve's: without one, the front curve window) show its complex
        values as ``view``. Returns how many windows show it."""
        if QThread.currentThread() is not self.thread():
            raise RuntimeError("Showing complex values needs the athina window's thread.")
        if kind == "image":
            if item is None:
                return 0
            windows = self._stack_displays_for_item(item.item_id)
            for window in windows:
                # Igor's modes show the phase in radians, wrapped.
                window.set_phase_degrees(False)
                window.set_unwrap_phase(False)
                window.set_complex_view(view)
            return len(windows)
        if item is not None:
            windows = self._saved_profile_viewers_for_item(item.item_id)
        else:
            target = self._one_d_operations_target
            windows = [target] if isinstance(target, SavedProfileWindow) else []
        for window in windows:
            window.set_curve_view(view)
        return len(windows)

    def _profile_part(self, item, window=None) -> complex_data.ShownPart | None:
        """None for a real curve. For complex values, the part a tool that
        works on real values takes: the one ``window`` shows (else the
        curve's first window; the real part without one, as a curve shows
        the real part first)."""
        profile = getattr(item, "profile", None)
        if profile is None or not complex_data.is_complex(profile):
            return None
        if window is None or not callable(getattr(window, "shown_part", None)):
            window = self._saved_profile_viewer_for_item(item.item_id)
        part = window.shown_part() if window is not None else None
        return part if part is not None else complex_data.ShownPart("real")

    def _profile_values(self, item, window=None) -> np.ndarray:
        """A curve's values (float64) for a tool that works on real values:
        for complex values the part :meth:`_profile_part` names."""
        part = self._profile_part(item, window)
        if part is None:
            return np.asarray(item.profile.values, dtype=np.float64)
        return np.asarray(part.values(item.profile.values), dtype=np.float64)

    def _profile_angle_period(self, item, window=None) -> float | None:
        """The period of the angles :meth:`_profile_values` gives, None when
        they are none."""
        part = self._profile_part(item, window)
        return curve_angle_period(item) if part is None else part.angle_period()

    def _profile_part_name(self, item, window=None) -> str:
        """A curve's name, with the part a real-valued tool took of complex
        values (``wave_real``), for the names of its results."""
        part = self._profile_part(item, window)
        return item.name if part is None else f"{item.name}_{part.suffix()}"

    def _values_stack(self, item, display=None) -> ImageStack:
        """The stack a tool that works on real values reads: the item's
        own, or for complex data the part its window shows (kept while it
        stays the same, for the profiles that follow the mouse)."""
        part = self._shown_part(item, display)
        if part is None:
            return item.stack
        key = (id(item.stack), id(item.stack.data), part.key())
        cache = self.__dict__.setdefault("_values_stack_cache", {})
        cached = cache.get(item.item_id)
        if cached is not None and cached[0] == key:
            return cached[2]
        stack = part.stack(item.stack)
        # The source is kept with its part, so that its ids cannot be
        # those of other data later.
        cache[item.item_id] = (key, (item.stack, item.stack.data), stack)
        while len(cache) > 4:  # a few images at most
            cache.pop(next(iter(cache)))
        return stack

    def _part_name(self, item, display=None) -> str:
        """The item's name, with the part a real-valued tool took of complex
        data (``obj_phase``), for the names of its results."""
        part = self._shown_part(item, display)
        return item.name if part is None else f"{item.name}_{part.suffix()}"

    def _part_details(self, item, display=None) -> dict:
        """What a result's record says of the part of complex data used."""
        part = self._shown_part(item, display)
        return {} if part is None else {"complex_part": part.record()}

    def _run_on_shown_part(
        self,
        item: ExperimentItem,
        display,
        operation: Callable[[ImageStack], ImageStack],
        *,
        title: str,
        suffix: str,
        kind: str,
        record: str,
        details: dict | None = None,
        note: Callable[[], str] | None = None,
        by_layer: bool = False,
    ) -> ExperimentItem | None:
        """A tool that changes real data in place, run on complex data: on
        the part ``display`` shows, into a new dataset
        ``<name>_<part>_<suffix>`` opened in its own window. The complex
        dataset stays as it is (its imaginary part is never dropped).
        ``note``: what the status line says besides, asked after the run.
        ``by_layer``: ``operation(stack, progress)`` behind a progress dialog
        (:meth:`_per_chunk`)."""
        part = self._shown_part(item, display)
        assert part is not None
        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = self._per_chunk(
                item,
                lambda stack, *progress: operation(part.stack(stack), *progress),
                by_layer=title if by_layer else "",
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            record,
            **(details or {}),
            complex_part=part.record(),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_{part.suffix()}_{suffix}",
            kind=kind,
        )
        self._mark_experiment_dirty(record)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"{title}: applied to the {part.text()} of {item.name} as "
            f"{saved.name}{note() if note else ''}; {item.name} stays complex."
        )
        return saved

    def _refuse_complex_intensity(self, item, title: str, show_message: bool = True) -> bool:
        """True, after saying so, for complex data in a tool that needs
        intensities (optical density, XMCD): the magnitude of a
        ptychography object is the amplitude, whose square is the intensity,
        so which part to use is the user's to choose."""
        if item is None or item.stack is None or not complex_data.is_complex(item.stack.data):
            return False
        if show_message:
            QMessageBox.information(
                self,
                title,
                f"{item.name} holds complex values. {title} needs "
                "intensities: for a ptychography object, the transmitted "
                "intensity is its magnitude squared |z|² (not the magnitude, "
                "which would give half the optical density). Make it with "
                "Extract to dataset… in the Show as box, then use that "
                "dataset.",
            )
        return True

    def _real_image_item(self, item_id) -> ExperimentItem | None:
        """The image dataset ``item_id`` when it holds real values (for the
        windows that list images to work on), else None."""
        item = self.experiment.get(str(item_id or ""))
        if (
            item is None
            or not item.is_image
            or (item.stack is not None and complex_data.is_complex(item.stack.data))
        ):
            return None
        return item

    # ---------------------------------------- the tools for complex data
    def _complex_target(self, window=None):
        """The complex dataset to extract from and its image window: the
        window given, else the active one."""
        if window is None:
            context = self._active_context(show_message=False, complex_ok=True)
            window = context[1] if context is not None else None
        item = (
            self.experiment.get(str(window.item_id))
            if isinstance(window, StackDisplayWindow)
            else None
        )
        if item is None or item.stack is None or not complex_data.is_complex(item.stack.data):
            return None
        return item, window

    def extract_complex_parts(self, window=None) -> list[ExperimentItem]:
        """Show as ▸ Extract to dataset…: real datasets of the magnitude,
        magnitude squared, real or imaginary part, or phase of a complex
        dataset (the window's, else the active one), with its axes; 4D data
        as other operations (the chunk shown, or All chunks). Returns the
        datasets made."""
        title = "Extract to dataset"
        target = self._complex_target(window)
        if target is None:
            QMessageBox.information(
                self,
                title,
                "Bring the image window of a complex dataset to the front first.",
            )
            return []
        item, display = target
        if item.kind == "backup":
            QMessageBox.information(
                self, "Backup is protected", "Make a copy of regular data for processing."
            )
            return []
        dialog = ExtractComplexDialog(
            item.name,
            selected=complex_data.selected_components(display.complex_view),
            degrees=display.phase_degrees,
            unwrap=display.unwrap_phase,
            parent=self,
        )
        if not run_dialog(dialog):
            return []
        degrees, unwrap = dialog.degrees(), dialog.unwrap()
        made: list[ExperimentItem] = []
        QApplication.setOverrideCursor(wait_cursor())
        try:
            for part in dialog.parts():
                result = self._per_chunk(
                    item,
                    lambda stack, part=part: complex_data.extract_stack(
                        stack, part, degrees=degrees, unwrap=unwrap,
                        source_name=item.name,
                    ),
                )
                if part == "phase" and unwrap and result.is_4d:
                    # Each chunk was unwrapped alone.
                    complex_data.join_turns(result.data, item.full_stack.data, degrees=degrees)
                details = {"part": part}
                if part == "phase":
                    details["phase_units"] = complex_data.phase_units(degrees)
                    details["unwrapped"] = bool(unwrap)
                self._record_image_operation(
                    result,
                    item,
                    "extract_complex_part",
                    function_name="complex_data.extract_stack",
                    **details,
                )
                # 4D data (All chunks) come back under the source's name.
                name = complex_data.extract_name(
                    item.name, part, degrees=degrees, unwrap=unwrap
                )
                made.append(
                    self._save_derived_image(result, name=name, kind="Complex part")
                )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
        finally:
            QApplication.restoreOverrideCursor()
        if made:
            self._mark_experiment_dirty("extract_complex_parts")
            for saved in made:
                self.display_experiment_item(saved.item_id)
            self.statusBar().showMessage(
                f"Extracted {', '.join(saved.name for saved in made)} from {item.name}."
            )
        return made

    def remove_phase_ramp(self, window=None) -> bool:
        """Show as ▸ Remove phase ramp…: multiply each layer of a complex
        dataset (the window's, else the active one) by e^(−iφ), φ the phase
        ramp a·x + b·y + c (or the offset c only) fitted to it, in place
        with a backup. True when it was removed."""
        title = "Remove phase ramp"
        target = self._complex_target(window)
        if target is None:
            QMessageBox.information(
                self,
                title,
                "Bring the image window of a complex dataset to the front first.",
            )
            return False
        item, display = target
        if item.kind == "backup":
            QMessageBox.information(
                self, "Backup is protected", "Make a copy of regular data for processing."
            )
            return False
        dialog = PhaseRampDialog(
            item.name, roi_available=display.viewer.has_roi(), parent=self
        )
        if not run_dialog(dialog):
            return False
        plane, weighted, all_layers = dialog.plane(), dialog.weighted(), dialog.all_layers()
        region = (
            item.stack.physical_roi_to_pixel(display.viewer.get_roi_bounds())
            if dialog.use_roi()
            else None
        )
        fits_by_chunk: dict[int, list[dict]] = {}

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack) -> ImageStack:
            result, fits = complex_data.remove_phase_ramp_stack(
                stack,
                plane=plane,
                weighted=weighted,
                region=region,
                apply_all_layers=all_layers,
                current_index=layer,
            )
            info = stack.chunk_info
            fits_by_chunk[info.index if info is not None else 0] = fits
            return result

        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = self._per_chunk(item, run, in_place=True)
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, title, str(exc))
            return False
        finally:
            QApplication.restoreOverrideCursor()
        if not self._ensure_processing_backup(item, display):
            return False
        fits = [fits_by_chunk[index] for index in sorted(fits_by_chunk)]
        self._record_image_operation(
            result,
            item,
            "remove_phase_ramp",
            function_name="complex_data.remove_phase_ramp_stack",
            removed="ramp and offset" if plane else "offset",
            weighted_by_magnitude=weighted,
            fit_region_px=list(region) if region is not None else "whole image",
            apply_to="all_layers" if all_layers else "current_layer",
            current_layer=int(layer),
            fits=fits[0] if len(fits) == 1 else fits,
        )
        self._replace_active_processed_stack(item, display, result)
        shown = fits[0][0] if fits and fits[0] else None
        # Which axis has uneven steps: there "per pixel" is per mean step.
        uneven = [
            axis for axis, values in (("x", item.stack.x_coords), ("y", item.stack.y_coords)) if is_uneven(values)
        ]
        per = f"rad/px (the mean step of {' and '.join(uneven)})" if uneven else "rad/px"
        if shown is not None and len(fits) == 1 and len(fits[0]) == 1:
            detail = (
                f": a = {shown['a_rad_per_px']:.4g}, b = {shown['b_rad_per_px']:.4g} "
                f"{per}, offset {shown['offset_rad']:.4g} rad"
                if plane
                else f": offset {shown['offset_rad']:.4g} rad"
            )
        else:
            detail = " layer by layer (the fits are in the History)"
        self.statusBar().showMessage(
            f"Removed the phase {'ramp' if plane else 'offset'} of {item.name}"
            f"{detail}{self._backup_note(item)}."
        )
        return True

    def combine_selected_as_complex(self, item_ids=None) -> ExperimentItem | None:
        """Combine as complex…: one complex dataset from two real image
        datasets of the same size and axes selected in the Data Browser,
        as real + i · imaginary or magnitude · e^(i · phase)."""
        title = "Combine as complex"
        if not isinstance(item_ids, (list, tuple)):
            item_ids = self.workspace.selected_item_ids()
        items = [
            item
            for item in (self.experiment.get(str(item_id)) for item_id in item_ids)
            if item is not None and item.is_image and item.stack is not None
        ]
        if len(items) != 2 or len(item_ids) != 2:
            QMessageBox.information(
                self,
                title,
                "Select exactly two image datasets in the Data Browser: the "
                "real and imaginary parts, or the magnitude and the phase.",
            )
            return None
        for item in items:
            if complex_data.is_complex(item.stack.data):
                QMessageBox.information(
                    self, title, f"{item.name} already holds complex values."
                )
                return None
        dialog = CombineComplexDialog(items, self, names=self.experiment.list_names(items))
        if not run_dialog(dialog):
            return None
        first_id, second_id = dialog.item_ids()
        if first_id == second_id:
            QMessageBox.warning(
                self, title, "Choose two different datasets."
            )
            return None
        by_id = {item.item_id: item for item in items}
        first, second = by_id[first_id], by_id[second_id]
        mode, degrees = dialog.mode(), dialog.degrees()
        first_stack, second_stack = first.full_stack, second.full_stack
        squared = False
        if mode == "magnitude_phase":
            if complex_data.extracted_part(first_stack) == "magnitude_squared":
                answer = QMessageBox.question(
                    self,
                    title,
                    f"{first.name} was extracted as the magnitude squared, |z|². Take its "
                    "square root as the magnitude? With No its values are taken as they are.",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Yes,
                )
                if answer not in (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No):
                    return None
                squared = answer == QMessageBox.StandardButton.Yes
            negatives = complex_data.negative_count(first_stack.data)
            if negatives:
                effect = (
                    "They have no square root: these pixels get no value."
                    if squared
                    else "A negative magnitude turns the phase by π."
                )
                answer = QMessageBox.question(
                    self,
                    title,
                    f"{first.name} has {negatives} negative value(s). {effect} Combine anyway?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return None
        try:
            result = complex_data.combine_stacks(
                first_stack, second_stack, mode,
                degrees=degrees, name=dialog.name() or None, squared=squared,
            )
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return None
        details = {
            "mode": mode,
            "second": source_metadata(
                second,
                data_browser_path=self.experiment.item_path(second.item_id),
            ),
        }
        if mode == "magnitude_phase":
            details["phase_units"] = complex_data.phase_units(degrees)
            if squared:
                details["magnitude"] = "square root of the first"
        self._record_image_operation(
            result,
            first,
            "combine_as_complex",
            function_name="complex_data.combine_stacks",
            **details,
        )
        remember_raw_files(result, [first, second])
        saved = self._save_derived_image(result, name=result.name, kind="Complex")
        self._mark_experiment_dirty("combine_as_complex")
        self.display_experiment_item(saved.item_id)
        apart = "" if mode == "magnitude_phase" else values_apart(first_stack, second_stack, (first.name, second.name))
        self.statusBar().showMessage(
            f"Combined {first.name} and {second.name} as {saved.name}.{f' Note: {apart}.' if apart else ''}"
        )
        return saved
