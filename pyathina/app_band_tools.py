"""Tools for band maps in the main window (the user's picks of 2026-12-19):
Image > Filters > Second Derivative… and Data > Convert Angles to k…."""

from __future__ import annotations

import logging
from collections.abc import Callable

from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.band_sharpen import METHODS, sharpen_stack
from pyathina.band_sharpen_dialog import SUFFIX, SharpenDialog
from pyathina import complex_data
from pyathina.cursors import wait_cursor
from pyathina.k_conversion import ENERGY_KINDS, beyond_remark, convert, k_extent
from pyathina.k_conversion_dialog import KConversionDialog
from pyathina.models import ImageStack
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import run_dialog

logger = logging.getLogger("pyathina")


class BandToolsMixin:
    """``self`` is the main window."""

    def second_derivative_active_image(self) -> None:
        """Image > Filters > Second Derivative…: of the active image or
        stack, as a new dataset (the usual: the map stays), or in its place
        with a backup. Of complex data, the part its window shows."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        part = self._shown_part(item, display)
        dialog = SharpenDialog(
            self._values_stack(item, display),
            int(display.current_index),
            # An Interactive XMC(L)D preview is no dataset: it has no backup
            # to keep (it said "backup retained" and there was none).
            in_place_ok=part is None and item.item_id not in self._interactive_xmcd_items,
            parent=self,
        )
        # Of complex data the result is named after the part too.
        dialog.stack.name = item.name if part is None else f"{item.name}_{part.suffix()}"
        dialog._changed()
        if not run_dialog(dialog):
            return
        settings = dialog.settings()
        method, axes = settings["method"], tuple(settings["axes"])
        title = METHODS[method][0]
        remarks: list[str] = []

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            said: list[str] = []
            result = sharpen_stack(
                stack, method, axes,
                width=settings["width"], times=settings["times"],
                factor=settings["factor"], negate=settings["negate"], remarks=said,
                progress=progress,
            )
            if len(said) > len(remarks):  # (of 4D data, those of one chunk)
                remarks[:] = said
                details["remark"] = " ".join(remarks)  # in the history too
            return result

        details = {
            "function_name": "sharpen_stack",
            "method": method,
            "axes": list(axes),
            "smooth_box_px": settings["width"],
            "smooth_times": settings["times"],
            "negated": settings["negate"],
            **({"curvature_factor": settings["factor"]} if method.startswith("curvature") else {}),
            "derivatives": "per pixel (on an uneven axis per mean step)" if len(axes) == 2 else "per axis unit",
        }
        if part is not None:
            self._run_on_shown_part(
                item, display, run, title=title, suffix=SUFFIX[method],
                kind="derivative", record="second_derivative", details=details,
                note=lambda: f" ({' '.join(remarks).rstrip('.')})" if remarks else "",
                by_layer=True,
            )
            return
        replaces = dialog.replaces()
        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = self._per_chunk(item, run, in_place=replaces, by_layer=title)
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, title, str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        said = "".join(f" {remark}" for remark in remarks)
        if replaces:
            if not self._ensure_processing_backup(item, display):
                return
            self._record_image_operation(result, item, "second_derivative", **details)
            self._replace_active_processed_stack(item, display, result)
            self.statusBar().showMessage(f"{title} of {item.name}; backup retained.{said}")
            return
        self._record_image_operation(result, item, "second_derivative", **details)
        saved = self._save_derived_image(result, name=f"{item.name}_{SUFFIX[method]}", kind="derivative")
        self._mark_experiment_dirty("second_derivative")
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(f"{title} of {item.name} saved as {saved.name}.{said}")

    # ------------------------------------------------------- angles to k
    def _k_conversion_item(self):
        """The dataset Convert Angles to k… works on: the image selected in
        the Data Browser, or, with its window in front or nothing selected,
        the active image."""
        active = self.experiment.get(self.active_window_id) if self.active_window_id else None
        if isinstance(self._front_window(), StackDisplayWindow) and active is not None and active.stack is not None:
            return active
        for item_id in self.workspace.selected_item_ids():
            item = self.experiment.get(item_id)
            if item is not None and item.stack is not None:
                return item
        return active if active is not None and active.stack is not None else None

    def can_convert_angles_to_k(self) -> bool:
        return self._k_conversion_item() is not None

    def convert_angles_to_k(self) -> None:
        """Data > Convert Angles to k…: a new dataset on axes of k."""
        item = self._k_conversion_item()
        if item is None:
            QMessageBox.information(
                self, "Convert angles to k", "Select an image or a stack in the Data Browser first."
            )
            return
        if item.is_4d:
            QMessageBox.information(
                self, "Convert angles to k", "4D data are not converted: extract the chunk first."
            )
            return
        if complex_data.is_complex(item.stack.data):
            # (The dialog opened, refused with "Show as", and came back.)
            QMessageBox.information(
                self,
                "Convert angles to k",
                "Complex data are not converted. Extract the part to convert first:\n"
                "right-click the image, Extract to dataset….",
            )
            return
        dialog = KConversionDialog(item.stack, self)
        dialog.stack.name = item.name
        dialog._changed()
        while run_dialog(dialog):
            settings = dialog.settings()
            QApplication.setOverrideCursor(wait_cursor())
            try:
                try:
                    result = convert(item.stack, settings)
                    remark = beyond_remark(k_extent(item.stack, settings))
                finally:  # (also when memory runs out)
                    QApplication.restoreOverrideCursor()
            except ValueError as exc:
                QMessageBox.warning(self, "Convert angles to k", str(exc))
                continue  # the dialog again, as it was left
            self._record_image_operation(
                result,
                item,
                "convert_angles_to_k",
                function_name="k_conversion.convert",
                energy_axis=settings.energy_axis,
                energy_kind=ENERGY_KINDS[settings.energy_kind],
                **(
                    {}
                    if settings.energy_kind == "kinetic"
                    else {
                        "work_function_eV": settings.work_function,
                        **({} if settings.second == "photon" else {"photon_energy_eV": settings.photon_energy}),
                    }
                ),
                angle_axis=settings.angle_axis,
                normal_emission=settings.angle_zero,
                **(
                    {
                        "second_angle_axis": settings.second_axis,
                        "second_normal_emission": settings.second_zero,
                        "second_angle": "deflector" if settings.geometry == "deflector" else "sample tilt",
                    }
                    if settings.second == "angle"
                    else {"photon_energy_axis": settings.second_axis, "inner_potential_eV": settings.inner_potential}
                    if settings.second == "photon"
                    else {}
                ),
                **({"points_along_k": settings.points} if settings.points else {}),
                interpolation="linear",
                intensity="not rescaled (no Jacobian)",
                source_shape=list(item.stack.data.shape),
                result_shape=list(result.data.shape),
                **({"remark": remark} if remark else {}),
            )
            saved = self._save_derived_image(result, name=f"{item.name}_k", kind="k map")
            self._mark_experiment_dirty("convert_angles_to_k")
            self.statusBar().showMessage(f"Converted {item.name} to k as {saved.name}." + (f" {remark}." if remark else ""))
            return
