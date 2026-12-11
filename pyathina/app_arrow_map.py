"""Arrow map (Magnetism > Arrow Map…): the dialog of the front
image window, and the arrows it draws there (see pyathina.arrow_map)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina import complex_data
from pyathina.angle_histogram import _csv_destination, guess_angle_unit
from pyathina.arrow_map import (
    BLOCK_PRESETS,
    MAX_ARROWS,
    MAX_DRAWING_ARROWS,
    ArrowMapDialog,
    ArrowMapSettings,
    arrows_of,
    block_field,
    csv_text,
    drawing_records,
    grid_origin,
    pixel_size,
    to_degrees,
)
from pyathina.models import ImageStack
from pyathina.window_placement import place_beside

# Names that say a dataset holds angles.
_ANGLE_WORDS = ("phase", "angle", "direction", "azimuth", "theta", "orientation")
# Units that say so, as the lists show them.
_ANGLE_UNITS = {
    "deg": "deg", "degree": "deg", "degrees": "deg", "°": "deg",
    "rad": "rad", "radian": "rad", "radians": "rad",
}


def _units_of(item) -> str:
    """"deg" or "rad" from a dataset's units, else ""."""
    units = str(item.stack.data_array.attrs.get("units", "") or "").strip().casefold()
    return _ANGLE_UNITS.get(units, "")


class ArrowMapMixin:
    """The arrow maps of the image windows."""

    def _init_arrow_map(self) -> None:
        # Display key → its dialog (kept when closed, until its window goes).
        self._arrow_map_dialogs: dict[str, ArrowMapDialog] = {}

    # ------------------------------------------------------------ dialog
    def open_arrow_map_dialog(self) -> None:
        """The arrow map of the front image window (Magnetism > Arrow map)."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, window = context
        if item.item_id in self._interactive_xmcd_items:
            QMessageBox.information(
                self,
                "Arrow map",
                "The arrow map draws on image windows: save the XMCD result, "
                "then open its window.",
            )
            return
        key = self._display_key_for_window(window)
        angle_choices, weight_choices = self._arrow_map_choices(window)
        dialog = self._arrow_map_dialogs.get(key)
        if dialog is not None:
            dialog.setWindowTitle(f"Arrow map — {item.name}")
            dialog.set_choices(angle_choices, weight_choices)
            if window.arrow_map_settings:
                dialog.set_settings(ArrowMapSettings.from_dict(window.arrow_map_settings))
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            if not window.arrow_map_settings:  # removed or copied: draw again
                self._apply_arrow_map(window, dialog.settings())
            else:  # the color wheel may have changed meanwhile
                self._show_arrow_map_status(window, dialog, dialog.settings())
            return
        if not angle_choices:
            QMessageBox.information(
                self,
                "Arrow map",
                f"No real image of {window.stack.shape2d[1]} × {window.stack.shape2d[0]} "
                "pixels to take the angles from.",
            )
            return
        settings = (
            ArrowMapSettings.from_dict(window.arrow_map_settings)
            if window.arrow_map_settings
            else self._default_arrow_map_settings(item, window, angle_choices, weight_choices)
        )
        dialog = ArrowMapDialog(
            item.name, angle_choices, weight_choices, settings, parent=self
        )
        dialog.changed.connect(lambda value, window=window: self._apply_arrow_map(window, value))
        dialog.match_wheel_requested.connect(
            lambda window=window: self._match_arrow_map_to_wheel(window)
        )
        dialog.save_requested.connect(lambda window=window: self._save_arrow_map_datasets(window))
        dialog.csv_requested.connect(lambda window=window: self._export_arrow_map_csv(window))
        dialog.copy_requested.connect(lambda window=window: self._copy_arrow_map_to_drawing(window))
        dialog.remove_requested.connect(lambda window=window: self._remove_arrow_map(window))
        window.closed.connect(lambda *_args, key=key: self._close_arrow_map_dialog(key))
        self._arrow_map_dialogs[key] = dialog
        dialog.set_image_shape(*window.stack.shape2d)
        place_beside(dialog, window)
        dialog.show()
        self._apply_arrow_map(window, settings)

    def _close_arrow_map_dialog(self, key: str) -> None:
        dialog = self._arrow_map_dialogs.pop(key, None)
        if dialog is not None:
            try:
                dialog.close()
                dialog.deleteLater()
            except RuntimeError:  # deleted with its parent
                pass

    def _arrow_map_dialog_for(self, window) -> ArrowMapDialog | None:
        return self._arrow_map_dialogs.get(self._display_key_for_window(window))

    def _arrow_map_choices(self, window) -> tuple[list, list]:
        """(item id, label) of the real images with the window's pixels:
        the angle maps first (by units or name), then the others. A label
        shows the units a dataset has; without, the status says how its
        values were read."""
        shape = tuple(window.stack.shape2d)
        angle_like, others, weights = [], [], []
        for candidate in self.experiment.items():
            stack = candidate.stack
            if stack is None or tuple(stack.shape2d) != shape or complex_data.is_complex(stack.data):
                continue
            unit = _units_of(candidate)
            label = f"{candidate.name} ({unit})" if unit else candidate.name
            if unit or self._looks_like_angles(candidate):
                angle_like.append((candidate.item_id, label))
            else:
                others.append((candidate.item_id, label))
            weights.append((candidate.item_id, candidate.name))
        return angle_like + others, weights

    @staticmethod
    def _arrow_map_unit(item) -> str:
        """"degrees" or "radians": from the units, else from the values of
        the first layer (radians when all lie within ±2π and spread over
        more than half a radian, as the angle histogram reads them)."""
        stack = item.stack
        units = str(stack.data_array.attrs.get("units", "") or "")
        return guess_angle_unit(np.asarray(stack.data[0]), units)

    def _arrow_map_unit_note(self, item) -> str:
        """How the angles were read, when the dataset has no angle units."""
        if _units_of(item):
            return ""
        if self._arrow_map_unit(item) == "radians":
            return "No units: read as radians (values within ±2π)."
        return "No units: read as degrees."

    def _default_arrow_map_settings(self, item, window, angle_choices, weight_choices) -> ArrowMapSettings:
        """The window's own dataset when it holds angles, else the first
        angle map; 180° for an XMLD phase, with its amplitude as weight."""
        ids = [item_id for item_id, _label in angle_choices]
        own = item.item_id in ids and self._looks_like_angles(item)
        angle_id = item.item_id if own else ids[0]
        angle = self.experiment.get(angle_id)
        settings = ArrowMapSettings(angle_item_id=angle_id)
        operation = self._xmld_fit_operation(angle) if angle is not None else None
        quantity = str(operation.get("output_quantity", "")) if isinstance(operation, dict) else ""
        if quantity == "XMLD phase" or (angle is not None and angle.name.endswith("xmld_phase")):
            settings.period = 180
            settings.weight_item_id = self._xmld_amplitude_for(angle, operation, weight_choices)
        # About two dozen arrows across the image, on a preset block size.
        ny, nx = window.stack.shape2d
        wanted = max(1.0, min(nx, ny) / 24.0)
        settings.block = min(BLOCK_PRESETS, key=lambda size: abs(np.log(size / wanted)))
        # The directions of the window's color wheel: lab angles on a
        # camera image lie along FoVRot − φ (the user's arrows once
        # disagreed with the wheel, 2026-12-11).
        directions = self._window_wheel_directions(window)
        if directions is not None and directions[0] == "camera":
            settings.anticlockwise = False
            settings.offset = directions[1]
        return settings

    @staticmethod
    def _window_wheel_directions(window) -> tuple[str, float] | None:
        """How the window's color wheel (the last one added) reads the
        angles: ("image", 0) or ("camera", FoVRot); None without one."""
        layer = getattr(getattr(window, "viewer", None), "drawing_layer", None)
        return None if layer is None else layer.color_wheel_frame()

    @staticmethod
    def _arrows_follow_wheel(settings: ArrowMapSettings, directions: tuple[str, float]) -> bool:
        """Do arrows of ``settings`` lie along the wheel's color of their
        value? The wheel shows φ along φ (image frame) or FoVRot − φ (lab
        angles on a camera image); the arrows along ±φ + offset."""
        frame, fov_rotation = directions
        anticlockwise, offset = (False, fov_rotation) if frame == "camera" else (True, 0.0)
        if bool(settings.anticlockwise) != anticlockwise:
            return False
        period = float(settings.period)
        apart = (float(settings.offset) - offset) % period
        return min(apart, period - apart) < 1e-6

    def _match_arrow_map_to_wheel(self, window) -> None:
        """The status's link: the arrows take the wheel's directions."""
        dialog = self._arrow_map_dialog_for(window)
        directions = self._window_wheel_directions(window)
        if dialog is None or directions is None:
            return
        frame, fov_rotation = directions
        settings = replace(
            dialog.settings(),
            anticlockwise=frame != "camera",
            offset=fov_rotation if frame == "camera" else 0.0,
        )
        dialog.set_settings(settings)
        self._apply_arrow_map(window, settings)

    def _show_arrow_map_status(
        self, window, dialog, settings: ArrowMapSettings, lines=None, *, wheel_note: bool = True
    ) -> None:
        """The dialog's status: ``lines`` (or the last ones), and, when
        arrows are drawn (``wheel_note``), a note with a link if they do not
        follow the window's color wheel."""
        if lines is not None:
            dialog.status_lines = list(lines)
            dialog.status_wheel_note = wheel_note
        lines = list(dialog.status_lines)
        directions = self._window_wheel_directions(window) if dialog.status_wheel_note else None
        if directions is None or self._arrows_follow_wheel(settings, directions):
            dialog.set_status("\n".join(lines))
            return
        frame, fov_rotation = directions
        degrees = f"{fov_rotation:g}".replace("-", "\u2212")
        reads = (
            f"lab angles on a camera image (FoVRot\u00a0{degrees}°)"
            if frame == "camera"
            else "angles in the image frame"
        )
        lines.append(f"⚠ The color wheel shows {reads}; the arrows do not.")
        dialog.set_status("\n".join(lines), link="Match the wheel")

    def _xmld_amplitude_for(self, phase, operation, weight_choices) -> str:
        """The amplitude map of the XMLD fit a phase map comes from: by the
        fit's id, else by name (``<source>_xmld_amplitude``); else ""."""
        fit_id = operation.get("fit_id") if isinstance(operation, dict) else None
        stem = phase.name[: -len("xmld_phase")] if phase.name.endswith("xmld_phase") else None
        by_name = ""
        for item_id, item_name in weight_choices:
            candidate = self.experiment.get(item_id)
            record = self._xmld_fit_operation(candidate) if candidate is not None else None
            if (
                fit_id is not None
                and isinstance(record, dict)
                and record.get("fit_id") == fit_id
                and record.get("output_quantity") == "XMLD amplitude"
            ):
                return item_id
            if not by_name and stem is not None and item_name == f"{stem}xmld_amplitude":
                by_name = item_id
        return by_name

    @staticmethod
    def _looks_like_angles(item) -> bool:
        if item.stack is None:
            return False
        return bool(_units_of(item)) or any(word in item.name.casefold() for word in _ANGLE_WORDS)

    # -------------------------------------------------------- the arrows
    def _arrow_map_layer(self, source, window) -> int:
        """The layer of ``source`` the arrows of ``window`` take: the one the
        window shows when it shows that dataset, or one with as many layers."""
        try:
            index = int(window.current_index)
        except (RuntimeError, AttributeError):
            index = 0
        n_images = source.stack.n_images
        if source.item_id == window.item_id or n_images == window.stack.n_images:
            return min(max(index, 0), n_images - 1)
        return 0

    def _arrow_map_field(self, window, settings: ArrowMapSettings):
        """The block field of ``settings`` on ``window`` (ValueError when it
        cannot be made)."""
        angle = self.experiment.get(settings.angle_item_id)
        if angle is None or angle.stack is None:
            raise ValueError("Choose the angle map.")
        if tuple(angle.stack.shape2d) != tuple(window.stack.shape2d):
            raise ValueError(f"'{angle.name}' does not have the window's pixels.")
        if complex_data.is_complex(angle.stack.data):
            raise ValueError(f"'{angle.name}' holds complex values: extract its phase first.")
        degrees = to_degrees(
            angle.stack.data[self._arrow_map_layer(angle, window)], self._arrow_map_unit(angle)
        )
        weight = None
        if settings.weight_item_id:
            source = self.experiment.get(settings.weight_item_id)
            if source is None or source.stack is None or tuple(source.stack.shape2d) != degrees.shape:
                raise ValueError("The weight map is gone, or does not have the window's pixels.")
            weight = np.asarray(source.stack.data[self._arrow_map_layer(source, window)], dtype=np.float64)
        return block_field(
            degrees,
            period=settings.period,
            block=settings.block,
            weight=weight,
            x_coords=window.stack.x_coords,
            y_coords=window.stack.y_coords,
            offset=grid_origin(settings, degrees.shape),
        )

    def _arrow_map_arrows(self, window, settings: ArrowMapSettings, blocks):
        view = window.viewer.plot.vb
        return arrows_of(
            blocks,
            settings,
            pixel=pixel_size(window.stack.x_coords, window.stack.y_coords),
            y_down=bool(view.yInverted()),
            x_right=not bool(view.xInverted()),
        )

    def _apply_arrow_map(self, window, settings: ArrowMapSettings) -> None:
        """Draw the arrows of ``settings`` on ``window`` and say how many."""
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None:
            dialog.set_image_shape(*window.stack.shape2d)
            if dialog.settings() != settings:
                # Drawn from elsewhere (a saved graph, the layout): the
                # dialog shows these, or its next change would put back its
                # own.
                dialog.set_settings(settings)
        try:
            blocks = self._arrow_map_field(window, settings)
        except ValueError as exc:
            window.clear_arrow_map(keep_settings=True)
            window.arrow_map_settings = settings.to_dict()
            if dialog is not None:
                dialog.show_message(str(exc))
            return
        if settings.grid_centred:
            # Kept centred in 1.24.0: now the offsets that centre it, which
            # Centre sets and leaves to change.
            settings = replace(
                settings, grid_x=blocks.offset[0], grid_y=blocks.offset[1], grid_centred=False
            )
            if dialog is not None:
                dialog.set_settings(settings)
        arrows = self._arrow_map_arrows(window, settings, blocks)
        if arrows.count > MAX_ARROWS:
            window.clear_arrow_map(keep_settings=True)
            window.arrow_map_settings = settings.to_dict()
            if dialog is not None:
                dialog.show_message(f"{arrows.count} arrows are too many to draw: take larger blocks.")
            return
        window.show_arrow_map(
            arrows,
            settings.to_dict(),
            grid=(blocks.x_edges, blocks.y_edges) if settings.show_grid else None,
        )
        self._watch_arrow_map_window(window)
        if dialog is not None:
            lines = self._arrow_map_status(arrows, blocks, settings)
            note = self._arrow_map_unit_note(self.experiment.get(settings.angle_item_id))
            self._show_arrow_map_status(window, dialog, settings, lines + ([note] if note else []))

    @staticmethod
    def _arrow_map_status(arrows, blocks, settings: ArrowMapSettings) -> list[str]:
        """Short lines (the dialog has room for four): arrows drawn and
        blocks hidden, and the pixels off the grid at each side."""
        first = f"{arrows.count} arrows"
        if arrows.hidden:
            why = f"uniformity < {settings.threshold:.2f} or few pixels" if settings.hide else "too few pixels"
            first += f" · {arrows.hidden} blocks hidden ({why})"
        lines = [first + "."]
        left, top = blocks.offset
        right, bottom = blocks.left_out
        sides = [
            f"{side} {count}"
            for count, side in ((left, "left"), (right, "right"), (top, "top"), (bottom, "bottom"))
            if count
        ]
        if sides:
            lines.append("Off the grid: " + ", ".join(sides) + " px.")
        return lines

    def _watch_arrow_map_window(self, window) -> None:
        """Arrows of a stack follow its layer."""
        if getattr(window, "_arrow_map_followed", False):
            return
        window._arrow_map_followed = True
        window.frame_changed.connect(lambda *_args, window=window: self._refresh_arrow_map(window))
        layer = getattr(getattr(window, "viewer", None), "drawing_layer", None)
        if layer is not None:
            # A color wheel added or changed: the status says whether the
            # arrows still follow it.
            layer.changed.connect(lambda *_args, window=window: self._arrow_map_wheel_changed(window))

    def _arrow_map_wheel_changed(self, window) -> None:
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None and window.arrow_map_settings:
            self._show_arrow_map_status(window, dialog, dialog.settings())

    def _refresh_arrow_map(self, window) -> None:
        try:
            settings = window.arrow_map_settings
        except RuntimeError:  # closed
            return
        if settings:
            self._apply_arrow_map(window, ArrowMapSettings.from_dict(settings))

    def _refresh_arrow_maps(self, changed: set[str]) -> None:
        """Datasets replaced: the arrow maps that take them draw again."""
        for _key, window in self._all_stack_display_entries():
            settings = getattr(window, "arrow_map_settings", None)
            if not settings:
                continue
            used = {str(settings.get("angle_item_id", "")), str(settings.get("weight_item_id", ""))}
            if window.item_id in changed or used & changed:
                self._refresh_arrow_map(window)

    def _arrow_map_experiment_changed(self) -> None:
        """Datasets added, renamed or deleted: the dialogs offer what there
        is; an arrow map whose angle map is gone goes, one whose weight
        map is gone takes no weight."""
        for _key, window in self._all_stack_display_entries():
            settings = getattr(window, "arrow_map_settings", None)
            if not settings:
                continue
            dialog = self._arrow_map_dialog_for(window)
            if self.experiment.get(str(settings.get("angle_item_id", ""))) is None:
                window.clear_arrow_map()
                if dialog is not None:
                    dialog.show_message("The angle map is gone: choose another.")
            elif settings.get("weight_item_id") and self.experiment.get(str(settings["weight_item_id"])) is None:
                values = ArrowMapSettings.from_dict(settings)
                values.weight_item_id = ""
                self._apply_arrow_map(window, values)
                if dialog is not None:
                    dialog.set_settings(values)
                    # The lines just shown, as text (the label may hold the
                    # wheel note's link, as HTML).
                    self._show_arrow_map_status(
                        window,
                        dialog,
                        values,
                        ["The weight map is gone: no weight.", *dialog.status_lines],
                        wheel_note=dialog.status_wheel_note,
                    )
        for key, dialog in list(self._arrow_map_dialogs.items()):
            window = self._stack_display_for_key(key)
            if window is None or not dialog.isVisible():
                continue
            shown = self.experiment.get(window.item_id)
            if shown is not None:
                dialog.setWindowTitle(f"Arrow map — {shown.name}")
            dialog.set_choices(*self._arrow_map_choices(window))
            if window.arrow_map_settings:
                dialog.set_settings(ArrowMapSettings.from_dict(window.arrow_map_settings))

    def _remove_arrow_map(self, window) -> None:
        window.clear_arrow_map()
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None:
            dialog.show_message("No arrows: change a setting to draw them again.")

    # ------------------------------------------------------------ output
    def _arrow_map_current(self, window):
        """(settings, block field) of the window's arrow map, or None after
        saying why."""
        dialog = self._arrow_map_dialog_for(window)
        settings = (
            dialog.settings()
            if dialog is not None
            else ArrowMapSettings.from_dict(window.arrow_map_settings)
        )
        try:
            return settings, self._arrow_map_field(window, settings)
        except ValueError as exc:
            QMessageBox.information(self, "Arrow map", str(exc))
            return None

    def _save_arrow_map_datasets(self, window) -> None:
        """The block means and their uniformity as two images, on the grid
        of the block centres."""
        current = self._arrow_map_current(window)
        if current is None:
            return
        settings, blocks = current
        angle = self.experiment.get(settings.angle_item_id)
        x_attrs = dict(window.stack.data_array.coords["x"].attrs)
        y_attrs = dict(window.stack.data_array.coords["y"].attrs)
        record = {
            "arrow_map": settings.to_dict(),
            "angle_source": angle.name,
            "block": blocks.block,
            "period": blocks.period,
            "grid_offset_px": [int(value) for value in blocks.offset],
        }
        saved = []
        for suffix, values, units in (
            ("angle", blocks.angle, "deg"),
            ("uniformity", blocks.uniformity, ""),
        ):
            data = xr.DataArray(
                values[np.newaxis].astype(np.float64),
                dims=("z", "y", "x"),
                coords={
                    "z": [0.0],
                    "y": xr.DataArray(blocks.y, dims=("y",), attrs=y_attrs),
                    "x": xr.DataArray(blocks.x, dims=("x",), attrs=x_attrs),
                },
                attrs={"units": units, "pyathina_arrow_map": record},
                name=suffix,
            )
            name = f"{angle.name}_block{blocks.block}_{suffix}"
            stack = ImageStack.from_xarray(data, name=name)
            self._record_image_operation(stack, angle, "arrow_map_blocks", **record)
            saved.append(
                self.experiment.add_stack(stack, name=name, kind="arrow map", parent_id=angle.parent_id)
            )
        self._mark_experiment_dirty("arrow_map")
        self._refresh_browser(select_id=saved[-1].item_id)
        self.notify("Saved " + " and ".join(item.name for item in saved) + ".")

    def _export_arrow_map_csv(self, window) -> None:
        current = self._arrow_map_current(window)
        if current is None:
            return
        settings, blocks = current
        angle = self.experiment.get(settings.angle_item_id)
        destination = _csv_destination(self, "Export arrow map", f"{angle.name}_arrows")
        if destination is None:
            return
        destination.write_text(
            csv_text(
                blocks,
                settings,
                x_units=window.stack.axis_units("x") or "px",
                y_units=window.stack.axis_units("y") or "px",
            ),
            encoding="utf-8",
        )
        self.notify(f"Exported the arrow map to {destination.name}.")

    def _copy_arrow_map_to_drawing(self, window) -> None:
        """The arrows as drawing objects of the image (one undo step), in
        place of the arrow map."""
        current = self._arrow_map_current(window)
        if current is None:
            return
        settings, blocks = current
        arrows = self._arrow_map_arrows(window, settings, blocks)
        if arrows.count > MAX_DRAWING_ARROWS:
            QMessageBox.information(
                self,
                "Arrow map",
                f"{arrows.count} arrows are too many drawing objects (at most "
                f"{MAX_DRAWING_ARROWS}): take larger blocks.",
            )
            return
        layer = window.viewer.drawing_layer
        layer.replace_records(layer.records() + drawing_records(arrows, settings))
        window.clear_arrow_map()
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None:
            dialog.show_message(
                f"{arrows.count} arrows are now drawing objects (Edit > Undo takes "
                "them back); change a setting to draw an arrow map again."
            )
