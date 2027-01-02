"""Arrow map (Analysis > Magnetism > Domains > Arrow Map…): the dialog of the front
image window, and the arrows it draws there (see pyathina.arrow_map)."""

from __future__ import annotations

from dataclasses import replace

from copy import deepcopy

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina import complex_data
from pyathina.direction_maps import (
    SIZE,
    directions_on_image,
    is_direction_map,
    maps_lie_alike,
    mark_of,
    partner_of,
    place_note,
    same_directions,
)
from pyathina.experiment import keep_drawing_keys
from pyathina.export_dialogs import save_csv
from pyathina.angle_histogram import guess_angle_unit, one_degree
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
from pyathina.image_frame import image_frame, lie_alike, recorded_frame
from pyathina.image_operations import XMLD_K2_QUANTITIES, is_xmld_k2_map, select_stack_layers
from pyathina.models import ImageStack
from pyathina.window_placement import place_beside
from pyathina.xmld_angle import (
    degrees_text,
    fit_record,
    is_joined_phase,
    k2_meaning,
    k2_period,
    lost_note,
    value_directions,
    zero_of_the_lab,
)

# Names that say a dataset holds angles.
_ANGLE_WORDS = ("phase", "angle", "direction", "azimuth", "theta", "orientation")
# Units that say so, as the lists show them.
_ANGLE_UNITS = {
    "deg": "deg", "degree": "deg", "degrees": "deg", "°": "deg",
    "rad": "rad", "radian": "rad", "radians": "rad",
    "mrad": "mrad", "milliradian": "mrad", "milliradians": "mrad",
}
# The status's links: what the arrows are to lie along.
MATCH_WHEEL_LINK, MATCH_MAP_LINK = "Match the wheel", "Set them"
# How far arrows may lie from a map's angles and still go with it when it is
# turned: along them, across, or against.
_ENDS = (0.0, 90.0)
_DIRECTION_ENDS = (0.0, 90.0, 180.0, 270.0)
# Names of the K2 maps of an XMLD fit (the light's angle, or a phase).
_K2_SUFFIXES = ("xmld_angle", "xmld_phase")


def _k2_stem(name: str) -> str | None:
    """A K2 map's name without its ending (``<source>_``), else None."""
    return next((name[: -len(suffix)] for suffix in _K2_SUFFIXES if name.endswith(suffix)), None)


def _units_of(item) -> str:
    """"deg", "rad" or "mrad" from a dataset's units, else ""."""
    units = str(item.stack.data_array.attrs.get("units", "") or "").strip().casefold()
    return _ANGLE_UNITS.get(units, "")


class ArrowMapMixin:
    """The arrow maps of the image windows."""

    def _init_arrow_map(self) -> None:
        # Display key → its dialog (kept when closed, until its window goes).
        self._arrow_map_dialogs: dict[str, ArrowMapDialog] = {}

    # ------------------------------------------------------------ dialog
    def open_arrow_map_dialog(self) -> None:
        """The arrow map of the front image window (Analysis > Magnetism > Domains > Arrow Map…)."""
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
        dialog.changed.connect(lambda value, window=window: self._arrow_map_dialog_changed(window, value))
        dialog.match_wheel_requested.connect(
            lambda window=window: self._match_arrow_map(window)
        )
        dialog.save_requested.connect(lambda window=window: self._save_arrow_map_datasets(window))
        dialog.csv_requested.connect(lambda window=window: self._export_arrow_map_csv(window))
        dialog.copy_requested.connect(lambda window=window: self._copy_arrow_map_to_drawing(window))
        dialog.remove_requested.connect(lambda window=window: self._remove_arrow_map(window))
        # The window's key changes when it takes the place of a closed first
        # window of its dataset: look it up when it closes.
        window.closed.connect(
            lambda *_args, window=window, dialog=dialog: self._close_arrow_map_dialog(
                self._display_key_for_window(window), dialog
            )
        )
        self._arrow_map_dialogs[key] = dialog
        dialog.set_image_shape(*window.stack.shape2d, self._arrow_map_turned(window))
        place_beside(dialog, window)
        dialog.show()
        self._apply_arrow_map(window, settings)

    def _close_arrow_map_dialog(self, key: str, dialog=None) -> None:
        """Close the dialog of ``key``, or ``dialog`` (leaving the one that
        took its key, of a window that took its window's place)."""
        if dialog is None or self._arrow_map_dialogs.get(key) is dialog:
            dialog = self._arrow_map_dialogs.pop(key, None)
        if dialog is not None:
            try:
                dialog.close()
                dialog.deleteLater()
            except RuntimeError:  # deleted with its parent
                pass

    def _arrow_map_dialog_for(self, window) -> ArrowMapDialog | None:
        return self._arrow_map_dialogs.get(self._display_key_for_window(window))

    def _arrow_map_window_of(self, dialog):
        """The image window whose arrow map ``dialog`` sets."""
        return next(
            (
                self._stack_display_for_key(key)
                for key, known in self._arrow_map_dialogs.items()
                if known is dialog
            ),
            None,
        )

    def _arrow_map_choices(self, window) -> tuple[list, list]:
        """(item id, label) of the real images with the window's pixels:
        the angle maps first (by units or name), then the others. A label
        shows the units a dataset has; without, the status says how its
        values were read."""
        angle_like, others, weights = [], [], []
        for candidate, name in self._maps_as_large(window):
            unit = _units_of(candidate)
            label = f"{name} ({unit})" if unit else name
            if unit or self._angle_evidence(candidate):
                angle_like.append((candidate.item_id, label))
            else:
                others.append((candidate.item_id, label))
            weights.append((candidate.item_id, name))
        return angle_like + others, weights

    def _maps_as_large(self, window) -> list[tuple]:
        """(dataset, its name in the lists) of the real images with the window's pixels."""
        shape = tuple(window.stack.shape2d)
        maps = [
            item for item in self.experiment.items()
            if item.stack is not None and tuple(item.stack.shape2d) == shape
            and not complex_data.is_complex(item.stack.data)
        ]
        return list(zip(maps, self.experiment.list_names(maps)))

    @staticmethod
    def _arrow_map_unit(stack, layer: int = 0) -> str:
        """"degrees" or "radians": from the units, else from the values of
        the layer the arrows take (radians when all lie within ±2π and
        spread over more than half a radian, as the angle histogram reads
        the layer it counts)."""
        units = str(stack.data_array.attrs.get("units", "") or "")
        layer = min(max(int(layer), 0), stack.n_images - 1)
        return guess_angle_unit(np.asarray(stack.data[layer]), units)

    def _arrow_map_unit_note(self, item, window) -> str:
        """How the angles were read, when the dataset has no angle units."""
        if _units_of(item):
            return ""
        if self._arrow_map_unit(item.stack_beside(window.stack), self._arrow_map_layer(item, window)) == "radians":
            return "No units: read as radians (values within ±2π)."
        return "No units: read as degrees."

    def _default_arrow_map_settings(self, item, window, angle_choices, weight_choices) -> ArrowMapSettings:
        """The window's own dataset when it holds angles, else the angle map
        of the same XMLD fit, or the first one; the period of an XMLD angle
        (or phase) map, with its amplitude as weight."""
        angle_id = self._usual_angle_map(item, [item_id for item_id, _label in angle_choices])
        return self._map_settings(item, window, angle_id, weight_choices)

    def _map_settings(self, item, window, angle_id: str, weight_choices) -> ArrowMapSettings:
        """The settings that new arrows of the angle map ``angle_id`` start with."""
        angle = self.experiment.get(angle_id)
        settings = ArrowMapSettings(angle_item_id=angle_id)
        if angle is not None and is_direction_map(angle.stack):
            settings.period = 360
            settings.weight_item_id = self._own_weight(angle)[0]
            if angle_id == item.item_id:
                settings.colour_mode = "single"  # their own colors are under them
        elif angle is not None and self._is_xmld_map(angle):
            settings.period = k2_period(angle.stack)
            settings.weight_item_id = self._own_weight(angle)[0]
        # About two dozen arrows across the image, on a preset block size.
        ny, nx = window.stack.shape2d
        wanted = max(1.0, min(nx, ny) / 24.0)
        settings.block = min(BLOCK_PRESETS, key=lambda size: abs(np.log(size / wanted)))
        # Along the window's color wheel (the user's arrows once disagreed
        # with it, 2026-12-11); without one, every angle as it is, or as an
        # image that was not turned to the lab shows it: a wheel that does not
        # show that is not followed.
        directions, unturned = self._window_wheel_directions(window), self._unturned_directions(settings)
        if unturned is not None and (directions is None or not self._along(settings, directions, unturned)):
            directions = unturned
        if directions is not None:
            settings.anticlockwise, settings.offset = directions
        return settings

    def _usual_angle_map(self, item, ids: list[str]) -> str:
        """The map among ``ids`` new arrows on ``item`` take: the dataset
        itself when it holds angles; for a map of an XMLD fit (its amplitude,
        say) the light's angle of that fit, or its phase, and for a fitted
        stack those of its last fit; the dataset itself when only its name
        speaks of angles; else the surest one that lies as the image does.
        Backups only when there is nothing else."""
        evidence = self._angle_evidence(item) if item.item_id in ids else 0
        if evidence == 2:
            return item.item_id
        maps = [self.experiment.get(item_id) for item_id in ids]
        maps = [entry for entry in maps if entry is not None and entry.stack is not None]
        maps = [entry for entry in maps if entry.kind != "backup"] or maps
        size = None if item.stack is None else mark_of(item.stack, SIZE)
        if size is not None and size["map_id"]:  # the directions it belongs to
            of_size = [
                entry for entry in maps
                if is_direction_map(entry.stack) and mark_of(entry.stack)["map_id"] == size["map_id"]
            ]
            if of_size:
                lying = directions_on_image(item.stack, SIZE)
                return max(
                    of_size,
                    key=lambda entry: same_directions(directions_on_image(entry.stack), lying) is not False,
                ).item_id
        operation = self._xmld_fit_operation(item)
        fit_id = operation.get("fit_id") if isinstance(operation, dict) else None
        fits: dict[str, list] = {}  # the maps of each fit, the last fit last
        for entry in maps:
            record = fit_record(entry.stack)
            if record is None:
                continue
            source = record.get("source")
            if (
                record.get("fit_id") == fit_id
                if fit_id
                else isinstance(source, dict) and source.get("item_id") == item.item_id
            ):
                fits.setdefault(str(record.get("fit_id")), []).append(entry)
        if fits:
            # As the fit saved it, not a part or a turned copy of it.
            return max(
                list(fits.values())[-1],
                key=lambda entry: (lie_alike(entry.stack, item.stack) is not False, self._is_unchanged_xmld_map(entry)),
            ).item_id
        if evidence or not maps:
            return item.item_id if evidence else ids[0]

        def fit(entry) -> tuple[bool, bool, int]:
            sure = self._angle_evidence(entry)
            return sure > 0, lie_alike(entry.stack, item.stack) is not False, sure

        return max(maps, key=fit).item_id  # the first of equals

    @staticmethod
    def _window_wheel_directions(window) -> tuple[bool, float] | None:
        """(anticlockwise, offset) of arrows that lie along the window's
        color wheel (the last one added): its rotation, mirrored for a wheel
        of an earlier athina; None without one. Two decimals, as the
        dialog's offset has."""
        layer = getattr(getattr(window, "viewer", None), "drawing_layer", None)
        turn = None if layer is None else layer.color_wheel_turn()
        if turn is None:
            return None
        rotation, mirrored = turn
        return not mirrored, round(float(rotation), 2)

    @staticmethod
    def _arrows_follow(
        settings: ArrowMapSettings, directions: tuple[bool, float], period: float
    ) -> bool:
        """Do arrows of ``settings``, drawn along ±φ + offset, lie along
        ``directions`` of their value φ (those of a color wheel, or of an
        XMLD fit's map: value_directions)?"""
        anticlockwise, offset = directions
        if bool(settings.anticlockwise) != anticlockwise:
            return False
        apart = (float(settings.offset) - offset) % period
        return min(apart, period - apart) < 0.0051

    @classmethod
    def _carried_over(
        cls, settings: ArrowMapSettings, before: tuple[bool, float] | None, after: tuple[bool, float] | None,
        ends: tuple[float, ...] = (0.0,),
    ) -> ArrowMapSettings:
        """``settings`` whose arrows lay along ``before`` (the directions of
        a map's values, or some degrees from them: ``ends``), along ``after``;
        others as they are."""
        half = float(settings.period) / 2.0
        for end in ends if before is not None and after is not None and before != after else ():
            if cls._arrows_follow(settings, (before[0], before[1] + end), 2.0 * half):
                offset = round(half - (half - after[1] - end) % (2.0 * half), 2) + 0.0
                return replace(settings, anticlockwise=after[0], offset=offset)
        return settings

    def _directions_shown(self, settings: ArrowMapSettings) -> bool:
        """Whether the angle map of ``settings`` is one of directions."""
        angle = self.experiment.get(settings.angle_item_id)
        return angle is not None and angle.stack is not None and is_direction_map(angle.stack)

    def _light_directions(self, settings: ArrowMapSettings) -> tuple[bool, float] | None:
        """value_directions of the angle map of ``settings``, or the
        directions_on_image of a map of directions."""
        angle = self.experiment.get(settings.angle_item_id)
        if angle is None or angle.stack is None:
            return None
        return directions_on_image(angle.stack) if is_direction_map(angle.stack) else value_directions(angle.stack)

    def _turned_along(
        self, settings: ArrowMapSettings, before: tuple[bool, float] | None
    ) -> ArrowMapSettings:
        """``settings`` whose arrows went with their map when its angles lay
        along ``before``, on the map as it lies now."""
        ends = _DIRECTION_ENDS if self._directions_shown(settings) else _ENDS
        return self._carried_over(settings, before, self._light_directions(settings), ends)

    def _unturned_directions(self, settings: ArrowMapSettings) -> tuple[bool, float] | None:
        """(anticlockwise, offset) that arrows need on the angle map of
        ``settings`` when it is an XMLD fit's and its image is not turned to
        the lab, and on every map of directions of which it is known; None
        for every other map."""
        angle = self.experiment.get(settings.angle_item_id)
        if self._directions_shown(settings):
            directions = directions_on_image(angle.stack)
            return None if directions is None else (directions[0], round(directions[1], 2) + 0.0)
        if angle is None or angle.stack is None or k2_meaning(angle.stack) != "angle":
            return None
        directions = value_directions(angle.stack)
        if directions is None or not directions[0] or directions == (True, 0.0):
            return None
        return True, round(directions[1], 2)

    @staticmethod
    def _along_either_end(directions: tuple[bool, float], needed: tuple[bool, float]) -> bool:
        """Whether ``directions`` (of a wheel, of arrows) are those ``needed``,
        or 90° from them: the angle of the largest signal, or of the smallest."""
        apart = (directions[1] - needed[1]) % 90.0
        return directions[0] == needed[0] and min(apart, 90.0 - apart) < 0.0051

    def _along(self, settings: ArrowMapSettings, directions: tuple[bool, float], needed: tuple[bool, float]) -> bool:
        """Whether ``directions`` are those ``needed`` on the angle map of
        ``settings``: of a map of directions itself, not an end of an axis."""
        if self._directions_shown(settings):
            return same_directions(directions, needed) is True
        return self._along_either_end(directions, needed)

    def _arrow_map_dialog_changed(self, window, settings: ArrowMapSettings) -> None:
        """Another angle map: arrows along the light's angle of the last one
        (or 90° from it) lie along that of the new one. From axes to
        directions, or back: they start as new arrows on that map."""
        shown = ArrowMapSettings.from_dict(window.arrow_map_settings or {})
        item = self.experiment.get(window.item_id)
        if (
            shown.angle_item_id != settings.angle_item_id and item is not None
            and (self._directions_shown(shown) or self._directions_shown(settings))
        ):
            settings = self._arrows_of_another_map(item, window, settings)
        elif shown.angle_item_id != settings.angle_item_id:
            settings = self._carried_over(
                settings, self._light_directions(shown), self._light_directions(settings), (0.0, 90.0)
            )
        self._apply_arrow_map(window, settings)

    def _arrows_of_another_map(self, item, window, settings: ArrowMapSettings) -> ArrowMapSettings:
        """``settings`` with the period, the weight and the directions that new
        arrows of their angle map start with."""
        choices = self._arrow_map_choices(window)[1]
        start = self._map_settings(item, window, settings.angle_item_id, choices)
        return replace(
            settings, period=start.period, weight_item_id=start.weight_item_id,
            anticlockwise=start.anticlockwise, offset=start.offset,
        )

    def _direction_map_note(self, window, settings: ArrowMapSettings) -> tuple[str, str]:
        """(note, link) for arrows of a map of directions: what is wrong with
        them, or ("", "")."""
        angle, shown = self.experiment.get(settings.angle_item_id), self.experiment.get(window.item_id)
        weight = self.experiment.get(settings.weight_item_id)
        for other, what in ((shown, "this image"), (weight, "its weight map")):
            if other is None or other.stack is None or other is angle:
                continue
            if maps_lie_alike(angle.stack, other.stack) is False:
                return f"⚠ The angle map lies turned against {what}.", ""
        if settings.period != 360:
            return "⚠ This map holds directions: 180° takes opposite ones for the same.", MATCH_MAP_LINK
        needed, wheel = self._unturned_directions(settings), self._window_wheel_directions(window)
        if needed is None:
            return place_note(angle.stack), ""
        if not same_directions((bool(settings.anticlockwise), float(settings.offset)), needed):
            sense = "Anticlockwise" if needed[0] else "Anticlockwise off"
            return f"⚠ These arrows need Offset {degrees_text(needed[1])} and {sense}.", MATCH_MAP_LINK
        if wheel is not None and not same_directions(wheel, needed):
            return (
                "⚠ The color wheel does not show them: it needs Colorwheel rotation "
                f"{degrees_text(needed[1])}."
                if needed[0] and wheel[0] else "⚠ The color wheel does not show them: delete it and add a new one."
            ), ""
        return "", ""

    def _angle_map_note(self, window, settings: ArrowMapSettings) -> str | None:
        """What is wrong with the arrows of ``settings`` on this window, as
        far as the datasets' histories say: that the angle map lies turned
        against the image or its weight map, that its values are a fit's phase, or that its
        image shows the lab mirrored. "" when the arrows lie along the light's
        angle all the same (offset and sense set by hand for such a map);
        None when there is nothing to say (of an image that is only not
        turned to the lab: _unturned_note)."""
        angle, shown = self.experiment.get(settings.angle_item_id), self.experiment.get(window.item_id)
        if angle is None or angle.stack is None:
            return None
        record = fit_record(angle.stack)
        source = (record or {}).get("source")
        fitted = source.get("item_id") if isinstance(source, dict) else None
        if shown is not None and shown.stack is not None:
            if shown.item_id != fitted:
                turned = lie_alike(angle.stack, shown.stack) is False
            else:  # a fit's maps lie as its stack did then, whatever its history knows
                then, now = recorded_frame(source.get("snapshot_attrs") or {}), image_frame(shown.stack)
                turned = then is not None and now is not None and not then.agrees(now)
            if turned:
                return "⚠ The angle map lies turned against this image."
        weight = self.experiment.get(settings.weight_item_id)
        if weight is not None and weight.stack is not None and maps_lie_alike(angle.stack, weight.stack) is False:
            return "⚠ The angle map lies turned against its weight map."
        meaning, directions = k2_meaning(angle.stack), value_directions(angle.stack)
        if is_joined_phase(angle.stack):
            return "⚠ Made of a fit's phase, which need not be the light's angle. Fit the stack again."
        if not meaning or (meaning == "angle" and (directions is None or directions[0])):
            return None
        if directions is not None:
            # A phase stands for either end of the wave, 90° apart.
            for end in (0.0, 90.0) if meaning == "phase" else (0.0,):
                if self._arrows_follow(settings, (directions[0], directions[1] + end), 180.0):
                    return ""
        if meaning == "phase":
            return "⚠ This is a fit's phase, not the light's angle. Fit the stack again."
        return "⚠ This map is not in the lab: its angles are not the directions seen. Fit the stack again."

    def _unturned_note(self, window, settings: ArrowMapSettings) -> tuple[str, str]:
        """(note, link) for the arrows of ``settings`` when the image of
        their angle map is not turned to the lab: what they need, or what the
        window's color wheel does, when one does not show the map's
        directions. ("", "") when both do, and for every other map."""
        needed, wheel = self._unturned_directions(settings), self._window_wheel_directions(window)
        if needed is None:
            return "", ""
        if not self._along_either_end((bool(settings.anticlockwise), float(settings.offset)), needed):
            return (
                "⚠ This image is not turned to the lab: its arrows need Offset "
                f"{degrees_text(needed[1])} and Anticlockwise."
            ), MATCH_MAP_LINK
        if wheel is not None and not self._along_either_end(wheel, needed):
            return (
                "⚠ The color wheel does not show them: it needs Colorwheel rotation "
                f"{degrees_text(needed[1])}."
            ), ""
        return "", ""

    def _match_arrow_map(self, window) -> None:
        """The status's link: the arrows take the directions it speaks of,
        the wheel's, or those an image that is not turned to the lab needs."""
        dialog = self._arrow_map_dialog_for(window)
        if dialog is None:
            return
        directions = (
            self._unturned_directions(dialog.settings())
            if dialog.status_link == MATCH_MAP_LINK
            else self._window_wheel_directions(window)
        )
        if directions is None:
            return
        settings = replace(
            dialog.settings(), anticlockwise=directions[0], offset=directions[1]
        )
        if self._directions_shown(settings):
            settings.period = 360
        dialog.set_settings(settings)
        self._apply_arrow_map(window, settings)

    def _show_arrow_map_status(
        self, window, dialog, settings: ArrowMapSettings, lines=None, *, wheel_note: bool = True
    ) -> None:
        """The dialog's status: ``lines`` (or the last ones), and, when
        arrows are drawn (``wheel_note``), a note if their angle map does not
        fit (_angle_map_note), or if they do not follow the window's color
        wheel; with a link where that sets them right."""
        if lines is not None:
            dialog.status_lines = list(lines)
            dialog.status_wheel_note = wheel_note
        lines = list(dialog.status_lines)
        if dialog.status_wheel_note and self._directions_shown(settings):
            note, link = self._direction_map_note(window, settings)
            dialog.set_status("\n".join([*lines, note] if note else lines), link=link)
            return
        note = self._angle_map_note(window, settings) if dialog.status_wheel_note else None
        if note is not None:
            dialog.set_status("\n".join([*lines, note] if note else lines))
            return
        note, link = self._unturned_note(window, settings) if dialog.status_wheel_note else ("", "")
        if note:
            dialog.set_status("\n".join([*lines, note]), link=link)
            return
        angle = self.experiment.get(settings.angle_item_id) if dialog.status_wheel_note else None
        if angle is not None and angle.stack is not None and zero_of_the_lab(angle.stack):
            lines.append(zero_of_the_lab(angle.stack))
        elif angle is not None and angle.stack is not None and lost_note(angle.stack):
            lines.append(lost_note(angle.stack))
        directions = self._window_wheel_directions(window) if dialog.status_wheel_note else None
        if directions is None or self._arrows_follow(settings, directions, float(settings.period)):
            light = self._light_directions(settings) if dialog.status_wheel_note and directions is None else None
            if light == (True, 0.0) and not any(
                self._arrows_follow(settings, (True, end), 180.0) for end in (0.0, 90.0)
            ):
                # Offset and sense are the user's to set: said, not warned of.
                lines.append("Not along the light's angle: for that, Offset 0 and Anticlockwise.")
            dialog.set_status("\n".join(lines))
            return
        lines.append("⚠ The arrows do not lie as the color wheel shows.")
        dialog.set_status("\n".join(lines), link=MATCH_WHEEL_LINK)

    @staticmethod
    def _is_xmld_map(angle) -> bool:
        """An XMLD fit's angle (or phase) map, by its record or its name."""
        return is_xmld_k2_map(angle.stack) or _k2_stem(angle.name) is not None

    def _own_weight(self, angle) -> tuple[str, str]:
        """The map that new arrows of ``angle`` are weighted by: the amplitude
        of its XMLD fit (by its name, ``<source>_xmld_amplitude``, where the
        two have no record), or the size of its directions. "" and a sentence
        when none is known to belong to it."""
        directions = is_direction_map(angle.stack)
        found, why = partner_of(
            angle, SIZE if directions else "XMLD amplitude", self.experiment.items(),
            named=f"{_k2_stem(angle.name)}xmld_amplitude",
        )
        if found is not None:
            return found.item_id, ""
        what = "map of their size" if directions else "amplitude map of this fit"
        return "", {
            "none": f"No {what} was found",
            "size": f"The {what} has more or fewer pixels than {angle.name}",
            "turned": f"The {what} lies turned against {angle.name}",
            "several": f"There is more than one {what}",
        }[why] + ": every pixel counts the same."

    def _no_weight_note(self, settings: ArrowMapSettings) -> str:
        """That arrows without a weight had none to start with."""
        angle = self.experiment.get(settings.angle_item_id)
        if settings.weight_item_id or not (is_direction_map(angle.stack) or self._is_xmld_map(angle)):
            return ""
        return self._own_weight(angle)[1]  # ("": there is one, and the user wants none)

    def _angle_evidence(self, item) -> int:
        """How sure it is that a dataset holds angles: 2 by its units, or as
        the angle (or phase) map of an XMLD fit; 1 by its name; 0 not. A
        fit's other maps do not, though the amplitude of an "angle_scan" is
        named so, nor do values beyond a whole turn."""
        if item.stack is None:
            return 0
        operation = self._xmld_fit_operation(item)
        if isinstance(operation, dict):
            return 2 if operation.get("output_quantity") in XMLD_K2_QUANTITIES else 0
        if _units_of(item):
            return 2
        if "±" in str(item.stack.data_array.attrs.get("units", "") or ""):
            return 0  # how well a direction is known, no direction
        if not any(word in item.name.casefold() for word in _ANGLE_WORDS):
            return 0
        values = np.asarray(item.stack.data[0])
        finite = values[np.isfinite(values)]
        return int(finite.size == 0 or float(np.abs(finite).max()) <= 360.0)

    # -------------------------------------------------------- the arrows
    def _arrow_map_layer(self, source, window) -> int:
        """The layer of ``source`` the arrows of ``window`` take: the one the
        window shows when it shows that dataset, or one with as many layers
        (of one scanned the other way, the layer at the same field or energy)."""
        try:
            index = int(window.current_index)
        except (RuntimeError, AttributeError):
            index = 0
        n_images = source.stack.n_images
        if source.item_id == window.item_id or n_images == window.stack.n_images:
            return int(source.stack.layers_along(window.stack)[min(max(index, 0), n_images - 1)])
        return 0

    def _arrow_map_layers_note(self, window, settings: ArrowMapSettings) -> str:
        """That the arrows do not follow the window's layers, as a map of
        several layers has not as many (_arrow_map_layer takes the first), or
        its chunks, as 4D data has not as many (stack_beside takes the one it shows)."""
        shown = window.stack.n_images
        for what, item_id in (("angle", settings.angle_item_id), ("weight", settings.weight_item_id)):
            source = self.experiment.get(item_id) if item_id and item_id != window.item_id else None
            if source is not None and source.stack is not None and source.stack.n_images not in (1, shown):
                return f"⚠ The {what} map has {source.stack.n_images} layers, this image {shown}: its layer 0 is used."
            if source is not None and source.is_4d and source.stack_beside(window.stack) is source.stack:
                return f"⚠ The {what} map has other chunks than this image: its {source.stack.chunk_info.text()} is used."
        return ""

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
        layer = self._arrow_map_layer(angle, window)
        # (Of 4D data the window's chunk: a figure's panel shows one of its own.)
        angle_stack = angle.stack_beside(window.stack)
        # (the unit of the layer shown: it was guessed from the first one)
        values = angle_stack.along(window.stack).data[layer]
        if _units_of(angle) == "mrad":
            degrees = np.asarray(values, dtype=np.float64) / one_degree((), "mrad")
        else:
            degrees = to_degrees(values, self._arrow_map_unit(angle_stack, layer))
        weight = None
        if settings.weight_item_id:
            source = self.experiment.get(settings.weight_item_id)
            if source is None or source.stack is None or tuple(source.stack.shape2d) != degrees.shape:
                raise ValueError("The weight map is gone, or does not have the window's pixels.")
            weight = np.asarray(
                source.stack_beside(window.stack).along(window.stack).data[self._arrow_map_layer(source, window)],
                dtype=np.float64,
            )
            if source.stack.data_array.attrs.get("quantity") == "XMLD amplitude" and not (weight > 0).any():
                # The constraint K1 <= 0: its size counts, or no arrow was
                # drawn. Not where K1 has both signs: K2 is 90° off then where
                # it is negative, and those pixels stay left out.
                weight = -weight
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
        # (As athina draws the image: a reversed one shows its arrows in a mirror.)
        leftwards, downwards = window.viewer.look.usually_turned
        return arrows_of(
            blocks,
            settings,
            pixel=pixel_size(window.stack.x_coords, window.stack.y_coords),
            y_down=downwards,
            x_right=not leftwards,
            as_map=self._directions_shown(settings),
        )

    def _apply_arrow_map(self, window, settings: ArrowMapSettings) -> None:
        """Draw the arrows of ``settings`` on ``window`` and say how many."""
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None:
            dialog.set_image_shape(*window.stack.shape2d, self._arrow_map_turned(window))
            if dialog.settings() != settings:
                # Drawn from elsewhere (a saved graph, the layout): the
                # dialog shows these, or its next change would put back its
                # own.
                dialog.set_settings(settings)
        window.arrow_map_along = self._light_directions(settings), self._window_wheel_directions(window)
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
            lines = self._arrow_map_status(arrows, blocks, settings, self._arrow_map_turned(window))
            angle = self.experiment.get(settings.angle_item_id)
            notes = (
                self._arrow_map_layers_note(window, settings),
                self._arrow_map_unit_note(angle, window),
                self._no_weight_note(settings),
            )
            self._show_arrow_map_status(window, dialog, settings, lines + [note for note in notes if note])

    @staticmethod
    def _arrow_map_turned(window) -> tuple[bool, bool]:
        """Whether the window's x and y run from high to low: it shows low
        values at the left and the top, so the first pixel stored is not at
        its top left."""
        return tuple(
            coords.size > 1 and bool(coords[-1] < coords[0])
            for coords in (window.stack.x_coords, window.stack.y_coords)
        )

    @staticmethod
    def _arrow_map_status(
        arrows, blocks, settings: ArrowMapSettings, turned=(False, False)
    ) -> list[str]:
        """Short lines (the dialog has room for four): arrows drawn and
        blocks hidden, and the pixels off the grid at each side of the
        image as shown (``turned``: _arrow_map_turned)."""
        first = f"{arrows.count} arrows"
        if arrows.hidden:
            why = f"uniformity < {settings.threshold:.2f} or few pixels" if settings.hide else "too few pixels"
            first += f" · {arrows.hidden} blocks hidden ({why})"
        lines = [first + "."]
        left, top = blocks.offset
        right, bottom = blocks.left_out
        if turned[0]:
            left, right = right, left
        if turned[1]:
            top, bottom = bottom, top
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
        # By the user: the arrows stay where they are.
        window.arrow_map_along = window.arrow_map_along[0], self._window_wheel_directions(window)
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None and window.arrow_map_settings:
            self._show_arrow_map_status(window, dialog, dialog.settings())

    def _refresh_arrow_map(self, window) -> None:
        try:
            settings = window.arrow_map_settings
        except RuntimeError:  # closed
            return
        if settings:
            # Their map was turned (Rotate by FoVRot, its undo), or an older
            # color wheel with it: so are arrows that lay along them.
            settings = ArrowMapSettings.from_dict(settings)
            light, wheel = window.arrow_map_along
            turned = self._turned_along(settings, light)
            if turned is settings:
                turned = self._carried_over(settings, wheel, self._window_wheel_directions(window))
            self._apply_arrow_map(window, turned)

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
            if suffix == "angle":
                # Still angles of the same map, as after binning: with its
                # history, arrows and a wheel on it know how the image lies
                # (a fit whose FoVRot was left to them: they were 25° off),
                # and that θ and θ + 180° are one. Of a stack: of the layer.
                of = angle.stack
                if of.n_images > 1 or angle.is_4d:
                    of = select_stack_layers(of, [self._arrow_map_layer(angle, window)], source_name=angle.name)
                kept = deepcopy(dict(of.data_array.attrs))
                keep_drawing_keys(kept)
                data.attrs = {**kept, **data.attrs}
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
        text = csv_text(
            blocks,
            settings,
            x_units=window.stack.axis_units("x") or "px",
            y_units=window.stack.axis_units("y") or "px",
        )
        destination = save_csv(
            self, "Export arrow map", f"{angle.name}_arrows",
            lambda path: path.write_text(text, encoding="utf-8"),
        )
        if destination is not None:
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
        window.viewer.replace_drawing(
            window.viewer.drawing_layer.records() + drawing_records(arrows, settings)
        )
        window.clear_arrow_map()
        dialog = self._arrow_map_dialog_for(window)
        if dialog is not None:
            focus = dialog.focusWidget()
            if focus is not None:
                # On the Mac the button does not take the focus: Undo took
                # back the typing in a number box, never the copy.
                focus.clearFocus()
            dialog.show_message(
                f"{arrows.count} arrows are now drawing objects (Edit > Undo takes "
                "them back); change a setting to draw an arrow map again."
            )
