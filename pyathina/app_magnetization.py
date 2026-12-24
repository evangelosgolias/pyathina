"""Magnetism > Magnetization Map…: opens the window
(:mod:`pyathina.magnetization_window`) on the two stacks selected in the Data
Browser, or on those of a saved map with its settings, and saves its maps as
datasets in a folder. MainWindow takes these methods from
:class:`MagnetizationMixin`."""

from __future__ import annotations

from dataclasses import replace

from PyQt6 import sip
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.image_laying import CLEAR
from pyathina.magnetization_map import (
    FOLDER,
    OPERATION,
    MagnetizationMap,
    Refused,
    Settings,
    azimuths_of,
    call_of,
    fingerprint,
    saved_maps,
    settings_from,
)
from pyathina.magnetization_window import MagnetizationContext, MagnetizationWindow
from pyathina.models import ImageStack
from pyathina.operands import history_in
from pyathina.operation_dialogs import XMCDSourceDialog
from pyathina.window_placement import place_beside
from pyathina.xmld_angle import lab_start

TITLE = "Magnetization Map"
# What the last maps that were saved had: the next ones start with it.
LIGHT_KEY, GRAZING_KEY, ALONG_KEY, WAY_KEY = (f"magnetization_map/{name}" for name in ("light", "grazing", "along", "way"))


class MagnetizationMixin:
    """The magnetization map's side of MainWindow (``self`` is the main window)."""

    def _init_magnetization(self) -> None:
        self.magnetization_windows: list[MagnetizationWindow] = []

    def open_magnetization_map(self) -> None:
        """For two stacks, or the stacks and the settings of a saved map."""
        items = [item for item in map(self.experiment.get, self.workspace.selected_item_ids()) if item is not None]
        record = self._magnetization_record(items[0]) if len(items) == 1 else None
        if record is not None:
            self._open_saved_magnetization_map(items[0], record)
            return
        if len(items) != 2 or not all(item.is_image for item in items):
            QMessageBox.information(
                self, TITLE,
                "Select two stacks in the Data Browser: the images of one helicity and those of the other, each with a layer for "
                "every azimuth of the sample. Or select a map that you saved, to see it again.",
            )
            return
        dialog = XMCDSourceDialog(items, title=TITLE, parent=self, names=self.experiment.list_names(items))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        first, second = map(self.experiment.get, dialog.source_ids())
        if first is None or second is None or first is second:
            QMessageBox.warning(self, TITLE, "w1 and w2 must be two datasets.")
            return
        self._show_magnetization_window(first, second)

    @staticmethod
    def _magnetization_record(item: ExperimentItem) -> dict | None:
        """The step of a saved map's history that made it."""
        if not item.is_image:
            return None
        steps = history_in(item.full_stack.data_array.attrs)
        return next((step for step in reversed(steps) if step.get("operation") == OPERATION), None)

    def _open_saved_magnetization_map(self, item: ExperimentItem, record: dict) -> None:
        found = [self.experiment.get(str(record["sources"][name].get("item_id", ""))) for name in ("w1", "w2")]
        gone = [
            str(record["sources"][name].get("name") or name) for name, source in zip(("w1", "w2"), found)
            if source is None or not source.is_image
        ]
        if gone:
            QMessageBox.information(
                self, TITLE, f"{item.name} was made of datasets that are no longer in this experiment: {' and '.join(gone)}.",
            )
            return
        changed = [
            source.name for name, source in zip(("w1", "w2"), found)
            if fingerprint(source.full_stack) != record["sources"][name].get("fingerprint")
        ]
        remark = f"{' and '.join(changed)} changed since {item.name} was saved: look at the rectangles." if changed else ""
        self._show_magnetization_window(*found, settings_from(record), remark)

    def _show_magnetization_window(
        self, first: ExperimentItem, second: ExperimentItem, given: Settings | None = None, remark: str = "",
    ) -> None:
        if given is None:  # one of these datasets that is open already comes to the front
            for window in self.magnetization_windows:
                if window.source_ids == (first.item_id, second.item_id) and not window.is_outdated:
                    window.raise_()
                    window.activateWindow()
                    return
        # As they are now: what is done with the datasets meanwhile must not come into the calculation.
        w1, w2 = (item.full_stack.copy(deep=True) for item in (first, second))
        start = None if first.is_4d else lab_start(w1)  # (4D data are refused below)
        if given is None:
            given = self._first_magnetization_settings(w1, w2, start)
            note, warning = ("", False) if start is None else (start.note, start.warning)
            if start is not None and start.done:
                note = "Turned to the lab already."
        else:
            note, warning = "as it was saved", False
        ids = first.item_id, second.item_id
        context = MagnetizationContext(
            sources=lambda: tuple(None if item is None else item.full_stack for item in map(self.experiment.get, ids)),
            names=lambda: self._magnetization_names(ids),
            save=lambda result: self._save_magnetization_maps(window, result),
            to_console=lambda settings: self._magnetization_to_console(settings, ids),
        )
        try:
            window = MagnetizationWindow(
                w1, w2, replace(given, way_before=self._magnetization_memory().way_before), context,
                fov_note=note, fov_warning=warning, remark=remark, parent=self,
            )
        except Refused as refused:
            QMessageBox.warning(self, TITLE, str(refused))
            return
        window.source_ids = ids
        window.closed.connect(self._forget_magnetization_window)
        self.magnetization_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _magnetization_names(self, ids: tuple[str, str]) -> tuple[str, str]:
        return tuple("" if item is None else item.name for item in map(self.experiment.get, ids))

    def _magnetization_to_console(self, settings: Settings, ids: tuple[str, str]) -> None:
        items = [item for item in map(self.experiment.get, ids) if item is not None]
        if len(items) == 2:
            self._macro_to_console(call_of(settings, *(self._macro_dataset(item).written for item in items)))

    def _magnetization_memory(self) -> Settings:
        """The light as it was for the maps that were saved last."""
        read = lambda key, otherwise: self.settings.value(key, otherwise)
        try:
            known = Settings(
                light=float(read(LIGHT_KEY, Settings.light)), grazing=float(read(GRAZING_KEY, Settings.grazing)),
                along=str(read(ALONG_KEY, "true")).casefold() == "true", way_before=int(read(WAY_KEY, 0)),
            )
            known.check(0, (0, 0))
        except (TypeError, ValueError):  # settings edited by hand
            return Settings()
        return known

    def _first_magnetization_settings(self, w1: ImageStack, w2: ImageStack, start) -> Settings:
        """What the window starts with: the azimuths of the z axis, how the
        images lie by their history, and the light of the last maps."""
        lying = {} if start is None else {
            "fov_rotation": 0.0 if start.asks else start.turn.fov_rotation, "flip_y": start.turn.flip_y, "lab": not start.asks,
        }
        return replace(self._magnetization_memory(), azimuths=azimuths_of(w1) or azimuths_of(w2), **lying)

    def _save_magnetization_maps(self, window: MagnetizationWindow, result: MagnetizationMap) -> str:
        """The maps in a new folder of the current one; what became of them."""
        first, second = map(self.experiment.get, window.source_ids)
        sources = {"w1": self._xmcd_source_metadata(first), "w2": self._xmcd_source_metadata(second)}
        maps = saved_maps(result, window.w1, sources)
        parent = self.experiment.current_folder_id
        taken = {folder.name.casefold() for folder in self.experiment.folders(parent)}
        name, number = f"{first.name}_{FOLDER}", 2
        while name.casefold() in taken:
            name, number = f"{first.name}_{FOLDER} {number}", number + 1
        folder = self.experiment.create_folder(name, parent_id=parent)
        saved = []
        for key, stack in maps.items():
            stack.name = f"{first.name}_m_{key}"
            # (Not as derived images: these lose the drawing of their source, here the light's arrows.)
            saved.append(self.experiment.add_stack(stack, name=stack.name, kind="magnetization map", parent_id=folder.folder_id))
        self._refresh_browser(select_id=saved[0].item_id)
        self._mark_experiment_dirty(OPERATION)
        settings, laying = result.settings, result.laid.laying
        for key, value in ((LIGHT_KEY, settings.light), (GRAZING_KEY, settings.grazing), (ALONG_KEY, settings.along)):
            self.settings.setValue(key, value)
        if laying.clear >= CLEAR:  # (else it was only taken as typed)
            self.settings.setValue(WAY_KEY, laying.sense)
        said = f"Saved {len(maps)} maps in {self.experiment.folder_path(folder.folder_id)}."
        self.statusBar().showMessage(said)
        return said

    def _forget_magnetization_window(self, window: MagnetizationWindow) -> None:
        if window in self.magnetization_windows:
            self.magnetization_windows.remove(window)

    def _magnetization_sources_changed(self, item_ids=None) -> None:
        """Datasets came, went or were renamed, or these had their values changed."""
        for window in list(self.magnetization_windows):
            if not sip.isdeleted(window) and (item_ids is None or not item_ids.isdisjoint(window.source_ids)):
                window.sources_changed(thoroughly=item_ids is not None)
