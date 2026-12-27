"""Analysis > Magnetism > Magnetization Map…: opens the window
(:mod:`pyathina.magnetization_window`) on the stack of XMCD images selected in
the Data Browser, or on that of a saved map with its settings, and saves its
maps as datasets in a folder. MainWindow takes these methods from
:class:`MagnetizationMixin`."""

from __future__ import annotations

from dataclasses import replace

from PyQt6 import sip
from PyQt6.QtWidgets import QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.magnetization_map import (
    FOLDER,
    OPERATION,
    SOURCE,
    MagnetizationMap,
    Refused,
    Settings,
    call_of,
    check_stack,
    directions_of,
    fingerprint,
    saved_maps,
    settings_from,
)
from pyathina.magnetization_window import MagnetizationContext, MagnetizationWindow
from pyathina.operands import history_in
from pyathina.window_placement import place_beside

TITLE = "Magnetization Map"
# What the last maps that were saved had: the next ones start with it.
GRAZING_KEY, ALONG_KEY = (f"magnetization_map/{name}" for name in ("grazing", "along"))


class MagnetizationMixin:
    """The magnetization map's side of MainWindow (``self`` is the main window)."""

    def _init_magnetization(self) -> None:
        self.magnetization_windows: list[MagnetizationWindow] = []

    def open_magnetization_map(self) -> None:
        """For a stack of XMCD images, or the stack and the settings of a saved map."""
        items = [item for item in map(self.experiment.get, self.workspace.selected_item_ids()) if item is not None]
        if len(items) != 1 or not items[0].is_image:
            QMessageBox.information(
                self, TITLE,
                "Select one stack in the Data Browser: finished XMCD images that lie on each other, with a layer for "
                "each direction of the light. Or select a map that you saved, to see it again.",
            )
            return
        steps = history_in(items[0].full_stack.data_array.attrs)
        record = next((step for step in reversed(steps) if step.get("operation") == OPERATION), None)
        if record is None:
            self._show_magnetization_window(items[0])
        else:
            self._open_saved_magnetization_map(items[0], record)

    def _open_saved_magnetization_map(self, item: ExperimentItem, record: dict) -> None:
        try:
            settings = settings_from(record)
        except Refused as refused:
            QMessageBox.information(self, TITLE, str(refused))
            return
        kept = record["sources"][SOURCE]
        source = self.experiment.get(str(kept.get("item_id", "")))
        if source is None or not source.is_image:
            QMessageBox.information(
                self, TITLE,
                f"{item.name} was made of a dataset that is no longer in this experiment: {kept.get('name') or SOURCE}.",
            )
            return
        now, then = source.full_stack.n_images, len(settings.directions)
        if now != then:
            QMessageBox.information(
                self, TITLE,
                f"{source.name} has {now} layers now, and had {then} when {item.name} was made. Select "
                f"{source.name} for a new map.",
            )
            return
        changed = fingerprint(source.full_stack) != kept.get("fingerprint")
        remark = f"{source.name} changed since {item.name} was saved." if changed else ""
        self._show_magnetization_window(source, settings, remark)

    def _show_magnetization_window(
        self, source: ExperimentItem, given: Settings | None = None, remark: str = "",
    ) -> None:
        if given is None:  # one of this dataset that is open already comes to the front
            for window in self.magnetization_windows:
                if window.source_id == source.item_id and not window.is_outdated:
                    window.raise_()
                    window.activateWindow()
                    return
        item_id = source.item_id
        context = MagnetizationContext(
            source=lambda: None if (item := self.experiment.get(item_id)) is None else item.full_stack,
            name=lambda: "" if (item := self.experiment.get(item_id)) is None else item.name,
            save=lambda result: self._save_magnetization_maps(window, result),
            to_console=lambda settings: self._magnetization_to_console(settings, item_id),
        )
        try:
            check_stack(source.full_stack)
            # As it is now: what is done with the dataset meanwhile must not come into the calculation.
            xmcd = source.full_stack.copy(deep=True)
            if given is None:
                given = self._first_magnetization_settings(directions_of(xmcd) or (None,) * xmcd.n_images)
            window = MagnetizationWindow(xmcd, given, context, remark=remark, parent=self)
        except Refused as refused:
            QMessageBox.warning(self, TITLE, str(refused))
            return
        window.source_id = item_id
        window.closed.connect(self._forget_magnetization_window)
        self.magnetization_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _magnetization_to_console(self, settings: Settings, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is not None:
            self._macro_to_console(call_of(settings, self._macro_dataset(item).written))

    def _first_magnetization_settings(self, directions: tuple[float | None, ...]) -> Settings:
        """With the light as it was for the maps that were saved last."""
        first = Settings(directions=directions)
        try:
            grazing = float(self.settings.value(GRAZING_KEY, Settings.grazing))
            along = str(self.settings.value(ALONG_KEY, "true")).casefold() == "true"
            known = replace(first, grazing=grazing, along=along)
            replace(known, directions=(0.0, 120.0, 240.0)).check(3)
        except (TypeError, ValueError):  # settings edited by hand
            return first
        return known

    def _save_magnetization_maps(self, window: MagnetizationWindow, result: MagnetizationMap) -> str:
        """The maps in a new folder of the current one; what became of them."""
        source = self.experiment.get(window.source_id)
        maps = saved_maps(result, window.xmcd, self._xmcd_source_metadata(source))
        parent = self.experiment.current_folder_id
        taken = {folder.name.casefold() for folder in self.experiment.folders(parent)}
        name, number = f"{source.name}_{FOLDER}", 2
        while name.casefold() in taken:
            name, number = f"{source.name}_{FOLDER} {number}", number + 1
        folder = self.experiment.create_folder(name, parent_id=parent)
        saved = []
        for key, stack in maps.items():
            stack.name = f"{source.name}_m_{key}"
            saved.append(self.experiment.add_stack(
                stack, name=stack.name, kind="magnetization map", parent_id=folder.folder_id,
            ))
        self._refresh_browser(select_id=saved[0].item_id)
        self._mark_experiment_dirty(OPERATION)
        self.settings.setValue(GRAZING_KEY, result.settings.grazing)
        self.settings.setValue(ALONG_KEY, result.settings.along)
        said = f"Saved {len(maps)} maps in {self.experiment.folder_path(folder.folder_id)}."
        self.statusBar().showMessage(said)
        return said

    def _forget_magnetization_window(self, window: MagnetizationWindow) -> None:
        if window in self.magnetization_windows:
            self.magnetization_windows.remove(window)

    def _magnetization_sources_changed(self, item_ids=None) -> None:
        """Datasets came, went or were renamed, or these had their values changed."""
        for window in list(self.magnetization_windows):
            if not sip.isdeleted(window) and (item_ids is None or window.source_id in item_ids):
                window.source_changed(thoroughly=item_ids is not None)
