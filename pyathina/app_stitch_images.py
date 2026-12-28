"""The Stitch Images window's side of the Data Browser: Image > Stitch Images
opens :class:`pyathina.stitch_images_window.StitchImagesWindow` on the images selected, or
on the layers of one stack, or on the pieces of a saved map as they lay, and
Save Image makes the datasets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    append_operation_name,
)
from pyathina.layer_places import layers_record, place_now
from pyathina.operands import history_in
from pyathina.preferences import Preferences
from pyathina.spectrum_sets import in_name_order
from pyathina.stitch_images_window import OtherSet, Request, Source, Start, StitchImagesWindow
from pyathina.stitching import FACTOR, LINEAR, MEASURED, OFFSET, NotStitched, energies_note, map_of, record_of
from pyathina.window_placement import place_beside

TITLE = "Stitch Images"
OPERATION = "stitch_images"


class StitchImagesMixin:
    """MainWindow's Stitch Images windows."""

    def _init_stitching(self) -> None:
        self.stitch_images_windows: list[StitchImagesWindow] = []

    def _pieces_selected(self) -> list[Source]:
        """The images selected in the Data Browser, in the order of their
        names, with the layer their windows show; or the layers of one stack."""
        items = [item for item in map(self._overlay_item, self.workspace.selected_item_ids()) if item is not None]
        if not items and self._overlay_item(self.active_window_id) is not None:
            items = [self._overlay_item(self.active_window_id)]
        if len(items) == 1:
            return [Source(items[0].item_id, layer) for layer in range(items[0].stack.n_images)]
        items = in_name_order(items)
        return [Source(item.item_id, self._rgb_composite_layer(item)) for item in items]

    def stitch_images(self) -> None:
        """One large map of neighbouring regions (Image > Stitch Images)."""
        sources, start = self._pieces_selected(), None
        if len({source.item_id for source in sources}) == 1:
            saved = self._saved_map(sources[0].item_id)
            if saved is not None:
                sources, start = saved
        if len(sources) < 2:
            QMessageBox.information(
                self, TITLE,
                "Select the images of neighbouring regions in the Data Browser, two or more, or one stack whose layers "
                "are the pieces.",
            )
            return
        window = next((one for one in self.stitch_images_windows if one.sources == tuple(sources)), None)
        if window is None or start is not None:
            try:
                window = StitchImagesWindow(
                    sources, self,
                    # Opening a file replaces self.experiment: look it up each time.
                    item_for=self._overlay_item,
                    names_for=self._piece_names,
                    other_sets=self._other_sets,
                    run=lambda work, title: self._layers_with_progress(
                        self._piece_stack(window.sources[0].item_id), lambda _stack, progress: work(progress), title,
                        "Nothing was moved.",
                    ),
                    save=self._save_maps,
                    order=lambda: Preferences.load(self.settings).interpolation_order,
                    mean_sigma=lambda: str(self._image_display_defaults().get("contrast_mode", "")) != "auto",
                    start=start,
                )
            except NotStitched as error:
                QMessageBox.warning(self, TITLE, str(error))
                return
            window.closed.connect(self._forget_stitching)
            self.stitch_images_windows.append(window)
            place_beside(window, self)
        window.show()
        window.raise_()
        window.activateWindow()

    def _forget_stitching(self, window) -> None:
        self.stitch_images_windows = [one for one in self.stitch_images_windows if one is not window]

    def _refresh_stitching(self, item_ids=None) -> None:
        """Datasets came, went or have other names; or (``item_ids``) these
        have other values."""
        for window in list(self.stitch_images_windows):
            if item_ids is None:
                window.experiment_changed()
            else:
                window.data_changed(item_ids)

    def _piece_stack(self, item_id: str):
        item = self._overlay_item(item_id)
        return None if item is None else item.stack

    def _piece_names(self, sources: Sequence[Source]) -> list[str]:
        ids = list(dict.fromkeys(source.item_id for source in sources))
        items = {item_id: self.experiment.get(item_id) for item_id in ids}
        there = [item for item in items.values() if item is not None]
        names = dict(zip((item.item_id for item in there), self.experiment.list_names(there)))
        of_one = len(ids) == 1 and len(sources) > 1
        return [
            f"layer {source.layer}" if of_one else names.get(source.item_id, "A piece") for source in sources
        ]

    def _other_sets(self, sources: Sequence[Source]) -> list[OtherSet]:
        """What has as many pieces of the same size as a window."""
        if any(self._piece_stack(source.item_id) is None for source in sources):
            return []
        shapes = [self._piece_stack(source.item_id).shape2d for source in sources]
        ids, found = [source.item_id for source in sources], []
        counts = {self._piece_stack(item_id).n_images for item_id in ids}
        if len(set(ids)) == len(ids) and len(counts) == 1 and counts != {1}:
            found.append(OtherSet(f"Every layer of the pieces ({counts.pop()})", None))
        selected = [source for source in self._pieces_selected() if source.item_id not in ids]
        if len({source.item_id for source in selected}) == len(sources) and [
            self._piece_stack(source.item_id).shape2d for source in selected
        ] == shapes:
            names = self._piece_names(selected)
            found.append(OtherSet(f"Selected: {names[0]} to {names[-1]}", tuple(selected)))
        stacks = [
            item for item in self._overlay_images()
            if item.item_id not in ids and item.stack.n_images == len(sources) and set(shapes) == {item.stack.shape2d}
        ]
        for item, name in zip(stacks, self.experiment.list_names(stacks)):
            found.append(OtherSet(name, tuple(Source(item.item_id, layer) for layer in range(len(sources)))))
        return found

    # -------------------------------------------------------------------- saving
    def _save_maps(self, requests: list[Request]) -> str:
        """The maps as datasets in the current folder; what became of them."""
        made, apart = [], ""
        for request in requests:
            ids = list(dict.fromkeys(source.item_id for source in request.sources))
            items = [self._overlay_item(item_id) for item_id in ids]
            if any(item is None for item in items):
                raise NotStitched("A piece is no longer in the experiment.")
            stacks = [self._piece_stack(source.item_id) for source in request.sources]
            layers = None if request.every_layer else [source.layer for source in request.sources]
            names = self._piece_names(request.sources)
            result = self._layers_with_progress(
                stacks[0],
                lambda _stack, progress: map_of(
                    stacks, layers, request.places, names, **request.settings, progress=progress
                ),
                "Save Image", "Nothing was saved.",
            )
            of_one = len(ids) == 1
            metadata = [self._xmcd_source_metadata(item) for item in items]
            attrs = append_operation_name(dict(result.data_array.attrs), "Stitch")
            attrs[IMAGE_OPERATIONS_METADATA_KEY] = [*history_in(attrs), {
                "operation": OPERATION, "function": "Stitch",
                **record_of(request.places, layers, of_one_stack=of_one, **request.settings),
                "agreement": request.agreement,
                # Where its layers are, should others be removed or inserted.
                "layers_then": [layers_record(item.stack, item.name) for item in items],
                "sources": {f"image {number + 1}": one for number, one in enumerate(metadata)},
            }]
            result.data_array.attrs = attrs
            made.append((result, f"{items[0].name}_map"))
            apart = apart or (energies_note(stacks, names) if layers is None else "")
        saved = [self._save_derived_image(result, name=name, kind="stitched") for result, name in made]
        self._mark_experiment_dirty(OPERATION)
        said = f"Saved {' and '.join(item.name for item in saved)}.{apart}"
        self.statusBar().showMessage(said)
        return said

    def _saved_map(self, item_id: str) -> tuple[list[Source], Start] | None:
        """The pieces of a saved map and how they lay, while they are all in
        the experiment; None for another dataset."""
        steps = history_in(self._piece_stack(item_id).data_array.attrs)
        record = steps[-1] if steps and steps[-1].get("operation") == OPERATION else None
        if record is None or not isinstance(record.get("sources"), dict):
            return None
        ids = [str(source.get("item_id") or "") for source in record["sources"].values()]
        places = record["places_xy"]
        if any(self._overlay_item(one) is None for one in ids):
            return None
        if record.get("of_one_stack"):
            ids *= len(places)
        layers = record.get("layers") or [self._rgb_composite_layer(self._overlay_item(one)) for one in ids]
        then = record.get("layers_then")
        if record.get("layers") and isinstance(then, list) and len(then) in (1, len(ids)):
            found = [
                place_now(saved, item.stack, "z", int(layer), source_name=item.name)
                for saved, item, layer in zip(then * (len(ids) // len(then)), map(self._overlay_item, ids), layers)
            ]
            if not all(there for _layer, there in found):
                return None
            layers = [layer for layer, _there in found]
        if len(ids) != len(places) or len(places) < 2 or any(
            layer >= self._piece_stack(one).n_images for one, layer in zip(ids, layers)
        ):
            return None
        by, up = np.any(np.asarray(record["factors"]) != 1), np.any(np.asarray(record["offsets"]) != 0)
        way = LINEAR if by and up else FACTOR if by else OFFSET if up else MEASURED
        return [Source(one, int(layer)) for one, layer in zip(ids, layers)], Start(
            tuple((float(x), float(y)) for x, y in places), way, str(record["blend"]),
            None if record.get("origin_xy") is None else tuple(map(float, record["origin_xy"])),
        )
