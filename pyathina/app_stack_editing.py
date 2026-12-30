"""Stacks and their layers: Make stack, Insert and Append, Unpack to source,
Remove and Extract images, Save layer and Partition. MainWindow takes these
methods from :class:`StackEditingMixin`.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina import complex_data
from pyathina.experiment import (
    STACKED_IMAGES_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    ExperimentItem,
)
from pyathina.formatting import composed, same_unit
from pyathina.direction_maps import take_joined_mark
from pyathina.image_frame import common_frame, frame_record, image_frame_record, settled_frame
from pyathina.image_operations import (
    insert_stack_data,
    layer_labels,
    layer_orders,
    layers_known,
    loses_z_values,
    only_numbered_note,
    parse_layer_selection,
    parse_remove_selection,
    remove_stack_layers,
    select_stack_layers,
    on_one_turn,
    one_turn_note,
    shared_value_attrs,
    unlike_values,
)
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ask_choice
from pyathina.source_files import remember_raw_files


class StackEditingMixin:
    """Making stacks and changing which layers they have."""

    def make_stack_from_selected(self, item_ids: list[str]) -> None:
        stacked = self._make_stack_from_selected(
            item_ids,
            name="ath_stack",
            kind="stack",
        )
        if stacked is None:
            return
        self._refresh_browser(select_id=stacked.item_id)
        self.statusBar().showMessage(
            f"Created {stacked.name} with "
            f"{stacked.stack.n_images} frame(s){self._no_unit_note(item_ids)}{self._no_z_note(item_ids)}."
            f"{self._complex_note(item_ids)}"
        )

    def make_transient_stack_from_selected(
        self,
        item_ids: list[str],
    ) -> None:
        stacked = self._make_stack_from_selected(
            item_ids,
            name="ath_tr_stack",
            kind="transient stack",
        )
        if stacked is None:
            return
        self._transient_auto_delete_pending.add(stacked.item_id)
        self._refresh_browser(select_id=stacked.item_id)
        self.display_experiment_item(stacked.item_id)
        self.statusBar().showMessage(
            f"Created transient {stacked.name} with "
            f"{stacked.stack.n_images} frame(s){self._no_unit_note(item_ids)}{self._no_z_note(item_ids)}."
            f"{self._complex_note(item_ids)}"
        )

    def _no_unit_note(self, item_ids: list[str]) -> str:
        """Why the stack made of these datasets has no unit; when it has
        theirs, or none of them has one, "", or that their angles were brought
        to one range."""
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        stacks = [item.stack for item in items if item is not None]
        why = shared_value_attrs(stacks)[1]
        return f", without a unit: {why}" if why else one_turn_note(stacks)

    def _no_z_note(self, item_ids: list[str]) -> str:
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        return only_numbered_note([item.stack for item in items if item is not None])

    def _complex_note(self, item_ids: list[str]) -> str:
        """That the stack made of these datasets is complex, though some are real."""
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        return complex_data.real_among_complex([item.stack for item in items if item is not None])

    def _make_stack_from_selected(
        self,
        item_ids: list[str],
        *,
        name: str,
        kind: str,
    ) -> ExperimentItem | None:
        try:
            stacked = self.experiment.stack_items(
                item_ids,
                name=name,
                kind=kind,
                parent_id=self.experiment.current_folder_id,
            )
        except (KeyError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot create stack", str(exc))
            return None
        return stacked

    def insert_selected_images(self) -> None:
        self._add_selected_images_to_active(append=False)

    def append_selected_images(self) -> None:
        self._add_selected_images_to_active(append=True)

    def _add_selected_images_to_active(self, *, append: bool) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        target, display = context
        assert target.stack is not None
        if target.is_4d:
            QMessageBox.information(
                self,
                "Add images",
                f"{target.name} is 4D data: images cannot be added to its "
                "chunks. Extract a chunk first (Data > 4D Data > Extract Chunks…).",
            )
            return
        selected = []
        for item_id in self.workspace.selected_item_ids():
            if item_id == target.item_id:
                continue
            candidate = self.experiment.get(item_id)
            if candidate is not None and candidate.is_image:
                selected.append(candidate)
        if not selected:
            QMessageBox.information(
                self,
                "No images selected",
                "Select one or more image datasets in the Data Browser.",
            )
            return
        insertion_index = (
            target.stack.n_images if append else int(display.current_index)
        )
        target_labels, target_sources = self.experiment.layer_provenance(
            target.item_id, as_recorded=True
        )
        added_labels: list[str] = []
        added_sources: list[dict] = []
        additions: list[ImageStack] = []
        for candidate in selected:
            assert candidate.stack is not None
            labels, sources = self.experiment.layer_provenance(
                candidate.item_id
            )
            additions.append(candidate.stack)
            added_labels.extend(labels)
            lie = image_frame_record(candidate.stack)
            added_sources.extend({**source, **lie} for source in sources)
        # The stack's own metadata of its images goes with the insertion.
        lie = image_frame_record(target.stack)
        target_sources = [{**lie, **source} for source in target_sources]
        combined_labels = [
            *target_labels[:insertion_index],
            *added_labels,
            *target_labels[insertion_index:],
        ]
        combined_sources = [
            *target_sources[:insertion_index],
            *added_sources,
            *target_sources[insertion_index:],
        ]
        try:
            result = insert_stack_data(
                target.stack,
                additions,
                index=insertion_index,
                stacked_images=combined_labels,
                stacked_sources=combined_sources,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot edit stack", str(exc))
            return
        other = next(
            (candidate for candidate in selected if loses_z_values(target.stack, candidate.stack)),
            None,
        )
        if other is not None:
            verb = "Append" if append else "Insert"
            ends = dict.fromkeys(f"{target.stack.z_coords[end]:.6g}" for end in (0, -1))
            answer = QMessageBox.question(
                self,
                verb,
                f"The z axis of {other.name} is “{other.stack.axis_label('z')}”, "
                f"that of {target.name} “{target.stack.axis_label('z')}”, {' to '.join(ends)}. "
                f"All layers would be numbered 0, 1, 2, …, and the z values of "
                f"{target.name} would be lost.\n\n{verb} anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        operation = "append_images" if append else "insert_images"
        remember_raw_files(result, [target, *selected])
        self._record_image_operation(
            result,
            target,
            operation,
            function_name="insert_stack_data",
            insertion_index=insertion_index,
            inserted_item_ids=[
                candidate.item_id for candidate in selected
            ],
            inserted_names=added_labels,
            # The chunk each 4D dataset gave (its layer names did not say).
            **(
                {"inserted_chunks": {
                    candidate.item_id: int(candidate.current_chunk)
                    for candidate in selected if candidate.is_4d
                }}
                if any(candidate.is_4d for candidate in selected)
                else {}
            ),
            # How all the images lie now, or that they do not lie alike.
            **image_frame_record(target.stack, *additions),
        )
        layers = list(range(target.stack.n_images))
        layers[insertion_index:insertion_index] = [-1] * (
            result.n_images - target.stack.n_images
        )
        unlike = unlike_values([target.stack, *additions])
        in_one_turn = one_turn_note([target.stack, *additions])
        now_complex = complex_data.real_among_complex([target.stack, *additions])
        self._replace_active_processed_stack(target, display, result, layers=layers)
        # Nothing stays selected: this stack was, and the next stack given
        # images got all of its layers.
        self.workspace.data_tree.clearSelection()
        no_unit = f", which has no unit now: {unlike}" if unlike else in_one_turn
        self.statusBar().showMessage(
            f"{'Appended' if append else 'Inserted'} "
            f"{len(added_labels)} layer(s) in {target.name}{no_unit}.{now_complex}"
        )

    def unpack_active_stack_to_sources(self) -> None:
        # Complex stacks too: each source takes its layers as they are, and a
        # real source given complex layers becomes complex (Igor athina's
        # UnpackLayersToSources duplicates the layer over the source).
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        stack_item, _ = context
        assert stack_item.stack is not None
        try:
            assignments = self._validated_unpack_assignments(stack_item)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot unpack to source", str(exc))
            return
        turning_complex = [
            target.name
            for target_id in assignments
            if (target := self.experiment.get(target_id)) is not None
            and complex_data.is_complex(stack_item.stack.data)
            and not complex_data.is_complex(target.stack.data)
        ]
        complex_note = (
            f"\n\n{len(turning_complex)} source(s) hold real values and become "
            "complex, as the stack's layers are."
            if turning_complex
            else ""
        )
        # Which ones, with their folders: a name can be there twice.
        paths = [self.experiment.item_path(target_id) for target_id in assignments]
        if len(paths) > 8:
            paths[8:] = [f"and {len(paths) - 8} more"]
        overwritten = "\n".join(paths)
        answer = QMessageBox.question(
            self,
            "Unpack to source",
            (
                f"Overwrite {len(assignments)} source dataset(s) using "
                f"{stack_item.stack.n_images} layer(s) from "
                f"'{stack_item.name}'?\n\n{overwritten}\n\n"
                "Each source keeps its own x and y axes. "
                "This operation does not create backups and cannot be undone."
                f"{complex_note}"
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        turned = ""
        for target_id, layer_assignments in assignments.items():
            target = self.experiment.get(target_id)
            assert target is not None and target.stack is not None
            whole = target.full_stack
            dtype = np.result_type(
                whole.data.dtype,
                stack_item.stack.data.dtype,
            )
            present, incoming = on_one_turn([whole, stack_item.stack])
            if one_turn_note([whole, stack_item.stack]):
                turned = ", the angles in the range of each source"
            data = np.asarray(present.data, dtype=dtype).copy()
            layers = incoming.along(whole).data
            for source_layer, place in layer_assignments:
                data[place] = layers[source_layer]
            # A new array of that type (complex layers into a real source):
            # the source's axes and metadata stay.
            result = ImageStack.from_xarray(
                whole.data_array.copy(deep=True, data=data),
                name=whole.name,
                source_path=whole.source_path,
            )
            # The layers bring their unit along: of a stack that was normalised
            # they are ratios, and stood in the sources as A.
            unit = stack_item.stack.data_array.attrs.get("units")
            every = len(layer_assignments) == whole.n_chunks * whole.n_images
            if unit is not None and not same_unit(unit, whole.data_array.attrs.get("units", "")):
                result.data_array.attrs["units"] = unit if every else ""
            take_joined_mark(result.data_array.attrs, [stack_item.stack, *([] if every else [whole])])
            chunks = sorted({place[0] for _layer, place in layer_assignments}) if whole.is_4d else []
            # The layers written lie as the stack did; with others left, all
            # must lie alike to be known.
            frames = [settled_frame(stack_item.stack)]
            if len(layer_assignments) < target.stack.n_images * max(1, len(chunks)):
                frames.append(settled_frame(whole))
            self._record_image_operation(
                result,
                stack_item,
                "unpack_to_source",
                function_name="unpack_to_source",
                **frame_record(common_frame(frames)),
                **({"chunks": chunks} if chunks else {}),
                target_item_id=target.item_id,
                layer_mapping=[
                    {
                        "stack_layer": source_layer,
                        "target_layer": place[-1],
                        **({"target_chunk": place[0]} if chunks else {}),
                    }
                    for source_layer, place in layer_assignments
                ],
            )
            updated = self.experiment.update_stack(
                target.item_id,
                result,
                update_name=False,
                whole=True,
            )
            updated.kind = "processed"
            self._show_stack_in_windows(updated)
        self._refresh_browser(select_id=stack_item.item_id)
        self._sync_processing_target()
        self.statusBar().showMessage(
            f"Unpacked {stack_item.stack.n_images} layer(s) to "
            f"{len(assignments)} source dataset(s){turned}."
        )

    def _validated_unpack_assignments(
        self,
        stack_item: ExperimentItem,
    ) -> dict[str, list[tuple[int, tuple[int, ...]]]]:
        """For every source dataset, the layers of the stack it gets and
        where they go: (layer,), or (chunk, layer) of 4D data."""
        assert stack_item.stack is not None
        attrs = stack_item.stack.data_array.attrs
        if not layers_known(attrs):
            raise ValueError(
                f"athina cannot tell which images the layers of {stack_item.name} are: it is, or was "
                "made from, 4D data, or a console command may have moved its layers."
            )
        labels = attrs.get(STACKED_IMAGES_METADATA_KEY)
        if not isinstance(labels, (list, tuple)):
            raise ValueError("StackedImages metadata is missing.")
        labels = list(labels)
        if len(labels) != stack_item.stack.n_images:
            raise ValueError(
                "StackedImages count does not match the number of layers."
            )
        sources = attrs.get(STACKED_IMAGE_SOURCES_METADATA_KEY)
        if not (
            isinstance(sources, (list, tuple))
            and len(sources) == stack_item.stack.n_images
            and all(isinstance(entry, dict) for entry in sources)
        ):
            sources = self._resolve_legacy_unpack_sources(
                stack_item,
                labels,
            )

        assignments: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
        used_targets: set[tuple[str, tuple[int, ...]]] = set()
        orders: dict[str, list[str]] = {}  # of the layers of each source
        for stack_layer, (label, source) in enumerate(
            zip(labels, sources)
        ):
            item_id = str(source.get("source_item_id", ""))
            target = self.experiment.get(item_id)
            if target is None or not target.is_image:
                raise ValueError(
                    f"Layer {stack_layer} source '{label}' was not found."
                )
            if target.item_id == stack_item.item_id:
                raise ValueError(
                    "A stack cannot unpack a layer back into itself."
                )
            if target.kind == "backup":
                raise ValueError(
                    f"Layer {stack_layer} came from the backup '{target.name}', "
                    "which is protected and cannot be overwritten."
                )
            assert target.stack is not None
            target_layer = int(source.get("source_layer", 0))
            if target_layer < 0 or target_layer >= target.stack.n_images:
                raise ValueError(
                    f"Layer {stack_layer} refers to an invalid source layer "
                    f"in '{target.name}'."
                )
            chunk = source.get("source_chunk")
            if (chunk is not None) != target.is_4d or not 0 <= int(chunk or 0) < target.full_stack.n_chunks:
                raise ValueError(
                    f"athina cannot tell which chunk of '{target.name}' layer {stack_layer} came from."
                )
            if target.item_id not in orders:
                orders[target.item_id] = layer_orders(
                    target.full_stack.data_array.attrs, range(target.stack.n_images)
                )
            self._check_unpack_order(stack_item, target, source, orders[target.item_id][target_layer])
            place = (int(chunk), target_layer) if target.is_4d else (target_layer,)
            target_key = (target.item_id, place)
            if target_key in used_targets:
                raise ValueError(
                    f"More than one stack layer points to "
                    f"'{target.name}' layer {target_layer}."
                )
            used_targets.add(target_key)
            # The layer goes back pixel for pixel; the source keeps its own x
            # and y axes, as in Igor athina (UnpackLayersToSources copies the
            # source's scaling). A stack takes the axes of its first image,
            # so sources with other axes (scans at other positions) refused
            # to unpack when the axes had to match.
            if target.stack.shape2d != stack_item.stack.shape2d:
                raise ValueError(
                    f"Source '{target.name}' has incompatible lateral "
                    "dimensions."
                )
            assignments.setdefault(target.item_id, []).append(
                (stack_layer, place)
            )
        return assignments

    @staticmethod
    def _check_unpack_order(stack_item: ExperimentItem, target: ExperimentItem, source: dict, order: str) -> None:
        """Refuse a source whose layers or chunks were moved since the stack
        was made: its numbers mean other images now (``order``: what that of
        this layer does, image_operations.layer_orders)."""
        made_with = source.get("source_order")
        if made_with is None:  # not recorded up to 1.70.3: refused if any was ever moved
            if target.stack.n_images == 1 and not target.is_4d:
                return
            made_with = ""
        if order != made_with:
            raise ValueError(
                f"athina cannot tell where the layers of '{stack_item.name}' belong in '{target.name}' now: "
                f"layers or chunks of '{target.name}' may have been moved, inserted or removed since they "
                "were taken from it. Nothing was written."
            )

    def _resolve_legacy_unpack_sources(
        self,
        stack_item: ExperimentItem,
        labels: list,
    ) -> list[dict]:
        sources = []
        for layer, label in enumerate(labels):
            matches = [
                item
                for item in self.experiment.items()
                if item.item_id != stack_item.item_id
                and item.is_image
                and item.name == composed(label)
                and item.stack.n_images == 1
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Layer {layer} source name '{label}' does not resolve "
                    "to exactly one single-image dataset."
                )
            sources.append(
                {
                    "source_item_id": matches[0].item_id,
                    "source_layer": 0,
                }
            )
        return sources

    def remove_active_images(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Remove image(s)",
            (
                # "2" on layer 4 removed layers 4 and 5, not layer 2.
                f"Enter a count of layers from the one shown (layer "
                f"{display.current_index}) on, or 0-based layers/ranges "
                "such as 0,3,5-8 (one layer alone: 2-2):"
            ),
        )
        if not accepted:
            return
        try:
            indices = parse_remove_selection(
                value,
                current_index=display.current_index,
                n_images=item.stack.n_images,
            )
            labels = layer_labels(item.stack, source_name=item.name)
            removed_names = [labels[index] for index in indices]
            result = self._per_chunk(
                item,
                lambda stack: remove_stack_layers(
                    stack,
                    indices,
                    source_name=item.name,
                ),
                in_place=True,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot remove image(s)", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "remove_images",
            function_name="remove_stack_layers",
            removed_layers=list(indices),
            removed_layer_names=removed_names,
        )
        gone = {int(index) for index in indices}
        self._replace_active_processed_stack(
            item,
            display,
            result,
            layers=[index for index in range(item.stack.n_images) if index not in gone],
        )
        named = ", ".join(str(name) for name in removed_names[:6])
        more = ", …" if len(removed_names) > 6 else ""
        self.statusBar().showMessage(
            f"Removed {len(indices)} layer(s) from {item.name}: {named}{more}."
        )

    def extract_active_images(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Extract image range",
            "Enter 0-based layers/ranges such as 0,3,5-8:",
        )
        if not accepted:
            return
        try:
            indices = parse_layer_selection(value, item.stack.n_images)
            labels = layer_labels(item.stack, source_name=item.name)
            result = self._per_chunk(
                item,
                lambda stack: select_stack_layers(
                    stack,
                    indices,
                    source_name=item.name,
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot extract images", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "extract_images",
            function_name="select_stack_layers",
            source_layers=list(indices),
            source_layer_names=[labels[index] for index in indices],
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_stck",
            kind="extracted stack",
        )
        self.statusBar().showMessage(
            f"Extracted {len(indices)} layer(s) as {saved.name}."
        )

    def save_active_layer(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        index = max(
            0,
            min(int(display.current_index), item.stack.n_images - 1),
        )
        try:
            labels = layer_labels(item.stack, source_name=item.name)
            result = self._per_chunk(
                item,
                lambda stack: select_stack_layers(
                    stack,
                    [index],
                    source_name=item.name,
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save layer", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "save_layer",
            function_name="select_stack_layers",
            source_layers=[index],
            source_layer_names=[labels[index]],
        )
        result.name = f"{item.name}_layer_{index}"
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="saved layer",
            derived=True,
            parent_id=item.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("save_layer")
        self.statusBar().showMessage(
            f"Saved layer {index} from {item.name} as {saved.name}."
        )

    def _unique_child_folder_name(self, parent_id: str, base_name: str) -> str:
        existing = {
            folder.name.casefold()
            for folder in self.experiment.folders(parent_id)
        }
        candidate = str(base_name).strip() or "folder"
        if candidate.casefold() not in existing:
            return candidate
        index = 0
        while True:
            candidate = f"{base_name}_{index}"
            if candidate.casefold() not in existing:
                return candidate
            index += 1

    def extract_active_images_to_folder(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        value, accepted = QInputDialog.getText(
            self,
            "Extract images to folder",
            "Enter 0-based layers/ranges such as 0,3,5-8:",
        )
        if not accepted:
            return
        every = item.is_4d and item.all_chunks
        images: dict[int, list[ImageStack]] = {}  # of each chunk (0: the one shown)

        def extract(stack: ImageStack) -> ImageStack:
            chunk = stack.chunk_info.index if every else 0
            images[chunk] = [
                select_stack_layers(stack, [index], source_name=item.name) for index in indices
            ]
            return images[chunk][0]  # only ``images`` is wanted

        try:
            indices = parse_layer_selection(value, item.stack.n_images)
            labels = layer_labels(item.stack, source_name=item.name)
            self._per_chunk(item, extract)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot extract images", str(exc))
            return
        folder_name = self._unique_child_folder_name(
            item.parent_id,
            f"{item.name}_extract",
        )
        folder = self.experiment.create_folder(
            folder_name,
            parent_id=item.parent_id,
        )
        saved_items = []
        width = max(3, len(str(max(images))))  # as Split to folder names chunks
        for chunk in sorted(images):
            for index, result in zip(indices, images[chunk]):
                self._record_image_operation(
                    result,
                    item,
                    "extract_image_to_folder",
                    function_name="select_stack_layers",
                    source_layers=[index],
                    source_layer_names=[labels[index]],
                    extract_folder=folder.name,
                    **({"chunks": [chunk]} if every else {}),
                )
                of_chunk = f"_t{chunk:0{width}d}" if every else ""
                result.name = f"{item.name}{of_chunk}_extract_{index}"
                saved_items.append(
                    self.experiment.add_stack(
                        result,
                        name=result.name,
                        kind="extracted image",
                        derived=True,
                        parent_id=folder.folder_id,
                    )
                )
        select_id = saved_items[0].item_id if saved_items else folder.folder_id
        self._refresh_browser(select_id=select_id)
        self._mark_experiment_dirty("extract_images_to_folder")
        self.statusBar().showMessage(
            f"Extracted {len(indices)} layer(s) "
            f"{f'of each of {len(images)} chunks ' if every else ''}to {folder.name}."
        )

    def partition_active_stack(self) -> None:
        self._partition_active_region(current_layer_only=False)

    def partition_active_image(self) -> None:
        self._partition_active_region(current_layer_only=True)

    def ask_partition(self) -> None:
        """Image > Geometry > Partition…"""
        self._partition_active_region(current_layer_only=None)

    def _partition_active_region(self, *, current_layer_only: bool | None) -> None:
        """Partition wave / Partition layer: the marquee, else the ROI.
        ``current_layer_only`` None: a dialog asks."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if self._refuse_preview(item, "Partition"):
            return
        viewer = display.viewer
        rect = viewer.marquee.marquee() or viewer.roi_rect()
        if rect is None:
            QMessageBox.information(
                self,
                "Region required",
                "Draw a marquee on the image (or a rectangle ROI) first.",
            )
            return
        if current_layer_only is None:
            choice = ask_choice(
                self,
                "Partition",
                f"Save the region marked on '{item.name}' as a new dataset, of",
                (("Every layer", True), ("Only the layer shown", True)),
            )
            if choice is None:
                return
            current_layer_only = choice == 1
        layer = int(display.current_index) if current_layer_only else None
        self._partition_region(
            item.item_id,
            rect,
            layer=layer,
            suffix=f"_PART_L{layer}" if layer is not None else "_PART",
            operation=(
                "partition_layer" if current_layer_only else "partition_wave"
            ),
        )
