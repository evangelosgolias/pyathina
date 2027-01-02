"""XMC(L)D and calculations with two images: from the Data Browser's selection or
the stack in front, split stack, random sample and combinations, the
interactive windows and what they save; domain segmentation and the domain
polar plot. MainWindow takes these methods from :class:`XMCDMixin`.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from pyathina.domain_polar import (
    DomainPolarDialog,
    DomainPolarPlotWindow,
    build_domain_polar_profile,
)
from pyathina.direction_maps import maps_lie_alike
from pyathina.experiment import ExperimentItem
from pyathina.image_frame import image_frame_record
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    EmptyLayers,
    LeftOut,
    append_operation_name,
    by_number_note,
    layer_images,
)
from pyathina.models import ImageStack
from pyathina.operands import operand_metadata
from pyathina.operation_dialogs import DomainSegmentationDialog, XMCDSourceDialog
from pyathina.ui_features import run_dialog
from pyathina.window_placement import place_beside
from pyathina.xmcd import (
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    InteractiveImageCalculationWindow,
    InteractiveXMCDWindow,
    attrs_of_all_chunks,
    beyond_one_note,
    calculate_averaged_xmcd,
    calculate_image_expression_stack,
    calculate_xmcd_combinations,
    calculate_xmcd_stack,
    masks_with_unit,
    random_sample_xmcd_indices,
    segment_domains,
    segmentation_found,
    segmentation_note,
    split_stack_xmcd_indices,
)


class ImageCalculationDialog(QDialog):
    def __init__(
        self,
        first: ExperimentItem,
        second: ExperimentItem,
        parent=None,
        *,
        names: list[str] | None = None,
    ) -> None:
        """``names``: what the lists show for the two, their own names else."""
        super().__init__(parent)
        self.setWindowTitle("Calculate image expression")
        self._items = (first, second)
        self.cmb_w1 = QComboBox()
        self.cmb_w2 = QComboBox()
        for item, name in zip(self._items, names or [first.name, second.name]):
            for combo in (self.cmb_w1, self.cmb_w2):
                combo.addItem(name, item.item_id)
        self.cmb_w2.setCurrentIndex(1)
        self.expression_edit = QLineEdit("(w1-w2)/(w1+w2)")
        self.expression_edit.setPlaceholderText("Example: w1 + 2*log(w2)")

        note = QLabel(
            "Use w1 and w2 in the expression. Supported functions are the "
            "same as iCalculate."
        )
        note.setWordWrap(True)
        form = QFormLayout()
        form.addRow("w1", self.cmb_w1)
        form.addRow("w2", self.cmb_w2)
        form.addRow("Expression", self.expression_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def source_ids(self) -> tuple[str, str]:
        return (
            str(self.cmb_w1.currentData()),
            str(self.cmb_w2.currentData()),
        )

    def expression(self) -> str:
        return self.expression_edit.text().strip()


def _of_old_values(changed: str) -> str:
    """For the status line: ``changed`` ("w1", "w1 and w2" or "") as the
    window's check_sources says."""
    return f" It is made of the values {changed} had before a change." if changed else ""


class XMCDMixin:
    """XMC(L)D, Calculate, domains and the interactive windows."""

    def calculate_selected_xmcd(self) -> None:
        """Calculate XMC(L)D from a browser pair or the front two-layer stack.

        Two datasets selected in the Data Browser take priority. Otherwise
        the front graph is used when it is a two-layer stack (w1 = layer 0,
        w2 = layer 1).
        """
        if len(self.workspace.selected_item_ids()) != 2:
            if self._calculate_active_two_layer_xmcd():
                return
            QMessageBox.information(
                self,
                "Calculate XMC(L)D",
                "Bring a graph of a two-layer stack to the front, or select "
                "exactly two image datasets of the same size in the Data "
                "Browser.",
            )
            return
        sources = self._select_xmcd_sources(interactive=False)
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        result_name = (
            "xmcd3d"
            if w1_item.stack.n_images > 1
            else "xmcd"
        )
        item, pair, (w1_source, w2_source) = self._chunk_pairs(w1_item, w2_item)
        # (Read here: it may run in a worker thread.)
        percent, left_out = self.processing.leave_out_xmcd.percent(), LeftOut()
        try:
            result = self._per_chunk(
                item,
                lambda stack, progress=None: calculate_xmcd_stack(
                    *pair(stack), leave_out=percent, left_out=left_out.of(stack), progress=progress, name=result_name
                ),
                by_layer="XMC(L)D" if percent else "",
            )
        except ValueError as exc:  # a cancelled All chunks run
            QMessageBox.warning(self, "Calculate XMC(L)D", str(exc))
            return
        self._record_xmcd_operation(
            result,
            operation="xmcd",
            function_name="calculate_xmcd_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula="(w1-w2)/(w1+w2)",
            factor=1.0,
            **left_out.dark_record(percent),
            **({"chunks": "all"} if result.is_4d else {}),
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
            drawn_on=w1_item,
        )
        self.statusBar().showMessage(
            f"Calculated XMCD as {saved.name}{left_out.dark_note(percent)}{beyond_one_note(result)}."
            f"{by_number_note(w1_item.stack, w2_item.stack, (w1_item.name, w2_item.name), values=True)}"
        )

    def _calculate_active_two_layer_xmcd(self) -> bool:
        """Calculate XMCD from layers 0 (w1) and 1 (w2) of the top graph.

        Returns False, without a message, when the top graph is not a
        two-layer image stack, so the caller can fall back to the two
        datasets selected in the Data Browser.
        """
        context = self._active_context(show_message=False)
        if context is None:
            return False
        source, _window = context
        if source.stack is None or source.stack.n_images != 2:
            return False
        result_name = f"{source.name}_xmcd"
        percent, left_out, empty = self.processing.leave_out_xmcd.percent(), LeftOut(), EmptyLayers()
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    empty.seen(stack),
                    [0],
                    [1],
                    leave_out=percent,
                    left_out=left_out.of(stack),
                    name=result_name,
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Calculate XMC(L)D", str(exc))
            return True
        w1, w2 = (
            self._xmcd_layer_details(source, [layer]) for layer in (0, 1)
        )
        self._record_image_operation(
            result,
            source,
            "two_layer_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(w1-w2)/(w1+w2)",
            w1=w1,
            w2=w2,
            source_layer_count=source.stack.n_images,
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            **left_out.dark_record(percent),
        )
        saved = self._save_derived_image(
            result,
            name=result_name,
            kind="xmcd",
            drawn_on=source,
        )
        images = "" if result.is_4d else f": w1 = {w1['images'][0]}, w2 = {w2['images'][0]}"
        self.statusBar().showMessage(
            f"Calculated XMCD of {source.name} as {saved.name}{images}{empty.note()}{left_out.dark_note(percent)}{beyond_one_note(result)}."
        )
        return True

    def segment_active_domains(self) -> None:
        # Complex data: the part the window shows (the name says which).
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        source = self._values_stack(item, display)
        source_name = self._part_name(item, display)
        dialog = DomainSegmentationDialog(source, self)
        if not run_dialog(dialog):
            return
        method = dialog.threshold_method()
        mode = dialog.segmentation_mode()
        threshold = dialog.threshold_value()
        sigma = dialog.smoothing_sigma()
        min_size = dialog.minimum_size()
        fill_holes = dialog.fill_holes()
        apply_all = dialog.apply_all_layers()
        layer = display.current_index  # read here: it runs in a worker thread
        empty = EmptyLayers()

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return empty.run(
                segment_domains,
                stack,
                method=method,
                mode=mode,
                manual_threshold=threshold,
                smoothing_sigma=sigma,
                min_size=min_size,
                fill_holes=fill_holes,
                apply_all_layers=apply_all,
                current_index=layer,
                name=f"{source_name}_domains",
                progress=progress,
            )

        try:
            result = self._layers_with_progress(source, run, "Segment domains", "No dataset was made.")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, "Cannot segment domains", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "domain_segmentation",
            function_name="segment_domains",
            method=method,
            mode=mode,
            manual_threshold=float(threshold),
            smoothing_sigma=float(sigma),
            min_size=int(min_size),
            fill_holes=bool(fill_holes) and mode != "two_domains",
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
            **segmentation_found(result),
            **self._part_details(item, display),
        )
        saved = self._save_derived_image(
            result,
            name=f"{source_name}_domains",
            kind="domain segmentation",
            drawn_on=item,
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved domain segmentation as {saved.name}{segmentation_note(result)}{empty.note()}."
        )

    def make_domain_polar_plot(self) -> None:
        items = [item for item in self.experiment.items() if item.is_image]
        if len(items) < 2:
            QMessageBox.information(
                self,
                "Two image datasets required",
                "Load at least two image datasets: one angle map and one "
                "radius map.",
            )
            return
        selected_ids = []
        for item_id in self.workspace.selected_item_ids():
            selected = self.experiment.get(item_id)
            if selected is not None and selected.is_image:
                selected_ids.append(item_id)
        dialog = DomainPolarDialog(
            items, selected_ids[:2], self, names=self.experiment.list_names(items)
        )
        if not run_dialog(dialog):
            return
        settings = dialog.settings()
        if not settings["radius_item_id"]:
            QMessageBox.warning(self, "Choose a radius dataset", "Choose the dataset for the radius.")
            return
        angle_item = self.experiment.get(settings["angle_item_id"])
        radius_item = self.experiment.get(settings["radius_item_id"])
        if (
            angle_item is None
            or radius_item is None
            or angle_item.stack is None
            or radius_item.stack is None
        ):
            return
        if angle_item.item_id == radius_item.item_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "The polar-angle and radius datasets must be different.",
            )
            return
        if self._refuse_complex([angle_item, radius_item], "Domain polar plot"):
            return
        if angle_item.stack.data.shape != radius_item.stack.data.shape:
            QMessageBox.warning(
                self,
                "Dimensions do not match",
                "The polar-angle and radius datasets must have exactly the "
                "same dimensions.",
            )
            return
        try:
            profile = build_domain_polar_profile(
                angle_item.stack.data,
                radius_item.stack_beside(angle_item.stack).along(angle_item.stack, layers=True).data,
                periodicity=settings["periodicity"],
                bins=settings["bins"],
                statistic=settings["statistic"],
                angle_unit=settings["angle_unit"],
                absolute_radius=settings["absolute_radius"],
                normalize=settings["normalize"],
                smoothing=settings["smoothing"],
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot make polar plot", str(exc))
            return
        window = DomainPolarPlotWindow(
            profile,
            settings,
            angle_item.name,
            radius_item.name,
            self,
            turned=maps_lie_alike(angle_item.stack, radius_item.stack) is False,
        )
        window.closed.connect(self._remove_domain_polar_window)
        self.domain_polar_windows.append(window)
        window.show()
        window.raise_()
        window.activateWindow()
        apart = by_number_note(angle_item.stack, radius_item.stack, (angle_item.name, radius_item.name))
        if apart:
            self.statusBar().showMessage(apart.strip())

    def _remove_domain_polar_window(self, window) -> None:
        if window in self.domain_polar_windows:
            self.domain_polar_windows.remove(window)

    def _selected_xmcd_stack(
        self,
        *,
        operation_name: str,
    ) -> ExperimentItem | None:
        """The stack of the image window in front; with another window in
        front (the Data Browser, the Operations Panel) the selected one."""
        source = self._item_of_image_in_front()
        if source is None:
            selected_ids = self.workspace.selected_item_ids()
            if len(selected_ids) != 1:
                QMessageBox.information(
                    self,
                    "Select one image stack",
                    f"Select exactly one image stack in the Data Browser for {operation_name}.",
                )
                return None
            source = self.experiment.get(selected_ids[0])
        if (
            source is None
            or not source.is_image
            or source.stack is None
            or source.stack.n_images < 2
        ):
            QMessageBox.warning(
                self,
                "Image stack required",
                f"{operation_name} requires an image stack with at least "
                "two layers.",
            )
            return None
        if self._refuse_complex_intensity(source, operation_name):
            return None
        return source

    @staticmethod
    def _xmcd_layer_details(
        source: ExperimentItem,
        indices: list[int],
    ) -> dict:
        """w1 or w2 of an XMC(L)D calculated within the stack ``source``:
        the image it is, or those averaged, by name and by where they came
        from (when the stack says), and their layers."""
        stack = source.stack
        assert stack is not None
        named = layer_images(stack, source_name=source.name)
        paths = [named[index][1] for index in indices]
        return {
            "images": [named[index][0] for index in indices],
            **({"paths": paths} if any(paths) else {}),
            "indices": [int(index) for index in indices],
            "z_values": [
                float(stack.z_value(index)) for index in indices
            ],
            "z_units": stack.axis_units("z"),
            "count": len(indices),
        }

    def calculate_split_stack_xmcd(self) -> None:
        source = self._selected_xmcd_stack(
            operation_name="split-stack XMCD"
        )
        if source is None:
            return
        assert source.stack is not None
        w1_indices, w2_indices = split_stack_xmcd_indices(
            source.stack.n_images
        )
        percent, left_out, empty = self.processing.leave_out_xmcd.percent(), LeftOut(), EmptyLayers()
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    empty.seen(stack),
                    w1_indices,
                    w2_indices,
                    leave_out=percent,
                    left_out=left_out.of(stack),
                    name=f"{source.name}_split_xmcd",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Split stack XMC(L)D", str(exc))
            return
        self._record_image_operation(
            result,
            source,
            "split_stack_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(mean(w1)-mean(w2))/(mean(w1)+mean(w2))",
            split_method="sequential_array_split",
            w1=self._xmcd_layer_details(source, w1_indices),
            w2=self._xmcd_layer_details(source, w2_indices),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            overlap_indices=[],
            source_layer_count=source.stack.n_images,
            **left_out.dark_record(percent),
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_split_xmcd",
            kind="split stack xmcd",
            drawn_on=source,
        )
        self.statusBar().showMessage(
            f"Calculated split-stack XMCD as {saved.name}{empty.note()}{left_out.dark_note(percent)}{beyond_one_note(result)}."
        )

    def calculate_random_sample_xmcd(self) -> None:
        source = self._selected_xmcd_stack(
            operation_name="random-sample XMCD"
        )
        if source is None:
            return
        assert source.stack is not None
        sample_size, accepted = QInputDialog.getInt(
            self,
            "XMCD using random sample",
            (
                "Number of layers N in each average. Samples are disjoint "
                "when N <= layers/2.\nAbove that, some layers are in both averages "
                "and cancel:\nthe result is quieter than the real noise."
            ),
            max(1, source.stack.n_images // 2),
            1,
            source.stack.n_images,
            1,
        )
        if not accepted:
            return
        w1_indices, w2_indices, seed = random_sample_xmcd_indices(
            source.stack.n_images,
            sample_size,
        )
        overlap = sorted(set(w1_indices).intersection(w2_indices))
        percent, left_out, empty = self.processing.leave_out_xmcd.percent(), LeftOut(), EmptyLayers()
        try:
            result = self._per_chunk(
                source,
                lambda stack: calculate_averaged_xmcd(
                    empty.seen(stack, [*w1_indices, *w2_indices]),
                    w1_indices,
                    w2_indices,
                    leave_out=percent,
                    left_out=left_out.of(stack),
                    name=f"{source.name}_random_xmcd",
                ),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Random sample XMC(L)D", str(exc))
            return
        self._record_image_operation(
            result,
            source,
            "random_sample_xmcd",
            function_name="calculate_averaged_xmcd",
            formula="(mean(w1)-mean(w2))/(mean(w1)+mean(w2))",
            sample_size=int(sample_size),
            sampling_mode=(
                "independent_without_replacement"
                if sample_size > source.stack.n_images / 2
                else "disjoint_without_replacement"
            ),
            random_seed=int(seed),
            w1=self._xmcd_layer_details(source, w1_indices),
            w2=self._xmcd_layer_details(source, w2_indices),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            overlap_indices=overlap,
            overlap_count=len(overlap),
            source_layer_count=source.stack.n_images,
            **left_out.dark_record(percent),
        )
        saved = self._save_derived_image(
            result,
            name=f"{source.name}_random_xmcd",
            kind="random sample xmcd",
            drawn_on=source,
        )
        message = f"Calculated random-sample XMCD as {saved.name}{empty.note()}{left_out.dark_note(percent)}{beyond_one_note(result)}."
        if overlap:
            several = len(overlap) > 1
            message += (
                f" Quieter than the real noise: {len(overlap)} layer{'s are' if several else ' is'} "
                f"in both averages and cancel{'' if several else 's'}."
            )
        self.statusBar().showMessage(message)

    def calculate_xmcd_combinations(self) -> None:
        source = self._selected_xmcd_stack(operation_name="XMC(L)D combinations")
        if source is None:
            return
        assert source.stack is not None
        pair_count = (
            source.stack.n_images * (source.stack.n_images - 1) // 2
        )
        if pair_count > 100:
            answer = QMessageBox.question(
                self,
                "Large XMC(L)D combination stack",
                (
                    f"This operation will create {pair_count} layers from "
                    f"{source.stack.n_images} source layers. Proceed?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        percent, left_out, empty = self.processing.leave_out_xmcd.percent(), LeftOut(), EmptyLayers()
        try:
            result = self._per_chunk(
                source,
                lambda stack, progress=None: calculate_xmcd_combinations(
                    empty.seen(stack),
                    leave_out=percent,
                    left_out=left_out.of(stack),
                    progress=progress,
                    name="xmcdcomb3d",
                ),
                by_layer="XMC(L)D combinations" if percent else "",
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "XMC(L)D combinations", str(exc))
            return
        self._record_image_operation(
            result,
            source,
            "xmcd_combinations",
            function_name="calculate_xmcd_combinations",
            formula="(w1-w2)/(w1+w2)",
            pair_count=int(pair_count),
            pair_metadata_key=XMCD_COMBINATION_PAIRS_METADATA_KEY,
            # The images by layer: each pair keeps the layers of w1 and w2.
            layers=self._xmcd_layer_details(source, list(range(source.stack.n_images))),
            source_record=self._xmcd_source_metadata(source, every_chunk=result.is_4d),
            **left_out.dark_record(percent),
        )
        saved = self._save_derived_image(
            result,
            name="xmcdcomb3d",
            kind="xmcd combinations",
            drawn_on=source,
        )
        self.statusBar().showMessage(
            f"Calculated {pair_count} XMC(L)D combinations of {source.name} as {saved.name}"
            f"{empty.note()}{left_out.dark_note(percent)}{beyond_one_note(result)}."
        )

    def set_combination_metadata_visible(self, visible: bool) -> None:
        self._combination_metadata_visible = bool(visible)
        for _item_id, window in self._all_stack_display_entries():
            window.set_combination_metadata_visible(
                self._combination_metadata_visible
            )

    def open_interactive_xmcd(self) -> None:
        sources = self._select_xmcd_sources(interactive=True)
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        w1_source, w2_source = (
            {**self._xmcd_source_metadata(item), **self._chunks_used(item, False)}
            for item in (w1_item, w2_item)
        )
        try:
            window = InteractiveXMCDWindow(
                w1_item.stack,
                w2_item.stack,
                w1_name=w1_item.name,
                w2_name=w2_item.name,
                leave_out=self.processing.leave_out_xmcd.percent(),
                parent=self,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot start interactive XMCD",
                str(exc),
            )
            return
        window.watch_sources(w1=self._change_watch(w1_item.item_id), w2=self._change_watch(w2_item.item_id))
        item_id = f"interactive-xmcd-{id(window)}"
        window.set_item_id(item_id)
        result = window.result_stack()
        preview_item = ExperimentItem(
            item_id=item_id,
            name="iXMCD",
            stack=result,
            original_stack=result.copy(deep=True),
            kind="interactive xmcd preview",
        )
        self._interactive_xmcd_items[item_id] = preview_item
        self._interactive_xmcd_windows[item_id] = window
        # The reference of Warp set on this w1 before, in this window or another.
        window.warp_memory = self._warp_memories.setdefault(w1_item.item_id, {})
        window.save_requested.connect(
            lambda window=window, w1_source=w1_source, w2_source=w2_source: (
                self.save_interactive_xmcd(
                    window,
                    w1_source=w1_source,
                    w2_source=w2_source,
                )
            )
        )
        window.closed.connect(
            lambda window=window: self._remove_interactive_xmcd_window(
                window
            )
        )
        window.activated.connect(self._set_active_window)
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(self._on_display_line_finished)
        window.signals.drawing_started.connect(lambda: self._sync_roi_ticks(window.item_id))
        window.result_recalculated.connect(
            self._on_interactive_xmcd_recalculated
        )
        self.interactive_xmcd_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_active_window(item_id)
        apart = by_number_note(w1_item.stack, w2_item.stack, (w1_item.name, w2_item.name), values=True)
        if apart:
            self.statusBar().showMessage(apart.strip())

    def calculate_selected_image_expression(self) -> None:
        selected = [
            item
            for item_id in self.workspace.selected_item_ids()
            if (item := self.experiment.get(item_id)) is not None
            and item.is_image
            and item.stack is not None
        ]
        if len(selected) != 2:
            QMessageBox.information(
                self,
                "Select two image datasets",
                "Select exactly two image datasets in the Data Browser.",
            )
            return
        dialog = ImageCalculationDialog(
            selected[0], selected[1], self, names=self.experiment.list_names(selected)
        )
        if not run_dialog(dialog):
            return
        w1_id, w2_id = dialog.source_ids()
        if w1_id == w2_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "w1 and w2 must be different datasets.",
            )
            return
        w1_item = self.experiment.get(w1_id)
        w2_item = self.experiment.get(w2_id)
        if w1_item is None or w2_item is None:
            return
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        expression = dialog.expression()
        item, pair, (w1_source, w2_source) = self._chunk_pairs(w1_item, w2_item)
        kept: list[dict] = []  # by every chunk: a mask's unit
        masks = masks_with_unit(*(one.full_stack if one.is_4d and one.all_chunks else one.stack for one in (w1_item, w2_item)))

        def calculate(stack: ImageStack) -> ImageStack:
            made = calculate_image_expression_stack(
                *pair(stack), expression=expression, name="calculateW", masks=masks
            )
            kept.append(dict(made.data_array.attrs))
            return made

        try:
            result = self._per_chunk(item, calculate)
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(
                self,
                "Cannot calculate expression",
                str(exc),
            )
            return
        if result.is_4d:
            result.data_array.attrs = attrs_of_all_chunks(kept)
        self._record_xmcd_operation(
            result,
            operation="image_calculation",
            function_name="calculate_image_expression_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula=expression,
            factor=1.0,
            **({"chunks": "all"} if result.is_4d else {}),
        )
        saved = self._save_derived_image(
            result,
            name="calculateW",
            kind="image calculation",
            drawn_on=w1_item,
        )
        self.statusBar().showMessage(
            f"Calculated expression as {saved.name}."
            f"{by_number_note(w1_item.stack, w2_item.stack, (w1_item.name, w2_item.name))}"
        )

    def open_interactive_image_calculation(self) -> None:
        sources = self._select_xmcd_sources(
            interactive=True,
            title="Select interactive image calculation sources",
        )
        if sources is None:
            return
        w1_item, w2_item = sources
        assert w1_item.stack is not None
        assert w2_item.stack is not None
        w1_source, w2_source = (
            {**self._xmcd_source_metadata(item), **self._chunks_used(item, False)}
            for item in (w1_item, w2_item)
        )
        try:
            window = InteractiveImageCalculationWindow(
                w1_item.stack,
                w2_item.stack,
                w1_name=w1_item.name,
                w2_name=w2_item.name,
                parent=self,
            )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot start interactive image calculation",
                str(exc),
            )
            return
        window.watch_sources(w1=self._change_watch(w1_item.item_id), w2=self._change_watch(w2_item.item_id))
        item_id = f"interactive-image-calculation-{id(window)}"
        window.set_item_id(item_id)
        result = window.result_stack()
        preview_item = ExperimentItem(
            item_id=item_id,
            name="iCalc",
            stack=result,
            original_stack=result.copy(deep=True),
            kind="interactive image calculation preview",
        )
        self._interactive_xmcd_items[item_id] = preview_item
        self._interactive_xmcd_windows[item_id] = window
        window.save_requested.connect(
            lambda window=window, w1_source=w1_source, w2_source=w2_source: (
                self.save_interactive_image_calculation(
                    window,
                    w1_source=w1_source,
                    w2_source=w2_source,
                )
            )
        )
        window.closed.connect(
            lambda window=window: self._remove_interactive_xmcd_window(
                window
            )
        )
        window.activated.connect(self._set_active_window)
        window.roi_changed.connect(self._on_display_roi_changed)
        window.line_roi_changed.connect(self._on_display_line_changed)
        window.line_roi_finished.connect(self._on_display_line_finished)
        window.signals.drawing_started.connect(lambda: self._sync_roi_ticks(window.item_id))
        window.result_recalculated.connect(
            self._on_interactive_xmcd_recalculated
        )
        self.interactive_xmcd_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        self._set_active_window(item_id)
        apart = by_number_note(w1_item.stack, w2_item.stack, (w1_item.name, w2_item.name))
        if apart:
            self.statusBar().showMessage(apart.strip())

    def _on_interactive_xmcd_recalculated(
        self,
        item_id: str,
        stack: ImageStack,
    ) -> None:
        item = self._interactive_xmcd_items.get(str(item_id))
        if item is None:
            return
        item.stack = stack
        item.original_stack = stack.copy(deep=True)
        if self.active_window_id == item.item_id:
            self.processing.set_active_target(
                item,
                0,
                interactive_preview=True,
            )
        self._replot_live_profiles({item.item_id})

    def save_interactive_xmcd(
        self,
        window: InteractiveXMCDWindow,
        *,
        w1_source: dict,
        w2_source: dict,
    ) -> None:
        result = window.result_stack()
        changed = window.check_sources()
        doubt = window.zero_doubt()
        self._record_xmcd_operation(
            result,
            operation="interactive_xmcd",
            function_name="calculate_xmcd_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula="(w1-f*w2)/(w1+f*w2)",
            factor=window.factor,
            **window.zero_record(),
            **window.zero_errors(),
            **window.leave_out_record(),
            w2_turned=window.w2_turned,
            drift_yx_px=window.drift_yx,
            warp=window.warp_state(),
            statistics=window.statistics(),
            **({"source_values": f"those {changed} had before a change"} if changed else {}),
        )
        saved = self._save_derived_image(
            result,
            name="iXMCD",
            kind="interactive xmcd",
            drawn_on=self.experiment.get(str(w1_source.get("item_id", ""))),
        )
        self.statusBar().showMessage(
            f"Saved interactive XMCD as {saved.name}{f'; {doubt}' if doubt else ''}"
            f"{window.leave_out_note()}{beyond_one_note(result) if window.factor > 0 else ''}.{_of_old_values(changed)}"
        )

    def save_interactive_image_calculation(
        self,
        window: InteractiveImageCalculationWindow,
        *,
        w1_source: dict,
        w2_source: dict,
    ) -> None:
        if not window.calculated():
            # The window shows the result of the formula before, and why.
            self.notify("Not saved: the formula cannot be calculated.")
            return
        result = window.result_stack()
        changed = window.check_sources()
        self._record_xmcd_operation(
            result,
            operation="interactive_image_calculation",
            function_name="calculate_image_expression_stack",
            w1_source=w1_source,
            w2_source=w2_source,
            formula=window.expression,
            factor=1.0,
            w2_turned=window.w2_turned,
            drift_yx_px=window.drift_yx,
            statistics=window.statistics(),
            **({"source_values": f"those {changed} had before a change"} if changed else {}),
        )
        saved = self._save_derived_image(
            result,
            name="iCalc",
            kind="interactive image calculation",
            drawn_on=self.experiment.get(str(w1_source.get("item_id", ""))),
        )
        self.statusBar().showMessage(
            f"Saved interactive image calculation as {saved.name}.{_of_old_values(changed)}"
        )

    def _select_xmcd_sources(
        self,
        *,
        interactive: bool,
        title: str | None = None,
    ) -> tuple[ExperimentItem, ExperimentItem] | None:
        selected_ids = self.workspace.selected_item_ids()
        selected = [
            self.experiment.get(item_id)
            for item_id in selected_ids
        ]
        if len(selected) != 2 or any(item is None for item in selected):
            QMessageBox.information(
                self,
                "Select two datasets",
                "Select exactly two image datasets in the Data Browser.",
            )
            return None
        items = [item for item in selected if item is not None]
        if any(not item.is_image for item in items):
            QMessageBox.warning(
                self,
                "Image datasets required",
                "Both selected datasets must be images or image stacks.",
            )
            return None
        if any(self._refuse_complex_intensity(item, "XMCD") for item in items):
            return None
        first, second = items
        assert first.stack is not None
        assert second.stack is not None
        if first.stack.data.shape != second.stack.data.shape:
            QMessageBox.warning(
                self,
                "Dimensions do not match",
                "w1 and w2 must have identical dimensions.",
            )
            return None
        if interactive and (
            first.stack.n_images != 1
            or second.stack.n_images != 1
        ):
            QMessageBox.warning(
                self,
                "Single images required",
                "Interactive XMCD operates only on two single images.",
            )
            return None
        dialog = XMCDSourceDialog(
            items,
            title=(
                title
                or (
                    "Select interactive XMCD sources"
                    if interactive
                    else "Select XMC(L)D sources"
                )
            ),
            parent=self,
            names=self.experiment.list_names(items),
            leave_out=None if interactive else self.processing.leave_out_xmcd,
        )
        if not run_dialog(dialog):
            return None
        w1_id, w2_id = dialog.source_ids()
        if w1_id == w2_id:
            QMessageBox.warning(
                self,
                "Choose different datasets",
                "w1 and w2 must be different selected datasets.",
            )
            return None
        w1_item = self.experiment.get(w1_id)
        w2_item = self.experiment.get(w2_id)
        if w1_item is None or w2_item is None:
            return None
        return w1_item, w2_item

    def _xmcd_source_metadata(self, item: ExperimentItem, *, every_chunk: bool = False) -> dict:
        """The record of w1 or w2, with how its images lie: the result has
        none of their metadata, and Fit XMLD map asks for the FoVRot. Nor has
        it their history: that is in the record, too."""
        return {
            **operand_metadata(
                item,
                data_browser_path=self.experiment.item_path(item.item_id),
            ),
            **image_frame_record(item.full_stack if every_chunk else item.stack),
        }

    def _chunk_pairs(
        self,
        w1_item: ExperimentItem,
        w2_item: ExperimentItem,
    ) -> tuple[ExperimentItem, Callable[[ImageStack], tuple[ImageStack, ImageStack]], list[dict]]:
        """w1 and w2 chunk by chunk, where All chunks is on for one of them:
        the dataset whose chunks are gone through (:meth:`_per_chunk`), what
        gives w1 and w2 for each of them, and what the record keeps of both."""
        over_w2 = (
            w2_item.is_4d and w2_item.all_chunks
            and not (w1_item.is_4d and w1_item.all_chunks)
        )
        item, partner = (w2_item, w1_item) if over_w2 else (w1_item, w2_item)
        partner_for, partner_every = self._partner_chunks(partner, item)
        item_every = item.is_4d and item.all_chunks
        every = (partner_every, item_every) if over_w2 else (item_every, partner_every)
        sources = [
            {
                **self._xmcd_source_metadata(entry, every_chunk=used),
                **self._chunks_used(entry, used),
            }
            for entry, used in zip((w1_item, w2_item), every)
        ]

        def pair(stack: ImageStack) -> tuple[ImageStack, ImageStack]:
            other = partner_for(stack)
            return (other, stack) if over_w2 else (stack, other)

        return item, pair, sources

    @staticmethod
    def _record_xmcd_operation(
        stack: ImageStack,
        *,
        operation: str,
        function_name: str,
        w1_source: dict,
        w2_source: dict,
        formula: str,
        factor: float,
        **details,
    ) -> None:
        attrs = append_operation_name(
            dict(stack.data_array.attrs),
            function_name,
        )
        # First: the steps recorded already were made on its result, the
        # preview of an interactive window.
        names = attrs[LIST_OF_OPERATIONS_METADATA_KEY]
        names.insert(0, names.pop())
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        history = list(history)
        history.insert(
            0,
            {
                "operation": str(operation),
                "function": str(function_name),
                "formula": str(formula),
                "factor": float(factor),
                "sources": {
                    "w1": dict(w1_source),
                    "w2": dict(w2_source),
                },
                **details,
            }
        )
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = history
        stack.data_array.attrs = attrs

    def _remove_interactive_xmcd_window(
        self,
        window: InteractiveXMCDWindow,
    ) -> None:
        if window in self.interactive_xmcd_windows:
            self.interactive_xmcd_windows.remove(window)
        item_id = window.item_id
        self._interactive_xmcd_items.pop(item_id, None)
        self._interactive_xmcd_windows.pop(item_id, None)
        if self.active_window_id == item_id:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
