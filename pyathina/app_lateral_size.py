"""Image > Geometry > Equal Lateral Dimensions… on the main window: the images,
stacks and 4D datasets selected in the Data Browser are cropped in place to
the fewest rows (x) and the fewest columns (y) among them
(:mod:`pyathina.lateral_size`), after the dialog
(:mod:`pyathina.lateral_size_dialog`) has shown what each loses.

A backup of each (``<name>_undo``) is kept only when asked; the box starts
unticked and remembers the user's choice, as the side does (the user,
2026-12-11). A dataset that already has a backup keeps it: it holds the
earliest state.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.lateral_size import BOTH, WHERE, crop_as_stored, crop_laterally, lateral_crops, lateral_size
from pyathina.lateral_size_dialog import TITLE, LateralSizeDialog

SETTINGS_WHERE = "lateral_size/where"
SETTINGS_BACKUP = "lateral_size/keep_backup"


class LateralSizeMixin:
    """Set Equal Lateral Dimensions… for the main window."""

    def _lateral_size_datasets(self, item_ids=None) -> tuple[list[ExperimentItem], list[str]]:
        """The selected datasets that can be cropped, and the others, each
        with why it is left out."""
        if not isinstance(item_ids, (list, tuple)):
            item_ids = self.workspace.selected_item_ids()
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        items = [item for item in items if item is not None]
        datasets: list[ExperimentItem] = []
        left_out: list[str] = []
        for item, name in zip(items, self.experiment.list_names(items)):
            if not item.is_image or item.full_stack is None:
                left_out.append(f"{name} (not an image)")
            elif item.kind == "backup":
                left_out.append(f"{name} (a backup)")
            elif self._alignment_running and item.item_id == self._alignment_target_id:
                left_out.append(f"{name} (in a drift correction)")
            else:
                datasets.append(item)
        return datasets, left_out

    def can_set_equal_lateral_dimensions(self) -> bool:
        return len(self._lateral_size_datasets()[0]) >= 2

    def set_equal_lateral_dimensions(self, item_ids=None) -> None:
        """Image > Geometry > Equal Lateral Dimensions… on the Data Browser's
        selection (or ``item_ids``)."""
        datasets, left_out = self._lateral_size_datasets(item_ids)
        if len(datasets) < 2:
            message = "Select two or more images, stacks or 4D datasets in the Data Browser."
            if left_out:
                message += "\n\nLeft out: " + ", ".join(left_out) + "."
            QMessageBox.information(self, TITLE, message)
            return
        sizes = [lateral_size(item.full_stack) for item in datasets]
        if len(set(sizes)) == 1:
            nx, ny = sizes[0]
            QMessageBox.information(
                self,
                TITLE,
                f"These datasets have the same lateral size already: "
                f"{nx} rows (x) × {ny} columns (y).",
            )
            return
        where = str(self.settings.value(SETTINGS_WHERE, BOTH))
        dialog = LateralSizeDialog(
            list(zip(self.experiment.list_names(datasets), sizes)),
            where=where if where in WHERE else BOTH,
            keep_backup=self.settings.value(SETTINGS_BACKUP, False, type=bool),
            left_out=left_out,
            parent=self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        where, keep_backup = dialog.where(), dialog.keep_backup()
        dialog.deleteLater()
        if not accepted:
            return
        self.settings.setValue(SETTINGS_WHERE, where)
        self.settings.setValue(SETTINGS_BACKUP, keep_backup)
        self._crop_to_equal_lateral_dimensions(datasets, sizes, where, keep_backup)

    def _crop_to_equal_lateral_dimensions(
        self,
        datasets: list[ExperimentItem],
        sizes: list[tuple[int, int]],
        where: str,
        keep_backup: bool,
    ) -> None:
        (nx, ny), crops = lateral_crops(sizes, where)
        cropped: list[str] = []
        failed: list[str] = []
        with self.one_browser_refresh():
            for item, crop, name in zip(datasets, crops, self.experiment.list_names(datasets)):
                if crop.removed == (0, 0):
                    continue
                try:
                    removed = crop_as_stored(item.full_stack, crop)  # (the first ones stored, for a macro)
                    result = crop_laterally(item.full_stack, crop)
                    if keep_backup and self.experiment.backup_for(item.item_id) is None:
                        self._create_backup(item.item_id)
                except ValueError as exc:
                    failed.append(f"{name}: {exc}")
                    continue
                self._record_image_operation(
                    result,
                    item,
                    "equal_lateral_dimensions",
                    function_name="SetEqualLateralDimensions",
                    rows_removed=list(removed.x),
                    columns_removed=list(removed.y),
                    size=[nx, ny],
                    where=where,
                )
                updated = self.experiment.update_stack(
                    item.item_id, result, update_name=False, whole=True
                )
                updated.kind = "processed"
                self._refresh_views_of_item(updated)
                cropped.append(item.name)
            self._refresh_browser()
        self._sync_processing_target()
        if cropped:
            self._mark_experiment_dirty("equal_lateral_dimensions")
            count = len(cropped)
            self.notify(
                f"{count} dataset{'' if count == 1 else 's'} cropped to "
                f"{nx} rows (x) × {ny} columns (y)."
            )
        if failed:
            QMessageBox.warning(self, TITLE, "Not cropped:\n" + "\n".join(failed))
