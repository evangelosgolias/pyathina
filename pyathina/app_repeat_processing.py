"""Image > Repeat Processing… on the main window: the steps one dataset's
history records, made again on other datasets (pyathina.repeat_processing),
each into a new dataset beside it, so that no dataset chosen changes. The
new dataset's history records each step again, with where it came from.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import complex_data
from pyathina.cursors import wait_cursor

from pyathina.experiment import ExperimentItem
from pyathina.repeat_processing import history, run_step, steps_of
from pyathina.repeat_processing_dialog import DEFAULT_SUFFIX, TITLE, RepeatProcessingDialog

SETTINGS_SUFFIX = "repeat_processing/suffix"


class RepeatProcessingMixin:
    """Repeat Processing… for the main window."""

    def _repeat_images(self) -> list[ExperimentItem]:
        """Image datasets steps can come from or be repeated on (backups
        are never processed)."""
        return [
            item
            for item in self.experiment.items()
            if item.is_image and item.full_stack is not None and item.kind != "backup"
        ]

    def _repeat_targets(self) -> list[tuple[str, str, bool]]:
        """Datasets steps can be repeated on (id, name, holds complex
        values); the dialog shows those the chosen steps can start from."""
        return [
            (item.item_id, item.name, complex_data.is_complex(item.full_stack.data))
            for item in self._repeat_images()
        ]

    def _repeat_sources(self) -> list[ExperimentItem]:
        return [item for item in self._repeat_images() if any(
            step.repeatable for step in steps_of(item.full_stack)
        )]

    def can_repeat_processing(self) -> bool:
        images = self._repeat_images()
        return len(images) >= 2 and any(history(item.full_stack) for item in images)

    def repeat_processing(self) -> None:
        """Image > Repeat Processing…: choose a dataset's steps and the
        datasets to make them on."""
        sources = self._repeat_sources()
        if not sources:
            QMessageBox.information(
                self,
                TITLE,
                "No dataset has steps that can be repeated: binning, "
                "resampling, Flip Stack, Rotate, filters, Flatten background, "
                "Threshold, Edges, or on complex values Extract to dataset "
                "and Remove phase ramp.",
            )
            return
        selected = [str(item_id) for item_id in self.workspace.selected_item_ids()]
        source_ids = [item.item_id for item in sources]
        front = getattr(self, "active_window_id", None)
        source_id = next(
            (item_id for item_id in [front, *selected] if item_id in source_ids), source_ids[0]
        )
        dialog = RepeatProcessingDialog(
            [(item.item_id, item.name, steps_of(item.full_stack)) for item in sources],
            self._repeat_targets(),
            source_id=source_id,
            selected_ids=[item_id for item_id in selected if item_id != source_id],
            suffix=str(self.settings.value(SETTINGS_SUFFIX, DEFAULT_SUFFIX)) or DEFAULT_SUFFIX,
            parent=self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        choice = (dialog.source_id(), dialog.step_indexes(), dialog.target_ids(), dialog.suffix())
        dialog.deleteLater()
        if not accepted:
            return
        source_id, indexes, target_ids, suffix = choice
        self.settings.setValue(SETTINGS_SUFFIX, suffix)
        self.repeat_steps(source_id, indexes, target_ids, suffix=suffix)

    def repeat_steps(self, source_id: str, indexes, target_ids, *, suffix: str = DEFAULT_SUFFIX) -> list[str]:
        """Make steps ``indexes`` of ``source_id``'s history on each of
        ``target_ids``, each into a new dataset named after it with
        ``suffix``; returns the new datasets' ids."""
        source = self.experiment.get(str(source_id))
        if source is None or source.full_stack is None:
            return []
        steps = {step.index: step for step in steps_of(source.full_stack)}
        chosen = [steps[index] for index in indexes if index in steps and steps[index].repeatable]
        made: list[str] = []
        failed: list[str] = []
        if not chosen:
            return made
        QApplication.setOverrideCursor(wait_cursor())
        try:
            with self.one_browser_refresh():
                for target_id in target_ids:
                    target = self.experiment.get(str(target_id))
                    if target is None or target.full_stack is None or target.item_id == source.item_id:
                        continue
                    stack = target.full_stack
                    try:
                        for step in chosen:
                            # The record is the step's there (its sizes,
                            # layers, FoVRot), not the source's.
                            stack, details = run_step(stack, step.record)
                            self._record_image_operation(
                                stack,
                                target,
                                str(step.record.get("operation", "")),
                                function_name=str(step.record.get("function", "")),
                                **details,
                                repeated_from={"dataset": source.name, "step": step.index + 1},
                            )
                    except ValueError as exc:
                        failed.append(f"{target.name}: {exc}")
                        continue
                    except Exception as exc:  # noqa: BLE001 (memory, …): the others go on
                        failed.append(f"{target.name}: {type(exc).__name__}: {exc}")
                        continue
                    name = f"{target.name}{suffix}"
                    stack.name = name
                    item = self.experiment.add_stack(
                        stack, name=name, kind="processed", derived=True, parent_id=target.parent_id
                    )
                    made.append(item.item_id)
                self._refresh_browser(select_id=made[-1] if made else None)
        finally:
            QApplication.restoreOverrideCursor()
        if made:
            self._mark_experiment_dirty("repeat_processing")
            count = len(made)
            self.notify(
                f"{len(chosen)} step{'' if len(chosen) == 1 else 's'} of {source.name} repeated: "
                f"{count} new dataset{'' if count == 1 else 's'}."
            )
        if failed:
            QMessageBox.warning(self, TITLE, "Not repeated on:\n" + "\n".join(failed))
        return made
