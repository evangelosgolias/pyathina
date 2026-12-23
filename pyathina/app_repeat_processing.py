"""Image > Repeat Processing… on the main window: the steps one dataset's
history records, made again on other datasets (pyathina.repeat_processing),
each into a new dataset beside it, so that no dataset chosen changes. The
new dataset's history records each step again, with where it came from.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import complex_data
from pyathina.analysis import source_metadata
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.chunks import ChunkRunCancelled
from pyathina.cursors import wait_cursor
from pyathina.experiment import ExperimentItem
from pyathina.image_frame import image_frame_record
from pyathina.models import ImageStack
from pyathina.repeat_processing import check_target, history, run_step, steps_of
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
        images = self._repeat_images()
        return [
            (item.item_id, name, complex_data.is_complex(item.full_stack.data))
            for item, name in zip(images, self.experiment.list_names(images))
        ]

    def _repeat_labels(self) -> dict[str, str]:
        """The datasets' names in the dialog, by their ids."""
        images = self._repeat_images()
        return dict(zip((item.item_id for item in images), self.experiment.list_names(images)))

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
        labels = self._repeat_labels()
        dialog = RepeatProcessingDialog(
            [(item.item_id, labels[item.item_id], steps_of(item.full_stack)) for item in sources],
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
        targets = [self.experiment.get(str(target_id)) for target_id in target_ids]
        targets = [
            target for target in targets
            if target is not None and target.full_stack is not None and target.item_id != source.item_id
        ]
        made: list[str] = []
        failed: list[str] = []
        labels = self._repeat_labels()
        if not chosen or not targets:
            return made
        total = len(chosen) * len(targets)

        def work(progress) -> list[tuple[ExperimentItem, ImageStack]]:
            # In a worker thread: no Qt. A cancelled run makes no dataset.
            results = []
            for number, target in enumerate(targets):
                stack = target.full_stack
                try:
                    check_target(stack, [step.record for step in chosen])
                    origin = source_metadata(
                        target, data_browser_path=self.experiment.item_path(target.item_id)
                    )
                    for place, step in enumerate(chosen):
                        done = number * len(chosen) + place
                        # The record is the step's there (its sizes, layers,
                        # FoVRot, how the images lay before it), not the source's.
                        before = image_frame_record(stack)
                        stack, details = run_step(
                            stack, step.record, after_chunk=lambda *_chunks: progress(done, total)
                        )
                        self._record_image_operation(
                            stack,
                            target,
                            str(step.record.get("operation", "")),
                            function_name=str(step.record.get("function", "")),
                            source_record={**origin, **before},
                            **details,
                            repeated_from={"dataset": source.name, "step": step.index + 1},
                        )
                        progress(done + 1, total)
                except ChunkRunCancelled:
                    raise
                except ValueError as exc:
                    failed.append(f"{labels.get(target.item_id, target.name)}: {exc}")
                    continue
                except Exception as exc:  # noqa: BLE001 (memory, …): the others go on
                    failed.append(f"{labels.get(target.item_id, target.name)}: {type(exc).__name__}: {exc}")
                    continue
                results.append((target, stack))
            return results

        count = len(targets)
        dialog = WorkProgressDialog(
            f"Repeating {len(chosen)} step{'' if len(chosen) == 1 else 's'} "
            f"on {count} dataset{'' if count == 1 else 's'}…",
            total,
            self,
            stopping_text="Stopping after this step…",
        )
        dialog.setWindowTitle(TITLE)
        QApplication.setOverrideCursor(wait_cursor())
        self._chunk_runs += 1  # autosave and closing athina wait
        try:
            results = run_with_progress(
                work, dialog, lambda _done, _total: ChunkRunCancelled("Cancelled: no dataset was made.")
            )
        except ChunkRunCancelled as exc:
            self.notify(str(exc))
            return made
        finally:
            self._chunk_runs -= 1
            QApplication.restoreOverrideCursor()
            dialog.finish()
        with self.one_browser_refresh():
            while results:
                target, stack = results.pop(0)
                name = f"{target.name}{suffix}"
                stack.name = name
                item = self.experiment.add_stack(
                    stack, name=name, kind="processed", derived=True, parent_id=target.parent_id
                )
                made.append(item.item_id)
            self._refresh_browser(select_id=made[-1] if made else None)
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
