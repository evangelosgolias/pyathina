"""Image > Repeat Processing…: the dialog (pyathina.repeat_processing).

From: a dataset whose history records steps; its steps, the repeatable
ones ticked, the others greyed with why (as a tooltip); To: the datasets to
repeat them on (the Data Browser's selection ticked), of the values the
first step takes: complex ones for an extraction; the name each new
dataset gets (the dataset's name and a suffix). Nothing chosen changes:
each gets a new dataset beside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from pyathina.repeat_processing import Step, fitting, misfit, start_values
from pyathina.theme import set_label_role

TITLE = "Repeat Processing"
DEFAULT_SUFFIX = "_proc"


def _skipped_note(skipped) -> str:
    """Which steps are not repeated, under the list of steps."""
    if not skipped:
        return ""
    if len(skipped) == 1:
        step = skipped[0]
        which = f"Step {step.index + 1} ({step.title}) is not repeated"
    else:
        numbers = [str(step.index + 1) for step in skipped]
        which = f"Steps {', '.join(numbers[:-1])} and {numbers[-1]} are not repeated"
    return f"{which}: the steps ticked are made on each dataset as it is."


class Target(NamedTuple):
    item_id: str
    name: str
    complex: bool = False  # holds complex values


class RepeatProcessingDialog(QDialog):
    """``sources``: (id, name, steps) of datasets with a history;
    ``targets``: (id, name, holds complex values) of the datasets steps can
    be repeated on."""

    def __init__(
        self,
        sources: Sequence[tuple[str, str, list[Step]]],
        targets: Sequence[tuple[str, str]],
        *,
        source_id: str = "",
        selected_ids: Sequence[str] = (),
        suffix: str = DEFAULT_SUFFIX,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.sources = list(sources)
        self.targets = [Target(*target) for target in targets]
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_source = QComboBox()
        for item_id, name, _steps in self.sources:
            self.cmb_source.addItem(name, item_id)
        form.addRow("From", self.cmb_source)
        layout.addLayout(form)

        layout.addWidget(QLabel("Steps, in the order they were made:"))
        self.list_steps = QListWidget()
        self.list_steps.setMinimumHeight(120)
        # A long step is shortened, with its whole text in its tooltip.
        self.list_steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.list_steps)
        self.lbl_skipped = QLabel()
        self.lbl_skipped.setWordWrap(True)
        layout.addWidget(self.lbl_skipped)

        self.lbl_targets = QLabel("Repeat them on:")
        layout.addWidget(self.lbl_targets)
        self.list_targets = QListWidget()
        self.list_targets.setMinimumHeight(120)
        for item_id, name, _complex in self.targets:
            entry = QListWidgetItem(name)
            entry.setData(Qt.ItemDataRole.UserRole, item_id)
            entry.setFlags(entry.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            entry.setCheckState(
                Qt.CheckState.Checked if item_id in selected_ids else Qt.CheckState.Unchecked
            )
            self.list_targets.addItem(entry)
        layout.addWidget(self.list_targets)

        name_row = QFormLayout()
        self.edit_suffix = QLineEdit(suffix)
        self.edit_suffix.setToolTip("Each new dataset is named after its dataset, with this added")
        name_row.addRow("New names end with", self.edit_suffix)
        layout.addLayout(name_row)
        note = QLabel(
            "Each dataset ticked gets a new dataset beside it, with the steps "
            "made in order (on every chunk of 4D data); the datasets "
            "themselves do not change."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        layout.addWidget(note)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_repeat = QPushButton()
        self.btn_repeat.setDefault(True)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_repeat.clicked.connect(self.accept)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_repeat)
        layout.addLayout(buttons)

        self._skipped_text = ""  # which steps are not repeated
        index = max(0, self.cmb_source.findData(source_id))
        self.cmb_source.setCurrentIndex(index)
        self._fill_steps()
        self.cmb_source.currentIndexChanged.connect(self._fill_steps)
        self.list_steps.itemChanged.connect(self._refresh)
        self.list_targets.itemChanged.connect(self._refresh)
        self.edit_suffix.textChanged.connect(self._refresh)
        self._refresh()

    # ------------------------------------------------------------ fill
    def _fill_steps(self, *_args) -> None:
        self.list_steps.blockSignals(True)
        self.list_steps.clear()
        steps = self._steps()
        skipped = []  # the steps before that are not repeated
        candidates = []
        for step in steps:
            if not step.repeatable:
                skipped.append(step)
            elif not (skipped and step.one_layer):
                candidates.append(step)
        fits = {step.index for step in fitting(candidates)}
        skipped = []
        for step in steps:
            text = f"{step.index + 1}. {step.title}"
            entry = QListWidgetItem(text)
            entry.setData(Qt.ItemDataRole.UserRole, step.index)
            entry.setFlags(entry.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            entry.setCheckState(Qt.CheckState.Checked)
            entry.setToolTip(text)
            if not step.repeatable:
                skipped.append(step)
                entry.setCheckState(Qt.CheckState.Unchecked)
                entry.setFlags(entry.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                entry.setToolTip(f"{text}: {step.reason}.")
            elif skipped and step.one_layer:
                # After layers removed or a fit of one layer, the layer's
                # number may be another layer there: ticked only by choice.
                entry.setCheckState(Qt.CheckState.Unchecked)
                entry.setToolTip(
                    f"{text}\nMade on one layer, whose number may be another "
                    "layer in the other datasets: tick it if it fits."
                )
            elif step.index not in fits:
                entry.setCheckState(Qt.CheckState.Unchecked)
                entry.setToolTip(
                    f"{text}\nIt takes {step.takes} values, and the steps "
                    "after it others: untick them to repeat it."
                )
            self.list_steps.addItem(entry)
        self.list_steps.blockSignals(False)
        self._skipped_text = _skipped_note(skipped)
        # The source is not a target of its own steps.
        source = self.source_id()
        self.list_targets.blockSignals(True)
        for row, target in enumerate(self.targets):
            if target.item_id == source:
                self.list_targets.item(row).setCheckState(Qt.CheckState.Unchecked)
        self.list_targets.blockSignals(False)
        self._refresh()

    def _steps(self) -> list[Step]:
        return self.sources[self.cmb_source.currentIndex()][2] if self.sources else []

    def _refresh(self, *_args) -> None:
        if not hasattr(self, "btn_repeat"):
            return
        chosen = set(self.step_indexes())
        steps = [step for step in self._steps() if step.index in chosen]
        start = start_values(steps)
        found = misfit(steps)
        # Datasets of the values the steps start from; a ticked one hidden
        # for a while keeps its tick.
        self.list_targets.blockSignals(True)
        for row, target in enumerate(self.targets):
            other = start != "any" and target.complex != (start == "complex")
            self.list_targets.item(row).setHidden(target.item_id == self.source_id() or other)
        self.list_targets.blockSignals(False)
        if start == "complex":
            self.lbl_targets.setText("Repeat them on (complex datasets):")
        elif start == "real" and any(target.complex for target in self.targets):
            self.lbl_targets.setText("Repeat them on (datasets of real values):")
        else:
            self.lbl_targets.setText("Repeat them on:")
        notes = [self._skipped_text]
        if found is not None:
            step, values = found
            notes.append(
                f"Step {step.index + 1} ({step.title}) takes {step.takes} values, "
                f"but the steps ticked before it leave {values} ones."
            )
        self.lbl_skipped.setText("\n".join(note for note in notes if note))
        self.lbl_skipped.setVisible(bool(self.lbl_skipped.text()))
        count = len(self.target_ids())
        self.btn_repeat.setText(f"Repeat on {count} Dataset{'' if count == 1 else 's'}")
        self.btn_repeat.setEnabled(
            count > 0 and bool(steps) and found is None and bool(self.suffix())
        )

    # ---------------------------------------------------------- choice
    def source_id(self) -> str:
        return str(self.cmb_source.currentData() or "")

    def step_indexes(self) -> list[int]:
        return [
            int(entry.data(Qt.ItemDataRole.UserRole))
            for entry in (self.list_steps.item(row) for row in range(self.list_steps.count()))
            if entry.flags() & Qt.ItemFlag.ItemIsEnabled and entry.checkState() == Qt.CheckState.Checked
        ]

    def target_ids(self) -> list[str]:
        return [
            str(entry.data(Qt.ItemDataRole.UserRole))
            for entry in (self.list_targets.item(row) for row in range(self.list_targets.count()))
            if not entry.isHidden() and entry.checkState() == Qt.CheckState.Checked
        ]

    def suffix(self) -> str:
        return self.edit_suffix.text().strip()
