"""The Data Browser's side of the sets of spectra
(:mod:`pyathina.spectrum_sets`): the sets kept current in the windows that
step through them (Peak fitting, the sum rules, the 1D operations), a
spectrum of a set shown for the 1D operations (its window becomes their
target), and the last 1D operation made on every spectrum of a set, the
results saved in a new folder (which is a set of its own). MainWindow takes
these methods from :class:`SetsMixin`; the bar is :mod:`pyathina.set_bar`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.formatting import axis_unit, name_part, one_unit_missing
from pyathina.profile_operations import operation_label, repeat_operation
from pyathina.spectrum_sets import SpectrumSet, find_sets


class SetsMixin:
    """The set methods of MainWindow (``self`` is the main window)."""

    def _init_sets(self) -> None:
        self.one_d_operations.set_member_requested.connect(self._show_set_member)
        self.one_d_operations.set_operation_requested.connect(self.apply_operation_to_set)
        # Chosen, a set went to its first spectrum, and opened its window,
        # though the profile the operations act on is one of the set.
        self.one_d_operations.set_bar.preferred_member = lambda: getattr(
            self._one_d_operations_target, "item_id", None
        )

    def _spectrum_sets(self) -> list[SpectrumSet]:
        return find_sets(self.experiment)

    def _refresh_spectrum_sets(self) -> None:
        """Give every window with a set bar the sets as they are now."""
        panel = getattr(self, "one_d_operations", None)
        if panel is None:  # still being built
            return
        sets = find_sets(self.experiment)
        for window in list(self.peak_fit_windows):
            window.set_sets(sets)
        window = self.sum_rules_window
        if window is not None:
            window.set_sets(self._sum_rule_sets(*window.source_ids(), sets=sets))
        panel.set_sets(sets)

    def _show_set_member(self, item_id: str) -> None:
        """A spectrum of a set for the 1D operations: its window (open, or
        opened) comes to the front and becomes their target."""
        item = self.experiment.get(str(item_id))
        if item is None or item.profile is None:
            return
        window = self._saved_profile_viewer_for_item(item.item_id)
        if window is None:
            window = self.display_saved_profile(item)
            if window is None:
                return
        else:
            window.show()
            window.raise_()
        self._set_1d_operations_target(window)

    def _set_label(self, spectrum_set: SpectrumSet) -> str:
        """The image or folder a set is made of."""
        if spectrum_set.kind == "areas":
            image = self.experiment.get(spectrum_set.source_id)
            return image.name if image is not None else "set"
        folder = self.experiment.get_folder(spectrum_set.source_id)
        return folder.name if folder is not None else "set"

    def apply_operation_to_set(
        self, spectrum_set: SpectrumSet, operation: dict
    ) -> list[ExperimentItem]:
        """Make an operation of the 1D operations (its ``last_operation``)
        on every spectrum of a set; the results go to a new folder in the
        current one, each with how it was made. Returns the saved
        datasets."""
        label = operation_label(operation)
        members = [
            self.experiment.get(item_id) for item_id in spectrum_set.members
        ]
        members = [item for item in members if item is not None and item.is_line_profile]
        if not label or not members:
            return []
        made = []
        failed = []
        by_numbers = []  # the region taken by its numbers: one has no unit
        for item in members:
            profile = item.profile
            axis = profile.dims[0]
            x = np.asarray(
                profile.coords[axis].values if axis in profile.coords else np.arange(profile.size),
                dtype=np.float64,
            )
            try:
                values, name, details = repeat_operation(
                    operation, x, self._profile_values(item), self._profile_axis_label(profile),
                    angle_period=self._profile_angle_period(item),
                )
            except ValueError as exc:
                failed.append(f"{spectrum_set.name_of(item.item_id)}: {exc}")
                continue
            made.append((item, x, values, name, details))
            if operation.get("kind") == "region" and one_unit_missing(
                self._profile_x_unit(profile), axis_unit(operation.get("x_label") or "").strip()
            ) and operation.get("x_label") is not None:
                by_numbers.append(spectrum_set.name_of(item.item_id))
        saved = []
        if made:
            result_name = made[0][3]
            safe = name_part(result_name) or "operation"
            folder = self._new_folder(f"{self._set_label(spectrum_set)} {safe}")
            with self.one_browser_refresh():  # one refresh, not one per spectrum
                for item, x, values, name, details in made:
                    details = dict(details)
                    details["set"] = {"name": spectrum_set.name, "kind": spectrum_set.kind}
                    result = self._save_saved_profile_operation(
                        SimpleNamespace(item_id=item.item_id), x, values, name, details,
                        display=False, show_on_source=False, parent_id=folder.folder_id,
                    )
                    if result is not None:
                        saved.append(result)
                self._refresh_browser(select_id=folder.folder_id)
            self.statusBar().showMessage(
                f"{label}: {len(saved)} spectra saved in "
                f"{self.experiment.folder_path(folder.folder_id)}"
                + (f". No unit to compare, the region taken by its numbers: {', '.join(by_numbers)}" if by_numbers else "")
            )
        if failed:
            QMessageBox.information(
                self,
                "Apply to all",
                f"{label} was made on {len(saved)} of {len(members)} spectra. "
                "Not on:\n" + "\n".join(failed),
            )
        return saved
