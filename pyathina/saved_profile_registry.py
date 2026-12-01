from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyathina.profileviewer import SavedProfileWindow


class SavedProfileWindowRegistry:
    """Track primary and duplicate saved-profile graph windows."""

    def __init__(
        self,
        primary: dict[str, "SavedProfileWindow"],
        additional: dict[str, "SavedProfileWindow"],
    ) -> None:
        self.primary = primary
        self.additional = additional

    def entries(self) -> list[tuple[str, "SavedProfileWindow"]]:
        entries = list(self.primary.items())
        entries.extend(self.additional.items())
        return entries

    def viewers_for_item(self, item_id: str) -> list["SavedProfileWindow"]:
        item_id = str(item_id)
        viewers: list["SavedProfileWindow"] = []
        primary = self.primary.get(item_id)
        if primary is not None:
            viewers.append(primary)
        viewers.extend(
            window
            for window in self.additional.values()
            if str(getattr(window, "item_id", "")) == item_id
        )
        return viewers

    def first_for_item(self, item_id: str) -> "SavedProfileWindow | None":
        viewers = self.viewers_for_item(item_id)
        return viewers[0] if viewers else None

    def window_index(self, window: "SavedProfileWindow") -> int:
        item_id = str(getattr(window, "item_id", ""))
        for index, candidate in enumerate(self.viewers_for_item(item_id), start=1):
            if candidate is window:
                return index
        return 1

    def register(
        self,
        window: "SavedProfileWindow",
        item_id: str,
        *,
        display_id: str | None = None,
    ) -> str:
        item_id = str(item_id)
        requested = str(display_id or item_id)
        if requested == item_id and item_id not in self.primary:
            self.primary[item_id] = window
            return item_id
        if requested == item_id:
            requested = f"{item_id}:{uuid.uuid4().hex}"
        display_id = self._unique_additional_id(requested)
        self.additional[display_id] = window
        return display_id

    def unregister(self, window: "SavedProfileWindow") -> None:
        item_id = str(getattr(window, "item_id", ""))
        display_id = str(getattr(window, "profile_display_id", item_id))
        is_primary = self.primary.get(item_id) is window
        if is_primary:
            self.primary.pop(item_id, None)
        else:
            self.additional.pop(display_id, None)
        if is_primary:
            self._promote_first_additional(item_id)

    def _promote_first_additional(self, item_id: str) -> None:
        replacement_id = next(
            (
                candidate_id
                for candidate_id, candidate in self.additional.items()
                if str(getattr(candidate, "item_id", "")) == item_id
            ),
            None,
        )
        if replacement_id is None:
            return
        replacement = self.additional.pop(replacement_id)
        replacement.profile_display_id = item_id
        self.primary[item_id] = replacement

    def _unique_additional_id(self, display_id: str) -> str:
        candidate = str(display_id)
        if candidate not in self.primary and candidate not in self.additional:
            return candidate
        while True:
            candidate = f"{display_id}:{uuid.uuid4().hex}"
            if candidate not in self.primary and candidate not in self.additional:
                return candidate
