from __future__ import annotations


class WorkspaceLayoutController:
    """Small stateless helpers for saving and restoring workspace layouts."""

    @staticmethod
    def saved_layout_space_keys(layout: dict) -> set[str]:
        """Return window assignment keys described by a saved layout."""
        keys = set()
        windows = layout.get("windows", {})
        if isinstance(windows, dict):
            keys.update(f"image:{item_id}" for item_id in windows)
        profiles = layout.get("profile_windows", {})
        if isinstance(profiles, dict):
            keys.update(f"profile:{item_id}" for item_id in profiles)
        overviews = layout.get("profile_overviews", {})
        if isinstance(overviews, dict):
            keys.update(
                f"profile_overview:{source_id}" for source_id in overviews
            )
        live_profiles = layout.get("live_profiles", {})
        if isinstance(live_profiles, dict):
            live_key_map = {
                "z_profile": "live_profile:z",
                "line_profile": "live_profile:line",
                "line_slice": "live_profile:plane",
            }
            keys.update(
                live_key
                for profile_key, live_key in live_key_map.items()
                if isinstance(live_profiles.get(profile_key), dict)
            )
        if layout.get("experimental_visible", False):
            keys.add("experimental")
        panels = layout.get("individual_processing_panels", {})
        if isinstance(panels, dict):
            keys.update(
                f"operation_panel:{panel_id}"
                for panel_id, state in panels.items()
                if isinstance(state, dict) and state.get("visible")
            )
        return keys

    @staticmethod
    def view_range_state(view_range) -> list[list[float]]:
        if (
            not isinstance(view_range, (list, tuple))
            or len(view_range) != 2
        ):
            return []
        result = []
        for axis_range in view_range:
            if (
                not isinstance(axis_range, (list, tuple))
                or len(axis_range) != 2
            ):
                return []
            result.append([float(axis_range[0]), float(axis_range[1])])
        return result
