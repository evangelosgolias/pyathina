"""The Data Browser's tool windows: the attribute of MainWindow that holds
each kind, and whether its windows close with the experiment.

A kind is one window (None until it opens), a list or a dict of windows.
Before another experiment replaces the open one (New, Open, Import Igor)
and when athina quits, ``MainWindow._close_data_windows`` closes the kinds
marked CLOSES, in the order listed, and forgets them. The kinds marked
STAYS show no data, or read whichever experiment is open, so they stay.

tests/test_tool_windows.py checks that every window attribute of
MainWindow is listed here, so a new kind of window can never be left
showing the data of an experiment that was closed.
"""

from __future__ import annotations

CLOSES = "closes with the experiment"
STAYS = "stays open"

TOOL_WINDOWS: dict[str, str] = {
    # Closed in this order (the image windows before the live profiles
    # drawn from them, as before).
    "figure_windows": CLOSES,  # before the windows they follow
    "spectral_pca_windows": CLOSES,  # stay listed while a worker runs
    "pca_background_windows": CLOSES,
    "profile_baseline_windows": CLOSES,
    "xps_background_windows": CLOSES,
    "stitch_windows": CLOSES,
    "peak_fit_windows": CLOSES,
    "particle_analysis_windows": CLOSES,
    "domain_polar_windows": CLOSES,
    "fft_filter_windows": CLOSES,
    "image_rotation_windows": CLOSES,
    "slice_viewer_windows": CLOSES,
    "overlay_windows": CLOSES,
    "stitch_images_windows": CLOSES,
    "stack_display_windows": CLOSES,
    "interactive_xmcd_windows": CLOSES,
    "saved_profile_windows": CLOSES,
    "saved_profile_overview_windows": CLOSES,
    "metadata_windows": CLOSES,
    "notebook_windows": CLOSES,
    "python_console_window": CLOSES,
    "macro_results_windows": CLOSES,
    "xmld_fit_windows": CLOSES,
    "moment_fit_windows": CLOSES,
    "magnetization_windows": CLOSES,
    "z_profile_window": CLOSES,
    "t_profile_window": CLOSES,
    "line_profile_window": CLOSES,
    "xps_profile_window": CLOSES,
    "line_slice_window": CLOSES,
    # They follow the active window or the open experiment, or show none.
    "drawing_palette": STAYS,
    "angle_histogram_window": STAYS,
    "rgb_composite_window": STAYS,
    "reference_fit_window": STAYS,
    "update_window": STAYS,
    "sum_rules_window": STAYS,
    "quantify_window": STAYS,
    "xps_reference_window": STAYS,
    "macros_window": STAYS,
    "scan_window": STAYS,
    "shortcut_cheatsheet": STAYS,
    "task_center": STAYS,
    "spaces_panel": STAYS,
    # Closed or shut down when athina quits (MainWindow.closeEvent).
    "experiment_browser_windows": STAYS,
    "processing_window": STAYS,
    "one_d_operations_window": STAYS,
    "four_d_processing_window": STAYS,
    "individual_processing_windows": STAYS,
}

# Kinds closed together with another kind, by its closing code.
CLOSED_WITH: dict[str, str] = {
    "additional_stack_display_windows": "stack_display_windows",
    # Each closes with the image window it was drawn on.
    "xps_profile_windows": "stack_display_windows",
    "additional_saved_profile_windows": "saved_profile_windows",
    "folder_note_windows": "metadata_windows",
}

# Kinds whose closed windows stay listed until they forget themselves (a
# busy window closes when its worker ends; quitting must still see it).
STAY_LISTED = frozenset({"spectral_pca_windows"})


def kinds_closing_with_experiment() -> list[str]:
    return [kind for kind, closes in TOOL_WINDOWS.items() if closes == CLOSES]


def windows_of(value) -> list:
    """The windows of one kind: none, one, or those of a list or dict."""
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def forget_windows(owner, kind: str) -> None:
    """Empty the list or dict of a kind, or set its one window to None."""
    value = getattr(owner, kind)
    if isinstance(value, (dict, list, set)):
        value.clear()
    else:
        setattr(owner, kind, None)
