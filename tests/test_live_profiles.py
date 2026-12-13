"""Tests of profiles, through the main window."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF, QRect, QRectF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from pyathina.analysis import get_analysis_metadata
from pyathina.drawing import PROFILE_KIND
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.processing import line_slice_from_stack
from pyathina.profile_sampling import sample_line_profile_from_surface
from pyathina.profileviewer import SavedProfileWindow
from pyathina.theme import widget_role
from pyathina.viewer import LINE_END_COLOR, LINE_START_COLOR
from pyathina.zprofile import ZProfileScaleDialog
from tests.main_window_case import MainWindowTestCase


def _profile_marks(display, *, shown_only: bool = True) -> dict:
    """The saved-profile marks on an image window (drawing objects), by the
    saved profile's item id."""
    return {
        item.record["source"]: item
        for item in display.viewer.drawing_layer.items()
        if item.kind == PROFILE_KIND and (item.isVisible() or not shown_only)
    }



class LiveProfileTests(MainWindowTestCase):
    """Profiles: the live line, plane, Z and XPS profile windows of an image,
    and saved profiles with their windows and tags."""

    def test_display_imported_profile_without_analysis_metadata(self) -> None:
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0]),
            dims=("x",),
            coords={
                "x": xr.DataArray(
                    np.array([40.0, 40.5, 41.0]),
                    dims=("x",),
                    attrs={"long_name": "Kinetic Energy", "units": "eV"},
                ),
            },
            attrs={"units": "ct"},
            name="Clean_Prof1",
        )
        item = self.window.experiment.add_profile(
            profile,
            name="Clean_Prof1",
            kind="Igor wave",
        )

        self.window.display_experiment_item(item.item_id)

        viewers = self.window._saved_profile_viewers_for_item(item.item_id)
        self.assertEqual(len(viewers), 1)
        self.assertTrue(viewers[0].isVisible())
        self.assertIn("Clean_Prof1", viewers[0].windowTitle())

    def test_profile_spacing_toggle_returns_to_measure_mode(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.linspace(0.0, 10.0, 11),
            np.linspace(1.0, 2.0, 11),
            0.0,
            "stack",
            ((0.0, 0.0), (1.0, 1.0)),
            1,
        )

        window.btn_measure.setChecked(True)
        window.btn_measure_avg.setChecked(True)
        self.assertFalse(window.btn_set_scale.isEnabled())
        self.assertFalse(window.btn_mark_distance.isEnabled())
        window.btn_measure_avg.setChecked(False)

        self.assertTrue(window.btn_measure.isChecked())
        self.assertFalse(window.btn_measure_avg.isChecked())
        self.assertTrue(window.btn_mark_distance.isEnabled())
        self.assertIn("Δx", window.measurement_label.text())

    def test_saved_profile_window_has_measure_controls(self) -> None:
        window = SavedProfileWindow(
            "profile-id",
            "imported",
            np.linspace(0.0, 4.0, 5),
            np.array([1.0, 2.0, 4.0, 3.0, 2.0]),
            x_label="distance (um)",
            y_label="Signal",
            profile_type="Igor wave",
            source_name="imported",
        )
        self.addCleanup(window.close)

        window.btn_measure.setChecked(True)
        window.btn_measure_avg.setChecked(True)
        self.assertFalse(window.btn_set_scale.isEnabled())
        self.assertFalse(window.btn_mark_distance.isEnabled())
        window.btn_measure_avg.setChecked(False)

        self.assertTrue(window.btn_measure.isChecked())
        self.assertFalse(window.btn_measure_avg.isChecked())
        self.assertTrue(window.btn_set_scale.isEnabled())
        self.assertTrue(window.btn_mark_distance.isEnabled())
        self.assertIn("Δx", window.measurement_label.text())

    def test_1d_measurement_handles_clamp_to_visible_edge_without_moving(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.linspace(0.0, 100.0, 101),
            np.linspace(0.0, 1.0, 101),
            0.0,
            "stack",
            ((0.0, 0.0), (1.0, 1.0)),
            1,
        )
        window.btn_measure.setChecked(True)
        window._move_crosshair(0, 80.0, 0.8)
        window.plot_widget.setXRange(0.0, 10.0, padding=0.0)
        window.plot_widget.setYRange(0.0, 0.2, padding=0.0)
        self.app.processEvents()

        self.assertEqual(window._measure_points_raw[0], (80.0, 0.8))
        target = window._measure_crosshairs[0]["target"]
        self.assertLessEqual(float(target.pos().x()), 10.0)
        self.assertLessEqual(float(target.pos().y()), 0.2)
        self.assertGreaterEqual(float(target.pos().x()), 0.0)
        self.assertGreaterEqual(float(target.pos().y()), 0.0)

    def test_xps_profiles_from_saved_settings_for_selected_images(self) -> None:
        def image(name: str, start_voltage: float) -> str:
            data = np.broadcast_to(
                start_voltage + np.arange(12, dtype=np.float64), (1, 8, 12)
            ).copy()
            stack = ImageStack(data, name=name)
            stack.data_array.attrs["Start Voltage"] = {
                "value": start_voltage,
                "units": "V",
            }
            stack.data_array.attrs["Photon Energy"] = {
                "value": 100.0,
                "units": "eV",
            }
            return self.window.add_stack_to_experiment(stack)

        first = image("spec_a", 10.0)
        second = image("spec_b", 30.0)
        layered = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 12)), name="layers")
        )
        provider = self.window.workspace.xps_saved_settings_provider
        self.assertFalse(provider())
        with patch("pyathina.app.QMessageBox.information") as information:
            self.assertEqual(
                self.window.xps_profiles_from_saved_settings([first]), []
            )
        information.assert_called_once()

        self.window.display_experiment_item(first)
        display = self.window.stack_display_windows[first]
        self.window._set_active_window(first, display)
        display.viewer._set_line_roi_points(QPointF(2.0, 2.0), QPointF(6.0, 2.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        xps_window = self.window.xps_profile_window
        display.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        xps_window.spin_epp.setValue(0.25)
        self.window.set_xps_scale_from_markers(xps_window)
        self.window.save_xps_profile_parameters(xps_window)
        self.assertTrue(provider())
        saved = self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]
        np.testing.assert_allclose(saved["line_points"], [[2.0, 2.0], [6.0, 2.0]])
        json.dumps(saved)  # kept in the experiment file as JSON

        with patch("pyathina.app.QMessageBox.information") as information:
            made = self.window.xps_profiles_from_saved_settings(
                [first, second, layered]
            )
        information.assert_called_once()  # the stack was skipped
        self.assertIn("layers", information.call_args.args[2])
        profiles = [self.window.experiment.get(item_id) for item_id in made]
        self.assertEqual([item.name for item in profiles], ["spec_a_xps", "spec_b_xps"])
        for item, start_voltage in zip(profiles, (10.0, 30.0)):
            energy = item.profile.coords[item.profile.dims[0]].values
            np.testing.assert_allclose(
                energy,
                np.linspace(start_voltage - 0.5, start_voltage + 0.5, energy.size),
            )
            np.testing.assert_allclose(
                item.profile.values,
                start_voltage + np.linspace(2.0, 6.0, energy.size),
            )
            metadata = get_analysis_metadata(item)
            self.assertTrue(metadata["parameters"]["saved_settings"])

        # A line reaching the image's outer edge (half a pixel beyond the
        # first and last pixel centres, 0 and 11) is on the image.
        saved["line_points"] = [[-0.5, 2.0], [11.5, 2.0]]
        with patch("pyathina.app.QMessageBox.information") as information:
            made = self.window.xps_profiles_from_saved_settings([first])
        information.assert_not_called()
        self.assertEqual(len(made), 1)
        saved["line_points"] = [[-0.5, 2.0], [12.5, 2.0]]
        with patch("pyathina.app.QMessageBox.information") as information:
            self.assertEqual(self.window.xps_profiles_from_saved_settings([first]), [])
        self.assertIn("outside this image", information.call_args.args[2])

    def test_profile_can_be_appended_to_open_saved_profile_graph(self) -> None:
        def make_profile(name: str, values) -> str:
            x = np.arange(len(values), dtype=np.float64)
            profile = xr.DataArray(
                np.asarray(values, dtype=np.float64),
                dims=("distance",),
                coords={
                    "distance": xr.DataArray(
                        x,
                        dims=("distance",),
                        attrs={"long_name": "distance", "units": "px"},
                    )
                },
                attrs={
                    "pyathina_analysis": {
                        "analysis_type": "line_profile",
                        "source": {"name": "source"},
                        "result": {
                            "x_label": "distance (px)",
                            "y_label": "Signal",
                        },
                    }
                },
            )
            item = self.window.experiment.add_profile(
                profile,
                name=name,
                kind="line profile",
            )
            return item.item_id

        first_id = make_profile("graph A", [1.0, 2.0, 3.0])
        drop_id = make_profile("drop B", [3.0, 2.0, 1.0])
        menu_id = make_profile("menu C", [2.0, 2.5, 3.0])
        self.window._refresh_browser(select_id=first_id)
        self.window.display_experiment_item(first_id)
        viewer = self.window.saved_profile_windows[first_id]

        viewer.profiles_dropped.emit([drop_id])
        self.assertEqual(len(viewer._dropped_profiles), 1)
        self.assertEqual(viewer._dropped_profiles[0]["name"], "drop B")
        self.assertFalse(viewer.legend.isVisible())
        self.assertFalse(hasattr(viewer, "btn_legend"))
        self.assertFalse(hasattr(viewer, "btn_cycle_colors"))
        self.assertEqual(
            viewer._dropped_profiles[0]["curve"].opts["pen"].color().name(),
            "#1976d2",
        )
        viewer._show_profile_style_panel()
        self.assertTrue(viewer._profile_style_panel.chk_legend.isEnabled())
        viewer._profile_style_panel.chk_legend.setChecked(True)
        self.assertTrue(viewer.legend.isVisible())
        _x, _y, extra_profiles = viewer._operation_profile_data()
        self.assertEqual([profile[0] for profile in extra_profiles], ["drop B"])

        self.window._refresh_browser(select_id=menu_id)
        tree = self.window.workspace.data_tree
        tree_item = self.window.workspace._browser_items[menu_id]
        tree.setCurrentItem(tree_item)
        self.window.show()
        self.app.processEvents()

        captured_targets: list[str] = []

        def capture_actions(menu, *_args, **_kwargs) -> None:
            append_action = next(
                action
                for action in menu.actions()
                if action.text() == "Append to graph"
            )
            submenu = append_action.menu()
            self.assertIsNotNone(submenu)
            enabled_actions = [
                action for action in submenu.actions() if action.isEnabled()
            ]
            captured_targets.extend(action.text() for action in enabled_actions)
            self.assertEqual(len(enabled_actions), 1)
            enabled_actions[0].trigger()

        with patch.object(QMenu, "exec", new=capture_actions):
            self.window.workspace._show_data_context_menu(
                tree.visualItemRect(tree_item).center()
            )

        self.assertIn("Saved profile - graph A", captured_targets)
        self.assertEqual(
            [entry["name"] for entry in viewer._dropped_profiles],
            ["drop B", "menu C"],
        )
        colors = [
            entry["curve"].opts["pen"].color().name()
            for entry in viewer._dropped_profiles
        ]
        self.assertEqual(colors, ["#1976d2", "#43a047"])
        viewer.set_profile_curve_style_state("dropped:1", {"color": "#8e24aa"})
        self.assertEqual(
            viewer._dropped_profiles[1]["curve"].opts["pen"].color().name(),
            "#8e24aa",
        )

    def test_saved_profile_can_open_multiple_graph_windows(self) -> None:
        x = np.arange(4, dtype=np.float64)
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    x,
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {
                        "x_label": "distance (px)",
                        "y_label": "Signal",
                    },
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="repeatable line",
            kind="line profile",
        )

        self.window.display_experiment_item(item.item_id)
        first = self.window.saved_profile_windows[item.item_id]
        self.window.display_experiment_item(item.item_id)
        viewers = self.window._saved_profile_viewers_for_item(item.item_id)

        self.assertEqual(len(viewers), 2)
        self.assertIs(viewers[0], first)
        self.assertIsNot(viewers[0], viewers[1])
        self.assertEqual(len(self.window.additional_saved_profile_windows), 1)
        target_windows = [
            window
            for label, window in self.window._profile_append_graph_targets()
            if label.startswith("Saved profile - repeatable line")
        ]
        self.assertEqual(len(target_windows), 2)
        target_labels = [
            label
            for label, window in self.window._profile_append_graph_targets()
            if window in target_windows
        ]
        self.assertEqual(
            target_labels,
            [
                "Saved profile - repeatable line (window 1)",
                "Saved profile - repeatable line (window 2)",
            ],
        )

        second = viewers[1]
        first.close()
        self.app.processEvents()

        self.assertIs(self.window.saved_profile_windows[item.item_id], second)
        self.assertEqual(
            self.window._saved_profile_viewers_for_item(item.item_id),
            [second],
        )
        self.assertEqual(self.window.additional_saved_profile_windows, {})

    def test_saved_profile_layout_restore_preserves_duplicate_window_ids(self) -> None:
        x = np.arange(4, dtype=np.float64)
        profile = xr.DataArray(
            np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    x,
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {
                        "x_label": "distance (px)",
                        "y_label": "Signal",
                    },
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="restored line",
            kind="line profile",
        )
        duplicate_id = f"{item.item_id}:profile-window-2"
        layout = {
            "profile_windows": {
                item.item_id: {
                    "item_id": item.item_id,
                    "profile_display_id": item.item_id,
                    "view_range": [[0.0, 1.0], [0.0, 1.0]],
                },
                duplicate_id: {
                    "item_id": item.item_id,
                    "profile_display_id": duplicate_id,
                    "view_range": [[0.0, 1.0], [0.0, 1.0]],
                },
            }
        }

        self.window._restore_saved_profile_layouts(layout)

        self.assertIn(item.item_id, self.window.saved_profile_windows)
        self.assertIn(duplicate_id, self.window.additional_saved_profile_windows)
        duplicate = self.window.additional_saved_profile_windows[duplicate_id]
        self.assertEqual(duplicate.profile_display_id, duplicate_id)

    def test_profile_tags_are_short_and_stay_inside_the_image(self) -> None:
        self.window.show()
        display = self._open_image("scan_0020", (100, 100), (0.0, 10.0), (0.0, 10.0))
        item_id, viewer = display.item_id, display.viewer

        def save_line(start, end) -> None:
            self.window._set_active_window(item_id)
            viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
            viewer.set_line_profile_defined(True)
            viewer.line_roi.show()
            self.window.plot_line_profile()
            self.window.line_profile_window.btn_save_profile.click()
            self.app.processEvents()

        save_line((2.0, 2.0), (6.0, 7.0))
        # Both start in the top right corner, at the same point.
        save_line((9.9, 0.1), (8.0, 3.0))
        save_line((9.9, 0.1), (6.0, 0.6))

        def tag_boxes() -> list:
            return [
                (text, mark.mapRectToScene(rect))
                for mark in _profile_marks(display).values()
                for text, rect in mark.tags()
            ]

        def check() -> None:
            area = viewer.plot.vb.sceneBoundingRect().adjusted(-1, -1, 1, 1)
            boxes = tag_boxes()
            for index, (label, box) in enumerate(boxes):
                self.assertTrue(area.contains(box), label)
                for other_label, other in boxes[index + 1:]:
                    common = box.intersected(other)
                    self.assertLess(
                        min(common.width(), common.height()), 1.0,
                        (label, other_label),
                    )

        self.assertEqual(
            [label for label, _box in tag_boxes()], ["lprof", "lprof_0", "lprof_1"]
        )
        check()
        # After zooming, a tag near the new right edge turns to the left.
        viewer.plot.vb.setRange(xRange=(0.0, 2.1), yRange=(1.0, 5.0), padding=0.0)
        self.app.processEvents()
        first = viewer.plot.vb.sceneBoundingRect()
        label, box = tag_boxes()[0]
        self.assertTrue(first.adjusted(-1, -1, 1, 1).contains(box), label)

    def test_marquee_menu_z_profile_makes_roi_and_plots(self) -> None:
        _item_id, display = self._marquee_test_display("marquee-z")
        marquee = display.viewer.marquee
        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        menu = marquee.build_menu()
        texts = self._menu_texts(menu)
        self.assertEqual(
            texts[-7:],
            [
                "Z-profile",
                "Save ROI",
                "Apply saved ROI",
                "ROI stats",
                "Partition region",
                "Partition square region",
                "Auto contrast here",
            ],
        )
        self.assertNotIn("Save current view", texts)  # in the right-click menu
        self._trigger(menu, "Z-profile")
        self.app.processEvents()
        self.assertTrue(display.viewer.has_roi())
        self.assertIsNone(marquee.marquee())
        np.testing.assert_allclose(
            display.viewer.get_roi_bounds(), [1.0, 1.0, 5.0, 4.0], atol=0.1
        )
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())
        z_window = self.window.z_profile_window
        self.assertIsNotNone(z_window)
        self.assertTrue(z_window.isVisible())

    def test_line_profile_window_controls_average_width(self) -> None:
        data = np.arange(2 * 12 * 14, dtype=np.float64).reshape(2, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-width")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        profile_window.spin_profile_width.setValue(5)
        self.app.processEvents()

        self.assertFalse(hasattr(profile_window, "chk_grid"))
        self.assertFalse(hasattr(profile_window, "chk_symbols"))
        self.assertEqual(self.window.line_profile_width, 5)
        self.assertEqual(display.viewer.line_profile_width_px, 5)
        self.assertEqual(profile_window._profile_width, 5)
        self.assertTrue(display.viewer.line_profile_band.isVisible())
        color = display.viewer.line_profile_band.brush().color()
        self.assertEqual((color.red(), color.green(), color.blue()), (255, 0, 0))
        self.assertLess(color.alpha(), 255)

    def test_moving_source_line_preserves_profiler_window_geometry(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="stable-profiler-geometry")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        self.window.plot_line_slice()
        line_window = self.window.line_profile_window
        plane_window = self.window.line_slice_window
        line_window.setGeometry(25, 90, 620, 430)
        plane_window.setGeometry(710, 110, 640, 420)
        self.app.processEvents()
        line_geometry = QRect(line_window.geometry())
        plane_geometry = QRect(plane_window.geometry())

        display.viewer._set_line_roi_points(
            QPointF(3.0, 4.0),
            QPointF(11.0, 6.0),
        )
        self.window._on_display_line_changed(item_id)
        self.app.processEvents()

        self.assertEqual(line_window.geometry(), line_geometry)
        self.assertEqual(plane_window.geometry(), plane_geometry)
        np.testing.assert_allclose(line_window._line_points[0], (3.0, 4.0))
        np.testing.assert_allclose(plane_window._line_points[1], (11.0, 6.0))
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in plane_window.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

    def test_line_profile_colors_endpoints_and_reverses_direction(self) -> None:
        data = np.broadcast_to(
            np.arange(14, dtype=np.float64),
            (1, 12, 14),
        ).copy()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-direction")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.assertFalse(hasattr(display.viewer, "line_start_label"))
        self.assertFalse(hasattr(display.viewer, "line_end_label"))
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in display.viewer.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        self.assertGreaterEqual(profile_window._y.size, 9)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(2.0, 10.0, profile_window._y.size),
        )
        profile_window.move(25, 103)
        profile_window.resize(620, 430)
        self.app.processEvents()
        original_geometry = QRect(profile_window.geometry())

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            profile_window.spin_profile_width.setValue(3)
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(display, "raise_") as display_raise,
        ):
            profile_window.btn_reverse_line.click()
            self.app.processEvents()
            display_raise.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        start, end = display.viewer.get_line_profile_points()
        np.testing.assert_allclose(start, (10.0, 3.0))
        np.testing.assert_allclose(end, (2.0, 3.0))
        # Reversed profile runs 10 → 2 (sample count depends on view size).
        self.assertGreaterEqual(profile_window._y.size, 9)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(10.0, 2.0, profile_window._y.size),
        )
        self.assertEqual(
            [
                handle["item"].pen.color().name()
                for handle in display.viewer.line_roi.handles[:2]
            ],
            [LINE_START_COLOR, LINE_END_COLOR],
        )

        profile_window.btn_save_profile.click()
        saved = [
            item
            for item in self.window.experiment.items()
            if item.name == "line-direction_lprof"
        ]
        self.assertEqual(len(saved), 1)
        mark = _profile_marks(display)[saved[0].item_id]
        self.assertEqual(mark.record["shape"], "line")
        annotation_texts = [text for text, _rect in mark.tags()]
        self.assertNotIn("Start", annotation_texts)
        self.assertNotIn("End", annotation_texts)
        self.assertEqual(mark.record["ends"], [LINE_START_COLOR, LINE_END_COLOR])

    def test_xps_profile_sets_scale_extracts_energy_axis_and_saves(self) -> None:
        data = np.stack(
            [
                np.broadcast_to(
                    layer * 100.0 + np.arange(14, dtype=np.float64),
                    (12, 14),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        stack = ImageStack(data, name="xps-source")
        stack.data_array.attrs["Start Voltage"] = {
            "value": 100.0,
            "units": "V",
        }
        stack.data_array.attrs["Photon Energy"] = {
            "value": 150.0,
            "units": "eV",
        }
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.launch_xps_profile()
        profile_window = self.window.xps_profile_window
        self.assertIsNotNone(profile_window)
        self.assertTrue(display.viewer.xps_scale_markers_visible())
        self.assertFalse(hasattr(profile_window, "btn_edit_xps_scale"))
        self.assertFalse(profile_window.btn_reverse_line.isVisible())
        self.assertFalse(hasattr(display.viewer, "line_start_label"))
        self.assertFalse(hasattr(display.viewer, "line_end_label"))
        self.assertTrue(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_primary")
        self.assertAlmostEqual(profile_window.spin_stv.value(), 100.0)
        self.assertAlmostEqual(profile_window.spin_hv.value(), 150.0)
        self.assertEqual(profile_window.spin_hv.minimum(), 0.0)
        self.assertEqual(profile_window.spin_wf.minimum(), 0.0)
        self.assertEqual(profile_window.spin_hv.cleanText(), "150")
        self.assertEqual(profile_window.spin_layer.maximum(), 2)

        display.viewer.show_xps_scale_markers((2.0, 3.0), (10.0, 3.0))
        connector = display.viewer._xps_marker_items[0]
        np.testing.assert_allclose(connector.xData, [2.0, 10.0])
        np.testing.assert_allclose(connector.yData, [3.0, 3.0])
        display.viewer._xps_marker_targets[0].setPos(1.0, 2.0)
        np.testing.assert_allclose(connector.xData, [1.0, 10.0])
        np.testing.assert_allclose(connector.yData, [2.0, 3.0])
        display.viewer._xps_marker_targets[0].setPos(2.0, 3.0)
        profile_window.spin_epp.setValue(0.5)
        profile_window.spin_wf.setValue(4.0)
        self.assertEqual(profile_window.spin_wf.cleanText(), "4")
        self.assertEqual(profile_window.spin_epp.cleanText(), "0.5")
        self.window.set_xps_scale_from_markers()

        # Energy runs 98 → 102 eV over the line (sample count depends on
        # the on-screen view size, so check the shape, not the count).
        samples = profile_window._x.size
        self.assertGreaterEqual(samples, 9)
        np.testing.assert_allclose(
            profile_window._x,
            np.linspace(98.0, 102.0, samples),
        )
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(2.0, 10.0, samples),
        )
        self.assertFalse(display.viewer.xps_scale_markers_visible())
        self.assertFalse(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_on")
        profile_window.btn_set_xps_scale.click()
        self.assertTrue(display.viewer.xps_scale_markers_visible())
        self.assertTrue(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_primary")
        profile_window.btn_set_xps_scale.click()
        self.assertFalse(display.viewer.xps_scale_markers_visible())
        self.assertFalse(profile_window.btn_set_xps_scale.isChecked())
        self.assertEqual(widget_role(profile_window.btn_set_xps_scale), "tool_on")
        self.assertEqual(len(display.viewer._xps_guide_items), 6)
        guide = display.viewer._xps_guide_items[0]
        tick_length = np.hypot(
            guide.xData[1] - guide.xData[0],
            guide.yData[1] - guide.yData[0],
        )
        self.assertAlmostEqual(tick_length, 32.0)
        self.assertAlmostEqual(guide.opts["pen"].widthF(), 4.0)
        metadata = profile_window._analysis_metadata
        self.assertEqual(metadata["analysis_type"], "xps_profile")
        self.assertIn("xps_scale", metadata["geometry"])
        self.assertEqual(metadata["parameters"]["xps_scale"]["mode"], "KE")

        with patch.object(self.window, "_show_graph_linked_window") as linked:
            display.viewer._set_line_roi_points(
                QPointF(3.0, 3.0),
                QPointF(11.0, 3.0),
            )
            display.viewer.set_line_profile_defined(True)
            display.viewer.line_roi.show()
            self.window._on_display_line_changed(item_id)
            linked.assert_not_called()
        expected_ke = np.linspace(98.5, 102.5, profile_window._x.size)
        np.testing.assert_allclose(profile_window._x, expected_ke)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(3.0, 11.0, profile_window._y.size),
        )
        display.viewer._set_line_roi_points(
            QPointF(11.0, 3.0),
            QPointF(3.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window._on_display_line_changed(item_id)
        np.testing.assert_allclose(profile_window._x, expected_ke)
        np.testing.assert_allclose(
            profile_window._y,
            np.linspace(3.0, 11.0, profile_window._y.size),
        )
        oriented_start, oriented_end = profile_window._line_points
        np.testing.assert_allclose(oriented_start, (3.0, 3.0))
        np.testing.assert_allclose(oriented_end, (11.0, 3.0))

        profile_window.btn_trace_dispersion.setChecked(True)
        self.assertTrue(display.viewer.xps_trace_marker.isVisible())
        trace_position = display.viewer.xps_trace_marker_position()
        self.assertIsNotNone(trace_position)
        np.testing.assert_allclose(trace_position, (7.0, 3.0))
        self.assertAlmostEqual(profile_window._trace_line.value(), 100.5)

        profile_window._trace_line.setPos(float(expected_ke[-1]))
        self.app.processEvents()
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (11.0, 3.0),
        )

        display.viewer.xps_trace_marker.setPos(5.0, 3.0)
        self.app.processEvents()
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (5.0, 3.0),
        )
        self.assertAlmostEqual(profile_window.trace_fraction(), 0.25)
        self.assertAlmostEqual(profile_window._trace_line.value(), 99.5)

        profile_window.spin_layer.setValue(2)
        self.app.processEvents()
        self.assertEqual(display.current_index, 2)
        np.testing.assert_allclose(
            profile_window._y,
            200.0 + np.linspace(3.0, 11.0, profile_window._y.size),
        )
        expected_ke = np.linspace(98.5, 102.5, profile_window._x.size)

        profile_window.cmb_energy_mode.setCurrentIndex(
            profile_window.cmb_energy_mode.findData("BE")
        )
        np.testing.assert_allclose(
            profile_window._x,
            150.0 - expected_ke - 4.0,
        )
        self.assertAlmostEqual(profile_window._trace_line.value(), 46.5)
        profile_window.spin_hv.setValue(160.0)
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - expected_ke - 4.0,
        )
        profile_window.spin_wf.setValue(5.0)
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - expected_ke - 5.0,
        )
        profile_window.spin_stv.setValue(101.0)
        shifted_ke = expected_ke + 1.0
        np.testing.assert_allclose(
            profile_window._x,
            160.0 - shifted_ke - 5.0,
        )
        be_axis = 160.0 - shifted_ke - 5.0
        self.assertAlmostEqual(profile_window._trace_line.value(), 54.5)
        np.testing.assert_allclose(
            display.viewer.xps_trace_marker_position(),
            (5.0, 3.0),
        )
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "BE",
        )
        np.testing.assert_allclose(profile_window._x, be_axis)
        np.testing.assert_allclose(
            profile_window._y,
            200.0 + np.linspace(3.0, 11.0, profile_window._y.size),
        )

        profile_window.spin_hv.setValue(99.0)
        shallow_negative_be = 99.0 - shifted_ke - 5.0
        np.testing.assert_allclose(profile_window._x, shallow_negative_be)
        self.assertEqual(profile_window.cmb_energy_mode.currentData(), "BE")
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "BE",
        )

        profile_window.spin_hv.setValue(1.0)
        np.testing.assert_allclose(profile_window._x, shifted_ke)
        self.assertEqual(profile_window.cmb_energy_mode.currentData(), "KE")
        self.assertEqual(
            profile_window._analysis_metadata["parameters"]["xps_scale"][
                "mode"
            ],
            "KE",
        )
        self.assertEqual(
            profile_window._analysis_metadata["result"]["x_label"],
            "Kinetic Energy (eV)",
        )

        profile_window.btn_save_profile.click()
        saved = [
            item
            for item in self.window.experiment.items()
            if item.name == "xps-source_xps"
        ]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].profile.attrs["analysis_type"], "xps_profile")
        saved_metadata = get_analysis_metadata(saved[0])
        self.assertEqual(saved_metadata["analysis_type"], "xps_profile")
        self.assertNotIn(saved[0].item_id, _profile_marks(display))
        self.assertFalse(saved_metadata["annotation"]["shown"])
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        overview_items = overview.image_viewer.analysis_annotation_items(
            saved_metadata["annotation"]["id"]
        )
        overview_texts = [
            item.textItem.toPlainText()
            for item in overview_items
            if hasattr(item, "textItem")
        ]
        self.assertIn("Low KE", overview_texts)
        self.assertIn("STV", overview_texts)
        self.assertIn("High KE", overview_texts)
        self.assertNotIn("Start", overview_texts)
        self.assertNotIn("End", overview_texts)

        display.close()
        self.app.processEvents()

        self.assertFalse(profile_window.isVisible())
        self.assertNotIn(item_id, self.window.stack_display_windows)
        self.assertFalse(
            get_analysis_metadata(saved[0])["annotation"]["shown"]
        )

        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        hidden = _profile_marks(reopened, shown_only=False)[saved[0].item_id]
        self.assertTrue(hidden.record["hidden"])
        self.assertFalse(hidden.isVisible())

        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        overview_items = overview.image_viewer.analysis_annotation_items(
            saved_metadata["annotation"]["id"]
        )
        overview_texts = [
            item.textItem.toPlainText()
            for item in overview_items
            if hasattr(item, "textItem")
        ]
        self.assertIn("Low KE", overview_texts)
        self.assertIn("STV", overview_texts)
        self.assertIn("High KE", overview_texts)

    def test_xps_profiles_are_independent_per_source_dataset(self) -> None:
        data_a = np.broadcast_to(
            np.arange(12, dtype=np.float64),
            (1, 8, 12),
        )
        data_b = np.broadcast_to(
            1000.0 + 2.0 * np.arange(12, dtype=np.float64),
            (1, 8, 12),
        )
        stack_a = ImageStack(data_a, name="xps-a")
        stack_b = ImageStack(data_b, name="xps-b")
        stack_a.data_array.attrs["Start Voltage"] = {
            "value": 10.0,
            "units": "V",
        }
        stack_b.data_array.attrs["Start Voltage"] = {
            "value": 20.0,
            "units": "V",
        }
        item_a = self.window.add_stack_to_experiment(stack_a)
        item_b = self.window.add_stack_to_experiment(stack_b)
        self.window.display_experiment_item(item_a)
        self.window.display_experiment_item(item_b)
        display_a = self.window.stack_display_windows[item_a]
        display_b = self.window.stack_display_windows[item_b]

        self.window._set_active_window(item_a, display_a)
        display_a.viewer._set_line_roi_points(
            QPointF(2.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        display_a.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_a = self.window.xps_profile_window
        self.assertIsNotNone(window_a)
        display_a.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        window_a.spin_epp.setValue(0.5)
        self.window.set_xps_scale_from_markers(window_a)
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.0, 11.0, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(2.0, 6.0, window_a._y.size),
        )

        self.window._set_active_window(item_b, display_b)
        display_b.viewer._set_line_roi_points(
            QPointF(5.0, 2.0),
            QPointF(1.0, 2.0),
        )
        display_b.viewer.set_line_profile_defined(True)
        display_b.viewer.line_roi.show()
        display_b.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_b = self.window.xps_profile_window
        self.assertIsNot(window_b, window_a)
        self.assertIs(self.window.xps_profile_windows[item_a], window_a)
        self.assertIs(self.window.xps_profile_windows[item_b], window_b)
        display_b.viewer.show_xps_scale_markers((1.0, 2.0), (5.0, 2.0))
        window_b.spin_epp.setValue(1.0)
        self.window.set_xps_scale_from_markers(window_b)
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(18.0, 22.0, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            1000.0 + 2.0 * np.linspace(1.0, 5.0, window_b._y.size),
        )
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.0, 11.0, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(2.0, 6.0, window_a._y.size),
        )

        display_a.viewer._set_line_roi_points(
            QPointF(3.0, 2.0),
            QPointF(7.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        self.window._on_display_line_changed(item_a)
        np.testing.assert_allclose(
            window_a._x,
            np.linspace(9.5, 11.5, window_a._x.size),
        )
        np.testing.assert_allclose(
            window_a._y,
            np.linspace(3.0, 7.0, window_a._y.size),
        )
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(18.0, 22.0, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            1000.0 + 2.0 * np.linspace(1.0, 5.0, window_b._y.size),
        )

    def test_restore_xps_parameters_applies_geometry_to_active_dataset(
        self,
    ) -> None:
        data_a = np.stack(
            [
                np.broadcast_to(
                    layer * 100.0 + np.arange(12, dtype=np.float64),
                    (8, 12),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        data_b = np.stack(
            [
                np.broadcast_to(
                    layer * 1000.0 + 10.0 * np.arange(12, dtype=np.float64),
                    (8, 12),
                )
                for layer in range(3)
            ],
            axis=0,
        )
        stack_a = ImageStack(data_a, name="xps-restore-a")
        stack_b = ImageStack(data_b, name="xps-restore-b")
        stack_a.data_array.attrs["Start Voltage"] = {
            "value": 10.0,
            "units": "V",
        }
        stack_a.data_array.attrs["Photon Energy"] = {
            "value": 100.0,
            "units": "eV",
        }
        stack_b.data_array.attrs["Start Voltage"] = {
            "value": 30.0,
            "units": "V",
        }
        stack_b.data_array.attrs["Photon Energy"] = {
            "value": 200.0,
            "units": "eV",
        }
        item_a = self.window.add_stack_to_experiment(stack_a)
        item_b = self.window.add_stack_to_experiment(stack_b)
        self.window.display_experiment_item(item_a)
        self.window.display_experiment_item(item_b)
        display_a = self.window.stack_display_windows[item_a]
        display_b = self.window.stack_display_windows[item_b]

        self.window._set_active_window(item_a, display_a)
        display_a.slider.setValue(1)
        display_a.viewer._set_line_roi_points(
            QPointF(2.0, 2.0),
            QPointF(6.0, 2.0),
        )
        display_a.viewer.set_line_profile_defined(True)
        display_a.viewer.line_roi.show()
        display_a.viewer._update_line_profile_band()
        self.window.launch_xps_profile()
        window_a = self.window.xps_profile_window
        display_a.viewer.show_xps_scale_markers((2.0, 2.0), (6.0, 2.0))
        window_a.spin_epp.setValue(0.25)
        window_a.spin_wf.setValue(5.5)
        self.window.set_xps_scale_from_markers(window_a)
        self.window.save_xps_profile_parameters(window_a)

        self.window._set_active_window(item_b, display_b)
        display_b.slider.setValue(2)
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self.window.active_window_id, item_b)
        self.assertEqual(display_b.current_index, 2)
        window_b = self.window.xps_profile_window
        self.assertIs(self.window.xps_profile_windows[item_b], window_b)
        self.assertIsNot(window_b, window_a)
        self.assertAlmostEqual(window_b.spin_stv.value(), 30.0)
        self.assertAlmostEqual(window_b.spin_hv.value(), 200.0)
        self.assertAlmostEqual(window_b.spin_epp.value(), 0.25)
        self.assertAlmostEqual(window_b.spin_wf.value(), 5.5)
        self.assertEqual(window_b.cmb_energy_mode.currentData(), "KE")
        np.testing.assert_allclose(
            display_b.viewer.get_line_profile_points()[0],
            (2.0, 2.0),
        )
        np.testing.assert_allclose(
            display_b.viewer.get_line_profile_points()[1],
            (6.0, 2.0),
        )
        self.assertEqual(display_b.viewer.line_profile_width_px, 1)
        scale = window_b.xps_scale()
        self.assertIsNotNone(scale)
        np.testing.assert_allclose(scale.low_ke_xy, (2.0, 2.0))
        np.testing.assert_allclose(scale.high_ke_xy, (6.0, 2.0))
        np.testing.assert_allclose(
            window_b._x,
            np.linspace(29.5, 30.5, window_b._x.size),
        )
        np.testing.assert_allclose(
            window_b._y,
            2000.0 + 10.0 * np.linspace(2.0, 6.0, window_b._y.size),
        )

    def test_closing_line_profile_clears_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="line-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.window.line_profile_window.close()
        self.app.processEvents()

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_minimizing_line_profile_keeps_source_line_roi(self) -> None:
        # Minimized (⌘M, the yellow button), the window is still open. Its
        # line used to go, and was still gone when the window came back.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="line-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_profile()
        profile = self.window.line_profile_window

        profile.showMinimized()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        profile.showNormal()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.assertTrue(display.viewer.line_profile_band.isVisible())
        profile.close()  # closed, it still takes its line along
        self.app.processEvents()
        self.assertFalse(display.viewer.has_line_profile_roi())

    def test_z_profile_and_its_comparison_take_the_same_pixels(self) -> None:
        # The same data twice: the comparison is the profile itself, for the
        # mean and for the sum. Both take every pixel the rectangle touches
        # (30 here), as ROI stats and Igor athina do. The comparison
        # once took those and the profile the 20 whose centres lie in it, so
        # the sums differed by half.
        rng = np.random.default_rng(5)
        data = rng.uniform(1.0, 2.0, (4, 12, 14))
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="z-one"))
        compare_id = self.window.add_stack_to_experiment(ImageStack(data.copy(), name="z-two"))
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(2.3, 3.6, 5.0, 4.0)
        expected = data[:, 4:9, 2:8]  # pixels touched by 2.3..7.3 and 3.6..7.6
        combo = self.window.processing.cmb_zprofile_stat
        for mode, values in (("mean", expected.mean(axis=(1, 2))), ("sum", expected.sum(axis=(1, 2)))):
            with self.subTest(mode=mode):
                combo.setCurrentIndex(combo.findData(mode))
                self.window.plot_z_profile()
                z_window = self.window.z_profile_window
                z_window.edit_compare_path.setText(self.window.experiment.item_path(compare_id))
                z_window.chk_compare_profile.setChecked(True)
                self.window.update_z_profile_comparison()
                np.testing.assert_allclose(z_window._y, values)
                np.testing.assert_allclose(z_window._comparison_y, values)
        # The record of the profile names the pixels it took.
        geometry = z_window._analysis_metadata["geometry"]
        self.assertEqual(tuple(geometry["pixel"]), (2, 4, 6, 5))

    def test_z_profile_skips_pixels_without_a_value(self) -> None:
        # NaN pixels (the empty corners of a rotated image, say) made every
        # layer of the profile NaN. The mean and the sum now take the pixels
        # with a value; a layer with none in the area stays NaN.
        rng = np.random.default_rng(8)
        data = rng.uniform(1.0, 2.0, (4, 12, 14))
        data[:, 4, 2] = np.nan  # a corner of the area, in every layer
        data[2, 4:9, 2:8] = np.nan  # layer 2: no value in the area
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="z-nan"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(2.3, 3.6, 5.0, 4.0)
        area = data[:, 4:9, 2:8].reshape(4, -1)
        combo = self.window.processing.cmb_zprofile_stat
        for mode, reduce in (("mean", np.nanmean), ("sum", np.nansum)):
            with self.subTest(mode=mode):
                combo.setCurrentIndex(combo.findData(mode))
                self.window.plot_z_profile()
                profile = np.asarray(self.window.z_profile_window._y, dtype=float)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    np.testing.assert_allclose(profile[[0, 1, 3]], reduce(area[[0, 1, 3]], axis=1))
                self.assertTrue(np.isnan(profile[2]))

    def test_z_profile_can_compare_dataset_and_restore_parameters(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((3, 8, 9), dtype=np.float64),
                name="z-source",
            )
        )
        compare_id = self.window.add_stack_to_experiment(
            ImageStack(
                10.0 * np.ones((3, 8, 9), dtype=np.float64),
                name="z-compare",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        z_window.edit_compare_path.setText(
            self.window.experiment.item_path(compare_id)
        )
        z_window.chk_compare_profile.setChecked(True)

        self.assertGreater(z_window._comparison_y.size, 0)
        np.testing.assert_allclose(z_window._comparison_y, 10.0)
        z_window.btn_save_parameters.click()
        display.viewer.set_roi(0.0, 0.0, 1.0, 1.0)
        z_window.btn_restore_parameters.click()

        np.testing.assert_allclose(
            display.viewer.get_roi_bounds(),
            (1.0, 2.0, 3.0, 4.0),
        )

    def test_closing_z_profile_clears_source_area_selection(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9), dtype=np.float64), name="z-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        self.assertEqual(display.viewer.active_selection_type(), "rectangle")
        self.window.z_profile_window.close()
        self.app.processEvents()

        self.assertIsNone(display.viewer.active_selection_type())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())
        self.assertFalse(self.window.processing.chk_operations_roi.isChecked())
        self.assertFalse(self.window.processing.chk_alignment_roi.isChecked())

    def test_minimizing_z_profile_keeps_source_area_selection(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9), dtype=np.float64), name="z-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        self.window.plot_z_profile()
        profile = self.window.z_profile_window

        profile.showMinimized()
        self.app.processEvents()
        profile.showNormal()
        self.app.processEvents()
        self.assertEqual(display.viewer.active_selection_type(), "rectangle")
        profile.close()
        self.app.processEvents()
        self.assertIsNone(display.viewer.active_selection_type())

    def test_z_profile_scale_dialog_calculates_third_value(self) -> None:
        dialog = ZProfileScaleDialog(
            point_count=4,
            start=10.0,
            step=2.0,
            end=99.0,
            calculated="end",
        )
        try:
            self.assertEqual(dialog.spin_end.value(), 16.0)
            self.assertEqual(dialog.spin_start.text(), "10")
            self.assertEqual(dialog.spin_step.text(), "2")
            self.assertEqual(dialog.spin_end.text(), "16")

            index = dialog.cmb_calculated.findData("step")
            dialog.cmb_calculated.setCurrentIndex(index)
            dialog.spin_end.setValue(40.0)

            self.assertAlmostEqual(dialog.spin_step.value(), 10.0)
            self.assertEqual(dialog.scale_values()["calculated"], "step")
        finally:
            dialog.close()

    def test_z_profile_display_scale_updates_marker_without_source_change(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 8, 9), dtype=np.float64),
                name="z-scale-source",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        source = self.window.experiment.get(item_id)
        source_z = np.asarray(source.stack.z_coords).copy()

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.assertEqual(z_window.btn_set_z_scale.text(), "Set scale")
        z_window.set_z_display_scale(
            start=100.0,
            step=2.5,
            end=107.5,
            calculated="end",
        )

        np.testing.assert_allclose(
            z_window._x,
            np.array([100.0, 102.5, 105.0, 107.5]),
        )
        np.testing.assert_allclose(source.stack.z_coords, source_z)
        self.assertIn("start=100", z_window.z_scale_note.text())
        self.assertIn(
            "display_z_scale",
            z_window._analysis_metadata["parameters"],
        )

        display.slider.setValue(2)
        self.app.processEvents()

        self.assertAlmostEqual(z_window.current_index_line.value(), 105.0)
        self.assertTrue(z_window.current_value_text.isVisible())
        self.assertEqual(
            z_window.current_value_text.textItem.toPlainText(),
            "105",
        )
        z_window.autoscale()
        _x_range, y_range = z_window.plot_widget.getViewBox().viewRange()
        self.assertLess(float(y_range[1] - y_range[0]), 5.0)

    def test_dragging_z_profile_marker_changes_source_layer(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 8, 9), dtype=np.float64),
                name="z-marker-drag",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)

        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        z_window.set_z_display_scale(
            start=100.0,
            step=2.5,
            end=107.5,
            calculated="end",
        )

        self.assertTrue(z_window.current_index_line.movable)
        z_window.current_index_line.setPos(106.8)
        z_window._current_marker_dragged(z_window.current_index_line)
        z_window._current_marker_drag_finished(z_window.current_index_line)
        self.app.processEvents()

        self.assertEqual(display.current_index, 3)
        self.assertEqual(display.slider.value(), 3)
        self.assertAlmostEqual(z_window.current_index_line.value(), 107.5)
        self.assertEqual(
            z_window.current_value_text.textItem.toPlainText(),
            "107.5",
        )

    def test_line_profile_can_compare_dataset_and_restore_parameters(self) -> None:
        data = np.zeros((2, 12, 14), dtype=np.float64)
        compare = np.broadcast_to(
            np.arange(14, dtype=np.float64),
            (2, 12, 14),
        ).copy()
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="line-source")
        )
        compare_id = self.window.add_stack_to_experiment(
            ImageStack(compare, name="line-compare")
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.line_profile_width = 3

        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        profile_window.edit_compare_path.setText(
            self.window.experiment.item_path(compare_id)
        )
        profile_window.chk_compare_profile.setChecked(True)

        self.assertGreater(profile_window._comparison_y.size, 0)
        self.assertAlmostEqual(profile_window._comparison_y[0], 2.0)
        self.assertAlmostEqual(profile_window._comparison_y[-1], 10.0)
        profile_window.btn_save_parameters.click()
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(4.0, 1.0),
        )
        self.window.line_profile_width = 1
        profile_window.btn_restore_parameters.click()

        start, end = display.viewer.get_line_profile_points()
        np.testing.assert_allclose(start, (2.0, 3.0))
        np.testing.assert_allclose(end, (10.0, 3.0))
        self.assertEqual(self.window.line_profile_width, 3)

    def test_save_line_profile_uses_current_folder_and_unique_name(self) -> None:
        folder = self.window.experiment.create_folder("Profiles")
        self.window.set_current_data_folder(folder.folder_id)
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 12 * 14, dtype=np.float64).reshape(
                    2, 12, 14
                ),
                name="source",
                source_path="/source/run",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.line_profile_width = 5
        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        self.assertEqual(
            profile_window.plot_widget.backgroundBrush().color().name(),
            "#ffffff",
        )
        self.assertEqual(
            profile_window.curve.opts["pen"].color().name(),
            "#000000",
        )

        self.assertEqual(profile_window.btn_save_profile.text(), "Save")
        self.assertFalse(hasattr(profile_window, "btn_export_txt"))
        self.assertFalse(hasattr(profile_window, "btn_export_png"))
        profile_window.btn_save_profile.click()
        profile_window.btn_save_profile.click()
        self.assertEqual(
            profile_window.curve.opts["pen"].color().name(),
            "#000000",
        )

        saved = [
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "line profile"
        ]
        self.assertEqual(
            [item.name for item in saved],
            ["source_lprof", "source_lprof_0"],
        )
        metadata = get_analysis_metadata(saved[0])
        second_metadata = get_analysis_metadata(saved[1])
        self.assertEqual(metadata["analysis_type"], "line_profile")
        self.assertEqual(metadata["schema_version"], 2)
        self.assertEqual(metadata["source"]["item_id"], source_id)
        self.assertEqual(
            metadata["source"],
            {
                "item_id": source_id,
                "name": "source",
                "data_browser_path": "root/Profiles/source",
                "system_path": str(Path("/source/run").resolve()),  # with the drive on Windows
            },
        )
        self.assertEqual(metadata["geometry"]["type"], "line_roi")
        self.assertEqual(metadata["geometry"]["width_px"], 5)
        self.assertEqual(metadata["parameters"]["frame_index"], 0)
        self.assertNotEqual(
            metadata["annotation"]["color"],
            second_metadata["annotation"]["color"],
        )
        self.assertEqual(
            metadata["annotation"]["label"],
            "source_lprof",
        )
        self.assertEqual(
            second_metadata["annotation"]["label"],
            "source_lprof_0",
        )
        self.assertEqual(len(_profile_marks(display)), 2)
        self.window.display_experiment_item(source_id)
        redisplayed = next(
            window
            for window in self.window._stack_displays_for_item(source_id)
            if window is not display
        )
        self.assertEqual(len(_profile_marks(redisplayed)), 2)
        redisplayed.close()
        self.app.processEvents()
        self.window.show_saved_profiles_overview(source_id)
        overview = self.window.saved_profile_overview_windows[source_id]
        overview_curves = overview.curve_plots["line_profile"].listDataItems()
        self.assertEqual(len(overview_curves), 2)
        self.assertEqual(
            [curve.opts["pen"].color().name() for curve in overview_curves],
            [
                metadata["annotation"]["color"],
                second_metadata["annotation"]["color"],
            ],
        )
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            2,
        )
        self.assertIsNone(saved[0].stack)
        self.assertEqual(saved[0].profile.dims, ("distance",))
        np.testing.assert_allclose(
            saved[0].profile.values,
            profile_window._y,
        )
        browser_item = self.window.workspace._browser_items[
            saved[0].item_id
        ]
        self.assertEqual(browser_item.text(1), f"{saved[0].profile.size} points")

        self.window.display_experiment_item(saved[0].item_id)

        viewer = self.window.saved_profile_windows[saved[0].item_id]
        self.assertIsInstance(viewer, SavedProfileWindow)
        self.assertFalse(hasattr(viewer, "btn_save_profile"))
        self.assertFalse(hasattr(viewer, "spin_profile_width"))
        self.assertEqual(
            viewer.plot_widget.backgroundBrush().color().name(),
            "#ffffff",
        )
        self.assertEqual(
            viewer.curve.opts["pen"].color().name(),
            metadata["annotation"]["color"],
        )
        self.assertTrue(viewer.chk_show_source.isChecked())
        self.assertIn(saved[0].item_id, _profile_marks(display))
        viewer.chk_show_source.setChecked(False)
        self.assertNotIn(saved[0].item_id, _profile_marks(display))
        viewer.chk_show_source.setChecked(True)
        self.assertIn(saved[0].item_id, _profile_marks(display))
        np.testing.assert_allclose(
            viewer._x,
            saved[0].profile.coords["distance"].values,
        )
        np.testing.assert_allclose(
            viewer._y,
            saved[0].profile.values,
        )
        static_profile = viewer._y.copy()
        display.slider.setValue(1)
        self.app.processEvents()
        np.testing.assert_allclose(viewer._y, static_profile)

        self.window._set_1d_operations_target(viewer)
        saved_operations = self.window.one_d_operations.operations_bar
        self.assertTrue(saved_operations.isEnabled())
        self.assertTrue(saved_operations.btn_remove_profile.isHidden())
        viewer.close()
        self.app.processEvents()
        self.assertIsNone(self.window._one_d_operations_target)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.isEnabled()
        )

        selector = overview.operation_selectors["line_profile"]
        self.assertEqual(selector.count(), 2)
        selector.setCurrentIndex(1)
        operation_x, operation_y, operation_extras = (
            overview._operation_profile_data("line_profile")
        )
        np.testing.assert_allclose(operation_y, saved[1].profile.values)
        self.assertEqual(operation_extras[0][0], saved[0].name)

        self.window._set_1d_operations_target(overview)
        operations = self.window.one_d_operations.operations_bar
        self.assertEqual(operations.btn_operations.text(), "Operations")
        self.assertTrue(operations.isEnabled())
        self.assertTrue(operations.btn_remove_profile.isHidden())
        self.window._save_1d_profile_operation(
            overview,
            "line",
            operation_x,
            2.0 * operation_y,
            "double",
            {"operation": "expression", "expression": "2*w1"},
        )
        derived = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name.startswith(f"{saved[1].name}_double")
        )
        np.testing.assert_allclose(derived.profile.values, 2.0 * operation_y)
        derived_metadata = get_analysis_metadata(derived)
        self.assertEqual(
            derived_metadata["parameters"]["profile_operation"][
                "input_profiles"
            ][0]["item_id"],
            saved[1].item_id,
        )

    def test_line_operation_result_is_saved_with_provenance(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 9, dtype=np.float64).reshape(2, 8, 9),
                name="operation-source",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(7.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_profile()
        profile_window = self.window.line_profile_window
        expected = profile_window._y / np.max(profile_window._y)

        profile_window.operation_result_requested.emit(
            profile_window._x.copy(),
            expected,
            "norm_max",
            {
                "operation": "normalize",
                "statistic": "max",
                "region": [float(profile_window._x[0]), float(profile_window._x[-1])],
                "reference_value": float(np.max(profile_window._y)),
            },
        )

        saved = [
            item
            for item in self.window.experiment.items()
            if item.name.startswith("operation-source_norm_max_lprof")
        ]
        self.assertEqual(len(saved), 1)
        np.testing.assert_allclose(saved[0].profile.values, expected)
        metadata = get_analysis_metadata(saved[0])
        self.assertEqual(
            metadata["parameters"]["profile_operation"]["statistic"],
            "max",
        )
        saved_viewer = self.window.saved_profile_windows.get(
            saved[0].item_id
        )
        if saved_viewer is not None:
            saved_viewer.close()
            self.app.processEvents()
        self.window._set_1d_operations_target(profile_window)
        self.window._add_dropped_profiles(
            profile_window,
            [saved[0].item_id],
        )
        self.assertEqual(len(profile_window._dropped_profiles), 1)
        self.assertIs(self.window._one_d_operations_target, profile_window)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.btn_remove_profile.isHidden()
        )
        self.assertEqual(
            profile_window._dropped_profiles[0]["name"],
            saved[0].name,
        )
        profile_window.close()
        self.app.processEvents()
        self.assertIsNone(self.window._one_d_operations_target)
        self.assertFalse(
            self.window.one_d_operations.operations_bar.isEnabled()
        )

    def test_save_z_and_plane_profiles_preserves_geometry_in_hdf5(self) -> None:
        folder = self.window.experiment.create_folder("Analysis")
        self.window.set_current_data_folder(folder.folder_id)
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float64).reshape(
                    3, 12, 14
                ),
                name="scan",
                source_path="/source/scan.dat",
            ).with_linear_axis_ranges(
                x_range=(0.0, 13.0),
                y_range=(0.0, 11.0),
                z_range=(100.0, 120.0),
                axis_units={"x": "um", "y": "um", "z": "eV"},
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)

        display.show_roi(True)
        display.viewer.set_roi(2.0, 3.0, 5.0, 4.0)
        source_item = self.window.experiment.get(source_id)
        expected_roi_px = source_item.stack.physical_roi_to_pixel(
            (2.0, 3.0, 5.0, 4.0)
        )
        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.assertFalse(hasattr(z_window, "btn_export_txt"))
        self.assertFalse(hasattr(z_window, "btn_export_png"))
        z_window.btn_save_profile.click()

        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 7.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        # The plane profile uses its own width box.
        plane_window.spin_profile_width.setValue(3)
        self.app.processEvents()
        self.assertFalse(hasattr(plane_window, "btn_export_txt"))
        self.assertFalse(hasattr(plane_window, "btn_export_png"))
        plane_window.btn_save_profile.click()

        saved = self.window.experiment.items(folder.folder_id)
        z_item = next(item for item in saved if item.kind == "z profile")
        plane_item = next(
            item for item in saved if item.kind == "plane profile"
        )
        self.assertEqual(z_item.name, "scan_zprof")
        self.assertEqual(plane_item.name, "scan_pprof")
        self.assertEqual(
            get_analysis_metadata(z_item)["geometry"]["physical"],
            (2.0, 3.0, 5.0, 4.0),
        )
        self.assertNotEqual(
            get_analysis_metadata(z_item)["annotation"]["color"],
            get_analysis_metadata(plane_item)["annotation"]["color"],
        )
        self.assertEqual(
            plane_window.current_index_line.pen.color().name(),
            "#000000",
        )
        self.assertEqual(len(_profile_marks(display)), 2)
        self.window.display_experiment_item(source_id)
        redisplayed = next(
            window
            for window in self.window._stack_displays_for_item(source_id)
            if window is not display
        )
        self.assertEqual(len(_profile_marks(redisplayed)), 2)
        redisplayed.close()
        self.app.processEvents()
        self.window.show_saved_profiles_overview(source_id)
        overview = self.window.saved_profile_overview_windows[source_id]
        z_curves = overview.curve_plots["z_profile"].listDataItems()
        self.assertEqual(len(z_curves), 1)
        self.assertEqual(
            z_curves[0].opts["pen"].color().name(),
            get_analysis_metadata(z_item)["annotation"]["color"],
        )
        self.assertEqual(
            [item.item_id for item in overview.plane_items],
            [plane_item.item_id],
        )
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            2,
        )
        self.assertEqual(
            get_analysis_metadata(plane_item)["geometry"]["width_px"],
            3,
        )
        self.assertIsNone(z_item.stack)
        self.assertEqual(z_item.profile.dims, ("z",))
        self.assertEqual(plane_item.stack.n_images, 1)
        self.assertEqual(
            plane_item.stack.shape2d,
            plane_window._slice_image.shape,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))

        restored_z = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "z profile"
        )
        restored_plane = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "plane profile"
        )
        z_metadata = get_analysis_metadata(restored_z)
        plane_metadata = get_analysis_metadata(restored_plane)
        self.assertEqual(
            z_metadata["geometry"]["pixel"],
            expected_roi_px,
        )
        np.testing.assert_allclose(
            plane_metadata["geometry"]["start_physical"],
            (2.0, 3.0),
        )
        self.assertEqual(
            plane_metadata["geometry"]["axis_units"]["x"],
            "um",
        )
        self.assertEqual(
            plane_metadata["source"]["data_browser_path"],
            "root/Analysis/scan",
        )
        self.assertEqual(
            plane_metadata["source"]["system_path"],
            str(Path("/source/scan.dat").resolve()),
        )
        self.assertNotIn("axes", plane_metadata["source"])
        self.assertNotIn("attrs", plane_metadata["source"])
        self.assertIn("annotation", z_metadata)
        self.assertIn("annotation", plane_metadata)
        self.window.display_experiment_item(restored_z.item_id)
        viewer = self.window.saved_profile_windows[restored_z.item_id]
        self.assertIsInstance(viewer, SavedProfileWindow)
        self.assertFalse(hasattr(viewer, "btn_save_profile"))
        self.assertFalse(hasattr(viewer, "current_index_line"))
        self.assertEqual(
            viewer.curve.opts["pen"].color().name(),
            z_metadata["annotation"]["color"],
        )
        np.testing.assert_allclose(viewer._y, restored_z.profile.values)
        self.window.display_experiment_item(restored_plane.item_id)
        plane_display = self.window.stack_display_windows[
            restored_plane.item_id
        ]
        self.assertTrue(plane_display.btn_show_acquisition.isVisible())
        plane_display.btn_show_acquisition.click()
        source_display = self.window.stack_display_windows[
            plane_metadata["source"]["item_id"]
        ]
        self.assertIn(restored_plane.item_id, _profile_marks(source_display))

    def test_profile_widths_are_per_window_and_not_defaults(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="widths")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(QPointF(2.0, 3.0), QPointF(10.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_profile()
        line_window = self.window.line_profile_window
        line_window.spin_profile_width.setValue(6)
        self.app.processEvents()
        self.assertEqual(self.window.line_profile_width, 6)

        # A new plane profile starts at 1 px, not at the line-profile width.
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        self.assertEqual(plane_window.spin_profile_width.value(), 1)
        plane_window.spin_profile_width.setValue(4)
        self.app.processEvents()
        # ...and changing it leaves the line profile alone.
        self.assertEqual(line_window.spin_profile_width.value(), 6)
        self.assertEqual(self.window.line_profile_width, 6)

    def test_line_slice_window_controls_averaging_width(self) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slice-width")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        slice_window = self.window.line_slice_window
        slice_window.setGeometry(35, 80, 640, 420)
        self.app.processEvents()
        original_geometry = QRect(slice_window.geometry())
        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            slice_window.spin_profile_width.setValue(5)
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(slice_window.geometry(), original_geometry)

        item = self.window.experiment.get(item_id)
        start_xy, end_xy = slice_window._line_points
        start_px, end_px = item.stack.physical_line_to_pixel(
            start_xy,
            end_xy,
        )
        _, expected = line_slice_from_stack(
            data,
            start_px,
            end_px,
            width_px=5,
        )
        self.assertEqual(slice_window.spin_profile_width.value(), 5)
        self.assertEqual(slice_window._profile_width, 5)
        # The plane-profile width is not shared with the line profile.
        self.assertEqual(self.window.line_profile_width, 1)
        self.assertEqual(display.viewer.line_profile_width_px, 5)
        np.testing.assert_allclose(slice_window._slice_image, expected)

        with patch.object(
            self.window,
            "_show_graph_linked_window",
            wraps=self.window._show_graph_linked_window,
        ) as show_linked:
            slice_window.btn_reverse_line.click()
            self.app.processEvents()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(slice_window.geometry(), original_geometry)
        reversed_start_xy, reversed_end_xy = slice_window._line_points
        reversed_start_px, reversed_end_px = item.stack.physical_line_to_pixel(
            reversed_start_xy,
            reversed_end_xy,
        )
        _, expected_reversed = line_slice_from_stack(
            data,
            reversed_start_px,
            reversed_end_px,
            width_px=5,
        )
        np.testing.assert_allclose(reversed_start_xy, end_xy)
        np.testing.assert_allclose(reversed_end_xy, start_xy)
        np.testing.assert_allclose(slice_window._slice_image, expected_reversed)

    def test_line_slice_window_has_image_controls_and_histogram_shortcut(
        self,
    ) -> None:
        data = np.arange(3 * 12 * 14, dtype=np.float64).reshape(3, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slice-controls")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        slice_window = self.window.line_slice_window
        self.assertEqual(slice_window.btn_auto_contrast.text(), "Auto")
        self.assertEqual(slice_window.btn_hist_mean_sigma.text(), "µ±3σ")
        for button in (slice_window.btn_auto_contrast, slice_window.btn_hist_mean_sigma):
            self.assertIs(button.parentWidget(), slice_window.histogram_row)
        self.assertTrue(slice_window.histogram_row.isHidden())
        self.assertEqual(slice_window.btn_hist.text(), "Hist")
        self.assertFalse(hasattr(slice_window, "btn_save_display"))
        self.assertEqual(slice_window.btn_copy_display.text(), "Copy")
        self.assertEqual(slice_window.btn_save_profile.text(), "Save")
        self.assertEqual(slice_window.lbl_profile_width.text(), "Width")
        self.assertFalse(slice_window.btn_hist.isChecked())
        self.assertEqual(slice_window.chk_lock_levels.text(), "Lock")
        self.assertTrue(slice_window.chk_lock_levels.isHidden())
        self.assertFalse(display.btn_hist.isChecked())

        slice_window.show()
        slice_window.raise_()
        slice_window.activateWindow()
        slice_window.graphics.viewport().setFocus()
        self.app.processEvents()
        QTest.keyClick(slice_window.graphics.viewport(), Qt.Key.Key_R)
        self.app.processEvents()

        self.assertTrue(slice_window.btn_hist.isChecked())
        self.assertTrue(slice_window.hist.isVisible())
        self.assertFalse(slice_window.chk_lock_levels.isHidden())
        self.assertTrue(slice_window.lbl_hist_low.isVisible())
        self.assertTrue(slice_window.edit_hist_low.isVisible())
        self.assertIn("sub", slice_window.lbl_hist_low.text())
        self.assertFalse(display.btn_hist.isChecked())

        visible = slice_window.update_histogram_from_visible_image()
        slice_window.btn_hist_mean_sigma.click()
        finite = visible[np.isfinite(visible)]
        mean = float(np.mean(finite))
        sigma = float(np.std(finite))
        np.testing.assert_allclose(
            slice_window.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )

        self.assertTrue(slice_window.copy_displayed_image_to_clipboard())
        self.assertFalse(QApplication.clipboard().image().isNull())

    def test_line_profile_can_use_plane_profile_window_as_source(self) -> None:
        data = np.arange(4 * 8 * 10, dtype=np.float64).reshape(4, 8, 10)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="plane-line-source").with_linear_axis_ranges(
                x_range=(0.0, 9.0),
                y_range=(0.0, 7.0),
                z_range=(40.0, 43.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 2.0),
            QPointF(8.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.show()
        plane_window.raise_()
        plane_window.activateWindow()
        plane_window.graphics.viewport().setFocus()
        self.app.processEvents()

        self.window.launch_line_profile_shortcut()
        self.assertTrue(plane_window._line_draw_mode)
        profile_window = self.window.line_profile_window
        plane_window._set_line_roi_points(
            QPointF(
                float(plane_window._distance[1]),
                float(plane_window._z_values[0]),
            ),
            QPointF(
                float(plane_window._distance[-2]),
                float(plane_window._z_values[-1]),
            ),
        )
        plane_window.set_line_profile_defined(True)
        with patch.object(profile_window, "raise_") as graph_raise:
            plane_window._emit_line_profile_finished()
            graph_raise.assert_not_called()
        self.app.processEvents()

        self.assertIs(
            self.window._display_for_profile_window(profile_window),
            plane_window,
        )
        profile_window.move(25, 91)
        profile_window.resize(620, 430)
        self.app.processEvents()
        original_geometry = QRect(profile_window.geometry())
        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(profile_window, "raise_") as graph_raise,
            patch.object(plane_window, "raise_") as plane_raise,
            patch.object(plane_window, "activateWindow") as plane_activate,
        ):
            profile_window.spin_profile_width.setValue(3)
            self.app.processEvents()
            graph_raise.assert_not_called()
            plane_raise.assert_not_called()
            plane_activate.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        with (
            patch.object(
                self.window,
                "_show_graph_linked_window",
                wraps=self.window._show_graph_linked_window,
            ) as show_linked,
            patch.object(profile_window, "raise_") as graph_raise,
            patch.object(plane_window, "raise_") as plane_raise,
            patch.object(plane_window, "activateWindow") as plane_activate,
        ):
            profile_window.btn_reverse_line.click()
            self.app.processEvents()
            graph_raise.assert_not_called()
            plane_raise.assert_not_called()
            plane_activate.assert_not_called()
        self.assertFalse(show_linked.call_args.kwargs.get("raise_window"))
        self.assertFalse(show_linked.call_args.kwargs.get("place"))
        self.assertEqual(profile_window.geometry(), original_geometry)

        plane_item = self.window._plane_profile_item_for_window(plane_window)
        expected = sample_line_profile_from_surface(
            plane_item.stack,
            plane_window,
            width_px=self.window.line_profile_width,
        )
        np.testing.assert_allclose(profile_window._x, expected.distance)
        np.testing.assert_allclose(profile_window._y, expected.profile)
        self.assertEqual(
            profile_window._analysis_metadata["source"]["item_id"],
            plane_window.item_id,
        )

    def test_closing_plane_profile_clears_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="plane-close")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()

        self.window.plot_line_slice()
        self.assertTrue(display.viewer.has_line_profile_roi())
        self.window.line_slice_window.close()
        self.app.processEvents()

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_minimizing_plane_profile_keeps_source_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="plane-minimize")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.plot_line_slice()
        profile = self.window.line_slice_window

        profile.showMinimized()
        self.app.processEvents()
        profile.showNormal()
        self.app.processEvents()
        self.assertTrue(display.viewer.has_line_profile_roi())
        profile.close()
        self.app.processEvents()
        self.assertFalse(display.viewer.has_line_profile_roi())

    def test_line_shared_by_line_and_plane_profiles_stays_until_both_close(
        self,
    ) -> None:
        # The line and plane profiles of an image draw from one line:
        # closing one of them removed it under the other.
        for first in ("line", "plane"):
            with self.subTest(closing_first=first):
                item_id = self.window.add_stack_to_experiment(
                    ImageStack(np.zeros((3, 12, 14)), name=f"shared-{first}")
                )
                self.window.display_experiment_item(item_id)
                display = self.window.stack_display_windows[item_id]
                self.window._set_active_window(item_id)
                display.viewer._set_line_roi_points(
                    QPointF(2.0, 3.0),
                    QPointF(10.0, 3.0),
                )
                display.viewer.set_line_profile_defined(True)
                display.viewer.line_roi.show()
                display.viewer._update_line_profile_band()
                self.window.plot_line_profile()
                self.window.plot_line_slice()
                windows = {
                    "line": self.window.line_profile_window,
                    "plane": self.window.line_slice_window,
                }
                other = windows["plane" if first == "line" else "line"]

                windows[first].close()
                self.app.processEvents()
                self.assertTrue(other.isVisible())
                self.assertTrue(display.viewer.has_line_profile_roi())
                self.assertTrue(self.window.processing.chk_line_roi.isChecked())

                other.close()
                self.app.processEvents()
                self.assertFalse(display.viewer.has_line_profile_roi())
                self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_closing_xps_profile_of_a_closed_image_keeps_other_markers(
        self,
    ) -> None:
        # Its image closed, an XPS profile window cleared the XPS markers
        # of the image in front instead.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="xps-front")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer.show_xps_scale_markers()
        self.assertEqual(len(display.viewer._xps_marker_targets), 2)
        orphan = SimpleNamespace(
            _source_display_item_id="closed-image",
            _source_display_id="closed-image",
        )

        self.window._clear_xps_profile_overlay(orphan)

        self.assertEqual(len(display.viewer._xps_marker_targets), 2)

    def test_line_roi_checkbox_starts_and_hides_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="line-roi")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.processing.chk_line_roi.setChecked(True)
        self.assertTrue(display.viewer._line_draw_mode)

        display.viewer._set_line_roi_points(
            QPointF(2.0, 3.0),
            QPointF(10.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        display.viewer._update_line_profile_band()
        self.window.processing.chk_line_roi.setChecked(False)

        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_band.isVisible())

    def test_draw_button_line_starts_a_replacement_line_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 10, 10)), name="draw-line")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()

        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(2.0, 2.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.processing.btn_draw_line.click()

        self.assertTrue(display.viewer._line_draw_mode)
        self.assertFalse(display.viewer.line_roi.isVisible())
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())
        self.assertIn(
            "background-color",
            self.window.processing.btn_draw_line.styleSheet(),
        )

        def viewport_point(x: float, y: float):
            scene = display.viewer.plot.vb.mapViewToScene(QPointF(x, y))
            return display.viewer.mapFromScene(scene)

        start = viewport_point(2.0, 2.0)
        end = viewport_point(8.0, 6.0)
        QTest.mousePress(
            display.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            start,
        )
        QTest.mouseMove(display.viewer.viewport(), end, delay=20)
        QTest.mouseRelease(
            display.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            end,
        )
        self.app.processEvents()
        self.assertTrue(display.viewer.line_profile_is_defined())
        self.assertTrue(display.viewer.has_line_profile_roi())

    def test_ellipse_and_point_selections_create_z_profiles(self) -> None:
        data = np.arange(2 * 10 * 10, dtype=np.float64).reshape(2, 10, 10)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="draw-area")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.app.processEvents()

        display.viewer.start_drawing("ellipse")
        display.viewer._set_area_selection_from_points(
            "ellipse",
            QPointF(2.0, 2.0),
            QPointF(7.0, 7.0),
        )
        display.viewer._selection_type = "ellipse"
        ellipse_mask = display.viewer.selection_mask()
        self.assertGreater(np.count_nonzero(ellipse_mask), 0)
        self.assertLess(np.count_nonzero(ellipse_mask), 36)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, ellipse_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("point")
        display.viewer.point_selection.setPos(4.0, 5.0)
        display.viewer.point_selection.show()
        display.viewer._selection_type = "point"
        point_mask = display.viewer.selection_mask()
        self.assertEqual(np.count_nonzero(point_mask), 1)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, point_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("polygon")
        display.viewer._polygon_points = [
            QPointF(1.0, 1.0),
            QPointF(8.0, 1.0),
            QPointF(4.0, 8.0),
        ]
        display.viewer._finish_polygon_selection()
        polygon_mask = display.viewer.selection_mask()
        self.assertEqual(display.viewer.active_selection_type(), "polygon")
        self.assertGreater(np.count_nonzero(polygon_mask), 1)
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, polygon_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        display.viewer.start_drawing("circle")
        display.viewer._set_area_selection_from_points(
            "circle",
            QPointF(2.0, 2.0),
            QPointF(7.0, 5.0),
        )
        display.viewer._selection_type = "circle"
        circle_geometry = display.viewer.selection_geometry()
        self.assertEqual(circle_geometry["type"], "circle")
        self.assertAlmostEqual(
            circle_geometry["bounds"][2],
            circle_geometry["bounds"][3],
        )
        circle_mask = display.viewer.selection_mask()
        self.window.plot_z_profile()
        np.testing.assert_allclose(
            self.window.z_profile_window._y,
            data[:, circle_mask].mean(axis=1),
        )
        self.window.z_profile_window.btn_save_profile.click()

        saved_profiles = [
            item
            for item in self.window.experiment.items()
            if item.kind == "z profile"
        ]
        self.assertEqual(
            {
                get_analysis_metadata(item)["geometry"]["type"]
                for item in saved_profiles
            },
            {"ellipse", "point", "polygon", "circle"},
        )
        self.assertEqual(len(_profile_marks(display)), 4)
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        self.assertEqual(
            overview.image_viewer.analysis_annotation_count(),
            4,
        )

    def test_z_profile_uses_active_display_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="profile",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 3.0, 3.0)

        self.assertEqual(
            self.window.processing.cmb_zprofile_stat.currentData(),
            "mean",
        )
        self.assertEqual(
            self.window.processing.cmb_zprofile_stat.currentText(),
            "Mean value",
        )
        self.assertEqual(
            self.window.processing.btn_z_profile.text(),
            "Plot z-profile",
        )
        self.window.processing.select_draw_mode("rectangle")
        self.assertTrue(self.window.processing.btn_draw_rectangle.isChecked())

        self.window.plot_z_profile()

        self.assertIsNotNone(self.window.z_profile_window)
        self.assertEqual(self.window.z_profile_window._y.size, 3)
        self.assertFalse(self.window.processing.btn_draw_rectangle.isChecked())
        self.assertFalse(hasattr(self.window.z_profile_window, "chk_grid"))
        self.assertFalse(hasattr(self.window.z_profile_window, "chk_symbols"))

        z_window = self.window.z_profile_window
        with (
            patch.object(z_window, "show") as show_mock,
            patch.object(z_window, "raise_") as raise_mock,
        ):
            display.viewer.set_roi(7.0, 7.0, 3.0, 3.0)
        show_mock.assert_not_called()
        raise_mock.assert_not_called()

        selected_values = np.asarray(display.stack.data)[
            :, display.viewer.selection_mask()
        ]
        expected = selected_values.mean(axis=1)
        np.testing.assert_allclose(z_window._y, expected)

    def test_z_profile_without_selection_arms_rectangle_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14), dtype=np.float32), name="z-arm")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.plot_z_profile()

        self.assertEqual(display.viewer.drawing_mode(), "rectangle")
        self.assertTrue(self.window.processing.btn_draw_rectangle.isChecked())
        self.assertEqual(
            self.window._pending_profile_after_draw.get(item_id),
            "z",
        )

    def test_plane_profile_without_line_arms_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14), dtype=np.float32), name="plane-arm")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        try:
            with patch("pyathina.app.QMessageBox.information") as information:
                self.window.plot_line_slice()
            information.assert_not_called()
            self.assertTrue(display.viewer._line_draw_mode)
            self.assertTrue(self.window.processing.btn_draw_line.isChecked())
            self.assertFalse(self.window.processing.btn_draw_rectangle.isChecked())
            self.assertEqual(
                self.window._pending_profile_after_draw.get(item_id),
                "plane",
            )
        finally:
            display.viewer.clear_drawing_selection()
            self.window.processing.select_draw_mode("", emit=False)
            self.window._pending_profile_after_draw.clear()

    def test_plane_profile_clears_draw_button_after_plotting(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-clear",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.processing.select_draw_mode("line")
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())

        self.window.plot_line_slice()

        self.assertIsNotNone(self.window.line_slice_window)
        self.assertFalse(self.window.processing.btn_draw_line.isChecked())

    def test_draw_line_button_targets_active_plane_profile_window(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-draw-target",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.clear_line_profile_roi()
        self.window._last_measurement_surface = "plane"

        self.window.processing.btn_draw_line.click()

        self.assertTrue(plane_window._line_draw_mode)
        self.assertFalse(display.viewer._line_draw_mode)
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())

    def test_line_profile_from_plane_profile_arms_plane_line_drawing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(3 * 12 * 14, dtype=np.float32).reshape(3, 12, 14),
                name="plane-line-profile",
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(
            QPointF(1.0, 1.0),
            QPointF(8.0, 6.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_slice()
        plane_window = self.window.line_slice_window
        plane_window.clear_line_profile_roi()
        self.window._last_measurement_surface = "plane"

        self.window.plot_line_profile()

        self.assertTrue(plane_window._line_draw_mode)
        self.assertTrue(self.window.processing.btn_draw_line.isChecked())
        self.assertEqual(
            self.window._pending_profile_after_draw.get(plane_window.item_id),
            "line",
        )


if __name__ == "__main__":
    unittest.main()
