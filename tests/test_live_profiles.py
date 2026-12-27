"""Tests of profiles, through the main window."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtCore import QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QImage, QPainter, QTransform
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMenu

from pyathina.analysis import get_analysis_metadata
from pyathina.drawing import PROFILE_KIND
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.processing import line_slice_from_stack
from pyathina.profile_sampling import sample_line_profile_from_surface
from pyathina.profileviewer import SavedProfileWindow
from pyathina.slice_profiles import area_curve
from pyathina.theme import widget_role
from pyathina.viewer import (
    LINE_END_COLOR,
    LINE_START_COLOR,
    VisibleHistogramImageItem,
    contrast_levels,
)
from pyathina.zprofile import ZProfileScaleDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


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
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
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

        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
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
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            made = self.window.xps_profiles_from_saved_settings([first])
        information.assert_not_called()
        self.assertEqual(len(made), 1)
        saved["line_points"] = [[-0.5, 2.0], [12.5, 2.0]]
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.assertEqual(self.window.xps_profiles_from_saved_settings([first]), [])
        self.assertIn("outside this image", information.call_args.args[2])

        # Each end of an axis with uneven steps has a border of its own: here
        # the pixels reach from 0.75 to 15.
        x = np.r_[1.0, np.arange(1.5, 6.5, 0.5), 12.0]
        for coords in (x, x[::-1]):
            array = self.window.experiment.get(first).stack.data_array
            array = array.assign_coords(x=("x", coords, array.coords["x"].attrs))
            uneven = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="uneven"))
            for end, inside in ((14.9, True), (15.1, False), (0.8, True), (0.7, False)):
                with self.subTest(first=coords[0], end=end), patch("PyQt6.QtWidgets.QMessageBox.information"):
                    saved["line_points"] = [[3.0, 2.0], [end, 2.0]]
                    self.assertEqual(len(self.window.xps_profiles_from_saved_settings([uneven])), int(inside))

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
        # A graph the user gave a title (Window Title…) is listed by it, "&"
        # shown as it is.
        viewer.set_own_title("Fe & Co")
        with patch.object(QMenu, "exec", new=capture_actions):
            self.window.workspace._show_data_context_menu(
                tree.visualItemRect(tree_item).center()
            )
        self.assertEqual(captured_targets[-1], "Fe && Co")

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

    def test_area_tools_take_the_area_beside_a_line(self) -> None:
        """A line on the image hid every area in sight from them."""
        item_id, display = self._marquee_test_display("area-and-line")
        viewer = display.viewer
        viewer._set_line_roi_points(QPointF(0, 8), QPointF(9, 8))
        viewer.set_line_profile_defined(True)
        viewer.marquee.set_marquee(QRectF(1.0, 1.0, 2.0, 2.0))
        self._trigger(viewer.marquee.build_menu(), "Z-profile")
        # Columns and rows 1 to 3 of layers of 10 x 10 pixels numbered from 0.
        z_window = self.window.z_profile_window
        np.testing.assert_allclose(z_window._y, [22.0, 122.0, 222.0])
        viewer.show_line_profile_roi()  # the line shown last, the area moved
        viewer.roi.setPos((4.0, 1.0))
        np.testing.assert_allclose(z_window._y, [25.0, 125.0, 225.0])
        self.assertEqual(viewer.roi_rect(), QRectF(4.0, 1.0, 2.0, 2.0))
        self.assertTrue(viewer.line_roi.isVisible())

        # ROI Draw > Clear tells those who count in the area.
        changes = []
        display.roi_changed.connect(changes.append)
        self.window.start_active_drawing("clear")
        self.assertEqual(changes, [item_id])
        self.assertIsNone(viewer.selection_geometry())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())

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

    def test_slanted_lines_on_a_band_map_are_measured_in_pixels(self) -> None:
        # 0.5 deg and 0.05 eV per pixel: the line spans 40 x 20 pixels.
        stack = ImageStack(np.zeros((3, 21, 41)), name="band").with_linear_axis_ranges(
            x_range=(-10.0, 10.0), y_range=(-1.0, 0.0), axis_units={"x": "deg", "y": "eV"}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(QPointF(-10.0, -1.0), QPointF(10.0, 0.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window.plot_line_profile()
        self.window.plot_line_slice()
        line_window = self.window.line_profile_window
        plane_window = self.window.line_slice_window
        self.assertAlmostEqual(line_window._x[-1], np.hypot(40.0, 20.0))
        self.assertAlmostEqual(plane_window._distance[-1], np.hypot(40.0, 20.0))
        for window in (line_window, plane_window):
            result = window._analysis_metadata["result"]
            self.assertEqual(result["x_label"], "distance (px)")
            self.assertEqual(result["distance_axis_attrs"]["units"], "px")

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

    def test_line_profile_follows_the_layer_beside_a_plane_profile(self) -> None:
        # Layer k holds 10 k. Moving the line redraws the plane profile too,
        # which took the line profile, L and Measure from the image.
        data = 10.0 * np.arange(4.0)[:, None, None] * np.ones((4, 20, 30))
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="S"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(5, 5), QPointF(20, 5))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.window.plot_line_slice(source_display=display)
        display.activateWindow()  # a click on the image
        self.window._set_active_window(item_id, display)
        self.app.processEvents()
        display.viewer._set_line_roi_points(QPointF(5, 8), QPointF(20, 8))
        self.window._on_display_line_changed(item_id)
        profile_window = self.window.line_profile_window
        profile_window.setGeometry(25, 90, 620, 430)
        self.app.processEvents()
        geometry = QRect(profile_window.geometry())

        with patch.object(profile_window, "raise_") as profile_raise:
            display.slider.setValue(3)
            self.app.processEvents()
            profile_raise.assert_not_called()
        np.testing.assert_allclose(profile_window._y, np.full(16, 30.0))
        self.assertEqual(profile_window.geometry(), geometry)

        self.assertIsNone(self.window._active_plane_profile_window())
        self.window.start_active_measurement("distance")
        self.assertTrue(display.viewer.measurement_targets[0].isVisible())

    def test_open_profiles_follow_a_dataset_that_changes_in_place(self) -> None:
        """Processing, Restore from backup, the console: the z-profile and
        the plane profile kept the old values, and Save stored them."""
        # Layer k holds 10 k + the column.
        data = 10.0 * np.arange(3.0)[:, None, None] + np.ones((3, 8, 1)) * np.arange(9.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="S"))
        self.window.backup_experiment_item(item_id)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(7.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        plane._set_line_roi_points(QPointF(2.0, 0.0), QPointF(2.0, 2.0))  # at column 3
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        line = self.window.line_profile_window
        display.show_roi(True)
        display.viewer.set_roi(1.6, 1.6, 2.8, 2.8)  # columns 2 to 4
        self.window.plot_z_profile()
        z_profile = self.window.z_profile_window
        self.window._set_1d_operations_target(line)

        def check(factor: float) -> None:
            for shown in (z_profile._y, line._y):
                np.testing.assert_allclose(shown, factor * np.array([3.0, 13.0, 23.0]))
            np.testing.assert_allclose(
                plane._slice_image, factor * (10.0 * np.arange(3.0)[:, None] + np.arange(1.0, 8.0))
            )
            self.assertIs(self.window._one_d_operations_target, line)

        check(1.0)
        item = self.window.experiment.get(item_id)
        self.window._replace_active_processed_stack(item, display, ImageStack(2.0 * data, name="S"))
        check(2.0)
        # With another image in front.
        other_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 8, 9)), name="other"))
        self.window.display_experiment_item(other_id)
        self.assertEqual(self.window.active_window_id, other_id)
        self.window.restore_experiment_backup(item_id)
        check(1.0)

    def test_reopened_profiles_follow_a_dataset_that_changes_in_place(self) -> None:
        """After Save and Open the z-profile had no area on the image and the
        line profile of the plane profile no line on it: both kept the old
        values, and Save stored them."""
        # Layer k holds 10 k + the column.
        data = 10.0 * np.arange(3.0)[:, None, None] + np.ones((3, 8, 1)) * np.arange(9.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="S"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(7.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        plane._set_line_roi_points(QPointF(2.0, 0.0), QPointF(2.0, 2.0))  # at column 3
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        area = {"type": "ellipse", "bounds": [1.6, 1.6, 2.8, 2.8]}  # columns 2 to 4
        display.viewer.set_selection_geometry(area)
        self.window.plot_z_profile()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "follow.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        display = self.window.stack_display_windows[item_id]
        z_profile = self.window.z_profile_window
        line = self.window.line_profile_window
        self.assertEqual(display.viewer.selection_geometry(), area)
        self.assertEqual(z_profile.selection_geometry(), area)
        np.testing.assert_allclose(
            display.viewer.get_line_profile_points(), ((1.0, 5.0), (7.0, 5.0))
        )
        item = self.window.experiment.get(item_id)
        self.window._replace_active_processed_stack(item, display, ImageStack(2.0 * data, name="S"))
        # Columns 2 to 4 of 2 (10 k + column), and column 3 of the plane.
        np.testing.assert_allclose(z_profile._y, [6.0, 26.0, 46.0])
        np.testing.assert_allclose(line._y, [6.0, 26.0, 46.0])

    def test_reopened_z_profile_area_goes_back_on_its_own_window(self) -> None:
        """The area of a z-profile made on a second window of the image went
        onto the first window after Open."""
        data = 10.0 * np.arange(3.0)[:, None, None] + np.ones((3, 8, 1)) * np.arange(9.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="S"))
        self.window.display_experiment_item(item_id)
        self.window.display_experiment_item(item_id)
        first = self.window.stack_display_windows[item_id]
        (second,) = [d for d in self.window._stack_displays_for_item(item_id) if d is not first]
        self.window._set_active_window(item_id, second)
        area = {"type": "rectangle", "bounds": [1.6, 1.6, 2.8, 2.8]}
        second.viewer.set_selection_geometry(area)
        self.window.plot_z_profile(source_display=second)
        second_id = second.display_id
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "second.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        first = self.window.stack_display_windows[item_id]
        second = self.window.additional_stack_display_windows[second_id]
        self.assertEqual(second.viewer.selection_geometry(), area)
        self.assertIsNone(first.viewer.selection_geometry())

    def test_curves_dropped_on_a_saved_profile_come_back_after_open(self) -> None:
        def make(name: str, values: list[float]) -> str:
            profile = xr.DataArray(
                values,
                dims=("energy",),
                coords={"energy": 700.0 + np.arange(len(values), dtype=float)},
            )
            return self.window.experiment.add_profile(profile, name=name, kind="z profile").item_id

        first_id = make("Fe edge A", [1.0, 2.0, 3.0])
        b_id = make("Fe edge B", [3.0, 2.0, 1.0])
        c_id = make("Fe edge C", [2.0, 2.5, 3.0])
        self.window.display_experiment_item(first_id)
        viewer = self.window.saved_profile_windows[first_id]
        viewer.profiles_dropped.emit([b_id, c_id])
        legend = not viewer._profile_legend_visible  # (Style > Show legend)
        viewer._set_profile_legend_visible(legend)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curves.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        viewer = self.window.saved_profile_windows[first_id]
        self.assertEqual(
            [(entry["item_id"], entry["name"]) for entry in viewer._dropped_profiles],
            [(b_id, "Fe edge B"), (c_id, "Fe edge C")],
        )
        self.assertEqual(viewer.legend.isVisible(), legend)
        np.testing.assert_array_equal(viewer._dropped_profiles[0]["y"], [3.0, 2.0, 1.0])
        # A curve whose profile is gone is left out, without a message.
        layout = self.window._current_workspace_layout_state()
        viewer.close()
        self.assertTrue(self._wait_until(lambda: first_id not in self.window.saved_profile_windows))
        self.window.experiment.remove(b_id)
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.window._restore_saved_profile_layouts(layout)
        information.assert_not_called()
        viewer = self.window.saved_profile_windows[first_id]
        self.assertEqual([entry["item_id"] for entry in viewer._dropped_profiles], [c_id])

    def test_set_scaling_keeps_area_line_and_view_on_their_pixels(self) -> None:
        """They stayed at their numbers, so on other pixels, and the open
        profiles with them; a zoomed view had nothing of the image in it."""
        # Layer k holds 100 k + the column.
        data = 100.0 * np.arange(3.0)[:, None, None] + np.ones((3, 10, 1)) * np.arange(15.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="S"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        viewer = display.viewer
        viewer._set_line_roi_points(QPointF(2.0, 6.0), QPointF(11.0, 6.0))
        viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        xps = self.window._ensure_xps_profile_window(item_id)
        xps.spin_epp.setValue(0.5)
        xps.set_xps_scale((3.0, 6.0), (9.0, 6.0))
        self.window.plot_xps_profile(window=xps, source_display=display)
        energies = xps._x.copy()
        self.assertAlmostEqual(energies[-1] - energies[0], 4.5)
        display.show_roi(True)
        viewer.set_roi(2.6, 1.6, 2.8, 2.8)  # touches columns 3 to 5, rows 2 to 4
        self.window.plot_z_profile()
        viewer.plot.vb.setRange(xRange=(1.0, 13.0), yRange=(1.0, 8.0), padding=0)
        mask = viewer.selection_mask()
        self.assertEqual(int(mask.sum()), 9)

        # 0.5 µm per pixel, and y from high to low.
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.scaling.return_value = (
            {"x": (0.0, 7.0), "y": (4.5, 0.0), "z": None},
            dict.fromkeys("xyz", ""),
            {"x": "µm", "y": "µm", "z": ""},
        )
        with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
            self.window.set_item_scaling(item_id)
        np.testing.assert_array_equal(viewer.selection_mask(), mask)
        np.testing.assert_allclose(viewer.get_roi_bounds(), (1.3, 2.3, 1.4, 1.4))
        np.testing.assert_allclose(self.window.z_profile_window._y, [4.0, 104.0, 204.0])
        np.testing.assert_allclose(viewer.get_line_profile_points(), ((1.0, 1.5), (5.5, 1.5)))
        line = self.window.line_profile_window
        np.testing.assert_allclose(line._x, 0.5 * np.arange(10.0))
        np.testing.assert_allclose(line._y, np.arange(2.0, 12.0))
        np.testing.assert_allclose(xps._x, energies, atol=1e-9)
        np.testing.assert_allclose(xps.xps_scale().high_ke_xy, (4.5, 1.5))
        (x0, x1), (y0, y1) = viewer.plot.vb.targetRange()
        np.testing.assert_allclose((x0, x1, y0, y1), (0.5, 6.5, 0.5, 4.0))

        # The other shapes.
        def scale_back() -> None:
            dialog.scaling.return_value = (
                {"x": (0.0, 14.0), "y": (0.0, 9.0), "z": None},
                dict.fromkeys("xyz", ""), dict.fromkeys("xyz", ""),
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                self.window.set_item_scaling(item_id)

        viewer.clear_line_profile_roi()
        viewer.clear_area_selection()
        viewer._polygon_points = [QPointF(1.1, 0.6), QPointF(5.9, 0.6), QPointF(3.6, 4.1)]
        viewer._finish_polygon_selection()
        polygon = viewer.selection_mask()
        self.assertGreater(int(polygon.sum()), 5)
        scale_back()
        np.testing.assert_array_equal(viewer.selection_mask(), polygon)
        np.testing.assert_allclose(
            viewer.selection_geometry()["points"], [[2.2, 7.8], [11.8, 7.8], [7.2, 0.8]]
        )

    def test_a_line_on_the_plane_profile_follows_its_width(self) -> None:
        rng = np.random.default_rng(4)
        item_id = self.window.add_stack_to_experiment(ImageStack(rng.random((3, 12, 20)), name="S"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(2.0, 6.0), QPointF(17.0, 6.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        plane._set_line_roi_points(QPointF(0.0, 1.0), QPointF(15.0, 1.0))
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        before = plane._slice_image[1].copy()
        plane.spin_profile_width.setValue(5)
        self.assertFalse(np.allclose(plane._slice_image[1], before))
        np.testing.assert_allclose(self.window.line_profile_window._y, plane._slice_image[1])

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

        # Closed with its image, and deleted.
        self.assertTrue(sip.isdeleted(profile_window) or not profile_window.isVisible())
        self.assertNotIn(item_id, self.window.xps_profile_windows)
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

    def test_an_inf_pixel_is_no_contrast_level(self) -> None:
        # One Inf (a division by zero) was the upper level of the image in
        # Show saved profiles: it was black, and with Hist on the window
        # painted itself for ever, so athina stood still.
        data = np.random.default_rng(0).random((2, 20, 30)) + 1.0
        data[:, 3, 4] = np.inf
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="ratio"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 3.0), QPointF(28.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        self.window.save_plane_profile()
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        finite = data[0][np.isfinite(data[0])]
        np.testing.assert_allclose(
            overview.image_viewer.hist.getLevels(), (finite.min(), finite.max())
        )
        self.assertTrue(np.isfinite(overview.plane_hist.getLevels()).all())

        # An image without any value, and one whose range no float holds.
        item = VisibleHistogramImageItem(axisOrder="row-major")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            item.setImage(np.full((4, 5), np.nan), autoLevels=True)
        self.assertEqual(tuple(item.getLevels()), (0.0, 255.0))
        item.setImage(np.array([[-1.79e308, 0.0], [1.0, 1.79e308]]), levels=(0.0, 1.0))
        with np.errstate(over="ignore"):
            self.assertEqual(item.getHistogram(), (None, None))
        item.setImage(np.array([[-1.79e308, 0.0], [1.0, 2.0]]), levels=(0.0, 1.0))
        self.assertEqual(item.getHistogram(), (None, None))
        item.setImage(np.array([[0.0, 1.0], [2.0, np.inf]]), levels=(0.0, 1.0))
        self.assertEqual(item.getHistogram()[1].sum(), 3)

        # µ ± 3σ, and for values whose σ no float holds the lowest and highest.
        values = np.array([1.0, 2.0, 6.0])
        self.assertEqual(
            contrast_levels(values, mean_sigma=True),
            (3.0 - 3.0 * np.std(values), 3.0 + 3.0 * np.std(values)),
        )
        self.assertEqual(contrast_levels(values, mean_sigma=False), (1.0, 6.0))
        self.assertEqual(contrast_levels(np.full(4, 7.0), mean_sigma=True), (6.5, 7.5))
        self.assertEqual(contrast_levels(np.array([1e300, 3e300]), mean_sigma=True), (1e300, 3e300))
        largest = np.finfo(np.float64).max
        for marks in (
            [1e20, 1.0, 2.0], [largest, 1.0], [-largest, largest, 0.0],
            [largest, largest], [-largest, -largest], [1e17, 1e17],
        ):
            for dtype in (np.float32, np.float64):
                with np.errstate(over="ignore"):
                    values = np.array(marks, dtype=dtype)
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                low, high = contrast_levels(values, mean_sigma=True)
                self.assertTrue(np.isfinite(high - low) and high > low, (marks, dtype))

    def test_xps_profile_starts_with_the_start_voltage_of_the_layer(self) -> None:
        # The metadata of a stack list one for every image; the first was
        # taken on all of them.
        voltages = [100.0, 101.0, 102.0, 103.0]
        for axis in ("Start Voltage", "time"):
            array = xr.DataArray(
                np.ones((4, 8, 12)),
                dims=("z", "y", "x"),
                coords={
                    "z": ("z", voltages if axis != "time" else np.arange(4.0), {"long_name": axis}),
                    "y": np.arange(8.0),
                    "x": np.arange(12.0),
                },
                attrs={"Start Voltage": {"value": voltages, "units": "V"}},
            )
            item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=axis))
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            self.window._set_active_window(item_id, display)
            display.set_frame(3)
            self.window.launch_xps_profile()
            xps = self.window.xps_profile_windows[item_id]
            with self.subTest(axis):
                self.assertEqual(xps.spin_stv.value(), 103.0)
                display.slider.setValue(1)  # no scale set yet: it follows
                self.assertEqual(xps.spin_stv.value(), 101.0)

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

    def test_the_z_profile_of_angles_is_their_circular_mean(self) -> None:
        """178° and -178° average to 180°, as in the Slice viewer: the
        plain mean of the area was near 0° (-35.6° here)."""

        def angles(first: float, second: float, name: str) -> str:
            data = np.empty((3, 8, 8))
            for k in range(3):  # each layer is turned by one more degree
                data[k, :, :4], data[k, :, 4:] = first + k, second + k
            data[1, 2, 2] = np.nan
            stack = ImageStack(data, name=name)
            stack.data_array.attrs["units"] = "deg"
            return self.window.add_stack_to_experiment(stack)

        item_id, other_id = angles(178.0, -178.0, "angles"), angles(358.0, 2.0, "others")
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show_roi(True)
        display.viewer.set_roi(1.6, 1.6, 4.8, 4.8)  # 5 rows of 2 and 3 pixels
        self.window.plot_z_profile()
        z_profile = self.window.z_profile_window

        def mean(first: float, ones: int, second: float, others: int) -> float:
            first, second = np.radians([first, second])
            return np.degrees(np.arctan2(
                ones * np.sin(first) + others * np.sin(second), ones * np.cos(first) + others * np.cos(second)
            ))

        right = [mean(178.0, 10, -178.0, 15), mean(179.0, 9, -177.0, 15), mean(180.0, 10, -176.0, 15)]
        np.testing.assert_allclose(z_profile._y, right, atol=1e-9)  # -179.6, -178.5, -177.6
        stack = self.window.experiment.get(item_id).stack
        np.testing.assert_allclose(area_curve(stack, "z", "x", "y", (1.6, 1.6, 4.8, 4.8)), right, atol=1e-9)
        self.window.save_z_profile()
        saved = list(self.window.experiment.items())[-1]
        np.testing.assert_allclose(saved.profile.values, right, rtol=1e-6)
        parameters = get_analysis_metadata(saved.profile)["parameters"]
        self.assertEqual((parameters["mean"], parameters["angle_period"]), ("circular", 360.0))
        # Compare, with a map whose angles go from 0° to 360°.
        z_profile.edit_compare_path.setText(self.window.experiment.item_path(other_id))
        z_profile.chk_compare_profile.setChecked(True)
        self.window.update_z_profile_comparison()
        np.testing.assert_allclose(z_profile._comparison_y, np.add(right, 180.0), atol=1e-9)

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

    def _two_stacks_with_profiles(self):
        """Two stacks, A (700 to 710 eV, layer k holds k) and B (0 to 100 s,
        100 + k), each with a line; the profiles are of A, which has an area
        too, and B is in front."""
        data = np.arange(11.0)[:, None, None] * np.ones((11, 20, 30))
        displays = []
        for name, z_range, unit, y in (("A", (700.0, 710.0), "eV", 5.0), ("B", (0.0, 100.0), "s", 9.0)):
            stack = ImageStack(data if name == "A" else 100.0 + data, name=name)
            item_id = self.window.add_stack_to_experiment(
                stack.with_linear_axis_ranges(z_range=z_range, axis_units={"z": unit})
            )
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.viewer._set_line_roi_points(QPointF(2.0, y), QPointF(12.0, y))
            display.viewer.set_line_profile_defined(True)
            displays.append(display)
        a, b = displays
        a.viewer.set_rectangle_roi(QRectF(3.0, 3.0, 6.0, 6.0))
        self.window.plot_z_profile(source_display=a)
        self.window.plot_line_slice(source_display=a)
        self.window.plot_line_profile(source_display=a)
        for window in (
            self.window.z_profile_window, self.window.line_slice_window, self.window.line_profile_window
        ):
            window.show()
        self.window._set_active_window(b.item_id, b)
        return a, b

    def test_profile_windows_follow_the_layer_of_their_own_image(self) -> None:
        a, b = self._two_stacks_with_profiles()
        z_profile, plane = self.window.z_profile_window, self.window.line_slice_window
        line = self.window.line_profile_window
        b.slider.setValue(7)  # the marks went to 707 and 70 eV, the line to B
        self.assertEqual(a.current_index, 0)
        self.assertEqual(z_profile.current_index_line.value(), 700.0)
        self.assertEqual(plane.current_index_line.value(), 700.0)
        self.assertEqual(line._stack_name, "A")
        # Linked to B, A steps with it.
        self.window._linked_views.update({a.display_id: b.display_id, b.display_id: a.display_id})
        b.slider.setValue(4)
        self.assertEqual(a.current_index, 4)
        self.assertEqual(z_profile.current_index_line.value(), 704.0)
        self.assertEqual(plane.current_index_line.value(), 704.0)
        np.testing.assert_allclose(line._y, 4.0)
        self.window._linked_views.clear()

    def test_profiles_follow_their_image_while_its_line_is_hidden(self) -> None:
        # Draw > Circle hides the line: its profiles stayed at that layer, and
        # at the values of before when the dataset changed.
        a, _b = self._two_stacks_with_profiles()
        a.viewer.start_drawing("circle")
        self.assertFalse(a.viewer.has_line_profile_roi())
        line, plane = self.window.line_profile_window, self.window.line_slice_window
        a.set_frame(3)
        np.testing.assert_allclose(line._y, 3.0)
        item = self.window.experiment.get(a.item_id)
        self.window._replace_active_processed_stack(
            item, a, ImageStack(10.0 * item.stack.data, name="A")
        )
        np.testing.assert_allclose(line._y, 30.0)
        np.testing.assert_allclose(plane._slice_image[:, 0], 10.0 * np.arange(11.0))
        self.assertFalse(a.viewer.has_line_profile_roi())  # and it stays hidden

    def test_an_interactive_result_leaves_the_profile_of_another_image(self) -> None:
        a, _b = self._two_stacks_with_profiles()
        sources = [
            self.window.experiment.get(
                self.window.add_stack_to_experiment(ImageStack(np.full((1, 20, 30), value), name=name))
            )
            for name, value in (("plus", 3.0), ("minus", 1.0))
        ]
        with patch.object(self.window, "_select_xmcd_sources", return_value=tuple(sources)):
            self.window.open_interactive_xmcd()
        item_id, interactive = next(iter(self.window._interactive_xmcd_windows.items()))
        self.window._set_active_window(item_id, interactive)
        line = self.window.line_profile_window
        interactive.viewer._set_line_roi_points(QPointF(2.0, 5.0), QPointF(12.0, 5.0))
        interactive.viewer.set_line_profile_defined(True)  # none of the open profiles is of it
        interactive.spin_factor.setValue(2.0)
        self.assertEqual(line._stack_name, "A")
        self.window.plot_line_profile(source_display=interactive)
        self.window._set_active_window(a.item_id, a)
        interactive.viewer.hide_line_profile_roi()
        interactive.spin_factor.setValue(3.0)  # not in front, its line hidden
        np.testing.assert_allclose(line._y, 0.0)  # (3 - 3) / (3 + 3)

    def test_open_profiles_follow_a_new_name(self) -> None:
        a, b = self._two_stacks_with_profiles()
        self.window.plot_xps_profile(source_display=a)
        self.window.xps_profile_window.set_xps_scale((2.0, 5.0), (12.0, 5.0))
        self.window.plot_xps_profile(source_display=a)
        z_profile, line = self.window.z_profile_window, self.window.line_profile_window
        line.scale_to_line_length(5.0, "µm")
        self.window.rename_experiment_item(a.item_id, "Fe_L3")
        for window in (
            z_profile, line, self.window.line_slice_window, self.window.xps_profile_window
        ):
            with self.subTest(type(window).__name__):
                self.assertEqual((window._stack_name, window._source_name), ("Fe_L3", "Fe_L3"))
                self.assertTrue(window.info_label.text().startswith("Fe_L3 · "))
        self.assertTrue(line.is_calibrated())  # the same dataset: its scale stays
        z_profile.btn_save_profile.click()
        saved = list(self.window.experiment.items())[-1]
        self.assertEqual(saved.name, "Fe_L3_zprof")
        self.assertEqual(get_analysis_metadata(saved)["source"]["name"], "Fe_L3")
        a.viewer.clear_area_selection()  # it cannot be plotted again
        self.window.rename_experiment_item(a.item_id, "Fe_L2")
        z_profile.btn_save_profile.click()
        self.assertEqual(list(self.window.experiment.items())[-1].name, "Fe_L2_zprof")
        self.window.rename_experiment_item(a.item_id, "Fe_L3")
        self.window.rename_experiment_item(b.item_id, "reference")  # another image
        self.assertEqual(line._stack_name, "Fe_L3")
        # A name with a number, from a move to a folder that holds it.
        a.viewer.set_rectangle_roi(QRectF(3.0, 3.0, 6.0, 6.0))
        folder = self.window.experiment.create_folder("other")
        self.window.experiment.add_stack(
            ImageStack(np.zeros((1, 20, 30)), name="Fe_L3"), parent_id=folder.folder_id
        )
        for move, name in (
            (lambda: self.window.move_experiment_item(a.item_id, folder.folder_id), "Fe_L3_0"),
            (self.window.undo_last_move, "Fe_L3"),
        ):
            move()
            self.assertEqual((z_profile._stack_name, z_profile._source_name), (name, name))
            self.assertEqual(line._source_name, name)

    def test_profile_of_an_interactive_xmcd_is_saved_without_a_message(self) -> None:
        # Its result was never in the experiment; it was "no longer present".
        sources = tuple(
            self.window.experiment.get(
                self.window.add_stack_to_experiment(ImageStack(np.full((1, 20, 30), value), name=name))
            )
            for name, value in (("plus", 3.0), ("minus", 1.0))
        )
        with patch.object(self.window, "_select_xmcd_sources", return_value=sources):
            self.window.open_interactive_xmcd()
        item_id, interactive = next(iter(self.window._interactive_xmcd_windows.items()))
        self.window._set_active_window(item_id, interactive)
        interactive.viewer.set_rectangle_roi(QRectF(5.0, 5.0, 10.0, 10.0))
        self.window.plot_z_profile()
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.window.z_profile_window.btn_save_profile.click()
        information.assert_not_called()
        saved = list(self.window.experiment.items())[-1]
        np.testing.assert_array_equal(saved.profile.values, 0.5)  # (3 - 1) / (3 + 1)

    def test_a_reopened_line_profile_keeps_its_scale_and_its_line(self) -> None:
        _rows, columns = np.indices((20, 40))
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.stack([1.0 * columns, 10.0 * columns]), name="S")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(5.0, 8.0), QPointF(30.0, 8.0))
        display.viewer.set_line_profile_defined(True)
        self.window.line_profile_width = 3
        self.window.plot_line_profile(source_display=display)
        self.window.line_profile_window.scale_to_line_length(5.0, "µm")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "line.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.line_profile_width = 1  # another session's
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        line = self.window.line_profile_window
        display = self.window.stack_display_windows[item_id]
        self.assertTrue(line.isVisible())
        np.testing.assert_allclose(
            display.viewer.get_line_profile_points(), ((5.0, 8.0), (30.0, 8.0))
        )
        display.set_frame(1)  # it stayed at layer 0, without a line and a scale
        np.testing.assert_allclose(line._y, 10.0 * np.arange(5.0, 31.0))
        self.assertEqual(line.profile_width(), 3)
        self.assertAlmostEqual(line.x_scale(), 5.0 / 25.0)
        self.assertEqual(
            line.plot_widget.getAxis("bottom").labelText, "calibrated distance (µm)"
        )
        line.btn_scale_line.click()  # on: Scale takes it away
        self.assertFalse(line.is_calibrated())

    def test_a_restored_plane_profile_has_its_line_and_its_own_width(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.arange(3.0)[:, None, None] * np.ones((3, 20, 30)), name="S")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(5.0, 8.0), QPointF(25.0, 8.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        plane.spin_profile_width.setValue(5)
        state = self.window._live_profile_layout_state()
        display.viewer.clear_line_profile_roi()
        display.set_line_width(1)
        self.window._restore_live_profile_layouts(state)
        np.testing.assert_allclose(
            display.viewer.get_line_profile_points(), ((5.0, 8.0), (25.0, 8.0))
        )
        self.assertEqual(display.viewer.line_profile_width_px, 5)
        self.assertEqual(plane.spin_profile_width.value(), 5)
        self.assertEqual(self.window.line_profile_width, 1)  # of a line profile opened next

    def test_presets_keep_what_the_window_shows_for_the_active_image(self) -> None:
        a, b = self._two_stacks_with_profiles()
        z_profile, line = self.window.z_profile_window, self.window.line_profile_window
        a.viewer.set_selection_geometry({"type": "circle", "bounds": [4.0, 4.0, 10.0, 10.0]})
        self.window.plot_z_profile(source_display=a)
        circle = a.viewer.selection_mask()
        self.assertEqual(int(circle.sum()), 81)  # 10 pixels across, centres inside
        z_profile.btn_save_parameters.click()  # A's line was kept for B
        line.btn_save_parameters.click()
        a.viewer.clear_area_selection()
        a.viewer.clear_line_profile_roi()
        z_profile.btn_restore_parameters.click()
        line.btn_restore_parameters.click()
        # On the active image, B, as the manual says, the circle as a circle.
        np.testing.assert_array_equal(b.viewer.selection_mask(), circle)
        self.assertEqual(b.viewer.active_selection_type(), "circle")
        np.testing.assert_allclose(b.viewer.get_line_profile_points(), ((2.0, 5.0), (12.0, 5.0)))
        self.assertFalse(a.viewer.has_area_selection() or a.viewer.has_line_profile_roi())
        np.testing.assert_allclose(z_profile._y, 100.0 + np.arange(11.0))
        np.testing.assert_allclose(line._y, 100.0)
        for geometry in (
            {"type": "point", "point": [7.0, 3.0]},
            {"type": "polygon", "points": [[2.2, 2.1], [12.4, 3.3], [6.1, 15.2]]},
            {"type": "rectangle", "bounds": [1.5, 2.5, 3.0, 4.0]},
        ):
            with self.subTest(geometry["type"]):
                a.viewer.set_selection_geometry(geometry)
                back = a.viewer.selection_geometry()
                self.assertEqual(back["type"], geometry["type"])
                for key in ("point", "points", "bounds"):
                    if key in geometry:
                        np.testing.assert_allclose(back[key], geometry[key])

    def test_line_comparison_takes_the_layer_of_the_profile(self) -> None:
        a, b = self._two_stacks_with_profiles()
        a.set_frame(6)
        line = self.window.line_profile_window
        np.testing.assert_allclose(line._y, 6.0)
        line.edit_compare_path.setText(self.window.experiment.item_path(b.item_id))
        line.chk_compare_profile.setChecked(True)  # B, in front, shows layer 0
        np.testing.assert_allclose(line._comparison_y, 106.0)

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

    def test_scales_of_z_and_plane_profiles_are_not_kept_for_another_stack(self) -> None:
        """Another stack with as many layers showed, and saved, its energies
        as the numbers set for the first."""
        displays = []
        for name, z_range, unit in (("frames", None, "index"), ("xas", (700.0, 720.0), "eV")):
            stack = ImageStack(np.ones((5, 8, 12)), name=name).with_linear_axis_ranges(
                z_range=z_range, axis_units={"z": unit}
            )
            item_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.viewer._set_line_roi_points(QPointF(1.0, 3.0), QPointF(9.0, 3.0))
            display.viewer.set_line_profile_defined(True)
            display.show_roi(True)
            displays.append(display)

        frames, xas = displays
        self.window.plot_z_profile(source_display=frames)
        self.window.plot_line_slice(source_display=frames)
        z_profile, plane = self.window.z_profile_window, self.window.line_slice_window
        z_profile.set_z_display_scale(start=0.0, step=0.5)
        z_profile._scale_kind, z_profile._x_scale = "real", 2.0  # Measure's
        plane._measurement_scale = 3.0
        frames.viewer.set_roi(2.0, 2.0, 3.0, 3.0)  # the area moved
        self.window.plot_z_profile(source_display=frames)
        self.window.plot_line_slice(source_display=frames)
        np.testing.assert_allclose(z_profile._x, [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual((z_profile.x_scale(), plane._measurement_scale), (2.0, 3.0))
        self.window.plot_z_profile(source_display=xas)
        self.window.plot_line_slice(source_display=xas)
        np.testing.assert_allclose(z_profile._x, [700.0, 705.0, 710.0, 715.0, 720.0])
        self.assertIsNone(z_profile.z_display_scale_state())
        self.assertEqual((z_profile.x_scale(), plane._measurement_scale), (1.0, 1.0))

    def test_the_layer_mark_stands_in_its_place_on_a_log_axis(self) -> None:
        stack = ImageStack(np.ones((100, 8, 9)), name="times").with_linear_axis_ranges(
            z_range=(0.0, 99.0), axis_units={"z": "s"}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show_roi(True)
        self.window.plot_z_profile()
        z_profile = self.window.z_profile_window
        display.set_frame(50)
        mark = z_profile.current_index_line
        self.assertEqual(mark.value(), 50.0)
        plot = z_profile.plot_widget.getPlotItem()
        plot.setLogMode(x=True, y=False)  # the mark stayed at 10^50 s
        self.assertTrue(self._wait_until(lambda: abs(mark.value() - np.log10(50.0)) < 1e-9))
        z_profile.autoscale()
        np.testing.assert_allclose(plot.vb.viewRange()[0], (0.0, np.log10(99.0)))
        mark.setValue(np.log10(20.2))  # dragged there
        mark.sigDragged.emit(mark)
        self.assertEqual(display.current_index, 20)
        display.set_frame(0)  # 0 s has no place on a log axis
        self.assertFalse(mark.isVisible())
        plot.setLogMode(x=False, y=False)
        self.assertTrue(self._wait_until(mark.isVisible))
        self.assertEqual(mark.value(), 0.0)

    def test_the_panel_removes_the_curve_it_names(self) -> None:
        # The comparison counted as the first added curve, and a curve taken
        # off with the Curves menu stayed in the panel's list.
        x = np.linspace(0.0, 2.0, 3)
        ids = [
            self.window.experiment.add_profile(
                xr.DataArray(np.full(3, float(number)), dims=("z",), coords={"z": x}),
                name=name, kind="z profile",
            ).item_id
            for number, name in enumerate(("s1", "s2", "s3"), start=1)
        ]
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((3, 8, 9)), name="S"))
        self.window.display_experiment_item(item_id)
        self.window.stack_display_windows[item_id].show_roi(True)
        self.window.plot_z_profile()
        z_profile = self.window.z_profile_window
        panel = self.window.one_d_operations.operations_bar

        def listed() -> list[str]:
            return [panel.extra_profiles.itemText(i) for i in range(panel.extra_profiles.count())]

        def on_graph() -> list[str]:
            return [entry["name"] for entry in z_profile._dropped_profiles]

        self.window._add_dropped_profiles(z_profile, ids)
        z_profile.edit_compare_path.setText(self.window.experiment.item_path(item_id))
        z_profile.chk_compare_profile.setChecked(True)
        self.window._refresh_1d_operations_target(z_profile)
        self.assertGreater(z_profile._comparison_y.size, 0)
        self.assertEqual(listed(), ["s1", "s2", "s3"])
        z_profile.remove_dropped_profile(0)  # Curves > s1 > Remove
        self.assertEqual(listed(), ["s2", "s3"])
        panel.extra_profiles.setCurrentIndex(1)
        panel.btn_remove_profile.click()
        self.assertEqual(on_graph(), ["s2"])
        self.assertEqual(listed(), ["s2"])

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
                "system_path": "/source/run",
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

    def test_a_scaled_line_profile_keeps_its_unit_when_saved(self) -> None:
        # A line of 8 pixels that Scale makes 2 µm long.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.arange(120.0).reshape(1, 10, 12), name="source")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        live = self.window.line_profile_window
        self.window.save_line_profile()
        live.scale_to_line_length(2.0, "µm")
        self.window.save_line_profile()
        plain, scaled = (
            item for item in self.window.experiment.items() if item.kind == "line profile"
        )
        viewer = self.window.display_saved_profile(scaled)
        self.assertEqual(
            viewer.plot_widget.getAxis("bottom").labelText, "calibrated distance (µm)"
        )
        np.testing.assert_allclose(viewer._x, np.arange(9) / 4.0)
        # Both lie on the line's curve, whose axis is scaled by 0.25: the one
        # in µm, and the one in pixels.
        self.window._add_dropped_profiles(live, [scaled.item_id, plain.item_id])
        self.assertAlmostEqual(live.plot_widget.getAxis("bottom").scale, 0.25)
        for entry in live._dropped_profiles:
            np.testing.assert_allclose(entry["x"], live._x)
        # An operation in Show saved profiles keeps µm as well.
        result = self.window._save_overview_profile_operation(
            "line_profile", scaled.item_id, viewer._x, 2.0 * viewer._y, "twice", {}, display=False
        )
        axis = result.profile.coords["distance"]
        self.assertEqual(axis.attrs["units"], "µm")
        self.assertEqual(
            get_analysis_metadata(result)["result"]["x_label"], "calibrated distance (µm)"
        )

    def test_the_tools_of_a_scaled_line_profile_work_on_the_distances_shown(self) -> None:
        # Save gave 0 to 2 µm, but Normalize, Smoothing and Peak fitting 0 to 8 px.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(1.0 + np.arange(120.0).reshape(1, 10, 12), name="source")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        live = self.window.line_profile_window
        for scale, unit, label in ((1.0, "px", "distance (px)"), (0.25, "µm", "calibrated distance (µm)")):
            if scale != 1.0:
                live.scale_to_line_length(8.0 * scale, unit)
            shown = np.arange(9) * scale
            for bar in (live.operations_bar, self.window.one_d_operations.operations_bar):
                for work in (
                    lambda: bar._apply_whole_line_mean("normalize"),
                    lambda: bar.apply_smoothing({"algorithm": "gaussian", "sigma": 1.0}),
                    # (The region is marked on the graph, at the points 2 to 4.)
                    lambda: bar.normalize_in_range("max", 2.0, 4.0),
                    lambda: bar.offset_to_zero_in_range(2.0, 4.0),
                ):
                    before = {item.item_id for item in self.window.experiment.items()}
                    self.window._set_1d_operations_target(live)  # (else the result shown last)
                    work()
                    (saved,) = (i for i in self.window.experiment.items() if i.item_id not in before)
                    axis = saved.profile.coords["distance"]
                    np.testing.assert_allclose(axis.values, shown)
                    self.assertEqual(axis.attrs["units"], unit)
                    metadata = get_analysis_metadata(saved)
                    self.assertEqual(metadata["result"]["x_label"], label)
                    region = metadata["parameters"]["profile_operation"].get("region")
                    if region is not None:
                        np.testing.assert_allclose(region, (2.0 * scale, 4.0 * scale))
                        reference = np.max if saved.name.startswith("source_norm") else np.mean
                        expected = reference(live._y[2:5])
                        self.assertAlmostEqual(
                            metadata["parameters"]["profile_operation"]["reference_value"], expected
                        )
            for open_tool, windows in (
                (self.window.open_peak_fit, self.window.peak_fit_windows),
                (self.window.open_profile_baseline_subtraction, self.window.profile_baseline_windows),
                (self.window.open_xps_background_subtraction, self.window.xps_background_windows),
            ):
                open_tool(live, "line")
                tool = windows[-1]
                np.testing.assert_allclose(tool._x, shown)
                self.assertEqual(tool._x_label, label)
                # Saved later, its result is of the scale it was opened with.
                before = {item.item_id for item in self.window.experiment.items()}
                live.reset_scale()
                if tool in self.window.peak_fit_windows:
                    tool.result_ready.emit([(tool._x, tool._y, "fit", {})])
                else:
                    tool.result_ready.emit(tool._x, tool._y, "corrected", {})
                if scale != 1.0:
                    live.scale_to_line_length(8.0 * scale, unit)
                (saved,) = (i for i in self.window.experiment.items() if i.item_id not in before)
                axis = saved.profile.coords["distance"]
                np.testing.assert_allclose(axis.values, shown)
                self.assertEqual(axis.attrs["units"], unit)
                dispose(tool)

    def test_compare_says_that_the_other_image_has_no_values_there(self) -> None:
        # The curve was missing, or not a number, without a word.
        large, small = (
            self.window.add_stack_to_experiment(ImageStack(np.ones((3, *shape)), name=name))
            for name, shape in (("large", (30, 40)), ("small", (10, 12)))
        )
        self.window.display_experiment_item(large)
        display = self.window.stack_display_windows[large]
        display.viewer._set_line_roi_points(QPointF(20.0, 20.0), QPointF(30.0, 25.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.set_rectangle_roi(QRectF(20.0, 15.0, 8.0, 8.0))
        self.window.plot_line_profile(source_display=display)
        self.window.plot_z_profile()
        for profile in (self.window.line_profile_window, self.window.z_profile_window):
            for name, said in (("small", "Compare: no curve of small: it has no values there."), ("large", "")):
                self.window.notify("")
                profile.chk_compare_profile.setChecked(True)
                profile.edit_compare_path.setText(self.window.experiment.item_path({"small": small, "large": large}[name]))
                profile.edit_compare_path.editingFinished.emit()
                self.assertEqual(self.window.statusBar().currentMessage(), said)

    def test_saved_profiles_with_other_x_labels_get_graphs_of_their_own(self) -> None:
        # All were drawn on one axis, which had the label of the last one.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.arange(360.0).reshape(3, 10, 12), name="source")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.window.save_line_profile()
        self.window.line_profile_window.scale_to_line_length(2.0, "µm")
        self.window.save_line_profile()
        self.window.save_line_profile()
        display.show_roi(True)
        self.window.plot_z_profile()
        self.window.save_z_profile()
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        self.assertEqual(
            [overview.tabs.tabText(index) for index in range(overview.tabs.count())],
            [
                "Line profiles: distance (px)",
                "Line profiles: calibrated distance (µm)",
                "Z profiles",
            ],
        )
        shown = []
        for index in range(overview.tabs.count()):
            overview.tabs.setCurrentIndex(index)
            x, _y, others = overview._operation_profile_data()
            payload = overview.operation_result_payload(x, x, "copy", {})
            shown.append((
                overview.plot_widget.getAxis("bottom").labelText,
                float(x[-1]), len(others), payload[0],
                self.window._profile_target_type(overview),
                self.window._profile_target_axis_labels(overview)[0],
            ))
        self.assertEqual(shown, [
            ("distance (px)", 8.0, 0, "line_profile", "line", "distance (px)"),
            ("calibrated distance (µm)", 2.0, 1, "line_profile", "line", "calibrated distance (µm)"),
            ("z (index)", 2.0, 0, "z_profile", "z", "z (index)"),
        ])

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

    def test_a_curve_divided_by_its_own_number_has_no_unit(self) -> None:
        # Mean = 1 of a spectrum in A was saved, and shown, in A (2026-12-13).
        wave = xr.DataArray(
            np.array([1.0, 3.0, 2.0, 4.0]) * 1e-10, dims=("energy",),
            coords={"energy": np.arange(4.0)}, attrs={"long_name": "TEY", "units": "A"}, name="TEY",
        )
        item = self.window.experiment.add_profile(wave, name="tey", kind="spectrum")
        self.window.display_experiment_item(item.item_id)
        self.window._set_1d_operations_target(self.window.saved_profile_windows[item.item_id])
        bar = self.window.one_d_operations.operations_bar
        for button, units, label in (
            (bar.btn_normalize_average, None, "Signal"), (bar.btn_zero_average, "A", "Signal (A)"),
        ):
            result, = self._saved_by(button.click)
            with self.subTest(result=result.name):
                self.assertEqual(result.profile.attrs.get("units"), units)
                self.assertEqual(result.profile.attrs["long_name"], "TEY")
                viewer = self.window.saved_profile_windows[result.item_id]
                self.assertEqual(viewer.plot_widget.getPlotItem().getAxis("left").labelText, label)
                viewer.close()
            self.window._set_1d_operations_target(self.window.saved_profile_windows[item.item_id])

    def _saved_by(self, run) -> list:
        """The datasets ``run`` saves."""
        before = {item.item_id for item in self.window.experiment.items()}
        run()
        self.app.processEvents()
        return [item for item in self.window.experiment.items() if item.item_id not in before]

    def test_tools_save_under_the_area_and_image_they_were_opened_on(self) -> None:
        # Peak fitting, Baseline and Background stay open while the live
        # profile goes on: what they saved then was named after, and marked
        # on, the area and image the profile had come to (2026-12-13).
        energies = np.linspace(80.0, 92.0, 25)
        ids = []
        for name in ("first", "second"):
            peak = 100.0 + 900.0 * np.exp(-(((energies - 84.0) / 0.8) ** 2))
            stack = ImageStack(np.broadcast_to(peak[:, None, None], (25, 6, 9)).copy(), name=name)
            stack.data_array.coords["z"] = xr.DataArray(
                energies, dims=("z",), attrs={"long_name": "Binding energy", "units": "eV"}
            )
            ids.append(self.window.add_stack_to_experiment(ImageStack.from_xarray(stack.data_array, name=name)))

        def profile(item_id, *roi):
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            self.window._set_active_window(item_id, display)
            display.show_roi(True)
            display.viewer.set_roi(*roi)
            self.window.plot_z_profile()
            return self.window.z_profile_window

        live = profile(ids[0], 0.0, 1.0, 1.0, 2.0)
        self.window.open_peak_fit(live, "z")
        self.window.open_profile_baseline_subtraction(live, "z")
        self.window.open_xps_background_subtraction(live, "z")
        fit = self.window.peak_fit_windows[-1]
        fit.set_background("constant")
        fit.add_component("gaussian")
        fit.run_fit()
        tools = (
            fit.save_fit,
            self.window.profile_baseline_windows[-1]._emit_subtracted,
            self.window.xps_background_windows[-1]._emit_subtracted,
        )
        for moved_on in ((ids[0], 6.0, 2.0, 1.0, 1.0), (ids[1], 3.0, 1.0, 2.0, 2.0)):
            profile(*moved_on)
            for save in tools:
                for item in self._saved_by(save):
                    with self.subTest(profile_now=moved_on, saved=item.name):
                        metadata = get_analysis_metadata(item)
                        self.assertTrue(item.name.startswith("first_"))
                        self.assertEqual(metadata["source"]["item_id"], ids[0])
                        self.assertEqual(tuple(metadata["geometry"]["physical"]), (0.0, 1.0, 1.0, 2.0))

    def test_a_tool_of_the_overview_saves_under_the_profile_it_was_opened_on(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.arange(8.0 * 6 * 9).reshape(8, 6, 9), name="source")
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        saved = []
        for x in (0.0, 5.0):
            display.viewer.set_roi(x, 1.0, 2.0, 2.0)
            self.window.plot_z_profile()
            saved += self._saved_by(self.window.save_z_profile)
        self.window.show_saved_profiles_overview(source_id)
        overview = self.window.saved_profile_overview_windows[source_id]
        self.assertEqual(overview._ordered_operation_items("z_profile")[0].item_id, saved[0].item_id)
        self.window.open_profile_baseline_subtraction(overview, "overview")
        overview.operation_selectors["z_profile"].setCurrentIndex(1)  # another curve is w1 now
        result, = self._saved_by(self.window.profile_baseline_windows[-1]._emit_subtracted)
        parameters = get_analysis_metadata(result)["parameters"]
        self.assertEqual(parameters["operation_source_profile"]["item_id"], saved[0].item_id)
        self.assertEqual(
            [entry["item_id"] for entry in parameters["profile_operation"]["input_profiles"]],
            [item.item_id for item in saved],
        )
        self.assertTrue(result.name.startswith(f"{saved[0].name}_baseline_subtracted"))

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
            "/source/scan.dat",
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

    def test_saved_sums_and_means_get_graphs_of_their_own(self) -> None:
        # One graph said "Mean value" beside a sum of thousands.
        values = np.random.default_rng(2).random((5, 12, 14)) + 1.0
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="Co"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show_roi(True)
        display.viewer.set_roi(2, 3, 5, 4)
        statistic = self.window.processing.cmb_zprofile_stat
        for mode in ("sum", "mean", "mean"):
            statistic.setCurrentIndex(statistic.findData(mode))
            self.window.plot_z_profile()
            self.window.save_z_profile()
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]
        shown = {
            plot.getAxis("left").labelText: [len(overview.curve_items[key]), overview.curve_types[key]]
            for key, plot in overview.curve_plots.items()
        }
        self.assertEqual(shown, {"Summed ROI intensity": [1, "z_profile"], "Mean value": [2, "z_profile"]})
        self.assertIn("Z profiles: Mean value", [overview.tabs.tabText(i) for i in range(overview.tabs.count())])

    def test_reverse_keeps_a_scale_set_by_hand(self) -> None:
        # On axes of unlike units it was gone: one end was moved after the
        # other, and the line of no length in between has another distance.
        for units in ({"x": "1/Å", "y": "eV"}, {"x": "µm", "y": "µm"}):
            values = np.arange(20.0 * 30.0).reshape(1, 20, 30)
            item_id = self.window.add_stack_to_experiment(
                ImageStack(values, name="Fe").with_linear_axis_ranges(
                    x_range=(0.0, 2.9), y_range=(0.0, 1.9), axis_units=units
                )
            )
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.viewer._set_line_roi_points(QPointF(0.4, 0.3), QPointF(2.5, 1.6))
            display.viewer.set_line_profile_defined(True)
            self.window.plot_line_profile(source_display=display)
            window = self.window.line_profile_window
            window.btn_measure.setChecked(True)
            window.calibrate_distance(5, "nm")
            scale, before = window.x_scale(), window._y.copy()
            self.assertNotEqual(scale, 1.0)
            window.btn_reverse_line.click()
            np.testing.assert_allclose(window._y, before[::-1])
            self.assertEqual(window.x_scale(), scale)
            self.assertIn("(nm)", window.plot_widget.getAxis("bottom").labelText)
            window.reset_scale()

    def test_the_plane_s_measure_inverts_distances_in_metres(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 60)), name="stm").with_linear_axis_ranges(
                x_range=(0.0, 5.9e-8), axis_units={"x": "m"}
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1e-8, 3.0), QPointF(5e-8, 3.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        plane.activated.emit()
        self.window.processing.chk_reciprocal_measurement.setChecked(True)
        self.window.start_active_measurement("distance")
        for target, x in zip(plane._distance_measurement.targets, (1.0e-8, 1.5e-8)):
            target.setPos(x, 0.0)
        plane.refresh_distance_measurement()
        report = display.measurement_report.lbl_values.text()
        self.assertIn("R distance = 2e+08\n", report)  # 1 / 5 nm: it said inf
        self.assertIn("R horizontal = 2e+08\n", report)
        self.assertIn("R vertical = ∞", report)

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
        # Along µm and eV at once, a distance has no unit (it was µm).
        plane_item.stack.data_array.coords["x"].attrs["units"] = "µm"
        self.assertEqual(plane_item.stack.distance_label(), "distance")
        self.assertEqual(self.window._distance_axis_attrs(plane_item)["units"], "")
        # A slanted line's length there is in pixels.
        self.assertEqual(
            self.window._distance_axis_attrs(plane_item, (0.0, 0.0), (1.0, 1.0))["units"], "px"
        )
        plane_item.stack.data_array.coords["y"].attrs["units"] = "µm"
        self.assertEqual(plane_item.stack.distance_label(), "distance (µm)")

        # The image's layers are no matter of a line across all of them.
        self.window._set_active_window(item_id, display)
        display.slider.setValue(2)
        np.testing.assert_allclose(profile_window._y, expected.profile)

    @staticmethod
    def _painted(item, energies, scale=None) -> np.ndarray:
        """How light an image item paints each of ``energies`` at x = 2."""
        canvas = QImage(1, energies.size, QImage.Format.Format_RGB32)
        canvas.fill(0)
        painter = QPainter(canvas)
        step = energies[1] - energies[0]
        painter.setTransform(
            item.transform()
            * QTransform(1.0, 0.0, 0.0, 1.0 / step, -1.5, 0.5 - energies[0] / step)
        )
        item.set_export_pixel_scale(scale)  # 3: as into a PDF or SVG file
        item.paint(painter)
        item.set_export_pixel_scale(None)
        painter.end()
        return np.array([canvas.pixelColor(0, row).lightness() for row in range(energies.size)])

    def test_uneven_energies_show_at_their_places(self) -> None:
        # Only the layer at 702 eV is bright; its cell reaches halfway to its
        # neighbours, from 701.9 to 702.5 eV. The plane profile showed its
        # rows evenly: that one around 700.8 eV.
        energies = np.array([700.0, 700.2, 700.4, 700.6, 701.8, 702.0, 703.0, 704.0])
        data = np.where(energies == 702.0, 9.0, 1.0)[:, None, None] * np.ones((8, 6, 8))
        array = xr.DataArray(
            data,
            dims=("z", "y", "x"),
            coords={"z": ("z", energies, {"units": "eV"}), "y": np.arange(6.0), "x": np.arange(8.0)},
        )
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="xas"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer._set_line_roi_points(QPointF(1.0, 2.0), QPointF(5.0, 2.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane_window = self.window.line_slice_window
        self.window.save_plane_profile()
        saved = next(item for item in self.window.experiment.items() if item.kind == "plane profile")
        self.window.display_experiment_item(saved.item_id)
        saved_display = self.window.stack_display_windows[saved.item_id]
        self.window.show_saved_profiles_overview(item_id)
        overview = self.window.saved_profile_overview_windows[item_id]

        shown = np.arange(700.005, 703.995, 0.01)
        bright = (shown > 701.9) & (shown < 702.5)
        border = np.minimum(np.abs(shown - 701.9), np.abs(shown - 702.5)) < 0.03
        for name, item in (
            ("plane profile", plane_window.image_item),
            ("saved, in an image window", saved_display.viewer.image_item),
            ("overview", overview.plane_image),
        ):
            for scale in (None, 3):
                with self.subTest(name, scale=scale):
                    light = self._painted(item, shown, scale) > 127
                    np.testing.assert_array_equal(light[~border], bright[~border])

        # A line across the energies of the plane profile: 702 eV is 2 eV on.
        plane_window._set_line_roi_points(QPointF(2.0, 700.0), QPointF(2.0, 704.0))
        plane_window.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane_window)
        profile = self.window.line_profile_window
        np.testing.assert_allclose(profile._y, np.interp(profile._x, energies - 700.0, data[:, 0, 0]))
        self.assertAlmostEqual(profile._x[np.argmax(profile._y)], 2.0)

        # An emptied window paints nothing, and an image of another shape is
        # painted as it is until it has its own axes (both were an error).
        plane_window.clear_profile()
        self.assertFalse(self._painted(plane_window.image_item, shown).any())
        plane_window.image_item.setImage(np.ones((3, 4)), levels=(0.0, 1.0))
        self.assertTrue(self._painted(plane_window.image_item, shown).any())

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
            with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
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
