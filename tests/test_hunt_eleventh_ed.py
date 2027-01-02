"""Eleventh search for faults: what ends up in figures and exported files."""

from __future__ import annotations

import base64
import errno
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QImage
from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from pyathina import figure_export, saved_graphs
from pyathina.analysis import get_analysis_metadata
from pyathina.experiment import Experiment
from pyathina.export_dialogs import save_csv
from pyathina.figure_clipboard import render_view
from pyathina.figure_export import FigureSettings, laid_out
from pyathina.io import load_stack_from_tiff
from pyathina.models import ImageStack
from pyathina.profile_style import ProfileCurveStyle, apply_profile_curve_style
from pyathina.text_export import export_profile_item_txt
from pyathina.theme import apply_appearance, tokens
from pyathina.tiff_export import export_image_item_tiff
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_figure_export import rgb

SVG = "{http://www.w3.org/2000/svg}"


class FigureCase(MainWindowTestCase):
    """An image window, and figures of it in a folder of the test's own."""

    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def image(self, shape=(60, 60), step=0.1):
        """A window of an image from 0 with pixels of ``step`` µm."""
        stack = ImageStack(np.zeros((1, *shape)), name="image").with_linear_axis_ranges(
            x_range=(0.0, step * (shape[1] - 1)), y_range=(0.0, step * (shape[0] - 1))
        )
        for axis in ("x", "y"):
            stack.data_array.coords[axis].attrs["units"] = "µm"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        return self.window.stack_display_windows[item_id]

    def figure(self, display, name: str, **settings):
        path, layout = display.write_figure(
            self.folder / name,
            FigureSettings(
                format={".png": "PNG", ".svg": "SVG"}[Path(name).suffix],
                **{"width_pt": 226.8, "dpi": 72.0, "font_pt": 8.0, **settings},
            ),
        )
        return path, layout


class SvgClippingTests(FigureCase):
    def test_a_close_up_as_svg_keeps_the_drawing_in_the_plot(self) -> None:
        """Qt writes SVG without clipping: a shape larger than the close-up
        covered the axes and the page. What is in the plot area is in a group
        clipped to it, the axes are not."""
        display = self.image()
        layer = display.viewer.drawing_layer
        layer.add_record({"kind": "rectangle", "pin": "image", "points": [[1.0, 1.0], [5.5, 5.5]]})
        layer.add_record({"kind": "text", "pin": "image", "points": [[3.6, 3.4]], "text": "domainA"})
        display.viewer.plot.vb.setRange(xRange=(2.0, 4.0), yRange=(2.0, 4.0), padding=0.0)
        path, layout = self.figure(display, "close-up.svg")
        root = ElementTree.parse(path).getroot()
        self.assertEqual((root.get("version"), root.get("baseProfile")), ("1.1", None))
        (area,) = root.findall(f".//{SVG}clipPath/{SVG}rect")
        plot = layout.plot.translated(-layout.source.topLeft())
        for name, wanted in (
            ("x", plot.x()), ("y", plot.y()), ("width", plot.width()), ("height", plot.height()),
        ):
            self.assertAlmostEqual(float(area.get(name)), wanted, places=2)
        (clipped,) = [group for group in root.iter(f"{SVG}g") if group.get("clip-path")]
        inside = [text.text for text in clipped.iter(f"{SVG}text")]
        everywhere = [text.text for text in root.iter(f"{SVG}text")]
        self.assertEqual(inside, ["domainA"])  # and none of athina's own words
        self.assertIn("3.0", set(everywhere) - set(inside))  # the axes' numbers


class SvgFontTests(FigureCase):
    def test_text_has_a_font_in_every_program(self) -> None:
        """".AppleSystemUIFont", the Mac's, is no name in CSS without quotes
        and no font elsewhere: browsers wrote the axis numbers in Times."""
        before = self.app.font()
        self.addCleanup(self.app.setFont, before)
        self.app.setFont(QFont(".AppleSystemUIFont", 13))
        path, _layout = self.figure(self.image(), "font.svg")
        root = ElementTree.parse(path).getroot()
        texts = list(root.iter(f"{SVG}text"))
        self.assertGreater(len(texts), 5)
        for text in texts:
            first, *others = text.get("font-family").split(", ")
            self.assertEqual(first, "'.AppleSystemUIFont'")
            self.assertEqual((others[0], others[-1]), ("'Helvetica Neue'", "sans-serif"))


class SvgLineTests(FigureCase):
    def test_lines_in_a_plot_are_ordinary_lines_of_their_width(self) -> None:
        """Qt marks a line of a fixed width "non-scaling-stroke", which macOS's
        SVG reader passes over: a line 2 pixels wide was 2 µm wide, and the
        arrows of an arrow map covered the plot."""
        display = self.image()
        for y, style in ((2.0, Qt.PenStyle.SolidLine), (4.0, Qt.PenStyle.DashLine)):
            pen = pg.mkPen("#ff0000", width=2.0, style=style)
            display.viewer.plot.addItem(pg.PlotCurveItem([0.0, 5.9], [y, y], pen=pen))
        path, _layout = self.figure(display, "lines.svg")
        root = ElementTree.parse(path).getroot()
        lines = [
            group for group in root.iter(f"{SVG}g")
            if group.get("stroke") == "#ff0000" and len(group)
        ]
        self.assertEqual({bool(group.get("stroke-dasharray")) for group in lines}, {True, False})
        for group in lines:
            self.assertEqual({part.get("vector-effect") for part in group}, {"none"})
            scale = float(re.match(r"matrix\(([^,]*),", group.get("transform")).group(1))
            self.assertGreater(scale, 10.0)  # points for a µm
            self.assertAlmostEqual(float(group.get("stroke-width")) * scale, 2.0, places=3)
            for dash in filter(None, (group.get("stroke-dasharray") or "").split(",")):
                # Qt's dashes: 4 widths long, 2 apart.
                self.assertIn(round(float(dash) * scale, 3), (8.0, 4.0))

    def test_lines_in_a_stretched_plot_lie_at_their_place_on_the_page(self) -> None:
        """There no one scale makes a line as wide along x as along y: the
        histogram's outline was a broad band."""
        display = self.image()
        pen = pg.mkPen("#ff0000", width=2.0)
        display.viewer.plot.addItem(pg.PlotCurveItem([0.0, 5.9], [2.0, 4.0], pen=pen))
        path, _layout = self.figure(display, "wide.svg", height_pt=100.0, square_pixels=False)
        groups = list(ElementTree.parse(path).getroot().iter(f"{SVG}g"))
        (group,) = [each for each in groups if each.get("stroke") == "#ff0000" and len(each)]
        self.assertEqual(group.get("transform"), "matrix(1,0,0,1,0,0)")
        self.assertEqual(float(group.get("stroke-width")), 2.0)
        (line,) = group
        points = re.findall(r"([-\d.e]+),([-\d.e]+)", line.get("d") or line.get("points"))
        # Where the image lies on the page: from -0.05 to 5.95 µm.
        (around,) = [each for each in groups if each.find(f"{SVG}image") is not None and not each.get("clip-path")]
        a, _b, _c, d, e, f = map(float, re.findall(r"[-\d.e]+", around.get("transform")[6:]))
        x, y, width, height = (float(around[0].get(key)) for key in ("x", "y", "width", "height"))
        self.assertGreater(abs(a), 2.0 * abs(d))  # stretched along x
        wanted = [
            (a * (x + (data_x + 0.05) / 6.0 * width) + e, d * (y + (data_y + 0.05) / 6.0 * height) + f)
            for data_x, data_y in ((0.0, 2.0), (5.9, 4.0))
        ]
        found = np.array([points[0], points[-1]], dtype=float)
        np.testing.assert_allclose(found, wanted, atol=0.05)


def red(image: QImage) -> np.ndarray:
    """How red each pixel is, 0 to 1 (a pixel half covered: 0.5)."""
    pixels = rgb(image)
    return np.clip((pixels[..., 0] - pixels[..., 1]) / 255.0, 0.0, 1.0)


class EmbeddedPictureTests(FigureCase):
    """The image in a PDF or SVG figure: its pixels enlarged to at least the
    resolution chosen, for viewers that smooth pictures."""

    def picture(self, path: Path) -> QImage:
        (image,) = ElementTree.parse(path).getroot().iter(f"{SVG}image")
        (data,) = (value for key, value in image.attrib.items() if key.endswith("href"))
        return QImage.fromData(base64.b64decode(data.partition("base64,")[2]))

    def test_a_map_of_few_rows_has_the_resolution_along_both_axes(self) -> None:
        display = self.image(shape=(6, 300))
        path, layout = self.figure(
            display, "map.svg", height_pt=170.0, square_pixels=False, dpi=300.0
        )
        picture = self.picture(path)
        inches = layout.plot.height() / layout.screen_dpi
        self.assertGreater(inches, 1.0)
        # It had 6 rows: some 3 dpi, each smeared over the next.
        self.assertGreaterEqual(picture.height() / inches, 299.0)
        self.assertEqual((picture.width() % 300, picture.height() % 6), (0, 0))

    def test_an_uneven_axis_keeps_the_picture_below_its_limit(self) -> None:
        display = self.image(shape=(50, 50))
        array = display.stack.data_array.assign_coords(x=("x", np.linspace(0.0, 3.0, 50) ** 2))
        display.set_stack(ImageStack.from_xarray(array, name="image"))
        with patch.object(figure_export, "MAX_EMBEDDED_PIXELS", 1_000_000):
            path, _layout = self.figure(display, "uneven.svg", dpi=1200.0)
        picture = self.picture(path)
        self.assertGreater(picture.width(), 2000)  # several points a pixel of uneven width
        self.assertLessEqual(picture.width() * picture.height(), 1_100_000)


class LineWidthTests(FigureCase):
    """Lines grow with the resolution, as text does: pyqtgraph's are drawn so
    many pixels of the picture wide."""

    def test_a_line_in_a_figure_is_as_wide_at_any_resolution(self) -> None:
        display = self.image()
        line = pg.PlotCurveItem([0.0, 5.9], [3.0, 3.0], pen=pg.mkPen("#ff0000", width=2.0))
        display.viewer.plot.addItem(line)
        for dpi in (150.0, 600.0):
            path, layout = self.figure(display, "line.png", dpi=dpi)
            image = QImage(str(path))
            across = red(image)[:, int(layout.plot.center().x() * image.width() / layout.width)]
            # 2 pixels of the window's, so many of the picture's.
            wide = across.sum() * layout.width / image.width()
            self.assertAlmostEqual(wide, 2.0, delta=0.15, msg=f"{dpi:g} dpi")

    def test_a_copied_graph_has_the_lines_of_the_window(self) -> None:
        view = pg.PlotWidget(background="w")
        self.addCleanup(dispose, view)
        view.resize(400, 300)
        view.plot([0.0, 1.0], [1.0, 1.0], pen=pg.mkPen("#ff0000", width=3.0))
        axis = view.getAxis("left")
        axis.setPen(pg.mkPen("#ff0000"))
        axis.setTicks([[]])
        view.show()
        self.app.processEvents()
        on_screen = view.devicePixelRatioF()
        copy = render_view(view, scale=4.0 * on_screen)  # 4 pixels for each of the screen's
        columns = red(copy)
        self.assertAlmostEqual(columns[:, copy.width() // 2].sum(), 12.0, delta=1.0)
        row = columns[copy.height() // 4]
        self.assertAlmostEqual(row.sum(), 4.0, delta=0.5)  # the axis line, 1 pixel wide
        # The graph itself has its own lines again.
        self.assertTrue(axis.pen().isCosmetic())

    def test_the_grid_lines_of_a_copied_graph_are_all_alike(self) -> None:
        """2.7 pixels of the picture for one of the screen's: not 2 for some
        lines and 3 for the others."""
        view = pg.PlotWidget(background="w")
        self.addCleanup(dispose, view)
        view.resize(600, 200)
        view.showGrid(x=True, y=False, alpha=1.0)
        view.plot([0.0, 10.0], [0.0, 10.0], pen=None)
        view.show()
        self.app.processEvents()
        on_screen = view.devicePixelRatioF()
        copy = render_view(view, scale=2.7 * on_screen)
        area = view.getPlotItem().vb.sceneBoundingRect()
        scale = 2.7 * on_screen
        row = rgb(copy).sum(axis=2)[int(area.center().y() * scale)]
        dark = row[int(area.left() * scale) + 8 : int(area.right() * scale) - 8] < 700
        edges = np.flatnonzero(np.diff(np.concatenate(([0], dark.astype(int), [0]))))
        widths = edges[1::2] - edges[::2]
        self.assertGreater(widths.size, 5)
        # (Two lines may touch, and one be cut where the count begins.)
        self.assertGreaterEqual(np.mean(widths == 3), 0.8)


    def test_a_copied_image_has_the_lines_of_the_window(self) -> None:
        """⌘C in an image window: an arrow map's arrows came out thin."""
        display = self.image()
        line = pg.PlotCurveItem([0.0, 5.9], [3.0, 3.0], pen=pg.mkPen("#ff0000", width=2.0))
        display.viewer.plot.addItem(line)
        self.app.processEvents()
        on_screen = display.viewer.devicePixelRatioF()
        copy = display._render_displayed_image(int(4 * on_screen * display.viewer.width()))
        across = red(copy)[:, copy.width() // 2].sum()
        self.assertAlmostEqual(across, 8.0, delta=1.0)  # 4 pixels for each of the screen's


class HistogramAxisTests(FigureCase):
    def test_the_histogram_has_the_text_size_and_the_axis_lines_of_the_figure(self) -> None:
        """Text size is of "the axis labels and numbers": the histogram's kept
        those of the window, and its axis was a hairline."""
        display = self.image()
        display.btn_hist.setChecked(True)
        self.app.processEvents()
        axis = display.viewer.hist.axis
        before = (axis.style["tickFont"], axis.pen().isCosmetic(), axis.width(), axis.label.isVisible())
        settings = FigureSettings(width_pt=400.0, dpi=300.0, font_pt=14.0, histogram=True)
        with display.exporting_figure(), laid_out(display.viewer, settings):
            self.assertEqual(axis.style["tickFont"].pointSizeF(), 14.0)
            self.assertEqual((axis.pen().isCosmetic(), axis.pen().widthF()), (False, 1.0))
        after = (axis.style["tickFont"], axis.pen().isCosmetic(), axis.width(), axis.label.isVisible())
        self.assertEqual(after, before)


class PinnedToWindowTests(FigureCase):
    def test_what_is_pinned_over_the_image_keeps_its_place_in_a_figure(self) -> None:
        """A wide window with 1:1 on has empty bands beside a square image, a
        figure has none: a scale bar in the image's corner stood a fifth of
        the image away from it."""
        display = self.image()
        display.resize(1000, 520)
        display.chk_lock_aspect.setChecked(True)
        view_box, layer = display.viewer.plot.vb, display.viewer.drawing_layer
        self.app.processEvents()
        width, height = view_box.boundingRect().width(), view_box.boundingRect().height()
        self.assertGreater(width, 1.3 * height)
        # The square image fills the height, in the middle of the width.
        left = (width - height) / 2.0
        over = [(left + 0.25 * height) / width, 0.5]
        ids = [
            layer.add_record({"kind": "text", "pin": "window", "points": [point], "text": "a"})
            for point in (over, [0.02, 0.5])  # over the image, and beside it
        ]
        before = [layer.item(object_id).screen_points()[0] for object_id in ids]
        settings = FigureSettings(width_pt=226.8, dpi=72.0, font_pt=8.0)
        with display.exporting_figure(), laid_out(display.viewer, settings):
            area = view_box.boundingRect()
            self.assertAlmostEqual(area.width(), area.height(), delta=0.5)
            on_image, beside = (layer.item(object_id).screen_points()[0] for object_id in ids)
            self.assertAlmostEqual(on_image.x() / area.width(), 0.25, delta=0.01)
            self.assertAlmostEqual(on_image.y() / area.height(), 0.5, delta=0.01)
            # There is no "beside" in the figure: it stays in view, as it was.
            self.assertAlmostEqual(beside.x() / area.width(), 0.02, delta=0.01)
        after = [layer.item(object_id).screen_points()[0] for object_id in ids]
        for old, new in zip(before, after):
            self.assertAlmostEqual(old.x(), new.x(), places=3)


class ScaleBarAnchorTests(FigureCase):
    def test_a_scale_bar_moved_with_the_arrow_keys_grows_away_from_its_edge(self) -> None:
        """The manual: it gets longer as you zoom in, "growing away from the
        nearest edge". Dragged to the left it did; brought there with the arrow
        keys, or pinned to the window there, it grew out of the window."""
        display = self.image()
        view_box, layer = display.viewer.plot.vb, display.viewer.drawing_layer
        width = view_box.boundingRect().width()
        for how in ("arrow keys", "pin"):
            with self.subTest(how):
                display.viewer.fit_image_tight()
                self.app.processEvents()
                bar = layer.item(layer.add_scale_bar(1.0))
                (low, high), _y = view_box.viewRange()
                far = bar.handle_points()[0].x() - 15.0  # to 15 px from the left
                if how == "pin":
                    layer.set_pin("image")
                    pan = far / width * (high - low)
                    view_box.setRange(xRange=(low + pan, high + pan), padding=0.0)
                    self.app.processEvents()
                    layer.set_pin("window")
                else:
                    layer.nudge(-far, 0.0)
                left, right = (point.x() for point in bar.handle_points())
                self.assertAlmostEqual(left, 15.0, delta=1.0)
                (low, high), _y = view_box.viewRange()
                middle, quarter = 0.5 * (low + high), (high - low) / 8.0
                view_box.setRange(xRange=(middle - quarter, middle + quarter), padding=0.0)
                self.app.processEvents()
                zoomed_left, zoomed_right = (point.x() for point in bar.handle_points())
                self.assertAlmostEqual(zoomed_left, left, delta=1.0)
                self.assertAlmostEqual(zoomed_right - zoomed_left, 4.0 * (right - left), delta=1.0)


class SavedGraphTests(MainWindowTestCase):
    def test_a_graph_with_uneven_energies_follows_a_calibration(self) -> None:
        """A saved graph left an axis of uneven steps out, and with it the
        change of the other axis: the view lay beside the image, and its own
        drawing was called changed."""
        energies = np.array([700.0, 702.0, 704.0, 705.0, 706.0, 707.0, 710.0])
        array = ImageStack(np.zeros((1, 7, 40)), name="plane").data_array
        array = array.assign_coords(y=("y", energies, {"units": "eV"}))
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="plane"))
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        display.viewer.drawing_layer.add_record(
            {"kind": "ellipse", "pin": "image", "points": [[12.0, 704.0], [18.0, 706.0]]}
        )
        display.viewer.plot.vb.setRange(xRange=(10.0, 20.0), yRange=(702.0, 707.0), padding=0.0)
        with patch.object(saved_graphs, "ask_graph_name", return_value="Graph"):
            record = window.save_graph(display)
        display.close()
        # x: 0.1 µm a pixel. The energies are not edited.
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.scaling.return_value = (
            {"x": (0.0, 3.9), "y": None, "z": None},
            {"x": "x", "y": "y", "z": "layer"},
            {"x": "µm", "y": "eV", "z": ""},
        )
        with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
            window.set_item_scaling(item_id)
        for axes in (record["axes"], {"x": record["axes"]["x"]}):  # as 1.51 kept them, too
            record["axes"] = axes
            with patch.object(saved_graphs, "ask_drawing_choice") as ask:
                recreated = window.recreate_saved_graph("Graph")
            ask.assert_not_called()  # only the scale changed
            view = recreated.viewer.plot.vb.viewRange()
            np.testing.assert_allclose(view, [[1.0, 2.0], [702.0, 707.0]], atol=0.02)
            (ellipse,) = recreated.viewer.drawing_layer.records()
            np.testing.assert_allclose(ellipse["points"], [[1.2, 704.0], [1.8, 706.0]])
            recreated.close()


class SliceProfilePlaceTests(MainWindowTestCase):
    def test_set_scaling_leaves_the_energies_of_a_slice_viewer_profile(self) -> None:
        """The record of a line in the x-energy view: Set scaling took its
        energies for y values (702 eV became 70.2), and left its two ends."""
        array = ImageStack(np.zeros((12, 40, 60)), name="stack").data_array
        array = array.assign_coords(z=("z", np.arange(700.0, 712.0), {"units": "eV"}))
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="stack"))
        window.open_slice_viewer(item_id)
        viewer = window.slice_viewer_windows[item_id]
        viewer.draw_line("y", (10.0, 702.0), (30.0, 708.0))
        viewer.save_profile("line")
        viewer.draw_area("y", (10.0, 702.0), (20.0, 4.0))
        viewer.save_profile("area")
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.scaling.return_value = (  # 0.1 µm a pixel, along x and y
            {"x": (0.0, 5.9), "y": (0.0, 3.9), "z": None},
            {"x": "x", "y": "y", "z": "energy"},
            {"x": "µm", "y": "µm", "z": "eV"},
        )
        with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
            window.set_item_scaling(item_id)
        line, area = (
            get_analysis_metadata(item)["geometry"]
            for item in window.experiment.items() if item.profile is not None
        )
        np.testing.assert_allclose(line["points"], [[1.0, 702.0], [3.0, 708.0]])
        np.testing.assert_allclose([line["start"], line["end"]], line["points"])
        np.testing.assert_allclose(area["bounds"], [1.0, 702.0, 2.0, 4.0])

    def test_a_new_scale_of_the_layers_takes_a_slice_viewer_profile_along(self) -> None:
        """The layers got other energies, and the record of a line, a plane and
        an area in the x-energy view kept the old ones: other layers."""
        window = self.window

        def by_dialog(item_id) -> None:
            dialog = Mock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"x": None, "y": None, "z": (700.0, 722.0)},
                {"x": "x", "y": "y", "z": "energy"}, {"x": "", "y": "", "z": "eV"},
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                window.set_item_scaling(item_id)

        def by_console(_item_id) -> None:
            window._console_window().run_igor_command('SetScale/P z 700,2,"eV", by_console')
            self.app.processEvents()

        def by_calibration(item_id) -> None:
            window._shift_dataset_energies(window.experiment.get(item_id), 2.0, {"id": "gold"}, undo=False)

        for scale, last, height in ((by_dialog, 716.0, 8.0), (by_console, 716.0, 8.0), (by_calibration, 710.0, 4.0)):
            with self.subTest(scale=scale.__name__):
                array = ImageStack(np.zeros((12, 40, 60)), name="energies").data_array
                array = array.assign_coords(z=("z", np.arange(700.0, 712.0), {"units": "eV"}))
                item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name=scale.__name__))
                window._create_backup(item_id)
                window.open_slice_viewer(item_id)
                viewer = window.slice_viewer_windows[item_id]
                before = {item.item_id for item in window.experiment.items()}
                viewer.draw_line("y", (10.0, 702.0), (30.0, 708.0))
                viewer.draw_area("y", (10.0, 702.0), (20.0, 4.0))
                for key in ("line", "plane", "area"):
                    viewer.save_profile(key)
                saved = [item.item_id for item in window.experiment.items() if item.item_id not in before]
                records = lambda: [get_analysis_metadata(window.experiment.get(one))["geometry"] for one in saved]
                scale(item_id)
                line, plane, area = records()
                for record in (line, plane):
                    np.testing.assert_allclose(record["points"], [[10.0, 704.0], [30.0, last]])
                np.testing.assert_allclose(area["bounds"], [10.0, 704.0, 20.0, height])
                window.restore_experiment_backup(item_id)
                line, plane, area = records()
                for record in (line, plane):
                    np.testing.assert_allclose(record["points"], [[10.0, 702.0], [30.0, 708.0]])
                np.testing.assert_allclose(area["bounds"], [10.0, 702.0, 20.0, 4.0])


class EarlierExportTests(unittest.TestCase):
    """A CSV or text export that fails halfway leaves the earlier file, as the
    pictures do. It was written straight over it."""

    def setUp(self) -> None:
        QApplication.instance() or QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_a_full_disk_leaves_the_earlier_csv_file(self) -> None:
        path = self.folder / "results.csv"
        path.write_text("earlier", encoding="utf-8")

        def half(destination: Path) -> None:
            destination.write_text("half", encoding="utf-8")
            raise OSError(errno.ENOSPC, "No space left on device")

        with (
            patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")),
            patch.object(QMessageBox, "warning") as told,
        ):
            self.assertIsNone(save_csv(None, "Export", "results", half))
            told.assert_called_once()
            self.assertEqual(path.read_text(encoding="utf-8"), "earlier")
            self.assertEqual(list(self.folder.iterdir()), [path])  # nothing left beside it
            written = save_csv(
                None, "Export", "results", lambda file: file.write_text("new", encoding="utf-8")
            )
        self.assertEqual(written, path)
        self.assertEqual(path.read_text(encoding="utf-8"), "new")

    def test_a_full_disk_leaves_the_earlier_text_file(self) -> None:
        path = self.folder / "profile.txt"
        path.write_text("earlier", encoding="utf-8")
        values = xr.DataArray(np.arange(3.0), dims=("x",), coords={"x": np.arange(3.0)})
        profile = Experiment().add_profile(values, name="p", kind="z profile")
        full = OSError(errno.ENOSPC, "No space left on device")
        with patch("pyathina.text_export.np.savetxt", side_effect=full), self.assertRaises(OSError):
            export_profile_item_txt(profile, path)
        self.assertEqual(path.read_text(encoding="utf-8"), "earlier")
        self.assertEqual(list(self.folder.iterdir()), [path])
        export_profile_item_txt(profile, path)
        self.assertEqual(path.read_text(encoding="utf-8").splitlines()[-1], "2\t2")


class DarkFillTests(unittest.TestCase):
    def test_the_fill_of_a_text_color_curve_shows_in_the_dark(self) -> None:
        """Black stands for the text color. The curve was drawn in it, light
        on dark, and its Fill to zero in black, on black."""
        app = QApplication.instance() or QApplication([])
        self.addCleanup(apply_appearance, "system", app=app)
        for look in ("light", "dark"):
            apply_appearance(look, app=app)
            view = pg.PlotWidget()
            self.addCleanup(dispose, view)
            curve = view.plot([0.0, 1.0], [1.0, 1.0])
            apply_profile_curve_style(curve, ProfileCurveStyle(fill_enabled=True, fill_opacity=0.5))
            fill = curve.opts["fillBrush"].color()
            self.assertEqual((fill.name(), round(fill.alphaF(), 1)), (tokens().plot_fg.lower(), 0.5), look)
            # A color that the user chose stays.
            apply_profile_curve_style(curve, ProfileCurveStyle(fill_enabled=True, fill_color="#d32f2f"))
            self.assertEqual(curve.opts["fillBrush"].color().name(), "#d32f2f")


class WindowAfterFigureTests(FigureCase):
    def test_a_figure_with_wider_numbers_leaves_the_window_as_it_was(self) -> None:
        """Zoomed out, the window's y axis says 0, 5, 10; the figure of the
        image alone 5.00000001. The axis stayed that wide in the window, and
        the plot narrow."""
        display = self.image(shape=(30, 30))
        steps = 5.0 + 1e-8 * np.arange(30.0)
        array = display.stack.data_array.assign_coords(y=("y", steps))
        display.set_stack(ImageStack.from_xarray(array, name="image"))
        view_box, axis = display.viewer.plot.vb, display.viewer.plot.getAxis("left")
        view_box.setRange(xRange=(-1.0, 4.0), yRange=(0.0, 10.0), padding=0.0)
        self.assertTrue(self._wait_until(lambda: axis.width() < 60.0))
        before = axis.width(), view_box.width(), view_box.viewRange()
        layout = display.measure_figure(FigureSettings(width_pt=300.0, font_pt=8.0))
        self.assertGreater(layout.plot.x(), 60.0)  # the figure has the wide numbers
        self.app.processEvents()
        self.assertAlmostEqual(axis.width(), before[0], delta=0.1)
        self.assertAlmostEqual(view_box.width(), before[1], delta=0.1)
        np.testing.assert_allclose(view_box.viewRange(), before[2])


class ThinTiffTests(unittest.TestCase):
    def test_images_one_column_wide_stay_apart_in_a_tiff_file(self) -> None:
        """tifffile drops a last axis of length one: 3 images of 5 rows and
        one column were one image of 3 rows and 5 columns for any other
        program."""
        for shape, sizes in (
            ((3, 5, 1), [(5, 1)] * 3),  # (rows, columns) of each image
            ((1, 5, 1), [(5, 1)]),
            ((3, 1, 5), [(1, 5)] * 3),
            ((2, 3, 5, 1), [(5, 1)] * 6),
        ):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as folder:
                data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                stack = ImageStack(data, name="µ")
                stack.data_array.coords["y"].attrs["units"] = "µm"
                path = Path(folder) / "thin.tiff"
                export_image_item_tiff(Experiment().add_stack(stack), path)
                with Image.open(path) as picture:
                    images = []
                    for index in range(picture.n_frames):
                        picture.seek(index)
                        images.append(np.asarray(picture))
                self.assertEqual([image.shape for image in images], sizes)
                np.testing.assert_array_equal(np.stack(images), data.reshape(-1, *shape[-2:]))
                back = load_stack_from_tiff(path)
                np.testing.assert_array_equal(back.data, data)
                self.assertEqual(back.axis_units("y"), "µm")


if __name__ == "__main__":
    unittest.main()
