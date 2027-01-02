"""Figures of image windows: Copy without a gap between the axes and the
image, and Export graphics at the size and resolution chosen, as Igor's
Save Graphics."""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import tracemalloc
import unittest
import xml.etree.ElementTree as ElementTree
import zlib
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PIL import Image
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QWidget

from pyathina.app_commands import EXPORT_GRAPHICS_SHORTCUT
from pyathina.export_dialogs import GRAPHICS_EXPORT_SETTINGS_KEY, ExportGraphicsDialog
from pyathina.figure_export import POINTS_PER_UNIT, FigureLayout, FigureSettings
from pyathina.settings import app_settings
from pyathina.models import ImageStack
from pyathina.viewer import ImageAxisItem, _enlarged
from tests.main_window_case import MainWindowTestCase


def rgb(image: QImage) -> np.ndarray:
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    pointer = converted.bits()
    pointer.setsize(converted.sizeInBytes())
    rows = np.frombuffer(pointer, dtype=np.uint8).reshape(
        converted.height(), converted.bytesPerLine()
    )
    width = converted.width()
    return rows[:, : width * 3].reshape(converted.height(), width, 3).astype(int)


def axis_gaps(image: QImage) -> tuple[int, int]:
    """Background columns between the left axis line and a mid-grey
    image, and background rows between the top axis line and it."""
    pixels = rgb(image)
    grey = np.all(np.abs(pixels - 128) <= 16, axis=2)
    rows = np.flatnonzero(grey.mean(axis=1) > 0.3)
    columns = np.flatnonzero(grey.mean(axis=0) > 0.3)
    dark = pixels.max(axis=2) < 100
    background = pixels.min(axis=2) > 235
    gaps = []
    for dark_lines, background_lines, along, first in (
        (dark, background, rows, int(columns[0])),
        (dark.T, background.T, columns, int(rows[0])),
    ):
        # The axis line: the darkest column (row) next to the image.
        line = max(
            range(max(0, first - 12), first + 2),
            key=lambda index: dark_lines[along, index].sum(),
        )
        gaps.append(
            sum(
                1
                for index in range(line + 1, first + 3)
                if background_lines[along, index].mean() > 0.5
            )
        )
    return gaps[0], gaps[1]


class CopyGapTests(MainWindowTestCase):
    """Copy (⌘C, the Copy button) once showed a white strip between the
    axis lines and the image: pyqtgraph draws the lines one screen pixel
    outside the plot, and Copy paints the window 2-4 times larger."""

    def _display(self, data, *, size=(520, 420), x_range=(0, 30), y_range=(0, 20)):
        stack = ImageStack(data, name="flat").with_linear_axis_ranges(
            x_range=x_range, y_range=y_range
        )
        for axis in ("x", "y"):
            stack.data_array.coords[axis].attrs["units"] = "µm"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show()
        display.resize(*size)
        QTest.qWait(150)
        display.viewer.hist.setLevels(0.0, 1.0)
        display.chk_lock_levels.setChecked(True)
        return display

    def _copied(self, display) -> QImage:
        QApplication.clipboard().clear()
        QTest.qWait(50)
        self.assertTrue(display.copy_displayed_image_to_clipboard())
        image = QApplication.clipboard().image()
        self.assertFalse(image.isNull())
        return image

    def test_image_axes_lie_on_the_image(self) -> None:
        display = self._display(np.full((1, 40, 60), 0.5))
        for name in ("left", "top"):
            self.assertIsInstance(display.viewer.plot.getAxis(name), ImageAxisItem)
        self.assertFalse(display.viewer.plot.getAxis("right").isVisible())
        self.assertFalse(display.viewer.plot.getAxis("bottom").isVisible())

    def test_copy_has_no_gap_between_axes_and_image(self) -> None:
        display = self._display(np.full((1, 200, 300), 0.5))
        viewer = display.viewer
        cases = []

        def check(case: str) -> None:
            QTest.qWait(120)
            cases.append(case)
            self.assertEqual(axis_gaps(self._copied(display)), (0, 0), case)

        check("whole image")
        viewer.plot.vb.setRange(rect=QRectF(10.3, 5.2, 3.1, 2.2), padding=0.0)
        check("zoomed in")
        display.chk_lock_aspect.setChecked(True)
        check("zoomed in, 1:1")
        display.resize(1300, 420)
        check("wide window, 1:1")
        display.chk_lock_aspect.setChecked(False)
        viewer.fit_image_tight()
        check("wide window")
        display.resize(420, 1000)
        check("tall window")
        display.btn_hist.setChecked(True)
        check("histogram shown")
        display.resize(300, 260)  # a small close-up: copied 5 times larger
        check("small window")
        display.btn_hist.setChecked(False)
        display.chk_tight_area.setChecked(True)
        QTest.qWait(400)  # Tight fits the window after a moment
        check("tight")
        self.assertEqual(len(cases), 9)

    def test_copy_of_4d_data_has_no_gap(self) -> None:
        display = self._display(np.full((2, 3, 40, 60), 0.5))
        self.assertTrue(display.chunk_controls.isVisibleTo(display))
        self.assertEqual(axis_gaps(self._copied(display)), (0, 0))



CM = POINTS_PER_UNIT["cm"]


class ExportGraphicsTests(MainWindowTestCase):
    """The figure is laid out again at the size asked for, in points, and
    painted at the resolution asked for, whatever the window's size (a
    close-up in a small window exported a tiny picture before)."""

    def setUp(self) -> None:
        super().setUp()
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)

    def _display(self, data, *, size=(520, 420), name="closeup"):
        stack = ImageStack(data, name=name).with_linear_axis_ranges(
            x_range=(0.0, 0.1 * (data.shape[-1] - 1)),
            y_range=(0.0, 0.1 * (data.shape[-2] - 1)),
        )
        for axis in ("x", "y"):
            stack.data_array.coords[axis].attrs["units"] = "µm"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show()
        display.resize(*size)
        QTest.qWait(150)
        display.viewer.hist.setLevels(0.0, 1.0)
        display.chk_lock_levels.setChecked(True)
        return display

    def test_a_size_too_large_is_refused_in_words(self) -> None:
        # A long thin image at a width with a digit too many: Qt's 32-bit
        # sizes overflowed ("argument 2 overflowed").
        display = self._display(np.ones((1, 4000, 2)))
        before = self._state(display)
        for name in ("SVG", "PDF", "PNG"):
            with self.subTest(format=name), self.assertRaisesRegex(ValueError, "too large"):
                display.write_figure(
                    self.directory / f"huge.{name.lower()}", FigureSettings(format=name, width_pt=99999 * CM, dpi=300)
                )
            self.assertEqual(self._state(display), before)

    @staticmethod
    def _checkerboard(rows=60, columns=80):
        y, x = np.mgrid[0:rows, 0:columns]
        return ((x + y) % 2).astype(float)[None]

    def _state(self, display):
        vb = display.viewer.plot.vb
        return (
            np.round(np.asarray(vb.viewRange(), dtype=float), 9).tolist(),
            np.round(np.asarray(vb.state["targetRange"], dtype=float), 9).tolist(),
            vb.state["aspectLocked"],
            display.viewer.ci.geometry().getRect(),
            vb.sceneBoundingRect().getRect(),
            display.viewer.plot.getAxis("left").width(),
            display.viewer.plot.getAxis("top").height(),
            display.viewer.plot.getAxis("left").style["tickFont"],
            display.viewer.hist.isVisible(),
            tuple(display.viewer.hist.getLevels()),
        )

    def test_size_and_resolution_do_not_depend_on_the_window(self) -> None:
        settings = FigureSettings(format="PNG", width_pt=8 * CM, dpi=300, font_pt=8)
        widths = []
        for size in ((360, 300), (1100, 800)):
            display = self._display(self._checkerboard(), size=size)
            display.viewer.plot.vb.setRange(
                rect=QRectF(2.0, 1.0, 3.0, 2.0), padding=0.0
            )
            QTest.qWait(50)
            path, layout = display.write_figure(
                self.directory / f"closeup{size[0]}.png", settings
            )
            image = QImage(str(path))
            # 8 cm at 300 dpi: 945 pixels, written as 300 dpi.
            self.assertEqual(image.width(), round(8 / 2.54 * 300))
            self.assertAlmostEqual(image.dotsPerMeterX() * 0.0254, 300, delta=0.5)
            self.assertAlmostEqual(layout.width_pt, 8 * CM, places=6)
            # Square pixels: the plot takes the shape of the area shown.
            self.assertAlmostEqual(
                layout.plot.height() / layout.plot.width(), 2.0 / 3.0, places=3
            )
            self.assertEqual(image.height(), layout.pixel_size(300)[1])
            widths.append(image.width())
            display.close()
        self.assertEqual(widths[0], widths[1])

    def test_pixels_stay_sharp_blocks(self) -> None:
        display = self._display(self._checkerboard())
        display.viewer.plot.vb.setRange(rect=QRectF(2.0, 1.0, 3.0, 2.0), padding=0.0)
        QTest.qWait(50)
        path, layout = display.write_figure(
            self.directory / "sharp.png",
            FigureSettings(format="PNG", width_pt=8 * CM, dpi=300),
        )
        pixels = rgb(QImage(str(path)))
        plot = layout.plot.translated(-layout.source.left(), -layout.source.top())
        scale = pixels.shape[1] / layout.width
        inner = pixels[
            int(plot.top() * scale) + 25 : int(plot.bottom() * scale) - 25,
            int(plot.left() * scale) + 25 : int(plot.right() * scale) - 25,
        ].max(axis=2)
        # Black and white blocks: smoothing would add greys at every edge
        # (tick marks are the only other pixels).
        between = np.mean((inner > 40) & (inner < 215))
        self.assertLess(between, 0.002)
        self.assertGreater(np.mean(inner < 40), 0.3)
        self.assertGreater(np.mean(inner > 215), 0.3)

    def test_pixels_finer_than_the_dots_are_averaged(self) -> None:
        # Every second column white: gray from afar. Qt took one pixel for each
        # dot and left the others out, which gave broad stripes.
        data = np.zeros((1, 800, 800), dtype=np.float32)
        data[:, :, ::2] = 1.0
        display = self._display(data)
        display.viewer.hist.setLevels(0.0, 1.0)
        for name, zoom in (("whole", None), ("part", QRectF(0.0, 0.0, 60.0, 60.0))):
            if zoom is not None:
                display.viewer.plot.vb.setRange(rect=zoom, padding=0.0)
                QTest.qWait(50)
            path, _layout = display.write_figure(self.directory / f"{name}.png", FigureSettings(width_pt=3 * CM, dpi=300))
            image = rgb(QImage(str(path)))
            height, width = image.shape[:2]
            inside = image[int(0.4 * height) : int(0.6 * height), int(0.4 * width) : int(0.6 * width)]
            self.assertAlmostEqual(inside.mean(), 127.5, delta=3.0)
            self.assertLess(inside.std(), 30.0)

    def test_pdf_and_svg_keep_vectors_and_sharp_pixels(self) -> None:
        display = self._display(self._checkerboard())
        display.viewer.plot.vb.setRange(rect=QRectF(2.0, 1.0, 3.0, 2.0), padding=0.0)
        QTest.qWait(50)
        settings = FigureSettings(format="PDF", width_pt=8 * CM, dpi=300, font_pt=8)
        pdf_path, layout = display.write_figure(self.directory / "figure.pdf", settings)
        pdf = pdf_path.read_bytes()
        self.assertTrue(pdf.startswith(b"%PDF"))
        box = [float(value) for value in re.search(rb"/MediaBox \[([^\]]*)\]", pdf).group(1).split()]
        self.assertEqual(box[2], np.ceil(layout.width_pt))
        self.assertEqual(box[3], np.ceil(layout.height_pt))
        # The image: lossless, only the pixels in view (30 x 20, and one
        # more where the view cuts a pixel), enlarged to at least 300 dpi.
        self.assertNotIn(b"DCTDecode", pdf)
        widths = [int(value) for value in re.findall(rb"/Subtype /Image\s*/Width (\d+)", pdf)]
        heights = [int(value) for value in re.findall(rb"/Subtype /Image\s*/Width \d+\s*/Height (\d+)", pdf)]
        self.assertEqual(len(widths), 1)
        dots = layout.plot.width() / layout.screen_dpi * 300
        self.assertGreaterEqual(widths[0], dots - 2)
        self.assertLess(widths[0], 2 * dots)
        self.assertAlmostEqual(widths[0] / heights[0], 1.5, delta=0.05)

        svg_path, layout = display.write_figure(
            self.directory / "figure.svg", FigureSettings(format="SVG", width_pt=8 * CM, dpi=300)
        )
        root = ElementTree.parse(svg_path).getroot()
        self.assertAlmostEqual(float(root.get("width").removesuffix("mm")), 80.0, delta=0.3)
        namespace = "{http://www.w3.org/2000/svg}"
        texts = ["".join(element.itertext()).strip() for element in root.iter(f"{namespace}text")]
        self.assertIn("x (µm)", texts)
        [image] = list(root.iter(f"{namespace}image"))
        self.assertEqual(image.get("image-rendering"), "optimizeSpeed")
        # Exactly the area in view (some readers know no clipping), which ends
        # half a pixel inside the plot area.
        [group] = [each for each in root.iter(f"{namespace}g") if each.find(f"{namespace}image") is not None]
        matrix = [float(value) for value in re.findall(r"[-\d.e]+", group.get("transform").partition("(")[2])]
        self.assertAlmostEqual(float(image.get("width")) * matrix[0], layout.plot.width() - 0.5, delta=0.2)
        self.assertAlmostEqual(float(image.get("height")) * matrix[3], layout.plot.height() - 0.5, delta=0.2)

    def test_pixels_of_a_pdf_and_svg_stand_at_their_place_in_color(self) -> None:
        # Qt enlarges a picture with a color table in coarse steps: a column at
        # the far end stood a pixel or more beside its place on the axes.
        columns = np.arange(10, 200, 20)
        for kind, table, hole in (("f4", "viridis", False), ("f4", "viridis", True), ("f4", "grey", False), ("u1", "grey", False)):
            data = np.zeros((1, 5, 200), dtype=kind)
            data[:, :, columns] = 200
            if hole:  # a pixel without a value: the picture has no color table then
                data[:, 0, 5] = np.nan
            display = self._display(data)
            display.chk_lock_aspect.setChecked(False)
            display.viewer.hist.gradient.loadPreset(table)
            display.viewer.hist.setLevels(0.0, 200.0)
            for name in ("PDF", "SVG"):
                with self.subTest(kind=kind, table=table, hole=hole, format=name):
                    path, _layout = display.write_figure(
                        self.directory / f"places.{name.lower()}",
                        FigureSettings(format=name, width_pt=8 * CM, height_pt=6 * CM, square_pixels=False, dpi=300),
                    )
                    row = self._embedded_row(path)
                    bright = row > (int(row.min()) + int(row.max())) / 2
                    edges = np.flatnonzero(np.diff(np.concatenate(([0], bright.astype(int), [0]))))
                    seen = display.viewer.plot.vb.viewRect().normalized().intersected(display.viewer._image_rect().normalized())
                    centers = seen.left() + (edges[::2] + edges[1::2]) / 2 / len(row) * seen.width()
                    self.assertEqual(len(centers), len(columns))
                    # As in the axes, to a tenth of a pixel.
                    x = np.asarray(display.stack.data_array.coords["x"].values, dtype=float)
                    np.testing.assert_allclose(centers, x[columns], rtol=0, atol=0.1 * (x[1] - x[0]))

    def _embedded_row(self, path) -> np.ndarray:
        """The red values (gray: the values) along the middle of the picture in
        a PDF or SVG file."""
        data = path.read_bytes()
        if path.suffix == ".svg":
            [text] = re.findall(rb'base64,([^"]+)"', data)
            image = QImage.fromData(base64.b64decode(text))
            return rgb(image)[image.height() // 2, :, 0]
        pictures = []
        for found in re.finditer(rb"/Subtype /Image\s*/Width (\d+)\s*/Height (\d+)", data):
            width, height = (int(value) for value in found.groups())
            start = data.index(b"stream\n", found.end()) + len(b"stream\n")
            pixels = np.frombuffer(zlib.decompressobj().decompress(data[start:]), dtype=np.uint8)
            if len(pixels) >= width * height:  # (its mask has a bit a pixel)
                pictures.append(pixels.reshape(height, width, -1)[height // 2, :, 0])
        [row] = pictures
        return row

    def test_enlarging_a_strip_takes_no_room_for_the_rest_of_the_picture(self) -> None:
        # Zoomed onto a few columns of a large image: the rows were first
        # repeated as wide as the whole picture, eight times the file's own.
        rng = np.random.default_rng(2)
        for kind, size in ((QImage.Format.Format_ARGB32, 4), (QImage.Format.Format_RGB888, 3), (QImage.Format.Format_Grayscale16, 2)):
            with self.subTest(format=kind.name):
                source = rng.integers(0, 256, (1024, 1024 * size), dtype=np.uint8)
                image = QImage(source.data, 1024, 1024, 1024 * size, kind).copy()
                columns, rows = 500 + np.arange(16 * 8) // 8, np.arange(1024 * 8) // 8
                tracemalloc.start()
                try:
                    large = _enlarged(image, columns, rows)
                    most = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLess(most, 3 * 1024 * 1024 * size)  # the picture and its part, not eight of them
                self.assertEqual((large.width(), large.height(), large.format()), (128, 8192, kind))
                for x, y in ((0, 0), (7, 7), (8, 8), (127, 8191), (64, 4001)):
                    self.assertEqual(large.pixel(x, y), image.pixel(int(columns[x]), int(rows[y])))

    def test_a_pdf_or_svg_that_cannot_be_written_is_an_error(self) -> None:
        # Nothing was written, and the window said "Exported figure.pdf".
        display = self._display(self._checkerboard())
        for name, suffix in (("PDF", ".pdf"), ("SVG", ".svg")):
            path = self.directory / f"figure{suffix}"
            path.mkdir()  # a folder of that name: no file can be opened
            with self.subTest(name), self.assertRaisesRegex(
                ValueError, f"could not write the {name} file"
            ):
                display.write_figure(path, FigureSettings(format=name, width_pt=8 * CM))

    def test_export_leaves_the_window_and_its_linked_window_as_they_were(self) -> None:
        display = self._display(self._checkerboard())
        other = self._display(self._checkerboard(), name="other")
        self.window._link_views(display.item_id, other.item_id)
        display.chk_lock_aspect.setChecked(True)
        display.btn_hist.setChecked(True)
        display.viewer.plot.vb.setRange(rect=QRectF(2.0, 1.0, 3.0, 2.0), padding=0.0)
        QTest.qWait(400)
        before, partner = self._state(display), self._state(other)
        # The view range changes for a moment: the linked window must not
        # follow it, nor the contrast be taken from that visible area.
        followed = []
        other.viewer.plot.vb.sigRangeChanged.connect(
            lambda *_args: followed.append(True)
        )
        self.assertFalse(display._contrast_update_timer.isActive())
        for format_name in ("PNG", "PDF", "SVG"):
            display.write_figure(
                self.directory / f"figure.{format_name.lower()}",
                FigureSettings(format=format_name, width_pt=6 * CM, dpi=150, font_pt=14),
            )
            self.assertEqual(followed, [], format_name)
            self.assertFalse(display._contrast_update_timer.isActive(), format_name)
            QTest.qWait(150)
            self.assertEqual(self._state(display), before, format_name)
            self.assertEqual(self._state(other), partner, format_name)
            self.assertFalse(display.is_exporting_figure)
            self.assertFalse(display._suspend_contrast_updates)

    def test_a_color_wheel_keeps_its_share_of_the_image(self) -> None:
        # A wheel's radius is in screen pixels: an 8 cm figure of a larger
        # window drew it at the same size in points over a smaller image,
        # so it covered nearly half of it.
        from pyathina.figure_export import laid_out

        display = self._display(self._checkerboard(), size=(700, 600))
        layer = display.viewer.drawing_layer
        wheel_id = layer.add_color_wheel(-90.0, 90.0)
        bar = layer.item(layer.add_scale_bar(2.0))
        self.app.processEvents()
        item = layer.item(wheel_id)
        on_screen = item.outline_rect().width() / display.viewer.plot.vb.sceneBoundingRect().width()
        settings = FigureSettings(width_pt=8 * CM, font_pt=8.0, square_pixels=True)
        with laid_out(display.viewer, settings) as layout:
            in_figure = item.outline_rect().width() / layout.plot.width()
            self.assertLess(layout.plot.width(), display.viewer.plot.vb.sceneBoundingRect().width() + 1)
            # The scale bar's label (text in points, wider than its bar
            # here) stays inside the image.
            area = layer.view_box.boundingRect()
            self.assertGreaterEqual(bar._text_rect.left(), area.left() - 1e-6)
            self.assertLessEqual(bar._text_rect.right(), area.right() + 1e-6)
        self.assertAlmostEqual(in_figure, on_screen, delta=0.01)
        self.assertEqual(layer.key_scale, 1.0)  # back as it was
        self.assertAlmostEqual(
            item.outline_rect().width() / display.viewer.plot.vb.sceneBoundingRect().width(), on_screen, delta=1e-6
        )

    def test_what_the_window_shows_across_the_images_edge_is_whole_in_a_figure(self) -> None:
        # A figure ends at the image's edge: a bar of 2 µm that stood half
        # over the empty space beside the image was 1 µm long, and said 2 µm.
        from pyathina.figure_export import laid_out

        display = self._display(self._checkerboard())  # 7.9 x 5.9 µm
        layer, view = display.viewer.drawing_layer, display.viewer.plot.vb
        view.setRange(rect=QRectF(-4.05, -3.05, 16.0, 12.0), padding=0.0)
        self.app.processEvents()
        with laid_out(display.viewer, FigureSettings()):
            pass  # (the window has taken its own layout after it, however busy the computer is)
        edges = {"left": (0.0, 3.0), "right": (7.8, 3.0), "top": (4.0, 0.0), "bottom": (4.0, 5.85)}
        for edge, place in edges.items():
            for pin in ("window", "image"):
                point = list(place) if pin == "image" else layer.from_screen(layer.to_screen(place, "image"), "window")
                box = {"pin": pin, "points": [point], "style": {}}
                layer.set_records([
                    {**box, "id": "bar", "kind": "scalebar", "length": 2.0, "anchor": [0.5, 0.5]},
                    {**box, "id": "wheel", "kind": "colorwheel", "radius": 20.0, "anchor": [0.5, 0.5], "first": -90.0, "last": 90.0},
                    {**box, "id": "text", "kind": "text", "text": "Fe"},
                    {"id": "mark", "kind": "distance", "pin": "image", "points": [[7.7, 1.0], [7.7, 1.4]], "style": {}},
                    {"id": "line", "kind": "line", "pin": "image", "points": [list(place), [1.0, 1.0]], "style": {}},
                ])
                before = {item.object_id: item.outline_rect() for item in layer.items()}
                with self.subTest(edge=edge, pin=pin), laid_out(display.viewer, FigureSettings()):
                    area = view.rect().adjusted(-0.01, -0.01, 0.01, 0.01)
                    for name in ("bar", "wheel", "text"):
                        self.assertTrue(area.contains(layer.item(name).outline_rect()), name)
                    left, right = layer.item("bar").handle_points()
                    self.assertAlmostEqual((right.x() - left.x()) / view.width() * view.viewRect().width(), 2.0, places=3)
                    self.assertTrue(area.contains(layer.item("mark").label_polygon().boundingRect()))
                    self.assertEqual(  # a shape keeps its place
                        layer.item("line").screen_points(),
                        [layer.to_screen(list(place), "image"), layer.to_screen([1.0, 1.0], "image")],
                    )
                self.assertEqual({item.object_id: item.outline_rect() for item in layer.items()}, before)

    def test_a_label_at_the_edge_is_whole_in_a_small_figure(self) -> None:
        # Text keeps its size in points: beside a smaller image its end was cut off.
        from pyathina.figure_export import laid_out

        display = self._display(self._checkerboard(), size=(900, 700))
        layer, view = display.viewer.drawing_layer, display.viewer.plot.vb
        layer.set_records([
            {"id": "text", "kind": "text", "pin": "window", "points": [[0.8, 0.5]], "text": "domain", "style": {}},
            {"id": "free", "kind": "text", "pin": "window", "points": [[0.25, 0.25]], "text": "Fe", "style": {}},
        ])
        self.assertTrue(view.boundingRect().contains(layer.item("text").outline_rect()))
        with laid_out(display.viewer, FigureSettings(width_pt=5 * CM, font_pt=8.0)):
            area, free = view.boundingRect(), layer.item("free").outline_rect()
            self.assertTrue(view.rect().adjusted(-0.01, -0.01, 0.01, 0.01).contains(layer.item("text").outline_rect()))
            self.assertAlmostEqual(free.x() / area.width(), 0.25, places=6)  # with room beside it: at its place
            self.assertAlmostEqual(free.y() / area.height(), 0.25, places=6)

    def test_text_size_in_points(self) -> None:
        display = self._display(self._checkerboard())
        sizes = {}
        for font_pt in (8.0, 14.0):
            layout = display.measure_figure(
                FigureSettings(width_pt=8 * CM, font_pt=font_pt, square_pixels=False, height_pt=6 * CM)
            )
            # Larger text takes more of the same figure: a smaller plot.
            sizes[font_pt] = layout.plot.width() * layout.plot.height()
            self.assertAlmostEqual(layout.width_pt, 8 * CM, places=6)
            self.assertAlmostEqual(layout.height_pt, 6 * CM, places=6)
        self.assertGreater(sizes[8.0], sizes[14.0])
        self.assertIsNone(display.viewer.plot.getAxis("left").style["tickFont"])

    def test_styles_of_the_axes(self) -> None:
        """Those of the Text window; a text size chosen here goes before theirs."""
        display = self._display(self._checkerboard())
        look = display.viewer.look
        styles = {"top title": {"size": 20.0, "color": "#aa0000"}, "top numbers": {"size": 16.0, "color": "#0000aa", "bold": True}}

        def svg(font_pt: float) -> str:
            settings = FigureSettings("SVG", width_pt=12 * CM, font_pt=font_pt, square_pixels=False, height_pt=10 * CM)
            return display.write_figure(self.directory / "figure.svg", settings)[0].read_text(encoding="utf-8").lower()

        plain = svg(8.0)
        look.put_styles(styles)
        look.put_words("top title", r"x \30{\#00aa00{(µm)}}")
        state = look.state()

        def sizes(text: str) -> list[float]:
            return sorted({float(size) for size in re.findall(r'font-size="([\d.]+)"', text)})

        own, one = svg(0.0), svg(8.0)
        for text in (own, one):
            for color in ("#aa0000", "#00aa00", "#0000aa"):
                self.assertIn(color, text)
            self.assertIn('font-weight="700"', text)
        self.assertEqual(sizes(one), sizes(plain))
        self.assertGreaterEqual(len(sizes(own)), 4)
        self.assertEqual(look.state(), state)
        self.assertEqual(look.axes["top"].style["tickFont"].pointSizeF(), 16.0)
        self.assertIn("font-size:30pt", look.axes["top"].label.toHtml())



class ExportGraphicsDialogTests(unittest.TestCase):
    """The dialog alone, with a stand-in for the window's layout."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.asked = []

    def measure(self, settings: FigureSettings) -> FigureLayout:
        # A window at 72 dpi whose plot area is the figure less 40 x 30
        # points, showing an area 3 wide and 2 high.
        self.asked.append(settings)
        width = settings.width_pt
        height = (
            (width - 40.0) * 2.0 / 3.0 + 30.0
            if settings.square_pixels
            else settings.height_pt
        )
        return FigureLayout(
            width=width,
            height=height,
            source=QRectF(0.0, 0.0, width, height),
            plot=QRectF(30.0, 25.0, width - 40.0, height - 30.0),
            screen_dpi=72.0,
        )

    def dialog(self, **options) -> ExportGraphicsDialog:
        arguments = dict(
            window_size_pt=(400.0, 300.0),
            window_font_pt=13.0,
            square_pixels=True,
            measure=self.measure,
            title="closeup",
        )
        arguments.update(options)
        dialog = ExportGraphicsDialog(Path.home() / "closeup", **arguments)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_a_typed_resolution_is_the_one_exported(self) -> None:
        # 120 was completed to "1200 dpi"; 137,5 could not be read (72 dpi).
        dialog = self.dialog()
        self.assertIsNone(dialog.cmb_dpi.completer())
        dialog.cmb_dpi.setEditText("120")
        self.assertEqual(dialog.dpi(), 120.0)
        dialog.cmb_dpi.setEditText("137,5 dpi")
        self.assertEqual(dialog.dpi(), 137.5)

    def test_defaults_a_journal_column_at_300_dpi(self) -> None:
        dialog = self.dialog()
        path, settings = dialog.export_settings()
        self.assertEqual(path.name, "closeup.png")
        self.assertEqual(settings.format, "PNG")
        self.assertAlmostEqual(settings.width_pt, 8 * CM)
        self.assertEqual(settings.dpi, 300.0)
        self.assertEqual(settings.font_pt, 8.0)
        self.assertTrue(settings.square_pixels)
        self.assertFalse(settings.histogram)
        self.assertEqual(dialog.cmb_font.itemText(0), "Same as window (13 pt)")
        # The height follows: (226.77 - 40) * 2/3 + 30 points = 5.45 cm.
        self.assertAlmostEqual(dialog.spin_width.value(), 8.0, places=2)
        self.assertAlmostEqual(dialog.spin_height.value(), 5.45, places=2)
        self.assertFalse(dialog.spin_height.isEnabled())
        self.assertEqual(
            dialog.lbl_output.text(), "945 × 644 pixels (8.00 × 5.45 cm at 300 dpi)"
        )

    def test_units_formats_and_window_size(self) -> None:
        dialog = self.dialog(square_pixels=False)
        dialog.cmb_units.setCurrentIndex(dialog.cmb_units.findData("in"))
        self.assertAlmostEqual(dialog.spin_width.value(), 8 / 2.54, places=2)
        dialog.spin_width.setValue(3.0)
        dialog.spin_height.setValue(2.0)
        _path, settings = dialog.export_settings()
        self.assertAlmostEqual(settings.width_pt, 216.0)
        self.assertAlmostEqual(settings.height_pt, 144.0)
        self.assertEqual(dialog.lbl_output.text(), "900 × 600 pixels (3.00 × 2.00 in at 300 dpi)")
        dialog.cmb_dpi.setEditText("600")
        dialog.cmb_dpi.lineEdit().editingFinished.emit()
        self.assertEqual(dialog.export_settings()[1].dpi, 600.0)
        dialog.chk_same_as_window.setChecked(True)
        self.assertFalse(dialog.spin_width.isEnabled())
        _path, settings = dialog.export_settings()
        self.assertEqual((settings.width_pt, settings.height_pt), (400.0, 300.0))
        for name, suffix in (("TIFF", ".tif"), ("JPEG", ".jpg"), ("PDF", ".pdf"), ("SVG", ".svg")):
            dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findData(name))
            path, settings = dialog.export_settings()
            self.assertEqual((path.suffix, settings.format), (suffix, name))
        self.assertIn("text and lines as vectors", dialog.lbl_output.text())
        dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findData("TIFF"))
        dialog.edit_path.setText(str(Path.home() / "figure.tiff"))
        self.assertEqual(dialog.export_settings()[0].name, "figure.tiff")

    def test_only_the_formats_own_suffix_is_one(self) -> None:
        # ".1eV" was taken for a suffix: two energies gave one Co_778.png.
        dialog = self.dialog()
        dialog.edit_path.setText(str(Path.home() / "Co_778.1eV"))
        self.assertEqual(dialog.export_settings()[0].name, "Co_778.1eV.png")
        for name, expected in (
            ("PDF", "Co_778.1eV.pdf"), ("TIFF", "Co_778.1eV.tif"), ("PNG", "Co_778.1eV.png")
        ):
            dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findData(name))
            self.assertEqual(Path(dialog.edit_path.text()).name, expected)
        # Names as datasets have them: the suffix of the file they came from.
        dialog.edit_path.setText(str(Path.home() / "scan.tif"))
        self.assertEqual(dialog.export_settings()[0].name, "scan.tif.png")

    def test_too_many_pixels_cannot_be_saved(self) -> None:
        dialog = self.dialog(square_pixels=False)
        dialog.spin_width.setValue(200.0)
        dialog.spin_height.setValue(150.0)
        dialog.cmb_dpi.setEditText("1200")
        dialog.cmb_dpi.lineEdit().editingFinished.emit()
        save = dialog.buttons.button(QDialogButtonBox.StandardButton.Save)
        self.assertFalse(save.isEnabled())
        self.assertIn("too large", dialog.lbl_output.text())
        dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findData("PDF"))
        self.assertTrue(save.isEnabled())

    def test_remembered_choices_come_back(self) -> None:
        first = self.dialog()
        first.cmb_format.setCurrentIndex(first.cmb_format.findData("SVG"))
        first.spin_width.setValue(12.0)
        first.cmb_font.setCurrentIndex(first.cmb_font.findData(10.0))
        remembered = first.remembered()
        second = self.dialog(remembered=remembered)
        _path, settings = second.export_settings()
        self.assertEqual(settings.format, "SVG")
        self.assertAlmostEqual(settings.width_pt, 12 * CM)
        self.assertEqual(settings.font_pt, 10.0)


class ExportGraphicsCommandTests(MainWindowTestCase):
    """⇧⌘E, File > Export > Graphics… and right-click > Export graphics…
    export the active image window."""

    def setUp(self) -> None:
        super().setUp()
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)
        settings = app_settings()
        for key in (GRAPHICS_EXPORT_SETTINGS_KEY, "export/last_directory"):
            previous = settings.value(key, None)
            self.addCleanup(
                lambda key=key, previous=previous: settings.remove(key)
                if previous is None
                else settings.setValue(key, previous)
            )
        settings.remove(GRAPHICS_EXPORT_SETTINGS_KEY)
        settings.setValue("export/last_directory", str(self.directory))
        stack = ImageStack(np.random.default_rng(0).random((1, 30, 40)), name="closeup")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.display.show()
        QTest.qWait(150)

    def _accepting(self):
        return patch.object(
            ExportGraphicsDialog, "exec", return_value=QDialog.DialogCode.Accepted
        )

    def test_shift_cmd_e_exports_the_front_image_window(self) -> None:
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual(shortcuts["export_graphics"], "Ctrl+Shift+E")
        self.assertEqual(EXPORT_GRAPHICS_SHORTCUT, "Ctrl+Shift+E")
        self.assertEqual(
            [command for command, key in shortcuts.items() if key == "Ctrl+Shift+E"],
            ["export_graphics"],
        )
        self.display.activateWindow()
        self.display.viewer.setFocus()
        self.app.processEvents()
        with self._accepting():
            QTest.keyClick(
                self.display.viewer,
                Qt.Key.Key_E,
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
            )
            self.app.processEvents()
        exported = QImage(str(self.directory / "closeup.png"))
        self.assertFalse(exported.isNull())
        self.assertEqual(exported.width(), round(8 / 2.54 * 300))  # the default
        self.assertIn("Exported closeup.png", self.display.findChild(QWidget, "window_message").accessibleDescription())
        # The choices are offered again.
        remembered = json.loads(app_settings().value(GRAPHICS_EXPORT_SETTINGS_KEY))
        self.assertEqual(remembered["format"], "PNG")

    def test_never_onto_a_file_the_data_came_from(self) -> None:
        picture = self.directory / "photo.png"
        Image.fromarray(np.arange(48, dtype=np.uint8).reshape(6, 8)).save(picture)
        content = picture.read_bytes()
        self.window.load_workspace_paths([str(picture)])
        item = self.window.experiment.items()[-1]
        self.assertEqual(item.name, "photo.png")
        display = self.window.display_experiment_item(item.item_id)

        def press_save(dialog) -> int:
            self.assertEqual(Path(dialog.edit_path.text()).name, "photo_export.png")
            dialog.edit_path.setText(str(picture))
            dialog.accept()  # refused: the dialog stays open
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            return QDialog.DialogCode.Rejected

        with patch.object(ExportGraphicsDialog, "exec", press_save), patch(
            "pyathina.export_dialogs.QMessageBox.warning"
        ) as warning:
            self.assertFalse(display.export_graphics())
        self.assertIn("were loaded from photo.png", warning.call_args.args[2])
        self.assertEqual(picture.read_bytes(), content)

    def test_file_export_graphics_menu_entry(self) -> None:
        self.window.export_menu.aboutToShow.emit()
        action = self.window.action_export_graphics
        self.assertTrue(action.isEnabled())
        self.assertEqual(action.text(), "Graphics…\tCtrl+Shift+E")
        with self._accepting():
            action.trigger()
        self.assertTrue((self.directory / "closeup.png").is_file())

    def test_right_click_export_graphics_replaces_pyqtgraphs_export(self) -> None:
        display, menu = self._image_menu(self.display.item_id)
        texts = [action.text() for action in menu.actions()]
        self.assertIn("Export graphics…", texts)
        self.assertEqual(display.viewer.scene().contextMenu, [])
        action = next(a for a in menu.actions() if a.text() == "Export graphics…")
        self.assertEqual(action.shortcut().toString(), "Ctrl+Shift+E")
        with self._accepting():
            action.trigger()
        self.assertTrue((self.directory / "closeup.png").is_file())


if __name__ == "__main__":
    unittest.main()
