"""Figures of image windows: Copy without a gap between the axes and the
image, and Export graphics at the size and resolution chosen, as Igor's
Save Graphics."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
import zlib
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.figure_export import POINTS_PER_UNIT, FigureSettings
from pyathina.models import ImageStack
from pyathina.viewer import ImageAxisItem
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
        # Exactly the area in view (SVG files have no clipping).
        self.assertAlmostEqual(float(image.get("width")), 30.0, delta=0.05)
        self.assertAlmostEqual(float(image.get("height")), 20.0, delta=0.05)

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


if __name__ == "__main__":
    unittest.main()
