"""Eleventh search for faults, review of the corrections to figures and copies."""

from __future__ import annotations

import base64
import io
import os
import re
import unittest
import xml.etree.ElementTree as ElementTree
import zlib
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PIL import Image
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QApplication

from pyathina.arrow_map import ArrowMapSettings
from pyathina.figure_clipboard import FigurePainter, render_view
from pyathina.figure_export import FigureSettings
from pyathina.models import ImageStack
from tests.qt_cleanup import dispose
from tests.test_hunt_eleventh_ed import SVG, FigureCase, red


class ArrowMapFigureTests(FigureCase):
    """The arrows of an arrow map in a figure look as in the window. With
    lines 2 points wide the arrows of a figure 8 cm wide were bars: nothing
    showed which way they point."""

    ACROSS = 32  # arrows, as of 512 pixels in blocks of 16

    def arrows(self):
        """A window of a map whose angles are all 0: arrows along x, red."""
        display = self.image((4 * self.ACROSS, 4 * self.ACROSS))
        item_id = display.item_id
        self.window._apply_arrow_map(
            display,
            ArrowMapSettings(angle_item_id=item_id, block=4, period=360, hide=False, length_mode="fixed"),
        )
        self.app.processEvents()
        return display

    def shaft_and_head(self, image: QImage, left: float, top: float, block: float):
        """How thick the shaft and the head of one arrow are, as shares of
        the distance between two arrows; (left, top) is the corner of the
        image in the picture and ``block`` that distance, in its pixels."""
        x, y = (int(round(start + 3 * block)) for start in (left, top))
        size = int(round(block))
        across = red(image)[y : y + size, x : x + size].sum(axis=0)
        drawn = across[across > 0.5]
        # (A shaft is a good half of its arrow: the middle value of its columns.)
        return np.percentile(drawn, 25) / block, drawn.max() / block

    def test_the_arrows_of_a_figure_have_their_heads(self) -> None:
        display = self.arrows()
        viewer = display.viewer
        plot, ratio = viewer.plot.vb.sceneBoundingRect(), viewer.devicePixelRatioF()
        shaft, head = self.shaft_and_head(
            viewer.grab().toImage(), plot.left() * ratio, plot.top() * ratio, plot.width() * ratio / self.ACROSS
        )
        self.assertGreater(head, 1.5 * shaft)
        for dpi in (300.0, 900.0):
            with self.subTest(dpi=dpi):
                path, layout = self.figure(display, "arrows.png", dpi=dpi)  # 8 cm wide
                scale = dpi / layout.screen_dpi
                corner = layout.plot.topLeft() - layout.source.topLeft()
                figure = self.shaft_and_head(
                    QImage(str(path)), corner.x() * scale, corner.y() * scale, layout.plot.width() * scale / self.ACROSS
                )
                self.assertGreater(figure[1], 1.5 * figure[0])
                self.assertAlmostEqual(figure[0], shaft, delta=0.35 * shaft)

    def test_the_arrows_of_an_svg_figure_have_the_lines_of_the_window(self) -> None:
        display = self.arrows()
        viewer = display.viewer
        in_window = 2.0 / viewer.devicePixelRatioF() / viewer.plot.vb.sceneBoundingRect().width()
        path, layout = self.figure(display, "arrows.svg")
        widths = [
            float(group.get("stroke-width")) * float(re.match(r"matrix\(([^,]*),", group.get("transform")).group(1))
            for group in ElementTree.parse(path).getroot().iter(f"{SVG}g")
            if QColor(group.get("stroke") or "none").saturation() > 200 and len(group)
        ]
        self.assertTrue(widths)
        for width in widths:
            self.assertAlmostEqual(width / layout.plot.width() / in_window, 1.0, delta=0.02)


class UnevenSvgTests(FigureCase):
    def test_the_picture_of_an_uneven_axis_is_not_stretched_in_an_svg(self) -> None:
        """macOS's own SVG reader passes over "preserveAspectRatio=none": of a
        map with uneven energies, which has more points a pixel along them, it
        showed a part in place of the whole; so it did of a close-up less than
        one pixel high."""
        stack = ImageStack(np.random.default_rng(0).random((1, 30, 40)), name="map")
        energies = np.concatenate([np.linspace(700.0, 706.0, 7), np.linspace(706.2, 710.8, 23)])
        stack = ImageStack.from_xarray(stack.data_array.assign_coords(y=("y", energies)), name="map")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        path, _layout = self.figure(
            self.window.stack_display_windows[item_id], "map.svg", height_pt=150.0, square_pixels=False
        )
        (picture,) = ElementTree.parse(path).getroot().iter(f"{SVG}image")
        coded = picture.get("{http://www.w3.org/1999/xlink}href").partition(",")[2]
        columns, rows = Image.open(io.BytesIO(base64.b64decode(coded))).size
        self.assertGreater(rows, 200)  # the energies as they lie, not 30 rows
        # One unit for each of its pixels; the group around it stretches them.
        self.assertEqual([picture.get(key) for key in ("x", "y", "width", "height")], ["0", "0", str(columns), str(rows)])


class ColorBarTests(FigureCase):
    def test_a_pdf_figure_has_the_color_bar_as_a_picture(self) -> None:
        """macOS's readers draw no gradient of Qt's PDF files: beside the
        histogram stood a hatched box in place of the colors."""
        display = self.image()
        display.btn_hist.setChecked(True)
        display.viewer.hist.gradient.restoreState(
            {"mode": "rgb", "ticks": [(0.0, (0, 0, 255, 255)), (1.0, (255, 0, 0, 255))], "ticksVisible": True}
        )
        self.app.processEvents()
        bar = display.viewer.hist.gradient.gradRect
        before = (bar.brush(), len(bar.childItems()))
        path = self.folder / "bar.pdf"
        display.write_figure(path, FigureSettings(format="PDF", width_pt=226.8, histogram=True))
        file = path.read_bytes()
        self.assertNotIn(b"/ShadingType", file)
        strips = re.findall(rb"/Width 1024\s+/Height 1\s.*?stream\r?\n(.*?)endstream", file, re.DOTALL)
        colors = [np.frombuffer(zlib.decompress(strip), dtype=np.uint8).reshape(-1, 3) for strip in strips]
        (strip,) = [each for each in colors if len(each) == 1024]
        # (pyqtgraph's bar begins one pixel into its gradient.)
        np.testing.assert_allclose(strip[[0, 512, 1023]], [[0, 0, 255], [128, 0, 127], [255, 0, 0]], atol=8)
        self.assertEqual((bar.brush(), len(bar.childItems())), before)


class LongCurveCopyTests(unittest.TestCase):
    """⌘C in a graph with a long curve 1 pixel wide. Drawn 4 pixels wide as
    one path, a curve of 10,000 points took Qt 2 seconds, one of 30,000 ten."""

    def test_a_long_thin_curve_is_copied_in_segments(self) -> None:
        app = QApplication.instance() or QApplication([])
        view = pg.PlotWidget(background="w")
        self.addCleanup(dispose, view)
        view.resize(400, 300)
        x = np.linspace(0.0, 1.0, 5000)
        curve = view.plot(x, np.sin(300.0 * x), pen=pg.mkPen("#ff0000", width=1.0)).curve
        view.show()
        app.processEvents()
        lengths = []

        def draw_path(painter, path) -> None:
            lengths.append(path.elementCount())
            QPainter.drawPath(painter, path)

        with patch.object(FigurePainter, "drawPath", draw_path):
            copy = render_view(view)
        self.assertLess(max(lengths, default=0), 1000)
        self.assertGreater(red(copy).mean(), 0.05)  # it is in the copy
        self.assertEqual(curve.opts["segmentedLineMode"], "auto")  # as before


if __name__ == "__main__":
    unittest.main()
