"""The page of a figure: where its panels go, how large each is, and the files,
measured (sizes, text, lines, the scale bar, the colors)."""

from __future__ import annotations

import json
import os
import random
import re
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
import zlib
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import tifffile
import xarray as xr
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPen, QPolygonF
from PyQt6.QtWidgets import QApplication

from pyathina import figure_files as files
from pyathina import figure_page as fp
from pyathina import journals
from pyathina.figure_export import qimage_rgb_array, resampled
from pyathina.figure_page import Box, Page, Panel, Row
from pyathina.figure_panels import (
    Axis,
    Curve,
    GraphPanel,
    ImagePanel,
    cut_area,
    cut_line,
    length_text,
    number_texts,
    range_texts,
    seen_points,
)
from pyathina.models import ImageStack
from pyathina.profile_style import ProfileCurveStyle
from pyathina.settings import app_settings
from pyathina.stack_display import StackDisplayWindow
from pyathina.theme import configure_plot_theme
from tests.qt_cleanup import dispose

MM = 72.0 / 25.4
BAR, AXES, COLOR, GRAPH = (0.0, 4.0, 0.0, 0.0), (9.0, 8.0, 1.5, 1.5), (0.0, 4.0, 14.0, 0.5), (13.0, 4.0, 2.0, 9.0)


def panels_and_boxes(kinds, frames=None):
    panels = [
        Panel("graph" if shape is None else "image", str(n), key=str(n), frame=frames[n] if frames else None)
        for n, (shape, _room) in enumerate(kinds)
    ]
    return panels, {str(n): Box(shape, room) for n, (shape, room) in enumerate(kinds)}


def sizes(rows) -> list[list[int]]:
    return [[len(cell) for cell in row.cells] for row in rows]


class ArrangementTests(unittest.TestCase):
    FOUR = [(1.0, BAR), (1.0, COLOR), (1.0, BAR), (None, GRAPH)]

    def test_windows_beside_each_other_keep_their_places(self) -> None:
        tiled = [(0, 0, 600, 600), (612, 0, 600, 600), (0, 640, 600, 600), (612, 640, 700, 480)]
        self.assertEqual(fp.rows_on_screen(tiled), [[[0], [1]], [[2], [3]]])
        beside_two = [(0, 0, 900, 1000), (920, 0, 600, 480), (920, 500, 600, 480)]
        self.assertEqual(fp.rows_on_screen(beside_two), [[[0], [1, 2]]])
        self.assertIsNone(fp.rows_on_screen([(30 * n, 30 * n, 600, 600) for n in range(4)]))  # one on another
        panels, boxes = panels_and_boxes(self.FOUR, tiled)
        self.assertEqual(sizes(fp.start_rows(panels, boxes, 86.0, 3.0, 220.0)), [[1, 1], [1, 1]])

    def test_a_heap_of_windows_is_filled_from_the_top_left(self) -> None:
        panels, boxes = panels_and_boxes(self.FOUR, [(30 * n, 30 * n, 600, 600) for n in range(4)])
        rows = fp.start_rows(panels, boxes, 86.0, 3.0, 220.0)
        self.assertEqual(sizes(rows), [[1, 1], [1, 1]])
        self.assertEqual([panel.key for row in rows for panel in row.panels()], ["0", "1", "2", "3"])
        many, boxes = panels_and_boxes([(1.0, BAR)] * 20)
        rows = fp.start_rows(many, boxes, 179.0, 3.0, 220.0)
        self.assertEqual(sum(len(row.panels()) for row in rows), 20)
        self.assertLessEqual(fp.solve(fp.boxes_of(rows, boxes), [None] * len(rows), 179.0, 3.0), 220.0)

    def test_random_pages_fill_the_width_and_keep_shapes_and_edges(self) -> None:
        rng = random.Random(1)
        checked = 0
        for _ in range(3000):
            rows = [
                [
                    [Box(rng.choice([1.0, 1.0, 0.75, 1.4, None]), rng.choice([AXES, BAR, COLOR, GRAPH])) for _k in range(rng.choice([1, 1, 1, 2]))]
                    for _c in range(rng.randint(1, 3))
                ]
                for _r in range(rng.randint(1, 3))
            ]
            heights = [rng.choice([None, None, rng.uniform(10, 80)]) if any(b.shape is None for c in row for b in c) else None for row in rows]
            width = rng.choice([86.0, 120.0, 180.0])
            height = fp.solve(rows, heights, width, 3.0)
            boxes = [box for row in rows for cell in row for box in cell]
            if not all(box.large_enough() for box in boxes):
                continue
            checked += 1
            for box in boxes:
                x, y, wide, high = box.area
                self.assertTrue(x > -1e-6 and y > -1e-6 and x + wide < width + 1e-6 and y + high < height + 1e-6)
                if box.shape:
                    self.assertAlmostEqual(box.place[2] / box.place[3], box.shape, places=9)
            for row in rows:
                for ends in ([cell[0].place[1] for cell in row], [cell[-1].place[1] + cell[-1].place[3] for cell in row]):
                    self.assertAlmostEqual(min(ends), max(ends), places=6)
                if any(box.shape is None for cell in row for box in cell):
                    self.assertAlmostEqual(max(box.place[0] + box.place[2] for box in row[-1]) + max(box.room[2] for box in row[-1]), width, places=6)
            for number, box in enumerate(boxes):
                for other in boxes[number + 1 :]:
                    self.assertTrue(QRectF(*box.area).adjusted(1e-6, 1e-6, -1e-6, -1e-6).intersected(QRectF(*other.area)).isEmpty())
        self.assertGreater(checked, 1500)

    def test_images_alike_stand_in_columns(self) -> None:
        rows = [[[Box(1.0, BAR)], [Box(1.0, COLOR)]], [[Box(1.0, AXES)], [Box(1.0, BAR)]]]
        fp.solve(rows, [None, None], 86.0, 3.0)
        for column in range(2):
            self.assertAlmostEqual(rows[0][column][0].place[0], rows[1][column][0].place[0])
            self.assertAlmostEqual(rows[0][column][0].place[2], rows[1][column][0].place[2])

    def test_one_image_on_a_wide_page_takes_half_of_it(self) -> None:
        box = Box(1.0, BAR)
        fp.solve([[[box]]], [None], 180.0, 3.0)
        self.assertAlmostEqual(box.place[2], 90.0)
        self.assertAlmostEqual(box.place[0], 45.0)

    def test_a_panel_let_go_anywhere_is_there_once(self) -> None:
        rng = random.Random(2)
        panels, _boxes = panels_and_boxes([(1.0, BAR)] * 6)
        rows = [Row([[panels[0]], [panels[1], panels[2]]]), Row([[panels[3]], [panels[4]], [panels[5]]])]
        for _ in range(2000):
            r = rng.randrange(len(rows))
            c = rng.randrange(len(rows[r].cells))
            where = rng.choice([("row", rng.randint(0, len(rows))), ("beside", r, rng.randint(0, len(rows[r].cells))), ("under", r, c, rng.randint(0, len(rows[r].cells[c])))])
            rows = fp.rows_with(rows, rng.choice(panels), where)
            self.assertEqual(sorted(panel.key for row in rows for panel in row.panels()), list("012345"))
            self.assertTrue(all(row.cells and all(row.cells) for row in rows))
        a, b, c = panels[:3]
        rows = [Row([[a], [b]]), Row([[c]])]
        self.assertEqual(fp.keys_of(fp.rows_with(rows, a, ("under", 1, 0, 1))), [[["1"]], [["2", "0"]]])
        self.assertEqual(fp.keys_of(fp.rows_with(rows, c, ("beside", 0, 1))), [[["0"], ["2"], ["1"]]])
        self.assertTrue(fp.same_rows(fp.rows_with(rows, a, ("beside", 0, 1)), rows))  # where it was

    def test_the_own_rows_come_back_at_their_width(self) -> None:
        panels, _boxes = panels_and_boxes([(1.0, BAR)] * 3)
        page = Page(width=179.0, rows=[Row([[panels[2]], [panels[0], panels[1]]])], by_hand=True)
        self.assertIsNone(fp.change_width(page, 86.0))  # athina arranges it
        page.rows, page.by_hand = [Row([[panel]]) for panel in panels], False
        kept = fp.change_width(page, 183.0)
        rows = fp.rearranged(kept, page.panels(), lambda _rows: True)
        self.assertEqual(fp.keys_of(rows), [[["2"], ["0", "1"]]])
        self.assertTrue(kept["by_hand"])
        self.assertEqual(fp.change_width(page, 180.0), {})  # nearly the same width


class RecordTests(unittest.TestCase):
    def test_a_page_comes_back_as_it_was(self) -> None:
        panel = Panel(
            "image", "i1", "scan", {"layer": 2, "display_state": {"levels": [0.0, 1.0]}}, scale="axes", bar_length=2.5, color_bar=True,
            words={"bar": "a & b"}, frame=(1.0, 2.0, 3.0, 4.0), graph="Graph", window="image:i1",
        )
        graph = Panel("graph", "p1", "C+", {}, legend=False, legend_place=(0.25, 1.0))
        page = Page(journals.JOURNALS[1], 120.0, [Row([[panel], [graph]], 33.0)], True, [{"width": 86.0, "rows": [[["x"]]], "heights": [None], "by_hand": True}], {"utc": "2026-12-23T10:00:00+00:00"})
        record = json.loads(json.dumps(page.record()))
        self.assertEqual(fp.page_from(record).record(), page.record())
        # What a newer athina keeps there is not lost.
        record["shadow"], record["rows"][0]["cells"][0][0]["tilt"] = 1, 2
        again = fp.page_from(record).record()
        self.assertEqual((again["shadow"], again["rows"][0]["cells"][0][0]["tilt"]), (1, 2))

    def test_a_damaged_page_is_no_error(self) -> None:
        for value in (None, [], {}, {"rows": 3}, {"rows": [None, {"cells": [None, [None, {"kind": "image"}]]}]}, {"width": "wide", "journal": {"name": "x"}}, {"other_widths": [1]}):
            page = fp.page_from(value)
            self.assertGreater(page.width, 0)
            fp.page_from(page.record())
        self.assertEqual(len(fp.page_from({"rows": [{"cells": [[{"kind": "image", "words": 3, "frame": "?"}]]}]}).panels()), 1)

    def test_letters(self) -> None:
        self.assertEqual([fp.letter(n) for n in (0, 1, 25, 26, 27)], ["(a)", "(b)", "(z)", "(aa)", "(ab)"])
        self.assertEqual((fp.letter(2, "A"), fp.letter(2, "a"), fp.letter(2, "")), ("C", "c", ""))
        panels, _boxes = panels_and_boxes([(1.0, BAR)] * 2)
        self.assertEqual(list(Page(rows=[Row([[panels[0]]])]).letters().values()), [""])  # a single one has none
        self.assertEqual(list(Page(rows=[Row([[panels[0]], [panels[1]]])]).letters().values()), ["(a)", "(b)"])


class JournalTests(unittest.TestCase):
    def setUp(self) -> None:
        for key in (journals.OWN_JOURNALS_KEY, journals.LAST_JOURNAL_KEY, journals.LAST_WIDTH_KEY):
            app_settings().remove(key)
            self.addCleanup(app_settings().remove, key)

    def test_the_list(self) -> None:
        self.assertEqual(journals.last_choice()[0].name, "Physical Review")
        self.assertEqual(journals.last_choice()[1], 86.0)
        for journal in journals.JOURNALS:
            self.assertEqual(journals.journal_from(json.loads(json.dumps(journal.record()))), journal)
            self.assertGreaterEqual(journal.least_line, 0.5)
        nature = journals.find_journal("nature")
        self.assertEqual((nature.letter_size, nature.bold_letters, nature.highest(89.0)), (8.0, True, 170.0))

    def test_own_entries(self) -> None:
        own = journals.Journal("Thesis", (journals.Width("", 150.0, None),), 9.0, "a")
        journals.keep_journal(own)
        journals.keep_journal(journals.Journal("thesis", (journals.Width("", 140.0, 200.0),), 10.0, "a"))
        self.assertEqual([one.name for one in journals.own_journals()], ["thesis"])
        self.assertEqual(journals.all_journals()[-1].widths[0].mm, 140.0)
        self.assertTrue(journals.is_own("Thesis"))
        journals.remember_choice(journals.find_journal("Thesis"), 100.0)
        self.assertEqual((journals.last_choice()[0].name, journals.last_choice()[1]), ("thesis", 100.0))
        journals.forget_journal("Thesis")
        self.assertEqual(journals.last_choice()[0].name, "Physical Review")
        app_settings().setValue(journals.OWN_JOURNALS_KEY, "{not json")
        self.assertEqual(journals.own_journals(), [])


class NumberTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_numbers_have_the_digits_that_tell_them_apart(self) -> None:
        self.assertEqual(number_texts([-0.1, -0.05, 0.0, 0.05], 0.05), ["−0.10", "−0.05", "0", "0.05"])
        self.assertEqual(number_texts([0.25, 0.5], 0.25), ["0.25", "0.50"])
        self.assertEqual(number_texts([10000, 20000], 10000), ["10000", "20000"])
        self.assertEqual(number_texts([1e6, 1.5e6, -2e6], 5e5), ["10⁶", "1.5×10⁶", "−2×10⁶"])
        self.assertEqual(number_texts([2e-7], 1e-7), ["2×10⁻⁷"])
        self.assertEqual(number_texts([12345600, 12345605, 12345610], 5), ["12345600", "12345605", "12345610"])
        # A power of ten only where it makes the number shorter, and never ×10⁰.
        self.assertEqual(number_texts([1.000001, 1.000002], 1e-6), ["1.000001", "1.000002"])
        self.assertEqual(number_texts([1.234e6, 1.235e6], 1e3), ["1.234×10⁶", "1.235×10⁶"])

    def test_a_narrow_range_of_large_values(self) -> None:
        axis = Axis(1000005.0, 1000000.0)
        self.assertEqual(axis.factor, "")
        texts = [text for _place, text in axis.ticks(200.0, upright=True)[1]]
        self.assertEqual(texts, ["1000005", "1000004", "1000003", "1000002", "1000001", "1000000"])
        self.assertEqual(range_texts(1e6, 1e6 + 5), ("1000000", "1000005"))
        self.assertEqual(range_texts(0.0, 1234.5678), ("0", "1234.57"))
        self.assertEqual(range_texts(2.0, 2.0), ("2", "2"))

    def test_a_length_has_the_unit_that_reads_well(self) -> None:
        for length, unit, text in (
            (2e-7, "m", "200 nm"), (5e-6, "m", "5 µm"), (2e-4, "m", "200 µm"), (2.0, "µm", "2 µm"), (0.5, "µm", "0.5 µm"),
            (5000.0, "nm", "5 µm"), (0.02, "µm", "20 nm"), (5000.0, "px", "5000 px"), (2e-7, "", "2e-07"),
        ):
            self.assertEqual(length_text(length, unit), text)

    def test_a_line_cut_at_a_frame_keeps_its_slope(self) -> None:
        frame, rng = (0.0, 0.0, 100.0, 60.0), np.random.default_rng(3)
        for scale in (50.0, 1e4, 1e9):
            x, y = 50 + scale * rng.normal(size=400), 30 + scale * rng.normal(size=400)
            y[::17] = np.nan
            cut_x, cut_y = cut_line(x, y, frame)
            there = np.isfinite(cut_x)
            self.assertTrue(np.all((cut_x[there] > -0.01) & (cut_x[there] < 100.01) & (cut_y[there] > -0.01) & (cut_y[there] < 60.01)))
            # As long as what fine steps along the whole line find inside.
            share = np.linspace(0.0, 1.0, 20001)[:, None]
            wide, high = x[:-1] + share * np.diff(x), y[:-1] + share * np.diff(y)
            with np.errstate(invalid="ignore"):
                inside = (wide >= 0) & (wide <= 100) & (high >= 0) & (high <= 60)
            lengths = np.nan_to_num(np.hypot(np.diff(x), np.diff(y)))
            if scale < 1e3:
                self.assertAlmostEqual(np.nansum(np.hypot(np.diff(cut_x), np.diff(cut_y))), float((inside.mean(axis=0) * lengths).sum()), delta=5.0)
        x, y = np.array([0.0, 100.0]), np.array([-1e6, 3e6])
        cut_x, cut_y = cut_line(x, y, frame)
        np.testing.assert_allclose(cut_x[np.isfinite(cut_x)], [25.0, 25.0015])
        whole = cut_line(np.array([1.0, 2.0, np.nan, 5.0]), np.array([1.0, 2.0, 3.0, 5.0]), frame)
        np.testing.assert_array_equal(whole[0], [1.0, 2.0, np.nan, 5.0])
        # An area much larger than the frame fills it.
        corners = cut_area(np.array([-1e9, 1e9, 1e9, -1e9]), np.array([-1e9, -1e9, 1e9, 1e9]), frame)
        area = 0.5 * abs(np.dot(corners[0], np.roll(corners[1], 1)) - np.dot(corners[1], np.roll(corners[0], 1)))
        self.assertAlmostEqual(area, 6000.0)
        self.assertEqual(len(cut_area(np.array([200.0, 300.0, 300.0]), np.array([0.0, 0.0, 9.0]), frame)[0]), 0)

    def test_a_color_bars_small_and_large_values_have_a_power_of_ten(self) -> None:
        for low, high, factor in ((-3e-12, 3e-12, "(×10⁻¹²)"), (0.0, 5e7, "(×10⁷)"), (0.0, 50000.0, "")):
            axis = Axis(high, low)
            self.assertEqual(axis.factor, factor)
            _marks, numbers = axis.ticks(140.0, upright=True)
            for place, text in numbers:
                value = float(text.replace("−", "-"))
                exponent = {"(×10⁻¹²)": -12, "(×10⁷)": 7, "": 0}[factor]
                self.assertAlmostEqual(place, 140.0 * (high - value * 10.0**exponent) / (high - low), places=4)

    def test_the_numbers_of_an_axis_have_equal_digits(self) -> None:
        for low, high, length in ((0.0, 0.036, 200.0), (0.0, 1.0, 400.0), (-2.6, 2.6, 300.0)):
            _marks, numbers = Axis(low, high).ticks(length, upright=True)
            digits = {len(text.partition(".")[2]) for _place, text in numbers if text != "0"}
            self.assertEqual(len(digits), 1, numbers)
            for place, text in numbers:
                self.assertAlmostEqual(low + place / length * (high - low), float(text.replace("−", "-")), places=9)

    def test_numbers_do_not_lie_on_each_other(self) -> None:
        for low, high in ((698.0, 736.0), (0.0, 1.0), (123456.1, 123456.9), (-1e5, 1e5)):
            for length in (40.0, 80.0, 150.0, 700.0):
                _marks, numbers = Axis(low, high).ticks(length, upright=False)
                self.assertTrue(numbers)
                from pyathina.figure_panels import text_width

                ends = [(place - text_width(text) / 2, place + text_width(text) / 2) for place, text in numbers]
                self.assertTrue(all(b[0] > a[1] for a, b in zip(ends, ends[1:])), (low, high, length, numbers))


class LogNumberTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_log_axis_between_two_ticks_has_numbers(self) -> None:
        source = pg.AxisItem("left")
        source.logMode = True
        marks, numbers = Axis(3.28, 3.05, source).ticks(200.0, upright=True)
        self.assertEqual([text for _place, text in numbers], ["1800", "1600", "1400", "1200"])
        self.assertEqual([place for place, _level in marks], [place for place, _text in numbers])
        rng = random.Random(4)
        for _number in range(1500):
            low, length = rng.uniform(-8.0, 8.0), rng.uniform(60.0, 400.0)
            high = low + 10.0 ** rng.uniform(-2.0, 1.2)
            start, end = (low, high) if rng.random() < 0.5 else (high, low)
            _marks, numbers = Axis(start, end, source).ticks(length, upright=True)
            self.assertTrue(numbers, (start, end, length))
            for place, text in numbers:
                power = re.fullmatch(r"(?:([\d.]+)×)?10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", text)
                if power:
                    value = float(power[1] or 1.0) * 10.0 ** int(power[2].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")))
                else:
                    value = float(text)
                self.assertAlmostEqual(start + (end - start) * place / length, np.log10(value), delta=1e-6)

    def test_an_axis_without_numbers_is_said(self) -> None:
        panel, view = graph_panel(), pg.ViewBox(enableMenu=False)
        view.setRange(xRange=(700.0, 730.0), yRange=(0.0, 1.0), padding=0.0)
        axes = {key: pg.AxisItem(key) for key in ("left", "bottom")}
        axes["left"].setTicks([[]])
        page = Page(journals.JOURNALS[0], 86.0, [Row([[Panel("graph", "a", key="a")]])])
        laid = files.lay_out(page, {"a": GraphPanel(panel.curves, view, axes, {})})
        self.assertIn("an axis has no numbers: show more of it", laid.panels[0].drawn.notes)


def image_window(data, *, x=None, y=None, unit="µm", name="image", levels=(0.0, 1.0), colors="viridis", stack_z=None):
    data = np.asarray(data, dtype=float)
    data = data if data.ndim == 3 else data[None]
    x = 0.1 * np.arange(data.shape[2]) if x is None else x
    y = 0.1 * np.arange(data.shape[1]) if y is None else y
    array = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": np.arange(len(data), dtype=float), "y": y, "x": x})
    for axis in "xy":
        array.coords[axis].attrs.update(long_name=axis, units=unit)
    window = StackDisplayWindow("item", ImageStack.from_xarray(array, name=name), name, None, own_drawing=[])
    window.viewer.hist.gradient.loadPreset(colors)
    window.viewer.hist.setLevels(*levels)
    window.viewer.ci.setGeometry(QRectF(0, 0, 600, 600))
    return window


def panel_of(window, quantity="Quantity (a.u.)") -> ImagePanel:
    return ImagePanel(window, {"plot": [600.0, 600.0, 1.0]}, quantity)


def graph_panel(curves=None, **style) -> GraphPanel:
    x = np.linspace(700.0, 730.0, 301)
    curves = curves if curves is not None else [("C+", "#c62828", 1000 + 3000 * np.exp(-((x - 708) ** 2))), ("C−", "#1565c0", 1000 + 2000 * np.exp(-((x - 708) ** 2)))]
    view = pg.ViewBox(enableMenu=False)
    view.setRange(xRange=(700.0, 730.0), yRange=(500.0, 4500.0), padding=0.0)
    left, bottom = pg.AxisItem("left"), pg.AxisItem("bottom")
    left.setLabel("Intensity (counts)")
    bottom.setLabel("Photon energy (eV)")
    made = [Curve(f"curve:{n}", name, x, y, ProfileCurveStyle(color=color, **style)) for n, (name, color, y) in enumerate(curves)]
    return GraphPanel(made, view, {"left": left, "bottom": bottom}, {})


class FileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        configure_plot_theme()  # as the main window: images by rows

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def window(self, *args, **kwargs):
        window = image_window(*args, **kwargs)
        self.addCleanup(dispose, window)
        return window

    def laid(self, contents, *, journal=journals.JOURNALS[0], width=None, rows=None, **options):
        panels = {key: Panel(content.kind, key, key, key=key, **options) for key, content in contents.items()}
        page = Page(journal, width or journal.widths[0].mm)
        page.rows = [Row([[panels[key]] for key in row]) for row in (rows or [list(contents)])]
        return files.lay_out(page, contents)

    def two(self, **kwargs):
        rng = np.random.default_rng(0)
        window = self.window(rng.random((40, 40)))
        return self.laid({"a": panel_of(window), "b": graph_panel()}, **kwargs)

    def test_every_file_has_the_size_the_page_says(self) -> None:
        for journal, width in ((journals.JOURNALS[0], 86.0), (journals.JOURNALS[1], 183.0), (journals.JOURNALS[0], 99.2)):
            laid = self.two(journal=journal, width=width)
            pdf = files.write_page(laid, self.folder / "f.pdf", "PDF").read_bytes()
            box = [float(value) for value in re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf).groups()]
            self.assertAlmostEqual(box[0] / MM, width, places=4)
            self.assertAlmostEqual(box[1] / MM, laid.height, places=4)
            svg = ElementTree.parse(files.write_page(laid, self.folder / "f.svg", "SVG")).getroot()
            self.assertAlmostEqual(float(svg.get("width").removesuffix("mm")), width, places=4)
            self.assertAlmostEqual(float(svg.get("height").removesuffix("mm")), laid.height, places=4)
            self.assertAlmostEqual(float(svg.get("viewBox").split()[2]), width * MM, places=3)
            for dpi in (300.0, 600.0):
                image = QImage(str(files.write_page(laid, self.folder / "f.png", "PNG", dpi=dpi)))
                self.assertEqual((image.width(), image.height()), (round(width / 25.4 * dpi), round(laid.height / 25.4 * dpi)))
                self.assertAlmostEqual(image.dotsPerMeterX() * 0.0254, dpi, delta=0.05)
                self.assertFalse(image.hasAlphaChannel())
                with tifffile.TiffFile(files.write_page(laid, self.folder / "f.tif", "TIFF", dpi=dpi)) as tiff:
                    page = tiff.pages[0]
                    self.assertEqual(page.shape, (image.height(), image.width(), 3))
                    self.assertEqual(page.tags["XResolution"].value[0] / page.tags["XResolution"].value[1], dpi)
                    self.assertTrue(np.array_equal(page.asarray(), qimage_rgb_array(image)))

    def _text_and_lines_of_svg(self, path) -> tuple[list[tuple[str, float]], list[float]]:
        """(text, points) and the widths of all lines, points."""
        root = ElementTree.parse(path).getroot()
        texts, lines = [], []

        def walk(node, scale: float, stroke: float | None) -> None:
            tag = node.tag.rpartition("}")[2]
            if tag in ("defs", "clipPath"):
                return
            found = re.match(r"matrix\(([^,]+),([^,]+),", node.get("transform", ""))
            if found:
                scale *= float(np.hypot(float(found[1]), float(found[2])))
            if node.get("stroke") == "none":
                stroke = None
            elif node.get("stroke") or node.get("stroke-width"):
                stroke = float(node.get("stroke-width", 1.0))
            if tag == "text":
                texts.append(("".join(node.itertext()).strip(), float(node.get("font-size")) * scale))
            elif tag in ("path", "polyline", "line", "polygon", "rect", "circle", "ellipse") and stroke is not None:
                lines.append(stroke * scale)
            for child in node:
                walk(child, scale, stroke)

        walk(root, 1.0, None)
        return texts, lines

    def test_text_has_one_size_and_no_line_is_too_thin(self) -> None:
        window = self.window(np.random.default_rng(0).random((40, 40)))
        layer = window.viewer.drawing_layer
        layer.add_record({"kind": "text", "pin": "image", "points": [[1.0, 1.0]], "text": "note", "style": {"font_size": 40.0}})
        layer.add_record({"kind": "line", "pin": "image", "points": [[1.0, 1.0], [2.0, 2.0]], "style": {"line_width": 1.0, "arrow_end": True}})
        contents = {"a": panel_of(window), "b": graph_panel(width=0.5)}
        for journal, letter in ((journals.JOURNALS[0], 8.0), (journals.JOURNALS[1], 8.0)):
            laid = self.laid(contents, journal=journal, width=journal.widths[1].mm)
            path = files.write_page(laid, self.folder / "f.svg", "SVG")
            texts, lines = self._text_and_lines_of_svg(path)
            letters = {text: size for text, size in texts if text in ("(a)", "(b)", "a", "b")}
            self.assertEqual(len(letters), 2)
            for size in letters.values():
                self.assertAlmostEqual(size, letter, places=3)
            rest = [(text, size) for text, size in texts if text not in letters]
            self.assertIn("Photon energy (eV)", dict(rest))  # whole words
            self.assertIn("note", dict(rest))
            for text, size in rest:
                self.assertAlmostEqual(size, journal.text, places=3, msg=text)
            self.assertGreaterEqual(min(lines), 0.4999)
            # The PDF: the same sizes, and its table of objects is right.
            pdf = files.write_page(laid, self.folder / "f.pdf", "PDF", about="(a) µm").read_bytes()
            self._check_table(pdf)
            content = self._content(pdf)
            scale = float(re.search(rb"/F\d+ 12 Tf", content) is not None and laid.unit * MM)
            self.assertEqual(set(re.findall(rb"/F\d+ ([\d.]+) Tf", content)), {b"12"})
            self.assertAlmostEqual(12.0 * scale, journal.text, places=6)

    def _check_table(self, pdf: bytes) -> None:
        start = int(re.search(rb"startxref\s+(\d+)", pdf).group(1))
        self.assertTrue(pdf[start:].startswith(b"xref"))
        offsets = [int(value) for value in re.findall(rb"(\d{10}) \d{5} n", pdf[start:])]
        self.assertGreater(len(offsets), 10)
        for number, offset in enumerate(offsets, 1):
            self.assertTrue(pdf[offset:].startswith(b"%d 0 obj" % number), number)

    @staticmethod
    def _content(pdf: bytes) -> bytes:
        for found in re.finditer(rb"stream\r?\n", pdf):
            try:
                content = zlib.decompressobj().decompress(pdf[found.end():])
            except zlib.error:
                continue
            if b" Tf" in content:
                return content
        raise AssertionError("no page in the file")

    def test_a_pdf_holds_whole_lines_of_text(self) -> None:
        try:
            from PyQt6.QtPdf import QPdfDocument
        except ImportError:
            self.skipTest("this PyQt has no QtPdf")
        path = files.write_page(self.two(), self.folder / "f.pdf", "PDF", title="Figure 1", about="(a) scan")
        document = QPdfDocument(None)
        self.addCleanup(document.close)
        self.assertEqual(document.load(str(path)), QPdfDocument.Error.None_)
        text = document.getAllText(0).text()
        for words in ("Photon energy (eV)", "Intensity (counts)", "Quantity (a.u.)", "(a)", "C+", "710"):
            self.assertIn(words, text)
        self.assertEqual(document.metaData(QPdfDocument.MetaDataField.Subject), "(a) scan")
        self.assertEqual(document.metaData(QPdfDocument.MetaDataField.Title), "Figure 1")

    def test_the_pdf_shows_what_the_bitmap_shows(self) -> None:
        try:
            from PyQt6.QtCore import QSize
            from PyQt6.QtPdf import QPdfDocument
        except ImportError:
            self.skipTest("this PyQt has no QtPdf")
        laid = self.two()
        path = files.write_page(laid, self.folder / "f.pdf", "PDF")
        document = QPdfDocument(None)
        self.addCleanup(document.close)
        document.load(str(path))
        expected = files.bitmap(laid, 200.0)
        page = QImage(expected.size(), QImage.Format.Format_RGB32)
        page.fill(0xFFFFFFFF)
        from PyQt6.QtGui import QPainter

        painter = QPainter(page)
        painter.drawImage(0, 0, document.render(0, QSize(expected.width(), expected.height())))
        painter.end()
        a, b = (qimage_rgb_array(image).astype(float) for image in (expected, page))
        plain = np.abs(255.0 - a).mean()
        self.assertLess(np.abs(a - b).mean(), 0.12 * plain)

    def test_the_pixels_have_the_colors_of_the_window(self) -> None:
        """Also of an image whose axes run from high to low, and zoomed in."""
        data = np.random.default_rng(3).random((11, 17))
        up, down = 0.5 * np.arange(17.0), 0.5 * np.arange(11.0)
        for x, y in ((up, down), (up[::-1], down), (up, down[::-1]), (up[::-1], down[::-1])):
            for area in (None, QRectF(1.1, 0.7, 4.3, 3.1)):
                window = self.window(data, x=x.copy(), y=y.copy(), levels=(0.1, 0.8))
                view = window.viewer.plot.vb
                view.setRange(rect=area or window.viewer._image_rect().normalized(), padding=0.0)
                laid = self.laid({"a": panel_of(window)}, scale="none", color_bar=False)
                for dpi in (300.0, 600.0):
                    picture = qimage_rgb_array(files.bitmap(laid, dpi))
                    lut = window.viewer.hist.getLookupTable(n=512, alpha=False)
                    left, top, wide, high = (value * dpi / 25.4 for value in laid.panels[0].box.place)
                    seen = view.viewRect()
                    for row, column in ((r, c) for r in range(11) for c in range(17)):
                        # Where the middle of the pixel is on the page: x to the right, y downwards.
                        px = left + (x[column] - seen.left()) / seen.width() * wide
                        py = top + (y[row] - seen.top()) / seen.height() * high
                        if not (left + 2 < px < left + wide - 2 and top + 2 < py < top + high - 2):
                            continue
                        index = int(np.clip((data[row, column] - 0.1) / 0.7 * len(lut), 0, len(lut) - 1))
                        near = lut[max(0, index - 1) : index + 2]
                        color = picture[int(py), int(px)].astype(int)
                        self.assertTrue((np.abs(near.astype(int) - color).max(axis=1) <= 1).any(), (row, column, color))

    def test_the_window_itself_shows_the_same_colors(self) -> None:
        window = self.window(np.random.default_rng(4).random((8, 8)))
        item = window.viewer.image_item
        item.render()
        shown = qimage_rgb_array(item.qimage)
        laid = self.laid({"a": panel_of(window)}, scale="none", color_bar=False)
        picture = qimage_rgb_array(files.bitmap(laid, 600.0))
        left, top, wide, high = (value * 600.0 / 25.4 for value in laid.panels[0].box.place)
        for row in range(8):
            for column in range(8):
                block = picture[int(top + (row + 0.15) * high / 8) : int(top + (row + 0.85) * high / 8), int(left + (column + 0.15) * wide / 8) : int(left + (column + 0.85) * wide / 8)]
                self.assertTrue((block == shown[row, column]).all())  # a sharp block, no smearing

    def test_pixels_without_a_value_are_white(self) -> None:
        data = np.zeros((4, 4))
        data[1, 1] = np.nan
        laid = self.laid({"a": panel_of(self.window(data, colors="grey"))}, scale="none", color_bar=False)
        left, top, wide, high = (value * 300.0 / 25.4 for value in laid.panels[0].box.place)
        picture = qimage_rgb_array(files.bitmap(laid, 300.0))
        middle = picture[int(top + 0.375 * high), int(left + 0.375 * wide)], picture[int(top + 0.625 * high), int(left + 0.375 * wide)]
        self.assertEqual([tuple(color) for color in middle], [(255, 255, 255), (0, 0, 0)])

    def test_the_scale_bar_is_as_long_as_it_says(self) -> None:
        window = self.window(np.zeros((50, 50)), levels=(0.0, 1.0), colors="grey")  # black, 5 µm wide
        for own, zoom in ((None, None), (2.0, None), (0.5, QRectF(1.0, 1.0, 2.5, 2.5))):
            view = window.viewer.plot.vb
            view.setRange(rect=zoom or window.viewer._image_rect(), padding=0.0)
            window.viewer.drawing_layer.set_records([])
            if own:
                window.viewer.drawing_layer.add_scale_bar(own)
            for width in (86.0, 57.0):
                laid = self.laid({"a": panel_of(window)}, width=width, color_bar=False)
                one = laid.panels[0]
                self.assertEqual(one.drawn.notes, [])
                length = one.drawn.bar_length
                self.assertEqual(length, own or 1.0)
                dpi = 600.0
                picture = qimage_rgb_array(files.bitmap(laid, dpi))
                bar = one.drawn.bars[0]
                x, y = one.box.place[:2]
                middle = (y + (bar.bottom() - laid.sizes.line - 0.5 * laid.sizes.scale_bar) * laid.unit) * dpi / 25.4
                row = picture[int(middle)]
                white = np.flatnonzero(row[int(x * dpi / 25.4) + 2 : int((x + one.box.place[2]) * dpi / 25.4) - 2].min(axis=1) > 200)
                seen = view.viewRect().width() if zoom else 5.0
                self.assertAlmostEqual(len(white), length / seen * one.box.place[2] * dpi / 25.4, delta=1.6)
                self.assertEqual(white[-1] - white[0] + 1, len(white))  # one bar

    def test_a_scale_bar_across_the_images_edge_in_the_window_is_whole(self) -> None:
        # The page ends at the image's edge: the rest of the bar was cut off.
        window = self.window(np.zeros((50, 50)), levels=(0.0, 1.0), colors="grey")  # 5 µm wide
        view, layer = window.viewer.plot.vb, window.viewer.drawing_layer
        view.setRange(rect=QRectF(-3.0, -3.0, 11.0, 11.0), padding=0.0)
        for middle in ((0.2, 2.5), (4.7, 2.5), (2.5, 4.8)):
            place = layer.from_screen(layer.to_screen(middle, "image"), "window")
            layer.set_records([{
                "id": "bar", "kind": "scalebar", "pin": "window", "points": [place], "anchor": [0.5, 0.5], "length": 2.0, "style": {},
            }])
            one = self.laid({"a": panel_of(window)}, color_bar=False).panels[0]
            [bar] = one.drawn.bars
            with self.subTest(middle=middle):
                self.assertTrue(QRectF(0.0, 0.0, one.drawn.width, one.drawn.height).adjusted(-0.01, -0.01, 0.01, 0.01).contains(bar))
                self.assertEqual(one.drawn.notes, [])

    def test_the_pages_own_scale_bar_keeps_clear_of_a_text_beside_empty_space_too(self) -> None:
        # With empty space beside the image in the window it was looked for in
        # another place than it stood, and covered the text in its corner.
        window = self.window(np.zeros((50, 50)), levels=(0.0, 1.0), colors="grey")  # 5 µm wide
        window.viewer.drawing_layer.set_records([
            {"id": "text", "kind": "text", "pin": "image", "points": [[3.4, 4.5]], "text": "Fe domain", "style": {}},
        ])
        for seen in (window.viewer._image_rect(), QRectF(-3.0, -3.0, 11.0, 11.0), QRectF(0.0, 0.0, 12.0, 12.0)):
            window.viewer.plot.vb.setRange(rect=seen, padding=0.0)
            one = self.laid({"a": panel_of(window)}, color_bar=False).panels[0]
            with self.subTest(seen=seen):
                [bar] = one.drawn.bars
                self.assertLess(bar.center().x(), 0.5 * one.drawn.width)  # the lower left corner is free
                self.assertGreater(bar.center().y(), 0.5 * one.drawn.height)
                self.assertEqual(one.drawn.notes, [])

    def test_the_color_bar_has_the_images_colors_and_its_range(self) -> None:
        window = self.window(np.random.default_rng(0).random((20, 20)), levels=(-0.1, 0.1), colors="viridis")
        laid = self.laid({"a": panel_of(window)})
        one, dpi = laid.panels[0], 600.0
        self.assertTrue(one.choices.color_bar)
        picture = qimage_rgb_array(files.bitmap(laid, dpi))
        lut = window.viewer.hist.getLookupTable(n=512, alpha=False).astype(int)
        x, y, wide, high = one.box.place
        column = int((x + wide + (6.0 + 3.5) * laid.unit) * dpi / 25.4)
        for fraction in np.linspace(0.02, 0.98, 25):  # from the top: the highest value
            color = picture[int((y + fraction * high) * dpi / 25.4), column].astype(int)
            index = int((1.0 - fraction) * len(lut))
            self.assertLessEqual(np.abs(lut[max(0, index - 3) : index + 4] - color).max(axis=1).min(), 3)
        _marks, numbers = Axis(0.1, -0.1).ticks(100.0, upright=True)
        self.assertEqual(numbers[0], (0.0, "0.10"))
        self.assertEqual(numbers[-1][1], "−0.10")
        self.assertAlmostEqual(numbers[-1][0], 100.0)

    def test_a_curve_goes_through_its_points(self) -> None:
        x = np.array([700.0, 710.0, 720.0, 730.0])
        y = np.array([1000.0, 4000.0, 2000.0, 3000.0])
        content = graph_panel([("one", "#ff0000", np.interp(np.linspace(700.0, 730.0, 301), x, y))])
        laid = self.laid({"a": content})
        dpi, one = 600.0, laid.panels[0]
        picture = qimage_rgb_array(files.bitmap(laid, dpi)).astype(int)
        red = (picture[:, :, 0] > 200) & (picture[:, :, 1] < 80)
        left, top, wide, high = one.box.place
        for value_x, value_y in ((705.0, 2500.0), (715.0, 3000.0), (725.0, 2500.0)):
            column = int((left + (value_x - 700.0) / 30.0 * wide) * dpi / 25.4)
            rows = np.flatnonzero(red[:, column])
            self.assertAlmostEqual(rows.mean(), (top + (4500.0 - value_y) / 4000.0 * high) * dpi / 25.4, delta=2.0)
        # One point wide: measured across a level part of another curve.
        flat = self.laid({"a": graph_panel([("flat", "#ff0000", np.full(301, 2000.0))])})
        picture = qimage_rgb_array(files.bitmap(flat, 1200.0)).astype(int)
        top, high = (value * 1200.0 / 25.4 for value in flat.panels[0].box.place[1::2])
        middle = picture[int(top) : int(top + 0.9 * high), picture.shape[1] // 2]
        self.assertAlmostEqual(((255 - middle[:, 1]) / 255.0).sum() / 1200.0 * 72.0, 1.0, delta=0.12)

    def test_a_curve_zoomed_onto_its_zero_crosses_there(self) -> None:
        # Steps of 2 eV, from −1e6 to 3e6: through zero at 704.5 eV.
        view = pg.ViewBox(enableMenu=False)
        view.setRange(xRange=(700.0, 710.0), yRange=(-1000.0, 1000.0), padding=0.0)
        x, y = np.arange(700.0, 711.0, 2.0), np.array([-1e6, -1e6, -1e6, 3e6, 3e6, 3e6])
        for fill in (False, True):
            style = ProfileCurveStyle(color="#ff0000", fill_enabled=fill, fill_color="#0000ff", fill_opacity=1.0)
            content = GraphPanel([Curve("c", "c", x, y, style)], view, {"left": pg.AxisItem("left"), "bottom": pg.AxisItem("bottom")}, {})
            laid = self.laid({"a": content})
            one, dots = laid.panels[0], 600.0 / 25.4
            self.assertEqual(one.drawn.notes, [])
            picture = qimage_rgb_array(files.bitmap(laid, 600.0)).astype(int)
            left, top, wide, high = one.box.place
            row = picture[int((top + 0.45 * high) * dots)]
            red = np.flatnonzero((row[:, 0] > 200) & (row[:, 1] < 90) & (row[:, 2] < 90))
            self.assertAlmostEqual(700.0 + 10.0 * (red.mean() / dots - left) / wide, 704.5, delta=0.02)
            if fill:  # up to the zero line, at the right of the crossing
                self.assertEqual(tuple(row[int((left + 0.7 * wide) * dots)]), (0, 0, 255))
                self.assertEqual(tuple(row[int((left + 0.3 * wide) * dots)]), (255, 255, 255))

    def test_a_fill_goes_to_the_low_end_of_a_log_axis(self) -> None:
        # A level curve in the middle: below it blue; above it where y runs down.
        x = np.linspace(0.0, 1.0, 11)
        style = ProfileCurveStyle(color="#ff0000", fill_enabled=True, fill_color="#0000ff", fill_opacity=1.0)
        for inverted in (False, True):
            view = pg.ViewBox(enableMenu=False)
            view.setRange(xRange=(0.0, 1.0), yRange=(1.0, 5.0), padding=0.0)
            view.invertY(inverted)
            axis = pg.AxisItem("left")
            axis.setLogMode(True)
            content = GraphPanel([Curve("c", "c", x, np.full(11, 3.0), style)], view, {"left": axis, "bottom": pg.AxisItem("bottom")}, {})
            laid = self.laid({"a": content})
            picture, dots = qimage_rgb_array(files.bitmap(laid, 300.0)), 300.0 / 25.4
            left, top, wide, high = laid.panels[0].box.place
            low, far = (tuple(picture[int((top + share * high) * dots), int((left + 0.5 * wide) * dots)]) for share in ((0.25, 0.75) if inverted else (0.75, 0.25)))
            self.assertEqual((low, far), ((0, 0, 255), (255, 255, 255)), f"inverted: {inverted}")

    def test_exponents_are_digits_of_the_font(self) -> None:
        view = pg.ViewBox(enableMenu=False)
        view.setRange(xRange=(0.0, 1.0), yRange=(-12.0, -7.0), padding=0.0)
        left = pg.AxisItem("left")
        left.setLogMode(True)
        x = np.linspace(0.0, 1.0, 11)
        content = GraphPanel([Curve("c", "c", x, -12.0 + 5.0 * x, ProfileCurveStyle())], view, {"left": left, "bottom": pg.AxisItem("bottom")}, {})
        laid = self.laid({"a": content}, journal=journals.find_journal("Elsevier"))
        steps = laid.panels[0].drawn.around.steps
        self.assertFalse(any(set("⁰¹²³⁴⁵⁶⁷⁸⁹⁻") & set(step[-1]) for step in steps if step[0] == "drawText"))
        raised = [n for n, step in enumerate(steps) if step[0] == "scale"]
        self.assertTrue(raised)
        for n in raised:
            self.assertGreaterEqual(steps[n][1] * laid.page.journal.text, 6.0 - 1e-9)  # points
            self.assertTrue(steps[n + 1][-1].startswith("−"))
        self.assertEqual(files.pdf_file(laid).count(b"/FontFile2"), 1)

    def test_a_long_title_does_not_reach_the_letter(self) -> None:
        name = "Total electron yield divided by the current of the storage ring and corrected for the background"
        for width in (86.0, 179.0):
            for words in range(1, 16):
                laid = self.laid({"a": graph_panel(), "b": graph_panel()}, width=width, words={"left": " ".join(name.split()[:words])})
                for one in laid.panels:
                    title = one.drawn.words["left"]
                    top, start = one.box.place[1] + title.top() * laid.unit, one.box.place[0] + title.left() * laid.unit
                    beside = start > one.letter_at[0] + files._letter_size(laid.page)[2]
                    self.assertTrue(beside or top >= one.letter_at[1], (width, words, top, one.letter_at))

    def test_a_legend_in_columns_and_names_without_room(self) -> None:
        x = np.linspace(700, 730, 301)
        for names, columns in ((5, 1), (9, 2)):
            curves = [(f"c{n}", "#ff0000", 1000.0 + 300 * n + 0 * x) for n in range(names)]
            laid = self.laid({"a": graph_panel(curves)}, width=57.0)
            drawn = laid.panels[0].drawn
            places = [drawn.words[f"curve:{n}"] for n in range(names)]
            self.assertEqual(len({round(place.left(), 3) for place in places}), columns)
            for place in places:
                self.assertLessEqual(place.bottom(), drawn.height)
                self.assertTrue(drawn.legend.adjusted(-0.1, -0.1, 0.1, 0.1).contains(place))
            self.assertFalse(any("no room" in note for note in drawn.notes))
        curves = [(f"a long name of curve {n}", "#ff0000", 1000.0 + 300 * n + 0 * x) for n in range(12)]
        drawn = self.laid({"a": graph_panel(curves)}, width=57.0).panels[0].drawn
        shown = [key for key in drawn.words if key.startswith("curve")]
        note = next(note for note in drawn.notes if "no room" in note)
        self.assertLess(len(shown), 12)
        self.assertIn(f"“a long name of curve {len(shown)}”", note)

    def test_words_on_each_other_are_said_and_the_scale_bar_goes_elsewhere(self) -> None:
        window = self.window(np.zeros((128, 128)))
        style = {"fill_color": "#ffffff", "fill_opacity": 0.9}
        layer = window.viewer.drawing_layer

        def draw(*texts) -> None:
            layer.set_records([])
            for x, y, text in texts:
                layer.add_record({"kind": "text", "points": [[x, y]], "pin": "image", "text": text, "style": style})

        apart = {}
        for texts in ((), ((10.0, 11.5, "dust"),), ((10.0, 11.5, "dust"), (0.5, 11.5, "dirt"))):
            draw(*texts)
            one = self.laid({"a": panel_of(window)}, width=40.0).panels[0]
            self.assertEqual([note for note in one.drawn.notes if "cover" in note], [])
            bar, whole = one.drawn.bars[0], QRectF(0.0, 0.0, one.drawn.width, one.drawn.height)
            self.assertTrue(whole.contains(bar))
            apart[len(texts)] = bar.center().x() > whole.center().x(), bar.center().y() > whole.center().y()
        self.assertEqual(apart, {0: (True, True), 1: (False, True), 2: (True, False)})
        draw((1.0, 1.0, "vortex"), (1.0, 2.1, "antivortex"))
        self.assertEqual(self.laid({"a": panel_of(window)}, width=179.0).panels[0].drawn.notes, [])
        self.assertIn("“vortex” and “antivortex” cover each other", self.laid({"a": panel_of(window)}, width=30.0).panels[0].drawn.notes)
        draw((10.0, 11.5, "dust"))
        layer.add_scale_bar(3.0)  # the user's own stays where it is
        record = next(record for record in layer.records() if record["kind"] == "scalebar")
        layer.set_records([*(one for one in layer.records() if one is not record), {**record, "pin": "image", "anchor": [1.0, 0.5], "points": [[12.0, 12.2]]}])
        notes = self.laid({"a": panel_of(window)}, width=40.0).panels[0].drawn.notes
        self.assertTrue(any("“dust”" in note and "the scale bar" in note for note in notes), notes)

    def test_the_rings_of_marks_are_no_thinner_than_the_page_allows(self) -> None:
        window = self.window(np.zeros((128, 128)))
        layer = window.viewer.drawing_layer
        layer.add_record({"kind": "distance", "points": [[1.0, 5.0], [6.0, 6.0]], "pin": "image"})
        layer.add_record({"kind": "angle", "points": [[8.0, 2.0], [10.0, 6.0], [7.0, 6.0]], "pin": "image"})
        laid = self.laid({"a": panel_of(window)}, width=30.0)
        pens = [step[1] for step in laid.panels[0].drawn.inside.steps if step[0] == "setPen" and isinstance(step[1], QPen)]
        widths = [pen.widthF() for pen in pens if pen.style() != Qt.PenStyle.NoPen and pen.color() == QColor("#ffffff")]
        self.assertGreaterEqual(len(widths), 2)
        self.assertGreaterEqual(min(widths), laid.sizes.line - 1e-9)

    def test_a_gap_and_far_values_are_no_line(self) -> None:
        y = np.full(301, 2000.0)
        y[100:200] = np.nan
        y[250] = 1e12
        laid = self.laid({"a": graph_panel([("one", "#ff0000", y)])})
        picture = qimage_rgb_array(files.bitmap(laid, 300.0)).astype(int)
        left, top, wide, high = (value * 300.0 / 25.4 for value in laid.panels[0].box.place)
        area = picture[int(top) + 8 : int(top + high) - 20, int(left + 0.36 * wide) : int(left + 0.64 * wide)]
        self.assertTrue((area.min() > 200))
        self.assertEqual(self.laid({"a": graph_panel([("one", "#ff0000", np.full(301, 9e9))])}).panels[0].drawn.notes, ["its curves lie outside its axes"])

    def test_pixels_finer_than_the_dots_are_averaged(self) -> None:
        lines = np.zeros((1000, 1000))
        lines[:, ::2] = 1.0  # every second column white: gray from afar
        window = self.window(lines, x=0.01 * np.arange(1000), y=0.01 * np.arange(1000), colors="grey")
        laid = self.laid({"a": panel_of(window)}, width=57.0, scale="none", color_bar=False)
        picture = qimage_rgb_array(files.bitmap(laid, 150.0)).astype(float)
        left, top, wide, high = (value * 150.0 / 25.4 for value in laid.panels[0].box.place)
        inside = picture[int(top) + 3 : int(top + high) - 3, int(left) + 3 : int(left + wide) - 3]
        self.assertAlmostEqual(inside.mean(), 127.5, delta=1.5)
        self.assertLess(inside.std(), 25.0)  # nearest pixels gave stripes of 0 and 255
        # Neither does a PDF hold more than 600 dots an inch.
        pdf = files.pdf_file(self.laid({"a": panel_of(window)}, width=30.0, scale="none", color_bar=False))
        widths = [int(value) for value in re.findall(rb"/Subtype /Image\s*/Width (\d+)", pdf)]
        self.assertEqual(widths, [round(30.0 / 25.4 * 600.0)])

    def test_resampling_keeps_the_mean(self) -> None:
        values = np.random.default_rng(1).integers(0, 256, (37, 53), dtype=np.uint8)
        gray = np.ascontiguousarray(np.dstack([values] * 3 + [np.full_like(values, 255)]))
        image = QImage(gray.data, 53, 37, 4 * 53, QImage.Format.Format_ARGB32).copy()
        small = qimage_rgb_array(resampled(image, QRectF(0, 0, 53, 37), 10, 7))[:, :, 0]
        self.assertAlmostEqual(small.mean(), values.mean(), delta=0.6)
        same = qimage_rgb_array(resampled(image, QRectF(0, 0, 53, 37), 53, 37))[:, :, 0]
        self.assertTrue(np.array_equal(same, values))
        part = qimage_rgb_array(resampled(image, QRectF(5, 4, 10, 6), 30, 18))[:, :, 0]
        self.assertTrue(np.array_equal(part[1::3, 1::3], values[4:10, 5:15]))

    def test_names_that_are_missing_or_too_long(self) -> None:
        window = self.window(np.random.default_rng(0).random((20, 20)))
        nameless = self.laid({"a": panel_of(window, "")})
        self.assertIn("bar", nameless.panels[0].drawn.words)  # "name?", to be typed over
        with_hint = qimage_rgb_array(files.page_picture(nameless, 10.0, preview=True)).astype(int)
        without = qimage_rgb_array(files.page_picture(nameless, 10.0)).astype(int)
        self.assertGreater(np.abs(with_hint - without).sum(), 0)
        self.assertNotIn(b"name?", files.svg_file(nameless))
        # Without a word of the user's: no title, and no room for one.
        emptied = self.laid({"a": panel_of(window, "")}, words={"bar": ""})
        self.assertLess(emptied.panels[0].box.room[2], nameless.panels[0].box.room[2])
        long = self.laid({"a": panel_of(window, "")}, words={"bar": "A" * 90})
        self.assertTrue(any("longer than the bar" in note for note in long.panels[0].drawn.notes))

    def test_a_title_in_two_lines_stays_on_the_page(self) -> None:
        laid = self.laid({"a": graph_panel(), "b": graph_panel()}, words={"left": "A rather long name of what was counted (counts per second)"})
        for one in laid.panels:
            word, (x, y) = one.drawn.words["left"], one.box.place[:2]
            self.assertGreaterEqual(x + word.left() * laid.unit, -0.05)
            self.assertGreaterEqual(y + word.top() * laid.unit, -0.05)
            self.assertLessEqual(y + word.bottom() * laid.unit, laid.height + 0.05)

    def test_neighbours_alike_share_a_color_bar(self) -> None:
        windows = [self.window(np.random.default_rng(n).random((20, 20))) for n in range(3)]
        windows[2].viewer.hist.setLevels(0.0, 0.5)
        contents = dict(zip("abc", map(panel_of, windows)))
        laid = self.laid(contents, width=179.0)
        self.assertEqual([one.choices.color_bar for one in laid.panels], [False, True, True])

    def test_the_legend_lies_where_no_curve_is(self) -> None:
        laid = self.laid({"a": graph_panel()})
        legend, unit = laid.panels[0].drawn.legend, laid.unit
        picture = qimage_rgb_array(files.bitmap(self.laid({"a": graph_panel()}, legend=False), 300.0))
        x, y = laid.panels[0].box.place[:2]
        block = picture[
            int((y + legend.top() * unit) * 300 / 25.4) : int((y + legend.bottom() * unit) * 300 / 25.4),
            int((x + legend.left() * unit) * 300 / 25.4) : int((x + legend.right() * unit) * 300 / 25.4),
        ]
        self.assertGreater(block.min(), 200)
        self.assertEqual(laid.panels[0].drawn.notes, [])

    def test_a_long_curve_is_painted_with_the_points_one_sees(self) -> None:
        x = np.linspace(700.0, 730.0, 60000)
        y = 1000 + 3000 * np.exp(-((x - 708) ** 2)) + 40.0 * np.random.default_rng(0).normal(size=x.size)
        y[30000:30100] = np.nan
        wild = 1e6 * (y - 2000.0)  # every step crosses the graph
        for style, share, values in (
            ({}, 0.002, y), ({"width": 2.0}, 0.005, wild), ({"fill_enabled": True}, 0.0, y), ({"line_style": "dash"}, 0.0, y),
            ({"opacity": 0.5}, 0.0, y),
        ):
            laid = self.laid({"a": self.long(x, values, **style)})
            count, polygon = [], QPolygonF
            with patch("pyathina.figure_panels.QPolygonF", side_effect=lambda points: count.append(len(points)) or polygon(points)):
                seen = qimage_rgb_array(files.page_picture(laid, 8.0, preview=True)).astype(int)
            self.assertTrue(0 < sum(count) < 12000, (style, sum(count)))
            if not share:
                continue  # (all of its points take many seconds)
            every = qimage_rgb_array(files.page_picture(laid, 8.0)).astype(int)
            self.assertLess((np.abs(seen - every).max(axis=2) > 60).mean(), share, style)
        # The files have every point.
        self.assertGreater(files.svg_file(laid).count(b"L"), 59000)

    def long(self, x, y, **style) -> GraphPanel:
        panel = graph_panel(**style)
        panel.curves = [Curve("curve:0", "long", x, y, ProfileCurveStyle(color="#c62828", **style))]
        return panel

    def test_the_points_one_sees(self) -> None:
        x = np.repeat(np.arange(100.0), 50)  # 50 points in each dot
        y = np.random.default_rng(1).normal(size=x.size)
        y[1234] = 90.0  # one high value is not lost
        shown_x, shown_y = seen_points(x, y, 0.5)
        self.assertLessEqual(len(shown_x), 400)
        for column in range(100):
            both = y[x == column], shown_y[shown_x == column]
            self.assertEqual((both[0].min(), both[0].max(), both[0][0], both[0][-1]), (both[1].min(), both[1].max(), both[1][0], both[1][-1]))
        for given in ((x, y, 0.0), (x[:900], y[:900], 0.5), (np.arange(5000.0), np.arange(5000.0), 1.0)):
            self.assertIs(seen_points(*given)[0], given[0])

    def test_a_file_that_cannot_be_written_is_an_error(self) -> None:
        (self.folder / "f.pdf").mkdir()
        for kind, name in (("PDF", "f.pdf"), ("JPEG", "f.jpg")):
            with self.assertRaises(ValueError):
                files.write_page(self.two(), self.folder / name, kind)
        with self.assertRaisesRegex(ValueError, "too large"):
            files.bitmap(self.two(width=1200.0), 1200.0)


if __name__ == "__main__":
    unittest.main()
