"""Segment with two kinds, Leave out dark pixels, and Flatten over several
cores: what each gives on images whose answer is known, and that nothing is
another number where it is off."""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog, QInputDialog
from scipy import ndimage as ndi

from pyathina import app_xmcd, image_operations
from pyathina.app_xmcd import XMCDSourceDialog
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY as HISTORY,
    igor_gauss_filter,
    igor_gauss_weights,
    lit_median,
    normalize_stack_by_image,
    remove_background_by_flattening,
    without_light,
)
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DomainSegmentationDialog
from pyathina.xmcd import (
    InteractiveImageCalculationWindow,
    InteractiveXMCDWindow,
    calculate_averaged_xmcd,
    calculate_xmcd_combinations,
    calculate_xmcd_stack,
    segment_domains,
    segmentation_found,
    segmentation_note,
)
from tests.qt_cleanup import dispose
from tests.test_background_run import during
from tests.test_console_steps import _Console
from tests.test_history_macro import _Buttons


def stack(values, name: str = "s") -> ImageStack:
    values = np.asarray(values)
    return ImageStack(values[None] if values.ndim == 2 else values, name=name)


def grain(shape, seed: int) -> np.ndarray:
    """Noise of 1 that neighbours share, as a detector gives it."""
    noise = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 0.7)
    return noise / noise.std()


def kinds(share: float, size: int = 256, width: float = 14.0, seed: int = 3) -> np.ndarray:
    """Domains: 1 on ``share`` of the image, else -1."""
    pattern = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=(size, size)), width)
    return np.where(pattern > np.quantile(pattern, 1.0 - share), 1.0, -1.0)


def away(size: int) -> np.ndarray:
    """How far each pixel is from the middle, in sizes of the image."""
    rows, columns = np.mgrid[:size, :size]
    return np.hypot(rows - size / 2, columns - size / 2) / size


class TwoKindsTests(unittest.TestCase):
    """Segment, "Two kinds +/-, nothing neutral"."""

    def segment(self, image, **settings):
        return segment_domains(stack(image), **{"mode": "two_domains", "min_size": 16, **settings})

    def right(self, image, truth, **settings) -> float:
        return float(np.mean(self.segment(image, **settings).data[0] == np.where(truth > 0, 2, 1)))

    def test_every_pixel_is_one_of_the_two(self) -> None:
        for share, noise, offset, sigma, least in (
            (0.3, 0.02, 0.0, 0.0, 0.995), (0.3, 0.02, 0.02, 0.0, 0.995), (0.5, 0.02, 0.0, 0.0, 0.995), (0.3, 0.08, 0.0, 3.0, 0.96),
        ):
            with self.subTest(share=share, noise=noise, offset=offset):
                truth = kinds(share)
                image = 0.05 * truth + offset + noise * grain(truth.shape, 1)
                self.assertGreater(self.right(image, truth, smoothing_sigma=sigma), least)
                signed = self.segment(image, mode="signed", smoothing_sigma=sigma).data[0]
                self.assertLess(np.mean(signed == np.where(truth > 0, 2, 1)), 0.7)  # why there are two modes

    def test_the_border_is_that_of_bright(self) -> None:
        image = 0.05 * kinds(0.3) + 0.05 * grain((256, 256), 1)
        image[10, 10] = 60.0  # a hot pixel
        for method in ("otsu", "li", "yen", "mean", "manual"):
            with self.subTest(method=method):
                settings = {"method": method, "manual_threshold": -0.02, "min_size": 0}
                bright = self.segment(image, mode="bright", fill_holes=False, **settings)
                found = self.segment(image, **settings)
                np.testing.assert_array_equal(found.data[0] == 2, bright.data[0] == 1)
                self.assertEqual(*(segmentation_found(one)["thresholds"] for one in (found, bright)))
        self.assertEqual(segmentation_found(found)["thresholds"], [-0.02])  # typed: with its sign

    def test_the_mirror_image_and_what_the_record_says(self) -> None:
        image = 0.05 * kinds(0.3) + 0.03 * grain((256, 256), 1)
        found, turned = self.segment(image), self.segment(-image)
        np.testing.assert_array_equal(found.data, 3 - turned.data)
        record = segmentation_found(found)
        self.assertEqual(list(record["percent_of_pixels"]), ["negative", "positive"])
        self.assertAlmostEqual(record["percent_of_pixels"]["positive"], 30.0, delta=0.5)
        self.assertRegex(segmentation_note(found), r"^: threshold -?0\.00\d+, 70 % negative, 30 % positive$")
        attrs = found.data_array.attrs["DomainSegmentation"]
        self.assertIs(attrs["fill_holes"], False)
        self.assertEqual(attrs["layers"][0]["pixels_by_class"][0], 0)

    def test_small_patches_go_to_what_is_around_them(self) -> None:
        image = np.full((60, 60), -1.0)
        image[20:40, 20:40] = 1.0  # a large one
        image[5:8, 5:8] = 1.0  # 9 pixels in the negative
        image[28:32, 28:32] = -1.0  # 16 in the large one, and 4 in these
        image[29:31, 29:31] = 1.0
        expected = np.full((60, 60), 1)
        expected[20:40, 20:40] = 2
        np.testing.assert_array_equal(self.segment(image, min_size=17).data[0], expected)
        kept = self.segment(image, min_size=5).data[0]
        self.assertEqual((kept[6, 6], kept[28, 28], kept[30, 30]), (2, 1, 1))
        np.testing.assert_array_equal(self.segment(image, min_size=0).data[0], np.where(image > 0, 2, 1))
        # Nothing large to join: as they are.
        np.testing.assert_array_equal(self.segment(image, min_size=5000).data[0], np.where(image > 0, 2, 1))

    def test_pixels_without_a_value_and_images_of_one(self) -> None:
        image = 0.05 * kinds(0.3) + 0.02 * grain((256, 256), 1)
        image[:40] = np.nan
        found = self.segment(image)
        self.assertEqual(set(np.unique(found.data[0][:40])), {0})
        self.assertEqual(set(np.unique(found.data[0][40:])), {1, 2})
        self.assertAlmostEqual(sum(segmentation_found(found)["percent_of_pixels"].values()), 100.0, delta=0.02)
        for value, label in ((-0.05, 1), (0.0, 2), (0.05, 2)):
            self.assertEqual(set(np.unique(self.segment(np.full((20, 20), value)).data)), {label})

    def test_a_word_when_the_two_hardly_stand_apart(self) -> None:
        said = "the two kinds hardly stand apart: smooth more (Gaussian sigma), or the image has a neutral area or only one kind"
        one_kind = 0.02 * grain((256, 256), 1)
        self.assertTrue(segmentation_note(self.segment(one_kind)).endswith(f"; {said}"))
        self.assertIn(said, segmentation_note(self.segment(np.mgrid[:200, :200][0].astype(float))))  # a slope
        two = 0.05 * kinds(0.3) + 0.02 * grain((256, 256), 1)
        two[3, 3] = 1000.0  # a hot pixel alone is no reason
        self.assertNotIn("stand apart", segmentation_note(self.segment(two)))
        self.assertGreater(segmentation_found(self.segment(two))["kinds_apart"], 4.0)
        self.assertEqual(segmentation_found(self.segment(kinds(0.3)))["kinds_apart"], 1000.0)
        both = segment_domains(stack([one_kind, two]), mode="two_domains", apply_all_layers=True)
        self.assertIn(f"; in 1 of 2 layers {said}", segmentation_note(both))
        self.assertNotIn("stand apart", segmentation_note(self.segment(one_kind, mode="signed")))

    def test_the_window(self) -> None:
        QApplication.instance() or QApplication([])
        dialog = DomainSegmentationDialog(stack(np.zeros((8, 8))))
        self.addCleanup(dispose, dialog)
        self.assertEqual((dialog.segmentation_mode(), dialog.fill_holes()), ("signed", True))
        self.assertTrue(dialog.chk_fill_holes.isEnabled())
        dialog.cmb_mode.setCurrentIndex(1)
        self.assertEqual((dialog.segmentation_mode(), dialog.fill_holes()), ("two_domains", False))
        self.assertFalse(dialog.chk_fill_holes.isEnabled())
        dialog.cmb_mode.setCurrentIndex(2)
        self.assertEqual((dialog.segmentation_mode(), dialog.fill_holes()), ("bright", True))


def light(radius: float = 0.45, *, dark: float = 0.0, size: int = 256, seed: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """w1, w2 and the field: XMCD domains of ±5 % in a round field of view,
    1000 counts in the middle and a third at the rim, 3 counts of noise."""
    field = away(size) < radius
    level = ndi.gaussian_filter(np.where(field, 1000.0 * (1.0 - 2.0 / 3.0 * (away(size) / radius) ** 2), 0.0), 1.0)
    domains = 0.05 * kinds(0.4, size)
    first, second = (
        level * (1.0 + sign * domains) + dark + (3.0 + np.sqrt(np.maximum(level, 0.0))) * grain(field.shape, seed + number)
        for number, sign in enumerate((1.0, -1.0))
    )
    return first, second, field


class DarkPixelsTests(unittest.TestCase):
    """Leave out dark pixels, in what divides by an image."""

    def test_the_median_is_that_of_the_light(self) -> None:
        for radius, dark in ((0.75, 0), (0.45, 0), (0.38, 0), (0.38, 20), (0.2, 0)):
            with self.subTest(radius=radius, dark=dark):
                first, second, field = light(radius, dark=dark)
                summed = first + second
                self.assertAlmostEqual(lit_median(summed) / np.median(summed[field]), 1.0, delta=0.06)
                left = without_light(summed, 5.0)
                inside = ndi.binary_erosion(field, iterations=4, border_value=1)
                self.assertEqual(int(left[inside].sum()), 0)
                if not field.all():
                    self.assertGreater(left[~ndi.binary_dilation(field, iterations=4)].mean(), 0.999)
        whole = 1000.0 + grain((90, 90), 2)
        self.assertEqual(lit_median(whole), float(np.median(whole)))

    def test_what_is_kept_is_the_same_to_the_last_digit(self) -> None:
        first, second, field = light()
        w1, w2 = stack(first), stack(second)
        for factor in (1.0, 0.93):
            before, counts = calculate_xmcd_stack(w1, w2, factor=factor).data, []
            result = calculate_xmcd_stack(w1, w2, factor=factor, leave_out=5.0, left_out=counts).data
            dark = without_light(first + factor * second, 5.0)
            np.testing.assert_array_equal(result, np.where(dark, np.nan, before))
            self.assertEqual(counts, [int(dark.sum())])
            self.assertGreater(np.abs(before).max(), 2.0)
            self.assertLess(np.nanmax(np.abs(result)), 0.9)
            np.testing.assert_array_equal(calculate_xmcd_stack(w1, w2, factor=factor, leave_out=0).data, before)
        by, counts = normalize_stack_by_image(stack([first, second]), w2, leave_out=5.0, left_out=(counts := [])).data, counts
        dark = without_light(second, 5.0)
        np.testing.assert_array_equal(by, np.where(dark, np.nan, normalize_stack_by_image(stack([first, second]), w2).data))
        self.assertEqual(counts, [int(dark.sum())])

    def test_each_layer_by_its_own_light(self) -> None:
        first, second, _field = light()
        w1, w2 = stack([first, 0.01 * first]), stack([second, 0.01 * second])
        counts: list[int] = []
        result = calculate_xmcd_stack(w1, w2, leave_out=5.0, left_out=counts).data
        np.testing.assert_array_equal(np.isnan(result[0]), np.isnan(result[1]))
        self.assertEqual(counts[0], counts[1])
        both = calculate_averaged_xmcd(stack([first, second]), [0], [1], leave_out=5.0)
        np.testing.assert_array_equal(both.data[0], result[0])
        pairs = calculate_xmcd_combinations(stack([first, second, 3.0 * first]), leave_out=5.0, left_out=(of := []))
        np.testing.assert_array_equal(pairs.data[0], result[0])
        self.assertEqual(len(of), 3)

    def test_w2_the_other_way_up_and_values_missing(self) -> None:
        first, second, _field = light()
        first[100:110, 90:95] = np.nan
        axis = {"y_range": (0.0, 255.0)}
        w1, w2 = stack(first).with_linear_axis_ranges(**axis), stack(second).with_linear_axis_ranges(**axis)
        turned = stack(second[::-1]).with_linear_axis_ranges(y_range=(255.0, 0.0))
        counts: list[int] = []
        result = calculate_xmcd_stack(w1, turned, leave_out=5.0, left_out=counts).data
        np.testing.assert_array_equal(result, calculate_xmcd_stack(w1, w2, leave_out=5.0).data)
        self.assertEqual(counts[0], int(np.isnan(result).sum()) - 50)  # not counted: they were empty before

    def test_complex_values_go_by_their_size(self) -> None:
        first, second, _field = light()
        by = np.abs(second) * np.exp(0.7j)
        result = normalize_stack_by_image(stack(first), stack(by), leave_out=5.0).data[0]
        np.testing.assert_array_equal(np.isnan(result), without_light(np.abs(by), 5.0))

    def test_nothing_to_compare_with(self) -> None:
        noise = -np.abs(grain((60, 60), 1)) - 1.0
        with self.assertRaisesRegex(ValueError, "the image to divide by has no light to compare with"):
            calculate_xmcd_stack(stack(noise), stack(noise), leave_out=5.0)
        lit = np.full((60, 60), 100.0)
        with self.assertRaisesRegex(ValueError, "divide layer 1 by has no light"):
            calculate_xmcd_stack(stack([lit, noise]), stack([lit, noise]), leave_out=5.0)
        for limit in (-1.0, 100.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "from 0 to below 100 %"):
                without_light(lit, limit)
        # An empty layer and one of zeros refuse nothing: their result is empty in any case.
        blank = stack([lit, np.zeros((60, 60)), np.full((60, 60), np.nan)])
        result = calculate_xmcd_stack(blank, blank, leave_out=5.0, left_out=(counts := [])).data
        self.assertEqual(counts, [0, 0, 0])
        self.assertTrue(np.isfinite(result[0]).all() and np.isnan(result[1:]).all())


class LargeFilterTests(unittest.TestCase):
    def test_shared_over_the_cores_it_gives_the_same_numbers(self) -> None:
        image = np.random.default_rng(1).normal(1000.0, 50.0, (701, 640))
        image[5, 6] = np.nan
        for size in (101, 257):
            weights = igor_gauss_weights(size)
            with self.subTest(size=size):
                self.assertGreater(image.size * size, image_operations.SHARED_FROM)
                alone = image
                for axis in (0, 1, 0, 1):
                    alone = ndi.correlate1d(alone, weights, axis=axis, mode="nearest")
                np.testing.assert_array_equal(igor_gauss_filter(image, size, 2), alone)


class InteractiveTests(unittest.TestCase):
    """Leave out dark pixels in Interactive XMC(L)D."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.first, self.second, self.field = light()

    def window(self, kind=InteractiveXMCDWindow, first=None, second=None, **settings):
        first = self.first if first is None else first
        second = self.second if second is None else second
        window = kind(stack(first), stack(second), w1_name="w1", w2_name="w2", **settings)
        self.addCleanup(dispose, window)
        return window

    def test_the_tick_the_number_and_restore(self) -> None:
        window = self.window()
        plain = np.array(window.result_stack().data)
        self.assertEqual((window.leave_out.percent(), window.leave_out_record(), window.leave_out_note()), (0.0, {}, ""))
        window.leave_out.check.click()
        for percent in (5.0, 20.0):
            window.leave_out.spin.setValue(percent)
            dark = without_light(self.first + self.second, percent)
            np.testing.assert_array_equal(window.result_stack().data[0], np.where(dark, np.nan, plain[0]))
            self.assertEqual(window.leave_out_record(), {"leave_out_below_percent": percent, "left_out_pixels": int(dark.sum())})
        self.assertRegex(window.leave_out_note(), r"^; \d+ pixels \(\d+ %\) left out, below 20 % of the median light$")
        self.assertRegex(window.lbl_stats.text(), r"\nLeft out: \d+ pixels \(\d+ %\) with w1 \+ f x W2 below 20 % of its median")
        window.spin_factor.setValue(1.1)
        dark = without_light(self.first + 1.1 * self.second, 20.0)
        np.testing.assert_array_equal(np.isnan(window.result_stack().data[0]), dark)
        window.restore()
        self.assertEqual((window.leave_out.percent(), window.leave_out.spin.value()), (0.0, 5.0))
        self.assertFalse(window.leave_out.spin.isEnabled())
        np.testing.assert_array_equal(window.result_stack().data, plain)

    def test_it_opens_as_the_panel_has_it_and_the_factor_of_zero_is_the_same(self) -> None:
        window, plain = self.window(leave_out=7.5), self.window()
        self.assertEqual(window.leave_out.percent(), 7.5)
        self.assertTrue(np.isnan(window.result_stack().data).any())
        for one in (window, plain):
            one.chk_zero.setChecked(True)
        self.assertEqual(window.factor, plain.factor)
        self.assertNotEqual(plain.factor, 1.0)

    def test_without_light_nothing_goes_and_the_window_says_so(self) -> None:
        noise = -10.0 - np.abs(grain((60, 60), 1))
        window = self.window(first=noise, second=2.0 * noise)
        plain = np.array(window.result_stack().data)
        self.assertTrue(window.lbl_stats.isHidden())
        window.leave_out.check.click()
        np.testing.assert_array_equal(window.result_stack().data, plain)
        self.assertFalse(window.lbl_stats.isHidden())
        self.assertIn("no light to compare with", window.lbl_stats.text())
        self.assertEqual((window.leave_out_record(), window.leave_out_note()), ({}, ""))
        window.btn_show_stats.click()
        self.assertIn("XMCD: avg", window.lbl_stats.text())
        self.assertIn("no light to compare with", window.lbl_stats.text())
        window.btn_show_stats.click()
        window.leave_out.check.click()
        self.assertTrue(window.lbl_stats.isHidden())

    def test_a_line_of_its_own_in_a_narrow_window(self) -> None:
        window = self.window()
        window.show()
        self.app.processEvents()
        self.assertTrue(window._view_controls.indexOf(window.leave_out) > 0)
        window.resize(420, 600)
        self.app.processEvents()
        self.assertEqual(window._second_line.indexOf(window.leave_out), 0)
        self.assertGreaterEqual(window.leave_out.width(), window.leave_out.sizeHint().width())
        self.assertLessEqual(window.minimumSizeHint().width(), 380)
        window.resize(900, 600)
        self.app.processEvents()
        self.assertEqual(window._second_line.count(), 0)
        # Tight: the image changes its height when the line comes, and is fitted at once.
        square = self.window(first=np.full((100, 100), 2.0), second=np.ones((100, 100)))
        square.show()
        self.app.processEvents()
        square.chk_tight_display.click()
        square._tight_resize_timer.stop()
        square._apply_tight_display_resize()
        self.app.processEvents()
        place = square.viewer.plot.vb.sceneBoundingRect()  # (a line of text more or less, by the fonts)
        self.assertAlmostEqual(place.width() / place.height(), 1.0, delta=0.07)

    def test_an_image_calculation_has_none(self) -> None:
        window = self.window(InteractiveImageCalculationWindow)
        window.show()
        window.resize(420, 600)
        self.app.processEvents()
        self.assertTrue(window.leave_out.isHidden())
        self.assertEqual(window._second_line.count(), 0)


class CommandTests(_Buttons):
    """The commands of the main window: result, history, message, macro."""

    def said(self) -> str:
        return self.window.statusBar().currentMessage()

    def record(self, item) -> dict:
        return item.full_stack.data_array.attrs[HISTORY][-1]

    def pair(self) -> tuple:
        first, second, _field = light()
        return self.load("plus", first[None]), self.load("minus", second[None])

    def add(self, values, name: str, *, all_chunks: bool = False):
        """A dataset that comes from no file (3 or 4 layers of a file are colors)."""
        item = self.experiment.get(self.window.add_stack_to_experiment(stack(values, name)))
        if item.is_4d:
            self.window.set_item_chunk(item.item_id, 1)
            self.window.set_item_all_chunks(item.item_id, all_chunks)
        return self.show(item)

    def test_the_tick_of_the_panel_and_of_the_window_are_one(self) -> None:
        plus, minus = self.pair()
        panel = self.window.processing.leave_out_xmcd
        self.assertEqual((panel.percent(), self.window.processing.leave_out_image.percent()), (0.0, 0.0))

        def answered(percent: float, before: float, ok: bool):
            def answer(dialog):
                self.assertEqual(dialog.leave_out.percent(), before)
                dialog.leave_out.set_percent(percent)
                dialog.accept() if ok else dialog.reject()
                return QDialog.DialogCode.Accepted if ok else QDialog.DialogCode.Rejected

            return patch.object(XMCDSourceDialog, "exec", answer)

        with answered(5.0, 0.0, False):  # Cancel: nothing changes
            self.made_by(self.window.calculate_selected_xmcd, plus, minus)
        self.assertEqual(panel.percent(), 0.0)
        with answered(5.0, 0.0, True):
            result = self.made_by(self.window.calculate_selected_xmcd, plus, minus)
        self.assertEqual(panel.percent(), 5.0)
        dark = without_light(plus.stack.data[0].astype(float) + minus.stack.data[0], 5.0)
        np.testing.assert_array_equal(np.isnan(result.stack.data[0]), dark)
        record = self.record(result)
        self.assertEqual((record["leave_out_below_percent"], record["left_out_pixels"]), (5.0, int(dark.sum())))
        self.assertRegex(self.said(), r"as xmcd; \d+ pixels \(\d+ %\) left out, below 5 % of the median light\.$")
        self.assert_does_the_same(result, "result = XMCD(w1, w2, leave_out=5)")
        panel.set_percent(0.0)
        with answered(0.0, 0.0, True):
            result = self.made_by(self.window.calculate_selected_xmcd, plus, minus)
        self.assertFalse({"leave_out_below_percent", "left_out_pixels"} & set(self.record(result)))
        self.assertNotIn("left out", self.said())
        self.assert_does_the_same(result, "result = XMCD(w1, w2)")

    def test_the_commands_without_a_window(self) -> None:
        first, second, _field = light()
        third, fourth, _field = light(seed=9)
        fifth, sixth, _field = light(seed=13)
        panel = self.window.processing.leave_out_xmcd
        panel.set_percent(2.5)
        two = self.load("two", [first, second])
        six = self.load("six", [first, third, fifth, second, fourth, sixth])
        window = self.window
        for source, action, line in (
            (two, window.calculate_selected_xmcd, "result = XMCD(stack[0], stack[1], leave_out=2.5)"),
            (six, window.calculate_split_stack_xmcd, 'result = XMCD(stack[:half].astype(float).mean("z", skipna=False), stack[half:].astype(float).mean("z", skipna=False), leave_out=2.5)'),
            (six, window.calculate_random_sample_xmcd, None),
            (six, window.calculate_xmcd_combinations, None),
        ):
            with self.subTest(action=action.__name__), patch.object(QInputDialog, "getInt", return_value=(2, True)):
                self.show(source)
                window.workspace.select_datasets([] if source is two else [source.item_id])
                result = self.made_by(action)
                self.assertIsNot(result, source)
                empty = int(np.isnan(result.stack.data).sum())
                self.assertGreater(empty, 0.2 * result.stack.data.size)
                self.assertEqual((self.record(result)["leave_out_below_percent"], self.record(result)["left_out_pixels"]), (2.5, empty))
                self.assertIn(f"; {empty} pixels", self.said())
                if line:
                    self.assert_does_the_same(result, line)

    def test_interactive_from_the_panel_to_the_result(self) -> None:
        plus, minus = self.pair()
        self.window.processing.leave_out_xmcd.set_percent(4.0)
        self.window.workspace.select_datasets([plus.item_id, minus.item_id])
        with patch.object(self.window, "_select_xmcd_sources", return_value=(plus, minus)):
            self.window.open_interactive_xmcd()
        window = self.window.interactive_xmcd_windows[-1]
        self.assertEqual(window.leave_out.percent(), 4.0)
        window.leave_out.spin.setValue(6.0)
        self.assertEqual(self.window.processing.leave_out_xmcd.percent(), 4.0)  # each goes its own way
        window.spin_factor.setValue(0.97)
        window.save_requested.emit()
        result = self.experiment.items()[-1]
        self.assertEqual(self.record(result)["leave_out_below_percent"], 6.0)
        self.assertIn("left out, below 6 % of the median light", self.said())
        self.assert_does_the_same(result, "result = XMCD(w1, w2, 0.97, leave_out=6)")
        window.close()

    def test_interactive_windows_say_that_a_source_was_changed(self) -> None:
        for open_window, save, label in (
            (self.window.open_interactive_xmcd, self.window.save_interactive_xmcd, "XMCD"),
            (self.window.open_interactive_image_calculation, self.window.save_interactive_image_calculation, "calculation"),
        ):
            with self.subTest(label):
                plus, minus = self.pair()
                with patch.object(self.window, "_select_xmcd_sources", return_value=(plus, minus)):
                    open_window()
                window = self.window.interactive_xmcd_windows[-1]
                window.save_requested.emit()
                self.assertNotIn("before a change", self.said())
                self.assertNotIn("source_values", self.record(self.experiment.items()[-1]))
                self.assertTrue(window.lbl_changed.isHidden())
                shown = window.result_stack().data
                self.show(minus)
                self.window.centre_active_histogram()
                self.assertFalse(window.lbl_changed.isHidden())
                self.assertIn("The dataset of w2 changed after this window was opened.", window.lbl_changed.text())
                self.show(plus)
                self.window.centre_active_histogram()
                self.assertIn("The datasets of w1 and w2 changed", window.lbl_changed.text())
                window.save_requested.emit()
                self.assertIn("made of the values w1 and w2 had before a change.", self.said())
                result = self.experiment.items()[-1]
                np.testing.assert_array_equal(result.stack.data, shown)
                self.assertEqual(self.record(result)["source_values"], "those w1 and w2 had before a change")
                for item in (plus, minus):  # the values of before are back: nothing to say
                    self.show(item)
                    self.window.restore_original_stack()
                self.assertTrue(window.lbl_changed.isHidden())
                window.close()

    def test_normalise_has_a_tick_of_its_own(self) -> None:
        first, second, _field = light()
        images, flat = self.load("images", [first, second]), self.load("flat", second[None])
        self.window.processing.leave_out_xmcd.set_percent(5.0)
        for percent in (0.0, 5.0):
            self.window.processing.leave_out_image.set_percent(percent)
            self.show(images)
            result = self.made_by(self.window.normalize_active_stack_by_image, flat)
            dark = without_light(flat.stack.data[0], percent)
            np.testing.assert_array_equal(np.isnan(result.stack.data), np.stack([dark, dark]))
            self.assertEqual(self.record(result).get("left_out_pixels"), int(dark.sum()) if percent else None)
            line = "stack = Normalise(stack, reference, leave_out=5)" if percent else "stack = Normalise(stack, reference)"
            self.assert_does_the_same(result, line)
        self.assertRegex(self.said(), r"; \d+ pixels \(\d+ %\) left out, below 5 % of the median light\.$")

    def test_4d_data_every_chunk(self) -> None:
        wide, narrow = light(size=96)[0], light(0.3, size=96)[0]
        plus = self.add([[wide, wide], [narrow, narrow]], "plus", all_chunks=True)
        flat = self.add([[narrow], [wide]], "flat")
        self.window.processing.leave_out_image.set_percent(5.0)
        self.show(plus)
        result = self.made_by(self.window.normalize_active_stack_by_image, flat)
        dark = [without_light(one, 5.0) for one in (narrow, wide)]
        for chunk in range(2):
            np.testing.assert_array_equal(np.isnan(result.full_stack.data[chunk]), np.stack([dark[chunk]] * 2))
        self.assertEqual(self.record(result)["left_out_pixels"], sum(int(one.sum()) for one in dark))

    def test_flatten_can_be_cancelled(self) -> None:
        item = self.add([light()[0]] * 4, "views")
        before = item.stack
        cancelled = during(lambda: QApplication.activeModalWidget().canceled.emit())
        smoothed, layers = igor_gauss_filter, []

        def slow(*settings):
            layers.append(threading.current_thread() is threading.main_thread())
            if len(layers) == 2:
                cancelled.wait(5)
            return smoothed(*settings)

        with self.dialog("FlattenBackgroundDialog", array_size=41, pass_count=1, flattening_method="gaussian",
                         flattening_kind="additive", apply_all_layers=True), \
                patch.object(image_operations, "igor_gauss_filter", slow):
            self.window.flatten_active_background()
        self.assertEqual(layers, [False, False])  # in a thread of its own, and not on to the end
        [said] = self.boxes
        self.assertIn("Cancelled after 2 of 4 layers. views is unchanged.", said)
        self.assertIs(item.stack, before)
        self.assertIsNone(self.experiment.backup_for(item.item_id))
        self.assertNotIn("flattening", str(before.data_array.attrs.get(HISTORY)))

    def test_segment_with_two_kinds(self) -> None:
        self.load("xmcd", (0.05 * kinds(0.3) + 0.02 * grain((256, 256), 1))[None])
        with self.dialog("DomainSegmentationDialog", app_xmcd, threshold_method="otsu", segmentation_mode="two_domains",
                         threshold_value=0.0, smoothing_sigma=0.0, minimum_size=16, fill_holes=True, apply_all_layers=False):
            found = self.made_by(self.window.segment_active_domains)
        record = self.record(found)
        self.assertEqual((record["mode"], record["fill_holes"]), ("two_domains", False))
        self.assertEqual(set(record["percent_of_pixels"]), {"negative", "positive"})
        self.assertGreater(record["kinds_apart"], 3.5)
        self.assertRegex(self.said(), r": threshold -?0\.00\d+, 70 % negative, 30 % positive\.$")


class ConsoleCommandTests(_Console, unittest.TestCase):
    def test_leave_out_in_the_console(self) -> None:
        first, second, _field = light()
        for name, values in (("a", first), ("b", second), ("s", np.stack([first, second]))):
            self.experiment.add_stack(stack(values, name), name=name)
        said = self.line("x = XMCD(a, b, leave_out=5)")
        self.assertRegex(said, r"^\d+ pixels \(\d+ %\) left out, below 5 % of the median light$")
        np.testing.assert_array_equal(self.data("x"), calculate_xmcd_stack(stack(first), stack(second), leave_out=5.0).data)
        self.line("n = Normalise(s, b, leave_out=5)")
        np.testing.assert_array_equal(self.data("n"), normalize_stack_by_image(stack([first, second]), stack(second), leave_out=5.0).data)
        for line, why in (
            ("y = Normalise(s, s, leave_out=5)", "for a single image to divide by"),
            ("y = Normalise(s, [1, 2], leave_out=5)", "for a single image to divide by"),
            ("y = XMCD(a, b, leave_out=True)", "leave_out=5 for 5 % of the median light"),
            ("y = XMCD(a, b, leave_out=120)", "from 0 to below 100 %"),
        ):
            self.assertIn(why, self.line(line))
        self.line("g = Flatten(a)")
        np.testing.assert_array_equal(
            self.data("g"), remove_background_by_flattening(stack(first), size=15, passes=1, method="gaussian").data
        )


if __name__ == "__main__":
    unittest.main()
