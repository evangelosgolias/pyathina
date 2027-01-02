"""The Axis dialog, the typed titles and the legend in the windows of the tools
with graphs of curves: made with the mouse and the keys, only the look, and
as long as the window is open."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import graph_dialogs
from pyathina import stitch_spectra as st
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.figure_clipboard import render_view
from pyathina.models import ImageStack
from pyathina.moment_fit_window import FittedStacks, MomentPixelWindow
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.slice_viewer import SliceViewerWindow
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.spectrum_sets import SetSpectrum
from pyathina.stitch_window import StitchSource, StitchWindow
from pyathina.stxm_fit_window import ReferenceFitWindow
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.xmld import DEFAULT_XMLD_FIT_FUNCTION, XMLDInteractiveFitWindow, fit_xmld_map
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from tests.qt_cleanup import dispose
from tests.settled import settle
from tests.test_axis_dialog import (
    LEFT,
    choose_in_menu,
    double_click,
    drawn_numbers,
    graph_menu,
    leave,
    numbers_place,
    on_screen,
    shown,
    tick_reverse,
    type_in,
    type_over,
    type_size,
)
from tests.test_moment_fit import X as IRON
from tests.test_moment_fit import iron, reference, stacks
from tests.test_slice_viewer import band_map
from tests.test_spectral_pca import mixture
from tests.test_stitch_spectra import measured
from tests.test_stxm_fit_window import FE2O3, FEO, E, od_stack
from tests.test_sum_rules import fe_spectra

BINDING = np.linspace(700.0, 730.0, 301)
FE2P = 100.0 + 800.0 * np.exp(-((BINDING - 707.0) ** 2) / 2.0) + 400.0 * np.exp(-((BINDING - 720.0) ** 2) / 3.0)


def peak_window() -> PeakFitWindow:
    window = PeakFitWindow(BINDING, FE2P, source_name="Fe 2p", x_label="Binding energy (eV)", y_label="Counts")
    window.set_background("constant")
    for _ in range(2):
        window.add_component("gaussian")
    window.run_fit()
    window.plot.autoRange()
    return window


def sum_rules_window() -> SumRulesWindow:
    window = SumRulesWindow()
    window.set_sources([("a", "Fe_plus"), ("b", "Fe_minus")], "a", "b", [("image", "Whole image")], "image")
    window.set_spectra(*fe_spectra(), names=("Fe_plus", "Fe_minus"), region_text="Whole image")
    return window


def moment_window() -> MomentPixelWindow:
    w1, w2 = stacks([iron(), iron(domain=-1.0)])
    arguments = {"reference": reference(), "leave_out": 0.1, "binning": 1}
    window = MomentPixelWindow(FittedStacks(IRON, w1, w2, None, arguments), names=("Fe_plus", "Fe_minus"), x_label="Photon energy (eV)")
    window.show_pixel(0, 0)
    return window


def xmld_window() -> XMLDInteractiveFitWindow:
    angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
    data = np.stack([np.full((2, 3), 4.0) + np.arange(1.0, 4.0) * np.cos(2.0 * (angle - 0.2)) for angle in angles])
    window = XMLDInteractiveFitWindow(
        ImageStack(data, name="Fe_xmld"), fit_xmld_map(data, angles), angles, DEFAULT_XMLD_FIT_FUNCTION, source_name="Fe_xmld"
    )
    window.show_pixel(0, 0)
    return window


def background_window() -> XPSBackgroundSubtractionWindow:
    return XPSBackgroundSubtractionWindow(BINDING, FE2P, source_name="Fe 2p", x_label="Binding energy (eV)", y_label="Counts")


def baseline_window() -> BaselineSubtractionWindow:
    return BaselineSubtractionWindow(BINDING, FE2P, source_name="Fe 2p", x_label="Energy (eV)", y_label="Counts")


def pca_window() -> SpectralPCAWindow:
    window = SpectralPCAWindow("source", mixture())
    window.calculate_pca()
    until(lambda: not window.is_running)
    window.calculate_clusters()
    until(lambda: not window.is_running)
    return window


def reference_window() -> ReferenceFitWindow:
    item = SimpleNamespace(item_id="od", name="Fe_od", stack=od_stack())
    window = ReferenceFitWindow(
        item_for=lambda _id: item, roi_spectrum=lambda _id: (20.0 * FEO + 5.0 * FE2O3, {"pixels": 12}),
        spectra=lambda: [], spectrum_for=lambda _id: None,
    )
    window.set_target("od")
    window.add_reference("FeO", E, FEO)
    window.add_reference("Fe2O3 <a>", E, FE2O3)
    window.refresh_try()
    return window


def stitch_window() -> StitchWindow:
    source = StitchSource("Fe 2p", measured(np.random.default_rng(1), points=300), "Kinetic Energy (eV)")
    return StitchWindow(lambda: source, lambda *_args: "")


def slice_window() -> SliceViewerWindow:
    window = SliceViewerWindow("bands", band_map())
    window.btn_profiles.setChecked(True)
    return window


WINDOWS = {
    "peak": peak_window, "sum rules": sum_rules_window, "moment": moment_window, "xmld": xmld_window,
    "background": background_window, "baseline": baseline_window, "pca": pca_window, "reference": reference_window,
    "stitch": stitch_window, "slices": slice_window,
}


def until(done, seconds: float = 20.0) -> None:
    for _ in range(int(seconds * 50)):
        if done():
            return
        settle(20)
    raise AssertionError("not in time")


def looks(window) -> list:
    if isinstance(window, PeakFitWindow):
        return [window.look, window.residual_look]
    if isinstance(window, SliceViewerWindow):
        return window.panel.looks
    return getattr(window, "looks", None) or [window.look]


def drag(look, start: QPointF, by: tuple[float, float]) -> None:
    """With the left button, from a place of the scene, in steps."""
    viewport = look.plot.getViewWidget().viewport()
    settle(30)
    QTest.mouseMove(viewport, on_screen(look, start))
    settle(20)
    QTest.mousePress(viewport, LEFT, pos=on_screen(look, start))
    for part in (0.3, 0.6, 1.0):
        QTest.mouseMove(viewport, on_screen(look, start + part * QPointF(*by)))
        settle(20)
    QTest.mouseRelease(viewport, LEFT, pos=on_screen(look, start + QPointF(*by)))
    settle(50)


def pages(window) -> list[tuple]:
    """What to do to see graphs of the window, and those."""
    if isinstance(window, SpectralPCAWindow):
        spectrum, scree, cluster, cumulative = window.looks
        return [
            (lambda: window.tabs.setCurrentIndex(0), [spectrum, scree, cumulative]),
            (lambda: window.tabs.setCurrentIndex(1), [cluster]),
        ]
    if isinstance(window, SliceViewerWindow):
        *crossing, line, area, plane = window.panel.looks
        return [
            (lambda: None, crossing),
            (lambda: window.draw_line("y", (-1.0, 43.0), (0.2, 45.0)), [line, plane]),
            (lambda: window.draw_area("y", (-1.0, 43.0), (0.8, 1.5)), [area]),
        ]
    return [(lambda: None, looks(window))]


class WindowCase(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])

    def open(self, name: str):
        window = WINDOWS[name]()
        self.addCleanup(dispose, window)
        window.resize(1100, 760)
        window.show()
        settle(80)
        return window


class EveryWindowTests(WindowCase):
    def each_graph(self, check) -> None:
        for name in WINDOWS:
            window = self.open(name)
            for show, graphs in pages(window):
                show()
                settle(80)
                for number, look in enumerate(graphs):
                    with self.subTest(window=name, graph=number, title=look.usual("bottom")):
                        check(name, window, look)

    def test_the_dialog_by_the_numbers_of_an_axis(self) -> None:
        def check(name, window, look) -> None:
            size, view = window.size(), look.plot.vb
            real = [(axis.labelText, axis.labelUnits) for axis in look.axes.values()]
            follows = list(view.state["autoRange"])
            if not any(follows):
                look.autoscale()  # (as large as the window is now)
            before = view.viewRange()
            for number, side in enumerate(("bottom", "left")):
                double_click(look, numbers_place(look, side))
                dialog = look.dialog
                self.assertTrue(dialog.isVisible())
                self.assertEqual(dialog.axis, side)
                self.assertFalse(dialog.btn_default.isVisible())
                low, high = view.viewRange()[number]
                if look.axes[side].logMode:
                    low, high = 10.0**low, 10.0**high
                turned = view.xInverted() and not number
                typed = [f"{low + part * (high - low):.6g}" for part in ((0.75, 0.25) if turned else (0.25, 0.75))]
                type_in(dialog, "from", typed[0])
                type_in(dialog, "to", typed[1])
                shown = sorted(float(text) for text in typed)
                if look.axes[side].logMode:
                    shown = np.log10(shown)
                # (Of two graphs under each other, the one above ends there.)
                near = 0.1 * (high - low) if side == "bottom" and look.x_mate is not None else 1e-5 * abs(high - low)
                np.testing.assert_allclose(view.viewRange()[number], shown, atol=near)
                self.assertEqual(view.xInverted() and not number, turned)
                type_in(dialog, "title", r"typed_{%s} (\mu)" % side)
                type_size(look, "15", f"{side} title", f"{side} numbers")
                settle(30)
                self.assertIn("typed<sub>%s</sub> (µ)" % side, look.axes[side].labelString().replace("μ", "µ"))
                self.assertTrue(look.axes[side].label.isVisible())
            self.assertTrue(all(axis.own for axis in look.axes.values()))
            for side in ("bottom", "left"):
                double_click(look, numbers_place(look, side))
                QTest.mouseClick(dialog.btn_automatic, LEFT)
            look.open_text_dialog("all")
            QTest.mouseClick(look.text_dialog.btn_automatic, LEFT)
            look.text_dialog.close()
            settle(30)
            self.assertEqual([axis.own for axis in look.axes.values()], [{}, {}])
            for now, then in zip(view.viewRange(), before):
                np.testing.assert_allclose(now, then, atol=0.06 * abs(then[1] - then[0]))
            self.assertEqual(view.state["autoRange"], follows)
            self.assertEqual([(axis.labelText, axis.labelUnits) for axis in look.axes.values()], real)
            self.assertEqual(window.size(), size)
            QTest.mouseClick(dialog.btn_apply, LEFT)
            QTest.mouseClick(dialog.btn_cancel, LEFT)

        self.each_graph(check)

    def test_the_menu_and_the_legend(self) -> None:
        named = {
            "peak": ["Data", "Fit", "Background", "C1", "C2"], "xmld": ["fit", "data"],
            "background": ["Data", "Background"], "baseline": ["Data", "Baseline"],
        }
        def check(name, window, look) -> None:
            menu = graph_menu(look)
            texts = [action.text() for action in menu.actions()]
            menu.close()
            self.assertIn("Axis…", texts)
            self.assertEqual("Legend" in texts, look.legend is not None)
            if look.legend is None:
                return
            hidden = name in named
            self.assertEqual(look.legend.isVisible(), not hidden)
            if hidden:
                self.assertFalse(choose_in_menu(look, "Legend"))
                self.assertEqual([label.text for _sample, label in look.legend.items], named[name])
            self.assertTrue(look.legend.isVisible())
            # A name typed over, and the legend dragged.
            label = look.legend.items[1][1]
            double_click(look, label.sceneBoundingRect().center())
            type_over(look, "m_{spin}")
            self.assertEqual(look.legend.items[1][1].text, "m<sub>spin</sub>")
            at, ranges = look.legend.sceneBoundingRect().center(), look.plot.vb.viewRange()
            middle = look.plot.vb.sceneBoundingRect().center()
            drag(look, look.legend.sceneBoundingRect().topLeft() + QPointF(3, 3), (0.5 * (middle.x() - at.x()), 40.0))
            moved = look.legend.sceneBoundingRect().center() - at
            self.assertGreater(abs(moved.x()) + abs(moved.y()), 30.0)
            np.testing.assert_allclose(look.plot.vb.viewRange(), ranges)
            self.assertTrue(choose_in_menu(look, "Legend"))
            self.assertFalse(look.legend.isVisible())

        self.each_graph(check)

    def test_the_picture_has_the_look_and_a_closed_window_takes_its_dialog(self) -> None:
        for name in WINDOWS:
            with self.subTest(window=name):
                window = self.open(name)
                look = looks(window)[0]
                before = render_view(look.plot.getViewWidget())
                look.open_dialog("left")
                dialog = look.dialog
                type_in(dialog, "title", "typed")
                self.assertNotEqual(render_view(look.plot.getViewWidget()), before)
                window.close()
                self.assertTrue(sip.isdeleted(dialog) or not dialog.isVisible())


class PeakFitTests(WindowCase):
    def test_a_peak_is_dragged_and_fitted_with_a_typed_range(self) -> None:
        window = self.open("peak")
        look, component = window.look, window.model.components[0]
        for key, value in (("from", 725.0), ("to", 703.0), ("title", "E_{B}")):
            look.set("bottom", key, value)
        look.set("left", "to", 1200.0)
        choose_in_menu(look, "Legend")
        label = look.legend.items[3][1]
        double_click(look, label.sceneBoundingRect().center())
        type_over(look, "2p_{3/2}")
        curves = [name for name, _x, _y in window.curves()]
        self.assertEqual(curves, ["data", "fit", "background", "C1", "C2"])  # what is exported and saved
        self.assertEqual(window.table.item(0, 0).text(), "C1")
        handle, ranges = window._handles[component.uid], look.plot.vb.viewRange()
        before = component.position.value
        drag(look, handle.mapToScene(QPointF(0, 0)), (20.0, 0.0))
        self.assertLess(component.position.value, before - 0.5)  # (to lower binding energies)
        window.run_fit()
        self.assertAlmostEqual(window.model.components[0].position.value, before, delta=0.05)
        np.testing.assert_allclose(look.plot.vb.viewRange(), ranges)
        self.assertEqual(look.legend.items[3][1].text, "2p<sub>3/2</sub>")
        # The legend has the lines that are shown.
        window.btn_components.click()
        self.assertEqual(len(look.legend.items), 3)
        window.btn_components.click()
        self.assertEqual(look.legend.items[3][1].text, "2p<sub>3/2</sub>")

    def test_the_axis_is_as_the_window_has_it(self) -> None:
        window = self.open("peak")
        look, views = window.look, [window.plot.getViewBox(), window.residual_plot.getViewBox()]
        self.assertTrue(views[0].xInverted())  # binding energies
        look.open_dialog("bottom")
        found = shown(look.dialog)
        self.assertEqual(found["reverse"], (True, True))  # by itself
        self.assertLess(float(found["from"][0]), float(found["to"][0]))
        type_in(look.dialog, "to", "725")
        type_in(look.dialog, "from", "728")  # from high to low: as it is
        leave(look.dialog, "from")
        leave(look.dialog, "to")
        found = shown(look.dialog)
        self.assertEqual((found["from"], found["to"], found["reverse"]), (("725", False), ("728", False), (True, True)))
        tick_reverse(look.dialog)
        self.assertEqual([view.xInverted() for view in views], [False, False])
        for view in views:
            np.testing.assert_allclose(view.viewRange()[0], [725.0, 728.0], atol=0.3)
        type_in(look.dialog, "to", "")
        self.assertEqual([view.xInverted() for view in views], [False, False])
        tick_reverse(look.dialog)
        self.assertEqual([view.xInverted() for view in views], [True, True])
        type_in(look.dialog, "to", "703")
        window.set_axis_mode("kinetic")
        type_in(look.dialog, "from", "")
        type_in(look.dialog, "to", "")
        self.assertEqual([view.xInverted() for view in views], [False, False])

    def test_another_unit_and_the_axis_the_graphs_share(self) -> None:
        window = PeakFitWindow(IRON, 1000.0 * iron()[0], source_name="Fe", x_label="Photon energy (eV)", y_label="Counts")
        self.addCleanup(dispose, window)
        window.show()
        settle(50)
        look, residual = window.look, window.residual_look
        residual.set("bottom", "from", 705.0)
        residual.set("bottom", "to", 725.0)
        self.assertEqual(look.typed("bottom"), {"from": 705.0, "to": 725.0})
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], [705.0, 725.0])
        for one in (look, residual):
            one.set("left", "to", 5000.0)
            one.set("bottom", "step", 5.0)
        zoomed = look.plot.vb.viewRange()[0]
        window.set_normalized(True)
        self.assertEqual((look.typed("left"), residual.typed("left")), ({}, {}))
        self.assertEqual(look.typed("bottom"), {"from": 705.0, "to": 725.0, "step": 5.0})
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], zoomed)
        window._load_spectrum(SetSpectrum("k", "Fe", IRON / 1000.0, iron()[0], "Photon energy (keV)", "Counts"))
        self.assertEqual((look.typed("bottom"), residual.typed("bottom")), ({}, {}))


class OtherWindowTests(WindowCase):
    def test_the_names_of_other_spectra_in_the_sum_rules(self) -> None:
        window = self.open("sum rules")
        x, w1, w2 = (np.array(one) for one in (window._x, window._w1, window._w2))
        entries = [(name, name) for name in ("Fe_plus", "Fe_minus", "Co_plus", "Co_minus")]
        look = window.looks[0]

        def measure(first: str, second: str) -> list[str]:
            window.set_sources(entries, first, second, [])
            window.set_spectra(x, w1, w2, names=(first, second))
            return [label.text for _sample, label in look.legend.items]

        usual = measure("Fe_plus", "Fe_minus")
        look.names = {key: f"iron {number}" for number, (_curve, key, _name) in enumerate(look.rows)}
        look.show_legend(look.rows)
        self.assertEqual(measure("Fe_plus", "Fe_minus"), ["iron 0", "iron 1", "iron 2", "iron 3"])
        self.assertEqual(measure("Fe_plus", "Co_minus"), ["iron 0", *usual[1:]])
        self.assertEqual(measure("Co_plus", "Co_minus"), usual)
        self.assertEqual(measure("Fe_plus", "Fe_minus"), ["iron 0", "iron 1", "iron 2", "iron 3"])

    def test_the_points_and_the_zoom_of_the_sum_rules(self) -> None:
        window = self.open("sum rules")
        above, below = window.looks
        below.set("bottom", "from", 703.0)
        above.set("left", "from", -1.0)
        above.set("left", "title", "XAS")
        ends = above.plot.vb.viewRange()
        values, record = window.result.p, window._names
        handle, before = window.handles[3], window.settings.steps.post
        settle(30)
        drag(above, handle.mapToScene(QPointF(0, 0)), (-40.0, 0.0))
        self.assertLess(window.settings.steps.post, before - 1.0)
        window.undo()
        self.assertAlmostEqual(window.result.p, values)
        self.assertEqual(window._names, record)
        np.testing.assert_allclose(above.plot.vb.viewRange(), ends, atol=0.2)
        self.assertEqual(above.axes["left"].own["title"], "XAS")
        self.assertAlmostEqual(above.plot.vb.viewRange()[0][0], 703.0)
        self.assertAlmostEqual(below.plot.vb.viewRange()[0][0], 703.0, delta=1.5)
        # A zoom is of both, and stays.
        below.plot.vb.setXRange(706.0, 712.0, padding=0)
        self.assertAlmostEqual(above.plot.vb.viewRange()[0][1], 712.0, delta=0.5)
        window.set_split(713.0)
        settle(30)
        self.assertAlmostEqual(above.plot.vb.viewRange()[0][1], 712.0, delta=0.5)

    def test_two_graphs_stay_under_each_other_from_high_to_low(self) -> None:
        def lefts(*views) -> list[list[float]]:
            """Where energies stand in the window."""
            return [
                [view.getViewWidget().mapTo(window, view.getViewWidget().mapFromScene(view.mapViewToScene(QPointF(x, 0.0)))).x()
                 for x in (706.0, 716.0)] for view in views
            ]

        window = self.open("peak")  # binding energies
        views = [look.plot.vb for look in looks(window)]
        window.look.put_styles({"bottom numbers": {"size": 20.0}})  # (its right end has more room now)
        settle(50)
        np.testing.assert_allclose(*lefts(*views), atol=2)
        window.set_axis_mode("kinetic")
        np.testing.assert_allclose(*lefts(*views), atol=2)
        window = self.open("sum rules")
        views = [look.plot.vb for look in window.looks]
        window.looks[1].open_dialog("bottom")
        type_in(window.looks[1].dialog, "from", "730")
        type_in(window.looks[1].dialog, "to", "700")
        settle(50)
        self.assertEqual([view.xInverted() for view in views], [True, True])
        np.testing.assert_allclose(*lefts(*views), atol=2)
        for view, integral in zip(views, (window.box_r, window.box_xmcd)):  # at the purple axes
            np.testing.assert_allclose(*lefts(view, integral), atol=3)

    def test_invert_axis_of_the_menu_is_of_one_graph(self) -> None:
        for name in ("peak", "sum rules", "moment", "stitch"):
            with self.subTest(window=name):
                above, below = looks(self.open(name))[:2]
                views = [above.plot.vb, below.plot.vb]
                usual = views[0].xInverted()
                for view, other in (views, views[::-1]):
                    invert = view.menu.ctrl[0].invertCheck
                    for turned in (not usual, usual):
                        view.menu.updateState()  # (as when it opens)
                        invert.click()
                        for one in views:
                            one.autoRange()  # View All
                        self.assertEqual([view.xInverted(), other.xInverted()], [turned, usual])

    def test_a_typed_range_is_of_both_graphs_when_the_menu_turned_one(self) -> None:
        for name in ("peak", "sum rules", "moment", "stitch"):
            for number in (0, 1):
                with self.subTest(window=name, inverted=number):
                    two = looks(self.open(name))[:2]
                    views = [look.plot.vb for look in two]
                    views[number].invertX(not views[number].xInverted())  # Invert Axis of the menu
                    turned = [view.xInverted() for view in views]
                    low, high = views[0].viewRange()[0]
                    middle = round((low + high) / 2, 1)
                    two[number].set("bottom", "from", middle)  # at the left end of the upper graph
                    for view in views[::-1]:
                        view.autoRange()  # View All
                        self.assertEqual([one.xInverted() for one in views], [turned[0]] * 2)
                        self.assertAlmostEqual(view.viewRange()[0][turned[0]], middle)
                    two[number].automatic("bottom")
                    self.assertEqual([view.xInverted() for view in views], turned)

    def test_invert_axis_of_the_menu_while_a_range_is_typed_is_not_kept(self) -> None:
        look = looks(self.open("stitch"))[0]
        look.set("bottom", "from", 715.0)
        look.set("bottom", "to", 706.0)
        look.plot.vb.invertX(False)  # Invert Axis unticked
        look.plot.vb.autoRange()
        self.assertTrue(look.plot.vb.xInverted())  # as it is typed
        look.automatic("bottom")
        self.assertFalse(look.plot.vb.xInverted())

    def test_the_energy_scale_turns_both_graphs_whatever_the_menu_did(self) -> None:
        window = self.open("peak")  # binding energies
        views = [look.plot.vb for look in looks(window)]
        views[0].invertX(False)  # Invert Axis of the menu
        window.set_axis_mode("kinetic")
        self.assertEqual([view.xInverted() for view in views], [False, False])
        window.set_axis_mode("binding")
        self.assertEqual([view.xInverted() for view in views], [True, True])

    def test_an_axis_with_a_fixed_width_takes_the_room_it_needs(self) -> None:
        look = self.open("stitch").looks[0]
        axis = look.axes["left"]
        self.assertEqual(axis.width(), 66.0)
        look.set("left", "title", "Counts")
        self.assertEqual(axis.width(), 66.0)
        look.set("left", "decimals", 3)
        look.put_styles({"left title": {"size": 22.0}, "left numbers": {"size": 22.0}})
        settle(60)
        self.assertGreater(axis.width(), 90.0)
        picture = QImage(10, 10, QImage.Format.Format_ARGB32)
        painter = QPainter(picture)
        numbers = min(rect.left() for rect, _flags, _text in axis.generateDrawSpecs(painter)[2])
        painter.end()
        title = axis.label.mapRectToParent(axis.label.boundingRect())
        self.assertGreater(numbers, title.center().x() + 0.3 * title.width())  # (its box is higher than its letters)
        look.automatic("left")
        look.put_styles({"left title": {}, "left numbers": {}})
        settle(60)
        self.assertEqual(axis.width(), 66.0)

    def test_a_click_on_an_axis_adds_no_node(self) -> None:
        window = self.open("baseline")
        look = window.looks[0]
        window.btn_add_node.setChecked(True)
        count = len(window._nodes)
        double_click(look, numbers_place(look, "left"))
        self.assertTrue(look.dialog.isVisible())
        double_click(look, look.axes["bottom"].label.sceneBoundingRect().center())
        type_over(look, "E")
        self.assertEqual(len(window._nodes), count)
        look.set("left", "from", -100.0)
        place = look.plot.vb.sceneBoundingRect().center()
        QTest.mouseClick(look.plot.getViewWidget().viewport(), LEFT, pos=on_screen(look, place))
        self.assertEqual(len(window._nodes), count + 1)

    def test_another_pixel_has_the_typed_end_and_all_of_its_points(self) -> None:
        window = self.open("xmld")
        look = window.look
        look.set("left", "from", 0.0)
        look.set("left", "title", "I_{0}")
        tops = []
        for column in range(3):
            window.show_pixel(0, column)
            settle(30)
            low, high = look.plot.vb.viewRange()[1]
            self.assertEqual(low, 0.0)
            tops.append(high)
        self.assertLess(tops[0] + 0.5, tops[1])
        self.assertLess(tops[1] + 0.5, tops[2])
        self.assertEqual(look.axes["left"].own["title"], "I_{0}")

    def test_the_names_of_the_reference_fit_stay_with_their_curves(self) -> None:
        window = self.open("reference")
        look = window.look
        names = [label.text for _sample, label in look.legend.items]
        self.assertEqual(names[0], "ROI (12 px)")
        self.assertIn("Fe2O3 &lt;a&gt;", names[2])
        # Export… writes the names of the curves in the header of its file.
        curves = [name for name, _x, _y in graph_dialogs._curves_of(look.plot)]
        self.assertTrue(curves[2].startswith("Fe2O3 <a> "), curves)
        for row in (1, 3):
            double_click(look, look.legend.items[row][1].sceneBoundingRect().center())
            type_over(look, f"name {row}")
        look.set("left", "from", -0.05)
        window._roi_spectrum = lambda _id: (10.0 * FEO, {"pixels": 3})
        window.refresh_try()
        settle(30)
        now = [label.text for _sample, label in look.legend.items]
        self.assertEqual((now[0], now[1], now[3]), ("ROI (3 px)", "name 1", "name 3"))
        self.assertAlmostEqual(look.plot.vb.viewRange()[1][0], -0.05)
        self.assertIn("FeO", window.lbl_try.text())
        # Another reference in its place has a name of its own.
        for number in range(12):
            window.table.selectRow(1)
            window.remove_selected()
            settle(30)
            window.add_reference(f"other {number}", E, FE2O3)
            window.refresh_try()
            self.assertIn(f"other {number}", look.legend.items[2][1].text)
            double_click(look, look.legend.items[2][1].sceneBoundingRect().center())
            type_over(look, "typed")

    def test_the_marks_of_the_slice_viewer_and_the_names_of_a_path(self) -> None:
        window = self.open("slices")
        look = window.panel.looks[1]  # along kx
        look.set("bottom", "step", 0.5)
        look.set("bottom", "from", -1.0)
        settle(30)
        mark, before = window.panel.crossing["x"].mark, window.indices["x"]
        start = look.plot.vb.mapViewToScene(QPointF(mark.value(), look.plot.vb.viewRange()[1][0]))
        drag(look, QPointF(start.x(), look.plot.vb.sceneBoundingRect().center().y()), (40.0, 0.0))
        self.assertGreater(window.indices["x"], before)
        self.assertEqual(look.typed("bottom"), {"step": 0.5, "from": -1.0})
        self.assertAlmostEqual(look.plot.vb.viewRange()[0][0], -1.0)
        *_crossing, line, area, _plane = window.panel.looks
        window.draw_path("y", [(-1.0, 43.0), (0.0, 44.0), (0.4, 45.0)])
        line.set("bottom", "step", 1.0)
        QTest.keyClicks(window.panel.edit_names, "A B C")
        settle(50)
        self.assertEqual(drawn_numbers(line.axes["bottom"]), ["A", "B", "C"])
        # An area cut along another axis: that is another graph.
        window.draw_area("y", (-1.0, 43.0), (0.8, 1.5))
        area.set("bottom", "from", 0.0)
        window.draw_area("z", (-1.0, -1.0), (0.8, 1.5))
        self.assertEqual(area.typed("bottom"), {})

    def test_the_components_and_the_values_of_the_pca(self) -> None:
        window = self.open("pca")
        spectrum, scree, _cluster, cumulative = window.looks
        scree.set("left", "from", 0.01)
        self.assertAlmostEqual(scree.plot.vb.viewRange()[1][0], -2.0)  # a log axis
        cumulative.set("left", "from", 0.9)
        cumulative.set("left", "from", None)
        self.assertLess(cumulative.plot.vb.viewRange()[1][0], 0.0)
        spectrum.set("bottom", "title", "E")
        window.component.setValue(2)
        self.assertEqual(spectrum.typed("bottom"), {"title": "E"})
        self.assertEqual(spectrum.axes["bottom"].labelText, window.source.axis_label("z"))


if __name__ == "__main__":
    unittest.main()
