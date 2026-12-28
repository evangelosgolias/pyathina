"""What is typed into a number box counts for the button pressed next, and a
comma is the decimal point (both 2026-12-13): toolbar buttons do not take the
focus, so Run fit, Save and Subtract went on with the number from before, and
3,67 became 367."""

from __future__ import annotations

import gc
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QLocale, QPoint, QPointF, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QDoubleSpinBox,
    QInputDialog,
    QLineEdit,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina import drawing, number_boxes
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.peak_fit import PEAK_FIT_METADATA_KEY
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.sum_rules import SUM_RULES_METADATA_KEY
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.toolbar import ToolButton
from pyathina.ui_features import CompactDoubleSpinBox, ExactDoubleSpinBox
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_sum_rules import fe_spectra

LEFT = Qt.MouseButton.LeftButton


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        number_boxes.install()  # as main() and the main window do

    def show(self, window):
        self.addCleanup(dispose, window)
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        return window

    def type_into(self, box, text: str) -> None:
        box.setFocus()
        self.assertIs(QApplication.focusWidget(), box)
        box.selectAll()
        QTest.keyClicks(box, text)


class BoxTests(_Case):
    def setUp(self) -> None:
        self.window = QWidget()
        layout = QVBoxLayout(self.window)
        self.button = ToolButton("Save", "save")
        self.plain, self.compact, self.whole = QDoubleSpinBox(), CompactDoubleSpinBox(), QSpinBox()
        self.changes = []
        for widget in (self.button, self.plain, self.compact, self.whole):
            layout.addWidget(widget)
        for box in (self.plain, self.compact, self.whole):
            box.setRange(-10000, 10000)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self.changes.append)
        self.plain.setDecimals(3)
        self.compact.setDecimals(12)
        self.show(self.window)

    def test_a_press_elsewhere_takes_what_was_typed(self) -> None:
        for box, text, value in ((self.plain, "3.67", 3.67), (self.compact, "2e-5", 2e-5), (self.whole, "12", 12)):
            with self.subTest(box=type(box).__name__):
                self.changes.clear()
                self.type_into(box, text)
                QTest.mousePress(box.lineEdit(), LEFT)  # in the box: still typing
                self.assertEqual(self.changes, [])
                QTest.mousePress(self.button, LEFT)
                self.assertEqual(box.value(), value)
                self.assertEqual(self.changes, [value])
                self.assertIs(QApplication.focusWidget(), box)
                self.assertFalse(box.lineEdit().hasSelectedText())

    def test_a_number_not_typed_or_not_finished_stays(self) -> None:
        self.compact.setValue(1.234567891123)  # shown with 8 digits
        self.changes.clear()
        self.compact.setFocus()
        QTest.mousePress(self.button, LEFT)
        self.assertEqual(self.compact.value(), 1.234567891123)
        self.type_into(self.compact, "5e")
        QTest.mousePress(self.button, LEFT)
        self.assertEqual(self.compact.value(), 1.234567891123)
        self.assertEqual(self.compact.text(), "1.2345679")
        self.assertEqual(self.changes, [])

    def test_a_comma_is_the_decimal_point(self) -> None:
        self.plain.setSuffix(" a.u.")  # its points are not the number's
        for box in (self.plain, self.compact):
            shown = []
            box.lineEdit().textChanged.connect(shown.append)
            self.type_into(box, "-3,67")
            self.assertEqual([text.removesuffix(" a.u.") for text in shown], ["-", "-3", "-3.", "-3.6", "-3.67"])
            box.interpretText()
            self.assertEqual(box.value(), -3.67)
            QApplication.clipboard().setText("12,5")
            box.selectAll()
            box.lineEdit().paste()  # as its menu does
            self.assertTrue(box.text().startswith("12.5"))
            QTest.mousePress(self.button, LEFT)
            self.assertEqual(box.value(), 12.5)
        QApplication.clipboard().setText("1,234.5")  # this one has its point
        self.plain.selectAll()
        self.plain.lineEdit().paste()
        self.plain.interpretText()
        self.assertEqual(self.plain.value(), 1234.5)

    def test_an_exponent_can_be_typed_in_every_box(self) -> None:
        # The plain box refused the "e": 2e-5 became 25.
        self.plain.setDecimals(6)
        self.plain.setSuffix(" µm")
        for box in (self.plain, self.compact):
            for text, value in (("2e-5", 2e-5), ("-1,5E+2", -150.0), ("3e", 0.25), ("x4", 4.0)):
                with self.subTest(box=type(box).__name__, text=text):
                    box.setValue(0.25)
                    self.type_into(box, text)
                    box.interpretText()
                    self.assertEqual(box.value(), value)

    def test_the_minus_that_athina_writes(self) -> None:
        # −0.32, as in Calibrate and beside an axis: typed it was 0.32 in a
        # plain box, and the others took it neither typed nor pasted.
        exact = ExactDoubleSpinBox(3)
        self.window.layout().addWidget(exact)
        exact.show()
        for box in (self.plain, self.compact, exact):
            for text, value in (("\u22120.32", -0.32), ("\u22120,32", -0.32), ("\u22122e2", -200.0), ("-0.32", -0.32)):
                with self.subTest(box=type(box).__name__, text=text):
                    box.setValue(7)
                    self.type_into(box, "")
                    for sign in text:  # keyClicks() knows no such sign
                        key = QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, sign)
                        QApplication.sendEvent(box, key)
                    number_boxes.take_typed()
                    self.assertEqual(box.value(), value)
                    box.setValue(7)
                    box.selectAll()
                    box.lineEdit().insert(text)  # as Paste does
                    number_boxes.take_typed()
                    self.assertEqual(box.value(), value)
            for text in ("\u22121,234.5", "\u22121.234,5"):  # only pasted: a typed comma is the point
                with self.subTest(box=type(box).__name__, text=text):
                    box.setRange(-2000, 2000)
                    box.setValue(7)
                    box.selectAll()
                    box.lineEdit().insert(text)
                    number_boxes.take_typed()
                    self.assertEqual(box.value(), -1234.5)

    def test_spaces_between_the_thousands(self) -> None:
        # Only the 12 of 12 000 was taken.
        threshold = ExactDoubleSpinBox(6)
        self.window.layout().addWidget(threshold)
        threshold.show()
        for box in (self.plain, self.compact, threshold):
            with self.subTest(box=type(box).__name__):
                box.setRange(-1e6, 1e6)
                self.type_into(box, "12 000")
                box.interpretText()
                self.assertEqual(box.value(), 12000.0)

    def test_a_number_the_box_cannot_take_is_refused_whole(self) -> None:
        # 3,5 and 3.5 were 35 in a whole-number box; 2e9 was 2 where 1000 is
        # the limit, and 1.25e2 was 1.25 in a box of three decimals.
        pressed = []
        self.button.clicked.connect(lambda: pressed.append(True))
        cases = [(self.plain, "1.25e2", 125.0), (self.plain, "2,5E-1", 0.25), (self.plain, "2e-5", 2e-5)]
        cases += [(self.compact, "1.25e2", 125.0), (self.whole, "35", 35)]
        cases += [(box, text, None) for box in (self.plain, self.compact) for text in ("2e9", "2e")]
        cases += [(self.whole, text, None) for text in ("3,5", "3.5", ".5", ",5", "2e1", "2e-5", "1,234")]
        # The minus was left out of a box from 0 on, and the 5 taken.
        cases += [(box, text, None) for box in (self.plain, self.compact, self.whole) for text in ("-5", "-12")]
        cases += [(box, text, None) for box in (self.plain, self.compact) for text in ("-0.5", "-3,75")]
        for tracking in (False, True):
            for box, text, value in cases:
                with self.subTest(box=type(box).__name__, text=text, tracking=tracking):
                    box.setRange(0, 1000)
                    box.setKeyboardTracking(tracking)
                    box.setValue(7)
                    self.type_into(box, text)
                    self.assertEqual(box.text(), text.replace(",", "."))
                    pressed.clear()
                    QTest.mouseClick(self.button, LEFT)  # not with another number
                    self.assertEqual((box.value(), len(pressed)), (7, 0) if value is None else (value, 1))
                    QTest.mouseClick(self.button, LEFT)
                    self.assertEqual((box.value(), pressed[-1]), (7 if value is None else value, True))

    def test_a_minus_typed_over_the_number_and_its_unit(self) -> None:
        # Three clicks mark the unit, too: at -0 Qt wrote it again, 0.000 eV,
        # and the box went on with 0.
        for box, text in ((self.plain, "-0.32"), (self.plain, "-5"), (self.whole, ".5"), (self.whole, "-0.5")):
            with self.subTest(box=type(box).__name__, text=text):
                box.setRange(0, 1000)
                box.setSuffix(" eV")
                box.setKeyboardTracking(True)
                box.setValue(7)
                box.setFocus()
                box.lineEdit().selectAll()
                QTest.keyClicks(box, text)
                self.assertEqual(box.text(), f"{text} eV")
                self.assertFalse(number_boxes.take_typed())
                self.assertEqual(box.value(), 7)

    def test_return_and_leaving_refuse_too(self) -> None:
        returned = []
        self.whole.editingFinished.connect(lambda: returned.append(self.whole.value()))
        self.whole.setValue(7)
        self.type_into(self.whole, "3.5")
        QTest.keyClick(self.whole, Qt.Key.Key_Return)
        self.assertEqual((self.whole.text(), returned), ("7", []))
        QTest.keyClicks(self.whole, "8")  # in place of the 7
        QTest.keyClick(self.whole, Qt.Key.Key_Return)
        self.assertEqual(returned, [8])
        self.type_into(self.whole, "9,5")
        self.plain.setFocus()
        self.assertEqual(self.whole.text(), "8")

    def test_cancel_is_pressed_whatever_was_typed(self) -> None:
        pressed = []
        self.button.clicked.connect(lambda: pressed.append(True))
        for text in ("Cancel", "&Cancel"):  # with its Alt key on Linux
            self.button.setText(text)
            pressed.clear()
            self.type_into(self.whole, "3.5")
            QTest.mouseClick(self.button, LEFT)
            self.assertEqual(pressed, [True], text)

    def test_what_fills_a_box_waits_until_the_typing_has_ended(self) -> None:
        filled = []

        def fill() -> None:
            if not number_boxes.after_typing(self.plain, fill):
                filled.append(self.plain.value())

        fill()
        self.assertEqual(filled, [0.0])  # nobody types: at once
        ends = {
            "Return": lambda: QTest.keyClick(self.plain, Qt.Key.Key_Return),
            "another box": lambda: self.whole.setFocus(),
            "a button that takes no focus": lambda: QTest.mousePress(self.button, LEFT),
        }
        for number, (how, end) in enumerate(ends.items(), start=2):
            with self.subTest(how):
                filled.clear()
                self.type_into(self.plain, f"{number}.")
                fill()
                fill()  # twice meanwhile, once at the end
                QTest.keyClicks(self.plain, "5")
                self.assertEqual((filled, self.plain.text()), ([], f"{number}.5"))
                end()
                self.assertEqual(filled, [number + 0.5])

    def test_a_step_does_not_go_on_from_half_a_number(self) -> None:
        # Up, an arrow or the wheel made 3.5 a 3, and 2e12 a 20.
        for box, text, values in (
            (self.whole, "3.5", (7, 8)), (self.whole, "12", (13, 14)), (self.plain, "2e12", (7.0, 8.0)),
            (self.plain, "1.25e2", (126.0, 127.0)), (self.compact, "2e12", (7.0, 8.0)),
        ):
            box.setRange(0, 1000)
            box.setKeyboardTracking(True)
            for step in ("key", "arrow", "wheel"):
                with self.subTest(box=type(box).__name__, text=text, step=step):
                    box.setValue(7)
                    self.type_into(box, text)
                    for value in values:
                        self.step_up(box, step)
                        self.assertEqual(box.value(), value)

    def step_up(self, box, how: str) -> None:
        if how == "key":
            QTest.keyClick(box, Qt.Key.Key_Up)
        elif how == "arrow":
            option = QStyleOptionSpinBox()
            box.initStyleOption(option)
            arrow = box.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, box
            )
            QTest.mouseClick(box, LEFT, pos=arrow.center())
        else:
            self.wheel(box)

    def wheel(self, box) -> None:
        at = QPoint(5, 5)
        QApplication.sendEvent(box, QWheelEvent(
            QPointF(at), QPointF(box.mapToGlobal(at)), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        ))

    def test_the_wheel_over_another_box_leaves_no_dead_button(self) -> None:
        pressed = []
        self.button.clicked.connect(lambda: pressed.append(True))
        self.type_into(self.whole, "3.5")
        self.plain.setFocus(Qt.FocusReason.MouseFocusReason)  # as Qt does for the wheel
        self.wheel(self.plain)
        QTest.mouseClick(self.button, LEFT)
        self.assertEqual(pressed, [True])

    def test_numbers_with_spaces(self) -> None:
        # 12 000 above the limit went on with the 7; two cells became 1213.
        pressed = []
        self.button.clicked.connect(lambda: pressed.append(self.compact.value()))
        for limit, text, value in ((1e3, "12 000", 7.0), (1e6, "12 13", 7.0), (1e6, "12\t130", 7.0), (1e6, "12 000", 12000.0)):
            with self.subTest(text=text, limit=limit):
                self.compact.setRange(0, limit)
                self.compact.setValue(7)
                self.compact.setFocus()
                QApplication.clipboard().setText(text)
                self.compact.selectAll()
                self.compact.lineEdit().paste()
                pressed.clear()
                QTest.mouseClick(self.button, LEFT)
                self.assertEqual(pressed, [value] if value != 7.0 else [])
                self.assertEqual(self.compact.value(), value)

    def test_pasted_numbers_with_the_thousands_apart(self) -> None:
        # 1,234.5 was refused in the threshold boxes (1.42.12 took it).
        threshold = ExactDoubleSpinBox(6)
        self.window.layout().addWidget(threshold)
        threshold.show()
        for box in (self.plain, self.compact, threshold):
            box.setRange(-1e7, 1e7)
            for text, value in (
                ("1,234.5", 1234.5), ("1.234,5", 1234.5), ("-1,234,567.25", -1234567.25),
                ("1.234.567,25", 1234567.25), ("1,234", 1.234), ("0,125", 0.125),
            ):
                with self.subTest(box=type(box).__name__, text=text):
                    box.setValue(0.0)
                    box.setFocus()
                    QApplication.clipboard().setText(text)
                    box.selectAll()
                    box.findChild(QLineEdit).paste()
                    box.interpretText()
                    self.assertEqual(box.value(), value)

    def test_every_box_uses_the_point(self) -> None:
        # Whatever the computer's number format: where that has a decimal
        # comma, 3.67 became 367.
        self.assertEqual(QLocale().decimalPoint(), ".")
        self.assertEqual(QLocale(), QLocale.c())


class QtMadeBoxTests(_Case):
    """The box of Set scale…, Scale bar… and Clean Up Experiment… is made by
    Qt: PyQt refused its line edit in an "Unexpected error" box, and 3,67
    was 367."""

    def typed(self, ask, text: str):
        """What ``ask`` gives when ``text`` is typed into its dialog."""

        def answer() -> None:
            dialog = QApplication.activeModalWidget()
            if dialog is None or not isinstance(QApplication.focusWidget(), QDoubleSpinBox | QSpinBox):
                QTimer.singleShot(1, answer)
                return
            try:
                box = QApplication.focusWidget()
                box.selectAll()
                del box
                gc.collect()  # nothing in Python keeps the box or its parts
                QTest.keyClicks(QApplication.focusWidget(), text)
                QTest.keyClick(dialog, Qt.Key.Key_Return)
            finally:
                dialog.close()

        QTimer.singleShot(0, answer)
        return ask()

    def test_ok_can_be_pressed_after_a_refused_number(self) -> None:
        # The number from before was back, but OK stayed greyed out.
        for ask, value in (
            (lambda: QInputDialog.getInt(None, "Random sample", "Images:", 7, 1, 100), 7),
            (lambda: QInputDialog.getDouble(None, "Clean up", "Limit:", 7.0, 0.0, 100.0, 1), 7.0),
        ):
            enabled = []

            def answer() -> None:
                dialog = QApplication.activeModalWidget()
                box = QApplication.focusWidget()
                if dialog is None or not isinstance(box, QDoubleSpinBox | QSpinBox):
                    QTimer.singleShot(1, answer)
                    return
                try:
                    box.selectAll()
                    QTest.keyClicks(box, "2e5")
                    ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
                    for _press in range(2):
                        QTest.mouseClick(ok, LEFT)
                        enabled.append(ok.isEnabled())
                finally:
                    dialog.close()

            QTimer.singleShot(0, answer)
            self.assertEqual(ask(), (value, True))
            self.assertEqual(enabled, [True, True])

    def test_a_comma_and_no_error(self) -> None:
        errors = []
        with patch.object(sys, "excepthook", lambda *error: errors.append(error[1])):
            for text, value in (("3,67", 3.67), ("3.67", 3.67), ("0,5", 0.5), ("1,234,5", 1.2345), ("12", 12.0), ("5e-1", 0.5), ("2e-12", 2e-12)):
                with self.subTest(text=text):
                    self.assertEqual(
                        self.typed(lambda: drawing.ask_scale_bar_length(None, 1.0, "µm"), text), value
                    )
            self.assertEqual(
                self.typed(lambda: QInputDialog.getInt(None, "N", "N:", 7, 1, 99), "12"), (12, True)
            )
            self.assertIsNone(self.typed(lambda: drawing.ask_scale_bar_length(None, 1.0, "µm"), "-7"))
            for text in ("3,5", "3.5"):  # Return leaves the dialog open
                self.assertEqual(
                    self.typed(lambda: QInputDialog.getInt(None, "N", "N:", 7, 1, 99), text), (7, False)
                )
        self.assertEqual(errors, [])


class ToolTests(_Case):
    """Typed, and a button pressed at once: before the 30-45 ms after which a
    change is drawn."""

    def test_run_fit_by_the_button_and_by_its_keys(self) -> None:
        x = np.linspace(80.0, 92.0, 121)
        y = sum(a * np.exp(-(((x - c) / 0.6) ** 2)) for a, c in ((900.0, 84.0), (700.0, 87.67)))
        for how in ("button", "keys"):
            with self.subTest(how=how):
                window = self.show(PeakFitWindow(x, y, source_name="Au", x_label="Binding energy (eV)"))
                component = window.add_element_line("Au", "4f")
                box = window.cards[component.uid].rows["splitting"].spin
                self.type_into(box, "3,67")
                if how == "button":
                    QTest.mouseClick(window.btn_fit, LEFT)
                else:
                    QTest.keyClick(box, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
                self.assertIsNotNone(window.result)
                self.assertEqual(window.result.model.components[0].splitting.value, 3.67)

    def test_peak_fitting_copies_and_saves_what_was_typed(self) -> None:
        x = np.linspace(0.0, 10.0, 101)
        window = self.show(PeakFitWindow(x, np.exp(-((x - 5.0) ** 2)), source_name="s", x_label="x"))
        window.set_background("constant")
        component = window.add_component("gaussian")
        window.refresh()
        self.type_into(window.cards[component.uid].rows["position"].spin, "6.25")
        QTest.mouseClick(window.btn_copy_table, LEFT)
        self.assertIn("6.25", QApplication.clipboard().text().splitlines()[1])
        saved = []
        window.result_ready.connect(saved.extend)
        component = window.model.components[0]
        component.position.fixed = True
        self.type_into(window.cards[component.uid].rows["position"].spin, "4,5")
        QTest.mouseClick(window.btn_save, LEFT)
        (energies, fit, _name, details), *_rest = saved
        self.assertEqual(details[PEAK_FIT_METADATA_KEY]["model"]["components"][0]["position"]["value"], 4.5)
        self.assertAlmostEqual(float(energies[np.argmax(fit)]), 4.5)

    def test_sum_rules_save_what_was_typed(self) -> None:
        window = SumRulesWindow()
        window.set_spectra(*fe_spectra(), names=("plus", "minus"), region_text="")
        self.show(window)
        saved = []
        window.save_requested.connect(saved.append)
        window.set_holes(3.0)
        window.refresh()
        before = dict(window.result.moments)
        self.type_into(window.spin_holes, "6")  # the moment goes with n_h
        QTest.mouseClick(window.btn_save, LEFT)
        record = saved[0][0][3][SUM_RULES_METADATA_KEY]
        self.assertEqual(record["settings"]["holes"], 6.0)
        self.assertAlmostEqual(
            record["moments_mu_b_per_atom"]["orbital"], 2.0 * before["orbital"], places=9
        )

    def test_baseline_subtracts_what_was_typed(self) -> None:
        x = np.linspace(-3.0, 3.0, 61)
        window = self.show(BaselineSubtractionWindow(x, 2.0 - x + 0.5 * x**2, source_name="parabola"))
        window.mode_tabs.setCurrentIndex(0)  # Auto
        window.cmb_auto_type.setCurrentText("poly")
        window.spin_auto_degree.setValue(1)
        window._run_scheduled_baseline_refresh()
        self.assertGreater(np.ptp(window._y - window._baseline), 1.0)
        saved = []
        window.result_ready.connect(lambda *result: saved.append(result))
        self.type_into(window.spin_auto_degree, "2")  # takes all of a parabola
        QTest.mouseClick(window.btn_save_corrected, LEFT)
        np.testing.assert_allclose(saved[0][1], 0.0, atol=1e-9)

    def test_background_subtracts_what_was_typed(self) -> None:
        x = np.arange(12.0)
        y = np.array([1.0, 3.0, 8.0, 20.0, 50.0, 90.0, 60.0, 30.0, 20.0, 6.0, 5.0, 3.0])
        window = self.show(XPSBackgroundSubtractionWindow(x, y, source_name="s"))
        window.cmb_method.setCurrentIndex(window.cmb_method.findData("linear"))
        window.range_region.setRegion((0.0, 11.0))
        window._refresh_background()
        saved = []
        window.result_ready.connect(lambda *result: saved.append(result))
        self.type_into(window.spin_edge_points, "2")  # means 2 at x = 0.5 and 4 at x = 10.5
        QTest.mouseClick(window.btn_save_background, LEFT)
        self.assertAlmostEqual(saved[0][1][0], 1.9)
        self.assertAlmostEqual(saved[0][1][-1], 4.1)


class MenuTests(MainWindowTestCase):
    def test_a_menu_takes_what_was_typed(self) -> None:
        # The Mac's own menu bar sends no mouse press.
        box = QDoubleSpinBox()
        box.setKeyboardTracking(False)
        self.addCleanup(dispose, box)
        menus = self.window.menu_bar_menus()
        self.assertEqual(len(menus), 9)
        with patch.object(QApplication, "focusWidget", return_value=box):
            for value, menu in enumerate(menus, start=1):
                box.selectAll()
                QTest.keyClicks(box, str(value))
                self.assertNotEqual(box.value(), value)
                menu.aboutToShow.emit()
                self.assertEqual(box.value(), value, menu.title())


if __name__ == "__main__":
    unittest.main()
