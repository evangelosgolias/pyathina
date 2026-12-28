"""A settings file with a damaged or hand-edited value: what cannot be read is
as if it were not there, and the window or dialog opens all the same."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication, QWidget

from pyathina.band_sharpen_dialog import SETTINGS_KEY, SharpenDialog
from pyathina.export_dialogs import GRAPHICS_DEFAULTS, ExportGraphicsDialog
from pyathina.figure_export import FigureLayout, FigureSettings
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.models import ImageStack
from pyathina.profile_style import PROFILE_CURVE_STYLE_SETTINGS_KEY, ProfileCurveStyle, stored_profile_curve_payload
from pyathina.settings import app_settings
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import restore_geometry, save_geometry
from tests.qt_cleanup import dispose

WRONG = (None, "x", -1, 1e308, float("nan"), float("inf"), 10**25, [], ["x"], {}, {"x": 1}, True)


class DamagedSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setting(self, key: str, value: str) -> None:
        settings = app_settings()
        before = settings.value(key, None)
        self.addCleanup(lambda: settings.remove(key) if before is None else settings.setValue(key, before))
        settings.setValue(key, value)

    def test_a_window_position(self) -> None:
        window = QWidget()
        self.addCleanup(dispose, window)
        window.resize(321, 234)
        self.setting("window_geometry/of_a_test", "")
        save_geometry(window, "of_a_test")
        good = app_settings().value("window_geometry/of_a_test")
        for damaged in ("01d9é0cb", good[:30] + "é" + good[31:60], "µ", "x"):
            with self.subTest(damaged=damaged[:8]):
                app_settings().setValue("window_geometry/of_a_test", damaged)
                self.assertFalse(restore_geometry(window, "of_a_test"))
        app_settings().setValue("window_geometry/of_a_test", good)
        window.resize(100, 100)
        self.assertTrue(restore_geometry(window, "of_a_test"))
        self.assertEqual((window.width(), window.height()), (321, 234))

    def test_the_second_derivative(self) -> None:
        stack = ImageStack(np.random.default_rng(1).random((4, 12, 14)), name="bands")
        good = {"method": "curvature1d", "width": 7, "times": 3, "factor": 0.2, "negate": False, "axes": ["y"]}
        self.setting(SETTINGS_KEY, "")

        def opened(last: object) -> SharpenDialog:
            app_settings().setValue(SETTINGS_KEY, json.dumps(last))
            dialog = SharpenDialog(stack)
            self.addCleanup(dispose, dialog)
            return dialog

        def numbers(dialog: SharpenDialog) -> dict:
            return {"width": dialog.spin_width.value(), "times": dialog.spin_times.value(), "factor": dialog.spin_factor.value()}

        self.assertEqual(numbers(opened(good)), {key: good[key] for key in ("width", "times", "factor")})
        usual = numbers(opened({}))
        for key in good:
            for wrong in WRONG:
                with self.subTest(key=key, wrong=str(wrong)):
                    shown = numbers(opened({**good, key: wrong}))
                    others = [name for name in usual if name != key]
                    self.assertEqual([shown[name] for name in others], [good[name] for name in others])
                    if key in usual and wrong != -1:
                        self.assertEqual(shown[key], usual[key])

    def test_the_usual_curve_of_a_graph(self) -> None:
        # No graph opened any more: float("x").
        good = {"width": 2.0, "opacity": 0.5, "symbol": "o", "fill_enabled": True}
        self.setting(PROFILE_CURVE_STYLE_SETTINGS_KEY, json.dumps(good))
        self.assertEqual(stored_profile_curve_payload(), good)
        usual = ProfileCurveStyle().to_dict()
        for key in good:
            for wrong in ("x", ["x"], {"x": 1}, None, float("nan")):
                if type(wrong) is type(good[key]):
                    continue  # (another symbol is known by its name)
                with self.subTest(key=key, wrong=wrong):
                    app_settings().setValue(PROFILE_CURVE_STYLE_SETTINGS_KEY, json.dumps({**good, key: wrong}))
                    style = ProfileCurveStyle.from_dict(stored_profile_curve_payload()).to_dict()
                    self.assertEqual({name: style[name] for name in good}, {**good, key: usual[key]})

    def test_export_graphics(self) -> None:
        def measure(settings: FigureSettings) -> FigureLayout:
            whole = QRectF(0.0, 0.0, settings.width_pt, settings.height_pt)
            return FigureLayout(
                width=whole.width(), height=whole.height(), source=whole,
                plot=QRectF(30.0, 25.0, whole.width() - 40.0, whole.height() - 30.0), screen_dpi=72.0,
            )

        def opened(remembered: dict | None) -> ExportGraphicsDialog:
            dialog = ExportGraphicsDialog(
                Path("closeup"), window_size_pt=(400.0, 300.0), window_font_pt=13.0, square_pixels=True,
                measure=measure, remembered=remembered,
            )
            self.addCleanup(dispose, dialog)
            return dialog

        good = {**GRAPHICS_DEFAULTS, "width_pt": 200.0, "font_pt": 10.0, "units": "pt", "axes_only": False}
        usual, own = opened(None).remembered(), opened(good).remembered()
        self.assertNotEqual(usual, own)
        self.assertEqual({key: own[key] for key in ("width_pt", "font_pt", "units", "axes_only")},
                         {key: good[key] for key in ("width_pt", "font_pt", "units", "axes_only")})
        for key in good:
            for wrong in ("x", ["x"], {"x": 1}, None, float("inf"), float("nan")):
                with self.subTest(key=key, wrong=wrong):
                    self.assertEqual(opened({**good, key: wrong}).remembered()[key], usual[key])

    def test_the_import_profiles(self) -> None:
        self.setting(HDF5ImportProfileDialog.SETTINGS_KEY, "")
        for damaged in ("-1", "null", "true", '"x"', "{}", '[1, {"name": "mine"}]'):
            with self.subTest(damaged=damaged):
                app_settings().setValue(HDF5ImportProfileDialog.SETTINGS_KEY, damaged)
                dialog = HDF5ImportProfileDialog()
                self.addCleanup(dispose, dialog)
                self.assertEqual([one["name"] for one in dialog._profiles], ["mine"] if "mine" in damaged else [])

    def test_the_grabbed_colors(self) -> None:
        window = StackDisplayWindow("of a test", ImageStack(np.arange(48.0).reshape(3, 4, 4), name="Fe"), "Fe")
        self.addCleanup(dispose, window)
        editor = window.viewer.hist.gradient
        before = editor.saveState()
        told = []
        editor.sigGradientChanged.connect(lambda *_: told.append(1))
        for damaged in (
            {**before, "mode": ["x"]}, {**before, "mode": "x"}, {**before, "ticks": []}, {**before, "ticks": [1]},
            {"mode": "rgb"},
        ):
            with self.subTest(damaged=str(damaged)[:60]), self.assertLogs("pyathina", "WARNING"):
                window.apply_grabbed_display_settings({"gradient": damaged})
            self.assertEqual(editor.saveState(), before)
        told.clear()
        good = {"mode": "rgb", "ticks": [(0.0, (0, 0, 0, 255)), (1.0, (255, 0, 0, 255))], "ticksVisible": False}
        window.apply_grabbed_display_settings({"gradient": good})
        self.assertEqual(sorted(editor.saveState()["ticks"]), good["ticks"])
        self.assertTrue(told)  # (its signals were still blocked, and the image kept its old colors)


if __name__ == "__main__":
    unittest.main()
