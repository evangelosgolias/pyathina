"""The colormap menu of an image window (right-click on its colour bar):
pyqtgraph lists matplotlib's colormaps there when matplotlib is installed,
which athina requires (the Mac app had no matplotlib, so no such section).
athina reads them from matplotlib.colormaps: pyqtgraph read them through
matplotlib.pyplot, whose first import built matplotlib's font cache, 11 s
when the first image window opened."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication

from pyathina import colormaps
from pyathina.models import ImageStack
from pyathina.stack_display import StackDisplayWindow
from tests.qt_cleanup import dispose

ROOT = Path(__file__).resolve().parent.parent


def submenu(menu, title: str):
    return next(action.menu() for action in menu.actions() if action.text() == title)


class ColormapMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_athina_and_its_app_come_with_matplotlib(self) -> None:
        with open(ROOT / "pyproject.toml", "rb") as handle:
            dependencies = tomllib.load(handle)["project"]["dependencies"]
        self.assertIn("matplotlib", dependencies)
        pins = (ROOT / "standalone" / "constraints.txt").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(line.startswith("matplotlib==") for line in pins))

    def test_an_image_window_offers_matplotlibs_colormaps(self) -> None:
        window = StackDisplayWindow(
            "id", ImageStack(np.random.default_rng(0).random((1, 8, 8)), name="img"), "img", None
        )
        self.addCleanup(dispose, window)
        menu = window.viewer.hist.gradient.menu
        self.assertIn("matplotlib", [action.text() for action in menu.actions()])
        families = submenu(menu, "matplotlib")
        self.assertTrue({"Diverging", "Cyclic", "Qualitative"} <= {a.text() for a in families.actions()})
        diverging = submenu(families, "Diverging")
        diverging.aboutToShow.emit()
        entry = next(a for a in diverging.actions() if a.data() is not None and "coolwarm" in str(a.data()))
        entry.trigger()
        import matplotlib

        expected = np.asarray(matplotlib.colormaps["coolwarm"]([0.0, 0.25, 0.5, 0.75, 1.0]))[:, :3] * 255
        shown = window.viewer.hist.gradient.getLookupTable(5, alpha=False)
        # pyqtgraph interpolates between the map's handles, matplotlib looks
        # up its table of 256: up to 4 in 255 apart along coolwarm.
        np.testing.assert_allclose(shown, expected, atol=4.5)

    def test_the_maps_are_those_pyqtgraphs_own_readers_give(self) -> None:
        # The same names, and for every one the same ColorMap, as pyqtgraph
        # reads through matplotlib.pyplot.
        own_list = colormaps.PYQTGRAPH_READERS["listMaps"]
        own_get = colormaps.PYQTGRAPH_READERS["getFromMatplotlib"]
        names = pg.colormap.listMaps(source="matplotlib")
        self.assertEqual(names, own_list(source="matplotlib"))
        self.assertGreater(len(names), 100)
        for name in names:
            with self.subTest(name=name):
                expected = own_get(name)
                pg.colormap._mapCache.pop(name, None)
                read = pg.colormap.get(name, source="matplotlib")
                pg.colormap._mapCache.pop(name, None)
                self.assertEqual(read.name, expected.name)
                np.testing.assert_array_equal(read.pos, expected.pos)
                np.testing.assert_array_equal(read.color, expected.color)
        with self.assertRaises(ValueError):
            pg.colormap.getFromMatplotlib("no_such_map")
        # The other sources stay pyqtgraph's.
        self.assertEqual(pg.colormap.listMaps(), own_list())

    def test_the_menu_needs_neither_pyplot_nor_a_font_cache(self) -> None:
        # In a new athina with an empty matplotlib folder: the first image
        # window's menu, every matplotlib family of it opened.
        script = (
            "import sys, numpy as np\n"
            "from PyQt6.QtWidgets import QApplication\n"
            "app = QApplication([])\n"
            "from pyathina.models import ImageStack\n"
            "from pyathina.stack_display import StackDisplayWindow\n"
            "w = StackDisplayWindow('id', ImageStack(np.zeros((1, 4, 4)), name='i'), 'i', None)\n"
            "families = next(a.menu() for a in w.viewer.hist.gradient.menu.actions() if a.text() == 'matplotlib')\n"
            "for a in families.actions():\n"
            "    a.menu().aboutToShow.emit()\n"
            "print(sum(len(a.menu().actions()) for a in families.actions()),\n"
            "      'matplotlib.pyplot' in sys.modules, 'matplotlib.font_manager' in sys.modules)\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLCONFIGDIR=folder, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT))
            done = subprocess.run(
                [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            entries, pyplot, font_manager = done.stdout.split()[-3:]
            self.assertGreater(int(entries), 50)
            self.assertEqual((pyplot, font_manager), ("False", "False"))
            self.assertEqual(os.listdir(folder), [])  # no font cache was built


if __name__ == "__main__":
    unittest.main()
