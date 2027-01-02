"""Render the pictures of the page "Axes, titles, legend and drawing".

Run on a Mac, from the repository root:

    python docs/tools/capture_axes.py              # all of them
    python docs/tools/capture_axes.py axes-dialog  # only these

The controls are those of the Mac, but no window comes on the screen. The data
are those of the example experiment, the preferences are isolated. Writes to
``docs/_static/manual``, as ``capture_manual.py`` does.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "cocoa")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import example_experiment, theme  # noqa: E402
from pyathina.axis_dialog import AxisDialog  # noqa: E402
from pyathina.drawing_palette import DrawingPalette  # noqa: E402
from pyathina.experiment import Experiment  # noqa: E402
from pyathina.profileviewer import SavedProfileWindow  # noqa: E402
from pyathina.stack_display import StackDisplayWindow  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "_static" / "manual"
ONLY = set(sys.argv[1:])
GAP = 14

app = QApplication([])
theme.apply_appearance("light", app=app)
experiment = Experiment()
example_experiment.fill(experiment)


def data_of(name: str):
    return next(item for item in experiment.items() if item.name == name).stack


def unseen(widget, width: int = 0, height: int = 0):
    """Shown to Qt, not on the screen."""
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    if width:
        widget.resize(width, height)
    widget.show()
    QTest.qWait(200)
    return widget


def save(name: str, widgets: list) -> None:
    """The windows side by side, from left to right."""
    if ONLY and name not in ONLY:
        return
    QTest.qWait(200)
    grabs = [widget.grab() for widget in widgets]
    ratio = grabs[0].devicePixelRatio()
    lefts = [sum(widget.width() + GAP for widget in widgets[:number]) for number in range(len(widgets))]
    width, height = lefts[-1] + widgets[-1].width(), max(widget.height() for widget in widgets)
    picture = QPixmap(round(width * ratio), round(height * ratio))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    for left, grab in zip(lefts, grabs):
        painter.drawPixmap(left, 0, grab)
    painter.end()
    picture.save(str(OUT / f"{name}.png"))
    print("wrote", name, (width, height), flush=True)


def two_domains() -> SavedProfileWindow:
    """The spectra of the upper and the lower triangle of Fe_plus."""
    stack = data_of("Fe_plus").data_array
    energy = np.asarray(stack.z)
    upper, lower = (stack.isel(x=slice(27, 37), y=rows).mean(("x", "y")).to_numpy() for rows in (slice(8, 15), slice(49, 56)))
    window = SavedProfileWindow(
        "upper", "Fe_plus_zprof", energy, upper, x_label="Photon energy (eV)", y_label="Mean value",
        profile_type="z profile", source_name="Fe_plus", x_unit="eV", annotation_color="#e53935",
    )
    window.add_dropped_profile("lower", "Fe_plus_zprof_0", energy, lower, unit="eV")
    window.graph_look.set_legend(True)
    return unseen(window, 560, 470)


def type_for(look, axis: str, **typed) -> None:
    for key, value in typed.items():
        look.set(axis, key.rstrip("_"), value)


def dress(window: SavedProfileWindow) -> None:
    """As the example of the page says."""
    look = window.graph_look
    type_for(look, "bottom", from_=700.0, to=730.0, step=10.0, minor=1, ticks="inside")
    type_for(look, "left", title="Electron yield (counts)", from_=1500.0, to=4500.0, step=1000.0, minor=1, ticks="inside")
    look.put_styles({f"{axis} {part}": {"size": 15.0} for axis in look.axes for part in ("title", "numbers")})
    look.names = {"main": r"\sigma^{+}, upper domain", "lower": r"\sigma^{+}, lower domain"}
    look.legend_place = [0.95, 0.9]
    look.show_legend(look.rows)
    look.set_frame(True)
    QTest.qWait(200)


def beside(name: str, window, look, axis: str) -> None:
    """A window with its Axis dialog."""
    window.grab()  # painted: the dialog says what is drawn
    look.dialog = AxisDialog(look)
    look.dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    look.dialog.open_for(axis)
    save(name, [window, look.dialog])
    look.close_dialog()


before, after = two_domains(), two_domains()
dress(after)
look = after.graph_look
save("axes-before-after", [before, after])
beside("axes-dialog", after, look, "bottom")

# ------------------------------------------------- drawn on a graph
for record in (
    {"kind": "text", "points": [[705.0, 4200.0]], "text": "L_{3}"},
    {"kind": "text", "points": [[720.4, 4000.0]], "text": "L_{2}"},
    {"kind": "text", "points": [[712.6, 4080.0]], "text": "XMCD"},
    {"kind": "line", "points": [[712.3, 3920.0], [708.9, 3800.0]], "style": {"arrow_end": True}},
):
    look.drawing.add_record({"pin": "image", **record, "style": {"line_color": "#202020", **record.get("style", {})}})
look.drawing.clear_selection()
palette = DrawingPalette(after)
palette.set_layer(look.drawing, "Fe_plus_zprof")
unseen(palette)
save("axes-drawing", [after, palette])
palette.close()

# ------------------------------------------------- an image
image = unseen(StackDisplayWindow("band", data_of("band_map"), "band_map", None), 470, 520)
image.set_frame(40)
type_for(image.viewer.look, "top", title=r"k_{x} (\AA^{-1})", from_=-1.0, to=1.0, step=0.5, ticks="outside", size=15.0)
type_for(image.viewer.look, "left", title=r"k_{y} (\AA^{-1})", from_=-1.0, to=1.0, step=0.5, ticks="outside", size=15.0)
beside("axes-image", image, image.viewer.look, "top")

os._exit(0)
