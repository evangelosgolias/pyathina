"""Export an image window as a figure, at the size and resolution chosen,
as Igor's File > Save Graphics (SavePICT /W=... /RES=...) does.

The window is laid out again at the export size, so text and lines keep
their size in points however large the window is on screen, and the plot
shows the part of the image in view. With square pixels the plot takes the
shape of that part, so no empty bands remain beside the image. Bitmaps
(PNG, TIFF, JPEG) are painted at the resolution chosen, each image pixel a
sharp block. PDF and SVG keep text and lines as vectors; the image goes in
as its visible pixels enlarged without smoothing, so that they stay sharp
in viewers that smooth pictures (Igor's ModifyImage interpolate=-1 is for
the same thing).
"""

from __future__ import annotations

import errno
import io
import math
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pyqtgraph as pg
import tifffile
from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, QSize, QSizeF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPen,
    QPicture,
    QPixmap,
    QTransform,
)
from PyQt6.QtSvg import QSvgGenerator
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsSimpleTextItem

from pyathina.figure_clipboard import FigurePainter
from pyathina.file_checks import can_make, is_there, whole_path
from pyathina.graph_dialogs import without_frame
from pyathina.models import even_grid
from pyathina.tiff_export import replaced_when_whole

POINTS_PER_INCH = 72.0
# Length units of the export size, in points.
POINTS_PER_UNIT = {"cm": POINTS_PER_INCH / 2.54, "in": POINTS_PER_INCH, "pt": 1.0}
FIGURE_FORMATS = {
    "PNG": ".png",
    "TIFF": ".tif",
    "JPEG": ".jpg",
    "PDF": ".pdf",
    "SVG": ".svg",
}
VECTOR_FORMATS = frozenset({"PDF", "SVG"})
# A bitmap larger than this is refused (400 MB of memory to paint it).
MAX_FIGURE_PIXELS = 100_000_000
# The enlarged image pixels in a PDF or SVG file stay below this.
MAX_EMBEDDED_PIXELS = 40_000_000


@dataclass(frozen=True)
class FigureSettings:
    """What to export. Sizes are in points (1/72 inch); 0 means as large
    as the window. With ``square_pixels`` the height follows from the width
    and the shape of the part of the image in view. ``font_pt`` 0 keeps the
    axis text as in the window."""

    format: str = "PNG"
    width_pt: float = 0.0
    height_pt: float = 0.0
    square_pixels: bool = True
    dpi: float = 300.0
    font_pt: float = 0.0
    histogram: bool = False


# The longest side of a figure, in the window's pixels (near 1 km on paper).
MAX_FIGURE_SIDE = 3.0e6


@dataclass(frozen=True)
class FigureLayout:
    """The window laid out for export, in its own (logical) pixels."""

    width: float
    height: float
    source: QRectF  # the scene rectangle painted
    plot: QRectF  # the plot area, in the scene
    screen_dpi: float

    @property
    def width_pt(self) -> float:
        return self.width * POINTS_PER_INCH / self.screen_dpi

    @property
    def height_pt(self) -> float:
        return self.height * POINTS_PER_INCH / self.screen_dpi

    def pixel_size(self, dpi: float) -> tuple[int, int]:
        """Width and height of a bitmap of the figure at ``dpi``."""
        scale = float(dpi) / self.screen_dpi
        return (
            max(1, int(round(self.width * scale))),
            max(1, int(round(self.height * scale))),
        )


def screen_dpi(viewer) -> float:
    """Logical pixels per inch of the window: 72 on the Mac, 96 elsewhere.
    A point of text is that many 72nds of a logical pixel there."""
    return float(viewer.logicalDpiX()) or POINTS_PER_INCH


def window_size_pt(viewer) -> tuple[float, float]:
    """The size of the window's graph (axes, image and histogram), in
    points."""
    geometry = viewer.ci.geometry()
    scale = POINTS_PER_INCH / screen_dpi(viewer)
    return geometry.width() * scale, geometry.height() * scale


def figure_area(viewer) -> QRectF:
    """The part of the image in view (data units): the view without the
    empty space around the image, or the whole view when no part of the
    image is in it."""
    view = viewer.plot.vb.viewRect().normalized()
    image = viewer._image_rect().normalized()
    area = view.intersected(image)
    if area.width() > 0.0 and area.height() > 0.0:
        return area
    return view


def _shown_part(viewer) -> QRectF | None:
    """The part of the window's view that :func:`figure_area` is, as fractions
    of the view from its top left: all of it in a window without empty bands
    beside the image. None when there is no view."""
    vb = viewer.plot.vb
    view = vb.boundingRect()
    shown = figure_area(viewer)
    # (pyqtgraph's mapRectFromView does not map to the view box itself.)
    area = QRectF(vb.mapFromView(shown.topLeft()), vb.mapFromView(shown.bottomRight())).normalized()
    if not (view.width() > 0.0 and view.height() > 0.0 and area.width() > 0.0 and area.height() > 0.0):
        return None
    part = QRectF(
        (area.x() - view.x()) / view.width(), (area.y() - view.y()) / view.height(),
        area.width() / view.width(), area.height() / view.height(),
    )
    # (Less than a pixel of the window is rounding.)
    empty = max((1.0 - part.width()) * view.width(), (1.0 - part.height()) * view.height())
    return part if empty > 1.0 else QRectF(0.0, 0.0, 1.0, 1.0)


def _axis_items(viewer, histogram: bool) -> list:
    """The axes a figure shows: the plot's and, with it, the histogram's."""
    axes = [viewer.plot.getAxis(name) for name in ("left", "top", "right", "bottom")]
    if histogram and viewer.hist.isVisible():
        axes.append(viewer.hist.axis)
    return [axis for axis in axes if axis.isVisible()]


def _set_axis_font(axis, tick_font, label_font: QFont, *, one_size: bool = False) -> None:
    """``one_size``: also of a title that has a size of its own in the window."""
    axis.one_size = one_size
    axis.setStyle(tickFont=tick_font)
    axis.label.setFont(label_font)
    axis._updateLabel()


def _axis_state(axis) -> tuple:
    # pyqtgraph keeps the widest tick text it has met: put it back too, or
    # an export with larger text would leave the axis wider on screen.
    return (
        axis,
        axis.style["tickFont"],
        QFont(axis.label.font()),
        axis.textWidth,
        axis.textHeight,
        getattr(axis, "_pen", None),
        getattr(axis, "_tickPen", None),
    )


def _thicken_axis_lines(axis) -> None:
    """Axis line and ticks one point wide at any resolution, as in a PDF or
    SVG file: pyqtgraph's lines are one pixel of the bitmap ("cosmetic"),
    too thin to print at 300 dpi and more."""
    for getter, attribute in ((axis.pen, "_pen"), (axis.tickPen, "_tickPen")):
        pen = QPen(getter())
        pen.setCosmetic(False)
        pen.setWidthF(max(1.0, pen.widthF()))
        setattr(axis, attribute, pen)
    axis.picture = None


def _restore_axis(state: tuple) -> None:
    axis, tick_font, label_font, text_width, text_height, pen, tick_pen = state
    axis._pen = pen
    axis._tickPen = tick_pen
    _set_axis_font(axis, tick_font, label_font)
    axis.textWidth = text_width
    axis.textHeight = text_height
    axis._adjustSize()
    axis.picture = None


@contextmanager
def laid_out(viewer, settings: FigureSettings) -> Iterator[FigureLayout]:
    """Lay ``viewer`` (a PEEMImageView) out at the export size for the
    time of the ``with`` block, then put everything back as it was.

    The view range changes on the way (to the part of the image in view)
    and back: whoever follows it (linked views, contrast from the visible
    area) should ignore it meanwhile."""
    vb = viewer.plot.vb
    dpi = screen_dpi(viewer)
    geometry = viewer.ci.geometry()
    histogram_shown = viewer.hist.isVisible()
    target = [list(values) for values in vb.state["targetRange"]]
    locked = vb.state["aspectLocked"]
    auto_range = list(vb.state["autoRange"])
    axes = [_axis_state(axis) for axis in _axis_items(viewer, settings.histogram)]
    auto_button = viewer.plot.autoBtn
    auto_button_shown = auto_button is not None and auto_button.isVisible()
    drawing = getattr(viewer, "drawing_layer", None)
    # Screen pixels per data unit in the window: color wheels keep their
    # share of the image in the figure.
    window_plot, window_view = vb.sceneBoundingRect(), vb.viewRect()
    window_scale = (
        window_plot.width() / window_view.width() if window_view.width() else 0.0,
        window_plot.height() / window_view.height() if window_view.height() else 0.0,
    )
    shown = _shown_part(viewer)
    try:
        if drawing is not None and shown is not None:
            drawing.set_figure_part(shown)
        if auto_button is not None:
            auto_button.hide()
        if not settings.histogram:
            viewer.hist.hide()
        for axis, *_state in axes:
            _thicken_axis_lines(axis)
        if settings.font_pt > 0.0:
            for axis, *_state in axes:
                fonts = QFont(axis.style["tickFont"] or axis.label.font()), QFont(axis.label.font())
                for font in fonts:
                    font.setPointSizeF(float(settings.font_pt))
                _set_axis_font(axis, *fonts, one_size=True)
        area = figure_area(viewer)
        vb.setAspectLocked(False)
        vb.setRange(rect=area, padding=0.0, update=True, disableAutoRange=True)
        window_width, window_height = window_size_pt(viewer)
        width_pt = settings.width_pt if settings.width_pt > 0.0 else window_width
        height_pt = (
            settings.height_pt if settings.height_pt > 0.0 else window_height
        )
        width = width_pt * dpi / POINTS_PER_INCH
        height = height_pt * dpi / POINTS_PER_INCH
        _lay_out(viewer, width, height)
        if settings.square_pixels:
            # The plot area takes the shape of the area shown; the margins
            # (axes, labels) depend a little on the height, so settle.
            aspect = area.height() / area.width()
            for _attempt in range(8):
                plot = vb.sceneBoundingRect()
                wanted = plot.width() * aspect + (height - plot.height())
                if abs(wanted - height) < 1e-3:
                    break
                height = max(1.0, wanted)
                _lay_out(viewer, width, height)
        if drawing is not None and all(window_scale):
            # The image's size in the figure over its size in the window.
            plot = vb.sceneBoundingRect()
            scale_x = plot.width() / (area.width() * window_scale[0])
            scale_y = plot.height() / (area.height() * window_scale[1])
            if scale_x > 0.0 and scale_y > 0.0:
                drawing.key_scale = math.sqrt(scale_x * scale_y)
                drawing.relayout()
        if not (math.isfinite(width) and math.isfinite(height)) or max(width, height) > MAX_FIGURE_SIDE:
            # Qt takes sizes as 32-bit numbers: a size typed with a digit
            # too many, or one the shape of a long thin image stretched.
            raise ValueError(
                "The figure would be too large to write "
                f"({width / dpi:.3g} × {height / dpi:.3g} inches). Choose a smaller size."
            )
        yield FigureLayout(
            width=width,
            height=height,
            source=viewer.ci.mapRectToScene(viewer.ci.boundingRect()),
            plot=vb.sceneBoundingRect(),
            screen_dpi=dpi,
        )
    finally:
        if drawing is not None:
            drawing.key_scale = 1.0
            drawing.set_figure_part(None)
        for state in axes:
            _restore_axis(state)
        viewer.hist.setVisible(histogram_shown)
        viewer.ci.setGeometry(geometry)
        viewer.settle_axis_sizes()
        vb.setRange(
            xRange=target[0],
            yRange=target[1],
            padding=0.0,
            update=True,
            disableAutoRange=False,
        )
        if locked:
            vb.setAspectLocked(True, ratio=locked)
        if any(value is not False for value in auto_range):
            vb.enableAutoRange(x=auto_range[0], y=auto_range[1])
        # Once more, now that the axes have the numbers of the window: with
        # wider ones of the figure (5.00000001) the axis stayed wider, and the
        # plot smaller.
        for state in axes:
            _restore_axis(state)
        viewer.settle_axis_sizes()
        if auto_button is not None:
            auto_button.setVisible(auto_button_shown)
        if drawing is not None:
            drawing.relayout()


def _lay_out(viewer, width: float, height: float) -> None:
    viewer.ci.setGeometry(QRectF(0.0, 0.0, float(width), float(height)))
    if viewer.hist.isVisible():
        # The room for the histogram's numbers, as for the plot's below.
        picture = QPicture()
        painter = QPainter(picture)
        viewer.hist.axis.generateDrawSpecs(painter)
        painter.end()
        viewer.hist.layout.activate()
    viewer.settle_axis_sizes()
    # The tick labels can change the axes' widths: once more.
    viewer.settle_axis_sizes()


def measure(viewer, settings: FigureSettings) -> FigureLayout:
    """The size the figure would have (for the dialog), without painting."""
    with laid_out(viewer, settings) as layout:
        return layout


def _export_mode(viewer, on: bool, painter=None) -> None:
    """pyqtgraph's export mode: markers drawn as shapes, not cached bitmaps."""
    drawing = getattr(viewer, "drawing_layer", None)
    options = (
        {
            "antialias": True,
            "background": viewer.backgroundBrush().color(),
            "painter": painter,
            "resolutionScale": 1.0,
            # For what is part of the image (ArrowMapItem): how many of the
            # figure's logical pixels one of the screen's own pixels is.
            "image_scale": (1.0 if drawing is None else drawing.key_scale)
            / viewer.devicePixelRatioF(),
        }
        if on
        else None
    )
    for item in viewer.scene().items():
        if hasattr(item, "setExportMode"):
            item.setExportMode(on, options)


def _background(viewer) -> QColor:
    color = QColor(viewer.backgroundBrush().color())
    return color if color.alpha() else QColor("white")


def _paint(viewer, painter: QPainter, layout: FigureLayout) -> None:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    # Lossless (not JPEG) image data in a PDF file.
    painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)
    target = QRectF(0.0, 0.0, layout.width, layout.height)
    painter.fillRect(target, _background(viewer))
    drawing = getattr(viewer, "drawing_layer", None)
    if drawing is not None:
        drawing.set_decorations_visible(False)  # no selection handles
    _export_mode(viewer, True, painter)
    try:
        with without_frame(viewer.scene()):
            viewer.scene().render(
                painter,
                target,
                layout.source,
                Qt.AspectRatioMode.IgnoreAspectRatio,
            )
    finally:
        _export_mode(viewer, False)
        if drawing is not None:
            drawing.set_decorations_visible(True)


def _over(values: np.ndarray, start: float, stop: float, count: int) -> np.ndarray:
    """``count`` pixels over the rows ``start`` to ``stop`` of ``values``: each
    the mean of the rows it covers, or the row it lies in where there are
    fewer. (Leaving rows out made stripes that are not there.)"""
    step = (stop - start) / count
    if step <= 1.0:
        rows = np.floor(start + (np.arange(count) + 0.5) * step + 1e-9).astype(int)
        return values[np.clip(rows, 0, len(values) - 1)]
    edges = np.clip(start + np.arange(count + 1) * step, 0.0, len(values))
    whole = np.minimum(np.floor(edges).astype(int), len(values) - 1)
    part = (edges - whole).reshape(-1, *[1] * (values.ndim - 1))
    # The sum up to each edge: over whole rows, and the part of the one it cuts.
    sums = np.concatenate((np.zeros_like(values[:1], dtype=np.float64), np.cumsum(values, axis=0, dtype=np.float64)))
    upto = sums[whole] + part * values[whole]
    return (upto[1:] - upto[:-1]) / np.maximum(edges[1:] - edges[:-1], 1e-12).reshape(part[1:].shape)


def resampled(image: QImage, seen: QRectF, columns: int, rows: int) -> QImage:
    """The part ``seen`` of an image (in its pixels) as ``columns`` × ``rows``
    pixels."""
    image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    pointer = image.constBits()
    pointer.setsize(image.sizeInBytes())
    pixels = np.frombuffer(pointer, np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)[:, : image.width()]
    sides = [round(side) for side in (seen.top(), seen.bottom(), seen.left(), seen.right())]
    top, bottom, left, right = sides
    if (
        np.allclose(sides, (seen.top(), seen.bottom(), seen.left(), seen.right()), rtol=0, atol=1e-6)
        and bottom - top >= rows and right - left >= columns and min(rows, columns) > 0
    ):
        # The same mean, forty times as fast. (Only where both directions get
        # fewer pixels: OpenCV interpolates in one that gets more.)
        part = np.ascontiguousarray(cv2.resize(pixels[top:bottom, left:right], (columns, rows), interpolation=cv2.INTER_AREA))
        return QImage(part.data, columns, rows, 4 * columns, QImage.Format.Format_ARGB32_Premultiplied).copy()
    part = _over(pixels, seen.top(), seen.bottom(), rows)
    part = _over(part.swapaxes(0, 1), seen.left(), seen.right(), columns).swapaxes(0, 1)
    if part.dtype != np.uint8:
        part = np.clip(np.rint(part), 0, 255).astype(np.uint8)
    part = np.ascontiguousarray(part)
    return QImage(part.data, columns, rows, 4 * columns, QImage.Format.Format_ARGB32_Premultiplied).copy()


def seen_part(image: QImage, place: QRectF, area: QRectF) -> tuple[QRectF, QRectF]:
    """The part of ``place`` that is in sight, and which pixels it is."""
    shown = place.intersected(area)
    x, y = image.width() / place.width(), image.height() / place.height()
    return shown, QRectF((shown.left() - place.left()) * x, (shown.top() - place.top()) * y, shown.width() * x, shown.height() * y)


def pixels_on_bitmap(painter: QPainter, image: QImage, place: QRectF, area: QRectF, resample=resampled) -> None:
    """The data's pixels on the dots of a bitmap or of the screen: sharp blocks,
    or, where they are finer than the dots, their mean."""
    shown, seen = seen_part(image, place, area)
    if shown.isEmpty():
        return
    dots = painter.deviceTransform().mapRect(shown)
    left, top = round(dots.left()), round(dots.top())
    columns, rows = max(1, round(dots.right()) - left), max(1, round(dots.bottom()) - top)
    picture = resample(image, seen, columns, rows)
    turned = painter.deviceTransform().m11() < 0, painter.deviceTransform().m22() < 0
    if any(turned):
        picture = picture.transformed(QTransform.fromScale(-1.0 if turned[0] else 1.0, -1.0 if turned[1] else 1.0))
    # (Its own dots: a bitmap can count several to the painter's one.)
    picture.setDevicePixelRatio(1.0)
    painter.save()
    painter.resetTransform()
    ratio = painter.device().devicePixelRatioF()
    painter.scale(1.0 / ratio, 1.0 / ratio)
    painter.setClipping(False)
    painter.drawImage(left, top, picture)
    painter.restore()


@contextmanager
def _averaged_pixels(viewer, layout: FigureLayout, dpi: float) -> Iterator[None]:
    """For a bitmap whose dots are larger than the image's pixels: each dot is
    the mean of the pixels it covers. Qt took one of them and left the others
    out: fine lines came out as others that are not there."""
    item = viewer.image_item
    shown = item.mapRectFromView(figure_area(viewer)).normalized()
    dots = dpi / layout.screen_dpi
    finer = shown.width() > 1.001 * layout.plot.width() * dots or shown.height() > 1.001 * layout.plot.height() * dots
    if not finer or not hasattr(item, "set_export_painting"):
        yield
        return
    item.set_export_painting(pixels_on_bitmap)
    try:
        yield
    finally:
        item.set_export_painting(None)


def render_bitmap(viewer, layout: FigureLayout, dpi: float) -> QImage:
    """Paint the laid-out figure at ``dpi``: lines, text and image all
    scale together, the image pixels as sharp blocks."""
    width, height = layout.pixel_size(dpi)
    if width * height > MAX_FIGURE_PIXELS:
        raise ValueError(
            f"The figure would be {width} × {height} pixels: too large. "
            "Choose a lower resolution or a smaller size."
        )
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    # Points of text as on screen while painting, the resolution after.
    _set_dpi(image, layout.screen_dpi)
    image.setDevicePixelRatio(width / layout.width)
    image.fill(_background(viewer))
    painter = FigurePainter(image, image.devicePixelRatioF())
    try:
        with _averaged_pixels(viewer, layout, dpi):
            _paint(viewer, painter, layout)
    finally:
        painter.end()
    image.setDevicePixelRatio(1.0)
    _set_dpi(image, dpi)
    return image


def _set_dpi(image: QImage, dpi: float) -> None:
    dots_per_meter = int(round(float(dpi) / 0.0254))
    image.setDotsPerMeterX(dots_per_meter)
    image.setDotsPerMeterY(dots_per_meter)


def _embedded_pixel_scale(viewer, layout: FigureLayout, dpi: float) -> int:
    """How many times to enlarge the image pixels in a PDF or SVG file so
    that they have at least ``dpi``: a whole number, 1 when the image has
    more pixels than that."""
    item = viewer.image_item
    shown = item.mapRectFromView(figure_area(viewer)).normalized()
    if shown.width() <= 0.0 or shown.height() <= 0.0:
        return 1
    needed, painted = 1.0, 1.0
    # Along both axes: a map of many columns and few energies had its rows at
    # 11 dpi, one smeared into the next where a viewer smooths pictures.
    for coords, pixels, length in (
        (viewer.x_coords, shown.width(), layout.plot.width()),
        (viewer.y_coords, shown.height(), layout.plot.height()),
    ):
        # (An uneven axis is painted with several points a pixel.)
        points = pixels * even_grid(coords).size / max(1, len(coords))
        enlarged = length / layout.screen_dpi * float(dpi) / points
        # (Square pixels differ by the rounding of the layout.)
        needed = enlarged if enlarged > 1.001 * needed else needed
        painted *= points + 1.0
    scale = max(1, math.ceil(needed - 1e-9))
    while scale > 1 and painted * scale * scale > MAX_EMBEDDED_PIXELS:
        scale -= 1
    return scale


@contextmanager
def _sharp_vector_pixels(viewer, layout: FigureLayout, dpi: float):
    item = viewer.image_item
    setter = getattr(item, "set_export_pixel_scale", None)
    if setter is None:
        yield
        return
    setter(_embedded_pixel_scale(viewer, layout, dpi))
    try:
        yield
    finally:
        setter(None)


def write_figure(
    viewer,
    path: str | Path,
    settings: FigureSettings,
    *,
    title: str = "",
    metadata: dict[str, str] | None = None,
) -> tuple[Path, FigureLayout]:
    """Write the figure of ``viewer`` to ``path`` in ``settings.format``;
    return the path and the layout it had."""
    format_name = str(settings.format).upper()
    if format_name not in FIGURE_FORMATS:
        raise ValueError(f"Unknown figure format: {settings.format}")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    texts = {"Software": "athina", "Title": str(title)}
    texts.update({str(key): str(value) for key, value in (metadata or {}).items()})
    with laid_out(viewer, settings) as layout:
        if format_name == "PDF":
            with _sharp_vector_pixels(viewer, layout, settings.dpi):
                data = _pdf_file(viewer, layout, texts)
        elif format_name == "SVG":
            with _sharp_vector_pixels(viewer, layout, settings.dpi):
                data = _svg_file(viewer, layout, texts)
        else:
            image = render_bitmap(viewer, layout, settings.dpi)
            data = _bitmap_file(image, format_name, settings.dpi, texts)
    try:
        write_whole(destination, data)
    except OSError as exc:
        raise ValueError(
            f"athina could not write the {format_name} file {destination}: "
            f"{exc.strerror or exc}."
        ) from exc
    return destination, layout


def write_whole(path: str | Path, data) -> None:
    """Write ``data`` (bytes) as the file ``path``, which is whole then, or
    raise OSError and leave what was there: written beside it first (or
    elsewhere, where no file can be made). Qt, writing a PDF or SVG file
    itself, said nothing about a full disk."""
    path = whole_path(path)  # of a link, the file it stands for
    replaced = is_there(path)
    if replaced and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    beside = path.with_name(f".{uuid4().hex[:12]}.tmp")
    if replaced and not can_make(beside):
        with replaced_when_whole(path) as elsewhere:
            elsewhere.write_bytes(data)
        return
    try:
        with open(beside, "wb") as file:
            file.write(data)
        if replaced:
            shutil.copymode(path, beside)
        os.replace(beside, path)
    except BaseException:
        beside.unlink(missing_ok=True)
        raise


def _new_buffer() -> QBuffer:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    return buffer


def picture_file(image: QImage, format_name: str, quality: int = -1) -> bytes:
    """What a file of ``image`` holds."""
    buffer = _new_buffer()
    if not image.save(buffer, format_name, quality):
        raise ValueError(f"Qt could not make a {format_name} file.")
    return bytes(buffer.data())


@contextmanager
def _pictured_color_bar(viewer) -> Iterator[None]:
    """The histogram's color bar as a picture, for a PDF file: macOS (tried:
    sips, Quick Look) draws none of the gradients Qt writes there, and
    showed a hatched box in place of the colors."""
    bar = viewer.hist.gradient.gradRect
    brush, area = QBrush(bar.brush()), bar.rect()
    if not bar.isVisible() or area.isEmpty():
        yield
        return
    strip = QImage(1024, 1, QImage.Format.Format_ARGB32_Premultiplied)
    strip.fill(Qt.GlobalColor.transparent)
    painter = QPainter(strip)
    painter.setTransform(QTransform.fromScale(strip.width() / area.width(), 1.0 / area.height()))
    painter.translate(-area.topLeft())
    painter.fillRect(area, brush)
    painter.end()
    picture = QGraphicsPixmapItem(QPixmap.fromImage(strip), bar)
    picture.setTransform(QTransform(
        area.width() / strip.width(), 0.0, 0.0, area.height(), area.x(), area.y()
    ))
    picture.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent)  # under its frame
    bar.setBrush(QBrush())
    try:
        yield
    finally:
        bar.setBrush(brush)
        viewer.scene().removeItem(picture)


def _pdf_file(viewer, layout: FigureLayout, texts: dict) -> bytes:
    buffer = _new_buffer()
    writer = QPdfWriter(buffer)
    writer.setCreator(texts.get("Software", "athina"))
    title, dataset = texts.get("Title", ""), texts.get("Dataset", "")
    if dataset and dataset != title:
        # A window the user gave a title: nothing else in a PDF says this.
        title = f"{title} ({dataset})"
    writer.setTitle(title)
    # One unit of the painter is one logical pixel, as on screen.
    writer.setResolution(int(round(layout.screen_dpi)))
    writer.setPageSize(
        QPageSize(
            # Whole points (as PDF pages go), never less than the figure.
            QSizeF(math.ceil(layout.width_pt), math.ceil(layout.height_pt)),
            QPageSize.Unit.Point,
            "athina figure",
            QPageSize.SizeMatchPolicy.ExactMatch,
        )
    )
    writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
    with _pictured_color_bar(viewer):
        painter = QPainter(writer)
        try:
            _paint(viewer, painter, layout)
        finally:
            painter.end()
    return bytes(buffer.data())


def _svg_file(viewer, layout: FigureLayout, texts: dict) -> bytes:
    buffer = _new_buffer()
    generator = QSvgGenerator()
    generator.setOutputDevice(buffer)
    generator.setResolution(int(round(layout.screen_dpi)))
    generator.setSize(
        QSize(int(math.ceil(layout.width)), int(math.ceil(layout.height)))
    )
    generator.setViewBox(QRectF(0.0, 0.0, layout.width, layout.height))
    generator.setTitle(texts.get("Title", ""))
    generator.setDescription(
        "; ".join(
            f"{key}: {value}"
            for key, value in texts.items()
            if key != "Title" and value
        )
    )
    with _marked_views(viewer, layout) as views:
        painter = QPainter(generator)
        try:
            _paint(viewer, painter, layout)
        finally:
            painter.end()
    svg = _plain_strokes(_clipped(bytes(buffer.data()), views))
    # The Mac's font, ".AppleSystemUIFont", is no name to a browser without
    # quotes, and no font on other systems: the text came out in Times.
    return re.sub(rb'font-family="([^",]+)"', _font_with_others, svg)


# For a reader without the font of the window's text.
_SVG_FONTS = b"'Helvetica Neue', Helvetica, Arial, sans-serif"


def _font_with_others(found: re.Match) -> bytes:
    return b"font-family=\"'" + found.group(1).strip(b"'") + b"', " + _SVG_FONTS + b'"'


@contextmanager
def _marked_views(viewer, layout: FigureLayout) -> Iterator[list[QRectF]]:
    """The plot areas of the figure, for an SVG file. Qt writes one without
    its clipping: shapes and arrows cut by the edge of a close-up lay over
    the axes and the page. So two words are painted in each plot area, before
    and after all else in it, for :func:`_clipped` to find."""
    views = [
        item for item in viewer.scene().items()
        if isinstance(item, pg.ViewBox) and item.isVisible()
    ]
    words = []
    for number, view in enumerate(views):
        for word, depth in ((f"view{number}begins", -1e9), (f"view{number}ends", 1e9)):
            item = QGraphicsSimpleTextItem(word, view)
            item.setZValue(depth)
            words.append(item)
    corner = layout.source.topLeft()
    try:
        yield [view.sceneBoundingRect().translated(-corner) for view in views]
    finally:
        for item in words:
            viewer.scene().removeItem(item)


def _clipped(svg: bytes, views: list[QRectF]) -> bytes:
    """The SVG file with what lies between the words of :func:`_marked_views`
    clipped to their plot area, and without the words."""
    for number, area in enumerate(views):
        begins, ends = (
            re.search(rb"<g [^>]*>\s*<text [^>]*>%s</text>\s*</g>" % word.encode(), svg)
            for word in (f"view{number}begins", f"view{number}ends")
        )
        if begins is None or ends is None:
            continue
        clip = (
            f'<clipPath id="view{number}"><rect x="{area.x():g}" y="{area.y():g}" '
            f'width="{area.width():g}" height="{area.height():g}"/></clipPath>\n'
            f'<g clip-path="url(#view{number})">'
        )
        svg = b"".join((
            svg[: begins.start()], clip.encode(), svg[begins.end() : ends.start()],
            b"</g>", svg[ends.end() :],
        ))
    # (SVG Tiny has no clipping.)
    return svg.replace(b'version="1.2" baseProfile="tiny"', b'version="1.1"', 1)


def _plain_strokes(svg: bytes) -> bytes:
    """The SVG file with its lines of a fixed width (cosmetic pens) written as
    ordinary ones. Qt marks them ``non-scaling-stroke``, which some readers,
    macOS's own among them, pass over: in a plot of µm the arrows of an arrow
    map were then some µm wide, one patch of their color. Where x and y are
    scaled alike a line narrower by that scale is the same; otherwise (the
    histogram) its points are written where they lie on the page."""

    def plain(group: bytes) -> bytes:
        head, end, content = group.partition(b">")
        found = re.search(rb'transform="matrix\(([^)]*)\)"', head)
        if b'"non-scaling-stroke"' not in content or found is None:
            return group
        a, b, c, d, e, f = (float(value) for value in found.group(1).split(b","))
        scale = math.hypot(a, b)

        def narrower(stroke: re.Match) -> bytes:
            values = (f"{float(value) / scale:.6g}" for value in stroke.group(2).split(b","))
            return stroke.group(1) + ",".join(values).encode() + b'"'

        def placed(point: re.Match) -> bytes:
            x, y = float(point.group(1)), float(point.group(2))
            return f"{a * x + c * y + e:.6g},{b * x + d * y + f:.6g}".encode()

        if scale > 0.0 and math.isclose(scale, math.hypot(c, d), rel_tol=1e-3):
            strokes = rb'(stroke-(?:width|dasharray|dashoffset)=")([-+.,\de]+)"'
            head = re.sub(strokes, narrower, head)
        elif set(re.findall(rb"<(\w+)", content)) <= {b"path", b"polyline"}:
            head = head.replace(found.group(0), b'transform="matrix(1,0,0,1,0,0)"')
            content = re.sub(rb"([-+.\de]+),([-+.\de]+)", placed, content)
        else:
            return group  # (a round shape stretched, as an ROI)
        return head + end + content.replace(b'"non-scaling-stroke"', b'"none"')

    first, *groups = svg.split(b"<g ")
    return b"<g ".join([first, *map(plain, groups)])


def qimage_rgb_array(image: QImage) -> np.ndarray:
    """Copy a QImage into an unpadded (height, width, 3) RGB array."""
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    pointer = converted.bits()
    pointer.setsize(converted.sizeInBytes())
    rows = np.frombuffer(pointer, dtype=np.uint8).reshape(
        converted.height(),
        converted.bytesPerLine(),
    )
    return rows[:, : converted.width() * 3].reshape(
        converted.height(),
        converted.width(),
        3,
    ).copy()


def _bitmap_file(image: QImage, format_name: str, dpi: float, texts: dict) -> bytes | memoryview:
    for key, value in texts.items():
        if value:
            image.setText(key, value)
    if format_name == "TIFF":
        file = io.BytesIO()
        tifffile.imwrite(
            file,
            qimage_rgb_array(image),
            photometric="rgb",
            resolution=(float(dpi), float(dpi)),
            resolutionunit="INCH",
            metadata={key: value for key, value in texts.items() if value},
        )
        return file.getbuffer()
    return picture_file(image, format_name, 95 if format_name == "JPEG" else -1)


def settings_for_window(viewer, base: FigureSettings) -> FigureSettings:
    """``base`` with the window's size filled in where it says 0."""
    width, height = window_size_pt(viewer)
    return replace(
        base,
        width_pt=base.width_pt if base.width_pt > 0.0 else width,
        height_pt=base.height_pt if base.height_pt > 0.0 else height,
    )
