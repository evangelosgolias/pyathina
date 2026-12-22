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
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile
from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, QSize, QSizeF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPen,
)
from PyQt6.QtSvg import QSvgGenerator

from pyathina.file_checks import can_make, is_there, whole_path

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


def _axis_items(viewer) -> list:
    return [
        viewer.plot.getAxis(name)
        for name in ("left", "top", "right", "bottom")
        if viewer.plot.getAxis(name).isVisible()
    ]


def _set_axis_font(axis, tick_font, label_font: QFont) -> None:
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
    axes = [_axis_state(axis) for axis in _axis_items(viewer)]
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
    try:
        if auto_button is not None:
            auto_button.hide()
        if not settings.histogram:
            viewer.hist.hide()
        for axis, *_state in axes:
            _thicken_axis_lines(axis)
        if settings.font_pt > 0.0:
            for axis, *_state in axes:
                font = QFont(axis.label.font())
                font.setPointSizeF(float(settings.font_pt))
                _set_axis_font(axis, font, font)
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
        if auto_button is not None:
            auto_button.setVisible(auto_button_shown)
        if drawing is not None:
            drawing.relayout()


def _lay_out(viewer, width: float, height: float) -> None:
    viewer.ci.setGeometry(QRectF(0.0, 0.0, float(width), float(height)))
    viewer.settle_axis_sizes()
    # The tick labels can change the axes' widths: once more.
    viewer.settle_axis_sizes()


def measure(viewer, settings: FigureSettings) -> FigureLayout:
    """The size the figure would have (for the dialog), without painting."""
    with laid_out(viewer, settings) as layout:
        return layout


def _export_mode(viewer, on: bool, painter=None) -> None:
    """pyqtgraph's export mode: markers drawn as shapes, not cached bitmaps."""
    options = (
        {
            "antialias": True,
            "background": viewer.backgroundBrush().color(),
            "painter": painter,
            "resolutionScale": 1.0,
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
    painter = QPainter(image)
    try:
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
    inches = layout.plot.width() / layout.screen_dpi
    needed = inches * float(dpi) / shown.width()
    scale = max(1, math.ceil(needed - 1e-9))
    pixels = (shown.width() + 1.0) * (shown.height() + 1.0)
    while scale > 1 and pixels * scale * scale > MAX_EMBEDDED_PIXELS:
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
    raise OSError and leave what was there: written beside it first (straight
    over it only where no file can be made). Qt, writing a PDF or SVG file
    itself, said nothing about a full disk."""
    path = whole_path(path)  # of a link, the file it stands for
    replaced = is_there(path)
    if replaced and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    beside = path.with_name(f".{uuid4().hex[:12]}.tmp")
    if replaced and not can_make(beside):
        path.write_bytes(data)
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
    painter = QPainter(generator)
    try:
        _paint(viewer, painter, layout)
    finally:
        painter.end()
    return bytes(buffer.data())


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
