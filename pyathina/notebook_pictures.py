"""The pictures of a notebook: PNG or JPEG files, kept as they are under a name
such as ``picture-1.png``, which a line of its text gives:
``![Picture 1](picture-1.png)``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QMimeData, QSize, Qt
from PyQt6.QtGui import QColorSpace, QImage, QImageIOHandler, QImageReader, QPainter

from pyathina.project_io import pictures_as_text, pictures_from_text

# The longest side kept: twice the width of a page at 300 dots an inch.
LONGEST_SIDE = 4000
# Files that can be dropped or chosen.
SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
# Text copied from a notebook brings its pictures along to another one.
MIME_TYPE = "application/x-athina-notebook-pictures"
_ONE_ADDRESS = re.compile(r"\s*(?:[a-z][a-z0-9+.-]*:)?//?\S+\s*", re.IGNORECASE)


class NotAPicture(ValueError):
    """What cannot be put into a notebook, and why."""


# ---------------------------------------------------------------------- images
def image_of(data: bytes) -> QImage:
    """The picture in ``data``, as on paper: what is clear in it is white, also
    on a dark page; a null image when there is none."""
    image = QImage.fromData(data)
    if not image.hasAlphaChannel():
        return image
    paper = QImage(image.size(), QImage.Format.Format_RGB32)
    paper.setDotsPerMeterX(image.dotsPerMeterX())
    paper.setDotsPerMeterY(image.dotsPerMeterY())
    paper.fill(Qt.GlobalColor.white)
    painter = QPainter(paper)
    painter.drawImage(0, 0, image)
    painter.end()
    return paper


def _bytes_of(image: QImage, kind: str) -> bytes:
    held = QByteArray()
    buffer = QBuffer(held)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, kind, 95 if kind == "JPEG" else -1):
        raise NotAPicture("The picture could not be kept.")
    return bytes(held)


def _fitted(image: QImage) -> tuple[QImage, str]:
    """``image``, or a smaller one of it, and a word about that."""
    width, height = image.width(), image.height()
    if max(width, height) <= LONGEST_SIDE:
        return image, ""
    dots = image.dotsPerMeterX(), image.dotsPerMeterY()
    small = image.scaled(
        LONGEST_SIDE, LONGEST_SIDE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    small.setDotsPerMeterX(max(1, round(dots[0] * small.width() / width)))
    small.setDotsPerMeterY(max(1, round(dots[1] * small.height() / height)))
    return small, f"The picture was made smaller: {width} × {height} to {small.width()} × {small.height()} pixels."


def _stretched(image: QImage) -> QImage:
    """An image of a camera, 16 bits of gray, from its darkest to its
    brightest pixel: most use a small part of the range and would be black."""
    rows = image.constBits().asarray(image.sizeInBytes())
    values = np.frombuffer(rows, dtype=np.uint16).reshape(image.height(), -1)[:, : image.width()]
    low, high = int(values.min()), int(values.max())
    gray = ((values.astype(np.float64) - low) * (255.0 / max(1, high - low))).round().astype(np.uint8).copy()
    return QImage(gray.data, image.width(), image.height(), image.width(), QImage.Format.Format_Grayscale8).copy()


def _in_usual_colors(image: QImage) -> QImage:
    """In sRGB, without a color profile. A screenshot of the Mac has that of
    the display: its colors were others elsewhere, and Qt complained about the
    profile each time it read the picture."""
    if not image.colorSpace().isValid():
        return image
    changed = image.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    changed = QImage(image) if changed.isNull() else changed  # (gray values with a profile of colors)
    changed.setColorSpace(QColorSpace())
    return changed


def picture_of_image(image: QImage) -> tuple[bytes, str, str]:
    """An image of the clipboard as it is kept: the bytes, their suffix and a
    word when it was made smaller."""
    if image.isNull():
        raise NotAPicture("There is no picture on the clipboard that athina can read.")
    image, word = _fitted(_in_usual_colors(image))
    return _bytes_of(image, "PNG"), ".png", word


def picture_of_file(path: str | Path) -> tuple[bytes, str, str]:
    """A file as it is kept: a PNG or JPEG file unchanged, unless it is very
    large or lies on its side; another one as PNG."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise NotAPicture(f"{path.name} could not be read: {exc.strerror or exc}.") from exc
    # (It opens the file itself: a buffer of ours could go before the reader.)
    reader = QImageReader(str(path))
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    kind = bytes(reader.format()).decode("ascii", "replace")
    turned = reader.transformation() != QImageIOHandler.Transformation.TransformationNone
    image = reader.read()
    if image.isNull():
        raise NotAPicture(f"{path.name} is no picture that athina can read here (PNG, JPEG or TIFF).")
    suffix = {"png": ".png", "jpeg": ".jpg"}.get(kind, "")
    if image.format() == QImage.Format.Format_Grayscale16:
        image, suffix = _stretched(image), ""
    # (A JPEG file is not written anew for its colors: it would lose a little.)
    colored = suffix != ".jpg" and image.colorSpace().isValid() and b"iCCP" in data[:4096]
    image, word = _fitted(_in_usual_colors(image))
    if suffix and not word and not turned and not colored:
        return data, suffix, ""
    return _bytes_of(image, "JPEG" if suffix == ".jpg" else "PNG"), suffix or ".png", word


def shown_width(image: QImage) -> float:
    """How wide a picture stands where there is room for it, in pixels of a
    96 dpi page: a graph copied at 4 times its size as it was in its window,
    a photo not wider than its pixels."""
    return _shown_width(image.width(), image.dotsPerMeterX())


def _shown_width(width: int, dots_per_meter: int) -> float:
    dpi = dots_per_meter * 0.0254
    return width * min(1.0, 96.0 / dpi) if dpi > 0 else float(width)


def size_of(data: bytes) -> tuple[int, int, float]:
    """Width and height in pixels, and :func:`shown_width`, without reading all
    of the picture: a year of notes has many. Zeros when it is none."""
    buffer = QBuffer()
    buffer.setData(QByteArray(data))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    size = reader.size()
    if size.isEmpty():
        return 0, 0, 0.0
    if bytes(reader.format()) == b"png":
        dots = _dots_of_png(data)
    else:
        reader.setScaledSize(QSize(max(1, size.width() // 16), max(1, size.height() // 16)))
        dots = reader.read().dotsPerMeterX()
    return size.width(), size.height(), _shown_width(size.width(), dots)


def _dots_of_png(data: bytes) -> int:
    """The dots for a metre that a PNG file gives, or what Qt takes when it gives none."""
    at = 8
    while (kind := data[at + 4 : at + 8]) and kind != b"IDAT":
        if kind == b"pHYs" and data[at + 16 : at + 17] == b"\x01":
            return int.from_bytes(data[at + 8 : at + 12], "big")
        at += 12 + int.from_bytes(data[at : at + 4], "big")
    return QImage(1, 1, QImage.Format.Format_RGB32).dotsPerMeterX()


# ----------------------------------------------------------------------- names
def new_name(taken: Iterable[str], text: str, suffix: str) -> tuple[str, int]:
    """The next free name, and its number: of no picture there is, and none
    that the text speaks of."""
    used = {Path(name).stem.casefold() for name in taken}
    number = 1
    while f"picture-{number}" in used or f"picture-{number}." in text:
        number += 1
    return f"picture-{number}{suffix}", number


# ------------------------------------------------------------- on the clipboard
def put_pictures(mime: QMimeData, pictures: Mapping[str, bytes]) -> None:
    if pictures:
        mime.setData(MIME_TYPE, json.dumps(pictures_as_text(pictures)).encode("ascii"))


def pictures_along(mime: QMimeData) -> dict[str, bytes]:
    """The pictures that came with text copied from a notebook."""
    if not mime.hasFormat(MIME_TYPE):
        return {}
    try:
        return pictures_from_text(json.loads(bytes(mime.data(MIME_TYPE))))
    except ValueError:
        return {}


def picture_files(mime: QMimeData) -> list[Path]:
    """The files that were copied or dropped, when all are pictures."""
    urls = mime.urls() if mime.hasUrls() else []
    paths = [Path(url.toLocalFile()) for url in urls if url.isLocalFile()]
    if len(paths) != len(urls) or any(path.suffix.lower() not in SUFFIXES for path in paths):
        return []
    return paths


def is_picture(mime: QMimeData) -> bool:
    """Whether the image on the clipboard is meant, and not the text beside
    it. Word and Excel put a picture of the text there: the text is meant. A
    browser gives the picture's address with it: the picture is meant."""
    if not mime.hasImage():
        return False
    text = mime.text() if mime.hasText() else ""
    return not text.strip() or _ONE_ADDRESS.fullmatch(text) is not None
