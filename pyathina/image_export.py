from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pyathina import complex_data
from pyathina.direction_maps import direction_colors, is_direction_map, stack_in_radians
from pyathina.experiment import ExperimentItem
from pyathina.models import ImageStack
from pyathina.tiff_export import (
    _metadata_value,
    export_image_item_tiff,
    replaced_together,
)


def _normalized_uint8(data: np.ndarray) -> np.ndarray:
    """Black to white over the finite values. As in the window, +inf is white
    and what has no value, or -inf, black."""
    array = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(array)
    if not finite.any():
        return np.where(np.isposinf(array), np.uint8(255), np.uint8(0))
    low = float(array[finite].min())
    high = float(array[finite].max())
    if high <= low:
        result = np.zeros(array.shape, dtype=np.uint8)
        result[finite] = 127
        result[np.isposinf(array)] = 255
        return result
    scaled = np.zeros(array.shape, dtype=np.float64)
    scaled[np.isposinf(array)] = 255.0
    scaled[finite] = (array[finite] - low) * (255.0 / (high - low))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _export_metadata(
    item: ExperimentItem,
    stack: ImageStack,
    *,
    scope: str,
    frame_index: int,
    format_name: str,
    dpi: int,
    part: complex_data.ShownPart | None = None,
) -> dict[str, Any]:
    """The record beside a picture of ``stack``: ``item``'s, its rows and
    columns in the picture's order."""
    data_array = stack.data_array
    attrs = dict(data_array.attrs)
    complex_values = part is not None and complex_data.is_complex(stack.data)
    if complex_values:
        attrs = part.attrs(attrs)
    return {
        "pyathina_image_export": 1,
        "name": item.name,
        "kind": item.kind,
        "source_path": stack.source_path,
        "scope": scope,
        "frame_index": int(frame_index),
        "chunk_index": int(item.current_chunk) if item.is_4d else None,
        "format": format_name,
        "resolution_dpi": int(dpi),
        **({"complex_part": part.record()} if complex_values else {}),
        "attrs": _metadata_value(attrs),
        "coordinates": {
            axis: {
                "values": _metadata_value(
                    np.asarray(data_array.coords[axis].values)
                ),
                "attrs": _metadata_value(
                    dict(data_array.coords[axis].attrs)
                ),
            }
            for axis in ("z", "y", "x")
        },
    }


def joined_layers_text(path: str | Path, layers: int) -> str:
    """What to say of a written GIF or WebP file with fewer frames than the
    ``layers`` exported: such a file holds layers in a row that look alike as
    one frame, shown for longer. "" for any other."""
    if Path(path).suffix.casefold() not in {".gif", ".webp"} or layers < 2:
        return ""
    with Image.open(path) as picture:
        frames = int(getattr(picture, "n_frames", 1))
    if frames >= layers:
        return ""
    return (
        "layers in a row that look alike are one frame: "
        f"{frames} frame{'' if frames == 1 else 's'} for {layers} layers"
    )


def metadata_file(picture: Path) -> Path:
    """The file beside an exported picture (no TIFF) that holds its metadata."""
    return picture.with_name(picture.name + ".metadata.json")


def export_image_item(
    item: ExperimentItem,
    path: str | Path,
    *,
    format_name: str,
    scope: str,
    frame_index: int = 0,
    dpi: int = 300,
    part: complex_data.ShownPart | None = None,
) -> Path:
    """A frame or the stack as a picture (TIFF: the values themselves).
    Complex values are exported as ``part`` (the part an image window
    shows), which the metadata records. A map of directions has the colors in
    which its window opens."""
    if item.stack is None:
        raise ValueError("The selected dataset is not an image stack.")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stack = item.stack
    scope_key = str(scope).strip().casefold()
    entire_stack = scope_key == "stack"
    index = max(0, min(int(frame_index), stack.n_images - 1))
    format_key = str(format_name).strip().upper()

    if format_key == "TIFF":
        return export_image_item_tiff(
            item,
            destination,
            frame_index=None if entire_stack else index,
            dpi=dpi,
            part=part,
        )

    stack = stack.as_shown()
    data = (
        np.asarray(stack.data)
        if entire_stack
        else np.asarray(stack.data[index : index + 1])
    )
    if complex_data.is_complex(data):
        if part is None:
            raise ValueError("Give the part of the complex values to export.")
        data = part.values(data)
    if is_direction_map(stack):  # gray would show -180° and 180° as opposite
        degrees = np.degrees(data) if stack_in_radians(stack) else data
        images = [Image.fromarray(direction_colors(frame), mode="RGB") for frame in degrees]
    else:
        images = [Image.fromarray(frame, mode="L") for frame in _normalized_uint8(data)]
    first, rest = images[0], images[1:]
    save_kwargs: dict[str, Any] = {"dpi": (int(dpi), int(dpi))}
    if format_key == "PDF":
        first = first.convert("RGB")
        rest = [image.convert("RGB") for image in rest]
        # (Pillow takes the title from the file's name otherwise.)
        save_kwargs.update(save_all=bool(rest), append_images=rest, title=destination.stem)
    elif format_key == "GIF":
        save_kwargs = {
            "save_all": True,
            "append_images": rest,
            "duration": 200,
            "loop": 0,
        }
    elif format_key == "WEBP" and entire_stack:
        save_kwargs.update(
            save_all=True,
            append_images=rest,
            duration=200,
            loop=0,
            quality=95,
        )
    elif format_key in {"JPEG", "JPG"}:
        save_kwargs["quality"] = 95
    metadata = json.dumps(
        _export_metadata(
            item,
            stack,
            scope="stack" if entire_stack else "image",
            frame_index=index,
            format_name=format_key,
            dpi=dpi,
            part=part,
        ),
        indent=2,
        default=str,
    )
    with replaced_together(destination, metadata_file(destination)) as (picture, sidecar):
        first.save(picture, format=format_key, **save_kwargs)
        sidecar.write_text(metadata, encoding="utf-8")
    return destination
