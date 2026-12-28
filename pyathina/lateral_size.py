"""Equal Lateral Dimensions (Image > Geometry): datasets of different lateral
sizes are cropped to the fewest pixels along x and the fewest along y among
them (Igor's rows and columns), so that they line up pixel for pixel.

Pixels go from the start (the first rows and columns), from the end, or
from both ends (half at each; an odd one at the end). Layers and chunks are
kept. The coordinates are cropped with the data, so the pixels that stay
keep their x and y (unlike Igor's DeletePoints, which keeps the start).
The start is that of the image as its window shows it, the lowest x and y,
also of a dataset stored from high to low: the same places go from each.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pyathina.image_operations import drift_of_other_size
from pyathina.models import ImageStack, falls

START, END, BOTH = "start", "end", "both"
WHERE = (START, END, BOTH)


@dataclass(frozen=True)
class LateralCrop:
    """The pixels one dataset loses along x (Igor's rows) and along y
    (Igor's columns), each as (at the start, at the end): the lowest and the
    highest coordinates."""

    x: tuple[int, int]
    y: tuple[int, int]

    @property
    def removed(self) -> tuple[int, int]:
        """Pixels removed along x and along y."""
        return sum(self.x), sum(self.y)


def split_excess(excess: int, where: str) -> tuple[int, int]:
    """``excess`` pixels to remove, as (at the start, at the end): all at
    the start, all at the end, or half at each end, an odd one at the end."""
    if excess < 0:
        raise ValueError("A dataset cannot gain pixels.")
    if where == START:
        return excess, 0
    if where == END:
        return 0, excess
    if where == BOTH:
        return excess // 2, excess - excess // 2
    raise ValueError(f"Remove pixels from the start, the end or both ends, not {where!r}.")


def lateral_size(stack: ImageStack) -> tuple[int, int]:
    """(pixels along x, pixels along y): Igor's rows and columns."""
    rows_y, columns_x = stack.shape2d
    return columns_x, rows_y


def common_lateral_size(sizes: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """The size every dataset can keep: the fewest pixels along x and the
    fewest along y (from different datasets, maybe)."""
    if not sizes:
        raise ValueError("No datasets.")
    return min(nx for nx, _ny in sizes), min(ny for _nx, ny in sizes)


def lateral_crops(
    sizes: Sequence[tuple[int, int]], where: str
) -> tuple[tuple[int, int], list[LateralCrop]]:
    """The common size, and what each dataset of ``sizes`` (x, y) loses."""
    nx, ny = common_lateral_size(sizes)
    return (nx, ny), [
        LateralCrop(split_excess(sx - nx, where), split_excess(sy - ny, where))
        for sx, sy in sizes
    ]


def crop_as_stored(stack: ImageStack, crop: LateralCrop) -> LateralCrop:
    """``crop`` in the order the pixels of ``stack`` are stored in: on an axis
    from high to low its start is at the end."""
    return LateralCrop(
        crop.x[::-1] if falls(stack.x_coords) else crop.x,
        crop.y[::-1] if falls(stack.y_coords) else crop.y,
    )


def crop_laterally(stack: ImageStack, crop: LateralCrop) -> ImageStack:
    """A new stack without the pixels ``crop`` removes: every layer and
    chunk alike, the coordinates with the data, the metadata kept."""
    da = stack.data_array
    assert da is not None
    nx, ny = lateral_size(stack)
    stored = crop_as_stored(stack, crop)
    (x_start, x_end), (y_start, y_end) = stored.x, stored.y
    if min(x_start, x_end, y_start, y_end) < 0:
        raise ValueError("A dataset cannot gain pixels.")
    if x_start + x_end >= nx or y_start + y_end >= ny:
        raise ValueError(f"{stack.name}: that would remove every pixel.")
    result = da.isel(
        x=slice(x_start, nx - x_end),
        y=slice(y_start, ny - y_end),
    ).copy(deep=True)
    drift_of_other_size(result.attrs, da.shape, result.shape)
    return ImageStack.from_xarray(result, name=stack.name, source_path=stack.source_path)
