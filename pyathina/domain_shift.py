"""The shift that shadows hide, told by the domain walls. For the magnetization
map (:mod:`pyathina.magnetization_map`).

The images of a turning sample are laid on each other by their brightness
(:mod:`pyathina.image_laying`). A part of it turns with the light: shadows, and
slopes that face the light or not. For the brightness it is the same whether the
edges of a square have a bright and a dark side, or whether the image is shifted
along its light. So images with shadows come to lie apart by about the length of
the shadows, all by the same vector on the camera, and yet they match perfectly.

The domains tell it. Turn the sample once round, and the XMCD of a pixel rises
and falls once. At the wall between two domains of images that are shifted so it
does this twice, and no magnetization can. Two cases stay open: three images,
which any wave fits, and a wall between domains up and down. There the shift
looks like magnetization across the wall, in all walls the same way round.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np
from scipy.special import chdtri

from pyathina.image_laying import Place, blurred

TILES = 4  # x 4 parts of the image, whose answers must agree: their scatter is the error
WALL = 6.0  # times the noise: so steep is a wall
SLOWLY = 6.0  # px: what changes over more than this is no wall
PAIRED = 0.05  # px: so well w2 lies on w1
FEW = 100  # pixels at walls: fewer tell nothing
MANY = 60_000  # so many are enough
SETTLED = 0.03  # px: a smaller step is none
KNOWN = 0.3  # px: a shift that is known no better, and is not much larger, is not known
LEAST = 0.1  # px: the lenses bend the images a little, so no wall tells it better


def common_shift(
    xmcd: np.ndarray, bright: np.ndarray, ways: np.ndarray, places: Sequence[Place], apart: Sequence[float],
    tell: Callable[[], None] = lambda: None,
) -> tuple[np.ndarray, float] | None:
    """(the vector by which all images are still to be moved on the camera, x to
    the right and y up; its error), in pixels. None where the domains do not
    tell it. ``xmcd``: the images as ``places`` lay them on the first one, and how
    ``bright`` the sample is there; ``ways``: their waves
    (magnetization_map.light_vectors); ``apart``: how far each image may be off
    by itself."""
    if len(xmcd) < 4:
        return None
    walls, shift = _Walls(xmcd, bright, ways, places, apart), np.zeros(2)
    for _ in range(12):
        tell()
        found = walls.ask(shift)
        if found is None:
            return None
        step, spread = found
        step = step * min(1.0, 2.0 / max(float(np.hypot(*step)), 1e-9))
        shift = shift + step
        if np.hypot(*step) < SETTLED:
            error, size = float(np.hypot(np.sqrt(np.linalg.eigvalsh(spread)[-1]), LEAST)), float(np.hypot(*shift))
            if error > max(KNOWN, min(size / 4.0, 1.0)) or size > 0.05 * max(xmcd.shape):
                return None
            return (shift if size > 2.0 * error else np.zeros(2)), error
    return None


class _Walls:
    """What the XMCD at the domain walls asks for. A shift of all images on the
    camera moves each of them another way on image 1, as they were turned back.
    How much that changes an image follows from the slopes of its wave."""

    def __init__(
        self, xmcd: np.ndarray, bright: np.ndarray, ways: np.ndarray, places: Sequence[Place], apart: Sequence[float],
    ) -> None:
        self.xmcd, self.count = xmcd, len(xmcd)
        self.level = _slopes([np.log(np.maximum(blurred(np.nan_to_num(bright), 1.0), 1e-6 * np.nanmax(bright)))])
        ways = self._as_they_fit(ways)
        self.solve = np.linalg.pinv(ways)
        self.left = np.eye(self.count) - ways @ self.solve  # what no wave describes
        self.back = np.array([np.linalg.inv(place.linear) for place in places])
        # (2, images, 6): how an image differs that is still to be moved by 1 px to
        # the right, or up, from the slopes of the three parts of the wave in x and y.
        self.way = -np.einsum("ic,idj->jicd", ways, self.back).reshape(2, self.count, 6)
        self.square = np.einsum("jia,ik,lkb->jlab", self.way, self.left, self.way)
        # The same for one image that is off by itself, as far as ``apart`` says.
        self.alone = np.einsum("jka,ki,lib,i->jlabi", self.way, self.left, self.way, np.asarray(apart) / np.sqrt(2.0))
        # And for w2 that lies PAIRED beside w1 in one image: at the edges of the sample that makes an XMCD, too, of half
        # of the slope of the logarithm of the brightness (its ``level``).
        self.paired = np.einsum("jka,ki,idl->jlaid", self.way, self.left, self.back) * PAIRED / 2.0
        own = np.kron(self.solve @ self.solve.T, np.eye(2))
        self.of_noise = np.einsum("jlab,ab->jl", self.square, own)

    def _as_they_fit(self, ways: np.ndarray) -> np.ndarray:
        """The waves; that of an image in which w1 and w2 are exchanged is turned round."""
        step = max(1, int(np.sqrt(self.xmcd[0].size / 20_000)))
        some = self.xmcd[:, ::step, ::step].reshape(self.count, -1)
        some = some[:, np.isfinite(some).all(axis=0)]
        if some.shape[1] < FEW:
            return ways
        some = some - some.mean(axis=1, keepdims=True)
        tries = [ways] + [ways * np.where(np.arange(self.count) == k, -1.0, 1.0)[:, None] for k in range(self.count)]
        off = [float(np.sum((some - one @ (np.linalg.pinv(one) @ some)) ** 2)) for one in tries]
        k = int(np.argmin(off))
        return tries[k] if off[k] < 0.3 * off[0] else ways

    def _at(self, shift: np.ndarray) -> np.ndarray:
        """The images as they lie with all of them moved by ``shift`` on the camera."""
        size, moved = self.xmcd.shape[:0:-1], []
        for image, back in zip(self.xmcd, self.back):
            x, y = back @ shift
            moved.append(cv2.warpAffine(
                image, np.array([[1, 0, x], [0, 1, -y]]), size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"),
            ))
        return np.stack(moved)

    def _seen(self, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, list[slice]] | None:
        """(the slopes of the wave, 6 x pixels; what no wave describes, images x
        pixels; the slopes of the brightness, 2 x pixels; the noise of a slope of
        the wave; which pixels are in one part of the image)
        for the pixels at walls. None with too few of them, or when most are
        between domains up and down."""
        images = self._at(shift)
        known = np.isfinite(images).all(axis=0)
        inner = cv2.erode(known.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0).astype(bool)
        if np.count_nonzero(inner) < 20 * FEW:
            return None
        smooth = np.stack([blurred(np.where(known, image, 0.0).astype(np.float32), 1.0) for image in images])
        waves, rest = (np.tensordot(one.astype(np.float32), smooth, 1) for one in (self.solve, self.left))
        steep = _slopes(waves)
        # The noise of a slope is that of what no wave describes.
        step = max(1, int(np.sqrt(inner.size / MANY)))
        noise = np.median((_slopes(rest)[:, ::step, ::step] ** 2).sum(axis=0)[inner[::step, ::step]])
        noise = float(noise / chdtri(2 * (self.count - 3), 0.5))
        (flat, up), least = (
            [(part**2).sum(axis=0) for part in (steep[:4], steep[4:])],
            [2.0 * WALL * noise * float((part**2).sum()) for part in (self.solve[:2], self.solve[2:])],
        )
        rows, columns = np.nonzero(inner & (flat > up) & (flat > least[0]))
        if rows.size < max(FEW, np.count_nonzero(inner & (up >= flat) & (up > least[1]))):
            return None
        every = max(1, rows.size // MANY)
        rows, columns = rows[::every], columns[::every]
        tile = (rows * TILES // known.shape[0]) * TILES + columns * TILES // known.shape[1]
        order = np.argsort(tile, kind="stable")
        rows, columns, ends = rows[order], columns[order], np.searchsorted(tile[order], np.arange(TILES**2 + 1))
        # A wall is sharp. What changes slowly comes from the light, or from w1 and w2 that are not equally bright.
        where = np.where(inner, 1.0, 1e-6).astype(np.float32)
        slowly = blurred(where, SLOWLY)
        sharp = lambda ones: np.stack([
            (one - blurred(one * where, SLOWLY) / slowly)[rows, columns] for one in ones
        ]).astype(np.float64)
        parts = [slice(a, b) for a, b in zip(ends[:-1], ends[1:]) if b > a]
        return sharp(steep), sharp(rest), self.level[:, rows, columns].astype(np.float64), noise, parts

    def ask(self, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """(the step beyond ``shift`` that the walls ask for, by least squares;
        its covariance); None when they do not tell it."""
        seen = self._seen(shift)
        if seen is None:
            return None
        steep, rest, level, noise, parts = seen
        weight = np.ones(rest.shape[1])
        for _ in range(4):  # dirt, and a domain that changed in one image, count little
            square = np.array([
                np.einsum("jlab,ab->jl", self.square, (steep[:, one] * weight[one]) @ steep[:, one].T)
                - noise * self.of_noise * weight[one].sum() for one in parts
            ])
            both = np.array([
                np.einsum("jia,ia->j", self.way, (rest[:, one] * weight[one]) @ steep[:, one].T) for one in parts
            ])
            whole = square.sum(axis=0)
            sizes = np.linalg.eigvalsh(whole)
            if sizes[0] < 0.25 * noise * np.trace(self.of_noise) * weight.sum() or sizes[0] < 0.01 * sizes[1]:
                return None  # (hardly more than the noise has)
            step = np.linalg.solve(whole, both.sum(axis=0))
            off = ((rest - self.left @ np.einsum("j,jia->ia", step, self.way) @ steep) ** 2).sum(axis=0)
            weight = 1.0 / (1.0 + off / (4.0 * max(float(np.median(off)), 1e-30)))
        off = both - square @ step
        alone = np.einsum("jlabi,ab->jli", self.alone, (steep * weight) @ steep.T)
        paired = np.einsum("jlaid,ad->jli", self.paired, (steep * weight) @ level.T)
        spread = off.T @ off * len(parts) / max(len(parts) - 2, 1)
        spread = spread + np.einsum("jli,kli->jk", alone, alone) + np.einsum("jli,kli->jk", paired, paired)
        inverse = np.linalg.inv(whole)
        return step, inverse @ spread @ inverse


def _slopes(images: np.ndarray) -> np.ndarray:
    """The slopes of images to the right and up: two for each, one after the other."""
    across, down = np.array([[-0.5, 0.0, 0.5]]), np.array([[-0.5], [0.0], [0.5]])
    return np.stack([
        sign * cv2.filter2D(image, cv2.CV_32F, kernel) for image in images for sign, kernel in ((1, across), (-1, down))
    ])
