"""The shift that shadows hide, told by the domain walls (pyathina.domain_shift)."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import ndimage

from pyathina.domain_shift import common_shift
from pyathina.image_laying import Place, turn_matrix
from pyathina.magnetization_map import light_vectors

SHIFT = np.array([1.4, -0.9])  # px: how far the images are still to be moved on the camera


def domains(seed: int = 0, size: int = 160, out: bool = False) -> np.ndarray:
    """a, b and c of a film of domains, which point four ways in the plane, or in and out of it."""
    rng = np.random.default_rng(seed)
    row, column = np.mgrid[:size, :size]
    points = rng.uniform(0, size, (40, 2))
    which = np.argmin([(row - a) ** 2 + (column - b) ** 2 for a, b in points], axis=0)
    way = np.radians(rng.choice([20.0, 110.0, 200.0, 290.0], 40))
    up = rng.choice([-1.0, 1.0], 40)
    parts = [0 * up, 0 * up, 0.014 * up] if out else [0.048 * np.cos(way), 0.048 * np.sin(way), 0 * way]
    return np.stack([ndimage.gaussian_filter(part[which], 1.2) for part in parts])


def laid(m: np.ndarray, azimuths, noise: float = 0.002, seed: int = 1) -> tuple:
    """The XMCD of images that were laid on image 1 without the last SHIFT, their waves and places."""
    rng = np.random.default_rng(seed)
    places = [Place(turn_matrix(azimuth), np.zeros(2)) for azimuth in azimuths]
    ways = light_vectors([-azimuth for azimuth in azimuths])
    images = []
    for way, place in zip(ways, places):
        x, y = np.linalg.inv(place.linear) @ SHIFT  # they show what lies so far before
        image = ndimage.shift(np.tensordot(way, m, 1), (-y, x), order=3, mode="nearest")
        images.append((image + rng.normal(0, noise, image.shape)).astype(np.float32))
    return np.stack(images), np.ones(m.shape[1:], np.float32), ways, places, np.full(len(places), 0.05)


class CommonShiftTests(unittest.TestCase):
    def test_the_walls_tell_the_shift_and_its_error(self) -> None:
        for azimuths in ((0, 72, 144, 216, 288), (0, 90, 180, 270), (10, 60, 130, 170, 250, 300)):
            shift, error = common_shift(*laid(domains(), azimuths))
            self.assertLess(np.hypot(*(shift - SHIFT)), 0.12, azimuths)
            self.assertLess(error, 0.25)

    def test_images_that_lie_well_stay(self) -> None:
        m = domains(3)
        _xmcd, bright, ways, places, own = laid(m, (0, 72, 144, 216, 288))
        rng = np.random.default_rng(2)
        still = np.stack([np.tensordot(way, m, 1) + rng.normal(0, 0.002, m.shape[1:]) for way in ways]).astype(np.float32)
        shift, error = common_shift(still, bright, ways, places, own)
        np.testing.assert_array_equal(shift, 0.0)
        self.assertLess(error, 0.2)

    def test_uneven_light_and_exchanged_helicities_do_not_lead_astray(self) -> None:
        xmcd, bright, ways, places, own = laid(domains(), (0, 72, 144, 216, 288))
        y, x = np.mgrid[-1:1:160j, -1:1:160j]
        rng = np.random.default_rng(4)
        for image in xmcd:  # w1 and w2 are not equally bright, and the light is uneven
            a, b, c = rng.normal(0, 0.03, 3)
            image += (a * x + b * y + c).astype(np.float32)
        shift, _error = common_shift(xmcd, bright, ways, places, own)
        self.assertLess(np.hypot(*(shift - SHIFT)), 0.15)
        xmcd[2] *= -1.0
        shift, _error = common_shift(xmcd, bright, ways, places, own)
        self.assertLess(np.hypot(*(shift - SHIFT)), 0.15)

    def test_an_error_between_the_helicities_at_bright_edges(self) -> None:
        # Bright squares with one domain each: w2 that lies 0.05 px beside w1 makes an XMCD at their edges, and with four
        # images that looks like a shift of all, by up to 1.5 px.
        rng = np.random.default_rng(6)
        row, column = np.mgrid[:160, :160]
        inside = np.maximum(abs(row % 32 - 16), abs(column % 32 - 16)) < 10
        way = np.radians(rng.choice([20.0, 110.0, 200.0, 290.0], (5, 5)))[row // 32, column // 32]
        m = np.stack([ndimage.gaussian_filter(one * inside, 1.0) for one in (0.048 * np.cos(way), 0.048 * np.sin(way), 0 * way)])
        bright = (0.6 + 0.6 * ndimage.gaussian_filter(inside.astype(float), 1.0)).astype(np.float32)
        azimuths = (0, 22, 77, 190)
        places = [Place(turn_matrix(azimuth), np.zeros(2)) for azimuth in azimuths]
        ways, down, across = light_vectors([-azimuth for azimuth in azimuths]), *np.gradient(np.log(bright))
        moved = {"even": 0, "bright": 0}
        for seed in range(8):
            noise = np.random.default_rng(seed)
            images = np.stack([
                np.tensordot(way, m, 1) + noise.normal(0, 0.002, inside.shape) + 0.5 * (x * across + y * down)
                for way, (x, y) in zip(ways, noise.normal(0, 0.05, (4, 2)))
            ]).astype(np.float32)
            for name, one in (("even", np.ones_like(bright)), ("bright", bright)):
                found = common_shift(images, one, ways, places, np.full(4, 0.03))
                moved[name] += found is not None and np.any(found[0])
        self.assertGreater(moved["even"], 3)  # if nothing told it that there are edges
        self.assertEqual(moved["bright"], 0)

    def test_what_the_domains_cannot_tell(self) -> None:
        self.assertIsNone(common_shift(*laid(domains(), (0, 120, 240))))  # any wave fits three images
        self.assertIsNone(common_shift(*laid(domains(out=True), (0, 72, 144, 216, 288))))  # looks like a real wall
        self.assertIsNone(common_shift(*laid(0 * domains(), (0, 72, 144, 216, 288))))  # no walls


if __name__ == "__main__":
    unittest.main()
