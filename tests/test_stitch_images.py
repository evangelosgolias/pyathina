"""Image > Stitch Images: neighbouring regions as one large map (2026-12-24).

The places, factors and values are compared with those of made-up scenes from
which the pieces were cut."""

from __future__ import annotations

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter, shift

from pyathina import stitching as st
from pyathina.chunks import ChunkRunCancelled
from pyathina.experiment import Experiment
from pyathina.history_macro import Words, written
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, angle_period
from pyathina.models import ImageStack
from pyathina.stitch_images_window import PIN, X, Y
from pyathina.wave_console import PyAthinaSession, WaveConsole
from tests.main_window_case import MainWindowTestCase
from tests.test_overlay import stack_of

SIDE = 200


def scene(size: int, seed: int, kind: str = "domains") -> np.ndarray:
    """Domains with small dark flakes, a weak contrast, or squares that repeat."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size]
    if kind == "squares":
        return gaussian_filter(1 + 0.4 * ((x % 40 < 20) & (y % 40 < 20)), 1.0)
    values = 1 + (0.04 if kind == "weak" else 0.3) * (gaussian_filter(rng.standard_normal((size, size)), 8) > 0)
    if kind == "domains":
        for _flake in range((size // 60) ** 2):
            (at_x, at_y), radius = rng.uniform(0, size, 2), rng.uniform(3, 7)
            values[np.hypot(x - at_x, y - at_y) < radius] = 0.4
    return gaussian_filter(values, 1.0)


def scanned(values: np.ndarray, energies, name: str = "Fe"):
    """A stack with a layer at each energy."""
    stack = stack_of(values, name)
    z = xr.DataArray(np.asarray(energies, dtype=float), dims=("z",), attrs={"units": "eV"})
    return ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name=name)


def cut(values: np.ndarray, place, side: int = SIDE) -> np.ndarray:
    """A piece whose first pixel lies at (x, y) of a scene."""
    x, y = (int(np.floor(one)) for one in place)
    part = values[y:y + side + 8, x:x + side + 8]
    return shift(part, (y - place[1], x - place[0]), order=3)[:side, :side]


def mosaic(columns: int, rows: int, overlap: float, *, seed: int = 1, kind: str = "domains", light: float = 0.0,
           noise: float = 0.02, foreign: bool = False):
    """Pieces of a scene with their places and the brightness of each; all
    with the uneven light and the pixel pattern of one camera. ``foreign``:
    the last piece is of another scene."""
    rng = np.random.default_rng(seed)
    pitch = SIDE * (1 - overlap)
    size = int(SIDE + pitch * max(columns, rows) + 50)
    y, x = np.mgrid[-1:1:SIDE * 1j, -1:1:SIDE * 1j]
    camera = (1 + light * (x - 0.7 * y - x * x - y * y)) * (1 + 0.02 * rng.standard_normal((SIDE, SIDE)))
    sample, other = scene(size, seed, kind), scene(size, seed + 100, kind)
    images, places, gains = [], [], []
    for row in range(rows):
        for column in range(columns):
            place = 15 + column * pitch + rng.uniform(-5, 5), 15 + row * pitch + rng.uniform(-5, 5)
            gain = float(rng.uniform(0.8, 1.25))
            last = foreign and len(images) == rows * columns - 1
            clean = 1000 * gain * cut(other if last else sample, place) * camera
            images.append((clean + 1000 * noise * rng.standard_normal(clean.shape)).astype(np.float32))
            places.append(place)
            gains.append(gain)
    return images, places, np.array(gains)


def searched(images, light: bool = True) -> list[st.Searched]:
    return [st.Searched(image, light, 1) for image in images]


def off(found, places, pieces) -> float:
    """How far places are from the true ones, whatever the origin, at most."""
    by = np.array([np.subtract(found[index], places[index]) for index in pieces])
    return float(np.hypot(*(by - by.mean(axis=0)).T).max())


class PlacesTests(unittest.TestCase):
    def placed(self, images, **given) -> st.Placed:
        return st.place_all(
            searched(images), given.pop("places", st.side_by_side([image.shape for image in images])),
            used=given.pop("used", range(len(images))), **given,
        )

    def test_pieces_with_uneven_light_and_a_camera_pattern_find_their_places(self) -> None:
        for overlap, light in ((0.12, 0.05), (0.25, 0.2), (0.5, 0.2)):
            images, places, _gains = mosaic(3, 2, overlap, light=light)
            found = self.placed(images)
            self.assertEqual(found.alone, (), overlap)
            self.assertLess(off(found.places, places, range(6)), 0.6, overlap)

    def test_two_pieces_and_a_weak_contrast(self) -> None:
        images, places, _gains = mosaic(2, 1, 0.4, kind="weak", light=0.05, noise=0.01)
        self.assertLess(off(self.placed(images).places, places, range(2)), 1.0)

    def test_twelve_pieces(self) -> None:
        images, places, _gains = mosaic(4, 3, 0.2, seed=5)
        found = self.placed(images)
        self.assertEqual(found.alone, ())
        self.assertGreaterEqual(len(found.matches), 14)
        self.assertLess(off(found.places, places, range(12)), 0.5)

    def test_a_foreign_piece_stays_where_it_was_and_is_named(self) -> None:
        images, places, _gains = mosaic(3, 2, 0.25, foreign=True)
        start = st.side_by_side([image.shape for image in images])
        found = self.placed(images)
        self.assertEqual(found.alone, (5,))
        self.assertEqual(found.places[5], start[5])
        self.assertLess(off(found.places, places, range(5)), 0.5)

    def test_a_pattern_that_repeats_gives_no_place_but_snaps_nearby(self) -> None:
        images, places, _gains = mosaic(3, 1, 0.3, kind="squares")
        found = self.placed(images)
        self.assertEqual((found.matches, found.alone), ((), (0, 1, 2)))
        near = [places[0], (places[1][0] + 7, places[1][1] - 6), places[2]]
        snapped = st.snapped(searched(images), near, 1, [0, 2])
        np.testing.assert_allclose(snapped.places[1], places[1], atol=0.3)
        self.assertEqual(snapped.places[2], places[2])

    def test_one_image_twice_is_no_match_in_the_search(self) -> None:
        # What stands still in every image fits best without any shift.
        images, _places, _gains = mosaic(2, 1, 0.3)
        self.assertEqual(self.placed([images[0], images[0]]).alone, (0, 1))

    def test_pinned_and_unused_pieces(self) -> None:
        images, places, _gains = mosaic(3, 1, 0.3)
        start = [(0.0, 0.0), (500.0, 40.0), (900.0, 0.0)]
        found = self.placed(images, places=start, pinned=[1], used=[1, 2])
        self.assertEqual(found.places[:2], tuple(start[:2]))
        np.testing.assert_allclose(
            np.subtract(found.places[2], found.places[1]), np.subtract(places[2], places[1]), atol=0.3
        )

    def test_a_pair_that_contradicts_the_others_is_dropped(self) -> None:
        true = [(0, 0), (100, 0), (0, 100), (100, 100)]
        matches = [
            st.Match(
                a, b, tuple(np.subtract(true[b], true[a]) + ((30, -20) if (a, b) == (0, 3) else (0, 0))), 0.1, 9.0 + a
            )
            for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (0, 3))
        ]
        found = st.solved([(0.0, 0.0)] * 4, matches, [], 100, range(4))
        np.testing.assert_allclose(found.places, true, atol=1e-6)
        self.assertEqual([(one.first, one.second) for one in found.contradicting], [(0, 3)])

    def test_the_uncertainty_is_that_of_the_error(self) -> None:
        ratios = []
        for seed in range(4):
            images, places, _gains = mosaic(2, 2, 0.35, seed=20 + seed, light=0.1)
            for match in self.placed(images).matches:
                apart = np.subtract(places[match.second], places[match.first]) - match.shift
                ratios.append(np.hypot(*apart) / match.error)
        self.assertGreater(len(ratios), 12)
        self.assertLess(np.median(ratios), 1.3)
        self.assertGreater(np.median(ratios), 0.15)

    def test_a_round_field_of_view_is_told_from_a_sample(self) -> None:
        images, places, _gains = mosaic(3, 2, 0.4)
        y, x = np.mgrid[-1:1:SIDE * 1j, -1:1:SIDE * 1j]
        inside = np.hypot(x, y) < 0.95
        noise = np.random.default_rng(3)
        self.assertIsNone(st.field_of_view(images))
        round_ones = [np.where(inside, image, noise.normal(30, 5, image.shape)).astype(np.float32) for image in images]
        rim = st.field_of_view(round_ones)
        self.assertFalse(np.any(rim & ~inside))
        self.assertGreater(rim.sum(), 0.8 * inside.sum())
        found = self.placed([st.without(image, rim) for image in round_ones])
        self.assertEqual(found.alone, ())
        self.assertLess(off(found.places, places, range(6)), 0.6)

    def test_cancel_stops_the_search(self) -> None:
        def progress(done: int, _total: int) -> None:
            if done:
                raise ChunkRunCancelled("Cancelled.")

        with self.assertRaises(ChunkRunCancelled):
            self.placed(mosaic(3, 1, 0.3)[0], progress=progress)

    def test_agreement_names_the_worst_and_what_hangs_on_nothing(self) -> None:
        match = st.Match(0, 1, (100.0, 0.0), 0.1, 20.0)
        found = st.agreement([(0, 0), (103, 4), (500, 0)], [0, 1, 2], {(0, 1): match})
        self.assertAlmostEqual(found.within, 5, delta=0.01)
        self.assertEqual((found.overlaps, found.alone), (1, (2,)))
        alone = st.agreement([(0, 0), (100, 0)], [0, 1], {(0, 1): None})
        self.assertEqual((alone.unlike, alone.alone), (((0, 1),), (0, 1)))


class BrightnessTests(unittest.TestCase):
    def test_factors_of_light(self) -> None:
        images, places, gains = mosaic(3, 2, 0.2)
        found = st.brightness(images, places, range(6), st.FACTOR)
        made = np.array(found.factors) * gains
        np.testing.assert_allclose(made / made.mean(), 1, atol=0.004)
        self.assertAlmostEqual(np.prod(found.factors), 1, places=6)
        self.assertLess(found.uneven, 0.003)

    def test_uneven_light_is_told(self) -> None:
        images, places, _gains = mosaic(3, 2, 0.2, light=0.1)
        self.assertGreater(st.brightness(images, places, range(6), st.FACTOR).uneven, 0.01)

    def test_factor_and_offset(self) -> None:
        images, places, gains = mosaic(3, 1, 0.35, noise=0.005)
        ups = 0, 150, -80
        images = [image + up for image, up in zip(images, ups)]
        found = st.brightness(images, places, range(3), st.LINEAR)
        slopes = np.array(found.factors) * gains
        np.testing.assert_allclose(slopes / slopes.mean(), 1, atol=0.03)
        made = [by * image + up for by, up, image in zip(found.factors, found.offsets, images)]
        left = np.nanstd(st.difference(images, layout(images, places), found))
        self.assertLess(left, 25)  # noise and the camera's pixels, of about 1100
        self.assertAlmostEqual(np.mean([one.mean() for one in made]), np.mean([one.mean() for one in images]), delta=1)

    def test_offsets_of_values_around_zero(self) -> None:
        _images, places, _gains = mosaic(3, 1, 0.3, noise=0)
        images = [cut(scene(600, 7), place) / 10 - 0.1 + up for place, up in zip(places, (0, 0.05, -0.02))]
        self.assertEqual(st.kind_of(images, None), st.SIGNED)
        self.assertNotIn(st.FACTOR, st.WAYS[st.SIGNED])
        found = st.brightness(images, places, range(3), st.OFFSET)
        np.testing.assert_allclose(np.array(found.offsets) + (0, 0.05, -0.02), 0.01, atol=0.001)
        self.assertEqual(found.factors, (1.0,) * 3)

    def test_a_piece_without_an_overlap_stays_as_measured(self) -> None:
        images, places, _gains = mosaic(3, 1, 0.3)
        found = st.brightness(images, [*places[:2], (2000, 0)], range(3), st.FACTOR)
        self.assertEqual((found.factors[2], found.unknown), (1.0, (2,)))


def layout(images, places, blend=st.SOFT, period=None, order=1) -> st.Layout:
    return st.Layout(tuple(one.shape for one in images), tuple(places), tuple(range(len(images))), blend, period, order)


class MapTests(unittest.TestCase):
    def test_values_of_one_piece_are_its_own_and_nothing_is_outside(self) -> None:
        rng = np.random.default_rng(0)
        first, second = (rng.integers(0, 65535, (30, 40), dtype=np.uint16) for _piece in range(2))
        for blend in st.BLENDS:
            made = st.stitched([first, second], layout([first, second], [(0, 0), (30, 5)], blend))
            self.assertEqual((made.shape, made.dtype), ((35, 70), np.float32))
            np.testing.assert_array_equal(made[:30, :30], first[:, :30])
            np.testing.assert_array_equal(made[5:, 40:], second[:, 10:])
            self.assertTrue(np.isnan(made[30:, :30]).all() and np.isnan(made[:5, 40:]).all())
            both, a, b = made[5:30, 30:40], first[5:, 30:].astype(float), second[:25, :10].astype(float)
            if blend == st.MEAN:
                np.testing.assert_allclose(both, (a + b) / 2, rtol=1e-6)
            elif blend == st.SHARP:
                np.testing.assert_array_equal(both, np.where(both == a, a, b))
                np.testing.assert_array_equal(both[10, [0, -1]], [a[10, 0], b[10, -1]])
            else:
                self.assertTrue(np.all((both >= np.minimum(a, b) * 0.999999) & (both <= np.maximum(a, b) * 1.000001)))
                # At the edge of a piece the other one counts nearly alone.
                np.testing.assert_allclose(both[10, 0], a[10, 0] + (b[10, 0] - a[10, 0]) / 11, rtol=1e-6)

    def test_parts_of_a_pixel_are_interpolated_but_for_a_sharp_seam(self) -> None:
        ramp = np.tile(np.arange(20.0), (10, 1))
        pieces = [ramp, ramp + 12.25]
        soft = st.stitched(pieces, layout(pieces, [(0, 0), (12.25, 0)]))
        self.assertEqual(soft.shape, (10, 32))
        np.testing.assert_allclose(soft, np.tile(np.arange(32.0), (10, 1)), atol=1e-6)
        sharp = st.stitched(pieces, layout(pieces, [(0, 0), (12.25, 0)], st.SHARP))
        self.assertTrue(np.isin(sharp, np.concatenate(pieces)).all())

    def test_pixels_without_a_value_take_that_of_the_other_piece(self) -> None:
        first, second = np.ones((10, 20)), np.full((10, 20), 3.0)
        first[5, 15] = np.nan
        made = st.stitched([first, second], layout([first, second], [(0, 0), (10, 0)]))
        self.assertEqual(made[5, 15], 3)
        self.assertFalse(np.isnan(made).any())

    def test_angles_are_joined_the_short_way(self) -> None:
        first, second = np.full((6, 10), 178.0), np.full((6, 10), -176.0)
        places = [(0, 0), (4.4, 0)]
        mean = st.stitched([first, second], layout([first, second], places, st.MEAN, 360.0))
        np.testing.assert_allclose(mean[:, 4:10], -179, atol=1e-3)
        np.testing.assert_array_equal(mean[:, :4], 178)
        apart = st.difference(
            [first, second], layout([first, second], places, st.MEAN, 360.0), st.Brightness.as_measured(2)
        )
        np.testing.assert_allclose(apart[:, 4:10], -6, atol=1e-4)
        axes = st.stitched([first % 180, second % 180], layout([first, second], places, st.MEAN, 180.0))
        np.testing.assert_allclose(axes[:, 4:10] % 180, 1, atol=1e-3)

    def test_a_piece_far_away_is_refused(self) -> None:
        image = np.ones((10, 10))
        with self.assertRaisesRegex(st.NotStitched, "too far away"):
            layout([image, image], [(0, 0), (90000, 90000)])

    def test_pieces_lie_by_their_axes_or_side_by_side(self) -> None:
        image = np.arange(200.0).reshape(10, 20)
        first = stack_of(image, "a", x=np.arange(20) * 0.5 + 3, y=np.arange(10) * 0.5)
        second = stack_of(
            image, "b", x=10000 + np.arange(20) * 500.0, y=np.arange(10)[::-1] * 500.0, units=("nm", "nm")
        )
        pieces = st.pieces_of([first, second], [0, 0], "ab")
        self.assertTrue(pieces.by_axes)
        self.assertEqual(pieces.places, ((0, 0), (14, 0)))
        np.testing.assert_array_equal(pieces.images[1], image[::-1])
        beside = st.pieces_of([first, first], [0, 0], "ab")
        self.assertFalse(beside.by_axes)
        self.assertGreaterEqual(beside.places[1][0], 20)

    def test_pieces_that_do_not_fit_are_refused(self) -> None:
        plain = stack_of(np.ones((4, 4)))
        for other, why in (
            (stack_of(np.ones((4, 4)), x=np.arange(4) * 2.0, y=np.arange(4) * 2.0), "different sizes"),
            (stack_of(np.ones((4, 4)), units=("eV", "eV")), "not of one kind"),
            (stack_of(np.ones((4, 4)), units=("", "")), "no unit"),
            (stack_of(np.ones((4, 4)), value_units="deg"), "angles"),
            (stack_of(np.ones((4, 4)), x=[0, 1, 2, 7]), "different sizes along"),
        ):
            with self.assertRaisesRegex(st.NotStitched, why):
                st.pieces_of([plain, other], [0, 0], ["a", "b"])
        bare = [stack_of(np.ones((4, 4)), x=np.arange(4) * size, units=("", "")) for size in (1.0, 2.0)]
        self.assertEqual(st.pieces_of(bare, [0, 0], "ab").pixel, (1, 1))

    def test_the_dataset_keeps_the_scale_the_unit_and_every_layer(self) -> None:
        stacks = [
            stack_of(
                np.random.default_rng(k).uniform(1, 2, (3, 10, 20)), "Co", x=np.arange(20) * 0.5 + 7,
                y=np.arange(10) * 0.5,
            )
            for k in range(2)
        ]
        made = st.map_of(stacks, None, [(0, 0), (15, -2)], "ab", factors=[1, 2], blend=st.SHARP, order=0)
        self.assertEqual(made.data.shape, (3, 12, 35))
        np.testing.assert_allclose(made.x_coords[[0, -1]], (7, 24))
        np.testing.assert_allclose(made.y_coords[[0, -1]], (-1, 4.5))
        self.assertEqual(made.axis_units("x"), "µm")
        np.testing.assert_allclose(made.data[2, :10, 25:], 2 * stacks[1].data[2, :, 10:], rtol=1e-7)
        with self.assertRaisesRegex(st.NotStitched, "equally many layers"):
            st.map_of([stacks[0], stack_of(np.ones((10, 20)))], None, [(0, 0), (1, 1)], "ab")

    def test_layers_of_one_energy_come_together(self) -> None:
        # By number, the 700 eV layer had the 702 eV image of a stack scanned downwards.
        up, down = (scanned(np.ones((3, 6, 8)) * np.array(e)[:, None, None], e) for e in ([700, 701, 702], [702, 701, 700]))
        for stacks, energies in (([up, down], [700, 701, 702]), ([down, up, down], [702, 701, 700])):
            made = st.map_of(stacks, None, [(8 * k, 0) for k in range(len(stacks))], "abc")
            np.testing.assert_array_equal(made.z_coords, energies)
            for k in range(len(stacks)):
                np.testing.assert_allclose(made.data[:, 2, 8 * k + 4], energies)
        # An energy measured twice tells the direction all the same.
        twice = [scanned(np.ones((4, 6, 8)) * np.array(e)[:, None, None], e) for e in ([700, 701, 701, 702], [702, 701, 701, 700])]
        np.testing.assert_allclose(st.map_of(twice, None, [(0, 0), (8, 0)], "ab").data[:, 2, 12], [700, 701, 701, 702])
        # Layers that only have numbers do not tell: in their order.
        for stack in (up, down):
            stack.data_array.coords["z"].attrs["units"] = ""
        np.testing.assert_allclose(st.map_of([up, down], None, [(0, 0), (8, 0)], "ab").data[:, 2, 12], [702, 701, 700])


class WindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stitch_images",)

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.images, cls.true, cls.gains = mosaic(3, 1, 0.3, seed=2)

    def opened(self, images=None, **given):
        self.ids = [
            self.window.add_stack_to_experiment(stack_of(image, f"region_{number + 1}", **given))
            for number, image in enumerate(self.images if images is None else images)
        ]
        self.window.workspace.select_datasets(self.ids)
        self.window.stitch_images()
        window = self.window.stitch_images_windows[-1]
        window.settle()
        return window

    def steps(self, item) -> dict:
        return item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]

    def newest(self, count: int = 1) -> list:
        return self.window.experiment.items()[-count:]

    def test_place_all_and_save(self) -> None:
        window = self.opened()
        self.assertIn("do not overlap yet", window.lbl_agree.text())
        window.place_all()
        self.assertLess(off(window.places, self.true, range(3)), 0.5)
        self.assertIn("✓ 2 overlaps agree", window.lbl_agree.text())
        made = np.array([float(window.table.item(row, 3).text()) for row in range(3)]) * self.gains
        np.testing.assert_allclose(made / made.mean(), 1, atol=0.01)
        window.save()
        item, = self.newest()
        self.assertEqual(item.name, "region_1_map")
        step = self.steps(item)
        self.assertEqual(step["operation"], "stitch_images")
        np.testing.assert_allclose(step["places_xy"], window.places)
        self.assertEqual([one["name"] for one in step["sources"].values()], ["region_1", "region_2", "region_3"])
        self.assertTrue(np.isfinite(item.stack.data).mean() > 0.9)
        # The same pieces again, from the map: they lie as they did.
        window.close()
        self.window.workspace.select_datasets([item.item_id])
        self.window.stitch_images()
        again = self.window.stitch_images_windows[-1]
        self.assertEqual([source.item_id for source in again.sources], self.ids)
        np.testing.assert_allclose(again.places, window.places)

    def test_the_history_makes_the_same_map_again(self) -> None:
        window = self.opened(x=np.arange(SIDE) * 0.1 + 5, y=np.arange(SIDE) * 0.1)
        window.place_all()
        window.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)  # the axes count from this one all the same
        window.save()
        item, = self.newest()
        text = written(self.window.experiment, item, Words({"stitch": "Stitch"}, frozenset({"Stitch"}), {})).text
        self.assertIn("Stitch([", text)
        experiment = Experiment()
        for name in ("region_2", "region_3"):
            source = next(one for one in self.window.experiment.items() if one.name == name)
            experiment.add_stack(source.stack, name=name)
        step, out = self.steps(item), StringIO()
        console = WaveConsole(PyAthinaSession(experiment))
        places = [tuple(place) for place in step["places_xy"]]
        with redirect_stdout(out), redirect_stderr(out):
            console.push(
                f"m = Stitch([region_2, region_3], {places}, factors={step['factors']}, offsets={step['offsets']}, "
                f"order={step['interpolation_order']})"
            )
        self.assertEqual(out.getvalue(), "")
        again = next(one for one in experiment.items() if one.name == "m").stack
        np.testing.assert_array_equal(again.data, item.stack.data)
        np.testing.assert_allclose(again.x_coords, item.stack.x_coords)
        self.assertEqual(again.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][0]["places_xy"], step["places_xy"])

    def test_the_console_says_that_it_takes_the_amplitude(self) -> None:
        # As the window does; a map of real values came without a word.
        experiment, out = Experiment(), StringIO()
        for name, value in (("left", 3 + 4j), ("right", 6 + 8j)):
            experiment.add_stack(ImageStack(np.full((1, 6, 6), value), name=name))
        console = WaveConsole(PyAthinaSession(experiment))
        with redirect_stdout(out), redirect_stderr(out):
            console.push("m = Stitch([left, right], [(0, 0), (6, 0)])")
        self.assertEqual(out.getvalue(), "Stitch: complex values: the amplitude.\n")
        made = next(one for one in experiment.items() if one.name == "m").stack.data[0]
        np.testing.assert_allclose(made[:, [0, -1]], np.tile([5.0, 10.0], (6, 1)))

    def in_units(self, units, name: str) -> list[str]:
        """The three pieces on axes that begin at 5, 19 and 33 µm (y: 2, 1.6 and 2.4), each in a unit of its own."""
        ids = []
        for number, (image, unit, x, y) in enumerate(zip(self.images, units, (5, 19, 33), (2, 1.6, 2.4))):
            scale = {"µm": 1, "nm": 1000}[unit]
            ids.append(self.window.add_stack_to_experiment(stack_of(
                image, f"{name}_{number + 1}", units=(unit, unit),
                x=(x + np.arange(SIDE) * 0.1) * scale, y=(y + np.arange(SIDE) * 0.1) * scale,
            )))
        return ids

    def test_the_axes_are_right_when_the_first_piece_has_another_unit_and_is_not_ticked(self) -> None:
        for units, scale in ((("µm", "nm", "nm"), 1000), (("nm", "µm", "nm"), 1), (("µm", "µm", "nm"), 1)):
            with self.subTest(units=units):
                self.window.workspace.select_datasets(self.in_units(units, "Fe"))
                self.window.stitch_images()
                window = self.window.stitch_images_windows[-1]
                window.settle()
                np.testing.assert_allclose(window.places, [(0, 0), (140, -4), (280, 4)], atol=1e-3)
                window.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
                window.save()
                saved = self.newest()[0]
                self.assertEqual(saved.stack.axis_units("x"), units[1])
                np.testing.assert_allclose(saved.stack.x_coords[[0, -1]], np.array([19, 52.9]) * scale)
                np.testing.assert_allclose(saved.stack.y_coords[[0, -1]], np.array([1.6, 22.3]) * scale)
                places = np.array(window.places[1:])
                window.close()
                self.window.workspace.select_datasets([saved.item_id])  # opened again, they lie as they did
                self.window.stitch_images()
                again = self.window.stitch_images_windows[-1]
                np.testing.assert_allclose(again.places, places - places[0], atol=0.01)
                again.close()

    def test_the_map_of_the_other_set_is_on_its_own_axes(self) -> None:
        ids, others = self.in_units(["µm"] * 3, "Fe"), self.in_units(["nm"] * 3, "Co")
        self.window.workspace.select_datasets(ids)
        self.window.stitch_images()
        window = self.window.stitch_images_windows[-1]
        self.window.workspace.select_datasets(others)
        window.choose_other(tuple(type(window.sources[0])(other, 0) for other in others))
        window.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        window.save()
        for saved, scale in zip(self.newest(2), (1, 1000)):
            np.testing.assert_allclose(saved.stack.x_coords[[0, -1]], np.array([19, 52.9]) * scale)
            np.testing.assert_allclose(saved.stack.y_coords[[0, -1]], np.array([1.6, 22.3]) * scale)

    def test_the_first_piece_keeps_its_axes_wherever_it_lies(self) -> None:
        window = self.opened(x=np.arange(SIDE) * 0.1 + 5, y=np.arange(SIDE) * 0.1 + 2)
        other = self.window.add_stack_to_experiment(stack_of(  # the other helicity, with axes of its own
            np.array(self.images) * 1.1, "Co_CR", x=np.arange(SIDE) * 0.1 + 50, y=np.arange(SIDE) * 0.1 + 20
        ))
        window.place_all()
        window.choose_other(tuple(type(window.sources[0])(other, layer) for layer in range(3)))

        def begins(item) -> tuple[float, float]:
            """The axes of the map at the first piece's first pixel."""
            places = np.array(self.steps(item)["places_xy"])
            column, row = (places[0] - np.floor(places.min(axis=0))).astype(int)
            return float(item.stack.x_coords[column]), float(item.stack.y_coords[row])

        def saved() -> list:
            window.save()
            items = self.newest(2)
            np.testing.assert_allclose(begins(items[0]), (5, 2))
            np.testing.assert_allclose(begins(items[1]), (50, 20))
            return items

        as_placed = saved()[0]
        x, y = window.places[0]
        window.move_piece(0, x + 30, y - 7)  # alone
        saved()
        for index in (1, 2):  # and the others with it: the same map again
            x, y = window.places[index]
            window.move_piece(index, x + 30, y - 7)
        moved = saved()[0]
        np.testing.assert_allclose(moved.stack.x_coords, as_placed.stack.x_coords)
        np.testing.assert_allclose(moved.stack.y_coords, as_placed.stack.y_coords)
        # The view of the map has the axes of the saved one; it stays where it is on the screen.
        seen = window.view.viewRect()
        window.set_view("stitched")
        shown = window.map_picture.mapRectToParent(window.map_picture.boundingRect())
        self.assertAlmostEqual(shown.left(), float(moved.stack.x_coords[0]) - 0.05, places=6)
        self.assertAlmostEqual(shown.top(), float(moved.stack.y_coords[0]) - 0.05, places=6)
        self.assertAlmostEqual(window.view.viewRect().left(), seen.left() - 3, places=6)
        window.set_view("pieces")
        self.assertAlmostEqual(window.view.viewRect().left(), seen.left(), places=6)
        # Opened again from the map and saved: the same axes.
        window.close()
        self.window.workspace.select_datasets([moved.item_id])
        self.window.stitch_images()
        window = self.window.stitch_images_windows[-1]
        window.save()
        np.testing.assert_allclose(self.newest()[0].stack.x_coords, moved.stack.x_coords)
        np.testing.assert_allclose(self.newest()[0].stack.y_coords, moved.stack.y_coords)

    def test_moving_by_numbers_keys_and_undo(self) -> None:
        window = self.opened()
        window.select(1)
        before = window.places[1]
        window.graph.setFocus()
        QTest.keyClick(window.graph, Qt.Key.Key_Right)
        QTest.keyClick(window.graph, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(window.places[1], (before[0] + 1, before[1] - 10))
        window.table.item(1, X).setText("141,25")
        self.assertEqual(window.places[1], (141.25, before[1] - 10))
        window.table.item(1, Y).setText("nonsense")
        self.assertEqual(window.table.item(1, Y).text(), f"{before[1] - 10:.2f}")
        window.table.item(2, PIN).setCheckState(Qt.CheckState.Checked)
        window.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual((window.used, window.pinned), ({1, 2}, {2}))
        for _step in range(3):
            window.undo()
        self.assertEqual((window.used, window.pinned), ({0, 1, 2}, set()))
        self.assertEqual(window.places[1], (before[0] + 1, before[1] - 10))
        window.redo()
        self.assertEqual(window.places[1][0], 141.25)
        for _step in range(9):
            window.undo()
        self.assertEqual(window.places[1], before)
        self.assertFalse(window.btn_undo.isEnabled())

    def drag(self, window, start, stop) -> None:
        """The mouse with the left button, between places of the graph."""
        viewport = window.graph.viewport()
        kinds = QEvent.Type
        half = tuple((a + b) / 2 for a, b in zip(start, stop))
        for kind, place, button in (
            (kinds.MouseButtonPress, start, Qt.MouseButton.LeftButton),
            (kinds.MouseMove, half, Qt.MouseButton.NoButton),
            (kinds.MouseMove, stop, Qt.MouseButton.NoButton),
            (kinds.MouseButtonRelease, stop, Qt.MouseButton.LeftButton),
        ):
            at = QPointF(window.graph.mapFromScene(window.view.mapViewToScene(QPointF(*place))))
            held = Qt.MouseButton.NoButton if kind == kinds.MouseButtonRelease else Qt.MouseButton.LeftButton
            everywhere = QPointF(viewport.mapToGlobal(at.toPoint()))
            plain = Qt.KeyboardModifier.NoModifier
            QApplication.sendEvent(viewport, QMouseEvent(kind, at, everywhere, button, held, plain))

    def test_a_piece_is_dragged_and_snaps(self) -> None:
        window = self.opened()
        QApplication.processEvents()
        window.select(0)
        frame = window._frame(1)
        wanted = np.subtract(self.true[1], self.true[0]) + (6, -5)
        by = wanted - window.places[1]
        start = frame.center().x(), frame.center().y()
        self.drag(window, start, (start[0] + by[0], start[1] + by[1]))
        self.assertEqual(window.selected(), 1)
        np.testing.assert_allclose(window.places[1], wanted, atol=3)
        self.assertEqual(window.places[1][0], round(window.places[1][0]))
        window.snap()
        np.testing.assert_allclose(window.places[1], np.subtract(self.true[1], self.true[0]), atol=0.4)
        window.undo()
        window.undo()
        self.assertEqual(window.places[1], (frame.x() + 0.5, frame.y() + 0.5))
        self.assertEqual(window.places[0], (0, 0))
        # In the other views a drag moves the view.
        window.set_view("stitched")
        self.drag(window, start, (start[0] + 20, start[1]))
        self.assertEqual(window.places[1], (frame.x() + 0.5, frame.y() + 0.5))

    def test_a_wrong_place_is_told_in_orange(self) -> None:
        window = self.opened()
        window.place_all()
        x, y = window.places[2]
        window.move_piece(2, x + 3, y)
        window.settle()
        self.assertRegex(window.lbl_agree.text(), r"^2 overlaps agree within 3\.\d px; the worst is piece 3")
        window.move_piece(2, x - 40, y + 25)
        window.settle()
        self.assertIn("Piece 3 hangs on no other piece", window.lbl_agree.text())
        window.select(2)
        window.move_piece(2, x - 90, y + 80)
        window.snap()
        self.assertIn("Piece 3 was not moved", window.lbl_agree.text())
        self.assertEqual(window.places[2], (round(x - 90, 2), round(y + 80, 2)))

    def test_the_views_show_the_map_and_the_difference(self) -> None:
        window = self.opened()
        window.place_all()
        self.assertFalse(window.map_picture.isVisible())
        window.set_view("stitched")
        self.assertTrue(window.map_picture.isVisible())
        self.assertFalse(window._drawn[0].picture.isVisible())
        shown = window.map_picture.image
        window.save()
        self.assertEqual(shown.shape, self.newest()[0].stack.shape2d)
        window.set_view("difference")
        self.assertIn("% of the mean", window.lbl_hint.text())
        self.assertEqual(window.map_picture.image[SIDE // 2, 5], 255)  # one piece: nothing

    def test_the_other_helicity_with_the_same_places(self) -> None:
        window = self.opened()
        brighter = np.array(self.images) * [[[1.1]], [[1.3]], [[0.9]]]
        other = self.window.add_stack_to_experiment(stack_of(brighter, "Co_CR"))
        window.place_all()
        window.choose_other(tuple(type(window.sources[0])(other, layer) for layer in range(3)))
        self.assertIn("ratio of the two stays as measured", window.lbl_note.text())
        window.save()
        first, second = self.newest(2)
        self.assertEqual((first.name, second.name), ("region_1_map", "Co_CR_map"))
        self.assertEqual(self.steps(first)["places_xy"], self.steps(second)["places_xy"])
        self.assertEqual(self.steps(first)["factors"], self.steps(second)["factors"])
        self.assertTrue(self.steps(second)["of_one_stack"])
        alone = 0, slice(60, 140), slice(5, 60)  # of the first piece
        np.testing.assert_allclose(second.stack.data[alone] / first.stack.data[alone], 1.1, rtol=1e-5)
        window.cmb_own.setCurrentIndex(1)
        window._choices_changed()
        self.assertRegex(window.lbl_note.text(), r"differ from those above by up to \d+ %")
        window.save()
        own = np.array(self.steps(self.newest()[0])["factors"]) * (1.1, 1.3, 0.9) * self.gains
        np.testing.assert_allclose(own / own.mean(), 1, atol=0.01)

    def test_steps_in_the_brightness_of_the_other_set_are_told(self) -> None:
        # The beam became weaker between the two sets, by another amount for each piece.
        window = self.opened()
        source = type(window.sources[0])
        sets = {
            by: self.window.add_stack_to_experiment(
                stack_of(np.array(self.images) * np.reshape(by, (3, 1, 1)), "Co_CR")
            )
            for by in ((0.8, 0.8, 0.8), (1.1, 1.0, 0.9))
        }
        window.place_all()
        for by, other in sets.items():
            window.choose_other(tuple(source(other, layer) for layer in range(3)))
            self.assertIn("ratio of the two stays as measured", window.lbl_note.text())
            if len(set(by)) == 1:
                self.assertNotIn("steps", window.lbl_note.text())
        self.assertRegex(window.lbl_note.text(), r"changed by up to 2[123] % .* steps of up to 0\.1[12]? at the")
        window.cmb_own.setCurrentIndex(1)
        window._choices_changed()
        self.assertNotIn("steps", window.lbl_note.text())

    def test_another_set_with_other_pixels_is_refused(self) -> None:
        window = self.opened()
        axis = np.arange(SIDE) * 1.5
        other = self.window.add_stack_to_experiment(stack_of(np.array(self.images), "Co_CR", x=axis, y=axis))
        window.place_all()
        window.choose_other(tuple(type(window.sources[0])(other, layer) for layer in range(3)))
        self.assertIn("pixels of the other set have another size", window.lbl_note.text())
        count = len(self.window.experiment.items())
        window.save()
        self.assertEqual(len(self.window.experiment.items()), count)
        self.assertIn("another size", window.lbl_agree.text())

    def test_pieces_on_each_other_are_never_shown_as_good(self) -> None:
        # Two places of a sample without contrast: only the camera's pattern agrees.
        rng = np.random.default_rng(4)
        camera = 1 + 0.05 * gaussian_filter(rng.standard_normal((SIDE, SIDE)), 1.5) * 5
        window = self.opened([1000 * camera + 5 * rng.standard_normal(camera.shape) for _piece in range(2)])
        window.move_piece(1, 0, 0)
        window.settle()
        self.assertIn("Nearly completely on each other: 1 and 2.", window.lbl_agree.text())
        self.assertNotIn("✓", window.lbl_agree.text())

    def test_a_map_too_large_to_draw_says_so(self) -> None:
        window = self.opened()
        window.set_view("stitched")
        window.move_piece(1, 900000, 0)
        window.settle()
        self.assertIn("too large to draw", window.lbl_hint.text())
        window.undo()
        window.settle()
        self.assertIn("as Save Image makes it", window.lbl_hint.text())

    def test_every_layer_of_stacks(self) -> None:
        window = self.opened([np.stack([image, 2 * image]) for image in self.images])
        self.assertIn("layer 0", window.lbl_note.text())
        window.place_all()
        window.choose_other(None)
        window.save()
        item, = self.newest()
        self.assertEqual(item.stack.n_images, 2)
        np.testing.assert_allclose(item.stack.data[1], 2 * item.stack.data[0], rtol=1e-5)
        self.assertIsNone(self.steps(item)["layers"])

    def test_every_layer_of_a_stack_scanned_the_other_way(self) -> None:
        light = np.array([[1, 1.5], [1.2, 1], [1, 1.3]])  # of each piece at the two energies
        self.ids = []
        for number, (image, by) in enumerate(zip(self.images, light)):
            values, energies = np.stack([by[0] * image, 2 * by[1] * image]), [700, 710]
            if number == 1:
                values, energies = values[::-1], energies[::-1]
            self.ids.append(self.window.add_stack_to_experiment(scanned(values, energies, f"region_{number + 1}")))
        self.window.workspace.select_datasets(self.ids)
        self.window.stitch_images()
        window = self.window.stitch_images_windows[-1]
        window.settle()
        window.place_all()
        window.choose_other(None)
        window.cmb_own.setCurrentIndex(window.cmb_own.findData(True))
        wrong, factors, _offsets, _said = window._other_brightness(window.other_set())
        self.assertEqual(wrong, "")
        seen = factors * light.T
        np.testing.assert_allclose(seen[0] / seen[0, 0], seen[1] / seen[1, 0], rtol=0.02)
        window.save()
        item, = self.newest()
        np.testing.assert_array_equal(item.stack.z_coords, [700, 710])
        ratio = item.stack.data[1] / item.stack.data[0]
        ratio = ratio[np.isfinite(ratio)]
        np.testing.assert_allclose(ratio, np.median(ratio), rtol=0.02)

    def test_the_layers_of_one_stack_are_pieces(self) -> None:
        stack = self.window.add_stack_to_experiment(stack_of(np.array(self.images), "tiles"))
        self.window.workspace.select_datasets([stack])
        self.window.stitch_images()
        window = self.window.stitch_images_windows[-1]
        window.place_all()
        self.assertLess(off(window.places, self.true, range(3)), 0.5)
        window.save()
        step = self.steps(self.newest()[0])
        self.assertEqual((step["layers"], len(step["sources"])), ([0, 1, 2], 1))

    def test_angle_maps_are_taken_as_measured(self) -> None:
        angles = [np.mod(120.0 * np.round(image / image.mean()), 180) for image in self.images]
        window = self.opened(angles, value_units="deg")
        self.assertEqual([window.cmb_way.itemData(n) for n in range(window.cmb_way.count())], [st.MEASURED])
        self.assertEqual([window.cmb_blend.itemData(n) for n in range(window.cmb_blend.count())], [st.SHARP, st.MEAN])
        window.move_piece(1, 140.4, 3)
        window.save()
        item, = self.newest()
        self.assertTrue(np.isin(item.stack.data[np.isfinite(item.stack.data)], np.unique(angles)).all())
        self.assertIsNotNone(angle_period(item.stack))

    def test_xmcd_maps_have_no_factor(self) -> None:
        window = self.opened([image / 5000 - 0.2 for image in self.images])
        self.assertEqual(window.way(), st.MEASURED)
        self.assertLess(window.cmb_way.findData(st.FACTOR), 0)
        self.assertIn("around zero", window.lbl_note.text())
        self.assertTrue(window.table.isColumnHidden(3))

    def test_pieces_that_change_or_go(self) -> None:
        window = self.opened()
        window.place_all()
        places = list(window.places)
        item = self.window.experiment.get(self.ids[1])
        item.stack.data_array.values[:] *= 2
        self.window._refresh_stitching({self.ids[1]})
        window.settle()
        self.assertEqual(window.places, places)
        self.assertAlmostEqual(
            window.bright.factors[0] / window.bright.factors[1], 2 * self.gains[1] / self.gains[0], delta=0.04
        )
        self.window.experiment.remove(self.ids[1])
        self.window._refresh_stitching()
        self.assertIn("no longer there", window.lbl_agree.text())
        self.assertFalse(window.btn_save.isEnabled())

    def test_a_piece_that_went_without_a_word_is_said_when_saving(self) -> None:
        window = self.opened()
        self.window.experiment.remove(self.ids[0])  # and the window was not told
        count = len(self.window.experiment.items())
        window.save()
        self.assertIn("no longer in the experiment", window.lbl_agree.text())
        self.assertEqual(len(self.window.experiment.items()), count)

    def test_cancel_leaves_all_as_it_was(self) -> None:
        window = self.opened()
        places, count = list(window.places), len(self.window.experiment.items())
        with patch.object(self.window, "_layers_with_progress", side_effect=ChunkRunCancelled):
            window.place_all()
            self.assertIn("Nothing was moved", window.lbl_agree.text())
            window.save()
            self.assertIn("Nothing was saved", window.lbl_agree.text())
        self.assertEqual((window.places, len(self.window.experiment.items())), (places, count))

    def test_one_image_is_refused_in_words(self) -> None:
        only = self.window.add_stack_to_experiment(stack_of(self.images[0], "one"))
        self.window.workspace.select_datasets([only])
        with patch("pyathina.app_stitch_images.QMessageBox.information") as told:
            self.window.stitch_images()
        self.assertIn("two or more", told.call_args.args[2])
        self.assertEqual(self.window.stitch_images_windows, [])

    def test_long_names_do_not_widen_the_window(self) -> None:
        window = self.opened()
        width = window.minimumSizeHint().width()
        self.window.experiment.get(self.ids[0]).name = "a_very_long_name_of_a_region_" * 8
        self.window._refresh_stitching()
        window._say("word " * 100)
        self.assertLessEqual(window.minimumSizeHint().width(), width)


if __name__ == "__main__":
    unittest.main()
