"""Two spellings of one unit do not keep images from being joined."""

from __future__ import annotations

import unittest

import numpy as np

from pyathina.chunks import combine_stacks
from pyathina.experiment import Experiment
from pyathina.formatting import same_unit, unlike_units
from pyathina.image_operations import insert_stack_data, keep_shared_layer_values
from pyathina.measurement_marks import mark_units
from pyathina.models import ImageStack, scanned_oppositely
from pyathina.slice_profiles import line_plane, path_plane

ONE_UNIT = (("µm", "μm"), ("µm", "um"), ("px", ""), ("pixel", "px"), ("nm", "nm"), ("deg", "°"), ("eV", "EV"), ("KEV", "keV"))
OTHERS = (("µm", "nm"), ("µm", ""), ("px", "µm"), ("eV", "keV"), ("furlong", "mile"), ("meV", "MeV"))


def image(units: str) -> ImageStack:
    return ImageStack(np.ones((2, 4, 5)), name="a").with_linear_axis_ranges(
        x_range=(0.0, 4.0), y_range=(0.0, 3.0), axis_units={"x": units, "y": units}
    )


class SameUnitTests(unittest.TestCase):
    def test_words(self) -> None:
        for one, other in ONE_UNIT:
            self.assertTrue(same_unit(one, other) and same_unit(other, one), (one, other))
        for one, other in OTHERS:
            self.assertFalse(same_unit(one, other) or same_unit(other, one), (one, other))

    def test_units_of_signals(self) -> None:
        for units in ([], ["nA"], ["nA", "nA"], ["nA", ""], ["index", "nA"], ["nA", "a.u."], ["arb. units", "counts"],
                      ["a. u.", "arbitrary units"], ["µm", "um"], ["nA", "", "nA"]):
            self.assertEqual(unlike_units(units), [], units)
        self.assertEqual(unlike_units(["pA", "nA", "", "a.u.", "pA"]), ["pA", "nA"])

    def test_a_scan_the_other_way_in_another_spelling(self) -> None:
        angles = np.linspace(0.0, 90.0, 10)
        for one, other, turned in (("deg", "°", True), ("mT", "mT", True), ("mT", "T", False), ("px", "", False), ("", "", False)):
            self.assertEqual(scanned_oppositely(angles, one, angles[::-1], other), turned, (one, other))

    def test_recorded_values_shared_by_chunks(self) -> None:
        # 1500 keV and 1500 eV were one photon energy, 1.5 keV and 1500 eV were two.
        def kept(first, second) -> bool:
            attrs = {"Photon Energy": dict(zip(("value", "units"), first))}
            keep_shared_layer_values(attrs, [{"Photon Energy": dict(zip(("value", "units"), second))}], 2)
            self.assertIn(attrs, ({}, {"Photon Energy": dict(zip(("value", "units"), first))}))
            return bool(attrs)

        for first, second, shared in (
            ((1.5, "keV"), (1.5, "keV"), True),
            ((1.5, "keV"), (1.6, "keV"), False),
            ((1.5, "keV"), (1.5, "eV"), False),
            ((0.7085, "keV"), (708.5, "eV"), True),
            (([0.7, 0.71], "keV"), ([700.0, 710.0], "eV"), True),
            (([0.7, 0.71], "keV"), ([700.0, 711.0], "eV"), False),
            (([0.7, 0.71], "keV"), ([0.7, 0.71], "eV"), False),
            (([0.7, None], "keV"), ([700.0, None], "eV"), True),
            (([0.7, 0.71], "keV"), (700.0, "eV"), False),
            (([700.0, 710.0], ["eV", "eV"]), ([700.0, 710.0], ["eV", "eV"]), True),
            ((1500.0, "eV"), (1500.0, ""), True),  # one without a unit, by its number
            ((1500.0, "eV"), (1500.0, None), True),
            ((20.0, "mT"), (20.0, "T"), False),
            ((20.0, "mT"), (0.02, "T"), False),
            ((3.0, "µm"), (3.0, "um"), True),
            (("open", "eV"), ("open", "keV"), False),
        ):
            with self.subTest(first=first, second=second):
                self.assertEqual(kept(first, second), shared)
                self.assertEqual(kept(second, first), shared)

    def test_joining_images(self) -> None:
        def make(first, second):
            experiment = Experiment()
            items = [experiment.add_stack(stack, name=name) for name, stack in (("a", first), ("b", second))]
            experiment.stack_items([item.item_id for item in items])

        def insert(first, second):
            insert_stack_data(first, [second], index=2, stacked_images=list("aabb"), stacked_sources=[{}] * 4)

        for join in (lambda a, b: combine_stacks([a, b], name="c"), insert, make):
            for one, other in ONE_UNIT:
                join(image(one), image(other))
            for one, other in OTHERS:
                with self.assertRaises(ValueError, msg=(one, other)):
                    join(image(one), image(other))

    def test_distances_on_one_image(self) -> None:
        # x in µm from the file, y typed as μm: a slanted line was in pixels.
        image = ImageStack(np.ones((2, 7, 9)), name="a").with_linear_axis_ranges(
            x_range=(0.0, 4.0), y_range=(0.0, 3.0), axis_units={"x": "µm", "y": "μm"}
        )
        ends = (0.0, 0.0), (4.0, 3.0)
        self.assertFalse(image.line_in_pixels(*ends))
        self.assertEqual((image.distance_units(), image.distance_units(*ends)), ("µm", "µm"))
        for plane in (line_plane(image, "z", "x", "y", *ends), path_plane(image, "z", "x", "y", [ends[0], (2.0, 1.5), ends[1]], 1)):
            self.assertEqual((round(float(plane[1][-1]), 9), plane[3]["units"]), (5.0, "µm"))
        for units, one in ((("µm", "μm"), "µm"), (("", "px"), "px"), (("px", ""), "px"), (("", ""), ""), (("µm", "eV"), "")):
            self.assertEqual(mark_units(*units), one)


if __name__ == "__main__":
    unittest.main()
