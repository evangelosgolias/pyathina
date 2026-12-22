"""Two spellings of one unit do not keep images from being joined."""

from __future__ import annotations

import unittest

import numpy as np

from pyathina.chunks import combine_stacks
from pyathina.experiment import Experiment
from pyathina.formatting import same_unit
from pyathina.image_operations import insert_stack_data
from pyathina.measurement_marks import mark_units
from pyathina.models import ImageStack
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
