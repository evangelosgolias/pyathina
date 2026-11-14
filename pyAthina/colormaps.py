"""Colormaps used by pyAthina that pyqtgraph does not ship.

Tables are sampled from matplotlib so pyAthina does not depend on it at run
time; linear interpolation between the stored nodes reproduces the original
510-entry tables to within 2/255 per channel.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

# matplotlib "twilight_shifted": cyclic, dark at both ends and light in the
# middle, suited to angles. 65 evenly spaced nodes.
_TWILIGHT_SHIFTED_RGB = (
    (48, 20, 55), (51, 17, 61), (56, 17, 69), (62, 17, 80),
    (69, 19, 92), (76, 22, 105), (81, 27, 119), (86, 34, 132),
    (89, 42, 143), (92, 52, 153), (93, 61, 161), (94, 71, 167),
    (94, 81, 173), (95, 90, 177), (95, 100, 181), (96, 109, 184),
    (98, 118, 186), (100, 126, 188), (104, 135, 190), (108, 143, 191),
    (114, 151, 193), (121, 159, 194), (129, 166, 195), (138, 174, 197),
    (149, 181, 199), (160, 188, 201), (172, 194, 204), (184, 201, 208),
    (196, 206, 212), (206, 211, 217), (215, 215, 221), (222, 217, 225),
    (226, 217, 226), (225, 216, 221), (223, 212, 214), (220, 206, 203),
    (216, 199, 190), (213, 191, 177), (209, 182, 163), (207, 173, 150),
    (204, 163, 137), (202, 154, 125), (200, 144, 115), (197, 134, 106),
    (194, 124, 99), (191, 114, 93), (187, 105, 88), (183, 95, 85),
    (178, 86, 82), (172, 77, 81), (166, 69, 80), (160, 61, 80),
    (152, 53, 80), (144, 46, 80), (135, 39, 80), (126, 34, 80),
    (116, 30, 79), (105, 26, 77), (95, 23, 74), (84, 21, 70),
    (74, 19, 66), (65, 18, 61), (58, 17, 58), (52, 18, 56),
    (47, 20, 54),
)


def twilight_shifted() -> pg.ColorMap:
    """Return matplotlib's cyclic ``twilight_shifted`` colormap."""
    colors = np.asarray(_TWILIGHT_SHIFTED_RGB, dtype=np.ubyte)
    positions = np.linspace(0.0, 1.0, len(colors))
    return pg.ColorMap(positions, colors, name="twilight_shifted")
