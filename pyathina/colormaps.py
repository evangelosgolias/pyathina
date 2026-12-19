"""Colormaps used by athina that pyqtgraph does not ship, and matplotlib's
colormaps in pyqtgraph's colormap menu.

``twilight_shifted`` is sampled from matplotlib, so it needs no matplotlib:
linear interpolation between the stored nodes reproduces the original
510-entry table to within 2/255 per channel.

pyqtgraph's colormap menu (right-click on an image's colour bar) lists
matplotlib's colormaps when matplotlib is installed, and reads them through
``matplotlib.pyplot``, whose first import builds matplotlib's font cache:
11 s the first time, which the menu did when the first image window opened.
:func:`read_matplotlib_maps_without_pyplot` gives pyqtgraph readers that
take the same maps, under the same names, from ``matplotlib.colormaps``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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


def gradient_colormap(gradient) -> pg.ColorMap:
    """The colour map of a histogram's gradient. pyqtgraph gives none for a
    gradient switched to HSV (its right-click menu): then the colours it
    draws, as a table."""
    try:
        return gradient.colorMap()
    except NotImplementedError:
        table = np.asarray(gradient.getLookupTable(256, alpha=False), dtype=np.uint8)
        return pg.ColorMap(np.linspace(0.0, 1.0, len(table)), table)


def twilight_shifted() -> pg.ColorMap:
    """Return matplotlib's cyclic ``twilight_shifted`` colormap."""
    colors = np.asarray(_TWILIGHT_SHIFTED_RGB, dtype=np.ubyte)
    positions = np.linspace(0.0, 1.0, len(colors))
    return pg.ColorMap(positions, colors, name="twilight_shifted")


# ---------------------------------------------------- matplotlib's colormaps
# pyqtgraph's own readers, which the ones below replace (kept to compare).
PYQTGRAPH_READERS: dict[str, Callable] = {}


def matplotlib_map_names() -> list[str]:
    """The names of matplotlib's colormaps, as ``pyplot.colormaps()`` gives
    them (an empty list without matplotlib)."""
    try:
        import matplotlib
    except ModuleNotFoundError:
        return []
    return list(matplotlib.colormaps)


def colormap_from_matplotlib(name: str) -> pg.ColorMap | None:
    """matplotlib's colormap ``name`` as a pyqtgraph ColorMap, made as
    ``pyqtgraph.colormap.getFromMatplotlib`` makes it (pyqtgraph 0.14), from
    ``matplotlib.colormaps``. None without matplotlib; ValueError for a name
    matplotlib does not have, as ``pyplot.get_cmap`` gives."""
    try:
        import matplotlib
    except ModuleNotFoundError:
        return None
    if name not in matplotlib.colormaps:
        raise ValueError(f"{name!r} is not a matplotlib colormap.")
    col_map = matplotlib.colormaps[name]
    cmap = None
    if hasattr(col_map, "_segmentdata"):  # LinearSegmentedColormap
        data = col_map._segmentdata
        if "red" in data and isinstance(data["red"], (Sequence, np.ndarray)):
            positions = set()  # every channel's handle positions
            for key in ("red", "green", "blue"):
                for entry in data[key]:
                    positions.add(entry[0])
            col_data = np.zeros((len(positions), 4))
            col_data[:, -1] = sorted(positions)
            for index, key in enumerate(("red", "green", "blue")):
                handles = np.zeros(len(data[key]))
                values = np.zeros(len(data[key]))
                for index2, entry in enumerate(data[key]):
                    handles[index2] = entry[0]
                    values[index2] = entry[1]
                col_data[:, index] = np.interp(col_data[:, 3], handles, values)
            cmap = pg.ColorMap(pos=col_data[:, -1], color=255 * col_data[:, :3] + 0.5)
        elif "red" in data and isinstance(data["red"], Callable):
            # Defined by functions of the position (gnuplot and the like).
            col_data = np.zeros((64, 4))
            col_data[:, -1] = np.linspace(0.0, 1.0, 64)
            for index, key in enumerate(("red", "green", "blue")):
                col_data[:, index] = np.clip(data[key](col_data[:, -1]), 0, 1)
            cmap = pg.ColorMap(pos=col_data[:, -1], color=255 * col_data[:, :3] + 0.5)
    elif hasattr(col_map, "colors"):  # ListedColormap
        col_data = np.array(col_map.colors)
        cmap = pg.ColorMap(
            name=name,
            pos=np.linspace(0.0, 1.0, col_data.shape[0]),
            color=255 * col_data[:, :3] + 0.5,
        )
    if cmap is not None:
        cmap.name = name
        pg.colormap._mapCache[name] = cmap
    return cmap


def read_matplotlib_maps_without_pyplot() -> None:
    """Make pyqtgraph read matplotlib's colormaps with
    :func:`matplotlib_map_names` and :func:`colormap_from_matplotlib`
    (once; the other sources stay pyqtgraph's own)."""
    module = pg.colormap
    if getattr(module.listMaps, "_reads_matplotlib_directly", False):
        return
    pyqtgraph_list_maps = module.listMaps
    PYQTGRAPH_READERS.update(listMaps=pyqtgraph_list_maps, getFromMatplotlib=module.getFromMatplotlib)

    def listMaps(source=None):  # noqa: N802 (pyqtgraph's name)
        if isinstance(source, str) and source.lower() == "matplotlib":
            return matplotlib_map_names()
        return pyqtgraph_list_maps(source)

    listMaps.__doc__ = pyqtgraph_list_maps.__doc__
    listMaps._reads_matplotlib_directly = True
    module.listMaps = listMaps
    module.getFromMatplotlib = colormap_from_matplotlib
