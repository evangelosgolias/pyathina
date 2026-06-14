from __future__ import annotations

import pyqtgraph as pg


def configure_plot_theme() -> None:
    pg.setConfigOptions(
        background="w",
        foreground="k",
        imageAxisOrder="row-major",
    )
