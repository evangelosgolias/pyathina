"""athina's icon, the owl, on its windows and, when athina is started with
the ``pyathina`` command, in the Dock (Mac) or the taskbar (Windows,
Linux), where Python's own icon showed before.

The PNGs here are the sizes of the art in ``standalone/icons`` (its master
``athina.svg``), which the standalone apps' installers use.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QSize
from PyQt6.QtGui import QIcon

ICON_DIR = Path(__file__).resolve().parent
SIZES = (16, 32, 48, 64, 128, 256, 512)


def icon_path(size: int) -> Path:
    return ICON_DIR / f"athina-{int(size)}.png"


def application_icon() -> QIcon:
    """The owl at every size there is (null when none can be read)."""
    icon = QIcon()
    for size in SIZES:
        path = icon_path(size)
        if path.is_file():
            icon.addFile(str(path), QSize(size, size))
    return icon


def install(app) -> bool:
    """Give athina's windows the owl; True when set.

    Not in the Mac app: there the Dock shows the app's own icon, which
    macOS draws in its own way, and setting one would replace it once
    athina has started."""
    from pyathina import updates

    if sys.platform == "darwin" and updates.is_standalone():
        return False
    icon = application_icon()
    if icon.isNull():
        return False
    app.setWindowIcon(icon)
    return True
