"""The Import window's file list: the kinds of file it shows, and icons and
types from names alone, so listing a folder of a cloud drive downloads
nothing.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QFileInfo, Qt
from PyQt6.QtGui import QAbstractFileIconProvider, QFileSystemModel
from PyQt6.QtWidgets import QFileIconProvider

from pyathina.experiment import format_size


# Import window "Kind" column, by file extension.
IMPORT_FILE_KINDS = {
    ".dat": "Elmitec DAT",
    ".npy": "NumPy array",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".h5": "HDF5",
    ".hdf5": "HDF5",
    ".hdf": "HDF5",
    ".ptyr": "Ptychography (ptyr)",
    ".h5xp": "Igor experiment",
    ".pxp": "Igor experiment",
    ".ibw": "Igor wave",
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".gif": "GIF",
}


class NameOnlyIconProvider(QFileIconProvider):
    """Icons and types from names alone, for the Import list.

    Qt's own provider reads the start of a file whose name it does not
    know, such as ``.dat``, to guess its type. For a file a cloud drive
    keeps online only, that read downloads the whole file, so merely
    listing a folder downloaded it all. Qt calls this from its file-info
    thread, so the icons are made beforehand, in the GUI thread.
    """

    def __init__(self) -> None:
        super().__init__()
        self._folder_icon = super().icon(QAbstractFileIconProvider.IconType.Folder)
        self._file_icon = super().icon(QAbstractFileIconProvider.IconType.File)

    def icon(self, target):
        if isinstance(target, QFileInfo):
            return self._folder_icon if target.isDir() else self._file_icon
        return super().icon(target)

    def type(self, info: QFileInfo) -> str:
        if info.isDir():
            return "Folder"
        suffix = info.suffix()
        kind = IMPORT_FILE_KINDS.get("." + suffix.casefold())
        if kind:
            return kind
        return f"{suffix.upper()} file" if suffix else "File"


_IMPORT_ICON_PROVIDER: NameOnlyIconProvider | None = None


def import_icon_provider() -> NameOnlyIconProvider:
    """The one icon provider of every Import list, kept while athina runs.

    QFileSystemModel does not own its provider, and a model can outlive its
    Python side: deleteLater() gives a window to C++, and when the deletion
    has not happened yet (no event loop ran) the window's Python objects can
    be collected while the window and its model live on, still watching
    their folder. A provider kept by the model's Python side was deleted
    with it, and the next change in the folder made Qt call it (a crash)."""
    global _IMPORT_ICON_PROVIDER
    if _IMPORT_ICON_PROVIDER is None:
        _IMPORT_ICON_PROVIDER = NameOnlyIconProvider()
    return _IMPORT_ICON_PROVIDER


class ImportFileModel(QFileSystemModel):
    """The Import window's file list: readable kinds and the same decimal
    sizes as the Data Browser. Icons and types come from file names only
    (:class:`NameOnlyIconProvider`): listing never reads a file."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setIconProvider(import_icon_provider())

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            column = index.column()
            if column == 1:
                return "" if self.isDir(index) else format_size(self.size(index))
            if column == 2:
                if self.isDir(index):
                    return "Folder"
                suffix = Path(self.fileName(index)).suffix.casefold()
                if suffix in IMPORT_FILE_KINDS:
                    return IMPORT_FILE_KINDS[suffix]
        return super().data(index, role)
