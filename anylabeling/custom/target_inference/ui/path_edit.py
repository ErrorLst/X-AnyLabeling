"""QLineEdit that accepts a dropped file or directory."""

from __future__ import annotations

import os.path as osp
from typing import Optional

from PyQt6 import QtCore, QtWidgets

__all__ = ["PathDropLineEdit"]


class PathDropLineEdit(QtWidgets.QLineEdit):
    """Accept one local path dragged from the file manager.

    kind is "file" or "dir"; a dropped path of the wrong kind is ignored.
    The chosen path is written into the edit and emitted as pathDropped
    so the window can reload dependent state (class list, output name).
    """

    pathDropped = QtCore.pyqtSignal(str)

    def __init__(
        self,
        kind: str = "file",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.kind = str(kind)
        self.setAcceptDrops(True)

    def _accepts(self, path: str) -> bool:
        if not path:
            return False
        if self.kind == "dir":
            return osp.isdir(path)
        if self.kind == "file":
            return osp.isfile(path)
        return osp.exists(path)

    def _path_from_mime(self, mime) -> str:
        if mime is None or not mime.hasUrls():
            return ""
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = osp.normpath(url.toLocalFile())
            if self._accepts(path):
                return path
        return ""

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._path_from_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._path_from_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def dropEvent(self, event) -> None:  # noqa: N802
        path = self._path_from_mime(event.mimeData())
        if not path:
            event.ignore()
            return
        self.setText(path)
        self.pathDropped.emit(path)
        event.acceptProposedAction()