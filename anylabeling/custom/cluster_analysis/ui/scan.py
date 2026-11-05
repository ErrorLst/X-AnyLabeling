"""Asynchronous directory scan used by the configuration page preview.

The scan of the source directory runs in one worker thread with a
restarting debounce: only the newest request is kept and the caller
compares the token to drop stale answers.  The worker never decides
which answer is stale.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, List, Optional, Tuple

from PyQt6 import QtCore

__all__ = ["DirectoryScanScheduler", "DirectoryScanWorker"]

SCAN_ERROR_TEMPLATE = "扫描数据目录失败：{}"


class DirectoryScanWorker(QtCore.QThread):
    """Scan one directory with the pure indexing function."""

    scanned = QtCore.pyqtSignal(int, str, object)
    failed = QtCore.pyqtSignal(int, str, str)

    def __init__(self, directory: str, token: int, parent=None) -> None:
        super().__init__(parent)
        self.directory = directory
        self.token = int(token)

    def run(self) -> None:
        """Enumerate the directory; no exception may escape run()."""

        try:
            from .. import config as config_module
            from ..indexing import scan_dataset

            options = config_module.DatasetOptions(
                dataset_dir=self.directory
            )
            index = scan_dataset(self.directory, options)
        except Exception as error:  # noqa: BLE001 - report through signal
            self.failed.emit(
                self.token,
                self.directory,
                SCAN_ERROR_TEMPLATE.format(error),
            )
            return
        self.scanned.emit(self.token, self.directory, index)


class DirectoryScanScheduler(QtCore.QObject):
    """Debounce directory scans behind a single worker thread."""

    scan_ready = QtCore.pyqtSignal(int, str, object)
    scan_failed = QtCore.pyqtSignal(int, str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start_pending)
        self._pending: Optional[Tuple[str, int]] = None
        self._worker: Optional[DirectoryScanWorker] = None
        self._detached: List[DirectoryScanWorker] = []
        self._shutdown = False

    def schedule(
        self, directory: str, token: int, delay_ms: int = 0
    ) -> None:
        """Ask for one scan, debounced by delay_ms."""

        if self._shutdown:
            return
        self._pending = (str(directory), int(token))
        if int(delay_ms) > 0:
            self._timer.start(int(delay_ms))
            return
        self._timer.stop()
        self._start_pending()

    def shutdown(self, timeout_ms: int = 1000) -> None:
        """Stop the timer and the worker; emit nothing afterwards."""

        if self._shutdown:
            return
        self._shutdown = True
        self._timer.stop()
        self._pending = None
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        worker.quit()
        if worker.wait(int(timeout_ms)):
            return
        self._detached.append(worker)
        worker.finished.connect(
            lambda worker=worker: self._forget_detached(worker)
        )

    def _forget_detached(self, worker: DirectoryScanWorker) -> None:
        if worker in self._detached:
            self._detached.remove(worker)

    def _start_pending(self) -> None:
        if self._shutdown or self._worker is not None:
            return
        request = self._pending
        self._pending = None
        if request is None:
            return
        directory, token = request
        if not directory or not osp.isdir(directory):
            self.scan_ready.emit(token, directory, None)
            return
        worker = DirectoryScanWorker(directory, token)
        worker.scanned.connect(self._on_scanned)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start()

    def _on_scanned(self, token: int, directory: str, index: Any) -> None:
        if not self._shutdown:
            self.scan_ready.emit(token, directory, index)

    def _on_failed(self, token: int, directory: str, message: str) -> None:
        if not self._shutdown:
            self.scan_failed.emit(token, directory, message)

    def _on_finished(self) -> None:
        self._worker = None
        if not self._shutdown:
            self._start_pending()
