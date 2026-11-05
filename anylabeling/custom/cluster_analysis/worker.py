"""Qt worker threads of the dataset cluster analysis window.

Two workers:

* :class:`ClusterWorker` runs the complete headless pipeline once;
* :class:`ModelDownloadWorker` downloads one model variant without
  blocking the dialog.

Both never let an exception escape :meth:`run`: a worker that raises
inside its own thread aborts the whole application.
"""

from __future__ import annotations

import traceback
from typing import Any, Optional

from PyQt6 import QtCore

from . import config as config_module
from . import model_store, pipeline, types

__all__ = ["ClusterWorker", "ModelDownloadWorker"]

STAGE_DONE_MESSAGE = "阶段完成"


class ClusterWorker(QtCore.QThread):
    """Run the complete analysis pipeline in a worker thread."""

    progress = QtCore.pyqtSignal(str, int, int, str)
    log = QtCore.pyqtSignal(str)
    warning = QtCore.pyqtSignal(str)
    stage_done = QtCore.pyqtSignal(str, int)
    failed = QtCore.pyqtSignal(str, str)
    cancelled = QtCore.pyqtSignal()
    result_ready = QtCore.pyqtSignal(object)

    def __init__(
        self,
        config: config_module.ClusterConfig,
        embedder_factory: Optional[Any] = None,
        parent: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.embedder_factory = embedder_factory
        self._token = types.CancelToken()
        self._last_stage = ""
        self._last_total = 0

    def cancel(self) -> None:
        """Request a cooperative cancellation."""

        self._token.set()

    def run(self) -> None:
        """Execute the pipeline; never let an exception escape."""

        try:
            result = pipeline.run_analysis(
                self.config,
                embedder_factory=self.embedder_factory,
                progress=self._report,
                cancel=self._token,
            )
        except types.AnalysisCancelled:
            self.cancelled.emit()
            return
        except types.ClusterError as error:
            self.failed.emit("聚类分析失败", str(error))
            return
        except Exception as error:  # noqa: BLE001 - report, never crash
            detail = traceback.format_exc()
            self.failed.emit(
                "聚类分析失败", "{}\n{}".format(error, detail)
            )
            return
        self._close_stage(self._last_total)
        self.result_ready.emit(result)

    def _report(self, stage: str, done: int, total: int, message: str) -> None:
        """Forward one pipeline progress update as a Qt signal."""

        if stage != self._last_stage:
            self._close_stage(self._last_total)
            self._last_stage = stage
            self._last_total = int(total)
        else:
            self._last_total = int(total)
        self.progress.emit(stage, int(done), int(total), message or "")

    def _close_stage(self, count: int) -> None:
        """Announce that the previous stage is finished."""

        if self._last_stage:
            self.stage_done.emit(self._last_stage, int(count))


class ModelDownloadWorker(QtCore.QThread):
    """Download one model variant in a worker thread."""

    progress = QtCore.pyqtSignal(str, int, int, str)
    download_finished = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str, str)
    cancelled = QtCore.pyqtSignal()

    def __init__(
        self,
        variant: config_module.ModelVariant,
        override_path: str = "",
        mirror: str = "",
        parent: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.variant = variant
        self.override_path = override_path
        self.mirror = mirror
        self._token = types.CancelToken()

    def cancel(self) -> None:
        """Request a cooperative cancellation."""

        self._token.set()

    def run(self) -> None:
        """Download the model; never let an exception escape."""

        try:
            path = model_store.ensure_model(
                self.variant,
                override_path=self.override_path,
                mirror=self.mirror,
                progress=self._report,
                cancel=self._token,
            )
        except types.DownloadCancelled:
            self.cancelled.emit()
            return
        except Exception as error:  # noqa: BLE001 - report, never crash
            self.failed.emit(
                "模型下载失败",
                "{}\n{}".format(error, traceback.format_exc()),
            )
            return
        self.download_finished.emit(str(path))

    def _report(self, stage: str, done: int, total: int, message: str) -> None:
        self.progress.emit(stage, int(done), int(total), message or "")
