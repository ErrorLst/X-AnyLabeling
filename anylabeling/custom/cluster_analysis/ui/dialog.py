"""Dataset cluster analysis main window.

A non modal, standalone window reachable from the Tool menu.  It owns the
three pages (configuration / progress / results), the worker threads and
the wiring to the main labeling window.  The window never touches the
file list, the annotations or the business state of the labeling
session: the dataset is read only and the only files it writes are the
model cache, the feature cache and the report directory the user picks.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import (
    bridge,
    config as config_module,
    model_store,
    pipeline,
    split_export,
    zip_export,
)
from .. import settings as settings_module
from .. import types
from ..feature_store import FeatureStore
from ..report import export_result
from ..worker import ClusterWorker, ModelDownloadWorker
from . import progress_page, scan
from .config_page import ConfigPage, dataset_directory_from_mime
from .results_page import ResultsPage
from .split_dialog import SplitDialog

__all__ = [
    "ClusterAnalysisDialog",
    "EXPORT_GUARD_STATUS",
    "WINDOW_TITLE",
]

WINDOW_TITLE = "聚类分析（DINOv2 数据体检）"
WINDOW_SIZE = (1200, 800)
MINIMUM_SIZE = (900, 620)

#: Workers that outlived their window while still running.  The set is
#: the only owner of those threads: Qt destroys a thread created with a
#: parent together with the parent, and destroying a live one aborts the
#: process, so a worker that outlived its window is kept here until its
#: finished signal releases it.
_ORPHAN_WORKERS: set = set()

SCAN_DEBOUNCE_MS = 400

STATUS_READY = "就绪"
STATUS_RUNNING = "分析中…"
STATUS_CANCELLING = "正在取消…"
STATUS_CANCELLED = "已取消，未保存任何结果"
STATUS_EXPORTING = "正在导出报告…"
STATUS_ANALYZING = "正在重新分析（不重跑模型）…"
STATUS_EXPORTING_ZIP = "正在导出数据…"
STATUS_ZIP_DONE = (
    "已导出数据：有效 {} 张图片 + {} 个 json；"
    "已删除 {} 张图片 + {} 个 json → {}"
)
STATUS_ZIP_EMPTY = "没有可导出的数据（数据集为空或扫描记录缺失）"
STATUS_ZIP_INSIDE = "zip 文件不能保存在数据目录内部：{}"
STATUS_ZIP_NO_RESULT = "没有可导出的结果"
STATUS_ZIP_PATH = "请选择 zip 保存位置"
STATUS_ZIP_CANCELLED = "已取消导出；{}"
STATUS_ZIP_FAILED = "导出失败：{}；{}"
STATUS_PART_IN_TRASH = "半成品已移入临时回收站：{}"
STATUS_PART_KEPT = "半成品保留在：{}"
EXPORT_GUARD_STATUS = "正在导出数据，请等导出结束后再关闭窗口"
STATUS_SPLIT_EXPORTING = "正在拆分并打包 YOLO 数据集…"
STATUS_SPLIT_DONE = (
    "已导出 YOLO 数据集：训练 {} 张 / 验证 {} 张"
    "（验证 {:.1%}），类别 {} 个 → {}"
)
STATUS_SPLIT_REFUSED = "拆分被拒绝：{}"
STATUS_SPLIT_EMPTY = "没有可拆分的图片（已标记删除的图片不参与）"
STATUS_SPLIT_CANCELLED = "已取消拆分导出；{}"
STATUS_SPLIT_FAILED = "拆分导出失败：{}；{}"

STATUS_DATASET_LOADED = "已载入数据目录：{}"
STATUS_DROP_BUSY = "分析进行中，完成后可拖入新的数据目录"

MODEL_STATUS_READY = "已就绪（{}）"
MODEL_STATUS_LOCAL = "本地模型文件：{}"
MODEL_STATUS_MISSING = "未下载（约 {:.1f} MB）"
MODEL_STATUS_DOWNLOADING = "下载中…"


def _format_seconds(seconds: float) -> str:
    """Return a short mm:ss / h:mm:ss duration text."""

    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return "{}:{:02d}:{:02d}".format(hours, minutes, secs)
    return "{:02d}:{:02d}".format(minutes, secs)


class ClusterAnalysisDialog(QtWidgets.QDialog):
    """Non modal window of the dataset cluster analysis."""

    def __init__(
        self,
        parent: Optional[Any] = None,
        embedder_factory: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr(WINDOW_TITLE))
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowFlags(
            self.windowFlags()
            | QtCore.Qt.WindowType.WindowMinimizeButtonHint
            | QtCore.Qt.WindowType.WindowMaximizeButtonHint
            | QtCore.Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(*MINIMUM_SIZE)
        self.resize(*WINDOW_SIZE)
        self.setAcceptDrops(True)

        self._parent_widget = parent
        self._embedder_factory = embedder_factory
        self._settings = settings_module.ClusterSettings()
        self._worker: Optional[ClusterWorker] = None
        self._download_worker: Optional[ModelDownloadWorker] = None
        self._scan_scheduler = scan.DirectoryScanScheduler(self)
        self._scan_token = 0
        self._result: Optional[types.ClusterResult] = None
        self._exporting = False
        self.last_export_path = ""
        self.last_split_path = ""
        self._stage_started = time.perf_counter()
        self._stage_name = ""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 8)
        layout.setSpacing(8)
        self.stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self.stack, 1)

        self._config_page = ConfigPage(
            settings=self._settings,
            current_dir_provider=self._current_directory,
            parent=self,
        )
        self._progress_page = progress_page.ProgressPage(self)
        self._results_page = ResultsPage(self)
        self.stack.addWidget(self._config_page)
        self.stack.addWidget(self._progress_page)
        self.stack.addWidget(self._results_page)

        self.status_label = QtWidgets.QLabel("", self)
        layout.addWidget(self.status_label)

        self._config_page.start_requested.connect(self.start_run)
        self._config_page.scan_requested.connect(self._on_scan_requested)
        self._config_page.cache_clear_requested.connect(
            self._on_cache_clear_requested
        )
        self._config_page.model_download_requested.connect(
            self._start_model_download
        )
        self._config_page.close_requested.connect(self.close)
        self._progress_page.cancel_requested.connect(self.cancel_run)
        self._results_page.back_requested.connect(self.show_config)
        self._results_page.export_requested.connect(self._on_export_requested)
        self._results_page.export_zip_requested.connect(
            self._on_export_zip_requested
        )
        self._results_page.split_export_requested.connect(
            self._on_split_export_requested
        )
        self._results_page.reanalyze_requested.connect(self._on_reanalyze)
        self._results_page.open_in_main_requested.connect(
            self._open_in_main_window
        )
        self._scan_scheduler.scan_ready.connect(self._on_scan_ready)
        self._scan_scheduler.scan_failed.connect(self._on_scan_failed)

        self.stack.setCurrentWidget(self._config_page)
        self.show_status(STATUS_READY)
        self._refresh_model_status()
        self._refresh_cache_info()

    # ------------------------------------------------------------ pages
    def show_config(self) -> None:
        """Show the configuration page."""

        self.stack.setCurrentWidget(self._config_page)

    def show_status(self, message: str) -> None:
        """Show one line in the status area of the window."""

        self.status_label.setText(message or "")

    def _current_directory(self) -> str:
        """Return the directory of the image open in the main window."""

        widget = self._parent_widget
        filename = getattr(widget, "filename", None) if widget else None
        if filename:
            try:
                return os.path.dirname(str(filename))
            except (TypeError, ValueError):
                return ""
        return ""

    # ------------------------------------------------------------ scan
    def _on_scan_requested(self, directory: str) -> None:
        self._scan_token += 1
        self._scan_scheduler.schedule(
            directory, self._scan_token, SCAN_DEBOUNCE_MS
        )

    def _on_scan_ready(
        self, token: int, directory: str, index: Any
    ) -> None:
        if token != self._scan_token:
            return
        if index is None:
            self._config_page.set_scan_summary(None, None)
            return
        self._config_page.set_scan_summary(
            index.stats, dict(index.classes)
        )

    def _on_scan_failed(
        self, token: int, directory: str, message: str
    ) -> None:
        if token != self._scan_token:
            return
        self._config_page.set_scan_summary(None, None)
        self._config_page.set_status(message, error=True)

    # ------------------------------------------------------------ model
    def _refresh_model_status(self) -> None:
        try:
            config = self._config_page.config()
            variant = config_module.get_variant(config.model.variant)
            state, path = model_store.model_file_status(
                variant, config.model.model_path_override
            )
        except Exception as error:  # noqa: BLE001 - status is best effort
            self._config_page.set_model_status(str(error), error=True)
            return
        if state == "ready":
            self._config_page.set_model_status(
                MODEL_STATUS_READY.format(
                    os.path.basename(path)
                )
            )
        elif state == "local":
            self._config_page.set_model_status(
                MODEL_STATUS_LOCAL.format(path)
            )
        else:
            self._config_page.set_model_status(
                MODEL_STATUS_MISSING.format(variant.size_mb)
            )

    def _start_model_download(self, key: str) -> None:
        variant = config_module.MODEL_VARIANTS.get(str(key))
        if variant is None:
            return
        if self._download_worker is not None:
            self.show_status("模型下载进行中，请稍候…")
            return
        model_config = self._config_page.config().model
        worker = ModelDownloadWorker(
            variant,
            override_path="",
            mirror=model_config.mirror,
        )
        self._download_worker = worker
        worker.progress.connect(self._on_download_progress)
        worker.download_finished.connect(self._on_download_finished)
        worker.failed.connect(self._on_download_failed)
        worker.cancelled.connect(self._on_download_cancelled)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(self._forget_download_worker)
        self._config_page.set_model_status(MODEL_STATUS_DOWNLOADING)
        worker.start()

    def _on_download_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        self._config_page.set_model_status(
            message or MODEL_STATUS_DOWNLOADING
        )

    def _forget_download_worker(self, *_args: Any) -> None:
        self._download_worker = None

    def _on_download_finished(self, path: str) -> None:
        self._refresh_model_status()
        self.show_status("模型下载完成：{}".format(path))

    def _on_download_failed(self, title: str, message: str) -> None:
        first = str(message).splitlines()[0] if message else title
        self._config_page.set_model_status(first, error=True)
        self.show_status(title)

    def _on_download_cancelled(self) -> None:
        self._refresh_model_status()
        self.show_status("模型下载已取消")

    # ------------------------------------------------------------ run
    def start_run(self, config: config_module.ClusterConfig) -> None:
        """Validate the configuration and start the analysis."""

        if self._worker is not None or self._download_worker is not None:
            self.show_status("已有任务在运行，请稍候…")
            return
        problems = config_module.validate_config(config)
        if problems:
            self._config_page.set_status(
                "；".join(problems), error=True
            )
            return
        if (
            self._embedder_factory is None
            and not config.model.model_path_override
        ):
            variant = config_module.get_variant(config.model.variant)
            state, _path = model_store.model_file_status(
                variant, config.model.model_path_override
            )
            if state == "missing":
                answer = QtWidgets.QMessageBox.question(
                    self,
                    "需要下载模型",
                    "首次使用需要下载 {}（约 {:.1f} MB），是否继续？".format(
                        variant.display_name, variant.size_mb
                    ),
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No,
                )
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    self.show_status("已取消：模型未就绪")
                    return
        save_settings = getattr(
            self._config_page, "save_settings", None
        )
        if callable(save_settings):
            try:
                save_settings()
            except Exception:  # noqa: BLE001 - settings are best effort
                pass
        self._config_page.set_busy(True)
        self._result = None
        self._clear_results_page()
        self._progress_page.reset()
        self._stage_started = time.perf_counter()
        self._stage_name = ""
        self.stack.setCurrentWidget(self._progress_page)
        self.show_status(STATUS_RUNNING)

        worker = ClusterWorker(
            config, embedder_factory=self._embedder_factory
        )
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.stage_done.connect(self._on_stage_done)
        worker.warning.connect(self._on_warning)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.result_ready.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(self._forget_worker)
        worker.start()

    def cancel_run(self) -> None:
        """Request a cancellation of the running analysis."""

        if self._worker is None:
            return
        self._progress_page.show_ending()
        self.show_status(STATUS_CANCELLING)
        self._worker.cancel()

    def _on_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        if stage != self._stage_name:
            self._stage_name = stage
            self._stage_started = time.perf_counter()
        self._progress_page.set_progress(stage, done, total, message)
        if stage == "extract" and done > 0 and total > done:
            elapsed = time.perf_counter() - self._stage_started
            eta = elapsed / float(done) * float(total - done)
            self._progress_page.set_eta(
                "预计剩余 {}".format(_format_seconds(eta))
            )
        elif stage != "extract":
            self._progress_page.set_eta("")

    def _on_stage_done(self, stage: str, count: int) -> None:
        self._progress_page.mark_stage_done(stage, count)

    def _on_warning(self, message: str) -> None:
        self._progress_page.append_line("警告：{}".format(message))

    def _on_failed(self, title: str, message: str) -> None:
        self._config_page.set_busy(False)
        first = str(message).splitlines()[0] if message else title
        self._config_page.set_status(first, error=True)
        self._progress_page.append_line("失败：{}".format(first))
        self.stack.setCurrentWidget(self._config_page)
        self.show_status(title)

    def _on_cancelled(self) -> None:
        self._config_page.set_busy(False)
        self.stack.setCurrentWidget(self._config_page)
        self._config_page.set_status(STATUS_CANCELLED)
        self.show_status(STATUS_CANCELLED)

    def _on_finished(self, result: types.ClusterResult) -> None:
        self._result = result
        self._config_page.set_busy(False)
        try:
            self._results_page.set_result(result)
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status("结果页加载失败：{}".format(error))
            self.stack.setCurrentWidget(self._config_page)
            return
        self.stack.setCurrentWidget(self._results_page)
        self.show_status(
            "分析完成：{} 个样本（目标 {} / 背景 {}）".format(
                len(result.embeddings.samples) if result.embeddings else 0,
                result.dataset.stats.object_samples if result.dataset else 0,
                result.dataset.stats.background_samples
                if result.dataset
                else 0,
            )
        )
        self._refresh_cache_info()

    def _forget_worker(self, *_args: Any) -> None:
        self._worker = None

    # --------------------------------------------------------- reanalyze
    def _on_reanalyze(self, analysis_options: Any) -> None:
        if self._result is None:
            self.show_status("没有可重新分析的结果")
            return
        self.show_status(STATUS_ANALYZING)
        QtWidgets.QApplication.setOverrideCursor(
            QtCore.Qt.CursorShape.WaitCursor
        )
        try:
            self._result = pipeline.reanalyze(
                self._result, analysis_options
            )
            self._results_page.set_result(self._result)
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status("重新分析失败：{}".format(error))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------ export
    def _on_export_requested(self) -> None:
        if self._result is None:
            self.show_status("没有可导出的结果")
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择报告导出目录", config_module.cache_dir()
        )
        if not out_dir:
            return
        self._export_to(out_dir)

    def _export_to(self, out_dir: str) -> Optional[Any]:
        if self._result is None:
            self.show_status("没有可导出的结果")
            return None
        self.show_status(STATUS_EXPORTING)
        QtWidgets.QApplication.setOverrideCursor(
            QtCore.Qt.CursorShape.WaitCursor
        )
        try:
            exported = export_result(self._result, out_dir)
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status("导出失败：{}".format(error))
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.show_status("报告已导出：{}".format(exported.out_dir))
        return exported

    # --------------------------------------------------------- data zip
    def _dataset_directory(self) -> str:
        """Return the dataset directory of the current result."""

        dataset = getattr(self._result, "dataset", None)
        return str(getattr(dataset, "dataset_dir", "") or "")

    def default_export_name(self) -> str:
        """Return the default name of the valid data archive."""

        return zip_export.default_zip_name(self._dataset_directory())

    def _on_export_zip_requested(self) -> None:
        """Ask for the destination and export the valid data zip."""

        if self._result is None:
            self.show_status(STATUS_ZIP_NO_RESULT)
            return
        dataset_dir = self._dataset_directory()
        start_dir = os.path.dirname(dataset_dir) if dataset_dir else ""
        if not start_dir:
            start_dir = config_module.cache_dir()
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("导出数据 Zip"),
            os.path.join(start_dir, self.default_export_name()),
            self.tr("Zip 文件 (*.zip)"),
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        self.export_zip(path)

    def _part_status(self, zip_path: str) -> str:
        """Move a half written archive to the trash and describe it."""

        part = str(zip_path) + zip_export.PART_SUFFIX
        try:
            trashed = model_store.move_to_trash(part)
        except OSError as error:
            return STATUS_PART_KEPT.format(
                "{}（{}）".format(part, error)
            )
        if trashed:
            return STATUS_PART_IN_TRASH.format(trashed)
        return STATUS_PART_KEPT.format(part)

    def export_zip(self, path: str) -> Dict[str, Any]:
        """Write the two folder data archive of the current result.

        The archive holds the images and their sibling json of the
        current scan; the kept ones land below valid/ and the images
        marked as deleted below deleted/, so the rejected data stays
        reviewable.  It is written to a half finished file first and
        renamed only after the last picture, so a cancelled or failed
        export can never leave a readable but incomplete zip at the
        chosen path.
        """

        if self._exporting or self._result is None:
            return {}
        self._exporting = True
        try:
            self._results_page.set_busy(True)
        except RuntimeError:
            pass
        progress = None
        result: Dict[str, Any] = {}
        target = str(path or "")
        try:
            plan = zip_export.build_export_plan(
                self._result,
                self._results_page.marked_relpaths(),
            )
            if not plan.entries:
                self.show_status(STATUS_ZIP_EMPTY)
                return {}
            if not target:
                self.show_status(STATUS_ZIP_PATH)
                return {}
            target = zip_export.unique_zip_path(target)
            dataset_dir = self._dataset_directory()
            if dataset_dir and zip_export.is_inside(
                target, dataset_dir
            ):
                self.show_status(STATUS_ZIP_INSIDE.format(target))
                return {}
            self.show_status(STATUS_EXPORTING_ZIP)
            total = max(plan.total, 1)
            progress = QtWidgets.QProgressDialog(
                self.tr("正在打包数据…"),
                self.tr("取消"),
                0,
                total,
                self,
            )
            progress.setWindowModality(
                QtCore.Qt.WindowModality.NonModal
            )
            progress.setAutoClose(False)
            progress.show()

            def on_progress(
                done: int, count: int, message: str
            ) -> None:
                try:
                    progress.setMaximum(max(int(count), 1))
                    progress.setValue(int(done))
                    progress.setLabelText(str(message))
                except RuntimeError:
                    return
                QtWidgets.QApplication.processEvents()

            summary = zip_export.export_zip(
                target,
                plan,
                progress=on_progress,
                is_cancelled=progress.wasCanceled,
            )
            self.last_export_path = target
            result = {
                "zip_path": target,
                "valid_images": int(
                    getattr(summary, "valid_images", 0)
                ),
                "valid_labels": int(
                    getattr(summary, "valid_labels", 0)
                ),
                "deleted_images": int(
                    getattr(summary, "deleted_images", 0)
                ),
                "deleted_labels": int(
                    getattr(summary, "deleted_labels", 0)
                ),
                "images": int(getattr(summary, "images", 0)),
                "labels": int(getattr(summary, "labels", 0)),
                "bytes": int(getattr(summary, "bytes", 0)),
                "missing_images": int(
                    getattr(summary, "missing_images", 0)
                ),
                "missing_labels": int(
                    getattr(summary, "missing_labels", 0)
                ),
            }
            self.show_status(
                STATUS_ZIP_DONE.format(
                    result["valid_images"],
                    result["valid_labels"],
                    result["deleted_images"],
                    result["deleted_labels"],
                    target,
                )
            )
        except zip_export.ExportCancelled:
            self.show_status(
                STATUS_ZIP_CANCELLED.format(self._part_status(target))
            )
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status(
                STATUS_ZIP_FAILED.format(
                    str(error), self._part_status(target)
                )
            )
        finally:
            if progress is not None:
                try:
                    progress.close()
                except RuntimeError:
                    pass
            try:
                self._results_page.set_busy(False)
            except RuntimeError:
                pass
            self._exporting = False
        return result

    # ------------------------------------------------------ split export
    def default_split_name(self) -> str:
        """Return the default name of the YOLO split archive."""

        return split_export.default_split_name(
            self._dataset_directory()
        )

    def _on_split_export_requested(self) -> None:
        """Ask for the split parameters and the archive destination."""

        if self._exporting:
            self.show_status(EXPORT_GUARD_STATUS)
            return
        if self._result is None:
            self.show_status(STATUS_ZIP_NO_RESULT)
            return
        dialog = SplitDialog(
            self._result,
            self._results_page.marked_relpaths(),
            self,
        )
        try:
            if (
                dialog.exec()
                != QtWidgets.QDialog.DialogCode.Accepted
            ):
                return
            options = dialog.options()
        finally:
            dialog.deleteLater()
        dataset_dir = self._dataset_directory()
        start_dir = os.path.dirname(dataset_dir) if dataset_dir else ""
        if not start_dir:
            start_dir = config_module.cache_dir()
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("拆分导出 YOLO 数据集"),
            os.path.join(start_dir, self.default_split_name()),
            self.tr("Zip 文件 (*.zip)"),
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        self.export_split(path, options)

    def export_split(
        self,
        path: str,
        options: split_export.SplitOptions,
    ) -> Dict[str, Any]:
        """Write the YOLO train/val split archive of the current result."""

        if self._exporting or self._result is None:
            return {}
        self._exporting = True
        try:
            self._results_page.set_busy(True)
        except RuntimeError:
            pass
        progress = None
        result: Dict[str, Any] = {}
        target = str(path or "")
        try:
            plan = split_export.build_split_plan(
                self._result,
                self._results_page.marked_relpaths(),
                options,
            )
            if not plan.train or not plan.val:
                self.show_status(STATUS_SPLIT_EMPTY)
                return {}
            if not target:
                self.show_status(STATUS_ZIP_PATH)
                return {}
            target = zip_export.unique_zip_path(target)
            dataset_dir = self._dataset_directory()
            if dataset_dir and zip_export.is_inside(
                target, dataset_dir
            ):
                self.show_status(
                    STATUS_ZIP_INSIDE.format(target)
                )
                return {}
            self.show_status(STATUS_SPLIT_EXPORTING)
            total = max(plan.total, 1)
            progress = QtWidgets.QProgressDialog(
                self.tr("正在拆分并打包…"),
                self.tr("取消"),
                0,
                total,
                self,
            )
            progress.setWindowModality(
                QtCore.Qt.WindowModality.NonModal
            )
            progress.setAutoClose(False)
            progress.show()

            def on_progress(
                done: int, count: int, message: str
            ) -> None:
                try:
                    progress.setMaximum(max(int(count), 1))
                    progress.setValue(int(done))
                    progress.setLabelText(str(message))
                except RuntimeError:
                    return
                QtWidgets.QApplication.processEvents()

            summary = split_export.export_split_zip(
                target,
                plan,
                progress=on_progress,
                is_cancelled=progress.wasCanceled,
            )
            self.last_split_path = target
            result = {
                "zip_path": target,
                "train_images": int(summary.train_images),
                "val_images": int(summary.val_images),
                "train_boxes": int(summary.train_boxes),
                "val_boxes": int(summary.val_boxes),
                "class_count": int(summary.class_count),
                "images": int(summary.images),
                "boxes": int(summary.boxes),
                "bytes": int(summary.bytes),
                "missing_images": int(summary.missing_images),
                "missing_labels": int(summary.missing_labels),
                "val_ratio": float(summary.val_ratio),
                "target_ratio": float(summary.target_ratio),
                "seed": int(summary.seed),
            }
            self.show_status(
                STATUS_SPLIT_DONE.format(
                    result["train_images"],
                    result["val_images"],
                    result["val_ratio"],
                    result["class_count"],
                    target,
                )
            )
        except split_export.SplitRefused as error:
            self.show_status(
                STATUS_SPLIT_REFUSED.format(str(error))
            )
        except split_export.SplitCancelled:
            self.show_status(
                STATUS_SPLIT_CANCELLED.format(
                    self._part_status(target)
                )
            )
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status(
                STATUS_SPLIT_FAILED.format(
                    str(error), self._part_status(target)
                )
            )
        finally:
            if progress is not None:
                try:
                    progress.close()
                except RuntimeError:
                    pass
            try:
                self._results_page.set_busy(False)
            except RuntimeError:
                pass
            self._exporting = False
        return result

    # ------------------------------------------------------------ cache
    def _on_cache_clear_requested(self) -> None:
        # the configuration page asked the user before emitting; asking
        # again here would show two confirmations for one action
        path = config_module.features_db_path()
        try:
            store = FeatureStore(path)
            removed = store.clear()
        except Exception as error:  # noqa: BLE001 - report instead of crash
            self.show_status("清理缓存失败：{}".format(error))
            return
        self.show_status(
            "特征缓存已删除（{} 个文件，不可恢复）".format(len(removed))
        )
        self._refresh_cache_info()

    def _refresh_cache_info(self) -> None:
        path = config_module.features_db_path()
        if not os.path.exists(path):
            stats = {"entries": 0, "size_bytes": 0, "path": path}
        else:
            try:
                store = FeatureStore(path)
                stats = store.stats()
                store.close()
            except Exception:  # noqa: BLE001 - no cache is fine
                stats = {"entries": 0, "size_bytes": 0, "path": path}
        self._config_page.set_cache_info(
            int(stats.get("entries", 0)),
            int(stats.get("size_bytes", 0)),
            str(stats.get("path", path)),
        )

    # ------------------------------------------------------------ bridge
    def _open_in_main_window(self, image_path: str) -> None:
        bridge.open_in_main_window(
            self._parent_widget, image_path, status_cb=self.show_status
        )

    def _clear_results_page(self) -> None:
        clear = getattr(self._results_page, "clear", None)
        if callable(clear):
            try:
                clear()
            except Exception:  # noqa: BLE001 - clearing is best effort
                pass

    # ------------------------------------------------------- drag & drop
    def dragEnterEvent(  # noqa: N802
        self, event: QtGui.QDragEnterEvent
    ) -> None:
        """Accept a drag that carries a directory or an image file."""

        if dataset_directory_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:  # noqa: N802
        """Keep accepting the drag while it moves over the window."""

        if dataset_directory_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:  # noqa: N802
        """Use the dropped directory as the dataset directory."""

        directory = dataset_directory_from_mime(event.mimeData())
        if not directory:
            super().dropEvent(event)
            return
        if (
            self._worker is not None
            or self._download_worker is not None
        ):
            self.show_status(STATUS_DROP_BUSY)
            event.ignore()
            return
        self._config_page.set_dataset_dir(directory)
        self.show_config()
        self.show_status(
            STATUS_DATASET_LOADED.format(directory)
        )
        event.acceptProposedAction()

    # ------------------------------------------------------------ close
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._exporting:
            self.show_status(EXPORT_GUARD_STATUS)
            event.ignore()
            return
        if self._worker is not None:
            answer = QtWidgets.QMessageBox.question(
                self,
                "分析进行中",
                "分析正在进行，关闭将取消本次分析，是否继续？",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._worker.cancel()
            if not self._worker.wait(3000):
                _ORPHAN_WORKERS.add(self._worker)
                self._worker.finished.connect(
                    lambda worker=self._worker: _ORPHAN_WORKERS.discard(
                        worker
                    )
                )
            self._worker = None
        if self._download_worker is not None:
            self._download_worker.cancel()
            if not self._download_worker.wait(3000):
                _ORPHAN_WORKERS.add(self._download_worker)
            self._download_worker = None
        try:
            self._scan_scheduler.shutdown(1000)
        except Exception:  # noqa: BLE001 - shutdown is best effort
            pass
        super().closeEvent(event)
