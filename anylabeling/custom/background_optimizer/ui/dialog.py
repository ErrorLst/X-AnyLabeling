"""Main window of the background optimizer project."""

from __future__ import annotations

import os
import os.path as osp
from typing import Any, Callable, Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import config, dataset, project as project_module, review as review_module
from .. import selection as selection_module, staging
from ..model_store import import_model as model_import
from ..workers import (
    DedupWorker,
    ExportWorker,
    ImportWorker,
    InferenceWorker,
    ModelImportWorker,
    Round0Worker,
)
from .model_import import ModelImportDialog
from .progress_page import ProgressPage
from .project_page import DashboardPage, NewProjectPage, ProjectHomePage
from .settings_dialog import ProjectSettingsDialog
from .review_page import ReviewPage
from .selection_page import SelectionPage

__all__ = ["BackgroundOptimizerDialog"]

WINDOW_TITLE = "背景数据优化工程"
RECENT_KEY = "custom/background_optimizer/recent"
RECENT_LIMIT = 10


class BackgroundOptimizerDialog(QtWidgets.QDialog):
    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(self.tr(WINDOW_TITLE))
        self.setWindowFlags(
            QtCore.Qt.WindowType.Window
            | QtCore.Qt.WindowType.WindowMinimizeButtonHint
            | QtCore.Qt.WindowType.WindowMaximizeButtonHint
            | QtCore.Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1280, 820)
        self.setMinimumSize(1080, 700)
        self._parent_widget = parent
        self._settings = QtCore.QSettings("anylabeling", "anylabeling")
        self.project = None
        self._round_id = 0
        self._review_store = None
        self._pool_items: Dict[str, Any] = {}
        self._current_staging_relpath = ""
        self._worker = None
        self._progress_return = None

        self.stack = QtWidgets.QStackedWidget(self)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

        self.home_page = ProjectHomePage(self)
        self.new_page = NewProjectPage(self)
        self.dashboard_page = DashboardPage(self)
        self.progress_page = ProgressPage(self)
        self.review_page = ReviewPage(self)
        self.selection_page = SelectionPage(self)
        for page in (
            self.home_page,
            self.new_page,
            self.dashboard_page,
            self.progress_page,
            self.review_page,
            self.selection_page,
        ):
            self.stack.addWidget(page)

        self.home_page.new_requested.connect(self.show_new_project)
        self.home_page.open_requested.connect(self._browse_project)
        self.home_page.recent_requested.connect(self._open_project)
        self.new_page.start_requested.connect(self._start_import)
        self.new_page.back_requested.connect(self.show_home)
        self.dashboard_page.import_model_requested.connect(
            self._import_model
        )
        self.dashboard_page.review_requested.connect(self._start_review)
        self.dashboard_page.selection_requested.connect(
            self._show_selection
        )
        self.dashboard_page.open_folder_requested.connect(
            lambda: self._open_folder(self.project.root if self.project else "")
        )
        self.dashboard_page.open_export_requested.connect(
            self._open_latest_export
        )
        self.dashboard_page.switch_requested.connect(self.show_home)
        self.dashboard_page.settings_requested.connect(self._edit_settings)
        self.dashboard_page.round0_requested.connect(self._export_round0)
        self.progress_page.cancel_requested.connect(self._cancel_worker)
        self.review_page.open_requested.connect(self._open_staging)
        self.review_page.all_fp_requested.connect(self._mark_all_fp)
        self.review_page.exclude_requested.connect(self._exclude)
        self.review_page.reset_requested.connect(self._reset)
        self.review_page.refresh_requested.connect(
            lambda relpath: self._refresh_review(relpath, force=True)
        )
        self.review_page.selection_requested.connect(self._show_selection)
        self.review_page.back_requested.connect(self.show_dashboard)
        self.review_page.next_requested.connect(self._show_selection)
        self.selection_page.compute_requested.connect(self._compute_dedup)
        self.selection_page.draw_requested.connect(self._draw_selection)
        self.selection_page.export_requested.connect(self._export_round)
        self.selection_page.back_requested.connect(self._back_to_review)
        self.show_home()

    # -------------------------------------------------------------- pages
    def show_home(self) -> None:
        self.home_page.set_recent(self._recent_projects())
        self.stack.setCurrentWidget(self.home_page)

    def show_new_project(self) -> None:
        self.stack.setCurrentWidget(self.new_page)

    def show_dashboard(self) -> None:
        if self.project is None:
            self.show_home()
            return
        self.dashboard_page.set_project(
            self.project, review_exists=self._review_exists()
        )
        self.stack.setCurrentWidget(self.dashboard_page)

    def _show_progress(self, title: str, return_page) -> None:
        self.progress_page.reset(title)
        self._progress_return = return_page
        self.stack.setCurrentWidget(self.progress_page)

    # ------------------------------------------------------------- recent
    def _recent_projects(self) -> List[str]:
        raw = self._settings.value(RECENT_KEY, []) or []
        if isinstance(raw, str):
            raw = [raw]
        return [str(item) for item in raw if item]

    def _remember_project(self, root: str) -> None:
        path = osp.abspath(root)
        items = [item for item in self._recent_projects() if item != path]
        items.insert(0, path)
        self._settings.setValue(RECENT_KEY, items[:RECENT_LIMIT])

    def _browse_project(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择工程目录"
        )
        if path:
            self._open_project(path)

    def _open_project(self, path: str) -> None:
        try:
            project = project_module.Project.open(path)
        except Exception as error:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "打开工程失败", str(error))
            return
        self.project = project
        self._review_store = None
        self._pool_items = {}
        self._round_id = review_module.next_round_id(project)
        self._remember_project(project.root)
        self.show_dashboard()

    # ------------------------------------------------------------- import
    def _start_import(self, values: Dict[str, Any]) -> None:
        worker = ImportWorker(
            values["project_dir"],
            values["dataset_dir"],
            values["class_file"],
            values["task"],
            self,
        )
        self._run_worker(
            worker,
            "正在导入工程（复制与校验）…",
            self._import_finished,
            self.new_page,
        )

    def _import_finished(self, result) -> None:
        project = result["project"]
        self.project = project
        self._remember_project(project.root)
        self.show_dashboard()
        if result.get("export_error"):
            QtWidgets.QMessageBox.warning(
                self,
                "工程已创建，但第 0 轮导出失败",
                "%s\n\n可在 dashboard 点“重试第 0 轮导出”。"
                % result["export_error"],
            )
            return
        export_dir = (result.get("export") or {}).get("export_dir") or ""
        QtWidgets.QMessageBox.information(
            self,
            "工程已创建",
            "第 0 轮纯缺陷训练集已导出：\n%s\n\n"
            "请训练后导入 ONNX 模型。" % export_dir,
        )

    # -------------------------------------------------------------- model
    def _import_model(self) -> None:
        if self.project is None:
            return
        if self._review_exists():
            QtWidgets.QMessageBox.information(
                self,
                "请先完成当前审查",
                "当前还有未导出的审查轮次。请先导出本轮训练集，"
                "再导入新模型。",
            )
            return
        dialog = ModelImportDialog(
            int(self.project.data.get("latest_export_round") or 0), self
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        path, round_id, note = dialog.values()
        if not path:
            QtWidgets.QMessageBox.warning(self, "导入模型", "请选择 ONNX 文件")
            return
        worker = ModelImportWorker(
            self.project, path, round_id, note, self
        )
        self._run_worker(
            worker,
            "正在校验并导入模型…",
            self._model_imported,
            self.dashboard_page,
        )

    def _model_imported(self, _entry) -> None:
        self.project = project_module.Project.open(self.project.root)
        self.show_dashboard()
        QtWidgets.QMessageBox.information(
            self, "模型已导入", "模型已设为 active model。"
        )

    # ------------------------------------------------------------ review
    def _review_exists(self) -> bool:
        if self.project is None:
            return False
        round_id = review_module.next_round_id(self.project)
        return osp.isfile(self.project.review_path(round_id))

    def _start_review(self) -> None:
        if self.project is None:
            return
        if not self.project.active_model_id:
            QtWidgets.QMessageBox.information(
                self, "还没有模型", "请先训练第 0 轮训练集并导入 ONNX 模型。"
            )
            return
        if self.project.status == config.STATUS_AWAITING_MODEL:
            answer = QtWidgets.QMessageBox.question(
                self,
                "等待新模型",
                "上一轮训练集已导出。是否继续用当前模型推理背景池？",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        round_id = review_module.next_round_id(self.project)
        if osp.isfile(self.project.review_path(round_id)):
            self._load_review(round_id)
            return
        worker = InferenceWorker(self.project, self)
        self._run_worker(
            worker,
            "正在推理背景池…",
            self._inference_finished,
            self.dashboard_page,
        )

    def _inference_finished(self, result) -> None:
        self.project = project_module.Project.open(self.project.root)
        self._round_id = int(result["round_id"])
        self._load_review(self._round_id, result.get("review"))
        errors = result.get("errors") or {}
        if errors:
            QtWidgets.QMessageBox.warning(
                self,
                "部分图片推理失败",
                "\n".join(
                    "%s: %s" % (key, value)
                    for key, value in list(errors.items())[:10]
                ),
            )

    def _load_review(self, round_id: int, data=None) -> None:
        store = review_module.ReviewStore(self.project, round_id)
        if data is None:
            store.load()
        else:
            store.data = data
        self._review_store = store
        self._round_id = int(round_id)
        self._pool_items = review_module.pool_items(self.project)
        self.review_page.set_context(
            self.project, self._round_id, store.data
        )
        self.stack.setCurrentWidget(self.review_page)
        self.project.set_status(config.STATUS_REVIEWING)

    def _refresh_review(
        self, relpath: str, silent: bool = False, force: bool = False
    ) -> None:
        if not relpath or self._review_store is None:
            return
        image = self._review_store.data.images.get(relpath)
        if image is None:
            return
        doc = staging.read_staging_doc(
            self.project, self._round_id, relpath
        )
        if doc is None:
            if not silent:
                QtWidgets.QMessageBox.information(
                    self,
                    "还没有保存",
                    "请先在主窗口保存标注（Ctrl+S），再回到这里刷新。",
                )
            return
        if not staging.staging_has_changes(image.predictions, doc):
            if not force:
                if not silent:
                    QtWidgets.QMessageBox.information(
                        self,
                        "未检测到修改",
                        "主窗口还没有保存修改。请在主窗口删除误报框、"
                        "保留/编辑真实缺陷框后保存，再回到这里。",
                    )
                return
            answer = QtWidgets.QMessageBox.question(
                self,
                "确认全部为漏标",
                "主窗口没有修改。是否把当前所有预测框都确认为漏标？",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        parsed = staging.parse_staging(image.predictions, doc)
        invalid = [
            labels_label
            for labels_label in (
                str(shape.get("label") or "")
                for shape in parsed["missed_shapes"]
            )
            if labels_label not in self.project.classes
        ]
        if invalid:
            QtWidgets.QMessageBox.warning(
                self,
                "类别不在 class.txt",
                "以下类别无法导出：" + "，".join(sorted(set(invalid))),
            )
        image.missed_shapes = parsed["missed_shapes"]
        image.fp_pred_ids = parsed["fp_pred_ids"]
        image.reviewed = True
        image.excluded = False
        image.updated_at = parsed["updated_at"]
        self._review_store.save()
        self.review_page.refresh(keep_relpath=relpath)
        self.project.set_status(config.STATUS_REVIEWING)

    def _open_staging(self, relpath: str) -> None:
        if self.project is None or self._review_store is None:
            return
        image = self._review_store.data.images.get(relpath)
        item = self._pool_items.get(relpath)
        if image is None or item is None:
            QtWidgets.QMessageBox.warning(
                self, "打开图片", "找不到该背景图的预测或图片"
            )
            return
        if self._parent_widget is None:
            QtWidgets.QMessageBox.information(
                self,
                "无法打开主窗口",
                "本工具需要从 X-AnyLabeling 主窗口菜单打开。",
            )
            return
        try:
            path = staging.ensure_staging(
                self.project, self._round_id, item, image.predictions
            )
        except Exception as error:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "准备图片失败", str(error))
            return
        parent = self._parent_widget
        if getattr(parent, "dirty", False):
            answer = QtWidgets.QMessageBox.question(
                self,
                "主窗口有未保存标注",
                "是否先保存当前主窗口标注？",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if answer == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            if answer == QtWidgets.QMessageBox.StandardButton.Save:
                try:
                    parent.save_labels()
                except Exception as error:  # noqa: BLE001
                    QtWidgets.QMessageBox.critical(
                        self, "保存失败", str(error)
                    )
                    return
        try:
            loaded = parent.load_file(path)
        except Exception as error:  # noqa: BLE001
            loaded = False
            QtWidgets.QMessageBox.critical(self, "打开图片失败", str(error))
        if loaded is False:
            return
        self._current_staging_relpath = relpath
        if hasattr(parent, "statusBar"):
            parent.statusBar().showMessage(
                "编辑完成后请保存（Ctrl+S），回到工程窗口会自动解析。"
            )

    def _mark_all_fp(self, relpath: str) -> None:
        if self._review_store is None:
            return
        image = self._review_store.data.images.get(relpath)
        item = self._pool_items.get(relpath)
        if image is None or item is None:
            return
        try:
            staging.write_all_fp(
                self.project, self._round_id, item, image.predictions
            )
        except Exception as error:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "写入失败", str(error))
            return
        self._review_store.set_all_fp(relpath)
        self._review_store.save()
        self.review_page.refresh(keep_relpath=relpath)

    def _exclude(self, relpath: str) -> None:
        if self._review_store is None:
            return
        self._review_store.set_excluded(relpath, True)
        self._review_store.save()
        self.review_page.refresh(keep_relpath=relpath)

    def _reset(self, relpath: str) -> None:
        if self._review_store is None:
            return
        image = self._review_store.data.images.get(relpath)
        item = self._pool_items.get(relpath)
        if image is None or item is None:
            return
        self._review_store.reset(relpath)
        try:
            staging.reset_staging(
                self.project, self._round_id, item, image.predictions
            )
        except Exception as error:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "重置失败", str(error))
            return
        self._review_store.save()
        self.review_page.refresh(keep_relpath=relpath)

    # ----------------------------------------------------------- selection
    def _show_selection(self) -> None:
        if self.project is None or self._review_store is None:
            QtWidgets.QMessageBox.information(
                self, "还没有审查结果", "请先推理并审查背景池。"
            )
            return
        self.selection_page.set_context(self.project, self._round_id)
        self.project.set_status(config.STATUS_SELECTING)
        self.stack.setCurrentWidget(self.selection_page)

    def _back_to_review(self) -> None:
        if self._review_store is not None:
            self.stack.setCurrentWidget(self.review_page)
        else:
            self.show_dashboard()

    def _compute_dedup(self, threshold: float, same_class: bool) -> None:
        if self._review_store is None:
            return
        self.project.settings["dedup_threshold"] = float(threshold)
        self.project.settings["dedup_same_class"] = bool(same_class)
        self.project.save()
        worker = DedupWorker(
            self.project, self._review_store.data, parent=self
        )
        self._run_worker(
            worker,
            "正在提取 DINO 特征并去重…",
            self._dedup_finished,
            self.selection_page,
        )

    def _dedup_finished(self, result) -> None:
        groups = result.get("groups") or []
        self.selection_page.set_groups(groups)
        if not groups:
            QtWidgets.QMessageBox.information(
                self,
                "没有可去重的误报目标",
                "没有已审的“全误报”背景图，或所有误报目标都未解码。"
                "仍可直接导出带标签数据。",
            )

    def _draw_selection(self, mode, ratio, count, seed) -> None:
        self.project.settings["selection_mode"] = str(mode)
        self.project.settings["selection_ratio"] = float(ratio)
        self.project.settings["selection_count"] = int(count)
        self.project.settings["selection_seed"] = int(seed)
        self.project.save()
        pool = sorted(
            {group.relpath for group in self.selection_page.groups},
            key=config.natural_key,
        )
        plan = selection_module.plan_selection(
            pool,
            mode=mode,
            ratio=ratio,
            count=count,
            seed=seed,
            candidate_groups=len(self.selection_page.groups),
        )
        self.selection_page.set_plan(plan)

    def _export_round(self) -> None:
        if self.project is None or self._review_store is None:
            return
        checked = set(self.selection_page.checked_candidates())
        for image in self._review_store.data.images.values():
            if image.background_candidate:
                image.selected = image.relpath in checked
            else:
                image.selected = False
        self._review_store.save()
        worker = ExportWorker(
            self.project,
            self._round_id,
            self._review_store.data,
            self,
        )
        self._run_worker(
            worker,
            "正在导出本轮训练集…",
            self._export_finished,
            self.selection_page,
        )

    def _export_finished(self, result) -> None:
        self.project = project_module.Project.open(self.project.root)
        self._review_store = None
        self._pool_items = {}
        self._current_staging_relpath = ""
        self.show_dashboard()
        QtWidgets.QMessageBox.information(
            self,
            "训练集已导出",
            "第 %s 轮训练集已导出：\n%s\n\n请训练后导入 ONNX 模型。"
            % (result.get("round_id"), result.get("export_dir")),
        )

    # ------------------------------------------------------------- worker
    def _run_worker(
        self, worker, title: str, on_success: Callable, return_page
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            QtWidgets.QMessageBox.information(
                self, "请稍候", "已有任务在运行。"
            )
            return
        self._worker = worker
        self._show_progress(title, return_page)
        worker.progress.connect(self.progress_page.set_progress)
        worker.finished_ok.connect(
            lambda result: self._worker_finished(worker, result, on_success)
        )
        worker.failed.connect(
            lambda message: self._worker_failed(worker, message)
        )
        worker.cancelled.connect(
            lambda: self._worker_cancelled(worker)
        )
        worker.start()

    def _worker_finished(self, worker, result, on_success) -> None:
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        try:
            on_success(result)
        except Exception as error:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "后续处理失败", str(error))
            self.show_dashboard()

    def _worker_failed(self, worker, message: str) -> None:
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        QtWidgets.QMessageBox.critical(
            self, "操作失败", message or "未知错误"
        )
        if self._progress_return is self.new_page:
            self.show_new_project()
        else:
            self.show_dashboard()

    def _worker_cancelled(self, worker) -> None:
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        if self._progress_return is self.new_page:
            self.show_new_project()
        else:
            self.show_dashboard()

    def _cancel_worker(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.progress_page.show_ending()

    def _export_round0(self) -> None:
        if self.project is None:
            return
        worker = Round0Worker(self.project, self)
        self._run_worker(
            worker,
            "正在导出第 0 轮纯缺陷训练集…",
            self._round0_finished,
            self.dashboard_page,
        )

    def _round0_finished(self, result) -> None:
        self.project = project_module.Project.open(self.project.root)
        self.show_dashboard()
        QtWidgets.QMessageBox.information(
            self,
            "第 0 轮训练集已导出",
            "%s\n\n请训练后导入 ONNX 模型。"
            % (result.get("export_dir") or ""),
        )

    def _edit_settings(self) -> None:
        if self.project is None:
            return
        dialog = ProjectSettingsDialog(self.project.settings, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self.project.settings.update(dialog.values())
        self.project.save()
        self.show_dashboard()

    # -------------------------------------------------------------- misc
    def _open_latest_export(self) -> None:
        path = self.dashboard_page.latest_export()
        self._open_folder(path)

    def _open_folder(self, path: str) -> None:
        if not path or not osp.exists(path):
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(osp.abspath(path))
        )

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if (
            event.type() == QtCore.QEvent.Type.ActivationChange
            and self.isActiveWindow()
            and self.stack.currentWidget() is self.review_page
            and self._current_staging_relpath
        ):
            self._refresh_review(self._current_staging_relpath, silent=True)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
            if self._worker.isRunning():
                QtWidgets.QMessageBox.information(
                    self, "正在结束", "任务仍在结束中，请稍后再关闭。"
                )
                event.ignore()
                return
        event.accept()
