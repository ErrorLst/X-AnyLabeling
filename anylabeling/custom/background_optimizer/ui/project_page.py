"""Project home, new-project wizard and dashboard pages."""

from __future__ import annotations

import os
import os.path as osp
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtWidgets

from .. import config, dataset
from ..registry import BackgroundRegistry

__all__ = ["ProjectHomePage", "NewProjectPage", "DashboardPage"]

STATUS_TEXT = {
    config.STATUS_IMPORTING: "正在导入工程…",
    config.STATUS_ROUND0_EXPORTED: "第 0 轮纯缺陷训练集已导出",
    config.STATUS_AWAITING_MODEL: "等待导入训练好的模型",
    config.STATUS_READY: "可以开始推理背景池",
    config.STATUS_REVIEWING: "正在审查背景池",
    config.STATUS_SELECTING: "正在去重与抽取",
    config.STATUS_EXPORTED: "本轮训练集已导出",
    config.STATUS_NO_BACKGROUNDS: "背景池为空",
    config.STATUS_ERROR: "工程状态异常",
}


class ProjectHomePage(QtWidgets.QWidget):
    new_requested = QtCore.pyqtSignal()
    open_requested = QtCore.pyqtSignal()
    recent_requested = QtCore.pyqtSignal(str)

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QtWidgets.QLabel("背景数据优化工程", self)
        font = title.font()
        font.setPointSize(font.pointSize() + 6)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        layout.addWidget(
            QtWidgets.QLabel(
                "一个数据集一个工程：导入完整 LabelMe 数据集与 class.txt，"
                "自动导出纯缺陷训练集；后续推理、筛选、训练集导出都在工程内完成。",
                self,
            )
        )
        row = QtWidgets.QHBoxLayout()
        new_button = QtWidgets.QPushButton("新建工程", self)
        new_button.clicked.connect(self.new_requested.emit)
        open_button = QtWidgets.QPushButton("打开工程", self)
        open_button.clicked.connect(self.open_requested.emit)
        row.addWidget(new_button)
        row.addWidget(open_button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(QtWidgets.QLabel("最近工程：", self))
        self.recent_list = QtWidgets.QListWidget(self)
        self.recent_list.itemDoubleClicked.connect(
            lambda item: self.recent_requested.emit(item.text())
        )
        layout.addWidget(self.recent_list, 1)

    def set_recent(self, paths: List[str]) -> None:
        self.recent_list.clear()
        for path in paths:
            if path:
                self.recent_list.addItem(str(path))


class NewProjectPage(QtWidgets.QWidget):
    start_requested = QtCore.pyqtSignal(dict)
    back_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QtWidgets.QLabel("新建工程", self)
        font = title.font()
        font.setPointSize(font.pointSize() + 4)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        form = QtWidgets.QFormLayout()
        self.project_edit = QtWidgets.QLineEdit(self)
        self.project_edit.setPlaceholderText("必须是不存在的目录")
        form.addRow("工程目录", self._with_browse(self.project_edit, True))
        self.dataset_edit = QtWidgets.QLineEdit(self)
        self.dataset_edit.setPlaceholderText("完整 LabelMe 数据集目录")
        form.addRow("数据集目录", self._with_browse(self.dataset_edit, True))
        self.class_edit = QtWidgets.QLineEdit(self)
        self.class_edit.setPlaceholderText("class.txt")
        form.addRow("类别文件", self._with_browse(self.class_edit, False))
        self.task_combo = QtWidgets.QComboBox(self)
        self.task_combo.addItem("YOLO HBB（检测框）", config.TASK_HBB)
        self.task_combo.addItem("YOLO SEG（分割多边形）", config.TASK_SEG)
        form.addRow("训练任务", self.task_combo)
        layout.addLayout(form)
        layout.addWidget(
            QtWidgets.QLabel(
                "导入后会自动导出第 0 轮纯缺陷训练集（图片 + 同名 txt，"
                "不划分 train/val）。背景图只进入工程背景池。",
                self,
            )
        )
        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        buttons = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton("返回", self)
        back.clicked.connect(self.back_requested.emit)
        buttons.addWidget(back)
        buttons.addStretch(1)
        start = QtWidgets.QPushButton("导入并导出第 0 轮", self)
        start.clicked.connect(self._start)
        buttons.addWidget(start)
        layout.addLayout(buttons)

    def _with_browse(self, edit, directory=True):
        row = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        button = QtWidgets.QPushButton("浏览…", self)
        button.clicked.connect(
            lambda: self._browse(edit, directory)
        )
        layout.addWidget(button)
        return row

    def _browse(self, edit, directory):
        if directory:
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self, "选择目录", edit.text() or ""
            )
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "选择类别文件", edit.text() or "", "文本 (*.txt)"
            )
        if path:
            edit.setText(path)

    def _start(self) -> None:
        values = {
            "project_dir": self.project_edit.text().strip(),
            "dataset_dir": self.dataset_edit.text().strip(),
            "class_file": self.class_edit.text().strip(),
            "task": self.task_combo.currentData(),
        }
        missing = [
            label
            for key, label in (
                ("project_dir", "工程目录"),
                ("dataset_dir", "数据集目录"),
                ("class_file", "类别文件"),
            )
            if not values[key]
        ]
        if missing:
            self.status_label.setText("请填写：" + "、".join(missing))
            return
        self.start_requested.emit(values)


class DashboardPage(QtWidgets.QWidget):
    import_model_requested = QtCore.pyqtSignal()
    review_requested = QtCore.pyqtSignal()
    selection_requested = QtCore.pyqtSignal()
    open_folder_requested = QtCore.pyqtSignal()
    switch_requested = QtCore.pyqtSignal()
    open_export_requested = QtCore.pyqtSignal()
    settings_requested = QtCore.pyqtSignal()
    round0_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        self.title_label = QtWidgets.QLabel("", self)
        font = self.title_label.font()
        font.setPointSize(font.pointSize() + 4)
        font.setBold(True)
        self.title_label.setFont(font)
        layout.addWidget(self.title_label)
        self.path_label = QtWidgets.QLabel("", self)
        self.path_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.path_label)
        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.stats_label = QtWidgets.QLabel("", self)
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)
        row = QtWidgets.QHBoxLayout()
        self.import_button = QtWidgets.QPushButton("导入 ONNX 模型", self)
        self.import_button.clicked.connect(self.import_model_requested.emit)
        self.review_button = QtWidgets.QPushButton("开始推理背景池", self)
        self.review_button.clicked.connect(self.review_requested.emit)
        self.selection_button = QtWidgets.QPushButton("去重与抽取", self)
        self.selection_button.clicked.connect(self.selection_requested.emit)
        self.export_button = QtWidgets.QPushButton("打开训练集目录", self)
        self.export_button.clicked.connect(self.open_export_requested.emit)
        self.round0_button = QtWidgets.QPushButton("重试第 0 轮导出", self)
        self.round0_button.clicked.connect(self.round0_requested.emit)
        row.addWidget(self.import_button)
        row.addWidget(self.review_button)
        row.addWidget(self.selection_button)
        row.addWidget(self.export_button)
        row.addWidget(self.round0_button)
        layout.addLayout(row)
        lower = QtWidgets.QHBoxLayout()
        open_button = QtWidgets.QPushButton("打开工程目录", self)
        open_button.clicked.connect(self.open_folder_requested.emit)
        switch_button = QtWidgets.QPushButton("切换工程", self)
        switch_button.clicked.connect(self.switch_requested.emit)
        settings_button = QtWidgets.QPushButton("工程设置", self)
        settings_button.clicked.connect(self.settings_requested.emit)
        lower.addWidget(open_button)
        lower.addWidget(settings_button)
        lower.addWidget(switch_button)
        lower.addStretch(1)
        layout.addLayout(lower)
        layout.addWidget(QtWidgets.QLabel("轮次：", self))
        self.rounds_table = QtWidgets.QTableWidget(0, 5, self)
        self.rounds_table.setHorizontalHeaderLabels(
            ["轮次", "类型", "训练集目录", "模型", "时间"]
        )
        self.rounds_table.horizontalHeader().setStretchLastSection(True)
        self.rounds_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.rounds_table, 1)
        layout.addWidget(QtWidgets.QLabel("模型：", self))
        self.models_table = QtWidgets.QTableWidget(0, 5, self)
        self.models_table.setHorizontalHeaderLabels(
            ["模型", "任务", "SHA", "训练轮次", "导入时间"]
        )
        self.models_table.horizontalHeader().setStretchLastSection(True)
        self.models_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.models_table, 1)
        self.project = None
        self._latest_export = ""

    def set_project(self, project, review_exists: bool = False) -> None:
        self.project = project
        self.title_label.setText(project.data.get("name") or "工程")
        self.path_label.setText(project.root)
        status = project.status
        self.status_label.setText(
            "状态：%s" % STATUS_TEXT.get(status, status)
        )
        registry = BackgroundRegistry(project.root).load()
        counts = registry.counts()
        total = len(dataset.iter_image_relpaths(project.dataset_dir))
        labeled = max(
            0,
            total
            - counts["pool"]
            - counts["selected"]
            - counts["excluded"],
        )
        self.stats_label.setText(
            "图片总数 %d｜带标签 %d｜背景池 %d（已审 %d）｜已选背景 %d｜"
            "已升级 %d｜已排除 %d"
            % (
                total,
                labeled,
                counts["pool"],
                sum(
                    1
                    for relpath in registry.pool()
                    if (registry.get(relpath) or {}).get("review_status")
                    == "reviewed"
                ),
                counts["selected"],
                counts["promoted"],
                counts["excluded"],
            )
        )
        model = project.active_model()
        if model:
            self.status_label.setText(
                self.status_label.text()
                + "｜active model：%s（%s）"
                % (model.get("id"), model.get("task"))
            )
        else:
            self.status_label.setText(
                self.status_label.text() + "｜尚未导入模型"
            )
        self.review_button.setText(
            "继续审查" if review_exists else "开始推理背景池"
        )
        self.review_button.setEnabled(
            bool(model) and (counts["pool"] > 0 or review_exists)
        )
        self.selection_button.setEnabled(bool(review_exists))
        self._latest_export = ""
        for item in reversed(project.data.get("rounds") or []):
            export_dir = str(item.get("export_dir") or "")
            if export_dir:
                self._latest_export = export_dir
                break
        self.export_button.setEnabled(bool(self._latest_export))
        self.round0_button.setVisible(not bool(project.data.get("rounds")))
        self._fill_rounds(project)
        self._fill_models(project)

    def _fill_rounds(self, project) -> None:
        rounds = project.data.get("rounds") or []
        self.rounds_table.setRowCount(len(rounds))
        for row, item in enumerate(reversed(rounds)):
            values = [
                str(item.get("id")),
                str(item.get("kind")),
                str(item.get("export_dir")),
                str(item.get("model_id") or ""),
                str(item.get("created_at") or ""),
            ]
            for column, value in enumerate(values):
                self.rounds_table.setItem(
                    row, column, QtWidgets.QTableWidgetItem(value)
                )
        self.rounds_table.resizeColumnsToContents()

    def _fill_models(self, project) -> None:
        models = project.data.get("models") or []
        active = project.active_model_id
        self.models_table.setRowCount(len(models))
        for row, item in enumerate(reversed(models)):
            values = [
                str(item.get("id")),
                str(item.get("task")),
                str(item.get("sha256") or "")[:12],
                str(item.get("trained_on_round") or ""),
                str(item.get("imported_at") or ""),
            ]
            for column, value in enumerate(values):
                text = value
                if column == 0 and item.get("id") == active:
                    text = "● " + text
                self.models_table.setItem(
                    row, column, QtWidgets.QTableWidgetItem(text)
                )
        self.models_table.resizeColumnsToContents()

    def latest_export(self) -> str:
        return self._latest_export
