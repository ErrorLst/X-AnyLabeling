"""Single-page window of the target inference tool."""

from __future__ import annotations

import os
import os.path as osp
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import config, dataset, exporter
from ..workers import RunWorker
from .path_edit import PathDropLineEdit

__all__ = ["TargetInferenceDialog"]

WINDOW_TITLE = config.WINDOW_TITLE
SETTINGS_PREFIX = "custom/target_inference/"


class TargetInferenceDialog(QtWidgets.QDialog):
    """Pick model, classes, data and filters, then copy hits out."""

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
        self.resize(920, 820)
        self.setMinimumSize(800, 700)
        self._parent_widget = parent
        self._settings = QtCore.QSettings("anylabeling", "anylabeling")
        self._worker = None
        self._last_output = ""
        self._last_message = ""
        self._loaded_class_file = ""
        self._build_ui()
        self._load_settings()

    # ------------------------------------------------------------ layout
    def _row(self, edit, slot):
        box = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        button = QtWidgets.QPushButton("浏览…", self)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return box

    def _class_panel(self):
        box = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        self.class_list = QtWidgets.QListWidget(self)
        self.class_list.setMaximumHeight(150)
        layout.addWidget(self.class_list)
        row = QtWidgets.QHBoxLayout()
        self.select_all_button = QtWidgets.QPushButton("全选", self)
        self.select_all_button.clicked.connect(
            lambda: self._set_all_classes(True)
        )
        self.select_none_button = QtWidgets.QPushButton("全不选", self)
        self.select_none_button.clicked.connect(
            lambda: self._set_all_classes(False)
        )
        row.addWidget(self.select_all_button)
        row.addWidget(self.select_none_button)
        row.addStretch(1)
        layout.addLayout(row)
        return box

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        title = QtWidgets.QLabel("目标推理筛选", self)
        font = title.font()
        font.setPointSize(font.pointSize() + 4)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        hint = QtWidgets.QLabel(
            "对数据目录中匹配文件正则的图片执行 ONNX 推理；"
            "只输出得分 >= 阈值（含等于）且分类被勾选的命中图片，"
            "连同生成的 LabelMe json 复制到输出目录。源数据不会被修改。",
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QtWidgets.QFormLayout()
        form.setSpacing(8)
        self.dataset_edit = PathDropLineEdit("dir", self)
        self.dataset_edit.setPlaceholderText(
            "LabelMe 数据集或普通图片目录（可拖入）"
        )
        self.dataset_edit.pathDropped.connect(self._dataset_dropped)
        form.addRow(
            "数据目录", self._row(self.dataset_edit, self._browse_dataset)
        )
        self.pattern_edit = QtWidgets.QLineEdit(self)
        self.pattern_edit.setPlaceholderText(
            "留空=全部；例如 ^train/.*[.]jpg$"
        )
        form.addRow("文件过滤（正则）", self.pattern_edit)
        self.model_edit = PathDropLineEdit("file", self)
        self.model_edit.setPlaceholderText(
            "训练后导出的 model.onnx（可拖入）"
        )
        form.addRow(
            "ONNX 模型", self._row(self.model_edit, self._browse_model)
        )
        self.class_edit = PathDropLineEdit("file", self)
        self.class_edit.setPlaceholderText("class.txt（可拖入）")
        self.class_edit.editingFinished.connect(self._reload_classes)
        self.class_edit.pathDropped.connect(
            lambda _path: self._reload_classes()
        )
        form.addRow(
            "分类表", self._row(self.class_edit, self._browse_class)
        )
        self.threshold_spin = QtWidgets.QDoubleSpinBox(self)
        self.threshold_spin.setRange(
            config.MIN_THRESHOLD, config.MAX_THRESHOLD
        )
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(config.DEFAULT_THRESHOLD)
        form.addRow("得分阈值（>=，含等于）", self.threshold_spin)
        form.addRow("分类筛选", self._class_panel())
        self.output_edit = PathDropLineEdit("dir", self)
        self.output_edit.setPlaceholderText(
            "留空时建议生成到数据目录同级（可拖入）"
        )
        form.addRow(
            "输出目录", self._row(self.output_edit, self._browse_output)
        )
        layout.addLayout(form)

        self.progress = QtWidgets.QProgressBar(self)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.log = QtWidgets.QPlainTextEdit(self)
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        self.log.setPlaceholderText("运行日志")
        layout.addWidget(self.log, 1)

        buttons = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("打开输出目录", self)
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_folder)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        self.cancel_button = QtWidgets.QPushButton("取消", self)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        buttons.addWidget(self.cancel_button)
        self.start_button = QtWidgets.QPushButton("开始推理", self)
        self.start_button.clicked.connect(self._start)
        buttons.addWidget(self.start_button)
        close_button = QtWidgets.QPushButton("关闭", self)
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    # ------------------------------------------------------------ files
    def _browse_dataset(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择数据目录", self.dataset_edit.text() or ""
        )
        if path:
            self._set_dataset(path)

    def _dataset_dropped(self, path: str) -> None:
        self._set_dataset(path)

    def _set_dataset(self, path: str) -> None:
        self.dataset_edit.setText(path)
        if not self.output_edit.text().strip():
            self.output_edit.setText(
                exporter.suggest_output_dir(path)
            )

    def _browse_model(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择 ONNX 模型",
            self.model_edit.text() or "",
            "ONNX (*.onnx)",
        )
        if path:
            self.model_edit.setText(path)

    def _browse_class(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择分类表",
            self.class_edit.text() or "",
            "文本 (*.txt)",
        )
        if path:
            self.class_edit.setText(path)
            self._reload_classes()

    def _browse_output(self) -> None:
        default = self.output_edit.text().strip()
        if not default:
            data_dir = self.dataset_edit.text().strip()
            if data_dir:
                default = exporter.suggest_output_dir(data_dir)
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择输出目录", default
        )
        if path:
            self.output_edit.setText(path)

    # --------------------------------------------------------- classes
    def _reload_classes(self) -> bool:
        path = self.class_edit.text().strip()
        if not path:
            self.class_list.clear()
            self._loaded_class_file = ""
            return False
        if path == self._loaded_class_file:
            return True
        try:
            names = config.load_classes_file(path)
        except Exception as error:  # noqa: BLE001
            self.class_list.clear()
            self._loaded_class_file = ""
            self.status_label.setText(str(error))
            return False
        self.class_list.clear()
        for name in names:
            item = QtWidgets.QListWidgetItem(name, self.class_list)
            item.setFlags(
                item.flags()
                | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(QtCore.Qt.CheckState.Checked)
        self._loaded_class_file = path
        return True

    def _set_all_classes(self, checked: bool) -> None:
        state = (
            QtCore.Qt.CheckState.Checked
            if checked
            else QtCore.Qt.CheckState.Unchecked
        )
        for index in range(self.class_list.count()):
            self.class_list.item(index).setCheckState(state)

    def selected_classes(self) -> List[str]:
        result = []
        for index in range(self.class_list.count()):
            item = self.class_list.item(index)
            if item.checkState() == QtCore.Qt.CheckState.Checked:
                result.append(item.text())
        return result

    # --------------------------------------------------------- settings
    def _value(self, name: str, default: str = "") -> str:
        return str(self._settings.value(SETTINGS_PREFIX + name, default))

    def _load_settings(self) -> None:
        self.dataset_edit.setText(self._value("dataset"))
        self.pattern_edit.setText(self._value("file_pattern"))
        self.model_edit.setText(self._value("model"))
        class_file = self._value("class_file")
        self.class_edit.setText(class_file)
        self.output_edit.setText(self._value("output_dir"))
        try:
            threshold = float(self._value("threshold", ""))
        except ValueError:
            threshold = config.DEFAULT_THRESHOLD
        if config.MIN_THRESHOLD <= threshold <= config.MAX_THRESHOLD:
            self.threshold_spin.setValue(threshold)
        if class_file and osp.isfile(class_file):
            self._reload_classes()

    def _save_settings(self) -> None:
        for name, edit in (
            ("dataset", self.dataset_edit),
            ("file_pattern", self.pattern_edit),
            ("model", self.model_edit),
            ("class_file", self.class_edit),
            ("output_dir", self.output_edit),
        ):
            self._settings.setValue(
                SETTINGS_PREFIX + name, edit.text().strip()
            )
        self._settings.setValue(
            SETTINGS_PREFIX + "threshold", self.threshold_spin.value()
        )

    # ------------------------------------------------------------- run
    def _collect_values(self) -> Dict[str, Any]:
        dataset_dir = self.dataset_edit.text().strip()
        output = self.output_edit.text().strip()
        if not output and dataset_dir:
            output = exporter.suggest_output_dir(dataset_dir)
        return {
            "dataset_dir": dataset_dir,
            "file_pattern": self.pattern_edit.text().strip(),
            "model_path": self.model_edit.text().strip(),
            "class_file": self.class_edit.text().strip(),
            "threshold": float(self.threshold_spin.value()),
            "selected_classes": self.selected_classes(),
            "output_dir": output,
        }

    def _validate(self, values: Dict[str, Any]) -> str:
        if not values["dataset_dir"]:
            return "请选择数据目录"
        if not osp.isdir(values["dataset_dir"]):
            return "数据目录不存在：%s" % values["dataset_dir"]
        try:
            dataset.compile_file_pattern(values["file_pattern"])
        except Exception as error:  # noqa: BLE001
            return str(error)
        if not values["model_path"]:
            return "请选择 ONNX 模型"
        if not osp.isfile(values["model_path"]):
            return "模型文件不存在：%s" % values["model_path"]
        if osp.splitext(values["model_path"])[1].lower() != ".onnx":
            return "只支持 ONNX 模型"
        if not values["class_file"]:
            return "请选择分类表"
        if not osp.isfile(values["class_file"]):
            return "分类表不存在：%s" % values["class_file"]
        if not (
            config.MIN_THRESHOLD
            <= float(values["threshold"])
            <= config.MAX_THRESHOLD
        ):
            return "得分阈值必须在 %.2f~%.2f 之间" % (
                config.MIN_THRESHOLD,
                config.MAX_THRESHOLD,
            )
        if not values["selected_classes"]:
            return "至少勾选一个分类"
        output = values["output_dir"]
        if not output:
            return "请选择输出目录"
        target = osp.abspath(output)
        if config.is_relative_to(target, values["dataset_dir"]):
            return "输出目录不能是数据目录或其子目录"
        if osp.exists(target):
            if not osp.isdir(target):
                return "输出路径不是目录：%s" % target
            with os.scandir(target) as entries:
                non_empty = any(entries)
            if non_empty:
                return "输出目录非空，请选择空目录或新目录"
        return ""

    def _start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self.class_edit.text().strip() != self._loaded_class_file:
            self._reload_classes()
        values = self._collect_values()
        error = self._validate(values)
        if error:
            self.status_label.setText(error)
            return
        self._last_output = ""
        self._last_message = ""
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.log.clear()
        self.status_label.setText("开始…")
        self.open_button.setEnabled(False)
        self._set_running(True)
        worker = RunWorker(
            values["dataset_dir"],
            values["model_path"],
            values["class_file"],
            values["threshold"],
            values["selected_classes"],
            values["output_dir"],
            file_pattern=values["file_pattern"],
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _set_running(self, running: bool) -> None:
        for widget in (
            self.dataset_edit,
            self.pattern_edit,
            self.model_edit,
            self.class_edit,
            self.threshold_spin,
            self.class_list,
            self.select_all_button,
            self.select_none_button,
            self.output_edit,
            self.start_button,
        ):
            widget.setEnabled(not running)
        self.cancel_button.setEnabled(running)

    def _on_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        self.progress.setRange(0, max(int(total), 1))
        self.progress.setValue(max(0, int(done)))
        if message:
            self.status_label.setText(message)
            line = "[%s] %s" % (stage, message)
            if line != self._last_message:
                self.log.appendPlainText(line)
                self._last_message = line

    def _on_finished(self, result: Dict[str, Any]) -> None:
        self._set_running(False)
        self._worker = None
        self._save_settings()
        counts = result.get("counts") or {}
        output = str(result.get("output_dir") or "")
        summary = (
            "扫描 %(total)d 张（跳过 %(skipped)d），"
            "推理 %(inferred)d 张，命中 %(hit_images)d 张/"
            "%(targets)d 个目标"
        ) % counts
        if not counts:
            summary = "完成"
        self.status_label.setText(summary)
        self.log.appendPlainText(summary)
        device = str(result.get("device") or "cpu").upper()
        workers = int(result.get("workers") or 0)
        intra = int(result.get("intra_op_threads") or 0)
        self.log.appendPlainText(
            "设备：%s；并发：%dx%d" % (device, workers, intra)
        )
        for warning in result.get("warnings") or []:
            self.log.appendPlainText("警告：%s" % warning)
        errors = result.get("errors") or {}
        for relpath, message in list(errors.items())[:10]:
            self.log.appendPlainText("失败：%s：%s" % (relpath, message))
        if output:
            self._last_output = output
            self.open_button.setEnabled(True)
            self.log.appendPlainText("输出目录：%s" % output)
            self.status_label.setText(summary + "；输出：" + output)
        else:
            self.status_label.setText(
                summary + "；没有符合条件的目标，未创建输出目录"
            )

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self._worker = None
        self.status_label.setText("失败：%s" % message)
        self.log.appendPlainText("错误：%s" % message)
        QtWidgets.QMessageBox.critical(self, "推理失败", message)

    def _on_cancelled(self) -> None:
        self._set_running(False)
        self._worker = None
        self.status_label.setText("已取消，未创建输出目录")

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.cancel_button.setEnabled(False)
            self.status_label.setText("正在取消…")

    def _open_folder(self) -> None:
        if not self._last_output:
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(self._last_output)
        )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "任务正在运行",
                "请先取消或等待任务完成。",
            )
            event.ignore()
            return
        self._save_settings()
        event.accept()