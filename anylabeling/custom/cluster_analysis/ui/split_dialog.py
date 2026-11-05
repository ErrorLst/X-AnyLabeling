"""Modal train/val split dialog of the cluster analysis result page.

The dialog only edits the three ratio inputs and previews the pure plan
of split_export; it never writes a file.  The result page opens it, and
the main window asks for the archive path after the user accepts a
valid preview.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Set

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import split_export
from .. import types

__all__ = ["SplitDialog", "TITLE"]

TITLE = "拆分训练/验证集（YOLO 检测）"
TARGET_LABEL = "目标验证集比例"
MIN_LABEL = "验证集比例下限"
MAX_LABEL = "验证集比例上限"
EXPORT_TEXT = "拆分并导出..."
CLASSES_LABEL = "类别文件（必填）"
CLASSES_HINT = (
    "必填：按文件行号作为 YOLO 类别 ID（第 1 行=0），"
    "文件每行一个类别、不能有空行或重复；数据集中的标签必须"
    "全部包含在该文件里，文件可含额外类别；导出 zip 会写入"
    "同顺序的 class.txt。也可以直接把文件拖入输入框。"
)
RULE_HINT = (
    "重复组整体只进一边；存在重复组时训练/验证各至少 1 组；"
    "每个含 >= 2 张图的簇两边各至少 1 张；"
    "单图簇 / 未聚类图片最后按目标比例随机补位；"
    "最终验证集占比必须落在下限与上限之间。"
)
NO_RESULT = "没有可拆分的分析结果"
INVALID_PREVIEW = "请先修正参数后查看拆分预览。"


def _seed_of(result: Any) -> int:
    """Return the analysis seed, falling back to the export default."""

    config = getattr(result, "config", None)
    analysis = getattr(config, "analysis", None)
    value = getattr(analysis, "seed", split_export.DEFAULT_SEED)
    try:
        seed = int(value)
    except (TypeError, ValueError):
        seed = split_export.DEFAULT_SEED
    return max(0, seed)


def _percent_spin(
    value: float, parent: Optional[QtWidgets.QWidget] = None
) -> QtWidgets.QDoubleSpinBox:
    """Return one configured percentage spin box."""

    spin = QtWidgets.QDoubleSpinBox(parent)
    spin.setRange(0.1, 99.9)
    spin.setDecimals(1)
    spin.setSingleStep(1.0)
    spin.setSuffix(" %")
    spin.setValue(float(value))
    return spin


class _ClassFileEdit(QtWidgets.QLineEdit):
    """Line edit that accepts one class file dragged from a file manager."""

    def __init__(
        self, parent: Optional[QtWidgets.QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    @staticmethod
    def _dropped_path(mime: Optional[QtCore.QMimeData]) -> str:
        """Return the path when exactly one local regular file is dropped."""

        if mime is None or not mime.hasUrls():
            return ""
        urls = mime.urls()
        if len(urls) != 1:
            return ""
        url = urls[0]
        if not url.isLocalFile():
            return ""
        path = os.path.normpath(url.toLocalFile())
        return path if os.path.isfile(path) else ""

    def dragEnterEvent(  # noqa: N802 - Qt override name
        self, event: QtGui.QDragEnterEvent
    ) -> None:
        """Accept dragging one local file into the input."""

        if self._dropped_path(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(  # noqa: N802 - Qt override name
        self, event: QtGui.QDragMoveEvent
    ) -> None:
        """Keep accepting the drag while the file is over the input."""

        if self._dropped_path(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(  # noqa: N802 - Qt override name
        self, event: QtGui.QDropEvent
    ) -> None:
        """Put the dropped class file path into the input."""

        path = self._dropped_path(event.mimeData())
        if not path:
            event.ignore()
            return
        self.setText(path)
        event.acceptProposedAction()


class SplitDialog(QtWidgets.QDialog):
    """Modal editor and preview of one train/val split."""

    def __init__(
        self,
        result: Optional[types.ClusterResult],
        marked: Optional[Set[str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr(TITLE))
        self.setModal(True)
        self.setMinimumWidth(640)
        self._result = result
        self._marked = set(marked or ())
        self._seed = _seed_of(result)
        self._plan: Optional[split_export.SplitPlan] = None
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._refresh_preview)
        self._build_ui()
        self._refresh_preview()

    def _build_ui(self) -> None:
        """Create the inputs, the preview and the button box."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        intro = QtWidgets.QLabel(
            self.tr(
                "按重复组和聚类拆分本次分析覆盖的图片，"
                "导出可直接用于 YOLO 检测训练的 zip。"
                "已标记删除的图片不参与。"
            ),
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )
        self.target_spin = _percent_spin(
            split_export.DEFAULT_TARGET_RATIO * 100.0, self
        )
        self.min_spin = _percent_spin(
            split_export.DEFAULT_MIN_RATIO * 100.0, self
        )
        self.max_spin = _percent_spin(
            split_export.DEFAULT_MAX_RATIO * 100.0, self
        )
        self.target_spin.setToolTip(
            self.tr("分配时尽量靠近的实际验证集占比；不要求精确相等")
        )
        self.min_spin.setToolTip(
            self.tr("最终实际验证集占比不得低于该值")
        )
        self.max_spin.setToolTip(
            self.tr("最终实际验证集占比不得高于该值；超出即拒绝导出")
        )
        form.addRow(self.tr(TARGET_LABEL), self.target_spin)
        form.addRow(self.tr(MIN_LABEL), self.min_spin)
        form.addRow(self.tr(MAX_LABEL), self.max_spin)

        self.classes_edit = _ClassFileEdit(self)
        self.classes_edit.setPlaceholderText(
            self.tr("请选择类别文件，或把文件拖到这里")
        )
        self.classes_edit.setClearButtonEnabled(True)
        self.classes_edit.setToolTip(self.tr(CLASSES_HINT))
        self.classes_button = QtWidgets.QPushButton(
            self.tr("选择..."), self
        )
        self.classes_button.clicked.connect(
            self._browse_classes_file
        )
        classes_row = QtWidgets.QWidget(self)
        classes_layout = QtWidgets.QHBoxLayout(classes_row)
        classes_layout.setContentsMargins(0, 0, 0, 0)
        classes_layout.setSpacing(6)
        classes_layout.addWidget(self.classes_edit, 1)
        classes_layout.addWidget(self.classes_button)
        form.addRow(self.tr(CLASSES_LABEL), classes_row)
        layout.addLayout(form)
        for spin in (
            self.target_spin,
            self.min_spin,
            self.max_spin,
        ):
            spin.valueChanged.connect(self._schedule_refresh)
        self.classes_edit.textChanged.connect(self._schedule_refresh)

        rule = QtWidgets.QLabel(self.tr(RULE_HINT), self)
        rule.setWordWrap(True)
        rule.setStyleSheet("color: #5f6368;")
        layout.addWidget(rule)

        preview_frame = QtWidgets.QFrame(self)
        preview_frame.setFrameShape(
            QtWidgets.QFrame.Shape.StyledPanel
        )
        preview_layout = QtWidgets.QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(10, 8, 10, 8)
        self.preview_label = QtWidgets.QLabel("", preview_frame)
        self.preview_label.setWordWrap(True)
        self.preview_label.setTextFormat(
            QtCore.Qt.TextFormat.PlainText
        )
        self.preview_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignTop
            | QtCore.Qt.AlignmentFlag.AlignLeft
        )
        preview_layout.addWidget(self.preview_label)
        layout.addWidget(preview_frame, 1)

        self.error_label = QtWidgets.QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #c62828;")
        layout.addWidget(self.error_label)

        self.warning_label = QtWidgets.QLabel("", self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #8a5a00;")
        layout.addWidget(self.warning_label)

        self.button_box = QtWidgets.QDialogButtonBox(self)
        self.button_box.setOrientation(
            QtCore.Qt.Orientation.Horizontal
        )
        self.export_button = self.button_box.addButton(
            self.tr(EXPORT_TEXT),
            QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.cancel_button = self.button_box.addButton(
            self.tr("取消"),
            QtWidgets.QDialogButtonBox.ButtonRole.RejectRole,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    def _schedule_refresh(self, *_args: object) -> None:
        """Debounce frequent parameter changes."""

        self._plan = None
        self.export_button.setEnabled(False)
        self._timer.start()

    def _browse_classes_file(self) -> None:
        """Ask for the mandatory class list file."""

        start = self.classes_edit.text().strip()
        if not start:
            start = self._dataset_dir()
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("选择类别文件"),
            start,
            self.tr("文本文件 (*.txt);;所有文件 (*)"),
        )
        if path:
            self.classes_edit.setText(path)

    def _dataset_dir(self) -> str:
        """Return the dataset directory of the result, if known."""

        dataset = getattr(self._result, "dataset", None)
        return str(getattr(dataset, "dataset_dir", "") or "")

    def options(self) -> split_export.SplitOptions:
        """Return the ratio snapshot of the three spin boxes."""

        return split_export.SplitOptions(
            val_ratio=round(
                float(self.target_spin.value()) / 100.0, 4
            ),
            min_ratio=round(
                float(self.min_spin.value()) / 100.0, 4
            ),
            max_ratio=round(
                float(self.max_spin.value()) / 100.0, 4
            ),
            seed=int(self._seed),
            classes_file=self.classes_edit.text().strip(),
        )

    def plan(self) -> Optional[split_export.SplitPlan]:
        """Return the last valid plan, or None when refused."""

        return self._plan

    def _refresh_preview(self) -> None:
        """Rebuild the preview from the current values."""

        self._plan = None
        self.error_label.setText("")
        self.warning_label.setText("")
        self.export_button.setEnabled(False)
        if self._result is None:
            self.preview_label.setText(self.tr(NO_RESULT))
            self.error_label.setText(self.tr(NO_RESULT))
            return
        options = self.options()
        problems = split_export.validate_split_options(options)
        if problems:
            self.preview_label.setText(self.tr(INVALID_PREVIEW))
            self.error_label.setText("；".join(problems))
            return
        try:
            plan = split_export.build_split_plan(
                self._result, self._marked, options
            )
        except split_export.SplitRefused as error:
            self.preview_label.setText(self.tr(INVALID_PREVIEW))
            self.error_label.setText(str(error))
            return
        except ValueError as error:
            self.preview_label.setText(self.tr(INVALID_PREVIEW))
            self.error_label.setText(str(error))
            return
        except Exception as error:  # noqa: BLE001 - preview must not crash
            self.preview_label.setText(self.tr(INVALID_PREVIEW))
            self.error_label.setText(
                "无法生成拆分预览：{}".format(error)
            )
            return
        self._plan = plan
        self.preview_label.setText(self._preview_text(plan))
        if plan.warnings:
            self.warning_label.setText(
                "；".join(str(item) for item in plan.warnings)
            )
        self.export_button.setEnabled(True)

    def _preview_text(self, plan: split_export.SplitPlan) -> str:
        """Return the multiline preview of one valid plan."""

        stats = plan.stats
        lines = [
            "候选图片：{} 张（目标 {} / 背景 {}）".format(
                stats.total_images,
                stats.object_images,
                stats.background_images,
            ),
            "已标记删除：{} 张不参与；缺失图片：{} 张跳过".format(
                stats.marked_images, stats.missing_images
            ),
        ]
        if stats.duplicate_groups:
            lines.append(
                "重复组：{} 个 / {} 张（训练 {} 张，验证 {} 张）"
                .format(
                    stats.duplicate_groups,
                    stats.duplicate_images,
                    stats.duplicate_train_images,
                    stats.duplicate_val_images,
                )
            )
        else:
            lines.append("重复组：0 个（跳过该阶段）")
        lines.append(
            "多图簇：{} 个 / {} 张（训练 {} 张，验证 {} 张）"
            .format(
                stats.multi_clusters,
                stats.cluster_images,
                stats.cluster_train_images,
                stats.cluster_val_images,
            )
        )
        lines.append(
            "单图簇：{} 个；未聚类：{} 张；单图池共 {} 张"
            "（训练 {} / 验证 {}，最后补位）"
            .format(
                stats.singleton_clusters,
                stats.unclustered_images,
                stats.deferred_images,
                stats.deferred_train_images,
                stats.deferred_val_images,
            )
        )
        lines.append("")
        lines.append(
            "最终：训练 {} 张 / 验证 {} 张"
            "（验证占比 {:.1%}；目标 {:.1%}；允许 {:.1%}–{:.1%}）"
            .format(
                plan.train_count,
                plan.val_count,
                plan.val_ratio,
                plan.target_ratio,
                plan.options.min_ratio,
                plan.options.max_ratio,
            )
        )
        lines.append(
            "类别：{} 个（来自类别文件）；目标框：训练 {} / 验证 {}"
            .format(
                len(plan.classes),
                plan.train_boxes,
                plan.val_boxes,
            )
        )
        lines.append("随机种子：{}".format(plan.options.seed))
        return chr(10).join(lines)

    def accept(self) -> None:
        """Accept only a valid preview."""

        if self._plan is None:
            return
        super().accept()
