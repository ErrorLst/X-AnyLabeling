"""DINO dedup and ratio/count selection page."""

from __future__ import annotations

import os.path as osp
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtWidgets

from .. import config, dataset
from ..registry import BackgroundRegistry
from ..types import DedupGroup, SelectionPlan

__all__ = ["SelectionPage"]


class SelectionPage(QtWidgets.QWidget):
    compute_requested = QtCore.pyqtSignal(float, bool)
    draw_requested = QtCore.pyqtSignal(str, float, int, int)
    export_requested = QtCore.pyqtSignal()
    back_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        self.project = None
        self.round_id = 0
        self.groups: List[DedupGroup] = []
        self.plan: Optional[SelectionPlan] = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QtWidgets.QLabel("去重与抽取背景", self)
        font = title.font()
        font.setPointSize(font.pointSize() + 2)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        self.summary_label = QtWidgets.QLabel("", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        options = QtWidgets.QGroupBox("DINO 去重", self)
        options_layout = QtWidgets.QHBoxLayout(options)
        options_layout.addWidget(QtWidgets.QLabel("相似度阈值", options))
        self.threshold_spin = QtWidgets.QDoubleSpinBox(options)
        self.threshold_spin.setRange(0.50, 0.999)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setSingleStep(0.005)
        self.threshold_spin.setValue(config.DEDUP_THRESHOLD)
        options_layout.addWidget(self.threshold_spin)
        self.same_class_check = QtWidgets.QCheckBox("仅同类去重", options)
        self.same_class_check.setChecked(True)
        options_layout.addWidget(self.same_class_check)
        self.compute_button = QtWidgets.QPushButton("提取特征并去重", options)
        self.compute_button.clicked.connect(self._compute)
        options_layout.addWidget(self.compute_button)
        options_layout.addStretch(1)
        layout.addWidget(options)
        select = QtWidgets.QGroupBox("抽取", self)
        select_layout = QtWidgets.QHBoxLayout(select)
        self.mode_combo = QtWidgets.QComboBox(select)
        self.mode_combo.addItem("按比例", config.SELECTION_RATIO_MODE)
        self.mode_combo.addItem("按固定数量", config.SELECTION_COUNT_MODE)
        select_layout.addWidget(self.mode_combo)
        self.ratio_spin = QtWidgets.QDoubleSpinBox(select)
        self.ratio_spin.setRange(0.0, 1.0)
        self.ratio_spin.setDecimals(2)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setValue(config.SELECTION_RATIO)
        select_layout.addWidget(self.ratio_spin)
        self.count_spin = QtWidgets.QSpinBox(select)
        self.count_spin.setRange(0, 100000)
        self.count_spin.setValue(config.SELECTION_COUNT)
        select_layout.addWidget(self.count_spin)
        self.seed_spin = QtWidgets.QSpinBox(select)
        self.seed_spin.setRange(0, 2 ** 31 - 1)
        self.seed_spin.setValue(config.SELECTION_SEED)
        select_layout.addWidget(QtWidgets.QLabel("seed", select))
        select_layout.addWidget(self.seed_spin)
        self.draw_button = QtWidgets.QPushButton("抽取", select)
        self.draw_button.clicked.connect(self._draw)
        select_layout.addWidget(self.draw_button)
        select_layout.addStretch(1)
        layout.addWidget(select)
        self.groups_table = QtWidgets.QTableWidget(0, 5, self)
        self.groups_table.setHorizontalHeaderLabels(
            ["组号", "类别", "成员数", "代表图", "相似度"]
        )
        self.groups_table.horizontalHeader().setStretchLastSection(True)
        self.groups_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.groups_table, 1)
        self.candidates_table = QtWidgets.QTableWidget(0, 3, self)
        self.candidates_table.setHorizontalHeaderLabels(
            ["加入", "候选背景图片", "组号"]
        )
        self.candidates_table.horizontalHeader().setStretchLastSection(True)
        self.candidates_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.candidates_table, 1)
        self.candidates_table.itemChanged.connect(
            lambda _item: self.update_summary()
        )
        self.selection_label = QtWidgets.QLabel("", self)
        self.selection_label.setWordWrap(True)
        layout.addWidget(self.selection_label)
        row = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton("上一步：审查", self)
        back.clicked.connect(self.back_requested.emit)
        row.addWidget(back)
        row.addStretch(1)
        self.export_button = QtWidgets.QPushButton("导出本轮训练集", self)
        self.export_button.clicked.connect(self.export_requested.emit)
        row.addWidget(self.export_button)
        layout.addLayout(row)

    def set_context(self, project, round_id: int) -> None:
        self.project = project
        self.round_id = int(round_id)
        self.groups = []
        self.plan = None
        self.groups_table.setRowCount(0)
        self.candidates_table.setRowCount(0)
        settings = project.settings
        self.threshold_spin.setValue(
            float(settings.get("dedup_threshold") or config.DEDUP_THRESHOLD)
        )
        self.same_class_check.setChecked(
            bool(settings.get("dedup_same_class", True))
        )
        mode = str(settings.get("selection_mode") or config.SELECTION_RATIO_MODE)
        index = self.mode_combo.findData(mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)
        self.ratio_spin.setValue(
            float(settings.get("selection_ratio") or config.SELECTION_RATIO)
        )
        self.count_spin.setValue(
            int(settings.get("selection_count") or config.SELECTION_COUNT)
        )
        self.seed_spin.setValue(
            int(settings.get("selection_seed") or config.SELECTION_SEED)
        )
        self.update_summary()

    def update_summary(self) -> None:
        if self.project is None:
            return
        registry = BackgroundRegistry(self.project.root).load()
        counts = registry.counts()
        total = len(dataset.iter_image_relpaths(self.project.dataset_dir))
        labeled = max(
            0,
            total
            - counts["pool"]
            - counts["selected"]
            - counts["excluded"],
        )
        selected = counts["selected"]
        self.summary_label.setText(
            "原始/已升级带标签 %d｜已选背景 %d｜背景池剩余 %d｜"
            "本轮候选图片 %d｜勾选新增 %d"
            % (
                labeled,
                selected,
                counts["pool"],
                len(self._candidate_relpaths()),
                len(self.checked_candidates()),
            )
        )
        self.export_button.setEnabled(
            labeled + selected + len(self.checked_candidates()) > 0
        )

    def _compute(self) -> None:
        self.compute_requested.emit(
            float(self.threshold_spin.value()),
            bool(self.same_class_check.isChecked()),
        )

    def _draw(self) -> None:
        self.draw_requested.emit(
            str(self.mode_combo.currentData()),
            float(self.ratio_spin.value()),
            int(self.count_spin.value()),
            int(self.seed_spin.value()),
        )

    def set_groups(self, groups: List[DedupGroup]) -> None:
        self.groups = list(groups)
        self.groups_table.setRowCount(len(groups))
        for row, group in enumerate(groups):
            values = [
                str(group.group_id),
                group.label,
                str(len(group.members)),
                group.relpath,
                "%.3f ~ %.3f" % (group.min_sim, group.max_sim),
            ]
            for column, value in enumerate(values):
                self.groups_table.setItem(
                    row, column, QtWidgets.QTableWidgetItem(value)
                )
        self.groups_table.resizeColumnsToContents()
        candidates = self._candidate_relpaths()
        self.candidates_table.setRowCount(len(candidates))
        for row, relpath in enumerate(candidates):
            check = QtWidgets.QTableWidgetItem("")
            check.setFlags(
                QtCore.Qt.ItemFlag.ItemIsUserCheckable
                | QtCore.Qt.ItemFlag.ItemIsEnabled
            )
            check.setCheckState(QtCore.Qt.CheckState.Unchecked)
            self.candidates_table.setItem(row, 0, check)
            self.candidates_table.setItem(
                row, 1, QtWidgets.QTableWidgetItem(relpath)
            )
            group_ids = [
                str(group.group_id)
                for group in self.groups
                if group.relpath == relpath
            ]
            self.candidates_table.setItem(
                row, 2, QtWidgets.QTableWidgetItem(",".join(group_ids))
            )
        self.candidates_table.resizeColumnsToContents()
        self.update_summary()

    def _candidate_relpaths(self) -> List[str]:
        return sorted(
            {group.relpath for group in self.groups},
            key=config.natural_key,
        )

    def checked_candidates(self) -> List[str]:
        result = []
        for row in range(self.candidates_table.rowCount()):
            item = self.candidates_table.item(row, 0)
            path_item = self.candidates_table.item(row, 1)
            if (
                item is not None
                and item.checkState() == QtCore.Qt.CheckState.Checked
                and path_item is not None
            ):
                result.append(path_item.text())
        return result

    def set_plan(self, plan: SelectionPlan) -> None:
        self.plan = plan
        wanted = set(plan.selected)
        for row in range(self.candidates_table.rowCount()):
            path_item = self.candidates_table.item(row, 1)
            check = self.candidates_table.item(row, 0)
            if path_item is None or check is None:
                continue
            check.setCheckState(
                QtCore.Qt.CheckState.Checked
                if path_item.text() in wanted
                else QtCore.Qt.CheckState.Unchecked
            )
        self.update_summary()
        self.selection_label.setText(
            "模式 %s｜值 %s｜seed %d｜池 %d｜抽中 %d"
            % (
                plan.mode,
                str(plan.value),
                plan.seed,
                len(plan.pool),
                len(plan.selected),
            )
        )

    def set_busy(self, busy: bool) -> None:
        for widget in (
            self.compute_button,
            self.draw_button,
            self.export_button,
            self.mode_combo,
            self.ratio_spin,
            self.count_spin,
            self.seed_spin,
            self.threshold_spin,
            self.same_class_check,
        ):
            widget.setEnabled(not busy)
