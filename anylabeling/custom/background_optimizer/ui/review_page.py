"""Review table: the main window is the editor, this page is the queue."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import config
from ..types import ReviewImage, ReviewStoreData

__all__ = ["ReviewPage"]

STATUS_MAP = {
    "excluded": "已排除",
    "promoted": "已审·有漏标",
    "reviewed": "已审·全误报",
    "unreviewed": "未审",
}


class ReviewPage(QtWidgets.QWidget):
    open_requested = QtCore.pyqtSignal(str)
    all_fp_requested = QtCore.pyqtSignal(str)
    exclude_requested = QtCore.pyqtSignal(str)
    reset_requested = QtCore.pyqtSignal(str)
    refresh_requested = QtCore.pyqtSignal(str)
    selection_requested = QtCore.pyqtSignal()
    back_requested = QtCore.pyqtSignal()
    next_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        self.project = None
        self.round_id = 0
        self.data: Optional[ReviewStoreData] = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QtWidgets.QLabel("审查背景池", self)
        font = title.font()
        font.setPointSize(font.pointSize() + 2)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        self.hint = QtWidgets.QLabel(
            "选图后点“打开并编辑”，图片会在主窗口显示；在主窗口删除误报框、"
            "保留/编辑真实缺陷框，保存（Ctrl+S）后回到本窗口点“刷新”。"
            "“全部误报”不需要打开主窗口。",
            self,
        )
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.summary_label = QtWidgets.QLabel("", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.table = QtWidgets.QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(
            ["图片", "预测数", "状态", "漏标", "更新时间"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.doubleClicked.connect(
            lambda _index: self._emit_open()
        )
        layout.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("打开并编辑", self)
        self.open_button.clicked.connect(self._emit_open)
        self.fp_button = QtWidgets.QPushButton("全部误报", self)
        self.fp_button.clicked.connect(
            lambda: self._emit_for_current(self.all_fp_requested)
        )
        self.exclude_button = QtWidgets.QPushButton("排除本图", self)
        self.exclude_button.clicked.connect(
            lambda: self._emit_for_current(self.exclude_requested)
        )
        self.reset_button = QtWidgets.QPushButton("重置本图", self)
        self.reset_button.clicked.connect(
            lambda: self._emit_for_current(self.reset_requested)
        )
        self.refresh_button = QtWidgets.QPushButton("刷新", self)
        self.refresh_button.clicked.connect(
            lambda: self._emit_for_current(self.refresh_requested)
        )
        for button in (
            self.open_button,
            self.fp_button,
            self.exclude_button,
            self.reset_button,
            self.refresh_button,
        ):
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton("返回工程", self)
        back.clicked.connect(self.back_requested.emit)
        row2.addWidget(back)
        next_button = QtWidgets.QPushButton("下一张未审", self)
        next_button.clicked.connect(self._next_unreviewed)
        row2.addWidget(next_button)
        row2.addStretch(1)
        selection = QtWidgets.QPushButton("下一步：去重与抽取", self)
        selection.clicked.connect(self.selection_requested.emit)
        row2.addWidget(selection)
        layout.addLayout(row2)
        self._relpaths: List[str] = []

    def set_context(
        self,
        project,
        round_id: int,
        data: ReviewStoreData,
    ) -> None:
        self.project = project
        self.round_id = int(round_id)
        self.data = data
        self.refresh()

    def refresh(self, keep_relpath: str = "") -> None:
        if self.data is None:
            return
        current = keep_relpath or self.current_relpath()
        images = sorted(
            self.data.images.values(),
            key=lambda item: config.natural_key(item.relpath),
        )
        self.table.setRowCount(len(images))
        self._relpaths = []
        selected_row = -1
        for row, image in enumerate(images):
            self._relpaths.append(image.relpath)
            status = "unreviewed"
            if image.excluded:
                status = "excluded"
            elif image.reviewed and image.missed_shapes:
                status = "promoted"
            elif image.reviewed:
                status = "reviewed"
            values = [
                image.relpath,
                str(len(image.predictions)),
                STATUS_MAP.get(status, status),
                str(len(image.missed_shapes)),
                image.updated_at or "",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setData(
                    QtCore.Qt.ItemDataRole.UserRole, image.relpath
                )
                self.table.setItem(row, column, item)
            if image.relpath == current:
                selected_row = row
        if selected_row >= 0:
            self.table.selectRow(selected_row)
        self._update_summary(images)
        self._update_buttons()

    def _update_summary(self, images: List[ReviewImage]) -> None:
        reviewed = sum(1 for item in images if item.reviewed)
        promoted = sum(1 for item in images if item.missed_shapes)
        excluded = sum(1 for item in images if item.excluded)
        pending = len(images) - reviewed
        candidates = sum(1 for item in images if item.background_candidate)
        self.summary_label.setText(
            "有预测背景图 %d｜已审 %d｜未审 %d｜有漏标 %d｜全误报候选 %d"
            "｜已排除 %d"
            % (
                len(images),
                reviewed,
                pending,
                promoted,
                candidates,
                excluded,
            )
        )

    def _update_buttons(self) -> None:
        has = bool(self.current_relpath())
        for button in (
            self.open_button,
            self.fp_button,
            self.exclude_button,
            self.reset_button,
            self.refresh_button,
        ):
            button.setEnabled(has)

    def current_relpath(self) -> str:
        row = self.table.currentRow()
        if 0 <= row < len(self._relpaths):
            return self._relpaths[row]
        return ""

    def _emit_open(self) -> None:
        relpath = self.current_relpath()
        if relpath:
            self.open_requested.emit(relpath)

    def _emit_for_current(self, signal) -> None:
        relpath = self.current_relpath()
        if relpath:
            signal.emit(relpath)

    def _next_unreviewed(self) -> None:
        for row, relpath in enumerate(self._relpaths):
            image = self.data.images.get(relpath) if self.data else None
            if image is not None and not image.reviewed:
                self.table.selectRow(row)
                return
        self.next_requested.emit()
