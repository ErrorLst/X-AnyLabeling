"""Generic progress page used by import, inference, dedup and export."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6 import QtCore, QtWidgets

__all__ = ["ProgressPage", "CANCEL_MESSAGE"]

CANCEL_MESSAGE = "正在结束…"


class ProgressPage(QtWidgets.QWidget):
    cancel_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        self.title_label = QtWidgets.QLabel("", self)
        font = self.title_label.font()
        font.setPointSize(font.pointSize() + 2)
        font.setBold(True)
        self.title_label.setFont(font)
        layout.addWidget(self.title_label)
        self.bar = QtWidgets.QProgressBar(self)
        self.bar.setRange(0, 1)
        layout.addWidget(self.bar)
        self.message_label = QtWidgets.QLabel("", self)
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)
        self.log = QtWidgets.QPlainTextEdit(self)
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.cancel_button = QtWidgets.QPushButton("取消", self)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        self._last_message = ""

    def reset(self, title: str) -> None:
        self.title_label.setText(title)
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.message_label.setText("")
        self.log.clear()
        self.cancel_button.setEnabled(True)
        self._last_message = ""

    def set_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        self.bar.setRange(0, max(int(total), 1))
        self.bar.setValue(max(0, int(done)))
        self.message_label.setText(message or "")
        line = "[%s] %s" % (stage, message)
        if line != self._last_message and message:
            self.log.appendPlainText(line)
            self._last_message = line

    def show_ending(self) -> None:
        self.message_label.setText(CANCEL_MESSAGE)
        self.cancel_button.setEnabled(False)
