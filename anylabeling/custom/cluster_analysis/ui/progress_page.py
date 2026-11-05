"""Progress page of the dataset cluster analysis window.

Five pipeline stages, a progress bar, an ETA line, a read-only log and
the single cancel button.  The page carries no business state: the
window feeds it through :meth:`set_progress` and friends.
"""

from __future__ import annotations

from typing import Any, Optional

from PyQt6 import QtCore, QtWidgets

__all__ = ["CANCEL_MESSAGE", "STAGE_LABELS", "STAGE_ORDER", "ProgressPage"]

STAGE_ORDER = ("scan", "model", "extract", "analyze", "finish")

STAGE_LABELS = {
    "scan": "① 扫描数据集 / Scan",
    "model": "② 模型就绪 / Model",
    "extract": "③ 特征提取 / Extract",
    "analyze": "④ 聚类分析 / Analyze",
    "finish": "⑤ 汇总 / Summary",
}

# A cancel is honoured at a batch boundary: a stage blocked in something
# it cannot interrupt (opening the ONNX session, for instance) keeps
# running for a moment, and the page says so.
CANCEL_MESSAGE = "正在结束…"


class ProgressPage(QtWidgets.QWidget):
    """Show the five pipeline stages with progress, ETA and a log."""

    cancel_requested = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[Any] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.stage_labels = {}
        for key in STAGE_ORDER:
            label = QtWidgets.QLabel(self.tr(STAGE_LABELS[key]))
            self.stage_labels[key] = label
            layout.addWidget(label)

        self.bar = QtWidgets.QProgressBar(self)
        self.bar.setRange(0, 1)
        layout.addWidget(self.bar)

        self.message_label = QtWidgets.QLabel("", self)
        layout.addWidget(self.message_label)

        self.eta_label = QtWidgets.QLabel("", self)
        layout.addWidget(self.eta_label)

        self.log = QtWidgets.QPlainTextEdit(self)
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QtWidgets.QPushButton(self.tr("取消"), self)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)

    def reset(self) -> None:
        """Reset the page for a fresh run."""

        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.log.clear()
        self.message_label.setText("")
        self.eta_label.setText("")
        self.cancel_button.setEnabled(True)
        for key, label in self.stage_labels.items():
            label.setText(self.tr(STAGE_LABELS[key]))

    def show_ending(self) -> None:
        """Announce that a cancelled stage is still winding down."""

        self.message_label.setText(self.tr(CANCEL_MESSAGE))
        self.append_line(self.tr(CANCEL_MESSAGE))
        self.cancel_button.setEnabled(False)

    def set_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        """Update the progress bar for one stage."""

        self.bar.setRange(0, max(int(total), 1))
        self.bar.setValue(max(0, int(done)))
        self.message_label.setText(message or "")
        if message:
            self.append_line("[{}] {}".format(stage, message))

    def set_eta(self, text: str) -> None:
        """Show the estimated remaining time (or an empty string)."""

        self.eta_label.setText(text or "")

    def mark_stage_done(self, stage: str, count: int) -> None:
        """Mark a finished stage in the stage list."""

        label = self.stage_labels.get(stage)
        if label is not None:
            base = self.tr(STAGE_LABELS.get(stage, stage))
            label.setText("✓ {} ({})".format(base, int(count)))
        self.append_line("✓ {}: {}".format(stage, int(count)))

    def append_line(self, text: str) -> None:
        """Append one line to the log view."""

        self.log.appendPlainText(text)
