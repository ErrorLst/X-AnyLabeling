"""ONNX model import dialog."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6 import QtWidgets

__all__ = ["ModelImportDialog"]


class ModelImportDialog(QtWidgets.QDialog):
    def __init__(
        self,
        latest_round: int = 0,
        parent: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导入训练好的 ONNX 模型")
        self.resize(620, 260)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                "只支持 ONNX。HBB 工程需要 detect 模型，SEG 工程需要 "
                "segment 模型；类别数必须与 class.txt 一致。"
            )
        )
        row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit(self)
        self.path_edit.setPlaceholderText("选择 model.onnx")
        row.addWidget(self.path_edit, 1)
        browse = QtWidgets.QPushButton("浏览…", self)
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)
        form = QtWidgets.QFormLayout()
        self.round_spin = QtWidgets.QSpinBox(self)
        self.round_spin.setRange(0, 100000)
        self.round_spin.setValue(max(0, int(latest_round)))
        form.addRow("训练自第几轮导出", self.round_spin)
        self.note_edit = QtWidgets.QLineEdit(self)
        self.note_edit.setPlaceholderText("可选备注")
        form.addRow("备注", self.note_edit)
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 ONNX 模型", "", "ONNX (*.onnx)"
        )
        if path:
            self.path_edit.setText(path)

    def values(self):
        return (
            self.path_edit.text().strip(),
            int(self.round_spin.value()),
            self.note_edit.text().strip(),
        )
