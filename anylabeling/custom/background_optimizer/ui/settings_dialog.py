"""Project level settings kept in project.json."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6 import QtWidgets

from .. import config

__all__ = ["ProjectSettingsDialog"]


class ProjectSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        settings: Dict[str, Any],
        parent: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("工程设置")
        self.resize(620, 520)
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.iou_spin = QtWidgets.QDoubleSpinBox(self)
        self.iou_spin.setRange(0.0, 1.0)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(
            float(settings.get("iou_threshold") or config.DEFAULT_IOU)
        )
        form.addRow("推理 IoU/NMS", self.iou_spin)
        self.workers_spin = QtWidgets.QSpinBox(self)
        self.workers_spin.setRange(1, config.MAX_WORKERS)
        self.workers_spin.setValue(
            int(settings.get("infer_workers") or config.DEFAULT_WORKERS)
        )
        form.addRow("推理并发", self.workers_spin)
        self.variant_combo = QtWidgets.QComboBox(self)
        try:
            from anylabeling.custom.cluster_analysis import (
                config as ca_config,
            )

            for key, variant in ca_config.MODEL_VARIANTS.items():
                self.variant_combo.addItem(
                    "%s（%d 维）" % (variant.display_name, variant.dim),
                    key,
                )
        except Exception:  # noqa: BLE001
            self.variant_combo.addItem(
                config.DINO_VARIANT, config.DINO_VARIANT
            )
        index = self.variant_combo.findData(
            str(settings.get("dino_variant") or config.DINO_VARIANT)
        )
        if index >= 0:
            self.variant_combo.setCurrentIndex(index)
        form.addRow("DINO 变体", self.variant_combo)
        self.dino_path_edit = QtWidgets.QLineEdit(self)
        self.dino_path_edit.setText(
            str(settings.get("dino_model_path") or "")
        )
        path_row = QtWidgets.QWidget(self)
        path_layout = QtWidgets.QHBoxLayout(path_row)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.addWidget(self.dino_path_edit, 1)
        browse = QtWidgets.QPushButton("浏览…", self)
        browse.clicked.connect(self._browse_dino)
        path_layout.addWidget(browse)
        form.addRow("DINO 本地 ONNX", path_row)
        self.device_combo = QtWidgets.QComboBox(self)
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU", "gpu")
        index = self.device_combo.findData(
            str(settings.get("dino_device") or config.DINO_DEVICE)
        )
        if index >= 0:
            self.device_combo.setCurrentIndex(index)
        form.addRow("DINO 设备", self.device_combo)
        self.input_combo = QtWidgets.QComboBox(self)
        for size in (224, 336, 448):
            self.input_combo.addItem(str(size), size)
        index = self.input_combo.findData(
            int(settings.get("dino_input_size") or config.DINO_INPUT_SIZE)
        )
        if index >= 0:
            self.input_combo.setCurrentIndex(index)
        form.addRow("DINO 输入尺寸", self.input_combo)
        self.batch_spin = QtWidgets.QSpinBox(self)
        self.batch_spin.setRange(1, 32)
        self.batch_spin.setValue(
            int(settings.get("dino_batch_size") or config.DINO_BATCH_SIZE)
        )
        form.addRow("DINO batch", self.batch_spin)
        self.threshold_spin = QtWidgets.QDoubleSpinBox(self)
        self.threshold_spin.setRange(0.50, 0.999)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setSingleStep(0.005)
        self.threshold_spin.setValue(
            float(
                settings.get("dedup_threshold")
                or config.DEDUP_THRESHOLD
            )
        )
        form.addRow("去重相似度阈值", self.threshold_spin)
        self.knn_spin = QtWidgets.QSpinBox(self)
        self.knn_spin.setRange(1, 100)
        self.knn_spin.setValue(
            int(settings.get("dedup_knn") or config.DEDUP_KNN)
        )
        form.addRow("去重 kNN", self.knn_spin)
        self.same_class_check = QtWidgets.QCheckBox("仅同类去重", self)
        self.same_class_check.setChecked(
            bool(settings.get("dedup_same_class", True))
        )
        form.addRow("", self.same_class_check)
        layout.addLayout(form)
        layout.addWidget(
            QtWidgets.QLabel(
                "DINO 模型走聚类分析的缓存/下载；离线环境可指定本地 ONNX。"
                "设置只影响后续去重/推理，不改变已生成的轮次。",
                self,
            )
        )
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_dino(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 DINOv2 ONNX", "", "ONNX (*.onnx)"
        )
        if path:
            self.dino_path_edit.setText(path)

    def values(self) -> Dict[str, Any]:
        return {
            "iou_threshold": float(self.iou_spin.value()),
            "infer_workers": int(self.workers_spin.value()),
            "dino_variant": str(self.variant_combo.currentData()),
            "dino_model_path": self.dino_path_edit.text().strip(),
            "dino_device": str(self.device_combo.currentData()),
            "dino_input_size": int(self.input_combo.currentData()),
            "dino_batch_size": int(self.batch_spin.value()),
            "dedup_threshold": float(self.threshold_spin.value()),
            "dedup_knn": int(self.knn_spin.value()),
            "dedup_same_class": bool(self.same_class_check.isChecked()),
        }
