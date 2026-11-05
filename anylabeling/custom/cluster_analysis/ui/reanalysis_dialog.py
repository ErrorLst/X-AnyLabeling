"""Re-analysis dialog: tune the analysis options without re-extracting.

The dialog only edits the cheap analysis stage of a finished run: the
duplicate threshold, the outlier stage and the clustering parameters.
It is opened modally by the result page and never persists anything;
the page emits the accepted snapshot through reanalyze_requested.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from PyQt6 import QtCore, QtWidgets

from .. import config as config_module
from ..config import AnalysisOptions

__all__ = [
    "CLUSTER_ALGO_LABELS",
    "ReanalysisDialog",
    "TITLE",
]

TITLE = "重新分析（沿用已提取特征）"

#: Chinese label of every algorithm of config.CLUSTER_ALGOS, in order.
CLUSTER_ALGO_LABELS = {
    "kmeans-auto": "K-Means（自动选择簇数）",
    "kmeans-manual": "K-Means（手动指定簇数）",
    "agglomerative": "凝聚层次聚类（自动选择簇数）",
}

DUP_HINT = "两样本余弦相似度达到该值即视为重复"
OUTLIER_HINT = "越偏离类中心越可疑；比例上限防止误报刷屏"
PURITY_HINT = "簇内主类占比低于该值标记为类别混杂"
MIN_CLUSTER_HINT = "小于该值的簇不参与混杂与候选新类判定"


def _double_spin(
    low: float,
    high: float,
    step: float,
    decimals: int,
    value: float,
    parent: Optional[QtWidgets.QWidget] = None,
) -> QtWidgets.QDoubleSpinBox:
    """Return one configured QDoubleSpinBox."""

    spin = QtWidgets.QDoubleSpinBox(parent)
    spin.setRange(float(low), float(high))
    spin.setSingleStep(float(step))
    spin.setDecimals(int(decimals))
    spin.setValue(float(value))
    return spin


def _int_spin(
    low: int,
    high: int,
    value: int,
    parent: Optional[QtWidgets.QWidget] = None,
) -> QtWidgets.QSpinBox:
    """Return one configured QSpinBox."""

    spin = QtWidgets.QSpinBox(parent)
    spin.setRange(int(low), int(high))
    spin.setValue(int(value))
    return spin


class ReanalysisDialog(QtWidgets.QDialog):
    """Modal editor of the cheap analysis parameters of one run."""

    def __init__(
        self,
        analysis: AnalysisOptions,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr(TITLE))
        self.setModal(True)
        if isinstance(analysis, AnalysisOptions):
            self._base = analysis
        else:
            self._base = AnalysisOptions()
        self._build_ui()
        self.set_analysis_options(self._base)

    def _build_ui(self) -> None:
        """Build the form and the button box."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        hint = QtWidgets.QLabel(
            self.tr("只重跑分析阶段，不会再次提取 DINOv2 特征。"),
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )
        self.dup_threshold_spin = _double_spin(
            0.5, 0.999, 0.01, 3, self._base.dup_threshold, self
        )
        self.dup_threshold_spin.setToolTip(self.tr(DUP_HINT))
        form.addRow(self.tr("重复阈值（0.5-0.999）"), self.dup_threshold_spin)

        self.knn_k_spin = _int_spin(
            1, 100, self._base.knn_k, self
        )
        form.addRow(self.tr("近邻数 k"), self.knn_k_spin)

        self.outlier_z_spin = _double_spin(
            1.0, 10.0, 0.1, 2, self._base.outlier_z, self
        )
        self.outlier_z_spin.setToolTip(self.tr(OUTLIER_HINT))
        form.addRow(self.tr("离群 z 阈值"), self.outlier_z_spin)

        self.outlier_pct_spin = _double_spin(
            0.0, 50.0, 0.5, 1, self._base.outlier_pct * 100.0, self
        )
        self.outlier_pct_spin.setSuffix(" %")
        form.addRow(self.tr("离群样本比例上限"), self.outlier_pct_spin)

        self.cluster_algo_combo = QtWidgets.QComboBox(self)
        for key in config_module.CLUSTER_ALGOS:
            label = CLUSTER_ALGO_LABELS.get(key, key)
            self.cluster_algo_combo.addItem(self.tr(label), key)
        self.cluster_algo_combo.currentIndexChanged.connect(
            self._sync_cluster_k
        )
        form.addRow(self.tr("聚类算法"), self.cluster_algo_combo)

        self.cluster_k_spin = _int_spin(
            0, 100, self._base.cluster_k, self
        )
        form.addRow(self.tr("手动簇数（0=自动）"), self.cluster_k_spin)

        self.pca_dim_spin = _int_spin(
            0, 1024, self._base.pca_dim, self
        )
        form.addRow(self.tr("PCA 维度（0=不降维）"), self.pca_dim_spin)

        self.purity_threshold_spin = _double_spin(
            0.0, 1.0, 0.05, 2, self._base.purity_threshold, self
        )
        self.purity_threshold_spin.setToolTip(self.tr(PURITY_HINT))
        form.addRow(
            self.tr("簇纯度阈值"), self.purity_threshold_spin
        )

        self.min_cluster_size_spin = _int_spin(
            2, 10000, self._base.min_cluster_size, self
        )
        self.min_cluster_size_spin.setToolTip(
            self.tr(MIN_CLUSTER_HINT)
        )
        form.addRow(
            self.tr("最小簇大小"), self.min_cluster_size_spin
        )
        layout.addLayout(form)

        self.button_box = QtWidgets.QDialogButtonBox(self)
        self.button_box.setOrientation(
            QtCore.Qt.Orientation.Horizontal
        )
        self.ok_button = self.button_box.addButton(
            self.tr("确定"),
            QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.cancel_button = self.button_box.addButton(
            self.tr("取消"),
            QtWidgets.QDialogButtonBox.ButtonRole.RejectRole,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    def _sync_cluster_k(self) -> None:
        """Enable the manual cluster count only for the manual algorithm."""

        manual = (
            str(self.cluster_algo_combo.currentData() or "")
            == "kmeans-manual"
        )
        self.cluster_k_spin.setEnabled(manual)

    def selected_algo(self) -> str:
        """Return the algorithm key currently selected."""

        value = self.cluster_algo_combo.currentData()
        algo = str(value or "")
        if algo not in config_module.CLUSTER_ALGOS:
            return config_module.CLUSTER_ALGOS[0]
        return algo

    def analysis_options(self) -> AnalysisOptions:
        """Return the edited options, clamped and merged on the base."""

        return replace(
            self._base,
            dup_threshold=round(
                float(self.dup_threshold_spin.value()), 3
            ),
            knn_k=int(self.knn_k_spin.value()),
            outlier_z=round(float(self.outlier_z_spin.value()), 2),
            outlier_pct=round(
                float(self.outlier_pct_spin.value()) / 100.0, 4
            ),
            cluster_algo=self.selected_algo(),
            cluster_k=int(self.cluster_k_spin.value()),
            pca_dim=int(self.pca_dim_spin.value()),
            purity_threshold=round(
                float(self.purity_threshold_spin.value()), 2
            ),
            min_cluster_size=int(self.min_cluster_size_spin.value()),
        )

    def set_analysis_options(
        self, analysis: AnalysisOptions
    ) -> None:
        """Fill every control from one analysis snapshot."""

        if isinstance(analysis, AnalysisOptions):
            self._base = analysis
        else:
            analysis = AnalysisOptions()
            self._base = analysis
        self.dup_threshold_spin.setValue(
            float(analysis.dup_threshold)
        )
        self.knn_k_spin.setValue(int(analysis.knn_k))
        self.outlier_z_spin.setValue(float(analysis.outlier_z))
        self.outlier_pct_spin.setValue(
            float(analysis.outlier_pct) * 100.0
        )
        index = self.cluster_algo_combo.findData(
            str(analysis.cluster_algo)
        )
        self.cluster_algo_combo.setCurrentIndex(
            index if index >= 0 else 0
        )
        self.cluster_k_spin.setValue(int(analysis.cluster_k))
        self.pca_dim_spin.setValue(int(analysis.pca_dim))
        self.purity_threshold_spin.setValue(
            float(analysis.purity_threshold)
        )
        self.min_cluster_size_spin.setValue(
            int(analysis.min_cluster_size)
        )
        self._sync_cluster_k()
