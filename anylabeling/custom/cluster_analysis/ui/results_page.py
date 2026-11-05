"""Result page of the dataset cluster analysis window.

The page renders one types.ClusterResult: a summary card, the target /
background scope switch and four tabs (overview, clusters, duplicate
groups, issues).  It owns no analysis logic; every number comes from the
frozen types or from the summary mapping of the result.  Missing values
are rendered as a dash, an empty result never raises.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import config as config_module
from .. import geometry
from .. import types
from .big_preview import (
    BIG_CACHE_LIMIT,
    BIG_THUMB_SIZE,
    BigPreviewWidget,
)
from .reanalysis_dialog import ReanalysisDialog
from .scatter import ScatterWidget
from .thumbnails import (
    CELL_HEIGHT,
    CELL_WIDTH,
    ThumbnailGrid,
    ThumbnailItem,
    ThumbnailLoader,
)

__all__ = [
    "EMPTY_TEXT",
    "EXPORT_ZIP_TEXT",
    "EXPORT_ZIP_TOOLTIP",
    "ISSUE_COLUMNS",
    "MARK_ACTION_TEXT",
    "MARK_ACTION_TOOLTIP",
    "MARK_COUNT_TEXT",
    "MARK_COUNT_TOOLTIP",
    "MARKED_STATUS",
    "PREVIEW_MARKED_NOTE",
    "SCOPE_LABELS",
    "SPLIT_EXPORT_TEXT",
    "SPLIT_EXPORT_TOOLTIP",
    "SUMMARY_FIELDS",
    "TAB_TITLES",
    "UNMARK_ACTION_TEXT",
    "UNMARKED_STATUS",
    "ResultsPage",
]

EMPTY_TEXT = "暂无数据"
DASH = "-"
TAB_TITLES = ("概览", "聚类", "重复组", "问题")
TAB_OVERVIEW = 0
TAB_CLUSTER = 1
TAB_DUPLICATES = 2
TAB_ISSUES = 3
SCOPE_LABELS = {
    types.SCOPE_OBJECT: "目标",
    types.SCOPE_BACKGROUND: "背景整图",
}
SCOPE_DESCRIPTIONS = {
    types.SCOPE_OBJECT: "目标级：有标注的图片逐目标裁剪特征",
    types.SCOPE_BACKGROUND: "背景整图级：没有任何有效目标的整图特征",
}
SUMMARY_FIELDS = (
    ("target_samples", "目标样本数"),
    ("background_samples", "背景整图样本数"),
    ("classes", "类别数"),
    ("clusters", "簇数"),
    ("duplicate_rate", "重复率"),
    ("mislabel", "疑似错标"),
    ("health", "健康分"),
)
SUMMARY_SOURCES = {
    "target_samples": (
        ("dataset", "object_samples"),
        ("object_samples",),
        ("target_samples",),
    ),
    "background_samples": (
        ("dataset", "background_samples"),
        ("background_samples",),
    ),
    "classes": (
        ("dataset", "num_classes"),
        ("num_classes",),
        ("class_count",),
    ),
    "clusters": (
        ("object", "cluster_count"),
        ("background", "cluster_count"),
        ("cluster_count",),
    ),
    "duplicate_rate": (
        ("object", "dup_rate"),
        ("background", "dup_rate"),
        ("duplicate_rate",),
        ("dup_rate",),
    ),
    "mislabel": (
        ("object", "mislabel_count"),
        ("background", "mislabel_count"),
        ("mislabel_count",),
        ("suspect_mislabel",),
    ),
    "health": (
        ("health_score",),
        ("health",),
        ("score",),
    ),
}
ISSUE_COLUMNS = ("类型", "图片", "标签", "分数", "建议")
CLASS_COLUMNS = ("类别", "数量", "占比", "重复率")
CLUSTER_CLASS_COLUMNS = ("类别", "数量")
DUPLICATE_COLUMNS = (
    "组",
    "图片数",
    "跨类",
    "相似度区间",
    "标签分布",
)
#: Flags of the outlier stage, most informative first.
ISSUE_FLAG_PRIORITY = (
    "mislabel_suspect",
    "centroid_outlier",
    "knn_disagree",
    "outlier_top_pct",
    "mixed_labels",
    "new_category_candidate",
)
ISSUE_TYPE_LABELS = {
    "mislabel_suspect": "疑似错标",
    "centroid_outlier": "离群（远离类中心）",
    "knn_disagree": "近邻标签不一致",
    "outlier_top_pct": "离群（比例高位）",
    "mixed_labels": "类别混杂",
    "new_category_candidate": "候选新类",
    # legacy names kept for older results and hand written fixtures
    "cluster_mixed": "簇内类别混杂",
    "duplicate": "重复",
    "outlier": "离群",
    "mislabel": "疑似错标",
    "low_agreement": "近邻标签不一致",
    "new_category": "候选新类",
}
ISSUE_SUGGESTIONS = {
    "mislabel_suspect": "对照近邻标签重点复核是否标错",
    "centroid_outlier": "检查裁剪是否异常（遮挡、截断、背景占比高）",
    "knn_disagree": "检查近邻样本的标签是否一致",
    "outlier_top_pct": "复核该样本是否与同类差异过大",
    "mixed_labels": "复核该样本与簇内邻居的标签是否统一",
    "new_category_candidate": "考虑是否为漏标注的新类别",
    "cluster_mixed": "复核该簇成员的标签是否统一",
    "duplicate": "检查是否为重复图片或重复标注",
    "outlier": "检查裁剪是否异常（遮挡、截断、背景占比高）",
    "mislabel": "对照近邻标签重点复核是否标错",
    "low_agreement": "检查近邻样本的标签是否一致",
    "new_category": "考虑是否为漏标注的新类别",
}
DEFAULT_SUGGESTION = "人工复核该样本"
COPY_HINT = "已复制路径：{}"
COPY_EMPTY_HINT = "请先选择一个样本"
NO_PATH_HINT = "该样本没有可用的图片路径"
PREVIEW_EMPTY_HINT = "选中一行，预览该样本及其最近的 3 个近邻"
PREVIEW_NO_NEAREST = "该结果没有近邻数据（重新分析后可显示）"
PREVIEW_OWN_PREFIX = "本样本"
PREVIEW_NEAREST_PREFIX = "近邻"
PREVIEW_NEAREST_TITLE = "最近 {} 个近邻（余弦相似度）：{}"
PREVIEW_TITLE = "{} · {} · {}"
PREVIEW_DETAIL_EMPTY = "选中样本后在此查看大图"
PREVIEW_DETAIL_HINT = (
    "滚轮缩放 / 拖动平移 / 双击复位到 1× / 选中即主窗口打开"
)
PREVIEW_MARKED_NOTE = "已标记删除（导出到 deleted/）"
MARK_ACTION_TEXT = "标记删除"
UNMARK_ACTION_TEXT = "取消标记删除"
MARK_ACTION_TOOLTIP = (
    "不修改数据集；导出数据时该图片放入 deleted/ 目录"
)
MARK_COUNT_TEXT = "已标记删除 {} 张"
MARK_COUNT_TOOLTIP = (
    "右键缩略图可标记 / 取消标记；导出数据时未标记图片进"
    "valid/，已标记图片进 deleted/（不修改数据集）"
)
MARKED_STATUS = "已标记删除：{}（共 {} 张，导出时放入 deleted/）"
UNMARKED_STATUS = "已取消标记：{}（剩余 {} 张）"
EXPORT_ZIP_TEXT = "导出数据..."
EXPORT_ZIP_TOOLTIP = (
    "把图片与同名 json 打包成 zip：未标记的进 valid/，"
    "已标记的进 deleted/（保留目录结构；不修改数据集）"
)
SPLIT_EXPORT_TEXT = "拆分数据集..."
SPLIT_EXPORT_TOOLTIP = (
    "按重复组 + 聚类拆分训练/验证集，导出可直接训练的 "
    "YOLO 检测 zip；已标记删除的图片不参与"
)


def _nested(mapping: Any, *keys: str) -> Any:
    """Read one nested value from a mapping, returning None if absent."""

    value = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
        if value is None:
            return None
    return value


def _format_count(value: Any) -> str:
    """Format one count, or a dash when it is missing."""

    if value is None:
        return DASH
    try:
        return str(int(round(float(value))))
    except (TypeError, ValueError):
        return DASH


def _format_percent(value: Any) -> str:
    """Format a 0..1 ratio as a percentage, tolerating 0..100 too."""

    if value is None:
        return DASH
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    if number <= 1.0:
        number *= 100.0
    return "{:.1f}%".format(number)


def _format_score(value: Any) -> str:
    """Format one 0..100 health score without a trailing .0."""

    if value is None:
        return DASH
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    if abs(number - round(number)) < 1e-6:
        return str(int(round(number)))
    return "{:.1f}".format(number)


def _format_ratio(value: Any) -> str:
    """Format one 0..1 share as a percentage without decimals."""

    if value is None:
        return DASH
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    return "{:.0%}".format(number)


class ResultsPage(QtWidgets.QWidget):
    """Show one analysis result with its four detail tabs.

    Signals:
        open_in_main_requested: The absolute image path to open in the
            main window; an empty string when the path is unknown.
        export_requested: The user pressed the export button.
        export_zip_requested: The user asked for the valid data
            archive (images and their LabelMe json, marked images
            excluded).
        split_export_requested: The user asked for the train/val
            YOLO split archive of the current result.
        reanalyze_requested: The edited AnalysisOptions of the modal
            re-analysis dialog after the user accepted it.
        back_requested: The user pressed the back to configuration
            button.
    """

    open_in_main_requested = QtCore.pyqtSignal(str)
    export_requested = QtCore.pyqtSignal()
    export_zip_requested = QtCore.pyqtSignal()
    split_export_requested = QtCore.pyqtSignal()
    reanalyze_requested = QtCore.pyqtSignal(object)
    back_requested = QtCore.pyqtSignal()

    def __init__(
        self, parent: Optional[QtWidgets.QWidget] = None
    ) -> None:
        super().__init__(parent)
        self._result: Optional[types.ClusterResult] = None
        self._scope = types.SCOPE_OBJECT
        self._marked: Set[str] = set()
        self._analysis_options = config_module.AnalysisOptions()
        self._path_by_sample: Dict[str, str] = {}
        self._sample_by_id: Dict[str, types.SampleSpec] = {}
        self._scatter_sample_ids: List[str] = []
        self._scope_clusters: List[types.ClusterInfo] = []
        self._scope_groups: List[types.DuplicateGroup] = []
        self._issue_rows: List[Tuple[types.OutlierHit, str]] = []
        self._image_shapes_cache: Dict[
            str, List[geometry.BBox]
        ] = {}
        self._busy = False
        self._updating_scope = False
        self._suppress_open = False
        self._loader = ThumbnailLoader(self)
        self._big_loader = ThumbnailLoader(
            self,
            cache_limit=BIG_CACHE_LIMIT,
            thumb_size=BIG_THUMB_SIZE,
        )
        self._build_ui()

    def _build_ui(self) -> None:
        """Create the toolbar, the summary card, the switch and tabs."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        toolbar = QtWidgets.QHBoxLayout()
        self.back_button = QtWidgets.QPushButton(
            self.tr("返回配置"), self
        )
        self.back_button.clicked.connect(self.back_requested.emit)
        toolbar.addWidget(self.back_button)
        toolbar.addStretch(1)
        self.mark_label = QtWidgets.QLabel(
            self.tr(MARK_COUNT_TEXT.format(0)), self
        )
        self.mark_label.setToolTip(self.tr(MARK_COUNT_TOOLTIP))
        self.mark_label.setStyleSheet("color: #5f6368;")
        toolbar.addWidget(self.mark_label)
        self.focus_button = QtWidgets.QPushButton(
            self.tr("自动聚焦目标"), self
        )
        self.focus_button.setCheckable(True)
        self.focus_button.setChecked(True)
        self.focus_button.setToolTip(
            self.tr(
                "选中样本后自动把目标居中并放大到预览区约 1/3；"
                "关闭后从 1× 整图开始（双击始终复位到 1×）"
            )
        )
        self.focus_button.toggled.connect(self._on_focus_toggled)
        toolbar.addWidget(self.focus_button)
        self.reanalyze_button = QtWidgets.QPushButton(
            self.tr("重新分析"), self
        )
        self.reanalyze_button.clicked.connect(
            self._on_reanalyze_clicked
        )
        toolbar.addWidget(self.reanalyze_button)
        self.export_zip_button = QtWidgets.QPushButton(
            self.tr(EXPORT_ZIP_TEXT)
        )
        self.export_zip_button.setToolTip(
            self.tr(EXPORT_ZIP_TOOLTIP)
        )
        self.export_zip_button.clicked.connect(
            self.export_zip_requested.emit
        )
        toolbar.addWidget(self.export_zip_button)
        self.split_export_button = QtWidgets.QPushButton(
            self.tr(SPLIT_EXPORT_TEXT)
        )
        self.split_export_button.setToolTip(
            self.tr(SPLIT_EXPORT_TOOLTIP)
        )
        self.split_export_button.clicked.connect(
            self.split_export_requested.emit
        )
        toolbar.addWidget(self.split_export_button)
        self.export_button = QtWidgets.QPushButton(
            self.tr("导出报告"), self
        )
        self.export_button.clicked.connect(
            self.export_requested.emit
        )
        toolbar.addWidget(self.export_button)
        self.copy_button = QtWidgets.QPushButton(
            self.tr("复制选中路径"), self
        )
        self.copy_button.clicked.connect(self.copy_selected_path)
        toolbar.addWidget(self.copy_button)
        layout.addLayout(toolbar)

        switch_row = QtWidgets.QHBoxLayout()
        self.scope_combo = QtWidgets.QComboBox(self)
        for scope in types.SCOPES:
            self.scope_combo.addItem(
                self.tr(SCOPE_LABELS[scope]), scope
            )
        self.scope_combo.setVisible(False)
        self.scope_combo.currentIndexChanged.connect(
            self._on_scope_combo_changed
        )
        switch_row.addWidget(self.scope_combo)
        self.scope_hint_label = QtWidgets.QLabel("", self)
        self.scope_hint_label.setWordWrap(True)
        switch_row.addWidget(self.scope_hint_label, 1)
        layout.addLayout(switch_row)

        layout.addWidget(self._build_summary_card())

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_overview_tab(), self.tr("概览"))
        self.tabs.addTab(self._build_cluster_tab(), self.tr("聚类"))
        self.tabs.addTab(
            self._build_duplicate_tab(), self.tr("重复组")
        )
        self.tabs.addTab(self._build_issue_tab(), self.tr("问题"))
        layout.addWidget(self.tabs, 1)

        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

    def _build_summary_card(self) -> QtWidgets.QFrame:
        """Build the grid of the seven headline numbers."""

        card = QtWidgets.QFrame(self)
        card.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        grid = QtWidgets.QGridLayout(card)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(2)
        self.summary_labels: Dict[str, QtWidgets.QLabel] = {}
        for index, (key, title) in enumerate(SUMMARY_FIELDS):
            row, column = divmod(index, 4)
            caption = QtWidgets.QLabel(self.tr(title), card)
            value = QtWidgets.QLabel(DASH, card)
            font = value.font()
            font.setBold(True)
            font.setPointSizeF(font.pointSizeF() + 2.0)
            value.setFont(font)
            self.summary_labels[key] = value
            grid.addWidget(caption, row * 2, column)
            grid.addWidget(value, row * 2 + 1, column)
        for column in range(4):
            grid.setColumnStretch(column, 1)
        return card

    def _build_overview_tab(self) -> QtWidgets.QWidget:
        """Build the class table, the warnings and the PCA scatter."""

        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.overview_hint = QtWidgets.QLabel("", page)
        self.overview_hint.setWordWrap(True)
        layout.addWidget(self.overview_hint)
        splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, page
        )
        left = QtWidgets.QWidget(splitter)
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        self.class_table = self._make_table(CLASS_COLUMNS, left)
        left_layout.addWidget(self.class_table, 3)
        left_layout.addWidget(
            QtWidgets.QLabel(self.tr("警告与提示"), left)
        )
        self.warnings_list = QtWidgets.QListWidget(left)
        self.warnings_list.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        left_layout.addWidget(self.warnings_list, 1)
        splitter.addWidget(left)
        right = QtWidgets.QWidget(splitter)
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        self.overview_scatter = ScatterWidget(right)
        self.overview_scatter.point_clicked.connect(
            self._on_scatter_clicked
        )
        right_layout.addWidget(self.overview_scatter, 1)
        self.scatter_hint = QtWidgets.QLabel("", right)
        self.scatter_hint.setWordWrap(True)
        right_layout.addWidget(self.scatter_hint)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)
        return page

    def _build_cluster_tab(self) -> QtWidgets.QWidget:
        """Build the cluster list, the thumbnail grid and the details."""

        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, page
        )
        self.cluster_list = QtWidgets.QListWidget(splitter)
        self.cluster_list.setMinimumWidth(220)
        self.cluster_list.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.cluster_list.currentRowChanged.connect(
            self._on_cluster_selected
        )
        splitter.addWidget(self.cluster_list)
        self.cluster_grid = ThumbnailGrid(
            splitter, loader=self._loader
        )
        self.cluster_grid.activated.connect(self._on_grid_activated)
        self.cluster_grid.selection_changed.connect(
            self._show_cluster_preview
        )
        self.cluster_grid.context_menu_requested.connect(
            self._on_thumbnail_context_menu
        )
        self.cluster_grid.setMinimumWidth(CELL_WIDTH + 80)
        splitter.addWidget(self.cluster_grid)
        detail = self._build_cluster_detail(page)
        detail.setMinimumWidth(300)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([230, 620, 330])
        layout.addWidget(splitter, 1)
        return page

    def _build_cluster_detail(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        """Build the right hand detail of one selected cluster."""

        panel = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 0, 0)
        layout.setSpacing(6)
        self.cluster_detail_label = QtWidgets.QLabel("", panel)
        self.cluster_detail_label.setWordWrap(True)
        layout.addWidget(self.cluster_detail_label)
        self.cluster_class_table = self._make_table(
            CLUSTER_CLASS_COLUMNS, panel
        )
        self.cluster_class_table.setMaximumHeight(170)
        layout.addWidget(self.cluster_class_table, 1)
        preview = QtWidgets.QWidget(panel)
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(4)
        self.cluster_preview_label = QtWidgets.QLabel(
            PREVIEW_DETAIL_EMPTY, preview
        )
        self.cluster_preview_label.setWordWrap(True)
        preview_layout.addWidget(self.cluster_preview_label)
        self.cluster_preview = BigPreviewWidget(
            preview, loader=self._big_loader
        )

        preview_layout.addWidget(self.cluster_preview, 1)
        layout.addWidget(preview, 4)
        self.cluster_members_label = QtWidgets.QLabel("", panel)
        self.cluster_members_label.setWordWrap(True)
        layout.addWidget(self.cluster_members_label)
        buttons = QtWidgets.QHBoxLayout()
        self.cluster_open_button = QtWidgets.QPushButton(
            self.tr("打开主窗口"), panel
        )
        self.cluster_open_button.clicked.connect(
            self._open_cluster_sample
        )
        buttons.addWidget(self.cluster_open_button)
        self.cluster_copy_button = QtWidgets.QPushButton(
            self.tr("复制路径"), panel
        )
        self.cluster_copy_button.clicked.connect(
            self._copy_cluster_sample
        )
        buttons.addWidget(self.cluster_copy_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return panel

    def _build_duplicate_tab(self) -> QtWidgets.QWidget:
        """Build the duplicate group table and its member grid."""

        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.duplicate_table = self._make_table(
            DUPLICATE_COLUMNS, page
        )
        self.duplicate_table.currentCellChanged.connect(
            self._on_duplicate_selected
        )
        self.duplicate_table.cellDoubleClicked.connect(
            self._on_duplicate_double_clicked
        )
        layout.addWidget(self.duplicate_table, 2)
        row = QtWidgets.QHBoxLayout()
        self.duplicate_hint = QtWidgets.QLabel("", page)
        self.duplicate_hint.setWordWrap(True)
        row.addWidget(self.duplicate_hint, 1)
        self.duplicate_open_button = QtWidgets.QPushButton(
            self.tr("打开主窗口"), page
        )
        self.duplicate_open_button.clicked.connect(
            self._open_duplicate_sample
        )
        row.addWidget(self.duplicate_open_button)
        layout.addLayout(row)
        splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, page
        )
        self.duplicate_grid = ThumbnailGrid(
            splitter, loader=self._loader
        )
        self.duplicate_grid.activated.connect(
            self._on_grid_activated
        )
        self.duplicate_grid.selection_changed.connect(
            self._show_duplicate_preview
        )
        self.duplicate_grid.context_menu_requested.connect(
            self._on_thumbnail_context_menu
        )
        splitter.addWidget(self.duplicate_grid)
        self.duplicate_preview_label = QtWidgets.QLabel(
            PREVIEW_DETAIL_EMPTY, splitter
        )
        self.duplicate_preview_label.setWordWrap(True)
        self.duplicate_preview = BigPreviewWidget(
            splitter, loader=self._big_loader
        )

        preview = QtWidgets.QWidget(splitter)
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(4)
        preview_layout.addWidget(self.duplicate_preview_label)
        preview_layout.addWidget(self.duplicate_preview, 1)
        splitter.addWidget(preview)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([620, 420])
        layout.addWidget(splitter, 3)
        return page

    def _build_issue_tab(self) -> QtWidgets.QWidget:
        """Build the ranked issue table and its nearest preview panel."""

        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.issue_hint = QtWidgets.QLabel("", page)
        self.issue_hint.setWordWrap(True)
        layout.addWidget(self.issue_hint)
        splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Vertical, page
        )
        self.issue_table = self._make_table(ISSUE_COLUMNS, splitter)
        self.issue_table.cellDoubleClicked.connect(
            self._on_issue_double_clicked
        )
        self.issue_table.currentCellChanged.connect(
            self._on_issue_selected
        )
        splitter.addWidget(self.issue_table)
        splitter.addWidget(self._build_issue_preview(splitter))
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([200, 360])
        layout.addWidget(splitter, 1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.issue_open_button = QtWidgets.QPushButton(
            self.tr("打开主窗口"), page
        )
        self.issue_open_button.clicked.connect(
            self._open_issue_sample
        )
        row.addWidget(self.issue_open_button)
        layout.addLayout(row)
        return page

    def _build_issue_preview(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        """Build the nearest neighbours and the large preview panel."""

        panel = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.issue_preview_label = QtWidgets.QLabel(
            PREVIEW_EMPTY_HINT, panel
        )
        self.issue_preview_label.setWordWrap(True)
        layout.addWidget(self.issue_preview_label)
        splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, panel
        )
        grid_panel = QtWidgets.QWidget(splitter)
        grid_layout = QtWidgets.QVBoxLayout(grid_panel)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        self.issue_preview_grid = ThumbnailGrid(
            grid_panel, loader=self._loader
        )
        self.issue_preview_grid.setMinimumHeight(CELL_HEIGHT + 30)
        self.issue_preview_grid.activated.connect(
            self._on_grid_activated
        )
        self.issue_preview_grid.selection_changed.connect(
            self._show_issue_detail_preview
        )
        self.issue_preview_grid.context_menu_requested.connect(
            self._on_thumbnail_context_menu
        )
        grid_layout.addWidget(self.issue_preview_grid, 1)
        splitter.addWidget(grid_panel)
        detail = QtWidgets.QWidget(splitter)
        detail_layout = QtWidgets.QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(4)
        self.issue_detail_preview_label = QtWidgets.QLabel(
            PREVIEW_DETAIL_EMPTY, detail
        )
        self.issue_detail_preview_label.setWordWrap(True)
        detail_layout.addWidget(self.issue_detail_preview_label)
        self.issue_detail_preview = BigPreviewWidget(
            detail, loader=self._big_loader
        )

        detail_layout.addWidget(self.issue_detail_preview, 1)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([650, 500])
        layout.addWidget(splitter, 1)
        return panel

    def _make_table(
        self, columns: Sequence[str], parent: QtWidgets.QWidget
    ) -> QtWidgets.QTableWidget:
        """Return one read only row selected table widget."""

        table = QtWidgets.QTableWidget(parent)
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels(
            [self.tr(title) for title in columns]
        )
        table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        table.verticalHeader().setVisible(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        return table

    def set_result(
        self, result: Optional[types.ClusterResult]
    ) -> None:
        """Show one analysis result (None clears the whole page)."""

        previous_dir = self._dataset_dir()
        self._result = result
        self._path_by_sample = {}
        self._sample_by_id = {}
        self._image_shapes_cache = {}
        self._analysis_options = config_module.AnalysisOptions()
        if result is not None:
            config_value = getattr(result, "config", None)
            analysis = getattr(config_value, "analysis", None)
            if isinstance(analysis, config_module.AnalysisOptions):
                self._analysis_options = analysis
            self._index_samples(result)
        self._sync_marks(previous_dir)
        scopes = (
            list(result.available_scopes)
            if result is not None
            else []
        )
        both = (
            types.SCOPE_OBJECT in scopes
            and types.SCOPE_BACKGROUND in scopes
        )
        self.scope_combo.setVisible(both)
        target = self._scope
        if target not in scopes:
            target = scopes[0] if scopes else types.SCOPE_OBJECT
        self._scope = target
        self._sync_scope_combo()
        self._update_summary()
        self._rebuild_tabs()

    def clear(self) -> None:
        """Reset the page to its empty state (used between runs)."""

        self.set_result(None)

    def set_scope(self, scope: str) -> None:
        """Switch to the object or background result tab set."""

        self._scope = (
            scope if scope in types.SCOPES else types.SCOPE_OBJECT
        )
        self._sync_scope_combo()
        self._rebuild_tabs()

    def current_scope(self) -> str:
        """Return the scope currently shown."""

        return self._scope

    def _sync_scope_combo(self) -> None:
        """Select the combo entry of the current scope without signals."""

        self._updating_scope = True
        try:
            index = self.scope_combo.findData(self._scope)
            if index >= 0:
                self.scope_combo.setCurrentIndex(index)
        finally:
            self._updating_scope = False

    def _on_scope_combo_changed(self, _index: int) -> None:
        """React to the user switching the analysis scope."""

        if self._updating_scope:
            return
        scope = self.scope_combo.currentData()
        if scope in types.SCOPES and scope != self._scope:
            self.set_scope(str(scope))

    def _index_samples(self, result: types.ClusterResult) -> None:
        """Map every sample id of the result to its path and record."""

        sources: List[types.SampleSpec] = []
        embeddings = getattr(result, "embeddings", None)
        if embeddings is not None and embeddings.samples:
            sources.extend(embeddings.samples)
        dataset = getattr(result, "dataset", None)
        if dataset is not None and getattr(dataset, "samples", None):
            sources.extend(dataset.samples)
        for sample in sources:
            self._sample_by_id.setdefault(
                sample.sample_id, sample
            )
            path = self._absolute_path(sample, result)
            if path:
                self._path_by_sample.setdefault(
                    sample.sample_id, path
                )

    def _absolute_path(
        self, sample: types.SampleSpec, result: types.ClusterResult
    ) -> str:
        """Return the absolute image path of one sample, best effort."""

        path = str(sample.image_path or "")
        if path and osp.isabs(path):
            return path
        dataset = getattr(result, "dataset", None)
        root = str(getattr(dataset, "dataset_dir", "") or "")
        if path and root:
            return osp.join(root, path)
        if path:
            return path
        relpath = str(sample.image_relpath or "")
        if relpath and root:
            return osp.join(root, relpath)
        return ""

    def _summary_value(self, key: str) -> Any:
        """Read one summary field through its ordered candidate paths."""

        summary = (
            getattr(self._result, "summary", None)
            if self._result is not None
            else None
        )
        if not isinstance(summary, dict):
            return None
        for path in SUMMARY_SOURCES.get(key, ()):  # type: ignore[arg-type]
            value = _nested(summary, *path)
            if value is not None:
                return value
        return None

    def summary_text(self, key: str) -> str:
        """Return the rendered text of one summary card number."""

        label = self.summary_labels.get(key)
        return label.text() if label is not None else ""

    def _update_summary(self) -> None:
        """Render the seven headline numbers of the current result."""

        for key, _title in SUMMARY_FIELDS:
            value = self._summary_value(key)
            if key == "duplicate_rate":
                text = _format_percent(value)
            elif key == "health":
                text = _format_score(value)
            else:
                text = _format_count(value)
            self.summary_labels[key].setText(text)

    def _analysis(self) -> Optional[types.AnalysisResult]:
        """Return the analysis result of the current scope, or None."""

        if self._result is None:
            return None
        try:
            return self._result.analysis_for(self._scope)
        except ValueError:
            return None

    def _rebuild_tabs(self) -> None:
        """Rebuild the four tabs from the current scope result."""

        analysis = self._analysis()
        self._suppress_open = True
        try:
            self._rebuild_overview(analysis)
            self._rebuild_clusters(analysis)
            self._rebuild_duplicates(analysis)
            self._rebuild_issues(analysis)
        finally:
            self._suppress_open = False

    def _rebuild_overview(
        self, analysis: Optional[types.AnalysisResult]
    ) -> None:
        """Rebuild the class distribution and the warnings tab."""

        scope_label = SCOPE_LABELS.get(self._scope, self._scope)
        if analysis is None:
            self.overview_hint.setText(
                "{}：{}".format(scope_label, EMPTY_TEXT)
            )
            self.warnings_list.clear()
            self.class_table.setRowCount(0)
            self._feed_scatter(None)
            return
        self.overview_hint.setText(
            "{} · {} 个样本 · {} 个簇 · {} 个重复组 · "
            "{} 个疑似问题".format(
                scope_label,
                int(analysis.sample_count),
                len(analysis.clusters),
                len(analysis.duplicates),
                len(analysis.outliers),
            )
        )
        rows = self._class_rows(analysis)
        self.class_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            label, count, share, dup_rate = values
            for column, text in enumerate(
                (
                    label,
                    str(int(count)),
                    _format_ratio(share),
                    _format_ratio(dup_rate),
                )
            ):
                item = QtWidgets.QTableWidgetItem(text)
                self.class_table.setItem(row, column, item)
        warnings: List[str] = []
        if self._result is not None:
            warnings.extend(
                str(item) for item in (self._result.warnings or [])
            )
        warnings.extend(str(item) for item in (analysis.warnings or []))
        self.warnings_list.clear()
        for message in warnings:
            self.warnings_list.addItem(message)
        self._feed_scatter(analysis)

    def _feed_scatter(
        self, analysis: Optional[types.AnalysisResult]
    ) -> None:
        """Feed the PCA scatter of the overview tab from one scope."""

        self._scatter_sample_ids = []
        if analysis is None or analysis.scatter_xy is None:
            self.overview_scatter.set_data(None, None, None)
            self.scatter_hint.setText("")
            return
        try:
            points = np.asarray(analysis.scatter_xy, dtype=float)
        except (TypeError, ValueError):
            points = np.zeros((0, 2), np.float64)
        if points.size == 0 or points.size % 2:
            self.overview_scatter.set_data(None, None, None)
            self.scatter_hint.setText(
                "{}（样本过少或未做 PCA 降维）".format(EMPTY_TEXT)
            )
            return
        points = points.reshape(-1, 2)
        count = int(points.shape[0])
        sample_ids = [str(item) for item in analysis.cluster_of]
        tooltips: List[str] = []
        cluster_ids: List[int] = []
        for index in range(count):
            if index < len(sample_ids):
                sample_id = sample_ids[index]
                tooltips.append(self._caption_for(sample_id))
                try:
                    cluster_id = int(
                        analysis.cluster_of[sample_ids[index]]
                    )
                except (KeyError, TypeError, ValueError):
                    cluster_id = -1
                cluster_ids.append(cluster_id)
            else:
                tooltips.append("样本 {}".format(index))
                cluster_ids.append(-1)
        self._scatter_sample_ids = sample_ids[:count]
        self.overview_scatter.set_data(
            points, np.asarray(cluster_ids, dtype=int), tooltips
        )
        self.overview_scatter.set_color_mode("cluster", {})
        self.scatter_hint.setText(
            "PCA 散点：{} 个样本，按簇着色；"
            "鼠标悬停查看样本，点击可打开对应图片".format(count)
        )

    def _on_scatter_clicked(self, index: int) -> None:
        """Open the image of one clicked scatter point."""

        position = int(index)
        if 0 <= position < len(self._scatter_sample_ids):
            self._open_sample(self._scatter_sample_ids[position])
            return
        self.open_in_main_requested.emit("")

    def _class_rows(
        self, analysis: types.AnalysisResult
    ) -> List[Tuple[str, int, float, float]]:
        """Return (label, count, share, duplicate rate) rows."""

        counts: Dict[str, int] = {}
        if (
            self._result is not None
            and self._result.dataset is not None
        ):
            for sample in self._result.dataset.samples:
                if sample.scope != self._scope:
                    continue
                label = str(sample.label or "（未标注）")
                counts[label] = counts.get(label, 0) + 1
        duplicate_counts: Dict[str, int] = {}
        for group in analysis.duplicates:
            for label, count in (group.labels or {}).items():
                duplicate_counts[str(label)] = duplicate_counts.get(
                    str(label), 0
                ) + max(0, int(count) - 1)
        total = sum(counts.values())
        rows: List[Tuple[str, int, float, float]] = []
        for label in sorted(
            counts, key=lambda item: (-counts[item], str(item))
        ):
            count = counts[label]
            duplicates = duplicate_counts.get(label, 0)
            rows.append(
                (
                    label,
                    count,
                    (count / total) if total else 0.0,
                    (duplicates / count) if count else 0.0,
                )
            )
        for label in sorted(duplicate_counts):
            if label in counts:
                continue
            rows.append((label, 0, 0.0, 0.0))
        return rows

    def _rebuild_clusters(
        self, analysis: Optional[types.AnalysisResult]
    ) -> None:
        """Rebuild the cluster list, the detail panel and the grid."""

        self._scope_clusters = []
        self.cluster_list.clear()
        self.cluster_grid.clear()
        self.cluster_class_table.setRowCount(0)
        self.cluster_detail_label.setText("")
        self.cluster_members_label.setText("")
        self._show_cluster_preview("")
        if analysis is None:
            self.cluster_detail_label.setText(EMPTY_TEXT)
            return
        clusters = sorted(
            analysis.clusters,
            key=lambda item: (
                -int(item.size), int(item.cluster_id)
            ),
        )
        self._scope_clusters = clusters
        for cluster in clusters:
            item = QtWidgets.QListWidgetItem(
                "#{}  {} 个 · {} · 纯度 {}".format(
                    int(cluster.cluster_id),
                    int(cluster.size),
                    str(cluster.dominant_label or "（无）"),
                    _format_ratio(float(cluster.purity)),
                )
            )
            item.setData(
                QtCore.Qt.ItemDataRole.UserRole,
                int(cluster.cluster_id),
            )
            self.cluster_list.addItem(item)
        if not clusters:
            self.cluster_detail_label.setText(EMPTY_TEXT)
            return
        self.cluster_list.setCurrentRow(0)

    def _on_cluster_selected(self, row: int) -> None:
        """Show the members and the details of one selected cluster."""

        if row < 0 or row >= len(self._scope_clusters):
            self.cluster_grid.clear()
            self.cluster_class_table.setRowCount(0)
            self.cluster_detail_label.setText(EMPTY_TEXT)
            self.cluster_members_label.setText("")
            self._show_cluster_preview("")
            return
        cluster = self._scope_clusters[row]
        members = self._cluster_members(cluster)
        cards = self._image_cards(members)
        image_note = (
            "（{} 张图片）".format(len(cards))
            if len(cards) != len(members)
            else ""
        )
        self.cluster_grid.set_items(
            [self._grid_item(sample_id) for sample_id in cards]
        )
        if cards:
            self.cluster_grid.select_sample(cards[0])
        else:
            self._show_cluster_preview("")
        self.cluster_detail_label.setText(
            "簇 #{} · {} 个成员{} · 主类 {} · 纯度 {} · "
            "平均类内相似度 {}".format(
                int(cluster.cluster_id),
                int(cluster.size),
                image_note,
                str(cluster.dominant_label or "（无）"),
                _format_ratio(float(cluster.purity)),
                _format_ratio(float(cluster.mean_intra_cos)),
            )
        )
        distribution = sorted(
            (cluster.label_distribution or {}).items(),
            key=lambda pair: (-int(pair[1]), str(pair[0])),
        )
        self.cluster_class_table.setRowCount(len(distribution))
        for index, (label, count) in enumerate(distribution):
            self.cluster_class_table.setItem(
                index, 0, QtWidgets.QTableWidgetItem(str(label))
            )
            self.cluster_class_table.setItem(
                index, 1, QtWidgets.QTableWidgetItem(str(int(count)))
            )
        representatives = list(cluster.representatives or [])
        self.cluster_members_label.setText(
            "成员 {} 个{}；代表样本：{}".format(
                len(members),
                image_note,
                "、".join(representatives) if representatives
                else "（无）",
            )
        )

    def _cluster_members(self, cluster: types.ClusterInfo) -> List[str]:
        """Return every sample id of one cluster in mapping order."""

        analysis = self._analysis()
        members: List[str] = []
        if analysis is not None:
            members = [
                sample_id
                for sample_id, cluster_id in analysis.cluster_of.items()
                if int(cluster_id) == int(cluster.cluster_id)
            ]
        if not members:
            members = list(cluster.representatives or [])
        return members

    def _cluster_cards(self, cluster: types.ClusterInfo) -> List[str]:
        """Return one sample id per image of one cluster."""

        return self._image_cards(self._cluster_members(cluster))

    def _image_cards(self, sample_ids: Sequence[str]) -> List[str]:
        """Keep one sample per image, preferring the largest target.

        One image may carry several annotated targets that land in the
        same cluster; the thumbnail grid shows that image only once so
        the reviewer does not see the same picture twice.  The largest
        target of every image is kept as its representative crop.
        """

        cards: List[str] = []
        positions: Dict[str, int] = {}
        for sample_id in sample_ids:
            key = self._image_key(sample_id)
            position = positions.get(key)
            if position is None:
                positions[key] = len(cards)
                cards.append(sample_id)
                continue
            if self._target_area(sample_id) > self._target_area(
                cards[position]
            ):
                cards[position] = sample_id
        return cards

    def _image_key(self, sample_id: str) -> str:
        """Return the image identity of one sample for display grouping."""

        sample = self._sample_by_id.get(str(sample_id))
        if sample is not None:
            key = str(sample.image_relpath or sample.image_path or "")
            if key:
                return key
        text = str(sample_id)
        if "#" in text:
            return text.rsplit("#", 1)[0]
        return text

    def _target_area(self, sample_id: str) -> float:
        """Return the bbox area of one target sample, zero without one."""

        box = self._crop_for(sample_id)
        if box is None:
            return 0.0
        return max(0.0, box[2] - box[0]) * max(
            0.0, box[3] - box[1]
        )

    def _caption_for(self, sample_id: str) -> str:
        """Return the caption of one sample: its label and its path."""

        sample = self._sample_by_id.get(sample_id)
        if sample is None:
            return str(sample_id)
        label = str(sample.label or "背景")
        relpath = str(sample.image_relpath or "")
        if not relpath:
            relpath = osp.basename(str(sample.image_path or ""))
        if not relpath:
            relpath = str(sample_id)
        return "{} · {}".format(label, relpath)

    def _path_for(self, sample_id: str) -> str:
        """Return the absolute path of one sample, or an empty string."""

        return str(self._path_by_sample.get(str(sample_id), ""))

    def _grid_item(
        self, sample_id: str, caption: Optional[str] = None
    ) -> ThumbnailItem:
        """Build one thumbnail item, cropping annotated targets."""

        return ThumbnailItem(
            sample_id=str(sample_id),
            path=self._path_for(sample_id),
            caption=(
                self._caption_for(sample_id)
                if caption is None
                else str(caption)
            ),
            crop=self._crop_for(sample_id),
            marked=self.is_marked_sample(sample_id),
        )

    def _crop_for(
        self, sample_id: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """Return the pixel bbox of an annotated target, or None.

        Background samples and samples without a usable box return
        None, which makes the thumbnail show the whole image; the
        loader clamps and pads the box again before cropping.
        """

        sample = self._sample_by_id.get(str(sample_id))
        if sample is None or not sample.is_target:
            return None
        try:
            values = [
                float(sample.bbox[index]) for index in range(4)
            ]
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if values[2] - values[0] <= 0.0 or values[3] - values[1] <= 0.0:
            return None
        return (values[0], values[1], values[2], values[3])

    def _image_shapes(
        self, sample: types.SampleSpec
    ) -> List[geometry.BBox]:
        """Return every annotated box of one source image, cached."""

        relpath = str(sample.image_relpath or "")
        key = relpath or str(sample.image_path or "")
        if key in self._image_shapes_cache:
            return self._image_shapes_cache[key]
        boxes: List[geometry.BBox] = []
        image_path = str(sample.image_path or "")
        if image_path:
            label_path = osp.splitext(image_path)[0] + ".json"
            if osp.isfile(label_path):
                from .. import indexing

                document, _error = indexing.read_labelme(label_path)
                shapes = None
                if isinstance(document, dict):
                    shapes = document.get("shapes")
                if isinstance(shapes, list):
                    for shape in shapes:
                        if not isinstance(shape, dict):
                            continue
                        bbox = geometry.shape_bbox(
                            str(
                                shape.get("shape_type") or "polygon"
                            ),
                            shape.get("points"),
                        )
                        if bbox is not None:
                            boxes.append(bbox)
        self._image_shapes_cache[key] = boxes
        return boxes

    def _other_boxes(self, sample_id: str) -> List[geometry.BBox]:
        """Return the annotated boxes of the image except the target."""

        sample = self._sample_by_id.get(str(sample_id))
        if sample is None:
            return []
        current = self._crop_for(str(sample_id))
        boxes: List[geometry.BBox] = []
        for bbox in self._image_shapes(sample):
            if current is not None and self._same_box(bbox, current):
                continue
            boxes.append(bbox)
        return boxes

    @staticmethod
    def _same_box(
        first: geometry.BBox, second: geometry.BBox
    ) -> bool:
        """Return True when two source boxes are equal within a pixel."""

        return all(
            abs(first[index] - second[index]) <= 0.5
            for index in range(4)
        )

    def _short_name(self, sample_id: str) -> str:
        """Return the image relpath of one sample, or its id."""

        sample = self._sample_by_id.get(str(sample_id))
        if sample is None:
            return str(sample_id)
        relpath = str(sample.image_relpath or "")
        if not relpath:
            relpath = osp.basename(str(sample.image_path or ""))
        return relpath or str(sample_id)

    def _preview_caption(self, sample_id: str, prefix: str) -> str:
        """Return the compact caption of one preview thumbnail."""

        sample = self._sample_by_id.get(str(sample_id))
        label = "" if sample is None else str(sample.label or "")
        name = self._short_name(sample_id)
        if label:
            return "{} · {} · {}".format(prefix, label, name)
        return "{} · {}".format(prefix, name)

    def _duplicate_cards(
        self, group: types.DuplicateGroup
    ) -> List[str]:
        """Return one representative sample per picture of a group."""

        return self._image_cards(
            [str(sample_id) for sample_id in group.members]
        )

    def _duplicate_labels(
        self, group: types.DuplicateGroup
    ) -> Dict[str, int]:
        """Return the picture level label counts of one group."""

        counts: Dict[str, int] = {}
        for sample_id in self._duplicate_cards(group):
            sample = self._sample_by_id.get(sample_id)
            label = "（未知）"
            if sample is not None:
                label = str(sample.label or "背景")
            counts[label] = counts.get(label, 0) + 1
        ordered = sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
        return {label: count for label, count in ordered}

    def _rebuild_duplicates(
        self, analysis: Optional[types.AnalysisResult]
    ) -> None:
        """Rebuild the duplicate group table and its member grid."""

        self._scope_groups = []
        self.duplicate_table.setRowCount(0)
        self.duplicate_grid.clear()
        self.duplicate_hint.setText("")
        self._show_duplicate_preview("")
        if analysis is None:
            self.duplicate_hint.setText(EMPTY_TEXT)
            return
        groups = sorted(
            analysis.duplicates,
            key=lambda item: (
                -len(self._duplicate_cards(item)),
                -len(item.members),
                int(item.group_id),
            ),
        )
        self._scope_groups = groups
        self.duplicate_hint.setText(
            "{} 个重复组（按图片合并，同一张图只显示一张卡片）；"
            "点击一行查看成员，双击在标注窗口打开代表样本".format(
                len(groups)
            )
        )
        self.duplicate_table.setRowCount(len(groups))
        for row, group in enumerate(groups):
            labels = self._duplicate_labels(group)
            label_text = " / ".join(
                "{} {}".format(label, int(count))
                for label, count in labels.items()
            )
            values = (
                "#{}".format(int(group.group_id)),
                str(len(self._duplicate_cards(group))),
                "是" if len(labels) > 1 else "否",
                "{:.2f} - {:.2f}".format(
                    float(group.min_sim), float(group.max_sim)
                ),
                label_text,
            )
            for column, text in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(text))
                if column == 0:
                    item.setData(
                        QtCore.Qt.ItemDataRole.UserRole,
                        int(group.group_id),
                    )
                self.duplicate_table.setItem(row, column, item)

    def _on_duplicate_selected(
        self, row: int, _column: int, _prev_row: int, _prev_col: int
    ) -> None:
        """Show the members of one selected duplicate group."""

        if row < 0 or row >= len(self._scope_groups):
            self.duplicate_grid.clear()
            self._show_duplicate_preview("")
            return
        group = self._scope_groups[row]
        members = self._duplicate_cards(group)
        self.duplicate_grid.set_items(
            [self._grid_item(sample_id) for sample_id in members]
        )
        if members:
            self.duplicate_grid.select_sample(members[0])
        else:
            self._show_duplicate_preview("")

    def _on_duplicate_double_clicked(
        self, row: int, _column: int
    ) -> None:
        """Open the representative of a double clicked duplicate group."""

        if row < 0 or row >= len(self._scope_groups):
            self.open_in_main_requested.emit("")
            return
        group = self._scope_groups[row]
        self._open_sample(str(group.representative or ""))

    def _rebuild_issues(
        self, analysis: Optional[types.AnalysisResult]
    ) -> None:
        """Rebuild the issue table sorted by descending score."""

        self._issue_rows = []
        self.issue_table.setRowCount(0)
        self._show_issue_preview(-1)
        if analysis is None:
            self.issue_hint.setText(EMPTY_TEXT)
            return
        hits = sorted(
            analysis.outliers,
            key=lambda item: -self._issue_score(item),
        )
        self._issue_rows = [
            (hit, str(hit.sample_id)) for hit in hits
        ]
        self.issue_hint.setText(
            "{} 个疑似问题，按分数从高到低排列；"
            "选中一行预览其最近 3 个近邻，"
            "双击在标注窗口打开图片".format(len(hits))
        )
        self.issue_table.setRowCount(len(hits))
        for row, hit in enumerate(hits):
            sample_id = str(hit.sample_id)
            values = (
                self._issue_type(hit),
                self._image_text(hit),
                str(hit.label or "（未标注）"),
                "{:.2f}".format(self._issue_score(hit)),
                self._issue_suggestion(hit),
            )
            for column, text in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(text))
                if column == 0:
                    item.setData(
                        QtCore.Qt.ItemDataRole.UserRole, sample_id
                    )
                self.issue_table.setItem(row, column, item)
        if hits:
            self.issue_table.setCurrentCell(0, 0)

    def _issue_score(self, hit: types.OutlierHit) -> float:
        """Return the rank score of one flagged sample."""

        try:
            priority = float(hit.priority)
        except (TypeError, ValueError):
            priority = 0.0
        if priority > 0.0:
            return priority
        try:
            return abs(float(hit.robust_z))
        except (TypeError, ValueError):
            return 0.0

    def _ordered_flags(self, hit: types.OutlierHit) -> List[str]:
        """Return the flags of one hit, most informative first."""

        flags = [str(item) for item in (hit.flags or ())]
        ordered = [
            item for item in ISSUE_FLAG_PRIORITY if item in flags
        ]
        ordered.extend(
            item for item in flags if item not in ordered
        )
        return ordered

    def _issue_type(self, hit: types.OutlierHit) -> str:
        """Return the Chinese type of one flagged sample."""

        for flag in self._ordered_flags(hit):
            label = ISSUE_TYPE_LABELS.get(flag)
            if label:
                return label
        return ISSUE_TYPE_LABELS["mislabel_suspect"]

    def _issue_suggestion(self, hit: types.OutlierHit) -> str:
        """Return the actionable suggestion of one flagged sample."""

        for flag in self._ordered_flags(hit):
            suggestion = ISSUE_SUGGESTIONS.get(flag)
            if suggestion:
                return suggestion
        return DEFAULT_SUGGESTION

    def _image_text(self, hit: types.OutlierHit) -> str:
        """Return the image text of one flagged sample."""

        sample = self._sample_by_id.get(str(hit.sample_id))
        if sample is None:
            return str(hit.sample_id)
        relpath = str(sample.image_relpath or "")
        if relpath:
            return relpath
        return osp.basename(str(sample.image_path or "")) or str(
            hit.sample_id
        )

    def _on_issue_selected(
        self,
        row: int,
        _column: int = 0,
        _prev_row: int = -1,
        _prev_col: int = -1,
    ) -> None:
        """Preview the nearest neighbours of one selected issue row."""

        self._show_issue_preview(row)

    def _show_issue_preview(self, row: int) -> None:
        """Render one outlier and its nearest samples below the table."""

        if row < 0 or row >= len(self._issue_rows):
            self.issue_preview_label.setText(PREVIEW_EMPTY_HINT)
            self.issue_preview_grid.clear()
            self._show_issue_detail_preview("")
            return
        hit, _sample_id = self._issue_rows[row]
        sample_id = str(hit.sample_id)
        items = [
            self._grid_item(
                sample_id,
                self._preview_caption(sample_id, PREVIEW_OWN_PREFIX),
            )
        ]
        nearest = [
            str(value) for value in (getattr(hit, "nearest", ()) or ())
        ]
        sims = list(getattr(hit, "nearest_sims", ()) or ())
        details = []
        for position, neighbour in enumerate(nearest):
            try:
                similarity = float(sims[position])
            except (IndexError, TypeError, ValueError):
                similarity = None
            if similarity is None:
                prefix = "{}{}".format(
                    PREVIEW_NEAREST_PREFIX, position + 1
                )
                details.append(self._short_name(neighbour))
            else:
                prefix = "{}{} {:.2f}".format(
                    PREVIEW_NEAREST_PREFIX, position + 1, similarity
                )
                details.append(
                    "{}（{:.2f}）".format(
                        self._short_name(neighbour), similarity
                    )
                )
            items.append(
                self._grid_item(
                    neighbour, self._preview_caption(neighbour, prefix)
                )
            )
        self.issue_preview_grid.set_items(items)
        self.issue_preview_grid.select_sample(sample_id)
        title = PREVIEW_TITLE.format(
            self._issue_type(hit),
            str(hit.label or "（未标注）"),
            self._image_text(hit),
        )
        if details:
            detail = PREVIEW_NEAREST_TITLE.format(
                len(details), "、".join(details)
            )
        else:
            detail = PREVIEW_NO_NEAREST
        self.issue_preview_label.setText("{}\n{}".format(title, detail))

    def _preview_text(self, sample_id: str) -> str:
        """Return the detail line of one large preview."""

        parts = [self._caption_for(sample_id)]
        sample = self._sample_by_id.get(str(sample_id))
        if sample is not None:
            width = int(getattr(sample, "width", 0) or 0)
            height = int(getattr(sample, "height", 0) or 0)
            if width > 0 and height > 0:
                parts.append("{}×{}".format(width, height))
        if self.is_marked_sample(str(sample_id)):
            parts.append(PREVIEW_MARKED_NOTE)
        parts.append(PREVIEW_DETAIL_HINT)
        return " · ".join(parts)

    def _show_sample_preview(
        self,
        preview: BigPreviewWidget,
        label: QtWidgets.QLabel,
        sample_id: str,
    ) -> None:
        """Load one sample into one large preview and describe it."""

        value = str(sample_id or "")
        if not value:
            preview.clear()
            label.setText(PREVIEW_DETAIL_EMPTY)
            return
        sample = self._sample_by_id.get(value)
        preview.set_sample(
            value,
            self._path_for(value),
            bbox=self._crop_for(value),
            width=int(getattr(sample, "width", 0) or 0),
            height=int(getattr(sample, "height", 0) or 0),
            other_boxes=self._other_boxes(value),
        )
        preview.set_marked(self.is_marked_sample(value))
        label.setText(self._preview_text(value))

    # ------------------------------------------------------------ marks
    def _dataset_dir(self) -> str:
        """Return the dataset directory of the current result."""

        dataset = getattr(self._result, "dataset", None)
        return str(getattr(dataset, "dataset_dir", "") or "")

    def _sync_marks(self, previous_dir: str) -> None:
        """Keep the marks of a re-analysed dataset, drop foreign ones."""

        current = self._dataset_dir()
        if self._result is None or (
            previous_dir and current and previous_dir != current
        ):
            self._marked.clear()
        allowed: Set[str] = set()
        dataset = getattr(self._result, "dataset", None)
        for record in getattr(dataset, "records", ()) or ():
            relpath = str(getattr(record, "image_relpath", "") or "")
            if relpath:
                allowed.add(relpath)
        for sample in getattr(dataset, "samples", ()) or ():
            relpath = str(getattr(sample, "image_relpath", "") or "")
            if relpath:
                allowed.add(relpath)
        if allowed:
            self._marked &= allowed
        self._update_mark_label()

    def _mark_key(self, sample_id: str) -> Optional[str]:
        """Return the image key one sample is marked by, or None."""

        sample = self._sample_by_id.get(str(sample_id))
        if sample is None:
            return None
        relpath = str(sample.image_relpath or "")
        return relpath or None

    def is_marked_sample(self, sample_id: str) -> bool:
        """Return True when the image of one sample is marked deleted."""

        key = self._mark_key(sample_id)
        return bool(key) and key in self._marked

    def mark_count(self) -> int:
        """Return the amount of images marked as deleted."""

        return len(self._marked)

    def marked_relpaths(self) -> Set[str]:
        """Return a copy of the marked image relative paths."""

        return set(self._marked)

    def mark_sample(self, sample_id: str, marked: bool = True) -> bool:
        """Mark or unmark the image of one sample."""

        key = self._mark_key(sample_id)
        if key is None:
            return False
        if marked:
            self._marked.add(key)
        else:
            self._marked.discard(key)
        self._refresh_marks()
        if marked:
            message = MARKED_STATUS.format(key, len(self._marked))
        else:
            message = UNMARKED_STATUS.format(key, len(self._marked))
        self.set_status(message)
        return True

    def toggle_mark(self, sample_id: str) -> bool:
        """Toggle the delete mark of one sample and return the new state."""

        if self._mark_key(sample_id) is None:
            return False
        self.mark_sample(
            sample_id, not self.is_marked_sample(sample_id)
        )
        return self.is_marked_sample(sample_id)

    def mark_menu(
        self, sample_id: str
    ) -> Optional[QtWidgets.QMenu]:
        """Build the context menu of one thumbnail, or None."""

        if self._mark_key(sample_id) is None:
            return None
        menu = QtWidgets.QMenu(self)
        marked = self.is_marked_sample(sample_id)
        text = UNMARK_ACTION_TEXT if marked else MARK_ACTION_TEXT
        action = menu.addAction(self.tr(text))
        action.setToolTip(self.tr(MARK_ACTION_TOOLTIP))
        action.triggered.connect(
            lambda _checked=False: self.toggle_mark(sample_id)
        )
        return menu

    def _on_thumbnail_context_menu(
        self, sample_id: str, global_pos: QtCore.QPoint
    ) -> None:
        """Show the mark menu of one right clicked thumbnail."""

        menu = self.mark_menu(sample_id)
        if menu is not None:
            menu.exec(global_pos)

    def _refresh_marks(self) -> None:
        """Repaint every grid cell and preview of a mark change."""

        for grid in (
            self.cluster_grid,
            self.duplicate_grid,
            self.issue_preview_grid,
        ):
            grid.refresh_marks(self.is_marked_sample)
        previews = (
            (self.cluster_preview, self.cluster_preview_label),
            (self.duplicate_preview, self.duplicate_preview_label),
            (
                self.issue_detail_preview,
                self.issue_detail_preview_label,
            ),
        )
        for preview, label in previews:
            current = preview.current_sample_id()
            if not current:
                continue
            preview.set_marked(self.is_marked_sample(str(current)))
            label.setText(self._preview_text(str(current)))
        self._update_mark_label()

    def _update_mark_label(self) -> None:
        """Render the amount of marked images in the toolbar."""

        count = len(self._marked)
        self.mark_label.setText(self.tr(MARK_COUNT_TEXT.format(count)))
        self.mark_label.setStyleSheet(
            "color: #c62828;" if count else "color: #5f6368;"
        )

    def _maybe_open_selected(self, sample_id: str) -> None:
        """Open a user selected sample in the main window."""

        value = str(sample_id or "")
        if not value or self._suppress_open:
            return
        self._open_sample(value)

    def _show_cluster_preview(self, sample_id: str) -> None:
        """Show one cluster member in the cluster tab preview."""

        self._show_sample_preview(
            self.cluster_preview,
            self.cluster_preview_label,
            sample_id,
        )
        self._maybe_open_selected(sample_id)

    def _show_duplicate_preview(self, sample_id: str) -> None:
        """Show one duplicate member in the duplicate tab preview."""

        self._show_sample_preview(
            self.duplicate_preview,
            self.duplicate_preview_label,
            sample_id,
        )
        self._maybe_open_selected(sample_id)

    def _show_issue_detail_preview(self, sample_id: str) -> None:
        """Show one issue sample or neighbour in the issue tab preview."""

        self._show_sample_preview(
            self.issue_detail_preview,
            self.issue_detail_preview_label,
            sample_id,
        )
        self._maybe_open_selected(sample_id)

    def _on_issue_double_clicked(self, row: int, _column: int) -> None:
        """Open the image of a double clicked issue row."""

        if row < 0 or row >= len(self._issue_rows):
            self.open_in_main_requested.emit("")
            return
        hit, sample_id = self._issue_rows[row]
        if not sample_id:
            sample_id = str(hit.sample_id)
        self._open_sample(sample_id)

    def _on_focus_toggled(self, enabled: bool) -> None:
        """Apply the auto focus choice to every large preview."""

        for preview in (
            self.cluster_preview,
            self.duplicate_preview,
            self.issue_detail_preview,
        ):
            preview.set_focus_on_load(bool(enabled))

    def _on_grid_activated(self, sample_id: str) -> None:
        """Open the image of an activated thumbnail."""

        self._open_sample(sample_id)

    def _open_sample(self, sample_id: str) -> None:
        """Emit the image path of one sample (empty when unknown)."""

        path = self._path_for(sample_id) if sample_id else ""
        self.open_in_main_requested.emit(path)

    def _open_cluster_sample(self) -> None:
        """Open the sample selected in the cluster grid."""

        sample_id = self.cluster_grid.current_sample_id()
        if sample_id is None and self._scope_clusters:
            row = self.cluster_list.currentRow()
            if row < 0 or row >= len(self._scope_clusters):
                row = 0
            cards = self._cluster_cards(self._scope_clusters[row])
            sample_id = cards[0] if cards else None
        self._open_sample(str(sample_id or ""))

    def _copy_cluster_sample(self) -> None:
        """Copy the path of the sample selected in the cluster grid."""

        self.copy_path(self.cluster_grid.current_sample_id())

    def _open_duplicate_sample(self) -> None:
        """Open the selected duplicate member or the representative."""

        sample_id = self.duplicate_grid.current_sample_id()
        if sample_id is None:
            row = self.duplicate_table.currentRow()
            if 0 <= row < len(self._scope_groups):
                sample_id = str(
                    self._scope_groups[row].representative or ""
                )
        self._open_sample(str(sample_id or ""))

    def _open_issue_sample(self) -> None:
        """Open the image of the selected issue row."""

        row = self.issue_table.currentRow()
        if row < 0 or row >= len(self._issue_rows):
            self.open_in_main_requested.emit("")
            return
        hit, sample_id = self._issue_rows[row]
        self._open_sample(sample_id or str(hit.sample_id))

    def selected_sample_id(self) -> Optional[str]:
        """Return the sample id selected in the active tab, or None."""

        index = self.tabs.currentIndex()
        if index == TAB_CLUSTER:
            return self.cluster_grid.current_sample_id()
        if index == TAB_DUPLICATES:
            return self.duplicate_grid.current_sample_id()
        if index == TAB_ISSUES:
            row = self.issue_table.currentRow()
            if row < 0 or row >= len(self._issue_rows):
                return None
            hit, sample_id = self._issue_rows[row]
            return sample_id or str(hit.sample_id)
        return None

    def copy_selected_path(self) -> None:
        """Copy the image path of the selected sample to the clipboard."""

        self.copy_path(self.selected_sample_id())

    def copy_path(self, sample_id: Optional[str]) -> None:
        """Copy the image path of one sample and report it.

        Args:
            sample_id: The sample whose path should be copied; None is
                reported as a hint instead of raising.
        """

        if not sample_id:
            self.set_status(self.tr(COPY_EMPTY_HINT), error=True)
            return
        path = self._path_for(str(sample_id))
        if not path:
            self.set_status(self.tr(NO_PATH_HINT), error=True)
            return
        application = QtWidgets.QApplication.instance()
        if application is not None:
            application.clipboard().setText(path)
        self.set_status(self.tr(COPY_HINT).format(path))

    def _on_reanalyze_clicked(self) -> None:
        """Open the modal dialog and emit the accepted options."""

        dialog = ReanalysisDialog(self._analysis_options, self)
        try:
            if (
                dialog.exec()
                != QtWidgets.QDialog.DialogCode.Accepted
            ):
                return
            options = dialog.analysis_options()
        finally:
            dialog.deleteLater()
        self.reanalyze_requested.emit(options)

    def set_busy(self, busy: bool) -> None:
        """Disable the actions that would start another job.

        Args:
            busy: True disables re-analysis and export.
        """

        self._busy = bool(busy)
        self.reanalyze_button.setEnabled(not self._busy)
        self.export_zip_button.setEnabled(not self._busy)
        self.split_export_button.setEnabled(not self._busy)
        self.export_button.setEnabled(not self._busy)

    def is_busy(self) -> bool:
        """Return True while the page is locked."""

        return bool(self._busy)

    def set_status(self, text: str, error: bool = False) -> None:
        """Show one status line below the tabs.

        Args:
            text: The Chinese message (empty string clears it).
            error: Paint the line as an error when True.
        """

        self.status_label.setText(str(text or ""))
        self.status_label.setStyleSheet(
            "color: #c62828;" if error else ""
        )

    def status_text(self) -> str:
        """Return the current status line text."""

        return self.status_label.text()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Stop the thumbnail and preview pools when the page closes."""

        for loader in (self._loader, self._big_loader):
            try:
                loader.shutdown()
            except RuntimeError:
                continue
        super().closeEvent(event)
