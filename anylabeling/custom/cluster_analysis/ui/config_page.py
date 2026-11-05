"""Configuration page of the dataset cluster analysis window.

The page owns no pipeline state: it turns the form into one
config.ClusterConfig, validates it, persists the mutable parameters and
asks the window to start a run.  A directory edit is debounced into one
scan_requested signal so typing a path never scans a half written
directory.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, Callable, Dict, List, Mapping, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .. import config as config_module
from .. import settings as settings_module
from .. import types
from .reanalysis_dialog import CLUSTER_ALGO_LABELS

__all__ = [
    "CACHE_INFO_TEMPLATE",
    "ConfigPage",
    "DATASET_DROP_HINT",
    "dataset_directory_from_mime",
    "DROP_LOADED_TEMPLATE",
    "IMAGE_FILE_SUFFIXES",
    "SCAN_DEBOUNCE_MS",
    "SCAN_TEXT",
    "SCAN_SUMMARY_TEMPLATE",
]

SCAN_DEBOUNCE_MS = 400
SCAN_TEXT = "扫描中…"
SCAN_IDLE_TEXT = "尚未扫描（选择数据目录后自动扫描）"
MODEL_UNKNOWN_TEXT = "模型状态：未检查"
MODEL_LOCAL_TEMPLATE = "本地模型 local：{}"
CACHE_UNKNOWN_TEXT = "特征缓存：未知"
SCAN_SUMMARY_TEMPLATE = (
    "{images} 张图片 / 有目标 {with_targets} 张·目标样本 {objects} / "
    "无目标 {without_targets} 张 / {classes} 个类别 / "
    "孤儿 json {orphan} / 坏 json {bad}"
)
CACHE_INFO_TEMPLATE = "特征缓存：{entries} 条 / 占用 {size} / 位置：{path}"
NO_CURRENT_DIR_TEXT = "主窗口当前没有打开图片目录"
NO_CURRENT_PROVIDER_TEXT = "未连接主窗口，无法获取当前目录"
DATASET_DIR_TITLE = "选择数据集目录"
MODEL_FILE_TITLE = "选择本地 ONNX 模型"
MODEL_FILE_FILTER = "ONNX 模型 (*.onnx);;所有文件 (*)"
CACHE_CLEAR_TITLE = "清理特征缓存"
CACHE_CLEAR_QUESTION = (
    "将永久删除特征缓存数据库文件（不可恢复），\n"
    "下次运行需要重新提取特征。确定继续？"
)

#: Short Chinese descriptions shown as tooltips on the parameter names and
#: their controls.  They explain what each knob does, not just its range.
PARAM_TIPS = {
    "dataset_dir": (
        "包含图片与同名 LabelMe/X-AnyLabeling json 的目录；"
        "支持子目录，也支持把目录直接拖进窗口"
    ),
    "browse": "选择图片所在的数据目录",
    "use_current": "使用主窗口当前打开图片所在的目录",
    "variant": (
        "DINOv2 模型变体：ViT-S 最快（约 84 MB）；ViT-B 更准但慢约 "
        "4 倍（约 346 MB）；with registers 版本能减少高范数伪影；"
        "INT8 更快但精度略降"
    ),
    "pad_ratio": (
        "目标外框向外扩展的比例：0.10 表示上下左右各扩 10%，"
        "给模型保留更多上下文"
    ),
    "min_object_px": (
        "目标外框（外扩后）任一边小于该像素数时，以中心补到该尺寸再裁剪；"
        "只影响极小目标的裁剪质量，不会丢弃样本；改动会让相关特征缓存失效"
    ),
    "low_res_px": (
        "目标最长边小于该像素数时给样本打 low_res 标记，"
        "写入报告 samples.csv 的 low_res 列供复核筛选；"
        "不影响裁剪、模型输入与聚类结果"
    ),
    "point_half_size_px": (
        "point 类型标注只有一个点、没有外框，用该半径构造一个正方形"
        "裁剪区域"
    ),
    "merge_group": (
        "group_id 是主窗口 Shape 的「组 ID」：同一张图里 group_id 相同的"
        "多个形状属于同一个实例（例如被遮挡拆成两段的目标、一个物体的"
        "多个多边形）。开启后按 group_id 合并：bbox 取并集、只提一个特征；"
        "关闭则每个形状各算一个目标。组 ID 可在主窗口「编辑 → 组 ID 管理器"
        "（Group ID Manager）」里批量设置"
    ),
    "max_images": (
        "只按自然序取前 N 张图片参与分析；0 表示全部。"
        "大目录可先截取少量调试"
    ),
    "max_objects": (
        "每张图最多保留前 N 个目标；0 表示不限制。"
        "用于跳过极端密集的图片"
    ),
    "input_size": (
        "送入 DINOv2 的方形输入尺寸（14 的倍数）：224 最快，"
        "336/448 对小目标更友好但耗时约 2~4 倍"
    ),
    "batch_size": (
        "一次推理同时处理的样本数：越大吞吐越高但占内存，"
        "CPU 上 8 或 16 比较合适"
    ),
    "device": (
        "推理设备；只有安装了 onnxruntime-gpu 且 CUDA 可用时 GPU "
        "才有效，否则自动回退 CPU"
    ),
    "seed": (
        "随机种子：固定后自动选簇数时的抽样与聚类结果可复现"
    ),
    "dup_threshold": (
        "两个样本的 CLS 余弦相似度 >= 该值即归为重复/近重复组；"
        "0.95 较保守，0.90~0.93 更宽松"
    ),
    "knn_k": (
        "计算近邻标签一致率和重复图时使用的近邻数量 k；"
        "类别样本多时 10~15 更稳，小数据 5 即可"
    ),
    "min_class_samples": (
        "某个类别的样本数少于此值时，不参与类质心/离群统计"
        "（小样本统计不可靠）"
    ),
    "outlier_z": (
        "类内离群判定的稳健 z 阈值（基于中位数与 MAD）；"
        "越小越敏感，3.5 是常用起点"
    ),
    "outlier_pct": (
        "每个类别至少检查距离质心最远的前该比例样本，用于小类兜底；"
        "与 z 阈值同时生效"
    ),
    "cluster_algo": (
        "聚类算法：K-Means 自动选簇数 / 手动指定簇数 / 层次聚类"
        "（仅样本 <=5000 可用，超过会回退 K-Means）"
    ),
    "cluster_k": (
        "手动指定的簇数，只在「K-Means（手动指定簇数）」时生效；"
        "0 表示交给自动选择"
    ),
    "pca_dim": (
        "聚类前先 PCA 降维/白化到该维度，减少高维噪声；"
        "0 表示不降维（样本超过 2000 时才启用）"
    ),
    "purity_threshold": (
        "簇内主类占比低于该值视为「类别混杂簇」，"
        "会出现在结果页与报告的风险提示里"
    ),
    "min_cluster_size": (
        "簇大小小于该值时仍会展示，但不会标记为混杂簇/候选新类，"
        "避免小簇噪声"
    ),
    "cache_clear": (
        "永久删除特征缓存数据库文件（不可恢复）；"
        "下次运行会重新提取特征"
    ),
}

HINT_TEXT = (
    "提示：鼠标悬停在参数名或输入框上可查看说明；"
    "清理缓存会永久删除特征缓存文件。"
)

#: Directories (and image files, whose parent directory is used) can be
#: dropped onto the window or the page to become the dataset directory.
IMAGE_FILE_SUFFIXES = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".gif",
    ".heic",
    ".heif",
)
DATASET_DROP_HINT = "可直接把目录拖入窗口作为数据目录"
DROP_LOADED_TEMPLATE = "已载入数据目录：{}"
DROP_BUSY_TEXT = "分析进行中，暂不能更换数据目录"


def dataset_directory_from_mime(mime_data: Any) -> str:
    """Return the dataset directory carried by one drag and drop.

    A dropped directory is used as is; a dropped image file uses its
    parent directory (the usual way to drop a folder content item).

    Args:
        mime_data: The QMimeData of a drag/drop event (may be None).

    Returns:
        The absolute directory path, or "" when the payload carries no
        usable dataset directory.
    """

    if mime_data is None or not mime_data.hasUrls():
        return ""
    for url in mime_data.urls():
        if not url.isLocalFile():
            continue
        path = url.toLocalFile()
        if not path:
            continue
        if osp.isdir(path):
            return osp.abspath(path)
        suffix = osp.splitext(path)[1].lower()
        if osp.isfile(path) and suffix in IMAGE_FILE_SUFFIXES:
            return osp.abspath(osp.dirname(path))
    return ""


def _human_size(size_bytes: int) -> str:
    """Return a compact human readable file size.

    Args:
        size_bytes: A size in bytes (negative values are clamped to 0).

    Returns:
        A string such as 0 B, 12.3 KB or 4.5 MB.
    """

    size = float(max(0, int(size_bytes)))
    for unit in ("B", "KB", "MB"):
        if size < 1024.0 or unit == "MB":
            if unit == "B":
                return "{} B".format(int(size))
            return "{:.1f} {}".format(size, unit)
        size /= 1024.0
    return "{:.1f} MB".format(size)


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


def _row(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """Pack widgets into one horizontal row container."""

    container = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for widget in widgets:
        layout.addWidget(widget)
    return container


def _compact(
    widget: QtWidgets.QWidget, width: int
) -> QtWidgets.QWidget:
    """Cap one form control to a compact width."""

    widget.setMaximumWidth(int(width))
    widget.setMinimumWidth(min(int(width), 90))
    return widget


def _compact_pairs(
    pairs: List[Any], columns: int = 2
) -> QtWidgets.QGridLayout:
    """Lay label/control pairs out in a dense two column grid."""

    grid = QtWidgets.QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(6)
    for index, item in enumerate(pairs):
        label_text = item[0]
        widget = item[1]
        tooltip = item[2] if len(item) > 2 else ""
        row = index // int(columns)
        base = (index % int(columns)) * 2
        if label_text:
            label = QtWidgets.QLabel(label_text)
            label.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight
                | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            if tooltip:
                label.setToolTip(tooltip)
            grid.addWidget(label, row, base)
            grid.addWidget(widget, row, base + 1)
        else:
            grid.addWidget(widget, row, base, 1, 2)
        if tooltip:
            widget.setToolTip(tooltip)
    grid.setColumnStretch(int(columns) * 2, 1)
    return grid


def _group_layout(group: QtWidgets.QGroupBox) -> QtWidgets.QVBoxLayout:
    """Return the dense vertical layout used inside one group box."""

    layout = QtWidgets.QVBoxLayout(group)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(6)
    return layout


def _stat_value(stats: Any, name: str, default: int = 0) -> int:
    """Read one int counter from a ScanStats or a mapping."""

    if stats is None:
        return int(default)
    if isinstance(stats, Mapping):
        raw = stats.get(name, default)
    else:
        raw = getattr(stats, name, default)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return int(default)


class ConfigPage(QtWidgets.QWidget):
    """Form page that owns the configuration of one analysis run.

    Signals:
        start_requested: Emitted with one config.ClusterConfig when the
            form is valid and the user pressed the start button.
        scan_requested: The debounced dataset directory to scan.
        cache_clear_requested: The user confirmed a cache cleanup.
        model_download_requested: The variant key to download, or
            "local" for a user supplied file.
        close_requested: The user pressed the close button.
    """

    start_requested = QtCore.pyqtSignal(object)
    scan_requested = QtCore.pyqtSignal(str)
    cache_clear_requested = QtCore.pyqtSignal()
    model_download_requested = QtCore.pyqtSignal(str)
    close_requested = QtCore.pyqtSignal()

    def __init__(
        self,
        settings: Optional[settings_module.ClusterSettings] = None,
        current_dir_provider: Optional[Callable[[], str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        """Build the page and fill it from the persisted settings.

        Args:
            settings: Optional settings wrapper to load from and to save
                the mutable parameters into.
            current_dir_provider: Callable returning the directory the
                main window currently shows.
            parent: Optional parent widget.
        """

        super().__init__(parent)
        self.setAcceptDrops(True)
        self._settings = settings
        self._current_dir_provider = current_dir_provider
        self._model_path_override = ""
        self._mirror = ""
        self._busy = False
        self._suppress_scan = False
        self._scan_timer = QtCore.QTimer(self)
        self._scan_timer.setSingleShot(True)
        self._scan_timer.setInterval(SCAN_DEBOUNCE_MS)
        self._scan_timer.timeout.connect(self._emit_scan)
        self._build_ui()
        self._load_settings()

    def _build_ui(self) -> None:
        """Create every widget of the page."""

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        self.scroll_area = QtWidgets.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(
            QtWidgets.QFrame.Shape.NoFrame
        )
        self.content = QtWidgets.QWidget(self.scroll_area)
        content_layout = QtWidgets.QVBoxLayout(self.content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(8)
        self.hint_label = QtWidgets.QLabel(
            self.tr(HINT_TEXT), self.content
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #666;")
        content_layout.addWidget(self.hint_label)
        content_layout.addWidget(self._build_dataset_group())
        content_layout.addWidget(self._build_model_group())
        content_layout.addWidget(self._build_advanced_group())
        content_layout.addWidget(self._build_analysis_group())
        content_layout.addWidget(self._build_cache_row())
        content_layout.addStretch(1)
        self.scroll_area.setWidget(self.content)
        outer.addWidget(self.scroll_area, 1)

        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(18)
        outer.addWidget(self.status_label)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        self.start_button = QtWidgets.QPushButton(
            self.tr("开始分析"), self
        )
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self._on_start_clicked)
        buttons.addWidget(self.start_button)
        self.close_button = QtWidgets.QPushButton(
            self.tr("关闭"), self
        )
        self.close_button.clicked.connect(
            self.close_requested.emit
        )
        buttons.addWidget(self.close_button)
        outer.addLayout(buttons)

    def _build_dataset_group(self) -> QtWidgets.QGroupBox:
        """Build the dataset directory row and the scan summary."""

        group = QtWidgets.QGroupBox(self.tr("数据集"), self)
        self.dataset_group = group
        layout = _group_layout(group)
        self.dataset_edit = QtWidgets.QLineEdit(group)
        # let a dropped directory reach the page instead of being
        # inserted into the line edit as text
        self.dataset_edit.setAcceptDrops(False)
        self.dataset_edit.setPlaceholderText(
            self.tr(
                "选择包含图片与同名 json 的目录（含子目录），"
                "或直接把目录拖进窗口"
            )
        )
        self.dataset_edit.textChanged.connect(
            self._on_dataset_dir_changed
        )
        self.dataset_edit.setMinimumWidth(320)
        _compact(self.dataset_edit, 560)
        self.dataset_edit.setToolTip(
            self.tr(PARAM_TIPS["dataset_dir"])
        )
        self.browse_button = QtWidgets.QPushButton(
            self.tr("浏览…"), group
        )
        self.browse_button.setToolTip(self.tr(PARAM_TIPS["browse"]))
        self.browse_button.clicked.connect(self.browse_dataset)
        _compact(self.browse_button, 90)
        self.use_current_button = QtWidgets.QPushButton(
            self.tr("使用主窗口当前目录"), group
        )
        self.use_current_button.setToolTip(
            self.tr(PARAM_TIPS["use_current"])
        )
        self.use_current_button.clicked.connect(
            self.use_current_directory
        )
        _compact(self.use_current_button, 200)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(QtWidgets.QLabel(self.tr("数据目录"), group))
        row.addWidget(self.dataset_edit, 1)
        row.addWidget(self.browse_button)
        row.addWidget(self.use_current_button)
        layout.addLayout(row)
        self.scan_summary_label = QtWidgets.QLabel(
            self.tr(SCAN_IDLE_TEXT), group
        )
        self.scan_summary_label.setWordWrap(True)
        layout.addWidget(self.scan_summary_label)
        return group

    def _build_model_group(self) -> QtWidgets.QGroupBox:
        """Build the model variant combo, its status and the buttons."""

        group = QtWidgets.QGroupBox(
            self.tr("特征模型（DINOv2 ONNX）"), self
        )
        self.model_group = group
        layout = _group_layout(group)
        self.variant_combo = QtWidgets.QComboBox(group)
        for key, name in config_module.variant_choices():
            self.variant_combo.addItem(self.tr(name), key)
        _compact(self.variant_combo, 420)
        self.variant_combo.setToolTip(self.tr(PARAM_TIPS["variant"]))
        model_row = QtWidgets.QHBoxLayout()
        model_row.setSpacing(6)
        model_label = QtWidgets.QLabel(self.tr("模型变体"), group)
        model_label.setToolTip(self.tr(PARAM_TIPS["variant"]))
        model_row.addWidget(model_label)
        model_row.addWidget(self.variant_combo)
        model_row.addStretch(1)
        layout.addLayout(model_row)
        self.model_status_label = QtWidgets.QLabel(
            self.tr(MODEL_UNKNOWN_TEXT), group
        )
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)
        self.download_button = QtWidgets.QPushButton(
            self.tr("下载/重新下载"), group
        )
        self.download_button.clicked.connect(
            self._on_download_clicked
        )
        self.local_model_button = QtWidgets.QPushButton(
            self.tr("选择本地文件…"), group
        )
        self.local_model_button.clicked.connect(
            self.browse_local_model
        )
        self.open_cache_button = QtWidgets.QPushButton(
            self.tr("打开缓存目录"), group
        )
        self.open_cache_button.clicked.connect(
            self.open_cache_directory
        )
        for button in (
            self.download_button,
            self.local_model_button,
            self.open_cache_button,
        ):
            _compact(button, 200)
        self.download_button.setToolTip(
            self.tr(
                "从 hf-mirror 下载当前模型变体，并按大小与 sha256 校验"
            )
        )
        self.local_model_button.setToolTip(
            self.tr("选择一个已经导出的 DINOv2 ONNX 文件，不联网")
        )
        self.open_cache_button.setToolTip(
            self.tr("打开模型缓存目录，可查看已下载的文件")
        )
        buttons_row = QtWidgets.QHBoxLayout()
        buttons_row.setSpacing(6)
        buttons_row.addWidget(self.download_button)
        buttons_row.addWidget(self.local_model_button)
        buttons_row.addWidget(self.open_cache_button)
        buttons_row.addStretch(1)
        layout.addLayout(buttons_row)
        return group

    def _build_advanced_group(self) -> QtWidgets.QGroupBox:
        """Build the crop, sampling, inference and seed controls."""

        group = QtWidgets.QGroupBox(
            self.tr("高级参数（裁剪、采样与推理）"), self
        )
        self.advanced_group = group
        layout = _group_layout(group)
        self.pad_ratio_spin = _compact(
            _double_spin(0.0, 1.0, 0.05, 2, 0.10, group), 120
        )
        self.min_object_px_spin = _compact(
            _int_spin(1, 512, 8, group), 120
        )
        self.low_res_px_spin = _compact(
            _int_spin(8, 4096, 32, group), 120
        )
        self.point_half_size_spin = _compact(
            _int_spin(4, 512, 32, group), 120
        )
        self.merge_group_check = QtWidgets.QCheckBox(
            self.tr("把同组形状合并成一个目标（同 group_id）"), group
        )
        self.merge_group_check.setChecked(True)
        self.merge_group_check.setToolTip(
            self.tr(PARAM_TIPS["merge_group"])
        )
        self.merge_group_check.setMaximumWidth(360)
        self.max_images_spin = _int_spin(
            0, 1000000, 0, group
        )
        self.max_images_spin.setSpecialValueText(self.tr("不限"))
        _compact(self.max_images_spin, 110)
        self.max_objects_spin = _int_spin(0, 100000, 0, group)
        self.max_objects_spin.setSpecialValueText(self.tr("不限"))
        _compact(self.max_objects_spin, 110)
        self.input_size_combo = QtWidgets.QComboBox(group)
        for size in config_module.INPUT_SIZES:
            self.input_size_combo.addItem(str(size), int(size))
        _compact(self.input_size_combo, 110)
        self.batch_size_spin = _compact(
            _int_spin(1, 32, 8, group), 120
        )
        self.device_combo = QtWidgets.QComboBox(group)
        for device in config_module.DEVICES:
            self.device_combo.addItem(
                self.tr("CPU") if device == "cpu" else self.tr("GPU"),
                device,
            )
        _compact(self.device_combo, 110)
        self.seed_spin = _compact(
            _int_spin(0, 2147483647, 42, group), 140
        )
        pairs = [
            (
                self.tr("目标外扩比例"),
                self.pad_ratio_spin,
                self.tr(PARAM_TIPS["pad_ratio"]),
            ),
            (
                self.tr("最小目标尺寸（px）"),
                self.min_object_px_spin,
                self.tr(PARAM_TIPS["min_object_px"]),
            ),
            (
                self.tr("低分辨率阈值（px）"),
                self.low_res_px_spin,
                self.tr(PARAM_TIPS["low_res_px"]),
            ),
            (
                self.tr("点目标裁剪半径（px）"),
                self.point_half_size_spin,
                self.tr(PARAM_TIPS["point_half_size_px"]),
            ),
            (
                self.tr("最大图片数"),
                self.max_images_spin,
                self.tr(PARAM_TIPS["max_images"]),
            ),
            (
                self.tr("每图最大目标数"),
                self.max_objects_spin,
                self.tr(PARAM_TIPS["max_objects"]),
            ),
            (
                self.tr("输入尺寸"),
                self.input_size_combo,
                self.tr(PARAM_TIPS["input_size"]),
            ),
            (
                self.tr("批大小"),
                self.batch_size_spin,
                self.tr(PARAM_TIPS["batch_size"]),
            ),
            (
                self.tr("推理设备"),
                self.device_combo,
                self.tr(PARAM_TIPS["device"]),
            ),
            (
                self.tr("随机种子"),
                self.seed_spin,
                self.tr(PARAM_TIPS["seed"]),
            ),
        ]
        layout.addWidget(self.merge_group_check)
        self.advanced_grid = _compact_pairs(pairs, columns=2)
        layout.addLayout(self.advanced_grid)
        return group

    def _build_analysis_group(self) -> QtWidgets.QGroupBox:
        """Build the cheap analysis parameters of the run."""

        group = QtWidgets.QGroupBox(self.tr("分析参数"), self)
        self.analysis_group = group
        layout = _group_layout(group)
        self.dup_threshold_spin = _compact(
            _double_spin(0.5, 0.999, 0.01, 3, 0.95, group), 120
        )
        self.dup_threshold_spin.setToolTip(
            self.tr(PARAM_TIPS["dup_threshold"])
        )
        self.knn_k_spin = _compact(_int_spin(1, 100, 5, group), 120)
        self.min_class_samples_spin = _compact(
            _int_spin(2, 10000, 10, group), 120
        )
        self.outlier_z_spin = _compact(
            _double_spin(1.0, 10.0, 0.1, 2, 3.5, group), 120
        )
        self.outlier_pct_spin = _compact(
            _double_spin(0.0, 50.0, 0.5, 1, 2.0, group), 120
        )
        self.outlier_pct_spin.setSuffix(" %")
        self.cluster_algo_combo = QtWidgets.QComboBox(group)
        for key in config_module.CLUSTER_ALGOS:
            label = CLUSTER_ALGO_LABELS.get(key, key)
            self.cluster_algo_combo.addItem(self.tr(label), key)
        self.cluster_algo_combo.currentIndexChanged.connect(
            self._sync_cluster_k
        )
        _compact(self.cluster_algo_combo, 240)
        self.cluster_k_spin = _compact(
            _int_spin(0, 100, 0, group), 120
        )
        self.pca_dim_spin = _compact(
            _int_spin(0, 1024, 128, group), 120
        )
        self.purity_threshold_spin = _compact(
            _double_spin(0.0, 1.0, 0.05, 2, 0.70, group), 120
        )
        self.min_cluster_size_spin = _compact(
            _int_spin(2, 10000, 5, group), 120
        )
        pairs = [
            (
                self.tr("重复阈值（0.5-0.999）"),
                self.dup_threshold_spin,
                self.tr(PARAM_TIPS["dup_threshold"]),
            ),
            (
                self.tr("近邻数 k"),
                self.knn_k_spin,
                self.tr(PARAM_TIPS["knn_k"]),
            ),
            (
                self.tr("最小类别样本数"),
                self.min_class_samples_spin,
                self.tr(PARAM_TIPS["min_class_samples"]),
            ),
            (
                self.tr("离群 z 阈值"),
                self.outlier_z_spin,
                self.tr(PARAM_TIPS["outlier_z"]),
            ),
            (
                self.tr("离群样本比例上限"),
                self.outlier_pct_spin,
                self.tr(PARAM_TIPS["outlier_pct"]),
            ),
            (
                self.tr("聚类算法"),
                self.cluster_algo_combo,
                self.tr(PARAM_TIPS["cluster_algo"]),
            ),
            (
                self.tr("手动簇数（0=自动）"),
                self.cluster_k_spin,
                self.tr(PARAM_TIPS["cluster_k"]),
            ),
            (
                self.tr("PCA 维度（0=不降维）"),
                self.pca_dim_spin,
                self.tr(PARAM_TIPS["pca_dim"]),
            ),
            (
                self.tr("簇纯度阈值"),
                self.purity_threshold_spin,
                self.tr(PARAM_TIPS["purity_threshold"]),
            ),
            (
                self.tr("最小簇大小"),
                self.min_cluster_size_spin,
                self.tr(PARAM_TIPS["min_cluster_size"]),
            ),
        ]
        self.analysis_grid = _compact_pairs(pairs, columns=2)
        layout.addLayout(self.analysis_grid)
        self._sync_cluster_k()
        return group

    def _build_cache_row(self) -> QtWidgets.QWidget:
        """Build the cache information line with its cleanup button."""

        container = QtWidgets.QWidget(self)
        self.cache_row = container
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.cache_label = QtWidgets.QLabel(
            self.tr(CACHE_UNKNOWN_TEXT), container
        )
        self.cache_label.setWordWrap(True)
        self.clear_cache_button = QtWidgets.QPushButton(
            self.tr("清理缓存（永久删除）"), container
        )
        self.clear_cache_button.clicked.connect(
            self.request_cache_clear
        )
        _compact(self.clear_cache_button, 240)
        self.clear_cache_button.setToolTip(
            self.tr(PARAM_TIPS["cache_clear"])
        )
        layout.addWidget(self.cache_label, 1)
        layout.addWidget(self.clear_cache_button)
        return container

    def _load_settings(self) -> None:
        """Fill the form from the persisted settings, best effort."""

        if self._settings is None:
            return
        try:
            model_options = self._settings.load_model()
        except Exception as error:  # noqa: BLE001 - never block the page
            self.set_status(
                "读取模型设置失败：{}".format(error), error=True
            )
            model_options = config_module.ModelOptions()
        self._apply_model_options(model_options)
        try:
            analysis_options = self._settings.load_analysis()
        except Exception as error:  # noqa: BLE001 - never block the page
            self.set_status(
                "读取分析设置失败：{}".format(error), error=True
            )
            analysis_options = config_module.AnalysisOptions()
        self._apply_analysis_options(analysis_options)
        try:
            dataset_fields = self._settings.load_dataset_fields()
        except Exception as error:  # noqa: BLE001 - never block the page
            self.set_status(
                "读取数据集设置失败：{}".format(error), error=True
            )
            dataset_fields = {}
        self._apply_dataset_fields(dataset_fields)

    def _apply_model_options(
        self, options: config_module.ModelOptions
    ) -> None:
        """Fill the model controls from one ModelOptions snapshot."""

        index = self.variant_combo.findData(str(options.variant))
        if index >= 0:
            self.variant_combo.setCurrentIndex(index)
        index = self.input_size_combo.findData(
            int(options.input_size)
        )
        if index >= 0:
            self.input_size_combo.setCurrentIndex(index)
        self.batch_size_spin.setValue(int(options.batch_size))
        index = self.device_combo.findData(str(options.device))
        if index >= 0:
            self.device_combo.setCurrentIndex(index)
        self._model_path_override = str(
            options.model_path_override or ""
        )
        self._mirror = str(options.mirror or "")
        if self._model_path_override:
            self.set_model_status(
                MODEL_LOCAL_TEMPLATE.format(
                    self._model_path_override
                )
            )

    def _apply_analysis_options(
        self, options: config_module.AnalysisOptions
    ) -> None:
        """Fill the analysis controls from one AnalysisOptions."""

        self.dup_threshold_spin.setValue(
            float(options.dup_threshold)
        )
        self.knn_k_spin.setValue(int(options.knn_k))
        self.min_class_samples_spin.setValue(
            int(options.min_class_samples)
        )
        self.outlier_z_spin.setValue(float(options.outlier_z))
        self.outlier_pct_spin.setValue(
            float(options.outlier_pct) * 100.0
        )
        index = self.cluster_algo_combo.findData(
            str(options.cluster_algo)
        )
        self.cluster_algo_combo.setCurrentIndex(
            index if index >= 0 else 0
        )
        self.cluster_k_spin.setValue(int(options.cluster_k))
        self.pca_dim_spin.setValue(int(options.pca_dim))
        self.purity_threshold_spin.setValue(
            float(options.purity_threshold)
        )
        self.min_cluster_size_spin.setValue(
            int(options.min_cluster_size)
        )
        self.seed_spin.setValue(int(options.seed))
        self._sync_cluster_k()

    def _apply_dataset_fields(self, fields: Mapping[str, Any]) -> None:
        """Fill the dataset controls from the persisted field mapping."""

        values = dict(fields or {})
        self.pad_ratio_spin.setValue(
            float(values.get("pad_ratio", 0.10))
        )
        self.min_object_px_spin.setValue(
            int(float(values.get("min_object_px", 8.0)))
        )
        self.low_res_px_spin.setValue(
            int(float(values.get("low_res_px", 32.0)))
        )
        self.point_half_size_spin.setValue(
            int(float(values.get("point_half_size_px", 32.0)))
        )
        self.merge_group_check.setChecked(
            bool(values.get("merge_group_shapes", True))
        )
        self.max_images_spin.setValue(
            int(values.get("max_images", 0))
        )
        self.max_objects_spin.setValue(
            int(values.get("max_objects_per_image", 0))
        )

    def _apply_dataset_options(
        self, options: config_module.DatasetOptions
    ) -> None:
        """Fill the dataset controls and the directory from one snapshot."""

        self._suppress_scan = True
        try:
            self.dataset_edit.setText(str(options.dataset_dir or ""))
            self.pad_ratio_spin.setValue(float(options.pad_ratio))
            self.min_object_px_spin.setValue(
                int(float(options.min_object_px))
            )
            self.low_res_px_spin.setValue(
                int(float(options.low_res_px))
            )
            self.point_half_size_spin.setValue(
                int(float(options.point_half_size_px))
            )
            self.merge_group_check.setChecked(
                bool(options.merge_group_shapes)
            )
            self.max_images_spin.setValue(int(options.max_images))
            self.max_objects_spin.setValue(
                int(options.max_objects_per_image)
            )
        finally:
            self._suppress_scan = False

    def _sync_cluster_k(self) -> None:
        """Enable the manual cluster count only for the manual algo."""

        manual = str(
            self.cluster_algo_combo.currentData() or ""
        ) == "kmeans-manual"
        self.cluster_k_spin.setEnabled(manual)

    def dataset_dir(self) -> str:
        """Return the directory currently typed into the field."""

        return self.dataset_edit.text().strip()

    def set_dataset_dir(self, directory: str) -> None:
        """Write one directory into the field (debounced scan included)."""

        self.dataset_edit.setText(str(directory or ""))

    def selected_variant(self) -> str:
        """Return the registry key of the selected model variant."""

        value = self.variant_combo.currentData()
        variant = str(value or "")
        if variant not in config_module.MODEL_VARIANTS:
            return config_module.DEFAULT_VARIANT
        return variant

    def set_selected_variant(self, key: str) -> None:
        """Select one model variant by registry key."""

        index = self.variant_combo.findData(str(key))
        if index >= 0:
            self.variant_combo.setCurrentIndex(index)

    def selected_input_size(self) -> int:
        """Return the selected square input size."""

        value = self.input_size_combo.currentData()
        try:
            size = int(value)
        except (TypeError, ValueError):
            return 224
        return size if size in config_module.INPUT_SIZES else 224

    def selected_device(self) -> str:
        """Return the selected inference device."""

        value = str(self.device_combo.currentData() or "cpu")
        return value if value in config_module.DEVICES else "cpu"

    def model_path_override(self) -> str:
        """Return the user supplied local ONNX path (may be empty)."""

        return str(self._model_path_override or "")

    def set_local_model_path(self, path: str) -> None:
        """Use one local ONNX file instead of the managed cache."""

        self._model_path_override = str(path or "")
        if self._model_path_override:
            self.set_model_status(
                MODEL_LOCAL_TEMPLATE.format(
                    self._model_path_override
                )
            )
        else:
            self.set_model_status(self.tr(MODEL_UNKNOWN_TEXT))

    def config(self) -> config_module.ClusterConfig:
        """Build the complete configuration from the form."""

        dataset = config_module.DatasetOptions(
            dataset_dir=self.dataset_dir(),
            pad_ratio=float(self.pad_ratio_spin.value()),
            min_object_px=float(self.min_object_px_spin.value()),
            low_res_px=float(self.low_res_px_spin.value()),
            point_half_size_px=float(
                self.point_half_size_spin.value()
            ),
            merge_group_shapes=bool(
                self.merge_group_check.isChecked()
            ),
            max_images=int(self.max_images_spin.value()),
            max_objects_per_image=int(
                self.max_objects_spin.value()
            ),
        )
        model = config_module.ModelOptions(
            variant=self.selected_variant(),
            input_size=self.selected_input_size(),
            batch_size=int(self.batch_size_spin.value()),
            device=self.selected_device(),
            model_path_override=self.model_path_override(),
            mirror=str(self._mirror or ""),
        )
        analysis = config_module.AnalysisOptions(
            dup_threshold=float(self.dup_threshold_spin.value()),
            knn_k=int(self.knn_k_spin.value()),
            min_class_samples=int(
                self.min_class_samples_spin.value()
            ),
            outlier_z=float(self.outlier_z_spin.value()),
            outlier_pct=float(
                self.outlier_pct_spin.value()
            ) / 100.0,
            cluster_algo=str(
                self.cluster_algo_combo.currentData()
                or "kmeans-auto"
            ),
            cluster_k=int(self.cluster_k_spin.value()),
            pca_dim=int(self.pca_dim_spin.value()),
            purity_threshold=float(
                self.purity_threshold_spin.value()
            ),
            min_cluster_size=int(
                self.min_cluster_size_spin.value()
            ),
            seed=int(self.seed_spin.value()),
        )
        return config_module.ClusterConfig(
            dataset=dataset, model=model, analysis=analysis
        )

    def apply_config(self, config: config_module.ClusterConfig) -> None:
        """Fill every control from one configuration snapshot."""

        if config is None:
            return
        self._suppress_scan = True
        try:
            self._apply_dataset_options(config.dataset)
            self._apply_model_options(config.model)
            self._apply_analysis_options(config.analysis)
        finally:
            self._suppress_scan = False

    def validate(self) -> List[str]:
        """Return the human readable problems of the current form."""

        return config_module.validate_config(self.config())

    def browse_dataset(self) -> None:
        """Ask for a dataset directory with the file dialog."""

        start = self.dataset_dir()
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr(DATASET_DIR_TITLE), start
        )
        if path:
            self.dataset_edit.setText(path)

    def use_current_directory(self) -> None:
        """Fill the field with the directory the main window shows."""

        if self._current_dir_provider is None:
            self.set_status(
                self.tr(NO_CURRENT_PROVIDER_TEXT), error=True
            )
            return
        try:
            directory = self._current_dir_provider()
        except Exception as error:  # noqa: BLE001 - report, never crash
            self.set_status(
                "读取主窗口当前目录失败：{}".format(error),
                error=True,
            )
            return
        directory = str(directory or "").strip()
        if not directory:
            self.set_status(
                self.tr(NO_CURRENT_DIR_TEXT), error=True
            )
            return
        self.dataset_edit.setText(directory)
        self.set_status(
            "已填入主窗口当前目录：{}".format(directory)
        )

    def browse_local_model(self) -> None:
        """Ask for one local ONNX file and use it for the next run."""

        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr(MODEL_FILE_TITLE),
            "",
            self.tr(MODEL_FILE_FILTER),
        )
        if path:
            self.set_local_model_path(path)
            self.model_download_requested.emit("local")

    def open_cache_directory(self) -> None:
        """Open the model cache directory or report its path."""

        try:
            path = config_module.models_dir()
        except Exception as error:  # noqa: BLE001 - report, never crash
            self.set_status(
                "无法定位模型缓存目录：{}".format(error),
                error=True,
            )
            return
        if not osp.isdir(path):
            self.set_status(
                "模型缓存目录尚未创建：{}".format(path)
            )
            return
        opened = QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(path)
        )
        if not opened:
            self.set_status(
                "无法自动打开目录，请手动打开：{}".format(path)
            )

    def request_cache_clear(self) -> None:
        """Ask for confirmation and emit the cleanup request."""

        answer = QtWidgets.QMessageBox.question(
            self,
            self.tr(CACHE_CLEAR_TITLE),
            self.tr(CACHE_CLEAR_QUESTION),
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self.cache_clear_requested.emit()

    def set_cache_info(
        self, entries: int, size_bytes: int, path: str
    ) -> None:
        """Show the amount, the size and the location of the cache.

        Args:
            entries: Amount of cached feature rows.
            size_bytes: Size of the cache files in bytes.
            path: Location of the cache directory.
        """

        self.cache_label.setText(
            CACHE_INFO_TEMPLATE.format(
                entries=int(entries),
                size=_human_size(size_bytes),
                path=str(path or ""),
            )
        )

    def set_scan_summary(
        self,
        stats: Optional[types.ScanStats],
        classes: Optional[Dict[str, int]] = None,
    ) -> None:
        """Show the counters of the last dataset scan.

        Args:
            stats: The scan counters, or None while a scan runs.
            classes: The class histogram of the scanned dataset.
        """

        if stats is None:
            self.set_scanning()
            return
        text = SCAN_SUMMARY_TEMPLATE.format(
            images=_stat_value(stats, "images"),
            with_targets=_stat_value(stats, "images_with_targets"),
            objects=_stat_value(stats, "object_samples"),
            without_targets=_stat_value(
                stats, "images_without_targets"
            ),
            classes=len(classes or {}),
            orphan=_stat_value(stats, "orphan_json"),
            bad=_stat_value(stats, "bad_json"),
        )
        self.scan_summary_label.setStyleSheet("")
        self.scan_summary_label.setText(text)

    def set_scanning(self) -> None:
        """Announce that a directory scan is running."""

        self.scan_summary_label.setStyleSheet("")
        self.scan_summary_label.setText(self.tr(SCAN_TEXT))

    def set_scan_error(self, message: str) -> None:
        """Show a failed scan in red in the scan summary line."""

        self.scan_summary_label.setStyleSheet("color: #c62828;")
        self.scan_summary_label.setText(str(message or ""))

    def set_model_status(
        self, text: str, error: bool = False
    ) -> None:
        """Show one model status line, optionally in red.

        Args:
            text: The Chinese status text.
            error: Paint the line as an error when True.
        """

        self.model_status_label.setText(str(text or ""))
        self.model_status_label.setStyleSheet(
            "color: #c62828;" if error else ""
        )

    def model_status_text(self) -> str:
        """Return the current model status text."""

        return self.model_status_label.text()

    def set_status(self, text: str, error: bool = False) -> None:
        """Show one status line at the bottom of the page.

        Args:
            text: The Chinese status text (may be empty to clear it).
            error: Paint the line as an error when True.
        """

        self.status_label.setText(str(text or ""))
        self.status_label.setStyleSheet(
            "color: #c62828;" if error else ""
        )

    def status_text(self) -> str:
        """Return the current status line text."""

        return self.status_label.text()

    def set_busy(self, busy: bool) -> None:
        """Lock the form while a scan or a run is in progress.

        Args:
            busy: True disables the inputs and the start button; the
                close button stays available.
        """

        self._busy = bool(busy)
        if self._busy:
            self._scan_timer.stop()
        self.content.setEnabled(not self._busy)
        self.start_button.setEnabled(not self._busy)

    def is_busy(self) -> bool:
        """Return True while the form is locked."""

        return bool(self._busy)

    def flush_pending_scan(self) -> None:
        """Emit a debounced scan immediately when one is pending."""

        pending = self._scan_timer.isActive()
        self._scan_timer.stop()
        if pending:
            self._emit_scan()

    def dragEnterEvent(  # noqa: N802
        self, event: QtGui.QDragEnterEvent
    ) -> None:
        """Accept a drag that carries a directory or an image file."""

        if dataset_directory_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:  # noqa: N802
        """Keep accepting the drag while it moves over the page."""

        if dataset_directory_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:  # noqa: N802
        """Use the dropped directory as the dataset directory."""

        directory = dataset_directory_from_mime(event.mimeData())
        if not directory:
            super().dropEvent(event)
            return
        if self._busy:
            self.set_status(self.tr(DROP_BUSY_TEXT), error=True)
            event.ignore()
            return
        self.set_dataset_dir(directory)
        self.set_status(self.tr(DROP_LOADED_TEMPLATE).format(directory))
        event.acceptProposedAction()

    def _on_dataset_dir_changed(self, _text: str) -> None:
        """Restart the scan debounce after one directory edit."""

        if self._suppress_scan:
            return
        self._scan_timer.stop()
        self._scan_timer.start()
        self.set_scanning()

    def _emit_scan(self) -> None:
        """Emit the current directory for a scan."""

        self.scan_requested.emit(self.dataset_dir())

    def _on_download_clicked(self) -> None:
        """Ask the window to download the selected model variant."""

        self.model_download_requested.emit(self.selected_variant())

    def save_settings(self) -> None:
        """Persist the mutable parameters without starting a run.

        Raises:
            Exception: Whatever the settings store raises; callers that
                only want a best effort save wrap this call.
        """

        if self._settings is None:
            return
        options = self.config()
        self._settings.save(
            options.dataset, options.model, options.analysis
        )

    def _on_start_clicked(self) -> None:
        """Validate, persist and request one analysis run."""

        problems = self.validate()
        if problems:
            self.set_status(
                "\n".join(problems), error=True
            )
            return
        self.set_status("")
        options = self.config()
        if self._settings is not None:
            try:
                self.save_settings()
            except Exception as error:  # noqa: BLE001 - run anyway
                self.set_status(
                    "保存参数失败（本次仍会分析）：{}".format(error),
                    error=True,
                )
        self.start_requested.emit(options)
