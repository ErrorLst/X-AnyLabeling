"""Tool menu entry of the target inference window."""

from __future__ import annotations

from PyQt6 import QtGui

from anylabeling.views.labeling.utils import qt as qt_utils

from .launcher import launch_target_inference

__all__ = [
    "ACTION_ICON",
    "ACTION_ICON_EXT",
    "ACTION_TEXT",
    "ACTION_TIP",
    "install_target_inference",
]

ACTION_TEXT = "目标推理筛选"
ACTION_ICON = "scan-search"
ACTION_ICON_EXT = "svg"
ACTION_TIP = (
    "选择数据目录、ONNX、class.txt、文件正则、阈值和分类；"
    "推理匹配图片，把达标目标与生成的 LabelMe json 输出到指定目录"
)


def install_target_inference(widget):
    """Append the inference action to the Tool menu (idempotent)."""

    menus = getattr(widget, "menus", None)
    menu = getattr(menus, "tool", None)
    if menu is None:
        return None
    existing = getattr(widget, "_target_inference_action", None)
    if existing is not None:
        return existing
    action = qt_utils.new_action(
        menu,
        ACTION_TEXT,
        lambda _checked=False: launch_target_inference(widget),
        tip=ACTION_TIP,
    )
    action.setIcon(
        QtGui.QIcon(
            qt_utils.new_icon_path(ACTION_ICON, ACTION_ICON_EXT)
        )
    )
    menu.addAction(action)
    widget._target_inference_action = action
    return action
