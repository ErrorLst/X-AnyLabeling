"""Tool menu entry of the background data project window."""

from __future__ import annotations

from PyQt6 import QtGui

from anylabeling.views.labeling.utils import qt as qt_utils

from .launcher import launch_background_optimizer

__all__ = [
    "ACTION_ICON",
    "ACTION_ICON_EXT",
    "ACTION_TEXT",
    "ACTION_TIP",
    "install_background_optimizer",
]

ACTION_TEXT = "数据集工程"
ACTION_ICON = "scan-search"
ACTION_ICON_EXT = "svg"
ACTION_TIP = (
    "一个数据集一个工程：导入完整 LabelMe 数据集，自动导出纯缺陷训练集，"
    "推理背景池、主窗口筛选、DINO 去重并导出下一轮训练集"
)


def install_background_optimizer(widget):
    """Append the project action to the Tool menu (idempotent)."""

    menus = getattr(widget, "menus", None)
    menu = getattr(menus, "tool", None)
    if menu is None:
        return None
    existing = getattr(widget, "_background_optimizer_action", None)
    if existing is not None:
        return existing
    action = qt_utils.new_action(
        menu,
        ACTION_TEXT,
        lambda _checked=False: launch_background_optimizer(widget),
        tip=ACTION_TIP,
    )
    action.setIcon(
        QtGui.QIcon(
            qt_utils.new_icon_path(ACTION_ICON, ACTION_ICON_EXT)
        )
    )
    menu.addAction(action)
    widget._background_optimizer_action = action
    return action
