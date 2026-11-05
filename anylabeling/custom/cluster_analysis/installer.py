"""Tool menu entry of the dataset cluster analysis window.

The feature never touches an upstream file beyond the two mount lines of
`LabelingWidget.__init__`: this module appends the entry to the live
Tool menu at runtime, therefore the upstream menu tuple stays untouched.
Installing twice cannot add a second entry.
"""

from __future__ import annotations

from PyQt6 import QtGui

from anylabeling.views.labeling.utils import qt as qt_utils

from .launcher import launch_cluster_analysis

__all__ = [
    "ACTION_ICON",
    "ACTION_ICON_EXT",
    "ACTION_TEXT",
    "ACTION_TIP",
    "install_cluster_analysis",
]

ACTION_TEXT = "聚类分析"
ACTION_ICON = "scan-search"
ACTION_ICON_EXT = "svg"
ACTION_TIP = (
    "按 DINOv2 特征对数据集做聚类与数据体检："
    "重复/近重复、疑似错标、类别混杂与候选新类"
)


def install_cluster_analysis(widget):
    """Attach the cluster analysis action to the Tool menu of widget.

    Args:
        widget: The labeling widget to extend.  It has to expose
            `menus.tool`.

    Returns:
        The installed QAction, or None when the widget has no Tool menu.
    """

    menus = getattr(widget, "menus", None)
    menu = getattr(menus, "tool", None)
    if menu is None:
        return None
    existing = getattr(widget, "_cluster_analysis_action", None)
    if existing is not None:
        return existing

    action = qt_utils.new_action(
        menu,
        ACTION_TEXT,
        lambda _checked=False: launch_cluster_analysis(widget),
        tip=ACTION_TIP,
    )
    action.setIcon(
        QtGui.QIcon(qt_utils.new_icon_path(ACTION_ICON, ACTION_ICON_EXT))
    )
    menu.addAction(action)
    widget._cluster_analysis_action = action
    return action
