"""Bridge between the cluster analysis window and the main window.

Opening a result image in the labeling widget is guarded by the same two
plain attribute checks the model validation window uses: a dirty main
window or a main window with an output directory set is skipped with a
status line instead of a modal dialog.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = ["open_in_main_window"]

NONE_WIDGET_MESSAGE = "未连接主窗口，无法打开图片"
EMPTY_PATH_MESSAGE = "无效的图片路径"
OUTPUT_DIR_MESSAGE = (
    "主窗口已设置输出目录，自动打开会绕过暂存目录（编辑不进导出），已跳过"
)
DIRTY_MESSAGE = "主窗口有未保存的标注，已跳过自动打开（保存后再切换）"


def _status(
    widget: Any,
    status_cb: Optional[Callable[[str], None]],
    message: str,
) -> None:
    """Report one line through the callback or the widget status bar."""

    if status_cb is not None:
        status_cb(message)
        return
    handler = getattr(widget, "status", None)
    if callable(handler):
        try:
            handler(message)
        except Exception:  # noqa: BLE001 - status is best effort
            pass


def open_in_main_window(
    widget: Any,
    image_path: str,
    status_cb: Optional[Callable[[str], None]] = None,
) -> bool:
    """Open one image in the main labeling widget, guarded and non modal.

    Args:
        widget: The labeling widget that owns load_file (may be None).
        image_path: Absolute path of the image to open.
        status_cb: Optional status line callback.

    Returns:
        True when the image was handed to the main window.
    """

    if not image_path:
        _status(widget, status_cb, EMPTY_PATH_MESSAGE)
        return False
    if widget is None:
        _status(widget, status_cb, NONE_WIDGET_MESSAGE)
        return False
    output_dir = getattr(widget, "output_dir", "") or ""
    if output_dir:
        _status(widget, status_cb, OUTPUT_DIR_MESSAGE)
        return False
    if getattr(widget, "dirty", False):
        _status(widget, status_cb, DIRTY_MESSAGE)
        return False

    loader = getattr(widget, "load_file", None)
    if not callable(loader):
        _status(widget, status_cb, NONE_WIDGET_MESSAGE)
        return False
    try:
        loader(image_path)
    except Exception as error:  # noqa: BLE001 - report instead of crashing
        _status(widget, status_cb, "打开图片失败：{}".format(error))
        return False
    return True
