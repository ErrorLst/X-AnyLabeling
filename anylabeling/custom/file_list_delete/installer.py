"""Context menu entry, list surgery and navigation of the delete feature.

The context menu of the file list is built by the widget itself right
before it is shown, so there is nothing to wrap from the outside: the
feature adds exactly one hook call to pop_file_list_menu that appends
one more entry to that very menu, and owns everything that happens
after the entry is clicked.

Behaviour contract:

* the entry is appended after the two copy entries, behind a separator;
* a click moves the clicked row (not the selected one - the file list
  swallows the right button press, so the selection never moves) into
  the temp trash and then drops the row;
* when the moved row is the file the canvas shows, the next row is
  loaded (the previous one when it was the last row); when the list
  runs empty the canvas is reset and the image actions are disabled;
* a missing image, a refused "unsaved annotations" question or the
  keep-previous mode abort the whole operation before anything is
  moved - and a failed move is reported, never retried as a delete.
"""

from __future__ import annotations

import os.path as osp

from PyQt6 import QtCore, QtWidgets

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils import qt as qt_utils

from . import core

__all__ = [
    "ACTION_TEXT",
    "ACTION_TIP",
    "FileListDeleteController",
    "append_delete_action",
    "install_file_list_delete",
]

#: Text of the context menu entry.
ACTION_TEXT = "删除（移入临时目录）"

#: Tooltip of the context menu entry.
ACTION_TIP = "把图片和同名 json 移到系统临时目录，可从那里恢复"

#: Title of every warning this feature pops up.
WARN_TITLE = "移入临时目录"

#: Warning of the keep-previous mode; the same reason upstream refuses a
#: delete: the shapes of the moved image would be carried over.
KEEP_PREV_TEXT = (
    "请先关闭「保留上一张标注」（View -> Keep Previous Annotation）再删除，"
    "否则上一张的标注会被带到下一张图片。"
)

#: Status bar line of a successful move; the trash folder is appended.
STATUS_OK_FORMAT = "已移入临时目录：%s"

#: Status bar line when the image moved but its label file did not.
STATUS_PARTIAL_FORMAT = "已移入临时目录（部分失败）：%s"

#: How long the status bar line stays, in milliseconds.
STATUS_DELAY = 6000


def install_file_list_delete(widget):
    """Attach the delete controller to a widget, once.

    The controller lives on the widget as
    _file_list_delete_controller: installing again reuses it, so the
    context menu hook and the mount point of the constructor can both
    call this without creating a second controller.

    Args:
        widget: The labeling widget to extend.

    Returns:
        The controller of that widget.
    """

    controller = getattr(widget, "_file_list_delete_controller", None)
    if controller is None:
        controller = FileListDeleteController(widget)
        widget._file_list_delete_controller = controller
    return controller


def append_delete_action(widget, menu, image_path):
    """Append the delete entry to the file list context menu.

    The path is captured here, when the menu is built: the row can be
    gone by the time the entry is clicked (another operation, a file
    moved outside the application), and the entry still has to act on
    the row the user clicked.

    Args:
        widget: The labeling widget whose file list is on screen.
        menu: The context menu the upstream method just built.
        image_path: The image of the clicked row.

    Returns:
        The appended QAction.
    """

    controller = install_file_list_delete(widget)
    action = qt_utils.new_action(
        menu,
        ACTION_TEXT,
        icon="trash",
        tip=ACTION_TIP,
    )
    action.triggered.connect(
        lambda _checked=False: controller.request(image_path)
    )
    menu.addSeparator()
    menu.addAction(action)
    return action


class FileListDeleteController:
    """Move the file of one file list row into the temp trash."""

    def __init__(self, widget):
        self.widget = widget

    # ---------------------------------------------------------- request

    def request(self, image_path):
        """Schedule the removal for after the context menu closed.

        The entry is clicked inside the modal event loop of QMenu.exec;
        touching the file list there would rebuild it under the menu
        that is still closing, so the work is queued on the event loop
        the widget already offers.
        """

        callback = lambda: self.remove(image_path)
        queue = getattr(self.widget, "queue_event", None)
        if callable(queue):
            queue(callback)
            return
        QtCore.QTimer.singleShot(0, callback)

    # ----------------------------------------------------------- remove

    def remove(self, image_path):
        """Move one row's image and label file, then refresh the list.

        Args:
            image_path: The image of the row the user clicked.

        Returns:
            True when the files were moved, False when nothing was moved
            (the image is gone, the user cancelled the unsaved
            annotations question, or the keep-previous mode is on).
        """

        widget = self.widget
        image_path = str(image_path)
        if self._keep_prev():
            self._warn(KEEP_PREV_TEXT)
            return False
        row, next_path, was_current = self._locate(image_path)
        if was_current and getattr(widget, "dirty", False):
            may_continue = getattr(widget, "may_continue", None)
            if callable(may_continue) and not may_continue():
                return False
        outcome = core.move_to_trash(
            image_path, self._label_path(image_path, was_current)
        )
        if outcome.status in ("missing", "error"):
            self._warn(outcome.message)
            return False
        if row is not None:
            self._take_row(row, next_path)
        if was_current:
            self._show_next(next_path)
        else:
            self._call("update_browse_actions")
        self._report(outcome)
        return True

    # ------------------------------------------------------------ state

    def _keep_prev(self):
        """Return whether the keep-previous mode is on."""

        config = getattr(self.widget, "_config", None)
        getter = getattr(config, "get", None)
        if not callable(getter):
            return False
        return bool(getter("keep_prev", False))

    @staticmethod
    def _same(left, right):
        """Return whether two paths name the same file."""

        if not left or not right:
            return False
        return osp.normcase(osp.abspath(str(left))) == osp.normcase(
            osp.abspath(str(right))
        )

    def _locate(self, image_path):
        """Return (row, neighbour, is the file on the canvas).

        The neighbour is read before the row is taken: after the
        takeItem the indexes of the rows below it have moved.
        """

        widget = self.widget
        items = getattr(widget, "file_list_widget", None)
        index = getattr(widget, "fn_to_index", None) or {}
        row = index.get(image_path)
        if row is None and items is not None:
            for candidate in range(items.count()):
                if items.item(candidate).text() == image_path:
                    row = candidate
                    break
        next_path = ""
        if items is not None and row is not None:
            if row + 1 < items.count():
                next_path = items.item(row + 1).text()
            elif row - 1 >= 0:
                next_path = items.item(row - 1).text()
        elif items is not None and items.count() > 0:
            # The row is gone but the file still is: the list did not
            # lose it, so the canvas may well show it. Fall back to the
            # first row instead of leaving an empty canvas behind.
            next_path = items.item(0).text()
        return row, next_path, self._is_current(image_path)

    def _is_current(self, image_path):
        """Return whether the canvas shows that image right now."""

        widget = self.widget
        if self._same(getattr(widget, "filename", None), image_path):
            return True
        get_image_file = getattr(widget, "get_image_file", None)
        if not callable(get_image_file):
            return False
        try:
            current = get_image_file()
        except (AttributeError, TypeError, ValueError):
            return False
        return self._same(current, image_path)

    def _label_path(self, image_path, was_current):
        """Return the label file to move with that image.

        For the file that is on the canvas the widget itself is asked,
        which also covers a json that was opened under another name;
        every other row uses the plain rule of the widget.
        """

        label = core.label_path_for(
            image_path, getattr(self.widget, "output_dir", None)
        )
        if not was_current:
            return label
        get_label_file = getattr(self.widget, "get_label_file", None)
        if not callable(get_label_file):
            return label
        try:
            current = get_label_file()
        except (AttributeError, TypeError, ValueError):
            return label
        return str(current) if current else label

    # ------------------------------------------------------- file list

    def _take_row(self, row, next_path):
        """Drop one row and keep the row map and the selection right.

        The signals of the list are blocked around the surgery: upstream
        answers a moved selection with a full load of that row, which
        would load a file before this feature has decided which one to
        show (or before the canvas was reset at all).
        """

        widget = self.widget
        items = getattr(widget, "file_list_widget", None)
        if items is None or row is None or not 0 <= row < items.count():
            return
        blocked = items.blockSignals(True)
        try:
            items.takeItem(row)
            widget.fn_to_index = {
                items.item(i).text(): i for i in range(items.count())
            }
            target = widget.fn_to_index.get(next_path)
            if target is not None:
                items.setCurrentRow(target)
        finally:
            items.blockSignals(blocked)

    def _show_next(self, next_path):
        """Reset the canvas and show the neighbour, or an empty canvas."""

        widget = self.widget
        self._call("reset_state")
        if next_path:
            widget.filename = next_path
            load = getattr(widget, "load_file", None)
            if callable(load):
                load(next_path)
            return
        self._call("toggle_actions", False)

    # ------------------------------------------------------- reporting

    def _report(self, outcome):
        """Write the status bar line, the log line and the warnings."""

        if outcome.status == "partial":
            text = STATUS_PARTIAL_FORMAT % outcome.trash_dir
        else:
            text = STATUS_OK_FORMAT % outcome.trash_dir
        self._status(text)
        logger.info(
            "file list delete: %s -> %s", outcome.image, outcome.trash_dir
        )
        if outcome.status == "partial":
            self._warn(outcome.message)

    def _status(self, text):
        """Write one line into the status bar of the widget."""

        status = getattr(self.widget, "status", None)
        if callable(status):
            try:
                status(text, STATUS_DELAY)
                return
            except (AttributeError, RuntimeError, TypeError):
                pass
        status_bar = getattr(self.widget, "statusBar", None)
        if not callable(status_bar):
            return
        try:
            status_bar().showMessage(text, STATUS_DELAY)
        except (AttributeError, RuntimeError):
            return

    def _warn(self, text):
        """Show one warning box, parented by the widget when it is one."""

        widget = self.widget
        parent = widget if isinstance(widget, QtWidgets.QWidget) else None
        QtWidgets.QMessageBox.warning(parent, WARN_TITLE, text)

    def _call(self, name, *args):
        """Call an optional widget method, ignoring a missing one."""

        method = getattr(self.widget, name, None)
        if not callable(method):
            return None
        try:
            return method(*args)
        except (AttributeError, RuntimeError, TypeError):
            return None
