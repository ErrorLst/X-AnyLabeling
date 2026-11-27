"""Delete a file list row by moving it into the temp trash.

The tool is a project specific addition upstream does not offer, so it
lives inside anylabeling/custom and is attached to the labeling widget
from the mount lines of LabelingWidget: one import, one call in the
constructor and one hook inside the method that builds the context menu
of the file list.

The entry it appends moves the image of the clicked row and its label
file into <temp>/dsh-trash/<timestamp>/ - one folder per operation, so
the pair can be restored in one step - and then drops the row. When the
row that was moved is the file on the canvas, the next row is loaded
(the previous one at the end of the list). Nothing is ever removed for
good, and a failed move is reported instead of being retried as a
delete.

Modules:

* core - path rules and the move, no Qt at all;
* installer - the menu entry, the list surgery and the navigation.

Behaviour contract: the label file is the one the widget itself loads
and saves (an annotation directory always wins over the json next to
the image); a missing image, a refused unsaved-annotations question or
the keep-previous mode abort the operation before anything moves; the
file list is changed with its signals blocked, so upstream never loads
a file this feature did not choose.
"""

from .core import (
    DeleteOutcome,
    label_path_for,
    move_to_trash,
    trash_dir_for,
    unique_inside,
)
from .installer import (
    ACTION_TEXT,
    ACTION_TIP,
    FileListDeleteController,
    append_delete_action,
    install_file_list_delete,
)

__all__ = [
    "ACTION_TEXT",
    "ACTION_TIP",
    "DeleteOutcome",
    "FileListDeleteController",
    "append_delete_action",
    "install_file_list_delete",
    "label_path_for",
    "move_to_trash",
    "trash_dir_for",
    "unique_inside",
]
