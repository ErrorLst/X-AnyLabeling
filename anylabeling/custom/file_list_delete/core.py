"""Path rules and the move of the file list delete feature (no Qt at all).

The feature is a project specific addition upstream does not offer: the
context menu of the file list gets one more entry that moves the image
of the clicked row and its label file into the temp trash folder
instead of removing them for good.

This module owns the parts that can be tested without an application:

* which label file belongs to an image - the very same rule the widget
  follows when it loads and saves annotations, so an "annotation
  directory" (output_dir) always wins over the json next to the image;
* where the trash folder of one delete operation lives, and how a name
  inside it is kept unique so that nothing is ever overwritten;
* the move itself, including the partial failure that must never be
  hidden: a file that could not be moved stays where it was.

Nothing here removes a file: every target is moved, and a move that
fails is reported instead of being retried as a delete.
"""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
import tempfile
from dataclasses import dataclass
from typing import Tuple

__all__ = [
    "DeleteOutcome",
    "LABEL_SUFFIX",
    "TRASH_DIRNAME",
    "label_path_for",
    "move_to_trash",
    "trash_dir_for",
    "trash_root",
    "unique_inside",
]

#: Extension of the label file that belongs to an image.
LABEL_SUFFIX = ".json"

#: Folder of the temp directory every moved file goes into.
TRASH_DIRNAME = "dsh-trash"

#: Message of a successful move; the trash folder is appended.
STATUS_OK_FORMAT = "已移入临时目录：%s"

#: First sequence suffix of a name that is already taken.
SEQ_START = 1
_MAX_SEQ = 9999


@dataclass
class DeleteOutcome:
    """Result of one move into the temp trash.

    Attributes:
        status: "ok", "partial" (image moved, label not), "error"
            (nothing moved) or "missing" (the image is not there).
        image: The image path the caller asked for.
        label: The label file the caller asked for, empty when it had
            none to move.
        trash_dir: Folder of this operation, empty when nothing moved.
        moved: Targets inside the trash folder, in move order.
        failures: Sources that could not be moved, with the reason.
        message: Human readable summary for the user.
    """

    status: str
    image: str = ""
    label: str = ""
    trash_dir: str = ""
    moved: Tuple[str, ...] = ()
    failures: Tuple[str, ...] = ()
    message: str = ""


def label_path_for(image_path, output_dir=None):
    """Return the label file the labeling widget uses for one image.

    The rule is copied from the widget on purpose (it is the rule the
    annotations are loaded and saved with): the json next to the image,
    unless an annotation directory is configured - then the json of
    that directory wins and the one next to the image is not read at
    all, so it is not the label file of this image either.
    """

    label_path = osp.splitext(str(image_path))[0] + LABEL_SUFFIX
    if output_dir:
        label_path = osp.join(str(output_dir), osp.basename(label_path))
    return label_path


def trash_root():
    """Return the temp trash folder; it is not created here."""

    return osp.join(tempfile.gettempdir(), TRASH_DIRNAME)


def _stamp(now=None):
    """Return the sortable timestamp of a trash folder or name."""

    if now is None:
        return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if isinstance(now, str):
        return now
    return now.strftime("%Y%m%d-%H%M%S-%f")


def trash_dir_for(now=None):
    """Return the folder of one delete operation, created here.

    One operation gets one folder, so the image and its label file stay
    together and can be restored in one step; a folder that is already
    taken (same timestamp, a second operation in the same microsecond)
    gets a sequence suffix instead of being reused.
    """

    root = trash_root()
    stamp = _stamp(now)
    folder = osp.join(root, stamp)
    seq = 0
    while osp.exists(folder):
        seq += 1
        folder = osp.join(root, "%s-%d" % (stamp, seq))
    os.makedirs(folder, exist_ok=True)
    return folder


def unique_inside(directory, name, exists=None):
    """Return a free path for name inside directory.

    The plain name wins; when it is taken the sequence suffix moves one
    step further, so a file of an earlier operation is never
    overwritten. The predicate may be injected, which keeps the helper
    testable without touching the disk.
    """

    probe = osp.exists if exists is None else exists
    if not name:
        return ""
    candidate = osp.join(str(directory), name)
    if not probe(candidate):
        return candidate
    stem, ext = osp.splitext(name)
    seq = SEQ_START
    while seq <= _MAX_SEQ:
        candidate = osp.join(str(directory), "%s-%d%s" % (stem, seq, ext))
        if not probe(candidate):
            return candidate
        seq += 1
    return osp.join(str(directory), "%s-%s%s" % (stem, _stamp(), ext))


def _targets(image, label):
    """Return the files to move, the image first and without repeats."""

    seen = set()
    targets = []
    for path in (image, label):
        if not path:
            continue
        key = osp.normcase(osp.abspath(str(path)))
        if key in seen:
            continue
        seen.add(key)
        targets.append(str(path))
    return targets


def _failure_message(status, folder, failures):
    detail = "；".join(failures)
    if status == "error":
        return "未能移入临时目录，文件都还在原处：%s" % detail
    return "图片已移入 %s，标签文件移动失败：%s" % (folder, detail)


def move_to_trash(image_path, label_path=""):
    """Move one image and its label file into the temp trash.

    The image is moved first: when that fails nothing else is touched,
    so a label file can never end up in the trash while its image is
    still in place. A label file that does not exist is not an error -
    most images of a fresh folder carry none.

    Args:
        image_path: The image of the file list row.
        label_path: Its label file, empty when it has none.

    Returns:
        A DeleteOutcome; trash_dir is empty when nothing moved.
    """

    image = str(image_path)
    label = str(label_path) if label_path else ""
    if not osp.isfile(image):
        return DeleteOutcome(
            status="missing",
            image=image,
            label=label,
            failures=(image,),
            message="图片已不存在：%s" % image,
        )
    folder = trash_dir_for()
    moved = []
    failures = []
    for index, source in enumerate(_targets(image, label)):
        if not osp.isfile(source):
            continue
        try:
            target = unique_inside(folder, osp.basename(source))
            shutil.move(source, target)
        except OSError as error:
            failures.append("%s（%s）" % (source, error))
            status = "error" if index == 0 else "partial"
            return DeleteOutcome(
                status=status,
                image=image,
                label=label,
                trash_dir=folder,
                moved=tuple(moved),
                failures=tuple(failures),
                message=_failure_message(status, folder, failures),
            )
        moved.append(target)
    return DeleteOutcome(
        status="ok",
        image=image,
        label=label,
        trash_dir=folder,
        moved=tuple(moved),
        message=STATUS_OK_FORMAT % folder,
    )
