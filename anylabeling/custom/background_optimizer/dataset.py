"""LabelMe dataset scanning, validation and copying."""

from __future__ import annotations

import os
import os.path as osp
import shutil
from typing import Any, Callable, Dict, List, Optional

from . import config, labels
from .types import ScanItem, ScanResult

ProgressFn = Callable[[str, int, int, str], None]


def iter_image_relpaths(root: str) -> List[str]:
    """Return every image below root in natural order."""

    base = str(root or "")
    if not base or not osp.isdir(base):
        return []
    result: List[str] = []
    for current, dirs, files in os.walk(base):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            if osp.splitext(name)[1].lower() not in config.IMAGE_EXTENSIONS:
                continue
            absolute = osp.join(current, name)
            relpath = osp.relpath(absolute, base).replace(os.sep, "/")
            result.append(relpath)
    result.sort(key=config.natural_key)
    return result


def sidecar_path(image_path: str) -> str:
    return osp.splitext(image_path)[0] + ".json"


def probe_image(path: str):
    """Return (width, height, exif_orientation, error)."""

    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            orientation = None
            try:
                orientation = image.getexif().get(274)
            except Exception:  # noqa: BLE001
                orientation = None
        return int(width), int(height), orientation, ""
    except Exception as error:  # noqa: BLE001
        return 0, 0, None, str(error) or type(error).__name__


def _report(
    progress: Optional[ProgressFn], stage: str, done: int, total: int, msg: str
) -> None:
    if progress is not None:
        progress(stage, int(done), int(total), msg)


def scan_dataset(
    root: str,
    classes: List[str],
    task: str,
    progress: Optional[ProgressFn] = None,
    cancel: Any = None,
) -> ScanResult:
    """Scan a complete LabelMe dataset and validate train export rules."""

    result = ScanResult(root=str(root))
    relpaths = iter_image_relpaths(root)
    total = len(relpaths)
    image_stems = set()
    for index, relpath in enumerate(relpaths):
        if cancel is not None and cancel.is_set():
            raise config.ExportCancelled("已取消")
        image_path = osp.join(root, *relpath.split("/"))
        label_path = sidecar_path(image_path)
        image_stems.add(osp.normcase(osp.splitext(image_path)[0]))
        doc = None
        if osp.isfile(label_path):
            doc = labels.read_labelme(label_path)
            if doc is None:
                result.errors.append(
                    "标注文件无法解析：%s" % relpath
                )
                continue
        shapes = doc.get("shapes") if doc else []
        if not isinstance(shapes, list):
            result.errors.append("shapes 不是列表：%s" % relpath)
            continue
        if any(not isinstance(shape, dict) for shape in shapes):
            result.errors.append("shapes 含非对象条目：%s" % relpath)
            continue
        width, height, orientation, error = probe_image(image_path)
        if shapes:
            missing = sorted(
                {
                    labels.shape_label(shape)
                    for shape in shapes
                    if labels.shape_label(shape) not in classes
                }
            )
            if missing:
                result.errors.append(
                    "%s：类别不在 class.txt：%s"
                    % (relpath, "，".join(missing))
                )
                continue
            if error:
                result.errors.append(
                    "%s：图片无法读取（%s）" % (relpath, error)
                )
                continue
            if not labels.has_usable_shape(doc, task):
                result.errors.append(
                    "%s：没有 %s 可用的检测框/多边形"
                    % (relpath, config.TASK_LABELS.get(task, task))
                )
                continue
            result.labeled.append(
                ScanItem(
                    relpath=relpath,
                    image_path=image_path,
                    label_path=label_path,
                    doc=doc,
                    width=width,
                    height=height,
                    origin="labeled",
                )
            )
        else:
            reason = ""
            if error:
                reason = "unreadable:%s" % error
                result.warnings.append(
                    "%s：背景图无法读取（%s）" % (relpath, error)
                )
            elif orientation not in (None, 1):
                reason = "rotated"
                result.warnings.append(
                    "%s：背景图带 EXIF 旋转，已跳过推理" % relpath
                )
            result.background.append(
                ScanItem(
                    relpath=relpath,
                    image_path=image_path,
                    label_path=label_path if osp.isfile(label_path) else "",
                    doc=doc,
                    width=width,
                    height=height,
                    origin="background",
                    reason=reason,
                )
            )
        _report(progress, "scan", index + 1, total, "扫描 %d/%d" % (index + 1, total))

    # Orphan JSONs (no image of the same stem) are warnings only.
    for current, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in names:
            if name.startswith(".") or not name.lower().endswith(".json"):
                continue
            stem = osp.splitext(osp.join(current, name))[0]
            if osp.normcase(stem) not in image_stems:
                result.orphan_json += 1
    if result.orphan_json:
        result.warnings.append(
            "有 %d 个 json 没有同名图片，已忽略" % result.orphan_json
        )
    return result


def copy_dataset(
    source: str,
    target: str,
    progress: Optional[ProgressFn] = None,
    cancel: Any = None,
) -> None:
    """Copy images and sidecar JSONs, preserving relative paths."""

    relpaths = iter_image_relpaths(source)
    total = len(relpaths)
    for index, relpath in enumerate(relpaths):
        if cancel is not None and cancel.is_set():
            raise config.ExportCancelled("已取消")
        src_image = osp.join(source, *relpath.split("/"))
        dst_image = osp.join(target, *relpath.split("/"))
        os.makedirs(osp.dirname(dst_image), exist_ok=True)
        shutil.copy2(src_image, dst_image)
        src_label = sidecar_path(src_image)
        if osp.isfile(src_label):
            shutil.copy2(src_label, sidecar_path(dst_image))
        _report(progress, "copy", index + 1, total, "复制 %d/%d" % (index + 1, total))
