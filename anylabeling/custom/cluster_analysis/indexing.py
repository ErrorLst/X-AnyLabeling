"""Dataset discovery: images, LabelMe labels and feature samples.

The scan is read only: it never writes to the dataset directory.  It
applies the fixed sampling rule of the feature - an image with at least
one valid target yields one sample per target, an image without any
valid target yields one whole image background sample - and returns a
types.DatasetIndex that the pipeline turns into embeddings.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from PIL import Image

from . import config, geometry, types

__all__ = [
    "IMAGE_EXTENSIONS",
    "iter_image_relpaths",
    "natural_key",
    "read_labelme",
    "scan_dataset",
]

#: Image extensions accepted by the dataset scan (lower case).
IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
)

_DIGITS_RE = re.compile(r"(\d+)")
_PROGRESS_EVERY = 25
_EXIF_ORIENTATION_TAG = 274
_BACKGROUND_LABEL = "背景"


class _Target(NamedTuple):
    """One parsed target before sample creation."""

    shape_index: int
    label: str
    shape_type: str
    bbox: geometry.BBox
    group_id: Optional[int]


def natural_key(value: str) -> list:
    """Return a sort key that compares embedded numbers numerically.

    Args:
        value: Text to tokenize, e.g. a file name.

    Returns:
        A list of (kind, value) tuples; digit chunks are compared as
        integers and every other chunk as lower case text.
    """

    key = []
    for chunk in _DIGITS_RE.split(str(value)):
        if not chunk:
            continue
        if chunk.isdigit():
            key.append((0, int(chunk)))
        else:
            key.append((1, chunk.lower()))
    return key


def read_labelme(path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read one LabelMe json file without raising.

    Args:
        path: Absolute path of the json file.

    Returns:
        A pair (document, error): document is the parsed dict on
        success; otherwise it is None and error carries a Chinese
        reason suitable for the warning list.
    """

    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            document = json.load(handle)
    except FileNotFoundError:
        return (None, "标注文件不存在")
    except UnicodeDecodeError as error:
        return (None, "标注文件编码无法识别：{}".format(error))
    except OSError as error:
        return (None, "标注文件无法读取：{}".format(error))
    except ValueError as error:
        return (None, "JSON 解析失败：{}".format(error))
    if not isinstance(document, dict):
        return (None, "标注文件内容不是 JSON 对象")
    return (document, None)


def iter_image_relpaths(dataset_dir) -> List[str]:
    """Return the relative paths of every image below a directory.

    Hidden files and hidden sub directories are skipped.  Paths use
    "/" as separator and are sorted naturally, so img_2.jpg comes
    before img_10.jpg.

    Args:
        dataset_dir: Root directory of the dataset.

    Returns:
        The sorted relative paths; an empty list when the directory
        does not exist.
    """

    root = str(dataset_dir or "")
    if not root or not os.path.isdir(root):
        return []
    relpaths = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            extension = os.path.splitext(name)[1].lower()
            if extension not in IMAGE_EXTENSIONS:
                continue
            absolute = os.path.join(current, name)
            relpath = os.path.relpath(absolute, root)
            relpaths.append(relpath.replace(os.sep, "/"))
    relpaths.sort(key=natural_key)
    return relpaths


def _as_positive_int(value) -> Optional[int]:
    """Return value as a positive int, or None when it is not one."""

    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    if number <= 0:
        return None
    return number


def _as_group_id(value) -> Optional[int]:
    """Return the LabelMe group id of a shape, or None."""

    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _size_from_json(document) -> Tuple[int, int]:
    """Return the image size stored in a LabelMe document, or (0, 0)."""

    if not isinstance(document, dict):
        return (0, 0)
    width = _as_positive_int(document.get("imageWidth"))
    height = _as_positive_int(document.get("imageHeight"))
    if width is None or height is None:
        return (0, 0)
    return (width, height)


def _tags_of(document) -> Tuple[str, ...]:
    """Return the top level string tags of a LabelMe document."""

    if not isinstance(document, dict):
        return ()
    raw = document.get("tags")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(item for item in raw if isinstance(item, str))


def _probe_image(path) -> Tuple[int, int, Optional[int], Optional[str]]:
    """Return (width, height, exif orientation, error) of an image."""

    try:
        with Image.open(path) as image:
            width, height = image.size
            orientation = None
            try:
                orientation = image.getexif().get(_EXIF_ORIENTATION_TAG)
            except Exception:
                orientation = None
    except Exception as error:
        reason = str(error) or type(error).__name__
        return (0, 0, None, reason)
    return (int(width), int(height), orientation, None)


def _parse_shapes(
    shapes: List[Any],
    point_half_size_px: float,
) -> Tuple[List[_Target], int]:
    """Parse LabelMe shapes into targets, counting skipped entries."""

    targets: List[_Target] = []
    warned = 0
    for shape_index, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            warned += 1
            continue
        label = str(shape.get("label", "")).strip()
        shape_type = str(shape.get("shape_type") or "polygon")
        bbox = geometry.shape_bbox(
            shape_type,
            shape.get("points"),
            point_half_size_px=point_half_size_px,
        )
        if not label or bbox is None:
            warned += 1
            continue
        targets.append(
            _Target(
                shape_index=shape_index,
                label=label,
                shape_type=shape_type,
                bbox=bbox,
                group_id=_as_group_id(shape.get("group_id")),
            )
        )
    return (targets, warned)


def _merge_targets(targets: List[_Target]) -> List[_Target]:
    """Merge the targets that share a LabelMe group id per image."""

    members: Dict[int, List[_Target]] = {}
    for target in targets:
        if target.group_id is not None:
            members.setdefault(target.group_id, []).append(target)
    merged: List[_Target] = []
    emitted = set()
    for target in targets:
        group_id = target.group_id
        if group_id is None:
            merged.append(target)
            continue
        if group_id in emitted:
            continue
        emitted.add(group_id)
        group = members[group_id]
        bbox = geometry.merge_bboxes([item.bbox for item in group])
        if bbox is None:
            continue
        merged.append(
            _Target(
                shape_index=min(item.shape_index for item in group),
                label=group[0].label,
                shape_type="group",
                bbox=bbox,
                group_id=group_id,
            )
        )
    return merged


def _background_label(tags: Tuple[str, ...]) -> str:
    """Return the label of a whole image background sample."""

    for tag in tags:
        text = str(tag).strip()
        if text:
            return text
    return _BACKGROUND_LABEL


def _count_orphan_json(root: str, image_relpaths: List[str]) -> int:
    """Count json files that have no sibling image of the same stem."""

    if not root or not os.path.isdir(root):
        return 0
    image_stems = set()
    for relpath in image_relpaths:
        absolute = os.path.join(root, *relpath.split("/"))
        image_stems.add(os.path.normcase(os.path.splitext(absolute)[0]))
    count = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in files:
            if name.startswith(".") or not name.lower().endswith(".json"):
                continue
            stem = os.path.splitext(os.path.join(current, name))[0]
            if os.path.normcase(stem) not in image_stems:
                count += 1
    return count


def _report_progress(progress, done: int, total: int) -> None:
    """Report the scan progress every few images."""

    if progress is None:
        return
    if done % _PROGRESS_EVERY == 0:
        progress("scan", done, total, "扫描 {}/{}".format(done, total))


def scan_dataset(
    dataset_dir,
    options: config.DatasetOptions,
    cancel=None,
    progress=None,
) -> types.DatasetIndex:
    """Scan a dataset directory and build the fixed sample index.

    Rule: an image with at least one valid target yields one object
    sample per target; an image without any valid target (no json,
    empty shape list, every shape invalid) yields one whole image
    background sample.  An image that cannot be opened is skipped with
    a warning and produces no sample.

    Args:
        dataset_dir: Root directory of the dataset.
        options: Scan and crop options; max_images limits the amount of
            images and max_objects_per_image the amount of targets.
        cancel: Optional types.CancelToken; it is checked between two
            images.
        progress: Optional types.ProgressFn; it receives the "scan"
            stage every 25 images.

    Returns:
        The types.DatasetIndex with records, samples, classes, counters
        and human readable warnings.
    """

    root = str(dataset_dir or "")
    index = types.DatasetIndex(dataset_dir=root)
    warnings = index.warnings
    all_relpaths = iter_image_relpaths(root)
    limit = int(options.max_images) if options.max_images else 0
    relpaths = all_relpaths[:limit] if limit > 0 else list(all_relpaths)
    total = len(relpaths)
    stats = {
        "images": 0,
        "labeled_images": 0,
        "images_with_targets": 0,
        "images_without_targets": 0,
        "object_samples": 0,
        "background_samples": 0,
        "orphan_json": 0,
        "bad_json": 0,
        "warned_shapes": 0,
    }
    classes: Dict[str, int] = {}
    low_res_px = float(options.low_res_px)

    for done, relpath in enumerate(relpaths, 1):
        if cancel is not None:
            cancel.check()
        stats["images"] += 1
        image_path = os.path.join(root, *relpath.split("/"))
        stem_path = os.path.splitext(image_path)[0]
        label_path = stem_path + ".json"
        has_label = os.path.isfile(label_path)
        record = types.ImageRecord(
            image_relpath=relpath,
            image_path=image_path,
            label_path=label_path if has_label else "",
        )
        document: Optional[Dict[str, Any]] = None
        if has_label:
            stats["labeled_images"] += 1
            document, error = read_labelme(label_path)
            if document is None:
                stats["bad_json"] += 1
                message = "{}: {}".format(relpath, error)
                record.warnings.append(message)
                warnings.append(message)
        record.tags = _tags_of(document)

        probe_width, probe_height, orientation, error = _probe_image(
            image_path
        )
        if probe_width < 1 or probe_height < 1:
            message = "图片无法打开，已跳过：{}（{}）".format(
                relpath, error or "未知错误"
            )
            warnings.append(message)
            _report_progress(progress, done, total)
            continue
        width, height = _size_from_json(document)
        if width < 1 or height < 1:
            width, height = probe_width, probe_height
        record.width = width
        record.height = height
        if orientation is not None and int(orientation) != 1:
            message = (
                "{}: 图片带 EXIF 方向 {}，本工具不做自动旋转，"
                "请确认与主窗口显示口径一致".format(relpath, orientation)
            )
            record.warnings.append(message)
            warnings.append(message)

        shapes: List[Any] = []
        if document is not None:
            raw_shapes = document.get("shapes")
            if isinstance(raw_shapes, list):
                shapes = raw_shapes
            else:
                stats["bad_json"] += 1
                message = "{}: 标注缺少 shapes 列表，按无目标处理".format(
                    relpath
                )
                record.warnings.append(message)
                warnings.append(message)
        targets, warned = _parse_shapes(
            shapes, float(options.point_half_size_px)
        )
        stats["warned_shapes"] += warned
        if options.merge_group_shapes and any(
            target.group_id is not None for target in targets
        ):
            targets = _merge_targets(targets)
        max_objects = int(options.max_objects_per_image or 0)
        if max_objects > 0 and len(targets) > max_objects:
            targets = targets[:max_objects]

        samples: List[types.SampleSpec] = []
        if targets:
            stats["images_with_targets"] += 1
            for target in targets:
                box_width = target.bbox[2] - target.bbox[0]
                box_height = target.bbox[3] - target.bbox[1]
                samples.append(
                    types.SampleSpec(
                        sample_id=types.make_sample_id(
                            types.SCOPE_OBJECT,
                            relpath,
                            target.shape_index,
                        ),
                        scope=types.SCOPE_OBJECT,
                        kind=types.KIND_TARGET,
                        image_path=image_path,
                        image_relpath=relpath,
                        label=target.label,
                        shape_type=target.shape_type,
                        shape_index=target.shape_index,
                        bbox=target.bbox,
                        group_id=target.group_id,
                        low_res=(
                            max(box_width, box_height) < low_res_px
                        ),
                        width=width,
                        height=height,
                        tags=record.tags,
                    )
                )
                classes[target.label] = classes.get(target.label, 0) + 1
            stats["object_samples"] += len(targets)
        else:
            label = _background_label(record.tags)
            samples.append(
                types.SampleSpec(
                    sample_id=types.make_sample_id(
                        types.SCOPE_BACKGROUND, relpath, -1
                    ),
                    scope=types.SCOPE_BACKGROUND,
                    kind=types.KIND_BACKGROUND,
                    image_path=image_path,
                    image_relpath=relpath,
                    label=label,
                    shape_type="",
                    shape_index=-1,
                    bbox=(0.0, 0.0, float(width), float(height)),
                    group_id=None,
                    low_res=max(float(width), float(height)) < low_res_px,
                    width=width,
                    height=height,
                    tags=record.tags,
                )
            )
            stats["images_without_targets"] += 1
            stats["background_samples"] += 1
            classes[label] = classes.get(label, 0) + 1

        index.records.append(record)
        index.samples.extend(samples)
        _report_progress(progress, done, total)

    stats["orphan_json"] = _count_orphan_json(root, all_relpaths)
    index.stats = types.ScanStats(**stats)
    index.classes = classes
    return index
