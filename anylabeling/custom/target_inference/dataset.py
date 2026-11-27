"""Recursive image scan and regex file filtering."""

from __future__ import annotations

import os
import os.path as osp
import re
from typing import Any, Callable, List, Optional

from . import config
from .types import ImageItem, ImageScan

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
            if (
                osp.splitext(name)[1].lower()
                not in config.IMAGE_EXTENSIONS
            ):
                continue
            absolute = osp.join(current, name)
            relpath = osp.relpath(absolute, base).replace(os.sep, "/")
            result.append(relpath)
    result.sort(key=config.natural_key)
    return result


def compile_file_pattern(pattern: str):
    """Compile the optional file regex, raising a readable error."""

    text = str(pattern or "").strip()
    if not text:
        return None
    try:
        return re.compile(text)
    except re.error as error:
        raise config.TargetInferenceError(
            "文件过滤正则无效：%s" % error
        )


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
    progress: Optional[ProgressFn],
    stage: str,
    done: int,
    total: int,
    message: str,
) -> None:
    if progress is not None:
        progress(stage, int(done), int(total), message)


def scan_images(
    root: str,
    file_pattern: str = "",
    workers: int = 0,
    progress: Optional[ProgressFn] = None,
    cancel: Any = None,
) -> ImageScan:
    """Scan and probe every image, using a thread pool for the probes."""

    base = str(root or "")
    if not base or not osp.isdir(base):
        raise config.TargetInferenceError(
            "数据目录不存在：%s" % (root or "")
        )
    regex = compile_file_pattern(file_pattern)
    relpaths = iter_image_relpaths(base)
    if regex is not None:
        relpaths = [
            relpath for relpath in relpaths if regex.search(relpath)
        ]
        if not relpaths:
            raise config.TargetInferenceError(
                "没有匹配文件过滤正则的图片：%s" % file_pattern
            )
    elif not relpaths:
        raise config.TargetInferenceError("数据目录没有图片")
    total = len(relpaths)
    seen_stems = {}
    for relpath in relpaths:
        image_path = osp.join(base, *relpath.split("/"))
        stem = osp.normcase(osp.abspath(osp.splitext(image_path)[0]))
        previous = seen_stems.get(stem)
        if previous is not None:
            raise config.TargetInferenceError(
                "图片同名，无法对应同名 json：%s 与 %s"
                % (previous, relpath)
            )
        seen_stems[stem] = relpath
    workers = min(
        max(1, int(workers or config.DEFAULT_SCAN_WORKERS)),
        total,
        config.MAX_SCAN_WORKERS,
    )
    result = ImageScan(root=osp.abspath(base))
    if cancel is not None:
        cancel.check()

    def _probe(relpath):
        image_path = osp.join(base, *relpath.split("/"))
        try:
            width, height, orientation, error = probe_image(image_path)
        except Exception as exc:  # noqa: BLE001
            return relpath, image_path, 0, 0, None, str(exc)
        return relpath, image_path, width, height, orientation, error

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="xal-ti-scan",
    ) as pool:
        futures = [
            pool.submit(_probe, relpath) for relpath in relpaths
        ]
        for index, future in enumerate(futures):
            if cancel is not None:
                cancel.check()
            relpath, image_path, width, height, orientation, error = (
                future.result()
            )
            if error:
                result.warnings.append(
                    "图片无法读取，已跳过：%s（%s）"
                    % (relpath, error)
                )
                result.skipped += 1
            elif orientation not in (None, 1):
                result.warnings.append(
                    "图片带 EXIF 旋转，已跳过：%s" % relpath
                )
                result.skipped += 1
            else:
                result.items.append(
                    ImageItem(
                        relpath=relpath,
                        image_path=image_path,
                        width=width,
                        height=height,
                    )
                )
            _report(
                progress, "scan", index + 1, total,
                "扫描 %d/%d" % (index + 1, total),
            )
    return result
