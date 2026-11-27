"""Write hit images and their LabelMe JSONs into an output directory."""

from __future__ import annotations

import os
import os.path as osp
import shutil
import uuid
from typing import Any, Dict, List, Optional, Sequence

from . import config, labels
from .types import ExportResult


def suggest_output_dir(dataset_dir: str) -> str:
    """Return a non-existing output directory next to the dataset."""

    root = osp.abspath(dataset_dir or "")
    parent = osp.dirname(root)
    name = osp.basename(root.rstrip("\\/")) or "dataset"
    candidate = osp.join(parent, name + config.OUTPUT_SUFFIX)
    suffix = 1
    while osp.exists(candidate):
        candidate = osp.join(
            parent,
            "%s%s-%d" % (name, config.OUTPUT_SUFFIX, suffix),
        )
        suffix += 1
    return candidate


def _output_names(hit_relpaths):
    """Return a flat, collision-free output name for every hit relpath."""

    reserved = set()
    for relpath in hit_relpaths:
        base = str(relpath).rsplit("/", 1)[-1]
        stem, _ext = osp.splitext(base)
        reserved.add(osp.normcase(base))
        reserved.add(osp.normcase(stem + ".json"))
    used = set()
    names = {}
    for relpath in hit_relpaths:
        base = str(relpath).rsplit("/", 1)[-1]
        stem, ext = osp.splitext(base)
        candidate = base
        suffix = 2
        if osp.normcase(candidate) in used:
            while True:
                candidate = "%s_%d%s" % (stem, suffix, ext)
                key = osp.normcase(candidate)
                json_key = osp.normcase(
                    osp.splitext(candidate)[0] + ".json"
                )
                if (
                    key not in used
                    and key not in reserved
                    and json_key not in used
                    and json_key not in reserved
                ):
                    break
                suffix += 1
        names[relpath] = candidate
        used.add(osp.normcase(candidate))
        used.add(osp.normcase(osp.splitext(candidate)[0] + ".json"))
    return names


def export_directory(
    dataset_dir: str,
    items_by_relpath: Dict[str, Any],
    predictions: Dict[str, Sequence[Any]],
    output_dir: str,
    task: str,
    threshold: float,
    selected_labels: Sequence[str],
    warnings: Optional[List[str]] = None,
    progress=None,
    cancel=None,
) -> ExportResult:
    """Copy every hit image and its generated JSON to a directory."""

    hit_relpaths = [
        relpath
        for relpath in items_by_relpath
        if predictions.get(relpath)
    ]
    hit_relpaths.sort(key=config.natural_key)
    warnings = list(warnings or [])
    if not hit_relpaths:
        return ExportResult(output_dir="", warnings=warnings)
    raw_target = str(output_dir or "").strip()
    if not raw_target:
        raise config.TargetInferenceError("请选择输出目录")
    target = osp.abspath(raw_target)
    if config.is_relative_to(target, dataset_dir):
        raise config.TargetInferenceError(
            "输出目录不能是数据目录或其子目录：%s" % target
        )
    if osp.exists(target):
        if not osp.isdir(target):
            raise config.TargetInferenceError(
                "输出路径不是目录：%s" % target
            )
        with os.scandir(target) as entries:
            non_empty = any(entries)
        if non_empty:
            raise config.TargetInferenceError(
                "输出目录非空，请选择空目录或新目录：%s" % target
            )
    parent = osp.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    part = target + ".part-" + uuid.uuid4().hex[:8]
    names = _output_names(hit_relpaths)
    images = 0
    targets = 0
    total = len(hit_relpaths)
    try:
        os.makedirs(part)
        for index, relpath in enumerate(hit_relpaths):
            if cancel is not None:
                cancel.check()
            item = items_by_relpath[relpath]
            found = list(predictions.get(relpath) or [])
            dst_image = osp.join(part, names[relpath])
            shutil.copy2(item.image_path, dst_image)
            doc = labels.build_doc(
                found,
                dst_image,
                item.width,
                item.height,
            )
            dst_json = osp.splitext(dst_image)[0] + ".json"
            with open(
                dst_json, "w", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(labels.dump_doc(doc))
            images += 1
            targets += len(found)
            if progress is not None:
                progress(
                    "export",
                    index + 1,
                    total,
                    "输出 %d/%d" % (index + 1, total),
                )
        if osp.exists(target):
            os.rmdir(target)
        os.replace(part, target)
    except Exception:
        try:
            if osp.exists(part):
                config.move_to_trash(part)
        except OSError:
            pass
        raise
    return ExportResult(
        output_dir=target,
        images=images,
        targets=targets,
        warnings=warnings,
    )