"""Staging image plus prediction JSON opened by the main window."""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
from typing import Any, Dict, List, Optional, Sequence

from . import config, labels
from .types import Prediction


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def staging_image(project, round_id: int, relpath: str) -> str:
    base = osp.join(
        project.round_dir(int(round_id)), config.STAGING_PREFIX
    )
    return osp.join(base, *str(relpath).split("/"))


def staging_json(project, round_id: int, relpath: str) -> str:
    return osp.splitext(staging_image(project, round_id, relpath))[0] + ".json"


def ensure_staging(
    project,
    round_id: int,
    item: Any,
    predictions: Sequence[Prediction],
) -> str:
    """Create (or keep) the staging image and prediction JSON."""

    image_path = staging_image(project, round_id, item.relpath)
    json_path = staging_json(project, round_id, item.relpath)
    if osp.isfile(image_path) and osp.isfile(json_path):
        return image_path
    os.makedirs(osp.dirname(image_path), exist_ok=True)
    shutil.copy2(item.image_path, image_path)
    doc = labels.staging_doc(
        predictions, image_path, item.width, item.height
    )
    config.write_json(json_path, doc)
    return image_path


def write_all_fp(
    project,
    round_id: int,
    item: Any,
    predictions: Sequence[Prediction],
) -> str:
    image_path = staging_image(project, round_id, item.relpath)
    json_path = staging_json(project, round_id, item.relpath)
    os.makedirs(osp.dirname(image_path), exist_ok=True)
    if not osp.isfile(image_path):
        shutil.copy2(item.image_path, image_path)
    doc = labels.normalize_labelme_doc(
        {"version": "5.2.1", "flags": {}, "shapes": []},
        image_path,
        item.width,
        item.height,
    )
    config.write_json(json_path, doc)
    return image_path


def reset_staging(
    project,
    round_id: int,
    item: Any,
    predictions: Sequence[Prediction],
) -> str:
    image_path = staging_image(project, round_id, item.relpath)
    json_path = staging_json(project, round_id, item.relpath)
    os.makedirs(osp.dirname(image_path), exist_ok=True)
    if not osp.isfile(image_path):
        shutil.copy2(item.image_path, image_path)
    doc = labels.staging_doc(
        predictions, image_path, item.width, item.height
    )
    config.write_json(json_path, doc)
    return image_path


def parse_staging(
    predictions: Sequence[Prediction],
    doc: Dict[str, Any],
) -> Dict[str, Any]:
    """Parse one saved staging JSON into missed shapes and FP ids."""

    by_id = {item.pred_id: item for item in predictions}
    seen = set()
    missed = []
    warnings = []
    for shape in doc.get("shapes") or []:
        pred_id = labels.marker_pred_id(shape)
        if pred_id:
            if pred_id in seen:
                warnings.append("预测标记重复：%s" % pred_id)
            seen.add(pred_id)
            if pred_id not in by_id:
                warnings.append("未知预测标记：%s" % pred_id)
            missed.append(labels.missed_shape(shape))
        else:
            missed.append(labels.missed_shape(shape))
    fp_ids = [
        item.pred_id
        for item in predictions
        if item.pred_id not in seen
    ]
    return {
        "missed_shapes": missed,
        "fp_pred_ids": fp_ids,
        "warnings": warnings,
        "updated_at": _now(),
    }


def _points_equal(left, right) -> bool:
    if len(left) != len(right):
        return False
    for first, second in zip(left, right):
        try:
            if abs(float(first[0]) - float(second[0])) > 0.01:
                return False
            if abs(float(first[1]) - float(second[1])) > 0.01:
                return False
        except (TypeError, ValueError, IndexError):
            return False
    return True


def staging_has_changes(
    predictions: Sequence[Prediction], doc: Dict[str, Any]
) -> bool:
    """Return True when the user deleted/edited/added a shape."""

    by_id = {item.pred_id: item for item in predictions}
    seen = set()
    for shape in doc.get("shapes") or []:
        pred_id = labels.marker_pred_id(shape)
        if not pred_id:
            return True
        if pred_id not in by_id:
            return True
        original = by_id[pred_id]
        seen.add(pred_id)
        if labels.shape_label(shape) != original.label:
            return True
        if not _points_equal(
            labels.shape_points(shape), original.points
        ):
            return True
    if seen != set(by_id):
        return True
    return False


def read_staging_doc(project, round_id: int, relpath: str):
    json_path = staging_json(project, round_id, relpath)
    if not osp.isfile(json_path):
        return None
    try:
        return labels.read_labelme(json_path)
    except Exception:  # noqa: BLE001
        return None
