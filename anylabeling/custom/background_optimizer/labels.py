"""LabelMe shape conversion and YOLO txt generation."""

from __future__ import annotations

import json
import math
import os
import os.path as osp
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import config
from .types import Prediction, points_bbox

REGION_TYPES = (
    "rectangle",
    "rotation",
    "quadrilateral",
    "polygon",
)


def shape_points(shape: Dict[str, Any]) -> List[Tuple[float, float]]:
    points = []
    for item in shape.get("points") or []:
        try:
            if hasattr(item, "x") and hasattr(item, "y"):
                points.append((float(item.x()), float(item.y())))
            else:
                points.append((float(item[0]), float(item[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return points


def shape_type_of(shape: Dict[str, Any]) -> str:
    return str(shape.get("shape_type") or "polygon").strip().lower()


def shape_label(shape: Dict[str, Any]) -> str:
    return str(shape.get("label") or "").strip()


def is_region_shape(shape: Dict[str, Any]) -> bool:
    return shape_type_of(shape) in REGION_TYPES


def rectangle_points(points: Sequence[Tuple[float, float]]):
    if len(points) < 2:
        return []
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def shape_polygon(shape: Dict[str, Any]) -> List[Tuple[float, float]]:
    points = shape_points(shape)
    name = shape_type_of(shape)
    if name == "rectangle":
        return rectangle_points(points)
    return points


def class_index(classes: Sequence[str], label: str) -> Optional[int]:
    for index, name in enumerate(classes):
        if name == label:
            return index
    return None


def _clamp(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def doc_to_yolo_lines(
    doc: Dict[str, Any],
    classes: Sequence[str],
    task: str,
    width: int,
    height: int,
) -> Tuple[List[str], List[str]]:
    """Convert one LabelMe document to YOLO HBB/SEG rows."""

    warnings: List[str] = []
    if width <= 0 or height <= 0:
        raise config.ProjectError("图片尺寸无效，无法生成 YOLO 标签")
    lines: List[str] = []
    for shape in doc.get("shapes") or []:
        if not isinstance(shape, dict):
            warnings.append("跳过非对象 shape")
            continue
        label = shape_label(shape)
        class_id = class_index(classes, label)
        if class_id is None:
            warnings.append("类别不在 class.txt：%s" % label)
            continue
        if not is_region_shape(shape):
            warnings.append("跳过非检测形状：%s" % shape_type_of(shape))
            continue
        if task == config.TASK_SEG:
            polygon = shape_polygon(shape)
            if len(polygon) < 3:
                warnings.append("多边形点数不足：%s" % label)
                continue
            values = [str(class_id)]
            for x, y in polygon:
                values.append("%.6f" % _clamp(x / float(width)))
                values.append("%.6f" % _clamp(y / float(height)))
            lines.append(" ".join(values))
        else:
            bbox = points_bbox(shape_points(shape))
            if bbox is None:
                warnings.append("无法计算检测框：%s" % label)
                continue
            x0, y0, x1, y1 = bbox
            bw = x1 - x0
            bh = y1 - y0
            if bw <= 0 or bh <= 0:
                warnings.append("零面积检测框：%s" % label)
                continue
            cx = (x0 + x1) / 2.0 / float(width)
            cy = (y0 + y1) / 2.0 / float(height)
            lines.append(
                "%d %.6f %.6f %.6f %.6f"
                % (
                    class_id,
                    _clamp(cx),
                    _clamp(cy),
                    _clamp(bw / float(width)),
                    _clamp(bh / float(height)),
                )
            )
    return lines, warnings


def has_usable_shape(doc: Dict[str, Any], task: str) -> bool:
    for shape in doc.get("shapes") or []:
        if not is_region_shape(shape):
            continue
        if task == config.TASK_SEG:
            if len(shape_polygon(shape)) >= 3:
                return True
        else:
            bbox = points_bbox(shape_points(shape))
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                if x1 > x0 and y1 > y0:
                    return True
    return False


def normalize_labelme_doc(
    doc: Optional[Dict[str, Any]],
    image_path: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    data = dict(doc or {})
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        shapes = []
    data["version"] = str(data.get("version") or "5.2.1")
    data["flags"] = data.get("flags") or {}
    data["shapes"] = shapes
    data["imagePath"] = osp.basename(image_path)
    data["imageData"] = None
    data["imageHeight"] = int(height)
    data["imageWidth"] = int(width)
    return data


def prediction_shape(prediction: Prediction) -> Dict[str, Any]:
    points = prediction.points
    if prediction.shape_type == "polygon" and len(points) >= 3:
        shape_type = "polygon"
    else:
        shape_type = "rectangle"
        points = [
            (prediction.bbox[0], prediction.bbox[1]),
            (prediction.bbox[2], prediction.bbox[3]),
        ]
    return {
        "label": prediction.label,
        "score": float(prediction.score),
        "points": [[float(x), float(y)] for x, y in points],
        "group_id": None,
        "description": "%s%s:%.6f"
        % (config.PRED_MARKER, prediction.pred_id, prediction.score),
        "difficult": False,
        "shape_type": shape_type,
        "flags": {},
        "attributes": {},
        "kie_linking": [],
    }


def staging_doc(
    predictions: Sequence[Prediction],
    image_path: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    return normalize_labelme_doc(
        {
            "version": "5.2.1",
            "flags": {},
            "shapes": [prediction_shape(item) for item in predictions],
        },
        image_path,
        width,
        height,
    )


def marker_pred_id(shape: Dict[str, Any]) -> Optional[str]:
    description = str(shape.get("description") or "")
    if not description.startswith(config.PRED_MARKER):
        return None
    rest = description[len(config.PRED_MARKER):]
    pred_id, separator, _score = rest.rpartition(":")
    if not separator:
        return None
    return pred_id or None


def is_prediction_shape(shape: Dict[str, Any]) -> bool:
    return marker_pred_id(shape) is not None


def missed_shape(shape: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean LabelMe shape for a confirmed missed label."""

    points = shape_points(shape)
    name = shape_type_of(shape)
    if name == "polygon" and len(points) >= 3:
        shape_type = "polygon"
    else:
        shape_type = "rectangle"
        if len(points) >= 2:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            points = [(min(xs), min(ys)), (max(xs), max(ys))]
    return {
        "label": shape_label(shape),
        "points": [[float(x), float(y)] for x, y in points],
        "group_id": None,
        "description": config.MISSED_DESCRIPTION,
        "difficult": False,
        "shape_type": shape_type,
        "flags": dict(shape.get("flags") or {}),
        "attributes": dict(shape.get("attributes") or {}),
        "kie_linking": [],
    }


def append_shapes_to_doc(
    doc: Optional[Dict[str, Any]],
    shapes: Sequence[Dict[str, Any]],
    image_path: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    base = normalize_labelme_doc(doc, image_path, width, height)
    base["shapes"] = list(base.get("shapes") or []) + list(shapes)
    return base


def write_label_txt(path: str, lines: Sequence[str]) -> None:
    parent = osp.dirname(osp.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = "\n".join(lines)
    if text:
        text += "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_labelme(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
