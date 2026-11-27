"""LabelMe JSON generation for target inference."""

from __future__ import annotations

import json
import os.path as osp
from typing import Any, Dict, Sequence

from .types import Prediction


def prediction_shape(prediction: Prediction) -> Dict[str, Any]:
    """Convert one kept prediction to a LabelMe shape."""

    points = prediction.points
    if prediction.shape_type == "polygon" and len(points) >= 3:
        shape_type = "polygon"
        final_points = [
            (float(x), float(y)) for x, y in points
        ]
    else:
        shape_type = "rectangle"
        x0, y0, x1, y1 = prediction.bbox
        final_points = [(float(x0), float(y0)), (float(x1), float(y1))]
    return {
        "label": prediction.label,
        "score": round(float(prediction.score), 6),
        "points": [[float(x), float(y)] for x, y in final_points],
        "group_id": None,
        "description": "",
        "difficult": False,
        "shape_type": shape_type,
        "flags": {},
        "attributes": {},
        "kie_linking": [],
    }


def build_doc(
    predictions: Sequence[Prediction],
    image_path: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Return the LabelMe document written next to an output image."""

    return {
        "version": "5.2.1",
        "flags": {},
        "shapes": [
            prediction_shape(prediction) for prediction in predictions
        ],
        "imagePath": osp.basename(image_path),
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }


def dump_doc(doc: Dict[str, Any]) -> str:
    """Serialize one LabelMe document."""

    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"