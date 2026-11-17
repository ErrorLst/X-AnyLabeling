"""Background-pool inference on top of the model validation runner."""

from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

from . import config
from .types import Prediction, points_bbox


def _shape_points(shape: Any) -> List[tuple]:
    result = []
    for point in getattr(shape, "points", []) or []:
        try:
            if hasattr(point, "x") and hasattr(point, "y"):
                result.append((float(point.x()), float(point.y())))
            else:
                result.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return result


def _shape_to_prediction(
    shape: Any,
    relpath: str,
    index: int,
    task: str,
) -> Optional[Prediction]:
    label = str(getattr(shape, "label", "") or "").strip()
    if not label:
        return None
    try:
        score = float(getattr(shape, "score", 0.0) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    points = _shape_points(shape)
    bbox = points_bbox(points)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return None
    shape_type = str(getattr(shape, "shape_type", "rectangle") or "")
    if task == config.TASK_SEG and shape_type == "polygon" and len(points) >= 3:
        final_points = points
        final_type = "polygon"
    else:
        final_points = [(x0, y0), (x1, y1)]
        final_type = "rectangle"
    return Prediction(
        pred_id="%s#p%d" % (relpath, int(index)),
        label=label,
        score=score,
        points=final_points,
        bbox=(x0, y0, x1, y1),
        shape_type=final_type,
    )


def _predict_one(runner: Any, item: Any, task: str):
    try:
        shapes = list(runner.predict(item.image_path) or [])
    except Exception as error:  # noqa: BLE001
        return [], str(error)
    predictions = []
    for index, shape in enumerate(shapes):
        prediction = _shape_to_prediction(
            shape, item.relpath, index, task
        )
        if prediction is not None:
            predictions.append(prediction)
    predictions.sort(
        key=lambda item: (-item.score, item.label, item.bbox)
    )
    for index, prediction in enumerate(predictions):
        prediction.pred_id = "%s#p%d" % (item.relpath, index)
    return predictions, ""


def run_inference(
    project,
    items: Sequence[Any],
    progress=None,
    cancel=None,
) -> Dict[str, Any]:
    """Run the active model over the given background items."""

    model = project.active_model()
    if model is None:
        raise config.ProjectError("工程还没有导入模型")
    model_path = project.model_path(str(model["id"]))
    if not os.path.isfile(model_path):
        raise config.ProjectError("模型文件不存在：%s" % model_path)
    settings = project.settings
    workers = max(1, min(int(settings.get("infer_workers") or 1), len(items)))
    workers = min(workers, config.MAX_WORKERS)
    if not items:
        return {"predictions": {}, "model_info": {}, "errors": {}, "model": model}

    from anylabeling.custom.model_validation.inference import (
        build_runner_pool,
    )

    if progress is not None:
        progress("model", 0, 1, "加载模型…")
    runners = build_runner_pool(
        model_path,
        project.classes,
        workers,
        iou_threshold=float(settings.get("iou_threshold") or config.DEFAULT_IOU),
        intra_op_threads=1,
        inter_op_threads=1,
    )
    if progress is not None:
        progress("model", 1, 1, "模型就绪")

    available = queue.SimpleQueue()
    for index in range(len(runners)):
        available.put(index)
    local = threading.local()

    def initializer():
        local.runner = runners[available.get()]

    results: Dict[str, List[Prediction]] = {}
    errors: Dict[str, str] = {}
    total = len(items)

    def job(item):
        if cancel is not None and cancel.is_set():
            return item.relpath, [], "已取消"
        return (item.relpath,) + _predict_one(local.runner, item, project.task)

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="xal-bo-infer",
        initializer=initializer,
    ) as pool:
        for index, (relpath, predictions, error) in enumerate(
            pool.map(job, items)
        ):
            if error:
                errors[relpath] = error
            else:
                results[relpath] = predictions
            if progress is not None:
                progress(
                    "infer",
                    index + 1,
                    total,
                    "推理 %d/%d" % (index + 1, total),
                )
            if cancel is not None and cancel.is_set():
                raise config.ExportCancelled("已取消")
    model_info = {}
    try:
        model_info = runners[0].model_info()
    except Exception as error:  # noqa: BLE001
        model_info = {"error": str(error)}
    return {
        "predictions": results,
        "model_info": model_info,
        "errors": errors,
        "model": model,
    }
