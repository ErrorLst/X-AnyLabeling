"""Full-dataset inference on top of the ONNX runner pool."""

from __future__ import annotations

import math
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Sequence

from . import config
from .types import InferenceResult, Prediction, points_bbox


def _preferred_device() -> str:
    """Return the device the engine will use (gpu or cpu)."""

    from anylabeling.app_info import __preferred_device__

    return str(__preferred_device__).strip().lower()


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
    shape: Any, task: str
) -> Optional[Prediction]:
    label = str(getattr(shape, "label", "") or "").strip()
    if not label:
        return None
    try:
        score = float(getattr(shape, "score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    points = _shape_points(shape)
    bbox = points_bbox(points)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return None
    shape_type = str(getattr(shape, "shape_type", "rectangle") or "")
    if task == "segment" and shape_type == "polygon" and len(points) >= 3:
        final_points = points
        final_type = "polygon"
    else:
        final_points = [(x0, y0), (x1, y1)]
        final_type = "rectangle"
    return Prediction(
        label=label,
        score=score,
        points=final_points,
        bbox=(x0, y0, x1, y1),
        shape_type=final_type,
    )


def _predict_one(
    runner: Any,
    item: Any,
    task: str,
    threshold: float,
    selected_labels: set,
):
    try:
        shapes = list(runner.predict(item.image_path) or [])
    except Exception as error:  # noqa: BLE001
        return [], str(error)
    predictions = []
    for shape in shapes:
        prediction = _shape_to_prediction(shape, task)
        if prediction is None:
            continue
        if prediction.score < threshold:
            continue
        if prediction.label not in selected_labels:
            continue
        predictions.append(prediction)
    predictions.sort(
        key=lambda prediction: (
            -prediction.score,
            prediction.label,
            prediction.bbox,
        )
    )
    return predictions, ""


def run_inference(
    model_path: str,
    classes: Sequence[str],
    items: Sequence[Any],
    threshold: float,
    selected_labels: Sequence[str],
    workers: int = 0,
    intra_op_threads: int = 0,
    task: str = "",
    progress=None,
    cancel=None,
) -> InferenceResult:
    """Run the model over every selected image."""

    items = list(items)
    selected = {str(label) for label in selected_labels}
    if not selected:
        raise config.TargetInferenceError("至少需要一个分类")
    if not items:
        return InferenceResult(task=task)
    from anylabeling.custom.model_validation.inference import (
        build_runner_pool,
    )

    device = _preferred_device()
    workers = min(
        max(1, int(workers or config.DEFAULT_WORKERS)),
        len(items),
        config.MAX_WORKERS,
    )
    intra = max(
        1, int(intra_op_threads or config.DEFAULT_INTRA_OP_THREADS)
    )
    if device == "gpu":
        workers = min(workers, config.GPU_WORKERS)
        intra = 1
    threshold = float(threshold)
    if threshold < 0 or threshold > 1:
        raise config.TargetInferenceError("得分阈值必须在 0~1 之间")
    runner_conf = max(
        0.0, min(config.MODEL_INTERNAL_CONF, threshold)
    )
    if progress is not None:
        progress("model", 0, 1, "加载模型…")
    if cancel is not None:
        cancel.check()
    runners = build_runner_pool(
        model_path,
        list(classes),
        workers,
        iou_threshold=config.DEFAULT_IOU,
        intra_op_threads=intra,
        inter_op_threads=1,
    )
    # ModelRunner fixes its confidence cut at 0.25 by design.  Lower the
    # YOLO attribute so candidates between the user threshold and that
    # fixed cut survive; the final filter runs again in _predict_one.
    for runner in runners:
        runner.model.conf_thres = runner_conf
    model_info = {}
    try:
        model_info = runners[0].model_info()
    except Exception as error:  # noqa: BLE001
        model_info = {"error": str(error)}
    model = getattr(runners[0], "model", None)
    net = getattr(model, "net", None)
    actual = getattr(net, "device_type", None)
    if not actual and model is not None:
        actual = getattr(model, "device_type", None)
    device = str(actual or device).lower()
    model_info["device"] = device
    task = str(task or model_info.get("task") or "detect")
    if progress is not None:
        progress("model", 1, 1, "模型就绪")

    available = queue.SimpleQueue()
    for index in range(len(runners)):
        available.put(index)
    local = threading.local()

    def initializer():
        local.runner = runners[available.get()]

    predictions = {}
    errors = {}
    total = len(items)

    def job(item):
        if cancel is not None and cancel.is_set():
            return item.relpath, [], "已取消"
        return (item.relpath,) + _predict_one(
            local.runner,
            item,
            task,
            threshold,
            selected,
        )

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="xal-ti-infer",
        initializer=initializer,
    ) as pool:
        for index, (relpath, found, error) in enumerate(
            pool.map(job, items)
        ):
            if error:
                errors[relpath] = error
            elif found:
                predictions[relpath] = found
            if progress is not None:
                progress(
                    "infer",
                    index + 1,
                    total,
                    "推理 %d/%d" % (index + 1, total),
                )
            if cancel is not None:
                cancel.check()
    return InferenceResult(
        predictions=predictions,
        errors=errors,
        model_info=model_info,
        task=task,
        device=device,
        workers=workers,
        intra_op_threads=intra,
        inferred=total - len(errors),
    )