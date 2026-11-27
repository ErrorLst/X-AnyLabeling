"""Validate an ONNX model for target inference."""

from __future__ import annotations

import os.path as osp
from typing import Any, Dict, Sequence

from . import config

SUPPORTED_TASKS = ("detect", "segment")


def validate_model(
    model_path: str, classes: Sequence[str]
) -> Dict[str, Any]:
    """Validate one ONNX model and return its task and names."""

    if not model_path or not osp.isfile(model_path):
        raise config.TargetInferenceError(
            "模型文件不存在：%s" % (model_path or "")
        )
    if osp.splitext(model_path)[1].lower() != ".onnx":
        raise config.TargetInferenceError(
            "只支持 ONNX 模型；请先把训练结果导出为 ONNX"
        )
    from anylabeling.custom.model_validation.onnx_meta import (
        read_onnx_metadata,
        validate_meta,
    )

    try:
        metadata = read_onnx_metadata(model_path)
    except Exception as error:  # noqa: BLE001
        raise config.TargetInferenceError(
            "无法读取 ONNX 元数据：%s" % error
        )
    dynamic = str(metadata.get("dynamic", "")).strip().lower()
    if dynamic in ("true", "1", "yes"):
        raise config.TargetInferenceError(
            "模型是动态输入导出，无法用于本工具；"
            "请用固定 imgsz 重新导出 ONNX"
        )
    try:
        info = validate_meta(metadata, None, list(classes))
    except Exception as error:  # noqa: BLE001
        raise config.TargetInferenceError(
            "ONNX 元数据校验失败：%s" % error
        )
    task = str(info.get("task") or "").strip().lower()
    if task not in SUPPORTED_TASKS:
        raise config.TargetInferenceError(
            "只支持 detect / segment 模型，当前模型是：%s"
            % (task or "未知")
        )
    if not info.get("classes_count_match"):
        raise config.TargetInferenceError(
            "类别数不匹配：class.txt=%d，模型=%d"
            % (len(classes), len(info.get("names") or []))
        )
    warnings = list(info.get("warnings") or [])
    names = [str(name) for name in info.get("names") or []]
    if names != list(classes):
        warnings.append(
            "模型内嵌类名与 class.txt 不一致，以 class.txt 为准"
        )
    return {
        "task": task,
        "names": names,
        "warnings": warnings,
    }