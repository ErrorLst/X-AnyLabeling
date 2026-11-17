"""Import and validate trained ONNX models inside a project."""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
from typing import Any, Dict, Optional

from . import config


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def validate_model(project, path: str) -> Dict[str, Any]:
    """Validate one ONNX model and return its metadata snapshot."""

    if not path or not osp.isfile(path):
        raise config.ProjectError("模型文件不存在：%s" % path)
    if osp.splitext(path)[1].lower() != ".onnx":
        raise config.ProjectError(
            "只支持 ONNX 模型；请先把训练结果导出为 ONNX"
        )
    from anylabeling.custom.model_validation.onnx_meta import (
        read_onnx_metadata,
        validate_meta,
    )

    try:
        metadata = read_onnx_metadata(path)
    except Exception as error:  # noqa: BLE001
        raise config.ProjectError("无法读取 ONNX 元数据：%s" % error)
    if str(metadata.get("dynamic", "")).strip().lower() in (
        "true",
        "1",
        "yes",
    ):
        raise config.ProjectError(
            "模型是动态输入导出，无法用于本工具；"
            "请用固定 imgsz 重新导出 ONNX"
        )
    try:
        info = validate_meta(metadata, None, project.classes)
    except Exception as error:  # noqa: BLE001
        raise config.ProjectError("ONNX 元数据校验失败：%s" % error)
    expected = config.MODEL_TASKS[project.task]
    task = str(info.get("task") or "").strip().lower()
    if task != expected:
        raise config.ProjectError(
            "模型任务不匹配：工程是 %s，模型是 %s"
            % (expected, task or "未知")
        )
    if not info.get("classes_count_match"):
        raise config.ProjectError(
            "类别数不匹配：class.txt=%d，模型=%d"
            % (len(project.classes), len(info.get("names") or []))
        )
    warnings = list(info.get("warnings") or [])
    if task == "segment" and str(info.get("task")) != "segment":
        warnings.append("模型任务标记异常")
    return {
        "path": osp.abspath(path),
        "sha256": config.sha256_file(path),
        "task": task,
        "names": list(info.get("names") or []),
        "classes": list(project.classes),
        "classes_name_diff": list(info.get("classes_name_diff") or []),
        "input_shape": list(info.get("imgsz_session") or []),
        "imgsz": list(info.get("imgsz_meta") or []),
        "stride": int(info.get("stride") or 32),
        "warnings": warnings,
    }


def import_model(
    project,
    path: str,
    trained_on_round: Optional[int] = None,
    note: str = "",
    progress: Any = None,
    cancel: Any = None,
) -> Dict[str, Any]:
    """Copy and register one model, then make it active."""

    info = validate_model(project, path)
    if cancel is not None and cancel.is_set():
        raise config.ExportCancelled("已取消")
    model_id = "%s-%s" % (
        datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
        info["sha256"][:8],
    )
    existing = None
    for item in project.data.get("models") or []:
        if item.get("sha256") == info["sha256"]:
            existing = item
            break
    if existing is not None:
        project.data["active_model_id"] = existing["id"]
        project.data["status"] = (
            config.STATUS_READY
            if _has_pool(project)
            else config.STATUS_NO_BACKGROUNDS
        )
        project.save()
        return existing

    model_dir = project.model_dir(model_id)
    os.makedirs(model_dir, exist_ok=True)
    target = osp.join(model_dir, "model.onnx")
    tmp = target + ".part"
    if progress is not None:
        progress("model", 0, 1, "复制模型…")
    shutil.copy2(path, tmp)
    os.replace(tmp, target)
    entry = {
        "id": model_id,
        "dir": model_dir,
        "path": target,
        "sha256": info["sha256"],
        "task": info["task"],
        "names": list(info["names"]),
        "classes": list(project.classes),
        "imgsz": list(info["imgsz"]),
        "input_shape": list(info["input_shape"]),
        "stride": int(info["stride"]),
        "imported_at": _now(),
        "trained_on_round": (
            int(trained_on_round)
            if trained_on_round is not None
            else int(project.data.get("latest_export_round") or 0)
        ),
        "note": str(note or ""),
        "warnings": list(info["warnings"]),
    }
    config.write_json(osp.join(model_dir, "model.json"), entry)
    project.data.setdefault("models", []).append(entry)
    project.data["active_model_id"] = model_id
    project.data["status"] = (
        config.STATUS_READY
        if _has_pool(project)
        else config.STATUS_NO_BACKGROUNDS
    )
    project.save()
    if progress is not None:
        progress("model", 1, 1, "模型已导入")
    return entry


def _has_pool(project) -> bool:
    from .registry import BackgroundRegistry

    return bool(BackgroundRegistry(project.root).load().pool())
