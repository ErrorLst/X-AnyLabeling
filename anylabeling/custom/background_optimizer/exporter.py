"""Round export: LabelMe -> mixed images + YOLO txt directory."""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
from typing import Any, Dict, List, Optional, Sequence

from . import config, dataset, labels
from .registry import BackgroundRegistry


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _report(progress, stage: str, done: int, total: int, msg: str) -> None:
    if progress is not None:
        progress(stage, int(done), int(total), msg)


def _cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise config.ExportCancelled("已取消")


def _round_dir(project, round_id: int) -> str:
    return project.round_dir(int(round_id), "mining")


def _export_target(project, round_id: int) -> str:
    return osp.join(_round_dir(project, round_id), config.EXPORT_DIRNAME)


def _write_readme(path: str, project, round_id: int, counts: Dict) -> None:
    lines = [
        "背景数据优化工程训练集",
        "========================",
        "",
        "工程：%s" % project.root,
        "轮次：%d" % int(round_id),
        "任务：%s" % config.TASK_LABELS.get(project.task, project.task),
        "",
        "目录结构：图片与同名 txt 混合同一目录；txt 是 YOLO 标签。",
        "背景图对应空 txt；类别 id 顺序见 class.txt。",
        "本工具不做 train/val 划分，请训练脚本自行处理。",
        "导出图片为复制，不使用硬链接。",
        "",
        "图片数：%d" % counts["images"],
        "标签行数：%d" % counts["lines"],
        "背景图（空 txt）：%d" % counts["backgrounds"],
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def _write_export(
    project,
    round_id: int,
    entries: Sequence[Dict[str, Any]],
    counts: Dict[str, Any],
    progress=None,
    cancel=None,
) -> str:
    target = _export_target(project, round_id)
    if osp.exists(target):
        raise config.ProjectError("本轮训练集已存在，拒绝覆盖：%s" % target)
    part = target + ".part"
    if osp.exists(part):
        raise config.ProjectError("临时导出目录已存在：%s" % part)
    os.makedirs(part)
    total = len(entries)
    written = 0
    try:
        for index, entry in enumerate(entries):
            _cancel(cancel)
            relpath = str(entry["relpath"])
            source_image = str(entry["image_path"])
            dst_image = osp.join(part, *relpath.split("/"))
            os.makedirs(osp.dirname(dst_image), exist_ok=True)
            shutil.copy2(source_image, dst_image)
            dst_label = osp.splitext(dst_image)[0] + ".txt"
            labels.write_label_txt(dst_label, entry.get("lines") or [])
            written += len(entry.get("lines") or [])
            _report(
                progress,
                "export",
                index + 1,
                total,
                "导出 %d/%d" % (index + 1, total),
            )
        shutil.copy2(project.class_file, osp.join(part, config.CLASSES_FILENAME))
        payload = {
            "schema_version": config.EXPORT_SCHEMA_VERSION,
            "tool": config.APP_NAME,
            "round_id": int(round_id),
            "task": project.task,
            "include_backgrounds": bool(counts.get("backgrounds", 0)),
            "created_at": _now(),
            "images": int(counts["images"]),
            "lines": int(counts["lines"]),
            "backgrounds": int(counts["backgrounds"]),
            "classes": list(project.classes),
            "model_id": project.active_model_id,
            "warnings": list(counts.get("warnings") or []),
        }
        config.write_json(osp.join(part, config.EXPORT_FILENAME), payload)
        _write_readme(
            osp.join(part, config.README_FILENAME), project, round_id, counts
        )
        os.replace(part, target)
        return target
    except Exception:
        try:
            config.move_to_trash(part)
        except OSError:
            pass
        raise


def _write_round_report(
    project,
    round_id: int,
    kind: str,
    target: str,
    counts: Dict[str, Any],
    model_id: str,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    path = osp.join(
        project.round_dir(int(round_id)), config.REPORT_FILENAME
    )
    payload = {
        "schema_version": config.EXPORT_SCHEMA_VERSION,
        "tool": config.APP_NAME,
        "round_id": int(round_id),
        "kind": str(kind),
        "task": project.task,
        "export_dir": str(target),
        "model_id": str(model_id or ""),
        "created_at": _now(),
        "counts": dict(counts),
        "warnings": list(counts.get("warnings") or []),
    }
    if extra:
        payload.update(extra)
    config.write_json(path, payload)
    return path


def export_round0(project, progress=None, cancel=None) -> Dict[str, Any]:
    """Auto export the pure-defect round 0 training set."""

    scan = dataset.scan_dataset(
        project.dataset_dir, project.classes, project.task, progress, cancel
    )
    if scan.errors:
        raise config.ProjectError(
            "导出第 0 轮失败：\n" + "\n".join(scan.errors[:20])
        )
    entries = []
    warnings: List[str] = []
    for item in scan.labeled:
        lines, item_warnings = labels.doc_to_yolo_lines(
            item.doc or {},
            project.classes,
            project.task,
            item.width,
            item.height,
        )
        warnings.extend("%s：%s" % (item.relpath, msg) for msg in item_warnings)
        entries.append(
            {
                "relpath": item.relpath,
                "image_path": item.image_path,
                "lines": lines,
            }
        )
    counts = {
        "images": len(entries),
        "lines": sum(len(item["lines"]) for item in entries),
        "backgrounds": 0,
        "warnings": warnings,
    }
    target = _write_export(project, 0, entries, counts, progress, cancel)
    _write_round_report(project, 0, "import", target, counts, "")
    project.add_round(0, "import", target, model_id="", stats=counts)
    project.data["status"] = config.STATUS_AWAITING_MODEL
    project.save()
    return {"round_id": 0, "export_dir": target, "counts": counts}


def _write_promoted_labels(
    project, review_images, registry, round_id
) -> List[str]:
    warnings: List[str] = []
    for relpath, review in review_images.items():
        if review.excluded or not review.missed_shapes:
            continue
        image_path = osp.join(project.dataset_dir, *relpath.split("/"))
        label_path = dataset.sidecar_path(image_path)
        source_doc = labels.read_labelme(label_path)
        # A retried export must not append the same missed labels twice.
        source_shapes = [
            shape
            for shape in (source_doc or {}).get("shapes") or []
            if isinstance(shape, dict)
            and shape.get("description") != config.MISSED_DESCRIPTION
        ]
        base_doc = dict(source_doc or {})
        base_doc["shapes"] = source_shapes
        width, height, _orientation, error = dataset.probe_image(image_path)
        if error:
            raise config.ProjectError(
                "%s：图片无法读取，无法写回漏标（%s）" % (relpath, error)
            )
        shapes = []
        for shape in review.missed_shapes:
            label = labels.shape_label(shape)
            if label not in project.classes:
                raise config.ProjectError(
                    "%s：漏标类别不在 class.txt：%s" % (relpath, label)
                )
            shapes.append(labels.missed_shape(shape))
        doc = labels.append_shapes_to_doc(
            base_doc, shapes, image_path, width, height
        )
        config.write_json(label_path, doc)
        registry.set_status(
            relpath, config.BACKGROUND_PROMOTED, int(round_id)
        )
        registry.set_review(
            relpath,
            True,
            len(review.predictions),
            str(project.data.get("active_model_id") or ""),
        )
    return warnings


def export_mining_round(
    project,
    round_id: int,
    review_images: Dict[str, Any],
    progress=None,
    cancel=None,
) -> Dict[str, Any]:
    """Commit review state and export the next mixed training set."""

    registry = BackgroundRegistry(project.root).load()
    _write_promoted_labels(
        project, review_images, registry, int(round_id)
    )
    for relpath, review in review_images.items():
        if review.excluded:
            registry.set_status(
                relpath, config.BACKGROUND_EXCLUDED, round_id, "user"
            )
            registry.set_review(
                relpath, True, len(review.predictions),
                str(project.data.get("active_model_id") or ""),
            )
            continue
        if review.missed_shapes:
            continue
        if review.selected:
            registry.set_status(relpath, config.BACKGROUND_SELECTED, round_id)
        else:
            registry.set_status(relpath, config.BACKGROUND_POOL, round_id)
        registry.set_review(
            relpath,
            review.reviewed,
            len(review.predictions),
            str(project.data.get("active_model_id") or ""),
        )
    registry.save()

    scan = dataset.scan_dataset(
        project.dataset_dir, project.classes, project.task, progress, cancel
    )
    if scan.errors:
        raise config.ProjectError(
            "导出失败：\n" + "\n".join(scan.errors[:20])
        )
    entries = []
    warnings: List[str] = []
    for item in scan.labeled:
        lines, item_warnings = labels.doc_to_yolo_lines(
            item.doc or {},
            project.classes,
            project.task,
            item.width,
            item.height,
        )
        warnings.extend("%s：%s" % (item.relpath, msg) for msg in item_warnings)
        entries.append(
            {
                "relpath": item.relpath,
                "image_path": item.image_path,
                "lines": lines,
            }
        )
    selected = registry.selected()
    for relpath in selected:
        image_path = osp.join(project.dataset_dir, *relpath.split("/"))
        if not osp.isfile(image_path):
            raise config.ProjectError("选中的背景图不存在：%s" % relpath)
        entries.append(
            {"relpath": relpath, "image_path": image_path, "lines": []}
        )
    counts = {
        "images": len(entries),
        "lines": sum(len(item["lines"]) for item in entries),
        "backgrounds": len(selected),
        "warnings": warnings,
    }
    extra = {
        "promoted": sum(
            1 for item in review_images.values() if item.missed_shapes
        ),
        "excluded": sum(
            1 for item in review_images.values() if item.excluded
        ),
    }
    target = _write_export(project, round_id, entries, counts, progress, cancel)
    _write_round_report(
        project,
        round_id,
        "mining",
        target,
        counts,
        project.active_model_id,
        extra,
    )
    project.add_round(
        round_id,
        "mining",
        target,
        model_id=project.active_model_id,
        stats=counts,
    )
    project.data["status"] = config.STATUS_AWAITING_MODEL
    project.save()
    return {"round_id": int(round_id), "export_dir": target, "counts": counts}
