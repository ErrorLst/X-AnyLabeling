"""Project creation, opening and path helpers."""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
from typing import Any, Dict, List, Optional

from . import config, dataset
from .registry import BackgroundRegistry


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class Project:
    """One dataset optimization project rooted at a directory."""

    def __init__(self, root: str, data: Dict[str, Any]) -> None:
        self.root = osp.abspath(str(root))
        self.data = data

    # ------------------------------------------------------------- paths
    @property
    def dataset_dir(self) -> str:
        return self.path(config.DATASET_DIRNAME)

    @property
    def class_file(self) -> str:
        return self.path(config.CLASSES_FILENAME)

    @property
    def classes(self) -> List[str]:
        return [str(item) for item in self.data.get("classes") or []]

    @property
    def task(self) -> str:
        return str(self.data.get("task") or config.TASK_HBB)

    @property
    def status(self) -> str:
        return str(self.data.get("status") or "")

    @property
    def models_dir(self) -> str:
        return self.path(config.MODELS_DIRNAME)

    @property
    def rounds_dir(self) -> str:
        return self.path(config.ROUNDS_DIRNAME)

    @property
    def settings(self) -> Dict[str, Any]:
        return self.data.setdefault("settings", {})

    @property
    def active_model_id(self) -> str:
        return str(self.data.get("active_model_id") or "")

    def path(self, *parts: str) -> str:
        return osp.join(self.root, *parts)

    def round_dir(self, round_id: int, kind: str = "mining") -> str:
        rid = int(round_id)
        if rid == 0:
            name = "000_import"
        else:
            name = "%03d_%s" % (rid, kind)
        return self.path(config.ROUNDS_DIRNAME, name)

    def review_path(self, round_id: int) -> str:
        return osp.join(
            self.round_dir(round_id), config.REVIEW_FILENAME
        )

    def export_dir(self, round_id: int) -> str:
        return osp.join(
            self.round_dir(round_id), config.EXPORT_DIRNAME
        )

    def model_dir(self, model_id: str) -> str:
        return self.path(config.MODELS_DIRNAME, model_id)

    def model_path(self, model_id: str) -> str:
        return osp.join(self.model_dir(model_id), "model.onnx")

    def active_model(self) -> Optional[Dict[str, Any]]:
        model_id = self.active_model_id
        for item in self.data.get("models") or []:
            if str(item.get("id")) == model_id:
                return item
        return None

    # ------------------------------------------------------------- state
    def save(self) -> None:
        self.data["updated_at"] = _now()
        config.write_json(
            self.path(config.PROJECT_FILENAME), self.data
        )

    def set_status(self, status: str) -> None:
        self.data["status"] = str(status)
        self.save()

    def add_round(
        self,
        round_id: int,
        kind: str,
        export_dir: str,
        model_id: str = "",
        stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        rounds = self.data.setdefault("rounds", [])
        rounds.append(
            {
                "id": int(round_id),
                "kind": str(kind),
                "dir": self.round_dir(round_id, kind),
                "export_dir": str(export_dir),
                "created_at": _now(),
                "model_id": str(model_id or ""),
                "stats": dict(stats or {}),
            }
        )
        self.data["latest_export_round"] = int(round_id)
        self.data["current_round"] = int(round_id)
        self.save()

    def refresh_status(self) -> str:
        """Derive the next actionable status from model and pool."""

        registry = BackgroundRegistry(self.root).load()
        pool = registry.pool()
        if not self.active_model_id:
            status = config.STATUS_AWAITING_MODEL
        elif pool:
            status = config.STATUS_READY
        else:
            status = config.STATUS_NO_BACKGROUNDS
        self.data["status"] = status
        self.save()
        return status

    # ------------------------------------------------------------- create
    @classmethod
    def open(cls, root: str) -> "Project":
        path = osp.join(root, config.PROJECT_FILENAME)
        if not osp.isfile(path):
            raise config.ProjectError("不是有效工程：缺少 %s" % path)
        data = config.read_json(path)
        if not isinstance(data, dict):
            raise config.ProjectError("工程文件格式无效")
        if int(data.get("schema_version") or 0) != (
            config.PROJECT_SCHEMA_VERSION
        ):
            raise config.ProjectError(
                "工程 schema 版本不兼容：%s"
                % data.get("schema_version")
            )
        return cls(root, data)

    @classmethod
    def create(
        cls,
        project_dir: str,
        dataset_dir: str,
        class_file: str,
        task: str,
        progress: Any = None,
        cancel: Any = None,
    ) -> "Project":
        target = osp.abspath(str(project_dir or ""))
        source = osp.abspath(str(dataset_dir or ""))
        classes_path = osp.abspath(str(class_file or ""))
        if not target:
            raise config.ProjectError("工程目录不能为空")
        if osp.exists(target):
            raise config.ProjectError("工程目录已存在：%s" % target)
        if not osp.isdir(source):
            raise config.ProjectError("数据集目录不存在：%s" % source)
        if config.is_relative_to(target, source) or config.is_relative_to(
            source, target
        ):
            raise config.ProjectError("工程目录与数据集目录不能重叠")
        if task not in config.TASKS:
            raise config.ProjectError("未知任务类型：%s" % task)
        classes = config.load_classes_file(classes_path)
        part = target + ".part"
        if osp.exists(part):
            raise config.ProjectError("临时工程目录已存在：%s" % part)
        os.makedirs(part)
        try:
            scan = dataset.scan_dataset(
                source, classes, task, progress=progress, cancel=cancel
            )
            if scan.errors:
                raise config.ProjectError(
                    "数据集校验失败：\n" + "\n".join(scan.errors[:20])
                )
            if not scan.labeled:
                raise config.ProjectError(
                    "数据集没有带标签图片，无法导出第 0 轮纯缺陷集"
                )
            dataset.copy_dataset(
                source,
                osp.join(part, config.DATASET_DIRNAME),
                progress=progress,
                cancel=cancel,
            )
            shutil.copy2(classes_path, osp.join(part, config.CLASSES_FILENAME))
            registry = BackgroundRegistry(part)
            for item in scan.background:
                sha = config.sha256_file(item.image_path)
                if item.reason:
                    registry.add(
                        item.relpath,
                        sha,
                        status=config.BACKGROUND_EXCLUDED,
                        reason=item.reason,
                    )
                else:
                    registry.add(item.relpath, sha)
            registry.save()
            data = {
                "schema_version": config.PROJECT_SCHEMA_VERSION,
                "name": osp.basename(target.rstrip("\\/")),
                "created_at": _now(),
                "updated_at": _now(),
                "task": task,
                "classes": classes,
                "class_file": config.CLASSES_FILENAME,
                "dataset_dir": config.DATASET_DIRNAME,
                "backgrounds_file": config.BACKGROUNDS_FILENAME,
                "status": config.STATUS_IMPORTING,
                "current_round": 0,
                "latest_export_round": 0,
                "active_model_id": "",
                "rounds": [],
                "models": [],
                "settings": {
                    "iou_threshold": config.DEFAULT_IOU,
                    "infer_workers": config.DEFAULT_WORKERS,
                    "dino_variant": config.DINO_VARIANT,
                    "dino_model_path": "",
                    "dino_device": config.DINO_DEVICE,
                    "dino_input_size": config.DINO_INPUT_SIZE,
                    "dino_batch_size": config.DINO_BATCH_SIZE,
                    "dedup_threshold": config.DEDUP_THRESHOLD,
                    "dedup_knn": config.DEDUP_KNN,
                    "dedup_same_class": True,
                    "selection_mode": config.SELECTION_RATIO_MODE,
                    "selection_ratio": config.SELECTION_RATIO,
                    "selection_count": config.SELECTION_COUNT,
                    "selection_seed": config.SELECTION_SEED,
                },
                "warnings": list(scan.warnings),
                "source": {
                    "dataset_dir": source,
                    "class_file": classes_path,
                },
            }
            project = cls(part, data)
            project.save()
            os.replace(part, target)
            return cls(target, data)
        except Exception:
            try:
                config.move_to_trash(part)
            except OSError:
                pass
            raise
