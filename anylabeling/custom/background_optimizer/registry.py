"""Background pool registry stored inside the project directory."""

from __future__ import annotations

import datetime
from typing import Dict, List, Optional

from . import config


class BackgroundRegistry:
    """Read/write backgrounds.json and expose status helpers."""

    def __init__(self, project_root: str) -> None:
        self.root = project_root
        self.path = config.osp.join(
            project_root, config.BACKGROUNDS_FILENAME
        )
        self.images: Dict[str, Dict] = {}

    def load(self) -> "BackgroundRegistry":
        if config.osp.isfile(self.path):
            data = config.read_json(self.path)
            if not isinstance(data, dict):
                raise config.ProjectError("backgrounds.json 格式无效")
            images = data.get("images")
            if isinstance(images, dict):
                self.images = images
        return self

    def save(self) -> None:
        data = {
            "schema_version": config.BACKGROUND_SCHEMA_VERSION,
            "updated_at": datetime.datetime.now().isoformat(
                timespec="seconds"
            ),
            "images": self.images,
        }
        config.write_json(self.path, data)

    def add(
        self,
        relpath: str,
        sha256: str,
        status: str = config.BACKGROUND_POOL,
        reason: str = "",
    ) -> None:
        self.images[relpath] = {
            "sha256": str(sha256 or ""),
            "status": status,
            "first_round": 0,
            "last_model_sha": "",
            "prediction_count": 0,
            "review_status": "unreviewed",
            "selected_round": None,
            "promoted_round": None,
            "reason": str(reason or ""),
        }

    def get(self, relpath: str) -> Optional[Dict]:
        return self.images.get(relpath)

    def status_of(self, relpath: str) -> str:
        item = self.images.get(relpath) or {}
        return str(item.get("status") or "")

    def set_status(
        self,
        relpath: str,
        status: str,
        round_id: Optional[int] = None,
        reason: str = "",
    ) -> None:
        item = self.images.get(relpath)
        if item is None:
            return
        item["status"] = status
        if reason:
            item["reason"] = str(reason)
        if status == config.BACKGROUND_SELECTED:
            item["selected_round"] = round_id
        elif status == config.BACKGROUND_PROMOTED:
            item["promoted_round"] = round_id
        elif status == config.BACKGROUND_EXCLUDED:
            item["reason"] = str(reason or "excluded")

    def set_review(
        self,
        relpath: str,
        reviewed: bool,
        prediction_count: int,
        model_sha: str = "",
    ) -> None:
        item = self.images.get(relpath)
        if item is None:
            return
        item["review_status"] = "reviewed" if reviewed else "unreviewed"
        item["prediction_count"] = int(prediction_count)
        if model_sha:
            item["last_model_sha"] = model_sha

    def pool(self) -> List[str]:
        return sorted(
            [
                relpath
                for relpath, item in self.images.items()
                if item.get("status") == config.BACKGROUND_POOL
            ],
            key=config.natural_key,
        )

    def selected(self) -> List[str]:
        return sorted(
            [
                relpath
                for relpath, item in self.images.items()
                if item.get("status") == config.BACKGROUND_SELECTED
            ],
            key=config.natural_key,
        )

    def counts(self) -> Dict[str, int]:
        result = {
            "pool": 0,
            "selected": 0,
            "promoted": 0,
            "excluded": 0,
            "total": 0,
        }
        for item in self.images.values():
            status = str(item.get("status") or "")
            if status in result:
                result[status] += 1
            result["total"] += 1
        return result
