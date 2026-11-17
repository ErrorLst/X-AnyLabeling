"""Round review persistence and candidate helpers."""

from __future__ import annotations

import datetime
import os
import os.path as osp
from typing import Dict, List, Optional

from . import config
from .types import Prediction, ReviewImage, ReviewStoreData


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class ReviewStore:
    """Read and write rounds/<id>/review.json."""

    def __init__(self, project, round_id: int) -> None:
        self.project = project
        self.round_id = int(round_id)
        self.path = project.review_path(self.round_id)
        self.data = ReviewStoreData(round_id=self.round_id)

    def load(self) -> "ReviewStore":
        if osp.isfile(self.path):
            raw = config.read_json(self.path)
            if not isinstance(raw, dict):
                raise config.ProjectError("review.json 格式无效")
            self.data.round_id = int(raw.get("round_id") or self.round_id)
            self.data.model_id = str(raw.get("model_id") or "")
            self.data.model_sha256 = str(raw.get("model_sha256") or "")
            for relpath, item in (raw.get("images") or {}).items():
                self.data.images[str(relpath)] = (
                    ReviewImage.from_dict(item)
                )
        return self

    def save(self) -> None:
        config.write_json(self.path, self.data.to_dict())

    def ensure_image(
        self, relpath: str, predictions: List[Prediction]
    ) -> ReviewImage:
        image = self.data.images.get(relpath)
        if image is None:
            image = ReviewImage(relpath=relpath, predictions=list(predictions))
            self.data.images[relpath] = image
        elif predictions and not image.predictions:
            image.predictions = list(predictions)
        return image

    def set_all_fp(self, relpath: str) -> ReviewImage:
        image = self.data.images.get(relpath)
        if image is None:
            image = ReviewImage(relpath=relpath)
            self.data.images[relpath] = image
        image.missed_shapes = []
        image.fp_pred_ids = [item.pred_id for item in image.predictions]
        image.reviewed = True
        image.excluded = False
        image.updated_at = _now()
        return image

    def set_excluded(self, relpath: str, excluded: bool = True) -> None:
        image = self.data.images.get(relpath)
        if image is None:
            image = ReviewImage(relpath=relpath)
            self.data.images[relpath] = image
        image.excluded = bool(excluded)
        if excluded:
            image.reviewed = True
            image.missed_shapes = []
            image.fp_pred_ids = []
            image.selected = False
        image.updated_at = _now()

    def set_selected(self, relpath: str, selected: bool = True) -> None:
        image = self.data.images.get(relpath)
        if image is None:
            return
        image.selected = bool(selected)
        image.updated_at = _now()

    def reset(self, relpath: str) -> None:
        image = self.data.images.get(relpath)
        if image is None:
            return
        image.missed_shapes = []
        image.fp_pred_ids = []
        image.reviewed = False
        image.excluded = False
        image.selected = False
        image.updated_at = _now()

    def candidates(self) -> List[ReviewImage]:
        return [
            image
            for image in self.data.images.values()
            if image.background_candidate
        ]

    def promoted(self) -> List[ReviewImage]:
        return [
            image
            for image in self.data.images.values()
            if image.promoted
        ]

    def reviewed(self) -> List[ReviewImage]:
        return [
            image
            for image in self.data.images.values()
            if image.reviewed
        ]


def prediction_map(image: ReviewImage) -> Dict[str, Prediction]:
    return {item.pred_id: item for item in image.predictions}


def fp_samples(project, review_data: ReviewStoreData):
    """Return false-positive samples with their project image paths."""

    from . import dataset
    from .types import FpSample

    result = []
    for image in review_data.images.values():
        if not image.background_candidate:
            continue
        image_path = os.path.join(
            project.dataset_dir, *image.relpath.split("/")
        )
        width, height, _orientation, _error = dataset.probe_image(image_path)
        lookup = prediction_map(image)
        for pred_id in image.fp_pred_ids:
            prediction = lookup.get(pred_id)
            if prediction is None:
                continue
            result.append(
                FpSample(
                    pred_id=pred_id,
                    relpath=image.relpath,
                    image_path=image_path,
                    label=prediction.label,
                    bbox=prediction.bbox,
                    width=width,
                    height=height,
                )
            )
    return result


def pool_items(project, progress=None, cancel=None) -> Dict[str, object]:
    """Return ScanItem objects of the current registry pool."""

    from . import dataset
    from .registry import BackgroundRegistry

    registry = BackgroundRegistry(project.root).load()
    pool = set(registry.pool())
    if not pool:
        return {}
    scan = dataset.scan_dataset(
        project.dataset_dir,
        project.classes,
        project.task,
        progress=progress,
        cancel=cancel,
    )
    if scan.errors:
        raise config.ProjectError(
            "读取背景池失败：\n" + "\n".join(scan.errors[:10])
        )
    return {
        item.relpath: item
        for item in scan.background
        if item.relpath in pool
    }


def next_round_id(project) -> int:
    return int(project.data.get("latest_export_round") or 0) + 1
