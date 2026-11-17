"""Plain data structures shared by the project tool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

BBox = Tuple[float, float, float, float]


def points_bbox(points) -> Optional[BBox]:
    values = []
    for point in points or []:
        try:
            if hasattr(point, "x") and hasattr(point, "y"):
                values.append((float(point.x()), float(point.y())))
            else:
                values.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError, IndexError):
            continue
    if not values:
        return None
    xs = [item[0] for item in values]
    ys = [item[1] for item in values]
    return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class Prediction:
    """One model prediction stored in a mining round."""

    pred_id: str
    label: str
    score: float
    points: List[Tuple[float, float]]
    bbox: BBox
    shape_type: str = "rectangle"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pred_id": self.pred_id,
            "label": self.label,
            "score": float(self.score),
            "points": [[float(x), float(y)] for x, y in self.points],
            "bbox": [float(v) for v in self.bbox],
            "shape_type": self.shape_type,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Prediction":
        points = [
            (float(item[0]), float(item[1]))
            for item in data.get("points") or []
            if item and len(item) >= 2
        ]
        bbox = data.get("bbox") or points_bbox(points) or (0, 0, 0, 0)
        return cls(
            pred_id=str(data.get("pred_id") or ""),
            label=str(data.get("label") or ""),
            score=float(data.get("score") or 0.0),
            points=points,
            bbox=tuple(float(v) for v in bbox),
            shape_type=str(data.get("shape_type") or "rectangle"),
        )


@dataclass
class ScanItem:
    """One image discovered in a LabelMe dataset."""

    relpath: str
    image_path: str
    label_path: str
    doc: Optional[Dict[str, Any]]
    width: int
    height: int
    origin: str = "background"
    reason: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def has_labels(self) -> bool:
        return bool((self.doc or {}).get("shapes"))


@dataclass
class ScanResult:
    """Result of scanning a LabelMe dataset."""

    root: str
    labeled: List[ScanItem] = field(default_factory=list)
    background: List[ScanItem] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    orphan_json: int = 0


@dataclass
class ReviewImage:
    """Parsed review state of one background image in one round."""

    relpath: str
    predictions: List[Prediction] = field(default_factory=list)
    missed_shapes: List[Dict[str, Any]] = field(default_factory=list)
    fp_pred_ids: List[str] = field(default_factory=list)
    reviewed: bool = False
    excluded: bool = False
    selected: bool = False
    updated_at: str = ""

    @property
    def missed_count(self) -> int:
        return len(self.missed_shapes)

    @property
    def fp_count(self) -> int:
        return len(self.fp_pred_ids)

    @property
    def promoted(self) -> bool:
        return self.reviewed and bool(self.missed_shapes)

    @property
    def background_candidate(self) -> bool:
        return (
            self.reviewed
            and not self.missed_shapes
            and bool(self.fp_pred_ids)
            and not self.excluded
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relpath": self.relpath,
            "predictions": [item.to_dict() for item in self.predictions],
            "missed_shapes": list(self.missed_shapes),
            "fp_pred_ids": list(self.fp_pred_ids),
            "reviewed": bool(self.reviewed),
            "excluded": bool(self.excluded),
            "selected": bool(self.selected),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewImage":
        return cls(
            relpath=str(data.get("relpath") or ""),
            predictions=[
                Prediction.from_dict(item)
                for item in data.get("predictions") or []
            ],
            missed_shapes=list(data.get("missed_shapes") or []),
            fp_pred_ids=[str(v) for v in data.get("fp_pred_ids") or []],
            reviewed=bool(data.get("reviewed")),
            excluded=bool(data.get("excluded")),
            selected=bool(data.get("selected")),
            updated_at=str(data.get("updated_at") or ""),
        )


@dataclass
class FpSample:
    """One false positive target used for DINO deduplication."""

    pred_id: str
    relpath: str
    image_path: str
    label: str
    bbox: BBox
    width: int = 0
    height: int = 0
    vector: Any = None


@dataclass
class DedupGroup:
    """One duplicate group of false positive targets."""

    group_id: int
    label: str
    members: List[str]
    representative: str
    relpath: str
    min_sim: float = 1.0
    max_sim: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": int(self.group_id),
            "label": self.label,
            "members": list(self.members),
            "representative": self.representative,
            "relpath": self.relpath,
            "min_sim": float(self.min_sim),
            "max_sim": float(self.max_sim),
        }


@dataclass
class SelectionPlan:
    """Result of one ratio/count draw."""

    mode: str
    value: float
    seed: int
    pool: List[str]
    selected: List[str]
    candidate_groups: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "value": self.value,
            "seed": int(self.seed),
            "pool_size": len(self.pool),
            "candidate_groups": int(self.candidate_groups),
            "selected": list(self.selected),
        }


@dataclass
class ReviewStoreData:
    """Serializable review state of one mining round."""

    round_id: int
    model_id: str = ""
    model_sha256: str = ""
    images: Dict[str, ReviewImage] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "round_id": int(self.round_id),
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "images": {
                key: value.to_dict() for key, value in self.images.items()
            },
        }
