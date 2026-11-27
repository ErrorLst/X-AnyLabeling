"""Plain data structures of the target inference tool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
    """One model prediction kept for the output directory."""

    label: str
    score: float
    points: List[Tuple[float, float]]
    bbox: BBox
    shape_type: str = "rectangle"

    def to_dict(self) -> Dict[str, object]:
        return {
            "label": self.label,
            "score": float(self.score),
            "points": [[float(x), float(y)] for x, y in self.points],
            "bbox": [float(value) for value in self.bbox],
            "shape_type": self.shape_type,
        }


@dataclass
class ImageItem:
    """One image selected for inference."""

    relpath: str
    image_path: str
    width: int
    height: int


@dataclass
class ImageScan:
    """Result of scanning a data directory."""

    root: str
    items: List[ImageItem] = field(default_factory=list)
    skipped: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.items) + int(self.skipped)


@dataclass
class InferenceResult:
    """Predictions and errors of one inference pass."""

    predictions: Dict[str, List[Prediction]] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    model_info: Dict[str, object] = field(default_factory=dict)
    task: str = ""
    device: str = ""
    workers: int = 0
    intra_op_threads: int = 0
    inferred: int = 0

    @property
    def hit_images(self) -> int:
        return len(self.predictions)


@dataclass
class ExportResult:
    """Counts and path of the produced output directory."""

    output_dir: str
    images: int = 0
    targets: int = 0
    warnings: List[str] = field(default_factory=list)
