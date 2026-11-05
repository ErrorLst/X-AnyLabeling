"""Shared data types of the dataset cluster analysis.

This module is the frozen interface between the backend pipeline, the
analysis layer and the Qt user interface.  It imports only stdlib and
numpy, so importing it from a dialog is cheap.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "AnalysisCancelled",
    "AnalysisResult",
    "CancelToken",
    "ClassStat",
    "ClusterError",
    "ClusterInfo",
    "ClusterResult",
    "DatasetIndex",
    "DownloadCancelled",
    "DuplicateGroup",
    "EmbeddingSet",
    "ExportSummary",
    "ImageRecord",
    "KIND_BACKGROUND",
    "KIND_TARGET",
    "ModelInfo",
    "ModelIntegrityError",
    "ModelMismatchError",
    "OutlierHit",
    "ProgressFn",
    "RunTimings",
    "SCOPE_BACKGROUND",
    "SCOPE_OBJECT",
    "SCOPES",
    "SampleSpec",
    "ScanStats",
    "make_sample_id",
]

SCOPE_OBJECT = "object"
SCOPE_BACKGROUND = "background"
SCOPES = (SCOPE_OBJECT, SCOPE_BACKGROUND)

KIND_TARGET = "target"
KIND_BACKGROUND = "background"

BBox = Tuple[float, float, float, float]

#: Callback signature of the pipeline progress reporter:
#: (stage, done, total, message).
ProgressFn = Callable[[str, int, int, str], None]


class ClusterError(RuntimeError):
    """Base error of the dataset cluster analysis."""


class AnalysisCancelled(ClusterError):
    """Raised when the user cancelled the running pipeline."""


class DownloadCancelled(ClusterError):
    """Raised when the user cancelled a model download."""


class ModelIntegrityError(ClusterError):
    """Raised when a downloaded model file fails size/sha256 checks."""


class ModelMismatchError(ClusterError):
    """Raised when the ONNX model is not a DINOv2 feature extractor."""


class CancelToken:
    """Cooperative cancellation flag shared with the worker thread."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def is_set(self) -> bool:
        """Return True when a cancel was requested."""

        return self._event.is_set()

    def set(self) -> None:
        """Request a cooperative cancellation."""

        self._event.set()

    def check(self) -> None:
        """Raise :class:`AnalysisCancelled` when a cancel was requested."""

        if self._event.is_set():
            raise AnalysisCancelled("已取消")


def make_sample_id(scope: str, image_relpath: str, shape_index: int) -> str:
    """Return the stable identifier of one sample."""

    return "{}:{}#{}".format(scope, image_relpath, int(shape_index))


@dataclass(frozen=True)
class SampleSpec:
    """One feature sample: one annotated target or one whole image."""

    sample_id: str
    scope: str
    kind: str
    image_path: str
    image_relpath: str
    label: str
    shape_type: str = ""
    shape_index: int = -1
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    group_id: Optional[int] = None
    low_res: bool = False
    width: int = 0
    height: int = 0
    tags: Tuple[str, ...] = ()

    @property
    def is_target(self) -> bool:
        """Return True for a cropped annotation sample."""

        return self.scope == SCOPE_OBJECT

    @property
    def is_background(self) -> bool:
        """Return True for a whole image background sample."""

        return self.scope == SCOPE_BACKGROUND


@dataclass
class ImageRecord:
    """One image/label pair discovered in the dataset directory."""

    image_relpath: str
    image_path: str
    label_path: str = ""
    width: int = 0
    height: int = 0
    tags: Tuple[str, ...] = ()
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScanStats:
    """Counters produced by the dataset scan."""

    images: int = 0
    labeled_images: int = 0
    images_with_targets: int = 0
    images_without_targets: int = 0
    object_samples: int = 0
    background_samples: int = 0
    orphan_json: int = 0
    bad_json: int = 0
    warned_shapes: int = 0

    @property
    def total_samples(self) -> int:
        """Return the amount of samples of both scopes."""

        return int(self.object_samples) + int(self.background_samples)


@dataclass
class DatasetIndex:
    """Result of scanning one dataset directory."""

    dataset_dir: str = ""
    records: List[ImageRecord] = field(default_factory=list)
    samples: List[SampleSpec] = field(default_factory=list)
    classes: Dict[str, int] = field(default_factory=dict)
    stats: ScanStats = field(default_factory=ScanStats)
    warnings: List[str] = field(default_factory=list)

    def samples_for(self, scope: str) -> List[SampleSpec]:
        """Return the samples of one scope in scan order."""

        return [item for item in self.samples if item.scope == scope]


@dataclass
class EmbeddingSet:
    """Feature matrix aligned with its sample list."""

    samples: List[SampleSpec]
    matrix: np.ndarray
    cache_hits: int = 0
    cache_misses: int = 0

    def __post_init__(self) -> None:
        if self.matrix.ndim != 2:
            raise ValueError("feature matrix must be 2-D")
        if len(self.samples) != self.matrix.shape[0]:
            raise ValueError("feature matrix rows must match samples")

    @property
    def dim(self) -> int:
        """Return the feature dimension."""

        return int(self.matrix.shape[1]) if self.matrix.size else 0

    def subset(self, scope: str) -> "EmbeddingSet":
        """Return the rows of one scope, keeping the sample order."""

        indices = [
            index
            for index, sample in enumerate(self.samples)
            if sample.scope == scope
        ]
        if not indices:
            return EmbeddingSet(
                samples=[],
                matrix=np.zeros((0, self.matrix.shape[1]), np.float32),
                cache_hits=self.cache_hits,
                cache_misses=self.cache_misses,
            )
        return EmbeddingSet(
            samples=[self.samples[index] for index in indices],
            matrix=self.matrix[indices],
            cache_hits=self.cache_hits,
            cache_misses=self.cache_misses,
        )


@dataclass(frozen=True)
class DuplicateGroup:
    """One group of duplicate/near duplicate samples."""

    group_id: int
    scope: str
    kind: str
    members: Tuple[str, ...]
    min_sim: float
    max_sim: float
    labels: Dict[str, int]
    cross_class: bool
    representative: str


@dataclass(frozen=True)
class ClassStat:
    """Per class distance statistics used by the outlier stage."""

    label: str
    count: int
    mean_dist: float
    distance_quantiles: Dict[str, float]


@dataclass(frozen=True)
class OutlierHit:
    """One sample flagged by the class consistency stage.

    nearest and nearest_sims carry the closest neighbours of the
    sample (up to NEAREST_NEIGHBOURS ids) and their cosine similarity,
    both ordered by similarity descending.  The two fields default to
    empty tuples so existing constructors keep working unchanged.
    """

    sample_id: str
    label: str
    centroid_dist: float
    robust_z: float
    knn_agreement: float
    knn_majority_label: str
    flags: Tuple[str, ...] = ()
    priority: float = 0.0
    nearest: Tuple[str, ...] = ()
    nearest_sims: Tuple[float, ...] = ()


@dataclass(frozen=True)
class ClusterInfo:
    """One cluster produced by the clustering stage."""

    cluster_id: int
    scope: str
    size: int
    label_distribution: Dict[str, int]
    purity: float
    entropy: float
    dominant_label: str
    mean_intra_cos: float
    nearest_cluster_cos: float
    representatives: Tuple[str, ...] = ()
    flags: Tuple[str, ...] = ()
    mean_centroid_dist: float = 0.0


@dataclass
class AnalysisResult:
    """Result of analyzing one scope (object or background)."""

    scope: str
    duplicates: List[DuplicateGroup] = field(default_factory=list)
    outliers: List[OutlierHit] = field(default_factory=list)
    clusters: List[ClusterInfo] = field(default_factory=list)
    cluster_of: Dict[str, int] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    scatter_xy: Optional[np.ndarray] = None

    @property
    def sample_count(self) -> int:
        """Return the amount of analyzed samples of this scope."""

        return len(self.cluster_of)

    @property
    def mixed_clusters(self) -> List[ClusterInfo]:
        """Return the clusters flagged as mixed labels."""

        return [
            cluster
            for cluster in self.clusters
            if "mixed_labels" in cluster.flags
        ]

    @property
    def new_category_candidates(self) -> List[ClusterInfo]:
        """Return the clusters flagged as potential new categories."""

        return [
            cluster
            for cluster in self.clusters
            if "new_category_candidate" in cluster.flags
        ]


@dataclass(frozen=True)
class ModelInfo:
    """Snapshot of the model used for one run."""

    variant: str
    display_name: str
    onnx_path: str
    sha256: str
    dim: int
    device: str
    input_size: int
    num_registers: int = 0
    precision: str = "fp32"
    size_bytes: int = 0


@dataclass
class RunTimings:
    """Wall clock timings and cache statistics of one run."""

    scan_s: float = 0.0
    model_s: float = 0.0
    extract_s: float = 0.0
    analyze_s: float = 0.0
    total_s: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    samples: int = 0
    ms_per_sample: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Return a JSON friendly snapshot."""

        return {
            "scan_s": round(float(self.scan_s), 3),
            "model_s": round(float(self.model_s), 3),
            "extract_s": round(float(self.extract_s), 3),
            "analyze_s": round(float(self.analyze_s), 3),
            "total_s": round(float(self.total_s), 3),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "samples": int(self.samples),
            "ms_per_sample": round(float(self.ms_per_sample), 2),
        }


@dataclass
class ClusterResult:
    """Complete result of one cluster analysis run."""

    config: Any = None
    model: Optional[ModelInfo] = None
    dataset: Optional[DatasetIndex] = None
    embeddings: Optional[EmbeddingSet] = None
    image_sha1_by_relpath: Dict[str, str] = field(default_factory=dict)
    object_analysis: Optional[AnalysisResult] = None
    background_analysis: Optional[AnalysisResult] = None
    summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    timings: RunTimings = field(default_factory=RunTimings)

    def analysis_for(self, scope: str) -> Optional[AnalysisResult]:
        """Return the analysis result of one scope."""

        if scope == SCOPE_OBJECT:
            return self.object_analysis
        if scope == SCOPE_BACKGROUND:
            return self.background_analysis
        raise ValueError("unknown scope: {}".format(scope))

    @property
    def available_scopes(self) -> List[str]:
        """Return the scopes that carry at least one analyzed sample."""

        scopes = []
        if (
            self.object_analysis is not None
            and self.object_analysis.sample_count
        ):
            scopes.append(SCOPE_OBJECT)
        if (
            self.background_analysis is not None
            and self.background_analysis.sample_count
        ):
            scopes.append(SCOPE_BACKGROUND)
        return scopes


@dataclass
class ExportSummary:
    """Result of exporting one run to a report directory."""

    out_dir: str
    files: Dict[str, str] = field(default_factory=dict)
    sample_rows: int = 0
    cluster_rows: int = 0
    duplicate_groups: int = 0
    issue_rows: int = 0
