"""Configuration, defaults and the DINOv2 model registry.

The dataset cluster analysis has one fixed sampling rule: an image that
carries at least one valid target yields one sample per target, and an
image without any valid target yields one whole image background
sample.  There is deliberately no user selectable analysis scope.

Everything in this module is pure data: it imports only stdlib so the
Qt configuration page and the headless pipeline share the same source of
truth without pulling heavy dependencies.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "AnalysisOptions",
    "AUX_FILENAMES",
    "CACHE_DIRNAME",
    "CACHE_SCHEMA_VERSION",
    "CLUSTER_ALGOS",
    "ClusterConfig",
    "DATA_DIRNAME",
    "DEFAULT_MIRRORS",
    "DEFAULT_VARIANT",
    "DEVICES",
    "DatasetOptions",
    "ENV_MIRROR",
    "FEATURES_DB_NAME",
    "FEATURE_VERSION",
    "HEALTH_WEIGHTS",
    "INPUT_SIZES",
    "MODEL_DIRNAME",
    "MODEL_VARIANTS",
    "ModelOptions",
    "ModelVariant",
    "PERSISTED_ANALYSIS_FIELDS",
    "PERSISTED_DATASET_FIELDS",
    "PERSISTED_MODEL_FIELDS",
    "PREPROCESS_VERSION",
    "REAL_MODEL_ENV",
    "REPORT_SCHEMA_VERSION",
    "STAGES",
    "cache_dir",
    "data_root",
    "describe_config",
    "get_variant",
    "model_cache_path",
    "model_id",
    "models_dir",
    "resolve_mirrors",
    "validate_config",
    "variant_choices",
    "variant_dir",
]

APP_NAME = "cluster_analysis"

#: Bumped whenever the embedding pipeline or the cache key changes.
FEATURE_VERSION = "1.0.0"
PREPROCESS_VERSION = 1
CACHE_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1

#: Data root below the application work directory (same root as the
#: upstream model cache, different sub directory).
DATA_DIRNAME = "xanylabeling_data"
MODEL_DIRNAME = "cluster_analysis"
CACHE_DIRNAME = "dataset_cluster"
FEATURES_DB_NAME = "features.sqlite3"

#: Environment variable that overrides the download mirror and the
#: switch that enables the optional (slow) real model test.
ENV_MIRROR = "XAL_DINOV2_MIRROR"
REAL_MODEL_ENV = "XAL_CLUSTER_REAL_MODEL"

DEFAULT_MIRRORS = (
    "https://hf-mirror.com",
    "https://huggingface.co",
)

#: Files downloaded next to the ONNX weights (model config + image
#: processor configuration) and validated against the registry.
AUX_FILENAMES = ("config.json", "preprocessor_config.json")

STAGES = ("scan", "model", "extract", "analyze", "finish")

INPUT_SIZES = (224, 336, 448)
DEVICES = ("cpu", "gpu")
CLUSTER_ALGOS = ("kmeans-auto", "kmeans-manual", "agglomerative")

#: Weights of the health score.  The four terms sum up to 100.
HEALTH_WEIGHTS = {
    "duplicate": 30.0,
    "outlier": 25.0,
    "mislabel": 25.0,
    "impurity": 20.0,
}


@dataclass(frozen=True)
class ModelVariant:
    """One pinned DINOv2 ONNX export."""

    key: str
    display_name: str
    repo: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str
    dim: int
    num_registers: int = 0
    precision: str = "fp32"
    approx_ms_per_sample: float = 25.0

    def build_url(self, mirror: str) -> str:
        """Return the download URL for one mirror prefix."""

        mirror = str(mirror).rstrip("/")
        return "{}/{}/resolve/{}/{}".format(
            mirror, self.repo, self.revision, self.filename
        )

    def build_aux_url(self, mirror: str, name: str) -> str:
        """Return the URL of one auxiliary file of this variant."""

        mirror = str(mirror).rstrip("/")
        return "{}/{}/resolve/{}/{}".format(
            mirror, self.repo, self.revision, name
        )

    @property
    def size_mb(self) -> float:
        """Return the download size in megabytes."""

        return round(self.size_bytes / (1024.0 * 1024.0), 1)


#: Pinned model registry.  Revisions and sha256 digests were read from
#: the Hugging Face API of the onnx-community exports; do not upgrade a
#: revision without re-verifying the digest and the feature dimension.
MODEL_VARIANTS: Dict[str, ModelVariant] = {
    "dinov2-small": ModelVariant(
        key="dinov2-small",
        display_name="DINOv2 ViT-S/14（推荐，84 MB，384 维）",
        repo="onnx-community/dinov2-small",
        revision="8b1f705a3a7f6f062f6bdd21986c1583d3ef105d",
        filename="onnx/model.onnx",
        size_bytes=88532934,
        sha256=(
            "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff"
            "618250c20a"
        ),
        dim=384,
        num_registers=0,
        precision="fp32",
        approx_ms_per_sample=21.0,
    ),
    "dinov2-small-int8": ModelVariant(
        key="dinov2-small-int8",
        display_name="DINOv2 ViT-S/14 INT8（快，25 MB，384 维）",
        repo="onnx-community/dinov2-small",
        revision="8b1f705a3a7f6f062f6bdd21986c1583d3ef105d",
        filename="onnx/model_int8.onnx",
        size_bytes=24446700,
        sha256=(
            "dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc56"
            "38e0f09d61"
        ),
        dim=384,
        num_registers=0,
        precision="int8",
        approx_ms_per_sample=12.0,
    ),
    "dinov2-with-registers-small": ModelVariant(
        key="dinov2-with-registers-small",
        display_name="DINOv2 ViT-S/14 with registers（84 MB，384 维）",
        repo="onnx-community/dinov2-with-registers-small",
        revision="ec7abea1a8757ec4f9f7b26399d31234ffaa6e6a",
        filename="onnx/model.onnx",
        size_bytes=88522426,
        sha256=(
            "815e440d222e60294bb5b165491c4760e7f08dc7ecd2488a5450e9"
            "3d50887efe"
        ),
        dim=384,
        num_registers=4,
        precision="fp32",
        approx_ms_per_sample=21.0,
    ),
    "dinov2-base": ModelVariant(
        key="dinov2-base",
        display_name="DINOv2 ViT-B/14（更准，346 MB，768 维）",
        repo="onnx-community/dinov2-base",
        revision="31ef06cac16d5d301c5930d147002a058c85a5e4",
        filename="onnx/model.onnx",
        size_bytes=346627111,
        sha256=(
            "320d1012a6fc65b101fc85ca30ee7a47b2e4f6a2e8bd78fb9d70"
            "36def0e30cb0"
        ),
        dim=768,
        num_registers=0,
        precision="fp32",
        approx_ms_per_sample=84.0,
    ),
    "dinov2-with-registers-base": ModelVariant(
        key="dinov2-with-registers-base",
        display_name="DINOv2 ViT-B/14 with registers（346 MB，768 维）",
        repo="onnx-community/dinov2-with-registers-base",
        revision="fcd050203baf48e192055356f379b5949a111255",
        filename="onnx/model.onnx",
        size_bytes=346622747,
        sha256=(
            "419f8937888b0d4cd607dccaed37b790b48d79cd1aad65a66bf96c7"
            "769e3b48b"
        ),
        dim=768,
        num_registers=4,
        precision="fp32",
        approx_ms_per_sample=84.0,
    ),
}

DEFAULT_VARIANT = "dinov2-small"


def get_variant(key: str) -> ModelVariant:
    """Return the registry entry of one key, raising KeyError."""

    return MODEL_VARIANTS[str(key)]


def variant_choices() -> List[Tuple[str, str]]:
    """Return (key, display name) pairs in registry order."""

    return [(item.key, item.display_name) for item in MODEL_VARIANTS.values()]


def model_id(variant: ModelVariant, input_size: int) -> str:
    """Return the cache identity of one model/preprocessing pair."""

    return "{}:{}:{}".format(
        variant.key, variant.sha256[:12], int(input_size)
    )


def resolve_mirrors(mirror_override: str = "") -> Tuple[str, ...]:
    """Return the mirror prefixes to try, most preferred first."""

    override = str(mirror_override or "").strip()
    if override:
        return (override.rstrip("/"),)
    env_value = os.environ.get(ENV_MIRROR, "").strip()
    if env_value:
        return (env_value.rstrip("/"),)
    return DEFAULT_MIRRORS


def _work_directory() -> str:
    from anylabeling.config import get_work_directory

    return get_work_directory()


def data_root() -> str:
    """Return the application data root used by this feature."""

    return os.path.join(_work_directory(), DATA_DIRNAME)


def models_dir() -> str:
    """Return the model cache root of this feature."""

    return os.path.join(data_root(), "models", MODEL_DIRNAME)


def variant_dir(variant: ModelVariant) -> str:
    """Return the cache directory of one model variant."""

    return os.path.join(models_dir(), variant.key)


def model_cache_path(variant: ModelVariant) -> str:
    """Return the absolute ONNX cache path of one model variant."""

    return os.path.join(variant_dir(variant), "model.onnx")


def cache_dir() -> str:
    """Return the feature cache / report root of this feature."""

    return os.path.join(data_root(), CACHE_DIRNAME)


def features_db_path() -> str:
    """Return the absolute path of the feature cache database."""

    return os.path.join(cache_dir(), FEATURES_DB_NAME)


@dataclass(frozen=True)
class DatasetOptions:
    """Dataset scan and object crop options."""

    dataset_dir: str = ""
    pad_ratio: float = 0.10
    min_object_px: float = 8.0
    low_res_px: float = 32.0
    point_half_size_px: float = 32.0
    merge_group_shapes: bool = True
    max_images: int = 0
    max_objects_per_image: int = 0


@dataclass(frozen=True)
class ModelOptions:
    """Model and inference options."""

    variant: str = DEFAULT_VARIANT
    input_size: int = 224
    batch_size: int = 8
    device: str = "cpu"
    model_path_override: str = ""
    mirror: str = ""


@dataclass(frozen=True)
class AnalysisOptions:
    """Duplicate, outlier and clustering options."""

    dup_threshold: float = 0.95
    knn_k: int = 5
    min_class_samples: int = 10
    outlier_z: float = 3.5
    outlier_pct: float = 0.02
    cluster_algo: str = "kmeans-auto"
    cluster_k: int = 0
    pca_dim: int = 128
    purity_threshold: float = 0.70
    min_cluster_size: int = 5
    seed: int = 42


@dataclass(frozen=True)
class ClusterConfig:
    """Complete configuration of one run."""

    dataset: DatasetOptions = DatasetOptions()
    model: ModelOptions = ModelOptions()
    analysis: AnalysisOptions = AnalysisOptions()

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON friendly snapshot of the configuration."""

        return {
            "dataset": asdict(self.dataset),
            "model": asdict(self.model),
            "analysis": asdict(self.analysis),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClusterConfig":
        """Rebuild a configuration from a snapshot, ignoring unknown keys."""

        data = data or {}
        return cls(
            dataset=_build(DatasetOptions, data.get("dataset")),
            model=_build(ModelOptions, data.get("model")),
            analysis=_build(AnalysisOptions, data.get("analysis")),
        )


def _build(cls, data: Optional[Dict[str, Any]]):
    """Construct a dataclass from a mapping, ignoring unknown keys."""

    if not data:
        return cls()
    fields = cls.__dataclass_fields__
    clean = {key: value for key, value in data.items() if key in fields}
    return cls(**clean)


#: Fields persisted in QSettings.  The dataset directory, the export
#: directory and the analysis scope are deliberately not persisted.
PERSISTED_DATASET_FIELDS = (
    "pad_ratio",
    "min_object_px",
    "low_res_px",
    "point_half_size_px",
    "merge_group_shapes",
    "max_images",
    "max_objects_per_image",
)
PERSISTED_MODEL_FIELDS = (
    "variant",
    "input_size",
    "batch_size",
    "device",
    "model_path_override",
    "mirror",
)
PERSISTED_ANALYSIS_FIELDS = (
    "dup_threshold",
    "knn_k",
    "min_class_samples",
    "outlier_z",
    "outlier_pct",
    "cluster_algo",
    "cluster_k",
    "pca_dim",
    "purity_threshold",
    "min_cluster_size",
    "seed",
)


def validate_config(config: ClusterConfig) -> List[str]:
    """Return human readable problems of one configuration."""

    problems: List[str] = []
    dataset = config.dataset
    model = config.model
    analysis = config.analysis

    if not dataset.dataset_dir:
        problems.append("请选择数据目录")
    elif not os.path.isdir(dataset.dataset_dir):
        problems.append("数据目录不存在：{}".format(dataset.dataset_dir))

    if not 0.0 <= float(dataset.pad_ratio) <= 1.0:
        problems.append("目标外扩比例必须在 0 到 1 之间")
    if not 1.0 <= float(dataset.min_object_px) <= 512.0:
        problems.append("最小目标尺寸必须在 1 到 512 之间")
    if not 8.0 <= float(dataset.low_res_px) <= 4096.0:
        problems.append("低分辨率阈值必须在 8 到 4096 之间")
    if not 4.0 <= float(dataset.point_half_size_px) <= 512.0:
        problems.append("点目标裁剪半径必须在 4 到 512 之间")
    if int(dataset.max_images) < 0:
        problems.append("最大图片数不能为负数")
    if int(dataset.max_objects_per_image) < 0:
        problems.append("每图最大目标数不能为负数")

    if model.variant not in MODEL_VARIANTS:
        problems.append("未知的模型：{}".format(model.variant))
    if int(model.input_size) not in INPUT_SIZES:
        problems.append("输入尺寸必须是 224 / 336 / 448 之一")
    if not 1 <= int(model.batch_size) <= 32:
        problems.append("批大小必须在 1 到 32 之间")
    if model.device not in DEVICES:
        problems.append("未知设备：{}".format(model.device))
    override = str(model.model_path_override or "").strip()
    if override and not os.path.isfile(override):
        problems.append("本地模型文件不存在：{}".format(override))

    if not 0.5 <= float(analysis.dup_threshold) <= 0.999:
        problems.append("重复阈值必须在 0.5 到 0.999 之间")
    if not 1 <= int(analysis.knn_k) <= 100:
        problems.append("近邻数必须在 1 到 100 之间")
    if not 2 <= int(analysis.min_class_samples) <= 10000:
        problems.append("最小类别样本数必须在 2 到 10000 之间")
    if not 1.0 <= float(analysis.outlier_z) <= 10.0:
        problems.append("离群 z 阈值必须在 1 到 10 之间")
    if not 0.0 <= float(analysis.outlier_pct) <= 0.5:
        problems.append("离群比例必须在 0 到 0.5 之间")
    if analysis.cluster_algo not in CLUSTER_ALGOS:
        problems.append("未知的聚类算法：{}".format(analysis.cluster_algo))
    if not 0 <= int(analysis.cluster_k) <= 100:
        problems.append("手动簇数必须在 0 到 100 之间")
    if not 0 <= int(analysis.pca_dim) <= 1024:
        problems.append("PCA 维度必须在 0 到 1024 之间")
    if not 0.0 <= float(analysis.purity_threshold) <= 1.0:
        problems.append("簇纯度阈值必须在 0 到 1 之间")
    if not 2 <= int(analysis.min_cluster_size) <= 10000:
        problems.append("最小簇大小必须在 2 到 10000 之间")
    if not 0 <= int(analysis.seed) <= 2 ** 31 - 1:
        problems.append("随机种子超出范围")
    return problems


def describe_config(config: ClusterConfig) -> Dict[str, Any]:
    """Return the configuration snapshot written to params/report."""

    snapshot = config.to_dict()
    snapshot["feature_version"] = FEATURE_VERSION
    snapshot["preprocess_version"] = PREPROCESS_VERSION
    return snapshot


def with_dataset_dir(
    options: DatasetOptions, dataset_dir: str
) -> DatasetOptions:
    """Return a copy of the dataset options with another directory."""

    return replace(options, dataset_dir=str(dataset_dir))
