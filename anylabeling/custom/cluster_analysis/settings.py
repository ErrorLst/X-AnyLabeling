"""QSettings backed parameters of the dataset cluster analysis.

Every value lives under the `custom/cluster_analysis/` prefix of the
shared store, so the tool can never collide with an upstream key.  The
wrapper never raises on a read: a missing, empty or malformed value
falls back to the default of its key and is clamped.

The dataset directory, the export directory and the analysis scope are
not persisted: the window always opens with an empty directory and the
user picks it again, which avoids stale paths.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6 import QtCore

from . import config as config_module
from .config import (
    AnalysisOptions,
    DatasetOptions,
    ModelOptions,
    PERSISTED_ANALYSIS_FIELDS,
    PERSISTED_DATASET_FIELDS,
    PERSISTED_MODEL_FIELDS,
)

__all__ = ["KEY_PREFIX", "ClusterSettings"]

KEY_PREFIX = "custom/cluster_analysis/"

_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off", "")

_ANALYSIS_DEFAULTS = AnalysisOptions()
_MODEL_DEFAULTS = ModelOptions()
_DATASET_DEFAULTS = DatasetOptions()


class ClusterSettings:
    """Parameters of the cluster analysis, read from a QSettings store."""

    def __init__(self, settings: Optional[Any] = None) -> None:
        if settings is None:
            settings = QtCore.QSettings("anylabeling", "anylabeling")
        self._settings = settings

    # ------------------------------------------------------------ reads
    def _read(self, key: str, default: Any) -> Any:
        try:
            value = self._settings.value(KEY_PREFIX + key, default)
        except (TypeError, ValueError):
            return default
        if value is None:
            return default
        return value

    def _read_bool(self, key: str, default: bool) -> bool:
        raw = self._read(key, default)
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in _TRUE_WORDS:
            return True
        if text in _FALSE_WORDS:
            return False
        return bool(default)

    def _read_int(
        self, key: str, default: int, low: int, high: int
    ) -> int:
        raw = self._read(key, default)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(default)
        return max(low, min(high, value))

    def _read_float(
        self, key: str, default: float, low: float, high: float
    ) -> float:
        raw = self._read(key, default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float(default)
        return max(low, min(high, value))

    def _read_str(self, key: str, default: str) -> str:
        raw = self._read(key, default)
        if raw is None:
            return default
        return str(raw)

    # ----------------------------------------------------------- loaders
    def load_dataset_fields(self) -> Dict[str, Any]:
        """Return the persisted dataset fields with clamped values."""

        return {
            "pad_ratio": self._read_float("pad_ratio", 0.10, 0.0, 1.0),
            "min_object_px": self._read_float(
                "min_object_px", 8.0, 1.0, 512.0
            ),
            "low_res_px": self._read_float(
                "low_res_px", 32.0, 8.0, 4096.0
            ),
            "point_half_size_px": self._read_float(
                "point_half_size_px", 32.0, 4.0, 512.0
            ),
            "merge_group_shapes": self._read_bool(
                "merge_group_shapes", True
            ),
            "max_images": self._read_int("max_images", 0, 0, 1000000),
            "max_objects_per_image": self._read_int(
                "max_objects_per_image", 0, 0, 100000
            ),
        }

    def load_model(self) -> ModelOptions:
        """Return the persisted model options with clamped values."""

        variant = self._read_str("variant", _MODEL_DEFAULTS.variant)
        if variant not in config_module.MODEL_VARIANTS:
            variant = _MODEL_DEFAULTS.variant
        input_size = self._read_int(
            "input_size", _MODEL_DEFAULTS.input_size,
            min(config_module.INPUT_SIZES),
            max(config_module.INPUT_SIZES),
        )
        if input_size not in config_module.INPUT_SIZES:
            input_size = _MODEL_DEFAULTS.input_size
        device = self._read_str("device", _MODEL_DEFAULTS.device)
        if device not in config_module.DEVICES:
            device = _MODEL_DEFAULTS.device
        return ModelOptions(
            variant=variant,
            input_size=input_size,
            batch_size=self._read_int("batch_size", 8, 1, 32),
            device=device,
            model_path_override=self._read_str(
                "model_path_override", ""
            ).strip(),
            mirror=self._read_str("mirror", "").strip(),
        )

    def load_analysis(self) -> AnalysisOptions:
        """Return the persisted analysis options with clamped values."""

        cluster_algo = self._read_str(
            "cluster_algo", _ANALYSIS_DEFAULTS.cluster_algo
        )
        if cluster_algo not in config_module.CLUSTER_ALGOS:
            cluster_algo = _ANALYSIS_DEFAULTS.cluster_algo
        return AnalysisOptions(
            dup_threshold=self._read_float(
                "dup_threshold", 0.95, 0.5, 0.999
            ),
            knn_k=self._read_int("knn_k", 5, 1, 100),
            min_class_samples=self._read_int(
                "min_class_samples", 10, 2, 10000
            ),
            outlier_z=self._read_float("outlier_z", 3.5, 1.0, 10.0),
            outlier_pct=self._read_float("outlier_pct", 0.02, 0.0, 0.5),
            cluster_algo=cluster_algo,
            cluster_k=self._read_int("cluster_k", 0, 0, 100),
            pca_dim=self._read_int("pca_dim", 128, 0, 1024),
            purity_threshold=self._read_float(
                "purity_threshold", 0.70, 0.0, 1.0
            ),
            min_cluster_size=self._read_int(
                "min_cluster_size", 5, 2, 10000
            ),
            seed=self._read_int("seed", 42, 0, 2 ** 31 - 1),
        )

    # ------------------------------------------------------------ writes
    def save(
        self,
        dataset: DatasetOptions,
        model: ModelOptions,
        analysis: AnalysisOptions,
    ) -> None:
        """Persist the mutable parameters of a configuration."""

        answers = {
            "variant": model.variant,
            "input_size": int(model.input_size),
            "batch_size": int(model.batch_size),
            "device": model.device,
            "model_path_override": str(model.model_path_override or ""),
            "mirror": str(model.mirror or ""),
            "dup_threshold": float(analysis.dup_threshold),
            "knn_k": int(analysis.knn_k),
            "min_class_samples": int(analysis.min_class_samples),
            "outlier_z": float(analysis.outlier_z),
            "outlier_pct": float(analysis.outlier_pct),
            "cluster_algo": analysis.cluster_algo,
            "cluster_k": int(analysis.cluster_k),
            "pca_dim": int(analysis.pca_dim),
            "purity_threshold": float(analysis.purity_threshold),
            "min_cluster_size": int(analysis.min_cluster_size),
            "seed": int(analysis.seed),
            "pad_ratio": float(dataset.pad_ratio),
            "min_object_px": float(dataset.min_object_px),
            "low_res_px": float(dataset.low_res_px),
            "point_half_size_px": float(dataset.point_half_size_px),
            "merge_group_shapes": bool(dataset.merge_group_shapes),
            "max_images": int(dataset.max_images),
            "max_objects_per_image": int(dataset.max_objects_per_image),
        }
        allowed = (
            set(PERSISTED_MODEL_FIELDS)
            | set(PERSISTED_ANALYSIS_FIELDS)
            | set(PERSISTED_DATASET_FIELDS)
        )
        for key, value in answers.items():
            if key in allowed:
                self._settings.setValue(KEY_PREFIX + key, value)
