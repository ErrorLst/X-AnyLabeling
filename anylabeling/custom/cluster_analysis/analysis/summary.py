"""Health summary of one cluster analysis result.

The summary is the machine readable digest consumed by the results page
and by report.json: a 0..100 health score with its penalty breakdown,
one section per analysis scope, the dataset counters and a list of
human readable risk warnings.  The schema is frozen - the Qt results
page and the report exporter both read exactly these keys.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, List, Optional, Sequence

from .. import config as config_module
from ..types import (
    SCOPE_BACKGROUND,
    SCOPE_OBJECT,
    AnalysisResult,
    ClusterInfo,
    ClusterResult,
)

__all__ = ["build_summary"]

#: Largest class / median class ratio above which the class table warns.
_CLASS_IMBALANCE_RATIO = 5.0
#: Share of target-less images above which the scan wall warns.
_BACKGROUND_RATIO = 0.5
#: Duplicate sample share above which the summary warns.
_DUPLICATE_RATE = 0.3
#: Suspected mislabel share above which the summary warns.
_MISLABEL_RATE = 0.05
#: Upper bound of the health score.
_FULL_HEALTH = 100.0

_SCOPE_SECTIONS = (
    ("object", SCOPE_OBJECT),
    ("background", SCOPE_BACKGROUND),
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp one number into the closed interval."""

    return max(float(low), min(float(high), float(value)))


def _rate(part: int, total: int) -> float:
    """Return part / total clamped to [0, 1] (0 for an empty total)."""

    if total <= 0:
        return 0.0
    return _clamp(float(part) / float(total))


def _purity_mean(clusters: Sequence[ClusterInfo]) -> float:
    """Return the size weighted mean purity (1.0 without clusters)."""

    total = float(sum(int(cluster.size) for cluster in clusters))
    if total <= 0.0:
        return 1.0
    weighted = sum(
        float(cluster.size) * float(cluster.purity)
        for cluster in clusters
    )
    return _clamp(weighted / total)


def _scope_section(
    scope: str, analysis: Optional[AnalysisResult]
) -> Dict[str, Any]:
    """Return one scope section of the summary."""

    if analysis is None:
        return {
            "scope": scope,
            "sample_count": 0,
            "dup_groups": 0,
            "dup_rate": 0.0,
            "outlier_count": 0,
            "mislabel_count": 0,
            "mixed_clusters": 0,
            "new_category_candidates": 0,
            "cluster_count": 0,
            "purity_mean": 1.0,
        }
    sample_count = int(analysis.sample_count)
    duplicate_ids = set()
    for group in analysis.duplicates:
        duplicate_ids.update(str(item) for item in group.members)
    outlier_count = len(analysis.outliers)
    mislabel_count = sum(
        1
        for hit in analysis.outliers
        if "mislabel_suspect" in hit.flags
    )
    return {
        "scope": scope,
        "sample_count": sample_count,
        "dup_groups": len(analysis.duplicates),
        "dup_rate": round(
            _rate(len(duplicate_ids), sample_count), 4
        ),
        "outlier_count": outlier_count,
        "mislabel_count": mislabel_count,
        "mixed_clusters": len(analysis.mixed_clusters),
        "new_category_candidates": len(analysis.new_category_candidates),
        "cluster_count": len(analysis.clusters),
        "purity_mean": round(_purity_mean(analysis.clusters), 4),
    }


def _dataset_section(result: ClusterResult) -> Dict[str, Any]:
    """Return the dataset counters of the summary."""

    dataset = result.dataset
    if dataset is not None:
        stats = dataset.stats
        classes = {
            str(label): int(count)
            for label, count in dict(dataset.classes).items()
        }
        return {
            "images": int(stats.images),
            "images_with_targets": int(stats.images_with_targets),
            "images_without_targets": int(stats.images_without_targets),
            "object_samples": int(stats.object_samples),
            "background_samples": int(stats.background_samples),
            "num_classes": len(classes),
            "classes": classes,
        }
    samples = (
        list(result.embeddings.samples)
        if result.embeddings is not None
        else []
    )
    object_samples = sum(
        1 for sample in samples if sample.scope == SCOPE_OBJECT
    )
    background_samples = sum(
        1 for sample in samples if sample.scope == SCOPE_BACKGROUND
    )
    relpaths = {str(sample.image_relpath) for sample in samples}
    with_targets = {
        str(sample.image_relpath)
        for sample in samples
        if sample.scope == SCOPE_OBJECT
    }
    class_counts: Dict[str, int] = {}
    for sample in samples:
        if sample.scope != SCOPE_OBJECT:
            continue
        key = str(sample.label)
        class_counts[key] = class_counts.get(key, 0) + 1
    return {
        "images": len(relpaths),
        "images_with_targets": len(with_targets),
        "images_without_targets": len(relpaths - with_targets),
        "object_samples": object_samples,
        "background_samples": background_samples,
        "num_classes": len(class_counts),
        "classes": class_counts,
    }


def _options(result: ClusterResult) -> config_module.AnalysisOptions:
    """Return the analysis options of the run (defaults when missing)."""

    config = result.config
    if config is None:
        return config_module.AnalysisOptions()
    return config.analysis


def _warnings(
    dataset: Dict[str, Any],
    dup_rate: float,
    mislabel_rate: float,
    clusters: Sequence[ClusterInfo],
    options: config_module.AnalysisOptions,
) -> List[str]:
    """Return the human readable risk warnings of the summary."""

    warnings: List[str] = []
    class_counts = [
        int(count)
        for count in dataset["classes"].values()
        if int(count) > 0
    ]
    if len(class_counts) >= 2:
        median_count = float(median(class_counts))
        largest = float(max(class_counts))
        if median_count > 0.0:
            ratio = largest / median_count
            if ratio > _CLASS_IMBALANCE_RATIO:
                warnings.append(
                    "类别不均衡：最大类 {} 个样本，中位类 {} 个"
                    "（比值 {:.1f}）；建议补齐长尾类或合并近义类".format(
                        int(largest), int(median_count), ratio
                    )
                )
    images = int(dataset["images"])
    without = int(dataset["images_without_targets"])
    if images > 0 and float(without) / float(images) > _BACKGROUND_RATIO:
        warnings.append(
            "无目标图 {}/{}（{:.0f}%）：这些整图样本会参与背景聚类，"
            "建议确认是否漏标".format(
                without, images, 100.0 * without / images
            )
        )
    if dup_rate > _DUPLICATE_RATE:
        warnings.append(
            "重复/近重复样本占比 {:.0%}：建议先删除或合并重复样本，"
            "避免重复计入类别统计".format(dup_rate)
        )
    if mislabel_rate > _MISLABEL_RATE:
        warnings.append(
            "疑似错标样本占比 {:.0%}：建议优先复核 kNN 标签不一致的"
            "样本".format(mislabel_rate)
        )
    threshold = float(options.purity_threshold)
    min_size = int(options.min_cluster_size)
    low_purity = [
        cluster
        for cluster in clusters
        if float(cluster.purity) < threshold
        and int(cluster.size) >= min_size
    ]
    if low_purity:
        warnings.append(
            "存在 {} 个低纯度簇（纯度 < {:.0%}）：建议按簇逐条复核标签"
            "或拆分簇".format(len(low_purity), threshold)
        )
    return warnings


def build_summary(result: ClusterResult) -> Dict[str, Any]:
    """Build the health summary of one completed run.

    The health score is 100 - 30 * dup_rate - 25 * outlier_rate -
    25 * mislabel_rate - 20 * (1 - purity_mean), clamped to [0, 100].
    Rates are sample shares over both scopes (a sample inside a
    duplicate group counts once) and an empty run therefore scores 100.

    Args:
        result: The analysis result of the run.  Missing analyses and a
            missing dataset are tolerated and counted as empty.

    Returns:
        The summary dictionary with the frozen keys health_score,
        breakdown, object, background, dataset and warnings.
    """

    sections: Dict[str, Dict[str, Any]] = {}
    duplicate_ids = set()
    outlier_count = 0
    mislabel_count = 0
    clusters: List[ClusterInfo] = []
    total_samples = 0
    for key, scope in _SCOPE_SECTIONS:
        analysis = (
            result.object_analysis
            if scope == SCOPE_OBJECT
            else result.background_analysis
        )
        section = _scope_section(scope, analysis)
        sections[key] = section
        if analysis is None:
            continue
        total_samples += int(section["sample_count"])
        for group in analysis.duplicates:
            duplicate_ids.update(str(item) for item in group.members)
        outlier_count += len(analysis.outliers)
        mislabel_count += sum(
            1
            for hit in analysis.outliers
            if "mislabel_suspect" in hit.flags
        )
        clusters.extend(analysis.clusters)

    dup_rate = _rate(len(duplicate_ids), total_samples)
    outlier_rate = _rate(outlier_count, total_samples)
    mislabel_rate = _rate(mislabel_count, total_samples)
    purity_mean = _purity_mean(clusters)
    weights = config_module.HEALTH_WEIGHTS
    duplicate_penalty = float(weights["duplicate"]) * dup_rate
    outlier_penalty = float(weights["outlier"]) * outlier_rate
    mislabel_penalty = float(weights["mislabel"]) * mislabel_rate
    impurity_penalty = float(weights["impurity"]) * (1.0 - purity_mean)
    health_score = _clamp(
        _FULL_HEALTH
        - duplicate_penalty
        - outlier_penalty
        - mislabel_penalty
        - impurity_penalty,
        0.0,
        _FULL_HEALTH,
    )
    dataset = _dataset_section(result)
    return {
        "health_score": round(health_score, 2),
        "breakdown": {
            "dup_rate": round(dup_rate, 4),
            "outlier_rate": round(outlier_rate, 4),
            "mislabel_rate": round(mislabel_rate, 4),
            "purity_mean": round(purity_mean, 4),
            "duplicate_penalty": round(duplicate_penalty, 2),
            "outlier_penalty": round(outlier_penalty, 2),
            "mislabel_penalty": round(mislabel_penalty, 2),
            "impurity_penalty": round(impurity_penalty, 2),
        },
        "object": sections["object"],
        "background": sections["background"],
        "dataset": dataset,
        "warnings": _warnings(
            dataset,
            dup_rate,
            mislabel_rate,
            clusters,
            _options(result),
        ),
    }
